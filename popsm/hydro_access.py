"""Materialize physical freshwater distance and lift on the GAEZ grid.

HydroRIVERS lines and HydroLAKES polygons are rasterized on a one arc-minute
working grid. A spherical KD-tree identifies the nearest freshwater cell for
each GAEZ cell centre, after which WGS84 geodesic distance and positive lift
from the HydroSHEDS DEM are calculated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from pyogrio import open_arrow, read_info
from pyproj import Geod
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.spatial import cKDTree
import shapely


OUTPUT_NODATA = -9999.0
WGS84 = Geod(ellps="WGS84")


def _unit_sphere(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    lon = np.deg2rad(longitude)
    lat = np.deg2rad(latitude)
    cos_lat = np.cos(lat)
    return np.column_stack(
        (cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat))
    )


def rasterize_freshwater(
    vector_paths: Iterable[Path],
    *,
    working_resolution_degrees: float,
    batch_size: int = 65_536,
) -> tuple[np.ndarray, rasterio.Affine]:
    """Rasterize all river/lake geometry on a global geographic grid."""

    resolution = float(working_resolution_degrees)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("working resolution must be finite and positive")
    width = round(360.0 / resolution)
    height = round(180.0 / resolution)
    if not np.isclose(width * resolution, 360.0) or not np.isclose(
        height * resolution, 180.0
    ):
        raise ValueError("working resolution must divide 180 and 360 exactly")
    transform = from_origin(-180.0, 90.0, resolution, resolution)
    mask = np.zeros((height, width), dtype=np.uint8)

    for raw_path in vector_paths:
        path = Path(raw_path)
        info = read_info(path)
        if str(info.get("crs") or "").upper() not in {"EPSG:4326", "OGC:CRS84"}:
            raise ValueError(
                f"freshwater vector must use WGS84 longitude/latitude: {path}"
            )
        feature_count = 0
        with open_arrow(
            path,
            columns=[],
            batch_size=batch_size,
            use_pyarrow=True,
        ) as (metadata, reader):
            geometry_column = metadata["geometry_name"] or "wkb_geometry"
            for batch in reader:
                geometries = shapely.from_wkb(batch[geometry_column])
                valid = ~(
                    shapely.is_missing(geometries) | shapely.is_empty(geometries)
                )
                geometries = geometries[valid]
                if geometries.size:
                    rasterize(
                        geometries,
                        out=mask,
                        transform=transform,
                        default_value=1,
                        all_touched=True,
                    )
                    feature_count += int(geometries.size)
        if feature_count == 0:
            raise ValueError(f"freshwater vector contains no usable geometry: {path}")
        print(f"rasterized {feature_count:,} features from {path.name}")
    if not np.any(mask):
        raise ValueError("freshwater vectors produced an empty raster")
    return mask, transform


def _read_working_dem(
    dem_path: Path,
    *,
    shape: tuple[int, int],
    transform: rasterio.Affine,
) -> np.ndarray:
    data = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(dem_path) as source:
        if source.count != 1 or source.crs is None:
            raise ValueError(
                "HydroSHEDS DEM must be a georeferenced single-band raster"
            )
        if source.crs.to_epsg() != 4326:
            raise ValueError("HydroSHEDS DEM must use EPSG:4326")
        reproject(
            source=rasterio.band(source, 1),
            destination=data,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return data


def derive_access_arrays(
    freshwater_mask: np.ndarray,
    working_transform: rasterio.Affine,
    working_dem_m: np.ndarray,
    *,
    target_width: int,
    target_height: int,
    target_transform: rasterio.Affine,
    row_batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return WGS84 distance and positive lift at target cell centres."""

    if freshwater_mask.shape != working_dem_m.shape:
        raise ValueError("freshwater mask and DEM shapes differ")
    water_rows, water_cols = np.nonzero(
        freshwater_mask.astype(bool) & np.isfinite(working_dem_m)
    )
    if water_rows.size == 0:
        raise ValueError("no freshwater cells have valid elevation")
    water_lon, water_lat = rasterio.transform.xy(
        working_transform, water_rows, water_cols, offset="center"
    )
    water_lon = np.asarray(water_lon, dtype=np.float64)
    water_lat = np.asarray(water_lat, dtype=np.float64)
    water_elevation = working_dem_m[water_rows, water_cols]
    tree = cKDTree(_unit_sphere(water_lon, water_lat), compact_nodes=True)

    if (
        working_dem_m.shape[0] % target_height
        or working_dem_m.shape[1] % target_width
    ):
        raise ValueError("working DEM cannot be aggregated exactly to target grid")
    row_factor = working_dem_m.shape[0] // target_height
    column_factor = working_dem_m.shape[1] // target_width
    finite_dem = np.isfinite(working_dem_m)
    dem_blocks = np.where(finite_dem, working_dem_m, 0.0).reshape(
        target_height, row_factor, target_width, column_factor
    )
    valid_blocks = finite_dem.reshape(
        target_height, row_factor, target_width, column_factor
    )
    block_counts = valid_blocks.sum(axis=(1, 3))
    block_sums = dem_blocks.sum(axis=(1, 3), dtype=np.float64)
    target_dem = np.full((target_height, target_width), np.nan, dtype=np.float32)
    np.divide(
        block_sums,
        block_counts,
        out=target_dem,
        where=block_counts > 0,
    )

    distance = np.full((target_height, target_width), np.nan, dtype=np.float32)
    lift = np.full_like(distance, np.nan)
    target_columns = np.arange(target_width, dtype=np.int32)

    for row_start in range(0, target_height, row_batch_size):
        row_stop = min(target_height, row_start + row_batch_size)
        target_rows = np.arange(row_start, row_stop, dtype=np.int32)
        row_grid, column_grid = np.meshgrid(
            target_rows, target_columns, indexing="ij"
        )
        target_lon, target_lat = rasterio.transform.xy(
            target_transform,
            row_grid,
            column_grid,
            offset="center",
        )
        target_lon = np.asarray(target_lon, dtype=np.float64)
        target_lat = np.asarray(target_lat, dtype=np.float64)
        _, nearest = tree.query(
            _unit_sphere(target_lon.ravel(), target_lat.ravel()),
            workers=-1,
        )
        nearest_lon = water_lon[nearest]
        nearest_lat = water_lat[nearest]
        _, _, metres = WGS84.inv(
            target_lon.ravel(),
            target_lat.ravel(),
            nearest_lon,
            nearest_lat,
        )
        distance[row_start:row_stop] = np.asarray(
            metres, dtype=np.float32
        ).reshape(row_stop - row_start, target_width) / np.float32(1000.0)

        target_elevation = target_dem[row_grid, column_grid].ravel()
        source_elevation = water_elevation[nearest]
        batch_lift = np.maximum(target_elevation - source_elevation, 0.0)
        batch_lift[~np.isfinite(target_elevation)] = np.nan
        lift[row_start:row_stop] = batch_lift.reshape(
            row_stop - row_start, target_width
        ).astype(np.float32)
        print(f"derived target rows {row_start:,}..{row_stop - 1:,}")
    return distance, lift


def _write_output(
    path: Path,
    values: np.ndarray,
    *,
    reference_profile: dict[str, object],
) -> None:
    profile = dict(reference_profile)
    for key in ("blockxsize", "blockysize"):
        profile.pop(key, None)
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = np.where(np.isfinite(values), values, OUTPUT_NODATA).astype(np.float32)
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(rendered, 1)


def materialize_hydro_access(
    *,
    rivers_path: Path,
    lakes_path: Path,
    dem_path: Path,
    reference_path: Path,
    distance_output: Path,
    lift_output: Path,
    working_resolution_arc_minutes: float = 1.0,
    working_mask_cache: Path | None = None,
) -> None:
    resolution = float(working_resolution_arc_minutes) / 60.0
    transform = from_origin(-180.0, 90.0, resolution, resolution)
    if working_mask_cache is not None and working_mask_cache.exists():
        mask = np.load(working_mask_cache, allow_pickle=False)
        expected_shape = (round(180.0 / resolution), round(360.0 / resolution))
        if mask.dtype != np.uint8 or mask.shape != expected_shape:
            raise ValueError("cached freshwater mask has an invalid grid or dtype")
        print(f"loaded cached freshwater mask from {working_mask_cache}")
    else:
        mask, transform = rasterize_freshwater(
            (rivers_path, lakes_path),
            working_resolution_degrees=resolution,
        )
        if working_mask_cache is not None:
            working_mask_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(working_mask_cache, mask, allow_pickle=False)
            print(f"cached freshwater mask at {working_mask_cache}")
    dem = _read_working_dem(dem_path, shape=mask.shape, transform=transform)
    with rasterio.open(reference_path) as reference:
        if (
            reference.count != 1
            or reference.crs is None
            or reference.crs.to_epsg() != 4326
        ):
            raise ValueError("reference raster must be single-band EPSG:4326")
        profile = reference.profile.copy()
        distance, lift = derive_access_arrays(
            mask,
            transform,
            dem,
            target_width=reference.width,
            target_height=reference.height,
            target_transform=reference.transform,
        )
    _write_output(distance_output, distance, reference_profile=profile)
    _write_output(lift_output, lift, reference_profile=profile)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build HydroRIVERS/HydroLAKES distance and HydroSHEDS lift"
    )
    parser.add_argument("--rivers", type=Path, required=True)
    parser.add_argument("--lakes", type=Path, required=True)
    parser.add_argument("--dem", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--distance-output", type=Path, required=True)
    parser.add_argument("--lift-output", type=Path, required=True)
    parser.add_argument(
        "--working-resolution-arc-minutes", type=float, default=1.0
    )
    parser.add_argument("--working-mask-cache", type=Path)
    args = parser.parse_args(argv)
    materialize_hydro_access(
        rivers_path=args.rivers,
        lakes_path=args.lakes,
        dem_path=args.dem,
        reference_path=args.reference,
        distance_output=args.distance_output,
        lift_output=args.lift_output,
        working_resolution_arc_minutes=args.working_resolution_arc_minutes,
        working_mask_cache=args.working_mask_cache,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
