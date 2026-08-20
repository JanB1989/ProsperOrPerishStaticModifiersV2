from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import polars as pl
import rasterio
import yaml
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, rowcol
from rasterio.warp import transform as transform_crs
from tqdm import tqdm

from popsm.gaez import repo_root, resolve_path
from popsm.paths import resolve_host_path

CYLINDRICAL_MODEL_ID = "separable_cylindrical_lon_linear_lat_cubic_huber_v1"
EU5_MAP_CRS = CRS.from_wkt('LOCAL_CS["EU5 map pixels",UNIT["metre",1]]')
BASEMAP_NAME = "locations.tif"
GAEZ_CELL_MAPPING_NAME = "gaez_cell_mapping.tif"
UNMAPPED_GAEZ_LAND_NAME = "unmapped_gaez_land.tif"
UNMAPPED_GAEZ_LAND_AUDIT = "unmapped_gaez_land.json"
LAYERS_DIRNAME = "layers"
PROJECT_NAME = "eu5_map.qgs"
CHUNK_ROWS = 64
INTEGER_KINDS = {"b", "i", "u"}
DEFAULT_LABELING_BASELINE = (
    "../ProsperOrPerishLabelingPipeline/base_data/locations_with_raw_material.parquet"
)
LOCATION_HEX_ALIASES = (
    "location_hex",
    "named_location_hex",
    "map_color_rgb",
    "location_color_hex",
)

ResamplingName = Literal["nearest", "bilinear"]


@dataclass(frozen=True)
class Eu5CylindricalTransform:
    """Separable EU5 map projection: longitude from x, cubic latitude from y."""

    lon_coefficients: tuple[float, float]
    lat_coefficients: tuple[float, float, float, float]
    x_mean: float
    y_mean: float
    x_scale: float
    y_scale: float
    calibration_source_sha256: str
    robust_tuning_constant: float = 1.345

    @property
    def model_id(self) -> str:
        return CYLINDRICAL_MODEL_ID

    def scaled(self, scale: float) -> Eu5CylindricalTransform:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if scale == 1.0:
            return self
        return Eu5CylindricalTransform(
            lon_coefficients=self.lon_coefficients,
            lat_coefficients=self.lat_coefficients,
            x_mean=self.x_mean * scale,
            y_mean=self.y_mean * scale,
            x_scale=self.x_scale * scale,
            y_scale=self.y_scale * scale,
            calibration_source_sha256=self.calibration_source_sha256,
            robust_tuning_constant=self.robust_tuning_constant,
        )

    def lon_from_x(self, x: np.ndarray) -> np.ndarray:
        xs = (np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_scale
        lon = self.lon_coefficients[0] + self.lon_coefficients[1] * xs
        return ((lon + 180.0) % 360.0) - 180.0

    def lat_from_y(self, y: np.ndarray) -> np.ndarray:
        ys = (np.asarray(y, dtype=np.float64) - self.y_mean) / self.y_scale
        lat = (
            self.lat_coefficients[0]
            + self.lat_coefficients[1] * ys
            + self.lat_coefficients[2] * ys**2
            + self.lat_coefficients[3] * ys**3
        )
        return np.clip(lat, -90.0, 90.0)

    def predict(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.lon_from_x(x), self.lat_from_y(y)

    def x_from_lon(self, lon: np.ndarray, width: int) -> np.ndarray:
        """Inverse of lon_from_x. Out-of-map longitudes become NaN."""

        lon = np.asarray(lon, dtype=np.float64)
        intercept, slope = self.lon_coefficients
        shifted = np.stack([lon - 360.0, lon, lon + 360.0], axis=0)
        xs = (shifted - intercept) / slope
        x = xs * self.x_scale + self.x_mean
        inside = (x >= 0.0) & (x < float(width))
        pick = np.argmax(inside, axis=0)
        chosen = np.take_along_axis(x, pick[None, :], axis=0)[0]
        return np.where(inside.any(axis=0), chosen, np.nan)

    def y_from_lat(self, lat: np.ndarray) -> np.ndarray:
        """Inverse of lat_from_y via vectorized Newton on the cubic."""

        lat = np.asarray(lat, dtype=np.float64)
        c0, c1, c2, c3 = self.lat_coefficients
        ys = (lat - c0) / c1
        for _ in range(8):
            value = c0 + c1 * ys + c2 * ys**2 + c3 * ys**3 - lat
            deriv = c1 + 2.0 * c2 * ys + 3.0 * c3 * ys**2
            ys = ys - np.divide(
                value, deriv, out=np.zeros_like(value), where=np.abs(deriv) > 1e-12
            )
        return ys * self.y_scale + self.y_mean

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> Eu5CylindricalTransform:
        lon = tuple(float(value) for value in raw["lon_coefficients"])
        lat = tuple(float(value) for value in raw["lat_coefficients"])
        if len(lon) != 2 or len(lat) != 4:
            raise ValueError("cylindrical transform requires 2 longitude and 4 latitude coefficients")
        source_hash = str(raw.get("calibration_source_sha256", ""))
        if len(source_hash) != 64:
            raise ValueError("cylindrical transform requires a calibration source SHA-256")
        model = str(raw.get("model", CYLINDRICAL_MODEL_ID))
        if model != CYLINDRICAL_MODEL_ID:
            raise ValueError(f"unsupported transform model: {model}")
        return cls(
            lon_coefficients=(lon[0], lon[1]),
            lat_coefficients=(lat[0], lat[1], lat[2], lat[3]),
            x_mean=float(raw["x_mean"]),
            y_mean=float(raw["y_mean"]),
            x_scale=float(raw["x_scale"]),
            y_scale=float(raw["y_scale"]),
            calibration_source_sha256=source_hash,
            robust_tuning_constant=float(raw.get("robust_tuning_constant", 1.345)),
        )


@dataclass
class Eu5MapConfig:
    vanilla_root: Path
    locations_png: Path
    output_dir: Path
    scale: float
    transform: Eu5CylindricalTransform
    labeling_baseline: Path

    @classmethod
    def load(cls, path: Path, root: Path) -> Eu5MapConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        vanilla_root = resolve_host_path(raw["vanilla_root"], base=root)
        locations = raw.get("locations_png", "game/in_game/map_data/locations.png")
        locations_png = resolve_host_path(locations, base=vanilla_root)
        baseline = raw.get("labeling_baseline", DEFAULT_LABELING_BASELINE)
        return cls(
            vanilla_root=vanilla_root,
            locations_png=locations_png,
            output_dir=resolve_path(root, raw.get("output_dir", "data/output_data/eu5_map")),
            scale=float(raw.get("scale", 1.0)),
            transform=Eu5CylindricalTransform.from_mapping(raw["transform"]),
            labeling_baseline=resolve_path(root, baseline),
        )

    def pixel_transform(self) -> Eu5CylindricalTransform:
        return self.transform.scaled(self.scale)


def hex_to_rgb_int(value: str) -> int:
    text = str(value).strip().lower().removeprefix("#")
    if not text or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"invalid location hex: {value}")
    if len(text) > 6:
        raise ValueError(f"invalid location hex: {value}")
    return int(text.zfill(6), 16)


def _location_frame_with_colors(
    baseline_path: Path,
    frame: pl.DataFrame,
) -> pl.DataFrame:
    """Attach the map RGB id without consulting economic/RGO columns."""

    hex_col = next((name for name in LOCATION_HEX_ALIASES if name in frame.columns), None)
    if hex_col is not None:
        color_ids: list[int | None] = []
        for value in frame.get_column(hex_col).to_list():
            if value is None or str(value).strip() == "":
                color_ids.append(None)
            else:
                color_ids.append(hex_to_rgb_int(str(value)))
        frame = frame.with_columns(pl.Series("color_id", color_ids, dtype=pl.UInt32))
    elif "map_color_int" in frame.columns:
        frame = frame.with_columns(
            pl.col("map_color_int").cast(pl.UInt32).alias("color_id")
        )
    else:
        raise ValueError(
            f"{baseline_path}: need one of {LOCATION_HEX_ALIASES} or map_color_int"
        )
    return frame.filter(pl.col("color_id").is_not_null())


def reference_location_frame(baseline_path: Path) -> pl.DataFrame:
    """All locations in the map reference, independent of current RGOs.

    The configured baseline is already an ownable-location table.  Canonical
    farmed-good scoring must not inspect ``raw_material`` merely to recover
    tags and map colors, because doing so would make the result depend on the
    current RGO assignment.
    """

    if not baseline_path.exists():
        raise FileNotFoundError(f"labeling baseline not found: {baseline_path}")
    frame = pl.read_parquet(baseline_path)
    return _location_frame_with_colors(baseline_path, frame)


def reference_location_colors(baseline_path: Path) -> np.ndarray:
    """Packed RGB ids from the RGO-independent location reference."""

    return (
        reference_location_frame(baseline_path)
        .get_column("color_id")
        .unique()
        .to_numpy()
        .astype(np.uint32)
    )


def ownable_location_frame(baseline_path: Path) -> pl.DataFrame:
    """Legacy current-RGO-filtered rows with a packed RGB ``color_id``."""

    if not baseline_path.exists():
        raise FileNotFoundError(f"labeling baseline not found: {baseline_path}")
    frame = pl.read_parquet(baseline_path)
    if "raw_material" not in frame.columns:
        raise ValueError(f"{baseline_path}: missing raw_material column")
    owned = frame.filter(
        pl.col("raw_material").is_not_null()
        & (pl.col("raw_material").cast(pl.Utf8).str.strip_chars() != "")
    )
    return _location_frame_with_colors(baseline_path, owned)


def ownable_location_colors(baseline_path: Path) -> np.ndarray:
    """Packed RGB ids for locations that have a raw_material in the v1 parquet."""

    return (
        ownable_location_frame(baseline_path)
        .get_column("color_id")
        .unique()
        .to_numpy()
        .astype(np.uint32)
    )


def divide_painted_by_location_size(
    painted: np.ndarray,
    ids: np.ndarray,
    baseline_path: Path,
) -> np.ndarray:
    """Turn location totals into density: value / EU5 ``location_size``."""

    frame = ownable_location_frame(baseline_path)
    if "location_size" not in frame.columns:
        raise ValueError(f"{baseline_path}: missing location_size column")
    id_max = int(np.asarray(ids).max()) if np.asarray(ids).size else 0
    lookup = np.full(id_max + 1, np.nan, dtype=np.float64)
    color = frame.get_column("color_id").to_numpy().astype(np.uint32, copy=False)
    sizes = frame.get_column("location_size").cast(pl.Float64).to_numpy()
    keep = (color > 0) & (color <= id_max) & np.isfinite(sizes) & (sizes > 0)
    lookup[color[keep]] = sizes[keep]
    sizes_map = lookup[ids]
    out = np.full(painted.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(painted) & np.isfinite(sizes_map) & (sizes_map > 0)
    out[ok] = (np.asarray(painted, dtype=np.float64)[ok] / sizes_map[ok]).astype(
        np.float32
    )
    ownable_no_size = np.isfinite(painted) & ~ok
    out[ownable_no_size] = 0.0
    return out


def default_config_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / "config" / "eu5_map.yaml"


def map_affine(height: int) -> Affine:
    """North-up affine: row 0 (image top) is the north edge of the map."""

    return Affine(1.0, 0.0, 0.0, 0.0, -1.0, float(height))


def write_basemap(
    locations_png: Path,
    output_path: Path,
    *,
    scale: float = 1.0,
    force: bool = False,
) -> Path:
    """Copy locations.png onto the EU5 pixel CRS so QGIS can stack warped rasters."""

    if output_path.exists() and not force:
        return output_path
    if not locations_png.exists():
        raise FileNotFoundError(f"EU5 locations.png not found: {locations_png}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(locations_png) as src:
        width = max(1, int(round(src.width * scale)))
        height = max(1, int(round(src.height * scale)))
        profile = _map_profile(
            width=width,
            height=height,
            count=src.count,
            dtype=src.dtypes[0],
            nodata=src.nodata,
            photometric="RGB" if src.count >= 3 else None,
        )
        if scale == 1.0:
            data = src.read()
        else:
            data = src.read(
                out_shape=(src.count, height, width),
                resampling=Resampling.nearest,
            )
        with rasterio.open(output_path, "w", **profile) as dest:
            dest.write(data)
            dest.update_tags(source=str(locations_png), scale=str(scale))
    return output_path


def warp_raster(
    source_path: Path,
    output_path: Path,
    *,
    transform: Eu5CylindricalTransform,
    width: int,
    height: int,
    resampling: ResamplingName | None = None,
    force: bool = False,
) -> Path:
    """Resample a geographic raster onto the EU5 map pixel grid."""

    if output_path.exists() and not force:
        qml_src = source_path.with_suffix(".qml")
        if qml_src.exists():
            shutil.copy2(qml_src, output_path.with_suffix(".qml"))
        return output_path
    if not source_path.exists():
        raise FileNotFoundError(f"raster not found: {source_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_path) as src:
        method = resampling or _default_resampling(src)
        dest_dtype = np.dtype(src.dtypes[0])
        nodata = src.nodata
        if nodata is None and dest_dtype.kind == "f":
            nodata = np.nan
        dest = np.full(
            (src.count, height, width),
            _fill_value(nodata, dest_dtype),
            dtype=dest_dtype,
        )
        lon_x = transform.lon_from_x(np.arange(width, dtype=np.float64) + 0.5)
        lat_y = transform.lat_from_y(np.arange(height, dtype=np.float64) + 0.5)
        for band_index in range(src.count):
            band = src.read(band_index + 1)
            _warp_band(
                band,
                dest[band_index],
                src_transform=src.transform,
                src_crs=src.crs,
                lon_x=lon_x,
                lat_y=lat_y,
                nodata=src.nodata,
                resampling=method,
            )
        profile = _map_profile(
            width=width,
            height=height,
            count=src.count,
            dtype=dest_dtype.name,
            nodata=nodata if dest_dtype.kind != "f" or (nodata is not None and np.isfinite(nodata)) else None,
        )
        with rasterio.open(output_path, "w", **profile) as out:
            out.write(dest)
            for index in range(src.count):
                description = src.descriptions[index]
                if description:
                    out.set_band_description(index + 1, description)
            out.update_tags(
                source=str(source_path),
                eu5_transform=transform.model_id,
                resampling=method,
            )
    qml_src = source_path.with_suffix(".qml")
    if qml_src.exists():
        shutil.copy2(qml_src, output_path.with_suffix(".qml"))
    return output_path


def write_qgis_project(
    output_dir: Path,
    *,
    width: int,
    height: int,
    layer_paths: Iterable[Path] | None = None,
) -> Path:
    """Write a QGIS project that stacks the EU5 basemap and warped layers."""

    basemap = output_dir / BASEMAP_NAME
    layers_dir = output_dir / LAYERS_DIRNAME
    if layer_paths is None:
        layer_paths = sorted(layers_dir.glob("*.tif")) if layers_dir.is_dir() else []
    layer_paths = [Path(path) for path in layer_paths]

    qgis = ET.Element(
        "qgis",
        {"version": "3.34.0", "projectname": "EU5 map"},
    )
    ET.SubElement(qgis, "title").text = "EU5 map"
    project_crs = ET.SubElement(qgis, "projectCrs")
    project_crs.append(_spatialrefsys())

    map_layers = ET.SubElement(qgis, "projectlayers")
    tree = ET.SubElement(qgis, "layer-tree-group")
    order = ET.SubElement(qgis, "layerorder")
    canvas = ET.SubElement(qgis, "mapcanvas", {"name": "theMapCanvas"})
    ET.SubElement(canvas, "units").text = "meters"
    extent = ET.SubElement(canvas, "extent")
    ET.SubElement(extent, "xmin").text = "0"
    ET.SubElement(extent, "ymin").text = "0"
    ET.SubElement(extent, "xmax").text = str(width)
    ET.SubElement(extent, "ymax").text = str(height)

    entries: list[tuple[str, Path]] = [(path.stem, path) for path in layer_paths]
    if basemap.exists():
        entries.append(("EU5 locations", basemap))
    mapping = output_dir / GAEZ_CELL_MAPPING_NAME
    if mapping.exists():
        entries.append(("GAEZ cell mapping", mapping))

    for index, (name, path) in enumerate(entries):
        layer_id = f"{_xml_id(name)}_{index}"
        relative = _project_relative(output_dir, path)
        layer = ET.SubElement(
            map_layers,
            "maplayer",
            {"type": "raster", "hasScaleBasedVisibilityFlag": "0"},
        )
        ET.SubElement(layer, "id").text = layer_id
        ET.SubElement(layer, "datasource").text = relative
        ET.SubElement(layer, "layername").text = name
        srs = ET.SubElement(layer, "srs")
        srs.append(_spatialrefsys())
        ET.SubElement(layer, "provider").text = "gdal"
        ET.SubElement(
            tree,
            "layer-tree-layer",
            {
                "id": layer_id,
                "name": name,
                "source": relative,
                "providerKey": "gdal",
                "checked": "Qt::Checked",
                "expanded": "0",
            },
        )
        ET.SubElement(order, "layer", {"id": layer_id})

    project_path = output_dir / PROJECT_NAME
    payload = (
        "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
        + ET.tostring(qgis, encoding="unicode")
        + "\n"
    )
    project_path.write_text(payload, encoding="utf-8")
    return project_path


def write_map_meta(
    output_dir: Path,
    *,
    width: int,
    height: int,
    scale: float,
    transform: Eu5CylindricalTransform,
    locations_png: Path,
) -> Path:
    payload = {
        "crs": "EU5 map pixels",
        "width": width,
        "height": height,
        "scale": scale,
        "locations_png": str(locations_png),
        "transform_model": transform.model_id,
        "calibration_source_sha256": transform.calibration_source_sha256,
    }
    path = output_dir / "map_meta.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def layer_output_path(source_path: Path, output_dir: Path, *, root: Path | None = None) -> Path:
    root = root or repo_root()
    try:
        relative = source_path.resolve().relative_to(root.resolve())
        stem = "__".join(relative.with_suffix("").parts)
    except ValueError:
        stem = f"{source_path.parent.name}__{source_path.stem}"
    return output_dir / LAYERS_DIRNAME / f"{stem}.tif"


def collect_pfy_rasters(root: Path | None = None) -> list[Path]:
    from popsm.pfy import PfyConfig, default_config_path as pfy_config_path

    root = root or repo_root()
    config_path = pfy_config_path()
    if not config_path.exists():
        return []
    config = PfyConfig.load(config_path, root)
    if not config.output_dir.is_dir():
        return []
    return sorted(
        path
        for path in config.output_dir.glob("*.tif")
        if path.name != GAEZ_CELL_MAPPING_NAME
        and not path.name.startswith("source_kcal_")
    )


def map_size(locations_png: Path, scale: float) -> tuple[int, int]:
    with rasterio.open(locations_png) as src:
        width = max(1, int(round(src.width * scale)))
        height = max(1, int(round(src.height * scale)))
    return width, height


def location_ids(locations_png: Path, *, scale: float = 1.0) -> np.ndarray:
    """Pack locations.png into a uint32 id per pixel (RGB or single-band)."""

    if not locations_png.exists():
        raise FileNotFoundError(f"EU5 locations.png not found: {locations_png}")
    with rasterio.open(locations_png) as src:
        width = max(1, int(round(src.width * scale)))
        height = max(1, int(round(src.height * scale)))
        resize = width != src.width or height != src.height
        if src.count >= 3:
            if resize:
                data = src.read(
                    out_shape=(src.count, height, width),
                    resampling=Resampling.nearest,
                )
                red, green, blue = data[0], data[1], data[2]
            else:
                red, green, blue = src.read(1), src.read(2), src.read(3)
            return (
                (red.astype(np.uint32) << 16)
                | (green.astype(np.uint32) << 8)
                | blue.astype(np.uint32)
            )
        if resize:
            band = src.read(
                1,
                out_shape=(height, width),
                resampling=Resampling.nearest,
            )
        else:
            band = src.read(1)
        return band.astype(np.uint32)


def zonal_mean(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Paint each location id with the mean of finite values sampled in it.

    Id 0 (typically ocean / empty) stays nodata. Locations with no finite
    samples stay nodata. Every pixel of a location gets the same mean.
    """

    if values.shape != ids.shape:
        raise ValueError(f"shape mismatch: values {values.shape} vs ids {ids.shape}")
    ids_flat = np.asarray(ids).reshape(-1)
    vals_flat = np.asarray(values, dtype=np.float64).reshape(-1)
    unique, inverse = np.unique(ids_flat, return_inverse=True)
    valid = np.isfinite(vals_flat) & (ids_flat != 0)
    sums = np.bincount(inverse[valid], weights=vals_flat[valid], minlength=unique.size)
    counts = np.bincount(inverse[valid], minlength=unique.size)
    means = np.full(unique.size, np.nan, dtype=np.float32)
    ok = counts > 0
    means[ok] = (sums[ok] / counts[ok]).astype(np.float32)
    means[unique == 0] = np.nan
    return means[inverse].reshape(ids.shape)


def source_cells_for_map(
    source_path: Path,
    transform: Eu5CylindricalTransform,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest source row/col for each map-pixel centre. -1 if off the raster."""

    if not source_path.exists():
        raise FileNotFoundError(f"raster not found: {source_path}")
    rows_out = np.full((height, width), -1, dtype=np.int32)
    cols_out = np.full((height, width), -1, dtype=np.int32)
    with rasterio.open(source_path) as src:
        src_height = src.height
        src_width = src.width
        src_transform = src.transform
        src_crs = src.crs
        lon_x = transform.lon_from_x(np.arange(width, dtype=np.float64) + 0.5)
        lat_y = transform.lat_from_y(np.arange(height, dtype=np.float64) + 0.5)
        for y0 in tqdm(
            range(0, height, CHUNK_ROWS),
            desc="map cells",
            leave=False,
            disable=height <= CHUNK_ROWS,
        ):
            y1 = min(height, y0 + CHUNK_ROWS)
            chunk_h = y1 - y0
            lon = np.broadcast_to(lon_x, (chunk_h, width))
            lat = np.broadcast_to(lat_y[y0:y1, None], (chunk_h, width))
            xs = lon.reshape(-1)
            ys = lat.reshape(-1)
            if src_crs is not None and src_crs.to_epsg() not in {4326, None}:
                xs, ys = transform_crs("EPSG:4326", src_crs, xs, ys)
            row_f, col_f = rowcol(src_transform, xs, ys, op=lambda value: value)
            rr = np.floor(np.asarray(row_f, dtype=np.float64)).astype(np.int64)
            cc = np.floor(np.asarray(col_f, dtype=np.float64)).astype(np.int64)
            valid = (rr >= 0) & (rr < src_height) & (cc >= 0) & (cc < src_width)
            chunk_rows = np.full(rr.shape, -1, dtype=np.int32)
            chunk_cols = np.full(cc.shape, -1, dtype=np.int32)
            chunk_rows[valid] = rr[valid].astype(np.int32)
            chunk_cols[valid] = cc[valid].astype(np.int32)
            rows_out[y0:y1] = chunk_rows.reshape(chunk_h, width)
            cols_out[y0:y1] = chunk_cols.reshape(chunk_h, width)
    return rows_out, cols_out


def sample_source_at_cells(
    source_path: Path,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Read source values at integer row/col. Invalid cells are NaN."""

    band = _read_source_band(source_path)
    return _sample_band_at_cells(band, rows, cols)


def _read_source_band(source_path: Path) -> np.ndarray:
    with rasterio.open(source_path) as src:
        band = src.read(1).astype(np.float64, copy=False)
        nodata = src.nodata
    if nodata is not None and np.isfinite(nodata):
        band = np.where(band == nodata, np.nan, band)
    return band


def _sample_band_at_cells(
    band: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    src_height, src_width = band.shape
    valid = (rows >= 0) & (cols >= 0) & (rows < src_height) & (cols < src_width)
    out = np.full(rows.shape, np.nan, dtype=np.float64)
    out[valid] = band[rows[valid], cols[valid]]
    return out


def cell_mosaic_rgb(
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """RGB mosaic where each GAEZ cell gets a stable distinct colour."""

    valid = (rows >= 0) & (cols >= 0)
    if mask is not None:
        valid = valid & mask
    row_u = rows.astype(np.uint32, copy=False)
    col_u = cols.astype(np.uint32, copy=False)
    mix = row_u * np.uint32(374761393) + col_u * np.uint32(668265263)
    red = (mix & np.uint32(0xFF)).astype(np.uint8)
    green = ((mix >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    blue = ((mix >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    # Keep cells visible against the black (no-data) background.
    red = np.maximum(red, np.uint8(40))
    green = np.maximum(green, np.uint8(40))
    blue = np.maximum(blue, np.uint8(40))
    rgb = np.stack([red, green, blue], axis=0)
    rgb[:, ~valid] = 0
    return rgb


def allocate_cells_to_locations(
    ids: np.ndarray,
    src_rows: np.ndarray,
    src_cols: np.ndarray,
    cell_values: np.ndarray,
    *,
    ownable_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int]]:
    """Split each GAEZ cell among ownable locations by overlapping map pixels.

    EU5 locations are colour blobs on ``locations.png``, not shapefile polygons.
    GAEZ cells are lon/lat rectangles. Each map pixel belongs to exactly one
    location (PNG colour) and exactly one GAEZ cell (pixel centre). A cell that
    straddles two locations is split by those pixel counts::

        location_people[loc] = sum_cell  cell[cell] * n(loc ∩ cell) / n(ownable ∩ cell)

    Land cells (finite values, including 0) with no ownable pixels are unmapped.
    Their people are not dumped into neighbours. Returns
    ``(location_ids, allocated_people, unmapped_land, audit)``.
    """

    height_s, width_s = cell_values.shape
    n_cells = height_s * width_s
    ids_flat = np.asarray(ids).reshape(-1)
    rows_flat = np.asarray(src_rows).reshape(-1)
    cols_flat = np.asarray(src_cols).reshape(-1)
    values_flat = np.asarray(cell_values, dtype=np.float64).reshape(-1)

    in_cell = (
        (rows_flat >= 0)
        & (cols_flat >= 0)
        & (rows_flat < height_s)
        & (cols_flat < width_s)
    )
    id_max = int(ids_flat.max()) if ids_flat.size else 0
    ownable_mask = np.zeros(id_max + 1, dtype=bool)
    allowed = np.asarray(ownable_ids, dtype=np.uint32)
    allowed = allowed[(allowed > 0) & (allowed <= id_max)]
    ownable_mask[allowed] = True
    ownable_pix = in_cell & (ids_flat != 0) & ownable_mask[ids_flat]

    loc = ids_flat[ownable_pix]
    cell_id = (
        rows_flat[ownable_pix].astype(np.int64) * int(width_s)
        + cols_flat[ownable_pix].astype(np.int64)
    )
    mapped = np.zeros(n_cells, dtype=bool)
    if cell_id.size:
        mapped[cell_id] = True
    mapped = mapped.reshape(height_s, width_s)

    land = np.isfinite(cell_values)
    unmapped = land & ~mapped
    mapped_land = land & mapped
    mapped_value_sum = float(np.nansum(np.where(mapped_land, cell_values, 0.0)))
    unmapped_value_sum = float(np.nansum(np.where(unmapped, cell_values, 0.0)))

    if cell_id.size:
        finite_cell = np.isfinite(values_flat[cell_id])
        loc = loc[finite_cell]
        cell_id = cell_id[finite_cell]

    if loc.size == 0:
        unique = np.array([], dtype=np.uint32)
        allocated = np.array([], dtype=np.float32)
    else:
        cell_tot = np.bincount(cell_id, minlength=n_cells)
        contrib = values_flat[cell_id] / np.maximum(cell_tot[cell_id], 1)
        lookup = np.zeros(id_max + 1, dtype=np.float64)
        np.add.at(lookup, loc, contrib)
        unique = np.unique(loc)
        allocated = lookup[unique].astype(np.float32)

    land_cells = int(land.sum())
    unmapped_cells = int(unmapped.sum())
    audit: dict[str, float | int] = {
        "land_cells": land_cells,
        "mapped_land_cells": int(mapped_land.sum()),
        "unmapped_land_cells": unmapped_cells,
        "unmapped_land_with_value": int(
            (unmapped & (np.nan_to_num(cell_values) > 0)).sum()
        ),
        "unmapped_share_of_land": (
            float(unmapped_cells / land_cells) if land_cells else 0.0
        ),
        "unmapped_value_sum": unmapped_value_sum,
        "mapped_value_sum": mapped_value_sum,
        "allocated_sum": float(allocated.sum()) if allocated.size else 0.0,
    }
    return unique, allocated, unmapped, audit


def allocate_stack_to_locations(
    ids: np.ndarray,
    src_rows: np.ndarray,
    src_cols: np.ndarray,
    stack: np.ndarray,
    *,
    ownable_ids: np.ndarray,
) -> pl.DataFrame:
    """Overlap-split each source band onto ownable locations.

    ``stack`` is ``(n_sources, height, width)`` cell values. Returns a long
    frame with ``color_id``, ``source_index``, and ``value``.
    """
    array = np.asarray(stack, dtype=np.float64)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3:
        raise ValueError(f"source stack must be (n,h,w), got {array.shape}")
    n_sources, height_s, width_s = array.shape
    n_cells = height_s * width_s
    ids_flat = np.asarray(ids).reshape(-1)
    rows_flat = np.asarray(src_rows).reshape(-1)
    cols_flat = np.asarray(src_cols).reshape(-1)

    in_cell = (
        (rows_flat >= 0)
        & (cols_flat >= 0)
        & (rows_flat < height_s)
        & (cols_flat < width_s)
    )
    id_max = int(ids_flat.max()) if ids_flat.size else 0
    ownable_mask = np.zeros(id_max + 1, dtype=bool)
    allowed = np.asarray(ownable_ids, dtype=np.uint32)
    allowed = allowed[(allowed > 0) & (allowed <= id_max)]
    ownable_mask[allowed] = True
    ownable_pix = in_cell & (ids_flat != 0) & ownable_mask[ids_flat]
    loc = ids_flat[ownable_pix]
    cell_id = (
        rows_flat[ownable_pix].astype(np.int64) * int(width_s)
        + cols_flat[ownable_pix].astype(np.int64)
    )
    if loc.size == 0:
        return pl.DataFrame(
            {
                "color_id": np.array([], dtype=np.uint32),
                "source_index": np.array([], dtype=np.uint32),
                "value": np.array([], dtype=np.float64),
            }
        )
    cell_tot = np.bincount(cell_id, minlength=n_cells)
    inv = 1.0 / np.maximum(cell_tot[cell_id], 1)
    flat = np.nan_to_num(array.reshape(n_sources, n_cells), nan=0.0)
    color_ids: list[np.ndarray] = []
    source_index: list[np.ndarray] = []
    values: list[np.ndarray] = []
    unique_loc = np.unique(loc)
    for index in range(n_sources):
        lookup = np.zeros(id_max + 1, dtype=np.float64)
        np.add.at(lookup, loc, flat[index, cell_id] * inv)
        allocated = lookup[unique_loc]
        keep = allocated != 0
        if not np.any(keep):
            continue
        color_ids.append(unique_loc[keep].astype(np.uint32, copy=False))
        source_index.append(np.full(int(keep.sum()), index, dtype=np.uint32))
        values.append(allocated[keep])
    if not color_ids:
        return pl.DataFrame(
            {
                "color_id": np.array([], dtype=np.uint32),
                "source_index": np.array([], dtype=np.uint32),
                "value": np.array([], dtype=np.float64),
            }
        )
    return pl.DataFrame(
        {
            "color_id": np.concatenate(color_ids),
            "source_index": np.concatenate(source_index),
            "value": np.concatenate(values),
        }
    )


def write_unmapped_land_raster(
    source_path: Path,
    unmapped: np.ndarray,
    dest: Path,
) -> Path:
    """Write a GAEZ-CRS mask: 1 = land cell with no ownable EU5 location."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_path) as src:
        profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=0,
        compress="lzw",
        photometric="MINISBLACK",
    )
    profile.pop("scales", None)
    profile.pop("offsets", None)
    with rasterio.open(dest, "w", **profile) as out:
        out.write(np.asarray(unmapped, dtype=np.uint8), 1)
        out.set_band_description(1, "GAEZ land cells with no ownable EU5 location")
    write_unmapped_land_qml(dest)
    return dest


def write_unmapped_land_qml(tif_path: Path) -> Path:
    renderer = ET.Element(
        "rasterrenderer",
        {
            "type": "paletted",
            "band": "1",
            "opacity": "1",
            "alphaBand": "-1",
            "nodataColor": "",
        },
    )
    ET.SubElement(renderer, "rasterTransparency")
    palette = ET.SubElement(renderer, "colorPalette")
    ET.SubElement(
        palette,
        "paletteEntry",
        {"value": "0", "color": "#000000", "label": "Mapped or not land", "alpha": "0"},
    )
    ET.SubElement(
        palette,
        "paletteEntry",
        {"value": "1", "color": "#d73027", "label": "Unmapped land", "alpha": "255"},
    )
    qgis = ET.Element(
        "qgis",
        {"version": "3.34.0", "styleCategories": "AllStyleCategories"},
    )
    pipe = ET.SubElement(qgis, "pipe")
    pipe.append(renderer)
    qml = tif_path.with_suffix(".qml")
    qml.write_text(
        "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
        + ET.tostring(qgis, encoding="unicode")
        + "\n",
        encoding="utf-8",
    )
    return qml


def write_overlap_audit(path: Path, audit: dict[str, float | int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return path


def location_mean_from_georaster(
    source_path: Path,
    ids: np.ndarray,
    transform: Eu5CylindricalTransform,
    *,
    ownable_ids: np.ndarray,
    statistic: str = "mean",
    mapping_path: Path | None = None,
    unmapped_path: Path | None = None,
    audit_path: Path | None = None,
) -> np.ndarray:
    """Aggregate a geographic raster onto ownable locations via map footprints.

    Each locations.png pixel looks up the GAEZ cell that contains its centre
    (same nearest neighbour as ``warp_array``).

    * ``mean``: pixel-weighted average of those cell values (densities).
    * ``sum``: each overlapping GAEZ cell counted once at full value.
    * ``overlap``: each cell's value is split among ownable locations in
      proportion to overlapping pixels. Use this for extensive totals
      (people/cell), not densities (kg/ha).

    Ownable locations with no finite samples are 0. Other PNG colors stay
    nodata. If ``mapping_path`` is set, write an RGB GeoTIFF of GAEZ cells on
    the map. ``overlap`` also writes the unmapped-land mask and JSON audit
    when those paths are given.
    """

    if not source_path.exists():
        raise FileNotFoundError(f"raster not found: {source_path}")
    height, width = ids.shape
    src_rows, src_cols = source_cells_for_map(source_path, transform, width, height)
    if mapping_path is not None:
        mosaic = cell_mosaic_rgb(src_rows, src_cols, mask=ids != 0)
        write_map_rgb(mapping_path, mosaic, description="GAEZ cell mapping")
        write_rgb_qml(mapping_path)
    how = str(statistic).strip().lower()
    if how == "overlap":
        band = _read_source_band(source_path)
        unique, values, unmapped, audit = allocate_cells_to_locations(
            ids,
            src_rows,
            src_cols,
            band,
            ownable_ids=ownable_ids,
        )
        if unmapped_path is not None:
            write_unmapped_land_raster(source_path, unmapped, unmapped_path)
        if audit_path is not None:
            write_overlap_audit(audit_path, audit)
        return _paint_location_means(ids, unique, values, ownable_ids=ownable_ids)
    sampled = _sample_band_at_cells(_read_source_band(source_path), src_rows, src_cols)
    return _aggregate_mapped_cells(
        ids,
        sampled,
        src_rows,
        src_cols,
        ownable_ids=ownable_ids,
        statistic=statistic,
        source_width=_source_width(source_path),
    )


def _source_width(source_path: Path) -> int:
    with rasterio.open(source_path) as src:
        return int(src.width)


def _aggregate_mapped_cells(
    ids: np.ndarray,
    sampled: np.ndarray,
    src_rows: np.ndarray,
    src_cols: np.ndarray,
    *,
    ownable_ids: np.ndarray,
    statistic: str,
    source_width: int,
) -> np.ndarray:
    ids_flat = np.asarray(ids).reshape(-1)
    vals_flat = np.asarray(sampled, dtype=np.float64).reshape(-1)
    ownable_mask = np.zeros(int(ids.max()) + 1, dtype=bool)
    allowed = np.asarray(ownable_ids, dtype=np.uint32)
    allowed = allowed[(allowed > 0) & (allowed <= ids.max())]
    ownable_mask[allowed] = True
    keep = ownable_mask[ids_flat] & np.isfinite(vals_flat) & (ids_flat != 0)
    loc = ids_flat[keep]
    vals = vals_flat[keep]
    if loc.size == 0:
        return _paint_location_means(ids, ownable_ids=ownable_ids)
    how = str(statistic).strip().lower()
    if how == "mean":
        unique, inverse = np.unique(loc, return_inverse=True)
        sums = np.bincount(inverse, weights=vals)
        counts = np.bincount(inverse)
        values = (sums / counts).astype(np.float32)
    elif how == "sum":
        cell_id = (
            src_rows.reshape(-1)[keep].astype(np.int64) * int(source_width)
            + src_cols.reshape(-1)[keep].astype(np.int64)
        )
        key = (loc.astype(np.uint64) << np.uint64(32)) | cell_id.astype(np.uint64)
        _, first = np.unique(key, return_index=True)
        loc_u = loc[first]
        val_u = vals[first]
        unique, inverse = np.unique(loc_u, return_inverse=True)
        values = np.bincount(inverse, weights=val_u).astype(np.float32)
    else:
        raise ValueError(f"unknown location statistic {statistic!r}")
    return _paint_location_means(ids, unique, values, ownable_ids=ownable_ids)


def _paint_location_means(
    ids: np.ndarray,
    unique: np.ndarray | None = None,
    means: np.ndarray | None = None,
    *,
    ownable_ids: np.ndarray,
) -> np.ndarray:
    lookup = np.full(int(np.asarray(ids).max()) + 1, np.nan, dtype=np.float32)
    allowed = np.asarray(ownable_ids, dtype=np.uint32)
    allowed = allowed[(allowed > 0) & (allowed <= ids.max())]
    lookup[allowed] = 0.0
    if unique is not None and means is not None:
        lookup[unique] = means
    return lookup[ids]


def warp_array(
    source_path: Path,
    *,
    transform: Eu5CylindricalTransform,
    width: int,
    height: int,
    resampling: ResamplingName | None = None,
) -> np.ndarray:
    """Warp band 1 of a geographic raster onto the EU5 map grid (float32)."""

    if not source_path.exists():
        raise FileNotFoundError(f"raster not found: {source_path}")
    with rasterio.open(source_path) as src:
        method = resampling or _default_resampling(src)
        dest = np.full((height, width), np.nan, dtype=np.float32)
        lon_x = transform.lon_from_x(np.arange(width, dtype=np.float64) + 0.5)
        lat_y = transform.lat_from_y(np.arange(height, dtype=np.float64) + 0.5)
        _warp_band(
            src.read(1),
            dest,
            src_transform=src.transform,
            src_crs=src.crs,
            lon_x=lon_x,
            lat_y=lat_y,
            nodata=src.nodata,
            resampling=method,
        )
        return dest


def write_map_raster(
    path: Path,
    data: np.ndarray,
    *,
    description: str | None = None,
) -> Path:
    """Write a single-band float raster in the EU5 map pixel CRS."""

    height, width = data.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = _map_profile(
        width=width,
        height=height,
        count=1,
        dtype="float32",
        nodata=np.nan,
    )
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(np.asarray(data, dtype=np.float32), 1)
        if description:
            dest.set_band_description(1, description)
    return path


def write_map_rgb(
    path: Path,
    rgb: np.ndarray,
    *,
    description: str | None = None,
) -> Path:
    """Write a 3-band uint8 RGB raster in the EU5 map pixel CRS."""

    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"RGB array must be (3, height, width), got {rgb.shape}")
    _, height, width = rgb.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = _map_profile(
        width=width,
        height=height,
        count=3,
        dtype="uint8",
        nodata=0,
        photometric="RGB",
    )
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(np.asarray(rgb, dtype=np.uint8))
        if description:
            dest.update_tags(description=description)
    return path


def write_rgb_qml(tif_path: Path, *, title: str = "GAEZ cell mapping") -> Path:
    """QGIS style: show the three RGB bands as colours (black = no cell)."""

    renderer = ET.Element(
        "rasterrenderer",
        {
            "type": "multibandcolor",
            "redBand": "1",
            "greenBand": "2",
            "blueBand": "3",
            "opacity": "0.75",
            "alphaBand": "-1",
        },
    )
    ET.SubElement(renderer, "rasterTransparency")
    pipe = ET.Element("pipe")
    pipe.append(renderer)
    qgis = ET.Element(
        "qgis",
        {"version": "3.34.0", "styleCategories": "AllStyleCategories"},
    )
    qgis.append(pipe)
    qml = tif_path.with_suffix(".qml")
    qml.write_text(
        "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
        + ET.tostring(qgis, encoding="unicode")
        + "\n",
        encoding="utf-8",
    )
    return qml


def run(
    config: Eu5MapConfig,
    rasters: Iterable[Path],
    *,
    write_base: bool = True,
    write_project: bool = True,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not config.locations_png.exists():
        raise SystemExit(f"EU5 locations.png not found: {config.locations_png}")
    width, height = map_size(config.locations_png, config.scale)
    transform = config.pixel_transform()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    basemap_path = config.output_dir / BASEMAP_NAME
    written: list[str] = []
    planned: list[str] = []

    if write_base:
        planned.append(str(basemap_path))
        if not dry_run:
            write_basemap(
                config.locations_png,
                basemap_path,
                scale=config.scale,
                force=force,
            )
            written.append(str(basemap_path))

    for source in rasters:
        dest = layer_output_path(source, config.output_dir)
        planned.append(str(dest))
        if dry_run:
            continue
        warp_raster(
            source,
            dest,
            transform=transform,
            width=width,
            height=height,
            force=force,
        )
        written.append(str(dest))

    project_path = config.output_dir / PROJECT_NAME
    if write_project:
        planned.append(str(project_path))
        if not dry_run:
            write_map_meta(
                config.output_dir,
                width=width,
                height=height,
                scale=config.scale,
                transform=transform,
                locations_png=config.locations_png,
            )
            write_qgis_project(
                config.output_dir,
                width=width,
                height=height,
            )
            written.append(str(project_path))

    return {
        "width": width,
        "height": height,
        "scale": config.scale,
        "output_dir": str(config.output_dir),
        "planned": planned,
        "written": written,
        "dry_run": dry_run,
    }


def _warp_band(
    band: np.ndarray,
    dest: np.ndarray,
    *,
    src_transform: Affine,
    src_crs: CRS | None,
    lon_x: np.ndarray,
    lat_y: np.ndarray,
    nodata: Any,
    resampling: ResamplingName,
) -> None:
    height, width = dest.shape
    work = band.astype(np.float64, copy=False)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        work = np.where(band == nodata, np.nan, work)
    for y0 in tqdm(
        range(0, height, CHUNK_ROWS),
        desc="warp",
        leave=False,
        disable=height <= CHUNK_ROWS,
    ):
        y1 = min(height, y0 + CHUNK_ROWS)
        chunk_h = y1 - y0
        lon = np.broadcast_to(lon_x, (chunk_h, width))
        lat = np.broadcast_to(lat_y[y0:y1, None], (chunk_h, width))
        xs = lon.reshape(-1)
        ys = lat.reshape(-1)
        if src_crs is not None and src_crs.to_epsg() not in {4326, None}:
            xs, ys = transform_crs("EPSG:4326", src_crs, xs, ys)
        rows, cols = rowcol(src_transform, xs, ys, op=lambda value: value)
        rows = np.asarray(rows, dtype=np.float64).reshape(chunk_h, width)
        cols = np.asarray(cols, dtype=np.float64).reshape(chunk_h, width)
        sampled = _resample(work, rows, cols, resampling)
        if dest.dtype.kind in INTEGER_KINDS:
            fill = 0 if nodata is None else dest.dtype.type(nodata)
            rounded = np.rint(sampled)
            dest[y0:y1] = np.where(np.isfinite(sampled), rounded, fill).astype(dest.dtype)
        else:
            dest[y0:y1] = sampled.astype(dest.dtype, copy=False)


def _resample(
    band: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    resampling: ResamplingName,
) -> np.ndarray:
    height, width = band.shape
    if resampling == "nearest":
        rr = np.floor(rows).astype(np.int64)
        cc = np.floor(cols).astype(np.int64)
        valid = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
        out = np.full(rows.shape, np.nan, dtype=np.float64)
        out[valid] = band[rr[valid], cc[valid]]
        return out

    r0 = np.floor(rows - 0.5).astype(np.int64)
    c0 = np.floor(cols - 0.5).astype(np.int64)
    r1 = r0 + 1
    c1 = c0 + 1
    dr = (rows - 0.5) - r0
    dc = (cols - 0.5) - c0
    valid = (r0 >= 0) & (c0 >= 0) & (r1 < height) & (c1 < width)
    out = np.full(rows.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    v00 = band[r0[valid], c0[valid]]
    v01 = band[r0[valid], c1[valid]]
    v10 = band[r1[valid], c0[valid]]
    v11 = band[r1[valid], c1[valid]]
    wr = dr[valid]
    wc = dc[valid]
    out[valid] = (
        v00 * (1.0 - wr) * (1.0 - wc)
        + v01 * (1.0 - wr) * wc
        + v10 * wr * (1.0 - wc)
        + v11 * wr * wc
    )
    return out


def _default_resampling(src: rasterio.DatasetReader) -> ResamplingName:
    if np.dtype(src.dtypes[0]).kind in INTEGER_KINDS:
        return "nearest"
    return "bilinear"


def _fill_value(nodata: Any, dtype: np.dtype) -> Any:
    if nodata is not None:
        try:
            return dtype.type(nodata)
        except (OverflowError, ValueError):
            pass
    if dtype.kind == "f":
        return np.nan
    return 0


def _map_profile(
    *,
    width: int,
    height: int,
    count: int,
    dtype: str | np.dtype,
    nodata: Any,
    photometric: str | None = None,
) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": count,
        "dtype": dtype,
        "crs": EU5_MAP_CRS,
        "transform": map_affine(height),
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    if photometric:
        profile["photometric"] = photometric
    return profile


def _spatialrefsys() -> ET.Element:
    srs = ET.Element("spatialrefsys", {"nativeFormat": "Wkt"})
    ET.SubElement(srs, "wkt").text = EU5_MAP_CRS.to_wkt()
    ET.SubElement(srs, "proj4").text = ""
    ET.SubElement(srs, "srsid").text = "0"
    ET.SubElement(srs, "srid").text = "0"
    ET.SubElement(srs, "authid").text = ""
    ET.SubElement(srs, "description").text = "EU5 map pixels"
    ET.SubElement(srs, "projectionacronym").text = ""
    ET.SubElement(srs, "ellipsoidacronym").text = ""
    ET.SubElement(srs, "geographicflag").text = "false"
    return srs


def _project_relative(output_dir: Path, path: Path) -> str:
    try:
        return "./" + path.resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _xml_id(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in name)
    return cleaned.strip("_") or "layer"
