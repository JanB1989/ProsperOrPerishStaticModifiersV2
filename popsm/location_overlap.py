"""Scalable EU5-location to geographic-raster overlap indexing.

The production ``locations.png`` is 16,384 x 8,192 pixels.  Building a full
map-sized array for location ids, source rows/columns, samples, or areas would
therefore make each farmed good unnecessarily expensive.  This module scans
the map in row windows once and stores only geodesic area for each distinct
``(ownable location, source cell)`` pair.  The resulting index is reusable by
every good whose rasters share the template grid.

Areas are rounded per map pixel to the nearest square metre before summing.
That is far below the useful precision of the calibrated EU5 map, keeps global
totals safely inside uint64, and makes the index bit-for-bit independent of
chunk size (integer addition is associative).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window
from rasterio.warp import transform as transform_crs

from popsm.efficiency import EARTH_MEAN_RADIUS_METRES, weighted_quantile
from popsm.eu5_map import EU5_MAP_CRS, Eu5CylindricalTransform, map_affine


INDEX_SCHEMA_VERSION = 1
INDEX_ALGORITHM = "eu5-geodesic-location-source-overlap-v1"
AREA_QUANTIZATION = "nearest_integer_square_metre_per_map_pixel"
DEFAULT_CHUNK_ROWS = 64
ARRAY_FILENAMES = {
    "location_ids": "location_ids.npy",
    "pair_location_index": "pair_location_index.npy",
    "source_cell_ids": "source_cell_ids.npy",
    "pair_area_m2": "pair_area_m2.npy",
    "total_location_area_m2": "total_location_area_m2.npy",
}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _mapping_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(array: np.ndarray) -> str:
    """Hash an array's logical dtype, shape, and C-order bytes without tobytes()."""

    values = np.asarray(array)
    if not values.flags.c_contiguous:
        values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(_canonical_json(list(values.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def _normalise_allowed_ids(values: Any) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"allowed_location_ids must be one-dimensional, got {raw.shape}")
    if raw.size == 0:
        raise ValueError("allowed_location_ids must not be empty")
    if raw.dtype.kind not in {"u", "i", "f"}:
        raise ValueError("allowed_location_ids must contain integers")
    if raw.dtype.kind == "f" and (
        not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw))
    ):
        raise ValueError("allowed_location_ids must contain integers")
    if np.any(raw <= 0) or np.any(raw > 0xFFFFFF):
        raise ValueError("allowed RGB location ids must be in 1..0xFFFFFF")
    numbers = raw.astype(np.int64)
    return np.unique(numbers.astype(np.uint32))


def _transform_profile(transform: Eu5CylindricalTransform) -> dict[str, Any]:
    return {
        "model_id": transform.model_id,
        "lon_coefficients": [float(value) for value in transform.lon_coefficients],
        "lat_coefficients": [float(value) for value in transform.lat_coefficients],
        "x_mean": float(transform.x_mean),
        "y_mean": float(transform.y_mean),
        "x_scale": float(transform.x_scale),
        "y_scale": float(transform.y_scale),
        "calibration_source_sha256": transform.calibration_source_sha256,
        "robust_tuning_constant": float(transform.robust_tuning_constant),
    }


def _grid_profile(dataset: rasterio.io.DatasetReader) -> dict[str, Any]:
    if dataset.crs is None:
        raise ValueError("template raster must declare a geographic CRS")
    if not dataset.crs.is_geographic:
        raise ValueError(f"template raster CRS must be geographic, got {dataset.crs}")
    affine = dataset.transform
    return {
        "width": int(dataset.width),
        "height": int(dataset.height),
        "crs_wkt": dataset.crs.to_wkt(),
        "transform": [
            float(affine.a),
            float(affine.b),
            float(affine.c),
            float(affine.d),
            float(affine.e),
            float(affine.f),
        ],
    }


def geographic_grid_profile(path: Path) -> dict[str, Any]:
    """Return the canonical grid-only profile used for index compatibility."""

    raster_path = Path(path)
    if not raster_path.exists():
        raise FileNotFoundError(f"geographic raster not found: {raster_path}")
    with rasterio.open(raster_path) as dataset:
        return _grid_profile(dataset)


def geographic_grid_hash(path: Path) -> str:
    return _mapping_hash(geographic_grid_profile(path))


def _input_profile(
    locations_png: Path,
    transform: Eu5CylindricalTransform,
    template_raster: Path,
    location_ids: np.ndarray,
) -> dict[str, Any]:
    locations_path = Path(locations_png)
    if not locations_path.exists():
        raise FileNotFoundError(f"EU5 locations.png not found: {locations_path}")
    with rasterio.open(locations_path) as locations:
        if locations.count < 1:
            raise ValueError("locations.png has no raster bands")
        location_profile = {
            "width": int(locations.width),
            "height": int(locations.height),
            "count": int(locations.count),
            "dtypes": list(locations.dtypes),
            "sha256": _file_sha256(locations_path),
        }
    source_grid = geographic_grid_profile(template_raster)
    return {
        "algorithm": INDEX_ALGORITHM,
        "area_quantization": AREA_QUANTIZATION,
        "earth_radius_m": float(EARTH_MEAN_RADIUS_METRES),
        "locations": location_profile,
        "projection": _transform_profile(transform),
        "source_grid": source_grid,
        "allowed_location_ids_sha256": _array_hash(location_ids),
        "allowed_location_count": int(location_ids.size),
    }


def _read_location_id_window(
    dataset: rasterio.io.DatasetReader,
    y0: int,
    y1: int,
) -> np.ndarray:
    window = Window(0, y0, dataset.width, y1 - y0)
    if dataset.count >= 3:
        rgb = dataset.read((1, 2, 3), window=window)
        return (
            (rgb[0].astype(np.uint32) << np.uint32(16))
            | (rgb[1].astype(np.uint32) << np.uint32(8))
            | rgb[2].astype(np.uint32)
        )
    return dataset.read(1, window=window).astype(np.uint32)


def _allowed_indices(ids: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return flat pixel offsets and sorted-allowed-array indices."""

    flat = np.asarray(ids, dtype=np.uint32).reshape(-1)
    positions = np.searchsorted(allowed, flat)
    inside = positions < allowed.size
    matched = np.zeros(flat.shape, dtype=bool)
    matched[inside] = allowed[positions[inside]] == flat[inside]
    offsets = np.flatnonzero(matched)
    return offsets, positions[matched].astype(np.int32, copy=False)


def _pixel_axis_area_factors(
    transform: Eu5CylindricalTransform,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return radius-squared longitude and sine-latitude factors by axis."""

    longitude_edges = np.unwrap(
        np.deg2rad(transform.lon_from_x(np.arange(width + 1, dtype=np.float64)))
    )
    latitude_edges = np.deg2rad(
        transform.lat_from_y(np.arange(height + 1, dtype=np.float64))
    )
    longitude_factor = np.abs(np.diff(longitude_edges)) * EARTH_MEAN_RADIUS_METRES**2
    latitude_factor = np.abs(np.diff(np.sin(latitude_edges)))
    if np.any(~np.isfinite(longitude_factor)) or np.any(~np.isfinite(latitude_factor)):
        raise ValueError("EU5 transform produced non-finite geodesic area factors")
    return longitude_factor, latitude_factor


def _pixel_source_cells(
    *,
    x: np.ndarray,
    y: np.ndarray,
    transform: Eu5CylindricalTransform,
    source_crs: CRS,
    source_transform: rasterio.Affine,
    source_width: int,
    source_height: int,
) -> np.ndarray:
    longitude, latitude = transform.predict(
        np.asarray(x, dtype=np.float64) + 0.5,
        np.asarray(y, dtype=np.float64) + 0.5,
    )
    if source_crs != CRS.from_epsg(4326):
        longitude, latitude = transform_crs(
            CRS.from_epsg(4326), source_crs, longitude, latitude
        )
        longitude = np.asarray(longitude, dtype=np.float64)
        latitude = np.asarray(latitude, dtype=np.float64)
    inverse = ~source_transform
    col_float = inverse.a * longitude + inverse.b * latitude + inverse.c
    row_float = inverse.d * longitude + inverse.e * latitude + inverse.f
    finite = np.isfinite(row_float) & np.isfinite(col_float)
    rows = np.full(row_float.shape, -1, dtype=np.int64)
    cols = np.full(col_float.shape, -1, dtype=np.int64)
    rows[finite] = np.floor(row_float[finite]).astype(np.int64)
    cols[finite] = np.floor(col_float[finite]).astype(np.int64)
    valid = (
        finite
        & (rows >= 0)
        & (rows < source_height)
        & (cols >= 0)
        & (cols < source_width)
    )
    cells = np.full(rows.shape, -1, dtype=np.int64)
    cells[valid] = rows[valid] * int(source_width) + cols[valid]
    return cells


def _coalesce_pairs(keys: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if keys.size == 0:
        return keys.astype(np.int64), weights.astype(np.uint64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = np.asarray(keys, dtype=np.int64)[order]
    sorted_weights = np.asarray(weights, dtype=np.uint64)[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    return (
        sorted_keys[starts],
        np.add.reduceat(sorted_weights, starts, dtype=np.uint64),
    )


class _PairRuns:
    """Binary merge accumulator that never retains map-sized pixel records."""

    def __init__(self) -> None:
        self._levels: list[tuple[np.ndarray, np.ndarray] | None] = []

    def add(self, keys: np.ndarray, weights: np.ndarray) -> None:
        run = _coalesce_pairs(keys, weights)
        level = 0
        while True:
            if level == len(self._levels):
                self._levels.append(run)
                return
            prior = self._levels[level]
            if prior is None:
                self._levels[level] = run
                return
            run = _coalesce_pairs(
                np.concatenate((prior[0], run[0])),
                np.concatenate((prior[1], run[1])),
            )
            self._levels[level] = None
            level += 1

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        result: tuple[np.ndarray, np.ndarray] | None = None
        for run in self._levels:
            if run is None:
                continue
            if result is None:
                result = run
            else:
                result = _coalesce_pairs(
                    np.concatenate((result[0], run[0])),
                    np.concatenate((result[1], run[1])),
                )
        if result is None:
            return np.array([], dtype=np.int64), np.array([], dtype=np.uint64)
        return result


@dataclass(frozen=True)
class LocationOverlapAggregation:
    """Canonical location statistics produced from a reusable overlap index."""

    location_ids: np.ndarray
    raw_efficiency: np.ndarray
    viable_fraction: np.ndarray
    observed_fraction: np.ndarray
    extent: np.ndarray | None = None
    winner_code: np.ndarray | None = None
    extent_observed_fraction: np.ndarray | None = None

    @property
    def values(self) -> np.ndarray:
        """Compatibility alias for callers that expect a quantile ``values`` field."""

        return self.raw_efficiency


@dataclass(frozen=True)
class LocationOverlapIndex:
    """Sparse geodesic overlap between ownable locations and source cells."""

    location_ids: np.ndarray
    pair_location_index: np.ndarray
    source_cell_ids: np.ndarray
    pair_area_m2: np.ndarray
    total_location_area_m2: np.ndarray
    source_width: int
    source_height: int
    source_grid_hash: str
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        locations = np.asarray(self.location_ids)
        pair_locations = np.asarray(self.pair_location_index)
        cells = np.asarray(self.source_cell_ids)
        pair_area = np.asarray(self.pair_area_m2)
        total_area = np.asarray(self.total_location_area_m2)
        if locations.ndim != 1 or locations.dtype != np.dtype("uint32"):
            raise ValueError("location_ids must be a one-dimensional uint32 array")
        if locations.size and (
            np.any(locations == 0) or np.any(locations[1:] <= locations[:-1])
        ):
            raise ValueError("location_ids must be strictly increasing and nonzero")
        if pair_locations.ndim != 1:
            raise ValueError("pair_location_index must be one-dimensional")
        pair_count = pair_locations.size
        if any(array.ndim != 1 or array.size != pair_count for array in (cells, pair_area)):
            raise ValueError("pair arrays must be one-dimensional with equal lengths")
        if pair_locations.dtype != np.dtype("int32"):
            raise ValueError("pair_location_index must have dtype int32")
        if cells.dtype != np.dtype("int64"):
            raise ValueError("source_cell_ids must have dtype int64")
        if pair_area.dtype != np.dtype("uint64") or total_area.dtype != np.dtype("uint64"):
            raise ValueError("area arrays must have dtype uint64")
        if total_area.shape != locations.shape:
            raise ValueError("total_location_area_m2 must align with location_ids")
        if self.source_width <= 0 or self.source_height <= 0:
            raise ValueError("source dimensions must be positive")
        if pair_count:
            if np.any(pair_locations < 0) or np.any(pair_locations >= locations.size):
                raise ValueError("pair_location_index is out of range")
            if np.any(cells < 0) or np.any(cells >= self.source_width * self.source_height):
                raise ValueError("source_cell_ids is out of range")
            if np.any(pair_area == 0):
                raise ValueError("indexed overlap pairs must have positive area")
            pair_keys = pair_locations.astype(np.int64) * (
                self.source_width * self.source_height
            ) + cells
            if np.any(pair_keys[1:] <= pair_keys[:-1]):
                raise ValueError("overlap pairs must be strictly lexicographically sorted")
            covered = np.bincount(
                pair_locations,
                weights=pair_area.astype(np.float64),
                minlength=locations.size,
            ).astype(np.uint64)
            if np.any(covered > total_area):
                raise ValueError("on-source overlap exceeds total location map area")
        if len(str(self.source_grid_hash)) != 64:
            raise ValueError("source_grid_hash must be a SHA-256 digest")
        manifest_grid = self.manifest.get("input_profile", {}).get("source_grid")
        if manifest_grid is None or _mapping_hash(manifest_grid) != self.source_grid_hash:
            raise ValueError("source_grid_hash does not match the manifest source grid")

    @property
    def index_hash(self) -> str:
        return str(self.manifest["index_hash"])

    @property
    def profile_hash(self) -> str:
        return str(self.manifest["profile_hash"])

    def save(self, cache_dir: Path) -> Path:
        """Write mmap-friendly NPY arrays and publish the manifest last."""

        target = Path(cache_dir)
        target.mkdir(parents=True, exist_ok=True)
        for field, filename in ARRAY_FILENAMES.items():
            destination = target / filename
            temporary = target / f".{filename}.tmp-{os.getpid()}"
            with temporary.open("wb") as handle:
                np.save(handle, np.asarray(getattr(self, field)), allow_pickle=False)
            os.replace(temporary, destination)
        manifest_path = target / "manifest.json"
        temporary_manifest = target / f".manifest.json.tmp-{os.getpid()}"
        temporary_manifest.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_manifest, manifest_path)
        return target

    def aggregate(
        self,
        raw_efficiency_raster: Path,
        *,
        extent_raster: Path | None = None,
        winner_raster: Path | None = None,
        quantile: float = 0.75,
    ) -> LocationOverlapAggregation:
        return aggregate_location_overlap(
            self,
            raw_efficiency_raster,
            extent_raster=extent_raster,
            winner_raster=winner_raster,
            quantile=quantile,
        )


def _manifest_for_arrays(
    input_profile: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    profile_hash = _mapping_hash(input_profile)
    array_hashes = {name: _array_hash(value) for name, value in sorted(arrays.items())}
    index_hash = _mapping_hash(
        {
            "schema_version": INDEX_SCHEMA_VERSION,
            "profile_hash": profile_hash,
            "array_hashes": array_hashes,
        }
    )
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "algorithm": INDEX_ALGORITHM,
        "profile_hash": profile_hash,
        "input_profile": dict(input_profile),
        "array_hashes": array_hashes,
        "index_hash": index_hash,
        "statistics": {
            "locations": int(arrays["location_ids"].size),
            "overlap_pairs": int(arrays["source_cell_ids"].size),
            "total_location_area_m2": int(
                arrays["total_location_area_m2"].sum(dtype=np.uint64)
            ),
            "indexed_on_source_area_m2": int(arrays["pair_area_m2"].sum(dtype=np.uint64)),
        },
    }


def build_location_overlap_index(
    locations_png: Path,
    transform: Eu5CylindricalTransform,
    template_raster: Path,
    allowed_location_ids: Any,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    _prepared_input_profile: Mapping[str, Any] | None = None,
) -> LocationOverlapIndex:
    """Build a sparse index without ever materialising a full map-sized band."""

    if not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive integer, got {chunk_rows!r}")
    allowed = _normalise_allowed_ids(allowed_location_ids)
    locations_path = Path(locations_png)
    template_path = Path(template_raster)
    input_profile = (
        dict(_prepared_input_profile)
        if _prepared_input_profile is not None
        else _input_profile(locations_path, transform, template_path, allowed)
    )
    if input_profile.get("allowed_location_ids_sha256") != _array_hash(allowed):
        raise ValueError("prepared input profile does not match allowed_location_ids")

    with rasterio.open(template_path) as source:
        source_profile = _grid_profile(source)
        source_width = int(source.width)
        source_height = int(source.height)
        source_crs = source.crs
        assert source_crs is not None
        source_transform = source.transform
    if source_profile != input_profile.get("source_grid"):
        raise ValueError("prepared input profile does not match the template raster grid")
    source_cells = source_width * source_height
    if source_cells * int(allowed.size) > np.iinfo(np.int64).max:
        raise ValueError("location/source-cell key space exceeds int64")

    totals = np.zeros(allowed.size, dtype=np.uint64)
    runs = _PairRuns()
    with rasterio.open(locations_path) as locations:
        width = int(locations.width)
        height = int(locations.height)
        lon_factor, lat_factor = _pixel_axis_area_factors(transform, width, height)
        for y0 in range(0, height, chunk_rows):
            y1 = min(height, y0 + chunk_rows)
            ids = _read_location_id_window(locations, y0, y1)
            offsets, location_index = _allowed_indices(ids, allowed)
            if offsets.size == 0:
                continue
            local_y, x = np.divmod(offsets, width)
            y = local_y + y0
            pixel_area = np.rint(lat_factor[y] * lon_factor[x]).astype(np.uint64)
            positive_area = pixel_area > 0
            if not np.all(positive_area):
                location_index = location_index[positive_area]
                x = x[positive_area]
                y = y[positive_area]
                pixel_area = pixel_area[positive_area]
            if pixel_area.size == 0:
                continue
            totals += np.bincount(
                location_index,
                weights=pixel_area.astype(np.float64),
                minlength=allowed.size,
            ).astype(np.uint64)
            cells = _pixel_source_cells(
                x=x,
                y=y,
                transform=transform,
                source_crs=source_crs,
                source_transform=source_transform,
                source_width=source_width,
                source_height=source_height,
            )
            on_source = cells >= 0
            if np.any(on_source):
                keys = (
                    location_index[on_source].astype(np.int64) * source_cells
                    + cells[on_source]
                )
                runs.add(keys, pixel_area[on_source])

    pair_keys, pair_area = runs.finish()
    pair_location_index = (pair_keys // source_cells).astype(np.int32)
    cell_ids = (pair_keys % source_cells).astype(np.int64)
    arrays: dict[str, np.ndarray] = {
        "location_ids": allowed,
        "pair_location_index": pair_location_index,
        "source_cell_ids": cell_ids,
        "pair_area_m2": pair_area.astype(np.uint64, copy=False),
        "total_location_area_m2": totals,
    }
    manifest = _manifest_for_arrays(input_profile, arrays)
    return LocationOverlapIndex(
        **arrays,
        source_width=source_width,
        source_height=source_height,
        source_grid_hash=_mapping_hash(source_profile),
        manifest=manifest,
    )


def load_location_overlap_index(
    cache_dir: Path,
    *,
    validate_arrays: bool = True,
) -> LocationOverlapIndex:
    """Load and validate an mmap-backed overlap index from a cache directory."""

    root = Path(cache_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"overlap-index manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(f"unsupported overlap-index schema: {manifest.get('schema_version')!r}")
    if manifest.get("algorithm") != INDEX_ALGORITHM:
        raise ValueError(f"unsupported overlap-index algorithm: {manifest.get('algorithm')!r}")
    arrays: dict[str, np.ndarray] = {}
    for field, filename in ARRAY_FILENAMES.items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"overlap-index array not found: {path}")
        arrays[field] = np.load(path, mmap_mode="r", allow_pickle=False)
    input_profile = manifest["input_profile"]
    source_grid = input_profile["source_grid"]
    index = LocationOverlapIndex(
        **arrays,
        source_width=int(source_grid["width"]),
        source_height=int(source_grid["height"]),
        source_grid_hash=_mapping_hash(source_grid),
        manifest=manifest,
    )
    expected_profile_hash = _mapping_hash(input_profile)
    if expected_profile_hash != index.profile_hash:
        raise ValueError("overlap-index input profile hash does not match its manifest")
    if validate_arrays:
        actual_hashes = {
            name: _array_hash(value) for name, value in sorted(arrays.items())
        }
        if actual_hashes != manifest.get("array_hashes"):
            raise ValueError("overlap-index array hash mismatch")
        actual_index_hash = _mapping_hash(
            {
                "schema_version": INDEX_SCHEMA_VERSION,
                "profile_hash": expected_profile_hash,
                "array_hashes": actual_hashes,
            }
        )
        if actual_index_hash != index.index_hash:
            raise ValueError("overlap-index hash mismatch")
    return index


def load_or_build_location_overlap_index(
    cache_dir: Path,
    locations_png: Path,
    transform: Eu5CylindricalTransform,
    template_raster: Path,
    allowed_location_ids: Any,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    rebuild: bool = False,
) -> LocationOverlapIndex:
    """Reuse a compatible cache or rebuild it when any semantic input changes."""

    allowed = _normalise_allowed_ids(allowed_location_ids)
    expected_profile = _input_profile(
        Path(locations_png), transform, Path(template_raster), allowed
    )
    expected_hash = _mapping_hash(expected_profile)
    manifest_path = Path(cache_dir) / "manifest.json"
    if manifest_path.exists() and not rebuild:
        cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached_manifest.get("profile_hash") == expected_hash:
            return load_location_overlap_index(cache_dir)
    built = build_location_overlap_index(
        locations_png,
        transform,
        template_raster,
        allowed,
        chunk_rows=chunk_rows,
        _prepared_input_profile=expected_profile,
    )
    built.save(cache_dir)
    return load_location_overlap_index(cache_dir)


def write_location_value_raster(
    locations_png: Path,
    output_path: Path,
    location_ids: Any,
    values: Any,
    *,
    description: str | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> Path:
    """Paint one value per location without allocating a full-map id array."""

    if not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    raw_ids = np.asarray(location_ids)
    ids = _normalise_allowed_ids(raw_ids)
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size != raw_ids.size:
        raise ValueError("values must be one-dimensional and align with location_ids")
    if ids.size != raw_ids.size:
        raise ValueError("location_ids must not contain duplicates")
    # The normalized identifiers are sorted for ``searchsorted``. Keep the
    # values attached to their identifiers when callers supply an unsorted
    # mapping, otherwise valid inputs could silently paint the wrong values.
    order = np.argsort(raw_ids.astype(np.uint32), kind="stable")
    data = data[order]
    if np.any(~np.isfinite(data)):
        raise ValueError("location raster values must be finite")
    source_path = Path(locations_png)
    destination_path = Path(output_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_path) as source:
        profile = {
            "driver": "GTiff",
            "width": int(source.width),
            "height": int(source.height),
            "count": 1,
            "dtype": "float32",
            "crs": EU5_MAP_CRS,
            "transform": map_affine(int(source.height)),
            "nodata": np.nan,
            "compress": "lzw",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        with rasterio.open(destination_path, "w", **profile) as destination:
            for y0 in range(0, source.height, chunk_rows):
                y1 = min(source.height, y0 + chunk_rows)
                location_window = _read_location_id_window(source, y0, y1)
                flat = location_window.reshape(-1)
                positions = np.searchsorted(ids, flat)
                inside = positions < ids.size
                matched = np.zeros(flat.shape, dtype=bool)
                matched[inside] = ids[positions[inside]] == flat[inside]
                painted = np.full(flat.shape, np.nan, dtype=np.float32)
                painted[matched] = data[positions[matched]].astype(np.float32)
                destination.write(
                    painted.reshape(y1 - y0, source.width),
                    1,
                    window=Window(0, y0, source.width, y1 - y0),
                )
            if description:
                destination.set_band_description(1, description)
    return destination_path


def _read_compatible_band(index: LocationOverlapIndex, path: Path) -> np.ndarray:
    raster_path = Path(path)
    if not raster_path.exists():
        raise FileNotFoundError(f"indexed raster not found: {raster_path}")
    with rasterio.open(raster_path) as dataset:
        grid = _grid_profile(dataset)
        if _mapping_hash(grid) != index.source_grid_hash:
            raise ValueError(f"raster grid does not match overlap index: {raster_path}")
        values = dataset.read(1).astype(np.float64, copy=False)
        nodata = dataset.nodata
    if nodata is not None:
        if math.isfinite(float(nodata)):
            values = np.where(values == float(nodata), np.nan, values)
        else:
            values = np.where(np.isfinite(values), values, np.nan)
    return values.reshape(-1)


def _pair_boundaries(pair_location_index: np.ndarray, n_locations: int) -> np.ndarray:
    counts = np.bincount(pair_location_index, minlength=n_locations)
    return np.r_[0, np.cumsum(counts, dtype=np.int64)]


def _upper_tail_winner(
    winner_values: np.ndarray,
    efficiency_values: np.ndarray,
    areas: np.ndarray,
    threshold: float,
) -> np.uint32:
    rounded = np.rint(winner_values)
    integral = np.isfinite(winner_values) & (np.abs(winner_values - rounded) <= 1e-6)
    use = (
        integral
        & (rounded > 0)
        & (rounded <= np.iinfo(np.uint32).max)
        & np.isfinite(efficiency_values)
        & (efficiency_values > 0)
        & (efficiency_values >= threshold)
    )
    if not np.any(use):
        return np.uint32(0)
    codes = rounded[use].astype(np.uint32)
    weights = areas[use].astype(np.uint64, copy=False)
    unique, inverse = np.unique(codes, return_inverse=True)
    totals = np.zeros(unique.size, dtype=np.uint64)
    np.add.at(totals, inverse, weights)
    # np.unique sorts codes, and argmax returns the first maximum: smallest
    # component code wins an exact area tie.
    return unique[int(np.argmax(totals))]


def aggregate_location_overlap(
    index: LocationOverlapIndex,
    raw_efficiency_raster: Path,
    *,
    extent_raster: Path | None = None,
    winner_raster: Path | None = None,
    quantile: float = 0.75,
) -> LocationOverlapAggregation:
    """Aggregate indexed rasters without expanding them onto the EU5 map.

    Efficiency is the geodesic weighted quantile of positive observed source
    cells. ``viable_fraction`` is positive area / observed efficiency area;
    ``observed_fraction`` is observed efficiency area / the full location map
    area, including pixels that fall outside the source grid.  Extent is a
    separate geodesic area-weighted mean. ``extent_observed_fraction`` reports
    the finite extent area against the full location map area, so callers can
    reject partial diagnostic coverage instead of silently renormalizing it.
    Winner provenance is the component with greatest area among cells at or
    above the location's quantile, with the smallest numeric code breaking
    exact ties.
    """

    q = float(quantile)
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError(f"quantile must be in [0, 1], got {quantile!r}")
    raw = _read_compatible_band(index, raw_efficiency_raster)
    extent_values = (
        _read_compatible_band(index, extent_raster) if extent_raster is not None else None
    )
    winner_values = (
        _read_compatible_band(index, winner_raster) if winner_raster is not None else None
    )
    count = index.location_ids.size
    efficiency = np.full(count, np.nan, dtype=np.float64)
    viable_fraction = np.zeros(count, dtype=np.float64)
    observed_fraction = np.zeros(count, dtype=np.float64)
    extent = np.full(count, np.nan, dtype=np.float64) if extent_values is not None else None
    extent_observed_fraction = (
        np.zeros(count, dtype=np.float64) if extent_values is not None else None
    )
    winner = np.zeros(count, dtype=np.uint32) if winner_values is not None else None
    boundaries = _pair_boundaries(index.pair_location_index, count)
    for location_index in range(count):
        start = int(boundaries[location_index])
        end = int(boundaries[location_index + 1])
        total_area = int(index.total_location_area_m2[location_index])
        if end <= start or total_area <= 0:
            continue
        cells = index.source_cell_ids[start:end]
        areas = index.pair_area_m2[start:end]
        raw_values = raw[cells]
        observed = np.isfinite(raw_values)
        observed_area = int(areas[observed].sum(dtype=np.uint64))
        observed_fraction[location_index] = observed_area / total_area
        viable = observed & (raw_values > 0)
        viable_area = int(areas[viable].sum(dtype=np.uint64))
        if observed_area:
            viable_fraction[location_index] = viable_area / observed_area
            if viable_area:
                threshold = weighted_quantile(raw_values[viable], areas[viable], q)
                efficiency[location_index] = threshold
                if winner is not None and winner_values is not None:
                    winner[location_index] = _upper_tail_winner(
                        winner_values[cells], raw_values, areas, threshold
                    )
            else:
                efficiency[location_index] = 0.0
        if extent is not None and extent_values is not None:
            source_extent = extent_values[cells]
            extent_observed = np.isfinite(source_extent)
            extent_area = int(areas[extent_observed].sum(dtype=np.uint64))
            assert extent_observed_fraction is not None
            extent_observed_fraction[location_index] = extent_area / total_area
            if extent_area:
                extent[location_index] = float(
                    np.sum(
                        source_extent[extent_observed]
                        * areas[extent_observed].astype(np.float64),
                        dtype=np.float64,
                    )
                    / extent_area
                )
    return LocationOverlapAggregation(
        location_ids=np.asarray(index.location_ids),
        raw_efficiency=efficiency,
        viable_fraction=viable_fraction,
        observed_fraction=observed_fraction,
        extent=extent,
        winner_code=winner,
        extent_observed_fraction=extent_observed_fraction,
    )
