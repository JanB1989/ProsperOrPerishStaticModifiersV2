"""Post-score HYDE and historical-availability diagnostics.

The values built here are deliberately namespaced as audit data.  This module
does not import or call the canonical farmed-good surface/scoring pipeline, and
its output can only be joined to the long diagnostic export after scores have
already been calculated.

HYDE cropland is reported as the overlap-area-weighted fraction of each EU5
location's *observed land*.  HYDE stores square kilometres of cropland per
five-arc-minute cell, so the source value is first divided by that cell's
geodesic area.  Historical availability is the overlap-area-weighted share of
observed 1337 regions in which at least one mapped component of a good was
available.  Components without a researched availability entry never become
zero evidence silently: component coverage and explicit missing flags travel
with every row.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl
import rasterio
import yaml

from popsm.availability import Availability, load_availability
from popsm.efficiency import geodesic_row_areas
from popsm.gaez import repo_root, resolve_path
from popsm.location_exports import FARMED_GOODS
from popsm.location_overlap import LocationOverlapIndex, geographic_grid_hash


DEFAULT_CONFIG_PATH = Path("config/trade_goods/audits.yaml")
DEFAULT_OUTPUT_DIR = Path("data/output_data/trade_goods/location_efficiency/audits")
AUDIT_SCHEMA_VERSION = 1
MISSING_POLICIES = frozenset({"error", "flags"})

LOCATION_COLUMN = "location_tag"
GOOD_COLUMN = "eu5_good"
AUDIT_COLUMNS: tuple[str, ...] = (
    LOCATION_COLUMN,
    GOOD_COLUMN,
    "hyde_cropland_fraction_1300",
    "hyde_observed_fraction",
    "hyde_missing_flag",
    "hyde_status",
    "history_available_fraction_1337",
    "history_observed_fraction",
    "history_component_coverage_fraction",
    "history_mapped_component_count",
    "history_total_component_count",
    "history_missing_flag",
    "history_status",
    "audit_missing_flag",
    "audit_status",
)
AUDIT_DTYPES: Mapping[str, pl.DataType] = {
    LOCATION_COLUMN: pl.Utf8,
    GOOD_COLUMN: pl.Utf8,
    "hyde_cropland_fraction_1300": pl.Float64,
    "hyde_observed_fraction": pl.Float64,
    "hyde_missing_flag": pl.Boolean,
    "hyde_status": pl.Utf8,
    "history_available_fraction_1337": pl.Float64,
    "history_observed_fraction": pl.Float64,
    "history_component_coverage_fraction": pl.Float64,
    "history_mapped_component_count": pl.UInt16,
    "history_total_component_count": pl.UInt16,
    "history_missing_flag": pl.Boolean,
    "history_status": pl.Utf8,
    "audit_missing_flag": pl.Boolean,
    "audit_status": pl.Utf8,
}
FRACTION_COLUMNS: tuple[str, ...] = (
    "hyde_cropland_fraction_1300",
    "hyde_observed_fraction",
    "history_available_fraction_1337",
    "history_observed_fraction",
    "history_component_coverage_fraction",
)
FLAG_COLUMNS: tuple[str, ...] = (
    "hyde_missing_flag",
    "history_missing_flag",
    "audit_missing_flag",
)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_sha256(frame: pl.DataFrame) -> str:
    """Hash a frame's deterministic, lossless logical CSV representation."""

    buffer = io.BytesIO()
    # Arrow IPC can preserve implementation-specific buffer layout even after
    # rechunking. Seventeen decimal digits round-trip Float64 values exactly,
    # while CSV makes the hash independent of Arrow/Parquet physical buffers.
    frame.write_csv(buffer, float_precision=17)
    return sha256(buffer.getvalue()).hexdigest()


def _display_path(root: Path, path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


@dataclass(frozen=True)
class AuditLayerConfig:
    """Tracked inputs and fail-closed policy for diagnostic audit layers."""

    path: Path
    hyde_cropland_raster: Path
    hyde_requested_year: int
    hyde_source_year: int
    hyde_units: str
    hyde_missing_policy: str
    availability_dir: Path
    history_year: int
    history_missing_policy: str
    good_config_dir: Path
    output_dir: Path
    minimum_observed_fraction: float
    maximum_fraction_tolerance: float

    def __post_init__(self) -> None:
        for label, policy in (
            ("hyde missing policy", self.hyde_missing_policy),
            ("history missing policy", self.history_missing_policy),
        ):
            if policy not in MISSING_POLICIES:
                raise ValueError(
                    f"{label} must be one of {sorted(MISSING_POLICIES)}, got {policy!r}"
                )
        if not 0.0 <= self.minimum_observed_fraction <= 1.0:
            raise ValueError("minimum_observed_fraction must be within 0..1")
        if (
            not math.isfinite(self.maximum_fraction_tolerance)
            or self.maximum_fraction_tolerance < 0
        ):
            raise ValueError("maximum_fraction_tolerance must be finite and nonnegative")
        if self.hyde_requested_year <= 0 or self.hyde_source_year <= 0:
            raise ValueError("HYDE requested/source years must be positive CE years")
        if self.history_year <= 0:
            raise ValueError("history year must be a positive CE year")
        if not self.hyde_units:
            raise ValueError("HYDE source units must be declared")

    @classmethod
    def load(
        cls,
        root: Path | None = None,
        path: Path | None = None,
    ) -> "AuditLayerConfig":
        project_root = Path(root or repo_root())
        config_path = (
            resolve_path(project_root, str(path))
            if path is not None
            else project_root / DEFAULT_CONFIG_PATH
        )
        if not config_path.exists():
            raise FileNotFoundError(f"audit-layer config not found: {config_path}")
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
        if int(raw.get("schema_version", 0)) != AUDIT_SCHEMA_VERSION:
            raise ValueError(
                f"{config_path}: schema_version must be {AUDIT_SCHEMA_VERSION}"
            )
        hyde = raw.get("hyde_cropland") or {}
        history = raw.get("historical_availability") or {}
        return cls(
            path=config_path,
            hyde_cropland_raster=resolve_path(
                project_root,
                str(
                    hyde.get(
                        "raster", "data/output_data/hyde_3_5/cropland_1337.tif"
                    )
                ),
            ),
            hyde_requested_year=int(hyde.get("requested_year", 1337)),
            hyde_source_year=int(hyde.get("source_year", 1300)),
            hyde_units=str(hyde.get("units", "km²")).strip(),
            hyde_missing_policy=str(hyde.get("missing_policy", "error")).strip().lower(),
            availability_dir=resolve_path(
                project_root,
                str(history.get("directory", "config/availability")),
            ),
            history_year=int(history.get("year", 1337)),
            history_missing_policy=str(
                history.get("missing_policy", "error")
            ).strip().lower(),
            good_config_dir=resolve_path(
                project_root,
                str(
                    history.get(
                        "good_config_dir", "config/trade_goods/crops"
                    )
                ),
            ),
            output_dir=resolve_path(
                project_root,
                str(raw.get("output_dir", DEFAULT_OUTPUT_DIR.as_posix())),
            ),
            minimum_observed_fraction=float(
                raw.get("minimum_observed_fraction", 0.999999)
            ),
            maximum_fraction_tolerance=float(
                raw.get("maximum_fraction_tolerance", 1.0e-6)
            ),
        )


@dataclass(frozen=True)
class GoodHistoryMapping:
    good: str
    total_components: int
    mapped_component_codes: tuple[str, ...]
    unmapped_component_ids: tuple[str, ...]

    @property
    def mapped_components(self) -> int:
        return len(self.mapped_component_codes)

    @property
    def coverage_fraction(self) -> float:
        if self.total_components <= 0:
            return 0.0
        return self.mapped_components / self.total_components


@dataclass(frozen=True)
class AuditLayerBundle:
    table: pl.DataFrame
    manifest: Mapping[str, Any]


@dataclass(frozen=True)
class WrittenAuditLayers:
    parquet: Path
    csv: Path
    manifest: Path


def _normalise_locations(
    locations: pl.DataFrame,
    index: LocationOverlapIndex,
) -> pl.DataFrame:
    required = {LOCATION_COLUMN, "color_id"}
    missing = sorted(required - set(locations.columns))
    if missing:
        raise ValueError(f"location reference missing columns: {', '.join(missing)}")
    selected = locations.select(LOCATION_COLUMN, "color_id").with_columns(
        pl.col(LOCATION_COLUMN).cast(pl.Utf8, strict=True),
        pl.col("color_id").cast(pl.UInt32, strict=True),
    )
    if selected.null_count().sum_horizontal().item() != 0:
        raise ValueError("location reference contains null location tags or colors")
    if selected.get_column(LOCATION_COLUMN).str.strip_chars().eq("").any():
        raise ValueError("location reference contains an empty location tag")
    if selected.get_column(LOCATION_COLUMN).n_unique() != selected.height:
        raise ValueError("location reference contains duplicate location tags")
    if selected.get_column("color_id").n_unique() != selected.height:
        raise ValueError("location reference contains duplicate map colors")
    selected = selected.sort("color_id")
    colors = selected.get_column("color_id").to_numpy().astype(np.uint32, copy=False)
    if not np.array_equal(colors, np.asarray(index.location_ids)):
        raise ValueError(
            "location reference colors must exactly match the overlap-index locations"
        )
    return selected


def _read_compatible_raster(
    index: LocationOverlapIndex,
    path: Path,
) -> tuple[np.ndarray, rasterio.Affine, Mapping[str, str], float | int | None]:
    if geographic_grid_hash(path) != index.source_grid_hash:
        raise ValueError(f"audit raster grid does not match overlap index: {path}")
    with rasterio.open(path) as source:
        values = source.read(1).astype(np.float64, copy=False)
        transform = source.transform
        tags = source.tags()
        nodata = source.nodata
    return values, transform, tags, nodata


def _nodata_to_nan(values: np.ndarray, nodata: float | int | None) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if nodata is None:
        return result
    if math.isfinite(float(nodata)):
        return np.where(result == float(nodata), np.nan, result)
    return np.where(np.isfinite(result), result, np.nan)


def _aggregate_weighted_mean(
    index: LocationOverlapIndex,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    expected = index.source_width * index.source_height
    if flat.size != expected:
        raise ValueError(f"audit raster has {flat.size} cells, expected {expected}")
    cells = np.asarray(index.source_cell_ids)
    locations = np.asarray(index.pair_location_index)
    weights = np.asarray(index.pair_area_m2, dtype=np.float64)
    samples = flat[cells]
    observed = np.isfinite(samples)
    count = index.location_ids.size
    observed_area = np.bincount(
        locations[observed], weights=weights[observed], minlength=count
    )
    numerator = np.bincount(
        locations[observed],
        weights=samples[observed] * weights[observed],
        minlength=count,
    )
    mean = np.zeros(count, dtype=np.float64)
    np.divide(numerator, observed_area, out=mean, where=observed_area > 0)
    observed_fraction = np.zeros(count, dtype=np.float64)
    totals = np.asarray(index.total_location_area_m2, dtype=np.float64)
    np.divide(
        observed_area,
        totals,
        out=observed_fraction,
        where=totals > 0,
    )
    return mean, np.clip(observed_fraction, 0.0, 1.0)


def _hyde_values(
    config: AuditLayerConfig,
    index: LocationOverlapIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    count = index.location_ids.size
    source_hashes: dict[str, str] = {}
    path = config.hyde_cropland_raster
    if not path.exists():
        if config.hyde_missing_policy == "error":
            raise FileNotFoundError(f"HYDE cropland audit raster not found: {path}")
        return (
            np.zeros(count, dtype=np.float64),
            np.zeros(count, dtype=np.float64),
            np.ones(count, dtype=bool),
            np.full(count, "missing_source", dtype=object),
            source_hashes,
        )

    values, transform, tags, nodata = _read_compatible_raster(index, path)
    expected_tags = {
        "requested_year": str(config.hyde_requested_year),
        "hyde_year": str(config.hyde_source_year),
        "units": config.hyde_units,
    }
    mismatches = {
        key: (tags.get(key), expected)
        for key, expected in expected_tags.items()
        if tags.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"{path}: HYDE provenance tag mismatch: {mismatches}")
    if transform.b != 0 or transform.d != 0 or transform.a == 0 or transform.e == 0:
        raise ValueError(f"{path}: HYDE audit requires a regular north-up grid")
    values = _nodata_to_nan(values, nodata)
    finite = np.isfinite(values)
    tolerance = config.maximum_fraction_tolerance
    if np.any(values[finite] < -tolerance):
        raise ValueError(f"{path}: HYDE cropland contains negative square kilometres")
    row_centres = transform.f + (np.arange(index.source_height) + 0.5) * transform.e
    row_area_km2 = geodesic_row_areas(
        row_centres,
        abs(transform.e),
        abs(transform.a),
    ) / 1_000_000.0
    fractions = values / row_area_km2[:, None]
    if np.any(fractions[finite] > 1.0 + tolerance):
        maximum = float(np.nanmax(fractions))
        raise ValueError(
            f"{path}: HYDE cropland exceeds geodesic cell area (max fraction {maximum})"
        )
    fractions[finite] = np.clip(fractions[finite], 0.0, 1.0)
    mean, observed = _aggregate_weighted_mean(index, fractions)
    missing = observed < config.minimum_observed_fraction
    status = np.full(count, "complete", dtype=object)
    status[(observed > 0) & missing] = "partial_spatial_coverage"
    status[observed == 0] = "unobserved"
    source_hashes[str(path)] = _file_sha256(path)
    return mean, observed, missing, status, source_hashes


def _availability_sources(config: AuditLayerConfig) -> tuple[Availability | None, dict[str, str]]:
    paths = tuple(
        config.availability_dir / name
        for name in ("regions.yaml", "crops.yaml", "regions.tif")
    )
    absent = [path for path in paths if not path.exists()]
    if absent:
        if config.history_missing_policy == "error":
            raise FileNotFoundError(
                "historical-availability audit inputs not found: "
                + ", ".join(str(path) for path in absent)
            )
        return None, {str(path): _file_sha256(path) for path in paths if path.exists()}
    try:
        availability = load_availability(config.availability_dir)
    except SystemExit as exc:
        raise ValueError(f"invalid historical-availability inputs: {exc}") from exc
    if availability.year != config.history_year:
        raise ValueError(
            f"{config.availability_dir}: availability year {availability.year} "
            f"does not match configured {config.history_year}"
        )
    return availability, {str(path): _file_sha256(path) for path in paths}


def _load_good_history_mappings(
    config: AuditLayerConfig,
    availability: Availability | None,
) -> tuple[dict[str, GoodHistoryMapping], dict[str, str]]:
    if not config.good_config_dir.exists():
        raise FileNotFoundError(
            f"farmed-good config directory not found: {config.good_config_dir}"
        )
    documents: dict[str, tuple[Path, Mapping[str, Any]]] = {}
    for path in sorted(config.good_config_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        good = str(raw.get("eu5_good") or "").strip()
        if good:
            if good in documents:
                raise ValueError(f"duplicate farmed-good history config for {good}")
            documents[good] = (path, raw)
    expected = set(FARMED_GOODS)
    actual = set(documents)
    if actual != expected:
        raise ValueError(
            "historical audit requires exactly the 25 farmed-good configs "
            f"(missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)})"
        )

    known_codes = set(availability.crops) if availability is not None else set()
    mappings: dict[str, GoodHistoryMapping] = {}
    hashes: dict[str, str] = {}
    for good in FARMED_GOODS:
        path, raw = documents[good]
        components = raw.get("components") or []
        if not isinstance(components, list) or not components:
            raise ValueError(f"{path}: audit mapping requires nonempty components")
        if len(components) > np.iinfo(np.uint16).max:
            raise ValueError(f"{path}: too many components for the audit schema")
        mapped: list[str] = []
        unmapped: list[str] = []
        seen_ids: set[str] = set()
        for index, component in enumerate(components):
            if not isinstance(component, Mapping):
                raise ValueError(f"{path}: components[{index}] must be a mapping")
            component_id = str(component.get("id") or "").strip()
            if not component_id or component_id in seen_ids:
                raise ValueError(f"{path}: component ids must be nonempty and unique")
            seen_ids.add(component_id)
            code = str(component.get("gaez_crop") or "").strip().upper()
            if code and code in known_codes:
                mapped.append(code)
            else:
                unmapped.append(component_id)
        mappings[good] = GoodHistoryMapping(
            good=good,
            total_components=len(components),
            mapped_component_codes=tuple(mapped),
            unmapped_component_ids=tuple(unmapped),
        )
        hashes[str(path)] = _file_sha256(path)
    return mappings, hashes


def _history_region_areas(
    index: LocationOverlapIndex,
    availability: Availability,
) -> tuple[np.ndarray, np.ndarray]:
    values, _, _, nodata = _read_compatible_raster(index, availability.regions_path)
    if nodata is not None and math.isfinite(float(nodata)):
        values = np.where(values == float(nodata), 0.0, values)
    values = np.where(np.isfinite(values), values, 0.0)
    rounded = np.rint(values)
    if np.any(np.abs(values - rounded) > 1.0e-9):
        raise ValueError(f"{availability.regions_path}: region ids must be integers")
    region_ids = rounded.astype(np.int16)
    known_ids = np.array(sorted(availability.id_to_key), dtype=np.int16)
    unknown = np.setdiff1d(np.unique(region_ids[region_ids > 0]), known_ids)
    if unknown.size:
        raise ValueError(
            f"{availability.regions_path}: unknown positive region ids {unknown.tolist()}"
        )

    cells = np.asarray(index.source_cell_ids)
    location_index = np.asarray(index.pair_location_index)
    weights = np.asarray(index.pair_area_m2, dtype=np.float64)
    sampled = region_ids.reshape(-1)[cells]
    positions = np.searchsorted(known_ids, sampled)
    inside = positions < known_ids.size
    observed = np.zeros(sampled.shape, dtype=bool)
    observed[inside] = known_ids[positions[inside]] == sampled[inside]
    region_count = known_ids.size
    keys = location_index[observed].astype(np.int64) * region_count + positions[observed]
    totals = np.bincount(
        keys,
        weights=weights[observed],
        minlength=index.location_ids.size * region_count,
    ).reshape(index.location_ids.size, region_count)
    observed_area = totals.sum(axis=1)
    total_location_area = np.asarray(index.total_location_area_m2, dtype=np.float64)
    observed_fraction = np.zeros(index.location_ids.size, dtype=np.float64)
    np.divide(
        observed_area,
        total_location_area,
        out=observed_fraction,
        where=total_location_area > 0,
    )
    return totals, np.clip(observed_fraction, 0.0, 1.0)


def _history_values(
    config: AuditLayerConfig,
    index: LocationOverlapIndex,
    availability: Availability | None,
    mappings: Mapping[str, GoodHistoryMapping],
) -> dict[str, dict[str, np.ndarray]]:
    count = index.location_ids.size
    if availability is None:
        return {
            good: {
                "available": np.zeros(count, dtype=np.float64),
                "observed": np.zeros(count, dtype=np.float64),
                "missing": np.ones(count, dtype=bool),
                "status": np.full(count, "missing_source", dtype=object),
            }
            for good in FARMED_GOODS
        }

    region_areas, observed = _history_region_areas(index, availability)
    observed_area = region_areas.sum(axis=1)
    known_ids = np.array(sorted(availability.id_to_key), dtype=np.int16)
    result: dict[str, dict[str, np.ndarray]] = {}
    for good in FARMED_GOODS:
        mapping = mappings[good]
        allowed: set[int] = set()
        for code in mapping.mapped_component_codes:
            allowed.update(availability.crops[code].allowed_ids)
        columns = np.flatnonzero(np.isin(known_ids, np.array(sorted(allowed))))
        available_area = (
            region_areas[:, columns].sum(axis=1)
            if columns.size
            else np.zeros(count, dtype=np.float64)
        )
        available = np.zeros(count, dtype=np.float64)
        np.divide(
            available_area,
            observed_area,
            out=available,
            where=observed_area > 0,
        )
        if mapping.mapped_components == 0:
            base_status = "missing_component_mapping"
        elif mapping.mapped_components < mapping.total_components:
            base_status = "partial_component_mapping"
        else:
            base_status = "complete"
        status = np.full(count, base_status, dtype=object)
        spatial_missing = observed < config.minimum_observed_fraction
        if base_status == "complete":
            status[(observed > 0) & spatial_missing] = "partial_spatial_coverage"
            status[observed == 0] = "unobserved"
        else:
            status[(observed > 0) & spatial_missing] = (
                base_status + "+partial_spatial_coverage"
            )
            status[observed == 0] = base_status + "+unobserved"
        result[good] = {
            "available": np.clip(available, 0.0, 1.0),
            "observed": observed,
            "missing": (
                spatial_missing | (mapping.mapped_components < mapping.total_components)
            ),
            "status": status,
        }
    return result


def validate_audit_table(
    table: pl.DataFrame,
    *,
    expected_location_tags: Sequence[str],
    expected_goods: Sequence[str] = FARMED_GOODS,
) -> pl.DataFrame:
    """Validate a complete, null-free location/good audit table."""

    if tuple(table.columns) != AUDIT_COLUMNS:
        raise ValueError(
            "audit table columns must exactly match the standard schema; "
            f"got {table.columns}"
        )
    if table.schema != AUDIT_DTYPES:
        raise ValueError(
            "audit table dtypes must exactly match the standard schema; "
            f"got {table.schema}"
        )
    if table.null_count().sum_horizontal().item() != 0:
        raise ValueError("audit table contains unexplained null values")
    locations = tuple(sorted({str(value) for value in expected_location_tags}))
    goods = tuple(expected_goods)
    if len(locations) != len(expected_location_tags):
        raise ValueError("expected_location_tags must be unique")
    if len(goods) != len(set(goods)):
        raise ValueError("expected_goods must be unique")
    expected_rows = len(locations) * len(goods)
    if table.height != expected_rows:
        raise ValueError(
            f"audit table must contain {expected_rows} location/good rows, got {table.height}"
        )
    if table.select(LOCATION_COLUMN, GOOD_COLUMN).unique().height != table.height:
        raise ValueError("audit table contains duplicate location/good rows")
    actual_locations = set(table.get_column(LOCATION_COLUMN).to_list())
    actual_goods = set(table.get_column(GOOD_COLUMN).to_list())
    if actual_locations != set(locations) or actual_goods != set(goods):
        raise ValueError(
            "audit table key domain mismatch "
            f"(missing locations={sorted(set(locations) - actual_locations)[:5]}, "
            f"extra locations={sorted(actual_locations - set(locations))[:5]}, "
            f"missing goods={sorted(set(goods) - actual_goods)}, "
            f"extra goods={sorted(actual_goods - set(goods))})"
        )
    expected_keys = pl.DataFrame({LOCATION_COLUMN: list(locations)}).join(
        pl.DataFrame({GOOD_COLUMN: list(goods)}), how="cross"
    )
    missing_keys = expected_keys.join(
        table.select(LOCATION_COLUMN, GOOD_COLUMN),
        on=[LOCATION_COLUMN, GOOD_COLUMN],
        how="anti",
    )
    if missing_keys.height:
        raise ValueError(
            "audit table is missing location/good rows: "
            f"{missing_keys.head(5).to_dicts()}"
        )
    for column in FRACTION_COLUMNS:
        invalid = table.filter(
            pl.col(column).is_nan()
            | pl.col(column).is_infinite()
            | (pl.col(column) < 0.0)
            | (pl.col(column) > 1.0)
        )
        if invalid.height:
            raise ValueError(f"{column} must contain finite values within 0..1")
    if table.filter(
        (pl.col("history_mapped_component_count") < 0)
        | (pl.col("history_total_component_count") <= 0)
        | (
            pl.col("history_mapped_component_count")
            > pl.col("history_total_component_count")
        )
    ).height:
        raise ValueError("history component counts are invalid")
    expected_coverage = (
        pl.col("history_mapped_component_count").cast(pl.Float64)
        / pl.col("history_total_component_count").cast(pl.Float64)
    )
    if table.filter(
        (pl.col("history_component_coverage_fraction") - expected_coverage).abs()
        > 1.0e-12
    ).height:
        raise ValueError("history component coverage does not match component counts")
    for column in ("hyde_status", "history_status", "audit_status"):
        if table.filter(pl.col(column).str.strip_chars() == "").height:
            raise ValueError(f"{column} contains an empty status")
    if table.filter(
        pl.col("audit_missing_flag")
        != (pl.col("hyde_missing_flag") | pl.col("history_missing_flag"))
    ).height:
        raise ValueError("audit_missing_flag must be the union of layer missing flags")
    if table.filter(
        pl.col("audit_status")
        != pl.when(pl.col("audit_missing_flag"))
        .then(pl.lit("incomplete"))
        .otherwise(pl.lit("complete"))
    ).height:
        raise ValueError("audit_status does not match audit_missing_flag")
    return table.sort(LOCATION_COLUMN, GOOD_COLUMN)


def build_farmed_good_audit_layers(
    index: LocationOverlapIndex,
    locations: pl.DataFrame,
    *,
    root: Path | None = None,
    config_path: Path | None = None,
) -> AuditLayerBundle:
    """Build complete HYDE/history diagnostics for all 25 farmed goods."""

    project_root = Path(root or repo_root())
    config = AuditLayerConfig.load(project_root, config_path)
    location_reference = _normalise_locations(locations, index)
    tags = location_reference.get_column(LOCATION_COLUMN).to_list()

    hyde, hyde_observed, hyde_missing, hyde_status, hyde_hashes = _hyde_values(
        config, index
    )
    availability, availability_hashes = _availability_sources(config)
    mappings, good_config_hashes = _load_good_history_mappings(
        config, availability
    )
    history = _history_values(config, index, availability, mappings)

    frames: list[pl.DataFrame] = []
    for good in FARMED_GOODS:
        mapping = mappings[good]
        good_history = history[good]
        audit_missing = hyde_missing | good_history["missing"]
        frames.append(
            pl.DataFrame(
                {
                    LOCATION_COLUMN: tags,
                    GOOD_COLUMN: [good] * len(tags),
                    "hyde_cropland_fraction_1300": hyde,
                    "hyde_observed_fraction": hyde_observed,
                    "hyde_missing_flag": hyde_missing,
                    "hyde_status": hyde_status,
                    "history_available_fraction_1337": good_history["available"],
                    "history_observed_fraction": good_history["observed"],
                    "history_component_coverage_fraction": np.full(
                        len(tags), mapping.coverage_fraction, dtype=np.float64
                    ),
                    "history_mapped_component_count": np.full(
                        len(tags), mapping.mapped_components, dtype=np.uint16
                    ),
                    "history_total_component_count": np.full(
                        len(tags), mapping.total_components, dtype=np.uint16
                    ),
                    "history_missing_flag": good_history["missing"],
                    "history_status": good_history["status"],
                    "audit_missing_flag": audit_missing,
                    "audit_status": np.where(
                        audit_missing, "incomplete", "complete"
                    ),
                },
                schema=AUDIT_DTYPES,
            )
        )
    table = validate_audit_table(
        pl.concat(frames, how="vertical_relaxed"),
        expected_location_tags=tags,
    )

    source_hashes = {
        **hyde_hashes,
        **availability_hashes,
        **good_config_hashes,
    }
    mapping_manifest = {
        good: {
            "total_components": mapping.total_components,
            "mapped_components": mapping.mapped_components,
            "component_coverage_fraction": mapping.coverage_fraction,
            "mapped_component_codes": list(mapping.mapped_component_codes),
            "unmapped_component_ids": list(mapping.unmapped_component_ids),
        }
        for good, mapping in mappings.items()
    }
    manifest: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "namespace": "post_score_diagnostics_only",
        "canonical_independence": {
            "may_feed_scores": False,
            "join_stage": "after_normalization",
            "enforcement": (
                "This module has no canonical scoring entry point; every output "
                "column is prefixed audit_, hyde_, or history_."
            ),
        },
        "goods": list(FARMED_GOODS),
        "location_count": len(tags),
        "record_count": table.height,
        "columns": list(AUDIT_COLUMNS),
        "hyde": {
            "requested_year": config.hyde_requested_year,
            "source_year": config.hyde_source_year,
            "source_unit": config.hyde_units + " per source cell",
            "output_unit": "fraction_of_observed_location_land",
            "formula": (
                "area_weighted_mean(hyde_cropland_km2 / "
                "geodesic_source_cell_km2)"
            ),
            "missing_policy": config.hyde_missing_policy,
            "missing_row_count": int(table.get_column("hyde_missing_flag").sum()),
        },
        "history": {
            "year": config.history_year,
            "output_unit": "fraction_of_observed_location_regions",
            "formula": (
                "area(allowed region for any mapped component) / "
                "area(observed agricultural regions)"
            ),
            "component_mapping_policy": (
                "GAEZ component codes with researched availability entries; "
                "unmapped components produce explicit partial/missing flags"
            ),
            "missing_policy": config.history_missing_policy,
            "missing_row_count": int(
                table.get_column("history_missing_flag").sum()
            ),
            "component_mappings": mapping_manifest,
        },
        "minimum_observed_fraction": config.minimum_observed_fraction,
        "hashes": {
            "audit_config_sha256": _file_sha256(config.path),
            "overlap_index_sha256": index.index_hash,
            "location_reference_sha256": _frame_sha256(location_reference),
            "sources": {
                _display_path(project_root, Path(path)): digest
                for path, digest in sorted(source_hashes.items())
            },
            "audit_table_sha256": _frame_sha256(table),
        },
    }
    return AuditLayerBundle(table=table, manifest=manifest)


def _write_atomic_frame(
    frame: pl.DataFrame,
    path: Path,
    *,
    format_name: str,
) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if format_name == "parquet":
        frame.write_parquet(temporary)
    elif format_name == "csv":
        frame.write_csv(temporary)
    else:  # pragma: no cover - internal programmer error
        raise ValueError(f"unknown frame format {format_name}")
    os.replace(temporary, path)


def write_audit_layers(
    bundle: AuditLayerBundle,
    output_dir: Path,
    *,
    stem: str = "farmed_good_audits",
) -> WrittenAuditLayers:
    """Write reusable audit diagnostics and a checksum-bearing manifest."""

    if not stem or Path(stem).name != stem:
        raise ValueError("audit output stem must be a file-name component")
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    parquet = target / f"{stem}.parquet"
    csv = target / f"{stem}.csv"
    manifest_path = target / f"{stem}.manifest.json"
    _write_atomic_frame(bundle.table, parquet, format_name="parquet")
    _write_atomic_frame(bundle.table, csv, format_name="csv")
    manifest = json.loads(json.dumps(bundle.manifest))
    manifest["artifacts"] = {
        "parquet": {"name": parquet.name, "sha256": _file_sha256(parquet)},
        "csv": {"name": csv.name, "sha256": _file_sha256(csv)},
    }
    temporary = manifest_path.with_name(
        f".{manifest_path.name}.tmp-{os.getpid()}"
    )
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
    return WrittenAuditLayers(parquet=parquet, csv=csv, manifest=manifest_path)


def load_audit_layers(
    path: Path,
    *,
    expected_location_tags: Sequence[str],
    expected_goods: Sequence[str] = FARMED_GOODS,
    manifest_path: Path | None = None,
) -> AuditLayerBundle:
    """Load and validate a complete precomputed audit artifact.

    Supplying the writer's manifest makes this a checksum- and provenance-
    validated interface suitable for the standard combined export.  Omitting
    it still performs strict schema, key-domain, range, and missing-state
    validation, which is useful for tests and deliberate external audits.
    """

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"audit table not found: {source}")
    if source.suffix.lower() == ".parquet":
        table = pl.read_parquet(source)
        artifact_kind = "parquet"
    elif source.suffix.lower() == ".csv":
        table = pl.read_csv(source, schema_overrides={
            "history_mapped_component_count": pl.UInt16,
            "history_total_component_count": pl.UInt16,
        })
        artifact_kind = "csv"
    else:
        raise ValueError("audit table must be CSV or Parquet")
    table = validate_audit_table(
        table,
        expected_location_tags=expected_location_tags,
        expected_goods=expected_goods,
    )

    manifest: Mapping[str, Any]
    if manifest_path is None:
        manifest = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "hashes": {"audit_table_sha256": _frame_sha256(table)},
        }
    else:
        manifest_file = Path(manifest_path)
        if not manifest_file.exists():
            raise FileNotFoundError(f"audit manifest not found: {manifest_file}")
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if int(raw.get("schema_version", 0)) != AUDIT_SCHEMA_VERSION:
            raise ValueError("audit manifest schema version mismatch")
        artifact = (raw.get("artifacts") or {}).get(artifact_kind) or {}
        if artifact.get("name") != source.name:
            raise ValueError("audit manifest artifact name does not match the table")
        if artifact.get("sha256") != _file_sha256(source):
            raise ValueError("audit table file checksum does not match its manifest")
        expected_table_hash = (raw.get("hashes") or {}).get("audit_table_sha256")
        if expected_table_hash != _frame_sha256(table):
            raise ValueError("audit table logical hash does not match its manifest")
        if raw.get("goods") != list(expected_goods):
            raise ValueError("audit manifest farmed-good domain mismatch")
        if int(raw.get("location_count", -1)) != len(expected_location_tags):
            raise ValueError("audit manifest location count mismatch")
        manifest = raw
    return AuditLayerBundle(table=table, manifest=manifest)


def audit_source_hashes(bundle: AuditLayerBundle) -> dict[str, str]:
    """Flatten the bundle's immutable input hashes for a parent manifest."""

    hashes = bundle.manifest.get("hashes") or {}
    result = {
        "audit_table": str(hashes.get("audit_table_sha256") or ""),
        "audit_config": str(hashes.get("audit_config_sha256") or ""),
        "audit_overlap_index": str(hashes.get("overlap_index_sha256") or ""),
        "audit_location_reference": str(
            hashes.get("location_reference_sha256") or ""
        ),
    }
    for name, digest in (hashes.get("sources") or {}).items():
        result[f"audit_source:{name}"] = str(digest)
    return {key: value for key, value in sorted(result.items()) if value}
