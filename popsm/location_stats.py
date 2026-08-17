from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from popsm.eu5_map import (
    Eu5MapConfig,
    allocate_stack_to_locations,
    default_config_path as eu5_map_config_path,
    location_ids,
    map_size,
    ownable_location_colors,
    ownable_location_frame,
    source_cells_for_map,
)
from popsm.gaez import repo_root
from popsm.pfy import (
    DAYS_PER_YEAR,
    PfyConfig,
    SOURCE_KCAL_STEM,
    STEP_KINDS,
    default_config_path as pfy_config_path,
    load_source_kcal,
    water_raster_path,
)

DEFAULT_GROUP = "macro_region"
TOTAL_LABEL = "ALL"
OTHER_LABEL = "other"
STAT_NAMES = ("count", "min", "max", "mean", "median", "sum")


def painted_location_values(ids: np.ndarray, values: np.ndarray) -> pl.DataFrame:
    """One finite value per painted location id (id 0 is skipped)."""

    if ids.shape != values.shape:
        raise ValueError(f"shape mismatch: ids {ids.shape} vs values {values.shape}")
    ids_flat = np.asarray(ids).reshape(-1)
    vals_flat = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(vals_flat) & (ids_flat != 0)
    ids_ok = ids_flat[finite]
    vals_ok = vals_flat[finite]
    if ids_ok.size == 0:
        return pl.DataFrame({"color_id": np.array([], dtype=np.uint32), "value": np.array([], dtype=np.float64)})
    unique, index = np.unique(ids_ok, return_index=True)
    return pl.DataFrame(
        {
            "color_id": unique.astype(np.uint32, copy=False),
            "value": vals_ok[index],
        }
    )


def group_location_stats(
    locations: pl.DataFrame,
    values: pl.DataFrame,
    by: str = DEFAULT_GROUP,
) -> pl.DataFrame:
    """min/max/mean/median/count/sum of location values grouped by a parquet column."""

    if "color_id" not in locations.columns:
        raise ValueError("locations frame needs color_id")
    if by not in locations.columns:
        raise ValueError(f"no column {by!r} in labeling baseline ({', '.join(locations.columns)})")
    joined = locations.join(values, on="color_id", how="inner")
    schema = {
        by: pl.Utf8,
        "count": pl.UInt32,
        "min": pl.Float64,
        "max": pl.Float64,
        "mean": pl.Float64,
        "median": pl.Float64,
        "sum": pl.Float64,
    }
    if joined.is_empty():
        return pl.DataFrame(schema=schema)
    labeled = joined.with_columns(pl.col(by).fill_null("(none)").cast(pl.Utf8).alias(by))
    aggs = [
        pl.len().cast(pl.UInt32).alias("count"),
        pl.col("value").min().alias("min"),
        pl.col("value").max().alias("max"),
        pl.col("value").mean().alias("mean"),
        pl.col("value").median().alias("median"),
        pl.col("value").sum().alias("sum"),
    ]
    grouped = labeled.group_by(by).agg(aggs).sort(by)
    total = labeled.select([pl.lit(TOTAL_LABEL).alias(by), *aggs])
    return pl.concat([grouped, total], how="vertical")


def format_stats_table(frame: pl.DataFrame, by: str = DEFAULT_GROUP) -> str:
    columns = [by, *STAT_NAMES]
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"stats table missing columns: {', '.join(missing)}")
    rows = frame.select(columns).to_dicts()
    texts = [
        [
            str(row[by]),
            f"{int(row['count']):,}",
            f"{row['min']:,.1f}",
            f"{row['max']:,.1f}",
            f"{row['mean']:,.1f}",
            f"{row['median']:,.1f}",
            f"{row['sum']:,.1f}",
        ]
        for row in rows
    ]
    headers = list(columns)
    widths = [len(name) for name in headers]
    for line in texts:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: list[str]) -> str:
        parts: list[str] = []
        for i, cell in enumerate(cells):
            parts.append(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]))
        return "  ".join(parts)

    lines = [fmt(headers), fmt(["-" * width for width in widths])]
    lines.extend(fmt(line) for line in texts)
    return "\n".join(lines) + "\n"


def default_location_raster(root: Path | None = None) -> Path:
    root = root or repo_root()
    config = PfyConfig.load(pfy_config_path(), root)
    for step in config.steps:
        if step.kind in STEP_KINDS:
            return config.output_dir / step.output
    return config.output_dir / "population_capacity.tif"


def load_painted_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read(1)
        nodata = src.nodata
    values = np.asarray(data, dtype=np.float64)
    if nodata is not None and np.isfinite(nodata):
        values = np.where(values == nodata, np.nan, values)
    return values


def ids_matching_raster(
    locations_png: Path,
    shape: tuple[int, int],
    scale: float = 1.0,
) -> np.ndarray:
    native_width, native_height = map_size(locations_png, 1.0)
    if shape == (native_height, native_width):
        return location_ids(locations_png, scale=1.0)
    scaled_width, scaled_height = map_size(locations_png, scale)
    if shape == (scaled_height, scaled_width):
        return location_ids(locations_png, scale=scale)
    raise ValueError(
        f"raster {shape[0]}x{shape[1]} does not match locations.png "
        f"{native_height}x{native_width} or scale={scale} {scaled_height}x{scaled_width}"
    )


def location_stats(
    raster: Path,
    *,
    baseline: Path,
    locations_png: Path,
    by: str = DEFAULT_GROUP,
    scale: float = 1.0,
) -> pl.DataFrame:
    values = load_painted_raster(raster)
    ids = ids_matching_raster(locations_png, values.shape, scale)
    return group_location_stats(
        ownable_location_frame(baseline),
        painted_location_values(ids, values),
        by,
    )


def default_source_raster(root: Path | None = None) -> Path:
    root = root or repo_root()
    config = PfyConfig.load(pfy_config_path(), root)
    if not config.water_management:
        raise FileNotFoundError("config/pfy.yaml has no water_management")
    return water_raster_path(config.output_dir, SOURCE_KCAL_STEM, config.water_management[0])


def group_source_shares(
    locations: pl.DataFrame,
    values: pl.DataFrame,
    by: str = DEFAULT_GROUP,
    *,
    min_share: float = 0.0,
) -> pl.DataFrame:
    """kcal and row-percent by geography and calorie source."""

    if "color_id" not in locations.columns:
        raise ValueError("locations frame needs color_id")
    if by not in locations.columns:
        raise ValueError(f"no column {by!r} in labeling baseline ({', '.join(locations.columns)})")
    if "source" not in values.columns or "value" not in values.columns:
        raise ValueError("source values need source and value columns")
    schema = {
        by: pl.Utf8,
        "source": pl.Utf8,
        "kcal": pl.Float64,
        "pct": pl.Float64,
    }
    if values.is_empty():
        return pl.DataFrame(schema=schema)
    joined = locations.join(values, on="color_id", how="inner")
    if joined.is_empty():
        return pl.DataFrame(schema=schema)
    labeled = joined.with_columns(
        pl.col(by).fill_null("(none)").cast(pl.Utf8).alias(by),
        pl.col("source").cast(pl.Utf8),
        pl.col("value").cast(pl.Float64).alias("kcal"),
    )
    grouped = labeled.group_by(by, "source").agg(pl.col("kcal").sum())
    total = labeled.group_by("source").agg(
        pl.lit(TOTAL_LABEL).alias(by),
        pl.col("kcal").sum(),
    )
    long = pl.concat([grouped, total.select(grouped.columns)], how="vertical")
    if min_share > 0:
        all_kcal = long.filter(pl.col(by) == TOTAL_LABEL)
        world = float(all_kcal.get_column("kcal").sum())
        if world > 0:
            keep = set(
                all_kcal.filter(pl.col("kcal") / world * 100.0 >= min_share)
                .get_column("source")
                .to_list()
            )
            long = (
                long.with_columns(
                    pl.when(pl.col("source").is_in(sorted(keep)))
                    .then(pl.col("source"))
                    .otherwise(pl.lit(OTHER_LABEL))
                    .alias("source")
                )
                .group_by(by, "source")
                .agg(pl.col("kcal").sum())
            )
    row_total = long.group_by(by).agg(pl.col("kcal").sum().alias("row_kcal"))
    long = long.join(row_total, on=by).with_columns(
        pl.when(pl.col("row_kcal") > 0)
        .then(pl.col("kcal") / pl.col("row_kcal") * 100.0)
        .otherwise(pl.lit(0.0))
        .alias("pct")
    )
    return long.select(by, "source", "kcal", "pct")


def format_source_table(
    frame: pl.DataFrame,
    by: str = DEFAULT_GROUP,
    *,
    denom: float,
) -> str:
    columns = [by, "source", "kcal", "pct"]
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"source table missing columns: {', '.join(missing)}")
    if denom <= 0:
        raise ValueError("kcal per person per year must be positive")
    if frame.is_empty():
        return f"{by}  people\n"

    all_rows = frame.filter(pl.col(by) == TOTAL_LABEL)
    source_order = (
        all_rows.sort("kcal", descending=True).get_column("source").to_list()
        if not all_rows.is_empty()
        else frame.get_column("source").unique().sort().to_list()
    )
    if OTHER_LABEL in source_order:
        source_order = [name for name in source_order if name != OTHER_LABEL] + [OTHER_LABEL]

    groups = [name for name in frame.get_column(by).unique(maintain_order=True).to_list() if name != TOTAL_LABEL]
    groups = sorted(groups)
    groups.append(TOTAL_LABEL)

    lookup: dict[tuple[str, str], tuple[float, float]] = {}
    people_by_group: dict[str, float] = {}
    for row in frame.select(columns).to_dicts():
        group = str(row[by])
        source = str(row["source"])
        kcal = float(row["kcal"])
        lookup[(group, source)] = (kcal, float(row["pct"]))
        people_by_group[group] = people_by_group.get(group, 0.0) + kcal / denom

    headers = [by, "people", *source_order]
    texts: list[list[str]] = []
    for group in groups:
        if group not in people_by_group and group != TOTAL_LABEL:
            continue
        line = [group, f"{people_by_group.get(group, 0.0):,.0f}"]
        for source in source_order:
            pct = lookup.get((group, source), (0.0, 0.0))[1]
            line.append(f"{pct:.1f}%")
        texts.append(line)

    widths = [len(name) for name in headers]
    for line in texts:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: list[str]) -> str:
        parts: list[str] = []
        for i, cell in enumerate(cells):
            parts.append(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]))
        return "  ".join(parts)

    lines = [fmt(headers), fmt(["-" * width for width in widths])]
    lines.extend(fmt(line) for line in texts)
    return "\n".join(lines) + "\n"


def location_source_stats(
    raster: Path,
    *,
    baseline: Path,
    locations_png: Path,
    transform,
    by: str = DEFAULT_GROUP,
    min_share: float = 0.0,
    scale: float = 1.0,
) -> pl.DataFrame:
    if scale != 1.0:
        raise ValueError("source stats need native locations.png (scale=1)")
    _codes, names, stack = load_source_kcal(raster)
    ids = location_ids(locations_png, scale=1.0)
    height, width = ids.shape
    src_rows, src_cols = source_cells_for_map(raster, transform, width, height)
    allocated = allocate_stack_to_locations(
        ids,
        src_rows,
        src_cols,
        stack,
        ownable_ids=ownable_location_colors(baseline),
    )
    labels = pl.DataFrame(
        {
            "source_index": np.arange(len(names), dtype=np.uint32),
            "source": names,
        }
    )
    values = allocated.join(labels, on="source_index", how="left").select(
        "color_id",
        pl.col("source").fill_null(pl.col("source_index").cast(pl.Utf8)),
        "value",
    )
    return group_source_shares(
        ownable_location_frame(baseline),
        values,
        by,
        min_share=min_share,
    )


def run(
    *,
    raster: Path | None = None,
    by: str = DEFAULT_GROUP,
    root: Path | None = None,
    map_config: Eu5MapConfig | None = None,
) -> pl.DataFrame:
    root = root or repo_root()
    raster = raster or default_location_raster(root)
    if not raster.exists():
        raise FileNotFoundError(f"raster not found: {raster} (run compute-pfy first)")
    loaded_map = map_config
    if loaded_map is None:
        path = eu5_map_config_path(root)
        if not path.exists():
            raise FileNotFoundError(f"EU5 map config not found: {path}")
        loaded_map = Eu5MapConfig.load(path, root)
    return location_stats(
        raster,
        baseline=loaded_map.labeling_baseline,
        locations_png=loaded_map.locations_png,
        by=by,
        scale=loaded_map.scale,
    )


def run_sources(
    *,
    raster: Path | None = None,
    by: str = DEFAULT_GROUP,
    min_share: float = 0.0,
    root: Path | None = None,
    map_config: Eu5MapConfig | None = None,
) -> tuple[pl.DataFrame, float]:
    root = root or repo_root()
    pfy = PfyConfig.load(pfy_config_path(), root)
    raster = raster or default_source_raster(root)
    if not raster.exists():
        raise FileNotFoundError(
            f"source raster not found: {raster} (run compute-pfy first)"
        )
    loaded_map = map_config
    if loaded_map is None:
        path = eu5_map_config_path(root)
        if not path.exists():
            raise FileNotFoundError(f"EU5 map config not found: {path}")
        loaded_map = Eu5MapConfig.load(path, root)
    table = location_source_stats(
        raster,
        baseline=loaded_map.labeling_baseline,
        locations_png=loaded_map.locations_png,
        transform=loaded_map.transform,
        by=by,
        min_share=min_share,
    )
    denom = float(pfy.kcal_per_person_per_day) * DAYS_PER_YEAR
    return table, denom
