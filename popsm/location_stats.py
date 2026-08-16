from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from popsm.eu5_map import (
    Eu5MapConfig,
    default_config_path as eu5_map_config_path,
    location_ids,
    map_size,
    ownable_location_frame,
)
from popsm.gaez import repo_root
from popsm.pfy import PfyConfig, STEP_KINDS, default_config_path as pfy_config_path

DEFAULT_GROUP = "macro_region"
TOTAL_LABEL = "ALL"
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
