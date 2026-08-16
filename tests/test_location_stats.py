from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from popsm.cli import main_pfy_stats
from popsm.eu5_map import hex_to_rgb_int, location_ids, ownable_location_frame
from popsm.location_stats import (
    DEFAULT_GROUP,
    TOTAL_LABEL,
    format_stats_table,
    group_location_stats,
    location_stats,
    painted_location_values,
)

RED = 0xFF0000
GREEN = 0x00FF00
BLUE = 0x0000FF


def _write_rgb_png(path: Path, colors: np.ndarray) -> Path:
    red = ((colors >> 16) & 0xFF).astype(np.uint8)
    green = ((colors >> 8) & 0xFF).astype(np.uint8)
    blue = (colors & 0xFF).astype(np.uint8)
    rgb = np.stack([red, green, blue])
    profile = {
        "driver": "PNG",
        "width": colors.shape[1],
        "height": colors.shape[0],
        "count": 3,
        "dtype": "uint8",
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(rgb)
    return path


def _write_float_tif(path: Path, values: np.ndarray) -> Path:
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": "float32",
        "nodata": np.nan,
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(np.asarray(values, dtype=np.float32), 1)
    return path


def _write_baseline(path: Path) -> Path:
    pl.DataFrame(
        {
            "location_tag": ["a", "b", "c", "sea"],
            "location_hex": ["#ff0000", "#00ff00", "#0000ff", "#010101"],
            "macro_region": ["europe", "europe", "africa", "europe"],
            "region": ["france", "italy", "mali", "ocean"],
            "raw_material": ["wheat", "wine", "gold", ""],
        }
    ).write_parquet(path)
    return path


def test_painted_location_values_one_per_id() -> None:
    ids = np.array([[RED, RED], [GREEN, 0]], dtype=np.uint32)
    values = np.array([[10.0, 10.0], [30.0, np.nan]], dtype=np.float64)
    frame = painted_location_values(ids, values)
    by_id = {int(row["color_id"]): row["value"] for row in frame.to_dicts()}
    assert by_id == {RED: 10.0, GREEN: 30.0}


def test_group_stats_per_macro_region() -> None:
    locations = pl.DataFrame(
        {
            "color_id": np.array([RED, GREEN, BLUE], dtype=np.uint32),
            "macro_region": ["europe", "europe", "africa"],
        }
    )
    values = pl.DataFrame(
        {
            "color_id": np.array([RED, GREEN, BLUE], dtype=np.uint32),
            "value": [10.0, 30.0, 20.0],
        }
    )
    stats = group_location_stats(locations, values, by="macro_region")
    rows = {row["macro_region"]: row for row in stats.to_dicts()}
    assert rows["africa"]["count"] == 1
    assert rows["africa"]["min"] == 20.0
    assert rows["africa"]["max"] == 20.0
    assert rows["africa"]["mean"] == 20.0
    assert rows["africa"]["median"] == 20.0
    assert rows["africa"]["sum"] == 20.0
    assert rows["europe"]["count"] == 2
    assert rows["europe"]["min"] == 10.0
    assert rows["europe"]["max"] == 30.0
    assert rows["europe"]["mean"] == 20.0
    assert rows["europe"]["median"] == 20.0
    assert rows["europe"]["sum"] == 40.0
    assert rows[TOTAL_LABEL]["count"] == 3
    assert rows[TOTAL_LABEL]["sum"] == 60.0
    assert list(stats.get_column("macro_region"))[-1] == TOTAL_LABEL


def test_format_stats_table_aligns_columns() -> None:
    frame = pl.DataFrame(
        {
            "macro_region": ["africa", TOTAL_LABEL],
            "count": [1, 1],
            "min": [20.0, 20.0],
            "max": [20.0, 20.0],
            "mean": [20.0, 20.0],
            "median": [20.0, 20.0],
            "sum": [20.0, 20.0],
        }
    )
    text = format_stats_table(frame, by="macro_region")
    assert "macro_region" in text.splitlines()[0]
    assert "median" in text
    assert "africa" in text
    assert TOTAL_LABEL in text


def test_location_stats_skips_non_ownable(tmp_path: Path) -> None:
    png = _write_rgb_png(
        tmp_path / "locations.png",
        np.array([[RED, GREEN], [BLUE, 0x010101]], dtype=np.uint32),
    )
    raster = _write_float_tif(
        tmp_path / "population_capacity.tif",
        np.array([[10.0, 30.0], [20.0, 99.0]], dtype=np.float32),
    )
    baseline = _write_baseline(tmp_path / "baseline.parquet")
    assert hex_to_rgb_int("#ff0000") == RED
    assert set(ownable_location_frame(baseline).get_column("color_id").to_list()) == {
        RED,
        GREEN,
        BLUE,
    }
    np.testing.assert_array_equal(location_ids(png)[0], [RED, GREEN])
    stats = location_stats(raster, baseline=baseline, locations_png=png, by="macro_region")
    rows = {row["macro_region"]: row for row in stats.to_dicts()}
    assert rows["europe"]["count"] == 2
    assert rows["europe"]["sum"] == 40.0
    assert rows["africa"]["sum"] == 20.0
    assert rows[TOTAL_LABEL]["count"] == 3


def test_pfy_stats_cli_prints_table(tmp_path: Path, capsys) -> None:
    png = _write_rgb_png(
        tmp_path / "locations.png",
        np.array([[RED, GREEN], [BLUE, 0]], dtype=np.uint32),
    )
    raster = _write_float_tif(
        tmp_path / "population_capacity.tif",
        np.array([[10.0, 30.0], [20.0, np.nan]], dtype=np.float32),
    )
    baseline = _write_baseline(tmp_path / "baseline.parquet")
    main_pfy_stats(
        [
            str(raster),
            "--by",
            "macro_region",
            "--locations",
            str(png),
            "--baseline",
            str(baseline),
        ]
    )
    text = capsys.readouterr().out
    assert "europe" in text
    assert "africa" in text
    assert DEFAULT_GROUP in text.splitlines()[0]
