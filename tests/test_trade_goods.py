from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.eu5_map import EU5_MAP_CRS, Eu5CylindricalTransform, Eu5MapConfig
from popsm.trade_goods import (
    PipelineStep,
    TradeGoodClimate,
    TradeGoodConfig,
    plan_water,
    reduce_yields,
    run,
    sanitize_yield,
)


def _climate(tmp_path: Path) -> TradeGoodClimate:
    return TradeGoodClimate(
        gaez_root=tmp_path,
        time_period="HP0120",
        climate_model="AGERA5",
        scenario="HIST",
        cropland_raster=tmp_path / "lc02.tif",
    )


def _config(tmp_path: Path, **overrides: object) -> TradeGoodConfig:
    values: dict[str, object] = {
        "eu5_good": "coffee",
        "category": "crops",
        "output_dir": tmp_path / "out" / "coffee",
        "gaez_crops": ("COF",),
        "path": tmp_path / "coffee.yaml",
        "source": "gaez_ycx",
        "reduce": "max",
        "mask": "none",
        "water_management": ("LRLM", "HRLM"),
        "fallback_water_management": None,
    }
    values.update(overrides)
    return TradeGoodConfig(**values)  # type: ignore[arg-type]


def _write_ycx(
    tmp_path: Path,
    crop: str,
    water: str,
    values: np.ndarray,
    *,
    nodata: float | None = None,
    origin: tuple[float, float] = (0.0, 1.0),
) -> Path:
    folder = tmp_path / "DATA" / "GAEZ-V5" / "MAPSET" / "RES05-YCX"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.{crop}.{water}.tif"
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(origin[0], origin[1], 1.0, 1.0),
        "nodata": nodata if nodata is not None else np.nan,
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(values.astype(np.float32), 1)
    return path


def test_sanitize_yield_turns_nonpositive_and_nodata_into_nan() -> None:
    data = np.array([[10.0, 0.0, -1.0, 999.0]], dtype=np.float32)
    out = sanitize_yield(data, nodata=999.0)
    np.testing.assert_allclose(out[0, 0], 10.0)
    assert np.isnan(out[0, 1])
    assert np.isnan(out[0, 2])
    assert np.isnan(out[0, 3])


def test_reduce_yields_max_and_first() -> None:
    a = np.array([[1.0, np.nan, 3.0]], dtype=np.float32)
    b = np.array([[2.0, 4.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(reduce_yields([a, b], "max"), [[2.0, 4.0, 3.0]])
    np.testing.assert_allclose(reduce_yields([a, b], "first"), a)


def test_plan_water_finds_crop_and_reports_missing(tmp_path: Path) -> None:
    _write_ycx(tmp_path, "COF", "HRLM", np.array([[1.0]], dtype=np.float32))
    climate = _climate(tmp_path)
    config = _config(tmp_path, gaez_crops=("COF", "TEA"))
    found = plan_water(config, climate, "HRLM")
    assert [layer.crop for layer in found.used] == ["COF"]
    assert found.missing == ["TEA"]
    assert found.output == config.output_dir / "coffee_HRLM.tif"

    missing = plan_water(config, climate, "LRLM")
    assert missing.used == []
    assert missing.missing == ["COF", "TEA"]


def test_run_writes_max_yield_and_skips_missing_water(tmp_path: Path) -> None:
    _write_ycx(
        tmp_path,
        "COF",
        "HRLM",
        np.array([[10.0, 0.0], [20.0, 5.0]], dtype=np.float32),
    )
    climate = _climate(tmp_path)
    config = _config(tmp_path)
    written = run(config, climate)
    assert len(written) == 1
    assert written[0] == config.output_dir / "coffee_HRLM.tif"
    with rasterio.open(written[0]) as src:
        data = src.read(1)
    np.testing.assert_allclose(data[0, 0], 10.0)
    assert np.isnan(data[0, 1])
    np.testing.assert_allclose(data[1], [20.0, 5.0])
    assert written[0].with_suffix(".qml").exists()


def test_run_water_filter_rejects_unlisted_code(tmp_path: Path) -> None:
    climate = _climate(tmp_path)
    config = _config(tmp_path, water_management=("HRLM",))
    with pytest.raises(SystemExit, match="not in"):
        run(config, climate, waters=["LRLM"])


def test_run_reduce_max_across_crops(tmp_path: Path) -> None:
    _write_ycx(tmp_path, "COF", "HRLM", np.array([[1.0, 5.0]], dtype=np.float32))
    _write_ycx(tmp_path, "TEA", "HRLM", np.array([[4.0, 2.0]], dtype=np.float32))
    climate = _climate(tmp_path)
    config = _config(
        tmp_path,
        gaez_crops=("COF", "TEA"),
        water_management=("HRLM",),
    )
    written = run(config, climate)
    with rasterio.open(written[0]) as src:
        np.testing.assert_allclose(src.read(1), [[4.0, 5.0]])


def test_plan_uses_fallback_water(tmp_path: Path) -> None:
    _write_ycx(tmp_path, "COF", "HRLM", np.array([[1.0]], dtype=np.float32))
    climate = _climate(tmp_path)
    config = _config(tmp_path, fallback_water_management="HRLM")
    plan = plan_water(config, climate, "LRLM")
    assert plan.used[0].path.name.endswith("COF.HRLM.tif")
    assert plan.used[0].water_management == "HRLM"


def _offset_transform() -> Eu5CylindricalTransform:
    return Eu5CylindricalTransform(
        lon_coefficients=(100.0, 1.0),
        lat_coefficients=(50.0, -1.0, 0.0, 0.0),
        x_mean=0.0,
        y_mean=0.0,
        x_scale=1.0,
        y_scale=1.0,
        calibration_source_sha256="a" * 64,
    )


def _write_locations_png(path: Path) -> None:
    rgb = np.stack(
        [
            np.array([[255, 0], [255, 0]], dtype=np.uint8),
            np.array([[0, 255], [0, 255]], dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
        ]
    )
    profile = {
        "driver": "PNG",
        "width": 2,
        "height": 2,
        "count": 3,
        "dtype": "uint8",
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(rgb)


def test_run_writes_location_mean_modifier(tmp_path: Path) -> None:
    _write_ycx(
        tmp_path,
        "COF",
        "HRLM",
        np.full((4, 4), 10.0, dtype=np.float32),
        origin=(100.0, 50.0),
    )
    png = tmp_path / "locations.png"
    _write_locations_png(png)
    baseline = tmp_path / "locations_with_raw_material.parquet"
    pl.DataFrame(
        {
            "location_tag": ["red", "green"],
            "location_hex": ["#ff0000", "#00ff00"],
            "raw_material": ["coffee", "wheat"],
        }
    ).write_parquet(baseline)
    climate = _climate(tmp_path)
    config = _config(
        tmp_path,
        water_management=("HRLM",),
        steps=(
            PipelineStep(
                kind="location_mean",
                input="first",
                output="output_modifier.tif",
                statistic="mean",
            ),
        ),
    )
    eu5 = Eu5MapConfig(
        vanilla_root=tmp_path,
        locations_png=png,
        output_dir=tmp_path / "eu5",
        scale=1.0,
        transform=_offset_transform(),
        labeling_baseline=baseline,
    )
    written = run(config, climate, eu5_map=eu5)
    modifier = config.output_dir / "output_modifier.tif"
    assert modifier in written
    with rasterio.open(modifier) as src:
        assert src.crs == EU5_MAP_CRS
        data = src.read(1)
    np.testing.assert_allclose(data, np.full((2, 2), 10.0), atol=1e-5)
    assert modifier.with_suffix(".qml").exists()
