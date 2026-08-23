from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.environmental_inputs import (
    materialize_constant_from_template,
    materialize_effective_precipitation,
    materialize_gaez_soil_response,
)


def _raster(path: Path, values: np.ndarray, *, dtype: str = "float32") -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(-180.0, 90.0, 1 / 120, 1 / 120),
        nodata=255 if dtype == "uint8" else -9999.0,
    ) as destination:
        destination.write(values.astype(dtype), 1)
    return path


def test_soil_classes_aggregate_to_aligned_five_minute_response(tmp_path: Path) -> None:
    raw = np.ones((20, 20), dtype=np.uint8)
    raw[:10, 10:] = 10
    raw[10:, :10] = 11
    raw[10:, 10:] = 5
    source = _raster(tmp_path / "sq0.tif", raw, dtype="uint8")
    output = tmp_path / "soil.tif"
    materialize_gaez_soil_response(
        source_path=source,
        output_path=output,
        class_midpoints={code: code / 10 - 0.05 for code in range(1, 11)},
        evidence_ids=["soil-fixture"],
    )
    with rasterio.open(output) as raster:
        values = raster.read(1, masked=True)
        assert raster.shape == (2, 2)
        assert raster.res == (1 / 12, 1 / 12)
        assert values[0, 0] == np.float32(0.05)
        assert values[0, 1] == np.float32(0.95)
        assert values.mask[1, 0]
        assert values[1, 1] == pytest.approx(0.45)
    manifest = json.loads(output.with_suffix(".tif.json").read_text())
    assert manifest["evidence_ids"] == ["soil-fixture"]


def test_effective_precipitation_and_constant_preserve_grid(tmp_path: Path) -> None:
    source = _raster(
        tmp_path / "precip.tif",
        np.array([[120.0, 900.0], [1200.0, -9999.0]], dtype=np.float32),
    )
    effective = tmp_path / "effective.tif"
    requirement = tmp_path / "requirement.tif"
    materialize_effective_precipitation(
        source_path=source,
        output_path=effective,
        evidence_ids=["rain-fixture"],
    )
    materialize_constant_from_template(
        template_path=source,
        output_path=requirement,
        value=1500.0,
        evidence_ids=["water-fixture"],
    )
    with rasterio.open(effective) as raster:
        values = raster.read(1, masked=True)
        assert values[0, 0] == 0.0
        assert values[0, 1] == 420.0
        assert values[1, 0] == 660.0
        assert values.mask[1, 1]
    with rasterio.open(requirement) as raster:
        values = raster.read(1, masked=True)
        assert np.all(values.compressed() == 1500.0)
        assert values.mask[1, 1]
