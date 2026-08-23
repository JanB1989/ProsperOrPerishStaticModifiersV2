from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.environmental_inputs import (
    materialize_climate_gapfill,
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
    raw = np.ones((20, 40), dtype=np.uint8)
    raw[:10, 10:20] = 10
    raw[:10, 20:] = 12
    raw[10:, :10] = 11
    raw[10:, 10:20] = 13
    raw[10:, 20:30] = 5
    raw[:, 30:] = 0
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
        assert raster.shape == (2, 4)
        assert raster.res == (1 / 12, 1 / 12)
        assert values[0, 0] == np.float32(0.05)
        assert values[0, 1] == np.float32(0.95)
        assert values.mask[0, 2]
        assert values[1, 0] == 0.0
        assert values[1, 1] == 0.0
        assert values[1, 2] == pytest.approx(0.45)
        assert values[0, 3] == 0.0
        assert values[1, 3] == 0.0
    manifest = json.loads(output.with_suffix(".tif.json").read_text())
    assert manifest["evidence_ids"] == ["soil-fixture"]
    assert manifest["parameters"]["structural_zero_classes"] == {
        "0": "global_background_open_ocean",
        "11": "permafrost",
        "13": "water",
    }


def test_reviewed_soil_patch_fills_only_nodata_cells(tmp_path: Path) -> None:
    raw = np.full((10, 20), 12, dtype=np.uint8)
    raw[:, 10:] = 5
    source = _raster(tmp_path / "sq0.tif", raw, dtype="uint8")
    output = tmp_path / "soil.tif"
    materialize_gaez_soil_response(
        source_path=source,
        output_path=output,
        class_midpoints={code: code / 10 - 0.05 for code in range(1, 11)},
        evidence_ids=["soil-fixture", "patch-fixture"],
        nodata_patches=[{
            "id": "reviewed",
            "bounds": [-180.0, 89.9, -179.9, 90.0],
            "value": 0.25,
            "source_url": "https://example.invalid/reviewed-soil",
        }],
    )
    with rasterio.open(output) as raster:
        values = raster.read(1, masked=True)
        assert values[0, 0] == pytest.approx(0.25)
        assert values[0, 1] == pytest.approx(0.45)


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


def test_climate_gapfill_changes_only_nodata_inside_reviewed_bounds(tmp_path: Path) -> None:
    source = _raster(
        tmp_path / "climate.tif",
        np.array([[1.0, -9999.0], [-9999.0, -9999.0]], dtype=np.float32),
    )
    output = tmp_path / "filled.tif"
    materialize_climate_gapfill(
        source_path=source,
        output_path=output,
        patches=[
            {
                "id": "reviewed_cell",
                "bounds": [-180.0, 89.99, -179.98, 90.0],
                "value": 25.0,
                "period": "2001-2020",
                "source_url": "https://example.invalid/era5",
            }
        ],
        evidence_ids=["era5-fixture"],
    )
    with rasterio.open(output) as raster:
        values = raster.read(1, masked=True)
        assert values[0, 0] == 1.0
        assert values[0, 1] == 25.0
        assert values.mask[1, 0]
        assert values.mask[1, 1]
