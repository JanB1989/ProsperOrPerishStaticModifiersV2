from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from popsm.gaez import repo_root
from popsm.hyde_maps import (
    HydeMapsConfig,
    closest_year,
    default_config_path,
    format_year_label,
    hyde_years_from_tags,
    land_class_argmax,
    layer_unit,
    overlapping_land_parents,
    output_name,
    plan_slices,
    sanitize_band,
    step_output_path,
    write_land_class_qml,
    year_from_days,
    year_token,
)


def test_year_from_days_matches_hyde_axis() -> None:
    assert year_from_days(-3650365) == -10000
    assert year_from_days(0) == 1
    assert year_from_days(474135) == 1300
    assert year_from_days(738760) == 2025


def test_hyde_years_from_tags_parses_netcdf_list() -> None:
    tags = {"NETCDF_DIM_time_VALUES": "{-365,0,474135}"}
    assert hyde_years_from_tags(tags) == [0, 1, 1300]


def test_closest_year_snaps_1337_to_1300() -> None:
    years = [-10000, 0, 1200, 1300, 1400, 2025]
    assert closest_year(1337, years) == 1300
    assert closest_year(1300, years) == 1300
    assert closest_year(1350, years) == 1300
    assert closest_year(1444, years) == 1400


def test_year_token_and_labels() -> None:
    assert year_token(1337) == "1337"
    assert year_token(-10000) == "10000bce"
    assert output_name("cropland", 1337) == "cropland_1337.tif"
    assert output_name("cropland", -10000) == "cropland_10000bce.tif"
    assert format_year_label(1300) == "1300 CE"
    assert format_year_label(-10000) == "10000 BCE"
    assert format_year_label(0) == "year 0"


def test_layer_units() -> None:
    assert layer_unit("cropland") == "km²"
    assert layer_unit("population") == "people"
    assert layer_unit("population_density") == "people/km²"


def test_sanitize_band_replaces_hyde_fill() -> None:
    data = np.array([[-9999.0, 0.0, 12.5], [np.nan, -9999.0, 1.0]], dtype=np.float32)
    out = sanitize_band(data, nodata=-9999.0)
    assert np.isnan(out[0, 0])
    assert out[0, 1] == 0.0
    assert out[0, 2] == 12.5
    assert np.isnan(out[1, 0])
    assert np.isnan(out[1, 1])


def test_committed_maps_config_lists_1337_and_all_layers() -> None:
    root = repo_root()
    config = HydeMapsConfig.load(default_config_path(root), root)
    assert config.years == [1337]
    assert config.maps[0] == "cropland"
    assert "population_density" in config.maps
    assert len(config.maps) == 16
    assert len(config.steps) == 2
    step = config.steps[0]
    assert step.kind == "location_mean"
    assert step.input == "population"
    assert step.statistic == "sum"
    assert step.per == "none"
    assert step.output == "population_locations_{year}.tif"
    land = config.steps[1]
    assert land.kind == "location_argmax"
    assert land.inputs == ("cropland", "pasture", "rangeland", "urban_area")
    assert land.statistic == "overlap"
    assert land.output == "dominant_land_locations_{year}.tif"
    assert overlapping_land_parents(land.inputs) is None


def test_empty_maps_uses_download_config(tmp_path: Path) -> None:
    hyde_root = tmp_path / "hyde"
    output_dir = tmp_path / "out"
    download = tmp_path / "hyde.yaml"
    download.write_text(
        yaml.safe_dump(
            {
                "doi": "10.24416/uu01-f45d44",
                "base_url": "https://example.test/hyde/NetCDF",
                "hyde_root": str(hyde_root),
                "datasets": [
                    {"id": "land-use", "enabled": True, "files": ["cropland.nc"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "hyde_maps.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "hyde_root": str(hyde_root),
                "output_dir": str(output_dir),
                "download_config": str(download),
                "years": [1337],
                "maps": [],
            }
        ),
        encoding="utf-8",
    )
    config = HydeMapsConfig.load(config_path, tmp_path)
    assert config.maps == ["cropland"]


def test_plan_slices_uses_real_hyde_time_axis() -> None:
    root = repo_root()
    source = root / "data" / "input_data" / "hyde" / "cropland.nc"
    if not source.exists():
        pytest.skip("HYDE cropland.nc not downloaded")
    config = HydeMapsConfig.load(default_config_path(root), root)
    slices = plan_slices(config, maps=["cropland"])
    assert len(slices) == 1
    item = slices[0]
    assert item.requested_year == 1337
    assert item.hyde_year == 1300
    assert item.band == 24
    assert item.output.name == "cropland_1337.tif"


def test_step_output_path_inserts_requested_year(tmp_path: Path) -> None:
    assert (
        step_output_path(tmp_path, "population_locations_{year}.tif", 1337).name
        == "population_locations_1337.tif"
    )
    assert (
        step_output_path(tmp_path, "population_locations.tif", 1337).name
        == "population_locations_1337.tif"
    )
    assert (
        step_output_path(tmp_path, "population_locations_{year}.tif", -10000).name
        == "population_locations_10000bce.tif"
    )


def test_land_class_argmax_picks_first_on_ties() -> None:
    table = np.array(
        [
            [10.0, 1.0, 0.0, 0.0],
            [0.0, 8.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0],
            [np.nan, np.nan, np.nan, np.nan],
        ]
    )
    assert land_class_argmax(table).tolist() == [1, 2, 0, 1, 0]


def test_overlapping_land_parents_rejects_grazing_with_pasture() -> None:
    assert overlapping_land_parents(("cropland", "pasture", "rangeland")) is None
    assert overlapping_land_parents(("grazing_land", "pasture")) == (
        "grazing_land",
        "pasture",
    )
    assert overlapping_land_parents(("cropland", "total_rainfed")) == (
        "cropland",
        "total_rainfed",
    )


def test_location_argmax_step_rejects_parent_with_subset(tmp_path: Path) -> None:
    config_path = tmp_path / "hyde_maps.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "hyde_root": str(tmp_path / "hyde"),
                "output_dir": str(tmp_path / "out"),
                "years": [1337],
                "maps": ["cropland", "grazing_land", "pasture"],
                "steps": [
                    {
                        "kind": "location_argmax",
                        "inputs": ["grazing_land", "pasture"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="subset"):
        HydeMapsConfig.load(config_path, tmp_path)


def test_write_land_class_qml_is_paletted(tmp_path: Path) -> None:
    tif = tmp_path / "dominant.tif"
    tif.write_bytes(b"")
    qml = write_land_class_qml(
        tif,
        ("cropland", "pasture", "rangeland", "urban_area"),
        np.array([[1.0, 2.0, 0.0]], dtype=np.float32),
    )
    text = qml.read_text(encoding="utf-8")
    assert 'type="paletted"' in text
    assert "Cropland" in text
    assert "Pasture" in text
    assert "Rangeland" in text
    assert "Urban" in text
    assert "#e1c233" in text

