from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import Affine, from_origin

from popsm.eu5_map import EU5_MAP_CRS, Eu5CylindricalTransform, Eu5MapConfig
from popsm.gaez import parse_res05_filename, repo_root
from popsm.pfy import (
    DAYS_PER_YEAR,
    CropSpec,
    PipelineStep,
    PfyConfig,
    apply_cropland_mask,
    default_config_path,
    kcal_per_kg,
    load_crops,
    normalize_cropland_share,
    pfy_from_kcal_ha,
    plan_layers,
    row_cell_area_ha,
    run,
    update_running_max,
    yield_to_kcal_ha,
    stretch_limits,
    viridis_items,
    water_management_list,
    water_raster_path,
    write_crop_qml,
    write_viridis_qml,
    argmax_crop_shares,
    qualitative_colors,
)


def test_kcal_per_kg_from_100g() -> None:
    assert kcal_per_kg(377) == 3770.0


def test_yield_to_kcal_ha_units_and_nodata() -> None:
    yield_kg_ha = np.array([[3000.0, 0.0, -1.0, np.nan, 500.0]], dtype=np.float32)
    kcal = yield_to_kcal_ha(yield_kg_ha, 377, nodata=500.0)
    assert kcal[0, 0] == 3000.0 * 3770.0
    assert np.isnan(kcal[0, 1])
    assert np.isnan(kcal[0, 2])
    assert np.isnan(kcal[0, 3])
    assert np.isnan(kcal[0, 4])


def test_update_running_max_picks_calorie_optimal_crop() -> None:
    max_kcal = np.full((1, 3), np.nan, dtype=np.float32)
    argmax = np.zeros((1, 3), dtype=np.uint16)

    wheat = np.array([[1.0e7, 2.0e6, np.nan]], dtype=np.float32)
    maize = np.array([[9.0e6, 5.0e6, 1.0e6]], dtype=np.float32)
    zero = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

    update_running_max(max_kcal, argmax, wheat, crop_id=1)
    update_running_max(max_kcal, argmax, maize, crop_id=2)
    update_running_max(max_kcal, argmax, zero, crop_id=3)

    np.testing.assert_allclose(max_kcal, [[1.0e7, 5.0e6, 1.0e6]])
    np.testing.assert_array_equal(argmax, [[1, 2, 2]])


def test_pfy_divisor_is_2000_times_365() -> None:
    max_kcal = np.array([[2_000.0 * DAYS_PER_YEAR]], dtype=np.float32)
    pfy = pfy_from_kcal_ha(max_kcal, kcal_per_person_per_day=2000)
    np.testing.assert_allclose(pfy, [[1.0]])


def test_cropland_share_percent_and_mask() -> None:
    share = normalize_cropland_share(np.array([[0.0, 12.0, 100.0]], dtype=np.float32))
    np.testing.assert_allclose(share, [[0.0, 0.12, 1.0]], atol=1e-6)

    values = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)
    ids = np.array([[1, 2, 3]], dtype=np.uint16)
    keep = apply_cropland_mask((values, ids), share, min_share=0.0)
    np.testing.assert_array_equal(keep, [[False, True, True]])
    assert np.isnan(values[0, 0])
    assert values[0, 1] == 20.0
    assert ids[0, 0] == 0
    assert ids[0, 2] == 3


def test_equator_5_arcmin_cell_area() -> None:
    # 5' × 5' cell with north edge on the equator, south edge at -5'.
    transform = Affine(5 / 60, 0, 0, 0, -5 / 60, 0)
    area = row_cell_area_ha(transform, height=1)
    assert 8_000 < float(area[0]) < 9_200


def test_parse_res05_filename() -> None:
    parsed = parse_res05_filename(
        "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.WHE.LRLM.tif"
    )
    assert parsed is not None
    assert parsed.crop == "WHE"
    assert parsed.water_management == "LRLM"
    assert parsed.time_period == "HP0120"
    assert parse_res05_filename("not-a-gaez-file.tif") is None


def test_load_crops_assigns_ids_only_to_included_caloric_crops() -> None:
    crops = load_crops(repo_root() / "config" / "crops.yaml")
    included = [crop for crop in crops if crop.include and crop.kcal_per_100g > 0]
    excluded = [crop for crop in crops if not crop.include or crop.kcal_per_100g <= 0]
    assert included
    assert {crop.crop_id for crop in included} == set(range(1, len(included) + 1))
    assert all(crop.crop_id == 0 for crop in excluded)
    wheat = next(crop for crop in crops if crop.code == "WHE")
    assert wheat.kcal_per_100g == 377
    assert wheat.include


def test_plan_layers_uses_lrlm_and_reports_missing(tmp_path) -> None:
    folder = tmp_path / "DATA" / "GAEZ-V5" / "MAPSET" / "RES05-YCX"
    folder.mkdir(parents=True)
    (folder / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.WHE.LRLM.tif").write_bytes(b"")
    (folder / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.WHE.HRLM.tif").write_bytes(b"")
    (folder / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.BAN.LRLM.tif").write_bytes(b"")

    config = PfyConfig(
        gaez_root=tmp_path,
        output_dir=tmp_path / "out",
        crops_path=tmp_path / "crops.yaml",
        time_period="HP0120",
        climate_model="AGERA5",
        scenario="HIST",
        water_management=("LRLM",),
        fallback_water_management=None,
        kcal_per_person_per_day=2000,
        min_cropland_share=0,
        cropland_raster=tmp_path / "lc02.tif",
        crops=[
            CropSpec("WHE", "Wheat", 377, True, 1),
            CropSpec("MZE", "Maize", 407, True, 2),
            CropSpec("AVOC", "Avocado", 0, False, 0),
        ],
    )
    plan = plan_layers(config)
    assert [layer.crop.code for layer in plan.used] == ["WHE"]
    assert plan.used[0].water_management == "LRLM"
    assert [crop.code for crop in plan.missing] == ["MZE"]
    assert plan.skipped == ["BAN"]


def test_water_management_list_accepts_string_or_list() -> None:
    assert water_management_list("lrlm") == ["LRLM"]
    assert water_management_list(["LRLM", "HRLM", "lrlm", "LILM"]) == [
        "LRLM",
        "HRLM",
        "LILM",
    ]
    assert water_management_list(None) == ["LRLM"]


def test_pfy_config_load_is_flat_like_coffee(tmp_path) -> None:
    crops = tmp_path / "crops.yaml"
    crops.write_text("crops:\n  - {code: WHE, name: Wheat, kcal_per_100g: 377}\n")
    config_path = tmp_path / "pfy.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"gaez_root: {tmp_path.as_posix()}",
                f"output_dir: {(tmp_path / 'out').as_posix()}",
                f"crops: {crops.as_posix()}",
                "time_period: HP0120",
                "climate_model: AGERA5",
                "scenario: HIST",
                "water_management: [LRLM, HILM]",
                "cropland_raster: lc02.tif",
                "steps:",
                "  - kind: location_mean",
                "    input: first",
                "    output: population_capacity.tif",
                "    statistic: sum",
            ]
        )
        + "\n"
    )
    config = PfyConfig.load(config_path, tmp_path)
    assert config.water_management == ("LRLM", "HILM")
    assert config.output_dir == tmp_path / "out"
    assert len(config.steps) == 1
    assert config.steps[0].output == "population_capacity.tif"
    assert config.steps[0].statistic == "sum"


def test_water_raster_path_dumps_into_one_folder(tmp_path) -> None:
    out = water_raster_path(tmp_path / "people_fed_yearly", "pfy_cell", "HILM")
    assert out == tmp_path / "people_fed_yearly" / "pfy_cell_HILM.tif"


def test_repo_pfy_job_uses_lrlm_and_population_capacity() -> None:
    config = PfyConfig.load(default_config_path(), repo_root())
    assert config.water_management == ("LRLM",)
    assert config.output_dir.name == "people_fed_yearly"
    assert config.availability is not None
    assert config.availability.year == 1337
    assert len(config.steps) == 1
    step = config.steps[0]
    assert step.kind == "location_mean"
    assert step.input == "first"
    assert step.output == "population_capacity.tif"
    assert step.statistic == "mean"


def test_stretch_limits_use_percentiles() -> None:
    data = np.array([0.0, 1.0, 2.0, 3.0, 100.0], dtype=np.float32)
    vmin, vmax = stretch_limits(data, low=0, high=80)
    assert vmin == 0.0
    assert vmax < 100.0


def test_viridis_qml_uses_purple_to_yellow(tmp_path) -> None:
    data = np.array([[0.0, 50.0, 100.0]], dtype=np.float32)
    qml = write_viridis_qml(
        tmp_path / "pfy_per_ha.tif",
        data,
        unit="people/ha/year",
        title="People fed per hectare",
    )
    text = qml.read_text(encoding="utf-8")
    assert 'type="singlebandpseudocolor"' in text
    assert "#440154" in text
    assert "#fde725" in text
    assert "rampLegendSettings" in text
    assert "people/ha/year" in text
    assert "People fed per hectare" in text
    assert 'styleCategories="AllStyleCategories"' in text
    items = viridis_items(0.0, 100.0)
    assert items[0] == (0.0, "#440154")
    assert items[-1] == (100.0, "#fde725")


def test_crop_qml_labels_included_crops(tmp_path) -> None:
    crops = [
        CropSpec("WHE", "Wheat", 377, True, 1),
        CropSpec("ALF", "Alfalfa", 0, False, 0),
    ]
    qml = write_crop_qml(tmp_path / "argmax_crop.tif", crops)
    text = qml.read_text(encoding="utf-8")
    assert 'type="paletted"' in text
    assert "Wheat (WHE)" in text
    assert "Alfalfa" not in text
    assert "No data" in text


def test_crop_qml_omits_crops_that_never_win(tmp_path) -> None:
    crops = [
        CropSpec("WHE", "Wheat", 377, True, 1),
        CropSpec("MZE", "Maize", 407, True, 4),
        CropSpec("TRI", "Triticale", 404, True, 16),
    ]
    qml = write_crop_qml(
        tmp_path / "argmax_crop.tif",
        crops,
        present_ids={1, 4},
    )
    text = qml.read_text(encoding="utf-8")
    assert "Wheat (WHE)" in text
    assert "Maize (MZE)" in text
    assert "Triticale" not in text
    assert "No data" in text


def test_argmax_crop_shares_ignore_nodata() -> None:
    argmax = np.array([[0, 1, 1, 4], [4, 4, 0, 0]], dtype=np.uint16)
    shares = argmax_crop_shares(argmax)
    assert shares[1] == 40.0
    assert shares[4] == 60.0
    assert 0 not in shares


def test_crop_qml_legend_has_unique_colors_and_percents(tmp_path) -> None:
    crops = [
        CropSpec("WHE", "Wheat", 377, True, 1),
        CropSpec("TANN", "Tannia", 388, True, 21),
        CropSpec("MZE", "Maize", 407, True, 4),
        CropSpec("TRI", "Triticale", 404, True, 16),
    ]
    qml = write_crop_qml(
        tmp_path / "argmax_crop.tif",
        crops,
        shares={1: 70.0, 4: 25.0, 21: 5.0},
    )
    text = qml.read_text(encoding="utf-8")
    assert "Wheat (WHE)  70.0%" in text
    assert "Maize (MZE)  25.0%" in text
    assert "Tannia (TANN)  5.0%" in text
    assert "Triticale" not in text
    wheat_pos = text.index("Wheat (WHE)")
    maize_pos = text.index("Maize (MZE)")
    tannia_pos = text.index("Tannia (TANN)")
    assert wheat_pos < maize_pos < tannia_pos
    colors = [
        match.split('color="', 1)[1]
        for match in text.split("paletteEntry")
        if 'color="' in match and 'label="No data"' not in match
    ]
    hexes = [part.split('"', 1)[0] for part in colors]
    assert len(hexes) == 3
    assert len(set(hexes)) == 3
    assert qualitative_colors(40) == list(dict.fromkeys(qualitative_colors(40)))


def _write_tif(
    path: Path,
    values: np.ndarray,
    *,
    origin: tuple[float, float] = (100.0, 50.0),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(origin[0], origin[1], 1.0, 1.0),
        "nodata": np.nan,
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(values.astype(np.float32), 1)
    return path


def test_run_dumps_flat_rasters_and_population_capacity(tmp_path: Path) -> None:
    ycx = tmp_path / "DATA" / "GAEZ-V5" / "MAPSET" / "RES05-YCX"
    _write_tif(
        ycx / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.WHE.HILM.tif",
        np.full((4, 4), 1000.0, dtype=np.float32),
    )
    cropland = _write_tif(tmp_path / "lc02.tif", np.full((4, 4), 1.0, dtype=np.float32))
    png = tmp_path / "locations.png"
    rgb = np.stack(
        [
            np.array([[255, 0], [255, 0]], dtype=np.uint8),
            np.array([[0, 255], [0, 255]], dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
        ]
    )
    with rasterio.open(
        png,
        "w",
        driver="PNG",
        width=2,
        height=2,
        count=3,
        dtype="uint8",
    ) as dest:
        dest.write(rgb)
    baseline = tmp_path / "locations_with_raw_material.parquet"
    pl.DataFrame(
        {
            "location_tag": ["red", "green"],
            "location_hex": ["#ff0000", "#00ff00"],
            "raw_material": ["wheat", "wheat"],
        }
    ).write_parquet(baseline)

    config = PfyConfig(
        gaez_root=tmp_path,
        output_dir=tmp_path / "people_fed_yearly",
        crops_path=tmp_path / "crops.yaml",
        time_period="HP0120",
        climate_model="AGERA5",
        scenario="HIST",
        water_management=("HILM",),
        fallback_water_management=None,
        kcal_per_person_per_day=2000,
        min_cropland_share=0,
        cropland_raster=cropland,
        crops=[CropSpec("WHE", "Wheat", 377, True, 1)],
        steps=(
            PipelineStep(
                kind="location_mean",
                input="first",
                output="population_capacity.tif",
                statistic="sum",
                unit="people/year",
                title="Population capacity",
            ),
        ),
    )
    eu5 = Eu5MapConfig(
        vanilla_root=tmp_path,
        locations_png=png,
        output_dir=tmp_path / "eu5",
        scale=1.0,
        transform=Eu5CylindricalTransform(
            lon_coefficients=(100.0, 1.0),
            lat_coefficients=(50.0, -1.0, 0.0, 0.0),
            x_mean=0.0,
            y_mean=0.0,
            x_scale=1.0,
            y_scale=1.0,
            calibration_source_sha256="a" * 64,
        ),
        labeling_baseline=baseline,
    )
    written = run(config, dry_run=False, eu5_map=eu5)
    cell = tmp_path / "people_fed_yearly" / "pfy_cell_HILM.tif"
    capacity = tmp_path / "people_fed_yearly" / "population_capacity.tif"
    assert cell in written
    assert capacity in written
    assert (tmp_path / "people_fed_yearly" / "max_kcal_ha_HILM.tif").exists()
    with rasterio.open(capacity) as src:
        assert src.crs == EU5_MAP_CRS
        data = src.read(1)
    assert np.all(np.isfinite(data))
    assert float(np.nanmax(data)) > 0
    assert capacity.with_suffix(".qml").exists()
