from __future__ import annotations

from popsm.gaez import repo_root
from popsm.trade_goods import (
    CROP_CONFIG_DIR,
    CROP_OUTPUT_DIR,
    VANILLA_CROP_GOODS,
    assigned_gaez_crops,
    known_gaez_codes,
    load_climate,
    load_crop_configs,
)


def test_every_vanilla_crop_has_a_config() -> None:
    configs = load_crop_configs()
    assert [config.eu5_good for config in configs] == list(VANILLA_CROP_GOODS)


def test_gaez_crops_are_unique_and_known() -> None:
    root = repo_root()
    mapping = assigned_gaez_crops(load_crop_configs(root))
    known = known_gaez_codes(root)
    assert mapping
    assert set(mapping) <= known
    assert len(mapping) == len(set(mapping))


def test_direct_match_crops_have_at_least_one_gaez_layer() -> None:
    required = {
        "chili",
        "cocoa",
        "coffee",
        "cotton",
        "fiber_crops",
        "fruit",
        "legumes",
        "maize",
        "medicaments",
        "millet",
        "olives",
        "potato",
        "rice",
        "sugar",
        "tea",
        "tobacco",
        "wheat",
    }
    configs = {config.eu5_good: config for config in load_crop_configs()}
    for good in sorted(required):
        assert configs[good].gaez_crops, f"{good} has no GAEZ crop"


def test_config_output_dir_matches_folder_layout() -> None:
    root = repo_root()
    for config in load_crop_configs(root):
        expected = root / CROP_OUTPUT_DIR / config.eu5_good
        assert config.output_dir == expected
        assert config.category == "crops"
        assert config.path == root / CROP_CONFIG_DIR / f"{config.eu5_good}.yaml"


def test_coffee_job_spec() -> None:
    configs = {config.eu5_good: config for config in load_crop_configs()}
    coffee = configs["coffee"]
    assert coffee.source == "gaez_ycx"
    assert coffee.reduce == "max"
    assert coffee.mask == "none"
    assert coffee.gaez_crops == ("COF",)
    assert coffee.water_management == ("HILM",)
    assert coffee.fallback_water_management is None
    assert len(coffee.steps) == 1
    step = coffee.steps[0]
    assert step.kind == "location_mean"
    assert step.input == "first"
    assert step.output == "output_modifier.tif"
    assert step.statistic == "mean"


def test_climate_inherits_from_pfy() -> None:
    climate = load_climate()
    assert climate.time_period == "HP0120"
    assert climate.climate_model == "AGERA5"
    assert climate.scenario == "HIST"
