from __future__ import annotations

from popsm.gaez import repo_root
from popsm.trade_goods import (
    CROP_CONFIG_DIR,
    CROP_OUTPUT_DIR,
    VANILLA_CROP_GOODS,
    assigned_gaez_crops,
    known_gaez_codes,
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
