from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from popsm.gaez import repo_root, resolve_path
from popsm.pfy import load_crops

CROP_CONFIG_DIR = Path("config/trade_goods/crops")
CROP_OUTPUT_DIR = Path("data/output_data/trade_goods/crops")
GAEZ_CROPS_PATH = Path("config/crops.yaml")

# Vanilla EU5 farming/forestry crop RGOs (output_data/trade_goods/crops/).
VANILLA_CROP_GOODS: tuple[str, ...] = (
    "chili",
    "cloves",
    "cocoa",
    "coffee",
    "cotton",
    "dyes",
    "fiber_crops",
    "fruit",
    "incense",
    "legumes",
    "lumber",
    "maize",
    "medicaments",
    "millet",
    "olives",
    "pepper",
    "potato",
    "rice",
    "saffron",
    "silk",
    "sugar",
    "tea",
    "tobacco",
    "wheat",
    "wine",
)


@dataclass(frozen=True)
class TradeGoodConfig:
    eu5_good: str
    category: str
    output_dir: Path
    gaez_crops: tuple[str, ...]
    path: Path


def crop_config_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / CROP_CONFIG_DIR


def load_crop_configs(root: Path | None = None) -> list[TradeGoodConfig]:
    root = root or repo_root()
    folder = crop_config_dir(root)
    if not folder.is_dir():
        raise FileNotFoundError(f"Crop config directory not found: {folder}")

    configs = [_load_one(path, root) for path in sorted(folder.glob("*.yaml"))]
    _assert_unique_gaez_crops(configs)
    return configs


def assigned_gaez_crops(configs: list[TradeGoodConfig] | None = None) -> dict[str, str]:
    configs = configs if configs is not None else load_crop_configs()
    mapping: dict[str, str] = {}
    for config in configs:
        for code in config.gaez_crops:
            mapping[code] = config.eu5_good
    return mapping


def _load_one(path: Path, root: Path) -> TradeGoodConfig:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    eu5_good = str(raw.get("eu5_good") or path.stem)
    if eu5_good != path.stem:
        raise ValueError(f"{path}: eu5_good {eu5_good!r} does not match filename")
    category = str(raw.get("category", "crops"))
    codes = tuple(
        str(item).upper()
        for item in (raw.get("gaez_crops") or [])
        if str(item).strip()
    )
    seen: set[str] = set()
    for code in codes:
        if code in seen:
            raise ValueError(f"{path}: duplicate GAEZ crop {code}")
        seen.add(code)
    output = raw.get("output_dir", str(CROP_OUTPUT_DIR / eu5_good))
    return TradeGoodConfig(
        eu5_good=eu5_good,
        category=category,
        output_dir=resolve_path(root, output),
        gaez_crops=codes,
        path=path,
    )


def _assert_unique_gaez_crops(configs: list[TradeGoodConfig]) -> None:
    owners: dict[str, str] = {}
    for config in configs:
        for code in config.gaez_crops:
            previous = owners.get(code)
            if previous is not None:
                raise ValueError(
                    f"GAEZ crop {code} is assigned to both {previous} and {config.eu5_good}"
                )
            owners[code] = config.eu5_good


def known_gaez_codes(root: Path | None = None) -> set[str]:
    root = root or repo_root()
    return {crop.code for crop in load_crops(root / GAEZ_CROPS_PATH)}
