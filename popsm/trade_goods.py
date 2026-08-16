from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml

from popsm.eu5_map import (
    Eu5MapConfig,
    default_config_path as eu5_map_config_path,
    location_ids,
    location_mean_from_georaster,
    ownable_location_colors,
    write_map_raster,
)
from popsm.gaez import repo_root, resolve_path
from popsm.pfy import (
    default_config_path,
    discover_ycx_rasters,
    load_crops,
    water_management_list,
    write_viridis_qml,
    _load_cropland_share,
    _optional_upper,
    _output_profile,
    _write_raster,
    apply_cropland_mask,
)

CROP_CONFIG_DIR = Path("config/trade_goods/crops")
CROP_OUTPUT_DIR = Path("data/output_data/trade_goods/crops")
GAEZ_CROPS_PATH = Path("config/crops.yaml")

SOURCES = frozenset({"gaez_ycx", "gaez_suitability", "skip", "custom"})
REDUCERS = frozenset({"max", "first"})
MASKS = frozenset({"none", "cropland"})
STEP_KINDS = frozenset({"location_mean"})
STATISTICS = frozenset({"mean"})
DEFAULT_WATERS = ("LRLM", "HRLM", "LILM", "HILM")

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
class PipelineStep:
    kind: str
    input: str
    output: str
    statistic: str = "mean"


@dataclass(frozen=True)
class TradeGoodConfig:
    eu5_good: str
    category: str
    output_dir: Path
    gaez_crops: tuple[str, ...]
    path: Path
    source: str = "gaez_ycx"
    reduce: str = "max"
    mask: str = "none"
    water_management: tuple[str, ...] = DEFAULT_WATERS
    fallback_water_management: str | None = None
    steps: tuple[PipelineStep, ...] = ()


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
    source = _choice(path, "source", raw.get("source", "gaez_ycx"), SOURCES)
    reduce = _choice(path, "reduce", raw.get("reduce", "max"), REDUCERS)
    mask = _choice(path, "mask", raw.get("mask", "none"), MASKS)
    if "water_management" in raw:
        waters = tuple(water_management_list(raw.get("water_management")))
    else:
        waters = DEFAULT_WATERS
    return TradeGoodConfig(
        eu5_good=eu5_good,
        category=category,
        output_dir=resolve_path(root, output),
        gaez_crops=codes,
        path=path,
        source=source,
        reduce=reduce,
        mask=mask,
        water_management=waters,
        fallback_water_management=_optional_upper(raw.get("fallback_water_management")),
        steps=_load_steps(path, raw.get("steps") or []),
    )


def _choice(path: Path, key: str, value: Any, allowed: frozenset[str]) -> str:
    text = str(value or "").strip().lower()
    if text not in allowed:
        options = ", ".join(sorted(allowed))
        raise ValueError(f"{path}: {key} must be one of {options}, got {value!r}")
    return text


def _load_steps(path: Path, raw: Any) -> tuple[PipelineStep, ...]:
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{path}: steps must be a list")
    steps: list[PipelineStep] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: steps[{index}] must be a mapping")
        kind = _choice(path, f"steps[{index}].kind", item.get("kind"), STEP_KINDS)
        statistic = _choice(
            path,
            f"steps[{index}].statistic",
            item.get("statistic", "mean"),
            STATISTICS,
        )
        output = str(item.get("output") or "output_modifier.tif").strip()
        if not output:
            raise ValueError(f"{path}: steps[{index}].output must not be empty")
        source = str(item.get("input") or "first").strip()
        if not source:
            raise ValueError(f"{path}: steps[{index}].input must not be empty")
        if source.lower() == "first":
            source = "first"
        else:
            source = source.upper()
        steps.append(
            PipelineStep(kind=kind, input=source, output=output, statistic=statistic)
        )
    return tuple(steps)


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


def load_crop_config(name: str, root: Path | None = None) -> TradeGoodConfig:
    configs = {config.eu5_good: config for config in load_crop_configs(root)}
    if name not in configs:
        known = ", ".join(sorted(configs))
        raise SystemExit(f"Unknown trade good {name!r}. Known: {known}")
    return configs[name]


@dataclass(frozen=True)
class TradeGoodClimate:
    gaez_root: Path
    time_period: str
    climate_model: str
    scenario: str
    cropland_raster: Path


def load_climate(root: Path | None = None, path: Path | None = None) -> TradeGoodClimate:
    """Period / model / scenario / GAEZ root come from config/pfy.yaml."""
    root = root or repo_root()
    config_path = path or default_config_path()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    gaez_root = resolve_path(root, raw.get("gaez_root", "data/input_data/gaez"))
    cropland = resolve_path(
        gaez_root,
        raw.get(
            "cropland_raster",
            "DATA/GAEZ-V5/MAPSET/LR-LCC/GAEZ-V5.LR-LCC.LC02.tif",
        ),
    )
    return TradeGoodClimate(
        gaez_root=gaez_root,
        time_period=str(raw.get("time_period", "HP0120")).upper(),
        climate_model=str(raw.get("climate_model", "AGERA5")).upper(),
        scenario=str(raw.get("scenario", "HIST")).upper(),
        cropland_raster=cropland,
    )


@dataclass(frozen=True)
class TradeGoodLayer:
    crop: str
    path: Path
    water_management: str


@dataclass
class TradeGoodPlan:
    water_management: str
    used: list[TradeGoodLayer]
    missing: list[str]
    output: Path


def sanitize_yield(data: np.ndarray, nodata: float | None = None) -> np.ndarray:
    """GAEZ attainable yield (kg/ha). Invalid / non-positive cells become NaN."""
    values = np.asarray(data, dtype=np.float32).copy()
    invalid = ~np.isfinite(values) | (values <= 0)
    if nodata is not None and np.isfinite(nodata):
        invalid |= values == nodata
    values[invalid] = np.nan
    return values


def reduce_yields(layers: list[np.ndarray], how: str) -> np.ndarray:
    if not layers:
        raise ValueError("reduce_yields requires at least one layer")
    if how == "first":
        return layers[0]
    if how != "max":
        raise ValueError(f"unknown reduce {how!r}")
    result = layers[0].copy()
    for layer in layers[1:]:
        better = np.isfinite(layer) & (np.isnan(result) | (layer > result))
        result[better] = layer[better]
    return result


def plan_water(
    config: TradeGoodConfig,
    climate: TradeGoodClimate,
    water: str,
    index: dict[tuple[str, str, str, str, str], Path] | None = None,
) -> TradeGoodPlan:
    index = index if index is not None else discover_ycx_rasters(climate.gaez_root)
    waters = [water]
    if config.fallback_water_management and config.fallback_water_management != water:
        waters.append(config.fallback_water_management)
    used: list[TradeGoodLayer] = []
    missing: list[str] = []
    codes = config.gaez_crops[:1] if config.reduce == "first" else config.gaez_crops
    for code in codes:
        path, actual = _pick_raster(index, climate, code, waters)
        if path is None:
            missing.append(code)
            continue
        used.append(TradeGoodLayer(crop=code, path=path, water_management=actual))
    return TradeGoodPlan(
        water_management=water,
        used=used,
        missing=missing,
        output=output_raster_path(config, water),
    )


def output_raster_path(config: TradeGoodConfig, water: str) -> Path:
    return config.output_dir / f"{config.eu5_good}_{water}.tif"


def print_plan(config: TradeGoodConfig, climate: TradeGoodClimate, plan: TradeGoodPlan) -> None:
    print(
        f"{config.eu5_good}  {len(plan.used)} raster(s)  "
        f"{climate.time_period}/{climate.climate_model}/{climate.scenario}  "
        f"water={plan.water_management}  source={config.source}  "
        f"reduce={config.reduce}  mask={config.mask}"
        + (
            f" fallback={config.fallback_water_management}"
            if config.fallback_water_management
            else ""
        )
    )
    for layer in plan.used:
        flag = (
            f" [{layer.water_management}]"
            if layer.water_management != plan.water_management
            else ""
        )
        print(f"  {layer.crop:<8}  {layer.path.name}{flag}")
    if plan.missing:
        print(f"  missing {plan.water_management} rasters: {', '.join(plan.missing)}")
    print(f"  output: {plan.output}")


def run(
    config: TradeGoodConfig,
    climate: TradeGoodClimate,
    *,
    dry_run: bool = False,
    waters: list[str] | None = None,
    eu5_map: Eu5MapConfig | None = None,
) -> list[Path]:
    if config.source == "skip":
        print(f"{config.eu5_good}: source=skip")
        return []
    if config.source != "gaez_ycx":
        raise SystemExit(
            f"{config.eu5_good}: source {config.source!r} is not implemented"
        )
    if not config.gaez_crops:
        raise SystemExit(f"{config.eu5_good}: no gaez_crops assigned")

    selected = _selected_waters(config, waters)
    index = discover_ycx_rasters(climate.gaez_root)
    written: list[Path] = []
    for water in selected:
        plan = plan_water(config, climate, water, index)
        print_plan(config, climate, plan)
        if dry_run:
            continue
        if not plan.used:
            continue
        written.append(_write_plan(config, climate, plan))
        print(f"  wrote {plan.output}")
    written.extend(
        _run_steps(config, dry_run=dry_run, eu5_map=eu5_map)
    )
    return written


def _selected_waters(config: TradeGoodConfig, waters: list[str] | None) -> list[str]:
    if not waters:
        return list(config.water_management)
    selected = water_management_list(waters)
    allowed = set(config.water_management)
    unknown = [water for water in selected if water not in allowed]
    if unknown:
        raise SystemExit(
            f"{config.eu5_good}: water {', '.join(unknown)} not in "
            f"{', '.join(config.water_management)}"
        )
    return selected


def _pick_raster(
    index: dict[tuple[str, str, str, str, str], Path],
    climate: TradeGoodClimate,
    crop: str,
    waters: list[str],
) -> tuple[Path | None, str]:
    for water in waters:
        path = index.get(
            (
                climate.time_period,
                climate.climate_model,
                climate.scenario,
                crop,
                water,
            )
        )
        if path is not None:
            return path, water
    return None, waters[0]


def _write_plan(
    config: TradeGoodConfig,
    climate: TradeGoodClimate,
    plan: TradeGoodPlan,
) -> Path:
    if not plan.used:
        raise SystemExit(
            f"{config.eu5_good}: no rasters for water={plan.water_management}. "
            "Run setup-gaez or check water_management."
        )
    arrays: list[np.ndarray] = []
    first = rasterio.open(plan.used[0].path)
    try:
        profile = first.profile
        transform = first.transform
        crs = first.crs
        height, width = first.height, first.width
        arrays.append(sanitize_yield(first.read(1), nodata=first.nodata))
    finally:
        first.close()

    for layer in plan.used[1:]:
        with rasterio.open(layer.path) as src:
            if src.height != height or src.width != width:
                raise SystemExit(
                    f"Raster shape mismatch for {layer.crop}: "
                    f"{src.width}x{src.height} vs {width}x{height}"
                )
            arrays.append(sanitize_yield(src.read(1), nodata=src.nodata))

    data = reduce_yields(arrays, config.reduce)
    if config.mask == "cropland":
        if not climate.cropland_raster.exists():
            raise SystemExit(f"Cropland raster not found: {climate.cropland_raster}")
        share = _load_cropland_share(
            climate.cropland_raster, (height, width), transform, crs
        )
        apply_cropland_mask((data,), share, min_share=0.0)

    plan.output.parent.mkdir(parents=True, exist_ok=True)
    _write_raster(
        plan.output,
        data,
        _output_profile(profile, "float32", np.nan),
        description=f"Attainable {config.eu5_good} yield (kg/ha)",
    )
    write_viridis_qml(
        plan.output,
        data,
        unit="kg/ha",
        title=f"{config.eu5_good} attainable yield",
    )
    return plan.output


def _run_steps(
    config: TradeGoodConfig,
    *,
    dry_run: bool,
    eu5_map: Eu5MapConfig | None,
) -> list[Path]:
    written: list[Path] = []
    for step in config.steps:
        source = _step_input_path(config, step)
        dest = config.output_dir / step.output
        print(
            f"{config.eu5_good}  step {step.kind}  input={source.name}  "
            f"statistic={step.statistic}"
        )
        print(f"  output: {dest}")
        if dry_run:
            continue
        if not source.exists():
            raise SystemExit(
                f"{config.eu5_good}: step {step.kind} missing input {source}"
            )
        if step.kind == "location_mean":
            if eu5_map is None:
                eu5_map = _load_eu5_map()
            written.append(_run_location_mean(source, dest, eu5_map, step.statistic))
            print(f"  wrote {dest}")
            continue
        raise SystemExit(f"{config.eu5_good}: unknown step {step.kind}")
    return written


def _step_input_path(config: TradeGoodConfig, step: PipelineStep) -> Path:
    if step.input == "first":
        if not config.water_management:
            raise SystemExit(f"{config.eu5_good}: steps need water_management")
        water = config.water_management[0]
    else:
        water = step.input
        if water not in config.water_management:
            raise SystemExit(
                f"{config.eu5_good}: step input {water} is not in "
                f"{', '.join(config.water_management)}"
            )
    return output_raster_path(config, water)


def _load_eu5_map(root: Path | None = None) -> Eu5MapConfig:
    root = root or repo_root()
    path = eu5_map_config_path(root)
    if not path.exists():
        raise SystemExit(f"EU5 map config not found: {path}")
    return Eu5MapConfig.load(path, root)


def _run_location_mean(
    source: Path,
    dest: Path,
    eu5_map: Eu5MapConfig,
    statistic: str,
) -> Path:
    if statistic != "mean":
        raise SystemExit(f"location_mean statistic {statistic!r} is not implemented")
    if not eu5_map.locations_png.exists():
        raise SystemExit(f"EU5 locations.png not found: {eu5_map.locations_png}")
    if not eu5_map.labeling_baseline.exists():
        raise SystemExit(
            f"labeling baseline not found: {eu5_map.labeling_baseline}"
        )
    ids = location_ids(eu5_map.locations_png, scale=1.0)
    ownable = ownable_location_colors(eu5_map.labeling_baseline)
    painted = location_mean_from_georaster(
        source,
        ids,
        eu5_map.transform,
        ownable_ids=ownable,
    )
    write_map_raster(
        dest,
        painted,
        description="EU5 location mean",
    )
    write_viridis_qml(
        dest,
        painted,
        unit="kg/ha",
        title="EU5 location mean",
    )
    return dest
