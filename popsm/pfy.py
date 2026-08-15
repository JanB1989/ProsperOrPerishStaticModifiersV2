from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from tqdm import tqdm

from popsm.gaez import parse_res05_filename, repo_root, resolve_path

EARTH_RADIUS_M = 6_371_008.8
KCAL_PER_KG_FROM_100G = 10.0
DAYS_PER_YEAR = 365
YCX_RELATIVE = Path("DATA/GAEZ-V5/MAPSET/RES05-YCX")
NODATA_CROP_ID = 0


@dataclass(frozen=True)
class CropSpec:
    code: str
    name: str
    kcal_per_100g: float
    include: bool
    crop_id: int = 0

    @property
    def kcal_per_kg(self) -> float:
        return kcal_per_kg(self.kcal_per_100g)


@dataclass
class PfyConfig:
    gaez_root: Path
    output_dir: Path
    crops_path: Path
    time_period: str
    climate_model: str
    scenario: str
    water_management: str
    fallback_water_management: str | None
    kcal_per_person_per_day: float
    min_cropland_share: float
    cropland_raster: Path
    crops: list[CropSpec]

    @classmethod
    def load(
        cls,
        path: Path,
        root: Path,
        *,
        crops_path: Path | None = None,
    ) -> PfyConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        crops_file = crops_path or resolve_path(root, raw.get("crops", "config/crops.yaml"))
        return cls(
            gaez_root=resolve_path(root, raw.get("gaez_root", "data/input_data/gaez")),
            output_dir=resolve_path(
                root, raw.get("output_dir", "data/output_data/pfy_attainable")
            ),
            crops_path=crops_file,
            time_period=str(raw.get("time_period", "HP0120")),
            climate_model=str(raw.get("climate_model", "AGERA5")),
            scenario=str(raw.get("scenario", "HIST")),
            water_management=str(raw.get("water_management", "LRLM")).upper(),
            fallback_water_management=_optional_upper(
                raw.get("fallback_water_management")
            ),
            kcal_per_person_per_day=float(raw.get("kcal_per_person_per_day", 2000)),
            min_cropland_share=float(raw.get("min_cropland_share", 0)),
            cropland_raster=resolve_path(
                resolve_path(root, raw.get("gaez_root", "data/input_data/gaez")),
                raw.get(
                    "cropland_raster",
                    "DATA/GAEZ-V5/MAPSET/LR-LCC/GAEZ-V5.LR-LCC.LC02.tif",
                ),
            ),
            crops=load_crops(crops_file),
        )

    @property
    def included_crops(self) -> list[CropSpec]:
        return [crop for crop in self.crops if crop.include and crop.kcal_per_100g > 0]


@dataclass(frozen=True)
class ResolvedLayer:
    crop: CropSpec
    path: Path
    water_management: str


@dataclass
class Plan:
    used: list[ResolvedLayer] = field(default_factory=list)
    missing: list[CropSpec] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def kcal_per_kg(kcal_per_100g: float) -> float:
    return float(kcal_per_100g) * KCAL_PER_KG_FROM_100G


def yield_to_kcal_ha(
    yield_kg_ha: np.ndarray,
    kcal_per_100g: float,
    *,
    nodata: float | None = None,
) -> np.ndarray:
    """Convert GAEZ attainable yield (kg/ha) to kcal/ha. Invalid cells become NaN."""
    values = np.asarray(yield_kg_ha, dtype=np.float64)
    kcal = values * kcal_per_kg(kcal_per_100g)
    invalid = ~np.isfinite(values) | (values <= 0)
    if nodata is not None and np.isfinite(nodata):
        invalid |= values == nodata
    kcal[invalid] = np.nan
    return kcal.astype(np.float32, copy=False)


def update_running_max(
    max_kcal: np.ndarray,
    argmax: np.ndarray,
    kcal_ha: np.ndarray,
    crop_id: int,
) -> None:
    """Keep the calorie-optimal crop per cell. In-place."""
    valid = np.isfinite(kcal_ha) & (kcal_ha > 0)
    better = valid & (np.isnan(max_kcal) | (kcal_ha > max_kcal))
    max_kcal[better] = kcal_ha[better]
    argmax[better] = crop_id


def pfy_from_kcal_ha(
    max_kcal_ha: np.ndarray,
    kcal_per_person_per_day: float,
    days: int = DAYS_PER_YEAR,
) -> np.ndarray:
    denom = float(kcal_per_person_per_day) * days
    if denom <= 0:
        raise ValueError("kcal per person per year must be positive")
    return np.asarray(max_kcal_ha, dtype=np.float32) / np.float32(denom)


def row_cell_area_ha(transform: Affine, height: int) -> np.ndarray:
    """Hectares per grid cell for each raster row (latitude-correct)."""
    rows = np.arange(height, dtype=np.float64)
    lat_top = transform.f + rows * transform.e
    lat_bottom = lat_top + transform.e
    dlon = abs(transform.a) * math.pi / 180.0
    area_m2 = (
        EARTH_RADIUS_M**2
        * dlon
        * np.abs(np.sin(np.radians(lat_bottom)) - np.sin(np.radians(lat_top)))
    )
    return area_m2 / 10_000.0


def normalize_cropland_share(share: np.ndarray) -> np.ndarray:
    """Map LC02 to a 0–1 fraction. Values above 1.5 are treated as percent."""
    out = np.asarray(share, dtype=np.float32)
    finite = out[np.isfinite(out)]
    if finite.size and float(np.nanmax(finite)) > 1.5:
        out = out / np.float32(100.0)
    out = np.clip(out, 0.0, 1.0)
    return out


def apply_cropland_mask(
    arrays: Iterable[np.ndarray],
    share: np.ndarray,
    min_share: float,
    *,
    fill: float = np.nan,
) -> np.ndarray:
    """Zero-out / nodata cells below the cropland-share threshold. Returns the mask used."""
    keep = np.isfinite(share) & (share > min_share)
    for array in arrays:
        if np.issubdtype(array.dtype, np.floating):
            array[~keep] = fill
        else:
            array[~keep] = 0
    return keep


def load_crops(path: Path) -> list[CropSpec]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = raw.get("crops") or []
    crops: list[CropSpec] = []
    seen: set[str] = set()
    next_id = 1
    for item in rows:
        code = str(item["code"]).upper()
        if code in seen:
            raise SystemExit(f"Duplicate crop code in {path}: {code}")
        seen.add(code)
        include = bool(item.get("include", True))
        kcal = float(item.get("kcal_per_100g", 0))
        crop_id = next_id if include and kcal > 0 else NODATA_CROP_ID
        if crop_id:
            next_id += 1
        crops.append(
            CropSpec(
                code=code,
                name=str(item.get("name", code)),
                kcal_per_100g=kcal,
                include=include,
                crop_id=crop_id,
            )
        )
    return crops


def discover_ycx_rasters(gaez_root: Path) -> dict[tuple[str, str, str, str, str], Path]:
    """Index local RES05-YCX GeoTIFFs by (period, model, scenario, crop, water)."""
    folder = gaez_root / YCX_RELATIVE
    index: dict[tuple[str, str, str, str, str], Path] = {}
    if not folder.exists():
        return index
    for path in folder.glob("GAEZ-V5.RES05-YCX.*.tif"):
        parsed = parse_res05_filename(path.name)
        if parsed is None or parsed.variable != "RES05-YCX":
            continue
        key = (
            parsed.time_period.upper(),
            parsed.climate_model.upper(),
            parsed.scenario.upper(),
            parsed.crop,
            parsed.water_management,
        )
        index[key] = path
    return index


def plan_layers(config: PfyConfig) -> Plan:
    index = discover_ycx_rasters(config.gaez_root)
    on_disk = {
        crop
        for period, model, scenario, crop, water in index
        if period == config.time_period.upper()
        and model == config.climate_model.upper()
        and scenario == config.scenario.upper()
    }
    known = {crop.code for crop in config.crops}
    plan = Plan()
    plan.skipped = sorted(code for code in on_disk if code not in known)

    for crop in config.included_crops:
        path, water = _pick_raster(index, config, crop.code)
        if path is None:
            plan.missing.append(crop)
            continue
        plan.used.append(ResolvedLayer(crop=crop, path=path, water_management=water))
    return plan


def compute_pfy(config: PfyConfig, plan: Plan) -> dict[str, Any]:
    if not plan.used:
        raise SystemExit(
            "No included crop rasters found. Run setup-gaez or check water_management."
        )

    first = rasterio.open(plan.used[0].path)
    try:
        profile = first.profile
        transform = first.transform
        crs = first.crs
        height, width = first.height, first.width
    finally:
        first.close()

    max_kcal = np.full((height, width), np.nan, dtype=np.float32)
    argmax = np.zeros((height, width), dtype=np.uint16)

    for layer in tqdm(plan.used, desc="crops", unit="crop"):
        with rasterio.open(layer.path) as src:
            if src.height != height or src.width != width:
                raise SystemExit(
                    f"Raster shape mismatch for {layer.crop.code}: "
                    f"{src.width}x{src.height} vs {width}x{height}"
                )
            data = src.read(1)
            kcal = yield_to_kcal_ha(
                data, layer.crop.kcal_per_100g, nodata=src.nodata
            )
        update_running_max(max_kcal, argmax, kcal, layer.crop.crop_id)

    share = _load_cropland_share(
        config.cropland_raster, (height, width), transform, crs
    )
    keep = apply_cropland_mask(
        (max_kcal, argmax),
        share,
        config.min_cropland_share,
    )
    pfy_ha = pfy_from_kcal_ha(max_kcal, config.kcal_per_person_per_day)
    area_ha = row_cell_area_ha(transform, height).astype(np.float32)[:, None]
    cropland_ha = np.where(keep, share * area_ha, np.nan).astype(np.float32)
    pfy_cell = (pfy_ha * cropland_ha).astype(np.float32)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    float_profile = _output_profile(profile, "float32", np.nan)
    crop_profile = _output_profile(profile, "uint16", NODATA_CROP_ID)
    _write_raster(config.output_dir / "max_kcal_ha.tif", max_kcal, float_profile)
    _write_raster(config.output_dir / "pfy_per_ha.tif", pfy_ha, float_profile)
    _write_raster(config.output_dir / "pfy_cell.tif", pfy_cell, float_profile)
    _write_raster(config.output_dir / "argmax_crop.tif", argmax, crop_profile)

    crops_json = {
        str(crop.crop_id): {
            "code": crop.code,
            "name": crop.name,
            "kcal_per_100g": crop.kcal_per_100g,
            "used": any(layer.crop.code == crop.code for layer in plan.used),
        }
        for crop in config.crops
        if crop.crop_id
    }
    (config.output_dir / "crops.json").write_text(
        json.dumps(crops_json, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "time_period": config.time_period,
        "climate_model": config.climate_model,
        "scenario": config.scenario,
        "water_management": config.water_management,
        "fallback_water_management": config.fallback_water_management,
        "kcal_per_person_per_day": config.kcal_per_person_per_day,
        "days_per_year": DAYS_PER_YEAR,
        "min_cropland_share": config.min_cropland_share,
        "formula": "max_c(yield_kg_ha_c * kcal_per_100g_c * 10)",
        "crops_used": [
            {
                "id": layer.crop.crop_id,
                "code": layer.crop.code,
                "water_management": layer.water_management,
                "path": str(layer.path),
            }
            for layer in plan.used
        ],
        "crops_missing": [crop.code for crop in plan.missing],
        "unknown_on_disk": plan.skipped,
    }
    (config.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def print_plan(config: PfyConfig, plan: Plan) -> None:
    print(
        f"{len(plan.used)} crop raster(s)  "
        f"{config.time_period}/{config.climate_model}/{config.scenario}  "
        f"water={config.water_management}"
        + (
            f" fallback={config.fallback_water_management}"
            if config.fallback_water_management
            else ""
        )
    )
    for layer in plan.used:
        flag = (
            f" [{layer.water_management}]"
            if layer.water_management != config.water_management
            else ""
        )
        print(
            f"  {layer.crop.crop_id:3d}  {layer.crop.code:<8}  "
            f"{layer.crop.kcal_per_100g:5.0f} kcal/100g  {layer.path.name}{flag}"
        )
    if plan.missing:
        missing = ", ".join(crop.code for crop in plan.missing)
        print(f"missing {config.water_management} rasters: {missing}")
    if plan.skipped:
        print(f"on disk but not in crops.yaml: {', '.join(plan.skipped)}")
    print(f"cropland: {config.cropland_raster}")
    print(f"output:   {config.output_dir}")


def run(config: PfyConfig, *, dry_run: bool) -> None:
    plan = plan_layers(config)
    print_plan(config, plan)
    if dry_run:
        return
    if not config.cropland_raster.exists():
        raise SystemExit(f"Cropland raster not found: {config.cropland_raster}")
    compute_pfy(config, plan)
    print(f"wrote {config.output_dir}")


def _pick_raster(
    index: dict[tuple[str, str, str, str, str], Path],
    config: PfyConfig,
    crop: str,
) -> tuple[Path | None, str]:
    period = config.time_period.upper()
    model = config.climate_model.upper()
    scenario = config.scenario.upper()
    waters = [config.water_management]
    if config.fallback_water_management:
        waters.append(config.fallback_water_management)
    for water in waters:
        path = index.get((period, model, scenario, crop, water))
        if path is not None:
            return path, water
    return None, config.water_management


def _load_cropland_share(
    path: Path,
    shape: tuple[int, int],
    transform: Affine,
    crs: Any,
) -> np.ndarray:
    dest = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.average,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    return normalize_cropland_share(dest)


def _output_profile(src_profile: dict[str, Any], dtype: str, nodata: Any) -> dict[str, Any]:
    profile = src_profile.copy()
    profile.update(
        dtype=dtype,
        count=1,
        nodata=nodata,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    return profile


def _write_raster(path: Path, data: np.ndarray, profile: dict[str, Any]) -> None:
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(data, 1)


def _optional_upper(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value).upper()


def default_config_path() -> Path:
    return repo_root() / "config" / "pfy.yaml"
