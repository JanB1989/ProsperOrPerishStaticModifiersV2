from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from colorsys import hsv_to_rgb
from typing import Any, Iterable, Mapping

import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from tqdm import tqdm

from popsm.availability import Availability, load_availability, resolve_availability_dir
from popsm.gaez import parse_res05_filename, parse_res06_filename, repo_root, resolve_path

STEP_KINDS = frozenset({"location_mean", "location_sum"})
STATISTICS = frozenset({"mean", "sum", "overlap"})
PER_MODES = frozenset({"none", "location_size"})
AGGREGATIONS = frozenset({"mix", "argmax"})
REASSIGNS = frozenset({"none", "renormalize"})
REASSIGN_AREAS = frozenset({"caloric", "all_but_fodder", "all"})
FODDER_HAR_CODE = "FDD"
ALL_HAR_CODE = "ALL"
PFY_POPULATION_STEM = "pfy_cell"
SOURCE_KCAL_STEM = "source_kcal"
PFY_RASTER_STEMS = (
    "max_kcal_ha",
    "pfy_per_ha",
    PFY_POPULATION_STEM,
    "argmax_crop",
)

EARTH_RADIUS_M = 6_371_008.8
KCAL_PER_KG_FROM_100G = 10.0
DAYS_PER_YEAR = 365
YCX_RELATIVE = Path("DATA/GAEZ-V5/MAPSET/RES05-YCX")
HAR_RELATIVE = Path("DATA/GAEZ-V5/MAPSET/RES06-HAR")
NODATA_CROP_ID = 0
RAIN_FED_WATERS = frozenset({"LRLM", "HRLM"})
IRRIGATED_WATERS = frozenset({"LILM", "HILM"})

# Module V crop → CADI Module VI harvested-area group (technical report Table 1).
DEFAULT_HAR_CODE: dict[str, str] = {
    "WHE": "WHE",
    "RCW": "RCW",
    "RCD": "RCW",
    "MZE": "MZE",
    "MZS": "MZE",
    "SRG": "SRG",
    "PML": "MLT",
    "FML": "MLT",
    "FIML": "MLT",
    "FONIO": "MLT",
    "TEF": "MLT",
    "BRL": "BRL",
    "OAT": "OCE",
    "RYE": "OCE",
    "BCK": "OCE",
    "TRI": "OCE",
    "WPO": "POT",
    "SPO": "POT",
    "CSV": "CSV",
    "YAM": "ORT",
    "TANN": "ORT",
    "TAROD": "ORT",
    "TAROW": "ORT",
    "SUB": "SUB",
    "SUC": "SUC",
    "PHB": "PLS",
    "CHK": "PLS",
    "COW": "PLS",
    "PEA": "PLS",
    "GRM": "PLS",
    "PIG": "PLS",
    "SOY": "SOY",
    "RSD": "RSD",
    "SFL": "SFL",
    "GRD": "GRD",
    "SES": "SES",
    "OLP": "OLP",
    "OLV": "OOC",
    "FLX": "OOC",
    "CON": "CON",
    "BAN": "BAN",
    "CAB": "OVG",
    "CAR": "OVG",
    "ONI": "OVG",
    "OKRA": "OVG",
    "TOM": "TOM",
}

# matplotlib viridis, 9 stops. Perceptually uniform and colorblind-safer than rainbow.
VIRIDIS_STOPS: tuple[tuple[float, str], ...] = (
    (0.0, "#440154"),
    (0.125, "#482878"),
    (0.25, "#3e4a89"),
    (0.375, "#31688e"),
    (0.5, "#26828e"),
    (0.625, "#1f9e89"),
    (0.75, "#35b779"),
    (0.875, "#6ece58"),
    (1.0, "#fde725"),
)

# ColorBrewer-like qualitative set, cycled for crop ids.
CROP_PALETTE: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
    (174, 199, 232),
    (255, 187, 120),
    (152, 223, 138),
    (255, 152, 150),
    (197, 176, 213),
    (196, 156, 148),
    (247, 182, 210),
    (199, 199, 199),
    (219, 219, 141),
    (158, 218, 229),
)


@dataclass(frozen=True)
class PipelineStep:
    kind: str
    input: str
    output: str
    statistic: str = "mean"
    per: str = "none"
    unit: str = ""
    title: str = ""
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class CropSpec:
    code: str
    name: str
    kcal_per_100g: float
    include: bool
    crop_id: int = 0
    har_code: str = ""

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
    water_management: tuple[str, ...]
    fallback_water_management: str | None
    kcal_per_person_per_day: float
    min_cropland_share: float
    cropland_raster: Path
    crops: list[CropSpec]
    steps: tuple[PipelineStep, ...] = ()
    availability: Availability | None = None
    aggregation: str = "argmax"
    reassign: str = "none"
    reassign_area: str = "caloric"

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
        gaez_root = resolve_path(root, raw.get("gaez_root", "data/input_data/gaez"))
        crops = load_crops(crops_file)
        availability_dir = resolve_availability_dir(root, raw.get("availability"))
        availability = None
        if availability_dir is not None:
            required = [
                crop.code for crop in crops if crop.include and crop.kcal_per_100g > 0
            ]
            availability = load_availability(availability_dir, required_codes=required)
        aggregation = str(raw.get("aggregation", "mix")).strip().lower()
        if aggregation not in AGGREGATIONS:
            options = ", ".join(sorted(AGGREGATIONS))
            raise SystemExit(f"{path}: aggregation must be one of {options}, got {aggregation!r}")
        reassign_default = "renormalize" if aggregation == "mix" else "none"
        reassign = str(raw.get("reassign", reassign_default)).strip().lower()
        if reassign not in REASSIGNS:
            options = ", ".join(sorted(REASSIGNS))
            raise SystemExit(f"{path}: reassign must be one of {options}, got {reassign!r}")
        reassign_area = str(raw.get("reassign_area", "all_but_fodder")).strip().lower()
        if reassign_area not in REASSIGN_AREAS:
            options = ", ".join(sorted(REASSIGN_AREAS))
            raise SystemExit(
                f"{path}: reassign_area must be one of {options}, got {reassign_area!r}"
            )
        return cls(
            gaez_root=gaez_root,
            output_dir=resolve_path(
                root,
                raw.get("output_dir", "data/output_data/people_fed_yearly"),
            ),
            crops_path=crops_file,
            time_period=str(raw.get("time_period", "HP0120")),
            climate_model=str(raw.get("climate_model", "AGERA5")),
            scenario=str(raw.get("scenario", "HIST")),
            water_management=tuple(water_management_list(raw.get("water_management", "LRLM"))),
            fallback_water_management=_optional_upper(
                raw.get("fallback_water_management")
            ),
            kcal_per_person_per_day=float(raw.get("kcal_per_person_per_day", 2000)),
            min_cropland_share=float(raw.get("min_cropland_share", 0)),
            cropland_raster=resolve_path(
                gaez_root,
                raw.get(
                    "cropland_raster",
                    "DATA/GAEZ-V5/MAPSET/LR-LCC/GAEZ-V5.LR-LCC.LC02.tif",
                ),
            ),
            crops=crops,
            steps=load_pipeline_steps(path, raw.get("steps") or []),
            availability=availability,
            aggregation=aggregation,
            reassign=reassign,
            reassign_area=reassign_area,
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
    har_used: list[tuple[str, Path]] = field(default_factory=list)
    har_missing: list[str] = field(default_factory=list)


def water_management_list(value: Any, default: str = "LRLM") -> list[str]:
    """Accept a single GAEZ water code or a YAML list of them."""
    if value is None or value == "":
        items = [default]
    elif isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise SystemExit(f"water_management must be a string or list, got {type(value).__name__}")
    waters: list[str] = []
    seen: set[str] = set()
    for item in items:
        code = str(item).strip().upper()
        if not code or code in seen:
            continue
        seen.add(code)
        waters.append(code)
    if not waters:
        raise SystemExit("water_management must not be empty")
    return waters


def load_pipeline_steps(path: Path, raw: Any) -> tuple[PipelineStep, ...]:
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{path}: steps must be a list")
    steps: list[PipelineStep] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: steps[{index}] must be a mapping")
        kind = _pipeline_choice(path, f"steps[{index}].kind", item.get("kind"), STEP_KINDS)
        default_statistic = "sum" if kind == "location_sum" else "mean"
        statistic = _pipeline_choice(
            path,
            f"steps[{index}].statistic",
            item.get("statistic", default_statistic),
            STATISTICS,
        )
        per = _pipeline_choice(
            path,
            f"steps[{index}].per",
            item.get("per", "none"),
            PER_MODES,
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
            PipelineStep(
                kind=kind,
                input=source,
                output=output,
                statistic=statistic,
                per=per,
                unit=str(item.get("unit") or "").strip(),
                title=str(item.get("title") or "").strip(),
            )
        )
    return tuple(steps)


def _pipeline_choice(path: Path, key: str, value: Any, allowed: frozenset[str]) -> str:
    text = str(value or "").strip().lower()
    if text not in allowed:
        options = ", ".join(sorted(allowed))
        raise ValueError(f"{path}: {key} must be one of {options}, got {value!r}")
    return text


def water_raster_path(output_dir: Path, stem: str, water: str) -> Path:
    return output_dir / f"{stem}_{water}.tif"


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


def har_code_for(crop: CropSpec) -> str:
    return (crop.har_code or DEFAULT_HAR_CODE.get(crop.code, crop.code)).upper()


def harvested_area_water(water_management: str) -> str:
    code = water_management.upper()
    if code in RAIN_FED_WATERS:
        return "WSR"
    if code in IRRIGATED_WATERS:
        return "WSI"
    raise SystemExit(f"No harvested-area water supply (WSR/WSI) for {water_management}")


def mix_group_kcal(
    group_kcal_ha: Mapping[str, np.ndarray],
    group_har_ha: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per-group CADI cell calories. Masked kcal does not contribute."""
    out: dict[str, np.ndarray] = {}
    for code, kcal in group_kcal_ha.items():
        if code not in group_har_ha:
            raise KeyError(f"missing harvested area for mix group {code}")
        kcal_arr = np.asarray(kcal, dtype=np.float64)
        har = np.asarray(group_har_ha[code], dtype=np.float64)
        out[code] = np.where(np.isfinite(kcal_arr), kcal_arr * har, 0.0)
    if not out:
        raise ValueError("mix_group_kcal needs at least one crop group")
    return out


def mix_total_kcal(
    group_kcal_ha: Mapping[str, np.ndarray],
    group_har_ha: Mapping[str, np.ndarray],
) -> np.ndarray:
    """CADI cell calories: sum_g(kcal/ha_g × harvested_ha_g). Masked kcal does not contribute."""
    total: np.ndarray | None = None
    for contrib in mix_group_kcal(group_kcal_ha, group_har_ha).values():
        total = contrib if total is None else total + contrib
    if total is None:
        raise ValueError("mix_total_kcal needs at least one crop group")
    return total.astype(np.float32, copy=False)


def mix_allowed_ha(
    group_kcal_ha: Mapping[str, np.ndarray],
    group_har_ha: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Harvested hectares whose crop group still has a legal caloric yield."""
    total: np.ndarray | None = None
    for code, kcal in group_kcal_ha.items():
        if code not in group_har_ha:
            raise KeyError(f"missing harvested area for mix group {code}")
        kcal_arr = np.asarray(kcal, dtype=np.float64)
        har = np.asarray(group_har_ha[code], dtype=np.float64)
        contrib = np.where(np.isfinite(kcal_arr), har, 0.0)
        total = contrib if total is None else total + contrib
    if total is None:
        raise ValueError("mix_allowed_ha needs at least one crop group")
    return total


def mix_caloric_ha(group_har_ha: Mapping[str, np.ndarray]) -> np.ndarray:
    """Sum of caloric harvested hectares, including masked groups."""
    total: np.ndarray | None = None
    for har in group_har_ha.values():
        values = np.asarray(har, dtype=np.float64)
        total = values if total is None else total + values
    if total is None:
        raise ValueError("mix_caloric_ha needs at least one crop group")
    return total


def reassign_mix_kcal(
    allowed_kcal: np.ndarray,
    allowed_ha: np.ndarray,
    total_ha: np.ndarray,
    argmax_kcal_ha: np.ndarray,
) -> np.ndarray:
    """Fill empty harvested area with the remaining mix, or argmax if the mix is gone.

    Scale remaining calories by max(total_ha, allowed_ha) / allowed_ha so 50% empty
    doubles output. Cells with no legal mix but leftover area use argmax kcal/ha.
    """
    allowed_kcal = np.asarray(allowed_kcal, dtype=np.float64)
    allowed_ha = np.asarray(allowed_ha, dtype=np.float64)
    total_ha = np.asarray(total_ha, dtype=np.float64)
    argmax_kcal_ha = np.asarray(argmax_kcal_ha, dtype=np.float64)
    fill_ha = np.maximum(total_ha, allowed_ha)
    out = np.zeros(allowed_kcal.shape, dtype=np.float64)
    has_mix = allowed_ha > 0
    np.divide(fill_ha, allowed_ha, out=out, where=has_mix)
    out[has_mix] *= allowed_kcal[has_mix]
    empty = (~has_mix) & (fill_ha > 0) & np.isfinite(argmax_kcal_ha) & (argmax_kcal_ha > 0)
    out[empty] = argmax_kcal_ha[empty] * fill_ha[empty]
    return out.astype(np.float32, copy=False)


def crop_har_groups(crops: Iterable[CropSpec]) -> dict[int, str]:
    """Map calorie-bearing crop ids to their Module VI harvested-area group."""
    return {crop.crop_id: har_code_for(crop) for crop in crops if crop.crop_id}


def reassign_group_kcal(
    group_kcal: Mapping[str, np.ndarray],
    allowed_ha: np.ndarray,
    total_ha: np.ndarray,
    argmax_kcal_ha: np.ndarray,
    argmax: np.ndarray,
    crop_id_to_group: Mapping[int, str],
) -> dict[str, np.ndarray]:
    """Same fill as ``reassign_mix_kcal``, split across remaining mix groups.

    Cells with a legal mix keep each group's share and are scaled over leftover
    harvested area. Cells with no mix get argmax kcal on the winning crop's group.
    """
    allowed_ha = np.asarray(allowed_ha, dtype=np.float64)
    total_ha = np.asarray(total_ha, dtype=np.float64)
    argmax_kcal_ha = np.asarray(argmax_kcal_ha, dtype=np.float64)
    fill_ha = np.maximum(total_ha, allowed_ha)
    scale = np.zeros(allowed_ha.shape, dtype=np.float64)
    has_mix = allowed_ha > 0
    np.divide(fill_ha, allowed_ha, out=scale, where=has_mix)
    out = {
        code: np.asarray(kcal, dtype=np.float64) * scale
        for code, kcal in group_kcal.items()
    }
    empty = (~has_mix) & (fill_ha > 0) & np.isfinite(argmax_kcal_ha) & (argmax_kcal_ha > 0)
    if not np.any(empty):
        return out
    fill_kcal = argmax_kcal_ha * fill_ha
    argmax_ids = np.asarray(argmax)
    shape = fill_kcal.shape
    for crop_id, group in crop_id_to_group.items():
        hit = empty & (argmax_ids == crop_id)
        if not np.any(hit):
            continue
        if group not in out:
            out[group] = np.zeros(shape, dtype=np.float64)
        out[group][hit] += fill_kcal[hit]
    return out


def argmax_source_kcal(
    max_kcal_ha: np.ndarray,
    cropland_ha: np.ndarray,
    argmax: np.ndarray,
    crops: Iterable[CropSpec],
) -> dict[str, np.ndarray]:
    """Cell calories from the calorie-optimal crop (argmax aggregation)."""
    kcal_cell = np.asarray(max_kcal_ha, dtype=np.float64) * np.asarray(
        cropland_ha, dtype=np.float64
    )
    kcal_cell = np.where(np.isfinite(kcal_cell) & (kcal_cell > 0), kcal_cell, 0.0)
    argmax_ids = np.asarray(argmax)
    out: dict[str, np.ndarray] = {}
    for crop in crops:
        if not crop.crop_id:
            continue
        hit = argmax_ids == crop.crop_id
        if not np.any(hit):
            continue
        band = np.zeros(kcal_cell.shape, dtype=np.float64)
        band[hit] = kcal_cell[hit]
        out[crop.code] = band
    return out


def reassign_area_codes(reassign: str, reassign_area: str) -> tuple[str, ...]:
    if reassign == "none":
        return ()
    if reassign_area == "all":
        return (ALL_HAR_CODE,)
    if reassign_area == "all_but_fodder":
        return (ALL_HAR_CODE, FODDER_HAR_CODE)
    return ()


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
                har_code=str(item.get("har_code") or DEFAULT_HAR_CODE.get(code, code)).upper(),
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


def discover_har_rasters(gaez_root: Path) -> dict[tuple[str, str], Path]:
    """Index local RES06-HAR GeoTIFFs by (crop group, water supply)."""
    folder = gaez_root / HAR_RELATIVE
    index: dict[tuple[str, str], Path] = {}
    if not folder.exists():
        return index
    for path in folder.glob("GAEZ-V5.RES06-HAR.*.tif"):
        parsed = parse_res06_filename(path.name)
        if parsed is None or parsed.variable != "RES06-HAR":
            continue
        index[(parsed.crop, parsed.water_supply)] = path
    return index


def plan_layers(config: PfyConfig, water: str | None = None) -> Plan:
    current = _current_water(config, water)
    index = discover_ycx_rasters(config.gaez_root)
    on_disk = {
        crop
        for period, model, scenario, crop, water_code in index
        if period == config.time_period.upper()
        and model == config.climate_model.upper()
        and scenario == config.scenario.upper()
    }
    known = {crop.code for crop in config.crops}
    plan = Plan()
    plan.skipped = sorted(code for code in on_disk if code not in known)

    for crop in config.included_crops:
        path, actual = _pick_raster(index, config, crop.code, current)
        if path is None:
            plan.missing.append(crop)
            continue
        plan.used.append(ResolvedLayer(crop=crop, path=path, water_management=actual))
    if config.aggregation == "mix":
        har_index = discover_har_rasters(config.gaez_root)
        supply = harvested_area_water(current)
        groups = sorted({har_code_for(layer.crop) for layer in plan.used})
        for group in groups:
            path = har_index.get((group, supply))
            if path is None:
                plan.har_missing.append(f"{group}.{supply}")
            else:
                plan.har_used.append((group, path))
        if config.reassign != "none":
            extra = reassign_area_codes(config.reassign, config.reassign_area)
            used = {group for group, _path in plan.har_used}
            missing = set(plan.har_missing)
            for group in extra:
                if group in used or f"{group}.{supply}" in missing:
                    continue
                path = har_index.get((group, supply))
                if path is None:
                    plan.har_missing.append(f"{group}.{supply}")
                else:
                    plan.har_used.append((group, path))
    return plan


def compute_pfy(config: PfyConfig, plan: Plan, water: str | None = None) -> dict[str, Any]:
    current = _current_water(config, water)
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
    group_kcal: dict[str, np.ndarray] = {}
    region_ids = None
    if config.availability is not None:
        region_ids = config.availability.region_ids_for(
            (height, width), transform, crs
        )

    for layer in tqdm(plan.used, desc="crops", unit="crop"):
        with rasterio.open(layer.path) as src:
            if src.height != height or src.width != width:
                raise SystemExit(
                    f"Raster shape mismatch for {layer.crop.code}: "
                    f"{src.width}x{src.height} vs {width}x{height}"
                )
            data = src.read(1)
            if config.availability is not None and region_ids is not None:
                data = config.availability.apply(data, layer.crop.code, region_ids)
            kcal = yield_to_kcal_ha(
                data, layer.crop.kcal_per_100g, nodata=src.nodata
            )
        update_running_max(max_kcal, argmax, kcal, layer.crop.crop_id)
        if config.aggregation == "mix":
            group = har_code_for(layer.crop)
            if group not in group_kcal:
                group_kcal[group] = np.full((height, width), np.nan, dtype=np.float32)
            current_group = group_kcal[group]
            better = np.isfinite(kcal) & (
                np.isnan(current_group) | (kcal > current_group)
            )
            current_group[better] = kcal[better]

    share = _load_cropland_share(
        config.cropland_raster, (height, width), transform, crs
    )
    keep = np.isfinite(share) & (share > config.min_cropland_share)
    area_ha = row_cell_area_ha(transform, height).astype(np.float32)[:, None]
    cropland_ha = np.where(keep, share * area_ha, np.nan).astype(np.float32)

    if config.aggregation == "mix":
        if plan.har_missing:
            missing = ", ".join(plan.har_missing)
            raise SystemExit(
                f"Missing harvested-area rasters for mix aggregation: {missing}. "
                "Run setup-gaez --only harvested-area-water."
            )
        group_har = {
            group: _load_harvested_ha(path, (height, width), transform, crs)
            for group, path in plan.har_used
        }
        caloric_har = {
            group: har
            for group, har in group_har.items()
            if group not in {ALL_HAR_CODE, FODDER_HAR_CODE}
        }
        source_kcal = mix_group_kcal(group_kcal, caloric_har)
        total_kcal = sum(source_kcal.values(), np.zeros((height, width), dtype=np.float64))
        if config.reassign == "renormalize":
            allowed_ha = mix_allowed_ha(group_kcal, caloric_har)
            if config.reassign_area == "caloric":
                total_ha = mix_caloric_ha(caloric_har)
            elif config.reassign_area == "all":
                total_ha = group_har[ALL_HAR_CODE]
            else:
                total_ha = np.clip(
                    group_har[ALL_HAR_CODE] - group_har[FODDER_HAR_CODE],
                    0.0,
                    None,
                )
            source_kcal = reassign_group_kcal(
                source_kcal,
                allowed_ha,
                total_ha,
                max_kcal,
                argmax,
                crop_har_groups(config.crops),
            )
            total_kcal = sum(
                source_kcal.values(), np.zeros((height, width), dtype=np.float64)
            )
            formula = (
                "reassign remaining mix (or argmax if empty) over "
                f"{config.reassign_area} harvested area / "
                "(kcal_per_person_per_day * 365)"
            )
        else:
            formula = (
                "sum_g(max_{c in g}(yield_kg_ha_c * kcal_per_100g_c * 10) "
                "* harvested_ha_g) / (kcal_per_person_per_day * 365)"
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            kcal_ha = np.where(
                cropland_ha > 0, total_kcal / cropland_ha, np.nan
            ).astype(np.float32)
        denom = float(config.kcal_per_person_per_day) * DAYS_PER_YEAR
        pfy_cell = (total_kcal / denom).astype(np.float32)
        pfy_ha = pfy_from_kcal_ha(kcal_ha, config.kcal_per_person_per_day)
        kcal_title = "Caloric yield"
        kcal_description = "Mix caloric yield (kcal/ha cropland/year)"
    else:
        kcal_ha = max_kcal
        pfy_ha = pfy_from_kcal_ha(kcal_ha, config.kcal_per_person_per_day)
        pfy_cell = (pfy_ha * cropland_ha).astype(np.float32)
        source_kcal = argmax_source_kcal(
            max_kcal, cropland_ha, argmax, config.included_crops
        )
        formula = "max_c(yield_kg_ha_c * kcal_per_100g_c * 10)"
        kcal_title = "Maximum caloric yield"
        kcal_description = "Maximum caloric yield (kcal/ha/year)"

    apply_cropland_mask(
        (kcal_ha, pfy_ha, pfy_cell, argmax),
        share,
        config.min_cropland_share,
    )
    for band in source_kcal.values():
        apply_cropland_mask((band,), share, config.min_cropland_share, fill=0.0)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    float_profile = _output_profile(profile, "float32", np.nan)
    crop_profile = _output_profile(profile, "uint16", NODATA_CROP_ID)
    paths = {
        stem: water_raster_path(config.output_dir, stem, current)
        for stem in PFY_RASTER_STEMS
    }
    _write_raster(
        paths["max_kcal_ha"],
        kcal_ha,
        float_profile,
        description=kcal_description,
    )
    _write_raster(
        paths["pfy_per_ha"],
        pfy_ha,
        float_profile,
        description="People fed per hectare per year",
    )
    _write_raster(
        paths[PFY_POPULATION_STEM],
        pfy_cell,
        float_profile,
        description="People fed per grid cell per year",
    )
    _write_raster(
        paths["argmax_crop"],
        argmax,
        crop_profile,
        description="Calorie-optimal crop",
    )
    source_path = write_source_kcal_raster(
        water_raster_path(config.output_dir, SOURCE_KCAL_STEM, current),
        source_kcal,
        float_profile,
        crops=config.crops,
        aggregation=config.aggregation,
        water=current,
    )
    write_viridis_qml(
        paths["max_kcal_ha"],
        kcal_ha,
        unit="kcal/ha/year",
        title=kcal_title,
    )
    write_viridis_qml(
        paths["pfy_per_ha"],
        pfy_ha,
        unit="people/ha/year",
        title="People fed per hectare",
    )
    write_viridis_qml(
        paths[PFY_POPULATION_STEM],
        pfy_cell,
        unit="people/cell/year",
        title="People fed per cell",
    )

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
    shares = argmax_crop_shares(argmax)
    write_crop_qml(paths["argmax_crop"], config.crops, shares=shares)
    metadata = {
        "time_period": config.time_period,
        "climate_model": config.climate_model,
        "scenario": config.scenario,
        "water_management": current,
        "fallback_water_management": config.fallback_water_management,
        "kcal_per_person_per_day": config.kcal_per_person_per_day,
        "days_per_year": DAYS_PER_YEAR,
        "min_cropland_share": config.min_cropland_share,
        "aggregation": config.aggregation,
        "reassign": config.reassign,
        "reassign_area": config.reassign_area,
        "formula": formula,
        "harvested_area_water": (
            harvested_area_water(current) if config.aggregation == "mix" else None
        ),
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
        "harvested_area_used": [
            {"code": group, "path": str(path)} for group, path in plan.har_used
        ],
        "harvested_area_missing": plan.har_missing,
        "source_kcal": str(source_path) if source_path else None,
        "availability": (
            config.availability.metadata() if config.availability is not None else None
        ),
    }
    (config.output_dir / f"metadata_{current}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def print_plan(config: PfyConfig, plan: Plan, water: str | None = None) -> None:
    current = _current_water(config, water)
    print(
        f"{len(plan.used)} crop raster(s)  "
        f"{config.time_period}/{config.climate_model}/{config.scenario}  "
        f"water={current}  aggregation={config.aggregation}"
        + (
            f" fallback={config.fallback_water_management}"
            if config.fallback_water_management
            else ""
        )
        + (
            f" har={harvested_area_water(current)}"
            if config.aggregation == "mix"
            else ""
        )
        + (
            f" reassign={config.reassign}/{config.reassign_area}"
            if config.aggregation == "mix"
            else ""
        )
    )
    for layer in plan.used:
        flag = (
            f" [{layer.water_management}]"
            if layer.water_management != current
            else ""
        )
        print(
            f"  {layer.crop.crop_id:3d}  {layer.crop.code:<8}  "
            f"{layer.crop.kcal_per_100g:5.0f} kcal/100g  {layer.path.name}{flag}"
        )
    if plan.missing:
        missing = ", ".join(crop.code for crop in plan.missing)
        print(f"missing {current} rasters: {missing}")
    if plan.har_used:
        print("harvested area:")
        for group, path in plan.har_used:
            print(f"  {group:<8}  {path.name}")
    if plan.har_missing:
        print(f"missing harvested-area rasters: {', '.join(plan.har_missing)}")
    if plan.skipped:
        print(f"on disk but not in crops.yaml: {', '.join(plan.skipped)}")
    print(f"cropland: {config.cropland_raster}")
    if config.availability is not None:
        excluded = ", ".join(config.availability.globally_excluded()) or "(none)"
        print(
            f"availability: year={config.availability.year}  "
            f"regions={config.availability.regions_path}  "
            f"globally_excluded={excluded}"
        )
    print(f"output:   {config.output_dir}")
    for stem in PFY_RASTER_STEMS:
        print(f"  {water_raster_path(config.output_dir, stem, current).name}")
    print(f"  {water_raster_path(config.output_dir, SOURCE_KCAL_STEM, current).name}")


def run(
    config: PfyConfig,
    *,
    dry_run: bool,
    waters: list[str] | None = None,
    eu5_map: Any = None,
) -> list[Path]:
    selected = _selected_waters(config, waters)
    written: list[Path] = []
    for water in selected:
        plan = plan_layers(config, water)
        print_plan(config, plan, water)
        if dry_run:
            continue
        if not config.cropland_raster.exists():
            raise SystemExit(f"Cropland raster not found: {config.cropland_raster}")
        if config.aggregation == "mix" and plan.har_missing:
            missing = ", ".join(plan.har_missing)
            raise SystemExit(
                f"Missing harvested-area rasters for mix aggregation: {missing}. "
                "Run setup-gaez --only harvested-area-water."
            )
        if not plan.used:
            continue
        compute_pfy(config, plan, water)
        written.extend(
            water_raster_path(config.output_dir, stem, water)
            for stem in PFY_RASTER_STEMS
        )
        source_path = water_raster_path(config.output_dir, SOURCE_KCAL_STEM, water)
        if source_path.exists():
            written.append(source_path)
        print(f"wrote {config.output_dir}")
    written.extend(_run_steps(config, dry_run=dry_run, eu5_map=eu5_map))
    return written


def _selected_waters(config: PfyConfig, waters: list[str] | None) -> list[str]:
    if not waters:
        return list(config.water_management)
    selected = water_management_list(waters)
    allowed = set(config.water_management)
    unknown = [water for water in selected if water not in allowed]
    if unknown:
        raise SystemExit(
            f"water {', '.join(unknown)} not in {', '.join(config.water_management)}"
        )
    return selected


def _current_water(config: PfyConfig, water: str | None) -> str:
    if water:
        return water.upper()
    if config.water_management:
        return config.water_management[0]
    return "LRLM"


def _pick_raster(
    index: dict[tuple[str, str, str, str, str], Path],
    config: PfyConfig,
    crop: str,
    water: str,
) -> tuple[Path | None, str]:
    period = config.time_period.upper()
    model = config.climate_model.upper()
    scenario = config.scenario.upper()
    waters = [water]
    if config.fallback_water_management and config.fallback_water_management != water:
        waters.append(config.fallback_water_management)
    for code in waters:
        path = index.get((period, model, scenario, crop, code))
        if path is not None:
            return path, code
    return None, water


def _run_steps(
    config: PfyConfig,
    *,
    dry_run: bool,
    eu5_map: Any,
) -> list[Path]:
    from popsm.eu5_map import (
        GAEZ_CELL_MAPPING_NAME,
        UNMAPPED_GAEZ_LAND_AUDIT,
        UNMAPPED_GAEZ_LAND_NAME,
        Eu5MapConfig,
        default_config_path as eu5_map_config_path,
        divide_painted_by_location_size,
        location_ids,
        location_mean_from_georaster,
        ownable_location_colors,
        write_map_raster,
    )

    written: list[Path] = []
    loaded_map = eu5_map
    for step in config.steps:
        source = _step_input_path(config, step)
        dest = config.output_dir / step.output
        print(
            f"pfy  step {step.kind}  input={source.name}  "
            f"statistic={step.statistic}  per={step.per}"
        )
        print(f"  output: {dest}")
        if dry_run:
            continue
        if not source.exists():
            raise SystemExit(f"step {step.kind} missing input {source}")
        if step.kind not in {"location_mean", "location_sum"}:
            raise SystemExit(f"unknown step {step.kind}")
        if loaded_map is None:
            root = repo_root()
            path = eu5_map_config_path(root)
            if not path.exists():
                raise SystemExit(f"EU5 map config not found: {path}")
            loaded_map = Eu5MapConfig.load(path, root)
        if not loaded_map.locations_png.exists():
            raise SystemExit(f"EU5 locations.png not found: {loaded_map.locations_png}")
        if not loaded_map.labeling_baseline.exists():
            raise SystemExit(
                f"labeling baseline not found: {loaded_map.labeling_baseline}"
            )
        ids = location_ids(loaded_map.locations_png, scale=1.0)
        ownable = ownable_location_colors(loaded_map.labeling_baseline)
        mapping_path = config.output_dir / GAEZ_CELL_MAPPING_NAME
        overlap = step.statistic == "overlap"
        unmapped_path = config.output_dir / UNMAPPED_GAEZ_LAND_NAME if overlap else None
        audit_path = config.output_dir / UNMAPPED_GAEZ_LAND_AUDIT if overlap else None
        painted = location_mean_from_georaster(
            source,
            ids,
            loaded_map.transform,
            ownable_ids=ownable,
            statistic=step.statistic,
            mapping_path=mapping_path,
            unmapped_path=unmapped_path,
            audit_path=audit_path,
        )
        if step.per == "location_size":
            painted = divide_painted_by_location_size(
                painted,
                ids,
                loaded_map.labeling_baseline,
            )
            print("  density: location totals / location_size")
        write_map_raster(
            dest,
            painted,
            description=step.title or f"EU5 location {step.statistic}",
        )
        write_viridis_qml(
            dest,
            painted,
            unit=step.unit
            or (
                "people/year/size"
                if step.per == "location_size"
                else "people/year"
                if step.statistic in {"sum", "overlap"}
                else ""
            ),
            title=step.title or f"EU5 location {step.statistic}",
        )
        written.append(dest)
        print(f"  wrote {dest}")
        if mapping_path.exists():
            written.append(mapping_path)
            print(f"  wrote {mapping_path}")
            eu5_mapping = loaded_map.output_dir / GAEZ_CELL_MAPPING_NAME
            if eu5_mapping.resolve() != mapping_path.resolve():
                loaded_map.output_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(mapping_path, eu5_mapping)
                qml = mapping_path.with_suffix(".qml")
                if qml.exists():
                    shutil.copy2(qml, eu5_mapping.with_suffix(".qml"))
                print(f"  wrote {eu5_mapping}")
        if audit_path is not None and audit_path.exists():
            written.append(audit_path)
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            print(
                "  unmapped land GAEZ cells: "
                f"{audit['unmapped_land_cells']} of {audit['land_cells']} "
                f"({float(audit['unmapped_share_of_land']):.2%} of land); "
                f"{audit['unmapped_land_with_value']} with PFY>0, "
                f"lost={float(audit['unmapped_value_sum']):.4g}"
            )
        if unmapped_path is not None and unmapped_path.exists():
            written.append(unmapped_path)
            print(f"  wrote {unmapped_path}")
    return written


def _step_input_path(config: PfyConfig, step: PipelineStep) -> Path:
    if step.input == "first":
        if not config.water_management:
            raise SystemExit("steps need water_management")
        water = config.water_management[0]
    else:
        water = step.input
        if water not in config.water_management:
            raise SystemExit(
                f"step input {water} is not in {', '.join(config.water_management)}"
            )
    return water_raster_path(config.output_dir, PFY_POPULATION_STEM, water)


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


def _load_harvested_ha(
    path: Path,
    shape: tuple[int, int],
    transform: Affine,
    crs: Any,
) -> np.ndarray:
    """Harvested area in hectares, aligned to the yield grid. Invalid cells are 0.

    GAEZ RES06-HAR stores 1000 ha in the GeoTIFF scale tag; rasterio.read does
    not apply it, so this multiplies it in.
    """
    dest = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        nodata = src.nodata
        scale = _harvested_area_scale(src)
        same_grid = (
            src.height == shape[0]
            and src.width == shape[1]
            and src.transform == transform
        )
        if same_grid:
            data = src.read(1).astype(np.float32, copy=False)
        else:
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest,
                src_nodata=src.nodata,
                dst_nodata=np.nan,
            )
            data = dest
            nodata = np.nan
    out = np.asarray(data, dtype=np.float64)
    invalid = ~np.isfinite(out) | (out < 0)
    if nodata is not None and np.isfinite(nodata):
        invalid |= out == nodata
    out[invalid] = 0.0
    return out * scale


def _harvested_area_scale(src: Any) -> float:
    scales = src.scales
    if not scales:
        return 1.0
    scale = scales[0]
    if scale is None or not np.isfinite(scale) or scale == 0:
        return 1.0
    return float(scale)


def stretch_limits(data: np.ndarray, low: float = 2.0, high: float = 98.0) -> tuple[float, float]:
    """2–98 percentile stretch so a few extreme cells do not wash out the map."""
    finite = np.asarray(data, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(finite, [low, high])
    if vmin == vmax:
        vmax = vmin + 1.0
    return float(vmin), float(vmax)


def viridis_items(vmin: float, vmax: float) -> list[tuple[float, str]]:
    span = vmax - vmin
    return [(vmin + stop * span, color) for stop, color in VIRIDIS_STOPS]


def write_viridis_qml(
    tif_path: Path,
    data: np.ndarray,
    *,
    unit: str = "",
    title: str = "",
) -> Path:
    vmin, vmax = stretch_limits(data)
    items = viridis_items(vmin, vmax)
    renderer = ET.Element(
        "rasterrenderer",
        {
            "type": "singlebandpseudocolor",
            "band": "1",
            "opacity": "1",
            "alphaBand": "-1",
            "nodataColor": "",
            "classificationMin": _qml_number(vmin),
            "classificationMax": _qml_number(vmax),
        },
    )
    ET.SubElement(renderer, "rasterTransparency")
    origin = ET.SubElement(renderer, "minMaxOrigin")
    ET.SubElement(origin, "limits").text = "CumulativeCut"
    ET.SubElement(origin, "extent").text = "WholeRaster"
    ET.SubElement(origin, "statAccuracy").text = "Exact"
    ET.SubElement(origin, "cumulativeCutLower").text = "0.02"
    ET.SubElement(origin, "cumulativeCutUpper").text = "0.98"
    ET.SubElement(origin, "stdDevFactor").text = "2"
    shader = ET.SubElement(renderer, "rastershader")
    ramp = ET.SubElement(
        shader,
        "colorrampshader",
        {
            "colorRampType": "INTERPOLATED",
            "classificationMode": "1",
            "clip": "0",
            "minimumValue": _qml_number(vmin),
            "maximumValue": _qml_number(vmax),
            "labelPrecision": "4",
        },
    )
    _append_viridis_colorramp(ramp)
    suffix = f" {unit}" if unit else ""
    for value, color in items:
        ET.SubElement(
            ramp,
            "item",
            {
                "color": color,
                "value": _qml_number(value),
                "label": f"{_qml_number(value)}{suffix}",
                "alpha": "255",
            },
        )
    _append_ramp_legend(ramp, unit=unit, title=title)
    qml_path = tif_path.with_suffix(".qml")
    qml_path.write_text(_wrap_qgis_qml(renderer), encoding="utf-8")
    return qml_path


def argmax_crop_shares(argmax: np.ndarray) -> dict[int, float]:
    """Percent of crop-classified cells won by each crop id (excludes nodata)."""
    valid = np.asarray(argmax)[np.asarray(argmax) != NODATA_CROP_ID]
    if valid.size == 0:
        return {}
    ids, counts = np.unique(valid, return_counts=True)
    total = float(counts.sum())
    return {int(crop_id): 100.0 * float(count) / total for crop_id, count in zip(ids, counts)}


def qualitative_colors(n: int) -> list[tuple[int, int, int]]:
    """Distinct RGB triples for n legend entries. Does not cycle."""
    colors: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = {(247, 247, 247)}
    for rgb in CROP_PALETTE:
        if rgb not in seen:
            seen.add(rgb)
            colors.append(rgb)
        if len(colors) >= n:
            return colors
    extra = 0
    while len(colors) < n:
        hue = (0.07 + extra * 0.618033988749895) % 1.0
        sat = 0.78 - 0.22 * (extra % 3) / 2.0
        val = 0.93 - 0.22 * ((extra // 3) % 2)
        red, green, blue = hsv_to_rgb(hue, sat, val)
        rgb = (int(round(red * 255)), int(round(green * 255)), int(round(blue * 255)))
        extra += 1
        if rgb in seen or min(rgb) > 240:
            continue
        seen.add(rgb)
        colors.append(rgb)
        if extra > 500:
            break
    return colors[:n]


def _format_share(percent: float) -> str:
    if percent >= 0.1:
        return f"{percent:.1f}%"
    return f"{percent:.2f}%"


def write_crop_qml(
    tif_path: Path,
    crops: Iterable[CropSpec],
    *,
    present_ids: Iterable[int] | None = None,
    shares: Mapping[int, float] | None = None,
) -> Path:
    crop_list = [crop for crop in crops if crop.crop_id != NODATA_CROP_ID]
    if shares is not None:
        allowed = {int(crop_id) for crop_id in shares}
    elif present_ids is not None:
        allowed = {int(crop_id) for crop_id in present_ids}
    else:
        allowed = None
    visible = [
        crop for crop in crop_list if allowed is None or crop.crop_id in allowed
    ]
    if shares is not None:
        visible.sort(key=lambda crop: (-float(shares.get(crop.crop_id, 0.0)), crop.crop_id))
    colors = qualitative_colors(len(visible))
    renderer = ET.Element(
        "rasterrenderer",
        {
            "type": "paletted",
            "band": "1",
            "opacity": "1",
            "alphaBand": "-1",
            "nodataColor": "",
        },
    )
    ET.SubElement(renderer, "rasterTransparency")
    palette = ET.SubElement(renderer, "colorPalette")
    ET.SubElement(
        palette,
        "paletteEntry",
        {
            "value": str(NODATA_CROP_ID),
            "color": "#f7f7f7",
            "label": "No data",
            "alpha": "0",
        },
    )
    for crop, (red, green, blue) in zip(visible, colors):
        label = f"{crop.name} ({crop.code})"
        if shares is not None:
            label = f"{label}  {_format_share(float(shares.get(crop.crop_id, 0.0)))}"
        ET.SubElement(
            palette,
            "paletteEntry",
            {
                "value": str(crop.crop_id),
                "color": f"#{red:02x}{green:02x}{blue:02x}",
                "label": label,
                "alpha": "255",
            },
        )
    qml_path = tif_path.with_suffix(".qml")
    qml_path.write_text(_wrap_qgis_qml(renderer), encoding="utf-8")
    return qml_path


def _qml_number(value: float) -> str:
    return f"{value:.8g}"


def _hex_rgba(color: str) -> str:
    hex_color = color.lstrip("#")
    red = int(hex_color[0:2], 16)
    green = int(hex_color[2:4], 16)
    blue = int(hex_color[4:6], 16)
    return f"{red},{green},{blue},255"


def _append_viridis_colorramp(parent: ET.Element) -> None:
    ramp = ET.SubElement(parent, "colorramp", {"type": "gradient", "name": "Viridis"})
    option = ET.SubElement(ramp, "Option", {"type": "Map"})
    stops = ":".join(
        f"{stop};{_hex_rgba(color)};rgb;ccw"
        for stop, color in VIRIDIS_STOPS[1:-1]
    )
    ET.SubElement(option, "Option", {"type": "QString", "name": "color1", "value": _hex_rgba(VIRIDIS_STOPS[0][1])})
    ET.SubElement(option, "Option", {"type": "QString", "name": "color2", "value": _hex_rgba(VIRIDIS_STOPS[-1][1])})
    ET.SubElement(option, "Option", {"type": "QString", "name": "direction", "value": "ccw"})
    ET.SubElement(option, "Option", {"type": "QString", "name": "discrete", "value": "0"})
    ET.SubElement(option, "Option", {"type": "QString", "name": "rampType", "value": "gradient"})
    ET.SubElement(option, "Option", {"type": "QString", "name": "spec", "value": "rgb"})
    ET.SubElement(option, "Option", {"type": "QString", "name": "stops", "value": stops})


def _append_ramp_legend(parent: ET.Element, *, unit: str, title: str) -> None:
    settings = ET.SubElement(
        parent,
        "rampLegendSettings",
        {
            "minimumLabel": "",
            "maximumLabel": "",
            "prefix": f"{title}: " if title else "",
            "suffix": f" {unit}" if unit else "",
            "direction": "0",
            "orientation": "2",
            "useContinuousLegend": "1",
        },
    )
    numeric = ET.SubElement(settings, "numericFormat", {"id": "basic"})
    options = ET.SubElement(numeric, "Option", {"type": "Map"})
    ET.SubElement(options, "Option", {"type": "invalid", "name": "decimal_separator"})
    ET.SubElement(options, "Option", {"type": "int", "name": "decimals", "value": "2"})
    ET.SubElement(options, "Option", {"type": "int", "name": "rounding_type", "value": "0"})
    ET.SubElement(options, "Option", {"type": "bool", "name": "show_plus", "value": "false"})
    ET.SubElement(options, "Option", {"type": "bool", "name": "show_thousand_separator", "value": "true"})
    ET.SubElement(options, "Option", {"type": "bool", "name": "show_trailing_zeros", "value": "false"})
    ET.SubElement(options, "Option", {"type": "invalid", "name": "thousand_separator"})


def _wrap_qgis_qml(renderer: ET.Element) -> str:
    qgis = ET.Element(
        "qgis",
        {"version": "3.34.0", "styleCategories": "AllStyleCategories"},
    )
    pipe = ET.SubElement(qgis, "pipe")
    pipe.append(renderer)
    ET.SubElement(pipe, "brightnesscontrast", {"brightness": "0", "contrast": "0", "gamma": "1"})
    ET.SubElement(
        pipe,
        "huesaturation",
        {
            "saturation": "0",
            "grayscaleMode": "0",
            "invertColors": "0",
            "colorizeOn": "0",
            "colorizeRed": "255",
            "colorizeGreen": "128",
            "colorizeBlue": "128",
            "colorizeStrength": "100",
        },
    )
    ET.SubElement(pipe, "rasterresampler", {"maxOversampling": "2"})
    ET.SubElement(pipe, "resamplingStage").text = "ResampleFilter"
    ET.SubElement(qgis, "blendMode").text = "0"
    xml = ET.tostring(qgis, encoding="unicode")
    return '<!DOCTYPE qgis PUBLIC \'http://mrcc.com/qgis.dtd\' \'SYSTEM\'>\n' + xml + "\n"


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


def _write_raster(
    path: Path,
    data: np.ndarray,
    profile: dict[str, Any],
    *,
    description: str | None = None,
) -> None:
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(data, 1)
        if description:
            dest.set_band_description(1, description)


def source_label(code: str, crops: Iterable[CropSpec]) -> str:
    """Human name for a mix HAR group or an argmax crop code."""
    code = code.upper()
    for crop in crops:
        if crop.code == code:
            return crop.name
    for crop in crops:
        if crop.crop_id and har_code_for(crop) == code:
            return crop.name
    return code


def write_source_kcal_raster(
    path: Path,
    sources: Mapping[str, np.ndarray],
    profile: dict[str, Any],
    *,
    crops: Iterable[CropSpec],
    aggregation: str,
    water: str,
) -> Path | None:
    """Write per-source cell calories (kcal/year) as a multi-band GeoTIFF."""
    ranked = sorted(
        (
            (code, np.asarray(values, dtype=np.float32))
            for code, values in sources.items()
            if np.isfinite(values).any()
            and float(np.nanmax(np.where(np.isfinite(values), values, 0.0))) > 0
        ),
        key=lambda item: float(np.nansum(item[1])),
        reverse=True,
    )
    if not ranked:
        if path.exists():
            path.unlink()
        json_path = path.with_suffix(".json")
        if json_path.exists():
            json_path.unlink()
        return None
    crop_list = list(crops)
    out_profile = dict(profile)
    out_profile.update(count=len(ranked), nodata=0.0)
    with rasterio.open(path, "w", **out_profile) as dest:
        dest.update_tags(
            aggregation=aggregation,
            water_management=water,
            unit="kcal/year",
        )
        for index, (code, values) in enumerate(ranked, start=1):
            band = np.where(np.isfinite(values) & (values > 0), values, 0.0).astype(
                np.float32, copy=False
            )
            dest.write(band, index)
            dest.set_band_description(index, code)
    payload = {
        "water_management": water,
        "aggregation": aggregation,
        "unit": "kcal/year",
        "sources": [
            {
                "code": code,
                "name": source_label(code, crop_list),
                "band": index,
            }
            for index, (code, _values) in enumerate(ranked, start=1)
        ],
    }
    path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_source_kcal(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Return (codes, names, stack[n,h,w]) of source calories."""
    if not path.exists():
        raise FileNotFoundError(path)
    names_by_code: dict[str, str] = {}
    json_path = path.with_suffix(".json")
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        for item in raw.get("sources") or []:
            code = str(item.get("code", "")).upper()
            if code:
                names_by_code[code] = str(item.get("name") or code)
    with rasterio.open(path) as src:
        stack = src.read().astype(np.float64, copy=False)
        codes = [
            (src.descriptions[i] or f"band{i + 1}").upper()
            for i in range(src.count)
        ]
    names = [names_by_code.get(code, code) for code in codes]
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    return codes, names, stack


def _optional_upper(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value).upper()


def default_config_path() -> Path:
    return repo_root() / "config" / "pfy.yaml"
