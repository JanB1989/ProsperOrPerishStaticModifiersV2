"""Canonical farmed-good labor-output efficiency orchestration.

This module owns the boundary between researched component configuration,
physical yield rasters, the numerical efficiency core, and EU5 location
exports.  Historical access, HYDE, current cropland, and current raw-material
placement are intentionally absent from every canonical calculation here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

import numpy as np
import polars as pl
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
import yaml

from popsm.audit_layers import (
    AuditLayerConfig,
    audit_source_hashes,
    build_farmed_good_audit_layers,
    write_audit_layers,
)
from popsm.auxiliary_surfaces import (
    FRESHWATER_DISTANCE,
    FRESHWATER_LIFT,
    TERRAIN_LABOR,
    auxiliary_sidecar_path,
    validate_materialized_auxiliary_surface,
)
from popsm.custom_yields import (
    PROVIDER_FORMULAS,
    sidecar_path as custom_yield_sidecar_path,
    validate_materialized_irrigation_demand,
    validate_materialized_custom_yield,
)
from popsm.efficiency import (
    EfficiencyManifest,
    IrrigationLaborCoefficients,
    LaborCoefficients,
    NormalizationAnchors,
    array_sha256,
    calibrate_normalization_anchors,
    file_sha256,
    irrigation_labor_days,
    labor_output_efficiency,
    modifier_from_score,
    normalize_efficiency,
    sanitize_yield,
    stable_hash,
    validate_canonical_input,
)
from popsm.eu5_map import (
    Eu5MapConfig,
    default_config_path as eu5_map_config_path,
    reference_location_colors,
    reference_location_frame,
)
from popsm.gaez import discover_res05_rasters, repo_root, resolve_path
from popsm.location_exports import (
    CANONICAL_COLUMNS,
    FARMED_GOODS,
    ModifierPreview,
    build_location_exports,
    write_location_exports,
)
from popsm.location_overlap import (
    LocationOverlapIndex,
    geographic_grid_hash,
    load_or_build_location_overlap_index,
    write_location_value_raster,
)
from popsm.pfy import _output_profile, _write_raster, write_viridis_qml
from popsm.plant_registry import load_normalization_anchors, load_plant_registry


GOOD_CONFIG_DIR = Path("config/trade_goods/crops")
PIPELINE_CONFIG_PATH = Path("config/trade_goods/efficiency.yaml")
DEFAULT_EXPORT_DIR = Path("data/output_data/trade_goods/location_efficiency")
CUSTOM_PROVIDERS = frozenset(PROVIDER_FORMULAS)
CANONICAL_PROVIDERS = frozenset({"gaez_yxx", *CUSTOM_PROVIDERS})
CANONICAL_REGIMES = frozenset({"LRLM", "LILM"})


@dataclass(frozen=True)
class ComponentLabor:
    fixed_days_per_ha: float
    harvest_days_per_output_unit: float
    irrigation_days_per_ha: float
    terrain_days_per_ha: float
    terrain_labor_raster: Path | None = None
    terrain_labor_raster_unit: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "fixed_days_per_ha",
            "harvest_days_per_output_unit",
            "irrigation_days_per_ha",
            "terrain_days_per_ha",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.terrain_labor_raster is None:
            if self.terrain_labor_raster_unit is not None:
                raise ValueError(
                    "terrain_labor_raster_unit requires terrain_labor_raster"
                )
        elif self.terrain_labor_raster_unit != "person_days_per_ha":
            raise ValueError(
                "terrain_labor_raster must declare unit person_days_per_ha"
            )


@dataclass(frozen=True)
class FarmedComponent:
    id: str
    scientific_names: tuple[str, ...]
    output_form: str
    output_unit: str
    yield_provider: str
    gaez_crop: str | None
    relationship: str
    regimes: tuple[str, ...]
    output_conversion: float
    labor: ComponentLabor
    calibration_status: str
    confidence: str
    evidence_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    regime_yield_providers: Mapping[str, str] | None = None
    required: bool = True
    yield_rasters: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("component id must not be empty")
        if self.yield_provider not in CANONICAL_PROVIDERS:
            raise ValueError(
                f"{self.id}: unsupported canonical provider {self.yield_provider!r}"
            )
        resolved_providers = {
            self.provider_for(regime) for regime in self.regimes
        }
        unknown_regimes = set(self.regime_yield_providers or {}) - set(self.regimes)
        if unknown_regimes:
            raise ValueError(
                f"{self.id}: provider overrides reference undeclared regimes "
                f"{sorted(unknown_regimes)}"
            )
        if "gaez_yxx" in resolved_providers and not self.gaez_crop:
            raise ValueError(f"{self.id}: gaez_yxx requires gaez_crop")
        if resolved_providers != {"gaez_yxx"} and self.gaez_crop:
            raise ValueError(f"{self.id}: only gaez_yxx may declare gaez_crop")
        if not self.regimes or not set(self.regimes) <= CANONICAL_REGIMES:
            raise ValueError(f"{self.id}: regimes must be nonempty LRLM/LILM values")
        if not np.isfinite(self.output_conversion) or self.output_conversion <= 0:
            raise ValueError(f"{self.id}: output_conversion must be positive")
        if self.confidence not in {"low", "medium", "high"}:
            raise ValueError(f"{self.id}: confidence must be low, medium, or high")
        for regime in self.regimes:
            provider = self.provider_for(regime)
            if provider not in CANONICAL_PROVIDERS:
                raise ValueError(
                    f"{self.id}: unsupported canonical provider {provider!r}"
                )
            validate_canonical_input(
                "RES05-YXX" if provider == "gaez_yxx" else provider,
                regime,
            )

    def provider_for(self, regime: str) -> str:
        """Return the regime-specific provider, falling back to the legacy field."""

        return (self.regime_yield_providers or {}).get(regime, self.yield_provider)


@dataclass(frozen=True)
class FarmedGoodConfig:
    eu5_good: str
    output_dir: Path
    output_unit: str
    components: tuple[FarmedComponent, ...]
    path: Path
    anchor_path: Path
    modifier_minimum: float
    modifier_maximum: float
    diagnostics: tuple[str, ...]

    @property
    def gaez_crops(self) -> tuple[str, ...]:
        """Derived compatibility view; shared codes are allowed across goods."""

        return tuple(
            component.gaez_crop
            for component in self.components
            if component.gaez_crop is not None
        )


@dataclass(frozen=True)
class FarmedGoodsPipelineConfig:
    custom_yield_root: Path
    water_distance_raster: Path
    water_lift_raster: Path
    export_dir: Path
    irrigation_coefficients: IrrigationLaborCoefficients
    wdl_unit: str = "mm_per_growing_period"
    wdl_scale_to_mm: float = 1.0
    maximum_source_distance_km: float = 10.0
    maximum_lift_m: float = 50.0
    maximum_irrigation_person_days_per_ha: float = 200.0
    require_suitability_diagnostics: bool = True
    minimum_observed_fraction: float = 0.999999

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.minimum_observed_fraction) <= 1.0:
            raise ValueError("minimum_observed_fraction must be within [0, 1]")
        if self.wdl_unit != "mm_per_growing_period":
            raise ValueError("WDL must be declared in mm_per_growing_period")
        for name in (
            "wdl_scale_to_mm",
            "maximum_source_distance_km",
            "maximum_lift_m",
            "maximum_irrigation_person_days_per_ha",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @classmethod
    def load(
        cls,
        root: Path | None = None,
        path: Path | None = None,
    ) -> "FarmedGoodsPipelineConfig":
        root = root or repo_root()
        config_path = path or root / PIPELINE_CONFIG_PATH
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        irrigation = raw.get("irrigation_labor") or {}
        feasibility = raw.get("irrigation_feasibility") or {}
        water = raw.get("water_access") or {}
        return cls(
            custom_yield_root=resolve_path(
                root,
                str(raw.get("custom_yield_root", "data/input_data/custom_yields")),
            ),
            water_distance_raster=resolve_path(
                root,
                str(
                    water.get(
                        "distance_raster",
                        "data/input_data/hydrosheds/freshwater_distance_km.tif",
                    )
                ),
            ),
            water_lift_raster=resolve_path(
                root,
                str(
                    water.get(
                        "lift_raster",
                        "data/input_data/hydrosheds/freshwater_lift_m.tif",
                    )
                ),
            ),
            export_dir=resolve_path(
                root,
                str(raw.get("export_dir", DEFAULT_EXPORT_DIR.as_posix())),
            ),
            irrigation_coefficients=IrrigationLaborCoefficients(
                base_person_days_per_ha=float(
                    irrigation.get("base_person_days_per_ha", 5.0)
                ),
                per_mm=float(irrigation.get("per_mm", 0.01)),
                per_mm_km_distance=float(
                    irrigation.get("per_mm_km_distance", 0.0005)
                ),
                per_mm_m_lift=float(irrigation.get("per_mm_m_lift", 0.0001)),
            ),
            wdl_unit=str(irrigation.get("wdl_unit", "mm_per_growing_period")),
            wdl_scale_to_mm=float(irrigation.get("wdl_scale_to_mm", 1.0)),
            maximum_source_distance_km=float(
                feasibility.get("maximum_source_distance_km", 10.0)
            ),
            maximum_lift_m=float(feasibility.get("maximum_lift_m", 50.0)),
            maximum_irrigation_person_days_per_ha=float(
                feasibility.get("maximum_person_days_per_ha", 200.0)
            ),
            require_suitability_diagnostics=bool(
                raw.get("require_suitability_diagnostics", True)
            ),
            minimum_observed_fraction=float(
                raw.get("minimum_observed_fraction", 0.999999)
            ),
        )


@dataclass(frozen=True)
class FarmedGoodClimate:
    gaez_root: Path
    time_period: str = "HP0120"
    climate_model: str = "AGERA5"
    scenario: str = "HIST"


@dataclass(frozen=True)
class ResolvedCandidate:
    component: FarmedComponent
    regime: str
    yield_provider: str
    yield_path: Path
    wdl_path: Path | None
    sxx_path: Path | None
    sx3_path: Path | None
    terrain_labor_path: Path | None

    @property
    def identity(self) -> str:
        return f"{self.component.id}.{self.regime}"


@dataclass(frozen=True)
class GoodSurfaceResult:
    good: str
    raw_efficiency: Path
    viable: Path
    suitable_fraction: Path
    suitability_index: Path
    winner: Path
    winner_legend: Path
    candidates: tuple[ResolvedCandidate, ...]


@dataclass(frozen=True)
class LocationContext:
    config: Eu5MapConfig
    locations: pl.DataFrame
    ownable_ids: np.ndarray


@dataclass(frozen=True)
class GoodLocationResult:
    good: str
    frame: pl.DataFrame
    anchors: NormalizationAnchors
    parquet_path: Path
    csv_path: Path
    manifest_path: Path


def load_good_configs(root: Path | None = None) -> list[FarmedGoodConfig]:
    root = root or repo_root()
    folder = root / GOOD_CONFIG_DIR
    configs = [_load_good_config(path, root) for path in sorted(folder.glob("*.yaml"))]
    actual = tuple(config.eu5_good for config in configs)
    if actual != FARMED_GOODS:
        raise ValueError(f"farmed-good config set mismatch: {actual!r}")
    _validate_registry_membership(configs, root)
    return configs


def load_good_config(name: str, root: Path | None = None) -> FarmedGoodConfig:
    configs = {config.eu5_good: config for config in load_good_configs(root)}
    if name not in configs:
        raise SystemExit(
            f"Unknown farmed good {name!r}. Known: {', '.join(sorted(configs))}"
        )
    return configs[name]


def _load_good_config(path: Path, root: Path) -> FarmedGoodConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if int(raw.get("schema_version", 0)) != 2:
        raise ValueError(f"{path}: canonical farmed-good schema_version must be 2")
    good = str(raw.get("eu5_good") or "").strip()
    if good != path.stem:
        raise ValueError(f"{path}: eu5_good must match filename")
    if raw.get("metric") != "labor_output_efficiency":
        raise ValueError(f"{path}: metric must be labor_output_efficiency")
    if raw.get("aggregation") != "maximum_component_efficiency":
        raise ValueError(f"{path}: unsupported aggregation")
    if raw.get("location_statistic") != "geodesic_area_weighted_p75_positive":
        raise ValueError(f"{path}: unsupported location statistic")
    output_unit = str(raw.get("output_unit") or "").strip()
    normalization = raw.get("normalization") or {}
    modifier = raw.get("modifier_preview") or {}
    components = tuple(
        _load_component(path, output_unit, item, root)
        for item in (raw.get("components") or [])
    )
    if not components:
        raise ValueError(f"{path}: canonical good needs at least one component")
    ids = [component.id for component in components]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: component ids must be unique")
    return FarmedGoodConfig(
        eu5_good=good,
        output_dir=resolve_path(
            root,
            str(raw.get("output_dir", f"data/output_data/trade_goods/crops/{good}")),
        ),
        output_unit=output_unit,
        components=components,
        path=path,
        anchor_path=resolve_path(
            root,
            str(normalization.get("anchors", "config/normalization_anchors.yaml")),
        ),
        modifier_minimum=float(modifier.get("minimum", -0.3)),
        modifier_maximum=float(modifier.get("maximum", 0.3)),
        diagnostics=tuple(str(item) for item in (raw.get("diagnostics") or [])),
    )


def _load_component(
    path: Path,
    good_output_unit: str,
    raw: Mapping[str, Any],
    root: Path,
) -> FarmedComponent:
    labor = raw.get("labor") or {}
    component_output_unit = str(raw.get("output_unit") or "")
    if component_output_unit != good_output_unit:
        raise ValueError(f"{path}: component output_unit must match its good")
    rasters = raw.get("yield_rasters")
    return FarmedComponent(
        id=str(raw.get("id") or "").strip(),
        scientific_names=tuple(str(item) for item in raw.get("scientific_names") or []),
        output_form=str(raw.get("output_form") or "").strip(),
        output_unit=component_output_unit,
        yield_provider=str(raw.get("yield_provider") or "").strip().lower(),
        regime_yield_providers=(
            {
                str(key).strip().upper(): str(value).strip().lower()
                for key, value in (raw.get("regime_yield_providers") or {}).items()
            }
            if isinstance(raw.get("regime_yield_providers"), Mapping)
            else None
        ),
        gaez_crop=(
            str(raw["gaez_crop"]).strip().upper()
            if raw.get("gaez_crop")
            else None
        ),
        relationship=str(raw.get("relationship") or "direct").strip().lower(),
        regimes=tuple(str(item).strip().upper() for item in raw.get("regimes") or []),
        output_conversion=float(raw.get("output_conversion", 1.0)),
        labor=ComponentLabor(
            fixed_days_per_ha=float(labor.get("fixed_days_per_ha", 0.0)),
            harvest_days_per_output_unit=float(
                labor.get("harvest_days_per_output_unit", 0.0)
            ),
            irrigation_days_per_ha=float(
                labor.get("irrigation_days_per_ha", 0.0)
            ),
            terrain_days_per_ha=float(labor.get("terrain_days_per_ha", 0.0)),
            terrain_labor_raster=(
                resolve_path(root, str(labor["terrain_labor_raster"]))
                if labor.get("terrain_labor_raster")
                else None
            ),
            terrain_labor_raster_unit=(
                str(labor["terrain_labor_raster_unit"]).strip()
                if labor.get("terrain_labor_raster_unit")
                else None
            ),
        ),
        calibration_status=str(raw.get("calibration_status") or "").strip(),
        confidence=str(raw.get("confidence") or "low").strip().lower(),
        evidence_ids=tuple(str(item) for item in raw.get("evidence_ids") or []),
        source_ids=tuple(str(item) for item in raw.get("source_ids") or []),
        required=bool(raw.get("required", True)),
        yield_rasters=(
            {
                str(key).upper(): str(resolve_path(root, str(value)))
                for key, value in rasters.items()
            }
            if isinstance(rasters, Mapping)
            else None
        ),
    )


def _validate_registry_membership(
    configs: Iterable[FarmedGoodConfig],
    root: Path,
) -> None:
    registry = {entry.code: entry for entry in load_plant_registry(root)}
    for config in configs:
        for component in config.components:
            if not component.gaez_crop:
                continue
            entry = registry.get(component.gaez_crop)
            if entry is None or not entry.canonical:
                raise ValueError(
                    f"{config.path}: {component.gaez_crop} is not canonical in registry"
                )
            if config.eu5_good not in entry.canonical_goods:
                raise ValueError(
                    f"{config.path}: registry does not assign {component.gaez_crop} "
                    f"to {config.eu5_good}"
                )


def load_climate(root: Path | None = None) -> FarmedGoodClimate:
    root = root or repo_root()
    pfy_path = root / "config/pfy.yaml"
    raw = yaml.safe_load(pfy_path.read_text(encoding="utf-8")) or {}
    return FarmedGoodClimate(
        gaez_root=resolve_path(root, str(raw.get("gaez_root", "data/input_data/gaez"))),
        time_period=str(raw.get("time_period", "HP0120")).upper(),
        climate_model=str(raw.get("climate_model", "AGERA5")).upper(),
        scenario=str(raw.get("scenario", "HIST")).upper(),
    )


def plan_good(
    config: FarmedGoodConfig,
    climate: FarmedGoodClimate,
    pipeline: FarmedGoodsPipelineConfig,
    *,
    regimes: Iterable[str] | None = None,
) -> tuple[ResolvedCandidate, ...]:
    selected_regimes = (
        {str(item).upper() for item in regimes} if regimes is not None else None
    )
    yxx = discover_res05_rasters(climate.gaez_root, "YXX")
    wdl = discover_res05_rasters(climate.gaez_root, "WDL")
    sxx = discover_res05_rasters(climate.gaez_root, "SXX")
    sx3 = discover_res05_rasters(climate.gaez_root, "SX3")
    result: list[ResolvedCandidate] = []
    for component in config.components:
        for regime in component.regimes:
            if selected_regimes is not None and regime not in selected_regimes:
                continue
            key = (
                climate.time_period,
                climate.climate_model,
                climate.scenario,
                component.gaez_crop or "",
                regime,
            )
            yield_provider = component.provider_for(regime)
            if yield_provider == "gaez_yxx":
                yield_path = yxx.get(key) or _expected_gaez_path(
                    climate, "YXX", component.gaez_crop or "", regime
                )
                wdl_path = (
                    wdl.get(key)
                    or _expected_gaez_path(
                        climate, "WDL", component.gaez_crop or "", regime
                    )
                    if regime == "LILM"
                    else None
                )
                sxx_path = sxx.get(key) or _expected_gaez_path(
                    climate, "SXX", component.gaez_crop or "", regime
                )
                sx3_path = sx3.get(key) or _expected_gaez_path(
                    climate, "SX3", component.gaez_crop or "", regime
                )
            else:
                override = (component.yield_rasters or {}).get(regime)
                yield_path = (
                    Path(override)
                    if override
                    else pipeline.custom_yield_root
                    / config.eu5_good
                    / f"{component.id}.{regime}.tif"
                )
                wdl_path = (
                    pipeline.custom_yield_root
                    / config.eu5_good
                    / f"{component.id}.{regime}.wdl_mm.tif"
                    if regime == "LILM"
                    else None
                )
                sxx_path = None
                sx3_path = None
            result.append(
                ResolvedCandidate(
                    component=component,
                    regime=regime,
                    yield_provider=yield_provider,
                    yield_path=yield_path,
                    wdl_path=wdl_path,
                    sxx_path=sxx_path,
                    sx3_path=sx3_path,
                    terrain_labor_path=component.labor.terrain_labor_raster,
                )
            )
    if not result:
        requested = ", ".join(sorted(selected_regimes or []))
        raise SystemExit(f"{config.eu5_good}: no components for regimes {requested}")
    return tuple(result)


def _expected_gaez_path(
    climate: FarmedGoodClimate,
    variable: str,
    crop: str,
    regime: str,
) -> Path:
    name = f"RES05-{variable.upper().removeprefix('RES05-')}"
    filename = (
        f"GAEZ-V5.{name}.{climate.time_period}.{climate.climate_model}."
        f"{climate.scenario}.{crop}.{regime}.tif"
    )
    return climate.gaez_root / "DATA/GAEZ-V5/MAPSET" / name / filename


def print_good_plan(
    config: FarmedGoodConfig,
    candidates: Iterable[ResolvedCandidate],
    pipeline: FarmedGoodsPipelineConfig,
) -> None:
    candidates = tuple(candidates)
    print(
        f"{config.eu5_good}  {len(candidates)} component-regime candidate(s)  "
        "metric=labor_output_efficiency  location=P75-positive"
    )
    for candidate in candidates:
        state = "ok" if candidate.yield_path.exists() else "MISSING"
        print(
            f"  {candidate.component.id:<34} {candidate.regime:<4} "
            f"{candidate.yield_provider:<18} {state:<7} "
            f"{candidate.yield_path}"
        )
        if candidate.yield_provider in CUSTOM_PROVIDERS:
            provenance = custom_yield_sidecar_path(candidate.yield_path)
            state = "ok" if provenance.exists() else "MISSING"
            print(f"    yield provenance {state:<7} {provenance}")
        if candidate.wdl_path is not None:
            state = "ok" if candidate.wdl_path.exists() else "MISSING"
            print(f"    WDL {state:<7} {candidate.wdl_path}")
            if candidate.yield_provider in CUSTOM_PROVIDERS:
                provenance = custom_yield_sidecar_path(candidate.wdl_path)
                state = "ok" if provenance.exists() else "MISSING"
                print(f"      provenance {state:<7} {provenance}")
        if candidate.terrain_labor_path is not None:
            state = "ok" if candidate.terrain_labor_path.exists() else "MISSING"
            print(
                "    terrain labor "
                f"({candidate.component.labor.terrain_labor_raster_unit}) "
                f"{state:<7} {candidate.terrain_labor_path}"
            )
            provenance = auxiliary_sidecar_path(candidate.terrain_labor_path)
            state = "ok" if provenance.exists() else "MISSING"
            print(f"      provenance {state:<7} {provenance}")
    if any(item.regime == "LILM" for item in candidates):
        for label, path in (
            ("freshwater distance", pipeline.water_distance_raster),
            ("freshwater lift", pipeline.water_lift_raster),
        ):
            state = "ok" if path.exists() else "MISSING"
            print(f"    {label}: {state} {path}")
            provenance = auxiliary_sidecar_path(path)
            state = "ok" if provenance.exists() else "MISSING"
            print(f"      provenance: {state} {provenance}")
    print(f"  output: {config.output_dir}")


def _required_missing_paths(
    candidates: Iterable[ResolvedCandidate],
    pipeline: FarmedGoodsPipelineConfig,
) -> list[Path]:
    missing: set[Path] = set()
    has_irrigated = False
    for item in candidates:
        if item.component.required and not item.yield_path.exists():
            missing.add(item.yield_path)
        if (
            item.component.required
            and item.terrain_labor_path is not None
            and not item.terrain_labor_path.exists()
        ):
            missing.add(item.terrain_labor_path)
        if (
            item.component.required
            and item.terrain_labor_path is not None
            and not auxiliary_sidecar_path(item.terrain_labor_path).exists()
        ):
            missing.add(auxiliary_sidecar_path(item.terrain_labor_path))
        if (
            item.component.required
            and item.yield_provider in CUSTOM_PROVIDERS
            and not custom_yield_sidecar_path(item.yield_path).exists()
        ):
            missing.add(custom_yield_sidecar_path(item.yield_path))
        if item.regime == "LILM":
            has_irrigated = True
            if item.component.required and item.wdl_path is not None and not item.wdl_path.exists():
                missing.add(item.wdl_path)
            if (
                item.component.required
                and item.yield_provider in CUSTOM_PROVIDERS
                and item.wdl_path is not None
                and not custom_yield_sidecar_path(item.wdl_path).exists()
            ):
                missing.add(custom_yield_sidecar_path(item.wdl_path))
        if (
            item.component.required
            and item.yield_provider == "gaez_yxx"
            and pipeline.require_suitability_diagnostics
        ):
            for path in (item.sxx_path, item.sx3_path):
                if path is not None and not path.exists():
                    missing.add(path)
    if has_irrigated:
        for path in (pipeline.water_distance_raster, pipeline.water_lift_raster):
            if not path.exists():
                missing.add(path)
            if not auxiliary_sidecar_path(path).exists():
                missing.add(auxiliary_sidecar_path(path))
    return sorted(missing)


def build_good_surfaces(
    config: FarmedGoodConfig,
    climate: FarmedGoodClimate,
    pipeline: FarmedGoodsPipelineConfig,
    *,
    regimes: Iterable[str] | None = None,
    dry_run: bool = False,
    pilot_scope: Mapping[str, Any] | None = None,
) -> GoodSurfaceResult | None:
    candidates = plan_good(config, climate, pipeline, regimes=regimes)
    print_good_plan(config, candidates, pipeline)
    if dry_run:
        return None
    missing = _required_missing_paths(candidates, pipeline)
    if missing:
        listing = "\n".join(f"  {path}" for path in missing[:30])
        suffix = f"\n  ... {len(missing) - 30} more" if len(missing) > 30 else ""
        raise SystemExit(
            f"{config.eu5_good}: missing {len(missing)} required physical input(s). "
            "Run setup-gaez, materialize-custom-yields, and "
            f"materialize-auxiliary-surfaces as applicable:\n{listing}{suffix}"
        )

    custom_manifests: dict[Path, Mapping[str, Any]] = {}
    custom_irrigation_manifests: dict[Path, Mapping[str, Any]] = {}
    terrain_manifests: dict[Path, Mapping[str, Any]] = {}
    for candidate in candidates:
        if (
            candidate.terrain_labor_path is not None
            and candidate.terrain_labor_path not in terrain_manifests
        ):
            terrain_manifests[candidate.terrain_labor_path] = (
                validate_materialized_auxiliary_surface(
                    candidate.terrain_labor_path,
                    expected_kind=TERRAIN_LABOR,
                    expected_unit="person_days_per_ha",
                )
            )
        if candidate.yield_provider not in CUSTOM_PROVIDERS:
            continue
        custom_manifests[candidate.yield_path] = validate_materialized_custom_yield(
            candidate.yield_path,
            expected_provider=candidate.yield_provider,
            expected_output_unit=candidate.component.output_unit,
            required_evidence_ids=candidate.component.evidence_ids,
        )
        if candidate.regime == "LILM":
            assert candidate.wdl_path is not None
            custom_irrigation_manifests[candidate.wdl_path] = (
                validate_materialized_irrigation_demand(
                    candidate.wdl_path,
                    required_evidence_ids=candidate.component.evidence_ids,
                )
            )

    has_irrigated = any(item.regime == "LILM" for item in candidates)
    if has_irrigated:
        validate_materialized_auxiliary_surface(
            pipeline.water_distance_raster,
            expected_kind=FRESHWATER_DISTANCE,
            expected_unit="km",
        )
        validate_materialized_auxiliary_surface(
            pipeline.water_lift_raster,
            expected_kind=FRESHWATER_LIFT,
            expected_unit="m",
            expected_linked_distance=pipeline.water_distance_raster,
        )

    template_path = candidates[0].yield_path
    with rasterio.open(template_path) as template:
        profile = template.profile.copy()
        shape = (template.height, template.width)
        transform = template.transform
        crs = template.crs
    best = np.zeros(shape, dtype=np.float64)
    viable = np.zeros(shape, dtype=bool)
    required_missing = np.zeros(shape, dtype=bool)
    diagnostic_missing = np.zeros(shape, dtype=bool)
    winner = np.zeros(shape, dtype=np.uint16)
    suitable = np.zeros(shape, dtype=np.float64)
    suitability = np.zeros(shape, dtype=np.float64)
    legend: dict[int, dict[str, str]] = {}
    input_paths: list[Path] = []

    distance: np.ndarray | None = None
    lift: np.ndarray | None = None
    if has_irrigated:
        distance = _read_aligned(
            pipeline.water_distance_raster, shape, transform, crs, Resampling.bilinear
        )
        lift = _read_aligned(
            pipeline.water_lift_raster, shape, transform, crs, Resampling.bilinear
        )
        input_paths.extend(
            (
                pipeline.water_distance_raster,
                auxiliary_sidecar_path(pipeline.water_distance_raster),
                pipeline.water_lift_raster,
                auxiliary_sidecar_path(pipeline.water_lift_raster),
            )
        )

    for code, candidate in enumerate(candidates, start=1):
        if code > np.iinfo(np.uint16).max:
            raise ValueError("too many component/regime candidates")
        raw_yield, nodata = _read_aligned_with_nodata(
            candidate.yield_path, shape, transform, crs, Resampling.bilinear
        )
        gaez_structural_nodata = np.zeros(shape, dtype=bool)
        if candidate.yield_provider == "gaez_yxx":
            # RES05 is one complete global raster. Its declared nodata cells
            # are the provider's non-land / non-evaluated support, not a
            # missing tile or failed download. EU5 coastal and island
            # locations overlap those cells, so retain them as observed,
            # known-unsuitable zeroes. Custom materializations keep their
            # nodata as genuinely missing and continue to fail closed.
            gaez_structural_nodata = ~np.isfinite(raw_yield)
            if nodata is not None and np.isfinite(nodata):
                gaez_structural_nodata |= raw_yield == nodata
            raw_yield = np.where(gaez_structural_nodata, 0.0, raw_yield)
            nodata = None
        input_paths.append(candidate.yield_path)
        if candidate.yield_path in custom_manifests:
            input_paths.append(custom_yield_sidecar_path(candidate.yield_path))
        dynamic_irrigation: np.ndarray | float = 0.0
        dynamic_terrain: np.ndarray | float = 0.0
        if candidate.terrain_labor_path is not None:
            dynamic_terrain = _read_aligned(
                candidate.terrain_labor_path,
                shape,
                transform,
                crs,
                Resampling.bilinear,
            )
            input_paths.extend(
                (
                    candidate.terrain_labor_path,
                    auxiliary_sidecar_path(candidate.terrain_labor_path),
                )
            )
        if candidate.regime == "LILM":
            assert candidate.wdl_path is not None and distance is not None and lift is not None
            wdl_data, wdl_nodata = _read_aligned_with_nodata(
                candidate.wdl_path, shape, transform, crs, Resampling.bilinear
            )
            if wdl_nodata is not None and np.isfinite(wdl_nodata):
                wdl_data = np.where(wdl_data == wdl_nodata, np.nan, wdl_data)
            if candidate.yield_provider == "gaez_yxx":
                wdl_data = np.where(gaez_structural_nodata, 0.0, wdl_data)
            else:
                # Custom response zero is already an observed, non-growing
                # crop state (including explicit water/permafrost support).
                # It needs no irrigation, so a climate-template ocean gap in
                # WDL must not turn mixed coastal locations into missing data.
                known_zero_yield = np.isfinite(raw_yield) & (raw_yield == 0.0)
                wdl_data = np.where(
                    known_zero_yield & ~np.isfinite(wdl_data), 0.0, wdl_data
                )
            wdl_data = wdl_data * pipeline.wdl_scale_to_mm
            dynamic_irrigation = irrigation_labor_days(
                wdl_data,
                distance,
                lift,
                pipeline.irrigation_coefficients,
            )
            known_access = (
                np.isfinite(wdl_data)
                & np.isfinite(distance)
                & np.isfinite(lift)
                & np.isfinite(dynamic_irrigation)
            )
            yield_known = np.isfinite(raw_yield) & (raw_yield >= 0)
            if nodata is not None and np.isfinite(nodata):
                yield_known &= raw_yield != nodata
            infeasible = known_access & yield_known & (
                (distance > pipeline.maximum_source_distance_km)
                | (lift > pipeline.maximum_lift_m)
                | (
                    dynamic_irrigation
                    > pipeline.maximum_irrigation_person_days_per_ha
                )
            )
            structural_no_hydro = yield_known & (
                ~np.isfinite(distance) | ~np.isfinite(lift)
            )
            # A source beyond the declared low-technology budget is known to
            # be unavailable, not missing. HydroSHEDS DEM nodata also denotes
            # cells outside its evaluated land support (chiefly open-water
            # portions of mixed coastal GAEZ cells), so the irrigated branch
            # is unavailable there while LRLM remains eligible. Preserve NaN
            # for genuinely absent crop WDL so it still fails coverage checks.
            raw_yield = np.where(infeasible | structural_no_hydro, 0.0, raw_yield)
            input_paths.append(candidate.wdl_path)
            if candidate.wdl_path in custom_irrigation_manifests:
                input_paths.append(custom_yield_sidecar_path(candidate.wdl_path))
        yields = sanitize_yield(raw_yield, nodata=nodata)
        labor = candidate.component.labor
        surface = labor_output_efficiency(
            yields,
            output_conversion=candidate.component.output_conversion,
            labor=LaborCoefficients(
                fixed=labor.fixed_days_per_ha,
                yield_dependent=labor.harvest_days_per_output_unit,
                irrigation=(
                    labor.irrigation_days_per_ha
                    if candidate.regime == "LILM"
                    else 0.0
                ),
                terrain=labor.terrain_days_per_ha,
            ),
            irrigation_labor=dynamic_irrigation,
            terrain_labor=dynamic_terrain,
        )
        if candidate.component.required:
            required_missing |= surface.missing
        better = surface.viable & (~viable | (surface.values > best))
        best[better] = surface.values[better]
        viable |= surface.viable
        winner[better] = code

        if candidate.yield_provider == "gaez_yxx":
            assert candidate.sxx_path is not None and candidate.sx3_path is not None
            sxx = _read_fraction(
                candidate.sxx_path,
                shape,
                transform,
                crs,
                structural_nodata_zero=True,
            )
            sx3 = _read_fraction(
                candidate.sx3_path,
                shape,
                transform,
                crs,
                structural_nodata_zero=True,
            )
            if candidate.component.required and pipeline.require_suitability_diagnostics:
                diagnostic_missing |= ~np.isfinite(sxx) | ~np.isfinite(sx3)
            input_paths.extend((candidate.sxx_path, candidate.sx3_path))
        else:
            sxx = surface.viable.astype(np.float64)
            sx3 = surface.viable.astype(np.float64)
        # Extent/suitability describe whether any plant in the EU5 basket has
        # viable land.  They remain separate from the efficiency winner and
        # therefore use a union-like maximum rather than the winner mask.
        suitability = np.maximum(suitability, np.nan_to_num(sxx, nan=0.0))
        suitable = np.maximum(suitable, np.nan_to_num(sx3, nan=0.0))
        legend[code] = {
            "component": candidate.component.id,
            "regime": candidate.regime,
            "confidence": candidate.component.confidence,
            "provider": candidate.yield_provider,
        }

    raw_output = best.astype(np.float32)
    raw_output[required_missing] = np.nan
    viable_output = viable.astype(np.float32)
    viable_output[required_missing] = np.nan
    suitable_output = suitable.astype(np.float32)
    suitable_output[required_missing | diagnostic_missing] = np.nan
    suitability_output = suitability.astype(np.float32)
    suitability_output[required_missing | diagnostic_missing] = np.nan
    winner[required_missing] = 0

    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = config.output_dir / "raw_efficiency.tif"
    viable_path = config.output_dir / "viable.tif"
    suitable_path = config.output_dir / "suitable_fraction.tif"
    suitability_path = config.output_dir / "suitability_index.tif"
    winner_path = config.output_dir / "winning_component.tif"
    _write_geo_float(raw_path, raw_output, profile, f"{config.eu5_good} merchantable output per worker-day")
    _write_geo_float(viable_path, viable_output, profile, f"{config.eu5_good} viable land indicator")
    _write_geo_float(suitable_path, suitable_output, profile, f"{config.eu5_good} suitable fraction diagnostic")
    _write_geo_float(suitability_path, suitability_output, profile, f"{config.eu5_good} suitability diagnostic")
    _write_raster(
        winner_path,
        winner,
        _output_profile(profile, "uint16", 0),
        description=f"{config.eu5_good} winning component/regime id",
    )
    for path, data, unit, title in (
        (raw_path, raw_output, config.output_unit + "/worker-day", f"{config.eu5_good} labor-output efficiency"),
        (viable_path, viable_output, "fraction", f"{config.eu5_good} viable land"),
        (suitable_path, suitable_output, "fraction", f"{config.eu5_good} suitable fraction"),
        (suitability_path, suitability_output, "0..1", f"{config.eu5_good} suitability index"),
        (winner_path, winner.astype(np.float32), "component id", f"{config.eu5_good} winning component"),
    ):
        write_viridis_qml(path, data, unit=unit, title=title)
    legend_path = config.output_dir / "winning_component.json"
    legend_path.write_text(
        json.dumps({str(key): value for key, value in legend.items()}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    source_manifest = config.output_dir / "surface_manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "algorithm": "labor-output-efficiency-v1",
                "formula": (
                    "merchantable_yield / (fixed_labor + "
                    "harvest_labor_per_output_unit * merchantable_yield + "
                    "irrigation_labor + terrain_labor)"
                ),
                "raw_efficiency_unit": f"{config.output_unit}/worker-day",
                "component_selection": "cellwise maximum after common-unit conversion",
                "pilot_scope": dict(pilot_scope) if pilot_scope else None,
                "canonical_independence": [
                    "hyde",
                    "historical_availability",
                    "current_cropland",
                    "current_rgo",
                ],
                "config_sha256": file_sha256(config.path),
                "metadata_hashes": _canonical_metadata_hashes(config),
                "component_models": [
                    {
                        "id": item.component.id,
                        "regime": item.regime,
                        "provider": item.yield_provider,
                        "output_conversion": item.component.output_conversion,
                        "labor": {
                            "fixed_days_per_ha": (
                                item.component.labor.fixed_days_per_ha
                            ),
                            "harvest_days_per_output_unit": (
                                item.component.labor.harvest_days_per_output_unit
                            ),
                            "irrigation_days_per_ha": (
                                item.component.labor.irrigation_days_per_ha
                            ),
                            "terrain_days_per_ha": (
                                item.component.labor.terrain_days_per_ha
                            ),
                            "terrain_labor_raster": (
                                str(item.terrain_labor_path)
                                if item.terrain_labor_path is not None
                                else None
                            ),
                            "terrain_labor_raster_unit": (
                                item.component.labor.terrain_labor_raster_unit
                            ),
                        },
                        "calibration_status": item.component.calibration_status,
                    }
                    for item in candidates
                ],
                "inputs": {
                    str(path): file_sha256(path) for path in sorted(set(input_paths))
                },
                "outputs": {
                    "raw_efficiency": array_sha256(raw_output),
                    "viable": array_sha256(viable_output),
                    "suitable_fraction": array_sha256(suitable_output),
                    "suitability_index": array_sha256(suitability_output),
                    "winner": array_sha256(winner),
                },
                "output_files": {
                    str(path): file_sha256(path)
                    for path in (
                        raw_path,
                        viable_path,
                        suitable_path,
                        suitability_path,
                        winner_path,
                        legend_path,
                    )
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  wrote {raw_path}")
    return GoodSurfaceResult(
        good=config.eu5_good,
        raw_efficiency=raw_path,
        viable=viable_path,
        suitable_fraction=suitable_path,
        suitability_index=suitability_path,
        winner=winner_path,
        winner_legend=legend_path,
        candidates=candidates,
    )


def _read_aligned_with_nodata(
    path: Path,
    shape: tuple[int, int],
    transform: Any,
    crs: Any,
    resampling: Resampling,
) -> tuple[np.ndarray, float | None]:
    with rasterio.open(path) as src:
        nodata = src.nodata
        if (
            (src.height, src.width) == shape
            and src.transform == transform
            and src.crs == crs
        ):
            return src.read(1).astype(np.float64), nodata
        destination = np.full(shape, np.nan, dtype=np.float64)
        reproject(
            source=src.read(1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
        return destination, np.nan


def _read_aligned(
    path: Path,
    shape: tuple[int, int],
    transform: Any,
    crs: Any,
    resampling: Resampling,
) -> np.ndarray:
    data, nodata = _read_aligned_with_nodata(path, shape, transform, crs, resampling)
    if nodata is not None and np.isfinite(nodata):
        data = np.where(data == nodata, np.nan, data)
    return data


def _read_fraction(
    path: Path,
    shape: tuple[int, int],
    transform: Any,
    crs: Any,
    *,
    structural_nodata_zero: bool = False,
) -> np.ndarray:
    data = _read_aligned(path, shape, transform, crs, Resampling.bilinear)
    if structural_nodata_zero:
        data = np.nan_to_num(data, nan=0.0)
    finite = np.isfinite(data)
    if np.any(finite) and float(np.nanmax(data)) > 1.0:
        data = data / 10_000.0
    return np.clip(data, 0.0, 1.0)


def _write_geo_float(
    path: Path,
    data: np.ndarray,
    profile: Mapping[str, Any],
    description: str,
) -> Path:
    _write_raster(
        path,
        np.asarray(data, dtype=np.float32),
        _output_profile(dict(profile), "float32", np.nan),
        description=description,
    )
    return path


def _config_repository_root(config_path: Path) -> Path | None:
    for parent in config_path.resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return None


def _canonical_metadata_hashes(config: FarmedGoodConfig) -> dict[str, str]:
    root = _config_repository_root(config.path)
    if root is None:
        return {}
    paths = {
        "pipeline": root / PIPELINE_CONFIG_PATH,
        "climate_selection": root / "config/pfy.yaml",
        "plant_registry": root / "config/plant_registry.yaml",
        "custom_taxon_registry": root / "config/custom_taxon_registry.yaml",
        "custom_yield_jobs": root / "config/custom_yields.yaml",
        "environmental_input_jobs": root / "config/environmental_inputs.yaml",
        "auxiliary_surface_jobs": root / "config/auxiliary_surfaces.yaml",
        "data_sources": root / "config/data_sources.yaml",
        "evidence_catalog": root / "research/farmed_goods/evidence_catalog.yaml",
        "model_card": (
            root / "research/farmed_goods/model_cards" / f"{config.eu5_good}.yaml"
        ),
    }
    return {
        name: file_sha256(path)
        for name, path in paths.items()
        if path.exists()
    }


def build_location_context(root: Path | None = None) -> LocationContext:
    root = root or repo_root()
    map_path = eu5_map_config_path(root)
    eu5 = Eu5MapConfig.load(map_path, root)
    if not eu5.locations_png.exists():
        raise FileNotFoundError(f"EU5 locations.png not found: {eu5.locations_png}")
    locations = reference_location_frame(eu5.labeling_baseline)
    if "location_tag" not in locations.columns:
        raise ValueError(f"{eu5.labeling_baseline}: missing location_tag")
    ownable = reference_location_colors(eu5.labeling_baseline)
    return LocationContext(eu5, locations, ownable)


def build_good_locations(
    config: FarmedGoodConfig,
    surfaces: GoodSurfaceResult,
    context: LocationContext,
    *,
    calibrate_normalizers: bool = False,
    minimum_observed_fraction: float = 0.999999,
    overlap_index: LocationOverlapIndex | None = None,
) -> GoodLocationResult:
    if overlap_index is None:
        grid_hash = geographic_grid_hash(surfaces.raw_efficiency)
        cache = context.config.output_dir / "location_overlap" / grid_hash
        overlap_index = load_or_build_location_overlap_index(
            cache,
            context.config.locations_png,
            context.config.transform,
            surfaces.raw_efficiency,
            context.ownable_ids,
        )
    raw = overlap_index.aggregate(
        surfaces.raw_efficiency,
        extent_raster=surfaces.suitable_fraction,
        winner_raster=surfaces.winner,
        quantile=0.75,
    )
    if not 0.0 <= float(minimum_observed_fraction) <= 1.0:
        raise ValueError("minimum_observed_fraction must be within [0, 1]")
    unobserved = (
        ~np.isfinite(raw.raw_efficiency) | (raw.observed_fraction <= 0.0)
    )
    if np.any(unobserved):
        examples = raw.location_ids[unobserved][:10].tolist()
        raise ValueError(
            f"{config.eu5_good}: required physical inputs are wholly missing within "
            f"{int(np.count_nonzero(unobserved))} ownable locations; ids={examples}"
        )
    partial_coverage = raw.observed_fraction < minimum_observed_fraction
    if (
        raw.extent is None
        or raw.extent_observed_fraction is None
        or raw.winner_code is None
    ):
        raise ValueError(f"{config.eu5_good}: overlap aggregation lacks diagnostics")
    unobserved_extent = (
        ~np.isfinite(raw.extent)
        | ~np.isfinite(raw.extent_observed_fraction)
        | (raw.extent_observed_fraction <= 0.0)
    )
    if np.any(unobserved_extent):
        examples = raw.location_ids[unobserved_extent][:10].tolist()
        raise ValueError(
            f"{config.eu5_good}: suitability diagnostic is wholly missing "
            f"within {int(np.count_nonzero(unobserved_extent))} ownable "
            f"locations; ids={examples}"
        )
    partial_coverage |= (
        raw.extent_observed_fraction < minimum_observed_fraction
    )

    anchors_by_good = load_normalization_anchors(path=config.anchor_path)
    configured = anchors_by_good[config.eu5_good]
    if calibrate_normalizers:
        anchors = calibrate_normalization_anchors(
            config.eu5_good,
            raw.raw_efficiency,
            recalibrate=True,
        )
    else:
        if not configured.calibrated or configured.status != "accepted":
            raise ValueError(
                f"{config.eu5_good}: normalization anchors are uncalibrated; "
                "rerun with --calibrate-normalizers after all physical inputs are complete"
            )
        assert configured.log_q05 is not None and configured.log_q95 is not None
        anchors = NormalizationAnchors(
            config.eu5_good,
            configured.log_q05,
            configured.log_q95,
        )
    scores = normalize_efficiency(raw.raw_efficiency, anchors)
    winners = raw.winner_code

    values = pl.DataFrame(
        {
            "color_id": raw.location_ids.astype(np.uint32),
            "raw_efficiency": raw.raw_efficiency,
            "score_0_1": scores,
            "suitable_fraction": np.clip(raw.extent, 0.0, 1.0),
            "viable_fraction": np.clip(raw.viable_fraction, 0.0, 1.0),
            "winner_code": winners,
        }
    )
    legend = json.loads(surfaces.winner_legend.read_text(encoding="utf-8"))
    winner_component: list[str] = []
    winner_regime: list[str] = []
    confidence: list[str] = []
    for code in values.get_column("winner_code").to_list():
        item = legend.get(str(int(code)), {}) if code else {}
        winner_component.append(str(item.get("component") or "none"))
        winner_regime.append(str(item.get("regime") or "none"))
        confidence.append(str(item.get("confidence") or "none"))
    values = values.with_columns(
        pl.Series("winner_component", winner_component),
        pl.Series("winner_regime", winner_regime),
        pl.Series("confidence", confidence),
    )
    location_keys = context.locations.select("color_id", "location_tag").unique()
    frame = (
        values.join(location_keys, on="color_id", how="left", validate="1:1")
        .with_columns(
            pl.lit(config.eu5_good).alias("eu5_good"),
            pl.Series("missing_flag", partial_coverage),
        )
        .select(CANONICAL_COLUMNS)
        .sort("location_tag")
    )
    if frame.get_column("location_tag").null_count():
        raise ValueError(f"{config.eu5_good}: location color is missing a tag")

    raw_map_path = config.output_dir / "location_raw_efficiency.tif"
    score_map_path = config.output_dir / "location_score_0_1.tif"
    extent_map_path = config.output_dir / "location_suitable_fraction.tif"
    viable_map_path = config.output_dir / "location_viable_fraction.tif"
    winner_map_path = config.output_dir / "location_winning_component.tif"
    modifier_map_path = config.output_dir / "location_modifier_preview.tif"

    # Paint in row windows; the native map has 134 million pixels and must
    # never be expanded into full in-memory id/value arrays.
    def write_location_layer(
        path: Path,
        data: np.ndarray,
        *,
        description: str,
        unit: str,
        title: str,
    ) -> None:
        write_location_value_raster(
            context.config.locations_png,
            path,
            raw.location_ids,
            data,
            description=description,
        )
        write_viridis_qml(path, data, unit=unit, title=title)

    write_location_layer(
        raw_map_path,
        raw.raw_efficiency,
        description="EU5 location P75 labor-output efficiency",
        unit=config.output_unit + "/worker-day",
        title=f"{config.eu5_good} raw location efficiency",
    )
    write_location_layer(
        score_map_path,
        scores,
        description="EU5 location normalized farmed-good score",
        unit="0..1",
        title=f"{config.eu5_good} normalized location score",
    )
    modifier_preview = modifier_from_score(
        scores,
        minimum=config.modifier_minimum,
        maximum=config.modifier_maximum,
    )
    write_location_layer(
        modifier_map_path,
        modifier_preview,
        description="EU5 location signed farmed-good modifier preview",
        unit="modifier",
        title=f"{config.eu5_good} signed modifier preview",
    )
    write_location_layer(
        extent_map_path,
        raw.extent,
        description="EU5 location suitable extent diagnostic",
        unit="fraction",
        title=f"{config.eu5_good} suitable extent",
    )
    write_location_layer(
        viable_map_path,
        raw.viable_fraction,
        description="EU5 location viable-area fraction",
        unit="fraction",
        title=f"{config.eu5_good} viable extent",
    )
    write_location_layer(
        winner_map_path,
        winners.astype(np.float64),
        description="EU5 location winning component/regime code",
        unit="component id",
        title=f"{config.eu5_good} winning component",
    )

    parquet_path = config.output_dir / "location_efficiency.parquet"
    csv_path = config.output_dir / "location_efficiency.csv"
    frame.write_parquet(parquet_path)
    frame.write_csv(csv_path)
    manifest = EfficiencyManifest(
        good=config.eu5_good,
        anchors=anchors,
        input_hashes={
            "surface_manifest": file_sha256(config.output_dir / "surface_manifest.json"),
            "locations_png": file_sha256(context.config.locations_png),
            "location_overlap_index": overlap_index.index_hash,
            "location_reference": stable_hash(
                context.locations.select("location_tag", "color_id")
                .sort("location_tag")
                .to_dicts()
            ),
        },
        config_hash=file_sha256(config.path),
        output_hashes={
            "location_frame": stable_hash(frame.to_dicts()),
            "raw_location_raster": file_sha256(raw_map_path),
            "score_location_raster": file_sha256(score_map_path),
            "extent_location_raster": file_sha256(extent_map_path),
            "viable_location_raster": file_sha256(viable_map_path),
            "winner_location_raster": file_sha256(winner_map_path),
            "modifier_preview_raster": file_sha256(modifier_map_path),
        },
    )
    manifest_path = config.output_dir / "efficiency_manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    print(f"  wrote {parquet_path}")
    return GoodLocationResult(
        good=config.eu5_good,
        frame=frame,
        anchors=anchors,
        parquet_path=parquet_path,
        csv_path=csv_path,
        manifest_path=manifest_path,
    )


def _write_normalization_anchors_atomic(
    path: Path,
    anchors: Mapping[str, NormalizationAnchors],
) -> None:
    """Commit a complete calibration set with one same-filesystem replace."""

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    goods = raw.setdefault("goods", {})
    expected = set(FARMED_GOODS)
    if set(anchors) != expected:
        raise ValueError(
            "atomic normalization calibration must cover exactly all 25 goods"
        )
    for good in FARMED_GOODS:
        anchor = anchors[good]
        if anchor.good != good:
            raise ValueError(f"normalization anchor key mismatch for {good}")
        goods[good] = {
            "status": "accepted",
            "log_q05": anchor.log_q05,
            "log_q95": anchor.log_q95,
        }
    rendered = yaml.safe_dump(raw, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_surface_provenance(config: FarmedGoodConfig, path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("pilot_scope"):
        raise ValueError(
            f"{config.eu5_good}: provider-filtered pilot cannot enter the "
            "canonical all-good export"
        )
    if document.get("config_sha256") != file_sha256(config.path):
        raise ValueError(f"{config.eu5_good}: surface manifest has a stale config")
    if document.get("metadata_hashes") != _canonical_metadata_hashes(config):
        raise ValueError(f"{config.eu5_good}: surface manifest metadata is stale")
    for label in ("inputs", "output_files"):
        entries = document.get(label)
        if not isinstance(entries, dict) or not entries:
            raise ValueError(
                f"{config.eu5_good}: surface manifest lacks {label} hashes"
            )
        for filename, expected in entries.items():
            file_path = Path(filename)
            if not file_path.exists() or file_sha256(file_path) != expected:
                raise ValueError(
                    f"{config.eu5_good}: stale or missing surface {label} file "
                    f"{file_path}"
                )


def _validate_good_location_export(
    config: FarmedGoodConfig,
    frame: pl.DataFrame,
    anchors: NormalizationAnchors,
    context: LocationContext,
    overlap_indexes: dict[str, LocationOverlapIndex],
) -> str:
    manifest_path = config.output_dir / "efficiency_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} is missing")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_sha256", None)
    if claimed != stable_hash(document):
        raise ValueError(f"{config.eu5_good}: efficiency manifest hash is invalid")
    if document.get("good") != config.eu5_good:
        raise ValueError(f"{config.eu5_good}: efficiency manifest good mismatch")
    if document.get("config_hash") != file_sha256(config.path):
        raise ValueError(f"{config.eu5_good}: efficiency manifest config is stale")
    manifest_anchor = document.get("anchors") or {}
    if (
        manifest_anchor.get("good") != config.eu5_good
        or manifest_anchor.get("log_q05") != anchors.log_q05
        or manifest_anchor.get("log_q95") != anchors.log_q95
    ):
        raise ValueError(f"{config.eu5_good}: score anchors are stale")

    surface_manifest = config.output_dir / "surface_manifest.json"
    inputs = document.get("input_hashes") or {}
    grid_hash = geographic_grid_hash(config.output_dir / "raw_efficiency.tif")
    if grid_hash not in overlap_indexes:
        overlap_indexes[grid_hash] = load_or_build_location_overlap_index(
            context.config.output_dir / "location_overlap" / grid_hash,
            context.config.locations_png,
            context.config.transform,
            config.output_dir / "raw_efficiency.tif",
            context.ownable_ids,
        )
    current_reference_hash = stable_hash(
        context.locations.select("location_tag", "color_id")
        .sort("location_tag")
        .to_dicts()
    )
    expected_inputs = {
        "surface_manifest": file_sha256(surface_manifest),
        "locations_png": file_sha256(context.config.locations_png),
        "location_overlap_index": overlap_indexes[grid_hash].index_hash,
        "location_reference": current_reference_hash,
    }
    if inputs != expected_inputs:
        raise ValueError(f"{config.eu5_good}: location inputs are stale")
    _validate_surface_provenance(config, surface_manifest)

    ordered = frame.sort("location_tag")
    outputs = document.get("output_hashes") or {}
    if outputs.get("location_frame") != stable_hash(ordered.to_dicts()):
        raise ValueError(f"{config.eu5_good}: location table hash is stale")
    raster_outputs = {
        "raw_location_raster": "location_raw_efficiency.tif",
        "score_location_raster": "location_score_0_1.tif",
        "extent_location_raster": "location_suitable_fraction.tif",
        "viable_location_raster": "location_viable_fraction.tif",
        "winner_location_raster": "location_winning_component.tif",
        "modifier_preview_raster": "location_modifier_preview.tif",
    }
    for key, filename in raster_outputs.items():
        raster_path = config.output_dir / filename
        if not raster_path.exists() or outputs.get(key) != file_sha256(raster_path):
            raise ValueError(f"{config.eu5_good}: stale location artifact {filename}")

    expected_scores = normalize_efficiency(
        ordered.get_column("raw_efficiency").to_numpy(), anchors
    )
    actual_scores = ordered.get_column("score_0_1").to_numpy()
    if not np.allclose(expected_scores, actual_scores, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{config.eu5_good}: normalized scores do not match raw values/anchors"
        )
    return str(claimed)


def export_all_locations(
    root: Path | None = None,
    *,
    pipeline: FarmedGoodsPipelineConfig | None = None,
    audits: pl.DataFrame | None = None,
    normalization_anchors: Mapping[str, NormalizationAnchors] | None = None,
    validate_only: bool = False,
) -> tuple[Path, ...]:
    root = root or repo_root()
    pipeline = pipeline or FarmedGoodsPipelineConfig.load(root)
    configs = load_good_configs(root)
    preview_bounds = {
        (config.modifier_minimum, config.modifier_maximum) for config in configs
    }
    if len(preview_bounds) != 1:
        raise ValueError(
            "combined export requires one shared modifier-preview transform"
        )
    preview_minimum, preview_maximum = preview_bounds.pop()
    anchor_paths = {config.anchor_path for config in configs}
    if len(anchor_paths) != 1:
        raise ValueError("all farmed goods must share one normalization anchor file")
    anchor_path = anchor_paths.pop()
    context = build_location_context(root)
    supplied_anchors = (
        dict(normalization_anchors) if normalization_anchors is not None else None
    )
    if supplied_anchors is not None and set(supplied_anchors) != set(FARMED_GOODS):
        raise ValueError("supplied normalization anchors must cover exactly all 25 goods")
    frames: list[pl.DataFrame] = []
    anchors: dict[str, NormalizationAnchors] = {}
    manifest_hashes: dict[str, str] = {}
    overlap_indexes: dict[str, LocationOverlapIndex] = {}
    for config in configs:
        path = config.output_dir / "location_efficiency.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run compute-trade-good {config.eu5_good} first"
            )
        frame = pl.read_parquet(path)
        if supplied_anchors is not None:
            anchor = supplied_anchors[config.eu5_good]
            if anchor.good != config.eu5_good:
                raise ValueError(
                    f"supplied normalization anchor key mismatch for {config.eu5_good}"
                )
            anchors[config.eu5_good] = anchor
        else:
            configured = load_normalization_anchors(path=config.anchor_path)[
                config.eu5_good
            ]
            if not configured.calibrated or configured.status != "accepted":
                raise ValueError(
                    f"{config.eu5_good}: normalization anchors are not accepted"
                )
            assert configured.log_q05 is not None and configured.log_q95 is not None
            anchors[config.eu5_good] = NormalizationAnchors(
                config.eu5_good,
                configured.log_q05,
                configured.log_q95,
            )
        manifest_hashes[config.eu5_good] = _validate_good_location_export(
            config,
            frame,
            anchors[config.eu5_good],
            context,
            overlap_indexes,
        )
        frames.append(frame)
    canonical = pl.concat(frames, how="vertical")
    ownable = context.locations.select("location_tag").unique()
    audit_hashes: dict[str, str]
    audit_written: tuple[Path, ...] = ()
    if audits is None:
        audit_config = AuditLayerConfig.load(root)
        audit_template_candidates = (
            audit_config.hyde_cropland_raster,
            audit_config.availability_dir / "regions.tif",
        )
        audit_template = next(
            (path for path in audit_template_candidates if path.exists()),
            None,
        )
        if audit_template is None:
            # The audit builder will report the configured missing-source
            # policy. This fallback supplies a grid only for explicit `flags`
            # mode when every audit raster is absent.
            audit_template = configs[0].output_dir / "raw_efficiency.tif"
        audit_grid_hash = geographic_grid_hash(audit_template)
        if audit_grid_hash not in overlap_indexes:
            overlap_indexes[audit_grid_hash] = load_or_build_location_overlap_index(
                context.config.output_dir / "location_overlap" / audit_grid_hash,
                context.config.locations_png,
                context.config.transform,
                audit_template,
                context.ownable_ids,
            )
        audit_bundle = build_farmed_good_audit_layers(
            overlap_indexes[audit_grid_hash],
            context.locations,
            root=root,
        )
        audits = audit_bundle.table
        audit_hashes = audit_source_hashes(audit_bundle)
        if not validate_only:
            written_audits = write_audit_layers(
                audit_bundle,
                audit_config.output_dir,
            )
            audit_written = (
                written_audits.csv,
                written_audits.parquet,
                written_audits.manifest,
            )
    else:
        audit_hashes = {
            "supplied_audit_rows": stable_hash(
                audits.sort("location_tag", "eu5_good").to_dicts()
            )
        }
    bundle = build_location_exports(
        canonical,
        ownable,
        normalization_anchors=anchors,
        audits=audits,
        modifier_preview=ModifierPreview(preview_minimum, preview_maximum),
        source_hashes={
            "canonical_location_rows": stable_hash(canonical.to_dicts()),
            "normalization_anchor_values": stable_hash(
                {good: anchors[good].to_dict() for good in FARMED_GOODS}
            ),
            **(
                {"normalization_anchors_file": file_sha256(anchor_path)}
                if supplied_anchors is None
                else {}
            ),
            **{
                f"efficiency_manifest:{good}": digest
                for good, digest in manifest_hashes.items()
            },
            **audit_hashes,
        },
        config_hashes={
            config.eu5_good: file_sha256(config.path) for config in configs
        },
    )
    if validate_only:
        return ()
    written = write_location_exports(bundle, pipeline.export_dir)
    return (
        *audit_written,
        written.wide_csv,
        written.wide_parquet,
        written.diagnostics_csv,
        written.diagnostics_parquet,
        written.manifest_json,
    )


def run_goods(
    goods: Iterable[str],
    *,
    root: Path | None = None,
    regimes: Iterable[str] | None = None,
    dry_run: bool = False,
    calibrate_normalizers: bool = False,
    pilot_normalizers: bool = False,
    pilot_providers: Iterable[str] | None = None,
    export: bool = True,
) -> list[Path]:
    root = root or repo_root()
    climate = load_climate(root)
    pipeline = FarmedGoodsPipelineConfig.load(root)
    configs = {config.eu5_good: config for config in load_good_configs(root)}
    selected = list(goods)
    provider_values = tuple(
        str(item).strip().lower() for item in (pilot_providers or ())
    )
    unknown_providers = sorted(set(provider_values) - CANONICAL_PROVIDERS)
    if unknown_providers:
        raise SystemExit(
            "Unknown canonical yield providers: " + ", ".join(unknown_providers)
        )
    if provider_values and calibrate_normalizers:
        raise SystemExit("Provider-filtered pilots cannot calibrate accepted anchors")
    if provider_values and not (dry_run or pilot_normalizers):
        raise SystemExit(
            "A provider-filtered run is an incomplete pilot; combine --provider "
            "with --pilot-normalizers (or use --dry-run)"
        )
    if provider_values:
        selected_providers = set(provider_values)
        filtered: dict[str, FarmedGoodConfig] = {}
        for good, config in configs.items():
            components = []
            for component in config.components:
                selected_component_regimes = tuple(
                    regime
                    for regime in component.regimes
                    if component.provider_for(regime) in selected_providers
                )
                if selected_component_regimes:
                    components.append(
                        replace(component, regimes=selected_component_regimes)
                    )
            component_tuple = tuple(components)
            if good in selected and not component_tuple:
                raise SystemExit(
                    f"{good}: no components use providers "
                    + ", ".join(sorted(selected_providers))
                )
            filtered[good] = replace(
                config, components=component_tuple or config.components
            )
        configs = filtered
    regime_values = tuple(regimes) if regimes is not None else None
    unknown = sorted(set(selected) - set(configs))
    if unknown:
        raise SystemExit(f"Unknown farmed goods: {', '.join(unknown)}")
    selected_regimes = (
        {str(item).strip().upper() for item in regime_values}
        if regime_values is not None
        else None
    )
    if selected_regimes is not None:
        incomplete = []
        for good in selected:
            declared = {
                regime
                for component in configs[good].components
                for regime in component.regimes
            }
            if not declared <= selected_regimes:
                incomplete.append(
                    f"{good} (missing {','.join(sorted(declared - selected_regimes))})"
                )
        if incomplete and not dry_run:
            raise SystemExit(
                "A filtered regime run is diagnostic-only and cannot overwrite "
                "canonical outputs; use --dry-run or include every declared regime: "
                + "; ".join(incomplete)
            )
    if calibrate_normalizers and pilot_normalizers:
        raise SystemExit(
            "Accepted and pilot normalization modes are mutually exclusive"
        )
    if pilot_normalizers and set(selected) == set(FARMED_GOODS):
        raise SystemExit(
            "Pilot normalization is for incomplete subsets; use the complete "
            "25-good --calibrate-normalizers workflow for all goods"
        )
    if calibrate_normalizers:
        if set(selected) != set(FARMED_GOODS) or len(selected) != len(FARMED_GOODS):
            raise SystemExit(
                "Normalizer calibration requires exactly the complete 25-good set"
            )
        if regime_values is not None:
            raise SystemExit(
                "Normalizer calibration requires every declared component/regime; "
                "do not pass --water"
            )
        if dry_run:
            raise SystemExit("Normalizer calibration cannot be a dry run")
        if not export:
            raise SystemExit(
                "Normalizer calibration requires the combined acceptance export"
            )
        missing_by_good: dict[str, list[Path]] = {}
        for good in FARMED_GOODS:
            candidates = plan_good(configs[good], climate, pipeline)
            missing = _required_missing_paths(candidates, pipeline)
            if missing:
                missing_by_good[good] = missing
        if missing_by_good:
            detail = "; ".join(
                f"{good}={len(paths)}" for good, paths in missing_by_good.items()
            )
            raise SystemExit(
                "Calibration preflight found missing physical inputs; no anchors "
                f"were changed ({detail})"
            )
        audit_config = AuditLayerConfig.load(root)
        audit_missing: list[Path] = []
        if (
            audit_config.hyde_missing_policy == "error"
            and not audit_config.hyde_cropland_raster.exists()
        ):
            audit_missing.append(audit_config.hyde_cropland_raster)
        if audit_config.history_missing_policy == "error":
            audit_missing.extend(
                path
                for path in (
                    audit_config.availability_dir / "regions.yaml",
                    audit_config.availability_dir / "crops.yaml",
                    audit_config.availability_dir / "regions.tif",
                )
                if not path.exists()
            )
        if audit_missing:
            raise SystemExit(
                "Calibration preflight found missing audit inputs; no anchors "
                "were changed:\n"
                + "\n".join(f"  {path}" for path in sorted(set(audit_missing)))
            )
    elif not dry_run and not pilot_normalizers:
        for good in selected:
            configured = load_normalization_anchors(
                path=configs[good].anchor_path
            )[good]
            if not configured.calibrated or configured.status != "accepted":
                raise SystemExit(
                    f"{good}: normalization anchors are uncalibrated; run the "
                    "complete 25-good --calibrate-normalizers workflow first"
                )
    context: LocationContext | None = None
    overlap_indexes: dict[str, LocationOverlapIndex] = {}
    written: list[Path] = []
    calibrated: dict[str, NormalizationAnchors] = {}
    for good in selected:
        config = configs[good]
        surfaces = build_good_surfaces(
            config,
            climate,
            pipeline,
            regimes=regime_values,
            dry_run=dry_run,
            pilot_scope=(
                {"providers": sorted(set(provider_values))}
                if provider_values
                else None
            ),
        )
        if dry_run or surfaces is None:
            continue
        if context is None:
            context = build_location_context(root)
        grid_hash = geographic_grid_hash(surfaces.raw_efficiency)
        if grid_hash not in overlap_indexes:
            overlap_indexes[grid_hash] = load_or_build_location_overlap_index(
                context.config.output_dir / "location_overlap" / grid_hash,
                context.config.locations_png,
                context.config.transform,
                surfaces.raw_efficiency,
                context.ownable_ids,
            )
        locations = build_good_locations(
            config,
            surfaces,
            context,
            calibrate_normalizers=(calibrate_normalizers or pilot_normalizers),
            minimum_observed_fraction=pipeline.minimum_observed_fraction,
            overlap_index=overlap_indexes[grid_hash],
        )
        if calibrate_normalizers:
            calibrated[good] = locations.anchors
        written.extend((locations.parquet_path, locations.csv_path, locations.manifest_path))
    if calibrate_normalizers:
        anchor_paths = {config.anchor_path for config in configs.values()}
        if len(anchor_paths) != 1:
            raise ValueError("all farmed goods must share one normalization anchor file")
        # Validate every per-good artifact and the complete combined export
        # against the newly calculated values before publishing any anchor.
        # This prevents an incomplete or stale run from becoming accepted.
        export_all_locations(
            root,
            pipeline=pipeline,
            normalization_anchors=calibrated,
            validate_only=True,
        )
        _write_normalization_anchors_atomic(anchor_paths.pop(), calibrated)
    if export and not dry_run and set(selected) == set(FARMED_GOODS):
        written.extend(export_all_locations(root, pipeline=pipeline))
    return written
