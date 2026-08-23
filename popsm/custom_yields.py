"""Evidence-backed materialization for canonical custom yield rasters.

The canonical farmed-good pipeline may consume custom yields only when their
physical model and provenance are independently verifiable.  This module
materializes three provider families and writes a deterministic ``.tif.json``
sidecar beside every output:

* an EcoCrop trapezoidal environmental response calibrated exclusively from
  explicit low-input trials;
* MOD17 NPP converted to annual merchantable forest increment with explicit
  physical conversion factors; and
* an explicit host-leaf -> cocoon -> raw-silk conversion chain.

Occurrence density, present production, GAEZ YCX/current cropland, HYDE,
historical access, current RGO placement, prices, and native-range masks are
audit data.  They are rejected as model sources here rather than merely being
ignored by convention.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import warnings
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
import yaml


SIDECAR_SCHEMA_VERSION = 1
MODEL_VERSION = "custom-yield-materialization-v1"
OUTPUT_NODATA = -9999.0

ECOCROP_FORMULA = (
    "R=min(trapezoid(T),trapezoid(P),soil_response); "
    "Y=R*quantile(low_input_trial_yield/R_trial,q)"
)
ECOCROP_IRRIGATED_FORMULA = (
    "R=min(trapezoid(T),upper_moisture_limit(P),soil_response); "
    "Y=R*quantile(low_input_irrigated_trial_yield/R_trial,q)"
)
MOD17_FORMULA = (
    "NPPq=quantile(annual_MOD17_NPP,q); "
    "Y=NPPq*input_to_kgC_m2_yr*10000*carbon_to_dry_biomass*"
    "stem_allocation*merchantable_fraction/kg_dry_biomass_per_output_unit"
)
SILK_FORMULA = (
    "Y_raw_silk=Y_host_leaf/leaf_kg_per_cocoon_kg/"
    "cocoon_kg_per_raw_silk_kg*rearing_survival*processing_recovery"
)
IRRIGATION_DEMAND_PROVIDER = "custom_crop_water_balance"
IRRIGATION_DEMAND_MODEL_VERSION = "custom-irrigation-demand-materialization-v1"
IRRIGATION_DEMAND_FORMULA = (
    "WDL_mm_per_growing_period=max("
    "crop_water_requirement_mm_per_growing_period-"
    "effective_precipitation_mm_per_growing_period,0)"
)
IRRIGATION_DEMAND_SEMANTIC = "irrigation_water_delivery_requirement"
IRRIGATION_DEMAND_UNIT = "mm_per_growing_period"

IRRIGATION_SOURCE_CONTRACT = {
    "crop_water_requirement_per_growing_period": "crop_water_requirement",
    "agera5_effective_precipitation_2001_2020_growing_period": (
        "effective_precipitation"
    ),
}

PROVIDER_FORMULAS = {
    "ecocrop": ECOCROP_FORMULA,
    "ecocrop_irrigated": ECOCROP_IRRIGATED_FORMULA,
    "mod17_npp": MOD17_FORMULA,
    "ecocrop_sericulture": SILK_FORMULA,
}

PROVIDER_CALIBRATION_STATUSES = {
    "ecocrop": "calibrated_low_input_trials",
    "ecocrop_irrigated": "calibrated_low_input_trials",
    "mod17_npp": "explicit_physical_conversion",
    "ecocrop_sericulture": "explicit_sericulture_chain",
}

PROVIDER_REQUIRED_ROLE_GROUPS = {
    "ecocrop": (
        frozenset({"agera5_temperature_2001_2020_climatology"}),
        frozenset({"agera5_precipitation_2001_2020_climatology"}),
        frozenset({"hwsd_soil_response", "gaez_soil_response"}),
        frozenset({"fao_ecocrop_parameters"}),
        frozenset({"low_input_trial_yields"}),
    ),
    "ecocrop_irrigated": (
        frozenset({"agera5_temperature_2001_2020_climatology"}),
        frozenset({"agera5_precipitation_2001_2020_climatology"}),
        frozenset({"hwsd_soil_response", "gaez_soil_response"}),
        frozenset({"fao_ecocrop_parameters"}),
        frozenset({"low_input_trial_yields"}),
    ),
    "mod17_npp": (
        frozenset({"mod17_npp"}),
        frozenset({"forest_conversion_parameters"}),
    ),
    "ecocrop_sericulture": (
        frozenset({"host_leaf_yield"}),
        frozenset({"host_leaf_yield_provenance"}),
        frozenset({"sericulture_conversion_parameters"}),
    ),
}

# Normalize role labels before comparing so punctuation/case cannot bypass the
# exclusion (for example ``GAEZ-RES05-YCX`` and ``gaez_res05_ycx``).
FORBIDDEN_SOURCE_ROLE_MARKERS = frozenset(
    {
        "occurrence",
        "occurrencedensity",
        "presenceonly",
        "currentproduction",
        "modernproduction",
        "productiondensity",
        "productionmap",
        "ycx",
        "res05ycx",
        "gaezres05ycx",
        "currentcropland",
        "croplandmask",
        "hyde",
        "historicalavailability",
        "historicalaccess",
        "history",
        "historymask",
        "rgo",
        "currentrgo",
        "price",
        "prices",
        "nativerange",
        "nativerangemask",
        "audit",
        "auditlayer",
    }
)

SAFE_SOIL_ROLES = frozenset({"hwsd_soil_response", "gaez_soil_response"})
VALIDATION_STATUSES = frozenset({"pending", "partial", "validated"})
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class CustomYieldProvenanceError(ValueError):
    """Raised when a custom yield or its provenance cannot be trusted."""


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: float) -> float:
    result = _finite(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _fraction(name: str, value: float) -> float:
    result = _finite(name, value)
    if not 0 < result <= 1:
        raise ValueError(f"{name} must be within (0, 1]")
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def manifest_fingerprint(manifest_without_fingerprint: Mapping[str, Any]) -> str:
    """Hash the semantic sidecar body using canonical JSON."""

    return hashlib.sha256(_canonical_json_bytes(manifest_without_fingerprint)).hexdigest()


def sidecar_path(raster_path: Path) -> Path:
    return raster_path.with_suffix(raster_path.suffix + ".json")


def _normalize_role(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", role.casefold())


def validate_source_role(role: str) -> str:
    role = str(role).strip().lower()
    if not role:
        raise CustomYieldProvenanceError("source role must not be empty")
    normalized = _normalize_role(role)
    if any(marker in normalized for marker in FORBIDDEN_SOURCE_ROLE_MARKERS):
        raise CustomYieldProvenanceError(
            f"forbidden canonical custom-yield source role: {role!r}"
        )
    return role


@dataclass(frozen=True)
class TrapezoidEnvelope:
    """Minimum, optimum plateau, and maximum physiological bounds."""

    minimum: float
    lower_optimum: float
    upper_optimum: float
    maximum: float

    def __post_init__(self) -> None:
        values = tuple(
            _finite(name, getattr(self, name))
            for name in ("minimum", "lower_optimum", "upper_optimum", "maximum")
        )
        if not values[0] < values[1] <= values[2] < values[3]:
            raise ValueError(
                "trapezoid bounds must satisfy minimum < lower_optimum "
                "<= upper_optimum < maximum"
            )

    def response(self, values: Any) -> np.ndarray:
        data = np.asarray(values, dtype=np.float64)
        result = np.zeros(data.shape, dtype=np.float64)
        valid = np.isfinite(data)
        rising = valid & (data > self.minimum) & (data < self.lower_optimum)
        optimum = (
            valid
            & (data >= self.lower_optimum)
            & (data <= self.upper_optimum)
        )
        falling = valid & (data > self.upper_optimum) & (data < self.maximum)
        result[rising] = (
            (data[rising] - self.minimum) / (self.lower_optimum - self.minimum)
        )
        result[optimum] = 1.0
        result[falling] = (
            (self.maximum - data[falling]) / (self.maximum - self.upper_optimum)
        )
        result[~valid] = np.nan
        return result


@dataclass(frozen=True)
class EcoCropParameters:
    temperature_c: TrapezoidEnvelope
    annual_precipitation_mm: TrapezoidEnvelope
    calibration_quantile: float
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        quantile = _finite("calibration_quantile", self.calibration_quantile)
        if not 0 <= quantile <= 1:
            raise ValueError("calibration_quantile must be within [0, 1]")
        if not self.evidence_ids or any(not str(item).strip() for item in self.evidence_ids):
            raise ValueError("EcoCrop parameters require evidence_ids")


@dataclass(frozen=True)
class LowInputTrial:
    trial_id: str
    yield_per_ha: float
    mean_temperature_c: float
    annual_precipitation_mm: float
    soil_response: float
    evidence_id: str
    validation_region: str

    def __post_init__(self) -> None:
        if not self.trial_id.strip():
            raise ValueError("trial_id must not be empty")
        _positive("yield_per_ha", self.yield_per_ha)
        _finite("mean_temperature_c", self.mean_temperature_c)
        _finite("annual_precipitation_mm", self.annual_precipitation_mm)
        _fraction("soil_response", self.soil_response)
        if not self.evidence_id.strip():
            raise ValueError("low-input trial requires an evidence_id")
        if not self.validation_region.strip():
            raise ValueError("low-input trial requires a validation_region")


@dataclass(frozen=True)
class TrialCalibration:
    maximum_yield_per_ha: float
    quantile: float
    trial_count: int
    trial_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    validation_regions: tuple[str, ...]


@dataclass(frozen=True)
class ValidationRecord:
    status: str
    regions: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    notes: str = ""

    def __post_init__(self) -> None:
        status = self.status.strip().lower()
        object.__setattr__(self, "status", status)
        if status not in VALIDATION_STATUSES:
            raise ValueError(
                f"validation status must be one of {sorted(VALIDATION_STATUSES)}"
            )
        if status == "validated" and (not self.regions or not self.evidence_ids):
            raise ValueError("validated models require regions and evidence_ids")


@dataclass(frozen=True)
class ForestIncrementParameters:
    input_unit: str
    output_unit: str
    climatology_quantile: float
    minimum_years: int
    input_to_kg_carbon_per_m2_year: float
    carbon_to_dry_biomass_ratio: float
    stem_allocation_fraction: float
    merchantable_fraction: float
    kg_dry_biomass_per_output_unit: float
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.input_unit.strip() or not self.output_unit.strip():
            raise ValueError("forest conversion input/output units must not be empty")
        quantile = _finite("climatology_quantile", self.climatology_quantile)
        if not 0.5 <= quantile <= 1:
            raise ValueError("upper climatology quantile must be within [0.5, 1]")
        if int(self.minimum_years) < 1:
            raise ValueError("minimum_years must be at least 1")
        _positive(
            "input_to_kg_carbon_per_m2_year",
            self.input_to_kg_carbon_per_m2_year,
        )
        _positive("carbon_to_dry_biomass_ratio", self.carbon_to_dry_biomass_ratio)
        _fraction("stem_allocation_fraction", self.stem_allocation_fraction)
        _fraction("merchantable_fraction", self.merchantable_fraction)
        _positive(
            "kg_dry_biomass_per_output_unit",
            self.kg_dry_biomass_per_output_unit,
        )
        if not self.evidence_ids:
            raise ValueError("forest conversion requires evidence_ids")


@dataclass(frozen=True)
class SilkChainParameters:
    input_unit: str
    output_unit: str
    leaf_kg_per_cocoon_kg: float
    cocoon_kg_per_raw_silk_kg: float
    rearing_survival_fraction: float
    processing_recovery_fraction: float
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.input_unit.strip() or not self.output_unit.strip():
            raise ValueError("silk conversion input/output units must not be empty")
        _positive("leaf_kg_per_cocoon_kg", self.leaf_kg_per_cocoon_kg)
        _positive("cocoon_kg_per_raw_silk_kg", self.cocoon_kg_per_raw_silk_kg)
        _fraction("rearing_survival_fraction", self.rearing_survival_fraction)
        _fraction("processing_recovery_fraction", self.processing_recovery_fraction)
        if not self.evidence_ids:
            raise ValueError("sericulture conversion requires evidence_ids")


@dataclass(frozen=True)
class MaterializedYield:
    raster_path: Path
    sidecar_path: Path
    provider: str
    output_unit: str
    output_sha256: str


@dataclass(frozen=True)
class MaterializedIrrigationDemand:
    """A validated custom-provider irrigation demand raster and its sidecar."""

    raster_path: Path
    sidecar_path: Path
    provider: str
    output_unit: str
    output_semantic: str
    output_sha256: str


@dataclass(frozen=True)
class _Raster:
    values: np.ndarray
    valid: np.ndarray
    profile: dict[str, Any]
    crs: Any
    transform: Any
    width: int
    height: int


def environmental_response(
    temperature_c: Any,
    annual_precipitation_mm: Any,
    soil_response: Any,
    parameters: EcoCropParameters,
    *,
    precipitation_limited: bool = True,
) -> np.ndarray:
    """Apply a transparent Liebig-minimum EcoCrop response."""

    temperature, precipitation, soil = np.broadcast_arrays(
        np.asarray(temperature_c, dtype=np.float64),
        np.asarray(annual_precipitation_mm, dtype=np.float64),
        np.asarray(soil_response, dtype=np.float64),
    )
    finite_soil = np.isfinite(soil)
    if np.any(finite_soil & ((soil < 0) | (soil > 1))):
        raise ValueError("soil response must be within [0, 1] where finite")
    responses = [parameters.temperature_c.response(temperature), soil]
    if precipitation_limited:
        responses.append(parameters.annual_precipitation_mm.response(precipitation))
    else:
        # Irrigation removes the dry-end rainfall limit, but cannot make a
        # rain-sensitive crop tolerate excess precipitation and humidity.
        upper = parameters.annual_precipitation_mm
        moisture = np.ones(precipitation.shape, dtype=np.float64)
        falling = (precipitation > upper.upper_optimum) & (
            precipitation < upper.maximum
        )
        moisture[falling] = (upper.maximum - precipitation[falling]) / (
            upper.maximum - upper.upper_optimum
        )
        moisture[precipitation >= upper.maximum] = 0.0
        moisture[~np.isfinite(precipitation)] = np.nan
        responses.append(moisture)
    result = np.minimum.reduce(responses)
    structural_zero = finite_soil & (soil == 0.0)
    independently_known_zero = np.zeros(result.shape, dtype=bool)
    for response in responses:
        independently_known_zero |= np.isfinite(response) & (response == 0.0)
    climate_and_soil_known = (
        np.isfinite(temperature) & np.isfinite(precipitation) & finite_soil
    )
    result[
        ~climate_and_soil_known
        & ~structural_zero
        & ~independently_known_zero
    ] = np.nan
    # Explicit permafrost/water soil classes are known non-growing support.
    # They may therefore close ocean/coastal climate gaps without turning a
    # genuinely unknown land cell into a false zero.
    result[structural_zero | independently_known_zero] = 0.0
    return result


def calibrate_low_input_trials(
    trials: Sequence[LowInputTrial],
    parameters: EcoCropParameters,
    *,
    precipitation_limited: bool = True,
) -> TrialCalibration:
    """Estimate the attainable ceiling solely from explicit low-input trials.

    Each trial yield is divided by its physiological response and the declared
    quantile of those response-adjusted yields is used as the scale.  Trials
    outside the physiological envelope are rejected because they cannot
    identify this model's yield ceiling.
    """

    if not trials:
        raise ValueError("at least one explicit low-input trial is required")
    responses = environmental_response(
        np.asarray([item.mean_temperature_c for item in trials]),
        np.asarray([item.annual_precipitation_mm for item in trials]),
        np.asarray([item.soil_response for item in trials]),
        parameters,
        precipitation_limited=precipitation_limited,
    )
    if np.any(~np.isfinite(responses)) or np.any(responses <= 0):
        bad = [
            trials[index].trial_id
            for index in np.flatnonzero(~np.isfinite(responses) | (responses <= 0))
        ]
        raise ValueError(
            "low-input trial lies outside the declared physiological model: "
            + ", ".join(bad)
        )
    scaled = np.asarray([item.yield_per_ha for item in trials]) / responses
    ceiling = float(np.quantile(scaled, parameters.calibration_quantile))
    return TrialCalibration(
        maximum_yield_per_ha=_positive("calibrated maximum yield", ceiling),
        quantile=float(parameters.calibration_quantile),
        trial_count=len(trials),
        trial_ids=tuple(sorted(item.trial_id for item in trials)),
        evidence_ids=tuple(sorted({item.evidence_id for item in trials})),
        validation_regions=tuple(sorted({item.validation_region for item in trials})),
    )


def upper_quantile_climatology(
    annual_values: Any,
    *,
    quantile: float,
    minimum_observations: int,
) -> np.ndarray:
    """Return an upper-quantile climatology, preserving insufficient coverage."""

    values = np.asarray(annual_values, dtype=np.float64)
    if values.ndim < 1:
        raise ValueError("annual_values must have a leading year dimension")
    quantile = _finite("quantile", quantile)
    if not 0.5 <= quantile <= 1:
        raise ValueError("upper climatology quantile must be within [0.5, 1]")
    if minimum_observations < 1 or minimum_observations > values.shape[0]:
        raise ValueError("minimum_observations must fit the year dimension")
    if np.any(np.isfinite(values) & (values < 0)):
        raise ValueError("MOD17 NPP must be nonnegative where finite")
    count = np.sum(np.isfinite(values), axis=0)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        result = np.nanquantile(values, quantile, axis=0)
    result = np.asarray(result, dtype=np.float64)
    result[count < minimum_observations] = np.nan
    return result


def mod17_to_merchantable_increment(
    npp_climatology: Any,
    parameters: ForestIncrementParameters,
) -> np.ndarray:
    """Convert MOD17 NPP to annual merchantable output units per hectare."""

    npp = np.asarray(npp_climatology, dtype=np.float64)
    if np.any(np.isfinite(npp) & (npp < 0)):
        raise ValueError("MOD17 NPP must be nonnegative where finite")
    factor = (
        parameters.input_to_kg_carbon_per_m2_year
        * 10_000.0
        * parameters.carbon_to_dry_biomass_ratio
        * parameters.stem_allocation_fraction
        * parameters.merchantable_fraction
        / parameters.kg_dry_biomass_per_output_unit
    )
    return npp * factor


def convert_host_leaf_to_raw_silk(
    host_leaf_yield: Any,
    parameters: SilkChainParameters,
) -> np.ndarray:
    """Apply the explicit host-leaf -> cocoon -> raw-silk chain."""

    leaf = np.asarray(host_leaf_yield, dtype=np.float64)
    if np.any(np.isfinite(leaf) & (leaf < 0)):
        raise ValueError("host leaf yield must be nonnegative where finite")
    return (
        leaf
        / parameters.leaf_kg_per_cocoon_kg
        / parameters.cocoon_kg_per_raw_silk_kg
        * parameters.rearing_survival_fraction
        * parameters.processing_recovery_fraction
    )


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON number {token}")
            ),
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid JSON input {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CustomYieldProvenanceError(f"{path}: expected a JSON object")
    return value


def _require_schema(raw: Mapping[str, Any], path: Path) -> None:
    if raw.get("schema_version") != 1:
        raise CustomYieldProvenanceError(f"{path}: schema_version must be 1")


def _envelope(raw: Mapping[str, Any], name: str) -> TrapezoidEnvelope:
    try:
        return TrapezoidEnvelope(
            minimum=float(raw["minimum"]),
            lower_optimum=float(raw["lower_optimum"]),
            upper_optimum=float(raw["upper_optimum"]),
            maximum=float(raw["maximum"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid {name} trapezoid: {exc}") from exc


def load_ecocrop_parameters(path: Path) -> EcoCropParameters:
    raw = _json_object(path)
    _require_schema(raw, path)
    try:
        return EcoCropParameters(
            temperature_c=_envelope(raw["temperature_c"], "temperature_c"),
            annual_precipitation_mm=_envelope(
                raw["annual_precipitation_mm"], "annual_precipitation_mm"
            ),
            calibration_quantile=float(raw["calibration_quantile"]),
            evidence_ids=tuple(str(item) for item in raw["evidence_ids"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid EcoCrop parameters {path}: {exc}") from exc


def load_low_input_trials(
    path: Path,
    *,
    expected_output_unit: str,
) -> tuple[LowInputTrial, ...]:
    raw = _json_object(path)
    _require_schema(raw, path)
    if str(raw.get("management") or "").strip().lower() != "low_input":
        raise CustomYieldProvenanceError(
            f"{path}: trial management must be exactly 'low_input'"
        )
    if str(raw.get("output_unit") or "") != expected_output_unit:
        raise CustomYieldProvenanceError(
            f"{path}: trial output_unit does not match {expected_output_unit!r}"
        )
    try:
        trials = tuple(
            LowInputTrial(
                trial_id=str(item["trial_id"]),
                yield_per_ha=float(item["yield_per_ha"]),
                mean_temperature_c=float(item["mean_temperature_c"]),
                annual_precipitation_mm=float(item["annual_precipitation_mm"]),
                soil_response=float(item["soil_response"]),
                evidence_id=str(item["evidence_id"]),
                validation_region=str(item["validation_region"]),
            )
            for item in raw["trials"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid low-input trials {path}: {exc}") from exc
    if not trials:
        raise CustomYieldProvenanceError(f"{path}: no low-input trials")
    ids = [item.trial_id for item in trials]
    if len(ids) != len(set(ids)):
        raise CustomYieldProvenanceError(f"{path}: duplicate trial_id")
    return trials


def load_forest_parameters(path: Path) -> ForestIncrementParameters:
    raw = _json_object(path)
    _require_schema(raw, path)
    try:
        return ForestIncrementParameters(
            input_unit=str(raw["input_unit"]),
            output_unit=str(raw["output_unit"]),
            climatology_quantile=float(raw["climatology_quantile"]),
            minimum_years=int(raw["minimum_years"]),
            input_to_kg_carbon_per_m2_year=float(
                raw["input_to_kg_carbon_per_m2_year"]
            ),
            carbon_to_dry_biomass_ratio=float(raw["carbon_to_dry_biomass_ratio"]),
            stem_allocation_fraction=float(raw["stem_allocation_fraction"]),
            merchantable_fraction=float(raw["merchantable_fraction"]),
            kg_dry_biomass_per_output_unit=float(
                raw["kg_dry_biomass_per_output_unit"]
            ),
            evidence_ids=tuple(str(item) for item in raw["evidence_ids"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid forest parameters {path}: {exc}") from exc


def load_silk_parameters(path: Path) -> SilkChainParameters:
    raw = _json_object(path)
    _require_schema(raw, path)
    try:
        return SilkChainParameters(
            input_unit=str(raw["input_unit"]),
            output_unit=str(raw["output_unit"]),
            leaf_kg_per_cocoon_kg=float(raw["leaf_kg_per_cocoon_kg"]),
            cocoon_kg_per_raw_silk_kg=float(raw["cocoon_kg_per_raw_silk_kg"]),
            rearing_survival_fraction=float(raw["rearing_survival_fraction"]),
            processing_recovery_fraction=float(raw["processing_recovery_fraction"]),
            evidence_ids=tuple(str(item) for item in raw["evidence_ids"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(f"invalid silk parameters {path}: {exc}") from exc


def _read_raster(path: Path) -> _Raster:
    if not path.exists():
        raise FileNotFoundError(path)
    with rasterio.open(path) as source:
        if source.count != 1:
            raise ValueError(f"{path}: expected exactly one raster band")
        if source.crs is None:
            raise ValueError(f"{path}: a CRS is required")
        masked = source.read(1, masked=True).astype(np.float64)
        values = np.asarray(masked.filled(np.nan), dtype=np.float64)
        valid = ~np.ma.getmaskarray(masked) & np.isfinite(values)
        values[~valid] = np.nan
        return _Raster(
            values=values,
            valid=valid,
            profile=source.profile.copy(),
            crs=source.crs,
            transform=source.transform,
            width=source.width,
            height=source.height,
        )


def _assert_aligned(reference: _Raster, candidate: _Raster, path: Path) -> None:
    if (
        candidate.width != reference.width
        or candidate.height != reference.height
        or candidate.crs != reference.crs
        or candidate.transform != reference.transform
    ):
        raise ValueError(f"{path}: raster grid is not exactly aligned")


def _write_raster(path: Path, values: np.ndarray, reference: _Raster) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = reference.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        compress="deflate",
    )
    output = np.where(np.isfinite(values), values, OUTPUT_NODATA).astype(np.float32)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with rasterio.open(temporary, "w", **profile) as destination:
            destination.write(output, 1)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _source(path: Path, role: str, evidence_ids: Iterable[str] = ()) -> dict[str, Any]:
    role = validate_source_role(role)
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return {
        "role": role,
        "path": resolved.as_posix(),
        "sha256": file_sha256(resolved),
        "evidence_ids": sorted({str(item) for item in evidence_ids if str(item)}),
    }


def _raster_description(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as source:
        transform = tuple(float(item) for item in source.transform)[:6]
        return {
            "filename": path.name,
            "sha256": file_sha256(path),
            "dtype": source.dtypes[0],
            "nodata": source.nodata,
            "width": source.width,
            "height": source.height,
            "crs": source.crs.to_string() if source.crs else None,
            "transform": list(transform),
        }


def _write_sidecar(
    raster_path: Path,
    *,
    provider: str,
    output_unit: str,
    sources: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    evidence_ids: Iterable[str],
    calibration: Mapping[str, Any],
    validation: ValidationRecord,
) -> MaterializedYield:
    if provider not in PROVIDER_FORMULAS:
        raise ValueError(f"unknown custom-yield provider {provider!r}")
    if not output_unit.strip():
        raise ValueError("output_unit must not be empty")
    evidence = sorted({str(item) for item in evidence_ids if str(item)})
    if not evidence:
        raise ValueError("materialized custom yield requires evidence_ids")
    output = _raster_description(raster_path)
    output.update(
        unit=output_unit,
        semantic="merchantable_output_per_hectare_per_year",
    )
    body: dict[str, Any] = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "provider": provider,
        "model_formula": PROVIDER_FORMULAS[provider],
        "output": output,
        "sources": sorted(
            (dict(item) for item in sources),
            key=lambda item: (str(item.get("role")), str(item.get("path"))),
        ),
        "parameters": dict(parameters),
        "evidence_ids": evidence,
        "calibration": dict(calibration),
        "validation": asdict(validation),
    }
    body["manifest_fingerprint"] = manifest_fingerprint(body)
    destination = sidecar_path(raster_path)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(_canonical_json_bytes(body))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    validate_materialized_custom_yield(
        raster_path,
        expected_provider=provider,
        expected_output_unit=output_unit,
        verify_sources=True,
    )
    return MaterializedYield(
        raster_path=raster_path,
        sidecar_path=destination,
        provider=provider,
        output_unit=output_unit,
        output_sha256=str(output["sha256"]),
    )


def _required_evidence_ids(name: str, values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise CustomYieldProvenanceError(f"{name} evidence_ids must be a sequence")
    evidence = tuple(str(item).strip() for item in values)
    if not evidence or any(not item for item in evidence):
        raise CustomYieldProvenanceError(f"{name} requires nonempty evidence_ids")
    return tuple(sorted(set(evidence)))


def _irrigation_source(
    path: Path,
    role: str,
    evidence_ids: Iterable[str],
) -> dict[str, Any]:
    role = validate_source_role(role)
    if role not in IRRIGATION_SOURCE_CONTRACT:
        raise CustomYieldProvenanceError(
            f"unsupported irrigation-demand source role: {role!r}"
        )
    evidence = _required_evidence_ids(f"irrigation source {role!r}", evidence_ids)
    result = _source(path, role, evidence)
    result.update(
        semantic=IRRIGATION_SOURCE_CONTRACT[role],
        unit=IRRIGATION_DEMAND_UNIT,
    )
    return result


def _write_irrigation_sidecar(
    raster_path: Path,
    *,
    sources: Sequence[Mapping[str, Any]],
    evidence_ids: Iterable[str],
    validation: ValidationRecord,
) -> MaterializedIrrigationDemand:
    evidence = _required_evidence_ids("materialized irrigation demand", evidence_ids)
    output = _raster_description(raster_path)
    output.update(
        unit=IRRIGATION_DEMAND_UNIT,
        semantic=IRRIGATION_DEMAND_SEMANTIC,
    )
    validation_regions = sorted({str(item).strip() for item in validation.regions})
    validation_evidence = sorted(
        {str(item).strip() for item in validation.evidence_ids}
    )
    if "" in validation_regions or "" in validation_evidence:
        raise CustomYieldProvenanceError(
            "irrigation-demand validation regions/evidence_ids must not be blank"
        )
    body: dict[str, Any] = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "model_version": IRRIGATION_DEMAND_MODEL_VERSION,
        "provider": IRRIGATION_DEMAND_PROVIDER,
        "model_formula": IRRIGATION_DEMAND_FORMULA,
        "output": output,
        "sources": sorted(
            (dict(item) for item in sources),
            key=lambda item: (str(item.get("role")), str(item.get("path"))),
        ),
        "parameters": {
            "input_unit": IRRIGATION_DEMAND_UNIT,
            "output_unit": IRRIGATION_DEMAND_UNIT,
            "minimum_delivery_requirement_mm": 0.0,
        },
        "evidence_ids": list(evidence),
        "validation": {
            "status": validation.status,
            "regions": validation_regions,
            "evidence_ids": validation_evidence,
            "notes": validation.notes,
        },
    }
    body["manifest_fingerprint"] = manifest_fingerprint(body)
    destination = sidecar_path(raster_path)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(_canonical_json_bytes(body))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    validate_materialized_irrigation_demand(
        raster_path,
        required_evidence_ids=evidence,
        verify_sources=True,
    )
    return MaterializedIrrigationDemand(
        raster_path=raster_path,
        sidecar_path=destination,
        provider=IRRIGATION_DEMAND_PROVIDER,
        output_unit=IRRIGATION_DEMAND_UNIT,
        output_semantic=IRRIGATION_DEMAND_SEMANTIC,
        output_sha256=str(output["sha256"]),
    )


def materialize_irrigation_demand(
    *,
    crop_water_requirement_path: Path,
    effective_precipitation_path: Path,
    output_path: Path,
    crop_water_requirement_evidence_ids: Iterable[str],
    effective_precipitation_evidence_ids: Iterable[str],
    validation: ValidationRecord,
) -> MaterializedIrrigationDemand:
    """Materialize a deterministic custom crop-water delivery requirement.

    Both inputs must represent the same growing period in millimetres on an
    exactly aligned grid.  Missingness is conserved: a cell is written only
    where both physical inputs are observed.
    """

    output_path = Path(output_path)
    if not output_path.name.endswith(".wdl_mm.tif"):
        raise CustomYieldProvenanceError(
            "custom irrigation-demand output must end with '.wdl_mm.tif'"
        )
    requirement_evidence = _required_evidence_ids(
        "crop water requirement source",
        crop_water_requirement_evidence_ids,
    )
    precipitation_evidence = _required_evidence_ids(
        "effective precipitation source",
        effective_precipitation_evidence_ids,
    )
    requirement = _read_raster(Path(crop_water_requirement_path))
    precipitation = _read_raster(Path(effective_precipitation_path))
    _assert_aligned(requirement, precipitation, Path(effective_precipitation_path))
    for name, raster in (
        ("crop water requirement", requirement),
        ("effective precipitation", precipitation),
    ):
        if np.any(raster.valid & (raster.values < 0)):
            raise CustomYieldProvenanceError(
                f"{name} must be nonnegative where observed"
            )
    valid = requirement.valid & precipitation.valid
    if not np.any(valid):
        raise CustomYieldProvenanceError(
            "custom irrigation-demand sources have no jointly observed cells"
        )
    values = np.full(requirement.values.shape, np.nan, dtype=np.float64)
    values[valid] = np.maximum(
        requirement.values[valid] - precipitation.values[valid],
        0.0,
    )
    _write_raster(output_path, values, requirement)
    sources = (
        _irrigation_source(
            Path(crop_water_requirement_path),
            "crop_water_requirement_per_growing_period",
            requirement_evidence,
        ),
        _irrigation_source(
            Path(effective_precipitation_path),
            "agera5_effective_precipitation_2001_2020_growing_period",
            precipitation_evidence,
        ),
    )
    evidence = sorted(
        set(requirement_evidence)
        | set(precipitation_evidence)
        | set(validation.evidence_ids)
    )
    return _write_irrigation_sidecar(
        output_path,
        sources=sources,
        evidence_ids=evidence,
        validation=validation,
    )


def materialize_ecocrop_yield(
    *,
    temperature_path: Path,
    precipitation_path: Path,
    soil_response_path: Path,
    soil_role: str,
    ecocrop_parameters_path: Path,
    low_input_trials_path: Path,
    output_path: Path,
    output_unit: str,
    validation: ValidationRecord,
    provider: str = "ecocrop",
) -> MaterializedYield:
    """Materialize a calibrated EcoCrop response yield GeoTIFF and sidecar."""

    soil_role = validate_source_role(soil_role)
    if soil_role not in SAFE_SOIL_ROLES:
        raise CustomYieldProvenanceError(
            f"soil role must be one of {sorted(SAFE_SOIL_ROLES)}"
        )
    parameters = load_ecocrop_parameters(ecocrop_parameters_path)
    trials = load_low_input_trials(
        low_input_trials_path,
        expected_output_unit=output_unit,
    )
    if provider not in {"ecocrop", "ecocrop_irrigated"}:
        raise ValueError(f"unsupported EcoCrop provider {provider!r}")
    precipitation_limited = provider == "ecocrop"
    calibration = calibrate_low_input_trials(
        trials,
        parameters,
        precipitation_limited=precipitation_limited,
    )
    temperature = _read_raster(temperature_path)
    precipitation = _read_raster(precipitation_path)
    soil = _read_raster(soil_response_path)
    _assert_aligned(temperature, precipitation, precipitation_path)
    _assert_aligned(temperature, soil, soil_response_path)
    response = environmental_response(
        temperature.values,
        precipitation.values,
        soil.values,
        parameters,
        precipitation_limited=precipitation_limited,
    )
    values = response * calibration.maximum_yield_per_ha
    _write_raster(output_path, values, temperature)
    evidence_ids = sorted(
        set(parameters.evidence_ids)
        | set(calibration.evidence_ids)
        | set(validation.evidence_ids)
    )
    sources = (
        _source(temperature_path, "agera5_temperature_2001_2020_climatology"),
        _source(
            precipitation_path,
            "agera5_precipitation_2001_2020_climatology",
        ),
        _source(soil_response_path, soil_role),
        _source(
            ecocrop_parameters_path,
            "fao_ecocrop_parameters",
            parameters.evidence_ids,
        ),
        _source(
            low_input_trials_path,
            "low_input_trial_yields",
            calibration.evidence_ids,
        ),
    )
    return _write_sidecar(
        output_path,
        provider=provider,
        output_unit=output_unit,
        sources=sources,
        parameters={
            "temperature_c": asdict(parameters.temperature_c),
            "annual_precipitation_mm": asdict(
                parameters.annual_precipitation_mm
            ),
            "soil_combination": "minimum_limiting_factor",
            "precipitation_response": (
                "limiting_factor"
                if precipitation_limited
                else "drought_supplied_by_irrigation_with_upper_moisture_limit"
            ),
            "calibration_quantile": parameters.calibration_quantile,
            "calibrated_maximum_yield_per_ha": calibration.maximum_yield_per_ha,
        },
        evidence_ids=evidence_ids,
        calibration={
            "status": PROVIDER_CALIBRATION_STATUSES[provider],
            "method": "quantile_of_trial_yield_divided_by_trial_response",
            "trial_count": calibration.trial_count,
            "trial_ids": list(calibration.trial_ids),
            "evidence_ids": list(calibration.evidence_ids),
            "validation_regions": list(calibration.validation_regions),
        },
        validation=validation,
    )


def materialize_mod17_forest_increment(
    *,
    annual_npp_paths: Sequence[Path],
    conversion_parameters_path: Path,
    output_path: Path,
    validation: ValidationRecord,
    forest_zone_response_path: Path | None = None,
) -> MaterializedYield:
    """Materialize upper-quantile MOD17 merchantable annual increment."""

    if not annual_npp_paths:
        raise ValueError("at least one annual MOD17 NPP raster is required")
    parameters = load_forest_parameters(conversion_parameters_path)
    annual = [_read_raster(path) for path in annual_npp_paths]
    reference = annual[0]
    for path, raster in zip(annual_npp_paths[1:], annual[1:], strict=True):
        _assert_aligned(reference, raster, path)
    if parameters.minimum_years > len(annual):
        raise ValueError("forest minimum_years exceeds supplied MOD17 rasters")
    stack = np.stack([item.values for item in annual], axis=0)
    climatology = upper_quantile_climatology(
        stack,
        quantile=parameters.climatology_quantile,
        minimum_observations=parameters.minimum_years,
    )
    values = mod17_to_merchantable_increment(climatology, parameters)
    sources: list[Mapping[str, Any]] = [
        _source(path, "mod17_npp") for path in annual_npp_paths
    ]
    if forest_zone_response_path is not None:
        zones = _read_raster(forest_zone_response_path)
        _assert_aligned(reference, zones, forest_zone_response_path)
        if np.any(
            np.isfinite(zones.values)
            & ((zones.values < 0) | (zones.values > 1))
        ):
            raise ValueError("FAO forest-zone response must be within [0, 1]")
        # A reviewed structural-zero forest zone (water, polar, or desert for
        # the component) is definitive even where MOD17 has no observed NPP.
        # Positive-response zones retain genuine MOD17 missingness and fail
        # closed downstream.
        values = np.where(zones.values == 0.0, 0.0, values * zones.values)
        sources.append(_source(forest_zone_response_path, "fao_forest_zone_response"))
    sources.append(
        _source(
            conversion_parameters_path,
            "forest_conversion_parameters",
            parameters.evidence_ids,
        )
    )
    _write_raster(output_path, values, reference)
    evidence_ids = sorted(set(parameters.evidence_ids) | set(validation.evidence_ids))
    return _write_sidecar(
        output_path,
        provider="mod17_npp",
        output_unit=parameters.output_unit,
        sources=sources,
        parameters={
            **asdict(parameters),
            "area_square_metres_per_hectare": 10_000.0,
            "forest_zone_response_applied": forest_zone_response_path is not None,
        },
        evidence_ids=evidence_ids,
        calibration={
            "status": PROVIDER_CALIBRATION_STATUSES["mod17_npp"],
            "method": "upper_quantile_npp_and_explicit_physical_conversion",
            "annual_raster_count": len(annual),
            "minimum_years": parameters.minimum_years,
            "evidence_ids": list(parameters.evidence_ids),
        },
        validation=validation,
    )


def materialize_silk_yield(
    *,
    host_leaf_yield_path: Path,
    chain_parameters_path: Path,
    output_path: Path,
    validation: ValidationRecord,
) -> MaterializedYield:
    """Convert a validated EcoCrop host-leaf raster into raw-silk yield."""

    host_manifest = validate_materialized_custom_yield(
        host_leaf_yield_path,
        verify_sources=True,
    )
    if host_manifest["provider"] not in {"ecocrop", "ecocrop_irrigated"}:
        raise CustomYieldProvenanceError(
            "sericulture host provider must be ecocrop or ecocrop_irrigated"
        )
    parameters = load_silk_parameters(chain_parameters_path)
    if host_manifest["output"]["unit"] != parameters.input_unit:
        raise CustomYieldProvenanceError(
            "host leaf output unit does not match sericulture input_unit"
        )
    host = _read_raster(host_leaf_yield_path)
    values = convert_host_leaf_to_raw_silk(host.values, parameters)
    _write_raster(output_path, values, host)
    host_sidecar = sidecar_path(host_leaf_yield_path)
    sources = (
        _source(host_leaf_yield_path, "host_leaf_yield"),
        _source(host_sidecar, "host_leaf_yield_provenance"),
        _source(
            chain_parameters_path,
            "sericulture_conversion_parameters",
            parameters.evidence_ids,
        ),
    )
    inherited_evidence = set(str(item) for item in host_manifest["evidence_ids"])
    evidence_ids = sorted(
        inherited_evidence
        | set(parameters.evidence_ids)
        | set(validation.evidence_ids)
    )
    return _write_sidecar(
        output_path,
        provider="ecocrop_sericulture",
        output_unit=parameters.output_unit,
        sources=sources,
        parameters={
            key: value
            for key, value in asdict(parameters).items()
            if key != "evidence_ids"
        },
        evidence_ids=evidence_ids,
        calibration={
            "status": PROVIDER_CALIBRATION_STATUSES["ecocrop_sericulture"],
            "method": "validated_host_leaf_yield_and_explicit_chain_conversion",
            "host_provider": host_manifest["provider"],
            "host_output_sha256": host_manifest["output"]["sha256"],
            "evidence_ids": list(parameters.evidence_ids),
        },
        validation=validation,
    )


def _validate_output_raster(path: Path, output: Mapping[str, Any]) -> None:
    if output.get("filename") != path.name:
        raise CustomYieldProvenanceError("sidecar output filename does not match raster")
    expected_hash = str(output.get("sha256") or "")
    if not HEX_SHA256.fullmatch(expected_hash):
        raise CustomYieldProvenanceError("sidecar output sha256 is invalid")
    if file_sha256(path) != expected_hash:
        raise CustomYieldProvenanceError("custom yield raster hash does not match sidecar")
    if not str(output.get("unit") or "").strip():
        raise CustomYieldProvenanceError("custom yield output unit is missing")
    if output.get("semantic") != "merchantable_output_per_hectare_per_year":
        raise CustomYieldProvenanceError("custom yield output semantic is invalid")
    try:
        with rasterio.open(path) as source:
            if source.count != 1 or source.crs is None:
                raise CustomYieldProvenanceError(
                    "custom yield must be a georeferenced single-band raster"
                )
            if source.dtypes[0] not in {"float32", "float64"}:
                raise CustomYieldProvenanceError("custom yield raster must be floating point")
            values = source.read(1, masked=True)
            if np.any(np.asarray(values.compressed()) < 0):
                raise CustomYieldProvenanceError(
                    "custom yield contains negative observed values"
                )
    except rasterio.errors.RasterioError as exc:
        raise CustomYieldProvenanceError(f"invalid custom yield raster: {exc}") from exc


def validate_materialized_custom_yield(
    raster_path: Path,
    *,
    expected_provider: str | None = None,
    expected_output_unit: str | None = None,
    required_evidence_ids: Iterable[str] = (),
    verify_sources: bool = True,
) -> dict[str, Any]:
    """Load and fail-closed validate a materialized custom yield sidecar.

    This is the intended farmed-goods ingestion boundary.  Callers should use
    the returned manifest only after this function succeeds.
    """

    raster_path = Path(raster_path)
    if not raster_path.exists():
        raise CustomYieldProvenanceError(f"custom yield raster does not exist: {raster_path}")
    provenance_path = sidecar_path(raster_path)
    if not provenance_path.exists():
        raise CustomYieldProvenanceError(
            f"custom yield provenance sidecar does not exist: {provenance_path}"
        )
    manifest = _json_object(provenance_path)
    if manifest.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise CustomYieldProvenanceError("unsupported custom yield sidecar schema")
    if manifest.get("model_version") != MODEL_VERSION:
        raise CustomYieldProvenanceError("unsupported custom yield model version")
    provider = str(manifest.get("provider") or "")
    if provider not in PROVIDER_FORMULAS:
        raise CustomYieldProvenanceError(f"unknown custom yield provider {provider!r}")
    if expected_provider is not None and provider != expected_provider:
        raise CustomYieldProvenanceError(
            f"custom yield provider {provider!r} does not match {expected_provider!r}"
        )
    if manifest.get("model_formula") != PROVIDER_FORMULAS[provider]:
        raise CustomYieldProvenanceError("custom yield model formula is not canonical")
    fingerprint = str(manifest.get("manifest_fingerprint") or "")
    body = dict(manifest)
    body.pop("manifest_fingerprint", None)
    if not HEX_SHA256.fullmatch(fingerprint) or manifest_fingerprint(body) != fingerprint:
        raise CustomYieldProvenanceError("custom yield sidecar fingerprint does not match")

    output = manifest.get("output")
    if not isinstance(output, Mapping):
        raise CustomYieldProvenanceError("custom yield sidecar output is missing")
    _validate_output_raster(raster_path, output)
    if expected_output_unit is not None and output.get("unit") != expected_output_unit:
        raise CustomYieldProvenanceError(
            f"custom yield unit {output.get('unit')!r} does not match "
            f"{expected_output_unit!r}"
        )

    raw_sources = manifest.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise CustomYieldProvenanceError("custom yield sources must be nonempty")
    roles: set[str] = set()
    for source in raw_sources:
        if not isinstance(source, Mapping):
            raise CustomYieldProvenanceError("invalid custom yield source record")
        role = validate_source_role(str(source.get("role") or ""))
        roles.add(role)
        sha256 = str(source.get("sha256") or "")
        if not HEX_SHA256.fullmatch(sha256):
            raise CustomYieldProvenanceError(f"invalid source sha256 for role {role!r}")
        source_path = Path(str(source.get("path") or ""))
        if not source_path.is_absolute():
            source_path = provenance_path.parent / source_path
        if verify_sources:
            if not source_path.exists():
                raise CustomYieldProvenanceError(
                    f"custom yield source is unavailable: {source_path}"
                )
            if file_sha256(source_path) != sha256:
                raise CustomYieldProvenanceError(
                    f"custom yield source hash mismatch for role {role!r}"
                )
    for alternatives in PROVIDER_REQUIRED_ROLE_GROUPS[provider]:
        if not roles.intersection(alternatives):
            raise CustomYieldProvenanceError(
                f"{provider} sidecar lacks required source role; expected one of "
                f"{sorted(alternatives)}"
            )

    calibration = manifest.get("calibration")
    if not isinstance(calibration, Mapping):
        raise CustomYieldProvenanceError("custom yield calibration record is missing")
    if calibration.get("status") != PROVIDER_CALIBRATION_STATUSES[provider]:
        raise CustomYieldProvenanceError("custom yield calibration status is invalid")
    if provider in {"ecocrop", "ecocrop_irrigated"} and int(
        calibration.get("trial_count", 0)
    ) < 1:
        raise CustomYieldProvenanceError("EcoCrop yield lacks explicit calibration trials")

    validation = manifest.get("validation")
    if not isinstance(validation, Mapping):
        raise CustomYieldProvenanceError("custom yield validation record is missing")
    status = str(validation.get("status") or "").lower()
    if status not in VALIDATION_STATUSES:
        raise CustomYieldProvenanceError("custom yield validation status is invalid")
    if status == "validated" and (
        not validation.get("regions") or not validation.get("evidence_ids")
    ):
        raise CustomYieldProvenanceError(
            "validated custom yield requires regions and evidence_ids"
        )
    evidence_ids = manifest.get("evidence_ids")
    if not isinstance(evidence_ids, list) or not evidence_ids:
        raise CustomYieldProvenanceError("custom yield evidence_ids are missing")
    missing_evidence = set(str(item) for item in required_evidence_ids) - set(
        str(item) for item in evidence_ids
    )
    if missing_evidence:
        raise CustomYieldProvenanceError(
            "custom yield lacks required evidence_ids: "
            + ", ".join(sorted(missing_evidence))
        )
    if not isinstance(manifest.get("parameters"), Mapping):
        raise CustomYieldProvenanceError("custom yield parameters are missing")
    return manifest


def _canonical_manifest_evidence(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise CustomYieldProvenanceError(f"{name} evidence_ids must be nonempty")
    if any(
        not isinstance(item, str) or not item.strip() or item != item.strip()
        for item in value
    ):
        raise CustomYieldProvenanceError(f"{name} evidence_ids contain an invalid id")
    canonical = tuple(sorted(set(value)))
    if list(canonical) != value:
        raise CustomYieldProvenanceError(
            f"{name} evidence_ids must be sorted and unique"
        )
    return canonical


def _validate_irrigation_output_raster(
    path: Path,
    output: Mapping[str, Any],
) -> _Raster:
    if not path.name.endswith(".wdl_mm.tif"):
        raise CustomYieldProvenanceError(
            "custom irrigation-demand raster must end with '.wdl_mm.tif'"
        )
    expected_fields = {
        "filename",
        "sha256",
        "dtype",
        "nodata",
        "width",
        "height",
        "crs",
        "transform",
        "unit",
        "semantic",
    }
    if set(output) != expected_fields:
        raise CustomYieldProvenanceError(
            "irrigation-demand output descriptor fields do not match the schema"
        )
    if output.get("filename") != path.name:
        raise CustomYieldProvenanceError(
            "irrigation-demand output filename does not match raster"
        )
    if output.get("unit") != IRRIGATION_DEMAND_UNIT:
        raise CustomYieldProvenanceError(
            f"irrigation-demand output unit must be {IRRIGATION_DEMAND_UNIT!r}"
        )
    if output.get("semantic") != IRRIGATION_DEMAND_SEMANTIC:
        raise CustomYieldProvenanceError(
            "irrigation-demand output semantic is invalid"
        )
    expected_hash = str(output.get("sha256") or "")
    if not HEX_SHA256.fullmatch(expected_hash):
        raise CustomYieldProvenanceError(
            "irrigation-demand output sha256 is invalid"
        )
    if file_sha256(path) != expected_hash:
        raise CustomYieldProvenanceError(
            "irrigation-demand raster hash does not match sidecar"
        )
    try:
        raster = _read_raster(path)
        observed = raster.values[raster.valid]
        if observed.size == 0:
            raise CustomYieldProvenanceError(
                "irrigation-demand raster has no observed cells"
            )
        if np.any(observed < 0):
            raise CustomYieldProvenanceError(
                "irrigation-demand raster contains negative observed values"
            )
        actual = _raster_description(path)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        if isinstance(exc, CustomYieldProvenanceError):
            raise
        raise CustomYieldProvenanceError(
            f"invalid irrigation-demand raster: {exc}"
        ) from exc
    for field in expected_fields - {"unit", "semantic"}:
        if output.get(field) != actual.get(field):
            raise CustomYieldProvenanceError(
                f"irrigation-demand output {field} does not match raster"
            )
    return raster


def validate_materialized_irrigation_demand(
    raster_path: Path,
    *,
    required_evidence_ids: Iterable[str] = (),
    verify_sources: bool = True,
) -> dict[str, Any]:
    """Fail-closed ingestion boundary for custom ``*.wdl_mm.tif`` rasters.

    With the default ``verify_sources=True``, the two hashed source rasters are
    reopened and the canonical water-balance formula is recomputed cell by
    cell.  A self-consistent but fabricated sidecar therefore cannot make an
    arbitrary water-demand raster canonical.
    """

    raster_path = Path(raster_path)
    if not raster_path.exists():
        raise CustomYieldProvenanceError(
            f"custom irrigation-demand raster does not exist: {raster_path}"
        )
    provenance_path = sidecar_path(raster_path)
    if not provenance_path.exists():
        raise CustomYieldProvenanceError(
            "custom irrigation-demand provenance sidecar does not exist: "
            f"{provenance_path}"
        )
    manifest = _json_object(provenance_path)
    expected_top_level = {
        "schema_version",
        "model_version",
        "provider",
        "model_formula",
        "output",
        "sources",
        "parameters",
        "evidence_ids",
        "validation",
        "manifest_fingerprint",
    }
    if set(manifest) != expected_top_level:
        raise CustomYieldProvenanceError(
            "irrigation-demand sidecar fields do not match the schema"
        )
    if manifest.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise CustomYieldProvenanceError(
            "unsupported irrigation-demand sidecar schema"
        )
    if manifest.get("model_version") != IRRIGATION_DEMAND_MODEL_VERSION:
        raise CustomYieldProvenanceError(
            "unsupported irrigation-demand model version"
        )
    if manifest.get("provider") != IRRIGATION_DEMAND_PROVIDER:
        raise CustomYieldProvenanceError(
            "irrigation-demand provider is not canonical"
        )
    if manifest.get("model_formula") != IRRIGATION_DEMAND_FORMULA:
        raise CustomYieldProvenanceError(
            "irrigation-demand model formula is not canonical"
        )
    fingerprint = str(manifest.get("manifest_fingerprint") or "")
    body = dict(manifest)
    body.pop("manifest_fingerprint", None)
    if not HEX_SHA256.fullmatch(fingerprint) or manifest_fingerprint(body) != fingerprint:
        raise CustomYieldProvenanceError(
            "irrigation-demand sidecar fingerprint does not match"
        )

    output = manifest.get("output")
    if not isinstance(output, Mapping):
        raise CustomYieldProvenanceError(
            "irrigation-demand sidecar output is missing"
        )
    output_raster = _validate_irrigation_output_raster(raster_path, output)

    canonical_parameters = {
        "input_unit": IRRIGATION_DEMAND_UNIT,
        "output_unit": IRRIGATION_DEMAND_UNIT,
        "minimum_delivery_requirement_mm": 0.0,
    }
    if manifest.get("parameters") != canonical_parameters:
        raise CustomYieldProvenanceError(
            "irrigation-demand parameters are not canonical"
        )

    manifest_evidence = _canonical_manifest_evidence(
        manifest.get("evidence_ids"),
        "irrigation-demand manifest",
    )
    raw_sources = manifest.get("sources")
    if not isinstance(raw_sources, list) or len(raw_sources) != len(
        IRRIGATION_SOURCE_CONTRACT
    ):
        raise CustomYieldProvenanceError(
            "irrigation-demand sources must contain exactly the required roles"
        )
    source_paths: dict[str, Path] = {}
    inherited_evidence: set[str] = set()
    expected_source_fields = {
        "role",
        "path",
        "sha256",
        "evidence_ids",
        "semantic",
        "unit",
    }
    for source in raw_sources:
        if not isinstance(source, Mapping) or set(source) != expected_source_fields:
            raise CustomYieldProvenanceError(
                "invalid irrigation-demand source record"
            )
        role = validate_source_role(str(source.get("role") or ""))
        if role not in IRRIGATION_SOURCE_CONTRACT or role in source_paths:
            raise CustomYieldProvenanceError(
                f"unsupported or duplicate irrigation-demand source role: {role!r}"
            )
        if source.get("semantic") != IRRIGATION_SOURCE_CONTRACT[role]:
            raise CustomYieldProvenanceError(
                f"irrigation-demand source semantic is invalid for role {role!r}"
            )
        if source.get("unit") != IRRIGATION_DEMAND_UNIT:
            raise CustomYieldProvenanceError(
                f"irrigation-demand source unit is invalid for role {role!r}"
            )
        source_evidence = _canonical_manifest_evidence(
            source.get("evidence_ids"),
            f"irrigation-demand source {role!r}",
        )
        inherited_evidence.update(source_evidence)
        sha256 = str(source.get("sha256") or "")
        if not HEX_SHA256.fullmatch(sha256):
            raise CustomYieldProvenanceError(
                f"invalid irrigation-demand source sha256 for role {role!r}"
            )
        raw_path = str(source.get("path") or "")
        if not raw_path:
            raise CustomYieldProvenanceError(
                f"irrigation-demand source path is missing for role {role!r}"
            )
        source_path = Path(raw_path)
        if not source_path.is_absolute():
            source_path = provenance_path.parent / source_path
        source_paths[role] = source_path
        if verify_sources:
            if not source_path.exists():
                raise CustomYieldProvenanceError(
                    f"irrigation-demand source is unavailable: {source_path}"
                )
            if file_sha256(source_path) != sha256:
                raise CustomYieldProvenanceError(
                    f"irrigation-demand source hash mismatch for role {role!r}"
                )
    if set(source_paths) != set(IRRIGATION_SOURCE_CONTRACT):
        raise CustomYieldProvenanceError(
            "irrigation-demand sidecar lacks a required physical source role"
        )
    if raw_sources != sorted(
        raw_sources,
        key=lambda item: (str(item.get("role")), str(item.get("path"))),
    ):
        raise CustomYieldProvenanceError(
            "irrigation-demand sources must be canonically ordered"
        )

    validation = manifest.get("validation")
    expected_validation_fields = {"status", "regions", "evidence_ids", "notes"}
    if not isinstance(validation, Mapping) or set(validation) != expected_validation_fields:
        raise CustomYieldProvenanceError(
            "irrigation-demand validation record is invalid"
        )
    try:
        validation_record = ValidationRecord(
            status=str(validation.get("status") or ""),
            regions=tuple(str(item) for item in validation.get("regions") or []),
            evidence_ids=tuple(
                str(item) for item in validation.get("evidence_ids") or []
            ),
            notes=str(validation.get("notes") or ""),
        )
    except (TypeError, ValueError) as exc:
        raise CustomYieldProvenanceError(
            f"irrigation-demand validation record is invalid: {exc}"
        ) from exc
    canonical_validation = {
        "status": validation_record.status,
        "regions": sorted(set(validation_record.regions)),
        "evidence_ids": sorted(set(validation_record.evidence_ids)),
        "notes": validation_record.notes,
    }
    if "" in canonical_validation["regions"] or "" in canonical_validation[
        "evidence_ids"
    ]:
        raise CustomYieldProvenanceError(
            "irrigation-demand validation regions/evidence_ids must not be blank"
        )
    if canonical_validation != dict(validation):
        raise CustomYieldProvenanceError(
            "irrigation-demand validation record is not canonical"
        )
    inherited_evidence.update(validation_record.evidence_ids)
    if not inherited_evidence.issubset(set(manifest_evidence)):
        raise CustomYieldProvenanceError(
            "irrigation-demand manifest omits source or validation evidence_ids"
        )
    if isinstance(required_evidence_ids, (str, bytes)):
        raise CustomYieldProvenanceError(
            "required irrigation evidence_ids must be a sequence"
        )
    required = {str(item).strip() for item in required_evidence_ids}
    if "" in required:
        raise CustomYieldProvenanceError(
            "required irrigation evidence_ids contain an invalid id"
        )
    missing_evidence = required - set(manifest_evidence)
    if missing_evidence:
        raise CustomYieldProvenanceError(
            "irrigation-demand sidecar lacks required evidence_ids: "
            + ", ".join(sorted(missing_evidence))
        )

    if verify_sources:
        try:
            requirement = _read_raster(
                source_paths["crop_water_requirement_per_growing_period"]
            )
            precipitation = _read_raster(
                source_paths[
                    "agera5_effective_precipitation_2001_2020_growing_period"
                ]
            )
            _assert_aligned(requirement, precipitation, source_paths[
                "agera5_effective_precipitation_2001_2020_growing_period"
            ])
            _assert_aligned(requirement, output_raster, raster_path)
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            raise CustomYieldProvenanceError(
                f"invalid irrigation-demand source raster: {exc}"
            ) from exc
        for name, source_raster in (
            ("crop water requirement", requirement),
            ("effective precipitation", precipitation),
        ):
            if np.any(source_raster.valid & (source_raster.values < 0)):
                raise CustomYieldProvenanceError(
                    f"{name} source contains negative observed values"
                )
        expected_valid = requirement.valid & precipitation.valid
        if not np.array_equal(output_raster.valid, expected_valid):
            raise CustomYieldProvenanceError(
                "irrigation-demand output does not conserve source missingness"
            )
        expected = np.maximum(
            requirement.values[expected_valid] - precipitation.values[expected_valid],
            0.0,
        )
        if not np.allclose(
            output_raster.values[expected_valid],
            expected,
            rtol=1e-6,
            atol=1e-5,
        ):
            raise CustomYieldProvenanceError(
                "irrigation-demand output does not match the canonical formula"
            )
    return manifest


def _resolve(base: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else base / path


def _validation_from_config(raw: Any) -> ValidationRecord:
    if not isinstance(raw, Mapping):
        raise ValueError("each materialization job requires a validation mapping")
    return ValidationRecord(
        status=str(raw.get("status") or ""),
        regions=tuple(str(item) for item in raw.get("regions") or []),
        evidence_ids=tuple(str(item) for item in raw.get("evidence_ids") or []),
        notes=str(raw.get("notes") or ""),
    )


def run_materialization_config(
    config_path: Path,
    *,
    only: str | None = None,
    dry_run: bool = False,
    validate_only: bool = False,
) -> list[MaterializedYield | MaterializedIrrigationDemand]:
    """Run explicit custom-yield and irrigation-demand materialization jobs."""

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if raw.get("schema_version") != 1:
        raise ValueError(f"{config_path}: schema_version must be 1")
    jobs = raw.get("jobs") or []
    if not isinstance(jobs, list):
        raise ValueError(f"{config_path}: jobs must be a list")
    irrigation_jobs = raw.get("irrigation_jobs") or []
    if not isinstance(irrigation_jobs, list):
        raise ValueError(f"{config_path}: irrigation_jobs must be a list")
    base = config_path.parent
    results: list[MaterializedYield | MaterializedIrrigationDemand] = []
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, Mapping):
            raise ValueError("custom-yield job must be a mapping")
        job_id = str(job.get("id") or "").strip()
        if not job_id or job_id in seen:
            raise ValueError("custom-yield job ids must be nonempty and unique")
        seen.add(job_id)
        if only is not None and job_id != only:
            continue
        provider = str(job.get("provider") or "").strip().lower()
        if provider not in PROVIDER_FORMULAS:
            raise ValueError(f"{job_id}: unknown provider {provider!r}")
        output_path = _resolve(base, job.get("output"))
        output_unit = str(job.get("output_unit") or "")
        print(f"{job_id}: {provider} -> {output_path}")
        if dry_run:
            continue
        if validate_only:
            manifest = validate_materialized_custom_yield(
                output_path,
                expected_provider=provider,
                expected_output_unit=output_unit,
            )
            results.append(
                MaterializedYield(
                    raster_path=output_path,
                    sidecar_path=sidecar_path(output_path),
                    provider=provider,
                    output_unit=str(manifest["output"]["unit"]),
                    output_sha256=str(manifest["output"]["sha256"]),
                )
            )
            continue
        sources = job.get("sources")
        if not isinstance(sources, Mapping):
            raise ValueError(f"{job_id}: sources must be a mapping")
        validation = _validation_from_config(job.get("validation"))
        if provider in {"ecocrop", "ecocrop_irrigated"}:
            result = materialize_ecocrop_yield(
                temperature_path=_resolve(base, sources.get("temperature")),
                precipitation_path=_resolve(base, sources.get("precipitation")),
                soil_response_path=_resolve(base, sources.get("soil_response")),
                soil_role=str(sources.get("soil_role") or ""),
                ecocrop_parameters_path=_resolve(
                    base, sources.get("ecocrop_parameters")
                ),
                low_input_trials_path=_resolve(base, sources.get("low_input_trials")),
                output_path=output_path,
                output_unit=output_unit,
                validation=validation,
                provider=provider,
            )
        elif provider == "mod17_npp":
            npp_values = sources.get("annual_npp")
            if not isinstance(npp_values, list):
                raise ValueError(f"{job_id}: annual_npp must be a list")
            zone_value = sources.get("forest_zone_response")
            result = materialize_mod17_forest_increment(
                annual_npp_paths=[_resolve(base, item) for item in npp_values],
                conversion_parameters_path=_resolve(
                    base, sources.get("conversion_parameters")
                ),
                output_path=output_path,
                validation=validation,
                forest_zone_response_path=(
                    _resolve(base, zone_value) if zone_value is not None else None
                ),
            )
            if output_unit and result.output_unit != output_unit:
                raise ValueError(f"{job_id}: output_unit disagrees with parameter file")
        else:
            result = materialize_silk_yield(
                host_leaf_yield_path=_resolve(base, sources.get("host_leaf_yield")),
                chain_parameters_path=_resolve(base, sources.get("chain_parameters")),
                output_path=output_path,
                validation=validation,
            )
            if output_unit and result.output_unit != output_unit:
                raise ValueError(f"{job_id}: output_unit disagrees with parameter file")
        results.append(result)
    for job in irrigation_jobs:
        if not isinstance(job, Mapping):
            raise ValueError("irrigation-demand job must be a mapping")
        job_id = str(job.get("id") or "").strip()
        if not job_id or job_id in seen:
            raise ValueError("materialization job ids must be nonempty and unique")
        seen.add(job_id)
        if only is not None and job_id != only:
            continue
        provider = str(job.get("provider") or "").strip().lower()
        if provider != IRRIGATION_DEMAND_PROVIDER:
            raise ValueError(
                f"{job_id}: irrigation provider must be "
                f"{IRRIGATION_DEMAND_PROVIDER!r}"
            )
        if job.get("output_unit") != IRRIGATION_DEMAND_UNIT:
            raise ValueError(
                f"{job_id}: output_unit must be {IRRIGATION_DEMAND_UNIT!r}"
            )
        if job.get("output_semantic") != IRRIGATION_DEMAND_SEMANTIC:
            raise ValueError(
                f"{job_id}: output_semantic must be "
                f"{IRRIGATION_DEMAND_SEMANTIC!r}"
            )
        output_path = _resolve(base, job.get("output"))
        if not output_path.name.endswith(".wdl_mm.tif"):
            raise ValueError(f"{job_id}: output must end with '.wdl_mm.tif'")
        print(f"{job_id}: {provider} -> {output_path}")
        if dry_run:
            continue
        if validate_only:
            manifest = validate_materialized_irrigation_demand(output_path)
            results.append(
                MaterializedIrrigationDemand(
                    raster_path=output_path,
                    sidecar_path=sidecar_path(output_path),
                    provider=provider,
                    output_unit=str(manifest["output"]["unit"]),
                    output_semantic=str(manifest["output"]["semantic"]),
                    output_sha256=str(manifest["output"]["sha256"]),
                )
            )
            continue
        sources = job.get("sources")
        if not isinstance(sources, Mapping):
            raise ValueError(f"{job_id}: sources must be a mapping")
        requirement = sources.get("crop_water_requirement")
        precipitation = sources.get("effective_precipitation")
        if not isinstance(requirement, Mapping) or not isinstance(
            precipitation, Mapping
        ):
            raise ValueError(
                f"{job_id}: both physical irrigation source mappings are required"
            )
        results.append(
            materialize_irrigation_demand(
                crop_water_requirement_path=_resolve(base, requirement.get("path")),
                effective_precipitation_path=_resolve(
                    base, precipitation.get("path")
                ),
                output_path=output_path,
                crop_water_requirement_evidence_ids=(
                    requirement.get("evidence_ids") or []
                ),
                effective_precipitation_evidence_ids=(
                    precipitation.get("evidence_ids") or []
                ),
                validation=_validation_from_config(job.get("validation")),
            )
        )
    if only is not None and only not in seen:
        raise SystemExit(f"Unknown materialization job {only!r}")
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="materialize-custom-yields",
        description="Build or validate evidence-backed canonical custom yield rasters.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--only", metavar="JOB_ID")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.validate_only:
        parser.error("--dry-run and --validate-only are mutually exclusive")
    run_materialization_config(
        args.config,
        only=args.only,
        dry_run=args.dry_run,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
