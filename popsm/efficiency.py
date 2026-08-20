"""Numerical core for canonical farmed-good labor-output efficiency.

This module deliberately has no knowledge of HYDE, current cropland, current
raw-material placement, or historical crop availability.  Callers supply the
physical yield and labor surfaces; the functions here preserve missing-data
state, select the best crop component, aggregate onto a location, and apply a
frozen within-good normalization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np


ALGORITHM_VERSION = "labor-output-efficiency-v1"
DEFAULT_LOCATION_QUANTILE = 0.75
EARTH_MEAN_RADIUS_METRES = 6_371_008.8
FORBIDDEN_CANONICAL_REGIMES = frozenset({"HRLM", "HILM"})


class MissingRequiredDataError(ValueError):
    """Raised when a location overlaps missing data for a required component."""


def _finite_nonnegative_scalar(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return number


def _positive_scalar(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


def _as_float_array(value: Any) -> np.ndarray:
    masked = np.ma.asarray(value, dtype=np.float64)
    return np.asarray(masked.filled(np.nan), dtype=np.float64)


@dataclass(frozen=True)
class YieldSurface:
    """Sanitized yield plus mutually exclusive cell-state masks.

    ``values`` contains positive source yields for viable cells, zero for
    unsuitable cells, and NaN for missing cells.  A zero source value is a
    known physical result and is therefore not treated as missing.
    """

    values: np.ndarray
    viable: np.ndarray
    unsuitable: np.ndarray
    missing: np.ndarray

    def __post_init__(self) -> None:
        shape = self.values.shape
        for name in ("viable", "unsuitable", "missing"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} shape does not match values: {shape}")
        states = (
            self.viable.astype(np.uint8)
            + self.unsuitable.astype(np.uint8)
            + self.missing.astype(np.uint8)
        )
        if not np.all(states == 1):
            raise ValueError("yield cell states must be mutually exclusive and exhaustive")
        if np.any(~np.isfinite(self.values[self.viable])) or np.any(
            self.values[self.viable] <= 0
        ):
            raise ValueError("viable yields must be finite and positive")
        if np.any(self.values[self.unsuitable] != 0):
            raise ValueError("unsuitable yields must be zero")
        if np.any(~np.isnan(self.values[self.missing])):
            raise ValueError("missing yields must be NaN")


def sanitize_yield(data: Any, nodata: float | None = None) -> YieldSurface:
    """Classify a raw yield raster without conflating zero and missing data.

    Positive values are viable, exact zero is known-unsuitable, and masked,
    non-finite, explicit nodata, or negative values are missing.  If the
    provider uses zero as nodata, passing ``nodata=0`` correctly classifies it
    as missing instead of unsuitable.
    """

    raw = _as_float_array(data)
    missing = ~np.isfinite(raw) | (raw < 0)
    if nodata is not None:
        nodata_value = float(nodata)
        if math.isfinite(nodata_value):
            missing |= raw == nodata_value
        else:
            missing |= ~np.isfinite(raw)
    unsuitable = (raw == 0) & ~missing
    viable = (raw > 0) & ~missing
    values = np.zeros(raw.shape, dtype=np.float64)
    values[viable] = raw[viable]
    values[missing] = np.nan
    return YieldSurface(
        values=values,
        viable=viable,
        unsuitable=unsuitable,
        missing=missing,
    )


@dataclass(frozen=True)
class LaborCoefficients:
    """Person-days per hectare and per merchantable output unit."""

    fixed: float
    yield_dependent: float
    irrigation: float = 0.0
    terrain: float = 0.0

    def __post_init__(self) -> None:
        for name in ("fixed", "yield_dependent", "irrigation", "terrain"):
            object.__setattr__(
                self,
                name,
                _finite_nonnegative_scalar(name, getattr(self, name)),
            )


@dataclass(frozen=True)
class IrrigationLaborCoefficients:
    """Coefficients for a transparent low-technology irrigation labor proxy.

    WDL is supplied in millimetres.  Distance and lift terms are charged per
    millimetre so a dry cell costs more labor to irrigate than a wet one with
    the same conveyance geometry.
    """

    base_person_days_per_ha: float = 0.0
    per_mm: float = 0.0
    per_mm_km_distance: float = 0.0
    per_mm_m_lift: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "base_person_days_per_ha",
            "per_mm",
            "per_mm_km_distance",
            "per_mm_m_lift",
        ):
            object.__setattr__(
                self,
                name,
                _finite_nonnegative_scalar(name, getattr(self, name)),
            )


def irrigation_labor_days(
    wdl_mm: Any,
    source_distance_km: Any,
    lift_m: Any,
    coefficients: IrrigationLaborCoefficients,
) -> np.ndarray:
    """Return person-days/ha from WDL, source distance, and vertical lift.

    Inputs broadcast using NumPy rules.  Negative finite physical inputs are
    rejected.  A non-finite input produces NaN at that cell, allowing the
    caller to preserve it as missing required data.  Zero WDL requires no
    irrigation labor, including no base setup charge.
    """

    wdl, distance, lift = np.broadcast_arrays(
        _as_float_array(wdl_mm),
        _as_float_array(source_distance_km),
        _as_float_array(lift_m),
    )
    for name, values in (
        ("wdl_mm", wdl),
        ("source_distance_km", distance),
        ("lift_m", lift),
    ):
        if np.any(np.isfinite(values) & (values < 0)):
            raise ValueError(f"{name} must be nonnegative where finite")
    missing = ~np.isfinite(wdl) | ~np.isfinite(distance) | ~np.isfinite(lift)
    result = np.zeros(wdl.shape, dtype=np.float64)
    irrigated = (wdl > 0) & ~missing
    result[irrigated] = (
        coefficients.base_person_days_per_ha
        + wdl[irrigated]
        * (
            coefficients.per_mm
            + coefficients.per_mm_km_distance * distance[irrigated]
            + coefficients.per_mm_m_lift * lift[irrigated]
        )
    )
    result[missing] = np.nan
    return result


@dataclass(frozen=True)
class EfficiencySurface:
    """Merchantable output per person-day and its physical cell states."""

    values: np.ndarray
    viable: np.ndarray
    unsuitable: np.ndarray
    missing: np.ndarray

    def __post_init__(self) -> None:
        shape = self.values.shape
        for name in ("viable", "unsuitable", "missing"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} shape does not match values: {shape}")
        states = (
            self.viable.astype(np.uint8)
            + self.unsuitable.astype(np.uint8)
            + self.missing.astype(np.uint8)
        )
        if not np.all(states == 1):
            raise ValueError("efficiency states must be mutually exclusive and exhaustive")
        if np.any(~np.isfinite(self.values[self.viable])) or np.any(
            self.values[self.viable] <= 0
        ):
            raise ValueError("viable efficiencies must be finite and positive")
        if np.any(self.values[self.unsuitable] != 0):
            raise ValueError("unsuitable efficiencies must be zero")
        if np.any(~np.isnan(self.values[self.missing])):
            raise ValueError("missing efficiencies must be NaN")


def _labor_surface(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        result = np.broadcast_to(_as_float_array(value), shape)
    except ValueError as exc:
        raise ValueError(f"{name} cannot broadcast to yield shape {shape}") from exc
    if np.any(np.isfinite(result) & (result < 0)):
        raise ValueError(f"{name} must be nonnegative where finite")
    return np.asarray(result, dtype=np.float64)


def labor_output_efficiency(
    yields: YieldSurface,
    *,
    output_conversion: float,
    labor: LaborCoefficients,
    irrigation_labor: Any = 0.0,
    terrain_labor: Any = 0.0,
) -> EfficiencySurface:
    """Calculate merchantable output per person-day for each viable cell.

    ``output_conversion`` converts the provider's yield unit to the declared
    merchantable unit.  The denominator is::

        fixed + yield_dependent * converted_yield
        + irrigation + terrain

    Non-finite ancillary labor is missing only where source yield is viable;
    there is no need for irrigation or terrain information in a cell already
    known to be unsuitable.
    """

    conversion = _positive_scalar("output_conversion", output_conversion)
    irrigation = _labor_surface(irrigation_labor, yields.values.shape, "irrigation_labor")
    terrain = _labor_surface(terrain_labor, yields.values.shape, "terrain_labor")
    ancillary_missing = (~np.isfinite(irrigation) | ~np.isfinite(terrain)) & yields.viable
    missing = yields.missing | ancillary_missing
    viable = yields.viable & ~missing
    unsuitable = yields.unsuitable | (yields.viable & ~viable & ~missing)

    converted = np.zeros(yields.values.shape, dtype=np.float64)
    converted[viable] = yields.values[viable] * conversion
    denominator = np.zeros(yields.values.shape, dtype=np.float64)
    denominator[viable] = (
        labor.fixed
        + labor.yield_dependent * converted[viable]
        + labor.irrigation
        + irrigation[viable]
        + labor.terrain
        + terrain[viable]
    )
    if np.any(denominator[viable] <= 0):
        raise ValueError("total labor must be positive in every viable cell")
    values = np.zeros(yields.values.shape, dtype=np.float64)
    values[viable] = converted[viable] / denominator[viable]
    values[missing] = np.nan
    return EfficiencySurface(
        values=values,
        viable=viable,
        unsuitable=unsuitable,
        missing=missing,
    )


def validate_canonical_input(source_product: str, regime: str) -> None:
    """Reject present-cropland yield and high-input canonical candidates."""

    product = str(source_product).strip().upper()
    management = str(regime).strip().upper()
    if not product:
        raise ValueError("source_product must not be empty")
    if not management:
        raise ValueError("regime must not be empty")
    if "YCX" in product:
        raise ValueError("RES05-YCX is diagnostic-only and cannot be canonical")
    if management in FORBIDDEN_CANONICAL_REGIMES:
        raise ValueError(f"{management} is a high-input regime and cannot be canonical")


@dataclass(frozen=True)
class EfficiencyCandidate:
    """One component/regime candidate before within-good maximization."""

    component: str
    regime: str
    source_product: str
    surface: EfficiencySurface
    required: bool = True

    def __post_init__(self) -> None:
        if not str(self.component).strip():
            raise ValueError("component must not be empty")
        validate_canonical_input(self.source_product, self.regime)


@dataclass(frozen=True)
class EfficiencySelection:
    """Cellwise best candidate with deterministic winner provenance."""

    values: np.ndarray
    viable: np.ndarray
    required_missing: np.ndarray
    winner_component: np.ndarray
    winner_regime: np.ndarray

    def __post_init__(self) -> None:
        shape = self.values.shape
        for name in (
            "viable",
            "required_missing",
            "winner_component",
            "winner_regime",
        ):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} shape does not match values: {shape}")
        if np.any(~np.isfinite(self.values)) or np.any(self.values < 0):
            raise ValueError("selected efficiencies must be finite and nonnegative")
        if np.any(self.viable & (self.values <= 0)):
            raise ValueError("viable selected efficiencies must be positive")
        if np.any(~self.viable & (self.values != 0)):
            raise ValueError("nonviable selected efficiencies must be zero")
        if np.any(self.viable & (self.winner_component == "")) or np.any(
            self.viable & (self.winner_regime == "")
        ):
            raise ValueError("every viable selection must retain winner provenance")


def select_best_candidate(candidates: Sequence[EfficiencyCandidate]) -> EfficiencySelection:
    """Select maximum efficiency; stable input order resolves exact ties."""

    if not candidates:
        raise ValueError("select_best_candidate requires at least one candidate")
    shape = candidates[0].surface.values.shape
    identities: set[tuple[str, str]] = set()
    for candidate in candidates:
        if candidate.surface.values.shape != shape:
            raise ValueError("all candidate surfaces must have the same shape")
        identity = (candidate.component, candidate.regime)
        if identity in identities:
            raise ValueError(f"duplicate component/regime candidate: {identity!r}")
        identities.add(identity)

    component_width = max(1, *(len(item.component) for item in candidates))
    regime_width = max(1, *(len(item.regime) for item in candidates))
    values = np.zeros(shape, dtype=np.float64)
    viable = np.zeros(shape, dtype=bool)
    required_missing = np.zeros(shape, dtype=bool)
    winner_component = np.full(shape, "", dtype=f"<U{component_width}")
    winner_regime = np.full(shape, "", dtype=f"<U{regime_width}")

    for candidate in candidates:
        surface = candidate.surface
        if candidate.required:
            required_missing |= surface.missing
        better = surface.viable & (~viable | (surface.values > values))
        values[better] = surface.values[better]
        winner_component[better] = candidate.component
        winner_regime[better] = candidate.regime
        viable |= surface.viable
    return EfficiencySelection(
        values=values,
        viable=viable,
        required_missing=required_missing,
        winner_component=winner_component,
        winner_regime=winner_regime,
    )


def weighted_quantile(values: Any, weights: Any, quantile: float) -> float:
    """Return a deterministic inverse-empirical-CDF weighted quantile."""

    q = float(quantile)
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError(f"quantile must be between 0 and 1, got {quantile!r}")
    samples, sample_weights = np.broadcast_arrays(
        _as_float_array(values), _as_float_array(weights)
    )
    samples = samples.reshape(-1)
    sample_weights = sample_weights.reshape(-1)
    if np.any(~np.isfinite(samples)):
        raise ValueError("weighted_quantile values must be finite")
    if np.any(~np.isfinite(sample_weights)) or np.any(sample_weights < 0):
        raise ValueError("weighted_quantile weights must be finite and nonnegative")
    keep = sample_weights > 0
    if not np.any(keep):
        raise ValueError("weighted_quantile requires positive total weight")
    samples = samples[keep]
    sample_weights = sample_weights[keep]
    order = np.argsort(samples, kind="stable")
    samples = samples[order]
    cumulative = np.cumsum(sample_weights[order], dtype=np.float64)
    threshold = q * cumulative[-1]
    index = int(np.searchsorted(cumulative, threshold, side="left"))
    return float(samples[min(index, samples.size - 1)])


def geodesic_cell_area(
    latitude_south_degrees: float,
    latitude_north_degrees: float,
    longitude_width_degrees: float,
    *,
    radius_metres: float = EARTH_MEAN_RADIUS_METRES,
) -> float:
    """Area of a latitude/longitude cell on a spherical mean-Earth model."""

    south = float(latitude_south_degrees)
    north = float(latitude_north_degrees)
    width = _positive_scalar("longitude_width_degrees", longitude_width_degrees)
    radius = _positive_scalar("radius_metres", radius_metres)
    if not all(math.isfinite(value) for value in (south, north)):
        raise ValueError("latitude bounds must be finite")
    if not -90 <= south <= 90 or not -90 <= north <= 90 or north <= south:
        raise ValueError("latitude bounds must satisfy -90 <= south < north <= 90")
    if width > 360:
        raise ValueError("longitude_width_degrees must not exceed 360")
    return float(
        radius**2
        * math.radians(width)
        * (math.sin(math.radians(north)) - math.sin(math.radians(south)))
    )


def geodesic_row_areas(
    latitude_centres_degrees: Any,
    latitude_height_degrees: float,
    longitude_width_degrees: float,
) -> np.ndarray:
    """Vectorized geodesic cell areas for regular latitude-grid row centres."""

    centres = _as_float_array(latitude_centres_degrees)
    if np.any(~np.isfinite(centres)):
        raise ValueError("latitude centres must be finite")
    height = _positive_scalar("latitude_height_degrees", latitude_height_degrees)
    width = _positive_scalar("longitude_width_degrees", longitude_width_degrees)
    south = centres - height / 2
    north = centres + height / 2
    if np.any(south < -90) or np.any(north > 90):
        raise ValueError("latitude cell bounds extend beyond a pole")
    return (
        EARTH_MEAN_RADIUS_METRES**2
        * math.radians(width)
        * (np.sin(np.radians(north)) - np.sin(np.radians(south)))
    )


@dataclass(frozen=True)
class LocationEfficiency:
    """Efficiency and suitable extent, deliberately reported separately."""

    raw_efficiency: float
    viable_area: float
    total_area: float
    viable_fraction: float
    viable_cells: int


def aggregate_location_efficiency(
    selection: EfficiencySelection,
    area_weights: Any,
    *,
    quantile: float = DEFAULT_LOCATION_QUANTILE,
) -> LocationEfficiency:
    """Aggregate positive viable cells without using extent as an efficiency penalty."""

    try:
        areas = np.broadcast_to(_as_float_array(area_weights), selection.values.shape)
    except ValueError as exc:
        raise ValueError(
            f"area weights cannot broadcast to selection shape {selection.values.shape}"
        ) from exc
    if np.any(~np.isfinite(areas)) or np.any(areas < 0):
        raise ValueError("area weights must be finite and nonnegative")
    positive_area = areas > 0
    total_area = float(np.sum(areas[positive_area], dtype=np.float64))
    if total_area <= 0:
        raise ValueError("location must have positive total area")
    missing = selection.required_missing & positive_area
    if np.any(missing):
        missing_area = float(np.sum(areas[missing], dtype=np.float64))
        raise MissingRequiredDataError(
            "location overlaps missing required efficiency data "
            f"({int(np.count_nonzero(missing))} cells, area={missing_area:.12g})"
        )
    usable = (
        selection.viable
        & positive_area
        & np.isfinite(selection.values)
        & (selection.values > 0)
    )
    viable_area = float(np.sum(areas[usable], dtype=np.float64))
    viable_cells = int(np.count_nonzero(usable))
    if viable_cells == 0:
        raw_efficiency = 0.0
    else:
        raw_efficiency = weighted_quantile(
            selection.values[usable], areas[usable], quantile
        )
    return LocationEfficiency(
        raw_efficiency=raw_efficiency,
        viable_area=viable_area,
        total_area=total_area,
        viable_fraction=viable_area / total_area,
        viable_cells=viable_cells,
    )


@dataclass(frozen=True)
class NormalizationAnchors:
    """Frozen log-space quantile anchors for exactly one EU5 good."""

    good: str
    log_q05: float
    log_q95: float
    lower_quantile: float = 0.05
    upper_quantile: float = 0.95
    method: str = "log1p-linear-quantile"

    def __post_init__(self) -> None:
        if not str(self.good).strip():
            raise ValueError("good must not be empty")
        low = float(self.log_q05)
        high = float(self.log_q95)
        lower_q = float(self.lower_quantile)
        upper_q = float(self.upper_quantile)
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise ValueError("normalization anchors require finite log_q95 > log_q05")
        if not 0 <= lower_q < upper_q <= 1:
            raise ValueError("normalization quantiles must satisfy 0 <= lower < upper <= 1")
        object.__setattr__(self, "log_q05", low)
        object.__setattr__(self, "log_q95", high)
        object.__setattr__(self, "lower_quantile", lower_q)
        object.__setattr__(self, "upper_quantile", upper_q)

    def to_dict(self) -> dict[str, Any]:
        return {
            "good": self.good,
            "log_q05": self.log_q05,
            "log_q95": self.log_q95,
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "method": self.method,
        }

    @property
    def sha256(self) -> str:
        return stable_hash(self.to_dict())


def calibrate_normalization_anchors(
    good: str,
    raw_efficiencies: Any,
    *,
    recalibrate: bool = False,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> NormalizationAnchors:
    """Calculate anchors only when the caller explicitly requests recalibration."""

    if not recalibrate:
        raise ValueError("anchor calibration requires explicit recalibrate=True")
    lower = float(lower_quantile)
    upper = float(upper_quantile)
    if not 0 <= lower < upper <= 1:
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
    raw = _as_float_array(raw_efficiencies).reshape(-1)
    if np.any(~np.isfinite(raw)):
        raise ValueError("raw efficiencies must be finite before anchor calibration")
    if np.any(np.isfinite(raw) & (raw < 0)):
        raise ValueError("raw efficiencies must be nonnegative")
    positive = raw[raw > 0]
    if positive.size < 2:
        raise ValueError("at least two positive location efficiencies are required")
    transformed = np.log1p(positive)
    low, high = np.quantile(transformed, [lower, upper], method="linear")
    if not high > low:
        raise ValueError("calibration distribution has identical lower and upper anchors")
    return NormalizationAnchors(
        good=good,
        log_q05=float(low),
        log_q95=float(high),
        lower_quantile=lower,
        upper_quantile=upper,
    )


def normalize_efficiency(raw_efficiencies: Any, anchors: NormalizationAnchors) -> np.ndarray:
    """Normalize nonnegative location efficiencies to the closed interval [0, 1]."""

    raw = _as_float_array(raw_efficiencies)
    if np.any(~np.isfinite(raw)):
        raise ValueError("raw efficiencies must be finite before normalization")
    if np.any(raw < 0):
        raise ValueError("raw efficiencies must be nonnegative")
    normalized = (np.log1p(raw) - anchors.log_q05) / (
        anchors.log_q95 - anchors.log_q05
    )
    return np.clip(normalized, 0.0, 1.0)


def modifier_from_score(
    scores: Any,
    *,
    minimum: float = -0.3,
    maximum: float = 0.3,
) -> np.ndarray:
    """Linearly preview normalized scores as signed output modifiers."""

    low = float(minimum)
    high = float(maximum)
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("modifier bounds require finite maximum > minimum")
    values = _as_float_array(scores)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("normalized scores must be finite and within [0, 1]")
    return low + (high - low) * values


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("canonical JSON cannot contain non-finite floats")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for committed anchors and manifests."""

    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def stable_hash(value: Any) -> str:
    """SHA-256 of canonical JSON data."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def array_sha256(array: Any) -> str:
    """Hash an array with canonical dtype, byte order, shape, and NaN payloads."""

    values = np.asarray(array)
    kind = values.dtype.kind
    if kind == "f":
        canonical = np.asarray(values, dtype="<f8", order="C").copy()
        canonical[np.isnan(canonical)] = np.nan
        type_name = "float64"
        payload = canonical.tobytes(order="C")
    elif kind == "b":
        canonical = np.asarray(values, dtype=np.uint8, order="C")
        type_name = "bool"
        payload = canonical.tobytes(order="C")
    elif kind == "u":
        canonical = np.asarray(values, dtype="<u8", order="C")
        type_name = "uint64"
        payload = canonical.tobytes(order="C")
    elif kind == "i":
        canonical = np.asarray(values, dtype="<i8", order="C")
        type_name = "int64"
        payload = canonical.tobytes(order="C")
    elif kind in {"U", "S", "O"}:
        type_name = "string"
        payload = canonical_json_bytes(values.astype(str).tolist())
    else:
        raise TypeError(f"unsupported array dtype for hashing: {values.dtype}")
    header = canonical_json_bytes({"dtype": type_name, "shape": list(values.shape)})
    return hashlib.sha256(header + b"\0" + payload).hexdigest()


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file SHA-256 without loading raster inputs into memory."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class EfficiencyManifest:
    """Deterministic provenance record for one good's canonical outputs."""

    good: str
    anchors: NormalizationAnchors
    input_hashes: Mapping[str, str]
    config_hash: str
    output_hashes: Mapping[str, str]
    algorithm_version: str = ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if not str(self.good).strip():
            raise ValueError("manifest good must not be empty")
        if self.anchors.good != self.good:
            raise ValueError("manifest good must match normalization anchor good")
        inputs = dict(sorted((str(key), str(value)) for key, value in self.input_hashes.items()))
        outputs = dict(sorted((str(key), str(value)) for key, value in self.output_hashes.items()))
        for name, digest in {
            "config_hash": self.config_hash,
            **{f"input:{key}": value for key, value in inputs.items()},
            **{f"output:{key}": value for key, value in outputs.items()},
        }.items():
            if not _SHA256_RE.fullmatch(digest):
                raise ValueError(f"{name} is not a lowercase SHA-256 digest")
        object.__setattr__(self, "input_hashes", inputs)
        object.__setattr__(self, "output_hashes", outputs)

    def payload(self) -> dict[str, Any]:
        return {
            "algorithm_version": self.algorithm_version,
            "good": self.good,
            "anchors": self.anchors.to_dict(),
            "anchors_sha256": self.anchors.sha256,
            "input_hashes": dict(self.input_hashes),
            "config_hash": self.config_hash,
            "output_hashes": dict(self.output_hashes),
        }

    @property
    def sha256(self) -> str:
        return stable_hash(self.payload())

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "manifest_sha256": self.sha256}

    def to_json(self) -> str:
        return canonical_json_bytes(self.to_dict()).decode("utf-8") + "\n"
