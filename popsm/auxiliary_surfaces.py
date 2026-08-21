"""Fail-closed physical ancillary surfaces for farmed-good efficiency.

Terrain/extraction labor and low-technology water access enter the canonical
labor denominator, so they require the same reproducible provenance boundary
as a custom yield.  Every accepted raster has a deterministic ``.tif.json``
sidecar that fixes its semantic, unit, formula, source roles, source hashes,
evidence, and output hash.

HYDE, historical access/availability, present production, present cropland,
GAEZ YCX, current raw-good placement, and occurrence density are not physical
inputs to these surfaces.  Source roles and suspicious source paths are
rejected rather than silently ignored.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
import yaml


SIDECAR_SCHEMA_VERSION = 1
MODEL_VERSION = "physical-auxiliary-surface-v1"
PROVIDER = "reviewed_physical_auxiliary_surface"
OUTPUT_NODATA = -9999.0

TERRAIN_LABOR = "terrain_labor"
TERRAIN_SLOPE = "terrain_slope"
FRESHWATER_DISTANCE = "freshwater_distance"
FRESHWATER_LIFT = "freshwater_lift"
AUXILIARY_KINDS = frozenset(
    {TERRAIN_SLOPE, TERRAIN_LABOR, FRESHWATER_DISTANCE, FRESHWATER_LIFT}
)

TERRAIN_SLOPE_FORMULA = (
    "slope_degrees=atan("
    "representative_slope_percent_by_GAEZ_class/100)*180/pi"
)
TERRAIN_FORMULA = (
    "T_spatial=max(slope_degrees-free_slope_degrees,0)*"
    "person_days_per_ha_per_degree+extraction_distance_km*"
    "person_days_per_ha_per_extraction_km"
)
DISTANCE_FORMULA = (
    "D_km=minimum_geodesic_surface_distance_from_cell_centre_to_union("
    "HydroRIVERS_freshwater_geometry,HydroLAKES_freshwater_geometry)"
)
LIFT_FORMULA = (
    "L_m=max(cell_elevation_m-elevation_of_nearest_freshwater_source_"
    "selected_by_D_km,0)"
)

KIND_CONTRACT: dict[str, dict[str, Any]] = {
    TERRAIN_SLOPE: {
        "unit": "degree",
        "semantic": "terrain_slope_degrees",
        "formula": TERRAIN_SLOPE_FORMULA,
        "roles": {"gaez_slope_class": "class"},
        "required_roles": ({"gaez_slope_class"},),
    },
    TERRAIN_LABOR: {
        "unit": "person_days_per_ha",
        "semantic": "spatial_terrain_and_manual_extraction_labor",
        "formula": TERRAIN_FORMULA,
        "roles": {
            "terrain_slope_degrees": "degree",
            "manual_extraction_distance_km": "km",
        },
        "required_roles": ({"terrain_slope_degrees"},),
    },
    FRESHWATER_DISTANCE: {
        "unit": "km",
        "semantic": "distance_to_low_technology_freshwater_source",
        "formula": DISTANCE_FORMULA,
        "roles": {
            "hydrorivers_vector": "vector_geometry",
            "hydrolakes_vector": "vector_geometry",
        },
        "required_roles": (
            {"hydrorivers_vector"},
            {"hydrolakes_vector"},
        ),
    },
    FRESHWATER_LIFT: {
        "unit": "m",
        "semantic": "positive_vertical_lift_to_nearest_freshwater_source",
        "formula": LIFT_FORMULA,
        "roles": {
            "hydrosheds_dem": "m",
            "hydrorivers_vector": "vector_geometry",
            "hydrolakes_vector": "vector_geometry",
            "freshwater_distance_raster": "km",
            "freshwater_distance_provenance": "manifest",
        },
        "required_roles": (
            {"hydrosheds_dem"},
            {"hydrorivers_vector"},
            {"hydrolakes_vector"},
            {"freshwater_distance_raster"},
            {"freshwater_distance_provenance"},
        ),
    },
}

# These are checked after punctuation/case normalization.  Source roles are
# also a strict allow-list, while path checking prevents obvious relabeling of
# a forbidden audit/current-state layer as a permitted physical role.
FORBIDDEN_SOURCE_MARKERS = frozenset(
    {
        "occurrence",
        "currentproduction",
        "modernproduction",
        "productionmap",
        "productiondensity",
        "ycx",
        "res05ycx",
        "currentcropland",
        "croplandmask",
        "hyde",
        "historicalavailability",
        "historicalaccess",
        "historymask",
        "currentrgo",
        "rawmaterialplacement",
        "rgo",
        "price",
        "nativerange",
        "auditlayer",
    }
)
VALIDATION_STATUSES = frozenset({"pending", "partial", "validated"})
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AuxiliarySurfaceProvenanceError(ValueError):
    """Raised when an ancillary physical surface cannot be trusted."""


@dataclass(frozen=True)
class AuxiliarySource:
    path: Path
    role: str
    unit: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class AuxiliaryValidation:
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
            raise ValueError(
                "validated auxiliary surfaces require regions and evidence_ids"
            )


@dataclass(frozen=True)
class MaterializedAuxiliarySurface:
    raster_path: Path
    sidecar_path: Path
    kind: str
    output_unit: str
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
    dtype: str


def auxiliary_sidecar_path(raster_path: Path) -> Path:
    path = Path(raster_path)
    return path.with_suffix(path.suffix + ".json")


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


def manifest_fingerprint(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_description(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.exists():
        raise AuxiliarySurfaceProvenanceError(f"source does not exist: {path}")
    if path.is_file():
        return {
            "path": str(path),
            "path_kind": "file",
            "byte_size": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
    if not path.is_dir():
        raise AuxiliarySurfaceProvenanceError(
            f"source must be a regular file or directory: {path}"
        )
    digest = hashlib.sha256()
    total = 0
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise AuxiliarySurfaceProvenanceError(
            f"source directory contains no files: {path}"
        )
    for item in files:
        relative = item.relative_to(path).as_posix().encode("utf-8")
        size = item.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "big"))
        with item.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        total += size
    return {
        "path": str(path),
        "path_kind": "directory_tree",
        "byte_size": total,
        "file_count": len(files),
        "sha256": digest.hexdigest(),
    }


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _reject_forbidden_source_text(label: str, value: str) -> None:
    normalized = _normalized(value)
    if any(marker in normalized for marker in FORBIDDEN_SOURCE_MARKERS):
        raise AuxiliarySurfaceProvenanceError(
            f"forbidden canonical auxiliary {label}: {value!r}"
        )


def _evidence_ids(name: str, values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise AuxiliarySurfaceProvenanceError(
            f"{name} evidence_ids must be a sequence"
        )
    result = tuple(sorted({str(item).strip() for item in values}))
    if not result or any(not item for item in result):
        raise AuxiliarySurfaceProvenanceError(
            f"{name} requires nonempty evidence_ids"
        )
    return result


def _source_description(kind: str, source: AuxiliarySource) -> dict[str, Any]:
    contract = KIND_CONTRACT[kind]
    allowed = contract["roles"]
    role = source.role.strip().lower()
    _reject_forbidden_source_text("source role", role)
    _reject_forbidden_source_text("source path", str(source.path))
    if role not in allowed:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: unsupported source role {role!r}"
        )
    expected_unit = allowed[role]
    if source.unit != expected_unit:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}/{role}: source unit must be {expected_unit!r}"
        )
    evidence = _evidence_ids(f"{kind}/{role}", source.evidence_ids)
    result = _path_description(source.path)
    result.update(role=role, unit=source.unit, evidence_ids=list(evidence))
    return result


def _validate_role_set(kind: str, sources: Sequence[Mapping[str, Any]]) -> None:
    roles = [str(item.get("role") or "") for item in sources]
    if len(roles) != len(set(roles)):
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: each auxiliary source role may appear only once"
        )
    allowed = set(KIND_CONTRACT[kind]["roles"])
    if not set(roles) <= allowed:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: sidecar contains unsupported source roles"
        )
    for group in KIND_CONTRACT[kind]["required_roles"]:
        if not set(group) & set(roles):
            raise AuxiliarySurfaceProvenanceError(
                f"{kind}: missing required source role from {sorted(group)}"
            )


def _read_raster(path: Path) -> _Raster:
    try:
        with rasterio.open(path) as source:
            if source.count != 1 or source.crs is None:
                raise AuxiliarySurfaceProvenanceError(
                    f"{path}: expected a georeferenced single-band raster"
                )
            if source.dtypes[0] not in {"float32", "float64"}:
                raise AuxiliarySurfaceProvenanceError(
                    f"{path}: auxiliary raster must be floating point"
                )
            masked = source.read(1, masked=True)
            values = np.asarray(masked.filled(np.nan), dtype=np.float64)
            valid = ~np.ma.getmaskarray(masked) & np.isfinite(values)
            return _Raster(
                values=values,
                valid=valid,
                profile=source.profile.copy(),
                crs=source.crs,
                transform=source.transform,
                width=source.width,
                height=source.height,
                dtype=source.dtypes[0],
            )
    except rasterio.errors.RasterioError as exc:
        raise AuxiliarySurfaceProvenanceError(
            f"invalid auxiliary raster {path}: {exc}"
        ) from exc


def _assert_aligned(reference: _Raster, candidate: _Raster, path: Path) -> None:
    if (
        candidate.width != reference.width
        or candidate.height != reference.height
        or candidate.crs != reference.crs
        or candidate.transform != reference.transform
    ):
        raise AuxiliarySurfaceProvenanceError(
            f"auxiliary source grid is not aligned: {path}"
        )


def _write_raster(path: Path, values: np.ndarray, template: _Raster) -> None:
    profile = template.profile.copy()
    for key in ("blockxsize", "blockysize"):
        profile.pop(key, None)
    tiled = template.width >= 16 and template.height >= 16
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        compress="deflate",
        tiled=tiled,
    )
    if tiled:
        profile.update(
            blockxsize=min(256, max(16, (template.width // 16) * 16)),
            blockysize=min(256, max(16, (template.height // 16) * 16)),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    rendered = np.where(np.isfinite(values), values, OUTPUT_NODATA).astype(np.float32)
    try:
        with rasterio.open(temporary, "w", **profile) as destination:
            destination.write(rendered, 1)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _raster_description(path: Path, kind: str) -> dict[str, Any]:
    raster = _read_raster(path)
    if raster.dtype != "float32":
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: canonical auxiliary raster dtype must be float32"
        )
    if not np.any(raster.valid):
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: auxiliary raster has no observed cells"
        )
    if np.any(raster.values[raster.valid] < 0):
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: auxiliary raster contains negative observed values"
        )
    contract = KIND_CONTRACT[kind]
    return {
        "filename": path.name,
        "byte_size": path.stat().st_size,
        "sha256": _file_sha256(path),
        "unit": contract["unit"],
        "semantic": contract["semantic"],
        "width": raster.width,
        "height": raster.height,
        "crs": raster.crs.to_string(),
        "transform": list(raster.transform)[:6],
        "dtype": raster.dtype,
    }


def _validation_description(validation: AuxiliaryValidation) -> dict[str, Any]:
    return {
        "status": validation.status,
        "regions": sorted({str(item).strip() for item in validation.regions}),
        "evidence_ids": list(
            _evidence_ids("auxiliary validation", validation.evidence_ids)
        ),
        "notes": validation.notes,
    }


def _write_sidecar(
    raster_path: Path,
    *,
    kind: str,
    sources: Sequence[AuxiliarySource],
    parameters: Mapping[str, Any],
    evidence_ids: Iterable[str],
    validation: AuxiliaryValidation,
) -> MaterializedAuxiliarySurface:
    if kind not in AUXILIARY_KINDS:
        raise ValueError(f"unknown auxiliary kind {kind!r}")
    source_descriptions = [_source_description(kind, item) for item in sources]
    _validate_role_set(kind, source_descriptions)
    evidence = set(_evidence_ids(f"{kind} surface", evidence_ids))
    for source in source_descriptions:
        evidence.update(str(item) for item in source["evidence_ids"])
    evidence.update(validation.evidence_ids)
    output = _raster_description(raster_path, kind)
    body: dict[str, Any] = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "provider": PROVIDER,
        "kind": kind,
        "model_formula": KIND_CONTRACT[kind]["formula"],
        "output": output,
        "sources": sorted(source_descriptions, key=lambda item: item["role"]),
        "parameters": dict(parameters),
        "evidence_ids": sorted(evidence),
        "validation": _validation_description(validation),
    }
    body["manifest_fingerprint"] = manifest_fingerprint(body)
    destination = auxiliary_sidecar_path(raster_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_bytes(_canonical_json_bytes(body))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    validate_materialized_auxiliary_surface(
        raster_path,
        expected_kind=kind,
        expected_unit=KIND_CONTRACT[kind]["unit"],
        required_evidence_ids=evidence,
        verify_sources=True,
    )
    return MaterializedAuxiliarySurface(
        raster_path=raster_path,
        sidecar_path=destination,
        kind=kind,
        output_unit=KIND_CONTRACT[kind]["unit"],
        output_sha256=str(output["sha256"]),
    )


def materialize_gaez_slope_degrees(
    *,
    slope_class_path: Path,
    output_path: Path,
    class_representative_percent: Mapping[int, float],
    source_evidence_ids: Iterable[str],
    evidence_ids: Iterable[str],
    validation: AuxiliaryValidation,
    target_width: int = 4320,
    target_height: int = 2160,
    target_transform: Any | None = None,
    target_crs: str = "EPSG:4326",
) -> MaterializedAuxiliarySurface:
    """Convert GAEZ median slope classes to the canonical 5' degree grid.

    GAEZ publishes the physical AW3D30-derived source at 30 arc-seconds as
    ten ordinal percent-slope classes.  We aggregate those classes to the
    canonical 5 arc-minute grid by modal class, then apply the explicitly
    configured representative percent for each class and convert rise/run to
    degrees.  The open-ended final class therefore remains a visible modeling
    choice rather than an implicit library default.
    """

    expected_classes = set(range(1, 11))
    supplied_classes = {int(key) for key in class_representative_percent}
    if supplied_classes != expected_classes:
        raise ValueError("GAEZ slope conversion requires classes 1 through 10")
    representatives = np.zeros(11, dtype=np.float64)
    for key, raw_value in class_representative_percent.items():
        value = float(raw_value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("slope-class representative percents must be nonnegative")
        representatives[int(key)] = value
    if np.any(np.diff(representatives[1:]) <= 0):
        raise ValueError("slope-class representative percents must increase")

    target_width = int(target_width)
    target_height = int(target_height)
    if target_width <= 0 or target_height <= 0:
        raise ValueError("terrain-slope target dimensions must be positive")
    target_transform = target_transform or from_origin(
        -180.0, 90.0, 1.0 / 12.0, 1.0 / 12.0
    )
    modal_classes = np.zeros((target_height, target_width), dtype=np.uint8)
    slope_class_path = Path(slope_class_path)
    with rasterio.open(slope_class_path) as source:
        reproject(
            source=rasterio.band(source, 1),
            destination=modal_classes,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=target_transform,
            dst_crs=target_crs,
            dst_nodata=0,
            resampling=Resampling.mode,
        )
    invalid = (modal_classes < 1) | (modal_classes > 10)
    degrees = np.degrees(
        np.arctan(representatives[modal_classes] / 100.0)
    ).astype(np.float32)
    degrees[invalid] = OUTPUT_NODATA
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=target_width,
        height=target_height,
        count=1,
        dtype="float32",
        crs=target_crs,
        transform=target_transform,
        nodata=OUTPUT_NODATA,
        compress="LZW",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as destination:
        destination.write(degrees, 1)

    return _write_sidecar(
        output_path,
        kind=TERRAIN_SLOPE,
        sources=(
            AuxiliarySource(
                slope_class_path,
                "gaez_slope_class",
                "class",
                _evidence_ids("GAEZ slope class", source_evidence_ids),
            ),
        ),
        parameters={
            "aggregation": "modal_30_arc_second_class_to_5_arc_minute_cell",
            "class_representative_percent": {
                str(key): float(representatives[key]) for key in range(1, 11)
            },
            "target_grid": (
                f"{target_crs}_{target_width}x{target_height}_"
                f"{tuple(float(item) for item in target_transform)[:6]}"
            ),
        },
        evidence_ids=evidence_ids,
        validation=validation,
    )


def materialize_terrain_labor(
    *,
    slope_path: Path,
    output_path: Path,
    slope_evidence_ids: Iterable[str],
    evidence_ids: Iterable[str],
    validation: AuxiliaryValidation,
    free_slope_degrees: float,
    person_days_per_ha_per_degree: float,
    extraction_distance_path: Path | None = None,
    extraction_distance_evidence_ids: Iterable[str] = (),
    person_days_per_ha_per_extraction_km: float = 0.0,
) -> MaterializedAuxiliarySurface:
    """Build spatial terrain/manual-extraction labor in person-days/ha."""

    free_slope = float(free_slope_degrees)
    per_degree = float(person_days_per_ha_per_degree)
    per_km = float(person_days_per_ha_per_extraction_km)
    if not all(math.isfinite(item) and item >= 0 for item in (free_slope, per_degree, per_km)):
        raise ValueError("terrain-labor parameters must be finite and nonnegative")
    if free_slope > 90:
        raise ValueError("free_slope_degrees must not exceed 90")
    slope = _read_raster(Path(slope_path))
    if np.any(slope.valid & ((slope.values < 0) | (slope.values > 90))):
        raise AuxiliarySurfaceProvenanceError(
            "terrain slope must be within [0, 90] degrees"
        )
    values = np.full(slope.values.shape, np.nan, dtype=np.float64)
    valid = slope.valid.copy()
    extraction_applied = extraction_distance_path is not None
    sources = [
        AuxiliarySource(
            Path(slope_path),
            "terrain_slope_degrees",
            "degree",
            _evidence_ids("terrain slope", slope_evidence_ids),
        )
    ]
    extraction = np.zeros(slope.values.shape, dtype=np.float64)
    if extraction_distance_path is not None:
        distance = _read_raster(Path(extraction_distance_path))
        _assert_aligned(slope, distance, Path(extraction_distance_path))
        if np.any(distance.valid & (distance.values < 0)):
            raise AuxiliarySurfaceProvenanceError(
                "manual extraction distance must be nonnegative"
            )
        valid &= distance.valid
        extraction = distance.values
        sources.append(
            AuxiliarySource(
                Path(extraction_distance_path),
                "manual_extraction_distance_km",
                "km",
                _evidence_ids(
                    "manual extraction distance",
                    extraction_distance_evidence_ids,
                ),
            )
        )
    values[valid] = (
        np.maximum(slope.values[valid] - free_slope, 0.0) * per_degree
        + extraction[valid] * per_km
    )
    _write_raster(Path(output_path), values, slope)
    return _write_sidecar(
        Path(output_path),
        kind=TERRAIN_LABOR,
        sources=sources,
        parameters={
            "free_slope_degrees": free_slope,
            "person_days_per_ha_per_degree": per_degree,
            "person_days_per_ha_per_extraction_km": per_km,
            "extraction_distance_applied": extraction_applied,
        },
        evidence_ids=evidence_ids,
        validation=validation,
    )


def register_hydro_surface(
    raster_path: Path,
    *,
    kind: str,
    sources: Sequence[AuxiliarySource],
    evidence_ids: Iterable[str],
    validation: AuxiliaryValidation,
    parameters: Mapping[str, Any],
) -> MaterializedAuxiliarySurface:
    """Register an externally materialized HydroSHEDS distance/lift raster.

    The operation intentionally does not guess vector rasterization or nearest
    source semantics.  The reviewed job supplies the exact physical sources
    and algorithm parameters; this function fixes and verifies their hashes
    under the non-negotiable formula and role contract.
    """

    if kind not in {FRESHWATER_DISTANCE, FRESHWATER_LIFT}:
        raise ValueError("register_hydro_surface accepts distance or lift only")
    parameters = dict(parameters)
    parameters["registration_mode"] = "reviewed_external_materialization"
    if kind == FRESHWATER_LIFT:
        by_role = {source.role: source for source in sources}
        distance = by_role.get("freshwater_distance_raster")
        if distance is None:
            raise AuxiliarySurfaceProvenanceError(
                "freshwater lift requires freshwater_distance_raster source"
            )
        parameters["linked_distance_sha256"] = _file_sha256(distance.path)
    return _write_sidecar(
        Path(raster_path),
        kind=kind,
        sources=sources,
        parameters=parameters,
        evidence_ids=evidence_ids,
        validation=validation,
    )


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuxiliarySurfaceProvenanceError(
            f"cannot read auxiliary sidecar {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise AuxiliarySurfaceProvenanceError(
            "auxiliary sidecar must contain a JSON object"
        )
    return value


def _verify_source_description(
    kind: str,
    source: Mapping[str, Any],
    *,
    sidecar_path: Path,
) -> None:
    role = str(source.get("role") or "")
    _reject_forbidden_source_text("source role", role)
    if role not in KIND_CONTRACT[kind]["roles"]:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: unsupported sidecar source role {role!r}"
        )
    if source.get("unit") != KIND_CONTRACT[kind]["roles"][role]:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}/{role}: sidecar source unit is invalid"
        )
    _evidence_ids(f"{kind}/{role}", source.get("evidence_ids") or ())
    recorded_path = Path(str(source.get("path") or ""))
    if not recorded_path.is_absolute():
        recorded_path = sidecar_path.parent / recorded_path
    _reject_forbidden_source_text("source path", str(recorded_path))
    actual = _path_description(recorded_path)
    for key in ("path_kind", "byte_size", "sha256"):
        if source.get(key) != actual.get(key):
            raise AuxiliarySurfaceProvenanceError(
                f"{kind}/{role}: source {key} does not match sidecar"
            )
    if actual["path_kind"] == "directory_tree" and source.get("file_count") != actual.get("file_count"):
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}/{role}: source file_count does not match sidecar"
        )


def _validate_output(
    raster_path: Path,
    kind: str,
    output: Mapping[str, Any],
) -> None:
    contract = KIND_CONTRACT[kind]
    if output.get("filename") != raster_path.name:
        raise AuxiliarySurfaceProvenanceError(
            "auxiliary output filename does not match raster"
        )
    if output.get("unit") != contract["unit"]:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: output unit must be {contract['unit']!r}"
        )
    if output.get("semantic") != contract["semantic"]:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: output semantic does not match contract"
        )
    expected_hash = str(output.get("sha256") or "")
    if not HEX_SHA256.fullmatch(expected_hash) or _file_sha256(raster_path) != expected_hash:
        raise AuxiliarySurfaceProvenanceError(
            "auxiliary raster hash does not match sidecar"
        )
    actual = _raster_description(raster_path, kind)
    for key in ("byte_size", "width", "height", "crs", "transform", "dtype"):
        if output.get(key) != actual.get(key):
            raise AuxiliarySurfaceProvenanceError(
                f"auxiliary output {key} does not match raster"
            )


def _validate_parameters(
    kind: str,
    parameters: Mapping[str, Any],
    sources: Sequence[Mapping[str, Any]],
) -> None:
    if kind == TERRAIN_SLOPE:
        expected = {
            "aggregation",
            "class_representative_percent",
            "target_grid",
        }
        if set(parameters) != expected:
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope sidecar has an incomplete or unknown parameter set"
            )
        representatives = parameters["class_representative_percent"]
        if not isinstance(representatives, Mapping):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope class representatives must be a mapping"
            )
        try:
            normalized = {
                int(key): float(value) for key, value in representatives.items()
            }
        except (TypeError, ValueError) as exc:
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope class representatives must be numeric"
            ) from exc
        if set(normalized) != set(range(1, 11)):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope sidecar requires GAEZ classes 1 through 10"
            )
        values = [normalized[key] for key in range(1, 11)]
        if not all(math.isfinite(item) and item >= 0 for item in values):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope representative percents must be nonnegative"
            )
        if any(right <= left for left, right in zip(values, values[1:])):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope representative percents must increase"
            )
        if not str(parameters["aggregation"]).strip() or not str(
            parameters["target_grid"]
        ).strip():
            raise AuxiliarySurfaceProvenanceError(
                "terrain-slope aggregation and target grid must be explicit"
            )
        return

    if kind == TERRAIN_LABOR:
        expected = {
            "free_slope_degrees",
            "person_days_per_ha_per_degree",
            "person_days_per_ha_per_extraction_km",
            "extraction_distance_applied",
        }
        if set(parameters) != expected:
            raise AuxiliarySurfaceProvenanceError(
                "terrain-labor sidecar has an incomplete or unknown parameter set"
            )
        numeric = (
            float(parameters["free_slope_degrees"]),
            float(parameters["person_days_per_ha_per_degree"]),
            float(parameters["person_days_per_ha_per_extraction_km"]),
        )
        if not all(math.isfinite(item) and item >= 0 for item in numeric):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-labor parameters must be finite and nonnegative"
            )
        if numeric[0] > 90:
            raise AuxiliarySurfaceProvenanceError(
                "terrain-labor free slope must not exceed 90 degrees"
            )
        applied = parameters["extraction_distance_applied"]
        if not isinstance(applied, bool):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-labor extraction flag must be boolean"
            )
        roles = {str(item["role"]) for item in sources}
        if applied != ("manual_extraction_distance_km" in roles):
            raise AuxiliarySurfaceProvenanceError(
                "terrain-labor extraction flag does not match source roles"
            )
        return

    common = {
        "engine",
        "engine_version",
        "grid_specification",
        "registration_mode",
    }
    kind_specific = (
        {"earth_model", "freshwater_filter"}
        if kind == FRESHWATER_DISTANCE
        else {
            "elevation_datum",
            "nearest_source_selection",
            "linked_distance_sha256",
        }
    )
    required = common | kind_specific
    missing = required - set(parameters)
    if missing:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: missing algorithm parameters {sorted(missing)}"
        )
    if parameters.get("registration_mode") != "reviewed_external_materialization":
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: invalid registration mode"
        )
    for key in required - {"linked_distance_sha256"}:
        if not str(parameters.get(key) or "").strip():
            raise AuxiliarySurfaceProvenanceError(
                f"{kind}: algorithm parameter {key!r} must not be blank"
            )
    if kind == FRESHWATER_LIFT:
        by_role = {str(item["role"]): item for item in sources}
        recorded = str(parameters.get("linked_distance_sha256") or "")
        if (
            not HEX_SHA256.fullmatch(recorded)
            or recorded != by_role["freshwater_distance_raster"].get("sha256")
        ):
            raise AuxiliarySurfaceProvenanceError(
                "freshwater lift linked-distance hash does not match its source"
            )


def validate_materialized_auxiliary_surface(
    raster_path: Path,
    *,
    expected_kind: str,
    expected_unit: str,
    required_evidence_ids: Iterable[str] = (),
    verify_sources: bool = True,
    expected_linked_distance: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed ingestion boundary for terrain and Hydro access rasters."""

    raster_path = Path(raster_path)
    if expected_kind not in AUXILIARY_KINDS:
        raise AuxiliarySurfaceProvenanceError(
            f"unsupported expected auxiliary kind {expected_kind!r}"
        )
    if expected_unit != KIND_CONTRACT[expected_kind]["unit"]:
        raise AuxiliarySurfaceProvenanceError(
            f"{expected_kind}: caller must require exact unit "
            f"{KIND_CONTRACT[expected_kind]['unit']!r}"
        )
    if not raster_path.exists():
        raise AuxiliarySurfaceProvenanceError(
            f"auxiliary raster does not exist: {raster_path}"
        )
    provenance_path = auxiliary_sidecar_path(raster_path)
    if not provenance_path.exists():
        raise AuxiliarySurfaceProvenanceError(
            f"auxiliary provenance sidecar does not exist: {provenance_path}"
        )
    manifest = _json_object(provenance_path)
    if manifest.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise AuxiliarySurfaceProvenanceError(
            "unsupported auxiliary sidecar schema"
        )
    if manifest.get("model_version") != MODEL_VERSION:
        raise AuxiliarySurfaceProvenanceError(
            "unsupported auxiliary model version"
        )
    if manifest.get("provider") != PROVIDER:
        raise AuxiliarySurfaceProvenanceError("invalid auxiliary provider")
    kind = str(manifest.get("kind") or "")
    if kind != expected_kind:
        raise AuxiliarySurfaceProvenanceError(
            f"auxiliary kind mismatch: expected {expected_kind}, got {kind!r}"
        )
    if manifest.get("model_formula") != KIND_CONTRACT[kind]["formula"]:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: sidecar formula does not match fixed contract"
        )
    fingerprint = str(manifest.get("manifest_fingerprint") or "")
    body = dict(manifest)
    body.pop("manifest_fingerprint", None)
    if not HEX_SHA256.fullmatch(fingerprint) or manifest_fingerprint(body) != fingerprint:
        raise AuxiliarySurfaceProvenanceError(
            "auxiliary sidecar fingerprint does not match content"
        )
    evidence = set(_evidence_ids(f"{kind} sidecar", manifest.get("evidence_ids") or ()))
    required = set(str(item) for item in required_evidence_ids)
    if not required <= evidence:
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: required evidence ids are absent: {sorted(required - evidence)}"
        )
    validation = manifest.get("validation")
    if not isinstance(validation, Mapping):
        raise AuxiliarySurfaceProvenanceError(
            f"{kind}: validation record is missing"
        )
    AuxiliaryValidation(
        status=str(validation.get("status") or ""),
        regions=tuple(str(item) for item in validation.get("regions") or ()),
        evidence_ids=_evidence_ids(
            "auxiliary validation",
            validation.get("evidence_ids") or (),
        ),
        notes=str(validation.get("notes") or ""),
    )
    output = manifest.get("output")
    if not isinstance(output, Mapping):
        raise AuxiliarySurfaceProvenanceError("auxiliary output record is missing")
    _validate_output(raster_path, kind, output)
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not all(isinstance(item, Mapping) for item in sources):
        raise AuxiliarySurfaceProvenanceError("auxiliary sources must be a list")
    _validate_role_set(kind, sources)
    parameters = manifest.get("parameters")
    if not isinstance(parameters, Mapping):
        raise AuxiliarySurfaceProvenanceError(
            "auxiliary parameters must be a mapping"
        )
    _validate_parameters(kind, parameters, sources)
    if verify_sources:
        for source in sources:
            _verify_source_description(kind, source, sidecar_path=provenance_path)

    if kind == FRESHWATER_LIFT:
        by_role = {str(item["role"]): item for item in sources}
        distance_record = by_role["freshwater_distance_raster"]
        distance_path = Path(str(distance_record["path"]))
        provenance_record = by_role["freshwater_distance_provenance"]
        linked_sidecar = Path(str(provenance_record["path"]))
        if linked_sidecar.resolve() != auxiliary_sidecar_path(distance_path).resolve():
            raise AuxiliarySurfaceProvenanceError(
                "freshwater lift does not link the distance raster's own sidecar"
            )
        if expected_linked_distance is not None and distance_path.resolve() != Path(expected_linked_distance).resolve():
            raise AuxiliarySurfaceProvenanceError(
                "freshwater lift was derived from a different distance raster"
            )
        validate_materialized_auxiliary_surface(
            distance_path,
            expected_kind=FRESHWATER_DISTANCE,
            expected_unit="km",
            verify_sources=verify_sources,
        )
    return manifest


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_validation(raw: Mapping[str, Any]) -> AuxiliaryValidation:
    return AuxiliaryValidation(
        status=str(raw.get("status") or "pending"),
        regions=tuple(str(item) for item in raw.get("regions") or ()),
        evidence_ids=tuple(str(item) for item in raw.get("evidence_ids") or ()),
        notes=str(raw.get("notes") or ""),
    )


def _load_sources(
    root: Path,
    raw: Sequence[Mapping[str, Any]],
) -> tuple[AuxiliarySource, ...]:
    return tuple(
        AuxiliarySource(
            path=_resolve(root, str(item.get("path") or "")),
            role=str(item.get("role") or ""),
            unit=str(item.get("unit") or ""),
            evidence_ids=tuple(str(value) for value in item.get("evidence_ids") or ()),
        )
        for item in raw
    )


def run_config(
    path: Path,
    *,
    only: Iterable[str] | None = None,
    dry_run: bool = False,
) -> list[MaterializedAuxiliarySurface]:
    """Execute reviewed terrain-build and Hydro-registration jobs."""

    path = Path(path).resolve()
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if document.get("schema_version") != 1:
        raise ValueError("auxiliary surface config schema_version must be 1")
    root = path.parent.parent if path.parent.name == "config" else path.parent
    selected = {str(item) for item in only or ()}
    jobs = document.get("jobs") or []
    if not isinstance(jobs, list):
        raise ValueError("auxiliary surface jobs must be a list")
    results: list[MaterializedAuxiliarySurface] = []
    for raw in jobs:
        if not isinstance(raw, Mapping):
            raise ValueError("each auxiliary surface job must be a mapping")
        kind = str(raw.get("kind") or "")
        if kind not in AUXILIARY_KINDS:
            raise ValueError(f"unknown auxiliary surface kind {kind!r}")
        if selected and kind not in selected:
            continue
        identifier = str(raw.get("id") or kind)
        output = _resolve(root, str(raw.get("output") or ""))
        print(f"{identifier}: {kind} -> {output}")
        if dry_run:
            continue
        sources = _load_sources(root, raw.get("sources") or [])
        validation = _load_validation(raw.get("validation") or {})
        evidence_ids = tuple(str(item) for item in raw.get("evidence_ids") or ())
        parameters = dict(raw.get("parameters") or {})
        if kind == TERRAIN_SLOPE:
            by_role = {source.role: source for source in sources}
            slope_class = by_role.get("gaez_slope_class")
            if slope_class is None:
                raise ValueError(
                    f"{identifier}: terrain-slope job requires GAEZ slope class source"
                )
            representatives = parameters.get("class_representative_percent")
            if not isinstance(representatives, Mapping):
                raise ValueError(
                    f"{identifier}: terrain-slope job requires class representatives"
                )
            results.append(
                materialize_gaez_slope_degrees(
                    slope_class_path=slope_class.path,
                    output_path=output,
                    class_representative_percent={
                        int(key): float(value)
                        for key, value in representatives.items()
                    },
                    source_evidence_ids=slope_class.evidence_ids,
                    evidence_ids=evidence_ids,
                    validation=validation,
                )
            )
        elif kind == TERRAIN_LABOR:
            by_role = {source.role: source for source in sources}
            slope = by_role.get("terrain_slope_degrees")
            if slope is None:
                raise ValueError(f"{identifier}: terrain job requires slope source")
            extraction = by_role.get("manual_extraction_distance_km")
            results.append(
                materialize_terrain_labor(
                    slope_path=slope.path,
                    output_path=output,
                    slope_evidence_ids=slope.evidence_ids,
                    extraction_distance_path=(extraction.path if extraction else None),
                    extraction_distance_evidence_ids=(
                        extraction.evidence_ids if extraction else ()
                    ),
                    free_slope_degrees=float(parameters["free_slope_degrees"]),
                    person_days_per_ha_per_degree=float(
                        parameters["person_days_per_ha_per_degree"]
                    ),
                    person_days_per_ha_per_extraction_km=float(
                        parameters.get(
                            "person_days_per_ha_per_extraction_km",
                            0.0,
                        )
                    ),
                    evidence_ids=evidence_ids,
                    validation=validation,
                )
            )
        else:
            results.append(
                register_hydro_surface(
                    output,
                    kind=kind,
                    sources=sources,
                    evidence_ids=evidence_ids,
                    validation=validation,
                    parameters=parameters,
                )
            )
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build/register fail-closed physical auxiliary surfaces"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/auxiliary_surfaces.yaml"),
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=sorted(AUXILIARY_KINDS),
        help="run only this kind (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    run_config(args.config, only=args.only, dry_run=args.dry_run)


if __name__ == "__main__":  # pragma: no cover
    main()
