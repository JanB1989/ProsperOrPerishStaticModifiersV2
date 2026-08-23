"""Deterministic physical inputs for evidence-gated custom crop models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
import yaml


OUTPUT_NODATA = -9999.0
MODEL_VERSION = "environmental-input-materialization-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _profile(template: rasterio.DatasetReader) -> dict[str, Any]:
    profile = template.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    return profile


def _manifest(
    *,
    kind: str,
    output: Path,
    sources: list[Path],
    formula: str,
    parameters: Mapping[str, Any],
    evidence_ids: list[str],
) -> None:
    with rasterio.open(output) as raster:
        raster_description = {
            "path": output.resolve().as_posix(),
            "sha256": _sha256(output),
            "width": raster.width,
            "height": raster.height,
            "crs": raster.crs.to_string() if raster.crs else None,
            "transform": list(raster.transform)[:6],
            "dtype": raster.dtypes[0],
            "nodata": raster.nodata,
        }
    body = {
        "schema_version": 1,
        "model_version": MODEL_VERSION,
        "kind": kind,
        "formula": formula,
        "parameters": dict(parameters),
        "evidence_ids": sorted(set(evidence_ids)),
        "sources": [
            {"path": path.resolve().as_posix(), "sha256": _sha256(path)}
            for path in sources
        ],
        "output": raster_description,
    }
    fingerprint_payload = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    body["manifest_fingerprint"] = hashlib.sha256(fingerprint_payload).hexdigest()
    _write_json(output.with_suffix(output.suffix + ".json"), body)


def materialize_gaez_soil_response(
    *,
    source_path: Path,
    output_path: Path,
    class_midpoints: Mapping[int, float],
    evidence_ids: list[str],
    nodata_patches: list[Mapping[str, Any]] | None = None,
) -> None:
    """Aggregate aligned 30" GAEZ SQ0 classes to their 5' mean response."""

    classes = {int(key): float(value) for key, value in class_midpoints.items()}
    if set(classes) != set(range(1, 11)):
        raise ValueError("soil response requires GAEZ SQ0 classes 1 through 10")
    if any(not 0.0 <= value <= 1.0 for value in classes.values()):
        raise ValueError("soil response class midpoints must be within 0..1")
    source_path = Path(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_patches: list[dict[str, Any]] = []
    with rasterio.open(source_path) as source:
        if source.width % 10 or source.height % 10:
            raise ValueError("GAEZ SQ0 source must align by an exact 10x ratio")
        width, height = source.width // 10, source.height // 10
        transform = source.transform * source.transform.scale(10, 10)
        profile = source.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype="float32",
            nodata=OUTPUT_NODATA,
            transform=transform,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        lookup = np.full(14, np.nan, dtype=np.float32)
        for code, value in classes.items():
            lookup[code] = value
        lookup[0] = 0.0  # GAEZ global background/open ocean
        lookup[11] = 0.0  # permafrost: evaluated structural zero
        lookup[13] = 0.0  # water: evaluated structural zero
        temporary = output_path.with_name(output_path.name + ".tmp")
        try:
            with rasterio.open(temporary, "w", **profile) as destination:
                for output_row in range(height):
                    window = rasterio.windows.Window(0, output_row * 10, source.width, 10)
                    raw = source.read(1, window=window)
                    mapped = np.full(raw.shape, np.nan, dtype=np.float32)
                    valid = (
                        (raw >= 0)
                        & (raw < lookup.size)
                        & np.isfinite(lookup[np.clip(raw, 0, lookup.size - 1)])
                    )
                    mapped[valid] = lookup[raw[valid]]
                    reshaped = mapped.reshape(10, width, 10).transpose(1, 0, 2)
                    counts = np.sum(np.isfinite(reshaped), axis=(1, 2))
                    totals = np.nansum(reshaped, axis=(1, 2))
                    row = np.full(width, OUTPUT_NODATA, dtype=np.float32)
                    observed = counts > 0
                    row[observed] = totals[observed] / counts[observed]
                    destination.write(row[np.newaxis, :], 1, window=rasterio.windows.Window(0, output_row, width, 1))
            os.replace(temporary, output_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    if nodata_patches:
        with rasterio.open(output_path, "r+") as destination:
            rendered = destination.read(1)
            longitude = destination.transform.c + destination.transform.a * (
                np.arange(destination.width, dtype=np.float64) + 0.5
            )
            latitude = destination.transform.f + destination.transform.e * (
                np.arange(destination.height, dtype=np.float64) + 0.5
            )
            missing = rendered == OUTPUT_NODATA
            for patch in nodata_patches:
                bounds = [float(item) for item in patch["bounds"]]
                if len(bounds) != 4:
                    raise ValueError("soil nodata patch bounds must be west,south,east,north")
                west, south, east, north = bounds
                value = float(patch["value"])
                if not 0.0 <= value <= 1.0 or west >= east or south >= north:
                    raise ValueError("invalid soil nodata patch")
                inside = (
                    ((latitude >= south) & (latitude <= north))[:, np.newaxis]
                    & ((longitude >= west) & (longitude <= east))[np.newaxis, :]
                )
                rendered[inside & missing] = value
                normalized_patches.append(
                    {
                        "id": str(patch["id"]),
                        "bounds": bounds,
                        "value": value,
                        "source_url": str(patch["source_url"]),
                    }
                )
            destination.write(rendered, 1)
    _manifest(
        kind="gaez_hwsd_low_input_soil_response",
        output=output_path,
        sources=[source_path],
        formula="mean(class_midpoint(SQ0.LIM)) over aligned 10x10 source cells",
        parameters={
            "class_midpoints": {str(k): classes[k] for k in sorted(classes)},
            "structural_zero_classes": {
                "0": "global_background_open_ocean",
                "11": "permafrost",
                "13": "water",
            },
            "nodata_classes": {"12": "not_evaluated"},
            "reviewed_nodata_patches": normalized_patches,
        },
        evidence_ids=evidence_ids,
    )


def materialize_effective_precipitation(
    *, source_path: Path, output_path: Path, evidence_ids: list[str]
) -> None:
    """Apply the FAO monthly effective-rainfall rule to uniform monthly P."""

    source_path = Path(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_path) as source:
        values = source.read(1, masked=True).astype(np.float64)
        annual = np.asarray(values.filled(np.nan))
        monthly = annual / 12.0
        effective_monthly = np.where(
            monthly > 75.0,
            0.8 * monthly - 25.0,
            0.6 * monthly - 10.0,
        )
        effective = np.maximum(effective_monthly, 0.0) * 12.0
        effective[~np.isfinite(annual)] = OUTPUT_NODATA
        temporary = output_path.with_name(output_path.name + ".tmp")
        try:
            with rasterio.open(temporary, "w", **_profile(source)) as destination:
                destination.write(effective.astype(np.float32), 1)
            os.replace(temporary, output_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    _manifest(
        kind="annual_effective_precipitation",
        output=output_path,
        sources=[source_path],
        formula="12*max((0.8*P_month-25 if P_month>75 else 0.6*P_month-10),0)",
        parameters={"monthly_distribution_assumption": "uniform_annual_total_divided_by_12"},
        evidence_ids=evidence_ids,
    )


def materialize_constant_from_template(
    *, template_path: Path, output_path: Path, value: float, evidence_ids: list[str]
) -> None:
    template_path = Path(template_path)
    output_path = Path(output_path)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("constant environmental input must be finite and positive")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(template_path) as source:
        observed = ~np.ma.getmaskarray(source.read(1, masked=True))
        rendered = np.where(observed, value, OUTPUT_NODATA).astype(np.float32)
        temporary = output_path.with_name(output_path.name + ".tmp")
        try:
            with rasterio.open(temporary, "w", **_profile(source)) as destination:
                destination.write(rendered, 1)
            os.replace(temporary, output_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    _manifest(
        kind="constant_physical_requirement",
        output=output_path,
        sources=[template_path],
        formula="constant_on_observed_template_cells",
        parameters={"value": float(value)},
        evidence_ids=evidence_ids,
    )


def materialize_climate_gapfill(
    *,
    source_path: Path,
    output_path: Path,
    patches: list[Mapping[str, Any]],
    evidence_ids: list[str],
) -> None:
    """Fill reviewed, bounded source-nodata climate gaps without altering observations."""

    source_path = Path(source_path)
    output_path = Path(output_path)
    if not patches:
        raise ValueError("climate gapfill requires at least one reviewed patch")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized: list[dict[str, Any]] = []
    with rasterio.open(source_path) as source:
        values = source.read(1, masked=True).astype(np.float64)
        rendered = np.asarray(values.filled(np.nan))
        affine = source.transform
        longitude = affine.c + affine.a * (
            np.arange(source.width, dtype=np.float64) + 0.5
        )
        latitude = affine.f + affine.e * (
            np.arange(source.height, dtype=np.float64) + 0.5
        )
        for patch in patches:
            bounds = [float(item) for item in patch["bounds"]]
            if len(bounds) != 4:
                raise ValueError("climate gapfill bounds must be west,south,east,north")
            west, south, east, north = bounds
            value = float(patch["value"])
            if not np.isfinite(value) or west >= east or south >= north:
                raise ValueError("invalid climate gapfill patch")
            inside = (
                ((latitude >= south) & (latitude <= north))[:, np.newaxis]
                & ((longitude >= west) & (longitude <= east))[np.newaxis, :]
            )
            rendered[inside & ~np.isfinite(rendered)] = value
            normalized.append(
                {
                    "id": str(patch["id"]),
                    "bounds": bounds,
                    "value": value,
                    "period": str(patch["period"]),
                    "source_url": str(patch["source_url"]),
                }
            )
        rendered[~np.isfinite(rendered)] = OUTPUT_NODATA
        temporary = output_path.with_name(output_path.name + ".tmp")
        try:
            with rasterio.open(temporary, "w", **_profile(source)) as destination:
                destination.write(rendered.astype(np.float32), 1)
            os.replace(temporary, output_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    _manifest(
        kind="reviewed_climate_gapfill",
        output=output_path,
        sources=[source_path],
        formula="source observations unchanged; fill nodata only inside reviewed geographic bounds",
        parameters={"patches": normalized},
        evidence_ids=evidence_ids,
    )


def run_config(config_path: Path, *, only: str | None = None, dry_run: bool = False) -> None:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if raw.get("schema_version") != 1:
        raise ValueError("environmental input config schema_version must be 1")
    root = config_path.resolve().parent.parent
    seen: set[str] = set()
    for job in raw.get("jobs") or []:
        job_id = str(job.get("id") or "")
        if not job_id or job_id in seen:
            raise ValueError("environmental input job ids must be nonempty and unique")
        seen.add(job_id)
        if only is not None and job_id != only:
            continue
        kind = str(job.get("kind") or "")
        source = root / str(job["source"])
        output = root / str(job["output"])
        print(f"{job_id}: {kind} -> {output}")
        if dry_run:
            continue
        evidence_ids = [str(item) for item in job.get("evidence_ids") or []]
        if kind == "gaez_soil_response":
            materialize_gaez_soil_response(
                source_path=source,
                output_path=output,
                class_midpoints=job["parameters"]["class_midpoints"],
                evidence_ids=evidence_ids,
                nodata_patches=list(job["parameters"].get("nodata_patches") or []),
            )
        elif kind == "effective_precipitation":
            materialize_effective_precipitation(
                source_path=source, output_path=output, evidence_ids=evidence_ids
            )
        elif kind == "constant":
            materialize_constant_from_template(
                template_path=source,
                output_path=output,
                value=float(job["parameters"]["value"]),
                evidence_ids=evidence_ids,
            )
        elif kind == "climate_gapfill":
            materialize_climate_gapfill(
                source_path=source,
                output_path=output,
                patches=list(job["parameters"]["patches"]),
                evidence_ids=evidence_ids,
            )
        else:
            raise ValueError(f"{job_id}: unsupported environmental input kind {kind!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="materialize-environmental-inputs")
    parser.add_argument("--config", type=Path, default=Path("config/environmental_inputs.yaml"))
    parser.add_argument("--only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    run_config(args.config, only=args.only, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
