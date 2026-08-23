"""Materialize reviewed MOD17 and FAO GEZ inputs on the canonical 5' grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from pyogrio.raw import read as read_vector
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from shapely import from_wkb
import yaml
from scipy.ndimage import distance_transform_edt

NODATA = -9999.0


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, values: np.ndarray, template: rasterio.DatasetReader) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = template.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA,
                   compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with rasterio.open(temporary, "w", **profile) as target:
            target.write(np.where(np.isfinite(values), values, NODATA).astype("float32"), 1)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _sidecar(path: Path, *, kind: str, sources: list[Path], evidence_ids: list[str], parameters: Mapping[str, Any]) -> None:
    body = {
        "schema_version": 1,
        "kind": kind,
        "formula": "area-weighted average reprojection" if kind == "mod17_npp_resampled" else "FAO GEZ class-to-component response lookup",
        "sources": [{"path": item.resolve().as_posix(), "sha256": _hash(item)} for item in sources],
        "evidence_ids": sorted(set(evidence_ids)),
        "parameters": dict(parameters),
        "output": {"path": path.resolve().as_posix(), "sha256": _hash(path)},
    }
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    body["manifest_fingerprint"] = hashlib.sha256(payload.encode()).hexdigest()
    sidecar = path.with_suffix(path.suffix + ".json")
    temporary = sidecar.with_name(sidecar.name + ".tmp")
    temporary.write_text(json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(temporary, sidecar)


def zone_response(code: str, values: Mapping[str, float], default: float) -> float:
    result = float(values.get(str(code), default))
    if not 0 <= result <= 1:
        raise ValueError("forest-zone responses must be within 0..1")
    return result


def materialize(config_path: Path) -> list[Path]:
    root = config_path.resolve().parent.parent
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if raw.get("schema_version") != 1:
        raise ValueError("lumber input schema_version must be 1")
    resolve = lambda value: root / str(value)
    template_path = resolve(raw["template"])
    land_mask_path = resolve(raw["land_mask"])
    outputs: list[Path] = []
    npp = raw["annual_npp"]
    with rasterio.open(template_path) as template:
        zones = raw["forest_zones"]
        zone_source_path = resolve(zones["source"])
        metadata, _, geometries, fields = read_vector(zone_source_path)
        field_names = list(metadata["fields"])
        field_index = field_names.index(str(zones["field"]))
        numeric_index = field_names.index("gez_code")
        codes = fields[field_index]
        numeric_codes = fields[numeric_index]
        parsed = from_wkb(geometries)
        zone_grid = rasterize(
            [(geometry, float(code)) for geometry, code in zip(parsed, numeric_codes, strict=True)],
            out_shape=(template.height, template.width),
            transform=template.transform,
            fill=-1.0,
            dtype="float32",
            all_touched=False,
        )
        with rasterio.open(land_mask_path) as land_source:
            if land_source.shape != template.shape or land_source.transform != template.transform:
                raise ValueError("lumber land mask must align with the canonical template")
            land = ~np.ma.getmaskarray(land_source.read(1, masked=True))
        unclassified_land = land & (zone_grid < 0)
        if np.any(unclassified_land):
            _, nearest = distance_transform_edt(zone_grid < 0, return_indices=True)
            zone_grid[unclassified_land] = zone_grid[
                nearest[0][unclassified_land], nearest[1][unclassified_land]
            ]
        numeric_to_abbrev = {
            float(number): str(abbrev)
            for number, abbrev in zip(numeric_codes, codes, strict=True)
        }
        for year in npp["years"]:
            name = str(npp["filename_template"]).format(year=int(year))
            npp_source_path = resolve(npp["source_dir"]) / name
            output_path = resolve(npp["output_dir"]) / name
            with rasterio.open(npp_source_path) as source:
                destination = np.full((template.height, template.width), np.nan, dtype="float32")
                reproject(
                    source=rasterio.band(source, 1), destination=destination,
                    src_transform=source.transform, src_crs=source.crs,
                    src_nodata=source.nodata, dst_transform=template.transform,
                    dst_crs=template.crs, dst_nodata=np.nan,
                    resampling=Resampling.average,
                )
            filled_cells = 0
            # MOD17 omits some small islands at its native grid.  Fill only
            # such gaps from that year's median within the same FAO GEZ class;
            # no production, land-use, or occurrence layer participates.
            for code in np.unique(zone_grid):
                if code < 0 or code == 90:
                    continue
                observed = destination[(zone_grid == code) & np.isfinite(destination)]
                missing = (zone_grid == code) & ~np.isfinite(destination)
                if observed.size and np.any(missing):
                    destination[missing] = float(np.median(observed))
                    filled_cells += int(np.count_nonzero(missing))
            _write(output_path, destination, template)
            _sidecar(output_path, kind="mod17_npp_resampled", sources=[npp_source_path, zone_source_path],
                     evidence_ids=[*npp["evidence_ids"], *zones["evidence_ids"]],
                     parameters={"year": int(year), "target_grid": "GAEZ-v5-5-arc-minute", "small_island_gapfill": "same-year FAO GEZ median", "filled_cells": filled_cells})
            outputs.append(output_path)

        for response in zones["responses"]:
            default = float(response.get("default", 0.0))
            mapping = {str(key): float(value) for key, value in response["values"].items()}
            shapes = [(geometry, zone_response(str(code), mapping, default)) for geometry, code in zip(parsed, codes, strict=True)]
            # Pixels outside FAO GEZ polygons are ocean or unresolved
            # sub-pixel islands at this grid and are structural zero unless
            # the reviewed climate land mask assigns the nearest GEZ below.
            values = rasterize(shapes, out_shape=(template.height, template.width), transform=template.transform,
                               fill=np.nan, dtype="float32", all_touched=False)
            for numeric, abbreviation in numeric_to_abbrev.items():
                missing_land = land & ~np.isfinite(values) & (zone_grid == numeric)
                values[missing_land] = zone_response(abbreviation, mapping, default)
            values[~np.isfinite(values)] = 0.0
            output_path = resolve(response["output"])
            _write(output_path, values, template)
            _sidecar(output_path, kind="fao_forest_zone_response", sources=[zone_source_path, land_mask_path],
                     evidence_ids=list(zones["evidence_ids"]), parameters={"component": response["id"], "default": default, "responses": mapping, "small_island_gapfill": "nearest FAO GEZ class on reviewed climate land cells; residual outside-GEZ pixels are structural zero", "filled_cells": int(np.count_nonzero(unclassified_land))})
            outputs.append(output_path)
    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/lumber_inputs.yaml"))
    args = parser.parse_args(argv)
    for output in materialize(args.config):
        print(output)


if __name__ == "__main__":
    main()
