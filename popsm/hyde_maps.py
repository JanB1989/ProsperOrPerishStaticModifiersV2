from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
import yaml

from popsm.availability import GAEZ_CRS, GAEZ_HEIGHT, GAEZ_TRANSFORM, GAEZ_WIDTH
from popsm.gaez import repo_root, resolve_path
from popsm.hyde import HydeConfig
from popsm.pfy import (
    PER_MODES,
    STATISTICS,
    STEP_KINDS,
    PipelineStep,
    _pipeline_choice,
    _wrap_qgis_qml,
    write_viridis_qml,
)

HYDE_FILL = np.float32(-9999.0)
DAYS_PER_YEAR = 365
TIME_VALUES_TAG = "NETCDF_DIM_time_VALUES"
COUNT_LAYERS = frozenset({"population", "rural_population", "urban_population"})
DENSITY_LAYERS = frozenset({"population_density"})
HYDE_STEP_KINDS = STEP_KINDS | {"location_argmax"}
# Exclusive land-use classes for location_argmax. Do not mix a parent with its
# children (grazing_land with pasture/rangeland, cropland with irrigation splits).
LAND_PARENTS: dict[str, frozenset[str]] = {
    "grazing_land": frozenset({"pasture", "rangeland"}),
    "cropland": frozenset(
        {
            "total_irrigated",
            "total_rainfed",
            "total_rice",
            "irrigated_rice",
            "rainfed_rice",
            "irrigated_not_rice",
            "rainfed_not_rice",
        }
    ),
    "total_irrigated": frozenset({"irrigated_rice", "irrigated_not_rice"}),
    "total_rainfed": frozenset({"rainfed_rice", "rainfed_not_rice"}),
    "total_rice": frozenset({"irrigated_rice", "rainfed_rice"}),
}
LAND_CLASS_LABELS: dict[str, str] = {
    "cropland": "Cropland",
    "pasture": "Pasture",
    "rangeland": "Rangeland",
    "urban_area": "Urban",
    "grazing_land": "Grazing land",
    "total_irrigated": "Irrigated cropland",
    "total_rainfed": "Rain-fed cropland",
    "total_rice": "Rice",
    "irrigated_rice": "Irrigated rice",
    "rainfed_rice": "Rain-fed rice",
    "irrigated_not_rice": "Irrigated (not rice)",
    "rainfed_not_rice": "Rain-fed (not rice)",
}
LAND_CLASS_COLORS: dict[str, str] = {
    "cropland": "#e1c233",
    "pasture": "#3d9e54",
    "rangeland": "#c4a36a",
    "urban_area": "#6e6e6e",
    "grazing_land": "#8fbc8f",
    "total_irrigated": "#3b6ea5",
    "total_rainfed": "#e1c233",
    "total_rice": "#5b8c5a",
    "irrigated_rice": "#2e6b9e",
    "rainfed_rice": "#7eb36a",
    "irrigated_not_rice": "#5b8fb9",
    "rainfed_not_rice": "#d4a017",
}


@dataclass(frozen=True)
class HydeSlice:
    stem: str
    requested_year: int
    hyde_year: int
    band: int
    source: Path
    output: Path


@dataclass
class HydeMapsConfig:
    hyde_root: Path
    output_dir: Path
    years: list[int]
    maps: list[str]
    steps: tuple[PipelineStep, ...] = ()

    @classmethod
    def load(cls, path: Path, root: Path) -> HydeMapsConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        years = _parse_years(raw.get("years"))
        download_path = resolve_path(
            root, raw.get("download_config", "config/hyde.yaml")
        )
        maps = [_map_stem(item) for item in raw.get("maps") or []]
        if not maps:
            if not download_path.exists():
                raise SystemExit(f"HYDE download config not found: {download_path}")
            download = HydeConfig.load(download_path, root)
            maps = [_map_stem(name) for name in download.iter_filenames()]
        if not maps:
            raise SystemExit(f"{path} has no maps and {download_path} lists none")
        return cls(
            hyde_root=resolve_path(root, raw.get("hyde_root", "data/input_data/hyde")),
            output_dir=resolve_path(
                root, raw.get("output_dir", "data/output_data/hyde_3_5")
            ),
            years=years,
            maps=maps,
            steps=load_hyde_steps(path, raw.get("steps") or []),
        )


def default_config_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / "config" / "hyde_maps.yaml"


def load_hyde_steps(path: Path, raw: Any) -> tuple[PipelineStep, ...]:
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{path}: steps must be a list")
    steps: list[PipelineStep] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: steps[{index}] must be a mapping")
        kind = _pipeline_choice(
            path, f"steps[{index}].kind", item.get("kind"), HYDE_STEP_KINDS
        )
        default_statistic = "overlap" if kind == "location_argmax" else "sum"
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
        default_output = (
            "dominant_land_locations_{year}.tif"
            if kind == "location_argmax"
            else "population_locations_{year}.tif"
        )
        output = str(item.get("output") or default_output).strip()
        if not output:
            raise ValueError(f"{path}: steps[{index}].output must not be empty")
        inputs = _step_inputs(path, index, kind, item)
        source = inputs[0] if kind == "location_argmax" else _step_input(item)
        steps.append(
            PipelineStep(
                kind=kind,
                input=source,
                output=output,
                statistic=statistic,
                per=per,
                unit=str(item.get("unit") or "").strip(),
                title=str(item.get("title") or "").strip(),
                inputs=inputs,
            )
        )
    return tuple(steps)


def _step_input(item: Mapping[str, Any]) -> str:
    source = str(item.get("input") or "first").strip()
    if not source:
        raise ValueError("step input must not be empty")
    if source.lower() == "first":
        return "first"
    return _map_stem(source)


def _step_inputs(path: Path, index: int, kind: str, item: Mapping[str, Any]) -> tuple[str, ...]:
    if kind != "location_argmax":
        return ()
    raw = item.get("inputs")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: steps[{index}].inputs must be a non-empty list")
    stems = tuple(_map_stem(value) for value in raw)
    if len(set(stems)) != len(stems):
        raise ValueError(f"{path}: steps[{index}].inputs has duplicates")
    clash = overlapping_land_parents(stems)
    if clash:
        parent, child = clash
        raise ValueError(
            f"{path}: steps[{index}].inputs mixes {parent} with subset {child}; "
            "use the exclusive subsets only"
        )
    return stems


def overlapping_land_parents(stems: Sequence[str]) -> tuple[str, str] | None:
    """Return (parent, child) if a parent class is listed with one of its subsets."""

    present = set(stems)
    for parent, children in LAND_PARENTS.items():
        if parent not in present:
            continue
        for child in children:
            if child in present:
                return parent, child
    return None


def land_class_argmax(values: np.ndarray) -> np.ndarray:
    """Class ids 1..n for the column with the largest area; 0 if all non-positive.

    ``values`` is ``(n_locations, n_classes)``. Ties go to the first class.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"land class table must be 2-D, got {array.shape}")
    finite = np.where(np.isfinite(array), array, 0.0)
    winner = finite.argmax(axis=1).astype(np.int16) + 1
    winner[finite.max(axis=1) <= 0] = 0
    return winner


def step_output_path(output_dir: Path, template: str, year: int) -> Path:
    token = year_token(year)
    name = str(template).strip() or "population_locations_{year}.tif"
    if "{year}" in name:
        name = name.replace("{year}", token)
    else:
        path = Path(name)
        suffix = path.suffix or ".tif"
        name = f"{path.stem}_{token}{suffix}"
    return output_dir / name


def year_from_days(days: int) -> int:
    """Convert HYDE 365-day days-since-1-5-1 to an astronomical year."""
    return 1 + int(days) // DAYS_PER_YEAR


def hyde_years_from_tags(tags: Mapping[str, Any]) -> list[int]:
    raw = str(tags.get(TIME_VALUES_TAG) or "").strip()
    if not raw:
        raise ValueError(f"NetCDF tags missing {TIME_VALUES_TAG}")
    text = raw.strip("{}[]")
    days = [int(float(part.strip())) for part in text.split(",") if part.strip()]
    if not days:
        raise ValueError(f"{TIME_VALUES_TAG} is empty")
    return [year_from_days(value) for value in days]


def closest_year(requested: int, years: Sequence[int]) -> int:
    if not years:
        raise ValueError("HYDE time axis is empty")
    return min(years, key=lambda year: (abs(year - requested), year))


def year_token(year: int) -> str:
    if year < 0:
        return f"{abs(year)}bce"
    return str(year)


def format_year_label(year: int) -> str:
    if year < 0:
        return f"{abs(year)} BCE"
    if year == 0:
        return "year 0"
    return f"{year} CE"


def layer_unit(stem: str) -> str:
    if stem in DENSITY_LAYERS:
        return "people/km²"
    if stem in COUNT_LAYERS:
        return "people"
    return "km²"


def layer_title(stem: str) -> str:
    return stem.replace("_", " ")


def output_name(stem: str, requested_year: int) -> str:
    return f"{stem}_{year_token(requested_year)}.tif"


def sanitize_band(data: np.ndarray, nodata: float | None = None) -> np.ndarray:
    out = np.array(data, dtype=np.float32, copy=True)
    invalid = ~np.isfinite(out)
    invalid |= out == HYDE_FILL
    if nodata is not None and np.isfinite(nodata):
        invalid |= out == np.float32(nodata)
    out[invalid] = np.nan
    return out


def read_hyde_years(path: Path) -> list[int]:
    with rasterio.open(path) as src:
        years = hyde_years_from_tags(src.tags())
        if len(years) != src.count:
            raise ValueError(
                f"{path.name}: time axis has {len(years)} steps but {src.count} bands"
            )
        return years


def resolve_maps(
    configured: Sequence[str], selected: Sequence[str] | None
) -> list[str]:
    if not selected:
        return list(configured)
    known = {_map_stem(name) for name in configured}
    maps: list[str] = []
    for item in selected:
        stem = _map_stem(item)
        if stem not in known:
            raise SystemExit(
                f"Unknown HYDE map {item!r}. Configured: {', '.join(configured)}"
            )
        if stem not in maps:
            maps.append(stem)
    return maps


def plan_slices(
    config: HydeMapsConfig,
    *,
    years: Sequence[int] | None = None,
    maps: Sequence[str] | None = None,
) -> list[HydeSlice]:
    years = list(years) if years is not None else list(config.years)
    maps = resolve_maps(config.maps, maps)
    if not years:
        raise SystemExit("No years selected (set years in config/hyde_maps.yaml)")
    sample = _require_source(config.hyde_root, maps[0])
    axis = read_hyde_years(sample)
    slices: list[HydeSlice] = []
    for requested in years:
        hyde_year = closest_year(int(requested), axis)
        band = axis.index(hyde_year) + 1
        for stem in maps:
            source = _require_source(config.hyde_root, stem)
            slices.append(
                HydeSlice(
                    stem=stem,
                    requested_year=int(requested),
                    hyde_year=hyde_year,
                    band=band,
                    source=source,
                    output=config.output_dir / output_name(stem, int(requested)),
                )
            )
    return slices


def run(
    config: HydeMapsConfig,
    *,
    dry_run: bool = False,
    years: Sequence[int] | None = None,
    maps: Sequence[str] | None = None,
    eu5_map: Any = None,
) -> list[Path]:
    slices = plan_slices(config, years=years, maps=maps)
    _print_plan(config, slices)
    written: list[Path] = []
    if dry_run:
        written.extend(item.output for item in slices)
    else:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        for item in slices:
            written.append(_write_slice(item))
            print(f"  wrote {item.output.name}", flush=True)
        print(f"wrote {len(written)} GeoTIFFs to {config.output_dir}")
    requested_years = list(years) if years is not None else list(config.years)
    written.extend(
        _run_steps(
            config,
            years=requested_years,
            dry_run=dry_run,
            eu5_map=eu5_map,
        )
    )
    return written


def _write_slice(item: HydeSlice) -> Path:
    with rasterio.open(item.source) as src:
        if src.count < item.band:
            raise SystemExit(
                f"{item.source.name} has {src.count} bands; need band {item.band}"
            )
        data = sanitize_band(src.read(item.band), src.nodata)
        if data.shape != (GAEZ_HEIGHT, GAEZ_WIDTH):
            raise SystemExit(
                f"{item.source.name} is {data.shape[1]}×{data.shape[0]}, "
                f"expected {GAEZ_WIDTH}×{GAEZ_HEIGHT}"
            )
    title = (
        f"{layer_title(item.stem)} {item.requested_year} "
        f"(HYDE {format_year_label(item.hyde_year)})"
    )
    unit = layer_unit(item.stem)
    profile = _output_profile()
    with rasterio.open(item.output, "w", **profile) as dest:
        dest.write(data, 1)
        dest.set_band_description(1, title)
        dest.update_tags(
            requested_year=str(item.requested_year),
            hyde_year=str(item.hyde_year),
            hyde_band=str(item.band),
            hyde_source=item.source.name,
            units=unit,
        )
    write_viridis_qml(item.output, data, unit=unit, title=title)
    return item.output


def _output_profile() -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "height": GAEZ_HEIGHT,
        "width": GAEZ_WIDTH,
        "crs": GAEZ_CRS,
        "transform": GAEZ_TRANSFORM,
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }


def _print_plan(config: HydeMapsConfig, slices: Sequence[HydeSlice]) -> None:
    print(f"HYDE maps -> {config.output_dir}")
    current: int | None = None
    for item in slices:
        if item.requested_year != current:
            current = item.requested_year
            print(
                f"  {item.requested_year} -> {format_year_label(item.hyde_year)} "
                f"(band {item.band})"
            )
        print(f"    {item.output.name}  {layer_unit(item.stem)}")


def _run_steps(
    config: HydeMapsConfig,
    *,
    years: Sequence[int],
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
    if not config.steps:
        return written
    loaded_map = eu5_map
    ids = None
    ownable = None
    for requested in years:
        for step in config.steps:
            dest = step_output_path(config.output_dir, step.output, int(requested))
            if step.kind == "location_argmax":
                print(
                    f"hyde  step {step.kind}  inputs={', '.join(step.inputs)}  "
                    f"statistic={step.statistic}"
                )
                print(f"  output: {dest}")
                if dry_run:
                    written.append(dest)
                    continue
                if loaded_map is None:
                    root = repo_root()
                    path = eu5_map_config_path(root)
                    if not path.exists():
                        raise SystemExit(f"EU5 map config not found: {path}")
                    loaded_map = Eu5MapConfig.load(path, root)
                if ids is None:
                    if not loaded_map.locations_png.exists():
                        raise SystemExit(
                            f"EU5 locations.png not found: {loaded_map.locations_png}"
                        )
                    if not loaded_map.labeling_baseline.exists():
                        raise SystemExit(
                            f"labeling baseline not found: {loaded_map.labeling_baseline}"
                        )
                    ids = location_ids(loaded_map.locations_png, scale=1.0)
                    ownable = ownable_location_colors(loaded_map.labeling_baseline)
                written.extend(
                    _run_location_argmax(
                        config,
                        step,
                        int(requested),
                        ids=ids,
                        ownable=ownable,
                        loaded_map=loaded_map,
                    )
                )
                continue
            stem = _step_stem(config, step)
            source = config.output_dir / output_name(stem, int(requested))
            print(
                f"hyde  step {step.kind}  input={source.name}  "
                f"statistic={step.statistic}  per={step.per}"
            )
            print(f"  output: {dest}")
            if dry_run:
                written.append(dest)
                continue
            if not source.exists():
                raise SystemExit(
                    f"step {step.kind} missing input {source} (run compute-hyde first)"
                )
            if step.kind not in {"location_mean", "location_sum"}:
                raise SystemExit(f"unknown step {step.kind}")
            if loaded_map is None:
                root = repo_root()
                path = eu5_map_config_path(root)
                if not path.exists():
                    raise SystemExit(f"EU5 map config not found: {path}")
                loaded_map = Eu5MapConfig.load(path, root)
            if not loaded_map.locations_png.exists():
                raise SystemExit(
                    f"EU5 locations.png not found: {loaded_map.locations_png}"
                )
            if not loaded_map.labeling_baseline.exists():
                raise SystemExit(
                    f"labeling baseline not found: {loaded_map.labeling_baseline}"
                )
            if ids is None:
                ids = location_ids(loaded_map.locations_png, scale=1.0)
                ownable = ownable_location_colors(loaded_map.labeling_baseline)
            mapping_path = config.output_dir / GAEZ_CELL_MAPPING_NAME
            overlap = step.statistic == "overlap"
            unmapped_path = (
                config.output_dir / UNMAPPED_GAEZ_LAND_NAME if overlap else None
            )
            audit_path = (
                config.output_dir / UNMAPPED_GAEZ_LAND_AUDIT if overlap else None
            )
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
            title = _step_title(step, source, int(requested))
            unit = step.unit or layer_unit(stem)
            write_map_raster(dest, painted, description=title)
            write_viridis_qml(dest, painted, unit=unit, title=title)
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
                    f"{audit['unmapped_land_with_value']} with value>0, "
                    f"lost={float(audit['unmapped_value_sum']):.4g}"
                )
            if unmapped_path is not None and unmapped_path.exists():
                written.append(unmapped_path)
                print(f"  wrote {unmapped_path}")
    return written


def _run_location_argmax(
    config: HydeMapsConfig,
    step: PipelineStep,
    requested: int,
    *,
    ids: np.ndarray,
    ownable: np.ndarray,
    loaded_map: Any,
) -> list[Path]:
    from popsm.eu5_map import (
        _read_source_band,
        allocate_stack_to_locations,
        source_cells_for_map,
        write_map_raster,
    )
    from popsm.location_stats import painted_location_values

    stems = list(step.inputs)
    paths = [config.output_dir / output_name(stem, requested) for stem in stems]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(
            "location_argmax missing inputs (run compute-hyde first):\n  "
            + "\n  ".join(missing)
        )
    dest = step_output_path(config.output_dir, step.output, requested)
    bands = [_read_source_band(path) for path in paths]
    src_rows, src_cols = source_cells_for_map(
        paths[0], loaded_map.transform, ids.shape[1], ids.shape[0]
    )
    allocated = allocate_stack_to_locations(
        ids,
        src_rows,
        src_cols,
        np.stack(bands, axis=0),
        ownable_ids=ownable,
    )
    id_max = int(ids.max()) if ids.size else 0
    table = np.zeros((id_max + 1, len(stems)), dtype=np.float64)
    if allocated.height:
        color_ids = allocated["color_id"].to_numpy()
        index = allocated["source_index"].to_numpy().astype(np.int64)
        values = allocated["value"].to_numpy()
        table[color_ids, index] = values
    winners = land_class_argmax(table)
    lookup = np.full(id_max + 1, np.nan, dtype=np.float32)
    allowed = np.asarray(ownable, dtype=np.uint32)
    allowed = allowed[(allowed > 0) & (allowed <= id_max)]
    lookup[allowed] = winners[allowed].astype(np.float32)
    painted = lookup[ids]
    title = _step_title(step, paths[0], requested)
    write_map_raster(dest, painted, description=title)
    write_land_class_qml(dest, stems, painted)
    loc = painted_location_values(ids, painted)
    print(f"  wrote {dest}")
    _print_land_class_counts(loc, stems)
    return [dest]


def _print_land_class_counts(locations: Any, stems: Sequence[str]) -> None:
    total = int(locations.height)
    if total == 0:
        print("  no ownable locations painted")
        return
    values = locations["value"].to_numpy()
    for class_id, stem in enumerate(stems, start=1):
        n = int((values == class_id).sum())
        label = LAND_CLASS_LABELS.get(stem, stem)
        print(f"  {label:22} {n:6d}  ({100.0 * n / total:5.1f}%)")
    empty = int((values == 0).sum())
    print(f"  {'No HYDE land':22} {empty:6d}  ({100.0 * empty / total:5.1f}%)")


def write_land_class_qml(
    tif_path: Path,
    stems: Sequence[str],
    data: np.ndarray | None = None,
) -> Path:
    """Paletted QGIS style for dominant-land class ids (1..n; 0 = none)."""

    shares: dict[int, float] = {}
    if data is not None:
        valid = np.asarray(data, dtype=np.float64)
        finite = valid[np.isfinite(valid)]
        if finite.size:
            ids, counts = np.unique(finite.astype(np.int32), return_counts=True)
            total = float(counts.sum())
            shares = {
                int(class_id): 100.0 * float(count) / total
                for class_id, count in zip(ids, counts)
            }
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
    none_label = "No HYDE land"
    if 0 in shares:
        none_label = f"{none_label}  {shares[0]:.1f}%"
    ET.SubElement(
        palette,
        "paletteEntry",
        {
            "value": "0",
            "color": "#f0ead8",
            "label": none_label,
            "alpha": "255",
        },
    )
    for class_id, stem in enumerate(stems, start=1):
        label = LAND_CLASS_LABELS.get(stem, stem.replace("_", " ").title())
        if class_id in shares:
            label = f"{label}  {shares[class_id]:.1f}%"
        ET.SubElement(
            palette,
            "paletteEntry",
            {
                "value": str(class_id),
                "color": LAND_CLASS_COLORS.get(stem, "#7f7f7f"),
                "label": label,
                "alpha": "255",
            },
        )
    qml_path = tif_path.with_suffix(".qml")
    qml_path.write_text(_wrap_qgis_qml(renderer), encoding="utf-8")
    return qml_path


def _step_stem(config: HydeMapsConfig, step: PipelineStep) -> str:
    if step.input == "first":
        if not config.maps:
            raise SystemExit("steps need a maps list")
        return config.maps[0]
    if step.input not in config.maps:
        raise SystemExit(
            f"step input {step.input!r} is not in {', '.join(config.maps)}"
        )
    return step.input


def _step_title(step: PipelineStep, source: Path, requested_year: int) -> str:
    hyde_year = None
    if source.exists():
        with rasterio.open(source) as src:
            raw = src.tags().get("hyde_year")
            if raw:
                try:
                    hyde_year = int(raw)
                except ValueError:
                    hyde_year = None
    if step.title:
        title = f"{step.title} {requested_year}"
    else:
        title = f"EU5 location {step.statistic} {requested_year}"
    if hyde_year is not None:
        title = f"{title} (HYDE {format_year_label(hyde_year)})"
    return title


def _require_source(hyde_root: Path, stem: str) -> Path:
    path = hyde_root / f"{stem}.nc"
    if not path.exists():
        raise SystemExit(f"HYDE NetCDF not found: {path} (run setup-hyde)")
    return path


def _map_stem(value: str) -> str:
    name = Path(str(value).strip()).name
    if name.lower().endswith(".nc"):
        name = name[: -len(".nc")]
    if not name:
        raise SystemExit(f"Invalid HYDE map name: {value!r}")
    return name


def _parse_years(raw: Any) -> list[int]:
    if raw is None:
        raise SystemExit("config/hyde_maps.yaml needs a years list")
    if isinstance(raw, (int, float, str)):
        raw = [raw]
    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
        raise SystemExit("years must be a list of integers")
    years: list[int] = []
    for item in raw:
        try:
            year = int(item)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid HYDE year {item!r}") from exc
        if year not in years:
            years.append(year)
    if not years:
        raise SystemExit("config/hyde_maps.yaml years list is empty")
    return years
