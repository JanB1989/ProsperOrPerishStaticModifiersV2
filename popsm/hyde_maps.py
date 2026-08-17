from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
import yaml

from popsm.availability import GAEZ_CRS, GAEZ_HEIGHT, GAEZ_TRANSFORM, GAEZ_WIDTH
from popsm.gaez import repo_root, resolve_path
from popsm.hyde import HydeConfig
from popsm.pfy import write_viridis_qml

HYDE_FILL = np.float32(-9999.0)
DAYS_PER_YEAR = 365
TIME_VALUES_TAG = "NETCDF_DIM_time_VALUES"
COUNT_LAYERS = frozenset({"population", "rural_population", "urban_population"})
DENSITY_LAYERS = frozenset({"population_density"})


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
        )


def default_config_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / "config" / "hyde_maps.yaml"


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
) -> list[Path]:
    slices = plan_slices(config, years=years, maps=maps)
    _print_plan(config, slices)
    if dry_run:
        return [item.output for item in slices]
    config.output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for item in slices:
        written.append(_write_slice(item))
        print(f"  wrote {item.output.name}", flush=True)
    print(f"wrote {len(written)} GeoTIFFs to {config.output_dir}")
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
