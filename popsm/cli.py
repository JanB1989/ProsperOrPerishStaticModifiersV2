from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from popsm.availability import build_region_raster, default_availability_dir
from popsm.farmed_goods import export_all_locations, run_goods
from popsm.eu5_map import Eu5MapConfig, collect_pfy_rasters, default_config_path as eu5_map_config_path, run as run_eu5_map
from popsm.gaez import GaezConfig, download_objects, repo_root, resolve_objects
from popsm.hyde import (
    HydeConfig,
    default_config_path as hyde_config_path,
    download_objects as download_hyde_objects,
    http_client as hyde_http_client,
    resolve_objects as resolve_hyde_objects,
)
from popsm.hyde_maps import (
    HydeMapsConfig,
    default_config_path as hyde_maps_config_path,
    run as run_hyde_maps,
)
from popsm.location_stats import (
    DEFAULT_GROUP,
    default_location_raster,
    default_source_raster,
    format_source_table,
    format_stats_table,
    location_source_stats,
    location_stats,
)
from popsm.pfy import PfyConfig, default_config_path, run, water_management_list


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="setup-gaez",
        description=(
            "Download GAEZ v5 rasters into data/input_data/gaez, "
            "keeping FAO's DATA/GAEZ-V5 folder layout."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: config/gaez.yaml next to pyproject.toml)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Override gaez_root from the config",
    )
    parser.add_argument(
        "--only",
        default=None,
        metavar="DATASET",
        help="Download a single dataset id from the config (see config/gaez.yaml)",
    )
    parser.add_argument(
        "--crop",
        action="append",
        default=[],
        metavar="CODE",
        help="Only these RES05 crop codes (repeatable, e.g. COT or RCW)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files and sizes without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if a complete local copy exists",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = args.config or (root / "config" / "gaez.yaml")
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")

    config = GaezConfig.load(config_path, root)
    if args.root is not None:
        config.gaez_root = args.root if args.root.is_absolute() else root / args.root

    datasets = config.selected(args.only)
    timeout = httpx.Timeout(60.0, read=None)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        objects = resolve_objects(client, config, datasets)
        if args.crop:
            crop_codes = {str(value).upper() for value in args.crop}
            objects = [
                obj
                for obj in objects
                if len(obj.parts) >= 7 and obj.parts[5].upper() in crop_codes
            ]
        if not objects:
            raise SystemExit("No GAEZ objects matched the current config.")
        download_objects(
            client,
            config,
            objects,
            force=args.force,
            dry_run=args.dry_run,
        )


def build_hyde_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="setup-hyde",
        description=(
            "Download HYDE 3.5 yearly NetCDF files into data/input_data/hyde "
            "(cropland, grazing, irrigation, and population stacks)."
        ),
    )


def main_hyde(argv: list[str] | None = None) -> None:
    parser = build_hyde_parser()
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: config/hyde.yaml next to pyproject.toml)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Override hyde_root from the config",
    )
    parser.add_argument(
        "--only",
        default=None,
        metavar="DATASET",
        help="Dataset id or filename from config/hyde.yaml (e.g. land-use, cropland.nc)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files and sizes without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if a complete local copy exists",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = args.config or hyde_config_path(root)
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")

    config = HydeConfig.load(config_path, root)
    if args.root is not None:
        config.hyde_root = args.root if args.root.is_absolute() else root / args.root

    datasets = config.selected(args.only)
    with hyde_http_client() as client:
        try:
            objects = resolve_hyde_objects(client, config, datasets)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        if not objects:
            raise SystemExit("No HYDE files matched the current config.")
        try:
            download_hyde_objects(
                client,
                config,
                objects,
                force=args.force,
                dry_run=args.dry_run,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc


def build_hyde_maps_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="compute-hyde",
        description=(
            "Slice HYDE 3.5 yearly NetCDF stacks into GeoTIFFs for selected years "
            "and maps (nearest HYDE time step, Viridis QML)."
        ),
    )


def main_hyde_maps(argv: list[str] | None = None) -> None:
    parser = build_hyde_maps_parser()
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: config/hyde_maps.yaml next to pyproject.toml)",
    )
    parser.add_argument(
        "--year",
        action="append",
        dest="years",
        type=int,
        metavar="YEAR",
        help="Only these years (repeatable). Default: the years list in the config.",
    )
    parser.add_argument(
        "--map",
        action="append",
        dest="maps",
        metavar="LAYER",
        help="Only these HYDE layers (repeatable), e.g. cropland or cropland.nc",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List output GeoTIFFs without writing",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = args.config or hyde_maps_config_path(root)
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")

    config = HydeMapsConfig.load(config_path, root)
    run_hyde_maps(
        config,
        dry_run=args.dry_run,
        years=args.years,
        maps=args.maps,
    )


def build_pfy_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="compute-pfy",
        description=(
            "Build People Fed Yearly rasters from GAEZ RES05-YCX attainable yields. "
            "Default aggregation is CADI's harvested-area mix; argmax remains a setting."
        ),
    )


def main_pfy(argv: list[str] | None = None) -> None:
    parser = build_pfy_parser()
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: config/pfy.yaml next to pyproject.toml)",
    )
    parser.add_argument(
        "--crops",
        type=Path,
        default=None,
        help="Override crops YAML path from the config",
    )
    parser.add_argument(
        "--water",
        action="append",
        dest="waters",
        metavar="CODE",
        help="Only these GAEZ water×input codes (repeatable). Must be listed in the config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching crop rasters without writing outputs",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = args.config or default_config_path()
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")

    crops_path = args.crops
    if crops_path is not None and not crops_path.is_absolute():
        crops_path = root / crops_path
    config = PfyConfig.load(config_path, root, crops_path=crops_path)
    waters = water_management_list(args.waters) if args.waters else None
    run(config, dry_run=args.dry_run, waters=waters)


def build_eu5_map_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="map-to-eu5",
        description=(
            "Warp geographic GeoTIFFs onto the EU5 locations.png grid and write "
            "a QGIS project that overlays them on the game map."
        ),
    )


def main_eu5_map(argv: list[str] | None = None) -> None:
    parser = build_eu5_map_parser()
    parser.add_argument(
        "rasters",
        nargs="*",
        type=Path,
        help="GeoTIFFs or folders of GeoTIFFs to warp onto the EU5 map",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: config/eu5_map.yaml next to pyproject.toml)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Downscale the map grid (1.0 = native locations.png pixels)",
    )
    parser.add_argument(
        "--pfy",
        action="store_true",
        help="Also warp People Fed Yearly rasters from config/pfy.yaml",
    )
    parser.add_argument(
        "--no-basemap",
        action="store_true",
        help="Skip writing the georeferenced locations.png GeoTIFF",
    )
    parser.add_argument(
        "--no-project",
        action="store_true",
        help="Skip writing the QGIS .qgs project",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing warped rasters and the basemap",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned outputs without writing",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = args.config or eu5_map_config_path(root)
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")
    config = Eu5MapConfig.load(config_path, root)
    if args.scale is not None:
        config.scale = args.scale

    rasters: list[Path] = []
    for item in args.rasters:
        path = item if item.is_absolute() else root / item
        if path.is_dir():
            rasters.extend(sorted(path.glob("*.tif")))
        else:
            rasters.append(path)
    if args.pfy:
        rasters.extend(collect_pfy_rasters(root))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in rasters:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)

    result = run_eu5_map(
        config,
        unique,
        write_base=not args.no_basemap,
        write_project=not args.no_project,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(
        f"EU5 map {result['width']}x{result['height']}  scale={result['scale']}  "
        f"output={result['output_dir']}"
    )
    for path in result["planned"]:
        print(f"  {path}")


def build_trade_good_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="compute-trade-good",
        description=(
            "Build canonical farmed-good labor-output efficiency from GAEZ "
            "RES05-YXX or researched custom yield providers."
        ),
    )


def main_trade_good(argv: list[str] | None = None) -> None:
    parser = build_trade_good_parser()
    parser.add_argument(
        "goods",
        nargs="+",
        help="EU5 farmed-good names, or 'all' for all 25 goods",
    )
    parser.add_argument(
        "--water",
        action="append",
        dest="regimes",
        metavar="CODE",
        help="Only these low-input regimes (LRLM/LILM; repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching crop rasters without writing outputs",
    )
    parser.add_argument(
        "--calibrate-normalizers",
        action="store_true",
        help=(
            "Explicitly replace this run's log-Q05/Q95 anchors after complete "
            "physical inputs have been validated"
        ),
    )
    parser.add_argument(
        "--pilot-normalizers",
        action="store_true",
        help=(
            "Compute provisional per-good anchors for an incomplete pilot "
            "without changing the tracked accepted-anchor registry"
        ),
    )
    parser.add_argument(
        "--provider",
        action="append",
        dest="pilot_providers",
        metavar="NAME",
        help=(
            "Restrict an explicitly incomplete pilot to these yield providers "
            "(for example gaez_yxx); requires --pilot-normalizers unless dry-run"
        ),
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Do not build the combined all-location tables after an all-good run",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    if "all" in args.goods:
        if args.goods != ["all"]:
            raise SystemExit("Use 'all' by itself, not together with named goods")
        from popsm.location_exports import FARMED_GOODS

        goods = list(FARMED_GOODS)
    else:
        goods = args.goods
    regimes = water_management_list(args.regimes) if args.regimes else None
    invalid_regimes = sorted(set(regimes or ()) - {"LRLM", "LILM"})
    if invalid_regimes:
        raise SystemExit(
            "Canonical farmed-good jobs accept only LRLM/LILM; rejected: "
            + ", ".join(invalid_regimes)
        )
    if args.dry_run and args.calibrate_normalizers:
        raise SystemExit("--calibrate-normalizers cannot be combined with --dry-run")
    if args.dry_run and args.pilot_normalizers:
        raise SystemExit("--pilot-normalizers cannot be combined with --dry-run")
    if args.calibrate_normalizers and args.pilot_normalizers:
        raise SystemExit(
            "--calibrate-normalizers and --pilot-normalizers are mutually exclusive"
        )
    run_goods(
        goods,
        root=root,
        regimes=regimes,
        dry_run=args.dry_run,
        calibrate_normalizers=args.calibrate_normalizers,
        pilot_normalizers=args.pilot_normalizers,
        pilot_providers=args.pilot_providers,
        export=not args.no_export,
    )


def build_location_efficiency_export_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="export-location-efficiency",
        description=(
            "Validate and combine the 25 per-good location tables into import-ready "
            "wide CSV/Parquet, long diagnostics, and a deterministic manifest."
        ),
    )


def main_location_efficiency_export(argv: list[str] | None = None) -> None:
    parser = build_location_efficiency_export_parser()
    parser.parse_args(argv)
    for path in export_all_locations(repo_root()):
        print(f"wrote {path}")


def build_availability_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="build-availability-regions",
        description=(
            "Rasterize Natural Earth 50m countries onto the GAEZ 5′ grid "
            "and write config/availability/regions.tif."
        ),
    )


def build_pfy_stats_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="pfy-stats",
        description=(
            "Print stats of a location-painted PFY raster, grouped by a "
            "labeling-baseline column (default: macro_region). "
            "With --sources, print each region's share of calories by crop group."
        ),
    )


def main_pfy_stats(argv: list[str] | None = None) -> None:
    parser = build_pfy_stats_parser()
    parser.add_argument(
        "raster",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "Painted location GeoTIFF (default: population_capacity.tif), or "
            "source_kcal GeoTIFF when --sources is set"
        ),
    )
    parser.add_argument(
        "--by",
        default=DEFAULT_GROUP,
        metavar="COLUMN",
        help="Parquet column to group by (default: macro_region)",
    )
    parser.add_argument(
        "--sources",
        action="store_true",
        help=(
            "Share of PFY calories by crop group after 1337 availability and "
            "reassign, grouped like the default table"
        ),
    )
    parser.add_argument(
        "--min-share",
        type=float,
        default=0.0,
        metavar="PCT",
        help="With --sources, fold sources below this percent of ALL calories into other",
    )
    parser.add_argument(
        "--locations",
        type=Path,
        default=None,
        help="locations.png (default: from config/eu5_map.yaml)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Ownable-location parquet (default: labeling_baseline in config/eu5_map.yaml)",
    )
    parser.add_argument(
        "--map-config",
        type=Path,
        default=None,
        help="EU5 map YAML (default: config/eu5_map.yaml)",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    raster = args.raster
    if raster is not None and not raster.is_absolute():
        raster = root / raster
    if raster is None:
        raster = default_source_raster(root) if args.sources else default_location_raster(root)
    if not raster.exists():
        hint = "run compute-pfy first"
        raise SystemExit(f"raster not found: {raster} ({hint})")

    from popsm.pfy import DAYS_PER_YEAR, PfyConfig, default_config_path as pfy_config_path

    if args.locations is not None and args.baseline is not None and not args.sources:
        locations_png = args.locations if args.locations.is_absolute() else root / args.locations
        baseline = args.baseline if args.baseline.is_absolute() else root / args.baseline
        scale = 1.0
        transform = None
    else:
        map_path = args.map_config or eu5_map_config_path(root)
        if map_path is not None and not map_path.is_absolute():
            map_path = root / map_path
        if not map_path.exists():
            raise SystemExit(f"EU5 map config not found: {map_path}")
        config = Eu5MapConfig.load(map_path, root)
        locations_png = args.locations or config.locations_png
        if args.locations is not None and not locations_png.is_absolute():
            locations_png = root / args.locations
        baseline = args.baseline or config.labeling_baseline
        if args.baseline is not None and not baseline.is_absolute():
            baseline = root / args.baseline
        scale = config.scale
        transform = config.transform

    if not locations_png.exists():
        raise SystemExit(f"EU5 locations.png not found: {locations_png}")
    if not baseline.exists():
        raise SystemExit(f"labeling baseline not found: {baseline}")

    try:
        if args.sources:
            if transform is None:
                raise SystemExit("--sources needs config/eu5_map.yaml (map transform)")
            table = location_source_stats(
                raster,
                baseline=baseline,
                locations_png=locations_png,
                transform=transform,
                by=args.by,
                min_share=args.min_share,
            )
            pfy = PfyConfig.load(pfy_config_path(), root)
            denom = float(pfy.kcal_per_person_per_day) * DAYS_PER_YEAR
            print(format_source_table(table, by=args.by, denom=denom), end="")
        else:
            table = location_stats(
                raster,
                baseline=baseline,
                locations_png=locations_png,
                by=args.by,
                scale=scale,
            )
            print(format_stats_table(table, by=args.by), end="")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main_availability_regions(argv: list[str] | None = None) -> None:
    parser = build_availability_parser()
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GeoTIFF (default: config/availability/regions.tif)",
    )
    args = parser.parse_args(argv)
    root = repo_root()
    dest = args.output or (default_availability_dir(root) / "regions.tif")
    if dest.exists() and not dest.is_file():
        raise SystemExit(f"Not a file: {dest}")
    path = build_region_raster(dest)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
