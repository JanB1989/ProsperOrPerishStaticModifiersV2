from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from popsm.availability import build_region_raster, default_availability_dir
from popsm.eu5_map import Eu5MapConfig, collect_pfy_rasters, default_config_path as eu5_map_config_path, run as run_eu5_map
from popsm.gaez import GaezConfig, download_objects, repo_root, resolve_objects
from popsm.pfy import PfyConfig, default_config_path, run, water_management_list
from popsm.trade_goods import load_climate, load_crop_config, run as run_trade_good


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
        if not objects:
            raise SystemExit("No GAEZ objects matched the current config.")
        download_objects(
            client,
            config,
            objects,
            force=args.force,
            dry_run=args.dry_run,
        )


def build_pfy_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="compute-pfy",
        description=(
            "Build calorie-optimal People Fed Yearly rasters from GAEZ RES05-YCX "
            "attainable yields (max crop per cell, not CADI's harvested-area mix)."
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
            "Build per-good attainable-yield GeoTIFFs from GAEZ RES05-YCX "
            "using config/trade_goods/crops/{good}.yaml."
        ),
    )


def main_trade_good(argv: list[str] | None = None) -> None:
    parser = build_trade_good_parser()
    parser.add_argument(
        "goods",
        nargs="+",
        help="EU5 trade good names from config/trade_goods/crops/",
    )
    parser.add_argument(
        "--water",
        action="append",
        dest="waters",
        metavar="CODE",
        help="Only these GAEZ water×input codes (repeatable). Must be listed on the good.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching crop rasters without writing outputs",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    climate = load_climate(root)
    configs = [load_crop_config(name, root) for name in args.goods]
    waters = water_management_list(args.waters) if args.waters else None
    for config in configs:
        run_trade_good(config, climate, dry_run=args.dry_run, waters=waters)


def build_availability_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="build-availability-regions",
        description=(
            "Rasterize Natural Earth 50m countries onto the GAEZ 5′ grid "
            "and write config/availability/regions.tif."
        ),
    )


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
