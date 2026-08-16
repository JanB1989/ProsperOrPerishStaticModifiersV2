from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from popsm.gaez import GaezConfig, download_objects, repo_root, resolve_objects
from popsm.pfy import PfyConfig, default_config_path, run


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
    for config in PfyConfig.load(config_path, root, crops_path=crops_path):
        run(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
