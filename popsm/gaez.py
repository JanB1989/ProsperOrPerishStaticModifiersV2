from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import httpx
import yaml
from tqdm import tqdm

GCS_LIST_URL = "https://storage.googleapis.com/storage/v1/b/{bucket}/o"
GCS_OBJECT_URL = "https://storage.googleapis.com/{bucket}/{object_name}"


@dataclass(frozen=True)
class GcsObject:
    name: str
    size: int

    @property
    def filename(self) -> str:
        return Path(self.name).name

    @property
    def parts(self) -> list[str]:
        return self.filename.split(".")

    @property
    def extension(self) -> str:
        return self.parts[-1].lower() if self.parts else ""


@dataclass
class Dataset:
    id: str
    enabled: bool = True
    kind: str = "mapset"
    prefix: str | None = None
    objects: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    filters: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], default_extensions: list[str]) -> Dataset:
        filters = {
            key: [str(value) for value in values]
            for key, values in (raw.get("filters") or {}).items()
        }
        return cls(
            id=str(raw["id"]),
            enabled=bool(raw.get("enabled", True)),
            kind=str(raw.get("kind", "mapset")),
            prefix=raw.get("prefix"),
            objects=[str(item) for item in raw.get("objects") or []],
            extensions=[
                str(item).lower()
                for item in (raw.get("extensions") or default_extensions)
            ],
            filters=filters,
        )


@dataclass
class GaezConfig:
    bucket: str
    data_root: Path
    gaez_root: Path
    extensions: list[str]
    datasets: list[Dataset]

    @classmethod
    def load(cls, path: Path, repo_root: Path) -> GaezConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        extensions = [str(item).lower() for item in raw.get("extensions") or ["tif"]]
        return cls(
            bucket=str(raw["bucket"]),
            data_root=_resolve_path(repo_root, raw.get("data_root", "data")),
            gaez_root=_resolve_path(
                repo_root, raw.get("gaez_root", "data/input_data/gaez")
            ),
            extensions=extensions,
            datasets=[
                Dataset.from_mapping(item, extensions) for item in raw.get("datasets") or []
            ],
        )

    def selected(self, only: str | None) -> list[Dataset]:
        datasets = [dataset for dataset in self.datasets if dataset.enabled]
        if only is None:
            return datasets
        match = [dataset for dataset in datasets if dataset.id == only]
        if not match:
            known = ", ".join(dataset.id for dataset in self.datasets) or "(none)"
            raise SystemExit(f"Unknown dataset {only!r}. Configured ids: {known}")
        return match


def repo_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd()


def ensure_project_dirs(config: GaezConfig) -> None:
    (config.data_root / "input_data" / "gaez").mkdir(parents=True, exist_ok=True)
    (config.data_root / "output_data").mkdir(parents=True, exist_ok=True)
    config.gaez_root.mkdir(parents=True, exist_ok=True)


def list_prefix(client: httpx.Client, bucket: str, prefix: str) -> list[GcsObject]:
    objects: list[GcsObject] = []
    page_token: str | None = None
    while True:
        params: dict[str, str | int] = {
            "prefix": prefix,
            "maxResults": 1000,
            "fields": "nextPageToken,items(name,size)",
        }
        if page_token:
            params["pageToken"] = page_token
        response = client.get(
            GCS_LIST_URL.format(bucket=bucket),
            params=params,
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("items") or []:
            name = str(item["name"])
            if name.endswith("/"):
                continue
            objects.append(GcsObject(name=name, size=int(item.get("size", 0))))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return objects


def stat_object(client: httpx.Client, bucket: str, name: str) -> GcsObject:
    encoded = quote(name, safe="")
    response = client.get(
        f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded}",
        params={"fields": "name,size"},
    )
    response.raise_for_status()
    payload = response.json()
    return GcsObject(name=str(payload["name"]), size=int(payload.get("size", 0)))


def matches_dataset(obj: GcsObject, dataset: Dataset) -> bool:
    if obj.extension not in dataset.extensions:
        return False
    if dataset.kind == "objects":
        return obj.name in set(dataset.objects)

    parts = obj.parts
    if len(parts) < 3 or parts[0] != "GAEZ-V5":
        return False

    allowed = {
        field: {value.upper() for value in values}
        for field, values in dataset.filters.items()
        if values
    }
    if not allowed:
        return True

    if _looks_like_res05(parts):
        actual = {
            "time_periods": parts[2],
            "climate_models": parts[3],
            "scenarios": parts[4],
            "crops": parts[5],
            "water_management": parts[6],
        }
        return _allowed_match(actual, allowed)

    if _looks_like_res06(parts):
        actual = {
            "crops": parts[2],
            "water_supply": parts[3],
        }
        return _allowed_match(actual, allowed)

    tokens = {part.upper() for part in parts[1:-1]}
    return all(values <= tokens for values in allowed.values())


def resolve_objects(
    client: httpx.Client, config: GaezConfig, datasets: Iterable[Dataset]
) -> list[GcsObject]:
    resolved: list[GcsObject] = []
    seen: set[str] = set()
    for dataset in datasets:
        if dataset.kind == "objects":
            candidates = [stat_object(client, config.bucket, name) for name in dataset.objects]
        elif dataset.kind == "mapset":
            if not dataset.prefix:
                raise SystemExit(f"Dataset {dataset.id!r} is kind=mapset but has no prefix")
            candidates = list_prefix(
                client, config.bucket, _listing_prefix(dataset)
            )
        else:
            raise SystemExit(f"Dataset {dataset.id!r} has unknown kind {dataset.kind!r}")

        for obj in candidates:
            if obj.name in seen or not matches_dataset(obj, dataset):
                continue
            seen.add(obj.name)
            resolved.append(obj)
    return resolved


def download_objects(
    client: httpx.Client,
    config: GaezConfig,
    objects: list[GcsObject],
    *,
    force: bool,
    dry_run: bool,
) -> None:
    ensure_project_dirs(config)
    total_bytes = sum(obj.size for obj in objects)
    print(f"{len(objects)} file(s), {_format_bytes(total_bytes)}")
    if dry_run:
        for obj in objects:
            print(f"  {obj.name}  ({_format_bytes(obj.size)})")
        return

    for obj in objects:
        dest = config.gaez_root / obj.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == obj.size and not force:
            print(f"skip  {obj.name}")
            continue
        _download_one(client, config.bucket, obj, dest)


def _download_one(
    client: httpx.Client, bucket: str, obj: GcsObject, dest: Path
) -> None:
    url = GCS_OBJECT_URL.format(bucket=bucket, object_name=quote(obj.name, safe="/"))
    part = dest.with_name(dest.name + ".part")
    resume_from = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}

    with client.stream("GET", url, headers=headers) as response:
        if resume_from and response.status_code == 416:
            part.rename(dest)
            return
        response.raise_for_status()
        mode = "ab" if resume_from and response.status_code == 206 else "wb"
        if mode == "wb":
            resume_from = 0
        remaining = obj.size - resume_from
        with (
            part.open(mode) as handle,
            tqdm(
                total=remaining,
                initial=0,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            ) as progress,
        ):
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                handle.write(chunk)
                progress.update(len(chunk))

    if part.stat().st_size != obj.size:
        raise RuntimeError(
            f"Download incomplete for {obj.name}: {part.stat().st_size} != {obj.size}"
        )
    part.replace(dest)


def _listing_prefix(dataset: Dataset) -> str:
    """Narrow GCS listing when leading filename fields are single-valued."""
    prefix = dataset.prefix or ""
    if not prefix.endswith("/"):
        prefix += "/"
    stem = ["GAEZ-V5", Path(prefix.rstrip("/")).name]
    if stem[1].startswith("RES05-"):
        ordered = (
            "time_periods",
            "climate_models",
            "scenarios",
            "crops",
            "water_management",
        )
    elif stem[1].startswith("RES06-"):
        ordered = ("crops", "water_supply")
    else:
        return prefix
    for field in ordered:
        values = dataset.filters.get(field) or []
        if len(values) != 1:
            break
        stem.append(values[0])
    return prefix + ".".join(stem) + "."


@dataclass(frozen=True)
class Res05Name:
    variable: str
    time_period: str
    climate_model: str
    scenario: str
    crop: str
    water_management: str


def parse_res05_filename(filename: str) -> Res05Name | None:
    parts = Path(filename).name.split(".")
    if not _looks_like_res05(parts):
        return None
    return Res05Name(
        variable=parts[1],
        time_period=parts[2],
        climate_model=parts[3],
        scenario=parts[4],
        crop=parts[5].upper(),
        water_management=parts[6].upper(),
    )


def discover_res05_rasters(
    gaez_root: Path,
    variable: str,
) -> dict[tuple[str, str, str, str, str], Path]:
    """Index one local Module V mapset by period/model/scenario/crop/regime.

    ``variable`` accepts either ``YXX`` or the full ``RES05-YXX`` spelling.
    Keeping this resolver variable-agnostic lets the trade-good pipeline use
    attainable yield, irrigation demand, and diagnostic suitability products
    without encoding current-cropland ``YCX`` assumptions in discovery.
    """

    name = str(variable).strip().upper()
    if not name:
        raise ValueError("RES05 variable must not be empty")
    if not name.startswith("RES05-"):
        name = f"RES05-{name}"
    folder = gaez_root / "DATA" / "GAEZ-V5" / "MAPSET" / name
    index: dict[tuple[str, str, str, str, str], Path] = {}
    if not folder.exists():
        return index
    for path in folder.glob(f"GAEZ-V5.{name}.*.tif"):
        parsed = parse_res05_filename(path.name)
        if parsed is None or parsed.variable.upper() != name:
            continue
        key = (
            parsed.time_period.upper(),
            parsed.climate_model.upper(),
            parsed.scenario.upper(),
            parsed.crop,
            parsed.water_management,
        )
        index[key] = path
    return index


@dataclass(frozen=True)
class Res06Name:
    variable: str
    crop: str
    water_supply: str


def parse_res06_filename(filename: str) -> Res06Name | None:
    parts = Path(filename).name.split(".")
    if not _looks_like_res06(parts):
        return None
    return Res06Name(
        variable=parts[1],
        crop=parts[2].upper(),
        water_supply=parts[3].upper(),
    )


def resolve_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _looks_like_res05(parts: list[str]) -> bool:
    return len(parts) >= 8 and parts[1].startswith("RES05-")


def _looks_like_res06(parts: list[str]) -> bool:
    return len(parts) >= 5 and parts[1].startswith("RES06-")


def _allowed_match(actual: dict[str, str], allowed: dict[str, set[str]]) -> bool:
    for field, values in allowed.items():
        if field not in actual:
            return False
        if actual[field].upper() not in values:
            return False
    return True


_resolve_path = resolve_path


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"
