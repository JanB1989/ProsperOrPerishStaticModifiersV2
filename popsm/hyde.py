from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

import httpx
import yaml
from tqdm import tqdm

from popsm.gaez import repo_root, resolve_path

USER_AGENT = "popsm-setup-hyde/0.1"
DOI = "10.24416/uu01-f45d44"
NETCDF_MAGIC = (b"CDF", b"\x89HDF")
HTML_TYPES = {"text/html", "application/xhtml+xml"}


@dataclass(frozen=True)
class HydeObject:
    name: str
    url: str
    size: int
    dataset_id: str


@dataclass
class HydeDataset:
    id: str
    enabled: bool = True
    files: list[str] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> HydeDataset:
        files = [_safe_filename(item) for item in raw.get("files") or []]
        if not files:
            raise SystemExit(f"HYDE dataset {raw.get('id')!r} has no files")
        return cls(
            id=str(raw["id"]),
            enabled=bool(raw.get("enabled", True)),
            files=files,
        )


@dataclass
class HydeConfig:
    doi: str
    base_url: str
    data_root: Path
    hyde_root: Path
    datasets: list[HydeDataset]

    @classmethod
    def load(cls, path: Path, root: Path) -> HydeConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        base_url = str(raw["base_url"]).rstrip("/") + "/"
        return cls(
            doi=str(raw.get("doi") or DOI),
            base_url=base_url,
            data_root=resolve_path(root, raw.get("data_root", "data")),
            hyde_root=resolve_path(
                root, raw.get("hyde_root", "data/input_data/hyde")
            ),
            datasets=[
                HydeDataset.from_mapping(item) for item in raw.get("datasets") or []
            ],
        )

    def file_url(self, name: str) -> str:
        return urljoin(self.base_url, name)

    def selected(self, only: str | None) -> list[HydeDataset]:
        datasets = [dataset for dataset in self.datasets if dataset.enabled]
        if only is None:
            return datasets
        match = [dataset for dataset in datasets if dataset.id == only]
        if match:
            return match
        filename = _as_filename(only)
        files = [
            HydeDataset(id=dataset.id, enabled=True, files=[filename])
            for dataset in datasets
            if filename in dataset.files
        ]
        if files:
            return files[:1]
        known = ", ".join(dataset.id for dataset in self.datasets) or "(none)"
        names = ", ".join(self.iter_filenames()) or "(none)"
        raise SystemExit(
            f"Unknown HYDE dataset or file {only!r}. "
            f"Configured ids: {known}. Files: {names}"
        )

    def iter_filenames(self) -> list[str]:
        seen: set[str] = set()
        names: list[str] = []
        for dataset in self.datasets:
            for name in dataset.files:
                if name in seen:
                    continue
                seen.add(name)
                names.append(name)
        return names


def default_config_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / "config" / "hyde.yaml"


def http_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(60.0, read=None),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
    )


def ensure_project_dirs(config: HydeConfig) -> None:
    (config.data_root / "input_data" / "hyde").mkdir(parents=True, exist_ok=True)
    (config.data_root / "output_data").mkdir(parents=True, exist_ok=True)
    config.hyde_root.mkdir(parents=True, exist_ok=True)


def resolve_objects(
    client: httpx.Client, config: HydeConfig, datasets: Iterable[HydeDataset]
) -> list[HydeObject]:
    resolved: list[HydeObject] = []
    seen: set[str] = set()
    for dataset in datasets:
        for name in dataset.files:
            if name in seen:
                continue
            seen.add(name)
            url = config.file_url(name)
            resolved.append(
                HydeObject(
                    name=name,
                    url=url,
                    size=stat_url(client, url, name=name, doi=config.doi),
                    dataset_id=dataset.id,
                )
            )
    return resolved


def download_objects(
    client: httpx.Client,
    config: HydeConfig,
    objects: list[HydeObject],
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
        dest = config.hyde_root / obj.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == obj.size and not force:
            print(f"skip  {obj.name}")
            continue
        _download_one(client, obj, dest, doi=config.doi)


def stat_url(client: httpx.Client, url: str, *, name: str, doi: str) -> int:
    response = client.head(url)
    _reject_html(response, name=name, doi=doi)
    length = _content_length(response)
    if length is not None:
        return length

    ranged = client.get(url, headers={"Range": "bytes=0-0"})
    _reject_html(ranged, name=name, doi=doi)
    if ranged.status_code in {200, 206}:
        length = _content_length(ranged) or _range_total(ranged)
        if length is not None:
            return length
    ranged.raise_for_status()
    raise RuntimeError(f"Could not determine size for {name} ({url})")


def _download_one(
    client: httpx.Client, obj: HydeObject, dest: Path, *, doi: str
) -> None:
    part = dest.with_name(dest.name + ".part")
    resume_from = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}

    with client.stream("GET", obj.url, headers=headers) as response:
        if resume_from and response.status_code == 416:
            _finish_part(part, dest, obj)
            return
        _reject_html(response, name=obj.name, doi=doi)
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
            first = True
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                if first and resume_from == 0:
                    _reject_non_netcdf(chunk, name=obj.name, doi=doi)
                    first = False
                handle.write(chunk)
                progress.update(len(chunk))

    _finish_part(part, dest, obj)


def _finish_part(part: Path, dest: Path, obj: HydeObject) -> None:
    if part.stat().st_size != obj.size:
        raise RuntimeError(
            f"Download incomplete for {obj.name}: {part.stat().st_size} != {obj.size}"
        )
    part.replace(dest)


def _safe_filename(value: Any) -> str:
    name = str(value).strip()
    path = Path(name)
    if not name or path.name != name or path.suffix.lower() != ".nc":
        raise SystemExit(f"Invalid HYDE filename: {value!r}")
    return name


def _as_filename(value: str) -> str:
    text = value.strip()
    if not text.endswith(".nc"):
        text = f"{text}.nc"
    return _safe_filename(text)


def _content_length(response: httpx.Response) -> int | None:
    raw = response.headers.get("content-length")
    if raw is None:
        return None
    try:
        size = int(raw)
    except ValueError:
        return None
    return size if size >= 0 else None


def _range_total(response: httpx.Response) -> int | None:
    # Content-Range: bytes 0-0/12345
    raw = response.headers.get("content-range", "")
    if "/" not in raw:
        return None
    total = raw.rsplit("/", 1)[-1].strip()
    if total == "*":
        return None
    try:
        size = int(total)
    except ValueError:
        return None
    return size if size >= 0 else None


def _reject_html(response: httpx.Response, *, name: str, doi: str) -> None:
    ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype in HTML_TYPES:
        raise RuntimeError(_bot_check_message(name, doi))


def _reject_non_netcdf(chunk: bytes, *, name: str, doi: str) -> None:
    if not chunk:
        return
    head = chunk.lstrip().lower()
    if head.startswith(b"<!doctype") or head.startswith(b"<html"):
        raise RuntimeError(_bot_check_message(name, doi))
    if not chunk.startswith(NETCDF_MAGIC):
        raise RuntimeError(
            f"{name} is not a NetCDF file (magic={chunk[:4]!r}). "
            f"See https://doi.org/{doi}"
        )


def _bot_check_message(name: str, doi: str) -> str:
    return (
        f"HYDE download of {name} got an HTML bot-check page instead of NetCDF. "
        f"Open https://doi.org/{doi} in a browser and retry, "
        "or place the files manually in data/input_data/hyde/."
    )


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"
