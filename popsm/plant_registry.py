from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from popsm.gaez import repo_root
from popsm.pfy import load_crops


PLANT_REGISTRY_PATH = Path("config/plant_registry.yaml")
DATA_SOURCES_PATH = Path("config/data_sources.yaml")
NORMALIZATION_ANCHORS_PATH = Path("config/normalization_anchors.yaml")

DISPOSITIONS = frozenset({"included", "proxy", "diagnostic", "excluded"})
CANONICAL_DISPOSITIONS = frozenset({"included", "proxy"})
CANONICAL_REGIMES = frozenset({"LRLM", "LILM"})


@dataclass(frozen=True)
class PlantRegistryEntry:
    code: str
    name: str
    disposition: str
    canonical_goods: tuple[str, ...]
    output_forms: tuple[str, ...]
    reason: str

    @property
    def canonical(self) -> bool:
        return self.disposition in CANONICAL_DISPOSITIONS


@dataclass(frozen=True)
class NormalizationAnchor:
    good: str
    log_q05: float | None
    log_q95: float | None
    status: str

    @property
    def calibrated(self) -> bool:
        return self.log_q05 is not None and self.log_q95 is not None


def load_plant_registry(
    root: Path | None = None, path: Path | None = None
) -> tuple[PlantRegistryEntry, ...]:
    """Load and validate the complete GAEZ crop disposition registry."""
    root = root or repo_root()
    registry_path = path or root / PLANT_REGISTRY_PATH
    raw: dict[str, Any] = _load_yaml(registry_path)
    entries: list[PlantRegistryEntry] = []
    seen: set[str] = set()
    for item in raw.get("gaez_crops") or []:
        code = str(item.get("code") or "").strip().upper()
        if not code:
            raise ValueError(f"{registry_path}: registry entry is missing code")
        if code in seen:
            raise ValueError(f"{registry_path}: duplicate GAEZ crop {code}")
        seen.add(code)
        disposition = str(item.get("disposition") or "").strip().lower()
        if disposition not in DISPOSITIONS:
            choices = ", ".join(sorted(DISPOSITIONS))
            raise ValueError(
                f"{registry_path}: {code} disposition must be one of {choices}"
            )
        goods = _unique_strings(item.get("canonical_goods") or [])
        forms = _unique_strings(item.get("output_forms") or [])
        reason = str(item.get("reason") or "").strip()
        if not reason:
            raise ValueError(f"{registry_path}: {code} is missing a reason")
        if disposition in CANONICAL_DISPOSITIONS and not goods:
            raise ValueError(
                f"{registry_path}: canonical crop {code} has no canonical_goods"
            )
        if disposition not in CANONICAL_DISPOSITIONS and goods:
            raise ValueError(
                f"{registry_path}: non-canonical crop {code} has canonical_goods"
            )
        if goods and not forms:
            raise ValueError(f"{registry_path}: canonical crop {code} has no output_forms")
        entries.append(
            PlantRegistryEntry(
                code=code,
                name=str(item.get("name") or code).strip(),
                disposition=disposition,
                canonical_goods=goods,
                output_forms=forms,
                reason=reason,
            )
        )

    known = {crop.code for crop in load_crops(root / "config/crops.yaml")}
    registered = {entry.code for entry in entries}
    if registered != known:
        missing = ", ".join(sorted(known - registered)) or "(none)"
        extra = ", ".join(sorted(registered - known)) or "(none)"
        raise ValueError(
            f"{registry_path}: registry must exactly cover config/crops.yaml; "
            f"missing={missing}; extra={extra}"
        )
    return tuple(entries)


def canonical_gaez_goods(
    entries: Iterable[PlantRegistryEntry] | None = None,
) -> dict[str, tuple[str, ...]]:
    entries = entries if entries is not None else load_plant_registry()
    return {
        entry.code: entry.canonical_goods
        for entry in entries
        if entry.canonical
    }


def load_normalization_anchors(
    root: Path | None = None, path: Path | None = None
) -> dict[str, NormalizationAnchor]:
    root = root or repo_root()
    anchors_path = path or root / NORMALIZATION_ANCHORS_PATH
    raw: dict[str, Any] = _load_yaml(anchors_path)
    anchors: dict[str, NormalizationAnchor] = {}
    for good, item in (raw.get("goods") or {}).items():
        log_q05 = _optional_float(
            item.get("log_q05"), anchors_path, str(good), "log_q05"
        )
        log_q95 = _optional_float(
            item.get("log_q95"), anchors_path, str(good), "log_q95"
        )
        if (log_q05 is None) != (log_q95 is None):
            raise ValueError(
                f"{anchors_path}: {good} must set both log_q05 and log_q95"
            )
        if log_q05 is not None and log_q95 is not None and log_q95 <= log_q05:
            raise ValueError(f"{anchors_path}: {good} log_q95 must exceed log_q05")
        status = str(item.get("status") or "").strip().lower()
        if status not in {"uncalibrated", "accepted"}:
            raise ValueError(
                f"{anchors_path}: {good} status must be uncalibrated or accepted"
            )
        if status == "accepted" and log_q05 is None:
            raise ValueError(f"{anchors_path}: accepted {good} has no anchors")
        anchors[str(good)] = NormalizationAnchor(
            str(good), log_q05, log_q95, status
        )
    return anchors


def load_data_sources(
    root: Path | None = None, path: Path | None = None
) -> dict[str, dict[str, Any]]:
    root = root or repo_root()
    source_path = path or root / DATA_SOURCES_PATH
    raw: dict[str, Any] = _load_yaml(source_path)
    sources = raw.get("sources") or {}
    if not isinstance(sources, dict):
        raise ValueError(f"{source_path}: sources must be a mapping")
    for source_id, item in sources.items():
        if not isinstance(item, dict):
            raise ValueError(f"{source_path}: source {source_id} must be a mapping")
        for required in ("role", "provider", "url", "local_pattern", "checksum"):
            if not str(item.get(required) or "").strip():
                raise ValueError(
                    f"{source_path}: source {source_id} is missing {required}"
                )
    return {str(key): dict(value) for key, value in sources.items()}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return raw


def _unique_strings(values: Iterable[Any]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return tuple(result)


def _optional_float(value: Any, path: Path, good: str, key: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {good} {key} must be numeric or null") from error
