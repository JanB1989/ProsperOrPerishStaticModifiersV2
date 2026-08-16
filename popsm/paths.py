from __future__ import annotations

import os
import sys
from pathlib import Path


def resolve_host_path(raw: str | Path, *, base: Path | None = None) -> Path:
    """Resolve config paths, including Windows drive letters under WSL."""

    text = str(raw).strip().strip('"').strip("'")
    if not text:
        raise ValueError("empty path")
    base = base or Path.cwd()

    if text.startswith("/") and not text.startswith("//"):
        return Path(text)

    if text.startswith("\\\\wsl$\\") or text.startswith("//wsl$/"):
        normalized = text.replace("\\", "/")
        parts = [part for part in normalized.split("/") if part and part != "wsl$"]
        if parts:
            return Path("/" + "/".join(parts))

    if len(text) >= 3 and text[1] == ":" and text[0].isalpha():
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        try:
            release = os.uname().release.lower()
        except AttributeError:
            release = ""
        if sys.platform.startswith("linux") or "microsoft" in release:
            return Path(f"/mnt/{drive}/{rest}")
        return Path(text)

    path = Path(text)
    if not path.is_absolute():
        path = base / path
    return path
