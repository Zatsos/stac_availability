"""Confine user-supplied filesystem paths to the configured data directory."""

from __future__ import annotations

from pathlib import Path

from stac.api.settings import get_settings


def confine_to_data_dir(value: str) -> str:
    """Resolve ``value`` under STAC_DATA_DIR and reject anything that escapes it.

    Relative paths are taken relative to the data directory, so the downloader's
    usual defaults such as ``output/downloads`` land inside the shared volume.
    """
    if not value or not value.strip():
        raise ValueError("path must not be empty.")

    root = get_settings().data_dir
    raw = Path(value.strip())
    candidate = (raw if raw.is_absolute() else root / raw).resolve()

    if not candidate.is_relative_to(root):
        raise ValueError(f"path must stay inside the data directory {root.as_posix()}.")

    return str(candidate)
