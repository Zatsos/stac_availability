from __future__ import annotations

import re
from pathlib import Path
from typing import Any


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


COLLECTION_LABELS: dict[str, str] = {
    "sentinel-1-grd": "Sentinel-1 GRD",
    "sentinel-1-slc": "Sentinel-1 SLC",

    "sentinel-2-l1c": "Sentinel-2 L1C",
    "sentinel-2-l2a": "Sentinel-2 L2A",

    "sentinel-3-olci-1-efr-nrt": "Sentinel-3 OLCI L1 EFR NRT",
    "sentinel-3-olci-1-efr-ntc": "Sentinel-3 OLCI L1 EFR NTC",
    "sentinel-3-olci-2-lfr-nrt": "Sentinel-3 OLCI L2 Land NRT",
    "sentinel-3-olci-2-lfr-ntc": "Sentinel-3 OLCI L2 Land NTC",
    "sentinel-3-olci-2-wfr-nrt": "Sentinel-3 OLCI L2 Water NRT",
    "sentinel-3-olci-2-wfr-ntc": "Sentinel-3 OLCI L2 Water NTC",

    "sentinel-3-sl-1-rbt-nrt": "Sentinel-3 SLSTR L1 RBT NRT",
    "sentinel-3-sl-1-rbt-ntc": "Sentinel-3 SLSTR L1 RBT NTC",
}


def normalize_mission_filter(
    mission_filter: str | list[str] | None,
) -> set[str]:
    """
    Normalize mission filter input.

    Accepted examples:
        None              -> {"ALL"}
        []                -> {"ALL"}
        "ALL"             -> {"ALL"}
        "S1"              -> {"S1"}
        ["S1", "S2"]      -> {"S1", "S2"}
        ["S1,S2"]         -> {"S1", "S2"}
        ["S1,S2", "S3"]   -> {"S1", "S2", "S3"}
    """
    if mission_filter is None:
        return {"ALL"}

    if isinstance(mission_filter, str):
        raw_values = [mission_filter]
    else:
        raw_values = mission_filter

    normalized: set[str] = set()

    for value in raw_values:
        for part in str(value).split(","):
            cleaned = part.strip().upper()
            if cleaned:
                normalized.add(cleaned)

    if not normalized:
        return {"ALL"}

    if "ALL" in normalized:
        return {"ALL"}

    allowed = {"S1", "S2", "S3"}
    invalid = normalized - allowed

    if invalid:
        raise ValueError(
            "Invalid --stac_check value(s): "
            + ", ".join(sorted(invalid))
            + ". Use ALL, S1, S2, S3, or combinations like S1 S2 / S1,S2."
        )

    return normalized


def collection_matches_mission_filter(
    collection: str,
    mission_filter: str | list[str] | None,
) -> bool:
    """
    Return True if a collection should be included in the local STAC report.
    """
    filters = normalize_mission_filter(mission_filter)

    if "ALL" in filters:
        return True

    collection = collection.lower()

    if "S1" in filters and collection.startswith("sentinel-1"):
        return True

    if "S2" in filters and collection.startswith("sentinel-2"):
        return True

    if "S3" in filters and collection.startswith("sentinel-3"):
        return True

    return False


def is_collection_dir(path: Path) -> bool:
    """
    Return True if a folder looks like a Sentinel collection folder.
    """
    name = path.name.lower()

    if name in COLLECTION_LABELS:
        return True

    return name.startswith("sentinel-")


def is_date_dir(path: Path) -> bool:
    """
    Return True if a folder name is YYYY-MM-DD.
    """
    return path.is_dir() and DATE_PATTERN.fullmatch(path.name) is not None


def has_local_files(path: Path) -> bool:
    """
    Return True if this date folder contains at least one real file.
    """
    try:
        return any(child.is_file() for child in path.rglob("*"))
    except PermissionError:
        return False


def count_product_folders(date_dir: Path) -> int:
    """
    Count product/granule folders directly below a date folder.
    """
    try:
        return sum(1 for child in date_dir.iterdir() if child.is_dir())
    except PermissionError:
        return 0


def find_collection_dirs(root_dir: str | Path) -> list[Path]:
    """
    Find collection folders under a local output directory.

    Example:
        output/downloads/sentinel-2-l2a
        output/test_l1c_names/sentinel-2-l1c
    """
    root = Path(root_dir)

    if not root.exists():
        return []

    collection_dirs: list[Path] = []

    for path in root.rglob("*"):
        if path.is_dir() and is_collection_dir(path):
            collection_dirs.append(path)

    # If the root itself is a collection folder.
    if root.is_dir() and is_collection_dir(root):
        collection_dirs.append(root)

    # Remove duplicates and sort.
    unique_dirs = sorted(set(collection_dirs), key=lambda p: str(p).lower())

    return unique_dirs


def build_local_stac_inventory(
    root_dir: str | Path = "output/downloads",
    mission_filter: str | list[str] | None = None,
) -> dict[str, Any]:
    """
    Build a local inventory of already-downloaded Sentinel collections.

    Returns:
        {
            "root_dir": "...",
            "collections": {
                "sentinel-2-l2a": {
                    "label": "Sentinel-2 L2A",
                    "dates": ["2026-06-10"],
                    "date_details": {
                        "2026-06-10": {
                            "product_folders": 2
                        }
                    }
                }
            }
        }
    """
    root = Path(root_dir)

    inventory: dict[str, Any] = {
        "root_dir": str(root),
        "collections": {},
    }

    collection_dirs = find_collection_dirs(root)

    for collection_dir in collection_dirs:
        collection = collection_dir.name.lower()

        if not collection_matches_mission_filter(
            collection=collection,
            mission_filter=mission_filter,
        ):
            continue

        label = COLLECTION_LABELS.get(collection, collection)

        for date_dir in collection_dir.iterdir():
            if not is_date_dir(date_dir):
                continue

            if not has_local_files(date_dir):
                continue

            collection_entry = inventory["collections"].setdefault(
                collection,
                {
                    "label": label,
                    "dates": set(),
                    "date_details": {},
                    "paths": set(),
                },
            )

            collection_entry["dates"].add(date_dir.name)
            collection_entry["paths"].add(str(collection_dir))
            collection_entry["date_details"][date_dir.name] = {
                "product_folders": count_product_folders(date_dir),
            }

    # Convert sets to sorted lists for stable output.
    for collection_entry in inventory["collections"].values():
        collection_entry["dates"] = sorted(collection_entry["dates"])
        collection_entry["paths"] = sorted(collection_entry["paths"])

    return inventory


def format_dates(dates: list[str]) -> str:
    """
    Format date list for terminal output.
    """
    if not dates:
        return "none"

    return ", ".join(dates)


def print_local_stac_report(
    root_dir: str | Path = "output/downloads",
    mission_filter: str | list[str] | None = None,
) -> None:
    """
    Print local downloaded-data inventory.
    """
    inventory = build_local_stac_inventory(
        root_dir=root_dir,
        mission_filter=mission_filter,
    )
    collections = inventory["collections"]

    filters = normalize_mission_filter(mission_filter)
    display_filter = "ALL" if "ALL" in filters else ", ".join(sorted(filters))

    print("\nLocal STAC check")
    print("----------------")
    print(f"Root: {inventory['root_dir']}")
    print(f"Mission filter: {display_filter}")

    if not collections:
        print("\nNo downloaded Sentinel collections found.")
        return

    print("\nDownloaded collections by date:\n")

    for collection in sorted(collections):
        entry = collections[collection]
        label = entry["label"]
        dates = entry["dates"]

        print(f"{label}: {format_dates(dates)}")

        for date in dates:
            product_folders = entry["date_details"][date]["product_folders"]
            print(f"  - {date}: {product_folders} product folder(s)")

        print()