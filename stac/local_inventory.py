from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import mgrs
except ImportError:
    mgrs = None

try:
    import reverse_geocode
except ImportError:
    reverse_geocode = None

try:
    import rasterio
    from rasterio.warp import transform_bounds
except ImportError:
    rasterio = None
    transform_bounds = None


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SENTINEL2_TILE_PATTERN = re.compile(r"T[0-9]{2}[A-Z]{3}", re.IGNORECASE)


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


def extract_sentinel2_tiles_from_name(name: str) -> set[str]:
    """
    Extract Sentinel-2 MGRS tile codes from a folder/file name.

    Examples:
        S2_T35SLU_L1C_00      -> {"T35SLU"}
        L1C_T35SLV            -> {"T35SLV"}
        T35SLV_20260610_B02   -> {"T35SLV"}
    """
    return {
        match.group(0).upper()
        for match in SENTINEL2_TILE_PATTERN.finditer(name)
    }


def extract_sentinel2_tiles_from_date_dir(date_dir: Path) -> set[str]:
    """
    Extract Sentinel-2 tile codes by scanning folder names below a date folder.
    """
    tiles: set[str] = set()

    try:
        for path in date_dir.rglob("*"):
            tiles.update(extract_sentinel2_tiles_from_name(path.name))
    except PermissionError:
        return tiles

    return tiles


def sentinel2_tile_to_center_mgrs(tile: str) -> str:
    """
    Convert Sentinel-2 tile code to a center-point MGRS reference.

    Example:
        T35SLU -> 35SLU5000050000
    """
    tile = tile.upper().strip()

    if tile.startswith("T"):
        tile = tile[1:]

    return f"{tile}5000050000"


def sentinel2_tile_to_center_latlon(tile: str) -> tuple[float, float] | None:
    """
    Convert Sentinel-2 MGRS tile code to approximate center lat/lon.

    Returns:
        (lat, lon)
    """
    if mgrs is None:
        return None

    try:
        converter = mgrs.MGRS()
        mgrs_ref = sentinel2_tile_to_center_mgrs(tile)
        lat, lon = converter.toLatLon(mgrs_ref)
    except Exception:
        return None

    return float(lat), float(lon)


def raster_center_latlon(raster_path: Path) -> tuple[float, float] | None:
    """
    Read raster bounds and return approximate center point as (lat, lon).

    Works for Sentinel-1, Sentinel-2, and Sentinel-3 GeoTIFF/TIFF files
    as long as they have CRS information.
    """
    if rasterio is None:
        return None

    try:
        with rasterio.open(raster_path) as src:
            if src.crs is None:
                return None

            bounds = src.bounds

            if src.crs.to_epsg() == 4326:
                left, bottom, right, top = bounds
            else:
                if transform_bounds is None:
                    return None

                left, bottom, right, top = transform_bounds(
                    src.crs,
                    "EPSG:4326",
                    bounds.left,
                    bounds.bottom,
                    bounds.right,
                    bounds.top,
                    densify_pts=21,
                )

            lat = (bottom + top) / 2.0
            lon = (left + right) / 2.0

            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None

            return float(lat), float(lon)

    except Exception:
        return None


def collect_raster_center_points(date_dir: Path, max_points: int = 10) -> list[tuple[float, float]]:
    """
    Collect approximate center points from local raster files.

    Limits the number of rasters inspected so the STAC check stays fast.
    """
    points: list[tuple[float, float]] = []

    try:
        raster_paths = sorted(
            path
            for path in date_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        )
    except PermissionError:
        return points

    # Prefer clipped rasters because they are closer to the user's requested bbox.
    clipped_paths = [
        path
        for path in raster_paths
        if "clipped" in path.stem.lower()
    ]
    candidate_paths = clipped_paths or raster_paths

    for path in candidate_paths:
        point = raster_center_latlon(path)

        if point is None:
            continue

        if point not in points:
            points.append(point)

        if len(points) >= max_points:
            break

    return points


def reverse_geocode_latlon(lat: float, lon: float) -> str | None:
    """
    Convert lat/lon to a readable approximate regional label.

    We intentionally omit the nearest city because reverse geocoding can return
    a small village/town near the raster center. For the local STAC report,
    region + country is cleaner:

        Mokhós, Crete, Greece -> Crete, Greece
    """
    if reverse_geocode is None:
        return None

    try:
        result = reverse_geocode.search([(lat, lon)])[0]
    except Exception:
        return None

    region = (
        result.get("admin1")
        or result.get("admin2")
        or result.get("state")
        or result.get("region")
    )

    country = result.get("country")

    parts = []
    for part in [region, country]:
        if part and part not in parts:
            parts.append(part)

    if not parts:
        return None

    return ", ".join(parts)


def labels_from_points(points: list[tuple[float, float]]) -> list[str]:
    """
    Convert center points to readable place labels.
    """
    labels: set[str] = set()

    for lat, lon in points:
        label = reverse_geocode_latlon(lat, lon)

        if label:
            labels.add(label)

    return sorted(labels)


def labels_from_sentinel2_tiles(tiles: set[str]) -> list[str]:
    """
    Convert Sentinel-2 MGRS tiles to readable approximate place labels.

    This is used as a fallback when local raster bounds are unavailable.
    """
    labels: set[str] = set()

    for tile in sorted(tiles):
        center = sentinel2_tile_to_center_latlon(tile)

        if center is None:
            continue

        lat, lon = center
        label = reverse_geocode_latlon(lat, lon)

        if label:
            labels.add(label)

    return sorted(labels)


def location_labels_for_date_dir(
    collection: str,
    date_dir: Path,
) -> tuple[list[str], list[str]]:
    """
    Infer approximate location labels for one downloaded date folder.

    Primary method:
        Raster bounds -> center lat/lon -> reverse geocode

    Sentinel-2 fallback:
        MGRS tile code -> tile center lat/lon -> reverse geocode

    Returns:
        (location_labels, sentinel2_tiles)
    """
    points = collect_raster_center_points(date_dir)
    labels = labels_from_points(points)

    tiles: set[str] = set()

    if collection.startswith("sentinel-2"):
        tiles = extract_sentinel2_tiles_from_date_dir(date_dir)

        if not labels:
            labels = labels_from_sentinel2_tiles(tiles)

    return labels, sorted(tiles)


def format_location_phrase(locations: list[str]) -> str:
    """
    Format location labels for the terminal report.
    """
    if not locations:
        return ""

    if len(locations) == 1:
        return f" {locations[0]}"

    return " " + ", ".join(locations)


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

    unique_dirs = sorted(set(collection_dirs), key=lambda p: str(p).lower())

    return unique_dirs


def build_date_details(
    collection: str,
    date_dir: Path,
) -> dict[str, Any]:
    """
    Build details for one downloaded date folder.
    """
    locations, tiles = location_labels_for_date_dir(
        collection=collection,
        date_dir=date_dir,
    )

    return {
        "product_folders": count_product_folders(date_dir),
        "locations": locations,
        "tiles": tiles,
    }


def build_local_stac_inventory(
    root_dir: str | Path = "output/downloads",
    mission_filter: str | list[str] | None = None,
) -> dict[str, Any]:
    """
    Build a local inventory of already-downloaded Sentinel collections.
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
            collection_entry["date_details"][date_dir.name] = build_date_details(
                collection=collection,
                date_dir=date_dir,
            )

    for collection_entry in inventory["collections"].values():
        collection_entry["dates"] = sorted(collection_entry["dates"])
        collection_entry["paths"] = sorted(collection_entry["paths"])

    return inventory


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

    if reverse_geocode is None:
        print("Location lookup: unavailable. Install reverse-geocode.")

    if rasterio is None:
        print("Raster bounds lookup: unavailable. Install rasterio.")

    if mgrs is None:
        print("Sentinel-2 MGRS fallback: unavailable. Install mgrs.")

    if not collections:
        print("\nNo downloaded Sentinel collections found.")
        return

    print("\nDownloaded collections by date:\n")

    for collection in sorted(collections):
        entry = collections[collection]
        label = entry["label"]
        dates = entry["dates"]

        print(f"{label}")

        for date in dates:
            date_details = entry["date_details"][date]
            product_folders = date_details["product_folders"]
            locations = date_details.get("locations", [])
            location_phrase = format_location_phrase(locations)

            print(
                f"  - {date}: "
                f"{product_folders} product folder(s){location_phrase}"
            )

        print()