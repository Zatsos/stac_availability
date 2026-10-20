from __future__ import annotations
from stac.pipeline_runtime import optimized_enabled, profiled, stage, record_timing
import math
import warnings
from numbers import Real
import queue
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from typing import Any
from tqdm import tqdm

from stac.sentinel3_packager import package_sentinel3_date
from stac.sentinel1_packager import package_sentinel1_grd_date
from stac.sentinel2_packager import package_sentinel2_combined_date
from stac.client import search_stac_items
from stac.geotiff_converter import convert_one_download_result
from stac.parser import normalize_stac_items
from stac.netcdf_to_geotiff import (
    convert_netcdf_clip_results_to_geotiffs,
    summarize_netcdf_geotiff_results,
)
from stac.config import (
    SENTINEL_2_NATIVE_10M_BANDS,
    SENTINEL_2_NATIVE_20M_BANDS,
    SENTINEL_2_NATIVE_60M_BANDS,
    SENTINEL_2_COMBINED_L2A_ASSETS,
)
from stac.download_journal import DownloadJournal
from stac.s3_client import create_cdse_s3_client
from stac.s3_downloader import build_s3_download_manifest, download_s3_object
from stac.validation import (
    normalize_collection_names,
    validate_availability_request,
)
from stac.raster_clipper import (
    clip_one_conversion_result,
    write_clip_metadata,
)
from stac.netcdf_clipper import (
    clip_download_results_to_netcdf_bbox,
    summarize_netcdf_clip_results,
    write_netcdf_clip_metadata,
)

_S2_RESOLUTION_ALIASES: dict[str, list[str]] = {
    "10M": sorted(SENTINEL_2_NATIVE_10M_BANDS),
    "20M": sorted(SENTINEL_2_NATIVE_20M_BANDS),
    "60M": sorted(SENTINEL_2_NATIVE_60M_BANDS),
}


def _normalize_requested_assets(
    requested_assets: list[str] | None,
) -> list[str] | None:
    """
    Normalize requested_assets before validation and download:

    - None or [] → None  (no filter, download everything at native resolution)
    - ["ALL"]    → None  (same)
    - ["10m"]    → all native 10m band names
    - ["20m"]    → all native 20m band names
    - ["60m"]    → all native 60m band names
    - Mixed, e.g. ["10m", "B01"] → expanded 10m bands + B01, deduplicated
    """
    if not requested_assets:
        return None

    if any(a.strip().upper() == "ALL" for a in requested_assets):
        return None

    expanded: list[str] = []
    seen: set[str] = set()

    for a in requested_assets:
        key = a.strip().upper()
        if key in _S2_RESOLUTION_ALIASES:
            for band in _S2_RESOLUTION_ALIASES[key]:
                if band not in seen:
                    expanded.append(band)
                    seen.add(band)
        else:
            if key not in seen:
                expanded.append(a)
                seen.add(key)

    return expanded if expanded else None



def group_availability(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, list[dict[str, Any]]]]]:
    """
    Group normalized records by:

        mission -> product -> date -> list of items
    """
    grouped: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}

    for record in records:
        mission = record.get("mission") or "Unknown"
        product = record.get("product") or "Unknown"
        date = record.get("date") or "Unknown"

        grouped.setdefault(mission, {})
        grouped[mission].setdefault(product, {})
        grouped[mission][product].setdefault(date, [])

        grouped[mission][product][date].append(
            {
                "item_id": record.get("item_id"),
                "collection": record.get("collection"),
                "datetime": record.get("datetime"),
                "platform": record.get("platform"),
                "asset_type": record.get("asset_type"),
                "available_assets": record.get("available_assets", []),
                "requested_assets": record.get("requested_assets", []),
                "available_requested_assets": record.get(
                    "available_requested_assets",
                    [],
                ),
                "unavailable_requested_assets": record.get(
                    "unavailable_requested_assets",
                    [],
                ),
                "requested_processing_assets": record.get(
                    "requested_processing_assets",
                    [],
                ),
                "available_processing_assets": record.get(
                    "available_processing_assets",
                    [],
                ),
                "unavailable_processing_assets": record.get(
                    "unavailable_processing_assets",
                    [],
                ),
                "bbox": record.get("bbox"),
            }
        )

    return grouped


def build_summary(
    grouped: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> list[dict[str, Any]]:
    """
    Build a compact summary table from grouped availability.

    Each summary row represents:

        mission + product + date

    and aggregates catalogue assets and processing assets across all items
    available on that date.
    """
    summary: list[dict[str, Any]] = []

    for mission, products in grouped.items():
        for product, dates in products.items():
            for date, items in dates.items():
                all_available_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("available_assets", [])
                    }
                )

                all_requested_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("requested_assets", [])
                    }
                )

                all_available_requested_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("available_requested_assets", [])
                    }
                )

                all_unavailable_requested_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("unavailable_requested_assets", [])
                    }
                )

                all_requested_processing_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("requested_processing_assets", [])
                    }
                )

                all_available_processing_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("available_processing_assets", [])
                    }
                )

                all_unavailable_processing_assets = sorted(
                    {
                        asset
                        for item in items
                        for asset in item.get("unavailable_processing_assets", [])
                    }
                )

                summary.append(
                    {
                        "mission": mission,
                        "product": product,
                        "date": date,
                        "item_count": len(items),
                        "available_assets": all_available_assets,
                        "requested_assets": all_requested_assets,
                        "available_requested_assets": all_available_requested_assets,
                        "unavailable_requested_assets": all_unavailable_requested_assets,
                        "requested_processing_assets": all_requested_processing_assets,
                        "available_processing_assets": all_available_processing_assets,
                        "unavailable_processing_assets": all_unavailable_processing_assets,
                    }
                )

    summary.sort(
        key=lambda row: (
            row["mission"],
            row["product"],
            row["date"],
        )
    )

    return summary

def summarize_clip_results(
    clip_results: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Summarize raster clipping result statuses.
    """
    statuses = [
        "clipped",
        "already_clipped",
        "skipped_existing",
        "skipped_not_converted",
        "skipped_not_geotiff",
        "skipped_download_failed",
        "failed",
    ]

    summary = {status: 0 for status in statuses}

    for row in clip_results:
        status = row.get("status", "unknown")
        summary[status] = summary.get(status, 0) + 1

    return summary

# Catalogue cloud percentages apply to complete scenes/tiles, not to the bbox.
# Alias order matches the existing Sentinel-2 selector's metadata reader.
_AVAILABILITY_CLOUD_KEYS = (
    "eo:cloud_cover", "cloudCover", "cloud_cover", "s2:cloud_cover",
)


def normalize_availability_cloud_cover(value: float | None) -> float | None:
    """Validate an optional inclusive percentage threshold (0..100).

    None disables filtering. Numeric strings are accepted for form/CLI inputs;
    booleans, non-finite numbers and out-of-range values are rejected.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError("max_cloud_cover must be a number from 0 to 100, or None.")
    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "max_cloud_cover must be a number from 0 to 100, or None."
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 100.0:
        raise ValueError("max_cloud_cover must be a finite percentage from 0 to 100.")
    return threshold


def _availability_item_cloud_cover(item: dict[str, Any]) -> float | None:
    """Read the first valid scene-level cloud percentage; never assume zero."""
    properties = item.get("properties")
    if not isinstance(properties, dict):
        return None
    for name in _AVAILABILITY_CLOUD_KEYS:
        value = properties.get(name)
        if value is None:
            continue
        try:
            percentage = normalize_availability_cloud_cover(value)
        except ValueError:
            continue
        if percentage is not None:
            return percentage
    return None


def _filter_availability_cloud_cover(
    items: list[dict[str, Any]],
    threshold: float,
    collections: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter optical Items before dates/assets are aggregated.

    This deliberately uses already retrieved STAC metadata, not S3/cloud-mask
    downloads. The existing STAC client's pagination and request API are kept.
    Radar/non-optical collections are retained without a cloud test.
    """
    retained: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "max_cloud_cover": threshold,
        "scope": "catalogue_scene_or_tile",
        "comparison": "<=",
        "metadata_keys": list(_AVAILABILITY_CLOUD_KEYS),
        "missing_cloud_cover_policy": "exclude",
        "items_before_filter": len(items),
        "optical_items": 0,
        "matched_optical_items": 0,
        "excluded_above_threshold": 0,
        "excluded_missing_or_invalid": 0,
        "unfiltered_non_optical_items": 0,
    }
    default_collection = collections[0] if len(collections) == 1 else ""
    for item in items:
        collection = str(item.get("collection") or default_collection).lower()
        is_optical = collection.startswith(
            ("sentinel-2-", "sentinel-3-olci-", "sentinel-3-sl-")
        )
        if not is_optical:
            retained.append(item)
            stats["unfiltered_non_optical_items"] += 1
            continue
        stats["optical_items"] += 1
        cloud_cover = _availability_item_cloud_cover(item)
        if cloud_cover is None:
            stats["excluded_missing_or_invalid"] += 1
        elif cloud_cover <= threshold:
            retained.append(item)
            stats["matched_optical_items"] += 1
        else:
            stats["excluded_above_threshold"] += 1
    stats["items_after_filter"] = len(retained)
    missing = stats["excluded_missing_or_invalid"]
    if missing:
        warnings.warn(
            f"Cloud-cover filter excluded {missing} optical STAC item(s) "
            "with missing or invalid scene cloud-cover metadata. Unknown "
            "cloud cover is not treated as 0%. Use max_cloud_cover=None "
            "to list those items without a cloud constraint.",
            UserWarning,
            stacklevel=3,
        )
    return retained, stats


def get_available_dates(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    requested_assets: list[str] | None = None,
    limit: int = 100,
    *,
    max_cloud_cover: float | None = None,
) -> dict[str, Any]:
    """
    Check STAC availability, optionally filtering optical scene cloud cover.

    max_cloud_cover is an inclusive 0..100 percentage from Item properties,
    not a cloud calculation inside bbox. None preserves unfiltered behaviour.
    Missing/invalid optical values are excluded with a warning when enabled;
    Sentinel-1 is retained without a cloud test. Filtering precedes grouping.
    """
    threshold = normalize_availability_cloud_cover(max_cloud_cover)
    collections = normalize_collection_names(collections)

    validate_availability_request(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=collections,
        requested_assets=requested_assets,
    )

    raw_items = search_stac_items(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=collections,
        limit=limit,
    )

    cloud_filter = None
    available_items = raw_items
    if threshold is not None:
        available_items, cloud_filter = _filter_availability_cloud_cover(
            raw_items, threshold, collections
        )

    normalized_records = normalize_stac_items(
        items=available_items,
        requested_assets=requested_assets,
    )

    grouped = group_availability(normalized_records)
    summary = build_summary(grouped)

    result = {
        "request": {
            "bbox": bbox,
            "start_date": start_date,
            "end_date": end_date,
            "collections": collections,
            "requested_assets": requested_assets or [],
        },
        "counts": {
            "raw_items": len(raw_items),
            "normalized_records": len(normalized_records),
            "summary_rows": len(summary),
        },
        "summary": summary,
        "grouped": grouped,
    }
    if threshold is not None:
        result["request"]["max_cloud_cover"] = threshold
        result["counts"]["cloud_matched_items"] = len(available_items)
        result["cloud_filter"] = cloud_filter
    return result


def get_available_assets_by_date(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collection: str,
    requested_assets: list[str] | None = None,
    include_processing_assets: bool = True,
    use_datetime: bool = False,
    limit: int = 100,
    *,
    max_cloud_cover: float | None = None,
) -> dict[str, list[str]]:
    """
    Return available assets by date after optional scene cloud filtering.

    max_cloud_cover follows get_available_dates(): None disables the filter,
    and 0..100 is the inclusive maximum catalogue cloud percentage.
    A listed date is not a guarantee of complete bbox coverage.

    Example:
        {
            "2026-03-03": ["B02", "B03", "B04", "B08"],
            "2026-03-05": ["B02", "B03", "B04", "B08"],
        }
    """
    result = get_available_dates(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=[collection],
        requested_assets=requested_assets,
        limit=limit,
        max_cloud_cover=max_cloud_cover,
    )

    output: dict[str, set[str]] = {}

    grouped = result.get("grouped", {})

    for mission_products in grouped.values():
        for product_dates in mission_products.values():
            for date_value, items in product_dates.items():
                for item in items:
                    if use_datetime:
                        key = item.get("datetime") or date_value
                    else:
                        key = date_value

                    if key not in output:
                        output[key] = set()

                    if requested_assets:
                        output[key].update(
                            item.get("available_requested_assets", [])
                        )
                    else:
                        output[key].update(
                            item.get("available_assets", [])
                        )

                    if include_processing_assets:
                        output[key].update(
                            item.get("available_processing_assets", [])
                        )

    return {
        key: sorted(values)
        for key, values in sorted(output.items())
    }

def _is_sentinel1_grd_package_request(collections: list[str]) -> bool:
    """Return True for a single Sentinel-1 GRD packaging request."""
    normalized = [
        collection.strip().lower()
        for collection in collections
    ]

    return normalized == ["sentinel-1-grd"]


def _is_virtual_sentinel2_request(collections: list[str]) -> bool:
    """
    Return True when the user requested the virtual Sentinel-2 package.

    The virtual Sentinel-2 package means:
        L2A useful data + B10 from L1C
    """
    normalized = [
        collection.strip().lower()
        for collection in collections
    ]

    return normalized == ["sentinel-2"]

_SENTINEL3_PACKAGE_COLLECTIONS = {
    "sentinel-3-olci-1-efr-ntc",
}



def _is_sentinel3_package_request(collections: list[str]) -> bool:
    """
    Return True for one supported Sentinel-3 packaging collection.
    """
    normalized = [
        collection.strip().lower()
        for collection in collections
    ]

    return (
        len(normalized) == 1
        and normalized[0] in _SENTINEL3_PACKAGE_COLLECTIONS
    )


def _sum_count_dicts(*count_dicts: dict[str, int]) -> dict[str, int]:
    """
    Sum status/count dictionaries.
    """
    output: dict[str, int] = {}

    for count_dict in count_dicts:
        for key, value in count_dict.items():
            output[key] = output.get(key, 0) + int(value)

    return output


def _dates_from_manifest(result: dict[str, Any]) -> list[str]:
    """
    Extract dates from a service result manifest.
    """
    dates = {
        row.get("date")
        for row in result.get("manifest", [])
        if row.get("date")
    }

    return sorted(dates)




def _prune_empty_dirs_up_to(
    start_dir: Path,
    stop_dir: Path,
) -> None:
    """Remove empty parents after cleanup; stop_dir itself is never deleted."""
    current = start_dir.resolve()
    stop = stop_dir.resolve()

    while current != stop:
        try:
            current.rmdir()
        except OSError:
            break

        parent = current.parent
        if parent == current:
            break
        current = parent


def _cleanup_packaged_sentinel2_sources(
    package_result: dict[str, Any],
    *,
    output_dir: str | Path,
    verbose: bool = False,
) -> dict[str, Any]:
    """Delete source product folders only after a verified complete package."""
    downloads_root = Path(output_dir).resolve()
    deleted_dirs: list[str] = []
    skipped_packages: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for package in package_result.get("packages", []):
        output_tif = Path(str(package.get("output_tif") or ""))
        output_json = Path(str(package.get("output_metadata") or ""))
        output_xml = Path(str(package.get("output_merged_metadata_xml") or ""))
        missing_bands = list(package.get("missing_bands") or [])
        missing_tile_sources = list(package.get("missing_tile_sources") or [])

        verification_errors: list[str] = []
        if missing_bands:
            verification_errors.append("missing package bands: " + ", ".join(missing_bands))
        if missing_tile_sources:
            preview = ", ".join(
                f"{row.get('tile')}:{row.get('output_name')}"
                for row in missing_tile_sources[:12]
            )
            if len(missing_tile_sources) > 12:
                preview += f" (+{len(missing_tile_sources)-12} more)"
            verification_errors.append("missing selected-tile sources: " + preview)

        for label, candidate in (
            ("package TIFF", output_tif),
            ("package JSON", output_json),
            ("merged metadata XML", output_xml),
        ):
            if not candidate.is_file():
                verification_errors.append(f"{label} not found: {candidate}")

        if verification_errors:
            skipped_packages.append(
                {
                    "tile": package.get("tile"),
                    "tiles": package.get("tiles", []),
                    "reasons": verification_errors,
                }
            )
            continue

        raw_source_dirs: list[str] = []
        for value in (package.get("l2a_product_dir"), package.get("l1c_product_dir")):
            if value:
                raw_source_dirs.append(str(value))
        for key in ("l2a_product_dirs", "l1c_product_dirs"):
            for value in package.get(key, []) or []:
                if value:
                    raw_source_dirs.append(str(value))

        for raw_source_dir in dict.fromkeys(raw_source_dirs):
            source_dir = Path(raw_source_dir)
            try:
                if source_dir.exists():
                    shutil.rmtree(source_dir)
                    deleted_dirs.append(str(source_dir))
                    _prune_empty_dirs_up_to(source_dir.parent, downloads_root)
            except Exception as exc:
                failures.append(
                    {
                        "tile": package.get("tile"),
                        "source_dir": str(source_dir),
                        "error": str(exc),
                    }
                )

    if verbose:
        print(
            "  Sentinel-2 source cleanup: "
            f"{len(deleted_dirs)} product folder(s) deleted, "
            f"{len(skipped_packages)} package(s) retained for safety, "
            f"{len(failures)} cleanup failure(s)"
        )

    return {
        "deleted_product_dirs": deleted_dirs,
        "deleted_product_dir_count": len(deleted_dirs),
        "skipped_packages": skipped_packages,
        "cleanup_failures": failures,
    }


def _sentinel2_tile_from_item_id(item_id: str | None) -> str | None:
    if not item_id:
        return None

    match = re.search(r"T[0-9]{2}[A-Z]{3}", str(item_id).upper())
    return match.group(0) if match else None


def _item_ids_from_manifest(result: dict[str, Any]) -> list[str]:
    return sorted(
        {
            str(row.get("item_id"))
            for row in result.get("manifest", [])
            if row.get("item_id")
        }
    )


def estimate_stac_item_download_sizes(
    raw_items: list[dict[str, Any]],
    *,
    requested_assets: list[str] | None = None,
    output_dir: str = "output/downloads",
) -> dict[str, int]:
    """
    Estimate the bytes the current downloader would retain for each STAC item.

    This uses the same S3 product-prefix listing and mission-specific object
    filtering as the real download manifest. No files are downloaded.
    """
    if not raw_items:
        return {}

    with stage("manifest_build", item_count=len(raw_items)):
        manifest = build_s3_download_manifest(
            raw_items=raw_items,
            requested_assets=requested_assets,
            output_dir=output_dir,
        )

    totals: dict[str, int] = {}
    for row in manifest:
        item_id = str(row.get("item_id") or "")
        if not item_id:
            continue
        size = row.get("size_bytes")
        try:
            size_value = int(size) if size is not None else 0
        except (TypeError, ValueError):
            size_value = 0
        totals[item_id] = totals.get(item_id, 0) + max(0, size_value)

    return totals


def select_largest_stac_item(
    raw_items: list[dict[str, Any]],
    *,
    requested_assets: list[str] | None = None,
    output_dir: str = "output/downloads",
) -> dict[str, Any] | None:
    """
    Select the STAC item whose retained raw download would be largest.

    Ties are resolved deterministically by item ID.
    """
    if not raw_items:
        return None

    sizes = estimate_stac_item_download_sizes(
        raw_items,
        requested_assets=requested_assets,
        output_dir=output_dir,
    )

    return max(
        raw_items,
        key=lambda item: (
            sizes.get(str(item.get("id") or ""), 0),
            str(item.get("id") or ""),
        ),
    )


def select_smallest_stac_item(
    raw_items: list[dict[str, Any]],
    *,
    requested_assets: list[str] | None = None,
    output_dir: str = "output/downloads",
) -> dict[str, Any] | None:
    """Select the item with the smallest positive retained download size."""
    if not raw_items:
        return None

    sizes = estimate_stac_item_download_sizes(
        raw_items,
        requested_assets=requested_assets,
        output_dir=output_dir,
    )

    def _key(item: dict[str, Any]) -> tuple[int, str]:
        size = int(sizes.get(str(item.get("id") or ""), 0))
        return (size if size > 0 else 10**30, str(item.get("id") or ""))

    return min(raw_items, key=_key)


def _filter_items_by_ids(
    raw_items: list[dict[str, Any]],
    selected_item_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if not selected_item_ids:
        return raw_items

    # Preserve the selector's priority order. This matters for overlap pixels
    # in a multi-date mosaic: the closest/clearest acquisition is listed first
    # and therefore wins first-valid-pixel precedence.
    lookup = {
        str(item.get("id")): item
        for item in raw_items
        if item.get("id") is not None
    }
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in selected_item_ids:
        item_id = str(value).strip()
        if not item_id or item_id in seen:
            continue
        item = lookup.get(item_id)
        if item is not None:
            output.append(item)
            seen.add(item_id)
    return output



def _stac_item_date(item: dict[str, Any]) -> str | None:
    properties = item.get("properties")
    if not isinstance(properties, dict):
        return None
    for key in ("datetime", "start_datetime", "end_datetime"):
        value = properties.get(key)
        if value:
            return str(value)[:10]
    return None


def _sentinel2_relative_orbit_from_id(item_id: str | None) -> str | None:
    if not item_id:
        return None
    match = re.search(r"_R(\d{3})_", str(item_id).upper())
    return f"R{match.group(1)}" if match else None


def _sentinel2_sensing_time_from_id(item_id: str | None) -> str | None:
    if not item_id:
        return None
    match = re.search(r"_(\d{8}T\d{6})_", str(item_id).upper())
    return match.group(1) if match else None


def _select_matching_l1c_item_ids(
    *,
    bbox: list[float],
    start_date: str,
    end_date: str,
    l2a_item_ids: list[str],
    l2a_item_dates: dict[str, str] | None,
    output_dir: str,
    limit: int,
    verbose: bool,
) -> list[str]:
    """Select same-date/same-tile L1C B10 counterparts for each L2A source."""
    if not l2a_item_ids:
        return []

    items = search_stac_items(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=["sentinel-2-l1c"],
        limit=limit,
        verbose=verbose,
    )

    selected_ids: list[str] = []
    missing: list[str] = []
    dates = l2a_item_dates or {}

    for l2a_item_id in l2a_item_ids:
        tile = _sentinel2_tile_from_item_id(l2a_item_id)
        acquisition_date = dates.get(str(l2a_item_id))
        relative_orbit = _sentinel2_relative_orbit_from_id(l2a_item_id)
        sensing_time = _sentinel2_sensing_time_from_id(l2a_item_id)

        # Match B10 to the SAME physical observation as the selected L2A
        # product. Same date + same MGRS tile is not sufficient for a large
        # AOI because two relative orbits can intersect the same tile on the
        # same day and contribute different partial footprints.
        base_matching = [
            item
            for item in items
            if _sentinel2_tile_from_item_id(str(item.get("id") or "")) == tile
            and (
                acquisition_date is None
                or _stac_item_date(item) == acquisition_date
            )
        ]
        orbit_matching = [
            item
            for item in base_matching
            if relative_orbit is None
            or _sentinel2_relative_orbit_from_id(str(item.get("id") or ""))
            == relative_orbit
        ]
        exact_sensing = [
            item
            for item in orbit_matching
            if sensing_time is not None
            and _sentinel2_sensing_time_from_id(str(item.get("id") or ""))
            == sensing_time
        ]
        matching = exact_sensing or orbit_matching

        selected = (
            select_smallest_stac_item(
                matching,
                requested_assets=["B10"],
                output_dir=output_dir,
            )
            if matching
            else None
        )
        if selected is None:
            descriptor = (
                f"{tile or 'TUNKNOWN'}@{acquisition_date or 'unknown-date'}"
                f"/{relative_orbit or 'unknown-orbit'}"
            )
            missing.append(descriptor)
            continue
        selected_id = str(selected.get("id") or "")
        if selected_id and selected_id not in selected_ids:
            selected_ids.append(selected_id)

    if missing:
        raise ValueError(
            "No matching same-date Sentinel-2 L1C B10 product was found for: "
            + ", ".join(missing)
        )
    return selected_ids


def _select_matching_l1c_item_id(
    *,
    bbox: list[float],
    start_date: str,
    end_date: str,
    l2a_item_id: str | None,
    output_dir: str,
    limit: int,
    verbose: bool,
) -> str | None:
    """Backward-compatible single-product wrapper."""
    if not l2a_item_id:
        return None
    selected = _select_matching_l1c_item_ids(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        l2a_item_ids=[str(l2a_item_id)],
        l2a_item_dates=None,
        output_dir=output_dir,
        limit=limit,
        verbose=verbose,
    )
    return selected[0] if selected else None

def _normalize_preferred_l2a_item_ids(
    preferred_l2a_item_id: str | None,
    preferred_l2a_item_ids: list[str] | None,
) -> list[str]:
    values: list[str] = []
    for value in preferred_l2a_item_ids or []:
        token = str(value).strip()
        if token and token not in values:
            values.append(token)
    if preferred_l2a_item_id:
        token = str(preferred_l2a_item_id).strip()
        if token and token not in values:
            values.append(token)
    return values


def _product_dirs_from_manifest(
    result: dict[str, Any],
    *,
    collection: str,
    date: str,
) -> list[Path]:
    """Recover exact shortened product folders represented by a manifest."""
    collection_lower = collection.lower()
    roots: set[Path] = set()
    for row in result.get("manifest", []):
        if str(row.get("collection") or "").lower() != collection_lower:
            continue
        if str(row.get("date") or "") != date:
            continue
        raw_path = row.get("output_path")
        if not raw_path:
            continue
        path = Path(str(raw_path)).resolve()
        parts = path.parts
        for index, part in enumerate(parts):
            if part.lower() != collection_lower:
                continue
            if index + 2 >= len(parts) or parts[index + 1] != date:
                continue
            roots.add(Path(*parts[: index + 3]))
            break
    return sorted(roots, key=lambda path: path.name.lower())




def _all_product_dirs_from_manifest(
    result: dict[str, Any],
    *,
    collection: str,
) -> list[Path]:
    """Recover selected product folders in manifest/selector priority order."""
    collection_lower = collection.lower()
    roots: list[Path] = []
    seen: set[Path] = set()
    for row in result.get("manifest", []):
        if str(row.get("collection") or "").lower() != collection_lower:
            continue
        raw_path = row.get("output_path")
        date = str(row.get("date") or "")
        if not raw_path or not date:
            continue
        path = Path(str(raw_path)).resolve()
        parts = path.parts
        for index, part in enumerate(parts):
            if part.lower() != collection_lower:
                continue
            if index + 2 >= len(parts) or parts[index + 1] != date:
                continue
            root = Path(*parts[: index + 3])
            if root not in seen:
                roots.append(root)
                seen.add(root)
            break
    return roots

def _download_virtual_sentinel2_package_from_s3(
    bbox: list[float],
    start_date: str,
    end_date: str,
    output_dir: str,
    dry_run: bool,
    overwrite: bool,
    limit: int,
    convert_to_geotiff: bool,
    delete_source_jp2: bool,
    clip_to_bbox: bool,
    delete_full_raster_after_clip: bool,
    verbose: bool,
    package_bands: bool,
    max_workers: int = 1,
    preferred_l2a_item_id: str | None = None,
    preferred_l2a_item_ids: list[str] | None = None,
    single_largest_item: bool = False,
    sentinel2_target_grid: dict[str, Any] | None = None,
    sentinel2_package_date: str | None = None,
) -> dict[str, Any]:
    """Download/package selected L2A + matching L1C B10 across one or more dates."""
    if package_bands and not clip_to_bbox:
        raise ValueError("--package requires --clip-to-bbox for Sentinel-2 packaging.")

    preferred_ids = _normalize_preferred_l2a_item_ids(
        preferred_l2a_item_id,
        preferred_l2a_item_ids,
    )

    l2a_result = download_available_assets_from_s3(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=["sentinel-2-l2a"],
        requested_assets=SENTINEL_2_COMBINED_L2A_ASSETS,
        output_dir=output_dir,
        dry_run=dry_run,
        overwrite=overwrite,
        limit=limit,
        convert_to_geotiff=convert_to_geotiff,
        delete_source_jp2=delete_source_jp2,
        clip_to_bbox=clip_to_bbox,
        delete_full_raster_after_clip=delete_full_raster_after_clip,
        verbose=verbose,
        package_bands=False,
        max_workers=max_workers,
        selected_item_ids=preferred_ids or None,
        single_largest_item=(single_largest_item and not preferred_ids),
    )

    selected_l2a_ids = _item_ids_from_manifest(l2a_result)
    if preferred_ids:
        missing = [value for value in preferred_ids if value not in set(selected_l2a_ids)]
        if missing:
            raise ValueError(
                "Explicit selected L2A item(s) produced no retained download manifest: "
                + ", ".join(missing)
            )
        selected_l2a_ids = [value for value in preferred_ids if value in set(selected_l2a_ids)]

    l2a_item_dates: dict[str, str] = {}
    for row in l2a_result.get("manifest", []):
        item_id = str(row.get("item_id") or "")
        item_date = str(row.get("date") or "")
        if item_id and item_date:
            l2a_item_dates[item_id] = item_date

    explicit_selection = bool(preferred_ids) or bool(single_largest_item)
    selected_l1c_ids = (
        _select_matching_l1c_item_ids(
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            l2a_item_ids=selected_l2a_ids,
            l2a_item_dates=l2a_item_dates,
            output_dir=output_dir,
            limit=limit,
            verbose=verbose,
        )
        if explicit_selection and selected_l2a_ids
        else []
    )

    l1c_result = download_available_assets_from_s3(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=["sentinel-2-l1c"],
        requested_assets=["B10"],
        output_dir=output_dir,
        dry_run=dry_run,
        overwrite=overwrite,
        limit=limit,
        convert_to_geotiff=convert_to_geotiff,
        delete_source_jp2=delete_source_jp2,
        clip_to_bbox=clip_to_bbox,
        delete_full_raster_after_clip=delete_full_raster_after_clip,
        verbose=verbose,
        package_bands=False,
        max_workers=max_workers,
        selected_item_ids=selected_l1c_ids or None,
        single_largest_item=(single_largest_item and not selected_l1c_ids),
    )

    result: dict[str, Any] = {
        "request": {
            "bbox": bbox,
            "start_date": start_date,
            "end_date": end_date,
            "collections": ["sentinel-2"],
            "virtual_collections": ["sentinel-2-l2a", "sentinel-2-l1c"],
            "l2a_requested_assets": list(SENTINEL_2_COMBINED_L2A_ASSETS),
            "l1c_requested_assets": ["B10"],
            "output_dir": output_dir,
            "dry_run": dry_run,
            "overwrite": overwrite,
            "convert_to_geotiff": convert_to_geotiff,
            "delete_source_jp2": delete_source_jp2,
            "clip_to_bbox": clip_to_bbox,
            "delete_full_raster_after_clip": delete_full_raster_after_clip,
            "package": package_bands,
            "single_largest_item": bool(single_largest_item),
            "preferred_l2a_item_id": preferred_l2a_item_id,
            "preferred_l2a_item_ids": preferred_ids,
            "selected_l2a_item_id": selected_l2a_ids[0] if len(selected_l2a_ids) == 1 else None,
            "selected_l2a_item_ids": selected_l2a_ids,
            "selected_l1c_item_id": selected_l1c_ids[0] if len(selected_l1c_ids) == 1 else None,
            "selected_l1c_item_ids": selected_l1c_ids,
            "multi_tile_selection": len(selected_l2a_ids) > 1,
            "selected_l2a_item_dates": l2a_item_dates,
            "selected_l2a_dates": sorted(set(l2a_item_dates.values())),
            "sentinel2_package_date": sentinel2_package_date,
            "uses_explicit_target_grid": sentinel2_target_grid is not None,
        },
        "counts": {
            "raw_items": l2a_result.get("counts", {}).get("raw_items", 0) + l1c_result.get("counts", {}).get("raw_items", 0),
            "manifest_records": l2a_result.get("counts", {}).get("manifest_records", 0) + l1c_result.get("counts", {}).get("manifest_records", 0),
        },
        "component_counts": {
            "sentinel-2-l2a": l2a_result.get("counts", {}),
            "sentinel-2-l1c-b10": l1c_result.get("counts", {}),
        },
        "manifest": l2a_result.get("manifest", []) + l1c_result.get("manifest", []),
        "download_results": l2a_result.get("download_results", []) + l1c_result.get("download_results", []),
        "download_counts": _sum_count_dicts(l2a_result.get("download_counts", {}), l1c_result.get("download_counts", {})),
        "conversion_results": l2a_result.get("conversion_results", []) + l1c_result.get("conversion_results", []),
        "conversion_counts": _sum_count_dicts(l2a_result.get("conversion_counts", {}), l1c_result.get("conversion_counts", {})),
        "failed_conversion_results": l2a_result.get("failed_conversion_results", []) + l1c_result.get("failed_conversion_results", []),
        "clip_results": l2a_result.get("clip_results", []) + l1c_result.get("clip_results", []),
        "clip_counts": _sum_count_dicts(l2a_result.get("clip_counts", {}), l1c_result.get("clip_counts", {})),
        "clip_metadata_path": [l2a_result.get("clip_metadata_path"), l1c_result.get("clip_metadata_path")],
        "netcdf_clip_results": [],
        "netcdf_clip_metadata_path": None,
        "netcdf_clip_counts": {},
        "netcdf_geotiff_results": [],
        "netcdf_geotiff_counts": {},
        "package_results": [],
        "package_counts": {},
        "source_cleanup": [],
    }

    if dry_run or not package_bands:
        return result

    package_output_dir = Path(output_dir).parent / "packages"
    package_results: list[dict[str, Any]] = []

    if explicit_selection:
        selected_source_dates = sorted(set(l2a_item_dates.values()))
        package_date = (
            str(sentinel2_package_date)
            if sentinel2_package_date
            else selected_source_dates[0]
            if selected_source_dates
            else start_date
        )
        try:
            l2a_product_dirs = _all_product_dirs_from_manifest(
                l2a_result,
                collection="sentinel-2-l2a",
            )
            l1c_product_dirs = _all_product_dirs_from_manifest(
                l1c_result,
                collection="sentinel-2-l1c",
            )
            package_result = package_sentinel2_combined_date(
                input_dir=output_dir,
                date=package_date,
                bbox=bbox,
                output_dir=package_output_dir,
                target_resolution_m=(
                    float(sentinel2_target_grid.get("resolution_m", 10.0))
                    if sentinel2_target_grid is not None
                    else 10.0
                ),
                target_epsg=None,
                target_grid=sentinel2_target_grid,
                add_valid_data_mask=True,
                overwrite=overwrite,
                verbose=verbose,
                l2a_product_dirs=l2a_product_dirs,
                l1c_product_dirs=l1c_product_dirs,
                mosaic_products=True,
            )
            package_results.append(package_result)
            with stage("source_cleanup", mission="S2"):
                with stage("source_cleanup", mission="S2"):
                    cleanup_result = _cleanup_packaged_sentinel2_sources(
                        package_result,
                        output_dir=output_dir,
                        verbose=verbose,
                    )
            result["source_cleanup"].append(
                {
                    "date": package_date,
                    "source_dates": selected_source_dates,
                    **cleanup_result,
                }
            )
        except Exception as exc:
            package_results.append(
                {
                    "status": "failed",
                    "date": package_date,
                    "source_dates": selected_source_dates,
                    "error": str(exc),
                }
            )
    else:
        # Legacy one-date behavior for non-explicit standalone requests.
        for package_date in _dates_from_manifest(l2a_result):
            try:
                l2a_product_dirs = _product_dirs_from_manifest(
                    l2a_result,
                    collection="sentinel-2-l2a",
                    date=package_date,
                )
                l1c_product_dirs = _product_dirs_from_manifest(
                    l1c_result,
                    collection="sentinel-2-l1c",
                    date=package_date,
                )
                package_result = package_sentinel2_combined_date(
                    input_dir=output_dir,
                    date=package_date,
                    bbox=bbox,
                    output_dir=package_output_dir,
                    target_resolution_m=(
                        float(sentinel2_target_grid.get("resolution_m", 10.0))
                        if sentinel2_target_grid is not None
                        else 10.0
                    ),
                    target_epsg=None,
                    target_grid=sentinel2_target_grid,
                    add_valid_data_mask=True,
                    overwrite=overwrite,
                    verbose=verbose,
                    l2a_product_dirs=l2a_product_dirs,
                    l1c_product_dirs=l1c_product_dirs,
                    mosaic_products=len(l2a_product_dirs) > 1,
                )
                package_results.append(package_result)
                cleanup_result = _cleanup_packaged_sentinel2_sources(
                    package_result,
                    output_dir=output_dir,
                    verbose=verbose,
                )
                result["source_cleanup"].append(
                    {"date": package_date, **cleanup_result}
                )
            except Exception as exc:
                package_results.append(
                    {"status": "failed", "date": package_date, "error": str(exc)}
                )

    result["package_results"] = package_results
    result["package_counts"] = {
        "dates": len(package_results),
        "packages": sum(row.get("package_count", 0) for row in package_results),
        "failed_dates": sum(
            1 for row in package_results if row.get("status") == "failed"
        ),
        "failed_packages": sum(row.get("failed", 0) for row in package_results),
        "source_product_dirs_deleted": sum(
            row.get("deleted_product_dir_count", 0)
            for row in result.get("source_cleanup", [])
        ),
        "source_cleanup_failures": sum(
            len(row.get("cleanup_failures", []))
            for row in result.get("source_cleanup", [])
        ),
        "source_packages_retained_for_safety": sum(
            len(row.get("skipped_packages", []))
            for row in result.get("source_cleanup", [])
        ),
    }
    return result


def _download_convert_clip_manifest_legacy(
    manifest: list[dict[str, Any]],
    bbox: list[float],
    overwrite: bool,
    convert_to_geotiff: bool,
    delete_source_jp2: bool,
    clip_to_bbox: bool,
    delete_full_raster_after_clip: bool,
    verbose: bool,
    journal: DownloadJournal | None,
    max_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Download, convert, and clip each manifest record as one per-file
    pipeline, instead of three separate full batch passes over the whole
    manifest.

    Storage motivation: batch passes mean the *entire* manifest's raw JP2s
    (or entire manifest's full-size unclipped GeoTIFFs) sit on disk at once
    before the next stage even starts. Fusing per-file means at most
    max_workers files' worth of large intermediates exist at any moment,
    regardless of manifest size.

    Trade-off: unlike separate per-stage thread pools (download is I/O-bound,
    convert/clip are CPU-bound), one thread here does all three steps for a
    file in sequence -- so a thread blocked on a slow download isn't also
    converting/clipping a different file in parallel the way two decoupled
    pools could. Favors bounded disk usage over maximum raw throughput.

    Only called with clip_to_bbox=True when convert_to_geotiff is also True
    (the caller handles the "clip requested without convert" edge case
    itself, same as before).
    """
    total_files = len(manifest)
    s3_client = create_cdse_s3_client()

    # Per-thread status grid: one pinned line per worker showing what it's
    # doing right now (file + stage), overwritten in place rather than
    # scrolling -- like `nvidia-smi`, not a per-file log. Only used when
    # verbose and actually multi-threaded; single-threaded and non-verbose
    # behavior is unchanged from before (still one aggregate bar / none).
    use_thread_grid = verbose and max_workers > 1
    slot_queue: queue.Queue[int] | None = None
    slot_bars: list[Any] | None = None

    if use_thread_grid:
        slot_queue = queue.Queue()
        for slot_index in range(max_workers):
            slot_queue.put(slot_index)
        slot_bars = [
            tqdm(
                total=1,
                bar_format="{desc}",
                position=slot_index + 1,
                leave=True,
            )
            for slot_index in range(max_workers)
        ]
        for slot_index, bar in enumerate(slot_bars):
            bar.set_description_str(f"  [worker {slot_index}] idle")

    def set_slot_status(slot: int | None, stage: str, record: dict[str, Any]) -> None:
        if slot is None or slot_bars is None:
            return
        label = f"{record.get('date', '?')} {record.get('asset_name', '?')}"
        slot_bars[slot].set_description_str(f"  [worker {slot}] {stage}: {label}")

    def process_one(record: dict[str, Any]):
        slot = slot_queue.get() if slot_queue is not None else None
        timing_events: list[dict[str, Any]] = []

        def timed(stage_name: str, fn):
            started = time.perf_counter()
            value = fn()
            timing_events.append({
                "stage": stage_name,
                "start": started,
                "duration": time.perf_counter() - started,
            })
            return value

        try:
            try:
                set_slot_status(slot, "downloading", record)
                download_result = timed(
                    "download",
                    lambda: download_s3_object(
                        bucket=record["bucket"],
                        key=record["key"],
                        output_path=Path(record["output_path"]),
                        overwrite=overwrite,
                        total_size=record.get("size_bytes"),
                        verbose=False,
                        journal=journal,
                        s3_client=s3_client,
                    ),
                )
                download_result.update({
                    "collection": record["collection"],
                    "date": record["date"],
                    "item_id": record["item_id"],
                    "asset_name": record["asset_name"],
                    "product_prefix": record.get("product_prefix"),
                })
            except Exception as exc:
                download_result = {
                    "status": "failed",
                    "collection": record.get("collection"),
                    "date": record.get("date"),
                    "item_id": record.get("item_id"),
                    "asset_name": record.get("asset_name"),
                    "bucket": record.get("bucket"),
                    "key": record.get("key"),
                    "product_prefix": record.get("product_prefix"),
                    "output_path": record.get("output_path"),
                    "error": str(exc),
                }

            if download_result.get("status") == "skipped_existing":
                set_slot_status(slot, "skipped (exists)", record)

            if not convert_to_geotiff:
                return download_result, None, None, timing_events

            set_slot_status(slot, "converting", record)
            conversion_result = timed(
                "convert",
                lambda: convert_one_download_result(
                    result=download_result,
                    overwrite=overwrite,
                    delete_source=delete_source_jp2,
                ),
            )

            if conversion_result.get("status") == "skipped_existing":
                set_slot_status(slot, "skipped (exists)", record)

            if not clip_to_bbox:
                return download_result, conversion_result, None, timing_events

            set_slot_status(slot, "clipping", record)
            clip_result = timed(
                "clip",
                lambda: clip_one_conversion_result(
                    result=conversion_result,
                    bbox=bbox,
                    overwrite=overwrite,
                    delete_source=delete_full_raster_after_clip,
                ),
            )

            if clip_result.get("status") in ("skipped_existing", "already_clipped"):
                set_slot_status(slot, "skipped (exists)", record)

            return download_result, conversion_result, clip_result, timing_events
        finally:
            if slot is not None:
                slot_bars[slot].set_description_str(f"  [worker {slot}] idle")
                slot_queue.put(slot)

    download_results: list[dict[str, Any]] = []
    conversion_results: list[dict[str, Any]] = []
    clip_results: list[dict[str, Any]] = []

    pbar = (
        tqdm(
            total=total_files,
            desc="  Download+convert+clip",
            unit="file",
            leave=True,
            position=0,
        )
        if verbose
        else None
    )

    if max_workers <= 1:
        for record in manifest:
            d, c, cl, timing_events = process_one(record)
            for event in timing_events:
                record_timing(event["stage"], event["start"], event["duration"],
                              asset=record.get("asset_name"), collection=record.get("collection"))
            download_results.append(d)
            if c is not None:
                conversion_results.append(c)
            if cl is not None:
                clip_results.append(cl)
            if pbar is not None:
                pbar.update(1)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_one, record) for record in manifest]
            for future in as_completed(futures):
                d, c, cl, timing_events = future.result()
                for event in timing_events:
                    record_timing(event["stage"], event["start"], event["duration"],
                                  asset=d.get("asset_name"), collection=d.get("collection"))
                download_results.append(d)
                if c is not None:
                    conversion_results.append(c)
                if cl is not None:
                    clip_results.append(cl)
                if pbar is not None:
                    pbar.update(1)

    if pbar is not None:
        pbar.close()

    if slot_bars is not None:
        for bar in slot_bars:
            bar.close()

    return download_results, conversion_results, clip_results


@profiled("download_convert_clip_manifest")
def download_convert_clip_manifest(
    manifest: list[dict[str, Any]], bbox: list[float], overwrite: bool,
    convert_to_geotiff: bool, delete_source_jp2: bool, clip_to_bbox: bool,
    delete_full_raster_after_clip: bool, verbose: bool,
    journal: DownloadJournal | None, max_workers: int = 1,
    *, target_grid: dict[str, Any] | None = None,
    pipeline_metrics: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the public result tuple; opt into bounded stage overlap via settings."""
    if optimized_enabled():
        from stac.pipeline import run_manifest_pipeline
        result = run_manifest_pipeline(
            manifest, bbox, overwrite=overwrite, convert_to_geotiff=convert_to_geotiff,
            delete_source_jp2=delete_source_jp2, clip_to_bbox=clip_to_bbox,
            delete_full_raster_after_clip=delete_full_raster_after_clip,
            verbose=verbose, journal=journal, max_workers=max_workers,
            sentinel1_target_grid=target_grid,
        )
        if pipeline_metrics is not None:
            pipeline_metrics.update(result.metrics)
        return result.download_results, result.conversion_results, result.clip_results
    return _download_convert_clip_manifest_legacy(
        manifest, bbox, overwrite, convert_to_geotiff, delete_source_jp2,
        clip_to_bbox, delete_full_raster_after_clip, verbose, journal, max_workers,
    )


@profiled("download_available_assets_from_s3")
def download_available_assets_from_s3(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    requested_assets: list[str] | None = None,
    output_dir: str = "output/downloads",
    dry_run: bool = True,
    overwrite: bool = False,
    limit: int = 100,
    convert_to_geotiff: bool = True,
    delete_source_jp2: bool = True,
    clip_to_bbox: bool = False,
    delete_full_raster_after_clip: bool = True,
    verbose: bool = False,
    package_bands: bool = False,
    max_workers: int = 1,
    selected_item_ids: list[str] | None = None,
    single_largest_item: bool = False,
    preferred_l2a_item_id: str | None = None,
    preferred_l2a_item_ids: list[str] | None = None,
    sentinel2_target_grid: dict[str, Any] | None = None,
    sentinel2_package_date: str | None = None,
    sentinel1_target_grid: dict[str, Any] | None = None,
    sentinel3_target_grid: dict[str, Any] | None = None,
    cleanup_sentinel1_sources: bool = False,
    sentinel1_minimum_valid_coverage_percent: float | None = None,
    sentinel3_minimum_valid_coverage_percent: float | None = None,
) -> dict[str, Any]:
    """
    Search STAC, build an S3 download manifest, convert raster products,
    clip them to the requested bbox, and optionally package supported
    missions into dataset-ready outputs.

    max_workers > 1 parallelizes the download/conversion/clip stages via
    thread pools (each file in each stage is independent work).
    """
    collections = normalize_collection_names(collections)
    requested_assets = _normalize_requested_assets(requested_assets)

    # Virtual Sentinel-2 is handled by its dedicated L2A + L1C B10 flow.
    if _is_virtual_sentinel2_request(collections):
        return _download_virtual_sentinel2_package_from_s3(
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            output_dir=output_dir,
            dry_run=dry_run,
            overwrite=overwrite,
            limit=limit,
            convert_to_geotiff=convert_to_geotiff,
            delete_source_jp2=delete_source_jp2,
            clip_to_bbox=clip_to_bbox,
            delete_full_raster_after_clip=delete_full_raster_after_clip,
            verbose=verbose,
            package_bands=package_bands,
            max_workers=max_workers,
            preferred_l2a_item_id=preferred_l2a_item_id,
            preferred_l2a_item_ids=preferred_l2a_item_ids,
            single_largest_item=single_largest_item,
            sentinel2_target_grid=sentinel2_target_grid,
            sentinel2_package_date=sentinel2_package_date,
        )

    if package_bands:
        supported_package_request = (
            _is_sentinel1_grd_package_request(collections)
            or _is_sentinel3_package_request(collections)
        )

        if not supported_package_request:
            raise ValueError(
                "--package currently supports sentinel-1-grd, "
                "the virtual sentinel-2 collection, and "
                "Sentinel-3 OLCI Level-1 EFR NTC."
            )

        if not clip_to_bbox:
            raise ValueError("--package requires --clip-to-bbox.")

    validate_availability_request(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=collections,
        requested_assets=requested_assets,
    )

    with stage("stac_search", collections=",".join(collections)):
        stac_items = search_stac_items(
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            collections=collections,
            limit=limit,
            verbose=verbose,
        )

    raw_items = _filter_items_by_ids(stac_items, selected_item_ids)

    if single_largest_item and not selected_item_ids and raw_items:
        selected_item = select_largest_stac_item(
            raw_items,
            requested_assets=requested_assets,
            output_dir=output_dir,
        )
        raw_items = [selected_item] if selected_item is not None else []

    manifest = build_s3_download_manifest(
        raw_items=raw_items,
        requested_assets=requested_assets,
        output_dir=output_dir,
    )

    if verbose:
        print(
            f"  STAC search done: {len(raw_items)} item(s), "
            f"{len(manifest)} file(s) to process"
        )

    result: dict[str, Any] = {
        "request": {
            "bbox": bbox,
            "start_date": start_date,
            "end_date": end_date,
            "collections": collections,
            "requested_assets": requested_assets or [],
            "selected_item_ids": [str(item.get("id")) for item in raw_items],
            "single_largest_item": bool(single_largest_item),
            "output_dir": output_dir,
            "dry_run": dry_run,
            "overwrite": overwrite,
            "convert_to_geotiff": convert_to_geotiff,
            "delete_source_jp2": delete_source_jp2,
            "clip_to_bbox": clip_to_bbox,
            "delete_full_raster_after_clip": delete_full_raster_after_clip,
            "package": package_bands,
            "sentinel1_target_grid_supplied": sentinel1_target_grid is not None,
            "sentinel3_target_grid_supplied": sentinel3_target_grid is not None,
            "cleanup_sentinel1_sources": bool(cleanup_sentinel1_sources),
            "sentinel1_minimum_valid_coverage_percent": sentinel1_minimum_valid_coverage_percent,
            "sentinel3_minimum_valid_coverage_percent": sentinel3_minimum_valid_coverage_percent,
        },
        "counts": {
            "raw_items": len(raw_items),
            "manifest_records": len(manifest),
        },
        "manifest": manifest,
        "package_results": [],
        "package_counts": {},
    }

    if dry_run:
        result["download_results"] = []
        result["download_counts"] = {}
        result["conversion_results"] = []
        result["conversion_counts"] = {}
        result["failed_conversion_results"] = []
        result["clip_results"] = []
        result["clip_metadata_path"] = None
        result["clip_counts"] = {}
        result["netcdf_clip_results"] = []
        result["netcdf_clip_metadata_path"] = None
        result["netcdf_clip_counts"] = {}
        result["netcdf_geotiff_results"] = []
        result["netcdf_geotiff_counts"] = {}
        return result

    run_params = {
        "bbox": bbox,
        "collections": sorted(collections),
        "start_date": start_date,
        "end_date": end_date,
        "requested_assets": sorted(requested_assets) if requested_assets else [],
    }
    journal = DownloadJournal(output_dir=output_dir, run_params=run_params)

    deleted_parts = DownloadJournal.cleanup_partial_files(output_dir)
    if deleted_parts and verbose:
        print(
            f"\n  Cleaned up {deleted_parts} partial download(s) "
            "from a previous interrupted run."
        )

    has_sentinel3_collection = any(
        collection.lower().startswith("sentinel-3")
        for collection in collections
    )

    # JP2 conversion (and generic bbox clipping) is only relevant to
    # Sentinel-1/2. Sentinel-3 is NetCDF, not JP2, and has its own
    # NetCDF-specific clip path below -- running the generic raster path for
    # it would just churn through hundreds of "not applicable" records.
    fused_convert = convert_to_geotiff and not has_sentinel3_collection
    fused_clip = clip_to_bbox and fused_convert

    ready_netcdf_clips = None
    pipeline_metrics: dict[str, Any] = {}
    if optimized_enabled() and has_sentinel3_collection and clip_to_bbox:
        from stac.pipeline import run_manifest_pipeline
        pipeline_result = run_manifest_pipeline(
            manifest, bbox, overwrite=overwrite, convert_to_geotiff=False,
            clip_to_bbox=False, olci_clipping=True, max_workers=max_workers,
            verbose=verbose, journal=journal,
        )
        download_results = pipeline_result.download_results
        conversion_results, fused_clip_results = [], []
        ready_netcdf_clips = pipeline_result.netcdf_clip_results
        pipeline_metrics.update(pipeline_result.metrics)
    else:
        download_results, conversion_results, fused_clip_results = download_convert_clip_manifest(
            manifest=manifest,
            bbox=bbox,
            overwrite=overwrite,
            convert_to_geotiff=fused_convert,
            delete_source_jp2=delete_source_jp2,
            clip_to_bbox=fused_clip,
            delete_full_raster_after_clip=delete_full_raster_after_clip,
            verbose=verbose,
            journal=journal,
            max_workers=max_workers,
            target_grid=sentinel1_target_grid,
            pipeline_metrics=pipeline_metrics,
        )
    result["pipeline_metrics"] = pipeline_metrics

    result["download_results"] = download_results
    result["download_counts"] = {
        "downloaded": sum(
            1 for row in download_results if row["status"] == "downloaded"
        ),
        "skipped_existing": sum(
            1
            for row in download_results
            if row["status"] == "skipped_existing"
        ),
        "failed": sum(
            1 for row in download_results if row["status"] == "failed"
        ),
    }

    # conversion_results/fused_clip_results already computed above by
    # download_convert_clip_manifest (skipped for Sentinel-3, see
    # fused_convert/fused_clip).
    if convert_to_geotiff and not has_sentinel3_collection:
        result["conversion_results"] = conversion_results
        result["conversion_counts"] = {
            "converted": sum(
                1 for row in conversion_results if row["status"] == "converted"
            ),
            "skipped_existing": sum(
                1
                for row in conversion_results
                if row["status"] == "skipped_existing"
            ),
            "skipped_not_jp2": sum(
                1
                for row in conversion_results
                if row["status"] == "skipped_not_jp2"
            ),
            "skipped_download_failed": sum(
                1
                for row in conversion_results
                if row["status"] == "skipped_download_failed"
            ),
            "failed": sum(
                1 for row in conversion_results if row["status"] == "failed"
            ),
        }
        result["failed_conversion_results"] = [
            {
                "input_path": row.get("input_path"),
                "output_path": row.get("output_path"),
                "asset_name": row.get("asset_name"),
                "collection": row.get("collection"),
                "date": row.get("date"),
                "item_id": row.get("item_id"),
                "error": row.get("error"),
            }
            for row in conversion_results
            if row.get("status") == "failed"
        ]
    elif convert_to_geotiff and has_sentinel3_collection:
        conversion_results = []
        result["conversion_results"] = []
        result["conversion_counts"] = {
            "converted": 0,
            "skipped_existing": 0,
            "skipped_not_jp2": 0,
            "skipped_download_failed": 0,
            "failed": 0,
        }
        result["failed_conversion_results"] = []
    else:
        conversion_results = []
        result["conversion_results"] = []
        result["conversion_counts"] = {}
        result["failed_conversion_results"] = []

    if clip_to_bbox:
        # Sentinel-1 and Sentinel-2 GeoTIFF clipping (already computed above
        # by download_convert_clip_manifest). Sentinel-3 uses its
        # NetCDF-specific clipping path below.
        if convert_to_geotiff and not has_sentinel3_collection:
            clip_results = fused_clip_results

            clip_metadata_paths = write_clip_metadata(
                output_dir=output_dir,
                bbox=bbox,
                collections=collections,
                start_date=start_date,
                end_date=end_date,
                clip_results=clip_results,
            )

            result["clip_results"] = clip_results
            result["clip_metadata_path"] = [
                str(path) for path in clip_metadata_paths
            ]
            result["clip_counts"] = summarize_clip_results(clip_results)
        else:
            result["clip_results"] = []
            result["clip_metadata_path"] = []
            result["clip_counts"] = {
                "clipped": 0,
                "skipped_existing": 0,
                "skipped_not_converted": 0,
                "skipped_not_geotiff": 0,
                "failed": 0,
            }

        if has_sentinel3_collection:
            if ready_netcdf_clips is not None:
                netcdf_clip_results = ready_netcdf_clips
            else:
                with stage("netcdf_clip", mission="S3"):
                    netcdf_clip_results = clip_download_results_to_netcdf_bbox(
                        download_results=download_results,
                        bbox=bbox,
                        overwrite=overwrite,
                        delete_source=True,
                        pad_pixels=0,
                    )

            netcdf_clip_metadata_path = write_netcdf_clip_metadata(
                output_dir=output_dir,
                bbox=bbox,
                collections=collections,
                start_date=start_date,
                end_date=end_date,
                clip_results=netcdf_clip_results,
            )

            result["netcdf_clip_results"] = netcdf_clip_results
            result["netcdf_clip_metadata_path"] = str(
                netcdf_clip_metadata_path
            )
            result["netcdf_clip_counts"] = summarize_netcdf_clip_results(
                netcdf_clip_results
            )

            # Keep clipped OLCI NetCDFs through package creation. OLCI is a
            # swath product: the 2-D latitude/longitude arrays in
            # geo_coordinates_clipped.nc are required to place every radiance
            # pixel correctly on the final map grid. The Sentinel-3 packager
            # removes the selected source product folders only after the final
            # 21-band package passes verification.
            if optimized_enabled() and package_bands and _is_sentinel3_package_request(collections):
                # The active OLCI package reads the retained NetCDFs directly.
                # Do not warp all 21 bands to unused EPSG:4326 intermediate TIFFs.
                netcdf_geotiff_results = []
                result["netcdf_geotiff_skipped_reason"] = "OLCI package warps NetCDF directly to the final grid"
            else:
                with stage("netcdf_to_geotiff", mission="S3"):
                    netcdf_geotiff_results = convert_netcdf_clip_results_to_geotiffs(
                        netcdf_clip_results=netcdf_clip_results,
                        overwrite=overwrite,
                        delete_source_nc=not (
                            package_bands
                            and _is_sentinel3_package_request(collections)
                        ),
                    )

            result["netcdf_geotiff_results"] = netcdf_geotiff_results
            result["netcdf_geotiff_counts"] = (
                summarize_netcdf_geotiff_results(netcdf_geotiff_results)
            )
        else:
            result["netcdf_clip_results"] = []
            result["netcdf_clip_metadata_path"] = None
            result["netcdf_clip_counts"] = {}
            result["netcdf_geotiff_results"] = []
            result["netcdf_geotiff_counts"] = {}
    else:
        result["clip_results"] = []
        result["clip_metadata_path"] = None
        result["clip_counts"] = {
            "clipped": 0,
            "skipped_existing": 0,
            "skipped_not_converted": 0,
            "skipped_not_geotiff": 0,
            "failed": 0,
        }
        result["netcdf_clip_results"] = []
        result["netcdf_clip_metadata_path"] = None
        result["netcdf_clip_counts"] = summarize_netcdf_clip_results([])
        result["netcdf_geotiff_results"] = []
        result["netcdf_geotiff_counts"] = {}

    if package_bands and _is_sentinel1_grd_package_request(collections):
        package_output_dir = Path(output_dir).parent / "packages"
        package_results: list[dict[str, Any]] = []

        for package_date in _dates_from_manifest(result):
            try:
                current_product_dirs = _product_dirs_from_manifest(
                    result,
                    collection="sentinel-1-grd",
                    date=package_date,
                )
                package_result = package_sentinel1_grd_date(
                    input_dir=output_dir,
                    date=package_date,
                    output_dir=package_output_dir,
                    add_valid_data_mask=False,
                    overwrite=overwrite,
                    target_grid=sentinel1_target_grid,
                    product_dirs=current_product_dirs or None,
                    polarizations=("VV", "VH"),
                    cleanup_source=cleanup_sentinel1_sources,
                    minimum_valid_coverage_percent=(
                        sentinel1_minimum_valid_coverage_percent
                    ),
                )
                package_results.append(package_result)
            except Exception as exc:
                package_results.append(
                    {
                        "status": "failed",
                        "date": package_date,
                        "package_count": 0,
                        "failed": 1,
                        "packages": [],
                        "failures": [
                            {
                                "status": "failed",
                                "error": str(exc),
                            }
                        ],
                    }
                )

        result["package_results"] = package_results
        result["package_counts"] = {
            "dates": len(package_results),
            "packages": sum(
                row.get("package_count", 0)
                for row in package_results
            ),
            "failed_dates": sum(
                1
                for row in package_results
                if row.get("status") == "failed"
            ),
            "failed_packages": sum(
                row.get("failed", 0)
                for row in package_results
            ),
            "source_product_dirs_deleted": sum(
                int(row.get("deleted_source_product_dir_count", 0) or 0)
                for row in package_results
            ),
        }

    if package_bands and _is_sentinel3_package_request(collections):
        package_output_dir = Path(output_dir).parent / "packages"
        package_results: list[dict[str, Any]] = []
        collection = collections[0].strip().lower()

        for package_date in _dates_from_manifest(result):
            try:
                current_product_dirs = _product_dirs_from_manifest(
                    result,
                    collection=collection,
                    date=package_date,
                )
                package_result = package_sentinel3_date(
                    input_dir=output_dir,
                    collection=collection,
                    date=package_date,
                    bbox=bbox,
                    output_dir=package_output_dir,
                    target_resolution_m=(
                        float(sentinel3_target_grid.get("resolution_m", 300.0))
                        if sentinel3_target_grid is not None
                        else 300.0
                    ),
                    target_epsg=None,
                    target_grid=sentinel3_target_grid,
                    overwrite=overwrite,
                    cleanup_source_netcdfs=True,
                    cleanup_source_products=True,
                    product_dirs=current_product_dirs or None,
                    mosaic_products=True,
                    minimum_valid_coverage_percent=(
                        sentinel3_minimum_valid_coverage_percent
                    ),
                )
                package_results.append(package_result)

            except Exception as exc:
                package_results.append(
                    {
                        "status": "failed",
                        "date": package_date,
                        "collection": collection,
                        "package_count": 0,
                        "failed": 1,
                        "packages": [],
                        "failures": [
                            {
                                "status": "failed",
                                "error": str(exc),
                            }
                        ],
                    }
                )

        result["package_results"] = package_results
        result["package_counts"] = {
            "dates": len(package_results),
            "packages": sum(
                row.get("package_count", 0)
                for row in package_results
            ),
            "failed_dates": sum(
                1
                for row in package_results
                if row.get("status") == "failed"
            ),
            "partial_dates": sum(
                1
                for row in package_results
                if row.get("status") == "partial"
            ),
            "failed_packages": sum(
                row.get("failed", 0)
                for row in package_results
            ),
            "source_netcdfs_deleted": sum(
                package.get("deleted_netcdf_count", 0)
                for row in package_results
                for package in row.get("packages", [])
            ),
            "source_netcdf_delete_failures": 0,
            "errors": [
                failure
                for row in package_results
                for failure in row.get("failures", [])
            ],
        }

    return result