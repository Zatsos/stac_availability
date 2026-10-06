from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from stac.config import (
    SENTINEL_2_NATIVE_10M_BANDS,
    SENTINEL_2_NATIVE_20M_BANDS,
    SENTINEL_2_NATIVE_60M_BANDS,
    SENTINEL_2_CLOUD_PROBABILITY_TOKEN,
)
from stac.download_journal import DownloadJournal
from stac.raster_clipper import build_clipped_output_path
from stac.s3_client import create_cdse_s3_client, get_cdse_bucket_name
from tqdm import tqdm


class S3DownloadError(RuntimeError):
    """Raised when S3 download fails."""


def sanitize_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_")


def is_s3_href(href: str) -> bool:
    if not href:
        return False

    parsed = urlparse(href)
    path = (parsed.path or href).lstrip("/")

    if parsed.scheme == "s3":
        return True

    lowered = path.lower()

    if "odata/" in lowered:
        return False

    if "Products(" in href or "Assets(" in href:
        return False

    if path.startswith("eodata/Sentinel-"):
        return True

    if path.startswith("Sentinel-"):
        return True

    return False


def extract_s3_key_from_href(href: str) -> str | None:
    if not href:
        return None

    if not is_s3_href(href):
        return None

    parsed = urlparse(href)

    if parsed.scheme == "s3":
        return parsed.path.lstrip("/")

    path = parsed.path or href
    path = path.lstrip("/")

    if path.startswith("eodata/"):
        return path.removeprefix("eodata/")

    return path


def extract_product_prefix_from_key(key: str) -> str | None:
    if not key:
        return None

    for marker in [".SAFE/", ".SEN3/"]:
        index = key.find(marker)
        if index != -1:
            return key[: index + len(marker)]

    for marker in [".SAFE", ".SEN3"]:
        index = key.find(marker)
        if index != -1:
            return key[: index + len(marker)] + "/"

    return None


def find_product_prefixes_for_item(item: dict[str, Any]) -> list[str]:
    assets = item.get("assets", {}) or {}
    prefixes: set[str] = set()

    for asset_info in assets.values():
        if not isinstance(asset_info, dict):
            continue

        href = asset_info.get("href")
        if not href:
            continue

        key = extract_s3_key_from_href(str(href))
        if not key:
            continue

        prefix = extract_product_prefix_from_key(key)
        if prefix:
            prefixes.add(prefix)

    return sorted(prefixes)


def list_s3_objects_under_prefix(
    bucket: str,
    prefix: str,
) -> list[dict[str, Any]]:
    s3 = create_cdse_s3_client()
    objects: list[dict[str, Any]] = []

    paginator = s3.get_paginator("list_objects_v2")

    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj.get("Key")

                if not key or key.endswith("/"):
                    continue

                objects.append(
                    {
                        "key": key,
                        "size_bytes": obj.get("Size"),
                        "last_modified": (
                            obj.get("LastModified").isoformat()
                            if obj.get("LastModified")
                            else None
                        ),
                    }
                )

    except Exception as exc:
        raise S3DownloadError(
            f"Failed to list s3://{bucket}/{prefix}: {exc}"
        ) from exc

    return objects


def normalize_key_for_filtering(key: str) -> str:
    return key.replace("\\", "/").lower()


def is_preview_or_browser_file(key: str) -> bool:
    lowered = normalize_key_for_filtering(key)

    blocked_parts = (
        "/html/",
        "/preview/",
        "/rep_info/",
        "/report/",
        "/reports/",
    )

    if any(part in lowered for part in blocked_parts):
        return True

    blocked_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".gif",
        ".pdf",
        ".html",
        ".htm",
        ".xsl",
    )

    if lowered.endswith(blocked_extensions):
        return True

    blocked_names = (
        "inspire.xml",
        "quicklook",
        "thumbnail",
        "preview",
    )

    if any(name in lowered for name in blocked_names):
        return True

    return False


def _parse_s2_img_band(filename: str) -> str | None:
    """
    Extract band/asset name from a Sentinel-2 IMG_DATA filename.

    Supports both L1C and L2A naming styles.

    Examples:
        T35SLV_20260610T085559_B10.jp2       -> B10
        T35SLV_20260610T085559_B02_10m.jp2   -> B02
        T35SLV_20260610T085559_SCL_20m.jp2   -> SCL
        T35SLV_20260610T085559_B8A_20m.jp2   -> B8A
    """
    stem = Path(filename).stem.upper()
    parts = stem.split("_")

    valid_pattern = re.compile(r"^(B[0-9]{2}|B8A|SCL|AOT|WVP)$")

    for candidate in reversed(parts):
        if valid_pattern.fullmatch(candidate):
            return candidate

    return None


def _s2_img_resolution(key: str) -> str | None:
    """Return the resolution folder name from an S2 IMG_DATA key, or None."""
    lowered = normalize_key_for_filtering(key)
    if "/r10m/" in lowered:
        return "r10m"
    if "/r20m/" in lowered:
        return "r20m"
    if "/r60m/" in lowered:
        return "r60m"
    return None


_S2_NATIVE_BY_RES = {
    "r10m": SENTINEL_2_NATIVE_10M_BANDS,
    "r20m": SENTINEL_2_NATIVE_20M_BANDS,
    "r60m": SENTINEL_2_NATIVE_60M_BANDS,
}


def _sentinel1_measurement_polarization(key: str) -> str | None:
    """Extract VV/VH/HH/HV from a Sentinel-1 measurement filename."""
    if "/measurement/" not in normalize_key_for_filtering(key):
        return None
    match = re.search(r"-(vv|vh|hh|hv)-", Path(key).name, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def should_keep_sentinel_1_object(
    key: str,
    requested_assets: set[str] | None = None,
) -> bool:
    """
    Keep only Sentinel-1 measurement rasters needed by the active workflow.

    Annotation/calibration/noise XML and manifest.safe are intentionally not
    downloaded for the compact VV/VH package.  If calibrated sigma0/gamma0
    products are required later, those metadata files must be restored.
    """
    lowered = normalize_key_for_filtering(key)
    if is_preview_or_browser_file(key):
        return False
    if "/measurement/" not in lowered or not lowered.endswith((".tif", ".tiff")):
        return False
    polarization = _sentinel1_measurement_polarization(key)
    if polarization is None:
        return False
    if requested_assets is not None and polarization not in requested_assets:
        return False
    return True

def shorten_sentinel1_file_name(file_name: str) -> str:
    """
    Shorten Sentinel-1 measurement and annotation file names.

    Examples:
        s1a-iw-grd-vh-20260302t161448-20260302t161513-063451-07f8af-002-cog.tiff
        -> s1a-iw-grd-vh.tiff

        calibration-s1a-iw-grd-vh-20260302t161448-20260302t161513-063451-07f8af-002-cog.xml
        -> calibration-s1a-iw-grd-vh.xml

        noise-s1a-iw-grd-vh-20260302t161448-20260302t161513-063451-07f8af-002-cog.xml
        -> noise-s1a-iw-grd-vh.xml

        rfi-s1a-iw-grd-vh-20260302t161448-20260302t161513-063451-07f8af-002-cog.xml
        -> rfi-s1a-iw-grd-vh.xml
    """
    path = Path(file_name)
    stem = path.stem
    suffix = path.suffix

    measurement_match = re.match(
        r"^(s1[a-z0-9]+-[a-z0-9]+-grd-(vv|vh|hh|hv))(?:-.*)?$",
        stem,
        flags=re.IGNORECASE,
    )

    if measurement_match:
        return f"{measurement_match.group(1).lower()}{suffix}"

    annotation_match = re.match(
        r"^(calibration|noise|rfi)-(s1[a-z0-9]+-[a-z0-9]+-grd-(vv|vh|hh|hv))(?:-.*)?$",
        stem,
        flags=re.IGNORECASE,
    )

    if annotation_match:
        prefix = annotation_match.group(1).lower()
        base_name = annotation_match.group(2).lower()
        return f"{prefix}-{base_name}{suffix}"

    return file_name

def parse_sentinel1_item_id(item_id: str) -> dict[str, str]:
    """
    Parse Sentinel-1 item id.

    Example:
        S1A_IW_GRDH_1SDV_20260302T161448_20260302T161513_063451_07F8AF_EF83_COG

    Returns:
        mission: S1
        platform: S1A
        mode: IW
        product: GRD or SLC
    """
    parts = item_id.split("_")

    platform = parts[0] if len(parts) > 0 else "S1"
    mode = parts[1] if len(parts) > 1 else "IW"
    product_type = parts[2] if len(parts) > 2 else "GRD"

    if "GRD" in product_type:
        product = "GRD"
    elif "SLC" in product_type:
        product = "SLC"
    else:
        product = product_type

    return {
        "mission": "S1",
        "platform": platform,
        "mode": mode,
        "product": product,
    }


def build_short_sentinel1_product_folder_name(
    item_id: str,
    index: int,
) -> str:
    """
    Build short Sentinel-1 product folder name.

    Example:
        S1_IW_GRD_00
    """
    parsed = parse_sentinel1_item_id(item_id)

    return (
        f"{parsed['mission']}_"
        f"{parsed['mode']}_"
        f"{parsed['product']}_"
        f"{index:02d}"
    )


def parse_sentinel2_item_id(item_id: str) -> dict[str, str]:
    """
    Parse Sentinel-2 item id.

    Example:
        S2B_MSIL2A_20260610T085559_N0512_R007_T35SLV_20260610T111844

    Returns:
        mission: S2
        platform: S2B
        level: L1C or L2A
        tile: T35SLV
    """
    parts = item_id.split("_")

    platform = parts[0] if len(parts) > 0 else "S2"
    product_type = parts[1] if len(parts) > 1 else "MSIL2A"

    if "L2A" in product_type:
        level = "L2A"
    elif "L1C" in product_type:
        level = "L1C"
    else:
        level = "S2"

    tile = "TUNKNOWN"
    for part in parts:
        if re.fullmatch(r"T[0-9]{2}[A-Z]{3}", part):
            tile = part
            break

    return {
        "mission": "S2",
        "platform": platform,
        "level": level,
        "tile": tile,
    }


def build_short_sentinel2_product_folder_name(
    item_id: str,
    index: int,
) -> str:
    """
    Build short Sentinel-2 product folder name.

    Examples:
        S2_T35SLV_L1C_00
        S2_T35SLV_L2A_00
    """
    parsed = parse_sentinel2_item_id(item_id)

    return (
        f"{parsed['mission']}_"
        f"{parsed['tile']}_"
        f"{parsed['level']}_"
        f"{index:02d}"
    )


def shorten_sentinel2_granule_folder_name(
    folder_name: str,
    item_id: str,
) -> str:
    """
    Shorten Sentinel-2 granule folder name.

    Examples:
        L1C_T35SLV_A048367_20260610T090...
        -> L1C_T35SLV

        L2A_T35SLV_A048367_20260610T090...
        -> L2A_T35SLV
    """
    parsed = parse_sentinel2_item_id(item_id)

    if folder_name.startswith(("L1C_", "L2A_")):
        return f"{parsed['level']}_{parsed['tile']}"

    return folder_name



def _is_sentinel2_cloud_probability_object(key: str) -> bool:
    """
    Return True only for the retained L2A cloud-probability raster.

    Current retained source:
        MSK_CLDPRB_20m.(jp2|tif|tiff)

    The 60 m duplicate and all other QI_DATA raster masks are skipped.
    """
    lowered = normalize_key_for_filtering(key)
    filename = Path(lowered).name.upper()

    return (
        SENTINEL_2_CLOUD_PROBABILITY_TOKEN in filename
        and lowered.endswith((".jp2", ".tif", ".tiff"))
    )

def should_keep_sentinel_2_object(
    collection: str,
    key: str,
    requested_assets: set[str] | None = None,
) -> bool:
    """
    Keep only Sentinel-2 files that are useful to the active workflow.

    IMG_DATA:
        requested/native spectral bands and SCL.

    QI_DATA:
        - XML metadata/quality reports;
        - L2A MSK_CLDPRB_20m cloud-probability raster only.

    Other detector/quality/snow/cloud raster masks are intentionally skipped.

    requested_assets: normalized uppercase set of band names to include,
                      or None meaning "all native-resolution bands".
    """
    lowered = normalize_key_for_filtering(key)

    if is_preview_or_browser_file(key):
        return False

    filename = Path(lowered).name
    if filename.startswith("tci_") or "_tci_" in filename or "_tci." in filename:
        return False

    if "_pvi." in filename or filename.endswith("pvi.jp2") or filename.endswith("pvi.tif"):
        return False

    if "/granule/" in lowered and "/img_data/" in lowered:
        if lowered.endswith((".jp2", ".tif", ".tiff")):
            res = _s2_img_resolution(key)
            band = _parse_s2_img_band(Path(key).name)

            # Apply requested-asset filter.
            # This must work for both:
            #   L1C: T35SLV_20260610T085559_B10.jp2
            #   L2A: T35SLV_20260610T085559_B02_10m.jp2
            if requested_assets is not None:
                if band is None:
                    return False

                if band not in requested_assets:
                    return False

            if res is not None and band is not None:
                native = _S2_NATIVE_BY_RES.get(res)

                # Skip bands that are not native to this resolution folder
                # because those are ESA-resampled duplicates.
                if native is not None and band not in native:
                    return False

            return True

    # QI_DATA is intentionally strict in package/download workflows:
    # keep useful XML reports plus one L2A per-pixel cloud-probability raster.
    # Detector-footprint, generic quality, snow-probability and other raster
    # masks are not used by the current package/index/persistence pipeline.
    if "/granule/" in lowered and "/qi_data/" in lowered:
        if lowered.endswith(".xml"):
            return True

        if (
            collection.strip().lower() == "sentinel-2-l2a"
            and _is_sentinel2_cloud_probability_object(key)
        ):
            return True

        return False

    # Core metadata: always keep.
    if "/granule/" in lowered and lowered.endswith("mtd_tl.xml"):
        return True

    if lowered.endswith("mtd_msil1c.xml"):
        return True

    if lowered.endswith("mtd_msil2a.xml"):
        return True

    if lowered.endswith("manifest.safe"):
        return True

    return False


SENTINEL3_OLCI_L1_NTC_COLLECTION = "sentinel-3-olci-1-efr-ntc"
OLCI_L1_RADIANCE_NC_PATTERN = re.compile(
    r"^Oa(?:0[1-9]|1[0-9]|2[01])_radiance\.nc$",
    flags=re.IGNORECASE,
)


def should_keep_sentinel_3_object(collection: str, key: str) -> bool:
    """Keep only the compact OLCI Level-1 EFR NTC source set.

    Science data:
        Oa01_radiance.nc ... Oa21_radiance.nc

    Temporary support:
        geo_coordinates.nc is required to clip/georeference the swath.

    Provenance:
        xfdumanifest.xml is tiny and retained with the package metadata.

    Everything else is rejected from the FINAL product download, including
    quality flags, masks, tie grids, instrument/meteo files, uncertainty-only
    files, and all non-OLCI-L1 Sentinel-3 products. Cloud-aware OLCI selection
    may fetch qualityFlags.nc + geo_coordinates.nc separately into a temporary
    directory; those probe files never enter this manifest or the final dataset.
    """
    if collection.strip().lower() != SENTINEL3_OLCI_L1_NTC_COLLECTION:
        return False

    if is_preview_or_browser_file(key):
        return False

    filename = Path(key).name

    if OLCI_L1_RADIANCE_NC_PATTERN.fullmatch(filename):
        return True

    if filename.lower() == "geo_coordinates.nc":
        return True

    if filename.lower() == "xfdumanifest.xml":
        return True

    return False



def should_keep_s3_object(
    collection: str,
    key: str,
    requested_assets: set[str] | None = None,
) -> bool:
    """
    Mission-specific S3 object filter.

    requested_assets is applied to Sentinel-1/2. Sentinel-3 uses a fixed compact OLCI L1 source set.
    """
    collection = collection.lower()

    if collection.startswith("sentinel-1"):
        return should_keep_sentinel_1_object(
            key=key,
            requested_assets=requested_assets,
        )

    if collection.startswith("sentinel-2"):
        return should_keep_sentinel_2_object(
            collection=collection,
            key=key,
            requested_assets=requested_assets,
        )

    if collection.startswith("sentinel-3"):
        return should_keep_sentinel_3_object(collection, key)


    return False


def build_full_product_output_path(
    output_dir: str | Path,
    collection: str,
    date: str,
    item_id: str,
    product_prefix: str,
    key: str,
    product_folder_name: str | None = None,
) -> Path:
    relative_path = key.removeprefix(product_prefix).lstrip("/")

    if not relative_path:
        relative_path = Path(key).name

    relative_parts = [
        part
        for part in relative_path.split("/")
        if part
    ]

    collection_lower = collection.lower()

    if product_folder_name is None:
        product_folder_name = sanitize_filename(item_id)

    safe_parts: list[str] = []

    for index, part in enumerate(relative_parts):
        cleaned_part = sanitize_filename(part)
        if collection_lower.startswith("sentinel-1"):
            cleaned_part = sanitize_filename(
                shorten_sentinel1_file_name(part)
            )
        if collection_lower in {"sentinel-2-l1c", "sentinel-2-l2a"}:
            previous_part = relative_parts[index - 1] if index > 0 else ""

            if previous_part.upper() == "GRANULE":
                cleaned_part = sanitize_filename(
                    shorten_sentinel2_granule_folder_name(
                        folder_name=part,
                        item_id=item_id,
                    )
                )

        safe_parts.append(cleaned_part)

    return (
        Path(output_dir)
        / sanitize_filename(collection)
        / sanitize_filename(date)
        / sanitize_filename(product_folder_name)
        / Path(*safe_parts)
    )


def build_s3_download_manifest(
    raw_items: list[dict[str, Any]],
    requested_assets: list[str] | None = None,
    output_dir: str | Path = "output/downloads",
) -> list[dict[str, Any]]:
    """
    Build an S3 download manifest applying native-resolution deduplication
    and optional asset filtering for Sentinel-2.
    """
    # Convert to normalized uppercase set for O(1) lookup; None = no filter.
    requested_set: set[str] | None = (
        {a.strip().upper() for a in requested_assets}
        if requested_assets
        else None
    )


    manifest: list[dict[str, Any]] = []
    bucket = get_cdse_bucket_name()
    seen_keys: set[str] = set()

    sentinel1_items_by_date: dict[str, list[str]] = {}
    sentinel2_items_by_date: dict[str, list[str]] = {}

    for item in raw_items:
        collection = item.get("collection", "unknown")
        item_id = item.get("id", "unknown")

        properties = item.get("properties", {}) or {}
        datetime_value = properties.get("datetime", "")
        date = datetime_value[:10] if datetime_value else "unknown-date"

        collection_lower = collection.lower()

        if collection_lower.startswith("sentinel-1"):
            sentinel1_items_by_date.setdefault(date, [])
            if item_id not in sentinel1_items_by_date[date]:
                sentinel1_items_by_date[date].append(item_id)

        if collection_lower in {"sentinel-2-l1c", "sentinel-2-l2a"}:
            sentinel2_items_by_date.setdefault(date, [])
            if item_id not in sentinel2_items_by_date[date]:
                sentinel2_items_by_date[date].append(item_id)

    sentinel1_folder_names: dict[tuple[str, str], str] = {}
    sentinel2_folder_names: dict[tuple[str, str], str] = {}

    for date, item_ids in sentinel1_items_by_date.items():
        for index, item_id in enumerate(sorted(item_ids)):
            sentinel1_folder_names[(date, item_id)] = (
                build_short_sentinel1_product_folder_name(
                    item_id=item_id,
                    index=index,
                )
            )

    for date, item_ids in sentinel2_items_by_date.items():
        for index, item_id in enumerate(sorted(item_ids)):
            sentinel2_folder_names[(date, item_id)] = (
                build_short_sentinel2_product_folder_name(
                    item_id=item_id,
                    index=index,
                )
            )

    for item in raw_items:
        collection = item.get("collection", "unknown")
        item_id = item.get("id", "unknown")

        properties = item.get("properties", {}) or {}
        datetime_value = properties.get("datetime", "")
        date = datetime_value[:10] if datetime_value else "unknown-date"

        collection_lower = collection.lower()
        product_prefixes = find_product_prefixes_for_item(item)

        for product_prefix in product_prefixes:
            objects = list_s3_objects_under_prefix(
                bucket=bucket,
                prefix=product_prefix,
            )

            for obj in objects:
                key = obj["key"]

                if key in seen_keys:
                    continue

                if not should_keep_s3_object(
                    collection=collection,
                    key=key,
                    requested_assets=requested_set,
                ):
                    continue

                seen_keys.add(key)

                product_folder_name = None

                if collection_lower.startswith("sentinel-1"):
                    product_folder_name = sentinel1_folder_names.get(
                        (date, item_id),
                        sanitize_filename(item_id),
                    )

                if collection_lower in {"sentinel-2-l1c", "sentinel-2-l2a"}:
                    product_folder_name = sentinel2_folder_names.get(
                        (date, item_id),
                        sanitize_filename(item_id),
                    )

                output_path = build_full_product_output_path(
                    product_folder_name=product_folder_name,
                    output_dir=output_dir,
                    collection=collection,
                    date=date,
                    item_id=item_id,
                    product_prefix=product_prefix,
                    key=key,
                )

                manifest.append(
                    {
                        "collection": collection,
                        "date": date,
                        "item_id": item_id,
                        "asset_name": Path(key).name,
                        "href": f"s3://{bucket}/{key}",
                        "bucket": bucket,
                        "key": key,
                        "product_prefix": product_prefix,
                        "output_path": str(output_path),
                        "size_bytes": obj.get("size_bytes"),
                        "last_modified": obj.get("last_modified"),
                    }
                )

    return manifest


def _format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "unknown size"
    if size_bytes < 1_024:
        return f"{size_bytes} B"
    if size_bytes < 1_024 ** 2:
        return f"{size_bytes / 1_024:.1f} KB"
    if size_bytes < 1_024 ** 3:
        return f"{size_bytes / 1_024 ** 2:.1f} MB"
    return f"{size_bytes / 1_024 ** 3:.2f} GB"


def _resolve_actual_output_path(output_path: Path) -> Path:
    """
    Resolve the real current on-disk location of a previously-downloaded
    asset, accounting for later in-place transforms:
        JP2 -> GeoTIFF (source deleted)      via convert_jp2_to_geotiff
        TIF -> TIF_clipped (source deleted)  via clip_geotiff_to_bbox

    Uses build_clipped_output_path -- the same function clipping actually
    calls -- rather than a naive suffix-swap. Clipped filenames are
    shortened (tile/timestamp prefix stripped, see raster_clipper.py), so
    a naive f"{stem}_clipped.tif" construction never matches the real file
    for a Sentinel-2/Sentinel-1 asset, since virtually all of them have
    that prefix. This exact mismatch caused real "Input file does not
    exist" failures on already-fully-processed November 2025 data
    (found 2026-07-29) -- a previous version of this resolver got it
    right; it was lost/simplified in a later rewrite of this file.
    Falls back to output_path itself if nothing transformed exists yet.
    """
    suffix = output_path.suffix.lower()

    if suffix in {".jp2", ".j2k", ".j2c"}:
        tif_path = output_path.with_suffix(".tif")
        clipped_tif = build_clipped_output_path(tif_path)
        if clipped_tif.exists():
            return clipped_tif
        if tif_path.exists():
            return tif_path

    if suffix in {".tif", ".tiff"}:
        clipped = build_clipped_output_path(output_path)
        if clipped.exists():
            return clipped

    return output_path


def download_s3_object(
    bucket: str,
    key: str,
    output_path: Path,
    overwrite: bool = False,
    total_size: int | None = None,
    verbose: bool = False,
    journal: DownloadJournal | None = None,
    s3_client: Any | None = None,
    transfer_config: Any | None = None,
) -> dict[str, Any]:
    """
    Download one S3 object.

    Downloads to a temporary .part file first; renames to the final path on
    success so interrupted downloads never leave corrupt files behind.
    """
    # Journal check (fastest path — avoids filesystem stat calls). Still
    # resolves + verifies rather than blindly trusting the journal, since a
    # stale/copied journal pointing at a since-transformed-or-deleted path
    # is exactly the failure mode this function exists to prevent.
    if journal and not overwrite and journal.is_completed(key):
        resolved = _resolve_actual_output_path(output_path)
        if resolved.exists():
            return {
                "status": "skipped_existing",
                "bucket": bucket,
                "key": key,
                "output_path": str(resolved),
                "size_bytes": resolved.stat().st_size,
            }

    # Filesystem checks (journal absent/stale, or this key wasn't in it).
    if not overwrite:
        resolved = _resolve_actual_output_path(output_path)
        if resolved.exists():
            return {
                "status": "skipped_existing",
                "bucket": bucket,
                "key": key,
                "output_path": str(resolved),
                "size_bytes": resolved.stat().st_size,
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    s3 = s3_client or create_cdse_s3_client()
    filename = Path(key).name
    transfer_options = {"Config": transfer_config} if transfer_config is not None else {}
    part_path = Path(str(output_path) + ".part")

    try:
        if verbose:
            with tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"  {filename[:56]}",
                ncols=90,
                leave=True,
            ) as pbar:
                s3.download_file(
                    Bucket=bucket,
                    Key=key,
                    Filename=str(part_path),
                    Callback=pbar.update,
                    **transfer_options,
                )
        else:
            s3.download_file(
                Bucket=bucket,
                Key=key,
                Filename=str(part_path),
                **transfer_options,
            )

        # Atomic rename: final file only appears once download is complete.
        try:
            part_path.rename(output_path)
        except OSError:
            shutil.move(str(part_path), str(output_path))

        if journal:
            journal.mark_completed(key, str(output_path))

    except Exception as exc:
        part_path.unlink(missing_ok=True)
        raise S3DownloadError(
            f"Failed to download s3://{bucket}/{key} -> {output_path}: {exc}"
        ) from exc

    return {
        "status": "downloaded",
        "bucket": bucket,
        "key": key,
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size if output_path.exists() else None,
    }


def download_manifest(
    manifest: list[dict[str, Any]],
    overwrite: bool = False,
    verbose: bool = False,
    journal: DownloadJournal | None = None,
) -> list[dict[str, Any]]:
    """
    Download all records in a manifest.
    """
    results: list[dict[str, Any]] = []

    total_files = len(manifest)
    total_bytes = sum(r.get("size_bytes") or 0 for r in manifest)

    if verbose:
        sep = "─" * 72
        print(f"\n{sep}")
        print(
            f"  Downloading {total_files} file(s)"
            f"   Total: {_format_size(total_bytes)}"
        )
        if journal and journal.completed_count > 0:
            print(f"  Resuming: {journal.completed_count} file(s) already completed.")
        print(sep)

    for i, record in enumerate(manifest, 1):
        size_bytes = record.get("size_bytes")

        if verbose:
            print(f"\n[{i}/{total_files}]  {record.get('item_id', '')}")
            print(
                f"         Collection : {record.get('collection', '')}"
                f"  |  Date : {record.get('date', '')}"
                f"  |  Size : {_format_size(size_bytes)}"
            )
            print(f"         Asset      : {record.get('asset_name', '')}")

        try:
            result = download_s3_object(
                bucket=record["bucket"],
                key=record["key"],
                output_path=Path(record["output_path"]),
                overwrite=overwrite,
                total_size=size_bytes,
                verbose=verbose,
                journal=journal,
            )

            if verbose and result["status"] == "skipped_existing":
                print("         → Already exists, skipping.")

            result.update(
                {
                    "collection": record["collection"],
                    "date": record["date"],
                    "item_id": record["item_id"],
                    "asset_name": record["asset_name"],
                    "product_prefix": record.get("product_prefix"),
                }
            )
            results.append(result)

        except Exception as exc:
            if verbose:
                print(f"         → FAILED: {exc}")

            results.append(
                {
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
            )

    if verbose:
        print(f"\n{'─' * 72}")

    return results