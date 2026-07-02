from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from stac.s3_client import create_cdse_s3_client, get_cdse_bucket_name
from tqdm import tqdm


class S3DownloadError(RuntimeError):
    """Raised when S3 download fails."""


def sanitize_filename(value: str) -> str:
    """
    Make a safe folder/file name.
    """
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_")


def is_s3_href(href: str) -> bool:
    """
    Return True only for hrefs that point to CDSE S3/eodata objects.

    OData links are ignored.
    """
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
    """
    Convert a STAC asset href into an S3 object key.
    """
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
    """
    Extract the product folder prefix from an S3 object key.

    Examples:
      Sentinel-1/.../PRODUCT.SAFE/measurement/vv.tiff
      -> Sentinel-1/.../PRODUCT.SAFE/

      Sentinel-3/.../PRODUCT.SEN3/file.nc
      -> Sentinel-3/.../PRODUCT.SEN3/
    """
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
    """
    Find unique S3 product folder prefixes for one STAC item.
    """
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
    """
    List every object under an S3 product prefix.
    """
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
    """
    Normalize an S3 key for filtering decisions.
    """
    return key.replace("\\", "/").lower()


def is_preview_or_browser_file(key: str) -> bool:
    """
    Return True for files/folders that are mainly human preview/browser/report content.
    """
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


def should_keep_sentinel_1_object(key: str) -> bool:
    """
    Keep Sentinel-1 GRD/SLC scientific measurement and metadata files.
    """
    lowered = normalize_key_for_filtering(key)

    if is_preview_or_browser_file(key):
        return False

    if "/measurement/" in lowered and lowered.endswith((".tif", ".tiff")):
        return True

    if lowered.endswith("/manifest.safe") or lowered.endswith("manifest.safe"):
        return True

    if "/annotation/" in lowered and lowered.endswith(".xml"):
        return True

    return False


def should_keep_sentinel_2_object(key: str) -> bool:
    """
    Keep Sentinel-2 L1C/L2A useful raster, mask, and metadata files.
    """
    lowered = normalize_key_for_filtering(key)

    if is_preview_or_browser_file(key):
        return False

    # Drop duplicate display-oriented true-colour images.
    # TCI can be regenerated from B04/B03/B02.
    filename = Path(lowered).name
    if filename.startswith("tci_") or "_tci_" in filename:
        return False
    if "_pvi." in filename or filename.endswith("pvi.jp2") or filename.endswith("pvi.tif"):
        return False

    # Main imagery and masks.
    if "/granule/" in lowered and "/img_data/" in lowered:
        if lowered.endswith((".jp2", ".tif", ".tiff")):
            return True

    # Quality masks and quality indicators.
    if "/granule/" in lowered and "/qi_data/" in lowered:
        return True

    # Core tile/granule metadata.
    if "/granule/" in lowered and lowered.endswith("mtd_tl.xml"):
        return True

    # Core product metadata.
    if lowered.endswith("mtd_msil1c.xml"):
        return True

    if lowered.endswith("mtd_msil2a.xml"):
        return True

    if lowered.endswith("manifest.safe"):
        return True

    return False


def should_keep_sentinel_3_object(key: str) -> bool:
    """
    Keep Sentinel-3 scientific NetCDF files and product manifest.
    """
    lowered = normalize_key_for_filtering(key)

    if is_preview_or_browser_file(key):
        return False

    if lowered.endswith(".nc"):
        return True

    if lowered.endswith("xfdumanifest.xml"):
        return True

    if lowered.endswith("manifest.safe"):
        return True

    return False


def should_keep_s3_object(collection: str, key: str) -> bool:
    """
    Mission-specific S3 object filter.

    Returns True if the object should be included in the download manifest.
    """
    collection = collection.lower()

    if collection.startswith("sentinel-1"):
        return should_keep_sentinel_1_object(key)

    if collection.startswith("sentinel-2"):
        return should_keep_sentinel_2_object(key)

    if collection.startswith("sentinel-3"):
        return should_keep_sentinel_3_object(key)

    # Conservative default: skip unknown products until rules are defined.
    return False

def build_full_product_output_path(
    output_dir: str | Path,
    collection: str,
    date: str,
    item_id: str,
    product_prefix: str,
    key: str,
) -> Path:
    """
    Build a local output path while preserving internal product structure.
    """
    relative_path = key.removeprefix(product_prefix).lstrip("/")

    if not relative_path:
        relative_path = Path(key).name

    safe_parts = [
        sanitize_filename(part)
        for part in relative_path.split("/")
        if part
    ]

    return (
        Path(output_dir)
        / sanitize_filename(collection)
        / sanitize_filename(date)
        / sanitize_filename(item_id)
        / Path(*safe_parts)
    )


def build_s3_download_manifest(
    raw_items: list[dict[str, Any]],
    requested_assets: list[str] | None = None,
    output_dir: str | Path = "output/downloads",
) -> list[dict[str, Any]]:
    """
    Build a full-product S3 download manifest.

    requested_assets is intentionally ignored for S3 full-product download.
    """
    del requested_assets

    manifest: list[dict[str, Any]] = []
    bucket = get_cdse_bucket_name()
    seen_keys: set[str] = set()

    for item in raw_items:
        collection = item.get("collection", "unknown")
        item_id = item.get("id", "unknown")

        properties = item.get("properties", {}) or {}
        datetime_value = properties.get("datetime", "")
        date = datetime_value[:10] if datetime_value else "unknown-date"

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

                if not should_keep_s3_object(collection=collection, key=key):
                    continue

                seen_keys.add(key)

                output_path = build_full_product_output_path(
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


def download_s3_object(
    bucket: str,
    key: str,
    output_path: Path,
    overwrite: bool = False,
    total_size: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Download one S3 object.
    """
    if output_path.exists() and not overwrite:
        return {
            "status": "skipped_existing",
            "bucket": bucket,
            "key": key,
            "output_path": str(output_path),
            "size_bytes": output_path.stat().st_size,
        }

    if not overwrite:
        suffix = output_path.suffix.lower()
        # JP2 was converted to TIF and source deleted — check both converted and clipped paths
        if suffix in {".jp2", ".j2k", ".j2c"}:
            tif_path = output_path.with_suffix(".tif")
            if tif_path.exists():
                return {"status": "skipped_existing", "bucket": bucket, "key": key, "output_path": str(output_path), "size_bytes": None}
            clipped_tif = tif_path.with_name(f"{tif_path.stem}_clipped.tif")
            if clipped_tif.exists():
                return {"status": "skipped_existing", "bucket": bucket, "key": key, "output_path": str(output_path), "size_bytes": None}
        # TIF was clipped and full-size source deleted — check for _clipped version
        if suffix in {".tif", ".tiff"}:
            clipped = output_path.with_name(f"{output_path.stem}_clipped{output_path.suffix}")
            if clipped.exists():
                return {"status": "skipped_existing", "bucket": bucket, "key": key, "output_path": str(output_path), "size_bytes": None}

    output_path.parent.mkdir(parents=True, exist_ok=True)

    s3 = create_cdse_s3_client()
    filename = Path(key).name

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
            try:
                s3.download_file(
                    Bucket=bucket,
                    Key=key,
                    Filename=str(output_path),
                    Callback=pbar.update,
                )
            except Exception as exc:
                raise S3DownloadError(
                    f"Failed to download s3://{bucket}/{key} -> {output_path}: {exc}"
                ) from exc
    else:
        try:
            s3.download_file(
                Bucket=bucket,
                Key=key,
                Filename=str(output_path),
            )
        except Exception as exc:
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