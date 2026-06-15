from __future__ import annotations

from typing import Any
from stac.geotiff_converter import convert_download_results_to_geotiffs
from stac.client import search_stac_items
from stac.parser import normalize_stac_items
from stac.validation import validate_availability_request
from stac.s3_downloader import build_s3_download_manifest, download_manifest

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


def get_available_dates(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    requested_assets: list[str] | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """
    Main service function.

    This is the function the future team pipeline should call.
    """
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

    normalized_records = normalize_stac_items(
        items=raw_items,
        requested_assets=requested_assets,
    )

    grouped = group_availability(normalized_records)
    summary = build_summary(grouped)

    return {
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

def get_available_assets_by_date(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collection: str,
    requested_assets: list[str] | None = None,
    include_processing_assets: bool = True,
    use_datetime: bool = False,
    limit: int = 100,
) -> dict[str, list[str]]:
    """
    Return a simplified dictionary of available assets by date.
    This function is an adapter around get_available_dates(...).
    It is intended for the specific requirement:
        Input:
            bbox
            timeframe
            mission/product type
        Output:
            {
                "2026-03-03": ["B02", "B03", "B04", "B08"],
                "2026-03-05": ["B02", "B03", "B04", "B08"],
            }

    Args:
        bbox:
            Bounding box in EPSG:4326:
            [min_lon, min_lat, max_lon, max_lat]
        start_date:
            Start date in YYYY-MM-DD format.
        end_date:
            End date in YYYY-MM-DD format.
        collection:
            Single STAC collection/product type, for example:
            "sentinel-2-l1c"
            "sentinel-1-grd"
            "sentinel-1-slc"
        requested_assets:
            Optional requested bands/channels/assets.
            If provided, the output values contain only the available requested assets.
            If not provided, the output values contain all available catalogue assets.
        include_processing_assets:
            If True, include available processing assets such as DATAMASK
            when they were requested.
        use_datetime:
            If False, keys are date-only:
                "2026-03-03"
            If True, keys are acquisition datetimes:
                "2026-03-03T09:20:31.025000Z"
        limit:
            STAC page size.
    Returns:
        Dictionary where:
            key   = date or datetime
            value = sorted list of available assets
    """
    result = get_available_dates(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=[collection],
        requested_assets=requested_assets,
        limit=limit,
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
) -> dict[str, Any]:
    """
    Search STAC, build an S3 download manifest, and optionally download assets.

    This function uses raw STAC item assets, not normalized/conceptual assets.
    """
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

    manifest = build_s3_download_manifest(
        raw_items=raw_items,
        requested_assets=requested_assets,
        output_dir=output_dir,
    )

    result: dict[str, Any] = {
        "request": {
            "bbox": bbox,
            "start_date": start_date,
            "end_date": end_date,
            "collections": collections,
            "requested_assets": requested_assets or [],
            "output_dir": output_dir,
            "dry_run": dry_run,
            "overwrite": overwrite,
            "convert_to_geotiff": convert_to_geotiff,
            "delete_source_jp2": delete_source_jp2,
        },
        "counts": {
            "raw_items": len(raw_items),
            "manifest_records": len(manifest),
        },
        "manifest": manifest,
    }

    if dry_run:
        result["download_results"] = []
        return result

    download_results = download_manifest(
        manifest=manifest,
        overwrite=overwrite,
    )

    result["download_results"] = download_results
    result["download_counts"] = {
        "downloaded": sum(1 for row in download_results if row["status"] == "downloaded"),
        "skipped_existing": sum(
            1 for row in download_results if row["status"] == "skipped_existing"
        ),
        "failed": sum(1 for row in download_results if row["status"] == "failed"),
    }
    
    if convert_to_geotiff:
        conversion_results = convert_download_results_to_geotiffs(
            download_results=download_results,
            overwrite=overwrite,
            delete_source=delete_source_jp2,
        )

        result["conversion_results"] = conversion_results
        result["conversion_counts"] = {
            "converted": sum(
                1 for row in conversion_results if row["status"] == "converted"
            ),
            "skipped_existing": sum(
                1 for row in conversion_results if row["status"] == "skipped_existing"
            ),
            "skipped_not_jp2": sum(
                1 for row in conversion_results if row["status"] == "skipped_not_jp2"
            ),
            "skipped_download_failed": sum(
                1 for row in conversion_results if row["status"] == "skipped_download_failed"
            ),
            "failed": sum(
                1 for row in conversion_results if row["status"] == "failed"
            ),
        }
    else:
        result["conversion_results"] = []
        result["conversion_counts"] = {}

    return result