from __future__ import annotations

import re
from datetime import date as date_type
from typing import Any, Callable, Sequence

from stac.service import (
    download_available_assets_from_s3,
    get_available_assets_by_date,
)
from stac.local_inventory import print_local_stac_report


BBox = Sequence[float]
DateValue = str | date_type
AssetInput = str | Sequence[str] | None


SENTINEL_1_MISSIONS: dict[str, str] = {
    "GRD": "sentinel-1-grd",
    "SLC": "sentinel-1-slc",
}

SENTINEL_2_MISSIONS: dict[str, str] = {
    "COMBINED": "sentinel-2",
    "VIRTUAL": "sentinel-2",
    "L1C": "sentinel-2-l1c",
    "L2A": "sentinel-2-l2a",
}

SENTINEL_3_PRODUCTS: dict[str, str] = {
    "OLCI-L1": "sentinel-3-olci-1-efr-ntc",
    "OLCI-L1-NTC": "sentinel-3-olci-1-efr-ntc",
    "OLCI-L1-NRT": "sentinel-3-olci-1-efr-nrt",
    "OLCI-L2-LAND": "sentinel-3-olci-2-lfr-ntc",
    "OLCI-L2-LAND-NTC": "sentinel-3-olci-2-lfr-ntc",
    "OLCI-L2-LAND-NRT": "sentinel-3-olci-2-lfr-nrt",
    "OLCI-L2-WATER": "sentinel-3-olci-2-wfr-ntc",
    "OLCI-L2-WATER-NTC": "sentinel-3-olci-2-wfr-ntc",
    "OLCI-L2-WATER-NRT": "sentinel-3-olci-2-wfr-nrt",
    "SLSTR-L1": "sentinel-3-sl-1-rbt-ntc",
    "SLSTR-L1-NTC": "sentinel-3-sl-1-rbt-ntc",
    "SLSTR-L1-NRT": "sentinel-3-sl-1-rbt-nrt",
}


def _normalize_bbox(bbox: BBox) -> list[float]:
    try:
        values = [float(value) for value in bbox]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "bbox must contain four numeric values: "
            "[min_lon, min_lat, max_lon, max_lat]."
        ) from exc

    if len(values) != 4:
        raise ValueError(
            "bbox must contain exactly four values: "
            "[min_lon, min_lat, max_lon, max_lat]."
        )

    min_lon, min_lat, max_lon, max_lat = values

    if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
        raise ValueError("Longitude values must be between -180 and 180.")

    if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
        raise ValueError("Latitude values must be between -90 and 90.")

    if min_lon >= max_lon:
        raise ValueError("min_lon must be smaller than max_lon.")

    if min_lat >= max_lat:
        raise ValueError("min_lat must be smaller than max_lat.")

    return values


def _normalize_date(value: DateValue) -> str:
    if isinstance(value, date_type):
        return value.isoformat()

    normalized = str(value).strip()

    try:
        return date_type.fromisoformat(normalized).isoformat()
    except ValueError as exc:
        raise ValueError("date must use YYYY-MM-DD format.") from exc


def _normalize_choice(
    value: str,
    choices: dict[str, str],
    field_name: str,
) -> tuple[str, str]:
    key = str(value).strip().upper().replace("_", "-")

    if key not in choices:
        valid = ", ".join(sorted(choices))
        raise ValueError(
            f"Unsupported {field_name}: {value!r}. "
            f"Valid values: {valid}"
        )

    return key, choices[key]


def _normalize_assets(assets: AssetInput) -> list[str] | None:
    """
    Normalize the notebook equivalent of CLI --assets.

    Accepted examples:
        None
        "ALL"
        "VV VH"
        "B02,B03,B04"
        ["B02", "B03", "B04"]
        ["10m", "SCL"]

    None or ALL means no asset filter.
    """
    if assets is None:
        return None

    if isinstance(assets, str):
        values = [
            token
            for token in re.split(r"[\s,]+", assets.strip())
            if token
        ]
    else:
        values = [
            str(value).strip()
            for value in assets
            if str(value).strip()
        ]

    if not values:
        return None

    if any(value.upper() == "ALL" for value in values):
        return None

    output: list[str] = []
    seen: set[str] = set()

    for value in values:
        normalized = value.upper()

        if normalized not in seen:
            output.append(normalized)
            seen.add(normalized)

    return output or None


def _resolve_package(
    package: bool | None,
    *,
    default: bool,
    supported: bool,
    label: str,
) -> bool:
    resolved = default if package is None else bool(package)

    if resolved and not supported:
        raise ValueError(
            f"Packaging is not supported for {label}. "
            "Set package=False to retain the normal downloaded/clipped "
            "folder structure."
        )

    return resolved


def _validate_common_options(
    *,
    clip: bool,
    package: bool,
    threads: int,
) -> int:
    workers = int(threads)

    if workers < 1:
        raise ValueError("threads must be at least 1.")

    if package and not clip:
        raise ValueError("package=True requires clip=True.")

    return workers


def _print_result_summary(label: str, result: dict[str, Any]) -> None:
    counts = result.get("counts", {})
    download_counts = result.get("download_counts", {})
    conversion_counts = result.get("conversion_counts", {})
    clip_counts = result.get("clip_counts", {})
    package_counts = result.get("package_counts", {})

    print(f"\n{label}")
    print("-" * len(label))
    print(f"STAC items:       {counts.get('raw_items', 0)}")
    print(f"Manifest files:   {counts.get('manifest_records', 0)}")

    if download_counts:
        print(
            "Downloads:        "
            f"{download_counts.get('downloaded', 0)} downloaded, "
            f"{download_counts.get('skipped_existing', 0)} existing, "
            f"{download_counts.get('failed', 0)} failed"
        )

    if conversion_counts:
        print(
            "Conversions:      "
            f"{conversion_counts.get('converted', 0)} converted, "
            f"{conversion_counts.get('skipped_existing', 0)} existing, "
            f"{conversion_counts.get('failed', 0)} failed"
        )

    if clip_counts:
        print(
            "Clipping:         "
            f"{clip_counts.get('clipped', 0)} clipped, "
            f"{clip_counts.get('already_clipped', 0)} already clipped, "
            f"{clip_counts.get('skipped_existing', 0)} existing, "
            f"{clip_counts.get('failed', 0)} failed"
        )

    if package_counts:
        print(
            "Packages:         "
            f"{package_counts.get('packages', 0)} created, "
            f"{package_counts.get('failed_packages', 0)} failed"
        )


def _run_download(
    *,
    label: str,
    bbox: BBox,
    date: DateValue,
    collection: str,
    assets: AssetInput,
    output_dir: str,
    clip: bool,
    package: bool,
    threads: int,
    overwrite: bool,
    dry_run: bool,
    verbose: bool,
) -> dict[str, Any]:
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    normalized_assets = _normalize_assets(assets)
    workers = _validate_common_options(
        clip=clip,
        package=package,
        threads=threads,
    )

    result = download_available_assets_from_s3(
        bbox=normalized_bbox,
        start_date=normalized_date,
        end_date=normalized_date,
        collections=[collection],
        requested_assets=normalized_assets,
        output_dir=output_dir,
        dry_run=dry_run,
        overwrite=overwrite,
        convert_to_geotiff=True,
        delete_source_jp2=True,
        clip_to_bbox=clip,
        delete_full_raster_after_clip=True,
        verbose=verbose,
        package_bands=package,
        max_workers=workers,
    )

    _print_result_summary(label, result)
    return result



def _normalize_date_range(
    start_date: DateValue,
    end_date: DateValue,
) -> tuple[str, str]:
    normalized_start = _normalize_date(start_date)
    normalized_end = _normalize_date(end_date)

    if normalized_start > normalized_end:
        raise ValueError(
            "start_date must be earlier than or equal to end_date."
        )

    return normalized_start, normalized_end


def _resolve_availability_collection(
    mission: str,
    product: str | None,
) -> tuple[str, str]:
    """
    Resolve a friendly mission/product pair to a real STAC collection.

    Exact collection IDs are also accepted through mission, for example:
        mission="sentinel-2-l2a"
    """
    mission_value = str(mission).strip()
    mission_key = mission_value.upper().replace("_", "-")

    if mission_value.lower().startswith("sentinel-"):
        return mission_value.lower(), mission_value.lower()

    if mission_key in {"S1", "SENTINEL-1"}:
        product_key, collection = _normalize_choice(
            product or "GRD",
            SENTINEL_1_MISSIONS,
            "Sentinel-1 product",
        )
        return collection, f"Sentinel-1 {product_key}"

    if mission_key in {"S2", "SENTINEL-2"}:
        product_key, collection = _normalize_choice(
            product or "L2A",
            SENTINEL_2_MISSIONS,
            "Sentinel-2 product",
        )
        return collection, f"Sentinel-2 {product_key}"

    if mission_key in {"S3", "SENTINEL-3"}:
        product_key, collection = _normalize_choice(
            product or "OLCI-L1",
            SENTINEL_3_PRODUCTS,
            "Sentinel-3 product",
        )
        return collection, f"Sentinel-3 {product_key}"

    raise ValueError(
        "mission must be S1, S2, S3, or an exact supported STAC "
        "collection ID such as 'sentinel-2-l2a'."
    )


def _print_availability_result(
    label: str,
    result: dict[str, list[str]],
) -> None:
    print(f"\nAvailability: {label}")
    print("-" * (14 + len(label)))

    if not result:
        print("No matching dates were found.")
        return

    print(f"Available dates: {len(result)}")

    for date_value, available_assets in result.items():
        assets_text = " ".join(available_assets) if available_assets else "-"
        print(f"{date_value}: {assets_text}")


def search_available_dates(
    bbox: BBox,
    start_date: DateValue,
    end_date: DateValue,
    *,
    mission: str = "S1",
    product: str | None = None,
    assets: AssetInput = None,
    use_datetime: bool = False,
    limit: int = 100,
) -> dict[str, list[str]]:
    """
    Search STAC availability without downloading files.

    Examples:
        search_available_dates(
            bbox,
            "2026-06-01",
            "2026-06-20",
            mission="S1",
            product="GRD",
        )

        search_available_dates(
            bbox,
            "2026-06-01",
            "2026-06-20",
            mission="S2",
            product="L2A",
            assets=["B02", "B03", "B04"],
        )

        search_available_dates(
            bbox,
            "2026-06-01",
            "2026-06-20",
            mission="S3",
            product="OLCI-L1",
        )

    Sentinel-2 COMBINED is handled specially. It returns only dates for
    which both an L2A product and the corresponding L1C B10 availability
    are present.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_start, normalized_end = _normalize_date_range(
        start_date,
        end_date,
    )
    collection, label = _resolve_availability_collection(
        mission,
        product,
    )
    normalized_assets = _normalize_assets(assets)

    if collection == "sentinel-2":
        if normalized_assets is not None:
            raise ValueError(
                "Custom assets are not supported for Sentinel-2 COMBINED "
                "availability. Use product='L1C' or product='L2A' when "
                "searching selected assets."
            )

        l2a_result = get_available_assets_by_date(
            bbox=normalized_bbox,
            start_date=normalized_start,
            end_date=normalized_end,
            collection="sentinel-2-l2a",
            requested_assets=None,
            include_processing_assets=True,
            use_datetime=use_datetime,
            limit=int(limit),
        )
        l1c_b10_result = get_available_assets_by_date(
            bbox=normalized_bbox,
            start_date=normalized_start,
            end_date=normalized_end,
            collection="sentinel-2-l1c",
            requested_assets=["B10"],
            include_processing_assets=True,
            use_datetime=use_datetime,
            limit=int(limit),
        )

        common_dates = sorted(
            set(l2a_result).intersection(l1c_b10_result)
        )
        result = {
            date_value: sorted(
                set(l2a_result[date_value])
                | set(l1c_b10_result[date_value])
            )
            for date_value in common_dates
        }
    else:
        result = get_available_assets_by_date(
            bbox=normalized_bbox,
            start_date=normalized_start,
            end_date=normalized_end,
            collection=collection,
            requested_assets=normalized_assets,
            include_processing_assets=True,
            use_datetime=use_datetime,
            limit=int(limit),
        )

    _print_availability_result(label, result)
    return result


def _normalize_inventory_missions(
    missions: str | Sequence[str] | None,
) -> list[str]:
    if missions is None:
        return ["ALL"]

    if isinstance(missions, str):
        values = [
            token
            for token in re.split(r"[\s,]+", missions.strip())
            if token
        ]
    else:
        values = [
            str(value).strip()
            for value in missions
            if str(value).strip()
        ]

    normalized = [value.upper() for value in values] or ["ALL"]
    valid = {"ALL", "S1", "S2", "S3"}
    unknown = sorted(set(normalized) - valid)

    if unknown:
        raise ValueError(
            "Unsupported local inventory mission filter(s): "
            + ", ".join(unknown)
            + ". Valid values: ALL, S1, S2, S3."
        )

    return normalized


def check_downloaded(
    root_dir: str = "output/downloads",
    *,
    missions: str | Sequence[str] | None = "ALL",
) -> Any:
    """
    Print the local downloaded STAC inventory.

    Examples:
        check_downloaded()
        check_downloaded(missions="S1")
        check_downloaded(missions=["S1", "S2"])
        check_downloaded(root_dir="output/downloads", missions="ALL")
    """
    mission_filter = _normalize_inventory_missions(missions)

    return print_local_stac_report(
        root_dir=root_dir,
        mission_filter=mission_filter,
    )

def get_s1(
    bbox: BBox,
    date: DateValue,
    *,
    mission: str = "GRD",
    assets: AssetInput = None,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Download Sentinel-1 data.

    mission:
        "GRD" or "SLC"

    assets:
        None/"ALL" or a list/string containing VV, VH, HH, HV.

    package:
        None selects the recommended default:
          GRD -> True
          SLC -> False

        Current project packaging supports Sentinel-1 GRD only.
        With package=False, files remain in the normal collection/date/product
        folder structure produced by the existing downloader.
    """
    mission_key, collection = _normalize_choice(
        mission,
        SENTINEL_1_MISSIONS,
        "Sentinel-1 mission",
    )

    package_enabled = _resolve_package(
        package,
        default=mission_key == "GRD",
        supported=mission_key == "GRD",
        label=f"Sentinel-1 {mission_key}",
    )

    return _run_download(
        label=f"Sentinel-1 {mission_key}",
        bbox=bbox,
        date=date,
        collection=collection,
        assets=assets,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
    )


def get_s2(
    bbox: BBox,
    date: DateValue,
    *,
    mission: str = "COMBINED",
    assets: AssetInput = None,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Download Sentinel-2 data.

    mission:
        "COMBINED" -> virtual L2A + L1C B10 workflow
        "L1C"      -> Sentinel-2 Level-1C only
        "L2A"      -> Sentinel-2 Level-2A only

    assets:
        None/"ALL", explicit band names, or resolution shortcuts such as
        "10m", "20m", and "60m".

        The COMBINED workflow is intentionally the full project package
        (L2A useful data plus B10 from L1C), so a custom asset filter is not
        accepted for that mode. Use mission="L1C" or mission="L2A" when
        selecting individual bands.

    package:
        None selects the recommended default:
          COMBINED -> True
          L1C/L2A  -> False

        Current project packaging supports the virtual COMBINED workflow.
        With package=False, files remain in the normal collection/date/product
        folder structure produced by the existing downloader.
    """
    mission_key, collection = _normalize_choice(
        mission,
        SENTINEL_2_MISSIONS,
        "Sentinel-2 mission",
    )

    combined = mission_key in {"COMBINED", "VIRTUAL"}

    if combined and _normalize_assets(assets) is not None:
        raise ValueError(
            "Custom assets are not supported with mission='COMBINED'. "
            "Use assets=None for the full L2A + L1C B10 workflow, or select "
            "mission='L1C'/'L2A' to download specific bands."
        )

    package_enabled = _resolve_package(
        package,
        default=combined,
        supported=combined,
        label=f"Sentinel-2 {mission_key}",
    )

    return _run_download(
        label=f"Sentinel-2 {mission_key}",
        bbox=bbox,
        date=date,
        collection=collection,
        assets=None if combined else assets,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
    )


def get_s3(
    bbox: BBox,
    date: DateValue,
    *,
    product: str = "OLCI-L1",
    assets: AssetInput = None,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Download one supported Sentinel-3 product.

    product examples:
        OLCI-L1
        OLCI-L1-NRT
        OLCI-L2-LAND
        OLCI-L2-WATER
        SLSTR-L1

    assets:
        None/"ALL" or a product-specific list/string.

    package:
        None defaults to True. With package=False, files remain in the normal
        collection/date/product folder structure produced by the downloader.
    """
    product_key, collection = _normalize_choice(
        product,
        SENTINEL_3_PRODUCTS,
        "Sentinel-3 product",
    )

    package_enabled = _resolve_package(
        package,
        default=True,
        supported=True,
        label=f"Sentinel-3 {product_key}",
    )

    return _run_download(
        label=f"Sentinel-3 {product_key}",
        bbox=bbox,
        date=date,
        collection=collection,
        assets=assets,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
    )


def get_all(
    bbox: BBox,
    date: DateValue,
    *,
    s1_mission: str = "GRD",
    s1_assets: AssetInput = None,
    s2_mission: str = "COMBINED",
    s2_assets: AssetInput = None,
    s3_product: str = "OLCI-L1",
    s3_assets: AssetInput = None,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Run Sentinel-1, Sentinel-2, and Sentinel-3 sequentially.

    package:
        None lets each mission choose its recommended default.
        False disables packaging for all three missions.
        True requests packaging for all three; unsupported mission selections
        are returned as failed mission results instead of stopping get_all().
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)

    results: dict[str, dict[str, Any]] = {}

    calls: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        (
            "sentinel_1",
            lambda: get_s1(
                normalized_bbox,
                normalized_date,
                mission=s1_mission,
                assets=s1_assets,
                package=package,
                output_dir=output_dir,
                clip=clip,
                threads=threads,
                overwrite=overwrite,
                dry_run=dry_run,
                verbose=verbose,
            ),
        ),
        (
            "sentinel_2",
            lambda: get_s2(
                normalized_bbox,
                normalized_date,
                mission=s2_mission,
                assets=s2_assets,
                package=package,
                output_dir=output_dir,
                clip=clip,
                threads=threads,
                overwrite=overwrite,
                dry_run=dry_run,
                verbose=verbose,
            ),
        ),
        (
            "sentinel_3",
            lambda: get_s3(
                normalized_bbox,
                normalized_date,
                product=s3_product,
                assets=s3_assets,
                package=package,
                output_dir=output_dir,
                clip=clip,
                threads=threads,
                overwrite=overwrite,
                dry_run=dry_run,
                verbose=verbose,
            ),
        ),
    ]

    for mission_name, mission_call in calls:
        title = mission_name.replace("_", " ").title()

        print(f"\n{'=' * 72}")
        print(f"Starting {title}")
        print(f"{'=' * 72}")

        try:
            mission_result = mission_call()
            results[mission_name] = {
                "status": "success",
                "result": mission_result,
            }
        except Exception as exc:
            results[mission_name] = {
                "status": "failed",
                "error": str(exc),
            }
            print(f"{title} failed: {exc}")

    print("\nCombined result")
    print("---------------")

    for mission_name, mission_result in results.items():
        print(f"{mission_name}: {mission_result['status']}")

    return results


def get_ALL(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
    """Compatibility alias for the lead-requested get_ALL(...) spelling."""
    return get_all(*args, **kwargs)


__all__ = [
    "search_available_dates",
    "check_downloaded",
    "get_s1",
    "get_s2",
    "get_s3",
    "get_all",
    "get_ALL",
    "SENTINEL_1_MISSIONS",
    "SENTINEL_2_MISSIONS",
    "SENTINEL_3_PRODUCTS",
]
