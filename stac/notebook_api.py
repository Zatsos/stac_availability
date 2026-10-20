from __future__ import annotations
from stac.pipeline_runtime import profiled, stage
from stac.sentinel1_packager import cleanup_empty_sentinel1_dates

import json
import re
import shutil
from pathlib import Path
from itertools import combinations

import numpy as np
import rasterio
from datetime import date as date_type, timedelta
from typing import Any, Callable, Sequence

from stac.service import (
    download_available_assets_from_s3,
    get_available_assets_by_date,
    normalize_availability_cloud_cover,
)
from stac.client import search_stac_items
from stac.local_inventory import print_local_stac_report
from stac.sentinel2_packager import (
    build_target_grid,
    normalize_target_grid,
    target_grid_fingerprint,
    mosaic_sentinel2_package_stacks,
)
from stac.sentinel3_selector import select_closest_cloud_aware_olci_l1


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
    preferred_l2a_item_id: str | None = None,
    preferred_l2a_item_ids: Sequence[str] | None = None,
    single_largest_item: bool = False,
    sentinel2_target_grid: dict[str, Any] | None = None,
    source_start_date: DateValue | None = None,
    source_end_date: DateValue | None = None,
    sentinel2_package_date: DateValue | None = None,
    selected_item_ids: Sequence[str] | None = None,
    sentinel1_target_grid: dict[str, Any] | None = None,
    sentinel3_target_grid: dict[str, Any] | None = None,
    cleanup_sentinel1_sources: bool = False,
    sentinel1_minimum_valid_coverage_percent: float | None = None,
    sentinel3_minimum_valid_coverage_percent: float | None = None,
) -> dict[str, Any]:
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    normalized_start_date = _normalize_date(source_start_date) if source_start_date is not None else normalized_date
    normalized_end_date = _normalize_date(source_end_date) if source_end_date is not None else normalized_date
    if normalized_start_date > normalized_end_date:
        raise ValueError("source_start_date must be <= source_end_date.")
    normalized_package_date = (
        _normalize_date(sentinel2_package_date)
        if sentinel2_package_date is not None
        else normalized_date
    )
    normalized_assets = _normalize_assets(assets)
    workers = _validate_common_options(
        clip=clip,
        package=package,
        threads=threads,
    )

    result = download_available_assets_from_s3(
        bbox=normalized_bbox,
        start_date=normalized_start_date,
        end_date=normalized_end_date,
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
        preferred_l2a_item_id=preferred_l2a_item_id,
        preferred_l2a_item_ids=(
            [str(value) for value in preferred_l2a_item_ids]
            if preferred_l2a_item_ids is not None
            else None
        ),
        single_largest_item=single_largest_item,
        sentinel2_target_grid=sentinel2_target_grid,
        sentinel2_package_date=normalized_package_date,
        selected_item_ids=(
            [str(value) for value in selected_item_ids]
            if selected_item_ids is not None
            else None
        ),
        sentinel1_target_grid=sentinel1_target_grid,
        sentinel3_target_grid=sentinel3_target_grid,
        cleanup_sentinel1_sources=cleanup_sentinel1_sources,
        sentinel1_minimum_valid_coverage_percent=(
            sentinel1_minimum_valid_coverage_percent
        ),
        sentinel3_minimum_valid_coverage_percent=(
            sentinel3_minimum_valid_coverage_percent
        ),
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
    max_cloud_cover: float | None = None,
) -> dict[str, list[str]]:
    """
    Search STAC availability without downloading files.

    max_cloud_cover:
        Inclusive maximum scene/tile cloud percentage (0..100), or None
        to disable filtering and preserve the previous behaviour. The
        filter uses catalogue metadata, primarily properties["eo:cloud_cover"].
        It does not compute cloud cover inside bbox or load cloud masks.
        Missing/invalid optical values are excluded with a warning when a
        threshold is set. The option does not filter Sentinel-1 radar data.

    Dates group only retained Items and their available assets. A listed
    date does not guarantee full bbox coverage, paired tiles, or cloud-free
    pixels throughout the AOI. The returned dictionary format is unchanged.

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
            max_cloud_cover=20.0,
        )

        search_available_dates(
            bbox,
            "2026-06-01",
            "2026-06-20",
            mission="S3",
            product="OLCI-L1",
        )

    Sentinel-2 COMBINED is handled specially. It returns only dates for
    which both L2A and L1C B10 availability are present. With a threshold,
    both searches are cloud-filtered before the existing date intersection.
    Exact product pairing and coverage remain the acquisition workflow
    responsibility; this is still a catalogue-only availability query.
    """
    threshold = normalize_availability_cloud_cover(max_cloud_cover)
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
            max_cloud_cover=threshold,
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
            max_cloud_cover=threshold,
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
            max_cloud_cover=threshold,
        )

    if threshold is not None:
        if collection.startswith("sentinel-1"):
            print("Cloud-cover filter: not applied to Sentinel-1 radar data.")
        else:
            print(
                f"Cloud-cover filter: <= {threshold:g}% per catalogue scene/tile "
                "(not bbox-specific)."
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



DEFAULT_SENTINEL2_INDICES = [
    "NDVI",
    "NDWI",
    "MNDWI",
    "NDMI",
    "BSI",
    "EVI",
    "EVI2",
    "NBR",
    "NDRE",
    "SAVI",
    "MSAVI",
    "GNDVI",
    "NDBI",
    "CIrededge",
    "BAI",
]


SENTINEL2_INDEX_PREVIEW_COLORMAPS: dict[str, str] = {
    "NDVI": "YlGn",
    "NDWI": "Blues",
    "MNDWI": "PuBu",
    "NDMI": "GnBu",
    "BSI": "cividis",
    "EVI": "summer",
    "EVI2": "Greens",
    "NBR": "inferno",
    "NDRE": "RdYlGn",
    "SAVI": "YlGn",
    "MSAVI": "Greens",
    "GNDVI": "PiYG",
    "NDBI": "magma",
    "CIrededge": "cubehelix",
    "BAI": "hot",
}

SENTINEL2_SCL_CLASSES: dict[int, dict[str, str]] = {
    0: {"name": "No data", "color": "#000000"},
    1: {"name": "Saturated or defective", "color": "#ff0000"},
    2: {"name": "Dark area / cast shadow", "color": "#2f2f2f"},
    3: {"name": "Cloud shadow", "color": "#643200"},
    4: {"name": "Vegetation", "color": "#00a000"},
    5: {"name": "Not vegetated", "color": "#ffe65a"},
    6: {"name": "Water", "color": "#0000ff"},
    7: {"name": "Unclassified", "color": "#808080"},
    8: {"name": "Cloud, medium probability", "color": "#c0c0c0"},
    9: {"name": "Cloud, high probability", "color": "#ffffff"},
    10: {"name": "Thin cirrus", "color": "#64c8ff"},
    11: {"name": "Snow or ice", "color": "#ff96ff"},
}



INDEX_METADATA = {
    "NDVI": {
        "formula": "(B08 - B04) / (B08 + B04)",
        "bands": ["B08", "B04"],
        "use": "Vegetation health, density, and photosynthetic activity.",
    },
    "NDWI": {
        "formula": "(B03 - B08) / (B03 + B08)",
        "bands": ["B03", "B08"],
        "use": "Open-water mapping, flood monitoring, and wetland assessment.",
    },
    "MNDWI": {
        "formula": "(B03 - B11) / (B03 + B11)",
        "bands": ["B03", "B11"],
        "use": "Open-water detection with stronger suppression of built-up land and soil.",
    },
    "NDMI": {
        "formula": "(B08 - B11) / (B08 + B11)",
        "bands": ["B08", "B11"],
        "use": "Vegetation moisture, drought assessment, and water-stress detection.",
    },
    "BSI": {
        "formula": "((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))",
        "bands": ["B11", "B04", "B08", "B02"],
        "use": "Detection of exposed and sparsely vegetated soil.",
    },
    "EVI": {
        "formula": "2.5 * (B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1)",
        "bands": ["B08", "B04", "B02"],
        "use": "Vegetation monitoring with reduced atmospheric and soil-background effects.",
    },
    "EVI2": {
        "formula": "2.5 * (B08 - B04) / (B08 + 2.4*B04 + 1)",
        "bands": ["B08", "B04"],
        "use": "Two-band EVI alternative that does not require the blue band.",
    },
    "NBR": {
        "formula": "(B08 - B12) / (B08 + B12)",
        "bands": ["B08", "B12"],
        "use": "Burned-area detection, burn severity, and post-fire recovery monitoring.",
    },
    "NDRE": {
        "formula": "(B08 - B05) / (B08 + B05)",
        "bands": ["B08", "B05"],
        "use": "Chlorophyll, nitrogen status, and crop health in medium-to-high biomass vegetation.",
    },
    "SAVI": {
        "formula": "1.5 * (B08 - B04) / (B08 + B04 + 0.5)",
        "bands": ["B08", "B04"],
        "use": "Sparse-vegetation monitoring with reduced soil-brightness influence.",
    },
    "MSAVI": {
        "formula": "0.5 * (2*B08 + 1 - sqrt((2*B08 + 1)^2 - 8*(B08 - B04)))",
        "bands": ["B08", "B04"],
        "use": "Vegetation monitoring with automatic soil-background adjustment.",
    },
    "GNDVI": {
        "formula": "(B08 - B03) / (B08 + B03)",
        "bands": ["B08", "B03"],
        "use": "Chlorophyll-content and vegetation-stress assessment, especially in dense canopies.",
    },
    "NDBI": {
        "formula": "(B11 - B08) / (B11 + B08)",
        "bands": ["B11", "B08"],
        "use": "Built-up and urban-area detection.",
    },
    "CIrededge": {
        "formula": "(B08 / B05) - 1",
        "bands": ["B08", "B05"],
        "use": "Chlorophyll content, leaf-area index, and crop-health assessment.",
    },
    "BAI": {
        "formula": "1 / ((0.1 - B04)^2 + (0.06 - B08)^2)",
        "bands": ["B04", "B08"],
        "use": "Burned-area detection by emphasizing the charcoal spectral signal.",
    },
}


def _canonical_s2_band_name(value: str | None) -> str | None:
    """
    Extract a canonical Sentinel-2 reflectance-band or SCL asset name.

    Reflectance bands are returned as B01...B12/B8A. The Sentinel-2 L2A
    Scene Classification Layer is returned as SCL.
    """
    if not value:
        return None

    text = str(value).upper()

    if (
        re.search(r"(?<![A-Z0-9])SCL(?![A-Z0-9])", text)
        or "SCENE_CLASSIFICATION" in text
        or "SCENE CLASSIFICATION" in text
    ):
        return "SCL"

    text = text.replace("BAND", "B")
    matches = re.findall(
        r"(?<![A-Z0-9])B(?:0?[1-9]|1[0-2]|8A)(?![A-Z0-9])",
        text,
    )
    if not matches:
        return None

    band = matches[0]
    if band == "B8A":
        return band
    if band.startswith("B0") or len(band) == 3:
        return band
    return f"B0{band[1:]}"


def _read_band_names(
    src: rasterio.io.DatasetReader,
) -> dict[str, int]:
    """Return {Sentinel-2 band name: raster band ID} from TIFF metadata."""
    raw_tag = src.tags().get("band_names", "")
    tag_names = [
        item.strip()
        for item in re.split(r"[,;|]+", raw_tag)
        if item.strip()
    ]

    mapping: dict[str, int] = {}

    for band_id in range(1, src.count + 1):
        description = src.descriptions[band_id - 1]
        fallback = (
            tag_names[band_id - 1]
            if band_id <= len(tag_names)
            else None
        )
        canonical = _canonical_s2_band_name(description or fallback)

        if canonical and canonical not in mapping:
            mapping[canonical] = band_id

    return mapping


def _metadata_json_candidates(tif_path: Path) -> list[Path]:
    """Return likely JSON sidecars for a packaged Sentinel-2 TIFF."""
    candidates = [
        tif_path.with_suffix(".json"),
        tif_path.with_name(f"{tif_path.stem}_metadata.json"),
        tif_path.parent / "metadata.json",
    ]
    candidates.extend(sorted(tif_path.parent.glob("*metadata*.json")))
    candidates.extend(sorted(tif_path.parent.glob("*.json")))

    unique: list[Path] = []
    seen: set[Path] = set()

    for path in candidates:
        resolved = path.resolve()
        if path.is_file() and resolved not in seen:
            unique.append(path)
            seen.add(resolved)

    return unique


def _mapping_from_metadata_json(
    tif_path: Path,
    band_count: int,
) -> dict[str, int]:
    """Read an ID-to-band mapping from the packager's JSON sidecar."""
    for metadata_path in _metadata_json_candidates(tif_path):
        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue

        mapping: dict[str, int] = {}

        band_names = metadata.get("band_names")
        if isinstance(band_names, list):
            for band_id, raw_name in enumerate(band_names, start=1):
                if band_id > band_count:
                    break

                canonical = _canonical_s2_band_name(str(raw_name))
                if canonical and canonical not in mapping:
                    mapping[canonical] = band_id

        bands = metadata.get("bands")
        if isinstance(bands, list):
            for fallback_id, item in enumerate(bands, start=1):
                if not isinstance(item, dict):
                    continue

                raw_id = (
                    item.get("id")
                    or item.get("index")
                    or item.get("band_id")
                    or fallback_id
                )

                try:
                    band_id = int(raw_id)
                except (TypeError, ValueError):
                    continue

                if not 1 <= band_id <= band_count:
                    continue

                raw_name = (
                    item.get("name")
                    or item.get("output_name")
                    or item.get("band_name")
                    or item.get("source_band")
                    or item.get("asset")
                )
                canonical = _canonical_s2_band_name(
                    str(raw_name) if raw_name is not None else None
                )

                if canonical and canonical not in mapping:
                    mapping[canonical] = band_id

        if mapping:
            return mapping

    return {}


def _read_sentinel2_band_mapping(
    tif_path: Path,
    src: rasterio.io.DatasetReader,
) -> dict[str, int]:
    """Resolve band IDs from TIFF metadata and then its JSON sidecar."""
    mapping = _read_band_names(src)
    sidecar_mapping = _mapping_from_metadata_json(
        tif_path,
        src.count,
    )

    for band_name, band_id in sidecar_mapping.items():
        mapping.setdefault(band_name, band_id)

    return mapping


def _safe_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    valid: np.ndarray,
    *,
    nodata: float,
) -> np.ndarray:
    result = np.full(numerator.shape, nodata, dtype=np.float32)
    usable = valid & np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-12)
    np.divide(numerator, denominator, out=result, where=usable)
    return result


def _resolve_sentinel2_packages_dir(
    root_dir: str | Path = "output/downloads",
) -> Path:
    """
    Resolve the Sentinel-2 package directory without searching raw downloads.

    The current notebook layout is:

        notebook/
        └── output/
            ├── downloads/
            └── packages/
                └── sentinel-2/

    Legacy layouts with ``packages/sentinel-2`` beside ``output`` are also
    supported. The caller may pass ``output/downloads``, ``output``,
    ``output/packages``, ``output/packages/sentinel-2``, the notebook/project
    root, or an equivalent absolute path.
    """
    supplied = Path(root_dir).expanduser().resolve()
    cwd = Path.cwd().resolve()
    project_root = Path(__file__).resolve().parent.parent

    candidates: list[Path] = []

    def add_package_children(packages_dir: Path) -> None:
        candidates.extend([
            packages_dir / "sentinel-2",
            packages_dir / "sentinel_2",
        ])

    supplied_name = supplied.name.lower()
    supplied_parent_name = supplied.parent.name.lower()

    # The caller may pass .../packages/sentinel-2 directly.
    if (
        supplied_name in {"sentinel-2", "sentinel_2"}
        and supplied_parent_name == "packages"
    ):
        candidates.append(supplied)

    # The caller may pass the packages directory itself.
    if supplied_name == "packages":
        add_package_children(supplied)

    # The caller may pass the output directory itself.
    if supplied_name == "output":
        add_package_children(supplied / "packages")

    # Standard notebook call: root_dir="output/downloads".
    # Packages are produced under output/packages, not beside output.
    if supplied_name == "downloads":
        add_package_children(supplied.parent / "packages")

        # Retain compatibility with the older sibling layout:
        # notebook/output/downloads -> notebook/packages/sentinel-2.
        if supplied_parent_name == "output":
            add_package_children(supplied.parent.parent / "packages")

    # The caller may pass a notebook root or project root.
    add_package_children(supplied / "output" / "packages")
    add_package_children(supplied / "packages")

    # Common execution locations. The output/packages layout is checked first.
    for base in (
        cwd,
        cwd / "notebook",
        project_root,
        project_root / "notebook",
    ):
        add_package_children(base / "output" / "packages")
        add_package_children(base / "packages")

    unique_candidates: list[Path] = []
    seen: set[Path] = set()

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            unique_candidates.append(resolved)
            seen.add(resolved)

    for candidate in unique_candidates:
        if candidate.is_dir():
            return candidate

    searched = "\n  - ".join(str(path) for path in unique_candidates)
    raise FileNotFoundError(
        "The Sentinel-2 package directory was not found.\n\n"
        "Expected the current notebook layout to contain:\n"
        "  notebook/output/packages/sentinel-2\n\n"
        f"Checked package locations only:\n  - {searched}"
    )


def _iter_tiff_files(root: Path) -> list[Path]:
    """Find packaged TIFF files using both .tif and .tiff extensions."""
    files: set[Path] = set()

    for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        files.update(root.rglob(pattern))

    return sorted(files)


def _date_matches_path(
    path: Path,
    date_hint: str | None,
) -> bool:
    if not date_hint:
        return True

    variants = {
        str(date_hint),
        str(date_hint).replace("-", ""),
        str(date_hint).replace("-", "_"),
    }

    return any(value in str(path) for value in variants)


def find_sentinel2_stack(
    root_dir: str | Path = "output/downloads",
    *,
    date_hint: str | None = None,
) -> Path:
    """
    Find a packaged Sentinel-2 COMBINED multiband TIFF.

    Only a packaged Sentinel-2 directory is searched. Raw files under
    ``output/downloads`` are never inspected.

    With the standard notebook value ``root_dir="output/downloads"``, the
    function resolves ``output/packages/sentinel-2`` automatically. The older
    sibling layout ``packages/sentinel-2`` remains supported.
    """
    package_root = _resolve_sentinel2_packages_dir(root_dir)

    required = {
        "B02",
        "B03",
        "B04",
        "B05",
        "B08",
        "B11",
        "B12",
    }

    valid_candidates: list[tuple[int, float, Path]] = []
    inspected: list[str] = []

    for tif_path in _iter_tiff_files(package_root):
        lower_name = tif_path.name.lower()

        if "spectral_indices" in lower_name:
            continue

        try:
            with rasterio.open(tif_path) as src:
                mapping = _read_sentinel2_band_mapping(
                    tif_path,
                    src,
                )
        except rasterio.errors.RasterioIOError:
            continue

        missing = sorted(required - set(mapping))
        inspected.append(
            f"{tif_path} -> "
            + (
                "valid"
                if not missing
                else "missing " + ", ".join(missing)
            )
        )

        if missing:
            continue

        score = 0

        if "combined" in lower_name:
            score += 100

        if _date_matches_path(tif_path, date_hint):
            score += 50
        elif date_hint:
            score -= 25

        valid_candidates.append(
            (
                score,
                tif_path.stat().st_mtime,
                tif_path,
            )
        )

    if not valid_candidates:
        details = "\n".join(inspected[:30])

        if len(inspected) > 30:
            details += (
                f"\n... and {len(inspected) - 30} more packaged TIFF files."
            )

        raise FileNotFoundError(
            "No packaged Sentinel-2 COMBINED TIFF containing "
            "B02, B03, B04, B05, B08, B11, and B12 was found.\n\n"
            f"Searched package directory only:\n  - {package_root}"
            + (
                "\n\nInspected packaged TIFFs:\n" + details
                if details
                else "\n\nNo .tif or .tiff files were found in the package directory."
            )
        )

    _, _, selected = max(
        valid_candidates,
        key=lambda item: (item[0], item[1]),
    )

    print(f"Sentinel-2 package directory: {package_root}")
    print(f"Selected Sentinel-2 COMBINED stack: {selected}")
    return selected



def display_sentinel2_indices(
    indices_tif: str | Path,
    *,
    source_tif: str | Path | None = None,
    include_scl: bool = True,
    columns: int = 4,
    max_preview_size: int = 800,
    percentile_range: Sequence[float] = (2.0, 98.0),
    use_distinct_colormaps: bool = True,
    colormap_overrides: dict[str, str] | None = None,
) -> None:
    """
    Render every spectral-index band and the packaged L2A SCL layer.

    Each index is rendered as its own figure and then arranged in a compact
    HTML grid. The preview reads a downsampled copy of each output band and
    applies a percentile stretch for display only. It does not modify the
    GeoTIFF or the pixel values used for training/classification.

    Parameters
    ----------
    indices_tif:
        Multiband spectral-index GeoTIFF created by
        :func:`calculate_sentinel2_indices`.
    source_tif:
        Original packaged Sentinel-2 TIFF containing the L2A SCL band.
    include_scl:
        Display SCL beside the indices when it is available.
    columns:
        Number of independent index figures displayed per notebook row.
    max_preview_size:
        Maximum width or height, in pixels, read for each preview. Large
        rasters are downsampled only for visualization.
    percentile_range:
        Two percentiles used as the display minimum and maximum. The default
        2nd/98th percentile stretch reduces the influence of extreme outliers.
    use_distinct_colormaps:
        If True, assign a different preview colormap to each spectral index so
        the notebook output is easier to visually distinguish.
    colormap_overrides:
        Optional mapping from index name to a matplotlib colormap name. Any
        provided entries override the built-in defaults.
    """
    path = Path(indices_tif)
    if not path.is_file():
        raise FileNotFoundError(
            f"Spectral-index TIFF not found: {path}"
        )

    source_path = Path(source_tif) if source_tif is not None else None
    if source_path is not None and not source_path.is_file():
        raise FileNotFoundError(
            f"Source Sentinel-2 TIFF not found: {source_path}"
        )

    plot_columns = int(columns)
    if plot_columns < 1:
        raise ValueError("columns must be at least 1.")

    preview_limit = int(max_preview_size)
    if preview_limit < 64:
        raise ValueError("max_preview_size must be at least 64 pixels.")

    try:
        percentiles = [float(value) for value in percentile_range]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "percentile_range must contain two numeric values."
        ) from exc

    if len(percentiles) != 2:
        raise ValueError(
            "percentile_range must contain exactly two values."
        )

    lower_percentile, upper_percentile = percentiles
    if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
        raise ValueError(
            "percentile_range must satisfy "
            "0 <= lower < upper <= 100."
        )

    try:
        import base64
        import html
        from io import BytesIO

        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from IPython.display import HTML, display
        from rasterio.enums import Resampling
    except ImportError as exc:
        raise RuntimeError(
            "Inline spectral-index previews require matplotlib and IPython. "
            "Install matplotlib in the active notebook kernel with "
            "`%pip install matplotlib`, restart the kernel, and rerun."
        ) from exc

    cards: list[str] = []
    scl_displayed = False

    distinct_cmaps = dict(SENTINEL2_INDEX_PREVIEW_COLORMAPS)
    if colormap_overrides:
        distinct_cmaps.update(
            {
                str(name): str(cmap)
                for name, cmap in colormap_overrides.items()
            }
        )
    fallback_cmaps = [
        "viridis",
        "plasma",
        "cividis",
        "magma",
        "turbo",
        "cubehelix",
        "terrain",
        "Spectral_r",
    ]

    with rasterio.open(path) as src:
        if src.count < 1:
            raise ValueError(
                f"The spectral-index TIFF contains no bands: {path}"
            )

        scale = min(
            1.0,
            preview_limit / max(src.width, src.height),
        )
        preview_width = max(1, int(round(src.width * scale)))
        preview_height = max(1, int(round(src.height * scale)))

        for band_id in range(1, src.count + 1):
            index_name = (
                src.descriptions[band_id - 1]
                or f"Index {band_id}"
            )
            index_metadata = INDEX_METADATA.get(index_name, {})

            preview = src.read(
                band_id,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.bilinear,
            )
            values = np.asarray(
                preview.filled(np.nan),
                dtype=np.float32,
            )
            finite_values = values[np.isfinite(values)]

            figure = plt.figure(figsize=(5.0, 4.0))
            axis = figure.add_axes([0.04, 0.08, 0.78, 0.82])
            axis.set_title(f"{band_id}. {index_name}", fontsize=12)
            axis.set_axis_off()

            display_range_text = "No valid pixels"
            preview_cmap = "gray"

            if finite_values.size == 0:
                axis.text(
                    0.5,
                    0.5,
                    "No valid pixels",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            else:
                display_min, display_max = np.percentile(
                    finite_values,
                    [lower_percentile, upper_percentile],
                )

                if not np.isfinite(display_min) or not np.isfinite(display_max):
                    display_min = float(np.nanmin(finite_values))
                    display_max = float(np.nanmax(finite_values))

                if np.isclose(display_min, display_max):
                    padding = max(abs(float(display_min)) * 0.01, 1e-6)
                    display_min = float(display_min) - padding
                    display_max = float(display_max) + padding

                preview_cmap = "viridis"
                if use_distinct_colormaps:
                    preview_cmap = distinct_cmaps.get(
                        index_name,
                        fallback_cmaps[(band_id - 1) % len(fallback_cmaps)],
                    )

                image = axis.imshow(
                    np.ma.masked_invalid(values),
                    vmin=float(display_min),
                    vmax=float(display_max),
                    cmap=preview_cmap,
                )
                colorbar_axis = figure.add_axes([0.85, 0.14, 0.035, 0.70])
                figure.colorbar(image, cax=colorbar_axis)
                display_range_text = (
                    f"Display range: {float(display_min):.6g} to "
                    f"{float(display_max):.6g}"
                )

            image_buffer = BytesIO()
            figure.savefig(
                image_buffer,
                format="png",
                dpi=110,
                bbox_inches="tight",
            )
            plt.close(figure)

            image_data = base64.b64encode(
                image_buffer.getvalue()
            ).decode("ascii")

            formula = html.escape(
                str(index_metadata.get("formula", "-"))
            )
            source_bands = index_metadata.get("bands", [])
            if isinstance(source_bands, (list, tuple)):
                bands_text = ", ".join(str(value) for value in source_bands)
            else:
                bands_text = str(source_bands)

            use_text = html.escape(
                str(index_metadata.get("use", ""))
            )

            cards.append(
                "<div style='border:1px solid; padding:10px; "
                "border-radius:6px; min-width:0;'>"
                f"<img src='data:image/png;base64,{image_data}' "
                f"alt='{html.escape(index_name)} preview' "
                "style='width:100%; height:auto; display:block;'>"
                f"<div style='margin-top:8px;'><strong>{band_id}. "
                f"{html.escape(index_name)}</strong></div>"
                f"<div><strong>Source bands:</strong> "
                f"{html.escape(bands_text)}</div>"
                f"<div><strong>Formula:</strong> <code>{formula}</code></div>"
                f"<div><strong>Preview:</strong> "
                f"{html.escape(display_range_text)}</div>"
                f"<div><strong>Colormap:</strong> "
                f"{html.escape(str(preview_cmap))}</div>"
                f"<div style='margin-top:4px;'>{use_text}</div>"
                "</div>"
            )

        title = (
            f"Sentinel-2 spectral-index previews ({src.count})"
        )


    if include_scl and source_path is not None:
        with rasterio.open(source_path) as source:
            source_mapping = _read_sentinel2_band_mapping(
                source_path,
                source,
            )
            scl_band_id = source_mapping.get("SCL")

            if scl_band_id is None:
                print(
                    "SCL preview skipped: the packaged Sentinel-2 TIFF does "
                    "not expose an SCL band in its TIFF metadata or JSON sidecar."
                )
            else:
                scale = min(
                    1.0,
                    preview_limit / max(source.width, source.height),
                )
                scl_width = max(1, int(round(source.width * scale)))
                scl_height = max(1, int(round(source.height * scale)))

                scl_preview = source.read(
                    scl_band_id,
                    out_shape=(scl_height, scl_width),
                    masked=True,
                    resampling=Resampling.nearest,
                )
                scl_values = np.asarray(
                    scl_preview.filled(0),
                    dtype=np.int16,
                )
                scl_mask = np.ma.getmaskarray(scl_preview)
                valid_scl = (
                    ~scl_mask
                    & np.isin(
                        scl_values,
                        list(SENTINEL2_SCL_CLASSES),
                    )
                )
                plotted_scl = np.ma.array(
                    scl_values,
                    mask=~valid_scl,
                )

                colors = [
                    SENTINEL2_SCL_CLASSES[class_id]["color"]
                    for class_id in range(12)
                ]
                scl_cmap = ListedColormap(
                    colors,
                    name="Sentinel-2 SCL",
                )
                scl_norm = BoundaryNorm(
                    np.arange(-0.5, 12.5, 1.0),
                    scl_cmap.N,
                )

                display_id = len(cards) + 1
                figure = plt.figure(figsize=(5.0, 4.0))
                axis = figure.add_axes([0.04, 0.08, 0.76, 0.82])
                axis.set_title(f"{display_id}. SCL", fontsize=12)
                axis.set_axis_off()

                image = axis.imshow(
                    plotted_scl,
                    cmap=scl_cmap,
                    norm=scl_norm,
                    interpolation="nearest",
                )
                colorbar_axis = figure.add_axes(
                    [0.83, 0.12, 0.045, 0.74]
                )
                colorbar = figure.colorbar(
                    image,
                    cax=colorbar_axis,
                    ticks=list(range(12)),
                )
                colorbar.ax.tick_params(labelsize=7)

                image_buffer = BytesIO()
                figure.savefig(
                    image_buffer,
                    format="png",
                    dpi=110,
                    bbox_inches="tight",
                )
                plt.close(figure)

                image_data = base64.b64encode(
                    image_buffer.getvalue()
                ).decode("ascii")

                present_classes = sorted(
                    int(value)
                    for value in np.unique(
                        scl_values[valid_scl]
                    )
                )
                present_text = ", ".join(
                    f"{class_id} "
                    f"{SENTINEL2_SCL_CLASSES[class_id]['name']}"
                    for class_id in present_classes
                ) or "No valid SCL classes"

                legend_html = (
                    "<details style='margin-top:6px;'>"
                    "<summary><strong>SCL class legend</strong></summary>"
                    "<div style='margin-top:5px; font-size:0.92em;'>"
                    + "<br>".join(
                        (
                            f"<span style='display:inline-block; width:11px; "
                            f"height:11px; background:"
                            f"{SENTINEL2_SCL_CLASSES[class_id]['color']}; "
                            "border:1px solid #777; margin-right:5px;'></span>"
                            f"{class_id}: "
                            f"{html.escape(SENTINEL2_SCL_CLASSES[class_id]['name'])}"
                        )
                        for class_id in range(12)
                    )
                    + "</div></details>"
                )

                cards.append(
                    "<div style='border:1px solid; padding:10px; "
                    "border-radius:6px; min-width:0;'>"
                    f"<img src='data:image/png;base64,{image_data}' "
                    "alt='SCL preview' "
                    "style='width:100%; height:auto; display:block;'>"
                    f"<div style='margin-top:8px;'><strong>{display_id}. "
                    "SCL</strong></div>"
                    "<div><strong>Source:</strong> Sentinel-2 L2A "
                    "Scene Classification Layer</div>"
                    "<div><strong>Formula:</strong> "
                    "<code>Categorical layer; no mathematical formula</code></div>"
                    f"<div><strong>Preview:</strong> Classes present: "
                    f"{html.escape(present_text)}</div>"
                    "<div><strong>Colormap:</strong> Discrete SCL palette</div>"
                    "<div style='margin-top:4px;'>Identifies vegetation, "
                    "bare surfaces, water, clouds, cloud shadows, cirrus, "
                    "and snow/ice. Nearest-neighbour resampling is used.</div>"
                    f"{legend_html}"
                    "</div>"
                )
                scl_displayed = True

    if scl_displayed:
        title = title.replace(
            ")",
            " + SCL)",
            1,
        )

    grid_html = (
        "<div style='max-width:100%; overflow-x:auto;'>"
        f"<div style='font-size:1.15em; font-weight:600; margin:8px 0;'>"
        f"{html.escape(title)}</div>"
        "<div style='margin:0 0 10px 0;'>"
        f"<strong>Indices source:</strong> <code>{html.escape(str(path))}</code><br>"
        + (
            f"<strong>SCL source:</strong> <code>{html.escape(str(source_path))}</code><br>"
            if scl_displayed and source_path is not None
            else ""
        )
        + f"Continuous indices: {lower_percentile:g}th to "
        f"{upper_percentile:g}th percentile stretch. "
        + (
            "SCL uses categorical nearest-neighbour display. "
            if scl_displayed
            else ""
        )
        + "Saved raster values and resolution are unchanged."
        "</div>"
        f"<div style='display:grid; grid-template-columns:repeat({plot_columns}, "
        "minmax(230px, 1fr)); gap:12px; align-items:start;'>"
        + "".join(cards)
        + "</div></div>"
    )

    display(HTML(grid_html))


def _sanitize_png_prefix(value: str) -> str:
    """Return a filesystem-safe filename prefix for derived PNG outputs."""
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()).strip("_")
    return f"{token}_" if token else ""


def _index_png_display_range(
    values: np.ndarray,
    *,
    nodata: float,
    percentile_range: Sequence[float] = (2.0, 98.0),
) -> tuple[float, float]:
    valid = (
        np.isfinite(values)
        & ~np.isclose(values, float(nodata))
    )
    if not np.any(valid):
        return 0.0, 1.0

    finite = values[valid].astype(np.float32, copy=False)
    lower, upper = [float(value) for value in percentile_range]
    vmin, vmax = np.percentile(finite, [lower, upper])
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
    if np.isclose(vmin, vmax):
        padding = max(abs(float(vmin)) * 0.01, 1e-6)
        vmin -= padding
        vmax += padding
    return float(vmin), float(vmax)


def _write_float_png(
    output_path: str | Path,
    values: np.ndarray,
    *,
    nodata: float,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> dict[str, object]:
    """Write a full-resolution color PNG from a float index array."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "PNG export requires matplotlib. Install it in the active notebook "
            "kernel with `%pip install matplotlib`, restart the kernel, and rerun."
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    array = np.asarray(values, dtype=np.float32)
    mask = (
        ~np.isfinite(array)
        | np.isclose(array, float(nodata))
    )
    plotted = np.ma.array(array, mask=mask)

    if vmin is None or vmax is None:
        vmin, vmax = _index_png_display_range(
            array,
            nodata=nodata,
        )

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad((0.0, 0.0, 0.0, 0.0))
    plt.imsave(
        output_path,
        plotted,
        cmap=cmap_obj,
        vmin=float(vmin),
        vmax=float(vmax),
        origin="upper",
    )

    return {
        "path": str(output_path),
        "cmap": cmap,
        "display_min": float(vmin),
        "display_max": float(vmax),
        "width": int(array.shape[1]),
        "height": int(array.shape[0]),
    }


def _write_scl_png(
    output_path: str | Path,
    values: np.ndarray,
    *,
    nodata: int = 255,
) -> Path:
    """Write the categorical Sentinel-2 SCL layer as a full-resolution PNG."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except ImportError as exc:
        raise RuntimeError(
            "PNG export requires matplotlib. Install it in the active notebook kernel."
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values)
    valid = (
        (array != nodata)
        & np.isin(array, list(SENTINEL2_SCL_CLASSES))
    )
    plotted = np.ma.array(array, mask=~valid)
    colors = [
        SENTINEL2_SCL_CLASSES[class_id]["color"]
        for class_id in range(12)
    ]
    cmap = ListedColormap(colors)
    cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    norm = BoundaryNorm(np.arange(-0.5, 12.5, 1.0), cmap.N)
    plt.imsave(output_path, plotted, cmap=cmap, vmin=-0.5, vmax=11.5, origin="upper")
    return output_path


def _write_binary_png(
    output_path: str | Path,
    values: np.ndarray,
    *,
    true_value: int = 1,
) -> Path:
    """Write a binary mask PNG without introducing intermediate GeoTIFFs."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("PNG export requires matplotlib.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values)
    rendered = (array == true_value).astype(np.uint8)
    plt.imsave(output_path, rendered, cmap="gray", vmin=0, vmax=1, origin="upper")
    return output_path


def _write_interpreted_change_png(
    output_path: str | Path,
    values: np.ndarray,
    *,
    nodata: int = 255,
) -> Path:
    """Write interpreted categorical change classes as a PNG."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except ImportError as exc:
        raise RuntimeError("PNG export requires matplotlib.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values)
    valid_ids = list(SENTINEL2_INTERPRETED_CHANGE_CLASSES)
    valid = (array != nodata) & np.isin(array, valid_ids)
    plotted = np.ma.array(array, mask=~valid)
    colors = [
        SENTINEL2_INTERPRETED_CHANGE_CLASSES[class_id]["color"]
        for class_id in valid_ids
    ]
    cmap = ListedColormap(colors)
    cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    norm = BoundaryNorm(np.arange(-0.5, len(valid_ids) + 0.5, 1.0), cmap.N)
    plt.imsave(output_path, plotted, cmap=cmap, vmin=-0.5, vmax=float(len(valid_ids)) - 0.5, origin="upper")
    return output_path


def _write_index_comparison_panel_png(
    output_path: str | Path,
    first_values: np.ndarray,
    second_values: np.ndarray,
    changes: np.ndarray,
    *,
    index_name: str,
    first_date: str,
    second_date: str,
    nodata: float,
) -> Path:
    """Write one human-readable first/second/change comparison panel as PNG."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("PNG export requires matplotlib.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_first = np.isfinite(first_values) & ~np.isclose(first_values, nodata)
    valid_second = np.isfinite(second_values) & ~np.isclose(second_values, nodata)
    combined = np.concatenate([
        first_values[valid_first],
        second_values[valid_second],
    ]) if np.any(valid_first) or np.any(valid_second) else np.array([], dtype=np.float32)

    if combined.size:
        vmin, vmax = np.percentile(combined, [2.0, 98.0])
        if np.isclose(vmin, vmax):
            vmax = float(vmin) + 1e-6
    else:
        vmin, vmax = 0.0, 1.0

    valid_change = np.isfinite(changes) & ~np.isclose(changes, nodata)
    if np.any(valid_change):
        change_limit = float(np.percentile(np.abs(changes[valid_change]), 98.0))
        change_limit = max(change_limit, 1e-6)
    else:
        change_limit = 1.0

    first_plot = np.ma.array(first_values, mask=~valid_first)
    second_plot = np.ma.array(second_values, mask=~valid_second)
    change_plot = np.ma.array(changes, mask=~valid_change)
    cmap = SENTINEL2_INDEX_PREVIEW_COLORMAPS.get(index_name, "viridis")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(index_name)
    im0 = axes[0].imshow(first_plot, cmap=cmap, vmin=float(vmin), vmax=float(vmax))
    axes[1].imshow(second_plot, cmap=cmap, vmin=float(vmin), vmax=float(vmax))
    im2 = axes[2].imshow(change_plot, cmap="RdBu_r", vmin=-change_limit, vmax=change_limit)
    axes[0].set_title(first_date)
    axes[1].set_title(second_date)
    axes[2].set_title(f"Change: {second_date} - {first_date}")
    for axis in axes:
        axis.set_axis_off()
    fig.colorbar(im0, ax=axes[:2], fraction=0.025, pad=0.02)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _display_png_gallery(paths: Sequence[str | Path], *, columns: int = 4) -> None:
    """Display exported PNG files in the notebook without requiring GeoTIFF outputs."""
    try:
        import base64
        import html
        from IPython.display import HTML, display
    except ImportError:
        return

    cards: list[str] = []
    for value in paths:
        path = Path(value)
        if not path.is_file():
            continue
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        cards.append(
            "<div style='border:1px solid; padding:8px; min-width:0;'>"
            f"<img src='data:image/png;base64,{encoded}' "
            "style='width:100%;height:auto;display:block;'>"
            f"<div style='margin-top:5px;'><code>{html.escape(path.name)}</code></div>"
            "</div>"
        )
    if not cards:
        return
    display(HTML(
        f"<div style='display:grid;grid-template-columns:repeat({max(1, int(columns))},"
        "minmax(220px,1fr));gap:10px;'>" + "".join(cards) + "</div>"
    ))


def calculate_sentinel2_indices(
    input_tif: str | Path,
    *,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    output_tif: str | Path | None = None,
    output_dir: str | Path | None = None,
    filename_prefix: str = "",
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
    show_preview: bool = False,
    show_scl_preview: bool = True,
    preview_columns: int = 4,
    preview_max_size: int = 800,
    export_png: bool = True,
    write_tiff: bool = False,
    write_metadata: bool = True,
) -> dict[str, object]:
    """
    Calculate Sentinel-2 spectral indices.

    User-facing outputs are PNG-only by default. GeoTIFF output is retained
    only as an opt-in internal compatibility mode (``write_tiff=True``), used
    by the comparison pipeline for temporary numeric processing and normally
    deleted before the comparison returns.

    PNG files preserve the source raster width/height and therefore preserve
    pixel-to-pixel visual alignment, but PNG itself does not store CRS/affine
    georeferencing or the original float32 index values. Those spatial details
    are recorded in the JSON metadata sidecar.
    """
    del preview_max_size  # PNGs are exported at full raster resolution.

    input_path = Path(input_tif)
    if not input_path.is_file():
        raise FileNotFoundError(f"Sentinel-2 TIFF not found: {input_path}")

    requested = _normalize_sentinel2_indices(indices)
    required_bands = sorted({
        band
        for index_name in requested
        for band in INDEX_METADATA[index_name]["bands"]
    })

    legacy_tif_path = Path(output_tif) if output_tif is not None else None
    if output_dir is not None:
        png_dir = Path(output_dir)
    elif legacy_tif_path is not None:
        png_dir = legacy_tif_path.parent
    else:
        png_dir = input_path.parent / f"{input_path.stem}_spectral_indices"
    png_dir.mkdir(parents=True, exist_ok=True)

    prefix = _sanitize_png_prefix(filename_prefix)
    if not prefix and legacy_tif_path is not None:
        legacy_stem = legacy_tif_path.stem
        if legacy_stem.endswith("_spectral_indices"):
            legacy_stem = legacy_stem[:-len("_spectral_indices")]
        # Keep old direct callers distinct without making normal event outputs noisy.
        if legacy_stem and legacy_stem != input_path.stem:
            prefix = _sanitize_png_prefix(legacy_stem)

    output_pngs: dict[str, Path] = {}
    png_records: list[dict[str, object]] = []
    output_tif_path: Path | None = None

    with rasterio.open(input_path) as src:
        band_ids = _read_sentinel2_band_mapping(input_path, src)
        missing = [band for band in required_bands if band not in band_ids]
        if missing:
            available = ", ".join(sorted(band_ids)) or "no named Sentinel-2 bands"
            raise ValueError(
                "The input TIFF is missing required bands: "
                + ", ".join(missing)
                + f". Available bands: {available}"
            )

        raw: dict[str, np.ndarray] = {}
        valid_masks: dict[str, np.ndarray] = {}
        for band_name in required_bands:
            band_id = band_ids[band_name]
            array = src.read(band_id).astype(np.float32)
            mask = src.read_masks(band_id) > 0
            band_nodata = src.nodatavals[band_id - 1]
            if band_nodata is not None and np.isfinite(band_nodata):
                mask &= array != band_nodata
            mask &= np.isfinite(array)
            raw[band_name] = array
            valid_masks[band_name] = mask

        if reflectance_scale == "auto":
            samples = [
                float(np.nanpercentile(np.abs(values[valid_masks[name]]), 99))
                for name, values in raw.items()
                if np.any(valid_masks[name])
            ]
            sample_max = max(samples) if samples else 1.0
            scale = 10000.0 if sample_max > 2.0 else 1.0
        else:
            scale = float(reflectance_scale)
            if scale <= 0:
                raise ValueError("reflectance_scale must be greater than zero.")

        bands = {name: values / scale for name, values in raw.items()}
        print(f"Reflectance scale used: {scale:g}")

        def valid_for(*names: str) -> np.ndarray:
            result = np.ones((src.height, src.width), dtype=bool)
            for name in names:
                result &= valid_masks[name]
            return result

        B02 = bands.get("B02")
        B03 = bands.get("B03")
        B04 = bands.get("B04")
        B05 = bands.get("B05")
        B08 = bands.get("B08")
        B11 = bands.get("B11")
        B12 = bands.get("B12")
        calculated: dict[str, np.ndarray] = {}

        for index_name in requested:
            if index_name == "NDVI":
                calculated[index_name] = _safe_ratio(B08 - B04, B08 + B04, valid_for("B08", "B04"), nodata=nodata)
            elif index_name == "NDWI":
                calculated[index_name] = _safe_ratio(B03 - B08, B03 + B08, valid_for("B03", "B08"), nodata=nodata)
            elif index_name == "MNDWI":
                calculated[index_name] = _safe_ratio(B03 - B11, B03 + B11, valid_for("B03", "B11"), nodata=nodata)
            elif index_name == "NDMI":
                calculated[index_name] = _safe_ratio(B08 - B11, B08 + B11, valid_for("B08", "B11"), nodata=nodata)
            elif index_name == "BSI":
                numerator = (B11 + B04) - (B08 + B02)
                denominator = (B11 + B04) + (B08 + B02)
                calculated[index_name] = _safe_ratio(numerator, denominator, valid_for("B11", "B04", "B08", "B02"), nodata=nodata)
            elif index_name == "EVI":
                calculated[index_name] = _safe_ratio(2.5 * (B08 - B04), B08 + 6.0 * B04 - 7.5 * B02 + 1.0, valid_for("B08", "B04", "B02"), nodata=nodata)
            elif index_name == "EVI2":
                calculated[index_name] = _safe_ratio(2.5 * (B08 - B04), B08 + 2.4 * B04 + 1.0, valid_for("B08", "B04"), nodata=nodata)
            elif index_name == "NBR":
                calculated[index_name] = _safe_ratio(B08 - B12, B08 + B12, valid_for("B08", "B12"), nodata=nodata)
            elif index_name == "NDRE":
                calculated[index_name] = _safe_ratio(B08 - B05, B08 + B05, valid_for("B08", "B05"), nodata=nodata)
            elif index_name == "SAVI":
                calculated[index_name] = _safe_ratio(1.5 * (B08 - B04), B08 + B04 + 0.5, valid_for("B08", "B04"), nodata=nodata)
            elif index_name == "MSAVI":
                valid = valid_for("B08", "B04")
                radicand = (2.0 * B08 + 1.0) ** 2 - 8.0 * (B08 - B04)
                usable = valid & np.isfinite(radicand) & (radicand >= 0)
                result = np.full(B08.shape, nodata, dtype=np.float32)
                result[usable] = 0.5 * (2.0 * B08[usable] + 1.0 - np.sqrt(radicand[usable]))
                calculated[index_name] = result
            elif index_name == "GNDVI":
                calculated[index_name] = _safe_ratio(B08 - B03, B08 + B03, valid_for("B08", "B03"), nodata=nodata)
            elif index_name == "NDBI":
                calculated[index_name] = _safe_ratio(B11 - B08, B11 + B08, valid_for("B11", "B08"), nodata=nodata)
            elif index_name == "CIrededge":
                ratio = _safe_ratio(B08, B05, valid_for("B08", "B05"), nodata=nodata)
                ratio[ratio != nodata] -= 1.0
                calculated[index_name] = ratio
            elif index_name == "BAI":
                denominator = (0.1 - B04) ** 2 + (0.06 - B08) ** 2
                calculated[index_name] = _safe_ratio(np.ones(B04.shape, dtype=np.float32), denominator, valid_for("B04", "B08"), nodata=nodata)

        if export_png:
            for index_name in requested:
                png_path = png_dir / f"{prefix}{index_name}.png"
                record = _write_float_png(
                    png_path,
                    calculated[index_name],
                    nodata=nodata,
                    cmap=SENTINEL2_INDEX_PREVIEW_COLORMAPS.get(index_name, "viridis"),
                )
                output_pngs[index_name] = png_path
                png_records.append({"name": index_name, **record})

            scl_band_id = band_ids.get("SCL")
            if scl_band_id is not None and show_scl_preview:
                scl = src.read(scl_band_id)
                scl_png = _write_scl_png(png_dir / f"{prefix}SCL.png", scl, nodata=255)
                output_pngs["SCL"] = scl_png

        if write_tiff:
            output_tif_path = legacy_tif_path or (png_dir / f"{prefix}spectral_indices.tif")
            output_tif_path.parent.mkdir(parents=True, exist_ok=True)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                count=len(requested),
                dtype="float32",
                nodata=nodata,
                compress="deflate",
                predictor=3,
                BIGTIFF="IF_SAFER",
            )
            with rasterio.open(output_tif_path, "w", **profile) as dst:
                for output_band_id, index_name in enumerate(requested, start=1):
                    dst.write(calculated[index_name], output_band_id)
                    dst.set_band_description(output_band_id, index_name)
                dst.update_tags(
                    product="Sentinel-2 spectral indices",
                    source_tif=str(input_path),
                    reflectance_scale=str(scale),
                    index_names=",".join(requested),
                )

        spatial_metadata = {
            "crs": str(src.crs) if src.crs is not None else None,
            "transform": [float(value) for value in src.transform[:6]],
            "width": int(src.width),
            "height": int(src.height),
            "bounds": [float(value) for value in src.bounds],
            "resolution": [abs(float(src.transform.a)), abs(float(src.transform.e))],
        }

    metadata_path = png_dir / f"{prefix}spectral_indices_metadata.json"
    metadata = {
        "source_tif": str(input_path),
        "output_format": "PNG",
        "png_note": (
            "PNG files are visualization products. They preserve raster width/height "
            "but do not store CRS/affine georeferencing or exact float32 index values."
        ),
        "spatial_reference": spatial_metadata,
        "reflectance_scale": scale,
        "nodata": nodata,
        "pngs": {name: str(path) for name, path in output_pngs.items()},
        "png_display": png_records,
        "temporary_or_requested_tiff": str(output_tif_path) if output_tif_path else None,
        "bands": [
            {"id": band_id, "name": name, **INDEX_METADATA[name]}
            for band_id, name in enumerate(requested, start=1)
        ],
    }
    if write_metadata:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if export_png:
        print(f"Created {len(output_pngs)} PNG file(s) in: {png_dir}")
    if output_tif_path is not None:
        print(f"Created temporary/explicit indices TIFF: {output_tif_path}")
    if write_metadata:
        print(f"Created metadata JSON: {metadata_path}")

    if show_preview and output_pngs:
        _display_png_gallery(list(output_pngs.values()), columns=preview_columns)

    return {
        "source_tif": input_path,
        "output_dir": png_dir,
        "output_pngs": output_pngs,
        "output_tif": output_tif_path,
        "metadata_json": metadata_path if write_metadata else None,
        "preview_displayed": bool(show_preview),
        "scl_preview_requested": bool(show_scl_preview),
        "id_to_index": {i: name for i, name in enumerate(requested, start=1)},
    }

def _resolve_indices_root(
    root_dir: str | Path = "output/downloads",
) -> Path:
    """Resolve the notebook-wide derived-products root: output/indexes."""
    supplied = Path(root_dir).expanduser()
    name = supplied.name.lower()
    parent_name = supplied.parent.name.lower()

    if name == "indexes":
        return supplied.resolve()
    if name == "downloads":
        return (supplied.parent / "indexes").resolve()
    if name == "output":
        return (supplied / "indexes").resolve()
    if name == "packages":
        return (supplied.parent / "indexes").resolve()
    if name in {"sentinel-2", "sentinel_2"} and parent_name == "packages":
        return (supplied.parent.parent / "indexes").resolve()

    # Project/notebook root fallback.
    return (supplied / "output" / "indexes").resolve()


def _infer_date_from_path(path: str | Path) -> str | None:
    """Infer YYYY-MM-DD from a package path or Sentinel-2 filename."""
    candidate = Path(path)

    for part in reversed(candidate.parts):
        try:
            return date_type.fromisoformat(part).isoformat()
        except ValueError:
            pass

    match = re.search(r"(?<!\\d)(20\\d{2})(\\d{2})(\\d{2})(?!\\d)", candidate.name)
    if match:
        try:
            return date_type(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            ).isoformat()
        except ValueError:
            return None

    return None

def create_sentinel2_indices(
    root_dir: str | Path = "output/downloads",
    *,
    input_tif: str | Path | None = None,
    date_hint: str | None = None,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    output_tif: str | Path | None = None,
    output_dir: str | Path | None = None,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
    show_preview: bool = False,
    show_scl_preview: bool = True,
    preview_columns: int = 4,
    preview_max_size: int = 800,
) -> dict[str, object]:
    """Find a packaged Sentinel-2 stack and export each requested index as PNG."""
    selected_tif = (
        Path(input_tif)
        if input_tif is not None
        else find_sentinel2_stack(root_dir, date_hint=date_hint)
    )

    output_date = (
        _normalize_date(date_hint)
        if date_hint is not None
        else (_infer_date_from_path(selected_tif) or "undated")
    )
    if output_dir is not None:
        resolved_output_dir = Path(output_dir)
    elif output_tif is not None:
        # Backward-compatible: use the parent of the old TIFF destination.
        resolved_output_dir = Path(output_tif).parent
    else:
        resolved_output_dir = (
            _resolve_indices_root(root_dir)
            / "sentinel-2"
            / output_date
        )

    return calculate_sentinel2_indices(
        selected_tif,
        indices=indices,
        output_dir=resolved_output_dir,
        reflectance_scale=reflectance_scale,
        nodata=nodata,
        show_preview=show_preview,
        show_scl_preview=show_scl_preview,
        preview_columns=preview_columns,
        preview_max_size=preview_max_size,
        export_png=True,
        write_tiff=False,
    )

DEFAULT_SENTINEL2_CHANGE_THRESHOLDS: dict[str, float] = {
    "NDVI": 0.05,
    "NDWI": 0.05,
    "MNDWI": 0.05,
    "NDMI": 0.05,
    "BSI": 0.05,
    "EVI": 0.05,
    "EVI2": 0.05,
    "NBR": 0.05,
    "NDRE": 0.05,
    "SAVI": 0.05,
    "MSAVI": 0.05,
    "GNDVI": 0.05,
    "NDBI": 0.05,
    "CIrededge": 0.10,
    "BAI": 1.00,
}

SENTINEL2_INTERPRETED_CHANGE_CLASSES: dict[int, dict[str, str]] = {
    0: {
        "name": "Other valid / no highlighted change",
        "color": "#d9d9d9",
        "description": "Valid pixel without one of the highlighted persistence-monitoring transitions.",
    },
    1: {
        "name": "Stable vegetation",
        "color": "#1a9850",
        "description": "SCL vegetation in both dates.",
    },
    2: {
        "name": "Vegetation to not vegetated",
        "color": "#fdae61",
        "description": "SCL changed from vegetation to not vegetated.",
    },
    3: {
        "name": "Possible built-up / road development",
        "color": "#7f0000",
        "description": (
            "Vegetation changed to not vegetated while NDVI decreased and "
            "NDBI or BSI increased. This is an inference, not a definitive "
            "building or road classification."
        ),
    },
    4: {
        "name": "Not vegetated to vegetation",
        "color": "#66bd63",
        "description": "Possible vegetation gain, regrowth, or seasonal vegetation recovery.",
    },
    5: {
        "name": "Stable water",
        "color": "#2c7bb6",
        "description": "SCL water in both dates.",
    },
    6: {
        "name": "Water gain / inundation",
        "color": "#00bfff",
        "description": "Second date is classified as water while the first date is not.",
    },
    7: {
        "name": "Water loss / drying",
        "color": "#f46d43",
        "description": "First date is classified as water while the second date is not.",
    },
    8: {
        "name": "Other SCL class change",
        "color": "#984ea3",
        "description": "A valid SCL transition not represented by the highlighted categories.",
    },
}

DEFAULT_SENTINEL2_INTERPRETATION_THRESHOLDS: dict[str, float] = {
    "ndvi_loss": 0.10,
    "built_up_gain": 0.05,
}



def _normalize_sentinel2_indices(
    indices: Sequence[str],
) -> list[str]:
    """Normalize and validate a requested spectral-index sequence."""
    requested: list[str] = []

    for value in indices:
        canonical = str(value).strip()

        if canonical.lower() == "cirededge":
            canonical = "CIrededge"
        else:
            canonical = canonical.upper()

        if canonical not in INDEX_METADATA:
            valid_names = ", ".join(DEFAULT_SENTINEL2_INDICES)
            raise ValueError(
                f"Unsupported index '{value}'. Valid values: {valid_names}"
            )

        if canonical not in requested:
            requested.append(canonical)

    if not requested:
        raise ValueError("At least one Sentinel-2 index must be requested.")

    return requested


def find_sentinel2_stacks(
    root_dir: str | Path,
    *,
    date_hint: DateValue,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    require_scl: bool = False,
) -> list[Path]:
    """
    Find every packaged Sentinel-2 COMBINED TIFF for one acquisition date.

    This supports a bbox intersecting more than one MGRS tile. Only the
    packaged Sentinel-2 directory is searched; raw files under
    ``output/downloads`` are never inspected.
    """
    package_root = _resolve_sentinel2_packages_dir(root_dir)
    normalized_date = _normalize_date(date_hint)
    requested = _normalize_sentinel2_indices(indices)

    required_bands = {
        band
        for index_name in requested
        for band in INDEX_METADATA[index_name]["bands"]
    }

    dated_candidates: list[tuple[bool, Path]] = []
    inspected: list[str] = []

    for tif_path in _iter_tiff_files(package_root):
        lower_name = tif_path.name.lower()
        lower_path = str(tif_path).lower()

        if any(
            token in lower_name
            for token in (
                "spectral_indices",
                "index_changes",
                "indices_aligned",
                "scl_aligned",
                "valid_comparison_mask",
                "scl_changed",
            )
        ):
            continue

        if "comparisons" in lower_path:
            continue

        if not _date_matches_path(tif_path, normalized_date):
            continue

        try:
            with rasterio.open(tif_path) as src:
                mapping = _read_sentinel2_band_mapping(
                    tif_path,
                    src,
                )
        except rasterio.errors.RasterioIOError:
            continue

        missing = sorted(required_bands - set(mapping))
        missing_scl = require_scl and "SCL" not in mapping

        inspected.append(
            f"{tif_path} -> "
            + (
                "valid"
                if not missing and not missing_scl
                else (
                    "missing "
                    + ", ".join(
                        missing
                        + (["SCL"] if missing_scl else [])
                    )
                )
            )
        )

        if missing or missing_scl:
            continue

        dated_candidates.append(
            ("combined" in lower_name, tif_path)
        )

    if not dated_candidates:
        details = "\n".join(inspected[:30])

        if len(inspected) > 30:
            details += (
                f"\n... and {len(inspected) - 30} more packaged TIFF files."
            )

        raise FileNotFoundError(
            "No packaged Sentinel-2 COMBINED TIFFs were found for "
            f"{normalized_date}.\n\n"
            f"Searched package directory only:\n  - {package_root}"
            + (
                "\n\nInspected date-matching TIFFs:\n" + details
                if details
                else "\n\nNo TIFFs matched the requested date."
            )
        )

    combined_candidates = [
        path
        for is_combined, path in dated_candidates
        if is_combined
    ]

    selected = (
        combined_candidates
        if combined_candidates
        else [path for _, path in dated_candidates]
    )

    selected = sorted(
        {path.resolve() for path in selected},
        key=lambda path: str(path).lower(),
    )

    print(
        f"Sentinel-2 packages for {normalized_date}: "
        f"{len(selected)} stack(s)"
    )
    for path in selected:
        print(f"  - {path}")

    return selected


def _normalize_stack_paths(
    values: Sequence[str | Path] | None,
) -> list[Path] | None:
    if values is None:
        return None

    paths = [Path(value).expanduser().resolve() for value in values]

    if not paths:
        raise ValueError("The explicit TIFF path list cannot be empty.")

    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The following Sentinel-2 package TIFFs do not exist:\n  - "
            + "\n  - ".join(str(path) for path in missing)
        )

    return paths


def _build_sentinel2_comparison_grid(
    first_stacks: Sequence[Path],
    second_stacks: Sequence[Path],
    *,
    reference: str = "first",
    target_resolution: float | Sequence[float] | None = None,
    max_pixels: int = 40_000_000,
) -> dict[str, object]:
    """
    Build one exact target grid shared by both acquisition dates.

    The target CRS and pixel origin come from the selected reference date.
    Bounds from all granules in both dates are transformed to that CRS and
    snapped to the reference pixel grid.
    """
    import math
    from rasterio.transform import Affine
    from rasterio.warp import transform_bounds

    reference_key = str(reference).strip().lower()
    if reference_key not in {"first", "second"}:
        raise ValueError("reference must be 'first' or 'second'.")

    reference_stacks = (
        first_stacks
        if reference_key == "first"
        else second_stacks
    )

    if not reference_stacks:
        raise ValueError("No reference Sentinel-2 stacks were supplied.")

    with rasterio.open(reference_stacks[0]) as reference_src:
        if reference_src.crs is None:
            raise ValueError(
                f"Reference TIFF has no CRS: {reference_stacks[0]}"
            )

        reference_crs = reference_src.crs
        reference_transform = reference_src.transform

        default_x_res = abs(float(reference_transform.a))
        default_y_res = abs(float(reference_transform.e))

        if default_x_res <= 0 or default_y_res <= 0:
            raise ValueError(
                f"Invalid reference pixel size in {reference_stacks[0]}"
            )

        anchor_x = float(reference_transform.c)
        anchor_y = float(reference_transform.f)

    if target_resolution is None:
        x_res = default_x_res
        y_res = default_y_res
    elif isinstance(target_resolution, (int, float)):
        x_res = y_res = float(target_resolution)
    else:
        values = [float(value) for value in target_resolution]
        if len(values) != 2:
            raise ValueError(
                "target_resolution must be one number or two values "
                "(x_resolution, y_resolution)."
            )
        x_res, y_res = values

    if x_res <= 0 or y_res <= 0:
        raise ValueError("target_resolution values must be positive.")

    transformed_bounds: list[tuple[float, float, float, float]] = []

    for tif_path in [*first_stacks, *second_stacks]:
        with rasterio.open(tif_path) as src:
            if src.crs is None:
                raise ValueError(f"TIFF has no CRS: {tif_path}")

            if src.crs == reference_crs:
                bounds = tuple(float(value) for value in src.bounds)
            else:
                bounds = transform_bounds(
                    src.crs,
                    reference_crs,
                    *src.bounds,
                    densify_pts=21,
                )

            transformed_bounds.append(bounds)

    min_x = min(bounds[0] for bounds in transformed_bounds)
    min_y = min(bounds[1] for bounds in transformed_bounds)
    max_x = max(bounds[2] for bounds in transformed_bounds)
    max_y = max(bounds[3] for bounds in transformed_bounds)

    left = anchor_x + math.floor(
        (min_x - anchor_x) / x_res
    ) * x_res
    right = anchor_x + math.ceil(
        (max_x - anchor_x) / x_res
    ) * x_res
    top = anchor_y - math.floor(
        (anchor_y - max_y) / y_res
    ) * y_res
    bottom = anchor_y - math.ceil(
        (anchor_y - min_y) / y_res
    ) * y_res

    width = int(round((right - left) / x_res))
    height = int(round((top - bottom) / y_res))

    if width < 1 or height < 1:
        raise ValueError(
            "The calculated comparison grid has invalid dimensions."
        )

    pixel_count = width * height
    if pixel_count > int(max_pixels):
        raise ValueError(
            "The comparison grid is too large for in-memory processing: "
            f"{width} x {height} = {pixel_count:,} pixels. "
            "Use a smaller bbox or increase max_pixels explicitly."
        )

    transform = Affine(
        x_res,
        0.0,
        left,
        0.0,
        -y_res,
        top,
    )

    return {
        "crs": reference_crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": (left, bottom, right, top),
        "resolution": (x_res, y_res),
        "reference": reference_key,
        "pixel_count": pixel_count,
    }


def _create_index_tiffs_for_stacks(
    stacks: Sequence[Path],
    *,
    date_value: str,
    indices: Sequence[str],
    output_dir: Path,
    reflectance_scale: float | str,
    nodata: float,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    import contextlib
    import io

    for stack_index, stack_path in enumerate(stacks):
        output_path = output_dir / (
            f"{stack_index:02d}_{stack_path.stem}_spectral_indices.tif"
        )

        # Suppress the full per-index report for every intermediate granule.
        # The final comparison prints one concise summary and writes all
        # per-index details to CSV/JSON.
        with contextlib.redirect_stdout(io.StringIO()):
            result = calculate_sentinel2_indices(
                stack_path,
                indices=indices,
                output_tif=output_path,
                reflectance_scale=reflectance_scale,
                nodata=nodata,
                show_preview=False,
                show_scl_preview=False,
                export_png=False,
                write_tiff=True,
                write_metadata=False,
            )

        outputs.append(Path(result["output_tif"]))
        print(f"  Prepared indices: {stack_path.name}")

    return outputs


def _index_band_mapping(
    src: rasterio.io.DatasetReader,
) -> dict[str, int]:
    mapping: dict[str, int] = {}

    for band_id in range(1, src.count + 1):
        description = src.descriptions[band_id - 1]
        if description:
            mapping[str(description)] = band_id

    return mapping


def _mosaic_continuous_tiffs(
    tiffs: Sequence[Path],
    *,
    indices: Sequence[str],
    grid: dict[str, object],
    nodata: float,
) -> np.ndarray:
    """Align and mosaic continuous index TIFFs onto one exact grid."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    height = int(grid["height"])
    width = int(grid["width"])
    destination_crs = grid["crs"]
    destination_transform = grid["transform"]

    sums = np.zeros(
        (len(indices), height, width),
        dtype=np.float32,
    )
    counts = np.zeros(
        (len(indices), height, width),
        dtype=np.uint16,
    )

    for tif_path in tiffs:
        with rasterio.open(tif_path) as src:
            mapping = _index_band_mapping(src)
            missing = [name for name in indices if name not in mapping]

            if missing:
                raise ValueError(
                    f"{tif_path} is missing index bands: "
                    + ", ".join(missing)
                )

            source_nodata = (
                float(src.nodata)
                if src.nodata is not None
                else float(nodata)
            )

            for output_index, index_name in enumerate(indices):
                temporary = np.full(
                    (height, width),
                    nodata,
                    dtype=np.float32,
                )

                reproject(
                    source=rasterio.band(
                        src,
                        mapping[index_name],
                    ),
                    destination=temporary,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=source_nodata,
                    dst_transform=destination_transform,
                    dst_crs=destination_crs,
                    dst_nodata=nodata,
                    resampling=Resampling.bilinear,
                    num_threads=1,
                )

                valid = (
                    np.isfinite(temporary)
                    & ~np.isclose(temporary, nodata)
                )
                sums[output_index, valid] += temporary[valid]
                counts[output_index, valid] += 1

    mosaic = np.full(
        (len(indices), height, width),
        nodata,
        dtype=np.float32,
    )
    valid_counts = counts > 0
    mosaic[valid_counts] = (
        sums[valid_counts] / counts[valid_counts]
    )

    return mosaic


def _mosaic_scl_stacks(
    stacks: Sequence[Path],
    *,
    grid: dict[str, object],
    scl_nodata: int = 255,
) -> np.ndarray | None:
    """
    Align and mosaic SCL using nearest-neighbour resampling only.
    """
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    height = int(grid["height"])
    width = int(grid["width"])
    destination = np.full(
        (height, width),
        scl_nodata,
        dtype=np.uint8,
    )
    found_scl = False

    for tif_path in stacks:
        with rasterio.open(tif_path) as src:
            mapping = _read_sentinel2_band_mapping(
                tif_path,
                src,
            )
            scl_band_id = mapping.get("SCL")

            if scl_band_id is None:
                continue

            found_scl = True
            temporary = np.full(
                (height, width),
                scl_nodata,
                dtype=np.uint8,
            )

            source_scl_nodata = src.nodata if src.nodata is not None else 0

            reproject(
                source=rasterio.band(src, scl_band_id),
                destination=temporary,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=source_scl_nodata,
                dst_transform=grid["transform"],
                dst_crs=grid["crs"],
                dst_nodata=scl_nodata,
                resampling=Resampling.nearest,
                num_threads=1,
            )

            valid = temporary != scl_nodata
            fill = valid & (destination == scl_nodata)
            destination[fill] = temporary[fill]

    return destination if found_scl else None


def _write_comparison_multiband_tif(
    output_path: Path,
    arrays: np.ndarray,
    *,
    band_names: Sequence[str],
    grid: dict[str, object],
    nodata: float,
    tags: dict[str, str] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    profile = {
        "driver": "GTiff",
        "height": int(grid["height"]),
        "width": int(grid["width"]),
        "count": len(band_names),
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": nodata,
        "compress": "deflate",
        "predictor": 3,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        for band_id, band_name in enumerate(band_names, start=1):
            dst.write(
                arrays[band_id - 1].astype(np.float32),
                band_id,
            )
            dst.set_band_description(band_id, band_name)

        if tags:
            dst.update_tags(**tags)

    return output_path


def _write_comparison_uint8_tif(
    output_path: Path,
    array: np.ndarray,
    *,
    description: str,
    grid: dict[str, object],
    nodata: int,
    tags: dict[str, str] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    profile = {
        "driver": "GTiff",
        "height": int(grid["height"]),
        "width": int(grid["width"]),
        "count": 1,
        "dtype": "uint8",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": nodata,
        "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array.astype(np.uint8), 1)
        dst.set_band_description(1, description)

        if tags:
            dst.update_tags(**tags)

    return output_path


def _comparison_pixel_area_m2(
    grid: dict[str, object],
) -> float | None:
    crs = grid["crs"]

    if crs is None or not getattr(crs, "is_projected", False):
        return None

    transform = grid["transform"]
    return abs(float(transform.a) * float(transform.e))


def _calculate_index_change_statistics(
    first_values: np.ndarray,
    second_values: np.ndarray,
    changes: np.ndarray,
    *,
    index_name: str,
    nodata: float,
    threshold: float,
    pixel_area_m2: float | None,
) -> dict[str, object]:
    valid = (
        np.isfinite(first_values)
        & np.isfinite(second_values)
        & np.isfinite(changes)
        & ~np.isclose(first_values, nodata)
        & ~np.isclose(second_values, nodata)
        & ~np.isclose(changes, nodata)
    )

    valid_count = int(np.count_nonzero(valid))

    if valid_count == 0:
        return {
            "index": index_name,
            "threshold": float(threshold),
            "valid_pixels": 0,
            "first_mean": None,
            "second_mean": None,
            "mean_change": None,
            "median_change": None,
            "std_change": None,
            "min_change": None,
            "max_change": None,
            "increased_pixels": 0,
            "decreased_pixels": 0,
            "persistent_pixels": 0,
            "increased_percent": None,
            "decreased_percent": None,
            "persistent_percent": None,
            "valid_area_km2": None,
        }

    first_valid = first_values[valid]
    second_valid = second_values[valid]
    change_valid = changes[valid]

    increased = int(
        np.count_nonzero(change_valid > threshold)
    )
    decreased = int(
        np.count_nonzero(change_valid < -threshold)
    )
    persistent = valid_count - increased - decreased

    return {
        "index": index_name,
        "threshold": float(threshold),
        "valid_pixels": valid_count,
        "first_mean": float(np.mean(first_valid)),
        "second_mean": float(np.mean(second_valid)),
        "mean_change": float(np.mean(change_valid)),
        "median_change": float(np.median(change_valid)),
        "std_change": float(np.std(change_valid)),
        "min_change": float(np.min(change_valid)),
        "max_change": float(np.max(change_valid)),
        "increased_pixels": increased,
        "decreased_pixels": decreased,
        "persistent_pixels": persistent,
        "increased_percent": 100.0 * increased / valid_count,
        "decreased_percent": 100.0 * decreased / valid_count,
        "persistent_percent": 100.0 * persistent / valid_count,
        "valid_area_km2": (
            valid_count * pixel_area_m2 / 1_000_000.0
            if pixel_area_m2 is not None
            else None
        ),
    }


def _calculate_scl_transitions(
    first_scl: np.ndarray,
    second_scl: np.ndarray,
    *,
    scl_nodata: int,
    pixel_area_m2: float | None,
) -> list[dict[str, object]]:
    valid = (
        (first_scl != scl_nodata)
        & (second_scl != scl_nodata)
        & np.isin(
            first_scl,
            list(SENTINEL2_SCL_CLASSES),
        )
        & np.isin(
            second_scl,
            list(SENTINEL2_SCL_CLASSES),
        )
    )

    total = int(np.count_nonzero(valid))
    if total == 0:
        return []

    codes = (
        first_scl[valid].astype(np.int16) * 12
        + second_scl[valid].astype(np.int16)
    )
    unique_codes, counts = np.unique(
        codes,
        return_counts=True,
    )

    records: list[dict[str, object]] = []

    for code, count in zip(unique_codes, counts):
        from_id = int(code // 12)
        to_id = int(code % 12)
        pixel_count = int(count)

        records.append(
            {
                "from_id": from_id,
                "from_class": SENTINEL2_SCL_CLASSES[from_id]["name"],
                "to_id": to_id,
                "to_class": SENTINEL2_SCL_CLASSES[to_id]["name"],
                "pixels": pixel_count,
                "percent": 100.0 * pixel_count / total,
                "area_km2": (
                    pixel_count * pixel_area_m2 / 1_000_000.0
                    if pixel_area_m2 is not None
                    else None
                ),
            }
        )

    records.sort(
        key=lambda row: int(row["pixels"]),
        reverse=True,
    )
    return records



def _mosaic_sentinel2_rgb_preview(
    stacks: Sequence[Path],
    *,
    grid: dict[str, object],
    max_preview_size: int,
) -> np.ndarray:
    """
    Build a low-memory RGB mosaic from packaged Sentinel-2 stacks.

    The preview uses B04/B03/B02, reprojects each source to a reduced version
    of the exact comparison grid, and averages overlapping granules. It is
    used only for notebook visualization; scientific outputs remain unchanged.
    """
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    full_width = int(grid["width"])
    full_height = int(grid["height"])
    preview_limit = max(64, int(max_preview_size))

    scale = min(
        1.0,
        preview_limit / max(full_width, full_height),
    )
    preview_width = max(1, int(round(full_width * scale)))
    preview_height = max(1, int(round(full_height * scale)))

    preview_transform = grid["transform"] * Affine.scale(
        full_width / preview_width,
        full_height / preview_height,
    )

    sums = np.zeros(
        (3, preview_height, preview_width),
        dtype=np.float32,
    )
    counts = np.zeros(
        (3, preview_height, preview_width),
        dtype=np.uint16,
    )
    found_rgb = False
    destination_nodata = -9999.0

    for tif_path in stacks:
        with rasterio.open(tif_path) as src:
            mapping = _read_sentinel2_band_mapping(
                tif_path,
                src,
            )
            required = ["B04", "B03", "B02"]
            if any(name not in mapping for name in required):
                continue

            found_rgb = True

            for output_index, band_name in enumerate(required):
                band_id = mapping[band_name]
                source_values = src.read(band_id).astype(np.float32)
                source_valid = src.read_masks(band_id) > 0

                source_nodata = src.nodatavals[band_id - 1]
                if source_nodata is None or not np.isfinite(source_nodata):
                    source_nodata = destination_nodata

                source_values[~source_valid] = float(source_nodata)

                temporary = np.full(
                    (preview_height, preview_width),
                    destination_nodata,
                    dtype=np.float32,
                )

                reproject(
                    source=source_values,
                    destination=temporary,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=float(source_nodata),
                    dst_transform=preview_transform,
                    dst_crs=grid["crs"],
                    dst_nodata=destination_nodata,
                    resampling=Resampling.bilinear,
                    num_threads=1,
                )

                valid = (
                    np.isfinite(temporary)
                    & ~np.isclose(temporary, destination_nodata)
                )
                sums[output_index, valid] += temporary[valid]
                counts[output_index, valid] += 1

    if not found_rgb:
        raise ValueError(
            "The selected Sentinel-2 package TIFFs do not expose B04, B03, "
            "and B02 for an RGB preview."
        )

    mosaic = np.full(
        sums.shape,
        np.nan,
        dtype=np.float32,
    )
    valid_counts = counts > 0
    mosaic[valid_counts] = (
        sums[valid_counts] / counts[valid_counts]
    )
    return mosaic


def _stretch_sentinel2_rgb_pair(
    first_rgb: np.ndarray,
    second_rgb: np.ndarray,
    *,
    percentile_range: Sequence[float] = (2.0, 98.0),
    gamma: float = 1.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one shared per-channel stretch to two RGB mosaics."""
    lower, upper = [float(value) for value in percentile_range]
    if not 0.0 <= lower < upper <= 100.0:
        raise ValueError(
            "RGB percentile_range must satisfy 0 <= lower < upper <= 100."
        )

    gamma_value = float(gamma)
    if gamma_value <= 0:
        raise ValueError("RGB gamma must be greater than zero.")

    outputs = [
        np.zeros(
            (first_rgb.shape[1], first_rgb.shape[2], 3),
            dtype=np.float32,
        ),
        np.zeros(
            (second_rgb.shape[1], second_rgb.shape[2], 3),
            dtype=np.float32,
        ),
    ]

    for channel in range(3):
        combined = np.concatenate(
            [
                first_rgb[channel][np.isfinite(first_rgb[channel])],
                second_rgb[channel][np.isfinite(second_rgb[channel])],
            ]
        )

        if combined.size == 0:
            continue

        display_min, display_max = np.percentile(
            combined,
            [lower, upper],
        )
        if np.isclose(display_min, display_max):
            display_max = float(display_min) + 1.0

        for output, values in zip(
            outputs,
            (first_rgb[channel], second_rgb[channel]),
        ):
            normalized = (
                values - float(display_min)
            ) / (
                float(display_max) - float(display_min)
            )
            normalized = np.clip(normalized, 0.0, 1.0)
            normalized = np.power(
                normalized,
                1.0 / gamma_value,
            )
            normalized[~np.isfinite(values)] = 0.0
            output[:, :, channel] = normalized

    return outputs[0], outputs[1]


def _interpret_sentinel2_changes(
    first_scl: np.ndarray,
    second_scl: np.ndarray,
    changes: np.ndarray,
    *,
    indices: Sequence[str],
    base_valid_mask: np.ndarray,
    invalid_scl_classes: Sequence[int],
    nodata: float,
    scl_nodata: int,
    pixel_area_m2: float | None,
    ndvi_loss_threshold: float,
    built_up_gain_threshold: float,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """
    Create a human-readable persistence/change interpretation map.

    Most categories are direct SCL transitions. The possible built-up/road
    category is a conservative inference requiring vegetation -> not
    vegetated, NDVI loss, and an increase in NDBI or BSI. It must not be
    presented as a definitive building/road classifier.
    """
    interpreted_nodata = 255
    interpreted = np.full(
        first_scl.shape,
        interpreted_nodata,
        dtype=np.uint8,
    )

    invalid_classes = {
        int(value)
        for value in invalid_scl_classes
    }
    valid = (
        base_valid_mask
        & (first_scl != scl_nodata)
        & (second_scl != scl_nodata)
        & np.isin(first_scl, list(SENTINEL2_SCL_CLASSES))
        & np.isin(second_scl, list(SENTINEL2_SCL_CLASSES))
        & ~np.isin(first_scl, list(invalid_classes))
        & ~np.isin(second_scl, list(invalid_classes))
    )

    interpreted[valid] = 0

    stable_vegetation = valid & (first_scl == 4) & (second_scl == 4)
    vegetation_loss = valid & (first_scl == 4) & (second_scl == 5)
    vegetation_gain = valid & (first_scl == 5) & (second_scl == 4)
    stable_water = valid & (first_scl == 6) & (second_scl == 6)
    water_gain = valid & (first_scl != 6) & (second_scl == 6)
    water_loss = valid & (first_scl == 6) & (second_scl != 6)
    other_change = valid & (first_scl != second_scl)

    interpreted[stable_vegetation] = 1
    interpreted[vegetation_loss] = 2
    interpreted[vegetation_gain] = 4
    interpreted[stable_water] = 5
    interpreted[water_gain] = 6
    interpreted[water_loss] = 7

    already_highlighted = np.isin(
        interpreted,
        [1, 2, 4, 5, 6, 7],
    )
    interpreted[other_change & ~already_highlighted] = 8

    index_positions = {
        name: position
        for position, name in enumerate(indices)
    }

    def change_for(name: str) -> np.ndarray | None:
        position = index_positions.get(name)
        if position is None:
            return None
        values = changes[position]
        return np.where(
            np.isfinite(values) & ~np.isclose(values, nodata),
            values,
            np.nan,
        )

    ndvi_change = change_for("NDVI")
    ndbi_change = change_for("NDBI")
    bsi_change = change_for("BSI")

    if ndvi_change is not None and (
        ndbi_change is not None or bsi_change is not None
    ):
        built_signal = np.zeros(
            first_scl.shape,
            dtype=bool,
        )

        if ndbi_change is not None:
            built_signal |= (
                ndbi_change >= float(built_up_gain_threshold)
            )
        if bsi_change is not None:
            built_signal |= (
                bsi_change >= float(built_up_gain_threshold)
            )

        possible_built = (
            vegetation_loss
            & np.isfinite(ndvi_change)
            & (ndvi_change <= -float(ndvi_loss_threshold))
            & built_signal
        )
        interpreted[possible_built] = 3

    total_valid = int(np.count_nonzero(valid))
    records: list[dict[str, object]] = []

    for class_id, metadata in SENTINEL2_INTERPRETED_CHANGE_CLASSES.items():
        pixel_count = int(
            np.count_nonzero(interpreted == class_id)
        )
        records.append(
            {
                "class_id": class_id,
                "change": metadata["name"],
                "pixels": pixel_count,
                "percent_of_valid": (
                    100.0 * pixel_count / total_valid
                    if total_valid
                    else None
                ),
                "area_km2": (
                    pixel_count * pixel_area_m2 / 1_000_000.0
                    if pixel_area_m2 is not None
                    else None
                ),
                "description": metadata["description"],
            }
        )

    return interpreted, records


def _write_dict_rows_csv(
    output_path: Path,
    rows: Sequence[dict[str, object]],
) -> Path:
    import csv

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        output_path.write_text("", encoding="utf-8")
        return output_path

    fieldnames = list(rows[0].keys())

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def display_sentinel2_comparison(
    comparison_result: dict[str, object],
    *,
    columns: int = 1,
    max_preview_size: int = 700,
    percentile_range: Sequence[float] = (2.0, 98.0),
    show_rgb_preview: bool = True,
    show_interpreted_changes: bool = True,
) -> None:
    """
    Display first date, second date, and change for every index.

    The two dates use the same display range for each index. Difference maps
    use a symmetric range around zero. SCL is rendered categorically and is
    compared with a changed/unchanged map instead of numeric subtraction.
    Optional true-color previews show the original selected Sentinel-2
    package TIFFs, and an interpreted-change card summarizes likely
    persistence-monitoring transitions.
    """
    try:
        import base64
        import html
        from io import BytesIO

        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from IPython.display import HTML, display
        from rasterio.enums import Resampling
    except ImportError as exc:
        raise RuntimeError(
            "Comparison previews require matplotlib and IPython in the "
            "active notebook kernel."
        ) from exc

    first_path = Path(comparison_result["first_indices_tif"])
    second_path = Path(comparison_result["second_indices_tif"])
    change_path = Path(comparison_result["change_tif"])

    first_date = str(comparison_result["first_date"])
    second_date = str(comparison_result["second_date"])
    statistics = {
        row["index"]: row
        for row in comparison_result.get("index_statistics", [])
    }

    plot_columns = max(1, int(columns))
    preview_limit = max(64, int(max_preview_size))
    lower_percentile, upper_percentile = [
        float(value)
        for value in percentile_range
    ]

    cards: list[str] = []

    with (
        rasterio.open(first_path) as first_src,
        rasterio.open(second_path) as second_src,
        rasterio.open(change_path) as change_src,
    ):
        if not (
            first_src.count
            == second_src.count
            == change_src.count
        ):
            raise ValueError(
                "The comparison index TIFFs do not have matching band counts."
            )

        scale = min(
            1.0,
            preview_limit
            / max(first_src.width, first_src.height),
        )
        preview_width = max(
            1,
            int(round(first_src.width * scale)),
        )
        preview_height = max(
            1,
            int(round(first_src.height * scale)),
        )

        for band_id in range(1, first_src.count + 1):
            index_name = (
                first_src.descriptions[band_id - 1]
                or f"Index {band_id}"
            )

            first_preview = first_src.read(
                band_id,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.bilinear,
            )
            second_preview = second_src.read(
                band_id,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.bilinear,
            )
            change_preview = change_src.read(
                band_id,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.bilinear,
            )

            first_values = np.asarray(
                first_preview.filled(np.nan),
                dtype=np.float32,
            )
            second_values = np.asarray(
                second_preview.filled(np.nan),
                dtype=np.float32,
            )
            change_values = np.asarray(
                change_preview.filled(np.nan),
                dtype=np.float32,
            )

            combined_values = np.concatenate(
                [
                    first_values[np.isfinite(first_values)],
                    second_values[np.isfinite(second_values)],
                ]
            )

            if combined_values.size:
                value_min, value_max = np.percentile(
                    combined_values,
                    [lower_percentile, upper_percentile],
                )
                if np.isclose(value_min, value_max):
                    padding = max(
                        abs(float(value_min)) * 0.01,
                        1e-6,
                    )
                    value_min -= padding
                    value_max += padding
            else:
                value_min, value_max = 0.0, 1.0

            finite_change = change_values[
                np.isfinite(change_values)
            ]
            if finite_change.size:
                difference_limit = float(
                    np.percentile(
                        np.abs(finite_change),
                        upper_percentile,
                    )
                )
                difference_limit = max(
                    difference_limit,
                    1e-6,
                )
            else:
                difference_limit = 1.0

            index_cmap = SENTINEL2_INDEX_PREVIEW_COLORMAPS.get(
                index_name,
                "viridis",
            )

            figure, axes = plt.subplots(
                1,
                3,
                figsize=(12.0, 4.0),
            )
            figure.suptitle(
                f"{band_id}. {index_name}",
                fontsize=13,
            )

            images = [
                axes[0].imshow(
                    np.ma.masked_invalid(first_values),
                    vmin=float(value_min),
                    vmax=float(value_max),
                    cmap=index_cmap,
                ),
                axes[1].imshow(
                    np.ma.masked_invalid(second_values),
                    vmin=float(value_min),
                    vmax=float(value_max),
                    cmap=index_cmap,
                ),
                axes[2].imshow(
                    np.ma.masked_invalid(change_values),
                    vmin=-difference_limit,
                    vmax=difference_limit,
                    cmap="RdBu_r",
                ),
            ]

            axes[0].set_title(first_date)
            axes[1].set_title(second_date)
            axes[2].set_title(
                f"Change: {second_date} - {first_date}"
            )

            for axis in axes:
                axis.set_axis_off()

            figure.colorbar(
                images[0],
                ax=axes[:2],
                fraction=0.025,
                pad=0.02,
            )
            figure.colorbar(
                images[2],
                ax=axes[2],
                fraction=0.046,
                pad=0.04,
            )
            figure.tight_layout(rect=(0, 0, 1, 0.94))

            buffer = BytesIO()
            figure.savefig(
                buffer,
                format="png",
                dpi=110,
                bbox_inches="tight",
            )
            plt.close(figure)

            image_data = base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")

            row = statistics.get(index_name, {})
            mean_change = row.get("mean_change")
            persistent_percent = row.get("persistent_percent")

            cards.append(
                "<div style='border:1px solid; padding:10px; "
                "border-radius:6px; min-width:0;'>"
                f"<img src='data:image/png;base64,{image_data}' "
                f"alt='{html.escape(index_name)} comparison' "
                "style='width:100%; height:auto; display:block;'>"
                f"<div><strong>{html.escape(index_name)}</strong></div>"
                f"<div><strong>Mean change:</strong> "
                f"{html.escape(str(mean_change))}</div>"
                f"<div><strong>Persistent pixels:</strong> "
                f"{html.escape(str(persistent_percent))}%</div>"
                "<div><strong>Change direction:</strong> "
                f"{html.escape(second_date)} minus "
                f"{html.escape(first_date)}</div>"
                "</div>"
            )

    first_scl_path = comparison_result.get("first_scl_tif")
    second_scl_path = comparison_result.get("second_scl_tif")
    scl_changed_path = comparison_result.get("scl_changed_tif")

    if first_scl_path and second_scl_path and scl_changed_path:
        with (
            rasterio.open(first_scl_path) as first_scl_src,
            rasterio.open(second_scl_path) as second_scl_src,
            rasterio.open(scl_changed_path) as changed_src,
        ):
            scale = min(
                1.0,
                preview_limit
                / max(first_scl_src.width, first_scl_src.height),
            )
            preview_width = max(
                1,
                int(round(first_scl_src.width * scale)),
            )
            preview_height = max(
                1,
                int(round(first_scl_src.height * scale)),
            )

            first_scl = first_scl_src.read(
                1,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.nearest,
            )
            second_scl = second_scl_src.read(
                1,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.nearest,
            )
            changed = changed_src.read(
                1,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.nearest,
            )

            colors = [
                SENTINEL2_SCL_CLASSES[class_id]["color"]
                for class_id in range(12)
            ]
            scl_cmap = ListedColormap(colors)
            scl_norm = BoundaryNorm(
                np.arange(-0.5, 12.5, 1.0),
                scl_cmap.N,
            )
            changed_cmap = ListedColormap(
                ["#d9d9d9", "#e31a1c"]
            )
            changed_norm = BoundaryNorm(
                [-0.5, 0.5, 1.5],
                changed_cmap.N,
            )

            figure, axes = plt.subplots(
                1,
                3,
                figsize=(12.0, 4.0),
            )
            figure.suptitle(
                "SCL categorical comparison",
                fontsize=13,
            )

            first_image = axes[0].imshow(
                first_scl,
                cmap=scl_cmap,
                norm=scl_norm,
                interpolation="nearest",
            )
            axes[1].imshow(
                second_scl,
                cmap=scl_cmap,
                norm=scl_norm,
                interpolation="nearest",
            )
            changed_image = axes[2].imshow(
                changed,
                cmap=changed_cmap,
                norm=changed_norm,
                interpolation="nearest",
            )

            axes[0].set_title(first_date)
            axes[1].set_title(second_date)
            axes[2].set_title("Changed / unchanged")

            for axis in axes:
                axis.set_axis_off()

            colorbar = figure.colorbar(
                first_image,
                ax=axes[:2],
                ticks=list(range(12)),
                fraction=0.025,
                pad=0.02,
            )
            colorbar.ax.set_yticklabels(
                [
                    f"{class_id} "
                    f"{SENTINEL2_SCL_CLASSES[class_id]['name']}"
                    for class_id in range(12)
                ]
            )
            colorbar.ax.tick_params(labelsize=6)
            changed_colorbar = figure.colorbar(
                changed_image,
                ax=axes[2],
                ticks=[0, 1],
                fraction=0.046,
                pad=0.04,
            )
            changed_colorbar.ax.set_yticklabels(
                ["Unchanged", "Changed"]
            )
            figure.tight_layout(rect=(0, 0, 1, 0.94))

            buffer = BytesIO()
            figure.savefig(
                buffer,
                format="png",
                dpi=110,
                bbox_inches="tight",
            )
            plt.close(figure)

            image_data = base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")

            transition_rows = comparison_result.get(
                "scl_transitions",
                [],
            )
            top_transitions = transition_rows[:12]
            scl_legend_html = (
                "<div style='margin-top:8px;'><strong>SCL classes</strong><br>"
                + "<br>".join(
                    (
                        f"<span style='display:inline-block; width:11px; "
                        f"height:11px; background:"
                        f"{SENTINEL2_SCL_CLASSES[class_id]['color']}; "
                        "border:1px solid #777; margin-right:5px;'></span>"
                        f"{class_id}: "
                        f"{html.escape(SENTINEL2_SCL_CLASSES[class_id]['name'])}"
                    )
                    for class_id in range(12)
                )
                + "</div>"
            )

            transitions_html = "<br>".join(
                (
                    f"{html.escape(str(row['from_class']))} → "
                    f"{html.escape(str(row['to_class']))}: "
                    f"{float(row['percent']):.2f}%"
                )
                for row in top_transitions
            ) or "No valid SCL transitions"

            cards.append(
                "<div style='border:1px solid; padding:10px; "
                "border-radius:6px; min-width:0;'>"
                f"<img src='data:image/png;base64,{image_data}' "
                "alt='SCL comparison' "
                "style='width:100%; height:auto; display:block;'>"
                "<div><strong>SCL comparison</strong></div>"
                "<div>SCL is categorical; values are not subtracted.</div>"
                f"{scl_legend_html}"
                "<details style='margin-top:6px;'>"
                "<summary><strong>Most common transitions</strong></summary>"
                f"<div style='margin-top:5px;'>{transitions_html}</div>"
                "</details>"
                "</div>"
            )


    if show_rgb_preview:
        first_source_tifs = [
            Path(path)
            for path in comparison_result.get("first_source_tifs", [])
        ]
        second_source_tifs = [
            Path(path)
            for path in comparison_result.get("second_source_tifs", [])
        ]

        if first_source_tifs and second_source_tifs:
            try:
                first_rgb_raw = _mosaic_sentinel2_rgb_preview(
                    first_source_tifs,
                    grid=comparison_result["grid"],
                    max_preview_size=preview_limit,
                )
                second_rgb_raw = _mosaic_sentinel2_rgb_preview(
                    second_source_tifs,
                    grid=comparison_result["grid"],
                    max_preview_size=preview_limit,
                )
                first_rgb, second_rgb = _stretch_sentinel2_rgb_pair(
                    first_rgb_raw,
                    second_rgb_raw,
                )

                figure, axes = plt.subplots(
                    1,
                    2,
                    figsize=(10.5, 4.8),
                )
                figure.suptitle(
                    "Original Sentinel-2 true-color comparison (B04/B03/B02)",
                    fontsize=13,
                )
                axes[0].imshow(first_rgb)
                axes[1].imshow(second_rgb)
                axes[0].set_title(f"Sentinel-2 - {first_date}")
                axes[1].set_title(f"Sentinel-2 - {second_date}")
                for axis in axes:
                    axis.set_axis_off()
                figure.tight_layout(rect=(0, 0, 1, 0.94))

                buffer = BytesIO()
                figure.savefig(
                    buffer,
                    format="png",
                    dpi=110,
                    bbox_inches="tight",
                )
                plt.close(figure)
                image_data = base64.b64encode(
                    buffer.getvalue()
                ).decode("ascii")

                first_names = "<br>".join(
                    html.escape(path.name)
                    for path in first_source_tifs
                )
                second_names = "<br>".join(
                    html.escape(path.name)
                    for path in second_source_tifs
                )
                first_paths = "<br>".join(
                    f"<code>{html.escape(str(path))}</code>"
                    for path in first_source_tifs
                )
                second_paths = "<br>".join(
                    f"<code>{html.escape(str(path))}</code>"
                    for path in second_source_tifs
                )

                cards.append(
                    "<div style='border:1px solid; padding:10px; "
                    "border-radius:6px; min-width:0;'>"
                    f"<img src='data:image/png;base64,{image_data}' "
                    "alt='Original Sentinel-2 comparison' "
                    "style='width:100%; height:auto; display:block;'>"
                    "<div><strong>Original selected Sentinel-2 imagery</strong></div>"
                    "<div style='display:grid; grid-template-columns:1fr 1fr; "
                    "gap:12px; margin-top:6px;'>"
                    f"<div><strong>Sentinel-2 - {html.escape(first_date)}</strong><br>"
                    f"{first_names}</div>"
                    f"<div><strong>Sentinel-2 - {html.escape(second_date)}</strong><br>"
                    f"{second_names}</div>"
                    "</div>"
                    "<details style='margin-top:7px;'>"
                    "<summary><strong>Exact selected TIFF paths</strong></summary>"
                    "<div style='display:grid; grid-template-columns:1fr 1fr; "
                    "gap:12px; margin-top:6px;'>"
                    f"<div>{first_paths}</div><div>{second_paths}</div>"
                    "</div></details>"
                    "<div style='margin-top:6px;'>Both dates use one shared "
                    "display stretch so visible brightness/color differences "
                    "can be compared directly.</div>"
                    "</div>"
                )
            except Exception as exc:
                print(f"RGB comparison preview skipped: {exc}")

    interpreted_path = comparison_result.get("interpreted_change_tif")
    interpreted_rows = comparison_result.get(
        "interpreted_changes",
        [],
    )

    if (
        show_interpreted_changes
        and interpreted_path
        and Path(interpreted_path).is_file()
    ):
        with rasterio.open(interpreted_path) as interpreted_src:
            scale = min(
                1.0,
                preview_limit
                / max(interpreted_src.width, interpreted_src.height),
            )
            preview_width = max(
                1,
                int(round(interpreted_src.width * scale)),
            )
            preview_height = max(
                1,
                int(round(interpreted_src.height * scale)),
            )
            interpreted_preview = interpreted_src.read(
                1,
                out_shape=(preview_height, preview_width),
                masked=True,
                resampling=Resampling.nearest,
            )

        interpreted_colors = [
            SENTINEL2_INTERPRETED_CHANGE_CLASSES[class_id]["color"]
            for class_id in range(9)
        ]
        interpreted_cmap = ListedColormap(interpreted_colors)
        interpreted_norm = BoundaryNorm(
            np.arange(-0.5, 9.5, 1.0),
            interpreted_cmap.N,
        )

        figure, axis = plt.subplots(
            1,
            1,
            figsize=(8.8, 5.2),
        )
        image = axis.imshow(
            interpreted_preview,
            cmap=interpreted_cmap,
            norm=interpreted_norm,
            interpolation="nearest",
        )
        axis.set_title(
            f"Interpreted change signals: {first_date} to {second_date}"
        )
        axis.set_axis_off()
        colorbar = figure.colorbar(
            image,
            ax=axis,
            ticks=list(range(9)),
            fraction=0.035,
            pad=0.025,
        )
        colorbar.ax.set_yticklabels(
            [
                SENTINEL2_INTERPRETED_CHANGE_CLASSES[class_id]["name"]
                for class_id in range(9)
            ]
        )
        colorbar.ax.tick_params(labelsize=7)
        figure.tight_layout()

        buffer = BytesIO()
        figure.savefig(
            buffer,
            format="png",
            dpi=110,
            bbox_inches="tight",
        )
        plt.close(figure)
        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

        highlighted_rows = [
            row
            for row in interpreted_rows
            if int(row.get("class_id", 0)) != 0
            and int(row.get("pixels", 0)) > 0
        ]
        summary_rows = "".join(
            (
                "<tr>"
                f"<td>{html.escape(str(row['change']))}</td>"
                f"<td style='text-align:right;'>{int(row['pixels']):,}</td>"
                f"<td style='text-align:right;'>"
                f"{float(row['percent_of_valid']):.2f}%</td>"
                f"<td style='text-align:right;'>"
                + (
                    f"{float(row['area_km2']):.4f}"
                    if row.get("area_km2") is not None
                    else "-"
                )
                + "</td></tr>"
            )
            for row in highlighted_rows
        ) or "<tr><td colspan='4'>No highlighted changes found.</td></tr>"

        cards.append(
            "<div style='border:1px solid; padding:10px; "
            "border-radius:6px; min-width:0;'>"
            f"<img src='data:image/png;base64,{image_data}' "
            "alt='Interpreted change map' "
            "style='width:100%; height:auto; display:block;'>"
            "<div><strong>What changed?</strong></div>"
            "<table style='width:100%; border-collapse:collapse; margin-top:6px;'>"
            "<thead><tr><th style='text-align:left;'>Interpretation</th>"
            "<th>Pixels</th><th>% valid</th><th>Area km²</th></tr></thead>"
            f"<tbody>{summary_rows}</tbody></table>"
            "<div style='margin-top:8px;'><strong>Important:</strong> "
            "‘Possible built-up / road development’ is an inference from "
            "vegetation → not vegetated together with NDVI decline and "
            "NDBI/BSI increase. SCL itself does not distinguish buildings, "
            "roads, and bare soil, so this signal requires visual or model-based "
            "verification.</div>"
            "</div>"
        )

    grid_html = (
        "<div style='max-width:100%; overflow-x:auto;'>"
        "<div style='font-size:1.2em; font-weight:600; margin:8px 0;'>"
        f"Sentinel-2 persistence comparison: "
        f"{html.escape(first_date)} → {html.escape(second_date)}"
        "</div>"
        "<div style='margin-bottom:10px;'>"
        "All outputs use one exact CRS, affine transform, pixel size, "
        "width, and height. Continuous indices use bilinear alignment; "
        "SCL uses nearest-neighbour alignment."
        "</div>"
        f"<div style='display:grid; grid-template-columns:repeat({plot_columns}, "
        "minmax(420px, 1fr)); gap:14px; align-items:start;'>"
        + "".join(cards)
        + "</div></div>"
    )

    display(HTML(grid_html))


def compare_sentinel2_dates(
    root_dir: str | Path = "output/downloads",
    *,
    first_date: DateValue,
    second_date: DateValue,
    first_tifs: Sequence[str | Path] | None = None,
    second_tifs: Sequence[str | Path] | None = None,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    output_dir: str | Path | None = None,
    reference: str = "first",
    target_resolution: float | Sequence[float] | None = None,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
    use_scl_mask: bool = True,
    invalid_scl_classes: Sequence[int] = (0, 1, 3, 8, 9, 10, 11),
    change_thresholds: dict[str, float] | None = None,
    show_preview: bool = True,
    show_rgb_preview: bool = True,
    show_interpreted_changes: bool = True,
    interpret_changes: bool = True,
    interpretation_thresholds: dict[str, float] | None = None,
    preview_columns: int = 1,
    preview_max_size: int = 700,
    keep_intermediate: bool = False,
    max_pixels: int = 40_000_000,
) -> dict[str, object]:
    """
    Compare two Sentinel-2 acquisitions and export final derived products as PNG.

    Float32 GeoTIFFs may be created only inside ``_intermediate`` to perform
    numerical mosaicking/reprojection. With the default ``keep_intermediate=False``
    they are deleted before this function returns. Final user-facing index and
    comparison products are PNG + JSON/CSV only.
    """
    import shutil

    normalized_first_date = _normalize_date(first_date)
    normalized_second_date = _normalize_date(second_date)
    if normalized_first_date == normalized_second_date:
        raise ValueError("first_date and second_date must be different.")

    requested_indices = _normalize_sentinel2_indices(indices)
    explicit_first = _normalize_stack_paths(first_tifs)
    explicit_second = _normalize_stack_paths(second_tifs)
    first_stacks = explicit_first if explicit_first is not None else find_sentinel2_stacks(
        root_dir, date_hint=normalized_first_date, indices=requested_indices, require_scl=False
    )
    second_stacks = explicit_second if explicit_second is not None else find_sentinel2_stacks(
        root_dir, date_hint=normalized_second_date, indices=requested_indices, require_scl=False
    )

    comparison_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else _resolve_indices_root(root_dir) / "sentinel-2" / "comparisons" / f"{normalized_first_date}_to_{normalized_second_date}"
    )
    comparison_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir = comparison_dir / "_intermediate"

    first_index_tiffs = _create_index_tiffs_for_stacks(
        first_stacks, date_value=normalized_first_date, indices=requested_indices,
        output_dir=intermediate_dir / normalized_first_date,
        reflectance_scale=reflectance_scale, nodata=nodata,
    )
    second_index_tiffs = _create_index_tiffs_for_stacks(
        second_stacks, date_value=normalized_second_date, indices=requested_indices,
        output_dir=intermediate_dir / normalized_second_date,
        reflectance_scale=reflectance_scale, nodata=nodata,
    )

    grid = _build_sentinel2_comparison_grid(
        first_stacks, second_stacks, reference=reference,
        target_resolution=target_resolution, max_pixels=max_pixels,
    )
    first_indices = _mosaic_continuous_tiffs(first_index_tiffs, indices=requested_indices, grid=grid, nodata=nodata)
    second_indices = _mosaic_continuous_tiffs(second_index_tiffs, indices=requested_indices, grid=grid, nodata=nodata)

    scl_nodata = 255
    first_scl = _mosaic_scl_stacks(first_stacks, grid=grid, scl_nodata=scl_nodata)
    second_scl = _mosaic_scl_stacks(second_stacks, grid=grid, scl_nodata=scl_nodata)

    thresholds = dict(DEFAULT_SENTINEL2_CHANGE_THRESHOLDS)
    if change_thresholds:
        for name, value in change_thresholds.items():
            canonical = "CIrededge" if str(name).lower() == "cirededge" else str(name).upper()
            if canonical not in INDEX_METADATA:
                raise ValueError(f"Unsupported change threshold index: {name}")
            thresholds[canonical] = float(value)

    invalid_classes = {int(value) for value in invalid_scl_classes}
    quality_mask = np.ones((int(grid["height"]), int(grid["width"])), dtype=bool)
    scl_mask_applied = False
    if use_scl_mask:
        if first_scl is not None and second_scl is not None:
            quality_mask = (
                (first_scl != scl_nodata)
                & (second_scl != scl_nodata)
                & ~np.isin(first_scl, list(invalid_classes))
                & ~np.isin(second_scl, list(invalid_classes))
            )
            scl_mask_applied = True
        else:
            print("Warning: SCL masking requested but unavailable for both dates.")

    changes = np.full_like(first_indices, nodata, dtype=np.float32)
    all_valid_mask = quality_mask.copy()
    statistics: list[dict[str, object]] = []
    pixel_area_m2 = _comparison_pixel_area_m2(grid)

    for pos, index_name in enumerate(requested_indices):
        first_values = first_indices[pos]
        second_values = second_indices[pos]
        valid = (
            quality_mask
            & np.isfinite(first_values)
            & np.isfinite(second_values)
            & ~np.isclose(first_values, nodata)
            & ~np.isclose(second_values, nodata)
        )
        all_valid_mask &= valid
        changes[pos, valid] = second_values[valid] - first_values[valid]
        statistics.append(_calculate_index_change_statistics(
            first_values, second_values, changes[pos],
            index_name=index_name, nodata=nodata,
            threshold=thresholds.get(index_name, 0.05), pixel_area_m2=pixel_area_m2,
        ))

    first_dir = comparison_dir / normalized_first_date
    second_dir = comparison_dir / normalized_second_date
    changes_dir = comparison_dir / "changes"
    panels_dir = comparison_dir / "comparison_panels"
    first_pngs: dict[str, str] = {}
    second_pngs: dict[str, str] = {}
    change_pngs: dict[str, str] = {}
    panel_pngs: dict[str, str] = {}
    png_display: dict[str, dict[str, float]] = {}

    for pos, index_name in enumerate(requested_indices):
        first_values = first_indices[pos]
        second_values = second_indices[pos]
        valid_pair = np.concatenate([
            first_values[np.isfinite(first_values) & ~np.isclose(first_values, nodata)],
            second_values[np.isfinite(second_values) & ~np.isclose(second_values, nodata)],
        ])
        if valid_pair.size:
            shared_min, shared_max = np.percentile(valid_pair, [2.0, 98.0])
            if np.isclose(shared_min, shared_max):
                shared_max = float(shared_min) + 1e-6
        else:
            shared_min, shared_max = 0.0, 1.0

        change_values = changes[pos]
        valid_change = change_values[np.isfinite(change_values) & ~np.isclose(change_values, nodata)]
        change_limit = float(np.percentile(np.abs(valid_change), 98.0)) if valid_change.size else 1.0
        change_limit = max(change_limit, 1e-6)
        cmap = SENTINEL2_INDEX_PREVIEW_COLORMAPS.get(index_name, "viridis")

        first_path = first_dir / f"{index_name}.png"
        second_path = second_dir / f"{index_name}.png"
        change_path = changes_dir / f"{index_name}_CHANGE.png"
        panel_path = panels_dir / f"{index_name}_comparison.png"
        _write_float_png(first_path, first_values, nodata=nodata, cmap=cmap, vmin=float(shared_min), vmax=float(shared_max))
        _write_float_png(second_path, second_values, nodata=nodata, cmap=cmap, vmin=float(shared_min), vmax=float(shared_max))
        _write_float_png(change_path, change_values, nodata=nodata, cmap="RdBu_r", vmin=-change_limit, vmax=change_limit)
        _write_index_comparison_panel_png(
            panel_path, first_values, second_values, change_values,
            index_name=index_name, first_date=normalized_first_date,
            second_date=normalized_second_date, nodata=nodata,
        )
        first_pngs[index_name] = str(first_path)
        second_pngs[index_name] = str(second_path)
        change_pngs[index_name] = str(change_path)
        panel_pngs[index_name] = str(panel_path)
        png_display[index_name] = {
            "first_second_min": float(shared_min),
            "first_second_max": float(shared_max),
            "change_abs_limit": float(change_limit),
        }

    valid_mask_path = _write_binary_png(comparison_dir / "valid_comparison_mask.png", all_valid_mask.astype(np.uint8))

    first_scl_path: Path | None = None
    second_scl_path: Path | None = None
    scl_changed_path: Path | None = None
    scl_transitions: list[dict[str, object]] = []
    if first_scl is not None and second_scl is not None:
        first_scl_path = _write_scl_png(comparison_dir / f"SCL_{normalized_first_date}.png", first_scl, nodata=scl_nodata)
        second_scl_path = _write_scl_png(comparison_dir / f"SCL_{normalized_second_date}.png", second_scl, nodata=scl_nodata)
        scl_valid = (first_scl != scl_nodata) & (second_scl != scl_nodata)
        scl_changed = np.full(first_scl.shape, scl_nodata, dtype=np.uint8)
        scl_changed[scl_valid] = (first_scl[scl_valid] != second_scl[scl_valid]).astype(np.uint8)
        scl_changed_path = _write_binary_png(comparison_dir / "SCL_changed.png", scl_changed, true_value=1)
        scl_transitions = _calculate_scl_transitions(first_scl, second_scl, scl_nodata=scl_nodata, pixel_area_m2=pixel_area_m2)

    interpretation_values = dict(DEFAULT_SENTINEL2_INTERPRETATION_THRESHOLDS)
    if interpretation_thresholds:
        for key, value in interpretation_thresholds.items():
            normalized_key = str(key).strip().lower()
            if normalized_key not in interpretation_values:
                raise ValueError("Unsupported interpretation threshold: " + str(key))
            interpretation_values[normalized_key] = float(value)

    interpreted_change_path: Path | None = None
    interpreted_changes: list[dict[str, object]] = []
    if interpret_changes and first_scl is not None and second_scl is not None:
        interpreted_change_map, interpreted_changes = _interpret_sentinel2_changes(
            first_scl, second_scl, changes,
            indices=requested_indices, base_valid_mask=all_valid_mask,
            invalid_scl_classes=invalid_classes, nodata=nodata,
            scl_nodata=scl_nodata, pixel_area_m2=pixel_area_m2,
            ndvi_loss_threshold=interpretation_values["ndvi_loss"],
            built_up_gain_threshold=interpretation_values["built_up_gain"],
        )
        interpreted_change_path = _write_interpreted_change_png(
            comparison_dir / "interpreted_change_map.png", interpreted_change_map, nodata=255
        )

    rgb_comparison_path: Path | None = None
    if show_rgb_preview:
        try:
            import matplotlib.pyplot as plt
            first_rgb_raw = _mosaic_sentinel2_rgb_preview(first_stacks, grid=grid, max_preview_size=preview_max_size)
            second_rgb_raw = _mosaic_sentinel2_rgb_preview(second_stacks, grid=grid, max_preview_size=preview_max_size)
            first_rgb, second_rgb = _stretch_sentinel2_rgb_pair(first_rgb_raw, second_rgb_raw)
            rgb_comparison_path = comparison_dir / "RGB_comparison.png"
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
            axes[0].imshow(first_rgb)
            axes[1].imshow(second_rgb)
            axes[0].set_title(normalized_first_date)
            axes[1].set_title(normalized_second_date)
            for axis in axes:
                axis.set_axis_off()
            fig.tight_layout()
            fig.savefig(rgb_comparison_path, dpi=120, bbox_inches="tight")
            plt.close(fig)
        except Exception as exc:
            print(f"RGB comparison PNG skipped: {exc}")

    stats_csv_path = _write_dict_rows_csv(comparison_dir / "index_change_statistics.csv", statistics)
    transitions_csv_path = _write_dict_rows_csv(comparison_dir / "scl_transition_matrix.csv", scl_transitions)
    interpreted_csv_path = _write_dict_rows_csv(comparison_dir / "interpreted_change_summary.csv", interpreted_changes)

    metadata_path = comparison_dir / "comparison_metadata.json"
    metadata = {
        "first_date": normalized_first_date,
        "second_date": normalized_second_date,
        "comparison_direction": f"{normalized_second_date} - {normalized_first_date}",
        "first_source_tifs": [str(path) for path in first_stacks],
        "second_source_tifs": [str(path) for path in second_stacks],
        "indices": requested_indices,
        "output_format": "PNG",
        "png_note": "Final derived index/comparison outputs are PNG visualizations; exact float index values are not encoded in PNG.",
        "grid": {
            "crs": str(grid["crs"]),
            "transform": [float(value) for value in grid["transform"]],
            "width": int(grid["width"]),
            "height": int(grid["height"]),
            "bounds": [float(value) for value in grid["bounds"]],
            "resolution": [float(value) for value in grid["resolution"]],
            "pixel_count": int(grid["pixel_count"]),
        },
        "scl_mask": {
            "requested": bool(use_scl_mask),
            "applied": bool(scl_mask_applied),
            "invalid_classes": sorted(invalid_classes),
        },
        "outputs": {
            "first_index_pngs": first_pngs,
            "second_index_pngs": second_pngs,
            "change_pngs": change_pngs,
            "comparison_panel_pngs": panel_pngs,
            "valid_comparison_mask_png": str(valid_mask_path),
            "first_scl_png": str(first_scl_path) if first_scl_path else None,
            "second_scl_png": str(second_scl_path) if second_scl_path else None,
            "scl_changed_png": str(scl_changed_path) if scl_changed_path else None,
            "interpreted_change_png": str(interpreted_change_path) if interpreted_change_path else None,
            "rgb_comparison_png": str(rgb_comparison_path) if rgb_comparison_path else None,
            "index_statistics_csv": str(stats_csv_path),
            "scl_transitions_csv": str(transitions_csv_path),
            "interpreted_change_summary_csv": str(interpreted_csv_path),
        },
        "png_display_ranges": png_display,
        "index_statistics": statistics,
        "scl_transitions": scl_transitions,
        "interpreted_changes": interpreted_changes,
        "interpretation_thresholds": interpretation_values,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    result: dict[str, object] = {
        "first_date": normalized_first_date,
        "second_date": normalized_second_date,
        "first_source_tifs": first_stacks,
        "second_source_tifs": second_stacks,
        "comparison_dir": comparison_dir,
        "first_index_pngs": first_pngs,
        "second_index_pngs": second_pngs,
        "change_pngs": change_pngs,
        "comparison_panel_pngs": panel_pngs,
        "valid_comparison_mask_png": valid_mask_path,
        "first_scl_png": first_scl_path,
        "second_scl_png": second_scl_path,
        "scl_changed_png": scl_changed_path,
        "interpreted_change_png": interpreted_change_path,
        "rgb_comparison_png": rgb_comparison_path,
        "index_statistics_csv": stats_csv_path,
        "scl_transitions_csv": transitions_csv_path,
        "interpreted_change_summary_csv": interpreted_csv_path,
        "metadata_json": metadata_path,
        "index_statistics": statistics,
        "scl_transitions": scl_transitions,
        "interpreted_changes": interpreted_changes,
        "interpretation_thresholds": interpretation_values,
        "grid": grid,
        "scl_mask_applied": scl_mask_applied,
        # Old TIFF result keys are intentionally empty in PNG-only mode.
        "first_indices_tif": None,
        "second_indices_tif": None,
        "change_tif": None,
        "first_scl_tif": None,
        "second_scl_tif": None,
        "scl_changed_tif": None,
        "interpreted_change_tif": None,
    }

    if not keep_intermediate:
        shutil.rmtree(intermediate_dir, ignore_errors=True)

    print("\nSentinel-2 persistence comparison created")
    print("-----------------------------------------")
    print(f"First date:       {normalized_first_date}")
    print(f"Second date:      {normalized_second_date}")
    print(f"Exact grid:       {grid['width']} x {grid['height']}, CRS {grid['crs']}, resolution {grid['resolution']}")
    print(f"SCL mask applied: {scl_mask_applied}")
    print(f"PNG output dir:   {comparison_dir}")

    if show_preview:
        preview_paths = [Path(value) for value in panel_pngs.values()]
        if show_rgb_preview and rgb_comparison_path is not None:
            preview_paths.append(rgb_comparison_path)
        if show_interpreted_changes and interpreted_change_path is not None:
            preview_paths.append(interpreted_change_path)
        _display_png_gallery(preview_paths, columns=preview_columns)

    return result

def _event_code_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    return token.upper()


def _event_aoi_token(value: str | None) -> str:
    token = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value or "AOI01").strip(),
    ).strip("_")
    return token.upper() or "AOI01"


def _event_sort_key(value: str) -> tuple[int, str]:
    token = _event_code_token(value)
    match = re.search(r"(\\d+)", token)
    return (int(match.group(1)) if match else 10**9, token)


def _aoi_sort_key(value: str) -> tuple[int, str]:
    token = _event_aoi_token(value)
    match = re.search(r"(\\d+)", token)
    return (int(match.group(1)) if match else 10**9, token)


def _iter_event_aoi_dirs(
    events_root: str | Path,
    *,
    event_codes: Sequence[str] | None = None,
    aoi_codes: Sequence[str] | None = None,
    max_events: int | None = None,
) -> list[tuple[str, str, Path]]:
    root = Path(events_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Events package directory not found: {root}")

    wanted_events = (
        {_event_code_token(value) for value in event_codes}
        if event_codes is not None
        else None
    )
    wanted_aois = (
        {_event_aoi_token(value) for value in aoi_codes}
        if aoi_codes is not None
        else None
    )

    event_dirs = sorted(
        [path for path in root.iterdir() if path.is_dir() and path.name.upper().startswith("EMSR")],
        key=lambda path: _event_sort_key(path.name),
    )

    if wanted_events is not None:
        event_dirs = [
            path for path in event_dirs
            if _event_code_token(path.name) in wanted_events
        ]

    if max_events is not None:
        limit = int(max_events)
        if limit < 1:
            raise ValueError("max_events must be at least 1 or None.")
        event_dirs = event_dirs[:limit]

    outputs: list[tuple[str, str, Path]] = []
    for event_dir in event_dirs:
        event_code = _event_code_token(event_dir.name)
        aoi_dirs = sorted(
            [
                path for path in event_dir.iterdir()
                if path.is_dir() and path.name.upper().startswith("AOI")
            ],
            key=lambda path: _aoi_sort_key(path.name),
        )

        # Compatibility with older single-AOI event outputs that placed date
        # directories directly below EMSRxxxx.
        if not aoi_dirs:
            aoi_dirs = [event_dir]

        for aoi_dir in aoi_dirs:
            aoi_code = (
                _event_aoi_token(aoi_dir.name)
                if aoi_dir != event_dir
                else "AOI01"
            )
            if wanted_aois is not None and aoi_code not in wanted_aois:
                continue
            outputs.append((event_code, aoi_code, aoi_dir))

    return outputs


def _event_date_dirs(aoi_dir: Path) -> list[Path]:
    output: list[Path] = []
    for path in aoi_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            date_type.fromisoformat(path.name)
        except ValueError:
            continue
        output.append(path)
    return sorted(output, key=lambda path: path.name)


def _event_stack_paths(aoi_dir: Path, date_value: DateValue) -> list[Path]:
    normalized_date = _normalize_date(date_value)
    date_dir = aoi_dir / normalized_date
    if not date_dir.is_dir():
        raise FileNotFoundError(
            f"Event date directory not found: {date_dir}"
        )

    candidates = sorted(
        {
            path.resolve()
            for path in date_dir.rglob("*.tif")
            if path.is_file()
            and "stack" in path.stem.lower()
            and "spectral_indices" not in path.stem.lower()
        },
        key=lambda path: str(path).lower(),
    )

    if not candidates:
        raise FileNotFoundError(
            f"No packaged Sentinel-2 stack TIFF was found under: {date_dir}"
        )

    combined = [path for path in candidates if "combined" in path.name.lower()]
    return combined or candidates


def list_event_sentinel2_dates(
    events_root: str | Path,
    *,
    event_code: str,
    aoi_code: str = "AOI01",
) -> list[str]:
    """List packaged Sentinel-2 acquisition dates for one EMSR/AOI."""
    matches = _iter_event_aoi_dirs(
        events_root,
        event_codes=[event_code],
        aoi_codes=[aoi_code],
    )
    if not matches:
        raise FileNotFoundError(
            f"Could not resolve {event_code}/{aoi_code} under {events_root}."
        )
    _, _, aoi_dir = matches[0]
    return [path.name for path in _event_date_dirs(aoi_dir)]


def create_event_sentinel2_indices(
    events_root: str | Path = "output/packages/events",
    *,
    indices_root: str | Path = "output/indexes",
    event_codes: Sequence[str] | None = None,
    aoi_codes: Sequence[str] | None = None,
    dates: Sequence[DateValue] | None = None,
    max_events: int | None = None,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
    overwrite: bool = False,
    show_preview: bool = False,
    show_scl_preview: bool = True,
    preview_columns: int = 4,
    preview_max_size: int = 800,
) -> dict[str, object]:
    """
    Generate PNG-only spectral-index products for downloaded EMSR events.

    Output layout:
        output/indexes/events/<EMSR>/<AOI>/<YYYY-MM-DD>/NDVI.png
        output/indexes/events/<EMSR>/<AOI>/<YYYY-MM-DD>/NBR.png
        ...
    """
    selected_dates = ({_normalize_date(value) for value in dates} if dates is not None else None)
    requested = _normalize_sentinel2_indices(indices)
    output_root = Path(indices_root).expanduser().resolve() / "events"
    records: list[dict[str, object]] = []

    event_aois = _iter_event_aoi_dirs(
        events_root, event_codes=event_codes, aoi_codes=aoi_codes, max_events=max_events,
    )
    for event_code, aoi_code, aoi_dir in event_aois:
        for date_dir in _event_date_dirs(aoi_dir):
            date_value = date_dir.name
            if selected_dates is not None and date_value not in selected_dates:
                continue

            stacks = _event_stack_paths(aoi_dir, date_value)
            for stack_index, stack_path in enumerate(stacks):
                prefix = f"{stack_index:02d}" if len(stacks) > 1 else ""
                date_output_dir = output_root / event_code / aoi_code / date_value
                safe_prefix = _sanitize_png_prefix(prefix)
                expected_pngs = [date_output_dir / f"{safe_prefix}{name}.png" for name in requested]
                metadata_json = date_output_dir / f"{safe_prefix}spectral_indices_metadata.json"

                if all(path.is_file() for path in expected_pngs) and metadata_json.is_file() and not overwrite:
                    print(f"Skip existing PNG indices: {event_code}/{aoi_code}/{date_value}")
                    records.append({
                        "status": "skipped_existing",
                        "event_code": event_code,
                        "aoi_code": aoi_code,
                        "date": date_value,
                        "source_tif": stack_path,
                        "output_dir": date_output_dir,
                        "output_pngs": {name: path for name, path in zip(requested, expected_pngs)},
                        "metadata_json": metadata_json,
                    })
                    continue

                result = calculate_sentinel2_indices(
                    stack_path,
                    indices=requested,
                    output_dir=date_output_dir,
                    filename_prefix=prefix,
                    reflectance_scale=reflectance_scale,
                    nodata=nodata,
                    show_preview=show_preview,
                    show_scl_preview=show_scl_preview,
                    preview_columns=preview_columns,
                    preview_max_size=preview_max_size,
                    export_png=True,
                    write_tiff=False,
                )
                records.append({
                    "status": "created",
                    "event_code": event_code,
                    "aoi_code": aoi_code,
                    "date": date_value,
                    **result,
                })

    created = sum(row["status"] == "created" for row in records)
    skipped = sum(row["status"] == "skipped_existing" for row in records)
    print("\nEvent spectral indices (PNG only)")
    print("---------------------------------")
    print(f"Output root: {output_root}")
    print(f"Created:     {created}")
    print(f"Existing:    {skipped}")
    return {
        "events_root": Path(events_root).expanduser().resolve(),
        "indices_root": output_root,
        "created": created,
        "skipped_existing": skipped,
        "records": records,
    }

def compare_event_sentinel2_dates(
    events_root: str | Path = "output/packages/events",
    *,
    event_code: str,
    aoi_code: str = "AOI01",
    first_date: DateValue,
    second_date: DateValue,
    indices_root: str | Path = "output/indexes",
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    reference: str = "first",
    target_resolution: float | Sequence[float] | None = None,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
    use_scl_mask: bool = True,
    invalid_scl_classes: Sequence[int] = (0, 1, 3, 8, 9, 10, 11),
    change_thresholds: dict[str, float] | None = None,
    show_preview: bool = True,
    show_rgb_preview: bool = True,
    show_interpreted_changes: bool = True,
    interpret_changes: bool = True,
    interpretation_thresholds: dict[str, float] | None = None,
    preview_columns: int = 1,
    preview_max_size: int = 700,
    keep_intermediate: bool = False,
    max_pixels: int = 40_000_000,
) -> dict[str, object]:
    """
    Compare two dates from one downloaded EMSR/AOI and write all comparison
    products under output/indexes/events/<EMSR>/<AOI>/comparisons/.
    """
    matches = _iter_event_aoi_dirs(
        events_root,
        event_codes=[event_code],
        aoi_codes=[aoi_code],
    )
    if not matches:
        raise FileNotFoundError(
            f"Could not resolve {event_code}/{aoi_code} under {events_root}."
        )

    normalized_event = _event_code_token(event_code)
    normalized_aoi = _event_aoi_token(aoi_code)
    _, _, aoi_dir = matches[0]
    first = _normalize_date(first_date)
    second = _normalize_date(second_date)

    first_tifs = _event_stack_paths(aoi_dir, first)
    second_tifs = _event_stack_paths(aoi_dir, second)
    comparison_dir = (
        Path(indices_root).expanduser().resolve()
        / "events"
        / normalized_event
        / normalized_aoi
        / "comparisons"
        / f"{first}_to_{second}"
    )

    result = compare_sentinel2_dates(
        root_dir="output/downloads",
        first_date=first,
        second_date=second,
        first_tifs=first_tifs,
        second_tifs=second_tifs,
        indices=indices,
        output_dir=comparison_dir,
        reference=reference,
        target_resolution=target_resolution,
        reflectance_scale=reflectance_scale,
        nodata=nodata,
        use_scl_mask=use_scl_mask,
        invalid_scl_classes=invalid_scl_classes,
        change_thresholds=change_thresholds,
        show_preview=show_preview,
        show_rgb_preview=show_rgb_preview,
        show_interpreted_changes=show_interpreted_changes,
        interpret_changes=interpret_changes,
        interpretation_thresholds=interpretation_thresholds,
        preview_columns=preview_columns,
        preview_max_size=preview_max_size,
        keep_intermediate=keep_intermediate,
        max_pixels=max_pixels,
    )
    result["event_code"] = normalized_event
    result["aoi_code"] = normalized_aoi
    result["event_indices_root"] = comparison_dir.parent.parent
    return result


def _target_grid_from_raster(path: str | Path) -> dict[str, Any]:
    """Read an exact target grid from a georeferenced raster."""
    raster_path = Path(path).expanduser().resolve()
    if not raster_path.is_file():
        raise FileNotFoundError(f"Reference raster not found: {raster_path}")

    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Reference raster has no CRS: {raster_path}")
        return normalize_target_grid(
            {
                "crs": src.crs,
                "transform": src.transform,
                "width": int(src.width),
                "height": int(src.height),
                "resolution_m": abs(float(src.transform.a)),
            }
        )


def _s1_item_geometry(item: dict[str, Any]):
    """Return one valid EPSG:4326 Shapely geometry for a Sentinel-1 item."""
    try:
        from shapely.geometry import box as shapely_box, shape as shapely_shape
    except ImportError as exc:
        raise RuntimeError(
            "Sentinel-1 spatial coverage selection requires shapely. "
            "Install it in the notebook kernel with `%pip install shapely pyproj`."
        ) from exc

    geometry = item.get("geometry")
    result = None
    if isinstance(geometry, dict):
        try:
            result = shapely_shape(geometry)
        except Exception:
            result = None

    if result is None or result.is_empty:
        raw_bbox = item.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            try:
                result = shapely_box(
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                result = None

    if result is None or result.is_empty:
        return None
    if not result.is_valid:
        try:
            result = result.buffer(0)
        except Exception:
            return None
    return result if not result.is_empty else None


def _s1_item_has_vv_vh(item: dict[str, Any]) -> bool:
    """Reject a candidate only when STAC explicitly says VV/VH are unavailable."""
    properties = item.get("properties", {}) or {}
    raw = (
        properties.get("sar:polarizations")
        or properties.get("s1:polarizations")
        or properties.get("polarizations")
    )
    if isinstance(raw, str):
        polarizations = {
            token.upper()
            for token in re.split(r"[\s,;/]+", raw)
            if token
        }
        return {"VV", "VH"}.issubset(polarizations)
    if isinstance(raw, (list, tuple, set)):
        polarizations = {str(token).upper() for token in raw}
        return {"VV", "VH"}.issubset(polarizations)

    # Some catalogue records omit the SAR polarization extension. Check
    # explicit asset keys next, then decode the standard product class token
    # (for example 1SDV = dual-pol VV/VH, 1SSV = single-pol VV).
    assets = item.get("assets", {}) or {}
    asset_polarizations = {
        str(name).upper()
        for name in assets
        if str(name).upper() in {"VV", "VH", "HH", "HV"}
    }
    if asset_polarizations:
        return {"VV", "VH"}.issubset(asset_polarizations)

    item_id = str(item.get("id") or "").upper()
    for token in item_id.split("_"):
        if re.fullmatch(r"\d[A-Z][SD][VH]", token):
            return token.endswith("DV")

    # Unknown metadata remains eligible; the S3 manifest and packager are the
    # final enforcement points and now produce detailed diagnostics.
    return True


def _s1_item_datetime(item: dict[str, Any]) -> str:
    properties = item.get("properties", {}) or {}
    for key in ("datetime", "start_datetime", "end_datetime"):
        value = properties.get(key)
        if value:
            return str(value)
    return ""


def _s1_pass_key(item: dict[str, Any]) -> tuple[str, str, str]:
    """Group adjacent GRD slices from one acquisition pass."""
    properties = item.get("properties", {}) or {}
    item_id = str(item.get("id") or "")
    parts = item_id.split("_")

    platform = str(
        properties.get("platform")
        or (parts[0] if parts else "UNKNOWN")
        or "UNKNOWN"
    ).upper()
    orbit_state = str(
        properties.get("sat:orbit_state")
        or properties.get("orbit_state")
        or "UNKNOWN"
    ).upper()

    orbit_token = None
    for key in (
        "sat:relative_orbit",
        "s1:relative_orbit",
        "relative_orbit",
        "relativeOrbitNumber",
        "sat:absolute_orbit",
        "absolute_orbit",
        "orbitNumber",
    ):
        value = properties.get(key)
        if value is not None and str(value).strip():
            orbit_token = str(value).strip()
            break

    # CDSE COG item IDs include absolute orbit at position 6. This fallback is
    # important when the STAC orbit extension is absent: adjacent slices from
    # the same pass share this value, while unrelated same-day passes do not.
    if orbit_token is None and len(parts) > 6 and parts[6].isdigit():
        orbit_token = parts[6]

    return platform, orbit_state, orbit_token or "UNKNOWN"


def _s1_target_polygon_from_grid(target_grid: dict[str, Any]):
    """Return the exact outer footprint of a raster target grid."""
    try:
        from shapely.geometry import Polygon
    except ImportError as exc:
        raise RuntimeError(
            "Sentinel-1 spatial coverage selection requires shapely."
        ) from exc

    grid = normalize_target_grid(target_grid)
    transform = grid["transform"]
    width = int(grid["width"])
    height = int(grid["height"])
    corners = [
        transform * (0, 0),
        transform * (width, 0),
        transform * (width, height),
        transform * (0, height),
    ]
    return Polygon(corners)


def _project_s1_geometry_to_target(geometry, target_crs):
    try:
        from pyproj import Transformer
        from shapely.ops import transform as shapely_transform
    except ImportError as exc:
        raise RuntimeError(
            "Sentinel-1 spatial coverage selection requires pyproj and shapely. "
            "Install them with `%pip install shapely pyproj`."
        ) from exc

    transformer = Transformer.from_crs(
        "EPSG:4326",
        target_crs,
        always_xy=True,
    )
    return shapely_transform(transformer.transform, geometry)


def _s1_aoi_polygon_in_target_crs(
    bbox: BBox,
    target_crs,
):
    """Project the requested EPSG:4326 AOI rectangle into the target CRS."""
    try:
        from shapely.geometry import box as shapely_box
    except ImportError as exc:
        raise RuntimeError(
            "Sentinel-1 spatial coverage selection requires shapely."
        ) from exc

    normalized_bbox = _normalize_bbox(bbox)
    return _project_s1_geometry_to_target(
        shapely_box(*normalized_bbox),
        target_crs,
    )


def _coverage_percent_for_s1_items(
    items: Sequence[dict[str, Any]],
    target_polygon,
    target_crs,
) -> float:
    """Return AOI/grid coverage of the union of the supplied S1 footprints."""
    try:
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError(
            "Sentinel-1 coverage selection requires shapely."
        ) from exc

    pieces = []
    for item in items:
        geometry = _s1_item_geometry(item)
        if geometry is None:
            continue
        projected = _project_s1_geometry_to_target(geometry, target_crs)
        intersection = projected.intersection(target_polygon)
        if not intersection.is_empty:
            pieces.append(intersection)

    if not pieces or target_polygon.area <= 0:
        return 0.0

    covered = unary_union(pieces).intersection(target_polygon)
    return max(
        0.0,
        min(
            100.0,
            100.0 * float(covered.area) / float(target_polygon.area),
        ),
    )


def _choose_minimal_s1_scene_set(
    items: Sequence[dict[str, Any]],
    *,
    target_polygon,
    target_crs,
    coverage_target: float,
    exact_combination_limit: int = 12,
) -> dict[str, Any]:
    """Choose the fewest same-pass GRD scenes needed to cover the grid."""
    candidates = [item for item in items if _s1_item_has_vv_vh(item)]
    candidates = [
        item
        for item in candidates
        if _coverage_percent_for_s1_items(
            [item], target_polygon, target_crs
        ) > 0.0
    ]
    if not candidates:
        return {
            "items": [],
            "coverage_percent": 0.0,
            "coverage_target_met": False,
            "selection_algorithm": "none",
            "combination_count_evaluated": 0,
        }

    candidates = sorted(
        candidates,
        key=lambda item: (
            _s1_item_datetime(item),
            str(item.get("id") or ""),
        ),
    )

    best_unmet_items: list[dict[str, Any]] = []
    best_unmet_coverage = 0.0
    evaluated = 0

    if len(candidates) <= int(exact_combination_limit):
        for subset_size in range(1, len(candidates) + 1):
            qualifying: list[tuple[float, list[dict[str, Any]]]] = []
            for subset in combinations(candidates, subset_size):
                evaluated += 1
                coverage = _coverage_percent_for_s1_items(
                    subset,
                    target_polygon,
                    target_crs,
                )
                if coverage > best_unmet_coverage:
                    best_unmet_items = list(subset)
                    best_unmet_coverage = coverage
                if coverage + 1e-9 >= coverage_target:
                    qualifying.append((coverage, list(subset)))

            if qualifying:
                qualifying.sort(
                    key=lambda row: (
                        -row[0],
                        tuple(
                            str(item.get("id") or "")
                            for item in row[1]
                        ),
                    )
                )
                coverage, selected = qualifying[0]
                return {
                    "items": selected,
                    "coverage_percent": coverage,
                    "coverage_target_met": True,
                    "selection_algorithm": "exact_minimum_set",
                    "combination_count_evaluated": evaluated,
                }
    else:
        remaining = list(candidates)
        selected: list[dict[str, Any]] = []
        current_coverage = 0.0
        while remaining:
            scored = []
            for item in remaining:
                evaluated += 1
                coverage = _coverage_percent_for_s1_items(
                    [*selected, item],
                    target_polygon,
                    target_crs,
                )
                scored.append(
                    (
                        coverage - current_coverage,
                        coverage,
                        str(item.get("id") or ""),
                        item,
                    )
                )
            scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
            gain, current_coverage, _, chosen = scored[0]
            if gain <= 1e-9:
                break
            selected.append(chosen)
            remaining.remove(chosen)
            if current_coverage + 1e-9 >= coverage_target:
                return {
                    "items": selected,
                    "coverage_percent": current_coverage,
                    "coverage_target_met": True,
                    "selection_algorithm": "greedy_large_candidate_fallback",
                    "combination_count_evaluated": evaluated,
                }
        best_unmet_items = selected
        best_unmet_coverage = current_coverage

    return {
        "items": best_unmet_items,
        "coverage_percent": best_unmet_coverage,
        "coverage_target_met": False,
        "selection_algorithm": (
            "exact_minimum_set"
            if len(candidates) <= int(exact_combination_limit)
            else "greedy_large_candidate_fallback"
        ),
        "combination_count_evaluated": evaluated,
    }


def _evaluate_s1_date_coverage(
    items: Sequence[dict[str, Any]],
    *,
    target_grid: dict[str, Any],
    coverage_target: float,
    bbox: BBox | None = None,
) -> dict[str, Any]:
    """Find the best internally consistent acquisition pass for one S1 date."""
    grid = normalize_target_grid(target_grid)
    target_crs = rasterio.crs.CRS.from_user_input(grid["crs"])
    target_polygon = (
        _s1_aoi_polygon_in_target_crs(bbox, target_crs)
        if bbox is not None
        else _s1_target_polygon_from_grid(grid)
    )

    pass_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in items:
        pass_groups.setdefault(_s1_pass_key(item), []).append(item)

    evaluations: list[dict[str, Any]] = []
    for pass_key, group in pass_groups.items():
        chosen = _choose_minimal_s1_scene_set(
            group,
            target_polygon=target_polygon,
            target_crs=target_crs,
            coverage_target=float(coverage_target),
        )
        evaluations.append(
            {
                "pass_key": pass_key,
                "items": chosen["items"],
                "coverage_percent": chosen["coverage_percent"],
                "coverage_target_met": chosen["coverage_target_met"],
                "candidate_scene_count": len(group),
                "selection_algorithm": chosen["selection_algorithm"],
                "combination_count_evaluated": chosen[
                    "combination_count_evaluated"
                ],
            }
        )

    if not evaluations:
        return {
            "items": [],
            "coverage_percent": 0.0,
            "coverage_target_met": False,
            "pass_key": None,
            "candidate_scene_count": 0,
            "selection_algorithm": "none",
            "combination_count_evaluated": 0,
        }

    # Do not mix ascending/descending or different orbit passes simply because
    # they share the same calendar date. A pass must cover the grid on its own.
    qualifying = [row for row in evaluations if row["coverage_target_met"]]
    pool = qualifying or evaluations
    pool.sort(
        key=lambda row: (
            len(row["items"]) if qualifying else 0,
            -float(row["coverage_percent"]),
            str(row["pass_key"]),
        )
    )
    return pool[0]


def select_sentinel1_items_for_date(
    bbox: BBox,
    date: DateValue,
    *,
    target_grid: dict[str, Any] | None = None,
    target_resolution_m: float = 10.0,
    coverage_target: float = 98.0,
    limit: int = 100,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Select the minimum same-pass Sentinel-1 GRD scene set for one exact date.

    No cloud logic is applied. Selection is based on real STAC footprint union
    against the exact output raster grid. Different acquisition passes are
    never combined to manufacture spatial coverage.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    target_pct = float(coverage_target)
    if not 0.0 < target_pct <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    if target_grid is None:
        grid = build_target_grid(
            normalized_bbox,
            resolution_m=float(target_resolution_m),
        )
    else:
        grid = normalize_target_grid(target_grid)

    items = search_stac_items(
        bbox=normalized_bbox,
        start_date=normalized_date,
        end_date=normalized_date,
        collections=["sentinel-1-grd"],
        limit=int(limit),
        verbose=verbose,
    )
    if not items:
        raise FileNotFoundError(
            f"No Sentinel-1 GRD items were found on {normalized_date} "
            f"for bbox {normalized_bbox}."
        )

    evaluated = _evaluate_s1_date_coverage(
        items,
        target_grid=grid,
        coverage_target=target_pct,
        bbox=normalized_bbox,
    )
    item_ids = [str(item.get("id") or "") for item in evaluated["items"]]
    pass_key = evaluated.get("pass_key")

    result = {
        "date": normalized_date,
        "coverage_target_percent": target_pct,
        "coverage_percent": float(evaluated["coverage_percent"]),
        "coverage_target_met": bool(evaluated["coverage_target_met"]),
        "selected_scene_count": len(item_ids),
        "selected_item_ids": item_ids,
        "candidate_scene_count": int(evaluated.get("candidate_scene_count", 0)),
        "selection_algorithm": evaluated.get("selection_algorithm"),
        "combination_count_evaluated": int(
            evaluated.get("combination_count_evaluated", 0)
        ),
        "pass": {
            "platform": pass_key[0] if pass_key else None,
            "orbit_state": pass_key[1] if pass_key else None,
            "orbit": pass_key[2] if pass_key else None,
        },
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "target_grid": grid,
    }

    if verbose:
        print(
            f"Sentinel-1 {normalized_date}: {result['coverage_percent']:.2f}% "
            f"coverage using {len(item_ids)} scene(s) | "
            f"pass={result['pass']['orbit_state']}/{result['pass']['orbit']}"
        )
        for item_id in item_ids:
            print(f"  - {item_id}")

    if not result["coverage_target_met"] or not item_ids:
        raise FileNotFoundError(
            f"No single Sentinel-1 GRD acquisition pass on {normalized_date} "
            f"covered at least {target_pct:.2f}% of the target grid. "
            f"Best pass reached {result['coverage_percent']:.2f}%."
        )

    return result


def _closest_sentinel1_date(
    bbox: BBox,
    target_date: DateValue,
    *,
    target_grid: dict[str, Any],
    search_days: int = 12,
    coverage_target: float = 98.0,
    limit: int = 100,
    verbose: bool = False,
) -> tuple[str, int, list[str], dict[str, Any]]:
    """Find the closest S1 date/pass that independently covers the target grid."""
    normalized_bbox = _normalize_bbox(bbox)
    normalized_target = _normalize_date(target_date)
    target = date_type.fromisoformat(normalized_target)
    radius = int(search_days)
    if radius < 0:
        raise ValueError("search_days must be >= 0.")

    target_pct = float(coverage_target)
    if not 0.0 < target_pct <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    start = (target - timedelta(days=radius)).isoformat()
    end = (target + timedelta(days=radius)).isoformat()
    raw_items = search_stac_items(
        bbox=normalized_bbox,
        start_date=start,
        end_date=end,
        collections=["sentinel-1-grd"],
        limit=int(limit),
        verbose=verbose,
    )
    if not raw_items:
        raise FileNotFoundError(
            f"No Sentinel-1 GRD items were found within +/-{radius} days of "
            f"{normalized_target} for bbox {normalized_bbox}."
        )

    by_date: dict[str, list[dict[str, Any]]] = {}
    for item in raw_items:
        value = _s1_item_datetime(item)[:10]
        try:
            date_type.fromisoformat(value)
        except ValueError:
            continue
        by_date.setdefault(value, []).append(item)

    def date_key(value: str) -> tuple[int, int, str]:
        candidate = date_type.fromisoformat(value)
        delta = (candidate - target).days
        # Same distance: prefer the earlier/pre-target acquisition.
        return abs(delta), 0 if delta <= 0 else 1, value

    diagnostics: list[dict[str, Any]] = []
    for candidate_date in sorted(by_date, key=date_key):
        evaluated = _evaluate_s1_date_coverage(
            by_date[candidate_date],
            target_grid=target_grid,
            coverage_target=target_pct,
            bbox=normalized_bbox,
        )
        delta = (date_type.fromisoformat(candidate_date) - target).days
        item_ids = [str(item.get("id") or "") for item in evaluated["items"]]
        pass_key = evaluated.get("pass_key")
        row = {
            "date": candidate_date,
            "delta_days": delta,
            "coverage_percent": float(evaluated["coverage_percent"]),
            "coverage_target_met": bool(evaluated["coverage_target_met"]),
            "selected_scene_count": len(item_ids),
            "selected_item_ids": item_ids,
            "selection_algorithm": evaluated.get("selection_algorithm"),
            "pass": {
                "platform": pass_key[0] if pass_key else None,
                "orbit_state": pass_key[1] if pass_key else None,
                "orbit": pass_key[2] if pass_key else None,
            },
        }
        diagnostics.append(row)

        if verbose:
            relation = (
                "same day"
                if delta == 0
                else f"{abs(delta)} day(s) {'after' if delta > 0 else 'before'}"
            )
            print(
                f"  S1 candidate {candidate_date} ({relation}): "
                f"{row['coverage_percent']:.2f}% coverage using "
                f"{row['selected_scene_count']} scene(s) | "
                f"pass={row['pass']['orbit_state']}/{row['pass']['orbit']}"
            )

        if row["coverage_target_met"] and item_ids:
            return candidate_date, delta, item_ids, {
                "coverage_target_percent": target_pct,
                "selected": row,
                "candidates_checked": diagnostics,
            }

    best = max(
        diagnostics,
        key=lambda row: row["coverage_percent"],
        default=None,
    )
    best_text = (
        f" Best available pass reached only {best['coverage_percent']:.2f}% "
        f"on {best['date']}."
        if best is not None
        else ""
    )
    raise FileNotFoundError(
        f"No Sentinel-1 GRD acquisition pass within +/-{radius} days of "
        f"{normalized_target} covered at least {target_pct:.2f}% of the exact "
        f"target grid.{best_text}"
    )


@profiled("get_s1")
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
    target_grid: dict[str, Any] | None = None,
    target_resolution_m: float = 10.0,
    selected_item_ids: Sequence[str] | None = None,
    smart_coverage_selection: bool = True,
    search_days: int = 12,
    coverage_target: float = 98.0,
    allow_multi_date_mosaic: bool = True,
    cleanup_sources: bool = True,
    minimum_packaged_coverage: float = 95.0,
    minimum_valid_coverage_percent: float | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Download Sentinel-1 with the same AOI-aware selection used by get_ALL.

    For packaged GRD, ``date`` is treated as a target date rather than a strict
    acquisition date.  The standalone workflow can therefore:

      - search +/- ``search_days`` around the requested date;
      - inspect real Sentinel-1 footprints;
      - keep internally consistent acquisition passes;
      - choose the minimum nearby pass/date set whose footprint union reaches
        ``coverage_target``;
      - download only the selected item IDs;
      - mosaic complementary acquisitions into one VV/VH TIFF when required;
      - build the same deterministic bbox/resolution grid used elsewhere in the
        project, without requiring a Sentinel-2 file.

    Sentinel-1 is radar, so no cloud filtering is applied.

    Set ``smart_coverage_selection=False`` or provide ``selected_item_ids`` to
    retain the explicit/exact-date behavior.  ``allow_multi_date_mosaic=False``
    refuses a selection that needs more than one acquisition pass/date.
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

    if mission_key != "GRD" and target_grid is not None:
        raise ValueError("target_grid is only supported for Sentinel-1 GRD.")
    if mission_key != "GRD" and selected_item_ids is not None:
        raise ValueError(
            "selected_item_ids are currently only supported by the smart "
            "Sentinel-1 GRD package workflow."
        )

    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    radius = int(search_days)
    if radius < 0:
        raise ValueError("search_days must be >= 0.")
    if float(target_resolution_m) <= 0.0:
        raise ValueError("target_resolution_m must be positive.")
    if not 0.0 < float(coverage_target) <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")
    if not 0.0 <= float(minimum_packaged_coverage) <= 100.0:
        raise ValueError("minimum_packaged_coverage must be between 0 and 100.")

    effective_grid = target_grid
    effective_ids = (
        [str(value) for value in selected_item_ids]
        if selected_item_ids is not None
        else None
    )
    effective_assets = assets

    if mission_key == "GRD" and package_enabled:
        if not clip:
            raise ValueError("Sentinel-1 GRD package mode requires clip=True.")

        if effective_grid is None:
            effective_grid = build_target_grid(
                normalized_bbox,
                resolution_m=float(target_resolution_m),
            )
        else:
            effective_grid = normalize_target_grid(effective_grid)

        if effective_assets is None:
            effective_assets = ["VV", "VH"]

        # New standalone smart mode: use the same large-AOI, multi-acquisition
        # selector that get_ALL uses. Explicit item IDs still bypass selection.
        if effective_ids is None and smart_coverage_selection:
            with stage("s1_selection"):
                selection = _select_s1_acquisition_set_near_date(
                    normalized_bbox,
                    normalized_date,
                    target_grid=effective_grid,
                    search_days=radius,
                    coverage_target=float(coverage_target),
                    limit=int(limit),
                    verbose=verbose,
                )
            acquisitions = list(selection.get("acquisitions") or [])
            if not acquisitions:
                raise RuntimeError("Sentinel-1 selector returned no acquisitions.")
            if len(acquisitions) > 1 and not bool(allow_multi_date_mosaic):
                raise RuntimeError(
                    "No single Sentinel-1 acquisition pass covered the requested AOI. "
                    "Set allow_multi_date_mosaic=True to combine complementary "
                    "nearby Sentinel-1 acquisitions."
                )

            if verbose:
                print("\nSentinel-1 standalone coverage selection")
                print("----------------------------------------")
                print(f"Requested date:      {normalized_date}")
                print(
                    "Selected date(s):     "
                    + ", ".join(str(value) for value in selection.get("selected_dates", []))
                )
                print(f"Acquisition count:   {len(acquisitions)}")
                print(
                    f"AOI union coverage:  {float(selection['coverage_percent']):.2f}%"
                )
                print(
                    "Coverage mode:       "
                    + (
                        "single acquisition"
                        if len(acquisitions) == 1
                        else "complementary nearby acquisitions mosaicked"
                    )
                )

            # For a single selected acquisition, preserve the normal service
            # result shape and simply download/package the chosen date/pass.
            if len(acquisitions) == 1:
                acquisition = acquisitions[0]
                selected_date = str(acquisition["date"])
                selected_ids = [str(value) for value in acquisition["selected_item_ids"]]
                final_minimum = (
                    float(minimum_valid_coverage_percent)
                    if minimum_valid_coverage_percent is not None
                    else float(minimum_packaged_coverage)
                )
                result = _run_download(
                    label=f"Sentinel-1 {mission_key}",
                    bbox=normalized_bbox,
                    date=selected_date,
                    collection=collection,
                    assets=effective_assets,
                    output_dir=output_dir,
                    clip=clip,
                    package=package_enabled,
                    threads=threads,
                    overwrite=overwrite,
                    dry_run=dry_run,
                    verbose=verbose,
                    selected_item_ids=selected_ids,
                    sentinel1_target_grid=effective_grid,
                    cleanup_sentinel1_sources=bool(cleanup_sources),
                    sentinel1_minimum_valid_coverage_percent=(
                        final_minimum if not dry_run else None
                    ),
                )
                result["sentinel1_coverage_selection"] = selection
                result["requested_sentinel1_date"] = normalized_date
                result["selected_sentinel1_date"] = selected_date
                result["selected_sentinel1_dates"] = list(selection["selected_dates"])
                result["sentinel1_date_delta_days"] = int(selection.get("delta_days") or 0)
                result["selected_sentinel1_item_ids"] = selected_ids
                result["sentinel1_aoi_union_coverage_percent"] = float(
                    selection["coverage_percent"]
                )
                result["sentinel1_target_grid_fingerprint"] = target_grid_fingerprint(
                    effective_grid
                )
                package_tif = _sentinel1_package_tif_from_result(result)
                result["sentinel1_package_tif"] = (
                    str(package_tif) if package_tif is not None else None
                )
                return result

            # Multi-acquisition standalone mode packages each selected date on
            # the same deterministic grid, then first-valid mosaics those
            # packages into one final VV/VH TIFF.
            return _get_s1_standalone_coverage_mosaic(
                normalized_bbox,
                normalized_date,
                selection=selection,
                target_grid=effective_grid,
                minimum_packaged_coverage=(
                    float(minimum_valid_coverage_percent)
                    if minimum_valid_coverage_percent is not None
                    else float(minimum_packaged_coverage)
                ),
                output_dir=output_dir,
                threads=int(threads),
                overwrite=overwrite,
                dry_run=dry_run,
                verbose=verbose,
                cleanup_sources=bool(cleanup_sources),
                limit=int(limit),
            )

    # Explicit/legacy path: exact requested date unless the caller supplied a
    # different date themselves. This is also used internally for component
    # downloads in the multi-acquisition workflow.
    result = _run_download(
        label=f"Sentinel-1 {mission_key}",
        bbox=normalized_bbox,
        date=normalized_date,
        collection=collection,
        assets=effective_assets,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
        selected_item_ids=effective_ids,
        sentinel1_target_grid=(
            effective_grid
            if mission_key == "GRD" and package_enabled
            else None
        ),
        cleanup_sentinel1_sources=(
            bool(cleanup_sources)
            and mission_key == "GRD"
            and package_enabled
        ),
        sentinel1_minimum_valid_coverage_percent=(
            minimum_valid_coverage_percent
            if mission_key == "GRD" and package_enabled
            else None
        ),
    )

    if effective_ids is not None:
        result["selected_sentinel1_item_ids"] = effective_ids
    if effective_grid is not None and mission_key == "GRD" and package_enabled:
        result["sentinel1_target_grid_fingerprint"] = target_grid_fingerprint(
            effective_grid
        )

    return result


def _sentinel1_package_tif_from_result(result: dict[str, Any]) -> Path | None:
    for date_result in result.get("package_results", []):
        for package_result in date_result.get("packages", []):
            value = package_result.get("output_tif")
            if value:
                return Path(str(value)).expanduser().resolve()
    return None


def get_s1_for_s2(
    bbox: BBox,
    s2_date: DateValue,
    *,
    s2_stack: str | Path | None = None,
    s2_root_dir: str | Path = "output/downloads",
    search_days: int = 12,
    coverage_target: float = 98.0,
    minimum_packaged_coverage: float = 95.0,
    output_dir: str = "output/downloads",
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
    cleanup_sources: bool = True,
    limit: int = 100,
) -> dict[str, Any]:
    """
    Build a Sentinel-1 GRD package pixel-aligned to an existing Sentinel-2 stack.

    The closest usable S1 date within ``search_days`` is selected. A usable
    date must contain one internally consistent acquisition pass whose minimum
    scene union reaches ``coverage_target``. The resulting VV/VH package is
    then written on the exact CRS, affine transform, width and height of the
    Sentinel-2 stack.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_s2_date = _normalize_date(s2_date)

    if s2_stack is None:
        reference_stack = find_sentinel2_stack(
            root_dir=s2_root_dir,
            date_hint=normalized_s2_date,
        )
    else:
        reference_stack = Path(s2_stack).expanduser().resolve()
        if not reference_stack.is_file():
            raise FileNotFoundError(
                f"Sentinel-2 reference stack not found: {reference_stack}"
            )

    target_grid = _target_grid_from_raster(reference_stack)
    s1_date, delta_days, selected_item_ids, coverage_selection = (
        _closest_sentinel1_date(
            normalized_bbox,
            normalized_s2_date,
            target_grid=target_grid,
            search_days=int(search_days),
            coverage_target=float(coverage_target),
            limit=int(limit),
            verbose=verbose,
        )
    )

    if verbose:
        relation = (
            "same day"
            if delta_days == 0
            else f"{abs(delta_days)} day(s) {'after' if delta_days > 0 else 'before'}"
        )
        print(f"Sentinel-2 reference: {reference_stack}")
        print(f"Sentinel-2 date:      {normalized_s2_date}")
        print(f"Selected S1 date:     {s1_date} ({relation})")
        print(
            f"Selected S1 scenes:   {len(selected_item_ids)} | "
            f"footprint union "
            f"{coverage_selection['selected']['coverage_percent']:.2f}%"
        )
        print(
            "Target grid:          "
            f"{target_grid['width']}x{target_grid['height']} | "
            f"{target_grid['resolution_m']:.3f} m | {target_grid['crs']}"
        )

    result = get_s1(
        normalized_bbox,
        s1_date,
        mission="GRD",
        assets=["VV", "VH"],
        package=True,
        output_dir=output_dir,
        clip=True,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
        target_grid=target_grid,
        selected_item_ids=selected_item_ids,
        smart_coverage_selection=False,
        cleanup_sources=cleanup_sources,
        minimum_valid_coverage_percent=float(minimum_packaged_coverage),
        limit=limit,
    )

    failed_dates = int(result.get("package_counts", {}).get("failed_dates", 0) or 0)
    failed_packages = int(
        result.get("package_counts", {}).get("failed_packages", 0) or 0
    )
    if not dry_run and (failed_dates or failed_packages):
        raise RuntimeError(
            "Sentinel-1 download completed but packaging failed: "
            f"{result.get('package_results', [])}"
        )

    package_tif = _sentinel1_package_tif_from_result(result)
    alignment_verified: bool | None = None

    if not dry_run:
        if package_tif is None or not package_tif.is_file():
            raise RuntimeError(
                "Sentinel-1 package was not produced after the paired download."
            )

        with rasterio.open(reference_stack) as s2_src, rasterio.open(package_tif) as s1_src:
            alignment_verified = bool(
                s1_src.crs == s2_src.crs
                and s1_src.transform == s2_src.transform
                and s1_src.width == s2_src.width
                and s1_src.height == s2_src.height
            )
        if not alignment_verified:
            raise RuntimeError(
                "Sentinel-1 package was created but failed exact Sentinel-2 "
                "grid verification."
            )
        if verbose:
            print("Pixel-grid verification: EXACT MATCH")

    result["sentinel2_reference_stack"] = str(reference_stack)
    result["sentinel2_reference_date"] = normalized_s2_date
    result["selected_sentinel1_date"] = s1_date
    result["sentinel1_date_delta_days"] = delta_days
    result["sentinel1_coverage_selection"] = coverage_selection
    result["selected_sentinel1_item_ids"] = selected_item_ids
    result["sentinel1_coverage_target_percent"] = float(coverage_target)
    result["sentinel1_package_tif"] = str(package_tif) if package_tif else None
    result["pixel_grid_alignment_verified"] = alignment_verified
    result["shared_target_grid_fingerprint"] = target_grid_fingerprint(target_grid)
    return result



def _package_tifs_from_result(result: dict[str, Any]) -> list[Path]:
    """Return packaged TIFF paths explicitly reported by a service result."""
    paths: list[Path] = []
    seen: set[Path] = set()
    for date_result in result.get("package_results", []):
        for package_result in date_result.get("packages", []):
            value = package_result.get("output_tif")
            if not value:
                output_files = package_result.get("output_files")
                if isinstance(output_files, dict):
                    value = output_files.get("measurements")
            if not value:
                continue
            path = Path(str(value)).expanduser().resolve()
            if path not in seen:
                paths.append(path)
                seen.add(path)
    return paths


def _single_package_tif_from_result(
    result: dict[str, Any],
    *,
    label: str,
) -> Path | None:
    paths = _package_tifs_from_result(result)
    if not paths:
        return None
    existing = [path for path in paths if path.is_file()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise RuntimeError(
            f"{label} produced more than one final package TIFF; the aligned "
            "get_ALL workflow requires one AOI-wide package. Found: "
            + ", ".join(str(path) for path in existing)
        )
    return paths[0]


def _assert_sentinel2_package_complete(result: dict[str, Any]) -> None:
    failures: list[str] = []
    for date_result in result.get("package_results", []):
        if date_result.get("status") == "failed":
            failures.append(str(date_result.get("error") or date_result.get("failures")))
        for package_result in date_result.get("packages", []):
            missing_bands = list(package_result.get("missing_bands") or [])
            missing_tile_sources = list(package_result.get("missing_tile_sources") or [])
            if missing_bands:
                failures.append("missing bands: " + ", ".join(missing_bands))
            if missing_tile_sources:
                failures.append(
                    "missing selected-tile sources: "
                    + ", ".join(
                        f"{row.get('tile')}:{row.get('output_name')}"
                        for row in missing_tile_sources[:12]
                    )
                )
    if failures:
        raise RuntimeError(
            "Sentinel-2 package is incomplete: " + " | ".join(failures)
        )


def _window_valid_mask(
    src: rasterio.io.DatasetReader,
    window: Any,
    *,
    mission: str,
) -> np.ndarray:
    mission_key = mission.upper()
    if mission_key == "S2":
        descriptions = [str(value or "").upper() for value in src.descriptions]
        if "VALID_DATA_MASK" in descriptions:
            band_id = descriptions.index("VALID_DATA_MASK") + 1
            values = src.read(band_id, window=window)
            return values == 1
        data = src.read(1, window=window, masked=True)
        valid = ~np.ma.getmaskarray(data)
        raw = np.asarray(data.data)
        if np.issubdtype(raw.dtype, np.floating):
            valid &= np.isfinite(raw)
        return valid

    if mission_key == "S1":
        indexes = list(range(1, min(2, src.count) + 1))
    elif mission_key == "S3":
        indexes = list(range(1, src.count + 1))
    else:
        raise ValueError(f"Unsupported mission for common-valid mask: {mission}")

    data = src.read(indexes, window=window, masked=True)
    valid = ~np.ma.getmaskarray(data).any(axis=0)
    raw = np.asarray(data.data)
    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.isfinite(raw).all(axis=0)
    return valid


def _cross_sensor_alignment_and_coverage(
    s2_tif: str | Path,
    s1_tif: str | Path,
    s3_tif: str | Path,
    *,
    block_size: int = 512,
) -> dict[str, Any]:
    """Verify exact S1/S2/S3 grid equality and measure common valid coverage."""
    s2_path = Path(s2_tif).expanduser().resolve()
    s1_path = Path(s1_tif).expanduser().resolve()
    s3_path = Path(s3_tif).expanduser().resolve()

    with rasterio.open(s2_path) as s2, rasterio.open(s1_path) as s1, rasterio.open(s3_path) as s3:
        exact_s1_s2 = bool(
            s1.crs == s2.crs
            and s1.transform == s2.transform
            and s1.width == s2.width
            and s1.height == s2.height
        )
        exact_s3_s2 = bool(
            s3.crs == s2.crs
            and s3.transform == s2.transform
            and s3.width == s2.width
            and s3.height == s2.height
        )
        if not exact_s1_s2 or not exact_s3_s2:
            raise RuntimeError(
                "Cross-sensor package verification failed: S1/S2/S3 do not "
                "share the exact CRS, affine transform, width and height."
            )

        total = int(s2.width) * int(s2.height)
        s1_valid_count = 0
        s2_valid_count = 0
        s3_valid_count = 0
        common_valid_count = 0
        size = max(64, int(block_size))

        for row_off in range(0, s2.height, size):
            height = min(size, s2.height - row_off)
            for col_off in range(0, s2.width, size):
                width = min(size, s2.width - col_off)
                window = rasterio.windows.Window(col_off, row_off, width, height)
                s2_valid = _window_valid_mask(s2, window, mission="S2")
                s1_valid = _window_valid_mask(s1, window, mission="S1")
                s3_valid = _window_valid_mask(s3, window, mission="S3")
                s2_valid_count += int(s2_valid.sum())
                s1_valid_count += int(s1_valid.sum())
                s3_valid_count += int(s3_valid.sum())
                common_valid_count += int((s1_valid & s2_valid & s3_valid).sum())

    def pct(value: int) -> float:
        return 100.0 * float(value) / float(total) if total else 0.0

    grid = _target_grid_from_raster(s2_path)
    return {
        "exact_grid_match": True,
        "s1_matches_s2": exact_s1_s2,
        "s3_matches_s2": exact_s3_s2,
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "width": int(grid["width"]),
        "height": int(grid["height"]),
        "resolution_m": float(grid["resolution_m"]),
        "crs": str(grid["crs"]),
        "sentinel1_valid_coverage_percent": pct(s1_valid_count),
        "sentinel2_valid_coverage_percent": pct(s2_valid_count),
        "sentinel3_valid_coverage_percent": pct(s3_valid_count),
        "common_valid_coverage_percent": pct(common_valid_count),
        "common_valid_pixel_count": int(common_valid_count),
        "target_pixel_count": int(total),
    }


@profiled("get_s2")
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
    preferred_l2a_item_id: str | None = None,
    preferred_l2a_item_ids: Sequence[str] | None = None,
    single_largest_item: bool = False,
    target_grid: dict[str, Any] | None = None,
    source_start_date: DateValue | None = None,
    source_end_date: DateValue | None = None,
    package_date: DateValue | None = None,
    smart_selection: bool = True,
    search_days: int = 30,
    max_cloud_cover: float | None = 20.0,
    cloud_probability_threshold: float = 40.0,
    cloud_detail_candidates: int = 5,
    coverage_target: float = 98.0,
    allow_multi_date_mosaic: bool = True,
    target_resolution_m: float = 10.0,
) -> dict[str, Any]:
    """Download Sentinel-2 with optional get_ALL-style smart selection.

    ``mission='COMBINED'`` now has the same standalone selection capabilities
    used by ``get_ALL``.  With the default ``smart_selection=True`` and package
    mode enabled, ``date`` is a temporal target rather than a strict source
    date. The workflow:

      - searches +/- ``search_days``;
      - ranks real AOI footprint coverage before cloud quality;
      - evaluates AOI cloud probability for shortlisted L2A products;
      - selects the minimum tile set required for the AOI;
      - if needed, selects the minimum complementary nearby acquisition-date
        set that reaches ``coverage_target``;
      - downloads exactly the selected L2A products and matching L1C B10;
      - mosaics them directly into one deterministic target-grid package.

    Explicit ``preferred_l2a_item_id(s)``, ``source_start_date`` /
    ``source_end_date``, or ``single_largest_item=True`` bypass automatic smart
    selection and preserve the previous explicit behavior.

    ``mission='L1C'`` and ``mission='L2A'`` retain their existing selected-band
    download behavior and are not automatically cloud-screened/mosaicked.
    """
    mission_key, collection = _normalize_choice(
        mission,
        SENTINEL_2_MISSIONS,
        "Sentinel-2 mission",
    )

    combined = mission_key in {"COMBINED", "VIRTUAL"}

    if not combined and (preferred_l2a_item_id is not None or preferred_l2a_item_ids is not None):
        raise ValueError(
            "preferred_l2a_item_id(s) are only supported with mission='COMBINED'."
        )

    if not combined and target_grid is not None:
        raise ValueError(
            "target_grid is only supported with mission='COMBINED'."
        )

    if not combined and any(
        value is not None
        for value in (source_start_date, source_end_date, package_date)
    ):
        raise ValueError(
            "source date ranges/package_date are only supported with mission='COMBINED'."
        )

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

    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    if int(search_days) < 0:
        raise ValueError("search_days must be >= 0.")
    if float(target_resolution_m) <= 0.0:
        raise ValueError("target_resolution_m must be positive.")
    if not 0.0 < float(coverage_target) <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    explicit_selection = bool(preferred_l2a_item_id) or bool(preferred_l2a_item_ids)
    explicit_selection = explicit_selection or bool(single_largest_item)
    explicit_range = any(
        value is not None
        for value in (source_start_date, source_end_date, package_date)
    )

    if (
        combined
        and package_enabled
        and bool(smart_selection)
        and not explicit_selection
        and not explicit_range
    ):
        # Lazy import avoids the notebook_api <-> event_dataset import cycle.
        from stac.event_dataset import select_sentinel2_near_date

        with stage("s2_selection"):
            selection = select_sentinel2_near_date(
                normalized_bbox,
                normalized_date,
                search_days=int(search_days),
                max_cloud_cover=max_cloud_cover,
                cloud_probability_threshold=float(cloud_probability_threshold),
                cloud_detail_candidates=int(cloud_detail_candidates),
                coverage_target=float(coverage_target),
                allow_multi_date_mosaic=bool(allow_multi_date_mosaic),
            )

        selected_date = str(selection["selected_date"])
        selected_dates = [
            str(value)
            for value in selection.get("selected_dates", [selected_date])
        ]
        acquisitions = list(selection.get("acquisitions") or [])
        if not acquisitions:
            selected_ids = [
                str(value)
                for value in selection.get("selected_l2a_item_ids", [])
                if value
            ]
            acquisitions = [
                {
                    "priority": 0,
                    "date": selected_date,
                    "selected_l2a_item_ids": selected_ids,
                }
            ]
        selected_ids = [
            str(item_id)
            for acquisition in acquisitions
            for item_id in acquisition.get("selected_l2a_item_ids", [])
            if item_id
        ]
        selected_ids = list(dict.fromkeys(selected_ids))
        if not selected_ids:
            raise RuntimeError("Sentinel-2 selector returned no L2A item IDs.")

        effective_grid = (
            normalize_target_grid(target_grid)
            if target_grid is not None
            else build_target_grid(
                normalized_bbox,
                resolution_m=float(target_resolution_m),
            )
        )
        effective_start = min(selected_dates)
        effective_end = max(selected_dates)

        if verbose:
            print("\nSentinel-2 standalone cloud/coverage selection")
            print("---------------------------------------------")
            print(f"Requested date:      {normalized_date}")
            print("Selected date(s):    " + ", ".join(selected_dates))
            print(f"Primary date:        {selected_date}")
            print(f"Acquisition count:   {len(acquisitions)}")
            print(f"Selected L2A items:  {len(selected_ids)}")
            print(f"AOI union coverage:  {float(selection['coverage_percent']):.2f}%")
            cloud = selection.get("weighted_cloud_fraction")
            print(
                "AOI cloudy pixels:   "
                + (
                    f"{float(cloud):.2f}%"
                    if isinstance(cloud, (int, float))
                    else "unknown"
                )
            )
            print(
                "Coverage mode:       "
                + (
                    "single acquisition date"
                    if len(selected_dates) == 1
                    else "complementary nearby dates mosaicked"
                )
            )

        result = _run_download(
            label=f"Sentinel-2 {mission_key}",
            bbox=normalized_bbox,
            date=selected_date,
            collection=collection,
            assets=None,
            output_dir=output_dir,
            clip=clip,
            package=package_enabled,
            threads=threads,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
            preferred_l2a_item_ids=selected_ids,
            single_largest_item=False,
            sentinel2_target_grid=effective_grid,
            source_start_date=effective_start,
            source_end_date=effective_end,
            sentinel2_package_date=selected_date,
        )

        if not dry_run:
            _assert_sentinel2_package_complete(result)

        package_tif = _single_package_tif_from_result(
            result,
            label="Sentinel-2 COMBINED standalone smart selection",
        )
        result["sentinel2_selection"] = selection
        result["requested_sentinel2_date"] = normalized_date
        result["selected_sentinel2_date"] = selected_date
        result["selected_sentinel2_dates"] = selected_dates
        result["selected_sentinel2_source_dates"] = selected_dates
        result["selected_sentinel2_l2a_item_ids"] = selected_ids
        result["sentinel2_aoi_union_coverage_percent"] = float(
            selection["coverage_percent"]
        )
        result["sentinel2_aoi_cloud_fraction"] = selection.get(
            "weighted_cloud_fraction"
        )
        result["sentinel2_target_grid_fingerprint"] = target_grid_fingerprint(
            effective_grid
        )
        result["sentinel2_package_tif"] = (
            str(package_tif) if package_tif is not None else None
        )
        return result

    return _run_download(
        label=f"Sentinel-2 {mission_key}",
        bbox=normalized_bbox,
        date=normalized_date,
        collection=collection,
        assets=None if combined else assets,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
        preferred_l2a_item_id=preferred_l2a_item_id if combined else None,
        preferred_l2a_item_ids=preferred_l2a_item_ids if combined else None,
        single_largest_item=single_largest_item if combined else False,
        sentinel2_target_grid=target_grid if combined else None,
        source_start_date=source_start_date if combined else None,
        source_end_date=source_end_date if combined else None,
        sentinel2_package_date=package_date if combined else None,
    )


@profiled("get_s3")
def get_s3(
    bbox: BBox,
    date: DateValue,
    *,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
    search_days: int = 5,
    coverage_target: float = 98.0,
    max_cloud_cover: float | None = 20.0,
    cloud_detail_candidates: int = 5,
    minimum_packaged_coverage: float = 95.0,
    target_grid: dict[str, Any] | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Download one cloud/coverage-aware OLCI Level-1 EFR NTC acquisition.

    ``date`` is a temporal target. The closest coverage-qualified OLCI date is
    selected using the temporary Level-1 ``qualityFlags.nc`` bright/cloud flag.
    When ``target_grid`` is supplied (the ``get_ALL`` path), the final 21-band
    OLCI mosaic is written onto that exact external grid instead of the normal
    native ~300 m AOI package grid. Nearest-neighbour resampling is used, so
    this aligns OLCI spatially without inventing 10 m OLCI information.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_target_date = _normalize_date(date)
    package_enabled = _resolve_package(
        package,
        default=True,
        supported=True,
        label="Sentinel-3 OLCI-L1",
    )
    normalized_target_grid = (
        normalize_target_grid(target_grid)
        if target_grid is not None
        else None
    )

    with stage("s3_selection"):
        selection = select_closest_cloud_aware_olci_l1(
            normalized_bbox,
            normalized_target_date,
            search_days=int(search_days),
            coverage_target=float(coverage_target),
            max_cloud_cover=max_cloud_cover,
            cloud_detail_candidates=int(cloud_detail_candidates),
            target_grid=normalized_target_grid,
            limit=int(limit),
            verbose=verbose,
            evaluate_cloud=not dry_run,
        )

    selected_date = str(selection["selected_date"])
    selected_item_ids = [str(value) for value in selection.get("selected_item_ids", [])]
    if not selected_item_ids:
        raise FileNotFoundError(
            f"No OLCI L1 scene set was selected around {normalized_target_date}."
        )

    if verbose:
        delta = int(selection.get("delta_days") or 0)
        relation = (
            "same day"
            if delta == 0
            else f"{abs(delta)} day(s) {'after' if delta > 0 else 'before'}"
        )
        cloud = selection.get("weighted_cloud_fraction")
        max_cloud = selection.get("max_selected_scene_cloud_fraction")
        cloud_text = (
            f"weighted {float(cloud):.2f}%"
            if isinstance(cloud, (int, float))
            else "unknown"
        )
        max_text = (
            f"max scene {float(max_cloud):.2f}%"
            if isinstance(max_cloud, (int, float))
            else "max scene unknown"
        )
        print("\nSentinel-3 OLCI cloud/coverage selection")
        print("----------------------------------------")
        print(f"Target date:       {normalized_target_date}")
        print(f"Selected date:     {selected_date} ({relation})")
        print(f"AOI union coverage:{float(selection['coverage_percent']):8.2f}%")
        print(f"Selected scenes:   {len(selected_item_ids)}")
        print(f"AOI bright/cloud:  {cloud_text}, {max_text}")
        print(f"Selection reason:  {selection.get('selection_reason')}")
        if normalized_target_grid is not None:
            print(
                "Output grid:       exact external reference grid | "
                f"{normalized_target_grid['width']}x{normalized_target_grid['height']} | "
                f"{normalized_target_grid['resolution_m']:.3f} m | "
                f"{normalized_target_grid['crs']}"
            )

    result = _run_download(
        label="Sentinel-3 OLCI-L1 EFR NTC",
        bbox=normalized_bbox,
        date=selected_date,
        collection=SENTINEL_3_PRODUCTS["OLCI-L1"],
        assets=None,
        output_dir=output_dir,
        clip=clip,
        package=package_enabled,
        threads=threads,
        overwrite=overwrite,
        dry_run=dry_run,
        verbose=verbose,
        selected_item_ids=selected_item_ids,
        sentinel3_target_grid=(
            normalized_target_grid if package_enabled else None
        ),
        sentinel3_minimum_valid_coverage_percent=(
            float(minimum_packaged_coverage) if package_enabled else None
        ),
    )

    package_tif = _single_package_tif_from_result(
        result,
        label="Sentinel-3 OLCI",
    )
    alignment_verified: bool | None = None
    if not dry_run and package_enabled:
        failed_dates = int(result.get("package_counts", {}).get("failed_dates", 0) or 0)
        failed_packages = int(result.get("package_counts", {}).get("failed_packages", 0) or 0)
        if failed_dates or failed_packages:
            raise RuntimeError(
                "Sentinel-3 download completed but packaging failed: "
                f"{result.get('package_results', [])}"
            )
        if package_tif is None or not package_tif.is_file():
            raise RuntimeError("Sentinel-3 package was not produced.")
        if normalized_target_grid is not None:
            actual = _target_grid_from_raster(package_tif)
            alignment_verified = bool(
                actual["crs"] == normalized_target_grid["crs"]
                and actual["transform"] == normalized_target_grid["transform"]
                and actual["width"] == normalized_target_grid["width"]
                and actual["height"] == normalized_target_grid["height"]
            )
            if not alignment_verified:
                raise RuntimeError(
                    "Sentinel-3 package was created but failed exact reference-grid verification."
                )
            if verbose:
                print("Sentinel-3 pixel-grid verification: EXACT MATCH")

    result["sentinel3_selection"] = selection
    result["requested_sentinel3_date"] = normalized_target_date
    result["selected_sentinel3_date"] = selected_date
    result["sentinel3_date_delta_days"] = int(selection.get("delta_days") or 0)
    result["selected_sentinel3_item_ids"] = selected_item_ids
    result["sentinel3_aoi_union_coverage_percent"] = float(selection["coverage_percent"])
    result["sentinel3_aoi_cloud_fraction"] = selection.get("weighted_cloud_fraction")
    result["sentinel3_package_tif"] = str(package_tif) if package_tif else None
    result["pixel_grid_alignment_verified"] = alignment_verified
    if normalized_target_grid is not None:
        result["shared_target_grid_fingerprint"] = target_grid_fingerprint(
            normalized_target_grid
        )
    return result



def _select_s1_acquisition_set_near_date(
    bbox: BBox,
    target_date: DateValue,
    *,
    target_grid: dict[str, Any],
    search_days: int,
    coverage_target: float,
    limit: int,
    verbose: bool,
    max_exact_acquisitions: int = 4,
) -> dict[str, Any]:
    """Select the minimum nearby S1 pass/date set covering a large AOI."""
    normalized_bbox = _normalize_bbox(bbox)
    normalized_target = _normalize_date(target_date)
    target = date_type.fromisoformat(normalized_target)
    radius = int(search_days)
    target_pct = float(coverage_target)
    if radius < 0:
        raise ValueError("search_days must be >= 0.")
    if not 0.0 < target_pct <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    raw_items = search_stac_items(
        bbox=normalized_bbox,
        start_date=(target - timedelta(days=radius)).isoformat(),
        end_date=(target + timedelta(days=radius)).isoformat(),
        collections=["sentinel-1-grd"],
        limit=int(limit),
        verbose=verbose,
    )
    if not raw_items:
        raise FileNotFoundError(
            f"No Sentinel-1 GRD items were found within +/-{radius} days of "
            f"{normalized_target}."
        )

    grid = normalize_target_grid(target_grid)
    target_crs = rasterio.crs.CRS.from_user_input(grid["crs"])
    target_polygon = _s1_aoi_polygon_in_target_crs(normalized_bbox, target_crs)

    groups: dict[tuple[str, tuple[str, str, str]], list[dict[str, Any]]] = {}
    for item in raw_items:
        date_value = _s1_item_datetime(item)[:10]
        try:
            date_type.fromisoformat(date_value)
        except ValueError:
            continue
        groups.setdefault((date_value, _s1_pass_key(item)), []).append(item)

    candidates: list[dict[str, Any]] = []
    for (date_value, pass_key), items in groups.items():
        chosen = _choose_minimal_s1_scene_set(
            items,
            target_polygon=target_polygon,
            target_crs=target_crs,
            coverage_target=target_pct,
        )
        if not chosen["items"] or float(chosen["coverage_percent"]) <= 0.0:
            continue
        candidate_date = date_type.fromisoformat(date_value)
        candidates.append(
            {
                "date": date_value,
                "date_value": candidate_date,
                "delta_days": int((candidate_date - target).days),
                "pass_key": pass_key,
                "items": list(chosen["items"]),
                "coverage_percent": float(chosen["coverage_percent"]),
                "single_pass_target_met": bool(chosen["coverage_target_met"]),
            }
        )

    if not candidates:
        raise FileNotFoundError(
            f"Sentinel-1 items were found, but no VV/VH pass intersected {normalized_bbox}."
        )

    candidates.sort(
        key=lambda row: (
            abs(int(row["delta_days"])),
            0 if int(row["delta_days"]) <= 0 else 1,
            row["date"],
            str(row["pass_key"]),
        )
    )

    evaluated_count = 0
    best_coverage = 0.0

    def record(indices: Sequence[int], algorithm: str) -> dict[str, Any]:
        nonlocal evaluated_count, best_coverage
        evaluated_count += 1
        rows = [candidates[index] for index in indices]
        items = [item for row in rows for item in row["items"]]
        coverage = _coverage_percent_for_s1_items(
            items,
            target_polygon,
            target_crs,
        )
        best_coverage = max(best_coverage, coverage)
        deltas = [abs(int(row["delta_days"])) for row in rows]
        return {
            "rows": rows,
            "coverage_percent": float(coverage),
            "coverage_target_met": coverage + 1e-9 >= target_pct,
            "max_abs_delta_days": max(deltas) if deltas else 10**9,
            "sum_abs_delta_days": sum(deltas),
            "selected_scene_count": len(items),
            "selection_algorithm": algorithm,
        }

    selected: dict[str, Any] | None = None
    for size in range(1, min(max_exact_acquisitions, len(candidates)) + 1):
        qualifying = []
        for indices in combinations(range(len(candidates)), size):
            value = record(indices, "exact_minimum_pass_date_set")
            if value["coverage_target_met"]:
                qualifying.append(value)
        if qualifying:
            selected = min(
                qualifying,
                key=lambda value: (
                    int(value["max_abs_delta_days"]),
                    int(value["sum_abs_delta_days"]),
                    int(value["selected_scene_count"]),
                    -float(value["coverage_percent"]),
                    tuple(
                        (row["date"], str(row["pass_key"]))
                        for row in value["rows"]
                    ),
                ),
            )
            break

    if selected is None:
        remaining = set(range(len(candidates)))
        chosen: list[int] = []
        current_coverage = 0.0
        while remaining and current_coverage + 1e-9 < target_pct:
            options = []
            for index in sorted(remaining):
                value = record([*chosen, index], "greedy_pass_date_fallback")
                gain = float(value["coverage_percent"]) - current_coverage
                options.append((gain, value, index))
            gain, value, index = max(
                options,
                key=lambda row: (
                    row[0],
                    row[1]["coverage_percent"],
                    -row[1]["max_abs_delta_days"],
                ),
            )
            if gain <= 1e-9:
                break
            chosen.append(index)
            remaining.remove(index)
            current_coverage = float(value["coverage_percent"])
        if chosen:
            value = record(chosen, "greedy_pass_date_fallback")
            if value["coverage_target_met"]:
                selected = value

    if selected is None:
        raise FileNotFoundError(
            "No Sentinel-1 pass/date combination within +/-"
            f"{radius} days of {normalized_target} covered at least "
            f"{target_pct:.2f}% of the target AOI. Best union reached "
            f"{best_coverage:.2f}%."
        )

    rows = sorted(
        selected["rows"],
        key=lambda row: (
            abs(int(row["delta_days"])),
            0 if int(row["delta_days"]) <= 0 else 1,
            row["date"],
        ),
    )
    acquisitions = []
    for priority, row in enumerate(rows):
        acquisitions.append(
            {
                "priority": priority,
                "date": row["date"],
                "delta_days": int(row["delta_days"]),
                "pass": {
                    "platform": row["pass_key"][0],
                    "orbit_state": row["pass_key"][1],
                    "orbit": row["pass_key"][2],
                },
                "selected_item_ids": [
                    str(item.get("id") or "") for item in row["items"]
                ],
                "standalone_coverage_percent": float(row["coverage_percent"]),
            }
        )
    return {
        "target_date": normalized_target,
        "selected_date": acquisitions[0]["date"],
        "selected_dates": list(dict.fromkeys(row["date"] for row in acquisitions)),
        "delta_days": int(acquisitions[0]["delta_days"]),
        "multi_acquisition_selection": len(acquisitions) > 1,
        "acquisitions": acquisitions,
        "coverage_target_percent": target_pct,
        "coverage_percent": float(selected["coverage_percent"]),
        "selection_algorithm": selected["selection_algorithm"],
        "combination_count_evaluated": evaluated_count,
    }


@profiled("s1_final_mosaic")
def _mosaic_s1_package_stacks(
    package_paths: Sequence[str | Path],
    *,
    target_grid: dict[str, Any],
    anchor_date: str,
    source_acquisitions: Sequence[dict[str, Any]],
    anchor_role: str = "sentinel2",
    output_dir: str | Path,
    minimum_valid_coverage: float,
    overwrite: bool,
    block_size: int = 512,
) -> dict[str, Any]:
    paths = list(dict.fromkeys(Path(value).expanduser().resolve() for value in package_paths))
    if not paths:
        raise RuntimeError("No Sentinel-1 packages were supplied for mosaicking.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Sentinel-1 package not found: {path}")

    grid = normalize_target_grid(target_grid)
    output_root = (
        Path(output_dir).parent
        / "packages"
        / "sentinel-1"
        / anchor_date
        / f"S1_MULTI_ACQUISITION_{len(paths):02d}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    output_tif = output_root / "vv_vh_stacked_clipped.tif"
    metadata_path = output_root / "package_metadata.json"

    with rasterio.open(paths[0]) as first:
        dtype = np.dtype(first.dtypes[0])
        nodata = first.nodata if first.nodata is not None else 0
    for path in paths:
        with rasterio.open(path) as src:
            actual = normalize_target_grid(
                {
                    "crs": src.crs,
                    "transform": src.transform,
                    "width": src.width,
                    "height": src.height,
                    "resolution_m": abs(float(src.transform.a)),
                }
            )
            if (
                actual["crs"] != grid["crs"]
                or actual["transform"] != grid["transform"]
                or actual["width"] != grid["width"]
                or actual["height"] != grid["height"]
                or src.count != 2
                or src.descriptions != ("VV", "VH")
            ):
                raise RuntimeError(f"S1 partial package grid/layout mismatch: {path}")

    if output_tif.is_file() and not overwrite:
        with rasterio.open(output_tif) as existing:
            valid_count = 0
            total = int(existing.width) * int(existing.height)
            for _, window in existing.block_windows(1):
                vv = existing.read(1, window=window)
                vh = existing.read(2, window=window)
                valid_count += int(((vv != nodata) & (vh != nodata)).sum())
        coverage = 100.0 * float(valid_count) / float(total) if total else 0.0
        if coverage + 1e-9 < float(minimum_valid_coverage):
            output_tif.unlink()
        else:
            return {
                "status": "skipped_existing",
                "output_tif": str(output_tif),
                "output_metadata": str(metadata_path) if metadata_path.is_file() else None,
                "valid_coverage_percent": coverage,
                "source_package_count": len(paths),
            }

    profile = {
        "driver": "GTiff",
        "height": int(grid["height"]),
        "width": int(grid["width"]),
        "count": 2,
        "dtype": dtype.name,
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": nodata,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }
    temporary = output_tif.with_suffix(".tmp.tif")
    temporary.unlink(missing_ok=True)
    size = max(128, int(block_size))
    valid_count = 0
    total = int(grid["width"]) * int(grid["height"])
    sources = [rasterio.open(path) for path in paths]
    try:
        from contextlib import ExitStack
        with ExitStack() as writer_stack:
            with stage("package_open", mission="S1", phase="final_multi_date_mosaic"):
                dst = rasterio.open(temporary, "w", **profile)

            def close_writer() -> None:
                with stage("package_finalize", mission="S1", phase="final_multi_date_mosaic"):
                    dst.close()

            writer_stack.callback(close_writer)
            dst.set_band_description(1, "VV")
            dst.set_band_description(2, "VH")
            for row_off in range(0, int(grid["height"]), size):
                height = min(size, int(grid["height"]) - row_off)
                for col_off in range(0, int(grid["width"]), size):
                    width = min(size, int(grid["width"]) - col_off)
                    window = rasterio.windows.Window(col_off, row_off, width, height)
                    with stage("mosaic_compute", mission="S1", phase="final_multi_date_mosaic"):
                        output = np.full((2, height, width), nodata, dtype=dtype)
                        filled = np.zeros((height, width), dtype=bool)
                        for src in sources:
                            data = src.read(window=window)
                            source_valid = (
                                np.isfinite(data[0])
                                & np.isfinite(data[1])
                                & (data[0] != nodata)
                                & (data[1] != nodata)
                            )
                            fill = source_valid & ~filled
                            if np.any(fill):
                                output[:, fill] = data[:, fill]
                                filled[fill] = True
                        valid_count += int(filled.sum())
                    with stage("package_write", mission="S1", phase="final_multi_date_mosaic"):
                        dst.write(output, window=window)
            tag_values = {
                "collection": "sentinel-1-grd",
                "anchor_date": anchor_date,
                "anchor_role": str(anchor_role),
            }
            if str(anchor_role).lower() == "sentinel2":
                tag_values["anchor_sentinel2_date"] = anchor_date
            dst.update_tags(
                **tag_values,
                source_dates=",".join(
                    str(row.get("date")) for row in source_acquisitions
                ),
                source_packages="|".join(str(path) for path in paths),
                band_names="VV,VH",
                package_layout="multi_pass_multi_date_aoi_mosaic",
                target_grid_fingerprint=target_grid_fingerprint(grid),
                resampling="none_inputs_already_on_exact_grid",
            )
        coverage = 100.0 * float(valid_count) / float(total) if total else 0.0
        if coverage + 1e-9 < float(minimum_valid_coverage):
            raise RuntimeError(
                "The combined Sentinel-1 package covers only "
                f"{coverage:.2f}% of the target grid; required at least "
                f"{float(minimum_valid_coverage):.2f}%."
            )
        temporary.replace(output_tif)
    finally:
        for src in sources:
            src.close()
        temporary.unlink(missing_ok=True)

    metadata = {
        "package_type": "sentinel1_grd_multi_acquisition_mosaic",
        "anchor_date": anchor_date,
        "anchor_role": str(anchor_role),
        "source_packages": [str(path) for path in paths],
        "source_acquisitions": list(source_acquisitions),
        "valid_coverage_percent": coverage,
        "minimum_valid_coverage_percent": float(minimum_valid_coverage),
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "target_grid": {
            "crs": str(grid["crs"]),
            "transform": [float(value) for value in list(grid["transform"])[:6]],
            "width": int(grid["width"]),
            "height": int(grid["height"]),
            "resolution_m": float(grid["resolution_m"]),
        },
        "output_tif": str(output_tif),
    }
    if str(anchor_role).lower() == "sentinel2":
        metadata["anchor_sentinel2_date"] = anchor_date
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "status": "packaged",
        "output_tif": str(output_tif),
        "output_metadata": str(metadata_path),
        "valid_coverage_percent": coverage,
        "source_package_count": len(paths),
        "source_packages": [str(path) for path in paths],
        "package_verified": True,
    }


def _s1_package_valid_coverage_percent(path: str | Path) -> float:
    """Measure the percent of target-grid pixels where both VV and VH are valid."""
    raster_path = Path(path).expanduser().resolve()
    with rasterio.open(raster_path) as src:
        if src.count < 2 or src.width <= 0 or src.height <= 0:
            return 0.0
        nodata = src.nodata if src.nodata is not None else 0
        valid_count = 0
        total = int(src.width) * int(src.height)
        for _, window in src.block_windows(1):
            vv = src.read(1, window=window)
            vh = src.read(2, window=window)
            valid = (
                np.isfinite(vv)
                & np.isfinite(vh)
                & (vv != nodata)
                & (vh != nodata)
            )
            valid_count += int(valid.sum())
    return 100.0 * float(valid_count) / float(total) if total else 0.0


def _get_s1_standalone_coverage_mosaic(
    bbox: BBox,
    target_date: DateValue,
    *,
    selection: dict[str, Any],
    target_grid: dict[str, Any],
    minimum_packaged_coverage: float,
    output_dir: str,
    threads: int,
    overwrite: bool,
    dry_run: bool,
    verbose: bool,
    cleanup_sources: bool,
    limit: int,
) -> dict[str, Any]:
    """Materialize a standalone multi-acquisition S1 selection on one grid."""
    normalized_target = _normalize_date(target_date)
    grid = normalize_target_grid(target_grid)
    acquisitions = list(selection.get("acquisitions") or [])
    if not acquisitions:
        raise RuntimeError("Sentinel-1 standalone selection contains no acquisitions.")

    by_date: dict[str, list[str]] = {}
    for acquisition in acquisitions:
        date_value = str(acquisition["date"])
        by_date.setdefault(date_value, [])
        for item_id in acquisition.get("selected_item_ids", []):
            item_id = str(item_id)
            if item_id and item_id not in by_date[date_value]:
                by_date[date_value].append(item_id)

    # A dry run still performs the catalogue/selection logic, but it does not
    # attempt to create a physical final mosaic. Query all selected IDs across
    # their source-date range in one manifest-only request.
    if dry_run:
        all_ids = [
            item_id
            for acquisition in acquisitions
            for item_id in acquisition.get("selected_item_ids", [])
            if item_id
        ]
        result = _run_download(
            label="Sentinel-1 GRD smart standalone dry run",
            bbox=bbox,
            date=str(selection["selected_date"]),
            collection=SENTINEL_1_MISSIONS["GRD"],
            assets=["VV", "VH"],
            output_dir=output_dir,
            clip=True,
            package=True,
            threads=int(threads),
            overwrite=overwrite,
            dry_run=True,
            verbose=verbose,
            selected_item_ids=list(dict.fromkeys(str(v) for v in all_ids)),
            sentinel1_target_grid=grid,
            source_start_date=min(by_date),
            source_end_date=max(by_date),
            cleanup_sentinel1_sources=False,
            sentinel1_minimum_valid_coverage_percent=None,
        )
        result["sentinel1_coverage_selection"] = selection
        result["requested_sentinel1_date"] = normalized_target
        result["selected_sentinel1_date"] = str(selection["selected_date"])
        result["selected_sentinel1_dates"] = list(selection["selected_dates"])
        result["selected_sentinel1_item_ids"] = list(dict.fromkeys(str(v) for v in all_ids))
        result["sentinel1_package_tif"] = None
        result["sentinel1_target_grid_fingerprint"] = target_grid_fingerprint(grid)
        return result

    package_paths: list[Path] = []
    component_results: list[dict[str, Any]] = []
    raw_source_dirs: list[Path] = []

    # Preserve selector priority: it determines first-valid-pixel precedence if
    # the final mosaic has overlapping acquisitions.
    ordered_dates = []
    for acquisition in acquisitions:
        value = str(acquisition["date"])
        if value not in ordered_dates:
            ordered_dates.append(value)

    for acquisition_date in ordered_dates:
        result = get_s1(
            bbox,
            acquisition_date,
            mission="GRD",
            assets=["VV", "VH"],
            package=True,
            output_dir=output_dir,
            clip=True,
            threads=int(threads),
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            target_grid=grid,
            selected_item_ids=by_date[acquisition_date],
            smart_coverage_selection=False,
            cleanup_sources=False,
            minimum_valid_coverage_percent=None,
            limit=int(limit),
        )
        failed = int(result.get("package_counts", {}).get("failed_packages", 0) or 0)
        failed_dates = int(result.get("package_counts", {}).get("failed_dates", 0) or 0)
        if failed or failed_dates:
            raise RuntimeError(
                f"Sentinel-1 partial packaging failed for {acquisition_date}: "
                f"{result.get('package_results', [])}"
            )
        package_path = _sentinel1_package_tif_from_result(result)
        if package_path is None or not package_path.is_file():
            raise RuntimeError(
                f"Sentinel-1 partial package missing for {acquisition_date}."
            )
        package_paths.append(package_path)
        component_results.append(result)
        for date_result in result.get("package_results", []):
            for package_result in date_result.get("packages", []):
                for value in package_result.get("source_product_dirs", []) or []:
                    path = Path(str(value))
                    if path not in raw_source_dirs:
                        raw_source_dirs.append(path)

    if not package_paths:
        raise RuntimeError("No Sentinel-1 component package was produced.")

    if len(package_paths) == 1:
        final_tif = package_paths[0].resolve()
        coverage = _s1_package_valid_coverage_percent(final_tif)
        if coverage + 1e-9 < float(minimum_packaged_coverage):
            raise RuntimeError(
                "The selected Sentinel-1 package covers only "
                f"{coverage:.2f}% of the target grid; required at least "
                f"{float(minimum_packaged_coverage):.2f}%."
            )
        final_package = {
            "status": "packaged",
            "output_tif": str(final_tif),
            "valid_coverage_percent": coverage,
            "source_package_count": 1,
            "source_packages": [str(final_tif)],
            "package_verified": True,
        }
    else:
        final_package = _mosaic_s1_package_stacks(
            package_paths,
            target_grid=grid,
            anchor_date=str(selection["selected_date"]),
            source_acquisitions=acquisitions,
            anchor_role="selected_sentinel1_date",
            output_dir=output_dir,
            minimum_valid_coverage=float(minimum_packaged_coverage),
            overwrite=overwrite,
        )
        final_tif = Path(final_package["output_tif"]).resolve()
        coverage = float(final_package["valid_coverage_percent"])

    empty_date_cleanup = None
    if cleanup_sources:
        if not final_tif.is_file():
            raise RuntimeError("Final Sentinel-1 package is missing; sources retained.")
        with stage("source_cleanup", mission="S1"):
            for path in raw_source_dirs:
                try:
                    if path.exists():
                        shutil.rmtree(path)
                except OSError:
                    pass
            if len(package_paths) > 1:
                for path in package_paths:
                    if path.resolve() == final_tif:
                        continue
                    try:
                        parent = path.parent
                        if parent.exists():
                            shutil.rmtree(parent)
                    except OSError:
                        pass
            empty_date_cleanup = cleanup_empty_sentinel1_dates(
                Path(output_dir).parent / "packages" / "sentinel-1",
                dates=list(by_date),
                protected_dates=[final_tif.parent.parent.name],
                dry_run=False,
            )

    selected_ids = [
        str(item_id)
        for acquisition in acquisitions
        for item_id in acquisition.get("selected_item_ids", [])
        if item_id
    ]
    return {
        "status": "packaged",
        "requested_sentinel1_date": normalized_target,
        "selected_sentinel1_date": str(selection["selected_date"]),
        "selected_sentinel1_dates": list(selection["selected_dates"]),
        "sentinel1_date_delta_days": int(selection.get("delta_days") or 0),
        "selected_sentinel1_item_ids": selected_ids,
        "sentinel1_coverage_selection": selection,
        "sentinel1_aoi_union_coverage_percent": float(selection["coverage_percent"]),
        "sentinel1_package_tif": str(final_tif),
        "sentinel1_target_grid_fingerprint": target_grid_fingerprint(grid),
        "valid_coverage_percent": coverage,
        "minimum_packaged_coverage_percent": float(minimum_packaged_coverage),
        "component_download_results": component_results,
        "sentinel1_empty_date_cleanup": empty_date_cleanup,
        "final_package": final_package,
        "package_counts": {
            "dates": 1,
            "packages": 1,
            "failed_dates": 0,
            "failed_packages": 0,
        },
    }

def get_s1_coverage_mosaic_for_s2(
    bbox: BBox,
    s2_date: DateValue,
    *,
    s2_stack: str | Path,
    search_days: int,
    coverage_target: float,
    minimum_packaged_coverage: float,
    output_dir: str,
    threads: int,
    overwrite: bool,
    verbose: bool,
    limit: int,
) -> dict[str, Any]:
    reference_stack = Path(s2_stack).expanduser().resolve()
    target_grid = _target_grid_from_raster(reference_stack)
    with stage("s1_selection"):
        selection = _select_s1_acquisition_set_near_date(
            bbox,
            s2_date,
            target_grid=target_grid,
            search_days=int(search_days),
            coverage_target=float(coverage_target),
            limit=int(limit),
            verbose=verbose,
        )

    by_date: dict[str, list[str]] = {}
    for acquisition in selection["acquisitions"]:
        by_date.setdefault(str(acquisition["date"]), [])
        for item_id in acquisition["selected_item_ids"]:
            if item_id not in by_date[str(acquisition["date"])]:
                by_date[str(acquisition["date"])].append(item_id)

    package_paths: list[Path] = []
    component_results: list[dict[str, Any]] = []
    raw_source_dirs: list[Path] = []
    for acquisition_date in sorted(
        by_date,
        key=lambda value: (
            abs((date_type.fromisoformat(value) - date_type.fromisoformat(_normalize_date(s2_date))).days),
            value,
        ),
    ):
        result = get_s1(
            bbox,
            acquisition_date,
            mission="GRD",
            assets=["VV", "VH"],
            package=True,
            output_dir=output_dir,
            clip=True,
            threads=int(threads),
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            target_grid=target_grid,
            selected_item_ids=by_date[acquisition_date],
            smart_coverage_selection=False,
            cleanup_sources=False,
            minimum_valid_coverage_percent=None,
            limit=int(limit),
        )
        failed = int(result.get("package_counts", {}).get("failed_packages", 0) or 0)
        if failed:
            raise RuntimeError(
                f"Sentinel-1 partial packaging failed for {acquisition_date}: "
                f"{result.get('package_results', [])}"
            )
        package_path = _sentinel1_package_tif_from_result(result)
        if package_path is None or not package_path.is_file():
            raise RuntimeError(
                f"Sentinel-1 partial package missing for {acquisition_date}."
            )
        package_paths.append(package_path)
        component_results.append(result)
        for date_result in result.get("package_results", []):
            for package in date_result.get("packages", []):
                for value in package.get("source_product_dirs", []) or []:
                    path = Path(str(value))
                    if path not in raw_source_dirs:
                        raw_source_dirs.append(path)

    primary_date = str(selection["selected_date"])
    final_package = _mosaic_s1_package_stacks(
        package_paths,
        target_grid=target_grid,
        anchor_date=_normalize_date(s2_date),
        source_acquisitions=selection["acquisitions"],
        output_dir=output_dir,
        minimum_valid_coverage=float(minimum_packaged_coverage),
        overwrite=overwrite,
    )
    final_tif = Path(final_package["output_tif"]).resolve()

    # Cleanup only after the final multi-acquisition package is verified.
    if not final_tif.is_file():
        raise RuntimeError("Final Sentinel-1 package is missing; sources retained.")
    with stage("source_cleanup", mission="S1"):
        for path in raw_source_dirs:
            try:
                if path.exists():
                    shutil.rmtree(path)
            except OSError:
                pass
        for path in package_paths:
            if path.resolve() == final_tif:
                continue
            try:
                parent = path.parent
                if parent.exists():
                    shutil.rmtree(parent)
            except OSError:
                pass
        empty_date_cleanup = cleanup_empty_sentinel1_dates(
            Path(output_dir).parent / "packages" / "sentinel-1",
            dates=list(by_date),
            protected_dates=[final_tif.parent.parent.name],
            dry_run=False,
        )

    return {
        "status": "packaged",
        "selected_sentinel1_date": primary_date,
        "selected_sentinel1_dates": list(selection["selected_dates"]),
        "sentinel1_date_delta_days": int(selection["delta_days"]),
        "selected_sentinel1_item_ids": [
            item_id
            for acquisition in selection["acquisitions"]
            for item_id in acquisition["selected_item_ids"]
        ],
        "sentinel1_coverage_selection": selection,
        "sentinel1_package_tif": str(final_tif),
        "pixel_grid_alignment_verified": True,
        "shared_target_grid_fingerprint": target_grid_fingerprint(target_grid),
        "valid_coverage_percent": final_package["valid_coverage_percent"],
        "component_download_results": component_results,
        "sentinel1_empty_date_cleanup": empty_date_cleanup,
    }

@profiled("get_all")
def get_all(
    bbox: BBox,
    date: DateValue,
    *,
    s1_mission: str = "GRD",
    s1_assets: AssetInput = None,
    s2_mission: str = "COMBINED",
    s2_assets: AssetInput = None,
    package: bool | None = None,
    output_dir: str = "output/downloads",
    clip: bool = True,
    threads: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
    s2_search_days: int = 30,
    s2_max_cloud_cover: float | None = 20.0,
    s2_cloud_probability_threshold: float = 40.0,
    s2_cloud_detail_candidates: int = 5,
    s1_search_days: int = 12,
    s3_search_days: int = 5,
    s3_max_cloud_cover: float | None = 20.0,
    s3_cloud_detail_candidates: int = 5,
    coverage_target: float = 98.0,
    s1_coverage_target: float = 95.0,
    s3_coverage_target: float | None = None,
    minimum_packaged_coverage: float = 95.0,
    target_resolution_m: float = 10.0,
    allow_s2_multi_date_mosaic: bool = True,
    limit: int = 100,
) -> dict[str, Any]:
    """Build one spatially aligned S1/S2/S3 acquisition set.

    Sentinel-2 COMBINED is the temporal and pixel-grid anchor. A cloud-aware
    S2 source data near ``date`` is selected first. Large AOIs may use the
    minimum set of neighbouring ground-track dates needed to cover the bbox.
    Sentinel-1 GRD and Sentinel-3 OLCI L1 are then selected near the representative
    S2 anchor date and packaged on the exact final S2 grid.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    workers = int(threads)
    if workers < 1:
        raise ValueError("threads must be at least 1.")
    if float(target_resolution_m) <= 0.0:
        raise ValueError("target_resolution_m must be positive.")
    if not 0.0 < float(s1_coverage_target) <= 100.0:
        raise ValueError("s1_coverage_target must be in (0, 100].")
    resolved_s3_coverage_target = (
        float(coverage_target)
        if s3_coverage_target is None
        else float(s3_coverage_target)
    )
    if not 0.0 < resolved_s3_coverage_target <= 100.0:
        raise ValueError("s3_coverage_target must be in (0, 100].")
    if not clip:
        raise ValueError("get_ALL requires clip=True for cross-sensor alignment.")
    if package is False:
        raise ValueError("get_ALL requires packaging; use package=None or package=True.")
    if dry_run:
        raise ValueError(
            "get_ALL currently requires dry_run=False because Sentinel-1 and "
            "Sentinel-3 are verified against the real packaged Sentinel-2 stack."
        )
    if str(s1_mission).strip().upper() != "GRD":
        raise ValueError("get_ALL uses Sentinel-1 GRD only.")
    normalized_s1_assets = _normalize_assets(s1_assets)
    if normalized_s1_assets is not None and set(normalized_s1_assets) != {"VV", "VH"}:
        raise ValueError("get_ALL uses Sentinel-1 VV and VH only.")
    if str(s2_mission).strip().upper() not in {"COMBINED", "VIRTUAL"}:
        raise ValueError("get_ALL uses Sentinel-2 COMBINED only.")
    if _normalize_assets(s2_assets) is not None:
        raise ValueError("get_ALL uses the full Sentinel-2 COMBINED package; s2_assets must be None.")

    # Lazy import avoids a module-import cycle: event_dataset itself imports
    # notebook_api for the EMSR download functions.
    from stac.event_dataset import select_sentinel2_near_date

    results: dict[str, Any] = {
        "status": "running",
        "requested_date": normalized_date,
        "bbox_epsg4326": normalized_bbox,
        "anchor_mission": "Sentinel-2 COMBINED",
    }

    print("\n" + "=" * 72)
    print("1/3 Selecting and downloading Sentinel-2 anchor")
    print("=" * 72)
    try:
        with stage("get_all_s2_selection"):
            s2_selection = select_sentinel2_near_date(
                normalized_bbox,
                normalized_date,
                search_days=int(s2_search_days),
                max_cloud_cover=s2_max_cloud_cover,
                cloud_probability_threshold=float(s2_cloud_probability_threshold),
                cloud_detail_candidates=int(s2_cloud_detail_candidates),
                coverage_target=float(coverage_target),
            )
        selected_s2_date = str(s2_selection["selected_date"])
        selected_s2_dates = [
            str(value)
            for value in s2_selection.get("selected_dates", [selected_s2_date])
        ]
        acquisitions = list(s2_selection.get("acquisitions") or [])
        if not acquisitions:
            selected_ids = [
                str(value)
                for value in s2_selection.get("selected_l2a_item_ids", [])
                if value
            ]
            acquisitions = [
                {
                    "priority": 0,
                    "date": selected_s2_date,
                    "delta_days": int(s2_selection.get("delta_days") or 0),
                    "selected_l2a_item_ids": selected_ids,
                    "selected_tile_count": len(selected_ids),
                    "weighted_cloud_fraction": s2_selection.get(
                        "weighted_cloud_fraction"
                    ),
                }
            ]
        if any(not row.get("selected_l2a_item_ids") for row in acquisitions):
            raise RuntimeError(
                "Sentinel-2 selector returned an acquisition without L2A item IDs."
            )

        if len(acquisitions) > 1 and not bool(allow_s2_multi_date_mosaic):
            raise RuntimeError(
                "No single Sentinel-2 acquisition covered the requested AOI. "
                "Set allow_s2_multi_date_mosaic=True to combine complementary "
                "nearby Sentinel-2 ground tracks."
            )

        shared_grid = build_target_grid(
            normalized_bbox,
            resolution_m=float(target_resolution_m),
        )
        if verbose:
            print("\nSentinel-2 anchor selection")
            print("---------------------------")
            print(f"Requested date:      {normalized_date}")
            print(
                "Selected S2 date(s): "
                + ", ".join(selected_s2_dates)
            )
            print(f"Primary S2 date:     {selected_s2_date}")
            print(f"Acquisition count:   {len(acquisitions)}")
            print(
                f"Selected S2 tiles:   "
                f"{sum(len(row.get('selected_l2a_item_ids', [])) for row in acquisitions)}"
            )
            print(
                f"AOI union coverage:  "
                f"{float(s2_selection['coverage_percent']):.2f}%"
            )
            cloud = s2_selection.get("weighted_cloud_fraction")
            print(
                "AOI cloudy pixels:   "
                + (
                    f"{float(cloud):.2f}%"
                    if isinstance(cloud, (int, float))
                    else "unknown"
                )
            )
            if len(acquisitions) > 1:
                print(
                    "Coverage mode:       complementary nearby S2 acquisition "
                    "dates/orbits mosaicked on one grid"
                )

        selected_l2a_ids = [
            str(item_id)
            for acquisition in acquisitions
            for item_id in acquisition.get("selected_l2a_item_ids", [])
            if item_id
        ]
        # Preserve selector priority while removing accidental duplicate IDs.
        selected_l2a_ids = list(dict.fromkeys(selected_l2a_ids))
        source_start_date = min(selected_s2_dates)
        source_end_date = max(selected_s2_dates)

        if verbose and len(acquisitions) > 1:
            print(
                "\nDownloading the selected complementary S2 acquisitions "
                "as one cross-date source set."
            )
            print(
                f"Source search range:  {source_start_date} -> {source_end_date}"
            )

        # One COMBINED request downloads exactly the selected L2A items across
        # the selected date range, finds same-date/same-tile L1C B10 products,
        # and writes one blockwise AOI mosaic. This avoids creating several
        # full-size partial packages before mosaicking them again.
        with stage("get_all_s2_acquisition"):
            s2_result = get_s2(
                normalized_bbox,
                selected_s2_date,
                mission="COMBINED",
            assets=None,
            package=True,
            output_dir=output_dir,
            clip=True,
            threads=workers,
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            preferred_l2a_item_ids=selected_l2a_ids,
            single_largest_item=False,
            target_grid=shared_grid,
            source_start_date=source_start_date,
            source_end_date=source_end_date,
            package_date=selected_s2_date,
        )
        _assert_sentinel2_package_complete(s2_result)
        s2_tif = _single_package_tif_from_result(
            s2_result,
            label="Sentinel-2 COMBINED cross-date anchor",
        )
        if s2_tif is None:
            raise RuntimeError("Sentinel-2 anchor mosaic was not produced.")
        s2_tif = s2_tif.resolve()
        if not s2_tif.is_file():
            raise RuntimeError("Sentinel-2 anchor mosaic was not produced.")

        shared_grid = _target_grid_from_raster(s2_tif)
        s2_result["get_all_selection"] = s2_selection
        s2_result["get_all_anchor_tif"] = str(s2_tif)
        s2_result["get_all_component_tifs"] = [str(s2_tif)]
        s2_result["get_all_source_dates"] = selected_s2_dates
        results["sentinel_2"] = {"status": "success", "result": s2_result}
        results["sentinel2_selection"] = s2_selection
        results["sentinel2_reference_stack"] = str(s2_tif)
        results["selected_sentinel2_date"] = selected_s2_date
        results["selected_sentinel2_dates"] = selected_s2_dates
        # Explicit alias used by downstream dataset manifests: these are the
        # actual acquisition dates contributing pixels to the final S2 anchor,
        # not merely alternative candidate dates.
        results["selected_sentinel2_source_dates"] = selected_s2_dates
        results["shared_target_grid_fingerprint"] = target_grid_fingerprint(
            shared_grid
        )
    except Exception as exc:
        results["sentinel_2"] = {"status": "failed", "error": str(exc)}
        results["sentinel_1"] = {
            "status": "skipped",
            "error": "Sentinel-1 pairing requires a successful Sentinel-2 anchor.",
        }
        results["sentinel_3"] = {
            "status": "skipped",
            "error": "Sentinel-3 alignment requires a successful Sentinel-2 anchor.",
        }
        results["status"] = "failed"
        print(f"Sentinel-2 anchor failed: {exc}")
        return results

    print("\n" + "=" * 72)
    print("2/3 Selecting closest Sentinel-1 and aligning to Sentinel-2")
    print("=" * 72)
    try:
        with stage("get_all_s1_acquisition"):
            s1_result = get_s1_coverage_mosaic_for_s2(
                normalized_bbox,
                selected_s2_date,
            s2_stack=s2_tif,
            search_days=int(s1_search_days),
            coverage_target=float(s1_coverage_target),
            minimum_packaged_coverage=float(minimum_packaged_coverage),
            output_dir=output_dir,
            threads=workers,
            overwrite=overwrite,
            verbose=verbose,
            limit=int(limit),
        )
        results["sentinel_1"] = {"status": "success", "result": s1_result}
    except Exception as exc:
        results["sentinel_1"] = {"status": "failed", "error": str(exc)}
        print(f"Sentinel-1 pairing failed: {exc}")

    print("\n" + "=" * 72)
    print("3/3 Selecting closest Sentinel-3 OLCI and aligning to Sentinel-2")
    print("=" * 72)
    try:
        with stage("get_all_s3_acquisition"):
            s3_result = get_s3(
                normalized_bbox,
                selected_s2_date,
            package=True,
            output_dir=output_dir,
            clip=True,
            threads=workers,
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            search_days=int(s3_search_days),
            coverage_target=resolved_s3_coverage_target,
            max_cloud_cover=s3_max_cloud_cover,
            cloud_detail_candidates=int(s3_cloud_detail_candidates),
            minimum_packaged_coverage=float(minimum_packaged_coverage),
            target_grid=shared_grid,
            limit=int(limit),
        )
        results["sentinel_3"] = {"status": "success", "result": s3_result}
    except Exception as exc:
        results["sentinel_3"] = {"status": "failed", "error": str(exc)}
        print(f"Sentinel-3 pairing failed: {exc}")

    mission_statuses = [
        results.get("sentinel_1", {}).get("status"),
        results.get("sentinel_2", {}).get("status"),
        results.get("sentinel_3", {}).get("status"),
    ]
    results["status"] = "success" if all(value == "success" for value in mission_statuses) else "partial"

    if results["status"] == "success":
        s1_tif = Path(str(results["sentinel_1"]["result"]["sentinel1_package_tif"]))
        s3_tif = Path(str(results["sentinel_3"]["result"]["sentinel3_package_tif"]))
        with stage("cross_sensor_validation"):
            cross_sensor = _cross_sensor_alignment_and_coverage(
                s2_tif,
                s1_tif,
                s3_tif,
            )
        results["cross_sensor"] = cross_sensor
    else:
        cross_sensor = None

    print("\nThree-mission result")
    print("--------------------")
    print(f"Requested date:  {normalized_date}")
    print(f"S2 anchor:       {selected_s2_date}")
    print("S2 source dates: " + ", ".join(selected_s2_dates))
    if results.get("sentinel_1", {}).get("status") == "success":
        s1r = results["sentinel_1"]["result"]
        s1_dates = list(s1r.get("selected_sentinel1_dates") or [])
        if s1_dates:
            print("S1 source dates: " + ", ".join(str(value) for value in s1_dates))
        else:
            print(
                f"S1 selected:     {s1r.get('selected_sentinel1_date')} "
                f"({int(s1r.get('sentinel1_date_delta_days') or 0):+d} day(s) from S2)"
            )
    else:
        print("S1 selected:     FAILED")
        s1_error = results.get("sentinel_1", {}).get("error")
        if s1_error:
            print(f"S1 error:        {s1_error}")
    if results.get("sentinel_3", {}).get("status") == "success":
        s3r = results["sentinel_3"]["result"]
        print(
            f"S3 selected:     {s3r.get('selected_sentinel3_date')} "
            f"({int(s3r.get('sentinel3_date_delta_days') or 0):+d} day(s) from S2)"
        )
    else:
        print("S3 selected:     FAILED")
        s3_error = results.get("sentinel_3", {}).get("error")
        if s3_error:
            print(f"S3 error:        {s3_error}")
    if cross_sensor is not None:
        print(f"Exact grid match: {cross_sensor['exact_grid_match']}")
        print(
            "Common valid AOI: "
            f"{cross_sensor['common_valid_coverage_percent']:.2f}%"
        )
        print(
            "Grid:             "
            f"{cross_sensor['width']}x{cross_sensor['height']} @ "
            f"{cross_sensor['resolution_m']:.3f} m | {cross_sensor['crs']}"
        )

    return results

def get_ALL(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility alias for the lead-requested get_ALL(...) spelling."""
    return get_all(*args, **kwargs)


__all__ = [
    "DEFAULT_SENTINEL2_INDICES",
    "SENTINEL2_INDEX_PREVIEW_COLORMAPS",
    "SENTINEL2_SCL_CLASSES",
    "DEFAULT_SENTINEL2_CHANGE_THRESHOLDS",
    "SENTINEL2_INTERPRETED_CHANGE_CLASSES",
    "DEFAULT_SENTINEL2_INTERPRETATION_THRESHOLDS",
    "INDEX_METADATA",
    "find_sentinel2_stack",
    "display_sentinel2_indices",
    "calculate_sentinel2_indices",
    "create_sentinel2_indices",
    "create_event_sentinel2_indices",
    "list_event_sentinel2_dates",
    "find_sentinel2_stacks",
    "display_sentinel2_comparison",
    "compare_sentinel2_dates",
    "compare_event_sentinel2_dates",
    "search_available_dates",
    "check_downloaded",
    "select_sentinel1_items_for_date",
    "get_s1",
    "get_s1_for_s2",
    "get_s2",
    "get_s3",
    "get_all",
    "get_ALL",
    "SENTINEL_1_MISSIONS",
    "SENTINEL_2_MISSIONS",
    "SENTINEL_3_PRODUCTS",
]
