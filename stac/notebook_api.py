from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import rasterio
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
    """Extract a canonical Sentinel-2 band name from a TIFF description."""
    if not value:
        return None

    text = str(value).upper().replace("BAND", "B")
    matches = re.findall(r"(?<![A-Z0-9])B(?:0?[1-9]|1[0-2]|8A)(?![A-Z0-9])", text)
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
    Resolve the Sentinel-2 package directory only.

    Supported layouts include:

        notebook/
        ├── output/
        │   └── downloads/
        └── packages/
            └── sentinel-2/

    The raw ``output/downloads`` directory is never searched for spectral-index
    input TIFFs. It is used only to derive the sibling package directory.
    """
    supplied = Path(root_dir).resolve()
    cwd = Path.cwd().resolve()
    project_root = Path(__file__).resolve().parent.parent

    candidates: list[Path] = []

    # The caller may pass packages/sentinel-2 directly.
    if (
        supplied.name.lower() in {"sentinel-2", "sentinel_2"}
        and supplied.parent.name.lower() == "packages"
    ):
        candidates.append(supplied)

    # The caller may pass the packages directory itself.
    if supplied.name.lower() == "packages":
        candidates.extend([
            supplied / "sentinel-2",
            supplied / "sentinel_2",
        ])

    # Existing notebook call: root_dir="output/downloads".
    if (
        supplied.name.lower() == "downloads"
        and supplied.parent.name.lower() == "output"
    ):
        notebook_root = supplied.parent.parent
        candidates.extend([
            notebook_root / "packages" / "sentinel-2",
            notebook_root / "packages" / "sentinel_2",
        ])

    # Common execution locations.
    candidates.extend([
        cwd / "packages" / "sentinel-2",
        cwd / "packages" / "sentinel_2",
        cwd / "notebook" / "packages" / "sentinel-2",
        cwd / "notebook" / "packages" / "sentinel_2",
        project_root / "notebook" / "packages" / "sentinel-2",
        project_root / "notebook" / "packages" / "sentinel_2",
    ])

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
        "Expected a directory such as:\n"
        "  notebook/packages/sentinel-2\n\n"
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

    Only ``packages/sentinel-2`` is searched. Raw files under
    ``output/downloads`` are never inspected.

    ``root_dir`` is retained for compatibility with the notebook. When it is
    ``output/downloads``, the function derives the sibling directory
    ``packages/sentinel-2`` automatically.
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


def calculate_sentinel2_indices(
    input_tif: str | Path,
    *,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    output_tif: str | Path | None = None,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
) -> dict[str, object]:
    """
    Calculate Sentinel-2 spectral indices and save them as a multiband GeoTIFF.

    Parameters
    ----------
    input_tif:
        Packaged multiband Sentinel-2 GeoTIFF with band descriptions.
    indices:
        Any subset of DEFAULT_SENTINEL2_INDICES.
    output_tif:
        Destination path. By default, `<source>_spectral_indices.tif`.
    reflectance_scale:
        `"auto"` uses 10,000 for integer-like Sentinel-2 reflectance and 1 for
        already-normalized reflectance. A numeric scale can be supplied explicitly.
    nodata:
        Output nodata value.
    """
    input_path = Path(input_tif)
    if not input_path.is_file():
        raise FileNotFoundError(f"Sentinel-2 TIFF not found: {input_path}")

    requested = []
    for name in indices:
        canonical = str(name).strip()
        if canonical.lower() == "cirededge":
            canonical = "CIrededge"
        else:
            canonical = canonical.upper()
        if canonical not in INDEX_METADATA:
            valid_names = ", ".join(DEFAULT_SENTINEL2_INDICES)
            raise ValueError(f"Unsupported index '{name}'. Valid values: {valid_names}")
        if canonical not in requested:
            requested.append(canonical)

    required_bands = sorted({
        band
        for index_name in requested
        for band in INDEX_METADATA[index_name]["bands"]
    })

    output_path = Path(output_tif) if output_tif else input_path.with_name(
        f"{input_path.stem}_spectral_indices.tif"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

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
            sample_max = max(
                float(np.nanpercentile(np.abs(values[mask]), 99))
                for band_name, values in raw.items()
                if np.any(mask := valid_masks[band_name])
            )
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
            # NDVI: general vegetation health and density.
            if index_name == "NDVI":
                calculated[index_name] = _safe_ratio(
                    B08 - B04, B08 + B04, valid_for("B08", "B04"), nodata=nodata
                )

            # NDWI: open water, flood, and wetland detection.
            elif index_name == "NDWI":
                calculated[index_name] = _safe_ratio(
                    B03 - B08, B03 + B08, valid_for("B03", "B08"), nodata=nodata
                )

            # MNDWI: open water with improved suppression of built-up areas and soil.
            elif index_name == "MNDWI":
                calculated[index_name] = _safe_ratio(
                    B03 - B11, B03 + B11, valid_for("B03", "B11"), nodata=nodata
                )

            # NDMI: vegetation water content, drought, and water stress.
            elif index_name == "NDMI":
                calculated[index_name] = _safe_ratio(
                    B08 - B11, B08 + B11, valid_for("B08", "B11"), nodata=nodata
                )

            # BSI: exposed and sparsely vegetated soil.
            elif index_name == "BSI":
                numerator = (B11 + B04) - (B08 + B02)
                denominator = (B11 + B04) + (B08 + B02)
                calculated[index_name] = _safe_ratio(
                    numerator,
                    denominator,
                    valid_for("B11", "B04", "B08", "B02"),
                    nodata=nodata,
                )

            # EVI: vegetation index with atmospheric and soil-background correction.
            elif index_name == "EVI":
                calculated[index_name] = _safe_ratio(
                    2.5 * (B08 - B04),
                    B08 + 6.0 * B04 - 7.5 * B02 + 1.0,
                    valid_for("B08", "B04", "B02"),
                    nodata=nodata,
                )

            # EVI2: two-band EVI alternative that does not require blue reflectance.
            elif index_name == "EVI2":
                calculated[index_name] = _safe_ratio(
                    2.5 * (B08 - B04),
                    B08 + 2.4 * B04 + 1.0,
                    valid_for("B08", "B04"),
                    nodata=nodata,
                )

            # NBR: burned-area mapping, burn severity, and recovery.
            elif index_name == "NBR":
                calculated[index_name] = _safe_ratio(
                    B08 - B12, B08 + B12, valid_for("B08", "B12"), nodata=nodata
                )

            # NDRE: chlorophyll and nitrogen status in higher-biomass vegetation.
            elif index_name == "NDRE":
                calculated[index_name] = _safe_ratio(
                    B08 - B05, B08 + B05, valid_for("B08", "B05"), nodata=nodata
                )

            # SAVI: sparse vegetation where exposed soil affects NDVI.
            elif index_name == "SAVI":
                calculated[index_name] = _safe_ratio(
                    1.5 * (B08 - B04),
                    B08 + B04 + 0.5,
                    valid_for("B08", "B04"),
                    nodata=nodata,
                )

            # MSAVI: self-adjusting vegetation index that minimizes soil influence.
            elif index_name == "MSAVI":
                valid = valid_for("B08", "B04")
                radicand = (2.0 * B08 + 1.0) ** 2 - 8.0 * (B08 - B04)
                usable = valid & np.isfinite(radicand) & (radicand >= 0)
                result = np.full(B08.shape, nodata, dtype=np.float32)
                result[usable] = 0.5 * (
                    2.0 * B08[usable] + 1.0 - np.sqrt(radicand[usable])
                )
                calculated[index_name] = result

            # GNDVI: chlorophyll and vegetation stress using the green band.
            elif index_name == "GNDVI":
                calculated[index_name] = _safe_ratio(
                    B08 - B03, B08 + B03, valid_for("B08", "B03"), nodata=nodata
                )

            # NDBI: built-up and urban-area detection.
            elif index_name == "NDBI":
                calculated[index_name] = _safe_ratio(
                    B11 - B08, B11 + B08, valid_for("B11", "B08"), nodata=nodata
                )

            # CIrededge: chlorophyll content and LAI assessment.
            elif index_name == "CIrededge":
                ratio = _safe_ratio(
                    B08, B05, valid_for("B08", "B05"), nodata=nodata
                )
                ratio[ratio != nodata] -= 1.0
                calculated[index_name] = ratio

            # BAI: burned areas and charcoal-signal enhancement.
            elif index_name == "BAI":
                denominator = (0.1 - B04) ** 2 + (0.06 - B08) ** 2
                calculated[index_name] = _safe_ratio(
                    np.ones(B04.shape, dtype=np.float32),
                    denominator,
                    valid_for("B04", "B08"),
                    nodata=nodata,
                )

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

        with rasterio.open(output_path, "w", **profile) as dst:
            for output_band_id, index_name in enumerate(requested, start=1):
                dst.write(calculated[index_name], output_band_id)
                dst.set_band_description(output_band_id, index_name)

            dst.update_tags(
                product="Sentinel-2 spectral indices",
                source_tif=str(input_path),
                reflectance_scale=str(scale),
                index_names=",".join(requested),
            )

    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "source_tif": str(input_path),
        "output_tif": str(output_path),
        "reflectance_scale": scale,
        "nodata": nodata,
        "bands": [
            {
                "id": output_band_id,
                "name": index_name,
                **INDEX_METADATA[index_name],
            }
            for output_band_id, index_name in enumerate(requested, start=1)
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Created indices TIFF: {output_path}")
    print(f"Created metadata JSON: {metadata_path}")
    print("\nOutput ID -> index")
    for item in metadata["bands"]:
        print(f"{item['id']:>2} -> {item['name']}: {item['use']}")

    return {
        "source_tif": input_path,
        "output_tif": output_path,
        "metadata_json": metadata_path,
        "id_to_index": {
            item["id"]: item["name"]
            for item in metadata["bands"]
        },
    }

def create_sentinel2_indices(
    root_dir: str | Path = "output/downloads",
    *,
    input_tif: str | Path | None = None,
    date_hint: str | None = None,
    indices: Sequence[str] = DEFAULT_SENTINEL2_INDICES,
    output_tif: str | Path | None = None,
    reflectance_scale: float | str = "auto",
    nodata: float = -9999.0,
) -> dict[str, object]:
    """
    Find a packaged Sentinel-2 stack under packages/sentinel-2 and calculate spectral indices.

    Parameters
    ----------
    root_dir:
        Compatibility path used to resolve the sibling packages/sentinel-2 directory.
    input_tif:
        Explicit packaged Sentinel-2 multiband TIFF. When omitted, the newest
        suitable stack under packages/sentinel-2 is selected, optionally using date_hint.
    date_hint:
        Preferred acquisition date in YYYY-MM-DD form when selecting a stack.
    indices:
        Any subset of DEFAULT_SENTINEL2_INDICES.
    output_tif:
        Optional destination path for the multiband indices GeoTIFF.
    reflectance_scale:
        "auto", 1, 10000, or another positive numeric scale.
    nodata:
        Nodata value written to the output GeoTIFF.
    """
    selected_tif = (
        Path(input_tif)
        if input_tif is not None
        else find_sentinel2_stack(root_dir, date_hint=date_hint)
    )

    return calculate_sentinel2_indices(
        selected_tif,
        indices=indices,
        output_tif=output_tif,
        reflectance_scale=reflectance_scale,
        nodata=nodata,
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
    "DEFAULT_SENTINEL2_INDICES",
    "INDEX_METADATA",
    "find_sentinel2_stack",
    "calculate_sentinel2_indices",
    "create_sentinel2_indices",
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
