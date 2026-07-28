from __future__ import annotations

from datetime import date

from stac.config import (
    SENTINEL_1_POLARIZATIONS,
    SENTINEL_2_VALID_ASSETS,
    SUPPORTED_COLLECTIONS,
    SENTINEL_3_OLCI_L1_BANDS,
    SENTINEL_3_OLCI_L2_ASSETS,
    SENTINEL_3_SLSTR_L1B_ASSETS,
    COLLECTION_ALIASES,
)


class ValidationError(ValueError):
    """Raised when user input is invalid."""


def validate_bbox(bbox: list[float]) -> None:
    """
    Validate bbox in EPSG:4326.

    Expected format:
        [min_lon, min_lat, max_lon, max_lat]
    """
    if len(bbox) != 4:
        raise ValidationError(
            "bbox must contain exactly 4 numbers: [min_lon, min_lat, max_lon, max_lat]."
        )

    min_lon, min_lat, max_lon, max_lat = bbox

    if not -180 <= min_lon <= 180:
        raise ValidationError("bbox min_lon must be between -180 and 180.")

    if not -180 <= max_lon <= 180:
        raise ValidationError("bbox max_lon must be between -180 and 180.")

    if not -90 <= min_lat <= 90:
        raise ValidationError("bbox min_lat must be between -90 and 90.")

    if not -90 <= max_lat <= 90:
        raise ValidationError("bbox max_lat must be between -90 and 90.")

    if min_lon >= max_lon:
        raise ValidationError("bbox min_lon must be smaller than max_lon.")

    if min_lat >= max_lat:
        raise ValidationError("bbox min_lat must be smaller than max_lat.")


def parse_date(value: str, field_name: str) -> date:
    """
    Parse a YYYY-MM-DD date.
    """
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} must be in YYYY-MM-DD format."
        ) from exc


def validate_date_range(start_date: str, end_date: str) -> None:
    """
    Validate start/end date order.
    """
    parsed_start_date = parse_date(start_date, "start_date")
    parsed_end_date = parse_date(end_date, "end_date")

    if parsed_start_date > parsed_end_date:
        raise ValidationError("start_date must be earlier than or equal to end_date.")


def validate_collections(collections: list[str]) -> None:
    """
    Validate requested STAC collections.
    """
    if not collections:
        raise ValidationError("At least one collection must be provided.")

    supported = set(SUPPORTED_COLLECTIONS.keys())

    unknown_collections = sorted(
        collection
        for collection in collections
        if collection not in supported
    )

    if unknown_collections:
        raise ValidationError(
            "Unsupported collection(s): "
            + ", ".join(unknown_collections)
            + ". Supported collections: "
            + ", ".join(sorted(supported))
            + "."
        )


def get_valid_assets_for_collections(collections: list[str]) -> set[str]:
    """
    Return all valid assets for the selected collections.
    """
    valid_assets: set[str] = set()

    for collection in collections:
        collection = collection.strip().lower()

        if collection.startswith("sentinel-1"):
            valid_assets.update(SENTINEL_1_POLARIZATIONS)

        elif collection.startswith("sentinel-2"):
            valid_assets.update(SENTINEL_2_VALID_ASSETS)

        elif collection.startswith("sentinel-3-olci-1-efr"):
            valid_assets.update(SENTINEL_3_OLCI_L1_BANDS)

        elif collection.startswith("sentinel-3-olci-2"):
            valid_assets.update(SENTINEL_3_OLCI_L2_ASSETS)

        elif collection.startswith("sentinel-3-sl-1-rbt"):
            valid_assets.update(SENTINEL_3_SLSTR_L1B_ASSETS)


    return valid_assets


def normalize_asset_name(asset: str) -> str:
    """
    Normalize asset names before validation.
    """
    return asset.strip().upper()


def validate_requested_assets(
    requested_assets: list[str] | None,
    collections: list[str],
) -> None:
    """
    Validate requested assets against selected collections.
    """
    if not requested_assets:
        return

    # Special keywords that bypass name validation.
    _BYPASS = {"ALL", "10M", "20M", "60M"}
    if any(a.strip().upper() in _BYPASS for a in requested_assets):
        return

    valid_assets = get_valid_assets_for_collections(collections)

    normalized_requested_assets = [
        normalize_asset_name(asset)
        for asset in requested_assets
        if asset.strip()
    ]

    unknown_assets = sorted(
        asset
        for asset in normalized_requested_assets
        if asset not in valid_assets
    )

    if unknown_assets:
        raise ValidationError(
            "Unsupported requested asset(s): "
            + ", ".join(unknown_assets)
            + ". Valid assets for the selected collections: "
            + ", ".join(sorted(valid_assets))
            + "."
        )


def validate_availability_request(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    requested_assets: list[str] | None = None,
) -> None:
    """
    Validate the full availability request.
    """
    validate_bbox(bbox)
    validate_date_range(start_date, end_date)
    validate_collections(collections)
    validate_requested_assets(
        requested_assets=requested_assets,
        collections=collections,
    )

def normalize_collection_name(collection: str) -> str:
    """
    Normalize collection aliases to actual STAC collection IDs.
    """
    collection = collection.strip().lower()
    return COLLECTION_ALIASES.get(collection, collection)


def normalize_collection_names(collections: list[str]) -> list[str]:
    """
    Normalize all requested collection names.
    """
    return [
        normalize_collection_name(collection)
        for collection in collections
    ]