from __future__ import annotations

from typing import Any

from stac.config import (
    SENTINEL_1_POLARIZATIONS,
    SENTINEL_2_BANDS,
    SUPPORTED_COLLECTIONS,
    SENTINEL_2_PROCESSING_ASSETS,
    SENTINEL_2_VALID_ASSETS,
    SENTINEL_3_OLCI_L1_BANDS,
    SENTINEL_3_OLCI_L2_ASSETS,
    SENTINEL_3_SLSTR_L1B_ASSETS,
)


def get_collection_info(collection: str) -> dict[str, str]:
    """
    Return static metadata for a supported STAC collection.

    Example:
        sentinel-2-l1c -> Sentinel-2, L1C, spectral_band
    """
    return SUPPORTED_COLLECTIONS.get(
        collection,
        {
            "mission": "Unknown",
            "product": collection,
            "asset_type": "unknown",
        },
    )


def extract_date(datetime_value: str | None) -> str | None:
    """
    Extract YYYY-MM-DD from a STAC datetime string.

    Example:
        2026-03-03T09:20:31.025000Z -> 2026-03-03
    """
    if not datetime_value:
        return None

    return datetime_value[:10]


def normalize_asset_name(asset: str) -> str:
    """
    Normalize asset/band/channel names.

    Examples:
        b02 -> B02
        vv  -> VV
        b8a -> B8A
    """
    return asset.strip().upper()


def normalize_requested_assets(
    requested_assets: list[str] | None,
) -> list[str]:
    """
    Normalize user-requested assets.
    """
    if not requested_assets:
        return []

    normalized = [
        normalize_asset_name(asset)
        for asset in requested_assets
        if asset.strip()
    ]

    return sorted(set(normalized))


def split_requested_assets_by_type(
    collection: str,
    requested_assets: list[str] | None,
) -> dict[str, list[str]]:
    """
    Split requested assets into:

    - catalogue assets:
        Real STAC/product assets such as B04, B08, VV, VH.

    - processing assets:
        Processing-time assets such as DATAMASK.

    DATAMASK should not be checked against STAC item assets.
    It is treated as available through Sentinel Hub processing for Sentinel-2.
    """
    normalized_requested_assets = normalize_requested_assets(requested_assets)

    catalogue_assets: list[str] = []
    processing_assets: list[str] = []

    for asset in normalized_requested_assets:
        if collection.startswith("sentinel-2") and asset in SENTINEL_2_PROCESSING_ASSETS:
            processing_assets.append(asset)
        else:
            catalogue_assets.append(asset)

    return {
        "catalogue_assets": catalogue_assets,
        "processing_assets": processing_assets,
    }

def filter_requested_assets_for_collection(
    collection: str,
    requested_assets: list[str],
) -> list[str]:
    """
    Keep only catalogue assets relevant to this collection.

    Sentinel-1:
        VV, VH, HH, HV

    Sentinel-2:
        B01, B02, ..., B12, B8A

    Processing assets such as DATAMASK are handled separately and should not
    be passed into this function.
    """
    if collection.startswith("sentinel-1"):
        valid_assets = set(SENTINEL_1_POLARIZATIONS)
    elif collection.startswith("sentinel-2"):
        valid_assets = set(SENTINEL_2_BANDS)
    elif collection == "sentinel-3-olci-1-efr":
        valid_assets = set(SENTINEL_3_OLCI_L1_BANDS)
    elif collection == "sentinel-3-olci-2":
        valid_assets = set(SENTINEL_3_OLCI_L2_ASSETS)
    elif collection == "sentinel-3-sl-1-rbt":
        valid_assets = set(SENTINEL_3_SLSTR_L1B_ASSETS)
    else:
        valid_assets = set(requested_assets)

    return [
        asset
        for asset in requested_assets
        if asset in valid_assets
    ]


def extract_sentinel_2_assets(assets: dict[str, Any]) -> list[str]:
    """
    Extract available Sentinel-2 assets from STAC assets.

    Spectral assets:
        B01, B02, ..., B12, B8A

    Processing/quality assets:
        DATAMASK

    Note:
        dataMask may not always appear as a native STAC asset.
        If it is absent from STAC, it may still be available later through
        Sentinel Hub processing/evalscript logic. This function only reports
        what is visible in the STAC item.
    """
    expected_assets = SENTINEL_2_VALID_ASSETS
    available: list[str] = []

    for expected_asset in expected_assets:
        expected_lower = expected_asset.lower()

        found = False

        for asset_key, asset_value in assets.items():
            asset_key_lower = asset_key.lower()

            if asset_key_lower == expected_lower:
                found = True
                break

            if isinstance(asset_value, dict):
                searchable_text = " ".join(
                    str(asset_value.get(field, ""))
                    for field in ["href", "title", "description"]
                ).lower()

                if expected_lower in searchable_text:
                    found = True
                    break

        if found:
            available.append(expected_asset)

    return available


def extract_sentinel_1_polarizations(item_id: str, properties: dict[str, Any]) -> list[str]:
    """
    Extract Sentinel-1 polarizations.

    Prefer STAC properties if present.
    Fall back to product ID pattern.

    Product ID examples:
        S1A_IW_GRDH_1SDV_...
            DV usually means VV + VH

        S1A_IW_GRDH_1SSH_...
            SH usually means HH

        S1A_IW_GRDH_1SSV_...
            SV usually means VV

        S1A_IW_GRDH_1SDH_...
            DH usually means HH + HV
    """
    property_candidates = [
        "sar:polarizations",
        "polarizations",
        "polarisationChannels",
        "polarizationChannels",
    ]

    for key in property_candidates:
        value = properties.get(key)

        if isinstance(value, list):
            return sorted(
                polarization
                for polarization in value
                if polarization in SENTINEL_1_POLARIZATIONS
            )

        if isinstance(value, str):
            parts = [
                part.strip().upper()
                for part in value.replace(",", " ").split()
            ]

            return sorted(
                polarization
                for polarization in parts
                if polarization in SENTINEL_1_POLARIZATIONS
            )

    item_id_upper = item_id.upper()

    if "_1SDV_" in item_id_upper:
        return ["VH", "VV"]

    if "_1SDH_" in item_id_upper:
        return ["HH", "HV"]

    if "_1SSV_" in item_id_upper:
        return ["VV"]

    if "_1SSH_" in item_id_upper:
        return ["HH"]

    return []

def extract_matching_assets(
    assets: dict[str, Any],
    expected_assets: list[str],
) -> list[str]:
    """
    Extract expected assets from STAC assets.

    Checks:
    - asset key
    - href
    - title
    - description

    This makes the parser more tolerant of collection-specific naming.
    """
    available: list[str] = []

    for expected_asset in expected_assets:
        expected_lower = expected_asset.lower()

        found = False

        for asset_key, asset_value in assets.items():
            asset_key_lower = asset_key.lower()

            if asset_key_lower == expected_lower:
                found = True
                break

            if expected_lower in asset_key_lower:
                found = True
                break

            if isinstance(asset_value, dict):
                searchable_text = " ".join(
                    str(asset_value.get(field, ""))
                    for field in ["href", "title", "description"]
                ).lower()

                if expected_lower in searchable_text:
                    found = True
                    break

        if found:
            available.append(expected_asset)

    return available

def extract_available_assets(
    collection: str,
    item_id: str,
    assets: dict[str, Any],
    properties: dict[str, Any],
) -> list[str]:
    """
    Extract relevant available assets.

    For Sentinel-2:
        return spectral bands: B01, B02, ...

    For Sentinel-1:
        return polarizations/channels: VV, VH, HH, HV
    """
    if collection.startswith("sentinel-2"):
        return extract_sentinel_2_assets(assets)

    if collection.startswith("sentinel-1"):
        return extract_sentinel_1_polarizations(
            item_id=item_id,
            properties=properties,
        )
    
    if collection.startswith("sentinel-3"):
        return extract_sentinel_3_assets(
            collection=collection,
            assets=assets,
        )

    return sorted(assets.keys())

def extract_sentinel_3_assets(
    collection: str,
    assets: dict[str, Any],
) -> list[str]:
    """
    Extract Sentinel-3 available assets based on collection type.

    For OLCI L1 EFR:
        CDSE STAC may expose the product as container assets such as
        instrument-data, geo-coordinates, quality-flags, etc.

        The actual OLCI radiance variables are inside instrument-data,
        so if instrument-data exists, we expose the conceptual radiance
        variables Oa01_radianceData ... Oa21_radianceData.
    """
    if collection.startswith("sentinel-3-olci-1-efr"):
        asset_keys_lower = {
            asset_key.lower()
            for asset_key in assets.keys()
        }

        if "instrument-data" in asset_keys_lower:
            return [
                "Oa01_radianceData",
                "Oa02_radianceData",
                "Oa03_radianceData",
                "Oa04_radianceData",
                "Oa05_radianceData",
                "Oa06_radianceData",
                "Oa07_radianceData",
                "Oa08_radianceData",
                "Oa09_radianceData",
                "Oa10_radianceData",
                "Oa11_radianceData",
                "Oa12_radianceData",
                "Oa13_radianceData",
                "Oa14_radianceData",
                "Oa15_radianceData",
                "Oa16_radianceData",
                "Oa17_radianceData",
                "Oa18_radianceData",
                "Oa19_radianceData",
                "Oa20_radianceData",
                "Oa21_radianceData",
            ]

        return []

    if collection.startswith("sentinel-3-olci-2"):
        return extract_matching_assets(
            assets=assets,
            expected_assets=SENTINEL_3_OLCI_L2_ASSETS,
        )

    if collection.startswith("sentinel-3-sl-1-rbt"):
        return extract_matching_assets(
            assets=assets,
            expected_assets=SENTINEL_3_SLSTR_L1B_ASSETS,
        )

    return sorted(assets.keys())

def calculate_requested_asset_availability(
    collection: str,
    available_assets: list[str],
    requested_assets: list[str] | None,
) -> dict[str, list[str]]:
    """
    Compare requested catalogue assets with available STAC assets.
    Processing assets such as DATAMASK are reported separately.
    Asset matching is case-insensitive, while returned names preserve
    the available asset casing from STAC where possible.
    """
    split_assets = split_requested_assets_by_type(
        collection=collection,
        requested_assets=requested_assets,
    )

    catalogue_requested_assets = filter_requested_assets_for_collection(
        collection=collection,
        requested_assets=split_assets["catalogue_assets"],
    )

    requested_processing_assets = split_assets["processing_assets"]

    available_by_upper = {
        asset.upper(): asset
        for asset in available_assets
    }

    available_requested_assets = sorted(
        available_by_upper[asset.upper()]
        for asset in catalogue_requested_assets
        if asset.upper() in available_by_upper
    )

    unavailable_requested_assets = sorted(
        asset
        for asset in catalogue_requested_assets
        if asset.upper() not in available_by_upper
    )

    available_processing_assets = sorted(requested_processing_assets)

    return {
        "requested_assets": catalogue_requested_assets,
        "available_requested_assets": available_requested_assets,
        "unavailable_requested_assets": unavailable_requested_assets,
        "requested_processing_assets": requested_processing_assets,
        "available_processing_assets": available_processing_assets,
        "unavailable_processing_assets": [],
    }


def normalize_stac_item(
    item: dict[str, Any],
    requested_assets: list[str] | None = None,
) -> dict[str, Any]:
    """
    Convert one raw STAC item into a normalized availability record.
    """
    collection = item.get("collection", "unknown")
    item_id = item.get("id", "unknown")

    properties = item.get("properties", {})
    assets = item.get("assets", {})

    datetime_value = properties.get("datetime")
    date_value = extract_date(datetime_value)

    collection_info = get_collection_info(collection)

    available_assets = extract_available_assets(
        collection=collection,
        item_id=item_id,
        assets=assets,
        properties=properties,
    )

    requested_asset_status = calculate_requested_asset_availability(
        collection=collection,
        available_assets=available_assets,
        requested_assets=requested_assets,
    )

    return {
        "mission": collection_info["mission"],
        "product": collection_info["product"],
        "collection": collection,
        "date": date_value,
        "datetime": datetime_value,
        "item_id": item_id,
        "platform": properties.get("platform"),
        "asset_type": collection_info["asset_type"],
        "available_assets": available_assets,
        "requested_assets": requested_asset_status["requested_assets"],
        "available_requested_assets": requested_asset_status["available_requested_assets"],
        "unavailable_requested_assets": requested_asset_status["unavailable_requested_assets"],
        "requested_processing_assets": requested_asset_status["requested_processing_assets"],
        "available_processing_assets": requested_asset_status["available_processing_assets"],
        "unavailable_processing_assets": requested_asset_status["unavailable_processing_assets"],
        "bbox": item.get("bbox"),
    }


def normalize_stac_items(
    items: list[dict[str, Any]],
    requested_assets: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Normalize many STAC items.
    """
    return [
        normalize_stac_item(
            item=item,
            requested_assets=requested_assets,
        )
        for item in items
    ]