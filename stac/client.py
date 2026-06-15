from __future__ import annotations

from typing import Any

import requests

from stac.config import DEFAULT_LIMIT, STAC_API_URL


class StacClientError(Exception):
    """Raised when the STAC client fails to retrieve data."""


def build_datetime_range(start_date: str, end_date: str) -> str:
    """
    Build a STAC datetime interval.

    STAC expects datetime intervals in this form:
        2026-03-01T00:00:00Z/2026-03-10T23:59:59Z
    """
    return f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"


def build_search_payload(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """
    Build the POST body for the STAC /search endpoint.
    """
    return {
        "bbox": bbox,
        "datetime": build_datetime_range(start_date, end_date),
        "collections": collections,
        "limit": limit,
        "sortby": [
            {
                "field": "properties.datetime",
                "direction": "asc",
            }
        ],
    }


def search_stac_items(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    limit: int = DEFAULT_LIMIT,
    timeout_seconds: int = 30,
) -> list[dict[str, Any]]:
    """
    Search Copernicus Data Space STAC items.

    Args:
        bbox:
            Bounding box in EPSG:4326 format:
            [min_lon, min_lat, max_lon, max_lat]

        start_date:
            Start date in YYYY-MM-DD format.

        end_date:
            End date in YYYY-MM-DD format.

        collections:
            STAC collections to search, for example:
            ["sentinel-1-grd", "sentinel-2-l1c"]

        limit:
            Number of items per request page.

        timeout_seconds:
            HTTP timeout.

    Returns:
        A list of raw STAC item dictionaries.
    """
    payload = build_search_payload(
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        collections=collections,
        limit=limit,
    )

    items: list[dict[str, Any]] = []
    next_url: str | None = STAC_API_URL
    next_payload: dict[str, Any] | None = payload

    while next_url is not None:
        try:
            if next_payload is not None:
                response = requests.post(
                    next_url,
                    json=next_payload,
                    timeout=timeout_seconds,
                )
            else:
                response = requests.get(
                    next_url,
                    timeout=timeout_seconds,
                )

            response.raise_for_status()

        except requests.RequestException as exc:
            raise StacClientError(f"Failed to query STAC API: {exc}") from exc

        data = response.json()

        features = data.get("features", [])
        items.extend(features)

        next_url = None
        next_payload = None

        for link in data.get("links", []):
            if link.get("rel") == "next":
                next_url = link.get("href")

                # Some STAC APIs provide pagination using POST metadata.
                # Others provide a direct GET href.
                if link.get("method", "").upper() == "POST":
                    next_payload = link.get("body", payload)

                break

    return items