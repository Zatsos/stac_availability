from __future__ import annotations

import time
from typing import Any

import requests

from stac.config import DEFAULT_LIMIT, STAC_API_URL


class StacClientError(Exception):
    """Raised when the STAC client fails to retrieve data."""


RETRYABLE_STATUS_CODES = {
    429,  # Too Many Requests
    500,  # Internal Server Error
    502,  # Bad Gateway
    503,  # Service Unavailable
    504,  # Gateway Timeout
}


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


def _calculate_retry_delay(
    attempt: int,
    response: requests.Response | None = None,
) -> int:
    """
    Calculate the delay before the next retry.

    Uses the Retry-After response header when CDSE provides one.
    Otherwise uses exponential backoff:

        attempt 1 -> 2 seconds
        attempt 2 -> 4 seconds
        attempt 3 -> 8 seconds
    """
    if response is not None:
        retry_after = response.headers.get("Retry-After")

        if retry_after:
            try:
                return max(1, int(retry_after))
            except ValueError:
                pass

    return min(2**attempt, 30)


def _request_stac_page(
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: int,
    max_retries: int,
) -> requests.Response:
    """
    Request one STAC result page with retry handling.

    max_retries is the number of retries after the first request.

    Example:
        max_retries=3
        -> 1 initial request + up to 3 retries
        -> 4 total attempts
    """
    total_attempts = max_retries + 1
    last_error: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            if payload is not None:
                response = requests.post(
                    url,
                    json=payload,
                    timeout=timeout_seconds,
                )
            else:
                response = requests.get(
                    url,
                    timeout=timeout_seconds,
                )

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= total_attempts:
                    response.raise_for_status()

                wait_seconds = _calculate_retry_delay(
                    attempt=attempt,
                    response=response,
                )

                print(
                    f"STAC request returned HTTP {response.status_code}. "
                    f"Retrying in {wait_seconds} second(s) "
                    f"({attempt}/{total_attempts})..."
                )

                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            return response

        except (
            requests.exceptions.ReadTimeout,
            requests.exceptions.ConnectTimeout,
            requests.exceptions.ConnectionError,
        ) as exc:
            last_error = exc

            if attempt >= total_attempts:
                break

            wait_seconds = _calculate_retry_delay(attempt=attempt)

            print(
                f"STAC request failed: {exc}. "
                f"Retrying in {wait_seconds} second(s) "
                f"({attempt}/{total_attempts})..."
            )

            time.sleep(wait_seconds)

        except requests.RequestException as exc:
            raise StacClientError(
                f"Failed to query STAC API: {exc}"
            ) from exc

    raise StacClientError(
        f"Failed to query STAC API after {total_attempts} attempts. "
        f"Last error: {last_error}"
    )


def search_stac_items(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collections: list[str],
    limit: int = DEFAULT_LIMIT,
    timeout_seconds: int = 60,
    max_retries: int = 3,
    verbose: bool = False,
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
            Number of items requested per STAC result page.

        timeout_seconds:
            Maximum time to wait for each individual HTTP request.

        max_retries:
            Number of retry attempts after the first failed request,
            handled by _request_stac_page (respects Retry-After headers,
            retries only genuinely transient failures -- see
            RETRYABLE_STATUS_CODES -- with exponential backoff otherwise).

            The default value of 3 means:
                1 initial attempt
                + 3 retries
                = 4 total attempts

        verbose:
            Print per-page fetch progress (page number, items found so
            far). Retry/failure messages from _request_stac_page print
            regardless of this flag, since a silent retry loop is
            indistinguishable from a hung process.

    Returns:
        A list of raw STAC item dictionaries.

    Raises:
        StacClientError:
            If the STAC request fails after all retry attempts.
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
    page_number = 0

    if verbose:
        print(f"  Searching STAC catalog: {collections} {start_date} -> {end_date}")

    while next_url is not None:
        page_number += 1

        response = _request_stac_page(
            url=next_url,
            payload=next_payload,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )

        try:
            data = response.json()
        except ValueError as exc:
            raise StacClientError(
                "The STAC API returned a response that was not valid JSON."
            ) from exc

        features = data.get("features", [])

        if not isinstance(features, list):
            raise StacClientError(
                "The STAC API response contains an invalid 'features' field."
            )

        items.extend(features)

        if verbose:
            print(f"  STAC search page {page_number}: {len(items)} item(s) found so far")

        next_url = None
        next_payload = None

        for link in data.get("links", []):
            if not isinstance(link, dict):
                continue

            if link.get("rel") != "next":
                continue

            href = link.get("href")

            if not href:
                continue

            next_url = str(href)

            # Some STAC services paginate through POST requests and provide
            # the next request body in the link. Others provide a GET URL.
            if str(link.get("method", "")).upper() == "POST":
                body = link.get("body")

                if isinstance(body, dict):
                    next_payload = body
                else:
                    next_payload = payload

            break

    return items