"""Stable public entry point for the STAC processing pipeline."""

from stac.notebook_api import (
    calculate_sentinel2_indices, check_downloaded, compare_event_sentinel2_dates,
    compare_sentinel2_dates, create_event_sentinel2_indices, create_sentinel2_indices,
    get_s1, get_s2, get_s3, get_all, list_event_sentinel2_dates,
    search_available_dates,
)
from stac.event_dataset import (
    audit_existing_event_alignment, build_event_batch, build_event_dataset,
    discover_event_inputs, plan_event_dataset, select_sentinel2_near_date,
)
from stac.sentinel_supercube import build_sentinel_supercube, build_supercube

get_ALL = get_all

__all__ = [
    "search_available_dates", "check_downloaded", "get_s1", "get_s2", "get_s3",
    "get_all", "get_ALL", "calculate_sentinel2_indices", "create_sentinel2_indices",
    "compare_sentinel2_dates", "list_event_sentinel2_dates",
    "create_event_sentinel2_indices", "compare_event_sentinel2_dates",
    "select_sentinel2_near_date", "plan_event_dataset", "build_event_dataset",
    "build_event_batch", "discover_event_inputs", "audit_existing_event_alignment",
    "build_sentinel_supercube", "build_supercube",
]
