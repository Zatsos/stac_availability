"""Spectral-index routes. Computation is queued; listing dates is synchronous."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from stac.api.jobs import QueueDep, enqueue
from stac.api.schemas import (
    CalculateIndicesRequest,
    CompareEventIndicesRequest,
    CompareIndicesRequest,
    CreateEventIndicesRequest,
    CreateIndicesRequest,
    JobResponse,
    ListEventDatesRequest,
    ListEventDatesResponse,
)

router = APIRouter(prefix="/indices", tags=["indices"])

# Notebook previews are meaningless in a headless worker.
_NO_PREVIEW = {"show_preview": False, "show_scl_preview": False}
_NO_COMPARE_PREVIEW = {"show_preview": False, "show_rgb_preview": False, "show_interpreted_changes": False}


def _kwargs(req: BaseModel, **extra: Any) -> dict[str, Any]:
    data = req.model_dump()
    if data.get("indices") is None:
        data.pop("indices", None)  # Let the downloader apply its default index set.
    if "invalid_scl_classes" in data:
        data["invalid_scl_classes"] = tuple(data["invalid_scl_classes"])
    return data | extra


@router.post("/calculate", response_model=JobResponse, status_code=202)
def calculate(req: CalculateIndicesRequest, queue: QueueDep) -> JobResponse:
    """Calculate spectral indices from an existing Sentinel-2 stack GeoTIFF."""
    return enqueue(queue, "calculate_sentinel2_indices", _kwargs(req, **_NO_PREVIEW))


@router.post("/create", response_model=JobResponse, status_code=202)
def create(req: CreateIndicesRequest, queue: QueueDep) -> JobResponse:
    """Find a packaged Sentinel-2 stack under root_dir and export indices."""
    return enqueue(queue, "create_sentinel2_indices", _kwargs(req, **_NO_PREVIEW))


@router.post("/compare", response_model=JobResponse, status_code=202)
def compare(req: CompareIndicesRequest, queue: QueueDep) -> JobResponse:
    """Compare Sentinel-2 spectral indices between two dates."""
    return enqueue(queue, "compare_sentinel2_dates", _kwargs(req, **_NO_COMPARE_PREVIEW))


@router.post("/event/list-dates", response_model=ListEventDatesResponse, tags=["events"])
def list_event_dates(req: ListEventDatesRequest) -> ListEventDatesResponse:
    """List packaged Sentinel-2 acquisition dates for one EMSR/AOI."""
    from stac.main import list_event_sentinel2_dates

    dates = list_event_sentinel2_dates(req.events_root, event_code=req.event_code, aoi_code=req.aoi_code)
    return ListEventDatesResponse(dates=[str(d) for d in dates])


@router.post("/event/create", response_model=JobResponse, status_code=202, tags=["events"])
def create_event(req: CreateEventIndicesRequest, queue: QueueDep) -> JobResponse:
    """Generate spectral-index products for downloaded EMSR events."""
    return enqueue(queue, "create_event_sentinel2_indices", _kwargs(req, **_NO_PREVIEW))


@router.post("/event/compare", response_model=JobResponse, status_code=202, tags=["events"])
def compare_event(req: CompareEventIndicesRequest, queue: QueueDep) -> JobResponse:
    """Compare two dates from one downloaded EMSR/AOI."""
    return enqueue(queue, "compare_event_sentinel2_dates", _kwargs(req, **_NO_COMPARE_PREVIEW))
