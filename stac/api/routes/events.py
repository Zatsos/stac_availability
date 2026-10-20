"""EMSR event-dataset routes. Planning and building are queued; discovery is synchronous."""

from fastapi import APIRouter

from stac.api.jobs import QueueDep, enqueue
from stac.api.schemas import (
    AuditAlignmentRequest,
    BuildEventBatchRequest,
    BuildEventDatasetRequest,
    DiscoverEventsRequest,
    DiscoverEventsResponse,
    JobResponse,
    PlanEventDatasetRequest,
    SelectS2DateRequest,
)
from stac.api.tasks import to_serialisable

router = APIRouter(prefix="/events", tags=["events"])


@router.post("/select-date", response_model=JobResponse, status_code=202)
def select_date(req: SelectS2DateRequest, queue: QueueDep) -> JobResponse:
    """Select the best Sentinel-2 acquisition date near a target date for an AOI."""
    return enqueue(queue, "select_sentinel2_near_date", req.model_dump())


@router.post("/plan", response_model=JobResponse, status_code=202)
def plan(req: PlanEventDatasetRequest, queue: QueueDep) -> JobResponse:
    """Select cloud-aware Sentinel-2 dates for one EMSR AOI without downloading."""
    return enqueue(queue, "plan_event_dataset", req.model_dump())


@router.post("/build", response_model=JobResponse, status_code=202)
def build(req: BuildEventDatasetRequest, queue: QueueDep) -> JobResponse:
    """Plan and optionally download all acquisitions for one EMSR AOI."""
    return enqueue(queue, "build_event_dataset", req.model_dump())


@router.post("/batch", response_model=JobResponse, status_code=202)
def batch(req: BuildEventBatchRequest, queue: QueueDep) -> JobResponse:
    """Process several EMSR events in one job."""
    return enqueue(queue, "build_event_batch", req.model_dump())


@router.post("/discover", response_model=DiscoverEventsResponse)
def discover(req: DiscoverEventsRequest) -> DiscoverEventsResponse:
    """List every EMSR/AOI bbox JSON under events_root."""
    from stac.main import discover_event_inputs

    events = to_serialisable(discover_event_inputs(req.events_root))
    return DiscoverEventsResponse(events=events, count=len(events))


@router.post("/audit", response_model=JobResponse, status_code=202)
def audit(req: AuditAlignmentRequest, queue: QueueDep) -> JobResponse:
    """Audit, and optionally repair, pixel-grid alignment of downloaded EMSR packages."""
    return enqueue(queue, "audit_existing_event_alignment", req.model_dump())
