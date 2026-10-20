"""Multi-sensor supercube assembly (queued)."""

from fastapi import APIRouter

from stac.api.jobs import QueueDep, enqueue
from stac.api.schemas import BuildSupercubeRequest, JobResponse

router = APIRouter(prefix="/supercube", tags=["supercube"])


@router.post("/build", response_model=JobResponse, status_code=202)
def build(req: BuildSupercubeRequest, queue: QueueDep) -> JobResponse:
    """Stack packaged Sentinel-1/2/3 GeoTIFFs into one multiband supercube."""
    return enqueue(queue, "build_sentinel_supercube", req.model_dump())
