from fastapi import APIRouter, HTTPException

from stac.api.jobs import QueueDep, fetch_status
from stac.api.schemas import ErrorResponse, JobStatusResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobStatusResponse, responses={404: {"model": ErrorResponse}})
def job_status(job_id: str, queue: QueueDep) -> JobStatusResponse:
    """Status of a queued job: pending, running, done (with result), failed (with error) or canceled."""
    status = fetch_status(queue, job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found or expired.")
    return status
