"""Queued Sentinel downloads. Each endpoint returns 202 with a job_id."""

from fastapi import APIRouter

from stac.api.jobs import QueueDep, enqueue
from stac.api.schemas import (
    DownloadAllRequest,
    DownloadS1Request,
    DownloadS2Request,
    DownloadS3Request,
    JobResponse,
)

router = APIRouter(prefix="/download", tags=["download"])


@router.post("/s1", response_model=JobResponse, status_code=202)
def download_s1(req: DownloadS1Request, queue: QueueDep) -> JobResponse:
    """Queue a Sentinel-1 download (VV/VH package by default for GRD)."""
    return enqueue(queue, "get_s1", req.model_dump())


@router.post("/s2", response_model=JobResponse, status_code=202)
def download_s2(req: DownloadS2Request, queue: QueueDep) -> JobResponse:
    """Queue a Sentinel-2 download (COMBINED cloud-aware package by default)."""
    return enqueue(queue, "get_s2", req.model_dump())


@router.post("/s3", response_model=JobResponse, status_code=202)
def download_s3(req: DownloadS3Request, queue: QueueDep) -> JobResponse:
    """Queue a Sentinel-3 OLCI L1 EFR download."""
    return enqueue(queue, "get_s3", req.model_dump())


@router.post("/all", response_model=JobResponse, status_code=202)
def download_all(req: DownloadAllRequest, queue: QueueDep) -> JobResponse:
    """Queue the aligned Sentinel-1 + Sentinel-2 + Sentinel-3 workflow (get_ALL)."""
    return enqueue(queue, "get_all", req.model_dump())
