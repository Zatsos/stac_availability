"""Job queue backed by Redis + RQ.

The API only validates and enqueues. Downloads and processing run in the
separate ``worker`` container (``rq worker``), never in the request process.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends
from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job
from rq.job import JobStatus as RQJobStatus

from stac.api.schemas import JobResponse, JobStatusResponse
from stac.api.settings import get_settings
from stac.api.tasks import TASK_NAMES, execute

_STATUS_MAP: dict[RQJobStatus, str] = {
    RQJobStatus.QUEUED: "pending",
    RQJobStatus.DEFERRED: "pending",
    RQJobStatus.SCHEDULED: "pending",
    RQJobStatus.STARTED: "running",
    RQJobStatus.FINISHED: "done",
    RQJobStatus.FAILED: "failed",
    RQJobStatus.STOPPED: "failed",
    RQJobStatus.CANCELED: "canceled",
}


@lru_cache(maxsize=4)
def _redis(url: str) -> Redis:
    return Redis.from_url(url)


def get_queue() -> Queue:
    """FastAPI dependency. Tests override it with a fakeredis-backed queue."""
    settings = get_settings()
    return Queue(settings.queue_name, connection=_redis(settings.redis_url))


QueueDep = Annotated[Queue, Depends(get_queue)]


def enqueue(queue: Queue, task: str, kwargs: dict[str, Any]) -> JobResponse:
    if task not in TASK_NAMES:
        raise ValueError(f"Unknown task {task!r}.")

    settings = get_settings()
    job = queue.enqueue(
        execute,
        task,
        kwargs,
        job_timeout=settings.job_timeout_s,
        result_ttl=settings.result_ttl_s,
        failure_ttl=settings.failure_ttl_s,
        description=task,
        meta={"task": task},
    )
    return JobResponse(job_id=job.id, task=task, status="pending")


def _short_error(exc_string: str | None) -> str | None:
    if not exc_string:
        return None
    lines = [line for line in exc_string.strip().splitlines() if line.strip()]
    return lines[-1] if lines else None


def fetch_status(queue: Queue, job_id: str) -> JobStatusResponse | None:
    try:
        job = Job.fetch(job_id, connection=queue.connection)
    except NoSuchJobError:
        return None

    rq_status = job.get_status(refresh=False)
    status = _STATUS_MAP.get(rq_status, "pending") if rq_status else "pending"

    result: Any = None
    error: str | None = None
    if status == "done":
        result = job.return_value(refresh=False)
    elif status == "failed":
        latest = job.latest_result()
        error = _short_error(latest.exc_string if latest else None) or "Job failed."

    return JobStatusResponse(
        job_id=job.id,
        task=str(job.meta.get("task", job.description or "")),
        status=status,
        enqueued_at=job.enqueued_at,
        started_at=job.started_at,
        ended_at=job.ended_at,
        result=result,
        error=error,
    )
