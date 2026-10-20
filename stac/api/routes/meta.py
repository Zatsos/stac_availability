from fastapi import APIRouter
from redis.exceptions import RedisError

from stac.api.jobs import QueueDep
from stac.api.schemas import CollectionInfo, CollectionsResponse, HealthResponse
from stac.config import SUPPORTED_COLLECTIONS

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse)
def health(queue: QueueDep) -> HealthResponse:
    """Liveness plus a Redis ping. Returns 200 even when the queue is down."""
    try:
        queue.connection.ping()
        return HealthResponse(status="ok", queue="ok")
    except RedisError:
        return HealthResponse(status="degraded", queue="unavailable")


@router.get("/collections", response_model=CollectionsResponse)
def list_collections() -> CollectionsResponse:
    return CollectionsResponse(collections=[
        CollectionInfo(id=col_id, mission=m["mission"], product=m["product"], asset_type=m["asset_type"])
        for col_id, m in SUPPORTED_COLLECTIONS.items()
    ])
