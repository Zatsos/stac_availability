"""Synchronous, read-only endpoints: STAC search and local inventory."""

from typing import Annotated

from fastapi import APIRouter, Query

from stac.api.paths import confine_to_data_dir
from stac.api.schemas import InventoryResponse, SearchRequest, SearchResponse
from stac.api.tasks import to_serialisable

router = APIRouter(tags=["availability"])


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Search CDSE STAC for available acquisition dates. Downloads nothing."""
    from stac.main import search_available_dates

    result = search_available_dates(**req.model_dump())
    return SearchResponse(dates=result, count=len(result))


@router.get("/inventory", response_model=InventoryResponse)
def inventory(
    root_dir: Annotated[str, Query(description="Directory inside the data volume")] = "output/downloads",
    missions: Annotated[str, Query(description="Comma/space separated: S1, S2, S3 or ALL")] = "ALL",
) -> InventoryResponse:
    """Report what is already downloaded under root_dir."""
    from stac.main import check_downloaded

    mission_list = [m for m in missions.replace(",", " ").split() if m] or ["ALL"]
    result = check_downloaded(root_dir=confine_to_data_dir(root_dir), missions=mission_list)
    return InventoryResponse(result=to_serialisable(result))
