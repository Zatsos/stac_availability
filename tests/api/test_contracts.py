"""Request schemas must only carry kwargs the wrapped downloader functions accept."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

import stac.main
from stac.api import schemas
from stac.api.tasks import TASK_NAMES, execute, to_serialisable

CONTRACTS: list[tuple[type[BaseModel], str]] = [
    (schemas.SearchRequest, "search_available_dates"),
    (schemas.DownloadS1Request, "get_s1"),
    (schemas.DownloadS2Request, "get_s2"),
    (schemas.DownloadS3Request, "get_s3"),
    (schemas.DownloadAllRequest, "get_all"),
    (schemas.CalculateIndicesRequest, "calculate_sentinel2_indices"),
    (schemas.CreateIndicesRequest, "create_sentinel2_indices"),
    (schemas.CompareIndicesRequest, "compare_sentinel2_dates"),
    (schemas.CreateEventIndicesRequest, "create_event_sentinel2_indices"),
    (schemas.CompareEventIndicesRequest, "compare_event_sentinel2_dates"),
    (schemas.SelectS2DateRequest, "select_sentinel2_near_date"),
    (schemas.PlanEventDatasetRequest, "plan_event_dataset"),
    (schemas.BuildEventDatasetRequest, "build_event_dataset"),
    (schemas.BuildEventBatchRequest, "build_event_batch"),
    (schemas.AuditAlignmentRequest, "audit_existing_event_alignment"),
    (schemas.BuildSupercubeRequest, "build_sentinel_supercube"),
]


@pytest.mark.parametrize(("model", "func"), CONTRACTS, ids=[f for _, f in CONTRACTS])
def test_schema_fields_match_function_signature(model: type[BaseModel], func: str) -> None:
    params = inspect.signature(getattr(stac.main, func)).parameters
    unknown = set(model.model_fields) - set(params)
    assert not unknown, f"{model.__name__} sends kwargs {func} does not accept: {sorted(unknown)}"


def test_every_queued_task_is_whitelisted() -> None:
    queued = {f for _, f in CONTRACTS} - {"search_available_dates"}
    assert queued == TASK_NAMES
    assert all(callable(getattr(stac.main, name)) for name in TASK_NAMES)


def test_execute_rejects_unknown_task() -> None:
    with pytest.raises(ValueError):
        execute("os.system", {})


def test_to_serialisable_handles_downloader_types() -> None:
    out = to_serialisable({
        "path": Path("a/b.tif"),
        "n": np.int64(3),
        "f": np.float32(0.5),
        "arr": np.array([1, 2]),
        "nan": math.nan,
        "set": {1},
    })
    assert out == {"path": str(Path("a/b.tif")), "n": 3, "f": 0.5, "arr": [1, 2], "nan": None, "set": [1]}
