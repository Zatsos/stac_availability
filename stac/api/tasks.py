"""Task entry point executed by the RQ worker.

Only functions listed in TASK_NAMES can run. The API enqueues the task name and
plain keyword arguments; the worker resolves the name against ``stac.main`` and
returns a JSON-safe result.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import PurePath
from typing import Any

TASK_NAMES: frozenset[str] = frozenset({
    "get_s1",
    "get_s2",
    "get_s3",
    "get_all",
    "calculate_sentinel2_indices",
    "create_sentinel2_indices",
    "compare_sentinel2_dates",
    "create_event_sentinel2_indices",
    "compare_event_sentinel2_dates",
    "select_sentinel2_near_date",
    "plan_event_dataset",
    "build_event_dataset",
    "build_event_batch",
    "audit_existing_event_alignment",
    "build_sentinel_supercube",
})


def to_serialisable(obj: Any) -> Any:
    """Recursively convert a downloader result into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, (PurePath, date, datetime)):
        return obj.isoformat() if isinstance(obj, (date, datetime)) else str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_serialisable(v) for v in obj]
    # numpy scalars and arrays expose item()/tolist().
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return to_serialisable(tolist())
        except (TypeError, ValueError):
            pass
    return str(obj)


def execute(task: str, kwargs: dict[str, Any]) -> Any:
    """Run one whitelisted ``stac.main`` function. Called inside the worker only."""
    if task not in TASK_NAMES:
        raise ValueError(f"Unknown task {task!r}.")

    from stac import main  # Imported lazily: heavy raster dependencies.

    return to_serialisable(getattr(main, task)(**kwargs))
