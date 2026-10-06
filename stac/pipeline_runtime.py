"""Opt-in execution settings and wall-clock profiling; no processing on import.

Configuration is read for each call, so a notebook can switch legacy/optimized
mode without reloading modules. Do not change environment settings while jobs
are running in the same Python process. Give concurrent jobs separate roots.
"""
from __future__ import annotations

import contextvars
import functools
import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return value


def available_cpus() -> int:
    """Conservative CPU count, including Linux affinity and cgroup quotas."""
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                count = min(count, max(1, math.floor(quota / period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, count)


@dataclass(frozen=True)
class PipelineSettings:
    mode: str = "legacy"
    download_workers: int = 4
    process_workers: int = 2
    package_workers: int = 2
    max_in_flight: int = 8
    pending_download_mb: int = 2048
    block_size: int = 512
    gdal_cache_mb: int = 64
    warp_memory_mb: int = 64
    source_cache_mb: int = 128
    min_parallel_pixels: int = 262144
    progress: bool = True

    @property
    def optimized(self) -> bool:
        return self.mode == "optimized"

    @classmethod
    def from_env(cls, default_workers: int = 4) -> "PipelineSettings":
        mode = os.environ.get("STAC_PIPELINE_MODE", "legacy").strip().lower()
        if mode not in {"legacy", "optimized"}:
            raise ValueError("STAC_PIPELINE_MODE must be 'legacy' or 'optimized'.")
        cpu = available_cpus()
        requested = max(1, int(default_workers))
        download = _positive_int("STAC_DOWNLOAD_WORKERS", requested)
        process = _positive_int("STAC_PROCESS_WORKERS", min(2, requested, cpu))
        package = _positive_int("STAC_PACKAGE_WORKERS", min(2, requested, cpu))
        block = _positive_int("STAC_BLOCK_SIZE", 512)
        if block < 128 or block % 16:
            raise ValueError("STAC_BLOCK_SIZE must be >=128 and a multiple of 16.")
        # Spawned process pools have a platform-specific upper bound on Windows.
        if os.name == "nt" and max(process, package) > 61:
            raise ValueError("Windows process pools support at most 61 workers.")
        return cls(
            mode=mode, download_workers=download, process_workers=process,
            package_workers=package,
            max_in_flight=_positive_int("STAC_MAX_IN_FLIGHT", download + process + 2),
            pending_download_mb=_positive_int("STAC_PENDING_DOWNLOAD_MB", 2048),
            block_size=block, gdal_cache_mb=_positive_int("STAC_GDAL_CACHE_MB", 64),
            warp_memory_mb=_positive_int("STAC_WARP_MEMORY_MB", 64),
            source_cache_mb=_positive_int("STAC_SOURCE_CACHE_MB", 128),
            min_parallel_pixels=_positive_int("STAC_MIN_PARALLEL_PIXELS", 262144),
            progress=os.environ.get("STAC_PIPELINE_PROGRESS", "1") == "1",
        )


def optimized_enabled() -> bool:
    return PipelineSettings.from_env().optimized


def initialize_worker(settings: PipelineSettings) -> None:
    """Limit internal parallelism inside a PRIVATE spawned process."""
    os.environ["GDAL_NUM_THREADS"] = "1"
    os.environ["OPJ_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import rasterio
    from rasterio.env import set_gdal_config
    set_gdal_config("GDAL_CACHEMAX", settings.gdal_cache_mb * 1024 * 1024)


class _Profile:
    def __init__(self, label: str) -> None:
        self.label = label
        self.start = time.perf_counter()
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def add(self, name: str, start: float, seconds: float, **details: Any) -> None:
        event = {"stage": name, "start_seconds": start - self.start,
                 "duration_seconds": seconds, **details}
        with self.lock:
            self.events.append(event)

    def export(self) -> dict[str, Any]:
        events = sorted(self.events, key=lambda item: item["start_seconds"])
        totals: dict[str, float] = {}
        for event in events:
            name = event["stage"]
            totals[name] = totals.get(name, 0.0) + event["duration_seconds"]
        return {"schema_version": 1, "operation": self.label,
                "wall_seconds": time.perf_counter() - self.start,
                "settings": asdict(PipelineSettings.from_env()),
                "stage_task_seconds": totals, "events": events,
                "note": "Task times overlap and may be nested; do NOT sum them to obtain wall time."}


_ACTIVE_PROFILE: contextvars.ContextVar[_Profile | None] = contextvars.ContextVar(
    "stac_execution_profile", default=None
)


def record_timing(name: str, start: float, seconds: float, **details: Any) -> None:
    profile = _ACTIVE_PROFILE.get()
    if profile is not None:
        profile.add(name, start, seconds, **details)


@contextmanager
def stage(name: str, **details: Any) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        record_timing(name, start, time.perf_counter() - start, **details)


def profiled(name: str) -> Callable:
    """Attach a report only to the outermost dict result; preserve signatures."""
    def decorate(function: Callable) -> Callable:
        @functools.wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if os.environ.get("STAC_PROFILE", "1") != "1":
                return function(*args, **kwargs)
            owner = _ACTIVE_PROFILE.get() is None
            token = _ACTIVE_PROFILE.set(_Profile(name)) if owner else None
            try:
                with stage(name):
                    result = function(*args, **kwargs)
                if owner and isinstance(result, dict):
                    result["performance"] = _ACTIVE_PROFILE.get().export()
                return result
            finally:
                if token is not None:
                    _ACTIVE_PROFILE.reset(token)
        return wrapped
    return decorate
