"""Runtime configuration for the API and the worker, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    redis_url: str
    queue_name: str
    data_dir: Path
    job_timeout_s: int
    result_ttl_s: int
    failure_ttl_s: int


def get_settings() -> Settings:
    """Read settings on every call so tests and containers can override them via env."""
    return Settings(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        queue_name=os.getenv("STAC_QUEUE_NAME", "stac"),
        data_dir=Path(os.getenv("STAC_DATA_DIR", "/data")).resolve(),
        job_timeout_s=int(os.getenv("STAC_JOB_TIMEOUT_S", str(6 * 3600))),
        result_ttl_s=int(os.getenv("STAC_RESULT_TTL_S", str(7 * 24 * 3600))),
        failure_ttl_s=int(os.getenv("STAC_FAILURE_TTL_S", str(7 * 24 * 3600))),
    )
