"""FastAPI application exposing the stac pipeline over HTTP.

Long-running work (downloads, packaging, indices, event builds, supercubes) is
enqueued to Redis and executed by the ``worker`` service. Clients poll
``GET /jobs/{job_id}`` for status and results.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from stac.api.errors import install_error_handlers
from stac.api.routes import availability, download, events, indices, jobs, meta, supercube
from stac.api.schemas import ErrorResponse

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="STAC Availability API",
    description=(
        "HTTP interface for the stac-availability pipeline: search Copernicus STAC, "
        "and queue Sentinel-1/2/3 downloads, spectral indices, event datasets and "
        "supercube builds. Asynchronous endpoints return 202 with a job_id; poll "
        "GET /jobs/{job_id}. All file paths are confined to the data volume."
    ),
    version="0.3.0",
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)

install_error_handlers(app)

for module in (meta, jobs, availability, download, indices, events, supercube):
    app.include_router(module.router)
