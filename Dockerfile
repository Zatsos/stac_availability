# One image serves both the API and the worker; compose picks the command.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    MPLBACKEND=Agg \
    STAC_DATA_DIR=/data

# rasterio/GDAL wheels need libexpat, which python:*-slim no longer ships.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY stac ./stac

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown app:app /data
USER app

# The downloader's relative defaults (output/downloads, ...) resolve inside the volume.
WORKDIR /data
EXPOSE 8000
CMD ["uvicorn", "stac.api.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM runtime AS test
USER root
COPY requirements-dev.txt /app/
RUN pip install -r /app/requirements-dev.txt
COPY tests /app/tests
RUN mkdir -p /tmp/stac-test-data && chown app:app /tmp/stac-test-data
USER app
WORKDIR /app
CMD ["pytest", "-q", "-p", "no:cacheprovider", "tests"]
