"""Lossless, band-sequential TIFF storage for the reference OLCI packager.

No reprojection, resampling, band selection, or pixel arithmetic occurs here.
Only the S3 packager opts into these settings; S1/S2 are not affected.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import rasterio

from stac.pipeline_runtime import available_cpus, optimized_enabled, record_timing

WRITER_VERSION = "s3-band-writer-v1"


def _integer_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}.")
    return value


def make_s3_writer_profile(grid: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a TIFF profile and JSON-safe description of the chosen storage.

    STAC_S3_WRITER_MODE:
      auto   -> band in the optimized pipeline; legacy in the legacy pipeline.
      band   -> band-sequential storage, irrespective of pipeline mode.
      legacy -> original pixel-interleaved profile, for controlled comparisons.

    In band mode the optional S3-only controls are:
      STAC_S3_COMPRESSION_THREADS (default 2, capped to available CPUs)
      STAC_S3_TILE_SIZE           (256, 512, or 1024; default 256)
      STAC_S3_DEFLATE_LEVEL       (1..9; default 6)

    The default tile size, DEFLATE level, predictor, float32 dtype, and NoData
    are retained. A single caller still owns the TIFF handle. NUM_THREADS
    controls GDAL's compression threads, not concurrent Python writers.
    """
    requested_mode = os.environ.get("STAC_S3_WRITER_MODE", "auto").strip().lower()
    if requested_mode not in {"auto", "band", "legacy"}:
        raise ValueError("STAC_S3_WRITER_MODE must be 'auto', 'band', or 'legacy'.")
    mode = requested_mode
    if mode == "auto":
        mode = "band" if optimized_enabled() else "legacy"

    width, height = int(grid["width"]), int(grid["height"])
    if width <= 0 or height <= 0:
        raise ValueError("S3 target width and height must be positive.")

    # This is the original profile. In legacy mode it remains unchanged,
    # including implicit pixel interleave and inherited GDAL thread settings.
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 21,
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": -9999.0,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }
    effective_threads: int | None = None
    level = 6
    if mode == "band":
        requested_threads = _integer_setting("STAC_S3_COMPRESSION_THREADS", 2, 1, 64)
        effective_threads = min(requested_threads, available_cpus())
        tile_size = _integer_setting("STAC_S3_TILE_SIZE", 256, 256, 1024)
        if tile_size not in {256, 512, 1024}:
            raise ValueError("STAC_S3_TILE_SIZE must be 256, 512, or 1024.")
        level = _integer_setting("STAC_S3_DEFLATE_LEVEL", 6, 1, 9)
        profile.update(
            interleave="band",
            NUM_THREADS=str(effective_threads),
            blockxsize=tile_size,
            blockysize=tile_size,
            zlevel=level,
            BIGTIFF="YES",
        )

    storage = {
        "writer_version": WRITER_VERSION,
        "writer_mode": mode,
        "requested_mode": requested_mode,
        "interleave": profile.get("interleave", "pixel"),
        "compression": "DEFLATE",
        "compression_level": level,
        "predictor": 3,
        "dtype": "float32",
        "nodata": -9999.0,
        "tile_size": [profile["blockxsize"], profile["blockysize"]],
        "compression_threads": effective_threads,
        "compression_threads_note": (
            "explicit GDAL compression workers" if mode == "band"
            else "GDAL default or inherited configuration"
        ),
        "bigtiff": profile["BIGTIFF"],
        "python_writers": 1,
        "reference_gcp_warp_unchanged": True,
    }
    return profile, storage


@contextmanager
def open_s3_writer(path: str | Path, profile: Mapping[str, Any]) -> Iterator[Any]:
    """Open one writer and separately time close/flush, including on errors.

    write() may buffer data or enqueue compression. Finalization therefore
    belongs in the report too. close() waits for GDAL work; it does not promise
    an OS-level fsync or a physically durable disk flush.
    """
    started = time.perf_counter()
    destination = None
    try:
        destination = rasterio.open(path, "w", **dict(profile))
    finally:
        record_timing(
            "package_open", started, time.perf_counter() - started,
            mission="S3", successful=destination is not None,
        )
    try:
        yield destination
    finally:
        started = time.perf_counter()
        try:
            destination.close()
        finally:
            record_timing(
                "package_finalize", started, time.perf_counter() - started,
                mission="S3",
            )


def verify_s3_writer_output(
    path: str | Path, grid: Mapping[str, Any], band_names: list[str],
    storage: Mapping[str, Any],
) -> None:
    """Check the closed temporary TIFF before the packager publishes it.

    This is a grid/layout check, not full pixel-equivalence validation. Full
    equality against the old writer is covered by the accompanying tests.
    """
    started = time.perf_counter()
    try:
        with rasterio.open(path) as check:
            errors: list[str] = []
            checks = {
                "band count": check.count == 21 == len(band_names),
                "band order": check.descriptions == tuple(band_names),
                "CRS": check.crs == grid["crs"],
                "transform": check.transform == grid["transform"],
                "dimensions": (check.width, check.height) == (int(grid["width"]), int(grid["height"])),
                "dtype": all(value == "float32" for value in check.dtypes),
                "NoData": check.nodata == -9999.0,
                "compression": check.compression is not None and check.compression.value.upper() == "DEFLATE",
                "interleave": check.profile.get("interleave") == storage["interleave"],
            }
            errors.extend(name for name, valid in checks.items() if not valid)
            if errors:
                raise RuntimeError("S3 output verification failed: " + ", ".join(errors))
    finally:
        record_timing("package_verify", started, time.perf_counter() - started, mission="S3")
