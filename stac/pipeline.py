"""Bounded download -> preprocessing scheduler for normal mission packages.

Rasterio and NetCDF handles stay inside compute workers. Only paths, small
metadata, and completion records cross process boundaries. S3 geolocation
files are scheduled first; radiance clipping waits for their source window.
The hypercube and selection policy are not involved in this module.
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from stac.pipeline_runtime import PipelineSettings, initialize_worker, record_timing


@dataclass
class PipelineResult:
    download_results: list[dict[str, Any]] = field(default_factory=list)
    conversion_results: list[dict[str, Any]] = field(default_factory=list)
    clip_results: list[dict[str, Any]] = field(default_factory=list)
    netcdf_clip_results: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _download_record(record: dict[str, Any], overwrite: bool, client: Any,
                     download: Callable | None) -> dict[str, Any]:
    from boto3.s3.transfer import TransferConfig
    from stac.s3_downloader import download_s3_object
    function = download or download_s3_object
    started = time.perf_counter()
    try:
        transfer = TransferConfig(use_threads=False, preferred_transfer_client="classic")
    except TypeError:
        # Older boto3 versions predate the optional CRT transfer client.
        transfer = TransferConfig(use_threads=False)
    try:
        result = function(
            bucket=record["bucket"], key=record["key"],
            output_path=Path(record["output_path"]), overwrite=overwrite,
            total_size=record.get("size_bytes"), verbose=False, journal=None,
            s3_client=client,
            transfer_config=transfer,
        )
    except Exception as exc:
        result = {"status": "failed", "output_path": str(record["output_path"]),
                  "bucket": record.get("bucket"), "key": record.get("key"), "error": str(exc)}
    result.update({key: record.get(key) for key in
                   ("collection", "date", "item_id", "asset_name", "product_prefix")})
    result["_timing_start"] = started
    result["_timing_seconds"] = time.perf_counter() - started
    return result


def _context_failure(row: dict[str, Any], message: str) -> dict[str, Any]:
    return {"status": "failed", "input_path": row.get("output_path"), "error": message,
            **{key: row.get(key) for key in ("collection", "date", "item_id", "asset_name")}}


def run_manifest_pipeline(
    manifest: list[dict[str, Any]], bbox: list[float], *, overwrite: bool = False,
    convert_to_geotiff: bool = True, clip_to_bbox: bool = True,
    delete_source_jp2: bool = True, delete_full_raster_after_clip: bool = True,
    max_workers: int = 4, verbose: bool = False, journal: Any = None,
    sentinel1_target_grid: dict[str, Any] | None = None,
    olci_clipping: bool = False, settings: PipelineSettings | None = None,
    s3_client: Any = None, download_function: Callable | None = None,
) -> PipelineResult:
    """Overlap transfers and preprocessing with task-count AND byte backpressure.

    pending_download_mb limits ESTIMATED unprocessed source bytes, not all
    disk/RAM usage. One oversized object is admitted when otherwise idle.
    The inputs and outputs must be in a job-specific workspace. No live
    credential, journal, or GDAL object is sent to a compute process.
    """
    from stac.pipeline_workers import process_olci_task
    from stac.raster_pipeline import process_raster_task
    from tqdm import tqdm
    settings = settings or PipelineSettings.from_env(max_workers)
    if not manifest:
        return PipelineResult(metrics={"pipeline_wall_seconds": 0.0, "files": 0})
    seen: set[str] = set()
    for row in manifest:
        path = str(Path(row["output_path"]).resolve()).casefold()
        if path in seen:
            raise ValueError(f"Manifest has duplicate output paths: {row['output_path']}")
        seen.add(path)
    owns_client = s3_client is None and download_function is None
    if owns_client:
        from stac.s3_client import create_cdse_s3_client
        s3_client = create_cdse_s3_client()

    def group(index: int) -> str:
        return str(Path(manifest[index]["output_path"]).resolve().parent)

    def is_geo(index: int) -> bool:
        return Path(manifest[index]["output_path"]).name.lower() == "geo_coordinates.nc"

    geo_indices = {group(index): index for index in range(len(manifest)) if is_geo(index)}
    pending = sorted(range(len(manifest)), key=lambda index: (0 if olci_clipping and is_geo(index) else 1, index))
    active: set[int] = set()
    sizes: dict[int, int] = {}
    reserved = 0
    peak_reserved = peak_active = 0
    downloads: dict[int, dict[str, Any]] = {}
    processed: dict[int, dict[str, Any]] = {}
    waiting: list[int] = []
    geo_windows: dict[str, dict[str, int] | None] = {}
    geo_errors: dict[str, str] = {}
    download_futures: dict[Any, int] = {}
    process_futures: dict[Any, tuple[int, str]] = {}
    start = time.perf_counter()
    bar = tqdm(total=len(manifest), desc="  Pipeline completed", unit="file", disable=not verbose)
    compute_pool = None

    def finish(index: int) -> None:
        nonlocal reserved
        active.discard(index)
        reserved -= sizes.pop(index, 0)
        bar.update(1)

    try:
        if convert_to_geotiff or olci_clipping:
            compute_pool = ProcessPoolExecutor(
                max_workers=settings.process_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker, initargs=(settings,),
            )
        with ThreadPoolExecutor(max_workers=settings.download_workers,
                                thread_name_prefix="stac-download") as io_pool:
            while pending or active:
                # Launch transfers only when both the count and estimated byte budgets permit.
                while pending and len(download_futures) < settings.download_workers and len(active) < settings.max_in_flight:
                    index = pending[0]
                    amount = max(0, int(manifest[index].get("size_bytes") or 0))
                    if active and reserved + amount > settings.pending_download_mb * 1024**2:
                        break
                    pending.pop(0)
                    active.add(index)
                    sizes[index] = amount
                    reserved += amount
                    peak_reserved = max(peak_reserved, reserved)
                    peak_active = max(peak_active, len(active))
                    future = io_pool.submit(_download_record, manifest[index], overwrite,
                                            s3_client, download_function)
                    download_futures[future] = index

                # Feed CPU workers. Unready radiance files stay in the bounded staging queue.
                for index in list(waiting):
                    if len(process_futures) >= settings.process_workers:
                        break
                    row = downloads[index]
                    suffix = Path(str(row.get("output_path") or "")).suffix.lower()
                    task = dict(download=row, settings=settings, bbox=bbox, overwrite=overwrite)
                    if olci_clipping and suffix == ".nc":
                        key = group(index)
                        kind = "olci_geo" if is_geo(index) else "olci_band"
                        if kind == "olci_band":
                            error = geo_errors.get(key)
                            if key not in geo_indices:
                                error = "Product manifest contains no geo_coordinates.nc dependency."
                            if error:
                                processed[index] = {"netcdf_clip": _context_failure(row, error)}
                                waiting.remove(index)
                                finish(index)
                                continue
                            if key not in geo_windows:
                                continue
                        task.update(kind=kind, window=geo_windows.get(key))
                        function = process_olci_task
                    elif convert_to_geotiff:
                        kind = "raster"
                        task.update(convert=True, clip=clip_to_bbox,
                                    delete_jp2=delete_source_jp2, delete_full=delete_full_raster_after_clip,
                                    target_grid=(sentinel1_target_grid if str(row.get("collection", "")).startswith("sentinel-1") else None))
                        function = process_raster_task
                    else:
                        processed[index] = {}
                        waiting.remove(index)
                        finish(index)
                        continue
                    waiting.remove(index)
                    process_futures[compute_pool.submit(function, task)] = (index, kind)

                futures = set(download_futures) | set(process_futures)
                if not futures:
                    if waiting:
                        raise RuntimeError("Pipeline dependency deadlock: a geolocation result is missing.")
                    if pending:
                        continue
                    break
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    if future in download_futures:
                        index = download_futures.pop(future)
                        row = future.result()
                        record_timing("download", row.pop("_timing_start"), row.pop("_timing_seconds"),
                                      asset=manifest[index].get("asset_name"), status=row.get("status"))
                        downloads[index] = row
                        if row.get("status") == "failed":
                            if olci_clipping and is_geo(index):
                                geo_errors[group(index)] = "Geolocation download failed: " + str(row.get("error"))
                            failure = _context_failure(row, str(row.get("error")))
                            processed[index] = ({"netcdf_clip": failure} if olci_clipping
                                                else {"conversion": {**failure, "status": "skipped_download_failed"},
                                                      "clip": {**failure, "status": "skipped_download_failed"}})
                            finish(index)
                        else:
                            if journal is not None and row.get("status") == "downloaded":
                                journal.mark_completed(manifest[index]["key"], row["output_path"])
                            if convert_to_geotiff or (olci_clipping and Path(row["output_path"]).suffix.lower() == ".nc"):
                                waiting.append(index)
                            else:
                                processed[index] = {}
                                finish(index)
                    else:
                        index, kind = process_futures.pop(future)
                        # Broken workers are not treated as successful skipped files.
                        result = future.result()
                        processed[index] = result
                        worker_events = list(result.get("timing_events") or [])
                        if worker_events:
                            for event in worker_events:
                                record_timing(
                                    str(event.get("stage") or "preprocess"),
                                    float(event.get("start", time.perf_counter())),
                                    float(event.get("duration", 0.0)),
                                    asset=manifest[index].get("asset_name"),
                                    collection=manifest[index].get("collection"),
                                )
                        else:
                            # Backward-compatible fallback for workers without
                            # detailed timing metadata.
                            record_timing(
                                "netcdf_clip" if kind.startswith("olci") else "convert_clip",
                                result.get("timing_start", time.perf_counter()),
                                result.get("timing_seconds", 0.0),
                                asset=manifest[index].get("asset_name"),
                            )
                        if kind == "olci_geo":
                            if result.get("netcdf_clip", {}).get("status") == "failed":
                                geo_errors[group(index)] = str(result["netcdf_clip"].get("error"))
                            else:
                                geo_windows[group(index)] = result.get("window")
                        finish(index)
    finally:
        if compute_pool is not None:
            compute_pool.shutdown(wait=True, cancel_futures=True)
        bar.close()
        if owns_client and hasattr(s3_client, "close"):
            s3_client.close()

    ordered = [processed[index] for index in range(len(manifest))]
    return PipelineResult(
        download_results=[downloads[index] for index in range(len(manifest))],
        conversion_results=[r["conversion"] for r in ordered if r.get("conversion") is not None],
        clip_results=[r["clip"] for r in ordered if r.get("clip") is not None],
        netcdf_clip_results=[r["netcdf_clip"] for r in ordered if r.get("netcdf_clip") is not None],
        metrics={"mode": "optimized", "pipeline_wall_seconds": time.perf_counter() - start,
                 "files": len(manifest), "peak_in_flight_files": peak_active,
                 "peak_estimated_unprocessed_source_bytes": peak_reserved,
                 "download_workers": settings.download_workers, "process_workers": settings.process_workers,
                 "source_byte_limit_is_not_total_disk_or_ram_limit": True},
    )
