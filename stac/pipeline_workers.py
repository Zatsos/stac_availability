"""NetCDF worker targets. Each worker is a separate spawned process."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


def _clip_netcdf_atomic(path: Path, window: dict[str, int], bbox: list[float],
                        overwrite: bool, delete_source: bool) -> dict[str, Any]:
    import netCDF4
    from stac.netcdf_clipper import clip_netcdf_file, window_to_dim_slices
    final = path.with_name(path.stem + "_clipped.nc")
    marker = json.dumps(bbox)
    if final.is_file() and not overwrite:
        try:
            with netCDF4.Dataset(final, "r") as previous:
                matches = (getattr(previous, "stac_pipeline_bbox", None) == marker
                           and getattr(previous, "stac_pipeline_window", None) == json.dumps(window, sort_keys=True))
            if matches:
                if delete_source:
                    path.unlink()
                return {"status": "skipped_existing", "input_path": str(path),
                        "output_path": str(final), "source_deleted": delete_source}
        except (OSError, RuntimeError):
            pass
    temporary = final.with_name(f".{final.stem}.{uuid.uuid4().hex}.tmp.nc")
    try:
        result = clip_netcdf_file(path, dim_slices=window_to_dim_slices(window),
                                 output_path=temporary, overwrite=True, delete_source=False)
        if result.get("status") != "clipped":
            raise RuntimeError(result.get("error", f"Could not clip {path}."))
        with netCDF4.Dataset(temporary, "a") as dataset:
            dataset.setncattr("stac_pipeline_bbox", marker)
            dataset.setncattr("stac_pipeline_window", json.dumps(window, sort_keys=True))
        temporary.replace(final)
        if delete_source:
            path.unlink()
        return {"status": "clipped", "input_path": str(path),
                "output_path": str(final), "source_deleted": delete_source}
    finally:
        temporary.unlink(missing_ok=True)


def process_olci_task(task: dict[str, Any]) -> dict[str, Any]:
    """Plan OLCI geolocation once and clip NetCDFs with detailed timings."""
    from stac.netcdf_clipper import compute_bbox_window, read_lat_lon_arrays

    task_started = time.perf_counter()
    row = task["download"]
    path = Path(str(row.get("output_path") or ""))
    context = {key: row.get(key) for key in ("collection", "date", "item_id", "asset_name")}
    context.update(product_dir=str(path.parent), strategy="olci_dependency_pipeline")
    window = task.get("window")
    result: dict[str, Any]
    timing_events: list[dict[str, Any]] = []

    try:
        if task["kind"] == "olci_geo":
            geo_started = time.perf_counter()
            latitude, longitude = read_lat_lon_arrays(path)
            window = compute_bbox_window(latitude, longitude, task["bbox"], pad_pixels=0)
            del latitude, longitude
            timing_events.append({
                "stage": "s3_geolocation",
                "start": geo_started,
                "duration": time.perf_counter() - geo_started,
            })

        if window is None:
            result = {
                "status": "skipped_no_bbox_overlap",
                "input_path": str(path),
                "source_deleted": False,
                **context,
            }
        else:
            clip_started = time.perf_counter()
            result = _clip_netcdf_atomic(
                path, window, task["bbox"], task["overwrite"], True
            )
            timing_events.append({
                "stage": "netcdf_clip",
                "start": clip_started,
                "duration": time.perf_counter() - clip_started,
            })
            result.update(context, bbox_window=window)
    except Exception as exc:
        result = {"status": "failed", "input_path": str(path), "error": str(exc), **context}

    return {
        "netcdf_clip": result,
        "window": window,
        "timing_events": timing_events,
        "timing_start": task_started,
        "timing_seconds": time.perf_counter() - task_started,
    }
