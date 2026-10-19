"""Windowed raster materialization used by the opt-in acquisition pipeline."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from stac.pipeline_runtime import PipelineSettings


def _copy_tags(source: Any, destination: Any) -> None:
    destination.update_tags(**source.tags())
    for index in range(1, source.count + 1):
        destination.update_tags(index, **source.tags(index))
        description = source.descriptions[index - 1]
        if description:
            destination.set_band_description(index, description)


def _grid_matches(source: Any, grid: dict[str, Any]) -> bool:
    import rasterio
    transform = grid["transform"]
    if not isinstance(transform, rasterio.Affine):
        transform = rasterio.Affine(*list(transform)[:6])
    return (source.crs == rasterio.crs.CRS.from_user_input(grid["crs"])
            and source.transform == transform
            and source.width == int(grid["width"])
            and source.height == int(grid["height"]))


def clip_source_direct(
    input_path: str | Path, output_path: str | Path, bbox: list[float], *,
    overwrite: bool, delete_source: bool, settings: PipelineSettings,
    target_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """JP2/TIFF -> clipped TIFF, with no full-image TIFF or full AOI array.

    Native-grid cropping has the same rectangular, transformed-bbox policy as
    the existing raster_clipper. S1 with an explicit grid warps directly from
    the measurement (affine or GCP), rather than through an EPSG:4326 raster.
    """
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask, geometry_window
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
    from rasterio.windows import Window

    source_path, final = Path(input_path), Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    same_path = source_path.resolve() == final.resolve()
    if final.is_file() and not overwrite and not same_path:
        with rasterio.open(final) as previous:
            previous_ok = previous.tags().get("pipeline_bbox") == json.dumps(bbox)
            previous_ok &= target_grid is None or _grid_matches(previous, target_grid)
            if previous_ok:
                if delete_source:
                    source_path.unlink()
                return {"status": "skipped_existing", "input_path": str(source_path),
                        "output_path": str(final), "source_deleted": delete_source}

    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name(f".{final.stem}.{uuid.uuid4().hex}.tmp.tif")
    try:
        with rasterio.Env(GDAL_NUM_THREADS="1"), ExitStack() as stack:
            original = stack.enter_context(rasterio.open(source_path, sharing=False))
            gcps, gcp_crs = original.gcps
            if original.crs is None and (not gcps or gcp_crs is None):
                raise ValueError(f"Raster has neither a CRS nor usable GCPs: {source_path}")
            profile = original.profile.copy()
            for key in ("gcps", "gcp_crs", "blockxsize", "blockysize", "photometric"):
                profile.pop(key, None)
            profile.update(driver="GTiff", compress="deflate", zlevel=1,
                           tiled=True, blockxsize=256, blockysize=256,
                           interleave="band", BIGTIFF="IF_SAFER")
            if target_grid is not None:
                transform = target_grid["transform"]
                if not isinstance(transform, rasterio.Affine):
                    transform = rasterio.Affine(*list(transform)[:6])
                dtype = np.dtype(original.dtypes[0])
                nodata = original.nodata if original.nodata is not None else 0
                profile.update(crs=target_grid["crs"], transform=transform,
                               width=int(target_grid["width"]), height=int(target_grid["height"]),
                               nodata=nodata, dtype=dtype.name)
                with rasterio.open(temporary, "w", **profile) as dst:
                    for band in range(1, original.count + 1):
                        source_kwargs = dict(src_crs=original.crs, src_transform=original.transform)
                        if original.crs is None:
                            source_kwargs = dict(src_crs=gcp_crs, gcps=gcps)
                        reproject(source=rasterio.band(original, band),
                                  destination=rasterio.band(dst, band),
                                  src_nodata=original.nodata, dst_nodata=nodata,
                                  dst_crs=target_grid["crs"], dst_transform=transform,
                                  resampling=Resampling.nearest, num_threads=1,
                                  warp_mem_limit=settings.warp_memory_mb, **source_kwargs)
                    _copy_tags(original, dst)
                    dst.update_tags(pipeline_bbox=json.dumps(bbox),
                                    preprocessing="source_direct_to_target_grid")
            else:
                source = original
                if original.crs is None:
                    transform, width, height = calculate_default_transform(
                        src_crs=gcp_crs, dst_crs="EPSG:4326", width=original.width,
                        height=original.height, gcps=gcps)
                    source = stack.enter_context(WarpedVRT(
                        original, crs="EPSG:4326", transform=transform,
                        width=width, height=height, resampling=Resampling.nearest,
                        warp_mem_limit=settings.warp_memory_mb))
                left, bottom, right, top = transform_bounds(
                    "EPSG:4326", source.crs, *bbox, densify_pts=21)
                geometry = {"type": "Polygon", "coordinates": [[
                    [left, bottom], [right, bottom], [right, top],
                    [left, top], [left, bottom]]]}
                crop = geometry_window(source, [geometry])
                out_transform = source.window_transform(crop)
                profile.update(width=int(crop.width), height=int(crop.height),
                               transform=out_transform, crs=source.crs,
                               nodata=source.nodata)
                fill_value = source.nodata if source.nodata is not None else 0
                with rasterio.open(temporary, "w", **profile) as dst:
                    for row in range(0, dst.height, settings.block_size):
                        for col in range(0, dst.width, settings.block_size):
                            window = Window(col, row, min(settings.block_size, dst.width - col),
                                            min(settings.block_size, dst.height - row))
                            read_window = Window(crop.col_off + col, crop.row_off + row,
                                                 window.width, window.height)
                            data = source.read(window=read_window, masked=True)
                            outside = geometry_mask([geometry],
                                out_shape=(int(window.height), int(window.width)),
                                transform=dst.window_transform(window), invert=False)
                            # Match rasterio.mask: mask source NoData and outside polygon.
                            block = np.ma.array(data, mask=np.ma.getmaskarray(data) | outside)
                            dst.write(block.filled(fill_value), window=window)
                    _copy_tags(original, dst)
                    dst.update_tags(pipeline_bbox=json.dumps(bbox),
                                    preprocessing="windowed_native_crop_no_full_conversion")
        with rasterio.open(temporary) as check:
            if check.width < 1 or check.height < 1:
                raise RuntimeError("Empty clipped raster.")
            if target_grid is not None and not _grid_matches(check, target_grid):
                raise RuntimeError("Clipped raster failed exact-grid verification.")
        temporary.replace(final)
        removed = False
        if delete_source and not same_path:
            source_path.unlink()
            removed = True
        return {"status": "clipped", "input_path": str(source_path),
                "output_path": str(final), "source_deleted": removed,
                "aligned_to_target_grid": target_grid is not None,
                "full_intermediate_avoided": True}
    finally:
        temporary.unlink(missing_ok=True)


def process_raster_task(task: dict[str, Any]) -> dict[str, Any]:
    """Importable spawn-worker target with detailed stage timings.

    In the optimized direct-crop path, JP2 decode/conversion and AOI clipping
    are intentionally fused. That work is reported as ``clip`` (or
    ``clip_reproject`` when an explicit target grid is supplied) rather than
    inventing a separate conversion time that does not exist on disk.
    """
    from stac.geotiff_converter import convert_one_download_result, is_jp2_file
    from stac.raster_clipper import build_clipped_output_path, clip_one_conversion_result
    import rasterio

    task_started = time.perf_counter()
    row = task["download"]
    path = Path(str(row.get("output_path") or ""))
    settings = task["settings"]
    context = {key: row.get(key) for key in ("collection", "date", "item_id", "asset_name")}
    converted = clipped = None
    timing_events: list[dict[str, Any]] = []

    def timed(stage_name: str, fn):
        started = time.perf_counter()
        value = fn()
        timing_events.append({
            "stage": stage_name,
            "start": started,
            "duration": time.perf_counter() - started,
        })
        return value

    try:
        if not task["convert"]:
            return {"conversion": None, "clip": None, "timing_events": timing_events}

        is_raster = path.suffix.lower() in {".jp2", ".j2k", ".j2c", ".tif", ".tiff"}
        fast_crop = (
            is_raster
            and row.get("status") in {"downloaded", "skipped_existing"}
            and task["clip"]
            and task["delete_full"]
        )

        if fast_crop:
            is_jp2 = is_jp2_file(path)
            target_grid = task.get("target_grid")
            already = path.stem.lower().endswith("_clipped")
            if already:
                with rasterio.open(path) as src:
                    already = target_grid is None or _grid_matches(src, target_grid)

            if already:
                clip_result = {
                    "status": "already_clipped",
                    "input_path": str(path),
                    "output_path": str(path),
                    "source_deleted": False,
                }
            else:
                output = (
                    path
                    if path.stem.lower().endswith("_clipped")
                    else build_clipped_output_path(path.with_suffix(".tif") if is_jp2 else path)
                )
                stage_name = "clip_reproject" if target_grid is not None else "clip"
                clip_result = timed(
                    stage_name,
                    lambda: clip_source_direct(
                        path,
                        output,
                        task["bbox"],
                        overwrite=task["overwrite"],
                        delete_source=task["delete_jp2"] if is_jp2 else task["delete_full"],
                        target_grid=target_grid,
                        settings=settings,
                    ),
                )

            converted = {
                "status": "converted",
                "input_path": str(path),
                "output_path": clip_result["output_path"],
                "source_format": "jp2" if is_jp2 else "existing_geotiff",
                "fused_with_clipping": True,
                **context,
            }
            clipped = {**clip_result, **context}
        else:
            converted = timed(
                "convert",
                lambda: convert_one_download_result(
                    row, task["overwrite"], task["delete_jp2"]
                ),
            )
            if task["clip"]:
                clipped = timed(
                    "clip_reproject" if task.get("target_grid") is not None else "clip",
                    lambda: clip_one_conversion_result(
                        converted,
                        task["bbox"],
                        task["overwrite"],
                        task["delete_full"],
                        target_grid=task.get("target_grid"),
                    ),
                )
    except Exception as exc:
        converted = {"status": "failed", "input_path": str(path), "error": str(exc), **context}
        if task["clip"]:
            clipped = {"status": "failed", "input_path": str(path), "error": str(exc), **context}

    return {
        "conversion": converted,
        "clip": clipped,
        "timing_events": timing_events,
        "timing_start": task_started,
        "timing_seconds": time.perf_counter() - task_started,
    }
