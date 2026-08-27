from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rasterio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from rasterio.io import MemoryFile
from tqdm import tqdm
import re


class RasterClipError(RuntimeError):
    """Raised when raster clipping fails."""


def is_geotiff_file(path: str | Path) -> bool:
    """
    Return True if the path looks like a GeoTIFF file.
    """
    return Path(path).suffix.lower() in {".tif", ".tiff"}


def is_already_clipped(path: str | Path) -> bool:
    """
    Return True if a raster's stem already ends in "_clipped", i.e. it was
    already produced by clip_geotiff_to_bbox and should not be clipped again.
    """
    return Path(path).stem.endswith("_clipped")


def build_clipped_output_path(raster_path: str | Path) -> Path:
    """
    Build the final clipped raster path.

    Sentinel-2 band names are shortened:

        T35SLV_20260610T085559_B02_10m.tif
        -> B02_10m_clipped.tif

        T35SLV_20260610T085559_B02.tif
        -> B02_clipped.tif

    Sentinel-1 measurement names are shortened:

        s1a-iw-grd-vh-20260302t161448-20260302t161513-063451-07f8af-002-cog.tiff
        -> s1a-iw-grd-vh_clipped.tiff
    """
    raster_path = Path(raster_path)
    stem = raster_path.stem

    sentinel2_match = re.match(
        r"^T[0-9]{2}[A-Z]{3}_\d{8}T\d{6}_(.+)$",
        stem,
    )

    if sentinel2_match:
        stem = sentinel2_match.group(1)

    sentinel1_match = re.match(
        r"^(s1[a-z0-9]+-[a-z0-9]+-grd-(vv|vh|hh|hv))(?:-.*)?$",
        stem,
        flags=re.IGNORECASE,
    )

    if sentinel1_match:
        stem = sentinel1_match.group(1).lower()

    return raster_path.with_name(f"{stem}_clipped{raster_path.suffix}")


def bbox_to_geojson_polygon(bbox: list[float]) -> dict[str, Any]:
    """
    Convert EPSG:4326 bbox to a GeoJSON polygon.

    bbox format:
        [min_lon, min_lat, max_lon, max_lat]
    """
    min_lon, min_lat, max_lon, max_lat = bbox

    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }

def open_raster_with_gcp_warp_if_needed(input_path: Path) -> MemoryFile | None:
    """
    Warp a raster with GCPs into an in-memory EPSG:4326 GeoTIFF.

    Sentinel-1 GRD measurement TIFFs may have:
        - no src.crs
        - identity transform
        - valid GCPs in EPSG:4326

    rasterio.mask cannot safely clip such rasters directly, so we first warp
    them using the embedded GCPs.
    """
    with rasterio.open(input_path) as src:
        gcps, gcp_crs = src.gcps

        if src.crs is not None:
            return None

        if not gcps or gcp_crs is None:
            return None

        dst_crs = "EPSG:4326"

        transform, width, height = calculate_default_transform(
            src_crs=gcp_crs,
            dst_crs=dst_crs,
            width=src.width,
            height=src.height,
            gcps=gcps,
        )

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            crs=dst_crs,
            transform=transform,
            width=width,
            height=height,
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )

        # Remove GCP metadata from the warped output profile.
        profile.pop("gcps", None)
        profile.pop("gcp_crs", None)

        memory_file = MemoryFile()

        with memory_file.open(**profile) as dst:
            for band_index in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_index),
                    destination=rasterio.band(dst, band_index),
                    src_crs=gcp_crs,
                    gcps=gcps,
                    dst_crs=dst_crs,
                    dst_transform=transform,
                    resampling=Resampling.nearest,
                )

        return memory_file

def clip_geotiff_to_bbox(
    input_path: str | Path,
    bbox: list[float],
    output_path: str | Path | None = None,
    overwrite: bool = False,
    delete_source: bool = True,
    target_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Clip a GeoTIFF to an EPSG:4326 bbox.

    Supports:
        - normal GeoTIFFs with CRS + affine transform
        - Sentinel-1 GRD TIFFs with GCPs but no direct CRS
    """
    input_path = Path(input_path)

    if output_path is None:
        output_path = build_clipped_output_path(input_path)
    else:
        output_path = Path(output_path)

    if not input_path.exists():
        raise RasterClipError(f"Input raster does not exist: {input_path}")

    if output_path.exists() and not overwrite:
        source_deleted = False

        if delete_source and input_path.exists():
            input_path.unlink()
            source_deleted = True

        return {
            "status": "skipped_existing",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "source_deleted": source_deleted,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # For cross-sensor alignment (Sentinel-1 -> Sentinel-2), reproject the
    # original Sentinel-1 measurement directly onto the exact external grid.
    # This avoids the older two-step GCP -> EPSG:4326 -> target-grid warp.
    if target_grid is not None:
        try:
            dst_crs = rasterio.crs.CRS.from_user_input(target_grid["crs"])
            raw_transform = target_grid["transform"]
            dst_transform = (
                raw_transform
                if isinstance(raw_transform, rasterio.Affine)
                else rasterio.Affine(*[float(v) for v in raw_transform][:6])
            )
            dst_width = int(target_grid["width"])
            dst_height = int(target_grid["height"])
            if dst_width <= 0 or dst_height <= 0:
                raise ValueError("target_grid width/height must be positive")

            with rasterio.open(input_path) as src:
                gcps, gcp_crs = src.gcps
                if src.crs is None and (not gcps or gcp_crs is None):
                    raise RasterClipError(
                        f"Raster has neither CRS nor usable GCPs: {input_path}"
                    )

                dtype = src.dtypes[0]
                dst_nodata = src.nodata if src.nodata is not None else 0
                profile = src.profile.copy()
                profile.pop("gcps", None)
                profile.pop("gcp_crs", None)
                profile.update(
                    driver="GTiff",
                    crs=dst_crs,
                    transform=dst_transform,
                    width=dst_width,
                    height=dst_height,
                    count=src.count,
                    dtype=dtype,
                    nodata=dst_nodata,
                    compress="deflate",
                    tiled=bool(dst_width >= 16 and dst_height >= 16),
                    BIGTIFF="IF_SAFER",
                )
                if profile["tiled"]:
                    profile["blockxsize"] = 256
                    profile["blockysize"] = 256
                else:
                    profile.pop("blockxsize", None)
                    profile.pop("blockysize", None)

                with rasterio.open(output_path, "w", **profile) as dst:
                    for band_index in range(1, src.count + 1):
                        kwargs = dict(
                            source=rasterio.band(src, band_index),
                            destination=rasterio.band(dst, band_index),
                            dst_crs=dst_crs,
                            dst_transform=dst_transform,
                            dst_nodata=dst_nodata,
                            resampling=Resampling.nearest,
                        )
                        if src.crs is not None:
                            kwargs.update(
                                src_crs=src.crs,
                                src_transform=src.transform,
                                src_nodata=src.nodata,
                            )
                        else:
                            kwargs.update(
                                src_crs=gcp_crs,
                                gcps=gcps,
                                src_nodata=src.nodata,
                            )
                        reproject(**kwargs)

            source_deleted = False
            if delete_source and output_path.exists():
                input_path.unlink()
                source_deleted = True
            return {
                "status": "clipped",
                "input_path": str(input_path),
                "output_path": str(output_path),
                "source_deleted": source_deleted,
                "aligned_to_target_grid": True,
            }
        except Exception as exc:
            raise RasterClipError(
                f"Failed to project {input_path} directly to target grid: {exc}"
            ) from exc

    memory_file = None

    try:
        memory_file = open_raster_with_gcp_warp_if_needed(input_path)

        if memory_file is not None:
            src_context = memory_file.open()
        else:
            src_context = rasterio.open(input_path)

        with src_context as src:
            if src.crs is None:
                raise RasterClipError(
                    f"Raster has no CRS and no usable GCP fallback: {input_path}"
                )

            raster_bbox = transform_bounds(
                "EPSG:4326",
                src.crs,
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                densify_pts=21,
            )

            min_x, min_y, max_x, max_y = raster_bbox

            geometry = {
                "type": "Polygon",
                "coordinates": [
                    [
                        [min_x, min_y],
                        [max_x, min_y],
                        [max_x, max_y],
                        [min_x, max_y],
                        [min_x, min_y],
                    ]
                ],
            }

            clipped_data, clipped_transform = mask(
                src,
                [geometry],
                crop=True,
                nodata=src.nodata,
            )

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                height=clipped_data.shape[1],
                width=clipped_data.shape[2],
                transform=clipped_transform,
                compress="deflate",
                tiled=True,
                BIGTIFF="IF_SAFER",
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(clipped_data)

    except Exception as exc:
        raise RasterClipError(
            f"Failed to clip {input_path} to bbox {bbox}: {exc}"
        ) from exc

    finally:
        if memory_file is not None:
            memory_file.close()

    source_deleted = False

    if delete_source and output_path.exists():
        input_path.unlink()
        source_deleted = True

    return {
        "status": "clipped",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "source_deleted": source_deleted,
    }

def _is_real_clip_candidate(result: dict[str, Any]) -> bool:
    return (
        result.get("status") in {"converted", "skipped_existing"}
        and is_geotiff_file(result.get("output_path") or "")
    )


def clip_one_conversion_result(
    result: dict[str, Any],
    bbox: list[float],
    overwrite: bool,
    delete_source: bool,
    target_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Determine/perform the clip outcome for one conversion result. Pure
    per-item logic, safe to call from multiple threads concurrently (each
    call touches only its own input/output file paths).
    """
    if result.get("status") not in {"converted", "skipped_existing"}:
        return {
            "status": "skipped_not_converted",
            "conversion_status": result.get("status"),
            "input_path": result.get("output_path") or result.get("input_path"),
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
        }

    input_path = result.get("output_path")

    if not input_path or not is_geotiff_file(input_path):
        return {
            "status": "skipped_not_geotiff",
            "input_path": input_path,
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
        }

    if is_already_clipped(input_path):
        return {
            "status": "already_clipped",
            "input_path": input_path,
            "output_path": input_path,
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
            "asset_name": result.get("asset_name"),
            "source_deleted": False,
        }

    try:
        clip_result = clip_geotiff_to_bbox(
            input_path=input_path,
            bbox=bbox,
            overwrite=overwrite,
            delete_source=delete_source,
            target_grid=target_grid,
        )

        clip_result.update(
            {
                "collection": result.get("collection"),
                "date": result.get("date"),
                "item_id": result.get("item_id"),
                "asset_name": result.get("asset_name"),
            }
        )

        return clip_result

    except Exception as exc:
        return {
            "status": "failed",
            "input_path": input_path,
            "output_path": str(build_clipped_output_path(input_path)),
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
            "error": str(exc),
        }


def clip_conversion_results_to_bbox(
    conversion_results: list[dict[str, Any]],
    bbox: list[float],
    overwrite: bool = False,
    delete_source: bool = True,
    verbose: bool = False,
    max_workers: int = 1,
    target_grid: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Clip converted GeoTIFF files from conversion_results.

    Only conversion rows with status 'converted' or 'skipped_existing' are considered.
    Non-GeoTIFF rows are skipped.

    max_workers > 1 clips files concurrently via a thread pool (each file is
    independent; rasterio/GDAL release the GIL during the actual mask/warp
    work, so real speedup is possible here, not just for I/O).
    """
    if verbose:
        clip_count = sum(1 for r in conversion_results if _is_real_clip_candidate(r))
        pbar = tqdm(
            total=clip_count,
            desc="  Clipping GeoTIFFs to bbox",
            unit="file",
            leave=True,
        )
    else:
        pbar = None

    clip_results: list[dict[str, Any]] = []

    if max_workers <= 1:
        for result in conversion_results:
            clip_result = clip_one_conversion_result(
                result=result,
                bbox=bbox,
                overwrite=overwrite,
                delete_source=delete_source,
                target_grid=target_grid,
            )
            clip_results.append(clip_result)

            if pbar is not None and _is_real_clip_candidate(result):
                pbar.update(1)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    clip_one_conversion_result,
                    result,
                    bbox,
                    overwrite,
                    delete_source,
                    target_grid,
                )
                for result in conversion_results
            ]
            future_is_real = {
                futures[i]: _is_real_clip_candidate(conversion_results[i])
                for i in range(len(futures))
            }
            for future in as_completed(futures):
                clip_results.append(future.result())
                if pbar is not None and future_is_real[future]:
                    pbar.update(1)

    if pbar is not None:
        pbar.close()

    return clip_results


def find_product_root_from_clip_result(row: dict[str, Any]) -> Path | None:
    """
    Infer the shortened local product root from a clip/conversion result.

    Expected Sentinel layout:
        output/downloads/<collection>/<date>/<short_product_folder>/...

    The local product folder is deliberately shorter than the STAC item ID, so
    collection/date path components are preferred over an item-id lookup.
    """
    output_path = row.get("output_path") or row.get("input_path")

    if not output_path:
        return None

    path = Path(output_path)
    parts = path.parts

    collection = str(row.get("collection") or "").strip()
    date = str(row.get("date") or "").strip()

    if collection and date:
        for index, part in enumerate(parts):
            if part.lower() != collection.lower():
                continue

            if index + 2 >= len(parts):
                continue

            if parts[index + 1] != date:
                continue

            return Path(*parts[: index + 3])

    item_id = row.get("item_id")
    if item_id and item_id in parts:
        item_index = parts.index(item_id)
        return Path(*parts[: item_index + 1])

    return path.parent


def write_clip_metadata(
    output_dir: str | Path,
    bbox: list[float],
    collections: list[str],
    start_date: str,
    end_date: str,
    clip_results: list[dict[str, Any]],
) -> list[Path]:
    """
    Write one clip_metadata.json file per product folder.

    This does not modify official Sentinel metadata.
    """
    del output_dir

    results_by_product: dict[Path, list[dict[str, Any]]] = {}

    for row in clip_results:
        product_root = find_product_root_from_clip_result(row)

        if product_root is None:
            continue

        results_by_product.setdefault(product_root, [])
        results_by_product[product_root].append(row)

    metadata_paths: list[Path] = []

    for product_root, product_clip_results in results_by_product.items():
        product_root.mkdir(parents=True, exist_ok=True)

        metadata_path = product_root / "clip_metadata.json"

        item_ids = sorted(
            {
                row.get("item_id")
                for row in product_clip_results
                if row.get("item_id")
            }
        )

        metadata = {
            "clipped": True,
            "clip_mode": "local_after_s3_download",
            "requested_bbox_epsg4326": bbox,
            "collections": collections,
            "start_date": start_date,
            "end_date": end_date,
            "item_ids": item_ids,
            "note": (
                "Original Sentinel metadata files describe the full source product. "
                "Raster outputs were clipped locally to the requested bbox."
            ),
            "counts": {
                "clipped": sum(
                    1 for row in product_clip_results if row["status"] == "clipped"
                ),
                "already_clipped": sum(
                    1
                    for row in product_clip_results
                    if row["status"] == "already_clipped"
                ),
                "skipped_existing": sum(
                    1
                    for row in product_clip_results
                    if row["status"] == "skipped_existing"
                ),
                "skipped_not_converted": sum(
                    1
                    for row in product_clip_results
                    if row["status"] == "skipped_not_converted"
                ),
                "skipped_not_geotiff": sum(
                    1
                    for row in product_clip_results
                    if row["status"] == "skipped_not_geotiff"
                ),
                "failed": sum(
                    1 for row in product_clip_results if row["status"] == "failed"
                ),
            },
            "files": product_clip_results,
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        metadata_paths.append(metadata_path)

    return metadata_paths 