from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_bounds


class RasterClipError(RuntimeError):
    """Raised when raster clipping fails."""


def is_geotiff_file(path: str | Path) -> bool:
    """
    Return True if the path looks like a GeoTIFF file.
    """
    return Path(path).suffix.lower() in {".tif", ".tiff"}


def build_clipped_output_path(raster_path: str | Path) -> Path:
    """
    Build the final clipped raster path.

    Example:
        B04_10m.tif -> B04_10m_clipped.tif
    """
    raster_path = Path(raster_path)
    return raster_path.with_name(f"{raster_path.stem}_clipped{raster_path.suffix}")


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


def clip_geotiff_to_bbox(
    input_path: str | Path,
    bbox: list[float],
    output_path: str | Path | None = None,
    overwrite: bool = False,
    delete_source: bool = True,
) -> dict[str, Any]:
    """
    Clip a GeoTIFF to an EPSG:4326 bbox.

    The source raster can be in any CRS, as long as it has a valid CRS.
    The bbox is transformed into the raster CRS before clipping.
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

    try:
        with rasterio.open(input_path) as src:
            if src.crs is None:
                raise RasterClipError(
                    f"Raster has no CRS and cannot be clipped safely: {input_path}"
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


def clip_conversion_results_to_bbox(
    conversion_results: list[dict[str, Any]],
    bbox: list[float],
    overwrite: bool = False,
    delete_source: bool = True,
) -> list[dict[str, Any]]:
    """
    Clip converted GeoTIFF files from conversion_results.

    Only conversion rows with status 'converted' or 'skipped_existing' are considered.
    Non-GeoTIFF rows are skipped.
    """
    clip_results: list[dict[str, Any]] = []

    for result in conversion_results:
        if result.get("status") not in {"converted", "skipped_existing"}:
            clip_results.append(
                {
                    "status": "skipped_not_converted",
                    "conversion_status": result.get("status"),
                    "input_path": result.get("output_path"),
                    "asset_name": result.get("asset_name"),
                }
            )
            continue

        input_path = result.get("output_path")

        if not input_path or not is_geotiff_file(input_path):
            clip_results.append(
                {
                    "status": "skipped_not_geotiff",
                    "input_path": input_path,
                    "asset_name": result.get("asset_name"),
                }
            )
            continue

        try:
            clip_result = clip_geotiff_to_bbox(
                input_path=input_path,
                bbox=bbox,
                overwrite=overwrite,
                delete_source=delete_source,
            )

            clip_result.update(
                {
                    "collection": result.get("collection"),
                    "date": result.get("date"),
                    "item_id": result.get("item_id"),
                    "asset_name": result.get("asset_name"),
                }
            )

            clip_results.append(clip_result)

        except Exception as exc:
            clip_results.append(
                {
                    "status": "failed",
                    "input_path": input_path,
                    "asset_name": result.get("asset_name"),
                    "error": str(exc),
                }
            )

    return clip_results


def find_product_root_from_clip_result(row: dict[str, Any]) -> Path | None:
    """
    Infer product root folder from a clipped raster path.

    Expected structure:
        output/downloads/<collection>/<date>/<item_id>/...
    """
    output_path = row.get("output_path")

    if not output_path:
        return None

    path = Path(output_path)
    parts = path.parts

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