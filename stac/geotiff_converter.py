from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rasterio
from tqdm import tqdm


class GeoTiffConversionError(RuntimeError):
    """Raised when JP2 to GeoTIFF conversion fails."""


def is_jp2_file(path: str | Path) -> bool:
    """
    Return True if the path looks like a JPEG 2000 file.
    """
    return Path(path).suffix.lower() in {".jp2", ".j2k", ".j2c"}

def is_geotiff_file(path: str | Path) -> bool:
    """
    Return True if the path looks like an existing GeoTIFF file.
    """
    return Path(path).suffix.lower() in {".tif", ".tiff"}

def build_geotiff_output_path(source_path: str | Path) -> Path:
    """
    Build an in-place GeoTIFF path from a JP2 path.

    Example:
        output/downloads/sentinel-2-l2a/.../B04.jp2

    becomes:
        output/downloads/sentinel-2-l2a/.../B04.tif
    """
    return Path(source_path).with_suffix(".tif")


def convert_jp2_to_geotiff(
    input_path: str | Path,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    compress: str = "deflate",
    delete_source: bool = True,
) -> dict[str, Any]:
    """
    Convert one JP2 file to GeoTIFF.

    By default:
    - writes the .tif next to the .jp2
    - deletes the .jp2 after successful conversion
    """
    input_path = Path(input_path)

    if output_path is None:
        output_path = build_geotiff_output_path(input_path)
    else:
        output_path = Path(output_path)

    if not input_path.exists():
        raise GeoTiffConversionError(f"Input file does not exist: {input_path}")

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
            profile = src.profile.copy()

            profile.update(
                driver="GTiff",
                compress=compress,
                tiled=True,
                BIGTIFF="IF_SAFER",
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                for band_index in range(1, src.count + 1):
                    dst.write(src.read(band_index), band_index)

    except Exception as exc:
        raise GeoTiffConversionError(
            f"Failed to convert {input_path} to {output_path}: {exc}"
        ) from exc

    source_deleted = False

    if delete_source and output_path.exists():
        input_path.unlink()
        source_deleted = True

    return {
        "status": "converted",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size if output_path.exists() else None,
        "source_deleted": source_deleted,
    }


def convert_one_download_result(
    result: dict[str, Any],
    overwrite: bool,
    delete_source: bool,
) -> dict[str, Any]:
    """
    Determine/perform the conversion outcome for one download result.
    Pure per-item logic, safe to call from multiple threads concurrently
    (each call touches only its own input/output file paths).
    """
    if result.get("status") not in {"downloaded", "skipped_existing"}:
        return {
            "status": "skipped_download_failed",
            "download_status": result.get("status"),
            "input_path": result.get("output_path"),
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
            "error": result.get("error"),
        }

    input_path = result.get("output_path")

    if not input_path:
        return {
            "status": "skipped_not_jp2",
            "input_path": input_path,
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
        }

    if is_geotiff_file(input_path):
        return {
            "status": "converted",
            "input_path": input_path,
            "output_path": input_path,
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
            "asset_name": result.get("asset_name"),
            "source_format": "existing_geotiff",
            "source_deleted": False,
        }

    if not is_jp2_file(input_path):
        return {
            "status": "skipped_not_jp2",
            "input_path": input_path,
            "asset_name": result.get("asset_name"),
            "collection": result.get("collection"),
            "date": result.get("date"),
            "item_id": result.get("item_id"),
        }

    output_path = build_geotiff_output_path(input_path)

    try:
        conversion_result = convert_jp2_to_geotiff(
            input_path=input_path,
            output_path=output_path,
            overwrite=overwrite,
            delete_source=delete_source,
        )

        conversion_result.update(
            {
                "collection": result.get("collection"),
                "date": result.get("date"),
                "item_id": result.get("item_id"),
                "asset_name": result.get("asset_name"),
            }
        )

        return conversion_result

    except Exception as exc:
        return {
            "status": "failed",
            "input_path": input_path,
            "output_path": str(output_path),
            "asset_name": result.get("asset_name"),
            "error": str(exc),
        }


def _is_real_jp2_conversion_candidate(result: dict[str, Any]) -> bool:
    return (
        result.get("status") in {"downloaded", "skipped_existing"}
        and is_jp2_file(result.get("output_path") or "")
    )


def convert_download_results_to_geotiffs(
    download_results: list[dict[str, Any]],
    overwrite: bool = False,
    delete_source: bool = True,
    verbose: bool = False,
    max_workers: int = 1,
) -> list[dict[str, Any]]:
    """
    Convert downloaded JP2 files in-place to GeoTIFF.

    Non-JP2 files are skipped.

    max_workers > 1 converts files concurrently via a thread pool (each file
    is independent; rasterio/GDAL release the GIL during the actual decode/
    encode work, so real speedup is possible here, not just for I/O).
    """
    if verbose:
        jp2_count = sum(
            1 for r in download_results if _is_real_jp2_conversion_candidate(r)
        )
        pbar = tqdm(
            total=jp2_count,
            desc="  Converting JP2→GeoTIFF",
            unit="file",
            leave=True,
        )
    else:
        pbar = None

    conversion_results: list[dict[str, Any]] = []

    if max_workers <= 1:
        for result in download_results:
            conversion_result = convert_one_download_result(
                result=result,
                overwrite=overwrite,
                delete_source=delete_source,
            )
            conversion_results.append(conversion_result)

            if pbar is not None and _is_real_jp2_conversion_candidate(result):
                pbar.update(1)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    convert_one_download_result,
                    result,
                    overwrite,
                    delete_source,
                )
                for result in download_results
            ]
            future_is_real = {
                futures[i]: _is_real_jp2_conversion_candidate(download_results[i])
                for i in range(len(futures))
            }
            for future in as_completed(futures):
                conversion_results.append(future.result())
                if pbar is not None and future_is_real[future]:
                    pbar.update(1)

    if pbar is not None:
        pbar.close()

    return conversion_results