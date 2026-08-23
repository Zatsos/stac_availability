from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from tqdm import tqdm


# Legacy floating-point nodata retained for backward compatibility with
# older packages and downstream code that may still open them.
NODATA_FLOAT32 = -9999.0

# Sentinel-2 packaged stacks are stored losslessly as uint16. Official
# Sentinel-2 L1C/L2A radiometric DNs use 0 for NO_DATA and valid radiometric
# DNs are within 1..32767. SCL (0..11), cloud probability (0..100), and the
# derived valid-data mask (0/1) also fit safely in uint16. 65535 is therefore
# reserved only for target-grid pixels that have no source coverage.
NODATA_UINT16 = 65535
SENTINEL2_PACKAGE_DTYPE = "uint16"


SENTINEL2_L1C_BANDS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]


SENTINEL2_L2A_BANDS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
    "AOT",
    "WVP",
    "SCL",
]


MASK_OR_CLASS_BANDS = {
    "SCL",
    "CLOUD_PROBABILITY",
    "VALID_DATA_MASK",
}


class Sentinel2PackagingError(RuntimeError):
    """Raised when Sentinel-2 packaging fails."""


def normalize_collection(collection: str) -> str:
    collection = collection.lower().strip()

    if collection not in {"sentinel-2-l1c", "sentinel-2-l2a"}:
        raise Sentinel2PackagingError(
            f"Unsupported Sentinel-2 collection for packaging: {collection}"
        )

    return collection


def collection_level(collection: str) -> str:
    collection = normalize_collection(collection)

    if collection == "sentinel-2-l1c":
        return "L1C"

    if collection == "sentinel-2-l2a":
        return "L2A"

    raise Sentinel2PackagingError(f"Unsupported collection: {collection}")


def default_bands_for_collection(collection: str) -> list[str]:
    collection = normalize_collection(collection)

    if collection == "sentinel-2-l1c":
        return SENTINEL2_L1C_BANDS.copy()

    if collection == "sentinel-2-l2a":
        return SENTINEL2_L2A_BANDS.copy()

    raise Sentinel2PackagingError(f"Unsupported collection: {collection}")


def sanitize_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_")


def bbox_hash(bbox: list[float]) -> str:
    bbox_text = "_".join(f"{value:.6f}" for value in bbox)
    return hashlib.sha1(bbox_text.encode("utf-8")).hexdigest()[:10]


def utm_epsg_from_lon_lat(lon: float, lat: float) -> int:
    """
    Return UTM EPSG code for a lon/lat point.

    Northern hemisphere:
        EPSG:326xx

    Southern hemisphere:
        EPSG:327xx
    """
    zone = int((lon + 180.0) // 6.0) + 1

    if lat >= 0:
        return 32600 + zone

    return 32700 + zone


def target_crs_for_bbox(
    bbox: list[float],
    target_epsg: int | None = None,
) -> CRS:
    if target_epsg is not None:
        return CRS.from_epsg(target_epsg)

    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0

    return CRS.from_epsg(
        utm_epsg_from_lon_lat(
            lon=center_lon,
            lat=center_lat,
        )
    )


def build_target_grid(
    bbox: list[float],
    resolution_m: float,
    target_epsg: int | None = None,
) -> dict[str, Any]:
    """
    Build one target grid for the requested bbox.

    The bbox is EPSG:4326.
    The target CRS is a metric projected CRS, usually local UTM.
    """
    if len(bbox) != 4:
        raise Sentinel2PackagingError(
            "bbox must be [min_lon, min_lat, max_lon, max_lat]"
        )

    if resolution_m <= 0:
        raise Sentinel2PackagingError("resolution_m must be positive")

    min_lon, min_lat, max_lon, max_lat = bbox

    if min_lon >= max_lon or min_lat >= max_lat:
        raise Sentinel2PackagingError(
            f"Invalid bbox order: {bbox}"
        )

    target_crs = target_crs_for_bbox(
        bbox=bbox,
        target_epsg=target_epsg,
    )

    left, bottom, right, top = transform_bounds(
        "EPSG:4326",
        target_crs,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        densify_pts=21,
    )

    width = int(math.ceil((right - left) / resolution_m))
    height = int(math.ceil((top - bottom) / resolution_m))

    if width <= 0 or height <= 0:
        raise Sentinel2PackagingError(
            f"Invalid target grid dimensions: width={width}, height={height}"
        )

    transform = from_origin(
        west=left,
        north=top,
        xsize=resolution_m,
        ysize=resolution_m,
    )

    adjusted_right = left + width * resolution_m
    adjusted_bottom = top - height * resolution_m

    return {
        "crs": target_crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": {
            "left": float(left),
            "bottom": float(adjusted_bottom),
            "right": float(adjusted_right),
            "top": float(top),
        },
        "resolution_m": float(resolution_m),
    }



def normalize_target_grid(target_grid: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize/validate an explicit raster grid.

    This is used by the EMSR event workflow to freeze one exact grid for an
    AOI and reuse it for every acquisition date.  The returned ``crs`` and
    ``transform`` values are Rasterio objects, while width/height are ints.
    """
    if not isinstance(target_grid, dict):
        raise Sentinel2PackagingError("target_grid must be a dictionary.")

    required = {"crs", "transform", "width", "height"}
    missing = sorted(required - set(target_grid))
    if missing:
        raise Sentinel2PackagingError(
            "target_grid is missing required field(s): " + ", ".join(missing)
        )

    try:
        crs = CRS.from_user_input(target_grid["crs"])
    except Exception as exc:
        raise Sentinel2PackagingError(
            f"Invalid target_grid CRS: {target_grid.get('crs')!r}"
        ) from exc

    raw_transform = target_grid["transform"]
    if isinstance(raw_transform, Affine):
        transform = raw_transform
    else:
        try:
            values = [float(value) for value in raw_transform]
        except (TypeError, ValueError) as exc:
            raise Sentinel2PackagingError(
                "target_grid transform must contain six numeric affine values."
            ) from exc
        if len(values) < 6:
            raise Sentinel2PackagingError(
                "target_grid transform must contain six affine values."
            )
        transform = Affine(*values[:6])

    try:
        width = int(target_grid["width"])
        height = int(target_grid["height"])
    except (TypeError, ValueError) as exc:
        raise Sentinel2PackagingError(
            "target_grid width/height must be positive integers."
        ) from exc

    if width <= 0 or height <= 0:
        raise Sentinel2PackagingError(
            f"Invalid target_grid dimensions: width={width}, height={height}"
        )

    # The event workflow uses north-up projected grids.  Refuse a rotated or
    # sheared grid instead of silently producing hard-to-audit alignment.
    if not math.isclose(float(transform.b), 0.0, abs_tol=1e-12) or not math.isclose(
        float(transform.d), 0.0, abs_tol=1e-12
    ):
        raise Sentinel2PackagingError(
            "target_grid must be north-up (no affine rotation/shear)."
        )

    resolution_x = abs(float(transform.a))
    resolution_y = abs(float(transform.e))
    if resolution_x <= 0.0 or resolution_y <= 0.0:
        raise Sentinel2PackagingError("target_grid pixel size must be positive.")
    if not math.isclose(resolution_x, resolution_y, rel_tol=0.0, abs_tol=1e-9):
        raise Sentinel2PackagingError(
            "target_grid must use square pixels for Sentinel-2 packaging."
        )

    left = float(transform.c)
    top = float(transform.f)
    right = left + width * float(transform.a)
    bottom = top + height * float(transform.e)

    normalized = {
        "crs": crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": {
            "left": float(min(left, right)),
            "bottom": float(min(bottom, top)),
            "right": float(max(left, right)),
            "top": float(max(bottom, top)),
        },
        "resolution_m": float(target_grid.get("resolution_m") or resolution_x),
    }

    if not math.isclose(
        normalized["resolution_m"], resolution_x, rel_tol=0.0, abs_tol=1e-9
    ):
        raise Sentinel2PackagingError(
            "target_grid resolution_m disagrees with its affine transform."
        )

    return normalized


def target_grid_to_jsonable(target_grid: dict[str, Any]) -> dict[str, Any]:
    """Return a stable JSON-safe representation of a target grid."""
    grid = normalize_target_grid(target_grid)
    return {
        "crs": grid["crs"].to_string(),
        "transform": [float(value) for value in list(grid["transform"])[:6]],
        "width": int(grid["width"]),
        "height": int(grid["height"]),
        "bounds": {
            key: float(value)
            for key, value in grid["bounds"].items()
        },
        "resolution_m": float(grid["resolution_m"]),
    }


def target_grid_fingerprint(target_grid: dict[str, Any]) -> str:
    """Return a compact deterministic ID for CRS/transform/shape."""
    payload = target_grid_to_jsonable(target_grid)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


def target_grids_equal(
    first: dict[str, Any],
    second: dict[str, Any],
) -> bool:
    """Exact pixel-grid equality: CRS, affine transform and array shape."""
    a = normalize_target_grid(first)
    b = normalize_target_grid(second)
    return (
        a["crs"] == b["crs"]
        and a["transform"] == b["transform"]
        and a["width"] == b["width"]
        and a["height"] == b["height"]
    )


def resolve_date_dir(
    input_dir: str | Path,
    collection: str,
    date: str,
) -> Path:
    """
    Resolve the local date folder.

    Supports:
        input_dir = output/downloads
        input_dir = output/downloads/sentinel-2-l2a
        input_dir = output/downloads/sentinel-2-l2a/2026-06-10
    """
    input_path = Path(input_dir)
    collection = normalize_collection(collection)

    if input_path.name == date:
        date_dir = input_path
    elif input_path.name.lower() == collection:
        date_dir = input_path / date
    else:
        date_dir = input_path / collection / date

    if not date_dir.exists():
        raise Sentinel2PackagingError(
            f"Could not find local Sentinel-2 date folder: {date_dir}"
        )

    return date_dir


def is_clipped_geotiff(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
        and path.stem.lower().endswith("_clipped")
    )


def clipped_stem_without_suffix(path: Path) -> str:
    stem = path.stem

    if stem.lower().endswith("_clipped"):
        return stem[:-len("_clipped")]

    return stem


def file_matches_band(path: Path, band: str) -> bool:
    """
    Match cleaned Sentinel-2 clipped filenames.

    Examples:
        B02_clipped.tif
        B02_10m_clipped.tif
        SCL_20m_clipped.tif
        AOT_10m_clipped.tif

    Avoid matching:
        MSK_DETFOO_B02_clipped.tif
        MSK_QUALIT_B02_clipped.tif
    """
    stem = clipped_stem_without_suffix(path).upper()
    band = band.upper()

    if stem == band:
        return True

    if stem.startswith(f"{band}_"):
        return True

    return False


def find_band_files(
    date_dir: Path,
    band: str,
) -> list[Path]:
    files = [
        path
        for path in date_dir.rglob("*")
        if is_clipped_geotiff(path) and file_matches_band(path, band)
    ]

    return sorted(files, key=lambda path: str(path).lower())


def resampling_for_band(band: str) -> Resampling:
    """
    Use nearest-neighbour for every Sentinel-2 layer.

    Reason:
        We want all outputs aligned to the target 10 m grid, but we do not
        want to create interpolated values. Lower-resolution bands are expanded
        onto the 10 m grid by copying the nearest original pixel value.
    """
    del band
    return Resampling.nearest


def resampling_name_for_band(band: str) -> str:
    """
    Return the resampling method name used for metadata.
    """
    del band
    return "nearest"


def default_source_nodata_for_band(
    src: rasterio.io.DatasetReader,
    band: str,
) -> float | int | None:
    """
    Return source NoData value.

    For normal Sentinel-2 spectral/atmospheric bands, 0 is usually safe as
    NoData after SAFE conversion.

    For mask-like files, 0 can be a real class/value, so we should not
    automatically treat 0 as NoData unless the file explicitly says so.

    SCL class 0 is NoData, so keeping 0 as fallback for SCL is acceptable.
    """
    if src.nodata is not None:
        return src.nodata

    band = band.upper()

    if band.startswith("MSK_"):
        return None

    if band == "CLOUD_PROBABILITY":
        # 0 means 0% cloud probability and is a valid pixel value.
        return None

    if band == "SCL":
        return 0

    return 0


def _validate_source_dtype_for_uint16(
    src: rasterio.io.DatasetReader,
    source_path: Path,
    band: str,
) -> None:
    """
    Refuse a silent lossy cast when building uint16 Sentinel-2 packages.

    The CDSE Sentinel-2 JP2 rasters used by this workflow are integer rasters
    (typically uint16 for spectral bands and uint8/uint16 for quality layers).
    If a future input is floating-point, stop with a clear error instead of
    truncating or rounding values.
    """
    dtype = np.dtype(src.dtypes[0])
    if not np.issubdtype(dtype, np.integer):
        raise Sentinel2PackagingError(
            f"Cannot losslessly package non-integer Sentinel-2 source {source_path} "
            f"({band}, dtype={dtype}) as uint16."
        )

    info = np.iinfo(dtype)
    if info.min < 0 or info.max > np.iinfo(np.uint16).max:
        raise Sentinel2PackagingError(
            f"Source dtype {dtype} for {source_path} cannot be represented "
            "losslessly as uint16."
        )


def reproject_one_source_to_target(
    source_path: Path,
    band: str,
    target_grid: dict[str, Any],
) -> np.ndarray:
    """Reproject one integer Sentinel-2 layer without changing its DN values."""
    destination = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_UINT16,
        dtype=np.uint16,
    )

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel2PackagingError(
                f"Source raster has no CRS and cannot be packaged: {source_path}"
            )

        _validate_source_dtype_for_uint16(
            src=src,
            source_path=source_path,
            band=band,
        )

        source_nodata = default_source_nodata_for_band(
            src=src,
            band=band,
        )

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=source_nodata,
            dst_transform=target_grid["transform"],
            dst_crs=target_grid["crs"],
            dst_nodata=NODATA_UINT16,
            resampling=resampling_for_band(band),
        )

    return destination


def valid_pixels(array: np.ndarray) -> np.ndarray:
    """Return valid pixels for both new uint16 and legacy float32 packages."""
    valid = np.isfinite(array)
    valid &= array != NODATA_UINT16
    valid &= array != NODATA_FLOAT32
    return valid


def mosaic_band_to_target(
    band: str,
    source_files: list[Path],
    target_grid: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reproject all source files for one band into the target grid.

    If the bbox intersects multiple Sentinel-2 tiles, this fills the target
    grid from all matching clipped files.
    """
    mosaic = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_UINT16,
        dtype=np.uint16,
    )
    mosaic_valid = np.zeros(
        (target_grid["height"], target_grid["width"]),
        dtype=bool,
    )

    for source_file in source_files:
        projected = reproject_one_source_to_target(
            source_path=source_file,
            band=band,
            target_grid=target_grid,
        )

        projected_valid = valid_pixels(projected)
        fill_mask = projected_valid & ~mosaic_valid

        mosaic[fill_mask] = projected[fill_mask]
        mosaic_valid[fill_mask] = True

    return mosaic, mosaic_valid


def output_base_name(
    collection: str,
    date: str,
    bbox: list[float],
    resolution_m: float,
) -> str:
    level = collection_level(collection)
    hash_value = bbox_hash(bbox)

    return (
        f"S2_{level}_"
        f"{date.replace('-', '')}_"
        f"{int(resolution_m)}m_"
        f"{hash_value}"
    )


def _as_uint16_lossless(array: np.ndarray, band_name: str) -> np.ndarray:
    """Convert an in-memory package layer to uint16 without rounding values."""
    if array.dtype == np.uint16:
        return array

    work = np.asarray(array)

    if np.issubdtype(work.dtype, np.floating):
        # Support legacy internal arrays only when every non-nodata value is
        # already an exact integer. This prevents accidental precision loss.
        legacy_nodata = np.isclose(work, NODATA_FLOAT32)
        finite = np.isfinite(work)
        valid = finite & ~legacy_nodata
        valid_values = work[valid]
        if valid_values.size:
            if np.any(valid_values < 0) or np.any(valid_values >= NODATA_UINT16):
                raise Sentinel2PackagingError(
                    f"Band {band_name} contains values outside the lossless uint16 range."
                )
            if np.any(valid_values != np.floor(valid_values)):
                raise Sentinel2PackagingError(
                    f"Band {band_name} contains non-integer values; refusing a lossy uint16 cast."
                )
        out = np.full(work.shape, NODATA_UINT16, dtype=np.uint16)
        out[valid] = valid_values.astype(np.uint16, copy=False)
        return out

    if np.issubdtype(work.dtype, np.integer):
        if work.size:
            minimum = int(work.min())
            maximum = int(work.max())
            if minimum < 0 or maximum > np.iinfo(np.uint16).max:
                raise Sentinel2PackagingError(
                    f"Band {band_name} cannot be represented losslessly as uint16 "
                    f"(range {minimum}..{maximum})."
                )
        return work.astype(np.uint16, copy=False)

    raise Sentinel2PackagingError(
        f"Unsupported dtype {work.dtype} for Sentinel-2 package band {band_name}."
    )


def write_multiband_geotiff(
    output_path: Path,
    arrays: list[np.ndarray],
    band_names: list[str],
    target_grid: dict[str, Any],
    metadata: dict[str, Any],
    overwrite: bool = False,
) -> Path:
    if output_path.exists() and not overwrite:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    profile = {
        "driver": "GTiff",
        "height": target_grid["height"],
        "width": target_grid["width"],
        "count": len(arrays),
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "crs": target_grid["crs"],
        "transform": target_grid["transform"],
        "nodata": NODATA_UINT16,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        for index, (array, band_name) in enumerate(zip(arrays, band_names), start=1):
            dst.write(_as_uint16_lossless(array, band_name), index)
            dst.set_band_description(index, band_name)

        dst.update_tags(
            collection=str(metadata.get("collection", "")),
            date=str(metadata.get("date", "")),
            target_resolution_m=str(metadata.get("target_resolution_m", "")),
            band_names=",".join(band_names),
            package_dtype=SENTINEL2_PACKAGE_DTYPE,
            package_nodata=str(NODATA_UINT16),
            value_storage="raw_integer_DN_no_float_conversion",
            bbox_epsg4326=json.dumps(metadata.get("bbox_epsg4326", [])),
        )

    return output_path


def write_metadata_json(
    metadata_path: Path,
    metadata: dict[str, Any],
) -> Path:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata_path


def package_sentinel2_date(
    input_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    bands: list[str] | None = None,
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Package Sentinel-2 clipped rasters into one aligned multi-band GeoTIFF.

    This is the local CDSE S3 equivalent of Sentinel Hub's:
        bbox + resolution -> fixed width/height output raster.
    """
    collection = normalize_collection(collection)
    date_dir = resolve_date_dir(
        input_dir=input_dir,
        collection=collection,
        date=date,
    )

    if bands is None:
        bands = default_bands_for_collection(collection)

    bands = [band.upper() for band in bands]

    target_grid = build_target_grid(
        bbox=bbox,
        resolution_m=target_resolution_m,
        target_epsg=target_epsg,
    )

    output_root = Path(output_dir) / collection / date
    base_name = output_base_name(
        collection=collection,
        date=date,
        bbox=bbox,
        resolution_m=target_resolution_m,
    )

    output_tif_path = output_root / f"{base_name}_stack.tif"
    output_json_path = output_root / f"{base_name}_stack_metadata.json"

    arrays: list[np.ndarray] = []
    output_band_names: list[str] = []
    band_records: list[dict[str, Any]] = []
    missing_bands: list[str] = []

    valid_data_union = np.zeros(
        (target_grid["height"], target_grid["width"]),
        dtype=bool,
    )

    for band in bands:
        source_files = find_band_files(
            date_dir=date_dir,
            band=band,
        )

        if not source_files:
            missing_bands.append(band)
            continue

        band_array, band_valid = mosaic_band_to_target(
            band=band,
            source_files=source_files,
            target_grid=target_grid,
        )

        arrays.append(band_array)
        output_band_names.append(band)

        if band not in MASK_OR_CLASS_BANDS:
            valid_data_union |= band_valid

        band_records.append(
            {
                "index": len(output_band_names),
                "name": band,
                "resampling": resampling_name_for_band(band),
                "source_files": [
                    str(path)
                    for path in source_files
                ],
            }
        )

    if add_valid_data_mask:
        valid_mask_array = np.where(
            valid_data_union,
            1,
            0,
        ).astype(np.uint16)

        arrays.append(valid_mask_array)
        output_band_names.append("VALID_DATA_MASK")

        band_records.append(
            {
                "index": len(output_band_names),
                "name": "VALID_DATA_MASK",
                "resampling": "derived",
                "source_files": [],
                "description": (
                    "Derived locally. 1 means at least one continuous Sentinel-2 "
                    "band has valid data at this target pixel; 0 means no valid "
                    "continuous band data."
                ),
            }
        )

    if not arrays:
        raise Sentinel2PackagingError(
            f"No matching clipped Sentinel-2 rasters found in {date_dir}"
        )

    metadata = {
        "package_type": "sentinel2_multiband_stack",
        "collection": collection,
        "date": date,
        "source_date_dir": str(date_dir),
        "bbox_epsg4326": bbox,
        "target_crs": str(target_grid["crs"]),
        "target_resolution_m": target_resolution_m,
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_transform": list(target_grid["transform"])[:6],
        "target_bounds": target_grid["bounds"],
        "nodata": NODATA_UINT16,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "value_storage": "raw_integer_DN_no_float_conversion",
        "bands": band_records,
        "band_names": output_band_names,
        "missing_bands": missing_bands,
        "notes": [
            "All Sentinel-2 layers are resampled with nearest-neighbour.",
            "Packaged raster values are stored as uint16; raw Sentinel-2 integer DNs are not converted to float32.",
            "The uint16 value 65535 is reserved as package NoData; Sentinel-2 radiometric DNs are 0..32767, while SCL/cloud-probability/valid-mask values are much smaller.",
            "Nearest-neighbour is used to avoid creating interpolated/fake values.",
            "Upsampling lower-resolution bands aligns them to the target grid but does not create real higher-resolution information.",
            "A 20 m pixel becomes repeated over the 10 m grid; a 60 m pixel becomes repeated over the 10 m grid.",
            "Multiple Sentinel-2 tiles are mosaicked band-by-band into the same target grid.",
        ],
    }

    written_tif = write_multiband_geotiff(
        output_path=output_tif_path,
        arrays=arrays,
        band_names=output_band_names,
        target_grid=target_grid,
        metadata=metadata,
        overwrite=overwrite,
    )

    metadata["output_tif"] = str(written_tif)

    written_json = write_metadata_json(
        metadata_path=output_json_path,
        metadata=metadata,
    )

    return {
        "status": "packaged",
        "output_tif": str(written_tif),
        "output_metadata": str(written_json),
        "band_count": len(output_band_names),
        "bands": output_band_names,
        "missing_bands": missing_bands,
        "target_crs": str(target_grid["crs"]),
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_resolution_m": target_resolution_m,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "nodata": NODATA_UINT16,
    }

SENTINEL2_COMBINED_BAND_SOURCES = [
    {"output_name": "B01", "source_collection": "sentinel-2-l2a", "source_band": "B01"},
    {"output_name": "B02", "source_collection": "sentinel-2-l2a", "source_band": "B02"},
    {"output_name": "B03", "source_collection": "sentinel-2-l2a", "source_band": "B03"},
    {"output_name": "B04", "source_collection": "sentinel-2-l2a", "source_band": "B04"},
    {"output_name": "B05", "source_collection": "sentinel-2-l2a", "source_band": "B05"},
    {"output_name": "B06", "source_collection": "sentinel-2-l2a", "source_band": "B06"},
    {"output_name": "B07", "source_collection": "sentinel-2-l2a", "source_band": "B07"},
    {"output_name": "B08", "source_collection": "sentinel-2-l2a", "source_band": "B08"},
    {"output_name": "B8A", "source_collection": "sentinel-2-l2a", "source_band": "B8A"},
    {"output_name": "B09", "source_collection": "sentinel-2-l2a", "source_band": "B09"},
    {"output_name": "B10_L1C", "source_collection": "sentinel-2-l1c", "source_band": "B10"},
    {"output_name": "B11", "source_collection": "sentinel-2-l2a", "source_band": "B11"},
    {"output_name": "B12", "source_collection": "sentinel-2-l2a", "source_band": "B12"},
    {"output_name": "SCL", "source_collection": "sentinel-2-l2a", "source_band": "SCL"},
    {
        "output_name": "CLOUD_PROBABILITY",
        "source_collection": "sentinel-2-l2a",
        "source_band": "CLOUD_PROBABILITY",
    },
]


def extract_sentinel2_tile_from_name(name: str) -> str | None:
    """
    Extract Sentinel-2 MGRS tile code from a folder/file name.

    Examples:
        S2_T35SLU_L2A_00 -> T35SLU
        L2A_T35SLV       -> T35SLV
    """
    match = re.search(r"T[0-9]{2}[A-Z]{3}", name.upper())

    if not match:
        return None

    return match.group(0)


def sentinel2_product_dirs(date_dir: Path) -> list[Path]:
    """
    Return direct product folders below a Sentinel-2 date folder.

    Example:
        output/downloads/sentinel-2-l2a/2026-06-10/S2_T35SLU_L2A_00
    """
    return sorted(
        [
            path
            for path in date_dir.iterdir()
            if path.is_dir()
        ],
        key=lambda path: path.name.lower(),
    )


def find_matching_product_dir_by_tile(
    date_dir: Path | None,
    tile: str | None,
) -> Path | None:
    """
    Find a Sentinel-2 product folder matching the given MGRS tile.
    """
    if date_dir is None or tile is None:
        return None

    if not date_dir.exists():
        return None

    tile = tile.upper()

    for product_dir in sentinel2_product_dirs(date_dir):
        product_tile = extract_sentinel2_tile_from_name(product_dir.name)

        if product_tile == tile:
            return product_dir

    return None


def first_band_file(
    product_dir: Path | None,
    band: str,
) -> Path | None:
    """
    Return the first matching clipped GeoTIFF for one band inside one product folder.
    """
    if product_dir is None or not product_dir.exists():
        return None

    files = find_band_files(
        date_dir=product_dir,
        band=band,
    )

    if not files:
        return None

    return files[0]



def first_cloud_probability_file(
    product_dir: Path | None,
) -> Path | None:
    """
    Return the retained L2A 20 m cloud-probability raster.

    Expected clipped filename:
        MSK_CLDPRB_20m_clipped.tif
    """
    if product_dir is None or not product_dir.exists():
        return None

    candidates = []

    for path in product_dir.rglob("*"):
        if not is_clipped_geotiff(path):
            continue

        stem = clipped_stem_without_suffix(path).upper()
        if "MSK_CLDPRB_20M" in stem:
            candidates.append(path)

    if not candidates:
        return None

    return sorted(candidates, key=lambda path: str(path).lower())[0]


def _source_metadata_files(
    product_dir: Path | None,
) -> list[Path]:
    """
    Return XML metadata plus manifest.safe from one downloaded product.

    manifest.safe is XML content even though its filename does not end in .xml.
    """
    if product_dir is None or not product_dir.exists():
        return []

    files = [
        path
        for path in product_dir.rglob("*")
        if (
            path.is_file()
            and (
                path.suffix.lower() == ".xml"
                or path.name.lower() == "manifest.safe"
            )
        )
    ]

    return sorted(files, key=lambda path: str(path).lower())


def _clip_metadata_files(
    product_dir: Path | None,
) -> list[Path]:
    if product_dir is None or not product_dir.exists():
        return []

    return sorted(
        [
            path
            for path in product_dir.rglob("clip_metadata.json")
            if path.is_file()
        ],
        key=lambda path: str(path).lower(),
    )


def _load_clip_metadata_bundle(
    sources: list[tuple[str, Path | None]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for collection, product_dir in sources:
        for metadata_path in _clip_metadata_files(product_dir):
            try:
                content = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                error = None
            except Exception as exc:
                content = None
                error = str(exc)

            records.append(
                {
                    "collection": collection,
                    "source_file": str(metadata_path),
                    "content": content,
                    "error": error,
                }
            )

    return records


def write_merged_source_metadata_xml(
    output_path: Path,
    *,
    date: str,
    tile: str | None,
    sources: list[tuple[str, Path | None]],
    clip_metadata_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Merge every downloaded source XML document into one package-side XML.

    Original XML roots are nested without flattening their structure.
    clip_metadata.json records are embedded as JSON text so the package remains
    self-contained after intermediate L1C/L2A folders are removed.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element(
        "Sentinel2CombinedMetadataBundle",
        {
            "date": date,
            "tile": tile or "TUNKNOWN",
        },
    )

    xml_container = ET.SubElement(root, "SourceXmlDocuments")
    merged_xml_count = 0
    unparsed_xml_count = 0

    for collection, product_dir in sources:
        for metadata_path in _source_metadata_files(product_dir):
            relative_path = (
                str(metadata_path.relative_to(product_dir))
                if product_dir is not None
                else metadata_path.name
            )

            wrapper = ET.SubElement(
                xml_container,
                "SourceDocument",
                {
                    "collection": collection,
                    "relative_path": relative_path,
                    "source_file": str(metadata_path),
                },
            )

            try:
                parsed_root = ET.parse(metadata_path).getroot()
                wrapper.append(parsed_root)
                merged_xml_count += 1
            except Exception as exc:
                wrapper.set("parse_error", str(exc))
                raw_text = ET.SubElement(wrapper, "RawText")
                raw_text.text = metadata_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                unparsed_xml_count += 1

    clip_container = ET.SubElement(root, "ClipMetadataJsonDocuments")

    for record in clip_metadata_records:
        clip_node = ET.SubElement(
            clip_container,
            "ClipMetadataJson",
            {
                "collection": str(record.get("collection", "")),
                "source_file": str(record.get("source_file", "")),
            },
        )

        if record.get("error"):
            clip_node.set("read_error", str(record["error"]))

        clip_node.text = json.dumps(
            record.get("content"),
            ensure_ascii=False,
            indent=2,
        )

    tree = ET.ElementTree(root)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass

    tree.write(
        output_path,
        encoding="utf-8",
        xml_declaration=True,
    )

    return {
        "output_xml": str(output_path),
        "merged_xml_documents": merged_xml_count,
        "unparsed_xml_documents": unparsed_xml_count,
        "clip_metadata_json_documents": len(clip_metadata_records),
    }


def combined_output_base_name(
    date: str,
    tile: str | None,
    bbox: list[float],
    resolution_m: float,
) -> str:
    tile_part = tile or "TUNKNOWN"
    hash_value = bbox_hash(bbox)

    return (
        f"S2_COMBINED_"
        f"{date.replace('-', '')}_"
        f"{tile_part}_"
        f"{int(resolution_m)}m_"
        f"{hash_value}"
    )


def package_sentinel2_combined_product(
    l2a_product_dir: Path,
    l1c_product_dir: Path | None,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Package one Sentinel-2 L2A product folder plus matching L1C B10 into
    one aligned multi-band GeoTIFF.

    No cross-tile/date mosaicking is performed here.
    One L2A product folder produces one combined package.
    """
    tile = extract_sentinel2_tile_from_name(l2a_product_dir.name)

    explicit_target_grid = target_grid is not None
    if target_grid is None:
        target_grid = build_target_grid(
            bbox=bbox,
            resolution_m=target_resolution_m,
            target_epsg=target_epsg,
        )
    else:
        target_grid = normalize_target_grid(target_grid)
        target_resolution_m = float(target_grid["resolution_m"])
        if target_epsg is not None and target_grid["crs"] != CRS.from_epsg(target_epsg):
            raise Sentinel2PackagingError(
                "Explicit target_grid CRS does not match target_epsg."
            )

    grid_fingerprint = target_grid_fingerprint(target_grid)

    output_root = (
        Path(output_dir)
        / "sentinel-2"
        / date
        / sanitize_token(l2a_product_dir.name)
    )

    base_name = combined_output_base_name(
        date=date,
        tile=tile,
        bbox=bbox,
        resolution_m=target_resolution_m,
    )

    output_tif_path = output_root / f"{base_name}_stack.tif"
    output_json_path = output_root / f"{base_name}_stack_metadata.json"

    arrays: list[np.ndarray] = []
    output_band_names: list[str] = []
    band_records: list[dict[str, Any]] = []
    missing_bands: list[str] = []

    valid_data_union = np.zeros(
        (target_grid["height"], target_grid["width"]),
        dtype=bool,
    )

    for source_spec in SENTINEL2_COMBINED_BAND_SOURCES:
        output_name = source_spec["output_name"]
        source_collection = source_spec["source_collection"]
        source_band = source_spec["source_band"]

        if source_collection == "sentinel-2-l2a":
            source_product_dir = l2a_product_dir
        elif source_collection == "sentinel-2-l1c":
            source_product_dir = l1c_product_dir
        else:
            source_product_dir = None

        if source_band == "CLOUD_PROBABILITY":
            source_file = first_cloud_probability_file(
                product_dir=source_product_dir,
            )
        else:
            source_file = first_band_file(
                product_dir=source_product_dir,
                band=source_band,
            )

        if source_file is None:
            missing_bands.append(output_name)
            continue

        band_array = reproject_one_source_to_target(
            source_path=source_file,
            band=source_band,
            target_grid=target_grid,
        )

        band_valid = valid_pixels(band_array)

        arrays.append(band_array)
        output_band_names.append(output_name)

        if output_name not in MASK_OR_CLASS_BANDS:
            valid_data_union |= band_valid

        band_records.append(
            {
                "index": len(output_band_names),
                "name": output_name,
                "source_collection": source_collection,
                "source_band": source_band,
                "resampling": "nearest",
                "source_files": [str(source_file)],
            }
        )

    if add_valid_data_mask:
        valid_mask_array = np.where(
            valid_data_union,
            1,
            0,
        ).astype(np.uint16)

        arrays.append(valid_mask_array)
        output_band_names.append("VALID_DATA_MASK")

        band_records.append(
            {
                "index": len(output_band_names),
                "name": "VALID_DATA_MASK",
                "source_collection": "derived",
                "source_band": "VALID_DATA_MASK",
                "resampling": "derived",
                "source_files": [],
                "description": (
                    "Derived locally. 1 means at least one continuous Sentinel-2 "
                    "band has valid data at this target pixel; 0 means no valid "
                    "continuous band data."
                ),
            }
        )

    if not arrays:
        raise Sentinel2PackagingError(
            f"No matching clipped rasters found for product: {l2a_product_dir}"
        )

    metadata = {
        "package_type": "sentinel2_combined_l2a_plus_l1c_b10_stack",
        "collection": "sentinel-2",
        "date": date,
        "tile": tile,
        "l2a_product_dir": str(l2a_product_dir),
        "l1c_product_dir": str(l1c_product_dir) if l1c_product_dir else None,
        "bbox_epsg4326": bbox,
        "target_crs": str(target_grid["crs"]),
        "target_resolution_m": target_resolution_m,
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_transform": list(target_grid["transform"])[:6],
        "target_bounds": target_grid["bounds"],
        "target_grid_fingerprint": grid_fingerprint,
        "pixel_grid_policy": "explicit_reference_grid" if explicit_target_grid else "bbox_derived_grid",
        "nodata": NODATA_UINT16,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "value_storage": "raw_integer_DN_no_float_conversion",
        "bands": band_records,
        "band_names": output_band_names,
        "missing_bands": missing_bands,
        "notes": [
            "This is a virtual Sentinel-2 package made from L2A plus B10 from matching L1C.",
            "B10_L1C is kept explicitly named because it comes from L1C/top-of-atmosphere data.",
"CLOUD_PROBABILITY comes from the retained L2A MSK_CLDPRB_20m per-pixel mask.",
"AOT and WVP are not retained in the minimal COMBINED package because the current downstream workflows do not consume them.",
            "All layers are resampled with nearest-neighbour to avoid interpolated/fake values.",
            "The COMBINED stack is stored as uint16; source integer DN/class/probability values are preserved exactly and are not converted to float32.",
            "The uint16 value 65535 is reserved as package NoData; valid Sentinel-2 radiometric DNs are <=32767 and the quality layers use much smaller ranges.",
            "Lower-resolution bands are aligned to the target 10 m grid, but no real higher-resolution information is created.",
            "No cross-tile mosaicking is performed here; mosaicking is left to the later PostGIS stage.",
            "The package is written onto an explicit fixed target grid when supplied by the EMSR event workflow, so row/column coordinates are identical across dates for the same AOI.",
        ],
    }

    metadata_sources = [
        ("sentinel-2-l2a", l2a_product_dir),
        ("sentinel-2-l1c", l1c_product_dir),
    ]
    clip_metadata_records = _load_clip_metadata_bundle(
        metadata_sources
    )

    merged_xml_path = (
        output_root
        / f"{base_name}_source_metadata.xml"
    )
    merged_xml_summary = write_merged_source_metadata_xml(
        merged_xml_path,
        date=date,
        tile=tile,
        sources=metadata_sources,
        clip_metadata_records=clip_metadata_records,
    )

    metadata["source_clip_metadata"] = clip_metadata_records
    metadata["merged_source_metadata"] = merged_xml_summary

    written_tif = write_multiband_geotiff(
        output_path=output_tif_path,
        arrays=arrays,
        band_names=output_band_names,
        target_grid=target_grid,
        metadata=metadata,
        overwrite=overwrite,
    )

    metadata["output_tif"] = str(written_tif)

    written_json = write_metadata_json(
        metadata_path=output_json_path,
        metadata=metadata,
    )

    return {
        "status": "packaged",
        "tile": tile,
        "l2a_product_dir": str(l2a_product_dir),
        "l1c_product_dir": str(l1c_product_dir) if l1c_product_dir else None,
        "output_tif": str(written_tif),
        "output_metadata": str(written_json),
        "output_merged_metadata_xml": str(merged_xml_path),
        "merged_xml_documents": merged_xml_summary["merged_xml_documents"],
        "clip_metadata_json_documents": merged_xml_summary["clip_metadata_json_documents"],
        "band_count": len(output_band_names),
        "bands": output_band_names,
        "missing_bands": missing_bands,
        "target_crs": str(target_grid["crs"]),
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_resolution_m": target_resolution_m,
        "target_transform": [float(value) for value in list(target_grid["transform"])[:6]],
        "target_grid_fingerprint": grid_fingerprint,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "nodata": NODATA_UINT16,
    }


def _product_dir_map_by_tile(product_dirs: list[Path]) -> dict[str, Path]:
    """Return one deterministic local product folder per MGRS tile."""
    mapping: dict[str, Path] = {}
    for product_dir in sorted(product_dirs, key=lambda path: path.name.lower()):
        tile = extract_sentinel2_tile_from_name(product_dir.name)
        if tile and tile not in mapping:
            mapping[tile] = product_dir
    return mapping


def package_sentinel2_combined_mosaic(
    l2a_product_dirs: list[Path],
    l1c_product_dirs: list[Path],
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Mosaic a selected multi-tile L2A set plus one matching L1C B10 product
    per tile into ONE COMBINED stack on the shared target grid.
    """
    l2a_dirs = sorted({Path(path).resolve() for path in l2a_product_dirs}, key=lambda p: p.name.lower())
    l1c_dirs = sorted({Path(path).resolve() for path in l1c_product_dirs}, key=lambda p: p.name.lower())
    if not l2a_dirs:
        raise Sentinel2PackagingError("No L2A product folders were supplied for multi-tile packaging.")

    missing_dirs = [path for path in [*l2a_dirs, *l1c_dirs] if not path.is_dir()]
    if missing_dirs:
        raise Sentinel2PackagingError(
            "Selected Sentinel-2 product folder(s) do not exist:\n  - "
            + "\n  - ".join(str(path) for path in missing_dirs)
        )

    explicit_target_grid = target_grid is not None
    if target_grid is None:
        target_grid = build_target_grid(
            bbox=bbox,
            resolution_m=target_resolution_m,
            target_epsg=target_epsg,
        )
    else:
        target_grid = normalize_target_grid(target_grid)
        target_resolution_m = float(target_grid["resolution_m"])
        if target_epsg is not None and target_grid["crs"] != CRS.from_epsg(target_epsg):
            raise Sentinel2PackagingError("Explicit target_grid CRS does not match target_epsg.")

    grid_fingerprint = target_grid_fingerprint(target_grid)
    l2a_by_tile = _product_dir_map_by_tile(l2a_dirs)
    l1c_by_tile = _product_dir_map_by_tile(l1c_dirs)
    tiles = sorted(l2a_by_tile)
    if not tiles:
        raise Sentinel2PackagingError("Could not infer MGRS tiles from selected L2A product folders.")

    output_root = Path(output_dir) / "sentinel-2" / date / f"S2_MULTI_TILE_{len(tiles):02d}"
    base_name = (
        f"S2_COMBINED_{date.replace('-', '')}_MULTI{len(tiles):02d}_"
        f"{int(target_resolution_m)}m_{bbox_hash(bbox)}"
    )
    output_tif_path = output_root / f"{base_name}_stack.tif"
    output_json_path = output_root / f"{base_name}_stack_metadata.json"

    arrays: list[np.ndarray] = []
    output_band_names: list[str] = []
    band_records: list[dict[str, Any]] = []
    missing_bands: list[str] = []
    missing_tile_sources: list[dict[str, str]] = []
    valid_data_union = np.zeros((target_grid["height"], target_grid["width"]), dtype=bool)

    for source_spec in SENTINEL2_COMBINED_BAND_SOURCES:
        output_name = source_spec["output_name"]
        source_collection = source_spec["source_collection"]
        source_band = source_spec["source_band"]
        source_files: list[Path] = []

        for tile in tiles:
            if source_collection == "sentinel-2-l2a":
                product_dir = l2a_by_tile.get(tile)
            elif source_collection == "sentinel-2-l1c":
                product_dir = l1c_by_tile.get(tile)
            else:
                product_dir = None

            if source_band == "CLOUD_PROBABILITY":
                source_file = first_cloud_probability_file(product_dir)
            else:
                source_file = first_band_file(product_dir, source_band)

            if source_file is None:
                missing_tile_sources.append(
                    {
                        "tile": tile,
                        "output_name": output_name,
                        "source_collection": source_collection,
                        "source_band": source_band,
                    }
                )
                continue
            source_files.append(source_file)

        if not source_files:
            missing_bands.append(output_name)
            continue

        band_array, band_valid = mosaic_band_to_target(
            band=source_band,
            source_files=source_files,
            target_grid=target_grid,
        )
        arrays.append(band_array)
        output_band_names.append(output_name)
        if output_name not in MASK_OR_CLASS_BANDS:
            valid_data_union |= band_valid
        band_records.append(
            {
                "index": len(output_band_names),
                "name": output_name,
                "source_collection": source_collection,
                "source_band": source_band,
                "resampling": "nearest",
                "source_files": [str(path) for path in source_files],
                "source_tile_count": len(source_files),
            }
        )

    if add_valid_data_mask:
        valid_mask_array = np.where(valid_data_union, 1, 0).astype(np.uint16)
        arrays.append(valid_mask_array)
        output_band_names.append("VALID_DATA_MASK")
        band_records.append(
            {
                "index": len(output_band_names),
                "name": "VALID_DATA_MASK",
                "source_collection": "derived",
                "source_band": "VALID_DATA_MASK",
                "resampling": "derived",
                "source_files": [],
                "description": "1 means at least one continuous selected Sentinel-2 tile has valid data at this target pixel.",
            }
        )

    if not arrays:
        raise Sentinel2PackagingError("No matching clipped rasters were found for the selected multi-tile set.")

    metadata_sources: list[tuple[str, Path | None]] = [
        *( ("sentinel-2-l2a", path) for path in l2a_dirs ),
        *( ("sentinel-2-l1c", path) for path in l1c_dirs ),
    ]
    clip_metadata_records = _load_clip_metadata_bundle(metadata_sources)
    merged_xml_path = output_root / f"{base_name}_source_metadata.xml"
    merged_xml_summary = write_merged_source_metadata_xml(
        merged_xml_path,
        date=date,
        tile="MULTI",
        sources=metadata_sources,
        clip_metadata_records=clip_metadata_records,
    )

    metadata = {
        "package_type": "sentinel2_combined_multi_tile_mosaic",
        "collection": "sentinel-2",
        "date": date,
        "tile": "MULTI",
        "tiles": tiles,
        "selected_tile_count": len(tiles),
        "l2a_product_dirs": [str(path) for path in l2a_dirs],
        "l1c_product_dirs": [str(path) for path in l1c_dirs],
        "bbox_epsg4326": bbox,
        "target_crs": str(target_grid["crs"]),
        "target_resolution_m": target_resolution_m,
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_transform": list(target_grid["transform"])[:6],
        "target_bounds": target_grid["bounds"],
        "target_grid_fingerprint": grid_fingerprint,
        "pixel_grid_policy": "explicit_reference_grid" if explicit_target_grid else "bbox_derived_grid",
        "nodata": NODATA_UINT16,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "value_storage": "raw_integer_DN_no_float_conversion",
        "bands": band_records,
        "band_names": output_band_names,
        "missing_bands": missing_bands,
        "missing_tile_sources": missing_tile_sources,
        "source_clip_metadata": clip_metadata_records,
        "merged_source_metadata": merged_xml_summary,
        "notes": [
            "This is one AOI-wide COMBINED package mosaicked from the selected minimum Sentinel-2 tile set.",
            "Each L2A tile contributes its useful bands/SCL/cloud-probability; matching L1C B10 is mosaicked from the same MGRS tiles.",
            "All selected rasters are reprojected directly onto the same frozen target grid before first-valid-pixel mosaicking.",
            "Nearest-neighbour resampling preserves original integer DN/class/probability values.",
            "The final stack remains uint16 with package NoData 65535.",
            "Only this final AOI-wide stack is required downstream; indices/comparisons do not need to know how many source tiles were used.",
        ],
    }

    written_tif = write_multiband_geotiff(
        output_path=output_tif_path,
        arrays=arrays,
        band_names=output_band_names,
        target_grid=target_grid,
        metadata=metadata,
        overwrite=overwrite,
    )
    metadata["output_tif"] = str(written_tif)
    written_json = write_metadata_json(output_json_path, metadata)

    return {
        "status": "packaged",
        "tile": "MULTI",
        "tiles": tiles,
        "selected_tile_count": len(tiles),
        "l2a_product_dir": None,
        "l1c_product_dir": None,
        "l2a_product_dirs": [str(path) for path in l2a_dirs],
        "l1c_product_dirs": [str(path) for path in l1c_dirs],
        "output_tif": str(written_tif),
        "output_metadata": str(written_json),
        "output_merged_metadata_xml": str(merged_xml_path),
        "merged_xml_documents": merged_xml_summary["merged_xml_documents"],
        "clip_metadata_json_documents": merged_xml_summary["clip_metadata_json_documents"],
        "band_count": len(output_band_names),
        "bands": output_band_names,
        "missing_bands": missing_bands,
        "missing_tile_sources": missing_tile_sources,
        "target_crs": str(target_grid["crs"]),
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_resolution_m": target_resolution_m,
        "target_transform": [float(value) for value in list(target_grid["transform"])[:6]],
        "target_grid_fingerprint": grid_fingerprint,
        "dtype": SENTINEL2_PACKAGE_DTYPE,
        "nodata": NODATA_UINT16,
    }


def package_sentinel2_combined_date(
    input_dir: str | Path,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
    verbose: bool = False,
    l2a_product_dirs: list[str | Path] | None = None,
    l1c_product_dirs: list[str | Path] | None = None,
    mosaic_products: bool = False,
) -> dict[str, Any]:
    """
    Package local L2A + matching L1C B10 products.

    ``mosaic_products=False`` preserves the legacy one-package-per-L2A behavior.
    ``mosaic_products=True`` writes one AOI-wide COMBINED stack from all supplied
    selected product folders. The event workflow uses this mode only when its
    minimum-set selector chose more than one tile.
    """
    if l2a_product_dirs is None:
        l2a_date_dir = resolve_date_dir(input_dir, "sentinel-2-l2a", date)
        selected_l2a_dirs = sentinel2_product_dirs(l2a_date_dir)
    else:
        selected_l2a_dirs = sorted(
            {Path(value).expanduser().resolve() for value in l2a_product_dirs},
            key=lambda path: path.name.lower(),
        )

    if l1c_product_dirs is None:
        try:
            l1c_date_dir = resolve_date_dir(input_dir, "sentinel-2-l1c", date)
            selected_l1c_dirs = sentinel2_product_dirs(l1c_date_dir)
        except Sentinel2PackagingError:
            selected_l1c_dirs = []
    else:
        selected_l1c_dirs = sorted(
            {Path(value).expanduser().resolve() for value in l1c_product_dirs},
            key=lambda path: path.name.lower(),
        )

    packages: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    if mosaic_products:
        try:
            package_result = package_sentinel2_combined_mosaic(
                l2a_product_dirs=selected_l2a_dirs,
                l1c_product_dirs=selected_l1c_dirs,
                date=date,
                bbox=bbox,
                output_dir=output_dir,
                target_resolution_m=target_resolution_m,
                target_epsg=target_epsg,
                target_grid=target_grid,
                add_valid_data_mask=add_valid_data_mask,
                overwrite=overwrite,
            )
            packages.append(package_result)
        except Exception as exc:
            failures.append(
                {
                    "status": "failed",
                    "tile": "MULTI",
                    "l2a_product_dirs": [str(path) for path in selected_l2a_dirs],
                    "l1c_product_dirs": [str(path) for path in selected_l1c_dirs],
                    "error": str(exc),
                }
            )
    else:
        l1c_by_tile = _product_dir_map_by_tile(selected_l1c_dirs)
        if verbose:
            pbar = tqdm(
                total=len(selected_l2a_dirs),
                desc=f"  Packaging Sentinel-2 tiles ({date})",
                unit="tile",
                leave=True,
            )
        else:
            pbar = None

        for l2a_product_dir in selected_l2a_dirs:
            tile = extract_sentinel2_tile_from_name(l2a_product_dir.name)
            matching_l1c_product_dir = l1c_by_tile.get(tile or "")
            try:
                package_result = package_sentinel2_combined_product(
                    l2a_product_dir=l2a_product_dir,
                    l1c_product_dir=matching_l1c_product_dir,
                    date=date,
                    bbox=bbox,
                    output_dir=output_dir,
                    target_resolution_m=target_resolution_m,
                    target_epsg=target_epsg,
                    target_grid=target_grid,
                    add_valid_data_mask=add_valid_data_mask,
                    overwrite=overwrite,
                )
                packages.append(package_result)
            except Exception as exc:
                failures.append(
                    {
                        "status": "failed",
                        "tile": tile,
                        "l2a_product_dir": str(l2a_product_dir),
                        "l1c_product_dir": str(matching_l1c_product_dir) if matching_l1c_product_dir else None,
                        "error": str(exc),
                    }
                )
            if pbar is not None:
                pbar.update(1)
        if pbar is not None:
            pbar.close()

    return {
        "status": "packaged" if packages and not failures else "partial" if packages else "failed",
        "date": date,
        "mosaic_products": bool(mosaic_products),
        "package_count": len(packages),
        "failed": len(failures),
        "packages": packages,
        "failures": failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package clipped Sentinel-2 bands for one date/bbox into one aligned "
            "multi-band GeoTIFF."
        )
    )

    parser.add_argument(
        "--input-dir",
        default="output/downloads",
        help=(
            "Input root. Can be output/downloads, a collection folder, or a date folder."
        ),
    )

    parser.add_argument(
        "--collection",
        required=True,
        choices=["sentinel-2-l1c", "sentinel-2-l2a"],
        help="Sentinel-2 collection to package.",
    )

    parser.add_argument(
        "--date",
        required=True,
        help="Date folder to package, in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Original requested bbox in EPSG:4326.",
    )

    parser.add_argument(
        "--output-dir",
        default="output/packages",
        help="Output root for packaged stacks.",
    )

    parser.add_argument(
        "--target-resolution",
        type=float,
        default=10.0,
        help="Target grid resolution in meters. Default: 10.",
    )

    parser.add_argument(
        "--target-epsg",
        type=int,
        default=None,
        help="Optional target EPSG. If omitted, local UTM is inferred from bbox center.",
    )

    parser.add_argument(
        "--bands",
        nargs="*",
        default=None,
        help=(
            "Optional band list. If omitted, collection defaults are used. "
            "Example: --bands B02 B03 B04 B08 SCL"
        ),
    )

    parser.add_argument(
        "--no-valid-data-mask",
        action="store_true",
        help="Do not add derived VALID_DATA_MASK band.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing package files.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    result = package_sentinel2_date(
        input_dir=args.input_dir,
        collection=args.collection,
        date=args.date,
        bbox=args.bbox,
        output_dir=args.output_dir,
        target_resolution_m=args.target_resolution,
        target_epsg=args.target_epsg,
        bands=args.bands,
        add_valid_data_mask=not args.no_valid_data_mask,
        overwrite=args.overwrite,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()