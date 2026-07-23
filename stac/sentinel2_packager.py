from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from tqdm import tqdm


NODATA_FLOAT32 = -9999.0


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

    if band == "SCL":
        return 0

    return 0


def reproject_one_source_to_target(
    source_path: Path,
    band: str,
    target_grid: dict[str, Any],
) -> np.ndarray:
    destination = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_FLOAT32,
        dtype=np.float32,
    )

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel2PackagingError(
                f"Source raster has no CRS and cannot be packaged: {source_path}"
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
            dst_nodata=NODATA_FLOAT32,
            resampling=resampling_for_band(band),
        )

    return destination


def valid_pixels(array: np.ndarray) -> np.ndarray:
    return np.isfinite(array) & (array != NODATA_FLOAT32)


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
        NODATA_FLOAT32,
        dtype=np.float32,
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
        "dtype": "float32",
        "crs": target_grid["crs"],
        "transform": target_grid["transform"],
        "nodata": NODATA_FLOAT32,
        "compress": "deflate",
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        for index, array in enumerate(arrays, start=1):
            dst.write(array.astype(np.float32), index)
            dst.set_band_description(index, band_names[index - 1])

        dst.update_tags(
            collection=str(metadata.get("collection", "")),
            date=str(metadata.get("date", "")),
            target_resolution_m=str(metadata.get("target_resolution_m", "")),
            band_names=",".join(band_names),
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
            1.0,
            0.0,
        ).astype(np.float32)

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
        "nodata": NODATA_FLOAT32,
        "bands": band_records,
        "band_names": output_band_names,
        "missing_bands": missing_bands,
        "notes": [
            "All Sentinel-2 layers are resampled with nearest-neighbour.",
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
    {"output_name": "AOT", "source_collection": "sentinel-2-l2a", "source_band": "AOT"},
    {"output_name": "WVP", "source_collection": "sentinel-2-l2a", "source_band": "WVP"},
    {"output_name": "SCL", "source_collection": "sentinel-2-l2a", "source_band": "SCL"},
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

    target_grid = build_target_grid(
        bbox=bbox,
        resolution_m=target_resolution_m,
        target_epsg=target_epsg,
    )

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
            1.0,
            0.0,
        ).astype(np.float32)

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
        "nodata": NODATA_FLOAT32,
        "bands": band_records,
        "band_names": output_band_names,
        "missing_bands": missing_bands,
        "notes": [
            "This is a virtual Sentinel-2 package made from L2A plus B10 from matching L1C.",
            "B10_L1C is kept explicitly named because it comes from L1C/top-of-atmosphere data.",
            "All layers are resampled with nearest-neighbour to avoid interpolated/fake values.",
            "Lower-resolution bands are aligned to the target 10 m grid, but no real higher-resolution information is created.",
            "No cross-tile mosaicking is performed here; mosaicking is left to the later PostGIS stage.",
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
        "tile": tile,
        "l2a_product_dir": str(l2a_product_dir),
        "l1c_product_dir": str(l1c_product_dir) if l1c_product_dir else None,
        "output_tif": str(written_tif),
        "output_metadata": str(written_json),
        "band_count": len(output_band_names),
        "bands": output_band_names,
        "missing_bands": missing_bands,
        "target_crs": str(target_grid["crs"]),
        "target_width": target_grid["width"],
        "target_height": target_grid["height"],
        "target_resolution_m": target_resolution_m,
    }


def package_sentinel2_combined_date(
    input_dir: str | Path,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Package local Sentinel-2 L2A product folders plus matching L1C B10 folders.

    This creates one package per L2A product folder.
    It intentionally does not mosaic multiple tiles/products.
    """
    l2a_date_dir = resolve_date_dir(
        input_dir=input_dir,
        collection="sentinel-2-l2a",
        date=date,
    )

    try:
        l1c_date_dir = resolve_date_dir(
            input_dir=input_dir,
            collection="sentinel-2-l1c",
            date=date,
        )
    except Sentinel2PackagingError:
        l1c_date_dir = None

    packages: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    product_dirs = sentinel2_product_dirs(l2a_date_dir)

    if verbose:
        pbar = tqdm(
            total=len(product_dirs),
            desc=f"  Packaging Sentinel-2 tiles ({date})",
            unit="tile",
            leave=True,
        )
    else:
        pbar = None

    for l2a_product_dir in product_dirs:
        tile = extract_sentinel2_tile_from_name(l2a_product_dir.name)

        matching_l1c_product_dir = find_matching_product_dir_by_tile(
            date_dir=l1c_date_dir,
            tile=tile,
        )

        try:
            package_result = package_sentinel2_combined_product(
                l2a_product_dir=l2a_product_dir,
                l1c_product_dir=matching_l1c_product_dir,
                date=date,
                bbox=bbox,
                output_dir=output_dir,
                target_resolution_m=target_resolution_m,
                target_epsg=target_epsg,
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
                    "l1c_product_dir": (
                        str(matching_l1c_product_dir)
                        if matching_l1c_product_dir
                        else None
                    ),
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