from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import re

class NetCDFClipError(RuntimeError):
    """Raised when NetCDF clipping fails."""


SENTINEL3_CLIPPABLE_COLLECTION_PREFIXES = (
    "sentinel-3-olci",
    "sentinel-3-sl",
)


def is_netcdf_file(path: str | Path) -> bool:
    """
    Return True if the path is a NetCDF file.
    """
    return Path(path).suffix.lower() == ".nc"


def build_clipped_output_path(raster_path: str | Path) -> Path:
    """
    Build the final clipped raster path.

    Sentinel-2 L2A band names are shortened:

        T35SLU_20260610T085559_B02_10m.tif
        -> B02_10m_clipped.tif

        T35SLU_20260610T085559_AOT_10m.tif
        -> AOT_10m_clipped.tif

    Quality mask names are already readable and are kept as-is:

        MSK_DETFOO_B01.tif
        -> MSK_DETFOO_B01_clipped.tif
    """
    raster_path = Path(raster_path)
    stem = raster_path.stem

    sentinel2_match = re.match(
        r"^T[0-9]{2}[A-Z]{3}_\d{8}T\d{6}_(.+)$",
        stem,
    )

    if sentinel2_match:
        stem = sentinel2_match.group(1)

    return raster_path.with_name(f"{stem}_clipped{raster_path.suffix}")


def normalize_collection(collection: str | None) -> str:
    """
    Normalize collection name for product-family dispatching.
    """
    return (collection or "").strip().lower()


def is_sentinel3_collection(collection: str | None) -> bool:
    """
    Return True if collection looks like a supported Sentinel-3 collection.
    """
    collection = normalize_collection(collection)

    return collection.startswith(SENTINEL3_CLIPPABLE_COLLECTION_PREFIXES)


def is_olci_collection(collection: str | None) -> bool:
    """
    Return True if collection is Sentinel-3 OLCI.
    """
    return normalize_collection(collection).startswith("sentinel-3-olci")


def is_slstr_collection(collection: str | None) -> bool:
    """
    Return True if collection is Sentinel-3 SLSTR.
    """
    return normalize_collection(collection).startswith("sentinel-3-sl")


def is_already_clipped(path: str | Path) -> bool:
    """
    Return True if file already looks like a clipped output.
    """
    return Path(path).stem.endswith("_clipped")


def find_lat_lon_variable_names(dataset: netCDF4.Dataset) -> tuple[str, str]:
    """
    Find latitude and longitude variable names inside a NetCDF dataset.

    Handles names such as:
        latitude / longitude
        latitude_an / longitude_an
        latitude_fn / longitude_fn
    """
    variable_names = list(dataset.variables.keys())

    lat_candidates = [
        name
        for name in variable_names
        if "latitude" in name.lower() or name.lower() in {"lat", "latitudes"}
    ]

    lon_candidates = [
        name
        for name in variable_names
        if "longitude" in name.lower() or name.lower() in {"lon", "longitudes"}
    ]

    if not lat_candidates or not lon_candidates:
        raise NetCDFClipError(
            "Could not find latitude/longitude variables in NetCDF file."
        )

    return lat_candidates[0], lon_candidates[0]


def read_lat_lon_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read latitude and longitude arrays from a NetCDF file.
    """
    path = Path(path)

    with netCDF4.Dataset(path, "r") as dataset:
        lat_name, lon_name = find_lat_lon_variable_names(dataset)

        latitude = np.asarray(dataset.variables[lat_name][:])
        longitude = np.asarray(dataset.variables[lon_name][:])

    return latitude, longitude


def compute_bbox_window(
    latitude: np.ndarray,
    longitude: np.ndarray,
    bbox: list[float],
    pad_pixels: int = 0,
) -> dict[str, int] | None:
    """
    Compute row/column window covering pixels inside an EPSG:4326 bbox.

    bbox format:
        [min_lon, min_lat, max_lon, max_lat]
    """
    if latitude.shape != longitude.shape:
        raise NetCDFClipError(
            f"Latitude/longitude shapes differ: {latitude.shape} vs {longitude.shape}"
        )

    if latitude.ndim != 2 or longitude.ndim != 2:
        raise NetCDFClipError(
            f"Latitude/longitude arrays must be 2D. Got {latitude.ndim}D."
        )

    min_lon, min_lat, max_lon, max_lat = bbox

    valid = np.isfinite(latitude) & np.isfinite(longitude)

    inside = (
        valid
        & (longitude >= min_lon)
        & (longitude <= max_lon)
        & (latitude >= min_lat)
        & (latitude <= max_lat)
    )

    if not np.any(inside):
        return None

    rows, columns = np.where(inside)

    row_min = int(rows.min())
    row_max = int(rows.max())
    col_min = int(columns.min())
    col_max = int(columns.max())

    if pad_pixels > 0:
        row_min = max(0, row_min - pad_pixels)
        col_min = max(0, col_min - pad_pixels)
        row_max = min(latitude.shape[0] - 1, row_max + pad_pixels)
        col_max = min(latitude.shape[1] - 1, col_max + pad_pixels)

    return {
        "row_min": row_min,
        "row_max": row_max,
        "col_min": col_min,
        "col_max": col_max,
        "row_count": row_max - row_min + 1,
        "col_count": col_max - col_min + 1,
    }


def window_to_dim_slices(
    window: dict[str, int],
    row_dim_name: str = "rows",
    column_dim_name: str = "columns",
) -> dict[str, slice]:
    """
    Convert a row/column window to dimension slices.
    """
    return {
        row_dim_name: slice(window["row_min"], window["row_max"] + 1),
        column_dim_name: slice(window["col_min"], window["col_max"] + 1),
    }


def copy_global_attributes(
    source: netCDF4.Dataset,
    destination: netCDF4.Dataset,
) -> None:
    """
    Copy global attributes from one NetCDF dataset to another.
    """
    for attr_name in source.ncattrs():
        destination.setncattr(attr_name, source.getncattr(attr_name))


def create_clipped_dimensions(
    source: netCDF4.Dataset,
    destination: netCDF4.Dataset,
    dim_slices: dict[str, slice],
) -> None:
    """
    Create dimensions in destination dataset, reducing dimensions that appear
    in dim_slices.
    """
    for dim_name, dim in source.dimensions.items():
        if dim_name in dim_slices:
            dim_slice = dim_slices[dim_name]
            start = dim_slice.start or 0
            stop = dim_slice.stop or len(dim)
            new_length = stop - start
        else:
            new_length = len(dim)

        if dim.isunlimited():
            destination.createDimension(dim_name, None)
        else:
            destination.createDimension(dim_name, new_length)


def get_variable_creation_kwargs(source_variable: netCDF4.Variable) -> dict[str, Any]:
    """
    Preserve safe variable creation settings.

    Important:
        Do not preserve original chunk sizes.

    Reason:
        After clipping, rows/columns become much smaller. Original NetCDF
        chunk sizes can be larger than the new clipped dimensions, causing
        createVariable(...) to fail.
    """
    kwargs: dict[str, Any] = {}

    if "_FillValue" in source_variable.ncattrs():
        kwargs["fill_value"] = source_variable.getncattr("_FillValue")

    try:
        filters = source_variable.filters()
    except Exception:
        filters = {}

    if filters and filters.get("zlib"):
        kwargs["zlib"] = True
        kwargs["complevel"] = filters.get("complevel", 4)
        kwargs["shuffle"] = filters.get("shuffle", True)
        kwargs["fletcher32"] = filters.get("fletcher32", False)

    return kwargs

def copy_variable_attributes(
    source_variable: netCDF4.Variable,
    destination_variable: netCDF4.Variable,
) -> None:
    """
    Copy variable attributes. _FillValue is handled when creating the variable.
    """
    for attr_name in source_variable.ncattrs():
        if attr_name == "_FillValue":
            continue

        destination_variable.setncattr(
            attr_name,
            source_variable.getncattr(attr_name),
        )


def build_variable_indexer(
    variable: netCDF4.Variable,
    dim_slices: dict[str, slice],
) -> tuple[slice, ...] | Ellipsis:
    """
    Build an indexer tuple for slicing a variable according to dim_slices.
    """
    if not variable.dimensions:
        return Ellipsis

    indexer: list[slice] = []

    for dim_name in variable.dimensions:
        indexer.append(dim_slices.get(dim_name, slice(None)))

    return tuple(indexer)


def copy_and_slice_variables(
    source: netCDF4.Dataset,
    destination: netCDF4.Dataset,
    dim_slices: dict[str, slice],
) -> None:
    """
    Copy variables from source to destination, slicing variables when they use
    dimensions listed in dim_slices.
    """
    for variable_name, source_variable in source.variables.items():
        creation_kwargs = get_variable_creation_kwargs(source_variable)

        destination_variable = destination.createVariable(
            variable_name,
            source_variable.datatype,
            source_variable.dimensions,
            **creation_kwargs,
        )

        copy_variable_attributes(
            source_variable=source_variable,
            destination_variable=destination_variable,
        )

        indexer = build_variable_indexer(
            variable=source_variable,
            dim_slices=dim_slices,
        )

        try:
            if indexer is Ellipsis:
                destination_variable[...] = source_variable[...]
            else:
                destination_variable[...] = source_variable[indexer]
        except Exception as exc:
            raise NetCDFClipError(
                f"Failed to copy variable {variable_name}: {exc}"
            ) from exc


def clip_netcdf_file(
    input_path: str | Path,
    dim_slices: dict[str, slice],
    output_path: str | Path | None = None,
    overwrite: bool = False,
    delete_source: bool = True,
) -> dict[str, Any]:
    """
    Create a clipped NetCDF file by slicing selected dimensions.

    Any variable using those dimensions is sliced. Variables without those
    dimensions are copied unchanged.
    """
    input_path = Path(input_path)

    if output_path is None:
        output_path = build_clipped_output_path(input_path)
    else:
        output_path = Path(output_path)

    if not input_path.exists():
        return {
            "status": "failed",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "error": "input file does not exist",
        }

    if is_already_clipped(input_path):
        return {
            "status": "skipped_already_clipped",
            "input_path": str(input_path),
            "output_path": str(output_path),
        }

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
        with netCDF4.Dataset(input_path, "r") as source:
            with netCDF4.Dataset(output_path, "w", format=source.data_model) as destination:
                copy_global_attributes(source, destination)
                create_clipped_dimensions(source, destination, dim_slices)
                copy_and_slice_variables(source, destination, dim_slices)

    except Exception as exc:
        if output_path.exists():
            output_path.unlink()

        return {
            "status": "failed",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "error": str(exc),
        }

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


def copy_netcdf_without_clipping(
    input_path: str | Path,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    delete_source: bool = False,
) -> dict[str, Any]:
    """
    Copy a NetCDF file unchanged.

    Use this only for files that should remain available but cannot be clipped
    safely with the current strategy.
    """
    input_path = Path(input_path)

    if output_path is None:
        output_path = build_clipped_output_path(input_path)
    else:
        output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        return {
            "status": "skipped_existing",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "source_deleted": False,
        }

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_path, output_path)
    except Exception as exc:
        return {
            "status": "failed",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "error": str(exc),
        }

    source_deleted = False

    if delete_source and output_path.exists():
        input_path.unlink()
        source_deleted = True

    return {
        "status": "copied_unchanged",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "source_deleted": source_deleted,
    }


def get_all_netcdf_files(product_dir: str | Path) -> list[Path]:
    """
    Return all non-clipped NetCDF files directly inside a product folder.
    """
    product_dir = Path(product_dir)

    return sorted(
        path
        for path in product_dir.glob("*.nc")
        if path.is_file() and not is_already_clipped(path)
    )


def find_olci_geo_coordinates_file(product_dir: str | Path) -> Path | None:
    """
    Find OLCI geo_coordinates.nc inside a product folder.
    """
    product_dir = Path(product_dir)
    candidate = product_dir / "geo_coordinates.nc"

    if candidate.exists():
        return candidate

    matches = sorted(product_dir.glob("*geo*coordinates*.nc"))

    return matches[0] if matches else None


def clip_olci_product_folder(
    product_dir: str | Path,
    bbox: list[float],
    overwrite: bool = False,
    delete_source: bool = True,
    pad_pixels: int = 0,
) -> list[dict[str, Any]]:
    """
    Clip Sentinel-3 OLCI product NetCDF files.

    This supports:
        OLCI L1 EFR NTC/NRT
        OLCI L2 LFR NTC/NRT
        OLCI L2 WFR NTC/NRT

    Strategy:
        - Use geo_coordinates.nc latitude/longitude to find row/column window.
        - Slice variables with rows/columns.
        - Slice variables with rows only.
        - Slice tie_rows/tie_columns when tie_geo_coordinates.nc exists.
        - Copy non-spatial variables unchanged inside the clipped NetCDF file.
    """
    product_dir = Path(product_dir)
    results: list[dict[str, Any]] = []

    original_netcdfs = get_all_netcdf_files(product_dir)
    existing_clipped = sorted(product_dir.glob("*_clipped.nc"))

    # Resume safely when originals were already replaced by clipped NetCDFs.
    if not original_netcdfs and existing_clipped:
        return [
            {
                "status": "skipped_existing",
                "input_path": str(path),
                "output_path": str(path),
                "product_dir": str(product_dir),
                "strategy": "reuse_existing_clipped_olci",
                "source_deleted": False,
            }
            for path in existing_clipped
        ]

    geo_file = find_olci_geo_coordinates_file(product_dir)

    if geo_file is None:
        return [
            {
                "status": "failed",
                "product_dir": str(product_dir),
                "error": "Could not find geo_coordinates.nc",
            }
        ]

    try:
        latitude, longitude = read_lat_lon_arrays(geo_file)
        full_window = compute_bbox_window(
            latitude=latitude,
            longitude=longitude,
            bbox=bbox,
            pad_pixels=pad_pixels,
        )
    except Exception as exc:
        return [
            {
                "status": "failed",
                "product_dir": str(product_dir),
                "geo_file": str(geo_file),
                "error": str(exc),
            }
        ]

    if full_window is None:
        return [
            {
                "status": "skipped_no_bbox_overlap",
                "product_dir": str(product_dir),
                "geo_file": str(geo_file),
            }
        ]

    base_dim_slices = window_to_dim_slices(full_window)

    tie_dim_slices: dict[str, slice] = {}

    tie_geo_file = product_dir / "tie_geo_coordinates.nc"

    if tie_geo_file.exists():
        try:
            tie_latitude, tie_longitude = read_lat_lon_arrays(tie_geo_file)
            tie_window = compute_bbox_window(
                latitude=tie_latitude,
                longitude=tie_longitude,
                bbox=bbox,
                pad_pixels=pad_pixels,
            )

            if tie_window is not None:
                tie_dim_slices = window_to_dim_slices(
                    tie_window,
                    row_dim_name="tie_rows",
                    column_dim_name="tie_columns",
                )
        except Exception:
            tie_dim_slices = {}

    for nc_file in original_netcdfs:
        dim_slices = dict(base_dim_slices)
        dim_slices.update(tie_dim_slices)

        result = clip_netcdf_file(
            input_path=nc_file,
            dim_slices=dim_slices,
            overwrite=overwrite,
            delete_source=delete_source,
        )

        result.update(
            {
                "product_dir": str(product_dir),
                "strategy": "olci_rows_columns",
                "bbox_window": full_window,
            }
        )

        results.append(result)

    return results


def discover_slstr_suffixes(product_dir: str | Path) -> list[str]:
    """
    Discover SLSTR grid suffixes from geodetic_*.nc files.

    Examples:
        geodetic_an.nc -> an
        geodetic_fn.nc -> fn
        geodetic_io.nc -> io
    """
    product_dir = Path(product_dir)

    suffixes: list[str] = []

    for path in sorted(product_dir.glob("geodetic_*.nc")):
        suffix = path.stem.replace("geodetic_", "", 1)

        if suffix:
            suffixes.append(suffix)

    return suffixes


def detect_slstr_suffix_for_file(path: str | Path, suffixes: list[str]) -> str | None:
    """
    Detect the SLSTR grid suffix for a NetCDF file.

    Examples:
        S5_radiance_an.nc -> an
        flags_bo.nc       -> bo
        F1_BT_fn.nc       -> fn
        geodetic_io.nc    -> io
    """
    stem = Path(path).stem.lower()

    for suffix in sorted(suffixes, key=len, reverse=True):
        suffix_lower = suffix.lower()

        if stem == f"geodetic_{suffix_lower}":
            return suffix

        if stem.endswith(f"_{suffix_lower}"):
            return suffix

    return None


def build_slstr_windows(
    product_dir: str | Path,
    bbox: list[float],
    pad_pixels: int = 0,
) -> dict[str, dict[str, int]]:
    """
    Build row/column windows for each SLSTR grid suffix using geodetic_*.nc.
    """
    product_dir = Path(product_dir)

    windows: dict[str, dict[str, int]] = {}

    for suffix in discover_slstr_suffixes(product_dir):
        geodetic_file = product_dir / f"geodetic_{suffix}.nc"

        if not geodetic_file.exists():
            continue

        try:
            latitude, longitude = read_lat_lon_arrays(geodetic_file)
            window = compute_bbox_window(
                latitude=latitude,
                longitude=longitude,
                bbox=bbox,
                pad_pixels=pad_pixels,
            )

            if window is not None:
                windows[suffix] = window

        except Exception:
            continue

    return windows


def clip_slstr_product_folder(
    product_dir: str | Path,
    bbox: list[float],
    overwrite: bool = False,
    delete_source: bool = True,
    pad_pixels: int = 0,
) -> list[dict[str, Any]]:
    """
    Clip Sentinel-3 SLSTR L1 RBT NetCDF files.

    SLSTR uses many grids with suffixes such as:
        an, ao, bn, bo, fn, fo, in, io, tx

    Strategy:
        - Use geodetic_<suffix>.nc to find a bbox window per suffix.
        - Clip only files whose filename suffix matches one of those grids.
        - Slice rows/columns when present.
        - Slice rows-only variables when present.
        - Do not slice orphan_pixels; those are preserved per remaining row slice.
        - Skip files where no safe suffix/window can be detected.
    """
    product_dir = Path(product_dir)
    results: list[dict[str, Any]] = []

    original_netcdfs = get_all_netcdf_files(product_dir)
    existing_clipped = sorted(product_dir.glob("*_clipped.nc"))

    if not original_netcdfs and existing_clipped:
        return [
            {
                "status": "skipped_existing",
                "input_path": str(path),
                "output_path": str(path),
                "product_dir": str(product_dir),
                "strategy": "reuse_existing_clipped_slstr",
                "source_deleted": False,
            }
            for path in existing_clipped
        ]

    suffixes = discover_slstr_suffixes(product_dir)

    if not suffixes:
        return [
            {
                "status": "failed",
                "product_dir": str(product_dir),
                "error": "Could not find geodetic_<suffix>.nc files",
            }
        ]

    windows = build_slstr_windows(
        product_dir=product_dir,
        bbox=bbox,
        pad_pixels=pad_pixels,
    )

    if not windows:
        return [
            {
                "status": "skipped_no_bbox_overlap",
                "product_dir": str(product_dir),
                "reason": "No SLSTR geodetic grid intersects bbox",
            }
        ]

    for nc_file in original_netcdfs:
        suffix = detect_slstr_suffix_for_file(nc_file, suffixes)

        if suffix is None:
            source_deleted = False

            if delete_source and nc_file.exists():
                nc_file.unlink()
                source_deleted = True

            results.append(
                {
                    "status": "skipped_no_grid_suffix",
                    "input_path": str(nc_file),
                    "product_dir": str(product_dir),
                    "strategy": "slstr_suffix_grid",
                    "source_deleted": source_deleted,
                }
            )
            continue

        window = windows.get(suffix)

        if window is None:
            source_deleted = False

            if delete_source and nc_file.exists():
                nc_file.unlink()
                source_deleted = True

            results.append(
                {
                    "status": "skipped_no_bbox_overlap_for_grid",
                    "input_path": str(nc_file),
                    "product_dir": str(product_dir),
                    "strategy": "slstr_suffix_grid",
                    "suffix": suffix,
                    "source_deleted": source_deleted,
                }
            )
            continue

        dim_slices = window_to_dim_slices(window)

        result = clip_netcdf_file(
            input_path=nc_file,
            dim_slices=dim_slices,
            overwrite=overwrite,
            delete_source=delete_source,
        )

        result.update(
            {
                "product_dir": str(product_dir),
                "strategy": "slstr_suffix_grid",
                "suffix": suffix,
                "bbox_window": window,
            }
        )

        results.append(result)

    return results


def infer_collection_from_product_dir(product_dir: str | Path) -> str | None:
    """
    Try to infer Sentinel-3 collection family from product folder name.
    """
    product_name = Path(product_dir).name.upper()

    if "OL_1_EFR" in product_name:
        return "sentinel-3-olci-1-efr"

    if "OL_2_LFR" in product_name:
        return "sentinel-3-olci-2-lfr"

    if "OL_2_WFR" in product_name:
        return "sentinel-3-olci-2-wfr"

    if "SL_1_RBT" in product_name:
        return "sentinel-3-sl-1-rbt"

    return None


def clip_sentinel3_product_folder(
    product_dir: str | Path,
    bbox: list[float],
    collection: str | None = None,
    overwrite: bool = False,
    delete_source: bool = True,
    pad_pixels: int = 0,
) -> list[dict[str, Any]]:
    """
    Dispatch Sentinel-3 NetCDF clipping by product family.
    """
    product_dir = Path(product_dir)

    collection = normalize_collection(collection)

    if not collection:
        collection = normalize_collection(infer_collection_from_product_dir(product_dir))

    if is_olci_collection(collection):
        return clip_olci_product_folder(
            product_dir=product_dir,
            bbox=bbox,
            overwrite=overwrite,
            delete_source=delete_source,
            pad_pixels=pad_pixels,
        )

    if is_slstr_collection(collection):
        return clip_slstr_product_folder(
            product_dir=product_dir,
            bbox=bbox,
            overwrite=overwrite,
            delete_source=delete_source,
            pad_pixels=pad_pixels,
        )

    return [
        {
            "status": "skipped_unsupported_collection",
            "product_dir": str(product_dir),
            "collection": collection,
        }
    ]


def collect_product_dirs_from_download_results(
    download_results: list[dict[str, Any]],
) -> dict[Path, dict[str, Any]]:
    """
    Collect product directories from S3 download results.

    Assumption:
        Each downloaded .nc file sits directly inside the Sentinel-3 product folder.
    """
    product_dirs: dict[Path, dict[str, Any]] = {}

    for row in download_results:
        if row.get("status") not in {"downloaded", "skipped_existing"}:
            continue

        output_path = row.get("output_path")

        if not output_path:
            continue

        path = Path(output_path)

        if not is_netcdf_file(path):
            continue

        product_dir = path.parent

        if product_dir not in product_dirs:
            product_dirs[product_dir] = {
                "collection": row.get("collection"),
                "date": row.get("date"),
                "item_id": row.get("item_id"),
            }

    return product_dirs


def clip_download_results_to_netcdf_bbox(
    download_results: list[dict[str, Any]],
    bbox: list[float],
    overwrite: bool = False,
    delete_source: bool = True,
    pad_pixels: int = 0,
) -> list[dict[str, Any]]:
    """
    Clip Sentinel-3 NetCDF files from download_results.

    This is intended to be called from service.py after S3 download.
    It processes each Sentinel-3 product folder independently.
    """
    product_dirs = collect_product_dirs_from_download_results(download_results)

    all_results: list[dict[str, Any]] = []

    for product_dir, context in product_dirs.items():
        collection = context.get("collection")

        product_results = clip_sentinel3_product_folder(
            product_dir=product_dir,
            bbox=bbox,
            collection=collection,
            overwrite=overwrite,
            delete_source=delete_source,
            pad_pixels=pad_pixels,
        )

        for result in product_results:
            result.update(
                {
                    "collection": collection,
                    "date": context.get("date"),
                    "item_id": context.get("item_id"),
                }
            )

        all_results.extend(product_results)

    return all_results


def summarize_netcdf_clip_results(
    clip_results: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Summarize NetCDF clipping result statuses.
    """
    statuses = [
        "clipped",
        "copied_unchanged",
        "skipped_existing",
        "skipped_already_clipped",
        "skipped_no_bbox_overlap",
        "skipped_no_bbox_overlap_for_grid",
        "skipped_no_grid_suffix",
        "skipped_unsupported_collection",
        "failed",
    ]

    summary = {status: 0 for status in statuses}

    for row in clip_results:
        status = row.get("status", "unknown")
        summary[status] = summary.get(status, 0) + 1

    return summary


def write_netcdf_clip_metadata(
    output_dir: str | Path,
    bbox: list[float],
    collections: list[str],
    start_date: str,
    end_date: str,
    clip_results: list[dict[str, Any]],
) -> Path:
    """
    Write metadata describing Sentinel-3 NetCDF clipping.

    This does not modify official Sentinel-3 manifest/XML metadata.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "sentinel3_netcdf_clip_metadata.json"

    metadata = {
        "clipped": True,
        "clip_mode": "local_after_s3_download",
        "format": "NetCDF",
        "requested_bbox_epsg4326": bbox,
        "collections": collections,
        "start_date": start_date,
        "end_date": end_date,
        "note": (
            "Original Sentinel-3 manifests describe the full source product. "
            "NetCDF files were subset locally to the requested bbox where a safe "
            "product-specific clipping strategy was available."
        ),
        "counts": summarize_netcdf_clip_results(clip_results),
        "files": clip_results,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return metadata_path