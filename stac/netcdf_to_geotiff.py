from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import re

import netCDF4
import numpy as np
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject


NODATA_FLOAT32 = -9999.0


class NetCDFToGeoTIFFError(RuntimeError):
    """Raised when NetCDF to GeoTIFF conversion fails."""


def is_netcdf_file(path: str | Path) -> bool:
    """
    Return True if path is a NetCDF file.
    """
    return Path(path).suffix.lower() == ".nc"


def is_geolocation_file(path: str | Path) -> bool:
    """
    Return True for Sentinel-3 geolocation NetCDF files.

    These files are used to georeference the science variables, but they are
    not themselves converted to GeoTIFF.
    """
    stem = Path(path).stem.lower()

    return stem.startswith("geo_coordinates") or stem.startswith("geodetic_")

def is_support_netcdf_file(path: str | Path) -> bool:
    """
    Return True for Sentinel-3 support/metadata NetCDF files that should not
    be converted to GeoTIFF.

    These files may be needed temporarily for geolocation or product context,
    but they are not science raster outputs.
    """
    stem = normalized_stem(path).lower()

    support_prefixes = (
        "geo_coordinates",
        "geodetic_",
        "tie_geo_coordinates",
        "tie_geometries",
        "tie_meteo",
        "time_coordinates",
        "instrument_data",
        "cartesian_",
        "indices_",
        "geometry_",
        "met_",
        "time_",
        "viscal",
    )

    return stem.startswith(support_prefixes)

def normalized_stem(path: str | Path) -> str:
    """
    Return the file stem without the trailing _clipped suffix.
    """
    stem = Path(path).stem

    if stem.endswith("_clipped"):
        stem = stem.removesuffix("_clipped")

    return stem



OLCI_L1_RADIANCE_STEM_PATTERN = re.compile(
    r"^Oa(?:0[1-9]|1[0-9]|2[01])_radiance$",
    flags=re.IGNORECASE,
)


def is_olci_l1_radiance_file(path: str | Path) -> bool:
    """Return True only for Oa01...Oa21 Level-1 radiance NetCDF files."""
    return bool(OLCI_L1_RADIANCE_STEM_PATTERN.fullmatch(normalized_stem(path)))

def detect_slstr_suffix(path: str | Path) -> str | None:
    """
    Detect SLSTR grid suffix from file name.

    Examples:
        S1_radiance_an_clipped.nc -> an
        F1_BT_fn_clipped.nc       -> fn
        geodetic_fn_clipped.nc    -> fn
    """
    stem = normalized_stem(path).lower()

    known_suffixes = [
        "an",
        "ao",
        "bn",
        "bo",
        "cn",
        "co",
        "in",
        "io",
        "fn",
        "fo",
        "tx",
    ]

    for suffix in sorted(known_suffixes, key=len, reverse=True):
        if stem == f"geodetic_{suffix}":
            return suffix

        if stem.endswith(f"_{suffix}"):
            return suffix

    return None


def find_geolocation_file(data_file: str | Path) -> Path:
    """
    Find the matching geolocation file for a clipped Sentinel-3 NetCDF file.

    OLCI:
        geo_coordinates_clipped.nc

    SLSTR:
        geodetic_<suffix>_clipped.nc
    """
    data_file = Path(data_file)
    folder = data_file.parent

    suffix = detect_slstr_suffix(data_file)

    if suffix:
        candidates = [
            folder / f"geodetic_{suffix}_clipped.nc",
            folder / f"geodetic_{suffix}.nc",
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

    candidates = [
        folder / "geo_coordinates_clipped.nc",
        folder / "geo_coordinates.nc",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise NetCDFToGeoTIFFError(
        f"Could not find matching geolocation file for {data_file}"
    )


def find_lat_lon_variable_names(
    dataset: netCDF4.Dataset,
    suffix: str | None = None,
) -> tuple[str, str]:
    """
    Find latitude/longitude variable names inside a NetCDF dataset.

    Handles:
        OLCI:
            latitude / longitude

        SLSTR:
            latitude_an / longitude_an
            latitude_fn / longitude_fn
            etc.
    """
    variable_names = list(dataset.variables.keys())

    if suffix:
        preferred_lat = f"latitude_{suffix}"
        preferred_lon = f"longitude_{suffix}"

        if preferred_lat in dataset.variables and preferred_lon in dataset.variables:
            return preferred_lat, preferred_lon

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

    # Avoid orphan geolocation variables for the first stable version.
    lat_candidates = [
        name for name in lat_candidates if "orphan" not in name.lower()
    ]
    lon_candidates = [
        name for name in lon_candidates if "orphan" not in name.lower()
    ]

    if not lat_candidates or not lon_candidates:
        raise NetCDFToGeoTIFFError(
            "Could not find non-orphan latitude/longitude variables."
        )

    return lat_candidates[0], lon_candidates[0]


def read_lat_lon_arrays(
    geolocation_file: str | Path,
    suffix: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read latitude and longitude arrays from a Sentinel-3 geolocation file.
    """
    with netCDF4.Dataset(geolocation_file, "r") as dataset:
        dataset.set_auto_maskandscale(True)

        lat_name, lon_name = find_lat_lon_variable_names(
            dataset=dataset,
            suffix=suffix,
        )

        latitude = np.asarray(dataset.variables[lat_name][:], dtype=np.float64)
        longitude = np.asarray(dataset.variables[lon_name][:], dtype=np.float64)

    latitude = np.ma.filled(latitude, np.nan)
    longitude = np.ma.filled(longitude, np.nan)

    return latitude, longitude


def get_2d_convertible_variables(path: str | Path) -> list[str]:
    """Return only the science variable that should become a GeoTIFF.

    For OLCI Level-1 radiance files the NetCDF may contain additional 2-D
    uncertainty variables. The active dataset intentionally keeps only the
    primary Oa##_radiance variable, so *_unc is never exported.
    """
    path = Path(path)
    expected_name = normalized_stem(path)
    expected_lower = expected_name.lower()

    variables: list[str] = []

    with netCDF4.Dataset(path, "r") as dataset:
        for name, variable in dataset.variables.items():
            if len(variable.dimensions) != 2:
                continue
            if variable.shape[0] <= 0 or variable.shape[1] <= 0:
                continue

            if is_olci_l1_radiance_file(path):
                if name.lower() == expected_lower:
                    variables.append(name)
                continue

            lowered = name.lower()
            if lowered.endswith("_unc") or "uncertainty" in lowered:
                continue
            if any(token in lowered for token in ("latitude", "longitude", "elevation", "altitude", "orphan")):
                continue
            variables.append(name)

    return variables


def read_data_array(path: str | Path, variable_name: str) -> np.ndarray:
    """
    Read one variable from a NetCDF file as float32.

    Important:
        Some Sentinel-3 flag/classification variables are stored as uint8.
        If they are masked arrays, we must cast to float32 before filling
        missing values with NODATA_FLOAT32. Otherwise NumPy may try to insert
        NaN into uint8 and fail.
    """
    with netCDF4.Dataset(path, "r") as dataset:
        dataset.set_auto_maskandscale(True)

        if variable_name not in dataset.variables:
            raise NetCDFToGeoTIFFError(
                f"Variable {variable_name} not found in {path}"
            )

        variable = dataset.variables[variable_name]
        data = variable[:]

    if np.ma.isMaskedArray(data):
        data = data.astype(np.float32)
        data = np.ma.filled(data, NODATA_FLOAT32)
    else:
        data = np.asarray(data, dtype=np.float32)

    return np.asarray(data, dtype=np.float32)

def estimate_pixel_size(values: np.ndarray, fallback: float) -> float:
    """
    Estimate median pixel size from a 2D latitude/longitude array.
    """
    diffs: list[np.ndarray] = []

    if values.shape[1] > 1:
        diffs.append(np.abs(np.diff(values, axis=1)).ravel())

    if values.shape[0] > 1:
        diffs.append(np.abs(np.diff(values, axis=0)).ravel())

    if not diffs:
        return fallback

    all_diffs = np.concatenate(diffs)
    all_diffs = all_diffs[np.isfinite(all_diffs)]
    all_diffs = all_diffs[all_diffs > 0]

    if all_diffs.size == 0:
        return fallback

    return float(np.median(all_diffs))


def make_bounds_from_lat_lon(
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Build EPSG:4326 GeoTIFF bounds from latitude/longitude arrays.
    """
    valid = np.isfinite(latitude) & np.isfinite(longitude)

    if not np.any(valid):
        raise NetCDFToGeoTIFFError(
            "Latitude/longitude arrays contain no valid points."
        )

    min_lon = float(np.nanmin(longitude[valid]))
    max_lon = float(np.nanmax(longitude[valid]))
    min_lat = float(np.nanmin(latitude[valid]))
    max_lat = float(np.nanmax(latitude[valid]))

    pixel_width = estimate_pixel_size(longitude, fallback=0.01)
    pixel_height = estimate_pixel_size(latitude, fallback=0.01)

    west = min_lon - pixel_width / 2
    east = max_lon + pixel_width / 2
    south = min_lat - pixel_height / 2
    north = max_lat + pixel_height / 2

    if west == east:
        west -= 0.005
        east += 0.005

    if south == north:
        south -= 0.005
        north += 0.005

    return west, south, east, north


def orient_north_up(
    data: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ensure GeoTIFF rows run north-to-south.

    If the first row is south of the last row, flip vertically.
    """
    if latitude.shape[0] < 2:
        return data, latitude, longitude

    first_row_lat = float(np.nanmean(latitude[0, :]))
    last_row_lat = float(np.nanmean(latitude[-1, :]))

    if np.isfinite(first_row_lat) and np.isfinite(last_row_lat):
        if first_row_lat < last_row_lat:
            return np.flipud(data), np.flipud(latitude), np.flipud(longitude)

    return data, latitude, longitude


def normalize_output_variable_name(
    stem: str,
    variable_name: str,
) -> str:
    """
    Build a clean GeoTIFF base name from NetCDF file stem and variable name.

    Examples:
        chlor_a + chlor_a         -> chlor_a
        chlor_a + chlor_a_unc     -> chlor_a_unc

        Oa01_reflectance + Oa01_reflectance
            -> Oa01_reflectance

        Oa01_reflectance + Oa01_reflectance_unc
            -> Oa01_reflectance_unc

        chl_nn + CHL_NN           -> chl_nn
        chl_nn + CHL_NN_unc       -> chl_nn_unc

        tsm_nn + TSM_NN           -> tsm_nn
        tsm_nn + TSM_NN_unc       -> tsm_nn_unc

        iop_lsd + acdm_443        -> iop_lsd_acdm_443
    """
    stem_clean = stem

    if stem_clean.endswith("_clipped"):
        stem_clean = stem_clean.removesuffix("_clipped")

    stem_lower = stem_clean.lower()
    variable_lower = variable_name.lower()

    if variable_lower == stem_lower:
        return stem_clean

    if variable_lower == f"{stem_lower}_unc":
        return f"{stem_clean}_unc"

    # Handles cases like:
    #   stem = chl_nn, variable = CHL_NN
    #   stem = tsm_nn, variable = TSM_NN
    if variable_lower == stem_lower.upper().lower():
        return stem_clean

    # Handles cases like:
    #   stem = chl_nn, variable = CHL_NN_unc
    #   stem = tsm_nn, variable = TSM_NN_unc
    if variable_lower == f"{stem_lower}_unc":
        return f"{stem_clean}_unc"

    # More general duplicate-prefix case:
    #   stem = Oa01_reflectance, variable = Oa01_reflectance_unc
    if variable_lower.startswith(f"{stem_lower}_"):
        suffix = variable_name[len(stem_clean) + 1 :]
        return f"{stem_clean}_{suffix}"

    return f"{stem_clean}_{variable_name}"


def build_output_path(
    input_file: str | Path,
    variable_name: str,
    output_dir: str | Path,
) -> Path:
    """
    Build clean output GeoTIFF path.
    """
    input_file = Path(input_file)
    output_dir = Path(output_dir)

    stem = input_file.stem

    if stem.endswith("_clipped"):
        stem = stem.removesuffix("_clipped")

    output_base_name = normalize_output_variable_name(
        stem=stem,
        variable_name=variable_name,
    )

    output_name = f"{output_base_name}.tif"

    return output_dir / output_name

def _sample_geolocation_gcps(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    max_gcps_per_axis: int = 32,
) -> list[GroundControlPoint]:
    """Build a bounded GCP mesh from 2-D Sentinel-3 geolocation arrays."""
    rows, columns = latitude.shape
    row_step = max(1, int(np.ceil(rows / max_gcps_per_axis)))
    col_step = max(1, int(np.ceil(columns / max_gcps_per_axis)))
    row_indices = list(range(0, rows, row_step))
    col_indices = list(range(0, columns, col_step))
    if row_indices[-1] != rows - 1:
        row_indices.append(rows - 1)
    if col_indices[-1] != columns - 1:
        col_indices.append(columns - 1)

    gcps: list[GroundControlPoint] = []
    for row in row_indices:
        for column in col_indices:
            lat = float(latitude[row, column])
            lon = float(longitude[row, column])
            if not np.isfinite(lat) or not np.isfinite(lon):
                continue
            gcps.append(
                GroundControlPoint(
                    row=float(row) + 0.5,
                    col=float(column) + 0.5,
                    x=lon,
                    y=lat,
                )
            )
    if len(gcps) < 4:
        raise NetCDFToGeoTIFFError(
            f"Not enough valid geolocation control points: {len(gcps)}"
        )
    return gcps


def write_geotiff(
    output_path: str | Path,
    data: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    overwrite: bool = False,
) -> Path:
    """Write a north-up EPSG:4326 GeoTIFF using the true 2-D swath geolocation.

    OLCI pixels do not form a north-up affine grid. The old implementation
    assigned a single transform from min/max longitude/latitude, which can
    rotate/shear the image content relative to the real coastline. This
    implementation performs an actual GCP warp from the 2-D geolocation mesh.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        try:
            with rasterio.open(output_path) as existing:
                if existing.tags().get("sentinel3_geolocation_method") == "2d_lat_lon_gcp_warp":
                    return output_path
        except Exception:
            pass
        overwrite = True

    if data.shape != latitude.shape or data.shape != longitude.shape:
        raise NetCDFToGeoTIFFError(
            f"Data/geolocation shape mismatch: data={data.shape}, "
            f"lat={latitude.shape}, lon={longitude.shape}"
        )

    data_out = np.asarray(data, dtype=np.float32)
    data_out = np.where(np.isfinite(data_out), data_out, NODATA_FLOAT32).astype(np.float32)
    gcps = _sample_geolocation_gcps(latitude, longitude)

    # Use the geolocation envelope only to define a north-up DESTINATION
    # grid.  Crucially, the source array is NOT assigned this affine.  The
    # source is warped through the sampled GCPs below, so rotation/shear in
    # the OLCI swath is respected.  Keeping the source row/column count here
    # provides a compact intermediate raster; the final package is warped
    # directly from NetCDF onto the exact S2 target grid.
    valid_geo = np.isfinite(latitude) & np.isfinite(longitude)
    if not np.any(valid_geo):
        raise NetCDFToGeoTIFFError("No finite latitude/longitude pixels were found.")
    west = float(np.nanmin(longitude[valid_geo]))
    east = float(np.nanmax(longitude[valid_geo]))
    south = float(np.nanmin(latitude[valid_geo]))
    north = float(np.nanmax(latitude[valid_geo]))
    width = int(data_out.shape[1])
    height = int(data_out.shape[0])
    if not west < east or not south < north or width <= 0 or height <= 0:
        raise NetCDFToGeoTIFFError(
            "Invalid geolocation envelope/output dimensions: "
            f"bounds=({west}, {south}, {east}, {north}), size={width}x{height}"
        )
    transform = from_bounds(west, south, east, north, width=width, height=height)

    warped = np.full((height, width), NODATA_FLOAT32, dtype=np.float32)
    reproject(
        source=data_out,
        destination=warped,
        gcps=gcps,
        src_crs="EPSG:4326",
        src_nodata=NODATA_FLOAT32,
        dst_transform=transform,
        dst_crs="EPSG:4326",
        dst_nodata=NODATA_FLOAT32,
        resampling=Resampling.nearest,
        num_threads=1,
        warp_mem_limit=64,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NODATA_FLOAT32,
        compress="deflate",
        tiled=False,
        BIGTIFF="IF_SAFER",
    ) as destination:
        destination.write(warped, 1)
        destination.update_tags(
            sentinel3_geolocation_method="2d_lat_lon_gcp_warp",
            resampling="nearest",
        )

    return output_path


def convert_netcdf_file_to_geotiffs(
    input_file: str | Path,
    output_dir: str | Path,
    variables: list[str] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """
    Convert one clipped OLCI L1 radiance NetCDF file to its radiance GeoTIFF.
    """
    input_file = Path(input_file)
    output_dir = Path(output_dir)

    if not input_file.exists():
        return [
            {
                "status": "failed",
                "input_file": str(input_file),
                "error": "input file does not exist",
            }
        ]

    if not is_netcdf_file(input_file):
        return [
            {
                "status": "skipped_not_netcdf",
                "input_file": str(input_file),
            }
        ]

    if is_support_netcdf_file(input_file):
        return [
            {
                "status": "skipped_support_file",
                "input_file": str(input_file),
            }
        ]

    suffix = detect_slstr_suffix(input_file)

    try:
        geolocation_file = find_geolocation_file(input_file)

        latitude, longitude = read_lat_lon_arrays(
            geolocation_file=geolocation_file,
            suffix=suffix,
        )

        if variables is None:
            variables = get_2d_convertible_variables(input_file)

        if is_olci_l1_radiance_file(input_file) and not variables:
            return [
                {
                    "status": "failed",
                    "input_file": str(input_file),
                    "error": (
                        "OLCI L1 radiance NetCDF does not contain its expected "
                        f"primary variable: {normalized_stem(input_file)}"
                    ),
                }
            ]

        results: list[dict[str, Any]] = []

        for variable_name in variables:
            try:
                data = read_data_array(
                    path=input_file,
                    variable_name=variable_name,
                )

                if data.shape != latitude.shape:
                    results.append(
                        {
                            "status": "skipped_shape_mismatch",
                            "input_file": str(input_file),
                            "geolocation_file": str(geolocation_file),
                            "variable": variable_name,
                            "data_shape": list(data.shape),
                            "geolocation_shape": list(latitude.shape),
                        }
                    )
                    continue

                output_path = build_output_path(
                    input_file=input_file,
                    variable_name=variable_name,
                    output_dir=output_dir,
                )

                written_path = write_geotiff(
                    output_path=output_path,
                    data=data,
                    latitude=latitude,
                    longitude=longitude,
                    overwrite=overwrite,
                )

                results.append(
                    {
                        "status": "converted",
                        "input_file": str(input_file),
                        "geolocation_file": str(geolocation_file),
                        "variable": variable_name,
                        "output_path": str(written_path),
                    }
                )

            except Exception as exc:
                results.append(
                    {
                        "status": "failed",
                        "input_file": str(input_file),
                        "variable": variable_name,
                        "error": str(exc),
                    }
                )

        if not results:
            return [
                {
                    "status": "skipped_no_convertible_variables",
                    "input_file": str(input_file),
                }
            ]

        return results

    except Exception as exc:
        return [
            {
                "status": "failed",
                "input_file": str(input_file),
                "error": str(exc),
            }
        ]


def convert_folder_to_geotiffs(
    input_dir: str | Path,
    output_dir: str | Path,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """
    Convert all *_clipped.nc files inside a folder recursively.

    Output GeoTIFFs are grouped by product folder name.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    results: list[dict[str, Any]] = []

    for path in sorted(input_dir.rglob("*_clipped.nc")):
        results.extend(
            convert_netcdf_file_to_geotiffs(
                input_file=path,
                output_dir=output_dir / path.parent.name,
                variables=None,
                overwrite=overwrite,
            )
        )

    return results


def collect_product_dirs_from_netcdf_clip_results(
    netcdf_clip_results: list[dict[str, Any]],
) -> list[Path]:
    """
    Collect unique Sentinel-3 product folders from NetCDF clipping results.
    """
    product_dirs: set[Path] = set()

    for row in netcdf_clip_results:
        product_dir = row.get("product_dir")

        if product_dir:
            product_dirs.add(Path(product_dir))

    return sorted(product_dirs)


def convert_product_folder_clipped_netcdfs_to_geotiffs(
    product_dir: str | Path,
    overwrite: bool = False,
    delete_source_nc: bool = True,
) -> list[dict[str, Any]]:
    """
    Convert useful *_clipped.nc files inside one Sentinel-3 product folder
    to GeoTIFFs.

    Output GeoTIFFs are written inside the same product folder.

    If delete_source_nc=True:
        all *_clipped.nc files are deleted after conversion, but only if
        there are no hard failures.
    """
    product_dir = Path(product_dir)

    results: list[dict[str, Any]] = []

    clipped_nc_files = sorted(product_dir.glob("*_clipped.nc"))

    for nc_file in clipped_nc_files:
        file_results = convert_netcdf_file_to_geotiffs(
            input_file=nc_file,
            output_dir=product_dir,
            variables=None,
            overwrite=overwrite,
        )

        results.extend(file_results)

    hard_failures = [
        row
        for row in results
        if row.get("status") == "failed"
    ]

    deleted_files: list[str] = []

    if delete_source_nc and not hard_failures:
        for nc_file in clipped_nc_files:
            if nc_file.exists():
                nc_file.unlink()
                deleted_files.append(str(nc_file))

    results.append(
        {
            "status": "source_netcdfs_deleted"
            if deleted_files
            else "source_netcdfs_kept",
            "product_dir": str(product_dir),
            "deleted_count": len(deleted_files),
            "deleted_files": deleted_files,
        }
    )

    return results


def convert_netcdf_clip_results_to_geotiffs(
    netcdf_clip_results: list[dict[str, Any]],
    overwrite: bool = False,
    delete_source_nc: bool = True,
) -> list[dict[str, Any]]:
    """
    Convert all Sentinel-3 product folders produced by NetCDF clipping
    to GeoTIFFs.
    """
    all_results: list[dict[str, Any]] = []

    product_dirs = collect_product_dirs_from_netcdf_clip_results(
        netcdf_clip_results=netcdf_clip_results,
    )

    for product_dir in product_dirs:
        product_results = convert_product_folder_clipped_netcdfs_to_geotiffs(
            product_dir=product_dir,
            overwrite=overwrite,
            delete_source_nc=delete_source_nc,
        )

        all_results.extend(product_results)

    return all_results


def summarize_netcdf_geotiff_results(
    results: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Summarize Sentinel-3 NetCDF-to-GeoTIFF conversion statuses.
    """
    summary: dict[str, int] = {}

    for row in results:
        status = row.get("status", "unknown")
        summary[status] = summary.get(status, 0) + 1

    return summary


def summarize_results(results: list[dict[str, Any]]) -> dict[str, int]:
    """
    Summarize standalone CLI conversion results.
    """
    return summarize_netcdf_geotiff_results(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert clipped OLCI Level-1 radiance NetCDF files to EPSG:4326 GeoTIFFs."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input clipped .nc file or folder containing clipped .nc files.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output folder for GeoTIFF files.",
    )

    parser.add_argument(
        "--variables",
        nargs="*",
        default=None,
        help="Optional variable names to convert for a single file.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing GeoTIFF files.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_file():
        results = convert_netcdf_file_to_geotiffs(
            input_file=input_path,
            output_dir=args.output_dir,
            variables=args.variables,
            overwrite=args.overwrite,
        )
    else:
        results = convert_folder_to_geotiffs(
            input_dir=input_path,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )

    print("NetCDF to GeoTIFF conversion counts:")
    print(summarize_results(results))

    for row in results:
        print(row)


if __name__ == "__main__":
    main()