from __future__ import annotations
from stac.pipeline_runtime import optimized_enabled, profiled, record_timing

import argparse
import json
import math
import re
import shutil
import traceback
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import netCDF4
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.control import GroundControlPoint
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from stac.sentinel2_packager import normalize_target_grid, target_grid_fingerprint


NODATA_FLOAT32 = -9999.0

OLCI_L1_COLLECTIONS = {
    "sentinel-3-olci-1-efr-ntc",
}

OLCI_L2_LAND_COLLECTIONS = {
    "sentinel-3-olci-2-lfr-nrt",
    "sentinel-3-olci-2-lfr-ntc",
}

OLCI_L2_WATER_COLLECTIONS = {
    "sentinel-3-olci-2-wfr-nrt",
    "sentinel-3-olci-2-wfr-ntc",
}

SLSTR_L1_COLLECTIONS = {
    "sentinel-3-sl-1-rbt-nrt",
    "sentinel-3-sl-1-rbt-ntc",
}

SUPPORTED_SENTINEL3_COLLECTIONS = set(OLCI_L1_COLLECTIONS)


OLCI_BAND_PATTERN = re.compile(r"^Oa(?P<number>\d{2})_", re.IGNORECASE)
SLSTR_MEASUREMENT_PATTERN = re.compile(
    r"^(?P<channel>S[1-9]|F[12])_(?P<kind>radiance|BT)_(?P<suffix>[a-z0-9]+)$",
    re.IGNORECASE,
)
SLSTR_UNCERTAINTY_PATTERN = re.compile(
    r"^(?P<channel>S[1-9]|F[12])_(?P<kind>radiance|BT)_(?P<suffix>[a-z0-9]+)_(?:unc|uncertainty)$",
    re.IGNORECASE,
)

QUALITY_KEYWORDS = (
    "quality",
    "flag",
    "flags",
    "qsf",
    "wqsf",
    "confidence",
    "exception",
    "cloud",
)

UNCERTAINTY_KEYWORDS = (
    "_unc",
    "uncertainty",
    "_error",
)

OLCI_ANCILLARY_PREFIXES = (
    "geo_coordinates",
    "instrument_data",
    "tie_geo_coordinates",
    "tie_geometries",
    "tie_meteo",
    "time_coordinates",
)

SLSTR_ANCILLARY_PREFIXES = (
    "geodetic_",
    "geometry_",
    "met_",
    "time_",
    "cartesian_",
    "indices_",
    "viscal",
)

ANCILLARY_EXCLUDED_VARIABLE_KEYWORDS = (
    "latitude",
    "longitude",
    "altitude",
    "elevation",
    "time",
    "orphan",
)


class Sentinel3PackagingError(RuntimeError):
    """Raised when Sentinel-3 packaging fails."""


def _python_scalar(value: Any) -> Any:
    """Convert NumPy/NetCDF scalar values to JSON-safe Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json_default(value: Any) -> Any:
    """Fallback serializer for NumPy values, paths, arrays and CRS objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, CRS):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class ProductProfile:
    family: str
    package_prefix: str
    default_resolution_m: float


@dataclass(frozen=True)
class RasterSource:
    path: Path
    band_name: str
    category: str
    group: str


@dataclass
class ArraySource:
    array: np.ndarray
    band_name: str
    source_path: str
    source_variable: str | None = None
    source_dtype: str | None = None
    source_nodata: float | int | None = None


def normalize_collection(collection: str) -> str:
    value = collection.strip().lower()

    if value not in SUPPORTED_SENTINEL3_COLLECTIONS:
        raise Sentinel3PackagingError(
            "Unsupported Sentinel-3 collection: "
            f"{collection}. Supported collections: "
            + ", ".join(sorted(SUPPORTED_SENTINEL3_COLLECTIONS))
        )

    return value


def product_profile(collection: str) -> ProductProfile:
    collection = normalize_collection(collection)

    if collection in OLCI_L1_COLLECTIONS:
        return ProductProfile(
            family="olci_l1_efr",
            package_prefix="S3_OLCI_L1_EFR",
            default_resolution_m=300.0,
        )

    if collection in OLCI_L2_LAND_COLLECTIONS:
        return ProductProfile(
            family="olci_l2_lfr",
            package_prefix="S3_OLCI_L2_LFR",
            default_resolution_m=300.0,
        )

    if collection in OLCI_L2_WATER_COLLECTIONS:
        return ProductProfile(
            family="olci_l2_wfr",
            package_prefix="S3_OLCI_L2_WFR",
            default_resolution_m=300.0,
        )

    return ProductProfile(
        family="slstr_l1_rbt",
        package_prefix="S3_SLSTR_L1_RBT",
        default_resolution_m=500.0,
    )


def sanitize_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_")


def normalized_stem(path: str | Path) -> str:
    stem = Path(path).stem

    if stem.lower().endswith("_clipped"):
        stem = stem[: -len("_clipped")]

    return stem


def resolve_date_dir(
    input_dir: str | Path,
    collection: str,
    date: str,
) -> Path:
    input_path = Path(input_dir)
    collection = normalize_collection(collection)

    if input_path.name == date:
        date_dir = input_path
    elif input_path.name.lower() == collection:
        date_dir = input_path / date
    else:
        date_dir = input_path / collection / date

    if not date_dir.exists():
        raise Sentinel3PackagingError(
            f"Could not find Sentinel-3 date folder: {date_dir}"
        )

    return date_dir


def product_dirs(date_dir: Path) -> list[Path]:
    directories = sorted(
        [path for path in date_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name.lower(),
    )

    # Some older runs stored a product directly in the date folder.
    if directories:
        return directories

    if any(date_dir.glob("*.tif")) or any(date_dir.glob("*.nc")):
        return [date_dir]

    return []


def utm_epsg_from_lon_lat(lon: float, lat: float) -> int:
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(zone, 60))
    return (32600 if lat >= 0 else 32700) + zone


def build_target_grid(
    bbox: list[float],
    resolution_m: float,
    target_epsg: int | None = None,
) -> dict[str, Any]:
    if len(bbox) != 4:
        raise Sentinel3PackagingError(
            "bbox must be [min_lon, min_lat, max_lon, max_lat]"
        )

    min_lon, min_lat, max_lon, max_lat = bbox

    if min_lon >= max_lon or min_lat >= max_lat:
        raise Sentinel3PackagingError(f"Invalid bbox: {bbox}")

    if resolution_m <= 0:
        raise Sentinel3PackagingError("resolution_m must be positive")

    if target_epsg is None:
        center_lon = (min_lon + max_lon) / 2.0
        center_lat = (min_lat + max_lat) / 2.0
        target_epsg = utm_epsg_from_lon_lat(center_lon, center_lat)

    target_crs = CRS.from_epsg(target_epsg)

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
        raise Sentinel3PackagingError(
            f"Invalid target dimensions: width={width}, height={height}"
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
        "resolution_m": float(resolution_m),
        "bounds": {
            "left": float(left),
            "bottom": float(adjusted_bottom),
            "right": float(adjusted_right),
            "top": float(top),
        },
    }



def _resolve_olci_target_grid(
    bbox: list[float],
    *,
    target_resolution_m: float,
    target_epsg: int | None,
    target_grid: dict[str, Any] | None,
) -> tuple[dict[str, Any], bool]:
    """Return either the exact external grid or the normal native OLCI grid."""
    if target_grid is None:
        return (
            build_target_grid(
                bbox=bbox,
                resolution_m=float(target_resolution_m),
                target_epsg=target_epsg,
            ),
            False,
        )

    grid = normalize_target_grid(target_grid)
    if target_epsg is not None and grid["crs"] != CRS.from_epsg(int(target_epsg)):
        raise Sentinel3PackagingError(
            "Explicit target_grid CRS does not match target_epsg."
        )
    return grid, True


def is_uncertainty_name(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in UNCERTAINTY_KEYWORDS)


def is_quality_name(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in QUALITY_KEYWORDS)


def is_generated_package_tif(path: Path) -> bool:
    lowered = path.name.lower()
    generated_prefixes = (
        "measurements_",
        "uncertainties_",
        "quality_flags_",
        "valid_data_mask_",
        "ancillary_",
    )
    return lowered.startswith(generated_prefixes)


def olci_measurement_sort_key(name: str) -> tuple[int, int, str]:
    match = OLCI_BAND_PATTERN.match(name)

    if match:
        return (0, int(match.group("number")), name.lower())

    return (1, 0, name.lower())


def classify_olci_tifs(product_dir: Path) -> dict[str, list[RasterSource]]:
    """Classify only the 21 OLCI Level-1 radiance GeoTIFFs.

    Uncertainty, quality, mask and ancillary TIFFs are intentionally ignored.
    """
    measurements: list[RasterSource] = []
    radiance_pattern = re.compile(
        r"^Oa(?:0[1-9]|1[0-9]|2[01])_radiance$",
        flags=re.IGNORECASE,
    )

    for path in sorted(product_dir.glob("*.tif")):
        if is_generated_package_tif(path):
            continue

        name = normalized_stem(path)
        if not radiance_pattern.fullmatch(name):
            continue

        measurements.append(
            RasterSource(
                path=path,
                band_name=name,
                category="measurement",
                group="300m",
            )
        )

    measurements.sort(key=lambda source: olci_measurement_sort_key(source.band_name))
    return {
        "measurements": measurements,
        "uncertainties": [],
        "quality": [],
    }


def slstr_view_from_suffix(suffix: str) -> str:
    lowered = suffix.lower()

    if lowered.endswith("n"):
        return "nadir"

    if lowered.endswith("o"):
        return "oblique"

    return "other"


def slstr_resolution_from_channel(channel: str) -> int:
    channel = channel.upper()

    if channel in {"S1", "S2", "S3", "S4", "S5", "S6"}:
        return 500

    return 1000


def slstr_group_name(channel: str, suffix: str) -> str:
    resolution = slstr_resolution_from_channel(channel)
    view = slstr_view_from_suffix(suffix)
    return f"{view}_{resolution}m"


def slstr_group_from_generic_name(name: str) -> str | None:
    stem = name.lower()
    suffix = stem.rsplit("_", 1)[-1] if "_" in stem else ""
    view = slstr_view_from_suffix(suffix)

    if suffix[:1] in {"a", "b", "c"}:
        return f"{view}_500m"

    if suffix[:1] in {"i", "f"}:
        return f"{view}_1000m"

    return None


def classify_slstr_tifs(product_dir: Path) -> dict[str, dict[str, list[RasterSource]]]:
    output: dict[str, dict[str, list[RasterSource]]] = {}

    def add(source: RasterSource) -> None:
        output.setdefault(source.group, {})
        output[source.group].setdefault(source.category, [])
        output[source.group][source.category].append(source)

    for path in sorted(product_dir.glob("*.tif")):
        if is_generated_package_tif(path):
            continue

        name = normalized_stem(path)

        uncertainty_match = SLSTR_UNCERTAINTY_PATTERN.fullmatch(name)
        if uncertainty_match:
            group = slstr_group_name(
                uncertainty_match.group("channel"),
                uncertainty_match.group("suffix"),
            )
            add(
                RasterSource(
                    path=path,
                    band_name=name,
                    category="uncertainty",
                    group=group,
                )
            )
            continue

        measurement_match = SLSTR_MEASUREMENT_PATTERN.fullmatch(name)
        if measurement_match:
            group = slstr_group_name(
                measurement_match.group("channel"),
                measurement_match.group("suffix"),
            )
            add(
                RasterSource(
                    path=path,
                    band_name=name,
                    category="measurement",
                    group=group,
                )
            )
            continue

        if is_quality_name(name):
            group = slstr_group_from_generic_name(name)
            if group is not None:
                add(
                    RasterSource(
                        path=path,
                        band_name=name,
                        category="quality",
                        group=group,
                    )
                )

    for group in output.values():
        for sources in group.values():
            sources.sort(key=lambda source: source.band_name.lower())

    return output


def reproject_tif_float32(
    source_path: Path,
    target_grid: dict[str, Any],
) -> np.ndarray:
    destination = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_FLOAT32,
        dtype=np.float32,
    )

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel3PackagingError(f"Raster has no CRS: {source_path}")

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=target_grid["transform"],
            dst_crs=target_grid["crs"],
            dst_nodata=NODATA_FLOAT32,
            resampling=Resampling.nearest,
        )

    return destination


def reproject_tif_native(
    source_path: Path,
    target_grid: dict[str, Any],
) -> ArraySource:
    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel3PackagingError(f"Raster has no CRS: {source_path}")

        source_dtype = np.dtype(src.dtypes[0])

        # Generic legacy conversion may have changed integer flags to float32.
        # Keep the source dtype here; original integer flags are preferred from
        # clipped NetCDF files by collect_quality_from_netcdf().
        if np.issubdtype(source_dtype, np.integer):
            fill_value: float | int = int(src.nodata or 0)
            destination = np.full(
                (target_grid["height"], target_grid["width"]),
                fill_value,
                dtype=source_dtype,
            )
        else:
            fill_value = NODATA_FLOAT32
            destination = np.full(
                (target_grid["height"], target_grid["width"]),
                fill_value,
                dtype=np.float32,
            )

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=target_grid["transform"],
            dst_crs=target_grid["crs"],
            dst_nodata=fill_value,
            resampling=Resampling.nearest,
        )

    return ArraySource(
        array=destination,
        band_name=normalized_stem(source_path),
        source_path=str(source_path),
        source_dtype=str(destination.dtype),
        source_nodata=fill_value,
    )


def find_lat_lon_variable_names(
    dataset: netCDF4.Dataset,
    suffix: str | None = None,
) -> tuple[str, str]:
    if suffix:
        preferred_lat = f"latitude_{suffix}"
        preferred_lon = f"longitude_{suffix}"

        if preferred_lat in dataset.variables and preferred_lon in dataset.variables:
            return preferred_lat, preferred_lon

    lat_candidates = [
        name
        for name in dataset.variables
        if "latitude" in name.lower() or name.lower() in {"lat", "latitudes"}
    ]
    lon_candidates = [
        name
        for name in dataset.variables
        if "longitude" in name.lower() or name.lower() in {"lon", "longitudes"}
    ]

    lat_candidates = [name for name in lat_candidates if "orphan" not in name.lower()]
    lon_candidates = [name for name in lon_candidates if "orphan" not in name.lower()]

    if not lat_candidates or not lon_candidates:
        raise Sentinel3PackagingError(
            "Could not find latitude/longitude variables in geolocation file."
        )

    return lat_candidates[0], lon_candidates[0]


def find_existing_file(product_dir: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        candidate = product_dir / name
        if candidate.exists():
            return candidate

    return None


def find_olci_geolocation_file(
    product_dir: Path,
    variable_dimensions: tuple[str, ...],
) -> Path | None:
    if any(dimension.startswith("tie_") for dimension in variable_dimensions):
        return find_existing_file(
            product_dir,
            ["tie_geo_coordinates_clipped.nc", "tie_geo_coordinates.nc"],
        )

    return find_existing_file(
        product_dir,
        ["geo_coordinates_clipped.nc", "geo_coordinates.nc"],
    )


def netcdf_grid_suffix(path: Path) -> str | None:
    stem = normalized_stem(path).lower()

    if "_" not in stem:
        return None

    return stem.rsplit("_", 1)[-1]


def find_slstr_geolocation_file(
    product_dir: Path,
    suffix: str | None,
) -> Path | None:
    if not suffix:
        return None

    return find_existing_file(
        product_dir,
        [f"geodetic_{suffix}_clipped.nc", f"geodetic_{suffix}.nc"],
    )


def read_geolocation_arrays(
    geolocation_path: Path,
    suffix: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    with netCDF4.Dataset(geolocation_path, "r") as dataset:
        dataset.set_auto_maskandscale(True)
        lat_name, lon_name = find_lat_lon_variable_names(dataset, suffix=suffix)
        latitude = dataset.variables[lat_name][:]
        longitude = dataset.variables[lon_name][:]

    latitude = np.ma.filled(latitude, np.nan).astype(np.float64)
    longitude = np.ma.filled(longitude, np.nan).astype(np.float64)
    return latitude, longitude


def reproject_geolocated_array(
    source_array: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    target_grid: dict[str, Any],
    source_nodata: float | int | None,
    destination_dtype: np.dtype,
    destination_nodata: float | int,
) -> np.ndarray:
    """
    Reproject a swath-style array using a bounded set of GCPs.

    This intentionally avoids ``src_geoloc_array``. Some Rasterio/GDAL builds
    either do not support that argument or can terminate the Python process
    while constructing the geolocation transformer. A regular GCP warp is
    slower than an affine warp but is stable across older Windows builds and
    preserves the curved Sentinel-3 swath geometry better than using only the
    latitude/longitude bounds.
    """
    source_array = np.asarray(source_array)
    longitude = np.asarray(longitude, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)

    if source_array.shape != longitude.shape or source_array.shape != latitude.shape:
        raise Sentinel3PackagingError(
            "Data/geolocation shape mismatch: "
            f"data={source_array.shape}, lon={longitude.shape}, lat={latitude.shape}"
        )

    rows, columns = source_array.shape
    max_gcps_per_axis = 32
    row_step = max(1, int(math.ceil(rows / max_gcps_per_axis)))
    col_step = max(1, int(math.ceil(columns / max_gcps_per_axis)))

    row_indices = list(range(0, rows, row_step))
    col_indices = list(range(0, columns, col_step))
    if row_indices[-1] != rows - 1:
        row_indices.append(rows - 1)
    if col_indices[-1] != columns - 1:
        col_indices.append(columns - 1)

    gcps: list[GroundControlPoint] = []
    for row in row_indices:
        for column in col_indices:
            lon = longitude[row, column]
            lat = latitude[row, column]
            if not np.isfinite(lon) or not np.isfinite(lat):
                continue
            gcps.append(
                GroundControlPoint(
                    row=float(row) + 0.5,
                    col=float(column) + 0.5,
                    x=float(lon),
                    y=float(lat),
                )
            )

    if len(gcps) < 4:
        raise Sentinel3PackagingError(
            f"Not enough valid geolocation control points: {len(gcps)}"
        )

    destination = np.full(
        (target_grid["height"], target_grid["width"]),
        destination_nodata,
        dtype=destination_dtype,
    )

    reproject(
        source=source_array,
        destination=destination,
        gcps=gcps,
        src_crs="EPSG:4326",
        src_nodata=_python_scalar(source_nodata),
        dst_transform=target_grid["transform"],
        dst_crs=target_grid["crs"],
        dst_nodata=_python_scalar(destination_nodata),
        resampling=Resampling.nearest,
        num_threads=1,
        warp_mem_limit=64,
    )

    return destination


def numeric_2d_variables(path: Path) -> list[str]:
    variables: list[str] = []

    with netCDF4.Dataset(path, "r") as dataset:
        for name, variable in dataset.variables.items():
            if len(variable.dimensions) != 2:
                continue

            dtype = np.dtype(variable.dtype)
            if not (np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.bool_)):
                continue

            variables.append(name)

    return variables


def read_netcdf_variable_raw(
    path: Path,
    variable_name: str,
    apply_scale: bool,
) -> tuple[np.ndarray, float | int | None, str]:
    with netCDF4.Dataset(path, "r") as dataset:
        dataset.set_auto_maskandscale(apply_scale)
        variable = dataset.variables[variable_name]
        data = variable[:]

        fill_value = (
            variable.getncattr("_FillValue")
            if "_FillValue" in variable.ncattrs()
            else None
        )

        if np.ma.isMaskedArray(data):
            if fill_value is None:
                fill_value = 0 if not apply_scale else NODATA_FLOAT32
            data = np.ma.filled(data, fill_value)

        return np.asarray(data), _python_scalar(fill_value), str(variable.dtype)


def quality_netcdf_files(product_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in product_dir.glob("*.nc")
        if is_quality_name(normalized_stem(path))
    )


def support_netcdf_files(product_dir: Path, family: str) -> list[Path]:
    prefixes = (
        OLCI_ANCILLARY_PREFIXES
        if family.startswith("olci_")
        else SLSTR_ANCILLARY_PREFIXES
    )

    return sorted(
        path
        for path in product_dir.glob("*.nc")
        if normalized_stem(path).lower().startswith(prefixes)
    )


def collect_quality_from_netcdf(
    product_dir: Path,
    family: str,
    target_grids: dict[str, dict[str, Any]],
) -> dict[str, list[ArraySource]]:
    output: dict[str, list[ArraySource]] = {}

    for nc_path in quality_netcdf_files(product_dir):
        suffix = netcdf_grid_suffix(nc_path) if family == "slstr_l1_rbt" else None

        for variable_name in numeric_2d_variables(nc_path):
            if not is_quality_name(variable_name) and not is_quality_name(nc_path.stem):
                continue

            with netCDF4.Dataset(nc_path, "r") as dataset:
                variable = dataset.variables[variable_name]
                dimensions = tuple(variable.dimensions)

            if family.startswith("olci_"):
                group = "300m"
                geolocation_path = find_olci_geolocation_file(product_dir, dimensions)
                geolocation_suffix = None
            else:
                group = slstr_group_from_generic_name(normalized_stem(nc_path))
                if group is None:
                    continue
                geolocation_path = find_slstr_geolocation_file(product_dir, suffix)
                geolocation_suffix = suffix

            if geolocation_path is None or group not in target_grids:
                continue

            data, source_nodata, source_dtype = read_netcdf_variable_raw(
                nc_path,
                variable_name,
                apply_scale=False,
            )
            longitude, latitude = None, None
            latitude, longitude = read_geolocation_arrays(
                geolocation_path,
                suffix=geolocation_suffix,
            )

            source_dtype_np = np.dtype(data.dtype)
            if np.issubdtype(source_dtype_np, np.bool_):
                source_dtype_np = np.dtype("uint8")
                data = data.astype(source_dtype_np)

            destination_nodata: float | int = (
                int(source_nodata)
                if source_nodata is not None and np.issubdtype(source_dtype_np, np.integer)
                else 0
                if np.issubdtype(source_dtype_np, np.integer)
                else NODATA_FLOAT32
            )

            destination_dtype = (
                source_dtype_np
                if np.issubdtype(source_dtype_np, np.integer)
                else np.dtype("float32")
            )

            projected = reproject_geolocated_array(
                source_array=data,
                longitude=longitude,
                latitude=latitude,
                target_grid=target_grids[group],
                source_nodata=source_nodata,
                destination_dtype=destination_dtype,
                destination_nodata=destination_nodata,
            )

            output.setdefault(group, []).append(
                ArraySource(
                    array=projected,
                    band_name=variable_name,
                    source_path=str(nc_path),
                    source_variable=variable_name,
                    source_dtype=source_dtype,
                    source_nodata=source_nodata,
                )
            )

    for sources in output.values():
        sources.sort(key=lambda source: source.band_name.lower())

    return output


def collect_ancillary_from_netcdf(
    product_dir: Path,
    family: str,
    target_grids: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[ArraySource]], list[dict[str, Any]]]:
    output: dict[str, list[ArraySource]] = {}
    skipped: list[dict[str, Any]] = []

    for nc_path in support_netcdf_files(product_dir, family):
        suffix = netcdf_grid_suffix(nc_path) if family == "slstr_l1_rbt" else None

        with netCDF4.Dataset(nc_path, "r") as dataset:
            variable_names = list(dataset.variables.keys())

        for variable_name in variable_names:
            lowered = variable_name.lower()

            if any(keyword in lowered for keyword in ANCILLARY_EXCLUDED_VARIABLE_KEYWORDS):
                skipped.append(
                    {
                        "source_file": str(nc_path),
                        "variable": variable_name,
                        "reason": "coordinate/time/non-raster variable",
                    }
                )
                continue

            with netCDF4.Dataset(nc_path, "r") as dataset:
                variable = dataset.variables[variable_name]
                dimensions = tuple(variable.dimensions)
                dtype = np.dtype(variable.dtype)

                if len(dimensions) != 2:
                    skipped.append(
                        {
                            "source_file": str(nc_path),
                            "variable": variable_name,
                            "reason": "not a 2D variable",
                        }
                    )
                    continue

                if not (
                    np.issubdtype(dtype, np.number)
                    or np.issubdtype(dtype, np.bool_)
                ):
                    skipped.append(
                        {
                            "source_file": str(nc_path),
                            "variable": variable_name,
                            "reason": "non-numeric variable",
                        }
                    )
                    continue

            if family.startswith("olci_"):
                group = "300m"
                geolocation_path = find_olci_geolocation_file(product_dir, dimensions)
                geolocation_suffix = None
            else:
                group = slstr_group_from_generic_name(normalized_stem(nc_path))
                geolocation_path = find_slstr_geolocation_file(product_dir, suffix)
                geolocation_suffix = suffix

            if group is None or geolocation_path is None or group not in target_grids:
                skipped.append(
                    {
                        "source_file": str(nc_path),
                        "variable": variable_name,
                        "reason": "no matching target/geolocation grid",
                    }
                )
                continue

            try:
                data, source_nodata, source_dtype = read_netcdf_variable_raw(
                    nc_path,
                    variable_name,
                    apply_scale=True,
                )
                latitude, longitude = read_geolocation_arrays(
                    geolocation_path,
                    suffix=geolocation_suffix,
                )
                data_float = np.asarray(data, dtype=np.float32)
                projected = reproject_geolocated_array(
                    source_array=data_float,
                    longitude=longitude,
                    latitude=latitude,
                    target_grid=target_grids[group],
                    source_nodata=source_nodata,
                    destination_dtype=np.dtype("float32"),
                    destination_nodata=NODATA_FLOAT32,
                )
            except Exception as exc:
                skipped.append(
                    {
                        "source_file": str(nc_path),
                        "variable": variable_name,
                        "reason": str(exc),
                    }
                )
                continue

            band_name = f"{normalized_stem(nc_path)}_{variable_name}"
            output.setdefault(group, []).append(
                ArraySource(
                    array=projected,
                    band_name=band_name,
                    source_path=str(nc_path),
                    source_variable=variable_name,
                    source_dtype=source_dtype,
                    source_nodata=source_nodata,
                )
            )

    for sources in output.values():
        sources.sort(key=lambda source: source.band_name.lower())

    return output, skipped


def write_float32_stack(
    output_path: Path,
    sources: list[ArraySource],
    target_grid: dict[str, Any],
    overwrite: bool,
) -> Path | None:
    if not sources:
        return None

    if output_path.exists() and not overwrite:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=target_grid["height"],
        width=target_grid["width"],
        count=len(sources),
        dtype="float32",
        crs=target_grid["crs"],
        transform=target_grid["transform"],
        nodata=NODATA_FLOAT32,
        compress="deflate",
        tiled=True,
        BIGTIFF="IF_SAFER",
    ) as destination:
        for index, source in enumerate(sources, start=1):
            destination.write(source.array.astype(np.float32), index)
            destination.set_band_description(index, source.band_name)

        destination.update_tags(
            band_names=",".join(source.band_name for source in sources),
            target_resolution_m=str(target_grid["resolution_m"]),
            resampling="nearest",
        )

    return output_path


def common_quality_dtype(sources: list[ArraySource]) -> np.dtype:
    dtypes = [np.dtype(source.array.dtype) for source in sources]

    if any(np.issubdtype(dtype, np.floating) for dtype in dtypes):
        return np.dtype("float32")

    result = np.result_type(*dtypes)

    if np.issubdtype(result, np.bool_):
        return np.dtype("uint8")

    return result


def write_quality_stack(
    output_path: Path,
    sources: list[ArraySource],
    target_grid: dict[str, Any],
    overwrite: bool,
) -> Path | None:
    if not sources:
        return None

    if output_path.exists() and not overwrite:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dtype = common_quality_dtype(sources)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=target_grid["height"],
        width=target_grid["width"],
        count=len(sources),
        dtype=output_dtype.name,
        crs=target_grid["crs"],
        transform=target_grid["transform"],
        compress="deflate",
        tiled=True,
        BIGTIFF="IF_SAFER",
    ) as destination:
        for index, source in enumerate(sources, start=1):
            destination.write(source.array.astype(output_dtype), index)
            destination.set_band_description(index, source.band_name)

        destination.update_tags(
            band_names=",".join(source.band_name for source in sources),
            target_resolution_m=str(target_grid["resolution_m"]),
            resampling="nearest",
            note="Quality flags preserve integer dtype when original clipped NetCDF files are available.",
        )

    return output_path


def write_valid_mask(
    output_path: Path,
    measurement_sources: list[ArraySource],
    target_grid: dict[str, Any],
    overwrite: bool,
) -> Path | None:
    if not measurement_sources:
        return None

    if output_path.exists() and not overwrite:
        return output_path

    valid = np.ones(
        (target_grid["height"], target_grid["width"]),
        dtype=bool,
    )

    for source in measurement_sources:
        array = np.asarray(source.array)
        valid &= np.isfinite(array) & (array != NODATA_FLOAT32)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=target_grid["height"],
        width=target_grid["width"],
        count=1,
        dtype="uint8",
        crs=target_grid["crs"],
        transform=target_grid["transform"],
        nodata=0,
        compress="deflate",
        tiled=True,
        BIGTIFF="IF_SAFER",
    ) as destination:
        destination.write(valid.astype(np.uint8), 1)
        destination.set_band_description(1, "VALID_DATA_MASK")
        destination.update_tags(
            values="0=invalid,1=valid",
            definition="1 where every packaged measurement band is finite and not NoData",
        )

    return output_path


def build_array_sources_from_tifs(
    sources: list[RasterSource],
    target_grid: dict[str, Any],
) -> list[ArraySource]:
    output: list[ArraySource] = []

    for source in sources:
        if source.category == "quality":
            output.append(reproject_tif_native(source.path, target_grid))
            output[-1].band_name = source.band_name
        else:
            output.append(
                ArraySource(
                    array=reproject_tif_float32(source.path, target_grid),
                    band_name=source.band_name,
                    source_path=str(source.path),
                    source_dtype="float32",
                    source_nodata=NODATA_FLOAT32,
                )
            )

    return output


def copy_manifest(product_dir: Path, package_dir: Path) -> Path | None:
    candidates = [
        product_dir / "xfdumanifest.xml",
        product_dir / "manifest.safe",
    ]

    for source in candidates:
        if source.exists():
            destination = package_dir / source.name
            if not destination.exists():
                shutil.copy2(source, destination)
            return destination

    return None


def remove_source_netcdfs(product_dir: Path) -> list[str]:
    deleted: list[str] = []

    for path in sorted(product_dir.glob("*.nc")):
        if path.exists():
            path.unlink()
            deleted.append(str(path))

    return deleted


def target_grid_metadata(grid: dict[str, Any]) -> dict[str, Any]:
    return {
        "crs": str(grid["crs"]),
        "resolution_m": grid["resolution_m"],
        "width": grid["width"],
        "height": grid["height"],
        "transform": list(grid["transform"])[:6],
        "bounds": grid["bounds"],
    }


def source_records(sources: list[ArraySource]) -> list[dict[str, Any]]:
    return [
        {
            "band_name": source.band_name,
            "source_path": source.source_path,
            "source_variable": source.source_variable,
            "source_dtype": source.source_dtype,
            "source_nodata": source.source_nodata,
        }
        for source in sources
    ]


def package_olci_product(
    product_dir: Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: Path,
    package_index: int,
    target_resolution_m: float,
    target_epsg: int | None,
    overwrite: bool,
    cleanup_source_netcdfs: bool,
    target_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Package exactly Oa01...Oa21 radiance into one 21-band GeoTIFF."""
    profile = product_profile(collection)
    target_grid, explicit_target_grid = _resolve_olci_target_grid(
        bbox,
        target_resolution_m=target_resolution_m,
        target_epsg=target_epsg,
        target_grid=target_grid,
    )

    classified = classify_olci_tifs(product_dir)
    found = {source.band_name.lower(): source for source in classified["measurements"]}
    expected = [f"oa{number:02d}_radiance" for number in range(1, 22)]
    missing = [name for name in expected if name not in found]

    if missing:
        raise Sentinel3PackagingError(
            "Missing required OLCI Level-1 radiance GeoTIFF(s): "
            + ", ".join(missing)
        )

    measurement_rasters = [found[name] for name in expected]
    if len(measurement_rasters) != 21:
        raise Sentinel3PackagingError(
            f"Expected exactly 21 OLCI L1 radiance bands, got {len(measurement_rasters)}."
        )

    measurement_sources = build_array_sources_from_tifs(
        measurement_rasters,
        target_grid,
    )

    package_name = f"{profile.package_prefix}_{package_index:02d}"
    package_dir = output_dir / collection / date / package_name
    package_dir.mkdir(parents=True, exist_ok=True)

    measurement_name = (
        "measurements_aligned_to_reference.tif"
        if explicit_target_grid
        else "measurements_300m.tif"
    )
    measurements_path = write_float32_stack(
        package_dir / measurement_name,
        measurement_sources,
        target_grid,
        overwrite,
    )
    manifest_path = copy_manifest(product_dir, package_dir)

    metadata = {
        "package_type": "sentinel3_olci_l1_efr_radiance_only",
        "collection": collection,
        "date": date,
        "source_product_dir": str(product_dir),
        "bbox_epsg4326": bbox,
        "target_grid": target_grid_metadata(target_grid),
        "target_grid_fingerprint": target_grid_fingerprint(target_grid),
        "aligned_to_explicit_target_grid": explicit_target_grid,
        "native_olci_resolution_m": 300.0,
        "resampling": "nearest",
        "geolocation_method": "2d_lat_lon_gcp_direct_to_target_grid",
        "measurements": {
            "path": str(measurements_path) if measurements_path else None,
            "band_count": len(measurement_sources),
            "bands": source_records(measurement_sources),
        },
        "excluded": [
            "radiance uncertainties (*_unc)",
            "quality flags and masks",
            "tie/instrument/meteo ancillary rasters",
        ],
        "manifest": str(manifest_path) if manifest_path else None,
        "notes": [
            "The science package contains only the 21 OLCI Level-1 EFR radiance bands.",
            "geo_coordinates.nc is used temporarily for clipping/georeferencing and is not a science output.",
            "No uncertainty, quality, mask or ancillary raster is packaged.",
            "Nearest-neighbour is used for reprojection/resampling.",
            "When an explicit reference grid is supplied, OLCI values are repeated onto that grid without creating finer native information.",
        ],
    }

    metadata_path = package_dir / "package_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    deleted_netcdfs: list[str] = []
    if cleanup_source_netcdfs:
        deleted_netcdfs = remove_source_netcdfs(product_dir)

    return {
        "status": "packaged",
        "package_dir": str(package_dir),
        "output_files": {
            "measurements": str(measurements_path) if measurements_path else None,
            "metadata": str(metadata_path),
            "manifest": str(manifest_path) if manifest_path else None,
        },
        "measurement_band_count": len(measurement_sources),
        "deleted_netcdf_count": len(deleted_netcdfs),
        "deleted_netcdfs": deleted_netcdfs,
    }


def slstr_group_target_grids(
    bbox: list[float],
    target_epsg: int | None,
) -> dict[str, dict[str, Any]]:
    return {
        "nadir_500m": build_target_grid(bbox, 500.0, target_epsg),
        "oblique_500m": build_target_grid(bbox, 500.0, target_epsg),
        "other_500m": build_target_grid(bbox, 500.0, target_epsg),
        "nadir_1000m": build_target_grid(bbox, 1000.0, target_epsg),
        "oblique_1000m": build_target_grid(bbox, 1000.0, target_epsg),
        "other_1000m": build_target_grid(bbox, 1000.0, target_epsg),
    }


def component_file_name(category: str, group: str) -> str:
    return f"{category}_{group}.tif"


def package_slstr_product(
    product_dir: Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: Path,
    package_index: int,
    target_epsg: int | None,
    overwrite: bool,
    cleanup_source_netcdfs: bool,
) -> dict[str, Any]:
    profile = product_profile(collection)
    target_grids = slstr_group_target_grids(bbox, target_epsg)
    classified = classify_slstr_tifs(product_dir)

    measurement_count = sum(
        len(categories.get("measurement", []))
        for categories in classified.values()
    )

    if measurement_count == 0:
        raise Sentinel3PackagingError(
            f"No SLSTR measurement GeoTIFFs found in {product_dir}"
        )

    quality_warning: str | None = None
    try:
        quality_from_nc = collect_quality_from_netcdf(
            product_dir,
            profile.family,
            target_grids,
        )
    except Exception as exc:
        quality_from_nc = {}
        quality_warning = f"NetCDF quality reprojection failed; TIFF fallback used: {exc}"
    ancillary_by_group, ancillary_skipped = collect_ancillary_from_netcdf(
        product_dir,
        profile.family,
        target_grids,
    )

    package_name = f"{profile.package_prefix}_{package_index:02d}"
    package_dir = output_dir / collection / date / package_name
    package_dir.mkdir(parents=True, exist_ok=True)

    group_metadata: dict[str, Any] = {}
    output_files: dict[str, str | None] = {}

    for group_name, target_grid in target_grids.items():
        categories = classified.get(group_name, {})
        measurement_sources = build_array_sources_from_tifs(
            categories.get("measurement", []),
            target_grid,
        )
        uncertainty_sources = build_array_sources_from_tifs(
            categories.get("uncertainty", []),
            target_grid,
        )
        legacy_quality_sources = build_array_sources_from_tifs(
            categories.get("quality", []),
            target_grid,
        )
        quality_sources = quality_from_nc.get(group_name, []) or legacy_quality_sources
        ancillary_sources = ancillary_by_group.get(group_name, [])

        if not any(
            [
                measurement_sources,
                uncertainty_sources,
                quality_sources,
                ancillary_sources,
            ]
        ):
            continue

        measurements_path = write_float32_stack(
            package_dir / component_file_name("measurements", group_name),
            measurement_sources,
            target_grid,
            overwrite,
        )
        uncertainties_path = write_float32_stack(
            package_dir / component_file_name("uncertainties", group_name),
            uncertainty_sources,
            target_grid,
            overwrite,
        )
        quality_path = write_quality_stack(
            package_dir / component_file_name("quality_flags", group_name),
            quality_sources,
            target_grid,
            overwrite,
        )
        valid_mask_path = write_valid_mask(
            package_dir / component_file_name("valid_data_mask", group_name),
            measurement_sources,
            target_grid,
            overwrite,
        )
        ancillary_path = write_float32_stack(
            package_dir / component_file_name("ancillary", group_name),
            ancillary_sources,
            target_grid,
            overwrite,
        )

        group_metadata[group_name] = {
            "target_grid": target_grid_metadata(target_grid),
            "measurements": {
                "path": str(measurements_path) if measurements_path else None,
                "bands": source_records(measurement_sources),
            },
            "uncertainties": {
                "path": str(uncertainties_path) if uncertainties_path else None,
                "bands": source_records(uncertainty_sources),
            },
            "quality_flags": {
                "path": str(quality_path) if quality_path else None,
                "bands": source_records(quality_sources),
                "original_integer_dtype_used": bool(quality_from_nc.get(group_name)),
                "warning": quality_warning,
            },
            "valid_data_mask": {
                "path": str(valid_mask_path) if valid_mask_path else None,
                "quality_bits_applied": False,
            },
            "ancillary": {
                "path": str(ancillary_path) if ancillary_path else None,
                "bands": source_records(ancillary_sources),
            },
        }

        for label, path in {
            f"measurements_{group_name}": measurements_path,
            f"uncertainties_{group_name}": uncertainties_path,
            f"quality_flags_{group_name}": quality_path,
            f"valid_data_mask_{group_name}": valid_mask_path,
            f"ancillary_{group_name}": ancillary_path,
        }.items():
            output_files[label] = str(path) if path else None

    manifest_path = copy_manifest(product_dir, package_dir)

    metadata = {
        "package_type": "sentinel3_slstr_l1_rbt",
        "collection": collection,
        "date": date,
        "source_product_dir": str(product_dir),
        "bbox_epsg4326": bbox,
        "resampling": "nearest",
        "groups": group_metadata,
        "ancillary_skipped_variables": ancillary_skipped,
        "manifest": str(manifest_path) if manifest_path else None,
        "notes": [
            "S1-S6 radiances are packaged on 500 m grids.",
            "S7-S9 and F1-F2 brightness temperatures are packaged on 1 km grids.",
            "Nadir and oblique views remain separate.",
            "Thermal channels are not upsampled to 500 m.",
            "Nearest-neighbour is used for every reprojection/resampling operation.",
            "No mosaicking between separate Sentinel-3 products is performed.",
        ],
    }

    metadata_path = package_dir / "package_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    output_files["metadata"] = str(metadata_path)
    output_files["manifest"] = str(manifest_path) if manifest_path else None

    deleted_netcdfs: list[str] = []
    if cleanup_source_netcdfs:
        deleted_netcdfs = remove_source_netcdfs(product_dir)

    return {
        "status": "packaged",
        "package_dir": str(package_dir),
        "output_files": output_files,
        "group_count": len(group_metadata),
        "groups": sorted(group_metadata),
        "deleted_netcdf_count": len(deleted_netcdfs),
        "deleted_netcdfs": deleted_netcdfs,
    }



def _normalize_selected_product_dirs(
    date_dir: Path,
    selected_product_dirs: Iterable[str | Path] | None,
) -> list[Path]:
    """Resolve the exact OLCI product folders selected by the STAC coverage logic."""
    if selected_product_dirs is None:
        return product_dirs(date_dir)

    output: list[Path] = []
    seen: set[Path] = set()
    for value in selected_product_dirs:
        path = Path(value).expanduser().resolve()
        if not path.is_dir() or path in seen:
            continue
        output.append(path)
        seen.add(path)
    return sorted(output, key=lambda path: path.name.lower())


def _olci_expected_band_names() -> list[str]:
    return [f"Oa{number:02d}_radiance" for number in range(1, 22)]


def _olci_band_sources_by_name(product_dirs_value: Sequence[Path]) -> tuple[dict[str, list[RasterSource]], list[dict[str, Any]]]:
    expected = _olci_expected_band_names()
    output: dict[str, list[RasterSource]] = {name: [] for name in expected}
    missing_product_bands: list[dict[str, Any]] = []

    for product_dir in product_dirs_value:
        classified = classify_olci_tifs(product_dir)
        found = {source.band_name.lower(): source for source in classified["measurements"]}
        missing_here: list[str] = []
        for name in expected:
            source = found.get(name.lower())
            if source is None:
                missing_here.append(name)
            else:
                output[name].append(source)
        if missing_here:
            missing_product_bands.append(
                {
                    "product_dir": str(product_dir),
                    "missing_bands": missing_here,
                }
            )

    return output, missing_product_bands


def _find_olci_radiance_netcdf(product_dir: Path, band_name: str) -> Path | None:
    """Find Oa##_radiance(.nc/_clipped.nc) case-insensitively."""
    wanted = band_name.lower()
    candidates = sorted(product_dir.glob("*.nc"), key=lambda path: path.name.lower())
    for path in candidates:
        if normalized_stem(path).lower() == wanted:
            return path
    return None


def _find_olci_geolocation_netcdf(product_dir: Path) -> Path | None:
    for name in ("geo_coordinates_clipped.nc", "geo_coordinates.nc"):
        candidate = product_dir / name
        if candidate.is_file():
            return candidate
    return None


def _read_olci_radiance_scaled(path: Path, band_name: str) -> np.ndarray:
    """Read one OLCI radiance with NetCDF scale/offset applied."""
    with netCDF4.Dataset(path, "r") as dataset:
        dataset.set_auto_maskandscale(True)
        variable_name = None
        for name in dataset.variables:
            if name.lower() == band_name.lower():
                variable_name = name
                break
        if variable_name is None:
            raise Sentinel3PackagingError(
                f"Variable {band_name} was not found in {path}."
            )
        data = dataset.variables[variable_name][:]

    if np.ma.isMaskedArray(data):
        data = np.ma.filled(data, np.nan)
    array = np.asarray(data, dtype=np.float32)
    return np.where(np.isfinite(array), array, NODATA_FLOAT32).astype(np.float32)


def _project_olci_netcdf_band(
    product_dir: Path,
    band_name: str,
    target_grid: dict[str, Any],
) -> tuple[np.ndarray, Path, Path]:
    """Warp one OLCI swath band directly from its 2-D geolocation to target grid."""
    radiance_path = _find_olci_radiance_netcdf(product_dir, band_name)
    if radiance_path is None:
        raise Sentinel3PackagingError(
            f"Accurate OLCI geolocation requires {band_name}_clipped.nc in {product_dir}."
        )
    geolocation_path = _find_olci_geolocation_netcdf(product_dir)
    if geolocation_path is None:
        raise Sentinel3PackagingError(
            "Accurate OLCI geolocation requires geo_coordinates_clipped.nc "
            f"(or geo_coordinates.nc) in {product_dir}."
        )

    data = _read_olci_radiance_scaled(radiance_path, band_name)
    latitude, longitude = read_geolocation_arrays(geolocation_path)
    if data.shape != latitude.shape or data.shape != longitude.shape:
        raise Sentinel3PackagingError(
            "OLCI radiance/geolocation shape mismatch: "
            f"{radiance_path.name}={data.shape}, "
            f"{geolocation_path.name}={latitude.shape}."
        )

    projected = reproject_geolocated_array(
        source_array=data,
        longitude=longitude,
        latitude=latitude,
        target_grid=target_grid,
        source_nodata=NODATA_FLOAT32,
        destination_dtype=np.dtype("float32"),
        destination_nodata=NODATA_FLOAT32,
    )
    return projected, radiance_path, geolocation_path


def _mosaic_olci_band_from_netcdf(
    product_dirs_value: Sequence[Path],
    band_name: str,
    target_grid: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, list[str], list[str]]:
    """Mosaic one OLCI band using true 2-D swath geolocation for every scene."""
    mosaic = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_FLOAT32,
        dtype=np.float32,
    )
    valid = np.zeros(mosaic.shape, dtype=bool)
    sources_used = 0
    source_files: list[str] = []
    geolocation_files: list[str] = []

    for product_dir in product_dirs_value:
        projected, radiance_path, geolocation_path = _project_olci_netcdf_band(
            product_dir,
            band_name,
            target_grid,
        )
        source_files.append(str(radiance_path))
        if str(geolocation_path) not in geolocation_files:
            geolocation_files.append(str(geolocation_path))
        projected_valid = np.isfinite(projected) & (projected != NODATA_FLOAT32)
        fill = projected_valid & ~valid
        if np.any(fill):
            mosaic[fill] = projected[fill]
            valid[fill] = True
            sources_used += 1

    return mosaic, valid, sources_used, source_files, geolocation_files


def _mosaic_olci_band(
    source_paths: Sequence[Path],
    target_grid: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int]:
    mosaic = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_FLOAT32,
        dtype=np.float32,
    )
    valid = np.zeros(mosaic.shape, dtype=bool)
    sources_used = 0

    for source_path in source_paths:
        projected = reproject_tif_float32(source_path, target_grid)
        projected_valid = np.isfinite(projected) & (projected != NODATA_FLOAT32)
        fill = projected_valid & ~valid
        if np.any(fill):
            mosaic[fill] = projected[fill]
            valid[fill] = True
            sources_used += 1

    return mosaic, valid, sources_used


def _common_olci_valid_coverage_percent(valid_masks: Sequence[np.ndarray]) -> float:
    if not valid_masks:
        return 0.0
    common = np.ones(valid_masks[0].shape, dtype=bool)
    for mask in valid_masks:
        common &= mask
    return 100.0 * float(common.sum()) / float(common.size) if common.size else 0.0


def _copy_olci_source_manifests(
    product_dirs_value: Sequence[Path],
    package_dir: Path,
) -> list[str]:
    copied: list[str] = []
    for index, product_dir in enumerate(product_dirs_value):
        source = None
        for candidate in (product_dir / "xfdumanifest.xml", product_dir / "manifest.safe"):
            if candidate.is_file():
                source = candidate
                break
        if source is None:
            continue
        destination = package_dir / f"source_{index:02d}_{source.name}"
        if not destination.exists():
            shutil.copy2(source, destination)
        copied.append(str(destination))
    return copied


def package_olci_l1_mosaic(
    product_dirs_value: Sequence[Path],
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path,
    target_resolution_m: float = 300.0,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
    cleanup_source_products: bool = False,
    minimum_valid_coverage_percent: float | None = None,
) -> dict[str, Any]:
    """Write one 21-band OLCI mosaic without retaining all bands in RAM."""
    selected_dirs = sorted(
        {Path(path).expanduser().resolve() for path in product_dirs_value},
        key=lambda path: path.name.lower(),
    )
    if not selected_dirs:
        raise Sentinel3PackagingError(
            "No OLCI product folders were selected for mosaicking."
        )
    missing_dirs = [path for path in selected_dirs if not path.is_dir()]
    if missing_dirs:
        raise Sentinel3PackagingError(
            "Selected OLCI product folder(s) do not exist:\n  - "
            + "\n  - ".join(str(path) for path in missing_dirs)
        )
    if minimum_valid_coverage_percent is not None:
        minimum_valid_coverage_percent = float(minimum_valid_coverage_percent)
        if not 0.0 <= minimum_valid_coverage_percent <= 100.0:
            raise Sentinel3PackagingError(
                "minimum_valid_coverage_percent must be between 0 and 100."
            )

    collection = normalize_collection(collection)
    product = product_profile(collection)
    grid, explicit_target_grid = _resolve_olci_target_grid(
        bbox,
        target_resolution_m=float(target_resolution_m),
        target_epsg=target_epsg,
        target_grid=target_grid,
    )

    missing_product_bands: list[dict[str, Any]] = []
    for product_dir in selected_dirs:
        missing_here = [
            band_name
            for band_name in _olci_expected_band_names()
            if _find_olci_radiance_netcdf(product_dir, band_name) is None
        ]
        if _find_olci_geolocation_netcdf(product_dir) is None:
            missing_here.append("geo_coordinates")
        if missing_here:
            missing_product_bands.append(
                {"product_dir": str(product_dir), "missing_bands": missing_here}
            )
    if missing_product_bands:
        raise Sentinel3PackagingError(
            "Accurate OLCI packaging requires all clipped radiance NetCDFs and "
            "geo_coordinates. Missing: "
            + " | ".join(
                f"{row['product_dir']}: {', '.join(row['missing_bands'])}"
                for row in missing_product_bands
            )
        )

    package_name = (
        f"{product.package_prefix}_00"
        if len(selected_dirs) == 1
        else f"{product.package_prefix}_MOSAIC_{len(selected_dirs):02d}"
    )
    package_dir = Path(output_dir) / collection / date / package_name
    package_dir.mkdir(parents=True, exist_ok=True)
    output_tif = package_dir / (
        "measurements_aligned_to_reference.tif"
        if explicit_target_grid
        else "measurements_300m.tif"
    )
    metadata_path = package_dir / "package_metadata.json"

    effective_overwrite = bool(overwrite)
    if output_tif.is_file() and not effective_overwrite:
        try:
            with rasterio.open(output_tif) as existing:
                correct = bool(
                    existing.count == 21
                    and existing.descriptions == tuple(_olci_expected_band_names())
                    and existing.crs == grid["crs"]
                    and existing.transform == grid["transform"]
                    and existing.width == grid["width"]
                    and existing.height == grid["height"]
                    and existing.tags().get("olci_geolocation_method")
                    == "2d_lat_lon_gcp_direct_to_target_grid"
                )
            if correct:
                return {
                    "status": "skipped_existing",
                    "package_dir": str(package_dir),
                    "output_tif": str(output_tif),
                    "output_metadata": str(metadata_path) if metadata_path.is_file() else None,
                    "package_count": 1,
                    "band_count": 21,
                    "band_names": _olci_expected_band_names(),
                    "source_product_dirs": [str(path) for path in selected_dirs],
                    "source_scene_count": len(selected_dirs),
                    "mosaic_products": len(selected_dirs) > 1,
                    "aligned_to_explicit_target_grid": explicit_target_grid,
                    "target_grid_fingerprint": target_grid_fingerprint(grid),
                    "package_verified": True,
                }
            effective_overwrite = True
        except Exception:
            effective_overwrite = True

    # The reference algorithm produces complete bands sequentially. The TIFF
    # storage must match that access pattern; otherwise pixel-interleaved
    # compressed tiles can be revisited for each of the 21 band passes.
    from stac.s3_tiff_writer import (
        make_s3_writer_profile, open_s3_writer, verify_s3_writer_output,
    )
    profile, storage = make_s3_writer_profile(grid)
    temporary = output_tif.with_name(f".{output_tif.stem}.{uuid.uuid4().hex}.tmp.tif")
    temporary.unlink(missing_ok=True)
    # IMPORTANT: keep OLCI packaging on the reference GCP reprojection path.
    # The experimental windowed WarpedVRT implementation is faster, but it is
    # not guaranteed to be pixel-identical to the established full-band GCP
    # reprojection.  Until that path passes exact raster-equivalence tests,
    # correctness takes priority.  Download and NetCDF clipping can still use
    # the optimized pipeline. Only TIFF storage options are tuned below;
    # the reference mosaic/GCP computation remains the verified implementation.
    accelerated = False
    execution = {"storage": storage}
    common_valid = None if accelerated else np.ones(
        (int(grid["height"]), int(grid["width"])), dtype=bool
    )
    band_records: list[dict[str, Any]] = []

    try:
        with open_s3_writer(temporary, profile) as dst:
            if accelerated:
                from stac.fast_packaging import stream_olci_mosaic
                band_records, execution = stream_olci_mosaic(dst, selected_dirs, grid)
                valid_coverage_percent = execution["common_valid_coverage_percent"]
            else:
                for band_index, band_name in enumerate(
                    _olci_expected_band_names(),
                    start=1,
                ):
                    warp_started = time.perf_counter()
                    mosaic, valid, sources_used, source_files, geolocation_files = (
                        _mosaic_olci_band_from_netcdf(
                            selected_dirs,
                            band_name,
                            grid,
                        )
                    )
                    record_timing(
                        "s3_warp_mosaic",
                        warp_started,
                        time.perf_counter() - warp_started,
                        band=band_name,
                    )
                    write_started = time.perf_counter()
                    dst.write(mosaic.astype(np.float32, copy=False), band_index)
                    record_timing(
                        "package_write",
                        write_started,
                        time.perf_counter() - write_started,
                        band=band_name,
                        mission="S3",
                    )
                    dst.set_band_description(band_index, band_name)
                    common_valid &= valid
                    band_records.append(
                        {
                            "index": band_index,
                            "name": band_name,
                            "source_files": source_files,
                            "geolocation_files": geolocation_files,
                            "source_scene_count": len(source_files),
                            "sources_used": sources_used,
                            "resampling": "nearest",
                            "geolocation_method": "2d_lat_lon_gcp_direct_to_target_grid",
                        }
                    )
                    del mosaic, valid
    
                valid_coverage_percent = (
                    100.0 * float(common_valid.sum()) / float(common_valid.size)
                    if common_valid.size
                    else 0.0
                )
            if (
                minimum_valid_coverage_percent is not None
                and valid_coverage_percent + 1e-9
                < minimum_valid_coverage_percent
            ):
                raise Sentinel3PackagingError(
                    "The mosaicked OLCI package covers only "
                    f"{valid_coverage_percent:.2f}% of the target AOI grid where "
                    "all 21 bands are valid; required at least "
                    f"{minimum_valid_coverage_percent:.2f}%."
                )
            dst.update_tags(
                collection=collection,
                date=date,
                band_names=",".join(_olci_expected_band_names()),
                olci_geolocation_method="2d_lat_lon_gcp_direct_to_target_grid",
                target_grid_fingerprint=target_grid_fingerprint(grid),
                package_layout="memory_bounded_21_band_aoi_mosaic",
                native_olci_resolution_m="300",
                s3_writer_version=storage["writer_version"],
                s3_writer_mode=storage["writer_mode"],
                s3_writer_storage=json.dumps(storage, sort_keys=True),
            )
        # Verification happens after close/flush and before atomic publication.
        # A bad temporary output must never replace an existing good package.
        verify_s3_writer_output(temporary, grid, _olci_expected_band_names(), storage)
        package_verified = True
        temporary.replace(output_tif)
    finally:
        temporary.unlink(missing_ok=True)

    manifests = _copy_olci_source_manifests(selected_dirs, package_dir)
    metadata = {
        "package_type": "sentinel3_olci_l1_efr_aoi_mosaic",
        "collection": collection,
        "date": date,
        "bbox_epsg4326": [float(value) for value in bbox],
        "target_grid": target_grid_metadata(grid),
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "aligned_to_explicit_target_grid": explicit_target_grid,
        "native_olci_resolution_m": 300.0,
        "source_product_dirs": [str(path) for path in selected_dirs],
        "source_scene_count": len(selected_dirs),
        "mosaic_products": len(selected_dirs) > 1,
        "band_count": 21,
        "band_names": _olci_expected_band_names(),
        "bands": band_records,
        "valid_coverage_percent": valid_coverage_percent,
        "minimum_valid_coverage_percent": minimum_valid_coverage_percent,
        "resampling": "nearest",
        "source_manifests": manifests,
        "memory_policy": ("bounded target windows and per-worker native-source cache" if accelerated
                          else "one target band at a time; 21 full bands are never retained in RAM"),
        "execution": execution,
        "storage": storage,
        "output_tif": str(output_tif),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    removed_legacy_package_dirs: list[str] = []
    if len(selected_dirs) > 1:
        legacy_pattern = re.compile(r"^S3_OLCI_L1_EFR_\d{2}$", re.IGNORECASE)
        for candidate in sorted(package_dir.parent.iterdir()):
            if (
                candidate.is_dir()
                and candidate != package_dir
                and legacy_pattern.fullmatch(candidate.name)
            ):
                shutil.rmtree(candidate)
                removed_legacy_package_dirs.append(str(candidate))

    deleted_netcdfs: list[str] = []
    deleted_source_product_dirs: list[str] = []
    if cleanup_source_products:
        for source_dir in selected_dirs:
            try:
                if source_dir.exists():
                    shutil.rmtree(source_dir)
                    deleted_source_product_dirs.append(str(source_dir))
            except OSError:
                continue
        for parent in sorted(
            {path.parent for path in selected_dirs},
            key=lambda path: len(path.parts),
            reverse=True,
        ):
            try:
                if parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
    elif cleanup_source_netcdfs:
        for source_dir in selected_dirs:
            deleted_netcdfs.extend(remove_source_netcdfs(source_dir))

    return {
        "status": "packaged",
        "package_dir": str(package_dir),
        "output_tif": str(output_tif),
        "output_metadata": str(metadata_path),
        "package_count": 1,
        "band_count": 21,
        "band_names": _olci_expected_band_names(),
        "source_product_dirs": [str(path) for path in selected_dirs],
        "source_scene_count": len(selected_dirs),
        "mosaic_products": len(selected_dirs) > 1,
        "valid_coverage_percent": valid_coverage_percent,
        "minimum_valid_coverage_percent": minimum_valid_coverage_percent,
        "aligned_to_explicit_target_grid": explicit_target_grid,
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "target_crs": str(grid["crs"]),
        "target_width": int(grid["width"]),
        "target_height": int(grid["height"]),
        "target_resolution_m": float(grid["resolution_m"]),
        "target_transform": [float(value) for value in list(grid["transform"])[:6]],
        "package_verified": package_verified,
        "storage": storage,
        "execution": execution,
        "deleted_netcdf_count": len(deleted_netcdfs),
        "deleted_netcdfs": deleted_netcdfs,
        "deleted_source_product_dirs": deleted_source_product_dirs,
        "deleted_source_product_dir_count": len(deleted_source_product_dirs),
        "removed_legacy_package_dirs": removed_legacy_package_dirs,
        "removed_legacy_package_dir_count": len(removed_legacy_package_dirs),
    }

def package_sentinel3_product(
    product_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    package_index: int = 0,
    target_resolution_m: float | None = None,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
) -> dict[str, Any]:
    collection = normalize_collection(collection)
    profile = product_profile(collection)
    if profile.family != "olci_l1_efr":
        raise Sentinel3PackagingError(
            "The active Sentinel-3 workflow supports OLCI Level-1 EFR NTC only."
        )

    resolution = target_resolution_m if target_resolution_m is not None else 300.0
    return package_olci_product(
        product_dir=Path(product_dir),
        collection=collection,
        date=date,
        bbox=bbox,
        output_dir=Path(output_dir),
        package_index=package_index,
        target_resolution_m=resolution,
        target_epsg=target_epsg,
        overwrite=overwrite,
        cleanup_source_netcdfs=cleanup_source_netcdfs,
        target_grid=target_grid,
    )


@profiled("package_sentinel3_date")
def package_sentinel3_date(
    input_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float | None = None,
    target_epsg: int | None = None,
    target_grid: dict[str, Any] | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
    cleanup_source_products: bool = False,
    product_dirs: Sequence[str | Path] | None = None,
    mosaic_products: bool = False,
    minimum_valid_coverage_percent: float | None = None,
) -> dict[str, Any]:
    collection = normalize_collection(collection)
    date_dir = resolve_date_dir(input_dir, collection, date)
    selected_dirs = _normalize_selected_product_dirs(date_dir, product_dirs)

    if not selected_dirs:
        return {
            "status": "failed",
            "date": date,
            "collection": collection,
            "package_count": 0,
            "failed": 1,
            "packages": [],
            "failures": [{"status": "failed", "error": "No selected OLCI product folders were found."}],
        }

    resolution = float(target_resolution_m if target_resolution_m is not None else 300.0)

    if mosaic_products:
        try:
            package = package_olci_l1_mosaic(
                selected_dirs,
                collection=collection,
                date=date,
                bbox=bbox,
                output_dir=output_dir,
                target_resolution_m=resolution,
                target_epsg=target_epsg,
                target_grid=target_grid,
                overwrite=overwrite,
                cleanup_source_netcdfs=cleanup_source_netcdfs,
                cleanup_source_products=cleanup_source_products,
                minimum_valid_coverage_percent=minimum_valid_coverage_percent,
            )
            return {
                "status": "packaged",
                "date": date,
                "collection": collection,
                "mosaic_products": True,
                "package_count": 1,
                "failed": 0,
                "packages": [package],
                "failures": [],
            }
        except Exception as exc:
            return {
                "status": "failed",
                "date": date,
                "collection": collection,
                "mosaic_products": True,
                "package_count": 0,
                "failed": 1,
                "packages": [],
                "failures": [{
                    "status": "failed",
                    "product_dirs": [str(path) for path in selected_dirs],
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }],
            }

    packages: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index, product_dir in enumerate(selected_dirs):
        try:
            packages.append(
                package_sentinel3_product(
                    product_dir=product_dir,
                    collection=collection,
                    date=date,
                    bbox=bbox,
                    output_dir=output_dir,
                    package_index=index,
                    target_resolution_m=resolution,
                    target_epsg=target_epsg,
                    target_grid=target_grid,
                    overwrite=overwrite,
                    cleanup_source_netcdfs=cleanup_source_netcdfs,
                )
            )
        except Exception as exc:
            failures.append(
                {
                    "status": "failed",
                    "product_dir": str(product_dir),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )

    status = "packaged" if packages and not failures else "partial" if packages else "failed"
    return {
        "status": status,
        "date": date,
        "collection": collection,
        "mosaic_products": False,
        "package_count": len(packages),
        "failed": len(failures),
        "packages": packages,
        "failures": failures,
    }


# Compatibility wrappers. They allow existing service code to migrate gradually.
def package_olci_l1_date(
    input_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 300.0,
    target_epsg: int | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
) -> dict[str, Any]:
    if normalize_collection(collection) not in OLCI_L1_COLLECTIONS:
        raise Sentinel3PackagingError(
            f"Collection is not OLCI L1 EFR: {collection}"
        )

    return package_sentinel3_date(
        input_dir=input_dir,
        collection=collection,
        date=date,
        bbox=bbox,
        output_dir=output_dir,
        target_resolution_m=target_resolution_m,
        target_epsg=target_epsg,
        overwrite=overwrite,
        cleanup_source_netcdfs=cleanup_source_netcdfs,
    )


def package_olci_l2_date(
    input_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_resolution_m: float = 300.0,
    target_epsg: int | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
) -> dict[str, Any]:
    normalized = normalize_collection(collection)
    if normalized not in OLCI_L2_LAND_COLLECTIONS | OLCI_L2_WATER_COLLECTIONS:
        raise Sentinel3PackagingError(
            f"Collection is not OLCI L2 LFR/WFR: {collection}"
        )

    return package_sentinel3_date(
        input_dir=input_dir,
        collection=collection,
        date=date,
        bbox=bbox,
        output_dir=output_dir,
        target_resolution_m=target_resolution_m,
        target_epsg=target_epsg,
        overwrite=overwrite,
        cleanup_source_netcdfs=cleanup_source_netcdfs,
    )


def package_slstr_l1_date(
    input_dir: str | Path,
    collection: str,
    date: str,
    bbox: list[float],
    output_dir: str | Path = "output/packages",
    target_epsg: int | None = None,
    overwrite: bool = False,
    cleanup_source_netcdfs: bool = True,
) -> dict[str, Any]:
    if normalize_collection(collection) not in SLSTR_L1_COLLECTIONS:
        raise Sentinel3PackagingError(
            f"Collection is not SLSTR L1 RBT: {collection}"
        )

    return package_sentinel3_date(
        input_dir=input_dir,
        collection=collection,
        date=date,
        bbox=bbox,
        output_dir=output_dir,
        target_resolution_m=None,
        target_epsg=target_epsg,
        overwrite=overwrite,
        cleanup_source_netcdfs=cleanup_source_netcdfs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Package the active Sentinel-3 product: OLCI Level-1 EFR NTC radiance only."
        )
    )

    parser.add_argument("--input-dir", default="output/downloads")
    parser.add_argument(
        "--collection",
        required=True,
        choices=sorted(SUPPORTED_SENTINEL3_COLLECTIONS),
    )
    parser.add_argument("--date", required=True)
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
    )
    parser.add_argument("--output-dir", default="output/packages")
    parser.add_argument(
        "--target-resolution",
        type=float,
        default=None,
        help=(
            "Optional OLCI target resolution in metres. Default: 300."
        ),
    )
    parser.add_argument("--target-epsg", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-source-netcdfs",
        action="store_true",
        help=(
            "Keep temporary source .nc files after successful packaging. "
            "By default they are deleted, so final outputs contain no NetCDF files."
        ),
    )

    args = parser.parse_args()

    result = package_sentinel3_date(
        input_dir=args.input_dir,
        collection=args.collection,
        date=args.date,
        bbox=args.bbox,
        output_dir=args.output_dir,
        target_resolution_m=args.target_resolution,
        target_epsg=args.target_epsg,
        overwrite=args.overwrite,
        cleanup_source_netcdfs=not args.keep_source_netcdfs,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))


if __name__ == "__main__":
    main()

