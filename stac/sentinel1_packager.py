from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


POLARIZATION_ORDER = ("VV", "VH", "HH", "HV")


class Sentinel1PackagingError(RuntimeError):
    """Raised when Sentinel-1 GRD packaging fails."""


def resolve_sentinel1_date_dir(
    input_dir: str | Path,
    date: str,
) -> Path:
    """
    Resolve the Sentinel-1 GRD date folder.

    Supported inputs:
        output/downloads
        output/downloads/sentinel-1-grd
        output/downloads/sentinel-1-grd/YYYY-MM-DD
    """
    input_path = Path(input_dir)

    if input_path.name == date:
        date_dir = input_path
    elif input_path.name.lower() == "sentinel-1-grd":
        date_dir = input_path / date
    else:
        date_dir = input_path / "sentinel-1-grd" / date

    if not date_dir.exists():
        raise Sentinel1PackagingError(
            f"Could not find Sentinel-1 GRD date folder: {date_dir}"
        )

    return date_dir


def sentinel1_product_dirs(date_dir: Path) -> list[Path]:
    """Return direct Sentinel-1 product folders under one date."""
    return sorted(
        [path for path in date_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name.lower(),
    )


def extract_polarization(path: Path) -> str | None:
    """
    Extract VV, VH, HH, or HV from a clipped measurement filename.

    Examples:
        s1a-iw-grd-vv_clipped.tiff -> VV
        s1c-iw-grd-vh_clipped.tiff -> VH
    """
    match = re.search(
        r"-(vv|vh|hh|hv)(?:_clipped)?$",
        path.stem,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    return match.group(1).upper()


def find_clipped_measurements(product_dir: Path) -> dict[str, Path]:
    """
    Find clipped Sentinel-1 measurement rasters inside one product folder.

    One GRD product should normally contain at most one raster per
    polarization. Duplicate polarization files are rejected rather than
    silently combined.
    """
    candidates = sorted(
        [
            path
            for path in product_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".tif", ".tiff"}
            and path.stem.lower().endswith("_clipped")
            and "measurement" in {part.lower() for part in path.parts}
        ],
        key=lambda path: str(path).lower(),
    )

    measurements: dict[str, Path] = {}

    for path in candidates:
        polarization = extract_polarization(path)

        if polarization is None:
            continue

        if polarization in measurements:
            raise Sentinel1PackagingError(
                "Found more than one clipped measurement raster for "
                f"polarization {polarization} in {product_dir}: "
                f"{measurements[polarization]} and {path}"
            )

        measurements[polarization] = path

    return measurements


def transforms_match(
    first: rasterio.Affine,
    second: rasterio.Affine,
    tolerance: float = 1e-9,
) -> bool:
    """Compare two affine transforms without resampling."""
    return bool(
        np.allclose(
            tuple(first)[:6],
            tuple(second)[:6],
            rtol=0.0,
            atol=tolerance,
        )
    )


def source_valid_mask(
    src: rasterio.io.DatasetReader,
    array: np.ndarray,
) -> np.ndarray:
    """
    Build a valid-data mask for one Sentinel-1 polarization.

    Uses the raster mask and explicit NoData value when available.
    When neither is available, value 0 is treated as background/NoData,
    which is the normal border value for these GRD measurement rasters.
    """
    valid = src.read_masks(1) > 0

    if np.issubdtype(array.dtype, np.floating):
        valid &= np.isfinite(array)

    if src.nodata is not None:
        valid &= array != src.nodata
    else:
        valid &= array != 0

    return valid


def output_base_name(
    date: str,
    product_dir: Path,
) -> str:
    """
    Build a readable output name.

    Example:
        S1_IW_GRD_00 -> S1_GRD_20260302_00_stack.tif
    """
    match = re.search(r"_(\d+)$", product_dir.name)
    product_index = match.group(1) if match else product_dir.name

    return (
        f"S1_GRD_"
        f"{date.replace('-', '')}_"
        f"{product_index}_stack"
    )


def package_sentinel1_grd_product(
    product_dir: str | Path,
    date: str,
    output_dir: str | Path = "output/packages",
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Package all available polarizations from one Sentinel-1 GRD product.

    No resampling or reprojection is performed. Every available polarization
    must already have the same CRS, transform, width, height, and dtype.
    """
    product_dir = Path(product_dir)
    measurements = find_clipped_measurements(product_dir)

    if not measurements:
        raise Sentinel1PackagingError(
            f"No clipped Sentinel-1 measurement rasters found in {product_dir}"
        )

    available_polarizations = [
        polarization
        for polarization in POLARIZATION_ORDER
        if polarization in measurements
    ]
    missing_polarizations = [
        polarization
        for polarization in POLARIZATION_ORDER
        if polarization not in measurements
    ]

    output_root = (
        Path(output_dir)
        / "sentinel-1-grd"
        / date
        / product_dir.name
    )
    base_name = output_base_name(date=date, product_dir=product_dir)
    output_tif = output_root / f"{base_name}.tif"
    output_json = output_root / f"{base_name}_metadata.json"

    if output_tif.exists() and output_json.exists() and not overwrite:
        return {
            "status": "skipped_existing",
            "product_dir": str(product_dir),
            "output_tif": str(output_tif),
            "output_metadata": str(output_json),
            "polarizations": available_polarizations,
            "missing_polarizations": missing_polarizations,
            "band_count": len(available_polarizations) + int(add_valid_data_mask),
        }

    arrays: list[np.ndarray] = []
    band_records: list[dict[str, Any]] = []
    valid_data_mask: np.ndarray | None = None

    reference_crs = None
    reference_transform = None
    reference_width = None
    reference_height = None
    reference_dtype = None
    reference_profile: dict[str, Any] | None = None

    for polarization in available_polarizations:
        source_path = measurements[polarization]

        with rasterio.open(source_path) as src:
            if src.count != 1:
                raise Sentinel1PackagingError(
                    f"Expected one raster band in {source_path}, found {src.count}"
                )

            if src.crs is None:
                raise Sentinel1PackagingError(
                    f"Packaged raster has no CRS: {source_path}"
                )

            array = src.read(1)
            dtype = np.dtype(src.dtypes[0])

            if reference_profile is None:
                reference_crs = src.crs
                reference_transform = src.transform
                reference_width = src.width
                reference_height = src.height
                reference_dtype = dtype
                reference_profile = src.profile.copy()
                valid_data_mask = np.ones(
                    (src.height, src.width),
                    dtype=bool,
                )
            else:
                if src.crs != reference_crs:
                    raise Sentinel1PackagingError(
                        f"CRS mismatch in {product_dir}: "
                        f"{source_path} has {src.crs}, expected {reference_crs}"
                    )

                if src.width != reference_width or src.height != reference_height:
                    raise Sentinel1PackagingError(
                        f"Grid size mismatch in {product_dir}: "
                        f"{source_path} is {src.width}x{src.height}, expected "
                        f"{reference_width}x{reference_height}"
                    )

                if not transforms_match(src.transform, reference_transform):
                    raise Sentinel1PackagingError(
                        f"Grid transform mismatch in {product_dir}: {source_path}. "
                        "No resampling was performed."
                    )

                if dtype != reference_dtype:
                    raise Sentinel1PackagingError(
                        f"Data type mismatch in {product_dir}: "
                        f"{source_path} is {dtype}, expected {reference_dtype}"
                    )

            arrays.append(array)
            valid_data_mask &= source_valid_mask(src, array)

            band_records.append(
                {
                    "index": len(arrays),
                    "name": polarization,
                    "source_file": str(source_path),
                    "resampling": "none",
                }
            )

    if reference_profile is None or valid_data_mask is None:
        raise Sentinel1PackagingError(
            f"Could not establish a reference raster for {product_dir}"
        )

    band_names = available_polarizations.copy()

    if add_valid_data_mask:
        arrays.append(valid_data_mask.astype(reference_dtype))
        band_names.append("VALID_DATA_MASK")
        band_records.append(
            {
                "index": len(arrays),
                "name": "VALID_DATA_MASK",
                "source_file": None,
                "resampling": "derived",
                "description": (
                    "1 where every packaged polarization has valid data; "
                    "0 where one or more packaged polarizations are invalid."
                ),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)

    profile = reference_profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)

    use_tiling = bool(reference_width >= 16 and reference_height >= 16)

    profile.update(
        driver="GTiff",
        count=len(arrays),
        dtype=np.dtype(reference_dtype).name,
        compress="deflate",
        tiled=use_tiling,
        BIGTIFF="IF_SAFER",
    )

    if use_tiling:
        profile.update(
            blockxsize=256,
            blockysize=256,
        )

    with rasterio.open(output_tif, "w", **profile) as dst:
        for index, array in enumerate(arrays, start=1):
            dst.write(array.astype(reference_dtype, copy=False), index)
            dst.set_band_description(index, band_names[index - 1])

        dst.update_tags(
            collection="sentinel-1-grd",
            date=date,
            source_product=product_dir.name,
            polarizations=",".join(available_polarizations),
            band_names=",".join(band_names),
            resampling="none",
        )

    metadata = {
        "package_type": "sentinel1_grd_polarization_stack",
        "collection": "sentinel-1-grd",
        "date": date,
        "source_product_dir": str(product_dir),
        "output_tif": str(output_tif),
        "crs": str(reference_crs),
        "width": reference_width,
        "height": reference_height,
        "transform": list(reference_transform)[:6],
        "dtype": np.dtype(reference_dtype).name,
        "resampling": "none",
        "available_polarizations": available_polarizations,
        "missing_polarizations": missing_polarizations,
        "band_names": band_names,
        "bands": band_records,
        "valid_data_mask_rule": (
            "Intersection of valid pixels across every packaged polarization."
        ),
        "notes": [
            "One output package is created per Sentinel-1 GRD product.",
            "Only polarizations present in the source acquisition are included.",
            "VV/VH and HH/HV from different acquisitions are never mixed.",
            "No resampling or reprojection is performed during packaging.",
            "Packaging fails if the clipped polarization rasters are not exactly aligned.",
        ],
    }

    output_json.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "status": "packaged",
        "product_dir": str(product_dir),
        "output_tif": str(output_tif),
        "output_metadata": str(output_json),
        "polarizations": available_polarizations,
        "missing_polarizations": missing_polarizations,
        "band_count": len(band_names),
        "crs": str(reference_crs),
        "width": reference_width,
        "height": reference_height,
    }


def package_sentinel1_grd_date(
    input_dir: str | Path,
    date: str,
    output_dir: str | Path = "output/packages",
    add_valid_data_mask: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create one Sentinel-1 GRD package per local product folder for one date."""
    date_dir = resolve_sentinel1_date_dir(
        input_dir=input_dir,
        date=date,
    )

    packages: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for product_dir in sentinel1_product_dirs(date_dir):
        try:
            package_result = package_sentinel1_grd_product(
                product_dir=product_dir,
                date=date,
                output_dir=output_dir,
                add_valid_data_mask=add_valid_data_mask,
                overwrite=overwrite,
            )
            packages.append(package_result)

        except Exception as exc:
            failures.append(
                {
                    "status": "failed",
                    "product_dir": str(product_dir),
                    "error": str(exc),
                }
            )

    if packages and not failures:
        status = "packaged"
    elif packages:
        status = "partial"
    else:
        status = "failed"

    return {
        "status": status,
        "date": date,
        "package_count": len(packages),
        "failed": len(failures),
        "packages": packages,
        "failures": failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package clipped Sentinel-1 GRD polarizations into one "
            "multi-band GeoTIFF per product."
        )
    )

    parser.add_argument(
        "--input-dir",
        default="output/downloads",
        help="Input root, collection folder, or date folder.",
    )

    parser.add_argument(
        "--date",
        required=True,
        help="Date to package in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--output-dir",
        default="output/packages",
        help="Output root for Sentinel-1 GRD packages.",
    )

    parser.add_argument(
        "--no-valid-data-mask",
        action="store_true",
        help="Do not add a derived VALID_DATA_MASK band.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing package outputs.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    result = package_sentinel1_grd_date(
        input_dir=args.input_dir,
        date=args.date,
        output_dir=args.output_dir,
        add_valid_data_mask=not args.no_valid_data_mask,
        overwrite=args.overwrite,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
