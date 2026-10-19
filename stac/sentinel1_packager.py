from __future__ import annotations
from stac.pipeline_runtime import optimized_enabled, profiled, record_timing

import time
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from stac.sentinel2_packager import (
    normalize_target_grid,
    target_grid_fingerprint,
)


DEFAULT_POLARIZATIONS = ("VV", "VH")
S1_NODATA = 0


class Sentinel1PackagingError(RuntimeError):
    """Raised when Sentinel-1 GRD packaging fails."""


def resolve_sentinel1_date_dir(
    input_dir: str | Path,
    date: str,
) -> Path:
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
    return sorted(
        [path for path in date_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name.lower(),
    )


def extract_polarization(path: Path) -> str | None:
    """Extract a polarization token from short or original COG filenames."""
    stem = re.sub(r"_clipped$", "", path.stem, flags=re.IGNORECASE)
    match = re.search(
        r"(?:^|[-_])(vv|vh|hh|hv)(?=$|[-_])",
        stem,
        flags=re.IGNORECASE,
    )
    return match.group(1).upper() if match else None


def _measurement_candidate_preference(path: Path, polarization: str) -> tuple[int, int, str]:
    """Rank duplicate clipped GRD measurements from best to worst.

    A project upgraded from the older S1A-C filename logic can contain both:

        s1d-iw-grd-vh-<timestamp>-...-cog_clipped.tiff   # legacy clipped name
        s1d-iw-grd-vh_clipped.tiff                       # current canonical name

    They represent the same GRD measurement. Prefer the canonical shortened
    filename instead of failing packaging because both are present. The
    product directory still represents one Sentinel-1 GRD scene, so only one
    raster per polarization should be consumed from that directory.
    """
    stem = re.sub(r"_clipped$", "", path.stem, flags=re.IGNORECASE)
    pol = polarization.lower()

    canonical = re.fullmatch(
        rf"s1[a-z0-9]+-[a-z0-9]+-grd-{pol}",
        stem,
        flags=re.IGNORECASE,
    )
    if canonical:
        rank = 0
    elif "-cog" not in stem.lower():
        rank = 1
    else:
        rank = 2

    # Shorter names are normally the cleaned/canonical representation.
    return (rank, len(path.name), str(path).lower())


def find_clipped_measurements(product_dir: Path) -> dict[str, Path]:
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

    by_polarization: dict[str, list[Path]] = {}
    for path in candidates:
        pol = extract_polarization(path)
        if pol is None:
            continue
        by_polarization.setdefault(pol, []).append(path)

    measurements: dict[str, Path] = {}
    for pol, paths in by_polarization.items():
        measurements[pol] = min(
            paths,
            key=lambda path: _measurement_candidate_preference(path, pol),
        )

    return measurements


def _normalize_product_dirs(
    date_dir: Path,
    product_dirs: Sequence[str | Path] | None,
) -> list[Path]:
    if product_dirs is None:
        return sentinel1_product_dirs(date_dir)
    output: list[Path] = []
    seen: set[Path] = set()
    for value in product_dirs:
        path = Path(value).resolve()
        if not path.is_dir():
            continue
        if path not in seen:
            output.append(path)
            seen.add(path)
    return sorted(output, key=lambda path: path.name.lower())


def _reference_grid_from_source(source_path: Path) -> dict[str, Any]:
    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel1PackagingError(
                f"Clipped Sentinel-1 raster has no CRS: {source_path}"
            )
        return normalize_target_grid(
            {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "resolution_m": abs(float(src.transform.a)),
            }
        )


def _validate_integer_dtype(source_path: Path) -> np.dtype:
    with rasterio.open(source_path) as src:
        dtype = np.dtype(src.dtypes[0])
    if not np.issubdtype(dtype, np.integer):
        raise Sentinel1PackagingError(
            f"Expected integer Sentinel-1 GRD measurements, got {dtype} in {source_path}."
        )
    return dtype


def _reproject_source(
    source_path: Path,
    target_grid: dict[str, Any],
    dtype: np.dtype,
) -> np.ndarray:
    destination = np.zeros(
        (target_grid["height"], target_grid["width"]),
        dtype=dtype,
    )
    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel1PackagingError(
                f"Clipped Sentinel-1 raster has no CRS: {source_path}"
            )
        source_dtype = np.dtype(src.dtypes[0])
        if source_dtype != dtype:
            raise Sentinel1PackagingError(
                f"Sentinel-1 source dtype mismatch: {source_path} is {source_dtype}, expected {dtype}."
            )

        # The cross-sensor clip path already writes directly onto the S2 grid.
        # If it is exact, read the values as-is and avoid a second resampling.
        if (
            src.crs == target_grid["crs"]
            and src.transform == target_grid["transform"]
            and src.width == target_grid["width"]
            and src.height == target_grid["height"]
        ):
            return src.read(1).astype(dtype, copy=False)

        src_nodata = src.nodata if src.nodata is not None else S1_NODATA
        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=target_grid["transform"],
            dst_crs=target_grid["crs"],
            dst_nodata=S1_NODATA,
            resampling=Resampling.nearest,
        )
    return destination


def _mosaic_polarization(
    source_paths: Sequence[Path],
    target_grid: dict[str, Any],
    dtype: np.dtype,
) -> tuple[np.ndarray, int]:
    mosaic = np.zeros(
        (target_grid["height"], target_grid["width"]),
        dtype=dtype,
    )
    valid = np.zeros(mosaic.shape, dtype=bool)
    sources_used = 0
    for source_path in source_paths:
        projected = _reproject_source(source_path, target_grid, dtype)
        projected_valid = projected != S1_NODATA
        fill = projected_valid & ~valid
        if fill.any():
            mosaic[fill] = projected[fill]
            valid[fill] = True
            sources_used += 1
    return mosaic, sources_used


def _common_valid_coverage_percent(vv: np.ndarray, vh: np.ndarray) -> float:
    """Return the target-grid percentage where both VV and VH are valid."""
    if vv.shape != vh.shape or vv.size == 0:
        return 0.0
    valid = (vv != S1_NODATA) & (vh != S1_NODATA)
    return 100.0 * float(valid.sum()) / float(valid.size)


def _dataset_common_valid_coverage_percent(
    src: rasterio.io.DatasetReader,
) -> float:
    """Measure VV/VH common valid coverage blockwise for an existing package."""
    if src.count < 2 or src.width <= 0 or src.height <= 0:
        return 0.0

    valid_count = 0
    total_count = int(src.width) * int(src.height)
    for _, window in src.block_windows(1):
        vv = src.read(1, window=window)
        vh = src.read(2, window=window)
        valid_count += int(((vv != S1_NODATA) & (vh != S1_NODATA)).sum())

    return (
        100.0 * float(valid_count) / float(total_count)
        if total_count
        else 0.0
    )


def _output_product_folder_name(product_dirs: Sequence[Path]) -> str:
    if len(product_dirs) == 1:
        return product_dirs[0].name
    return f"S1_IW_GRD_MOSAIC_{len(product_dirs):02d}"


# Empty package-date cleanup (kept with the Sentinel-1 packaging helpers).
def _is_date_name(value: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_link(path: Path) -> bool:
    # is_junction is available on Python 3.12+ (the project's Windows target).
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def cleanup_empty_sentinel1_dates(
    package_root: str | Path,
    dates: Sequence[str] | None = None,
    *,
    protected_dates: Sequence[str] = (),
    dry_run: bool = True,
) -> dict[str, Any]:
    """Remove only empty YYYY-MM-DD directories directly under packages/sentinel-1.

    Automatic callers pass only this acquisition's component dates and protect
    the final package date. For an existing output tree, dates=None considers
    all date directories immediately below the explicitly supplied root.

    No recursion, unlink, or rmtree is used. A nonempty directory (including
    one containing only metadata or hidden files) is never removed. Symlinks
    and Windows junctions are left alone. Missing/locked paths are reported,
    not converted into an acquisition failure. Use one output root per job.
    """
    root = Path(package_root).expanduser().absolute()
    if root.name.lower() != "sentinel-1" or root.parent.name.lower() != "packages":
        raise ValueError("package_root must be the exact .../packages/sentinel-1 directory.")

    report: dict[str, Any] = {
        "package_root": str(root), "dry_run": bool(dry_run),
        "removed": [], "would_remove": [], "skipped": [], "errors": [],
    }
    if _is_link(root):
        report["skipped"].append({"path": str(root), "reason": "linked package root"})
        return report
    if not root.exists():
        report["skipped"].append({"path": str(root), "reason": "package root missing"})
        return report
    if not root.is_dir():
        raise ValueError("package_root is not a directory.")
    if isinstance(dates, (str, bytes)) or isinstance(protected_dates, (str, bytes)):
        raise TypeError("dates and protected_dates must be sequences of date strings, not a string.")

    protected = {str(value) for value in protected_dates}
    if dates is None:
        try:
            names = sorted(path.name for path in root.iterdir() if _is_date_name(path.name))
        except OSError as exc:
            report["errors"].append({"path": str(root), "error": str(exc)})
            return report
    else:
        names = sorted({str(value) for value in dates})
        if any(not _is_date_name(value) for value in names):
            raise ValueError("Every requested date must be a YYYY-MM-DD directory name.")

    for name in names:
        path = root / name
        if name in protected:
            report["skipped"].append({"path": str(path), "reason": "protected final package date"})
            continue
        try:
            if _is_link(path):
                reason = "symlink or junction"
            elif not path.exists():
                reason = "already absent"
            elif not path.is_dir():
                reason = "not a directory"
            elif next(path.iterdir(), None) is not None:
                reason = "nonempty"
            else:
                if dry_run:
                    report["would_remove"].append(str(path))
                else:
                    # rmdir also refuses deletion if a new file appeared after
                    # the emptiness check. Never replace this with rmtree.
                    path.rmdir()
                    report["removed"].append(str(path))
                continue
            report["skipped"].append({"path": str(path), "reason": reason})
        except OSError as exc:
            report["errors"].append({"path": str(path), "error": str(exc)})
    return report


def _cleanup_product_dirs(product_dirs: Sequence[Path], date_dir: Path) -> list[str]:
    deleted: list[str] = []
    for product_dir in product_dirs:
        try:
            if product_dir.exists():
                shutil.rmtree(product_dir)
                deleted.append(str(product_dir))
        except OSError:
            continue
    try:
        if date_dir.exists() and not any(date_dir.iterdir()):
            date_dir.rmdir()
    except OSError:
        pass
    return deleted


@profiled("package_sentinel1_grd_date")
def package_sentinel1_grd_date(
    input_dir: str | Path,
    date: str,
    output_dir: str | Path = "output/packages",
    add_valid_data_mask: bool = False,
    overwrite: bool = False,
    target_grid: dict[str, Any] | None = None,
    product_dirs: Sequence[str | Path] | None = None,
    polarizations: Sequence[str] = DEFAULT_POLARIZATIONS,
    cleanup_source: bool = False,
    minimum_valid_coverage_percent: float | None = None,
) -> dict[str, Any]:
    """
    Build ONE Sentinel-1 GRD package for a date.

    When ``target_grid`` is supplied (the intended S1-to-S2 workflow), VV/VH
    are reprojected directly onto that exact CRS/transform/width/height and
    mosaicked across all selected Sentinel-1 products.  The final TIFF can
    therefore be stacked on the matched Sentinel-2 package with exact pixel
    grid correspondence.

    The final package contains VV and VH only by default.  Source annotation,
    calibration/noise XMLs and intermediate measurement rasters can be deleted
    after successful packaging with ``cleanup_source=True``.
    """
    if add_valid_data_mask:
        raise Sentinel1PackagingError(
            "The compact Sentinel-1 package is VV/VH only; add_valid_data_mask must be False."
        )

    requested_pols = [str(value).upper() for value in polarizations]
    if requested_pols != ["VV", "VH"]:
        raise Sentinel1PackagingError(
            "This compact package currently requires polarizations=['VV', 'VH']."
        )

    if minimum_valid_coverage_percent is not None:
        minimum_valid_coverage_percent = float(minimum_valid_coverage_percent)
        if not 0.0 <= minimum_valid_coverage_percent <= 100.0:
            raise Sentinel1PackagingError(
                "minimum_valid_coverage_percent must be between 0 and 100."
            )

    date_dir = resolve_sentinel1_date_dir(input_dir=input_dir, date=date)
    selected_product_dirs = _normalize_product_dirs(date_dir, product_dirs)
    if not selected_product_dirs:
        raise Sentinel1PackagingError(
            f"No Sentinel-1 product folders were selected under {date_dir}."
        )

    sources: dict[str, list[Path]] = {"VV": [], "VH": []}
    for product_dir in selected_product_dirs:
        measurements = find_clipped_measurements(product_dir)
        for pol in requested_pols:
            path = measurements.get(pol)
            if path is not None:
                sources[pol].append(path)

    missing = [pol for pol in requested_pols if not sources[pol]]
    if missing:
        discovered = sorted(
            str(path)
            for product_dir in selected_product_dirs
            for path in product_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".tif", ".tiff"}
            and path.stem.lower().endswith("_clipped")
        )
        detail = (
            " Clipped TIFFs found: " + "; ".join(discovered)
            if discovered
            else " No clipped TIFFs were found in the selected product folders."
        )
        raise Sentinel1PackagingError(
            "Missing required clipped Sentinel-1 polarization(s): "
            + ", ".join(missing)
            + "."
            + detail
        )

    all_source_paths = [*sources["VV"], *sources["VH"]]
    dtype = _validate_integer_dtype(all_source_paths[0])
    for source_path in all_source_paths[1:]:
        if _validate_integer_dtype(source_path) != dtype:
            raise Sentinel1PackagingError(
                "All VV/VH source rasters must use the same integer dtype."
            )

    explicit_target_grid = target_grid is not None
    if target_grid is None:
        target_grid = _reference_grid_from_source(all_source_paths[0])
    else:
        target_grid = normalize_target_grid(target_grid)

    if optimized_enabled():
        from stac.fast_packaging import package_s1_windowed
        return package_s1_windowed(
            sources=sources, target_grid=target_grid, dtype=dtype,
            selected_product_dirs=selected_product_dirs, date_dir=date_dir,
            date=date, output_dir=output_dir, explicit_target_grid=explicit_target_grid,
            overwrite=overwrite, cleanup_source=cleanup_source,
            minimum_valid_coverage_percent=minimum_valid_coverage_percent,
        )

    vv_started = time.perf_counter()
    vv, vv_sources_used = _mosaic_polarization(
        sources["VV"], target_grid=target_grid, dtype=dtype
    )
    record_timing("mosaic_legacy", vv_started, time.perf_counter() - vv_started, mission="S1", band="VV")
    vh_started = time.perf_counter()
    vh, vh_sources_used = _mosaic_polarization(
        sources["VH"], target_grid=target_grid, dtype=dtype
    )
    record_timing("mosaic_legacy", vh_started, time.perf_counter() - vh_started, mission="S1", band="VH")

    if not np.any(vv != S1_NODATA):
        raise Sentinel1PackagingError("VV has no valid pixels on the target grid.")
    if not np.any(vh != S1_NODATA):
        raise Sentinel1PackagingError("VH has no valid pixels on the target grid.")

    valid_coverage_percent = _common_valid_coverage_percent(vv, vh)
    if (
        minimum_valid_coverage_percent is not None
        and valid_coverage_percent + 1e-9 < minimum_valid_coverage_percent
    ):
        raise Sentinel1PackagingError(
            "The mosaicked Sentinel-1 VV/VH package covers only "
            f"{valid_coverage_percent:.2f}% of the target grid; required at least "
            f"{minimum_valid_coverage_percent:.2f}%. Source products are retained "
            "for inspection instead of creating/cleaning an incomplete package."
        )

    package_folder = _output_product_folder_name(selected_product_dirs)
    output_root = Path(output_dir) / "sentinel-1" / date / package_folder
    output_tif = output_root / "vv_vh_stacked_clipped.tif"

    if output_tif.exists() and not overwrite:
        with rasterio.open(output_tif) as existing:
            aligned = (
                existing.crs == target_grid["crs"]
                and existing.transform == target_grid["transform"]
                and existing.width == target_grid["width"]
                and existing.height == target_grid["height"]
                and existing.count == 2
                and existing.descriptions == ("VV", "VH")
            )
            existing_coverage = (
                _dataset_common_valid_coverage_percent(existing)
                if aligned
                else 0.0
            )
        if not aligned:
            raise Sentinel1PackagingError(
                f"Existing package does not match requested target grid: {output_tif}"
            )

        if (
            minimum_valid_coverage_percent is not None
            and existing_coverage + 1e-9 < minimum_valid_coverage_percent
        ):
            # Rebuild stale/partial packages instead of silently accepting them.
            output_tif.unlink()
        else:
            deleted = (
                _cleanup_product_dirs(selected_product_dirs, date_dir)
                if cleanup_source
                else []
            )
            return {
                "status": "skipped_existing",
                "date": date,
                "package_count": 1,
                "failed": 0,
                "packages": [{
                    "status": "skipped_existing",
                    "output_tif": str(output_tif),
                    "band_names": ["VV", "VH"],
                    "target_grid_fingerprint": target_grid_fingerprint(target_grid),
                    "aligned_to_explicit_target_grid": explicit_target_grid,
                    "source_product_dirs": [str(path) for path in selected_product_dirs],
                    "source_scene_count": len(selected_product_dirs),
                    "valid_coverage_percent": existing_coverage,
                    "minimum_valid_coverage_percent": minimum_valid_coverage_percent,
                }],
                "failures": [],
                "deleted_source_product_dirs": deleted,
                "deleted_source_product_dir_count": len(deleted),
            }

    output_root.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": target_grid["height"],
        "width": target_grid["width"],
        "count": 2,
        "dtype": dtype.name,
        "crs": target_grid["crs"],
        "transform": target_grid["transform"],
        "nodata": S1_NODATA,
        "compress": "deflate",
        "tiled": bool(target_grid["width"] >= 16 and target_grid["height"] >= 16),
        "BIGTIFF": "IF_SAFER",
    }
    if np.issubdtype(dtype, np.integer):
        profile["predictor"] = 2
    if profile["tiled"]:
        profile["blockxsize"] = 256
        profile["blockysize"] = 256

    temporary = output_tif.with_suffix(".tmp.tif")
    temporary.unlink(missing_ok=True)
    try:
        with rasterio.open(temporary, "w", **profile) as dst:
            write_started = time.perf_counter()
            dst.write(vv, 1)
            dst.write(vh, 2)
            record_timing("package_write", write_started, time.perf_counter() - write_started, mission="S1")
            dst.set_band_description(1, "VV")
            dst.set_band_description(2, "VH")
            dst.update_tags(
                collection="sentinel-1-grd",
                date=date,
                band_names="VV,VH",
                matched_sentinel2_grid=str(explicit_target_grid).lower(),
                target_grid_fingerprint=target_grid_fingerprint(target_grid),
                source_products=",".join(path.name for path in selected_product_dirs),
                resampling="nearest",
                package_layout="compact_vv_vh_only",
                source_scene_count=str(len(selected_product_dirs)),
                valid_coverage_percent=f"{valid_coverage_percent:.6f}",
            )
        temporary.replace(output_tif)
    finally:
        temporary.unlink(missing_ok=True)

    with rasterio.open(output_tif) as check:
        aligned = (
            check.crs == target_grid["crs"]
            and check.transform == target_grid["transform"]
            and check.width == target_grid["width"]
            and check.height == target_grid["height"]
            and check.count == 2
            and check.descriptions == ("VV", "VH")
        )
    if not aligned:
        output_tif.unlink(missing_ok=True)
        raise Sentinel1PackagingError(
            "Post-write verification failed: Sentinel-1 package does not exactly match the target grid."
        )

    deleted = _cleanup_product_dirs(selected_product_dirs, date_dir) if cleanup_source else []

    package = {
        "status": "packaged",
        "output_tif": str(output_tif),
        "band_names": ["VV", "VH"],
        "dtype": dtype.name,
        "nodata": S1_NODATA,
        "crs": str(target_grid["crs"]),
        "transform": list(target_grid["transform"])[:6],
        "width": target_grid["width"],
        "height": target_grid["height"],
        "resolution_m": target_grid["resolution_m"],
        "target_grid_fingerprint": target_grid_fingerprint(target_grid),
        "aligned_to_explicit_target_grid": explicit_target_grid,
        "source_product_dirs": [str(path) for path in selected_product_dirs],
        "source_vv_files": [str(path) for path in sources["VV"]],
        "source_vh_files": [str(path) for path in sources["VH"]],
        "vv_sources_used": vv_sources_used,
        "vh_sources_used": vh_sources_used,
        "source_scene_count": len(selected_product_dirs),
        "valid_coverage_percent": valid_coverage_percent,
        "minimum_valid_coverage_percent": minimum_valid_coverage_percent,
    }
    return {
        "status": "packaged",
        "date": date,
        "package_count": 1,
        "failed": 0,
        "packages": [package],
        "failures": [],
        "deleted_source_product_dirs": deleted,
        "deleted_source_product_dir_count": len(deleted),
    }
