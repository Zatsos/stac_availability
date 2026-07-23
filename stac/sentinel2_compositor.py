from __future__ import annotations

import argparse
import json
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, bounds as window_bounds_of, transform as window_transform_of
from tqdm import tqdm

from stac.sentinel2_packager import (
    NODATA_FLOAT32,
    SENTINEL2_COMBINED_BAND_SOURCES,
    Sentinel2PackagingError,
    bbox_hash,
    build_target_grid,
    extract_sentinel2_tile_from_name,
    find_matching_product_dir_by_tile,
    first_band_file,
    reproject_one_source_to_target,
    resolve_date_dir,
    sentinel2_product_dirs,
    valid_pixels,
    write_metadata_json,
)


# MSK_CLASSI band order per the Sentinel-2 Product Specification Document:
# band 1 = opaque clouds, band 2 = cirrus clouds, band 3 = snow/ice.
# Not present in our current (all-clear) sample data -- if a cloudy/snowy
# scene ever produces unexpected results, verify this ordering empirically
# against a known reference scene before trusting it further.
CLASSI_OPAQUE_CLOUDS_BAND = 1
CLASSI_CIRRUS_BAND = 2
CLASSI_SNOW_ICE_BAND = 3

DEFAULT_COVERAGE_THRESHOLD = 0.90
DEFAULT_MAX_SEARCH_DAYS = 30
DEFAULT_WINDOW_SIZE = 2048
DEFAULT_CLOUD_PROB_THRESHOLD = 20.0


class Sentinel2CompositorError(RuntimeError):
    """Raised when Sentinel-2 compositing fails."""


def bboxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """
    Return True if two (left, bottom, right, top) bounding boxes overlap.
    """
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def parse_date(value: str) -> date_cls:
    return date_cls.fromisoformat(value)


def available_l2a_dates(input_dir: str | Path, start_date: str) -> list[str]:
    """
    Return locally-available Sentinel-2 L2A date folders, sorted, restricted
    to dates on/after start_date.
    """
    input_path = Path(input_dir)
    collection_dir = input_path / "sentinel-2-l2a"

    if not collection_dir.exists():
        return []

    start = parse_date(start_date)
    dates: list[str] = []

    for child in collection_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            candidate = parse_date(child.name)
        except ValueError:
            continue
        if candidate >= start:
            dates.append(child.name)

    return sorted(dates)


def reproject_mask_band_to_grid(
    source_path: Path,
    band_index: int,
    target_grid: dict[str, Any],
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    """
    Reproject one band of a QI_DATA quality/classification raster (MSK_CLDPRB,
    MSK_CLASSI) into the target grid.

    Unlike spectral bands, 0 is a legitimate data value here (e.g. 0% cloud
    probability, or "flag not set") -- so no artificial source nodata is
    assumed. Only pixels genuinely outside the source raster's footprint stay
    at NODATA_FLOAT32 in the destination (reproject() leaves destination
    pixels untouched when they have no corresponding source pixel).
    """
    destination = np.full(
        (target_grid["height"], target_grid["width"]),
        NODATA_FLOAT32,
        dtype=np.float32,
    )

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise Sentinel2CompositorError(f"Source raster has no CRS: {source_path}")

        reproject(
            source=rasterio.band(src, band_index),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=target_grid["transform"],
            dst_crs=target_grid["crs"],
            dst_nodata=NODATA_FLOAT32,
            resampling=resampling,
        )

    return destination


def atmospheric_clear_mask(
    cldprb: np.ndarray,
    classi_opaque: np.ndarray,
    classi_cirrus: np.ndarray,
    classi_snow: np.ndarray,
    cloud_prob_threshold: float = DEFAULT_CLOUD_PROB_THRESHOLD,
) -> np.ndarray:
    """
    Shared, band-independent "is this pixel usable" mask from MSK_CLDPRB +
    MSK_CLASSI. Deliberately not SCL-based -- MSK_CLDPRB is a real continuous
    cloud probability and MSK_CLASSI is the authoritative opaque-cloud/
    cirrus/snow classification, both more precise/direct than SCL's coarse
    discrete classes.
    """
    covered = cldprb != NODATA_FLOAT32

    return (
        covered
        & (cldprb < cloud_prob_threshold)
        & (classi_opaque != 1)
        & (classi_cirrus != 1)
        & (classi_snow != 1)
    )


def index_l2a_tiles_for_date(
    input_dir: str | Path,
    date: str,
    target_crs: Any,
) -> list[dict[str, Any]]:
    """
    For one date, find every local L2A product folder plus its matching L1C
    folder (for B10) and geographic bounds in the target CRS.

    Reading bounds only opens each tile's reference band file for metadata
    (no pixel data read) -- cheap, done once per date, reused across every
    window.
    """
    try:
        l2a_date_dir = resolve_date_dir(input_dir=input_dir, collection="sentinel-2-l2a", date=date)
    except Sentinel2PackagingError:
        return []

    try:
        l1c_date_dir = resolve_date_dir(input_dir=input_dir, collection="sentinel-2-l1c", date=date)
    except Sentinel2PackagingError:
        l1c_date_dir = None

    entries: list[dict[str, Any]] = []

    for l2a_product_dir in sentinel2_product_dirs(l2a_date_dir):
        reference_file = first_band_file(l2a_product_dir, "MSK_CLDPRB_20M")

        if reference_file is None:
            continue

        with rasterio.open(reference_file) as src:
            if src.crs is None:
                continue

            if src.crs == target_crs:
                bounds = tuple(src.bounds)
            else:
                bounds = transform_bounds(src.crs, target_crs, *src.bounds, densify_pts=21)

        tile = extract_sentinel2_tile_from_name(l2a_product_dir.name)
        l1c_product_dir = find_matching_product_dir_by_tile(date_dir=l1c_date_dir, tile=tile)

        entries.append(
            {
                "date": date,
                "tile": tile,
                "l2a_product_dir": l2a_product_dir,
                "l1c_product_dir": l1c_product_dir,
                "bounds": bounds,
                "cldprb_file": reference_file,
            }
        )

    return entries


def iter_grid_windows(grid: dict[str, Any], window_size: int = DEFAULT_WINDOW_SIZE):
    """
    Decompose a target grid into fixed-size pixel windows for bounded-memory
    processing. Each window is processed and written independently, so peak
    memory is roughly (window_size^2 * band_count * 4 bytes) regardless of
    total grid size.
    """
    height = grid["height"]
    width = grid["width"]

    for row_off in range(0, height, window_size):
        win_height = min(window_size, height - row_off)

        for col_off in range(0, width, window_size):
            win_width = min(window_size, width - col_off)

            yield Window(col_off=col_off, row_off=row_off, width=win_width, height=win_height)


def build_composite_window(
    window: Window,
    grid: dict[str, Any],
    date_tile_index: dict[str, list[dict[str, Any]]],
    candidate_dates: list[str],
    reference_date: str,
    coverage_threshold: float,
    cloud_prob_threshold: float,
    band_names: list[str],
) -> dict[str, Any]:
    """
    Build one window's worth of the composite: accumulate dates (earliest
    first) until this window's own coverage reaches coverage_threshold or
    candidate_dates is exhausted. Independent per window -- different parts
    of a wide bbox may need different numbers of dates, since clouds are
    spatially local.
    """
    mini_grid = {
        "height": window.height,
        "width": window.width,
        "transform": window_transform_of(window, grid["transform"]),
        "crs": grid["crs"],
    }
    win_bounds = window_bounds_of(window, grid["transform"])

    arrays = {
        band: np.full((window.height, window.width), NODATA_FLOAT32, dtype=np.float32)
        for band in band_names
    }
    age_days = np.full((window.height, window.width), NODATA_FLOAT32, dtype=np.float32)
    composite_valid = np.zeros((window.height, window.width), dtype=bool)

    last_date_used = reference_date
    dates_used: list[str] = []

    for date in candidate_dates:
        if composite_valid.size and composite_valid.mean() >= coverage_threshold:
            break

        tiles = [
            entry
            for entry in date_tile_index.get(date, [])
            if bboxes_overlap(entry["bounds"], win_bounds)
        ]

        if not tiles:
            continue

        date_clear = np.zeros((window.height, window.width), dtype=bool)

        for tile in tiles:
            cldprb = reproject_mask_band_to_grid(tile["cldprb_file"], 1, mini_grid)

            classi_file = first_band_file(tile["l2a_product_dir"], "MSK_CLASSI_B00")
            if classi_file is None:
                continue

            classi_opaque = reproject_mask_band_to_grid(classi_file, CLASSI_OPAQUE_CLOUDS_BAND, mini_grid)
            classi_cirrus = reproject_mask_band_to_grid(classi_file, CLASSI_CIRRUS_BAND, mini_grid)
            classi_snow = reproject_mask_band_to_grid(classi_file, CLASSI_SNOW_ICE_BAND, mini_grid)

            tile_clear = atmospheric_clear_mask(
                cldprb=cldprb,
                classi_opaque=classi_opaque,
                classi_cirrus=classi_cirrus,
                classi_snow=classi_snow,
                cloud_prob_threshold=cloud_prob_threshold,
            )

            date_clear |= tile_clear

        fill_mask = date_clear & ~composite_valid

        if not fill_mask.any():
            continue

        for spec in SENTINEL2_COMBINED_BAND_SOURCES:
            output_name = spec["output_name"]
            source_band = spec["source_band"]

            for tile in tiles:
                source_product_dir = (
                    tile["l2a_product_dir"]
                    if spec["source_collection"] == "sentinel-2-l2a"
                    else tile["l1c_product_dir"]
                )

                if source_product_dir is None:
                    continue

                source_file = first_band_file(source_product_dir, source_band)
                if source_file is None:
                    continue

                band_values = reproject_one_source_to_target(
                    source_path=source_file,
                    band=source_band,
                    target_grid=mini_grid,
                )

                band_fill_mask = fill_mask & valid_pixels(band_values) & (arrays[output_name] == NODATA_FLOAT32)
                arrays[output_name][band_fill_mask] = band_values[band_fill_mask]

        age_days[fill_mask] = float((parse_date(date) - parse_date(reference_date)).days)
        composite_valid[fill_mask] = True
        last_date_used = date
        dates_used.append(date)

    return {
        "arrays": arrays,
        "age_days": age_days,
        "valid_count": int(composite_valid.sum()),
        "total_count": int(composite_valid.size),
        "last_date_used": last_date_used,
        "dates_used": dates_used,
    }


def composite_output_paths(
    output_dir: str | Path,
    reference_date: str,
    bbox: list[float],
    resolution_m: float,
) -> tuple[Path, Path]:
    output_root = Path(output_dir) / "sentinel-2-composite" / reference_date
    base_name = f"S2_COMPOSITE_{reference_date.replace('-', '')}_{int(resolution_m)}m_{bbox_hash(bbox)}"

    return (
        output_root / f"{base_name}.tif",
        output_root / f"{base_name}_metadata.json",
    )


def build_one_composite(
    input_dir: str | Path,
    bbox: list[float],
    grid: dict[str, Any],
    reference_date: str,
    candidate_dates: list[str],
    output_dir: str | Path,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
    max_search_days: int = DEFAULT_MAX_SEARCH_DAYS,
    window_size: int = DEFAULT_WINDOW_SIZE,
    cloud_prob_threshold: float = DEFAULT_CLOUD_PROB_THRESHOLD,
    overwrite: bool = False,
    verbose: bool = False,
    gap_days: int = 0,
) -> dict[str, Any]:
    """
    Build one composite timestep (reference_date .. as many candidate_dates
    as needed) by processing the target grid window-by-window, so peak
    memory stays bounded regardless of bbox size. Each window independently
    decides how many dates it needs to reach coverage_threshold.

    gap_days: real elapsed days since the *previous* composite's
    reference_date (0 for the first composite in a sequence). Written as a
    constant-valued GAP_DAYS band so downstream models get an explicit
    delta-time signal between timesteps -- composites are built adaptively
    (variable real-world span per timestep), so this is what lets a model
    trained on them account for irregular spacing without us having to force
    a fixed cadence that would need re-tuning as conditions change over time.
    """
    band_names = [spec["output_name"] for spec in SENTINEL2_COMBINED_BAND_SOURCES] + ["AGE_DAYS", "GAP_DAYS"]

    output_tif_path, output_json_path = composite_output_paths(
        output_dir=output_dir,
        reference_date=reference_date,
        bbox=bbox,
        resolution_m=grid["resolution_m"],
    )

    if output_tif_path.exists() and not overwrite:
        return {
            "status": "skipped_existing",
            "reference_date": reference_date,
            "output_tif": str(output_tif_path),
        }

    if verbose:
        print(f"\n  Composite reference_date={reference_date}, candidate_dates={candidate_dates}", flush=True)

    date_tile_index = {
        date: index_l2a_tiles_for_date(input_dir=input_dir, date=date, target_crs=grid["crs"])
        for date in candidate_dates
    }

    if verbose:
        for date, entries in date_tile_index.items():
            print(f"    {date}: {len(entries)} local tile(s) found", flush=True)

    output_tif_path.parent.mkdir(parents=True, exist_ok=True)

    profile = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": len(band_names),
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": NODATA_FLOAT32,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }

    overall_valid = 0
    overall_total = 0
    overall_last_date_used = reference_date
    window_summaries: list[dict[str, Any]] = []

    all_windows = list(iter_grid_windows(grid, window_size=window_size))

    if verbose:
        pbar = tqdm(total=len(all_windows), desc=f"  Compositing {reference_date}", unit="window", leave=True)
    else:
        pbar = None

    with rasterio.open(output_tif_path, "w", **profile) as dst:
        for band_index, band_name in enumerate(band_names, start=1):
            dst.set_band_description(band_index, band_name)

        for window in all_windows:
            window_result = build_composite_window(
                window=window,
                grid=grid,
                date_tile_index=date_tile_index,
                candidate_dates=candidate_dates,
                reference_date=reference_date,
                coverage_threshold=coverage_threshold,
                cloud_prob_threshold=cloud_prob_threshold,
                band_names=[spec["output_name"] for spec in SENTINEL2_COMBINED_BAND_SOURCES],
            )

            for band_index, band_name in enumerate(band_names, start=1):
                if band_name == "AGE_DAYS":
                    data = window_result["age_days"]
                elif band_name == "GAP_DAYS":
                    data = np.full((window.height, window.width), float(gap_days), dtype=np.float32)
                else:
                    data = window_result["arrays"][band_name]

                dst.write(data.astype(np.float32), band_index, window=window)

            overall_valid += window_result["valid_count"]
            overall_total += window_result["total_count"]

            if window_result["last_date_used"] > overall_last_date_used:
                overall_last_date_used = window_result["last_date_used"]

            if window_result["dates_used"]:
                window_summaries.append(
                    {
                        "window": [window.col_off, window.row_off, window.width, window.height],
                        "dates_used": window_result["dates_used"],
                        "coverage": window_result["valid_count"] / window_result["total_count"],
                    }
                )

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        dst.update_tags(
            package_type="sentinel2_windowed_composite",
            reference_date=reference_date,
            candidate_dates=",".join(candidate_dates),
            last_date_used=overall_last_date_used,
            gap_days=str(gap_days),
            band_names=",".join(band_names),
            bbox_epsg4326=json.dumps(bbox),
        )

    overall_coverage = (overall_valid / overall_total) if overall_total else 0.0

    metadata = {
        "package_type": "sentinel2_windowed_composite",
        "reference_date": reference_date,
        "candidate_dates": candidate_dates,
        "last_date_used": overall_last_date_used,
        "bbox_epsg4326": bbox,
        "target_crs": str(grid["crs"]),
        "target_resolution_m": grid["resolution_m"],
        "target_width": grid["width"],
        "target_height": grid["height"],
        "coverage_threshold": coverage_threshold,
        "coverage_achieved": overall_coverage,
        "coverage_threshold_met": overall_coverage >= coverage_threshold,
        "max_search_days": max_search_days,
        "window_size": window_size,
        "cloud_prob_threshold": cloud_prob_threshold,
        "gap_days": gap_days,
        "band_names": band_names,
        "notes": [
            "Validity signal: MSK_CLDPRB (continuous cloud probability) + "
            "MSK_CLASSI (opaque cloud/cirrus/snow classification), both "
            "from the L2A product -- not SCL.",
            "MSK_QUALIT (per-band technical/sensor defect flags) is not yet "
            "wired into validity here -- deferred, since every scene "
            "checked so far reports zero defects; revisit if that changes.",
            "AGE_DAYS = days after reference_date that a pixel's data "
            "actually came from (0 = reference date itself).",
            "GAP_DAYS = real elapsed days since the PREVIOUS composite's "
            "reference_date (0 for the first composite in a sequence). "
            "Constant across the whole frame -- an explicit delta-time "
            "signal so a model trained on these adaptively-spaced "
            "composites can account for irregular gaps between timesteps "
            "without requiring a fixed cadence.",
            "Different windows may have used different numbers of dates "
            "internally -- see window_summaries for detail. "
            "last_date_used is the max across all windows, so the next "
            "composite starts strictly after every window's need is met.",
        ],
        "window_summaries": window_summaries,
        "output_tif": str(output_tif_path),
    }

    write_metadata_json(metadata_path=output_json_path, metadata=metadata)

    return {
        "status": "composited",
        "reference_date": reference_date,
        "last_date_used": overall_last_date_used,
        "gap_days": gap_days,
        "coverage_achieved": overall_coverage,
        "coverage_threshold_met": overall_coverage >= coverage_threshold,
        "output_tif": str(output_tif_path),
        "output_metadata": str(output_json_path),
    }


def build_all_sentinel2_composites(
    input_dir: str | Path,
    bbox: list[float],
    output_dir: str | Path,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
    max_search_days: int = DEFAULT_MAX_SEARCH_DAYS,
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    cloud_prob_threshold: float = DEFAULT_CLOUD_PROB_THRESHOLD,
    overwrite: bool = False,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """
    March through every locally-available L2A date, building back-to-back,
    non-overlapping composites until the date range is exhausted.
    """
    grid = build_target_grid(bbox=bbox, resolution_m=target_resolution_m, target_epsg=target_epsg)

    results: list[dict[str, Any]] = []
    remaining_dates = available_l2a_dates(input_dir=input_dir, start_date="1900-01-01")
    previous_reference_date: str | None = None

    while remaining_dates:
        reference_date = remaining_dates[0]
        cutoff = parse_date(reference_date) + timedelta(days=max_search_days)
        candidate_dates = [d for d in remaining_dates if parse_date(d) <= cutoff]

        gap_days = (
            (parse_date(reference_date) - parse_date(previous_reference_date)).days
            if previous_reference_date is not None
            else 0
        )

        result = build_one_composite(
            input_dir=input_dir,
            bbox=bbox,
            grid=grid,
            reference_date=reference_date,
            candidate_dates=candidate_dates,
            output_dir=output_dir,
            coverage_threshold=coverage_threshold,
            max_search_days=max_search_days,
            window_size=window_size,
            cloud_prob_threshold=cloud_prob_threshold,
            overwrite=overwrite,
            verbose=verbose,
            gap_days=gap_days,
        )
        previous_reference_date = reference_date
        results.append(result)

        last_date_used = result.get("last_date_used", reference_date)
        remaining_dates = [d for d in remaining_dates if parse_date(d) > parse_date(last_date_used)]

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cloud-aware, memory-bounded multi-date Sentinel-2 composites."
    )

    parser.add_argument("--input-dir", default="output/downloads")
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    parser.add_argument("--output-dir", default="output/packages")
    parser.add_argument("--coverage-threshold", type=float, default=DEFAULT_COVERAGE_THRESHOLD)
    parser.add_argument("--max-search-days", type=int, default=DEFAULT_MAX_SEARCH_DAYS)
    parser.add_argument("--target-resolution", type=float, default=10.0)
    parser.add_argument("--target-epsg", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--cloud-prob-threshold", type=float, default=DEFAULT_CLOUD_PROB_THRESHOLD)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Show per-window progress bars.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = build_all_sentinel2_composites(
        input_dir=args.input_dir,
        bbox=args.bbox,
        output_dir=args.output_dir,
        coverage_threshold=args.coverage_threshold,
        max_search_days=args.max_search_days,
        target_resolution_m=args.target_resolution,
        target_epsg=args.target_epsg,
        window_size=args.window_size,
        cloud_prob_threshold=args.cloud_prob_threshold,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )

    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
