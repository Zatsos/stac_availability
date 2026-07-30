from __future__ import annotations

import argparse
import json
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, bounds as window_bounds_of
from tqdm import tqdm

from stac.sentinel2_packager import (
    NODATA_FLOAT32,
    SENTINEL2_COMBINED_BAND_SOURCES,
    bbox_hash,
    build_target_grid,
    extract_sentinel2_tile_from_name,
    valid_pixels,
    write_metadata_json,
)


# SCL (Scene Classification Layer) class codes, per the Sentinel-2 L2A
# Product Specification. Used as the compositor's cloud-validity signal --
# see the module docstring below and PROJECT_LOG 2026-07-29 for why this
# replaced MSK_CLDPRB + MSK_CLASSI (packages/sentinel-2/**/*_stack.tif does
# not carry those two bands; only SCL and the derived VALID_DATA_MASK are
# available for validity purposes).
SCL_NO_DATA = 0
SCL_SATURATED_DEFECTIVE = 1
SCL_DARK_AREA = 2
SCL_CLOUD_SHADOW = 3
SCL_VEGETATION = 4
SCL_NOT_VEGETATED = 5
SCL_WATER = 6
SCL_UNCLASSIFIED = 7
SCL_CLOUD_MEDIUM_PROBABILITY = 8
SCL_CLOUD_HIGH_PROBABILITY = 9
SCL_THIN_CIRRUS = 10
SCL_SNOW_ICE = 11

# Classes excluded from "clear" by default: true nodata/sensor-defect
# pixels, plus everything cloud- or cloud-shadow-related. Dark-area (2),
# vegetation/bare-soil/water/unclassified (4-7), and snow/ice (11) are all
# real ground observations and stay valid. See PROJECT_LOG 2026-07-29 for
# the real per-date SCL class distributions this was checked against
# (including a December 2025 date that was ~95% cloud-classed) and for an
# explicit note that this newly excludes cloud shadow (3) and saturated/
# defective (1) pixels -- neither MSK_CLDPRB nor MSK_CLASSI carried a
# shadow or defect signal, so this is a real (believed-to-be-improving,
# not silently-regressing) behavior change worth a second pair of eyes.
DEFAULT_SCL_INVALID_CLASSES: frozenset[int] = frozenset(
    {
        SCL_NO_DATA,
        SCL_SATURATED_DEFECTIVE,
        SCL_CLOUD_SHADOW,
        SCL_CLOUD_MEDIUM_PROBABILITY,
        SCL_CLOUD_HIGH_PROBABILITY,
        SCL_THIN_CIRRUS,
    }
)

DEFAULT_COVERAGE_THRESHOLD = 0.90
DEFAULT_MAX_SEARCH_DAYS = 30
DEFAULT_WINDOW_SIZE = 2048


class Sentinel2CompositorError(RuntimeError):
    """Raised when Sentinel-2 compositing fails."""


def bboxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """
    Return True if two (left, bottom, right, top) bounding boxes overlap.
    """
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def parse_date(value: str) -> date_cls:
    return date_cls.fromisoformat(value)


def available_l2a_dates(packages_dir: str | Path, start_date: str) -> list[str]:
    """
    Return locally-available Sentinel-2 package date folders under
    packages/sentinel-2/, sorted, restricted to dates on/after start_date.
    """
    packages_path = Path(packages_dir)

    if not packages_path.exists():
        return []

    start = parse_date(start_date)
    dates: list[str] = []

    for child in packages_path.iterdir():
        if not child.is_dir():
            continue
        try:
            candidate = parse_date(child.name)
        except ValueError:
            continue
        if candidate >= start:
            dates.append(child.name)

    return sorted(dates)


def scl_clear_mask(
    scl: np.ndarray,
    invalid_classes: frozenset[int] = DEFAULT_SCL_INVALID_CLASSES,
) -> np.ndarray:
    """
    Per-pixel "is this a usable clear observation" mask, derived from a
    package's own SCL band.

    covered excludes pixels the packager never actually wrote real data
    to (kept at NODATA_FLOAT32 because no source tile reached that target
    pixel) -- distinct from, but stacked with, SCL's own "no data" class
    (0), which flags a pixel the sensor covered but couldn't classify.
    """
    covered = scl != NODATA_FLOAT32
    invalid = np.isin(scl, np.array(sorted(invalid_classes), dtype=np.float32))
    return covered & ~invalid


def index_package_stacks_for_date(
    packages_dir: str | Path,
    date: str,
    target_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    For one date, find every local Sentinel-2 package stack
    (packages/sentinel-2/<date>/<product>/*_stack.tif). A date can have
    more than one product/tile -- confirmed in the real archive (e.g.
    2025-12-02 has both S2_T35SLV_L2A_00 and S2_T35SLV_L2A_01).

    Packages are already reprojected onto a target grid built by the same
    build_target_grid() this compositor uses (see sentinel2_packager.py).
    When a package was built with the same bbox/resolution/target_epsg as
    this compositor run, its transform/CRS/dimensions are bit-for-bit
    identical to the compositor's own grid -- verified directly against
    two real December 2025 packages (2026-07-29): transform, CRS, and
    width/height all matched build_target_grid()'s output exactly. That
    means windows can be read straight out of the package array with no
    reprojection step, unlike the old raw-file code path.

    Each entry's "aligned" flag records whether that held for this
    specific package. The caller must refuse to read a package flagged
    aligned=False rather than silently reading pixels at the wrong
    location -- this compositor no longer has a reprojection fallback.
    """
    packages_path = Path(packages_dir) / date

    if not packages_path.exists():
        return []

    stack_paths = sorted(packages_path.glob("*/*_stack.tif"))
    entries: list[dict[str, Any]] = []

    for stack_path in stack_paths:
        with rasterio.open(stack_path) as src:
            if src.crs is None:
                continue

            band_names_tag = src.tags().get("band_names", "")
            band_names = band_names_tag.split(",") if band_names_tag else []

            aligned = src.crs == target_grid["crs"] and src.transform == target_grid["transform"]

            if aligned:
                bounds = tuple(src.bounds)
            else:
                bounds = transform_bounds(src.crs, target_grid["crs"], *src.bounds, densify_pts=21)

        tile = extract_sentinel2_tile_from_name(stack_path.parent.name)

        entries.append(
            {
                "date": date,
                "tile": tile,
                "stack_path": stack_path,
                "bounds": bounds,
                "band_names": band_names,
                "aligned": aligned,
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
    scl_invalid_classes: frozenset[int],
    band_names: list[str],
) -> dict[str, Any]:
    """
    Build one window's worth of the composite: accumulate dates (earliest
    first) until this window's own coverage reaches coverage_threshold or
    candidate_dates is exhausted. Independent per window -- different parts
    of a wide bbox may need different numbers of dates, since clouds are
    spatially local.

    Reads spectral band values directly out of each date's package
    stack(s) for this window (see index_package_stacks_for_date) instead of
    reprojecting individual raw single-band files -- packages are already
    on the compositor's own target grid, so a plain windowed rasterio read
    is all that's needed. Per-pixel clear-sky status comes from each
    package's own SCL band (scl_clear_mask), ANDed with its VALID_DATA_MASK
    band as an extra safety net that catches genuinely missing spectral
    data VALID_DATA_MASK independently.

    Unlike the old code (which filled a pixel from whichever tile in a
    multi-tile date happened to have non-nodata data there, gated only on
    the date-level union clear mask), this gates each tile's contribution
    on that *specific* tile's own clear mask -- a pixel is only filled from
    a tile that is itself clear there. Deliberate correctness refinement,
    only observable on genuine multi-product dates (rare; see docstring of
    index_package_stacks_for_date).
    """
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
        per_tile_clear: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []

        for tile in tiles:
            if not tile["aligned"]:
                raise Sentinel2CompositorError(
                    f"Package {tile['stack_path']} is not aligned to this "
                    "compositor run's target grid (built with a different "
                    "bbox/resolution/target_epsg than this run uses) -- "
                    "refusing to read it directly, since packages are read "
                    "without reprojection. Rebuild the package with matching "
                    "parameters, or exclude this date."
                )

            available = tile["band_names"]
            wanted = list(dict.fromkeys([*band_names, "SCL", "VALID_DATA_MASK"]))
            read_names = [name for name in wanted if name in available]

            if "SCL" not in read_names:
                # Every package in the verified archive carries SCL, but
                # stay defensive rather than assume: skip a tile that
                # doesn't, instead of crashing the whole run on it.
                continue

            indexes = [available.index(name) + 1 for name in read_names]

            with rasterio.open(tile["stack_path"]) as src:
                data = src.read(indexes=indexes, window=window)

            band_arrays = {name: data[i] for i, name in enumerate(read_names)}

            tile_clear = scl_clear_mask(band_arrays["SCL"], invalid_classes=scl_invalid_classes)

            valid_data_mask = band_arrays.get("VALID_DATA_MASK")
            if valid_data_mask is not None:
                tile_clear = tile_clear & (valid_data_mask == 1.0)

            date_clear |= tile_clear
            per_tile_clear.append((tile_clear, band_arrays))

        fill_mask = date_clear & ~composite_valid

        if not fill_mask.any():
            continue

        for output_name in band_names:
            for tile_clear, band_arrays in per_tile_clear:
                band_values = band_arrays.get(output_name)

                if band_values is None:
                    continue

                band_fill_mask = (
                    fill_mask
                    & tile_clear
                    & valid_pixels(band_values)
                    & (arrays[output_name] == NODATA_FLOAT32)
                )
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
    packages_dir: str | Path,
    bbox: list[float],
    grid: dict[str, Any],
    reference_date: str,
    candidate_dates: list[str],
    output_dir: str | Path,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
    max_search_days: int = DEFAULT_MAX_SEARCH_DAYS,
    window_size: int = DEFAULT_WINDOW_SIZE,
    scl_invalid_classes: frozenset[int] = DEFAULT_SCL_INVALID_CLASSES,
    overwrite: bool = False,
    verbose: bool = False,
    gap_days: int = 0,
) -> dict[str, Any]:
    """
    Build one composite timestep (reference_date .. as many candidate_dates
    as needed) by processing the target grid window-by-window, so peak
    memory stays bounded regardless of bbox size. Each window independently
    decides how many dates it needs to reach coverage_threshold.

    Reads exclusively from packages/sentinel-2/**/*_stack.tif (see
    index_package_stacks_for_date) -- does not touch raw single-band
    sentinel2_data/ at all.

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
        date: index_package_stacks_for_date(packages_dir=packages_dir, date=date, target_grid=grid)
        for date in candidate_dates
    }

    if verbose:
        for date, entries in date_tile_index.items():
            print(f"    {date}: {len(entries)} local package(s) found", flush=True)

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
                scl_invalid_classes=scl_invalid_classes,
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
            scl_invalid_classes=",".join(str(c) for c in sorted(scl_invalid_classes)),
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
        "scl_invalid_classes": sorted(scl_invalid_classes),
        "gap_days": gap_days,
        "band_names": band_names,
        "notes": [
            "Reads exclusively from packages/sentinel-2/**/*_stack.tif "
            "(packaged, pre-aligned 16-band + VALID_DATA_MASK stacks) -- "
            "no raw single-band sentinel2_data/ files are read.",
            "Validity signal: SCL (Scene Classification Layer), the "
            "package's own per-pixel classification, ANDed with the "
            "package's VALID_DATA_MASK as an extra safety net. This "
            "replaced MSK_CLDPRB + MSK_CLASSI (2026-07-29) because "
            "packages don't carry those two bands, and VALID_DATA_MASK "
            "alone was verified to stay ~100% even under near-total cloud "
            "cover (it only flags true nodata gaps, not cloud "
            "contamination) -- see PROJECT_LOG for the real per-date SCL "
            "distributions and coverage-achieved numbers this was checked "
            "against, including a December 2025 date at ~95% cloud cover.",
            f"scl_invalid_classes (excluded from 'clear'): {sorted(scl_invalid_classes)}.",
            "MSK_QUALIT (per-band technical/sensor defect flags) is not "
            "available in packages at all and cannot be wired in without "
            "re-packaging from the raw archive.",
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
    packages_dir: str | Path,
    bbox: list[float],
    output_dir: str | Path,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
    max_search_days: int = DEFAULT_MAX_SEARCH_DAYS,
    target_resolution_m: float = 10.0,
    target_epsg: int | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    scl_invalid_classes: frozenset[int] = DEFAULT_SCL_INVALID_CLASSES,
    overwrite: bool = False,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """
    March through every locally-available Sentinel-2 package date, building
    back-to-back, non-overlapping composites until the date range is
    exhausted.
    """
    grid = build_target_grid(bbox=bbox, resolution_m=target_resolution_m, target_epsg=target_epsg)

    results: list[dict[str, Any]] = []
    remaining_dates = available_l2a_dates(packages_dir=packages_dir, start_date="1900-01-01")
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
            packages_dir=packages_dir,
            bbox=bbox,
            grid=grid,
            reference_date=reference_date,
            candidate_dates=candidate_dates,
            output_dir=output_dir,
            coverage_threshold=coverage_threshold,
            max_search_days=max_search_days,
            window_size=window_size,
            scl_invalid_classes=scl_invalid_classes,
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
        description="Build cloud-aware, memory-bounded multi-date Sentinel-2 composites from packages/sentinel-2/."
    )

    parser.add_argument(
        "--packages-dir",
        default="output/packages/sentinel-2",
        help="Root folder holding <date>/<product>/*_stack.tif packages (sentinel2_packager.py output).",
    )
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    parser.add_argument("--output-dir", default="output/packages")
    parser.add_argument("--coverage-threshold", type=float, default=DEFAULT_COVERAGE_THRESHOLD)
    parser.add_argument("--max-search-days", type=int, default=DEFAULT_MAX_SEARCH_DAYS)
    parser.add_argument("--target-resolution", type=float, default=10.0)
    parser.add_argument("--target-epsg", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--scl-invalid-classes",
        nargs="*",
        type=int,
        default=None,
        help=(
            "SCL class values excluded from 'clear' (see module docstring). "
            f"Default: {sorted(DEFAULT_SCL_INVALID_CLASSES)} (no data, "
            "saturated/defective, cloud shadow, cloud medium/high "
            "probability, thin cirrus)."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Show per-window progress bars.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    scl_invalid_classes = (
        frozenset(args.scl_invalid_classes) if args.scl_invalid_classes is not None else DEFAULT_SCL_INVALID_CLASSES
    )

    results = build_all_sentinel2_composites(
        packages_dir=args.packages_dir,
        bbox=args.bbox,
        output_dir=args.output_dir,
        coverage_threshold=args.coverage_threshold,
        max_search_days=args.max_search_days,
        target_resolution_m=args.target_resolution,
        target_epsg=args.target_epsg,
        window_size=args.window_size,
        scl_invalid_classes=scl_invalid_classes,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )

    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
