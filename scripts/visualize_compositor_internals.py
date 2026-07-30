"""
Build 3 fresh composites over a December 2025 window (deliberately chosen
for high cloud probability) and visualize, side by side, what actually
feeds the compositor's cloud-validity decision versus what ends up in the
final composite output.

Rows:
  RGB              -- true-color composite result (B04/B03/B02).
  SCL (ref date)    -- Scene Classification Layer for the composite's
                      reference date, read straight from that date's
                      package. This IS the compositor's validity signal
                      now (see PROJECT_LOG 2026-07-29) -- packages don't
                      carry MSK_CLDPRB/MSK_CLASSI, so there is nothing
                      left to show "instead of" SCL; this replaces the
                      old MSK_CLDPRB + MSK_CLASSI rows entirely.
  CLEAR_MASK        -- the actual per-pixel usable/not-usable decision
                      for the reference date, i.e.
                      stac.sentinel2_compositor.scl_clear_mask() applied
                      to the row above -- the real thing the compositor
                      computes, not just the raw input to it.
  VALID_DATA_MASK   -- from the reference date's own package (1 = at
                      least one continuous spectral band had real data
                      at that pixel). Combined with CLEAR_MASK inside the
                      compositor as an extra safety net; shown separately
                      here to make that combination visible.
  AGE_DAYS          -- per-pixel, from the composite's own output bands.
  GAP_DAYS          -- per-composite constant, from the composite's own
                      output bands.

Builds into a throwaway output dir -- does not touch or overwrite the
real archive. Reads exclusively from packages/sentinel-2/ (no raw
sentinel2_data/ access at all, following the 2026-07-29 compositor
refactor) -- makes no network calls.

Notebook use: edit CONFIG below and run the cell.
"""

import sys
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Patch

from stac.sentinel2_compositor import (
    DEFAULT_SCL_INVALID_CLASSES,
    available_l2a_dates,
    build_one_composite,
    build_target_grid,
    index_package_stacks_for_date,
    scl_clear_mask,
)
from stac.sentinel2_packager import SENTINEL2_COMBINED_BAND_SOURCES

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT.parent

# --- config -------------------------------------------------------------
BBOX = [25.029173, 35.320763, 25.086894, 35.34632]
OUTPUT_DIR = str(REPO_ROOT / "output" / "composite_experiment")
PACKAGES_DIR = str(WORK_ROOT / "packages" / "sentinel-2")
START_DATE = "2025-12-01"
NUM_COMPOSITES = 3
MAX_SEARCH_DAYS = 7
COVERAGE_THRESHOLD = 0.90
SCL_INVALID_CLASSES = DEFAULT_SCL_INVALID_CLASSES
OUTPUT_PNG = str(REPO_ROOT / "output" / "composite_experiment" / "december_masks_grid.png")

NODATA = -9999.0
BAND_NAMES = [spec["output_name"] for spec in SENTINEL2_COMBINED_BAND_SOURCES] + ["AGE_DAYS", "GAP_DAYS"]
# ------------------------------------------------------------------------


def parse_args() -> "argparse.Namespace":
    """
    CLI overrides for the CONFIG block above. Every flag is optional --
    running with no arguments at all uses the CONFIG defaults exactly as
    before (notebook-paste-friendly). This exists purely so `--help` can
    document what's tunable without needing to open the file.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Build a small run of fresh Sentinel-2 composites and render a "
            "grid comparing the true-color result against the raw SCL band "
            "and derived clear-mask that feed the cloud-validity decision, "
            "the VALID_DATA_MASK safety net, and AGE_DAYS/GAP_DAYS. Reads "
            "exclusively from packages/sentinel-2/ -- makes no network "
            "calls and does not touch raw sentinel2_data/."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--bbox", nargs=4, type=float, default=BBOX,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Bounding box in EPSG:4326, same order as stac.cli's --bbox.",
    )
    parser.add_argument(
        "--output-dir", default=OUTPUT_DIR,
        help="Where to write the freshly-built composite GeoTIFFs (throwaway, safe to delete).",
    )
    parser.add_argument(
        "--packages-dir", default=PACKAGES_DIR,
        help="Root folder holding sentinel-2/<date>/<product>/*_stack.tif packages.",
    )
    parser.add_argument(
        "--start-date", default=START_DATE,
        help="YYYY-MM-DD. The compositor marches forward from the first locally-available package date on/after this.",
    )
    parser.add_argument(
        "--num-composites", type=int, default=NUM_COMPOSITES,
        help="How many composites to build (= number of grid columns).",
    )
    parser.add_argument(
        "--max-search-days", type=int, default=MAX_SEARCH_DAYS,
        help="Each composite accumulates candidate dates up to this many days after its reference date.",
    )
    parser.add_argument(
        "--coverage-threshold", type=float, default=COVERAGE_THRESHOLD,
        help="Fraction (0-1) of cloud-free coverage a composite stops accumulating dates at.",
    )
    parser.add_argument(
        "--scl-invalid-classes", nargs="*", type=int, default=sorted(SCL_INVALID_CLASSES),
        help="SCL class values excluded from 'clear' (see stac.sentinel2_compositor module docstring).",
    )
    parser.add_argument(
        "--output-png", default=OUTPUT_PNG,
        help="Path to save the resulting grid image to.",
    )

    return parser.parse_args()


def apply_cli_overrides(args: "argparse.Namespace") -> None:
    global BBOX, OUTPUT_DIR, PACKAGES_DIR, START_DATE
    global NUM_COMPOSITES, MAX_SEARCH_DAYS, COVERAGE_THRESHOLD, SCL_INVALID_CLASSES, OUTPUT_PNG

    BBOX = args.bbox
    OUTPUT_DIR = args.output_dir
    PACKAGES_DIR = args.packages_dir
    START_DATE = args.start_date
    NUM_COMPOSITES = args.num_composites
    MAX_SEARCH_DAYS = args.max_search_days
    COVERAGE_THRESHOLD = args.coverage_threshold
    SCL_INVALID_CLASSES = frozenset(args.scl_invalid_classes)
    OUTPUT_PNG = args.output_png


def parse_date(s: str) -> date_cls:
    return date_cls.fromisoformat(s)


def run_experiment_composites():
    grid = build_target_grid(bbox=BBOX, resolution_m=10.0)
    remaining_dates = available_l2a_dates(packages_dir=PACKAGES_DIR, start_date=START_DATE)

    results = []
    previous_reference_date = None

    while remaining_dates and len(results) < NUM_COMPOSITES:
        reference_date = remaining_dates[0]
        cutoff = parse_date(reference_date) + timedelta(days=MAX_SEARCH_DAYS)
        candidate_dates = [d for d in remaining_dates if parse_date(d) <= cutoff]

        gap_days = (
            (parse_date(reference_date) - parse_date(previous_reference_date)).days
            if previous_reference_date is not None
            else 0
        )

        result = build_one_composite(
            packages_dir=PACKAGES_DIR,
            bbox=BBOX,
            grid=grid,
            reference_date=reference_date,
            candidate_dates=candidate_dates,
            output_dir=OUTPUT_DIR,
            coverage_threshold=COVERAGE_THRESHOLD,
            max_search_days=MAX_SEARCH_DAYS,
            scl_invalid_classes=SCL_INVALID_CLASSES,
            overwrite=True,
            verbose=True,
            gap_days=gap_days,
        )
        previous_reference_date = reference_date
        results.append(result)

        last_date_used = result.get("last_date_used", reference_date)
        remaining_dates = [d for d in remaining_dates if parse_date(d) > parse_date(last_date_used)]

    return grid, results


def percentile_stretch_rgb(bands: list[np.ndarray]) -> np.ndarray:
    out = np.zeros((*bands[0].shape, 3), dtype=np.float32)
    for i, band in enumerate(bands):
        valid = band != NODATA
        if not valid.any():
            continue
        lo, hi = np.percentile(band[valid], [2, 98])
        if hi <= lo:
            hi = lo + 1e-6
        out[..., i] = np.clip((band - lo) / (hi - lo), 0, 1)
    return out


def load_composite_bands(tif_path: str) -> dict[str, np.ndarray]:
    with rasterio.open(tif_path) as src:
        return {name: src.read(i + 1) for i, name in enumerate(BAND_NAMES)}


def load_reference_date_signal(reference_date: str, grid: dict) -> dict[str, np.ndarray] | None:
    """
    Open the reference date's own package(s) directly and pull out exactly
    what the compositor itself reads for its validity decision: SCL (plus
    the derived clear mask) and VALID_DATA_MASK. Uses the first package
    found for the date -- on a genuine multi-product date this is only one
    of possibly several tiles, same simplification the old raw-file
    version of this script made (it also only looked at tiles[0]).
    """
    entries = index_package_stacks_for_date(packages_dir=PACKAGES_DIR, date=reference_date, target_grid=grid)
    if not entries:
        return None

    entry = entries[0]

    with rasterio.open(entry["stack_path"]) as src:
        available = entry["band_names"]
        scl = src.read(available.index("SCL") + 1)
        valid_data_mask = (
            src.read(available.index("VALID_DATA_MASK") + 1) if "VALID_DATA_MASK" in available else None
        )

    clear = scl_clear_mask(scl, invalid_classes=SCL_INVALID_CLASSES)

    return {"scl": scl, "clear_mask": clear, "valid_data_mask": valid_data_mask}


# Official ESA Sentinel-2 L2A Scene Classification Layer classes.
SCL_LABELS = {
    0: "no data", 1: "saturated/defective", 2: "dark area", 3: "cloud shadow",
    4: "vegetation", 5: "not vegetated", 6: "water", 7: "unclassified",
    8: "cloud (medium prob.)", 9: "cloud (high prob.)", 10: "thin cirrus", 11: "snow/ice",
}
SCL_CMAP = plt.get_cmap("tab20")

CLEAR_LABELS = {0: "not usable (cloud/shadow/defect/nodata)", 1: "usable clear observation"}
CLEAR_CMAP = plt.get_cmap("RdYlGn")

VALID_LABELS = {0: "no data at all", 1: "at least one band has data"}
VALID_CMAP = plt.get_cmap("gray")


def add_categorical_legend(ax, labels: dict, cmap, vmax: int) -> None:
    handles = [
        Patch(facecolor=cmap(value / vmax if vmax else 0), label=f"{value} = {label}")
        for value, label in labels.items()
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)


def main() -> None:
    grid, results = run_experiment_composites()

    print(f"Built {len(results)} composite(s):")
    for r in results:
        print(
            f"  reference_date={r.get('reference_date')} "
            f"last_date_used={r.get('last_date_used')} "
            f"coverage_achieved={r.get('coverage_achieved'):.3f} "
            f"gap_days={r.get('gap_days')}"
        )

    row_labels = ["RGB", "SCL (ref date)", "CLEAR_MASK (ref date)", "VALID_DATA_MASK (ref date)", "AGE_DAYS", "GAP_DAYS"]
    n_cols = len(results)
    fig, axes = plt.subplots(len(row_labels), n_cols, figsize=(5.6 * n_cols, 3.0 * len(row_labels)))

    age_im = gap_im = None

    for col, result in enumerate(results):
        ref_date = result["reference_date"]
        composite_bands = load_composite_bands(result["output_tif"])
        ref_signal = load_reference_date_signal(ref_date, grid)

        rgb = percentile_stretch_rgb([composite_bands["B04"], composite_bands["B03"], composite_bands["B02"]])
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(
            f"{ref_date} -> {result['last_date_used']}\ncoverage={result['coverage_achieved']:.0%}"
        )

        if ref_signal is not None:
            axes[1, col].imshow(ref_signal["scl"], cmap=SCL_CMAP, vmin=0, vmax=19)
            clear_frac = float(ref_signal["clear_mask"].mean())
            axes[2, col].imshow(ref_signal["clear_mask"].astype(np.float32), cmap=CLEAR_CMAP, vmin=0, vmax=1)
            axes[2, col].set_title(f"CLEAR_MASK ({ref_date})\n{clear_frac:.2%} usable")

            if ref_signal["valid_data_mask"] is not None:
                vdm = ref_signal["valid_data_mask"]
                axes[3, col].imshow(vdm, cmap=VALID_CMAP, vmin=0, vmax=1)
                axes[3, col].set_title(f"VALID_DATA_MASK ({ref_date})\n{vdm.mean():.3%} flagged valid")
            else:
                axes[3, col].set_title(f"VALID_DATA_MASK ({ref_date})\nnot in package")
        else:
            axes[1, col].set_title(f"SCL ({ref_date})\nno package found")
            axes[2, col].set_title(f"CLEAR_MASK ({ref_date})\nno package found")
            axes[3, col].set_title(f"VALID_DATA_MASK ({ref_date})\nno package found")

        axes[1, col].set_title(f"SCL ({ref_date})")

        age = composite_bands["AGE_DAYS"]
        age_im = axes[4, col].imshow(np.where(age == NODATA, np.nan, age), cmap="magma", vmin=0, vmax=MAX_SEARCH_DAYS)
        axes[4, col].set_title("AGE_DAYS")

        gap = composite_bands["GAP_DAYS"]
        gap_valid = gap[gap != NODATA]
        mean_gap = float(gap_valid.mean()) if gap_valid.size else float("nan")
        gap_im = axes[5, col].imshow(np.where(gap == NODATA, np.nan, gap), cmap="cool", vmin=0, vmax=MAX_SEARCH_DAYS)
        axes[5, col].set_title(f"GAP_DAYS (constant = {mean_gap:.0f})")

    # Legends/colorbars once per row, to the right of the last column.
    add_categorical_legend(axes[1, -1], SCL_LABELS, SCL_CMAP, vmax=19)
    add_categorical_legend(axes[2, -1], CLEAR_LABELS, CLEAR_CMAP, vmax=1)
    add_categorical_legend(axes[3, -1], VALID_LABELS, VALID_CMAP, vmax=1)
    if age_im is not None:
        fig.colorbar(age_im, ax=axes[4, :].tolist(), fraction=0.025, pad=0.02, label="days after reference date")
    if gap_im is not None:
        fig.colorbar(gap_im, ax=axes[5, :].tolist(), fraction=0.025, pad=0.02, label="days since previous composite")

    for row in range(len(row_labels)):
        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(row_labels[row], fontsize=11)

    fig.suptitle(
        f"Compositor internals (SCL-based, packages-only), starting {START_DATE} "
        f"(max_search_days={MAX_SEARCH_DAYS}, coverage_threshold={COVERAGE_THRESHOLD:.0%})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 0.88, 0.97))

    Path(OUTPUT_PNG).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=110, bbox_inches="tight")
    print(f"saved {OUTPUT_PNG}")


if __name__ == "__main__":
    apply_cli_overrides(parse_args())
    main()
