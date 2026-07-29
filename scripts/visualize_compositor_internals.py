"""
Build 3 fresh composites over a December 2025 window (deliberately chosen
for high cloud probability) and visualize, side by side, what actually
feeds the compositor's cloud-validity decision versus what ends up in the
final composite output.

Rows:
  RGB              -- true-color composite result (B04/B03/B02).
  MSK_CLDPRB       -- raw cloud-probability mask for the composite's
                      reference date (0-100%). Part of the real validity
                      decision.
  MSK_CLASSI       -- raw classification mask for the reference date,
                      collapsed to one categorical image (0=clear,
                      1=opaque cloud, 2=cirrus, 3=snow/ice). The other
                      half of the real validity decision.
  SCL              -- Scene Classification Layer, pulled from the
                      composite's own output bands. NOT used for the
                      validity decision (see PROJECT_LOG) -- shown here
                      only because it's a real output band, for contrast
                      with MSK_CLASSI above.
  VALID_DATA_MASK  -- from the packager's per-date package for the
                      reference date (1 = at least one continuous band
                      had real data at that pixel).
  AGE_DAYS         -- per-pixel, from the composite's own output bands.
  GAP_DAYS         -- per-composite constant, from the composite's own
                      output bands.

Builds into a throwaway output dir -- does not touch or overwrite the
real archive. Uses max_search_days=7 (a live preview of the pending
compositor change discussed 2026-07-28) but keeps the *current* 90%
coverage_threshold -- that half of the change is deliberately not applied
yet, pending separate confirmation.

Notebook use: edit CONFIG below and run the cell.
"""

import glob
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
    CLASSI_CIRRUS_BAND,
    CLASSI_OPAQUE_CLOUDS_BAND,
    CLASSI_SNOW_ICE_BAND,
    available_l2a_dates,
    build_one_composite,
    build_target_grid,
    index_l2a_tiles_for_date,
    reproject_mask_band_to_grid,
)
from stac.sentinel2_packager import SENTINEL2_COMBINED_BAND_SOURCES, first_band_file

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT.parent

# --- config -------------------------------------------------------------
INPUT_DIR = str(WORK_ROOT / "sentinel2_data")
BBOX = [25.029173, 35.320763, 25.086894, 35.34632]
OUTPUT_DIR = str(REPO_ROOT / "output" / "composite_experiment")
PACKAGES_DIR = str(WORK_ROOT / "packages" / "sentinel-2")
START_DATE = "2025-12-01"
NUM_COMPOSITES = 3
MAX_SEARCH_DAYS = 7
COVERAGE_THRESHOLD = 0.90
CLOUD_PROB_THRESHOLD = 20.0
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
            "grid comparing the true-color result against the raw masks "
            "that feed the cloud-validity decision (MSK_CLDPRB, "
            "MSK_CLASSI), the SCL band, VALID_DATA_MASK, and AGE_DAYS/"
            "GAP_DAYS. Reads already-downloaded local data only -- makes "
            "no network calls."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input-dir", default=INPUT_DIR,
        help="Root folder holding sentinel-2-l2a/ and sentinel-2-l1c/ date subfolders.",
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
        help="Root folder holding sentinel-2/<date>/<product>/*_stack.tif packages (for VALID_DATA_MASK).",
    )
    parser.add_argument(
        "--start-date", default=START_DATE,
        help="YYYY-MM-DD. The compositor marches forward from the first locally-available L2A date on/after this.",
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
        "--cloud-prob-threshold", type=float, default=CLOUD_PROB_THRESHOLD,
        help="MSK_CLDPRB percentage (0-100) above which a pixel is treated as cloud-covered.",
    )
    parser.add_argument(
        "--output-png", default=OUTPUT_PNG,
        help="Path to save the resulting grid image to.",
    )

    return parser.parse_args()


def apply_cli_overrides(args: "argparse.Namespace") -> None:
    global INPUT_DIR, BBOX, OUTPUT_DIR, PACKAGES_DIR, START_DATE
    global NUM_COMPOSITES, MAX_SEARCH_DAYS, COVERAGE_THRESHOLD, CLOUD_PROB_THRESHOLD, OUTPUT_PNG

    INPUT_DIR = args.input_dir
    BBOX = args.bbox
    OUTPUT_DIR = args.output_dir
    PACKAGES_DIR = args.packages_dir
    START_DATE = args.start_date
    NUM_COMPOSITES = args.num_composites
    MAX_SEARCH_DAYS = args.max_search_days
    COVERAGE_THRESHOLD = args.coverage_threshold
    CLOUD_PROB_THRESHOLD = args.cloud_prob_threshold
    OUTPUT_PNG = args.output_png


def parse_date(s: str) -> date_cls:
    return date_cls.fromisoformat(s)


def run_experiment_composites():
    grid = build_target_grid(bbox=BBOX, resolution_m=10.0)
    remaining_dates = available_l2a_dates(input_dir=INPUT_DIR, start_date=START_DATE)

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
            input_dir=INPUT_DIR,
            bbox=BBOX,
            grid=grid,
            reference_date=reference_date,
            candidate_dates=candidate_dates,
            output_dir=OUTPUT_DIR,
            coverage_threshold=COVERAGE_THRESHOLD,
            max_search_days=MAX_SEARCH_DAYS,
            cloud_prob_threshold=CLOUD_PROB_THRESHOLD,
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


def load_reference_date_masks(reference_date: str, grid: dict) -> dict[str, np.ndarray] | None:
    tiles = index_l2a_tiles_for_date(input_dir=INPUT_DIR, date=reference_date, target_crs=grid["crs"])
    if not tiles:
        return None

    tile = tiles[0]
    mini_grid = {
        "height": grid["height"],
        "width": grid["width"],
        "transform": grid["transform"],
        "crs": grid["crs"],
    }

    cldprb = reproject_mask_band_to_grid(tile["cldprb_file"], 1, mini_grid)

    classi_file = first_band_file(tile["l2a_product_dir"], "MSK_CLASSI_B00")
    if classi_file is None:
        return {"cldprb": cldprb, "classi": None}

    opaque = reproject_mask_band_to_grid(classi_file, CLASSI_OPAQUE_CLOUDS_BAND, mini_grid)
    cirrus = reproject_mask_band_to_grid(classi_file, CLASSI_CIRRUS_BAND, mini_grid)
    snow = reproject_mask_band_to_grid(classi_file, CLASSI_SNOW_ICE_BAND, mini_grid)

    classi_categorical = np.zeros_like(opaque)
    classi_categorical[opaque == 1] = 1
    classi_categorical[(cirrus == 1) & (classi_categorical == 0)] = 2
    classi_categorical[(snow == 1) & (classi_categorical == 0)] = 3

    return {"cldprb": cldprb, "classi": classi_categorical}


def find_valid_data_mask(reference_date: str) -> np.ndarray | None:
    matches = glob.glob(f"{PACKAGES_DIR}/{reference_date}/*/*_stack.tif")
    if not matches:
        return None

    with rasterio.open(matches[0]) as src:
        tag = src.tags().get("band_names", "")
        band_names = tag.split(",") if tag else []
        if "VALID_DATA_MASK" not in band_names:
            return None
        return src.read(band_names.index("VALID_DATA_MASK") + 1)


CLASSI_LABELS = {0: "clear", 1: "opaque cloud", 2: "cirrus", 3: "snow/ice"}
CLASSI_CMAP = plt.get_cmap("tab10")

# Official ESA Sentinel-2 L2A Scene Classification Layer classes.
SCL_LABELS = {
    0: "no data", 1: "saturated/defective", 2: "dark area", 3: "cloud shadow",
    4: "vegetation", 5: "not vegetated", 6: "water", 7: "unclassified",
    8: "cloud (medium prob.)", 9: "cloud (high prob.)", 10: "thin cirrus", 11: "snow/ice",
}
SCL_CMAP = plt.get_cmap("tab20")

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

    row_labels = ["RGB", "MSK_CLDPRB", "MSK_CLASSI", "SCL", "VALID_DATA_MASK", "AGE_DAYS", "GAP_DAYS"]
    n_cols = len(results)
    fig, axes = plt.subplots(len(row_labels), n_cols, figsize=(5.6 * n_cols, 3.0 * len(row_labels)))

    cldprb_im = age_im = gap_im = None

    for col, result in enumerate(results):
        ref_date = result["reference_date"]
        composite_bands = load_composite_bands(result["output_tif"])
        ref_masks = load_reference_date_masks(ref_date, grid)
        valid_mask = find_valid_data_mask(ref_date)

        rgb = percentile_stretch_rgb([composite_bands["B04"], composite_bands["B03"], composite_bands["B02"]])
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(
            f"{ref_date} -> {result['last_date_used']}\ncoverage={result['coverage_achieved']:.0%}"
        )

        if ref_masks is not None:
            cldprb_im = axes[1, col].imshow(ref_masks["cldprb"], cmap="viridis", vmin=0, vmax=100)
            if ref_masks["classi"] is not None:
                axes[2, col].imshow(ref_masks["classi"], cmap=CLASSI_CMAP, vmin=0, vmax=9)
        axes[1, col].set_title(f"MSK_CLDPRB ({ref_date})")
        axes[2, col].set_title(f"MSK_CLASSI ({ref_date})")

        axes[3, col].imshow(composite_bands["SCL"], cmap=SCL_CMAP, vmin=0, vmax=19)
        axes[3, col].set_title("SCL (composite output)")

        if valid_mask is not None:
            axes[4, col].imshow(valid_mask, cmap=VALID_CMAP, vmin=0, vmax=1)
            valid_frac = float(valid_mask.mean())
            axes[4, col].set_title(f"VALID_DATA_MASK ({ref_date})\n{valid_frac:.3%} flagged valid")
        else:
            axes[4, col].set_title(f"VALID_DATA_MASK ({ref_date})\nno package found")

        age = composite_bands["AGE_DAYS"]
        age_im = axes[5, col].imshow(np.where(age == NODATA, np.nan, age), cmap="magma", vmin=0, vmax=MAX_SEARCH_DAYS)
        axes[5, col].set_title("AGE_DAYS")

        gap = composite_bands["GAP_DAYS"]
        gap_valid = gap[gap != NODATA]
        mean_gap = float(gap_valid.mean()) if gap_valid.size else float("nan")
        gap_im = axes[6, col].imshow(np.where(gap == NODATA, np.nan, gap), cmap="cool", vmin=0, vmax=MAX_SEARCH_DAYS)
        axes[6, col].set_title(f"GAP_DAYS (constant = {mean_gap:.0f})")

    # Legends/colorbars once per row, to the right of the last column.
    if cldprb_im is not None:
        fig.colorbar(cldprb_im, ax=axes[1, :].tolist(), fraction=0.025, pad=0.02, label="cloud probability (%)")
    add_categorical_legend(axes[2, -1], CLASSI_LABELS, CLASSI_CMAP, vmax=9)
    add_categorical_legend(axes[3, -1], SCL_LABELS, SCL_CMAP, vmax=19)
    add_categorical_legend(axes[4, -1], VALID_LABELS, VALID_CMAP, vmax=1)
    if age_im is not None:
        fig.colorbar(age_im, ax=axes[5, :].tolist(), fraction=0.025, pad=0.02, label="days after reference date")
    if gap_im is not None:
        fig.colorbar(gap_im, ax=axes[6, :].tolist(), fraction=0.025, pad=0.02, label="days since previous composite")

    for row in range(len(row_labels)):
        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(row_labels[row], fontsize=11)

    fig.suptitle(
        f"Compositor internals, starting {START_DATE} (max_search_days={MAX_SEARCH_DAYS}, "
        f"coverage_threshold={COVERAGE_THRESHOLD:.0%})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 0.88, 0.97))

    Path(OUTPUT_PNG).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=110, bbox_inches="tight")
    print(f"saved {OUTPUT_PNG}")


if __name__ == "__main__":
    apply_cli_overrides(parse_args())
    main()
