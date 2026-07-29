"""
Open a packaged/composited multi-band GeoTIFF and print everything about it:
band count, dtype, CRS, transform, nodata, bounds, tags, and per-band unique
values/min/max. This is the check that first revealed the empty-package bug
(every band was 100% nodata) -- run it any time you want to sanity-check a
stack actually has real data before trusting it.

Notebook use: edit STACK_PATH below and run the cell.
"""

from pathlib import Path

import numpy as np
import rasterio

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../composites" one
# directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config ---------------------------------------------------------------
STACK_PATH = str(WORK_ROOT / "composites" / "sentinel-2-composite" / "2025-06-05" / "S2_COMPOSITE_20250605_10m_fd8dd4e2bc.tif")
# ---------------------------------------------------------------------------


def inspect_stack(path: str | Path) -> None:
    path = Path(path)

    with rasterio.open(path) as src:
        print(f"file: {path}")
        print(f"driver: {src.driver}")
        print(f"bands: {src.count}")
        print(f"dtype: {src.dtypes}")
        print(f"width x height: {src.width} x {src.height}")
        print(f"crs: {src.crs}")
        print(f"transform: {src.transform}")
        print(f"nodata: {src.nodata}")
        print(f"bounds: {src.bounds}")
        print(f"tags: {src.tags()}")

        for band_index in range(1, src.count + 1):
            description = src.descriptions[band_index - 1]
            data = src.read(band_index)
            valid = data[data != src.nodata] if src.nodata is not None else data

            print(f"\nband {band_index} ({description}):")
            print(f"  shape: {data.shape}, dtype: {data.dtype}")
            print(f"  min/max (all pixels): {data.min()} / {data.max()}")

            if valid.size:
                unique_sample = np.unique(valid)
                print(f"  valid pixel count: {valid.size} / {data.size}")
                print(f"  valid min/max: {valid.min()} / {valid.max()}")
                if unique_sample.size <= 20:
                    print(f"  unique values: {unique_sample}")
            else:
                print("  WARNING: no valid (non-nodata) pixels at all")


if __name__ == "__main__":
    inspect_stack(STACK_PATH)
