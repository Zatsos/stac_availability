"""
Glob across many packaged/composited GeoTIFFs and report band count +
nonzero/valid-pixel count per file. This is the batch check that confirmed
the empty-package bug was systemic (every file in a run was empty), not a
one-off. Cheap early-warning check before doing anything more detailed.

Notebook use: edit GLOB_PATTERN below and run the cell.
"""

import glob
from pathlib import Path

import numpy as np
import rasterio

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../composites" one
# directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config ---------------------------------------------------------------
GLOB_PATTERN = str(WORK_ROOT / "composites" / "sentinel-2-composite" / "**" / "*.tif")
MAX_FILES = 20  # None = check everything matched
# ---------------------------------------------------------------------------


def spot_check(pattern: str, max_files: int | None = None) -> None:
    paths = sorted(glob.glob(pattern, recursive=True))

    if max_files is not None:
        paths = paths[:max_files]

    print(f"checking {len(paths)} file(s)\n")

    for path in paths:
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata = src.nodata
            valid_count = int((data != nodata).sum()) if nodata is not None else data.size
            total = data.size
            flag = "EMPTY" if valid_count == 0 else "ok"

            print(
                f"[{flag}] {path.split('/')[-1]}"
                f" | bands={src.count}"
                f" | band1 valid={valid_count}/{total} ({100 * valid_count / total:.1f}%)"
            )


if __name__ == "__main__":
    spot_check(GLOB_PATTERN, MAX_FILES)
