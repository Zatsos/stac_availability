"""
Scan all clipped Sentinel-2 GeoTIFFs and check for missing/degenerate
georeferencing (no CRS, or an identity transform). Cheap: only reads
file headers, not pixel data. Safe to run alongside an in-progress
download (read-only).

Written after seeing a live `NotGeoreferencedWarning` from
rasterio.mask() mid-download (2026-07-27) -- scanning the archive found
zero actually-affected files, suggesting the warning is a cosmetic
rasterio/GDAL internal-implementation quirk rather than real data
corruption. Re-run this after any future download batch to confirm that
still holds.
"""

from pathlib import Path

import rasterio
from rasterio.transform import Affine

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config -------------------------------------------------------------
ROOT = WORK_ROOT / "sentinel2_data"
# ------------------------------------------------------------------------


def main() -> None:
    total = 0
    bad = []
    band_pattern_counts = {}

    for tif in ROOT.rglob("*_clipped.tif"):
        total += 1
        try:
            with rasterio.open(tif) as src:
                crs_ok = src.crs is not None
                transform_ok = src.transform is not None and src.transform != Affine.identity()

                if not crs_ok or not transform_ok:
                    bad.append((str(tif), crs_ok, transform_ok))
                    stem = tif.stem.upper()
                    key = "_".join(stem.split("_")[:2]) if "MSK" in stem else stem.split("_")[0]
                    band_pattern_counts[key] = band_pattern_counts.get(key, 0) + 1
        except Exception as exc:
            bad.append((str(tif), "ERROR", str(exc)))

    print(f"scanned: {total}")
    print(f"bad: {len(bad)}")
    print("bad by band pattern:", band_pattern_counts)
    for row in bad[:20]:
        print(row)


if __name__ == "__main__":
    main()
