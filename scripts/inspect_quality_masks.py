"""
Open the Sentinel-2 QI_DATA quality rasters (MSK_QUALIT_*, MSK_CLASSI_*,
MSK_CLDPRB_*, MSK_SNWPRB_*, MSK_DETFOO_*) for a given product folder and
print band count, dtype, and per-band unique values/min/max. This is the
check that grounded the compositor's cloud-signal design (MSK_CLDPRB +
MSK_CLASSI instead of SCL) -- run it against a new product folder any time
you want to confirm what these files actually contain before trusting an
assumption about them.

Notebook use: edit PRODUCT_DIR below and run the cell.
"""

from pathlib import Path

import numpy as np
import rasterio

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config ---------------------------------------------------------------
PRODUCT_DIR = str(WORK_ROOT / "sentinel2_data" / "sentinel-2-l2a" / "2025-06-05" / "S2_T35SLV_L2A_00" / "GRANULE" / "L2A_T35SLV" / "QI_DATA")
FILES_TO_CHECK = [
    "MSK_QUALIT_B04_clipped.tif",
    "MSK_CLASSI_B00_clipped.tif",
    "MSK_CLDPRB_20m_clipped.tif",
    "MSK_CLDPRB_60m_clipped.tif",
    "MSK_SNWPRB_20m_clipped.tif",
    "MSK_DETFOO_B04_clipped.tif",
]
# ---------------------------------------------------------------------------


def inspect_quality_mask(path: Path) -> None:
    if not path.exists():
        print(f"--- {path.name} --- NOT FOUND")
        return

    try:
        with rasterio.open(path) as src:
            data = src.read()
            print(f"--- {path.name} ---")
            print(f"  bands: {src.count}  dtype: {src.dtypes}  shape: {data.shape}")
            print(f"  crs: {src.crs}  res: {src.res}")

            for band_index in range(src.count):
                band_data = data[band_index]
                unique_values, counts = np.unique(band_data, return_counts=True)
                print(
                    f"  band {band_index + 1}: min/max = "
                    f"{band_data.min()}/{band_data.max()}, "
                    f"unique values (up to 20) = {unique_values[:20]}"
                )
    except Exception as exc:
        print(f"--- {path.name} --- FAILED: {exc}")


if __name__ == "__main__":
    base = Path(PRODUCT_DIR)

    for filename in FILES_TO_CHECK:
        inspect_quality_mask(base / filename)
