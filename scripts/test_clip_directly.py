"""
Call clip_geotiff_to_bbox directly on one real file, outside the full
download/convert/clip pipeline. This is the isolation test that proved the
clip function itself was fine when the stale-path bug made it look like
clipping was broken -- the bug was in orchestration (which file path got
passed in), not in this function. Useful any time clipping looks wrong and
you want to rule the clip logic itself in or out.

Notebook use: edit INPUT_PATH / BBOX below and run the cell. Writes a real
output file (OVERWRITE=True, DELETE_SOURCE=False by default so nothing of
yours gets destroyed by a test run).
"""

import sys
from pathlib import Path

# Make the repo root importable when run as `python scripts/test_clip_directly.py`
# (Python only puts the script's own directory on sys.path, not the repo
# root). No-op if already on the path -- e.g. when pasted into a notebook
# whose working directory is already the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stac.raster_clipper import clip_geotiff_to_bbox  # noqa: E402

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config ---------------------------------------------------------------
INPUT_PATH = str(WORK_ROOT / "sentinel2_data" / "sentinel-2-l2a" / "2025-06-05" / "S2_T35SLV_L2A_00" / "GRANULE" / "L2A_T35SLV" / "IMG_DATA" / "R10m" / "B02_10m_clipped.tif")
BBOX = [25.029173, 35.320763, 25.086894, 35.346320]  # min_lon, min_lat, max_lon, max_lat
OVERWRITE = True
DELETE_SOURCE = False  # keep the original file intact for a test run
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    result = clip_geotiff_to_bbox(
        input_path=INPUT_PATH,
        bbox=BBOX,
        overwrite=OVERWRITE,
        delete_source=DELETE_SOURCE,
    )
    print(result)
