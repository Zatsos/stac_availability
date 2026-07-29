"""
Verify the packaged Sentinel-2 archive is complete and correct before
raw single-band data is deleted. Once packages are the only thing kept
on disk, there is no way to regenerate a missing/incomplete one without
re-downloading -- this exists to catch that before it becomes permanent.

Checks:
  1. Every raw L2A product folder has exactly one matching package
     (exact date+product identity, not just matching totals).
  2. Every package's metadata JSON has an empty missing_bands list and
     the expected band count.
  3. Every package GeoTIFF actually opens, has real (non-identity)
     georeferencing, the expected band count, and is not fully nodata.
  4. The raw archive's own per-product files are all present (MTD_TL.xml
     and the 4 OLQC quality XMLs) -- a gap here doesn't block packaging,
     but is worth knowing about before treating the raw archive as
     disposable.
  5. L1C vs L2A product folder counts (informational only -- an
     imbalance doesn't necessarily mean anything is broken, since
     packaging only ever needs a matching L1C product for B10).

Prints a final PASS/FAIL verdict. Only checks -- deletes nothing.

Notebook use: edit CONFIG below and run the cell.
"""

import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import rasterio
from rasterio.transform import Affine

# Anchored to this file's location, not the current working directory --
# "python package_verifier.py" from inside scripts/ used to silently
# resolve "../sentinel2_data" one directory too shallow (found 2026-07-29).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config -------------------------------------------------------------
RAW_L2A_DIR = str(WORK_ROOT / "sentinel2_data" / "sentinel-2-l2a")
RAW_L1C_DIR = str(WORK_ROOT / "sentinel2_data" / "sentinel-2-l1c")
PACKAGES_DIR = str(WORK_ROOT / "packages" / "sentinel-2")
EXPECTED_BAND_COUNT = 17  # 16 real bands + VALID_DATA_MASK
EXPECTED_RAW_XML_FILES = [
    "MTD_TL.xml",
    "GENERAL_QUALITY.xml",
    "GEOMETRIC_QUALITY.xml",
    "FORMAT_CORRECTNESS.xml",
    "L2A_QUALITY.xml",
]
# ------------------------------------------------------------------------

PRODUCT_DIR_RE = re.compile(r"^S2_(T[0-9A-Z]+)_L2A_(\d+)$")


def product_key(date_dir_name: str, product_dir_name: str) -> str | None:
    match = PRODUCT_DIR_RE.match(product_dir_name)
    if not match:
        return None
    return f"{date_dir_name}|{match.group(2)}"


def check_raw_vs_package_identity() -> tuple[bool, list[str], list[str]]:
    raw_keys = set()
    for date_dir in sorted(Path(RAW_L2A_DIR).iterdir()):
        if not date_dir.is_dir():
            continue
        for product_dir in date_dir.iterdir():
            key = product_key(date_dir.name, product_dir.name)
            if key:
                raw_keys.add(key)

    package_keys = set()
    for date_dir in sorted(Path(PACKAGES_DIR).iterdir()):
        if not date_dir.is_dir():
            continue
        for product_dir in date_dir.iterdir():
            key = product_key(date_dir.name, product_dir.name)
            if key:
                package_keys.add(key)

    missing_packages = sorted(raw_keys - package_keys)
    orphan_packages = sorted(package_keys - raw_keys)

    ok = not missing_packages and not orphan_packages
    return ok, missing_packages, orphan_packages


def check_package_metadata() -> tuple[bool, list[str], dict[int, int]]:
    files = sorted(glob.glob(f"{PACKAGES_DIR}/*/*/*_stack_metadata.json"))
    problems = []
    band_count_dist: dict[int, int] = {}

    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception as exc:
            problems.append(f"{f}: could not parse JSON ({exc})")
            continue

        missing_bands = meta.get("missing_bands", [])
        if missing_bands:
            problems.append(f"{f}: missing_bands={missing_bands}")

        band_count = len(meta.get("band_names", []))
        band_count_dist[band_count] = band_count_dist.get(band_count, 0) + 1
        if band_count != EXPECTED_BAND_COUNT:
            problems.append(f"{f}: band count {band_count}, expected {EXPECTED_BAND_COUNT}")

    return len(problems) == 0, problems, band_count_dist


def check_package_rasters() -> tuple[bool, list[str], dict[tuple[int, int], int]]:
    files = sorted(glob.glob(f"{PACKAGES_DIR}/*/*/*_stack.tif"))
    problems = []
    dims_seen: dict[tuple[int, int], int] = {}

    for f in files:
        try:
            with rasterio.open(f) as src:
                if src.crs is None or src.transform is None or src.transform == Affine.identity():
                    problems.append(f"{f}: missing or identity georeferencing")

                if src.count != EXPECTED_BAND_COUNT:
                    problems.append(f"{f}: band count {src.count}, expected {EXPECTED_BAND_COUNT}")

                dims_seen[(src.width, src.height)] = dims_seen.get((src.width, src.height), 0) + 1

                first_band = src.read(1)
                if np.all(first_band == src.nodata):
                    problems.append(f"{f}: band 1 is entirely nodata")
        except Exception as exc:
            problems.append(f"{f}: failed to open ({exc})")

    return len(problems) == 0, problems, dims_seen


def check_raw_xml_completeness() -> tuple[bool, list[str]]:
    problems = []

    for date_dir in sorted(Path(RAW_L2A_DIR).iterdir()):
        if not date_dir.is_dir():
            continue
        for product_dir in date_dir.iterdir():
            granule_dirs = list(product_dir.glob("GRANULE/*"))
            if not granule_dirs:
                problems.append(f"{product_dir}: no GRANULE folder")
                continue

            for expected_file in EXPECTED_RAW_XML_FILES:
                matches = list(granule_dirs[0].glob(f"QI_DATA/{expected_file}")) + list(
                    granule_dirs[0].glob(expected_file)
                )
                if not matches:
                    problems.append(f"{product_dir}: missing {expected_file}")

    return len(problems) == 0, problems


def main() -> None:
    print("=== package_verifier ===")
    print(f"raw L2A dir: {RAW_L2A_DIR}")
    print(f"packages dir: {PACKAGES_DIR}")
    print()

    all_ok = True

    print("--- 1. raw vs package identity ---")
    ok, missing_packages, orphan_packages = check_raw_vs_package_identity()
    all_ok &= ok
    print(f"result: {'PASS' if ok else 'FAIL'}")
    if missing_packages:
        print(f"  raw products with no package ({len(missing_packages)}):")
        for k in missing_packages[:20]:
            print(f"    {k}")
    if orphan_packages:
        print(f"  packages with no matching raw product ({len(orphan_packages)}):")
        for k in orphan_packages[:20]:
            print(f"    {k}")
    print()

    print("--- 2. package metadata (missing_bands, band count) ---")
    ok, problems, band_count_dist = check_package_metadata()
    all_ok &= ok
    print(f"result: {'PASS' if ok else 'FAIL'}")
    print(f"  band count distribution: {band_count_dist}")
    for p in problems[:20]:
        print(f"  {p}")
    print()

    print("--- 3. package raster integrity (open, georeferencing, empty bands) ---")
    ok, problems, dims_seen = check_package_rasters()
    all_ok &= ok
    print(f"result: {'PASS' if ok else 'FAIL'}")
    print(f"  dimension distribution: {dims_seen}")
    for p in problems[:20]:
        print(f"  {p}")
    print()

    print("--- 4. raw archive XML/metadata completeness (informational for deletion planning) ---")
    ok, problems = check_raw_xml_completeness()
    all_ok &= ok
    print(f"result: {'PASS' if ok else 'FAIL'}")
    for p in problems[:20]:
        print(f"  {p}")
    print()

    print("--- 5. L1C vs L2A product counts (informational only, not a pass/fail gate) ---")
    l2a_count = sum(1 for d in Path(RAW_L2A_DIR).iterdir() if d.is_dir() for p in d.iterdir())
    l1c_count = sum(1 for d in Path(RAW_L1C_DIR).iterdir() if d.is_dir() for p in d.iterdir())
    print(f"  L2A product folders: {l2a_count}")
    print(f"  L1C product folders: {l1c_count}")
    print()

    print("=== verdict ===")
    print("SAFE TO DELETE RAW DATA" if all_ok else "NOT SAFE -- issues found above, resolve before deleting anything")


if __name__ == "__main__":
    main()
