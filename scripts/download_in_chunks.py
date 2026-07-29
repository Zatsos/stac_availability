"""
Run the Sentinel-2 download+package pipeline in monthly chunks instead of
one single year-long STAC search.

Why: a full-year search needs many paginated STAC requests in a row, and
CDSE's search API has shown real, sustained trouble under that load (500
errors, then read timeouts, exhausting all 4 retries -- see
PROJECT_LOG.md, 2026-07-28). search_stac_items has no partial-progress
checkpointing: if a late page fails permanently, every earlier page's
already-fetched items are thrown away too, even though the actual
downloaded/converted/clipped files for earlier dates are safely on disk.
Splitting into monthly chunks bounds how much *search* progress a single
bad request can lose (one month, not the whole year) -- each chunk is
its own independent call to the exact same, already-tested download
pipeline. A failed chunk doesn't stop the rest from being attempted, and
re-running this whole script after a partial failure is cheap: completed
chunks' files already exist on disk and get skipped, same as any other
re-run in this project.

Notebook use: edit CONFIG below and run the cell.
"""

import sys
from calendar import monthrange
from datetime import date
from pathlib import Path

# Python only puts the script's own directory on sys.path, not the repo
# root, when invoked as `python scripts/x.py` -- add the repo root so
# `stac.*` resolves. Same fix as scripts/test_clip_directly.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stac.service import download_available_assets_from_s3

# Anchored to this file's location, not the current working directory --
# "python x.py" from inside scripts/ silently resolves "../sentinel2_data"
# one directory too shallow (found 2026-07-29, package_verifier.py).
WORK_ROOT = Path(__file__).resolve().parent.parent.parent

# --- config -------------------------------------------------------------
BBOX = [25.029173, 35.320763, 25.086894, 35.346320]
OVERALL_START = date(2025, 6, 1)
OVERALL_END = date(2026, 6, 1)
COLLECTIONS = ["sentinel-2"]
REQUESTED_ASSETS = None  # None == "ALL" native-resolution bands
DOWNLOAD_DIR = str(WORK_ROOT / "sentinel2_data")
THREADS = 4
SEARCH_LIMIT = 30  # smaller pages than the default 100 -- cheaper per
# request for CDSE's backend to compute, aimed at reducing how often a
# single page 500s/times out under this query's load.
# ------------------------------------------------------------------------


def month_chunks(start: date, end: date):
    """Yield (chunk_start, chunk_end) calendar-month ranges covering [start, end]."""
    current = start

    while current < end:
        _, days_in_month = monthrange(current.year, current.month)
        month_end = date(current.year, current.month, days_in_month)
        chunk_end = min(month_end, end)

        yield current, chunk_end

        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)


def main() -> None:
    chunks = list(month_chunks(OVERALL_START, OVERALL_END))
    print(f"Running {len(chunks)} chunk(s):")
    for chunk_start, chunk_end in chunks:
        print(f"  {chunk_start} -> {chunk_end}")

    failed_chunks: list[tuple[date, date, str]] = []

    for chunk_start, chunk_end in chunks:
        print(f"\n=== {chunk_start} -> {chunk_end} ===")
        try:
            result = download_available_assets_from_s3(
                bbox=BBOX,
                start_date=chunk_start.isoformat(),
                end_date=chunk_end.isoformat(),
                collections=COLLECTIONS,
                requested_assets=REQUESTED_ASSETS,
                output_dir=DOWNLOAD_DIR,
                dry_run=False,
                overwrite=False,
                limit=SEARCH_LIMIT,
                convert_to_geotiff=True,
                delete_source_jp2=True,
                clip_to_bbox=True,
                delete_full_raster_after_clip=True,
                verbose=True,
                package_bands=True,
                max_workers=THREADS,
            )

            print(f"\nchunk {chunk_start} -> {chunk_end}: done")
            print("  download:", result.get("download_counts", {}))
            print("  convert: ", result.get("conversion_counts", {}))
            print("  clip:    ", result.get("clip_counts", {}))
            print("  package: ", result.get("package_counts", {}))
        except Exception as exc:
            print(f"chunk {chunk_start} -> {chunk_end}: FAILED -- {exc}")
            failed_chunks.append((chunk_start, chunk_end, str(exc)))

    print("\n=== summary ===")
    print(f"total chunks: {len(chunks)}, failed: {len(failed_chunks)}")
    for chunk_start, chunk_end, error in failed_chunks:
        print(f"  FAILED {chunk_start} -> {chunk_end}: {error}")

    if failed_chunks:
        print(
            "\nRe-run this script again -- completed chunks skip already-"
            "downloaded files, only the failed chunk(s) redo real work."
        )


if __name__ == "__main__":
    main()
