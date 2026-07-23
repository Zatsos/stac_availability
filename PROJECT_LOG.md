# Project log — STAC → OpenSTL pipeline

Running log of decisions, problems, and solutions. Kept outside `.gitignore`'s
`*.md` rule on purpose so it survives independent of any one machine.

## Setup
- Fixed `requirements.txt`: `netCDF4`, `xarray`, `numpy` were imported by the
  code but never declared — fresh installs would have broken the Sentinel-3
  pipeline.
- Verified CDSE S3 credentials work end-to-end via a real dry-run download.

## Colleague's Sentinel-2 packaging merge
- Merged `stac/sentinel2_packager.py` (per-tile L2A+L1C-B10 band stacking).
- **Known regression, not yet fixed**: the merge silently deleted the
  geolocation/reverse-geocode feature in `local_inventory.py`
  (MGRS tile → lat/lon → region label, used by `--stac_check`). Flagged at
  merge time, never restored. Still open.

## Bug: empty/broken packaged output
- Problem: `download_s3_object` returned stale paths (pointing at deleted
  `.jp2`/full-size `.tif` files) after later pipeline stages transformed
  them, causing every re-run against already-downloaded data to silently
  fail conversion → clipping never ran → packaged stacks were 100% nodata.
- Fix: `_resolve_actual_output_path` resolves the real current file location
  instead of trusting the originally-planned path. Also added an
  "already_clipped" short-circuit in `raster_clipper.py` so re-runs don't
  re-clip (and corrupt) already-clipped files.

## Performance
- Added `--threads N` across download/JP2-conversion/clip stages
  (`ThreadPoolExecutor`, real speedup since GDAL releases the GIL).
- Fixed S3 client being recreated per-file instead of once per run.
- Next up: fuse download→convert→clip into one per-file pipeline instead of
  three full sequential batch passes, to avoid holding the entire raw
  dataset on disk at once (storage efficiency).

## Bug: OOM crash building packaged composites
- Problem: `sentinel2_packager.py` allocated one array sized to the *entire*
  bbox, per tile (~22GB for a wide bbox) — crashed (OOM-killed) once
  clipping started actually working.
- Fix: new `stac/sentinel2_compositor.py`, windowed processing (2048x2048px
  chunks written incrementally) — verified memory stays ~2GB regardless of
  bbox size.

## Compositor design decisions
- **Cloud/validity signal: `MSK_CLDPRB` + `MSK_CLASSI` (L2A), not SCL.**
  Verified via direct raster inspection + Sentinel-2 Product Spec: CLDPRB is
  real continuous cloud probability, more precise than SCL's coarse classes.
  `MSK_QUALIT` (per-band sensor defect flags) understood but **not yet
  wired in** — deferred, every scene checked so far shows zero defects.
- **Composites are adaptive, not fixed-length**: each accumulates dates
  (earliest first) until 90% coverage or a day-cap is hit, then the next
  composite starts strictly after the last date used — no date is ever
  reused across two composites. Verified against real metadata.
- **`AGE_DAYS`** (per-pixel): days after a composite's reference date that a
  pixel's data actually came from.
- **`GAP_DAYS`** (per-composite, constant): real days since the *previous*
  composite's reference date. Added so a future model can account for
  irregular spacing between composites without forcing a fixed cadence that
  would need re-tuning as conditions change over a long-running project.
- Unfilled pixels (coverage never reached) stay at the file's `nodata`
  value — correct GIS convention, not a literal 0 (which would be
  ambiguous with real dark/water readings).

## Scope change
- Original wide Crete-wide bbox abandoned — too large for available
  hardware/storage. Narrowed to a small test bbox
  `[25.029173, 35.320763, 25.086894, 35.346320]`. Old wide-bbox downloads
  and packages deleted to reclaim disk space.
- Currently downloading Jun–Sep 2025 for the new bbox.

## Still open / deferred
- Restore the deleted geolocation feature in `local_inventory.py`.
- Wire `MSK_QUALIT` into composite validity if a real defect is ever seen.
- Download→convert→clip fusion (in progress).
- Normalization, patch extraction, actual `openstl/datasets/dataloader_sentinel2.py`
  — none of this exists yet. Band selection, patch size, train/val/test
  split, and which metadata fields (if any) get fed to the model are all
  undecided.
