# stac_availability

CDSE (Copernicus Data Space Ecosystem) Sentinel-1/2/3 STAC download +
compositing tool. Part of a two-repo pipeline for a bachelor's thesis; the
other half is `../OpenSTL/` (model training/evaluation).

## Scope boundary (important, asked for explicitly)

This repo's job ends at producing composite GeoTIFFs in `../composites/`.
**Everything from there on — dataset assembly, model registration,
training, evaluation, visualization — lives in `../OpenSTL/`, not here.**
Don't add OpenSTL-related code to this repo even if it seems convenient.

## Two separate conda environments — don't mix them up

- **`stac`** (this repo): `rasterio`, `boto3`, `numpy`, `netCDF4`, `xarray`.
  No ML libraries.
- **`openstl`** (`../OpenSTL/`): `torch`, `cv2`, `timm`, `pytorch-lightning`.
  No `rasterio`.

Running a `rasterio`-dependent script in the `openstl` env (or vice versa)
fails with `ModuleNotFoundError` — this has actually happened. If a script
here needs GDAL/rasterio, it runs in `stac`, full stop.

## `.env`

Holds CDSE S3 credentials, gitignored. If missing on a fresh machine, see
`PROJECT_LOG.md`'s Setup section for how it was originally obtained.

## `PROJECT_LOG.md`

Actively maintained running log — **also the source material for the
user's thesis writeup**. Entries should explain *why*, not just *what*,
with dated checkpoints where the date is known. Quick-reference
"Architectural decisions" section at the top (one-liner "Decision:
rationale" format) for fast lookup; full narrative below it. Covers *both*
repos in one file/timeline on purpose — don't start a second log in
`OpenSTL/`.

## `scripts/`

Ad-hoc inspection/verification scripts (`inspect_geotiff_stack.py`,
`spot_check_stacks.py`, etc.) use an **editable config block at the top
instead of argparse** — deliberate, so they can be pasted directly into
notebook cells later (stated eventual goal: convert this pipeline into a
notebook). Keep new scripts in this style.

## Key modules

- `stac/service.py` — `download_convert_clip_manifest` fuses
  download→JP2-convert→clip into one per-file pipeline (bounded disk usage,
  not three full batch passes).
- `stac/sentinel2_compositor.py` — windowed (2048×2048px chunks), adaptive,
  cloud-aware multi-date compositor. Reads exclusively from
  `packages/sentinel-2/**/*_stack.tif` (as of 2026-07-29, see PROJECT_LOG
  "Compositor refactored to read packages" — no raw `sentinel2_data/`
  access anymore). Packages are already reprojected onto the compositor's
  own target grid (verified bit-for-bit identical transform/CRS/dims
  against real data), so band reads are plain windowed `rasterio` reads,
  no reprojection. Validity signal is **SCL** (`scl_clear_mask()`, ANDed
  with `VALID_DATA_MASK`) — was `MSK_CLDPRB` + `MSK_CLASSI` until
  2026-07-29, switched because packages don't carry those two bands at
  all; `VALID_DATA_MASK` alone was verified useless for this (stays ~100%
  even under near-total real cloud cover — see PROJECT_LOG for the actual
  numbers). Writes `AGE_DAYS` (per-pixel) and `GAP_DAYS` (per-composite)
  bands to make irregular composite spacing explicit to any downstream
  model.
- Composites are **adaptive, not fixed-cadence** — real gaps between
  consecutive composites vary (checked: repeats roughly a `1,2,3,2,2`-day
  pattern, the two-satellite Sentinel-2 revisit rhythm). Don't assume daily
  spacing anywhere.
- `stac/sentinel2_packager.py` — packages already-downloaded, clipped
  single-band rasters into one multi-band GeoTIFF per date/tile (L2A bands
  + B10 from matching L1C), including a derived `VALID_DATA_MASK` band.
  Pure local file I/O, no network calls — safe to re-run against existing
  downloads. Does **not** mosaic across tiles/granules (a date can produce
  more than one stack if the bbox spans multiple products). The compositor
  (as of 2026-07-29) reads this module's packaged output directly —
  `build_target_grid`, `SENTINEL2_COMBINED_BAND_SOURCES`, and a few small
  helpers — rather than reusing its raw-file reprojection functions;
  packaging is still the only path that leaves a per-date stack on disk,
  the compositor never persists one itself.
- **`--package` requires `--collections sentinel-2` (the literal virtual
  collection keyword), not `sentinel-2-l2a sentinel-2-l1c` listed
  separately** — a dedicated code path (`_is_virtual_sentinel2_request` in
  `service.py`) only triggers on that exact value; listing L2A/L1C
  separately skips it and the packaging validation fails. That dedicated
  path still uses the fused per-file download→convert→clip pipeline (and
  still respects `--threads`) — it just runs it twice, once per collection,
  since they're separate STAC manifests.
- `stac/client.py`'s `search_stac_items` retries (4 attempts, backoff) on
  request timeouts/errors instead of failing the whole multi-hour run on
  one bad network moment — a year-long search timing out once used to kill
  everything downstream, including already-completed download progress.
- `download_convert_clip_manifest` (`service.py`) shows a live per-thread
  status grid when `--verbose` and `--threads > 1`: one pinned line per
  worker (file + current stage), overwritten in place, plus the usual
  overall progress bar. Purely additive — doesn't change download/convert/
  clip logic, single-threaded and non-verbose paths are untouched.

## Git

`origin` → `git@github.com:Zatsos/stac_availability.git` — the user's own
repo (unlike `OpenSTL/`, see that repo's `CLAUDE.md`). Shared with a
colleague; past merge conflicts have been in `stac/service.py`.
