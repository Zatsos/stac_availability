# Project log — STAC → OpenSTL pipeline

Running log of decisions, problems, and solutions. Kept outside `.gitignore`'s
`*.md` rule on purpose so it survives independent of any one machine. Also
doubling as source material for a later thesis writeup — entries should
explain *why*, not just *what*, and get dated checkpoints where the date is
actually known, so a timeline can be reconstructed later.

## Project overview & direction

*(Written to stand on its own for a third-party reader, and reusable
directly as a starting point for the thesis introduction.)*

**What this is.** A bachelor's thesis project studying whether an
off-the-shelf spatiotemporal deep learning framework — OpenSTL, covering
architectures like SimVP and ConvLSTM, originally built for video
prediction — can be applied to forecasting Sentinel-2 satellite imagery,
and what happens when its assumptions meet the realities of real-world
Earth observation data: irregular satellite revisit timing, cloud
obstruction, and per-pixel gaps in coverage. The work spans two repos:
`stac_availability/` (this one) downloads Sentinel-1/2/3 imagery from the
Copernicus Data Space Ecosystem and assembles it into composite GeoTIFFs;
`OpenSTL/` (sibling repo) turns those composites into training data and
runs them through spatiotemporal prediction models.

**How the goal evolved.** The project began as an engineering proof of
concept: build a working download → compositing → training pipeline, and
confirm a real model trains end-to-end on the result. That smoke test is
done (see "OpenSTL smoke test" below) — both SimVP and ConvLSTM train,
checkpoint, and produce non-degenerate predictions on real Sentinel-2
composites. A subsequent discussion with the thesis supervisor sharpened
the actual research question: rather than treating the adaptive
compositing heuristic (search up to N days, accumulate until ~90%
coverage) as just a preprocessing detail, present it as one candidate
*solution* to a specific, checkable question — **does OpenSTL, out of the
box, distinguish real observed data from missing/unknown data, and if
not, what does that cost, and what actually fixes it?**

Investigating that directly in OpenSTL's source (see "OpenSTL's handling
of missing/uncertain data" below) confirmed: no. Every loss computation
and every regression metric treats every pixel as equally valid ground
truth, with no concept of "unknown" — and this isn't hypothetical, the
same ambiguity already exists in this project's own current pipeline.

**Direction index — where this is headed.** The thesis is shaping up as a
*study*, not just a pipeline: characterize how a standard spatiotemporal
model behaves on real-world gappy/uncertain satellite data, and evaluate
specific interventions against a baseline.
- **Baseline** — raw, un-composited frames with real coverage gaps, fed to
  stock OpenSTL exactly as it ships (no mask, plain MSE loss). Demonstrates
  the problem directly. *(Not started.)*
- **Candidate fix 1** — the adaptive compositing heuristic, already built
  and working (avoids most gaps by construction, at the cost of not
  knowing "when" a prediction lands in real calendar time — see "Future
  pivot" below). *(Done.)*
- **Candidate fix 2** — an explicit per-pixel validity/uncertainty channel
  plus a genuinely masked loss function. *(Not started, nothing reusable
  exists in OpenSTL for this — see "OpenSTL's handling of missing/uncertain
  data" below.)*
- **Possible further pivot** — moving from "predict the next cloud-free
  composite" to genuine fixed-calendar-day forecasting on raw (uncomposited)
  data, if the thesis direction calls for it. Deferred, not rejected — see
  "Future pivot" below.

**Status as of 2026-07-27**: engineering pipeline complete and verified
end-to-end (download → composite → dataset assembly → OpenSTL registration
→ train → test → visualize). Current active direction is the missing-data
reframe above; the baseline/masked-loss experiment has not been started.

## Architectural decisions — quick reference

One line each, for a fast "how did you handle X" answer. Full reasoning for
each is in the dated sections below. Keep appending here as new decisions
get made, not just backfilling once.

- **Stale-path bug fix**: resolve the *actual* on-disk file location instead
  of trusting the originally-planned path, since later pipeline stages
  rename/delete files in place.
- **Threading**: `--threads N` thread pool across download/convert/clip
  (GDAL releases the GIL, so real speedup, not just I/O-bound).
- **Download/convert/clip fusion**: one per-file pipeline instead of three
  full batch passes, to bound peak disk usage instead of holding the whole
  raw manifest on disk at once.
- **Cloud validity signal: `MSK_CLDPRB` + `MSK_CLASSI`, not SCL** — real
  continuous cloud probability + authoritative classification, more precise
  than SCL's coarse discrete classes.
- **`MSK_QUALIT` (sensor defect flags): understood, not wired in** — every
  scene checked so far shows zero defects, so no evidence it's needed yet.
- **Composites are adaptive, non-overlapping**: accumulate dates
  (earliest-first) until 90% coverage or a day-cap, next composite starts
  strictly after the last date used — no date reused across composites.
- **`AGE_DAYS`** (per-pixel): days after a composite's reference date that
  pixel's data actually came from — explains within-frame inconsistency
  from cloud backfill.
- **`GAP_DAYS`** (per-composite constant): real days since the previous
  composite's reference date — lets a model handle irregular inter-frame
  spacing without forcing a fixed cadence that would need re-tuning as
  conditions change over a long-running project.
- **Unfilled pixels stay at `nodata` (-9999)**, not literal 0 — 0 is
  ambiguous with real dark/water readings; nodata is the correct GIS
  convention and lets a mask be derived later.
- **bbox scope**: wide Crete-wide bbox abandoned (hardware/storage
  constraints, this is what surfaced the OOM bug below) — narrowed to a
  small test bbox.
- **Windowed/chunked compositing**: process the grid in bounded-size chunks
  written incrementally, instead of one whole-bbox array in memory — fixes
  an OOM crash, memory now independent of bbox size.
- **Geolocation/reverse-geocode feature removal**: intentional (colleague's
  call), not a bug — not being restored.
- **`scripts/` use editable config blocks, not argparse** — so they can be
  pasted directly into notebook cells later (stated eventual goal: convert
  this pipeline into a notebook).
- **OpenSTL-side code lives in `OpenSTL/`, not here** — this repo's job ends
  at producing composites; dataset assembly, model registration, training,
  and evaluation are OpenSTL's concern. Still logged in this one file
  (rather than a second log in `OpenSTL/`) so the whole project has one
  timeline for the thesis writeup.
- **AGE_DAYS/GAP_DAYS stay in as model *input*, excluded only from scoring**
  — they're real, useful conditioning signal, so training and OpenSTL's own
  built-in test metric use all 18 bands unchanged. A second script
  (`OpenSTL/tools/visualizations/evaluate_sentinel2.py`) re-scores using
  only the 16 real satellite bands, since AGE/GAP aren't physical
  measurements and being right about them isn't what "good" means here.
- **Composite-index forecasting, not calendar-day forecasting (for now)**
  — `t+1` means "the next adaptive composite," not "tomorrow." Considered
  and rejected forcing fixed-calendar-day targets while keeping adaptive
  (cloud-free-blended) inputs — mismatched representations, effectively
  training on idealized input to predict raw/noisy output. Real fixed-day
  forecasting needs *both* sides raw (uncomposited, clouds included) — a
  planned future pivot, not in scope yet. See "Future pivot" below.

## Timeline

**Approximate timeline** (checkpoints, not exhaustive): environment setup
(OpenSTL + this repo) ~2026-07-10; requirements.txt fix, CDSE credentials
verified, first real S2 download ~2026-07-10/11; stale-path bug found and
fixed, `--threads` added, OOM bug found, `sentinel2_compositor.py` built
~2026-07-14/16; bbox scope narrowed, `GAP_DAYS` added, download→convert→clip
fused, colleague's S1/S3 packaging merged ~2026-07-16/23.

## Setup
- Fixed `requirements.txt`: `netCDF4`, `xarray`, `numpy` were imported by the
  code but never declared — fresh installs would have broken the Sentinel-3
  pipeline.
- Verified CDSE S3 credentials work end-to-end via a real dry-run download.

## Colleague's Sentinel-2 packaging merge
- Merged `stac/sentinel2_packager.py` (per-tile L2A+L1C-B10 band stacking).
- The merge also removed the geolocation/reverse-geocode feature in
  `local_inventory.py` (MGRS tile → lat/lon → region label, used by
  `--stac_check`). Initially logged here as an accidental regression to
  restore later — confirmed with the user afterward that the removal was
  **intentional**, not a merge accident. Not needed, not being restored.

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
- **Fused download→convert→clip into one per-file pipeline**
  (`download_convert_clip_manifest` in `service.py`), replacing three
  separate full batch passes. Reasoning: the old approach downloaded the
  *entire* manifest's raw JP2s (or the entire manifest's full-size unclipped
  GeoTIFFs) before the next stage even started, so peak disk usage equalled
  the whole raw dataset size. Fusing per-file bounds peak disk usage to
  `max_workers` files' worth of large intermediates, regardless of manifest
  size. Trade-off: no longer independently sizes thread pools per stage
  (download is I/O-bound, convert/clip are CPU-bound), so it favors bounded
  disk usage over maximum raw throughput.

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
  hardware/storage (this is what actually triggered discovering the OOM
  bug above: the whole-bbox in-memory array only became reachable once
  clipping was actually working). Narrowed to a small test bbox
  `[25.029173, 35.320763, 25.086894, 35.346320]` (~5.2km x 2.85km). Old
  wide-bbox downloads and packages deleted to reclaim disk space.
- Downloaded Jun–Sep 2025 for the new bbox (multiple batches: Jun 1-5 first,
  then extended Jul 1 - Sep 30). All downloads completed cleanly, 0 failures.

## Irregular-timestep design (why AGE_DAYS wasn't enough)
- Composites are adaptive (see above) — real-world span per timestep varies
  with weather (e.g. 1 day in a clear week vs. much longer in a cloudy one).
  Raised concern: over a long-running project, the *worst-case* gap could
  keep growing (a particularly bad season), so hard-coding a fixed
  "timestep length" now would need periodic re-tuning forever.
- Two strategies considered: (A) force uniform spacing (fixed duration or
  interpolation) — rejected, brittle to future conditions, recurring
  maintenance cost. (B) keep adaptive composites but make the *model* aware
  of the real gap via an explicit delta-time signal — chosen, standard
  practice for irregular time series, requires zero changes to OpenSTL
  itself (models just see one more input channel).
- Implemented as **`GAP_DAYS`**: one constant value per composite (broadcast
  across the whole frame) = real days since the *previous* composite's
  reference date. 0 for the first composite in a sequence. Sibling to
  `AGE_DAYS` (per-pixel, within one composite) — `AGE_DAYS` explains
  within-frame inconsistency, `GAP_DAYS` explains between-frame
  inconsistency.
- Verified the composite-boundary logic against real metadata: composites
  never reuse a date (checked `dates_used` per composite from real output —
  strictly increasing, no overlap), confirming "next composite starts after
  the previous one's last used date" behaves as intended.

## Merged colleague's Sentinel-1 / Sentinel-3 packaging
- Colleague independently built `stac/sentinel1_packager.py` and
  `stac/sentinel3_packager.py` (per-date packaging for those missions,
  parallel to the existing Sentinel-2 packager) and pushed to `origin/main`.
- `service.py` had a real merge conflict — both sides heavily rewrote
  `download_available_assets_from_s3`. Resolved by keeping the fused
  download→convert→clip pipeline as the execution engine, while adopting the
  colleague's two additions: (1) skip JP2-conversion/generic-clipping for
  Sentinel-3 (NetCDF, not JP2 — has its own clip path), (2) the S1/S3
  packaging dispatch. Also kept their independent fix for the same class of
  resumability bug we'd already fixed for S1/S2, but for Sentinel-3 NetCDF
  clipping (both of us found the same bug pattern independently).
- Committed our own work *before* pulling (protects it as its own commit
  regardless of merge outcome), then merged, then pushed. Working tree
  verified clean and all modules import correctly after resolution.

## Standalone scripts/ (for eventual notebook conversion)
- Added `stac_availability/scripts/`: `inspect_geotiff_stack.py`,
  `spot_check_stacks.py`, `inspect_quality_masks.py`,
  `test_clip_directly.py` — the ad-hoc rasterio checks used earlier to find
  the empty-package bug and ground the MSK_CLDPRB/MSK_CLASSI decision,
  cleaned up into standalone files.
- Written with an editable config block at the top instead of argparse,
  specifically so they can be pasted directly into notebook cells later
  (the stated eventual goal: converting this pipeline into a Python
  notebook) rather than needing CLI plumbing.
- Verified all four against real downloaded/composited data, not just
  syntax-checked. `test_clip_directly.py` needed a `sys.path` fix to import
  `stac.*` when run as `python scripts/x.py` (Python puts the script's own
  directory on the path, not the repo root, when invoked that way).

## OpenSTL smoke test
- Dataset assembly lives in `OpenSTL/tools/prepare_data/generate_sentinel2.py`
  (not `stac_availability/`, per the boundary decision that this repo's job
  ends at composites): 57 composites → center-crop 288x512 → fixed-constant
  per-band normalization → sliding windows (pre=4, aft=2) → 36 train / 16
  test → `OpenSTL/data/sentinel2/dataset.npz`.
- Registered as a new OpenSTL dataset + `configs/sentinel2/{SimVP,ConvLSTM}.py`.
  Also fixed a second, separate hardcoded `--dataname` choices list in
  `openstl/utils/parser.py` that dataset registration alone doesn't cover.
- Both trained 2 epochs, finite decreasing loss, checkpoints saved.
  ConvLSTM was OOM-killed by the WSL VM mid-run (confirmed via `dmesg`) —
  fixed by raising `.wslconfig` memory (7.6GB→10GB of ~15.7GB host RAM) and
  dropping DataLoader `--num_workers` 4→1 (worker shared-memory duplication
  was a large share of resident memory for a ~50-sample dataset).
- Standalone `tools/test.py` (loads `best.ckpt`) gave finite test metrics for
  both — ConvLSTM ~0.065/pixel MSE, SimVP ~0.0104/pixel MSE (OpenSTL's
  `metric()` sums rather than averages over C×H×W, so raw printed numbers
  look huge; dividing by 18×288×512 recovers the true per-pixel scale,
  matching training loss).
- New `tools/visualizations/visualize_sentinel2.py` (custom — the built-in
  `vis_video.py` assumes exactly 3 channels via `cv2.cvtColor`, doesn't fit
  18-band data) renders true-color (B04/B03/B02) input/true/pred strips.
  Inputs/ground truth render as correct real imagery. Predictions are
  non-degenerate but clearly undertrained, as expected for 2 epochs on 36
  samples: SimVP shows coarse coastline structure with wrong coloring,
  ConvLSTM shows a checkerboard artifact typical of undertrained
  patch-based (`patch_size=4`) models. Smoke test's actual goal — prove the
  pipeline works end-to-end — achieved; prediction quality is out of scope.

  ![ConvLSTM smoke-test prediction](../OpenSTL/vis_figures/sentinel2_smoketest_sample0.png)
  ![SimVP smoke-test prediction](../OpenSTL/vis_figures/sentinel2_smoketest_simvp_sample0.png)

- Added `tools/visualizations/evaluate_sentinel2.py`: re-scores the same
  saved `preds.npy`/`trues.npy` using only the 16 real satellite bands
  (drops AGE_DAYS/GAP_DAYS). Training and OpenSTL's own printed test metric
  are untouched (still all 18 bands) — this is a second, additive number,
  not a replacement. Per-pixel MSE excluding AGE/GAP: ConvLSTM 0.0689,
  SimVP 0.0114 (both slightly higher than the 18-band version, since
  `GAP_DAYS` — one constant per whole frame — was trivially easy to predict
  and was quietly pulling the old average down).
- Added real calendar dates to `dataset.npz` (`dates_X_train`,
  `dates_Y_train`, `dates_X_test`, `dates_Y_test`, parsed from each
  composite's date-named folder). Previously the dataset had no way to
  answer "what real day does this prediction correspond to" — now
  `dates_Y_test[i]` lines up exactly with `saved/preds.npy[i]` (test loader
  uses `shuffle=False`, verified). Confirmed the irregularity concretely:
  scanning all 57 composite dates, gaps repeat a `1, 2, 3, 2, 2` pattern
  (two-satellite Sentinel-2 revisit rhythm) — a 1-day gap never occurs
  twice in a row anywhere in the archive.

## Future pivot: composite-index vs. calendar-day forecasting
Raised by the user: predicting "the next adaptive composite, whenever that
turns out to be" means the model is never told *when* its own prediction
target actually is until after the fact — is that the right thing to ask
for? Explored forcing the target onto a fixed calendar offset (`t+1` =
literally tomorrow) while keeping adaptive, cloud-cleaned inputs — rejected:
mismatched representations, effectively training on an idealized input to
predict a raw/noisy output (the model would be fed "lies" about how clean
data normally looks, then asked to forecast reality).

Two internally-consistent alternatives identified:
- **A (current)**: both input and target stay as adaptive, cloud-free
  composites. Self-consistent, already built and working. The "unknown
  when" is reframed honestly as inherent to cloud-blocked satellite
  forecasting (a real, standard problem class — irregular time-series
  forecasting), not a flaw being hidden. `GAP_DAYS`/the new date arrays
  are what let anyone reconstruct exactly when a given prediction landed.
- **B (planned future pivot)**: both input and target become raw,
  uncomposited, fixed-calendar-day scenes — clouds included, no waiting.
  The model has to learn cloud-robustness and forecasting simultaneously.
  More rigorous / a stronger thesis contribution, but a real scope jump:
  the compositor's "wait until clean" logic would need a second fixed-date
  mode, likely needs fresh downloads, and is a harder learning problem
  that will likely need more than the current 57-composite archive.

Decision: stay on A for now (matches the project's current smoke-test
stage), but B is expected to happen later — not a rejected idea, a
deferred one. Revisit once ready to commit to the bigger scope.

## OpenSTL's handling of missing/uncertain data (thesis reframe)
Prompted by a meeting with the thesis supervisor: instead of treating the
adaptive compositing heuristic as just a preprocessing detail, frame it as
a candidate *solution* to a specific, checkable question — does OpenSTL
have any built-in way to distinguish real observed data from
missing/unknown data? Two kinds of "black" pixel exist in this data:
genuinely dark real readings, and "I don't know what's here" placeholders
(cloud cover, no coverage) — conflating them (as a plain `0` does) risks
actively teaching the model wrong information from pixels that were never
real observations.

**Verified directly against source, not assumed:**
- `openstl/methods/base_method.py`: `self.criterion = nn.MSELoss()`,
  hardcoded, applied uniformly to every pixel in every model. No masking,
  no weighting, no ignore-value capability.
- `openstl/core/metrics.py`: `MSE`/`MAE`/`RMSE` take no mask/weight
  parameter either — same blindness in evaluation as in training.
- The only "mask" concept in the codebase (`mask_true` / `real_input_flag`,
  used by ConvLSTM/PredRNN-family models) is **scheduled sampling** — built
  purely from training step count and config values
  (`reverse_scheduled_sampling`, etc.), with zero connection to actual
  pixel data. Unrelated to data validity; easy to mistake for relevant
  prior art by name alone.
- Checked and ruled out a specific counter-claim (that evaluation
  compensates for training's blindness): `_threshold` in `metrics.py` does
  mask NaN values, but only feeds `sevir_metrics()` → `pod`/`sucr`/`csi`
  (SEVIR's binary threshold-crossing metrics) — never `mse`/`mae`, the
  only metrics this project uses. `dataloader_sevir.py`'s "filter out
  points outside the grid" is bounds-checking for rasterizing sparse
  lightning-*strike-event* coordinates into a dense grid — an unrelated
  problem (point data → image) to per-pixel validity in an already-dense
  image. Neither mechanism applies to continuous-value forecasting.
- Checked SEVIR's own dataloader (the closest existing "messy real-world
  data" precedent in OpenSTL) directly for any missing-data handling —
  none found.

**Conclusion**: OpenSTL has no missing/uncertain-data handling anywhere in
the `mse`/`mae` path, training or evaluation, for any dataset. Not a
hypothetical concern — the exact ambiguity already exists in this
project's own current pipeline: the compositor correctly keeps nodata as a
proper GIS sentinel value (`-9999`), but
`OpenSTL/tools/prepare_data/generate_sentinel2.py` collapses it to plain
`0.0`, indistinguishable from genuine near-zero reflectance readings
(`band = np.where(valid, band / scale, 0.0)`).

**What needs building** (confirmed nothing reusable exists): (1) a
per-pixel validity/uncertainty channel, separating the value from whether
it's a real observation; (2) a genuinely masked loss — `self.criterion`
would need overriding via subclassing a method class (not editing
OpenSTL's own files), same non-invasive approach as `evaluate_sentinel2.py`.

**Reframed experiment**:
- Baseline — raw, un-composited, real coverage gaps, stock OpenSTL, no
  mask. Demonstrates the problem.
- Candidate fix 1 (built) — adaptive compositing (avoids most gaps by
  construction; see "Future pivot" above for its own tradeoff).
- Candidate fix 2 (not built) — explicit validity mask + masked loss.

This section documents the reframe and the verification behind it, not an
implementation — the baseline/masked-loss experiment hasn't started yet.

## Still open / deferred
- Wire `MSK_QUALIT` into composite validity if a real defect is ever seen.
- Auto-triggering more downloads when the compositor can't reach coverage
  within the local archive — explicitly out of scope so far.
- Real (non-smoke-test) training: computed normalization stats instead of
  fixed constants, precise-bbox full-year download (no cropping), longer
  training, hyperparameter tuning. Paused by the user's own choice, not
  blocked on anything technical.
- **Hard pivot expected**: see "Future pivot" above — raw/cloudy,
  fixed-calendar-day forecasting (option B) instead of composite-index
  forecasting (option A). Not scheduled yet, but planned, not hypothetical.

## Status checkpoint
Compositor run over Jun-Sep 2025 verified (57 composites, coverage
92.6-100%, gap_days 0-4). `scripts/` extraction done and verified against
real data. Everything committed and pushed except this log itself, which is
intentionally held to fold into the next commit rather than committed alone.
