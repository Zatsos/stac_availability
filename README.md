# STAC Availability Project — File Guide

This document describes the role of each Python file supplied from the `stac_availability` project and how the files work together.

The project is built around the **Copernicus Data Space Ecosystem (CDSE)**:

- CDSE STAC is used to discover Sentinel products.
- CDSE S3 / EOData is used to download source products.
- Local Python code handles conversion, clipping, cloud/coverage selection, mosaicking, packaging, alignment, indices, comparisons, and dataset preparation.

> This README covers the project files supplied across the documentation batches. Uploaded copies may contain timestamp/version suffixes in their filenames; the sections below use the canonical project module names.

---

## Running the HTTP API (Docker)

Other components (UI, LLMOps, MLOps) talk to this repo over HTTP. They do not import it as a package.
The stack has three services. `api` is FastAPI on port 8000. `worker` is an RQ worker that runs downloads and processing. `redis` holds the job queue.

```bash
cp .env.example .env          # fill in CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY
docker compose up -d --build  # API docs: http://localhost:8000/docs
docker compose up -d --scale worker=2   # optional: more parallel jobs
```

- Synchronous endpoints: `GET /health`, `GET /collections`, `POST /search`, `GET /inventory`, `POST /events/discover`, `POST /indices/event/list-dates`.
- Asynchronous endpoints return `202 {"job_id", "task", "status"}` and run in the worker: `/download/{s1,s2,s3,all}`, `/indices/*`, `/events/{select-date,plan,build,batch,audit}`, `/supercube/build`.
- Poll `GET /jobs/{job_id}`. The status is `pending`, `running`, `done` with `result`, `failed` with `error`, or `canceled`.
- Every file path in a request is confined to the `/data` volume. Relative paths such as `output/downloads` resolve under it.
- Errors use one envelope: `{"error": {"code", "message", "details"}}`.

```bash
curl -X POST localhost:8000/download/s2 -H 'content-type: application/json'   -d '{"bbox": [23.60, 37.90, 23.80, 38.05], "date": "2026-06-15"}'
curl localhost:8000/jobs/<job_id>
```

Run the tests inside Docker:

```bash
docker build --target test -t stac-availability:test . && docker run --rm stac-availability:test
```

---

## High-level architecture

```text
User
 │
 ├── Command line
 │    └── cli.py
 │
 └── Main notebook
      └── sentinel_downloader.ipynb
             └── notebook_api.py
                    │
                    ├── input validation
                    │      └── validation.py
                    │
                    ├── availability/search
                    │      ├── client.py
                    │      ├── parser.py
                    │      └── config.py
                    │
                    ├── central orchestration
                    │      └── service.py
                    │             ├── s3_client.py
                    │             ├── s3_downloader.py
                    │             └── download_journal.py
                    │
                    ├── raster conversion / clipping
                    │      ├── geotiff_converter.py
                    │      ├── raster_clipper.py
                    │      ├── netcdf_clipper.py
                    │      └── netcdf_to_geotiff.py
                    │
                    ├── mission selection / packaging
                    │      ├── sentinel1_packager.py
                    │      ├── sentinel2_packager.py
                    │      ├── sentinel3_selector.py
                    │      └── sentinel3_packager.py
                    │
                    ├── temporal Sentinel-2 products
                    │      └── sentinel2_compositor.py
                    │
                    ├── event / EMSR datasets
                    │      └── event_dataset.py
                    │
                    ├── local inventory / exports
                    │      ├── local_inventory.py
                    │      └── export.py
                    │
                    └── post-processing / validation
                           ├── sentinel_supercube.py
                           └── cross_mission_coastline_alignment.py
                                  └── grid_alignment_test.ipynb
```

---

# File-by-file description

## `config.py`

### Purpose

Central configuration file for supported STAC collections, aliases, Sentinel band lists, processing assets, and default catalogue settings.

### Main responsibilities

- Defines the CDSE STAC endpoint:
  - `https://stac.dataspace.copernicus.eu/v1/search`
- Defines the default STAC page size.
- Registers supported Sentinel collections.
- Defines short aliases such as `olci`.
- Defines the supported Sentinel-1 polarizations.
- Defines Sentinel-2 spectral bands.
- Defines native Sentinel-2 resolutions.
- Defines the reduced set of Sentinel-2 assets required for the `COMBINED` package.
- Defines Sentinel-2 cloud-probability asset naming.
- Defines Sentinel-3 OLCI Level-1 radiance bands.

### Important Sentinel-2 configuration

The code separates Sentinel-2 bands according to their native spatial resolution:

```text
10 m:
B02 B03 B04 B08

20 m:
B05 B06 B07 B8A B11 B12 SCL

60 m:
B01 B09 B10
```

This allows the downloader to avoid downloading ESA-resampled duplicates from multiple resolution folders.

For the virtual/combined Sentinel-2 package, L2A provides most bands and L1C is used separately for B10.

### Role in the project

`config.py` should contain constants and static definitions only. Other files import these values instead of hardcoding product names repeatedly.

---

## `client.py`

### Purpose

Low-level HTTP client for querying the **CDSE STAC catalogue**.

### Main responsibilities

- Builds STAC datetime intervals.
- Builds `/search` POST payloads.
- Sends GET/POST requests to CDSE STAC.
- Handles pagination.
- Retries transient HTTP failures.
- Handles connection and read timeouts.
- Respects the `Retry-After` header when CDSE provides one.
- Prints page progress when `verbose=True`.

### Retryable HTTP responses

The client treats the following as temporary failures:

```text
429  Too Many Requests
500  Internal Server Error
502  Bad Gateway
503  Service Unavailable
504  Gateway Timeout
```

### Important entry point

```python
search_stac_items(...)
```

This returns raw STAC item dictionaries for a bbox, date range, and one or more collections.

### Role in the project

This is the catalogue-discovery layer.

It does **not** download the actual Sentinel product files. Product downloads are handled through CDSE S3 elsewhere in the project.

---

## `parser.py`

### Purpose

Transforms raw STAC items into a consistent internal representation that the rest of the project can understand.

### Main responsibilities

- Resolves collection metadata.
- Extracts acquisition dates.
- Normalizes requested asset names.
- Separates real catalogue assets from processing-only assets.
- Detects Sentinel-1 polarizations.
- Extracts Sentinel-2 bands.
- Interprets Sentinel-3 OLCI assets.
- Compares requested assets with actually available assets.
- Converts raw STAC records into normalized dictionaries.

### Example normalized information

A raw item is converted into information such as:

```text
mission
product
collection
date
datetime
item_id
platform
available_assets
requested_assets
available_requested_assets
unavailable_requested_assets
bbox
```

### Sentinel-specific behavior

#### Sentinel-1

Determines polarizations such as:

```text
VV
VH
HH
HV
```

It first tries STAC properties and can fall back to the Sentinel-1 product ID.

#### Sentinel-2

Recognizes the spectral bands and quality/processing assets defined by the project.

#### Sentinel-3

For OLCI Level-1 products, the STAC catalogue may expose container-style assets rather than one STAC asset per radiance band. The parser exposes the conceptual OLCI radiance bands to the rest of the application.

### Note about `DATAMASK`

The parser contains compatibility logic that treats `DATAMASK` as a processing asset rather than a normal STAC asset.

This should not be interpreted as meaning that the current project depends on the old Sentinel Hub/API Hub for its normal download workflow. The active catalogue/download architecture is CDSE-based.

---

## `cli.py`

### Purpose

Command-line interface for users who want to run the STAC tool from PowerShell, Command Prompt, Bash, or another shell.

Typical entry point:

```bash
python -m stac.cli
```

### Main responsibilities

- Parses command-line arguments.
- Performs STAC availability queries.
- Downloads products.
- Enables bbox clipping.
- Enables packaging.
- Controls worker threads.
- Supports dry runs.
- Supports local inventory checks.
- Saves JSON and CSV results.
- Supports append-only history output.
- Prints readable summary tables.

### Important command-line capabilities

```text
--bbox
--start-date
--end-date
--collections
--assets
--limit
--simple-by-date
--table
--s3-download
--dry-run
--download-dir
--clip-to-bbox
--package
--threads
--overwrite
--stac_check
--append-history
--verbose
```

### Example pipeline

```text
CLI arguments
    ↓
STAC query
    ↓
S3 manifest
    ↓
download
    ↓
conversion
    ↓
clipping
    ↓
optional package
    ↓
JSON / CSV / console output
```

### Role in the project

`cli.py` is primarily a user interface. Most actual processing logic lives in service/helper modules.

---

## `notebook_api.py`

### Purpose

High-level Python/Jupyter API for the project.

This is one of the main user-facing modules and provides functions intended to be called directly from notebooks.

### Main Sentinel entry points

```python
get_s1(...)
get_s2(...)
get_s3(...)
get_all(...)
get_ALL(...)
```

It also provides:

```python
search_available_dates(...)
check_downloaded(...)
```

and Sentinel-2 index/comparison workflows.

---

### `get_s1(...)`

Downloads and packages Sentinel-1.

For packaged GRD workflows it can:

- treat the supplied date as a target date;
- search nearby dates;
- inspect real acquisition footprints;
- select internally consistent acquisition passes;
- select the minimum set of scenes/dates required for AOI coverage;
- mosaic complementary acquisitions;
- create a deterministic target grid;
- package VV/VH data.

Sentinel-1 is radar, so cloud filtering is not applied.

---

### `get_s2(...)`

Downloads Sentinel-2.

For `mission="COMBINED"` it supports the advanced selection used by the multi-mission workflow:

- nearby-date search;
- real AOI footprint evaluation;
- cloud-aware ranking;
- per-pixel cloud-probability evaluation for shortlisted products;
- minimum tile selection;
- multi-date mosaics when one date does not cover the AOI;
- matching L1C B10 acquisition;
- deterministic package grid.

The combined product is effectively:

```text
L2A useful bands
+
SCL
+
cloud probability
+
L1C B10
+
valid-data information
```

`L1C` and `L2A` can also be used directly for simpler selected-band downloads.

---

### `get_s3(...)`

Downloads Sentinel-3 OLCI Level-1 EFR NTC.

Capabilities include:

- nearby-date search;
- AOI coverage selection;
- cloud-aware selection;
- selection of the required OLCI source products;
- packaging of the 21 OLCI radiance bands;
- optional placement onto an externally supplied target grid.

When used through the all-mission workflow, Sentinel-3 can be written onto the exact Sentinel-2 grid using nearest-neighbour resampling.

---

### `get_all(...)` / `get_ALL(...)`

Builds a coordinated Sentinel-1 + Sentinel-2 + Sentinel-3 dataset.

The intended order is:

```text
Requested bbox/date
        ↓
Select Sentinel-2
        ↓
Create/finalize S2 target grid
        ↓
Select S1 near S2 acquisition
        ↓
Package S1 onto S2 grid
        ↓
Select S3 near S2 acquisition
        ↓
Package S3 onto S2 grid
        ↓
Validate common grid/coverage
```

Sentinel-2 is the anchor mission.

The result can therefore have:

```text
same CRS
same affine transform
same width
same height
same pixel origin
same pixel coordinates
```

across S1, S2, and S3.

---

### Sentinel-2 spectral indices

`notebook_api.py` also implements Sentinel-2 spectral-index generation.

Default indices include:

```text
NDVI
NDWI
MNDWI
NDMI
BSI
EVI
EVI2
NBR
NDRE
SAVI
MSAVI
GNDVI
NDBI
CIrededge
BAI
```

It can create PNG previews and work with SCL masking.

---

### Sentinel-2 date comparison

The module contains workflows for comparing two Sentinel-2 dates, including:

- common comparison grid;
- spectral-index differences;
- SCL transitions;
- RGB previews;
- change statistics;
- interpreted change products;
- JSON/CSV outputs.

This supports before/after change-analysis workflows.

---

## `download_journal.py`

### Purpose

Provides resumable and safer downloads.

### How it works

A hash is created from the parameters that define a download run:

```text
bbox
dates
collections
assets
...
```

The journal is stored under:

```text
<output_dir>/.stac_journal/<run_hash>.jsonl
```

When a file finishes downloading, its S3 key is recorded.

If the same run is started again, already completed objects can be recognized and skipped.

### Additional responsibility

It removes leftover:

```text
*.part
```

files from interrupted downloads.

### Thread safety

Completion writes are protected with a `threading.Lock`, allowing the journal to be used in threaded download workflows.

---

## `geotiff_converter.py`

### Purpose

Converts downloaded JPEG 2000 imagery, especially Sentinel-2 JP2 files, into GeoTIFF.

### Main responsibilities

- Detects JP2/J2K/J2C files.
- Detects existing GeoTIFF files.
- Converts JP2 → GeoTIFF using Rasterio/GDAL.
- Preserves the source raster profile/georeferencing.
- Uses DEFLATE compression.
- Enables tiling.
- Enables BigTIFF when needed.
- Can delete the original JP2 after successful conversion.
- Supports threaded conversion.

### Default workflow

```text
B04.jp2
   ↓
Rasterio/GDAL
   ↓
B04.tif
   ↓
optional JP2 deletion
```

### Important functions

```python
convert_jp2_to_geotiff(...)
convert_one_download_result(...)
convert_download_results_to_geotiffs(...)
```

### Role in the project

This module handles format conversion only. Spatial clipping and multi-band packaging occur elsewhere.

---

## `netcdf_clipper.py`

### Purpose

Clips Sentinel-3 NetCDF products to the requested geographic bbox while preserving the NetCDF structure needed for later geolocation and packaging.

### Active OLCI strategy

For OLCI:

1. Open `geo_coordinates.nc`.
2. Read the 2-D latitude/longitude arrays.
3. Determine which source rows/columns overlap the requested bbox.
4. Build a row/column slice.
5. Apply the appropriate slice to variables that use those dimensions.
6. Preserve/copy non-spatial variables.
7. Create clipped NetCDF files.

Conceptually:

```text
full OLCI swath NetCDF
        ↓
2-D latitude / longitude
        ↓
bbox → source row/column window
        ↓
slice NetCDF variables
        ↓
*_clipped.nc
```

### Why this matters

Sentinel-3 OLCI is a swath sensor. It cannot safely be treated as if the source array were already a simple north-up affine raster.

The 2-D geolocation arrays must remain associated with the science data.

### Additional features

- Preserves global attributes.
- Preserves variable attributes.
- Preserves safe compression settings.
- Avoids invalid inherited chunk sizes after clipping.
- Handles existing clipped files for resume behavior.
- Contains older/generalized SLSTR helper logic, although the active project configuration is currently centered on OLCI Level-1 EFR NTC.

### Important functions

```python
compute_bbox_window(...)
clip_netcdf_file(...)
clip_olci_product_folder(...)
clip_sentinel3_product_folder(...)
clip_download_results_to_netcdf_bbox(...)
write_netcdf_clip_metadata(...)
```

---

## `netcdf_to_geotiff.py`

### Purpose

Converts clipped Sentinel-3 NetCDF science variables into correctly georeferenced GeoTIFFs.

### Main problem solved

OLCI source pixels are described by **2-D latitude and longitude arrays**.

A previous/simple approach such as:

```text
min longitude
max longitude
min latitude
max latitude
        ↓
assign one rectangular affine transform
```

is not sufficient because the swath can be rotated or sheared relative to a north-up grid.

This file uses actual geolocation control points.

### Current geolocation approach

```text
OLCI radiance array
        +
2-D latitude/longitude
        ↓
sample Ground Control Points (GCPs)
        ↓
GDAL/Rasterio warp
        ↓
north-up GeoTIFF
```

### Key behavior

- Finds the correct geolocation file.
- Reads latitude/longitude arrays.
- Detects science variables.
- Excludes support/metadata NetCDF variables from normal science output.
- Keeps the primary OLCI radiance variable instead of uncertainty variables.
- Creates a GCP mesh from the 2-D geolocation.
- Reprojects with nearest-neighbour.
- Writes float32 GeoTIFFs with nodata.
- Tags outputs with the geolocation method.
- Supports conversion of folders/results.

### Important functions

```python
find_geolocation_file(...)
read_lat_lon_arrays(...)
get_2d_convertible_variables(...)
_sample_geolocation_gcps(...)
write_geotiff(...)
convert_netcdf_file_to_geotiffs(...)
convert_netcdf_clip_results_to_geotiffs(...)
```

### Role in the S3 pipeline

```text
download OLCI NetCDF
        ↓
netcdf_clipper.py
        ↓
clipped NetCDF + clipped geolocation
        ↓
netcdf_to_geotiff.py
        ↓
georeferenced radiance GeoTIFFs
        ↓
Sentinel-3 packager
```

---

## `event_dataset.py`

### Purpose

Builds larger structured Sentinel-2 event datasets, particularly around EMSR/AOI event definitions.

This is a higher-level dataset-planning and orchestration module.

### Event JSON input

The module expects event/AOI information containing data such as:

```text
event code
event name
event time/date
AOI code
AOI name
bbox
```

It can resolve a direct JSON path or an AOI folder containing `bbox.json`.

### Main responsibilities

- Load EMSR/AOI metadata.
- Search Sentinel-2 candidate dates.
- Evaluate real polygon overlap with the AOI.
- Rank acquisition dates by temporal relevance.
- Evaluate STAC cloud metadata.
- Download/read cloud-probability masks for detailed AOI cloud analysis.
- Select the minimum MGRS/product combination needed to cover an AOI.
- Support complementary multi-date Sentinel-2 mosaics.
- Create/reuse a frozen reference grid for an AOI.
- Verify raster alignment.
- Repair existing stacks onto the frozen grid when configured.
- Build baseline/pre-event/post-event/current datasets.
- Process batches of EMSR/AOI inputs.
- Audit existing event datasets.
- Optionally build Sentinel-1 pairs aligned to Sentinel-2.

### Coverage logic

The module uses actual STAC item geometry, not only bbox intersection.

Conceptually:

```text
AOI polygon
   ∩
Sentinel footprint
   ↓
real overlap area
   ↓
AOI coverage %
```

It also supports buffered AOI coverage to avoid choosing products that only barely intersect an AOI edge.

### Cloud-aware selection

The selection process first considers spatial geometry and then performs more expensive cloud-mask analysis for shortlisted candidates.

This is particularly useful for large AOIs, where one MGRS tile may not cover the entire target.

### Frozen reference grid

One important feature is:

```text
reference_grid.json
```

Once an AOI reference grid exists, other dates can be checked/reprojected against the same grid.

This is important for temporal machine-learning/change-detection datasets because:

```text
Date A pixel [row, col]
Date B pixel [row, col]
```

should correspond to the same ground coordinate.

### Important public workflows

```python
load_emsr_event(...)
select_sentinel2_near_date(...)
plan_event_dataset(...)
download_event_dataset(...)
build_event_dataset(...)
discover_event_inputs(...)
audit_existing_event_alignment(...)
build_event_batch(...)
```

---

## `export.py`

### Purpose

Writes availability/search results to persistent files.

### Supported output styles

#### Latest-result JSON

```python
save_json(...)
```

Overwrites the existing file with the latest result.

#### JSON Lines history

```python
append_jsonl(...)
```

Appends one full run per line so previous searches are preserved.

#### Summary CSV

```python
save_summary_csv(...)
```

Writes a flattened availability summary.

#### Append-only CSV history

```python
append_summary_csv(...)
```

Appends rows and adds metadata such as:

```text
run_id
created_at_utc
request_bbox
request_start_date
request_end_date
request_collections
request_requested_assets
```

### Role in the project

This file is responsible for persistence/reporting only; it does not perform STAC searches or raster processing.

---

## `local_inventory.py`

### Purpose

Scans the local output directories and reports which Sentinel products/dates have already been downloaded.

No CDSE request is needed.

### Main responsibilities

- Recognizes Sentinel collection directories.
- Recognizes `YYYY-MM-DD` date directories.
- Filters by mission:
  - `ALL`
  - `S1`
  - `S2`
  - `S3`
- Counts product folders.
- Finds collection folders recursively.
- Builds an inventory dictionary.
- Prints a readable local report.

### Example use

From the Python API:

```python
check_downloaded(missions="S2")
```

or from the CLI:

```bash
python -m stac.cli --stac_check S2
```

### Role in the project

Useful for checking what already exists locally without querying CDSE again.

---

# Additional project files added in this revision

## `validation.py`

### Purpose

Central input-validation layer used before availability searches and downloads are allowed to run.

### Main responsibilities

- Validates a bbox as exactly four EPSG:4326 coordinates in `[min_lon, min_lat, max_lon, max_lat]` order.
- Checks longitude/latitude ranges and ensures min values are smaller than max values.
- Parses `YYYY-MM-DD` dates and validates start/end ordering.
- Validates requested STAC collections against `config.py`.
- Validates requested bands/assets against the mission-specific allowed asset lists.
- Accepts shortcut keywords such as `ALL`, `10M`, `20M`, and `60M` without treating them as literal band names.
- Expands collection aliases to their real STAC collection IDs.

### Important functions

```python
validate_bbox(...)
validate_date_range(...)
validate_collections(...)
validate_requested_assets(...)
validate_availability_request(...)
normalize_collection_name(...)
normalize_collection_names(...)
```

### Role in the project

This is the guard layer between user input and the STAC/download pipeline. It prevents malformed requests from reaching CDSE or the local processing stages.

---

## `s3_client.py`

### Purpose

Creates the authenticated **CDSE S3-compatible boto3 client** used for EOData access.

### Configuration

The file reads credentials and connection information from environment variables or `.env`:

```text
CDSE_S3_ENDPOINT_URL
CDSE_S3_ACCESS_KEY
CDSE_S3_SECRET_KEY
CDSE_S3_REGION      # optional, default: default
CDSE_S3_BUCKET      # optional, default: eodata
```

It stores those settings in the immutable `CdseS3Config` dataclass.

### Client behavior

`create_cdse_s3_client()` creates a boto3 S3 client using:

```text
Signature version: s3v4
Addressing style:  path
```

This is the low-level authenticated connection used by `s3_downloader.py`, the Sentinel-3 cloud selector, and other code that needs direct access to the CDSE `eodata` bucket.

### Important functions

```python
load_cdse_s3_config(...)
create_cdse_s3_client(...)
get_cdse_bucket_name(...)
```

### Role in the project

`client.py` talks to the **STAC catalogue**. `s3_client.py` talks to the **actual CDSE object store**. Keeping those responsibilities separate makes catalogue discovery independent from authenticated file download.

---

## `s3_downloader.py`

### Purpose

Translates STAC products into the exact CDSE S3 objects the project wants to retain, builds the local download manifest, and downloads those objects safely.

### Main responsibilities

- Reads S3-like `href` values from STAC assets.
- Extracts the real EOData object key.
- Finds `.SAFE/` and `.SEN3/` product prefixes.
- Lists all S3 objects under a selected product.
- Applies mission-specific filters so unnecessary source files are not downloaded.
- Creates short, predictable local product/folder names.
- Builds one manifest record per retained S3 object.
- Downloads objects using boto3.
- Uses `.part` temporary files so interrupted transfers do not leave a corrupted final filename.
- Integrates with `DownloadJournal` to resume/reuse previously completed work.
- Resolves objects that have already been transformed from JP2 → TIFF → clipped TIFF.

### Sentinel-1 filtering

The active compact Sentinel-1 workflow keeps only measurement TIFFs for the requested polarizations, such as:

```text
VV
VH
HH
HV
```

Calibration/noise/annotation files are deliberately excluded from the compact VV/VH package workflow.

### Sentinel-2 filtering

The downloader avoids downloading ESA-resampled duplicates from all three resolution folders. It retains each band from its native-resolution location, plus the metadata needed by the current pipeline.

For L2A quality data it keeps the selected `MSK_CLDPRB_20m` cloud-probability raster while rejecting most other large quality-mask rasters that the current package/index workflow does not consume.

It also skips preview/browser products such as thumbnails, quicklooks, HTML pages, and preview images.

### Sentinel-3 filtering

The active final OLCI Level-1 EFR NTC source set is deliberately compact:

```text
Oa01_radiance.nc ... Oa21_radiance.nc
geo_coordinates.nc
xfdumanifest.xml
```

`geo_coordinates.nc` is retained temporarily because correct OLCI clipping/georeferencing depends on its 2-D latitude/longitude arrays. Cloud-selection support files such as `qualityFlags.nc` may be downloaded temporarily by `sentinel3_selector.py`, but they are not part of the final science-download manifest.

### Local output structure

The downloader produces structured folders of the form:

```text
<output_dir>/
  <collection>/
    <date>/
      <short_product_folder>/
        ...retained product files...
```

### Important functions

```python
find_product_prefixes_for_item(...)
list_s3_objects_under_prefix(...)
should_keep_s3_object(...)
build_s3_download_manifest(...)
download_s3_object(...)
download_manifest(...)
```

### Role in the project

This is the bridge between **STAC item metadata** and **actual bytes downloaded from CDSE EOData**.

---

## `service.py`

### Purpose

Central orchestration layer that connects validation, STAC search, S3 manifest creation, download, format conversion, clipping, and mission packaging.

This is one of the most important internal files in the project.

### Availability functions

```python
get_available_dates(...)
get_available_assets_by_date(...)
```

These functions:

1. normalize collection names;
2. validate the request;
3. query CDSE STAC through `client.py`;
4. normalize records with `parser.py`;
5. group results by mission/product/date;
6. build compact summaries.

### Main download entry point

```python
download_available_assets_from_s3(...)
```

It coordinates the full pipeline:

```text
request
  ↓
validation
  ↓
STAC search
  ↓
selected item filtering
  ↓
S3 manifest
  ↓
download
  ↓
conversion
  ↓
clipping
  ↓
optional mission packaging
```

### Fused per-file pipeline

For normal raster products, `download_convert_clip_manifest()` intentionally processes one file through:

```text
download → convert → clip
```

before moving on.

The reason is disk usage: the code avoids first downloading every full product, then converting every product, then clipping every product. At most approximately `max_workers` large intermediates need to exist at a time.

When multiple threads are enabled, worker status lines can report whether each worker is currently downloading, converting, or clipping.

### Virtual Sentinel-2 handling

The special `sentinel-2` collection is not a physical CDSE collection. `service.py` routes it through a dedicated workflow that combines:

```text
selected Sentinel-2 L2A products
+
matching same-date/same-tile/orbit L1C B10
```

and passes those sources to the Sentinel-2 packager.

### Sentinel-3 handling

Sentinel-3 bypasses the generic JP2 conversion path because the active source format is NetCDF. Its route is:

```text
S3 download
  ↓
NetCDF bbox clipping
  ↓
NetCDF → GeoTIFF conversion
  ↓
OLCI package creation
```

The clipped NetCDFs are preserved until OLCI package creation because the packager still requires the 2-D geolocation arrays for accurate direct-to-grid warping.

### Packaging support

`service.py` dispatches package requests to:

```text
Sentinel-1 GRD       → sentinel1_packager.py
Sentinel-2 COMBINED  → sentinel2_packager.py
Sentinel-3 OLCI L1   → sentinel3_packager.py
```

It also supports explicit target grids so S1/S3 can be forced onto the exact Sentinel-2 grid during `get_ALL()`.

### Other responsibilities

- Dry-run manifest generation.
- Download size estimation.
- Selection of largest/smallest candidate items when required.
- Matching Sentinel-2 L1C counterparts to selected L2A products.
- Cleanup of source folders only after package verification.
- Aggregated status/count reporting.

---

## `raster_clipper.py`

### Purpose

Clips GeoTIFF-based Sentinel data to the requested bbox and, when requested, can project a raster **directly onto a supplied exact target grid**.

### Normal clipping path

For ordinary GeoTIFFs with a valid CRS/affine transform:

```text
EPSG:4326 bbox
   ↓
transform bbox into raster CRS
   ↓
rasterio.mask(..., crop=True)
   ↓
*_clipped.tif
```

### Sentinel-1 GCP fallback

Some Sentinel-1 GRD measurement TIFFs may not expose a normal raster CRS/affine grid but do contain valid Ground Control Points (GCPs).

For those files the module can:

1. detect the missing direct CRS;
2. read embedded GCPs;
3. warp the measurement to a georeferenced raster in memory;
4. clip the result safely.

### Exact target-grid mode

When `target_grid` is supplied, the raster is reprojected **directly to that grid** rather than performing a separate intermediate warp.

This is especially important for the cross-mission workflow:

```text
Sentinel-1 source
      ↓
direct reprojection
      ↓
exact Sentinel-2 CRS + transform + width + height
```

Nearest-neighbour resampling is used in this target-grid path.

### Additional responsibilities

- Shortens verbose Sentinel-1/Sentinel-2 filenames for clipped outputs.
- Avoids clipping files that already end in `_clipped`.
- Supports threaded clipping across independent files.
- Writes one `clip_metadata.json` per product folder.
- Can delete the larger pre-clipped source after a successful clipped output is created.

### Important functions

```python
clip_geotiff_to_bbox(...)
clip_one_conversion_result(...)
clip_conversion_results_to_bbox(...)
write_clip_metadata(...)
```

---

## `sentinel1_packager.py`

### Purpose

Builds the final compact **Sentinel-1 GRD package** used by the project.

Its normal output is one two-band GeoTIFF containing:

```text
Band 1 = VV
Band 2 = VH
```

The module can combine multiple selected Sentinel-1 GRD scenes into one AOI-wide package and, when an external target grid is supplied, place the final VV/VH raster onto that exact grid.

### Input expected by the packager

The packager works from the clipped Sentinel-1 measurement TIFFs produced earlier in the pipeline.

It searches selected product folders for files inside the Sentinel-1 `measurement` structure and recognizes the polarization from either the shortened project filename or the original longer COG filename.

Examples include:

```text
s1a-iw-grd-vv_clipped.tiff
s1a-iw-grd-vh_clipped.tiff
```

and older/legacy names that still contain the acquisition timestamp.

The code deliberately handles duplicate legacy/canonical filenames and prefers the current shortened representation, so the same measurement is not accidentally packaged twice.

### Supported package layout

The compact package currently requires exactly:

```text
VV
VH
```

`add_valid_data_mask=True` is intentionally rejected.

The packager does not create a calibrated sigma0/gamma0 product and does not perform SAR calibration itself. It packages the Sentinel-1 GRD measurement rasters provided by the preceding download/clip stages.

### Target-grid behavior

The key function is:

```python
package_sentinel1_grd_date(...)
```

There are two operating modes.

#### Standalone Sentinel-1 package

If no `target_grid` is supplied, the first valid clipped Sentinel-1 measurement defines the package grid.

Conceptually:

```text
clipped S1 measurement
        ↓
use its CRS / transform / width / height
        ↓
VV + VH package
```

#### Exact cross-mission package

If `target_grid` is supplied, the module normalizes and uses that exact grid.

This is the intended S1-to-S2 alignment workflow:

```text
Sentinel-2 reference grid
        ↓
CRS
transform
width
height
        ↓
Sentinel-1 VV + VH
        ↓
same exact raster grid
```

If a Sentinel-1 source already has exactly the requested CRS, transform, width, and height, it is read directly with **no second resampling**.

If reprojection is necessary, it uses **nearest-neighbour** resampling.

### Multiple-scene mosaicking

A large AOI may require more than one Sentinel-1 acquisition/product.

For each polarization, the packager:

1. gathers the selected VV or VH measurement rasters;
2. projects each one onto the common target grid;
3. fills previously empty target pixels with valid source pixels;
4. produces one mosaicked VV layer and one mosaicked VH layer.

Conceptually:

```text
VV scene 1 ─┐
VV scene 2 ─┼──> VV mosaic
VV scene N ─┘

VH scene 1 ─┐
VH scene 2 ─┼──> VH mosaic
VH scene N ─┘

VV mosaic + VH mosaic
        ↓
vv_vh_stacked_clipped.tif
```

Source priority is deterministic, and already-filled pixels are not overwritten by later sources.

### Coverage validation

The module measures the percentage of the target grid where **both VV and VH are valid**.

```text
valid pixel = VV != 0 AND VH != 0
```

The package can enforce:

```python
minimum_valid_coverage_percent=...
```

If the common VV/VH coverage is lower than the requested threshold, packaging fails instead of silently accepting an incomplete raster.

This check is also applied to an already-existing package. A stale/partial package that does not meet the required coverage can be rebuilt rather than being silently reused.

### Data type and NoData policy

The source GRD rasters are required to use integer data.

All VV/VH sources in one package must use the same integer dtype.

The package keeps that integer dtype and uses:

```text
NoData = 0
```

The output is written as a tiled, DEFLATE-compressed GeoTIFF with BigTIFF enabled when safer for large rasters.

### Output structure

For one selected product, the product folder name is preserved.

For multiple selected products, the package folder becomes:

```text
S1_IW_GRD_MOSAIC_<scene_count>
```

The final raster is:

```text
output/
└── packages/
    └── sentinel-1/
        └── YYYY-MM-DD/
            └── <product-or-mosaic-folder>/
                └── vv_vh_stacked_clipped.tif
```

The two output band descriptions are explicitly written as:

```text
VV
VH
```

### Grid fingerprint and verification

The module reuses Sentinel-2 grid utilities:

```python
normalize_target_grid(...)
target_grid_fingerprint(...)
```

The fingerprint provides a deterministic identifier for the exact CRS/transform/shape combination.

After writing the output, the file is reopened and checked for:

```text
correct CRS
correct affine transform
correct width
correct height
exactly 2 bands
band descriptions = ("VV", "VH")
```

If this post-write verification fails, the new TIFF is deleted and the operation raises an error.

This prevents a package that only approximately matches the requested grid from being treated as valid.

### Existing-package behavior

When `overwrite=False` and the final TIFF already exists, the code does not blindly skip it.

It first checks that the existing file:

- matches the requested target grid;
- contains exactly two bands;
- has `VV` and `VH` as its band descriptions;
- satisfies the optional minimum common-coverage threshold.

Only then is it safely reused.

### Optional source cleanup

With:

```python
cleanup_source=True
```

the selected source product folders can be removed **after** a valid package has been produced or verified.

If packaging fails the coverage checks, the source products are retained for inspection instead of being deleted.

### Important functions

```python
resolve_sentinel1_date_dir(...)
extract_polarization(...)
find_clipped_measurements(...)
package_sentinel1_grd_date(...)
```

### Role in the full `get_ALL()` workflow

Within the all-mission workflow, Sentinel-2 defines the reference pixel grid first.

Then Sentinel-1 packaging receives that grid:

```text
S2 target grid
     ↓
sentinel1_packager.py
     ↓
VV/VH mosaic
     ↓
exact S2 CRS + transform + width + height
```

This is the reason the final Sentinel-1 package can later participate in the cross-mission grid validation and the S1/S2/S3 supercube.

---

## `sentinel2_packager.py`

### Purpose

Builds dataset-ready Sentinel-2 multiband stacks on deterministic projected pixel grids.

This file contains the main mathematical grid logic used throughout the project.

### Target-grid construction

```python
build_target_grid(...)
```

Given:

```text
bbox in EPSG:4326
+
target resolution in metres
```

it chooses a projected CRS, normally the local UTM zone, transforms the bbox into that CRS, calculates width/height, and creates the north-up affine transform.

The resulting grid defines:

```text
CRS
transform
width
height
bounds
resolution_m
```

### Grid validation utilities

The module provides:

```python
normalize_target_grid(...)
target_grid_to_jsonable(...)
target_grid_fingerprint(...)
target_grids_equal(...)
```

`target_grids_equal()` defines exact equality as:

```text
same CRS
same affine transform
same width
same height
```

This is the foundation for exact pixel correspondence across dates and missions.

### Storage policy

Current Sentinel-2 package stacks are stored as:

```text
dtype:  uint16
NoData: 65535
```

The package preserves the integer Sentinel-2 DN/class/probability values instead of converting the normal Sentinel-2 stack to float32.

Before writing a source as uint16, the code explicitly checks that the source dtype can be represented losslessly.

### Resampling policy

All Sentinel-2 layers use **nearest-neighbour** resampling.

This aligns native 20 m and 60 m layers to the selected target grid without inventing interpolated values. It does not create real 10 m information in those originally coarser bands.

### Standard multiband packaging

```python
package_sentinel2_date(...)
```

Mosaics the requested bands onto one target grid and optionally derives `VALID_DATA_MASK`.

### COMBINED Sentinel-2 package

The project's virtual Sentinel-2 product is assembled from:

```text
L2A:
B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12
SCL
CLOUD_PROBABILITY

L1C:
B10 → output name B10_L1C

Derived:
VALID_DATA_MASK
```

The `B10_L1C` name makes the processing level explicit because B10 is taken from Level-1C while the rest of the main reflectance bands are from Level-2A.

### Large-AOI and multi-date mosaics

```python
package_sentinel2_combined_mosaic(...)
```

supports a large AOI that may require multiple MGRS tiles or complementary ground tracks from nearby dates.

The package:

- keeps selector priority order;
- warps every source to one target grid;
- uses first-valid-pixel precedence in overlap areas;
- streams the mosaic block-by-block rather than allocating all full-island arrays at once;
- records every `source_date` and whether the package is a multi-date mosaic.

A multi-date package is therefore **spatially aligned but temporally heterogeneous**. This distinction is important for change-detection training.

### Metadata and provenance

The packager records:

```text
target grid
fingerprint
band order
source files
source dates
tiles
missing bands
missing tile sources
processing mode
```

It also merges retained source XML/`manifest.safe` metadata and clipping metadata into package-side provenance files.

---

## `sentinel3_selector.py`

### Purpose

Selects the most suitable Sentinel-3 OLCI Level-1 EFR NTC acquisition using **real AOI coverage plus AOI-specific cloud/bright-pixel information**.

### Acquisition-pass grouping

OLCI products that share a calendar date are not automatically mixed together.

The selector groups scenes by physical acquisition pass using platform/orbit metadata. This avoids combining unrelated Sentinel-3A/Sentinel-3B or different-orbit passes just because they occurred on the same day.

### Spatial coverage

Each candidate scene is intersected with the requested AOI in a projected CRS. The selector can combine adjacent OLCI scene segments from one pass and choose the **minimum number of scenes** required to reach the requested coverage target.

### AOI cloud evaluation

For shortlisted OLCI products, the selector temporarily downloads:

```text
qualityFlags.nc
geo_coordinates.nc
```

It then evaluates only geolocated pixels inside the requested bbox.

The current cloud proxy uses the OLCI Level-1 `bright` quality flag while excluding pixels marked `invalid`.

These support files are placed in a temporary directory and are not retained in the final dataset.

### Nearby-date selection

```python
select_closest_cloud_aware_olci_l1(...)
```

searches within `±search_days` of the target date and checks the closest candidate dates first. Temporal ties prefer the pre-target acquisition.

A date is preferred when its minimum scene set:

```text
reaches the AOI union coverage target
+
passes the requested cloud threshold
```

If no checked date passes the cloud threshold but coverage-qualified dates exist, the selector can fall back to the least-cloudy measured candidate.

### Important functions

```python
evaluate_olci_item_cloud(...)
select_olci_l1_for_date(...)
select_closest_cloud_aware_olci_l1(...)
```

---

## `sentinel3_packager.py`

### Purpose

Creates the final dataset-ready Sentinel-3 package. The **active workflow is restricted to OLCI Level-1 EFR NTC**.

### Final science content

The current OLCI package contains exactly:

```text
Oa01_radiance
Oa02_radiance
...
Oa21_radiance
```

in one 21-band float32 GeoTIFF.

Uncertainty layers, quality flags, masks, tie grids, instrument data, and meteorological ancillary rasters are intentionally not part of the active final science stack.

### Native and external target-grid modes

Without an explicit target grid, the packager builds the normal OLCI output grid at approximately 300 m.

When a target grid is supplied by `get_ALL()`, the output can instead be written as:

```text
measurements_aligned_to_reference.tif
```

with the exact supplied:

```text
CRS
transform
width
height
```

### Correct OLCI geolocation

For accurate packaging the module does **not** treat the OLCI swath as a simple rectangular affine source.

For every radiance band it uses:

```text
radiance NetCDF
+
geo_coordinates NetCDF
        ↓
2-D latitude / longitude
        ↓
GCP/geolocated warp
        ↓
target grid
```

The recorded method is:

```text
2d_lat_lon_gcp_direct_to_target_grid
```

Nearest-neighbour resampling is used.

### Multi-scene OLCI mosaic

```python
package_olci_l1_mosaic(...)
```

can mosaic several selected OLCI segments into one AOI-wide 21-band package. It writes one target band at a time so all 21 full-size bands are never held in memory simultaneously.

The output is verified after writing for:

```text
21 expected bands
correct band descriptions
correct CRS
correct affine transform
correct width/height
```

It can also enforce a minimum percentage of target-grid pixels for which all 21 bands are valid.

### Cleanup

After a verified package is complete, the function can remove the temporary source NetCDF/product directories and preserve the source manifest/provenance beside the package.

---

## `sentinel2_compositor.py`

### Purpose

Builds **cloud-aware temporal Sentinel-2 composites** from already packaged and pre-aligned Sentinel-2 stacks.

This is different from the packager:

```text
sentinel2_packager.py
    → makes one package from selected source products

sentinel2_compositor.py
    → combines several existing package dates into clearer temporal timesteps
```

### Input policy

The compositor reads only local package stacks under a structure such as:

```text
packages/sentinel-2/<date>/<product>/*_stack.tif
```

It does not go back to the raw single-band Sentinel-2 download folders.

It expects those packages to already match the compositor target grid exactly. If a package is not aligned, the compositor refuses to read it instead of silently reprojecting it.

### Clear-pixel logic

Per-pixel validity is based primarily on the Sentinel-2 `SCL` band, with `VALID_DATA_MASK` used as an extra protection against real missing-data gaps.

By default the following SCL classes are excluded from clear observations:

```text
0   No data
1   Saturated / defective
3   Cloud shadow
8   Cloud medium probability
9   Cloud high probability
10  Thin cirrus
```

### Windowed temporal filling

Each spatial window can use a different number of candidate dates.

For one output window:

```text
reference date
   ↓
fill clear pixels
   ↓
next candidate date fills only remaining gaps
   ↓
continue until coverage threshold is reached
```

This allows cloudy parts of the AOI to draw from later dates without forcing the entire AOI to use the same temporal depth.

### Extra temporal bands

The compositor adds:

```text
AGE_DAYS
GAP_DAYS
```

`AGE_DAYS` records how many days after the reference date the value at each pixel actually came from.

`GAP_DAYS` records the elapsed days since the previous composite reference date and is constant across one output frame.

These bands provide temporal context to downstream models when composite spacing is irregular.

### Main functions

```python
build_one_composite(...)
build_all_sentinel2_composites(...)
```

The second function walks through the locally available date sequence and creates back-to-back, non-overlapping composite timesteps.

---

## `sentinel_supercube.py`

### Purpose

Combines the **final packaged Sentinel-1, Sentinel-2, and Sentinel-3 TIFFs into one multiband BigTIFF** containing every band from all three missions.

### Safety requirement

Before stacking anything, the builder checks that the three packages have exactly the same:

```text
CRS
transform
width
height
```

By default it refuses to proceed if any of these differ.

The function intentionally does **not** resample or shift source rasters.

### Band order

The final cube is written in this order:

```text
all Sentinel-1 bands
then all Sentinel-2 bands
then all Sentinel-3 bands
```

Output band names are mission-prefixed, for example:

```text
S1_VV
S1_VH
S2_B04
S2_B08
S3_Oa17_radiance
```

The actual source band descriptions are discovered from each input TIFF rather than hardcoded.

### Common storage type

A GeoTIFF uses one datatype for all bands, so the supercube defaults to:

```text
float32
common NoData = NaN
```

Masked/nodata pixels from each source are standardized to NaN in the derived cube.

### Large-file handling

The cube is processed window-by-window so the entire three-mission dataset is never loaded into RAM simultaneously.

The output uses tiled BigTIFF storage and configurable compression. A JSON sidecar records every source and cube band mapping.

### Main function

```python
build_sentinel_supercube(...)
```

Short alias:

```python
build_supercube(...)
```

---

## `cross_mission_coastline_alignment.py`

### Purpose

Standalone validator for checking whether the final S1/S2/S3 packages are on the same mathematical grid and whether their geographic content is plausibly aligned along coastlines.

It does not modify the source TIFFs.

### Layer 1 — exact mathematical grid test

The authoritative pixel-grid test compares:

```text
CRS
affine transform
width
height
```

It also calculates pixel-center coordinates at sample rows/columns and reports the maximum X/Y difference against the Sentinel-2 reference.

### Layer 2 — coastline visual test

The script generates synthetic three-channel images using bands from all three missions.

Primary combination:

```text
R = Sentinel-1 VV
G = Sentinel-2 B08
B = Sentinel-3 Oa17_radiance
```

Secondary combination:

```text
R = Sentinel-1 VH
G = Sentinel-2 B04
B = Sentinel-3 Oa08_radiance
```

For each combination it can create:

```text
raw RGB composite
edge RGB composite
S1-vs-S2 red/cyan edges
S1-vs-S3 red/cyan edges
S2-vs-S3 red/cyan edges
```

Coincident strong edges tend toward white/neutral. Persistent colored fringes indicate areas worth inspecting.

### Full-AOI and zoom behavior

Whole-AOI rasters are downsampled only for display. The source data are not changed.

The Crete convenience wrapper also generates full-resolution local coastline zooms around predefined north-coast locations.

### Automatic package discovery

If exact TIFF paths are not supplied, the script recursively searches the package root, identifies candidate final S1/S2/S3 outputs, and prefers the largest package trio sharing an exact common grid.

### Main functions

```python
exact_grid_report(...)
run_alignment_test(...)
run_crete_alignment_test(...)
```

The run writes an `alignment_report.json` plus the generated PNG diagnostics.

### Interpretation limit

An exact target-grid match does **not** mean Sentinel-3 has 10 m native information. OLCI remains approximately 300 m natively, so blockier coastlines are expected even when every output cell lies on the same 10 m target grid.

---

## `grid_alignment_test.ipynb`

### Purpose

Small notebook wrapper around `cross_mission_coastline_alignment.py`.

It exists so the grid/coastline validation can be run interactively without modifying the main downloader notebook.

### Current workflow

The notebook:

1. imports `run_crete_alignment_test`;
2. runs the validator against a package root;
3. can run a year-specific package tree such as `packages/2026`;
4. displays generated diagnostic images inline;
5. returns the report status.

It also includes a short explanation of the RGB edge interpretation:

```text
R = Sentinel-1
G = Sentinel-2
B = Sentinel-3
```

A white/neutral coastline indicates overlapping edge evidence, while colored fringes are the locations to inspect.

---

## `sentinel_downloader.ipynb`

### Purpose

Main interactive notebook for operating and demonstrating the project.

It exposes the high-level Python API without requiring the user to manually call the lower-level modules.

### Environment/bootstrap section

The notebook:

- requires Python 3.12;
- searches for the local project checkout;
- can clone the configured repository as a fallback;
- installs `requirements.txt` into the active notebook kernel;
- adds the project to `sys.path`;
- loads the high-level API from `stac.notebook_api`.

### Credential handling

It checks for CDSE S3 credentials from environment variables or `.env` and deliberately does not print secret values.

### Main operational sections

The notebook currently contains sections for:

```text
common bbox/date/output settings
EMSR batch planning and downloading
STAC availability search
local downloaded-data inventory
smart standalone Sentinel-1 download
cloud-aware standalone Sentinel-2 COMBINED download
selected-band Sentinel-2 examples
cloud/coverage-aware Sentinel-3 OLCI download
all-mission get_ALL() run
dry-run examples
Sentinel-2 spectral indices
Sentinel-2 two-date persistence/change comparison
EMSR event spectral indices
EMSR event comparison
S1+S2+S3 supercube creation
```

### Standalone mission behavior documented in the notebook

The notebook explains that standalone mission calls now share the important selection capabilities of `get_ALL()` where applicable:

- Sentinel-1 can search nearby acquisitions and mosaic complementary coverage.
- Sentinel-2 COMBINED can use cloud/coverage-aware nearby-date selection and large-AOI multi-date mosaics.
- Sentinel-3 OLCI can search nearby dates and use cloud/coverage-aware scene selection.

Cross-mission alignment is only relevant when more than one mission is being combined.

### Supercube cell

The final section asks for the exact three packaged TIFF paths and calls:

```python
build_sentinel_supercube(...)
```

to produce the all-band S1/S2/S3 cube described earlier in this README.

---

# How the major workflows connect

## Availability-only query

```text
cli.py / notebook_api.py
        ↓
client.py
        ↓
CDSE STAC
        ↓
raw STAC items
        ↓
parser.py
        ↓
normalized availability
        ↓
export.py
```

---

## Sentinel-2 download

```text
notebook_api.py / cli.py
        ↓
service.py
        ↓
client.py → CDSE STAC
        ↓
s3_downloader.py → CDSE EOData/S3
        ↓
download_journal.py
        ↓
geotiff_converter.py
        ↓
raster clipping
        ↓
Sentinel-2 packager
        ↓
final packaged TIFF
```

---

## Sentinel-3 OLCI download

```text
notebook_api.py
        ↓
cloud + coverage selection
        ↓
service.py
        ↓
CDSE STAC + EOData/S3
        ↓
OLCI NetCDF files
        ↓
netcdf_clipper.py
        ↓
clipped NetCDF files
        ↓
netcdf_to_geotiff.py
        ↓
georeferenced OLCI radiance rasters
        ↓
Sentinel-3 packager
        ↓
final 21-band package
```

---

## Three-mission aligned dataset

```text
get_ALL(...)
     │
     ├── Sentinel-2 selection/package
     │          ↓
     │   reference target grid
     │
     ├── Sentinel-1 selection
     │          ↓
     │   package on S2 grid
     │
     └── Sentinel-3 selection
                ↓
         package on S2 grid
                ↓
        cross-mission validation
```

Expected final mathematical relationship:

```text
S1.crs       == S2.crs       == S3.crs
S1.transform == S2.transform == S3.transform
S1.width     == S2.width     == S3.width
S1.height    == S2.height    == S3.height
```

This guarantees that the final target-grid pixel coordinate `[row, col]` refers to the same map coordinate across the three packaged rasters.

It does **not** mean that the three sensors contain identical visual information. Sentinel-1 SAR, Sentinel-2 MSI, and Sentinel-3 OLCI have different sensor physics and native spatial resolutions.

---

## CDSE S3 download / processing pipeline

```text
STAC item
   ↓
s3_downloader.py
   │  find product prefix
   │  list EOData objects
   │  keep only useful mission files
   ↓
manifest
   ↓
service.py
   ↓
DownloadJournal + s3_client.py
   ↓
per-file processing
   ├── S1/S2: download → JP2/TIFF handling → raster_clipper.py
   └── S3:    download → netcdf_clipper.py → netcdf_to_geotiff.py
   ↓
mission packager
```

---

## Sentinel-2 temporal compositor

```text
already packaged, exactly aligned S2 dates
           ↓
sentinel2_compositor.py
           ↓
SCL + VALID_DATA_MASK clear-pixel test
           ↓
window-by-window filling from nearby dates
           ↓
S2 composite stack
+
AGE_DAYS
+
GAP_DAYS
```

---

## Three-mission supercube

```text
final packaged S1 TIFF
        +
final packaged S2 TIFF
        +
final packaged S3 TIFF
        ↓
exact grid check
        ↓
sentinel_supercube.py
        ↓
one BigTIFF containing every source band
        ↓
JSON band/provenance mapping
```

---

## Cross-mission alignment validation

```text
final S1/S2/S3 package trio
          ↓
cross_mission_coastline_alignment.py
          ├── exact header/grid equality
          ├── sampled pixel-center equality
          └── coastline RGB/edge diagnostics
          ↓
alignment_report.json + PNG previews/zooms
```

`grid_alignment_test.ipynb` is the interactive notebook wrapper for this validator.

---

# Short reference table

| File | Main role |
|---|---|
| `config.py` | Constants, supported collections, band lists, aliases, CDSE STAC endpoint |
| `client.py` | CDSE STAC HTTP search client, pagination, timeouts, transient-error retries |
| `parser.py` | Normalize STAC items, missions, dates, polarizations, and available/requested assets |
| `validation.py` | Validate bbox, dates, collections, assets, and collection aliases |
| `cli.py` | Command-line user interface |
| `notebook_api.py` | Main high-level Python API for S1/S2/S3/ALL, indices, comparisons, and selection workflows |
| `sentinel_downloader.ipynb` | Main interactive notebook for operating the full project |
| `service.py` | Central STAC → S3 → convert → clip → package orchestration layer |
| `s3_client.py` | Authenticated boto3 connection to CDSE EOData S3 |
| `s3_downloader.py` | Product-prefix discovery, mission-specific S3 filtering, manifest creation, safe object download |
| `download_journal.py` | Resume interrupted S3 downloads and clean leftover `.part` files |
| `geotiff_converter.py` | JP2 → GeoTIFF conversion |
| `raster_clipper.py` | GeoTIFF bbox clipping, Sentinel-1 GCP handling, optional direct exact-grid reprojection |
| `sentinel1_packager.py` | Compact VV/VH Sentinel-1 GRD mosaicking, coverage validation, and optional exact placement on an external/S2 target grid |
| `netcdf_clipper.py` | Spatial clipping of Sentinel-3 NetCDF swaths while preserving geolocation structure |
| `netcdf_to_geotiff.py` | 2-D geolocation/GCP-based Sentinel-3 NetCDF → GeoTIFF conversion |
| `sentinel2_packager.py` | Deterministic target-grid creation and Sentinel-2 multiband/COMBINED/multi-date packaging |
| `sentinel2_compositor.py` | Cloud-aware temporal compositing of already packaged/aligned Sentinel-2 dates |
| `sentinel3_selector.py` | Cloud/coverage/pass-aware OLCI Level-1 scene/date selection |
| `sentinel3_packager.py` | 21-band OLCI radiance packaging and direct 2-D-geolocation warp to native or external target grid |
| `sentinel_supercube.py` | Stack every band from exact-grid S1/S2/S3 final packages into one BigTIFF |
| `cross_mission_coastline_alignment.py` | Exact grid/pixel-center validation plus coastline RGB/edge diagnostics |
| `grid_alignment_test.ipynb` | Interactive wrapper for the cross-mission alignment validator |
| `event_dataset.py` | EMSR/AOI event planning, cloud/coverage selection, frozen-grid dataset generation |
| `export.py` | JSON/JSONL/CSV persistence |
| `local_inventory.py` | Scan/report locally downloaded Sentinel products without calling CDSE |

---
