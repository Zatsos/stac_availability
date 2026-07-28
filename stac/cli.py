from __future__ import annotations

import argparse
import json
from pathlib import Path

from stac.export import (
    append_jsonl,
    append_summary_csv,
    create_run_id,
    save_json,
    save_summary_csv,
)

from stac.service import (
    download_available_assets_from_s3,
    get_available_assets_by_date,
    get_available_dates,
)

from stac.local_inventory import print_local_stac_report


_CLI_EPILOG = r"""
SUPPORTED COLLECTIONS
─────────────────────
  Sentinel-1 (SAR radar — downloaded as GeoTIFF):
    sentinel-1-grd    Ground Range Detected — amplitude backscatter images
    sentinel-1-slc    Single Look Complex — phase + amplitude (interferometry)

  Sentinel-2 (Multispectral optical — JP2 converted to GeoTIFF on download):
    sentinel-2-l1c    Level-1C — top-of-atmosphere reflectance
    sentinel-2-l2a    Level-2A — surface reflectance + scene classification

  Sentinel-3 OLCI (Ocean/Land Colour — downloaded as NetCDF):
    sentinel-3-olci-1-efr-nrt    Level-1 EFR — Near Real Time
    sentinel-3-olci-1-efr-ntc    Level-1 EFR — Non Time Critical (reprocessed)
    sentinel-3-olci-2-lfr-nrt    Level-2 Land — Near Real Time
    sentinel-3-olci-2-lfr-ntc    Level-2 Land — Non Time Critical
    sentinel-3-olci-2-wfr-nrt    Level-2 Water — Near Real Time
    sentinel-3-olci-2-wfr-ntc    Level-2 Water — Non Time Critical

  Sentinel-3 SLSTR (Surface Temperature Radiometer — downloaded as NetCDF):
    sentinel-3-sl-1-rbt-nrt    Level-1 RBT — Near Real Time
    sentinel-3-sl-1-rbt-ntc    Level-1 RBT — Non Time Critical

  SHORT-FORM ALIASES (accepted by --collections):
    olci, olci-efr, olci-l1      -> sentinel-3-olci-1-efr-ntc
    olci-l1-efr-nrt              -> sentinel-3-olci-1-efr-nrt
    olci-l2, olci-l2-land        -> sentinel-3-olci-2-lfr-ntc
    olci-l2-land-nrt             -> sentinel-3-olci-2-lfr-nrt
    olci-l2-water                -> sentinel-3-olci-2-wfr-ntc
    olci-l2-water-nrt            -> sentinel-3-olci-2-wfr-nrt
    slstr, slstr-l1b             -> sentinel-3-sl-1-rbt-ntc
    slstr-l1b-nrt                -> sentinel-3-sl-1-rbt-nrt

AVAILABLE ASSETS PER MISSION
─────────────────────────────
  Pass --assets ALL (or omit --assets entirely) to download everything at native resolution.
  Pass specific names to download only those bands/polarizations.
  Pass resolution shortcuts (Sentinel-2 only) to download all bands at that resolution:
    --assets 10m   →  B02 B03 B04 B08 AOT WVP
    --assets 20m   →  B05 B06 B07 B8A B11 B12 SCL
    --assets 60m   →  B01 B09 B10
  Shortcuts can be mixed with band names, e.g.:  --assets 10m B01 SCL

  Sentinel-1:
    VV  VH  HH  HV

  Sentinel-2 native resolutions (each band downloaded once, from its native folder):
    10m:  B02 B03 B04 B08  AOT WVP
    20m:  B05 B06 B07 B8A B11 B12  SCL
    60m:  B01 B09 B10  (B10 exists in L1C only)
    Processing: DATAMASK (always available for S2, not a native STAC asset)

  Sentinel-3 OLCI Level-1 (21 radiance bands):
    OA01_RADIANCEDATA  OA02_RADIANCEDATA  ...  OA21_RADIANCEDATA

  Sentinel-3 OLCI Level-2:
    CHL  TSM  OGVI  IWV  RC681  RC709  PAR  WQSF

  Sentinel-3 SLSTR Level-1B:
    S1  S2  S3  S4  S5  S6  S7  S8  S9  F1  F2

BOUNDING BOX  --bbox MIN_LON MIN_LAT MAX_LON MAX_LAT
─────────────────────────────────────────────────────
  All coordinates in EPSG:4326 / WGS84 decimal degrees.

  Wide area over Crete, Greece (good for Sentinel-1/2):
    --bbox 24.90 35.15 25.40 35.50

  Narrow area for a single Sentinel-2 granule:
    --bbox 24.563 35.279 24.574 35.290

  Tip: Sentinel-3 footprints span ~300-500 km. Use a bbox at least 3x3 degrees
       to reliably intersect a product:  --bbox 23.30 34.80 26.40 35.80

OUTPUT MODES
────────────
  (default)         Full grouped JSON + summary; saved to output/availability.{json,csv}
  --table           Human-readable ASCII table (date / mission / product / assets)
  --simple-by-date  Compact {date: [asset,...]} dict — requires exactly one collection
  --show-grouped    Also print the full grouped dict to stdout
  --no-save         Skip writing JSON/CSV output files
  --append-history  Append to a timestamped JSONL/CSV history file (preserves past runs)
  --verbose         Show live progress bars and per-file details during download

LOCAL STAC CHECK
────────────────
  Scan local output folders without calling CDSE/STAC:

    python -m stac.cli --stac_check
    python -m stac.cli --stac_check ALL
    python -m stac.cli --stac_check S1
    python -m stac.cli --stac_check S2
    python -m stac.cli --stac_check S3
    python -m stac.cli --stac_check S1 S2
    python -m stac.cli --stac_check S1,S2
    python -m stac.cli --stac_check S1,S2 S3 --stac-check-dir output

EXAMPLES
────────
  # Check local downloaded inventory without calling CDSE/STAC
  python -m stac.cli --stac_check

  # Check local downloaded inventory under all output folders
  python -m stac.cli --stac_check --stac-check-dir output

  # Check Sentinel-1 availability for a single day, print as table
  python -m stac.cli --bbox 24.90 35.15 25.40 35.50 \
    --start-date 2026-03-02 --end-date 2026-03-02 \
    --collections sentinel-1-grd --assets VV VH --table

  # Check Sentinel-2 over a date range, table view
  python -m stac.cli --bbox 24.90 35.15 25.40 35.50 \
    --start-date 2026-03-01 --end-date 2026-03-10 \
    --collections sentinel-2-l1c --assets B04 --table

  # Compact date -> assets map for Sentinel-3 OLCI
  python -m stac.cli --bbox 23.30 34.80 26.40 35.80 \
    --start-date 2026-03-01 --end-date 2026-03-10 \
    --collections sentinel-3-olci-1-efr-ntc --simple-by-date

  # Download Sentinel-1 GRD VV+VH with live progress bars and bbox clipping
  python -m stac.cli --bbox 24.90 35.15 25.40 35.50 \
    --start-date 2026-03-02 --end-date 2026-03-02 \
    --collections sentinel-1-grd --assets VV VH \
    --s3-download --download-dir output/downloads --clip-to-bbox --verbose

  # Download Sentinel-2 RGB+NIR bands for a single day
  python -m stac.cli --bbox 24.563 35.279 24.574 35.290 \
    --start-date 2026-03-05 --end-date 2026-03-05 \
    --collections sentinel-2-l1c --assets B02 B03 B04 B08 \
    --s3-download --download-dir output/downloads --verbose

  # Dry-run: inspect the download manifest without downloading anything
  python -m stac.cli --bbox 24.90 35.15 25.40 35.50 \
    --start-date 2026-03-02 --end-date 2026-03-02 \
    --collections sentinel-1-grd --assets VV VH \
    --s3-download --dry-run --dry-run-output output/manifest.txt

  # Keep a running history across multiple availability queries
  python -m stac.cli --bbox 24.90 35.15 25.40 35.50 \
    --start-date 2026-03-01 --end-date 2026-03-10 \
    --collections sentinel-2-l1c --append-history

S3 DOWNLOAD CREDENTIALS
───────────────────────
  --s3-download pulls files from CDSE's S3-compatible object storage (eodata bucket).
  The STAC catalogue query needs no credentials; the actual file download does.

  Create a .env file in the project root:

    CDSE_S3_ENDPOINT_URL=https://eodata.dataspace.copernicus.eu
    CDSE_S3_ACCESS_KEY=<your_access_key>
    CDSE_S3_SECRET_KEY=<your_secret_key>
    CDSE_S3_BUCKET=eodata          # optional, default: eodata

  Register at: https://dataspace.copernicus.eu
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Query the Copernicus Data Space Ecosystem (CDSE) STAC catalogue for\n"
            "Sentinel satellite imagery availability and optionally download products."
        ),
        epilog=_CLI_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=False,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Bounding box in EPSG:4326 format.",
    )

    parser.add_argument(
        "--start-date",
        required=False,
        help="Start date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--end-date",
        required=False,
        help="End date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--collections",
        nargs="+",
        required=False,
        help="STAC collections, for example: sentinel-1-grd sentinel-2-l1c.",
    )

    parser.add_argument(
        "--assets",
        nargs="*",
        default=None,
        help=(
            "Assets/bands to download. Examples: VV VH or B02 B03 B04 B08 or ALL. "
            "If omitted or ALL, every band at its native resolution is downloaded."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of items per STAC request page.",
    )

    parser.add_argument(
        "--show-grouped",
        action="store_true",
        help="Print the full grouped availability output.",
    )

    parser.add_argument(
        "--output-json",
        default="output/availability.json",
        help="Path where the full JSON result will be saved.",
    )

    parser.add_argument(
        "--output-csv",
        default="output/availability.csv",
        help="Path where the summary CSV result will be saved.",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save JSON or CSV output files.",
    )

    parser.add_argument(
        "--simple-by-date",
        action="store_true",
        help=(
            "Return simplified dictionary: {date: available_assets}. "
            "Requires exactly one collection."
        ),
    )

    parser.add_argument(
        "--use-datetime",
        action="store_true",
        help="Use acquisition datetime as dictionary keys instead of date-only keys.",
    )

    parser.add_argument(
        "--append-history",
        action="store_true",
        help="Append results to history files instead of overwriting output files.",
    )

    parser.add_argument(
        "--s3-download",
        action="store_true",
        help="Use STAC results to build/download CDSE S3 assets.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build S3 download manifest without downloading files.",
    )

    parser.add_argument(
        "--dry-run-output",
        default="output/dry_test_results.txt",
        help="Path where dry-run results will be saved as a text file.",
    )

    parser.add_argument(
        "--download-dir",
        default="output/downloads",
        help="Directory where downloaded S3 assets will be stored.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite already downloaded files.",
    )

    parser.add_argument(
        "--no-geotiff-conversion",
        action="store_true",
        help="Disable automatic JP2 to GeoTIFF conversion after S3 download.",
    )

    parser.add_argument(
        "--keep-jp2",
        action="store_true",
        help="Keep original JP2 files after successful GeoTIFF conversion.",
    )

    parser.add_argument(
        "--clip-to-bbox",
        action="store_true",
        help=(
            "Clip converted GeoTIFF rasters to the requested bbox and delete "
            "full-size raster intermediates."
        ),
    )

    parser.add_argument(
        "--table",
        action="store_true",
        help="Print the availability summary as a human-readable table instead of JSON.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show live progress bars and per-file details during download.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Number of concurrent worker threads for download/JP2-conversion/"
            "clip stages. 1 (default) = sequential, current behaviour. "
            "N > 1 enables threading for those stages; --verbose then shows "
            "one aggregate progress bar per stage instead of per-file detail."
        ),
    )

    parser.add_argument(
        "--stac-check",
        "--stac_check",
        nargs="*",
        default=None,
        dest="stac_check",
        help=(
            "Scan local output folders and report already-downloaded Sentinel collections/dates. "
            "Use ALL, S1, S2, S3, or combinations like S1 S2 or S1,S2. "
            "If no value is provided, ALL is used."
        ),
    )

    parser.add_argument(
        "--stac-check-dir",
        "--stac_check_dir",
        default="output/downloads",
        dest="stac_check_dir",
        help="Root folder to scan for local downloaded Sentinel products.",
    )
    parser.add_argument(
        "--package",
        action="store_true",
        help=(
            "Package downloaded/clipped rasters into a dataset-ready stack. "
            "Supports sentinel-1-grd (all polarizations available in each product "
            "plus VALID_DATA_MASK) and virtual sentinel-2 "
            "(L2A plus B10 from matching L1C)."
        ),
    )

    args = parser.parse_args()

    if args.stac_check is not None:
        return args

    missing_args = []

    if args.bbox is None:
        missing_args.append("--bbox")

    if args.start_date is None:
        missing_args.append("--start-date")

    if args.end_date is None:
        missing_args.append("--end-date")

    if args.collections is None:
        missing_args.append("--collections")

    if missing_args:
        parser.error(
            "the following arguments are required unless --stac_check is used: "
            + ", ".join(missing_args)
        )

    return args


def _print_summary_table(summary: list[dict]) -> None:
    if not summary:
        print("\nNo results found.")
        return

    col_widths = {
        "date": 10,
        "mission": 10,
        "product": 7,
        "items": 5,
    }
    asset_col_width = 50

    header = (
        f"{'Date':<{col_widths['date']}}  "
        f"{'Mission':<{col_widths['mission']}}  "
        f"{'Product':<{col_widths['product']}}  "
        f"{'Items':>{col_widths['items']}}  "
        f"Available Assets"
    )
    separator = (
        f"{'-' * col_widths['date']}  "
        f"{'-' * col_widths['mission']}  "
        f"{'-' * col_widths['product']}  "
        f"{'-' * col_widths['items']}  "
        f"{'-' * asset_col_width}"
    )

    print(f"\n{header}")
    print(separator)

    for row in summary:
        assets = " ".join(row.get("available_assets", []))
        print(
            f"{row.get('date', ''):<{col_widths['date']}}  "
            f"{row.get('mission', ''):<{col_widths['mission']}}  "
            f"{row.get('product', ''):<{col_widths['product']}}  "
            f"{row.get('item_count', 0):>{col_widths['items']}}  "
            f"{assets}"
        )


def _print_s3_download_result(result: dict, args: argparse.Namespace) -> None:
    print(json.dumps(result["counts"], indent=2, ensure_ascii=False))

    if args.dry_run:
        dry_run_output_path = Path(args.dry_run_output)
        dry_run_output_path.parent.mkdir(parents=True, exist_ok=True)

        dry_run_text = json.dumps(
            {
                "counts": result["counts"],
                "request": result["request"],
                "manifest": result["manifest"],
            },
            indent=2,
            ensure_ascii=False,
        )

        dry_run_output_path.write_text(
            dry_run_text,
            encoding="utf-8",
        )

        print("\nDry-run results saved to:")
        print(f"- {dry_run_output_path}")
        return

    print("\nS3 download counts:")
    print(
        json.dumps(
            result.get("download_counts", {}),
            indent=2,
            ensure_ascii=False,
        )
    )
    failed_downloads = [
        {
            "asset_name": row.get("asset_name"),
            "item_id": row.get("item_id"),
            "bucket": row.get("bucket"),
            "key": row.get("key"),
            "error": row.get("error"),
        }
        for row in result.get("download_results", [])
        if row.get("status") == "failed"
    ]

    if failed_downloads:
        print("\nFailed S3 download details:")
        print(
            json.dumps(
                failed_downloads[:5],
                indent=2,
                ensure_ascii=False,
            )
        )
    if not args.no_geotiff_conversion:
        print("\nGeoTIFF conversion counts:")
        print(
            json.dumps(
                result.get("conversion_counts", {}),
                indent=2,
                ensure_ascii=False,
            )
        )

        failed_conversion_results = result.get("failed_conversion_results", [])

        if failed_conversion_results:
            print("\nFailed GeoTIFF conversion files:")
            print(
                json.dumps(
                    failed_conversion_results,
                    indent=2,
                    ensure_ascii=False,
                )
            )

    if args.clip_to_bbox:
        print("\nBBox clipping counts:")
        print(
            json.dumps(
                result.get("clip_counts", {}),
                indent=2,
                ensure_ascii=False,
            )
        )

        clip_metadata_paths = result.get("clip_metadata_path")

        print("\nClip metadata:")
        if isinstance(clip_metadata_paths, list):
            print(f"- {len(clip_metadata_paths)} metadata file(s) written")
        else:
            print(f"- {clip_metadata_paths}")

        if result.get("netcdf_clip_counts"):
            print("\nSentinel-3 NetCDF clipping counts:")
            print(
                json.dumps(
                    result.get("netcdf_clip_counts", {}),
                    indent=2,
                    ensure_ascii=False,
                )
            )

        if result.get("netcdf_geotiff_counts"):
            print("\nSentinel-3 NetCDF to GeoTIFF counts:")
            print(
                json.dumps(
                    result.get("netcdf_geotiff_counts", {}),
                    indent=2,
                    ensure_ascii=False,
                )
            )

    if result.get("package_counts"):
        print("\nPackage counts:")
        print(
            json.dumps(
                result.get("package_counts", {}),
                indent=2,
                ensure_ascii=False,
            )
        )

    if result.get("package_results"):
        print("\nPackage outputs:")

        for date_result in result.get("package_results", []):
            print(
                f"- {date_result.get('date')}: "
                f"{date_result.get('package_count', 0)} package(s), "
                f"{date_result.get('failed', 0)} failed"
            )

            for package in date_result.get("packages", []):
                print(f"  - {package.get('output_tif')}")


def _handle_s3_download(args: argparse.Namespace) -> None:
    result = download_available_assets_from_s3(
        bbox=args.bbox,
        start_date=args.start_date,
        end_date=args.end_date,
        collections=args.collections,
        requested_assets=args.assets,
        output_dir=args.download_dir,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        limit=args.limit,
        convert_to_geotiff=not args.no_geotiff_conversion,
        delete_source_jp2=not args.keep_jp2,
        clip_to_bbox=args.clip_to_bbox,
        delete_full_raster_after_clip=True,
        verbose=args.verbose,
        package_bands=args.package,
        max_workers=args.threads,
    )

    _print_s3_download_result(result=result, args=args)


def _handle_simple_by_date(args: argparse.Namespace) -> None:
    if len(args.collections) != 1:
        raise ValueError(
            "--simple-by-date requires exactly one collection. "
            "Use the existing rich output for multiple collections."
        )

    simple_result = get_available_assets_by_date(
        bbox=args.bbox,
        start_date=args.start_date,
        end_date=args.end_date,
        collection=args.collections[0],
        requested_assets=args.assets,
        include_processing_assets=True,
        use_datetime=args.use_datetime,
        limit=args.limit,
    )

    print(json.dumps(simple_result, indent=2, ensure_ascii=False))


def _handle_availability_query(args: argparse.Namespace) -> None:
    result = get_available_dates(
        bbox=args.bbox,
        start_date=args.start_date,
        end_date=args.end_date,
        collections=args.collections,
        requested_assets=args.assets,
        limit=args.limit,
    )

    print(json.dumps(result["counts"], indent=2))

    if args.table:
        _print_summary_table(result["summary"])
    else:
        print("\nSummary:")
        print(json.dumps(result["summary"], indent=2, ensure_ascii=False))

    if args.show_grouped:
        print("\nGrouped:")
        print(json.dumps(result["grouped"], indent=2, ensure_ascii=False))

    if args.no_save:
        return

    if args.append_history:
        run_id = create_run_id()

        jsonl_path = args.output_json
        if jsonl_path.endswith(".json"):
            jsonl_path = jsonl_path.replace(".json", ".jsonl")

        append_jsonl(result, jsonl_path, run_id)
        append_summary_csv(
            summary=result["summary"],
            output_path=args.output_csv,
            run_id=run_id,
            request=result["request"],
        )

        print("\nAppended history:")
        print(f"- JSONL: {jsonl_path}")
        print(f"- CSV: {args.output_csv}")
        print(f"- Run ID: {run_id}")
        return

    save_json(result, args.output_json)
    save_summary_csv(result["summary"], args.output_csv)

    print("\nSaved files:")
    print(f"- JSON: {args.output_json}")
    print(f"- CSV: {args.output_csv}")


def main() -> None:
    args = parse_args()

    if args.stac_check is not None:
        print_local_stac_report(
            root_dir=args.stac_check_dir,
            mission_filter=args.stac_check,
        )
        return

    if args.s3_download:
        _handle_s3_download(args)
        return

    if args.simple_by_date:
        _handle_simple_by_date(args)
        return

    _handle_availability_query(args)


if __name__ == "__main__":
    main()