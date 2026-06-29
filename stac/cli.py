from __future__ import annotations

import argparse
from pathlib import Path
import json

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query Copernicus STAC availability for a bbox and date range."
    )

    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Bounding box in EPSG:4326 format.",
    )

    parser.add_argument(
        "--start-date",
        required=True,
        help="Start date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--end-date",
        required=True,
        help="End date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--collections",
        nargs="+",
        required=True,
        help="STAC collections, for example: sentinel-1-grd sentinel-2-l1c",
    )

    parser.add_argument(
        "--assets",
        nargs="*",
        default=None,
        help="Optional requested assets/bands/channels, for example: VV VH B02 B03 B04 B08.",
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
    help="Return simplified dictionary: {date: available_assets}. Requires exactly one collection.",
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
    help="Clip converted GeoTIFF rasters to the requested bbox and delete full-size raster intermediates.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.s3_download:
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
        )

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
        else:
            print("\nS3 download counts:")
            print(json.dumps(result.get("download_counts", {}), indent=2, ensure_ascii=False))

            if not args.dry_run and not args.no_geotiff_conversion:
                print("\nGeoTIFF conversion counts:")
                print(
                    json.dumps(
                        result.get("conversion_counts", {}),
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
                print("\nClip metadata:")
                print(f"- {result.get('clip_metadata_path')}") 
                print("\nSentinel-3 NetCDF clipping counts:")
                print(
                    json.dumps(
                        result.get("netcdf_clip_counts", {}),
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                print("\nSentinel-3 NetCDF to GeoTIFF counts:")
                print(
                    json.dumps(
                        result.get("netcdf_geotiff_counts", {}),
                        indent=2,
                        ensure_ascii=False,
                    )
                )               
        return
    
    if args.simple_by_date:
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
        return

    result = get_available_dates(
        bbox=args.bbox,
        start_date=args.start_date,
        end_date=args.end_date,
        collections=args.collections,
        requested_assets=args.assets,
        limit=args.limit,
    )

    print(json.dumps(result["counts"], indent=2))

    print("\nSummary:")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))

    if args.show_grouped:
        print("\nGrouped:")
        print(json.dumps(result["grouped"], indent=2, ensure_ascii=False))
    
    if not args.no_save:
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

        else:
            save_json(result, args.output_json)
            save_summary_csv(result["summary"], args.output_csv)

            print("\nSaved files:")
            print(f"- JSON: {args.output_json}")
            print(f"- CSV: {args.output_csv}")

if __name__ == "__main__":
    main()