"""Compare legacy and optimized TIFF grid, layout, validity and numeric values.

No registration, interpolation or normalization is performed by this tool.
It can also compare benchmark reports to check that selected STAC items match.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def compare_rasters(first, second, *, block_size=256, atol=0.0):
    report = {"first": str(first), "second": str(second), "atol": atol}
    with rasterio.open(first) as a, rasterio.open(second) as b:
        nodata_equal = (a.nodata == b.nodata or
                        (a.nodata is not None and b.nodata is not None
                         and np.isnan(a.nodata) and np.isnan(b.nodata)))
        checks = {"crs": a.crs == b.crs, "transform": a.transform == b.transform,
                  "width": a.width == b.width, "height": a.height == b.height,
                  "band_count": a.count == b.count, "dtypes": a.dtypes == b.dtypes,
                  "band_names": a.descriptions == b.descriptions, "nodata": bool(nodata_equal)}
        report["metadata_checks"] = checks
        if not all(checks.values()):
            report.update(equivalent=False, reason="Grid or band-layout metadata differs; no pixel comparison attempted.")
            return report
        bands = [dict(band=i+1, name=a.descriptions[i], validity_mismatches=0,
                      compared_valid_pixels=0, different_valid_pixels=0, maximum_absolute_difference=0.0)
                 for i in range(a.count)]
        for row in range(0, a.height, block_size):
            for col in range(0, a.width, block_size):
                window = Window(col, row, min(block_size, a.width-col), min(block_size, a.height-row))
                for index, entry in enumerate(bands, 1):
                    left, right = a.read(index, window=window), b.read(index, window=window)
                    va = (a.read_masks(index, window=window) != 0) & np.isfinite(left)
                    vb = (b.read_masks(index, window=window) != 0) & np.isfinite(right)
                    entry["validity_mismatches"] += int(np.count_nonzero(va != vb))
                    common = va & vb
                    entry["compared_valid_pixels"] += int(common.sum())
                    if np.any(common):
                        diff = np.abs(left[common].astype(np.float64) - right[common].astype(np.float64))
                        entry["different_valid_pixels"] += int(np.count_nonzero(diff > atol))
                        entry["maximum_absolute_difference"] = max(entry["maximum_absolute_difference"], float(diff.max()))
        report["bands"] = bands
        report["equivalent"] = all(not row["validity_mismatches"] and not row["different_valid_pixels"] for row in bands)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()
    if args.atol < 0 or args.block_size < 1:
        parser.error("atol must be nonnegative and block-size must be positive")
    if args.first.suffix.lower() == ".json" and args.second.suffix.lower() == ".json":
        a, b = [json.loads(path.read_text(encoding="utf-8")) for path in (args.first, args.second)]
        sources_a, sources_b = a.get("selected_sources"), b.get("selected_sources")
        same_sources = bool(sources_a) and sources_a == sources_b
        completed = a.get("status") == b.get("status") == "completed"
        ignored = {"output_dir", "overwrite", "verbose"}
        same_request = (a.get("function") == b.get("function") and
                        {k: v for k, v in a.get("request", {}).items() if k not in ignored}
                        == {k: v for k, v in b.get("request", {}).items() if k not in ignored})
        seconds_a, seconds_b = float(a["wall_seconds"]), float(b["wall_seconds"])
        report = {"same_selected_sources": same_sources, "same_request": same_request, "both_completed": completed,
                  "first_wall_seconds": seconds_a, "second_wall_seconds": seconds_b,
                  "runtime_ratio_first_over_second": seconds_a / seconds_b if seconds_b else None,
                  "timing_comparison_eligible": same_sources and same_request and completed,
                  "note": "Use matching sources, settings, hardware and repeat runs; separately compare the TIFF outputs."}
        success = same_sources and same_request and completed
    else:
        report = compare_rasters(args.first, args.second, block_size=args.block_size, atol=args.atol)
        success = report["equivalent"]
    text = json.dumps(report, indent=2)
    print(text)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
