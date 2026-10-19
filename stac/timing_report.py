"""Human-readable timing report for STAC acquisition results.

The report uses the event timeline stored in result["performance"]. Parallel
worker task seconds are shown separately from wall-active time, so overlapping
stages are not incorrectly added together.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def _fmt(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(seconds, 3600.0)
    minutes, secs = divmod(remainder, 60.0)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes)}m {secs:.1f}s"
    if minutes >= 1:
        return f"{int(minutes)}m {secs:.1f}s"
    return f"{secs:.2f}s"


def _merge_seconds(events: Iterable[dict[str, Any]], wall: float | None = None) -> float:
    intervals: list[tuple[float, float]] = []
    for event in events:
        try:
            start = float(event.get("start_seconds", 0.0))
            duration = max(0.0, float(event.get("duration_seconds", 0.0)))
        except (TypeError, ValueError):
            continue
        end = start + duration
        if wall is not None:
            start = max(0.0, min(start, wall))
            end = max(0.0, min(end, wall))
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return total


def _task_seconds(events: Iterable[dict[str, Any]]) -> float:
    total = 0.0
    for event in events:
        try:
            total += max(0.0, float(event.get("duration_seconds", 0.0)))
        except (TypeError, ValueError):
            pass
    return total


def _select(events: list[dict[str, Any]], names: set[str]) -> list[dict[str, Any]]:
    return [event for event in events if str(event.get("stage")) in names]


def _prefix(events: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [event for event in events if str(event.get("stage", "")).startswith(prefix)]


def print_pipeline_timing_report(result: dict[str, Any], *, show_raw_stages: bool = False) -> None:
    perf = result.get("performance") if isinstance(result, dict) else None
    if not isinstance(perf, dict):
        print("No performance profile on this dictionary. For get_ALL, pass the outer all_results, not an inner mission result.")
        print("For a standalone call, enable STAC_PROFILE=1 before acquisition; missing timings cannot be recovered afterwards.")
        return

    events = list(perf.get("events") or [])
    wall = float(perf.get("wall_seconds") or 0.0)
    settings = perf.get("settings") or {}
    mode = str(settings.get("mode") or "unknown")

    groups: list[tuple[str, set[str]]] = [
        ("Product selection", {"s1_selection", "s2_selection", "s3_selection", "get_all_s2_selection"}),
        ("STAC catalogue search", {"stac_search"}),
        ("S3 listing / manifest", {"manifest_build"}),
        ("CDSE S3 download", {"download"}),
        ("Raster conversion", {"convert"}),
        ("AOI clipping", {"clip"}),
        ("Clip + reprojection", {"clip_reproject"}),
        ("S3 geolocation window", {"s3_geolocation"}),
        ("S3 NetCDF clipping", {"netcdf_clip"}),
        ("NetCDF -> GeoTIFF", {"netcdf_to_geotiff"}),
        ("Mosaic compute", {"mosaic_compute"}),
        ("Legacy mosaic + write", {"mosaic_legacy"}),
        ("S3 warp + mosaic", {"s3_warp_mosaic"}),
        ("Package TIFF opening", {"package_open"}),
        ("Package TIFF writing", {"package_write"}),
        ("Package TIFF finalize / flush", {"package_finalize"}),
        ("Package output verification", {"package_verify"}),
        ("Source cleanup", {"source_cleanup"}),
        ("Cross-mission validation", {"cross_sensor_validation"}),
    ]

    # Leaf events are used to estimate how much of the wall clock is directly
    # attributed to a named physical stage. Wrapper timings are intentionally
    # excluded from this union because they contain the leaf stages.
    leaf_events: list[dict[str, Any]] = []

    print("=" * 78)
    print("PIPELINE TIMING REPORT")
    print("=" * 78)
    print(f"Operation:       {perf.get('operation', 'unknown')}")
    print(f"Pipeline mode:   {mode}")
    print(f"Total wall time: {_fmt(wall)}")
    if settings:
        print(
            "Workers:         "
            f"download={settings.get('download_workers', '?')} | "
            f"process={settings.get('process_workers', '?')} | "
            f"package={settings.get('package_workers', '?')}"
        )
    print()
    print(f"{'Stage':<31} {'Wall-active':>13} {'Task total':>13} {'Events':>8}")
    print("-" * 70)

    rows = 0
    for label, names in groups:
        selected = _select(events, names)
        if not selected:
            continue
        active = _merge_seconds(selected, wall)
        tasks = _task_seconds(selected)
        leaf_events.extend(selected)
        print(f"{label:<31} {_fmt(active):>13} {_fmt(tasks):>13} {len(selected):>8}")
        rows += 1

    # Existing package decorators provide reliable total packaging wrappers.
    package_events = _prefix(events, "package_sentinel")
    if package_events:
        print("-" * 70)
        print(
            f"{'Packaging total (wrapper)':<31} "
            f"{_fmt(_merge_seconds(package_events, wall)):>13} "
            f"{_fmt(_task_seconds(package_events)):>13} {len(package_events):>8}"
        )

    # get_ALL gets three explicit mission wrappers after the timing upgrade.
    mission_groups = [
        ("get_ALL: Sentinel-2", {"get_all_s2_acquisition"}),
        ("get_ALL: Sentinel-1", {"get_all_s1_acquisition"}),
        ("get_ALL: Sentinel-3", {"get_all_s3_acquisition"}),
    ]
    mission_rows = []
    for label, names in mission_groups:
        selected = _select(events, names)
        if selected:
            mission_rows.append((label, selected))
    if mission_rows:
        print()
        print("get_ALL mission totals")
        print("-" * 70)
        for label, selected in mission_rows:
            print(
                f"{label:<31} {_fmt(_merge_seconds(selected, wall)):>13} "
                f"{_fmt(_task_seconds(selected)):>13} {len(selected):>8}"
            )

    measured = _merge_seconds(leaf_events, wall)
    remainder = max(0.0, wall - measured)
    print()
    print(f"Measured named-stage activity: {_fmt(measured)}")
    print(f"Unattributed/orchestration:     {_fmt(remainder)}")
    print()
    print("Wall-active = union of intervals for that stage; overlapping workers count once.")
    print("Task total   = accumulated worker time; it can exceed wall time when work runs in parallel.")

    if not rows:
        print()
        print("No detailed stage events were found in this result.")
        if mode == "legacy":
            print("This usually means the run used the older profiling code or legacy branch.")
        print("Restart the kernel after replacing the timing-upgrade modules, then rerun the job.")

    if show_raw_stages:
        totals: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for event in events:
            name = str(event.get("stage", "unknown"))
            try:
                totals[name] += float(event.get("duration_seconds", 0.0))
            except (TypeError, ValueError):
                pass
            counts[name] += 1
        print()
        print("Raw recorded stages")
        print("-" * 70)
        for name in sorted(totals):
            print(f"{name:<38} {_fmt(totals[name]):>13}  x{counts[name]}")
