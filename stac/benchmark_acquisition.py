"""Benchmark ONE acquisition in a fresh output root. Safe spawn entry point."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# Permit `python tools/benchmark_acquisition.py` from a repository checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def sources_from_result(value: Any) -> list[dict[str, str]]:
    sources = set()
    def visit(node):
        if isinstance(node, dict):
            manifest = node.get("manifest")
            if isinstance(manifest, list):
                for row in manifest:
                    if isinstance(row, dict) and row.get("item_id"):
                        sources.add((str(row.get("collection", "")), str(row.get("date", "")), str(row["item_id"])))
            for key, child in node.items():
                if key != "performance":
                    visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
    visit(value)
    return [dict(collection=c, date=d, item_id=i) for c, d, i in sorted(sources)]


def failures_from_result(value: Any) -> list[str]:
    failures = []
    def visit(node, location="result"):
        if isinstance(node, dict):
            if node.get("status") in {"failed", "partial"}:
                failures.append(f"{location}: {node.get('error') or node.get('status')}")
            for key in ("failed", "failed_dates", "failed_packages"):
                count = node.get(key)
                if isinstance(count, (int, float)) and count > 0:
                    failures.append(f"{location}.{key}={count}")
            for key, child in node.items():
                if key != "performance":
                    visit(child, f"{location}.{key}")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(child, f"{location}[{index}]")
    visit(value)
    return sorted(set(failures))


class MemorySampler:
    def __init__(self):
        self.stop = threading.Event()
        self.peak = None
        self.thread = None
    def start(self):
        try:
            import psutil
        except ImportError:
            return
        process = psutil.Process()
        self.peak = 0
        def sample():
            while not self.stop.is_set():
                total = 0
                for child in [process, *process.children(recursive=True)]:
                    try:
                        total += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self.peak = max(self.peak, total)
                self.stop.wait(.1)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        return self.peak


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="JSON with function and kwargs.")
    parser.add_argument("--mode", choices=["legacy", "optimized"], required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-existing", action="store_true", help="Resume/cache test, NOT a cold benchmark.")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    name = request["function"]
    params = dict(request.get("kwargs", {}))
    root = args.output_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()) and not args.allow_existing:
        parser.error("Output root must be empty for a cold benchmark. Use a NEW directory.")
    os.environ["STAC_PIPELINE_MODE"] = args.mode
    os.environ["STAC_PROFILE"] = "1"
    from stac import notebook_api
    import rasterio
    allowed = {key: getattr(notebook_api, key) for key in ("get_s1", "get_s2", "get_s3", "get_all", "get_ALL")}
    if name not in allowed:
        parser.error(f"Unsupported function {name!r}; choose {', '.join(allowed)}")
    params["output_dir"] = str(root / "downloads")
    params["dry_run"] = False
    if params.get("overwrite"):
        parser.error("Use a fresh output root rather than overwrite=True for a benchmark.")
    root.mkdir(parents=True, exist_ok=True)
    memory = MemorySampler()
    memory.start()
    start = time.perf_counter()
    result = None
    error = None
    status = "completed"
    try:
        result = allowed[name](**params)
        problems = failures_from_result(result)
        if problems:
            status = "completed_with_failures"
    except Exception:
        status = "failed"
        error = traceback.format_exc()
        problems = [error]
    finally:
        elapsed = time.perf_counter() - start
        peak = memory.finish()
    package_files = sorted((root / "packages").rglob("*.tif")) if (root / "packages").is_dir() else []
    report = {
        "status": status, "mode": args.mode, "function": name, "request": params,
        "wall_seconds": elapsed, "output_root": str(root),
        "selected_sources": sources_from_result(result),
        "package_files": [dict(path=str(path), bytes=path.stat().st_size) for path in package_files],
        "package_bytes": sum(path.stat().st_size for path in package_files),
        "process_tree_peak_sum_rss_bytes": peak,
        "memory_note": "Sampled every 0.1 s; summed RSS may double-count shared pages. Null means psutil was unavailable.",
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                        "configuration": {key: value for key, value in os.environ.items() if key.startswith("STAC_")}},
        "failures": problems, "error": error, "result": result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=json_default), encoding="utf-8")
    print(f"\n{args.mode}: {elapsed:.3f} seconds; status={status}")
    print(f"Report: {args.report.resolve()}")
    if error:
        print(error, file=sys.stderr)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
