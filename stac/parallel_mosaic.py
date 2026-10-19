"""Bounded, deterministic window mosaics with private readers and one writer.

Source ordering is never changed by completion order. Processes calculate
independent output windows; only the parent writes the destination GeoTIFF.
"""
from __future__ import annotations

import atexit
import math
import multiprocessing
import time
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterator

from stac.pipeline_runtime import PipelineSettings, initialize_worker, record_timing


def _windows(width: int, height: int, size: int) -> Iterator[tuple[int, int, int, int]]:
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield col, row, min(size, width - col), min(size, height - row)


class _MosaicReader:
    def __init__(self, kind: str, specs: list[dict[str, Any]], grid: dict[str, Any],
                 dtype: str, nodata: int | float, settings: PipelineSettings,
                 valid_union_indices: list[int] | None = None) -> None:
        import rasterio
        self.kind, self.specs = kind, specs
        self.grid = dict(grid)
        self.grid["crs"] = rasterio.crs.CRS.from_user_input(grid["crs"])
        if not isinstance(self.grid["transform"], rasterio.Affine):
            self.grid["transform"] = rasterio.Affine(*list(grid["transform"])[:6])
        self.dtype, self.nodata, self.settings = dtype, nodata, settings
        self.union_indices = valid_union_indices
        self.cache: OrderedDict[tuple, tuple[Any, ExitStack, int, bool, Any]] = OrderedDict()
        self.cache_bytes = 0
        self.geo_cache: dict[str, tuple[Any, tuple[int, int]]] = {}

    def close(self) -> None:
        for _, stack, _, _, _ in self.cache.values():
            stack.close()
        self.cache.clear()
        self.geo_cache.clear()
        self.cache_bytes = 0

    def _geolocation(self, path: str):
        import numpy as np
        from rasterio.control import GroundControlPoint
        from stac.sentinel3_packager import read_geolocation_arrays
        if path in self.geo_cache:
            return self.geo_cache[path]
        latitude, longitude = read_geolocation_arrays(Path(path))
        rows, cols = latitude.shape
        rstep, cstep = max(1, math.ceil(rows / 32)), max(1, math.ceil(cols / 32))
        rr, cc = list(range(0, rows, rstep)), list(range(0, cols, cstep))
        if rr[-1] != rows - 1:
            rr.append(rows - 1)
        if cc[-1] != cols - 1:
            cc.append(cols - 1)
        gcps = [GroundControlPoint(row=float(r) + 0.5, col=float(c) + 0.5,
                                   x=float(longitude[r, c]), y=float(latitude[r, c]))
                for r in rr for c in cc if np.isfinite(latitude[r, c]) and np.isfinite(longitude[r, c])]
        if len(gcps) < 4:
            raise ValueError(f"Insufficient OLCI geolocation control points in {path}.")
        self.geo_cache[path] = (gcps, (rows, cols))
        return self.geo_cache[path]

    def _open(self, source: dict[str, Any], spec: dict[str, Any]):
        import numpy as np
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.vrt import WarpedVRT
        from rasterio.warp import Resampling
        key = (source["path"], source.get("geo"), source.get("band", 1), spec.get("source_band"))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        stack = ExitStack()
        native_bytes = 0
        try:
            if self.kind == "olci":
                from stac.sentinel3_packager import _read_olci_radiance_scaled
                gcps, shape = self._geolocation(source["geo"])
                data = _read_olci_radiance_scaled(Path(source["path"]), spec["source_band"])
                if data.shape != shape:
                    raise ValueError(f"OLCI data/geolocation shape mismatch for {source['path']}.")
                native_bytes = data.nbytes
                # This is a SOURCE-sized GCP dataset, never a 10 m target-sized array.
                memory = stack.enter_context(MemoryFile())
                with memory.open(driver="GTiff", width=shape[1], height=shape[0], count=1,
                                 dtype="float32", nodata=self.nodata) as writer:
                    writer.write(data, 1)
                    writer.gcps = gcps, rasterio.crs.CRS.from_epsg(4326)
                del data
                src = stack.enter_context(memory.open())
                source_nodata = self.nodata
            else:
                src = stack.enter_context(rasterio.open(source["path"], sharing=False))
                if src.crs is None:
                    raise ValueError(f"Clipped source has no CRS: {source['path']}")
                if self.kind == "s2":
                    from stac.sentinel2_packager import default_source_nodata_for_band, _validate_source_dtype_for_uint16
                    _validate_source_dtype_for_uint16(src, Path(source["path"]), spec["source_band"])
                    source_nodata = default_source_nodata_for_band(src, spec["source_band"])
                else:
                    if np.dtype(src.dtypes[int(source.get("band", 1)) - 1]) != np.dtype(self.dtype):
                        raise ValueError(f"Source dtype differs from package dtype: {source['path']}")
                    source_nodata = src.nodata if src.nodata is not None else self.nodata
            exact = (src.crs == self.grid["crs"] and src.transform == self.grid["transform"]
                     and src.width == self.grid["width"] and src.height == self.grid["height"])
            if exact and self.kind == "s1":
                reader = src
                direct = True
            else:
                reader = stack.enter_context(WarpedVRT(
                    src, crs=self.grid["crs"], transform=self.grid["transform"],
                    width=int(self.grid["width"]), height=int(self.grid["height"]),
                    src_nodata=source_nodata, nodata=self.nodata, dtype=self.dtype,
                    resampling=Resampling.nearest, warp_mem_limit=self.settings.warp_memory_mb,
                    tolerance=0.125,
                ))
                direct = False
            item = (reader, stack, native_bytes, direct, source_nodata)
            limit = self.settings.source_cache_mb * 1024**2
            while self.cache and (len(self.cache) >= 64 or self.cache_bytes + native_bytes > limit):
                _, old = self.cache.popitem(last=False)
                old[1].close()
                self.cache_bytes -= old[2]
            self.cache[key] = item
            self.cache_bytes += native_bytes
            return item
        except BaseException:
            stack.close()
            raise

    def render(self, coords: tuple[int, int, int, int]) -> dict[str, Any]:
        import numpy as np
        from rasterio.windows import Window
        started = time.perf_counter()
        col, row, width, height = coords
        window = Window(col, row, width, height)
        count = len(self.specs)
        output = np.full((count + int(self.union_indices is not None), height, width),
                         self.nodata, dtype=self.dtype)
        used: list[int] = []
        common = np.ones((height, width), dtype=bool)
        union = np.zeros((height, width), dtype=bool)
        band_counts = []
        for index, spec in enumerate(self.specs):
            valid = np.zeros((height, width), dtype=bool)
            source_bits = 0
            for source_index, source in enumerate(spec["sources"]):
                reader, _, _, _, _ = self._open(source, spec)
                data = reader.read(int(source.get("band", 1)), window=window, out_dtype=self.dtype)
                source_valid = np.isfinite(data) & (data != self.nodata)
                fill = source_valid & ~valid
                if np.any(fill):
                    output[index, fill] = data[fill]
                    valid[fill] = True
                    source_bits |= 1 << source_index
                if np.all(valid):
                    break
            common &= valid
            if self.union_indices is not None and index in self.union_indices:
                union |= valid
            band_counts.append(int(valid.sum()))
            used.append(source_bits)
        if self.union_indices is not None:
            output[-1] = union.astype(self.dtype)
        return {"coords": coords, "data": output, "sources_used_bits": used,
                "valid_counts": band_counts, "common_valid_count": int(common.sum()),
                "timing_start": started, "timing_seconds": time.perf_counter() - started}


_READER: _MosaicReader | None = None


def _initialize_mosaic(kind, specs, grid, dtype, nodata, settings, union_indices):
    global _READER
    initialize_worker(settings)
    _READER = _MosaicReader(kind, specs, grid, dtype, nodata, settings, union_indices)
    atexit.register(_READER.close)


def _render_window(coords):
    if _READER is None:
        raise RuntimeError("Mosaic worker was not initialized.")
    return _READER.render(coords)


def stream_parallel_mosaic(destination: Any, *, kind: str, specs: list[dict[str, Any]],
                           grid: dict[str, Any], dtype: str, nodata: int | float,
                           valid_union_indices: list[int] | None = None,
                           settings: PipelineSettings | None = None) -> dict[str, Any]:
    """Render blocks concurrently, but write them only from this calling thread."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    from tqdm import tqdm
    settings = settings or PipelineSettings.from_env()
    width, height = int(grid["width"]), int(grid["height"])
    count = len(specs) + int(valid_union_indices is not None)
    if destination.count != count:
        raise ValueError("Destination band count does not match the mosaic specification.")
    workers = settings.package_workers if width * height >= settings.min_parallel_pixels else 1
    size = settings.block_size
    # Cap each returned data payload to 32 MiB, even with a user-selected large block.
    while count * size * size * np.dtype(dtype).itemsize > 32 * 1024**2 and size > 128:
        size //= 2
        size = max(128, (size // 16) * 16)
    windows = _windows(width, height, size)
    total = math.ceil(width / size) * math.ceil(height / size)
    used = [0] * len(specs)
    valid_counts = [0] * len(specs)
    common_valid = 0
    started = time.perf_counter()
    bar = tqdm(total=total, desc=f"  {kind.upper()} mosaic windows", unit="block",
               disable=not settings.progress)
    reader = None

    def consume(result: dict[str, Any]) -> None:
        nonlocal common_valid
        with_stage_start = time.perf_counter()
        destination.write(result["data"], window=Window(*result["coords"]))
        record_timing("package_write", with_stage_start, time.perf_counter() - with_stage_start)
        for index, bits in enumerate(result["sources_used_bits"]):
            used[index] |= bits
            valid_counts[index] += result["valid_counts"][index]
        common_valid += result["common_valid_count"]
        record_timing("mosaic_compute", result["timing_start"], result["timing_seconds"])
        bar.update(1)

    try:
        if workers == 1:
            reader = _MosaicReader(kind, specs, grid, dtype, nodata, settings, valid_union_indices)
            with rasterio.Env(GDAL_NUM_THREADS="1"):
                for window in windows:
                    consume(reader.render(window))
        else:
            serial_grid = {"crs": str(grid["crs"]), "transform": list(grid["transform"])[:6],
                           "width": width, "height": height}
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_initialize_mosaic,
                                     initargs=(kind, specs, serial_grid, dtype, nodata, settings, valid_union_indices)) as pool:
                outstanding = deque()
                limit = min(settings.max_in_flight, workers + 1)
                for _ in range(limit):
                    window = next(windows, None)
                    if window is not None:
                        outstanding.append(pool.submit(_render_window, window))
                while outstanding:
                    result = outstanding.popleft().result()
                    consume(result)
                    del result
                    window = next(windows, None)
                    if window is not None:
                        outstanding.append(pool.submit(_render_window, window))
    finally:
        if reader is not None:
            reader.close()
        bar.close()
    record_timing("mosaic_total", started, time.perf_counter() - started, kind=kind, workers=workers)
    return {"common_valid_coverage_percent": 100.0 * common_valid / (width * height),
            "common_valid_pixels": common_valid, "valid_pixels_by_band": valid_counts,
            "sources_used_by_band": [bits.bit_count() for bits in used],
            "window_count": total, "block_size": size, "workers": workers,
            "wall_seconds": time.perf_counter() - started,
            "single_writer": True, "mode": "bounded_parallel_windows"}
