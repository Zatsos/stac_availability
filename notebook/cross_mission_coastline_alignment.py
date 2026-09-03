from __future__ import annotations

"""
Standalone cross-mission coastline/grid alignment validator.

Purpose
-------
Validate the final packaged Sentinel-1, Sentinel-2 and Sentinel-3 GeoTIFFs
without modifying the download/packaging pipeline.

The test has two independent layers:

1) Exact raster-grid validation (authoritative for pixel-grid equality)
   - CRS
   - affine transform
   - width / height
   - pixel-center coordinates at several sample rows/columns

2) Coastline-oriented visual validation (authoritative for gross geolocation)
   - primary NIR-like triplet:
       Sentinel-1 VV
       Sentinel-2 B08
       Sentinel-3 Oa17_radiance
   - secondary red-like triplet:
       Sentinel-1 VH
       Sentinel-2 B04
       Sentinel-3 Oa08_radiance
   - raw RGB composites
   - edge RGB composites
   - pairwise red/cyan edge overlays
   - optional full-resolution coastline zooms

The script reads only one selected band from each huge GeoTIFF at a time.
Whole-AOI products are downsampled only for visualization; the source TIFFs
are never changed.

Interpretation of edge RGB outputs
----------------------------------
R = Sentinel-1 edge
G = Sentinel-2 edge
B = Sentinel-3 edge

A coastline that falls in the same place in all three sensors tends toward
white/neutral. A persistent colored fringe can indicate a geographic content
offset. Sentinel-3 OLCI is natively much coarser than the 10 m target grid,
so its coastline is expected to look blockier; use the exact grid test to
judge pixel-grid equality and the visual test to detect large geolocation
mistakes.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates


@dataclass(frozen=True)
class RasterHeader:
    mission: str
    path: Path
    crs: str
    transform: tuple[float, float, float, float, float, float]
    width: int
    height: int
    count: int
    descriptions: tuple[str | None, ...]
    nodata: float | int | None
    dtype: str

    @property
    def area_pixels(self) -> int:
        return self.width * self.height

    @property
    def grid_key(self) -> tuple[Any, ...]:
        return (
            self.crs,
            self.transform,
            self.width,
            self.height,
        )


PRIMARY_BANDS = {
    "sentinel-1": "VV",
    "sentinel-2": "B08",
    "sentinel-3": "Oa17_radiance",
}

SECONDARY_BANDS = {
    "sentinel-1": "VH",
    "sentinel-2": "B04",
    "sentinel-3": "Oa08_radiance",
}

# Three useful full-resolution coastline checks for the Crete bbox used in
# the project. Coordinates are (longitude, latitude) in EPSG:4326.
DEFAULT_CRETE_ZOOMS = [
    ("west_north_coast", 24.02, 35.51),
    ("heraklion_north_coast", 25.14, 35.34),
    ("east_north_coast", 26.10, 35.21),
]


def _iter_tifs(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        files.update(root.rglob(pattern))
    return sorted(
        path for path in files
        if ".tmp" not in path.name.lower()
        and not path.name.lower().endswith(".tmp.tif")
        and not path.name.lower().endswith(".tmp.tiff")
    )


def _mission_from_path(path: Path) -> str | None:
    lowered_parts = [part.lower() for part in path.parts]
    lowered_name = path.name.lower()

    if "sentinel-1" in lowered_parts:
        if lowered_name == "vv_vh_stacked_clipped.tif" or lowered_name == "vv_vh_stacked_clipped.tiff":
            return "sentinel-1"

    if "sentinel-2" in lowered_parts:
        if lowered_name.endswith("_stack.tif") or lowered_name.endswith("_stack.tiff"):
            return "sentinel-2"

    if any(part.startswith("sentinel-3") for part in lowered_parts):
        if lowered_name == "measurements_aligned_to_reference.tif" or lowered_name == "measurements_aligned_to_reference.tiff":
            return "sentinel-3"

    return None


def _read_header(path: Path, mission: str) -> RasterHeader:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        return RasterHeader(
            mission=mission,
            path=path.resolve(),
            crs=src.crs.to_string(),
            transform=tuple(float(value) for value in list(src.transform)[:6]),
            width=int(src.width),
            height=int(src.height),
            count=int(src.count),
            descriptions=tuple(src.descriptions),
            nodata=src.nodata,
            dtype=str(src.dtypes[0]),
        )


def _candidate_score(header: RasterHeader) -> tuple[int, int, float, str]:
    """Prefer final AOI mosaics over component packages."""
    text = str(header.path).lower()
    score = 0

    if header.mission == "sentinel-1":
        if "multi_acquisition" in text:
            score += 1000
        if "mosaic" in text:
            score += 200
    elif header.mission == "sentinel-2":
        if "s2_mosaic" in text or "multi" in text:
            score += 1000
        if "combined" in header.path.name.lower():
            score += 300
    elif header.mission == "sentinel-3":
        if "aligned_to_reference" in header.path.name.lower():
            score += 1000

    try:
        mtime = header.path.stat().st_mtime
    except OSError:
        mtime = 0.0

    return (score, header.area_pixels, mtime, str(header.path).lower())


def discover_matching_packages(
    packages_root: str | Path = "output/crete_test/packages",
) -> dict[str, Path]:
    """
    Discover one final S1/S2/S3 package trio that shares an exact raster grid.

    This scans TIFF headers only; it does not load the large image arrays.
    """
    root = Path(packages_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Package root not found: {root}")

    candidates: dict[str, list[RasterHeader]] = {
        "sentinel-1": [],
        "sentinel-2": [],
        "sentinel-3": [],
    }

    for path in _iter_tifs(root):
        mission = _mission_from_path(path)
        if mission is None:
            continue
        try:
            candidates[mission].append(_read_header(path, mission))
        except rasterio.errors.RasterioIOError:
            continue

    missing = [mission for mission, rows in candidates.items() if not rows]
    if missing:
        raise FileNotFoundError(
            "Could not discover final package TIFF(s) for: " + ", ".join(missing)
            + f" under {root}"
        )

    keys_by_mission = {
        mission: {header.grid_key for header in rows}
        for mission, rows in candidates.items()
    }
    common_keys = set.intersection(*keys_by_mission.values())

    if common_keys:
        # Prefer the largest exact common grid. This avoids accidentally
        # choosing an older small-AOI test when a full-island package exists.
        def key_rank(key: tuple[Any, ...]) -> tuple[int, int]:
            _, _, width, height = key
            return (int(width) * int(height), int(width))

        selected_key = max(common_keys, key=key_rank)
        selected: dict[str, Path] = {}
        for mission, rows in candidates.items():
            matching = [row for row in rows if row.grid_key == selected_key]
            chosen = max(matching, key=_candidate_score)
            selected[mission] = chosen.path
        return selected

    # There is no exact trio. Return the strongest candidate for each mission
    # so the caller can produce a detailed mismatch report.
    return {
        mission: max(rows, key=_candidate_score).path
        for mission, rows in candidates.items()
    }


def _normalize_name(value: str | None) -> str:
    return "" if value is None else str(value).strip().lower().replace(" ", "_")


def _band_mapping(src: rasterio.io.DatasetReader) -> dict[str, int]:
    mapping: dict[str, int] = {}

    for index, description in enumerate(src.descriptions, start=1):
        if description:
            mapping[_normalize_name(description)] = index

    tag_names = src.tags().get("band_names", "")
    if tag_names:
        values = [value.strip() for value in tag_names.replace(";", ",").split(",") if value.strip()]
        for index, value in enumerate(values, start=1):
            if index <= src.count:
                mapping.setdefault(_normalize_name(value), index)

    return mapping


def _find_band_index(src: rasterio.io.DatasetReader, band_name: str) -> int:
    mapping = _band_mapping(src)
    wanted = _normalize_name(band_name)
    if wanted in mapping:
        return mapping[wanted]

    # Safe fallbacks for the compact packages created by this project.
    if wanted == "vv" and src.count >= 1:
        return 1
    if wanted == "vh" and src.count >= 2:
        return 2

    available = [description for description in src.descriptions if description]
    raise KeyError(
        f"Band {band_name!r} not found in {src.name}. "
        f"Available descriptions: {available}"
    )


def _grid_dict(header: RasterHeader) -> dict[str, Any]:
    return {
        "path": str(header.path),
        "crs": header.crs,
        "transform": list(header.transform),
        "width": header.width,
        "height": header.height,
        "count": header.count,
        "dtype": header.dtype,
        "nodata": header.nodata,
        "descriptions": list(header.descriptions),
    }


def _pixel_center_samples(header: RasterHeader) -> list[tuple[int, int, float, float]]:
    rows = sorted({0, header.height // 4, header.height // 2, (3 * header.height) // 4, header.height - 1})
    cols = sorted({0, header.width // 4, header.width // 2, (3 * header.width) // 4, header.width - 1})

    a, b, c, d, e, f = header.transform
    samples: list[tuple[int, int, float, float]] = []
    for row in rows:
        for col in cols:
            # Pixel center from affine transform.
            x = a * (col + 0.5) + b * (row + 0.5) + c
            y = d * (col + 0.5) + e * (row + 0.5) + f
            samples.append((row, col, float(x), float(y)))
    return samples


def exact_grid_report(s1_tif: str | Path, s2_tif: str | Path, s3_tif: str | Path) -> dict[str, Any]:
    headers = {
        "sentinel-1": _read_header(Path(s1_tif), "sentinel-1"),
        "sentinel-2": _read_header(Path(s2_tif), "sentinel-2"),
        "sentinel-3": _read_header(Path(s3_tif), "sentinel-3"),
    }

    reference = headers["sentinel-2"]
    exact = all(header.grid_key == reference.grid_key for header in headers.values())

    reference_samples = _pixel_center_samples(reference)
    sample_checks: dict[str, Any] = {}
    for mission, header in headers.items():
        mission_samples = _pixel_center_samples(header)
        equal = mission_samples == reference_samples
        max_dx = 0.0
        max_dy = 0.0
        if len(mission_samples) == len(reference_samples):
            for (_, _, x, y), (_, _, rx, ry) in zip(mission_samples, reference_samples):
                max_dx = max(max_dx, abs(x - rx))
                max_dy = max(max_dy, abs(y - ry))
        else:
            equal = False
            max_dx = math.inf
            max_dy = math.inf

        sample_checks[mission] = {
            "matches_sentinel2": bool(equal),
            "max_abs_x_difference_m": float(max_dx),
            "max_abs_y_difference_m": float(max_dy),
        }

    return {
        "exact_grid_match": bool(exact),
        "reference_mission": "sentinel-2",
        "rasters": {mission: _grid_dict(header) for mission, header in headers.items()},
        "pixel_center_checks": sample_checks,
    }


def _preview_shape(width: int, height: int, max_width: int) -> tuple[int, int]:
    if max_width < 256:
        raise ValueError("max_preview_width must be at least 256.")
    scale = min(1.0, float(max_width) / float(width))
    out_width = max(1, int(round(width * scale)))
    out_height = max(1, int(round(height * scale)))
    return out_height, out_width


def _read_band_preview(
    tif_path: Path,
    band_name: str,
    out_shape: tuple[int, int],
    *,
    log_transform: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    with rasterio.open(tif_path) as src:
        index = _find_band_index(src, band_name)
        data = src.read(
            index,
            out_shape=out_shape,
            masked=True,
            resampling=Resampling.nearest,
        )

    mask = ~np.ma.getmaskarray(data)
    values = np.asarray(np.ma.getdata(data), dtype=np.float32)
    values[~mask] = np.nan
    mask &= np.isfinite(values)

    if log_transform:
        positive = mask & (values > 0)
        transformed = np.full(values.shape, np.nan, dtype=np.float32)
        transformed[positive] = np.log1p(values[positive])
        values = transformed
        mask = positive

    return values, mask, index


def _read_band_window(
    tif_path: Path,
    band_name: str,
    window: Window,
    *,
    log_transform: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    with rasterio.open(tif_path) as src:
        index = _find_band_index(src, band_name)
        data = src.read(index, window=window, masked=True)

    mask = ~np.ma.getmaskarray(data)
    values = np.asarray(np.ma.getdata(data), dtype=np.float32)
    values[~mask] = np.nan
    mask &= np.isfinite(values)

    if log_transform:
        positive = mask & (values > 0)
        transformed = np.full(values.shape, np.nan, dtype=np.float32)
        transformed[positive] = np.log1p(values[positive])
        values = transformed
        mask = positive

    return values, mask, index


def _robust_normalize(
    values: np.ndarray,
    valid: np.ndarray,
    percentile_range: tuple[float, float] = (2.0, 98.0),
) -> np.ndarray:
    output = np.zeros(values.shape, dtype=np.float32)
    usable = valid & np.isfinite(values)
    sample = values[usable]
    if sample.size == 0:
        return output

    low, high = np.percentile(sample, percentile_range)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.nanmin(sample))
        high = float(np.nanmax(sample))
    if high <= low:
        output[usable] = 0.5
        return output

    output[usable] = np.clip((values[usable] - low) / (high - low), 0.0, 1.0)
    return output


def _edge_strength(normalized: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Simple central-difference edge magnitude without extra dependencies."""
    image = np.asarray(normalized, dtype=np.float32)
    gx = np.zeros_like(image)
    gy = np.zeros_like(image)

    gx[:, 1:-1] = 0.5 * (image[:, 2:] - image[:, :-2])
    gy[1:-1, :] = 0.5 * (image[2:, :] - image[:-2, :])
    edge = np.hypot(gx, gy)

    # Avoid turning NoData/swath boundaries into false coastline evidence.
    inner = valid.copy()
    if inner.shape[0] >= 3 and inner.shape[1] >= 3:
        inner[1:-1, 1:-1] &= (
            valid[:-2, 1:-1]
            & valid[2:, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
        )
    edge[~inner] = 0.0

    usable = edge[inner & np.isfinite(edge)]
    if usable.size:
        ceiling = float(np.percentile(usable, 99.5))
        if ceiling > 0:
            edge = np.clip(edge / ceiling, 0.0, 1.0)
    return edge.astype(np.float32, copy=False)


def _save_rgb(path: Path, red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.dstack([
        np.clip(red, 0.0, 1.0),
        np.clip(green, 0.0, 1.0),
        np.clip(blue, 0.0, 1.0),
    ])
    plt.imsave(path, rgb)
    return path


def _save_pairwise_red_cyan(path: Path, first: np.ndarray, second: np.ndarray) -> Path:
    # first-only edges are red; second-only edges are cyan; coincidence is white.
    return _save_rgb(path, first, second, second)


def _display_paths(paths: Iterable[Path]) -> None:
    try:
        from IPython.display import Image, display
    except ImportError:
        return

    for path in paths:
        print(f"\n{path.name}")
        display(Image(filename=str(path)))


def _common_window_for_lonlat(
    reference_tif: Path,
    lon: float,
    lat: float,
    size_km: float,
) -> Window:
    with rasterio.open(reference_tif) as src:
        if src.crs is None:
            raise ValueError(f"Reference raster has no CRS: {reference_tif}")
        xs, ys = transform_coordinates("EPSG:4326", src.crs, [float(lon)], [float(lat)])
        row, col = src.index(xs[0], ys[0])
        pixel_size_x = abs(float(src.transform.a))
        pixel_size_y = abs(float(src.transform.e))
        pixel_size = max(pixel_size_x, pixel_size_y)
        side_pixels = max(32, int(round(float(size_km) * 1000.0 / pixel_size)))
        half = side_pixels // 2

        col_off = max(0, min(src.width - 1, col - half))
        row_off = max(0, min(src.height - 1, row - half))
        width = min(side_pixels, src.width - col_off)
        height = min(side_pixels, src.height - row_off)

    return Window(col_off=int(col_off), row_off=int(row_off), width=int(width), height=int(height))


def _make_triplet_outputs(
    *,
    label: str,
    s1_tif: Path,
    s2_tif: Path,
    s3_tif: Path,
    bands: dict[str, str],
    output_dir: Path,
    out_shape: tuple[int, int] | None = None,
    window: Window | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    if (out_shape is None) == (window is None):
        raise ValueError("Provide exactly one of out_shape or window.")

    reader = _read_band_preview if out_shape is not None else _read_band_window

    kwargs_s1: dict[str, Any] = {"log_transform": True}
    kwargs_optical: dict[str, Any] = {"log_transform": False}

    if out_shape is not None:
        s1_values, s1_valid, s1_index = reader(s1_tif, bands["sentinel-1"], out_shape, **kwargs_s1)
        s2_values, s2_valid, s2_index = reader(s2_tif, bands["sentinel-2"], out_shape, **kwargs_optical)
        s3_values, s3_valid, s3_index = reader(s3_tif, bands["sentinel-3"], out_shape, **kwargs_optical)
    else:
        assert window is not None
        s1_values, s1_valid, s1_index = reader(s1_tif, bands["sentinel-1"], window, **kwargs_s1)
        s2_values, s2_valid, s2_index = reader(s2_tif, bands["sentinel-2"], window, **kwargs_optical)
        s3_values, s3_valid, s3_index = reader(s3_tif, bands["sentinel-3"], window, **kwargs_optical)

    s1 = _robust_normalize(s1_values, s1_valid)
    s2 = _robust_normalize(s2_values, s2_valid)
    s3 = _robust_normalize(s3_values, s3_valid)

    e1 = _edge_strength(s1, s1_valid)
    e2 = _edge_strength(s2, s2_valid)
    e3 = _edge_strength(s3, s3_valid)

    outputs = [
        _save_rgb(output_dir / f"{label}_raw_rgb.png", s1, s2, s3),
        _save_rgb(output_dir / f"{label}_edges_rgb.png", e1, e2, e3),
        _save_pairwise_red_cyan(output_dir / f"{label}_s1_vs_s2_edges.png", e1, e2),
        _save_pairwise_red_cyan(output_dir / f"{label}_s2_vs_s3_edges.png", e2, e3),
        _save_pairwise_red_cyan(output_dir / f"{label}_s1_vs_s3_edges.png", e1, e3),
    ]

    record = {
        "label": label,
        "bands": {
            "sentinel-1": {"name": bands["sentinel-1"], "index": s1_index},
            "sentinel-2": {"name": bands["sentinel-2"], "index": s2_index},
            "sentinel-3": {"name": bands["sentinel-3"], "index": s3_index},
        },
        "output_files": [str(path) for path in outputs],
    }
    if out_shape is not None:
        record["preview_shape"] = [int(out_shape[0]), int(out_shape[1])]
    if window is not None:
        record["window"] = {
            "col_off": int(window.col_off),
            "row_off": int(window.row_off),
            "width": int(window.width),
            "height": int(window.height),
        }

    return outputs, record


def run_alignment_test(
    *,
    packages_root: str | Path = "output/crete_test/packages",
    s1_tif: str | Path | None = None,
    s2_tif: str | Path | None = None,
    s3_tif: str | Path | None = None,
    output_dir: str | Path = "output/alignment_test",
    max_preview_width: int = 2400,
    zoom_centers_lonlat: Sequence[tuple[str, float, float]] | None = None,
    zoom_size_km: float = 12.0,
    show: bool = True,
    require_exact_grid: bool = True,
) -> dict[str, Any]:
    """
    Run the complete exact-grid + coastline visual alignment test.

    Fast notebook use:

        from cross_mission_coastline_alignment import run_alignment_test

        report = run_alignment_test(
            packages_root="output/crete_test/packages",
            output_dir="output/alignment_test",
        )

    If paths are omitted, the function auto-discovers the strongest S1/S2/S3
    final package trio under ``packages_root`` and prefers an exact common grid.
    """
    if any(value is None for value in (s1_tif, s2_tif, s3_tif)):
        discovered = discover_matching_packages(packages_root)
        s1_tif = s1_tif or discovered["sentinel-1"]
        s2_tif = s2_tif or discovered["sentinel-2"]
        s3_tif = s3_tif or discovered["sentinel-3"]

    paths = {
        "sentinel-1": Path(str(s1_tif)).expanduser().resolve(),
        "sentinel-2": Path(str(s2_tif)).expanduser().resolve(),
        "sentinel-3": Path(str(s3_tif)).expanduser().resolve(),
    }
    for mission, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{mission} TIFF not found: {path}")

    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    grid = exact_grid_report(paths["sentinel-1"], paths["sentinel-2"], paths["sentinel-3"])

    print("\nCROSS-MISSION GRID ALIGNMENT")
    print("----------------------------")
    for mission in ("sentinel-1", "sentinel-2", "sentinel-3"):
        row = grid["rasters"][mission]
        print(f"{mission.upper():10s}: {row['width']}x{row['height']} | {row['crs']} | {row['transform']}")
    print(f"\nExact CRS/transform/shape match: {grid['exact_grid_match']}")
    for mission, row in grid["pixel_center_checks"].items():
        print(
            f"{mission.upper():10s} pixel-center check vs S2: {row['matches_sentinel2']} "
            f"(max dx={row['max_abs_x_difference_m']:.12g} m, "
            f"dy={row['max_abs_y_difference_m']:.12g} m)"
        )

    if require_exact_grid and not grid["exact_grid_match"]:
        report = {
            "status": "failed_grid_mismatch",
            "grid": grid,
            "visual_outputs": [],
            "message": "Visual combination was skipped because the three TIFF headers are not on one exact grid.",
        }
        report_path = output_root / "alignment_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFAILED: exact grid mismatch. Report: {report_path}")
        return report

    reference = grid["rasters"]["sentinel-2"]
    out_shape = _preview_shape(reference["width"], reference["height"], int(max_preview_width))

    all_outputs: list[Path] = []
    visual_records: list[dict[str, Any]] = []

    print("\nReading downsampled coastline previews only (source TIFFs are not modified)...")

    primary_outputs, primary_record = _make_triplet_outputs(
        label="01_primary_nir",
        s1_tif=paths["sentinel-1"],
        s2_tif=paths["sentinel-2"],
        s3_tif=paths["sentinel-3"],
        bands=PRIMARY_BANDS,
        output_dir=output_root,
        out_shape=out_shape,
    )
    all_outputs.extend(primary_outputs)
    visual_records.append(primary_record)

    secondary_outputs, secondary_record = _make_triplet_outputs(
        label="02_secondary_red",
        s1_tif=paths["sentinel-1"],
        s2_tif=paths["sentinel-2"],
        s3_tif=paths["sentinel-3"],
        bands=SECONDARY_BANDS,
        output_dir=output_root,
        out_shape=out_shape,
    )
    all_outputs.extend(secondary_outputs)
    visual_records.append(secondary_record)

    zoom_records: list[dict[str, Any]] = []
    if zoom_centers_lonlat:
        zoom_root = output_root / "coastline_zooms"
        for name, lon, lat in zoom_centers_lonlat:
            window = _common_window_for_lonlat(paths["sentinel-2"], lon, lat, zoom_size_km)
            outputs, record = _make_triplet_outputs(
                label=str(name),
                s1_tif=paths["sentinel-1"],
                s2_tif=paths["sentinel-2"],
                s3_tif=paths["sentinel-3"],
                bands=PRIMARY_BANDS,
                output_dir=zoom_root,
                window=window,
            )
            record["center_lonlat"] = [float(lon), float(lat)]
            record["size_km_requested"] = float(zoom_size_km)
            all_outputs.extend(outputs)
            zoom_records.append(record)

    report = {
        "status": "passed_exact_grid" if grid["exact_grid_match"] else "visual_only_grid_mismatch",
        "grid": grid,
        "selected_tiffs": {mission: str(path) for mission, path in paths.items()},
        "whole_aoi_visual_tests": visual_records,
        "coastline_zooms": zoom_records,
        "visual_outputs": [str(path) for path in all_outputs],
        "interpretation": {
            "raw_rgb": "R=S1, G=S2, B=S3 after independent display-only percentile stretches.",
            "edges_rgb": "R=S1 edges, G=S2 edges, B=S3 edges. Coincident strong edges trend toward white/neutral; persistent colored fringes deserve inspection.",
            "pairwise_red_cyan": "First mission is red; second mission is cyan. Coincident edges trend toward white.",
            "important_limit": "Sentinel-3 OLCI is natively about 300 m. Its 10 m target-grid pixels are aligned but do not contain 10 m native spatial detail, so a blockier coastline is expected.",
        },
    }

    report_path = output_root / "alignment_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nVISUAL TEST OUTPUTS")
    print("-------------------")
    for path in all_outputs:
        print(path)
    print(f"\nJSON report: {report_path}")

    if show:
        # Show the most useful outputs inline first. The full list remains on disk.
        preferred = [
            output_root / "01_primary_nir_raw_rgb.png",
            output_root / "01_primary_nir_edges_rgb.png",
            output_root / "01_primary_nir_s1_vs_s2_edges.png",
            output_root / "01_primary_nir_s2_vs_s3_edges.png",
        ]
        if zoom_records:
            preferred.extend(
                Path(record["output_files"][1])
                for record in zoom_records
                if len(record.get("output_files", [])) > 1
            )
        _display_paths([path for path in preferred if path.is_file()])

    return report


def run_crete_alignment_test(
    *,
    packages_root: str | Path = "output/crete_test/packages",
    output_dir: str | Path = "output/alignment_test",
    max_preview_width: int = 2400,
    zoom_size_km: float = 12.0,
    show: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper for the current all-Crete S1/S2/S3 packages."""
    return run_alignment_test(
        packages_root=packages_root,
        output_dir=output_dir,
        max_preview_width=max_preview_width,
        zoom_centers_lonlat=DEFAULT_CRETE_ZOOMS,
        zoom_size_km=zoom_size_km,
        show=show,
        require_exact_grid=True,
    )


if __name__ == "__main__":
    run_crete_alignment_test(show=False)
