from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rasterio
from rasterio.windows import Window


class SentinelSupercubeError(RuntimeError):
    """Raised when a Sentinel supercube cannot be built safely."""


def _transform6(transform) -> list[float]:
    return [
        float(transform.a),
        float(transform.b),
        float(transform.c),
        float(transform.d),
        float(transform.e),
        float(transform.f),
    ]


def _grid_record(src: rasterio.io.DatasetReader) -> dict[str, Any]:
    return {
        "crs": str(src.crs) if src.crs is not None else None,
        "transform": _transform6(src.transform),
        "width": int(src.width),
        "height": int(src.height),
        "resolution": [abs(float(src.transform.a)), abs(float(src.transform.e))],
        "bounds": [
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        ],
    }


def _same_exact_grid(
    reference: rasterio.io.DatasetReader,
    candidate: rasterio.io.DatasetReader,
) -> bool:
    return bool(
        reference.crs == candidate.crs
        and reference.transform == candidate.transform
        and reference.width == candidate.width
        and reference.height == candidate.height
    )


def _safe_band_name(value: str | None, index: int) -> str:
    text = (value or "").strip()
    return text if text else f"BAND_{index:02d}"


def _unique_prefixed_names(
    mission: str,
    descriptions: Iterable[str | None],
) -> list[str]:
    names: list[str] = []
    used: dict[str, int] = {}
    for index, description in enumerate(descriptions, start=1):
        base = f"{mission}_{_safe_band_name(description, index)}"
        count = used.get(base, 0) + 1
        used[base] = count
        names.append(base if count == 1 else f"{base}_{count:02d}")
    return names


def _iter_windows(width: int, height: int, block_size: int) -> Iterable[Window]:
    size = max(128, int(block_size))
    for row_off in range(0, height, size):
        h = min(size, height - row_off)
        for col_off in range(0, width, size):
            w = min(size, width - col_off)
            yield Window(col_off=col_off, row_off=row_off, width=w, height=h)


def _source_nodata_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return "NaN"
    except TypeError:
        pass
    return str(value)


def build_sentinel_supercube(
    s1_tif: str | Path,
    s2_tif: str | Path,
    s3_tif: str | Path,
    *,
    output_tif: str | Path,
    overwrite: bool = False,
    require_exact_grid: bool = True,
    block_size: int = 512,
    compression: str = "DEFLATE",
    output_dtype: str = "float32",
    write_metadata_json: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build one multiband GeoTIFF containing every band from packaged S1/S2/S3.

    The source rasters are stacked in this order:

        1. every Sentinel-1 band
        2. every Sentinel-2 band
        3. every Sentinel-3 band

    The function does not resample or move any source. By default all three
    inputs must already have exactly the same CRS, affine transform, width,
    and height. This is the expected case for packages created by ``get_ALL``.

    A GeoTIFF has one storage dtype for all bands, so the output defaults to
    float32. UInt16 Sentinel-2 values are represented exactly in float32, while
    existing floating-point Sentinel-1/Sentinel-3 values are retained at
    float32 precision. Source nodata/masked pixels are written as NaN.

    Data are copied window-by-window; the complete rasters are never loaded
    into RAM at once.
    """
    paths = {
        "S1": Path(s1_tif).expanduser().resolve(),
        "S2": Path(s2_tif).expanduser().resolve(),
        "S3": Path(s3_tif).expanduser().resolve(),
    }
    for mission, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{mission} packaged TIFF not found: {path}")

    output_path = Path(output_tif).expanduser().resolve()
    metadata_path = output_path.with_suffix(".json")

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Supercube already exists: {output_path}\n"
            "Set overwrite=True only if you want to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp.tif")
    temporary_path.unlink(missing_ok=True)

    srcs: dict[str, rasterio.io.DatasetReader] = {}
    try:
        srcs = {mission: rasterio.open(path) for mission, path in paths.items()}
        reference = srcs["S2"]

        if reference.crs is None:
            raise SentinelSupercubeError("Sentinel-2 reference TIFF has no CRS.")

        exact_grid = all(
            _same_exact_grid(reference, srcs[mission])
            for mission in ("S1", "S3")
        )
        if require_exact_grid and not exact_grid:
            details = {
                mission: _grid_record(src)
                for mission, src in srcs.items()
            }
            raise SentinelSupercubeError(
                "The three packaged TIFFs are not on the exact same pixel grid. "
                "The supercube intentionally does not resample inputs.\n"
                + json.dumps(details, indent=2)
            )

        output_np_dtype = np.dtype(output_dtype)
        if not np.issubdtype(output_np_dtype, np.floating):
            raise ValueError(
                "output_dtype must be floating-point because the supercube uses NaN "
                "for a common nodata representation."
            )

        source_records: list[dict[str, Any]] = []
        band_records: list[dict[str, Any]] = []
        cube_band = 1

        for mission in ("S1", "S2", "S3"):
            src = srcs[mission]
            descriptions = list(src.descriptions or ())
            if len(descriptions) < src.count:
                descriptions.extend([None] * (src.count - len(descriptions)))
            cube_names = _unique_prefixed_names(mission, descriptions[: src.count])

            source_records.append(
                {
                    "mission": mission,
                    "path": str(paths[mission]),
                    "band_count": int(src.count),
                    "dtypes": list(src.dtypes),
                    "nodata": _source_nodata_text(src.nodata),
                    "grid": _grid_record(src),
                }
            )

            for source_band in range(1, src.count + 1):
                source_name = _safe_band_name(
                    descriptions[source_band - 1],
                    source_band,
                )
                band_records.append(
                    {
                        "cube_band": cube_band,
                        "cube_name": cube_names[source_band - 1],
                        "mission": mission,
                        "source_band": source_band,
                        "source_name": source_name,
                        "source_dtype": src.dtypes[source_band - 1],
                        "source_nodata": _source_nodata_text(src.nodata),
                        "source_path": str(paths[mission]),
                    }
                )
                cube_band += 1

        total_bands = len(band_records)
        if total_bands == 0:
            raise SentinelSupercubeError("The supplied TIFFs contain no bands.")

        profile = reference.profile.copy()
        profile.update(
            driver="GTiff",
            width=int(reference.width),
            height=int(reference.height),
            count=int(total_bands),
            dtype=output_np_dtype.name,
            crs=reference.crs,
            transform=reference.transform,
            nodata=np.nan,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress=str(compression).upper(),
            BIGTIFF="YES",
            interleave="band",
        )
        # Predictor 3 is the floating-point predictor supported by DEFLATE/ZSTD.
        if str(compression).upper() in {"DEFLATE", "ZSTD", "LZW"}:
            profile["predictor"] = 3

        uncompressed_bytes = (
            int(reference.width)
            * int(reference.height)
            * total_bands
            * output_np_dtype.itemsize
        )

        if verbose:
            print("\nSENTINEL S1 + S2 + S3 SUPERCUBE")
            print("--------------------------------")
            for source in source_records:
                print(
                    f"{source['mission']}: {source['band_count']} band(s) | "
                    f"{Path(source['path']).name}"
                )
            print(f"Total bands:        {total_bands}")
            print(
                f"Grid:               {reference.width}x{reference.height} | "
                f"{reference.crs} | {abs(reference.transform.a):g} m"
            )
            print(f"Exact grid match:   {exact_grid}")
            print(f"Output dtype:       {output_np_dtype.name}")
            print(
                "Uncompressed size:  "
                f"~{uncompressed_bytes / (1024 ** 3):.2f} GiB "
                "(actual compressed TIFF may be smaller)"
            )
            print(f"Output:             {output_path}")

        mission_offsets: dict[str, tuple[int, int]] = {}
        offset = 1
        for mission in ("S1", "S2", "S3"):
            count = int(srcs[mission].count)
            mission_offsets[mission] = (offset, offset + count - 1)
            offset += count

        windows = list(_iter_windows(reference.width, reference.height, block_size))
        total_windows = len(windows)

        with rasterio.open(temporary_path, "w", **profile) as dst:
            dst.update_tags(
                package_type="sentinel_1_2_3_supercube",
                source_order="S1,S2,S3",
                source_count="3",
                total_band_count=str(total_bands),
                exact_grid_match=str(bool(exact_grid)).lower(),
                reference_mission="S2",
                output_dtype=output_np_dtype.name,
                common_nodata="NaN",
            )

            # Describe every output band and keep source provenance on-band.
            for record in band_records:
                index = int(record["cube_band"])
                dst.set_band_description(index, str(record["cube_name"]))
                dst.update_tags(
                    index,
                    source_mission=str(record["mission"]),
                    source_path=str(record["source_path"]),
                    source_band=str(record["source_band"]),
                    source_band_name=str(record["source_name"]),
                    source_dtype=str(record["source_dtype"]),
                    source_nodata=str(record["source_nodata"]),
                )

            for window_index, window in enumerate(windows, start=1):
                for mission in ("S1", "S2", "S3"):
                    src = srcs[mission]
                    first_band, last_band = mission_offsets[mission]
                    indexes = list(range(first_band, last_band + 1))

                    data = src.read(
                        window=window,
                        masked=True,
                        out_dtype=output_np_dtype.name,
                    )
                    data = np.ma.filled(data, np.nan).astype(
                        output_np_dtype,
                        copy=False,
                    )
                    dst.write(data, indexes=indexes, window=window)

                if verbose and (
                    window_index == 1
                    or window_index == total_windows
                    or window_index % max(1, total_windows // 20) == 0
                ):
                    pct = 100.0 * window_index / total_windows
                    print(
                        f"  stacking windows: {window_index}/{total_windows} "
                        f"({pct:5.1f}%)",
                        flush=True,
                    )

        temporary_path.replace(output_path)

        metadata = {
            "package_type": "sentinel_1_2_3_supercube",
            "output_tif": str(output_path),
            "output_dtype": output_np_dtype.name,
            "common_nodata": "NaN",
            "exact_grid_match": bool(exact_grid),
            "reference_mission": "S2",
            "grid": _grid_record(reference),
            "source_count": 3,
            "sources": source_records,
            "band_count": total_bands,
            "bands": band_records,
            "storage": {
                "compression": str(compression).upper(),
                "tiled": True,
                "bigtiff": True,
                "block_size_processing": int(block_size),
                "estimated_uncompressed_bytes": int(uncompressed_bytes),
            },
        }

        if write_metadata_json:
            metadata_path.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )

        if verbose:
            print("\nSupercube complete.")
            print(f"TIFF: {output_path}")
            if write_metadata_json:
                print(f"JSON: {metadata_path}")
            print("Band order: S1 -> S2 -> S3")

        return {
            "status": "created",
            "output_tif": str(output_path),
            "output_metadata": str(metadata_path) if write_metadata_json else None,
            "band_count": total_bands,
            "bands_by_mission": {
                mission: int(srcs[mission].count)
                for mission in ("S1", "S2", "S3")
            },
            "exact_grid_match": bool(exact_grid),
            "grid": _grid_record(reference),
            "estimated_uncompressed_gib": uncompressed_bytes / (1024 ** 3),
        }

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        for src in srcs.values():
            src.close()


# Short alias for notebook use.
build_supercube = build_sentinel_supercube
