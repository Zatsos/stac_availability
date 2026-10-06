"""Accelerated writers invoked by the existing mission packagers."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from stac.parallel_mosaic import stream_parallel_mosaic


def _same_layout(src: Any, grid: dict[str, Any], names: list[str], dtype: str) -> bool:
    return (src.crs == grid["crs"] and src.transform == grid["transform"]
            and src.width == int(grid["width"]) and src.height == int(grid["height"])
            and src.count == len(names) and list(src.descriptions) == names
            and all(item == dtype for item in src.dtypes))


def write_s2_mosaic(output_path: Path, band_sources: list[dict[str, Any]],
                    target_grid: dict[str, Any], metadata: dict[str, Any], *,
                    add_valid_data_mask: bool, overwrite: bool) -> tuple[Path, list[str]]:
    import rasterio
    from stac.sentinel2_packager import MASK_OR_CLASS_BANDS, NODATA_UINT16, Sentinel2PackagingError
    names = [str(row["output_name"]) for row in band_sources]
    if add_valid_data_mask:
        names.append("VALID_DATA_MASK")
    if output_path.is_file() and not overwrite:
        with rasterio.open(output_path) as src:
            if _same_layout(src, target_grid, names, "uint16"):
                return output_path, names
        raise Sentinel2PackagingError(f"Existing Sentinel-2 package has wrong grid/layout: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.tmp.tif")
    profile = dict(driver="GTiff", width=int(target_grid["width"]), height=int(target_grid["height"]),
                   count=len(names), dtype="uint16", crs=target_grid["crs"], transform=target_grid["transform"],
                   nodata=NODATA_UINT16, tiled=True, blockxsize=256, blockysize=256,
                   compress="deflate", predictor=2, interleave="band", BIGTIFF="YES")
    specs = [{"name": str(row["output_name"]), "source_band": str(row["source_band"]),
              "sources": [{"path": str(path)} for path in row["source_files"]]}
             for row in band_sources]
    union_indices = ([i for i, row in enumerate(band_sources) if row["output_name"] not in MASK_OR_CLASS_BANDS]
                     if add_valid_data_mask else None)
    try:
        with rasterio.open(temporary, "w", **profile) as dst:
            stats = stream_parallel_mosaic(dst, kind="s2", specs=specs, grid=target_grid,
                                           dtype="uint16", nodata=NODATA_UINT16,
                                           valid_union_indices=union_indices)
            for index, name in enumerate(names, 1):
                dst.set_band_description(index, name)
            dst.update_tags(collection=str(metadata.get("collection", "sentinel-2")),
                            date=str(metadata.get("date", "")),
                            source_dates=",".join(metadata.get("source_dates", [])),
                            target_resolution_m=str(metadata.get("target_resolution_m", "")),
                            band_names=",".join(names), package_dtype="uint16", package_nodata=str(NODATA_UINT16),
                            value_storage="raw_integer_DN_no_float_conversion",
                            processing_mode="bounded_parallel_windows_single_writer",
                            bbox_epsg4326=json.dumps(metadata.get("bbox_epsg4326", [])))
        with rasterio.open(temporary) as check:
            if not _same_layout(check, target_grid, names, "uint16"):
                raise Sentinel2PackagingError("Sentinel-2 output grid/layout verification failed.")
        temporary.replace(output_path)
        metadata["execution"] = stats
        metadata["processing_mode"] = "bounded_parallel_windows_single_writer"
        return output_path, names
    finally:
        temporary.unlink(missing_ok=True)


def package_s1_windowed(*, sources: dict, target_grid: dict, dtype: Any,
                         selected_product_dirs: list[Path], date_dir: Path,
                         date: str, output_dir: str | Path, explicit_target_grid: bool,
                         overwrite: bool, cleanup_source: bool,
                         minimum_valid_coverage_percent: float | None) -> dict[str, Any]:
    import rasterio
    from stac.sentinel1_packager import (
        Sentinel1PackagingError, _cleanup_product_dirs, _dataset_common_valid_coverage_percent,
        _output_product_folder_name,
    )
    from stac.sentinel2_packager import target_grid_fingerprint
    output = (Path(output_dir) / "sentinel-1" / date / _output_product_folder_name(selected_product_dirs)
              / "vv_vh_stacked_clipped.tif")
    coverage = None
    status = "packaged"
    stats: dict[str, Any] = {}
    if output.is_file() and not overwrite:
        with rasterio.open(output) as src:
            if not _same_layout(src, target_grid, ["VV", "VH"], dtype.name):
                raise Sentinel1PackagingError(f"Existing package has wrong grid/layout: {output}")
            coverage = _dataset_common_valid_coverage_percent(src)
        if minimum_valid_coverage_percent is None or coverage + 1e-9 >= minimum_valid_coverage_percent:
            status = "skipped_existing"
    if status != "skipped_existing":
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.tmp.tif")
        profile = dict(driver="GTiff", width=int(target_grid["width"]), height=int(target_grid["height"]),
                       count=2, dtype=dtype.name, crs=target_grid["crs"], transform=target_grid["transform"],
                       nodata=0, compress="deflate", predictor=2, interleave="band", tiled=True,
                       blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        specs = [{"name": pol, "source_band": pol,
                  "sources": [{"path": str(path)} for path in sources[pol]]} for pol in ("VV", "VH")]
        try:
            with rasterio.open(temporary, "w", **profile) as dst:
                stats = stream_parallel_mosaic(dst, kind="s1", specs=specs, grid=target_grid,
                                               dtype=dtype.name, nodata=0)
                if not all(stats["valid_pixels_by_band"]):
                    raise Sentinel1PackagingError("VV or VH has no valid target-grid pixels.")
                coverage = stats["common_valid_coverage_percent"]
                if minimum_valid_coverage_percent is not None and coverage + 1e-9 < minimum_valid_coverage_percent:
                    raise Sentinel1PackagingError(
                        f"S1 package common coverage {coverage:.2f}% is below {minimum_valid_coverage_percent:.2f}%; sources retained.")
                dst.set_band_description(1, "VV")
                dst.set_band_description(2, "VH")
                dst.update_tags(collection="sentinel-1-grd", date=date, band_names="VV,VH",
                                matched_sentinel2_grid=str(explicit_target_grid).lower(),
                                target_grid_fingerprint=target_grid_fingerprint(target_grid),
                                source_products=",".join(p.name for p in selected_product_dirs),
                                resampling="nearest", package_layout="compact_vv_vh_only",
                                processing_mode="bounded_parallel_windows_single_writer",
                                source_scene_count=str(len(selected_product_dirs)),
                                valid_coverage_percent=f"{coverage:.6f}")
            with rasterio.open(temporary) as check:
                if not _same_layout(check, target_grid, ["VV", "VH"], dtype.name):
                    raise Sentinel1PackagingError("Sentinel-1 output verification failed.")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    deleted = _cleanup_product_dirs(selected_product_dirs, date_dir) if cleanup_source else []
    package = {"status": status, "output_tif": str(output), "band_names": ["VV", "VH"],
               "dtype": dtype.name, "nodata": 0, "crs": str(target_grid["crs"]),
               "transform": list(target_grid["transform"])[:6], "width": target_grid["width"],
               "height": target_grid["height"], "resolution_m": target_grid["resolution_m"],
               "target_grid_fingerprint": target_grid_fingerprint(target_grid),
               "aligned_to_explicit_target_grid": explicit_target_grid,
               "source_product_dirs": [str(p) for p in selected_product_dirs],
               "source_vv_files": [str(p) for p in sources["VV"]],
               "source_vh_files": [str(p) for p in sources["VH"]],
               "source_scene_count": len(selected_product_dirs), "valid_coverage_percent": coverage,
               "minimum_valid_coverage_percent": minimum_valid_coverage_percent,
               "execution": stats}
    if stats:
        package.update(vv_sources_used=stats["sources_used_by_band"][0], vh_sources_used=stats["sources_used_by_band"][1])
    return {"status": status, "date": date, "package_count": 1, "failed": 0,
            "packages": [package], "failures": [], "deleted_source_product_dirs": deleted,
            "deleted_source_product_dir_count": len(deleted)}


def stream_olci_mosaic(destination: Any, selected_dirs: list[Path], grid: dict[str, Any]):
    from stac.sentinel3_packager import (
        _olci_expected_band_names, _find_olci_radiance_netcdf, _find_olci_geolocation_netcdf,
    )
    specs = []
    records = []
    for index, name in enumerate(_olci_expected_band_names(), 1):
        sources = [{"path": str(_find_olci_radiance_netcdf(root, name)),
                    "geo": str(_find_olci_geolocation_netcdf(root))} for root in selected_dirs]
        specs.append({"name": name, "source_band": name, "sources": sources})
        records.append({"index": index, "name": name,
                        "source_files": [s["path"] for s in sources],
                        "geolocation_files": list(dict.fromkeys(s["geo"] for s in sources)),
                        "source_scene_count": len(sources), "resampling": "nearest",
                        "geolocation_method": "2d_lat_lon_gcp_direct_to_target_grid"})
    stats = stream_parallel_mosaic(destination, kind="olci", specs=specs, grid=grid,
                                   dtype="float32", nodata=-9999.0)
    for record, used in zip(records, stats["sources_used_by_band"]):
        record["sources_used"] = used
        destination.set_band_description(record["index"], record["name"])
    return records, stats
