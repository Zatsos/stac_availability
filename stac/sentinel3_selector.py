from __future__ import annotations

import tempfile
from datetime import date as date_type, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import netCDF4
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import box as shapely_box, shape as shapely_shape
from shapely.ops import transform as shapely_transform, unary_union

from stac.client import search_stac_items
from stac.s3_client import get_cdse_bucket_name
from stac.s3_downloader import (
    download_s3_object,
    find_product_prefixes_for_item,
    list_s3_objects_under_prefix,
)
from stac.sentinel2_packager import build_target_grid, normalize_target_grid, target_grid_fingerprint


OLCI_L1_NTC_COLLECTION = "sentinel-3-olci-1-efr-ntc"
OLCI_PRELIMINARY_CLOUD_FALLBACK_MASK = 0x08000000
OLCI_INVALID_FALLBACK_MASK = 0x02000000
DEFAULT_EXACT_COMBINATION_LIMIT = 12


class Sentinel3SelectionError(RuntimeError):
    """Raised when a cloud/coverage-aware OLCI selection cannot be made."""


def _normalize_bbox(bbox: Sequence[float]) -> list[float]:
    values = [float(value) for value in bbox]
    if len(values) != 4:
        raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat].")
    if values[0] >= values[2] or values[1] >= values[3]:
        raise ValueError(f"Invalid bbox order: {values}")
    return values


def _normalize_date(value: str | date_type) -> str:
    if isinstance(value, date_type):
        return value.isoformat()
    return date_type.fromisoformat(str(value).strip()).isoformat()


def _item_datetime(item: dict[str, Any]) -> str:
    properties = item.get("properties", {}) or {}
    for key in ("datetime", "start_datetime", "end_datetime"):
        value = properties.get(key)
        if value:
            return str(value)
    return ""


def _olci_pass_key(item: dict[str, Any]) -> tuple[str, str, str]:
    """Group adjacent OLCI product segments from one physical acquisition pass.

    Prefer STAC orbit metadata. If orbit metadata is absent, use platform plus
    acquisition hour rather than mixing every product from the same calendar day.
    """
    properties = item.get("properties", {}) or {}
    item_id = str(item.get("id") or "")
    platform = str(
        properties.get("platform")
        or properties.get("constellation")
        or (item_id.split("_")[0] if item_id else "UNKNOWN")
        or "UNKNOWN"
    ).upper()
    orbit_state = str(properties.get("sat:orbit_state") or "UNKNOWN").upper()

    orbit = None
    for key in (
        "sat:absolute_orbit",
        "absoluteOrbitNumber",
        "absolute_orbit",
        "sat:relative_orbit",
        "relativeOrbitNumber",
        "relative_orbit",
    ):
        value = properties.get(key)
        if value is not None and str(value).strip():
            orbit = str(value).strip()
            break

    if orbit is None:
        acquisition = _item_datetime(item)
        orbit = acquisition[:13] if acquisition else item_id

    return platform, orbit_state, orbit or "UNKNOWN"


def _item_geometry(item: dict[str, Any]):
    geometry = item.get("geometry")
    result = None
    if isinstance(geometry, dict):
        try:
            result = shapely_shape(geometry)
        except Exception:
            result = None

    if result is None or result.is_empty:
        raw_bbox = item.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            try:
                result = shapely_box(
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                result = None

    if result is None or result.is_empty:
        return None
    if not result.is_valid:
        try:
            result = result.buffer(0)
        except Exception:
            return None
    return result if not result.is_empty else None


def _target_polygon_and_crs(
    bbox: Sequence[float],
    target_grid: dict[str, Any] | None,
):
    normalized_bbox = _normalize_bbox(bbox)
    grid = (
        normalize_target_grid(target_grid)
        if target_grid is not None
        else build_target_grid(normalized_bbox, resolution_m=300.0)
    )
    target_crs = rasterio.crs.CRS.from_user_input(grid["crs"])
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    target_polygon = shapely_transform(
        transformer.transform,
        shapely_box(*normalized_bbox),
    )
    return grid, target_crs, transformer, target_polygon


def _coverage_percent(
    items: Sequence[dict[str, Any]],
    *,
    target_polygon,
    transformer: Transformer,
) -> float:
    pieces = []
    for item in items:
        geometry = _item_geometry(item)
        if geometry is None:
            continue
        projected = shapely_transform(transformer.transform, geometry)
        intersection = projected.intersection(target_polygon)
        if not intersection.is_empty:
            pieces.append(intersection)

    if not pieces or target_polygon.area <= 0:
        return 0.0

    covered = unary_union(pieces).intersection(target_polygon)
    return max(
        0.0,
        min(100.0, 100.0 * float(covered.area) / float(target_polygon.area)),
    )


def _find_olci_cloud_support_objects(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    bucket = get_cdse_bucket_name()
    quality: dict[str, Any] | None = None
    geolocation: dict[str, Any] | None = None

    for prefix in find_product_prefixes_for_item(item):
        for obj in list_s3_objects_under_prefix(bucket=bucket, prefix=prefix):
            filename = Path(str(obj.get("key") or "")).name.lower()
            if filename == "qualityflags.nc":
                quality = obj
            elif filename == "geo_coordinates.nc":
                geolocation = obj
        if quality is not None and geolocation is not None:
            break

    if quality is None or geolocation is None:
        missing = []
        if quality is None:
            missing.append("qualityFlags.nc")
        if geolocation is None:
            missing.append("geo_coordinates.nc")
        raise Sentinel3SelectionError(
            "Could not locate OLCI cloud-screening support file(s): "
            + ", ".join(missing)
            + f" for item {item.get('id')}"
        )

    return quality, geolocation


def _find_lat_lon_variables(dataset: netCDF4.Dataset) -> tuple[str, str]:
    names = list(dataset.variables)
    lat_candidates = [name for name in names if name.lower() in {"latitude", "lat"} or "latitude" in name.lower()]
    lon_candidates = [name for name in names if name.lower() in {"longitude", "lon"} or "longitude" in name.lower()]
    if not lat_candidates or not lon_candidates:
        raise Sentinel3SelectionError("Could not find latitude/longitude variables in geo_coordinates.nc")
    return lat_candidates[0], lon_candidates[0]


def _quality_flag_mask(variable: netCDF4.Variable, meaning: str, fallback: int) -> int:
    wanted = meaning.strip().lower()
    try:
        raw_meanings = str(variable.getncattr("flag_meanings"))
        meanings = [token.strip().lower() for token in raw_meanings.split() if token.strip()]
        masks = np.asarray(variable.getncattr("flag_masks")).reshape(-1)
        for index, token in enumerate(meanings):
            if token == wanted and index < masks.size:
                return int(masks[index])
    except Exception:
        pass
    return int(fallback)


def _coarse_candidate_window(
    latitude_var: netCDF4.Variable,
    longitude_var: netCDF4.Variable,
    bbox: Sequence[float],
) -> tuple[slice, slice]:
    rows, columns = latitude_var.shape
    if longitude_var.shape != latitude_var.shape or len(latitude_var.shape) != 2:
        raise Sentinel3SelectionError(
            f"Unexpected OLCI geolocation shape: lat={latitude_var.shape}, lon={longitude_var.shape}"
        )

    # Roughly 4-10 km between samples for normal OLCI FR products. The padded
    # geographic search avoids missing a very small AOI between coarse samples.
    step = max(1, int(max(rows, columns) / 384))
    coarse_lat = np.ma.filled(latitude_var[::step, ::step], np.nan).astype(np.float64)
    coarse_lon = np.ma.filled(longitude_var[::step, ::step], np.nan).astype(np.float64)

    min_lon, min_lat, max_lon, max_lat = [float(value) for value in bbox]
    pad_degrees = max(0.15, step * 0.0035)
    coarse_valid = np.isfinite(coarse_lat) & np.isfinite(coarse_lon)
    coarse_inside = (
        coarse_valid
        & (coarse_lon >= min_lon - pad_degrees)
        & (coarse_lon <= max_lon + pad_degrees)
        & (coarse_lat >= min_lat - pad_degrees)
        & (coarse_lat <= max_lat + pad_degrees)
    )

    if not np.any(coarse_inside):
        # Robust fallback: full swath. This is slower but avoids a false no-overlap.
        return slice(0, rows), slice(0, columns)

    coarse_rows, coarse_cols = np.where(coarse_inside)
    margin = 3 * step
    row_min = max(0, int(coarse_rows.min()) * step - margin)
    row_max = min(rows, (int(coarse_rows.max()) + 1) * step + margin)
    col_min = max(0, int(coarse_cols.min()) * step - margin)
    col_max = min(columns, (int(coarse_cols.max()) + 1) * step + margin)
    return slice(row_min, row_max), slice(col_min, col_max)


def evaluate_olci_item_cloud(
    item: dict[str, Any],
    bbox: Sequence[float],
) -> dict[str, Any]:
    """Measure preliminary OLCI L1 bright/cloud pixels only inside the AOI.

    ``qualityFlags.nc`` and ``geo_coordinates.nc`` are downloaded into a
    TemporaryDirectory and are never retained in the user's dataset.
    """
    normalized_bbox = _normalize_bbox(bbox)
    quality_obj, geolocation_obj = _find_olci_cloud_support_objects(item)
    bucket = get_cdse_bucket_name()

    with tempfile.TemporaryDirectory(prefix="olci_cloud_eval_") as temp_dir:
        temp_root = Path(temp_dir)
        quality_path = temp_root / "qualityFlags.nc"
        geolocation_path = temp_root / "geo_coordinates.nc"

        for obj, path in ((quality_obj, quality_path), (geolocation_obj, geolocation_path)):
            result = download_s3_object(
                bucket=bucket,
                key=str(obj["key"]),
                output_path=path,
                overwrite=True,
                total_size=int(obj.get("size_bytes") or 0) or None,
                verbose=False,
            )
            actual = Path(str(result.get("output_path") or path))
            if not actual.is_file():
                raise Sentinel3SelectionError(f"Temporary cloud file was not downloaded: {path.name}")

        with netCDF4.Dataset(geolocation_path, "r") as geo_ds, netCDF4.Dataset(quality_path, "r") as quality_ds:
            geo_ds.set_auto_maskandscale(True)
            lat_name, lon_name = _find_lat_lon_variables(geo_ds)
            latitude_var = geo_ds.variables[lat_name]
            longitude_var = geo_ds.variables[lon_name]

            if "quality_flags" not in quality_ds.variables:
                raise Sentinel3SelectionError("qualityFlags.nc does not contain quality_flags")
            quality_var = quality_ds.variables["quality_flags"]

            if quality_var.shape != latitude_var.shape:
                raise Sentinel3SelectionError(
                    "quality_flags/geolocation shape mismatch: "
                    f"flags={quality_var.shape}, geo={latitude_var.shape}"
                )

            row_slice, col_slice = _coarse_candidate_window(
                latitude_var,
                longitude_var,
                normalized_bbox,
            )
            latitude = np.ma.filled(latitude_var[row_slice, col_slice], np.nan).astype(np.float64)
            longitude = np.ma.filled(longitude_var[row_slice, col_slice], np.nan).astype(np.float64)
            flags = np.ma.filled(quality_var[row_slice, col_slice], 0).astype(np.uint32)

            min_lon, min_lat, max_lon, max_lat = normalized_bbox
            inside = (
                np.isfinite(latitude)
                & np.isfinite(longitude)
                & (longitude >= min_lon)
                & (longitude <= max_lon)
                & (latitude >= min_lat)
                & (latitude <= max_lat)
            )
            if not np.any(inside):
                return {
                    "aoi_cloud_fraction": None,
                    "aoi_valid_cloud_pixels": 0,
                    "aoi_cloud_pixels": 0,
                    "cloud_evaluation_source": "OLCI L1 qualityFlags.nc bright flag",
                    "cloud_evaluation_error": "No OLCI geolocated pixels fell inside the requested bbox.",
                }

            bright_mask = _quality_flag_mask(
                quality_var,
                "bright",
                OLCI_PRELIMINARY_CLOUD_FALLBACK_MASK,
            )
            invalid_mask = _quality_flag_mask(
                quality_var,
                "invalid",
                OLCI_INVALID_FALLBACK_MASK,
            )

            valid = inside & ((flags & np.uint32(invalid_mask)) == 0)
            valid_count = int(valid.sum())
            if valid_count <= 0:
                return {
                    "aoi_cloud_fraction": None,
                    "aoi_valid_cloud_pixels": 0,
                    "aoi_cloud_pixels": 0,
                    "cloud_evaluation_source": "OLCI L1 qualityFlags.nc bright flag",
                    "cloud_evaluation_error": "No valid OLCI pixels remained after the invalid flag was excluded.",
                }

            cloudy = valid & ((flags & np.uint32(bright_mask)) != 0)
            cloud_count = int(cloudy.sum())
            cloud_fraction = 100.0 * float(cloud_count) / float(valid_count)

            return {
                "aoi_cloud_fraction": cloud_fraction,
                "clear_aoi_percent": 100.0 - cloud_fraction,
                "aoi_valid_cloud_pixels": valid_count,
                "aoi_cloud_pixels": cloud_count,
                "bright_flag_mask": int(bright_mask),
                "invalid_flag_mask": int(invalid_mask),
                "cloud_evaluation_source": "OLCI L1 qualityFlags.nc bright flag",
            }


def _weighted_cloud(rows: Sequence[dict[str, Any]]) -> float | None:
    weighted_sum = 0.0
    weight_sum = 0.0
    for row in rows:
        value = row.get("aoi_cloud_fraction")
        if not isinstance(value, (int, float)):
            continue
        weight = float(row.get("aoi_valid_cloud_pixels") or 0)
        if weight <= 0:
            weight = max(float(row.get("individual_coverage_percent") or 0.0), 1e-9)
        weighted_sum += float(value) * weight
        weight_sum += weight
    return weighted_sum / weight_sum if weight_sum > 0 else None


def _combination_record(
    items: Sequence[dict[str, Any]],
    *,
    target_polygon,
    transformer: Transformer,
    coverage_target: float,
    max_cloud_cover: float | None,
) -> dict[str, Any]:
    coverage = _coverage_percent(items, target_polygon=target_polygon, transformer=transformer)
    cloud_values = [
        float(item["aoi_cloud_fraction"])
        for item in items
        if isinstance(item.get("aoi_cloud_fraction"), (int, float))
    ]
    all_cloud_measured = len(cloud_values) == len(items) and bool(items)
    all_pass = (
        True
        if max_cloud_cover is None
        else all_cloud_measured and all(value <= float(max_cloud_cover) for value in cloud_values)
    )
    return {
        "items": list(items),
        "coverage_percent": coverage,
        "coverage_target_met": coverage + 1e-9 >= float(coverage_target),
        "all_cloud_measured": all_cloud_measured,
        "all_items_pass_cloud_threshold": all_pass,
        "weighted_cloud_fraction": _weighted_cloud(items),
        "max_item_cloud_fraction": max(cloud_values) if cloud_values else None,
    }


def _choose_minimum_olci_scene_set(
    evaluated_items: Sequence[dict[str, Any]],
    *,
    target_polygon,
    transformer: Transformer,
    coverage_target: float,
    max_cloud_cover: float | None,
    exact_combination_limit: int = DEFAULT_EXACT_COMBINATION_LIMIT,
) -> dict[str, Any]:
    candidates = [
        item
        for item in evaluated_items
        if float(item.get("individual_coverage_percent") or 0.0) > 0.0
    ]
    if not candidates:
        return {
            "items": [],
            "coverage_percent": 0.0,
            "coverage_target_met": False,
            "all_items_pass_cloud_threshold": False,
            "weighted_cloud_fraction": None,
            "max_item_cloud_fraction": None,
            "selection_algorithm": "none",
            "combination_count_evaluated": 0,
        }

    candidates = sorted(candidates, key=lambda item: str(item.get("id") or ""))
    evaluated_count = 0
    best_unmet: dict[str, Any] | None = None

    def sort_key(record: dict[str, Any]) -> tuple[Any, ...]:
        max_cloud = record.get("max_item_cloud_fraction")
        mean_cloud = record.get("weighted_cloud_fraction")
        return (
            0 if record.get("all_items_pass_cloud_threshold") else 1,
            0 if record.get("all_cloud_measured") else 1,
            float(max_cloud) if isinstance(max_cloud, (int, float)) else 1e9,
            float(mean_cloud) if isinstance(mean_cloud, (int, float)) else 1e9,
            -float(record.get("coverage_percent") or 0.0),
            tuple(str(item.get("id") or "") for item in record["items"]),
        )

    if len(candidates) <= int(exact_combination_limit):
        for subset_size in range(1, len(candidates) + 1):
            qualifying: list[dict[str, Any]] = []
            for subset in combinations(candidates, subset_size):
                evaluated_count += 1
                record = _combination_record(
                    subset,
                    target_polygon=target_polygon,
                    transformer=transformer,
                    coverage_target=coverage_target,
                    max_cloud_cover=max_cloud_cover,
                )
                if best_unmet is None or (
                    record["coverage_percent"], -sort_key(record)[0]
                ) > (
                    best_unmet["coverage_percent"], -sort_key(best_unmet)[0]
                ):
                    best_unmet = record
                if record["coverage_target_met"]:
                    qualifying.append(record)
            if qualifying:
                selected = min(qualifying, key=sort_key)
                selected["selection_algorithm"] = "exact_minimum_set"
                selected["combination_count_evaluated"] = evaluated_count
                return selected
    else:
        remaining = list(candidates)
        selected_items: list[dict[str, Any]] = []
        current_coverage = 0.0
        while remaining:
            options: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
            for item in remaining:
                evaluated_count += 1
                record = _combination_record(
                    [*selected_items, item],
                    target_polygon=target_polygon,
                    transformer=transformer,
                    coverage_target=coverage_target,
                    max_cloud_cover=max_cloud_cover,
                )
                options.append((record["coverage_percent"] - current_coverage, record, item))
            options.sort(key=lambda row: (-row[0], sort_key(row[1])))
            gain, record, chosen = options[0]
            if gain <= 1e-9:
                break
            selected_items.append(chosen)
            remaining.remove(chosen)
            current_coverage = float(record["coverage_percent"])
            if record["coverage_target_met"]:
                record["selection_algorithm"] = "greedy_large_candidate_fallback"
                record["combination_count_evaluated"] = evaluated_count
                return record

    fallback = best_unmet or _combination_record(
        candidates,
        target_polygon=target_polygon,
        transformer=transformer,
        coverage_target=coverage_target,
        max_cloud_cover=max_cloud_cover,
    )
    fallback["selection_algorithm"] = "all_scenes_target_unreachable"
    fallback["combination_count_evaluated"] = evaluated_count
    return fallback


def select_olci_l1_for_date(
    bbox: Sequence[float],
    date: str | date_type,
    *,
    coverage_target: float = 98.0,
    max_cloud_cover: float | None = 20.0,
    target_grid: dict[str, Any] | None = None,
    limit: int = 100,
    verbose: bool = False,
    evaluate_cloud: bool = True,
) -> dict[str, Any]:
    """Select one internally consistent OLCI acquisition pass for a date.

    Separate Sentinel-3A/Sentinel-3B or different-orbit passes are never mixed
    merely because they share a calendar date. Within one pass, the minimum
    number of adjacent OLCI scene segments required to cover the AOI is chosen.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_date = _normalize_date(date)
    target_pct = float(coverage_target)
    if not 0.0 < target_pct <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    grid, _, transformer, target_polygon = _target_polygon_and_crs(normalized_bbox, target_grid)
    items = search_stac_items(
        bbox=normalized_bbox,
        start_date=normalized_date,
        end_date=normalized_date,
        collections=[OLCI_L1_NTC_COLLECTION],
        limit=int(limit),
        verbose=verbose,
    )
    if not items:
        raise FileNotFoundError(f"No OLCI L1 EFR NTC items were found on {normalized_date}.")

    pass_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in items:
        if _coverage_percent([item], target_polygon=target_polygon, transformer=transformer) <= 0.0:
            continue
        pass_groups.setdefault(_olci_pass_key(item), []).append(item)

    if not pass_groups:
        raise FileNotFoundError(
            f"OLCI items existed on {normalized_date}, but none intersected the requested AOI."
        )

    pass_evaluations: list[dict[str, Any]] = []
    all_candidate_rows: list[dict[str, Any]] = []

    for pass_key, pass_items in sorted(pass_groups.items(), key=lambda row: str(row[0])):
        evaluated_items: list[dict[str, Any]] = []
        for item in pass_items:
            row = dict(item)
            row["individual_coverage_percent"] = _coverage_percent(
                [item], target_polygon=target_polygon, transformer=transformer
            )
            if evaluate_cloud:
                try:
                    row.update(evaluate_olci_item_cloud(item, normalized_bbox))
                except Exception as exc:
                    row.update(
                        {
                            "aoi_cloud_fraction": None,
                            "clear_aoi_percent": None,
                            "aoi_valid_cloud_pixels": 0,
                            "aoi_cloud_pixels": 0,
                            "cloud_evaluation_source": "unavailable",
                            "cloud_evaluation_error": str(exc),
                        }
                    )
            evaluated_items.append(row)

        chosen = _choose_minimum_olci_scene_set(
            evaluated_items,
            target_polygon=target_polygon,
            transformer=transformer,
            coverage_target=target_pct,
            max_cloud_cover=max_cloud_cover,
        )
        selected_ids = {str(item.get("id") or "") for item in chosen["items"]}
        for row in evaluated_items:
            compact = {
                "item_id": str(row.get("id") or ""),
                "pass": {
                    "platform": pass_key[0],
                    "orbit_state": pass_key[1],
                    "orbit": pass_key[2],
                },
                "individual_coverage_percent": float(row.get("individual_coverage_percent") or 0.0),
                "aoi_cloud_fraction": row.get("aoi_cloud_fraction"),
                "clear_aoi_percent": row.get("clear_aoi_percent"),
                "cloud_evaluation_source": row.get("cloud_evaluation_source"),
                "cloud_evaluation_error": row.get("cloud_evaluation_error"),
                "selected": str(row.get("id") or "") in selected_ids,
            }
            all_candidate_rows.append(compact)

        pass_evaluations.append(
            {
                **chosen,
                "pass_key": pass_key,
                "candidate_scene_count": len(evaluated_items),
            }
        )

    qualifying = [row for row in pass_evaluations if row["coverage_target_met"] and row["items"]]
    pool = qualifying or pass_evaluations

    def pass_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        max_cloud = row.get("max_item_cloud_fraction")
        mean_cloud = row.get("weighted_cloud_fraction")
        return (
            0 if row.get("all_items_pass_cloud_threshold") else 1,
            0 if row.get("all_cloud_measured") else 1,
            len(row.get("items") or []),
            float(max_cloud) if isinstance(max_cloud, (int, float)) else 1e9,
            float(mean_cloud) if isinstance(mean_cloud, (int, float)) else 1e9,
            -float(row.get("coverage_percent") or 0.0),
            str(row.get("pass_key")),
        )

    selected_pass = min(pool, key=pass_sort_key) if qualifying else max(
        pool,
        key=lambda row: (float(row.get("coverage_percent") or 0.0), -len(row.get("items") or [])),
    )
    selected_items = selected_pass.get("items") or []
    selected_ids = [str(item.get("id") or "") for item in selected_items if item.get("id")]
    selected_id_set = set(selected_ids)
    for row in all_candidate_rows:
        row["selected"] = row["item_id"] in selected_id_set

    pass_key = selected_pass.get("pass_key")
    result = {
        "date": normalized_date,
        "coverage_target_percent": target_pct,
        "coverage_percent": float(selected_pass.get("coverage_percent") or 0.0),
        "coverage_target_met": bool(selected_pass.get("coverage_target_met")),
        "selected_scene_count": len(selected_ids),
        "selected_item_ids": selected_ids,
        "all_selected_scenes_pass_cloud_threshold": bool(selected_pass.get("all_items_pass_cloud_threshold")),
        "weighted_cloud_fraction": selected_pass.get("weighted_cloud_fraction"),
        "max_selected_scene_cloud_fraction": selected_pass.get("max_item_cloud_fraction"),
        "selection_algorithm": selected_pass.get("selection_algorithm"),
        "combination_count_evaluated": int(selected_pass.get("combination_count_evaluated", 0)),
        "candidate_pass_count": len(pass_evaluations),
        "selected_pass": {
            "platform": pass_key[0] if pass_key else None,
            "orbit_state": pass_key[1] if pass_key else None,
            "orbit": pass_key[2] if pass_key else None,
        },
        "target_grid_fingerprint": target_grid_fingerprint(grid),
        "candidates": all_candidate_rows,
    }

    if verbose:
        print(
            f"  OLCI {normalized_date}: {result['coverage_percent']:.2f}% AOI union coverage, "
            f"{len(selected_ids)} scene(s), pass="
            f"{result['selected_pass']['platform']}/{result['selected_pass']['orbit']}, "
            f"weighted bright/cloud="
            f"{result['weighted_cloud_fraction'] if result['weighted_cloud_fraction'] is not None else 'unknown'}"
        )
        for candidate in all_candidate_rows:
            marker = "*" if candidate["selected"] else " "
            cloud = candidate["aoi_cloud_fraction"]
            cloud_text = f"{cloud:.2f}%" if isinstance(cloud, (int, float)) else "unknown"
            print(
                f"   {marker} {candidate['item_id']} | coverage "
                f"{candidate['individual_coverage_percent']:.2f}% | bright/cloud {cloud_text}"
            )

    return result


def select_closest_cloud_aware_olci_l1(
    bbox: Sequence[float],
    target_date: str | date_type,
    *,
    search_days: int = 5,
    coverage_target: float = 98.0,
    max_cloud_cover: float | None = 20.0,
    cloud_detail_candidates: int = 5,
    target_grid: dict[str, Any] | None = None,
    limit: int = 100,
    verbose: bool = False,
    evaluate_cloud: bool = True,
) -> dict[str, Any]:
    """Choose the closest OLCI L1 date with enough union coverage and low AOI cloud.

    Temporal ties prefer the pre-target acquisition, mirroring the paired S1
    workflow. Only the closest ``cloud_detail_candidates`` dates are subjected
    to temporary qualityFlags.nc downloads.
    """
    normalized_bbox = _normalize_bbox(bbox)
    normalized_target = _normalize_date(target_date)
    target = date_type.fromisoformat(normalized_target)
    radius = int(search_days)
    if radius < 0:
        raise ValueError("search_days must be >= 0.")
    detail_limit = max(1, int(cloud_detail_candidates))

    start = (target - timedelta(days=radius)).isoformat()
    end = (target + timedelta(days=radius)).isoformat()
    raw_items = search_stac_items(
        bbox=normalized_bbox,
        start_date=start,
        end_date=end,
        collections=[OLCI_L1_NTC_COLLECTION],
        limit=int(limit),
        verbose=verbose,
    )
    if not raw_items:
        raise FileNotFoundError(
            f"No OLCI L1 EFR NTC items were found within +/-{radius} days of {normalized_target}."
        )

    by_date: dict[str, list[dict[str, Any]]] = {}
    for item in raw_items:
        value = _item_datetime(item)[:10]
        try:
            date_type.fromisoformat(value)
        except ValueError:
            continue
        by_date.setdefault(value, []).append(item)

    def date_key(value: str) -> tuple[int, int, str]:
        candidate = date_type.fromisoformat(value)
        delta = (candidate - target).days
        return abs(delta), 0 if delta <= 0 else 1, value

    ordered_dates = sorted(by_date, key=date_key)[:detail_limit]
    diagnostics: list[dict[str, Any]] = []
    for candidate_date in ordered_dates:
        # select_olci_l1_for_date performs its own STAC call. Reusing by_date
        # would save one query but duplicate the selection code. The extra
        # catalogue request is small compared with the temporary NetCDF reads.
        selection = select_olci_l1_for_date(
            normalized_bbox,
            candidate_date,
            coverage_target=coverage_target,
            max_cloud_cover=max_cloud_cover,
            target_grid=target_grid,
            limit=limit,
            verbose=verbose,
            evaluate_cloud=bool(evaluate_cloud),
        )
        delta = (date_type.fromisoformat(candidate_date) - target).days
        selection["delta_days"] = delta
        diagnostics.append(selection)

        if (
            selection["coverage_target_met"]
            and selection["selected_item_ids"]
            and (
                max_cloud_cover is None
                or selection["all_selected_scenes_pass_cloud_threshold"]
            )
        ):
            return {
                "target_date": normalized_target,
                "selected_date": candidate_date,
                "delta_days": delta,
                "selected_item_ids": selection["selected_item_ids"],
                "coverage_target_percent": float(coverage_target),
                "coverage_percent": selection["coverage_percent"],
                "selected_scene_count": selection["selected_scene_count"],
                "weighted_cloud_fraction": selection["weighted_cloud_fraction"],
                "max_selected_scene_cloud_fraction": selection["max_selected_scene_cloud_fraction"],
                "all_selected_scenes_pass_cloud_threshold": selection["all_selected_scenes_pass_cloud_threshold"],
                "max_cloud_cover_percent": max_cloud_cover,
                "selection_reason": "closest date whose minimum scene set reaches the AOI union-coverage target and passes the OLCI L1 bright/cloud threshold",
                "candidates_checked": diagnostics,
            }

    coverage_qualified = [
        row
        for row in diagnostics
        if row.get("coverage_target_met") and row.get("selected_item_ids")
    ]
    if coverage_qualified:
        measured = [
            row
            for row in coverage_qualified
            if isinstance(row.get("max_selected_scene_cloud_fraction"), (int, float))
        ]
        if measured:
            selected = min(
                measured,
                key=lambda row: (
                    float(row["max_selected_scene_cloud_fraction"]),
                    float(row.get("weighted_cloud_fraction") or 1e9),
                    abs(int(row["delta_days"])),
                    0 if int(row["delta_days"]) <= 0 else 1,
                ),
            )
            reason = "no checked date passed the requested cloud threshold; selected the least-cloudy coverage-qualified OLCI date"
        else:
            selected = min(
                coverage_qualified,
                key=lambda row: (
                    abs(int(row["delta_days"])),
                    0 if int(row["delta_days"]) <= 0 else 1,
                ),
            )
            reason = "cloud evaluation was unavailable; selected the closest coverage-qualified OLCI date"

        return {
            "target_date": normalized_target,
            "selected_date": selected["date"],
            "delta_days": int(selected["delta_days"]),
            "selected_item_ids": selected["selected_item_ids"],
            "coverage_target_percent": float(coverage_target),
            "coverage_percent": selected["coverage_percent"],
            "selected_scene_count": selected["selected_scene_count"],
            "weighted_cloud_fraction": selected.get("weighted_cloud_fraction"),
            "max_selected_scene_cloud_fraction": selected.get("max_selected_scene_cloud_fraction"),
            "all_selected_scenes_pass_cloud_threshold": selected.get("all_selected_scenes_pass_cloud_threshold", False),
            "max_cloud_cover_percent": max_cloud_cover,
            "selection_reason": reason,
            "candidates_checked": diagnostics,
        }

    best = max(diagnostics, key=lambda row: float(row.get("coverage_percent") or 0.0), default=None)
    best_text = (
        f" Best checked date reached {float(best['coverage_percent']):.2f}% on {best['date']}."
        if best is not None
        else ""
    )
    raise FileNotFoundError(
        f"No OLCI L1 EFR NTC date within +/-{radius} days of {normalized_target} "
        f"reached {float(coverage_target):.2f}% AOI union coverage.{best_text}"
    )
