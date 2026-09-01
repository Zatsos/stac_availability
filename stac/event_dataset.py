from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from datetime import date as date_type
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from pyproj import CRS, Transformer
from shapely.geometry import box as shapely_box, shape as shapely_shape
from shapely.ops import transform as shapely_transform, unary_union

from stac.client import search_stac_items
from stac.config import (
    SENTINEL_2_CLOUD_PROBABILITY_TOKEN,
    SENTINEL_2_COMBINED_L2A_ASSETS,
)
from stac.notebook_api import get_s1_for_s2, get_s2, search_available_dates
from stac.s3_client import get_cdse_bucket_name
from stac.s3_downloader import (
    download_s3_object,
    find_product_prefixes_for_item,
    list_s3_objects_under_prefix,
)
from stac.service import estimate_stac_item_download_sizes
from stac.sentinel2_packager import (
    build_target_grid,
    normalize_target_grid,
    target_grid_fingerprint,
    target_grid_to_jsonable,
    target_grids_equal,
)


BBox = Sequence[float]
DateValue = str | date_type

DEFAULT_CURRENT_START = "2026-08-01"
DEFAULT_CURRENT_END = "2026-08-14"
DEFAULT_MAX_CLOUD_COVER = 20.0
DEFAULT_CLOUD_PROBABILITY_THRESHOLD = 40.0
DEFAULT_CLOUD_DETAIL_CANDIDATES = 5
DEFAULT_EXCELLENT_AOI_COVERAGE = 98.0
DEFAULT_PREFERRED_AOI_COVERAGE = 95.0
DEFAULT_MINIMUM_AOI_COVERAGE = 80.0
DEFAULT_AOI_EDGE_BUFFER_METERS = 500.0
DEFAULT_MULTI_TILE_COVERAGE_TARGET = 98.0
DEFAULT_EXACT_TILE_COMBINATION_LIMIT = 14
DEFAULT_TARGET_RESOLUTION_M = 10.0
REFERENCE_GRID_FILENAME = "reference_grid.json"


class EventDatasetError(RuntimeError):
    """Raised when an EMSR/AOI event dataset cannot be planned or built."""


def _normalize_date(value: DateValue) -> date_type:
    if isinstance(value, date_type):
        return value

    try:
        return date_type.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise EventDatasetError(
            f"Invalid date {value!r}; expected YYYY-MM-DD."
        ) from exc


def _normalize_bbox(value: BBox) -> list[float]:
    try:
        bbox = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise EventDatasetError(
            "Event bbox must contain four numeric values."
        ) from exc

    if len(bbox) != 4:
        raise EventDatasetError(
            "Event bbox must be [min_lon, min_lat, max_lon, max_lat]."
        )

    min_lon, min_lat, max_lon, max_lat = bbox

    if min_lon >= max_lon or min_lat >= max_lat:
        raise EventDatasetError(f"Invalid bbox order: {bbox}")

    return bbox


def _sanitize_token(value: str, fallback: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    return token.upper() if token else fallback


def _sanitize_event_code(value: str) -> str:
    return _sanitize_token(value, "UNKNOWN_EVENT")


def _sanitize_aoi_code(value: str | None) -> str:
    return _sanitize_token(value or "AOI01", "AOI01")


def _event_code_sort_key(value: str) -> tuple[int, str]:
    normalized = _sanitize_event_code(value)
    match = re.search(r"(\d+)", normalized)
    return (int(match.group(1)) if match else 10**9, normalized)


def _aoi_code_sort_key(value: str) -> tuple[int, str]:
    normalized = _sanitize_aoi_code(value)
    match = re.search(r"(\d+)", normalized)
    return (int(match.group(1)) if match else 10**9, normalized)


def resolve_event_json(event_path: str | Path) -> Path:
    """Resolve a direct JSON path or a folder containing one bbox JSON."""
    path = Path(event_path).expanduser()

    if path.is_file():
        if path.suffix.lower() != ".json":
            raise EventDatasetError(f"Expected a JSON event file, got: {path}")
        return path.resolve()

    if not path.is_dir():
        raise FileNotFoundError(f"Event/AOI path does not exist: {path}")

    bbox_json = path / "bbox.json"
    if bbox_json.is_file():
        return bbox_json.resolve()

    json_files = sorted(path.glob("*.json"))
    if len(json_files) == 1:
        return json_files[0].resolve()

    if not json_files:
        raise EventDatasetError(f"No JSON file was found inside: {path}")

    raise EventDatasetError(
        "More than one JSON file exists in the supplied folder. "
        "Pass the desired bbox JSON explicitly.\n  - "
        + "\n  - ".join(str(item) for item in json_files)
    )


def load_emsr_event(event_path: str | Path) -> dict[str, Any]:
    """Load one EMSR AOI bbox JSON."""
    json_path = resolve_event_json(event_path)

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EventDatasetError(f"Invalid JSON in {json_path}: {exc}") from exc

    event = payload.get("event")
    spatial = payload.get("spatial")
    aoi = payload.get("aoi")

    if not isinstance(event, dict):
        raise EventDatasetError("Missing JSON object: event")
    if not isinstance(spatial, dict):
        raise EventDatasetError("Missing JSON object: spatial")
    if not isinstance(aoi, dict):
        aoi = {}

    raw_code = event.get("code")
    raw_event_time = event.get("event_time")
    raw_bbox = spatial.get("bbox")

    if not raw_code:
        raise EventDatasetError("Missing event.code in EMSR JSON.")
    if not raw_event_time:
        raise EventDatasetError("Missing event.event_time in EMSR JSON.")
    if raw_bbox is None:
        raise EventDatasetError("Missing spatial.bbox in EMSR JSON.")

    try:
        event_datetime = datetime.fromisoformat(str(raw_event_time))
    except ValueError as exc:
        raise EventDatasetError(
            f"Invalid event.event_time: {raw_event_time!r}"
        ) from exc

    path_aoi = json_path.parent.name if json_path.parent.name.upper().startswith("AOI") else None
    aoi_code = _sanitize_aoi_code(str(aoi.get("code") or path_aoi or "AOI01"))

    return {
        "source_json": json_path,
        "event_code": _sanitize_event_code(str(raw_code)),
        "event_name": str(event.get("name") or ""),
        "category": str(event.get("category") or ""),
        "subcategory": str(event.get("subcategory") or ""),
        "event_time": event_datetime.isoformat(),
        "event_date": event_datetime.date(),
        "aoi_code": aoi_code,
        "aoi_name": str(aoi.get("name") or aoi_code),
        "bbox": _normalize_bbox(raw_bbox),
        "payload": payload,
    }


def _search_combined_dates(
    bbox: list[float],
    start_date: date_type,
    end_date: date_type,
) -> list[date_type]:
    if start_date > end_date:
        return []

    result = search_available_dates(
        bbox,
        start_date.isoformat(),
        end_date.isoformat(),
        mission="S2",
        product="COMBINED",
        assets=None,
    )

    dates: list[date_type] = []
    for value in result:
        try:
            dates.append(date_type.fromisoformat(str(value)))
        except ValueError:
            continue

    return sorted(set(dates))


def _extract_item_date(item: dict[str, Any]) -> date_type | None:
    properties = item.get("properties")
    if not isinstance(properties, dict):
        return None

    for key in ("datetime", "start_datetime", "end_datetime"):
        raw_value = properties.get(key)
        if not raw_value:
            continue
        try:
            return datetime.fromisoformat(
                str(raw_value).replace("Z", "+00:00")
            ).date()
        except ValueError:
            continue
    return None


def _extract_cloud_cover(item: dict[str, Any]) -> float | None:
    properties = item.get("properties")
    if not isinstance(properties, dict):
        return None

    for key in ("eo:cloud_cover", "cloudCover", "cloud_cover", "s2:cloud_cover"):
        value = properties.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _date_preference_key(
    candidate_date: date_type,
    target: date_type,
    *,
    prefer: str,
) -> tuple[int, int]:
    mode = str(prefer).strip().lower()
    if mode == "latest":
        return (-candidate_date.toordinal(), 0)
    if mode == "earliest":
        return (candidate_date.toordinal(), 0)
    if mode != "nearest":
        raise ValueError("prefer must be 'nearest', 'latest', or 'earliest'.")
    return (abs((candidate_date - target).days), candidate_date.toordinal())


def _search_combined_candidates(
    bbox: list[float],
    start_date: date_type,
    end_date: date_type,
) -> list[dict[str, Any]]:
    dates = _search_combined_dates(bbox, start_date, end_date)
    allowed_dates = set(dates)

    items = search_stac_items(
        bbox=bbox,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        collections=["sentinel-2-l2a"],
        limit=100,
        verbose=False,
    )

    grouped: dict[date_type, list[dict[str, Any]]] = {}
    for item in items:
        item_date = _extract_item_date(item)
        if item_date is None or item_date not in allowed_dates:
            continue
        grouped.setdefault(item_date, []).append(item)

    candidates: list[dict[str, Any]] = []
    for candidate_date in dates:
        date_items = grouped.get(candidate_date, [])
        clouds = [
            value
            for item in date_items
            if (value := _extract_cloud_cover(item)) is not None
        ]
        candidates.append(
            {
                "date": candidate_date,
                "items": date_items,
                "item_count": len(date_items),
                "stac_mean_cloud_cover": (
                    sum(clouds) / len(clouds) if clouds else None
                ),
                "stac_min_cloud_cover": min(clouds) if clouds else None,
                "stac_max_cloud_cover": max(clouds) if clouds else None,
            }
        )

    return candidates


def _shortlist_candidates(
    candidates: Sequence[dict[str, Any]],
    bbox: list[float],
    target: date_type,
    *,
    prefer: str,
    detail_limit: int,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> list[dict[str, Any]]:
    candidate_list = [dict(row) for row in candidates]

    # Geometry is much cheaper than downloading cloud masks. For each date,
    # measure BOTH the best single granule and the UNION of every intersecting
    # granule. The union metric is essential for large AOIs: a date composed of
    # two 55%-coverage tiles must not be ranked below a date with one 80% tile.
    for row in candidate_list:
        coverage_metrics = [
            _item_aoi_coverage_metrics(
                item,
                bbox,
                excellent_aoi_coverage=excellent_aoi_coverage,
                preferred_aoi_coverage=preferred_aoi_coverage,
                minimum_aoi_coverage=minimum_aoi_coverage,
                aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            )
            for item in row.get("items", [])
        ]
        measured = [
            metric for metric in coverage_metrics
            if isinstance(metric.get("aoi_coverage_percent"), (int, float))
        ]
        if measured:
            best = max(
                measured,
                key=lambda metric: (
                    int(metric.get("coverage_tier_rank", -1)),
                    float(metric.get("aoi_coverage_percent") or 0.0),
                    float(metric.get("buffered_aoi_coverage_percent") or 0.0),
                ),
            )
            row["max_item_aoi_coverage_percent"] = best.get("aoi_coverage_percent")
            row["max_item_buffered_aoi_coverage_percent"] = best.get("buffered_aoi_coverage_percent")
            row["max_item_coverage_tier_rank"] = best.get("coverage_tier_rank", -1)
        else:
            row["max_item_aoi_coverage_percent"] = None
            row["max_item_buffered_aoi_coverage_percent"] = None
            row["max_item_coverage_tier_rank"] = -1

        union_metrics = _candidate_union_coverage_metrics(
            row.get("items", []),
            bbox,
            excellent_aoi_coverage=excellent_aoi_coverage,
            preferred_aoi_coverage=preferred_aoi_coverage,
            minimum_aoi_coverage=minimum_aoi_coverage,
            aoi_edge_buffer_meters=aoi_edge_buffer_meters,
        )
        row.update(union_metrics)

    if len(candidate_list) <= detail_limit:
        return candidate_list

    temporal_count = max(1, detail_limit // 2)
    coverage_count = 1 if detail_limit >= 3 else 0
    cloud_count = max(0, detail_limit - temporal_count - coverage_count)

    temporal = sorted(
        candidate_list,
        key=lambda row: _date_preference_key(row["date"], target, prefer=prefer),
    )[:temporal_count]

    coverage = sorted(
        candidate_list,
        key=lambda row: (
            -int(row.get("date_union_coverage_tier_rank", -1)),
            -float(row.get("date_aoi_union_coverage_percent") or -1.0),
            -float(row.get("date_buffered_aoi_union_coverage_percent") or -1.0),
            _date_preference_key(row["date"], target, prefer=prefer),
        ),
    )[:coverage_count]

    cloudy = sorted(
        candidate_list,
        key=lambda row: (
            float(row["stac_min_cloud_cover"])
            if row.get("stac_min_cloud_cover") is not None
            else 1e9,
            -int(row.get("date_union_coverage_tier_rank", -1)),
            _date_preference_key(row["date"], target, prefer=prefer),
        ),
    )[:cloud_count]

    selected: dict[date_type, dict[str, Any]] = {}
    for row in [*temporal, *coverage, *cloudy]:
        selected[row["date"]] = row

    if len(selected) < detail_limit:
        for row in sorted(
            candidate_list,
            key=lambda row: (
                -int(row.get("date_union_coverage_tier_rank", -1)),
                -float(row.get("date_aoi_union_coverage_percent") or -1.0),
                _date_preference_key(row["date"], target, prefer=prefer),
            ),
        ):
            selected.setdefault(row["date"], row)
            if len(selected) >= detail_limit:
                break

    return list(selected.values())


def _local_projected_crs(bbox: list[float]) -> CRS:
    """Return a local UTM CRS suitable for AOI area/buffer calculations."""
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0
    zone = int((center_lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if center_lat >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _item_geometry_wgs84(item: dict[str, Any]):
    """Return a valid Shapely geometry for a STAC item when possible."""
    geometry = item.get("geometry")
    geom = None

    if isinstance(geometry, dict):
        try:
            geom = shapely_shape(geometry)
        except Exception:
            geom = None

    if geom is None or geom.is_empty:
        raw_bbox = item.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            try:
                geom = shapely_box(
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                geom = None

    if geom is None or geom.is_empty:
        return None

    if not geom.is_valid:
        try:
            geom = geom.buffer(0)
        except Exception:
            return None

    return None if geom.is_empty else geom


def _coverage_tier(
    coverage_percent: float,
    *,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
) -> tuple[str, int]:
    if coverage_percent >= float(excellent_aoi_coverage):
        return "excellent", 3
    if coverage_percent >= float(preferred_aoi_coverage):
        return "preferred", 2
    if coverage_percent >= float(minimum_aoi_coverage):
        return "partial", 1
    if coverage_percent > 0.0:
        return "poor_fallback", 0
    return "no_intersection", -1


def _item_aoi_coverage_metrics(
    item: dict[str, Any],
    bbox: list[float],
    *,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> dict[str, Any]:
    """Measure real polygon overlap rather than only STAC bbox overlap."""
    item_id = str(item.get("id") or "")
    output: dict[str, Any] = {
        "item": item,
        "item_id": item_id,
        "aoi_coverage_percent": None,
        "buffered_aoi_coverage_percent": None,
        "coverage_tier": "unknown",
        "coverage_tier_rank": -1,
        "geometry_intersects_aoi": False,
    }

    item_geom = _item_geometry_wgs84(item)
    if item_geom is None:
        return output

    aoi_geom = shapely_box(*bbox)
    if not item_geom.intersects(aoi_geom):
        output["coverage_tier"] = "no_intersection"
        return output

    output["geometry_intersects_aoi"] = True

    try:
        local_crs = _local_projected_crs(bbox)
        transformer = Transformer.from_crs(
            "EPSG:4326",
            local_crs,
            always_xy=True,
        )
        project = transformer.transform
        aoi_projected = shapely_transform(project, aoi_geom)
        item_projected = shapely_transform(project, item_geom)

        aoi_area = float(aoi_projected.area)
        if aoi_area <= 0.0:
            return output

        overlap_area = float(aoi_projected.intersection(item_projected).area)
        coverage_percent = max(0.0, min(100.0, 100.0 * overlap_area / aoi_area))

        buffer_m = max(0.0, float(aoi_edge_buffer_meters))
        if buffer_m > 0.0:
            buffered_aoi = aoi_projected.buffer(buffer_m)
            buffered_area = float(buffered_aoi.area)
            buffered_overlap = float(buffered_aoi.intersection(item_projected).area)
            buffered_percent = (
                max(0.0, min(100.0, 100.0 * buffered_overlap / buffered_area))
                if buffered_area > 0.0
                else coverage_percent
            )
        else:
            buffered_percent = coverage_percent

        tier, rank = _coverage_tier(
            coverage_percent,
            excellent_aoi_coverage=excellent_aoi_coverage,
            preferred_aoi_coverage=preferred_aoi_coverage,
            minimum_aoi_coverage=minimum_aoi_coverage,
        )
        output.update(
            {
                "aoi_coverage_percent": coverage_percent,
                "buffered_aoi_coverage_percent": buffered_percent,
                "coverage_tier": tier,
                "coverage_tier_rank": rank,
            }
        )
    except Exception as exc:
        output["coverage_evaluation_error"] = str(exc)

    return output


def _extract_mgrs_tile(item: dict[str, Any] | None) -> str | None:
    if not isinstance(item, dict):
        return None

    properties = item.get("properties")
    if isinstance(properties, dict):
        for key in ("s2:mgrs_tile", "mgrs:tile", "mgrs_tile"):
            value = properties.get(key)
            if value:
                token = str(value).upper().strip()
                if re.fullmatch(r"T?[0-9]{2}[A-Z]{3}", token):
                    return token if token.startswith("T") else f"T{token}"

    match = re.search(r"T[0-9]{2}[A-Z]{3}", str(item.get("id") or "").upper())
    return match.group(0) if match else None


def _estimate_item_sizes(items: Sequence[dict[str, Any]]) -> dict[str, int]:
    if not items:
        return {}
    return estimate_stac_item_download_sizes(
        list(items),
        requested_assets=list(SENTINEL_2_COMBINED_L2A_ASSETS),
        output_dir="output/_cloud_eval_size_probe",
    )


def _find_cloud_probability_object(
    item: dict[str, Any],
) -> dict[str, Any] | None:
    bucket = get_cdse_bucket_name()
    token = SENTINEL_2_CLOUD_PROBABILITY_TOKEN.upper()
    candidates: list[dict[str, Any]] = []

    for prefix in find_product_prefixes_for_item(item):
        for obj in list_s3_objects_under_prefix(bucket=bucket, prefix=prefix):
            key = str(obj.get("key") or "")
            filename = Path(key).name.upper()
            if token not in filename:
                continue
            if not key.lower().endswith((".jp2", ".tif", ".tiff")):
                continue
            candidates.append(obj)

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda row: int(row.get("size_bytes") or 0),
    )


def _read_aoi_cloud_probability(
    raster_path: Path,
    bbox: list[float],
    *,
    cloud_probability_threshold: float,
) -> dict[str, float] | None:
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            return None

        left, bottom, right, top = transform_bounds(
            "EPSG:4326",
            src.crs,
            *bbox,
            densify_pts=21,
        )

        raster_left = max(left, src.bounds.left)
        raster_bottom = max(bottom, src.bounds.bottom)
        raster_right = min(right, src.bounds.right)
        raster_top = min(top, src.bounds.top)

        if raster_left >= raster_right or raster_bottom >= raster_top:
            return None

        window = from_bounds(
            raster_left,
            raster_bottom,
            raster_right,
            raster_top,
            transform=src.transform,
        ).round_offsets().round_lengths()

        array = src.read(1, window=window, masked=True)
        values = np.asarray(array.filled(np.nan), dtype=np.float32)
        valid = np.isfinite(values) & (values >= 0.0) & (values <= 100.0)

        if not np.any(valid):
            return None

        valid_values = values[valid]
        cloudy = valid_values >= float(cloud_probability_threshold)

        return {
            "aoi_cloud_fraction": 100.0 * float(np.mean(cloudy)),
            "aoi_mean_cloud_probability": float(np.mean(valid_values)),
            "aoi_p90_cloud_probability": float(np.percentile(valid_values, 90)),
            "aoi_valid_cloud_pixels": int(valid_values.size),
        }


def _evaluate_item_cloud_mask(
    item: dict[str, Any],
    bbox: list[float],
    *,
    cloud_probability_threshold: float,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "aoi_cloud_fraction": None,
        "aoi_mean_cloud_probability": None,
        "aoi_p90_cloud_probability": None,
        "aoi_valid_cloud_pixels": 0,
        "cloud_evaluation_source": "STAC metadata fallback",
    }

    cloud_object = _find_cloud_probability_object(item)
    if cloud_object is None:
        return output

    key = str(cloud_object.get("key") or "")
    if not key:
        return output

    bucket = get_cdse_bucket_name()

    try:
        with tempfile.TemporaryDirectory(prefix="emsr_cloud_eval_") as temp_dir:
            temp_path = Path(temp_dir) / Path(key).name
            result = download_s3_object(
                bucket=bucket,
                key=key,
                output_path=temp_path,
                overwrite=True,
                total_size=(
                    int(cloud_object.get("size_bytes"))
                    if cloud_object.get("size_bytes") is not None
                    else None
                ),
                verbose=False,
            )

            downloaded_path = Path(str(result.get("output_path") or temp_path))
            if not downloaded_path.is_file():
                return output

            stats = _read_aoi_cloud_probability(
                downloaded_path,
                bbox,
                cloud_probability_threshold=cloud_probability_threshold,
            )
            if stats:
                output.update(stats)
                output["cloud_evaluation_source"] = "AOI MSK_CLDPRB_20m"
    except Exception as exc:
        output["cloud_evaluation_error"] = str(exc)

    return output


def _candidate_union_coverage_metrics(
    items: Sequence[dict[str, Any]],
    bbox: list[float],
    *,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> dict[str, Any]:
    """Measure the AOI coverage of the UNION of every usable item footprint."""
    output = {
        "date_aoi_union_coverage_percent": None,
        "date_buffered_aoi_union_coverage_percent": None,
        "date_union_coverage_tier": "unknown",
        "date_union_coverage_tier_rank": -1,
    }
    geometries = [
        geom
        for item in items
        if (geom := _item_geometry_wgs84(item)) is not None
    ]
    if not geometries:
        return output

    aoi_geom = shapely_box(*bbox)
    intersecting = [geom for geom in geometries if geom.intersects(aoi_geom)]
    if not intersecting:
        output["date_union_coverage_tier"] = "no_intersection"
        return output

    try:
        local_crs = _local_projected_crs(bbox)
        transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
        project = transformer.transform
        aoi_projected = shapely_transform(project, aoi_geom)
        projected_items = [shapely_transform(project, geom) for geom in intersecting]
        union_geom = unary_union(projected_items)

        aoi_area = float(aoi_projected.area)
        if aoi_area <= 0.0:
            return output
        coverage = 100.0 * float(aoi_projected.intersection(union_geom).area) / aoi_area
        coverage = max(0.0, min(100.0, coverage))

        buffer_m = max(0.0, float(aoi_edge_buffer_meters))
        if buffer_m > 0.0:
            buffered_aoi = aoi_projected.buffer(buffer_m)
            buffered_area = float(buffered_aoi.area)
            buffered_coverage = (
                100.0 * float(buffered_aoi.intersection(union_geom).area) / buffered_area
                if buffered_area > 0.0
                else coverage
            )
            buffered_coverage = max(0.0, min(100.0, buffered_coverage))
        else:
            buffered_coverage = coverage

        tier, rank = _coverage_tier(
            coverage,
            excellent_aoi_coverage=excellent_aoi_coverage,
            preferred_aoi_coverage=preferred_aoi_coverage,
            minimum_aoi_coverage=minimum_aoi_coverage,
        )
        output.update(
            {
                "date_aoi_union_coverage_percent": coverage,
                "date_buffered_aoi_union_coverage_percent": buffered_coverage,
                "date_union_coverage_tier": tier,
                "date_union_coverage_tier_rank": rank,
            }
        )
    except Exception as exc:
        output["date_union_coverage_error"] = str(exc)
    return output


def _cloud_value_for_product(row: dict[str, Any]) -> tuple[float | None, int]:
    """Return (cloud %, source rank); AOI mask outranks STAC metadata."""
    local = row.get("aoi_cloud_fraction")
    if isinstance(local, (int, float)):
        return float(local), 0
    stac = row.get("selected_item_stac_cloud_cover")
    if isinstance(stac, (int, float)):
        return float(stac), 1
    return None, 2


def _tile_product_sort_key(
    row: dict[str, Any],
    max_cloud_cover: float | None,
) -> tuple[Any, ...]:
    cloud, source_rank = _cloud_value_for_product(row)
    if max_cloud_cover is None:
        threshold_rank = 0
    elif cloud is None:
        threshold_rank = 2
    else:
        threshold_rank = 0 if cloud <= float(max_cloud_cover) else 1

    raw_size_value = int(row.get("selected_raw_size_bytes") or 0)
    return (
        -int(row.get("coverage_tier_rank", -1)),
        threshold_rank,
        source_rank,
        float(cloud) if cloud is not None else 1e9,
        -float(row.get("buffered_aoi_coverage_percent") or -1.0),
        -float(row.get("aoi_coverage_percent") or -1.0),
        raw_size_value if raw_size_value > 0 else 10**30,
        str(row.get("selected_l2a_item_id") or ""),
    )


def _weighted_product_cloud(
    rows: Sequence[dict[str, Any]],
    *,
    stac_only: bool = False,
) -> float | None:
    weighted_sum = 0.0
    weight_sum = 0.0
    for row in rows:
        if stac_only:
            value = row.get("selected_item_stac_cloud_cover")
        else:
            value, _ = _cloud_value_for_product(row)
        if not isinstance(value, (int, float)):
            continue
        weight = max(float(row.get("aoi_coverage_percent") or 0.0), 1e-9)
        weighted_sum += float(value) * weight
        weight_sum += weight
    return weighted_sum / weight_sum if weight_sum > 0.0 else None


def _choose_minimal_tile_combination(
    tile_rows: Sequence[dict[str, Any]],
    bbox: list[float],
    *,
    target_coverage_percent: float,
    aoi_edge_buffer_meters: float,
    max_cloud_cover: float | None,
) -> dict[str, Any]:
    """
    Select the smallest set of distinct MGRS tiles whose footprint UNION
    reaches the target AOI coverage. Exact subset search is used for normal
    Sentinel-2 cases; very large candidate sets use a deterministic greedy
    fallback to avoid combinatorial explosion.
    """
    rows = list(tile_rows)
    if not rows:
        return {
            "selected_rows": [],
            "aoi_union_coverage_percent": 0.0,
            "buffered_aoi_union_coverage_percent": 0.0,
            "coverage_target_met": False,
            "selection_algorithm": "none",
            "combination_count_evaluated": 0,
            "all_tiles_pass_cloud_threshold": False,
            "weighted_cloud_fraction": None,
            "max_tile_cloud_fraction": None,
        }

    aoi_geom = shapely_box(*bbox)
    local_crs = _local_projected_crs(bbox)
    transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    project = transformer.transform
    aoi_projected = shapely_transform(project, aoi_geom)
    aoi_area = float(aoi_projected.area)
    buffer_m = max(0.0, float(aoi_edge_buffer_meters))
    buffered_aoi = aoi_projected.buffer(buffer_m) if buffer_m > 0.0 else aoi_projected
    buffered_area = float(buffered_aoi.area)

    projected_by_index: dict[int, Any] = {}
    for index, row in enumerate(rows):
        geom = _item_geometry_wgs84(row.get("item", {}))
        if geom is not None:
            projected_by_index[index] = shapely_transform(project, geom)

    evaluated_count = 0

    def metrics(indices: Sequence[int]) -> dict[str, Any]:
        nonlocal evaluated_count
        evaluated_count += 1
        selected = [rows[index] for index in indices]
        geoms = [projected_by_index[index] for index in indices if index in projected_by_index]
        union_geom = unary_union(geoms) if geoms else None
        if union_geom is None or union_geom.is_empty or aoi_area <= 0.0:
            coverage = 0.0
            buffered_coverage = 0.0
        else:
            coverage = 100.0 * float(aoi_projected.intersection(union_geom).area) / aoi_area
            coverage = max(0.0, min(100.0, coverage))
            buffered_coverage = (
                100.0 * float(buffered_aoi.intersection(union_geom).area) / buffered_area
                if buffered_area > 0.0
                else coverage
            )
            buffered_coverage = max(0.0, min(100.0, buffered_coverage))

        cloud_values = []
        source_ranks = []
        for row in selected:
            value, rank = _cloud_value_for_product(row)
            source_ranks.append(rank)
            if value is not None:
                cloud_values.append(value)

        if max_cloud_cover is None:
            all_pass = True
        else:
            all_pass = bool(selected) and all(
                (_cloud_value_for_product(row)[0] is not None)
                and (_cloud_value_for_product(row)[0] <= float(max_cloud_cover))
                for row in selected
            )

        return {
            "indices": tuple(indices),
            "selected_rows": selected,
            "aoi_union_coverage_percent": coverage,
            "buffered_aoi_union_coverage_percent": buffered_coverage,
            "coverage_target_met": coverage >= float(target_coverage_percent),
            "all_tiles_pass_cloud_threshold": all_pass,
            "weighted_cloud_fraction": _weighted_product_cloud(selected),
            "max_tile_cloud_fraction": max(cloud_values) if cloud_values else None,
            "worst_cloud_source_rank": max(source_ranks) if source_ranks else 2,
            "total_raw_size_bytes": sum(int(row.get("selected_raw_size_bytes") or 0) for row in selected),
        }

    def combo_sort_key(record: dict[str, Any]) -> tuple[Any, ...]:
        max_cloud = record.get("max_tile_cloud_fraction")
        mean_cloud = record.get("weighted_cloud_fraction")
        return (
            0 if record.get("all_tiles_pass_cloud_threshold") else 1,
            int(record.get("worst_cloud_source_rank", 2)),
            float(max_cloud) if isinstance(max_cloud, (int, float)) else 1e9,
            float(mean_cloud) if isinstance(mean_cloud, (int, float)) else 1e9,
            -float(record.get("buffered_aoi_union_coverage_percent") or 0.0),
            -float(record.get("aoi_union_coverage_percent") or 0.0),
            int(record.get("total_raw_size_bytes") or 0),
            tuple(str(row.get("selected_l2a_item_id") or "") for row in record["selected_rows"]),
        )

    n = len(rows)
    selected_record: dict[str, Any] | None = None
    algorithm = "exact_minimum_set"

    if n <= DEFAULT_EXACT_TILE_COMBINATION_LIMIT:
        for size in range(1, n + 1):
            qualifying: list[dict[str, Any]] = []
            for combo in combinations(range(n), size):
                record = metrics(combo)
                if record["coverage_target_met"]:
                    qualifying.append(record)
            if qualifying:
                selected_record = min(qualifying, key=combo_sort_key)
                break
    else:
        algorithm = "greedy_large_candidate_fallback"
        remaining = set(range(n))
        selected_indices: list[int] = []
        current_coverage = 0.0
        while remaining and current_coverage < float(target_coverage_percent):
            options = []
            for candidate_index in sorted(remaining):
                record = metrics([*selected_indices, candidate_index])
                gain = float(record["aoi_union_coverage_percent"]) - current_coverage
                options.append((gain, record, candidate_index))
            gain, best_record, best_index = max(
                options,
                key=lambda value: (
                    value[0],
                    -combo_sort_key(value[1])[0],
                    -float(value[1].get("aoi_union_coverage_percent") or 0.0),
                    -int(value[1].get("total_raw_size_bytes") or 0),
                ),
            )
            selected_indices.append(best_index)
            remaining.remove(best_index)
            current_coverage = float(best_record["aoi_union_coverage_percent"])
            if gain <= 1e-9:
                break

        # Remove redundant tiles while keeping the requested target.
        changed = True
        while changed and len(selected_indices) > 1:
            changed = False
            for candidate_index in list(selected_indices):
                trial = [index for index in selected_indices if index != candidate_index]
                record = metrics(trial)
                if record["coverage_target_met"]:
                    selected_indices = trial
                    changed = True
                    break
        selected_record = metrics(selected_indices)

    if selected_record is None:
        # The available date simply cannot reach the requested target. Keep the
        # union of every distinct tile so date-level selection can still compare
        # its best achievable coverage against other dates.
        selected_record = metrics(range(n))
        algorithm = "all_tiles_target_unreachable"

    selected_record["selection_algorithm"] = algorithm
    selected_record["combination_count_evaluated"] = evaluated_count
    return selected_record


def _product_selection_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Tie-break within an already-selected coverage tier."""
    cloud = row.get("aoi_cloud_fraction")
    stac_cloud = row.get("selected_item_stac_cloud_cover")
    buffered = row.get("buffered_aoi_coverage_percent")
    coverage = row.get("aoi_coverage_percent")
    raw_size_value = int(row.get("selected_raw_size_bytes") or 0)
    raw_size = raw_size_value if raw_size_value > 0 else 10**30

    if isinstance(cloud, (int, float)):
        cloud_key = float(cloud)
        source_rank = 0
    elif isinstance(stac_cloud, (int, float)):
        cloud_key = float(stac_cloud)
        source_rank = 1
    else:
        cloud_key = 1e9
        source_rank = 2

    return (
        source_rank,
        cloud_key,
        -float(buffered if isinstance(buffered, (int, float)) else -1.0),
        -float(coverage if isinstance(coverage, (int, float)) else -1.0),
        raw_size,
        str(row.get("selected_l2a_item_id") or ""),
    )


def _evaluate_candidate_aoi_cloud(
    candidate: dict[str, Any],
    bbox: list[float],
    *,
    max_cloud_cover: float | None,
    cloud_probability_threshold: float,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
    multi_tile_coverage_target: float,
) -> dict[str, Any]:
    """Select one tile or the minimum multi-tile set for one acquisition date."""
    output = dict(candidate)
    items = list(candidate.get("items", []))
    output["product_candidate_count"] = len(items)

    geometry_rows = [
        _item_aoi_coverage_metrics(
            item,
            bbox,
            excellent_aoi_coverage=excellent_aoi_coverage,
            preferred_aoi_coverage=preferred_aoi_coverage,
            minimum_aoi_coverage=minimum_aoi_coverage,
            aoi_edge_buffer_meters=aoi_edge_buffer_meters,
        )
        for item in items
    ]
    measurable = [
        row for row in geometry_rows
        if row.get("geometry_intersects_aoi")
        and isinstance(row.get("aoi_coverage_percent"), (int, float))
        and float(row["aoi_coverage_percent"]) > 0.0
    ]

    source_rows = measurable or geometry_rows
    if not source_rows:
        output.update(
            {
                "selected_l2a_item_id": None,
                "selected_l2a_item_ids": [],
                "selected_mgrs_tile": None,
                "selected_mgrs_tiles": [],
                "selected_tile_count": 0,
                "selection_mode": "none",
                "selected_raw_size_bytes": 0,
                "aoi_coverage_percent": None,
                "buffered_aoi_coverage_percent": None,
                "coverage_tier": "no_candidate",
                "coverage_tier_rank": -1,
                "aoi_cloud_fraction": None,
                "clear_aoi_percent": None,
                "product_selection_reason": "no intersecting Sentinel-2 L2A product",
                "product_candidates": [],
            }
        )
        return output

    size_map = _estimate_item_sizes([row["item"] for row in source_rows])
    evaluated_products: list[dict[str, Any]] = []
    for product_index, row in enumerate(
        sorted(
            source_rows,
            key=lambda value: (
                -float(value.get("aoi_coverage_percent") or -1.0),
                -float(value.get("buffered_aoi_coverage_percent") or -1.0),
                str(value.get("item_id") or ""),
            ),
        ),
        start=1,
    ):
        item = row["item"]
        item_id = str(item.get("id") or "")
        coverage_value = row.get("aoi_coverage_percent")
        coverage_text = (
            f"{float(coverage_value):.2f}%"
            if isinstance(coverage_value, (int, float))
            else "unknown"
        )
        print(
            f"      product {product_index}/{len(source_rows)}: "
            f"{item_id} | AOI coverage {coverage_text}"
        )
        product = {
            **row,
            "selected_l2a_item_id": item_id,
            "selected_raw_size_bytes": int(size_map.get(item_id, 0)),
            "selected_mgrs_tile": _extract_mgrs_tile(item),
            "selected_item_stac_cloud_cover": _extract_cloud_cover(item),
        }
        product.update(
            _evaluate_item_cloud_mask(
                item,
                bbox,
                cloud_probability_threshold=cloud_probability_threshold,
            )
        )
        cloud_fraction = product.get("aoi_cloud_fraction")
        coverage_percent = product.get("aoi_coverage_percent")
        product["clear_aoi_percent"] = (
            float(coverage_percent) * (1.0 - float(cloud_fraction) / 100.0)
            if isinstance(cloud_fraction, (int, float))
            and isinstance(coverage_percent, (int, float))
            else None
        )
        evaluated_products.append(product)

    # A single MGRS tile can be intersected by more than one Sentinel-2
    # relative orbit on the same calendar date. Those products DO NOT always
    # have identical usable footprints: each orbit can contribute a different
    # partial slice of the tile. Collapsing only by MGRS tile therefore loses
    # real geometry and was the reason a full-Crete geometry combination could
    # reach >=98% before cloud evaluation but drop below the target afterwards.
    #
    # Deduplicate only products that represent the same spatial acquisition
    # family: MGRS tile + relative orbit. If the orbit cannot be determined,
    # keep the item independently rather than risk deleting unique coverage.
    by_spatial_source: dict[str, list[dict[str, Any]]] = {}
    for row in evaluated_products:
        tile = row.get("selected_mgrs_tile")
        item = row.get("item") if isinstance(row.get("item"), dict) else {}
        relative_orbit = _extract_sentinel2_relative_orbit(item)
        item_id = str(row.get("selected_l2a_item_id") or "")
        if tile and relative_orbit:
            key = f"{str(tile).upper()}::{relative_orbit}"
        else:
            key = f"ITEM::{item_id}"
        row["selected_relative_orbit"] = relative_orbit
        row["spatial_source_key"] = key
        by_spatial_source.setdefault(key, []).append(row)

    tile_rows = [
        min(rows, key=lambda row: _tile_product_sort_key(row, max_cloud_cover))
        for _, rows in sorted(by_spatial_source.items())
    ]
    output["distinct_spatial_source_count"] = len(tile_rows)

    if measurable:
        combination = _choose_minimal_tile_combination(
            tile_rows,
            bbox,
            target_coverage_percent=float(multi_tile_coverage_target),
            aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            max_cloud_cover=max_cloud_cover,
        )
        selected_rows = list(combination["selected_rows"])
        union_coverage = float(combination["aoi_union_coverage_percent"])
        buffered_union = float(combination["buffered_aoi_union_coverage_percent"])
        coverage_target_met = bool(combination["coverage_target_met"])
        selection_algorithm = str(combination["selection_algorithm"])
        weighted_cloud = combination.get("weighted_cloud_fraction")
        max_tile_cloud = combination.get("max_tile_cloud_fraction")
        all_tiles_pass = bool(combination.get("all_tiles_pass_cloud_threshold"))
        combination_count = int(combination.get("combination_count_evaluated", 0))
    else:
        # Geometry-unavailable provider fallback: preserve the old safe behavior
        # and choose exactly one item rather than inventing a multi-tile union.
        selected_rows = [
            min(tile_rows, key=lambda row: _tile_product_sort_key(row, max_cloud_cover))
        ]
        union_coverage = float(selected_rows[0].get("aoi_coverage_percent") or 0.0)
        buffered_union = float(selected_rows[0].get("buffered_aoi_coverage_percent") or union_coverage)
        coverage_target_met = False
        selection_algorithm = "geometry_unavailable_single_fallback"
        weighted_cloud = _weighted_product_cloud(selected_rows)
        max_tile_cloud, _ = _cloud_value_for_product(selected_rows[0])
        all_tiles_pass = (
            max_cloud_cover is None
            or (max_tile_cloud is not None and max_tile_cloud <= float(max_cloud_cover))
        )
        combination_count = 1

    selected_ids = [str(row.get("selected_l2a_item_id") or "") for row in selected_rows]
    selected_ids = [value for value in selected_ids if value]
    selected_tiles = [str(row.get("selected_mgrs_tile") or "") for row in selected_rows]
    selected_tiles = [value for value in selected_tiles if value]
    total_raw_size = sum(int(row.get("selected_raw_size_bytes") or 0) for row in selected_rows)
    weighted_stac_cloud = _weighted_product_cloud(selected_rows, stac_only=True)

    def _weighted_selected_metric(key: str) -> float | None:
        weighted_sum = 0.0
        weight_sum = 0.0
        for row in selected_rows:
            value = row.get(key)
            if not isinstance(value, (int, float)):
                continue
            weight = float(row.get("aoi_valid_cloud_pixels") or 0)
            if weight <= 0.0:
                weight = max(float(row.get("aoi_coverage_percent") or 0.0), 1e-9)
            weighted_sum += float(value) * weight
            weight_sum += weight
        return weighted_sum / weight_sum if weight_sum > 0.0 else None

    selected_mean_cloud_probability = _weighted_selected_metric("aoi_mean_cloud_probability")
    selected_p90_cloud_probability = _weighted_selected_metric("aoi_p90_cloud_probability")
    selected_valid_cloud_pixels = sum(int(row.get("aoi_valid_cloud_pixels") or 0) for row in selected_rows)

    tier, rank = _coverage_tier(
        union_coverage,
        excellent_aoi_coverage=excellent_aoi_coverage,
        preferred_aoi_coverage=preferred_aoi_coverage,
        minimum_aoi_coverage=minimum_aoi_coverage,
    )

    local_count = sum(
        isinstance(row.get("aoi_cloud_fraction"), (int, float))
        for row in selected_rows
    )
    if local_count == len(selected_rows) and selected_rows:
        cloud_source = "AOI MSK_CLDPRB_20m"
    elif local_count:
        cloud_source = "mixed AOI MSK_CLDPRB_20m + STAC metadata"
    else:
        cloud_source = "STAC metadata fallback"

    selected_set = set(selected_ids)
    compact_product_candidates: list[dict[str, Any]] = []
    for row in evaluated_products:
        compact_product_candidates.append(
            {
                "item_id": row.get("selected_l2a_item_id"),
                "mgrs_tile": row.get("selected_mgrs_tile"),
                "relative_orbit": row.get("selected_relative_orbit"),
                "coverage_tier": row.get("coverage_tier"),
                "aoi_coverage_percent": row.get("aoi_coverage_percent"),
                "buffered_aoi_coverage_percent": row.get("buffered_aoi_coverage_percent"),
                "aoi_cloud_fraction": row.get("aoi_cloud_fraction"),
                "stac_cloud_cover": row.get("selected_item_stac_cloud_cover"),
                "clear_aoi_percent": row.get("clear_aoi_percent"),
                "estimated_download_bytes": row.get("selected_raw_size_bytes", 0),
                "selected": row.get("selected_l2a_item_id") in selected_set,
            }
        )

    selected_products = [
        {
            "item_id": row.get("selected_l2a_item_id"),
            "mgrs_tile": row.get("selected_mgrs_tile"),
            "relative_orbit": row.get("selected_relative_orbit"),
            "aoi_coverage_percent": row.get("aoi_coverage_percent"),
            "buffered_aoi_coverage_percent": row.get("buffered_aoi_coverage_percent"),
            "aoi_cloud_fraction": row.get("aoi_cloud_fraction"),
            "stac_cloud_cover": row.get("selected_item_stac_cloud_cover"),
            "estimated_download_bytes": row.get("selected_raw_size_bytes", 0),
        }
        for row in selected_rows
    ]

    output.update(
        {
            "selected_l2a_item_id": selected_ids[0] if len(selected_ids) == 1 else None,
            "selected_l2a_item_ids": selected_ids,
            "selected_mgrs_tile": selected_tiles[0] if len(selected_tiles) == 1 else None,
            "selected_mgrs_tiles": selected_tiles,
            "selected_tile_count": len(selected_ids),
            "selection_mode": "single_tile" if len(selected_ids) == 1 else "multi_tile",
            "selected_raw_size_bytes": total_raw_size,
            "aoi_coverage_percent": union_coverage,
            "buffered_aoi_coverage_percent": buffered_union,
            "coverage_tier": tier,
            "coverage_tier_rank": rank,
            "multi_tile_coverage_target": float(multi_tile_coverage_target),
            "coverage_target_met": coverage_target_met,
            "combination_selection_algorithm": selection_algorithm,
            "combination_count_evaluated": combination_count,
            "aoi_cloud_fraction": weighted_cloud,
            "aoi_mean_cloud_probability": selected_mean_cloud_probability,
            "aoi_p90_cloud_probability": selected_p90_cloud_probability,
            "aoi_valid_cloud_pixels": selected_valid_cloud_pixels,
            "max_selected_tile_cloud_fraction": max_tile_cloud,
            "all_selected_tiles_pass_cloud_threshold": all_tiles_pass,
            "selected_item_stac_cloud_cover": weighted_stac_cloud,
            "cloud_evaluation_source": cloud_source,
            "clear_aoi_percent": (
                union_coverage * (1.0 - float(weighted_cloud) / 100.0)
                if isinstance(weighted_cloud, (int, float))
                else None
            ),
            "coverage_tier_pool_count": len(tile_rows),
            "coverage_pool_count": len(tile_rows),
            "buffered_margin_preferred": buffered_union >= float(preferred_aoi_coverage),
            "product_candidates": compact_product_candidates,
            "selected_products": selected_products,
            "product_selection_reason": (
                f"selected the minimum distinct-tile set reaching >= "
                f"{float(multi_tile_coverage_target):.1f}% AOI union coverage; "
                f"{len(selected_ids)} L2A tile(s), union coverage {union_coverage:.2f}%, "
                f"algorithm={selection_algorithm}"
                if coverage_target_met
                else f"requested {float(multi_tile_coverage_target):.1f}% AOI coverage "
                     f"was unreachable on this date; retained the best available union "
                     f"({union_coverage:.2f}%) across {len(selected_ids)} tile(s)"
            ),
        }
    )
    output.pop("item", None)
    return output


def _select_best_candidate(
    candidates: Sequence[dict[str, Any]],
    bbox: list[float],
    target: date_type,
    *,
    prefer: str,
    max_cloud_cover: float | None,
    label: str,
    cloud_probability_threshold: float,
    cloud_detail_candidates: int,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
    multi_tile_coverage_target: float,
) -> dict[str, Any]:
    if not candidates:
        raise EventDatasetError(
            f"No Sentinel-2 COMBINED acquisition was found for {label}."
        )

    shortlist = _shortlist_candidates(
        candidates,
        bbox,
        target,
        prefer=prefer,
        detail_limit=max(1, int(cloud_detail_candidates)),
        excellent_aoi_coverage=excellent_aoi_coverage,
        preferred_aoi_coverage=preferred_aoi_coverage,
        minimum_aoi_coverage=minimum_aoi_coverage,
        aoi_edge_buffer_meters=aoi_edge_buffer_meters,
    )

    evaluated: list[dict[str, Any]] = []
    for index, candidate in enumerate(
        sorted(shortlist, key=lambda row: _date_preference_key(row["date"], target, prefer=prefer)),
        start=1,
    ):
        print(f"    detail {index}/{len(shortlist)}: {candidate['date'].isoformat()}")
        evaluated.append(
            _evaluate_candidate_aoi_cloud(
                candidate,
                bbox,
                max_cloud_cover=max_cloud_cover,
                cloud_probability_threshold=cloud_probability_threshold,
                excellent_aoi_coverage=excellent_aoi_coverage,
                preferred_aoi_coverage=preferred_aoi_coverage,
                minimum_aoi_coverage=minimum_aoi_coverage,
                aoi_edge_buffer_meters=aoi_edge_buffer_meters,
                multi_tile_coverage_target=multi_tile_coverage_target,
            )
        )

    viable = [row for row in evaluated if row.get("selected_l2a_item_ids")]
    if not viable:
        raise EventDatasetError(
            f"Sentinel-2 dates were found for {label}, but no intersecting L2A product set could be selected."
        )

    best_coverage_rank = max(int(row.get("coverage_tier_rank", -1)) for row in viable)
    coverage_best = [
        row for row in viable
        if int(row.get("coverage_tier_rank", -1)) == best_coverage_rank
    ]

    cloud_measured = [
        row for row in coverage_best
        if isinstance(row.get("aoi_cloud_fraction"), (int, float))
    ]
    if max_cloud_cover is None:
        acceptable = cloud_measured
    else:
        acceptable = [
            row for row in cloud_measured
            if row.get("all_selected_tiles_pass_cloud_threshold") is True
        ]

    if acceptable:
        selected = min(
            acceptable,
            key=lambda row: (
                _date_preference_key(row["date"], target, prefer=prefer),
                float(row.get("max_selected_tile_cloud_fraction") or row["aoi_cloud_fraction"]),
                float(row["aoi_cloud_fraction"]),
                int(row.get("selected_tile_count") or 1),
                -float(row.get("buffered_aoi_coverage_percent") or -1.0),
                (int(row.get("selected_raw_size_bytes") or 0) or 10**30),
            ),
        )
        reason = (
            f"highest AOI-union coverage tier ({selected.get('coverage_tier')}); "
            + (
                f"every selected tile passed <= {float(max_cloud_cover):.1f}% cloud; "
                if max_cloud_cover is not None
                else "cloud measured; "
            )
            + "temporal preference retained"
        )
    elif cloud_measured:
        selected = min(
            cloud_measured,
            key=lambda row: (
                float(row.get("max_selected_tile_cloud_fraction") or row["aoi_cloud_fraction"]),
                float(row["aoi_cloud_fraction"]),
                _date_preference_key(row["date"], target, prefer=prefer),
                int(row.get("selected_tile_count") or 1),
                -float(row.get("buffered_aoi_coverage_percent") or -1.0),
            ),
        )
        reason = (
            f"highest AOI-union coverage tier ({selected.get('coverage_tier')}); "
            "no detailed date had every required tile below the cloud threshold, "
            "so the least-cloudy required tile set was selected"
        )
    else:
        selected = min(
            coverage_best,
            key=lambda row: (
                _date_preference_key(row["date"], target, prefer=prefer),
                int(row.get("selected_tile_count") or 1),
                -float(row.get("buffered_aoi_coverage_percent") or -1.0),
                -float(row.get("aoi_coverage_percent") or -1.0),
                (int(row.get("selected_raw_size_bytes") or 0) or 10**30),
            ),
        )
        reason = (
            f"highest AOI-union coverage tier ({selected.get('coverage_tier')}); "
            "cloud information unavailable; selected by temporal preference, "
            "tile count, buffered union coverage, then retained download size"
        )

    output = dict(selected)
    output["selection_reason"] = reason
    output["detailed_candidate_count"] = len(evaluated)
    output["best_date_coverage_tier_rank"] = best_coverage_rank
    return output


def _selection_record(
    selected: dict[str, Any],
    *,
    event_date: date_type,
    search_start: date_type,
    search_end: date_type,
    candidate_count: int,
    target_date: date_type | None = None,
) -> dict[str, Any]:
    selected_date = selected["date"]
    record = {
        "date": selected_date.isoformat(),
        "days_from_event": (selected_date - event_date).days,
        "search_start": search_start.isoformat(),
        "search_end": search_end.isoformat(),
        "candidate_count": candidate_count,
        "detailed_candidate_count": selected.get("detailed_candidate_count", 0),
        "selected_l2a_item_id": selected.get("selected_l2a_item_id"),
        "selected_l2a_item_ids": selected.get("selected_l2a_item_ids", []),
        "selected_mgrs_tile": selected.get("selected_mgrs_tile"),
        "selected_mgrs_tiles": selected.get("selected_mgrs_tiles", []),
        "selected_tile_count": selected.get("selected_tile_count", 0),
        "selection_mode": selected.get("selection_mode"),
        "selected_raw_size_bytes": selected.get("selected_raw_size_bytes", 0),
        "coverage_tier": selected.get("coverage_tier"),
        "coverage_tier_rank": selected.get("coverage_tier_rank", -1),
        "aoi_coverage_percent": selected.get("aoi_coverage_percent"),
        "buffered_aoi_coverage_percent": selected.get("buffered_aoi_coverage_percent"),
        "multi_tile_coverage_target": selected.get("multi_tile_coverage_target"),
        "coverage_target_met": selected.get("coverage_target_met"),
        "combination_selection_algorithm": selected.get("combination_selection_algorithm"),
        "combination_count_evaluated": selected.get("combination_count_evaluated", 0),
        "aoi_cloud_fraction": selected.get("aoi_cloud_fraction"),
        "max_selected_tile_cloud_fraction": selected.get("max_selected_tile_cloud_fraction"),
        "all_selected_tiles_pass_cloud_threshold": selected.get("all_selected_tiles_pass_cloud_threshold"),
        "aoi_mean_cloud_probability": selected.get("aoi_mean_cloud_probability"),
        "aoi_p90_cloud_probability": selected.get("aoi_p90_cloud_probability"),
        "clear_aoi_percent": selected.get("clear_aoi_percent"),
        "selected_item_stac_cloud_cover": selected.get("selected_item_stac_cloud_cover"),
        "cloud_evaluation_source": selected.get("cloud_evaluation_source"),
        "product_candidate_count": selected.get("product_candidate_count", 0),
        "coverage_tier_pool_count": selected.get("coverage_tier_pool_count", 0),
        "coverage_pool_count": selected.get("coverage_pool_count", 0),
        "buffered_margin_preferred": selected.get("buffered_margin_preferred", False),
        "product_selection_reason": selected.get("product_selection_reason"),
        "product_candidates": selected.get("product_candidates", []),
        "selected_products": selected.get("selected_products", []),
        "selection_reason": selected.get("selection_reason"),
    }
    if target_date is not None:
        record["target_date"] = target_date.isoformat()
    return record





def _extract_sentinel2_relative_orbit(item: dict[str, Any]) -> str | None:
    """Return a stable Sentinel-2 relative-orbit token when available."""
    properties = item.get("properties")
    if isinstance(properties, dict):
        for key in (
            "sat:relative_orbit",
            "sat:relative_orbit_number",
            "s2:relative_orbit",
            "relative_orbit",
            "relativeOrbitNumber",
        ):
            value = properties.get(key)
            if value is None or str(value).strip() == "":
                continue
            try:
                return f"R{int(value):03d}"
            except (TypeError, ValueError):
                token = str(value).strip().upper()
                match = re.search(r"(?:^|[^0-9])R?(\d{1,3})(?:$|[^0-9])", token)
                if match:
                    return f"R{int(match.group(1)):03d}"

    match = re.search(r"_R(\d{3})_", str(item.get("id") or "").upper())
    return f"R{match.group(1)}" if match else None


def _sentinel2_candidate_family(candidate: dict[str, Any]) -> str:
    """Group dates that describe the same ground-track/footprint family."""
    items = list(candidate.get("items") or [])
    orbits = sorted(
        {
            value
            for item in items
            if (value := _extract_sentinel2_relative_orbit(item)) is not None
        }
    )
    if orbits:
        return "orbit:" + ",".join(orbits)

    tiles = sorted(
        {
            value
            for item in items
            if (value := _extract_mgrs_tile(item)) is not None
        }
    )
    if tiles:
        return "tiles:" + ",".join(tiles)

    # Last-resort grouping. Keeping dates separate is safer than merging
    # unknown acquisition footprints into one artificial family.
    date_value = candidate.get("date")
    return "date:" + (
        date_value.isoformat()
        if isinstance(date_value, date_type)
        else str(date_value)
    )


def _sentinel2_union_metrics_for_items(
    items: Sequence[dict[str, Any]],
    bbox: list[float],
    *,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> dict[str, Any]:
    return _candidate_union_coverage_metrics(
        items,
        bbox,
        excellent_aoi_coverage=excellent_aoi_coverage,
        preferred_aoi_coverage=preferred_aoi_coverage,
        minimum_aoi_coverage=minimum_aoi_coverage,
        aoi_edge_buffer_meters=aoi_edge_buffer_meters,
    )


def _selected_sentinel2_items(row: dict[str, Any]) -> list[dict[str, Any]]:
    wanted = {
        str(value)
        for value in row.get("selected_l2a_item_ids", [])
        if str(value).strip()
    }
    return [
        item
        for item in row.get("items", [])
        if str(item.get("id") or "") in wanted
    ]


def _choose_required_sentinel2_families(
    candidates: Sequence[dict[str, Any]],
    bbox: list[float],
    target: date_type,
    *,
    coverage_target: float,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> dict[str, Any]:
    """Find the minimum ground-track families needed to cover a large AOI."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        if not candidate.get("items"):
            continue
        grouped.setdefault(_sentinel2_candidate_family(candidate), []).append(candidate)

    representatives: list[dict[str, Any]] = []
    for family, rows in grouped.items():
        ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for row in rows:
            union = _sentinel2_union_metrics_for_items(
                row.get("items", []),
                bbox,
                excellent_aoi_coverage=excellent_aoi_coverage,
                preferred_aoi_coverage=preferred_aoi_coverage,
                minimum_aoi_coverage=minimum_aoi_coverage,
                aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            )
            coverage = float(union.get("date_aoi_union_coverage_percent") or 0.0)
            buffered = float(
                union.get("date_buffered_aoi_union_coverage_percent") or 0.0
            )
            cloud = row.get("stac_min_cloud_cover")
            date_value = row["date"]
            ranked.append(
                (
                    (
                        -coverage,
                        -buffered,
                        abs((date_value - target).days),
                        float(cloud) if isinstance(cloud, (int, float)) else 1e9,
                        date_value.toordinal(),
                    ),
                    {**row, "family": family},
                )
            )
        if ranked:
            representatives.append(min(ranked, key=lambda value: value[0])[1])

    if not representatives:
        return {
            "families": [],
            "coverage_percent": 0.0,
            "coverage_target_met": False,
            "selection_algorithm": "none",
        }

    best_unmet: dict[str, Any] | None = None
    max_exact = min(len(representatives), 8)
    for size in range(1, max_exact + 1):
        qualifying: list[dict[str, Any]] = []
        for combo in combinations(representatives, size):
            items = [
                item
                for candidate in combo
                for item in candidate.get("items", [])
            ]
            union = _sentinel2_union_metrics_for_items(
                items,
                bbox,
                excellent_aoi_coverage=excellent_aoi_coverage,
                preferred_aoi_coverage=preferred_aoi_coverage,
                minimum_aoi_coverage=minimum_aoi_coverage,
                aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            )
            coverage = float(union.get("date_aoi_union_coverage_percent") or 0.0)
            record = {
                "families": [str(row["family"]) for row in combo],
                "coverage_percent": coverage,
                "buffered_coverage_percent": union.get(
                    "date_buffered_aoi_union_coverage_percent"
                ),
                "coverage_target_met": coverage + 1e-9 >= float(coverage_target),
                "representative_dates": [row["date"] for row in combo],
                "selection_algorithm": "exact_minimum_ground_track_set",
            }
            if best_unmet is None or coverage > float(
                best_unmet.get("coverage_percent") or 0.0
            ):
                best_unmet = record
            if record["coverage_target_met"]:
                qualifying.append(record)

        if qualifying:
            return min(
                qualifying,
                key=lambda row: (
                    max(abs((value - target).days) for value in row["representative_dates"]),
                    sum(abs((value - target).days) for value in row["representative_dates"]),
                    -float(row["coverage_percent"]),
                    tuple(row["families"]),
                ),
            )

    return best_unmet or {
        "families": [],
        "coverage_percent": 0.0,
        "coverage_target_met": False,
        "selection_algorithm": "none",
    }


def _cross_date_candidate_pool(
    candidates: Sequence[dict[str, Any]],
    required_families: Sequence[str],
    target: date_type,
    *,
    cloud_detail_candidates: int,
) -> list[dict[str, Any]]:
    """Choose nearby and low-metadata-cloud alternatives per ground track."""
    by_family: dict[str, list[dict[str, Any]]] = {
        str(value): [] for value in required_families
    }
    for candidate in candidates:
        family = _sentinel2_candidate_family(candidate)
        if family in by_family:
            by_family[family].append(candidate)

    family_count = max(1, len(by_family))
    per_family = max(
        2,
        min(4, int(math.ceil(max(1, int(cloud_detail_candidates)) / family_count)) + 1),
    )
    selected: dict[date_type, dict[str, Any]] = {}

    for family, rows in by_family.items():
        temporal = sorted(
            rows,
            key=lambda row: (
                abs((row["date"] - target).days),
                row["date"].toordinal(),
            ),
        )[:per_family]
        cloud_ranked = sorted(
            rows,
            key=lambda row: (
                float(row["stac_min_cloud_cover"])
                if isinstance(row.get("stac_min_cloud_cover"), (int, float))
                else 1e9,
                abs((row["date"] - target).days),
                row["date"].toordinal(),
            ),
        )[:per_family]
        coverage_ranked = sorted(
            rows,
            key=lambda row: (
                -float(row.get("date_aoi_union_coverage_percent") or 0.0),
                abs((row["date"] - target).days),
            ),
        )[:1]

        for row in [*temporal, *cloud_ranked, *coverage_ranked]:
            selected[row["date"]] = {**row, "acquisition_family": family}

    return sorted(
        selected.values(),
        key=lambda row: (
            abs((row["date"] - target).days),
            row["date"].toordinal(),
        ),
    )


def _choose_cross_date_sentinel2_combination(
    evaluated: Sequence[dict[str, Any]],
    bbox: list[float],
    target: date_type,
    *,
    coverage_target: float,
    max_cloud_cover: float | None,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
    aoi_edge_buffer_meters: float,
) -> dict[str, Any]:
    rows = [
        row
        for row in evaluated
        if row.get("selected_l2a_item_ids")
        and _selected_sentinel2_items(row)
    ]
    if not rows:
        return {
            "selected_rows": [],
            "coverage_percent": 0.0,
            "coverage_target_met": False,
            "selection_algorithm": "none",
        }

    best_unmet: dict[str, Any] | None = None
    max_size = min(len(rows), 5)
    for size in range(1, max_size + 1):
        qualifying: list[dict[str, Any]] = []
        for combo in combinations(rows, size):
            families = [str(row.get("acquisition_family") or "") for row in combo]
            if len(set(families)) != len(families):
                continue

            items = [
                item
                for row in combo
                for item in _selected_sentinel2_items(row)
            ]
            union = _sentinel2_union_metrics_for_items(
                items,
                bbox,
                excellent_aoi_coverage=excellent_aoi_coverage,
                preferred_aoi_coverage=preferred_aoi_coverage,
                minimum_aoi_coverage=minimum_aoi_coverage,
                aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            )
            coverage = float(union.get("date_aoi_union_coverage_percent") or 0.0)

            row_clouds = [
                float(row["aoi_cloud_fraction"])
                for row in combo
                if isinstance(row.get("aoi_cloud_fraction"), (int, float))
            ]
            max_cloud_values = [
                float(row["max_selected_tile_cloud_fraction"])
                for row in combo
                if isinstance(
                    row.get("max_selected_tile_cloud_fraction"), (int, float)
                )
            ]
            weighted_sum = 0.0
            weighted_denominator = 0.0
            for row in combo:
                value = row.get("aoi_cloud_fraction")
                if not isinstance(value, (int, float)):
                    continue
                weight = max(float(row.get("aoi_coverage_percent") or 0.0), 1e-9)
                weighted_sum += float(value) * weight
                weighted_denominator += weight
            weighted_cloud = (
                weighted_sum / weighted_denominator
                if weighted_denominator > 0.0
                else None
            )
            all_pass = bool(combo) and all(
                row.get("all_selected_tiles_pass_cloud_threshold") is True
                for row in combo
            )
            if max_cloud_cover is None:
                all_pass = True

            dates = [row["date"] for row in combo]
            record = {
                "selected_rows": list(combo),
                "coverage_percent": coverage,
                "buffered_coverage_percent": union.get(
                    "date_buffered_aoi_union_coverage_percent"
                ),
                "coverage_target_met": coverage + 1e-9 >= float(coverage_target),
                "weighted_cloud_fraction": weighted_cloud,
                "max_selected_tile_cloud_fraction": (
                    max(max_cloud_values)
                    if max_cloud_values
                    else max(row_clouds)
                    if row_clouds
                    else None
                ),
                "all_selected_tiles_pass_cloud_threshold": all_pass,
                "dates": dates,
                "selection_algorithm": "exact_minimum_multi_date_ground_track_set",
            }
            if best_unmet is None or coverage > float(
                best_unmet.get("coverage_percent") or 0.0
            ):
                best_unmet = record
            if record["coverage_target_met"]:
                qualifying.append(record)

        if qualifying:
            return min(
                qualifying,
                key=lambda row: (
                    0 if row["all_selected_tiles_pass_cloud_threshold"] else 1,
                    float(row["max_selected_tile_cloud_fraction"])
                    if isinstance(
                        row.get("max_selected_tile_cloud_fraction"), (int, float)
                    )
                    else 1e9,
                    float(row["weighted_cloud_fraction"])
                    if isinstance(row.get("weighted_cloud_fraction"), (int, float))
                    else 1e9,
                    max(abs((value - target).days) for value in row["dates"]),
                    sum(abs((value - target).days) for value in row["dates"]),
                    (max(row["dates"]) - min(row["dates"])).days,
                    sum(
                        int(candidate.get("selected_tile_count") or 0)
                        for candidate in row["selected_rows"]
                    ),
                    -float(row["coverage_percent"]),
                    tuple(value.isoformat() for value in row["dates"]),
                ),
            )

    return best_unmet or {
        "selected_rows": [],
        "coverage_percent": 0.0,
        "coverage_target_met": False,
        "selection_algorithm": "none",
    }


def _merge_cross_date_sentinel2_selection(
    combination: dict[str, Any],
    target: date_type,
    *,
    coverage_target: float,
    excellent_aoi_coverage: float,
    preferred_aoi_coverage: float,
    minimum_aoi_coverage: float,
) -> dict[str, Any]:
    rows = list(combination.get("selected_rows") or [])
    if not rows:
        raise EventDatasetError("No multi-date Sentinel-2 source set was selected.")

    ids: list[str] = []
    tiles: list[str] = []
    selected_products: list[dict[str, Any]] = []
    selected_item_dates: dict[str, str] = {}
    for row in rows:
        row_date = row["date"].isoformat()
        for item_id in row.get("selected_l2a_item_ids", []):
            token = str(item_id)
            if token and token not in ids:
                ids.append(token)
                selected_item_dates[token] = row_date
        for tile in row.get("selected_mgrs_tiles", []):
            token = str(tile)
            if token and token not in tiles:
                tiles.append(token)
        for product in row.get("selected_products", []):
            selected_products.append(
                {
                    **product,
                    "source_date": row_date,
                    "acquisition_family": row.get("acquisition_family"),
                }
            )

    source_dates = sorted({row["date"] for row in rows})
    representative_date = min(
        source_dates,
        key=lambda value: (
            abs((value - target).days),
            0 if value <= target else 1,
            value.toordinal(),
        ),
    )
    coverage = float(combination.get("coverage_percent") or 0.0)
    tier, rank = _coverage_tier(
        coverage,
        excellent_aoi_coverage=excellent_aoi_coverage,
        preferred_aoi_coverage=preferred_aoi_coverage,
        minimum_aoi_coverage=minimum_aoi_coverage,
    )
    weighted_cloud = combination.get("weighted_cloud_fraction")

    return {
        "date": representative_date,
        "selected_dates": source_dates,
        "selected_item_dates": selected_item_dates,
        "source_date_count": len(source_dates),
        "multi_date_mosaic": len(source_dates) > 1,
        "selected_l2a_item_id": ids[0] if len(ids) == 1 else None,
        "selected_l2a_item_ids": ids,
        "selected_mgrs_tile": tiles[0] if len(tiles) == 1 else None,
        "selected_mgrs_tiles": tiles,
        "selected_tile_count": len(ids),
        "selection_mode": "multi_date_multi_track_mosaic",
        "aoi_coverage_percent": coverage,
        "buffered_aoi_coverage_percent": combination.get(
            "buffered_coverage_percent"
        ),
        "coverage_tier": tier,
        "coverage_tier_rank": rank,
        "multi_tile_coverage_target": float(coverage_target),
        "coverage_target_met": bool(combination.get("coverage_target_met")),
        "combination_selection_algorithm": combination.get("selection_algorithm"),
        "combination_count_evaluated": 0,
        "aoi_cloud_fraction": weighted_cloud,
        "max_selected_tile_cloud_fraction": combination.get(
            "max_selected_tile_cloud_fraction"
        ),
        "all_selected_tiles_pass_cloud_threshold": combination.get(
            "all_selected_tiles_pass_cloud_threshold"
        ),
        "aoi_mean_cloud_probability": None,
        "aoi_p90_cloud_probability": None,
        "aoi_valid_cloud_pixels": sum(
            int(row.get("aoi_valid_cloud_pixels") or 0) for row in rows
        ),
        "selected_item_stac_cloud_cover": _weighted_product_cloud(rows, stac_only=True),
        "cloud_evaluation_source": "multi-date AOI MSK_CLDPRB_20m evaluation",
        "clear_aoi_percent": (
            coverage * (1.0 - float(weighted_cloud) / 100.0)
            if isinstance(weighted_cloud, (int, float))
            else None
        ),
        "product_candidate_count": sum(
            int(row.get("product_candidate_count") or 0) for row in rows
        ),
        "coverage_tier_pool_count": len(rows),
        "coverage_pool_count": len(rows),
        "buffered_margin_preferred": float(
            combination.get("buffered_coverage_percent") or 0.0
        ) >= float(preferred_aoi_coverage),
        "product_candidates": [
            {
                **candidate,
                "source_date": row["date"].isoformat(),
                "acquisition_family": row.get("acquisition_family"),
            }
            for row in rows
            for candidate in row.get("product_candidates", [])
        ],
        "selected_products": selected_products,
        "selected_raw_size_bytes": sum(
            int(row.get("selected_raw_size_bytes") or 0) for row in rows
        ),
        "product_selection_reason": (
            "No single Sentinel-2 ground track covered the large AOI. Selected "
            f"the minimum {len(source_dates)}-date ground-track set whose real "
            f"footprint union reaches {coverage:.2f}% of the AOI."
        ),
        "selection_reason": (
            "multi-date Sentinel-2 ground-track mosaic; minimum date count, "
            "cloud threshold, temporal distance, then union coverage"
        ),
    }


# ---------------------------------------------------------------------------
# Large-AOI Sentinel-2 selector
# ---------------------------------------------------------------------------
# A single Sentinel-2 relative orbit does not necessarily cover a long AOI
# (for example the full west-east extent of Crete) on one calendar date.  The
# legacy selector required one date to reach the AOI-union target, which made
# complementary R007/R050 acquisitions look like two independent ~half-AOI
# failures.  The replacement below keeps the original single-date behavior
# when possible, then falls back to the minimum cloud-aware set of nearby
# acquisition dates whose footprint union reaches the requested target.


def _s2_candidate_projected_geometry(
    candidate: dict[str, Any],
    *,
    project,
    aoi_projected,
):
    geometries = []
    for item in candidate.get("items", []):
        geometry = _item_geometry_wgs84(item)
        if geometry is None:
            continue
        try:
            projected = shapely_transform(project, geometry)
            intersection = projected.intersection(aoi_projected)
        except Exception:
            continue
        if not intersection.is_empty:
            geometries.append(intersection)
    if not geometries:
        return None
    union = unary_union(geometries).intersection(aoi_projected)
    return None if union.is_empty else union


def _s2_geometry_coverage_percent(geometry, aoi_projected) -> float:
    if geometry is None or aoi_projected.is_empty or float(aoi_projected.area) <= 0.0:
        return 0.0
    return max(
        0.0,
        min(
            100.0,
            100.0 * float(geometry.intersection(aoi_projected).area)
            / float(aoi_projected.area),
        ),
    )


def _s2_minimum_date_combinations(
    candidates: Sequence[dict[str, Any]],
    bbox: list[float],
    target: date_type,
    *,
    coverage_target: float,
    max_exact_dates: int = 4,
    combination_limit: int = 12,
) -> tuple[list[dict[str, Any]], float]:
    """Return top minimum-date geometry combinations and best achieved coverage."""
    local_crs = _local_projected_crs(bbox)
    transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    project = transformer.transform
    aoi_projected = shapely_transform(project, shapely_box(*bbox))

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        geometry = _s2_candidate_projected_geometry(
            candidate,
            project=project,
            aoi_projected=aoi_projected,
        )
        coverage = _s2_geometry_coverage_percent(geometry, aoi_projected)
        if geometry is None or coverage <= 0.0:
            continue
        rows.append(
            {
                "candidate": candidate,
                "geometry": geometry,
                "coverage_percent": coverage,
                "date": candidate["date"],
            }
        )

    if not rows:
        return [], 0.0

    rows.sort(
        key=lambda row: (
            abs((row["date"] - target).days),
            0 if row["date"] <= target else 1,
            row["date"].toordinal(),
        )
    )

    best_coverage = max(float(row["coverage_percent"]) for row in rows)
    qualifying: list[dict[str, Any]] = []
    max_size = min(max(1, int(max_exact_dates)), len(rows))

    def make_record(indices: Sequence[int], algorithm: str) -> dict[str, Any]:
        nonlocal best_coverage
        geometry = unary_union([rows[index]["geometry"] for index in indices])
        coverage = _s2_geometry_coverage_percent(geometry, aoi_projected)
        best_coverage = max(best_coverage, coverage)
        selected_rows = [rows[index] for index in indices]
        deltas = [abs((row["date"] - target).days) for row in selected_rows]
        stac_cloud_values = [
            float(row["candidate"]["stac_mean_cloud_cover"])
            for row in selected_rows
            if isinstance(row["candidate"].get("stac_mean_cloud_cover"), (int, float))
        ]
        return {
            "indices": tuple(indices),
            "rows": selected_rows,
            "coverage_percent": coverage,
            "coverage_target_met": coverage + 1e-9 >= float(coverage_target),
            "max_abs_delta_days": max(deltas) if deltas else 10**9,
            "sum_abs_delta_days": sum(deltas),
            "stac_mean_cloud_cover": (
                sum(stac_cloud_values) / len(stac_cloud_values)
                if stac_cloud_values
                else None
            ),
            "selection_algorithm": algorithm,
        }

    for size in range(1, max_size + 1):
        for indices in combinations(range(len(rows)), size):
            record = make_record(indices, "exact_minimum_acquisition_dates")
            if record["coverage_target_met"]:
                qualifying.append(record)
        if qualifying:
            break

    # Very large/awkward AOIs can require more than the exact-search cap.
    # Continue with a deterministic greedy set-cover fallback rather than
    # reverting to one partial acquisition.
    if not qualifying:
        remaining = set(range(len(rows)))
        chosen: list[int] = []
        current_coverage = 0.0
        while remaining and current_coverage + 1e-9 < float(coverage_target):
            options = []
            for index in sorted(remaining):
                record = make_record(
                    [*chosen, index],
                    "greedy_acquisition_date_fallback",
                )
                gain = float(record["coverage_percent"]) - current_coverage
                date_delta = abs((rows[index]["date"] - target).days)
                options.append((gain, record, date_delta, index))
            gain, best_record, _, best_index = max(
                options,
                key=lambda value: (
                    value[0],
                    value[1]["coverage_percent"],
                    -value[2],
                    -rows[value[3]]["date"].toordinal(),
                ),
            )
            if gain <= 1e-9:
                break
            chosen.append(best_index)
            remaining.remove(best_index)
            current_coverage = float(best_record["coverage_percent"])

        if chosen:
            record = make_record(chosen, "greedy_acquisition_date_fallback")
            if record["coverage_target_met"]:
                qualifying.append(record)

    qualifying.sort(
        key=lambda record: (
            int(record["max_abs_delta_days"]),
            int(record["sum_abs_delta_days"]),
            float(record["stac_mean_cloud_cover"])
            if isinstance(record.get("stac_mean_cloud_cover"), (int, float))
            else 1e9,
            -float(record["coverage_percent"]),
            tuple(row["date"].toordinal() for row in record["rows"]),
        )
    )
    return qualifying[: max(1, int(combination_limit))], best_coverage


def _s2_item_lookup(candidates: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        for item in candidate.get("items", []):
            item_id = str(item.get("id") or "")
            if item_id:
                output[item_id] = item
    return output


def _s2_combined_selected_item_coverage(
    evaluated_rows: Sequence[dict[str, Any]],
    item_lookup: dict[str, dict[str, Any]],
    bbox: list[float],
) -> float:
    items = []
    for row in evaluated_rows:
        for item_id in row.get("selected_l2a_item_ids", []):
            item = item_lookup.get(str(item_id))
            if item is not None:
                items.append(item)
    metrics = _candidate_union_coverage_metrics(
        items,
        bbox,
        excellent_aoi_coverage=DEFAULT_EXCELLENT_AOI_COVERAGE,
        preferred_aoi_coverage=DEFAULT_PREFERRED_AOI_COVERAGE,
        minimum_aoi_coverage=DEFAULT_MINIMUM_AOI_COVERAGE,
        aoi_edge_buffer_meters=DEFAULT_AOI_EDGE_BUFFER_METERS,
    )
    return float(metrics.get("date_aoi_union_coverage_percent") or 0.0)


def select_sentinel2_near_date(
    bbox: BBox,
    target_date: DateValue,
    *,
    search_days: int = 30,
    max_cloud_cover: float | None = DEFAULT_MAX_CLOUD_COVER,
    cloud_probability_threshold: float = DEFAULT_CLOUD_PROBABILITY_THRESHOLD,
    cloud_detail_candidates: int = DEFAULT_CLOUD_DETAIL_CANDIDATES,
    excellent_aoi_coverage: float = DEFAULT_EXCELLENT_AOI_COVERAGE,
    preferred_aoi_coverage: float = DEFAULT_PREFERRED_AOI_COVERAGE,
    minimum_aoi_coverage: float = DEFAULT_MINIMUM_AOI_COVERAGE,
    aoi_edge_buffer_meters: float = DEFAULT_AOI_EDGE_BUFFER_METERS,
    coverage_target: float = DEFAULT_MULTI_TILE_COVERAGE_TARGET,
    allow_multi_date_mosaic: bool = True,
) -> dict[str, Any]:
    """Select one or more nearby S2 acquisition dates that cover the AOI.

    One date remains preferred.  If no single Sentinel-2 relative-orbit pass
    covers the large AOI, the function selects the minimum set of nearby dates
    (normally two complementary orbits) whose real footprint union reaches the
    target.  Cloud masks are evaluated only for the top geometry combinations.
    """
    normalized_bbox = _normalize_bbox(bbox)
    target = _normalize_date(target_date)
    radius = int(search_days)
    if radius < 0:
        raise ValueError("search_days must be >= 0.")
    if not 0.0 < float(coverage_target) <= 100.0:
        raise ValueError("coverage_target must be in (0, 100].")

    search_start = target - timedelta(days=radius)
    search_end = target + timedelta(days=radius)
    candidates = _search_combined_candidates(
        normalized_bbox,
        search_start,
        search_end,
    )
    if not candidates:
        raise EventDatasetError(
            f"No Sentinel-2 COMBINED acquisition was found within +/-{radius} "
            f"days of {target.isoformat()}."
        )

    geometry_combinations, best_geometry_coverage = _s2_minimum_date_combinations(
        candidates,
        normalized_bbox,
        target,
        coverage_target=float(coverage_target),
        combination_limit=max(5, int(cloud_detail_candidates)),
    )
    if not geometry_combinations:
        raise EventDatasetError(
            "No Sentinel-2 acquisition-date combination within +/-"
            f"{radius} days of {target.isoformat()} reached the required "
            f"{float(coverage_target):.2f}% AOI union coverage. Best geometry "
            f"combination reached {best_geometry_coverage:.2f}%."
        )

    if not allow_multi_date_mosaic:
        geometry_combinations = [
            row for row in geometry_combinations if len(row.get("rows", [])) == 1
        ]
        if not geometry_combinations:
            raise EventDatasetError(
                "No single cloud-aware Sentinel-2 acquisition date reached the "
                f"required {float(coverage_target):.2f}% AOI coverage and "
                "multi-date mosaicking is disabled."
            )

    if (
        not allow_multi_date_mosaic
        and geometry_combinations
        and len(geometry_combinations[0].get("rows", [])) > 1
    ):
        raise EventDatasetError(
            "No single Sentinel-2 acquisition reached the AOI coverage target, "
            "and multi-date mosaicking is disabled."
        )

    # Detailed cloud-mask evaluation is expensive. Evaluate only dates that
    # occur in the best minimum-date geometry combinations.
    candidate_by_date = {row["date"]: row for row in candidates}
    dates_to_evaluate: list[date_type] = []
    for combination in geometry_combinations:
        for row in combination["rows"]:
            value = row["date"]
            if value not in dates_to_evaluate:
                dates_to_evaluate.append(value)

    evaluated_by_date: dict[date_type, dict[str, Any]] = {}
    for index, acquisition_date in enumerate(dates_to_evaluate, start=1):
        print(
            f"    S2 acquisition detail {index}/{len(dates_to_evaluate)}: "
            f"{acquisition_date.isoformat()}"
        )
        evaluated_by_date[acquisition_date] = _evaluate_candidate_aoi_cloud(
            candidate_by_date[acquisition_date],
            normalized_bbox,
            max_cloud_cover=max_cloud_cover,
            cloud_probability_threshold=float(cloud_probability_threshold),
            excellent_aoi_coverage=float(excellent_aoi_coverage),
            preferred_aoi_coverage=float(preferred_aoi_coverage),
            minimum_aoi_coverage=float(minimum_aoi_coverage),
            aoi_edge_buffer_meters=float(aoi_edge_buffer_meters),
            multi_tile_coverage_target=float(coverage_target),
        )

    item_lookup = _s2_item_lookup(candidates)
    detailed_combinations: list[dict[str, Any]] = []
    best_retained_coverage = 0.0
    for geometry_record in geometry_combinations:
        rows = [
            evaluated_by_date[row["date"]]
            for row in geometry_record["rows"]
            if row["date"] in evaluated_by_date
        ]
        if not rows or any(not row.get("selected_l2a_item_ids") for row in rows):
            continue
        combined_coverage = _s2_combined_selected_item_coverage(
            rows,
            item_lookup,
            normalized_bbox,
        )
        best_retained_coverage = max(best_retained_coverage, combined_coverage)
        if combined_coverage + 1e-9 < float(coverage_target):
            continue

        cloud_values = [
            float(row["aoi_cloud_fraction"])
            for row in rows
            if isinstance(row.get("aoi_cloud_fraction"), (int, float))
        ]
        cloud_weights = [
            max(float(row.get("aoi_coverage_percent") or 0.0), 1e-9)
            for row in rows
            if isinstance(row.get("aoi_cloud_fraction"), (int, float))
        ]
        weighted_cloud = (
            sum(value * weight for value, weight in zip(cloud_values, cloud_weights))
            / sum(cloud_weights)
            if cloud_values and cloud_weights
            else None
        )
        max_scene_cloud_values = [
            float(row["max_selected_tile_cloud_fraction"])
            for row in rows
            if isinstance(row.get("max_selected_tile_cloud_fraction"), (int, float))
        ]
        max_scene_cloud = max(max_scene_cloud_values) if max_scene_cloud_values else None
        all_pass = bool(rows) and all(
            row.get("all_selected_tiles_pass_cloud_threshold") is True
            for row in rows
        )
        deltas = [(row["date"] - target).days for row in rows]
        detailed_combinations.append(
            {
                "rows": rows,
                "coverage_percent": combined_coverage,
                "weighted_cloud_fraction": weighted_cloud,
                "max_selected_tile_cloud_fraction": max_scene_cloud,
                "all_selected_tiles_pass_cloud_threshold": all_pass,
                "max_abs_delta_days": max(abs(value) for value in deltas),
                "sum_abs_delta_days": sum(abs(value) for value in deltas),
                "selection_algorithm": geometry_record["selection_algorithm"],
            }
        )

    if not detailed_combinations:
        raise EventDatasetError(
            "Sentinel-2 geometry combinations were found, but no detailed "
            f"product combination retained {float(coverage_target):.2f}% AOI "
            f"coverage. Best retained detailed combination reached "
            f"{best_retained_coverage:.2f}%."
        )

    detailed_combinations.sort(
        key=lambda record: (
            0 if record["all_selected_tiles_pass_cloud_threshold"] else 1,
            float(record["max_selected_tile_cloud_fraction"])
            if isinstance(record.get("max_selected_tile_cloud_fraction"), (int, float))
            else 1e9,
            float(record["weighted_cloud_fraction"])
            if isinstance(record.get("weighted_cloud_fraction"), (int, float))
            else 1e9,
            int(record["max_abs_delta_days"]),
            int(record["sum_abs_delta_days"]),
            len(record["rows"]),
            sum(int(row.get("selected_tile_count") or 0) for row in record["rows"]),
            -float(record["coverage_percent"]),
        )
    )
    selected_combo = detailed_combinations[0]
    selected_rows = sorted(
        selected_combo["rows"],
        key=lambda row: (
            abs((row["date"] - target).days),
            0 if row["date"] <= target else 1,
            float(row.get("aoi_cloud_fraction"))
            if isinstance(row.get("aoi_cloud_fraction"), (int, float))
            else 1e9,
            row["date"].toordinal(),
        ),
    )
    primary = selected_rows[0]
    primary_date = primary["date"]

    acquisitions: list[dict[str, Any]] = []
    flat_item_ids: list[str] = []
    flat_tiles: list[str] = []
    for priority, row in enumerate(selected_rows):
        item_ids = [str(value) for value in row.get("selected_l2a_item_ids", []) if value]
        tiles = [str(value) for value in row.get("selected_mgrs_tiles", []) if value]
        flat_item_ids.extend(value for value in item_ids if value not in flat_item_ids)
        flat_tiles.extend(value for value in tiles if value not in flat_tiles)
        acquisitions.append(
            {
                "priority": priority,
                "date": row["date"].isoformat(),
                "delta_days": int((row["date"] - target).days),
                "selected_l2a_item_ids": item_ids,
                "selected_mgrs_tiles": tiles,
                "selected_tile_count": len(item_ids),
                "standalone_coverage_percent": float(row.get("aoi_coverage_percent") or 0.0),
                "weighted_cloud_fraction": row.get("aoi_cloud_fraction"),
                "max_selected_tile_cloud_fraction": row.get("max_selected_tile_cloud_fraction"),
                "all_selected_tiles_pass_cloud_threshold": row.get(
                    "all_selected_tiles_pass_cloud_threshold"
                ),
            }
        )

    return {
        "target_date": target.isoformat(),
        "selected_date": primary_date.isoformat(),
        "selected_dates": [row["date"].isoformat() for row in selected_rows],
        "delta_days": int((primary_date - target).days),
        "multi_date_selection": len(selected_rows) > 1,
        "selected_acquisition_count": len(selected_rows),
        "acquisitions": acquisitions,
        "selected_l2a_item_id": flat_item_ids[0] if len(flat_item_ids) == 1 else None,
        "selected_l2a_item_ids": flat_item_ids,
        "selected_l2a_item_ids_by_date": {
            row["date"]: list(row["selected_l2a_item_ids"])
            for row in acquisitions
        },
        "selected_mgrs_tile": flat_tiles[0] if len(flat_tiles) == 1 else None,
        "selected_mgrs_tiles": flat_tiles,
        "selected_tile_count": len(flat_item_ids),
        "coverage_target_percent": float(coverage_target),
        "coverage_percent": float(selected_combo["coverage_percent"]),
        "weighted_cloud_fraction": selected_combo["weighted_cloud_fraction"],
        "max_selected_tile_cloud_fraction": selected_combo[
            "max_selected_tile_cloud_fraction"
        ],
        "all_selected_tiles_pass_cloud_threshold": selected_combo[
            "all_selected_tiles_pass_cloud_threshold"
        ],
        "max_cloud_cover_percent": max_cloud_cover,
        "selection_algorithm": selected_combo["selection_algorithm"],
        "selection_reason": (
            "single cloud-aware Sentinel-2 acquisition reached the AOI target"
            if len(selected_rows) == 1
            else "minimum cloud-aware set of complementary nearby Sentinel-2 "
                 "acquisition dates reached the AOI target"
        ),
    }

def plan_event_dataset(
    event_path: str | Path,
    *,
    baseline_days_before: int = 180,
    baseline_search_days: int = 45,
    pre_event_search_days: int = 15,
    post_event_search_days: int = 15,
    current_start: DateValue = DEFAULT_CURRENT_START,
    current_end: DateValue = DEFAULT_CURRENT_END,
    max_cloud_cover: float | None = DEFAULT_MAX_CLOUD_COVER,
    cloud_probability_threshold: float = DEFAULT_CLOUD_PROBABILITY_THRESHOLD,
    cloud_detail_candidates: int = DEFAULT_CLOUD_DETAIL_CANDIDATES,
    excellent_aoi_coverage: float = DEFAULT_EXCELLENT_AOI_COVERAGE,
    preferred_aoi_coverage: float = DEFAULT_PREFERRED_AOI_COVERAGE,
    minimum_aoi_coverage: float = DEFAULT_MINIMUM_AOI_COVERAGE,
    aoi_edge_buffer_meters: float = DEFAULT_AOI_EDGE_BUFFER_METERS,
    multi_tile_coverage_target: float = DEFAULT_MULTI_TILE_COVERAGE_TARGET,
) -> dict[str, Any]:
    """Select four cloud-aware dates for one EMSR AOI."""
    event = load_emsr_event(event_path)
    event_date = event["event_date"]
    bbox = event["bbox"]

    normalized_current_start = _normalize_date(current_start)
    normalized_current_end = _normalize_date(current_end)
    if normalized_current_start > normalized_current_end:
        raise ValueError("current_start must not be after current_end.")

    coverage_values = (
        float(minimum_aoi_coverage),
        float(preferred_aoi_coverage),
        float(excellent_aoi_coverage),
    )
    if not (0.0 <= coverage_values[0] <= coverage_values[1] <= coverage_values[2] <= 100.0):
        raise ValueError(
            "Coverage thresholds must satisfy 0 <= minimum <= preferred <= excellent <= 100."
        )
    if float(aoi_edge_buffer_meters) < 0.0:
        raise ValueError("aoi_edge_buffer_meters must be >= 0.")
    if not 0.0 < float(multi_tile_coverage_target) <= 100.0:
        raise ValueError("multi_tile_coverage_target must be in (0, 100].")

    baseline_target = event_date - timedelta(days=int(baseline_days_before))
    baseline_start = baseline_target - timedelta(days=int(baseline_search_days))
    baseline_end = baseline_target + timedelta(days=int(baseline_search_days))
    pre_start = event_date - timedelta(days=int(pre_event_search_days))
    pre_end = event_date - timedelta(days=1)
    post_start = event_date + timedelta(days=1)
    post_end = event_date + timedelta(days=int(post_event_search_days))

    print("\nPlanning EMSR Sentinel-2 AOI dataset")
    print("------------------------------------")
    print(f"Event:       {event['event_code']} - {event['event_name']}")
    print(f"AOI:         {event['aoi_code']} - {event['aoi_name']}")
    print(f"Event date:  {event_date.isoformat()}")
    print(f"BBox:        {bbox}")

    role_specs = {
        "baseline": (baseline_start, baseline_end, baseline_target, "nearest"),
        "pre_event": (pre_start, pre_end, pre_end, "latest"),
        "post_event": (post_start, post_end, post_start, "earliest"),
        "current": (
            normalized_current_start,
            normalized_current_end,
            normalized_current_end,
            "latest",
        ),
    }

    selections: dict[str, dict[str, Any]] = {}
    for index, (role, spec) in enumerate(role_specs.items(), start=1):
        search_start, search_end, target, prefer = spec
        print(f"\n{index}/4 Searching {role}...")
        candidates = _search_combined_candidates(bbox, search_start, search_end)
        selected = _select_best_candidate(
            candidates,
            bbox,
            target,
            prefer=prefer,
            max_cloud_cover=max_cloud_cover,
            label=role,
            cloud_probability_threshold=cloud_probability_threshold,
            cloud_detail_candidates=cloud_detail_candidates,
            excellent_aoi_coverage=excellent_aoi_coverage,
            preferred_aoi_coverage=preferred_aoi_coverage,
            minimum_aoi_coverage=minimum_aoi_coverage,
            aoi_edge_buffer_meters=aoi_edge_buffer_meters,
            multi_tile_coverage_target=multi_tile_coverage_target,
        )
        selections[role] = _selection_record(
            selected,
            event_date=event_date,
            search_start=search_start,
            search_end=search_end,
            candidate_count=len(candidates),
            target_date=baseline_target if role == "baseline" else None,
        )

    print("\nSelected dates")
    print("--------------")
    for role, row in selections.items():
        offset = int(row["days_from_event"])
        sign = "+" if offset > 0 else ""
        cloud_value = row.get("aoi_cloud_fraction")
        if isinstance(cloud_value, (int, float)):
            cloud_text = f"AOI cloudy pixels {cloud_value:.2f}%"
        else:
            fallback = row.get("selected_item_stac_cloud_cover")
            cloud_text = (
                f"STAC cloud {fallback:.2f}%"
                if isinstance(fallback, (int, float))
                else "cloud unavailable"
            )
        coverage_value = row.get("aoi_coverage_percent")
        coverage_text = (
            f"AOI coverage {float(coverage_value):.2f}% [{row.get('coverage_tier')}]"
            if isinstance(coverage_value, (int, float))
            else "AOI coverage unavailable"
        )
        size_gb = float(row.get("selected_raw_size_bytes") or 0) / (1024**3)
        tile_count = int(row.get("selected_tile_count") or 0)
        print(
            f"{role:>10}: {row['date']} ({sign}{offset} days, "
            f"{coverage_text}, {cloud_text}, tiles {tile_count}, retained raw ~{size_gb:.2f} GB)"
        )

    return {
        "event_code": event["event_code"],
        "event_name": event["event_name"],
        "category": event["category"],
        "subcategory": event["subcategory"],
        "event_time": event["event_time"],
        "event_date": event_date.isoformat(),
        "aoi_code": event["aoi_code"],
        "aoi_name": event["aoi_name"],
        "bbox": bbox,
        "source_json": str(event["source_json"]),
        "selections": selections,
        "selection_policy": {
            "baseline_days_before": int(baseline_days_before),
            "baseline_search_days": int(baseline_search_days),
            "pre_event_search_days": int(pre_event_search_days),
            "post_event_search_days": int(post_event_search_days),
            "current_start": normalized_current_start.isoformat(),
            "current_end": normalized_current_end.isoformat(),
            "max_cloud_cover": max_cloud_cover,
            "cloud_probability_threshold": float(cloud_probability_threshold),
            "cloud_detail_candidates": int(cloud_detail_candidates),
            "excellent_aoi_coverage": float(excellent_aoi_coverage),
            "preferred_aoi_coverage": float(preferred_aoi_coverage),
            "minimum_aoi_coverage": float(minimum_aoi_coverage),
            "aoi_edge_buffer_meters": float(aoi_edge_buffer_meters),
            "multi_tile_coverage_target": float(multi_tile_coverage_target),
            "quality_policy": (
                "Rank the UNION of real Sentinel-2 footprints over the AOI before cloud quality. "
                "If one tile reaches the union target, keep the best single product; otherwise "
                "solve for the minimum distinct-MGRS tile set reaching the target. Within equal "
                "tile-count solutions, prefer per-tile cloud quality, buffered AOI coverage, "
                "higher union coverage, then smaller retained download size."
            ),
            "raw_item_policy": (
                "Use one L2A product when one footprint reaches the AOI union-coverage target; "
                "otherwise choose the minimum distinct-MGRS tile set whose footprint union reaches "
                "the target. Evaluate cloud quality per selected tile, download matching L1C B10 "
                "for every selected tile, and mosaic the selected set into one COMBINED stack on "
                "the frozen AOI reference grid."
            ),
        },
    }



def _combined_stack_paths(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*_stack.tif")
        if path.is_file()
        and "combined" in path.name.lower()
        and "spectral_indices" not in path.name.lower()
    )


def _target_grid_from_stack(stack_path: Path) -> dict[str, Any]:
    with rasterio.open(stack_path) as src:
        if src.crs is None:
            raise EventDatasetError(
                f"Packaged Sentinel-2 stack has no CRS: {stack_path}"
            )
        return normalize_target_grid(
            {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "resolution_m": abs(float(src.transform.a)),
            }
        )


def _write_reference_grid(
    reference_path: Path,
    *,
    grid: dict[str, Any],
    bbox: list[float],
    source: str,
) -> Path:
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "purpose": (
            "Frozen cross-sensor pixel grid for this EMSR AOI. Every Sentinel-2 "
            "date and every paired Sentinel-1 raster must have exactly the same "
            "CRS, affine transform, width and height."
        ),
        "bbox_epsg4326": [float(value) for value in bbox],
        "grid_fingerprint": target_grid_fingerprint(grid),
        "grid": target_grid_to_jsonable(grid),
        "source": source,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    reference_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reference_path


def _load_or_create_reference_grid(
    aoi_root: Path,
    bbox: list[float],
    *,
    resolution_m: float = DEFAULT_TARGET_RESOLUTION_M,
) -> tuple[dict[str, Any], Path, str]:
    """
    Freeze one exact grid per EMSR/AOI.

    If older packages already exist, their first stack becomes the reference
    so new dates line up with the data already on disk.  Otherwise the grid is
    deterministically derived from the AOI bbox at 10 m in local UTM.
    """
    reference_path = aoi_root / REFERENCE_GRID_FILENAME

    if reference_path.is_file():
        try:
            payload = json.loads(reference_path.read_text(encoding="utf-8"))
            grid_payload = payload.get("grid", payload)
            grid = normalize_target_grid(grid_payload)
        except Exception as exc:
            raise EventDatasetError(
                f"Invalid {REFERENCE_GRID_FILENAME}: {reference_path}: {exc}"
            ) from exc

        stored_bbox = payload.get("bbox_epsg4326")
        if isinstance(stored_bbox, list) and len(stored_bbox) == 4:
            if any(
                abs(float(a) - float(b)) > 1e-10
                for a, b in zip(stored_bbox, bbox)
            ):
                raise EventDatasetError(
                    f"Existing {REFERENCE_GRID_FILENAME} belongs to a different bbox: "
                    f"{stored_bbox} != {bbox}"
                )
        return grid, reference_path, "existing_reference_grid"

    existing_stacks = _combined_stack_paths(aoi_root)
    if existing_stacks:
        grid = _target_grid_from_stack(existing_stacks[0])
        source = f"existing_stack:{existing_stacks[0]}"
    else:
        grid = build_target_grid(
            bbox=bbox,
            resolution_m=float(resolution_m),
            target_epsg=None,
        )
        source = "bbox_derived_local_utm"

    _write_reference_grid(
        reference_path,
        grid=grid,
        bbox=bbox,
        source=source,
    )
    return grid, reference_path, source


def _stack_alignment_record(
    stack_path: Path,
    reference_grid: dict[str, Any],
) -> dict[str, Any]:
    actual = _target_grid_from_stack(stack_path)
    reference = normalize_target_grid(reference_grid)
    aligned = target_grids_equal(actual, reference)
    return {
        "stack": str(stack_path),
        "aligned": bool(aligned),
        "actual_grid_fingerprint": target_grid_fingerprint(actual),
        "reference_grid_fingerprint": target_grid_fingerprint(reference),
        "crs_matches": actual["crs"] == reference["crs"],
        "transform_matches": actual["transform"] == reference["transform"],
        "width_matches": actual["width"] == reference["width"],
        "height_matches": actual["height"] == reference["height"],
    }


def _rewrite_stack_to_reference_grid(
    stack_path: Path,
    reference_grid: dict[str, Any],
) -> None:
    """Reproject an already-packaged stack to the frozen AOI grid in-place."""
    grid = normalize_target_grid(reference_grid)
    temp_path = stack_path.with_name(stack_path.stem + ".aligning.tmp.tif")

    try:
        with rasterio.open(stack_path) as src:
            if src.crs is None:
                raise EventDatasetError(
                    f"Cannot align stack without CRS: {stack_path}"
                )

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                crs=grid["crs"],
                transform=grid["transform"],
                width=grid["width"],
                height=grid["height"],
                compress=profile.get("compress") or "deflate",
                tiled=True,
                BIGTIFF="IF_SAFER",
            )

            dataset_tags = src.tags()
            descriptions = list(src.descriptions)
            band_tags = [src.tags(index) for index in range(1, src.count + 1)]

            with rasterio.open(temp_path, "w", **profile) as dst:
                for band_index in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, band_index),
                        destination=rasterio.band(dst, band_index),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=grid["transform"],
                        dst_crs=grid["crs"],
                        dst_nodata=src.nodata,
                        resampling=Resampling.nearest,
                    )
                    if descriptions[band_index - 1]:
                        dst.set_band_description(
                            band_index, descriptions[band_index - 1]
                        )
                    if band_tags[band_index - 1]:
                        dst.update_tags(
                            band_index,
                            **band_tags[band_index - 1],
                        )

                if dataset_tags:
                    dst.update_tags(**dataset_tags)
                dst.update_tags(
                    pixel_grid_alignment="emsr_reference_grid",
                    target_grid_fingerprint=target_grid_fingerprint(grid),
                )

        temp_path.replace(stack_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _ensure_root_alignment(
    root: Path,
    reference_grid: dict[str, Any],
    *,
    repair: bool,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    repaired: list[str] = []

    for stack_path in _combined_stack_paths(root):
        record = _stack_alignment_record(stack_path, reference_grid)
        if not record["aligned"] and repair:
            _rewrite_stack_to_reference_grid(stack_path, reference_grid)
            repaired.append(str(stack_path))
            record = _stack_alignment_record(stack_path, reference_grid)
            record["repaired"] = True
        else:
            record["repaired"] = False
        records.append(record)

    misaligned = [row for row in records if not row["aligned"]]
    return {
        "aligned": not misaligned,
        "stack_count": len(records),
        "repaired_count": len(repaired),
        "repaired_stacks": repaired,
        "misaligned_count": len(misaligned),
        "records": records,
        "grid_fingerprint": target_grid_fingerprint(reference_grid),
    }


def _update_stack_metadata_grid_fields(
    root: Path,
    reference_grid: dict[str, Any],
) -> None:
    grid = normalize_target_grid(reference_grid)
    fingerprint = target_grid_fingerprint(grid)
    for metadata_path in root.rglob("*_stack_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        metadata.update(
            {
                "target_crs": str(grid["crs"]),
                "target_resolution_m": float(grid["resolution_m"]),
                "target_width": int(grid["width"]),
                "target_height": int(grid["height"]),
                "target_transform": [
                    float(value) for value in list(grid["transform"])[:6]
                ],
                "target_bounds": grid["bounds"],
                "target_grid_fingerprint": fingerprint,
                "pixel_grid_policy": "emsr_frozen_reference_grid",
            }
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _contains_combined_stack(date_dir: Path) -> bool:
    if not date_dir.is_dir():
        return False
    return any(
        "combined" in path.name.lower()
        and path.suffix.lower() in {".tif", ".tiff"}
        for path in date_dir.rglob("*")
        if path.is_file()
    )


def _find_workspace_package_date_dir(workspace: Path, acquisition_date: str) -> Path:
    expected = workspace / "packages" / "sentinel-2" / acquisition_date
    if expected.is_dir():
        return expected

    matches = sorted(
        path
        for path in workspace.rglob(acquisition_date)
        if path.is_dir()
        and path.parent.name.lower() in {"sentinel-2", "sentinel_2"}
        and path.parent.parent.name.lower() == "packages"
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise EventDatasetError(
            "Sentinel-2 download completed but the packaged date directory "
            f"could not be found for {acquisition_date} under {workspace}."
        )
    raise EventDatasetError(
        f"More than one package directory was found for {acquisition_date}:\n  - "
        + "\n  - ".join(str(path) for path in matches)
    )


def _merge_package_date_into_aoi(
    source_date_dir: Path,
    target_date_dir: Path,
    *,
    overwrite: bool,
) -> list[Path]:
    target_date_dir.mkdir(parents=True, exist_ok=True)
    moved: list[Path] = []

    for source in sorted(source_date_dir.iterdir()):
        target = target_date_dir / source.name
        if target.exists():
            if not overwrite:
                raise FileExistsError(f"Target package already exists: {target}")
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(source), str(target))
        moved.append(target)

    try:
        source_date_dir.rmdir()
    except OSError:
        pass
    return moved


def _refresh_moved_package_metadata(target_date_dir: Path) -> None:
    for metadata_path in target_date_dir.rglob("*_stack_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        stack_candidates = sorted(
            path
            for path in metadata_path.parent.glob("*_stack.tif")
            if "spectral_indices" not in path.name.lower()
        )
        if len(stack_candidates) == 1:
            metadata["output_tif"] = str(stack_candidates[0].resolve())
        metadata["event_dataset_location"] = str(metadata_path.parent.resolve())
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _aoi_output_root(
    events_output_dir: str | Path,
    event_code: str,
    aoi_code: str,
) -> Path:
    return (
        Path(events_output_dir).expanduser().resolve()
        / _sanitize_event_code(event_code)
        / _sanitize_aoi_code(aoi_code)
    )


def _event_s1_pair_candidates(target_date_dir: Path) -> list[Path]:
    pair_root = target_date_dir / "sentinel-1"
    if not pair_root.is_dir():
        return []
    return sorted(
        path
        for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
        for path in pair_root.rglob(pattern)
        if path.is_file()
    )


def _verify_s1_pair_raster(
    path: Path,
    reference_grid: dict[str, Any],
) -> dict[str, Any]:
    record = _stack_alignment_record(path, reference_grid)
    with rasterio.open(path) as src:
        record["band_count"] = int(src.count)
        record["band_names"] = [value for value in src.descriptions]
        record["vv_vh_layout"] = bool(
            src.count == 2 and src.descriptions == ("VV", "VH")
        )
    record["valid_pair"] = bool(record["aligned"] and record["vv_vh_layout"])
    return record


def _aoi_sentinel1_pairs_complete(
    events_output_dir: str | Path,
    event_code: str,
    aoi_code: str,
) -> bool:
    """Return True when every planned S2 date has one aligned S1 VV/VH pair."""
    aoi_root = _aoi_output_root(events_output_dir, event_code, aoi_code)
    manifest_path = aoi_root / "event_manifest.json"
    reference_path = aoi_root / REFERENCE_GRID_FILENAME
    if not manifest_path.is_file() or not reference_path.is_file():
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
        reference_grid = normalize_target_grid(reference_payload["grid"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False

    selections = manifest.get("selections")
    if not isinstance(selections, dict):
        return False

    expected_dates = []
    for role in ("baseline", "pre_event", "post_event", "current"):
        row = selections.get(role)
        if not isinstance(row, dict) or not row.get("date"):
            return False
        expected_dates.append(str(row["date"]))

    for s2_date in expected_dates:
        candidates = _event_s1_pair_candidates(aoi_root / s2_date)
        if not candidates:
            return False
        if not any(
            _verify_s1_pair_raster(path, reference_grid).get("valid_pair")
            for path in candidates
        ):
            return False

    return True


def download_event_sentinel1_pairs(
    plan: dict[str, Any],
    *,
    events_output_dir: str | Path = "output/packages/events",
    work_dir: str | Path = "output/_event_work",
    search_days: int = 12,
    coverage_target: float = 98.0,
    minimum_packaged_coverage: float = 95.0,
    threads: int = 4,
    overwrite: bool = False,
    verbose: bool = True,
    keep_work_dir: bool = False,
) -> dict[str, Any]:
    """
    Add one Sentinel-1 GRD VV/VH package for each planned Sentinel-2 event date.

    Sentinel-1 dates are allowed to differ from Sentinel-2 dates. For each S2
    date the closest S1 acquisition within ``search_days`` is selected, but
    only if one internally consistent acquisition pass reaches the requested
    footprint-union coverage. The S1 package is then reprojected/mosaicked onto
    the exact frozen AOI grid already used by Sentinel-2.
    """
    event_code = _sanitize_event_code(str(plan["event_code"]))
    aoi_code = _sanitize_aoi_code(str(plan.get("aoi_code") or "AOI01"))
    bbox = _normalize_bbox(plan["bbox"])
    aoi_root = _aoi_output_root(events_output_dir, event_code, aoi_code)
    if not aoi_root.is_dir():
        raise EventDatasetError(
            "Sentinel-2 event output must exist before Sentinel-1 pairing: "
            f"{aoi_root}"
        )

    reference_path = aoi_root / REFERENCE_GRID_FILENAME
    if not reference_path.is_file():
        raise EventDatasetError(
            f"Missing AOI reference grid required for S1/S2 pairing: {reference_path}"
        )
    try:
        reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
        reference_grid = normalize_target_grid(reference_payload["grid"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise EventDatasetError(
            f"Could not read AOI reference grid {reference_path}: {exc}"
        ) from exc

    workspace_root = (
        Path(work_dir).expanduser().resolve()
        / event_code
        / aoi_code
        / "sentinel1_pairs"
    )
    results: dict[str, Any] = {}

    for role in ("baseline", "pre_event", "post_event", "current"):
        selection = plan["selections"][role]
        s2_date = str(selection["date"])
        target_date_dir = aoi_root / s2_date
        s2_stacks = _combined_stack_paths(target_date_dir)
        if not s2_stacks:
            raise EventDatasetError(
                f"Cannot pair Sentinel-1: no Sentinel-2 COMBINED stack exists for "
                f"{event_code}/{aoi_code}/{s2_date}."
            )
        s2_stack = s2_stacks[0]

        s2_alignment = _stack_alignment_record(s2_stack, reference_grid)
        if not s2_alignment["aligned"]:
            raise EventDatasetError(
                f"Sentinel-2 reference stack is not on the frozen grid: {s2_stack}"
            )

        existing_candidates = _event_s1_pair_candidates(target_date_dir)
        if existing_candidates and not overwrite:
            valid_existing = [
                (path, _verify_s1_pair_raster(path, reference_grid))
                for path in existing_candidates
            ]
            valid_existing = [row for row in valid_existing if row[1]["valid_pair"]]
            if valid_existing:
                path, verification = valid_existing[0]
                if verbose:
                    print(
                        f"S1 pair already exists for {event_code}/{aoi_code}/{s2_date}; "
                        "exact grid match verified."
                    )
                results[role] = {
                    "status": "skipped_existing",
                    "sentinel2_date": s2_date,
                    "sentinel2_stack": str(s2_stack),
                    "sentinel1_package_tif": str(path),
                    "pixel_grid_alignment": verification,
                }
                continue

        if overwrite:
            for path in existing_candidates:
                path.unlink(missing_ok=True)

        role_workspace = workspace_root / role
        download_root = role_workspace / "downloads"
        pair_result = get_s1_for_s2(
            bbox,
            s2_date,
            s2_stack=s2_stack,
            search_days=int(search_days),
            coverage_target=float(coverage_target),
            minimum_packaged_coverage=float(minimum_packaged_coverage),
            output_dir=str(download_root),
            threads=int(threads),
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            cleanup_sources=True,
        )

        package_value = pair_result.get("sentinel1_package_tif")
        if not package_value:
            raise EventDatasetError(
                f"Sentinel-1 package path missing for {event_code}/{aoi_code}/{s2_date}."
            )
        package_path = Path(str(package_value)).expanduser().resolve()
        if not package_path.is_file():
            raise EventDatasetError(
                f"Sentinel-1 package file does not exist: {package_path}"
            )

        s1_date = str(pair_result.get("selected_sentinel1_date") or "unknown-date")
        final_root = target_date_dir / "sentinel-1"
        final_root.mkdir(parents=True, exist_ok=True)
        final_path = final_root / (
            f"S1_GRD_{s1_date}_aligned_to_S2_{s2_date}.tif"
        )
        if final_path.exists():
            if overwrite:
                final_path.unlink()
            else:
                raise EventDatasetError(
                    f"Sentinel-1 event output already exists: {final_path}"
                )
        shutil.move(str(package_path), str(final_path))

        verification = _verify_s1_pair_raster(final_path, reference_grid)
        if not verification["valid_pair"]:
            final_path.unlink(missing_ok=True)
            raise EventDatasetError(
                "Sentinel-1 event package failed exact cross-sensor grid "
                f"verification: {final_path}"
            )

        pair_result["sentinel1_package_tif"] = str(final_path)
        pair_result["pixel_grid_alignment_verified"] = True
        results[role] = {
            "status": "downloaded",
            "sentinel2_date": s2_date,
            "sentinel2_stack": str(s2_stack),
            "sentinel1_date": s1_date,
            "sentinel1_date_delta_days": pair_result.get(
                "sentinel1_date_delta_days"
            ),
            "sentinel1_package_tif": str(final_path),
            "selected_sentinel1_item_ids": pair_result.get(
                "selected_sentinel1_item_ids", []
            ),
            "sentinel1_coverage_selection": pair_result.get(
                "sentinel1_coverage_selection"
            ),
            "pixel_grid_alignment": verification,
            "download_result": pair_result,
        }

        if not keep_work_dir:
            shutil.rmtree(role_workspace, ignore_errors=True)

    pair_manifest = {
        "schema_version": 1,
        "event_code": event_code,
        "aoi_code": aoi_code,
        "bbox_epsg4326": bbox,
        "reference_grid_json": str(reference_path),
        "reference_grid_fingerprint": target_grid_fingerprint(reference_grid),
        "coverage_target_percent": float(coverage_target),
        "minimum_packaged_coverage_percent": float(minimum_packaged_coverage),
        "search_days": int(search_days),
        "policy": (
            "No cloud filtering. For each Sentinel-2 event date, choose the "
            "closest Sentinel-1 GRD date whose single acquisition pass reaches "
            "the footprint-union coverage target, download only that minimum "
            "scene set, mosaic VV/VH, and write it to the exact frozen S1/S2 grid."
        ),
        "pairs": results,
    }
    pair_manifest_path = aoi_root / "sentinel1_pairs.json"
    pair_manifest_path.write_text(
        json.dumps(pair_manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    event_manifest_path = aoi_root / "event_manifest.json"
    if event_manifest_path.is_file():
        try:
            event_manifest = json.loads(
                event_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            event_manifest = {}
        event_manifest["sentinel1_pairs"] = results
        event_manifest["sentinel1_pairs_manifest"] = str(pair_manifest_path)
        event_manifest["cross_sensor_pixel_alignment_policy"] = (
            "Paired Sentinel-1 and Sentinel-2 rasters use exactly the same CRS, "
            "affine transform, width and height. Therefore [row, column] maps to "
            "the same target-grid ground cell in both missions."
        )
        event_manifest_path.write_text(
            json.dumps(event_manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    if not keep_work_dir:
        shutil.rmtree(workspace_root, ignore_errors=True)

    return {
        "status": "completed",
        "event_code": event_code,
        "aoi_code": aoi_code,
        "sentinel1_pairs_manifest": pair_manifest_path,
        "reference_grid_fingerprint": target_grid_fingerprint(reference_grid),
        "pairs": results,
    }


def download_event_dataset(
    plan: dict[str, Any],
    *,
    events_output_dir: str | Path = "output/packages/events",
    work_dir: str | Path = "output/_event_work",
    threads: int = 4,
    overwrite: bool = False,
    verbose: bool = True,
    keep_work_dir: bool = False,
    repair_misaligned_existing: bool = True,
) -> dict[str, Any]:
    """Download the four planned acquisitions for one EMSR AOI."""
    event_code = _sanitize_event_code(str(plan["event_code"]))
    aoi_code = _sanitize_aoi_code(str(plan.get("aoi_code") or "AOI01"))
    bbox = _normalize_bbox(plan["bbox"])

    aoi_root = _aoi_output_root(events_output_dir, event_code, aoi_code)
    aoi_root.mkdir(parents=True, exist_ok=True)

    reference_grid, reference_grid_path, reference_grid_source = (
        _load_or_create_reference_grid(
            aoi_root,
            bbox,
            resolution_m=DEFAULT_TARGET_RESOLUTION_M,
        )
    )
    initial_alignment = _ensure_root_alignment(
        aoi_root,
        reference_grid,
        repair=bool(repair_misaligned_existing),
    )
    if not initial_alignment["aligned"]:
        raise EventDatasetError(
            "Existing Sentinel-2 packages are not aligned to the AOI reference "
            f"grid. See {reference_grid_path}."
        )
    if initial_alignment["repaired_count"]:
        _update_stack_metadata_grid_fields(aoi_root, reference_grid)

    print(
        f"Reference grid: {reference_grid_path} | "
        f"{reference_grid["crs"]} | "
        f"{reference_grid["width"]}x{reference_grid["height"]} @ "
        f"{reference_grid["resolution_m"]:.1f} m | "
        f"id={target_grid_fingerprint(reference_grid)}"
    )

    workspace = (
        Path(work_dir).expanduser().resolve() / event_code / aoi_code
    )
    download_root = workspace / "downloads"
    results: dict[str, Any] = {}

    for role in ("baseline", "pre_event", "post_event", "current"):
        selection = plan["selections"][role]
        acquisition_date = str(selection["date"])
        target_date_dir = aoi_root / acquisition_date

        print("\n" + "=" * 78)
        print(f"{event_code} | {aoi_code} | {role} | {acquisition_date}")
        print("=" * 78)

        if _contains_combined_stack(target_date_dir) and not overwrite:
            date_alignment = _ensure_root_alignment(
                target_date_dir,
                reference_grid,
                repair=bool(repair_misaligned_existing),
            )
            if date_alignment["repaired_count"]:
                _update_stack_metadata_grid_fields(
                    target_date_dir, reference_grid
                )
            if not date_alignment["aligned"]:
                raise EventDatasetError(
                    f"Existing package is not aligned to the AOI reference grid: "
                    f"{target_date_dir}"
                )
            print("Package already exists and matches reference grid; skipping download.")
            results[role] = {
                "status": "skipped_existing",
                "date": acquisition_date,
                "output_dir": str(target_date_dir),
                "grid_alignment": date_alignment,
            }
            continue

        preferred_item_ids = [
            str(value) for value in selection.get("selected_l2a_item_ids", []) if value
        ]
        if not preferred_item_ids and selection.get("selected_l2a_item_id"):
            preferred_item_ids = [str(selection["selected_l2a_item_id"])]
        download_result = get_s2(
            bbox,
            acquisition_date,
            mission="COMBINED",
            assets=None,
            package=True,
            output_dir=str(download_root),
            clip=True,
            threads=int(threads),
            overwrite=overwrite,
            dry_run=False,
            verbose=verbose,
            preferred_l2a_item_ids=preferred_item_ids or None,
            single_largest_item=False,
            target_grid=reference_grid,
        )

        package_counts = download_result.get("package_counts", {})
        if int(package_counts.get("failed_dates", 0) or 0) > 0 or int(
            package_counts.get("failed_packages", 0) or 0
        ) > 0:
            raise EventDatasetError(
                f"Sentinel-2 packaging failed for {event_code}/{aoi_code}/"
                f"{acquisition_date}: {download_result.get('package_results', [])}"
            )
        incomplete_packages: list[str] = []
        for date_package_result in download_result.get("package_results", []):
            for package in date_package_result.get("packages", []):
                missing_bands = list(package.get("missing_bands") or [])
                missing_tile_sources = list(package.get("missing_tile_sources") or [])
                if missing_bands or missing_tile_sources:
                    incomplete_packages.append(
                        f"missing_bands={missing_bands}, "
                        f"missing_tile_sources={missing_tile_sources[:8]}"
                    )
        if incomplete_packages:
            raise EventDatasetError(
                "Sentinel-2 package is incomplete for the selected tile set: "
                + " | ".join(incomplete_packages)
            )

        source_date_dir = _find_workspace_package_date_dir(
            workspace,
            acquisition_date,
        )

        if target_date_dir.exists() and overwrite:
            shutil.rmtree(target_date_dir)

        moved = _merge_package_date_into_aoi(
            source_date_dir,
            target_date_dir,
            overwrite=overwrite,
        )
        _refresh_moved_package_metadata(target_date_dir)

        if not _contains_combined_stack(target_date_dir):
            raise EventDatasetError(
                "The final AOI date directory does not contain a "
                f"Sentinel-2 COMBINED stack: {target_date_dir}"
            )

        date_alignment = _ensure_root_alignment(
            target_date_dir,
            reference_grid,
            repair=True,
        )
        _update_stack_metadata_grid_fields(target_date_dir, reference_grid)
        if not date_alignment["aligned"]:
            raise EventDatasetError(
                "New Sentinel-2 package could not be aligned to the frozen AOI "
                f"reference grid: {target_date_dir}"
            )

        results[role] = {
            "status": "downloaded",
            "date": acquisition_date,
            "days_from_event": selection["days_from_event"],
            "selected_l2a_item_id": selection.get("selected_l2a_item_id"),
            "selected_l2a_item_ids": preferred_item_ids,
            "selected_mgrs_tile": selection.get("selected_mgrs_tile"),
            "selected_mgrs_tiles": selection.get("selected_mgrs_tiles", []),
            "selected_tile_count": selection.get("selected_tile_count", len(preferred_item_ids)),
            "selection_mode": selection.get("selection_mode"),
            "coverage_tier": selection.get("coverage_tier"),
            "aoi_coverage_percent": selection.get("aoi_coverage_percent"),
            "buffered_aoi_coverage_percent": selection.get("buffered_aoi_coverage_percent"),
            "aoi_cloud_fraction": selection.get("aoi_cloud_fraction"),
            "clear_aoi_percent": selection.get("clear_aoi_percent"),
            "output_dir": str(target_date_dir),
            "moved_entries": [str(path) for path in moved],
            "grid_alignment": date_alignment,
            "download_result": download_result,
        }

    source_json = Path(str(plan["source_json"]))
    if source_json.is_file():
        shutil.copy2(source_json, aoi_root / "bbox.json")

    final_alignment = _ensure_root_alignment(
        aoi_root,
        reference_grid,
        repair=bool(repair_misaligned_existing),
    )
    _update_stack_metadata_grid_fields(aoi_root, reference_grid)
    if not final_alignment["aligned"]:
        raise EventDatasetError(
            "AOI download finished, but one or more date stacks do not match "
            f"the frozen reference grid: {reference_grid_path}"
        )

    manifest = {
        **plan,
        "aoi_output_dir": str(aoi_root),
        "reference_grid_json": str(reference_grid_path),
        "reference_grid_source": reference_grid_source,
        "reference_grid_fingerprint": target_grid_fingerprint(reference_grid),
        "reference_grid": target_grid_to_jsonable(reference_grid),
        "pixel_alignment_policy": (
            "All Sentinel-2 COMBINED stacks for this AOI use the frozen grid. "
            "When Sentinel-1 pairing is enabled, VV/VH packages are also written "
            "to exactly the same CRS, affine transform, width and height so the "
            "same [row, column] addresses the same target-grid ground cell."
        ),
        "grid_alignment": final_alignment,
        "downloads": results,
    }
    manifest_path = aoi_root / "event_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    if not keep_work_dir:
        shutil.rmtree(workspace, ignore_errors=True)

    print("\nAOI dataset complete")
    print("--------------------")
    print(f"Event:    {event_code}")
    print(f"AOI:      {aoi_code}")
    print(f"Output:   {aoi_root}")
    print(f"Manifest: {manifest_path}")
    print(f"Grid:     {reference_grid_path}")
    print(
        "Alignment: "
        f"{final_alignment['stack_count']} stack(s), exact grid match = "
        f"{final_alignment['aligned']}"
    )

    return {
        "event_code": event_code,
        "aoi_code": aoi_code,
        "aoi_output_dir": aoi_root,
        "manifest_json": manifest_path,
        "reference_grid_json": reference_grid_path,
        "grid_alignment": final_alignment,
        "selections": plan["selections"],
        "downloads": results,
    }


def build_event_dataset(
    event_path: str | Path,
    *,
    download: bool = False,
    events_output_dir: str | Path = "output/packages/events",
    work_dir: str | Path = "output/_event_work",
    baseline_days_before: int = 180,
    baseline_search_days: int = 45,
    pre_event_search_days: int = 15,
    post_event_search_days: int = 15,
    current_start: DateValue = DEFAULT_CURRENT_START,
    current_end: DateValue = DEFAULT_CURRENT_END,
    max_cloud_cover: float | None = DEFAULT_MAX_CLOUD_COVER,
    cloud_probability_threshold: float = DEFAULT_CLOUD_PROBABILITY_THRESHOLD,
    cloud_detail_candidates: int = DEFAULT_CLOUD_DETAIL_CANDIDATES,
    excellent_aoi_coverage: float = DEFAULT_EXCELLENT_AOI_COVERAGE,
    preferred_aoi_coverage: float = DEFAULT_PREFERRED_AOI_COVERAGE,
    minimum_aoi_coverage: float = DEFAULT_MINIMUM_AOI_COVERAGE,
    aoi_edge_buffer_meters: float = DEFAULT_AOI_EDGE_BUFFER_METERS,
    multi_tile_coverage_target: float = DEFAULT_MULTI_TILE_COVERAGE_TARGET,
    include_sentinel1: bool = False,
    sentinel1_search_days: int = 12,
    sentinel1_coverage_target: float = 98.0,
    sentinel1_minimum_packaged_coverage: float = 95.0,
    threads: int = 4,
    overwrite: bool = False,
    verbose: bool = True,
    keep_work_dir: bool = False,
    repair_misaligned_existing: bool = True,
) -> dict[str, Any]:
    plan = plan_event_dataset(
        event_path,
        baseline_days_before=baseline_days_before,
        baseline_search_days=baseline_search_days,
        pre_event_search_days=pre_event_search_days,
        post_event_search_days=post_event_search_days,
        current_start=current_start,
        current_end=current_end,
        max_cloud_cover=max_cloud_cover,
        cloud_probability_threshold=cloud_probability_threshold,
        cloud_detail_candidates=cloud_detail_candidates,
        excellent_aoi_coverage=excellent_aoi_coverage,
        preferred_aoi_coverage=preferred_aoi_coverage,
        minimum_aoi_coverage=minimum_aoi_coverage,
        aoi_edge_buffer_meters=aoi_edge_buffer_meters,
        multi_tile_coverage_target=multi_tile_coverage_target,
    )

    if not download:
        print("\nPlan only. No full Sentinel-2 products were downloaded.")
        return {"status": "planned", **plan}

    download_result = download_event_dataset(
        plan,
        events_output_dir=events_output_dir,
        work_dir=work_dir,
        threads=threads,
        overwrite=overwrite,
        verbose=verbose,
        keep_work_dir=keep_work_dir,
        repair_misaligned_existing=repair_misaligned_existing,
    )

    if include_sentinel1:
        sentinel1_pairs = download_event_sentinel1_pairs(
            plan,
            events_output_dir=events_output_dir,
            work_dir=work_dir,
            search_days=int(sentinel1_search_days),
            coverage_target=float(sentinel1_coverage_target),
            minimum_packaged_coverage=float(
                sentinel1_minimum_packaged_coverage
            ),
            threads=threads,
            overwrite=overwrite,
            verbose=verbose,
            keep_work_dir=keep_work_dir,
        )
        download_result["sentinel1_pairs"] = sentinel1_pairs

    return {"status": "completed", **download_result}


def _discover_bbox_jsons(event_dir: Path) -> list[Path]:
    direct_aoi = sorted(
        path.resolve()
        for path in event_dir.glob("AOI*/bbox.json")
        if path.is_file()
    )
    if direct_aoi:
        return direct_aoi

    recursive = sorted(
        path.resolve()
        for path in event_dir.rglob("bbox.json")
        if path.is_file()
    )
    if recursive:
        return recursive

    direct_jsons = sorted(path.resolve() for path in event_dir.glob("*.json"))
    return direct_jsons


def discover_event_inputs(events_root: str | Path) -> list[dict[str, Any]]:
    """Discover every EMSR/AOI bbox JSON. Multiple AOIs are fully supported."""
    root = Path(events_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Events root directory does not exist: {root}")

    event_dirs = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and path.name.upper().startswith("EMSR")
        ),
        key=lambda path: _event_code_sort_key(path.name),
    )

    discovered: list[dict[str, Any]] = []
    for event_dir in event_dirs:
        bbox_jsons = _discover_bbox_jsons(event_dir)
        if not bbox_jsons:
            discovered.append(
                {
                    "folder_code": event_dir.name.upper(),
                    "event_dir": event_dir,
                    "status": "missing_bbox_json",
                    "bbox_json": None,
                }
            )
            continue

        for json_path in bbox_jsons:
            try:
                event = load_emsr_event(json_path)
            except Exception as exc:
                discovered.append(
                    {
                        "folder_code": event_dir.name.upper(),
                        "event_dir": event_dir,
                        "status": "invalid_event_json",
                        "bbox_json": json_path,
                        "error": str(exc),
                    }
                )
                continue

            discovered.append(
                {
                    "folder_code": event_dir.name.upper(),
                    "event_code": event["event_code"],
                    "event_name": event["event_name"],
                    "event_date": event["event_date"].isoformat(),
                    "aoi_code": event["aoi_code"],
                    "aoi_name": event["aoi_name"],
                    "event_dir": event_dir,
                    "bbox_json": json_path,
                    "status": "ready",
                }
            )

    return sorted(
        discovered,
        key=lambda row: (
            _event_code_sort_key(str(row.get("event_code") or row.get("folder_code") or "")),
            _aoi_code_sort_key(str(row.get("aoi_code") or "AOI9999")),
        ),
    )


def _manifest_root_is_complete(root: Path) -> bool:
    manifest_path = root / "event_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        selections = manifest.get("selections")
        if isinstance(selections, dict):
            complete = True
            for role in ("baseline", "pre_event", "post_event", "current"):
                role_data = selections.get(role)
                if not isinstance(role_data, dict) or not role_data.get("date"):
                    complete = False
                    break
                if not _contains_combined_stack(root / str(role_data["date"])):
                    complete = False
                    break
            if complete:
                return True

    packaged_dates = (
        [
            path
            for path in root.iterdir()
            if path.is_dir()
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.name)
            and _contains_combined_stack(path)
        ]
        if root.is_dir()
        else []
    )
    return len(packaged_dates) >= 4


def _aoi_dataset_is_complete(
    events_output_dir: str | Path,
    event_code: str,
    aoi_code: str,
    *,
    allow_legacy_event_root: bool,
) -> bool:
    aoi_root = _aoi_output_root(events_output_dir, event_code, aoi_code)
    if _manifest_root_is_complete(aoi_root):
        return True

    if allow_legacy_event_root:
        legacy_root = (
            Path(events_output_dir).expanduser().resolve()
            / _sanitize_event_code(event_code)
        )
        if _manifest_root_is_complete(legacy_root):
            return True

    return False



def audit_existing_event_alignment(
    events_output_dir: str | Path = "output/packages/events",
    *,
    repair: bool = True,
) -> dict[str, Any]:
    """
    Audit already-downloaded EMSR/AOI packages without doing any STAC search.

    For each output root that has an ``event_manifest.json`` and at least one
    Sentinel-2 COMBINED stack, create/reuse ``reference_grid.json`` and verify
    exact CRS/transform/width/height equality.  When ``repair=True``, any
    mismatching stack is reprojected in-place to that frozen reference grid.
    """
    root = Path(events_output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Events output directory does not exist: {root}")

    manifest_paths = sorted(root.rglob("event_manifest.json"))
    results: list[dict[str, Any]] = []

    for manifest_path in manifest_paths:
        aoi_root = manifest_path.parent
        stacks = _combined_stack_paths(aoi_root)
        if not stacks:
            continue

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            bbox = _normalize_bbox(manifest.get("bbox"))
            event_code = str(manifest.get("event_code") or aoi_root.parent.name)
            aoi_code = str(manifest.get("aoi_code") or aoi_root.name)

            reference_grid, reference_path, source = _load_or_create_reference_grid(
                aoi_root,
                bbox,
                resolution_m=DEFAULT_TARGET_RESOLUTION_M,
            )
            alignment = _ensure_root_alignment(
                aoi_root,
                reference_grid,
                repair=bool(repair),
            )
            _update_stack_metadata_grid_fields(aoi_root, reference_grid)

            manifest["reference_grid_json"] = str(reference_path)
            manifest["reference_grid_source"] = source
            manifest["reference_grid_fingerprint"] = target_grid_fingerprint(
                reference_grid
            )
            manifest["reference_grid"] = target_grid_to_jsonable(reference_grid)
            manifest["grid_alignment"] = alignment
            manifest["pixel_alignment_policy"] = (
                "All Sentinel-2 COMBINED stacks for this AOI must have exactly "
                "the same CRS, affine transform, width and height."
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )

            results.append(
                {
                    "event_code": event_code,
                    "aoi_code": aoi_code,
                    "aoi_output_dir": str(aoi_root),
                    "status": "aligned" if alignment["aligned"] else "misaligned",
                    "stack_count": alignment["stack_count"],
                    "repaired_count": alignment["repaired_count"],
                    "reference_grid_json": str(reference_path),
                    "grid_fingerprint": alignment["grid_fingerprint"],
                }
            )
        except Exception as exc:
            results.append(
                {
                    "aoi_output_dir": str(aoi_root),
                    "status": "failed",
                    "error": str(exc),
                }
            )

    aligned_count = sum(row.get("status") == "aligned" for row in results)
    failed_count = sum(row.get("status") == "failed" for row in results)
    repaired_count = sum(int(row.get("repaired_count") or 0) for row in results)

    print("\nExisting EMSR pixel-grid audit")
    print("------------------------------")
    print(f"AOI roots checked: {len(results)}")
    print(f"Aligned:           {aligned_count}")
    print(f"Stacks repaired:   {repaired_count}")
    print(f"Failures:          {failed_count}")

    return {
        "status": "completed" if failed_count == 0 else "completed_with_failures",
        "events_output_dir": str(root),
        "aoi_count": len(results),
        "aligned_count": aligned_count,
        "repaired_stack_count": repaired_count,
        "failed_count": failed_count,
        "results": results,
    }


def _normalize_start_after_event(value: str | None) -> tuple[int, str] | None:
    if value is None or not str(value).strip():
        return None
    return _event_code_sort_key(_sanitize_event_code(str(value)))


def build_event_batch(
    events_root: str | Path,
    *,
    max_events: int | None = 5,
    download: bool = False,
    skip_complete: bool = True,
    start_after_event: str | None = None,
    events_output_dir: str | Path = "output/packages/events",
    work_dir: str | Path = "output/_event_work",
    baseline_days_before: int = 180,
    baseline_search_days: int = 45,
    pre_event_search_days: int = 15,
    post_event_search_days: int = 15,
    current_start: DateValue = DEFAULT_CURRENT_START,
    current_end: DateValue = DEFAULT_CURRENT_END,
    max_cloud_cover: float | None = DEFAULT_MAX_CLOUD_COVER,
    cloud_probability_threshold: float = DEFAULT_CLOUD_PROBABILITY_THRESHOLD,
    cloud_detail_candidates: int = DEFAULT_CLOUD_DETAIL_CANDIDATES,
    excellent_aoi_coverage: float = DEFAULT_EXCELLENT_AOI_COVERAGE,
    preferred_aoi_coverage: float = DEFAULT_PREFERRED_AOI_COVERAGE,
    minimum_aoi_coverage: float = DEFAULT_MINIMUM_AOI_COVERAGE,
    aoi_edge_buffer_meters: float = DEFAULT_AOI_EDGE_BUFFER_METERS,
    multi_tile_coverage_target: float = DEFAULT_MULTI_TILE_COVERAGE_TARGET,
    include_sentinel1: bool = False,
    sentinel1_search_days: int = 12,
    sentinel1_coverage_target: float = 98.0,
    sentinel1_minimum_packaged_coverage: float = 95.0,
    threads: int = 4,
    overwrite: bool = False,
    verbose: bool = True,
    keep_work_dir: bool = False,
    repair_misaligned_existing: bool = True,
    continue_on_error: bool = True,
) -> dict[str, Any]:
    """
    Plan/download up to ``max_events`` EMSR folders.

    Every AOI subfolder of each selected EMSR is processed. ``max_events``
    counts EMSR folders, not AOIs.
    """
    if max_events is not None:
        max_events = int(max_events)
        if max_events < 1:
            raise ValueError("max_events must be at least 1 or None.")

    discovered = discover_event_inputs(events_root)
    ready = [row for row in discovered if row.get("status") == "ready"]
    invalid = [row for row in discovered if row.get("status") != "ready"]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in ready:
        grouped.setdefault(str(row["event_code"]), []).append(row)

    start_after_key = _normalize_start_after_event(start_after_event)
    selected_events: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = list(invalid)

    for event_code in sorted(grouped, key=_event_code_sort_key):
        if start_after_key is not None and _event_code_sort_key(event_code) <= start_after_key:
            skipped.append(
                {"event_code": event_code, "skip_reason": "before_or_equal_to_start_after_event"}
            )
            continue

        aois = sorted(grouped[event_code], key=lambda row: _aoi_code_sort_key(row["aoi_code"]))
        allow_legacy = len(aois) == 1
        pending_aois: list[dict[str, Any]] = []

        for row in aois:
            complete = skip_complete and _aoi_dataset_is_complete(
                events_output_dir,
                event_code,
                str(row["aoi_code"]),
                allow_legacy_event_root=allow_legacy,
            )
            if complete and include_sentinel1:
                complete = _aoi_sentinel1_pairs_complete(
                    events_output_dir,
                    event_code,
                    str(row["aoi_code"]),
                )
            if complete:
                skipped.append({**row, "skip_reason": "already_complete"})
            else:
                pending_aois.append(row)

        if not pending_aois:
            continue

        selected_events.append(
            {
                "event_code": event_code,
                "event_name": pending_aois[0].get("event_name", ""),
                "event_date": pending_aois[0].get("event_date", ""),
                "aois": pending_aois,
            }
        )
        if max_events is not None and len(selected_events) >= max_events:
            break

    mode_label = "DOWNLOAD" if download else "PLAN ONLY"
    print("\nEMSR multi-AOI batch")
    print("====================")
    print(f"Mode:                    {mode_label}")
    print(f"Events root:             {Path(events_root).expanduser().resolve()}")
    print(f"Max EMSR events:         {max_events if max_events is not None else 'ALL'}")
    print(f"Cloudy-pixel threshold:  {max_cloud_cover}%")
    print(f"Cloud probability cut:   >= {cloud_probability_threshold}%")
    print(f"Detailed dates/role:     {cloud_detail_candidates}")
    print(
        "AOI coverage tiers:      "
        f">={excellent_aoi_coverage:.1f}% excellent | "
        f">={preferred_aoi_coverage:.1f}% preferred | "
        f">={minimum_aoi_coverage:.1f}% partial"
    )
    print(f"AOI edge buffer:         {aoi_edge_buffer_meters:.0f} m")
    print(f"Multi-tile union target: >= {multi_tile_coverage_target:.1f}% of AOI")
    print("Raw products/date:       minimum L2A tile set + matching L1C B10 per tile")
    print(f"Sentinel-1 pairing:      {'enabled' if include_sentinel1 else 'disabled'}")
    if include_sentinel1:
        print(
            "S1 selection:            closest date +/-"
            f"{sentinel1_search_days} d | same pass only | "
            f">={sentinel1_coverage_target:.1f}% union coverage"
        )
    print(
        "Pixel grid/date:         frozen per AOI; exact CRS/transform/shape match "
        f"({DEFAULT_TARGET_RESOLUTION_M:.0f} m)"
    )

    if start_after_event:
        print(f"Start after:              {_sanitize_event_code(start_after_event)}")

    if not selected_events:
        print("\nNo incomplete EMSR/AOI datasets were selected.")
        return {
            "status": "nothing_to_process",
            "mode": "download" if download else "plan",
            "selected_events": [],
            "results": [],
            "skipped": skipped,
        }

    print("\nSelected EMSR events")
    print("--------------------")
    for index, group in enumerate(selected_events, start=1):
        aoi_text = ", ".join(str(row["aoi_code"]) for row in group["aois"])
        print(
            f"{index:>2}/{len(selected_events)}  {group['event_code']}  "
            f"{group['event_date']}  AOIs: {aoi_text}"
        )

    results: list[dict[str, Any]] = []
    for event_index, group in enumerate(selected_events, start=1):
        event_code = str(group["event_code"])
        print("\n" + "#" * 82)
        print(
            f"BATCH EVENT {event_index}/{len(selected_events)} | "
            f"{event_code} | {group['event_name']}"
        )
        print("#" * 82)

        for aoi_index, record in enumerate(group["aois"], start=1):
            json_path = Path(record["bbox_json"])
            aoi_code = str(record["aoi_code"])
            print(
                f"\n--- AOI {aoi_index}/{len(group['aois'])}: "
                f"{event_code}/{aoi_code} ---"
            )
            try:
                result = build_event_dataset(
                    event_path=json_path,
                    download=download,
                    events_output_dir=events_output_dir,
                    work_dir=work_dir,
                    baseline_days_before=baseline_days_before,
                    baseline_search_days=baseline_search_days,
                    pre_event_search_days=pre_event_search_days,
                    post_event_search_days=post_event_search_days,
                    current_start=current_start,
                    current_end=current_end,
                    max_cloud_cover=max_cloud_cover,
                    cloud_probability_threshold=cloud_probability_threshold,
                    cloud_detail_candidates=cloud_detail_candidates,
                    excellent_aoi_coverage=excellent_aoi_coverage,
                    preferred_aoi_coverage=preferred_aoi_coverage,
                    minimum_aoi_coverage=minimum_aoi_coverage,
                    aoi_edge_buffer_meters=aoi_edge_buffer_meters,
                    multi_tile_coverage_target=multi_tile_coverage_target,
                    include_sentinel1=include_sentinel1,
                    sentinel1_search_days=sentinel1_search_days,
                    sentinel1_coverage_target=sentinel1_coverage_target,
                    sentinel1_minimum_packaged_coverage=(
                        sentinel1_minimum_packaged_coverage
                    ),
                    threads=threads,
                    overwrite=overwrite,
                    verbose=verbose,
                    keep_work_dir=keep_work_dir,
                    repair_misaligned_existing=repair_misaligned_existing,
                )
                results.append(
                    {
                        "event_code": event_code,
                        "aoi_code": aoi_code,
                        "event_name": record.get("event_name", ""),
                        "event_date": record.get("event_date", ""),
                        "bbox_json": str(json_path),
                        "status": str(result.get("status", "success")),
                        "result": result,
                    }
                )
            except Exception as exc:
                failure = {
                    "event_code": event_code,
                    "aoi_code": aoi_code,
                    "bbox_json": str(json_path),
                    "status": "failed",
                    "error": str(exc),
                }
                results.append(failure)
                print(f"\n{event_code}/{aoi_code} failed: {exc}")
                if not continue_on_error:
                    raise

    failed_count = sum(1 for row in results if row.get("status") == "failed")
    success_count = len(results) - failed_count

    print("\nBatch summary")
    print("-------------")
    print(f"EMSR events selected: {len(selected_events)}")
    print(f"AOIs attempted:       {len(results)}")
    print(f"AOIs succeeded:       {success_count}")
    print(f"AOIs failed:          {failed_count}")
    print(f"Skipped records:      {len(skipped)}")

    return {
        "status": "completed" if failed_count == 0 else "completed_with_failures",
        "mode": "download" if download else "plan",
        "events_root": str(Path(events_root).expanduser().resolve()),
        "max_events": max_events,
        "selected_events": [group["event_code"] for group in selected_events],
        "selected_event_count": len(selected_events),
        "attempted_aoi_count": len(results),
        "success_count": success_count,
        "failed_count": failed_count,
        "results": results,
        "skipped": skipped,
    }


__all__ = [
    "EventDatasetError",
    "DEFAULT_CURRENT_START",
    "DEFAULT_CURRENT_END",
    "DEFAULT_MAX_CLOUD_COVER",
    "DEFAULT_CLOUD_PROBABILITY_THRESHOLD",
    "DEFAULT_CLOUD_DETAIL_CANDIDATES",
    "DEFAULT_EXCELLENT_AOI_COVERAGE",
    "DEFAULT_PREFERRED_AOI_COVERAGE",
    "DEFAULT_MINIMUM_AOI_COVERAGE",
    "DEFAULT_AOI_EDGE_BUFFER_METERS",
    "DEFAULT_TARGET_RESOLUTION_M",
    "REFERENCE_GRID_FILENAME",
    "resolve_event_json",
    "load_emsr_event",
    "select_sentinel2_near_date",
    "plan_event_dataset",
    "download_event_sentinel1_pairs",
    "download_event_dataset",
    "build_event_dataset",
    "discover_event_inputs",
    "audit_existing_event_alignment",
    "build_event_batch",
]

