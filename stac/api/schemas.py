"""Pydantic request/response schemas for the STAC Availability API.

Request field names deliberately match the keyword arguments of the wrapped
``stac.main`` functions, so routes can forward ``model_dump()`` unchanged.
``tests/api/test_schemas.py`` enforces that mapping.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from stac.api.paths import confine_to_data_dir
from stac.validation import parse_date, validate_bbox

# --------------------------------------------------------------------------- #
# Reusable validated types                                                     #
# --------------------------------------------------------------------------- #

# Mirrors SENTINEL_1_MISSIONS / SENTINEL_2_MISSIONS in stac.notebook_api.
_S1_MISSIONS = frozenset({"GRD", "SLC"})
_S2_MISSIONS = frozenset({"COMBINED", "VIRTUAL", "L1C", "L2A"})


def _check_bbox(value: list[float]) -> list[float]:
    validate_bbox(value)  # Same rules as the downloader (EPSG:4326).
    return value


def _check_date(value: str) -> str:
    parse_date(value, "date")
    return value


def _choice(allowed: frozenset[str], label: str) -> AfterValidator:
    def check(value: str) -> str:
        key = value.strip().upper().replace("_", "-")
        if key not in allowed:
            raise ValueError(f"Unsupported {label} {value!r}. Valid: {', '.join(sorted(allowed))}.")
        return key

    return AfterValidator(check)


BBox = Annotated[
    list[float],
    Field(
        min_length=4,
        max_length=4,
        description="[min_lon, min_lat, max_lon, max_lat] in EPSG:4326",
        examples=[[23.60, 37.90, 23.80, 38.05]],
    ),
    AfterValidator(_check_bbox),
]
IsoDate = Annotated[
    str,
    StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$"),
    AfterValidator(_check_date),
    Field(examples=["2026-06-15"]),
]
DataPath = Annotated[
    str,
    AfterValidator(confine_to_data_dir),
    Field(description="Path inside the data volume. Relative paths resolve against STAC_DATA_DIR."),
]
S1Mission = Annotated[str, _choice(_S1_MISSIONS, "Sentinel-1 mission")]
S2Mission = Annotated[str, _choice(_S2_MISSIONS, "Sentinel-2 mission")]
ReflectanceScale = float | Literal["auto"]
Threads = Annotated[int, Field(ge=1, le=32)]
Percent = Annotated[float, Field(ge=0, le=100)]


class RequestModel(BaseModel):
    """Base for request bodies: unknown fields are rejected and defaults are validated."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


def _ordered(first: str | None, second: str | None, label: str) -> None:
    if first and second and parse_date(first, label) > parse_date(second, label):
        raise ValueError(f"{label}: start must be earlier than or equal to end.")


# --------------------------------------------------------------------------- #
# Errors and jobs                                                              #
# --------------------------------------------------------------------------- #

class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


JobState = Literal["pending", "running", "done", "failed", "canceled"]


class JobResponse(BaseModel):
    job_id: str
    task: str
    status: JobState


class JobStatusResponse(BaseModel):
    job_id: str
    task: str
    status: JobState
    enqueued_at: datetime | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    result: Any | None = None
    error: str | None = None


# --------------------------------------------------------------------------- #
# Meta                                                                         #
# --------------------------------------------------------------------------- #

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    queue: Literal["ok", "unavailable"]


class CollectionInfo(BaseModel):
    id: str
    mission: str
    product: str
    asset_type: str


class CollectionsResponse(BaseModel):
    collections: list[CollectionInfo]


# --------------------------------------------------------------------------- #
# Availability                                                                 #
# --------------------------------------------------------------------------- #

class SearchRequest(RequestModel):
    bbox: BBox
    start_date: IsoDate
    end_date: IsoDate
    mission: str = Field("S2", examples=["S1", "S2", "S3", "sentinel-2-l2a"])
    product: str | None = Field(None, examples=["L2A", "GRD", "OLCI-L1"])
    assets: list[str] | None = Field(None, examples=[["B02", "B03", "B04"]])
    use_datetime: bool = False
    limit: int = Field(100, ge=1, le=1000)

    @model_validator(mode="after")
    def _range(self) -> SearchRequest:
        _ordered(self.start_date, self.end_date, "start_date/end_date")
        return self


class SearchResponse(BaseModel):
    dates: dict[str, list[str]]
    count: int


class InventoryResponse(BaseModel):
    result: Any


# --------------------------------------------------------------------------- #
# Downloads                                                                    #
# --------------------------------------------------------------------------- #

class _DownloadCommon(RequestModel):
    bbox: BBox
    date: IsoDate
    output_dir: DataPath = "output/downloads"
    clip: bool = True
    package: bool | None = None
    threads: Threads = 4
    overwrite: bool = False
    dry_run: bool = False
    verbose: bool = True


class DownloadS1Request(_DownloadCommon):
    mission: S1Mission = "GRD"
    assets: list[str] | None = None
    search_days: int = Field(12, ge=0, le=365)
    coverage_target: Percent = 98.0


class DownloadS2Request(_DownloadCommon):
    mission: S2Mission = "COMBINED"
    assets: list[str] | None = None
    source_start_date: IsoDate | None = None
    source_end_date: IsoDate | None = None
    package_date: IsoDate | None = None
    search_days: int = Field(30, ge=0, le=365)
    max_cloud_cover: Percent | None = 20.0
    cloud_probability_threshold: Percent = 40.0
    coverage_target: Percent = 98.0
    allow_multi_date_mosaic: bool = True

    @model_validator(mode="after")
    def _range(self) -> DownloadS2Request:
        _ordered(self.source_start_date, self.source_end_date, "source_start_date/source_end_date")
        return self


class DownloadS3Request(_DownloadCommon):
    search_days: int = Field(5, ge=0, le=365)
    coverage_target: Percent = 98.0
    max_cloud_cover: Percent | None = 20.0


class DownloadAllRequest(_DownloadCommon):
    s1_mission: S1Mission = "GRD"
    s1_assets: list[str] | None = None
    s2_mission: S2Mission = "COMBINED"
    s2_assets: list[str] | None = None
    coverage_target: Percent = 98.0


# --------------------------------------------------------------------------- #
# Indices                                                                      #
# --------------------------------------------------------------------------- #

class _IndexCommon(RequestModel):
    indices: list[str] | None = Field(None, description="Defaults to the downloader's index set.")
    reflectance_scale: ReflectanceScale = "auto"
    nodata: float = -9999.0


class _CompareCommon(_IndexCommon):
    first_date: IsoDate
    second_date: IsoDate
    reference: Literal["first", "second"] = "first"
    use_scl_mask: bool = True
    invalid_scl_classes: list[int] = [0, 1, 3, 8, 9, 10, 11]
    change_thresholds: dict[str, float] | None = None
    keep_intermediate: bool = False
    max_pixels: int = Field(40_000_000, ge=1)


class CalculateIndicesRequest(_IndexCommon):
    input_tif: DataPath
    output_tif: DataPath | None = None
    output_dir: DataPath | None = None
    filename_prefix: str = ""
    export_png: bool = True
    write_tiff: bool = False
    write_metadata: bool = True


class CreateIndicesRequest(_IndexCommon):
    root_dir: DataPath = "output/downloads"
    input_tif: DataPath | None = None
    date_hint: str | None = None
    output_tif: DataPath | None = None
    output_dir: DataPath | None = None


class CompareIndicesRequest(_CompareCommon):
    root_dir: DataPath = "output/downloads"
    first_tifs: list[DataPath] | None = None
    second_tifs: list[DataPath] | None = None
    output_dir: DataPath | None = None


class CreateEventIndicesRequest(_IndexCommon):
    events_root: DataPath = "output/packages/events"
    indices_root: DataPath = "output/indexes"
    event_codes: list[str] | None = None
    aoi_codes: list[str] | None = None
    dates: list[IsoDate] | None = None
    max_events: int | None = Field(None, ge=1)
    overwrite: bool = False


class CompareEventIndicesRequest(_CompareCommon):
    events_root: DataPath = "output/packages/events"
    indices_root: DataPath = "output/indexes"
    event_code: str
    aoi_code: str = "AOI01"


class ListEventDatesRequest(RequestModel):
    events_root: DataPath = "output/packages/events"
    event_code: str
    aoi_code: str = "AOI01"


class ListEventDatesResponse(BaseModel):
    dates: list[str]


# --------------------------------------------------------------------------- #
# Events                                                                       #
# --------------------------------------------------------------------------- #

class SelectS2DateRequest(RequestModel):
    bbox: BBox
    target_date: IsoDate
    search_days: int = Field(30, ge=0, le=365)
    max_cloud_cover: Percent | None = 20.0
    cloud_probability_threshold: Percent = 40.0
    cloud_detail_candidates: int = Field(5, ge=1)
    coverage_target: Percent = 98.0
    allow_multi_date_mosaic: bool = True


class _EventPlanCommon(RequestModel):
    baseline_days_before: int = Field(180, ge=0)
    baseline_search_days: int = Field(45, ge=0)
    pre_event_search_days: int = Field(15, ge=0)
    post_event_search_days: int = Field(15, ge=0)
    current_start: IsoDate = "2026-01-01"
    current_end: IsoDate = "2026-12-31"
    max_cloud_cover: Percent | None = 20.0
    cloud_probability_threshold: Percent = 40.0
    cloud_detail_candidates: int = Field(5, ge=1)

    @model_validator(mode="after")
    def _range(self) -> _EventPlanCommon:
        _ordered(self.current_start, self.current_end, "current_start/current_end")
        return self


class _EventBuildCommon(_EventPlanCommon):
    download: bool = False
    events_output_dir: DataPath = "output/packages/events"
    work_dir: DataPath = "output/_event_work"
    include_sentinel1: bool = False
    sentinel1_search_days: int = Field(12, ge=0)
    sentinel1_coverage_target: Percent = 98.0
    sentinel1_minimum_packaged_coverage: Percent = 95.0
    threads: Threads = 4
    overwrite: bool = False


class PlanEventDatasetRequest(_EventPlanCommon):
    event_path: DataPath = Field(..., description="EMSR event bbox JSON inside the data volume")


class BuildEventDatasetRequest(_EventBuildCommon):
    event_path: DataPath


class BuildEventBatchRequest(_EventBuildCommon):
    events_root: DataPath
    max_events: int | None = Field(5, ge=1)
    skip_complete: bool = True
    start_after_event: str | None = None


class DiscoverEventsRequest(RequestModel):
    events_root: DataPath


class DiscoverEventsResponse(BaseModel):
    events: list[dict[str, Any]]
    count: int


class AuditAlignmentRequest(RequestModel):
    events_output_dir: DataPath = "output/packages/events"
    repair: bool = True


# --------------------------------------------------------------------------- #
# Supercube                                                                    #
# --------------------------------------------------------------------------- #

class BuildSupercubeRequest(RequestModel):
    s1_tif: DataPath
    s2_tif: DataPath
    s3_tif: DataPath
    output_tif: DataPath
    overwrite: bool = False
    require_exact_grid: bool = True
    block_size: int = Field(512, ge=16, le=8192)
    compression: str = "DEFLATE"
    output_dtype: str = "float32"
    write_metadata_json: bool = True
    verbose: bool = True
