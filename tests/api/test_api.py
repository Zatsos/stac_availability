from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from rq import Queue, SimpleWorker
from rq.job import Job

import stac.main

BBOX = [23.60, 37.90, 23.80, 38.05]


def _assert_error(resp: Any, status: int, code: str) -> dict[str, Any]:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    return body["error"]


# ---- meta ------------------------------------------------------------------ #

def test_health_reports_queue_ok(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "queue": "ok"}


def test_collections_lists_supported(client: TestClient) -> None:
    ids = {c["id"] for c in client.get("/collections").json()["collections"]}
    assert {"sentinel-1-grd", "sentinel-2-l2a", "sentinel-3-olci-1-efr-ntc"} <= ids


# ---- validation ---------------------------------------------------------- #

@pytest.mark.parametrize(
    "bbox",
    [
        [23.8, 37.9, 23.6, 38.05],  # min_lon >= max_lon
        [23.6, 38.05, 23.8, 37.9],  # min_lat >= max_lat
        [190.0, 37.9, 191.0, 38.0],  # out of EPSG:4326 range
        [23.6, 37.9, 23.8],  # wrong length
    ],
)
def test_invalid_bbox_rejected(client: TestClient, bbox: list[float]) -> None:
    err = _assert_error(client.post("/download/s2", json={"bbox": bbox, "date": "2026-06-15"}), 422, "validation_error")
    assert err["details"][0]["loc"][:2] == ["body", "bbox"]


@pytest.mark.parametrize("date", ["2026-02-30", "15-06-2026", "20260615", ""])
def test_invalid_date_rejected(client: TestClient, date: str) -> None:
    _assert_error(client.post("/download/s1", json={"bbox": BBOX, "date": date}), 422, "validation_error")


def test_reversed_search_range_rejected(client: TestClient) -> None:
    resp = client.post("/search", json={"bbox": BBOX, "start_date": "2026-06-20", "end_date": "2026-06-01"})
    _assert_error(resp, 422, "validation_error")


def test_unknown_mission_rejected(client: TestClient) -> None:
    _assert_error(client.post("/download/s1", json={"bbox": BBOX, "date": "2026-06-15", "mission": "XYZ"}), 422, "validation_error")


def test_unknown_field_rejected(client: TestClient) -> None:
    _assert_error(client.post("/download/s3", json={"bbox": BBOX, "date": "2026-06-15", "bogus": 1}), 422, "validation_error")


@pytest.mark.parametrize("path", ["../../etc", "/etc/passwd", "output/../../outside"])
def test_paths_outside_data_dir_rejected(client: TestClient, path: str) -> None:
    resp = client.post("/supercube/build", json={"s1_tif": path, "s2_tif": "a.tif", "s3_tif": "b.tif", "output_tif": "c.tif"})
    _assert_error(resp, 422, "validation_error")
    _assert_error(client.get("/inventory", params={"root_dir": path}), 422, "validation_error")


# ---- queueing ------------------------------------------------------------ #

def test_download_enqueues_without_running(client: TestClient, queue: Queue, data_dir: Path) -> None:
    resp = client.post("/download/s2", json={"bbox": BBOX, "date": "2026-06-15", "mission": "l2a"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["task"] == "get_s2" and body["status"] == "pending"

    job = Job.fetch(body["job_id"], connection=queue.connection)
    task, kwargs = job.args
    assert task == "get_s2"
    assert kwargs["mission"] == "L2A"
    assert kwargs["bbox"] == BBOX
    # Relative default resolved inside the data volume.
    assert Path(kwargs["output_dir"]) == data_dir / "output" / "downloads"

    status = client.get(f"/jobs/{body['job_id']}").json()
    assert status["status"] == "pending" and status["result"] is None


def test_unknown_job_is_404(client: TestClient) -> None:
    _assert_error(client.get("/jobs/does-not-exist"), 404, "not_found")


def test_job_lifecycle_done(client: TestClient, queue: Queue, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_get_s1(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"files": [Path("/data/out/s1.tif")], "coverage": float("nan")}

    monkeypatch.setattr(stac.main, "get_s1", fake_get_s1)
    job_id = client.post("/download/s1", json={"bbox": BBOX, "date": "2026-06-15"}).json()["job_id"]

    SimpleWorker([queue], connection=queue.connection).work(burst=True)

    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "done", status
    assert status["result"] == {"files": ["/data/out/s1.tif"], "coverage": None}
    assert status["started_at"] and status["ended_at"]
    assert len(calls) == 1 and calls[0]["mission"] == "GRD"


def test_job_lifecycle_failed(client: TestClient, queue: Queue, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_: Any) -> None:
        raise RuntimeError("CDSE EOData unreachable")

    monkeypatch.setattr(stac.main, "get_s3", boom)
    job_id = client.post("/download/s3", json={"bbox": BBOX, "date": "2026-06-15"}).json()["job_id"]

    SimpleWorker([queue], connection=queue.connection).work(burst=True)

    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "failed"
    assert "CDSE EOData unreachable" in status["error"]


def test_indices_default_set_left_to_downloader(client: TestClient, queue: Queue) -> None:
    job_id = client.post("/indices/calculate", json={"input_tif": "pkg/s2.tif"}).json()["job_id"]
    _, kwargs = Job.fetch(job_id, connection=queue.connection).args
    assert "indices" not in kwargs
    assert kwargs["show_preview"] is False


def test_queue_unavailable_returns_503(client: TestClient, queue: Queue, monkeypatch: pytest.MonkeyPatch) -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    def down(*_: Any, **__: Any) -> None:
        raise RedisConnectionError("down")

    monkeypatch.setattr(queue, "enqueue", down)
    _assert_error(client.post("/download/s1", json={"bbox": BBOX, "date": "2026-06-15"}), 503, "queue_unavailable")
