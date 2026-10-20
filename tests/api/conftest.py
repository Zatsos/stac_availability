from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from rq import Queue

from stac.api.app import app
from stac.api.jobs import get_queue


@pytest.fixture()
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STAC_DATA_DIR", str(tmp_path))
    return tmp_path.resolve()


@pytest.fixture()
def queue() -> Queue:
    return Queue("stac", connection=fakeredis.FakeStrictRedis())


@pytest.fixture()
def client(data_dir: Path, queue: Queue) -> Iterator[TestClient]:
    app.dependency_overrides[get_queue] = lambda: queue
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    app.dependency_overrides.clear()
