"""Tests need a PostgreSQL server with pgvector and a database whose name contains 'test'."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import sys

os.environ.setdefault("DATABASE_URL", "postgresql://tarvis:tarvis@localhost:5439/tarvis_test")
os.environ["SEARCH_MODE"] = "keyword"
os.environ["AUTH_ENABLED"] = "false"
os.environ["DB_POOL_MIN_SIZE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "tests")]

from fastapi.testclient import TestClient  # noqa: E402
import pytest  # noqa: E402

from tarvis.core import config  # noqa: E402
from tarvis.db.schema import reset_database  # noqa: E402
from tarvis.main import app  # noqa: E402


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    """An API client on an empty database with its own file storage."""
    monkeypatch.setattr(config, "ORIGINALS_DIR", tmp_path / "originals")
    reset_database()
    with TestClient(app, base_url="http://testserver/api/v1") as test_client:
        yield test_client
