from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture
def make_client(tmp_path):
    """Build an isolated app + TestClient backed by a temporary SQLite file."""
    clients: list[TestClient] = []

    def _make(**overrides):
        options = {"database_path": tmp_path / "firstaid-test.db"}
        options.update(overrides)
        app = create_app(Settings(**options))
        test_client = TestClient(app)
        clients.append(test_client)
        return test_client

    yield _make

    for test_client in clients:
        test_client.close()


@pytest.fixture
def client(make_client):
    return make_client()
