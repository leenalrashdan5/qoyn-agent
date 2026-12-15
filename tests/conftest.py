"""Offline test setup: a throw-away SQLite database and no network. Gemini, GitHub and SMTP are never called."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["QOYN_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")
os.environ["AUTO_WEEKLY_MINUTES"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def seeded_db():
    from app.tools import store
    store.init_db()
    if not store.is_seeded():
        store.seed()
    store.ensure_history()
    yield


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def refuse(*a, **k):
        raise AssertionError("tests must not reach the network")
    monkeypatch.setattr(requests, "post", refuse)
    monkeypatch.setattr(requests, "get", refuse)
    monkeypatch.setattr(requests, "put", refuse)
    monkeypatch.setattr(requests, "patch", refuse)
