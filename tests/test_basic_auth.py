"""HTTP Basic auth for the public deployment.

The app is deployed behind a public URL; without auth anyone who finds it can
run agent turns on the operator's API key. Auth is opt-in via env so local
development and the test suite stay unauthenticated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quenchguard.agent import ScriptedLLM  # noqa: E402
from quenchguard.webui import create_app  # noqa: E402


def _client() -> TestClient:
    return TestClient(create_app(llm=ScriptedLLM([])))


@pytest.fixture
def protected(monkeypatch):
    monkeypatch.setenv("BASIC_AUTH_USER", "demo")
    monkeypatch.setenv("BASIC_AUTH_PASSWORD", "s3cret")
    return _client()


def test_open_when_not_configured(monkeypatch):
    monkeypatch.delenv("BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("BASIC_AUTH_PASSWORD", raising=False)
    assert _client().get("/").status_code != 401


def test_requires_credentials(protected):
    response = protected.get("/")
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Basic")


def test_rejects_wrong_credentials(protected):
    assert protected.get("/", auth=("demo", "wrong")).status_code == 401
    assert protected.get("/", auth=("nobody", "s3cret")).status_code == 401


def test_accepts_correct_credentials(protected):
    assert protected.get("/", auth=("demo", "s3cret")).status_code == 200


def test_health_stays_open_for_probes(protected):
    # 200 or 503 depending on artifacts, but never 401.
    assert protected.get("/health").status_code != 401


def test_api_route_is_protected(protected):
    assert protected.get("/api/fleet").status_code == 401
    assert protected.get("/api/fleet", auth=("demo", "s3cret")).status_code != 401
