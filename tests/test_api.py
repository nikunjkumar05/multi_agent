"""Phase 7 — optional FastAPI wrapper (no auth in OSS mode, mocked LLM)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bamas.api import create_app
from bamas.audit import SQLiteAuditStore
from bamas.config import settings
from bamas.llm import MockLLM


def test_api_health_execute_audit_and_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = tmp_path / "api.db"
    app = create_app(llm=MockLLM(), database_url=db)
    with caplog.at_level(logging.WARNING, logger="bamas.api"), TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["storage"] == "sqlite"

        # No Authorization header is required in OSS mode.
        response = client.post(
            "/execute",
            json={
                "task": "Write a Python function that reverses a string.",
                "budget_usd": 10.0,
                "topology": "linear",
            },
        )
        assert response.status_code == 200
        result = response.json()
        audit_id = result["audit_id"]
        assert audit_id
        assert result["status"] == "completed"
        assert result["topology"] == "linear"
        assert result["final_topology"] == "linear"
        assert result["final_answer"].startswith("Mock answer")
        assert result["total_cost_usd"] > 0
        assert len(result["steps"]) == 6
        assert result["audit_events"]

        audit_resp = client.get(f"/audit/{audit_id}")
        assert audit_resp.status_code == 200
        audit = audit_resp.json()
        assert audit["audit_id"] == audit_id
        assert audit["run"]["status"] == "completed"
        assert audit["run"]["total_cost_usd"] == pytest.approx(result["total_cost_usd"])
        assert audit["run"]["degradation_count"] == 0
        assert len(audit["events"]) == len(result["audit_events"])
        assert [e["seq"] for e in audit["events"]] == list(
            range(1, len(audit["events"]) + 1)
        )
        assert all(e["audit_id"] == audit_id for e in audit["events"])

        missing = client.get("/audit/does-not-exist")
        assert missing.status_code == 404

    assert "no authentication" in caplog.text
    assert "JWT passthrough" in caplog.text

    # The SQLite file outlives the app lifespan.
    reopened = SQLiteAuditStore(str(db))
    try:
        stored = reopened.get_audit(audit_id)
        assert stored is not None
        assert stored["run"]["status"] == "completed"
        assert len(stored["events"]) == len(result["audit_events"])
    finally:
        reopened.close()


def test_api_validation_topology_and_request_errors(tmp_path: Path) -> None:
    db = tmp_path / "errors.db"
    app = create_app(llm=MockLLM(), database_url=db)
    with TestClient(app) as client:
        invalid = client.post("/execute", json={"task": "x", "budget_usd": 0})
        assert invalid.status_code == 422

        bad_topology = client.post(
            "/execute",
            json={"task": "x", "budget_usd": 1.0, "topology": "warp"},
        )
        assert bad_topology.status_code == 400
        assert "unknown topology" in bad_topology.json()["detail"]

    store = SQLiteAuditStore(str(db))
    try:
        failed = store.latest_run()
        assert failed is not None
        assert failed["status"] == "failed"
        assert "unknown topology" in failed["error"]
    finally:
        store.close()


def test_api_missing_provider_config_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "openai_base_url", "https://api.openai.com/v1")
    app = create_app(database_url=tmp_path / "no-provider.db")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.post(
            "/execute", json={"task": "x", "budget_usd": 1.0, "topology": "linear"}
        )
        assert response.status_code == 503
        assert "OPENAI_API_KEY" in response.json()["detail"]
