"""Phase 7 — persistent audit storage, streaming callbacks, recorded runs."""
from __future__ import annotations

from pathlib import Path

import pytest

from bamas import audit as audit_module
from bamas.audit import AuditLog, SQLiteAuditStore, open_audit_store, resolve_database_url
from bamas.llm import ScriptedLLM, scripted
from bamas.models import AuditEvent, DegradationRecord, RunResult, StepResult
from bamas.runtime import execute_recorded


def _event(kind: str = "gate", action: str = "continue") -> AuditEvent:
    return AuditEvent(
        kind=kind,
        from_topology="linear",
        to_topology=None,
        action=action,
        reason="entry:healthy",
        tokens=12,
        cost_usd=0.001,
        spent_fraction=0.01,
    )


def test_sqlite_store_persists_runs_and_events_across_reopen(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "audit.db"
    store = open_audit_store(db)
    assert isinstance(store, SQLiteAuditStore)
    store.create_run("run-1", "solve it", 2.5, topology="linear")
    ev = _event()
    store.append_event("run-1", ev)
    result = RunResult(
        task="solve it",
        topology="linear",
        status="completed",
        final_answer="42",
        steps=[
            StepResult(
                index=1,
                kind="execute",
                agent="deepseek-v3",
                role="executor",
                output="42",
                tokens_in=10,
                tokens_out=2,
                cost_usd=0.001,
            )
        ],
        total_cost_usd=0.001,
        total_tokens=12,
        final_topology="linear",
        degradations=[
            DegradationRecord(
                from_topology="feedback",
                to_topology="linear",
                reason="fast_path_80",
                spent_fraction=0.805,
                cost_usd=0.001,
                tokens=12,
            )
        ],
        audit_events=[ev],
        audit_id="run-1",
    )
    store.finish_run("run-1", result)
    store.close()

    reopened = open_audit_store(f"sqlite:///{db.as_posix()}")
    try:
        audit = reopened.get_audit("run-1")
        assert audit is not None
        run = audit["run"]
        assert run["audit_id"] == "run-1"
        assert run["task"] == "solve it"
        assert run["status"] == "completed"
        assert run["topology"] == "linear"
        assert run["final_topology"] == "linear"
        assert run["final_answer"] == "42"
        assert run["total_cost_usd"] == pytest.approx(0.001)
        assert run["total_tokens"] == 12
        assert run["degradation_count"] == 1
        assert run["degradations"][0]["reason"] == "fast_path_80"
        assert run["steps"][0]["agent"] == "deepseek-v3"
        assert run["created_at"] and run["completed_at"]
        events = audit["events"]
        assert len(events) == 1
        assert events[0]["seq"] == 1
        assert events[0]["audit_id"] == "run-1"
        assert events[0]["kind"] == "gate"
        assert events[0]["tokens"] == 12
        assert events[0]["created_at"]
        assert reopened.latest_run() is not None
        assert reopened.latest_run()["audit_id"] == "run-1"  # type: ignore[index]
        assert reopened.get_audit("missing") is None
        assert reopened.get_run("missing") is None
        assert reopened.get_events("missing") == []
    finally:
        reopened.close()


def test_sqlite_memory_store_and_fail_run() -> None:
    store = SQLiteAuditStore(":memory:")
    store.create_run("bad", "task", 1.0)
    store.fail_run("bad", "RuntimeError: boom")
    run = store.get_run("bad")
    assert run is not None
    assert run["status"] == "failed"
    assert run["error"] == "RuntimeError: boom"
    assert run["completed_at"]
    store.close()


def test_audit_log_persists_streams_and_survives_callback_error() -> None:
    store = SQLiteAuditStore(":memory:")
    store.create_run("r", "task", 1.0)
    seen: list[AuditEvent] = []

    def callback(event: AuditEvent) -> None:
        seen.append(event)
        raise ValueError("consumer went away")

    log = AuditLog(run_id="r", store=store, on_event=callback)
    log.record(_event(action="first"))
    log.record(_event(action="second"))

    assert len(log) == 2
    assert [e.action for e in log.events()] == ["first", "second"]
    assert [e.action for e in seen] == ["first", "second"]
    stored = store.get_events("r")
    assert [e["action"] for e in stored] == ["first", "second"]
    assert [e["seq"] for e in stored] == [1, 2]
    store.close()


def test_database_url_resolution_and_postgres_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///from-env.db")
    assert resolve_database_url(None) == "sqlite:///from-env.db"
    assert resolve_database_url(tmp_path / "x.db") == str(tmp_path / "x.db")
    monkeypatch.setenv("DATABASE_URL", "")
    # Empty env falls back to the pydantic settings default.
    assert resolve_database_url(None) == "sqlite:///./bamas.db"

    captured: dict[str, str] = {}

    class FakePostgresStore:
        backend = "postgresql"

        def __init__(self, dsn: str) -> None:
            captured["dsn"] = dsn

    monkeypatch.setattr(audit_module, "PostgresAuditStore", FakePostgresStore)
    selected = open_audit_store("postgresql://user:pass@db.example/bamas")
    assert isinstance(selected, FakePostgresStore)
    assert captured["dsn"] == "postgresql://user:pass@db.example/bamas"

    with pytest.raises(ValueError, match="unsupported audit database scheme"):
        open_audit_store("mysql://localhost/bamas")


@pytest.mark.asyncio
async def test_execute_recorded_persists_gated_degrade_and_streams(tmp_path: Path) -> None:
    store = SQLiteAuditStore(str(tmp_path / "run.db"))
    streamed: list[AuditEvent] = []
    llm = ScriptedLLM(
        [
            scripted("draft answer", tokens_in=1300, tokens_out=50),
            scripted("REVISE: add detail", tokens_in=1000, tokens_out=350),
            scripted("ds refined answer", tokens_in=100, tokens_out=20),
            scripted("nano final answer", tokens_in=100, tokens_out=20),
        ]
    )
    result = await execute_recorded(
        "do the thing",
        0.001,
        llm=llm,
        store=store,
        topology="feedback",
        audit_id="recorded-1",
        on_event=streamed.append,
    )
    assert result.audit_id == "recorded-1"
    assert result.status == "completed"
    assert result.final_topology == "linear"
    assert len(result.degradations) == 1
    assert result.degradations[0].reason == "fast_path_80"
    assert streamed == result.audit_events

    audit = store.get_audit("recorded-1")
    assert audit is not None
    run = audit["run"]
    assert run["status"] == "completed"
    assert run["final_topology"] == "linear"
    assert run["degradation_count"] == 1
    assert run["degradations"][0]["from_topology"] == "feedback"
    assert run["degradations"][0]["to_topology"] == "linear"
    events = audit["events"]
    assert len(events) == len(result.audit_events)
    kinds = [e["kind"] for e in events]
    assert "gate" in kinds and "degradation" in kinds
    assert all(e["audit_id"] == "recorded-1" for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    store.close()


@pytest.mark.asyncio
async def test_execute_recorded_marks_failed_run_on_exception() -> None:
    store = SQLiteAuditStore(":memory:")
    with pytest.raises(RuntimeError, match="queue exhausted"):
        await execute_recorded(
            "t", 1.0, llm=ScriptedLLM([]), store=store, topology="linear", audit_id="failed-1"
        )
    run = store.get_run("failed-1")
    assert run is not None
    assert run["status"] == "failed"
    assert "RuntimeError" in run["error"]
    assert run["completed_at"]
    store.close()


def test_audit_log_default_run_id_is_unique() -> None:
    a, b = AuditLog(), AuditLog()
    assert a.run_id and b.run_id and a.run_id != b.run_id
    assert a.events() == []
