"""Phase 7 — CLI estimate/run/report and stdout event streaming."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from bamas.cli import main
from bamas.config import settings
from bamas.rl.policy import clear_policy_cache

CODE_TASK = "Write a Python function that reverses a string."


def test_cli_estimate_explicit_topology_is_fast_json(capsys: pytest.CaptureFixture[str]) -> None:
    started = time.perf_counter()
    rc = main(
        [
            "estimate",
            CODE_TASK,
            "--budget",
            "10",
            "--topology",
            "planner_driven",
            "--json",
        ]
    )
    elapsed = time.perf_counter() - started
    assert rc == 0
    assert elapsed < 1.0
    data = json.loads(capsys.readouterr().out)
    assert data["topology"] == "planner_driven"
    assert data["budget_usd"] == 10.0
    assert data["estimated_cost_usd"] > 0
    assert data["headroom_usd"] > 0
    assert data["budget_headroom_pct"] > 30
    assert data["risk_level"] == "LOW"
    assert data["budget_warning"] is None
    assert [a["role"] for a in data["agents"]][:2] == ["planner", "critic"]
    assert len(data["tiers"]) >= 2
    assert {t["model"] for t in data["tiers"]} == {"deepseek-v3", "gpt-4.1-nano"}


def test_cli_estimate_policy_selection_and_human_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_path = tmp_path / "policy.json"
    clear_policy_cache()
    started = time.perf_counter()
    rc = main(
        [
            "estimate",
            "Solve this math problem step by step: 17 * 23",
            "--budget",
            "2",
            "--policy-path",
            str(policy_path),
            "--json",
        ]
    )
    elapsed = time.perf_counter() - started
    assert rc == 0
    assert policy_path.is_file()
    assert elapsed < 2.0  # cold fallback trains the small synthetic policy (~0.4s typical)
    data = json.loads(capsys.readouterr().out)
    assert data["topology"] in ("linear", "star", "feedback", "planner_driven")

    rc = main(["estimate", CODE_TASK, "--budget", "0.001", "--topology", "linear"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Topology: linear" in captured.out
    assert "Risk: HIGH" in captured.out
    assert "Budget likely insufficient" in captured.out


def test_cli_run_mock_persists_then_report_shows_cost_and_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "cli.db"
    rc = main(
        [
            "run",
            CODE_TASK,
            "--budget",
            "10",
            "--mock",
            "--topology",
            "linear",
            "--db",
            str(db),
            "--json",
        ]
    )
    assert rc == 0
    raw = capsys.readouterr().out
    result = json.loads(raw)
    audit_id = result["audit_id"]
    assert audit_id
    assert result["status"] == "completed"
    assert result["topology"] == "linear"
    assert result["final_topology"] == "linear"
    assert result["final_answer"].startswith("Mock answer")
    assert result["total_cost_usd"] > 0
    assert result["total_tokens"] > 0
    assert len(result["steps"]) == 6
    assert result["audit_events"]
    assert db.is_file()

    rc = main(["report", "--db", str(db), "--json"])
    assert rc == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["audit_id"] == audit_id
    assert audit["run"]["status"] == "completed"
    assert audit["run"]["total_cost_usd"] == pytest.approx(result["total_cost_usd"])
    assert audit["run"]["degradation_count"] == 0
    assert audit["run"]["degradations"] == []
    assert len(audit["events"]) == len(result["audit_events"])
    assert [e["seq"] for e in audit["events"]] == list(range(1, len(audit["events"]) + 1))

    rc = main(["report", "--db", str(db), "--audit-id", audit_id])
    human = capsys.readouterr().out
    assert rc == 0
    assert f"Audit ID: {audit_id}" in human
    assert "Cost: $" in human
    assert "Degradations (0):" in human
    assert "gate:" in human


def test_cli_run_human_output_contains_trace_and_audit_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "human.db"
    rc = main(
        [
            "run",
            "Write code",
            "--budget",
            "5",
            "--mock",
            "--topology",
            "feedback",
            "--db",
            str(db),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Audit ID:" in out
    assert "Status: completed" in out
    assert "Topology: feedback -> feedback" in out
    assert "Steps (2):" in out
    assert "Audit trace (" in out


def test_cli_run_stream_events_emits_ndjson(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "stream.db"
    rc = main(
        [
            "run",
            "Solve 17 * 23 step by step",
            "--budget",
            "10",
            "--mock",
            "--topology",
            "feedback",
            "--db",
            str(db),
            "--stream-events",
            "--json",
        ]
    )
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) >= 3
    payloads = [json.loads(line) for line in lines]
    assert all("type" in p for p in payloads)
    event_payloads = [p for p in payloads if p["type"] == "audit_event"]
    assert event_payloads and payloads[-1]["type"] == "result"
    result = payloads[-1]
    assert result["audit_id"]
    assert all(p["audit_id"] == result["audit_id"] for p in payloads)
    assert len(event_payloads) == len(result["audit_events"])
    assert [p["kind"] for p in event_payloads] == [
        e["kind"] for e in result["audit_events"]
    ]


def test_cli_report_missing_run_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "empty.db"
    rc = main(["report", "--db", str(db)])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "no run found" in captured.err

    rc = main(["report", "--db", str(db), "--audit-id", "missing"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "missing" in captured.err


def test_cli_provision_error_is_reported_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(
        ["estimate", "tiny task", "--budget", "0.0001", "--topology", "linear", "--json"]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "cannot cover 2 calls" in captured.err


def test_cli_run_live_without_key_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    # .env on the developer machine may carry a real key; make this test
    # hermetic by clearing the loaded settings as well.
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "openai_base_url", "https://api.openai.com/v1")
    db = tmp_path / "live.db"
    rc = main(
        [
            "run",
            "Write code",
            "--budget",
            "1",
            "--topology",
            "linear",
            "--db",
            str(db),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "OPENAI_API_KEY" in captured.err
    assert not db.exists()
