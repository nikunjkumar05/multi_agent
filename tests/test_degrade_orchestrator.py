"""Phase 4 orchestrator tests: fallbacks, cycle limit, max degradations,
tier downgrade, wall-clock timeout, and the 110% circuit breaker (N2/N9/N10)."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from bamas.audit import AuditLog
from bamas.budget import BudgetTracker
from bamas.config import settings
from bamas.degrade import execute_gated, project_with_fallback
from bamas.instantiate import with_roles
from bamas.llm import ScriptedLLM, scripted
from bamas.models import AgentSlot, StepResult
from bamas.projection import ProjectionError, carry_state, project_state
from bamas.state import initial_state

TABLE = {"cheap": (10.0, 30.0), "mid": (100.0, 300.0), "frontier": (500.0, 1500.0)}


def _agents(topology: str = "planner_driven") -> list[AgentSlot]:
    slots = [
        AgentSlot("frontier", "A1", 1, 10.0, "executor"),
        AgentSlot("mid", "A2", 2, 3.0, "executor"),
        AgentSlot("cheap", "A3", 3, 1.0, "executor"),
    ]
    return with_roles(slots, topology)


def _state(topology: str) -> dict[str, Any]:
    state: dict[str, Any] = dict(initial_state(
        task="t", topology=topology, agents=_agents(topology),
        pool=["frontier", "mid", "cheap"], t_out=0,
    ))
    state["accepted_outputs"] = ["a", "b"]
    state["current_output"] = "b"
    state["plan"] = ["p"]
    state["critique_feedback"] = "c"
    state["steps"] = [StepResult(1, "execute", "cheap", "executor", "a", 10, 5, 0.01)]
    return state


class _Interrupt:
    def __init__(self, value: Any) -> None:
        self.value = value


class _Snapshot:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class FakeGraph:
    """Scripted stand-in for a compiled topology graph.

    Outcomes are ``("interrupt", {"payload": ..., "work": {...}})`` or
    ``("final", {...state update...})``. Mimics checkpoint semantics:
    non-annotated fields replace, annotated ``steps`` concat.
    """

    def __init__(self, outcomes: list[tuple[str, Any]], *, delay: float = 0.0) -> None:
        self._outcomes = list(outcomes)
        self._delay = delay
        self._store: dict[str, Any] = {}

    @property
    def state(self) -> dict[str, Any]:
        return self._store

    def _apply(self, update: dict[str, Any]) -> None:
        for k, v in update.items():
            if k == "steps":
                self._store[k] = list(self._store.get(k, [])) + list(v)
            else:
                self._store[k] = v

    async def ainvoke(self, inp: Any, config: Any) -> Any:
        if inp is not None:
            self._store.clear()
            self._store.update(inp)
        if self._delay:
            await asyncio.sleep(self._delay)
        kind, data = self._outcomes.pop(0)
        if kind == "interrupt":
            work = data.get("work")
            if work:
                self._apply(work)
            return {"__interrupt__": [_Interrupt(data["payload"])]}
        self._apply(data)
        return dict(self._store)

    def get_state(self, config: Any) -> _Snapshot:
        return _Snapshot(dict(self._store))

    def update_state(self, config: Any, update: dict[str, Any]) -> None:
        self._apply(update)


def _install(monkeypatch: pytest.MonkeyPatch, graphs: list[FakeGraph]) -> list[str]:
    calls: list[str] = []
    # One shared store emulates one MemorySaver/thread across compiled graphs.
    shared: dict[str, Any] = {}
    for graph in graphs:
        graph._store = shared

    def fake_build(topology: str, *, llm: Any, budget: Any, audit: Any,
                   checkpointer: Any = None) -> FakeGraph:
        graph = graphs[len(calls)]
        calls.append(topology)
        return graph

    monkeypatch.setattr("bamas.degrade.build_topology_graph", fake_build)
    return calls


# ── projection fallback ────────────────────────────────────────────────
def test_projection_failure_falls_back_to_linear(monkeypatch: pytest.MonkeyPatch):
    state = _state("planner_driven")
    budget = BudgetTracker(1.0, price_table=TABLE)
    budget.consumed_usd = 0.3
    audit = AuditLog()

    def fake_project(s: Any, frm: str, to: str) -> dict[str, Any]:
        if to == "linear":
            return carry_state(s, topology="linear")
        raise ProjectionError("intentional failure")

    monkeypatch.setattr("bamas.degrade.project_state", fake_project)
    target, projected, identity_fallback = project_with_fallback(
        state, "planner_driven", "feedback", visited={"planner_driven"},
        budget=budget, audit=audit,
    )
    assert target == "linear"
    assert identity_fallback is False
    assert projected["topology"] == "linear"
    assert "steps" not in projected
    assert projected["accepted_outputs"] == ["a", "b"]
    assert projected["plan"] == ["p"]
    actions = [e.action for e in audit.events()]
    assert actions == ["projection_error", "fallback_linear"]


def test_projection_double_failure_continues_current_topology(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _state("planner_driven")
    budget = BudgetTracker(1.0, price_table=TABLE)
    budget.consumed_usd = 0.3
    audit = AuditLog()

    def always_fail(s: Any, frm: str, to: str) -> dict[str, Any]:
        raise ProjectionError("boom")

    monkeypatch.setattr("bamas.degrade.project_state", always_fail)
    target, projected, identity_fallback = project_with_fallback(
        state, "planner_driven", "feedback", visited={"planner_driven"},
        budget=budget, audit=audit,
    )
    assert target == "planner_driven"
    assert identity_fallback is True
    assert projected["topology"] == "planner_driven"
    assert "steps" not in projected
    assert projected["accepted_outputs"] == ["a", "b"]
    assert projected["critique_feedback"] == "c"
    assert [e.action for e in audit.events()] == [
        "projection_error", "projection_error", "continue_current"
    ]


# ── orchestrator cycle / max degradation limits ────────────────────────
@pytest.mark.asyncio
async def test_cycle_detection_stops_and_keeps_artifacts(monkeypatch: pytest.MonkeyPatch):
    g1 = FakeGraph([("interrupt", {
        "payload": {"action": "degrade", "reason": "test_cycle", "to_topology": "feedback"},
        "work": {
            "accepted_outputs": ["partial1"],
            "current_output": "partial1",
            "steps": [StepResult(1, "execute", "cheap", "executor", "partial1", 10, 5, 0.01)],
        },
    })])
    g2 = FakeGraph([("interrupt", {
        "payload": {"action": "degrade", "reason": "loop", "to_topology": "planner_driven"},
    })])
    calls = _install(monkeypatch, [g1, g2])
    res = await execute_gated(
        "task", _agents("planner_driven"), ScriptedLLM([]),
        BudgetTracker(1.0, price_table=TABLE), topology="planner_driven",
        pool=["frontier", "mid", "cheap"], t_out=0,
    )
    assert res.status == "cycle_detected"
    assert res.final_topology == "feedback"
    assert len(res.degradations) == 1
    assert res.final_answer == "partial1"
    assert [s.output for s in res.steps] == ["partial1"]   # steps preserved
    assert calls == ["planner_driven", "feedback"]
    stops = [e for e in res.audit_events if e.kind == "stop"]
    assert stops and stops[0].action == "cycle_detected"


@pytest.mark.asyncio
async def test_max_degradations_stops_with_best_effort(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_degradations", 2)
    g1 = FakeGraph([("interrupt", {
        "payload": {"action": "degrade", "reason": "d1", "to_topology": "feedback"},
    })])
    g2 = FakeGraph([("interrupt", {
        "payload": {"action": "degrade", "reason": "d2", "to_topology": "star"},
    })])
    g3 = FakeGraph([("interrupt", {
        "payload": {"action": "degrade", "reason": "d3", "to_topology": "linear"},
    })])
    calls = _install(monkeypatch, [g1, g2, g3])
    res = await execute_gated(
        "task", _agents("planner_driven"), ScriptedLLM([]),
        BudgetTracker(1.0, price_table=TABLE), topology="planner_driven",
        pool=["frontier", "mid", "cheap"], t_out=0,
    )
    assert res.status == "max_degradations"
    assert res.final_topology == "star"
    assert [(d.from_topology, d.to_topology) for d in res.degradations] == [
        ("planner_driven", "feedback"), ("feedback", "star")
    ]
    assert calls == ["planner_driven", "feedback", "star"]
    stops = [e for e in res.audit_events if e.kind == "stop"]
    assert stops and stops[0].action == "max_degradations"


# ── TIER_DOWNGRADE re-provision ────────────────────────────────────────
@pytest.mark.asyncio
async def test_tier_downgrade_reprovisions_remaining_budget(monkeypatch: pytest.MonkeyPatch):
    budget = BudgetTracker(1.0, price_table=TABLE)
    budget.consumed_usd = 0.75
    budget.consumed_tokens = 100
    g1 = FakeGraph([("interrupt", {
        "payload": {"action": "downgrade_tiers", "reason": "tier_downgrade_band",
                    "from_topology": "linear"},
        "work": {"accepted_outputs": ["pre tier draft"], "current_output": "pre tier draft"},
    })])
    g2 = FakeGraph([("final", {"status": "completed", "final_answer": "reprovisioned done"})])
    calls = _install(monkeypatch, [g1, g2])
    res = await execute_gated(
        "task", _agents("linear"), ScriptedLLM([]), budget, topology="linear",
        pool=["cheap", "mid"], t_out=0, slots_per_model=3,
    )
    assert res.status == "completed"
    assert res.final_answer == "reprovisioned done"
    assert res.final_topology == "linear"
    assert res.degradations == []
    assert calls == ["linear", "linear"]
    tier_events = [e for e in res.audit_events if e.kind == "tier_downgrade"]
    assert len(tier_events) == 1
    assert tier_events[0].action == "downgrade_tiers"
    assert tier_events[0].reason.startswith("reprovisioned:")
    assert g2.state["tier_downgraded"] is True
    assert g2.state["accepted_outputs"] == ["pre tier draft"]
    new_agents = g2.state["agents"]
    assert new_agents and all(a.model in ("cheap", "mid") for a in new_agents)
    assert all(a.role == "executor" for a in new_agents)


@pytest.mark.asyncio
async def test_tier_provision_failure_falls_back_one_rung(monkeypatch: pytest.MonkeyPatch):
    budget = BudgetTracker(0.03, price_table=TABLE)
    budget.consumed_usd = 0.0225  # 75%; remaining 0.0075 < 2 * cheapest 0.005
    g1 = FakeGraph([("interrupt", {
        "payload": {"action": "downgrade_tiers", "reason": "tier_downgrade_band",
                    "from_topology": "feedback"},
        "work": {"accepted_outputs": ["feedback draft"], "current_output": "feedback draft"},
    })])
    g2 = FakeGraph([("final", {"status": "completed", "final_answer": "star done"})])
    calls = _install(monkeypatch, [g1, g2])
    res = await execute_gated(
        "task", _agents("feedback"), ScriptedLLM([]), budget, topology="feedback",
        pool=["cheap", "mid"], t_out=0, slots_per_model=3,
    )
    assert res.status == "completed"
    assert res.final_topology == "star"
    assert len(res.degradations) == 1
    deg = res.degradations[0]
    assert (deg.from_topology, deg.to_topology) == ("feedback", "star")
    assert deg.reason.startswith("tier_reprovision_failed:ProvisionError")
    assert calls == ["feedback", "star"]
    assert g2.state["tier_downgraded"] is True   # avoid re-failing at the new rung
    assert g2.state["accepted_outputs"] == ["feedback draft"]
    assert all(a.role == "executor" for a in g2.state["agents"])
    kinds_actions = [(e.kind, e.action) for e in res.audit_events]
    assert ("tier_downgrade", "fallback_degrade") in kinds_actions
    assert ("degradation", "degrade") in kinds_actions


# ── wall-clock timeout & circuit breaker ───────────────────────────────
@pytest.mark.asyncio
async def test_wall_clock_timeout_finalizes_best_effort(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "degrade_wall_clock_s", 0.01)
    slow = FakeGraph([("final", {"status": "completed", "final_answer": "x"})], delay=0.2)
    _install(monkeypatch, [slow])
    res = await execute_gated(
        "task", _agents("linear"), ScriptedLLM([]),
        BudgetTracker(1.0, price_table=TABLE), topology="linear",
        pool=["frontier", "mid", "cheap"], t_out=0,
    )
    assert res.status == "timed_out"
    stops = [e for e in res.audit_events if e.kind == "stop"]
    assert stops and stops[0].action == "timed_out"


@pytest.mark.asyncio
async def test_circuit_breaker_at_forced_111_percent():
    budget = BudgetTracker(0.01, price_table=TABLE)
    agents = [AgentSlot("cheap", "A1", 1, 1.0, "executor")]
    llm = ScriptedLLM([scripted("too expensive", tokens_in=1110, tokens_out=0)])
    res = await execute_gated(
        "task", agents, llm, budget, topology="linear",
        pool=["cheap", "mid"], t_out=0,
    )
    assert res.status == "circuit_breaker"
    assert res.final_answer == "too expensive"
    assert res.total_cost_usd == pytest.approx(0.0111)
    assert len(res.steps) == 1
    assert len(llm.calls) == 1   # hard stop: no further LLM calls
    assert res.degradations == []
    assert any(e.kind == "circuit_breaker" and e.action == "emergency_stop"
               for e in res.audit_events)
    assert any(e.kind == "gate" and e.action == "emergency_stop"
               for e in res.audit_events)


# ── real graph projections compile (6 edges) ───────────────────────────
def test_real_projection_matrix_from_graph_interrupt_state():
    base = _state("feedback")
    for to in ("star", "linear"):
        projected = project_state(base, "feedback", to)
        assert projected["topology"] == to
        assert "steps" not in projected
