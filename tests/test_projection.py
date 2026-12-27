"""Phase 4 state projection matrix (N4): 6 edges, artifacts, no annotated leakage."""
from __future__ import annotations

import pytest

from bamas.instantiate import with_roles
from bamas.models import AgentSlot, StepResult
from bamas.projection import (
    VALID_PROJECTION_EDGES,
    ProjectionError,
    _assert_no_annotated_fields,
    carry_state,
    project_state,
)
from bamas.state import initial_state


def _agents() -> list[AgentSlot]:
    return [
        AgentSlot(model="frontier", tier="A1", tier_index=1, weight=10.0, role="planner"),
        AgentSlot(model="mid", tier="A2", tier_index=2, weight=3.0, role="critic"),
        AgentSlot(model="cheap", tier="A3", tier_index=3, weight=1.0, role="executor"),
    ]


def _state(topology: str = "planner_driven") -> dict:
    state = initial_state(task="solve x", topology=topology, agents=_agents(),
                          pool=["frontier", "mid", "cheap"], t_out=0)
    state["plan"] = ["outline", "write"]
    state["plan_raw"] = "1. outline\n2. write"
    state["accepted_outputs"] = ["accepted one", "accepted two"]
    state["critique_feedback"] = "make it tighter"
    state["current_output"] = "accepted two"
    state["candidates"] = ["cand a", "cand b"]
    state["final_answer"] = "old final"
    state["steps"] = [
        StepResult(1, "plan", "frontier", "planner", "plan", 10, 5, 0.001),
        StepResult(2, "execute", "cheap", "executor", "work", 20, 10, 0.002),
    ]
    state["base_consumed_usd"] = 0.25
    state["tier_downgraded"] = True
    return state


def test_exactly_six_projection_edges():
    assert set(VALID_PROJECTION_EDGES) == {
        ("planner_driven", "feedback"),
        ("planner_driven", "star"),
        ("planner_driven", "linear"),
        ("feedback", "star"),
        ("feedback", "linear"),
        ("star", "linear"),
    }
    assert len(VALID_PROJECTION_EDGES) == 6


@pytest.mark.parametrize("from_topo,to_topo", VALID_PROJECTION_EDGES)
def test_each_edge_carries_artifacts_and_never_leaks_annotated(from_topo, to_topo):
    state = _state(from_topo)
    projected = project_state(state, from_topo, to_topo)
    assert "steps" not in projected
    assert projected["topology"] == to_topo
    assert projected["plan"] == ["outline", "write"]
    assert projected["accepted_outputs"] == ["accepted one", "accepted two"]
    assert projected["critique_feedback"] == "make it tighter"
    assert projected["current_output"] == "accepted two"
    assert projected["base_consumed_usd"] == 0.25
    assert projected["tier_downgraded"] is True
    assert projected["status"] == "running"
    # Roles must match the target topology.
    roles_by_topo = {
        "planner_driven": ["planner", "critic", "executor"],
        "feedback": ["critic", "executor", "executor"],
        "star": ["executor", "executor", "executor"],
        "linear": ["executor", "executor", "executor"],
    }
    assert [a.role for a in projected["agents"]] == roles_by_topo[to_topo]
    # Checkpoint state (annotated steps) untouched by projection.
    assert len(state["steps"]) == 2


def test_ladder_chain_never_decreases_accepted_artifacts():
    state: dict = _state("planner_driven")
    accepted_counts = [len(state["accepted_outputs"])]
    for frm, to in (("planner_driven", "feedback"), ("feedback", "star"), ("star", "linear")):
        state = project_state(state, frm, to)
        assert state["plan"] == ["outline", "write"]
        assert state["critique_feedback"] == "make it tighter"
        accepted_counts.append(len(state["accepted_outputs"]))
    assert accepted_counts == [2, 2, 2, 2]
    assert state["topology"] == "linear"


@pytest.mark.parametrize("edge", [
    ("linear", "star"),
    ("star", "feedback"),
    ("feedback", "planner_driven"),
    ("planner_driven", "planner_driven"),
    ("linear", "linear"),
    ("warp", "linear"),
])
def test_invalid_edges_raise_projection_error(edge):
    with pytest.raises(ProjectionError):
        project_state(_state(), edge[0], edge[1])


def test_annotated_leak_guard():
    with pytest.raises(ProjectionError, match="steps"):
        _assert_no_annotated_fields({"steps": []}, "test→edge")


def test_carry_state_for_tier_reprovision_with_explicit_agents():
    state = _state("linear")
    new_agents = with_roles(
        [AgentSlot(model="cheap", tier="A2", tier_index=2, weight=1.0, role="executor"),
         AgentSlot(model="cheap", tier="A2", tier_index=2, weight=1.0, role="executor")],
        "linear",
    )
    carried = carry_state(state, topology="linear", agents=new_agents)
    assert "steps" not in carried
    assert carried["agents"] == new_agents
    assert carried["accepted_outputs"] == ["accepted one", "accepted two"]
    assert carried["cursor"] == 0 and carried["plan_step_index"] == 0
    assert carried["projected_overrun"] is False and carried["gate_action"] == "continue"
