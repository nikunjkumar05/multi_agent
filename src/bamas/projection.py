"""State projection between paper topologies — exactly 6 directed edges (N4).

Projections are pure Python ($0 LLM). They carry accepted artifacts and never
touch annotated fields (``steps`` is reducer-merged by the checkpointer).
On projection failure the orchestrator falls back to linear, then to
continuing the current topology (never crash).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .instantiate import with_roles
from .models import AgentSlot
from .state import ANNOTATED_FIELDS, BamasState

EdgeFn = Callable[[dict[str, Any]], dict[str, Any]]
ProjectionInput = BamasState | dict[str, Any]


class ProjectionError(ValueError):
    """Unknown projection edge or invalid projection output."""


def _assert_no_annotated_fields(result: dict[str, Any], edge: str) -> dict[str, Any]:
    leaked = ANNOTATED_FIELDS & result.keys()
    if leaked:
        raise ProjectionError(
            f"Projection {edge} leaked annotated fields: {sorted(leaked)}; "
            "the checkpointer preserves them and they must not be set."
        )
    return result


def carry_state(
    state: ProjectionInput,
    *,
    topology: str,
    agents: Sequence[AgentSlot] | None = None,
) -> dict[str, Any]:
    """Common carry for projection / same-topology rebuild (no annotated fields).

    Preserves artifacts (plan, accepted outputs, critique feedback, current
    output) and cost baseline; resets loop pointers and transient gate flags.
    Agents are re-roled for the target topology unless explicit agents are passed.
    """
    if agents is None:
        carried_agents = with_roles(state.get("agents") or [], topology)
    else:
        carried_agents = list(agents)
    carried: dict[str, Any] = {
        "task": state.get("task", ""),
        "topology": topology,
        "pool": list(state.get("pool") or []),
        "agents": carried_agents,
        "t_out": int(state.get("t_out", 500)),
        "max_tokens": int(state.get("max_tokens", 512)),
        "max_rounds": int(state.get("max_rounds", 4)),
        "plan": list(state.get("plan") or []),
        "plan_raw": state.get("plan_raw", ""),
        "current_output": state.get("current_output", ""),
        "accepted_outputs": list(state.get("accepted_outputs") or []),
        "candidates": [],
        "critique_feedback": state.get("critique_feedback", ""),
        "final_answer": "",
        "status": "running",
        "gate_action": "continue",
        "projected_overrun": False,
        "tier_downgraded": bool(state.get("tier_downgraded", False)),
        "cursor": 0,
        "plan_step_index": 0,
        "feedback_round": 0,
        "branch_caps": [],
        "base_consumed_usd": float(state.get("base_consumed_usd", 0.0)),
        "base_consumed_tokens": int(state.get("base_consumed_tokens", 0)),
    }
    return _assert_no_annotated_fields(carried, f"*→{topology}")


def _project_planner_driven_to_feedback(state: dict[str, Any]) -> dict[str, Any]:
    """planner_driven → feedback: carry plan, accepted outputs, critique history."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="feedback"), "planner_driven→feedback"
    )


def _project_planner_driven_to_star(state: dict[str, Any]) -> dict[str, Any]:
    """planner_driven → star: carry plan + prior accepted work as context for branches."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="star"), "planner_driven→star"
    )


def _project_planner_driven_to_linear(state: dict[str, Any]) -> dict[str, Any]:
    """planner_driven → linear: carry plan + last output as handoff context."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="linear"), "planner_driven→linear"
    )


def _project_feedback_to_star(state: dict[str, Any]) -> dict[str, Any]:
    """feedback → star: reuse current draft as prior context for parallel branches."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="star"), "feedback→star"
    )


def _project_feedback_to_linear(state: dict[str, Any]) -> dict[str, Any]:
    """feedback → linear: hand the current draft to sequential executors."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="linear"), "feedback→linear"
    )


def _project_star_to_linear(state: dict[str, Any]) -> dict[str, Any]:
    """star → linear: carry branch/synthesis artifacts into refinement handoff."""
    return _assert_no_annotated_fields(
        carry_state(state, topology="linear"), "star→linear"
    )


_PROJECTIONS: dict[tuple[str, str], EdgeFn] = {
    ("planner_driven", "feedback"): _project_planner_driven_to_feedback,
    ("planner_driven", "star"): _project_planner_driven_to_star,
    ("planner_driven", "linear"): _project_planner_driven_to_linear,
    ("feedback", "star"): _project_feedback_to_star,
    ("feedback", "linear"): _project_feedback_to_linear,
    ("star", "linear"): _project_star_to_linear,
}

VALID_PROJECTION_EDGES: tuple[tuple[str, str], ...] = tuple(_PROJECTIONS.keys())


def project_state(state: ProjectionInput, from_topology: str, to_topology: str) -> dict[str, Any]:
    """Project state across one of the 6 valid degradation edges."""
    edge = (from_topology, to_topology)
    fn = _PROJECTIONS.get(edge)
    if fn is None:
        raise ProjectionError(f"Unknown projection edge: {from_topology} → {to_topology}")
    raw = dict(state)
    projected = fn(raw)
    return _assert_no_annotated_fields(projected, f"{from_topology}→{to_topology}")
