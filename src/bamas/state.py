"""LangGraph state for gated BAMAS execution (Phase 4).

Only ``steps`` is annotated (reducer-merged by the checkpointer); projection
functions must never set annotated fields, or accumulated work is duplicated.
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from .models import AgentSlot, StepResult


def _merge_steps(
    left: list[StepResult] | None, right: list[StepResult] | None
) -> list[StepResult]:
    return (left or []) + (right or [])


ANNOTATED_FIELDS: frozenset[str] = frozenset({"steps"})


class BamasState(TypedDict):
    # Configuration carried across graph switches.
    task: str
    topology: str
    pool: list[str]
    agents: list[AgentSlot]
    t_out: int
    max_tokens: int
    max_rounds: int

    # Artifacts carried by projections (N4).
    plan: list[str]
    plan_raw: str
    current_output: str
    accepted_outputs: list[str]
    candidates: list[str]
    critique_feedback: str
    final_answer: str

    # Control plane.
    status: str              # running | completed | budget_exhausted | max_rounds | circuit_breaker | ...
    gate_action: str
    projected_overrun: bool
    tier_downgraded: bool
    cursor: int              # linear executor pointer
    plan_step_index: int     # planner_driven step pointer
    feedback_round: int      # feedback loop pointer
    branch_caps: list[float]

    # Cost baseline: live spend = base + sum(cost deltas in steps) (N7).
    base_consumed_usd: float
    base_consumed_tokens: int

    # Only annotated field — preserved/reduced by the checkpointer.
    steps: Annotated[list[StepResult], _merge_steps]


def initial_state(
    *,
    task: str,
    topology: str,
    agents: list[AgentSlot],
    pool: list[str],
    t_out: int = 500,
    max_tokens: int = 512,
    max_rounds: int = 4,
    base_consumed_usd: float = 0.0,
    base_consumed_tokens: int = 0,
) -> BamasState:
    return BamasState(
        task=task,
        topology=topology,
        pool=list(pool),
        agents=list(agents),
        t_out=t_out,
        max_tokens=max_tokens,
        max_rounds=max_rounds,
        plan=[],
        plan_raw="",
        current_output="",
        accepted_outputs=[],
        candidates=[],
        critique_feedback="",
        final_answer="",
        status="running",
        gate_action="continue",
        projected_overrun=False,
        tier_downgraded=False,
        cursor=0,
        plan_step_index=0,
        feedback_round=0,
        branch_caps=[],
        base_consumed_usd=base_consumed_usd,
        base_consumed_tokens=base_consumed_tokens,
        steps=[],
    )


def best_output(state: BamasState | dict[str, Any]) -> str:
    """Best available answer for best-effort finalize (never empty if any output exists)."""
    current = state.get("current_output") or ""
    if current:
        return current
    accepted = state.get("accepted_outputs") or []
    if accepted:
        return accepted[-1]
    return state.get("final_answer") or ""
