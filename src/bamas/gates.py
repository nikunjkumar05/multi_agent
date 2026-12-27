"""Budget gates — pure decision logic + thin LangGraph interrupt node (Phase 4, N1/N2/N5).

Precedence (documented in docs/budget-enforcement.md):
  1. >=110%  -> emergency_stop (circuit breaker; even after work is done)
  2. work done -> continue
  3. >=95%   -> stop (budget_exhausted)
  4. judge unaffordable -> skip_judge (early best-effort finalize)
  5. >=80% and non-linear -> degrade straight to linear (fast path)
  6. 70-80% band + not yet tier-downgraded -> downgrade_tiers (re-run ILP)
  7. projected overrun -> degrade one rung down the ladder
  8. continue
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from langgraph.types import interrupt

from .audit import AuditLog
from .budget import BudgetBand, BudgetTracker
from .config import settings
from .ladder import next_rung
from .models import AuditEvent
from .state import BamasState, best_output
from .topologies.common import est_call_cost


class GateAction(str, Enum):
    CONTINUE = "continue"
    SKIP_JUDGE = "skip_judge"
    DOWNGRADE_TIERS = "downgrade_tiers"
    DEGRADE = "degrade"
    STOP = "stop"                     # >=95% budget-exhausted stop
    EMERGENCY_STOP = "emergency_stop"  # >=110% circuit breaker


@dataclass(frozen=True)
class GateDecision:
    action: GateAction
    reason: str
    fraction_spent: float
    band: BudgetBand
    target_topology: str | None = None


def evaluate_gate(
    *,
    fraction_spent: float,
    topology: str,
    band: BudgetBand,
    next_is_judge: bool = False,
    pre_llm_ok: bool = True,
    next_call_cost_usd: float | None = None,
    remaining_usd: float | None = None,
    tier_downgraded: bool = False,
    projected_overrun: bool = False,
    fallback_rung: str | None = None,
    has_more_work: bool = True,
    fast_path_at: float | None = None,
    stop_at: float | None = None,
    circuit_breaker_at: float | None = None,
) -> GateDecision:
    """Pure gate decision; no I/O, no graph state mutation."""
    cb = settings.circuit_breaker_at if circuit_breaker_at is None else circuit_breaker_at
    stop = settings.stop_at if stop_at is None else stop_at
    fast = settings.fast_path_at if fast_path_at is None else fast_path_at

    if fraction_spent >= cb:
        return GateDecision(GateAction.EMERGENCY_STOP, "circuit_breaker_110", fraction_spent, band)
    if not has_more_work:
        return GateDecision(GateAction.CONTINUE, "work_done", fraction_spent, band)
    if fraction_spent >= stop:
        return GateDecision(GateAction.STOP, "budget_exhausted_stop", fraction_spent, band)
    if next_is_judge:
        too_costly = (
            next_call_cost_usd is not None
            and remaining_usd is not None
            and next_call_cost_usd > remaining_usd
        )
        if (not pre_llm_ok) or too_costly:
            return GateDecision(GateAction.SKIP_JUDGE, "judge_unaffordable", fraction_spent, band)
    if fraction_spent >= fast and topology != "linear":
        return GateDecision(
            GateAction.DEGRADE, "fast_path_80", fraction_spent, band, target_topology="linear"
        )
    if band is BudgetBand.TIER_DOWNGRADE and fraction_spent < fast and not tier_downgraded:
        return GateDecision(GateAction.DOWNGRADE_TIERS, "tier_downgrade_band", fraction_spent, band)
    if projected_overrun and fallback_rung is not None and fallback_rung != topology:
        return GateDecision(
            GateAction.DEGRADE, "projected_overrun", fraction_spent, band,
            target_topology=fallback_rung,
        )
    return GateDecision(GateAction.CONTINUE, "healthy", fraction_spent, band)


def projected_cost_exceeds(costs: list[float], remaining_usd: float) -> bool:
    """True when the projected remaining calls cannot be paid from remaining budget."""
    return bool(costs) and sum(costs) > remaining_usd


def sync_budget_from_state(budget: BudgetTracker, state: BamasState | dict[str, Any]) -> None:
    """N5: gates live-sync BudgetTracker from checkpointed step deltas (N7)."""
    steps = state.get("steps") or []
    budget.consumed_usd = float(state.get("base_consumed_usd", 0.0)) + sum(
        s.cost_usd for s in steps
    )
    budget.consumed_tokens = int(state.get("base_consumed_tokens", 0)) + sum(
        s.tokens_in + s.tokens_out for s in steps
    )


def make_gate_node(
    *,
    barrier: str,
    budget: BudgetTracker,
    audit: AuditLog,
    next_is_judge: bool = False,
    judge_role: str = "critic",
) -> Callable[[BamasState], dict[str, Any]]:
    """Build a thin gate node: sync tracker, decide, record, maybe interrupt()."""

    def gate_node(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        fraction = budget.fraction_spent
        remaining = budget.remaining()
        topology = state["topology"]
        judge_cost: float | None = None
        if next_is_judge:
            judges = [a for a in state["agents"] if a.role == judge_role]
            if judges:
                judge_cost = est_call_cost(
                    judges[0].model, state["t_out"], budget.price_table
                )
        decision = evaluate_gate(
            fraction_spent=fraction,
            topology=topology,
            band=budget.band,
            next_is_judge=next_is_judge,
            pre_llm_ok=budget.pre_llm_ok(),
            next_call_cost_usd=judge_cost,
            remaining_usd=remaining,
            tier_downgraded=state["tier_downgraded"],
            projected_overrun=state["projected_overrun"],
            fallback_rung=next_rung(topology),
            has_more_work=state["status"] == "running",
        )
        audit.record(AuditEvent(
            kind="gate",
            from_topology=topology,
            to_topology=decision.target_topology,
            action=decision.action.value,
            reason=f"{barrier}:{decision.reason}",
            tokens=budget.consumed_tokens,
            cost_usd=budget.consumed_usd,
            spent_fraction=fraction,
        ))

        if decision.action in (GateAction.DEGRADE, GateAction.DOWNGRADE_TIERS):
            interrupt({
                "action": decision.action.value,
                "reason": decision.reason,
                "barrier": barrier,
                "from_topology": topology,
                "to_topology": decision.target_topology,
                "spent_fraction": fraction,
                "tokens": budget.consumed_tokens,
                "cost_usd": budget.consumed_usd,
            })
            # Resuming the *same* graph after a degradation is not supported:
            # the orchestrator always projects to a new graph.
            return {}

        if decision.action is GateAction.CONTINUE:
            return {"gate_action": GateAction.CONTINUE.value, "projected_overrun": False}

        best = best_output(state)
        status = (
            "circuit_breaker"
            if decision.action is GateAction.EMERGENCY_STOP
            else "budget_exhausted"
        )
        return {
            "gate_action": decision.action.value,
            "status": status,
            "final_answer": best,
            "current_output": best,
            "projected_overrun": False,
        }

    return gate_node
