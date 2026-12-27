"""Dry-run budget estimate (Phase 7; port of v1 ``/estimate`` without LLM calls).

Runs topology selection, ILP provisioning, and role assignment only.  The
reported cost is the ILP allocation's expected one-call-per-instance cost
(paper Eq.1-3), not a guarantee of full-run spend; actual execution is
budget-gated and may degrade.  No audit record is written for an estimate.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .budget import BudgetBand, BudgetTracker
from .ilp import provision
from .instantiate import assign_roles
from .selection import choose_topology

if TYPE_CHECKING:
    from .rl.policy import Policy

DEFAULT_POOL: tuple[str, ...] = ("deepseek-v3", "gpt-4.1-nano")
LOW_HEADROOM_PCT = 30.0
MEDIUM_HEADROOM_PCT = 10.0


def _risk_for_headroom(
    headroom_pct: float, budget_usd: float, cost_usd: float
) -> tuple[str, str | None]:
    if headroom_pct > LOW_HEADROOM_PCT:
        return "LOW", None
    if headroom_pct > MEDIUM_HEADROOM_PCT:
        return "MEDIUM", None
    return (
        "HIGH",
        (
            f"Budget likely insufficient. Estimated allocation cost ${cost_usd:.6f} "
            f"uses {max(0.0, 100.0 - headroom_pct):.1f}% of the ${budget_usd:.6g} budget; "
            "execution gates may skip steps or degrade topology."
        ),
    )


def estimate_task(
    task: str,
    budget_usd: float,
    *,
    topology: str | None = None,
    pool: Sequence[str] = DEFAULT_POOL,
    t_out: int = 500,
    slots_per_model: int = 3,
    price_table: dict[str, tuple[float, float]] | None = None,
    policy: Policy | None = None,
    policy_path: str | Path | None = None,
    band: str | BudgetBand | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable dry-run estimate; never calls an LLM."""
    BudgetTracker(budget_usd, price_table=price_table)  # validates budget > 0
    chosen = choose_topology(
        task,
        budget_usd,
        topology=topology,
        policy=policy,
        policy_path=policy_path,
        band=band,
    )
    provisioned = provision(
        list(pool),
        budget_usd,
        t_out=t_out,
        slots_per_model=slots_per_model,
        price_table=price_table,
    )
    agents = assign_roles(provisioned.selected, chosen)
    estimated_cost = float(provisioned.expected_cost_usd)
    headroom = round(max(0.0, budget_usd - estimated_cost), 12)
    headroom_pct = round(100.0 * headroom / budget_usd, 2)
    risk, warning = _risk_for_headroom(headroom_pct, budget_usd, estimated_cost)

    return {
        "task": task,
        "topology": chosen,
        "tiers": [
            {
                "model": item.model,
                "tier": item.tier,
                "tier_index": item.tier_index,
                "instances": item.instances,
                "tier_weight": item.tier_weight,
                "est_call_cost_usd": item.est_call_cost_usd,
            }
            for item in provisioned.selected
        ],
        "agents": [
            {
                "model": agent.model,
                "tier": agent.tier,
                "tier_index": agent.tier_index,
                "weight": agent.weight,
                "role": agent.role,
            }
            for agent in agents
        ],
        "estimated_cost_usd": estimated_cost,
        "budget_usd": budget_usd,
        "headroom_usd": headroom,
        "budget_headroom_pct": headroom_pct,
        "risk_level": risk,
        "budget_warning": warning,
        "price_table_date": provisioned.price_table_date,
        "arena_snapshot": provisioned.arena_snapshot,
        "t_out": t_out,
        "slots_per_model": slots_per_model,
        "estimate_scope": "ILP allocation expected one-call-per-instance cost",
    }


__all__ = ["DEFAULT_POOL", "estimate_task"]
