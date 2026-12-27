"""Orchestration: provision -> instantiate -> gated execution (Phase 4)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .audit import AuditLog
from .budget import BudgetBand, BudgetTracker
from .degrade import execute_gated
from .ilp import provision
from .instantiate import assign_roles
from .llm import LLMClient
from .models import RunResult
from .rl.dataset import TOPOLOGY_ARMS
from .rl.policy import Policy
from .selection import choose_topology

_TOPOLOGIES = TOPOLOGY_ARMS


async def run_task(
    task: str,
    budget_usd: float,
    *,
    llm: LLMClient,
    topology: str | None = None,
    pool: Sequence[str] = ("deepseek-v3", "gpt-4.1-nano"),
    t_out: int = 500,
    max_tokens: int = 512,
    max_rounds: int = 4,
    slots_per_model: int = 3,
    price_table: dict[str, tuple[float, float]] | None = None,
    policy: Policy | None = None,
    policy_path: str | Path | None = None,
    band: str | BudgetBand | None = None,
    audit: AuditLog | None = None,
) -> RunResult:
    chosen = choose_topology(
        task,
        budget_usd,
        topology=topology,
        policy=policy,
        policy_path=policy_path,
        band=band,
    )
    budget = BudgetTracker(budget_usd, price_table=price_table)
    prov = provision(
        list(pool),
        budget_usd,
        t_out=t_out,
        slots_per_model=slots_per_model,
        price_table=price_table,
    )
    agents = assign_roles(prov.selected, chosen)
    return await execute_gated(
        task,
        agents,
        llm,
        budget,
        topology=chosen,
        pool=list(pool),
        t_out=t_out,
        max_tokens=max_tokens,
        max_rounds=max_rounds,
        slots_per_model=slots_per_model,
        audit=audit,
    )
