"""Naive-CostAware baselines (plan P13 / Phase 6).

For each level L_i (i = 0..4), run ``i + 1`` identical agents in a static
linear topology with NO ILP provisioning and NO topology selection — the
paper's cheapest baseline family.  Models: DeepSeek-V3 and GPT-4.1 nano.
"""
from __future__ import annotations

from bamas.budget import BudgetTracker
from bamas.degrade import execute_gated
from bamas.llm import LLMClient
from bamas.models import AgentSlot, RunResult

# Logical model names used by the BAMAS price table / provider mapping.
MODEL_DSV3 = "deepseek-v3"
MODEL_GP_T_NANO = "gpt-4.1-nano"

TIER_A1 = "A1"
TIER_A2 = "A2"


def naive_agents(model: str, level: int) -> list[AgentSlot]:
    """``level + 1`` identical executor agents (paper: i+1 identical agents)."""
    if level < 1 or level > 5:
        raise ValueError("naive level must be in 1..5")
    tier = TIER_A1 if model == MODEL_DSV3 else TIER_A2
    tier_index = 1 if model == MODEL_DSV3 else 2
    return [
        AgentSlot(
            model=model,
            tier=tier,
            tier_index=tier_index,
            weight=1.0,
            role="executor",
        )
        for _ in range(level + 1)
    ]


def method_name(model: str, level: int) -> str:
    short = "dsv3" if model == MODEL_DSV3 else "gpt"
    return f"naive-l{level}-{short}"


async def run_naive(
    task: str,
    model: str,
    level: int,
    budget_usd: float,
    llm: LLMClient,
    *,
    t_out: int = 500,
    max_tokens: int = 512,
    max_rounds: int = 1,
    price_table: dict[str, tuple[float, float]] | None = None,
) -> RunResult:
    """Execute the naive baseline (static linear, identical agents)."""
    agents = naive_agents(model, level)
    pool = [model]
    budget = BudgetTracker(budget_usd, price_table=price_table)
    return await execute_gated(
        task,
        agents,
        llm,
        budget,
        topology="linear",
        pool=pool,
        t_out=t_out,
        max_tokens=max_tokens,
        max_rounds=max_rounds,
        slots_per_model=level + 1,
        checkpointer=None,
        audit=None,
    )
