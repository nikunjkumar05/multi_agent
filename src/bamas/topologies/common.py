"""Shared helpers — call_agent() charges DELTA-only cost (N7)."""
from typing import Any

from ..budget import BudgetTracker
from ..cost import call_cost_usd
from ..llm import LLMClient
from ..models import AgentSlot, StepResult

PAPER_T_IN = 500   # same estimate as paper Eq.1


async def call_agent(llm: LLMClient, budget: BudgetTracker, agent: AgentSlot,
                     messages: list[dict[str, Any]], index: int, kind: str,
                     max_tokens: int = 512) -> StepResult:
    out = await llm.acall(model=agent.model, messages=messages, max_tokens=max_tokens)
    d = budget.charge(agent.model, out.tokens_in, out.tokens_out)   # delta, never cumulative
    return StepResult(index=index, kind=kind, agent=agent.model, role=agent.role,
                      output=out.text, tokens_in=out.tokens_in,
                      tokens_out=out.tokens_out, cost_usd=d.cost_usd)


def msg(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


def est_call_cost(model: str, t_out: int, price_table: dict[str, tuple[float, float]] | None = None) -> float:
    return call_cost_usd(model, PAPER_T_IN, t_out, price_table)


def sum_cost(steps: list[StepResult]) -> float:
    return sum(s.cost_usd for s in steps)


def sum_tokens(steps: list[StepResult]) -> int:
    return sum(s.tokens_in + s.tokens_out for s in steps)
