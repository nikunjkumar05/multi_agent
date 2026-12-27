"""Star: parallel branches + synthesis. Branch caps pre-allocated (N8)."""
import asyncio

from ..budget import BudgetTracker
from ..llm import LLMClient, LLMResult
from ..models import AgentSlot, RunResult, StepResult
from .common import call_agent, est_call_cost, msg, sum_cost, sum_tokens


async def run_star(task: str, agents: list[AgentSlot], llm: LLMClient,
                   budget: BudgetTracker, *, max_tokens: int = 512,
                   t_out: int = 500) -> RunResult:
    execs = [a for a in agents if a.role == "executor"]
    if not execs:
        raise ValueError("star needs at least one executor")
    if not budget.pre_llm_ok():
        return RunResult(task, "star", "budget_exhausted", "", [], 0.0, 0)
    caps = budget.branch_caps(len(execs))

    async def solve(agent: AgentSlot, cap: float) -> LLMResult | None:
        if cap <= 0 or est_call_cost(agent.model, t_out, budget.price_table) > cap:
            return None
        return await llm.acall(model=agent.model,
                               messages=msg(f"Task:\n{task}\nSolve it independently."),
                               max_tokens=max_tokens)

    raw = await asyncio.gather(*[solve(a, c) for a, c in zip(execs, caps)])

    steps: list[StepResult] = []
    for agent, out in zip(execs, raw):
        if out is None:
            continue
        d = budget.charge(agent.model, out.tokens_in, out.tokens_out)
        steps.append(StepResult(len(steps) + 1, "execute", agent.model, "executor",
                                out.text, out.tokens_in, out.tokens_out, d.cost_usd))
    if not steps:
        return RunResult(task, "star", "budget_exhausted", "", [], 0.0, 0)
    if not budget.pre_llm_ok():
        return RunResult(task, "star", "budget_exhausted",
                         steps[0].output, steps, sum_cost(steps), sum_tokens(steps))

    synthesizer = max(execs, key=lambda a: a.weight)
    joined = "\n".join(f"- {s.agent}: {s.output}" for s in steps)
    steps.append(await call_agent(
        llm, budget, synthesizer,
        msg(f"Task:\n{task}\n\nCandidates:\n{joined}\n\nSynthesize the best final answer."),
        len(steps) + 1, "synthesize", max_tokens))
    return RunResult(task, "star", "completed",
                     steps[-1].output, steps, sum_cost(steps), sum_tokens(steps))