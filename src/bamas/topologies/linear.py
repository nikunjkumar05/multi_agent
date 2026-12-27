"""Linear: sequential refinement — each agent sees all previous work."""
from ..budget import BudgetTracker
from ..llm import LLMClient
from ..models import AgentSlot, RunResult, StepResult
from .common import call_agent, msg, sum_cost, sum_tokens


async def run_linear(task: str, agents: list[AgentSlot], llm: LLMClient,
                     budget: BudgetTracker, *, max_tokens: int = 512) -> RunResult:
    executors = [a for a in agents if a.role == "executor"]
    if not executors:
        raise ValueError("linear needs at least one executor")
    ctx = ""
    steps: list[StepResult] = []
    for i, agent in enumerate(executors, start=1):
        if not budget.pre_llm_ok():
            return RunResult(task, "linear", "budget_exhausted",
                             ctx, steps, sum_cost(steps), sum_tokens(steps))
        prompt = (f"Task:\n{task}\n"
                  + (f"\nPrevious work (from earlier agents — extend it):\n{ctx}\n" if ctx else ""))
        steps.append(await call_agent(llm, budget, agent, msg(prompt), i, "execute", max_tokens))
        ctx = steps[-1].output
    return RunResult(task, "linear", "completed",
                     ctx, steps, sum_cost(steps), sum_tokens(steps))