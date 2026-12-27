"""Feedback: executor + audit-only critic until APPROVED or budget cap."""
from ..budget import BudgetTracker
from ..llm import LLMClient
from ..models import AgentSlot, RunResult, StepResult
from .common import call_agent, msg, sum_cost, sum_tokens


async def run_feedback(task: str, agents: list[AgentSlot], llm: LLMClient,
                       budget: BudgetTracker, *, max_tokens: int = 512,
                       max_rounds: int = 4) -> RunResult:
    executors = [a for a in agents if a.role == "executor"]
    critics   = [a for a in agents if a.role == "critic"]
    if not executors:
        raise ValueError("feedback needs at least one executor")
    critic = critics[0] if critics else executors[0]

    critique, last, status = "", "", "max_rounds"
    steps: list[StepResult] = []
    for i in range(1, max_rounds + 1):
        if not budget.pre_llm_ok():
            status = "budget_exhausted"; break
        prompt = (f"Task:\n{task}\n"
                  + (f"\nCritic feedback on your previous answer:\n{critique}\nRevise it."
                     if critique else ""))
        ex = await call_agent(llm, budget, executors[0], msg(prompt),
                              2 * i - 1, "execute", max_tokens)
        steps.append(ex); last = ex.output

        if not budget.pre_llm_ok():
            status = "budget_exhausted"; break
        cr = await call_agent(llm, budget, critic,
                              msg(f"Task:\n{task}\nReview strictly. Reply with APPROVED or REVISE: <reason>.\n\nAnswer:\n{ex.output}"),
                              2 * i, "critique", max_tokens)
        steps.append(cr)
        if cr.output.strip().upper().startswith("APPROVED"):
            status = "completed"; break
        critique = cr.output
    return RunResult(task, "feedback", status,
                     last, steps, sum_cost(steps), sum_tokens(steps))