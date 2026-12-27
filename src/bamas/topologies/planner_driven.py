"""Planner-Driven: plan -> execute each step -> critic audits once."""
import re

from ..budget import BudgetTracker
from ..llm import LLMClient
from ..models import AgentSlot, RunResult
from .common import call_agent, msg, sum_cost, sum_tokens


def parse_numbered_steps(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:\d+[.)]|[-*])\s+(.+?)\s*$", line)
        if m:
            out.append(m.group(1))
    return out


async def run_planner_driven(task: str, agents: list[AgentSlot], llm: LLMClient,
                             budget: BudgetTracker, *, max_tokens: int = 512) -> RunResult:
    if not agents:
        raise ValueError("planner_driven needs at least one agent")

    planners  = [a for a in agents if a.role == "planner"]
    executors = [a for a in agents if a.role == "executor"]
    critics   = [a for a in agents if a.role == "critic"]

    if not budget.pre_llm_ok():
        return RunResult(task, "planner_driven", "budget_exhausted", "", [], 0.0, 0)

    planner  = planners[0] if planners else max(agents, key=lambda a: a.weight)
    plan     = await call_agent(llm, budget, planner,
                                msg(f"Task:\n{task}\nReply with a short numbered list of steps."),
                                1, "plan", max_tokens)
    steps    = [plan]
    todo     = parse_numbered_steps(plan.output) or [task]
    executor = executors[0] if executors else planner
    status   = "completed"
    prev_outputs: list[str] = []

    for i, step_text in enumerate(todo, start=2):
        if not budget.pre_llm_ok():
            status = "budget_exhausted"; break
        history = "\n".join(
            f"- Step {idx}: {out}" for idx, out in enumerate(prev_outputs, start=1)
        )
        prompt = (
            f"Task:\n{task}\n"
            + (f"\nPrevious step outputs:\n{history}\n" if history else "")
            + f"\nStep to perform:\n{step_text}"
        )
        step_res = await call_agent(llm, budget, executor, msg(prompt), i, "execute", max_tokens)
        steps.append(step_res)
        prev_outputs.append(step_res.output)

    final = prev_outputs[-1] if prev_outputs else plan.output
    if critics and budget.pre_llm_ok():
        steps.append(await call_agent(
            llm, budget, critics[0],
            msg(f"Task:\n{task}\nAudit this answer; reply PASS or list issues.\n\nAnswer:\n{final}"),
            len(steps) + 1, "audit", max_tokens))
    return RunResult(task, "planner_driven", status,
                     final, steps, sum_cost(steps), sum_tokens(steps))