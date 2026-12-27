"""Thin LangGraph wiring for the 4 paper topologies (Phase 4).

Every node boundary is either:
  * an LLM node returning delta-only ``StepResult``s (N7), or
  * a budget gate (``make_gate_node``) that syncs BudgetTracker and may
    ``interrupt()`` so the orchestrator can project/degrade (N1/N2).

No business logic lives inside closures here: gates, projections, cost
helpers and the orchestrator are separate pure/testable modules.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from .audit import AuditLog
from .budget import BudgetTracker
from .gates import (
    GateAction,
    make_gate_node,
    projected_cost_exceeds,
    sync_budget_from_state,
)
from .llm import LLMClient
from .models import AgentSlot, StepResult
from .state import BamasState, best_output
from .topologies.common import call_agent, est_call_cost, msg
from .topologies.planner_driven import parse_numbered_steps


def _executors(agents: list[AgentSlot]) -> list[AgentSlot]:
    return [a for a in agents if a.role == "executor"]


def _planners(agents: list[AgentSlot]) -> list[AgentSlot]:
    return [a for a in agents if a.role == "planner"]


def _critics(agents: list[AgentSlot]) -> list[AgentSlot]:
    return [a for a in agents if a.role == "critic"]


def _finish(state: BamasState, status: str, *, final: str | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "final_answer": best_output(state) if final is None else final,
        "projected_overrun": False,
    }


def _gate_router(next_node: str) -> Callable[[BamasState], str]:
    """Route after a gate: END on terminal status / non-continue, else next_node."""

    def route(state: BamasState) -> str:
        if state.get("status", "running") != "running":
            return END
        if state.get("gate_action", GateAction.CONTINUE.value) != GateAction.CONTINUE.value:
            return END
        return next_node

    return route


def _compile(builder: Any, checkpointer: Any) -> Any:
    if checkpointer is not None:
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()


# ── Linear ──────────────────────────────────────────────────────────────
def _build_linear(
    llm: LLMClient, budget: BudgetTracker, audit: AuditLog, checkpointer: Any
) -> Any:
    builder: Any = StateGraph(BamasState)

    async def execute(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        executors = _executors(state["agents"])
        if not executors:
            raise ValueError("linear needs at least one executor")
        cursor = state["cursor"]
        if cursor >= len(executors):
            return _finish(state, "completed")
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        agent = executors[cursor]
        ctx = state["current_output"]
        prompt = (
            f"Task:\n{state['task']}\n"
            + (f"\nPrevious work (from earlier agents — extend it):\n{ctx}\n" if ctx else "")
        )
        step = await call_agent(
            llm, budget, agent, msg(prompt), len(state["steps"]) + 1, "execute",
            state["max_tokens"],
        )
        new_cursor = cursor + 1
        done = new_cursor >= len(executors)
        return {
            "steps": [step],
            "cursor": new_cursor,
            "accepted_outputs": [*state["accepted_outputs"], step.output],
            "current_output": step.output,
            "final_answer": step.output if done else "",
            "status": "completed" if done else "running",
            "projected_overrun": False,
        }

    entry = make_gate_node(barrier="entry", budget=budget, audit=audit)
    gate = make_gate_node(barrier="post_executor", budget=budget, audit=audit)
    builder.add_node("entry_gate", entry)
    builder.add_node("execute", execute)
    builder.add_node("post_executor_gate", gate)
    builder.add_edge(START, "entry_gate")
    builder.add_conditional_edges(
        "entry_gate", _gate_router("execute"), {"execute": "execute", END: END}
    )
    builder.add_edge("execute", "post_executor_gate")
    builder.add_conditional_edges(
        "post_executor_gate", _gate_router("execute"), {"execute": "execute", END: END}
    )
    return _compile(builder, checkpointer)


# ── Planner-Driven ──────────────────────────────────────────────────────
def _build_planner_driven(
    llm: LLMClient, budget: BudgetTracker, audit: AuditLog, checkpointer: Any
) -> Any:
    builder: Any = StateGraph(BamasState)

    async def plan_node(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        agents = state["agents"]
        if not agents:
            raise ValueError("planner_driven needs at least one agent")
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        planners = _planners(agents)
        executors = _executors(agents)
        critics = _critics(agents)
        planner = planners[0] if planners else max(agents, key=lambda a: a.weight)
        executor = executors[0] if executors else planner
        step = await call_agent(
            llm, budget, planner,
            msg(f"Task:\n{state['task']}\nReply with a short numbered list of steps."),
            len(state["steps"]) + 1, "plan", state["max_tokens"],
        )
        todo = parse_numbered_steps(step.output) or [state["task"]]
        projected = [
            est_call_cost(executor.model, state["t_out"], budget.price_table)
            for _ in todo
        ]
        if critics:
            projected.append(
                est_call_cost(critics[0].model, state["t_out"], budget.price_table)
            )
        overrun = projected_cost_exceeds(projected, budget.remaining())
        return {
            "steps": [step],
            "plan": todo,
            "plan_raw": step.output,
            "plan_step_index": 0,
            "accepted_outputs": [*state["accepted_outputs"], step.output],
            "current_output": step.output,
            "final_answer": "",
            "status": "running",
            "projected_overrun": overrun,
        }

    async def execute(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        plan = state["plan"] or [state["task"]]
        idx = state["plan_step_index"]
        if idx >= len(plan):
            return _finish(state, "completed")
        agents = state["agents"]
        if not agents:
            raise ValueError("planner_driven needs at least one agent")
        planners = _planners(agents)
        executors = _executors(agents)
        critics = _critics(agents)
        planner = planners[0] if planners else max(agents, key=lambda a: a.weight)
        executor = executors[0] if executors else planner
        prev_exec = [s for s in state["steps"] if s.kind == "execute"]
        history = "\n".join(
            f"- Step {i}: {s.output}" for i, s in enumerate(prev_exec, start=1)
        )
        prompt = (
            f"Task:\n{state['task']}\n"
            + (f"\nPrevious step outputs:\n{history}\n" if history else "")
            + f"\nStep to perform:\n{plan[idx]}"
        )
        step = await call_agent(
            llm, budget, executor, msg(prompt), len(state["steps"]) + 1, "execute",
            state["max_tokens"],
        )
        new_idx = idx + 1
        completed = new_idx >= len(plan) and not critics
        return {
            "steps": [step],
            "plan_step_index": new_idx,
            "accepted_outputs": [*state["accepted_outputs"], step.output],
            "current_output": step.output,
            "final_answer": step.output if completed else "",
            "status": "completed" if completed else "running",
            "projected_overrun": False,
        }

    async def audit_node(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        critics = _critics(state["agents"])
        if not critics:
            return _finish(state, "completed")
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        final = best_output(state)
        step = await call_agent(
            llm, budget, critics[0],
            msg(
                f"Task:\n{state['task']}\nAudit this answer; reply PASS or list issues."
                f"\n\nAnswer:\n{final}"
            ),
            len(state["steps"]) + 1, "audit", state["max_tokens"],
        )
        return {
            "steps": [step],
            "status": "completed",
            "final_answer": final,
            "projected_overrun": False,
        }

    def route_after_execute(state: BamasState) -> str:
        if state["status"] != "running" or state["gate_action"] != GateAction.CONTINUE.value:
            return END
        if state["plan_step_index"] < len(state["plan"]):
            return "execute"
        return "judge_gate"

    entry = make_gate_node(barrier="entry", budget=budget, audit=audit)
    gate_plan = make_gate_node(barrier="post_planner", budget=budget, audit=audit)
    gate_exec = make_gate_node(barrier="post_executor", budget=budget, audit=audit)
    gate_judge = make_gate_node(
        barrier="pre_audit", budget=budget, audit=audit, next_is_judge=True, judge_role="critic"
    )
    gate_post = make_gate_node(barrier="post_critic", budget=budget, audit=audit)

    builder.add_node("entry_gate", entry)
    builder.add_node("plan", plan_node)
    builder.add_node("post_planner_gate", gate_plan)
    builder.add_node("execute", execute)
    builder.add_node("post_executor_gate", gate_exec)
    builder.add_node("judge_gate", gate_judge)
    builder.add_node("audit", audit_node)
    builder.add_node("post_critic_gate", gate_post)

    builder.add_edge(START, "entry_gate")
    builder.add_conditional_edges(
        "entry_gate", _gate_router("plan"), {"plan": "plan", END: END}
    )
    builder.add_edge("plan", "post_planner_gate")
    builder.add_conditional_edges(
        "post_planner_gate", _gate_router("execute"), {"execute": "execute", END: END}
    )
    builder.add_edge("execute", "post_executor_gate")
    builder.add_conditional_edges(
        "post_executor_gate",
        route_after_execute,
        {"execute": "execute", "judge_gate": "judge_gate", END: END},
    )
    builder.add_conditional_edges(
        "judge_gate", _gate_router("audit"), {"audit": "audit", END: END}
    )
    builder.add_edge("audit", "post_critic_gate")
    builder.add_edge("post_critic_gate", END)
    return _compile(builder, checkpointer)


# ── Feedback ────────────────────────────────────────────────────────────
def _build_feedback(
    llm: LLMClient, budget: BudgetTracker, audit: AuditLog, checkpointer: Any
) -> Any:
    builder: Any = StateGraph(BamasState)

    async def execute(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        executors = _executors(state["agents"])
        if not executors:
            raise ValueError("feedback needs at least one executor")
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        prior = state["current_output"]
        critique = state["critique_feedback"]
        prompt = f"Task:\n{state['task']}\n"
        if prior:
            prompt += f"\nPrevious answer / prior work:\n{prior}\n"
        if critique:
            prompt += (
                f"\nCritic feedback on your previous answer:\n{critique}\nRevise it."
            )
        step = await call_agent(
            llm, budget, executors[0], msg(prompt), len(state["steps"]) + 1,
            "execute", state["max_tokens"],
        )
        return {
            "steps": [step],
            "accepted_outputs": [*state["accepted_outputs"], step.output],
            "current_output": step.output,
            "final_answer": "",
            "status": "running",
            "projected_overrun": False,
        }

    async def critique(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        executors = _executors(state["agents"])
        if not executors:
            raise ValueError("feedback needs at least one executor")
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        critics = _critics(state["agents"])
        critic = critics[0] if critics else executors[0]
        draft = state["current_output"]
        step = await call_agent(
            llm, budget, critic,
            msg(
                f"Task:\n{state['task']}\nReview strictly. Reply with APPROVED or "
                f"REVISE: <reason>.\n\nAnswer:\n{draft}"
            ),
            len(state["steps"]) + 1, "critique", state["max_tokens"],
        )
        approved = step.output.strip().upper().startswith("APPROVED")
        round_done = state["feedback_round"] + 1
        status = (
            "completed"
            if approved
            else ("max_rounds" if round_done >= state["max_rounds"] else "running")
        )
        overrun = False
        if status == "running":
            projected = [est_call_cost(executors[0].model, state["t_out"], budget.price_table)]
            if critics:
                projected.append(
                    est_call_cost(critics[0].model, state["t_out"], budget.price_table)
                )
            overrun = projected_cost_exceeds(projected, budget.remaining())
        return {
            "steps": [step],
            "critique_feedback": "" if approved else step.output,
            "feedback_round": round_done,
            "status": status,
            "final_answer": draft if status != "running" else "",
            "projected_overrun": overrun,
        }

    entry = make_gate_node(barrier="entry", budget=budget, audit=audit)
    gate_exec = make_gate_node(
        barrier="post_executor", budget=budget, audit=audit,
        next_is_judge=True, judge_role="critic",
    )
    gate_post = make_gate_node(barrier="post_critic", budget=budget, audit=audit)

    builder.add_node("entry_gate", entry)
    builder.add_node("execute", execute)
    builder.add_node("post_executor_gate", gate_exec)
    builder.add_node("critique", critique)
    builder.add_node("post_critic_gate", gate_post)

    builder.add_edge(START, "entry_gate")
    builder.add_conditional_edges(
        "entry_gate", _gate_router("execute"), {"execute": "execute", END: END}
    )
    builder.add_edge("execute", "post_executor_gate")
    builder.add_conditional_edges(
        "post_executor_gate", _gate_router("critique"), {"critique": "critique", END: END}
    )
    builder.add_edge("critique", "post_critic_gate")
    builder.add_conditional_edges(
        "post_critic_gate", _gate_router("execute"), {"execute": "execute", END: END}
    )
    return _compile(builder, checkpointer)


# ── Star ────────────────────────────────────────────────────────────────
def _build_star(
    llm: LLMClient, budget: BudgetTracker, audit: AuditLog, checkpointer: Any
) -> Any:
    builder: Any = StateGraph(BamasState)

    def dispatcher(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        executors = _executors(state["agents"])
        if not executors:
            raise ValueError("star needs at least one executor")
        caps = budget.branch_caps(len(executors))
        return {"branch_caps": caps, "projected_overrun": False}

    async def branches(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        executors = _executors(state["agents"])
        caps = state["branch_caps"] or [0.0] * len(executors)
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        prior = state["current_output"]

        async def solve(agent: AgentSlot, cap: float) -> Any:
            if cap <= 0 or est_call_cost(agent.model, state["t_out"], budget.price_table) > cap:
                return None
            prompt = f"Task:\n{state['task']}\n"
            if prior:
                prompt += f"\nPrior work to build on:\n{prior}\n"
            prompt += "\nSolve it independently."
            return await llm.acall(
                model=agent.model, messages=msg(prompt), max_tokens=state["max_tokens"]
            )

        raw = await asyncio.gather(
            *[solve(agent, cap) for agent, cap in zip(executors, caps)]
        )
        base_idx = len(state["steps"])
        new_steps: list[StepResult] = []
        outputs: list[str] = []
        for agent, out in zip(executors, raw):
            if out is None:
                continue
            d = budget.charge(agent.model, out.tokens_in, out.tokens_out)
            new_steps.append(StepResult(
                index=base_idx + len(new_steps) + 1,
                kind="execute",
                agent=agent.model,
                role=agent.role,
                output=out.text,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                cost_usd=d.cost_usd,
            ))
            outputs.append(out.text)
        if not outputs:
            return {
                "steps": [],
                "candidates": [],
                "status": "budget_exhausted",
                "final_answer": best_output(state),
                "projected_overrun": False,
            }
        return {
            "steps": new_steps,
            "candidates": outputs,
            "accepted_outputs": [*state["accepted_outputs"], *outputs],
            "current_output": outputs[0],
            "status": "running",
            "projected_overrun": False,
        }

    async def synthesis(state: BamasState) -> dict[str, Any]:
        sync_budget_from_state(budget, state)
        if not budget.pre_llm_ok():
            return _finish(state, "budget_exhausted")
        executors = _executors(state["agents"])
        if not executors:
            raise ValueError("star needs at least one executor")
        candidates = state["candidates"]
        if not candidates:
            return _finish(state, "budget_exhausted")
        synthesizer = max(executors, key=lambda a: a.weight)
        joined = "\n".join(f"- {c}" for c in candidates)
        step = await call_agent(
            llm, budget, synthesizer,
            msg(
                f"Task:\n{state['task']}\n\nCandidates:\n{joined}\n\n"
                "Synthesize the best final answer."
            ),
            len(state["steps"]) + 1, "synthesize", state["max_tokens"],
        )
        return {
            "steps": [step],
            "accepted_outputs": [*state["accepted_outputs"], step.output],
            "current_output": step.output,
            "final_answer": step.output,
            "status": "completed",
            "projected_overrun": False,
        }

    gate_dispatcher = make_gate_node(
        barrier="post_dispatcher", budget=budget, audit=audit
    )
    gate_merge = make_gate_node(
        barrier="post_branch_merge", budget=budget, audit=audit
    )
    gate_post = make_gate_node(barrier="post_critic", budget=budget, audit=audit)

    builder.add_node("dispatcher", dispatcher)
    builder.add_node("post_dispatcher_gate", gate_dispatcher)
    builder.add_node("branches", branches)
    builder.add_node("post_branch_merge_gate", gate_merge)
    builder.add_node("synthesis", synthesis)
    builder.add_node("post_critic_gate", gate_post)

    builder.add_edge(START, "dispatcher")
    builder.add_edge("dispatcher", "post_dispatcher_gate")
    builder.add_conditional_edges(
        "post_dispatcher_gate", _gate_router("branches"),
        {"branches": "branches", END: END},
    )
    builder.add_edge("branches", "post_branch_merge_gate")
    builder.add_conditional_edges(
        "post_branch_merge_gate", _gate_router("synthesis"),
        {"synthesis": "synthesis", END: END},
    )
    builder.add_edge("synthesis", "post_critic_gate")
    builder.add_edge("post_critic_gate", END)
    return _compile(builder, checkpointer)


_BUILDERS = {
    "linear": _build_linear,
    "planner_driven": _build_planner_driven,
    "feedback": _build_feedback,
    "star": _build_star,
}


def build_topology_graph(
    topology: str,
    *,
    llm: LLMClient,
    budget: BudgetTracker,
    audit: AuditLog,
    checkpointer: Any = None,
) -> Any:
    """Compile a gated LangGraph for one topology (optionally with a checkpointer)."""
    builder = _BUILDERS.get(topology)
    if builder is None:
        raise ValueError(f"unknown topology: {topology!r}")
    return builder(llm, budget, audit, checkpointer)
