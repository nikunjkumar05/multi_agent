"""Phase 4 ports of the 6 v1 mid-execution mechanism scenarios.

All scenarios run on the production BamasState / projection / gated
LangGraph implementations (no toy SharedState copies).
"""
from __future__ import annotations

import uuid
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver

from bamas.audit import AuditLog
from bamas.budget import BudgetTracker
from bamas.degrade import execute_gated
from bamas.graphs import build_topology_graph
from bamas.instantiate import with_roles
from bamas.llm import ScriptedLLM, scripted
from bamas.models import AgentSlot
from bamas.projection import project_state
from bamas.state import initial_state

TABLE = {"cheap": (10.0, 30.0), "mid": (100.0, 300.0), "frontier": (500.0, 1500.0)}


def _feedback_agents() -> list[AgentSlot]:
    slots = [
        AgentSlot("cheap", "A1", 1, 2.0, "executor"),   # critic after roles
        AgentSlot("cheap", "A2", 2, 1.0, "executor"),   # executor after roles
    ]
    return with_roles(slots, "feedback")


async def _run_feedback_to_interrupt() -> dict[str, Any]:
    """Build real feedback graph, burn 83.3% of $0.012, return at interrupt."""
    llm = ScriptedLLM([
        scripted("draft answer", tokens_in=500, tokens_out=0),       # $0.005
        scripted("REVISE: add detail", tokens_in=500, tokens_out=0),  # $0.005
        scripted("linear one", tokens_in=40, tokens_out=0),
        scripted("linear two", tokens_in=40, tokens_out=0),
    ])
    budget = BudgetTracker(0.012, price_table=TABLE)
    audit = AuditLog()
    checkpointer = MemorySaver()
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state = initial_state(
        task="mechanism test", topology="feedback", agents=_feedback_agents(),
        pool=["cheap"], t_out=0,
    )
    graph_a = build_topology_graph(
        "feedback", llm=llm, budget=budget, audit=audit, checkpointer=checkpointer
    )
    result_a = await graph_a.ainvoke(state, config)
    return {
        "llm": llm, "budget": budget, "audit": audit, "checkpointer": checkpointer,
        "config": config, "graph_a": graph_a, "result_a": result_a,
    }


# ===== 1. Single degrade (A -> B) on real graphs =====
@pytest.mark.asyncio
async def test_single_degrade_a_to_b_real_graphs():
    ctx = await _run_feedback_to_interrupt()
    result_a = ctx["result_a"]
    assert "__interrupt__" in result_a
    graph_a, config, cp = ctx["graph_a"], ctx["config"], ctx["checkpointer"]
    state_a = graph_a.get_state(config).values
    assert state_a["topology"] == "feedback"
    assert [s.output for s in state_a["steps"]] == ["draft answer", "REVISE: add detail"]
    assert state_a["accepted_outputs"] == ["draft answer"]

    projected = project_state(state_a, "feedback", "linear")
    assert "steps" not in projected
    assert projected["topology"] == "linear"
    assert projected["accepted_outputs"] == ["draft answer"]

    graph_b = build_topology_graph(
        "linear", llm=ctx["llm"], budget=ctx["budget"], audit=ctx["audit"],
        checkpointer=cp,
    )
    graph_b.update_state(config, projected)
    result_b = await graph_b.ainvoke(None, config)
    assert "__interrupt__" not in result_b

    final = graph_b.get_state(config).values
    assert final["topology"] == "linear"
    assert final["status"] == "completed"
    assert final["final_answer"] == "linear two"
    assert [s.output for s in final["steps"]] == [
        "draft answer", "REVISE: add detail", "linear one", "linear two"
    ]
    assert final["accepted_outputs"] == ["draft answer", "linear one", "linear two"]


# ===== 2. Multi-step degrade (A -> B -> C -> D) on real graphs =====
@pytest.mark.asyncio
async def test_multi_step_degrade_planner_feedback_star_linear():
    # Two agents: mid (higher weight) + cheap. Tier-agnostic synthetic prices.
    agents = with_roles(
        [
            AgentSlot("mid", "A1", 1, 3.0, "executor"),
            AgentSlot("cheap", "A2", 2, 1.0, "executor"),
        ],
        "planner_driven",
    )
    plan_text = "1. draft\n2. refine"
    llm = ScriptedLLM([
        scripted(plan_text, tokens_in=0, tokens_out=0),             # planner mid: $0
        scripted("feedback draft", tokens_in=0, tokens_out=0),      # feedback executor cheap: $0
        scripted("REVISE: polish", tokens_in=200, tokens_out=0),    # critic mid: $0.02
        scripted("branch cheap", tokens_in=2250, tokens_out=0),     # star cheap branch: $0.0225
        scripted("linear mid final", tokens_in=10, tokens_out=0),   # linear mid: $0.001
        scripted("linear cheap final", tokens_in=10, tokens_out=0), # linear cheap: $0.0001
    ])
    budget = BudgetTracker(0.05, price_table=TABLE)
    res = await execute_gated(
        "multi step", agents, llm, budget, topology="planner_driven",
        pool=["mid", "cheap"], t_out=0,
    )
    assert res.status == "completed"
    assert res.topology == "planner_driven"
    assert res.final_topology == "linear"
    assert res.final_answer == "linear cheap final"

    assert [(d.from_topology, d.to_topology, d.reason) for d in res.degradations] == [
        ("planner_driven", "feedback", "projected_overrun"),
        ("feedback", "star", "projected_overrun"),
        ("star", "linear", "fast_path_80"),
    ]
    assert [s.kind for s in res.steps] == [
        "plan", "execute", "critique", "execute", "execute", "execute"
    ]
    assert [s.output for s in res.steps] == [
        plan_text, "feedback draft", "REVISE: polish",
        "branch cheap", "linear mid final", "linear cheap final",
    ]
    assert [s.index for s in res.steps] == [1, 2, 3, 4, 5, 6]
    # Star had 2 executors, but only the cheap branch fit its cap; no synthesis
    # because the merge gate degraded to linear first.
    assert len(llm.calls) == 6
    # Artifacts carried across every switch:
    assert "feedback draft" in llm.calls[3]["messages"][0]["content"]  # star branch prompt
    assert "branch cheap" in llm.calls[4]["messages"][0]["content"]   # linear handoff
    assert res.total_cost_usd == pytest.approx(0.0436)
    assert res.total_cost_usd <= 0.05 * 1.10


# ===== 3. Projection preserves accumulated work, no duplication =====
@pytest.mark.asyncio
async def test_projection_preserves_annotated_steps_without_duplication_p4():
    ctx = await _run_feedback_to_interrupt()
    graph_a, config, cp = ctx["graph_a"], ctx["config"], ctx["checkpointer"]
    state_a = graph_a.get_state(config).values
    assert [s.output for s in state_a["steps"]] == ["draft answer", "REVISE: add detail"]

    projected = project_state(state_a, "feedback", "linear")
    assert "steps" not in projected
    graph_b = build_topology_graph(
        "linear", llm=ctx["llm"], budget=ctx["budget"], audit=ctx["audit"],
        checkpointer=cp,
    )
    graph_b.update_state(config, projected)
    snap = graph_b.get_state(config).values
    assert [s.output for s in snap["steps"]] == ["draft answer", "REVISE: add detail"]
    assert len(snap["steps"]) == 2
    assert snap["accepted_outputs"] == ["draft answer"]
    assert snap["current_output"] == "draft answer"
    assert snap["critique_feedback"] == "REVISE: add detail"
    assert snap["topology"] == "linear"


# ===== 4. Breaker on single topology finalizes best available work =====
@pytest.mark.asyncio
async def test_breaker_on_single_finalizes_best_work():
    budget = BudgetTracker(1.0)
    audit = AuditLog()
    llm = ScriptedLLM([])
    agents = with_roles([AgentSlot("cheap", "A1", 1, 1.0, "executor")], "linear")
    graph = build_topology_graph("linear", llm=llm, budget=budget, audit=audit)
    state = initial_state(
        task="critical test", topology="linear", agents=agents, pool=["cheap"],
        base_consumed_usd=1.11,
    )
    state["current_output"] = "saved best work"
    out = await graph.ainvoke(state)
    assert "__interrupt__" not in out
    assert out["status"] == "circuit_breaker"
    assert out["final_answer"] == "saved best work"
    assert out["gate_action"] == "emergency_stop"
    assert llm.calls == []
    assert audit.events()[0].kind == "gate"
    assert audit.events()[0].action == "emergency_stop"


# ===== 5. Interrupt returns the gate payload unchanged =====
@pytest.mark.asyncio
async def test_interrupt_value_passthrough_real_gate():
    ctx = await _run_feedback_to_interrupt()
    result_a = ctx["result_a"]
    assert "__interrupt__" in result_a
    interrupts = result_a["__interrupt__"]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert payload == {
        "action": "degrade",
        "reason": "fast_path_80",
        "barrier": "post_critic",
        "from_topology": "feedback",
        "to_topology": "linear",
        "spent_fraction": pytest.approx(10.0 / 12.0),
        "tokens": 1000,
        "cost_usd": pytest.approx(0.010),
    }


# ===== 6. Step results accumulate across graph switches =====
@pytest.mark.asyncio
async def test_step_results_accumulate_across_graph_switches():
    ctx = await _run_feedback_to_interrupt()
    graph_a, config, cp = ctx["graph_a"], ctx["config"], ctx["checkpointer"]
    state_a = graph_a.get_state(config).values
    assert len(state_a["steps"]) == 2

    graph_b = build_topology_graph(
        "linear", llm=ctx["llm"], budget=ctx["budget"], audit=ctx["audit"],
        checkpointer=cp,
    )
    graph_b.update_state(config, project_state(state_a, "feedback", "linear"))
    await graph_b.ainvoke(None, config)
    final = graph_b.get_state(config).values
    assert [s.output for s in final["steps"]] == [
        "draft answer", "REVISE: add detail", "linear one", "linear two"
    ]
    assert len(final["steps"]) == 4
    assert [s.index for s in final["steps"]] == [1, 2, 3, 4]
    assert [s.kind for s in final["steps"]] == [
        "execute", "critique", "execute", "execute"
    ]
