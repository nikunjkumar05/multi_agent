"""Phase 4 gated LangGraph wiring: all 4 topologies run e2e on mocks,
plus a real one-rung projected-overrun degradation (planner_driven -> feedback)."""
from __future__ import annotations

import pytest

from bamas.budget import BudgetTracker
from bamas.degrade import execute_gated
from bamas.execute import run_task
from bamas.instantiate import with_roles
from bamas.llm import ScriptedLLM, scripted
from bamas.models import AgentSlot

TABLE = {"cheap": (10.0, 30.0), "mid": (100.0, 300.0), "frontier": (500.0, 1500.0)}


@pytest.mark.asyncio
async def test_gated_star_branches_then_synthesizes():
    llm = ScriptedLLM([scripted(f"c{i}") for i in range(6)] + [scripted("merged")])
    res = await run_task("do the thing", 10.0, llm=llm, topology="star")
    assert res.status == "completed"
    assert res.final_topology == "star"
    assert res.degradations == []
    assert [s.kind for s in res.steps] == ["execute"] * 6 + ["synthesize"]
    assert res.final_answer == "merged"
    assert [s.index for s in res.steps] == list(range(1, 8))
    # six parallel branch prompts + synthesis; synthesis sees all candidates
    synth_prompt = llm.calls[-1]["messages"][0]["content"]
    assert all(f"c{i}" in synth_prompt for i in range(6))


@pytest.mark.asyncio
async def test_gated_planner_driven_parses_plan_executes_then_audits():
    llm = ScriptedLLM([
        scripted("1. outline\n2. write it"),
        scripted("outline text"),
        scripted("body text"),
        scripted("PASS"),
    ])
    res = await run_task("do the thing", 10.0, llm=llm, topology="planner_driven")
    assert res.status == "completed"
    assert [s.kind for s in res.steps] == ["plan", "execute", "execute", "audit"]
    assert res.final_answer == "body text"
    assert res.degradations == []
    # second executor sees first step output in its prompt
    assert "outline text" in llm.calls[2]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_gated_feedback_approves_first_round():
    llm = ScriptedLLM([scripted("draft"), scripted("APPROVED")])
    res = await run_task("do the thing", 10.0, llm=llm, topology="feedback")
    assert res.status == "completed"
    assert [s.kind for s in res.steps] == ["execute", "critique"]
    assert res.final_answer == "draft"
    assert res.degradations == []


@pytest.mark.asyncio
async def test_real_one_rung_projected_overrun_planner_to_feedback():
    slots = [
        AgentSlot("mid", "A1", 1, 3.0, "executor"),
        AgentSlot("cheap", "A2", 2, 1.0, "executor"),
        AgentSlot("cheap", "A2", 2, 1.0, "executor"),
    ]
    agents = with_roles(slots, "planner_driven")
    plan_text = "\n".join(f"{i}. step {i}" for i in range(1, 21))
    llm = ScriptedLLM([
        scripted(plan_text, tokens_in=0, tokens_out=0),       # planner call is free
        scripted("draft after degrade", tokens_in=100, tokens_out=0),
        scripted("APPROVED", tokens_in=100, tokens_out=0),
    ])
    budget = BudgetTracker(0.10, price_table=TABLE)
    res = await execute_gated(
        "do the thing", agents, llm, budget, topology="planner_driven",
        pool=["mid", "cheap"], t_out=0,
    )
    assert res.status == "completed"
    assert res.topology == "planner_driven"
    assert res.final_topology == "feedback"
    assert len(res.degradations) == 1
    deg = res.degradations[0]
    assert (deg.from_topology, deg.to_topology) == ("planner_driven", "feedback")
    assert deg.reason == "projected_overrun"
    assert [s.kind for s in res.steps] == ["plan", "execute", "critique"]
    assert res.final_answer == "draft after degrade"
    # The plan artifact carried into feedback as prior work.
    assert "step 20" in llm.calls[1]["messages"][0]["content"]
    gate_fire = [e for e in res.audit_events if e.kind == "gate" and e.action == "degrade"]
    assert gate_fire and gate_fire[0].to_topology == "feedback"
    assert "post_planner" in gate_fire[0].reason
