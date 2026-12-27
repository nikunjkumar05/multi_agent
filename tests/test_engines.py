import pytest

from bamas.budget import BudgetTracker
from bamas.ilp import provision
from bamas.instantiate import assign_roles
from bamas.llm import ScriptedLLM, scripted
from bamas.topologies.feedback import run_feedback
from bamas.topologies.linear import run_linear
from bamas.topologies.planner_driven import run_planner_driven
from bamas.topologies.star import run_star

ARENA = {"cheap": 1000.0, "mid": 1200.0, "frontier": 1400.0}
TABLE = {"cheap": (10.0, 30.0), "mid": (100.0, 300.0), "frontier": (500.0, 1500.0)}


def agents(topology, *, budget=1.5, slots=1):
    prov = provision(["cheap", "mid", "frontier"], budget, t_out=0,
                     slots_per_model=slots, price_table=TABLE, arena_scores=ARENA)
    return assign_roles(prov.selected, topology)


# ---------- LINEAR ----------
@pytest.mark.asyncio
async def test_linear_threads_context_and_charges_deltas():
    a = agents("linear")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("step one"), scripted("step two"), scripted("step three")])
    res = await run_linear("do the thing", a, llm, b)
    assert res.status == "completed"
    assert res.final_answer == "step three"
    assert "step one" in llm.calls[1]["messages"][0]["content"]
    assert res.total_cost_usd == pytest.approx(b.consumed_usd)
    assert res.total_tokens == sum(s.tokens_in + s.tokens_out for s in res.steps)


@pytest.mark.asyncio
async def test_linear_stops_when_budget_exhausted():
    a = agents("linear")
    b = BudgetTracker(1.0, price_table=TABLE); b.consumed_usd = 0.95
    llm = ScriptedLLM([scripted("x")])
    res = await run_linear("t", a, llm, b)
    assert res.status == "budget_exhausted" and res.steps == [] and llm.calls == []


@pytest.mark.asyncio
async def test_linear_rejects_empty_executors():
    b = BudgetTracker(1.0, price_table=TABLE)
    with pytest.raises(ValueError, match="at least one executor"):
        await run_linear("t", [], ScriptedLLM([]), b)


# ---------- STAR ----------
@pytest.mark.asyncio
async def test_star_parallel_branches_then_synthesizes():
    a = agents("star")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("c1"), scripted("c2"), scripted("c3"), scripted("merged")])
    res = await run_star("t", a, llm, b, t_out=0)
    assert res.status == "completed" and res.final_answer == "merged"
    assert [s.kind for s in res.steps[:3]] == ["execute", "execute", "execute"]
    assert res.steps[-1].kind == "synthesize"


@pytest.mark.asyncio
async def test_star_skips_unaffordable_branches():
    a = agents("star", budget=0.011, slots=2)   # 2 x cheap fit (0.01 ≤ 0.011)
    b = BudgetTracker(0.011, price_table=TABLE)
    llm = ScriptedLLM([scripted("c1")])
    res = await run_star("t", a, llm, b, t_out=0)   # 0.005 > cap 0.004 → both skipped
    assert res.status == "budget_exhausted"
    assert res.steps == [] and llm.calls == []


@pytest.mark.asyncio
async def test_star_skips_synthesizer_when_budget_exhausted_by_branches():
    a = agents("star", budget=0.015, slots=2)   # 2 x cheap (0.005 each), cap = 0.006 each
    b = BudgetTracker(0.015, price_table=TABLE)
    # Each branch costs (100*10 + 40*30)/1e6 = 0.0022; set tokens high enough to cross 90%
    # With cheap=(10, 30), 700 in + 0 out = 0.007 per branch -> 0.014 total (93.3% >= 90%)
    llm = ScriptedLLM([
        scripted("c1", tokens_in=700, tokens_out=0),
        scripted("c2", tokens_in=700, tokens_out=0),
        scripted("should not synthesize"),
    ])
    res = await run_star("t", a, llm, b, t_out=0)
    assert res.status == "budget_exhausted"
    assert res.final_answer == "c1"
    assert [s.kind for s in res.steps] == ["execute", "execute"]
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_star_stops_before_branches_when_pre_llm_exhausted():
    a = agents("star", budget=1.5)
    b = BudgetTracker(1.0, price_table=TABLE); b.consumed_usd = 0.95
    llm = ScriptedLLM([scripted("never called")])
    res = await run_star("t", a, llm, b, t_out=0)
    assert res.status == "budget_exhausted"
    assert res.steps == [] and llm.calls == []


@pytest.mark.asyncio
async def test_star_step_indices_contiguous_when_branch_skipped():
    from bamas.models import AgentSlot
    a = [
        AgentSlot(model="frontier", tier="A1", tier_index=1, weight=10.0, role="executor"),
        AgentSlot(model="cheap", tier="A2", tier_index=2, weight=1.0, role="executor"),
    ]
    # Budget 0.05 -> cap per branch = 0.02. frontier est cost = 0.25 (> 0.02, skipped), cheap = 0.005 (runs)
    b = BudgetTracker(0.05, price_table=TABLE)
    llm = ScriptedLLM([scripted("cheap out"), scripted("merged")])
    res = await run_star("t", a, llm, b, t_out=0)
    assert [s.index for s in res.steps] == [1, 2]
    assert [s.kind for s in res.steps] == ["execute", "synthesize"]


@pytest.mark.asyncio
async def test_star_rejects_empty_executors():
    b = BudgetTracker(1.0, price_table=TABLE)
    with pytest.raises(ValueError, match="at least one executor"):
        await run_star("t", [], ScriptedLLM([]), b)


# ---------- FEEDBACK ----------
@pytest.mark.asyncio
async def test_feedback_approves_first_round():
    a = agents("feedback")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("draft"), scripted("APPROVED")])
    res = await run_feedback("t", a, llm, b)
    assert res.status == "completed" and res.final_answer == "draft"
    assert [s.kind for s in res.steps] == ["execute", "critique"]


@pytest.mark.asyncio
async def test_feedback_revise_then_approve():
    a = agents("feedback")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("d1"), scripted("REVISE: tighter"),
                       scripted("d2"), scripted("APPROVED")])
    res = await run_feedback("t", a, llm, b)
    assert res.final_answer == "d2" and res.status == "completed"
    assert [s.kind for s in res.steps] == ["execute", "critique", "execute", "critique"]


@pytest.mark.asyncio
async def test_feedback_budget_exhaustion_stops_loop():
    a = agents("feedback")
    b = BudgetTracker(1.0, price_table=TABLE); b.consumed_usd = 0.95
    llm = ScriptedLLM([scripted("never called")])
    res = await run_feedback("t", a, llm, b)
    assert res.status == "budget_exhausted" and res.steps == []


# ---------- PLANNER-DRIVEN ----------
@pytest.mark.asyncio
async def test_planner_driven_executes_parsed_plan_then_audits():
    a = agents("planner_driven")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("1. outline\n2. write it"),
                       scripted("outline text"),
                       scripted("body text"),
                       scripted("PASS")])
    res = await run_planner_driven("t", a, llm, b)
    assert [s.kind for s in res.steps] == ["plan", "execute", "execute", "audit"]
    assert res.final_answer == "body text"


@pytest.mark.asyncio
async def test_planner_driven_falls_back_when_plan_unparseable():
    a = agents("planner_driven")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([scripted("just do the task"), scripted("done"), scripted("PASS")])
    res = await run_planner_driven("t", a, llm, b)
    assert [s.kind for s in res.steps] == ["plan", "execute", "audit"]


@pytest.mark.asyncio
async def test_planner_driven_threads_previous_step_outputs():
    a = agents("planner_driven")
    b = BudgetTracker(1.5, price_table=TABLE)
    llm = ScriptedLLM([
        scripted("1. outline\n2. write it"),
        scripted("outline text"),
        scripted("body text"),
        scripted("PASS"),
    ])
    await run_planner_driven("t", a, llm, b)
    second_exec_prompt = llm.calls[2]["messages"][0]["content"]
    assert "outline text" in second_exec_prompt


@pytest.mark.asyncio
async def test_planner_driven_rejects_empty_agents():
    b = BudgetTracker(1.5, price_table=TABLE)
    with pytest.raises(ValueError, match="at least one agent"):
        await run_planner_driven("t", [], ScriptedLLM([]), b)