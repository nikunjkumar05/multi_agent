"""Phase 4 pure gate decisions + gate node interrupt behavior (N1/N2/N5)."""
from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from bamas.audit import AuditLog
from bamas.budget import BudgetBand, BudgetTracker
from bamas.gates import (
    GateAction,
    evaluate_gate,
    make_gate_node,
    projected_cost_exceeds,
    sync_budget_from_state,
)
from bamas.models import AgentSlot, StepResult
from bamas.state import BamasState, initial_state

FEEDBACK = BudgetBand.TIER_DOWNGRADE


def _slot(model: str = "cheap") -> AgentSlot:
    return AgentSlot(model=model, tier="A1", tier_index=1, weight=1.0, role="executor")


def test_circuit_breaker_wins_even_after_work_done():
    d = evaluate_gate(fraction_spent=1.10, topology="linear", band=BudgetBand.CRITICAL,
                      has_more_work=False)
    assert d.action is GateAction.EMERGENCY_STOP
    d_hi = evaluate_gate(fraction_spent=1.2, topology="feedback", band=BudgetBand.CRITICAL,
                         has_more_work=False)
    assert d_hi.action is GateAction.EMERGENCY_STOP


def test_work_done_continues_below_breaker():
    d = evaluate_gate(fraction_spent=0.99, topology="star", band=BudgetBand.STRUCTURAL_DEGRADE,
                      has_more_work=False, next_is_judge=True)
    assert d.action is GateAction.CONTINUE
    assert d.reason == "work_done"


def test_stop_at_95_precedes_fast_path_and_tier_downgrade():
    d = evaluate_gate(fraction_spent=0.95, topology="feedback", band=BudgetBand.STRUCTURAL_DEGRADE)
    assert d.action is GateAction.STOP
    d2 = evaluate_gate(fraction_spent=0.99, topology="planner_driven",
                       band=BudgetBand.STRUCTURAL_DEGRADE)
    assert d2.action is GateAction.STOP


def test_skip_judge_precedes_fast_path():
    # >=90% => pre_llm_ok False and f >=80% fastpath; judge is skipped first.
    d = evaluate_gate(fraction_spent=0.92, topology="feedback",
                      band=BudgetBand.STRUCTURAL_DEGRADE, next_is_judge=True,
                      pre_llm_ok=False, next_call_cost_usd=0.01, remaining_usd=0.08,
                      fast_path_at=0.80, stop_at=0.95)
    assert d.action is GateAction.SKIP_JUDGE
    # Affordable pre-LLM but judge estimate > remaining => still skip judge.
    d2 = evaluate_gate(fraction_spent=0.85, topology="feedback",
                       band=BudgetBand.TIER_DOWNGRADE, next_is_judge=True,
                       pre_llm_ok=True, next_call_cost_usd=0.02, remaining_usd=0.015)
    assert d2.action is GateAction.SKIP_JUDGE


def test_fast_path_at_80_non_linear_targets_linear():
    d = evaluate_gate(fraction_spent=0.80, topology="feedback", band=FEEDBACK,
                      next_is_judge=False, fast_path_at=0.80)
    assert d.action is GateAction.DEGRADE
    assert d.target_topology == "linear"
    assert d.reason == "fast_path_80"


def test_fast_path_does_not_apply_to_linear_or_below_80():
    d = evaluate_gate(fraction_spent=0.81, topology="linear", band=FEEDBACK)
    assert d.action is GateAction.CONTINUE
    d2 = evaluate_gate(fraction_spent=0.79, topology="linear", band=FEEDBACK,
                       tier_downgraded=True)
    assert d2.action is GateAction.CONTINUE
    d3 = evaluate_gate(fraction_spent=0.81, topology="feedback", band=FEEDBACK)
    assert d3.action is GateAction.DEGRADE and d3.target_topology == "linear"


def test_tier_downgrade_band_70_to_80_once():
    d = evaluate_gate(fraction_spent=0.70, topology="feedback", band=BudgetBand.TIER_DOWNGRADE)
    assert d.action is GateAction.DOWNGRADE_TIERS
    d_linear = evaluate_gate(fraction_spent=0.75, topology="linear",
                             band=BudgetBand.TIER_DOWNGRADE)
    assert d_linear.action is GateAction.DOWNGRADE_TIERS
    d_done = evaluate_gate(fraction_spent=0.75, topology="feedback",
                           band=BudgetBand.TIER_DOWNGRADE, tier_downgraded=True)
    assert d_done.action is GateAction.CONTINUE
    # 80-90% is fast-path territory, not tier-downgrade territory (even on linear).
    d_above = evaluate_gate(fraction_spent=0.80, topology="linear",
                            band=BudgetBand.TIER_DOWNGRADE)
    assert d_above.action is GateAction.CONTINUE


def test_projected_overrun_degrades_one_rung():
    d = evaluate_gate(fraction_spent=0.40, topology="planner_driven",
                      band=BudgetBand.HEALTHY, projected_overrun=True,
                      fallback_rung="feedback")
    assert d.action is GateAction.DEGRADE
    assert d.target_topology == "feedback"
    assert d.reason == "projected_overrun"
    d_none = evaluate_gate(fraction_spent=0.40, topology="linear",
                           band=BudgetBand.HEALTHY, projected_overrun=True,
                           fallback_rung=None)
    assert d_none.action is GateAction.CONTINUE


def test_projected_cost_exceeds():
    assert projected_cost_exceeds([0.004, 0.006], 0.009) is True
    assert projected_cost_exceeds([0.004, 0.005], 0.010) is False
    assert projected_cost_exceeds([], 0.0) is False


def test_sync_budget_from_state_sums_deltas_without_double_count():
    s1 = StepResult(1, "execute", "cheap", "executor", "a", 100, 50, 0.002)
    s2 = StepResult(2, "critique", "cheap", "critic", "b", 200, 100, 0.004)
    state = initial_state(task="t", topology="feedback", agents=[_slot()], pool=["cheap"],
                          base_consumed_usd=0.1, base_consumed_tokens=10)
    state["steps"] = [s1, s2]
    budget = BudgetTracker(1.0)
    sync_budget_from_state(budget, state)
    assert budget.consumed_usd == pytest.approx(0.106)
    assert budget.consumed_tokens == 10 + 150 + 300
    # Calling again with the same state must not double count.
    sync_budget_from_state(budget, state)
    assert budget.consumed_usd == pytest.approx(0.106)
    assert budget.consumed_tokens == 460


@pytest.mark.asyncio
async def test_gate_node_interrupt_payload_passthrough():
    budget = BudgetTracker(1.0)
    audit = AuditLog()
    gate = make_gate_node(barrier="post_critic", budget=budget, audit=audit)
    builder: StateGraph = StateGraph(BamasState)
    builder.add_node("gate", gate)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile(checkpointer=MemorySaver())
    state = initial_state(task="t", topology="feedback", agents=[_slot()], pool=["cheap"],
                          base_consumed_usd=0.81, base_consumed_tokens=123)
    out = await graph.ainvoke(state, {"configurable": {"thread_id": "gate-payload"}})
    assert "__interrupt__" in out
    interrupts = out["__interrupt__"]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert payload["action"] == "degrade"
    assert payload["reason"] == "fast_path_80"
    assert payload["barrier"] == "post_critic"
    assert payload["from_topology"] == "feedback"
    assert payload["to_topology"] == "linear"
    assert payload["spent_fraction"] == pytest.approx(0.81)
    assert payload["tokens"] == 123
    assert len(audit.events()) == 1
    ev = audit.events()[0]
    assert ev.kind == "gate" and ev.action == "degrade"
    assert ev.from_topology == "feedback" and ev.to_topology == "linear"


@pytest.mark.asyncio
async def test_gate_node_stop_finalizes_best_output_in_graph():
    budget = BudgetTracker(1.0)
    audit = AuditLog()
    gate = make_gate_node(barrier="post_executor", budget=budget, audit=audit)
    builder: StateGraph = StateGraph(BamasState)
    builder.add_node("gate", gate)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile()
    state = initial_state(task="t", topology="linear", agents=[_slot()], pool=["cheap"],
                          base_consumed_usd=0.96)
    state["current_output"] = "best draft so far"
    out = await graph.ainvoke(state)
    assert "__interrupt__" not in out
    assert out["status"] == "budget_exhausted"
    assert out["final_answer"] == "best draft so far"
    assert out["gate_action"] == "stop"
