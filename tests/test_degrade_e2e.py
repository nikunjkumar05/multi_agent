"""Phase 4 end-to-end forced-burn degradation test (N10).

Budget $0.001 with default pool selects deepseek-v3 (critic) + gpt-4.1-nano
(executor) for feedback. Scripted token counts burn 80.5% by the first critic
call, forcing the gate to interrupt and degrade feedback -> linear mid-run.
The draft artifact must hand off to linear, spend must stay <= 110%, and the
audit trail must record gate + degradation events.
"""
from __future__ import annotations

import pytest

from bamas.execute import run_task
from bamas.llm import ScriptedLLM, scripted


@pytest.mark.asyncio
async def test_feedback_degrades_to_linear_under_forced_burn():
    llm = ScriptedLLM([
        # feedback executor (gpt-4.1-nano): 1300*0.10 + 50*0.40 = $0.000150 (15%)
        scripted("draft answer", tokens_in=1300, tokens_out=50),
        # feedback critic (deepseek-v3): 1000*0.27 + 350*1.10 = $0.000655 (cum 80.5%)
        scripted("REVISE: add detail", tokens_in=1000, tokens_out=350),
        # linear executor 1 (deepseek-v3): 100*0.27 + 20*1.10 = $0.000049 (cum 85.4%)
        scripted("ds refined answer", tokens_in=100, tokens_out=20),
        # linear executor 2 (gpt-4.1-nano): 100*0.10 + 20*0.40 = $0.000018 (cum 87.2%)
        scripted("nano final answer", tokens_in=100, tokens_out=20),
    ])
    res = await run_task("do the thing", 0.001, llm=llm, topology="feedback")

    assert res.status == "completed"
    assert res.topology == "feedback"
    assert res.final_topology == "linear"
    assert len(res.degradations) == 1
    deg = res.degradations[0]
    assert deg.from_topology == "feedback" and deg.to_topology == "linear"
    assert deg.reason == "fast_path_80"
    assert deg.fallback is False
    assert deg.spent_fraction == pytest.approx(0.805)

    # Artifacts preserved: draft came from feedback, then linear saw it as prior work.
    assert [s.kind for s in res.steps] == ["execute", "critique", "execute", "execute"]
    assert res.steps[0].output == "draft answer"
    assert "draft answer" in llm.calls[2]["messages"][0]["content"]
    assert res.final_answer == "nano final answer"
    assert [s.index for s in res.steps] == [1, 2, 3, 4]
    assert res.total_cost_usd == pytest.approx(0.000872)
    assert res.total_cost_usd <= 0.001 * 1.10

    # Audit trail: gate fires, degradation from/to, tier/skip not triggered at 80.5%.
    kinds = [e.kind for e in res.audit_events]
    assert "gate" in kinds and "degradation" in kinds
    gate_fire = [e for e in res.audit_events if e.kind == "gate" and e.action == "degrade"]
    assert gate_fire and "fast_path_80" in gate_fire[0].reason
    deg_ev = [e for e in res.audit_events if e.kind == "degradation"]
    assert len(deg_ev) == 1
    assert deg_ev[0].from_topology == "feedback"
    assert deg_ev[0].to_topology == "linear"
    assert deg_ev[0].tokens == sum(s.tokens_in + s.tokens_out for s in res.steps[:2])
    assert deg_ev[0].cost_usd == pytest.approx(0.000805)
