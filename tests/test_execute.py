import pytest

from bamas.execute import run_task
from bamas.llm import ScriptedLLM, scripted


@pytest.mark.asyncio
async def test_run_task_linear_e2e():
    llm = ScriptedLLM([scripted(f"r{i}") for i in range(6)])
    res = await run_task("do the thing", 10.0, llm=llm, topology="linear")
    assert res.status == "completed"
    assert len(res.steps) == 6
    assert res.total_cost_usd > 0


@pytest.mark.asyncio
async def test_run_task_rejects_unknown_topology():
    llm = ScriptedLLM([])
    with pytest.raises(ValueError):
        await run_task("t", 1.0, llm=llm, topology="warp")