import pytest

from bamas import arena, budget, cost


def test_package_imports():
    assert callable(arena.assign_tiers)
    assert callable(budget.BudgetTracker)
    assert callable(cost.call_cost_usd)

@pytest.mark.asyncio
async def test_mock_llm_records_calls(mock_llm):
    r = await mock_llm.acall(model="gpt-4.1-nano", messages=[{"role": "user", "content": "2+2?"}])
    assert r.text == "answer 0"
    assert len(mock_llm.calls) == 1
    assert mock_llm.calls[0]["model"] == "gpt-4.1-nano"