"""Shared fixtures. No network access in the test suite, ever (v1 lesson)."""
import pytest

from bamas.budget import BudgetTracker
from bamas.llm import ScriptedLLM, scripted


@pytest.fixture()
def mock_llm() -> ScriptedLLM:
    """Default scripted LLM with 50 canned responses."""
    return ScriptedLLM([scripted(f"answer {i}") for i in range(50)])

@pytest.fixture()
def budget() -> BudgetTracker:
    return BudgetTracker(budget_usd=1.00)