"""Phase 5 — execute.py uses the offline policy when topology is not overridden."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bamas.budget import BudgetBand
from bamas.execute import run_task
from bamas.llm import ScriptedLLM, scripted
from bamas.rl.policy import Policy, PolicyConfig, clear_policy_cache


class RecordingPolicy:
    def __init__(self, choice: str) -> None:
        self.choice = choice
        self.calls: list[tuple[str, float, str, bool, bool]] = []

    def select_topology(
        self,
        task_text: str,
        budget: float,
        band: str = "healthy",
        *,
        deterministic: bool = True,
        rng: Any = None,
    ) -> str:
        self.calls.append((task_text, budget, band, deterministic, rng is None))
        return self.choice


class ExplodingPolicy:
    def select_topology(self, *args: Any, **kwargs: Any) -> str:
        raise AssertionError("policy must not be consulted when topology is overridden")


@pytest.mark.asyncio
async def test_run_task_uses_policy_when_topology_not_overridden() -> None:
    llm = ScriptedLLM([scripted(f"r{i}") for i in range(10)])
    policy = RecordingPolicy("linear")
    result = await run_task(
        "do the thing",
        10.0,
        llm=llm,
        policy=policy,  # type: ignore[arg-type]
        band=BudgetBand.CRITICAL,
    )
    assert result.status == "completed"
    assert result.topology == "linear"
    assert result.final_topology == "linear"
    assert policy.calls == [("do the thing", 10.0, "critical", True, True)]


@pytest.mark.asyncio
async def test_run_task_policy_defaults_band_to_healthy() -> None:
    llm = ScriptedLLM([scripted(f"r{i}") for i in range(10)])
    policy = RecordingPolicy("linear")
    result = await run_task(
        "do the thing",
        10.0,
        llm=llm,
        policy=policy,  # type: ignore[arg-type]
    )
    assert result.status == "completed"
    assert policy.calls == [("do the thing", 10.0, "healthy", True, True)]


@pytest.mark.asyncio
async def test_topology_override_bypasses_policy() -> None:
    llm = ScriptedLLM([scripted(f"r{i}") for i in range(10)])
    result = await run_task(
        "do the thing",
        10.0,
        llm=llm,
        topology="linear",
        policy=ExplodingPolicy(),  # type: ignore[arg-type]
    )
    assert result.status == "completed"
    assert result.topology == "linear"

    with pytest.raises(ValueError, match="unknown topology"):
        await run_task(
            "do the thing",
            10.0,
            llm=ScriptedLLM([]),
            topology="warp",
            policy=ExplodingPolicy(),  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_run_task_loads_policy_checkpoint_from_policy_path(tmp_path: Path) -> None:
    cfg = PolicyConfig(embedding_dim=4, hidden_dim=2, seed=0)
    policy = Policy(cfg)
    # Uniform zero logits -> deterministic argmax picks the first paper arm (linear).
    policy.w1 = np.zeros_like(policy.w1)
    policy.b1 = np.zeros_like(policy.b1)
    policy.w2 = np.zeros_like(policy.w2)
    policy.b2 = np.zeros_like(policy.b2)
    path = tmp_path / "policy.json"
    policy.save(path)

    clear_policy_cache()
    try:
        llm = ScriptedLLM([scripted(f"r{i}") for i in range(10)])
        result = await run_task(
            "Write a Python function",
            10.0,
            llm=llm,
            policy_path=path,
        )
        assert result.status == "completed"
        assert result.topology == "linear"
        assert result.final_topology == "linear"
    finally:
        clear_policy_cache()
