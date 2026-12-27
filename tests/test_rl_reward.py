"""Phase 5 — Eq.5 composite reward, constants, and sensitivity harness."""
from __future__ import annotations

import pytest

from bamas.config import settings
from bamas.rl.reward import (
    DEFAULT_SENSITIVITY_GRID,
    RewardHyperparams,
    RewardSample,
    compute_reward,
    sensitivity_analysis,
)

DEFAULT = RewardHyperparams(
    w_perf=1.0,
    w_cost=1.0,
    c_succ=1.0,
    c_fail=1.0,
    c_overflow=2.0,
    g=1.0,
)


def test_success_inside_budget_gets_efficiency_bonus() -> None:
    b = compute_reward(True, 0.25, 1.0, params=DEFAULT)
    assert b.success is True
    assert b.overflow is False
    assert b.performance_reward == pytest.approx(1.0)
    assert b.cost_reward == pytest.approx(0.75)
    assert b.total == pytest.approx(1.75)


def test_success_at_exact_budget_is_not_overflow() -> None:
    b = compute_reward(True, 1.0, 1.0, params=DEFAULT)
    assert b.overflow is False
    assert b.cost_reward == pytest.approx(0.0)
    assert b.total == pytest.approx(1.0)


def test_success_over_budget_gets_heavy_overflow_penalty() -> None:
    b = compute_reward(True, 1.01, 1.0, params=DEFAULT)
    assert b.overflow is True
    assert b.performance_reward == pytest.approx(1.0)
    assert b.cost_reward == pytest.approx(-2.0)
    assert b.total == pytest.approx(-1.0)


def test_failure_inside_budget_gets_no_efficiency_bonus() -> None:
    """Anti-degenerate guard: cheap garbage must not earn the spare-budget bonus."""
    b = compute_reward(False, 0.0, 1.0, params=DEFAULT)
    assert b.performance_reward == pytest.approx(-1.0)
    assert b.cost_reward == pytest.approx(0.0)
    assert b.total == pytest.approx(-1.0)


def test_failure_over_budget_stacks_failure_and_overflow() -> None:
    b = compute_reward(False, 1.5, 1.0, params=DEFAULT)
    assert b.performance_reward == pytest.approx(-1.0)
    assert b.cost_reward == pytest.approx(-2.0)
    assert b.total == pytest.approx(-3.0)


def test_success_zero_cost_gets_full_efficiency_bonus() -> None:
    b = compute_reward(True, 0.0, 1.0, params=DEFAULT)
    assert b.cost_reward == pytest.approx(1.0)
    assert b.total == pytest.approx(2.0)


def test_custom_hyperparameters_are_all_applied() -> None:
    params = RewardHyperparams(
        w_perf=2.0,
        w_cost=3.0,
        c_succ=4.0,
        c_fail=5.0,
        c_overflow=6.0,
        g=7.0,
    )
    inside = compute_reward(True, 0.5, 1.0, params=params)
    assert inside.performance_reward == pytest.approx(4.0)
    assert inside.cost_reward == pytest.approx(3.5)
    assert inside.total == pytest.approx(2.0 * 4.0 + 3.0 * 3.5)

    fail = compute_reward(False, 0.5, 1.0, params=params)
    assert fail.performance_reward == pytest.approx(-5.0)
    assert fail.cost_reward == pytest.approx(0.0)
    assert fail.total == pytest.approx(2.0 * -5.0)

    overflow = compute_reward(True, 2.0, 1.0, params=params)
    assert overflow.performance_reward == pytest.approx(4.0)
    assert overflow.cost_reward == pytest.approx(-6.0)
    assert overflow.total == pytest.approx(2.0 * 4.0 + 3.0 * -6.0)


def test_without_cost_reward_keeps_only_performance_term() -> None:
    no_cost = DEFAULT.without_cost_reward()
    assert no_cost.w_cost == 0.0
    assert no_cost.w_perf == DEFAULT.w_perf
    b = compute_reward(True, 0.25, 1.0, params=no_cost)
    assert b.cost_reward == pytest.approx(0.75)
    assert b.total == pytest.approx(1.0)


def test_from_settings_reads_every_eq5_constant() -> None:
    assert RewardHyperparams.from_settings().as_dict() == {
        "w_perf": settings.rl_w_perf,
        "w_cost": settings.rl_w_cost,
        "c_succ": settings.rl_c_succ,
        "c_fail": settings.rl_c_fail,
        "c_overflow": settings.rl_c_overflow,
        "g": settings.rl_g,
    }


def test_compute_reward_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_reward(True, 0.1, 0.0, params=DEFAULT)
    with pytest.raises(ValueError):
        compute_reward(True, 0.1, -1.0, params=DEFAULT)
    with pytest.raises(ValueError):
        compute_reward(True, -0.1, 1.0, params=DEFAULT)


def test_sensitivity_grid_covers_all_eq5_constants_with_custom_grid() -> None:
    samples = [
        RewardSample(True, 0.25, 1.0),
        RewardSample(True, 1.20, 1.0),
        RewardSample(False, 0.40, 1.0),
    ]
    grid = {
        "w_perf": (0.5, 1.0),
        "w_cost": (0.0, 1.0),
        "c_succ": (1.0, 2.0),
        "c_fail": (1.0, 1.5),
        "c_overflow": (2.0, 3.0),
        "g": (0.5, 1.0),
    }
    rows = sensitivity_analysis(samples, grid=grid)
    assert len(rows) == 2**6
    for row in rows:
        expected = sum(
            compute_reward(s.success, s.actual_cost_usd, s.budget_usd, params=row.params).total
            for s in samples
        ) / len(samples)
        assert row.mean_total_reward == pytest.approx(expected)
        assert row.n_samples == len(samples)
        assert row.success_rate == pytest.approx(2 / 3)
        assert row.overflow_rate == pytest.approx(1 / 3)
        as_dict = row.as_dict()
        assert as_dict["w_perf"] == row.params.w_perf
        assert as_dict["mean_total_reward"] == pytest.approx(expected)


def test_sensitivity_default_grid_and_more_performance_weight_helps_positive_reward() -> None:
    samples = [
        RewardSample(True, 0.25, 1.0),
        RewardSample(True, 0.50, 1.0),
        RewardSample(True, 0.75, 1.0),
        RewardSample(False, 0.25, 1.0),
    ]
    rows = sensitivity_analysis(samples)
    assert len(rows) == 36
    assert DEFAULT_SENSITIVITY_GRID["w_perf"] == (0.5, 1.0, 2.0)
    # Positive mean performance reward means raising w_perf must raise total reward.
    grouped = [r for r in rows if r.params.w_cost == 1.0 and r.params.c_overflow == 2.0
               and r.params.g == 1.0]
    grouped.sort(key=lambda r: r.params.w_perf)
    assert [r.params.w_perf for r in grouped] == [0.5, 1.0, 2.0]
    assert grouped[0].mean_total_reward < grouped[1].mean_total_reward < grouped[2].mean_total_reward


def test_sensitivity_rejects_invalid_inputs() -> None:
    sample = RewardSample(True, 0.25, 1.0)
    with pytest.raises(ValueError):
        sensitivity_analysis([])
    with pytest.raises(ValueError):
        sensitivity_analysis([sample], grid={})
    with pytest.raises(ValueError):
        sensitivity_analysis([sample], grid={"w_perf": ()})
    with pytest.raises(ValueError):
        sensitivity_analysis([sample], grid={"not_a_constant": (1.0,)})
    with pytest.raises(ValueError):
        sensitivity_analysis([RewardSample(True, 0.1, 0.0)])
    with pytest.raises(ValueError):
        sensitivity_analysis([RewardSample(True, -0.1, 1.0)])
