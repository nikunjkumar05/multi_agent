"""BudgetTracker: bands, delta-only accounting, parallel caps, circuit breaker."""
import pytest

from bamas.budget import BudgetBand, BudgetTracker
from bamas.cost import CostDelta


def make(spent_fraction: float) -> BudgetTracker:
    b = BudgetTracker(budget_usd=100.0)
    b.consumed_usd = 100.0 * spent_fraction
    return b


def test_charge_accumulates_by_delta_only():
    b = BudgetTracker(budget_usd=10.0)
    d1 = b.charge("gpt-4.1-nano", 1000, 500)   # 0.0003
    b.charge("gpt-4.1-nano", 1000, 500)   # 0.0003
    assert b.consumed_usd == pytest.approx(0.0006)      # sum of deltas
    assert b.consumed_tokens == 3000                     # (1500 + 1500)
    assert d1.cost_usd == pytest.approx(0.0003)          # delta, not cumulative


def test_charge_delta_accepts_external_deltas():
    b = BudgetTracker(budget_usd=10.0)
    b.charge_delta(CostDelta(tokens_in=10, tokens_out=5, cost_usd=0.001))
    b.charge_delta(CostDelta(tokens_in=10, tokens_out=5, cost_usd=0.002))
    assert b.consumed_usd == pytest.approx(0.003)


@pytest.mark.parametrize("frac,band", [
    (0.00, BudgetBand.HEALTHY),
    (0.69, BudgetBand.HEALTHY),
    (0.70, BudgetBand.TIER_DOWNGRADE),
    (0.89, BudgetBand.TIER_DOWNGRADE),
    (0.90, BudgetBand.STRUCTURAL_DEGRADE),
    (0.99, BudgetBand.STRUCTURAL_DEGRADE),
    (1.00, BudgetBand.CRITICAL),
    (1.50, BudgetBand.CRITICAL),
])
def test_band_boundaries(frac, band):
    assert make(frac).band is band


def test_remaining_and_fraction():
    b = BudgetTracker(budget_usd=50.0)
    b.charge("gpt-4.1-nano", 1000, 500)
    assert b.fraction_spent == pytest.approx(0.0003 / 50.0)
    assert b.remaining() == pytest.approx(50.0 - 0.0003)


def test_pre_llm_ok_skips_at_90_percent():
    assert make(0.89).pre_llm_ok() is True
    assert make(0.90).pre_llm_ok() is False
    assert make(0.70).pre_llm_ok(threshold=0.50) is False  # custom threshold respected


def test_branch_caps_split_only_80_percent_of_remaining():
    b = make(0.50)  # $50 remaining of $100
    caps = b.branch_caps(4)
    assert len(caps) == 4
    assert sum(caps) == pytest.approx(40.0)   # 80% of 50
    assert all(c == pytest.approx(10.0) for c in caps)


def test_branch_caps_never_negative_and_never_above_remaining():
    caps = make(0.0).branch_caps(5)
    assert sum(caps) <= 100.0
    assert make(1.10).branch_caps(3) == [0.0, 0.0, 0.0]  # overspent => no caps
    with pytest.raises(ValueError):
        make(0.0).branch_caps(0)


def test_circuit_breaker_trips_at_110_percent():
    assert make(1.09).circuit_breaker_tripped() is False
    assert make(1.10).circuit_breaker_tripped() is True


def test_zero_budget_rejected():
    with pytest.raises(ValueError):
        BudgetTracker(budget_usd=0.0)