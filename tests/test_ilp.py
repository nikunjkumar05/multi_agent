"""ILP provisioning: hand-checked cases + the Eq.2 guarantee."""
import pytest

from bamas.ilp import ProvisionError, ProvisionResult, provision, tier_weights

# Synthetic 3-tier table, chosen so costs are nice round numbers when t_out=0:
# cost = 500 * p_in / 1e6
SYN_TABLE = {"high": (4000.0, 1.0), "mid": (2000.0, 1.0), "low": (1000.0, 1.0)}
SYN_ARENA = {"high": 1300.0, "mid": 1250.0, "low": 1200.0}
POOL = ["low", "mid", "high"]  # deliberately unsorted input
KW = {"t_out": 0, "price_table": SYN_TABLE, "arena_scores": SYN_ARENA}
# costs best->worst order: high=2.0, mid=1.0, low=0.5


def test_tier_weights_hand_computed():
    w = tier_weights([2.0, 1.0, 0.5], budget=1.0)
    # W3 = 1 ; W2 = 1 + 1*floor(1/0.5) = 3 ; W1 = 1 + 3*floor(1/1.0) + 1*floor(1/0.5) = 6
    assert w == [6.0, 3.0, 1.0]


def test_higher_tier_beats_any_lower_bundle():
    for costs in ([2.0, 1.0, 0.5], [3.0, 1.0, 0.5, 0.2], [1.0, 0.5]):
        for budget in (0.8, 1.5, 4.0, 10.0):
            w = tier_weights(costs, budget)
            for i in range(len(w) - 1):
                lower = sum(w[j] * int(budget // costs[j]) for j in range(i + 1, len(w)))
                assert w[i] > lower, (costs, budget)


def test_weights_strictly_decrease():
    assert tier_weights([2.0, 1.0, 0.5], 100.0) == sorted(
        tier_weights([2.0, 1.0, 0.5], 100.0), reverse=True
    )


def _names(r: ProvisionResult):
    return [(p.model, p.instances) for p in r.selected]


def test_tight_budget_picks_two_cheapest():
    r = provision(POOL, 1.0, **KW)          # only 2 low calls fit
    assert _names(r) == [("low", 2)]


def test_medium_budget_upgrades_one_slot():
    r = provision(POOL, 1.5, **KW)          # mid + low beats 2 low (weight 4 > 2)
    assert _names(r) == [("mid", 1), ("low", 1)]


def test_high_budget_picks_top_tier():
    r = provision(POOL, 4.0, **KW)          # two high calls (cost 4.0) dominate
    assert _names(r) == [("high", 2)]


def test_very_tight_budget_raises():
    with pytest.raises(ProvisionError):
        provision(POOL, 0.9, **KW)          # 2 x low = 1.0 > 0.9


def test_needs_two_distinct_models():
    with pytest.raises(ProvisionError):
        provision(["high", "high"], 10.0, **KW)


def test_selection_varies_with_budget_real_config():
    from bamas.arena import ARENA_SNAPSHOT_DATE
    from bamas.config import PRICE_TABLE_DATE
    summary = []
    for b in (0.0006, 0.001, 0.004):
        r = provision(["deepseek-v3", "gpt-4.1-nano"], b)
        summary.append(tuple(p.model for p in r.selected))
    assert len(set(summary)) >= 2
    print("snapshot", PRICE_TABLE_DATE, ARENA_SNAPSHOT_DATE)


def test_duplicate_pool_entries_deduped():
    r = provision(["low", "high", "high", "mid"], 1.5, **KW)
    assert sorted(p.model for p in r.selected) == ["low", "mid"]


def test_determinism():
    a = provision(POOL, 2.5, **KW)
    b = provision(POOL, 2.5, **KW)
    assert _names(a) == _names(b)


def test_result_reports_headroom_and_weights():
    r = provision(POOL, 4.0, **KW)
    assert r.expected_cost_usd == pytest.approx(4.0)
    assert r.headroom_usd == pytest.approx(0.0)
    assert all(p.tier_weight > 0 for p in r.selected)