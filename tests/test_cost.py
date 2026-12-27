"""Paper Eq.1: c = T_in*P_in + T_out*P_out (prices are per 1M tokens)."""
import pytest

from bamas.cost import PAPER_T_IN, call_cost_usd, estimate_call, report_cost, tout_upper_bound


def test_nano_cost_known_values():
    # 1000 in + 500 out at $0.10/$0.40 per 1M => (1000*0.10 + 500*0.40)/1e6 = 0.0003
    assert call_cost_usd("gpt-4.1-nano", 1000, 500) == pytest.approx(0.0003)


def test_deepseek_cost_known_values():
    # 1000 in + 500 out at $0.27/$1.10 per 1M => (270 + 550)/1e6 = 0.00082
    assert call_cost_usd("deepseek-v3", 1000, 500) == pytest.approx(0.00082)


def test_estimate_call_returns_delta():
    d = estimate_call("gpt-4.1-nano", PAPER_T_IN, 200)
    assert d.tokens_in == 500
    assert d.tokens_out == 200
    assert d.cost_usd == pytest.approx(call_cost_usd("gpt-4.1-nano", 500, 200))


def test_tout_upper_bound_is_max_of_samples():
    assert tout_upper_bound([120, 300, 45, 300, 88]) == 300
    with pytest.raises(ValueError):
        tout_upper_bound([])


def test_unknown_model_raises_actionable_error():
    with pytest.raises(KeyError, match="unknown model"):
        call_cost_usd("gpt-9000", 10, 10)


def test_report_cost_eq7_scaling():
    assert report_cost(0.0003) == pytest.approx(300.0)