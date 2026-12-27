"""Estimated cost model — paper Eq.1 and Eq.7."""
from dataclasses import dataclass

from .config import PRICE_TABLE


@dataclass(frozen=True)
class CostDelta:
    """What one LLM call added. Never cumulative — callers sum deltas (N7)."""
    tokens_in: int
    tokens_out: int
    cost_usd: float


def call_cost_usd(model: str, tokens_in: int, tokens_out: int,
                  price_table: dict[str, tuple[float, float]] | None = None) -> float:
    """Eq.1 — c = Tin*Pin + Tout*Pout (prices are per 1M tokens)."""
    table = price_table if price_table is not None else PRICE_TABLE
    try:
        p_in, p_out = table[model]
    except KeyError:
        known = ", ".join(sorted(table))
        raise KeyError(
            f"unknown model {model!r}; known: {known} "
            f"(add to PRICE_TABLE in config.py, or pass price_table=…)"
        ) from None
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


PAPER_T_IN = 500  # paper: typical 128–256, doubled for multi-agent context


def estimate_call(model: str, t_in: int, t_out: int,
                  price_table: dict[str, tuple[float, float]] | None = None) -> CostDelta:
    return CostDelta(t_in, t_out, call_cost_usd(model, t_in, t_out, price_table))


def tout_upper_bound(output_lengths: list[int]) -> int:
    """Tout estimate: max observed output length over 50 sampled training instances."""
    if not output_lengths:
        raise ValueError("output_lengths must be non-empty")
    return max(output_lengths)


def report_cost(cost_usd: float) -> float:
    """Eq.7 — the paper multiplies by 1e6 for its 'Avg Cost' presentation."""
    return cost_usd * 1e6