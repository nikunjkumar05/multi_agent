from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import PRICE_TABLE, settings
from .cost import CostDelta, call_cost_usd


class BudgetBand(Enum):
    HEALTHY = "healthy"                 # < 70% spent
    TIER_DOWNGRADE = "tier_downgrade"   # 70–90%
    STRUCTURAL_DEGRADE = "structural"   # 90–100%
    CRITICAL = "critical"               # >= 100%

@dataclass
class BudgetTracker:
    budget_usd: float
    consumed_usd: float = 0.0
    consumed_tokens: int = 0
    price_table: dict[str, tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        if self.budget_usd <= 0:
            raise ValueError("budget_usd must be > 0")

    def charge(self, model: str, tokens_in: int, tokens_out: int) -> CostDelta:
        table = self.price_table if self.price_table is not None else PRICE_TABLE
        d = CostDelta(tokens_in, tokens_out, call_cost_usd(model, tokens_in, tokens_out, table))
        self.consumed_usd += d.cost_usd
        self.consumed_tokens += d.tokens_in + d.tokens_out
        return d

    def charge_delta(self, d: CostDelta) -> None:
        """Accept a CostDelta produced elsewhere (e.g. a parallel worker)."""
        self.consumed_usd += d.cost_usd
        self.consumed_tokens += d.tokens_in + d.tokens_out

    @property
    def fraction_spent(self) -> float:
        return self.consumed_usd / self.budget_usd

    def remaining(self) -> float:
        return self.budget_usd - self.consumed_usd

    @property
    def band(self) -> BudgetBand:
        f = self.fraction_spent
        if f >= settings.band_critical_at:
            return BudgetBand.CRITICAL
        if f >= settings.band_degrade_at:
            return BudgetBand.STRUCTURAL_DEGRADE
        if f >= settings.band_downgrade_at:
            return BudgetBand.TIER_DOWNGRADE
        return BudgetBand.HEALTHY

    # ---- N6: pre-LLM check ----
    def pre_llm_ok(self, threshold: float | None = None) -> bool:
        """False when the remaining budget is too thin to justify another call."""
        t = settings.pre_llm_skip_at if threshold is None else threshold
        return self.fraction_spent < t

    # ---- N8: parallel-cap allocator (Star topology) ----
    def branch_caps(self, n_branches: int) -> list[float]:
        """Split parallel_cap_fraction of the remaining budget across branches.
        Guarantees: len == n_branches, each cap >= 0, sum(caps) <= remaining * 0.80.
        """
        if n_branches <= 0:
            raise ValueError("n_branches must be >= 1")
        headroom = max(0.0, self.remaining() * settings.parallel_cap_fraction)
        return [headroom / n_branches] * n_branches

    def circuit_breaker_tripped(self) -> bool:
        return self.consumed_usd >= self.budget_usd * settings.circuit_breaker_at