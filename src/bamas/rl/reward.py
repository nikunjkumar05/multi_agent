"""Phase 5 — composite reward (paper Eq.5) and sensitivity harness.

Eq.5::

    R_final = w_perf * R_perf + w_cost * R_cost
    R_perf  = +C_succ if solved else -C_fail
    R_cost  = -C_overflow                         if C_actual > B
              g * (1 - C_actual / B)              if C_actual <= B and solved
              0                                   otherwise (failed, no waste bonus)

All numeric constants live in ``bamas.config.Settings`` because the paper
omits their values.  The efficiency bonus is deliberately success-only so a
policy cannot win by returning garbage cheaply.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ..config import settings

_REWARD_FIELDS = frozenset({"w_perf", "w_cost", "c_succ", "c_fail", "c_overflow", "g"})

# Small representative grid for the sensitivity harness; callers can pass a
# custom grid to include C_succ / C_fail or finer points.
DEFAULT_SENSITIVITY_GRID: dict[str, tuple[float, ...]] = {
    "w_perf": (0.5, 1.0, 2.0),
    "w_cost": (0.5, 1.0, 2.0),
    "c_overflow": (1.0, 2.0),
    "g": (0.5, 1.0),
}


@dataclass(frozen=True)
class RewardHyperparams:
    """The six Eq.5 constants (sourced from Settings by default)."""

    w_perf: float = field(default_factory=lambda: settings.rl_w_perf)
    w_cost: float = field(default_factory=lambda: settings.rl_w_cost)
    c_succ: float = field(default_factory=lambda: settings.rl_c_succ)
    c_fail: float = field(default_factory=lambda: settings.rl_c_fail)
    c_overflow: float = field(default_factory=lambda: settings.rl_c_overflow)
    g: float = field(default_factory=lambda: settings.rl_g)

    @classmethod
    def from_settings(cls) -> RewardHyperparams:
        s = settings
        return cls(
            w_perf=s.rl_w_perf,
            w_cost=s.rl_w_cost,
            c_succ=s.rl_c_succ,
            c_fail=s.rl_c_fail,
            c_overflow=s.rl_c_overflow,
            g=s.rl_g,
        )

    def without_cost_reward(self) -> RewardHyperparams:
        """Ablation: same sparse performance reward, zero cost shaping."""
        return replace(self, w_cost=0.0)

    def as_dict(self) -> dict[str, float]:
        return {
            "w_perf": self.w_perf,
            "w_cost": self.w_cost,
            "c_succ": self.c_succ,
            "c_fail": self.c_fail,
            "c_overflow": self.c_overflow,
            "g": self.g,
        }


@dataclass(frozen=True)
class RewardBreakdown:
    """One Eq.5 computation, decomposed for auditing and tests."""

    success: bool
    actual_cost_usd: float
    budget_usd: float
    performance_reward: float
    cost_reward: float
    total: float
    overflow: bool


def _with_override(base: RewardHyperparams, name: str, value: float) -> RewardHyperparams:
    if name == "w_perf":
        return replace(base, w_perf=value)
    if name == "w_cost":
        return replace(base, w_cost=value)
    if name == "c_succ":
        return replace(base, c_succ=value)
    if name == "c_fail":
        return replace(base, c_fail=value)
    if name == "c_overflow":
        return replace(base, c_overflow=value)
    if name == "g":
        return replace(base, g=value)
    raise ValueError(f"unknown reward hyperparameter: {name!r}")


def compute_reward(
    success: bool,
    actual_cost_usd: float,
    budget_usd: float,
    params: RewardHyperparams | None = None,
) -> RewardBreakdown:
    """Compute paper Eq.5 for one completed trajectory."""
    p = params if params is not None else RewardHyperparams.from_settings()
    if budget_usd <= 0:
        raise ValueError("budget_usd must be > 0")
    if actual_cost_usd < 0:
        raise ValueError("actual_cost_usd must be >= 0")

    performance_reward = p.c_succ if success else -p.c_fail
    overflow = actual_cost_usd > budget_usd

    if overflow:
        cost_reward = -p.c_overflow
    elif success:
        cost_reward = p.g * (1.0 - actual_cost_usd / budget_usd)
    else:
        # Efficiency bonus is explicitly success-only (anti-degenerate).
        cost_reward = 0.0

    total = p.w_perf * performance_reward + p.w_cost * cost_reward
    return RewardBreakdown(
        success=success,
        actual_cost_usd=actual_cost_usd,
        budget_usd=budget_usd,
        performance_reward=performance_reward,
        cost_reward=cost_reward,
        total=total,
        overflow=overflow,
    )


@dataclass(frozen=True)
class RewardSample:
    """Minimal trajectory outcome for offline reward sensitivity analysis."""

    success: bool
    actual_cost_usd: float
    budget_usd: float


@dataclass(frozen=True)
class SensitivityRow:
    """Aggregate reward under one point of the hyperparameter grid."""

    params: RewardHyperparams
    n_samples: int
    success_rate: float
    overflow_rate: float
    mean_performance_reward: float
    mean_cost_reward: float
    mean_total_reward: float

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = self.params.as_dict()
        row.update(
            {
                "n_samples": self.n_samples,
                "success_rate": self.success_rate,
                "overflow_rate": self.overflow_rate,
                "mean_performance_reward": self.mean_performance_reward,
                "mean_cost_reward": self.mean_cost_reward,
                "mean_total_reward": self.mean_total_reward,
            }
        )
        return row


def sensitivity_analysis(
    samples: Sequence[RewardSample],
    *,
    grid: Mapping[str, Sequence[float]] | None = None,
    base: RewardHyperparams | None = None,
) -> list[SensitivityRow]:
    """Vary Eq.5 constants over ``grid`` and aggregate mean rewards.

    ``grid`` keys must be among ``w_perf, w_cost, c_succ, c_fail, c_overflow,
    g``.  Values override ``base`` (Settings by default).  Every returned row
    reports the resulting reward decomposition so missing paper constants can
    be stress-tested instead of silently guessed.
    """
    if not samples:
        raise ValueError("sensitivity analysis requires at least one sample")
    for sample in samples:
        if sample.budget_usd <= 0:
            raise ValueError("sample budget_usd must be > 0")
        if sample.actual_cost_usd < 0:
            raise ValueError("sample actual_cost_usd must be >= 0")

    active_grid = DEFAULT_SENSITIVITY_GRID if grid is None else grid
    if not active_grid:
        raise ValueError("sensitivity grid must not be empty")
    base_params = base if base is not None else RewardHyperparams.from_settings()

    keys = list(active_grid)
    unknown = [k for k in keys if k not in _REWARD_FIELDS]
    if unknown:
        raise ValueError(f"unknown sensitivity grid key(s): {', '.join(unknown)}")
    values_per_key: list[tuple[float, ...]] = []
    for key in keys:
        raw_values = active_grid[key]
        values = tuple(float(v) for v in raw_values)
        if not values:
            raise ValueError(f"sensitivity grid key {key!r} has no values")
        values_per_key.append(values)

    n = len(samples)
    rows: list[SensitivityRow] = []
    for combo in product(*values_per_key):
        params = base_params
        overrides = dict(zip(keys, combo, strict=True))
        for key, value in overrides.items():
            params = _with_override(params, key, value)

        totals: list[float] = []
        perf: list[float] = []
        cost: list[float] = []
        successes = 0
        overflows = 0
        for sample in samples:
            b = compute_reward(
                sample.success,
                sample.actual_cost_usd,
                sample.budget_usd,
                params=params,
            )
            totals.append(b.total)
            perf.append(b.performance_reward)
            cost.append(b.cost_reward)
            successes += int(sample.success)
            overflows += int(b.overflow)

        rows.append(
            SensitivityRow(
                params=params,
                n_samples=n,
                success_rate=successes / n,
                overflow_rate=overflows / n,
                mean_performance_reward=sum(perf) / n,
                mean_cost_reward=sum(cost) / n,
                mean_total_reward=sum(totals) / n,
            )
        )
    return rows
