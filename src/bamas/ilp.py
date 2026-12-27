"""Phase 2 — Budget-constrained LLM provisioning (paper Eq.2–3).
Performance-first selection: maximize a recursively-defined tier weight
subject to (a) sum of estimated per-call costs <= budget, (b) at least 2 LLMs selected.

Weights are defined bottom-up (Eq.2):  W_L = 1,
W_i = 1 + sum over j > i of W_j * floor(B / c_j).

By construction, any single higher-tier LLM outweighs any budget-feasible
bundle of lower-tier LLMs — that is the lexicographic guarantee.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp  # type: ignore[import-untyped]

from .arena import ARENA_SCORES, ARENA_SNAPSHOT_DATE
from .config import PRICE_TABLE, PRICE_TABLE_DATE

PAPER_T_IN = 500  # same estimate as cost.py


class ProvisionError(RuntimeError):
    """No ILP solution exists (e.g. budget can't cover 2 calls)."""


@dataclass(frozen=True)
class ProvisionedModel:
    model: str
    tier: str
    tier_index: int      # 1 = best
    tier_weight: float
    instances: int
    est_call_cost_usd: float


@dataclass(frozen=True)
class ProvisionResult:
    budget_usd: float
    selected: tuple[ProvisionedModel, ...]  # best -> worst tier
    expected_cost_usd: float
    headroom_usd: float
    total_weight: float
    tie_breaking: str
    price_table_date: str
    arena_snapshot: str
    t_out: int


def tier_weights(costs: Sequence[float], budget: float) -> list[float]:
    """Eq.2 — costs must be ordered best -> worst tier."""
    n = len(costs)
    w = [1.0] * n
    for i in range(n - 2, -1, -1):
        w[i] = 1.0 + sum(w[j] * _floor_div(budget, costs[j]) for j in range(i + 1, n))
    return w


def _floor_div(budget: float, cost: float) -> int:
    return math.floor(budget / cost) if cost > 0 else 0


def _call_cost(model: str, t_in: int, t_out: int,
               price_table: dict[str, tuple[float, float]]) -> float:
    p_in, p_out = price_table[model]  # KeyError impossible here (checked earlier)
    return (t_in * p_in + t_out * p_out) / 1_000_000


def provision(
    pool: Sequence[str],
    budget_usd: float,
    *,
    t_out: int = 500,
    slots_per_model: int = 3,
    price_table: dict[str, tuple[float, float]] | None = None,
    arena_scores: dict[str, float] | None = None,
) -> ProvisionResult:
    """Solve the provisioning ILP for a fixed task.

    Args:
        pool: candidate model names (duplicates deduped).
        budget_usd: per-task budget B.
        t_out: estimated output tokens per call (paper: max over 50 samples).
        slots_per_model: how many identical instances of one model may be chosen.
        price_table / arena_scores: optional overrides (used by tests).
    """
    if budget_usd <= 0:
        raise ValueError("budget_usd must be > 0")
    slots_per_model = int(slots_per_model)
    if slots_per_model < 1:
        raise ValueError("slots_per_model must be >= 1")

    table = price_table if price_table is not None else PRICE_TABLE
    arena = arena_scores if arena_scores is not None else ARENA_SCORES
    unique = list(dict.fromkeys(pool))
    if len(unique) < 2:
        raise ProvisionError("pool must contain at least 2 distinct models")

    missing = [m for m in unique if m not in table]
    if missing:
        raise ProvisionError(f"no prices for: {', '.join(sorted(missing))}")

    # Deterministic order: arena score desc, then name asc (documented tie-breaking).
    order = sorted(unique, key=lambda m: (-arena.get(m, 0.0), m))
    costs = [_call_cost(m, PAPER_T_IN, t_out, table) for m in order]
    weights = tier_weights(costs, budget_usd)
    n_models = len(order)
    n_vars = n_models * slots_per_model

    # Feasibility pre-check: two cheapest calls must fit.
    cheapest = min(costs)
    if 2 * cheapest > budget_usd:
        raise ProvisionError(
            f"budget {budget_usd:.6f} cannot cover 2 calls "
            f"(cheapest {cheapest:.6f} each)"
        )

    obj = np.array(
        [-w for w in weights for _ in range(slots_per_model)], dtype=np.float64
    )
    budget_row = np.array(
        [c for c in costs for _ in range(slots_per_model)], dtype=np.float64
    )
    ones = np.ones(n_vars, dtype=np.float64)
    constraints = [
        LinearConstraint(budget_row.reshape(1, -1), -np.inf, budget_usd),
        LinearConstraint(ones.reshape(1, -1), 2, np.inf),
    ]
    res = milp(
        obj,
        integrality=np.ones(n_vars),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=constraints,
    )
    if not res.success:
        raise ProvisionError(f"ILP solver failed: {res.message}")

    x = np.rint(res.x).astype(int)
    selected: list[ProvisionedModel] = []
    expected = 0.0
    total_weight = 0.0
    for i, model in enumerate(order):
        count = int(x[i * slots_per_model:(i + 1) * slots_per_model].sum())
        if count == 0:
            continue
        expected += count * costs[i]
        total_weight += count * weights[i]
        selected.append(ProvisionedModel(
            model=model,
            tier=f"A{i + 1}",
            tier_index=i + 1,
            tier_weight=weights[i],
            instances=count,
            est_call_cost_usd=costs[i],
        ))

    return ProvisionResult(
        budget_usd=budget_usd,
        selected=tuple(selected),
        expected_cost_usd=expected,
        headroom_usd=budget_usd - expected,
        total_weight=total_weight,
        tie_breaking="arena_score_desc, else model_name",
        price_table_date=PRICE_TABLE_DATE,
        arena_snapshot=ARENA_SNAPSHOT_DATE,
        t_out=t_out,
    )