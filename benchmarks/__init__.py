"""Phase 6 benchmark reproduction package (GSM8K / MBPP / MATH).

Loaders, scorers, metrics, Naive-CostAware baselines, and a runner that
writes raw rows + metric CSVs under ``artifacts/benchmarks/``.
"""
from __future__ import annotations

__all__ = [
    "BENCHMARK_BUDGETS",
    "MATH_LEVELS",
    "MATH_TYPES",
]

# Paper P14 budgets (scaled ×10^6 cost units). Convert to USD via ×1e-6.
BENCHMARK_BUDGETS: dict[str, tuple[float, ...]] = {
    "gsm8k": (500.0, 875.0, 1250.0, 1625.0, 2000.0),
    "mbpp": (500.0, 875.0, 1250.0, 1625.0, 2000.0),
    "math": (1000.0, 2000.0, 3000.0),
}

MATH_LEVELS: tuple[str, ...] = ("1", "2", "3", "4", "5")
MATH_TYPES: tuple[str, ...] = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

# Paper's 10^-6 cost units -> USD.
BUDGET_UNIT_USD = 1e-6
