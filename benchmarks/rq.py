"""Phase 6 RQ analyses (RQ1/RQ2/RQ3) over collected benchmark rows.

All outputs are CSVs/JSON written under ``artifacts/benchmarks/rq/``.
Scatter plots are generated when matplotlib is available (optional).
"""
from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import RunRow, compute_metrics, write_metrics_csv

DEFAULT_RQ_DIR = Path("artifacts/benchmarks/rq")


@dataclass
class RQReport:
    rq1_csv: Path
    rq2_csv: Path
    rq3_csv: Path
    summary_json: Path


def _avg_acc(rows: Iterable[RunRow]) -> float:
    rows = list(rows)
    if not rows:
        return 0.0
    return 100.0 * sum(1 for r in rows if r.correct) / len(rows)


def _avg_cost_scaled(rows: Iterable[RunRow]) -> float:
    rows = list(rows)
    if not rows:
        return 0.0
    return sum(r.total_cost_usd for r in rows) / len(rows) * 1e6


def rq1_frontier(rows: list[RunRow], out_dir: Path = DEFAULT_RQ_DIR) -> Path:
    """RQ1: frontier table (method, budget, acc, avg cost) per benchmark."""
    path = out_dir / "rq1_frontier.csv"
    metrics = compute_metrics(rows)
    write_metrics_csv(metrics, path)
    return path


def rq2_naive_compare(rows: list[RunRow], out_dir: Path = DEFAULT_RQ_DIR) -> Path:
    """RQ2: BAMAS vs Naive-CostAware L-levels at matched budget."""
    path = out_dir / "rq2_naive_compare.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "benchmark",
                "budget_scaled",
                "method",
                "accuracy_pct",
                "avg_cost_x1e6",
                "n",
            ]
        )
        for bench in sorted({r.benchmark for r in rows}):
            for budget in sorted({r.budget_scaled for r in rows if r.benchmark == bench}):
                subset = [r for r in rows if r.benchmark == bench and r.budget_scaled == budget]
                for method in sorted({r.method for r in subset}):
                    mrows = [r for r in subset if r.method == method]
                    writer.writerow(
                        [
                            bench,
                            budget,
                            method,
                            round(_avg_acc(mrows), 2),
                            round(_avg_cost_scaled(mrows), 1),
                            len(mrows),
                        ]
                    )
    return path


def rq3_topology_distribution(rows: list[RunRow], out_dir: Path = DEFAULT_RQ_DIR) -> Path:
    """RQ3: topology distribution per benchmark × budget (from run records)."""
    path = out_dir / "rq3_topology_dist.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["benchmark", "budget_scaled", "topology", "count"])
        for bench in sorted({r.benchmark for r in rows}):
            for budget in sorted({r.budget_scaled for r in rows if r.benchmark == bench}):
                subset = [r for r in rows if r.benchmark == bench and r.budget_scaled == budget]
                counts: dict[str, int] = {}
                for r in subset:
                    t = r.topology or "(none)"
                    counts[t] = counts.get(t, 0) + 1
                for t in sorted(counts):
                    writer.writerow([bench, budget, t, counts[t]])
    return path


def write_rq_summary(rows: list[RunRow], out_dir: Path = DEFAULT_RQ_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_rows": len(rows),
        "benchmarks": sorted({r.benchmark for r in rows}),
        "methods": sorted({r.method for r in rows}),
    }
    path = out_dir / "rq_summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return path


def generate_rq_reports(rows: list[RunRow], out_dir: Path = DEFAULT_RQ_DIR) -> RQReport:
    return RQReport(
        rq1_csv=rq1_frontier(rows, out_dir),
        rq2_csv=rq2_naive_compare(rows, out_dir),
        rq3_csv=rq3_topology_distribution(rows, out_dir),
        summary_json=write_rq_summary(rows, out_dir),
    )


def policy_predicted_topology_distribution(
    benchmark: str,
    budgets_scaled: Iterable[float],
    *,
    policy_path: str | Path | None = None,
    n_tasks: int = 30,
    seed: int = 0,
) -> dict[str, dict[float, dict[str, int]]]:
    """RQ3 (offline): distribution the trained policy *predicts* per budget.

    Uses the Phase 5 policy chooser — no LLM calls.  Tasks are drawn from the
    benchmark's loader (mock prompts); the policy is evaluated at each budget.
    """
    from bamas.selection import choose_topology

    from .loaders import load_gsm8k, load_math, load_mbpp, stratified_math_subset

    items: list[Any]
    prompts: list[str]
    if benchmark == "gsm8k":
        items = load_gsm8k(max_items=n_tasks, seed=seed)
        prompts = [f"Solve: {it.question}" for it in items]
    elif benchmark == "mbpp":
        items = load_mbpp(max_items=n_tasks, seed=seed)
        prompts = [it.prompt for it in items]
    elif benchmark == "math":
        all_items = load_math(max_items=None)
        items = stratified_math_subset(all_items, target=n_tasks, seed=seed)
        prompts = [it.problem for it in items]
    else:
        raise ValueError(f"unknown benchmark {benchmark!r}")

    result: dict[str, dict[float, dict[str, int]]] = {benchmark: {}}
    for budget in sorted(budgets_scaled):
        counts: dict[str, int] = {}
        for task in prompts:
            topos = choose_topology(task, budget * 1e-6, policy_path=policy_path)
            counts[topos] = counts.get(topos, 0) + 1
        result[benchmark][budget] = counts
    return result
