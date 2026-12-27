"""Phase 6 metrics: accuracy, Avg Cost (Eq.7 ×10^6), OOB counts, spend stats."""
from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

AP = 1e6  # paper Eq.7 presentation scaling


@dataclass
class RunRow:
    """One executed benchmark task (matching the raw JSONL row)."""

    benchmark: str
    method: str          # bamas | naive-l1-dsv3 | naive-l2-gpt | ...
    topology: str        # initial topology used
    budget_scaled: float # paper scaled budget (×10^6 units)
    budget_usd: float
    task_index: int
    task_text: str
    status: str
    final_answer: str
    correct: bool | None = None
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    degradations: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_scaled(self) -> float:
        return self.total_cost_usd * AP

    @property
    def oob(self) -> bool:
        return self.total_cost_usd > self.budget_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "method": self.method,
            "topology": self.topology,
            "budget_scaled": self.budget_scaled,
            "budget_usd": self.budget_usd,
            "task_index": self.task_index,
            "task_text": self.task_text,
            "status": self.status,
            "final_answer": self.final_answer,
            "correct": self.correct,
            "total_cost_usd": self.total_cost_usd,
            "cost_scaled": self.cost_scaled,
            "total_tokens": self.total_tokens,
            "degradations": self.degradations,
            "oob": self.oob,
            "meta": self.meta,
        }


@dataclass
class MethodMetrics:
    benchmark: str
    method: str
    budget_scaled: float
    n: int = 0
    n_correct: int = 0
    n_oob: int = 0
    cost_sum: float = 0.0
    cost_max: float = 0.0
    cost_min: float = 0.0
    tokens_sum: int = 0
    degraded: int = 0

    @property
    def accuracy(self) -> float:
        return 100.0 * self.n_correct / self.n if self.n else 0.0

    @property
    def avg_cost_scaled(self) -> float:
        return (self.cost_sum / self.n) * AP if self.n else 0.0

    @property
    def mean_spend_scaled(self) -> float:
        return self.avg_cost_scaled

    @property
    def max_spend_scaled(self) -> float:
        return self.cost_max * AP

    def to_row(self) -> list[Any]:
        return [
            self.benchmark,
            self.method,
            self.budget_scaled,
            self.n,
            round(self.accuracy, 2),
            round(self.avg_cost_scaled, 1),
            round(self.mean_spend_scaled, 1),
            round(self.max_spend_scaled, 1),
            self.n_oob,
            self.degraded,
            self.tokens_sum,
        ]

    HEADER: ClassVar[list[str]] = [
        "benchmark",
        "method",
        "budget_scaled",
        "n",
        "accuracy_pct",
        "avg_cost_x1e6",
        "mean_spend_x1e6",
        "max_spend_x1e6",
        "n_oob",
        "n_degraded",
        "total_tokens",
    ]


def compute_metrics(rows: Iterable[RunRow]) -> list[MethodMetrics]:
    """Group rows by (benchmark, method, budget_scaled) and summarize."""
    groups: dict[tuple[str, str, float], list[RunRow]] = {}
    for row in rows:
        groups.setdefault((row.benchmark, row.method, row.budget_scaled), []).append(row)

    out: list[MethodMetrics] = []
    for (bench, method, budget), group in groups.items():
        m = MethodMetrics(benchmark=bench, method=method, budget_scaled=budget)
        costs: list[float] = []
        for row in group:
            m.n += 1
            costs.append(row.total_cost_usd)
            m.cost_sum += row.total_cost_usd
            m.cost_max = max(m.cost_max, row.total_cost_usd)
            m.cost_min = min(m.cost_min, row.total_cost_usd) if costs else row.total_cost_usd
            m.tokens_sum += row.total_tokens
            if row.correct:
                m.n_correct += 1
            if row.oob:
                m.n_oob += 1
            if row.degradations:
                m.degraded += 1
        out.append(m)
    return out


def write_rows_jsonl(rows: Iterable[RunRow], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    return path


def write_metrics_csv(metrics: list[MethodMetrics], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(MethodMetrics.HEADER)
        for m in metrics:
            writer.writerow(m.to_row())
    return path


def load_rows_jsonl(path: Path) -> list[RunRow]:
    rows: list[RunRow] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            rows.append(
                RunRow(
                    benchmark=d["benchmark"],
                    method=d["method"],
                    topology=d.get("topology", ""),
                    budget_scaled=d["budget_scaled"],
                    budget_usd=d["budget_usd"],
                    task_index=d["task_index"],
                    task_text=d["task_text"],
                    status=d.get("status", ""),
                    final_answer=d.get("final_answer", ""),
                    correct=d.get("correct"),
                    total_cost_usd=d.get("total_cost_usd", 0.0),
                    total_tokens=d.get("total_tokens", 0),
                    degradations=d.get("degradations", 0),
                    meta=d.get("meta", {}),
                )
            )
    return rows
