"""Phase 6 runner: execute BAMAS / naive baselines over benchmark items.

Two execution modes:
  * ``MockLLM``        — deterministic offline plumbing smoke (accuracy is
                         arbitrary; validates the whole pipeline).
  * ``GoldAnswerLLM``  — offline smoke that returns gold-formatted answers so
                         scoring reaches 100% on GSM8K/MATH (validates the
                         correct-path plumbing).
  * ``OpenAICompatibleClient`` — live provider runs (real accuracy; needs
                         keys/rate headroom, see docs/reproduction-report.md).

Results are saved as JSONL rows + per-method metrics CSV + summary JSON under
``artifacts/benchmarks/<run_tag>/``.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bamas.llm import LLMClient, LLMResult, MockLLM

from . import BENCHMARK_BUDGETS
from .loaders import budget_usd, load_gsm8k, load_math, load_mbpp, stratified_math_subset
from .metrics import RunRow, compute_metrics, write_metrics_csv, write_rows_jsonl
from .naive_cost_aware import MODEL_DSV3, MODEL_GP_T_NANO, run_naive
from .scorers import SCORERS


class GoldAnswerLLM:
    """Offline LLM that returns gold-formatted answers for the supplied tasks.

    ``responses`` maps task prompt -> gold model response.  Used by the smoke
    runner to validate the full score path (extract -> score -> metrics).
    """

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def acall(
        self, *, model: str, messages: list[dict[str, Any]], max_tokens: int = 512
    ) -> LLMResult:
        blob = "".join(
            str(item.get("content", "")) for item in messages if isinstance(item, dict)
        )
        self.calls.append({"model": model, "max_tokens": max_tokens})
        hit = None
        for key, value in self.responses.items():
            if key and key in blob:
                hit = value
                break
        if hit is None:
            hit = "I could not determine the requested task."
        return LLMResult(text=hit, tokens_in=100, tokens_out=60, model=model)


def build_task_prompt(benchmark: str, item: Any) -> str:
    if benchmark == "gsm8k":
        return (
            "Solve this math word problem step by step and give the final "
            f"answer.\n\nQuestion: {item.question}"
        )
    if benchmark == "mbpp":
        return f"{item.prompt}\n\nComplete the function definition above. Return only the code."
    if benchmark == "math":
        return (
            "Solve the problem step by step. Put your final answer inside "
            f"\\boxed{{...}}.\n\nProblem: {item.problem}"
        )
    raise ValueError(f"unknown benchmark {benchmark!r}")


def gold_response_for(benchmark: str, item: Any) -> str:
    from .scorers import extract_boxed

    if benchmark == "gsm8k":
        return f"Working through it, the final answer is {item.gold_number}."
    if benchmark == "math":
        boxed = extract_boxed(item.solution)
        if boxed is None:
            boxed = item.solution
        return f"After solving, the answer is $\\boxed{{{boxed}}}$."
    if benchmark == "mbpp":
        # Cannot fabricate passing code generically; return a stub so the MBPP
        # gold smoke validates mechanics only (correct=False is fine there).
        return f"{item.prompt}\n    return None"
    raise ValueError(f"unknown benchmark {benchmark!r}")


@dataclass
class BenchmarkConfig:
    benchmark: str
    max_items: int = 5
    seed: int = 0
    budgets_scaled: tuple[float, ...] | None = None
    methods: tuple[str, ...] = ("bamas",)  # bamas | bamas-<topology> | naive-l<n>-<model>
    t_out: int = 500
    max_tokens: int = 512
    max_rounds: int = 4
    slots_per_model: int = 3
    pool: tuple[str, ...] = (MODEL_DSV3, MODEL_GP_T_NANO)
    policy_path: str | Path | None = None
    price_table: dict[str, tuple[float, float]] | None = None
    data_dir: Path | None = None
    out_dir: Path = Path("artifacts/benchmarks")

    def __post_init__(self) -> None:
        if self.benchmark not in BENCHMARK_BUDGETS:
            raise ValueError(f"unknown benchmark {self.benchmark!r}")
        if self.budgets_scaled is None:
            self.budgets_scaled = BENCHMARK_BUDGETS[self.benchmark]
        if not self.methods:
            raise ValueError("at least one method required")


def _load_items(cfg: BenchmarkConfig) -> list[Any]:
    data_dir = cfg.data_dir
    items: list[Any]
    if cfg.benchmark == "gsm8k":
        items = load_gsm8k(data_dir / "gsm8k.jsonl" if data_dir else None, max_items=cfg.max_items, seed=cfg.seed)
    elif cfg.benchmark == "mbpp":
        items = load_mbpp(data_dir / "mbpp.jsonl" if data_dir else None, max_items=cfg.max_items, seed=cfg.seed)
    elif cfg.benchmark == "math":
        all_items = load_math(data_dir / "math.jsonl" if data_dir else None, max_items=None)
        items = stratified_math_subset(all_items, target=cfg.max_items, seed=cfg.seed)
    else:
        raise ValueError(f"unknown benchmark {cfg.benchmark!r}")
    return items


async def run_one(
    cfg: BenchmarkConfig,
    method: str,
    budget_scaled: float,
    item: Any,
    prompt: str,
    llm: LLMClient,
    task_index: int,
) -> RunRow:
    from bamas.execute import run_task

    budget = budget_usd(cfg.benchmark, budget_scaled)
    row = RunRow(
        benchmark=cfg.benchmark,
        method=method,
        topology="",
        budget_scaled=budget_scaled,
        budget_usd=budget,
        task_index=task_index,
        task_text=prompt,
        status="",
        final_answer="",
    )
    try:
        if method == "bamas":
            result = await run_task(
                prompt,
                budget,
                llm=llm,
                topology=None,
                pool=list(cfg.pool),
                t_out=cfg.t_out,
                max_tokens=cfg.max_tokens,
                max_rounds=cfg.max_rounds,
                slots_per_model=cfg.slots_per_model,
                price_table=cfg.price_table,
                policy_path=cfg.policy_path,
            )
        elif method.startswith("bamas-"):
            topology = method.removeprefix("bamas-")
            if topology not in ("linear", "star", "feedback", "planner_driven"):
                raise ValueError(f"unknown forced topology in method {method!r}")
            result = await run_task(
                prompt,
                budget,
                llm=llm,
                topology=topology,
                pool=list(cfg.pool),
                t_out=cfg.t_out,
                max_tokens=cfg.max_tokens,
                max_rounds=cfg.max_rounds,
                slots_per_model=cfg.slots_per_model,
                price_table=cfg.price_table,
                policy_path=cfg.policy_path,
            )
        elif method.startswith("naive-"):
            _, level_raw, model = method.split("-", 2)
            level = int(level_raw[1:])
            if model == "dsv3":
                model_name = MODEL_DSV3
            elif model == "gpt":
                model_name = MODEL_GP_T_NANO
            else:
                raise ValueError(f"unknown naive model {model!r}")
            result = await run_naive(
                prompt,
                model_name,
                level,
                budget,
                llm,
                t_out=cfg.t_out,
                max_tokens=cfg.max_tokens,
                max_rounds=1,
                price_table=cfg.price_table,
            )
        else:
            raise ValueError(f"unknown method {method!r}")

        row.topology = result.topology
        row.status = result.status
        row.final_answer = result.final_answer
        row.total_cost_usd = result.total_cost_usd
        row.total_tokens = result.total_tokens
        row.degradations = len(result.degradations)
        scorer = SCORERS[cfg.benchmark]
        row.correct = bool(scorer(result.final_answer, item)) if result.final_answer else False
    except Exception as exc:  # noqa: BLE001 - record per-task failures
        row.status = f"error: {type(exc).__name__}: {exc}"
        row.meta["error"] = str(exc)
    return row


async def run_benchmark(
    cfg: BenchmarkConfig,
    llm: LLMClient,
    *,
    on_row: Callable[[RunRow], None] | None = None,
) -> tuple[list[RunRow], Path]:
    """Run one benchmark config; returns (rows, output_dir)."""
    items = _load_items(cfg)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[RunRow] = []
    start = time.monotonic()
    total = len(items) * len(cfg.methods) * len(cfg.budgets_scaled or ())
    done = 0
    for item_index, item in enumerate(items):
        prompt = build_task_prompt(cfg.benchmark, item)
        for method in cfg.methods:
            for budget_scaled in cfg.budgets_scaled or ():
                row = await run_one(
                    cfg, method, budget_scaled, item, prompt, llm, item_index
                )
                rows.append(row)
                done += 1
                if on_row is not None:
                    on_row(row)
                if done % 5 == 0 or done == total:
                    elapsed = time.monotonic() - start
                    per = elapsed / done if done else 0.0
                    remaining = per * (total - done)
                    print(
                        f"[{cfg.benchmark}] {done}/{total} rows "
                        f"({elapsed:.1f}s elapsed, ~{remaining:.1f}s left)",
                        flush=True,
                    )

    write_rows_jsonl(rows, out_dir / "rows.jsonl")
    metrics = compute_metrics(rows)
    write_metrics_csv(metrics, out_dir / "metrics.csv")
    summary = {
        "benchmark": cfg.benchmark,
        "max_items": cfg.max_items,
        "seed": cfg.seed,
        "methods": list(cfg.methods),
        "budgets_scaled": list(cfg.budgets_scaled or ()),
        "rows": len(rows),
        "metrics": [m.to_row() for m in metrics],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return rows, out_dir


async def smoke_run(
    cfg: BenchmarkConfig, *, gold: bool = False
) -> tuple[list[RunRow], Path]:
    """Offline deterministic run used by tests / CI (no network)."""
    if gold:
        items = _load_items(cfg)
        responses = {
            build_task_prompt(cfg.benchmark, item): gold_response_for(cfg.benchmark, item)
            for item in items
        }
        llm: LLMClient = GoldAnswerLLM(responses)
    else:
        llm = MockLLM()
    return await run_benchmark(cfg, llm)
