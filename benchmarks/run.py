"""Phase 6 benchmark runner CLI entry.

Usage:
    python -m benchmarks.run --benchmark gsm8k --max-items 20 --mock
    python -m benchmarks.run --benchmark math --max-items 20 --gold
    python -m benchmarks.run --benchmark mbpp --max-items 10 --live

Modes:
  --mock  deterministic MockLLM (offline plumbing smoke)
  --gold  offline GoldAnswerLLM (validates correct-path scoring)
  --live  OpenAI-compatible provider from env (.env / BAMAS_MODEL_MAP)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .runner import BenchmarkConfig, run_benchmark, smoke_run

METHOD_CHOICES = (
    "bamas",
    "bamas-linear",
    "bamas-star",
    "bamas-feedback",
    "bamas-planner_driven",
    "naive-l1-dsv3",
    "naive-l2-dsv3",
    "naive-l3-dsv3",
    "naive-l4-dsv3",
    "naive-l5-dsv3",
    "naive-l1-gpt",
    "naive-l2-gpt",
    "naive-l3-gpt",
    "naive-l4-gpt",
    "naive-l5-gpt",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("gsm8k", "mbpp", "math"), required=True)
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budgets", type=float, nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=("bamas",), choices=METHOD_CHOICES)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-rounds", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="MockLLM (offline)")
    mode.add_argument("--gold", action="store_true", help="GoldAnswerLLM (offline)")
    mode.add_argument("--live", action="store_true", help="provider from env (.env)")
    parser.add_argument("--out-dir", type=str, default="artifacts/benchmarks")
    parser.add_argument("--policy-path", type=str, default=None)
    return parser


async def _amain(args: argparse.Namespace) -> int:
    cfg = BenchmarkConfig(
        benchmark=args.benchmark,
        max_items=args.max_items,
        seed=args.seed,
        budgets_scaled=tuple(args.budgets) if args.budgets else None,
        methods=tuple(args.methods),
        max_tokens=args.max_tokens,
        max_rounds=args.max_rounds,
        policy_path=args.policy_path,
        out_dir=Path(args.out_dir) / args.benchmark,
    )
    if args.gold:
        rows, out_dir = await smoke_run(cfg, gold=True)
    elif args.mock:
        rows, out_dir = await smoke_run(cfg, gold=False)
    elif args.live:
        from bamas.llm import OpenAICompatibleClient

        llm = OpenAICompatibleClient.from_env()
        rows, out_dir = await run_benchmark(cfg, llm)
    else:
        print("choose one of --mock / --gold / --live", file=sys.stderr)
        return 2

    print(f"rows written: {len(rows)} -> {out_dir}")
    summary = out_dir / "summary.json"
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        for row in data.get("metrics", []):
            print(
                f"  {row[0]} {row[1]} B={row[2]:.0f}: n={row[3]} "
                f"acc={row[4]}% avg_cost={row[5]} oob={row[8]}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_amain(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
