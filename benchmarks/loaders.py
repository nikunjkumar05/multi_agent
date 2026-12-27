"""Dataset loaders for Phase 6 benchmarks (GSM8K / MBPP / MATH).

Uses only the standard library. Data is fetched from the Hugging Face
datasets-server API into JSONL files under ``artifacts/benchmarks/data/``
(e.g. ``benchmarks download``), then loaded from disk by these loaders.

File formats (JSONL):
  gsm8k.jsonl   {"question": str, "answer": str}            # gold has "#### <n>"
  mbpp.jsonl     {"task_id": int, "prompt": str, "test_setup_code": str,
                   "test_list": [str], "challenge": bool}
  math.jsonl     {"problem": str, "level": str, "type": str,
                   "solution": str}                          # gold in \boxed{...}
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import BENCHMARK_BUDGETS, BUDGET_UNIT_USD, MATH_LEVELS, MATH_TYPES

DEFAULT_DATA_DIR = Path("artifacts/benchmarks/data")

_HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
_PAGE_SIZE = 100


# ---------------------------------------------------------------------------
# Dataclass records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GSM8KItem:
    question: str
    answer: str  # gold answer, e.g. "The answer is 42"

    @property
    def gold_number(self) -> str:
        """The numeric answer after the final ``####`` marker (or last number)."""
        marker = "####"
        tail = self.answer.split(marker, 1)[-1] if marker in self.answer else self.answer
        match = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)
        return match.group(0) if match else tail.strip()


@dataclass(frozen=True)
class MBPPItem:
    task_id: int
    prompt: str  # function stub + docstring, ready to be completed
    test_setup_code: str
    test_list: tuple[str, ...]
    challenge: bool = False


@dataclass(frozen=True)
class MATHItem:
    problem: str
    level: str
    type: str
    solution: str


@dataclass(frozen=True)
class BenchmarkSplit:
    name: str
    items: tuple[Any, ...]


# ---------------------------------------------------------------------------
# Download helpers (datasets-server rows API)
# ---------------------------------------------------------------------------


def download_hf_rows(
    dataset: str,
    split: str,
    out_path: Path,
    *,
    config: str | None = None,
    max_rows: int | None = None,
    page_size: int = _PAGE_SIZE,
) -> int:
    """Fetch rows from the Hugging Face datasets-server and save as JSONL.

    Returns the number of rows written.  Uses only urllib; one request per
    page of ``page_size`` rows.
    """
    params: dict[str, str | int] = {
        "dataset": dataset,
        "split": split,
        "offset": 0,
        "length": page_size,
    }
    if config is not None:
        params["config"] = config

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        while True:
            if max_rows is not None and written >= max_rows:
                break
            url = _HF_ROWS_API + "?" + urllib.parse.urlencode(params)
            with urllib.request.urlopen(url, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rows = payload.get("rows")
            if not isinstance(rows, list) or not rows:
                break
            for entry in rows:
                if max_rows is not None and written >= max_rows:
                    break
                row = entry.get("row") if isinstance(entry, dict) else None
                if isinstance(row, dict):
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                    written += 1
            if len(rows) < page_size:
                break
            params["offset"] = int(params["offset"]) + len(rows)
    return written


def download_gsm8k(data_dir: Path = DEFAULT_DATA_DIR, *, max_rows: int | None = None) -> None:
    download_hf_rows(
        "openai/gsm8k",
        "train",
        data_dir / "gsm8k.jsonl",
        config="main",
        max_rows=max_rows,
    )


def download_mbpp(data_dir: Path = DEFAULT_DATA_DIR, *, max_rows: int | None = None) -> None:
    download_hf_rows(
        "google-research-datasets/mbpp",
        "train",
        data_dir / "mbpp.jsonl",
        max_rows=max_rows,
    )


def download_math(data_dir: Path = DEFAULT_DATA_DIR, *, max_rows: int | None = None) -> None:
    download_hf_rows(
        "hendrycks/competition_math",
        "train",
        data_dir / "math.jsonl",
        max_rows=max_rows,
    )


# ---------------------------------------------------------------------------
# Loaders (from local JSONL)
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python -m benchmarks.download` (or place "
            "the JSONL dataset files there first)"
        )
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_gsm8k(
    path: Path | None = None, *, max_items: int | None = None, seed: int = 0
) -> list[GSM8KItem]:
    p = path or (DEFAULT_DATA_DIR / "gsm8k.jsonl")
    items = [
        GSM8KItem(question=str(row["question"]), answer=str(row["answer"]))
        for row in _read_jsonl(p)
    ]
    return _sample(items, max_items, seed)


def load_mbpp(
    path: Path | None = None, *, max_items: int | None = None, seed: int = 0
) -> list[MBPPItem]:
    p = path or (DEFAULT_DATA_DIR / "mbpp.jsonl")
    items: list[MBPPItem] = []
    for row in _read_jsonl(p):
        tests = row.get("test_list")
        if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
            continue
        items.append(
            MBPPItem(
                task_id=int(row.get("task_id", len(items))),
                prompt=str(row.get("prompt", "")),
                test_setup_code=str(row.get("test_setup_code", "")),
                test_list=tuple(tests),
                challenge=bool(row.get("challenge", False)),
            )
        )
    return _sample(items, max_items, seed)


def load_math(
    path: Path | None = None, *, max_items: int | None = None, seed: int = 0
) -> list[MATHItem]:
    p = path or (DEFAULT_DATA_DIR / "math.jsonl")
    items: list[MATHItem] = []
    for row in _read_jsonl(p):
        level = str(row.get("level", "")).strip()
        mtype = str(row.get("type", "")).strip()
        if level not in MATH_LEVELS or mtype not in MATH_TYPES:
            continue
        items.append(
            MATHItem(
                problem=str(row.get("problem", "")),
                level=level,
                type=mtype,
                solution=str(row.get("solution", "")),
            )
        )
    return _sample(items, max_items, seed)


def _sample(items: list[Any], max_items: int | None, seed: int) -> list[Any]:
    if max_items is None or max_items >= len(items):
        return items
    import random

    rng = random.Random(seed)
    return rng.sample(items, max_items)


def stratified_math_subset(
    items: list[MATHItem], *, target: int = 1000, seed: int = 0
) -> list[MATHItem]:
    """Stratified MATH subset by level×type (paper P12: 1,000/1,000)."""
    import random

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[MATHItem]] = {}
    for item in items:
        buckets.setdefault((item.level, item.type), []).append(item)
    total = len(items)
    out: list[MATHItem] = []
    remaining = target
    for key in sorted(buckets):
        if remaining <= 0:
            break
        bucket = buckets[key]
        share = max(1, round(len(bucket) / total * target))
        take = min(remaining, share, len(bucket))
        out.extend(rng.sample(bucket, take))
        remaining -= take
    return out


def budget_usd(benchmark: str, scaled_budget: float) -> float:
    """Convert a paper scaled budget (×10^6 units) to USD."""
    if benchmark not in BENCHMARK_BUDGETS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    return scaled_budget * BUDGET_UNIT_USD
