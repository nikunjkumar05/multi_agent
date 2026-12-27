"""Phase 6 benchmark tests (loaders, scorers, metrics, naive, runner, RQ)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.loaders import (
    GSM8KItem,
    MATHItem,
    MBPPItem,
    budget_usd,
    load_gsm8k,
    load_math,
    load_mbpp,
    stratified_math_subset,
)
from benchmarks.metrics import RunRow, compute_metrics, load_rows_jsonl, write_rows_jsonl
from benchmarks.naive_cost_aware import naive_agents, run_naive
from benchmarks.runner import (
    BenchmarkConfig,
    GoldAnswerLLM,
    build_task_prompt,
    run_benchmark,
    smoke_run,
)
from benchmarks.scorers import (
    extract_gsm8k_answer,
    math_answers_equal,
    score_gsm8k,
    score_math,
    score_mbpp,
)

from bamas.llm import MockLLM

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def gsm8k_file(tmp_path: Path) -> Path:
    p = tmp_path / "gsm8k.jsonl"
    rows = [
        {"question": "What is 2+2?", "answer": "The answer is 4"},
        {"question": "What is 17*23?", "answer": "It is 391"},
        {"question": "What is 100/4?", "answer": "25"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


@pytest.fixture
def mbpp_file(tmp_path: Path) -> Path:
    p = tmp_path / "mbpp.jsonl"
    rows = [
        {
            "task_id": 1,
            "prompt": "def add(a, b):\n    \"\"\"Return a+b.\"\"\"",
            "test_setup_code": "",
            "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
            "challenge": False,
        }
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


@pytest.fixture
def math_file(tmp_path: Path) -> Path:
    p = tmp_path / "math.jsonl"
    rows = [
        {
            "problem": "Compute 1/2 + 1/3.",
            "level": "1",
            "type": "algebra",
            "solution": r"\frac{5}{6}",
        },
        {
            "problem": "Compute 2^3.",
            "level": "2",
            "type": "prealgebra",
            "solution": r"\boxed{8}",
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def test_load_gsm8k(gsm8k_file: Path) -> None:
    items = load_gsm8k(gsm8k_file)
    assert len(items) == 3
    assert items[0].gold_number == "4"
    assert items[1].gold_number == "391"
    assert items[2].gold_number == "25"


def test_load_mbpp(mbpp_file: Path) -> None:
    items = load_mbpp(mbpp_file)
    assert len(items) == 1
    assert items[0].task_id == 1
    assert len(items[0].test_list) == 2


def test_load_math(math_file: Path) -> None:
    items = load_math(math_file)
    assert len(items) == 2
    assert items[0].type == "algebra"
    # Invalid rows are skipped.
    bad = math_file.parent / "bad.jsonl"
    bad.write_text(
        json.dumps({"problem": "x", "level": "9", "type": "nope", "solution": "?"}),
        encoding="utf-8",
    )
    assert load_math(bad) == []


def test_loaders_respect_max_items(gsm8k_file: Path) -> None:
    assert len(load_gsm8k(gsm8k_file, max_items=2)) == 2
    assert len(load_gsm8k(gsm8k_file, max_items=10)) == 3


def test_stratified_math_subset(math_file: Path) -> None:
    items = load_math(math_file)
    subset = stratified_math_subset(items, target=2, seed=0)
    assert len(subset) == 2


def test_budget_usd() -> None:
    assert budget_usd("gsm8k", 500.0) == pytest.approx(0.0005)
    assert budget_usd("math", 2000.0) == pytest.approx(0.002)
    with pytest.raises(ValueError):
        budget_usd("nope", 1.0)


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------


def test_gsm8k_extract_and_score() -> None:
    assert extract_gsm8k_answer("The answer is 42") == "42"
    assert extract_gsm8k_answer("... #### 1,234") == "1234"
    assert extract_gsm8k_answer("no numbers here") is None

    item = GSM8KItem(question="q", answer="foo #### 17")
    assert score_gsm8k("answer: 17", item)
    assert not score_gsm8k("answer: 18", item)
    assert not score_gsm8k("I don't know", item)


def test_mbpp_scoring() -> None:
    item = MBPPItem(
        task_id=1,
        prompt="def add(a,b):\n    pass",
        test_setup_code="",
        test_list=("assert add(1,2) == 3", "assert add(0,0) == 0"),
    )
    good = "def add(a, b):\n    return a + b"
    assert score_mbpp(good, item)
    bad = "def add(a, b):\n    return a * b"
    assert not score_mbpp(bad, item)
    # Fenced code block is extracted.
    fenced = f"```python\n{good}\n```"
    assert score_mbpp(fenced, item)


def test_math_scoring() -> None:
    item = MATHItem(problem="p", level="1", type="algebra", solution=r"\boxed{\frac{5}{6}}")
    assert math_answers_equal(r"\frac{5}{6}", r"\frac{5}{6}")
    assert math_answers_equal("0.5", r"\frac{1}{2}")
    assert not math_answers_equal("1", "2")
    assert score_math(r"Using algebra ... \boxed{\frac{5}{6}}", item)
    assert not score_math(r"\boxed{1}", item)


# ---------------------------------------------------------------------------
# Naive-CostAware baseline
# ---------------------------------------------------------------------------


def test_naive_agents_count_and_model() -> None:
    agents = naive_agents("deepseek-v3", 1)
    assert len(agents) == 2  # level+1
    assert all(a.model == "deepseek-v3" for a in agents)
    assert all(a.role == "executor" for a in agents)
    assert len(naive_agents("gpt-4.1-nano", 5)) == 6
    with pytest.raises(ValueError):
        naive_agents("deepseek-v3", 0)


def test_run_naive_offline() -> None:

    llm = MockLLM(tokens_in=50, tokens_out=30)
    result = None

    async def go() -> None:
        nonlocal result
        result = await run_naive(
            "Write a function that reverses a string.",
            "deepseek-v3",
            1,
            0.001,
            llm,
            max_tokens=64,
            max_rounds=1,
        )

    import asyncio

    asyncio.run(go())
    assert result is not None
    assert result.topology == "linear"
    assert result.total_tokens > 0
    assert result.total_cost_usd > 0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def test_runner_smoke_mock_offline(gsm8k_file: Path, tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        benchmark="gsm8k",
        max_items=2,
        seed=0,
        budgets_scaled=(500.0,),
        methods=("bamas", "naive-l1-dsv3"),
        data_dir=tmp_path,
        out_dir=tmp_path / "bench",
    )
    rows, out_dir = None, None

    async def go() -> None:
        nonlocal rows, out_dir
        # Use the tiny fixture by pointing loaders at it directly.
        rows, out_dir = await run_benchmark(cfg, MockLLM())

    import asyncio

    asyncio.run(go())
    assert rows is not None and out_dir is not None
    assert len(rows) == 4  # 2 items × 2 methods
    assert all(r.benchmark == "gsm8k" for r in rows)
    assert all(r.method in ("bamas", "naive-l1-dsv3") for r in rows)
    assert (out_dir / "rows.jsonl").exists()
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "summary.json").exists()


def test_runner_gold_reaches_100pct(gsm8k_file: Path, tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        benchmark="gsm8k",
        max_items=3,
        seed=0,
        budgets_scaled=(1000.0,),
        methods=("bamas",),
        data_dir=tmp_path,
        out_dir=tmp_path / "gold",
    )
    rows, _ = None, None

    async def go() -> None:
        nonlocal rows, _
        rows, _ = await smoke_run(cfg, gold=True)

    import asyncio

    asyncio.run(go())
    assert rows is not None
    assert len(rows) == 3
    assert all(r.correct for r in rows)


def test_runner_records_error_rows(tmp_path: Path) -> None:
    class BoomLLM:
        async def acall(self, *, model, messages, max_tokens=512):
            from bamas.llm import LLMRequestError

            raise LLMRequestError("boom")

    (tmp_path / "gsm8k.jsonl").write_text(
        json.dumps({"question": "What is 2+2?", "answer": "The answer is 4"}),
        encoding="utf-8",
    )
    cfg = BenchmarkConfig(
        benchmark="gsm8k",
        max_items=1,
        seed=0,
        budgets_scaled=(5000.0,),  # roomy budget so the LLM call actually runs
        methods=("bamas",),
        data_dir=tmp_path,
        out_dir=tmp_path / "boom",
    )
    rows, _ = None, None

    async def go() -> None:
        nonlocal rows, _
        rows, _ = await run_benchmark(cfg, BoomLLM())  # type: ignore[arg-type]

    import asyncio

    asyncio.run(go())
    assert rows is not None and len(rows) == 1
    assert rows[0].status.startswith("error:")


def test_gold_answer_llm_response_matching() -> None:
    llm = GoldAnswerLLM({"Solve: 1+1": "The answer is 2."})

    async def go() -> None:
        out = await llm.acall(model="m", messages=[{"content": "Solve: 1+1"}])
        assert out.text == "The answer is 2."

    import asyncio

    asyncio.run(go())


def test_build_task_prompt_shapes() -> None:
    g = build_task_prompt("gsm8k", GSM8KItem(question="Q?", answer="#### 4"))
    assert "Q?" in g
    m = build_task_prompt("math", MATHItem(problem="P", level="1", type="a", solution="s"))
    assert "P" in m and r"\boxed" in m
    b = build_task_prompt("mbpp", MBPPItem(1, "def f(): ...", "", ("assert f()",)))
    assert "def f()" in b
    with pytest.raises(ValueError):
        build_task_prompt("nope", "x")


# ---------------------------------------------------------------------------
# Metrics + RQ
# ---------------------------------------------------------------------------


def test_metrics_roundtrip(tmp_path: Path) -> None:
    rows = [
        RunRow(
            benchmark="gsm8k",
            method="bamas",
            topology="linear",
            budget_scaled=500.0,
            budget_usd=0.0005,
            task_index=i,
            task_text=f"task {i}",
            status="completed",
            final_answer="",
            correct=(i == 0),
            total_cost_usd=0.0004,
            total_tokens=100,
        )
        for i in range(4)
    ]
    rows[0].total_cost_usd = 0.0006  # one OOB row
    path = write_rows_jsonl(rows, tmp_path / "rows.jsonl")
    loaded = load_rows_jsonl(path)
    assert len(loaded) == 4
    assert loaded[0].oob

    metrics = compute_metrics(loaded)
    assert len(metrics) == 1
    m = metrics[0]
    assert m.n == 4
    assert m.n_oob == 1
    assert m.accuracy == pytest.approx(25.0)
    assert m.avg_cost_scaled == pytest.approx(0.00045 * 1e6)


def test_rq_reports_generate(tmp_path: Path, gsm8k_file: Path) -> None:
    from benchmarks.rq import generate_rq_reports

    rows = [
        RunRow(
            benchmark="gsm8k",
            method="bamas",
            topology="linear",
            budget_scaled=b,
            budget_usd=b * 1e-6,
            task_index=i,
            task_text=f"task {i}",
            status="completed",
            final_answer="",
            correct=True,
            total_cost_usd=0.0003,
            total_tokens=80,
        )
        for b in (500.0, 1000.0)
        for i in range(2)
    ]
    report = generate_rq_reports(rows, tmp_path / "rq")
    assert report.rq1_csv.exists()
    assert report.rq2_csv.exists()
    assert report.rq3_csv.exists()
    assert report.summary_json.exists()
