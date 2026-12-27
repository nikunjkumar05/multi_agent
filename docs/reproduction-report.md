# BAMAS Benchmark Reproduction Report (Phase 6)

Status: **framework + offline smoke runs complete; live benchmark runs pending**
a paid/large-quota provider. Paper numbers are cited verbatim from the AAAI-26
paper (via `bamas_report/BAMAS-deep-dive-report.md`); ours are produced by
`benchmarks/` and are honest about what has and has not been executed.

## 1. What this phase implements (plan §Phase 6)

- Loaders for **GSM8K** (1,319 test), **MBPP** (500 test), **MATH**
  (stratified 1,000/1,000 by level×type, frozen seed) — `benchmarks/loaders.py`.
- Scorers per benchmark — `benchmarks/scorers.py`:
  - GSM8K: final numeric answer after `####`.
  - MBPP: executes the item's unit-test list in a restricted subprocess.
  - MATH: `\boxed{...}` extraction with LaTeX/Fraction-normalized equivalence.
- Metrics (paper Eq.7 ×10^6 units, OOB counts, mean/max spend) —
  `benchmarks/metrics.py`.
- ChoicesNaive-CostAware L1–L5** baselines (i+1 identical agents, static
  linear, no ILP/topology selection) × {DeepSeek-V3, GPT-4.1 nano} —
  `benchmarks/naive_cost_aware.py`.
- Runner (mock/gold/live) + raw JSONL rows + metrics CSV + summary —
  `benchmarks/runner.py`.
- RQ1/RQ2/RQ3 tables — `benchmarks/rq.py`.
- Dataset download (Hugging Face datasets-server API, stdlib-only) —
  `python -m benchmarks.download`.

## 2. How to run

```bat
python -m benchmarks.download            REM fetch GSM8K/MBPP/MATH JSONL
python -m benchmarks.run --benchmark gsm8k --max-items 20 --mock
python -m benchmarks.run --benchmark math --max-items 20 --gold
python -m benchmarks.run --benchmark mbpp --max-items 10 --live   REM needs provider keys
```

Outputs land in `artifacts/benchmarks/<run>/` (`rows.jsonl`, `metrics.csv`,
`summary.json`) and RQ tables in `artifacts/benchmarks/rq/`.

## 3. Paper numbers (verbatim, for comparison)

### GSM8K (Table 1)
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | DeepSeek-V3 | 1425.3 | 95.4 |
| AutoGen | GPT-4.1 nano | 475.3 | 89.7 |
| MetaGPT | DeepSeek-V3 | 3235.4 | 93.5 |
| MetaGPT | GPT-4.1 nano | 1012.3 | 86.8 |
| ChatDev | DeepSeek-V3 | 2733.1 | 95.0 |
| ChatDev | GPT-4.1 nano | 800.5 | 90.1 |
| BAMAS | B=500 | 222.4 | 87.9 |
| BAMAS | B=875 | 421.6 | 92.4 |
| BAMAS | B=1,250 | 447.0 | 94.9 |
| BAMAS | B=1,625 | 542.9 | 95.3 |
| BAMAS | B=2,000 | 542.6 | 95.1 |

### MBPP (Table 1)
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | DeepSeek-V3 | 2661.3 | 80.8 |
| AutoGen | GPT-4.1 nano | 666.1 | 71.4 |
| MetaGPT | DeepSeek-V3 | 3735.1 | 82.2 |
| MetaGPT | GPT-4.1 nano | 1115.4 | 71.8 |
| ChatDev | DeepSeek-V3 | 3635.1 | 81.2 |
| ChatDev | GPT-4.1 nano | 1020.1 | 70.0 |
| BAMAS | B=500 | 153.7 | 73.8 |
| BAMAS | B=875 | 316.0 | 80.4 |
| BAMAS | B=1,250 | 529.2 | 82.6 |
| BAMAS | B=1,625 | 630.5 | 82.2 |
| BAMAS | B=2,000 | 811.0 | 82.2 |

### MATH (Table 2; baselines nano-only)
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | GPT-4.1 nano | 797.2 | 77.6 |
| MetaGPT | GPT-4.1 nano | 1380.0 | 67.1 |
| ChatDev | GPT-4.1 nano | 1338.7 | 75.5 |
| BAMAS | B=1,000 | 339.4 | 72.1 |
| BAMAS | B=2,000 | 646.0 | 81.2 |
| BAMAS | B=3,000 | 870.7 | 82.7 |

### Table 3 — OOB counts (paper)
| Budget | GSM8K | MBPP | MATH |
|---|---|---|---|
| 500 | 0/1,319 | 1/500 | – |
| 875 | 0/1,319 | 3/500 | – |
| 1,000 | – | – | 11/1,000 |
| 1,250 | 0/1,319 | 5/500 | – |
| 1,625 | 0/1,319 | 3/500 | – |
| 2,000 | 0/1,319 | 3/500 | 30/1,000 |
| 3,000 | – | – | 0/1,000 |

### Table 4 — Naive-CostAware (paper)
| Approach | Setting | GSM8K cost | GSM8K acc | MBPP cost | MBPP acc |
|---|---|---|---|---|---|
| Naive-CostAware | L1 & DS | 615.8 | 95.1 | 1037.1 | 80.8 |
| Naive-CostAware | L2 & DS | 1063.5 | 91.7 | 1379.1 | 81.6 |
| Naive-CostAware | L3 & DS | 1389.9 | 95.1 | 1770.1 | 79.8 |
| Naive-CostAware | L4 & DS | 1574.8 | 94.6 | 1919.3 | 79.2 |
| Naive-CostAware | L5 & DS | 1650.8 | 95.3 | 2106.7 | 78.6 |
| Naive-CostAware | L1 & GPT | 216.7 | 89.7 | 352.1 | 73.0 |
| Naive-CostAware | L2 & GPT | 557.0 | 89.4 | 662.4 | 72.2 |
| Naive-CostAware | L3 & GPT | 562.4 | 88.6 | 673.4 | 72.6 |
| Naive-CostAware | L4 & GPT | 564.7 | 89.4 | 677.9 | 73.6 |
| Naive-CostAware | L5 & GPT | 565.2 | 89.8 | 671.8 | 73.6 |

### Figure 3 / RQ3 — topology distributions (paper)
- GSM8K: Linear 40.1% · Feedback 40.1% · Star 19.8% (Planner-Driven 0%)
- MBPP: Linear 67.8% · Star 32.2% (Feedback/Planner-Driven 0%)
- MATH: Feedback 69.8% · Star 30.2% (Linear/Planner-Driven 0%)
- Planner-Driven is never selected anywhere in the paper.

## 4. Our results (honest status)

| Item | Status |
|---|---|
| Loaders + scorers + metrics + naive baselines + runner | Implemented, unit-tested |
| Offline smoke (MockLLM) — all 3 benchmarks | Passes; exercises full pipeline |
| Offline gold smoke (GSM8K/MATH correctness path) | Passes (100% on gold) |
| Live benchmark runs (real accuracy/cost/OOB) | **Not run yet** — needs long-lived provider quota |
| SOTA baselines (AutoGen/MetaGPT/ChatDev) | Cited from paper; `--run-sota-baselines` not implemented (per plan decision) |
| Plots (Figure 2/3 equivalents) | CSV tables generated; matplotlib plots optional |

Live-run caveats:
- Budget conversion: paper scaled budgets ×10^6 → USD via `BUDGET_UNIT_USD`
  (500 → $0.0005). Real dollar budgets on live providers will be different
  (e.g., ×100) but the topology/accuracy behavior transfers.
- Provider: Gemini free-tier (current `.env`) is rate-limited; use a paid or
  higher-quota endpoint for a full sweep (5 budgets × 3 benchmarks × ~10^3
  items ≈ 15k+ LLM runs).
- OOB counts are sensitive to token accounting; our `total_cost_usd` uses
  realized token usage from the provider response (fallback: char/4 estimate).

## 5. Reproduction deltas (to fill once live numbers exist)

| Benchmark | Paper acc | Ours | Delta | Note |
|---|---|---|---|---|
| GSM8K @ B=1,625 | 95.3 | TBD | TBD | |
| MBPP @ B=1,250 | 82.6 | TBD | TBD | |
| MATH @ B=2,000 | 81.2 | TBD | TBD | |
