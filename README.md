# BAMAS — Budget-Aware Multi-Agent System

Paper-faithful rebuild of Yang et al., *BAMAS: Structuring Budget-Aware Multi-Agent Systems* (AAAI-26).

**Status:** core rebuild complete through Phases 0–7; Phase 6 benchmark framework
built and offline-validated (loaders/scorers/metrics/Naive-CostAware baselines/
runner/RQ tables). Live benchmark runs on a paid/higher-quota provider are still
pending, so no real-benchmark accuracy/cost reproduction claims are made (see
`docs/reproduction-report.md`).

## Quickstart

```bat
python -m pip install -e ".[dev]"
pytest -q
bamas estimate "Write a Python function that reverses a string." --budget 10
bamas run "Write a Python function that reverses a string." --budget 10 --mock --topology linear
bamas report
```

Live runs use an OpenAI-compatible endpoint (`OPENAI_API_KEY`, optional
`OPENAI_BASE_URL`, `BAMAS_MODEL_MAP`); see `docs/cli.md`.

Phase 6 benchmark framework (GSM8K/MBPP/MATH loaders, scorers, metrics,
Naive-CostAware baselines, runner, RQ tables):
```bat
python -m benchmarks.download            # fetch datasets (Hugging Face API)
python -m benchmarks.run --benchmark gsm8k --max-items 20 --mock
python -m benchmarks.run --benchmark gsm8k --max-items 20 --gold
python -m benchmarks.run --benchmark gsm8k --max-items 20 --live
```
See `docs/reproduction-report.md` for paper tables, status, and honest limits.

## What is implemented (Phases 0–5 + 7)
- ILP-ready cost model (paper Eq.1/Eq.7) — `src/bamas/cost.py`
- Dated Chatbot Arena tiering (paper P1) — `src/bamas/arena.py`
- Budget tracker with 4 bands, delta-only accounting, parallel caps — `src/bamas/budget.py`
- Models behind a protocol; tests run fully offline — `src/bamas/llm.py`
- ILP provisioning with floor-safe Eq.2 weights — `src/bamas/ilp.py`
- Four paper topologies (`linear`, `star`, `feedback`, `planner_driven`) with pure async engines — `src/bamas/topologies/`
- Budget-gated LangGraph wiring + mid-execution degradation orchestrator — `src/bamas/graphs.py`, `src/bamas/gates.py`, `src/bamas/projection.py`, `src/bamas/degrade.py`
- Degradation ladder (`planner_driven → feedback → star → linear`), exact 6-edge projection matrix, tier re-provisioning, 110% circuit breaker, wall clock, and audit trail — see `docs/budget-enforcement.md`
- Offline REINFORCE topology policy over the four paper arms (including `feedback`) with Eq.5 composite reward, sensitivity harness, synthetic/rollout datasets, held-out checkpoint selection, `log B` + band features, ablations, and `execute.run_task` policy chooser — `src/bamas/rl/`, `docs/offline-rl.md`
- Phase 7 usability layer:
  - `bamas estimate` dry-run (topology/tiers/allocation cost/headroom/risk), `bamas run` (execution + trace + audit id, `--mock` offline, `--stream-events` NDJSON), `bamas report` (latest/selected run cost/degradations/events) — `src/bamas/cli.py`, `docs/cli.md`
  - SQLite audit persistence by default (`runs` + ordered `audit_events`, live writes, failed-run status), optional Postgres via `DATABASE_URL` + `bamas[postgres]` — `src/bamas/audit.py`, `src/bamas/runtime.py`
  - Stdlib OpenAI-compatible `/chat/completions` client with model alias mapping and deterministic offline `MockLLM` — `src/bamas/llm.py`
  - Optional FastAPI wrapper (`POST /execute`, `GET /audit/{id}`, `GET /health`) behind `bamas[server]`; **no auth in OSS mode**, unverified JWT passthrough warning at startup — `src/bamas/api.py`
- Phase 6 benchmark reproduction: framework built + offline smoke-validated
  (`benchmarks/`: GSM8K/MBPP/MATH loaders, scorers, metrics, Naive-CostAware
  L1–L5 baselines, runner, RQ tables; `python -m benchmarks.download` /
  `python -m benchmarks.run`). Live benchmark runs (real accuracy/cost/OOB)
  still pending a paid/higher-quota provider; SOTA baselines cited from the
  paper per plan decision (no `--run-sota-baselines`).
- CI: lint → type → pytest (no keys needed)

## Recording & reliability
- `RunResult` carries `final_topology`, `degradations`, and `audit_events` alongside the original fields (`task`, `topology`, `status`, `final_answer`, `steps`, `total_cost_usd`, `total_tokens`).
- Degradation is crash-safe: gates use LangGraph `interrupt()` and a shared checkpointer; the orchestrator projects non-annotated artifacts, recompiles, and resumes with `ainvoke(None)`.
- Budget gates enforce: ≥80% fast path to `linear`, ≥95% budget-exhausted stop, 70–80% one-time tier re-provisioning, judge affordability skip, and ≥110% circuit breaker with best-effort finalize.
- With `topology=` omitted, `execute.run_task` selects one of the four paper topologies from `artifacts/policy.json` (or trains/saves the default synthetic policy if missing); an explicit `topology=` overrides it. See `docs/offline-rl.md`.
- Phase 4 audit events are collected in a per-run ring buffer (`AuditLog`); Phase 7 persists every event and run summary to SQLite (or optional Postgres) via `bamas run`/the API, with `bamas report` reprinting the cost/degradation trace. See `docs/cli.md`.

## Why `math.floor` matters
The paper's "lexicographic optimality" guarantee lives and dies by Eq.2:
\[ Wᵢ = 1 + Σ_{j>i} Wⱼ · ⌊B / cⱼ⌋ \]
`⌊B / cⱼ⌋` is the **maximum number of times your entire budget could pay for tier-j**. It is used to bound *any* affordable bundle of weaker LLMs. A float division (`B / c`) would return fractions — quietly breaking that bound, which is exactly what v1 got wrong (`core/ilp_solver.py` was missing `floor()`), making its ILP allocation inert and unguided.

Because the recursion is built from whole-number capacities, the guarantee is precise for integer budgets:

- any single higher-tier LLM strictly outweighs any budget-feasible package of lower-tier LLMs;
- no bundle of weaker models can ever be chosen over a higher one when it fits in `B`.

We treat it as a *computational contract*, not a suggestion:

- `_floor_div()` uses `math.floor` on the division result (not float truncation);
- a **property test** checks, across a fixed matrix of representative costs and budgets, that `Wᵢ > Σⱼ>i Wⱼ · floor(B / cⱼ)`;
- the same math is embedded in `tier_weights()` and exercised by `tests/test_ilp.py::test_higher_tier_beats_any_lower_bundle`.

In short: one `math.floor` is what makes "best model wins" provable instead of approximate. Remove or change it, and the ILP's guarantee collapses — and with it, BAMAS's claim to principled budget trade-offs.

See `plan.md` for the full phased plan, `docs/budget-enforcement.md` for gates/degradation rules, `docs/offline-rl.md` for the Phase 5 reward/policy/training/ablations contract, `docs/cli.md` for CLI/API/audit/provider usage and security notes, and `bamas_report/BAMAS-deep-dive-report.md` for the paper deep-dive.

## Honest limits

- Budget enforcement is best-effort/soft: costs are token-based estimates from
  realized/returned token counts; overshoot triggers the 110% circuit breaker and
  degradation, and the paper's ≤3% OOB result has not been reproduced (Phase 6
  skipped).
- The runtime price table is a dated snapshot (`2026-03`); update it before
  relying on dollar amounts with a live provider.
- The default RL policy is trained on the synthetic sanity corpus, not on real
  benchmark trajectories; explicit `topology=` is safer for production work.
- The OSS HTTP wrapper has no authentication; see `docs/cli.md` §5.
