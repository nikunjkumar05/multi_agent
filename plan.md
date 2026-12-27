# BAMAS Rebuild Plan — Paper-Faithful Core + Mid-Execution Degradation

> **Status:** Blueprint for a from-scratch rebuild. Old code at the repo root stays untouched until
> Phase 0 creates the new skeleton; `archive/` remains read-only reference.
> **Decisions baked in (2026-11-04):** hybrid core-first scope · paper-faithful core ·
> paper topology library (Linear / Star / Feedback / Planner-Driven) with extensions optional ·
> `plan.md` at repo root.
> **Companion docs:** `bamas_report/BAMAS-deep-dive-report.md` (paper deep-dive) ·
> `archive/v1-docs/PROJECT_BRIEF.md` / `archive/v1-docs/Implementation.md` (v1 history, bugs, lessons; moved to `archive/v1-docs/` during Phase 9 housekeeping).

---

## 0. Goals & Non-Goals

### Goals
1. **Reproduce what the PDF specifies** (Yang et al., AAAI-26, pp. 29802–29810): ILP-based LLM
   provisioning under a hard budget, offline-RL topology selection, instantiation & execution.
2. **Carry forward the v1 novelty:** *mid-execution degradation* — when the budget burns during a
   run, the system collapses to a cheaper topology **without losing progress** (state projection),
   enforced by budget gates at synchronization barriers + a circuit breaker.
3. **Engineering hygiene v1 lacked:** reproducible env, no live-LLM tests, green CI, honest README,
   no loop-bound singletons, hard budget enforcement that actually caps spend.
4. **Measurable paper fidelity:** re-run the paper's benchmarks; publish a reproduction report with
   deltas vs the paper's numbers.

### Non-Goals (explicitly out of scope)
- SaaS/billing/multi-tenant/commercialization (v1 roadmap Phases 3–4) — out.
- Dashboard/Next.js frontend — out (events API only, consumed by any client).
- Claiming dollar-cost guarantees — BAMAS reports *estimated* cost; hard enforcement is best-effort
  (see §9 Risks).

---

## 1. Scope: What "Done" Means (traceability matrix)

### 1A. PDF (paper) requirements → phases
| # | Paper requirement (page) | Phase |
|---|---|---|
| P1 | Tiered LLM ranking via LMSys Chatbot Arena snapshot as performance proxy (p.2) | 1, 2 |
| P2 | Cost model `cᵢ = T_in·P_in + T_out·P_out`; T_in=500; T_out = max(output len) over 50 sampled train instances (p.2) | 1 |
| P3 | Recursive tier weights `W_L=1`, `Wᵢ = 1 + Σ_{j>i} W_j·⌊B/c_j⌋` (Eq.2) | 2 |
| P4 | ILP: max Σ Wᵢxᵢⱼ s.t. Σ cᵢxᵢⱼ ≤ B, Σ xᵢⱼ ≥ 2; multiple instances allowed (Eq.3) | 2 |
| P5 | Lexicographic-optimality guarantee (any higher-tier LLM > any affordable lower-tier bundle) | 2 (property tests) |
| P6 | Topology policy `π_θ(t|T,B)`; action space = {Linear, Star, Feedback, Planner-Driven} (p.3) | 3, 5 |
| P7 | Offline REINFORCE, one-shot decision, **no importance sampling**; entropy regularization `β·H` (Eq.6) | 5 |
| P8 | Composite reward `w_perf·R_perf + w_cost·R_cost`; sparse binary R_perf; R_cost = −C_overflow if over budget, else success-only savings bonus `g·(1−C_actual/B)` (Eq.5) | 5 |
| P9 | Model selection = θ* with highest avg composite reward on offline dataset D | 5 |
| P10 | Topology-specific role assignment by ILP weight: Feedback → critics = highest-weight; Planner-Driven → highest = planner, 2nd = critics; rest executors (p.4) | 3 |
| P11 | Execution engines: template scheduler (Linear/Star); generate–critique–revise loop w/ critic audit-only + **execution-time budget cap** (Feedback); dynamic planner orchestration (p.4) | 3 |
| P12 | Benchmarks: GSM8K (1,000 train / 1,319 test), MBPP (374/500), MATH (stratified 1,000/1,000) (p.4–5) | 6 |
| P13 | Baselines: AutoGen, MetaGPT, ChatDev (×{DS-V3, GPT-4.1 nano}; MATH nano-only) + Naive-CostAware L1–L5 (i+1 identical agents, static linear, no ILP/topology selection) (p.5) | 6 |
| P14 | Metrics: Accuracy %, Avg Cost (×10⁶ scaled), OOB task counts per budget; budgets 500/875/1250/**1625**/2000 (GSM8K/MBPP), 1000/2000/3000 (MATH); paper prints "1,650" once — **use 1,625** (p.5–6) | 6 |
| P15 | RQs 1–3 answered with figures/tables equivalent to Fig.2/Fig.3 | 6, 9 |
| P16 | Public code+data release | 9 |

### 1B. v1 novelty (mid-execution degradation) → phases
| # | Mechanism (from `archive/`) | Phase |
|---|---|---|
| N1 | **Budget gates at synchronization barriers** (post-planner, post-executor, post-critic/judge, post-dispatcher) via `interrupt()`; gate reasons mapped to actions (skip_judge → early finalize; emergency → force-linear) | 4 |
| N2 | **Orchestrator degradation loop** — max 5 degradations, cycle detection, 300 s wall clock, stop at ≥95% spent, fast-path collapse to cheapest topology at ≥80%, **circuit breaker at 110%** hard stop | 4 |
| N3 | **Degradation ladder for paper topologies:** `planner-driven → feedback → star → linear` (v1 ladder was ensemble→fanout→supervisor→pipeline→single; ladder must be cost- and quality-ordered and unit-tested) | 4 |
| N4 | **State projection** between topologies (v1: 15 edges; paper-4 set ⇒ 6 directed edges) carrying accepted artifacts (plan, intermediate outputs, critique history) — **no progress lost** | 4 |
| N5 | **BudgetTracker with 4 bands** (HEALTHY <70% · TIER_DOWNGRADE 70–90% · STRUCTURAL_DEGRADE 90–100% · CRITICAL >100%), live-synced by gates | 1, 4 |
| N6 | **Pre-LLM checks** (skip node when budget exhausted; planner returns 0-cost single-step fallback) | 4 |
| N7 | **Delta-only cost accounting** (v1 bug: reducer double-counted `prev+delta`; nodes must return local delta; parallel branches aggregate deltas) | 3 |
| N8 | **Parallel-cap allocation** (v1 ensemble race fix; applies to Star: dispatcher pre-allocates per-branch caps; global 80% threshold) | 3 |
| N9 | **Audit + events** for every gate/degradation (from/to topology, reason, tokens, $); in-memory ring buffer + SQLite default; Redis/WebSocket optional | 4, 7 |
| N10 | **E2E degradation test** with mocked LLMs: budget forced to burn mid-run ⇒ system degrades, preserves artifacts, respects 110% hard stop | 4 |

### 1C. v1 lessons (failure modes NOT to repeat)
| v1 problem | Rebuild rule |
|---|---|
| `floor()` missing in ILP (`ilp_solver.py:78`) → lexicographic guarantee broken | Property test: for all feasible bundles, single higher-tier LLM weight > bundle (Phase 2) |
| ILP inert — all tiers ≈ $0.003 → always full allocation | Use realistic, versioned price table; sensitivity test shows selection actually changes across B (Phase 2) |
| `budget_band` accepted but ignored in RL | Policy input includes (task features, B, band); test that band flips selected topology at fixed task (Phase 5) |
| `feedback` missing from RL arms | All 4 paper topologies are arms; unit test arm coverage (Phase 5) |
| Loop-bound singletons (`_redis_client`, `_db`, …) → order-dependent hangs | No module-global cached clients; `get_*()` accessors; `tests/conftest.py` resets per test (Phase 0) |
| Integration tests hit real Mistral (wrong patch target) | All LLM calls behind `LLMClient` protocol; tests inject scripted mocks; CI has no keys (Phase 0) |
| CI: 33 fails / 0 successes; hangs | `--timeout=60`, `timeout-minutes` in CI, lint→type→unit→integration gates; deploy only on tag (Phase 0/9) |
| README/docs drift ("5 topologies", missing files) | Docs generated/checked in CI; claims ↔ tests cross-check (Phase 9) |
| RL = online Thompson, paper = offline REINFORCE (undocumented divergence) | Paper-faithful implementation; any divergence logged in `docs/paper-fidelity.md` with rationale (all phases) |

---

## 2. Target Architecture & Repo Layout

```
multi_agent/
├── plan.md                      # this file
├── pyproject.toml               # uv/pip, src layout, ruff+mypy+pytest config
├── src/bamas/
│   ├── config.py                # pydantic-settings; single source of truth
│   ├── models.py                # pydantic schemas: Task, Budget, Tier, Decision, AuditEvent
│   ├── arena.py                 # cached Chatbot Arena snapshot (dated) + tiering
│   ├── cost.py                  # cost model Eq.1; token estimation; price table (versioned)
│   ├── ilp.py                   # Eq.2–3; scipy.optimize.milp; floor()-safe weights
│   ├── budget.py                # BudgetTracker, 4 bands, delta accounting, parallel caps
│   ├── topologies/              # linear.py, star.py, feedback.py, planner_driven.py
│   ├── engines/                 # scheduler.py (Linear/Star), critique_loop.py (Feedback), planner_loop.py
│   ├── degrade.py               # ladder, orchestrator loop, cycle detection, circuit breaker
│   ├── projection.py            # 6-edge state projection matrix + fallback to linear
│   ├── gates.py                 # budget gates (interrupt), band sync, pre-LLM checks
│   ├── rl/policy.py             # π_θ(t|T,B); REINFORCE + entropy reg (Eq.6); checkpoint I/O
│   ├── rl/reward.py             # composite reward (Eq.5); success-only savings bonus
│   ├── rl/dataset.py            # offline trajectory collection (scripted rollouts + logged runs)
│   ├── instantiate.py           # role assignment by ILP weight (critics/planner rules, p.4)
│   ├── execute.py               # run_task(): optimize → compile → gated execution → finalize
│   ├── audit.py                 # in-memory ring + SQLite; event schema (N9)
│   ├── llm.py                   # LLMClient protocol + OpenAI/Mistral/Ollama impls; mockable
│   └── cli.py                   # bamas estimate|run|report
├── tests/ (unit, integration — all LLM calls mocked)
├── benchmarks/ (gsm8k/mbpp/math loaders, naive_cost_aware.py, metrics.py, run_rq.py)
├── docs/ (architecture.md, budget-enforcement.md, paper-fidelity.md, reproduction-report.md)
└── archive/                     # v1 reference, read-only
```

**Key design rule:** every cross-cutting concern (cost, budget, policy, degradation) is a *pure,
testable component* wired by `execute.py` — no logic hidden inside LangGraph node closures.

---

## 3. Phases

Effort estimates assume one focused engineer; calendar weeks include test/doc slack.
Each phase ends with **exit criteria** (all must pass before the next phase starts).

### Phase 0 — Foundations & CI (Week 1)
- New `src/` skeleton; `pyproject.toml` (hatchling or uv); Python ≥3.12; deps: `langgraph`, `langchain-*`, `scipy`, `pydantic-settings`, `aiosqlite`, `fastapi` (Phase 7 only), `pytest`, `pytest-asyncio`, `pytest-timeout`, `ruff`, `mypy`.
- `tests/conftest.py`: per-test reset of any cached globals (pattern from v1 §11); **no network**; LLM via scripted mock.
- CI workflow: `lint → mypy → unit (with --timeout=60) → integration`; deploy job ONLY on version tags; `timeout-minutes` everywhere.
- `.env.example` (no secrets); `README.md` skeleton marked "rebuild in progress"; `docs/paper-fidelity.md` started.
- **Exit:** CI green on empty suite; mock LLM fixture proven; lint/type clean.

### Phase 1 — Cost & Budget Core (Week 2)
- `arena.py`: dated snapshot of Chatbot Arena → tier map (A₁…A_L), configurable; document snapshot date; refresh procedure.
- `cost.py`: Eq.1; `Tin=500`; `Tout` = max output length over 50 train samples per dataset (persist `artifacts/tout_<dataset>.json`); price table versioned in `config.py` with real current prices (DS-V3 $0.27/$1.10; GPT-4.1 nano $0.10/$0.40 — verify at build time, record date).
- `budget.py`: `BudgetTracker` with 4 bands (N5); delta-only accounting helpers (N7); per-branch cap allocator for parallel topologies (N8); `BudgetDecision` enum.
- Unit tests: cost math, band thresholds, delta aggregation incl. parallel branches, cap splitting (no branch exceeds cap; sum ≤ remaining).
- **Exit:** 100% branch coverage on `cost.py`/`budget.py`; CI green.

### Phase 2 — ILP LLM Provisioning (Week 3)
- `ilp.py`: variables `xᵢⱼ` (j-th instance of i-th tier); objective `Σ Wᵢxᵢⱼ`; constraints `Σ cᵢxᵢⱼ ≤ B`, `Σ xᵢⱼ ≥ 2`; solve with `scipy.optimize.milp` (integrality + bounds); **floor-based weights Eq.2 exactly as paper (with `floor()` — v1 bug)**.
- Instance slots per LLM configurable (default 3); tie-breaking deterministic (lowest index) + logged.
- Outputs: `P` (pool), per-agent weights, expected cost, headroom vs B.
- Tests: (a) small pools by hand-computed optimum; (b) **property test** — ∀ affordable lower-tier bundles, any single higher-tier LLM has strictly greater weight; (c) budget tight ⇒ 2 cheapest agents; budget loose ⇒ top tier; (d) price-table sensitivity: selection actually varies with B (anti-"ILP inert"); (e) lexicographic ordering across 10 random pools.
- **Exit:** property tests pass; ILP decisions reproduce paper's "performance-first" behavior table; CI green.

### Phase 3 — Topology Library & Execution Engines (Weeks 3–4)
- Topologies (implement logic directly on LangGraph, thin nodes):
  - **Linear** — sequential executors; template scheduler; artifact handoff.
  - **Star** — parallel branches + dispatcher with **pre-allocated per-branch caps** (N8) + reducer (delta-only).
  - **Feedback** — executor + audit-only critic; generate→critique→revise until accept **or execution-time budget cap** (P11).
  - **Planner-Driven** — planner node orchestrates step-by-step; re-plans on rejection/failure.
- `instantiate.py` (P10): weight-ordered role assignment (Feedback: top-weight = critic; Planner-Driven: top = planner, 2nd = critics; else executors).
- `execute.py`: plan → compile → run → finalize; every node boundary emits `(tokens_in, tokens_out, cost_delta)`; **deltas only** (N7) — CI test greps for returned-cumulative anti-patterns.
- Graph timeouts per node (default 60 s); global 300 s; recursion limit set.
- **Exit:** each topology runs end-to-end on mocked LLM with expected artifact chain; role assignment verified; Star caps verified under adversarial mock (all branches race ⇒ none exceeds cap); Live-API smoke test (manual, key-gated, off in CI) passes.

### Phase 4 — Mid-Execution Degradation (Weeks 4–5) ★ v1 novelty, first-class
- `gates.py`: gate after every sync barrier (post-planner, post-executor/branch-merge, post-critic, post-planner-react); gate reads BudgetTracker (synced by gate writes, N5) and decides: `continue | skip_judge | downgrade_tiers | degrade | emergency_stop`; uses LangGraph `interrupt()` (or checkpointer pause) so degradation is crash-safe.
- `degrade.py`: orchestrator loop — detect ⇒ pick next rung on ladder `planner-driven → feedback → star → linear` ⇒ project state ⇒ recompile ⇒ resume; **max 5 degradations, cycle detection (visited-set), 300 s, ≥80% ⇒ jump straight to linear, ≥95% ⇒ budget-exhausted stop, ≥110% ⇒ circuit breaker (hard stop + audit + best-effort finalize)** (N2).
- `projection.py`: 6 directed edges (planner_driven→feedback|star|linear, feedback→star|linear, star→linear); projection carries `{plan, accepted_outputs[], critique_feedback, tokens/cost so far}`; on projection failure ⇒ fall back to `linear`; on that failure ⇒ continue current topology (never crash). Property test: accepted artifact count never decreases across a degradation (N4).
- **Degradation ladder rationale doc** (`docs/budget-enforcement.md`): cost/quality ordering of the 4 topologies; mapping of bands→actions (HEALTHY→none; TIER_DOWNGRADE→re-run ILP on remaining budget / next cheaper tier; STRUCTURAL_DEGRADE→one rung down; CRITICAL→skip judge → finalize best-effort).
- Audit/events for every gate fire & degradation (N9); `bamas report` prints degradation trace.
- **Tests:** unit (ladder, projection edges, gate decisions, cycle detection); integration e2e with scripted mock that burns budget at midpoint ⇒ expect ≥1 degradation, artifacts preserved, ≤110% spend, audit trail complete (N10).
- **Exit:** e2e degradation test green; zero progress lost (property test); breaker verified at forced 111%; v1's `test_mid_execution_mechanism.py` scenarios ported and passing.

### Phase 5 — Offline REINFORCE Topology Policy (Weeks 5–6)
- `rl/dataset.py`: build static D from (a) benchmark rollouts logged during Phase 6 dry runs, (b) synthetic scripted rollouts with known rewards (sanity), (c) v1 archive run logs if parseable (best-effort, optional). Schema: `(task_text, budget, band, topology, final_reward, meta)`.
- `rl/reward.py`: Eq.5 — R_perf = +C_succ/−C_fail (sparse; verifier = benchmark scorer or mock); R_cost = −C_overflow if C_actual > B; else `g·(1 − C_actual/B)` **only on success**. All constants (`w_perf, w_cost, C_*, g, β`) in config; sensitivity analysis harness included (paper omits them — we must not).
- `rl/policy.py`: softmax/mlp policy `π_θ(t|T,B)`; one-shot REINFORCE gradient `−log π_θ(t|·)·R_final`; entropy bonus `−β·H`; **no importance sampling**; features = task embedding (hash/bag-of-words baseline; optional sentence-transformer) + (log B, band); train on D; **select θ* by highest avg composite reward on held-out D**; checkpoint to `artifacts/policy.json`; deterministic seeding.
- Arms = exactly the 4 paper topologies (v1 bug: feedback arm missing — regression test).
- Wire into `execute.py` as topology chooser when user doesn't override; band-awareness tested (fixed task, different B ⇒ policy distribution shifts; N6/v1 `budget_band` bug regression test).
- Ablations (cheap, logged): no-entropy, no-cost-reward, uniform-random baseline, greedy-strongest.
- **Exit:** policy beats uniform/greedy on held-out composite reward; band-shift test passes; training reproducible from seed; `docs/paper-fidelity.md` updated (any divergence, e.g., embedding choice, logged).

### Phase 6 — Benchmark Reproduction & RQ Evaluation (Weeks 6–7)
- `benchmarks/`: loaders for GSM8K (1,000 train / 1,319 test), MBPP (374/500), MATH (stratified 1,000/1,000 by difficulty×type, frozen seed); scorers per benchmark; `Tout` estimation script (50-sample max) re-run and archived.
- Budgets: 500/875/1250/1625/2000 (GSM8K/MBPP), 1000/2000/3000 (MATH). Baselines: Naive-CostAware L1–L5 ×{DS-V3, nano} (implemented — trivial), and AutoGen/MetaGPT/ChatDev either (a) actually run (expensive) or (b) cite paper numbers with explicit "not re-run" label — **decision: implement (b) by default; (a) behind `--run-sota-baselines` flag**.
- Metrics: Acc %, Avg Cost (Eq.7 scaled ×10⁶), **OOB counts per budget** (Table 3 equivalent) + mean/max spend; plots (scatter cost vs acc, log-x) regenerated.
- RQs: RQ1 (frontier vs baselines), RQ2 (joint vs Naive-CostAware L-levels — direct table), RQ3 (topology distribution per dataset/budget — Figure 3 equivalent; verify math→Feedback, code→Linear, tight-budget→Linear/Star, Planner-Driven≈0).
- Cost tracking includes **all** calls (critic loop included) — compare like-for-like with paper.
- **Exit:** `docs/reproduction-report.md` — paper numbers vs ours side-by-side with deltas and honest notes (model price drift, snapshot date, sampled MATH); raw CSVs in `artifacts/`; CI job (optional, manual) re-runs cheap subset.

### Phase 7 — CLI & Minimal Service (Weeks 7–8)
- `cli.py`: `bamas estimate` (dry-run: chosen topology/tiers/est cost/headroom/risk — port of v1 `/estimate`), `bamas run` (execute + print trace + audit id), `bamas report` (last run cost/degradations).
- `audit.py`: SQLite default (zero-config); optional Postgres via `DATABASE_URL`; events → stdout JSON stream (SSE/WS adapter deferred to Phase 8).
- Optional FastAPI wrapper (`api.py`) behind `--extra server`: `POST /execute`, `GET /audit/{id}`, `GET /health`; **no auth in OSS mode** (documented); if exposed, JWT passthrough warning printed.
- **Exit:** CLI usable end-to-end on mocks; `bamas estimate` < 1 s; docs updated; docker-compose optional (redis/postgres) only if service work is opted into.

### Phase 8 — Optional Extensions (Weeks 8–9, opt-in)
- **Extended topology set:** supervisor (=Planner-Driven generalized), fanout (=Star w/ N branches), ensemble (3 fixed personas), single, pipeline — mapped onto paper primitives; ladder extended consistently; projections for new rungs.
- Service hardening: Redis event bus, WebSocket/SSE endpoint, Postgres audit + pool, docker-compose, GHCR build on tag (no auto-deploy), optional dashboard consuming events.
- **Exit:** extension tests green; core (Phases 1–7) untouched in behavior — regression run required.

### Phase 9 — Release, Docs, Fidelity Report (Weeks 9–10)
- Tag `v1.0.0`; GitHub release; `pip install bamas` (or `uv tool install`); README: what it is, quickstart, **honest limits** (soft budgets, estimated costs, 2-model default pool), paper citation.
- `docs/reproduction-report.md` final; `docs/paper-fidelity.md` (divergences: embedding, prices snapshot, MATH subset, RL constants); `docs/budget-enforcement.md` (all gates/layers, operator guidance).
- Housekeeping: remove dead v1 root files **only after** this plan's Phases 0–7 are signed off (separate PR; `archive/` stays).
- **Exit (project DoD):** all 1A/1B rows checked; CI green; reproduction report merged; demo: degrade-under-fire scenario scripted and recorded (gif/cast).

---

## 4. Milestones & Tags
| Tag | After Phase | Meaning |
|---|---|---|
| v0.1.0 | 2 | ILP provisioning works, tested |
| v0.2.0 | 3 | 4 topologies executable, caps enforced |
| v0.3.0 | 4 | **Mid-execution degradation works e2e** |
| v0.4.0 | 5 | Offline REINFORCE policy selects topologies |
| v0.5.0 | 6 | Benchmarks reproduced; RQ report drafted |
| v1.0.0 | 9 | Public releasable bamas |

## 5. Dependencies & Sequencing
- Phase 2 needs 1; 3 needs 1 (delta accounting) and 2 (weights→roles); 4 needs 3; 5 needs 3 (rollouts) & independent of 4 (but better with it); 6 needs 2–5; 7 needs 4; 8 needs 3–7; 9 needs all.
- Critical path: **1 → 2 → 3 → 4 → 6**. Phase 5 can parallelize with 4 once Phase 3 lands.

## 6. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Budget enforcement is *soft* (estimates ≠ realized cost) — Table 3 paper ≤3% OOB | Execution-time caps (Feedback), pre-LLM checks, 80/95/110 thresholds; report **both** estimated and realized; never claim hard guarantee |
| Model price & Arena rank drift (paper: 2026-03, ours: later) | Versioned price table + dated Arena snapshot; document in fidelity report; cost claims always relative to snapshot |
| RL training cost/instability (sparse binary reward) | Small MLP policy; entropy reg; reward shaping documented; if unstable, fall back to contextual bandit (log as divergence) |
| LangGraph `interrupt()` semantics / checkpointer compatibility | Pin versions; integration tests; MemorySaver default (v1 lesson: no Postgres saver until async update_state) |
| MATH stratified subset ≠ full leaderboard | Report subset clearly; optional full-set run flag |
| Baseline reproduction cost (AutoGen etc.) | Cite paper numbers by default; re-run optional flag; Naive-CostAware always re-run (cheap) |
| Scope creep (service/dashboard re-import) | Phases 7–8 strictly optional; core = 1–6 |
| v1 regressions reintroduced | Every v1 bug in §1C has a named regression test; CI blocks merge on red |

## 7. Testing Strategy (summary)
- **Unit:** pure components (cost, ILP, bands, projections, reward, policy math) — no I/O.
- **Property:** ILP lexicographic guarantee; projection never loses accepted artifacts; caps never exceed allocations.
- **Integration:** mocked-LLM e2e per topology; forced-budget degradation; audit completeness; checkpoint/resume mid-degradation.
- **Benchmark:** scripted, seeded, artifacts saved; smoke subset in CI (optional); full run manual.
- **Gates:** `pytest --timeout=60`; branch coverage ≥85% on `src/bamas`; `ruff` + `mypy --strict` on core modules.

## 8. Success Metrics
- **Fidelity:** GSM8K/MBPP/MATH within **±3 pts accuracy** of paper at matched budgets, or deltas explained in the report.
- **Novelty:** degradation e2e fires and preserves artifacts in 100% of scripted scenarios; breaker stops at ≤110% always.
- **Engineering:** CI green; fresh-clone `pip install -e . && pytest` passes in <10 min; zero live-API calls in tests.
- **Efficiency:** cost per benchmark run logged; RL policy ≥ Naive-CostAware at matched budget (RQ2 replicated).

## 9. Explicit Trade-offs / Open Decisions
1. **Paper-faithful vs v1 pragmatics:** we drop LLM-classification optimizer & Thompson/online RL as *default*; they may return as optional strategy behind config (Phase 8) if reproduced RL underperforms — documented in fidelity report.
2. **Topology set:** paper 4 only in core; extended identities (supervisor/fanout/ensemble) are *aliases/generalizations*, never divergent semantics.
3. **Estimated-cost honesty:** all outputs labeled "estimated"; realized reported post-run; UI/CLI never prints a bare "$ guaranteed".
4. **Old root code:** left in place until v1.0.0 sign-off; then archived (not deleted) — separate PR.

## 10. Immediate Next Actions
1. Review & sign off this plan.
2. Phase 0 kickoff: create `src/bamas` skeleton + CI on a branch `rebuild/phase-0`.
3. Snapshot & date the price table + Arena tiers; commit `artifacts/` seeds.
4. Port v1 regression tests (floor/ILP, feedback arm, band-ignoring, delta double-count) into the new suite.
5. Start Phase 1.
