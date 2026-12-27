# PROJECT BRIEF — `multi_agent` (BAMAS)

> **Purpose of this file:** a self-contained handoff briefing so an AI assistant (or a new engineer)
> can become productive in this codebase without re-discovering its history.
> Written 2026-11-04. Verified facts are tagged with `file:line` where useful.
> Do **not** edit code based on stale sections — see §11 for what is verified vs. in-progress.

---

## 1. What this project is

**BAMAS** (Budget-Aware Multi-Agent System) — a FastAPI service that executes arbitrary user tasks
("What is 2+2?", "Analyze X") through *decomposable LLM agent topologies* under a hard dollar budget.

- The user submits a task + a USD budget.
- A cost-tier optimizer (ILP over model tiers) picks a topology + per-node model tiers.
- A LangGraph graph executes the task; if the budget burns mid-execution, an **orchestrator loop
  degrades the running graph to a cheaper topology without losing progress** (state projection).
- An online RL policy (Thompson sampling) learns which topology to suggest over time.
- Everything is audited (in-memory + SQLite/Postgres) and events are broadcast (Redis pub/sub, SSE, WebSocket).

It is an implementation of the BAMAS research paper with documented divergences (§10).

---

## 2. Quick facts

| | |
|---|---|
| Language / runtime | Python 3.12 (requires-python `>=3.12`) |
| Package name / version | `bamas` 0.2.0 (`pyproject.toml:8-9`) |
| Build backend | Hatchling |
| Heavy deps | `langgraph`, `langchain[-openai/-mistralai/-ollama]`, `fastapi`, `redis`, `aiosqlite`, `asyncpg`, `psycopg-pool`, `celery[redis]`, `scipy` |
| Dev deps | `pytest`, `pytest-asyncio` (mode=auto), `pytest-timeout` (added 2026-11), `ruff`, `mypy` |
| Default LLM provider | OpenAI (config default), but local `.env` uses **Mistral** with a real key (gitignored, redacted here) |
| Config | `pydantic-settings`, reads `.env` (gitignored) → `core/config.py` |
| Repo | `github.com/nikunjkumar05/multi_agent`, branch `master`, public |
| CI | `.github/workflows/deploy.yml` — `lint → test → build`. **Build only pushes to GHCR; there is NO deploy step.** As of Oct 2026: 36 runs, 33 failed, 2 cancelled, **0 successes** |
| Services (docker-compose) | 4: `api`, `middleware`, `redis`, `postgres` |
| OS used during dev session | Windows 10/11 host; Docker Desktop **not** running → Redis/Postgres live only in CI or Docker |

---

## 3. Repo map

| Path | Role |
|---|---|
| `core/config.py` | Pydantic Settings; tier pricing dicts; `DEFAULT_JWT_SECRET` sentinel |
| `core/optimizer.py` | `CostTierOptimizer`; `VALID_TOPOLOGIES` (line 11): `single, supervisor, pipeline, fanout, ensemble, feedback` (**6**, README wrongly says 5); 4-stage cascade at `optimize()` |
| `core/ilp_solver.py` | scipy ILP over tier allocation; `TIER_COSTS` (lines 32-45); **bug: missing `floor()` at line 78** |
| `core/budget.py` | `BudgetTracker`; **4 budget bands** (lines 33-42); `TOPOLOGY_DEGRADATION_CHAIN` (line 9); stale-tracker comment (102-107) |
| `core/degrader.py` | pre-execution `degrade_topology()` (quality ladder — see §5 note) |
| `core/projections.py` | **15** state-projection edges between topologies (not 16) |
| `core/db.py` | `PostgresDB` (asyncpg) / `SQLiteDB` (aiosqlite, mkdirs parent, `db.py:126`); modules globals `_db` (210), `_psycopg_pool` (164) |
| `core/audit.py` | `AuditTrail` singleton (line 217); in-memory deque + Redis history + DB write w/ retry |
| `core/redis_client.py` | `get_redis()`; **module-global `_redis_client` (line 9)** — loop-bound, see §9 |
| `core/node_events.py` | `emit_event()` → `EventBroadcaster.publish`; caches broadcaster (9-10) |
| `core/events.py` | `EventBroadcaster`: Redis list history + pub/sub |
| `core/rl_policy.py` | **Online Thompson-sampling RL** (not offline REINFORCE); arms at line 18 **exclude `feedback`**; `select_topology(task, budget_band)` (231) **ignores `budget_band`** |
| `agent/graph.py` | `run_task()` entry: optimizer/override → compile → orchestrator → audit + RL record |
| `agent/orchestrator.py` | `run_task_with_degradation()`: mid-execution degradation loop. MAX 5 degradations (69), cycle detection, `_GRAPH_TIMEOUT=300` (38), budget-exhausted stop at 95% (39), fast-path jump to `single` at ≥80% (182), circuit breaker at 100% |
| `agent/topologies/builder.py` | `compile_graph()`, `get_checkpointer()` (MemorySaver; Postgres saver intentionally NOT used — sync `update_state` in orchestrator wouldn't work with async saver) |
| `agent/topologies/*.py` | 6 graphs. Ensemble: dispatcher pre-allocates per-agent caps; 3 agents `analytic/creative/domain_expert`, tiers `standard/standard/frontier` (line 24), `_AGENT_TIMEOUT=60` |
| `agent/nodes/*.py` | `planner`, `executor`, `validator`, `judge`, `budget_gate` (`evaluate_gate()` line 32; interrupt reasons at 98/138/167/175), `entry_router`, `finalizer`, `escalation` |
| `api/main.py` | FastAPI app; lifespan inits Redis/checkpointer |
| `api/routes/*.py` | `/health`, `/execute`, `/tasks/{id}`, `/audit/{id}`, `/rl/*` (stats/overrides/rewards/reset), `WS /ws/{task_id}` |
| `api/middleware/auth.py` | `require_auth` — **passthrough when `jwt_secret == "change-me-in-production"`** (default) |
| `middleware/` | **Separate sub-project** (own `tests/conftest.py`): BAMAS middleware harness w/ adapters; `BAMAS_MIDDLEWARE_TEST_MODE=1` forces MockAdapters |
| `tests/` | Main pytest suite (see §8) |
| `.github/workflows/deploy.yml` | lint (ruff) → test (pytest + Redis service) → build (docker push `ghcr.io`, master only) |

---

## 4. Execution flow

1. `POST /execute {task, budget_usd, topology?}` → `core.optimizer.optimize(task, budget)`
2. Optimizer cascade: RL suggestion → cost-tier ILP (`core/ilp_solver.py`) → 4-band budget governor → fallback (`_make_fallback_decision`)
3. `compile_graph(topology)` → `run_task_with_degradation(graph, state, checkpointer=MemorySaver)`
4. Orchestrator: `update_state(as_node=START)` → `ainvoke(None)`; if `__interrupt__` in result → map reason:
   - `skip_judge` → `degraded_completion`
   - `emergency_single` / `circuit_breaker` → collapse to `single`
   - otherwise → `next_topology()` chain step, `_safe_project()` state (15 edges, fallback to single, fallback to continue-on-current), re-`compile_graph`, `update_state`, loop (max 5)
5. Finalizer → audit record + `emit_event` → WebSocket/SSE clients

**Node topology (ensemble):** `entry_router → planner → ensemble_dispatcher → {agent_a,agent_b,agent_c} → budget_gate → judge → budget_gate_post_judge → finalizer → END`

---

## 5. Core concepts & invariants

- **Model tiers ≠ budget bands.** 3 *model* tiers (`cheap`/`standard`/`frontier` with per-1K input/output pricing in `config.py`) vs. **4 *budget* bands** (`core/budget.py:33-42`, e.g. HEALTHY/…/CRITICAL).
- **Two degradation ladders exist:** pre-execution (`core/degrader.py`) and mid-execution (`core/budget.py:9` chain used by orchestrator). The ladder is a **quality ordering, not strictly cost-ordered** — `feedback` (~3.5k tokens) is cheaper than `supervisor` (~4.5k tokens).
- **The ILP is empirically inert:** all three tiers cost **$0.00305 combined**, so above ~$0.003 the solver always selects every tier and returns a fixed allocation. Fund it to be meaningful or accept it.
- **Checkpointer must stay `MemorySaver`** until orchestrator's `update_state` calls become async (`agent/topologies/builder.py:37-47` documents this).
- **Runtime env coupling:** `.env` points `REDIS_URL` and `DATABASE_URL` at *Docker service hostnames* (`redis`, `postgres`). On Docker that is correct; on a native Windows host the DNS resolution hangs (minutes). Tests override both (§8).

---

## 6. API surface

`GET /health` → `{"status":"ok"}` · `POST /execute` · `GET /tasks/{id}` (404 when unknown) ·
`GET /audit/{id}` (memory-first, SQLite fallback, 404 if none) · `GET /rl/stats|overrides|rewards` ·
`POST /rl/reset` (requires `confirm=yes`; returns `{"status":"reset","arms":...}` on success) ·
`WS /ws/{task_id}` (JWT optional when default secret; 1011 close when Redis down; 20s heartbeat).

Auth is passthrough while `JWT_SECRET` is default — production must set a real secret.

---

## 7. Middleware sub-project

`middleware/` is a **self-contained package** (own `conftest.py`, own tests, own env vars)
implementing the BAMAS middleware harness with pluggable adapters.
`BAMAS_MIDDLEWARE_TEST_MODE=1` + temp `BAMAS_DB_PATH` + no `BAMAS_API_KEY` are set before imports.
Run it separately: `pytest middleware/tests/`.

---

## 8. Test suite

**Counts (verified Oct 2026):** 391 test functions = 335 unit + 6 mid-execution + 27 integration + 23 middleware.
`pytest tests/` collects **400 cases** (344 in `tests/unit/`). `filterwarnings` ignores DeprecationWarning;
`addopts` ignores `tests/stress_test.py` and sets `--timeout=60`.

**Three hang-runners existed** (all order-dependent, all fixed on 2026-11, §11):
1. **Loop-bound singletons** — `_redis_client`, `_broadcaster_cache`, `_db`, `builder.checkpointer` were reused across per-test event loops → hangs (e.g. `test_websocket.py` was *not* the cause; its mock `sleep(3600)` is harmless).
2. **`compile_graph()` compiled *without* a checkpointer** → tests failing with `No checkpointer set` only when run *after* other tests.
3. **Wrong patch target** — `tests/integration/test_degradation_e2e.py` patched `agent.nodes.*.create_llm`, but `agent/topologies/ensemble.py:100` uses its own `from core.llm import create_llm` binding → **tests silently made real Mistral API calls** (visible as `_OverlappedFuture` pending on agent_a/b/c). Tests 1–2 passed inside budget timeouts; test 3 hung.

**Also fixed:** redis-py async connect-retries burned **~4.1 s per `emit_event`** on a refused
`localhost:6379` connect → ~45 s wasted per test.ublisher now stubbed in tests.
And `RLPolicy.reset()` → `/rl/reset` returned `{"error": ...}` when `DATABASE_URL` was unresolvable →
`KeyError: 'status'` in `test_api.py::test_rl_reset_endpoint`.

**Local unit history (pre-conftest):** `tests/unit/` = 340 passed / 4 failed
(`test_rl_policy.py::TestReset`) — root cause was real-Postgres DSN, expected fixed by conftest pinning, **re-verify**.

**Live LLM caveat:** `test_error_scenarios.py::TestEdgeCases` (`test_empty_task`, `test_very_long_task`)
call the REAL configured LLM (no mocks, no `requires_api_key` marker). With a Mistral key present they
cost real money (~12 s each, ~$0.001/ea). In CI (no keys) they exercise the error path and pass.
`requires_api_key` gates on `OPENAI_API_KEY` only — Mistral-only setups are *not* skipped.

**Middleware:** separate run, 23 tests, pass.

---

## 9. Environment quirks (dev session facts)

- Windows + Python 3.12.10. **Docker Desktop not running**; Redis not installed locally.
- Deps installed **globally**: `pip install -e ".[dev]"` (+ `pydantic-settings`, `pytest-timeout`).
- `.env` is **gitignored**, contains a real `MISTRAL_API_KEY` (**redacted in this file on purpose**), `REDIS_URL=redis://redis:6379/0`, `DATABASE_URL=postgresql://...@postgres:5432/bamas`.
- Each async test runs in a fresh event loop → **never cache loop-bound objects across tests** (already handled in `tests/conftest.py`).
- Health-check style gotcha: `GET /audit/{id}` touches DB only when memory cache is empty — anything DB-bound will block on Docker-hostname DNS outside Docker.

---

## 10. Known bugs & tech debt (candidates for real work)

| Issue | Where | Note |
|---|---|---|
| `floor()` missing in tier budget rounding | `core/ilp_solver.py:78` | breaks the paper's lexicographic-optimality guarantee |
| ILP inert (always same allocation) | `core/ilp_solver.py` | tier prices ≈ equal; needs realistic pricing |
| RL uses online Thompson sampling | `core/rl_policy.py` | paper says offline REINFORCE — documented divergence; update paper/resume or implement REINFORCE |
| `budget_band` ignored | `core/rl_policy.py:231` | topology does not adapt to budget band |
| `feedback` arm missing | `core/rl_policy.py:18` | RL never selects/scores the 6th topology |
| README stale | `README.md` | says 5 topologies (→6); references missing `cli/bamas_cli.py`, `docs/plan.md`, `requirements.txt` |
| No deploy stage | `.github/workflows/deploy.yml` | image is built+pushed only; "sub-5-min build-to-deploy" resume claim was removed as unsupported |
| CI never passed | Actions history | 33 fail / 2 cancel / 0 success before Nov-2026 fixes; last hangs were the §8 causes |
| No accuracy benchmark | — | no baselines vs AutoGen/MetaGPT/ChatDev |
| `reset()` swallows all exceptions | `core/rl_policy.py:420` | returns `False` on ANY failure (DB DNS included) — masks config errors |

---

## 11. Change log — 2026-11-04 session (what was done to you)

Verified-applied changes (see `git status`):

1. **`tests/conftest.py` (new)** — autouse fixture: resets `_redis_client`, `_broadcaster_cache`/`_cached_redis`, `_db`, `builder.checkpointer` per test; pins `database_url=None`, `redis_url=localhost`; stubs `EventBroadcaster.publish` (AsyncMock); closes `_db` on teardown.
2. **`agent/topologies/builder.py`** — `compile_graph()` now uses `get_checkpointer()` (fixes `No checkpointer set` order-flakiness).
3. **`tests/integration/test_degradation_e2e.py`** — added `patch("agent.topologies.ensemble.create_llm", ...)` to all 4 tests (kills accidental live-Mistral calls and the hang).
4. **`pyproject.toml`** — `pytest-timeout` in dev deps; `--timeout=60` in `addopts`.
5. **`.github/workflows/deploy.yml`** — `timeout-minutes` 10/20/20 on lint/test/build.
6. **`.env`** — restored `DATABASE_URL=postgresql://bamas:bamas_dev@postgres:5432/bamas` (had been mangled mid-experiment) and the mojibake em-dash was rewritten as plain `"`; **other content unchanged; key untouched.**

**Verification state (honest):**
- `tests/integration/test_degradation_e2e.py`: 4/4 passed (2m56s → after publish-stub: **6.08 s incl. test_api**, 8 passed + 2 skipped).
- `tests/integration/test_websocket.py`: 4/4 passed (unrelated to hangs).
- `ruff check .`: passed (pre-§11 test-file edits — **re-run to be safe**).
- **Full `pytest tests/` run was still in progress when the session was interrupted** — one more complete local run (plus `middleware/tests/`) is the open item before pushing/verifying CI.

---

## 12. Commands

```bash
python -m pip install -e ".[dev]"          # deps
pytest tests/ -v --tb=short --timeout=60    # main suite (400 cases)
pytest middleware/tests/                    # middleware suite (23 cases)
ruff check .                                # lint (strict-ish; see pyproject)
docker compose up -d                        # when Docker Desktop runs; gives redis/postgres hostnames
```

---

## 13. Suggested next steps for an assistant

1. Re-run `pytest tests/` + `middleware/tests/` and `ruff check .` to confirm §11 end-to-end.
2. Commit and push; watch the GitHub Action (expect green for the first time, or at minimum a *fast failure* instead of 360-min hang).
3. Then (pick one): `floor()` fix in ILP · wire `budget_band` into RL · `feedback` arm · README refresh · a real accuracy benchmark.
4. Do **not** reintroduce per-loop cached globals; any new singleton must go through a `get_*()` accessor and be resettable in `tests/conftest.py`.
