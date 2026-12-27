# Phase 7 — CLI, Persistent Audit, and Optional HTTP Wrapper

Phase 7 makes the rebuilt core usable from a terminal or service process while
keeping the paper-faithful core unchanged.

> **Scope status:** Phase 6 benchmark reproduction was explicitly skipped. There
> are no GSM8K/MBPP/MATH accuracy or cost reproduction claims in this build. The
> mock provider exists for offline demo/CI only and is not a benchmark result.

## 1. Install

```bash
pip install -e ".[dev]"              # core + tests (fastapi/httpx included for CI)
pip install -e ".[server]"           # optional FastAPI wrapper (fastapi + uvicorn)
pip install -e ".[postgres]"         # optional PostgreSQL audit backend (psycopg)
```

The console entry point is `bamas` (also runnable as `python -m bamas.cli`).

## 2. Quickstart (offline, no API key)

```bash
bamas estimate "Write a Python function that reverses a string." --budget 10
bamas run "Write a Python function that reverses a string." --budget 10 --mock --topology linear
bamas report
```

`--mock` uses `bamas.llm.MockLLM`: deterministic prompt-shaped replies with fixed
token counts (100 in / 40 out). It exercises gating, cost accounting, migration
through the graph, persistence, and reporting without touching the network.

### `bamas estimate`

Dry-run only: topology selection, ILP provisioning, and role assignment. It does
**not** call an LLM and does **not** create an audit row.

```bash
bamas estimate "Solve 17 * 23 step by step" --budget 0.001 --policy-path artifacts/policy.json --json
```

Reported fields include `topology`, `tiers` (model, tier, instances, weight,
per-call cost), `agents` (roles), `estimated_cost_usd`, `headroom_usd`,
`budget_headroom_pct`, `risk_level`, and `budget_warning`.

- `estimated_cost_usd` is the ILP allocation's expected one-call-per-instance
  cost (paper Eq.1–3), **not** a guarantee of full-run spend. Actual gated
  execution may call agents repeatedly and may degrade.
- Risk thresholds are ported from v1: headroom `> 30%` = `LOW`, `> 10%` =
  `MEDIUM`, otherwise `HIGH` with a warning.
- `--topology` forces a paper topology; `--band` feeds the policy band feature;
  `--policy-path` selects the checkpoint (default `artifacts/policy.json`; if
  missing, the small synthetic default policy is trained and saved).
- The estimate computes in well under one second in tests; cold Python process
  startup and first-time synthetic policy training add process overhead.

### `bamas run`

```bash
bamas run "Solve 17 * 23 step by step" --budget 10 --mock --topology feedback
bamas run "Solve 17 * 23 step by step" --budget 10 --mock --topology feedback --json
bamas run "Solve 17 * 23 step by step" --budget 10 --mock --topology feedback \
  --stream-events --json
```

`run` creates an audit row, executes through the Phase 4 gated graphs, streams
events if requested, persists the final run, and prints the audit id plus step
and gate/degradation trace. Useful flags: `--band`, `--policy-path`,
`--t-out`, `--slots-per-model`, `--max-tokens`, `--max-rounds`, `--db`.

With `--stream-events`, each audit event is printed immediately as one JSON
line on stdout (`{"type":"audit_event","audit_id":...,...}`). Without `--json`,
the human summary goes to stderr so stdout remains pure NDJSON; with `--json`,
a final `{"type":"result",...}` JSON line is appended after the event lines.

### `bamas report`

```bash
bamas report
bamas report --audit-id <id>
bamas report --json
```

Shows the latest run by default: audit id, task, status, initial/final topology,
realized cost vs budget, tokens, answer, degradations, and the ordered audit
event trace. `--db` selects a different database path/URL.

## 3. Live OpenAI-compatible provider

`bamas run` without `--mock` uses `bamas.llm.OpenAICompatibleClient`, a small
stdlib HTTP adapter (`urllib` in `asyncio.to_thread`) for
`POST {OPENAI_BASE_URL}/chat/completions`.

```bash
# .env or process environment
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
# Map BAMAS pool aliases to provider model IDs (JSON object):
BAMAS_MODEL_MAP={"deepseek-v3":"your-provider-deepseek-id","gpt-4.1-nano":"your-provider-nano-id"}
```

- Claim accounting still uses the dated local price snapshot and the BAMAS pool
  aliases (`src/bamas/config.py`). Verify/update those prices before making real
  cost claims for a different provider.
- If the endpoint omits token usage, the adapter falls back to character-length
  token estimates (documented; lower fidelity).
- `--topology` is recommended for production work until real benchmark
  validation is done; omitting it uses the Phase 5 policy.

## 4. Persistent audit storage

Default is zero-config SQLite at `sqlite:///./bamas.db` (gitignored `*.db`).
Resolution order: `--db` argument, then `DATABASE_URL`, then the default.

```bash
bamas run "task" --budget 1 --mock --topology linear --db ./runs/audit.db
bamas report --db ./runs/audit.db
```

Schema (`src/bamas/audit.py`):

- `runs`: audit id, task, budget, initial/final topology, status, answer, total
  cost/tokens, degradation count + JSON, steps JSON, error, timestamps.
- `audit_events`: autoincrement sequence per event, audit id, kind, from/to
  topology, action, reason, cumulative tokens/cost/spent fraction, timestamp.

Events are appended **as they are recorded**, not only at completion, so
`GET /audit/{id}` and `bamas report --audit-id` can inspect in-progress or failed
runs. Audit writes are synchronous SQLite operations under a per-store lock; no
module-global client is cached. If persisting an individual event fails, the
failure is logged and does not abort a paid execution; marking a run failed or
finalizing it is handled by `runtime.execute_recorded`.

### Optional PostgreSQL

Set `DATABASE_URL=postgresql://user:pass@host:5432/bamas` (or pass the URL to
`--db`) and install the `postgres` extra. The backend lazily imports `psycopg`,
creates the same two tables/indexes if absent, and opens one connection per
operation (no connection pool yet). No PostgreSQL service is required for normal
SQLite use or CI; backend selection is unit-tested, live Postgres is noted as an
optional integration.

## 5. Optional FastAPI wrapper

Install the `server` extra, then:

```bash
uvicorn bamas.api:app --host 127.0.0.1 --port 8000
# or: python -m bamas.api   (BAMAS_HOST / BAMAS_PORT)
```

Factory for tests/embedding: `bamas.api.create_app(llm=..., store=..., database_url=...)`.
The provider is built lazily on first `/execute` from the same environment
variables as the CLI; health works without provider credentials.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | `{"status":"ok","version":...,"storage":"sqlite"|"postgresql"}` |
| `POST` | `/execute` | Body: `task`, `budget_usd`, optional `topology`, `band`, `pool`, `max_rounds`, `max_tokens`; returns the run result with `audit_id` |
| `GET` | `/audit/{id}` | `{"audit_id":..., "run":{...}, "events":[...]}` or 404 |

```bash
curl -s http://127.0.0.1:8000/execute -H "Content-Type: application/json" \
  -d '{"task":"Write a helper function","budget_usd":10,"topology":"linear"}'
curl -s http://127.0.0.1:8000/audit/<audit_id>
```

### Security — OSS mode has no authentication

- There is **no auth** on these endpoints; do not expose the wrapper publicly.
- A JWT passed through from an external proxy is **not verified**. Startup
  prints/warns: *"BAMAS OSS API has no authentication and does not verify JWTs;
  JWT passthrough is not validated..."*
- Bind to localhost or place behind an authenticated gateway with rate limits.
- Errors: validation failures -> 422 (Pydantic), unknown topology/provisioning
  error -> 400 (run marked failed), provider config missing -> 503, provider
  request failure -> 502. Failed runs remain queryable via `/audit/{id}`.

## 6. Explicit non-goals / deferred items

- No Phase 6 benchmark loaders/scorers/report; no accuracy claims.
- No Redis event bus, WebSocket/SSE HTTP streaming, dashboard, docker-compose,
  or Postgres pooling (Phase 8 opt-in). CLI `--stream-events` is stdout NDJSON.
- No billing/multi-tenancy; SQLite is single-host/single-process oriented.
- Phase 5 policy remains trained on the synthetic sanity corpus until real
  benchmark rollouts are collected.
