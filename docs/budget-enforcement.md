# Budget Enforcement & Mid-Execution Degradation

Phase 4 turns the paper's budget bands into execution-time gates. Instead of
only *estimating* cost up front (Eq. 1–3), every LLM node boundary checks the
realized spend and can pause the run, project its artifacts to a cheaper
topology, and resume on a fresh LangGraph graph sharing the same checkpoint.

## Enforcement layers

| Layer | Where | What it prevents |
|---|---|---|
| Offline provisioning | `ilp.py` (Phase 2) | Starting with an unaffordable bundle (ILP over `B`) |
| Pre-LLM boundary | `BudgetTracker.pre_llm_ok()` (Phase 1) / node guards | Starting another call once ≥90% of `B` is spent |
| Star branch caps | `budget.py::branch_caps` + `graphs.py` dispatcher | Parallel branches collectively spending >80% of remaining headroom |
| Budget gates | `gates.py::make_gate_node` at every node boundary | Continuing in an expensive topology after a band transition |
| Orchestrator guard rails | `degrade.py::execute_gated` | Runaway degradation (max 5), cycles, wall-clock overrun, ≥110% spend |

Gates do **not** trust a drifting in-memory counter. After every node the gate
recomputes spend from the checkpointed state:

```
consumed_usd    = base_consumed_usd    + Σ step.cost_usd
consumed_tokens = base_consumed_tokens + Σ (step.tokens_in + step.tokens_out)
```

`steps` is the only annotated (reducer-merged) field. `base_*` captures any
pre-existing spend (for example seeded budget state), so re-syncing is
idempotent and never double-counts.

## Gate decision precedence

`gates.py::evaluate_gate` is pure and applies this order:

| # | Condition | Action | Effect |
|---|---|---|---|
| 1 | `spent ≥ 110%` (`circuit_breaker_at`) | `EMERGENCY_STOP` | Hard stop even if work already finished; in-graph best-effort finalize; audit `circuit_breaker`; status `circuit_breaker` |
| 2 | `has_more_work == False` (below 110%) | `CONTINUE` | Completed work is **never** degraded just because spend crossed a band; breaker still applies |
| 3 | `spent ≥ 95%` (`stop_at`) | `STOP` | Budget-exhausted stop; finalize best available output; status `budget_exhausted` |
| 4 | Next node is a judge/critic AND (`pre_llm_ok` is False OR estimated judge call > remaining) | `SKIP_JUDGE` | Skip the critic/audit, finalize the current draft as best effort |
| 5 | `spent ≥ 80%` (`fast_path_at`) AND topology != `linear` | `DEGRADE` → `linear` | Fast path: jump straight to the cheapest rung; artifacts carried |
| 6 | `70% ≤ spent < 80%` band AND not yet tier-downgraded | `DOWNGRADE_TIERS` | Re-run ILP on remaining budget, re-instantiate agents, rebuild same topology once |
| 7 | `projected_overrun` AND a lower ladder rung exists | `DEGRADE` → next rung | One-rung downward transition (`planner_driven→feedback→star→linear`) |
| 8 | Otherwise | `CONTINUE` | Healthy / below action thresholds |

Notes:

- **95% stop precedes fast-path/tier rules.** 80–95% triggers fast path once;
  at ≥95% further continuation stops instead.
- **Fast path precedes the 70–90% band label.** Once a run is already at
  `linear`, the 70–95% "tier downgrade band" does not trigger another tier
  re-provision; tier downgrade is only the 70–80% action for runs below the
  fast-path threshold (and only once per run).
- **Judge affordability** is checked before fast path at critic gates, so an
  unaffordable audit is skipped rather than initiating a degradation that
  cannot pay for the judge anyway.
- **`has_more_work == False`** is only used when the graph has truly finished
  its work (e.g. final executor already completed). A breaker check still runs
  at 110%.

Thresholds live in `src/bamas/config.py::Settings` and can be overridden with
environment variables (`FAST_PATH_AT`, `STOP_AT`, `CIRCUIT_BREAKER_AT`,
`MAX_DEGRADATIONS`, `DEGRADE_WALL_CLOCK_S`, `AUDIT_RING_SIZE`, etc.).

## Degradation ladder rationale

```
planner_driven  →  feedback  →  star  →  linear
```

`DEGRADATION_LADDER` (`src/bamas/ladder.py`) orders topologies by decreasing
coordination/cost overhead:

1. **planner_driven** — planner call + per-step executor calls + critic audit;
   highest adaptive coordination, highest expected call count/cost.
2. **feedback** — executor + critic loop (rounds add critic calls); next
   cheapest to shed.
3. **star** — parallel branches + synthesis; cheaper than iterative critic
   rounds, more calls than a single linear pass.
4. **linear** — one pass over executors, no critic/synthesis overhead; the
   cheapest safe floor and the universal fallback.

The ladder is strictly downward: `next_rung()` moves at most one rung and
never upgrades. A visited set in `execute_gated` rejects any revisit
(`cycle_detected`), guaranteeing termination even if a malformed payload or
fallback requests an old topology.

## Projection matrix (exactly 6 directed edges)

`projection.py` implements only the downward edges:

| From | To | Edge |
|---|---|---|
| planner_driven | feedback | `_project_planner_driven_to_feedback` |
| planner_driven | star | `_project_planner_driven_to_star` |
| planner_driven | linear | `_project_planner_driven_to_linear` |
| feedback | star | `_project_feedback_to_star` |
| feedback | linear | `_project_feedback_to_linear` |
| star | linear | `_project_star_to_linear` |

Projections are pure Python (zero LLM cost) and carry:

- `plan` / `plan_raw`
- `accepted_outputs` (append-only; never shrinks — N4)
- `critique_feedback`
- `current_output`
- cost baseline (`base_consumed_usd`, `base_consumed_tokens`) and config
- agents re-roled for the target topology via `instantiate.with_roles`

They reset loop pointers (`cursor`, `plan_step_index`, `feedback_round`,
`branch_caps`) and transient flags (`projected_overrun=False`,
`gate_action="continue"`, status `running`). They **never** include `steps`:
the checkpointer merges annotated fields, so re-sending `steps` would duplicate
accumulated work. `_assert_no_annotated_fields` raises `ProjectionError` if any
projection tries to leak `steps`.

### Projection failure policy

`degrade.py::project_with_fallback` never crashes for a projection failure:

1. attempt requested target;
2. on failure, attempt `linear` (if not already visited);
3. on failure (or if `linear` was already visited), carry state for the
   **current** topology and continue it (`identity_fallback=True`).

Every failed attempt and fallback is audited (`kind="projection_fallback"`).
A fallback transition still consumes one of the `max_degradations` budget.

## TIER_DOWNGRADE (70–80%)

At a gate inside the 70–80% band, `DOWNGRADE_TIERS` pauses execution. The
orchestrator calls `provision(pool, remaining_budget, ...)` again on the
**remaining** budget and instantiates the new agents for the current topology
with the same weights→roles rules. The state is carried with the new agents
and `tier_downgraded=True`, so this action occurs at most once per run.
On `ProvisionError` (remaining budget cannot pay for a minimal pool), the
orchestrator falls back to a normal one-rung degradation (or fast-path linear)
and marks `tier_downgraded=True` so the new rung does not retry it.

## LangGraph execution & resume mechanics

- Four gated graphs are built in `graphs.py`:
  - **linear**: entry gate → execute → post-executor gate → …;
  - **planner_driven**: entry gate → plan → post-planner gate → execute →
    post-executor gate → pre-audit judge gate → audit → post-critic gate;
  - **feedback**: entry gate → execute → post-executor judge gate → critique →
    post-critic gate → …;
  - **star**: dispatcher (allocates branch caps) → post-dispatcher gate →
    parallel branches → post-branch-merge gate → synthesis → post-critic gate.
- Gates call `interrupt(payload)` only for `DEGRADE` and `DOWNGRADE_TIERS`.
  `STOP`, `SKIP_JUDGE`, and `EMERGENCY_STOP` finalize inside the graph: the
  gate sets `status`, `final_answer` (best available output), and
  `gate_action`, then routing ends the graph.
- Nodes emit delta-only `StepResult`s (N7). The star branch node charges each
  successful parallel branch exactly once into the shared tracker and its
  returned delta steps, so the post-merge gate re-syncs the same total.
- All gated graphs in a run share one `MemorySaver` checkpointer and one
  `thread_id`. On an interrupt, the orchestrator:
  1. reads checkpoint state (`graph.get_state(config).values`);
  2. builds/gets the projected update dict (no annotated fields);
  3. compiles a new graph for the target topology on the same checkpointer;
  4. calls `new_graph.update_state(config, projected)` (resets execution
     pointer to the new graph's START; checkpointer preserves `steps`);
  5. calls `new_graph.ainvoke(None, config)`.
- A forced 300 s wall clock wraps the whole gated loop via
  `asyncio.wait_for`; expiry finalizes the last checkpoint snapshot best-effort
  with status `timed_out` and a `stop`/`timed_out` audit event.
- After each run, `RunResult` includes `final_topology`, `degradations`,
  `audit_events`, and `audit_id` in addition to the original fields. `AuditLog`
  remains an in-memory ring buffer (default 1024 events) when used as a pure
  library; `bamas run` and the optional API attach a persistent store so every
  event is appended to `audit_events` plus a `runs` summary at record/finish
  time, and `bamas report` / `GET /audit/{id}` print the full trace (see
  `docs/cli.md`).

## Audit events (N9)

Every gate evaluation logs an `AuditEvent` with:

- `kind`: `gate` | `degradation` | `tier_downgrade` | `projection_fallback` |
  `stop` | `circuit_breaker`
- `from_topology`, `to_topology`
- `action` and `reason` (gate reason is prefixed by barrier name)
- `tokens`, `cost_usd`, `spent_fraction` at event time

Additional events are emitted for each degradation transition, tier
re-provision (or failure fallback), projection fallback attempt, stop
(`max_degradations`, `cycle_detected`, `timed_out`), and circuit-breaker trip.
`DegradationRecord` provides a compact per-transition view
(`from_topology`, `to_topology`, `reason`, `spent_fraction`, `cost_usd`,
`tokens`, `fallback`).

## Terminal statuses

| Status | Meaning |
|---|---|
| `completed` | Graph finished its normal work |
| `budget_exhausted` | Gate stop ≥95%, judge skip, or node pre-LLM guard; best-effort output returned |
| `max_rounds` | Feedback loop reached `max_rounds` without approval |
| `circuit_breaker` | Hard stop at ≥110% (single call overshoot or seeded state); best output returned |
| `max_degradations` | Hit `max_degradations` (default 5) with another degradation requested |
| `cycle_detected` | Requested transition points to an already-visited topology |
| `timed_out` | Global degradation-loop wall clock expired |

## Operator guidance / limits

- Budgets remain **soft at the call level**: a single LLM response can push
  spend past 100% (or past 110%, tripping the breaker). Gates stop *further*
  calls; they cannot un-spend a response already returned.
- The 110% breaker is intentionally checked even after work completes, so a
  final call that overshoots by ≥10% is flagged with status `circuit_breaker`
  and audited.
- `has_more_work=False` gates are audit-only except for the breaker; a
  completed answer is never degraded after the fact.
- Accepted artifacts (`accepted_outputs`) are append-only across projections;
  the projection property tests assert counts never decrease.
- All phase-4 tests run offline with `ScriptedLLM`; no API keys are needed.
