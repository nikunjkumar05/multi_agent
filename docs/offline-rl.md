# Phase 5 — Offline REINFORCE Topology Policy

The policy chooses one of the **four paper topologies** (`linear`, `star`,
`feedback`, `planner_driven`) from an offline static rollout dataset. It is
trained by `src/bamas/rl/` and consumed by `execute.run_task` when the caller
does not pass `topology=`.

## 1. Composite reward (paper Eq.5)

`src/bamas/rl/reward.py` implements:

```text
R_final(success, C_actual, B) = w_perf · R_perf + w_cost · R_cost
R_perf = +C_succ (success) | -C_fail (failure)
R_cost = -C_overflow                                  if C_actual > B
         g · (1 - C_actual / B)                       if C_actual <= B and success
         0                                            otherwise
```

The success-only efficiency bonus blocks the degenerate "spend nothing, output
garbage" policy. Equality `C_actual == B` is not overflow. The paper omits the
six numeric constants, so they live in `Settings` (`src/bamas/config.py`):

| Constant | Default |
|---|---|
| `rl_w_perf` | `1.0` |
| `rl_w_cost` | `1.0` |
| `rl_c_succ` | `1.0` |
| `rl_c_fail` | `1.0` |
| `rl_c_overflow` | `2.0` |
| `rl_g` | `1.0` |

`sensitivity_analysis(samples, grid=...)` sweeps any subset of these constants
and returns per-row mean performance/cost/total rewards plus success/overflow
rates; the default grid has 36 points.

## 2. Dataset (`src/bamas/rl/dataset.py`)

Each row is `RolloutSample(task_text, budget, band, topology, final_reward,
meta)`. Contexts group rows by `meta["context_id"]`; a **complete arm matrix**
means one reward for each of the four paper arms in a context. Held-out
evaluation and training require the complete matrix — that is why the learned
update needs no importance sampling.

Builders / helpers:

- `build_synthetic_dataset(seed=0)` — deterministic scripted sanity corpus:
  3 categories × 4 budget bands × 6 budgets × 4 arms = **288 rows / 72
  contexts**. Outcomes are known and stored in `meta` (`success`,
  `actual_cost_usd`, `stratum`, ...), so `rescore_dataset` can recompute Eq.5
  under reward ablations.
- `record_rollout(...)` + `save_rollout_log` / `load_rollout_log` — record a
  real `RunResult` using realized `total_cost_usd` as JSONL or a JSON array.
  Phase 6 benchmark rollouts can be appended/frozen with this format.
- `load_archive_rollouts(...)` — best-effort optional loader for v1 JSON/JSONL
  logs; missing files, malformed rows, and legacy v1 arms are skipped. This
  rebuild has no v1 rollout logs in `archive/`, so it returns `[]` by default.
- `train_validation_split(...)` — deterministic, **context-grouped** split
  (`validation_fraction=0.25`, seeded) so no trajectory leaks; when
  `meta["stratum"]` exists, each stratum contributes held-out contexts.

## 3. Policy and training (`src/bamas/rl/policy.py`)

State features:

1. deterministic hashed bag-of-words embedding of the task (L2 normalized,
   `rl_embedding_dim=64`; a custom `Embedder` callable hook is supported for
   optional sentence-transformer embeddings without adding a dependency);
2. `log(B)` where `B` is `budget_usd`;
3. one-hot execution budget band (`healthy`, `tier_downgrade`, `structural`,
   `critical`; `structural_degrade` and hyphenated aliases are normalized).

Architecture: one tanh hidden layer (`rl_hidden_dim=32`) and a softmax head
over the four paper arms. Defaults live in `Settings`:

| Setting | Default |
|---|---|
| `rl_beta` | `0.01` (entropy bonus coefficient) |
| `rl_learning_rate` | `0.15` (full-batch step size) |
| `rl_epochs` | `400` |
| `rl_embedding_dim` | `64` |
| `rl_hidden_dim` | `32` |
| `rl_seed` | `0` |
| `rl_validation_fraction` | `0.25` |

Objective: one-shot expected-reward REINFORCE on the complete arm matrix,

```text
L(θ) = -E_contexts[ Σ_a πθ(a | T, B, band) · R_final(context, a) ] - β · H(πθ)
```

The gradient is exact for this objective (no importance sampling). Enumerating
the action expectation is equivalent to sampling `t ~ πθ` and using
`-log πθ(t | ·) · R_final`; it also avoids the unbounded weighted
log-likelihood form when failure rewards are negative (recorded in
`docs/paper-fidelity.md`). Training is full-batch deterministic given the seed.

Model selection: after each epoch the candidate is scored by **expected
composite reward on the held-out context matrix**; the highest-scoring
checkpoint `θ*` is kept (epoch 0 is included). Checkpoints are JSON written
atomically to `artifacts/policy.json` by default and validated on load for the
exact four paper arms and weight shapes.

## 4. Execution wiring (`src/bamas/execute.py`)

```python
run_task(task, budget_usd, llm=llm)                       # policy chooses topology
run_task(task, budget_usd, llm=llm, topology="linear")    # explicit override wins
run_task(task, budget_usd, llm=llm, policy=my_policy, band="critical")
run_task(task, budget_usd, llm=llm, policy_path="artifacts/policy.json")
```

- When `topology` is omitted, `run_task` loads `policy_path` (default
  `artifacts/policy.json`) or trains and saves the default policy from the
  synthetic sanity corpus if the checkpoint is absent (`load_or_train_policy`,
  cached per resolved path).
- `band` is optional for initial topology selection and defaults to `healthy`
  (no spend yet); `BudgetBand` enum values are accepted and normalized.
- Fixed-task probability distributions change with both budget and band
  (`log B` + band one-hot), fixing the v1 `budget_band`-ignored regression;
  `tests/test_rl_policy.py` locks this in.
- An explicit `topology=` bypasses policy loading entirely.

## 5. Ablations and baselines (`src/bamas/rl/ablations.py`)

`run_ablations(dataset, config, log_path=..., checkpoint_path=...)` trains on
the same context-grouped split and returns/logs:

- `full` — defaults above; optionally saves `artifacts/policy.json`;
- `no_entropy` — `entropy_beta=0`;
- `no_cost_reward` — Eq.5 rescored with `w_cost=0`;
- `uniform_random` — uniform arm choice on held-out contexts;
- `greedy_strongest` — globally highest training-mean-reward arm.

Reproduce the checked-in local artifacts with:

```bat
python -c "from pathlib import Path; from bamas.rl import build_synthetic_dataset, run_ablations; run_ablations(build_synthetic_dataset(), log_path=Path('artifacts/rl_ablations.json'), checkpoint_path=Path('artifacts/policy.json'))"
```

Default deterministic synthetic sanity numbers (`artifacts/rl_ablations.json`):
full held-out expected reward **1.5585** vs greedy **1.0540** vs uniform
**-0.3648**; no-entropy 1.5572; no-cost-reward 0.9450 (on its own rescored
scale). These are a Phase 5 synthetic sanity check, not paper benchmark
results; Phase 6 will add the dated benchmark loaders and RQ report.
