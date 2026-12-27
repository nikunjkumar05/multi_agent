"""Phase 5 — static rollout dataset for offline REINFORCE (plan line 169).

Schema (per trajectory): ``(task_text, budget, band, topology, final_reward,
meta)``.  Builders cover:
  (a) benchmark rollouts logged via :func:`record_rollout` / :func:`save_rollout_log`,
  (b) deterministic synthetic scripted rollouts with known outcomes for sanity
      and policy tests,
  (c) best-effort v1 archive JSON/JSONL logs (optional, skipped if absent).

Held-out evaluation expects a complete arm matrix per context (all four paper
topologies), because Eq.5 is a counterfactual reward and the plan forbids
importance sampling.
"""
from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..budget import BudgetBand
from ..models import RunResult
from .reward import RewardBreakdown, RewardHyperparams, compute_reward

# Exactly the four paper topology arms (includes feedback; v1 omitted it).
TOPOLOGY_ARMS: tuple[str, ...] = ("linear", "star", "feedback", "planner_driven")
BANDS: tuple[str, ...] = ("healthy", "tier_downgrade", "structural", "critical")

_BAND_ALIASES: dict[str, str] = {"structural_degrade": "structural"}
_STRATUM_SEPARATOR = "\x1f"


@dataclass(frozen=True)
class RolloutSample:
    """One logged trajectory used by the offline policy."""

    task_text: str
    budget: float
    band: str
    topology: str
    final_reward: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def budget_usd(self) -> float:
        """Alias used by callers that prefer explicit units."""
        return self.budget


@dataclass(frozen=True)
class ContextReward:
    """Complete held-out reward row: one state, four arm rewards."""

    context_id: str
    task_text: str
    budget: float
    band: str
    rewards: dict[str, float]


def normalize_band(band: str | BudgetBand) -> str:
    """Normalize Phase 1 budget band labels; rejects unknown bands."""
    raw = band.value if isinstance(band, BudgetBand) else band
    key = raw.strip().lower().replace("-", "_")
    key = _BAND_ALIASES.get(key, key)
    if key not in BANDS:
        known = ", ".join(BANDS)
        raise ValueError(f"unknown budget band {band!r}; known: {known}")
    return key


def sample_context_id(sample: RolloutSample) -> str:
    raw = sample.meta.get("context_id")
    if isinstance(raw, str) and raw:
        return raw
    return _STRATUM_SEPARATOR.join(
        (sample.task_text, repr(sample.budget), sample.band)
    )


def group_by_context(samples: Sequence[RolloutSample]) -> dict[str, list[RolloutSample]]:
    groups: dict[str, list[RolloutSample]] = {}
    for sample in samples:
        groups.setdefault(sample_context_id(sample), []).append(sample)
    return groups


def mean_arm_rewards(samples: Sequence[RolloutSample]) -> dict[str, float]:
    """Mean final_reward per topology over the supplied rows."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for sample in samples:
        sums[sample.topology] = sums.get(sample.topology, 0.0) + sample.final_reward
        counts[sample.topology] = counts.get(sample.topology, 0) + 1
    return {arm: sums[arm] / counts[arm] for arm in sums}


def context_reward_matrix(samples: Sequence[RolloutSample]) -> list[ContextReward]:
    """Build complete per-context arm reward rows for honest held-out scoring.

    Raises ``ValueError`` if any context lacks one of the four paper arms or if
    rows sharing a context id disagree on task/budget/band.
    """
    groups = group_by_context(list(samples))
    out: list[ContextReward] = []
    for cid, rows in groups.items():
        if not rows:
            continue
        first = rows[0]
        for row in rows[1:]:
            if (row.task_text, row.budget, row.band) != (
                first.task_text,
                first.budget,
                first.band,
            ):
                raise ValueError(f"inconsistent state for context {cid!r}")
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for row in rows:
            if row.topology not in TOPOLOGY_ARMS:
                raise ValueError(
                    f"context {cid!r} has unknown topology {row.topology!r}; "
                    f"known: {', '.join(TOPOLOGY_ARMS)}"
                )
            sums[row.topology] = sums.get(row.topology, 0.0) + row.final_reward
            counts[row.topology] = counts.get(row.topology, 0) + 1
        missing = [arm for arm in TOPOLOGY_ARMS if arm not in sums]
        if missing:
            raise ValueError(
                f"context {cid!r} missing arm(s): {', '.join(missing)} "
                "(complete arm matrix required for held-out evaluation)"
            )
        rewards = {arm: sums[arm] / counts[arm] for arm in TOPOLOGY_ARMS}
        out.append(
            ContextReward(
                context_id=cid,
                task_text=first.task_text,
                budget=first.budget,
                band=first.band,
                rewards=rewards,
            )
        )
    return out


def train_validation_split(
    samples: Sequence[RolloutSample],
    validation_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[list[RolloutSample], list[RolloutSample]]:
    """Split by context id so no trajectory leaks across train/validation.

    If every context declares a ``meta["stratum"]`` (e.g. category×band in the
    synthetic dataset) with at least two contexts, each stratum contributes at
    least one validation context.  Otherwise a deterministic shuffled split is
    used.  Row order within each side is preserved.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if not samples:
        raise ValueError("cannot split an empty dataset")

    groups = group_by_context(list(samples))
    context_ids = list(groups)
    if len(context_ids) < 2:
        raise ValueError("need at least 2 contexts for a held-out split")

    strata: dict[str, list[str]] = {}
    for cid in context_ids:
        meta = groups[cid][0].meta
        stratum_raw = meta.get("stratum")
        stratum = stratum_raw if isinstance(stratum_raw, str) and stratum_raw else "all"
        strata.setdefault(stratum, []).append(cid)

    rng = random.Random(seed)
    val_ids: set[str] = set()
    can_stratify = all(len(ids) >= 2 for ids in strata.values())
    if can_stratify:
        for stratum in sorted(strata):
            ids = list(strata[stratum])
            rng.shuffle(ids)
            n_val = max(1, min(len(ids) - 1, round(len(ids) * validation_fraction)))
            val_ids.update(ids[:n_val])
    else:
        shuffled = list(context_ids)
        rng.shuffle(shuffled)
        n_val = max(1, min(len(shuffled) - 1, round(len(shuffled) * validation_fraction)))
        val_ids.update(shuffled[:n_val])

    train_rows = [s for s in samples if sample_context_id(s) not in val_ids]
    val_rows = [s for s in samples if sample_context_id(s) in val_ids]
    if not train_rows or not val_rows:
        raise ValueError("split produced an empty train or validation partition")
    return train_rows, val_rows


# ---------------------------------------------------------------------------
# Synthetic scripted rollouts with known outcomes
# ---------------------------------------------------------------------------

_SYNTH_BUDGETS: tuple[float, ...] = (1.00, 1.20, 1.50, 2.00, 3.00, 10.00)
_SYNTH_CATEGORIES: tuple[str, ...] = ("math", "code", "research")
_SYNTH_COSTS: dict[str, dict[str, float]] = {
    "math": {
        "linear": 0.55,
        "star": 0.90,
        "feedback": 1.00,
        "planner_driven": 1.80,
    },
    "code": {
        "linear": 0.35,
        "star": 0.80,
        "feedback": 1.20,
        "planner_driven": 1.90,
    },
    "research": {
        "linear": 0.50,
        "star": 0.75,
        "feedback": 1.25,
        "planner_driven": 2.00,
    },
}
_SYNTH_OK: dict[tuple[str, str], frozenset[str]] = {
    ("healthy", "math"): frozenset({"feedback", "planner_driven"}),
    ("healthy", "code"): frozenset({"linear", "star", "feedback"}),
    ("healthy", "research"): frozenset({"star", "feedback", "planner_driven"}),
    ("tier_downgrade", "math"): frozenset({"linear", "star"}),
    ("tier_downgrade", "code"): frozenset({"linear", "star"}),
    ("tier_downgrade", "research"): frozenset({"star", "feedback"}),
    ("structural", "math"): frozenset({"linear"}),
    ("structural", "code"): frozenset({"linear"}),
    ("structural", "research"): frozenset({"linear"}),
    ("critical", "math"): frozenset({"linear"}),
    ("critical", "code"): frozenset({"linear"}),
    ("critical", "research"): frozenset({"linear"}),
}
_SYNTH_VIA_THRESHOLD = 0.75  # can start below nominal cost; overflow is penalized
_TASK_TEMPLATES: dict[str, tuple[str, ...]] = {
    "math": (
        "Solve this math problem step by step: compute 17 * 23 and explain the arithmetic.",
        "Calculate the math answer: a train travels 60 mph for 2 hours; show your reasoning.",
        "Work through the math equation 3x + 7 = 22 and verify the solution.",
    ),
    "code": (
        "Write a Python function that returns the reverse of a string.",
        "Implement a code function to sum all even numbers in a list.",
        "Create a Python script that checks whether a number is prime.",
    ),
    "research": (
        "Explain and compare how TCP and UDP differ in network communication.",
        "Research and summarize the main trade-offs between solar and wind power.",
        "Describe and compare two approaches to database indexing.",
    ),
}


def build_synthetic_dataset(
    seed: int = 0,
    reward_params: RewardHyperparams | None = None,
) -> list[RolloutSample]:
    """Deterministic synthetic rollouts with known, auditable arm outcomes.

    Math at healthy budget favors Feedback, coding favors Linear, research
    favors Star, while tight/critical bands collapse to Linear.  As budgets
    rise, topologies cross viability and overflow thresholds, creating a
    learnable log-budget signal.  Every context contains all four arms so the
    held-out composite reward can be evaluated without importance sampling.
    """
    params = reward_params if reward_params is not None else RewardHyperparams.from_settings()
    offset = seed % 3
    rows: list[RolloutSample] = []
    for cat_index, category in enumerate(_SYNTH_CATEGORIES):
        templates = _TASK_TEMPLATES[category]
        for band_index, band in enumerate(BANDS):
            feasible = _SYNTH_OK[(band, category)]
            for budget_index, budget in enumerate(_SYNTH_BUDGETS):
                template_index = (offset + cat_index + band_index + budget_index) % len(templates)
                task_text = templates[template_index]
                cid = f"synth:{category}:{band}:{budget_index}"
                for topology in TOPOLOGY_ARMS:
                    cost = _SYNTH_COSTS[category][topology]
                    viable = topology in feasible and budget >= _SYNTH_VIA_THRESHOLD * cost
                    breakdown: RewardBreakdown = compute_reward(
                        success=viable,
                        actual_cost_usd=cost,
                        budget_usd=budget,
                        params=params,
                    )
                    meta: dict[str, Any] = {
                        "context_id": cid,
                        "stratum": f"{category}:{band}",
                        "category": category,
                        "source": "synthetic",
                        "success": viable,
                        "actual_cost_usd": cost,
                        "nominal_cost_usd": cost,
                        "viability_budget_usd": _SYNTH_VIA_THRESHOLD * cost,
                        "qualitatively_feasible": topology in feasible,
                        "overflow": breakdown.overflow,
                    }
                    rows.append(
                        RolloutSample(
                            task_text=task_text,
                            budget=budget,
                            band=band,
                            topology=topology,
                            final_reward=breakdown.total,
                            meta=meta,
                        )
                    )
    return rows


# ---------------------------------------------------------------------------
# Recording / serialization (Phase 6 benchmark dry runs, archive fallback)
# ---------------------------------------------------------------------------


def record_rollout(
    *,
    task_text: str,
    budget: float,
    band: str | BudgetBand,
    topology: str,
    result: RunResult,
    success: bool,
    reward_params: RewardHyperparams | None = None,
    context_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> RolloutSample:
    """Record one real execution as a dataset row using realized spend."""
    budget_norm = normalize_band(band)
    if topology not in TOPOLOGY_ARMS:
        raise ValueError(f"unknown topology {topology!r}; known: {', '.join(TOPOLOGY_ARMS)}")
    params = reward_params if reward_params is not None else RewardHyperparams.from_settings()
    actual_cost = float(result.total_cost_usd)
    breakdown = compute_reward(success, actual_cost, budget, params=params)
    row_meta: dict[str, Any] = dict(meta or {})
    row_meta.update(
        {
            "success": bool(success),
            "actual_cost_usd": actual_cost,
            "overflow": breakdown.overflow,
            "result_status": result.status,
            "result_initial_topology": result.topology,
            "result_final_topology": result.final_topology,
            "degradation_count": len(result.degradations),
            "source": row_meta.get("source", "rollout"),
        }
    )
    if context_id is not None:
        row_meta["context_id"] = context_id
    return RolloutSample(
        task_text=task_text,
        budget=float(budget),
        band=budget_norm,
        topology=topology,
        final_reward=breakdown.total,
        meta=row_meta,
    )


def save_rollout_log(path: str | Path, samples: Sequence[RolloutSample]) -> Path:
    """Write JSONL rows; parent directories are created."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for sample in samples:
            payload = {
                "task_text": sample.task_text,
                "budget": sample.budget,
                "band": sample.band,
                "topology": sample.topology,
                "final_reward": sample.final_reward,
                "meta": sample.meta,
            }
            fh.write(json.dumps(payload, sort_keys=True) + "\n")
    return target


def _sample_from_record(record: dict[str, Any]) -> RolloutSample:
    task = record.get("task_text", record.get("task"))
    budget = record.get("budget", record.get("budget_usd"))
    band = record.get("band", record.get("budget_band"))
    topology = record.get("topology", record.get("selected_topology"))
    reward = record.get("final_reward", record.get("reward"))
    if not isinstance(task, str) or not task.strip():
        raise TypeError("rollout record missing task_text")
    if not isinstance(budget, (int, float)) or isinstance(budget, bool):
        raise TypeError("rollout record missing numeric budget")
    if not isinstance(band, str):
        raise TypeError("rollout record missing band")
    if not isinstance(topology, str):
        raise TypeError("rollout record missing topology")
    if not isinstance(reward, (int, float)) or isinstance(reward, bool):
        raise TypeError("rollout record missing numeric final_reward")
    meta_raw = record.get("meta", {})
    meta = dict(meta_raw) if isinstance(meta_raw, dict) else {}
    return RolloutSample(
        task_text=task,
        budget=float(budget),
        band=normalize_band(band),
        topology=topology.strip().lower(),
        final_reward=float(reward),
        meta=meta,
    )


def load_rollout_log(path: str | Path) -> list[RolloutSample]:
    """Load JSONL (one record per line) or a JSON array of records."""
    source = Path(path)
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        return []
    records: list[Any]
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError(f"{source}: expected a JSON array")
        records = parsed
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            records = [json.loads(line) for line in lines]
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}: invalid JSONL: {exc}") from exc
    out: list[RolloutSample] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"{source}: record {index} is not an object")
        out.append(_sample_from_record(record))
    return out


def load_archive_rollouts(path: str | Path | None = None) -> list[RolloutSample]:
    """Best-effort optional loader for v1 archive JSON/JSONL run logs.

    No v1 rollout log is present in this rebuild's archive; missing files or
    unparseable/legacy-arm rows are skipped rather than failing Phase 5.
    """
    candidates: list[Path]
    if path is None:
        candidates = [
            Path("archive") / "rl_rollouts.jsonl",
            Path("archive") / "rl_logs.jsonl",
        ]
    else:
        p = Path(path)
        candidates = [p] if p.is_file() else sorted(p.rglob("*.jsonl")) if p.exists() else []

    rows: list[RolloutSample] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            loaded = load_rollout_log(candidate)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        rows.extend(
            row
            for row in loaded
            if row.topology in TOPOLOGY_ARMS and row.band in BANDS
        )
    return rows


def rescore_dataset(
    samples: Sequence[RolloutSample],
    params: RewardHyperparams,
) -> list[RolloutSample]:
    """Recompute Eq.5 rewards from meta success/spend (for reward ablations)."""
    out: list[RolloutSample] = []
    for sample in samples:
        success_raw = sample.meta.get("success")
        cost_raw = sample.meta.get("actual_cost_usd")
        if not isinstance(success_raw, bool):
            raise TypeError("rescore_dataset requires meta['success'] as bool")
        if not isinstance(cost_raw, (int, float)) or isinstance(cost_raw, bool):
            raise TypeError("rescore_dataset requires meta['actual_cost_usd'] as a number")
        breakdown = compute_reward(
            success_raw,
            float(cost_raw),
            sample.budget,
            params=params,
        )
        new_meta = dict(sample.meta)
        new_meta["overflow"] = breakdown.overflow
        out.append(replace(sample, final_reward=breakdown.total, meta=new_meta))
    return out
