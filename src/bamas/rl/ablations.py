"""Cheap, logged ablations for Phase 5 (plan line 174)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .dataset import RolloutSample, rescore_dataset, train_validation_split
from .policy import PolicyConfig, baseline_val_rewards, train_policy
from .reward import RewardHyperparams


@dataclass(frozen=True)
class AblationResult:
    name: str
    val_expected_reward: float
    uniform_val_expected_reward: float
    greedy_val_expected_reward: float
    greedy_arm: str
    best_epoch: int | None
    entropy_beta: float | None
    cost_reward: bool | None
    checkpoint_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "val_expected_reward": self.val_expected_reward,
            "uniform_val_expected_reward": self.uniform_val_expected_reward,
            "greedy_val_expected_reward": self.greedy_val_expected_reward,
            "greedy_arm": self.greedy_arm,
            "best_epoch": self.best_epoch,
            "entropy_beta": self.entropy_beta,
            "cost_reward": self.cost_reward,
            "checkpoint_path": self.checkpoint_path,
        }


def run_ablations(
    dataset: Sequence[RolloutSample],
    config: PolicyConfig | None = None,
    *,
    log_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    reward_params: RewardHyperparams | None = None,
) -> list[AblationResult]:
    """Run full policy + no-entropy + no-cost-reward + two baselines.

    All trained variants share the same deterministic context-group split.
    Baselines are evaluated on the same held-out arm matrix.  If ``log_path``
    is supplied, the results are written as JSON for audit/reproduction.
    """
    cfg = config if config is not None else PolicyConfig()
    rows = list(dataset)
    if not rows:
        raise ValueError("ablation dataset is empty")
    train_rows, val_rows = train_validation_split(
        rows, validation_fraction=cfg.validation_fraction, seed=cfg.seed
    )

    base_reward = (
        reward_params if reward_params is not None else RewardHyperparams.from_settings()
    )
    uniform_val, greedy_val, greedy_arm = baseline_val_rewards(train_rows, val_rows)

    results: list[AblationResult] = []

    full = train_policy(
        train_rows,
        cfg,
        validation_dataset=val_rows,
        checkpoint_path=checkpoint_path,
    )
    results.append(
        AblationResult(
            name="full",
            val_expected_reward=full.best_val_expected_reward,
            uniform_val_expected_reward=full.uniform_val_expected_reward,
            greedy_val_expected_reward=full.greedy_val_expected_reward,
            greedy_arm=full.greedy_arm,
            best_epoch=full.best_epoch,
            entropy_beta=cfg.entropy_beta,
            cost_reward=True,
            checkpoint_path=full.checkpoint_path,
        )
    )

    no_entropy = train_policy(
        train_rows,
        replace(cfg, entropy_beta=0.0),
        validation_dataset=val_rows,
    )
    results.append(
        AblationResult(
            name="no_entropy",
            val_expected_reward=no_entropy.best_val_expected_reward,
            uniform_val_expected_reward=no_entropy.uniform_val_expected_reward,
            greedy_val_expected_reward=no_entropy.greedy_val_expected_reward,
            greedy_arm=no_entropy.greedy_arm,
            best_epoch=no_entropy.best_epoch,
            entropy_beta=0.0,
            cost_reward=True,
        )
    )

    no_cost_params = base_reward.without_cost_reward()
    no_cost_train = rescore_dataset(train_rows, no_cost_params)
    no_cost_val = rescore_dataset(val_rows, no_cost_params)
    no_cost_uniform, no_cost_greedy, no_cost_greedy_arm = baseline_val_rewards(
        no_cost_train, no_cost_val
    )
    no_cost = train_policy(
        no_cost_train,
        cfg,
        validation_dataset=no_cost_val,
    )
    results.append(
        AblationResult(
            name="no_cost_reward",
            val_expected_reward=no_cost.best_val_expected_reward,
            uniform_val_expected_reward=no_cost_uniform,
            greedy_val_expected_reward=no_cost_greedy,
            greedy_arm=no_cost_greedy_arm,
            best_epoch=no_cost.best_epoch,
            entropy_beta=cfg.entropy_beta,
            cost_reward=False,
        )
    )

    results.append(
        AblationResult(
            name="uniform_random",
            val_expected_reward=uniform_val,
            uniform_val_expected_reward=uniform_val,
            greedy_val_expected_reward=greedy_val,
            greedy_arm=greedy_arm,
            best_epoch=None,
            entropy_beta=None,
            cost_reward=None,
        )
    )
    results.append(
        AblationResult(
            name="greedy_strongest",
            val_expected_reward=greedy_val,
            uniform_val_expected_reward=uniform_val,
            greedy_val_expected_reward=greedy_val,
            greedy_arm=greedy_arm,
            best_epoch=None,
            entropy_beta=None,
            cost_reward=None,
        )
    )

    if log_path is not None:
        target = Path(log_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": cfg.as_dict(),
            "reward_params": base_reward.as_dict(),
            "results": [r.as_dict() for r in results],
        }
        target.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    return results
