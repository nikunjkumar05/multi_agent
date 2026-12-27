"""Phase 5 — cheap logged ablations and baseline comparison."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bamas.rl.ablations import run_ablations
from bamas.rl.dataset import build_synthetic_dataset, train_validation_split
from bamas.rl.policy import Policy, PolicyConfig, train_policy


def test_run_ablations_logs_all_variants_and_uses_same_split(tmp_path: Path) -> None:
    dataset = build_synthetic_dataset()
    cfg = PolicyConfig()
    log_path = tmp_path / "rl_ablations.json"
    checkpoint_path = tmp_path / "policy.json"
    results = run_ablations(
        dataset,
        cfg,
        log_path=log_path,
        checkpoint_path=checkpoint_path,
    )
    by_name = {r.name: r for r in results}
    assert [r.name for r in results] == [
        "full",
        "no_entropy",
        "no_cost_reward",
        "uniform_random",
        "greedy_strongest",
    ]

    # The full policy must beat both fixed baselines on the held-out matrix.
    full = by_name["full"]
    assert full.val_expected_reward > full.greedy_val_expected_reward
    assert full.val_expected_reward > full.uniform_val_expected_reward
    assert full.greedy_arm == "linear"
    assert full.entropy_beta == cfg.entropy_beta
    assert full.cost_reward is True
    assert full.checkpoint_path == str(checkpoint_path)

    train_rows, val_rows = train_validation_split(
        dataset,
        validation_fraction=cfg.validation_fraction,
        seed=cfg.seed,
    )
    expected_full = train_policy(train_rows, cfg, validation_dataset=val_rows)
    assert full.val_expected_reward == pytest.approx(expected_full.best_val_expected_reward)
    saved = Policy.load(checkpoint_path)
    assert saved.state_dict() == expected_full.policy.state_dict()

    assert by_name["no_entropy"].entropy_beta == 0.0
    assert by_name["no_entropy"].best_epoch is not None
    assert by_name["no_cost_reward"].cost_reward is False
    assert by_name["no_cost_reward"].best_epoch is not None
    assert by_name["uniform_random"].best_epoch is None
    assert by_name["uniform_random"].val_expected_reward == pytest.approx(
        full.uniform_val_expected_reward
    )
    assert by_name["greedy_strongest"].val_expected_reward == pytest.approx(
        full.greedy_val_expected_reward
    )

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["config"]["seed"] == cfg.seed
    assert set(payload["reward_params"]) == {
        "w_perf",
        "w_cost",
        "c_succ",
        "c_fail",
        "c_overflow",
        "g",
    }
    assert [row["name"] for row in payload["results"]] == [r.name for r in results]


def test_run_ablations_rejects_empty_dataset() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_ablations([])
