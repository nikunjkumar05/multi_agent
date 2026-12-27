"""Phase 5 — policy features, REINFORCE training, checkpointing, band shift."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bamas.budget import BudgetBand
from bamas.execute import _TOPOLOGIES
from bamas.rl.dataset import (
    BANDS,
    TOPOLOGY_ARMS,
    RolloutSample,
    build_synthetic_dataset,
    context_reward_matrix,
    sample_context_id,
    train_validation_split,
)
from bamas.rl.policy import (
    Policy,
    PolicyConfig,
    TrainingResult,
    baseline_val_rewards,
    clear_policy_cache,
    evaluate_policy,
    greedy_strongest_arm,
    hashed_bow_embedding,
    load_or_train_policy,
    train_policy,
)

MATH_TASK = "Solve this math problem step by step: compute 17 * 23 and explain the arithmetic."
CODE_TASK = "Write a Python function that returns the reverse of a string."
RESEARCH_TASK = "Explain and compare how TCP and UDP differ in network communication."


@pytest.fixture(scope="module")
def synthetic_dataset() -> list[RolloutSample]:
    return build_synthetic_dataset()


@pytest.fixture(scope="module")
def trained(synthetic_dataset: list[RolloutSample]) -> TrainingResult:
    return train_policy(synthetic_dataset, PolicyConfig())


def test_arms_are_exactly_the_four_paper_topologies_including_feedback() -> None:
    assert TOPOLOGY_ARMS == ("linear", "star", "feedback", "planner_driven")
    assert len(TOPOLOGY_ARMS) == 4
    assert "feedback" in TOPOLOGY_ARMS
    assert _TOPOLOGIES == TOPOLOGY_ARMS
    assert Policy.arms == TOPOLOGY_ARMS
    # v1 regression arms that must not leak into the rebuilt policy.
    for legacy in ("single", "pipeline", "supervisor", "fanout", "ensemble"):
        assert legacy not in TOPOLOGY_ARMS


def test_policy_config_validation() -> None:
    with pytest.raises(ValueError):
        PolicyConfig(embedding_dim=0)
    with pytest.raises(ValueError):
        PolicyConfig(hidden_dim=0)
    with pytest.raises(ValueError):
        PolicyConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        PolicyConfig(epochs=0)
    with pytest.raises(ValueError):
        PolicyConfig(entropy_beta=-0.1)
    with pytest.raises(ValueError):
        PolicyConfig(validation_fraction=0.0)
    with pytest.raises(ValueError):
        PolicyConfig(validation_fraction=1.0)


def test_hashed_bow_embedding_deterministic_normalized_and_empty() -> None:
    a = hashed_bow_embedding("Write a Python function", 32)
    b = hashed_bow_embedding("Write a Python function", 32)
    assert a.shape == (32,)
    assert np.array_equal(a, b)
    assert float(np.linalg.norm(a)) == pytest.approx(1.0)
    assert np.all(a >= 0.0)
    assert not np.array_equal(a, hashed_bow_embedding("Solve a math equation", 32))
    empty = hashed_bow_embedding("", 32)
    assert np.all(empty == 0.0)


def test_feature_vector_layout_log_budget_and_band_one_hot() -> None:
    cfg = PolicyConfig(embedding_dim=8, hidden_dim=4, seed=3)
    policy = Policy(cfg)
    x = policy.feature_vector("Write Python code", 10.0, "healthy")
    assert x.shape == (8 + 1 + len(BANDS),)
    assert np.allclose(x[:8], hashed_bow_embedding("Write Python code", 8))
    assert x[8] == pytest.approx(math.log(10.0))
    assert np.array_equal(x[9:], np.array([1.0, 0.0, 0.0, 0.0]))

    crit = policy.feature_vector("Write Python code", 10.0, "critical")
    assert np.array_equal(crit[9:], np.array([0.0, 0.0, 0.0, 1.0]))
    enum_crit = policy.feature_vector("Write Python code", 10.0, BudgetBand.CRITICAL)
    assert np.array_equal(crit, enum_crit)
    alias = policy.feature_vector("Write Python code", 10.0, "structural_degrade")
    structural = policy.feature_vector("Write Python code", 10.0, "structural")
    assert np.array_equal(alias, structural)

    with pytest.raises(ValueError):
        policy.feature_vector("t", 0.0, "healthy")
    with pytest.raises(ValueError):
        policy.feature_vector("t", -1.0, "healthy")
    with pytest.raises(ValueError):
        policy.feature_vector("t", 1.0, "not-a-band")


def test_probabilities_are_valid_distribution_and_clone_is_independent() -> None:
    cfg = PolicyConfig(embedding_dim=16, hidden_dim=5, seed=7)
    policy = Policy(cfg)
    probs = policy.probabilities(CODE_TASK, 2.0, "tier_downgrade")
    assert tuple(probs) == TOPOLOGY_ARMS
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(p >= 0.0 for p in probs.values())
    assert policy.select_topology(CODE_TASK, 2.0, "healthy") in TOPOLOGY_ARMS

    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    assert policy.select_topology(CODE_TASK, 2.0, "healthy", deterministic=False, rng=rng_a) == (
        policy.select_topology(CODE_TASK, 2.0, "healthy", deterministic=False, rng=rng_b)
    )

    clone = policy.clone()
    assert np.array_equal(clone.w1, policy.w1)
    assert np.array_equal(clone.w2, policy.w2)
    clone.w2 = clone.w2 + 1.0
    assert not np.array_equal(clone.w2, policy.w2)
    assert np.array_equal(clone.w1, policy.w1)


def test_custom_embedder_hook_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    def embed(text: str) -> list[float]:
        return [
            1.0 if "math" in text.lower() else 0.0,
            1.0 if "python" in text.lower() else 0.0,
            0.5,
            0.25,
        ]

    cfg = PolicyConfig(embedding_dim=4, hidden_dim=3, seed=2)
    policy = Policy(cfg, embedder=embed)
    probs = policy.probs_array("Solve math", 1.5, "healthy")
    assert float(np.sum(probs)) == pytest.approx(1.0)

    path = tmp_path / "custom.json"
    policy.save(path)
    with pytest.raises(ValueError, match="custom-embedder"):
        Policy.load(path)
    loaded = Policy.load(path, embedder=embed)
    assert loaded.state_dict() == policy.state_dict()
    assert np.allclose(loaded.probs_array("Solve math", 1.5, "healthy"), probs)

    bad_shape = Policy(cfg, embedder=lambda _: [1.0, 2.0])
    with pytest.raises(ValueError, match="shape"):
        bad_shape.feature_vector("x", 1.0, "healthy")
    bad_values = Policy(cfg, embedder=lambda _: [float("nan"), 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        bad_values.feature_vector("x", 1.0, "healthy")


def test_default_training_beats_uniform_and_greedy_on_heldout(
    trained: TrainingResult,
    synthetic_dataset: list[RolloutSample],
) -> None:
    assert trained.best_val_expected_reward > trained.greedy_val_expected_reward
    assert trained.best_val_expected_reward > trained.uniform_val_expected_reward
    assert trained.greedy_arm == "linear"
    assert trained.best_epoch >= 1
    assert len(trained.history) == PolicyConfig().epochs
    assert max(e.val_expected_reward for e in trained.history) == pytest.approx(
        trained.best_val_expected_reward
    )

    train_rows, val_rows = train_validation_split(synthetic_dataset, 0.25, 0)
    uniform, greedy, greedy_arm = baseline_val_rewards(train_rows, val_rows)
    assert uniform == pytest.approx(trained.uniform_val_expected_reward)
    assert greedy == pytest.approx(trained.greedy_val_expected_reward)
    assert greedy_arm == trained.greedy_arm == "linear"
    contexts = context_reward_matrix(val_rows)
    manual_greedy = float(np.mean([c.rewards[greedy_arm] for c in contexts]))
    assert greedy == pytest.approx(manual_greedy)

    evaluation = evaluate_policy(trained.policy, val_rows)
    assert evaluation.expected_reward == pytest.approx(trained.best_val_expected_reward)
    assert evaluation.deterministic_reward > trained.greedy_val_expected_reward
    assert evaluation.n_contexts == len(contexts)
    assert evaluation.mean_entropy > 0.0

    p = trained.policy
    assert p.select_topology(MATH_TASK, 1.5, "healthy") == "feedback"
    assert p.select_topology(CODE_TASK, 1.5, "healthy") == "linear"
    assert p.select_topology(RESEARCH_TASK, 1.5, "healthy") == "star"
    assert p.select_topology(MATH_TASK, 1.5, "critical") == "linear"


def test_training_is_reproducible_from_seed_and_checkpoint_roundtrips(
    trained: TrainingResult,
    synthetic_dataset: list[RolloutSample],
    tmp_path: Path,
) -> None:
    path = tmp_path / "policy.json"
    again = train_policy(synthetic_dataset, PolicyConfig(), checkpoint_path=path)
    assert again.history == trained.history
    assert again.best_epoch == trained.best_epoch
    assert again.best_val_expected_reward == trained.best_val_expected_reward
    assert np.array_equal(again.policy.w1, trained.policy.w1)
    assert np.array_equal(again.policy.b1, trained.policy.b1)
    assert np.array_equal(again.policy.w2, trained.policy.w2)
    assert np.array_equal(again.policy.b2, trained.policy.b2)

    loaded = Policy.load(path)
    assert loaded.state_dict() == again.policy.state_dict()
    assert loaded.probabilities(MATH_TASK, 1.5, "healthy") == pytest.approx(
        again.policy.probabilities(MATH_TASK, 1.5, "healthy")
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["arms"] == list(TOPOLOGY_ARMS)
    assert payload["bands"] == list(BANDS)
    assert payload["config"]["seed"] == PolicyConfig().seed
    assert payload["embedding"] == "hashed_bag_of_words"

    other = train_policy(
        synthetic_dataset,
        replace(PolicyConfig(), seed=1, epochs=5, hidden_dim=4),
    )
    base = train_policy(
        synthetic_dataset,
        replace(PolicyConfig(), seed=0, epochs=5, hidden_dim=4),
    )
    assert other.history != base.history


def test_checkpoint_rejects_wrong_arms_and_wrong_shapes(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    Policy(PolicyConfig(embedding_dim=4, hidden_dim=2, seed=1)).save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["arms"] = ["linear", "star", "planner_driven"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="arms must be exactly"):
        Policy.load(path)

    payload["arms"] = list(TOPOLOGY_ARMS)
    payload["weights"]["w2"] = [[0.0] * len(TOPOLOGY_ARMS)]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="weight 'w2' has shape"):
        Policy.load(path)


def test_fixed_task_band_and_budget_shift_regression(trained: TrainingResult) -> None:
    """N6/v1 regression: policy must actually condition on budget *and* band."""
    p = trained.policy
    healthy = p.probabilities(MATH_TASK, 1.5, "healthy")
    critical = p.probabilities(MATH_TASK, 1.5, "critical")
    healthy_vec = np.array([healthy[arm] for arm in TOPOLOGY_ARMS])
    critical_vec = np.array([critical[arm] for arm in TOPOLOGY_ARMS])
    assert not np.allclose(healthy_vec, critical_vec)
    assert healthy_vec[np.argmax(healthy_vec)] > 0.5
    assert p.select_topology(MATH_TASK, 1.5, "healthy") == "feedback"
    assert p.select_topology(MATH_TASK, 1.5, "critical") == "linear"
    assert p.select_topology(MATH_TASK, 1.5, BudgetBand.CRITICAL) == "linear"

    # Fixed task and band, different B must shift the distribution (log B feature).
    low_budget = p.probs_array(MATH_TASK, 1.0, "healthy")
    high_budget = p.probs_array(MATH_TASK, 3.0, "healthy")
    assert not np.allclose(low_budget, high_budget, atol=1e-6)
    assert float(np.max(np.abs(low_budget - high_budget))) > 1e-4

    # Fixed task and budget, different band must also shift research choices.
    research_healthy = p.probs_array(RESEARCH_TASK, 1.5, "healthy")
    research_structural = p.probs_array(RESEARCH_TASK, 1.5, "structural")
    assert not np.allclose(research_healthy, research_structural, atol=1e-6)
    assert p.select_topology(RESEARCH_TASK, 1.5, "healthy") == "star"
    assert p.select_topology(RESEARCH_TASK, 1.5, "structural") == "linear"


def test_greedy_baseline_tie_breaks_in_arm_order() -> None:
    rows = [
        RolloutSample(f"task {i}", 1.0, "healthy", arm, 0.0, {"context_id": f"c{i}"})
        for i in range(2)
        for arm in TOPOLOGY_ARMS
    ]
    assert greedy_strongest_arm(rows) == "linear"
    with pytest.raises(ValueError):
        greedy_strongest_arm([])


def test_train_requires_complete_arm_matrix_for_offline_update() -> None:
    ds = build_synthetic_dataset()
    target_id = sample_context_id(ds[0])
    incomplete = [
        s for s in ds if not (sample_context_id(s) == target_id and s.topology == "feedback")
    ]
    with pytest.raises(ValueError, match="missing arm"):
        train_policy(
            incomplete,
            replace(PolicyConfig(), epochs=2, hidden_dim=4),
        )


def test_load_or_train_policy_creates_checkpoint_and_caches(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "policy.json"
    cfg = replace(PolicyConfig(), embedding_dim=8, hidden_dim=4, epochs=15)
    clear_policy_cache()
    try:
        first = load_or_train_policy(path, config=cfg)
        assert path.is_file()
        loaded = Policy.load(path)
        assert loaded.state_dict() == first.state_dict()
        assert loaded.probabilities(MATH_TASK, 1.5, "healthy") == pytest.approx(
            first.probabilities(MATH_TASK, 1.5, "healthy")
        )

        cached = load_or_train_policy(path, config=replace(cfg, epochs=1))
        assert cached is first
        clear_policy_cache()
        reloaded = load_or_train_policy(path)
        assert reloaded.probabilities(MATH_TASK, 1.5, "healthy") == pytest.approx(
            first.probabilities(MATH_TASK, 1.5, "healthy")
        )
    finally:
        clear_policy_cache()
