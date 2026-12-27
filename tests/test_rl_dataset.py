"""Phase 5 — dataset schema, synthetic scripted rollouts, split, logs."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from bamas.budget import BudgetBand
from bamas.models import RunResult
from bamas.rl.dataset import (
    BANDS,
    TOPOLOGY_ARMS,
    RolloutSample,
    build_synthetic_dataset,
    context_reward_matrix,
    group_by_context,
    load_archive_rollouts,
    load_rollout_log,
    mean_arm_rewards,
    normalize_band,
    record_rollout,
    rescore_dataset,
    sample_context_id,
    save_rollout_log,
    train_validation_split,
)
from bamas.rl.reward import RewardHyperparams, compute_reward


def test_synthetic_dataset_schema_complete_matrix_and_known_rewards() -> None:
    ds = build_synthetic_dataset()
    assert len(ds) == 3 * len(BANDS) * 6 * len(TOPOLOGY_ARMS)
    params = RewardHyperparams.from_settings()

    for sample in ds:
        assert sample.task_text
        assert sample.budget > 0
        assert sample.band in BANDS
        assert sample.topology in TOPOLOGY_ARMS
        assert sample.meta["success"] in (True, False)
        expected = compute_reward(
            sample.meta["success"],
            sample.meta["actual_cost_usd"],
            sample.budget,
            params=params,
        )
        assert sample.final_reward == pytest.approx(expected.total)
        assert sample.meta["overflow"] is expected.overflow

    contexts = context_reward_matrix(ds)
    assert len(contexts) == 72
    by_id = {c.context_id: c for c in contexts}
    for c in contexts:
        assert tuple(c.rewards) == TOPOLOGY_ARMS
        assert max(c.rewards, key=lambda arm: c.rewards[arm]) != "planner_driven"

    # Known outcomes: healthy math -> Feedback, healthy code -> Linear,
    # healthy research -> Star, critical/tight -> Linear.
    assert max(by_id["synth:math:healthy:4"].rewards, key=by_id["synth:math:healthy:4"].rewards.get) == "feedback"
    assert max(by_id["synth:code:healthy:4"].rewards, key=by_id["synth:code:healthy:4"].rewards.get) == "linear"
    assert max(by_id["synth:research:healthy:4"].rewards, key=by_id["synth:research:healthy:4"].rewards.get) == "star"
    assert max(by_id["synth:math:structural:2"].rewards, key=by_id["synth:math:structural:2"].rewards.get) == "linear"
    assert max(by_id["synth:research:critical:0"].rewards, key=by_id["synth:research:critical:0"].rewards.get) == "linear"
    # Low-budget healthy math is still solved by Feedback at B == its cost.
    assert by_id["synth:math:healthy:0"].rewards["feedback"] == pytest.approx(1.0)


def test_synthetic_dataset_is_deterministic_and_seedable() -> None:
    a = build_synthetic_dataset(seed=0)
    b = build_synthetic_dataset(seed=0)
    c = build_synthetic_dataset(seed=1)
    assert a == b
    assert [s.task_text for s in a] != [s.task_text for s in c]
    assert [s.final_reward for s in a] == [s.final_reward for s in c]


def test_grouping_and_mean_arm_rewards() -> None:
    ds = build_synthetic_dataset()[:8]
    grouped = group_by_context(ds)
    assert sum(len(v) for v in grouped.values()) == len(ds)
    assert sample_context_id(ds[0]) in grouped
    means = mean_arm_rewards(ds)
    assert set(means) == set(TOPOLOGY_ARMS)
    assert mean_arm_rewards([]) == {}


def test_context_matrix_requires_all_four_arms_and_consistent_state() -> None:
    ds = build_synthetic_dataset()
    target_id = "synth:math:healthy:3"
    missing_feedback = [
        s for s in ds if not (sample_context_id(s) == target_id and s.topology == "feedback")
    ]
    with pytest.raises(ValueError, match="missing arm.*feedback"):
        context_reward_matrix(missing_feedback)

    ctx_rows = [s for s in ds if sample_context_id(s) == target_id]
    ctx_rows[0] = replace(ctx_rows[0], budget=ctx_rows[0].budget + 0.01)
    with pytest.raises(ValueError, match="inconsistent state"):
        context_reward_matrix(ctx_rows)


def test_train_validation_split_is_deterministic_grouped_and_stratified() -> None:
    ds = build_synthetic_dataset()
    train_a, val_a = train_validation_split(ds, validation_fraction=0.25, seed=0)
    train_b, val_b = train_validation_split(ds, validation_fraction=0.25, seed=0)
    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) + len(val_a) == len(ds)
    train_ids = set(group_by_context(train_a))
    val_ids = set(group_by_context(val_a))
    assert train_ids.isdisjoint(val_ids)

    # Every category x band stratum contributes one held-out context.
    val_strata = {
        rows[0].meta["stratum"] for rows in group_by_context(val_a).values()
    }
    assert len(val_strata) == 12
    assert len(context_reward_matrix(val_a)) == 24


def test_train_validation_split_unstratified_fallback_and_errors() -> None:
    rows = [
        RolloutSample(f"task {i}", 1.0, "healthy", arm, 0.0, {"context_id": f"c{i}"})
        for i in range(6)
        for arm in TOPOLOGY_ARMS
    ]
    train, val = train_validation_split(rows, 0.5, seed=4)
    assert set(group_by_context(train)).isdisjoint(group_by_context(val))
    assert len(group_by_context(val)) == 3

    with pytest.raises(ValueError):
        train_validation_split([], 0.25, seed=0)
    with pytest.raises(ValueError):
        train_validation_split(rows, 0.0, seed=0)
    with pytest.raises(ValueError):
        train_validation_split(rows, 1.0, seed=0)
    with pytest.raises(ValueError):
        train_validation_split(rows[:4], 0.25, seed=0)


def test_normalize_band_aliases_and_enum() -> None:
    assert normalize_band("HEALTHY") == "healthy"
    assert normalize_band("structural_degrade") == "structural"
    assert normalize_band("tier-downgrade") == "tier_downgrade"
    assert normalize_band(BudgetBand.CRITICAL) == "critical"
    with pytest.raises(ValueError):
        normalize_band("unknown")


def test_record_rollout_uses_realized_result_cost_and_metadata() -> None:
    result = RunResult(
        task="t",
        topology="linear",
        status="completed",
        final_answer="ans",
        steps=[],
        total_cost_usd=0.25,
        total_tokens=123,
        final_topology="linear",
    )
    sample = record_rollout(
        task_text="Write code",
        budget=1.0,
        band=BudgetBand.HEALTHY,
        topology="linear",
        result=result,
        success=True,
        context_id="ctx-1",
        meta={"source": "benchmark"},
    )
    assert sample.budget == 1.0
    assert sample.band == "healthy"
    assert sample.topology == "linear"
    assert sample.final_reward == pytest.approx(1.75)
    assert sample.meta["success"] is True
    assert sample.meta["actual_cost_usd"] == pytest.approx(0.25)
    assert sample.meta["result_status"] == "completed"
    assert sample.meta["result_final_topology"] == "linear"
    assert sample.meta["context_id"] == "ctx-1"
    assert sample.meta["source"] == "benchmark"

    with pytest.raises(ValueError):
        record_rollout(
            task_text="t",
            budget=1.0,
            band="healthy",
            topology="warp",
            result=result,
            success=True,
        )


def test_save_and_load_rollout_log_roundtrip_jsonl_and_json_array(tmp_path: Path) -> None:
    ds = build_synthetic_dataset()[:4]
    path = tmp_path / "nested" / "rollouts.jsonl"
    saved = save_rollout_log(path, ds)
    assert saved == path
    loaded = load_rollout_log(path)
    assert loaded == ds

    array_path = tmp_path / "rollouts.json"
    array_path.write_text(
        json.dumps(
            [
                {
                    "task": s.task_text,
                    "budget_usd": s.budget,
                    "budget_band": s.band,
                    "selected_topology": s.topology,
                    "reward": s.final_reward,
                    "meta": s.meta,
                }
                for s in ds
            ]
        ),
        encoding="utf-8",
    )
    assert load_rollout_log(array_path) == ds
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    assert load_rollout_log(tmp_path / "empty.jsonl") == []


def test_load_rollout_log_rejects_malformed_records(tmp_path: Path) -> None:
    bad_type = tmp_path / "bad_type.jsonl"
    bad_type.write_text(json.dumps({"task": "t", "budget": "ten"}) + "\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_rollout_log(bad_type)

    not_object = tmp_path / "not_object.json"
    not_object.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(TypeError):
        load_rollout_log(not_object)

    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSONL"):
        load_rollout_log(bad_json)


def test_archive_loader_is_optional_and_filters_legacy_arms(tmp_path: Path) -> None:
    assert load_archive_rollouts(tmp_path / "missing.jsonl") == []
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    # No archive rollout logs exist in the rebuild by default.
    assert load_archive_rollouts(archive_dir) == []

    log = archive_dir / "v1.jsonl"
    rows = [
        {
            "task_text": "paper arm",
            "budget": 1.0,
            "band": "healthy",
            "topology": "feedback",
            "final_reward": 1.2,
            "meta": {"source": "v1"},
        },
        {
            "task_text": "legacy arm",
            "budget": 1.0,
            "band": "healthy",
            "topology": "single",
            "final_reward": 1.2,
        },
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_archive_rollouts(archive_dir)
    assert len(loaded) == 1
    assert loaded[0].topology == "feedback"

    (archive_dir / "broken.jsonl").write_text("{oops\n", encoding="utf-8")
    assert len(load_archive_rollouts(archive_dir)) == 1


def test_rescore_dataset_recomputes_from_meta_and_requires_metadata() -> None:
    sample = next(
        s
        for s in build_synthetic_dataset()
        if s.meta["success"] is True and s.meta["overflow"] is False
    )
    no_cost = RewardHyperparams.from_settings().without_cost_reward()
    rescored = rescore_dataset([sample], no_cost)[0]
    assert rescored.final_reward == pytest.approx(1.0)
    assert rescored.meta["success"] is sample.meta["success"]
    assert rescored.meta["overflow"] is False

    with pytest.raises(TypeError):
        rescore_dataset(
            [RolloutSample("t", 1.0, "healthy", "linear", 0.0, {})],
            no_cost,
        )
    with pytest.raises(TypeError):
        rescore_dataset(
            [RolloutSample("t", 1.0, "healthy", "linear", 0.0, {"success": True})],
            no_cost,
        )
