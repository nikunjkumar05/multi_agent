from bamas.arena import assign_tiers, rank_pool, tier_number


def test_rank_pool_best_first():
    ranked = rank_pool(["gpt-4.1-nano", "deepseek-v3"])
    assert ranked[0] == "deepseek-v3"  # higher Arena score ranks first


def test_assign_tiers_dense_and_best_is_a1():
    tiers = assign_tiers(["gpt-4.1-nano", "deepseek-v3"])
    assert tiers["deepseek-v3"] == "A1"
    assert tiers["gpt-4.1-nano"] == "A2"
    assert tier_number(tiers["deepseek-v3"]) < tier_number(tiers["gpt-4.1-nano"])


def test_unknown_models_rank_last_and_deterministic():
    a = assign_tiers(["unknown-xyz", "deepseek-v3"])
    b = assign_tiers(["unknown-xyz", "deepseek-v3"])
    assert a == b
    assert a["unknown-xyz"] == "A2"