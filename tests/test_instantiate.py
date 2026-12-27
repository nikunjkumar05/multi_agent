from bamas.ilp import provision
from bamas.instantiate import assign_roles

TEST_ARENA = {"cheap": 1000.0, "mid": 1200.0, "frontier": 1400.0}
TEST_TABLE = {"cheap": (10.0, 30.0), "mid": (100.0, 300.0), "frontier": (500.0, 1500.0)}


def slots(topology):
    prov = provision(["cheap", "mid", "frontier"], 1.5, t_out=0,
                     slots_per_model=1, price_table=TEST_TABLE, arena_scores=TEST_ARENA)
    return assign_roles(prov.selected, topology)


def test_linear_and_star_all_executors():
    for topo in ("linear", "star"):
        assert [s.role for s in slots(topo)] == ["executor"] * 3


def test_feedback_top_slot_is_critic():
    s = slots("feedback")
    assert s[0].role == "critic" and s[0].tier_index == 1   # strongest audits
    assert [x.role for x in s[1:]] == ["executor", "executor"]


def test_planner_driven_roles():
    assert [s.role for s in slots("planner_driven")] == ["planner", "critic", "executor"]


def test_instances_expanded_and_winner_takes_all_slots():
    prov = provision(["cheap", "frontier"], 0.5, t_out=0, slots_per_model=2,
                     price_table=TEST_TABLE, arena_scores=TEST_ARENA)
    s = assign_roles(prov.selected, "linear")
    assert len(s) == 2 and all(x.model == "frontier" for x in s)


def test_unknown_topology_raises():
    import pytest
    with pytest.raises(ValueError):
        slots("singularity")