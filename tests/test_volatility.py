from __future__ import annotations

import pytest

from reflexmesh.policies.volatility import RevisionHazardModel


def test_unseen_dependency_is_uncertain_and_can_trigger_bounded_deliberation():
    model = RevisionHazardModel()
    decision = model.decide(["resource-A"], stale_loss=1.0, computation_cost=0.25, delay_cost=0.1)
    assert decision.should_deliberate
    assert decision.stale_probability_upper == 1.0
    assert decision.expected_avoided_loss == 1.0
    assert len(decision.unsupported_groups) == 1
    assert decision.unsupported_groups[0] != "resource-A"
    assert len(decision.unsupported_groups[0]) == 64


def test_stable_observations_reduce_but_do_not_zero_the_upper_hazard():
    model = RevisionHazardModel()
    for _ in range(200):
        model.observe_window(["resource-A"], [])
    probability, unsupported = model.upper_probability(["resource-A"])
    assert not unsupported
    assert 0 < probability < 0.25
    decision = model.decide(["resource-A"], stale_loss=1.0, computation_cost=0.5, delay_cost=0.1)
    assert not decision.should_deliberate


def test_changed_group_must_be_in_the_action_dependency_frontier():
    model = RevisionHazardModel()
    with pytest.raises(ValueError, match="active dependency frontier"):
        model.observe_window(["resource-A"], ["resource-B"])


def test_incomplete_window_is_not_recorded_as_stability():
    model = RevisionHazardModel()
    model.observe_window(["resource-A"], [], complete=False)
    probability, unsupported = model.upper_probability(["resource-A"])
    assert probability == 1.0 and len(unsupported) == 1


def test_union_bound_does_not_require_independence_and_caps_at_one():
    model = RevisionHazardModel()
    model.observe_window(["resource-A", "resource-B"], ["resource-A", "resource-B"])
    probability, _ = model.upper_probability(["resource-A", "resource-B"])
    assert probability == 1.0


def test_invalid_confidence_costs_groups_and_capacity_are_rejected():
    model = RevisionHazardModel(maximum_groups=1)
    with pytest.raises(ValueError, match="confidence"):
        model.upper_probability(["resource-A"], confidence=1.0)
    with pytest.raises(ValueError, match="finite, nonnegative"):
        model.decide(["resource-A"], stale_loss=float("nan"), computation_cost=0, delay_cost=0)
    with pytest.raises(ValueError, match="nonempty strings"):
        model.observe_window([""], [])
    model.observe_window(["resource-A"], [])
    with pytest.raises(ValueError, match="limit exceeded"):
        model.observe_window(["resource-B"], [])


def test_snapshot_round_trip_is_deterministic_and_validated():
    model = RevisionHazardModel()
    model.observe_window(["resource-A", "resource-B"], ["resource-B"])
    snapshot = model.snapshot()
    assert RevisionHazardModel.from_snapshot(snapshot).snapshot() == snapshot
    keys = sorted(snapshot["windows"])
    invalid = {**snapshot, "changes": {keys[0]: 2, keys[1]: 0}}
    with pytest.raises(ValueError, match="invalid counters"):
        RevisionHazardModel.from_snapshot(invalid)


def test_episode_reset_clears_observations():
    model = RevisionHazardModel()
    model.observe_window(["resource-A"], ["resource-A"])
    model.reset()
    assert model.snapshot()["windows"] == {}
    probability, unsupported = model.upper_probability(["resource-A"])
    assert probability == 1.0 and len(unsupported) == 1
