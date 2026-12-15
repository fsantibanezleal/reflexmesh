from __future__ import annotations

import math

import pytest
from reflexmesh.learning.hazard import fit_hazard_artifact
from reflexmesh.policies.volatility import RevisionHazardModel


def fitted(*, events=0, exposure=1000.0, minimum=1):
    return RevisionHazardModel.fit(
        [("sandbox.read::inspect", exposure, events)] * 20,
        prior_shape=0.5,
        prior_rate_ms=1000.0,
        minimum_training_exposures=minimum,
    )


def test_prediction_is_duration_and_horizon_conditioned():
    short_exposure = fitted(events=1, exposure=1000.0)
    long_exposure = fitted(events=1, exposure=10_000.0)
    short_probability, _ = short_exposure.event_probability(
        "sandbox.read::inspect", horizon_ms=1000.0
    )
    long_probability, _ = long_exposure.event_probability(
        "sandbox.read::inspect", horizon_ms=1000.0
    )
    longer_horizon, _ = short_exposure.event_probability("sandbox.read::inspect", horizon_ms=5000.0)
    assert short_probability > long_probability
    assert longer_horizon > short_probability


def test_gamma_poisson_posterior_predictive_matches_closed_form():
    model = fitted(events=0, exposure=1000.0)
    probability, reason = model.event_probability("sandbox.read::inspect", horizon_ms=500.0)
    expected = 1.0 - (21_000.0 / 21_500.0) ** 0.5
    assert reason is None
    assert probability == pytest.approx(expected, rel=1e-12)


def test_unknown_and_under_supported_contexts_fail_closed():
    model = fitted(minimum=25)
    decision = model.decide(
        "sandbox.write::commit",
        horizon_ms=1000,
        stale_loss=100,
        computation_cost=0,
        delay_cost=0,
    )
    assert not decision.should_deliberate
    assert decision.event_probability is None
    assert decision.fallback_reason == "unknown_context"
    assert not decision.context_supported

    under_supported = RevisionHazardModel.fit(
        [("sandbox.read::inspect", 10.0, 1)], minimum_training_exposures=2
    )
    probability, reason = under_supported.event_probability("sandbox.read::inspect", horizon_ms=5)
    assert probability is None
    assert reason == "insufficient_training_support"


def test_episode_adaptation_is_timed_and_reset_preserves_fitted_artifact():
    model = fitted(events=0)
    before, _ = model.event_probability("sandbox.read::inspect", horizon_ms=1000)
    model.observe_window("sandbox.read::inspect", duration_ms=10_000, event_count=50, complete=True)
    after, _ = model.event_probability("sandbox.read::inspect", horizon_ms=1000)
    assert after > before
    model.reset_episode()
    reset, _ = model.event_probability("sandbox.read::inspect", horizon_ms=1000)
    assert reset == before
    assert len(model.snapshot()["contexts"]) == 1
    assert model.snapshot()["episode_events"] == {}


def test_incomplete_exposure_is_not_recorded():
    model = fitted()
    before = model.to_json()
    model.observe_window("sandbox.read::inspect", duration_ms=1000, event_count=1, complete=False)
    assert model.to_json() == before


def test_unsupported_online_context_does_not_become_training_evidence():
    model = fitted()
    model.observe_window("sandbox.new::invoke", duration_ms=20, event_count=4)
    probability, reason = model.event_probability("sandbox.new::invoke", horizon_ms=1)
    assert probability is None
    assert reason == "unknown_context"
    assert len(model.snapshot()["contexts"]) == 1


def test_decision_prices_event_probability_in_shared_cost_units():
    model = fitted(events=20)
    decision = model.decide(
        "sandbox.read::inspect",
        horizon_ms=1000,
        stale_loss=10,
        computation_cost=0.1,
        delay_cost=0.1,
    )
    assert decision.should_deliberate
    assert decision.expected_avoided_loss == pytest.approx(decision.event_probability * 10)
    assert decision.training_exposures == 20
    assert decision.horizon_ms == 1000


@pytest.mark.parametrize(
    "rows",
    [
        [("ctx", 0, 1)],
        [("ctx", -1, 1)],
        [("ctx", float("nan"), 1)],
        [("ctx", 1, -1)],
        [("", 1, 1)],
    ],
)
def test_fit_rejects_invalid_rows(rows):
    with pytest.raises(ValueError):
        RevisionHazardModel.fit(rows)


def test_runtime_contract_rejects_invalid_horizons_costs_and_exposures():
    model = fitted()
    with pytest.raises(ValueError, match="horizon_ms"):
        model.event_probability("sandbox.read::inspect", horizon_ms=0)
    with pytest.raises(ValueError, match="duration_ms"):
        model.observe_window("sandbox.read::inspect", duration_ms=0, event_count=0)
    with pytest.raises(ValueError, match="event_count"):
        model.observe_window("sandbox.read::inspect", duration_ms=1, event_count=True)
    with pytest.raises(ValueError, match="finite, nonnegative"):
        model.decide(
            "sandbox.read::inspect",
            horizon_ms=1,
            stale_loss=math.nan,
            computation_cost=0,
            delay_cost=0,
        )


def test_snapshot_round_trip_is_deterministic_and_validates_tampering():
    model = fitted(events=2, exposure=4000)
    model.observe_window("sandbox.read::inspect", duration_ms=500, event_count=1)
    snapshot = model.snapshot()
    restored = RevisionHazardModel.from_snapshot(snapshot)
    assert restored.snapshot() == snapshot
    assert restored.to_json() == model.to_json()
    invalid = {**snapshot, "schema_version": 1}
    with pytest.raises(ValueError, match="schema"):
        RevisionHazardModel.from_snapshot(invalid)
    invalid_contexts = {**snapshot, "contexts": {"bad": {}}}
    with pytest.raises(ValueError, match="SHA-256"):
        RevisionHazardModel.from_snapshot(invalid_contexts)


def test_training_artifact_enforces_family_split_and_binds_provenance():
    records = [
        {
            "family_id": family,
            "episode_id": f"{family}-episode-{index}",
            "context": "sandbox.read::inspect",
            "duration_ms": 1000.0,
            "event_count": index % 2,
            "complete": True,
            "censor_reason": None,
            "source_schema_sha256": "c" * 64,
        }
        for family in ("family-a", "family-d", "family-e")
        for index in range(20)
    ]
    splits = {
        "training_families": ["family-a", "family-d", "family-e"],
        "validation_families": ["family-b"],
        "test_families": ["family-c"],
        "source_revision": "b" * 40,
    }
    model = fit_hazard_artifact(records, splits, minimum_training_exposures=20)
    model.require_training_provenance()
    restored = RevisionHazardModel.from_snapshot(model.snapshot())
    restored.require_training_provenance()
    assert restored.artifact_provenance == model.artifact_provenance
    assert RevisionHazardModel.from_json(model.to_json()).snapshot() == model.snapshot()
    assert model.artifact_provenance["training_row_count"] == 60
    assert model.artifact_provenance["training_episode_count"] == 60
    assert len(model.artifact_provenance["training_data_sha256"]) == 64
    changed_source_rows = [dict(row) for row in records]
    changed_source_rows[0]["source_schema_sha256"] = "d" * 64
    changed_source_model = fit_hazard_artifact(changed_source_rows, splits, minimum_training_exposures=20)
    assert (
        changed_source_model.artifact_provenance["training_data_sha256"]
        != model.artifact_provenance["training_data_sha256"]
    )

    missing_source_schema = {**records[0]}
    del missing_source_schema["source_schema_sha256"]
    with pytest.raises(ValueError, match="source_schema_sha256"):
        fit_hazard_artifact([missing_source_schema], splits)

    contaminated = [*records, {**records[0], "family_id": "family-b"}]
    with pytest.raises(ValueError, match="non-training family"):
        fit_hazard_artifact(contaminated, splits)
    overlap = {**splits, "test_families": ["family-a"]}
    with pytest.raises(ValueError, match="pairwise disjoint"):
        fit_hazard_artifact(records, overlap)


@pytest.mark.parametrize(
    ("changes", "remove", "message"),
    [
        ({"complete": False, "censor_reason": "source_gap"}, (), "incomplete or censored exposure"),
        ({"censor_reason": "source_gap"}, (), "incomplete or censored exposure"),
        ({"complete": None}, (), "complete must be boolean"),
        ({}, ("censor_reason",), "incomplete or censored exposure"),
    ],
)
def test_training_artifact_rejects_censored_or_unproven_exposures(changes, remove, message):
    record = {
        "family_id": "family-a",
        "episode_id": "episode-1",
        "context": "sandbox.read::inspect",
        "duration_ms": 1000.0,
        "event_count": 1,
        "complete": True,
        "censor_reason": None,
        "source_schema_sha256": "c" * 64,
    }
    record.update(changes)
    for field in remove:
        record.pop(field)
    splits = {
        "training_families": ["family-a"],
        "validation_families": ["family-b"],
        "test_families": ["family-c"],
        "source_revision": "b" * 40,
    }
    with pytest.raises(ValueError, match=message):
        fit_hazard_artifact([record], splits, minimum_training_families=1)


def test_low_level_fit_cannot_be_used_as_a_production_m13_artifact():
    model = fitted()
    with pytest.raises(ValueError, match="provenance-bound"):
        model.require_training_provenance()
