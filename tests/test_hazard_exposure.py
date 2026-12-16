from __future__ import annotations

import json
import uuid

import pytest
from reflexmesh.learning import HazardExposureRecorder
from reflexmesh.learning.hazard import fit_hazard_artifact

SOURCE_SCHEMA = "a" * 64
RESOURCE = "private/path/never-export-this"


class Clock:
    def __init__(self):
        self.value = 1_000_000

    def __call__(self):
        self.value += 10_000_000
        return self.value


def recorder(clock=None):
    return HazardExposureRecorder(SOURCE_SCHEMA, clock_ns=clock or Clock())


def begin(model, window="w1"):
    model.begin(
        window,
        family_id=str(uuid.uuid4()),
        episode_id=str(uuid.uuid4()),
        context="filesystem.read::inspect",
        resources={RESOURCE: 3},
        source_watermarks={"broker": 4},
    )


def test_complete_window_counts_only_exact_revisions_and_redacts_resource_ids():
    model = recorder()
    begin(model)
    model.observe_revision(
        "w1", source_id="broker", source_sequence=5, resource_id=RESOURCE, revision=4
    )
    model.observe_revision(
        "w1", source_id="broker", source_sequence=6, resource_id="unrelated", revision=1
    )
    row = model.finish("w1", source_watermarks={"broker": 6}, outcome_status="completed_verified")
    assert row.complete
    assert row.event_count == 1
    assert row.duration_ms == pytest.approx(30.0)
    training_row = row.to_training_row()
    assert training_row["event_count"] == 1
    assert training_row["complete"] is True
    assert training_row["censor_reason"] is None
    serialized = json.dumps(row.to_dict())
    assert RESOURCE not in serialized
    assert "unrelated" not in serialized
    assert len(row.event_stream_sha256) == 64
    assert model.active_windows == 0


def test_resource_event_digest_cannot_correlate_the_same_resource_across_windows():
    rows = []
    for _ in range(2):
        model = recorder()
        begin(model)
        model.observe_revision(
            "w1", source_id="broker", source_sequence=5, resource_id=RESOURCE, revision=4
        )
        rows.append(
            model.finish("w1", source_watermarks={"broker": 5}, outcome_status="completed_verified")
        )
    assert all(row.complete for row in rows)
    assert rows[0].event_stream_sha256 != rows[1].event_stream_sha256


@pytest.mark.parametrize(
    ("sequence", "revision", "closing", "outcome", "reason"),
    [
        (6, 4, 6, "completed_verified", "sequence_gap_or_duplicate"),
        (5, 6, 5, "completed_verified", "resource_revision_gap_or_duplicate"),
        (5, 4, 6, "completed_verified", "unobserved_source_events"),
        (5, 4, 5, "cancelled_verified", "nonterminal_or_unknown_effect"),
        (5, 4, 5, "effect_unknown", "nonterminal_or_unknown_effect"),
    ],
)
def test_incomplete_or_unverifiable_windows_are_censored(
    sequence, revision, closing, outcome, reason
):
    model = recorder()
    begin(model)
    model.observe_revision(
        "w1", source_id="broker", source_sequence=sequence, resource_id=RESOURCE, revision=revision
    )
    row = model.finish("w1", source_watermarks={"broker": closing}, outcome_status=outcome)
    assert not row.complete
    assert row.censor_reason == reason
    with pytest.raises(ValueError, match="censored"):
        row.to_training_row()


def test_censored_recorder_output_is_refused_by_the_artifact_fitter():
    model = recorder()
    begin(model)
    model.observe_revision(
        "w1", source_id="broker", source_sequence=6, resource_id=RESOURCE, revision=4
    )
    row = model.finish(
        "w1", source_watermarks={"broker": 6}, outcome_status="completed_verified"
    )
    assert row.complete is False
    splits = {
        "training_families": [row.family_id],
        "validation_families": [str(uuid.uuid4())],
        "test_families": [str(uuid.uuid4())],
        "source_revision": "b" * 40,
    }
    with pytest.raises(ValueError, match="incomplete or censored exposure"):
        fit_hazard_artifact([row.to_dict()], splits, minimum_training_families=1)


def test_missing_or_unregistered_event_sources_fail_closed():
    model = recorder()
    begin(model)
    with pytest.raises(ValueError, match="opening watermark"):
        model.observe_revision(
            "w1", source_id="other", source_sequence=1, resource_id=RESOURCE, revision=4
        )
    row = model.finish("w1", source_watermarks={"broker": 4}, outcome_status="completed_verified")
    assert not row.complete and row.censor_reason == "unregistered_source"


def test_duplicate_sequence_and_invalid_inputs_censor_the_active_window():
    model = recorder()
    begin(model)
    model.observe_revision(
        "w1", source_id="broker", source_sequence=5, resource_id=RESOURCE, revision=4
    )
    with pytest.raises(ValueError, match="revision"):
        model.observe_revision(
            "w1", source_id="broker", source_sequence=5, resource_id=RESOURCE, revision=True
        )
    row = model.finish("w1", source_watermarks={"broker": 5}, outcome_status="completed_verified")
    assert not row.complete
    assert row.censor_reason == "sequence_gap_or_duplicate"


def test_window_limits_and_pseudonymous_lineage_contract():
    model = HazardExposureRecorder(SOURCE_SCHEMA, max_active_windows=1)
    begin(model)
    with pytest.raises(ValueError, match="limit"):
        begin(model, "w2")
    with pytest.raises(ValueError, match="UUIDv4"):
        model.begin(
            "bad",
            family_id="family-readable",
            episode_id=str(uuid.uuid4()),
            context="filesystem.read::inspect",
            resources={RESOURCE: 3},
            source_watermarks={"broker": 4},
        )


def test_hard_bounds_reject_oversized_configuration_and_identifiers():
    with pytest.raises(ValueError, match="hard bound"):
        HazardExposureRecorder(SOURCE_SCHEMA, max_active_windows=1025)

    model = recorder()
    with pytest.raises(ValueError, match="window_id"):
        begin(model, "w" * 129)

    with pytest.raises(ValueError, match="resource identifiers"):
        model.begin(
            "long-resource",
            family_id=str(uuid.uuid4()),
            episode_id=str(uuid.uuid4()),
            context="filesystem.read::inspect",
            resources={"r" * 4097: 0},
            source_watermarks={"broker": 0},
        )

    begin(model)
    with pytest.raises(ValueError, match="resource_id"):
        model.observe_revision(
            "w1", source_id="broker", source_sequence=5, resource_id="r" * 4097, revision=4
        )
    row = model.finish("w1", source_watermarks={"broker": 4}, outcome_status="completed_verified")
    assert not row.complete and row.censor_reason == "invalid_resource"


def test_orderly_shutdown_returns_only_censored_records():
    model = recorder()
    begin(model)
    rows = model.censor_all()
    assert len(rows) == 1
    assert not rows[0].complete
    assert rows[0].censor_reason == "collector_shutdown"
    assert model.active_windows == 0
