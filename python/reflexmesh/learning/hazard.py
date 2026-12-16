"""Leakage-checked fitting and provenance for duration-aware hazard artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping

from ..policies.volatility import RevisionHazardModel


def fit_hazard_artifact(
    records: Iterable[Mapping[str, object]],
    split_manifest: Mapping[str, object],
    *,
    prior_shape: float = 0.5,
    prior_rate_ms: float = 1000.0,
    minimum_training_exposures: int = 20,
    minimum_training_families: int = 3,
) -> RevisionHazardModel:
    """Fit only the declared training families and bind artifact provenance.

    Each record must contain ``family_id``, ``episode_id``, ``context``,
    ``duration_ms``, ``event_count``, ``complete=True``,
    ``censor_reason=None`` and a lowercase SHA-256 ``source_schema_sha256``.
    Incomplete/censored exposures are rejected because treating their observed
    time as complete would bias the event-rate estimate downward. Validation/
    test rows are not accepted as fit input. The caller is responsible for
    maintaining the manifest's correspondence with the source dataset; the
    function proves the rows it receives comply with the declared family
    boundary and records hashes.
    """
    if not isinstance(split_manifest, Mapping):
        raise ValueError("split_manifest must be a mapping")
    train = _identifiers(split_manifest.get("training_families"), "training_families")
    validation = _identifiers(split_manifest.get("validation_families"), "validation_families")
    test = _identifiers(split_manifest.get("test_families"), "test_families")
    if type(minimum_training_families) is not int or minimum_training_families < 1:
        raise ValueError("minimum_training_families must be a positive integer")
    if len(train) < minimum_training_families or not validation or not test:
        raise ValueError(
            "training must meet minimum_training_families and validation/test must be nonempty"
        )
    if train & validation or train & test or validation & test:
        raise ValueError("family splits must be pairwise disjoint")
    source_revision = split_manifest.get("source_revision")
    if (
        not isinstance(source_revision, str)
        or len(source_revision) not in (40, 64)
        or any(char not in "0123456789abcdef" for char in source_revision.lower())
    ):
        raise ValueError("source_revision must be a full Git SHA")

    canonical_rows: list[dict[str, object]] = []
    episodes_by_family: dict[str, set[str]] = {}
    families_by_context: dict[str, set[str]] = {}
    episodes_by_context: dict[str, set[tuple[str, str]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("training records must be mappings")
        family = record.get("family_id")
        episode = record.get("episode_id")
        context = record.get("context")
        if not isinstance(family, str) or family not in train:
            raise ValueError("fit input contains a non-training family")
        if not isinstance(episode, str) or not episode:
            raise ValueError("episode_id must be a nonempty string")
        if not isinstance(context, str) or not context:
            raise ValueError("context must be a nonempty string")
        if type(record.get("complete")) is not bool:
            raise ValueError("complete must be boolean")
        if (
            record["complete"] is not True
            or "censor_reason" not in record
            or record["censor_reason"] is not None
        ):
            raise ValueError("fit input contains an incomplete or censored exposure")
        duration = record.get("duration_ms")
        count = record.get("event_count")
        source_schema = record.get("source_schema_sha256")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError("duration_ms must be a finite positive number")
        if type(count) is not int or count < 0:
            raise ValueError("event_count must be a nonnegative integer")
        if (
            not isinstance(source_schema, str)
            or len(source_schema) != 64
            or any(char not in "0123456789abcdef" for char in source_schema)
        ):
            raise ValueError("source_schema_sha256 must be a lowercase SHA-256 digest")
        # The model performs numeric validation; normalize accepted values to
        # finite JSON values before computing provenance.
        row = {
            "family_id": family,
            "episode_id": episode,
            "context": context,
            "duration_ms": duration,
            "event_count": count,
            "complete": True,
            "censor_reason": None,
            "source_schema_sha256": source_schema,
        }
        canonical_rows.append(row)
        episodes_by_family.setdefault(family, set()).add(episode)
        context_key = hashlib.sha256(context.encode("utf-8")).hexdigest()
        families_by_context.setdefault(context_key, set()).add(family)
        episodes_by_context.setdefault(context_key, set()).add((family, episode))
    if not canonical_rows:
        raise ValueError("at least one training record is required")
    if set(episodes_by_family) != train:
        raise ValueError("every declared training family must contribute fit records")

    canonical_rows.sort(
        key=lambda row: (
            str(row["family_id"]),
            str(row["episode_id"]),
            str(row["context"]),
            str(row["source_schema_sha256"]),
            float(row["duration_ms"]),
            int(row["event_count"]),
        )
    )
    data_bytes = _canonical_json(canonical_rows)
    split_payload = {
        "schema_version": 1,
        "training_families": sorted(train),
        "validation_families": sorted(validation),
        "test_families": sorted(test),
        "source_revision": source_revision.lower(),
    }
    training_family_digest = hashlib.sha256(_canonical_json(sorted(train))).hexdigest()
    provenance = {
        "algorithm": "gamma-poisson-action-context-v1",
        "training_data_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "split_sha256": hashlib.sha256(_canonical_json(split_payload)).hexdigest(),
        "training_families_sha256": training_family_digest,
        "source_revision": source_revision.lower(),
        "training_row_count": len(canonical_rows),
        "training_family_count": len(train),
        "training_episode_count": sum(map(len, episodes_by_family.values())),
        "validation_family_count": len(validation),
        "test_family_count": len(test),
    }
    model = RevisionHazardModel.fit(
        [
            (str(row["context"]), float(row["duration_ms"]), int(row["event_count"]))
            for row in canonical_rows
        ],
        prior_shape=prior_shape,
        prior_rate_ms=prior_rate_ms,
        minimum_training_exposures=minimum_training_exposures,
        minimum_training_families=minimum_training_families,
        training_family_counts={key: len(value) for key, value in families_by_context.items()},
        training_episode_counts={key: len(value) for key, value in episodes_by_context.items()},
        artifact_provenance=provenance,
    )
    return model


def _identifiers(value: object, name: str) -> set[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValueError(f"{name} must be a sequence of nonempty strings")
    result = set(value)
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise ValueError(f"{name} must be a nonempty sequence of nonempty strings")
    return result


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ValueError("training artifact inputs must be finite JSON values") from error
