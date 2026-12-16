"""Opt-in, fail-closed recording of verified resource revision exposures.

This module records no task text, arguments, outputs, raw resource IDs, or wall
clock timestamps. Callers must supply a complete, ordered revision stream from
an authoritative source and its opening/closing cursors. A gap censors the row.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

_SAFE_SOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SAFE_CONTEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_COMPLETE_OUTCOMES = {"completed_verified", "failed_verified"}
_MAX_WINDOW_ID_LENGTH = 128
_MAX_RESOURCE_ID_LENGTH = 4096
_MAX_ACTIVE_WINDOWS = 1024
_MAX_SOURCES = 64
_MAX_RESOURCES_PER_WINDOW = 1024


@dataclass(frozen=True)
class HazardExposureRecord:
    """Privacy-bounded record suitable for explicit local export."""

    schema_version: str
    family_id: str
    episode_id: str
    context: str
    duration_ms: float
    event_count: int
    complete: bool
    censor_reason: str | None
    source_schema_sha256: str
    event_stream_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_training_row(self) -> dict[str, object]:
        """Return the exact fitter input or reject a censored exposure."""
        if not self.complete:
            raise ValueError("censored exposure cannot enter hazard training")
        return {
            "family_id": self.family_id,
            "episode_id": self.episode_id,
            "context": self.context,
            "duration_ms": self.duration_ms,
            "event_count": self.event_count,
            "complete": True,
            "censor_reason": None,
            "source_schema_sha256": self.source_schema_sha256,
        }


@dataclass
class _Window:
    family_id: str
    episode_id: str
    context: str
    started_ns: int
    last_event_ns: int
    source_cursors: dict[str, int]
    last_sequences: dict[str, int]
    resource_revisions: dict[str, int]
    event_count: int
    event_stream: object
    resource_salt: bytes
    censor_reason: str | None = None


class HazardExposureRecorder:
    """Record exact event exposure only when source completeness is provable.

    Source adapters call :meth:`observe_revision` for every revision event in
    their ordered stream, including events for unrelated resources, so sequence
    continuity can be checked. Opening and closing watermarks must come from
    that same source. The source and caller are trusted instrumentation; this
    class validates their contract but does not authenticate a source.
    """

    SCHEMA_VERSION = "hazard-exposure/1.0.0"

    def __init__(
        self,
        source_schema_sha256: str,
        *,
        max_active_windows: int = 256,
        max_sources: int = 16,
        max_resources_per_window: int = 256,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        _sha256(source_schema_sha256, "source_schema_sha256")
        for name, value in (
            ("max_active_windows", max_active_windows),
            ("max_sources", max_sources),
            ("max_resources_per_window", max_resources_per_window),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value, ceiling in (
            ("max_active_windows", max_active_windows, _MAX_ACTIVE_WINDOWS),
            ("max_sources", max_sources, _MAX_SOURCES),
            ("max_resources_per_window", max_resources_per_window, _MAX_RESOURCES_PER_WINDOW),
        ):
            if value > ceiling:
                raise ValueError(f"{name} cannot exceed the hard bound {ceiling}")
        if not callable(clock_ns):
            raise TypeError("clock_ns must be callable")
        self.source_schema_sha256 = source_schema_sha256
        self.max_active_windows = max_active_windows
        self.max_sources = max_sources
        self.max_resources_per_window = max_resources_per_window
        self._clock_ns = clock_ns
        self._windows: dict[str, _Window] = {}

    @property
    def active_windows(self) -> int:
        return len(self._windows)

    def begin(
        self,
        window_id: str,
        *,
        family_id: str,
        episode_id: str,
        context: str,
        resources: Mapping[str, int],
        source_watermarks: Mapping[str, int],
    ) -> None:
        """Start one exposure at the recorder's monotonic clock boundary."""
        _opaque_uuid(family_id, "family_id")
        _opaque_uuid(episode_id, "episode_id")
        if (
            not isinstance(window_id, str)
            or not window_id
            or len(window_id) > _MAX_WINDOW_ID_LENGTH
            or window_id in self._windows
        ):
            raise ValueError(f"window_id must be unique, nonempty and at most {_MAX_WINDOW_ID_LENGTH} characters")
        if not isinstance(context, str) or not _SAFE_CONTEXT.fullmatch(context):
            raise ValueError("context must be a stable, non-sensitive action label")
        if len(self._windows) >= self.max_active_windows:
            raise ValueError("active exposure window limit exceeded")
        # Use a per-window secret so the exported digest cannot be used as a
        # dictionary oracle for known paths, nor correlate resources between
        # episodes. The salt never leaves this in-memory window.
        resource_salt = secrets.token_bytes(32)
        revisions = _resource_map(resources, self.max_resources_per_window, resource_salt)
        cursors = _watermarks(source_watermarks, self.max_sources)
        if not cursors:
            raise ValueError("at least one authoritative source watermark is required")
        started_ns = _clock_value(self._clock_ns())
        self._windows[window_id] = _Window(
            family_id=family_id,
            episode_id=episode_id,
            context=context,
            started_ns=started_ns,
            last_event_ns=started_ns,
            source_cursors=cursors,
            last_sequences=dict(cursors),
            resource_revisions=revisions,
            event_count=0,
            event_stream=hashlib.sha256(),
            resource_salt=resource_salt,
        )

    def observe_revision(
        self,
        window_id: str,
        *,
        source_id: str,
        source_sequence: int,
        resource_id: str,
        revision: int,
    ) -> None:
        """Consume one source event; gaps and unverifiable revisions censor."""
        window = self._window(window_id)
        observed_ns = _clock_value(self._clock_ns())
        if observed_ns < window.started_ns:
            self._censor(window, "clock_order")
            raise ValueError("event timestamp precedes exposure start")
        if observed_ns < window.last_event_ns:
            self._censor(window, "clock_order")
            raise ValueError("event timestamps must be monotonic")
        window.last_event_ns = observed_ns
        if not isinstance(source_id, str) or not _SAFE_SOURCE.fullmatch(source_id):
            self._censor(window, "invalid_source")
            raise ValueError("source_id is invalid")
        if source_id not in window.last_sequences:
            self._censor(window, "unregistered_source")
            raise ValueError("source_id has no opening watermark")
        if type(source_sequence) is not int or source_sequence < 1:
            self._censor(window, "invalid_sequence")
            raise ValueError("source_sequence must be a positive integer")
        last = window.last_sequences[source_id]
        if source_sequence != last + 1:
            self._censor(window, "sequence_gap_or_duplicate")
        else:
            window.last_sequences[source_id] = source_sequence
        if (
            not isinstance(resource_id, str)
            or not resource_id
            or len(resource_id) > _MAX_RESOURCE_ID_LENGTH
        ):
            self._censor(window, "invalid_resource")
            raise ValueError(f"resource_id must be nonempty and at most {_MAX_RESOURCE_ID_LENGTH} characters")
        if type(revision) is not int or revision < 0:
            self._censor(window, "invalid_revision")
            raise ValueError("revision must be a nonnegative integer")

        resource_key = hmac.new(
            window.resource_salt, resource_id.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        # Hash the event identity before it enters the provenance digest. The
        # raw resource ID is never retained in the record or window state.
        event = {
            "source_id": source_id,
            "sequence": source_sequence,
            "resource_sha256": resource_key,
            "revision": revision,
            "offset_ns": observed_ns - window.started_ns,
        }
        window.event_stream.update(
            json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        tracked_revision = window.resource_revisions.get(resource_key)
        if tracked_revision is None:
            return  # Still consume unrelated source events for gap detection.
        if revision != tracked_revision + 1:
            self._censor(window, "resource_revision_gap_or_duplicate")
        else:
            window.event_count += 1
            window.resource_revisions[resource_key] = revision

    def finish(
        self,
        window_id: str,
        *,
        source_watermarks: Mapping[str, int],
        outcome_status: str,
    ) -> HazardExposureRecord:
        """Close the window and produce a complete or explicitly censored row."""
        window = self._window(window_id)
        ended_ns = _clock_value(self._clock_ns())
        if ended_ns <= window.started_ns:
            self._censor(window, "invalid_duration")
        if not isinstance(source_watermarks, Mapping) or set(source_watermarks) != set(window.source_cursors):
            self._censor(window, "source_set_changed")
            final_cursors = {}
        else:
            try:
                final_cursors = _watermarks(source_watermarks, self.max_sources)
            except ValueError:
                self._censor(window, "invalid_final_watermark")
                final_cursors = {}
        if final_cursors and final_cursors != window.last_sequences:
            self._censor(window, "unobserved_source_events")
        if not isinstance(outcome_status, str) or outcome_status not in _COMPLETE_OUTCOMES:
            self._censor(window, "nonterminal_or_unknown_effect")
        duration_ms = max(0, ended_ns - window.started_ns) / 1_000_000
        digest = window.event_stream.hexdigest()
        record = HazardExposureRecord(
            schema_version=self.SCHEMA_VERSION,
            family_id=window.family_id,
            episode_id=window.episode_id,
            context=window.context,
            duration_ms=duration_ms,
            event_count=window.event_count,
            complete=window.censor_reason is None,
            censor_reason=window.censor_reason,
            source_schema_sha256=self.source_schema_sha256,
            event_stream_sha256=digest,
        )
        del self._windows[window_id]
        return record

    def censor_all(self, reason: str = "collector_shutdown") -> tuple[HazardExposureRecord, ...]:
        """Close orderly-shutdown windows as censored; never promote them to fit."""
        records = []
        for window_id in tuple(self._windows):
            window = self._windows[window_id]
            self._censor(window, reason)
            records.append(
                self.finish(
                    window_id,
                    source_watermarks=window.last_sequences,
                    outcome_status=reason,
                )
            )
        return tuple(records)

    def _window(self, window_id: str) -> _Window:
        try:
            return self._windows[window_id]
        except KeyError as error:
            raise KeyError("unknown or already closed exposure window") from error

    @staticmethod
    def _censor(window: _Window, reason: str) -> None:
        if window.censor_reason is None:
            window.censor_reason = reason


def _opaque_uuid(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be an opaque UUIDv4 string")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as error:
        raise ValueError(f"{name} must be an opaque UUIDv4") from error
    if parsed.version != 4 or str(parsed) != value.lower():
        raise ValueError(f"{name} must be an opaque UUIDv4")


def _sha256(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _clock_value(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("monotonic clock must return a nonnegative integer")
    return value


def _watermarks(value: Mapping[str, int], maximum: int) -> dict[str, int]:
    if not isinstance(value, Mapping) or not 1 <= len(value) <= maximum:
        raise ValueError("source watermarks must be a bounded nonempty mapping")
    result: dict[str, int] = {}
    for source_id, sequence in value.items():
        if not isinstance(source_id, str) or not _SAFE_SOURCE.fullmatch(source_id):
            raise ValueError("source watermark key is invalid")
        if type(sequence) is not int or sequence < 0:
            raise ValueError("source watermark sequence must be a nonnegative integer")
        result[source_id] = sequence
    return dict(sorted(result.items()))


def _resource_map(value: Mapping[str, int], maximum: int, salt: bytes) -> dict[str, int]:
    if not isinstance(value, Mapping) or not 1 <= len(value) <= maximum:
        raise ValueError("resource revisions must be a bounded nonempty mapping")
    result: dict[str, int] = {}
    for resource_id, revision in value.items():
        if (
            not isinstance(resource_id, str)
            or not resource_id
            or len(resource_id) > _MAX_RESOURCE_ID_LENGTH
        ):
            raise ValueError(
                f"resource identifiers must be nonempty strings of at most {_MAX_RESOURCE_ID_LENGTH} characters"
            )
        if type(revision) is not int or revision < 0:
            raise ValueError("resource revisions must be nonnegative integers")
        result[hmac.new(salt, resource_id.encode("utf-8"), hashlib.sha256).hexdigest()] = revision
    return result
