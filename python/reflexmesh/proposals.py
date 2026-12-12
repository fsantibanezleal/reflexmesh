"""Dependency-scoped invalidation for pending asynchronous proposals.

This in-memory index is an optimization and coordination aid. It never grants
authority or certifies that a proposal is safe to execute; Runtime must recheck
current capabilities, resource revisions, and effect preconditions at admission.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping


def _versions(value: Mapping[str, int], name: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a resource or capability version mapping")
    result: dict[str, int] = {}
    for key, revision in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} identifiers must be nonempty strings")
        if type(revision) is not int or revision < 0:
            raise ValueError(f"{name} revisions must be nonnegative integers")
        result[key] = revision
    return result


@dataclass(frozen=True)
class PendingProposal:
    """A proposal bound to the exact facts it read and plans to write."""

    proposal_id: str
    read_versions: Mapping[str, int]
    write_versions: Mapping[str, int]
    capability_versions: Mapping[str, int]
    expires_at: float

    def __post_init__(self) -> None:
        if not isinstance(self.proposal_id, str) or not self.proposal_id:
            raise ValueError("proposal_id must be a nonempty string")
        reads = _versions(self.read_versions, "read resource")
        writes = _versions(self.write_versions, "write resource")
        capabilities = _versions(self.capability_versions, "capability")
        if not reads and not writes and not capabilities:
            raise ValueError("proposal must bind at least one resource or capability")
        if any(resource in writes and writes[resource] != revision for resource, revision in reads.items()):
            raise ValueError("read and write bindings for one resource must agree")
        if not isinstance(self.expires_at, (int, float)) or isinstance(self.expires_at, bool):
            raise ValueError("expires_at must be a finite monotonic timestamp")
        if not math.isfinite(self.expires_at):
            raise ValueError("expires_at must be a finite monotonic timestamp")
        object.__setattr__(self, "read_versions", reads)
        object.__setattr__(self, "write_versions", writes)
        object.__setattr__(self, "capability_versions", capabilities)


@dataclass(frozen=True)
class StateChange:
    """Observed monotonic resource/capability revisions; revocation is explicit."""

    event_id: str
    resource_versions: Mapping[str, int]
    capability_versions: Mapping[str, int]
    revoked_capabilities: frozenset[str] = frozenset()
    granted_capabilities: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("event_id must be a nonempty string")
        object.__setattr__(self, "resource_versions", _versions(self.resource_versions, "resource"))
        object.__setattr__(
            self, "capability_versions", _versions(self.capability_versions, "capability")
        )
        if not isinstance(self.revoked_capabilities, (set, frozenset)) or any(
            not isinstance(item, str) or not item for item in self.revoked_capabilities
        ):
            raise ValueError("revoked_capabilities must contain nonempty strings")
        if not isinstance(self.granted_capabilities, (set, frozenset)) or any(
            not isinstance(item, str) or not item for item in self.granted_capabilities
        ):
            raise ValueError("granted_capabilities must contain nonempty strings")
        if self.revoked_capabilities & self.granted_capabilities:
            raise ValueError("a capability cannot be granted and revoked in one event")
        object.__setattr__(self, "revoked_capabilities", frozenset(self.revoked_capabilities))
        object.__setattr__(self, "granted_capabilities", frozenset(self.granted_capabilities))


@dataclass(frozen=True)
class InvalidationResult:
    event_id: str
    invalidated: tuple[str, ...]
    preserved: tuple[str, ...]
    expired: tuple[str, ...]
    duplicate_event: bool = False
    ignored_stale_resources: tuple[str, ...] = ()
    ignored_stale_capabilities: tuple[str, ...] = ()


class ProposalIndex:
    """Thread-safe pending-proposal index with bounded duplicate-event memory.

    ``now`` is injected for deterministic expiry checks and must use the same
    monotonic clock domain as proposal ``expires_at`` values. The index is
    process-local; reconstruct it or discard proposals after a process restart.
    """

    def __init__(self, *, max_pending: int = 4096, max_seen_events: int = 16384):
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if type(max_seen_events) is not int or max_seen_events < 1:
            raise ValueError("max_seen_events must be a positive integer")
        self.max_pending = max_pending
        self.max_seen_events = max_seen_events
        self._lock = threading.RLock()
        self._pending: dict[str, PendingProposal] = {}
        self._resources: dict[str, int] = {}
        self._capabilities: dict[str, int] = {}
        self._revoked_capabilities: set[str] = set()
        self._seen: OrderedDict[str, None] = OrderedDict()

    def register(self, proposal: PendingProposal, *, now: float) -> None:
        if not isinstance(proposal, PendingProposal):
            raise TypeError("proposal must be a PendingProposal")
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            raise ValueError("now must be a finite monotonic timestamp")
        with self._lock:
            self._expire_locked(float(now))
            if proposal.expires_at <= now:
                raise ValueError("proposal is already expired")
            if proposal.proposal_id in self._pending:
                raise ValueError("proposal_id is already pending")
            if len(self._pending) >= self.max_pending:
                raise RuntimeError("pending proposal capacity exhausted")
            self._check_current(proposal.read_versions, self._resources, "read resource")
            self._check_current(proposal.write_versions, self._resources, "write resource")
            self._check_current(proposal.capability_versions, self._capabilities, "capability")
            if self._revoked_capabilities.intersection(proposal.capability_versions):
                raise ValueError("proposal requires a revoked capability")
            self._resources.update(proposal.read_versions)
            self._resources.update(proposal.write_versions)
            self._capabilities.update(proposal.capability_versions)
            self._pending[proposal.proposal_id] = proposal

    @staticmethod
    def _check_current(bindings: Mapping[str, int], current: Mapping[str, int], name: str) -> None:
        for identifier, revision in bindings.items():
            if identifier in current and current[identifier] != revision:
                raise ValueError(f"proposal has stale {name} revision: {identifier}")

    def _expire_locked(self, now: float) -> tuple[str, ...]:
        expired = tuple(sorted(key for key, item in self._pending.items() if item.expires_at <= now))
        for key in expired:
            del self._pending[key]
        return expired

    def expire(self, *, now: float) -> tuple[str, ...]:
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            raise ValueError("now must be a finite monotonic timestamp")
        with self._lock:
            return self._expire_locked(float(now))

    def pending_ids(self, *, now: float) -> tuple[str, ...]:
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            raise ValueError("now must be a finite monotonic timestamp")
        with self._lock:
            self._expire_locked(float(now))
            return tuple(sorted(self._pending))

    def invalidate(self, event: StateChange, *, now: float) -> InvalidationResult:
        if not isinstance(event, StateChange):
            raise TypeError("event must be a StateChange")
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            raise ValueError("now must be a finite monotonic timestamp")
        with self._lock:
            expired = self._expire_locked(float(now))
            if event.event_id in self._seen:
                self._seen.move_to_end(event.event_id)
                return InvalidationResult(event.event_id, (), tuple(sorted(self._pending)), expired, True)
            self._seen[event.event_id] = None
            while len(self._seen) > self.max_seen_events:
                self._seen.popitem(last=False)

            changed_resources: dict[str, int] = {}
            stale_resources: list[str] = []
            for resource, revision in event.resource_versions.items():
                prior = self._resources.get(resource)
                if prior is not None and revision < prior:
                    stale_resources.append(resource)
                elif prior is None or revision > prior:
                    changed_resources[resource] = revision
                    self._resources[resource] = revision

            changed_capabilities: dict[str, int] = {}
            stale_capabilities: list[str] = []
            for capability, revision in event.capability_versions.items():
                prior = self._capabilities.get(capability)
                if prior is not None and revision < prior:
                    stale_capabilities.append(capability)
                elif prior is None or revision > prior:
                    changed_capabilities[capability] = revision
                    self._capabilities[capability] = revision

            revoked = set(event.revoked_capabilities)
            self._revoked_capabilities.update(revoked)
            self._revoked_capabilities.difference_update(event.granted_capabilities)
            invalidated: list[str] = []
            preserved: list[str] = []
            for key, proposal in tuple(self._pending.items()):
                resource_bindings = {**proposal.read_versions, **proposal.write_versions}
                resource_stale = any(
                    resource in resource_bindings and resource_bindings[resource] != revision
                    for resource, revision in changed_resources.items()
                )
                capability_stale = any(
                    capability in proposal.capability_versions
                    and proposal.capability_versions[capability] != revision
                    for capability, revision in changed_capabilities.items()
                ) or bool(revoked.intersection(proposal.capability_versions))
                if resource_stale or capability_stale:
                    invalidated.append(key)
                    del self._pending[key]
                else:
                    preserved.append(key)
            return InvalidationResult(
                event.event_id,
                tuple(sorted(invalidated)),
                tuple(sorted(preserved)),
                expired,
                False,
                tuple(sorted(stale_resources)),
                tuple(sorted(stale_capabilities)),
            )
