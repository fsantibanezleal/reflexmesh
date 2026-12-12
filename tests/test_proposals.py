from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from reflexmesh.proposals import PendingProposal, ProposalIndex, StateChange


def proposal(name, *, reads=None, writes=None, capabilities=None, expires=100):
    return PendingProposal(name, reads or {}, writes or {}, capabilities or {}, expires)


def change(event, *, resources=None, capabilities=None, revoked=(), granted=()):
    return StateChange(event, resources or {}, capabilities or {}, frozenset(revoked), frozenset(granted))


def test_resource_change_invalidates_only_dependent_read_and_write_sets():
    index = ProposalIndex()
    index.register(proposal("read-A", reads={"A": 1}), now=1)
    index.register(proposal("write-A", writes={"A": 1}), now=1)
    index.register(proposal("read-B", reads={"B": 4}), now=1)
    result = index.invalidate(change("rev-A-2", resources={"A": 2}), now=2)
    assert result.invalidated == ("read-A", "write-A")
    assert result.preserved == ("read-B",)
    assert index.pending_ids(now=2) == ("read-B",)


def test_duplicate_and_out_of_order_events_are_idempotent():
    index = ProposalIndex()
    index.register(proposal("p", reads={"A": 1}), now=1)
    first = index.invalidate(change("A-2", resources={"A": 2}), now=2)
    duplicate = index.invalidate(change("A-2", resources={"A": 2}), now=3)
    stale = index.invalidate(change("A-1", resources={"A": 1}), now=4)
    assert first.invalidated == ("p",)
    assert duplicate.duplicate_event is True
    assert stale.ignored_stale_resources == ("A",)
    assert index.pending_ids(now=4) == ()


def test_capability_revision_and_revocation_invalidate_and_block_reuse():
    index = ProposalIndex()
    index.register(proposal("p", capabilities={"file.write": 2}), now=1)
    result = index.invalidate(change("revoked", revoked={"file.write"}), now=2)
    assert result.invalidated == ("p",)
    with pytest.raises(ValueError, match="revoked capability"):
        index.register(proposal("later", capabilities={"file.write": 2}), now=3)
    index.invalidate(change("restored", capabilities={"file.write": 3}, granted={"file.write"}), now=4)
    index.register(proposal("later", capabilities={"file.write": 3}), now=5)


def test_proposal_expiry_and_capacity_are_enforced():
    index = ProposalIndex(max_pending=1)
    index.register(proposal("expires", reads={"A": 1}, expires=2), now=1)
    assert index.expire(now=2) == ("expires",)
    index.register(proposal("active", reads={"A": 1}), now=2)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        index.register(proposal("overflow", reads={"B": 1}), now=2)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: proposal("bad", reads={"A": True}),
        lambda: proposal("bad", reads={"A": -1}),
        lambda: proposal("bad", reads={"A": 1}, writes={"A": 2}),
        lambda: proposal("bad", reads={"A": 1}, expires=float("nan")),
        lambda: change("bad", resources={"A": False}),
        lambda: change("bad", revoked={"cap"}, granted={"cap"}),
    ],
)
def test_malformed_binding_and_event_records_fail_closed(factory):
    with pytest.raises(ValueError):
        factory()


def test_concurrent_register_and_revision_change_never_leave_stale_proposal():
    index = ProposalIndex()
    barrier = Barrier(2)

    def register():
        barrier.wait()
        try:
            index.register(proposal("racy", reads={"A": 1}), now=1)
            return "registered"
        except ValueError:
            return "rejected_stale"

    def invalidate():
        barrier.wait()
        index.invalidate(change("A-2", resources={"A": 2}), now=2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = pool.submit(register)
        event = pool.submit(invalidate)
        outcome = result.result()
        event.result()
    assert outcome in {"registered", "rejected_stale"}
    if outcome == "registered":
        assert index.pending_ids(now=2) == ()
