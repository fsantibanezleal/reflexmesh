from __future__ import annotations

import threading
import time
from dataclasses import replace

from reflexmesh.contracts import Candidate, Decision, Observation
from reflexmesh.planners import AsyncDeliberator


def make_observation(*, revision=1, goal_revision=4, resource_revision=1, capability_revision=1, note="original", args=None):
    candidate = Candidate(
        "write-A",
        "file.write",
        args or {"path": "A", "content": "x"},
        effects=("write",),
        required_capabilities=("file.write",),
        resource_versions={"resource-A": resource_revision},
    )
    return Observation(
        "event-" + str(revision),
        "goal-1",
        revision,
        "changed",
        {
            "goal_revision": goal_revision,
            "capability_versions": {"file.write": capability_revision},
            "unrelated_note": note,
        },
        (candidate,),
        ("file.write",),
    )


class WaitingPlanner:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def plan(self, observation):
        self.entered.set()
        assert self.release.wait(5)
        return Decision("planner", "write-A")


def poll_until_done(controller, request_id, observation):
    for _ in range(1000):
        decision = controller.poll(request_id, observation)
        if controller.status(request_id)["status"] != "pending":
            return decision
        time.sleep(0.001)
    raise AssertionError("planner did not finish")


def test_dependency_scoped_mode_preserves_unchanged_action_after_unrelated_change():
    planner = WaitingPlanner()
    controller = AsyncDeliberator(planner, dependency_scoped=True)
    try:
        controller.submit("p1", make_observation(), 5000)
        assert planner.entered.wait(2)
        current = make_observation(revision=2, note="unrelated state changed")
        assert controller.poll("p1", current) is None
        assert controller.status("p1")["status"] == "pending"
        planner.release.set()
        decision = poll_until_done(controller, "p1", current)
        assert decision == Decision("planner", "write-A")
        assert controller.status("p1")["status"] == "accepted"
    finally:
        planner.release.set()
        controller.close()


def test_dependency_scoped_mode_rejects_resource_permission_goal_and_argument_changes():
    cases = (
        make_observation(revision=2, resource_revision=2),
        make_observation(revision=2, capability_revision=2),
        make_observation(revision=2, goal_revision=5),
        make_observation(revision=2, args={"path": "A", "content": "changed"}),
    )
    for current in cases:
        planner = WaitingPlanner()
        controller = AsyncDeliberator(planner, dependency_scoped=True)
        try:
            controller.submit("p1", make_observation(), 5000)
            assert planner.entered.wait(2)
            if current.state["goal_revision"] != 4:
                assert controller.poll("p1", current) is None
                assert controller.status("p1")["status"] == "stale"
            else:
                planner.release.set()
                assert poll_until_done(controller, "p1", current) is None
                assert controller.status("p1")["status"] == "stale"
        finally:
            planner.release.set()
            controller.close()


def test_dependency_scoped_mode_fails_closed_without_explicit_revision_map():
    planner = WaitingPlanner()
    controller = AsyncDeliberator(planner, dependency_scoped=True)
    try:
        original = make_observation()
        controller.submit("p1", original, 5000)
        assert planner.entered.wait(2)
        current = replace(original, revision=2, state={"goal_revision": 4})
        planner.release.set()
        assert poll_until_done(controller, "p1", current) is None
        assert controller.status("p1")["status"] == "stale"
    finally:
        planner.release.set()
        controller.close()


def test_cancelled_running_planner_keeps_worker_slot_reserved_until_it_finishes():
    planner = WaitingPlanner()
    controller = AsyncDeliberator(planner, max_pending=1, dependency_scoped=True)
    try:
        controller.submit("p1", make_observation(), 5000)
        assert planner.entered.wait(2)
        assert controller.can_submit() is False
        controller.cancel("p1")
        assert controller.status("p1")["status"] == "cancelled"
        assert controller.can_submit() is False
        planner.release.set()
        outcome = controller.outcome("p1")
        assert outcome["status"] == "cancelled"
        assert outcome["completed_proposal"]["candidate_id"] == "write-A"
        assert controller.can_submit() is True
    finally:
        planner.release.set()
        controller.close()
