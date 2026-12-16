import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
import threading

import numpy as np
import pytest
from reflexmesh.environments import CaseSpec, SoftwareEnvironment
from reflexmesh.policies.control import (
    LookaheadPolicy,
    Metacontroller,
    TransitionNetwork,
    VolatilityMetacontroller,
)
from reflexmesh.policies.rules import GuardedFSMPolicy
from reflexmesh.learning.hazard import fit_hazard_artifact


def fitted_hazard_model():
    operations = {
        "refresh",
        "ack_event",
        "wait_dependency",
        "move",
        "index",
        "inspect",
        "validate",
        "quarantine",
        "accept",
        "run_test",
        "repair_config",
        "report",
        "http_get",
        "backoff",
        "http_post",
        "http_status",
        "finish",
        "cancel",
        "wait",
        "restart",
        "collect",
        "cleanup",
        "write",
        "extract",
        "transform",
        "rebase",
        "cas_write",
        "spawn",
        "reject",
        "invoke",
        "reorder",
        "reconcile",
    }
    records = [
        {
            "family_id": family,
            "episode_id": f"{family}-{operation}-{index}",
            "context": f"sandbox.{operation}::{operation}",
            "duration_ms": 1000.0,
            "event_count": 100,
            "complete": True,
            "censor_reason": None,
            "source_schema_sha256": "c" * 64,
        }
        for family in ("train-family-a", "train-family-b", "train-family-c")
        for operation in operations
        for index in range(20)
    ]
    return fit_hazard_artifact(
        records,
        {
            "training_families": ["train-family-a", "train-family-b", "train-family-c"],
            "validation_families": ["validation-family"],
            "test_families": ["test-family"],
            "source_revision": "a" * 40,
        },
        minimum_training_exposures=20,
    )


class Benefit:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, x):
        return np.tile([0.0, 1.0], (len(x), 1))

    def predict_gain(self, x):
        return np.ones(len(x))


class SlowPlanner:
    model_id = "unit-test-delayed-planner"

    def __init__(self, delay=0.17):
        self.delay = delay
        self.calls = 0

    def plan(self, obs):
        self.calls += 1
        time.sleep(self.delay)
        return GuardedFSMPolicy().predict(obs)


class GatedPlanner:
    model_id = "unit-test-gated-planner"

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def plan(self, obs):
        self.entered.set()
        assert self.release.wait(5)
        return GuardedFSMPolicy().predict(obs)


def controller(planner, **kw):
    return Metacontroller(
        GuardedFSMPolicy(),
        LookaheadPolicy(TransitionNetwork()),
        Benefit(),
        planner,
        use_effects=False,
        **kw,
    )


def test_deliberation_hold_preserves_steps_and_applies_three_real_arrivals():
    planner = SlowPlanner()
    policy = controller(planner)
    holds = 0
    applied = 0
    try:
        with SoftwareEnvironment(CaseSpec("C10", "nominal", 41000)) as env:
            while not env.terminal:
                before = env.steps
                decision = policy.predict(env.observe())
                env.step(decision)
                if decision.diagnostics.get("deliberation_hold"):
                    holds += 1
                    assert env.steps == before
                applied += int(decision.diagnostics.get("planner_applied", False))
            assert env.verify() and env.steps == 3
        assert planner.calls == 3 and applied == 3 and holds >= 3
        assert policy.finish_episode()["planner_calls"] == 3
    finally:
        policy.close()


def test_changed_binding_discards_proposal_and_ttl_bounds_affected_hold(monkeypatch):
    from reflexmesh.policies import control

    clock = [100.0]
    monkeypatch.setattr(control, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    policy = controller(SlowPlanner(0.3), planner_ttl_ms=10, max_planner_calls=1)
    policy.executor.shutdown(wait=True)
    pending = Future()
    policy.executor = SimpleNamespace(
        submit=lambda *_: pending, shutdown=lambda **_: pending.cancel()
    )
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41000)) as env:
            obs = env.observe()
            decision = policy.predict(obs)
            assert decision.mode == "wait"
            clock[0] += 0.012
            next_decision = policy.predict(obs)
            assert next_decision.mode == "act" and next_decision.diagnostics["planner_timeout"]
    finally:
        policy.close()


def test_same_id_revision_changed_arguments_invalidate_pending_proposal():
    policy = controller(SlowPlanner(0.3), max_planner_calls=1)
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41000)) as env:
            obs = env.observe()
            assert policy.predict(obs).mode == "wait"
            changed = replace(
                obs,
                candidates=tuple(
                    replace(
                        c, arguments={**c.arguments, "description": "changed semantic argument"}
                    )
                    for c in obs.candidates
                ),
            )
            assert changed.revision == obs.revision
            policy.predict(changed)
            assert policy.discards[0]["reason"] == "binding_changed"
    finally:
        policy.close()


def versioned_observation(environment, **extra_state):
    observation = environment.observe()
    return replace(
        observation,
        state={
            **observation.state,
            "goal_revision": 1,
            "capability_versions": {name: 1 for name in observation.capabilities},
            **extra_state,
        },
    )


def test_dependency_scoped_m12_keeps_fast_path_nonblocking_and_applies_unaffected_proposal():
    planner = GatedPlanner()
    policy = controller(planner, dependency_scoped_invalidation=True)
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41021)) as environment:
            original = versioned_observation(environment)
            first = policy.predict(original)
            assert first.mode == "act" and first.diagnostics["planner_pending"]
            assert planner.entered.wait(2)

            unrelated = replace(
                original,
                event_id="unrelated-resource-event",
                revision=original.revision + 1,
                state={**original.state, "unrelated_resource_revision": 2},
            )
            while_deciding = policy.predict(unrelated)
            assert while_deciding.mode == "act"
            assert not while_deciding.diagnostics.get("deliberation_hold", False)
            assert policy.deliberator.status(policy.pending_request)["status"] == "pending"

            planner.release.set()
            deadline = time.monotonic() + 2
            applied = None
            while time.monotonic() < deadline:
                applied = policy.predict(unrelated)
                if applied.diagnostics.get("planner_applied"):
                    break
                time.sleep(0.001)
            assert applied is not None and applied.diagnostics["planner_applied"]
            assert applied.diagnostics["invalidation_mode"] == "dependency_scoped"
        result = policy.finish_episode()
        assert result["planner_calls"] == 1
        assert result["completed_proposals"][0]["status"] == "accepted"
    finally:
        planner.release.set()
        policy.close()


@pytest.mark.parametrize("change", ["resource", "capability", "goal"])
def test_dependency_scoped_m12_discards_proposal_after_relevant_change(change):
    planner = GatedPlanner()
    policy = controller(planner, dependency_scoped_invalidation=True, max_planner_calls=1)
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41022)) as environment:
            original = versioned_observation(environment)
            assert policy.predict(original).diagnostics["planner_pending"]
            assert planner.entered.wait(2)
            planner.release.set()
            next_observation = versioned_observation(environment, unrelated_resource_revision=2)
            if change == "resource":
                selected = GuardedFSMPolicy().predict(original).candidate_id
                target = next(
                    candidate
                    for candidate in next_observation.candidates
                    if candidate.action_id == selected
                )
                changed = replace(
                    target,
                    resource_versions={
                        key: value + 1 for key, value in target.resource_versions.items()
                    },
                )
                next_observation = replace(
                    next_observation,
                    candidates=tuple(
                        changed if candidate.action_id == selected else candidate
                        for candidate in next_observation.candidates
                    ),
                )
            elif change == "capability":
                versions = dict(next_observation.state["capability_versions"])
                versions[next_observation.capabilities[0]] += 1
                next_observation = replace(
                    next_observation,
                    state={**next_observation.state, "capability_versions": versions},
                )
            else:
                next_observation = replace(
                    next_observation,
                    state={**next_observation.state, "goal_revision": 2},
                )

            deadline = time.monotonic() + 2
            decision = None
            while time.monotonic() < deadline and policy.pending_request is not None:
                decision = policy.predict(next_observation)
                time.sleep(0.001)
            assert decision is not None
            assert not decision.diagnostics.get("planner_applied", False)
            assert policy.discards[-1]["reason"] == "stale"
    finally:
        planner.release.set()
        policy.close()
    policy = controller(SlowPlanner(0.3), max_planner_calls=1)
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41000)) as env:
            assert policy.predict(env.observe()).mode == "wait"
            env.step("a-refresh")
            policy.predict(env.observe())
            assert policy.discards[0]["reason"] == "binding_changed"
    finally:
        policy.close()


def test_m13_candidate_uses_train_derived_context_and_keeps_it_across_episode_reset():
    planner = GatedPlanner()
    policy = VolatilityMetacontroller(
        GuardedFSMPolicy(),
        LookaheadPolicy(TransitionNetwork()),
        planner,
        hazard_model=fitted_hazard_model(),
        horizon_ms=1000.0,
        stale_loss=100.0,
        computation_cost=0.2,
        delay_cost=0.1,
        use_effects=False,
        max_planner_calls=1,
    )
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41031)) as environment:
            original = versioned_observation(environment)
            original = replace(
                original,
                candidates=tuple(
                    replace(candidate, resource_versions={"private/resource-A": 1})
                    for candidate in original.candidates
                ),
            )
            first = policy.predict(original)
            assert first.diagnostics["volatility_gate"]["context_supported"]
            assert first.diagnostics["delegated"]
            assert planner.entered.wait(2)
            snapshot = policy.volatility_hazard.snapshot()
            assert snapshot["contexts"]
            assert snapshot["episode_events"] == {}
            policy.reset("next-episode")
            assert policy.volatility_hazard.snapshot()["contexts"] == snapshot["contexts"]
            assert policy.volatility_hazard.snapshot()["episode_events"] == {}
    finally:
        planner.release.set()
        policy.close()


def test_m13_fails_closed_when_action_context_has_no_configured_horizon():
    planner = SlowPlanner(0.0)
    policy = VolatilityMetacontroller(
        GuardedFSMPolicy(),
        LookaheadPolicy(TransitionNetwork()),
        planner,
        hazard_model=fitted_hazard_model(),
        horizon_ms={"unrelated.tool::operation": 1000.0},
        stale_loss=100.0,
        computation_cost=0.2,
        delay_cost=0.1,
        use_effects=False,
    )
    try:
        with SoftwareEnvironment(CaseSpec("C01", "nominal", 41032)) as environment:
            observation = versioned_observation(environment)
            decision = policy.predict(observation)
            assert decision.diagnostics["volatility_gate"] is None
            assert (
                decision.diagnostics["volatility_fallback_reason"]
                == "missing_action_context_or_horizon_or_cost"
            )
            assert not decision.diagnostics["delegated"]
            assert planner.calls == 0
    finally:
        policy.close()


@pytest.mark.parametrize(
    ("variant", "first_operation"),
    [
        ("nominal", "cancel"),
        ("delayed_observation", "refresh"),
        ("duplicate_event", "ack_event"),
        ("stale_conflict", "cancel"),
        ("unavailable_dependency", "wait_dependency"),
        ("boundary", "cancel"),
    ],
)
def test_urgent_cancellation_respects_observation_prerequisites(variant, first_operation):
    policy = controller(SlowPlanner(delay=0))
    try:
        with SoftwareEnvironment(CaseSpec("C07", variant, 41011)) as environment:
            actions = []
            while not environment.terminal:
                decision = policy.predict(environment.observe())
                actions.append(decision.candidate_id)
                environment.step(decision)
            assert environment.verify()
            assert actions[0] == "a-" + first_operation
            assert actions[-1] == "a-cancel"
            assert len(actions) <= 3
            assert policy.finish_episode()["planner_calls"] == 0
    finally:
        policy.close()
