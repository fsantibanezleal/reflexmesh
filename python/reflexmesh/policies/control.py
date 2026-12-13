from __future__ import annotations

import time
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..contracts import Decision, ModelRequiredError, Observation, validate_decision
from ..features import FEATURE_NAMES, STATE_KEYS, feature_matrix, state_features
from ..planners import AsyncDeliberator
from .planning import proposal_binding
from .volatility import RevisionHazardModel


class TransitionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), 64),
            nn.ReLU(),
            nn.Linear(64, 48),
            nn.ReLU(),
            nn.Linear(48, len(STATE_KEYS) + 2),
        )

    def forward(self, values):
        return self.net(values)


class LookaheadPolicy:
    policy_id = "M08"

    def __init__(self, model: TransitionNetwork, horizon: int = 2, expansions: int = 24):
        self.model = model.eval().cpu()
        self.horizon, self.expansions = horizon, expansions

    def reset(self, goal_id: str | None = None) -> None:
        pass

    def consequences(self, observation: Observation) -> np.ndarray:
        with torch.inference_mode():
            return self.model(torch.from_numpy(feature_matrix(observation))).numpy()

    def predict(self, observation: Observation) -> Decision:
        if not observation.admissible:
            return Decision(self.policy_id, None, "stop", reason="no_admissible_candidates")
        first = self.consequences(observation)
        values = first[:, -2].copy()
        expanded = 0
        if self.horizon > 1:
            for i, predicted in enumerate(first):
                if expanded + len(observation.admissible) > self.expansions:
                    break
                new_state = dict(observation.state)
                new_state.update(
                    {k: float(v) for k, v in zip(STATE_KEYS, predicted[:-2], strict=True)}
                )
                hypothetical = replace(observation, state=new_state)
                second = self.consequences(hypothetical)
                values[i] += (
                    0.8 * (1 - float(np.clip(predicted[-1], 0, 1))) * float(np.max(second[:, -2]))
                )
                expanded += len(second)
        # Scores are expected utility, explicitly not calibrated probabilities.
        index = int(np.argmax(values))
        return Decision(
            self.policy_id,
            observation.admissible[index].action_id,
            scores={
                c.action_id: float(v) for c, v in zip(observation.admissible, values, strict=True)
            },
            reason="learned_transition_bounded_search",
            diagnostics={
                "horizon": self.horizon,
                "expansions": expanded,
                "effect_predicted": {
                    k: float(v) for k, v in zip(STATE_KEYS, first[index, :-2], strict=True)
                },
                "predicted_reward": float(first[index, -2]),
                "scores_are_utility": True,
            },
        )

    def save(self, directory: str | Path) -> None:
        torch.save(self.model.state_dict(), Path(directory) / "M08.pt")

    @classmethod
    def load(cls, directory: str | Path):
        model = TransitionNetwork()
        model.load_state_dict(
            torch.load(Path(directory) / "M08.pt", map_location="cpu", weights_only=True)
        )
        return cls(model)


def deferral_features(observation: Observation, decision: Decision) -> np.ndarray:
    values = sorted(decision.scores.values(), reverse=True)
    return np.asarray(
        [
            decision.confidence or 0,
            (values[0] - values[1]) if len(values) > 1 else 0,
            observation.budget_remaining,
            observation.deadline_remaining_ms / 10000,
            float(observation.state.get("uncertain", 0)),
            float(observation.state.get("stale", 0)),
            float(observation.state.get("last_action_failed", 0)),
            len(observation.history) / 20,
        ],
        dtype=np.float64,
    )


class DeferralPolicy:
    policy_id = "M11"

    def __init__(self, fast, benefit_model, planner, threshold: float = 0.5):
        if benefit_model is None:
            raise ModelRequiredError("deferral requires fitted paired-outcome benefit model")
        self.fast, self.benefit_model, self.planner, self.threshold = (
            fast,
            benefit_model,
            planner,
            threshold,
        )

    def reset(self, goal_id: str | None = None) -> None:
        self.fast.reset(goal_id)

    def predict(self, observation: Observation) -> Decision:
        fast = self.fast.predict(observation)
        gate_x = deferral_features(observation, fast).reshape(1, -1)
        probability = self.benefit_model.predict_proba(gate_x)[0]
        classes = list(self.benefit_model.classes_)
        benefit = float(probability[classes.index(1)]) if 1 in classes else 0.0
        gain = (
            float(self.benefit_model.predict_gain(gate_x)[0])
            if hasattr(self.benefit_model, "predict_gain")
            else benefit - self.threshold
        )
        diagnostics = {
            **fast.diagnostics,
            "benefit_probability": benefit,
            "delegated": False,
            "threshold": self.threshold,
            "paired_outcome_target": True,
            "expected_incremental_utility": gain,
        }
        if benefit > self.threshold and gain > 0 and observation.budget_remaining > 0.1:
            if self.planner is None:
                raise ModelRequiredError("learned deferral selected unavailable planner")
            slow = self.planner.plan(observation)
            validate_decision(observation, slow)
            return replace(
                slow,
                policy_id=self.policy_id,
                diagnostics={**slow.diagnostics, **diagnostics, "delegated": True},
            )
        return replace(
            fast,
            policy_id=self.policy_id,
            diagnostics=diagnostics,
            reason="learned_incremental_benefit_gate",
        )


class MetaFastPolicy:
    """The exact recurrent/effect action evaluated when fitting the M12 gate."""

    policy_id = "M12-fast"

    def __init__(
        self, recurrent, effect_model, effect_weight=0.15, use_memory=True, use_effects=True
    ):
        self.recurrent, self.effect_model = recurrent, effect_model
        self.effect_weight, self.use_memory, self.use_effects = (
            effect_weight,
            use_memory,
            use_effects,
        )
        self.expected = None
        self.residual_ema = 0.0

    def reset(self, goal_id=None):
        self.recurrent.reset(goal_id)
        self.expected = None
        self.residual_ema = 0.0

    def predict(self, observation):
        if not self.use_memory:
            self.recurrent.reset(observation.goal_id)
        residual = (
            None
            if self.expected is None
            else float(np.mean(np.abs(state_features(observation) - self.expected)))
        )
        if residual is not None:
            self.residual_ema = 0.8 * self.residual_ema + 0.2 * residual
        fast = self.recurrent.predict(observation)
        if not observation.admissible:
            return fast
        diagnostics = {
            **fast.diagnostics,
            "prediction_residual": residual,
            "residual_ema": self.residual_ema,
        }
        if not self.use_effects:
            return replace(fast, diagnostics=diagnostics)
        predicted = self.effect_model.predict(observation)
        scores = {
            c.action_id: fast.scores.get(c.action_id, 0)
            + self.effect_weight * predicted.scores.get(c.action_id, 0)
            for c in observation.admissible
        }
        action = max(scores, key=scores.get)
        effects = self.effect_model.consequences(observation)
        selected = next(i for i, c in enumerate(observation.admissible) if c.action_id == action)
        self.expected = effects[selected, :-2]
        diagnostics.update(
            effect_predicted=dict(zip(STATE_KEYS, map(float, self.expected), strict=True)),
            effect_weight=self.effect_weight,
            scores_are_utility=True,
            recurrent_confidence=fast.confidence,
        )
        diagnostics.pop("probability_target", None)
        return replace(
            fast,
            policy_id=self.policy_id,
            candidate_id=action,
            confidence=None,
            scores=scores,
            reason="recurrent_effect_utility_blend",
            diagnostics=diagnostics,
        )


class Metacontroller(DeferralPolicy):
    policy_id = "M12"

    def __init__(
        self,
        recurrent,
        effect_model,
        benefit_model,
        planner,
        threshold=0.5,
        effect_weight=0.15,
        use_memory=True,
        use_effects=True,
        use_deferral=True,
        use_invalidation=True,
        surprise_threshold=0.25,
        planner_ttl_ms=10000,
        max_planner_calls=3,
        dependency_scoped_invalidation=False,
        volatility_hazard=None,
        stale_loss=None,
        computation_cost=None,
        delay_cost=None,
        volatility_confidence=0.95,
    ):
        super().__init__(
            MetaFastPolicy(recurrent, effect_model, effect_weight, use_memory, use_effects),
            benefit_model,
            planner,
            threshold,
        )
        self.use_deferral, self.use_invalidation = use_deferral, use_invalidation
        if dependency_scoped_invalidation and not use_invalidation:
            raise ValueError("dependency-scoped invalidation requires invalidation to be enabled")
        self.dependency_scoped_invalidation = dependency_scoped_invalidation
        self.surprise_threshold, self.planner_ttl_ms = surprise_threshold, planner_ttl_ms
        self.max_planner_calls = max_planner_calls
        self.volatility_hazard = volatility_hazard
        self.stale_loss = stale_loss
        self.computation_cost = computation_cost
        self.delay_cost = delay_cost
        self.volatility_confidence = volatility_confidence
        self.executor = (
            None
            if dependency_scoped_invalidation
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix="reflexmesh-M12")
        )
        self.deliberator = (
            AsyncDeliberator(planner, max_pending=1, dependency_scoped=True)
            if dependency_scoped_invalidation and planner is not None
            else None
        )
        self.pending = None
        self.pending_request = None
        self.scoped_requests = []
        self.request_sequence = 0
        self.jobs = []
        self.discards = []
        self.pending_fast = None
        self.pending_diagnostics = None

    def reset(self, goal_id=None):
        try:
            for job in self.jobs:
                job.result()
            if self.deliberator is not None:
                for request_id in self.scoped_requests:
                    self.deliberator.outcome(request_id)
        finally:
            super().reset(goal_id)
            self.pending = None
            self.pending_request = None
            self.scoped_requests = []
            self.jobs = []
            self.discards = []
            self.pending_fast = None

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        if self.deliberator is not None:
            self.deliberator.close()

    def finish_episode(self):
        completed = [job.result().to_dict() for job in self.jobs]
        if self.deliberator is not None:
            completed.extend(
                self.deliberator.outcome(request_id) for request_id in self.scoped_requests
            )
        return {
            "planner_calls": len(self.jobs) + len(self.scoped_requests),
            "completed_proposals": completed,
            "discarded": self.discards,
            "background_work_accounted": True,
        }

    @staticmethod
    def _binding(observation):
        return proposal_binding(observation)

    def _poll(self, observation, diagnostics):
        if self.use_invalidation and self.origin != self._binding(observation):
            self.discards.append({"reason": "binding_changed", "origin": self.origin})
            self.pending = None
            return None
        remaining = self.expires - time.monotonic()
        if remaining <= 0:
            self.discards.append({"reason": "ttl_expired", "origin": self.origin})
            self.pending = None
            return replace(
                self.pending_fast,
                policy_id=self.policy_id,
                diagnostics={**diagnostics, "planner_timeout": True},
            )
        try:
            proposal = self.pending.result(timeout=min(0.15, remaining))
        except FutureTimeout:
            return Decision(
                self.policy_id,
                None,
                "wait",
                reason="affected_resource_deliberation_hold",
                diagnostics={
                    **diagnostics,
                    "deliberation_hold": True,
                    "planner_pending": True,
                    "hold_remaining_ms": remaining * 1000,
                },
            )
        self.pending = None
        validate_decision(observation, proposal)
        self.fast.expected = None
        if self.fast.use_effects and proposal.candidate_id is not None:
            predictions = self.fast.effect_model.consequences(observation)
            selected = next(
                i
                for i, c in enumerate(observation.admissible)
                if c.action_id == proposal.candidate_id
            )
            self.fast.expected = predictions[selected, :-2]
            diagnostics = {
                **diagnostics,
                "effect_predicted": dict(
                    zip(STATE_KEYS, map(float, self.fast.expected), strict=True)
                ),
            }
        return replace(
            proposal,
            policy_id=self.policy_id,
            diagnostics={
                **proposal.diagnostics,
                **diagnostics,
                "planner_applied": True,
                "planner_pending": False,
            },
        )

    def _poll_dependency_scoped(self, observation, diagnostics):
        """Poll M12's opt-in selective-repair path without blocking the fast policy."""
        request_id = self.pending_request
        if request_id is None:
            return None
        proposal = self.deliberator.poll(request_id, observation)
        status = self.deliberator.status(request_id)
        if status["status"] == "pending":
            return None
        self.pending_request = None
        if status["status"] != "accepted" or proposal is None:
            self.discards.append(
                {"reason": status["status"], "request_id": request_id, **status["diagnostics"]}
            )
            return None
        self.fast.expected = None
        if self.fast.use_effects and proposal.candidate_id is not None:
            predictions = self.fast.effect_model.consequences(observation)
            selected = next(
                i
                for i, candidate in enumerate(observation.admissible)
                if candidate.action_id == proposal.candidate_id
            )
            self.fast.expected = predictions[selected, :-2]
            diagnostics = {
                **diagnostics,
                "effect_predicted": dict(
                    zip(STATE_KEYS, map(float, self.fast.expected), strict=True)
                ),
            }
        return replace(
            proposal,
            policy_id=self.policy_id,
            diagnostics={
                **proposal.diagnostics,
                **diagnostics,
                "planner_applied": True,
                "planner_pending": False,
                "invalidation_mode": "dependency_scoped",
            },
        )

    def _cancel_pending(self, reason):
        if self.pending is not None:
            self.discards.append({"reason": reason, "origin": self.origin})
            self.pending = None
        if self.pending_request is not None:
            request_id = self.pending_request
            self.deliberator.cancel(request_id)
            self.discards.append({"reason": reason, "request_id": request_id})
            self.pending_request = None
        self.fast.expected = None

    def predict(self, observation):
        # These are observation prerequisites, not policy preferences. An urgent
        # cancellation cannot act on a stale event, an unacknowledged duplicate,
        # or a dependency that has not become available. Previously the urgent
        # branch bypassed them and retried the same failed cancellation forever.
        for flag, operation in (
            ("stale", "refresh"),
            ("duplicate", "ack_event"),
            ("dependency_missing", "wait_dependency"),
        ):
            if not observation.state.get(flag):
                continue
            candidate = next(
                (c for c in observation.admissible if c.arguments.get("operation") == operation),
                None,
            )
            self._cancel_pending("urgent_precondition")
            if candidate is None:
                return Decision(
                    self.policy_id, None, "stop", reason="required_precondition_unavailable"
                )
            return Decision(
                self.policy_id,
                candidate.action_id,
                reason="required_observation_precondition",
                diagnostics={"precondition": flag},
            )
        # Cancellation can preempt an affected-work planner only after the
        # observation prerequisites above have been resolved. Native authority
        # and resource revisions are still checked again at execution.
        urgent = next(
            (c for c in observation.admissible if c.arguments.get("operation") == "cancel"), None
        )
        if urgent and observation.state.get("cancel_requested"):
            self._cancel_pending("urgent_cancellation")
            return Decision(
                self.policy_id, urgent.action_id, reason="urgent_cancellation_during_deliberation"
            )
        if self.pending is not None:
            decision = self._poll(observation, {**self.pending_diagnostics, "delegated": False})
            if decision is not None:
                return decision
        if self.pending_request is not None:
            decision = self._poll_dependency_scoped(
                observation, {**self.pending_diagnostics, "delegated": False}
            )
            if decision is not None:
                return decision
        fast = self.fast.predict(observation)
        if not observation.admissible:
            return replace(fast, policy_id=self.policy_id)
        x = deferral_features(observation, fast).reshape(1, -1)
        probability = self.benefit_model.predict_proba(x)[0]
        classes = list(self.benefit_model.classes_)
        benefit = float(probability[classes.index(1)]) if 1 in classes else 0.0
        gain = (
            float(self.benefit_model.predict_gain(x)[0])
            if hasattr(self.benefit_model, "predict_gain")
            else benefit - self.threshold
        )
        residual = fast.diagnostics.get("prediction_residual")
        surprising = (
            self.fast.use_effects and residual is not None and residual > self.surprise_threshold
        )
        # Explicit epistemic insufficiency is a separate conservative request,
        # not claimed to be the fitted value-of-computation optimum.
        insufficient = bool(observation.state.get("uncertain"))
        volatility_decision = None
        if self.volatility_hazard is None:
            request = (benefit > self.threshold and gain > 0) or surprising or insufficient
        else:
            selected = observation.candidate(fast.candidate_id) if fast.candidate_id else None
            context = self._action_context(selected) if selected is not None else None
            horizon = self._configured_value(self.horizon_ms, context, None, None)
            stale_loss = self._configured_value(self.stale_loss, context, None, None)
            computation_cost = self._configured_value(self.computation_cost, context, None, None)
            delay_cost = self._configured_value(self.delay_cost, context, None, None)
            if context is None or any(
                value is None for value in (horizon, stale_loss, computation_cost, delay_cost)
            ):
                volatility_decision = None
                request = False
                fallback_reason = "missing_action_context_or_horizon_or_cost"
            else:
                volatility_decision = self.volatility_hazard.decide(
                    context,
                    horizon_ms=horizon,
                    stale_loss=stale_loss,
                    computation_cost=computation_cost,
                    delay_cost=delay_cost,
                )
                request = volatility_decision.should_deliberate
                fallback_reason = volatility_decision.fallback_reason
        diagnostics = {
            **fast.diagnostics,
            "benefit_probability": benefit,
            "expected_incremental_utility": gain,
            "threshold": self.threshold,
            "delegated": False,
            "planner_calls": len(self.jobs) + len(self.scoped_requests),
            "volatility_gate": None
            if volatility_decision is None
            else {
                "event_probability": volatility_decision.event_probability,
                "expected_avoided_loss": volatility_decision.expected_avoided_loss,
                "computation_cost": volatility_decision.computation_cost,
                "delay_cost": volatility_decision.delay_cost,
                "context_supported": volatility_decision.context_supported,
                "training_exposures": volatility_decision.training_exposures,
                "horizon_ms": volatility_decision.horizon_ms,
                "fallback_reason": volatility_decision.fallback_reason,
            },
            "volatility_fallback_reason": (
                fallback_reason if self.volatility_hazard is not None else None
            ),
            "ablations": {
                "memory": self.fast.use_memory,
                "effects": self.fast.use_effects,
                "deferral": self.use_deferral,
                "invalidation": self.use_invalidation,
                "dependency_scoped_invalidation": self.dependency_scoped_invalidation,
            },
        }
        if self.use_deferral and request and self.planner is None:
            raise ModelRequiredError("metacontroller requested unavailable planner")
        if (
            self.use_deferral
            and request
            and len(self.jobs) + len(self.scoped_requests) < self.max_planner_calls
            and self.pending_request is None
            and (
                not self.dependency_scoped_invalidation
                or (
                    self.deliberator.can_submit()
                    and min(self.planner_ttl_ms, observation.deadline_remaining_ms) > 0
                )
            )
            and observation.budget_remaining > 0.1
        ):
            self.pending_fast = fast
            diagnostics.update(
                delegated=True,
                delegation_trigger="resource_volatility_value"
                if volatility_decision is not None
                else "insufficient_evidence"
                if insufficient
                else "surprise"
                if surprising
                else "positive_expected_utility",
                planner_model=self.planner.model_id,
            )
            self.pending_diagnostics = diagnostics
            if self.dependency_scoped_invalidation:
                self.request_sequence += 1
                request_id = f"{observation.goal_id}:{self.request_sequence}"
                self.deliberator.submit(
                    request_id,
                    observation,
                    min(self.planner_ttl_ms, observation.deadline_remaining_ms),
                )
                self.pending_request = request_id
                self.scoped_requests.append(request_id)
                diagnostics["invalidation_mode"] = "dependency_scoped"
                self.pending_diagnostics = diagnostics
                decision = self._poll_dependency_scoped(observation, diagnostics)
                if decision is not None:
                    return decision
                return replace(
                    fast,
                    policy_id=self.policy_id,
                    reason="nonblocking_dependency_scoped_deliberation",
                    diagnostics={**diagnostics, "planner_pending": True},
                )
            self.origin = self._binding(observation)
            self.expires = (
                time.monotonic()
                + min(self.planner_ttl_ms, observation.deadline_remaining_ms) / 1000
            )
            self.pending = self.executor.submit(self.planner.plan, observation)
            self.jobs.append(self.pending)
            return self._poll(observation, diagnostics)
        return replace(
            fast,
            policy_id=self.policy_id,
            reason="persistent_outcome_aware_metacontrol",
            diagnostics=diagnostics,
        )


class VolatilityMetacontroller(Metacontroller):
    """M13 candidate: resource-event hazard controls anticipatory delegation.

    The estimate is scoped to the prior action's explicit resource frontier.
    Missing versions are not treated as unchanged, and every eventual effect
    still passes through the native authority and proposal validation paths.
    """

    policy_id = "M13"

    def __init__(
        self,
        recurrent,
        effect_model,
        planner,
        *,
        hazard_model: RevisionHazardModel,
        stale_loss: float | Mapping[str, float],
        computation_cost: float | Mapping[str, float],
        delay_cost: float | Mapping[str, float],
        horizon_ms: float | Mapping[str, float],
        **options,
    ):
        if not isinstance(hazard_model, RevisionHazardModel):
            raise ValueError("M13 requires a validated, train-derived hazard model")
        hazard_model.require_training_provenance()
        self._validate_cost_config(stale_loss, "stale_loss", allow_zero=True)
        self._validate_cost_config(computation_cost, "computation_cost", allow_zero=True)
        self._validate_cost_config(delay_cost, "delay_cost", allow_zero=True)
        self._validate_cost_config(horizon_ms, "horizon_ms", allow_zero=False)
        self.horizon_ms = horizon_ms
        options.pop("use_deferral", None)
        options.pop("dependency_scoped_invalidation", None)
        super().__init__(
            recurrent,
            effect_model,
            _NoBenefitModel(),
            planner,
            threshold=1.1,
            use_deferral=True,
            use_invalidation=True,
            dependency_scoped_invalidation=True,
            volatility_hazard=hazard_model,
            stale_loss=stale_loss,
            computation_cost=computation_cost,
            delay_cost=delay_cost,
            **options,
        )

    def reset(self, goal_id=None):
        super().reset(goal_id)
        self.volatility_hazard.reset_episode()

    def predict(self, observation):
        return super().predict(observation)

    @staticmethod
    def _action_context(candidate):
        operation = candidate.arguments.get("operation")
        if not isinstance(operation, str) or not operation:
            return None
        return f"{candidate.tool}::{operation}"

    @staticmethod
    def _configured_value(config, context, candidate, feature_name):
        if isinstance(config, Mapping):
            return config.get(context) if context is not None else None
        if config is not None:
            return config
        if candidate is not None and feature_name is not None:
            return candidate.features.get(feature_name)
        return None

    @staticmethod
    def _validate_cost_config(config, name, *, allow_zero):
        if isinstance(config, Mapping) and any(
            not isinstance(key, str) or not key for key in config
        ):
            raise ValueError(f"{name} configuration keys must be nonempty context strings")
        values = config.values() if isinstance(config, Mapping) else (config,)
        values = tuple(values)
        if isinstance(config, Mapping) and not values:
            raise ValueError(f"{name} configuration must not be empty")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or (not allow_zero and value == 0)
            for value in values
        ):
            qualifier = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} values must be finite and {qualifier}")


class _NoBenefitModel:
    """Disable M11's signal when M13 replaces it with the hazard-value rule."""

    classes_ = np.asarray([0, 1])

    def predict_proba(self, values):
        return np.tile([1.0, 0.0], (len(values), 1))

    def predict_gain(self, values):
        return np.full(len(values), -1.0)
