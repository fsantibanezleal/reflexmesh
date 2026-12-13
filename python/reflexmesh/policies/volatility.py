"""Duration-aware recurrent-event risk estimates for bounded deliberation.

The fitted model uses action-context strata, never resource identifiers. Its
Gamma-Poisson posterior predicts at least one revision during an explicit
action horizon. Training evidence and episode-local adaptation are stored
separately; callers must keep the native broker as the effect authority.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class VolatilityDecision:
    """Auditable expected-value comparison in caller-defined common units."""

    should_deliberate: bool
    event_probability: float | None
    expected_avoided_loss: float | None
    computation_cost: float
    delay_cost: float
    context_supported: bool
    training_exposures: int
    fallback_reason: str | None
    horizon_ms: float


class RevisionHazardModel:
    """Train-derived Gamma-Poisson event model with episode-local updating.

    Fit rows are ``(context, duration_ms, event_count)`` from training families
    only. The posterior predictive event probability over horizon ``h`` is
    ``1 - (rate / (rate + h)) ** shape``. This is a Bayesian predictive mean,
    not a confidence bound or a calibration guarantee. A context below the
    configured training-support threshold is unsupported and must fail closed.
    """

    SCHEMA_VERSION = 2

    def __init__(
        self,
        priors: Mapping[str, Mapping[str, object]],
        *,
        artifact_provenance: Mapping[str, object] | None = None,
        minimum_training_exposures: int = 1,
        minimum_training_families: int = 0,
        maximum_contexts: int = 4096,
    ) -> None:
        if type(minimum_training_exposures) is not int or minimum_training_exposures < 1:
            raise ValueError("minimum_training_exposures must be a positive integer")
        if type(maximum_contexts) is not int or maximum_contexts < 1:
            raise ValueError("maximum_contexts must be a positive integer")
        if type(minimum_training_families) is not int or minimum_training_families < 0:
            raise ValueError("minimum_training_families must be a nonnegative integer")
        if len(priors) > maximum_contexts:
            raise ValueError("context limit exceeded")
        self.minimum_training_exposures = minimum_training_exposures
        self.minimum_training_families = minimum_training_families
        self.maximum_contexts = maximum_contexts
        self.artifact_provenance = (
            dict(artifact_provenance) if artifact_provenance is not None else None
        )
        self._priors: dict[str, dict[str, float | int]] = {}
        self._episode_events: dict[str, int] = {}
        self._episode_exposure_ms: dict[str, float] = {}
        for key, value in priors.items():
            if (
                not isinstance(key, str)
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
            ):
                raise ValueError("artifact context keys must be SHA-256 identifiers")
            if not isinstance(value, Mapping):
                raise ValueError("context statistics must be mappings")
            shape = self._positive(value.get("shape"), "posterior shape")
            rate = self._positive(value.get("rate_ms"), "posterior rate")
            prior_shape = self._positive(value.get("prior_shape"), "prior shape")
            prior_rate = self._positive(value.get("prior_rate_ms"), "prior rate")
            exposures = value.get("training_exposures")
            events = value.get("training_events")
            exposure_ms = self._nonnegative(value.get("training_exposure_ms"), "training exposure")
            family_count = value.get("training_family_count", 0)
            episode_count = value.get("training_episode_count", 0)
            if type(exposures) is not int or exposures < 0 or type(events) is not int or events < 0:
                raise ValueError("training counts must be nonnegative integers")
            if (
                type(family_count) is not int
                or family_count < 0
                or type(episode_count) is not int
                or episode_count < 0
            ):
                raise ValueError("training family and episode counts must be nonnegative integers")
            if not math.isclose(shape, prior_shape + events, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("posterior shape does not match prior and event counts")
            if not math.isclose(rate, prior_rate + exposure_ms, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("posterior rate does not match prior and exposure")
            self._priors[key] = {
                "shape": shape,
                "rate_ms": rate,
                "prior_shape": prior_shape,
                "prior_rate_ms": prior_rate,
                "training_exposures": exposures,
                "training_events": events,
                "training_exposure_ms": exposure_ms,
                "training_family_count": family_count,
                "training_episode_count": episode_count,
            }

    @classmethod
    def fit(
        cls,
        rows: Iterable[tuple[str, float, int]],
        *,
        prior_shape: float = 0.5,
        prior_rate_ms: float = 1000.0,
        minimum_training_exposures: int = 20,
        minimum_training_families: int = 0,
        maximum_contexts: int = 4096,
        training_family_counts: Mapping[str, int] | None = None,
        training_episode_counts: Mapping[str, int] | None = None,
        artifact_provenance: Mapping[str, object] | None = None,
    ) -> RevisionHazardModel:
        """Fit sufficient statistics from explicit, family-filtered training rows.

        Split construction and provenance validation belong to the caller's
        scientific pipeline; this method cannot infer family leakage from rows.
        """
        alpha = cls._positive(prior_shape, "prior_shape")
        beta = cls._positive(prior_rate_ms, "prior_rate_ms")
        for name, support in (
            ("training_family_counts", training_family_counts),
            ("training_episode_counts", training_episode_counts),
        ):
            if support is not None and (
                not isinstance(support, Mapping)
                or any(type(count) is not int or count < 0 for count in support.values())
            ):
                raise ValueError(f"{name} must contain nonnegative integer counts")
        counts: dict[str, list[float | int]] = {}
        for context, duration_ms, event_count in rows:
            if not isinstance(context, str) or not context.strip():
                raise ValueError("context must be a nonempty string")
            duration = cls._positive(duration_ms, "duration_ms")
            if type(event_count) is not int or event_count < 0:
                raise ValueError("event_count must be a nonnegative integer")
            key = cls._context_key(context)
            record = counts.setdefault(key, [0, 0, 0.0])
            record[0] += 1
            record[1] += event_count
            record[2] += duration
            if len(counts) > maximum_contexts:
                raise ValueError("context limit exceeded")
        priors = {
            key: {
                "shape": alpha + float(events),
                "rate_ms": beta + float(exposure),
                "prior_shape": alpha,
                "prior_rate_ms": beta,
                "training_exposures": int(exposures),
                "training_events": int(events),
                "training_exposure_ms": float(exposure),
                "training_family_count": int((training_family_counts or {}).get(key, 0)),
                "training_episode_count": int((training_episode_counts or {}).get(key, 0)),
            }
            for key, (exposures, events, exposure) in counts.items()
        }
        return cls(
            priors,
            artifact_provenance=artifact_provenance,
            minimum_training_exposures=minimum_training_exposures,
            minimum_training_families=minimum_training_families,
            maximum_contexts=maximum_contexts,
        )

    def reset_episode(self) -> None:
        """Clear online episode observations without changing fitted evidence."""
        self._episode_events.clear()
        self._episode_exposure_ms.clear()

    def require_training_provenance(self) -> None:
        """Reject a model that lacks a reproducible family-split fit receipt."""
        provenance = self.artifact_provenance
        required_hashes = ("training_data_sha256", "split_sha256", "training_families_sha256")
        if (
            not isinstance(provenance, Mapping)
            or provenance.get("algorithm") != "gamma-poisson-action-context-v1"
        ):
            raise ValueError("M13 requires a provenance-bound training artifact")
        for name in required_hashes:
            value = provenance.get(name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError("M13 training artifact provenance is incomplete")
        revision = provenance.get("source_revision")
        if (
            not isinstance(revision, str)
            or len(revision) not in (40, 64)
            or any(char not in "0123456789abcdef" for char in revision)
        ):
            raise ValueError("M13 training artifact source revision is invalid")
        for name in (
            "training_row_count",
            "training_family_count",
            "training_episode_count",
            "validation_family_count",
            "test_family_count",
        ):
            if type(provenance.get(name)) is not int or provenance[name] < 1:
                raise ValueError("M13 training artifact split counts are invalid")

    def observe_window(
        self,
        context: str,
        *,
        duration_ms: float,
        event_count: int,
        complete: bool = True,
    ) -> None:
        """Record an explicitly timed, fully observed within-episode exposure."""
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a nonempty string")
        duration = self._positive(duration_ms, "duration_ms")
        if type(event_count) is not int or event_count < 0:
            raise ValueError("event_count must be a nonnegative integer")
        if type(complete) is not bool:
            raise ValueError("complete must be boolean")
        if not complete:
            return
        key = self._context_key(context)
        if key not in self._priors:
            return  # Unsupported contexts are never promoted into training evidence.
        self._episode_events[key] = self._episode_events.get(key, 0) + event_count
        self._episode_exposure_ms[key] = self._episode_exposure_ms.get(key, 0.0) + duration

    def event_probability(
        self, context: str, *, horizon_ms: float
    ) -> tuple[float | None, str | None]:
        """Return posterior-predictive event probability or an explicit refusal."""
        horizon = self._positive(horizon_ms, "horizon_ms")
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a nonempty string")
        key = self._context_key(context)
        prior = self._priors.get(key)
        if prior is None:
            return None, "unknown_context"
        if prior["training_exposures"] < self.minimum_training_exposures:
            return None, "insufficient_training_support"
        if prior["training_family_count"] < self.minimum_training_families:
            return None, "insufficient_independent_families"
        shape = float(prior["shape"]) + self._episode_events.get(key, 0)
        rate = float(prior["rate_ms"]) + self._episode_exposure_ms.get(key, 0.0)
        probability = -math.expm1(shape * math.log1p(horizon / rate) * -1.0)
        # The direct expression above is 1 - exp(-shape*log1p(h/rate));
        # clamp tiny rounding excursions without hiding invalid inputs.
        return min(1.0, max(0.0, probability)), None

    def decide(
        self,
        context: str,
        *,
        horizon_ms: float,
        stale_loss: float,
        computation_cost: float,
        delay_cost: float,
    ) -> VolatilityDecision:
        """Compare horizon-specific expected avoided loss with measured costs."""
        horizon = self._positive(horizon_ms, "horizon_ms")
        costs = (stale_loss, computation_cost, delay_cost)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in costs
        ):
            raise ValueError("loss and costs must be finite, nonnegative numbers")
        probability, reason = self.event_probability(context, horizon_ms=horizon)
        avoided = None if probability is None else probability * float(stale_loss)
        return VolatilityDecision(
            should_deliberate=avoided is not None and avoided > computation_cost + delay_cost,
            event_probability=probability,
            expected_avoided_loss=avoided,
            computation_cost=float(computation_cost),
            delay_cost=float(delay_cost),
            context_supported=reason is None,
            training_exposures=(
                int(self._priors[self._context_key(context)]["training_exposures"])
                if reason != "unknown_context"
                else 0
            ),
            fallback_reason=reason,
            horizon_ms=horizon,
        )

    def snapshot(self) -> dict[str, object]:
        """Return deterministic JSON-compatible training and online state."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "artifact_provenance": self.artifact_provenance,
            "minimum_training_exposures": self.minimum_training_exposures,
            "minimum_training_families": self.minimum_training_families,
            "maximum_contexts": self.maximum_contexts,
            "contexts": {
                key: dict(sorted(value.items())) for key, value in sorted(self._priors.items())
            },
            "episode_events": dict(sorted(self._episode_events.items())),
            "episode_exposure_ms": dict(sorted(self._episode_exposure_ms.items())),
        }

    def to_json(self) -> str:
        """Serialize the artifact deterministically for content-addressed storage."""
        return json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, value: str) -> RevisionHazardModel:
        """Parse a deterministic JSON artifact and validate its complete schema."""
        if not isinstance(value, str):
            raise ValueError("hazard artifact must be JSON text")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("hazard artifact is not valid JSON") from error
        if not isinstance(parsed, Mapping):
            raise ValueError("hazard artifact root must be a mapping")
        return cls.from_snapshot(parsed)

    @classmethod
    def from_snapshot(cls, value: Mapping[str, object]) -> RevisionHazardModel:
        """Validate and load a model artifact, including episode-local state."""
        if value.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("unsupported hazard snapshot schema")
        contexts = value.get("contexts")
        if not isinstance(contexts, Mapping):
            raise ValueError("hazard snapshot contexts must be a mapping")
        provenance = value.get("artifact_provenance")
        if provenance is not None and not isinstance(provenance, Mapping):
            raise ValueError("hazard artifact provenance must be a mapping")
        model = cls(
            contexts,
            artifact_provenance=provenance,
            minimum_training_exposures=value.get("minimum_training_exposures", 1),
            minimum_training_families=value.get("minimum_training_families", 0),
            maximum_contexts=value.get("maximum_contexts", 4096),
        )
        events = value.get("episode_events", {})
        exposure = value.get("episode_exposure_ms", {})
        if (
            not isinstance(events, Mapping)
            or not isinstance(exposure, Mapping)
            or set(events) != set(exposure)
        ):
            raise ValueError("episode event and exposure keys differ")
        if not set(events).issubset(model._priors):
            raise ValueError("episode state references an unknown context")
        for key in events:
            count = events[key]
            duration = cls._nonnegative(exposure[key], "episode exposure")
            if type(count) is not int or count < 0:
                raise ValueError("episode event counts must be nonnegative integers")
            model._episode_events[key] = count
            model._episode_exposure_ms[key] = duration
        return model

    @staticmethod
    def _context_key(context: str) -> str:
        return hashlib.sha256(context.encode("utf-8")).hexdigest()

    @staticmethod
    def _positive(value: object, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number")
        return float(value)

    @staticmethod
    def _nonnegative(value: object, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite nonnegative number")
        return float(value)
