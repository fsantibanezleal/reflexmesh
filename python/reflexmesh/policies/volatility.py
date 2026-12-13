"""Bounded, resource-scoped estimates for event-triggered deliberation.

This module estimates the probability that a resource in an action's declared
dependency frontier changes during a comparable action window. It never grants
effect authority. The native broker remains responsible for final admission.
"""

from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Mapping


@dataclass(frozen=True)
class VolatilityDecision:
    """Auditable metareasoning result; costs and loss share caller-defined units."""

    should_deliberate: bool
    stale_probability_upper: float
    expected_avoided_loss: float
    computation_cost: float
    delay_cost: float
    supported_groups: int
    unsupported_groups: tuple[str, ...]
    confidence: float


class RevisionHazardModel:
    """Episode-local Wilson upper bounds over observed dependency windows.

    A window is counted only when the caller can bind its start and end to
    observed resource revisions. For simultaneous per-group coverage, the
    confidence error is Bonferroni-adjusted before taking a union bound. The
    resulting probability is conservative without assuming independence among
    resources. Missing training/exposure evidence yields an upper bound of one.
    """

    def __init__(self, *, maximum_groups: int = 4096):
        if type(maximum_groups) is not int or maximum_groups < 1:
            raise ValueError("maximum_groups must be a positive integer")
        self.maximum_groups = maximum_groups
        self._windows: dict[str, int] = {}
        self._changes: dict[str, int] = {}

    def reset(self) -> None:
        """Clear episode-local observations while retaining the configured bound."""
        self._windows.clear()
        self._changes.clear()

    def observe_window(
        self,
        active_groups: Iterable[str],
        changed_groups: Iterable[str],
        *,
        complete: bool = True,
    ) -> None:
        """Record one fully observed action window, preserving unknown windows.

        Incomplete windows are not converted into evidence of stability. A
        changed group must be in the action's declared dependency frontier.
        """
        active = self._groups(active_groups, "active_groups")
        changed = self._groups(changed_groups, "changed_groups")
        if not changed.issubset(active):
            raise ValueError("changed groups must be in the active dependency frontier")
        if not complete:
            return
        new_groups = active.difference(self._windows)
        if len(self._windows) + len(new_groups) > self.maximum_groups:
            raise ValueError("resource group limit exceeded")
        for group in active:
            self._windows[group] = self._windows.get(group, 0) + 1
            self._changes[group] = self._changes.get(group, 0) + int(group in changed)

    def upper_probability(
        self, groups: Iterable[str], *, confidence: float = 0.95
    ) -> tuple[float, tuple[str, ...]]:
        """Return a simultaneous upper confidence bound for any group changing.

        The Wilson score interval remains defined with zero observed changes;
        an unseen group receives the vacuous bound 1.0. A caller should not
        substitute a zero-cost assumption for unsupported loss/cost inputs.
        """
        selected = self._groups(groups, "groups")
        return self._upper_probability_hashed(selected, confidence=confidence)

    def _upper_probability_hashed(
        self, selected: set[str], *, confidence: float
    ) -> tuple[float, tuple[str, ...]]:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a finite number between 0 and 1")
        if not math.isfinite(confidence) or not 0.5 < confidence < 1.0:
            raise ValueError("confidence must be greater than 0.5 and less than 1")
        if not selected:
            return 1.0, ()
        alpha = 1.0 - float(confidence)
        per_group_alpha = alpha / len(selected)
        z = NormalDist().inv_cdf(1.0 - per_group_alpha)
        unsupported: list[str] = []
        family_upper = 0.0
        for group in sorted(selected):
            trials = self._windows.get(group, 0)
            if trials == 0:
                unsupported.append(group)
                family_upper += 1.0
                continue
            successes = self._changes.get(group, 0)
            rate = successes / trials
            z2 = z * z
            denominator = 1.0 + z2 / trials
            center = rate + z2 / (2.0 * trials)
            radius = z * math.sqrt(rate * (1.0 - rate) / trials + z2 / (4.0 * trials * trials))
            family_upper += (center + radius) / denominator
        return min(1.0, family_upper), tuple(unsupported)

    def decide(
        self,
        groups: Iterable[str],
        *,
        stale_loss: float,
        computation_cost: float,
        delay_cost: float,
        confidence: float = 0.95,
    ) -> VolatilityDecision:
        """Compare conservative expected avoided loss with explicit costs."""
        costs = (stale_loss, computation_cost, delay_cost)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in costs
        ):
            raise ValueError("loss and costs must be finite, nonnegative numbers")
        selected = self._groups(groups, "groups")
        probability, unsupported = self._upper_probability_hashed(selected, confidence=confidence)
        avoided = probability * float(stale_loss)
        return VolatilityDecision(
            should_deliberate=bool(selected)
            and avoided > float(computation_cost) + float(delay_cost),
            stale_probability_upper=probability,
            expected_avoided_loss=avoided,
            computation_cost=float(computation_cost),
            delay_cost=float(delay_cost),
            supported_groups=len(selected) - len(unsupported),
            unsupported_groups=unsupported,
            confidence=float(confidence),
        )

    def snapshot(self) -> dict[str, object]:
        """Return deterministic finite JSON data for a provenance receipt."""
        return {
            "schema_version": 1,
            "maximum_groups": self.maximum_groups,
            "windows": dict(sorted(self._windows.items())),
            "changes": dict(sorted(self._changes.items())),
        }

    @classmethod
    def from_snapshot(cls, value: Mapping[str, object]) -> RevisionHazardModel:
        if value.get("schema_version") != 1:
            raise ValueError("unsupported hazard snapshot schema")
        maximum_groups = value.get("maximum_groups", 4096)
        model = cls(maximum_groups=maximum_groups)
        windows = value.get("windows")
        changes = value.get("changes")
        if not isinstance(windows, Mapping) or not isinstance(changes, Mapping):
            raise ValueError("hazard snapshot counters must be mappings")
        if set(windows) != set(changes):
            raise ValueError("hazard snapshot group sets differ")
        if len(windows) > model.maximum_groups:
            raise ValueError("hazard snapshot exceeds resource group limit")
        for group, trials in windows.items():
            successes = changes[group]
            if (
                not isinstance(group, str)
                or len(group) != 64
                or any(character not in "0123456789abcdef" for character in group)
                or type(trials) is not int
                or trials < 0
                or type(successes) is not int
                or successes < 0
                or successes > trials
            ):
                raise ValueError("hazard snapshot contains invalid counters")
            model._windows[group] = trials
            model._changes[group] = successes
        return model

    @staticmethod
    def _groups(values: Iterable[str], name: str) -> set[str]:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{name} must be a sequence of nonempty strings")
        try:
            groups = set(values)
        except TypeError as error:
            raise ValueError(f"{name} must be an iterable of nonempty strings") from error
        if any(not isinstance(group, str) or not group for group in groups):
            raise ValueError(f"{name} must contain only nonempty strings")
        return {hashlib.sha256(group.encode("utf-8")).hexdigest() for group in groups}
