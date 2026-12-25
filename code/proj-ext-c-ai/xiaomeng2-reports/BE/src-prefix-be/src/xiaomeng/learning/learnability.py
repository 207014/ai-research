"""Whether retained evidence can even express the consequence of an action.

A learning core can only fit a relation that is present in its input.  Before
any claim about a learner, the project must be able to answer a cheaper and
more fundamental question: **do the observations separate the consequences of
different actions at all?**

For a fixed observation vector the transition is ``delta = after - before``.
Grouping the retained transitions by the action that caused them:

* ``between`` is the variance of the per-action mean delta -- how much the
  consequence differs depending on *which* action was taken;
* ``within`` is the mean per-action variance of delta -- how much the same
  action's consequence fluctuates for reasons other than the action.

Their ratio is the signal-to-noise of the action/outcome relation inside the
evidence itself::

    ratio = between / within

``ratio >> 1`` means the same action reliably produces the same observable
change and different actions produce different changes, so the mapping is
available to any learner.  ``ratio ~ 1`` means the change is indistinguishable
from action-independent noise: no learner can extract the relation from these
observations, and the defect is upstream of the learning core.

This module measures; it never decides that learning happened.  When the data
cannot support the measurement it returns ``measurable=False`` and a reason
instead of a number, so a caller cannot read a ratio out of insufficient
evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

# A relation cannot be attributed to an action unless at least two actions were
# actually taken, and an action's own variability is unmeasurable from a single
# sample.  Both floors are conservative on purpose: below them the honest
# answer is "not measurable", never a ratio.
DEFAULT_MIN_ACTIONS = 2
DEFAULT_MIN_SAMPLES_PER_ACTION = 2


@dataclass(frozen=True)
class TransitionSample:
    """One retained transition: the action taken and the observed change."""

    action_key: str
    before: Sequence[float]
    after: Sequence[float]

    def __post_init__(self) -> None:
        if not isinstance(self.action_key, str) or not self.action_key:
            raise ValueError("action_key must be a non-empty string")
        if len(self.before) != len(self.after):
            raise ValueError("before and after must have the same dimension")
        if not self.before:
            raise ValueError("transition sample must have at least one dimension")


@dataclass(frozen=True)
class ActionConditionedLearnability:
    """Measured signal-to-noise of the action/outcome relation in the evidence."""

    samples: int
    dimensions: int
    actions: tuple[str, ...]
    samples_per_action: tuple[int, ...]
    between_action_variance: float
    within_action_variance: float
    ratio: float | None
    per_dimension_ratio: tuple[float | None, ...]
    measurable: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "samples": self.samples,
            "dimensions": self.dimensions,
            "actions": list(self.actions),
            "samples_per_action": list(self.samples_per_action),
            "between_action_variance": self.between_action_variance,
            "within_action_variance": self.within_action_variance,
            "ratio": self.ratio,
            "per_dimension_ratio": list(self.per_dimension_ratio),
            "measurable": self.measurable,
            "reason": self.reason,
        }


def dimension_is_silent(value: float | None) -> bool:
    """True when a per-dimension ratio means "this dimension never changes".

    ``None`` is deliberately *not* silent: it means the consequence is exact and
    the ratio is undefined, which is the strongest possible signal.
    """
    return value == 0.0


def dimension_is_undetermined(value: float | None) -> bool:
    """True when a per-dimension ratio is undefined because the change is exact."""
    return value is None


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values))


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    centre = _mean(values)
    return float(sum((value - centre) ** 2 for value in values) / len(values))


def measure_action_conditioned_learnability(
    transitions: Iterable[TransitionSample],
    *,
    min_actions: int = DEFAULT_MIN_ACTIONS,
    min_samples_per_action: int = DEFAULT_MIN_SAMPLES_PER_ACTION,
) -> ActionConditionedLearnability:
    """Measure the action/outcome signal-to-noise of the retained transitions.

    Pure function over immutable samples.  It reads no clock, no device, and no
    environment-specific name; the only input is what the runtime already
    persisted.
    """
    if min_actions < 2:
        raise ValueError("min_actions must be at least 2")
    if min_samples_per_action < 2:
        raise ValueError("min_samples_per_action must be at least 2")

    samples = list(transitions)
    if not samples:
        return ActionConditionedLearnability(
            samples=0, dimensions=0, actions=(), samples_per_action=(),
            between_action_variance=0.0, within_action_variance=0.0,
            ratio=None, per_dimension_ratio=(), measurable=False,
            reason="no retained transitions to measure",
        )

    dimensions = len(samples[0].before)
    for sample in samples:
        if len(sample.before) != dimensions:
            raise ValueError("all transitions must share one observation dimension")

    groups: dict[str, list[tuple[float, ...]]] = {}
    for sample in samples:
        delta = tuple(float(a) - float(b) for b, a in zip(sample.before, sample.after))
        groups.setdefault(sample.action_key, []).append(delta)

    actions = tuple(sorted(groups))
    counts = tuple(len(groups[action]) for action in actions)
    thin = [action for action, count in zip(actions, counts)
            if count < min_samples_per_action]
    if len(actions) < min_actions or thin:
        reason_parts = []
        if len(actions) < min_actions:
            reason_parts.append(
                f"only {len(actions)} action(s) observed, need {min_actions}")
        if thin:
            reason_parts.append(
                "actions with fewer than "
                f"{min_samples_per_action} samples: {', '.join(thin)}")
        return ActionConditionedLearnability(
            samples=len(samples), dimensions=dimensions, actions=actions,
            samples_per_action=counts,
            between_action_variance=0.0, within_action_variance=0.0,
            ratio=None, per_dimension_ratio=(), measurable=False,
            reason="; ".join(reason_parts),
        )

    total = float(len(samples))
    between_terms: list[float] = []
    within_terms: list[float] = []
    per_dimension: list[float | None] = []
    for dimension in range(dimensions):
        grand_mean = _mean([delta[dimension] for deltas in groups.values()
                            for delta in deltas])
        between = 0.0
        within = 0.0
        for action, count in zip(actions, counts):
            column = [delta[dimension] for delta in groups[action]]
            group_mean = _mean(column)
            between += count / total * (group_mean - grand_mean) ** 2
            within += count / total * _variance(column)
        between_terms.append(between)
        within_terms.append(within)
        # Two very different situations both have zero within-action spread, and
        # they must not be reported the same way:
        #   within == 0 and between  > 0 -> the consequence is exact, so the
        #       ratio is undefined (infinitely strong); report None.
        #   within == 0 and between == 0 -> the dimension never changes at all,
        #       so it carries no signal; report 0.0, never None.
        if within != 0.0:
            per_dimension.append(between / within)
        elif between != 0.0:
            per_dimension.append(None)
        else:
            per_dimension.append(0.0)

    between_action_variance = _mean(between_terms)
    within_action_variance = _mean(within_terms)
    silent_count = sum(1 for value in per_dimension if value == 0.0)
    if within_action_variance != 0.0:
        ratio = between_action_variance / within_action_variance
        reason = (
            f"{len(samples)} transitions over {len(actions)} actions; "
            f"between={between_action_variance:.6g} "
            f"within={within_action_variance:.6g}")
    elif between_action_variance != 0.0:
        ratio = None
        reason = (
            "every action produced an exactly repeatable change, so the ratio is "
            "undefined rather than zero: the relation is deterministic in this "
            "evidence")
    else:
        ratio = 0.0
        reason = (
            f"no dimension changes with the action at all "
            f"({silent_count}/{dimensions} dimensions are silent); there is no "
            "action/outcome relation in this evidence")

    return ActionConditionedLearnability(
        samples=len(samples), dimensions=dimensions, actions=actions,
        samples_per_action=counts,
        between_action_variance=between_action_variance,
        within_action_variance=within_action_variance,
        ratio=ratio, per_dimension_ratio=tuple(per_dimension),
        measurable=True, reason=reason,
    )
