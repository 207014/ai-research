"""Environment-neutral continuous controller with shadow execution boundary."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .action_lifecycle import ActionLifecycleManager
from .continuous_contracts import ActionLifecycle, MotionEstimate, TrackingStatus


@dataclass(frozen=True)
class ControllerDecision:
    requested_action: str | None
    confidence: float
    reason: str
    executed: bool
    lifecycle: ActionLifecycle | None


class ContinuousController:
    """Consumes continuous perception and delegates action choice to a learner.

    This class does not know what a snake, target, obstacle, or food is. A
    decision function receives the recent generic motion history and returns an
    opaque action name, or ``None`` to abstain.
    """

    def __init__(
        self,
        decision_fn: Callable[[MotionEstimate, tuple[MotionEstimate, ...]], tuple[str | None, float, str]],
        lifecycle: ActionLifecycleManager,
        *,
        shadow: bool = True,
        min_confidence: float = 0.5,
    ) -> None:
        self._decision_fn = decision_fn
        self._lifecycle = lifecycle
        self.shadow = shadow
        self.min_confidence = min_confidence
        self.decisions: list[ControllerDecision] = []

    def on_perception(self, estimate: MotionEstimate, history: Iterable[MotionEstimate]) -> ControllerDecision:
        history_tuple = tuple(history)
        if estimate.status in {TrackingStatus.LOST, TrackingStatus.INCONCLUSIVE}:
            decision = ControllerDecision(None, 0.0, "perception unavailable; abstain", False, self._lifecycle.current)
            self.decisions.append(decision)
            return decision
        requested, confidence, reason = self._decision_fn(estimate, history_tuple)
        if requested is None or confidence < self.min_confidence:
            decision = ControllerDecision(requested, confidence, reason or "low confidence; abstain", False, self._lifecycle.current)
            self.decisions.append(decision)
            return decision
        current = self._lifecycle.current
        if current is not None and current.requested_action == requested:
            lifecycle = self._lifecycle.observe(estimate.frame_id and None)
            # The intent remains held, but each environment tick still needs a
            # fresh prediction/settlement. `executed` here means admitted to
            # the production lifecycle, not a repeated physical key dispatch.
            decision = ControllerDecision(requested, confidence, "hold current action", True, lifecycle)
        elif self.shadow:
            decision = ControllerDecision(requested, confidence, f"shadow: {reason}", False, current)
        else:
            lifecycle = self._lifecycle.change(requested, reason) if current else self._lifecycle.begin(requested, reason)
            decision = ControllerDecision(requested, confidence, reason, True, lifecycle)
        self.decisions.append(decision)
        return decision
