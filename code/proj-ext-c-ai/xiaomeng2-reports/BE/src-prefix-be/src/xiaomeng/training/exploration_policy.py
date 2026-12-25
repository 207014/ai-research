"""Generic uncertainty-driven action exploration for bootstrapping real experience."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from xiaomeng.continuous.continuous_contracts import MotionEstimate


class BalancedExplorationPolicy:
    """Selects least-used actions without environment object or rule knowledge.

    This policy is an experience-collection source, never a promotable skill.
    Every chosen action still passes the production ActionGate and verifier.
    """

    def __init__(self, allowed_actions: Iterable[str], *, change_every_frames: int = 12) -> None:
        actions = tuple(str(action) for action in allowed_actions)
        if not actions or change_every_frames < 1:
            raise ValueError("exploration needs allowed actions and a positive interval")
        self.actions = actions
        self.change_every_frames = change_every_frames
        self.counts: Counter[str] = Counter()
        self._frames = 0
        self._current: str | None = None

    def decide(self, estimate: MotionEstimate, history: tuple[MotionEstimate, ...]) -> tuple[str | None, float, str]:
        self._frames += 1
        if estimate.confidence <= 0.0:
            return None, 0.e0, "perception unavailable; exploration abstains"
        if self._current is not None and self._frames % self.change_every_frames != 0:
            return self._current, 0.5, "hold bounded exploration action"
        self._current = min(self.actions, key=lambda action: (self.counts[action], self.actions.index(action)))
        self.counts[self._current] += 1
        return self._current, 0.5, "balanced uncertainty exploration; not a learned skill"
