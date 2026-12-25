"""Continuous action intent lifecycle with one monotonic clock domain."""
from __future__ import annotations

import time
import uuid

from .continuous_contracts import ActionLifecycle, ActionStatus


class ActionLifecycleManager:
    def __init__(self, *, clock_ns=time.monotonic_ns) -> None:
        self._clock_ns = clock_ns
        self._current: ActionLifecycle | None = None

    @property
    def current(self) -> ActionLifecycle | None:
        return self._current

    def begin(self, requested_action: str, reason: str) -> ActionLifecycle:
        now = self._clock_ns()
        if self._current and self._current.status in {ActionStatus.PENDING, ActionStatus.HELD, ActionStatus.CHANGED}:
            if self._current.requested_action == requested_action:
                return self._current
            self._current = self._current.change(requested_action, now, reason)
            return self._current
        self._current = ActionLifecycle(
            action_id=f"action-{uuid.uuid4().hex}", requested_action=requested_action,
            started_mono_ns=now, last_observed_mono_ns=now,
            changed_mono_ns=None, released_mono_ns=None,
            status=ActionStatus.PENDING, input_event_refs=(), decision_reason=reason,
        )
        return self._current

    def observe(self, mono_ns: int | None = None) -> ActionLifecycle | None:
        if self._current is None:
            return None
        return self._set(self._current.observe(mono_ns if mono_ns is not None else self._clock_ns()))

    def change(self, requested_action: str, reason: str) -> ActionLifecycle:
        if self._current is None:
            return self.begin(requested_action, reason)
        return self._set(self._current.change(requested_action, self._clock_ns(), reason))

    def release(self) -> ActionLifecycle | None:
        if self._current is None:
            return None
        return self._set(self._current.release(self._clock_ns()))

    def _set(self, current: ActionLifecycle) -> ActionLifecycle:
        self._current = current
        return current
