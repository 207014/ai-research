"""Validated bridge from cognitive actions to isolated virtual input events."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from xiaomeng.core.contracts import Action
from .virtual_keyboard import KeyCode, VirtualKeyEvent, VirtualKeyboard
from .virtual_mouse import MouseDeltaEvent, VirtualMouse

ACTION_KEY_TAP = 0
ACTION_MOUSE_MOVE = 1
ACTION_MOUSE_CLICK = 2


class VirtualActionSink(Protocol):
    def consume_keyboard(self, event: VirtualKeyEvent) -> None: ...
    def consume_mouse(self, event: MouseDeltaEvent) -> None: ...


class VirtualActionDispatchError(RuntimeError):
    """A sink failed after a virtual action began and state was reset."""


@dataclass(frozen=True)
class ActionDispatch:
    action_id: str
    event_refs: tuple[str, ...]
    start_mono_s: float
    end_mono_s: float


class VirtualActionBridge:
    """Only emits virtual input and requires an injected monotonic clock."""

    def __init__(self, keyboard: VirtualKeyboard, mouse: VirtualMouse,
                 sink: VirtualActionSink, *, monotonic_clock=time.monotonic):
        self.keyboard = keyboard
        self.mouse = mouse
        self.sink = sink
        self._clock = monotonic_clock

    def reset(self) -> None:
        """Release all virtual state at an episode boundary or dispatch failure."""
        self.keyboard.reset()
        self.mouse.reset()

    def dispatch(self, action: Action) -> ActionDispatch:
        started = self._clock()
        if not math.isfinite(started):
            raise RuntimeError("monotonic clock returned a non-finite value")
        try:
            if action.action_code == ACTION_KEY_TAP:
                refs = self._key_tap(action, started)
            elif action.action_code == ACTION_MOUSE_MOVE:
                refs = self._mouse_move(action, started)
            elif action.action_code == ACTION_MOUSE_CLICK:
                refs = self._mouse_click(action, started)
            else:
                raise ValueError(f"unsupported virtual action code: {action.action_code}")
        except Exception as error:
            self.reset()
            if isinstance(error, (TypeError, ValueError)):
                raise
            raise VirtualActionDispatchError("virtual action sink failed; virtual state reset") from error
        ended = self._clock()
        if not math.isfinite(ended) or ended < started:
            self.reset()
            raise RuntimeError("monotonic clock regressed during virtual dispatch")
        return ActionDispatch(action.action_id, refs, started, ended)

    @staticmethod
    def _required_int(parameters, key: str) -> int:
        value = parameters.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{key} must be an integer")
        return value

    @staticmethod
    def _finite_number(parameters, key: str, default: float) -> float:
        value = parameters.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{key} must be numeric")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        return value

    def _key_tap(self, action: Action, timestamp: float) -> tuple[str, ...]:
        key_code = self._required_int(action.parameters, "key_code")
        if key_code not in {key.value for key in KeyCode}:
            raise ValueError("key_code is not a supported virtual key")
        hold_ms = self._finite_number(action.parameters, "hold_ms", 50.0)
        if not 1.0 <= hold_ms <= 5_000.0:
            raise ValueError("hold_ms must be within [1, 5000]")
        press = self.keyboard.press_key(key_code, timestamp=timestamp)
        release = self.keyboard.release_key(key_code, timestamp=timestamp + hold_ms / 1000.0)
        events = tuple(event for event in (press, release) if event is not None)
        for event in events:
            self.sink.consume_keyboard(event)
        return tuple(f"virtual-key:{event.sequence_id}" for event in events)

    def _mouse_move(self, action: Action, timestamp: float) -> tuple[str, ...]:
        delta_x = self._finite_number(action.parameters, "delta_x", 0.0)
        delta_y = self._finite_number(action.parameters, "delta_y", 0.0)
        if abs(delta_x) > 10_000 or abs(delta_y) > 10_000:
            raise ValueError("relative mouse delta exceeds virtual safety range")
        event = self.mouse.move(delta_x, delta_y, timestamp=timestamp)
        self.sink.consume_mouse(event)
        return (f"virtual-mouse:{event.sequence_id}",)

    def _mouse_click(self, action: Action, timestamp: float) -> tuple[str, ...]:
        button = action.parameters.get("button", "left")
        if not isinstance(button, str) or button not in {"left", "right", "middle"}:
            raise ValueError("button must be left, right, or middle")
        press = self.mouse.press_button(button, timestamp=timestamp)
        release = self.mouse.release_button(button, timestamp=timestamp + 0.05)
        events = (press, release)
        for event in events:
            self.sink.consume_mouse(event)
        return tuple(f"virtual-mouse:{event.sequence_id}" for event in events)
