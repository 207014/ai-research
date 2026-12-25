"""A rendered-only 2D teaching world for pixel/action learning tests.

This class intentionally exposes capture and virtual-event consumption only.
Its private simulation state never crosses the screen teaching adapter boundary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .screen_contracts import FramePacket, bgra_triple
from .virtual_keyboard import KeyCode, KeyState, VirtualKeyEvent
from .virtual_mouse import MouseDeltaEvent


@dataclass(frozen=True)
class SandboxConfig:
    width: int = 160
    height: int = 96
    step_px: int = 8
    object_size: int = 14


class ScreenTeachingSandbox:
    """A deterministic renderer that consumes virtual input and emits BGRA frames."""

    def __init__(self, config: SandboxConfig = SandboxConfig(), *, monotonic_clock=time.monotonic_ns):
        self.config = config
        self._clock = monotonic_clock
        self._session = 0
        self._frame_index = 0
        self._mono_ns = self._clock()
        self._interrupted = False
        self._reset_state()

    def _reset_state(self) -> None:
        self._agent_x = self.config.width // 4
        self._agent_y = self.config.height // 2
        self._target_x = self.config.width * 3 // 4
        self._target_y = self.config.height // 2
        self._pointer_x = self.config.width // 2
        self._pointer_y = self.config.height // 2
        self._click_active = False

    def reset(self) -> None:
        self._session += 1
        self._frame_index = 0
        self._mono_ns = self._clock()
        self._interrupted = False
        self._reset_state()

    def capture(self) -> FramePacket:
        self._frame_index += 1
        self._mono_ns = max(self._mono_ns + 1, self._clock())
        return FramePacket(
            frame_id=f"sandbox-{self._session:04d}-{self._frame_index:06d}",
            mono_ns=self._mono_ns,
            pixels=self._render(),
            source="screen_teaching_sandbox",
        )

    def consume_keyboard(self, event: VirtualKeyEvent) -> None:
        if self._interrupted or event.state is not KeyState.PRESSED:
            return
        delta = {
            KeyCode.LEFT.value: (-self.config.step_px, 0),
            KeyCode.RIGHT.value: (self.config.step_px, 0),
            KeyCode.UP.value: (0, -self.config.step_px),
            KeyCode.DOWN.value: (0, self.config.step_px),
        }.get(event.key_code)
        if delta is None:
            return
        self._agent_x = int(np.clip(self._agent_x + delta[0], 0, self.config.width - self.config.object_size))
        self._agent_y = int(np.clip(self._agent_y + delta[1], 0, self.config.height - self.config.object_size))

    def consume_mouse(self, event: MouseDeltaEvent) -> None:
        if self._interrupted:
            return
        self._pointer_x = int(np.clip(self._pointer_x + event.delta_x, 0, self.config.width - 1))
        self._pointer_y = int(np.clip(self._pointer_y + event.delta_y, 0, self.config.height - 1))
        if "left" in event.buttons:
            self._click_active = not self._click_active

    def interrupt(self) -> None:
        self._interrupted = True

    def resume(self) -> None:
        self._interrupted = False

    def _render(self) -> np.ndarray:
        image = np.zeros((self.config.height, self.config.width, 4), dtype=np.uint8)
        image[:, :, :3] = bgra_triple((22, 22, 22))
        image[:, :, 3] = 255
        # Palette stays in RGB; bgra_triple is the only channel conversion.
        target_color = (255, 120, 0) if self._click_active else (0, 180, 255)
        self._paint_square(image, self._target_x, self._target_y, target_color)
        self._paint_square(image, self._agent_x, self._agent_y, (40, 220, 70))
        image[self._pointer_y, self._pointer_x, :3] = bgra_triple((255, 255, 255))
        return image

    def _paint_square(self, image: np.ndarray, x: int, y: int, color: tuple[int, int, int]) -> None:
        size = self.config.object_size
        image[y:y + size, x:x + size, :3] = bgra_triple(color)
