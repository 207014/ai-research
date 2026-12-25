"""Minimal visible 2D game for direct screen-learning experiments.

The learner-facing API is only ``capture_screen`` and ``apply_virtual_key``.
No board, coordinates, reward, or object state is returned to the learner.
"""

from __future__ import annotations

import argparse
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from screen_teaching_contracts import FramePacket
from virtual_keyboard import KeyCode, KeyState, VirtualKeyEvent


@dataclass(frozen=True)
class GameConfig:
    width: int = 640
    height: int = 360
    cell: int = 32


class Direct2DGame:
    """A visible canvas that accepts isolated virtual direction-key events."""

    def __init__(self, config: GameConfig = GameConfig()):
        self.config = config
        self.root = tk.Tk()
        self.root.title("DN-Growth 2D屏幕学习")
        self.root.geometry(f"{config.width}x{config.height}+100+100")
        self.root.configure(bg="#111820")
        self.canvas = tk.Canvas(self.root, width=config.width, height=config.height, highlightthickness=0, bg="#111820")
        self.canvas.pack()
        self._x = config.width // 4
        self._y = config.height // 2
        self._target = (config.width * 3 // 4, config.height // 2)
        self._frame_id = 0
        self._closed = False
        self.draw()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def apply_virtual_key(self, event: VirtualKeyEvent) -> None:
        if self._closed or event.state is not KeyState.PRESSED:
            return
        step = self.config.cell
        delta = {
            KeyCode.LEFT.value: (-step, 0),
            KeyCode.RIGHT.value: (step, 0),
            KeyCode.UP.value: (0, -step),
            KeyCode.DOWN.value: (0, step),
        }.get(event.key_code)
        if delta is None:
            return
        self._x = int(np.clip(self._x + delta[0], 32, self.config.width - 64))
        self._y = int(np.clip(self._y + delta[1], 48, self.config.height - 48))
        self.draw()
        self.root.update_idletasks()

    def capture_screen(self) -> FramePacket:
        """Capture this game window via the same whole-screen DXGI route."""
        import dxcam
        camera = dxcam.create(output_idx=0, output_color="BGRA")
        frame = camera.grab(new_frame_only=False)
        if frame is None:
            raise RuntimeError("screen capture returned no frame")
        self._frame_id += 1
        return FramePacket(
            frame_id=f"game-{self._frame_id:08d}",
            mono_ns=time.monotonic_ns(),
            pixels=np.ascontiguousarray(frame[:, :, :4], dtype=np.uint8),
            source="dxgi-full-screen",
        )

    def draw(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_text(20, 20, anchor="w", text="PIXEL-ONLY 2D WORLD", fill="#9ab1c0", font=("Segoe UI", 11, "bold"))
        self.canvas.create_rectangle(24, 42, self.config.width - 24, self.config.height - 24, outline="#355064")
        tx, ty = self._target
        self.canvas.create_rectangle(tx, ty, tx + 48, ty + 48, fill="#27b9e8", outline="")
        self.canvas.create_oval(self._x, self._y, self._x + 32, self._y + 32, fill="#54d86a", outline="")
        self.canvas.create_text(tx + 24, ty + 64, text="目标", fill="#aac0ce")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()
    Direct2DGame(GameConfig(args.width, args.height)).run()


if __name__ == "__main__":
    main()
