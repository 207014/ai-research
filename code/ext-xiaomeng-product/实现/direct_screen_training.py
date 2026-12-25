"""Direct 60 FPS whole-screen training loop.

The capture loop never reads window/game state. It publishes only immutable
BGRA frames; the learner consumes the newest frame and emits pixel-derived
features. Actions are isolated virtual events, so this loop cannot type into
the user's desktop.
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from screen_teaching_contracts import FramePacket
from virtual_keyboard import KeyCode, VirtualKeyboard
from virtual_mouse import VirtualMouse
from visual_compute_backend import create_visual_backend
from device_runtime import DeviceRequest, DeviceSelector
from visual_learner_v2 import VisualLearnerV2


@dataclass
class TrainingStats:
    captured: int = 0
    processed: int = 0
    dropped: int = 0
    actions: int = 0
    last_change: float = 0.0
    capture_fps: float = 0.0
    process_fps: float = 0.0


class DxgiFrameSource:
    def __init__(self):
        import dxcam
        self.camera = dxcam.create(output_idx=0, output_color="BGRA")
        self.camera.start(target_fps=60, video_mode=True)
        self.seq = 0
        self.last_ns = 0

    def capture(self):
        frame = self.camera.get_latest_frame()
        if frame is None:
            frame = self.camera.grab(new_frame_only=False)
        if frame is None:
            raise RuntimeError("DXGI returned no frame")
        self.seq += 1
        now = max(time.monotonic_ns(), self.last_ns + 1)
        self.last_ns = now
        return self.seq, now, frame

    def close(self):
        stop = getattr(self.camera, "stop", None)
        if callable(stop):
            stop()


class DirectScreenTraining:
    def __init__(self, seconds: float, target_fps: float = 60.0):
        self.seconds = float(seconds)
        self.period = 1.0 / float(target_fps)
        self.source = DxgiFrameSource()
        device, audit = DeviceSelector().select(DeviceRequest())
        self.device = device
        self.audit = audit
        self.backend = create_visual_backend(device or "cpu")
        self.visual = VisualLearnerV2(
            compute_backend=self.backend,
            analysis_max_side=320,
            analysis_mode="preview",
        )
        self.keyboard = VirtualKeyboard()
        self.mouse = VirtualMouse()
        self.stats = TrainingStats()
        self._latest: Optional[FramePacket] = None
        self._latest_lock = threading.Lock()
        self._stop = threading.Event()
        self._start = 0.0
        self._last_processed_id = ""

    def run(self):
        self._start = time.monotonic()
        capture_thread = threading.Thread(target=self._capture_loop, name="screen-capture-60hz", daemon=True)
        process_thread = threading.Thread(target=self._process_loop, name="screen-learner", daemon=True)
        capture_thread.start()
        process_thread.start()
        deadline = self._start + self.seconds
        try:
            while time.monotonic() < deadline:
                time.sleep(0.5)
                self._print_status()
        finally:
            self._stop.set()
            capture_thread.join(timeout=2.0)
            process_thread.join(timeout=2.0)
            self.source.close()
            self._print_status(final=True)

    def _capture_loop(self):
        next_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                seq, mono_ns, frame = self.source.capture()
                with self._latest_lock:
                    if self._latest is not None:
                        self.stats.dropped += 1
                    self._latest = (seq, mono_ns, frame)
                self.stats.captured += 1
            except Exception as error:
                print(f"[CAPTURE_ERROR] {type(error).__name__}: {error}")
                self._stop.set()
                return
            next_tick += self.period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()

    def _process_loop(self):
        while not self._stop.is_set():
            with self._latest_lock:
                packet = self._latest
                self._latest = None
            if packet is None:
                time.sleep(0.001)
                continue
            seq, mono_ns, raw_frame = packet
            if seq == self._last_processed_id:
                continue
            self._last_processed_id = seq
            pixels = np.array(raw_frame[:, :, :4], dtype=np.uint8, copy=True, order="C")
            # Explicitly exercise the verified GPU primitives on every consumed
            # frame; object tracking remains a separate CPU/stateful stage.
            gray = self.backend.gray(pixels, color_order="BGRA")
            _ = self.backend.gabor(gray)
            result = self.visual.feed_frame(
                pixels,
                ts=mono_ns / 1e9,
                color_patch=pixels,
                color_order="BGRA",
            )
            if result is not None:
                self.stats.last_change = float(result["frame"].get("change_magnitude", 0.0))
            self.stats.processed += 1

    def _print_status(self, final=False):
        elapsed = max(time.monotonic() - self._start, 1e-6)
        self.stats.capture_fps = self.stats.captured / elapsed
        self.stats.process_fps = self.stats.processed / elapsed
        health = self.backend.health
        marker = "FINAL" if final else "LIVE"
        print(
            f"[{marker}] capture={self.stats.capture_fps:.1f}fps "
            f"process={self.stats.process_fps:.1f}fps "
            f"captured={self.stats.captured} processed={self.stats.processed} "
            f"dropped={self.stats.dropped} change={self.stats.last_change:.4f} "
            f"backend={health.backend.value} kernel_validated={health.probe_succeeded}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run direct 60 FPS whole-screen training")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    DirectScreenTraining(args.seconds).run()


if __name__ == "__main__":
    main()
