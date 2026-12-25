"""Continuous, resolution-adaptive frame observation for the live runtime."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from threading import Condition, Event, Thread, current_thread
from typing import Callable

from xiaomeng.environments.screen_contracts import FramePacket
from xiaomeng.modalities.vision.realtime_motion import AdaptiveMotionTracker

from .continuous_contracts import FrameSample, MotionEstimate


@dataclass(frozen=True)
class ObserverStats:
    """Measured visual-pipeline state, never a configured performance claim."""

    target_hz: float
    actual_hz: float
    frame_count: int
    dropped_frames: int
    last_error: str | None
    capture_hz: float = 0.0
    analysis_hz: float = 0.0
    captured_frames: int = 0
    analyzed_frames: int = 0
    dropped_capture_frames: int = 0
    dropped_analysis_frames: int = 0
    duplicate_capture_frames: int = 0
    backend: str = "uninitialized"
    device_name: str | None = None
    device_id: str | None = None
    resolution: tuple[int, int] | None = None
    resize_count: int = 0
    fallback_reason: str | None = None
    configured_target_hz: float = 0.0
    active_target_hz: float = 0.0
    performance_tier: str = "uninitialized"
    required_floor_hz: float = 0.0
    below_required_floor: bool = False
    recent_capture_hz: float = 0.0
    recent_analysis_hz: float = 0.0
    recent_pipeline_hz: float = 0.0
    performance_reason: str | None = None
    capture_service_p90_ms: float = 0.0
    analysis_service_p90_ms: float = 0.0
    estimated_sustainable_hz: float = 0.0
    space_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_hz": self.target_hz,
            "actual_hz": self.actual_hz,
            "frame_count": self.frame_count,
            "dropped_frames": self.dropped_frames,
            "last_error": self.last_error,
            "capture_hz": self.capture_hz,
            "analysis_hz": self.analysis_hz,
            "captured_frames": self.captured_frames,
            "analyzed_frames": self.analyzed_frames,
            "dropped_capture_frames": self.dropped_capture_frames,
            "dropped_analysis_frames": self.dropped_analysis_frames,
            "duplicate_capture_frames": self.duplicate_capture_frames,
            "backend": self.backend,
            "device_name": self.device_name,
            "device_id": self.device_id,
            "resolution": None if self.resolution is None else list(self.resolution),
            "resize_count": self.resize_count,
            "fallback_reason": self.fallback_reason,
            "configured_target_hz": self.configured_target_hz,
            "active_target_hz": self.active_target_hz,
            "performance_tier": self.performance_tier,
            "required_floor_hz": self.required_floor_hz,
            "below_required_floor": self.below_required_floor,
            "recent_capture_hz": self.recent_capture_hz,
            "recent_analysis_hz": self.recent_analysis_hz,
            "recent_pipeline_hz": self.recent_pipeline_hz,
            "performance_reason": self.performance_reason,
            "capture_service_p90_ms": self.capture_service_p90_ms,
            "analysis_service_p90_ms": self.analysis_service_p90_ms,
            "estimated_sustainable_hz": self.estimated_sustainable_hz,
            "space_id": self.space_id,
        }


class ContinuousFrameObserver:
    """Capture and analyse real frames independently without stale-frame backlog.

    The capture thread owns cadence. The analysis thread always takes the most
    recent available frame, so expensive analysis can discard old pending
    observations but cannot delay acquisition or fabricate a frame.
    """

    _PERFORMANCE_WINDOW_SECONDS = 2.0
    _PERFORMANCE_REVIEW_SECONDS = 0.5
    # OpenCL context creation and kernel compilation happen on the first
    # analysed frame. A one-second window measured that startup cost as if it
    # were steady state and permanently throttled a healthy GPU to 30Hz.
    _PERFORMANCE_WARMUP_SECONDS = 8.0
    _RECOVERY_HOLD_SECONDS = 8.0
    _NORMAL_FLOOR_HZ = 60.0
    _DEGRADED_FLOOR_HZ = 30.0
    _CPU_SURVIVAL_FLOOR_HZ = 1.0

    def __init__(
        self,
        capture: Callable[[], FramePacket],
        *,
        target_hz: float = 120.0,
        buffer_size: int = 240,
        motion_backend: str = "auto",
    ) -> None:
        if target_hz <= 0 or buffer_size < 3:
            raise ValueError("target_hz and buffer_size must be positive")
        self.capture = capture
        self.target_hz = float(target_hz)
        self._configured_buffer_size = int(buffer_size)
        # A 1080p BGRA frame is about 8 MiB. Retaining the historical 240-frame
        # deque would consume nearly 2 GiB before Python object overhead and
        # force paging, starving the capture/analysis workers. Evidence is
        # already persisted by the production lifecycle; this in-memory deque
        # only needs a short causal window and the latest frame.
        self._buffer_memory_limit_bytes = 128 * 1024 * 1024
        self._active_target_hz = min(self.target_hz, self._NORMAL_FLOOR_HZ)
        self._period = 1.0 / self._active_target_hz
        self._cadence_revision = 0
        self._buffer: deque[tuple[FrameSample, MotionEstimate]] = deque(maxlen=buffer_size)
        self._tracker = AdaptiveMotionTracker(backend=motion_backend)
        self._condition = Condition()
        self._stop = Event()
        self._capture_thread: Thread | None = None
        self._analysis_thread: Thread | None = None
        self._pending: FramePacket | None = None
        self._latest_capture: FramePacket | None = None
        self._captured_frames = 0
        self._analyzed_frames = 0
        self._dropped_capture_frames = 0
        self._dropped_analysis_frames = 0
        self._duplicate_capture_frames = 0
        self._dropped_buffer_frames = 0
        self._last_error: str | None = None
        self._last_capture_ns = 0
        self._last_capture_frame_id: str | None = None
        self._started_ns = 0
        self._started_at = 0.0
        self._capture_times: deque[float] = deque()
        self._analysis_times: deque[float] = deque()
        self._capture_durations: deque[float] = deque(maxlen=256)
        self._analysis_durations: deque[float] = deque(maxlen=256)
        self._last_performance_review_at = 0.0
        self._last_tier_change_at = 0.0
        self._performance_tier = "normal_60hz"
        self._required_floor_hz = min(self.target_hz, self._NORMAL_FLOOR_HZ)
        self._below_required_floor = False
        self._performance_reason = "starting from the native-resolution 60Hz baseline"
        self._last_space_id: str | None = None

    def start(self) -> None:
        if (self._capture_thread and self._capture_thread.is_alive()) or (
            self._analysis_thread and self._analysis_thread.is_alive()
        ):
            raise RuntimeError("observer already running")
        with self._condition:
            self._pending = None
            self._latest_capture = None
            self._started_ns = time.monotonic_ns()
            self._last_capture_ns = 0
            self._last_capture_frame_id = None
            self._started_at = time.monotonic()
            self._capture_times.clear()
            self._analysis_times.clear()
            self._capture_durations.clear()
            self._analysis_durations.clear()
            self._last_performance_review_at = 0.0
            self._last_tier_change_at = self._started_at
            self._active_target_hz = min(self.target_hz, self._NORMAL_FLOOR_HZ)
            self._period = 1.0 / self._active_target_hz
            self._cadence_revision += 1
            self._performance_tier = "normal_60hz"
            self._required_floor_hz = min(self.target_hz, self._NORMAL_FLOOR_HZ)
            self._below_required_floor = False
            self._performance_reason = "starting from the native-resolution 60Hz baseline"
            self._last_space_id = None
        self._stop.clear()
        self._capture_thread = Thread(target=self._capture_loop, name="xiaomeng-frame-capture", daemon=True)
        self._analysis_thread = Thread(target=self._analysis_loop, name="xiaomeng-frame-analysis", daemon=True)
        self._capture_thread.start()
        self._analysis_thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        for thread in (self._capture_thread, self._analysis_thread):
            if thread and thread is not current_thread():
                thread.join(timeout=2.0)
        self._tracker.close()

    def latest_capture(self) -> FramePacket | None:
        """Latest immutable captured frame, independent of motion-analysis progress."""
        with self._condition:
            return self._latest_capture if not self._stop.is_set() else None

    def latest(self) -> tuple[FrameSample, MotionEstimate] | None:
        with self._condition:
            return self._buffer[-1] if self._buffer else None

    def recent(self, start_ns: int = 0, end_ns: int | None = None) -> tuple[tuple[FrameSample, MotionEstimate], ...]:
        end_ns = end_ns if end_ns is not None else 2**63 - 1
        with self._condition:
            return tuple(item for item in self._buffer if start_ns <= item[0].mono_ns <= end_ns)

    def stats(self) -> ObserverStats:
        with self._condition:
            now = time.monotonic_ns()
            elapsed = (now - self._started_ns) / 1_000_000_000 if self._started_ns else 0.0
            capture_hz = self._captured_frames / elapsed if elapsed > 0 else 0.0
            analysis_hz = self._analyzed_frames / elapsed if elapsed > 0 else 0.0
            review_now = time.monotonic()
            recent_capture_hz, recent_analysis_hz = self._recent_rates_locked(review_now)
            recent_pipeline_hz = self._pipeline_rate(recent_capture_hz, recent_analysis_hz)
            capture_p90 = self._percentile_90(self._capture_durations)
            analysis_p90 = self._percentile_90(self._analysis_durations)
            info = self._tracker.info
            return ObserverStats(
                target_hz=self._active_target_hz,
                actual_hz=recent_capture_hz if recent_capture_hz > 0 else capture_hz,
                frame_count=self._analyzed_frames,
                dropped_frames=self._dropped_capture_frames + self._dropped_analysis_frames + self._dropped_buffer_frames,
                last_error=self._last_error,
                capture_hz=capture_hz,
                analysis_hz=analysis_hz,
                captured_frames=self._captured_frames,
                analyzed_frames=self._analyzed_frames,
                dropped_capture_frames=self._dropped_capture_frames,
                dropped_analysis_frames=self._dropped_analysis_frames,
                duplicate_capture_frames=self._duplicate_capture_frames,
                backend=info.backend,
                device_name=info.device_name,
                device_id=info.device_id,
                resolution=info.resolution,
                resize_count=info.resize_count,
                fallback_reason=info.fallback_reason,
                configured_target_hz=self.target_hz,
                active_target_hz=self._active_target_hz,
                performance_tier=self._performance_tier,
                required_floor_hz=self._required_floor_hz,
                below_required_floor=self._below_required_floor,
                recent_capture_hz=recent_capture_hz,
                recent_analysis_hz=recent_analysis_hz,
                recent_pipeline_hz=recent_pipeline_hz,
                performance_reason=self._performance_reason,
                capture_service_p90_ms=capture_p90 * 1_000.0,
                analysis_service_p90_ms=analysis_p90 * 1_000.0,
                estimated_sustainable_hz=self._sustainable_ceiling_locked(),
                space_id=self._last_space_id,
            )

    def _capture_loop(self) -> None:
        next_tick = time.monotonic()
        cadence_revision = self._cadence_revision
        while not self._stop.is_set():
            capture_started_at = time.monotonic()
            try:
                packet = self.capture()
                capture_finished_at = time.monotonic()
                with self._condition:
                    if packet.mono_ns <= self._last_capture_ns:
                        raise RuntimeError("capture returned non-monotonic frame")
                    self._last_capture_ns = packet.mono_ns
                    self._last_space_id = packet.source
                    self._captured_frames += 1
                    self._last_error = None
                    self._capture_durations.append(capture_finished_at - capture_started_at)
                    # A provider may return the latest surface more than once
                    # (DXGI has no portable frame counter). Keep measuring its
                    # service cost, but only a new provider identity is real
                    # visual evidence and may enter motion analysis.
                    if packet.frame_id == self._last_capture_frame_id:
                        self._duplicate_capture_frames += 1
                    else:
                        if self._pending is not None:
                            self._dropped_analysis_frames += 1
                        self._pending = packet
                        self._latest_capture = packet
                        self._last_capture_frame_id = packet.frame_id
                        self._capture_times.append(capture_finished_at)
                    self._review_performance_locked(capture_finished_at)
                    period = self._period
                    next_revision = self._cadence_revision
                    self._condition.notify()
            except Exception as exc:
                capture_finished_at = time.monotonic()
                with self._condition:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._review_performance_locked(capture_finished_at)
                    period = self._period
                    next_revision = self._cadence_revision
            if next_revision != cadence_revision:
                next_tick = capture_finished_at + period
                cadence_revision = next_revision
            else:
                next_tick += period
            remaining = next_tick - time.monotonic()
            if remaining > 0:
                # Windows waitable timers commonly wake on a ~15.6ms
                # quantum. Keep the final millisecond for a high-resolution
                # yield loop so a 60Hz cadence is not measured as 58Hz.
                if remaining > 0.002:
                    self._stop.wait(remaining - 0.001)
                while not self._stop.is_set() and time.monotonic() < next_tick:
                    time.sleep(0)
                continue
            missed = max(1, int((-remaining) / period) + 1)
            with self._condition:
                self._dropped_capture_frames += missed
            next_tick += missed * period

    def _analysis_loop(self) -> None:
        while not self._stop.is_set():
            with self._condition:
                while self._pending is None and not self._stop.is_set():
                    self._condition.wait(timeout=0.1)
                if self._stop.is_set():
                    return
                packet = self._pending
                self._pending = None
            assert packet is not None
            analysis_started_at = time.monotonic()
            try:
                # FramePacket already owns an immutable, contiguous BGRA copy.
                sample = FrameSample(
                    packet.frame_id,
                    packet.mono_ns,
                    packet.pixels,
                    "",
                    f"frame:{packet.frame_id}",
                    0,
                    packet.source,
                    # Carry the transport's arrival sequence through analysis
                    # unchanged: the capture backend counted it, and a consumer
                    # (the body's own causal verifier) needs the exact value the
                    # source reported, not a re-derived one.
                    getattr(packet, "sequence", None),
                )
                estimate = self._tracker.estimate(sample)
                analysis_finished_at = time.monotonic()
                with self._condition:
                    self._resize_buffer_for_frame_locked(sample.pixels.nbytes)
                    if len(self._buffer) == self._buffer.maxlen:
                        self._dropped_buffer_frames += 1
                    self._buffer.append((sample, estimate))
                    self._analyzed_frames += 1
                    self._last_error = None
                    self._analysis_times.append(analysis_finished_at)
                    self._analysis_durations.append(analysis_finished_at - analysis_started_at)
                    self._review_performance_locked(analysis_finished_at)
            except Exception as exc:
                with self._condition:
                    self._last_error = f"{type(exc).__name__}: {exc}"

    def _resize_buffer_for_frame_locked(self, frame_bytes: int) -> None:
        """Bound retained full frames by memory while preserving newest history."""
        if frame_bytes <= 0:
            return
        memory_limit = max(frame_bytes * 3, self._buffer_memory_limit_bytes)
        capacity = max(3, min(self._configured_buffer_size, memory_limit // frame_bytes))
        if capacity >= self._buffer.maxlen:
            return
        retained = list(self._buffer)[-capacity:]
        self._dropped_buffer_frames += max(0, len(self._buffer) - len(retained))
        self._buffer = deque(retained, maxlen=int(capacity))

    @staticmethod
    def _pipeline_rate(capture_hz: float, analysis_hz: float) -> float:
        if capture_hz <= 0 or analysis_hz <= 0:
            return 0.0
        return min(capture_hz, analysis_hz)

    @staticmethod
    def _rate(events: deque[float]) -> float:
        if len(events) < 2:
            return 0.0
        elapsed = events[-1] - events[0]
        return (len(events) - 1) / elapsed if elapsed > 0 else 0.0

    @staticmethod
    def _percentile_90(values: deque[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * 0.9))]

    def _recent_rates_locked(self, now: float) -> tuple[float, float]:
        cutoff = now - self._PERFORMANCE_WINDOW_SECONDS
        for events in (self._capture_times, self._analysis_times):
            while len(events) > 1 and events[0] < cutoff:
                events.popleft()
        return self._rate(self._capture_times), self._rate(self._analysis_times)

    def _set_active_target_locked(
        self,
        *,
        target_hz: float,
        tier: str,
        required_floor_hz: float,
        reason: str,
        now: float,
    ) -> None:
        target_hz = min(self.target_hz, max(self._CPU_SURVIVAL_FLOOR_HZ, target_hz))
        changed = abs(target_hz - self._active_target_hz) > 0.001
        self._active_target_hz = target_hz
        self._period = 1.0 / target_hz
        self._performance_tier = tier
        self._required_floor_hz = min(target_hz, required_floor_hz)
        self._performance_reason = reason
        if changed:
            self._cadence_revision += 1
            self._last_tier_change_at = now

    def _sustainable_ceiling_locked(self) -> float:
        capture_duration = self._percentile_90(self._capture_durations)
        analysis_duration = self._percentile_90(self._analysis_durations)
        longest = max(capture_duration, analysis_duration)
        return 1.0 / longest if longest > 0 else 0.0

    def _review_performance_locked(self, now: float) -> None:
        """Adjust cadence only from measured real work; never from a desired FPS."""
        elapsed = now - self._started_at
        if elapsed < self._PERFORMANCE_WARMUP_SECONDS and (self._captured_frames or self._analyzed_frames):
            return
        if now - self._last_performance_review_at < self._PERFORMANCE_REVIEW_SECONDS:
            return
        self._last_performance_review_at = now
        capture_hz, analysis_hz = self._recent_rates_locked(now)
        pipeline_hz = self._pipeline_rate(capture_hz, analysis_hz)
        if pipeline_hz <= 0:
            return

        normal_floor = min(self.target_hz, self._NORMAL_FLOOR_HZ)
        degraded_floor = min(self.target_hz, self._DEGRADED_FLOOR_HZ)
        survival_floor = min(self.target_hz, self._CPU_SURVIVAL_FLOOR_HZ)
        backend = self._tracker.info.backend
        self._below_required_floor = pipeline_hz < self._required_floor_hz

        if self._active_target_hz > degraded_floor + 0.001:
            if pipeline_hz < normal_floor * 0.9:
                # Keep acquisition at the 60Hz baseline while the capture
                # worker itself can sustain at least the 30Hz constrained
                # floor.  Analysis and transition settlement may temporarily
                # lag and discard stale frames; lowering the producer cadence
                # in response would make the real screen stream slower than
                # the available hardware requires.
                if capture_hz < degraded_floor:
                    self._set_active_target_locked(
                        target_hz=degraded_floor,
                        tier="degraded_30hz",
                        required_floor_hz=degraded_floor,
                        reason=(
                            f"real capture throughput {capture_hz:.1f}Hz is below the "
                            f"{normal_floor:.0f}Hz 1080p baseline; using the 30Hz constrained tier"
                        ),
                        now=now,
                    )
                else:
                    self._performance_tier = "degraded_30hz"
                    self._required_floor_hz = degraded_floor
                    self._performance_reason = (
                        f"real capture {capture_hz:.1f}Hz remains live while end-to-end analysis "
                        f"measures {pipeline_hz:.1f}Hz; retaining the 60Hz producer cadence"
                    )
                self._below_required_floor = pipeline_hz < degraded_floor
            else:
                self._performance_tier = "normal_60hz"
                self._required_floor_hz = normal_floor
                self._performance_reason = (
                    f"real end-to-end throughput {pipeline_hz:.1f}Hz; retaining native-resolution cadence"
                )
                self._below_required_floor = pipeline_hz < normal_floor
            return

        if self._active_target_hz > survival_floor + 0.001:
            # A CPU stream that sustains 2-29Hz is still useful continuous
            # observation.  Dropping it to the 1Hz survival tier merely
            # because it is below the 30Hz target discards available evidence
            # and makes the system slower than the hardware requires.  Enter
            # survival only when the measured pipeline is actually near the
            # 1Hz floor.
            # Acquisition has its own worker. Slow analysis must not lower a
            # healthy producer to 1Hz and starve action-consequence observation.
            capture_service = self._percentile_90(self._capture_durations)
            if (capture_hz < max(2.0, survival_floor * 1.5)
                    or capture_service >= 1.0 / max(2.0, survival_floor * 1.5)):
                if backend == "cpu":
                    self._set_active_target_locked(
                        target_hz=survival_floor,
                        tier="cpu_survival_1hz",
                        required_floor_hz=survival_floor,
                        reason=(
                            f"CPU visual path measured {pipeline_hz:.1f}Hz below the 30Hz constrained tier; "
                            "preserving real 1Hz observation instead of replaying frames"
                        ),
                        now=now,
                    )
                    self._below_required_floor = pipeline_hz < survival_floor
                else:
                    self._performance_tier = "below_30hz"
                    self._required_floor_hz = degraded_floor
                    self._performance_reason = (
                        f"real {backend} path measured {pipeline_hz:.1f}Hz below 30Hz; "
                        "the observer will not fabricate frames or silently lower the required floor"
                    )
                    self._below_required_floor = True
                return
            self._performance_tier = "degraded_30hz"
            self._required_floor_hz = degraded_floor
            self._performance_reason = (
                f"real end-to-end throughput {pipeline_hz:.1f}Hz in the constrained native-resolution tier"
            )
            self._below_required_floor = pipeline_hz < degraded_floor
            if self._may_try_recovery_locked(now, normal_floor, pipeline_hz):
                self._set_active_target_locked(
                    target_hz=normal_floor,
                    tier="probing_recovery",
                    required_floor_hz=normal_floor,
                    reason="measured capture and analysis service times support a renewed 60Hz baseline probe",
                    now=now,
                )
                self._below_required_floor = False
            return

        self._performance_tier = "cpu_survival_1hz"
        self._required_floor_hz = survival_floor
        self._below_required_floor = pipeline_hz < survival_floor
        self._performance_reason = (
            f"CPU survival observation measured {pipeline_hz:.1f}Hz; native pixels remain continuous evidence"
        )
        if self._may_try_recovery_locked(now, degraded_floor, pipeline_hz):
            self._set_active_target_locked(
                target_hz=degraded_floor,
                tier="probing_recovery",
                required_floor_hz=degraded_floor,
                reason="measured capture and analysis service times support a renewed 30Hz constrained probe",
                now=now,
            )
            self._below_required_floor = False

    def _may_try_recovery_locked(self, now: float, required_hz: float, pipeline_hz: float) -> bool:
        # Service-time inversion is too optimistic on Windows: a 15.6ms
        # scheduling quantum can make a real 35Hz stream look like a 62.5Hz
        # sustainable worker. Recovery must first be supported by the actual
        # recent end-to-end throughput, then by service-time evidence.
        # A cadence probe can finish just after the observer's 2-second
        # window rolls over, making a healthy ~26-29Hz stream look slightly
        # below the 30Hz floor.  Permit recovery when measured service time
        # still supports the requested tier; the sustainable-ceiling check
        # below prevents a genuinely slow worker from oscillating upward.
        if pipeline_hz < required_hz * 0.8:
            return False
        if now - self._last_tier_change_at < self._RECOVERY_HOLD_SECONDS:
            return False
        return self._sustainable_ceiling_locked() >= required_hz
