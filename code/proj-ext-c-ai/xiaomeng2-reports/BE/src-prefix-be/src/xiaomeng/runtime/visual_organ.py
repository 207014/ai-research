"""Persistent visual organ that survives environment/window lifecycles."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from xiaomeng.environments.screen_contracts import FramePacket
from xiaomeng.runtime.perception import (
    FrameObserver,
    FrameObserverFactory,
    NeutralObserverStats,
    ObserverStatsView,
    default_frame_observer_factory,
)


class PersistentVisualOrgan:
    """Always-running visual organ with dynamic source attachment.

    When no source exists it remains UNAVAILABLE and waits. It never emits a
    synthetic frame. Attaching a source starts frame capture immediately;
    detaching returns to waiting without destroying the organ.

    The organ also reports the substrate capability of the body it runs on.
    Hardware is the body's substrate, not the subject's semantics
    (``路线A-学习闭环闭合设计-20260909.md`` §2.1), so the subject-facing view is a
    neutral tier: a slower machine yields a slower subject, not a different
    program. Device and vendor detail is only reachable through the
    operator-facing diagnostics.

    **环境无关（T23 / G5）**：连续观察器的**实现**由环境适配器声明并注入
    （`observer_factory`）；主体层不 import 任何具体环境的观察器模块。未注入时
    按登记表取唯一的通用实现，取不到就失败闭合——绝不伪造帧。
    """

    def __init__(
        self,
        *,
        target_hz: float = 120.0,
        buffer_size: int = 240,
        probe_substrate: bool = False,
        substrate_probe_timeout: float = 20.0,
        observer_factory: FrameObserverFactory | None = None,
    ) -> None:
        self.target_hz = target_hz
        self.buffer_size = buffer_size
        self._lock = threading.RLock()
        self._source: Callable[[], FramePacket] | None = None
        self._observer: FrameObserver | None = None
        self._observer_factory = observer_factory
        self._stop = threading.Event()
        self._supervisor: threading.Thread | None = None
        self.status = "UNAVAILABLE"
        self._substrate_probe_timeout = float(substrate_probe_timeout)
        self._substrate_probe_started = False
        if probe_substrate:
            self.start_substrate_probe()

    def start(self) -> None:
        if self._supervisor and self._supervisor.is_alive():
            return
        self._stop.clear()
        self._supervisor = threading.Thread(target=self._run, name="xiaomeng-persistent-vision", daemon=True)
        self._supervisor.start()

    def attach(self, source: Callable[[], FramePacket]) -> None:
        if not callable(source):
            raise TypeError("visual source must be callable")
        factory = self._observer_factory or default_frame_observer_factory()
        with self._lock:
            self._source = source
            if self._observer is not None:
                self._observer.stop()
            self._observer = factory(
                source, target_hz=self.target_hz, buffer_size=self.buffer_size)
            self._observer.start()
            self.status = "AVAILABLE"

    def detach(self) -> None:
        with self._lock:
            if self._observer is not None:
                self._observer.stop()
            self._observer = None
            self._source = None
            self.status = "UNAVAILABLE"

    def latest(self):
        with self._lock:
            return self._observer.latest() if self._observer is not None else None

    def latest_capture(self):
        """Expose capture evidence without manufacturing a motion estimate."""
        with self._lock:
            if self._observer is None:
                return None
            method = getattr(self._observer, "latest_capture", None)
            if callable(method):
                return method()
            latest = self._observer.latest()
            if latest is None:
                return None
            sample = latest[0]
            # Legacy providers do not guarantee immutable pixel ownership.
            return FramePacket(
                frame_id=sample.frame_id, mono_ns=sample.mono_ns,
                pixels=sample.pixels, source=getattr(sample, "space_id", "continuous-observer"),
                sequence=getattr(sample, "sequence", None))

    def recent(self, *args, **kwargs):
        with self._lock:
            return self._observer.recent(*args, **kwargs) if self._observer is not None else ()

    def stats(self) -> ObserverStatsView:
        with self._lock:
            if self._observer is not None:
                return self._observer.stats()
            return NeutralObserverStats(
                target_hz=self.target_hz, last_error="no visual source attached")

    def start_substrate_probe(self, *, timeout: float | None = None) -> bool:
        """Begin a bounded, background substrate measurement.

        Never raises and never fabricates a result: while the measurement runs
        the capability reports the CPU tier, and an unusable substrate stays
        CPU_ONLY. Returns True when a measurement was started or already ran.
        """
        with self._lock:
            if self._substrate_probe_started:
                return False
            self._substrate_probe_started = True
        limit = self._substrate_probe_timeout if timeout is None else float(timeout)

        def run() -> None:
            try:
                from xiaomeng.modalities.vision.learner import warm_gabor_substrate
            except Exception:
                return
            try:
                warm_gabor_substrate(timeout=limit)
            except Exception:
                pass

        threading.Thread(target=run, name="xiaomeng-organ-substrate-probe", daemon=True).start()
        return True

    def capability_status(self) -> dict[str, Any]:
        """Subject-facing substrate tier; never contains a device or vendor name."""
        try:
            from xiaomeng.modalities.vision.learner import gabor_capability
        except Exception:
            return {
                "tier": "cpu_only",
                "label": "no measured accelerated substrate; CPU path active",
                "reason": "substrate capability unavailable",
                "accelerated": False,
            }
        try:
            return dict(gabor_capability())
        except Exception:
            return {
                "tier": "cpu_only",
                "label": "no measured accelerated substrate; CPU path active",
                "reason": "substrate capability unavailable",
                "accelerated": False,
            }

    def substrate_diagnostics(self) -> dict[str, Any]:
        """Operator-facing measurement detail; may name devices."""
        try:
            from xiaomeng.modalities.vision.device_runtime import cached_capability
        except Exception:
            return {"available": False}
        try:
            capability = cached_capability()
        except Exception:
            capability = None
        if capability is None:
            return {"available": False}
        return {"available": True, **capability.to_operator_dict()}

    def stop(self) -> None:
        self._stop.set()
        self.detach()
        if self._supervisor:
            self._supervisor.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(0.1):
            with self._lock:
                observer = self._observer
                if observer is not None and observer.stats().last_error:
                    self.status = "DEGRADED"
