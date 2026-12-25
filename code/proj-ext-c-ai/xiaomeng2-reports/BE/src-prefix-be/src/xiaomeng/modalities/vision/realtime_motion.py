"""Resolution-adaptive, GPU-first full-frame motion analysis.

This module is deliberately limited to one truthful visual primitive: compare
two complete BGRA frames and report how much changed plus the changed-pixel
centroid.  It has no game, object, colour, or window assumptions.  A display
or window may change size at any time; that boundary resets motion continuity
instead of inventing coordinates across two incompatible pixel spaces.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Any, TYPE_CHECKING

import numpy as np

from xiaomeng.modalities.vision.opencl_utils import build_opencl_program

if TYPE_CHECKING:
    from xiaomeng.continuous.continuous_contracts import FrameSample, MotionEstimate


_LOCAL_SIZE = 256
_MOTION_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable

__kernel void motion_groups(
    __global const uchar4 *current,
    __global const uchar4 *previous,
    __global uint *groups,
    const uint pixel_count,
    const uint width)
{
    const uint index = get_global_id(0);
    const uint local_id = get_local_id(0);
    __local uint counts[256];
    __local uint sum_x[256];
    __local uint sum_y[256];

    uint changed = 0;
    uint x = 0;
    uint y = 0;
    if (index < pixel_count) {
        const uchar4 now = current[index];
        const uchar4 before = previous[index];
        const int delta_b = abs((int)now.x - (int)before.x);
        const int delta_g = abs((int)now.y - (int)before.y);
        const int delta_r = abs((int)now.z - (int)before.z);
        changed = max(delta_b, max(delta_g, delta_r)) > 8;
        x = index % width;
        y = index / width;
    }
    counts[local_id] = changed;
    sum_x[local_id] = changed ? x : 0;
    sum_y[local_id] = changed ? y : 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (local_id == 0) {
        uint count = 0;
        uint total_x = 0;
        uint total_y = 0;
        for (uint item = 0; item < get_local_size(0); ++item) {
            count += counts[item];
            total_x += sum_x[item];
            total_y += sum_y[item];
        }
        const uint base = get_group_id(0) * 3;
        groups[base] = count;
        groups[base + 1] = total_x;
        groups[base + 2] = total_y;
    }
}

__kernel void reduce_groups(
    __global const uint *groups,
    const uint group_count,
    __global uint *result)
{
    const uint local_id = get_local_id(0);
    __local uint counts[256];
    __local uint sum_x[256];
    __local uint sum_y[256];
    uint count = 0;
    uint total_x = 0;
    uint total_y = 0;
    for (uint item = local_id; item < group_count; item += get_local_size(0)) {
        const uint base = item * 3;
        count += groups[base];
        total_x += groups[base + 1];
        total_y += groups[base + 2];
    }
    counts[local_id] = count;
    sum_x[local_id] = total_x;
    sum_y[local_id] = total_y;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (local_id == 0) {
        count = 0;
        total_x = 0;
        total_y = 0;
        for (uint item = 0; item < get_local_size(0); ++item) {
            count += counts[item];
            total_x += sum_x[item];
            total_y += sum_y[item];
        }
        result[0] = count;
        result[1] = total_x;
        result[2] = total_y;
    }
}
"""


def _contracts():
    """Delay the legacy continuous-contract import to avoid package cycles."""
    from xiaomeng.continuous.continuous_contracts import MotionEstimate, TrackingStatus
    return MotionEstimate, TrackingStatus


# Historical conservative threshold, used only until the substrate probe has
# measured this machine. The measured crossover replaces it; the probe's
# measurement lives in the substrate layer and never names a device.
_DEFAULT_MIN_GPU_PIXELS = 512_000


def _measured_min_gpu_pixels() -> int:
    """Frame size from which the accelerated substrate pays for a round trip."""
    try:
        from xiaomeng.modalities.vision.learner import gabor_min_pixels
    except Exception:
        return _DEFAULT_MIN_GPU_PIXELS
    try:
        return int(gabor_min_pixels())
    except Exception:
        return _DEFAULT_MIN_GPU_PIXELS


def _capability_tier() -> str:
    """Subject-neutral substrate tier; never a device or vendor name."""
    try:
        from xiaomeng.modalities.vision.device_runtime import capability_tier
    except Exception:
        return "cpu_only"
    try:
        return capability_tier().value
    except Exception:
        return "cpu_only"


@dataclass(frozen=True)
class MotionBackendInfo:
    """Observable acceleration state; it describes measured execution only.

    ``device_name``/``device_id`` are operator diagnostics. ``capability`` is
    the subject-neutral substrate tier and is the only acceleration field
    subject-facing code should read.
    """

    backend: str
    device_name: str | None
    device_id: str | None
    fallback_reason: str | None
    resolution: tuple[int, int] | None
    resize_count: int
    capability: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device_name": self.device_name,
            "device_id": self.device_id,
            "fallback_reason": self.fallback_reason,
            "resolution": None if self.resolution is None else list(self.resolution),
            "resize_count": self.resize_count,
            "capability": self.capability,
        }


class OpenCLMotionTracker:
    """Persistent OpenCL buffers for truthful full-frame motion statistics."""

    def __init__(self, backend: Any, device: Any) -> None:
        self._backend = backend
        self._cl = backend._cl
        self._context = backend.ctx
        self._queue = backend.queue
        if self._cl is None or self._context is None or self._queue is None:
            raise RuntimeError("OpenCL backend has no validated context")
        self._program = build_opencl_program(self._cl.Program(self._context, _MOTION_KERNEL))
        self._motion_groups_kernel = self._cl.Kernel(self._program, "motion_groups")
        self._reduce_groups_kernel = self._cl.Kernel(self._program, "reduce_groups")
        self._device_name = str(getattr(device, "name", "")) or None
        self._device_id = str(getattr(device, "device_id", "")) or None
        self._shape: tuple[int, int, int] | None = None
        self._current_buffer = None
        self._previous_buffer = None
        self._groups_buffer = None
        self._result_buffer = None
        self._result_host = np.zeros(3, dtype=np.uint32)
        self._group_count = 0
        self._previous_sample: FrameSample | None = None
        self._history: deque[tuple[FrameSample, tuple[float, float] | None]] = deque(maxlen=8)
        self._resize_count = 0

    @classmethod
    def create(cls) -> tuple["OpenCLMotionTracker | None", str | None]:
        """Select and validate the project's configured GPU path before use."""
        try:
            from xiaomeng.modalities.vision.backend_config import BackendKind
            from xiaomeng.modalities.vision.compute_backend import OpenCLBackend
            from xiaomeng.modalities.vision.device_runtime import BackendProbe, DeviceRequest, DeviceSelector

            report = BackendProbe().probe()
            device, audit = DeviceSelector().select(
                DeviceRequest(backend=BackendKind.OPENCL, allow_fallback=False), report
            )
            if device is None or not device.is_gpu:
                return None, f"OpenCL GPU unavailable: {audit.reason}"
            backend = OpenCLBackend(device_info=device)
            if not backend.health.healthy:
                reason = backend.health.error or backend.health.reason or "OpenCL kernel validation failed"
                return None, reason
            return cls(backend, device), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    @property
    def info(self) -> MotionBackendInfo:
        resolution = None if self._shape is None else (self._shape[1], self._shape[0])
        return MotionBackendInfo("opencl", self._device_name, self._device_id, None, resolution, self._resize_count, _capability_tier())

    def close(self) -> None:
        for buffer in (self._current_buffer, self._previous_buffer, self._groups_buffer, self._result_buffer):
            release = getattr(buffer, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
        self._current_buffer = self._previous_buffer = self._groups_buffer = self._result_buffer = None

    def estimate(self, sample: "FrameSample") -> "MotionEstimate":
        MotionEstimate, TrackingStatus = _contracts()
        shape = tuple(int(value) for value in sample.pixels.shape)
        if self._shape is None:
            self._configure(shape)
            self._prime(sample)
            return MotionEstimate(sample.frame_id, None, 0.0, None, None, None, (), 0.25, (sample.frame_id,), TrackingStatus.PARTIAL)
        if shape != self._shape:
            self._configure(shape)
            self._prime(sample)
            return MotionEstimate(sample.frame_id, None, 0.0, None, None, None, (), 0.0, (sample.frame_id,), TrackingStatus.INCONCLUSIVE)

        previous = self._previous_sample
        assert previous is not None
        if previous.space_id != sample.space_id:
            self._history.clear()
            self._prime(sample)
            return MotionEstimate(
                sample.frame_id,
                previous.frame_id,
                0.0,
                None,
                None,
                None,
                (),
                0.0,
                (previous.frame_id, sample.frame_id),
                TrackingStatus.INCONCLUSIVE,
            )
        pixels = np.ascontiguousarray(sample.pixels, dtype=np.uint8)
        self._cl.enqueue_copy(self._queue, self._current_buffer, pixels, is_blocking=False)
        group_global = (self._group_count * _LOCAL_SIZE,)
        first = self._motion_groups_kernel(
            self._queue,
            group_global,
            (_LOCAL_SIZE,),
            self._current_buffer,
            self._previous_buffer,
            self._groups_buffer,
            np.uint32(pixels.shape[0] * pixels.shape[1]),
            np.uint32(pixels.shape[1]),
        )
        reduced = self._reduce_groups_kernel(
            self._queue,
            (_LOCAL_SIZE,),
            (_LOCAL_SIZE,),
            self._groups_buffer,
            np.uint32(self._group_count),
            self._result_buffer,
            wait_for=[first],
        )
        self._cl.enqueue_copy(self._queue, self._result_host, self._result_buffer, wait_for=[reduced], is_blocking=True)
        changed_count, total_x, total_y = (int(value) for value in self._result_host)
        pixel_count = pixels.shape[0] * pixels.shape[1]
        changed_fraction = changed_count / pixel_count
        centroid = (float(total_x / changed_count), float(total_y / changed_count)) if changed_count else None
        prior_centroid = self._history[-1][1] if self._history else None
        displacement = velocity = None
        status = TrackingStatus.PARTIAL
        if prior_centroid is not None and centroid is not None:
            displacement = (centroid[0] - prior_centroid[0], centroid[1] - prior_centroid[1])
            dt = (sample.mono_ns - previous.mono_ns) / 1_000_000_000.0
            if dt > 0:
                velocity = (displacement[0] / dt, displacement[1] / dt)
            status = TrackingStatus.TRACKED if changed_fraction >= 0.01 else TrackingStatus.PARTIAL
        elif changed_fraction >= 0.01:
            status = TrackingStatus.PARTIAL
        elif prior_centroid is None:
            status = TrackingStatus.TRACKED

        self._previous_buffer, self._current_buffer = self._current_buffer, self._previous_buffer
        self._previous_sample = sample
        self._history.append((sample, centroid))
        trajectory = tuple(point for _, point in self._history if point is not None)
        confidence = min(1.0, 0.25 + changed_fraction * 4.0)
        return MotionEstimate(
            sample.frame_id,
            previous.frame_id,
            float(changed_fraction),
            centroid,
            displacement,
            velocity,
            trajectory,
            confidence,
            (previous.frame_id, sample.frame_id),
            status,
        )

    def _configure(self, shape: tuple[int, int, int]) -> None:
        if len(shape) != 3 or shape[2] != 4 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError("OpenCL motion expects a non-empty HxWx4 BGRA frame")
        self.close()
        height, width, _ = shape
        pixel_count = height * width
        self._group_count = (pixel_count + _LOCAL_SIZE - 1) // _LOCAL_SIZE
        flags = self._cl.mem_flags
        self._current_buffer = self._cl.Buffer(self._context, flags.READ_WRITE, pixel_count * 4)
        self._previous_buffer = self._cl.Buffer(self._context, flags.READ_WRITE, pixel_count * 4)
        self._groups_buffer = self._cl.Buffer(self._context, flags.READ_WRITE, self._group_count * 3 * np.dtype(np.uint32).itemsize)
        self._result_buffer = self._cl.Buffer(self._context, flags.WRITE_ONLY, self._result_host.nbytes)
        self._shape = shape
        self._previous_sample = None
        self._history.clear()
        self._resize_count += 1

    def _prime(self, sample: "FrameSample") -> None:
        self._cl.enqueue_copy(
            self._queue,
            self._previous_buffer,
            np.ascontiguousarray(sample.pixels, dtype=np.uint8),
            is_blocking=True,
        )
        self._previous_sample = sample
        self._history.append((sample, None))


class AdaptiveMotionTracker:
    """Choose CPU or validated OpenCL per real frame size without resizing it."""

    # A blocked driver compiler must not consume the whole finite production
    # window. Healthy cached kernels initialize well below this; slower or
    # broken drivers take the honest CPU path for the session.
    _OPENCL_INIT_TIMEOUT_SECONDS = 5.0

    def __init__(self, *, backend: str = "auto", min_gpu_pixels: int | None = None) -> None:
        requested = str(backend).strip().lower().replace("-", "_")
        if requested not in {"auto", "opencl", "cpu"}:
            raise ValueError("motion backend must be auto, opencl, or cpu")
        if min_gpu_pixels is not None and min_gpu_pixels < 1:
            raise ValueError("min_gpu_pixels must be positive")
        self._requested = requested
        # GPU transfer and synchronization have a fixed per-frame cost.  On
        # small window captures that cost is slower than the vectorized CPU
        # diff; on native desktop/1080p surfaces the parallel path wins.  The
        # threshold is a capability decision, not a task-specific shortcut: when
        # the runtime substrate probe has measured a crossover, that measured
        # size is used; otherwise the historical conservative constant stands.
        self._min_gpu_pixels = int(min_gpu_pixels) if min_gpu_pixels is not None else _measured_min_gpu_pixels()
        self._tracker: Any = None
        self._active_backend = "uninitialized"
        self._opencl_failure: str | None = None
        self._last_resolution: tuple[int, int] | None = None
        self._resize_count = 0

    @property
    def info(self) -> MotionBackendInfo:
        if isinstance(self._tracker, OpenCLMotionTracker):
            return self._tracker.info
        return MotionBackendInfo(
            "cpu" if self._active_backend == "cpu" else self._active_backend,
            None,
            None,
            self._opencl_failure,
            self._last_resolution,
            self._resize_count,
            _capability_tier(),
        )

    def close(self) -> None:
        close = getattr(self._tracker, "close", None)
        if callable(close):
            close()
        self._tracker = None
        self._active_backend = "uninitialized"

    def estimate(self, sample: "FrameSample") -> "MotionEstimate":
        resolution = (int(sample.pixels.shape[1]), int(sample.pixels.shape[0]))
        if self._last_resolution is not None and resolution != self._last_resolution:
            self._resize_count += 1
        self._last_resolution = resolution
        desired = self._desired_backend(sample.pixels.size // 4)
        if desired != self._active_backend:
            self._activate(desired)
        try:
            return self._tracker.estimate(sample)
        except Exception as exc:
            if self._active_backend != "opencl":
                raise
            self._opencl_failure = f"OpenCL runtime failure: {type(exc).__name__}: {exc}"
            self.close()
            self._active_backend = "cpu"
            self._tracker = self._cpu_tracker()
            return self._tracker.estimate(sample)

    def _desired_backend(self, pixel_count: int) -> str:
        if self._requested == "cpu":
            return "cpu"
        if self._requested == "opencl" or pixel_count >= self._min_gpu_pixels:
            return "opencl" if self._opencl_failure is None else "cpu"
        return "cpu"

    def _activate(self, desired: str) -> None:
        self.close()
        if desired == "opencl":
            tracker, reason = self._create_opencl_bounded()
            if tracker is not None:
                self._tracker = tracker
                self._active_backend = "opencl"
                return
            self._opencl_failure = reason or "OpenCL tracker unavailable"
        self._tracker = self._cpu_tracker()
        self._active_backend = "cpu"

    def _create_opencl_bounded(self) -> tuple[Any | None, str | None]:
        """Probe OpenCL without allowing a driver compiler to stop life.

        Some Windows driver/compiler combinations can block inside program
        build instead of returning an error. The capture and CPU analysis
        paths must remain alive in that case. The probe runs in a daemon
        worker and a late-created tracker is closed when it eventually
        returns; no frame is fabricated while the decision is pending.
        """
        result: dict[str, Any] = {}
        finished = threading.Event()
        def probe() -> None:
            try:
                result["value"] = OpenCLMotionTracker.create()
            except Exception as exc:  # pragma: no cover - defensive driver boundary
                result["value"] = (None, f"{type(exc).__name__}: {exc}")
            finally:
                finished.set()

        worker = threading.Thread(target=probe, name="xiaomeng-opencl-probe", daemon=True)
        worker.start()
        if not finished.wait(self._OPENCL_INIT_TIMEOUT_SECONDS):
            def release_late_tracker() -> None:
                finished.wait()
                value = result.get("value")
                tracker = value[0] if isinstance(value, tuple) and value else None
                close = getattr(tracker, "close", None)
                if callable(close):
                    close()

            threading.Thread(target=release_late_tracker, name="xiaomeng-opencl-probe-reaper", daemon=True).start()
            return None, f"OpenCL initialization timed out after {self._OPENCL_INIT_TIMEOUT_SECONDS:.1f}s"
        value = result.get("value")
        if not isinstance(value, tuple) or len(value) != 2:
            return None, "OpenCL initialization returned an invalid result"
        return value

    @staticmethod
    def _cpu_tracker() -> Any:
        from xiaomeng.continuous.motion_tracker import GenericMotionTracker
        return GenericMotionTracker()


__all__ = ["AdaptiveMotionTracker", "MotionBackendInfo", "OpenCLMotionTracker"]
