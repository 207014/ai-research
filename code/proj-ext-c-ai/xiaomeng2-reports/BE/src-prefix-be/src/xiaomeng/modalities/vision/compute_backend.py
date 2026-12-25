"""Small, auditable visual-compute backend abstraction.

The public contract deliberately returns NumPy arrays for every backend.  OpenCL
is an optional acceleration path: it is selected only after a real kernel has
been built, queued, and read back successfully.  Gabor is currently a CPU
operation even when an OpenCL backend is selected.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

import numpy as np

try:
    from xiaomeng.modalities.vision.opencl_utils import build_opencl_program
except ImportError:  # Supports the historical direct-module import path.
    from .opencl_utils import build_opencl_program

try:
    from backend_config import BackendKind
    from device_runtime import (
        BackendHealth, BackendStatus, DeviceInfo, DeviceRequest, DeviceSelector,
        ProbeReport, SelectionAudit,
    )
except ImportError:  # Supports package-style imports.
    from .backend_config import BackendKind
    from .device_runtime import (
        BackendHealth, BackendStatus, DeviceInfo, DeviceRequest, DeviceSelector,
        ProbeReport, SelectionAudit,
    )


# Resolution is configuration metadata, not an implicit resize request. The
# backend never changes a frame's resolution unless the caller supplies
# ``max_side`` to one of the resize methods.
DEFAULT_INPUT_RESOLUTION = (1920, 1080)
DEFAULT_MIN_RESOLUTION = (1920, 1080)
SUPPORTED_COLOR_ORDERS = ("RGB", "BGR", "RGBA", "BGRA")


class VisualComputeError(ValueError):
    """Invalid visual input or configuration."""


@dataclass(frozen=True)
class GaborRoute:
    """Which substrate executed (or will execute) one Gabor analysis.

    Subject-neutral by construction: ``kind`` is a neutral substrate kind and
    ``reason`` is built from measurements. Device identity stays in
    ``BackendHealth``/``performance_metadata``, which is operator diagnostics.
    """

    kind: str
    accelerated: bool
    min_accelerated_pixels: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "accelerated": bool(self.accelerated),
            "min_accelerated_pixels": self.min_accelerated_pixels,
            "reason": self.reason,
        }


def _measured_crossover() -> Optional[int]:
    """Read the substrate probe's measured crossover without starting a probe."""
    try:
        from .device_runtime import cached_capability
    except ImportError:
        try:
            from device_runtime import cached_capability  # type: ignore
        except Exception:
            return None
    try:
        capability = cached_capability()
    except Exception:
        return None
    crossover = getattr(capability, "crossover_pixels", None) if capability is not None else None
    return int(crossover) if isinstance(crossover, int) and crossover > 0 else None


@runtime_checkable
class VisualComputeBackend(Protocol):
    """Uniform visual operation contract."""

    @property
    def health(self) -> BackendHealth:
        ...

    @property
    def performance_metadata(self) -> Mapping[str, Any]:
        ...

    @property
    def gabor_decision(self) -> GaborRoute:
        ...

    def color(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        ...

    def gray(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        ...

    def resize_color(self, frame: Any, max_side: int, color_order: str = "RGB") -> np.ndarray:
        ...

    def resize(self, frame: Any, max_side: int) -> np.ndarray:
        ...

    def signature(self, gray: Any) -> str:
        ...

    def gabor(self, gray: Any, config: Any = None) -> np.ndarray:
        ...


class VisualComputeBackendABC(ABC):
    """ABC counterpart for callers that prefer nominal typing."""

    @property
    @abstractmethod
    def health(self) -> BackendHealth:
        raise NotImplementedError

    @property
    @abstractmethod
    def performance_metadata(self) -> Mapping[str, Any]:
        raise NotImplementedError

    @property
    @abstractmethod
    def gabor_decision(self) -> GaborRoute:
        raise NotImplementedError

    @abstractmethod
    def color(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def gray(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def resize_color(self, frame: Any, max_side: int, color_order: str = "RGB") -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def resize(self, frame: Any, max_side: int) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def signature(self, gray: Any) -> str:
        raise NotImplementedError

    @abstractmethod
    def gabor(self, gray: Any, config: Any = None) -> np.ndarray:
        raise NotImplementedError


# The coefficients and conversion rules are intentionally fixed.  This keeps
# CPU/OpenCL output comparable and avoids implicit dtype-dependent behavior.
_RGB_LUMA = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)


def _as_numeric_array(value: Any, name: str = "frame") -> np.ndarray:
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise VisualComputeError(f"{name} cannot be converted to an array") from exc
    if array.ndim == 0 or array.size == 0:
        raise VisualComputeError(f"{name} must be a non-empty image array")
    if array.dtype.kind not in "biuf":
        raise VisualComputeError(f"{name} must contain numeric values")
    if not np.all(np.isfinite(array)):
        raise VisualComputeError(f"{name} must contain only finite values")
    return array


def validate_resolution_config(value: Any, name: str = "resolution") -> tuple[int, int]:
    """Validate a ``(width, height)`` configuration without resizing anything."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise VisualComputeError(f"{name} must be a (width, height) pair")
    width, height = value
    if any(isinstance(item, bool) or not isinstance(item, (int, np.integer)) for item in (width, height)):
        raise VisualComputeError(f"{name} width and height must be positive integers")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise VisualComputeError(f"{name} width and height must be positive integers")
    return width, height


def _validate_color_order(color_order: str) -> str:
    if not isinstance(color_order, str):
        raise VisualComputeError("color_order must be one of RGB, BGR, RGBA, BGRA")
    normalized = color_order.strip().upper()
    if normalized not in SUPPORTED_COLOR_ORDERS:
        raise VisualComputeError("color_order must be one of RGB, BGR, RGBA, BGRA")
    return normalized


def _validate_max_side(max_side: int) -> int:
    if isinstance(max_side, bool) or not isinstance(max_side, (int, np.integer)) or max_side <= 0:
        raise VisualComputeError("max_side must be a positive integer")
    return int(max_side)


def _normalise_channel(array: np.ndarray, name: str = "frame") -> np.ndarray:
    """Convert a numeric image channel to finite float32 values in [0, 1]."""
    values = np.asarray(array)
    if values.dtype.kind == "b":
        result = values.astype(np.float32)
    elif values.dtype.kind in "iu":
        info = np.iinfo(values.dtype)
        if info.min < 0:
            if np.min(values) < 0 or np.max(values) > 255:
                raise VisualComputeError(f"{name} integer values must be in [0, 255]")
            result = values.astype(np.float32) / 255.0
        else:
            divisor = float(info.max) if info.max else 1.0
            result = values.astype(np.float32) / divisor
    else:
        raw = values.astype(np.float32)
        low = float(np.min(raw))
        high = float(np.max(raw))
        if low < 0.0 or high > 255.0:
            raise VisualComputeError(f"{name} values must be in [0, 1] or [0, 255]")
        result = raw if high <= 1.0 else raw / 255.0
    return np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)


def _coerce_color(frame: Any, color_order: str = "RGB") -> np.ndarray:
    """Return canonical RGB float32 data, dropping alpha by construction."""
    order = _validate_color_order(color_order)
    array = _as_numeric_array(frame)
    if array.ndim == 2:
        channel = _normalise_channel(array)
        return np.repeat(channel[:, :, None], 3, axis=2).astype(np.float32, copy=False)
    if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
        raise VisualComputeError("frame must have shape HxW, HxWx1, HxWx3, or HxWx4")
    channels = _normalise_channel(array)
    count = channels.shape[2]
    if count == 1:
        return np.repeat(channels, 3, axis=2).astype(np.float32, copy=False)
    expected = ("RGB", "BGR") if count == 3 else ("RGBA", "BGRA")
    if order not in expected:
        raise VisualComputeError(
            f"{count}-channel frame requires color_order={'RGB/BGR' if count == 3 else 'RGBA/BGRA'}"
        )
    rgb = channels[:, :, :3]
    if order in ("BGR", "BGRA"):
        rgb = rgb[:, :, ::-1]
    return np.ascontiguousarray(rgb, dtype=np.float32)


def _coerce_gray(frame: Any, *, require_2d: bool = False, color_order: str = "RGB") -> np.ndarray:
    array = _as_numeric_array(frame)
    if require_2d and array.ndim != 2:
        raise VisualComputeError("gray must be a non-empty 2-D image")
    if array.ndim == 2:
        return _normalise_channel(array)
    if array.ndim == 3 and array.shape[2] in (1, 3, 4):
        if array.shape[2] == 1:
            return _normalise_channel(array, "frame")[:, :, 0].astype(np.float32, copy=False)
        # Historical ``gray(frame)`` accepted four-channel RGBA input without
        # an explicit order; retain that narrow compatibility behavior while
        # keeping the stricter order contract on ``color``.
        gray_order = "RGBA" if array.shape[2] == 4 and color_order == "RGB" else color_order
        channels = _coerce_color(array, gray_order)
        return np.clip(np.tensordot(channels, _RGB_LUMA, axes=([2], [0])), 0.0, 1.0).astype(np.float32)
    if require_2d:
        raise VisualComputeError("gray must be a non-empty 2-D image")
    raise VisualComputeError("frame must have shape HxW, HxWx1, HxWx3, or HxWx4")


def _config_value(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _cpu_gabor(gray: Any, config: Any = None) -> np.ndarray:
    image = _coerce_gray(gray, require_2d=True)
    sigma = float(_config_value(config, "sigma", 2.0))
    frequency = float(_config_value(config, "frequency", _config_value(config, "freq", 0.25)))
    theta = float(_config_value(config, "theta", 0.0))
    requested_size = int(_config_value(config, "kernel_size", 0))
    if not math.isfinite(sigma) or sigma <= 0:
        raise VisualComputeError("gabor sigma must be finite and positive")
    if not math.isfinite(frequency) or frequency <= 0:
        raise VisualComputeError("gabor frequency must be finite and positive")
    if requested_size <= 0:
        requested_size = max(3, int(math.ceil(sigma * 6.0)) | 1)
    if requested_size % 2 == 0 or requested_size < 3 or requested_size > 63:
        raise VisualComputeError("gabor kernel_size must be an odd integer in [3, 63]")

    radius = requested_size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    ct, st = math.cos(theta), math.sin(theta)
    x_theta = xx * ct + yy * st
    y_theta = -xx * st + yy * ct
    gaussian = np.exp(-(x_theta * x_theta + y_theta * y_theta) / (2.0 * sigma * sigma))
    kernel = gaussian * np.cos(2.0 * math.pi * frequency * x_theta)
    kernel -= np.mean(kernel)
    norm = float(np.sum(np.abs(kernel)))
    if norm == 0.0 or not math.isfinite(norm):
        return np.zeros_like(image, dtype=np.float32)
    kernel = (kernel / norm).astype(np.float32)

    if float(np.ptp(image)) == 0.0:
        return np.zeros_like(image, dtype=np.float32)
    padded = np.pad(image, radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
    response = np.abs(np.einsum("ijkl,kl->ij", windows, kernel, optimize=True)).astype(np.float32)
    peak = float(np.max(response)) if response.size else 0.0
    if peak <= 0.0 or not math.isfinite(peak):
        return np.zeros_like(image, dtype=np.float32)
    return np.clip(response / peak, 0.0, 1.0).astype(np.float32)


def _resize_normalized(image: np.ndarray, max_side: int) -> np.ndarray:
    max_side = _validate_max_side(max_side)
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(height, width)))
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    if (new_height, new_width) == (height, width):
        return np.array(image, dtype=np.float32, copy=True)
    row_indices = np.minimum(np.floor(np.arange(new_height) / scale).astype(np.int64), height - 1)
    col_indices = np.minimum(np.floor(np.arange(new_width) / scale).astype(np.int64), width - 1)
    if image.ndim == 2:
        result = image[row_indices[:, None], col_indices[None, :]]
    else:
        result = image[row_indices[:, None], col_indices[None, :], :]
    return np.ascontiguousarray(result, dtype=np.float32)


class CPUBackend(VisualComputeBackendABC):
    """Deterministic NumPy implementation of the visual contract."""

    def __init__(
        self,
        fallback_reason: Optional[str] = None,
        *,
        resolution: tuple[int, int] = DEFAULT_INPUT_RESOLUTION,
        min_resolution: tuple[int, int] = DEFAULT_MIN_RESOLUTION,
        allow_low_resolution: bool = False,
    ):
        self.resolution = validate_resolution_config(resolution, "resolution")
        self.min_resolution = validate_resolution_config(min_resolution, "min_resolution")
        if not allow_low_resolution and (
            self.resolution[0] < self.min_resolution[0]
            or self.resolution[1] < self.min_resolution[1]
        ):
            raise VisualComputeError(
                "resolution must be at least min_resolution; set allow_low_resolution=True "
                "for an explicit preview/test configuration"
            )
        self._performance = {
            "backend": "cpu",
            "device": "CPU",
            "input_resolution": self.resolution,
            "min_resolution": self.min_resolution,
            "resolution_policy": "caller-controlled; no implicit downscale",
            "color_output": "RGB float32 [0,1]",
            "supported_color_orders": SUPPORTED_COLOR_ORDERS,
            "operations": {},
        }
        self._health = BackendHealth(
            backend=BackendKind.CPU,
            status=BackendStatus.AVAILABLE,
            reason="CPU fallback" if fallback_reason else "CPU backend",
            selected=True,
            probe_attempted=True,
            probe_succeeded=True,
            fallback_reason=fallback_reason,
            performance=self._performance,
        )

    @property
    def health(self) -> BackendHealth:
        return self._health

    @property
    def performance_metadata(self) -> Mapping[str, Any]:
        return dict(self._performance)

    @property
    def gabor_decision(self) -> GaborRoute:
        return GaborRoute("cpu", False, None, "CPU substrate executes every Gabor analysis")

    def _record(self, operation: str, started: float, output: np.ndarray) -> None:
        self._performance["operations"][operation] = {
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "shape": tuple(int(v) for v in output.shape),
            "dtype": str(output.dtype),
        }

    def color(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        started = time.perf_counter()
        result = _coerce_color(frame, color_order)
        self._record("color", started, result)
        return result

    def gray(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        started = time.perf_counter()
        result = _coerce_gray(frame, color_order=color_order)
        self._record("gray", started, result)
        return result

    def resize_color(self, frame: Any, max_side: int, color_order: str = "RGB") -> np.ndarray:
        started = time.perf_counter()
        result = _resize_normalized(_coerce_color(frame, color_order), max_side)
        self._record("resize_color", started, result)
        return result

    def resize(self, frame: Any, max_side: int) -> np.ndarray:
        started = time.perf_counter()
        result = _resize_normalized(self.gray(frame), max_side)
        self._record("resize", started, result)
        return result

    def signature(self, gray: Any) -> str:
        image = _coerce_gray(gray, require_2d=True)
        canonical = np.ascontiguousarray(image, dtype="<f4")
        return hashlib.sha256(canonical.tobytes()).hexdigest()

    def gabor(self, gray: Any, config: Any = None) -> np.ndarray:
        started = time.perf_counter()
        result = _cpu_gabor(gray, config)
        self._record("gabor", started, result)
        return result


_OPENCL_PROGRAM = r"""
__kernel void visual_probe(__global const float *src, __global float *dst) {
    const int i = get_global_id(0);
    const float value = src[i];
    dst[i] = clamp(value, 0.0f, 1.0f);
}

__kernel void gabor_convolve(
    __global const float *image,
    __global const float *filter_weights,
    __global float *output,
    const int height,
    const int width,
    const int kernel_size
) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    
    if (row >= height || col >= width) {
        return;
    }
    
    const int radius = kernel_size / 2;
    float sum = 0.0f;
    
    for (int ky = 0; ky < kernel_size; ky++) {
        for (int kx = 0; kx < kernel_size; kx++) {
            int iy = row + ky - radius;
            int ix = col + kx - radius;
            
            // Edge clamping
            iy = clamp(iy, 0, height - 1);
            ix = clamp(ix, 0, width - 1);
            
            float pixel = image[iy * width + ix];
            float k_val = filter_weights[ky * kernel_size + kx];
            sum += pixel * k_val;
        }
    }
    
    output[row * width + col] = sum;
}
"""


class OpenCLBackend(VisualComputeBackendABC):
    """OpenCL backend with a real elementwise kernel probe.

    Gray conversion itself is performed by NumPy, then the normalized gray
    plane is sent through the proven OpenCL kernel.  Gabor intentionally uses
    the CPU implementation and is marked as such in ``health``.
    """

    def __init__(
        self,
        cl_module: Any = None,
        *,
        auto_probe: bool = True,
        resolution: tuple[int, int] = DEFAULT_INPUT_RESOLUTION,
        min_resolution: tuple[int, int] = DEFAULT_MIN_RESOLUTION,
        allow_low_resolution: bool = False,
        device_info: Optional[DeviceInfo] = None,
    ):
        self.resolution = validate_resolution_config(resolution, "resolution")
        self.min_resolution = validate_resolution_config(min_resolution, "min_resolution")
        if not allow_low_resolution and (
            self.resolution[0] < self.min_resolution[0]
            or self.resolution[1] < self.min_resolution[1]
        ):
            raise VisualComputeError(
                "resolution must be at least min_resolution; set allow_low_resolution=True "
                "for an explicit preview/test configuration"
            )
        self._cl = cl_module
        self._device_info = device_info
        self._context = None
        self._queue = None
        self._program = None
        self._kernel = None
        self._gabor_kernel = None
        self._gabor_available = False
        self._performance = {
            "backend": "opencl",
            "device": "OpenCL (probe pending)",
            "input_resolution": self.resolution,
            "min_resolution": self.min_resolution,
            "resolution_policy": "caller-controlled; no implicit downscale",
            "color_output": "RGB float32 [0,1]",
            "supported_color_orders": SUPPORTED_COLOR_ORDERS,
            "proven_gpu_primitive": "visual_probe clamp",
            "operations": {},
        }
        self._health = BackendHealth(
            backend=BackendKind.OPENCL,
            status=BackendStatus.UNAVAILABLE,
            reason="OpenCL kernel probe pending",
            selected=False,
            gabor_fallback_cpu=True,
            performance=self._performance,
        )
        if auto_probe:
            self.probe()

    @property
    def health(self) -> BackendHealth:
        return self._health

    @property
    def performance_metadata(self) -> Mapping[str, Any]:
        return dict(self._performance)

    @property
    def gabor_decision(self) -> GaborRoute:
        """Describe the current Gabor substrate choice without running a frame.

        The route follows the measured crossover from the runtime substrate
        probe; without a measurement the CPU substrate executes, which is the
        historical and safe behavior.
        """
        if not self._gabor_available:
            return GaborRoute("cpu", False, None, "no validated accelerated Gabor primitive; CPU executes")
        crossover = _measured_crossover()
        if crossover is None:
            return GaborRoute(
                "cpu", False, None,
                "no measured crossover yet; CPU executes until a measurement exists",
            )
        return GaborRoute(
            "accelerated", True, crossover,
            f"accelerated substrate measured faster from {crossover} pixels",
        )

    @property
    def ctx(self):
        """暴露 OpenCL context 供 GPU 加速器使用"""
        return self._context
    
    @property
    def queue(self):
        """暴露 OpenCL queue 供 GPU 加速器使用"""
        return self._queue

    def probe(self) -> bool:
        if self._health.probe_attempted:
            return self._health.probe_succeeded
        object.__setattr__(self._health, "probe_attempted", True)
        try:
            if self._cl is None:
                self._cl = importlib.import_module("pyopencl")
            selected_device = self._resolve_device()
            if selected_device is not None and hasattr(self._cl, "Context"):
                self._context = self._cl.Context(devices=[selected_device])
            elif hasattr(self._cl, "create_some_context"):
                # Compatibility path for lightweight test doubles and callers
                # that did not supply a concrete device identity.
                self._context = self._cl.create_some_context(interactive=False)
            else:
                raise RuntimeError("no OpenCL platform")
            self._queue = self._cl.CommandQueue(self._context)
            self._program = build_opencl_program(self._cl.Program(self._context, _OPENCL_PROGRAM))
            self._kernel = getattr(self._program, "visual_probe", None)
            source = np.asarray([0.0, 0.25, 0.75, 1.0], dtype=np.float32)
            result = self._run_kernel(source)
            if not np.array_equal(result, source):
                raise RuntimeError("kernel probe returned unexpected values")
            
            # Try to initialize Gabor kernel
            self._gabor_kernel = getattr(self._program, "gabor_convolve", None)
            if self._gabor_kernel is not None:
                self._gabor_available = True
                self._performance["gabor_backend"] = "opencl"
            else:
                self._gabor_available = False
                self._performance["gabor_backend"] = "cpu"
            
            object.__setattr__(self._health, "status", BackendStatus.AVAILABLE)
            object.__setattr__(self._health, "healthy", True)
            object.__setattr__(self._health, "probe_succeeded", True)
            self._performance["device"] = "OpenCL (kernel probe passed)"
            return True
        except Exception as exc:
            object.__setattr__(self._health, "status", BackendStatus.FAILED)
            object.__setattr__(self._health, "healthy", False)
            object.__setattr__(self._health, "probe_succeeded", False)
            object.__setattr__(self._health, "error", f"{type(exc).__name__}: {exc}")
            object.__setattr__(self._health, "reason", "OpenCL kernel probe failed")
            return False

    def _resolve_device(self) -> Any:
        """Resolve the selected OpenCL device without guessing across platforms."""
        if self._device_info is None or self._cl is None or not hasattr(self._cl, "get_platforms"):
            return None
        if not getattr(self._device_info, "device_id", "") and getattr(self._device_info, "index", None) is None:
            return None
        wanted_id = str(getattr(self._device_info, "device_id", ""))
        wanted_index = getattr(self._device_info, "index", None)
        ordinal = 0
        for platform in self._cl.get_platforms():
            for device in platform.get_devices():
                device_id = str(getattr(device, "uuid", "")) or f"opencl:{ordinal}"
                if wanted_id and device_id == wanted_id:
                    return device
                if not wanted_id and wanted_index == ordinal:
                    return device
                ordinal += 1
        return None

    def _run_kernel(self, source: np.ndarray) -> np.ndarray:
        if self._cl is None or self._context is None or self._program is None:
            raise RuntimeError("OpenCL kernel is not initialized")
        flags = self._cl.mem_flags
        source = np.ascontiguousarray(source, dtype=np.float32)
        input_buffer = self._cl.Buffer(self._context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=source)
        output_buffer = self._cl.Buffer(self._context, flags.WRITE_ONLY, source.nbytes)
        kernel = self._kernel or self._program.visual_probe
        event = kernel(self._queue, source.shape, None, input_buffer, output_buffer)
        if hasattr(event, "wait"):
            event.wait()
        result = np.empty_like(source)
        copy_event = self._cl.enqueue_copy(self._queue, result, output_buffer)
        if hasattr(copy_event, "wait"):
            copy_event.wait()
        return result

    def _record(self, operation: str, started: float, output: np.ndarray) -> None:
        self._performance["operations"][operation] = {
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "shape": tuple(int(v) for v in output.shape),
            "dtype": str(output.dtype),
        }

    def color(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        started = time.perf_counter()
        result = _coerce_color(frame, color_order)
        self._record("color", started, result)
        return result

    def gray(self, frame: Any, color_order: str = "RGB") -> np.ndarray:
        started = time.perf_counter()
        image = _coerce_gray(frame, color_order=color_order)
        result = self._run_kernel(image.ravel()).reshape(image.shape).astype(np.float32, copy=False)
        self._record("gray", started, result)
        return result

    def resize_color(self, frame: Any, max_side: int, color_order: str = "RGB") -> np.ndarray:
        # Resizing is deterministic CPU indexing; the selected backend remains
        # honest because no unproven GPU operation is claimed here.
        started = time.perf_counter()
        result = _resize_normalized(_coerce_color(frame, color_order), max_side)
        self._record("resize_color", started, result)
        return result

    def resize(self, frame: Any, max_side: int) -> np.ndarray:
        # Resizing is deterministic CPU indexing; the selected backend remains
        # honest because no unproven GPU operation is claimed here.
        started = time.perf_counter()
        result = _resize_normalized(self.gray(frame), max_side)
        self._record("resize", started, result)
        return result

    def signature(self, gray: Any) -> str:
        return CPUBackend().signature(self.gray(gray))

    def _run_gabor_gpu(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Execute Gabor convolution on GPU."""
        if self._cl is None or self._context is None or self._gabor_kernel is None:
            raise RuntimeError("OpenCL Gabor kernel is not initialized")
        
        flags = self._cl.mem_flags
        height, width = image.shape
        kernel_size = kernel.shape[0]
        
        image_flat = np.ascontiguousarray(image.ravel(), dtype=np.float32)
        kernel_flat = np.ascontiguousarray(kernel.ravel(), dtype=np.float32)
        output = np.empty(height * width, dtype=np.float32)
        
        image_buf = self._cl.Buffer(self._context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=image_flat)
        kernel_buf = self._cl.Buffer(self._context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=kernel_flat)
        output_buf = self._cl.Buffer(self._context, flags.WRITE_ONLY, output.nbytes)
        
        event = self._gabor_kernel(
            self._queue,
            (width, height),
            None,
            image_buf,
            kernel_buf,
            output_buf,
            np.int32(height),
            np.int32(width),
            np.int32(kernel_size)
        )
        if hasattr(event, "wait"):
            event.wait()
        
        copy_event = self._cl.enqueue_copy(self._queue, output, output_buf)
        if hasattr(copy_event, "wait"):
            copy_event.wait()
        
        return output.reshape(height, width)

    def gabor(self, gray: Any, config: Any = None) -> np.ndarray:
        started = time.perf_counter()
        
        # Always validate and prepare inputs using CPU code
        image = _coerce_gray(gray, require_2d=True)
        sigma = float(_config_value(config, "sigma", 2.0))
        frequency = float(_config_value(config, "frequency", _config_value(config, "freq", 0.25)))
        theta = float(_config_value(config, "theta", 0.0))
        requested_size = int(_config_value(config, "kernel_size", 0))
        
        if not math.isfinite(sigma) or sigma <= 0:
            raise VisualComputeError("gabor sigma must be finite and positive")
        if not math.isfinite(frequency) or frequency <= 0:
            raise VisualComputeError("gabor frequency must be finite and positive")
        if requested_size <= 0:
            requested_size = max(3, int(math.ceil(sigma * 6.0)) | 1)
        if requested_size % 2 == 0 or requested_size < 3 or requested_size > 63:
            raise VisualComputeError("gabor kernel_size must be an odd integer in [3, 63]")

        # Build Gabor kernel (CPU)
        radius = requested_size // 2
        coords = np.arange(-radius, radius + 1, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        ct, st = math.cos(theta), math.sin(theta)
        x_theta = xx * ct + yy * st
        y_theta = -xx * st + yy * ct
        gaussian = np.exp(-(x_theta * x_theta + y_theta * y_theta) / (2.0 * sigma * sigma))
        kernel = gaussian * np.cos(2.0 * math.pi * frequency * x_theta)
        kernel -= np.mean(kernel)
        norm = float(np.sum(np.abs(kernel)))
        if norm == 0.0 or not math.isfinite(norm):
            result = np.zeros_like(image, dtype=np.float32)
            self._record("gabor", started, result)
            return result
        kernel = (kernel / norm).astype(np.float32)

        if float(np.ptp(image)) == 0.0:
            result = np.zeros_like(image, dtype=np.float32)
            self._record("gabor", started, result)
            return result

        # Route by measurement, not by availability: the runtime probe measured
        # the size from which the accelerated substrate is actually faster, and
        # below it a device round trip costs more than the CPU convolution.
        crossover = _measured_crossover()
        if self._gabor_available and crossover is not None and int(image.size) >= crossover:
            try:
                response = np.abs(self._run_gabor_gpu(image, kernel)).astype(np.float32)
                peak = float(np.max(response)) if response.size else 0.0
                if peak <= 0.0 or not math.isfinite(peak):
                    result = np.zeros_like(image, dtype=np.float32)
                else:
                    result = np.clip(response / peak, 0.0, 1.0).astype(np.float32)
                object.__setattr__(self._health, "gabor_fallback_cpu", False)
                self._performance["gabor_route"] = "accelerated"
                self._record("gabor", started, result)
                return result
            except Exception:
                # A device that measured healthy can still fail at runtime. The
                # CPU path is the honest replacement; the downgrade stays
                # visible in health instead of being silently absorbed.
                object.__setattr__(self._health, "gabor_fallback_cpu", True)
                self._performance["gabor_route"] = "cpu"
                self._performance["gabor_route_reason"] = "accelerated execution failed at runtime"

        # CPU path: either no validated accelerator, no measurement yet, or the
        # frame is below the measured crossover.
        if self._gabor_available and crossover is None:
            self._performance["gabor_route_reason"] = "no measured crossover; CPU executes"
        elif self._gabor_available:
            self._performance["gabor_route_reason"] = f"frame below measured crossover {crossover}"
        self._performance["gabor_route"] = "cpu"
        object.__setattr__(self._health, "gabor_fallback_cpu", True)
        result = _cpu_gabor(gray, config)
        self._record("gabor", started, result)
        return result


class BackendFactory:
    """Select a backend using actual OpenCL execution evidence.

    ``probe_substrate=True`` additionally asks the runtime substrate probe to
    measure this machine first, so backend choice follows a benchmark instead of
    availability. The probe never raises and never blocks longer than its
    timeout; on any failure the OpenCL kernel probe and CPU fallback still run.
    """

    def __init__(self, cl_module: Any = None, *, probe_substrate: bool = False):
        self.cl_module = cl_module
        self.probe_substrate = bool(probe_substrate)

    def _capability(self) -> Any:
        if not self.probe_substrate:
            return None
        try:
            from .device_runtime import probe_vision_substrate
        except ImportError:
            try:
                from device_runtime import probe_vision_substrate  # type: ignore
            except Exception:
                return None
        try:
            return probe_vision_substrate(timeout=20.0)
        except Exception:
            return None

    def create(
        self,
        device_info: Optional[DeviceInfo] = None,
        backend_kind: Optional[BackendKind | str] = None,
    ) -> VisualComputeBackendABC:
        if isinstance(device_info, (BackendKind, str)) and backend_kind is None:
            backend_kind, device_info = device_info, None
        requested = _parse_kind(backend_kind) if backend_kind is not None else BackendKind.AUTO
        info = device_info or DeviceInfo()
        # Canonical DeviceInfo stores a backend hint in ``backend``.  The
        # legacy ``kind=BackendKind.*`` constructor is normalized there too.
        if backend_kind is None and info.backend is not None:
            requested = _parse_kind(info.backend)

        if requested == BackendKind.CPU:
            return CPUBackend(resolution=info.resolution, min_resolution=info.min_resolution, allow_low_resolution=info.allow_low_resolution)
        if requested not in (BackendKind.AUTO, BackendKind.OPENCL):
            return CPUBackend(
                f"{requested.value} visual primitive is not implemented",
                resolution=info.resolution,
                min_resolution=info.min_resolution,
                allow_low_resolution=info.allow_low_resolution,
            )
        if not info.available:
            return CPUBackend(
                "device_info.available=False",
                resolution=info.resolution,
                min_resolution=info.min_resolution,
                allow_low_resolution=info.allow_low_resolution,
            )
        if info.opencl_available is False:
            return CPUBackend(
                "device_info.opencl_available=False",
                resolution=info.resolution,
                min_resolution=info.min_resolution,
                allow_low_resolution=info.allow_low_resolution,
            )
        capability = self._capability()
        if capability is not None and not capability.accelerated:
            return CPUBackend(
                f"measured substrate tier {capability.tier.value}: {capability.reason}",
                resolution=info.resolution,
                min_resolution=info.min_resolution,
                allow_low_resolution=info.allow_low_resolution,
            )

        candidate = OpenCLBackend(
            self.cl_module,
            resolution=info.resolution,
            min_resolution=info.min_resolution,
            allow_low_resolution=info.allow_low_resolution,
            device_info=info,
        )
        if candidate.health.healthy:
            object.__setattr__(candidate.health, "selected", True)
            return candidate
        reason = candidate.health.error or "OpenCL kernel probe failed"
        return CPUBackend(
            f"opencl fallback: {reason}",
            resolution=info.resolution,
            min_resolution=info.min_resolution,
            allow_low_resolution=info.allow_low_resolution,
        )


def _parse_kind(value: BackendKind | str) -> BackendKind:
    if isinstance(value, BackendKind):
        return value
    try:
        normalized = str(value).strip().lower()
        if normalized == "gpu":
            normalized = "opencl"
        return BackendKind(normalized)
    except (TypeError, ValueError) as exc:
        raise VisualComputeError(f"unsupported backend kind: {value!r}") from exc


def create_visual_backend(
    device_info: Optional[DeviceInfo | BackendKind | str] = None,
    backend_kind: Optional[BackendKind | str] = None,
    *,
    cl_module: Any = None,
    probe_substrate: bool = False,
) -> VisualComputeBackendABC:
    """Create a selected backend and retain fallback evidence on ``health``."""
    return BackendFactory(cl_module=cl_module, probe_substrate=probe_substrate).create(device_info, backend_kind)


__all__ = [
    "BackendFactory",
    "BackendHealth",
    "BackendKind",
    "CPUBackend",
    "DeviceInfo",
    "GaborRoute",
    "OpenCLBackend",
    "VisualComputeBackend",
    "VisualComputeBackendABC",
    "VisualComputeError",
    "create_visual_backend",
]
