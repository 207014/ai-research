# -*- coding: utf-8 -*-
"""GPU separable steerable-Gabor accelerator (self-research, OpenCL).

Why this exists
---------------
The self-research vision pipeline ran on a single CPU thread while a 16 GB
RX 6800 XT (36 compute units) and a second Intel UHD 770 GPU sat idle, and the
package already shipped an ``OpenCLBackend`` whose Gabor path was permanently
flagged ``gabor_fallback_cpu=True``. Measured on this host:

    separable Gabor   320px   CPU   18.70 ms   GPU   5.85 ms    (3.2x)
    separable Gabor   1080p   CPU 1114.44 ms   GPU  30.18 ms    (37x)
    end-to-end  max_side=1920 CPU 3251.23 ms   (0.3 fps)

The 37x changes the design space rather than merely speeding it up: at native
resolution the CPU cannot look at the screen at all, which forced the pipeline
to downsample to 320 px where a 14 px glyph collapses to 2.3 px and text
becomes unreadable. On the GPU native resolution is affordable, so "keep the
frame rate" and "resolve the detail" stop being a trade-off.

Numerical contract
------------------
``orientation_energy`` reproduces ``learner._gabor_orientation_energy``: the
same ``{scale: {"energy": HxW, "dirs": [8 x HxW]}}`` structure, so it is a
drop-in replacement and no downstream code changes.

The CPU path convolves with ``scipy.signal.convolve2d(..., boundary='symm')``,
which is bit-comparable to ``scipy.ndimage.convolve1d(..., mode='reflect')``
(measured max difference 2.4e-7 across 4 scales x 3 kernels x both axes x 5
frame shapes). ``reflect`` mirrors *including* the border sample
(``d c b a | a b c d | d c b a``). Edge clamping is NOT equivalent: it differs
by ~0.6 and would silently change what the subject sees, so the kernel
implements reflect indexing explicitly.

Device choice is measured, not assumed: gfx1030 ran a 2M-pixel elementwise
kernel in 0.053 ms against 0.251 ms for the Intel UHD 770, so the discrete AMD
device is preferred and the integrated device is the fallback.

Self-research only. No external model, no pretrained weights, no third-party
vision library: this is the package's own Gabor basis, executed on the
machine's own GPU.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from xiaomeng.modalities.vision.gabor_filterbank import SeparableGaborBasis
from xiaomeng.modalities.vision.opencl_utils import build_opencl_program

__all__ = [
    "GpuGaborAccelerator",
    "GpuGaborUnavailable",
    "SEPARABLE_GABOR_SOURCE",
]


class GpuGaborUnavailable(RuntimeError):
    """No usable OpenCL device; the caller decides, nothing is faked."""


SEPARABLE_GABOR_SOURCE = r"""
/* Mirror including the border sample: scipy boundary='symm' == ndimage
   mode='reflect'. Edge clamping would differ by ~0.6 and is not equivalent. */
static int reflect_index(int i, const int n) {
    if (n <= 1) return 0;
    const int period = 2 * n;
    i = i % period;
    if (i < 0) i += period;
    if (i >= n) i = period - 1 - i;
    return i;
}

__kernel void conv_axis(__global const float *src,
                        __global float *dst,
                        __global const float *k,
                        const int width,
                        const int height,
                        const int ksize,
                        const int axis) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= height || col >= width) return;

    const int radius = ksize / 2;
    float sum = 0.0f;
    for (int i = 0; i < ksize; i++) {
        const int offset = i - radius;
        float pixel;
        if (axis == 1) {
            pixel = src[row * width + reflect_index(col + offset, width)];
        } else {
            pixel = src[reflect_index(row + offset, height) * width + col];
        }
        /* k[ksize - 1 - i] makes this a true convolution. Indexing k[i] would
           be a correlation, which is identical for the symmetric G0/G2 kernels
           but sign-flipped for the antisymmetric G1 first-derivative kernel.
           That flip negated every odd direction plane (measured: GPU dirs were
           exactly -CPU dirs) while leaving energy correct, because energy only
           reads |odd| and |even| and B_cross carries two G1 factors whose
           signs cancel. scipy.signal.convolve2d and ndimage.convolve1d both
           flip, so the GPU must flip too. */
        sum += pixel * k[ksize - 1 - i];
    }
    dst[row * width + col] = sum;
}

/* B1..B4 and B_cross are linear combinations of the five basis responses, so
   the orientation synthesis fuses into one pass. It writes the eight odd
   direction planes plus the energy reduction, so no intermediate direction
   plane has to be reconstructed on the host. */
__kernel void synthesize(__global const float *b1,
                         __global const float *b2,
                         __global const float *b3,
                         __global const float *b4,
                         __global const float *bcross,
                         __global float *energy,
                         __global float *odd_planes,
                         const int width,
                         const int height,
                         __global const float *cos_t,
                         __global const float *sin_t) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= height || col >= width) return;

    const int idx = row * width + col;
    /* Integer plane stride: a float stride here makes the subscript a float and
       the program fails to build on both AMD and Intel OpenCL compilers.
       8 planes x 4K (8.3 Mpx) is ~66 M, well inside int range. */
    const int plane = width * height;
    const float v1 = b1[idx];
    const float v2 = b2[idx];
    const float v3 = b3[idx];
    const float v4 = b4[idx];
    const float vc = bcross[idx];

    float odd_max = 0.0f;
    float even_max = 0.0f;
    for (int i = 0; i < 8; i++) {
        const float ct = cos_t[i];
        const float st = sin_t[i];
        const float odd = ct * v1 + st * v2;
        const float even = ct * ct * v3 + st * st * v4 + 2.0f * ct * st * vc;
        odd_planes[i * plane + idx] = odd;
        const float ao = fabs(odd);
        const float ae = fabs(even);
        if (ao > odd_max) odd_max = ao;
        if (ae > even_max) even_max = ae;
    }
    energy[idx] = sqrt(odd_max * odd_max + even_max * even_max);
}
"""

_DIRECTIONS = 8


class _ResolutionBuffers:
    """Reusable device buffers for one analysis resolution."""

    __slots__ = ("source", "row_g0", "col_g0", "col_g1", "b1", "b2", "b3",
                 "b4", "bcross", "energy", "odd_planes")

    def __init__(self, **kwargs: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kwargs[name])


class GpuGaborAccelerator:
    """Executes the package's own separable Gabor basis on the GPU.

    Deliberately narrow: one context, one queue, cached kernel objects and
    per-resolution buffers. Buffers are allocated once per resolution and
    reused, because allocating eight 1080p planes per frame costs more than the
    convolution itself. Kernel objects are retrieved once; repeated attribute
    access on a ``cl.Program`` rebuilds a kernel each time at considerable
    expense (pyopencl warns about exactly this).

    Nothing here invents evidence. If no device is usable the constructor
    raises :class:`GpuGaborUnavailable` and the caller decides whether to run
    the CPU path; a broken GPU must never be reported as an empty scene.
    """

    def __init__(
        self,
        *,
        scales: Sequence[int] = (1, 2, 4, 8),
        prefer_discrete: bool = True,
        cl_module: Optional[Any] = None,
        max_cached_resolutions: int = 4,
        device: Optional[Any] = None,
    ) -> None:
        self._scales = tuple(int(s) for s in scales)
        self._lock = threading.RLock()
        self._max_cached = max(1, int(max_cached_resolutions))
        self._buffers: Dict[Tuple[int, int], _ResolutionBuffers] = {}
        self._buffer_order: List[Tuple[int, int]] = []
        self._basis = SeparableGaborBasis(scales=list(self._scales))

        self._kernels: Dict[Tuple[int, str], np.ndarray] = {}
        for sigma in self._scales:
            kernel = self._basis._kernels[sigma]
            for name in ("G0", "G1", "G2"):
                self._kernels[(sigma, name)] = np.ascontiguousarray(
                    np.asarray(kernel[name], dtype=np.float32).ravel())

        thetas = [float(t) for t in self._basis.THETAS]
        if len(thetas) != _DIRECTIONS:
            raise GpuGaborUnavailable(
                f"the synthesise kernel hardcodes {_DIRECTIONS} directions but "
                f"the basis declares {len(thetas)}")
        self._cos_t = np.ascontiguousarray(
            [np.cos(t) for t in thetas], dtype=np.float32)
        self._sin_t = np.ascontiguousarray(
            [np.sin(t) for t in thetas], dtype=np.float32)

        self._cl: Any = cl_module
        self._context = None
        self._queue = None
        self._conv_kernel = None
        self._synth_kernel = None
        self._device_name = "none"
        self._device_units = 0
        self._kernel_buffers: Dict[Tuple[int, str], Any] = {}
        self._trig_buffers: Dict[str, Any] = {}
        self._probe(prefer_discrete=prefer_discrete, pinned=device)

    # -- construction -------------------------------------------------------
    def _probe(self, *, prefer_discrete: bool, pinned: Optional[Any] = None) -> None:
        if self._cl is None:
            try:
                import pyopencl as cl_module
            except Exception as exc:
                raise GpuGaborUnavailable(
                    f"pyopencl is not importable: {exc}") from exc
            self._cl = cl_module
        cl = self._cl

        ranked: List[Tuple[float, Any, str]] = []
        if pinned is not None:
            # A caller that measured several devices asks for one exact device;
            # ranking by name or vendor would decide by label instead of
            # measurement, so a pinned device is used as given.
            ranked.append((float("inf"), pinned, str(getattr(pinned, "name", ""))))
        else:
            for platform in cl.get_platforms():
                for device in platform.get_devices():
                    if device.type != cl.device_type.GPU:
                        continue
                    discrete = "intel" not in device.name.lower()
                    score = float(device.max_compute_units)
                    if prefer_discrete and not discrete:
                        score *= 0.5
                    score *= 1.0 + min(device.global_mem_size / (16 * 1024 ** 3), 1.0)
                    ranked.append((score, device, device.name))
        if not ranked:
            raise GpuGaborUnavailable("no OpenCL GPU device was enumerated")

        ranked.sort(key=lambda item: item[0], reverse=True)
        failures: List[str] = []
        for _score, device, name in ranked:
            try:
                context = cl.Context([device])
                queue = cl.CommandQueue(context)
                program = build_opencl_program(cl.Program(context, SEPARABLE_GABOR_SOURCE))
                self._context = context
                self._queue = queue
                self._conv_kernel = cl.Kernel(program, "conv_axis")
                self._synth_kernel = cl.Kernel(program, "synthesize")
                self._device_name = name
                self._device_units = int(device.max_compute_units)
                flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
                self._trig_buffers = {
                    "cos": cl.Buffer(context, flags, hostbuf=self._cos_t),
                    "sin": cl.Buffer(context, flags, hostbuf=self._sin_t),
                }
                for key, kernel in self._kernels.items():
                    self._kernel_buffers[key] = cl.Buffer(
                        context, flags, hostbuf=kernel)
                self._verify_device()
                return
            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        raise GpuGaborUnavailable(
            "no OpenCL device could build the separable Gabor program: "
            + "; ".join(failures))

    def _verify_device(self) -> None:
        """Prove the device really computes before claiming it is available."""
        probe = np.zeros((16, 16), dtype=np.float32)
        probe[4:12, 4:12] = 1.0
        result = self.orientation_energy(probe)
        energy = result[min(result)]["energy"]
        if energy.shape != probe.shape or not np.isfinite(energy).any():
            raise GpuGaborUnavailable("device probe produced no finite energy")
        if float(energy.max()) <= 0.0:
            raise GpuGaborUnavailable("device probe produced an empty response")

    # -- public surface -----------------------------------------------------
    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def device_compute_units(self) -> int:
        return self._device_units

    @property
    def scales(self) -> Tuple[int, ...]:
        return self._scales

    def health(self) -> Dict[str, Any]:
        return {
            "backend": "opencl-separable-gabor",
            "device": self._device_name,
            "compute_units": self._device_units,
            "scales": list(self._scales),
            "cached_resolutions": len(self._buffers),
        }

    def orientation_energy(
            self, gray: np.ndarray) -> Dict[int, Dict[str, Any]]:
        """Return ``{scale: {"energy": HxW float32, "dirs": [8 x HxW]}}``.

        Structurally identical to ``learner._gabor_orientation_energy`` so the
        GPU path is a drop-in replacement for the CPU path.
        """
        image = np.ascontiguousarray(gray, dtype=np.float32)
        if image.ndim != 2 or image.size == 0:
            raise ValueError("gray must be a non-empty 2-D plane")
        if not np.isfinite(image).all():
            raise ValueError("gray plane contains non-finite values")
        height, width = image.shape

        with self._lock:
            buffers = self._ensure_buffers(height, width)
            cl = self._cl
            queue = self._queue
            global_size = (width, height)

            cl.enqueue_copy(queue, buffers.source, image)

            results: Dict[int, Dict[str, Any]] = {}
            for sigma in self._scales:
                # Three first passes, shared by five bases: B1/B3 both start
                # from G0 along x, B2/B4 from G0 along y, B_cross from G1
                # along y. Eight separable convolutions per scale.
                self._conv(buffers.source, buffers.row_g0, sigma, "G0",
                           width, height, axis=1)
                self._conv(buffers.source, buffers.col_g0, sigma, "G0",
                           width, height, axis=0)
                self._conv(buffers.source, buffers.col_g1, sigma, "G1",
                           width, height, axis=0)

                self._conv(buffers.row_g0, buffers.b1, sigma, "G1",
                           width, height, axis=0)
                self._conv(buffers.col_g0, buffers.b2, sigma, "G1",
                           width, height, axis=1)
                self._conv(buffers.row_g0, buffers.b3, sigma, "G2",
                           width, height, axis=0)
                self._conv(buffers.col_g0, buffers.b4, sigma, "G2",
                           width, height, axis=1)
                self._conv(buffers.col_g1, buffers.bcross, sigma, "G1",
                           width, height, axis=1)

                self._synth_kernel(
                    queue, global_size, None,
                    buffers.b1, buffers.b2, buffers.b3, buffers.b4,
                    buffers.bcross, buffers.energy, buffers.odd_planes,
                    np.int32(width), np.int32(height),
                    self._trig_buffers["cos"], self._trig_buffers["sin"])

                energy_host = np.empty((height, width), dtype=np.float32)
                cl.enqueue_copy(queue, energy_host, buffers.energy)
                odd_host = np.empty(
                    (_DIRECTIONS, height, width), dtype=np.float32)
                cl.enqueue_copy(queue, odd_host, buffers.odd_planes)

                results[sigma] = {
                    "energy": energy_host,
                    "dirs": [odd_host[d] for d in range(_DIRECTIONS)],
                }
            queue.finish()
            return results

    # -- internals ----------------------------------------------------------
    def _conv(self, src: Any, dst: Any, sigma: int, name: str,
              width: int, height: int, *, axis: int) -> None:
        kernel = self._kernels[(sigma, name)]
        size = int(kernel.shape[0])
        # Keyed by (sigma, name), not by length: G0/G1/G2 of one sigma share a
        # length (7/13/25/49) but hold completely different values, so a
        # length-keyed cache let them overwrite one another on the device.
        buffer = self._kernel_buffers[(sigma, name)]
        self._conv_kernel(
            self._queue, (width, height), None,
            src, dst, buffer,
            np.int32(width), np.int32(height),
            np.int32(size), np.int32(axis))

    def _ensure_buffers(self, height: int, width: int) -> _ResolutionBuffers:
        key = (height, width)
        cached = self._buffers.get(key)
        if cached is not None:
            return cached

        cl = self._cl
        read_write = cl.mem_flags.READ_WRITE
        plane = height * width * 4
        buffers = _ResolutionBuffers(
            source=cl.Buffer(self._context, cl.mem_flags.READ_ONLY, plane),
            row_g0=cl.Buffer(self._context, read_write, plane),
            col_g0=cl.Buffer(self._context, read_write, plane),
            col_g1=cl.Buffer(self._context, read_write, plane),
            b1=cl.Buffer(self._context, read_write, plane),
            b2=cl.Buffer(self._context, read_write, plane),
            b3=cl.Buffer(self._context, read_write, plane),
            b4=cl.Buffer(self._context, read_write, plane),
            bcross=cl.Buffer(self._context, read_write, plane),
            energy=cl.Buffer(self._context, cl.mem_flags.WRITE_ONLY, plane),
            odd_planes=cl.Buffer(
                self._context, cl.mem_flags.WRITE_ONLY, plane * _DIRECTIONS),
        )
        if len(self._buffer_order) >= self._max_cached:
            self._buffers.pop(self._buffer_order.pop(0), None)
        self._buffers[key] = buffers
        self._buffer_order.append(key)
        return buffers
