"""Guards for the exact-equivalence OpenCL gabor/harris provider.

The provider must be bit-identical to the CPU reference paths on real OpenCL
hardware; if the platform has no usable OpenCL device these tests are skipped
with a clear reason instead of failing.
"""
import numpy as np
import pytest

from gpu_gabor_exact import ExactGaborProvider, create_default_provider


def _has_device() -> bool:
    try:
        import pyopencl as cl
        cl.create_some_context(interactive=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_device(), reason="no usable OpenCL device")
def test_provider_bit_equals_cpu_reference():
    import pyopencl as cl
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    provider = ExactGaborProvider(ctx, queue)
    rng = np.random.default_rng(5)
    img = rng.random((48, 64)).astype(np.float32)

    cpu_bp = provider.basis.apply_basis(img)
    gpu_bp = provider.apply_basis(img)
    for sigma in provider.scales:
        for name in ('B1', 'B2', 'B3', 'B4', 'B_cross'):
            assert np.array_equal(cpu_bp[sigma][name], gpu_bp[sigma][name]), (
                f"scale {sigma} {name} is not bit-equal")

    from gabor_filterbank import harris_corners as cpu_harris
    cpu_c, cpu_s = cpu_harris(img, max_corners=200)
    gpu_c, gpu_s = provider.harris_corners(img, max_corners=200)
    assert np.array_equal(cpu_c, gpu_c), "harris corner coordinates are not bit-equal"
    assert np.array_equal(cpu_s, gpu_s), "harris corner scores are not bit-equal"


@pytest.mark.skipif(not _has_device(), reason="no usable OpenCL device")
def test_provider_numeric_probe_passes():
    import pyopencl as cl
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    provider = ExactGaborProvider(ctx, queue)
    ok, worst = provider.probe_numeric(seed=99)
    assert ok, f"numeric probe failed with worst={worst:.3e}"
    assert worst == 0.0