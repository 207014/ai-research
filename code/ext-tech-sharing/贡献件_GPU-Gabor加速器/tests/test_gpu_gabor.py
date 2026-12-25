"""GPU separable-Gabor accelerator: equivalence, honesty and determinism.

These tests pin the numerical contract between the GPU path and the CPU
``SeparableGaborBasis`` path. They exist because two real defects were found
while bringing the idle GPU online, and both were invisible to an
``energy``-only check:

1. A length-keyed kernel cache let G0/G1/G2 of one sigma overwrite each other
   on the device (they share a length: 7/13/25/49).
2. The kernel computed a correlation, not a convolution. G1 is antisymmetric,
   so every odd direction plane came back sign-flipped while ``energy`` stayed
   correct (energy reads |odd|, and B_cross carries two G1 factors that
   cancel). Only comparing all eight direction planes catches this.

Tests that need a real device skip cleanly when no OpenCL GPU is present; the
honesty test does not, because it exercises the failure path with a stub.
"""
from __future__ import annotations

import numpy as np
import pytest

from xiaomeng.modalities.vision import learner
from xiaomeng.modalities.vision.gpu_gabor import (
    GpuGaborAccelerator,
    GpuGaborUnavailable,
)


@pytest.fixture(scope="module")
def accelerator():
    try:
        return GpuGaborAccelerator()
    except GpuGaborUnavailable as exc:
        pytest.skip(f"no usable OpenCL GPU on this host: {exc}")


_SHAPES = [(16, 16), (64, 64), (180, 320), (7, 1920), (3, 3), (1, 1920)]


def test_gpu_matches_cpu_energy_and_every_direction_plane(accelerator):
    """All eight odd planes plus energy must equal the CPU path.

    A 3.6e-7 bound is float32 rounding; the sign-flip defect measured 1.34 and
    the cache-overwrite defect measured 1.77, so both are caught decisively.
    """
    rng = np.random.default_rng(7)
    for shape in _SHAPES:
        gray = rng.random(shape).astype(np.float32)
        cpu, _ = learner._gabor_orientation_energy(gray)
        gpu = accelerator.orientation_energy(gray)

        assert set(gpu) == set(cpu), f"{shape}: scale set differs"
        for sigma in cpu:
            energy_diff = float(np.max(np.abs(
                cpu[sigma]["energy"] - gpu[sigma]["energy"])))
            assert energy_diff < 1e-4, (
                f"{shape} sigma {sigma}: energy differs by {energy_diff:.2e}")
            assert len(gpu[sigma]["dirs"]) == learner.GABOR_DIRS
            for direction in range(learner.GABOR_DIRS):
                dir_diff = float(np.max(np.abs(
                    np.asarray(cpu[sigma]["dirs"][direction])
                    - gpu[sigma]["dirs"][direction])))
                assert dir_diff < 1e-4, (
                    f"{shape} sigma {sigma} dir {direction}: differs by "
                    f"{dir_diff:.2e} (a sign flip is ~2x the plane magnitude)")


def test_direction_planes_are_not_sign_flipped(accelerator):
    """Regression guard for the correlation-vs-convolution defect."""
    gray = np.random.default_rng(3).random((48, 48)).astype(np.float32)
    cpu, _ = learner._gabor_orientation_energy(gray)
    gpu = accelerator.orientation_energy(gray)
    sigma = min(cpu)

    for direction in range(learner.GABOR_DIRS):
        cpu_plane = np.asarray(cpu[sigma]["dirs"][direction], dtype=np.float64)
        gpu_plane = np.asarray(gpu[sigma]["dirs"][direction], dtype=np.float64)
        negated = float(np.max(np.abs(gpu_plane + cpu_plane)))
        direct = float(np.max(np.abs(gpu_plane - cpu_plane)))
        assert direct < negated, (
            f"direction {direction} matches -CPU better than CPU: the kernel "
            "is correlating an antisymmetric G1 instead of convolving it")


def test_kernel_cache_does_not_cross_contaminate_scales(accelerator):
    """Regression guard for the length-keyed cache overwrite defect.

    G0/G1/G2 of one sigma share a length but differ in value; if the device
    buffer were keyed by length, a later upload would silently replace an
    earlier kernel. Distinct per-scale results prove each kernel is intact.
    """
    gray = np.random.default_rng(11).random((64, 64)).astype(np.float32)
    result = accelerator.orientation_energy(gray)

    assert set(result) == set(accelerator.scales)
    energies = {sigma: float(np.max(result[sigma]["energy"])) for sigma in result}
    assert len(set(round(v, 6) for v in energies.values())) == len(energies), (
        f"per-scale energies collapsed, kernels likely shared a buffer: {energies}")


def test_gpu_path_is_deterministic(accelerator):
    """The subject is deterministic; replays must be bit-stable."""
    gray = np.random.default_rng(5).random((96, 128)).astype(np.float32)
    first = accelerator.orientation_energy(gray)
    second = accelerator.orientation_energy(gray)

    for sigma in first:
        assert np.array_equal(first[sigma]["energy"], second[sigma]["energy"])
        for direction in range(learner.GABOR_DIRS):
            assert np.array_equal(first[sigma]["dirs"][direction],
                                  second[sigma]["dirs"][direction])


def test_reflect_boundary_not_edge_clamp(accelerator):
    """A border-heavy frame distinguishes reflect from clamp (~0.6 apart)."""
    gray = np.zeros((24, 24), dtype=np.float32)
    gray[0:2, :] = 1.0          # energy concentrated at the border
    gray[:, 0:2] = 1.0

    cpu, _ = learner._gabor_orientation_energy(gray)
    gpu = accelerator.orientation_energy(gray)
    sigma = min(cpu)

    diff = float(np.max(np.abs(cpu[sigma]["energy"] - gpu[sigma]["energy"])))
    assert diff < 1e-4, f"border handling differs by {diff:.2e}; expected reflect"


def test_rejects_non_finite_and_bad_shapes(accelerator):
    """Honest failure rather than synthetic replacement evidence."""
    with pytest.raises(ValueError):
        accelerator.orientation_energy(np.zeros((0, 0), dtype=np.float32))
    with pytest.raises(ValueError):
        bad = np.zeros((8, 8), dtype=np.float32)
        bad[0, 0] = np.nan
        accelerator.orientation_energy(bad)
    with pytest.raises(ValueError):
        accelerator.orientation_energy(np.zeros((4, 4, 3), dtype=np.float32))


def test_reports_the_stronger_device(accelerator):
    """Device selection is measured, not assumed; a real device is named."""
    assert accelerator.device_name and accelerator.device_name != "none"
    assert accelerator.device_compute_units > 0
    health = accelerator.health()
    assert health["backend"] == "opencl-separable-gabor"
    assert health["scales"] == list(accelerator.scales)


def test_raises_when_no_device_is_usable():
    """A host with no GPU device must raise, never fake an empty scene.

    This does not need real hardware: a stub platform with no GPU devices
    drives the same failure path.
    """
    class _NoGpuPlatform:
        def get_devices(self):
            return []

    class _StubCl:
        device_type = type("DT", (), {"GPU": 4})

        @staticmethod
        def get_platforms():
            return [_NoGpuPlatform()]

    with pytest.raises(GpuGaborUnavailable):
        GpuGaborAccelerator(cl_module=_StubCl)


def test_raises_when_program_build_fails():
    """A device that enumerates but cannot build must raise, not silently pass."""
    class _Device:
        name = "broken-gpu"
        type = 4
        max_compute_units = 8
        global_mem_size = 4 * 1024 ** 3

    class _Platform:
        def get_devices(self):
            return [_Device()]

    class _StubCl:
        device_type = type("DT", (), {"GPU": 4})

        @staticmethod
        def get_platforms():
            return [_Platform()]

        class Context:
            def __init__(self, *args):
                raise RuntimeError("simulated context failure")

    with pytest.raises(GpuGaborUnavailable):
        GpuGaborAccelerator(cl_module=_StubCl)
