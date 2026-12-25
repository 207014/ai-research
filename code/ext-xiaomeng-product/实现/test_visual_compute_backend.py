"""Tests for the visual compute backend abstraction."""

import hashlib
import time

import numpy as np
import pytest

from visual_compute_backend import (
    BackendFactory,
    BackendHealth,
    BackendKind,
    CPUBackend,
    DeviceInfo,
    OpenCLBackend,
    VisualComputeBackend,
    VisualComputeError,
    create_visual_backend,
)


class _FakeEvent:
    def wait(self):
        return None


class _FakeBuffer:
    def __init__(self, context, flags, size=None, hostbuf=None):
        self.data = None if hostbuf is None else np.array(hostbuf, dtype=np.float32, copy=True)
        self.size = size


class _FakeKernel:
    def __call__(self, queue, shape, local_size, source, destination):
        destination.data = np.clip(source.data, 0.0, 1.0)
        return _FakeEvent()


class _FakeProgram:
    def __init__(self, context, source):
        self.context = context
        self.source = source
        self.visual_probe = _FakeKernel()

    def build(self):
        return self


class _FakeCL:
    class mem_flags:
        READ_ONLY = 1
        WRITE_ONLY = 2
        COPY_HOST_PTR = 4

    def __init__(self):
        self.context_calls = 0
        self.queue_calls = 0
        self.program_calls = 0
        self.copy_calls = 0

    def create_some_context(self, interactive=False):
        assert interactive is False
        self.context_calls += 1
        return object()

    def CommandQueue(self, context):
        self.queue_calls += 1
        return object()

    def Program(self, context, source):
        self.program_calls += 1
        assert "__kernel" in source
        return _FakeProgram(context, source)

    Buffer = _FakeBuffer

    def enqueue_copy(self, queue, destination, source):
        self.copy_calls += 1
        destination[...] = source.data
        return _FakeEvent()


class _UnavailableCL:
    def create_some_context(self, interactive=False):
        raise RuntimeError("no OpenCL platform")


def test_backend_kind_values_are_stable():
    assert BackendKind.CPU.value == "cpu"
    assert BackendKind.OPENCL.value == "opencl"
    assert BackendKind.GPU is BackendKind.OPENCL


def test_cpu_is_visual_compute_protocol():
    assert isinstance(CPUBackend(), VisualComputeBackend)


def test_cpu_health_is_selected_and_healthy():
    health = CPUBackend().health
    assert isinstance(health, BackendHealth)
    assert health.kind is BackendKind.CPU
    assert health.healthy is True
    assert health.selected is True


def test_gray_uint8_is_float32_in_zero_one():
    result = CPUBackend().gray(np.array([[0, 128, 255]], dtype=np.uint8))
    assert result.dtype == np.float32
    assert result.shape == (1, 3)
    assert np.all((result >= 0) & (result <= 1))
    np.testing.assert_allclose(result, [[0.0, 128 / 255, 1.0]])


def test_gray_float_unit_range_is_preserved():
    frame = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float64)
    result = CPUBackend().gray(frame)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, frame)


def test_gray_float_255_range_is_normalized():
    result = CPUBackend().gray(np.array([[0.0, 127.5, 255.0]], dtype=np.float32))
    np.testing.assert_allclose(result, [[0.0, 0.5, 1.0]])


def test_gray_rgb_uses_fixed_luma_coefficients():
    frame = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    result = CPUBackend().gray(frame)
    np.testing.assert_allclose(result, [[0.299, 0.587, 0.114]], rtol=1e-6)


def test_gray_rgba_ignores_alpha():
    frame = np.array([[[255, 0, 0, 0], [255, 0, 0, 255]]], dtype=np.uint8)
    result = CPUBackend().gray(frame)
    np.testing.assert_allclose(result[0, 0], result[0, 1])


def test_gray_single_channel_is_squeezed():
    result = CPUBackend().gray(np.ones((2, 3, 1), dtype=np.uint8) * 255)
    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert np.all(result == 1.0)


def test_resize_downscales_and_keeps_value_contract():
    frame = np.arange(24, dtype=np.uint8).reshape(4, 6)
    result = CPUBackend().resize(frame, 3)
    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert result.max() <= 1.0
    assert result.min() >= 0.0


def test_resize_does_not_upscale():
    frame = np.ones((2, 3), dtype=np.uint8) * 255
    result = CPUBackend().resize(frame, 10)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, 1.0)


def test_resize_one_pixel_image_is_stable():
    result = CPUBackend().resize(np.array([[128]], dtype=np.uint8), 1)
    assert result.shape == (1, 1)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, 128 / 255)


def test_signature_is_deterministic_sha256_of_canonical_float32():
    image = np.array([[0.0, 1.0]], dtype=np.float64)
    expected = hashlib.sha256(np.asarray(image, dtype="<f4").tobytes()).hexdigest()
    backend = CPUBackend()
    assert backend.signature(image) == expected
    assert backend.signature(image) == backend.signature(image.copy())


def test_signature_changes_when_pixels_change():
    backend = CPUBackend()
    assert backend.signature([[0.0]]) != backend.signature([[1.0]])


def test_cpu_gabor_is_float32_same_shape_and_zero_one():
    image = np.zeros((9, 11), dtype=np.float32)
    image[4, 5] = 1.0
    result = CPUBackend().gabor(image, {"kernel_size": 3, "sigma": 1, "frequency": 0.2})
    assert result.shape == image.shape
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))
    assert np.min(result) >= 0.0 and np.max(result) <= 1.0


def test_cpu_gabor_accepts_attribute_config():
    class Config:
        sigma = 1.5
        frequency = 0.2
        kernel_size = 5

    result = CPUBackend().gabor(np.ones((5, 5), dtype=np.float32), Config())
    assert result.shape == (5, 5)
    assert result.dtype == np.float32


def test_gabor_constant_image_is_zero():
    result = CPUBackend().gabor(np.ones((7, 7), dtype=np.float32), {"kernel_size": 3})
    np.testing.assert_allclose(result, 0.0)


def test_opencl_probe_builds_and_executes_real_kernel():
    fake = _FakeCL()
    backend = OpenCLBackend(fake)
    health = backend.health
    assert health.healthy is True
    assert health.available is True
    assert health.probe_attempted is True
    assert health.probe_succeeded is True
    assert fake.context_calls == 1
    assert fake.queue_calls == 1
    assert fake.program_calls == 1
    assert fake.copy_calls == 1


def test_opencl_gray_matches_cpu_shape_dtype_and_values():
    fake = _FakeCL()
    frame = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    cpu = CPUBackend().gray(frame)
    gpu = OpenCLBackend(fake).gray(frame)
    assert gpu.shape == cpu.shape
    assert gpu.dtype == np.float32
    np.testing.assert_allclose(gpu, cpu)


def test_opencl_signature_matches_cpu():
    frame = np.arange(12, dtype=np.uint8).reshape(3, 4)
    fake = _FakeCL()
    assert OpenCLBackend(fake).signature(frame) == CPUBackend().signature(frame)


def test_opencl_gabor_explicitly_falls_back_to_cpu():
    fake = _FakeCL()
    backend = OpenCLBackend(fake)
    result = backend.gabor(np.eye(5, dtype=np.float32), {"kernel_size": 3})
    assert backend.health.gabor_fallback_cpu is True
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, CPUBackend().gabor(np.eye(5, dtype=np.float32), {"kernel_size": 3}))


def test_factory_selects_opencl_only_after_probe():
    fake = _FakeCL()
    backend = BackendFactory(fake).create(DeviceInfo(kind=BackendKind.AUTO))
    assert isinstance(backend, OpenCLBackend)
    assert backend.health.selected is True
    assert backend.health.probe_succeeded is True


def test_factory_unavailable_opencl_returns_auditable_cpu_fallback():
    backend = create_visual_backend(backend_kind=BackendKind.OPENCL, cl_module=_UnavailableCL())
    assert isinstance(backend, CPUBackend)
    assert backend.health.selected is True
    assert backend.health.kind is BackendKind.CPU
    assert backend.health.fallback_reason is not None
    assert "opencl fallback" in backend.health.fallback_reason
    assert "no OpenCL platform" in backend.health.fallback_reason


def test_factory_explicit_cpu_does_not_probe_opencl():
    fake = _FakeCL()
    backend = create_visual_backend(backend_kind="cpu", cl_module=fake)
    assert isinstance(backend, CPUBackend)
    assert fake.context_calls == 0


def test_factory_respects_device_opencl_disabled():
    fake = _FakeCL()
    info = DeviceInfo(opencl_available=False)
    backend = BackendFactory(fake).create(info)
    assert isinstance(backend, CPUBackend)
    assert backend.health.fallback_reason == "device_info.opencl_available=False"
    assert fake.context_calls == 0


def test_factory_respects_unavailable_device():
    fake = _FakeCL()
    backend = BackendFactory(fake).create(DeviceInfo(available=False))
    assert isinstance(backend, CPUBackend)
    assert backend.health.fallback_reason == "device_info.available=False"
    assert fake.context_calls == 0


def test_factory_accepts_backend_kind_as_first_argument():
    backend = BackendFactory(_UnavailableCL()).create("opencl")
    assert isinstance(backend, CPUBackend)
    assert backend.health.fallback_reason is not None


@pytest.mark.parametrize("bad", [None, [], "bad", np.array(1.0)])
def test_gray_rejects_invalid_shapes(bad):
    with pytest.raises(VisualComputeError):
        CPUBackend().gray(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_gray_rejects_nan_and_inf(bad):
    with pytest.raises(VisualComputeError):
        CPUBackend().gray(np.array([[bad]], dtype=np.float32))


def test_gray_rejects_non_numeric_data():
    with pytest.raises(VisualComputeError):
        CPUBackend().gray(np.array([["pixel"]]))


def test_gray_rejects_out_of_range_float_data():
    with pytest.raises(VisualComputeError):
        CPUBackend().gray(np.array([[256.0]], dtype=np.float32))


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_resize_rejects_invalid_max_side(bad):
    with pytest.raises(VisualComputeError):
        CPUBackend().resize(np.ones((2, 2), dtype=np.float32), bad)


def test_signature_rejects_non_2d_input():
    with pytest.raises(VisualComputeError):
        CPUBackend().signature(np.ones((2, 2, 3), dtype=np.float32))


def test_gabor_rejects_invalid_configuration():
    with pytest.raises(VisualComputeError):
        CPUBackend().gabor(np.ones((5, 5), dtype=np.float32), {"sigma": 0})
    with pytest.raises(VisualComputeError):
        CPUBackend().gabor(np.ones((5, 5), dtype=np.float32), {"kernel_size": 4})


def test_health_to_dict_is_auditable_and_serializable():
    health = CPUBackend("test fallback").health.to_dict()
    assert health["kind"] == "cpu"
    assert health["fallback_reason"] == "test fallback"
    assert health["selected"] is True


def test_color_returns_canonical_rgb_float32_and_drops_alpha():
    frame = np.array([[[10, 20, 30, 0], [40, 50, 60, 255]]], dtype=np.uint8)
    result = CPUBackend().color(frame, color_order="RGBA")
    assert result.shape == (1, 2, 3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0, 0], np.asarray([10, 20, 30], dtype=np.float32) / 255.0)


def test_bgra_is_reordered_without_using_alpha():
    frame = np.array([[[30, 20, 10, 255]]], dtype=np.uint8)
    result = CPUBackend().color(frame, color_order="BGRA")
    np.testing.assert_allclose(result[0, 0], np.asarray([10, 20, 30], dtype=np.float32) / 255.0)


@pytest.mark.parametrize("order,frame", [
    ("RGB", np.array([[[10, 20, 30]]], dtype=np.uint8)),
    ("BGR", np.array([[[30, 20, 10]]], dtype=np.uint8)),
    ("RGBA", np.array([[[10, 20, 30, 99]]], dtype=np.uint8)),
    ("BGRA", np.array([[[30, 20, 10, 99]]], dtype=np.uint8)),
])
def test_color_order_matrix_has_same_rgb_result(order, frame):
    result = CPUBackend().color(frame, color_order=order)
    np.testing.assert_allclose(result[0, 0], np.asarray([10, 20, 30], dtype=np.float32) / 255.0)


def test_resize_color_preserves_three_channel_contract():
    frame = np.zeros((1080, 1920, 4), dtype=np.uint8)
    result = CPUBackend().resize_color(frame, 960, color_order="BGRA")
    assert result.shape == (540, 960, 3)
    assert result.dtype == np.float32


def test_default_visual_backend_contract_is_1080p_full_color():
    backend = CPUBackend()
    metadata = backend.performance_metadata
    assert metadata["input_resolution"] == (1920, 1080)
    assert metadata["color_output"] == "RGB float32 [0,1]"


@pytest.mark.parametrize("order", ["", "XYZ", "rgba8", None])
def test_color_rejects_unknown_channel_order(order):
    with pytest.raises(VisualComputeError):
        CPUBackend().color(np.zeros((1, 1, 3), dtype=np.uint8), color_order=order)


def test_color_rejects_channel_count_order_mismatch():
    with pytest.raises(VisualComputeError):
        CPUBackend().color(np.zeros((1, 1, 4), dtype=np.uint8), color_order="RGB")


def test_color_rejects_non_image_shape():
    with pytest.raises(VisualComputeError):
        CPUBackend().color(np.zeros((3,), dtype=np.uint8))


def test_cpu_and_opencl_color_outputs_match():
    frame = np.array([[[1, 2, 3, 4], [250, 100, 5, 0]]], dtype=np.uint8)
    cpu = CPUBackend().color(frame, color_order="BGRA")
    gpu = OpenCLBackend(_FakeCL()).color(frame, color_order="BGRA")
    assert gpu.shape == cpu.shape
    assert gpu.dtype == cpu.dtype
    np.testing.assert_allclose(gpu, cpu)


def test_opencl_performance_metadata_records_probe_and_resolution():
    backend = OpenCLBackend(_FakeCL())
    metadata = backend.performance_metadata
    assert metadata["proven_gpu_primitive"] == "visual_probe clamp"
    assert metadata["input_resolution"] == (1920, 1080)
    assert backend.health.probe_succeeded is True


def test_explicit_preview_allows_small_backend_configuration():
    backend = CPUBackend(resolution=(320, 240), min_resolution=(320, 240), allow_low_resolution=True)
    assert backend.performance_metadata["input_resolution"] == (320, 240)


def test_quality_backend_configuration_rejects_small_resolution():
    with pytest.raises(VisualComputeError):
        CPUBackend(resolution=(320, 240))


# =====================================================================
# Gabor GPU/CPU Performance Comparison Tests
# =====================================================================


class _FakeGaborKernel:
    """Fake Gabor kernel that mimics CPU implementation for testing."""
    def __call__(self, queue, global_size, local_size, image_buf, kernel_buf, output_buf, height, width, kernel_size):
        # Extract data from fake buffers
        image = image_buf.data.reshape(height.item(), width.item())
        kernel = kernel_buf.data.reshape(kernel_size.item(), kernel_size.item())
        
        # Perform convolution (simplified edge clamping)
        h, w = image.shape
        k_size = kernel.shape[0]
        radius = k_size // 2
        output = np.zeros_like(image)
        
        for row in range(h):
            for col in range(w):
                conv_sum = 0.0
                for ky in range(k_size):
                    for kx in range(k_size):
                        iy = np.clip(row + ky - radius, 0, h - 1)
                        ix = np.clip(col + kx - radius, 0, w - 1)
                        conv_sum += image[iy, ix] * kernel[ky, kx]
                output[row, col] = conv_sum
        
        output_buf.data = output.ravel()
        return _FakeEvent()


class _FakeCLWithGabor(_FakeCL):
    """Extended fake OpenCL with Gabor kernel support."""
    
    def Program(self, context, source):
        self.program_calls += 1
        assert "__kernel" in source
        program = _FakeProgram(context, source)
        if "gabor_convolve" in source:
            program.gabor_convolve = _FakeGaborKernel()
        return program


def test_opencl_gabor_kernel_is_available_after_probe():
    """Test that Gabor kernel is detected and marked available after successful probe."""
    fake = _FakeCLWithGabor()
    backend = OpenCLBackend(fake)
    assert backend._gabor_available is True
    assert backend.health.probe_succeeded is True
    assert backend._performance.get("gabor_backend") == "opencl"


def test_opencl_gabor_uses_gpu_when_available():
    """Test that OpenCL backend uses GPU for Gabor when kernel is available."""
    fake = _FakeCLWithGabor()
    backend = OpenCLBackend(fake)
    image = np.random.rand(50, 60).astype(np.float32)
    result = backend.gabor(image, {"kernel_size": 5, "sigma": 1.5, "frequency": 0.2})
    
    assert result.shape == image.shape
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))
    assert backend.health.gabor_fallback_cpu is False


def test_opencl_gabor_matches_cpu_numerically():
    """Test that GPU Gabor produces results matching CPU within tolerance."""
    fake = _FakeCLWithGabor()
    image = np.random.rand(40, 50).astype(np.float32)
    config = {"kernel_size": 7, "sigma": 2.0, "frequency": 0.25, "theta": 0.0}
    
    cpu_result = CPUBackend().gabor(image, config)
    gpu_result = OpenCLBackend(fake).gabor(image, config)
    
    assert cpu_result.shape == gpu_result.shape
    assert cpu_result.dtype == gpu_result.dtype
    # Allow small numerical differences due to floating point precision
    np.testing.assert_allclose(cpu_result, gpu_result, rtol=1e-4, atol=1e-5)


def test_gabor_gpu_fallback_on_kernel_unavailable():
    """Test that Gabor falls back to CPU when GPU kernel is not available."""
    fake = _FakeCL()  # No Gabor kernel
    backend = OpenCLBackend(fake)
    image = np.random.rand(30, 40).astype(np.float32)
    result = backend.gabor(image, {"kernel_size": 5, "sigma": 1.5})
    
    assert result.shape == image.shape
    assert result.dtype == np.float32
    assert backend.health.gabor_fallback_cpu is True


@pytest.mark.parametrize("resolution,name", [
    ((180, 240), "240×180"),
    ((240, 320), "320×240"),
    ((360, 640), "640×360"),
])
def test_gabor_performance_comparison(resolution, name):
    """Performance comparison test for CPU vs GPU Gabor at different resolutions."""
    height, width = resolution
    image = np.random.rand(height, width).astype(np.float32)
    config = {"kernel_size": 11, "sigma": 2.5, "frequency": 0.2, "theta": 0.785}
    
    # CPU benchmark
    cpu_backend = CPUBackend(resolution=(width, height), min_resolution=(width, height), allow_low_resolution=True)
    cpu_start = time.perf_counter()
    cpu_result = cpu_backend.gabor(image, config)
    cpu_elapsed = (time.perf_counter() - cpu_start) * 1000.0
    
    # GPU benchmark
    fake_gpu = _FakeCLWithGabor()
    gpu_backend = OpenCLBackend(fake_gpu, resolution=(width, height), min_resolution=(width, height), allow_low_resolution=True)
    gpu_start = time.perf_counter()
    gpu_result = gpu_backend.gabor(image, config)
    gpu_elapsed = (time.perf_counter() - gpu_start) * 1000.0
    
    # Validate correctness
    assert cpu_result.shape == gpu_result.shape == (height, width)
    assert cpu_result.dtype == gpu_result.dtype == np.float32
    np.testing.assert_allclose(cpu_result, gpu_result, rtol=1e-4, atol=1e-5)
    
    # Report performance
    speedup = cpu_elapsed / max(gpu_elapsed, 0.001)
    print(f"\n[Gabor {name}] CPU: {cpu_elapsed:.2f}ms, GPU: {gpu_elapsed:.2f}ms, Speedup: {speedup:.2f}x")
    
    # Verify GPU was actually used (not fallback)
    assert gpu_backend.health.gabor_fallback_cpu is False


def test_gabor_shape_dtype_value_range_consistency():
    """Test that CPU and GPU backends produce consistent shape, dtype, and value range."""
    fake = _FakeCLWithGabor()
    test_images = [
        np.random.rand(100, 120).astype(np.float32),
        np.ones((80, 90), dtype=np.float32) * 0.5,
        np.eye(60, dtype=np.float32),
    ]
    
    for i, image in enumerate(test_images):
        config = {"kernel_size": 9, "sigma": 2.0, "frequency": 0.3}
        cpu_result = CPUBackend().gabor(image, config)
        gpu_result = OpenCLBackend(fake).gabor(image, config)
        
        # Shape consistency
        assert cpu_result.shape == gpu_result.shape == image.shape, f"Image {i}: shape mismatch"
        
        # Dtype consistency
        assert cpu_result.dtype == gpu_result.dtype == np.float32, f"Image {i}: dtype mismatch"
        
        # Value range [0, 1]
        assert np.all((cpu_result >= 0) & (cpu_result <= 1)), f"Image {i}: CPU values out of range"
        assert np.all((gpu_result >= 0) & (gpu_result <= 1)), f"Image {i}: GPU values out of range"
        
        # Numerical consistency
        np.testing.assert_allclose(cpu_result, gpu_result, rtol=1e-4, atol=1e-5, 
                                   err_msg=f"Image {i}: numerical mismatch")


def test_gabor_multi_orientation_consistency():
    """Test Gabor consistency across multiple orientations (mimicking multi-scale filterbank)."""
    fake = _FakeCLWithGabor()
    image = np.random.rand(120, 150).astype(np.float32)
    thetas = [0.0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    for theta in thetas:
        config = {"kernel_size": 11, "sigma": 2.0, "frequency": 0.25, "theta": theta}
        cpu_result = CPUBackend().gabor(image, config)
        gpu_result = OpenCLBackend(fake).gabor(image, config)
        
        np.testing.assert_allclose(cpu_result, gpu_result, rtol=1e-4, atol=1e-5,
                                   err_msg=f"Mismatch at theta={theta:.3f}")


def test_gabor_edge_cases():
    """Test Gabor with edge cases: constant image, single pixel, extreme parameters."""
    fake = _FakeCLWithGabor()
    
    # Constant image should produce zero output
    const_image = np.ones((50, 60), dtype=np.float32)
    cpu_const = CPUBackend().gabor(const_image, {"kernel_size": 5})
    gpu_const = OpenCLBackend(fake).gabor(const_image, {"kernel_size": 5})
    np.testing.assert_allclose(cpu_const, 0.0)
    np.testing.assert_allclose(gpu_const, 0.0)
    
    # Small kernel
    small_img = np.random.rand(20, 25).astype(np.float32)
    cpu_small = CPUBackend().gabor(small_img, {"kernel_size": 3, "sigma": 0.5})
    gpu_small = OpenCLBackend(fake).gabor(small_img, {"kernel_size": 3, "sigma": 0.5})
    np.testing.assert_allclose(cpu_small, gpu_small, rtol=1e-4, atol=1e-5)
    
    # Large kernel
    large_img = np.random.rand(100, 120).astype(np.float32)
    cpu_large = CPUBackend().gabor(large_img, {"kernel_size": 31, "sigma": 6.0})
    gpu_large = OpenCLBackend(fake).gabor(large_img, {"kernel_size": 31, "sigma": 6.0})
    np.testing.assert_allclose(cpu_large, gpu_large, rtol=1e-4, atol=1e-5)
