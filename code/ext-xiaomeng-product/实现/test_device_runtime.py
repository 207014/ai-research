"""Mock-only tests for GPU-first device runtime contracts."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend_config import BACKEND_PRIORITY, BackendConfig, BackendKind
from device_runtime import (
    BackendHealth,
    BackendProbe,
    BackendStatus,
    DeviceInfo,
    DeviceKind,
    DeviceRequest,
    DeviceSelector,
    ProbeReport,
    SelectionAudit,
    is_virtual_device,
)


def dev(device_id, backend, kind, name=None, available=True, virtual=False):
    return DeviceInfo(device_id, name or device_id, backend, kind, is_available=available, is_virtual=virtual)


def report(*devices):
    grouped = []
    for backend in BackendKind:
        found = tuple(d for d in devices if d.backend == backend)
        grouped.append(BackendHealth(backend, BackendStatus.AVAILABLE if found else BackendStatus.UNAVAILABLE, found))
    return ProbeReport(tuple(grouped))


def loader(mapping):
    def load(name):
        if name not in mapping:
            raise ImportError(name)
        value = mapping[name]
        if isinstance(value, BaseException):
            raise value
        return value
    return load


class FakeOpenCL:
    class device_type:
        GPU = 4
        CPU = 2

    def __init__(self, devices):
        self._devices = devices

    def get_platforms(self):
        return [SimpleNamespace(name="fake-platform", get_devices=lambda: self._devices)]


class FakeVulkan:
    VK_API_VERSION_1_0 = 1
    VkApplicationInfo = object
    VkInstanceCreateInfo = object

    def __init__(self, names):
        self.names = names

    def VkApplicationInfo(self, **kwargs):
        return kwargs

    def VkInstanceCreateInfo(self, **kwargs):
        return kwargs

    def vkCreateInstance(self, info, allocator):
        return "instance"

    def vkEnumeratePhysicalDevices(self, instance):
        return list(range(len(self.names)))

    def vkGetPhysicalDeviceProperties(self, physical):
        return SimpleNamespace(deviceName=self.names[physical])


def test_backend_kind_values_are_stable():
    assert [item.value for item in BackendKind] == ["cuda", "directml", "opencl", "vulkan", "cpu", "auto"]
    assert BackendKind.parse("auto") is None


def test_backend_priority_is_gpu_first_and_cpu_last():
    assert BACKEND_PRIORITY[-1] == BackendKind.CPU
    assert BACKEND_PRIORITY[:2] == (BackendKind.CUDA, BackendKind.DIRECTML)


def test_backend_aliases_normalize():
    assert BackendKind.parse("dml") is BackendKind.DIRECTML
    assert BackendKind.parse("open-cl") is BackendKind.OPENCL
    assert BackendKind.parse("vk") is BackendKind.VULKAN


def test_backend_config_is_serializable():
    config = BackendConfig("cuda", device_id="0", options={"x": 1})
    data = config.to_dict()
    assert data["backend"] == "cuda"
    assert json.loads(config.to_json())["device_id"] == "0"


def test_device_request_auto_is_default():
    request = DeviceRequest()
    assert request.is_auto
    assert request.to_dict()["backend"] == "auto"


def test_device_info_classifies_virtual_name():
    item = dev("x", BackendKind.OPENCL, DeviceKind.OTHER, "Virtual Desktop Adapter")
    assert item.is_virtual
    assert item.kind is DeviceKind.VIRTUAL


def test_virtual_helper_is_vendor_independent():
    assert is_virtual_device("GameViewer Render Device")
    assert is_virtual_device("Remote display", "PCI\\VEN_1234")
    assert not is_virtual_device("Generic discrete graphics")


def test_auto_prefers_discrete_over_integrated_across_backends():
    integrated = dev("i", BackendKind.CUDA, DeviceKind.INTEGRATED_GPU)
    discrete = dev("d", BackendKind.OPENCL, DeviceKind.DISCRETE_GPU)
    selected, audit = DeviceSelector().select(report=report(integrated, discrete))
    assert selected.device_id == "d"
    assert audit.reason.startswith("selected")


def test_auto_prefers_integrated_over_cpu():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    integrated = dev("i", BackendKind.DIRECTML, DeviceKind.INTEGRATED_GPU)
    assert DeviceSelector().select_device(report=report(cpu, integrated)).device_id == "i"


def test_auto_uses_cpu_fallback():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(report=report(cpu))
    assert selected == cpu
    assert audit.selected_backend is BackendKind.CPU


def test_auto_returns_none_when_report_has_no_devices():
    selected, audit = DeviceSelector().select(report=ProbeReport(()))
    assert selected is None
    assert audit.reason == "no usable backend"


def test_virtual_devices_are_excluded_by_default():
    virtual = dev("v", BackendKind.CUDA, DeviceKind.VIRTUAL, "GameViewer", virtual=True)
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(report=report(virtual, cpu))
    assert selected == cpu
    assert "v" in audit.rejected


def test_virtual_devices_can_be_allowed_explicitly():
    virtual = dev("v", BackendKind.OPENCL, DeviceKind.VIRTUAL, "Virtual Desktop", virtual=True)
    request = DeviceRequest(BackendKind.OPENCL, exclude_virtual=False)
    assert DeviceSelector().select_device(request, report(virtual)).device_id == "v"


def test_unavailable_device_is_rejected():
    bad = dev("bad", BackendKind.CUDA, DeviceKind.DISCRETE_GPU, available=False)
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(report=report(bad, cpu))
    assert selected == cpu
    assert "bad" in audit.rejected


def test_explicit_backend_wins_over_auto_policy():
    cuda = dev("cuda:0", BackendKind.CUDA, DeviceKind.DISCRETE_GPU)
    opencl = dev("ocl:0", BackendKind.OPENCL, DeviceKind.DISCRETE_GPU)
    request = DeviceRequest(BackendKind.OPENCL)
    selected, audit = DeviceSelector().select(request, report(cuda, opencl))
    assert selected == opencl
    assert audit.fallback_chain == ("opencl",)


def test_explicit_backend_falls_back_when_allowed():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    request = DeviceRequest(BackendKind.CUDA)
    selected, audit = DeviceSelector().select(request, report(cpu))
    assert selected == cpu
    assert audit.fallback_chain[0] == "cuda"
    assert "cpu" in audit.fallback_chain


def test_explicit_backend_can_disable_fallback():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    request = DeviceRequest(BackendKind.CUDA, allow_fallback=False)
    selected, audit = DeviceSelector().select(request, report(cpu))
    assert selected is None
    assert "cuda" in audit.fallback_chain


def test_explicit_device_id_wins():
    first = dev("0", BackendKind.CUDA, DeviceKind.DISCRETE_GPU)
    second = dev("1", BackendKind.CUDA, DeviceKind.DISCRETE_GPU)
    selected, audit = DeviceSelector().select(DeviceRequest("cuda", "1"), report(first, second))
    assert selected == second
    assert audit.reason == "explicit device selected"


def test_missing_explicit_device_falls_back():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(DeviceRequest("cuda", "missing"), report(cpu))
    assert selected == cpu
    assert "missing" in audit.rejected


def test_selection_audit_round_trips_as_json_data():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    _, audit = DeviceSelector().select(report=report(cpu))
    data = json.loads(audit.to_json())
    assert data["request"]["backend"] == "auto"
    assert data["selected"]["device_id"] == "cpu:0"


def test_probe_report_serialization_contains_health():
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    data = json.loads(report(cpu).to_json())
    assert data["health"][-1]["backend"] == "cpu"


def test_imported_optional_modules_are_not_required():
    probe = BackendProbe(module_loader=loader({}), platform_name="Linux")
    result = probe.probe()
    assert result.health_for(BackendKind.CPU).available
    assert result.health_for(BackendKind.CUDA).status in (BackendStatus.FAILED, BackendStatus.UNAVAILABLE)


def test_cuda_requires_runtime_and_is_available():
    torch = SimpleNamespace(version=SimpleNamespace(cuda="12.1"), cuda=SimpleNamespace(is_available=lambda: False))
    result = BackendProbe(module_loader=loader({"torch": torch}), platform_name="Linux").probe()
    health = result.health_for(BackendKind.CUDA)
    assert health.status is BackendStatus.UNAVAILABLE
    assert "false" in health.reason


def test_cuda_requires_compiled_runtime():
    torch = SimpleNamespace(version=SimpleNamespace(cuda=None), cuda=SimpleNamespace(is_available=lambda: True))
    health = BackendProbe(module_loader=loader({"torch": torch}), platform_name="Linux").probe().health_for(BackendKind.CUDA)
    assert health.status is BackendStatus.UNAVAILABLE


def test_cuda_enumerates_real_runtime_devices():
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda index: "Discrete Graphics")
    torch = SimpleNamespace(version=SimpleNamespace(cuda="12.1"), cuda=cuda)
    health = BackendProbe(module_loader=loader({"torch": torch}), platform_name="Linux").probe().health_for(BackendKind.CUDA)
    assert health.available and health.devices[0].name == "Discrete Graphics"


def test_directml_requires_actual_provider():
    ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    health = BackendProbe(module_loader=loader({"onnxruntime": ort}), platform_name="Linux").probe().health_for(BackendKind.DIRECTML)
    assert health.status is BackendStatus.UNAVAILABLE


def test_directml_reports_provider_when_available():
    ort = SimpleNamespace(get_available_providers=lambda: ["DmlExecutionProvider"])
    health = BackendProbe(module_loader=loader({"onnxruntime": ort}), platform_name="Linux").probe().health_for(BackendKind.DIRECTML)
    assert health.available and health.evidence["provider"] == "DmlExecutionProvider"


def test_opencl_enumerates_devices():
    raw = SimpleNamespace(type=4, name="OpenCL GPU", vendor="Generic", global_mem_size=4 * 1024 * 1024 * 1024)
    health = BackendProbe(module_loader=loader({"pyopencl": FakeOpenCL([raw])}), platform_name="Linux").probe().health_for(BackendKind.OPENCL)
    assert health.available and health.devices[0].memory_mb == 4096


def test_opencl_empty_is_unavailable():
    health = BackendProbe(module_loader=loader({"pyopencl": FakeOpenCL([])}), platform_name="Linux").probe().health_for(BackendKind.OPENCL)
    assert health.status is BackendStatus.UNAVAILABLE


def test_vulkan_requires_fact_enumeration():
    fake = SimpleNamespace(VK_API_VERSION_1_0=1)
    health = BackendProbe(module_loader=loader({"vulkan": fake}), platform_name="Linux").probe().health_for(BackendKind.VULKAN)
    assert health.status is BackendStatus.UNAVAILABLE


def test_vulkan_enumerates_physical_devices():
    fake = FakeVulkan(["Fact Vulkan GPU"])
    health = BackendProbe(module_loader=loader({"vulkan": fake}), platform_name="Linux").probe().health_for(BackendKind.VULKAN)
    assert health.available and health.devices[0].name == "Fact Vulkan GPU"


def test_vulkan_failure_is_isolated():
    fake = FakeVulkan([])
    fake.vkCreateInstance = Mock(side_effect=RuntimeError("no instance"))
    report_result = BackendProbe(module_loader=loader({"vulkan": fake}), platform_name="Linux").probe()
    assert report_result.health_for(BackendKind.VULKAN).status is BackendStatus.FAILED
    assert report_result.health_for(BackendKind.CPU).available


def test_wmi_is_optional_and_enriches_names():
    row = SimpleNamespace(Name="Generic Discrete", PNPDeviceID="PCI\\VEN_X", AdapterCompatibility="Generic", AdapterRAM=4 * 1024 * 1024 * 1024, DriverVersion="1", Status="OK", Description="Generic Discrete")
    wmi = SimpleNamespace(WMI=lambda: SimpleNamespace(Win32_VideoController=lambda: [row]))
    torch = SimpleNamespace(version=SimpleNamespace(cuda="12"), cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda i: "Generic Discrete"))
    result = BackendProbe(module_loader=loader({"wmi": wmi, "torch": torch}), platform_name="Windows").probe()
    assert result.system_devices[0]["vendor"] == "Generic"
    assert result.health_for(BackendKind.CUDA).devices[0].memory_mb == 4096


def test_wmi_failure_does_not_break_probe():
    result = BackendProbe(module_loader=loader({"wmi": RuntimeError("wmi unavailable")}), platform_name="Windows").probe()
    assert result.system_devices == ()
    assert result.health_for(BackendKind.CPU).available


# Visual-input and selection contract coverage.
def test_visual_defaults_are_1080p_full_color():
    config = BackendConfig()
    assert config.resolution == (1920, 1080)
    assert config.min_resolution == (1920, 1080)
    assert config.color_mode == "full_color"


def test_visual_resolution_must_not_fall_below_1080p_by_default():
    with pytest.raises(ValueError, match="preview or fast"):
        BackendConfig(width=1919, height=1080)
    with pytest.raises(ValueError, match="preview or fast"):
        BackendConfig(resolution=(1920, 1079))


def test_visual_preview_explicitly_allows_low_resolution():
    config = BackendConfig(resolution=(320, 240), mode="preview")
    assert config.resolution == (320, 240)
    assert config.preview and not config.fast


def test_visual_fast_explicitly_allows_low_resolution():
    config = BackendConfig(width=640, height=480, fast=True)
    assert config.resolution == (640, 480)
    assert config.fast and not config.preview


def test_visual_full_color_and_supported_pixel_formats():
    for pixel_format in ("BGRA", "RGB", "RGBA"):
        config = BackendConfig(color_mode="full_color", pixel_format=pixel_format)
        assert config.color_mode == "full_color"
        assert config.pixel_format == pixel_format


def test_visual_dimensions_reject_implicit_numeric_coercion():
    with pytest.raises(TypeError):
        BackendConfig(width=1920.0)
    with pytest.raises(TypeError):
        BackendConfig(resolution=("1920", 1080))


def test_backend_config_round_trips_strictly():
    original = BackendConfig("cuda", resolution=(1920, 1080), color_mode="full_color", pixel_format="RGBA", options={"enabled": True})
    restored = BackendConfig.from_json(original.to_json())
    assert restored.to_dict() == original.to_dict()


def test_backend_config_rejects_unknown_and_non_json_options():
    with pytest.raises(ValueError, match="unknown"):
        BackendConfig.from_dict({"unexpected": True})
    with pytest.raises(TypeError, match="serializable"):
        BackendConfig(options={"bad": object()})


def test_device_request_records_visual_contract_and_policy():
    request = DeviceRequest(resolution=(1920, 1080), color_mode="full_color", pixel_format="RGBA", fallback_policy="deny")
    data = request.to_dict()
    assert data["resolution"] == [1920, 1080]
    assert data["color_mode"] == "full_color"
    assert data["pixel_format"] == "RGBA"
    assert data["fallback_policy"] == "deny"
    assert not request.allow_fallback


def test_device_request_can_be_built_from_backend_config():
    config = BackendConfig(resolution=(320, 240), mode="preview", pixel_format="RGB")
    request = DeviceRequest.from_config(config)
    assert request.resolution == (320, 240)
    assert request.preview and request.pixel_format == "RGB"


def test_selection_audit_records_resolution_color_and_fallback_policy():
    request = DeviceRequest(resolution=(320, 240), mode="preview", color_mode="full_color", fallback_policy="deny")
    _, audit = DeviceSelector().select(request, report=report())
    data = audit.to_dict()
    assert data["resolution"] == [320, 240]
    assert data["color_mode"] == "full_color"
    assert data["fallback_policy"] == "deny"


def test_explicit_cpu_never_falls_back_to_gpu():
    gpu = dev("gpu", BackendKind.CUDA, DeviceKind.DISCRETE_GPU)
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected = DeviceSelector().select_device(DeviceRequest(BackendKind.CPU), report(gpu, cpu))
    assert selected == cpu


def test_auto_excludes_explicitly_unvalidated_gpu_and_uses_cpu():
    unvalidated = DeviceInfo("gpu", "GPU", BackendKind.CUDA, DeviceKind.DISCRETE_GPU, kernel_validated=False)
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(report=report(unvalidated, cpu))
    assert selected == cpu
    assert "gpu" not in audit.considered


def test_auto_accepts_kernel_validated_discrete_gpu_over_integrated():
    integrated = DeviceInfo("integrated", "Integrated", BackendKind.DIRECTML, DeviceKind.INTEGRATED_GPU, kernel_validated=True)
    discrete = DeviceInfo("discrete", "Discrete", BackendKind.CUDA, DeviceKind.DISCRETE_GPU, kernel_validated=True)
    selected = DeviceSelector().select_device(report=report(integrated, discrete))
    assert selected == discrete


def test_kernel_validator_marks_probe_device():
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda index: "Probe GPU")
    torch = SimpleNamespace(version=SimpleNamespace(cuda="12.1"), cuda=cuda)
    probe = BackendProbe(module_loader=loader({"torch": torch}), platform_name="Linux", kernel_validator=lambda backend, index, name: False)
    device = probe.probe().health_for(BackendKind.CUDA).devices[0]
    assert device.kernel_validated is False
    assert device.metadata["kernel_validated"] is False


def test_virtual_filtering_precedes_kernel_selection():
    virtual = DeviceInfo("v", "Virtual GPU", BackendKind.CUDA, DeviceKind.DISCRETE_GPU, is_virtual=True, kernel_validated=True)
    cpu = dev("cpu:0", BackendKind.CPU, DeviceKind.CPU)
    selected, audit = DeviceSelector().select(report=report(virtual, cpu))
    assert selected == cpu
    assert "v" in audit.rejected
