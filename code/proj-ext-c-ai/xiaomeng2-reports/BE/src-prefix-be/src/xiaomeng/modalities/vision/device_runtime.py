"""GPU-first, cross-machine device probing and backend selection contracts.

All integrations are optional and imported only while their probe runs. Probing is
best effort and fail-closed: an exception makes that backend unavailable without
preventing CPU fallback or module import.
"""

from __future__ import annotations

import importlib
import json
import math
import platform as _platform
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

try:
    from backend_config import (
        BACKEND_PRIORITY,
        DEFAULT_HEIGHT,
        DEFAULT_MIN_RESOLUTION,
        DEFAULT_WIDTH,
        BackendConfig,
        BackendKind,
        CapabilityTier,
        normalize_backend,
        normalize_visual_config,
    )
except ImportError:  # Allows package-style imports as well as directory imports.
    from .backend_config import (
        BACKEND_PRIORITY,
        DEFAULT_HEIGHT,
        DEFAULT_MIN_RESOLUTION,
        DEFAULT_WIDTH,
        BackendConfig,
        BackendKind,
        CapabilityTier,
        normalize_backend,
        normalize_visual_config,
    )


class DeviceKind(str, Enum):
    DISCRETE_GPU = "discrete_gpu"
    INTEGRATED_GPU = "integrated_gpu"
    CPU = "cpu"
    VIRTUAL = "virtual"
    OTHER = "other"


class BackendStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _asdict(value: Any) -> dict[str, Any]:
    return _json_value(asdict(value))


def _text(*values: Any) -> str:
    return " ".join(str(v or "") for v in values).strip()


def is_virtual_device(name: str = "", device_id: str = "", metadata: Mapping[str, Any] | None = None) -> bool:
    """Identify common virtual/remote display adapters without vendor assumptions."""

    haystack = _text(name, device_id, (metadata or {}).get("description"), (metadata or {}).get("pnp_id")).lower()
    patterns = (
        r"virtual desktop",
        r"gameviewer",
        r"game viewer",
        r"remote desktop",
        r"remote display",
        r"indirect display",
        r"microsoft basic render",
        r"basic display adapter",
        r"virtual display",
        r"virtual gpu",
        r"teamviewer",
        r"anydesk",
        r"parsec",
        r"spacedesk",
        r"remote framebuffer",
    )
    return any(re.search(pattern, haystack) for pattern in patterns)


@dataclass(frozen=True)
class DeviceInfo:
    # Defaults retain the visual backend's hint-style DeviceInfo(kind=...) form.
    device_id: str = ""
    name: str = ""
    backend: BackendKind | str | None = BackendKind.AUTO
    kind: DeviceKind | BackendKind | str = DeviceKind.OTHER
    vendor: str = ""
    memory_mb: Optional[int] = None
    index: Optional[int] = None
    is_available: bool = True
    is_virtual: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    kernel_validated: Optional[bool] = None
    available: Optional[bool] = None
    opencl_available: Optional[bool] = None
    platform: str = ""
    resolution: tuple[int, int] = (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    min_resolution: tuple[int, int] = DEFAULT_MIN_RESOLUTION
    allow_low_resolution: bool = False

    def __post_init__(self) -> None:
        # Legacy visual callers used kind as a backend hint. Preserve that
        # spelling while storing the canonical backend separately.
        hint = self.kind if isinstance(self.kind, BackendKind) else None
        if hint is None and isinstance(self.kind, str):
            try:
                hint = BackendKind.parse(self.kind)
            except ValueError:
                hint = None
        parsed_backend = BackendKind.parse(self.backend)
        if isinstance(self.kind, BackendKind) and hint is not None:
            parsed_backend = BackendKind.parse(hint)
        object.__setattr__(self, "backend", parsed_backend)
        if self.available is not None:
            if not isinstance(self.available, bool):
                raise TypeError("available must be a boolean or None")
            object.__setattr__(self, "is_available", self.available)
        else:
            object.__setattr__(self, "available", self.is_available)
        if self.opencl_available is not None and not isinstance(self.opencl_available, bool):
            raise TypeError("opencl_available must be a boolean or None")
        if self.kernel_validated is not None and not isinstance(self.kernel_validated, bool):
            raise TypeError("kernel_validated must be a boolean or None")
        if not isinstance(self.allow_low_resolution, bool):
            raise TypeError("allow_low_resolution must be a boolean")
        visual = normalize_visual_config(
            resolution=self.resolution,
            min_resolution=self.min_resolution,
            mode="preview" if self.allow_low_resolution else "quality",
        )
        object.__setattr__(self, "resolution", visual["resolution"])
        object.__setattr__(self, "min_resolution", visual["min_resolution"])
        # Explicit probe evidence can mark a device as kernel-validated while
        # keeping the legacy positional DeviceInfo constructor compatible.
        evidence = self.metadata.get("kernel_validated") if isinstance(self.metadata, Mapping) else None
        if evidence is not None:
            if not isinstance(evidence, bool):
                raise TypeError("metadata.kernel_validated must be a boolean")
            object.__setattr__(self, "kernel_validated", evidence)
        if hint is BackendKind.AUTO:
            raw_kind = DeviceKind.OTHER
        elif hint is BackendKind.CPU:
            raw_kind = DeviceKind.CPU
        elif hint is not None:
            raw_kind = DeviceKind.DISCRETE_GPU
        else:
            raw_kind = self.kind
        if isinstance(raw_kind, str) and raw_kind.lower() in ("auto", "none"):
            raw_kind = DeviceKind.OTHER
        object.__setattr__(self, "kind", DeviceKind(raw_kind))
        virtual = self.is_virtual or self.kind == DeviceKind.VIRTUAL or is_virtual_device(self.name, self.device_id, self.metadata)
        object.__setattr__(self, "is_virtual", virtual)
        if virtual and self.kind != DeviceKind.VIRTUAL:
            object.__setattr__(self, "kind", DeviceKind.VIRTUAL)

    @property
    def is_gpu(self) -> bool:
        return self.kind in (DeviceKind.DISCRETE_GPU, DeviceKind.INTEGRATED_GPU)

    def to_dict(self) -> dict[str, Any]:
        return _asdict(self)


@dataclass(frozen=True)
class BackendHealth:
    backend: BackendKind | str
    status: BackendStatus | str
    devices: tuple[DeviceInfo, ...] = ()
    reason: str = ""
    error: Optional[str] = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    healthy: bool = True
    selected: bool = False
    probe_attempted: bool = False
    probe_succeeded: bool = False
    gabor_fallback_cpu: bool = False
    fallback_reason: Optional[str] = None
    performance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", BackendKind.parse(self.backend))
        object.__setattr__(self, "status", BackendStatus(self.status))
        object.__setattr__(self, "devices", tuple(self.devices))
        if not isinstance(self.healthy, bool):
            raise TypeError("healthy must be a boolean")
        if self.healthy and self.status != BackendStatus.AVAILABLE:
            object.__setattr__(self, "healthy", False)
        for name in ("selected", "probe_attempted", "probe_succeeded", "gabor_fallback_cpu"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if not isinstance(self.performance, Mapping):
            raise TypeError("performance must be a mapping")

    @property
    def kind(self) -> Optional[BackendKind]:
        """Visual-backend compatibility alias for the canonical backend."""
        return self.backend

    @property
    def available(self) -> bool:
        return self.status == BackendStatus.AVAILABLE

    @property
    def is_available(self) -> bool:
        return self.available

    def to_dict(self) -> dict[str, Any]:
        result = _asdict(self)
        # Keep the visual backend's historical audit key while exposing the
        # canonical ``backend`` field used by device selection.
        result["kind"] = result.get("backend")
        return result


@dataclass(frozen=True)
class DeviceRequest:
    backend: BackendKind | str | None = "auto"
    device_id: Optional[str] = None
    allow_fallback: bool = True
    exclude_virtual: bool = True
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    min_resolution: tuple[int, int] = DEFAULT_MIN_RESOLUTION
    color_mode: str = "full_color"
    pixel_format: str = "BGRA"
    resolution: Optional[tuple[int, int]] = None
    preview: bool = False
    fast: bool = False
    mode: str = "quality"
    fallback_policy: Optional[str] = None

    def __post_init__(self) -> None:
        raw = None if self.backend is None or str(self.backend).lower() == "auto" else self.backend
        object.__setattr__(self, "backend", normalize_backend(raw))
        if not isinstance(self.allow_fallback, bool) or not isinstance(self.exclude_virtual, bool):
            raise TypeError("allow_fallback and exclude_virtual must be booleans")
        visual = normalize_visual_config(
            width=self.width, height=self.height, min_resolution=self.min_resolution,
            color_mode=self.color_mode, pixel_format=self.pixel_format,
            resolution=self.resolution, preview=self.preview, fast=self.fast, mode=self.mode,
        )
        for key, value in visual.items():
            object.__setattr__(self, key, value)
        policy = self.fallback_policy
        if policy is None:
            policy = "allow" if self.allow_fallback else "deny"
        else:
            if not isinstance(policy, str):
                raise TypeError("fallback_policy must be a string")
            policy = policy.strip().lower().replace("-", "_")
            aliases = {"allowed": "allow", "enabled": "allow", "strict": "deny", "disabled": "deny"}
            policy = aliases.get(policy, policy)
            if policy not in ("allow", "deny"):
                raise ValueError("fallback_policy must be 'allow' or 'deny'")
        object.__setattr__(self, "fallback_policy", policy)
        object.__setattr__(self, "allow_fallback", policy == "allow")

    @property
    def is_auto(self) -> bool:
        return self.backend is None

    def to_dict(self) -> dict[str, Any]:
        result = _asdict(self)
        result["backend"] = self.backend.value if self.backend else "auto"
        result["resolution"] = list(self.resolution)
        result["min_resolution"] = list(self.min_resolution)
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DeviceRequest":
        if not isinstance(value, Mapping):
            raise TypeError("device request must be a mapping")
        allowed = {
            "backend", "device_id", "allow_fallback", "exclude_virtual", "width", "height",
            "min_resolution", "color_mode", "pixel_format", "resolution", "preview", "fast",
            "mode", "fallback_policy",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown device request fields: {sorted(unknown)}")
        return cls(**dict(value))

    @classmethod
    def from_config(cls, value: BackendConfig | Mapping[str, Any]) -> "DeviceRequest":
        if isinstance(value, BackendConfig):
            raw = value.to_dict()
            raw.pop("options", None)
            return cls.from_dict(raw)
        return cls.from_dict(value)

    def to_json(self) -> str:
        return json.dumps(_json_value(self.to_dict()), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "DeviceRequest":
        if not isinstance(value, str):
            raise TypeError("device request JSON must be a string")
        decoded = json.loads(value)
        return cls.from_dict(decoded)


@dataclass(frozen=True)
class SelectionAudit:
    request: DeviceRequest
    selected: Optional[DeviceInfo]
    fallback_chain: tuple[str, ...] = ()
    considered: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()
    reason: str = ""
    resolution: tuple[int, int] = (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    color_mode: str = "full_color"
    pixel_format: str = "BGRA"
    fallback_policy: str = "allow"

    def __post_init__(self) -> None:
        request = self.request
        visual = normalize_visual_config(
            width=request.width, height=request.height, min_resolution=request.min_resolution,
            color_mode=request.color_mode, pixel_format=request.pixel_format,
            resolution=request.resolution, preview=request.preview, fast=request.fast, mode=request.mode,
        )
        object.__setattr__(self, "resolution", visual["resolution"])
        object.__setattr__(self, "color_mode", visual["color_mode"])
        object.__setattr__(self, "pixel_format", visual["pixel_format"])
        object.__setattr__(self, "fallback_policy", request.fallback_policy)

    @property
    def selected_backend(self) -> Optional[BackendKind]:
        return self.selected.backend if self.selected else None

    @property
    def selected_device_id(self) -> Optional[str]:
        return self.selected.device_id if self.selected else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request.to_dict(),
            "selected": self.selected.to_dict() if self.selected else None,
            "fallback_chain": list(self.fallback_chain),
            "considered": list(self.considered),
            "rejected": list(self.rejected),
            "reason": self.reason,
            "resolution": list(self.resolution),
            "color_mode": self.color_mode,
            "pixel_format": self.pixel_format,
            "fallback_policy": self.fallback_policy,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class ProbeReport:
    health: tuple[BackendHealth, ...]
    system_devices: tuple[Mapping[str, Any], ...] = ()
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        # AUTO is a request sentinel, never a concrete probed backend.
        object.__setattr__(self, "health", tuple(item for item in self.health if item.backend is not BackendKind.AUTO and item.backend is not None))

    @property
    def backends(self) -> tuple[BackendHealth, ...]:
        return self.health

    @property
    def devices(self) -> tuple[DeviceInfo, ...]:
        return tuple(device for item in self.health for device in item.devices)

    def health_for(self, backend: BackendKind | str) -> BackendHealth:
        wanted = BackendKind.parse(backend)
        for item in self.health:
            if item.backend == wanted:
                return item
        return BackendHealth(wanted or BackendKind.CPU, BackendStatus.UNAVAILABLE, reason="not probed")

    def to_dict(self) -> dict[str, Any]:
        return _asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


class BackendProbe:
    """Best-effort probe for every supported backend."""

    def __init__(
        self,
        *,
        enable_wmi: bool = True,
        module_loader: Callable[[str], Any] | None = None,
        platform_name: str | None = None,
        kernel_validator: Callable[[BackendKind, int, str], bool] | None = None,
    ) -> None:
        self.enable_wmi = enable_wmi
        self._load = module_loader or importlib.import_module
        self.platform_name = platform_name or _platform.system()
        self.kernel_validator = kernel_validator

    def probe(self) -> ProbeReport:
        system_devices: tuple[Mapping[str, Any], ...] = ()
        if self.enable_wmi and self.platform_name.lower() == "windows":
            system_devices = self._probe_wmi()
        checks = (
            (BackendKind.CUDA, self._probe_cuda),
            (BackendKind.DIRECTML, self._probe_directml),
            (BackendKind.OPENCL, self._probe_opencl),
            (BackendKind.VULKAN, self._probe_vulkan),
            (BackendKind.CPU, self._probe_cpu),
        )
        health: list[BackendHealth] = []
        for backend, check in checks:
            try:
                item = check(system_devices)
            except Exception as exc:
                item = BackendHealth(backend, BackendStatus.FAILED, reason="probe failed", error=f"{type(exc).__name__}: {exc}")
            health.append(item)
        return ProbeReport(tuple(health), system_devices)

    def _probe_wmi(self) -> tuple[Mapping[str, Any], ...]:
        records: list[Mapping[str, Any]] = []
        try:
            module = self._load("wmi")
            query = module.WMI()
            rows = query.query("SELECT * FROM Win32_VideoController") if hasattr(query, "query") else query.Win32_VideoController()
            for row in rows:
                records.append({
                    "name": _text(getattr(row, "Name", "")),
                    "device_id": _text(getattr(row, "PNPDeviceID", "")),
                    "vendor": _text(getattr(row, "AdapterCompatibility", "")),
                    "memory_mb": _memory_mb(getattr(row, "AdapterRAM", None)),
                    "driver_version": _text(getattr(row, "DriverVersion", "")),
                    "status": _text(getattr(row, "Status", "")),
                    "description": _text(getattr(row, "Description", "")),
                })
        except Exception:
            # WMI is advisory only; the backend probes remain authoritative.
            return ()
        return tuple(records)

    def _probe_cuda(self, system_devices: Sequence[Mapping[str, Any]]) -> BackendHealth:
        try:
            torch = self._load("torch")
            cuda = torch.cuda
            compiled = bool(getattr(getattr(torch, "version", None), "cuda", None))
            runtime_ok = bool(cuda.is_available())
            if not compiled or not runtime_ok:
                reason = "CUDA runtime unavailable" if not compiled else "torch.cuda.is_available() is false"
                return BackendHealth(BackendKind.CUDA, BackendStatus.UNAVAILABLE, reason=reason, evidence={"compiled": compiled, "runtime": runtime_ok})
            count = int(cuda.device_count())
            devices = []
            for index in range(count):
                name = _text(cuda.get_device_name(index)) or f"CUDA device {index}"
                devices.append(self._make_device(BackendKind.CUDA, str(index), name, index, system_devices))
            if not devices:
                return BackendHealth(BackendKind.CUDA, BackendStatus.UNAVAILABLE, reason="CUDA runtime reported no devices")
            return BackendHealth(BackendKind.CUDA, BackendStatus.AVAILABLE, tuple(devices), evidence={"compiled": compiled, "runtime": runtime_ok})
        except Exception as exc:
            return BackendHealth(BackendKind.CUDA, BackendStatus.FAILED, reason="CUDA probe failed", error=f"{type(exc).__name__}: {exc}")

    def _probe_directml(self, system_devices: Sequence[Mapping[str, Any]]) -> BackendHealth:
        try:
            ort = self._load("onnxruntime")
            providers = tuple(ort.get_available_providers())
            def _provider_key(value: Any) -> str:
                return re.sub(r"[^a-z0-9]", "", str(value).lower())

            dml = next((p for p in providers if _provider_key(p) in ("dmlexecutionprovider", "directmlexecutionprovider", "directml")), None)
            if not dml:
                return BackendHealth(BackendKind.DIRECTML, BackendStatus.UNAVAILABLE, reason="DirectML provider is not available", evidence={"providers": list(providers)})
            device = self._make_device(BackendKind.DIRECTML, "directml:0", "DirectML device", 0, system_devices)
            return BackendHealth(BackendKind.DIRECTML, BackendStatus.AVAILABLE, (device,), evidence={"provider": dml, "providers": list(providers)})
        except Exception as exc:
            return BackendHealth(BackendKind.DIRECTML, BackendStatus.FAILED, reason="DirectML probe failed", error=f"{type(exc).__name__}: {exc}")

    def _probe_opencl(self, system_devices: Sequence[Mapping[str, Any]]) -> BackendHealth:
        try:
            cl = self._load("pyopencl")
            devices: list[DeviceInfo] = []
            total_index = 0
            for platform in cl.get_platforms():
                for raw in platform.get_devices():
                    dtype = getattr(raw, "type", 0)
                    gpu_type = getattr(getattr(cl, "device_type", None), "GPU", 4)
                    cpu_type = getattr(getattr(cl, "device_type", None), "CPU", 2)
                    name = _text(getattr(raw, "name", "")) or f"OpenCL device {total_index}"
                    kind = _classify_gpu(name, {
                        "vendor": _text(getattr(raw, "vendor", "")),
                        "name": name,
                        "memory_mb": _memory_mb(getattr(raw, "global_mem_size", None)),
                    }) if dtype & gpu_type else (DeviceKind.CPU if dtype & cpu_type else DeviceKind.OTHER)
                    device_id = _text(getattr(raw, "uuid", "")) or f"opencl:{total_index}"
                    metadata = {"platform": _text(getattr(platform, "name", ""))}
                    validated: Optional[bool] = None
                    if kind in (DeviceKind.DISCRETE_GPU, DeviceKind.INTEGRATED_GPU):
                        if self.kernel_validator is not None:
                            try:
                                validated = bool(self.kernel_validator(BackendKind.OPENCL, total_index, name))
                            except Exception:
                                validated = False
                        else:
                            validated = self._validate_opencl_device(cl, platform, raw)
                        metadata["kernel_validated"] = validated
                    devices.append(DeviceInfo(
                        device_id, name, BackendKind.OPENCL, kind,
                        _text(getattr(raw, "vendor", "")),
                        _memory_mb(getattr(raw, "global_mem_size", None)),
                        total_index, True, False, metadata, validated,
                    ))
                    total_index += 1
            if not devices:
                return BackendHealth(BackendKind.OPENCL, BackendStatus.UNAVAILABLE, reason="OpenCL enumerated no devices")
            validated_gpu = [d for d in devices if d.is_gpu and d.kernel_validated is True]
            unknown_gpu = [d for d in devices if d.is_gpu and d.kernel_validated is None]
            if not validated_gpu and not unknown_gpu and any(d.is_gpu for d in devices):
                return BackendHealth(BackendKind.OPENCL, BackendStatus.UNAVAILABLE, tuple(devices), reason="OpenCL devices failed kernel validation")
            return BackendHealth(BackendKind.OPENCL, BackendStatus.AVAILABLE, tuple(devices), evidence={
                "kernel_validated_devices": len(validated_gpu),
                "kernel_unknown_devices": len(unknown_gpu),
            })
        except Exception as exc:
            return BackendHealth(BackendKind.OPENCL, BackendStatus.FAILED, reason="OpenCL probe failed", error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _validate_opencl_device(cl: Any, platform: Any, device: Any) -> Optional[bool]:
        """Run a tiny kernel on this exact device; None means an incomplete test double."""
        required = ("Context", "CommandQueue", "Program", "Buffer", "enqueue_copy", "mem_flags")
        if any(not hasattr(cl, name) for name in required):
            return None
        program_source = "__kernel void probe(__global const float *src, __global float *dst) { int i=get_global_id(0); dst[i]=src[i]; }"
        try:
            try:
                from xiaomeng.modalities.vision.opencl_utils import build_opencl_program
            except ImportError:
                from .opencl_utils import build_opencl_program
            context = cl.Context(devices=[device])
            queue = cl.CommandQueue(context)
            program = build_opencl_program(cl.Program(context, program_source))
            source = __import__("numpy").asarray([0.0, 1.0], dtype="float32")
            flags = cl.mem_flags
            src = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=source)
            dst = cl.Buffer(context, flags.WRITE_ONLY, source.nbytes)
            event = program.probe(queue, source.shape, None, src, dst)
            if hasattr(event, "wait"):
                event.wait()
            result = __import__("numpy").empty_like(source)
            copy_event = cl.enqueue_copy(queue, result, dst)
            if hasattr(copy_event, "wait"):
                copy_event.wait()
            return bool(__import__("numpy").array_equal(result, source))
        except Exception:
            return False

    def _probe_vulkan(self, system_devices: Sequence[Mapping[str, Any]]) -> BackendHealth:
        try:
            vk = self._load("vulkan")
            app = getattr(vk, "VkApplicationInfo", None)
            create = getattr(vk, "VkInstanceCreateInfo", None)
            if app is None or create is None:
                return BackendHealth(BackendKind.VULKAN, BackendStatus.UNAVAILABLE, reason="Vulkan bindings lack instance enumeration")
            info = app(pApplicationName="device-runtime", applicationVersion=1, pEngineName="device-runtime", engineVersion=1, apiVersion=getattr(vk, "VK_API_VERSION_1_0", 1))
            instance = vk.vkCreateInstance(create(pApplicationInfo=info), None)
            physical = tuple(vk.vkEnumeratePhysicalDevices(instance))
            devices = []
            for index, raw in enumerate(physical):
                props = vk.vkGetPhysicalDeviceProperties(raw)
                name = _text(getattr(props, "deviceName", "")) or f"Vulkan device {index}"
                devices.append(self._make_device(BackendKind.VULKAN, f"vulkan:{index}", name, index, system_devices))
            if not devices:
                return BackendHealth(BackendKind.VULKAN, BackendStatus.UNAVAILABLE, reason="Vulkan enumerated no physical devices")
            return BackendHealth(BackendKind.VULKAN, BackendStatus.AVAILABLE, tuple(devices), evidence={"physical_devices": len(devices)})
        except Exception as exc:
            return BackendHealth(BackendKind.VULKAN, BackendStatus.FAILED, reason="Vulkan fact probe failed", error=f"{type(exc).__name__}: {exc}")

    def _probe_cpu(self, system_devices: Sequence[Mapping[str, Any]]) -> BackendHealth:
        return BackendHealth(BackendKind.CPU, BackendStatus.AVAILABLE, (DeviceInfo("cpu:0", "CPU", BackendKind.CPU, DeviceKind.CPU),), reason="CPU fallback")

    def _make_device(self, backend: BackendKind, device_id: str, name: str, index: int, system_devices: Sequence[Mapping[str, Any]]) -> DeviceInfo:
        matched = next((item for item in system_devices if _text(item.get("name")).lower() in name.lower() or name.lower() in _text(item.get("name")).lower()), {})
        kind = _classify_gpu(name, matched)
        metadata = dict(matched)
        validated = True
        if kind in (DeviceKind.DISCRETE_GPU, DeviceKind.INTEGRATED_GPU):
            if self.kernel_validator is not None:
                try:
                    validated = bool(self.kernel_validator(backend, index, name))
                except Exception:
                    validated = False
            metadata["kernel_validated"] = validated
        return DeviceInfo(device_id, name, backend, kind, _text(matched.get("vendor")), matched.get("memory_mb"), index, True, False, metadata, validated)


def _memory_mb(value: Any) -> Optional[int]:
    try:
        return int(int(value) / (1024 * 1024)) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _classify_gpu(name: str, record: Mapping[str, Any]) -> DeviceKind:
    text = _text(name, record.get("description"), record.get("name")).lower()
    if is_virtual_device(name, _text(record.get("device_id")), record):
        return DeviceKind.VIRTUAL
    # Integrated/discrete classification uses topology hints, not vendor names.
    if any(token in text for token in (
        "integrated", "uma", "shared", "onboard", "uhd graphics",
        "hd graphics", "iris graphics", "intel(r) uhd", "intel uhd",
    )):
        return DeviceKind.INTEGRATED_GPU
    memory = record.get("memory_mb")
    if isinstance(memory, (int, float)) and memory < 2048:
        return DeviceKind.INTEGRATED_GPU
    return DeviceKind.DISCRETE_GPU


class DeviceSelector:
    """Select a healthy device, preferring discrete GPU, then integrated GPU, CPU."""

    def __init__(self, probe: BackendProbe | None = None, *, default_request: DeviceRequest | None = None) -> None:
        self.probe = probe or BackendProbe()
        self.default_request = default_request or DeviceRequest()

    def select(self, request: DeviceRequest | None = None, report: ProbeReport | None = None) -> tuple[Optional[DeviceInfo], SelectionAudit]:
        request = request or self.default_request
        report = report or self.probe.probe()
        healthy_backends = {item.backend for item in report.health if item.available}
        candidates = [
            device for device in report.devices
            if device.backend in healthy_backends and device.is_available
            and (not request.exclude_virtual or not device.is_virtual)
        ]
        rejected = [device.device_id for device in report.devices if device not in candidates]
        considered: list[str] = []
        chain: list[str] = []
        if request.backend is not None:
            chain.append(request.backend.value)

        def usable(pool: Iterable[DeviceInfo]) -> list[DeviceInfo]:
            result = list(pool)
            # None is the legacy/manual-device state and remains compatible;
            # explicit False is authoritative evidence that kernel validation failed.
            # An explicitly failed GPU probe is never a usable visual device;
            # unknown (legacy/manual) evidence remains compatible but is not
            # presented as verified evidence in the audit.
            result = [d for d in result if not d.is_gpu or d.kernel_validated is not False]
            return result

        if request.device_id:
            exact = usable(d for d in candidates if d.device_id == request.device_id and (request.backend is None or d.backend == request.backend))
            considered.extend(d.device_id for d in exact)
            if exact:
                selected = self._best(exact)
                return selected, SelectionAudit(request, selected, tuple(chain), tuple(considered), tuple(rejected), "explicit device selected")
            rejected.append(request.device_id)
            if not request.allow_fallback:
                return None, SelectionAudit(request, None, tuple(chain), tuple(considered), tuple(rejected), "explicit device unavailable and fallback disabled")

        if request.backend is not None:
            # An explicit backend is authoritative. Fallback can move to another
            # backend, except an explicit CPU request must remain CPU-only.
            ordered_backends = (request.backend,) if request.backend is BackendKind.CPU else (
                (request.backend,) + tuple(item for item in BACKEND_PRIORITY if item != request.backend)
                if request.allow_fallback else (request.backend,)
            )
            for backend in ordered_backends:
                pool = usable(d for d in candidates if d.backend == backend)
                considered.extend(d.device_id for d in pool)
                if pool:
                    selected = self._best(pool)
                    if backend != request.backend:
                        chain.append(backend.value)
                    return selected, SelectionAudit(request, selected, tuple(chain), tuple(considered), tuple(rejected), "selected by GPU-first fallback policy")
                if backend != request.backend:
                    chain.append(backend.value)
            reason = "explicit backend unavailable and fallback disabled" if not request.allow_fallback else "no usable backend"
            return None, SelectionAudit(request, None, tuple(chain), tuple(considered), tuple(rejected), reason)

        # Auto mode uses validated discrete GPU > validated integrated GPU > CPU.
        candidates = usable(candidates)
        considered.extend(d.device_id for d in candidates)
        if candidates:
            selected = self._best(candidates)
            return selected, SelectionAudit(request, selected, tuple(chain), tuple(considered), tuple(rejected), "selected by GPU-first fallback policy")
        return None, SelectionAudit(request, None, tuple(chain), tuple(considered), tuple(rejected), "no usable backend")

    def select_device(self, request: DeviceRequest | None = None, report: ProbeReport | None = None) -> Optional[DeviceInfo]:
        return self.select(request, report)[0]

    @staticmethod
    def _best(devices: Iterable[DeviceInfo]) -> DeviceInfo:
        backend_rank = {backend: index for index, backend in enumerate(BACKEND_PRIORITY)}
        kind_rank = {DeviceKind.DISCRETE_GPU: 0, DeviceKind.INTEGRATED_GPU: 1, DeviceKind.CPU: 2, DeviceKind.OTHER: 3, DeviceKind.VIRTUAL: 4}
        return sorted(devices, key=lambda d: (kind_rank.get(d.kind, 3), backend_rank.get(d.backend, 99), d.index if d.index is not None else 999, d.device_id))[0]


# ---------------------------------------------------------------------------
# Runtime substrate capability probe (design doc §2.1: subject / substrate split)
#
# This probe measures what accelerated substrates actually work on *this*
# machine, on the real vision workload, and reports one subject-neutral tier.
# Selection is by measurement only: no vendor string, no device name, and no
# device-type constant decides which substrate runs.  Every failure degrades to
# the CPU substrate instead of raising into the perception hot path, and no
# synthetic timing is ever invented.
# ---------------------------------------------------------------------------

#: Neutral substrate kinds. These are the only substrate words the subject or
#: its organs may read; device/vendor identity lives in ``SubstrateBenchmark.label``
#: and in operator diagnostics only.
SUBSTRATE_CPU = "cpu"
SUBSTRATE_ACCELERATED = "accelerated"

#: Minimum measured speedup at the working resolution to call a substrate
#: clearly beneficial. Below 1.0 the CPU substrate wins outright.
DEFAULT_ACCELERATED_SPEEDUP = 1.25

#: A single timed sample is rejected as noise when it dwarfs the median.
DEFAULT_NOISE_RATIO = 4.0

#: Benchmark geometries in (height, width). Kept small on purpose: the CPU
#: substrate is super-linear, so a few small points already locate the
#: crossover, and the probe must not stall the first frame.
DEFAULT_PROBE_SIZES: tuple[tuple[int, int], ...] = (
    (64, 64), (108, 192), (180, 320), (270, 480),
)


@dataclass(frozen=True)
class SubstrateBenchmark:
    """Operator-facing measurement record for one substrate candidate.

    ``label`` is deliberately allowed to carry a device name because this record
    is diagnostics, not subject state. ``kind`` is always neutral.
    """

    kind: str
    label: str = ""
    usable: bool = False
    reason: str = ""
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    per_pixel_us: Optional[float] = None
    fixed_ms: Optional[float] = None
    compute_units: Optional[int] = None
    fit_a: Optional[float] = None
    fit_exponent: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str):
            raise TypeError("substrate kind must be a string")
        object.__setattr__(self, "kind", self.kind.strip().lower() or SUBSTRATE_CPU)
        object.__setattr__(self, "timings_ms", dict(self.timings_ms))

    @property
    def neutral(self) -> bool:
        """True when this record carries no device or vendor identity."""
        return self.label == ""

    def predict_ms(self, pixel_count: int) -> Optional[float]:
        """Predict analysis cost at a size outside the measured set."""
        if self.fit_a is None or self.fit_exponent is None:
            return None
        try:
            count = float(pixel_count)
        except (TypeError, ValueError):
            return None
        if count <= 0.0:
            return None
        return float(self.fit_a) * (count ** float(self.fit_exponent))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "usable": bool(self.usable),
            "reason": self.reason,
            "timings_ms": dict(self.timings_ms),
            "per_pixel_us": self.per_pixel_us,
            "fixed_ms": self.fixed_ms,
            "compute_units": self.compute_units,
            "fit_exponent": self.fit_exponent,
        }


@dataclass(frozen=True)
class ComputeCapability:
    """Subject-facing substrate capability.

    The subject reads ``tier`` and ``reason`` only. ``reason`` is built from
    measurements and is device-neutral by construction; ``substrate`` is a
    neutral kind. Device detail is reachable exclusively through
    ``diagnostics()`` / ``to_operator_dict()``, which operators and event
    records may read and the subject must not.
    """

    tier: CapabilityTier | str = CapabilityTier.CPU_ONLY
    substrate: str = SUBSTRATE_CPU
    reason: str = "capability probe has not measured a substrate yet"
    crossover_pixels: Optional[int] = None
    speedup: Optional[float] = None
    working_resolution: Optional[tuple[int, int]] = None
    benchmarks: tuple[SubstrateBenchmark, ...] = ()
    probe_succeeded: bool = False
    probe_error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tier", CapabilityTier.parse(self.tier))
        kind = str(self.substrate or SUBSTRATE_CPU).strip().lower()
        object.__setattr__(self, "substrate", kind if kind in (SUBSTRATE_CPU, SUBSTRATE_ACCELERATED) else SUBSTRATE_CPU)
        object.__setattr__(self, "benchmarks", tuple(self.benchmarks))
        if self.working_resolution is not None:
            object.__setattr__(self, "working_resolution", (int(self.working_resolution[0]), int(self.working_resolution[1])))

    @property
    def label(self) -> str:
        return self.tier.label

    @property
    def accelerated(self) -> bool:
        return self.tier.accelerated

    @property
    def min_accelerated_pixels(self) -> Optional[int]:
        """Measured frame size from which the accelerated substrate pays off."""
        return self.crossover_pixels

    def prefers_accelerated(self, pixel_count: int) -> bool:
        """Route by measurement: no measured crossover means CPU stays."""
        if self.crossover_pixels is None:
            return False
        try:
            count = int(pixel_count)
        except (TypeError, ValueError):
            return False
        return count >= int(self.crossover_pixels)

    def to_subject_dict(self) -> dict[str, Any]:
        """Device-neutral view; safe for subject state and observations."""
        return {
            "tier": self.tier.value,
            "label": self.tier.label,
            "reason": self.reason,
            "accelerated": self.accelerated,
        }

    def diagnostics(self) -> tuple[SubstrateBenchmark, ...]:
        """Operator-facing measurement detail; may name devices."""
        return self.benchmarks

    def to_operator_dict(self) -> dict[str, Any]:
        return {
            **self.to_subject_dict(),
            "substrate": self.substrate,
            "crossover_pixels": self.crossover_pixels,
            "speedup": self.speedup,
            "working_resolution": None if self.working_resolution is None else list(self.working_resolution),
            "benchmarks": [item.to_dict() for item in self.benchmarks],
            "probe_succeeded": bool(self.probe_succeeded),
            "probe_error": self.probe_error,
            "timestamp": self.timestamp,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_operator_dict()

    def to_json(self) -> str:
        return json.dumps(_json_value(self.to_operator_dict()), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class _Timing:
    minimum_ms: Optional[float]
    median_ms: Optional[float]
    samples_ms: tuple[float, ...] = ()


class _CpuSubstrate:
    """CPU substrate adapter: the project's own CPU Gabor analysis."""

    kind = SUBSTRATE_CPU

    def __init__(self, compute: Callable[[Any], Any]) -> None:
        self._compute = compute

    def orientation_energy(self, gray: Any) -> Any:
        return self._compute(gray)


# The probe measures the learner's CPU path, so the learner's global GPU
# accelerator is disabled for the duration of the CPU measurement. It is
# restored unconditionally, and the lock keeps a concurrent frame from seeing
# the temporary downgrade.
_LEARNER_CPU_LOCK = threading.Lock()


def _default_substrate_factories() -> list[Callable[[], Iterable[Any]]]:
    return [_cpu_substrate_candidates, _opencl_substrate_candidates]


def _cpu_substrate_candidates() -> Iterable[Any]:
    """Yield the CPU substrate; it never requires an accelerator."""
    def compute(gray: Any) -> Any:
        try:
            from . import learner as _learner
        except ImportError:  # Direct-module import path.
            import learner as _learner  # type: ignore
        return _learner._gabor_orientation_energy(gray)[0]

    yield _CpuSubstrate(compute)


def _opencl_substrate_candidates() -> Iterable[Any]:
    """Yield one candidate per OpenCL device that can build the real program."""
    try:
        from .gpu_gabor import GpuGaborAccelerator
    except ImportError:
        try:
            from xiaomeng.modalities.vision.gpu_gabor import GpuGaborAccelerator  # type: ignore
        except Exception:
            return
    except Exception:
        return
    try:
        import pyopencl as _cl
        devices = [device for platform in _cl.get_platforms() for device in platform.get_devices()]
    except Exception:
        return
    if not devices:
        return
    for index, device in enumerate(devices):
        try:
            accelerator = GpuGaborAccelerator(cl_module=_cl, device=device)
        except Exception:
            continue
        yield _AcceleratorSubstrate(accelerator, label=str(getattr(device, "name", "")) or f"device:{index}")


class _AcceleratorSubstrate:
    """Accelerated substrate adapter around the package's own GPU Gabor."""

    kind = SUBSTRATE_ACCELERATED

    def __init__(self, accelerator: Any, *, label: str = "") -> None:
        self.accelerator = accelerator
        self.label = label

    def orientation_energy(self, gray: Any) -> Any:
        return self.accelerator.orientation_energy(gray)

    @property
    def compute_units(self) -> Optional[int]:
        try:
            return int(getattr(self.accelerator, "device_compute_units"))
        except (TypeError, ValueError, AttributeError):
            return None


def _power_law_fit(timings: Mapping[int, _Timing]) -> tuple[Optional[float], Optional[float]]:
    """Least-squares fit of ``ms = a * pixels ** exponent`` in log space.

    The CPU substrate is super-linear in pixels (measured exponent ~0.9 here)
    while the accelerated substrate is closer to linear, so a linear fit would
    misplace the crossover badly. A power law reproduces both.
    """
    points = [
        (float(pixels), float(timing.minimum_ms))
        for pixels, timing in timings.items()
        if timing.minimum_ms is not None and float(timing.minimum_ms) > 0.0 and float(pixels) > 0.0
    ]
    if len(points) < 2:
        return None, None
    xs = [math.log(point[0]) for point in points]
    ys = [math.log(point[1]) for point in points]
    count = len(points)
    sum_x = sum(xs)
    sum_y = sum(ys)
    sum_xx = sum(value * value for value in xs)
    sum_xy = sum(x * y for x, y in zip(xs, ys))
    denominator = count * sum_xx - sum_x * sum_x
    if abs(denominator) < 1e-12:
        return None, None
    exponent = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - exponent * sum_x) / count
    return math.exp(intercept), exponent


def _crossover_pixels(cpu_benchmark: SubstrateBenchmark,
                      accelerated_benchmark: SubstrateBenchmark,
                      measured: Mapping[int, tuple[Optional[float], Optional[float]]]) -> Optional[int]:
    """Smallest measured size from which the accelerated substrate wins.

    The fitted curves decide where the crossover lies; the answer is then
    anchored to a size that was actually measured, so routing never uses a
    number that was not backed by a real timing.
    """
    cpu_a, cpu_exponent = cpu_benchmark.fit_a, cpu_benchmark.fit_exponent
    acc_a, acc_exponent = accelerated_benchmark.fit_a, accelerated_benchmark.fit_exponent
    if cpu_a is None or cpu_exponent is None or acc_a is None or acc_exponent is None:
        return None
    if acc_exponent >= cpu_exponent:
        return None
    try:
        break_even = math.exp((math.log(acc_a) - math.log(cpu_a)) / (cpu_exponent - acc_exponent))
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    if not math.isfinite(break_even) or break_even <= 0.0:
        return None
    ordered = sorted(measured)
    # Prefer the smallest measured size that the fitted curves place at or past
    # the break-even point and where the accelerator actually measured faster.
    for pixels in ordered:
        cpu_ms, accelerated_ms = measured[pixels]
        if cpu_ms is None or accelerated_ms is None:
            continue
        if pixels >= break_even and cpu_ms > accelerated_ms:
            return int(pixels)
    # Otherwise the crossover sits below the measured range: the smallest
    # measured win is the honest threshold.
    for pixels in ordered:
        cpu_ms, accelerated_ms = measured[pixels]
        if cpu_ms is None or accelerated_ms is None:
            continue
        if cpu_ms > accelerated_ms:
            return int(pixels)
    return None


def _measure_cpu(candidate: Any, sizes: Sequence[tuple[int, int]], repeats: int,
                 warmup: int) -> dict[int, _Timing]:
    """Time the CPU substrate with the learner's accelerator disabled.

    The learner routes large frames to the accelerator, so measuring its CPU
    path while the accelerator is live would time the accelerator and call it
    CPU. The global downgrade is scoped by a lock and always restored.
    """
    try:
        from . import learner as _learner
    except ImportError:
        import learner as _learner  # type: ignore
    with _LEARNER_CPU_LOCK:
        missing = object()
        previous_failed = getattr(_learner, "_GPU_GABOR_FAILED", missing)
        previous_accelerator = getattr(_learner, "_GPU_GABOR", missing)
        try:
            _learner._GPU_GABOR_FAILED = True
            _learner._GPU_GABOR = None
            return _measure(candidate, sizes, repeats, warmup)
        finally:
            if previous_failed is not missing:
                _learner._GPU_GABOR_FAILED = previous_failed
            if previous_accelerator is not missing:
                _learner._GPU_GABOR = previous_accelerator


def _repeats_for(pixels: int, repeats: int) -> int:
    """Spend fewer samples on expensive geometries and more on cheap ones."""
    if pixels <= 32_768:
        return max(3, int(repeats))
    if pixels <= 129_600:
        return max(2, int(repeats))
    return 1


def _measure(candidate: Any, sizes: Sequence[tuple[int, int]], repeats: int,
             warmup: int) -> dict[int, _Timing]:
    """Time one substrate on the real vision workload at each geometry."""
    try:
        import numpy as np
    except Exception as exc:  # NumPy is a hard project dependency; degrade if broken.
        raise RuntimeError(f"numpy unavailable: {exc}") from exc

    timings: dict[int, _Timing] = {}
    generator = np.random.default_rng(20260909)
    for height, width in sizes:
        image = generator.random((int(height), int(width))).astype(np.float32)
        pixels = int(height) * int(width)
        for _ in range(max(0, int(warmup))):
            try:
                candidate.orientation_energy(image)
            except Exception:
                break
        samples: list[float] = []
        failed = False
        for _ in range(_repeats_for(pixels, repeats)):
            started = time.perf_counter()
            try:
                candidate.orientation_energy(image)
            except Exception:
                failed = True
                break
            samples.append((time.perf_counter() - started) * 1000.0)
        if failed or not samples:
            timings[pixels] = _Timing(None, None, ())
            continue
        ordered = sorted(samples)
        median = ordered[len(ordered) // 2]
        filtered = [value for value in ordered if median <= 0.0 or value <= median * DEFAULT_NOISE_RATIO]
        timings[pixels] = _Timing(min(filtered or ordered), median, tuple(samples))
    return timings


def _benchmark_substrate(candidate: Any, sizes: Sequence[tuple[int, int]], repeats: int,
                         warmup: int, *, is_cpu: bool = False) -> SubstrateBenchmark:
    kind = str(getattr(candidate, "kind", SUBSTRATE_CPU))
    label = str(getattr(candidate, "label", ""))
    units = getattr(candidate, "compute_units", None)
    try:
        timings = _measure_cpu(candidate, sizes, repeats, warmup) if is_cpu else _measure(
            candidate, sizes, repeats, warmup)
    except Exception as exc:
        return SubstrateBenchmark(kind, label, False, f"measurement failed: {type(exc).__name__}: {exc}",
                                  {}, None, None, units)
    usable = any(timing.minimum_ms is not None for timing in timings.values())
    if not usable:
        return SubstrateBenchmark(kind, label, False, "no measured sample on the vision workload",
                                  {}, None, None, units)
    coefficient, exponent = _power_law_fit(timings)
    return SubstrateBenchmark(
        kind, label, True, "",
        {str(pixels): float(timing.minimum_ms) for pixels, timing in timings.items() if timing.minimum_ms is not None},
        None, None, units, coefficient, exponent,
    )


def _speedup(cpu_ms: Optional[float], accelerated_ms: Optional[float]) -> Optional[float]:
    if cpu_ms is None or accelerated_ms is None or accelerated_ms <= 0.0:
        return None
    return float(cpu_ms) / float(accelerated_ms)


class VisionSubstrateProbe:
    """Measure accelerated substrates on this machine and select a tier.

    The probe never raises for an environmental failure: an unusable substrate
    is reported as ``CPU_ONLY`` with the measured reason, and no timing is
    fabricated.
    """

    def __init__(
        self,
        *,
        sizes: Sequence[tuple[int, int]] = DEFAULT_PROBE_SIZES,
        repeats: int = 3,
        warmup: int = 1,
        working_resolution: tuple[int, int] = (DEFAULT_HEIGHT, DEFAULT_WIDTH),
        accelerated_speedup: float = DEFAULT_ACCELERATED_SPEEDUP,
        substrate_factories: Optional[Sequence[Callable[[], Iterable[Any]]]] = None,
        include_default_factories: bool = True,
        speedup_override: Optional[Callable[[SubstrateBenchmark, SubstrateBenchmark, Optional[float]], Optional[float]]] = None,
    ) -> None:
        self._sizes = tuple((int(h), int(w)) for h, w in sizes)
        self._repeats = max(1, int(repeats))
        self._warmup = max(0, int(warmup))
        self._working = (int(working_resolution[0]), int(working_resolution[1]))
        self._speedup_threshold = float(accelerated_speedup)
        factories = list(substrate_factories) if substrate_factories is not None else []
        if include_default_factories:
            factories = factories + _default_substrate_factories()
        self._factories = factories
        self._speedup_override = speedup_override
        self._accelerator: Any = None

    @property
    def accelerator(self) -> Any:
        """The measured accelerated substrate, if one was built and used."""
        return self._accelerator

    def probe(self, *, include_accelerator: bool = True) -> ComputeCapability:
        """Run the measurement and return the subject-neutral capability."""
        benchmarks: list[SubstrateBenchmark] = []
        cpu_benchmark: Optional[SubstrateBenchmark] = None
        accelerated: list[tuple[SubstrateBenchmark, Any]] = []
        self._accelerator = None
        failure: Optional[str] = None
        for factory in self._factories:
            try:
                candidates = list(factory())
            except Exception as exc:
                failure = failure or f"{type(exc).__name__}: {exc}"
                continue
            for candidate in candidates:
                kind = str(getattr(candidate, "kind", SUBSTRATE_CPU))
                if kind == SUBSTRATE_CPU and cpu_benchmark is None:
                    cpu_benchmark = _benchmark_substrate(
                        candidate, self._sizes, self._repeats, self._warmup, is_cpu=True)
                    benchmarks.append(cpu_benchmark)
                    continue
                if kind != SUBSTRATE_ACCELERATED:
                    continue
                benchmark = _benchmark_substrate(candidate, self._sizes, self._repeats, self._warmup)
                benchmarks.append(benchmark)
                if benchmark.usable:
                    accelerated.append((benchmark, candidate))
        if cpu_benchmark is None or not cpu_benchmark.usable:
            return ComputeCapability(
                tier=CapabilityTier.CPU_ONLY,
                substrate=SUBSTRATE_CPU,
                reason="CPU substrate measurement unavailable; CPU path active",
                working_resolution=self._working,
                benchmarks=tuple(benchmarks),
                probe_succeeded=False,
                probe_error=failure or "no CPU substrate measurement",
            )
        if not include_accelerator or not accelerated:
            return ComputeCapability(
                tier=CapabilityTier.CPU_ONLY,
                substrate=SUBSTRATE_CPU,
                reason="no accelerated substrate measured usable; CPU path active",
                working_resolution=self._working,
                benchmarks=tuple(benchmarks),
                probe_succeeded=True,
            )
        return self._compose(cpu_benchmark, accelerated, tuple(benchmarks))

    def _compose(self, cpu_benchmark: SubstrateBenchmark,
                 accelerated: Sequence[tuple[SubstrateBenchmark, Any]],
                 benchmarks: tuple[SubstrateBenchmark, ...]) -> ComputeCapability:
        best_benchmark: Optional[SubstrateBenchmark] = None
        best_substrate: Any = None
        best_crossover: Optional[int] = None
        best_speedup: Optional[float] = None
        best_speedup_pixels: Optional[int] = None
        for benchmark, substrate in accelerated:
            measured: dict[int, tuple[Optional[float], Optional[float]]] = {}
            for pixels_text, accelerated_ms in benchmark.timings_ms.items():
                cpu_ms = cpu_benchmark.timings_ms.get(str(pixels_text))
                measured[int(pixels_text)] = (cpu_ms, accelerated_ms)
            crossover = _crossover_pixels(cpu_benchmark, benchmark, measured)
            # The tier is decided on the largest size that was actually timed:
            # the working resolution is usually outside the measured range and
            # extrapolating a tier from a fit would be a claim, not a
            # measurement. The fitted curves only locate the crossover.
            speedup = None
            speedup_pixels: Optional[int] = None
            for pixels in sorted(measured, reverse=True):
                speedup = _speedup(*measured[pixels])
                if speedup is not None:
                    speedup_pixels = int(pixels)
                    break
            better = best_speedup is None or (speedup is not None and speedup > best_speedup)
            if better:
                best_benchmark, best_substrate, best_crossover, best_speedup = (
                    benchmark, substrate, crossover, speedup)
                best_speedup_pixels = speedup_pixels
        if best_benchmark is not None and self._speedup_override is not None:
            # Injectable ratio for deterministic tier-boundary tests. Production
            # leaves this None, so the tier always follows the real measurement.
            try:
                injected = self._speedup_override(cpu_benchmark, best_benchmark, best_speedup)
            except Exception:
                injected = None
            if injected is not None:
                best_speedup = float(injected)
        if best_benchmark is None:
            return ComputeCapability(
                tier=CapabilityTier.CPU_ONLY,
                substrate=SUBSTRATE_CPU,
                reason="no accelerated substrate measured usable; CPU path active",
                working_resolution=self._working,
                benchmarks=benchmarks,
                probe_succeeded=True,
            )
        self._accelerator = getattr(best_substrate, "accelerator", best_substrate)
        measured_at = f" at {best_speedup_pixels} pixels" if best_speedup_pixels else ""
        if best_speedup is not None and best_speedup >= self._speedup_threshold:
            tier = CapabilityTier.ACCELERATED
            reason = f"measured {best_speedup:.2f}x faster than CPU{measured_at}"
        elif best_speedup is not None and best_speedup > 1.0:
            tier = CapabilityTier.PARTIAL
            reason = (
                f"measured {best_speedup:.2f}x faster than CPU{measured_at}; below the "
                f"{self._speedup_threshold:.2f}x selection margin"
            )
        else:
            tier = CapabilityTier.CPU_ONLY
            self._accelerator = None
            reason = "measured accelerated substrate is not faster than CPU on the vision workload"
        return ComputeCapability(
            tier=tier,
            substrate=SUBSTRATE_ACCELERATED if tier.accelerated else SUBSTRATE_CPU,
            reason=reason,
            crossover_pixels=best_crossover,
            speedup=best_speedup,
            working_resolution=self._working,
            benchmarks=benchmarks,
            probe_succeeded=True,
        )


_probe_lock = threading.Lock()
_probe_cache: Optional[ComputeCapability] = None
_probe_accelerator: Any = None
_probe_thread: Optional[threading.Thread] = None


def probe_vision_substrate(*, refresh: bool = False, timeout: Optional[float] = None,
                           include_accelerator: bool = True) -> ComputeCapability:
    """Measure and cache the substrate capability for this process.

    Never raises: an environmental failure is reported as ``CPU_ONLY``. When
    ``timeout`` is given the measurement runs on a daemon worker and a timeout
    returns the last known capability instead of blocking perception.
    """
    global _probe_cache, _probe_accelerator, _probe_thread
    with _probe_lock:
        if _probe_cache is not None and not refresh:
            return _probe_cache
    if timeout is not None and timeout > 0:
        with _probe_lock:
            if _probe_thread is None or not _probe_thread.is_alive():
                def run() -> None:
                    try:
                        probe_vision_substrate(include_accelerator=include_accelerator)
                    except Exception:
                        pass
                _probe_thread = threading.Thread(target=run, name="xiaomeng-substrate-probe", daemon=True)
                _probe_thread.start()
            thread = _probe_thread
        thread.join(timeout)
        with _probe_lock:
            if _probe_cache is not None:
                return _probe_cache
        return ComputeCapability(tier=CapabilityTier.CPU_ONLY, reason="capability measurement still in progress; CPU path active")
    probe = VisionSubstrateProbe()
    try:
        capability = probe.probe(include_accelerator=include_accelerator)
    except Exception as exc:  # Environmental failure must degrade, never raise.
        capability = ComputeCapability(
            tier=CapabilityTier.CPU_ONLY,
            reason="capability measurement failed; CPU path active",
            probe_succeeded=False,
            probe_error=f"{type(exc).__name__}: {exc}",
        )
    with _probe_lock:
        _probe_cache = capability
        _probe_accelerator = probe.accelerator
    return capability


def warm_device_validation(*, timeout: float = 5.0) -> dict[str, Any]:
    """Pre-touch the **one-time** device validation during boot (T27).

    背景：`_validate_opencl_device` 在**第一次**创建 `cl.Context`/`cl.CommandQueue`
    并编译探针内核时要 350–420 ms，而这次 pyopencl 调用**不释放 GIL**（T26 §9.1
    实测七次运行 349.8–417.5 ms）。它每进程只发生一次、属于"设备选择"，却落在
    稳态主循环里，是 T26 之后**唯一**超过 140 ms 连续性预算的停顿。

    这里做的事情只有一件：在 boot 阶段用**完全相同的** `BackendProbe().probe()`
    路径先跑一遍，把驱动初始化成本挪进 boot。**没有缓存、没有跳过任何校验**：
    `OpenCLMotionTracker.create()` 之后仍然自己重新探测一遍（同一函数、同一判定），
    只是驱动已经热了（实测 363 ms → 9 ms）。设备可用性结论、失败路径、CPU 回退
    语义全部不变。

    失败闭合：超时或异常都不影响启动，也不会改变任何判定；返回的报告如实记录
    状态与耗时（`status` ∈ completed / timeout / failed）。
    """
    result: dict[str, Any] = {}
    finished = threading.Event()

    def probe() -> None:
        started = time.perf_counter()
        try:
            report = BackendProbe().probe()
            result["status"] = "completed"
            result["backends"] = {
                item.backend.value: item.status.value
                for item in report.health
            }
        except Exception as exc:  # pragma: no cover - defensive driver boundary
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["seconds"] = time.perf_counter() - started
            finished.set()

    worker = threading.Thread(target=probe, name="xiaomeng-device-warmup",
                              daemon=True)
    started = time.perf_counter()
    worker.start()
    if not finished.wait(timeout):
        return {"status": "timeout", "timeout_seconds": float(timeout),
                "seconds": time.perf_counter() - started,
                "note": ("设备校验仍未返回；启动不等待也不失败，"
                         "设备可用性仍由原调用点判定（CPU 回退语义不变）")}
    return dict(result)


def cached_capability() -> Optional[ComputeCapability]:
    """Return the cached capability without running or waiting for a probe."""
    with _probe_lock:
        return _probe_cache


def cached_accelerator() -> Any:
    """Return the measured accelerated substrate from the last completed probe."""
    with _probe_lock:
        return _probe_accelerator


def capability_tier() -> CapabilityTier:
    """Subject-facing tier; ``CPU_ONLY`` until a measurement completes."""
    capability = cached_capability()
    return capability.tier if capability is not None else CapabilityTier.CPU_ONLY


def reset_capability_cache() -> None:
    """Drop the cached measurement (tests and explicit re-probing)."""
    global _probe_cache, _probe_accelerator
    with _probe_lock:
        _probe_cache = None
        _probe_accelerator = None


__all__ = [
    "BackendProbe", "BackendHealth", "BackendStatus", "BackendKind", "DeviceInfo", "DeviceKind",
    "DeviceRequest", "DeviceSelector", "ProbeReport", "SelectionAudit", "is_virtual_device",
    "CapabilityTier", "ComputeCapability", "SubstrateBenchmark", "VisionSubstrateProbe",
    "probe_vision_substrate", "cached_capability", "cached_accelerator", "capability_tier",
    "reset_capability_cache", "SUBSTRATE_CPU", "SUBSTRATE_ACCELERATED",
    "warm_device_validation",
]
