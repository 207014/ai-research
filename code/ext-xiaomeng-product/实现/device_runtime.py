"""GPU-first, cross-machine device probing and backend selection contracts.

All integrations are optional and imported only while their probe runs. Probing is
best effort and fail-closed: an exception makes that backend unavailable without
preventing CPU fallback or module import.
"""

from __future__ import annotations

import importlib
import json
import platform as _platform
import re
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
            context = cl.Context(devices=[device])
            queue = cl.CommandQueue(context)
            program = cl.Program(context, program_source).build()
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


__all__ = [
    "BackendProbe", "BackendHealth", "BackendStatus", "BackendKind", "DeviceInfo", "DeviceKind",
    "DeviceRequest", "DeviceSelector", "ProbeReport", "SelectionAudit", "is_virtual_device",
]
