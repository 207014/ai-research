"""Backend selection and visual-input configuration contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional


DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_MIN_RESOLUTION = (DEFAULT_WIDTH, DEFAULT_HEIGHT)
SUPPORTED_COLOR_MODES = ("full_color", "grayscale")
SUPPORTED_PIXEL_FORMATS = ("BGRA", "RGB", "RGBA")


def _jsonable(value: Any) -> Any:
    """Return a JSON-compatible value or fail during configuration creation."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("mapping keys must be strings for JSON serialization")
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _resolution(value: Any, field_name: str) -> tuple[int, int]:
    if isinstance(value, str):
        compact = value.lower().replace(" ", "")
        parts = compact.split("x")
        if len(parts) != 2 or any(not part.isdigit() for part in parts):
            raise TypeError(f"{field_name} must be a (width, height) pair")
        parts = [int(part) for part in parts]
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        parts = list(value)
    else:
        raise TypeError(f"{field_name} must be a (width, height) pair")
    if any(type(item) is not int for item in parts):
        raise TypeError(f"{field_name} dimensions must be integers") from None
    result = (parts[0], parts[1])
    if result[0] <= 0 or result[1] <= 0:
        raise ValueError(f"{field_name} dimensions must be positive")
    return result


def _fallback_policy(value: Any, allow_fallback: bool) -> str:
    if value is None:
        return "allow" if allow_fallback else "deny"
    if not isinstance(value, str):
        raise TypeError("fallback_policy must be a string")
    normalized = value.strip().lower().replace("-", "_")
    aliases = {
        "allow": "allow", "allowed": "allow", "enabled": "allow",
        "deny": "deny", "disabled": "deny", "strict": "deny",
    }
    if normalized not in aliases:
        raise ValueError("fallback_policy must be 'allow' or 'deny'")
    return aliases[normalized]


def normalize_visual_config(
    *,
    width: Any = DEFAULT_WIDTH,
    height: Any = DEFAULT_HEIGHT,
    min_resolution: Any = DEFAULT_MIN_RESOLUTION,
    color_mode: Any = "full_color",
    pixel_format: Any = "BGRA",
    resolution: Any = None,
    preview: Any = False,
    fast: Any = False,
    mode: Any = "quality",
) -> dict[str, Any]:
    """Normalize and validate the shared visual-input contract."""
    if not isinstance(preview, bool) or not isinstance(fast, bool):
        raise TypeError("preview and fast must be booleans")
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    normalized_mode = mode.strip().lower().replace("-", "_")
    if normalized_mode in ("", "default", "normal", "quality"):
        normalized_mode = "quality"
    elif normalized_mode not in ("preview", "fast"):
        raise ValueError("mode must be 'quality', 'preview', or 'fast'")
    if preview and fast:
        raise ValueError("preview and fast modes are mutually exclusive")
    if preview and normalized_mode not in ("quality", "preview"):
        raise ValueError("preview=True conflicts with mode")
    if fast and normalized_mode not in ("quality", "fast"):
        raise ValueError("fast=True conflicts with mode")
    if preview:
        normalized_mode = "preview"
    elif fast:
        normalized_mode = "fast"

    if resolution is not None:
        width, height = _resolution(resolution, "resolution")
    else:
        width, height = _resolution((width, height), "resolution")
    minimum = _resolution(min_resolution, "min_resolution")
    if not isinstance(color_mode, str):
        raise TypeError("color_mode must be a string")
    color = color_mode.strip().lower()
    color_aliases = {"color": "full_color", "fullcolour": "full_color", "grey": "grayscale", "gray": "grayscale"}
    color = color_aliases.get(color, color)
    if color not in SUPPORTED_COLOR_MODES:
        raise ValueError(f"color_mode must be one of {SUPPORTED_COLOR_MODES}")
    if not isinstance(pixel_format, str):
        raise TypeError("pixel_format must be a string")
    pixel = pixel_format.strip().upper()
    if pixel not in SUPPORTED_PIXEL_FORMATS:
        raise ValueError(f"pixel_format must be one of {SUPPORTED_PIXEL_FORMATS}")

    low_resolution_mode = normalized_mode in ("preview", "fast")
    if not low_resolution_mode:
        if width < DEFAULT_WIDTH or height < DEFAULT_HEIGHT:
            raise ValueError("visual input below 1920x1080 requires explicit preview or fast mode")
        if minimum[0] < DEFAULT_WIDTH or minimum[1] < DEFAULT_HEIGHT:
            raise ValueError("min_resolution below 1920x1080 requires explicit preview or fast mode")
    elif minimum == DEFAULT_MIN_RESOLUTION and (width < DEFAULT_WIDTH or height < DEFAULT_HEIGHT):
        # The default minimum follows an explicitly requested preview/fast frame;
        # a caller that supplies a different minimum still gets strict checking.
        minimum = (width, height)
    if width < minimum[0] or height < minimum[1]:
        raise ValueError("resolution must not be below min_resolution")
    return {
        "width": width,
        "height": height,
        "resolution": (width, height),
        "min_resolution": minimum,
        "color_mode": color,
        "pixel_format": pixel,
        "preview": normalized_mode == "preview",
        "fast": normalized_mode == "fast",
        "mode": normalized_mode,
    }


class BackendKind(str, Enum):
    """Supported compute backends, ordered from GPU-first to CPU fallback."""

    CUDA = "cuda"
    DIRECTML = "directml"
    OPENCL = "opencl"
    VULKAN = "vulkan"
    CPU = "cpu"
    AUTO = "auto"
    GPU = "opencl"

    @classmethod
    def parse(cls, value: "BackendKind | str | None") -> Optional["BackendKind"]:
        if value is None:
            return None
        if isinstance(value, cls):
            return None if value is cls.AUTO else value
        normalized = str(value).strip().lower().replace("-", "_")
        aliases = {
            "dml": cls.DIRECTML,
            "direct_ml": cls.DIRECTML,
            "open_cl": cls.OPENCL,
            "vk": cls.VULKAN,
        }
        if normalized in ("", "auto", "automatic", "none"):
            return None
        if normalized in aliases:
            return aliases[normalized]
        return cls(normalized)


BACKEND_PRIORITY: tuple[BackendKind, ...] = (
    BackendKind.CUDA,
    BackendKind.DIRECTML,
    BackendKind.OPENCL,
    BackendKind.VULKAN,
    BackendKind.CPU,
)


@dataclass(frozen=True)
class BackendConfig:
    """Serializable configuration used by a runtime or a selector."""

    backend: BackendKind | str | None = None
    device_id: Optional[str] = None
    allow_fallback: bool = True
    exclude_virtual: bool = True
    options: Mapping[str, Any] = field(default_factory=dict)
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
        if self.backend is not None:
            object.__setattr__(self, "backend", BackendKind.parse(self.backend))
        if not isinstance(self.allow_fallback, bool) or not isinstance(self.exclude_virtual, bool):
            raise TypeError("allow_fallback and exclude_virtual must be booleans")
        visual = normalize_visual_config(
            width=self.width, height=self.height, min_resolution=self.min_resolution,
            color_mode=self.color_mode, pixel_format=self.pixel_format,
            resolution=self.resolution, preview=self.preview, fast=self.fast, mode=self.mode,
        )
        for key, value in visual.items():
            object.__setattr__(self, key, value)
        policy = _fallback_policy(self.fallback_policy, self.allow_fallback)
        object.__setattr__(self, "fallback_policy", policy)
        object.__setattr__(self, "allow_fallback", policy == "allow")
        if not isinstance(self.options, Mapping):
            raise TypeError("options must be a mapping")
        object.__setattr__(self, "options", dict(_jsonable(self.options)))

    @property
    def is_auto(self) -> bool:
        return self.backend is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend.value if isinstance(self.backend, BackendKind) else self.backend,
            "device_id": self.device_id,
            "allow_fallback": self.allow_fallback,
            "exclude_virtual": self.exclude_virtual,
            "options": dict(self.options),
            "width": self.width,
            "height": self.height,
            "resolution": list(self.resolution),
            "min_resolution": list(self.min_resolution),
            "color_mode": self.color_mode,
            "pixel_format": self.pixel_format,
            "preview": self.preview,
            "fast": self.fast,
            "mode": self.mode,
            "fallback_policy": self.fallback_policy,
        }

    def to_json(self) -> str:
        return json.dumps(_jsonable(self.to_dict()), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BackendConfig":
        if not isinstance(value, Mapping):
            raise TypeError("backend configuration must be a mapping")
        allowed = {
            "backend", "device_id", "allow_fallback", "exclude_virtual", "options",
            "width", "height", "min_resolution", "color_mode", "pixel_format",
            "resolution", "preview", "fast", "mode", "fallback_policy",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown backend configuration fields: {sorted(unknown)}")
        return cls(**dict(value))

    @classmethod
    def from_json(cls, value: str) -> "BackendConfig":
        if not isinstance(value, str):
            raise TypeError("backend configuration JSON must be a string")
        decoded = json.loads(value)
        return cls.from_dict(decoded)


def normalize_backend(value: BackendKind | str | None) -> Optional[BackendKind]:
    """Normalize a backend name without importing any backend library."""

    return BackendKind.parse(value)


class CapabilityTier(str, Enum):
    """Subject-neutral substrate capability tier.

    Hardware is the body's substrate, not the subject's semantics
    (``路线A-学习闭环闭合设计-20260909.md`` §2.1).  Anything the subject
    consumes reads one of these tiers, never a device, vendor, or runtime name.
    Device detail is only ever reported through operator-facing diagnostics.

    ``ACCELERATED``  a measured accelerated substrate is clearly faster than CPU
    ``PARTIAL``      an accelerated substrate exists but its measured benefit is
                     marginal, so CPU still wins part of the workload
    ``CPU_ONLY``     no accelerated substrate is measurably useful on this host
    """

    ACCELERATED = "accelerated"
    PARTIAL = "partial"
    CPU_ONLY = "cpu_only"

    @property
    def label(self) -> str:
        """Human-readable, device-free description of the tier."""
        return _TIER_LABELS[self]

    @property
    def accelerated(self) -> bool:
        """True when at least part of the workload runs on a faster substrate."""
        return self is not CapabilityTier.CPU_ONLY

    @classmethod
    def parse(cls, value: "CapabilityTier | str | None") -> "CapabilityTier":
        """Normalize a tier value; unknown input degrades to ``CPU_ONLY``."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls.CPU_ONLY
        normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "gpu": cls.ACCELERATED,
            "accelerated": cls.ACCELERATED,
            "full": cls.ACCELERATED,
            "partial": cls.PARTIAL,
            "mixed": cls.PARTIAL,
            "cpu": cls.CPU_ONLY,
            "cpu_only": cls.CPU_ONLY,
            "none": cls.CPU_ONLY,
        }
        return aliases.get(normalized, cls.CPU_ONLY)

    def to_dict(self) -> dict[str, str]:
        return {"tier": self.value, "label": self.label}


_TIER_LABELS: dict["CapabilityTier", str] = {
    CapabilityTier.ACCELERATED: "accelerated substrate available",
    CapabilityTier.PARTIAL: "partial acceleration; CPU remains faster for part of the workload",
    CapabilityTier.CPU_ONLY: "no measured accelerated substrate; CPU path active",
}


__all__ = [
    "BackendKind", "BackendConfig", "BACKEND_PRIORITY", "normalize_backend",
    "CapabilityTier",
    "DEFAULT_WIDTH", "DEFAULT_HEIGHT", "DEFAULT_MIN_RESOLUTION", "normalize_visual_config",
    "SUPPORTED_COLOR_MODES", "SUPPORTED_PIXEL_FORMATS",
]
