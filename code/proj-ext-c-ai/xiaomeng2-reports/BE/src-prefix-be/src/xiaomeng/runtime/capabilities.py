"""Capability health probes with no synthetic data fallback."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from xiaomeng.events.models import OrganStatus
from .configuration import RuntimeConfig


@dataclass(frozen=True)
class CapabilityReport:
    name: str
    status: OrganStatus
    detail: str


def probe_capabilities(config: RuntimeConfig) -> tuple[CapabilityReport, ...]:
    def optional(name: str, module: str) -> CapabilityReport:
        override = config.organ_overrides.get(name)
        if override is not None:
            return CapabilityReport(name, override, "explicit configuration override")
        available = importlib.util.find_spec(module) is not None
        return CapabilityReport(name, OrganStatus.AVAILABLE if available else OrganStatus.UNAVAILABLE,
                                f"optional dependency {module}" if available else f"missing optional dependency {module}")

    return (
        CapabilityReport("desktop_body", OrganStatus.DISABLED if not config.desktop.enabled else OrganStatus.DEGRADED,
                         "enabled only after target binding and resume" if config.desktop.enabled else "disabled by policy"),
        optional("vision", "cv2"),
        CapabilityReport("raw_acoustic", config.organ_overrides.get("raw_acoustic", OrganStatus.AVAILABLE), "raw PCM, mel/F0/energy features, and opaque acoustic units"),
    )
