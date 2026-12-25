"""Static declarations for the earliest language-learning runtime profile.

This module intentionally has no imports of project, device, media, or model
modules. The profile is a routing/isolation contract, not an implementation
of communication or learning.
"""

from dataclasses import dataclass
import sys
from typing import Dict, List, Sequence


ENABLED_CAPABILITIES = (
    "integrated_subject",
    "text_sense",
    "internal_language_cortex",
    "text_io",
    "checkpoint",
)

DISABLED_MODULE_PREFIXES = (
    "dxcam",
    "audio",
    "mic",
    "vulkan",
    "whisper",
    "tts",
    "conversation_handler",
    "knowledge_retriever",
    "screen_ops",
    "game",
    "templates",
    "retrieval",
    "fixed_inputs",
)


@dataclass(frozen=True)
class RuntimeProfile:
    """A declarative capability profile used before any legacy import."""

    name: str = "language-learning"
    enabled: Sequence[str] = ENABLED_CAPABILITIES
    disabled: Sequence[str] = DISABLED_MODULE_PREFIXES

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "enabled": list(self.enabled),
            "disabled": list(self.disabled),
        }


LANGUAGE_LEARNING_PROFILE = RuntimeProfile()


def _matches_prefix(module_name: str, prefix: str) -> bool:
    return module_name == prefix or module_name.startswith(prefix + ".")


def loaded_disabled_modules(
    module_names: Sequence[str] = DISABLED_MODULE_PREFIXES,
) -> List[str]:
    """List loaded modules belonging to any disabled module prefix."""
    return sorted(
        module_name
        for module_name in sys.modules
        if any(_matches_prefix(module_name, prefix) for prefix in module_names)
    )


def isolation_report() -> Dict[str, object]:
    """Return a JSON-serializable report without importing any capabilities."""
    loaded = loaded_disabled_modules()
    report = LANGUAGE_LEARNING_PROFILE.as_dict()
    report.update(
        {
            "loaded_disabled_modules": loaded,
            "isolation_ok": not loaded,
        }
    )
    return report
