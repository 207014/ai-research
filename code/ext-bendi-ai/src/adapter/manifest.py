# -*- coding: utf-8 -*-
"""CapabilityManifest schema（D9 §4）+ brains.yaml 加载（本文件唯一解析入口）。
brains.yaml 是嵌套 shape（capabilities/sampling 等）；归一为扁平 CapabilityManifest，
文件专有字段（kind/api_key/start/采样/实测值）进 extra 透传，不另立 schema。
"""
import os

REQUIRED = ("name", "endpoint")


class ManifestError(ValueError):
    pass


class CapabilityManifest:
    """D9 §4 字段 + extra 透传。"""

    def __init__(self, name=None, endpoint=None, max_context=0,
                 structured_output=False, prefix_cache=False,
                 interruptible=False, ref_speed=None, fallback_to=None,
                 extra=None):
        if not name or not endpoint:
            raise ManifestError("manifest 缺 name/endpoint")
        self.name = name
        self.endpoint = endpoint.rstrip("/")
        self.max_context = max_context or 0
        self.structured_output = bool(structured_output)
        self.prefix_cache = bool(prefix_cache)
        self.interruptible = bool(interruptible)
        self.ref_speed = ref_speed
        self.fallback_to = fallback_to
        self.extra = dict(extra or {})


def _manifest_from_entry(entry):
    if not isinstance(entry, dict):
        raise ManifestError("brain 条目必须是 mapping")
    caps = entry.get("capabilities") or {}
    if not isinstance(caps, dict):
        raise ManifestError("capabilities 必须是 mapping")
    extra = {}
    for k, v in entry.items():
        if k not in ("name", "endpoint", "max_context", "structured_output",
                     "prefix_cache", "interruptible", "ref_speed", "fallback_to"):
            extra[k] = v
    for k, v in caps.items():
        if k not in ("max_context", "structured_output", "prefix_cache",
                     "interruptible", "ref_speed"):
            extra.setdefault("capabilities_" + k, v)
    return CapabilityManifest(
        name=entry.get("name"),
        endpoint=entry.get("endpoint"),
        max_context=caps.get("max_context", entry.get("max_context", 0)),
        structured_output=caps.get("structured_output", entry.get("structured_output", False)),
        prefix_cache=caps.get("prefix_cache", entry.get("prefix_cache", False)),
        interruptible=caps.get("interruptible", entry.get("interruptible", False)),
        ref_speed=caps.get("ref_speed", entry.get("ref_speed")),
        fallback_to=entry.get("fallback_to"),
        extra=extra,
    )


def load_registry(path):
    """读 brains.yaml → ({name: CapabilityManifest}, current)。缺文件/坏格式直接抛。"""
    import yaml
    if not os.path.isfile(path):
        raise FileNotFoundError("无 brains.yaml: " + str(path))
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("brains"), list):
        raise ManifestError("brains.yaml 缺 brains 列表")
    out = {}
    for e in data["brains"]:
        m = _manifest_from_entry(e)
        if m.name in out:
            raise ManifestError("重复 brain 名: " + m.name)
        out[m.name] = m
    current = data.get("current")
    if current is not None and current not in out:
        raise ManifestError("current 指向不存在的 brain: " + str(current))
    return out, current
