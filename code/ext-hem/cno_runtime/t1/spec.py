"""预注册读取与断言：把 manifest 的每个数值变成实现里可断言的对象。

任何字段缺失或与世界实现不一致 ⇒ fail closed（抛 SpecError），不允许"猜一个默认值"。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..protocol import canonical_json_bytes, sha256_hex

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "manifests" / "T1_manifest.json"

REQUIRED_REVISION = 11


class SpecError(RuntimeError):
    """预注册与实现/调用不一致。必须 fail closed，不得继续。"""


def load_manifest(path: Path | None = None) -> dict:
    manifest = json.loads((path or MANIFEST_PATH).read_text("utf-8"))
    if manifest.get("revision") != REQUIRED_REVISION:
        raise SpecError(f"manifest revision {manifest.get('revision')} != {REQUIRED_REVISION}")
    if manifest.get("status") != "PREREGISTERED":
        raise SpecError(f"manifest status {manifest.get('status')!r} is not PREREGISTERED")
    return manifest


def world_spec() -> dict:
    return load_manifest()["world"]


def arm_ids() -> list[str]:
    return list(load_manifest()["arms"]["arm_ids"])


def thresholds() -> dict:
    return load_manifest()["thresholds"]


def statistics() -> dict:
    return load_manifest()["statistics"]


def evaluation_protocol() -> dict:
    return load_manifest()["evaluation_mode"]


def frozen_world_constants() -> dict:
    """世界实现必须与这些值逐位一致；不一致即实现写错世界。"""
    world = world_spec()
    d = world["exact_converged_entropies_nats"]
    return {
        "q_match": 0.8,
        "q_mismatch": 0.2,
        "window_w": world["learner_window_w"],
        "warmup_steps": world["warmup_steps"],
        "episode_length": world["episode_length"],
        "floor_learning": d["learning_arm"],
        "floor_no_next_action": d["no_next_action_arm"],
        "floor_frozen_learning": d["frozen_learning_arm"],
        "gap": d["action_specific_gap"],
        "floor_perfect_context": d["perfect_context_floor"],
    }


def spec_digest() -> str:
    """世界+评价+阈值+统计四段的 canonical 摘要，写进 receipt 供第三方比对。"""
    m = load_manifest()
    payload = {
        "world": m["world"],
        "evaluation_mode": m["evaluation_mode"],
        "thresholds": m["thresholds"],
        "statistics": m["statistics"],
        "arms": m["arms"]["arm_ids"],
        "visibility": m["visibility"],
    }
    return sha256_hex(canonical_json_bytes(payload))


def check_world_implementation(*, q_match: float, q_mismatch: float, window_w: int,
                               warmup: int, episode_length: int) -> None:
    """实现自检：把代码里的常量与预注册逐字段比对。"""
    c = frozen_world_constants()
    checks = {
        "q_match": (q_match, c["q_match"]),
        "q_mismatch": (q_mismatch, c["q_mismatch"]),
        "window_w": (window_w, c["window_w"]),
        "warmup_steps": (warmup, c["warmup_steps"]),
        "episode_length": (episode_length, c["episode_length"]),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SpecError(f"world implementation mismatch: {bad}")