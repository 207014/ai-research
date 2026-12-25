"""C1 核心主体——状态 schema 与 canonical 编解码。

对应规格 `docs/C1-核心主体完全体-方案书.md`：

- §2 状态 schema `cno-core/v1`（键集固定、浮点一律 `float.hex()`）
- §8 不变量 I1 / I2 / I7 / I9

为什么浮点必须存 hex：JSON 的十进制浮点会让「同一个数」有两种字节表示
（1.0 vs 1e0），而 C1 的全部判据都建立在「final_state 的 sha 逐位相等」上。
`float.hex()` 是双精度的无损十进制表示，`float.fromhex` 逐位还原。
"""

from __future__ import annotations

import math

from ..protocol import Inconsistent, SchemaIncompatible, is_int

CORE_SCHEMA = "cno-core/v1"
DEFAULT_ORGANISM_ID = "cno-core-0001"

EPISODE_LENGTH = 96
LIFE_EPISODES = 128
LIFE_TICKS = LIFE_EPISODES * EPISODE_LENGTH

# 四臂 + 一个只作诊断的 prior_only（先验冻结、信念照更新）
ARM_LEARNING = "learning"
ARM_NO_ACTION = "no_action"
ARM_FROZEN = "frozen"
ARM_NULL = "null"
ARM_PRIOR_ONLY = "prior_only"
ARMS = (ARM_LEARNING, ARM_NO_ACTION, ARM_FROZEN, ARM_NULL, ARM_PRIOR_ONLY)
GATED_ARMS = (ARM_LEARNING, ARM_NO_ACTION, ARM_FROZEN, ARM_NULL)

PI_PRIOR_LEARNING = 0.75
PI_PRIOR_FROZEN = 0.5
ALPHA = 1.0

STATE_KEYS = (
    "schema",
    "organism_id",
    "world_seed",
    "event_seq",
    "tick",
    "episode",
    "step",
    "arm",
    "belief_log_odds",
    "pi",
    "counts",
    "last_action",
    "stats",
    "history_digest",
)
COUNT_KEYS = ("aligned_n", "aligned_one", "misaligned_n", "misaligned_one")
STAT_KEYS = ("steps", "logloss_sum", "hits")

ZERO_DIGEST = "0" * 64


# --------------------------------------------------------------------------
# 浮点 <-> hex
# --------------------------------------------------------------------------


def f2h(value: float) -> str:
    """双精度浮点的无损十六进制表示。"""
    return float(value).hex()


def h2f(text: str) -> float:
    if not isinstance(text, str):
        raise Inconsistent(f"expected hex float string, got {type(text).__name__}")
    try:
        return float.fromhex(text)
    except (ValueError, TypeError) as exc:
        raise Inconsistent(f"bad hex float {text!r}: {exc}") from exc


def _is_hex_float(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        float.fromhex(value)
    except (ValueError, TypeError):
        return False
    return True


def _is_digest(value) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


# --------------------------------------------------------------------------
# 默认状态
# --------------------------------------------------------------------------


def default_core_state(
    organism_id: str = DEFAULT_ORGANISM_ID,
    arm: str = ARM_LEARNING,
    pi_prior: float = PI_PRIOR_LEARNING,
    world_seed: int = 0,
) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return {
        "schema": CORE_SCHEMA,
        "organism_id": str(organism_id),
        "world_seed": int(world_seed),
        "event_seq": 0,
        "tick": 0,
        "episode": 0,
        "step": 0,
        "arm": arm,
        "belief_log_odds": f2h(0.0),
        "pi": f2h(pi_prior),
        "counts": {key: f2h(0.0) for key in COUNT_KEYS},
        "last_action": -1,
        "stats": {"steps": 0, "logloss_sum": f2h(0.0), "hits": 0},
        "history_digest": ZERO_DIGEST,
    }


# --------------------------------------------------------------------------
# 校验
# --------------------------------------------------------------------------


def validate_core_state(state, where: str = "state") -> dict:
    """逐字段校验 `cno-core/v1`。任何不符即 fail closed，不猜默认值。"""
    if not isinstance(state, dict):
        raise Inconsistent(f"{where}: not a dict")
    schema = state.get("schema")
    if schema != CORE_SCHEMA:
        raise SchemaIncompatible(f"{where}: schema={schema!r} != {CORE_SCHEMA!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        extra = tuple(k for k in state if k not in STATE_KEYS)
        missing = tuple(k for k in STATE_KEYS if k not in state)
        raise Inconsistent(f"{where}: keyset mismatch extra={extra} missing={missing}")

    if not isinstance(state["organism_id"], str) or not state["organism_id"]:
        raise Inconsistent(f"{where}: bad organism_id")
    if not is_int(state["world_seed"]) or state["world_seed"] < 0:
        raise Inconsistent(f"{where}: bad world_seed")

    for key in ("event_seq", "tick", "episode", "step", "last_action"):
        if not is_int(state[key]):
            raise Inconsistent(f"{where}: {key} must be int")
    if state["event_seq"] < 0 or state["tick"] < 0:
        raise Inconsistent(f"{where}: negative clock")
    if state["event_seq"] != state["tick"]:
        raise Inconsistent(f"{where}: I9 event_seq != tick")
    tick = state["tick"]
    if state["episode"] != tick // EPISODE_LENGTH or state["step"] != tick % EPISODE_LENGTH:
        raise Inconsistent(f"{where}: I2 clock decomposition mismatch tick={tick}")
    if state["last_action"] not in (-1, 0, 1):
        raise Inconsistent(f"{where}: last_action out of domain")

    if state["arm"] not in ARMS:
        raise Inconsistent(f"{where}: unknown arm {state['arm']!r}")

    if not _is_hex_float(state["belief_log_odds"]):
        raise Inconsistent(f"{where}: belief_log_odds not hex float")
    if not math.isfinite(h2f(state["belief_log_odds"])):
        raise Inconsistent(f"{where}: I7 belief not finite")
    if not _is_hex_float(state["pi"]):
        raise Inconsistent(f"{where}: pi not hex float")
    pi = h2f(state["pi"])
    if not math.isfinite(pi) or not (0.0 < pi < 1.0):
        raise Inconsistent(f"{where}: pi out of (0,1)")

    counts = state["counts"]
    if not isinstance(counts, dict) or set(counts.keys()) != set(COUNT_KEYS) or len(counts) != len(COUNT_KEYS):
        raise Inconsistent(f"{where}: counts keyset mismatch")
    values = {}
    for key in COUNT_KEYS:
        if not _is_hex_float(counts[key]):
            raise Inconsistent(f"{where}: counts.{key} not hex float")
        value = h2f(counts[key])
        if not math.isfinite(value) or value < 0.0:
            raise Inconsistent(f"{where}: counts.{key} out of domain")
        values[key] = value
    for key in ("aligned_n", "misaligned_n"):
        if values[key] < values[key.replace("_n", "_one")]:
            raise Inconsistent(f"{where}: counts.{key} smaller than one-count")

    stats = state["stats"]
    if not isinstance(stats, dict) or set(stats.keys()) != set(STAT_KEYS) or len(stats) != len(STAT_KEYS):
        raise Inconsistent(f"{where}: stats keyset mismatch")
    if not is_int(stats["steps"]) or stats["steps"] != tick:
        raise Inconsistent(f"{where}: stats.steps != tick")
    if not is_int(stats["hits"]) or not (0 <= stats["hits"] <= stats["steps"]):
        raise Inconsistent(f"{where}: stats.hits out of domain")
    if not _is_hex_float(stats["logloss_sum"]):
        raise Inconsistent(f"{where}: stats.logloss_sum not hex float")
    if not math.isfinite(h2f(stats["logloss_sum"])) or h2f(stats["logloss_sum"]) < 0.0:
        raise Inconsistent(f"{where}: stats.logloss_sum out of domain")

    if not _is_digest(state["history_digest"]):
        raise Inconsistent(f"{where}: bad history_digest")

    return state


def reset_episode_belief(state: dict) -> dict:
    """情境边界：清空情境信念（情境本身不给），学习到的参数与计数保留。"""
    new = dict(state)
    new["belief_log_odds"] = f2h(0.0)
    new["last_action"] = -1
    return new


def state_bytes(state: dict) -> bytes:
    from ..protocol import canonical_json_bytes

    return canonical_json_bytes(state)


def state_digest(state: dict) -> str:
    from ..protocol import sha256_hex

    return sha256_hex(state_bytes(state))
