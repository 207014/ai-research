"""DN-Growth bounded deterministic adaptive core (module-level simulation slice).

This module is a module-level, finite simulation / candidate-growth base only.
It is NOT a production E2E path, NOT a real body, NOT digital life, NOT
consciousness, and NOT evidence of 通用智能. Model text and test fixtures are NOT
fact sources. Candidates produced here are never directly PUBLISHED: the
module has no publish gate, no executor, no real verifier and no resource
lease, so nothing in this module may claim real-world learning credit.

Scope: a single writer ``AdaptiveCore`` keeps bounded frames, states,
predictions, error fields, attributions, probes, repairs and proposals, and
an installed ``HypothesisSet`` of frozen competing ``HypothesisModel``
members. ``observe -> predict -> compute_error -> attribute -> propose_probe
-> settle_probe -> propose_repair -> validate_repair -> apply_validated_
candidate`` is the in-module deterministic pipeline that may change future
predictions, demonstrating that experience changes future behavior inside a
bounded, replayable, serializable candidate core. Everything is frozen,
deterministic, reversible-free, wall-clock-free and random-free; ids derive
from ``core_id`` plus a monotonic ordinal plus a canonical digest, so the
same input bytes replayed on a fresh core produce identical ids.

All ledger facts are only *referenced* through optional
``ledger_event_ref``/``ledger_event_sha256`` pairs; this module never copies
or re-implements the P1 lifecycle ledger (``p1_ledger_core.py``), never
mutates it, and never imputes hidden ground truth. A missing ledger pair is a
diagnostic-only outcome and can never serve as positive repair evidence.

Design symbols: every object is a frozen dataclass with a strict field set,
strict type/finiteness/bound validation, deep-frozen nested mappings, and
``to_dict``/``from_dict``. ``from_dict`` re-validates everything and rejects
unknown fields, unknown enum values and inconsistent cross-fields. Queries
and serialization never raise the core ``revision``; every successful write
method raises it under a single reentrant lock, and an exception leaves the
public state unchanged. Bounded stores reject an insert that would exceed the
configured ``max_history``; evidence is never silently evicted.

Retention (T3): a bounded working set plus a durable archive.  When an
``archive_path`` is configured, an insert that would exceed ``max_history``
first appends the oldest entries of that store to an append-only, hash-chained
and fsync'd ``*.archive.jsonl`` file and only then removes them from memory, so
every archived record stays addressable by its original id and is verifiable
back.  If the archive cannot be written the core refuses the write and keeps
the evidence in memory; with no archive configured the original refusal is
unchanged.  The archive stores only the core's own records -- no device, task
or environment semantics are introduced.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, field  # noqa: F401  (used by dataclasses)
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

SCHEMA_VERSION = "dn-adaptive-core-v1"
PRODUCER = "dn_adaptive_core"
_MODULE_LIMIT_MSG = (
    "module-level bounded simulation/candidate-growth core only: not production "
    "E2E, not a real body, not digital life, not consciousness, not 通用智能 evidence; "
    "candidates are never directly published and model text/fixtures are not facts"
)

_MAX_ABS = 1_000_000.0
_MAX_PREDICT = 2_000_000.0
# Numeric-explosion guardrails only (safety rails, not capability ceilings):
# count ceilings were abolished by the unbounded-growth principle; growth is
# governed by the unified storage budget (xiaomeng.neural.budget).
_NORM_TOL = 1e-9
_FLOAT_TOL = 1e-9


class AdaptiveValidationError(ValueError):
    """Strict protocol/validation error raised for every invalid input."""


# ---------------------------------------------------------------------------
# Canonical serialization (checkpoint bytes)
# ---------------------------------------------------------------------------
# T26：检查点序列化必须**与 json.dumps 逐字节相同**，但不得一次性持有 GIL。
# 实测（本机、19.06 MB 核心快照）：
#
#   实现                    墙钟      CPU      单次最长持有 GIL
#   json.dumps（一次性）    0.216 s   0.219 s  174.5 ms   ← T25 量到的最大停顿来源
#   iterencode 逐片段       1.496 s   1.297 s   16.1 ms   ← 安全但 CPU 6 倍
#   本实现（batch_items=64）0.292 s   0.266 s   23.1 ms   ← 采用
#
# 做法：按**有界的切片**调用 `json.dumps`（每个切片都是一次 C 调用，因此开销
# 与一次性序列化同级），并在容器层级递归，使任何单次调用的输出体积有界。
CANONICAL_CHUNK_BYTES = 256 * 1024
CANONICAL_BATCH_ITEMS = 64
# T27：单个 `json.dumps` 调用的输出体积上界（按"首项字节量"估计批量）。
# T26 的固定 `batch_items=64` 在"每项约 34 KB"的核心段（`errors`）上会产生
# **2.4 MB** 的单次 C 调用；实测真实 19 MB 检查点最大块 2 412 996 字节。
# 自适应批量把同一份字节切成更小的调用，拼接结果**逐字节不变**。
CANONICAL_PIECE_BYTES = 256 * 1024


def _canonical_dumps(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _canonical_iter(value: Any, batch_items: int):
    """Yield canonical JSON pieces; every `json.dumps` call is bounded."""
    if isinstance(value, Mapping):
        yield b"{"
        first = True
        for key in sorted(value):
            if not isinstance(key, str):
                raise AdaptiveValidationError(
                    "canonical serialization requires string mapping keys")
            if not first:
                yield b","
            first = False
            yield _canonical_dumps(key)
            yield b":"
            yield from _canonical_iter(value[key], batch_items)
        yield b"}"
    elif isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            yield _canonical_dumps(value)
        else:
            # 用首项的字节量估计批量，使**单次调用**的输出体积有界（见
            # `CANONICAL_PIECE_BYTES`）。拼接结果与固定批量逐字节相同。
            sample = max(len(_canonical_dumps(items[0])), 1)
            batch = max(1, min(batch_items,
                               max(1, CANONICAL_PIECE_BYTES // sample)))
            yield b"["
            first = True
            for start in range(0, len(items), batch):
                if not first:
                    yield b","
                first = False
                piece = _canonical_dumps(items[start:start + batch])
                yield piece[1:-1]
            yield b"]"
    else:
        yield _canonical_dumps(value)


def canonical_chunks(value: Any, *, chunk_bytes: int = CANONICAL_CHUNK_BYTES,
                     batch_items: int = CANONICAL_BATCH_ITEMS):
    """Yield the canonical JSON of ``value`` as bounded UTF-8 byte chunks.

    The concatenation of the yielded chunks is **byte-for-byte identical** to::

        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode("utf-8")

    (proved by ``tests/integration/test_t26_tail_latency.py`` on a real 19 MB
    production checkpoint).  The difference from `json.dumps` is that no single
    C call produces the whole 19 MB string: the container tree is walked and
    each `json.dumps` call covers at most ``batch_items`` items, so the longest
    GIL hold is bounded (measured 23 ms at ``batch_items=64`` versus 174 ms for
    one-shot `dumps`).
    """
    if not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    if not isinstance(batch_items, int) or batch_items <= 0:
        raise ValueError("batch_items must be a positive integer")
    buffer: list[bytes] = []
    pending = 0
    for piece in _canonical_iter(value, batch_items):
        buffer.append(piece)
        pending += len(piece)
        if pending >= chunk_bytes:
            yield b"".join(buffer)
            buffer = []
            pending = 0
    if buffer:
        yield b"".join(buffer)


def canonical_bytes(value: Any) -> bytes:
    """Return the canonical JSON of ``value`` as bytes (see `canonical_chunks`)."""
    return b"".join(canonical_chunks(value))


def canonical_item_bytes(value: Any, *,
                         chunk_bytes: int = CANONICAL_CHUNK_BYTES) -> bytes:
    """Canonical bytes for **one record**, cheaply.

    T27 实测：把 19 MB 核心按**记录**逐个编码时，用 `canonical_chunks(item)`
    比 `json.dumps(item)` 慢 11 倍（`probes` 段 0.457 s vs 0.040 s），因为前者
    会为每一项的每个键都发一次 C 调用。记录级数据的单条体积是有界的
    （真实 19 MB 生产检查点里最长单条 **38 083 字节**），因此这里直接一次
    `json.dumps`；只有单条超过 ``chunk_bytes`` 时才退回有界分块编码，
    避免"一条记录一次超长 C 调用"。
    """
    blob = _canonical_dumps(value)
    if len(blob) <= chunk_bytes:
        return blob
    return b"".join(canonical_chunks(value, chunk_bytes=chunk_bytes))


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _text(x: Any, name: str, optional: bool = False) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or not x.strip():
        raise AdaptiveValidationError(f"{name} must be a non-empty string")
    return x


def _text_tuple(x: Any, name: str, optional: bool = False,
                non_empty: bool = False) -> tuple[str, ...]:
    if x is None and optional:
        return ()
    if isinstance(x, (str, bytes, bytearray)):
        raise AdaptiveValidationError(f"{name} must be a sequence of strings")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise AdaptiveValidationError(f"{name} must be a sequence of strings") from exc
    if non_empty and not parts:
        raise AdaptiveValidationError(f"{name} must not be empty")
    out: list[str] = []
    for part in parts:
        out.append(_text(part, name))
    return tuple(out)


def _int(x: Any, name: str, minimum: int = 0) -> int:
    if type(x) is not int or x < minimum:
        raise AdaptiveValidationError(f"{name} must be an integer >= {minimum}")
    return x


def _bool(x: Any, name: str) -> bool:
    if type(x) is not bool:
        raise AdaptiveValidationError(f"{name} must be a bool")
    return x


def _scalar(x: Any, name: str, maximum: float = _MAX_ABS) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise AdaptiveValidationError(f"{name} must be a finite number")
    value = float(x)
    if not math.isfinite(value) or abs(value) > maximum:
        raise AdaptiveValidationError(f"{name} must be bounded finite")
    return value


def _values_map(x: Any, name: str) -> Mapping[str, float]:
    if x is None or not isinstance(x, Mapping):
        raise AdaptiveValidationError(f"{name} must be a mapping")
    out: dict[str, float] = {}
    for key, value in x.items():
        if not isinstance(key, str) or not key.strip():
            raise AdaptiveValidationError(f"{name} keys must be non-empty strings")
        out[key] = _scalar(value, f"{name}.{key}")
    if not out:
        raise AdaptiveValidationError(f"{name} must not be empty")
    return MappingProxyType(out)


def _json(x: Any) -> Any:
    if x is None or isinstance(x, (str, bool)):
        return x
    if type(x) is int:
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise AdaptiveValidationError("protocol values must be finite")
        return x
    if isinstance(x, Enum):
        return _json(x.value)
    if isinstance(x, Mapping):
        if any(not isinstance(k, str) for k in x):
            raise AdaptiveValidationError("protocol mapping keys must be strings")
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    raise AdaptiveValidationError(f"unsupported protocol value: {type(x).__name__}")


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    return x


def _map(x: Any, name: str) -> Mapping[str, Any]:
    if x is None or not isinstance(x, Mapping):
        raise AdaptiveValidationError(f"{name} must be a mapping")
    if any(not isinstance(k, str) or not k.strip() for k in x):
        raise AdaptiveValidationError(f"{name} keys must be non-empty strings")
    return _freeze(_json(x))


def _digest(x: Any) -> str:
    raw = json.dumps(_json(x), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha(x: Any, name: str, optional: bool = True) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or len(x) != 64:
        raise AdaptiveValidationError(f"{name} must be a SHA-256 hex string")
    try:
        int(x, 16)
    except ValueError as exc:
        raise AdaptiveValidationError(f"{name} must be a SHA-256 hex string") from exc
    return x


def _ledger_pair(ref: Any, sha256: Any) -> tuple[Optional[str], Optional[str]]:
    r = _text(ref, "ledger_event_ref", True)
    h = _sha(sha256, "ledger_event_sha256", True)
    if (r is None) != (h is None):
        raise AdaptiveValidationError(
            "ledger_event_ref and ledger_event_sha256 must appear together")
    return r, h


def _action_key(x: Any, name: str) -> str:
    """动作键：**两种规范形式**之一，其它一律拒绝。

    * ``^[0-9]+$``（无前导零）——核心动作序号（按动作**类型**），旧路径逐位不变；
    * ``p:<64 位小写十六进制>``——**声明的参数级动作身份**（调用方用
      `core.action_identity.canonical_action_digest` 算出的摘要）。单动作类型、
      多参数值的环境（例如文字通道的 11 个候选符号）只有这一种形式能把"这次发的
      是哪个符号"表达成一个独立的动作身份；否则一条修正只能按类型打、对所有参数
      值同时生效。

    两种形式都要求**规范**（大小写/前导零/长度不符即拒绝），因此"同一个动作"在
    任何一层都是同一个字符串，不会出现两个看似相同却不相等的键。
    """
    if not isinstance(x, str) or not x.strip():
        raise AdaptiveValidationError(f"{name} action must be a non-empty string")
    if x.isdigit() and str(int(x)) == x:
        return x
    if len(x) == 66 and x.startswith("p:") and all(
            char in "0123456789abcdef" for char in x[2:]):
        return x
    raise AdaptiveValidationError(
        f"{name} action must be either a canonical non-negative integer string "
        f"or a declared parameter identity 'p:<64 lowercase hex>'")


def _action_ref(value: Any, name: str) -> str:
    """把调用方给的动作引用规范成 :func:`_action_key` 的形式。

    整数序号规范成十进制串（旧路径逐位不变）；字符串必须是两种规范形式之一。
    """
    if isinstance(value, bool):
        raise AdaptiveValidationError(f"{name} action must not be a bool")
    if isinstance(value, int):
        if value < 0:
            raise AdaptiveValidationError(
                f"{name} action ordinal must be non-negative")
        return str(value)
    return _action_key(value, name)


def _action_value(value: Any, name: str) -> int | str:
    """预测记录里**保存**的动作值：整数形式存 int，声明身份存字符串。

    旧路径逐位不变（`_int` 的语义：整数与规范整数串都存成 int，序列化后仍是同一个
    数字），只有 `p:<64 hex>` 这种声明的参数身份才存成字符串。
    """
    if isinstance(value, bool):
        raise AdaptiveValidationError(f"{name} action must not be a bool")
    if isinstance(value, int):
        if value < 0:
            raise AdaptiveValidationError(f"{name} action must be an integer >= 0")
        return value
    key = _action_key(value, name)
    if key.isdigit():
        return int(key)
    return key


def _action_effect(x: Any, name: str) -> Mapping[str, Mapping[str, float]]:
    if not isinstance(x, Mapping) or not x:
        raise AdaptiveValidationError(f"{name} must be a non-empty mapping")
    out: dict[str, Mapping[str, float]] = {}
    for key, effects in x.items():
        action = _action_key(key, name)
        if not isinstance(effects, Mapping) or not effects:
            raise AdaptiveValidationError(
                f"{name}.{action} must be a non-empty mapping")
        dims: dict[str, float] = {}
        for dim, value in effects.items():
            d = _text(dim, "dimension")
            dims[d] = _scalar(value, f"{name}.{action}.{d}")
        out[action] = MappingProxyType(dims)
    return MappingProxyType(out)


def _parameters(x: Any, name: str) -> Mapping[str, Any]:
    params = _map(x, name)
    if "action_effect" not in params:
        raise AdaptiveValidationError(f"{name} must contain action_effect")
    ae = _action_effect(params["action_effect"], f"{name}.action_effect")
    out = dict(params)
    out["action_effect"] = ae
    return MappingProxyType(out)


def _beliefs(x: Any, member_ids: Any, name: str) -> Mapping[str, float]:
    if x is None or not isinstance(x, Mapping):
        raise AdaptiveValidationError(f"{name} must be a mapping")
    ids = set(member_ids)
    out: dict[str, float] = {}
    total = 0.0
    for key, value in x.items():
        k = _text(key, name)
        if k not in ids:
            raise AdaptiveValidationError(f"{name} key not in hypothesis ids")
        v = _scalar(value, f"{name}.{k}")
        if v < 0.0:
            raise AdaptiveValidationError(f"{name} must be non-negative")
        out[k] = v
        total += v
    if set(out) != set(ids):
        raise AdaptiveValidationError(f"{name} must cover every hypothesis id")
    if total <= 0.0:
        raise AdaptiveValidationError(f"{name} must have positive total mass")
    if abs(total - 1.0) > _NORM_TOL:
        raise AdaptiveValidationError(
            f"{name} must sum to 1 (canonical normalization, tolerance {_NORM_TOL})")
    if abs(total - 1.0) <= _NORM_TOL:
        return MappingProxyType(out)  # keep stable canonical values unchanged
    norm = {k: out[k] / total for k in out}
    return MappingProxyType(norm)


def _hyp_predictions(x: Any, name: str) -> Mapping[str, Mapping[str, float]]:
    if x is None or not isinstance(x, Mapping):
        raise AdaptiveValidationError(f"{name} must be a mapping")
    out: dict[str, Mapping[str, float]] = {}
    for hyp_id, dims in x.items():
        h = _text(hyp_id, name)
        out[h] = _values_map(dims, f"{name}.{h}")
    return MappingProxyType(out)


def _enum(x: Any, enum_cls: type, name: str):
    if isinstance(x, enum_cls):
        return x
    try:
        return enum_cls(str(x))
    except (ValueError, TypeError) as exc:
        raise AdaptiveValidationError(f"{name} is outside its value domain") from exc


def _isclose(a: float, b: float, *, tol: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)


def _entropy(weights: Mapping[str, float]) -> float:
    """Shannon entropy (natural log) over an explicit probability mapping."""
    total = 0.0
    for w in weights.values():
        if w is None or w < 0.0:
            raise AdaptiveValidationError("entropy weights must be non-negative")
        total += float(w)
    if total <= 0.0:
        raise AdaptiveValidationError("entropy weights must have positive mass")
    entropy = 0.0
    for w in weights.values():
        p = float(w) / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return entropy


def _expected_information_gain(prior: Mapping[str, float],
                               outcomes: Mapping[str, Mapping[str, float]]) -> float:
    """Deterministic expected information gain over a discrete outcome partition.

    Likelihood rule is explicit and noiseless: ``P(outcome | h) = 1`` exactly
    for the single outcome vector hypothesis ``h`` predicts, and ``0`` for
    every other vector. The outcome partition is the set of distinct predicted
    vectors across hypotheses. IG = prior entropy - expected posterior entropy,
    where the expected posterior entropy is summed over outcome cells weighted
    by their prior probability. Never uses attempts, wall time, novelty or
    reward.

    ``prior`` is the belief over the **participating** hypotheses (a member that
    honestly abstained for this action is not a participant and is not scored);
    a prior key without a predicted outcome is rejected rather than silently
    dropped, so a caller cannot quietly change the information-gain question.
    """
    if set(prior) != set(outcomes):
        raise AdaptiveValidationError(
            "information gain requires a prior over exactly the predicting "
            "hypotheses (an abstaining member is not a participant)")
    cells: dict[str, list[str]] = {}
    for hyp_id in prior:
        # Partition only by the observable outcome vector. Including the
        # hypothesis id would make every cell a singleton and inflate IG.
        key = _digest(_json(outcomes[hyp_id]))
        cells.setdefault(key, []).append(hyp_id)
    h_prior = _entropy(prior)
    expected_posterior = 0.0
    for hyp_ids in cells.values():
        p_cell = sum(float(prior[h]) for h in hyp_ids)
        if p_cell <= 0.0:
            continue
        posterior = {h: float(prior[h]) / p_cell for h in hyp_ids}
        expected_posterior += p_cell * _entropy(posterior)
    ig = h_prior - expected_posterior
    if ig < 0.0 and abs(ig) < 1e-12:
        ig = 0.0
    if ig < 0.0:
        raise AdaptiveValidationError("information gain must be non-negative")
    return ig


def _predicted_discrimination(outcomes: Mapping[str, Mapping[str, float]]) -> float:
    """Maximum pairwise max-dimension absolute difference of predicted outcomes."""
    ids = list(outcomes)
    best = 0.0
    for i in range(len(ids)):
        a = outcomes[ids[i]]
        for j in range(i + 1, len(ids)):
            b = outcomes[ids[j]]
            dims = set(a) | set(b)
            for d in dims:
                diff = abs(float(a.get(d, 0.0)) - float(b.get(d, 0.0)))
                if diff > best:
                    best = diff
    return best


def _dn_relation_kind() -> str:
    """Relation kind of the DN member, taken from the single rule module.

    Imported lazily so this module keeps its "no xiaomeng imports" property at
    import time (the module is a standalone bounded core) while still sharing
    one definition of the DN member identity.
    """
    from xiaomeng.learning.hypothesis_competition import DN_HYPOTHESIS_RELATION_KIND
    return DN_HYPOTHESIS_RELATION_KIND


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class ObservationQuality(str, Enum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNAVAILABLE = "UNAVAILABLE"


class SourceScope(str, Enum):
    SIMULATION = "simulation"
    EXTERNAL = "external"
    RUNTIME = "runtime"


class StateStatus(str, Enum):
    ACTIVE = "ACTIVE"
    UNRESOLVED = "UNRESOLVED"
    ABSTAIN = "ABSTAIN"


class HypothesisStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    SHADOW = "SHADOW"
    PUBLISHED = "PUBLISHED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"


class PredictionStatus(str, Enum):
    OPEN = "OPEN"
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    ABSTAIN = "ABSTAIN"


class Alignment(str, Enum):
    ALIGNED = "ALIGNED"
    MISALIGNED = "MISALIGNED"
    MISSING = "MISSING"


class FieldAlignment(str, Enum):
    ALIGNED = "ALIGNED"
    MISALIGNED = "MISALIGNED"
    MISSING = "MISSING"
    MIXED = "MIXED"


class AttributionLayer(str, Enum):
    OBSERVATION = "OBSERVATION"
    REPRESENTATION = "REPRESENTATION"
    PREDICTION = "PREDICTION"
    ACTION = "ACTION"


class AttributionCandidateStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    EXCLUDED = "EXCLUDED"
    UNRESOLVED = "UNRESOLVED"


class AttributionStatus(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"


class ProbeStatus(str, Enum):
    PROPOSED = "PROPOSED"
    EXECUTED = "EXECUTED"
    SETTLED = "SETTLED"
    REJECTED = "REJECTED"
    UNRESOLVED = "UNRESOLVED"


class RepairStatus(str, Enum):
    PROPOSED = "PROPOSED"
    VALIDATED = "VALIDATED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"


class ConditionSourceKind(str, Enum):
    USER = "USER"
    AGENT = "AGENT"
    VERIFIER = "VERIFIER"


class ConditionStatus(str, Enum):
    PROPOSED = "PROPOSED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class GoalProposerKind(str, Enum):
    USER = "USER"
    AGENT = "AGENT"


class GoalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    PAUSED = "PAUSED"
    EXPIRED = "EXPIRED"


# ---------------------------------------------------------------------------
# ObservationFrame
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObservationFrame:
    """Frozen observed frame; the only verified input to state advancement."""
    frame_id: str
    stream_id: str
    time_index: int
    environment_id: str
    values: Mapping[str, float]
    quality: ObservationQuality
    source_scope: SourceScope
    ledger_event_ref: Optional[str] = None
    ledger_event_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        frame_id = _text(self.frame_id, "frame_id")
        stream_id = _text(self.stream_id, "stream_id")
        environment_id = _text(self.environment_id, "environment_id")
        time_index = _int(self.time_index, "time_index")
        values = _values_map(self.values, "values")
        quality = _enum(self.quality, ObservationQuality, "quality")
        scope = _enum(self.source_scope, SourceScope, "source_scope")
        ref, sha256 = _ledger_pair(self.ledger_event_ref, self.ledger_event_sha256)
        for name, value in (("frame_id", frame_id), ("stream_id", stream_id),
                            ("time_index", time_index),
                            ("environment_id", environment_id), ("values", values),
                            ("quality", quality), ("source_scope", scope),
                            ("ledger_event_ref", ref), ("ledger_event_sha256", sha256)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"frame_id": self.frame_id, "stream_id": self.stream_id,
                "time_index": self.time_index, "environment_id": self.environment_id,
                "values": _json(self.values), "quality": self.quality.value,
                "source_scope": self.source_scope.value,
                "ledger_event_ref": self.ledger_event_ref,
                "ledger_event_sha256": self.ledger_event_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObservationFrame":
        keys = {"frame_id", "stream_id", "time_index", "environment_id", "values",
                "quality", "source_scope", "ledger_event_ref", "ledger_event_sha256"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("observation frame fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# ContinuousState
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ContinuousState:
    """Frozen state snapshot advanced only by a new ObservationFrame."""
    state_id: str
    stream_id: str
    environment_id: str
    time_index: int
    values: Mapping[str, float]
    status: StateStatus
    previous_frame_id: Optional[str] = None
    revision: int = 0

    def __post_init__(self) -> None:
        state_id = _text(self.state_id, "state_id")
        stream_id = _text(self.stream_id, "stream_id")
        environment_id = _text(self.environment_id, "environment_id")
        time_index = _int(self.time_index, "time_index")
        values = _values_map(self.values, "values")
        status = _enum(self.status, StateStatus, "status")
        previous_frame_id = _text(self.previous_frame_id, "previous_frame_id", True)
        revision = _int(self.revision, "revision")
        for name, value in (("state_id", state_id), ("stream_id", stream_id),
                            ("time_index", time_index),
                            ("environment_id", environment_id), ("values", values),
                            ("status", status),
                            ("previous_frame_id", previous_frame_id),
                            ("revision", revision)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"state_id": self.state_id, "stream_id": self.stream_id,
                "time_index": self.time_index, "environment_id": self.environment_id,
                "values": _json(self.values), "status": self.status.value,
                "previous_frame_id": self.previous_frame_id,
                "revision": self.revision}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ContinuousState":
        keys = {"state_id", "stream_id", "time_index", "environment_id", "values",
                "status", "previous_frame_id", "revision"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("continuous state fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# HypothesisModel
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HypothesisModel:
    """Frozen competing local relation model; never mutated in place.

    ``parameters["action_effect"]`` maps action (non-negative integer string)
    to ``{dimension: finite effect}``. ``predict`` is deterministic:
    ``next = current + effect`` per dimension, with ``0.0`` for a dimension
    the model does not parametrize for that action.
    """
    hypothesis_id: str
    lineage_id: str
    environment_scope: str
    relation_kind: str
    parameters: Mapping[str, Any]
    status: HypothesisStatus
    version: int = 1

    def __post_init__(self) -> None:
        hypothesis_id = _text(self.hypothesis_id, "hypothesis_id")
        lineage_id = _text(self.lineage_id, "lineage_id")
        environment_scope = _text(self.environment_scope, "environment_scope")
        relation_kind = _text(self.relation_kind, "relation_kind")
        parameters = _parameters(self.parameters, "parameters")
        status = _enum(self.status, HypothesisStatus, "status")
        version = _int(self.version, "version", 1)
        for name, value in (("hypothesis_id", hypothesis_id), ("lineage_id", lineage_id),
                            ("environment_scope", environment_scope),
                            ("relation_kind", relation_kind), ("parameters", parameters),
                            ("status", status), ("version", version)):
            object.__setattr__(self, name, value)

    @property
    def action_effect(self) -> Mapping[str, Mapping[str, float]]:
        """Return the action_effect mapping of ``parameters``."""
        return self.parameters["action_effect"]  # type: ignore[return-value]

    def predict(self, values: Mapping[str, float], action: int) -> Mapping[str, float]:
        """Deterministic ``next = current + effect`` for one action."""
        values = _values_map(values, "values")
        key = _action_ref(action, "predict")
        effects = self.action_effect.get(key)
        if effects is None:
            raise AdaptiveValidationError(
                f"action {action} is outside hypothesis {self.hypothesis_id} scope")
        out: dict[str, float] = {}
        for dim, current in values.items():
            out[dim] = _scalar(
                current + float(effects.get(dim, 0.0)), f"prediction.{dim}",
                maximum=_MAX_PREDICT)
        return MappingProxyType(out)

    def to_dict(self) -> dict[str, Any]:
        return {"hypothesis_id": self.hypothesis_id, "lineage_id": self.lineage_id,
                "environment_scope": self.environment_scope,
                "relation_kind": self.relation_kind,
                "parameters": _json(self.parameters), "status": self.status.value,
                "version": self.version}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HypothesisModel":
        keys = {"hypothesis_id", "lineage_id", "environment_scope", "relation_kind",
                "parameters", "status", "version"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("hypothesis model fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# HypothesisSet
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HypothesisSet:
    """Frozen set of at least two genuinely competing hypotheses and beliefs.

    Construction rejects sets without a deterministic probe
    input/action that makes at least two members predict differently, so a
    set is never admitted that only finds out later that it cannot
    discriminate. Beliefs are canonical-normalized to sum to 1 and, when
    already within tolerance, kept unchanged for exact round trips.
    """
    set_id: str
    members: tuple[HypothesisModel, ...]
    beliefs: Mapping[str, float]
    competition_revision: int = 0

    def __post_init__(self) -> None:
        set_id = _text(self.set_id, "set_id")
        members = tuple(self.members)
        if not members or not all(isinstance(m, HypothesisModel) for m in members):
            raise AdaptiveValidationError("members must be HypothesisModel objects")
        if len(members) < 2:
            raise AdaptiveValidationError("hypothesis set requires at least 2 members")
        ids = [m.hypothesis_id for m in members]
        if len(set(ids)) != len(ids):
            raise AdaptiveValidationError("hypothesis ids must be unique")
        for m in members:
            if m.status not in (HypothesisStatus.CANDIDATE, HypothesisStatus.SHADOW):
                raise AdaptiveValidationError(
                    "hypothesis set members must be CANDIDATE or SHADOW; "
                    "PUBLISHED/REJECTED/QUARANTINED members are not installable")
        # parameters genuinely different
        digests = [_digest({"parameters": _json(m.parameters)}) for m in members]
        if len(set(digests)) != len(digests):
            raise AdaptiveValidationError("hypothesis parameters must genuinely differ")
        # identical action domain across members
        action_sets = [set(m.action_effect) for m in members]
        if len(set(frozenset(s) for s in action_sets)) != 1:
            raise AdaptiveValidationError(
                "hypothesis members must share the same action domain")
        # at least one deterministic probe (all-dims-zero input) and action
        # discriminates at least two members
        discriminating = False
        for action_key in action_sets[0]:
            eff_by_member = {m.hypothesis_id: m.action_effect[action_key] for m in members}
            dims = set()
            for effects in eff_by_member.values():
                dims.update(effects)
            for dim in sorted(dims):
                values = {m.hypothesis_id: float(eff_by_member[m.hypothesis_id].get(dim, 0.0))
                          for m in members}
                if len(set(values.values())) >= 2:
                    discriminating = True
                    break
            if discriminating:
                break
        if not discriminating:
            raise AdaptiveValidationError(
                "hypothesis set has no deterministic probe input/action that "
                "makes at least two members predict differently")
        beliefs = _beliefs(self.beliefs, ids, "beliefs")
        competition_revision = _int(self.competition_revision, "competition_revision")
        for name, value in (("set_id", set_id), ("members", members),
                            ("beliefs", beliefs),
                            ("competition_revision", competition_revision)):
            object.__setattr__(self, name, value)

    @property
    def actions(self) -> tuple[int | str, ...]:
        """Sorted common action domain shared by every member.

        整数序号键按**数值**排序（旧行为逐位不变）；声明参数身份键
        （``p:<64 hex>``）按规范字符串排序——两种形式不会混在同一个集合里
        （``core_defaults`` 二选一建键），所以这里不存在混合排序的歧义。
        """
        keys = set(self.members[0].action_effect)
        if all(key.isdigit() for key in keys):
            return tuple(sorted(int(key) for key in keys))
        return tuple(sorted(keys))

    def member(self, hypothesis_id: str) -> Optional[HypothesisModel]:
        """Look up a hypothesis by id; ``None`` when absent."""
        for m in self.members:
            if m.hypothesis_id == hypothesis_id:
                return m
        return None

    def predictions(self, values: Mapping[str, float],
                    action: int) -> Mapping[str, Mapping[str, float]]:
        """Return every member's deterministic prediction for (values, action)."""
        values = _values_map(values, "values")
        key = _action_ref(action, "action")
        if key not in self.members[0].action_effect:
            raise AdaptiveValidationError(
                f"action {action} is outside the hypothesis set action domain")
        out: dict[str, Mapping[str, float]] = {}
        for m in self.members:
            out[m.hypothesis_id] = m.predict(values, action)
        return MappingProxyType(out)

    def to_dict(self) -> dict[str, Any]:
        return {"set_id": self.set_id,
                "members": [m.to_dict() for m in self.members],
                "beliefs": dict(self.beliefs),
                "competition_revision": self.competition_revision}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HypothesisSet":
        keys = {"set_id", "members", "beliefs", "competition_revision"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("hypothesis set fields are invalid")
        members = tuple(HypothesisModel.from_dict(m) for m in value["members"])
        return cls(value["set_id"], members, value["beliefs"],
                   value["competition_revision"])


# ---------------------------------------------------------------------------
# PredictionRecord
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PredictionRecord:
    """Frozen record keeping every competing hypothesis prediction."""
    prediction_id: str
    frame_id: str
    state_revision: int
    hypothesis_predictions: Mapping[str, Mapping[str, float]]
    # 动作引用：核心动作序号（int，旧路径逐位不变）**或**声明的参数级动作身份
    # （`p:<64 位小写十六进制>`，见 `_action_key`）。单动作类型、多参数值的环境
    # 只有后者能把"这次发的是哪个符号"记成一条独立的动作身份。
    action: int | str
    environment_id: str
    time_index: int
    status: PredictionStatus
    chosen_hypothesis_id: Optional[str] = None
    ledger_event_ref: Optional[str] = None
    ledger_event_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        prediction_id = _text(self.prediction_id, "prediction_id")
        frame_id = _text(self.frame_id, "frame_id")
        state_revision = _int(self.state_revision, "state_revision")
        action = _action_value(self.action, "action")
        environment_id = _text(self.environment_id, "environment_id")
        time_index = _int(self.time_index, "time_index")
        status = _enum(self.status, PredictionStatus, "status")
        ref, sha256 = _ledger_pair(self.ledger_event_ref, self.ledger_event_sha256)
        predictions = _hyp_predictions(self.hypothesis_predictions,
                                       "hypothesis_predictions")
        chosen = _text(self.chosen_hypothesis_id, "chosen_hypothesis_id", True)
        if chosen is not None and chosen not in predictions:
            raise AdaptiveValidationError(
                "chosen_hypothesis_id must be in hypothesis_predictions")
        if status is not PredictionStatus.ABSTAIN and not predictions:
            raise AdaptiveValidationError(
                "non-ABSTAIN prediction must carry hypothesis predictions")
        if status is PredictionStatus.ABSTAIN and (predictions or chosen is not None):
            raise AdaptiveValidationError(
                "ABSTAIN prediction must carry no predictions and no chosen hypothesis")
        for name, value in (("prediction_id", prediction_id), ("frame_id", frame_id),
                            ("state_revision", state_revision),
                            ("hypothesis_predictions", predictions), ("action", action),
                            ("environment_id", environment_id), ("time_index", time_index),
                            ("status", status), ("chosen_hypothesis_id", chosen),
                            ("ledger_event_ref", ref), ("ledger_event_sha256", sha256)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"prediction_id": self.prediction_id, "frame_id": self.frame_id,
                "state_revision": self.state_revision,
                "hypothesis_predictions": _json(self.hypothesis_predictions),
                "action": self.action, "environment_id": self.environment_id,
                "time_index": self.time_index, "status": self.status.value,
                "chosen_hypothesis_id": self.chosen_hypothesis_id,
                "ledger_event_ref": self.ledger_event_ref,
                "ledger_event_sha256": self.ledger_event_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PredictionRecord":
        keys = {"prediction_id", "frame_id", "state_revision", "hypothesis_predictions",
                "action", "environment_id", "time_index", "status",
                "chosen_hypothesis_id", "ledger_event_ref", "ledger_event_sha256"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("prediction record fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# ErrorCell / ErrorField
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ErrorCell:
    """Frozen per-dimension error cell; never fabricates a numeric residual."""
    dimension: str
    time_index: int
    environment_id: str
    relation_id: str
    alignment: Alignment
    predicted: Optional[float] = None
    observed: Optional[float] = None
    residual: Optional[float] = None
    absolute_residual: Optional[float] = None

    def __post_init__(self) -> None:
        dimension = _text(self.dimension, "dimension")
        time_index = _int(self.time_index, "time_index")
        environment_id = _text(self.environment_id, "environment_id")
        relation_id = _text(self.relation_id, "relation_id")
        alignment = _enum(self.alignment, Alignment, "alignment")
        predicted = None if self.predicted is None else _scalar(
            self.predicted, "predicted", maximum=_MAX_PREDICT)
        observed = None if self.observed is None else _scalar(
            self.observed, "observed")
        if alignment is Alignment.ALIGNED:
            if predicted is None or observed is None:
                raise AdaptiveValidationError(
                    "ALIGNED error cell requires predicted and observed")
            residual = float(observed) - float(predicted)
            absolute = abs(residual)
            if self.residual is None or not _isclose(self.residual, residual):
                raise AdaptiveValidationError(
                    "ALIGNED residual must equal observed - predicted")
            if self.absolute_residual is None or not _isclose(
                    self.absolute_residual, absolute):
                raise AdaptiveValidationError(
                    "ALIGNED absolute_residual must equal abs(residual)")
        else:
            if self.residual is not None or self.absolute_residual is not None:
                raise AdaptiveValidationError(
                    "MISALIGNED/MISSING error cells must not fabricate residuals")
            residual = None
            absolute = None
        for name, value in (("dimension", dimension), ("time_index", time_index),
                            ("environment_id", environment_id),
                            ("relation_id", relation_id), ("alignment", alignment),
                            ("predicted", predicted), ("observed", observed),
                            ("residual", residual), ("absolute_residual", absolute)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"dimension": self.dimension, "time_index": self.time_index,
                "environment_id": self.environment_id, "relation_id": self.relation_id,
                "alignment": self.alignment.value, "predicted": self.predicted,
                "observed": self.observed, "residual": self.residual,
                "absolute_residual": self.absolute_residual}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ErrorCell":
        keys = {"dimension", "time_index", "environment_id", "relation_id", "alignment",
                "predicted", "observed", "residual", "absolute_residual"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("error cell fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class ErrorField:
    """Frozen per-cell error field; total is only a derived ordering summary.

    ``to_dict`` always preserves the full ``cells``; it never keeps only the
    total.
    """
    prediction_id: str
    cells: tuple[ErrorCell, ...]
    total_absolute_residual: Optional[float] = None
    alignment_status: Optional[FieldAlignment] = None

    def __post_init__(self) -> None:
        prediction_id = _text(self.prediction_id, "prediction_id")
        cells = tuple(self.cells)
        if not cells or not all(isinstance(c, ErrorCell) for c in cells):
            raise AdaptiveValidationError("error field cells must be ErrorCell objects")
        total = sum(0.0 if c.absolute_residual is None else float(c.absolute_residual)
                    for c in cells)
        aligned = {c.alignment for c in cells}
        if aligned == {Alignment.ALIGNED}:
            field_status = FieldAlignment.ALIGNED
        elif aligned == {Alignment.MISSING}:
            field_status = FieldAlignment.MISSING
        elif aligned == {Alignment.MISALIGNED}:
            field_status = FieldAlignment.MISALIGNED
        else:
            field_status = FieldAlignment.MIXED
        if self.total_absolute_residual is None:
            total_value = total
        else:
            total_value = _scalar(self.total_absolute_residual,
                                  "total_absolute_residual")
            if total_value < 0.0 or not _isclose(total_value, total):
                raise AdaptiveValidationError(
                    "total_absolute_residual must equal the derived cell summary")
        if self.alignment_status is not None and \
                _enum(self.alignment_status, FieldAlignment, "alignment_status") \
                != field_status:
            raise AdaptiveValidationError(
                "alignment_status must equal the derived field alignment")
        for name, value in (("prediction_id", prediction_id), ("cells", cells),
                            ("total_absolute_residual", total_value),
                            ("alignment_status", field_status)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"prediction_id": self.prediction_id,
                "cells": [c.to_dict() for c in self.cells],
                "total_absolute_residual": self.total_absolute_residual,
                "alignment_status": self.alignment_status.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ErrorField":
        keys = {"prediction_id", "cells", "total_absolute_residual", "alignment_status"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("error field fields are invalid")
        cells = tuple(ErrorCell.from_dict(c) for c in value["cells"])
        return cls(value["prediction_id"], cells, value["total_absolute_residual"],
                   value["alignment_status"])


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttributionCandidate:
    """Frozen responsibility candidate for one of the four layers."""
    layer: AttributionLayer
    status: AttributionCandidateStatus
    reason: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        layer = _enum(self.layer, AttributionLayer, "layer")
        status = _enum(self.status, AttributionCandidateStatus, "status")
        reason = _text(self.reason, "reason")
        evidence_refs = _text_tuple(self.evidence_refs, "evidence_refs")
        if status is not AttributionCandidateStatus.UNRESOLVED and not evidence_refs:
            raise AdaptiveValidationError(
                "SUPPORTED/EXCLUDED attribution candidates require evidence refs")
        for name, value in (("layer", layer), ("status", status), ("reason", reason),
                            ("evidence_refs", evidence_refs)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"layer": self.layer.value, "status": self.status.value,
                "reason": self.reason, "evidence_refs": list(self.evidence_refs)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AttributionCandidate":
        keys = {"layer", "status", "reason", "evidence_refs"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("attribution candidate fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class AttributionCase:
    """Frozen attribution case; ties and missing evidence stay UNRESOLVED."""
    prediction_id: str
    candidates: tuple[AttributionCandidate, ...]
    selected_layer: Optional[AttributionLayer] = None
    status: Optional[AttributionStatus] = None
    evidence_complete: Optional[bool] = None

    def __post_init__(self) -> None:
        prediction_id = _text(self.prediction_id, "prediction_id")
        candidates = tuple(self.candidates)
        if not candidates or not all(isinstance(c, AttributionCandidate) for c in candidates):
            raise AdaptiveValidationError("attribution candidates are invalid")
        layers = [c.layer for c in candidates]
        if len(candidates) < 4 or len(set(layers)) != len(layers):
            raise AdaptiveValidationError(
                "attribution case requires exactly one candidate per layer")
        if set(layers) != {AttributionLayer.OBSERVATION, AttributionLayer.REPRESENTATION,
                           AttributionLayer.PREDICTION, AttributionLayer.ACTION}:
            raise AdaptiveValidationError(
                "attribution case must cover OBSERVATION/REPRESENTATION/PREDICTION/ACTION")
        supported = [c for c in candidates
                     if c.status is AttributionCandidateStatus.SUPPORTED]
        evidence_complete = all(
            c.status is not AttributionCandidateStatus.UNRESOLVED for c in candidates)
        selected = None
        if len(supported) == 1:
            selected = supported[0].layer
        if selected is not None and evidence_complete:
            status = AttributionStatus.RESOLVED
        else:
            status = AttributionStatus.UNRESOLVED
            selected = None
        expected_status = AttributionStatus.RESOLVED if selected is not None \
            else AttributionStatus.UNRESOLVED
        # None means the caller requests deterministic derivation; an explicit
        # enum is still checked against the candidate-derived selection.
        if self.selected_layer is not None:
            incoming_selected = _enum(self.selected_layer, AttributionLayer,
                                      "selected_layer")
            if incoming_selected is not selected:
                raise AdaptiveValidationError("selected_layer is inconsistent with "
                                              "the candidate sets")
        incoming_status = None if self.status is None else _enum(
            self.status, AttributionStatus, "status")
        if incoming_status is not None and incoming_status is not expected_status:
            raise AdaptiveValidationError("attribution status is inconsistent "
                                          "with the candidate sets")
        if self.evidence_complete is not None and \
                type(self.evidence_complete) is not bool:
            raise AdaptiveValidationError("evidence_complete must be a bool")
        if self.evidence_complete is not None and \
                self.evidence_complete != evidence_complete:
            raise AdaptiveValidationError("evidence_complete must equal the "
                                          "derived value")
        for name, value in (("prediction_id", prediction_id), ("candidates", candidates),
                            ("selected_layer", selected), ("status", status),
                            ("evidence_complete", evidence_complete)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"prediction_id": self.prediction_id,
                "candidates": [c.to_dict() for c in self.candidates],
                "selected_layer": None if self.selected_layer is None else self.selected_layer.value,
                "status": self.status.value, "evidence_complete": self.evidence_complete}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AttributionCase":
        keys = {"prediction_id", "candidates", "selected_layer", "status",
                "evidence_complete"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("attribution case fields are invalid")
        candidates = tuple(AttributionCandidate.from_dict(c) for c in value["candidates"])
        return cls(value["prediction_id"], candidates, value["selected_layer"],
                   value["status"], value["evidence_complete"])


# ---------------------------------------------------------------------------
# ProbePlan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProbePlan:
    """Frozen discriminative probe plan; nondiscriminating plans are rejected.

    ``posterior_beliefs`` / ``likelihoods`` / ``residual_samples`` /
    ``observed_outcome_sha256`` are the **evidence record of the competition**:
    they are filled in only by ``AdaptiveCore.settle_probe`` and are optional so
    that a pre-existing PROPOSED plan and every pre-existing persisted plan
    restore unchanged (``from_dict`` accepts both the old and the new key set).
    ``unresolved_reason`` is the honest reason a settlement produced no belief
    update (insufficient evidence, unaligned observation, ...), never a
    fabricated posterior.

    ``observed_frame_id`` (T19) records **which real observation frame** settled
    this probe. It is what makes an honest **replay** possible: when a member's
    binding is refreshed with a new model, its retained evidence is re-scored
    against the very observations it was originally settled with — resolved by id
    from the working set or the durable archive — instead of being discarded.
    """
    probe_id: str
    prediction_id: str
    hypothesis_ids: tuple[str, ...]
    chosen_action: int | str
    predicted_outcomes_by_hypothesis: Mapping[str, Mapping[str, float]]
    prior_beliefs: Mapping[str, float]
    expected_information_gain: float
    predicted_discrimination: float
    stop_conditions: tuple[str, ...]
    status: ProbeStatus = ProbeStatus.PROPOSED
    ledger_event_ref: Optional[str] = None
    ledger_event_sha256: Optional[str] = None
    reversible: bool = True
    posterior_beliefs: Optional[Mapping[str, float]] = None
    likelihoods: Optional[Mapping[str, float]] = None
    residual_samples: Optional[Mapping[str, int]] = None
    observed_outcome_sha256: Optional[str] = None
    unresolved_reason: Optional[str] = None
    observed_frame_id: Optional[str] = None

    def __post_init__(self) -> None:
        probe_id = _text(self.probe_id, "probe_id")
        prediction_id = _text(self.prediction_id, "prediction_id")
        hypothesis_ids = _text_tuple(self.hypothesis_ids, "hypothesis_ids")
        if len(hypothesis_ids) < 2 or len(set(hypothesis_ids)) != len(hypothesis_ids):
            raise AdaptiveValidationError(
                "probe requires at least two distinct hypothesis ids")
        action = _action_value(self.chosen_action, "chosen_action")
        outcomes = _hyp_predictions(self.predicted_outcomes_by_hypothesis,
                                    "predicted_outcomes_by_hypothesis")
        if set(outcomes) != set(hypothesis_ids):
            raise AdaptiveValidationError(
                "predicted_outcomes_by_hypothesis must cover hypothesis_ids")
        prior = _beliefs(self.prior_beliefs, hypothesis_ids, "prior_beliefs")
        stop_conditions = _text_tuple(self.stop_conditions, "stop_conditions",
                                      non_empty=True)
        status = _enum(self.status, ProbeStatus, "status")
        ref, sha256 = _ledger_pair(self.ledger_event_ref, self.ledger_event_sha256)
        reversible = _bool(self.reversible, "reversible")
        ig = _expected_information_gain(prior, outcomes)
        discrimination = _predicted_discrimination(outcomes)
        if discrimination <= 0.0:
            raise AdaptiveValidationError(
                "probe predicted_discrimination must be > 0; "
                "rejecting a nondiscriminating probe")
        if not _isclose(self.expected_information_gain, ig):
            raise AdaptiveValidationError(
                "expected_information_gain is inconsistent with the explicit "
                "formula (prior entropy - expected posterior entropy)")
        if not _isclose(self.predicted_discrimination, discrimination):
            raise AdaptiveValidationError(
                "predicted_discrimination is inconsistent with the derived value")
        if self.expected_information_gain < 0.0 or not math.isfinite(
                float(self.expected_information_gain)) or \
                not math.isfinite(float(self.predicted_discrimination)):
            raise AdaptiveValidationError(
                "information gain and discrimination must be finite and non-negative")
        posterior = None if self.posterior_beliefs is None else _beliefs(
            self.posterior_beliefs, hypothesis_ids, "posterior_beliefs")
        likelihoods = None if self.likelihoods is None else self._likelihoods(
            self.likelihoods, hypothesis_ids)
        samples = None if self.residual_samples is None else self._residual_samples(
            self.residual_samples, hypothesis_ids)
        digest = None if self.observed_outcome_sha256 is None else _sha(
            self.observed_outcome_sha256, "observed_outcome_sha256", optional=False)
        reason = None if self.unresolved_reason is None else _text(
            self.unresolved_reason, "unresolved_reason", optional=True)
        for name, value in (("probe_id", probe_id), ("prediction_id", prediction_id),
                            ("hypothesis_ids", hypothesis_ids),
                            ("chosen_action", action),
                            ("predicted_outcomes_by_hypothesis", outcomes),
                            ("prior_beliefs", prior),
                            ("expected_information_gain", ig),
                            ("predicted_discrimination", discrimination),
                            ("stop_conditions", stop_conditions), ("status", status),
                            ("ledger_event_ref", ref), ("ledger_event_sha256", sha256),
                            ("reversible", reversible),
                            ("posterior_beliefs", posterior),
                            ("likelihoods", likelihoods),
                            ("residual_samples", samples),
                            ("observed_outcome_sha256", digest),
                            ("unresolved_reason", reason)):
            object.__setattr__(self, name, value)

    @staticmethod
    def _likelihoods(x: Any, member_ids: Any) -> Mapping[str, float]:
        """Per-hypothesis log-likelihoods of the settled observation.

        Only **finite** values are stored: a zero-likelihood member is ``-inf``,
        which JSON cannot carry, so it is reported through ``unresolved_reason``
        instead of being silently clamped to an arbitrary large number. A subset
        is allowed, because an UNRESOLVED settlement may have scored only the
        hypotheses that had enough residual evidence.
        """
        if not isinstance(x, Mapping):
            raise AdaptiveValidationError("likelihoods must be a mapping")
        ids = set(member_ids)
        out: dict[str, float] = {}
        for key, value in x.items():
            k = _text(key, "likelihoods")
            if k not in ids:
                raise AdaptiveValidationError("likelihoods key not in hypothesis ids")
            number = float(value)
            if not math.isfinite(number):
                raise AdaptiveValidationError(
                    "likelihoods must be finite; a zero likelihood is reported "
                    "as unresolved_reason, not as a clamped number")
            out[k] = number
        return MappingProxyType(out)

    @staticmethod
    def _residual_samples(x: Any, member_ids: Any) -> Mapping[str, int]:
        if not isinstance(x, Mapping):
            raise AdaptiveValidationError("residual_samples must be a mapping")
        ids = set(member_ids)
        out: dict[str, int] = {}
        for key, value in x.items():
            k = _text(key, "residual_samples")
            if k not in ids:
                raise AdaptiveValidationError(
                    "residual_samples key not in hypothesis ids")
            out[k] = _int(value, f"residual_samples.{k}")
        return MappingProxyType(out)

    def to_dict(self) -> dict[str, Any]:
        return {"probe_id": self.probe_id, "prediction_id": self.prediction_id,
                "hypothesis_ids": list(self.hypothesis_ids),
                "chosen_action": self.chosen_action,
                "predicted_outcomes_by_hypothesis": _json(
                    self.predicted_outcomes_by_hypothesis),
                "prior_beliefs": dict(self.prior_beliefs),
                "expected_information_gain": self.expected_information_gain,
                "predicted_discrimination": self.predicted_discrimination,
                "stop_conditions": list(self.stop_conditions),
                "status": self.status.value,
                "ledger_event_ref": self.ledger_event_ref,
                "ledger_event_sha256": self.ledger_event_sha256,
                "reversible": self.reversible,
                "posterior_beliefs": (None if self.posterior_beliefs is None
                                      else dict(self.posterior_beliefs)),
                "likelihoods": (None if self.likelihoods is None
                                else dict(self.likelihoods)),
                "residual_samples": (None if self.residual_samples is None
                                     else dict(self.residual_samples)),
                "observed_outcome_sha256": self.observed_outcome_sha256,
                "unresolved_reason": self.unresolved_reason,
                "observed_frame_id": self.observed_frame_id}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProbePlan":
        required = {"probe_id", "prediction_id", "hypothesis_ids", "chosen_action",
                    "predicted_outcomes_by_hypothesis", "prior_beliefs",
                    "expected_information_gain", "predicted_discrimination",
                    "stop_conditions", "status", "ledger_event_ref",
                    "ledger_event_sha256", "reversible"}
        # The competition-evidence keys are optional: a plan persisted before
        # they existed restores unchanged, and an unknown key is still rejected.
        optional = {"posterior_beliefs", "likelihoods", "residual_samples",
                    "observed_outcome_sha256", "unresolved_reason",
                    "observed_frame_id"}
        if not isinstance(value, Mapping) or (required - set(value)) or \
                (set(value) - required - optional):
            raise AdaptiveValidationError("probe plan fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# RepairProposal
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RepairProposal:
    """Frozen local repair candidate; parent and history are never mutated.

    ``patch`` maps action (non-negative integer string) to
    ``{dimension: finite new effect}`` and may only touch actions/dimensions
    that already exist in the parent hypothesis. ``VALIDATED`` cannot be
    constructed directly: only ``AdaptiveCore.validate_repair`` may produce it
    (``from_dict`` restores a persisted VALIDATED proposal through a private
    boundary since loading is never a construction path).
    """
    repair_id: str
    parent_hypothesis_id: str
    parent_version: int
    patch: Mapping[str, Mapping[str, float]]
    reason_error_cells: tuple[str, ...]
    attribution_refs: tuple[str, ...]
    support_evidence_refs: tuple[str, ...]
    counterexample_evidence_refs: tuple[str, ...]
    temporal_holdout_refs: tuple[str, ...]
    environment_holdout_refs: tuple[str, ...]
    hard_negative_refs: tuple[str, ...]
    status: RepairStatus = RepairStatus.PROPOSED
    candidate_version: int = 1
    # 判据分类（可观测性）：**是哪一道判据**否掉了这个候选（例如
    # no-support-improvement / counterexample-regression / hard-negative-violation）。
    # 可选字段：旧持久化载荷没有它，还原路径必须原样接受（见 from_dict 的键集判据）。
    validation_reason: str | None = None
    _allow_validated: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._allow_validated is not None and \
                self._allow_validated is not _ALLOW_VALIDATED:
            raise AdaptiveValidationError("private restore flag is not recognized")
        repair_id = _text(self.repair_id, "repair_id")
        parent_hypothesis_id = _text(self.parent_hypothesis_id,
                                     "parent_hypothesis_id")
        parent_version = _int(self.parent_version, "parent_version", 1)
        candidate_version = _int(self.candidate_version, "candidate_version", 1)
        patch = self._validate_patch(self.patch)
        reason_error_cells = _text_tuple(self.reason_error_cells,
                                         "reason_error_cells", non_empty=True)
        attribution_refs = _text_tuple(self.attribution_refs, "attribution_refs",
                                       non_empty=True)
        support_evidence_refs = _text_tuple(self.support_evidence_refs,
                                            "support_evidence_refs", non_empty=True)
        counterexample_evidence_refs = _text_tuple(self.counterexample_evidence_refs,
                                                   "counterexample_evidence_refs",
                                                   non_empty=True)
        temporal_holdout_refs = _text_tuple(self.temporal_holdout_refs,
                                            "temporal_holdout_refs", non_empty=True)
        environment_holdout_refs = _text_tuple(self.environment_holdout_refs,
                                               "environment_holdout_refs",
                                               non_empty=True)
        hard_negative_refs = _text_tuple(self.hard_negative_refs,
                                         "hard_negative_refs", non_empty=True)
        if self.validation_reason is not None:
            if not isinstance(self.validation_reason, str)                     or not self.validation_reason.strip():
                raise AdaptiveValidationError(
                    "validation_reason must be a non-empty string or None")
        validation_reason = self.validation_reason
        status = _enum(self.status, RepairStatus, "status")
        if status is RepairStatus.VALIDATED and self._allow_validated is not _ALLOW_VALIDATED:
            raise AdaptiveValidationError(
                "VALIDATED repair can only be produced by AdaptiveCore."
                "validate_repair, never constructed directly")
        if status is RepairStatus.VALIDATED and self._allow_validated is _ALLOW_VALIDATED:
            # keep the persisted validated status through the restore boundary
            pass
        for name, value in (
                ("repair_id", repair_id), ("parent_hypothesis_id", parent_hypothesis_id),
                ("parent_version", parent_version), ("patch", patch),
                ("reason_error_cells", reason_error_cells),
                ("attribution_refs", attribution_refs),
                ("support_evidence_refs", support_evidence_refs),
                ("counterexample_evidence_refs", counterexample_evidence_refs),
                ("temporal_holdout_refs", temporal_holdout_refs),
                ("environment_holdout_refs", environment_holdout_refs),
                ("hard_negative_refs", hard_negative_refs), ("status", status),
                ("candidate_version", candidate_version)):
            object.__setattr__(self, name, value)

    @staticmethod
    def _validate_patch(x: Any) -> Mapping[str, Mapping[str, float]]:
        if not isinstance(x, Mapping) or not x:
            raise AdaptiveValidationError("patch must be a non-empty mapping")
        out: dict[str, Mapping[str, float]] = {}
        for key, dims in x.items():
            action = _action_key(key, "patch")
            if not isinstance(dims, Mapping) or not dims:
                raise AdaptiveValidationError(
                    f"patch.{action} must be a non-empty mapping")
            out_dims: dict[str, float] = {}
            for dim, value in dims.items():
                d = _text(dim, "patch dimension")
                out_dims[d] = _scalar(value, f"patch.{action}.{d}")
            out[action] = MappingProxyType(out_dims)
        return MappingProxyType(out)

    def to_dict(self) -> dict[str, Any]:
        return {"repair_id": self.repair_id,
                "parent_hypothesis_id": self.parent_hypothesis_id,
                "parent_version": self.parent_version,
                "patch": _json(self.patch),
                "reason_error_cells": list(self.reason_error_cells),
                "attribution_refs": list(self.attribution_refs),
                "support_evidence_refs": list(self.support_evidence_refs),
                "counterexample_evidence_refs": list(self.counterexample_evidence_refs),
                "temporal_holdout_refs": list(self.temporal_holdout_refs),
                "environment_holdout_refs": list(self.environment_holdout_refs),
                "hard_negative_refs": list(self.hard_negative_refs),
                "status": self.status.value,
                "candidate_version": self.candidate_version}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RepairProposal":
        keys = {"repair_id", "parent_hypothesis_id", "parent_version", "patch",
                "reason_error_cells", "attribution_refs", "support_evidence_refs",
                "counterexample_evidence_refs", "temporal_holdout_refs",
                "environment_holdout_refs", "hard_negative_refs", "status",
                "candidate_version"}
        optional = {"validation_reason"}
        if not isinstance(value, Mapping) or set(value) not in (
                set(keys), set(keys) | optional):
            raise AdaptiveValidationError("repair proposal fields are invalid")
        data = dict(value)
        if data.get("status") == RepairStatus.VALIDATED.value:
            data["_allow_validated"] = _ALLOW_VALIDATED
        return cls(**data)


_ALLOW_VALIDATED = object()


# ---------------------------------------------------------------------------
# Condition / Goal proposals
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConditionProposal:
    """Frozen condition request; AGENT proposals may only be PROPOSED."""
    condition_id: str
    source_kind: ConditionSourceKind
    claim: str
    evidence_refs: tuple[str, ...]
    required_resources: tuple[str, ...] = ()
    required_permissions: tuple[str, ...] = ()
    risk: str = "low"
    reversible: bool = True
    status: ConditionStatus = ConditionStatus.PROPOSED

    def __post_init__(self) -> None:
        condition_id = _text(self.condition_id, "condition_id")
        source_kind = _enum(self.source_kind, ConditionSourceKind, "source_kind")
        claim = _text(self.claim, "claim")
        evidence_refs = _text_tuple(self.evidence_refs, "evidence_refs",
                                    non_empty=True)
        required_resources = _text_tuple(self.required_resources,
                                         "required_resources")
        required_permissions = _text_tuple(self.required_permissions,
                                           "required_permissions")
        risk = _text(self.risk, "risk")
        reversible = _bool(self.reversible, "reversible")
        status = _enum(self.status, ConditionStatus, "status")
        if source_kind is ConditionSourceKind.AGENT and \
                status is not ConditionStatus.PROPOSED:
            raise AdaptiveValidationError(
                "AGENT conditions may only be PROPOSED; they can never be "
                "constructed or accepted as ACCEPTED")
        for name, value in (("condition_id", condition_id), ("source_kind", source_kind),
                            ("claim", claim), ("evidence_refs", evidence_refs),
                            ("required_resources", required_resources),
                            ("required_permissions", required_permissions),
                            ("risk", risk), ("reversible", reversible),
                            ("status", status)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"condition_id": self.condition_id, "source_kind": self.source_kind.value,
                "claim": self.claim, "evidence_refs": list(self.evidence_refs),
                "required_resources": list(self.required_resources),
                "required_permissions": list(self.required_permissions),
                "risk": self.risk, "reversible": self.reversible,
                "status": self.status.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ConditionProposal":
        keys = {"condition_id", "source_kind", "claim", "evidence_refs",
                "required_resources", "required_permissions", "risk", "reversible",
                "status"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("condition proposal fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class GoalProposal:
    """Frozen goal request; AGENT proposals may only be PROPOSED.

    Resource/permission requests are requests, never leases, and the goal
    carries no consciousness claim.
    """
    goal_id: str
    proposer_kind: GoalProposerKind
    description: str
    reason_refs: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    resource_request: tuple[str, ...] = ()
    permission_request: tuple[str, ...] = ()
    expected_outcomes: tuple[str, ...] = ()
    stop_conditions: tuple[str, ...] = ()
    risk: str = "low"
    status: GoalStatus = GoalStatus.PROPOSED

    def __post_init__(self) -> None:
        goal_id = _text(self.goal_id, "goal_id")
        proposer_kind = _enum(self.proposer_kind, GoalProposerKind, "proposer_kind")
        description = _text(self.description, "description")
        reason_refs = _text_tuple(self.reason_refs, "reason_refs")
        prerequisites = _text_tuple(self.prerequisites, "prerequisites")
        resource_request = _text_tuple(self.resource_request, "resource_request")
        permission_request = _text_tuple(self.permission_request,
                                         "permission_request")
        expected_outcomes = _text_tuple(self.expected_outcomes, "expected_outcomes")
        stop_conditions = _text_tuple(self.stop_conditions, "stop_conditions",
                                      non_empty=True)
        risk = _text(self.risk, "risk")
        status = _enum(self.status, GoalStatus, "status")
        if proposer_kind is GoalProposerKind.AGENT and \
                status is not GoalStatus.PROPOSED:
            raise AdaptiveValidationError(
                "AGENT goals may only be PROPOSED; the agent cannot "
                "self-accept or reach ACCEPTED through construction")
        for name, value in (("goal_id", goal_id), ("proposer_kind", proposer_kind),
                            ("description", description), ("reason_refs", reason_refs),
                            ("prerequisites", prerequisites),
                            ("resource_request", resource_request),
                            ("permission_request", permission_request),
                            ("expected_outcomes", expected_outcomes),
                            ("stop_conditions", stop_conditions), ("risk", risk),
                            ("status", status)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"goal_id": self.goal_id, "proposer_kind": self.proposer_kind.value,
                "description": self.description, "reason_refs": list(self.reason_refs),
                "prerequisites": list(self.prerequisites),
                "resource_request": list(self.resource_request),
                "permission_request": list(self.permission_request),
                "expected_outcomes": list(self.expected_outcomes),
                "stop_conditions": list(self.stop_conditions), "risk": self.risk,
                "status": self.status.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GoalProposal":
        keys = {"goal_id", "proposer_kind", "description", "reason_refs",
                "prerequisites", "resource_request", "permission_request",
                "expected_outcomes", "stop_conditions", "risk", "status"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveValidationError("goal proposal fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# Retention: bounded working set + durable hash-chained evidence archive
# ---------------------------------------------------------------------------
ARCHIVE_SCHEMA_VERSION = "dn-adaptive-core-archive-v1"
ARCHIVE_DIRNAME = "neural_archive"
ARCHIVE_FILENAME = "adaptive_core.archive.jsonl"
_ARCHIVE_MAX_RECORD_BYTES = 64 * 1024 * 1024
_ARCHIVE_REQUIRED_FIELDS = frozenset({
    "schema", "core_id", "sequence", "store", "record_id",
    "previous_record_sha256", "entry", "record_sha256"})


class AdaptiveArchiveError(AdaptiveValidationError):
    """A durable-archive step failed: the caller must not drop the evidence."""


class AdaptiveArchiveTornTailError(AdaptiveArchiveError):
    """Only the final archive record is incomplete (recoverable by truncation)."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(message)
        self.offset = offset


class AdaptiveArchiveIntegrityError(AdaptiveArchiveError):
    """The archive chain or a record hash is invalid: refuse, never misread."""


def _archive_canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AdaptiveArchiveError(
            "archive record is not canonical JSON serializable") from exc


def _archive_digest(value: Any) -> str:
    return hashlib.sha256(_archive_canonical(value)).hexdigest()


def _fsync_parent(path: str) -> bool:
    """Best-effort containing-directory fsync; False when unsupported."""
    directory = os.path.dirname(os.path.abspath(path)) or os.curdir
    if os.name == "nt":
        return False  # Windows needs FILE_FLAG_BACKUP_SEMANTICS; not assumed
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return False
    try:
        os.fsync(fd)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def default_archive_path(data_root: os.PathLike[str] | str) -> Path:
    """Return the canonical durable archive path under one subject data root."""
    return Path(data_root) / ARCHIVE_DIRNAME / ARCHIVE_FILENAME


@dataclass(frozen=True)
class ArchiveReceipt:
    """Durable receipt for one appended batch of archived records."""

    sequence_start: int
    sequence_end: int
    records: int
    first_record_sha256: str
    last_record_sha256: str
    bytes_written: int
    durable: bool = True

    def __post_init__(self) -> None:
        _int(self.sequence_start, "receipt sequence_start", 1)
        _int(self.sequence_end, "receipt sequence_end", 1)
        _int(self.records, "receipt records", 1)
        if self.sequence_end - self.sequence_start + 1 != self.records:
            raise AdaptiveArchiveError("receipt sequence range is inconsistent")
        _sha(self.first_record_sha256, "receipt first_record_sha256", False)
        _sha(self.last_record_sha256, "receipt last_record_sha256", False)
        _int(self.bytes_written, "receipt bytes_written", 1)
        if self.durable is not True:
            raise AdaptiveArchiveError("receipt durable must be true")


@dataclass(frozen=True)
class ArchiveVerification:
    """Result of re-reading and re-hashing the complete archive chain."""

    path: str
    records: int
    last_sequence: int
    last_record_sha256: Optional[str]
    torn_tail_recovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"schema": ARCHIVE_SCHEMA_VERSION, "path": self.path,
                "records": self.records, "last_sequence": self.last_sequence,
                "last_record_sha256": self.last_record_sha256,
                "torn_tail_recovered": self.torn_tail_recovered}


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit retention configuration for one adaptive core.

    ``max_history`` bounds the in-memory working set per store.  ``archive_path``
    is the durable, append-only archive that receives the oldest entries when
    the working set is full; ``None`` keeps the original refusal semantics
    ("evidence is never silently evicted").  The default is safe: a bounded
    working set with no archive configured, so nothing is written to disk and no
    insert is ever dropped.
    """

    max_history: Optional[int] = 256
    archive_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.max_history is not None:
            _int(self.max_history, "max_history", 1)
        if self.archive_path is not None:
            _text(self.archive_path, "archive_path")

    def to_dict(self) -> dict[str, Any]:
        return {"max_history": self.max_history, "archive_path": self.archive_path}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RetentionPolicy":
        keys = {"max_history", "archive_path"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise AdaptiveArchiveError("retention policy fields are invalid")
        return cls(max_history=value["max_history"],
                   archive_path=value["archive_path"])


class EvidenceArchive:
    """Append-only, hash-chained, fsync'd archive of working-set entries.

    One canonical JSON record per line::

        {"schema": "dn-adaptive-core-archive-v1", "core_id": ..., "sequence": n,
         "store": "frames", "record_id": "<original id>",
         "previous_record_sha256": "<sha of record n-1>", "entry": {...},
         "record_sha256": sha256(canonical(record without record_sha256))}

    ``record_sha256`` chains to the previous record, so editing, reordering,
    deleting or inserting any record breaks the chain and is reported as an
    integrity error.  A final line that is not newline-terminated is reported as
    a torn tail and is never silently accepted; truncating it is only allowed
    when the checkpoint-declared prefix is provably intact.  Records are only
    ever appended and are never rewritten, so an archived record stays
    addressable by its original id forever.

    ``read_only=True`` opens the same scanning algorithm on an existing file
    with a read-only ``rb`` handle: no directory is created, no file is created
    if it is missing, no torn tail is truncated, and every write entry point
    (``append``, ``recover_torn_tail``) refuses.  This is the mode an acceptance
    verifier uses to check evidence without any possibility of modifying it;
    ``create=True`` or ``auto_recover_torn_tail=True`` together with
    ``read_only=True`` is refused rather than silently downgraded.
    """

    def __init__(self, path: os.PathLike[str] | str, *, core_id: str,
                 create: bool = True,
                 expect_records: Optional[int] = None,
                 expect_head_sha256: Optional[str] = None,
                 auto_recover_torn_tail: bool = False,
                 read_only: bool = False) -> None:
        try:
            self.path = os.fsdecode(os.fspath(path))
        except TypeError as exc:
            raise AdaptiveArchiveError("archive path must be path-like") from exc
        self.core_id = _text(core_id, "core_id")
        if expect_records is not None:
            _int(expect_records, "expect_records", 0)
        if expect_head_sha256 is not None:
            _sha(expect_head_sha256, "expect_head_sha256", False)
            if not expect_records:
                raise AdaptiveArchiveError(
                    "expect_head_sha256 requires expect_records > 0")
        self._expect_records = expect_records
        self._expect_head_sha256 = expect_head_sha256
        # Strict bool: 0/1/None/strings are refused instead of being coerced,
        # so a misconfigured verifier can never silently degrade a read-only
        # check into a writable archive.
        if type(read_only) is not bool:
            raise AdaptiveArchiveError(
                "read_only must be a bool; 0/1/None/strings are refused so a "
                "misconfigured read-only check cannot open a writable archive")
        self._read_only = read_only
        self._mutex = threading.RLock()
        self._closed = False
        self._needs_reopen = False
        self._handle: Optional[Any] = None
        # The on-disk record already carries both "store" and "record_id", so
        # the id index is namespaced by store.  Several stores legitimately
        # share one id space (predictions/errors/attributions are all keyed by
        # the prediction id); keying the index by record_id alone would make
        # that legal evidence look like a duplicate and refuse to archive it.
        self._index: dict[tuple[str, str], tuple[int, int]] = {}
        self._by_id: dict[str, list[str]] = {}
        self._count = 0
        self._last_sha: Optional[str] = None
        self._size = 0
        self._torn_offset: Optional[int] = None
        self._sha_at_expect: Optional[str] = None
        self.torn_tail_recovered = False

        if self._read_only:
            # True read-only mode: never create a directory or a file, never
            # truncate.  Contradictory requests are refused, not downgraded.
            if create or auto_recover_torn_tail:
                raise AdaptiveArchiveError(
                    "read-only archives are never created or repaired; "
                    "construct them with create=False and "
                    "auto_recover_torn_tail=False")
            if not os.path.exists(self.path):
                raise AdaptiveArchiveError(f"archive does not exist: {self.path}")
            try:
                self._handle = open(self.path, "rb", buffering=0)
            except OSError as exc:
                raise AdaptiveArchiveError(
                    f"cannot read archive: {self.path}") from exc
        else:
            parent = os.path.dirname(os.path.abspath(self.path))
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError as exc:
                raise AdaptiveArchiveError(
                    f"cannot create archive directory: {parent}") from exc
            if not os.path.exists(self.path):
                if not create:
                    raise AdaptiveArchiveError(
                        f"archive does not exist: {self.path}")
                try:
                    fd = os.open(self.path,
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                except FileExistsError:
                    pass
                except OSError as exc:
                    raise AdaptiveArchiveError(
                        f"cannot create archive: {self.path}") from exc
                else:
                    os.close(fd)
                    _fsync_parent(self.path)
            try:
                self._handle = open(self.path, "a+b", buffering=0)
            except OSError as exc:
                raise AdaptiveArchiveError(
                    f"cannot open archive: {self.path}") from exc
        try:
            self._reload(allow_torn_tail=True)
            self._check_expectation()
            if self._torn_offset is not None:
                if not auto_recover_torn_tail:
                    raise AdaptiveArchiveTornTailError(
                        "archive has an incomplete final record", self._torn_offset)
                self._truncate_to(self._torn_offset)
                self.torn_tail_recovered = True
                self._reload(allow_torn_tail=False)
            self._size = os.fstat(self._handle.fileno()).st_size
        except BaseException:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None
            self._closed = True
            raise

    # -- scanning ----------------------------------------------------------------
    def _parse_record(self, body: bytes) -> Mapping[str, Any]:
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdaptiveArchiveIntegrityError(
                "archive record is not valid JSON") from exc
        if not isinstance(value, Mapping) or set(value) != _ARCHIVE_REQUIRED_FIELDS:
            raise AdaptiveArchiveIntegrityError("archive record fields are invalid")
        if value["schema"] != ARCHIVE_SCHEMA_VERSION:
            raise AdaptiveArchiveIntegrityError("archive record schema is invalid")
        if value["core_id"] != self.core_id:
            raise AdaptiveArchiveIntegrityError(
                "archive record core_id does not match this subject")
        if type(value["sequence"]) is not int or value["sequence"] < 1:
            raise AdaptiveArchiveIntegrityError("archive record sequence is invalid")
        for name in ("store", "record_id"):
            if not isinstance(value[name], str) or not value[name].strip():
                raise AdaptiveArchiveIntegrityError(
                    f"archive record {name} is invalid")
        _sha(value["previous_record_sha256"], "record previous_record_sha256", True)
        record_sha = _sha(value["record_sha256"], "record record_sha256", False)
        if not isinstance(value["entry"], Mapping):
            raise AdaptiveArchiveIntegrityError("archive record entry is invalid")
        unsigned = {key: value[key] for key in value if key != "record_sha256"}
        if _archive_digest(unsigned) != record_sha:
            raise AdaptiveArchiveIntegrityError(
                "archive record hash does not match its canonical content")
        return value

    def _reload(self, *, allow_torn_tail: bool) -> None:
        """Re-read and re-verify the whole chain, rebuilding the id index."""
        index: dict[tuple[str, str], tuple[int, int]] = {}
        by_id: dict[str, list[str]] = {}
        count = 0
        previous: Optional[str] = None
        sha_at_expect: Optional[str] = None
        self._torn_offset = None
        try:
            stream = open(self.path, "rb")
        except OSError as exc:
            self._needs_reopen = True
            raise AdaptiveArchiveError(f"cannot read archive: {self.path}") from exc
        with stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    self._torn_offset = offset
                    break
                record = self._parse_record(line[:-1])
                if record["sequence"] != count + 1:
                    raise AdaptiveArchiveIntegrityError(
                        "archive sequence is not contiguous")
                if record["previous_record_sha256"] != previous:
                    raise AdaptiveArchiveIntegrityError(
                        "archive chain does not link to the previous record")
                record_id = record["record_id"]
                key = (record["store"], record_id)
                if key in index:
                    raise AdaptiveArchiveIntegrityError(
                        "archive holds a duplicate record_id")
                index[key] = (offset, offset + len(line))
                by_id.setdefault(record_id, []).append(record["store"])
                count = record["sequence"]
                previous = record["record_sha256"]
                if count == self._expect_records:
                    sha_at_expect = previous
        if self._torn_offset is not None and not allow_torn_tail:
            raise AdaptiveArchiveTornTailError(
                "archive has an incomplete final record", self._torn_offset)
        self._index = index
        self._by_id = by_id
        self._count = count
        self._last_sha = previous
        self._sha_at_expect = sha_at_expect
        self._needs_reopen = False

    def _check_expectation(self) -> None:
        if self._expect_records is None:
            return
        if self._count < self._expect_records:
            raise AdaptiveArchiveIntegrityError(
                f"archive holds {self._count} records but the checkpoint "
                f"declares {self._expect_records}; archived evidence is missing")
        if self._expect_records and self._sha_at_expect != self._expect_head_sha256:
            raise AdaptiveArchiveIntegrityError(
                "archive chain does not match the checkpoint-declared head")

    def _truncate_to(self, offset: int) -> None:
        if self._read_only:
            raise AdaptiveArchiveError(
                "archive is read-only; truncation is refused")
        handle = self._handle
        if handle is None:
            raise AdaptiveArchiveError("archive is closed")
        try:
            handle.seek(offset)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
            handle.seek(0, os.SEEK_END)
        except OSError as exc:
            self._needs_reopen = True
            raise AdaptiveArchiveError(
                "cannot recover the archive torn tail") from exc

    # -- queries -----------------------------------------------------------------
    def _ensure_open(self) -> Any:
        if self._closed or self._handle is None:
            raise AdaptiveArchiveError("archive is closed")
        return self._handle

    @property
    def read_only(self) -> bool:
        """True when this instance can never create, append or truncate."""
        return self._read_only

    @property
    def count(self) -> int:
        with self._mutex:
            return self._count

    @property
    def last_record_sha256(self) -> Optional[str]:
        with self._mutex:
            return self._last_sha

    @property
    def last_sequence(self) -> int:
        with self._mutex:
            return self._count

    @property
    def size_bytes(self) -> int:
        with self._mutex:
            return self._size

    @property
    def record_ids(self) -> tuple[str, ...]:
        """Every archived record id in chain order (an id may span stores)."""
        with self._mutex:
            return tuple(self._by_id)

    @property
    def closed(self) -> bool:
        with self._mutex:
            return self._closed

    @property
    def needs_reopen(self) -> bool:
        with self._mutex:
            return self._needs_reopen

    def has(self, record_id: str, store: Optional[str] = None) -> bool:
        rid = _text(record_id, "record_id")
        with self._mutex:
            return self._find(rid, store) is not None

    def store_of(self, record_id: str,
                 store: Optional[str] = None) -> Optional[str]:
        rid = _text(record_id, "record_id")
        with self._mutex:
            entry = self._find(rid, store)
            return None if entry is None else entry[0]

    def _find(self, record_id: str,
              store: Optional[str]) -> Optional[tuple[str, int, int]]:
        """Locate one archived record by id, disambiguated by store.

        Without a store the id must be unambiguous: one match behaves exactly
        as before, while an id archived in several stores raises instead of
        silently returning another store's evidence.
        """
        if store is not None:
            name = _text(store, "archive store")
            span = self._index.get((name, record_id))
            return None if span is None else (name, span[0], span[1])
        names = self._by_id.get(record_id)
        if not names:
            return None
        if len(names) > 1:
            raise AdaptiveArchiveIntegrityError(
                "record id is archived in more than one store "
                f"({', '.join(sorted(names))}); the store must be given")
        span = self._index[(names[0], record_id)]
        return (names[0], span[0], span[1])

    def read(self, record_id: str,
             store: Optional[str] = None) -> Optional[Mapping[str, Any]]:
        """Return one archived entry by its original id, re-read and re-hashed."""
        rid = _text(record_id, "record_id")
        with self._mutex:
            entry = self._find(rid, store)
            if entry is None:
                return None
            handle = self._ensure_open()
            _store, start, end = entry
            try:
                handle.seek(start)
                line = handle.read(end - start)
            except OSError as exc:
                raise AdaptiveArchiveError(
                    "cannot read an archived record") from exc
            if len(line) != end - start or not line.endswith(b"\n"):
                raise AdaptiveArchiveIntegrityError(
                    "archived record is truncated or unreadable")
            record = self._parse_record(line[:-1])
            if record["record_id"] != rid or record["store"] != _store:
                raise AdaptiveArchiveIntegrityError(
                    "archived record id does not match its index entry")
            return record["entry"]

    def verify(self) -> ArchiveVerification:
        """Re-read and re-hash the complete chain; raise on tamper or torn tail."""
        with self._mutex:
            self._ensure_open()
            try:
                self._reload(allow_torn_tail=False)
            except BaseException:
                self._needs_reopen = True
                raise
            self._check_expectation()
            self._size = os.fstat(self._handle.fileno()).st_size
            return ArchiveVerification(
                path=self.path, records=self._count, last_sequence=self._count,
                last_record_sha256=self._last_sha,
                torn_tail_recovered=self.torn_tail_recovered)

    def replay(self) -> tuple[Mapping[str, Any], ...]:
        """Return every durable record in chain order after a full re-verification."""
        with self._mutex:
            self._ensure_open()
            try:
                self._reload(allow_torn_tail=False)
            except BaseException:
                self._needs_reopen = True
                raise
            self._check_expectation()
            try:
                stream = open(self.path, "rb")
            except OSError as exc:
                raise AdaptiveArchiveError("cannot replay archive") from exc
            out: list[Mapping[str, Any]] = []
            with stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        raise AdaptiveArchiveTornTailError(
                            "archive has an incomplete final record", 0)
                    out.append(self._parse_record(line[:-1]))
            return tuple(out)

    def recover_torn_tail(self) -> int:
        """Truncate only an incomplete final record, never a declared prefix."""
        with self._mutex:
            if self._read_only:
                raise AdaptiveArchiveError(
                    "archive is read-only; repair is refused")
            handle = self._ensure_open()
            self._reload(allow_torn_tail=True)
            if self._torn_offset is None:
                return self._count
            self._check_expectation()
            self._truncate_to(self._torn_offset)
            self.torn_tail_recovered = True
            self._reload(allow_torn_tail=False)
            self._size = os.fstat(handle.fileno()).st_size
            return self._count

    # -- append ------------------------------------------------------------------
    def append(self,
               entries: Sequence[tuple[str, str, Mapping[str, Any]]]) -> ArchiveReceipt:
        """Append a batch as one write + flush + fsync; durable or raise.

        The in-memory chain state advances only after ``os.fsync`` returns, so a
        caller that drops its own copy afterwards can never lose the record.
        """
        batch = tuple(entries)
        if self._read_only:
            raise AdaptiveArchiveError(
                "archive is read-only; appending is refused")
        if not batch:
            raise AdaptiveArchiveError("archive append requires at least one record")
        with self._mutex:
            handle = self._ensure_open()
            if self._needs_reopen:
                raise AdaptiveArchiveError(
                    "archive append state is uncertain; verify before writing")
            try:
                actual = os.fstat(handle.fileno()).st_size
            except OSError as exc:
                self._needs_reopen = True
                raise AdaptiveArchiveError("cannot stat archive before append") from exc
            if actual != self._size:
                self._needs_reopen = True
                raise AdaptiveArchiveError(
                    "archive changed outside this instance")
            sequence = self._count
            previous = self._last_sha
            built: list[tuple[str, str, int, str, bytes]] = []
            for store, record_id, entry in batch:
                store_name = _text(store, "archive store")
                record_name = _text(record_id, "archive record_id")
                key = (store_name, record_name)
                if key in self._index or any(
                        item[0] == store_name and item[1] == record_name
                        for item in built):
                    raise AdaptiveArchiveIntegrityError(
                        "record_id is already archived; refusing to duplicate evidence")
                if not isinstance(entry, Mapping):
                    raise AdaptiveArchiveError("archive entry must be a mapping")
                sequence += 1
                unsigned = {
                    "schema": ARCHIVE_SCHEMA_VERSION, "core_id": self.core_id,
                    "sequence": sequence, "store": store_name,
                    "record_id": record_name,
                    "previous_record_sha256": previous,
                    "entry": {key: entry[key] for key in entry},
                }
                record = dict(unsigned)
                record["record_sha256"] = _archive_digest(unsigned)
                chunk = _archive_canonical(record) + b"\n"
                if len(chunk) > _ARCHIVE_MAX_RECORD_BYTES:
                    raise AdaptiveArchiveError(
                        "archive record exceeds the maximum record size")
                built.append((store_name, record_name, sequence,
                              record["record_sha256"], chunk))
                previous = record["record_sha256"]
            payload = b"".join(item[4] for item in built)
            try:
                written = handle.write(payload)
                if written != len(payload):
                    raise AdaptiveArchiveError("archive write was incomplete")
                handle.flush()
                os.fsync(handle.fileno())
            except AdaptiveArchiveError:
                self._needs_reopen = True
                raise
            except OSError as exc:
                self._needs_reopen = True
                raise AdaptiveArchiveError(
                    "archive append, flush or fsync failed") from exc
            offset = actual
            for store_name, record_name, seq, sha, chunk in built:
                self._index[(store_name, record_name)] = (offset, offset + len(chunk))
                names = self._by_id.setdefault(record_name, [])
                if store_name not in names:
                    names.append(store_name)
                offset += len(chunk)
            self._count = sequence
            self._last_sha = previous
            self._size = actual + len(payload)
            return ArchiveReceipt(
                sequence_start=built[0][2], sequence_end=built[-1][2],
                records=len(built), first_record_sha256=built[0][3],
                last_record_sha256=built[-1][3], bytes_written=len(payload))

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            handle = self._handle
            self._handle = None
            self._closed = True
            error: Optional[BaseException] = None
            if handle is not None:
                if self._read_only:
                    # Nothing was ever written through a read-only instance, so
                    # there is nothing to flush or fsync; an `rb` handle cannot
                    # fsync on every platform (Windows raises EINVAL).
                    try:
                        handle.close()
                    except OSError as exc:
                        error = AdaptiveArchiveError("archive close failed")
                        error.__cause__ = exc
                else:
                    try:
                        handle.flush()
                        os.fsync(handle.fileno())
                    except OSError as exc:
                        error = AdaptiveArchiveError("archive close fsync failed")
                        error.__cause__ = exc
                    finally:
                        try:
                            handle.close()
                        except OSError as exc:
                            if error is None:
                                error = AdaptiveArchiveError("archive close failed")
                                error.__cause__ = exc
            if error is not None:
                raise error

    def __enter__(self) -> "EvidenceArchive":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# AdaptiveCore
# ---------------------------------------------------------------------------
class AdaptiveCore:
    """Bounded deterministic single-writer adaptive core.

    All internal mutable state lives behind one write funnel (``_lock``); a
    successful write method raises ``revision`` and any raised exception
    leaves the public state unchanged. Queries and serialization never raise
    a revision.
    """

    SCHEMA = SCHEMA_VERSION

    def __init__(self, *, core_id: str = "dn-adaptive-v1", max_history: int | None = 256,
                 max_hypotheses: int | None = 16,
                 archive_path: os.PathLike[str] | str | None = None) -> None:
        self.core_id = _text(core_id, "core_id")
        # None = unbounded (growth governed by the unified storage budget);
        # an explicit positive integer keeps the original bounded behavior.
        if max_history is not None:
            max_history = _int(max_history, "max_history", 1)
        if max_hypotheses is not None:
            max_hypotheses = _int(max_hypotheses, "max_hypotheses", 2)
        self.max_history = max_history
        self.max_hypotheses = max_hypotheses
        # Retention is explicit configuration, never inferred from the machine:
        # a bounded working set plus an optional durable archive.  Without an
        # archive the original over-capacity refusal is unchanged.
        self._archive_path: Optional[str] = (
            None if archive_path is None else os.fsdecode(os.fspath(archive_path)))
        if self._archive_path is not None:
            _text(self._archive_path, "archive_path")
        self._archive: Optional[EvidenceArchive] = None
        self._archive_declared: Optional[tuple[int, Optional[str]]] = None
        self._archived_records = 0
        self._archived_head_sha256: Optional[str] = None
        self._state_ordinal = 0
        self._revision = 0
        self._ordinal = 0
        self._frames: dict[str, ObservationFrame] = {}
        self._states: dict[str, ContinuousState] = {}
        self._current_state_id: Optional[str] = None
        self._current_frame_id: Optional[str] = None
        # Latest state per observation context.  This lets the one subject
        # move between real environments while preserving each context's
        # monotonic clock and causal predecessor.
        self._stream_cursors: dict[tuple[str, str], tuple[str, str, int]] = {}
        self._hypothesis_set: Optional[HypothesisSet] = None
        # 假设竞争的证据状态（T16）：
        # - `_member_predictors` 把某个成员绑定到"由别处拓扑给出预测"的只读前向
        #   （DN 计算子图）。它是**运行时绑定**，不序列化：被绑定的参数留在 DN 里，
        #   本核心不持有第二套参数。
        # - `_hypothesis_stats` 保存每个成员**自己**的残差充分统计量（按维的条数与
        #   Σr²），这是似然里唯一的尺度来源；它不是可学习参数，只是证据汇总。
        self._member_predictors: dict[str, Any] = {}
        self._hypothesis_stats: dict[str, Any] = {}
        # 最近一次"成员绑定刷新 → 用新模型重放保留经历"的如实记录（T19）。
        self._dn_replay_report: dict[str, Any] = {}
        self._predictions: dict[str, PredictionRecord] = {}
        self._errors: dict[str, ErrorField] = {}
        self._attributions: dict[str, AttributionCase] = {}
        self._probes: dict[str, ProbePlan] = {}
        self._repairs: dict[str, RepairProposal] = {}
        self._repair_trace: dict[str, str] = {}
        # M-G4 falsification deny registry: quarantined schema models with
        # their action_effect digests; an identical re-proposal is rejected
        # (the structural-oscillation guard -- a falsified effect cannot
        # immediately reopen the table it lost).
        self._quarantined: dict[str, dict[str, Any]] = {}
        self._conditions: dict[str, ConditionProposal] = {}
        self._goals: dict[str, GoalProposal] = {}
        self._lock = threading.RLock()

    # -- low-level write funnel -------------------------------------------------
    def _revision_next(self) -> int:
        self._revision += 1
        return self._revision

    def _new_id(self, kind: str, payload: Any = None) -> str:
        ordinal = self._ordinal + 1
        digest = _digest({"core_id": self.core_id, "kind": kind,
                          "ordinal": ordinal, "payload": payload})
        self._ordinal = ordinal
        return f"{self.core_id}:{kind}:{ordinal}:{digest}"

    def _put(self, store: dict[str, Any], key: str, value: Any, *,
             kind: Optional[str] = None, archive: bool = True) -> None:
        """Insert under the bounded working set, archiving before any drop.

        When the store is full and a durable archive is configured, the oldest
        entries are appended to the archive (write -> flush -> fsync) and only
        then removed from memory.  If archiving fails the exception propagates
        and nothing is dropped; with no archive configured the original
        "evidence is never silently evicted" refusal is unchanged.
        """
        if (self.max_history is not None and key not in store
                and len(store) >= self.max_history):
            if archive and self._archive_path is not None:
                self._archive_overflow(store, kind)
            if len(store) >= self.max_history:
                raise AdaptiveValidationError(
                    f"store capacity exceeded (max_history={self.max_history}); "
                    "evidence is never silently evicted")
        store[key] = value

    # -- retention / durable archive ---------------------------------------------
    @property
    def archive_path(self) -> Optional[str]:
        """Configured durable archive path, or None when retention has no archive."""
        with self._lock:
            return self._archive_path

    @property
    def retention_policy(self) -> RetentionPolicy:
        with self._lock:
            return RetentionPolicy(max_history=self.max_history,
                                   archive_path=self._archive_path)

    def attach_archive(self, path: os.PathLike[str] | str, *,
                       expect_records: Optional[int] = None,
                       expect_head_sha256: Optional[str] = None) -> "AdaptiveCore":
        """Attach and verify the durable archive that receives evicted entries.

        Raises ``AdaptiveArchiveError`` when the archive cannot be opened or its
        hash chain does not match; the previous archive (if any) stays attached.
        """
        with self._lock:
            archive = EvidenceArchive(
                path, core_id=self.core_id, create=True,
                expect_records=expect_records,
                expect_head_sha256=expect_head_sha256)
            previous = self._archive
            self._archive = archive
            self._archive_path = archive.path
            self._archive_declared = (archive.count, archive.last_record_sha256)
            self._archived_records = archive.count
            self._archived_head_sha256 = archive.last_record_sha256
            self._revision_next()
            if previous is not None and previous is not archive:
                previous.close()
        return self

    def verify_archive(self) -> Optional[ArchiveVerification]:
        """Re-verify the durable archive; None when no archive is configured."""
        with self._lock:
            if self._archive_path is None:
                return None
            return self._open_archive().verify()

    def recover_archive_torn_tail(self) -> Optional[int]:
        """Drop only an incomplete final archive record; None without an archive.

        Refuses (``AdaptiveArchiveIntegrityError``) whenever truncating would
        remove evidence the checkpoint already declares as durable.
        """
        with self._lock:
            if self._archive_path is None:
                return None
            return self._open_archive().recover_torn_tail()

    def close(self) -> None:
        """Release the durable archive handle; the core stays usable.

        The archive path and its declared prefix are retained, so the next
        archive operation reopens and re-verifies the same chain.
        """
        with self._lock:
            archive = self._archive
            self._archive = None
            if archive is not None:
                archive.close()

    def archive_status(self) -> Mapping[str, Any]:
        """Non-destructive retention diagnostics (no archive scan)."""
        with self._lock:
            return MappingProxyType({
                "max_history": self.max_history,
                "archive_path": self._archive_path,
                "archive_open": self._archive is not None,
                "archived_records": self._archived_records,
                "archived_head_sha256": self._archived_head_sha256,
                "working_set": {name: len(store) for name, store in self._stores()},
            })

    def _stores(self) -> tuple[tuple[str, dict[str, Any]], ...]:
        return (("frames", self._frames), ("states", self._states),
                ("predictions", self._predictions), ("errors", self._errors),
                ("attributions", self._attributions), ("probes", self._probes),
                ("repairs", self._repairs), ("conditions", self._conditions),
                ("goals", self._goals))

    def _open_archive(self) -> EvidenceArchive:
        if self._archive is not None:
            return self._archive
        if self._archive_path is None:
            raise AdaptiveArchiveError("no durable archive is configured")
        declared_records, declared_head = self._archive_declared or (0, None)
        # auto_recover_torn_tail is safe here: a torn final record is only
        # truncated after the checkpoint-declared prefix is proven intact, so
        # acknowledged evidence can never be discarded by the recovery.
        archive = EvidenceArchive(
            self._archive_path, core_id=self.core_id, create=True,
            expect_records=declared_records, expect_head_sha256=declared_head,
            auto_recover_torn_tail=True)
        self._archive = archive
        self._archived_records = archive.count
        self._archived_head_sha256 = archive.last_record_sha256
        return archive

    def _archived_record(self, record_id: str,
                         store: Optional[str] = None) -> Optional[Mapping[str, Any]]:
        """Read one archived entry by its original id (None when unknown).

        ``store`` selects the store the id belongs to; several stores share one
        id space (predictions/errors/attributions are keyed by the prediction
        id), so a caller that knows the store always passes it.
        """
        if self._archive_path is None:
            return None
        return self._open_archive().read(record_id, store)

    def _archive_has(self, record_id: str, store: Optional[str] = None) -> bool:
        if self._archive_path is None:
            return False
        return self._open_archive().has(record_id, store)

    @staticmethod
    def _eviction_order(store: dict[str, Any], kind: Optional[str]) -> list[str]:
        """Oldest-first eviction order; live OPEN predictions go last.

        An OPEN prediction is still live causal state, so it is kept in the
        working set as long as any settled record remains available to archive.
        """
        keys = list(store)
        if kind != "predictions":
            return keys
        settled = [key for key in keys
                   if store[key].status is not PredictionStatus.OPEN]
        open_keys = [key for key in keys
                     if store[key].status is PredictionStatus.OPEN]
        return settled + open_keys

    def _archive_overflow(self, store: dict[str, Any],
                          kind: Optional[str]) -> None:
        """Archive the oldest entries of one full store, then drop them."""
        if kind is None:
            raise AdaptiveArchiveError(
                "retention archiving requires the store kind; refusing to drop "
                "evidence")
        archive = self._open_archive()
        need = len(store) - self.max_history + 1
        victims = self._eviction_order(store, kind)[:need]
        fresh: list[tuple[str, str, Mapping[str, Any]]] = []
        for key in victims:
            payload = _json(store[key].to_dict())
            existing = archive.read(key, kind)
            if existing is not None:
                # An append that became durable but whose in-memory drop was
                # lost to a crash is already archived: never write it twice.
                if _archive_digest(existing) != _archive_digest(payload):
                    raise AdaptiveArchiveIntegrityError(
                        "archive already holds a different record under this id; "
                        "refusing to overwrite evidence")
                continue
            fresh.append((kind, key, payload))
        if fresh:
            archive.append(fresh)
        for key in victims:  # only after the batch is durable
            del store[key]
        self._archived_records = archive.count
        self._archived_head_sha256 = archive.last_record_sha256

    @property
    def revision(self) -> int:
        """Current write revision (queries never raise it)."""
        with self._lock:
            return self._revision

    def restore_from_dict(self, value: Mapping[str, Any]) -> "AdaptiveCore":
        """Restore this live core in place from a validated checkpoint.

        Runtime components keep references to the subject core.  Replacing the
        object during crash recovery would split those references and create
        more than one apparent subject.  Parse the checkpoint into an isolated
        core first, then copy its complete state under this core's lock.
        """
        restored = type(self).from_dict(value)
        if restored.core_id != self.core_id:
            raise AdaptiveValidationError(
                "checkpoint core_id does not match the live subject identity")
        with self._lock:
            self.max_history = restored.max_history
            self.max_hypotheses = restored.max_hypotheses
            self._revision = restored._revision
            self._ordinal = restored._ordinal
            self._frames = restored._frames
            self._states = restored._states
            self._current_state_id = restored._current_state_id
            self._current_frame_id = restored._current_frame_id
            self._hypothesis_set = restored._hypothesis_set
            self._predictions = restored._predictions
            self._errors = restored._errors
            self._attributions = restored._attributions
            self._probes = restored._probes
            self._repairs = restored._repairs
            self._repair_trace = restored._repair_trace
            # Preserve the falsification quarantine across in-place recovery.
            # Dropping this registry would allow an identical rejected model
            # to be proposed immediately after restart, defeating the
            # structural-oscillation guard encoded in the checkpoint.
            self._quarantined = restored._quarantined
            self._hypothesis_stats = restored._hypothesis_stats
            self._conditions = restored._conditions
            self._goals = restored._goals
            self._stream_cursors = restored._stream_cursors
            self._state_ordinal = restored._state_ordinal
            # Retention: a durable archive this live core already owns must
            # never be dropped by restoring an older snapshot, and a snapshot
            # that names a different archive is refused rather than merged.
            if restored._archive_path is None:
                pass
            elif (self._archive_path is None
                  or self._archive_path == restored._archive_path):
                self._archive_path = restored._archive_path
                self._archive_declared = restored._archive_declared
                if self._archive is not None:
                    # The open archive is authoritative: it may already hold
                    # more durable records than the snapshot declares.
                    self._archived_records = self._archive.count
                    self._archived_head_sha256 = self._archive.last_record_sha256
                else:
                    self._archived_records = restored._archived_records
                    self._archived_head_sha256 = restored._archived_head_sha256
            else:
                raise AdaptiveArchiveError(
                    "checkpoint archive path does not match the live subject "
                    "archive; refusing to split one subject's evidence")
        return self

    # -- observation -------------------------------------------------------------
    def observe(self, frame: ObservationFrame | Mapping[str, Any], *,
                allow_context_switch: bool = False) -> ContinuousState:
        """Advance the current state from exactly one new ObservationFrame.

        The first frame builds the state; later frames must stay in the same
        stream/environment and strictly increase ``time_index``. COMPLETE
        quality yields ACTIVE, PARTIAL/UNAVAILABLE yields UNRESOLVED and
        therefore cannot drive deterministic prediction learning.
        """
        with self._lock:
            if not isinstance(frame, ObservationFrame):
                if not isinstance(frame, Mapping):
                    raise AdaptiveValidationError(
                        "frame must be an ObservationFrame or strict mapping")
                frame = ObservationFrame.from_dict(frame)
            if self._current_state_id is None:
                previous_frame_id = None
            else:
                previous = self._states[self._current_state_id]
                same_context = (
                    frame.stream_id == previous.stream_id and
                    frame.environment_id == previous.environment_id)
                if not same_context and not allow_context_switch:
                    raise AdaptiveValidationError(
                        "observation crosses stream or environment; rejected")
                if not same_context:
                    if any(record.status is PredictionStatus.OPEN
                           for record in self._predictions.values()):
                        raise AdaptiveValidationError(
                            "cannot switch observation context while a "
                            "prediction is open")
                    cursor = self._stream_cursors.get(
                        (frame.stream_id, frame.environment_id))
                    if cursor is not None and frame.time_index <= cursor[2]:
                        raise AdaptiveValidationError(
                            "observation time_index must strictly increase "
                            "within a stream/environment; backwards time "
                            "rejected")
                    previous_frame_id = None if cursor is None else cursor[1]
                elif frame.time_index <= previous.time_index:
                    raise AdaptiveValidationError(
                        "observation time_index must strictly increase within "
                        "a stream/environment; backwards time rejected")
                elif same_context:
                    previous_frame_id = self._current_frame_id
            if frame.frame_id in self._frames or self._archive_has(
                    frame.frame_id, "frames"):
                raise AdaptiveValidationError(
                    "frame_id already exists; evidence cannot be overwritten")
            status = StateStatus.ACTIVE if frame.quality is ObservationQuality.COMPLETE \
                else StateStatus.UNRESOLVED
            state = ContinuousState(
                state_id=self._new_id("state"),
                stream_id=frame.stream_id,
                environment_id=frame.environment_id,
                time_index=frame.time_index,
                values=frame.values,
                status=status,
                previous_frame_id=previous_frame_id,
                # Monotonic across the whole life of the subject, so a bounded
                # working set never reuses a state revision.
                revision=self._state_ordinal)
            self._put(self._frames, frame.frame_id, frame, kind="frames")
            self._put(self._states, state.state_id, state, kind="states")
            self._state_ordinal += 1
            self._current_state_id = state.state_id
            self._current_frame_id = frame.frame_id
            self._stream_cursors[(frame.stream_id, frame.environment_id)] = (
                state.state_id, frame.frame_id, frame.time_index)
            self._revision_next()
            return state

    def observe_context(self, frame: ObservationFrame | Mapping[str, Any]) -> ContinuousState:
        """Observe one frame while explicitly switching the subject context.

        The core remains the sole state owner.  Context switching is only
        allowed when no prediction is open, and each stream/environment keeps
        an independent monotonic cursor.  The ordinary :meth:`observe` path
        remains strict for callers that require one uninterrupted stream.
        """
        return self.observe(frame, allow_context_switch=True)

    def next_time_index(self, stream_id: str, environment_id: str) -> int:
        """Return the next durable time index for one observation context."""
        stream_id = _text(stream_id, "stream_id")
        environment_id = _text(environment_id, "environment_id")
        with self._lock:
            cursor = self._stream_cursors.get((stream_id, environment_id))
            return 0 if cursor is None else cursor[2] + 1

    # -- hypothesis set ----------------------------------------------------------
    def install_hypothesis_set(self, hypothesis_set: HypothesisSet | Mapping[str, Any]) -> None:
        """Install a legal set of at least two competing members.

        ``PUBLISHED``/``REJECTED``/``QUARANTINED`` members are rejected and no
        member is ever flipped to PUBLISHED by this module.
        """
        with self._lock:
            if isinstance(hypothesis_set, HypothesisSet):
                hs = hypothesis_set
            elif isinstance(hypothesis_set, Mapping):
                hs = HypothesisSet.from_dict(hypothesis_set)
            else:
                raise AdaptiveValidationError(
                    "hypothesis_set must be a HypothesisSet or strict mapping")
            if len(hs.members) < 2:
                raise AdaptiveValidationError(
                    "a hypothesis set requires at least 2 competitors")
            if (self.max_hypotheses is not None
                    and len(hs.members) > self.max_hypotheses):
                raise AdaptiveValidationError(
                    f"hypothesis set exceeds max_hypotheses={self.max_hypotheses}")
            for m in hs.members:
                if m.status not in (HypothesisStatus.CANDIDATE, HypothesisStatus.SHADOW):
                    raise AdaptiveValidationError(
                        "cannot install PUBLISHED/REJECTED/QUARANTINED members; "
                        "nothing in this module publishes hypotheses")
            self._hypothesis_set = hs
            # 成员被整体替换后，旧的残差统计不再属于任何一个现存成员：如实清掉，
            # 而不是把另一个模型的残差算到新成员头上。
            known = {member.hypothesis_id for member in hs.members}
            self._hypothesis_stats = {
                hid: stats for hid, stats in self._hypothesis_stats.items()
                if hid in known}
            self._member_predictors = {
                hid: predictor for hid, predictor in self._member_predictors.items()
                if hid in known}
            self._revision_next()

    # -- hypothesis competition (T16) ---------------------------------------------
    def attach_member_predictor(self, hypothesis_id: str, predictor: Any) -> None:
        """Bind one hypothesis member to a read-only external forward.

        The member's prediction then comes from that forward (for the DN member:
        ``ComputeSubgraph.predict_with_action``), so the parameters stay in the
        owning topology and are **not** copied into the hypothesis object. The
        binding is runtime-only and is never serialized. Passing ``None``
        detaches it, after which the member falls back to its own
        ``HypothesisModel.predict``.
        """
        with self._lock:
            hid = _text(hypothesis_id, "hypothesis_id")
            if self._hypothesis_set is None or self._hypothesis_set.member(hid) is None:
                raise AdaptiveValidationError(
                    f"cannot bind a predictor to unknown hypothesis {hid!r}")
            if predictor is None:
                self._member_predictors.pop(hid, None)
            else:
                self._member_predictors[hid] = predictor
            self._revision_next()

    def attach_dn_hypothesis(self, binding: Any, *, hypothesis_id: str,
                             environment_scope: str = "shared-observation",
                             lineage_id: str = "dn-subgraph-forward",
                             version: int = 1) -> HypothesisSet:
        """Add or refresh a DN member and bind its prediction to the DN topology.

        The member's stored parameters are only **identity and shape** (relation
        kind, action domain, output width, graph revision); they contain no
        weight, basis, bias or any other learnable value. The prediction itself
        is produced by ``binding`` (a
        ``hypothesis_competition.DNHypothesisBinding``), so the DN's parameters
        live in the DN and nowhere else. Existing members and their beliefs are
        preserved; the DN member enters with equal belief among the members and
        then has to earn it from evidence like everyone else.

        Refreshing an existing DN member keeps its belief but **re-scores its evidence
        with the new model** instead of discarding it: a refreshed binding may point
        at a grown graph (or at a graph restored after a restart), and the old
        residuals would then describe a different model. Replaying the retained
        settled transitions keeps the member's sample count comparable with every
        other member while its residuals still describe the **current** model, and
        it introduces no tunable constant (see `_replay_member_residuals`).
        """
        with self._lock:
            hid = _text(hypothesis_id, "hypothesis_id")
            scope = _text(environment_scope, "environment_scope")
            lineage = _text(lineage_id, "lineage_id")
            version = _int(version, "version", 1)
            subgraph = getattr(binding, "subgraph", None)
            shape = getattr(subgraph, "shape", None)
            if shape is None:
                raise AdaptiveValidationError(
                    "dn hypothesis binding must expose a compute subgraph shape")
            domain = tuple(getattr(binding, "action_domain", ()))
            if not domain:
                raise AdaptiveValidationError(
                    "dn hypothesis binding must declare an action domain")
            # 动作**键**：绑定声明了 `action_keys`（声明的参数级身份）时就用它们，
            # 否则按动作类型序号建键（旧路径逐位不变）。假设集硬校验"成员共享同一
            # 动作域"，所以 DN 成员的键必须与创世成员**同一批**——只改一侧会让域
            # 变成 [0]，把预测推向 "outside the hypothesis set action domain"。
            declared_action_keys = getattr(binding, "action_keys", None)
            if declared_action_keys is None:
                action_keys = tuple(str(index) for index in range(len(domain)))
            else:
                action_keys = tuple(str(key) for key in declared_action_keys)
                if not action_keys or len(set(action_keys)) != len(action_keys):
                    raise AdaptiveValidationError(
                        "dn hypothesis binding action_keys must be non-empty "
                        "and unique")
            dims = self._member_dimension_names()
            if dims is None:
                # 没有既有成员可供对齐维度名时，用 DN 自己的输出宽度命名
                # （`dn_dimension_names` 的既有规则，与观察空间同一套名字）。
                from xiaomeng.neural.dual_prediction import dn_dimension_names
                dims = dn_dimension_names(int(shape.output_dim))
            zero_effects = {
                key: {dim: 0.0 for dim in dims}
                for key in action_keys
            }
            revision = getattr(getattr(subgraph, "graph", None), "revision", None)
            member = HypothesisModel(
                hypothesis_id=hid,
                lineage_id=lineage,
                environment_scope=scope,
                relation_kind=_dn_relation_kind(),
                parameters={
                    "action_effect": zero_effects,
                    "prediction_source": "compute-subgraph-forward",
                    "action_domain": list(domain),
                    "output_dim": int(shape.output_dim),
                    "input_dim": int(shape.input_dim),
                    "action_channels": int(shape.action_channels),
                    "graph_revision": None if revision is None else int(revision),
                },
                status=HypothesisStatus.CANDIDATE,
                version=version,
            )
            current = self._hypothesis_set
            if current is None:
                raise AdaptiveValidationError(
                    "install a hypothesis set before attaching a dn member")
            members = tuple(m for m in current.members if m.hypothesis_id != hid) + (member,)
            beliefs = dict(current.beliefs)
            if current.member(hid) is None:
                # 新成员**同权**入场：既有成员按比例让出 1/n 的信念份额，新成员拿
                # 1/n。给 0 会让它在第一次结算前永远不可能被选中（也就永远拿不到
                # 证据），那等于我们替证据做了决定。
                share = 1.0 / len(members)
                total = sum(float(current.beliefs.get(m.hypothesis_id, 0.0))
                            for m in members if m.hypothesis_id != hid)
                if total <= 0.0:
                    beliefs = {m.hypothesis_id: share for m in members}
                else:
                    beliefs = {
                        m.hypothesis_id: (share if m.hypothesis_id == hid else
                                          float(current.beliefs.get(
                                              m.hypothesis_id, 0.0)) / total
                                          * (1.0 - share))
                        for m in members}
            else:
                beliefs.setdefault(hid, 0.0)
                total = sum(beliefs[member.hypothesis_id] for member in members)
                if total <= 0.0:
                    beliefs = {m.hypothesis_id: 1.0 / len(members) for m in members}
                else:
                    beliefs = {m.hypothesis_id:
                               float(beliefs.get(m.hypothesis_id, 0.0)) / total
                               for m in members}
            new_set = HypothesisSet(
                set_id=current.set_id,
                members=members,
                beliefs=beliefs,
                competition_revision=current.competition_revision,
            )
            self._hypothesis_set = new_set
            self._member_predictors[hid] = binding
            replayed = self._replay_member_residuals(hid, binding)
            if replayed is None:
                # 没有任何可重放的已结算经历：旧残差描述的是另一个模型，如实清掉
                # （绝不把别的模型的残差算到新绑定头上）。
                self._hypothesis_stats.pop(hid, None)
            else:
                self._hypothesis_stats[hid] = replayed
            self._revision_next()
            return new_set

    def _replay_member_residuals(self, hypothesis_id: str,
                                 binding: Any) -> Optional[Any]:
        """用**新模型**对保留的已结算经历重新打分（replay），不丢弃证据。

        **这个方法是竞争公平性的关键**（见
        `docs/architecture/G2精确化与DN证据被反复清零-20260909.md`）：刷新一个成员的
        绑定（DN 的计算图被生长改写、或重启后重新登记）时，旧残差描述的是**另一个
        模型**；若直接清零，该成员的样本数会远少于其它成员，而似然用的是它自己的
        ``n_h``——样本少的一方被**系统性**惩罚（实测 420 次转移里 420/420/20）。

        规则（不含任何可调常数）：

        1. 取**保留的已结算探针**（`ProbeStatus.SETTLED`），按真实时间下标排序；
        2. 每一条用**新绑定**重新前向一次，得到新模型在**同一输入 + 同一动作**下的
           预测；反例的观测值由已保留的观察帧按 ``(stream, environment,
           time_index + 1)`` 与观测摘要校验后取得（对不上就跳过，绝不猜）；
        3. 残差 ``观测 − 新模型预测`` 累加进新的充分统计量。

        于是样本数与其它成员**可比**（同一条真实经历各记一次），残差仍然真实描述
        **当前**模型。重放条数如实记录在 `dn_replay_report()` 里；没有任何可重放
        经历时返回 ``None``（调用方如实清空）。
        """
        from xiaomeng.learning.hypothesis_competition import HypothesisResidualStats
        frames: dict[tuple[str, str, int], ObservationFrame] = {}
        for frame in self._frames.values():
            frames[(frame.stream_id, frame.environment_id, frame.time_index)] = frame
        entries: list[tuple[int, str, ObservationFrame, ObservationFrame, int]] = []
        missing_frames = 0
        settled = 0
        for plan in self._probes.values():
            # 口径与其它成员一致：**观测已对齐**的每一次结算都算一条证据。`settle_probe`
            # 在判定"证据不足/零似然/无法区分"之前就已经把残差累加给每个成员了，因此
            # 重放也必须覆盖这些对齐但未结算成后验的经历，否则 DN 的样本数又会少一截。
            reason = str(plan.unresolved_reason or "")
            aligned_settlement = (
                plan.status is ProbeStatus.SETTLED
                or (plan.observed_outcome_sha256 is not None
                    and not reason.startswith("observation-not-aligned")))
            if not aligned_settlement:
                continue
            settled += 1
            record = self._resolve_prediction(plan.prediction_id)
            if record is None:
                missing_frames += 1
                continue
            source = self._resolve_frame(record.frame_id)
            if source is None:
                missing_frames += 1
                continue
            # 结算时记下的观察帧 id 是最可靠的来源（按 id 可从工作集或耐久归档解析，
            # 因此即使该帧已经滑出工作集，重放仍然用它当初真正结算过的那一次观测）。
            observed = None
            if plan.observed_frame_id:
                observed = self._resolve_frame(plan.observed_frame_id)
            if observed is None:
                observed = frames.get(
                    (source.stream_id, source.environment_id,
                     source.time_index + 1))
            if observed is None:
                missing_frames += 1
                continue
            digest = _digest(_json(observed.values))
            if plan.observed_outcome_sha256 \
                    and digest != plan.observed_outcome_sha256:
                # 观测摘要对不上：这不是那次结算用的观测，如实跳过，绝不拿别的
                # 观测顶替（否则重放出来的残差就不是那条经历的真实残差）。
                missing_frames += 1
                continue
            entries.append((int(record.time_index), plan.probe_id, source,
                            observed, _action_value(plan.chosen_action,
                                                    "chosen_action")))
        entries.sort(key=lambda item: (item[0], item[1]))
        stats = HypothesisResidualStats(counts={}, sum_squares={})
        replayed = 0
        abstained = 0
        for _time, _probe, source, observed, action in entries:
            try:
                predicted = binding.predict(source.values, action)
            except Exception:  # noqa: BLE001 - 新模型弃权：这条经历不计入（不伪造）
                abstained += 1
                continue
            residuals = {dim: float(observed.values[dim]) - float(value)
                         for dim, value in predicted.items()
                         if dim in observed.values}
            if not residuals:
                abstained += 1
                continue
            stats = stats.observe(residuals)
            replayed += 1
        self._dn_replay_report = {
            "schema": "hypothesis-residual-replay-v1",
            "member_id": hypothesis_id,
            "settled_probes": settled,
            "replayed": replayed,
            "skipped_missing_observation": missing_frames,
            "skipped_forward_abstained": abstained,
            "residual_samples_after_replay": stats.total_samples,
        }
        return None if replayed == 0 else stats

    def dn_replay_report(self) -> Mapping[str, Any]:
        """最近一次成员绑定刷新时的 replay 记录（只读；未发生过则为空）。"""
        with self._lock:
            return MappingProxyType(dict(self._dn_replay_report))

    def detach_dn_hypothesis(self, hypothesis_id: str) -> HypothesisSet:
        """Remove a DN member and its binding (belief mass is re-normalized).

        The remaining members' relative beliefs are unchanged; the removed
        member's residual statistics are dropped with it. Refuses to leave fewer
        than two members (a set of one is not a competition).
        """
        with self._lock:
            hid = _text(hypothesis_id, "hypothesis_id")
            current = self._hypothesis_set
            if current is None or current.member(hid) is None:
                raise AdaptiveValidationError(f"unknown hypothesis {hid!r}")
            members = tuple(m for m in current.members if m.hypothesis_id != hid)
            if len(members) < 2:
                raise AdaptiveValidationError(
                    "removing this member would leave fewer than 2 competitors")
            beliefs = {m.hypothesis_id: float(current.beliefs.get(m.hypothesis_id, 0.0))
                       for m in members}
            total = sum(beliefs.values())
            if total <= 0.0:
                beliefs = {m.hypothesis_id: 1.0 / len(members) for m in members}
            else:
                beliefs = {hid_: value / total for hid_, value in beliefs.items()}
            new_set = HypothesisSet(
                set_id=current.set_id, members=members, beliefs=beliefs,
                competition_revision=current.competition_revision)
            self._hypothesis_set = new_set
            self._member_predictors.pop(hid, None)
            self._hypothesis_stats.pop(hid, None)
            self._revision_next()
            return new_set

    def hypothesis_stats(self, hypothesis_id: Optional[str] = None) -> Mapping[str, Any]:
        """Read-only view of one (or every) member's residual sufficient statistics."""
        with self._lock:
            if hypothesis_id is None:
                return MappingProxyType(dict(self._hypothesis_stats))
            hid = _text(hypothesis_id, "hypothesis_id")
            return self._hypothesis_stats.get(hid)

    def member_binding(self, hypothesis_id: str) -> Any:
        """Read-only view of the predictor **actually registered** for a member.

        Why it exists (T33): the runtime must be able to check a structural
        contract on the binding **instance it really registered** — not on the
        default argument the constructor would have used. Returning the object
        itself keeps this a pure read: nothing here mutates the binding, the
        member set or the statistics.
        """
        with self._lock:
            hid = _text(hypothesis_id, "hypothesis_id")
            return self._member_predictors.get(hid)

    def member_predictions(
        self, values: Mapping[str, float], action: int, *,
        action_type: Optional[str] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> tuple[dict[str, Mapping[str, float]], dict[str, str]]:
        """Public read-only per-member predictions for one action.

        Addressed by the **core action-type ordinal** (layer T).  The optional
        ``action_type`` + ``parameters`` carry the full parameter-level intent
        (layer P) so a member bound to an external forward that declares the
        explicit parameter-encoding contract can produce a **real parameter-
        conditioned** prediction instead of abstaining on a bare ordinal.  They
        must be supplied together or not at all; when omitted the behavior is
        byte-for-byte the ordinal-only path.

        Consumers outside the core (the intrinsic drive's disagreement signal)
        must see the predictor that is **actually registered** for each member,
        not a default substitute.  A member bound to an external forward (the
        DN compute subgraph) is asked there; a member whose forward abstains or
        rejects a mismatched/unknown/missing intent is excluded from this round
        and reported in ``diagnostics`` instead of receiving a fabricated
        prediction.  Members without a binding use their own
        :meth:`HypothesisModel.predict`; when parameters are supplied they are
        explicitly diagnosed as action-type-only (not parameter-sensitive).

        Pure read: it never mutates the hypothesis set, the bindings, the
        residual statistics, beliefs or the revision, and it holds the core
        lock only for the duration of the per-member forward calls.  It must
        never acquire the graph lock while holding the core lock (the graph
        lock is always taken *before* the core lock on the competition/scoring
        paths), so this stays free of lock-order inversion.
        """
        if (action_type is None) != (parameters is None):
            raise AdaptiveValidationError(
                "action_type and parameters must be supplied together or not at "
                "all; a half-supplied parameter intent is refused")
        with self._lock:
            return self._member_predictions(
                values, action, action_type=action_type, parameters=parameters)

    def _member_dimension_names(self) -> Optional[tuple[str, ...]]:
        """Canonical dimension names of the installed members' action effects.

        The DN member must share the same dimension names as the other members,
        otherwise the two predictions would not be comparable dimension by
        dimension. Names are taken from the existing members, never hard-coded.
        """
        if self._hypothesis_set is None or not self._hypothesis_set.members:
            return None
        effects = self._hypothesis_set.members[0].action_effect
        for dims in effects.values():
            if dims:
                return tuple(sorted(dims))
        return None

    def _member_predictions(self, values: Mapping[str, float], action: int,
                            *, action_type: Optional[str] = None,
                            parameters: Optional[Mapping[str, Any]] = None,
                            ) -> tuple[dict[str, Mapping[str, float]], dict[str, str]]:
        """Every member's prediction for (values, action) plus honest diagnostics.

        Members bound to an external forward (DN) are asked there; a member whose
        forward abstains or rejects the supplied intent is **left out of this
        competition round** with a diagnostic instead of being given a substitute
        prediction. All other members use their own ``HypothesisModel.predict``.

        When ``parameters`` (with ``action_type``) is supplied, a bound forward
        that offers :meth:`predict_parameters` is asked with the full intent; a
        member that cannot express parameters (an additive model, a binding
        without a parameter entry point, or a content-hash action contract) still
        predicts by action type only and is explicitly diagnosed as such -- it is
        never claimed to be parameter-sensitive.
        """
        if (action_type is None) != (parameters is None):
            raise AdaptiveValidationError(
                "action_type and parameters must be supplied together or not at "
                "all; a half-supplied parameter intent is refused")
        if action_type is not None and (
                not isinstance(action_type, str) or not action_type.strip()):
            raise AdaptiveValidationError("action_type must be a non-empty string")
        if parameters is not None and not isinstance(parameters, Mapping):
            raise AdaptiveValidationError("parameters must be a mapping")
        if self._hypothesis_set is None:
            raise AdaptiveValidationError(
                "no hypothesis set installed; cannot predict")
        hs = self._hypothesis_set
        predictions: dict[str, Mapping[str, float]] = {}
        diagnostics: dict[str, str] = {}
        parameter_conditioned = parameters is not None
        # The parameterised path compares members dimension by dimension, so it
        # fixes one expected dimension set (the members' own declared dims) and
        # validates every member's raw output against it.  The ordinal-only path
        # keeps the historical behavior unchanged.
        expected: Optional[tuple[str, ...]] = None
        if parameter_conditioned:
            expected = self._member_dimension_names()
            if expected is None:
                expected = tuple(sorted(str(dim) for dim in values))
        for member in hs.members:
            hid = member.hypothesis_id
            predictor = self._member_predictors.get(member.hypothesis_id)
            if not parameter_conditioned:
                # Legacy ordinal-only path: byte-for-byte unchanged.
                if predictor is None:
                    predictions[hid] = member.predict(values, action)
                    continue
                try:
                    predictions[hid] = predictor.predict(values, action)
                except Exception as exc:  # noqa: BLE001 - 弃权必须如实记录
                    diagnostics[hid] = f"{type(exc).__name__}: {exc}"
                continue
            # Parameterised path: a member that cannot express parameters is
            # still asked for its type-only prediction and diagnosed as such --
            # never claimed parameter-sensitive.  Every raw output (additive or
            # bound forward) is validated uniformly before it may enter.
            try:
                note: Optional[str] = None
                predict_parameters = getattr(predictor, "predict_parameters", None)
                if predictor is None:
                    raw = member.predict(values, action)
                    note = (
                        "type-only-additive: this member has no action-parameter "
                        "binding, so its prediction is action-type-only and is not "
                        "parameter-sensitive")
                elif callable(predict_parameters):
                    raw = predict_parameters(values, action, action_type, parameters)
                    if getattr(predictor, "parameter_sensitive", True) is False:
                        note = (
                            "type-only-content-hash: this member's action encoding "
                            "does not encode parameters, so its prediction is "
                            "action-type-only and is not parameter-sensitive")
                else:
                    raw = predictor.predict(values, action)
                    note = (
                        "type-only-bound: this member's bound forward has no "
                        "parameter-conditioned entry point; its prediction is "
                        "action-type-only and is not parameter-sensitive")
                predictions[hid] = self._validated_member_prediction(
                    hid, raw, expected)
                if note is not None:
                    diagnostics[hid] = note
            except Exception as exc:  # noqa: BLE001 - 弃权/坏输出必须如实记录
                diagnostics[hid] = f"{type(exc).__name__}: {exc}"
        return predictions, diagnostics

    @staticmethod
    def _validated_member_prediction(
        hypothesis_id: str, result: Any, expected: Optional[tuple[str, ...]],
    ) -> Mapping[str, float]:
        """Validate one raw member output before it may enter a comparison.

        The parameterised path compares members dimension by dimension, so a
        result must be a Mapping whose keys are exactly the expected dimension
        set and whose values are real finite numbers.  ``bool`` is rejected as a
        numeric (it is not a measured magnitude), and ``NaN``/``inf`` are
        rejected rather than propagated.  A malformed/incomplete/wrong-width
        result raises here: the caller excludes that member and records a
        diagnostic, so neither a NaN nor a wrong-dimension vector is ever
        returned to a consumer.
        """
        if not isinstance(result, Mapping):
            raise AdaptiveValidationError(
                f"member {hypothesis_id!r} prediction is not a mapping")
        cleaned: dict[str, float] = {}
        for dim, value in result.items():
            if not isinstance(dim, str) or not dim:
                raise AdaptiveValidationError(
                    f"member {hypothesis_id!r} prediction has a non-string dimension")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AdaptiveValidationError(
                    f"member {hypothesis_id!r} prediction.{dim} is not a real number")
            number = float(value)
            if not math.isfinite(number):
                raise AdaptiveValidationError(
                    f"member {hypothesis_id!r} prediction.{dim} is not finite")
            cleaned[dim] = number
        if expected is not None:
            got = set(cleaned)
            want = set(expected)
            if got != want:
                missing = sorted(want - got)
                unexpected = sorted(got - want)
                raise AdaptiveValidationError(
                    f"member {hypothesis_id!r} prediction dimensions do not match "
                    f"the expected set (missing={missing}, unexpected={unexpected})")
        return MappingProxyType(cleaned)

    def _choose_member(self, predictions: Mapping[str, Mapping[str, float]],
                       ) -> Optional[str]:
        """``max(belief)`` over the members that could predict (ties to the id)."""
        if self._hypothesis_set is None:
            return None
        beliefs = self._hypothesis_set.beliefs
        available = [hid for hid in predictions if hid in beliefs]
        if not available:
            return None
        return max(available, key=lambda hid: (beliefs[hid], hid))

    # -- prediction --------------------------------------------------------------
    def predict(self, action: int | str, *,
                frame_id: Optional[str] = None,
                prediction_id: Optional[str] = None,
                ledger_event_ref: Optional[str] = None,
                ledger_event_sha256: Optional[str] = None,
                action_type: Optional[str] = None,
                parameters: Optional[Mapping[str, Any]] = None,
                ) -> PredictionRecord:
        """Predict the next value from the current ACTIVE state and action.

        Strict action range: the action must belong to the hypothesis set's
        shared action domain. When the current state is not ACTIVE the record
        is saved as ABSTAIN with no hypothesis predictions and no belief
        update.
        """
        with self._lock:
            if self._current_state_id is None:
                raise AdaptiveValidationError(
                    "no state observed yet; call observe first")
            state = self._states[self._current_state_id]
            action = _action_ref(action, "action")
            if frame_id is not None:
                frame_id = _text(frame_id, "frame_id")
                if frame_id != self._current_frame_id:
                    raise AdaptiveValidationError(
                        "predict frame_id must be the current state's frame")
            else:
                frame_id = self._current_frame_id
            prediction_id = _text(prediction_id, "prediction_id", True)
            ledger_event_ref, ledger_event_sha256 = _ledger_pair(
                ledger_event_ref, ledger_event_sha256)
            if prediction_id is not None and prediction_id in self._predictions:
                raise AdaptiveValidationError("prediction_id already exists")
            if state.status is not StateStatus.ACTIVE:
                record = PredictionRecord(
                    prediction_id=prediction_id or self._new_id("prediction"),
                    frame_id=frame_id,
                    state_revision=state.revision,
                    hypothesis_predictions={},
                    action=action,
                    environment_id=state.environment_id,
                    time_index=state.time_index,
                    status=PredictionStatus.ABSTAIN,
                    ledger_event_ref=ledger_event_ref,
                    ledger_event_sha256=ledger_event_sha256)
                self._put(self._predictions, record.prediction_id, record,
                          kind="predictions")
                self._revision_next()
                return record
            if self._hypothesis_set is None:
                raise AdaptiveValidationError(
                    "no hypothesis set installed; cannot predict")
            if action not in self._hypothesis_set.members[0].action_effect:
                raise AdaptiveValidationError(
                    f"action {action} is outside the hypothesis set action "
                    f"domain {sorted(self._hypothesis_set.actions)}; a probe over "
                    "a real transition can only be settled for an action every "
                    "member actually parametrizes")
            predictions, _diagnostics = self._member_predictions(
                state.values, action, action_type=action_type,
                parameters=parameters)
            chosen_id = self._choose_member(predictions)
            if chosen_id is None:
                raise AdaptiveValidationError(
                    "no hypothesis member could predict for this action; "
                    "an abstaining member is never replaced by a substitute prediction")
            record = PredictionRecord(
                prediction_id=prediction_id or self._new_id("prediction"),
                frame_id=frame_id,
                state_revision=state.revision,
                hypothesis_predictions=predictions,
                action=action,
                environment_id=state.environment_id,
                time_index=state.time_index,
                status=PredictionStatus.OPEN,
                chosen_hypothesis_id=chosen_id,
                ledger_event_ref=ledger_event_ref,
                ledger_event_sha256=ledger_event_sha256)
            self._put(self._predictions, record.prediction_id, record,
                      kind="predictions")
            self._revision_next()
            return record

    # -- error computation --------------------------------------------------------
    def compute_error(self, prediction_id: str,
                      observed_frame: ObservationFrame | Mapping[str, Any]) -> ErrorField:
        """Align an observed frame against a prediction and build the error field.

        The observed frame must target ``prediction.time_index + 1`` in the
        same stream/environment. Non-COMPLETE quality produces MISSING cells,
        domain/time mismatches produce MISALIGNED/MISSING cells, and neither
        updates hypotheses. The prediction is bound to the observed frame's
        ledger ref/hash when present; a frame without a ledger fact is
        diagnostic-only and can never generate positive repair evidence.
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            record = self._resolve_prediction(pid)
            if record is None:
                raise AdaptiveValidationError("unknown prediction_id")
            if record.status is PredictionStatus.ABSTAIN:
                raise AdaptiveValidationError(
                    "cannot compute error for an ABSTAIN prediction; it made "
                    "no prediction to align")
            if record.status is not PredictionStatus.OPEN:
                raise AdaptiveValidationError("prediction is already settled")
            if not isinstance(observed_frame, ObservationFrame):
                if not isinstance(observed_frame, Mapping):
                    raise AdaptiveValidationError(
                        "observed_frame must be an ObservationFrame or strict mapping")
                observed_frame = ObservationFrame.from_dict(observed_frame)
            source_frame = self._resolve_frame(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError("prediction source frame is missing")
            quality_ok = observed_frame.quality is ObservationQuality.COMPLETE
            stream_ok = observed_frame.stream_id == source_frame.stream_id
            env_ok = observed_frame.environment_id == record.environment_id
            time_ok = observed_frame.time_index == record.time_index + 1
            chosen = record.chosen_hypothesis_id
            chosen_values = record.hypothesis_predictions.get(chosen) \
                if chosen is not None else None
            dims: set[str] = set()
            if chosen_values is not None:
                dims.update(chosen_values)
            dims.update(observed_frame.values)
            if not dims:
                raise AdaptiveValidationError(
                    "no dimensions to align for the error field")
            report_time = record.time_index + 1
            cells: list[ErrorCell] = []
            for dim in sorted(dims):
                predicted = None if chosen_values is None else chosen_values.get(dim)
                observed = observed_frame.values.get(dim)
                if not quality_ok or not time_ok or not stream_ok or not env_ok:
                    if not quality_ok or not time_ok:
                        alignment = Alignment.MISSING
                    else:
                        alignment = Alignment.MISALIGNED
                    cells.append(ErrorCell(
                        dimension=dim, time_index=report_time,
                        environment_id=record.environment_id,
                        relation_id=f"{record.action}:{dim}",
                        alignment=alignment, predicted=predicted, observed=observed))
                elif observed is None or predicted is None:
                    cells.append(ErrorCell(
                        dimension=dim, time_index=report_time,
                        environment_id=record.environment_id,
                        relation_id=f"{record.action}:{dim}",
                        alignment=Alignment.MISSING, predicted=predicted,
                        observed=observed))
                else:
                    residual = float(observed) - float(predicted)
                    cells.append(ErrorCell(
                        dimension=dim, time_index=report_time,
                        environment_id=record.environment_id,
                        relation_id=f"{record.action}:{dim}",
                        alignment=Alignment.ALIGNED, predicted=predicted,
                        observed=observed, residual=residual,
                        absolute_residual=abs(residual)))
            field = ErrorField(prediction_id=pid, cells=tuple(cells))
            new_status = PredictionStatus.RESOLVED \
                if field.alignment_status is FieldAlignment.ALIGNED \
                else PredictionStatus.UNRESOLVED
            new_record = PredictionRecord.from_dict({
                **record.to_dict(), "status": new_status.value,
                "ledger_event_ref": observed_frame.ledger_event_ref or record.ledger_event_ref,
                "ledger_event_sha256": observed_frame.ledger_event_sha256 or record.ledger_event_sha256})
            self._predictions[pid] = new_record
            self._put(self._errors, pid, field, kind="errors")
            self._revision_next()
            return field

    # -- attribution ----------------------------------------------------------------
    def attribute(self, prediction_id: str, error_field: ErrorField | Mapping[str, Any],
                  evidence: Mapping[str, Any]) -> AttributionCase:
        """Attribute an error using only explicit evidence flags.

        ``evidence`` may contain ``observation_quality`` (quality string),
        ``representation_consistent``, ``prediction_disagreement``,
        ``action_confirmed`` (bools) and ``evidence_refs`` (strings). Missing
        flags leave that layer UNRESOLVED; ties or incomplete evidence keep the
        case UNRESOLVED. Hidden ground truth is never read and no forced winner
        is selected.
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            if self._resolve_prediction(pid) is None:
                raise AdaptiveValidationError("unknown prediction_id")
            if not isinstance(error_field, ErrorField):
                if not isinstance(error_field, Mapping):
                    raise AdaptiveValidationError(
                        "error_field must be an ErrorField or strict mapping")
                error_field = ErrorField.from_dict(error_field)
            if error_field.prediction_id != pid:
                raise AdaptiveValidationError(
                    "error_field prediction_id does not match")
            if not isinstance(evidence, Mapping):
                raise AdaptiveValidationError("evidence must be a mapping")
            allowed = {"observation_quality", "representation_consistent",
                       "prediction_disagreement", "action_confirmed",
                       "evidence_refs"}
            unknown = set(evidence) - allowed
            if unknown:
                raise AdaptiveValidationError(
                    f"evidence contains unsupported keys: {sorted(unknown)}")
            user_refs = _text_tuple(evidence.get("evidence_refs", ()),
                                    "evidence.evidence_refs")

            obs_quality = evidence.get("observation_quality")
            if obs_quality is None:
                obs_candidate = AttributionCandidate(
                    layer=AttributionLayer.OBSERVATION,
                    status=AttributionCandidateStatus.UNRESOLVED,
                    reason="observation_quality flag missing",
                    evidence_refs=())
            else:
                obs_quality = _text(obs_quality, "evidence.observation_quality").upper()
                if obs_quality not in {"COMPLETE", "PARTIAL", "UNAVAILABLE"}:
                    raise AdaptiveValidationError(
                        "evidence.observation_quality is outside its value domain")
                if obs_quality == "COMPLETE":
                    obs_candidate = AttributionCandidate(
                        layer=AttributionLayer.OBSERVATION,
                        status=AttributionCandidateStatus.EXCLUDED,
                        reason="explicit observation quality is COMPLETE",
                        evidence_refs=("observation_quality=COMPLETE",) + user_refs)
                else:
                    obs_candidate = AttributionCandidate(
                        layer=AttributionLayer.OBSERVATION,
                        status=AttributionCandidateStatus.SUPPORTED,
                        reason="observation layer implicated by explicit quality flag",
                        evidence_refs=(f"observation_quality={obs_quality}",) + user_refs)

            rep_value = evidence.get("representation_consistent")
            if rep_value is None:
                rep_candidate = AttributionCandidate(
                    layer=AttributionLayer.REPRESENTATION,
                    status=AttributionCandidateStatus.UNRESOLVED,
                    reason="representation_consistent flag missing",
                    evidence_refs=())
            else:
                rep_value = _bool(rep_value, "evidence.representation_consistent")
                if rep_value:
                    rep_candidate = AttributionCandidate(
                        layer=AttributionLayer.REPRESENTATION,
                        status=AttributionCandidateStatus.EXCLUDED,
                        reason="representation is consistent per explicit flag",
                        evidence_refs=("representation_consistent=True",) + user_refs)
                else:
                    rep_candidate = AttributionCandidate(
                        layer=AttributionLayer.REPRESENTATION,
                        status=AttributionCandidateStatus.SUPPORTED,
                        reason="representation layer implicated by explicit flag",
                        evidence_refs=("representation_consistent=False",) + user_refs)

            pred_value = evidence.get("prediction_disagreement")
            if pred_value is None:
                pred_candidate = AttributionCandidate(
                    layer=AttributionLayer.PREDICTION,
                    status=AttributionCandidateStatus.UNRESOLVED,
                    reason="prediction_disagreement flag missing",
                    evidence_refs=())
            else:
                pred_value = _bool(pred_value, "evidence.prediction_disagreement")
                if pred_value:
                    pred_candidate = AttributionCandidate(
                        layer=AttributionLayer.PREDICTION,
                        status=AttributionCandidateStatus.SUPPORTED,
                        reason="prediction layer implicated by disagreement flag",
                        evidence_refs=("prediction_disagreement=True",) + user_refs)
                else:
                    pred_candidate = AttributionCandidate(
                        layer=AttributionLayer.PREDICTION,
                        status=AttributionCandidateStatus.EXCLUDED,
                        reason="no prediction disagreement per explicit flag",
                        evidence_refs=("prediction_disagreement=False",) + user_refs)

            action_value = evidence.get("action_confirmed")
            if action_value is None:
                action_candidate = AttributionCandidate(
                    layer=AttributionLayer.ACTION,
                    status=AttributionCandidateStatus.UNRESOLVED,
                    reason="action_confirmed flag missing",
                    evidence_refs=())
            else:
                action_value = _bool(action_value, "evidence.action_confirmed")
                if action_value:
                    action_candidate = AttributionCandidate(
                        layer=AttributionLayer.ACTION,
                        status=AttributionCandidateStatus.EXCLUDED,
                        reason="action confirmed per explicit flag",
                        evidence_refs=("action_confirmed=True",) + user_refs)
                else:
                    action_candidate = AttributionCandidate(
                        layer=AttributionLayer.ACTION,
                        status=AttributionCandidateStatus.SUPPORTED,
                        reason="action layer implicated by unconfirmed flag",
                        evidence_refs=("action_confirmed=False",) + user_refs)

            case = AttributionCase(prediction_id=pid, candidates=(
                obs_candidate, rep_candidate, pred_candidate, action_candidate))
            self._put(self._attributions, pid, case, kind="attributions")
            self._revision_next()
            return case

    # -- probe planning ---------------------------------------------------------------
    def propose_probe(self, prediction_id: str, *,
                      action: Optional[int | str] = None,
                      action_type: Optional[str] = None,
                      parameters: Optional[Mapping[str, Any]] = None,
                      ) -> ProbePlan:
        """Freeze one discriminating probe over the installed hypothesis set.

        Uses the prediction's source-frame values as the deterministic probe
        input and freezes **every installed member's** prediction for the probe
        action, so a settlement can score all of them against one real
        observation (a member left out of the probe could never gather evidence).

        Action choice: when ``action`` is given (a real transition that actually
        happened) it is used verbatim — the probe then asks the same question the
        subject really asked, and its observation is a real consequence rather
        than a planned one. Without it the historical behavior is kept: the
        action with maximum predicted separation (ties to the lowest action).
        A set whose predictions are not discriminating for the chosen action
        raises a stable ``discrimination=0`` validation error and stores nothing.
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            record = self._resolve_prediction(pid)
            if record is None:
                raise AdaptiveValidationError("unknown prediction_id")
            if record.status is PredictionStatus.ABSTAIN:
                raise AdaptiveValidationError(
                    "an ABSTAIN prediction cannot drive a probe")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            source_frame = self._resolve_frame(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError("prediction source frame is missing")
            input_values = source_frame.values
            if action is not None:
                chosen_action = _action_value(action, "action")
                outcomes, diagnostics = self._member_predictions(
                    input_values, chosen_action, action_type=action_type,
                    parameters=parameters)
                if not outcomes:
                    raise AdaptiveValidationError(
                        "no member could predict for the requested probe action: "
                        + "; ".join(f"{hid}: {why}"
                                    for hid, why in sorted(diagnostics.items())))
                discrimination = _predicted_discrimination(outcomes)
                if discrimination <= 0.0:
                    raise AdaptiveValidationError(
                        "probe discrimination=0; the installed members predict "
                        "the same outcome for the requested action, so it is not "
                        "an information-gain probe")
                return self._store_probe(pid, chosen_action, outcomes,
                                         discrimination)
            best_action: Optional[int] = None
            best_disc = -1.0
            best_outcomes: Optional[Mapping[str, Mapping[str, float]]] = None
            for candidate in hs.actions:
                outcomes, _diagnostics = self._member_predictions(
                    input_values, candidate)
                disc = _predicted_discrimination(outcomes)
                if disc > best_disc or (
                        disc == best_disc and (
                            best_action is None or candidate < best_action)):
                    best_action = candidate
                    best_disc = disc
                    best_outcomes = outcomes
            if best_action is None or best_disc <= 0.0 or best_outcomes is None:
                raise AdaptiveValidationError(
                    "probe discrimination=0; no action in the hypothesis set "
                    "distinguishes at least two member predictions; a "
                    "nondiscriminating action is not an information-gain probe")
            return self._store_probe(pid, best_action, best_outcomes, best_disc)

    def _store_probe(self, prediction_id: str, action: int,
                     outcomes: Mapping[str, Mapping[str, float]],
                     discrimination: float) -> ProbePlan:
        """Store one PROPOSED plan for the given action and frozen outcomes."""
        hs = self._hypothesis_set
        assert hs is not None
        participants = {hyp_id: float(hs.beliefs.get(hyp_id, 0.0))
                        for hyp_id in outcomes}
        total = sum(participants.values())
        if total <= 0.0:
            raise AdaptiveValidationError(
                "no predicting member has positive prior mass; refusing to "
                "invent a prior for the information-gain computation")
        participants = {hyp_id: value / total
                        for hyp_id, value in participants.items()}
        ig = _expected_information_gain(participants, outcomes)
        plan = ProbePlan(
            probe_id=self._new_id(
                "probe", {"prediction_id": prediction_id, "action": action}),
            prediction_id=prediction_id,
            hypothesis_ids=tuple(h for h in outcomes),
            chosen_action=action,
            predicted_outcomes_by_hypothesis=outcomes,
            # prior 只覆盖**本次参与**的成员：一个诚实弃权的成员不参与这次竞争，
            # 它的信念份额按比例分摊给参与者（不是被我们指定给某个赢家）。
            prior_beliefs=participants,
            expected_information_gain=ig,
            predicted_discrimination=discrimination,
            stop_conditions=("complete_outcome_observed",))
        self._put(self._probes, plan.probe_id, plan, kind="probes")
        self._revision_next()
        return plan

    # -- probe settlement ---------------------------------------------------------------
    def settle_probe(self, probe_id: str,
                     observed_frame: ObservationFrame | Mapping[str, Any],
                     ledger_event_ref: str, ledger_event_sha256: str) -> ProbePlan:
        """Settle a probe with a COMPLETE, strictly aligned observed frame.

        Posterior rule (T16, the only rule): each hypothesis is scored by the
        **Student-t likelihood of its own residuals**, whose scale is estimated
        from that hypothesis' own residual history — see
        ``xiaomeng.learning.hypothesis_competition`` for the derivation. There is
        no temperature, no prior bonus, no weight constant: a hypothesis wins
        only if its own past and present residuals make the observation more
        likely under it. The prior of a settlement is the previous posterior
        (``plan.prior_beliefs``), so belief moves step by step from evidence.

        Evidence discipline (fail-closed, never a fabricated posterior):

        - a hypothesis with fewer than ``MIN_RESIDUAL_SAMPLES`` settled
          transitions cannot have a variance estimated, so the **whole**
          settlement is UNRESOLVED and every belief stays unchanged;
        - an unaligned / non-COMPLETE / missing-ledger observation is UNRESOLVED
          exactly as before;
        - an UNRESOLVED settlement still records the observation digest and the
          honest reason, and does not move any belief.

        A COMPLETE, aligned, ledger-bound settlement raises
        ``competition_revision`` into a NEW HypothesisSet (parents are never
        overwritten and nothing is ever published).
        """
        with self._lock:
            probe_ref = _text(probe_id, "probe_id")
            plan = self._probes.get(probe_ref)
            if plan is None:
                archived_plan = self._archived_record(probe_ref, "probes")
                if archived_plan is not None:
                    plan = ProbePlan.from_dict(archived_plan)
            if plan is None:
                raise AdaptiveValidationError("unknown probe_id")
            if plan.status not in (ProbeStatus.PROPOSED, ProbeStatus.EXECUTED):
                raise AdaptiveValidationError(
                    "probe is already settled, rejected or unresolved")
            ref, sha256 = _ledger_pair(ledger_event_ref, ledger_event_sha256)
            if ref is None or sha256 is None:
                raise AdaptiveValidationError(
                    "settle_probe requires a complete ledger_event_ref and "
                    "ledger_event_sha256 pair")
            if not isinstance(observed_frame, ObservationFrame):
                if not isinstance(observed_frame, Mapping):
                    raise AdaptiveValidationError(
                        "observed_frame must be an ObservationFrame or strict mapping")
                observed_frame = ObservationFrame.from_dict(observed_frame)
            record = self._resolve_prediction(plan.prediction_id)
            if record is None:
                raise AdaptiveValidationError("probe prediction is missing")
            source_frame = self._resolve_frame(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError("probe prediction source frame is missing")
            observed_values = observed_frame.values
            digest = _digest(_json(observed_values))
            aligned = (
                observed_frame.quality is ObservationQuality.COMPLETE and
                observed_frame.stream_id == source_frame.stream_id and
                observed_frame.environment_id == record.environment_id and
                observed_frame.time_index == record.time_index + 1)
            if not aligned:
                return self._unresolved_probe(
                    probe_ref, plan, ref, sha256, digest,
                    "observation-not-aligned: quality/stream/environment/time "
                    "index does not align with the probe prediction")
            from xiaomeng.learning.hypothesis_competition import (
                MIN_RESIDUAL_SAMPLES,
                HypothesisResidualStats,
                aggregate_log_likelihood,
                posterior_from_likelihoods,
                uniform_prior,
            )
            residuals_by_member: dict[str, dict[str, float]] = {}
            log_likelihoods: dict[str, float] = {}
            samples: dict[str, int] = {}
            insufficient: list[str] = []
            for hyp_id in plan.hypothesis_ids:
                predicted = plan.predicted_outcomes_by_hypothesis[hyp_id]
                residuals = {dim: float(observed_values[dim]) - float(value)
                             for dim, value in predicted.items()
                             if dim in observed_values}
                residuals_by_member[hyp_id] = residuals
                stats = self._hypothesis_stats.get(hyp_id)
                if not isinstance(stats, HypothesisResidualStats):
                    stats = HypothesisResidualStats(counts={}, sum_squares={})
                samples[hyp_id] = stats.total_samples
                likelihood = aggregate_log_likelihood(stats, residuals)
                if likelihood is None:
                    insufficient.append(hyp_id)
                    continue
                log_likelihoods[hyp_id] = float(likelihood)
            # 证据被真实消费：每一条真实对齐观测都把**每个成员自己**的残差累加进
            # 它自己的充分统计量。这一步与"后验是否算得出来"无关——统计量是观测
            # 的记账，不是信念；belief 只在证据足够时移动（UNRESOLVED 时不动）。
            for hyp_id, residuals in residuals_by_member.items():
                stats = self._hypothesis_stats.get(hyp_id)
                if not isinstance(stats, HypothesisResidualStats):
                    stats = HypothesisResidualStats(counts={}, sum_squares={})
                self._hypothesis_stats[hyp_id] = stats.observe(residuals)
            if insufficient:
                return self._unresolved_probe(
                    probe_ref, plan, ref, sha256, digest,
                    "insufficient-residual-evidence: "
                    + ", ".join(sorted(insufficient))
                    + f" have fewer than {MIN_RESIDUAL_SAMPLES} settled "
                    "transitions; a variance cannot be estimated, so no belief "
                    "moves",
                    likelihoods=self._finite_likelihoods(log_likelihoods),
                    samples=samples,
                    observed_frame_id=observed_frame.frame_id)
            zero_likelihood = sorted(
                hyp_id for hyp_id, value in log_likelihoods.items()
                if value == -math.inf)
            if zero_likelihood:
                return self._unresolved_probe(
                    probe_ref, plan, ref, sha256, digest,
                    "zero-likelihood-member: "
                    + ", ".join(zero_likelihood)
                    + " predicted a non-zero residual on a dimension where its "
                    "own history has never been wrong, so its likelihood is zero "
                    "and no honest posterior exists for this observation",
                    likelihoods=self._finite_likelihoods(log_likelihoods),
                    samples=samples,
                    observed_frame_id=observed_frame.frame_id)
            priors = uniform_prior(plan.hypothesis_ids)
            try:
                posterior = posterior_from_likelihoods(log_likelihoods, priors)
            except Exception as exc:  # noqa: BLE001 - 规则失败必须如实弃权
                return self._unresolved_probe(
                    probe_ref, plan, ref, sha256, digest,
                    f"posterior-rule-failed: {type(exc).__name__}: {exc}",
                    likelihoods=self._finite_likelihoods(log_likelihoods),
                    samples=samples,
                    observed_frame_id=observed_frame.frame_id)
            if posterior is None:
                return self._unresolved_probe(
                    probe_ref, plan, ref, sha256, digest,
                    "evidence-indistinguishable: every member's likelihood is "
                    "zero for this observation, so no honest posterior exists "
                    "and no belief moves",
                    likelihoods=self._finite_likelihoods(log_likelihoods),
                    samples=samples,
                    observed_frame_id=observed_frame.frame_id)
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            current_set = self._hypothesis_set
            # 集合里不参与本次结算的成员保留它们当前的 belief（既不是被我们指定，
            # 也没有被清零）；参与成员的后验来自"等权先验 × 本次证据"。
            beliefs: dict[str, float] = {}
            participants = sum(posterior.values())
            others = [member for member in current_set.members
                      if member.hypothesis_id not in posterior]
            others_mass = sum(float(current_set.beliefs.get(member.hypothesis_id, 0.0))
                              for member in others)
            if others and others_mass > 0.0:
                # 参与者按后验分配，非参与者保留自己的份额并整体归一化。
                for member in current_set.members:
                    hid = member.hypothesis_id
                    beliefs[hid] = (float(posterior.get(hid, 0.0)) * participants
                                    if hid in posterior else
                                    float(current_set.beliefs.get(hid, 0.0)))
                total = sum(beliefs.values())
                beliefs = {hid: value / total for hid, value in beliefs.items()}
            else:
                for member in current_set.members:
                    hid = member.hypothesis_id
                    beliefs[hid] = float(posterior.get(
                        hid, current_set.beliefs.get(hid, 0.0)))
            new_set = HypothesisSet(
                set_id=current_set.set_id,
                members=tuple(current_set.members),
                beliefs=beliefs,
                competition_revision=current_set.competition_revision + 1)
            settled = ProbePlan.from_dict({
                **plan.to_dict(), "status": ProbeStatus.SETTLED.value,
                "ledger_event_ref": ref, "ledger_event_sha256": sha256,
                "posterior_beliefs": dict(posterior),
                "likelihoods": self._finite_likelihoods(log_likelihoods),
                "residual_samples": dict(samples),
                "observed_outcome_sha256": digest,
                "observed_frame_id": observed_frame.frame_id,
                "unresolved_reason": None})
            self._probes[probe_ref] = settled
            self._hypothesis_set = new_set
            self._revision_next()
            return settled

    @staticmethod
    def _finite_likelihoods(values: Mapping[str, float]) -> dict[str, float]:
        """Only the finite log-likelihoods can be stored (JSON has no ``-inf``)."""
        return {hyp_id: float(value) for hyp_id, value in values.items()
                if math.isfinite(float(value))}

    def _unresolved_probe(self, probe_ref: str, plan: ProbePlan, ref: str,
                          sha256: str, digest: str, reason: str,
                          *, likelihoods: Optional[Mapping[str, float]] = None,
                          samples: Optional[Mapping[str, int]] = None,
                          observed_frame_id: Optional[str] = None) -> ProbePlan:
        """Record an UNRESOLVED settlement: beliefs unchanged, reason explicit."""
        payload: dict[str, Any] = {
            **plan.to_dict(), "status": ProbeStatus.UNRESOLVED.value,
            "ledger_event_ref": ref, "ledger_event_sha256": sha256,
            "observed_outcome_sha256": digest,
            "unresolved_reason": reason}
        if likelihoods is not None:
            payload["likelihoods"] = dict(likelihoods)
        if samples is not None:
            payload["residual_samples"] = dict(samples)
        if observed_frame_id is not None:
            payload["observed_frame_id"] = _text(
                observed_frame_id, "observed_frame_id", optional=True)
        unresolved = ProbePlan.from_dict(payload)
        self._probes[probe_ref] = unresolved
        self._revision_next()
        return unresolved

    # -- repair proposal --------------------------------------------------------------
    def propose_repair(self, prediction_id: str,
                       attribution_case: AttributionCase | Mapping[str, Any]) -> RepairProposal:
        """Propose a minimal local repair for a resolved PREDICTION attribution.

        Requires an ALIGNED error field, a complete observed ledger fact on
        the settled prediction, a RESOLVED attribution whose unique SUPPORTED
        layer is PREDICTION, and an interpretable prediction disagreement. The
        patch changes only the responsible action/dimension relation
        parameter derived deterministically from the aligned error cell.
        Without those conditions a PROPOSED/REJECTED-style stable error is
        raised instead of a silent repair being fabricated.

        **Space consistency (proposal space == judgement space)**: the patch is
        derived from `parent.predict(source_frame.values, action)` — the very
        function the five evidence groups use as `old_prediction` — and the
        error cell's recorded `predicted` must agree with it within
        ``_FLOAT_TOL``. A cell whose prediction came from somewhere else (for
        example a bound forward member with zero additive effects) is refused
        with a stable error instead of producing a patch that optimizes a
        different space.
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            record = self._resolve_prediction(pid)
            if record is None:
                raise AdaptiveValidationError("unknown prediction_id")
            if record.status is not PredictionStatus.RESOLVED:
                raise AdaptiveValidationError(
                    "repair requires a RESOLVED prediction (fully aligned error)")
            if record.ledger_event_ref is None or record.ledger_event_sha256 is None:
                raise AdaptiveValidationError(
                    "repair requires a complete observed ledger fact (ref/hash); "
                    "a missing ledger reference is diagnostic-only")
            field = self._errors.get(pid)
            if field is None:
                archived_error = self._archived_record(pid, "errors")
                if archived_error is not None:
                    field = ErrorField.from_dict(archived_error)
            if field is None or field.alignment_status is not FieldAlignment.ALIGNED:
                raise AdaptiveValidationError(
                    "repair requires an ALIGNED error field")
            if not isinstance(attribution_case, AttributionCase):
                if not isinstance(attribution_case, Mapping):
                    raise AdaptiveValidationError(
                        "attribution_case must be an AttributionCase or mapping")
                attribution_case = AttributionCase.from_dict(attribution_case)
            if attribution_case.prediction_id != pid:
                raise AdaptiveValidationError(
                    "attribution_case prediction_id does not match")
            stored_attribution = self._attributions.get(pid)
            if stored_attribution is None:
                archived_case = self._archived_record(pid, "attributions")
                if archived_case is not None:
                    stored_attribution = AttributionCase.from_dict(archived_case)
            if stored_attribution is None or attribution_case != stored_attribution:
                raise AdaptiveValidationError(
                    "attribution_case must match the stored attribute result")
            if attribution_case.status is not AttributionStatus.RESOLVED or \
                    attribution_case.selected_layer is not AttributionLayer.PREDICTION:
                raise AdaptiveValidationError(
                    "repair requires a RESOLVED attribution whose unique "
                    "SUPPORTED layer is PREDICTION")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            predictions = record.hypothesis_predictions
            if len(predictions) < 2:
                raise AdaptiveValidationError(
                    "no competing hypotheses to repair against")
            disagreement = False
            hyp_ids = list(predictions)
            for i in range(len(hyp_ids)):
                for j in range(i + 1, len(hyp_ids)):
                    a, b = predictions[hyp_ids[i]], predictions[hyp_ids[j]]
                    for dim in a:
                        if a.get(dim) != b.get(dim, a[dim]):
                            disagreement = True
                            break
                    if disagreement:
                        break
                if disagreement:
                    break
            if not disagreement:
                raise AdaptiveValidationError(
                    "no interpretable prediction disagreement found; an "
                    "explainable disagreement is required for repair")
            aligned_cells = [c for c in field.cells
                             if c.alignment is Alignment.ALIGNED]
            if not aligned_cells:
                raise AdaptiveValidationError("no aligned cells to repair from")
            cell = min(aligned_cells,
                       key=lambda c: (-float(c.absolute_residual), c.dimension))
            if cell.observed is None or cell.predicted is None:
                raise AdaptiveValidationError("aligned cell is incomplete")
            parent = hs.member(record.chosen_hypothesis_id or "")
            if parent is None:
                raise AdaptiveValidationError(
                    "chosen hypothesis is not in the current set")
            action_key = str(record.action)
            effects = parent.action_effect.get(action_key)
            if effects is None:
                raise AdaptiveValidationError(
                    "chosen hypothesis does not cover the prediction action")
            old_effect = effects.get(cell.dimension)
            if old_effect is None:
                raise AdaptiveValidationError(
                    "chosen hypothesis does not cover the responsible dimension")
            # **提议空间必须等于判定空间**：修复的判据（`validate_repair` 的五组
            # 证据、`runtime.lifecycle.build_validation_groups` 的 support 记录）
            # 一律用 `parent.predict(current, action) = current + action_effect`
            # 作为基准预测；若补丁从**另一个**预测（例如某个绑定前向成员的输出）
            # 反推，得到的动作效应会让判定空间里的误差不降反升——那正是"用误差格
            # 的 predicted 算补丁"的实测缺陷（support 误差 1e-4 → 0.99）。因此
            # 基准预测必须由**同一个** `parent.predict` 现算，并且与误差格记录的
            # 预测逐位一致才允许提议；不一致时**拒绝提议**（走既有"等待证据/拒绝"
            # 路径），绝不按另一个空间造一个补丁。
            source_frame = self._resolve_frame(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError(
                    "repair requires the prediction's source frame to recompute the "
                    "judgment-space baseline (current + action_effect); without it "
                    "the patch cannot be derived in the space it is judged in")
            if cell.dimension not in source_frame.values:
                raise AdaptiveValidationError(
                    "the responsible dimension is not in the prediction's source "
                    "frame values; the judgment-space baseline cannot be computed "
                    "for it")
            baseline = parent.predict(source_frame.values, record.action)
            baseline_value = float(baseline[cell.dimension])
            if not _isclose(baseline_value, float(cell.predicted), tol=_FLOAT_TOL):
                raise AdaptiveValidationError(
                    "the aligned error cell's prediction is not the chosen "
                    "hypothesis' own prediction (current + action_effect) for this "
                    "action/dimension; a repair is judged in the parent-prediction "
                    "space, so a patch derived from this cell would optimize a "
                    "different space and is refused instead of fabricated")
            # 目标：让判定空间里的预测等于观测，即 before + new_effect == observed。
            new_effect = float(cell.observed) - (
                baseline_value - float(old_effect))
            if _isclose(new_effect, float(old_effect), tol=1e-12):
                raise AdaptiveValidationError(
                    "repair patch computes no change; refusing a no-op repair")
            if abs(new_effect) > _MAX_ABS:
                raise AdaptiveValidationError("repair patch is out of bounds")
            patch = {action_key: {cell.dimension: new_effect}}
            proposal = RepairProposal(
                repair_id=self._new_id(
                    "repair", {"prediction_id": pid, "action": record.action,
                               "dimension": cell.dimension}),
                parent_hypothesis_id=parent.hypothesis_id,
                parent_version=parent.version,
                patch=patch,
                reason_error_cells=("dimension:" + cell.dimension,
                                    "relation:" + cell.relation_id,
                                    "prediction:" + record.prediction_id),
                attribution_refs=("attribution_case:" + pid,),
                support_evidence_refs=("outcome:ledger:" + record.ledger_event_ref,
                                       "outcome:sha256:" + record.ledger_event_sha256),
                counterexample_evidence_refs=(
                    "pending:counterexamples:" + pid,),
                temporal_holdout_refs=("pending:temporal_holdout:" + pid,),
                environment_holdout_refs=("pending:environment_holdout:" + pid,),
                hard_negative_refs=("pending:hard_negatives:" + pid,),
                status=RepairStatus.PROPOSED,
                candidate_version=parent.version + 1)
            self._put(self._repairs, proposal.repair_id, proposal,
                      kind="repairs")
            self._revision_next()
            return proposal

    # -- repair validation ---------------------------------------------------------------
    @staticmethod
    def _evidence_records(group: Any, name: str) -> list[dict[str, Any]]:
        if isinstance(group, (str, bytes, bytearray)) or not isinstance(group, (list, tuple)) \
                or not group:
            raise AdaptiveValidationError(
                f"{name} evidence must be a non-empty sequence of records")
        out: list[dict[str, Any]] = []
        allowed = {"stream_id", "time_index", "environment_id", "evidence_ref",
                   "action", "old_prediction", "new_prediction", "observed", "expected"}
        for index, item in enumerate(group):
            if not isinstance(item, Mapping):
                raise AdaptiveValidationError(f"{name} record {index} must be a mapping")
            unknown = set(item) - allowed
            if unknown:
                raise AdaptiveValidationError(
                    f"{name} record {index} has unsupported fields: {sorted(unknown)}")
            required = {"stream_id", "time_index", "environment_id", "evidence_ref",
                        "action", "old_prediction", "new_prediction"}
            if not required <= set(item):
                raise AdaptiveValidationError(
                    f"{name} record {index} is missing required fields")
            if "observed" not in item and "expected" not in item:
                raise AdaptiveValidationError(
                    f"{name} record {index} must carry observed or expected")
            old_pred = _values_map(item["old_prediction"], f"{name}.old_prediction")
            new_pred = _values_map(item["new_prediction"], f"{name}.new_prediction")
            if set(old_pred) != set(new_pred):
                raise AdaptiveValidationError(
                    f"{name} record {index} old/new predictions must share dimensions")
            if "observed" in item and "expected" in item:
                observed_check = _values_map(item["observed"],
                                             f"{name}.observed")
                expected_check = _values_map(item["expected"],
                                             f"{name}.expected")
                if dict(observed_check) != dict(expected_check):
                    raise AdaptiveValidationError(
                        f"{name} record {index} observed and expected conflict")
            observed_val = item.get("observed", item.get("expected"))
            target = _values_map(observed_val, f"{name}.observed_or_expected")
            if set(target) != set(old_pred):
                raise AdaptiveValidationError(
                    f"{name} record {index} observed/expected must share dimensions "
                    "with the predictions")
            rec: dict[str, Any] = {
                "stream_id": _text(item["stream_id"], "stream_id"),
                "time_index": _int(item["time_index"], "time_index"),
                "environment_id": _text(item["environment_id"], "environment_id"),
                "evidence_ref": _text(item["evidence_ref"], "evidence_ref"),
                # 证据记录的动作值：整数序号或声明的参数身份（旧路径逐位不变）。
                "action": _action_value(item["action"], "action"),
                "old_prediction": old_pred,
                "new_prediction": new_pred,
                "target": target}
            out.append(rec)
        return out

    @staticmethod
    def _merge_refs(*groups: tuple[str, ...]) -> tuple[str, ...]:
        seen: list[str] = []
        for group in groups:
            for ref in group:
                if ref not in seen:
                    seen.append(ref)
        return tuple(seen)

    def validate_repair(self, repair_id: str, *, support: Any,
                        counterexamples: Any, temporal_holdout: Any,
                        environment_holdout: Any, hard_negatives: Any) -> RepairProposal:
        """Validate a PROPOSED repair against five explicit evidence groups.

        Every group must be a non-empty sequence of explicit mapping records
        carrying ``old_prediction``/``new_prediction``/``observed``-or-
        ``expected``/``environment``/``time``/``stream_id``/``evidence_ref``.
        The same ``(stream_id, time_index, environment_id)`` may not appear in
        both support and any holdout. The candidate must strictly improve the
        target responsible dimension on support, keep unpatched
        actions/dimensions from drifting, and must not regress counterexamples
        or the holdout groups; hard negatives must remain hard (unchanged).
        Success is the only path to VALIDATED; failures produce REJECTED/
        QUARANTINED and never delete any history or counterexample.
        """
        with self._lock:
            rid = _text(repair_id, "repair_id")
            proposal = self._repairs.get(rid)
            if proposal is None:
                archived_repair = self._archived_record(rid, "repairs")
                if archived_repair is not None:
                    proposal = RepairProposal.from_dict(archived_repair)
            if proposal is None:
                raise AdaptiveValidationError("unknown repair_id")
            if proposal.status is not RepairStatus.PROPOSED:
                raise AdaptiveValidationError(
                    "only PROPOSED repairs can be validated")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            parent = hs.member(proposal.parent_hypothesis_id)
            if parent is None:
                raise AdaptiveValidationError(
                    "parent hypothesis is not in the current set")
            for action_key, dims in proposal.patch.items():
                if action_key not in parent.action_effect:
                    raise AdaptiveValidationError(
                        "patch touches an action outside the parent scope")
                for dim in dims:
                    if dim not in parent.action_effect[action_key]:
                        raise AdaptiveValidationError(
                            "patch touches a dimension outside the parent scope")

            support_recs = self._evidence_records(support, "support")
            counter_recs = self._evidence_records(counterexamples, "counterexamples")
            temporal_recs = self._evidence_records(temporal_holdout,
                                                   "temporal_holdout")
            env_recs = self._evidence_records(environment_holdout,
                                              "environment_holdout")
            hard_recs = self._evidence_records(hard_negatives, "hard_negatives")
            if not support_recs:
                raise AdaptiveValidationError("support evidence must not be empty")

            def rec_key(rec: Mapping[str, Any]) -> tuple[str, int, str]:
                return (str(rec["stream_id"]), int(rec["time_index"]),
                        str(rec["environment_id"]))

            support_keys = {rec_key(r) for r in support_recs}
            for holdout_name, holdout_recs in (
                    ("counterexamples", counter_recs),
                    ("temporal_holdout", temporal_recs),
                    ("environment_holdout", env_recs)):
                for rec in holdout_recs:
                    if rec_key(rec) in support_keys:
                        raise AdaptiveValidationError(
                            f"the same (stream_id,time_index,environment_id) may "
                            f"not appear in both support and {holdout_name}")

            # patch deltas, indexed by (action, dim)
            delta_by_rel: dict[tuple[str, str], float] = {}
            for action_key, dims in proposal.patch.items():
                for dim in dims:
                    old_effect = float(parent.action_effect[action_key][dim])
                    new_effect = float(proposal.patch[action_key][dim])
                    delta_by_rel[(action_key, dim)] = new_effect - old_effect

            def expected_new(old_pred: Mapping[str, float],
                             action: int | str) -> dict[str, float]:
                out: dict[str, float] = {}
                for dim, value in old_pred.items():
                    delta = 0.0
                    if str(action) in proposal.patch:
                        out_dims = proposal.patch[str(action)]
                        if dim in out_dims:
                            delta = delta_by_rel[(str(action), dim)]
                    out[dim] = float(value) + delta
                return out

            improved_pairs: set[tuple[str, str]] = set()
            for rec in support_recs:
                action_key = str(rec["action"])
                # 动作值可能是整数序号**或**声明的参数身份（`p:<64hex>`）：
                # `int()` 会在身份上直接抛 ValueError（"invalid literal for int"），
                # 而 `expected_new` 内部只用 `str(action)` 查补丁。这里统一用与
                # 预测/补丁同一个规范器。
                expected = expected_new(rec["old_prediction"],
                                        _action_value(rec["action"], "action"))
                for dim in rec["old_prediction"]:
                    if not _isclose(rec["new_prediction"][dim], expected[dim]):
                        raise AdaptiveValidationError(
                            "new_prediction is inconsistent with the patch; "
                            "unpatched actions/dimensions must not drift")
                for dim in rec["target"]:
                    if not _isclose(rec["new_prediction"][dim], expected[dim]):
                        raise AdaptiveValidationError(
                            "new_prediction is inconsistent with the patch; "
                            "unpatched actions/dimensions must not drift")
                for (patched_action, patched_dim) in delta_by_rel:
                    if patched_action != action_key:
                        continue
                    obs = rec["target"].get(patched_dim)
                    if obs is None:
                        continue
                    old_err = abs(float(obs) - float(rec["old_prediction"][patched_dim]))
                    new_err = abs(float(obs) - float(rec["new_prediction"][patched_dim]))
                    if new_err < old_err - 1e-12:
                        improved_pairs.add((action_key, patched_dim))
            if not improved_pairs:
                updated = RepairProposal.from_dict({
                    **proposal.to_dict(),
                    # 如实记下**是哪一道判据**否掉的：没有它，数据根里只能看到
                    # "REJECTED"，无法区分"补丁没用"与"补丁有害"（可观测性，不是改门）。
                    "validation_reason": "no-support-improvement",
                    "status": RepairStatus.REJECTED.value})
                self._repairs[rid] = updated
                self._revision_next()
                return updated

            def errors_for(rec: Mapping[str, Any],
                           ) -> list[tuple[str, str, float, float]]:
                outcomes: list[tuple[str, str, float, float]] = []
                for (action_key, dim) in delta_by_rel:
                    if action_key != str(rec["action"]):
                        continue
                    obs = rec["target"].get(dim)
                    if obs is None:
                        continue
                    oldp = rec["old_prediction"].get(dim)
                    newp = rec["new_prediction"].get(dim)
                    if oldp is None or newp is None:
                        continue
                    old_err = abs(float(obs) - float(oldp))
                    new_err = abs(float(obs) - float(newp))
                    outcomes.append((action_key, dim, old_err, new_err))
                return outcomes

            regressed_counter = False
            regressed_temporal = False
            regressed_env = False
            for rec in counter_recs:
                for _, _, old_err, new_err in errors_for(rec):
                    if new_err > old_err + _FLOAT_TOL:
                        regressed_counter = True
            for rec in temporal_recs:
                for _, _, old_err, new_err in errors_for(rec):
                    if new_err > old_err + _FLOAT_TOL:
                        regressed_temporal = True
            for rec in env_recs:
                for _, _, old_err, new_err in errors_for(rec):
                    if new_err > old_err + _FLOAT_TOL:
                        regressed_env = True
            hard_violation = False
            for rec in hard_recs:
                for _, _, old_err, new_err in errors_for(rec):
                    if abs(new_err - old_err) > _FLOAT_TOL:
                        hard_violation = True

            if hard_violation or regressed_counter:
                updated = RepairProposal.from_dict({
                    **proposal.to_dict(),
                    "validation_reason": ("hard-negative-violation" if hard_violation
                                          else "counterexample-regression"),
                    "status": (RepairStatus.QUARANTINED if hard_violation
                               else RepairStatus.REJECTED).value})
                self._repairs[rid] = updated
                self._revision_next()
                return updated
            if regressed_temporal or regressed_env:
                updated = RepairProposal.from_dict({
                    **proposal.to_dict(), "status": RepairStatus.REJECTED.value})
                self._repairs[rid] = updated
                self._revision_next()
                return updated

            support_refs = tuple(rec["evidence_ref"] for rec in support_recs)
            counter_refs = tuple(rec["evidence_ref"] for rec in counter_recs)
            temporal_refs = tuple(rec["evidence_ref"] for rec in temporal_recs)
            env_refs = tuple(rec["evidence_ref"] for rec in env_recs)
            hard_refs = tuple(rec["evidence_ref"] for rec in hard_recs)
            validated = RepairProposal.from_dict({
                **proposal.to_dict(),
                "status": RepairStatus.VALIDATED.value,
                "support_evidence_refs": list(self._merge_refs(
                    proposal.support_evidence_refs, support_refs)),
                "counterexample_evidence_refs": list(self._merge_refs(
                    proposal.counterexample_evidence_refs, counter_refs)),
                "temporal_holdout_refs": list(self._merge_refs(
                    proposal.temporal_holdout_refs, temporal_refs)),
                "environment_holdout_refs": list(self._merge_refs(
                    proposal.environment_holdout_refs, env_refs)),
                "hard_negative_refs": list(self._merge_refs(
                    proposal.hard_negative_refs, hard_refs))})
            self._repairs[rid] = validated
            self._revision_next()
            return validated

    # -- applying a validated candidate ----------------------------------------------
    def apply_validated_candidate(self, repair_id: str) -> HypothesisModel:
        """Promote a VALIDATED repair into a new CANDIDATE hypothesis.

        The parent model is never modified and nothing is published. The new
        CANDIDATE enters the hypothesis set with a fresh lineage/version, a
        deterministic adoption prior, and a higher ``competition_revision``;
        the repair is recorded as traceable provenance. Exceeding
        ``max_hypotheses`` rejects the apply instead of evicting evidence.
        """
        with self._lock:
            rid = _text(repair_id, "repair_id")
            proposal = self._repairs.get(rid)
            if proposal is None:
                archived_repair = self._archived_record(rid, "repairs")
                if archived_repair is not None:
                    proposal = RepairProposal.from_dict(archived_repair)
            if proposal is None:
                raise AdaptiveValidationError("unknown repair_id")
            if proposal.status is not RepairStatus.VALIDATED:
                raise AdaptiveValidationError(
                    "only VALIDATED repairs can be applied")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            parent = hs.member(proposal.parent_hypothesis_id)
            if parent is None:
                raise AdaptiveValidationError(
                    "parent hypothesis is not in the current set")
            if (self.max_hypotheses is not None
                    and len(hs.members) >= self.max_hypotheses):
                raise AdaptiveValidationError(
                    f"apply would exceed max_hypotheses={self.max_hypotheses}; "
                    "candidates are never evicted and never overwrite parents")
            merged = _thaw_plain(parent.parameters)
            action_effect = dict(merged["action_effect"])
            for action_key, dims in proposal.patch.items():
                dim_map = dict(action_effect.get(action_key, {}))
                for dim, value in dims.items():
                    dim_map[dim] = float(value)
                action_effect[action_key] = dim_map
            merged["action_effect"] = action_effect
            merged["_provenance"] = {
                "repair_id": proposal.repair_id,
                "parent_hypothesis_id": parent.hypothesis_id,
                "parent_version": parent.version}
            model = HypothesisModel(
                hypothesis_id=self._new_id("hypothesis"),
                lineage_id=self._new_id("lineage"),
                environment_scope=parent.environment_scope,
                relation_kind=parent.relation_kind,
                parameters=merged,
                status=HypothesisStatus.CANDIDATE,
                version=proposal.candidate_version)
            model_digest = _digest({"parameters": _json(model.parameters)})
            for member in hs.members:
                if _digest({"parameters": _json(member.parameters)}) == model_digest:
                    raise AdaptiveValidationError(
                        "candidate duplicates an existing member; rejecting apply")
            n = len(hs.members)
            share = 1.0 / float(n + 1)
            new_beliefs: dict[str, float] = {}
            for member in hs.members:
                new_beliefs[member.hypothesis_id] = float(
                    hs.beliefs[member.hypothesis_id]) * (1.0 - share)
            new_beliefs[model.hypothesis_id] = share
            new_set = HypothesisSet(
                set_id=hs.set_id,
                members=tuple(hs.members) + (model,),
                beliefs=new_beliefs,
                competition_revision=hs.competition_revision + 1)
            self._hypothesis_set = new_set
            self._repair_trace[rid] = model.hypothesis_id
            self._revision_next()
            return model

    # -- CRP schema candidates (M-G4) -------------------------------------------------
    def propose_schema_candidate(self, *, parameters: Any,
                                 environment_scope: str,
                                 relation_kind: str,
                                 provenance: Any) -> HypothesisModel:
        """Enter a CRP-grown schema as a fresh CANDIDATE hypothesis.

        This is the growth entry the allocation core calls when the
        posterior opens a new table: a ``provenance`` mapping carrying
        ``{crp_allocation_id, trigger_event_id, base_likelihood,
        nearest_schema_id}`` records why the table opened.  It is the
        only sibling of ``apply_validated_candidate`` and shares its
        discipline: the parent-less model joins the set as CANDIDATE
        with a fresh lineage, an adoption share of the belief mass, and
        NO validation shortcut -- influencing behaviour still requires
        the exact same downstream evidence pipeline as repair-grown
        candidates.  A candidate whose action_effect duplicates an
        existing member is rejected instead of admitted twice.
        """
        with self._lock:
            scope = _text(environment_scope, "environment_scope")
            kind = _text(relation_kind, "relation_kind")
            prov = _map(provenance, "provenance")
            required = ("crp_allocation_id", "trigger_event_id",
                       "base_likelihood", "nearest_schema_id")
            for key in required:
                if key not in prov:
                    raise AdaptiveValidationError(
                        f"provenance must contain {key}")
            _text(prov["crp_allocation_id"], "provenance.crp_allocation_id")
            _text(prov["trigger_event_id"], "provenance.trigger_event_id")
            base_likelihood = _scalar(prov["base_likelihood"],
                                      "provenance.base_likelihood")
            if not 0.0 <= base_likelihood <= 1.0:
                raise AdaptiveValidationError(
                    "provenance.base_likelihood must be within [0, 1]")
            clean_provenance = {key: _json(prov[key]) for key in required}
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            if (self.max_hypotheses is not None
                    and len(hs.members) >= self.max_hypotheses):
                raise AdaptiveValidationError(
                    f"proposal would exceed max_hypotheses={self.max_hypotheses}; "
                    "candidates are never evicted and never overwrite parents")
            merged = _thaw_plain(_parameters(parameters, "parameters"))
            merged["_provenance"] = clean_provenance
            model = HypothesisModel(
                hypothesis_id=self._new_id("hypothesis"),
                lineage_id=self._new_id("lineage"),
                environment_scope=scope,
                relation_kind=kind,
                parameters=merged,
                status=HypothesisStatus.CANDIDATE,
                version=1)
            effect_digest = _digest(
                {"action_effect": _json(model.action_effect)})
            for member in hs.members:
                if _digest({"action_effect": _json(
                        member.action_effect)}) == effect_digest:
                    raise AdaptiveValidationError(
                        "schema candidate duplicates an existing member's "
                        "action_effect; rejecting proposal")
            for entry in self._quarantined.values():
                if entry["digest"] == effect_digest:
                    raise AdaptiveValidationError(
                        "schema candidate matches a quarantined member's "
                        "action_effect; rejecting proposal (oscillation "
                        "guard)")
            n = len(hs.members)
            share = 1.0 / float(n + 1)
            new_beliefs: dict[str, float] = {}
            for member in hs.members:
                new_beliefs[member.hypothesis_id] = float(
                    hs.beliefs[member.hypothesis_id]) * (1.0 - share)
            new_beliefs[model.hypothesis_id] = share
            new_set = HypothesisSet(
                set_id=hs.set_id,
                members=tuple(hs.members) + (model,),
                beliefs=new_beliefs,
                competition_revision=hs.competition_revision + 1)
            self._hypothesis_set = new_set
            self._revision_next()
            return model

    def quarantine_hypothesis(self, hypothesis_id: str, *,
                              reason_ref: str) -> HypothesisModel:
        """Remove a member from the active competition as QUARANTINED.

        Falsification pruning (M-G4 spec section 4) calls this when a
        CRP-grown schema fails its holdout comparison: the member leaves
        the active set (which keeps at least two competitors), the model
        is retained verbatim in a deny registry whose action_effect
        digest blocks identical re-proposals, and the belief mass
        redistributes over the remaining members.  The DN twin node is
        transitioned by the binding layer and never deleted.
        """
        with self._lock:
            hid = _text(hypothesis_id, "hypothesis_id")
            reason = _text(reason_ref, "reason_ref")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            member = hs.member(hid)
            if member is None:
                raise AdaptiveValidationError(
                    "hypothesis is not in the current set")
            if hid in self._quarantined:
                raise AdaptiveValidationError("hypothesis is already quarantined")
            remaining = tuple(m for m in hs.members if m.hypothesis_id != hid)
            if len(remaining) < 2:
                raise AdaptiveValidationError(
                    "quarantine would leave fewer than two active competitors")
            rest = sum(float(hs.beliefs[m.hypothesis_id]) for m in remaining)
            if rest <= 0.0:
                raise AdaptiveValidationError("remaining beliefs have no mass")
            new_beliefs = {m.hypothesis_id: float(hs.beliefs[m.hypothesis_id]) / rest
                           for m in remaining}
            new_set = HypothesisSet(
                set_id=hs.set_id, members=remaining, beliefs=new_beliefs,
                competition_revision=hs.competition_revision + 1)
            quarantined = HypothesisModel.from_dict(
                {**member.to_dict(),
                 "status": HypothesisStatus.QUARANTINED.value})
            self._quarantined[hid] = {
                "digest": _digest({"action_effect": _json(
                    quarantined.action_effect)}),
                "reason_ref": reason,
                "model": quarantined.to_dict()}
            self._hypothesis_set = new_set
            self._revision_next()
            return quarantined

    def read_quarantined(self) -> tuple[HypothesisModel, ...]:
        """Return every quarantined schema model, deterministically ordered."""
        with self._lock:
            return tuple(
                HypothesisModel.from_dict(self._quarantined[hid]["model"])
                for hid in sorted(self._quarantined))

    # -- proposals ---------------------------------------------------------------------
    def propose_condition(self, *, source_kind: Any, claim: str,
                          evidence_refs: Any, required_resources: Any = (),
                          required_permissions: Any = (), risk: str = "low",
                          reversible: bool = True,
                          status: Any = "PROPOSED") -> ConditionProposal:
        """Create an AGENT/USER/VERIFIER condition proposal; AGENT stays PROPOSED."""
        with self._lock:
            proposal = ConditionProposal(
                condition_id=self._new_id("condition"),
                source_kind=source_kind, claim=claim, evidence_refs=evidence_refs,
                required_resources=required_resources,
                required_permissions=required_permissions, risk=risk,
                reversible=reversible, status=status)
            self._put(self._conditions, proposal.condition_id, proposal,
                      kind="conditions")
            self._revision_next()
            return proposal

    def propose_goal(self, *, proposer_kind: Any, description: str,
                     reason_refs: Any = (), prerequisites: Any = (),
                     resource_request: Any = (), permission_request: Any = (),
                     expected_outcomes: Any = (), stop_conditions: Any = (),
                     risk: str = "low", status: Any = "PROPOSED") -> GoalProposal:
        """Create a USER/AGENT goal proposal; AGENT can never self-accept."""
        with self._lock:
            proposal = GoalProposal(
                goal_id=self._new_id("goal"), proposer_kind=proposer_kind,
                description=description, reason_refs=reason_refs,
                prerequisites=prerequisites, resource_request=resource_request,
                permission_request=permission_request,
                expected_outcomes=expected_outcomes,
                stop_conditions=stop_conditions, risk=risk, status=status)
            self._put(self._goals, proposal.goal_id, proposal, kind="goals")
            self._revision_next()
            return proposal

    def accept_condition(self, condition_id: str,
                         actor_kind: str = "USER") -> ConditionProposal:
        """Accept a PROPOSED condition; only USER/VERIFIER may act as acceptors."""
        with self._lock:
            actor = _text(actor_kind, "actor_kind").upper()
            if actor not in {"USER", "VERIFIER"}:
                raise AdaptiveValidationError(
                    "only USER/VERIFIER may accept conditions; AGENT acceptance "
                    "is rejected (stable)")
            cid = _text(condition_id, "condition_id")
            proposal = self._conditions.get(cid)
            if proposal is None:
                archived_condition = self._archived_record(cid, "conditions")
                if archived_condition is not None:
                    proposal = ConditionProposal.from_dict(archived_condition)
            if proposal is None:
                raise AdaptiveValidationError("unknown condition_id")
            if proposal.source_kind is ConditionSourceKind.AGENT:
                raise AdaptiveValidationError(
                    "AGENT conditions may never be accepted (stable rejection)")
            if proposal.status is not ConditionStatus.PROPOSED:
                raise AdaptiveValidationError("condition is not PROPOSED")
            updated = ConditionProposal.from_dict({
                **proposal.to_dict(), "status": ConditionStatus.ACCEPTED.value})
            self._conditions[cid] = updated
            self._revision_next()
            return updated

    def accept_goal(self, goal_id: str, actor_kind: str = "USER") -> GoalProposal:
        """Accept a PROPOSED goal; only USER/VERIFIER may act as acceptors."""
        with self._lock:
            actor = _text(actor_kind, "actor_kind").upper()
            if actor not in {"USER", "VERIFIER"}:
                raise AdaptiveValidationError(
                    "only USER/VERIFIER may accept goals; AGENT acceptance is "
                    "rejected (stable)")
            gid = _text(goal_id, "goal_id")
            gid = _text(goal_id, "goal_id")
            proposal = self._goals.get(gid)
            if proposal is None:
                archived_goal = self._archived_record(gid, "goals")
                if archived_goal is not None:
                    proposal = GoalProposal.from_dict(archived_goal)
            if proposal is None:
                raise AdaptiveValidationError("unknown goal_id")
            if proposal.proposer_kind is GoalProposerKind.AGENT:
                raise AdaptiveValidationError(
                    "AGENT goals may never be accepted; the agent cannot "
                    "self-accept (stable rejection)")
            if proposal.status is not GoalStatus.PROPOSED:
                raise AdaptiveValidationError("goal is not PROPOSED")
            updated = GoalProposal.from_dict({
                **proposal.to_dict(), "status": GoalStatus.ACCEPTED.value})
            self._goals[gid] = updated
            self._revision_next()
            return updated

    # -- reads ---------------------------------------------------------------------------
    def read_state(self) -> Optional[ContinuousState]:
        """Return the frozen current ContinuousState (or None before observe)."""
        with self._lock:
            if self._current_state_id is None:
                return None
            return self._states[self._current_state_id]

    def read_frame(self, frame_id: Optional[str] = None) -> ObservationFrame | tuple[ObservationFrame, ...]:
        """Return the current frozen frame, every retained frame, or one archived.

        With an id, a frame that has left the bounded working set is still
        resolved from the durable archive by its original id.
        """
        with self._lock:
            if frame_id is None:
                return tuple(self._frames.values())
            fid = _text(frame_id, "frame_id")
            frame = self._resolve_frame(fid)
            if frame is None:
                raise AdaptiveValidationError("unknown frame_id")
            return frame

    def _resolve_frame(self, frame_id: str) -> Optional[ObservationFrame]:
        """Resolve one frame from the working set, then from the durable archive."""
        frame = self._frames.get(frame_id)
        if frame is not None:
            return frame
        archived = self._archived_record(frame_id, "frames")
        return None if archived is None else ObservationFrame.from_dict(archived)

    def _resolve_prediction(self, prediction_id: str) -> Optional[PredictionRecord]:
        record = self._predictions.get(prediction_id)
        if record is not None:
            return record
        archived = self._archived_record(prediction_id, "predictions")
        return None if archived is None else PredictionRecord.from_dict(archived)

    def read_hypotheses(self) -> Optional[HypothesisSet]:
        """Return the frozen installed HypothesisSet (or None)."""
        with self._lock:
            return self._hypothesis_set

    def read_prediction(self, prediction_id: Optional[str] = None,
                        ) -> PredictionRecord | tuple[PredictionRecord, ...]:
        """Return one frozen prediction (working set or archive) or all retained."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._predictions.values())
            pid = _text(prediction_id, "prediction_id")
            record = self._resolve_prediction(pid)
            if record is None:
                raise AdaptiveValidationError("unknown prediction_id")
            return record

    def read_error(self, prediction_id: Optional[str] = None,
                   ) -> ErrorField | tuple[ErrorField, ...]:
        """Return one frozen error field or every retained error field."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._errors.values())
            pid = _text(prediction_id, "prediction_id")
            field = self._errors.get(pid)
            if field is None:
                archived = self._archived_record(pid, "errors")
                if archived is not None:
                    field = ErrorField.from_dict(archived)
            if field is None:
                raise AdaptiveValidationError("unknown prediction_id")
            return field

    def read_attribution(self, prediction_id: Optional[str] = None,
                         ) -> AttributionCase | tuple[AttributionCase, ...]:
        """Return one frozen attribution case or every retained case."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._attributions.values())
            pid = _text(prediction_id, "prediction_id")
            case = self._attributions.get(pid)
            if case is None:
                archived = self._archived_record(pid, "attributions")
                if archived is not None:
                    case = AttributionCase.from_dict(archived)
            if case is None:
                raise AdaptiveValidationError("unknown prediction_id")
            return case

    def read_probe(self, probe_id: Optional[str] = None,
                   ) -> ProbePlan | tuple[ProbePlan, ...]:
        """Return one frozen probe plan or every retained plan."""
        with self._lock:
            if probe_id is None:
                return tuple(self._probes.values())
            pid = _text(probe_id, "probe_id")
            plan = self._probes.get(pid)
            if plan is None:
                archived = self._archived_record(pid, "probes")
                if archived is not None:
                    plan = ProbePlan.from_dict(archived)
            if plan is None:
                raise AdaptiveValidationError("unknown probe_id")
            return plan

    def read_repair(self, repair_id: Optional[str] = None,
                    ) -> RepairProposal | tuple[RepairProposal, ...]:
        """Return one frozen repair proposal or every retained proposal."""
        with self._lock:
            if repair_id is None:
                return tuple(self._repairs.values())
            rid = _text(repair_id, "repair_id")
            proposal = self._repairs.get(rid)
            if proposal is None:
                archived = self._archived_record(rid, "repairs")
                if archived is not None:
                    proposal = RepairProposal.from_dict(archived)
            if proposal is None:
                raise AdaptiveValidationError("unknown repair_id")
            return proposal

    def read_condition(self, condition_id: Optional[str] = None,
                       ) -> ConditionProposal | tuple[ConditionProposal, ...]:
        """Return one frozen condition proposal or every retained proposal."""
        with self._lock:
            if condition_id is None:
                return tuple(self._conditions.values())
            cid = _text(condition_id, "condition_id")
            proposal = self._conditions.get(cid)
            if proposal is None:
                archived = self._archived_record(cid, "conditions")
                if archived is not None:
                    proposal = ConditionProposal.from_dict(archived)
            if proposal is None:
                raise AdaptiveValidationError("unknown condition_id")
            return proposal

    def read_goal(self, goal_id: Optional[str] = None,
                  ) -> GoalProposal | tuple[GoalProposal, ...]:
        """Return one frozen goal proposal or every retained proposal."""
        with self._lock:
            if goal_id is None:
                return tuple(self._goals.values())
            gid = _text(goal_id, "goal_id")
            proposal = self._goals.get(gid)
            if proposal is None:
                archived = self._archived_record(gid, "goals")
                if archived is not None:
                    proposal = GoalProposal.from_dict(archived)
            if proposal is None:
                raise AdaptiveValidationError("unknown goal_id")
            return proposal

    # -- serialization -------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON snapshot of every bounded public state.

        T27：**快照在锁内取，结构在锁外拼**。旧实现在核心锁内把整份字典
        （19 MB 的 `frames/states/predictions/errors/...` 展开）构造出来，实测
        后台检查点线程单次持锁最长 6.2 s；转移线程在这段时间里取不到核心锁，
        直接把转移间隔的 p50/p90 拉长（T26 §6 的代价，T27 定位到这一条）。

        锁内只做**引用与标量的浅拷贝**（所有记录类型都是 `@dataclass(frozen=True)`，
        取到引用之后内容不会再变；`_put` 只会替换字典项，不会原地修改记录），
        锁外才调用各记录的 `to_dict()`。快照的**一致性语义不变**：它仍然精确
        对应"取锁那一刻"的状态，`revision`/`ordinal` 与所包含的记录同源。
        """
        with self._lock:
            frames = tuple(self._frames.values())
            states = tuple(self._states.values())
            predictions = tuple(self._predictions.values())
            errors = tuple(self._errors.values())
            attributions = tuple(self._attributions.values())
            probes = tuple(self._probes.values())
            repairs = tuple(self._repairs.values())
            conditions = tuple(self._conditions.values())
            goals = tuple(self._goals.values())
            hypothesis_set = self._hypothesis_set
            repair_trace = dict(self._repair_trace)
            quarantined = [dict(self._quarantined[hid])
                           for hid in sorted(self._quarantined)]
            residual = self._residual_section()
            retention = self._retention_section()
            scalars = (self.core_id, self.max_history, self.max_hypotheses,
                       self._revision, self._ordinal, self._current_state_id,
                       self._current_frame_id)
        core_id, max_history, max_hypotheses, revision, ordinal, \
            current_state_id, current_frame_id = scalars
        return {
            "schema": self.SCHEMA,
            "version": 1,
            "core_id": core_id,
            "config": {"max_history": max_history,
                       "max_hypotheses": max_hypotheses},
            "revision": revision,
            "ordinal": ordinal,
            "current_state_id": current_state_id,
            "current_frame_id": current_frame_id,
            "frames": [f.to_dict() for f in frames],
            "states": [s.to_dict() for s in states],
            "hypothesis_set": None if hypothesis_set is None
            else hypothesis_set.to_dict(),
            "predictions": [p.to_dict() for p in predictions],
            "errors": [e.to_dict() for e in errors],
            "attributions": [a.to_dict() for a in attributions],
            "probes": [p.to_dict() for p in probes],
            "repairs": [r.to_dict() for r in repairs],
            "conditions": [c.to_dict() for c in conditions],
            "goals": [g.to_dict() for g in goals],
            "repair_trace": repair_trace,
            "quarantined": quarantined,
            **residual,
            **retention,
        }

    def _residual_section(self) -> dict[str, Any]:
        """Optional checkpoint section for the hypothesis residual statistics.

        It is omitted entirely when no member has settled a probe, so a core that
        never ran a competition produces the exact pre-T16 snapshot. The stored
        values are only **sufficient statistics of the member's own residuals**
        (per-dimension counts and ``Σr²``) — they contain no weight, scale,
        learning rate or any other tunable value, and the likelihood rule that
        consumes them is a pure function in
        ``xiaomeng.learning.hypothesis_competition``.
        """
        if not self._hypothesis_stats:
            return {}
        return {"hypothesis_residuals": {
            hid: (stats.to_dict() if hasattr(stats, "to_dict") else dict(stats))
            for hid, stats in sorted(self._hypothesis_stats.items())}}

    def _retention_section(self) -> dict[str, Any]:
        """Optional checkpoint section for the durable archive.

        It is omitted entirely when no archive is configured, so a core without
        retention produces the exact pre-T3 snapshot and every existing
        checkpoint stays byte-comparable.
        """
        if self._archive_path is None:
            return {}
        return {"retention": {
            "path": self._archive_path,
            "records": self._archived_records,
            "head_sha256": self._archived_head_sha256,
            "state_ordinal": self._state_ordinal,
        }}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AdaptiveCore":
        """Restore a strictly validated core; locks and runtime state are rebuilt."""
        if not isinstance(value, Mapping):
            raise AdaptiveValidationError("core snapshot must be a mapping")
        expected_keys = {
            "schema", "version", "core_id", "config", "revision", "ordinal",
            "current_state_id", "current_frame_id", "frames", "states",
            "hypothesis_set", "predictions", "errors", "attributions", "probes",
            "repairs", "conditions", "goals", "repair_trace",
        }
        # "quarantined" (M-G4), "retention" (T3) and "hypothesis_residuals"
        # (T16) are the optional keys: pre-M-G4 / pre-T3 / pre-T16 snapshots
        # restore unchanged, and an unknown key is still rejected so no future
        # format can be silently misread.
        optional_keys = {"quarantined", "retention", "hypothesis_residuals"}
        if (expected_keys - set(value)) or (set(value) - expected_keys - optional_keys):
            raise AdaptiveValidationError("core snapshot fields are invalid")
        if value.get("schema") != cls.SCHEMA:
            raise AdaptiveValidationError("core snapshot schema mismatch")
        if value.get("version") != 1:
            raise AdaptiveValidationError("core snapshot version mismatch")
        core_id = _text(value.get("core_id"), "core_id")
        config = value.get("config")
        if not isinstance(config, Mapping) or set(config) != {
                "max_history", "max_hypotheses"}:
            raise AdaptiveValidationError("core config fields are invalid")
        rev = _int(value.get("revision"), "revision")
        ordinal = _int(value.get("ordinal"), "ordinal")
        core = cls(core_id=core_id, max_history=config.get("max_history"),
                   max_hypotheses=config.get("max_hypotheses"))
        core._revision = rev
        core._ordinal = ordinal

        frames = value.get("frames")
        if not isinstance(frames, (list, tuple)):
            raise AdaptiveValidationError("core frames must be a sequence")
        for item in frames:
            frame = ObservationFrame.from_dict(item)
            # Restoring never writes to the durable archive: an oversized
            # snapshot is rejected exactly as before instead of re-archiving.
            core._put(core._frames, frame.frame_id, frame, kind="frames",
                      archive=False)
        states = value.get("states")
        if not isinstance(states, (list, tuple)):
            raise AdaptiveValidationError("core states must be a sequence")
        for item in states:
            state = ContinuousState.from_dict(item)
            core._put(core._states, state.state_id, state, kind="states",
                      archive=False)
            cursor_key = (state.stream_id, state.environment_id)
            prior = core._stream_cursors.get(cursor_key)
            if prior is None or state.time_index > prior[2]:
                core._stream_cursors[cursor_key] = (
                    state.state_id, state.previous_frame_id or "", state.time_index)

        # State snapshots do not carry their own frame id.  Reconstruct each
        # context cursor from the corresponding state's frame predecessor and
        # the stored frames, preserving restart continuity without expanding
        # the checkpoint schema.
        for state in core._states.values():
            if state.previous_frame_id is None:
                candidates = [f for f in core._frames.values()
                              if f.stream_id == state.stream_id
                              and f.environment_id == state.environment_id
                              and f.time_index == state.time_index]
            else:
                candidates = [f for f in core._frames.values()
                              if f.stream_id == state.stream_id
                              and f.environment_id == state.environment_id
                              and f.time_index == state.time_index]
            if candidates:
                frame_id = candidates[0].frame_id
                key = (state.stream_id, state.environment_id)
                prior = core._stream_cursors.get(key)
                if prior is None or state.time_index >= prior[2]:
                    core._stream_cursors[key] = (state.state_id, frame_id, state.time_index)

        current_state_id = value.get("current_state_id")
        current_frame_id = value.get("current_frame_id")
        if current_state_id is not None:
            cid = _text(current_state_id, "current_state_id")
            if cid not in core._states:
                raise AdaptiveValidationError("current_state_id is not a stored state")
            core._current_state_id = cid
        if current_frame_id is not None:
            fid = _text(current_frame_id, "current_frame_id")
            if fid not in core._frames:
                raise AdaptiveValidationError("current_frame_id is not a stored frame")
            core._current_frame_id = fid

        # T3 retention: the working set stays exactly as snapshotted, while the
        # durable archive path, its declared record count/head and the
        # monotonic state ordinal are restored so a restart can address every
        # archived record.  The archive is attached lazily and verified on
        # first use; a snapshot without this section restores unchanged.
        core._state_ordinal = len(core._states)
        retention = value.get("retention")
        if retention is not None:
            if not isinstance(retention, Mapping) or set(retention) != {
                    "path", "records", "head_sha256", "state_ordinal"}:
                raise AdaptiveValidationError("core retention fields are invalid")
            archive_path = _text(retention["path"], "retention.path")
            records = _int(retention["records"], "retention.records")
            head_sha256 = _sha(retention["head_sha256"],
                               "retention.head_sha256", True)
            if (records == 0) != (head_sha256 is None):
                raise AdaptiveValidationError(
                    "core retention head does not match its record count")
            state_ordinal = _int(retention["state_ordinal"],
                                 "retention.state_ordinal")
            if state_ordinal < len(core._states):
                raise AdaptiveValidationError(
                    "core retention state_ordinal is behind the stored states")
            core._archive_path = archive_path
            core._archive_declared = (records, head_sha256)
            core._archived_records = records
            core._archived_head_sha256 = head_sha256
            core._state_ordinal = state_ordinal

        hypothesis_set = value.get("hypothesis_set")
        if hypothesis_set is not None:
            hs = HypothesisSet.from_dict(hypothesis_set)
            if (core.max_hypotheses is not None
                    and len(hs.members) > core.max_hypotheses):
                raise AdaptiveValidationError(
                    "restored hypothesis set exceeds max_hypotheses")
            if any(m.status not in (HypothesisStatus.CANDIDATE,
                                    HypothesisStatus.SHADOW) for m in hs.members):
                raise AdaptiveValidationError(
                    "restored hypothesis set contains non-CANDIDATE/SHADOW members")
            core._hypothesis_set = hs

        predictions = value.get("predictions")
        if not isinstance(predictions, (list, tuple)):
            raise AdaptiveValidationError("core predictions must be a sequence")
        for item in predictions:
            record = PredictionRecord.from_dict(item)
            core._put(core._predictions, record.prediction_id, record,
                      kind="predictions", archive=False)
        errors = value.get("errors")
        if not isinstance(errors, (list, tuple)):
            raise AdaptiveValidationError("core errors must be a sequence")
        for item in errors:
            error_field = ErrorField.from_dict(item)
            core._put(core._errors, error_field.prediction_id, error_field,
                      kind="errors", archive=False)
        attributions = value.get("attributions")
        if not isinstance(attributions, (list, tuple)):
            raise AdaptiveValidationError("core attributions must be a sequence")
        for item in attributions:
            case = AttributionCase.from_dict(item)
            core._put(core._attributions, case.prediction_id, case,
                      kind="attributions", archive=False)
        probes = value.get("probes")
        if not isinstance(probes, (list, tuple)):
            raise AdaptiveValidationError("core probes must be a sequence")
        for item in probes:
            plan = ProbePlan.from_dict(item)
            core._put(core._probes, plan.probe_id, plan, kind="probes",
                      archive=False)
        repairs = value.get("repairs")
        if not isinstance(repairs, (list, tuple)):
            raise AdaptiveValidationError("core repairs must be a sequence")
        for item in repairs:
            proposal = RepairProposal.from_dict(item)
            core._put(core._repairs, proposal.repair_id, proposal,
                      kind="repairs", archive=False)
        conditions = value.get("conditions")
        if not isinstance(conditions, (list, tuple)):
            raise AdaptiveValidationError("core conditions must be a sequence")
        for item in conditions:
            proposal = ConditionProposal.from_dict(item)
            core._put(core._conditions, proposal.condition_id, proposal,
                      kind="conditions", archive=False)
        goals = value.get("goals")
        if not isinstance(goals, (list, tuple)):
            raise AdaptiveValidationError("core goals must be a sequence")
        for item in goals:
            proposal = GoalProposal.from_dict(item)
            core._put(core._goals, proposal.goal_id, proposal, kind="goals",
                      archive=False)
        trace = value.get("repair_trace")
        if trace is None:
            trace = {}
        if not isinstance(trace, Mapping):
            raise AdaptiveValidationError("repair_trace must be a mapping")
        for key, val in trace.items():
            core._repair_trace[_text(key, "repair_trace key")] = _text(
                val, "repair_trace value")
        quarantined = value.get("quarantined") or ()
        if not isinstance(quarantined, (list, tuple)):
            raise AdaptiveValidationError("quarantined must be a sequence")
        for item in quarantined:
            if not isinstance(item, Mapping) or set(item) != {
                    "digest", "reason_ref", "model"}:
                raise AdaptiveValidationError("quarantine entries are invalid")
            model = HypothesisModel.from_dict(item["model"])
            if model.status is not HypothesisStatus.QUARANTINED:
                raise AdaptiveValidationError(
                    "quarantine entry status must be QUARANTINED")
            digest = _digest({"action_effect": _json(model.action_effect)})
            if digest != item["digest"]:
                raise AdaptiveValidationError(
                    "quarantine entry digest does not match its model")
            core._quarantined[model.hypothesis_id] = {
                "digest": digest,
                "reason_ref": _text(item["reason_ref"], "reason_ref"),
                "model": model.to_dict()}
        residuals = value.get("hypothesis_residuals") or {}
        if not isinstance(residuals, Mapping):
            raise AdaptiveValidationError("hypothesis_residuals must be a mapping")
        if residuals:
            from xiaomeng.learning.hypothesis_competition import (
                HypothesisResidualStats)
            for key, item in residuals.items():
                hid = _text(key, "hypothesis_residuals key")
                core._hypothesis_stats[hid] = HypothesisResidualStats.from_dict(item)
        return core


def _thaw_plain(x: Any) -> Any:
    """Deep-convert a frozen structure into plain mutable lists/dicts."""
    if isinstance(x, Mapping):
        return {k: _thaw_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_thaw_plain(v) for v in x]
    return x


__all__ = [
    "AdaptiveCore",
    "AdaptiveValidationError",
    "SCHEMA_VERSION",
    "PRODUCER",
    "ARCHIVE_SCHEMA_VERSION",
    "ARCHIVE_DIRNAME",
    "ARCHIVE_FILENAME",
    "AdaptiveArchiveError",
    "AdaptiveArchiveIntegrityError",
    "AdaptiveArchiveTornTailError",
    "ArchiveReceipt",
    "ArchiveVerification",
    "EvidenceArchive",
    "RetentionPolicy",
    "default_archive_path",
    "ObservationFrame",
    "ContinuousState",
    "HypothesisModel",
    "HypothesisSet",
    "PredictionRecord",
    "ErrorCell",
    "ErrorField",
    "AttributionCandidate",
    "AttributionCase",
    "ProbePlan",
    "RepairProposal",
    "ConditionProposal",
    "GoalProposal",
    "ObservationQuality",
    "SourceScope",
    "StateStatus",
    "HypothesisStatus",
    "PredictionStatus",
    "Alignment",
    "FieldAlignment",
    "AttributionLayer",
    "AttributionCandidateStatus",
    "AttributionStatus",
    "ProbeStatus",
    "RepairStatus",
    "ConditionSourceKind",
    "ConditionStatus",
    "GoalProposerKind",
    "GoalStatus",
]
