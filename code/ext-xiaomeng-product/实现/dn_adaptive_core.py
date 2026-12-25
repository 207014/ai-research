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
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field  # noqa: F401  (used by dataclasses)
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

SCHEMA_VERSION = "dn-adaptive-core-v1"
PRODUCER = "dn_adaptive_core"
_MODULE_LIMIT_MSG = (
    "module-level bounded simulation/candidate-growth core only: not production "
    "E2E, not a real body, not digital life, not consciousness, not 通用智能 evidence; "
    "candidates are never directly published and model text/fixtures are not facts"
)

_MAX_ABS = 1_000_000.0
_MAX_PREDICT = 2_000_000.0
_MAX_HISTORY_HARD_LIMIT = 1024
_MAX_HYPOTHESES_HARD_LIMIT = 64
_NORM_TOL = 1e-9
_FLOAT_TOL = 1e-9


class AdaptiveValidationError(ValueError):
    """Strict protocol/validation error raised for every invalid input."""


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
    if not isinstance(x, str) or not x.strip():
        raise AdaptiveValidationError(f"{name} action must be a non-empty string")
    if not x.isdigit() or str(int(x)) != x:
        raise AdaptiveValidationError(
            f"{name} action must be a non-negative integer string")
    return x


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
    """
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
        action = _int(action, "action")
        key = str(action)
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
        actions = sorted(int(a) for a in action_sets[0])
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
    def actions(self) -> tuple[int, ...]:
        """Sorted common action domain shared by every member."""
        keys = set(self.members[0].action_effect)
        return tuple(sorted(int(k) for k in keys))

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
        action = _int(action, "action")
        key = str(action)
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
    action: int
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
        action = _int(self.action, "action")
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
    """Frozen discriminative probe plan; nondiscriminating plans are rejected."""
    probe_id: str
    prediction_id: str
    hypothesis_ids: tuple[str, ...]
    chosen_action: int
    predicted_outcomes_by_hypothesis: Mapping[str, Mapping[str, float]]
    prior_beliefs: Mapping[str, float]
    expected_information_gain: float
    predicted_discrimination: float
    stop_conditions: tuple[str, ...]
    status: ProbeStatus = ProbeStatus.PROPOSED
    ledger_event_ref: Optional[str] = None
    ledger_event_sha256: Optional[str] = None
    reversible: bool = True

    def __post_init__(self) -> None:
        probe_id = _text(self.probe_id, "probe_id")
        prediction_id = _text(self.prediction_id, "prediction_id")
        hypothesis_ids = _text_tuple(self.hypothesis_ids, "hypothesis_ids")
        if len(hypothesis_ids) < 2 or len(set(hypothesis_ids)) != len(hypothesis_ids):
            raise AdaptiveValidationError(
                "probe requires at least two distinct hypothesis ids")
        action = _int(self.chosen_action, "chosen_action")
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
        for name, value in (("probe_id", probe_id), ("prediction_id", prediction_id),
                            ("hypothesis_ids", hypothesis_ids),
                            ("chosen_action", action),
                            ("predicted_outcomes_by_hypothesis", outcomes),
                            ("prior_beliefs", prior),
                            ("expected_information_gain", ig),
                            ("predicted_discrimination", discrimination),
                            ("stop_conditions", stop_conditions), ("status", status),
                            ("ledger_event_ref", ref), ("ledger_event_sha256", sha256),
                            ("reversible", reversible)):
            object.__setattr__(self, name, value)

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
                "reversible": self.reversible}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProbePlan":
        keys = {"probe_id", "prediction_id", "hypothesis_ids", "chosen_action",
                "predicted_outcomes_by_hypothesis", "prior_beliefs",
                "expected_information_gain", "predicted_discrimination",
                "stop_conditions", "status", "ledger_event_ref", "ledger_event_sha256",
                "reversible"}
        if not isinstance(value, Mapping) or set(value) != keys:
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
        if not isinstance(value, Mapping) or set(value) != keys:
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

    def __init__(self, *, core_id: str = "dn-adaptive-v1", max_history: int = 256,
                 max_hypotheses: int = 16) -> None:
        self.core_id = _text(core_id, "core_id")
        max_history = _int(max_history, "max_history", 1)
        if max_history > _MAX_HISTORY_HARD_LIMIT:
            raise AdaptiveValidationError(
                f"max_history exceeds the hard limit {_MAX_HISTORY_HARD_LIMIT}")
        max_hypotheses = _int(max_hypotheses, "max_hypotheses", 2)
        if max_hypotheses > _MAX_HYPOTHESES_HARD_LIMIT:
            raise AdaptiveValidationError(
                f"max_hypotheses exceeds the hard limit {_MAX_HYPOTHESES_HARD_LIMIT}")
        self.max_history = max_history
        self.max_hypotheses = max_hypotheses
        self._revision = 0
        self._ordinal = 0
        self._frames: dict[str, ObservationFrame] = {}
        self._states: dict[str, ContinuousState] = {}
        self._current_state_id: Optional[str] = None
        self._current_frame_id: Optional[str] = None
        self._hypothesis_set: Optional[HypothesisSet] = None
        self._predictions: dict[str, PredictionRecord] = {}
        self._errors: dict[str, ErrorField] = {}
        self._attributions: dict[str, AttributionCase] = {}
        self._probes: dict[str, ProbePlan] = {}
        self._repairs: dict[str, RepairProposal] = {}
        self._repair_trace: dict[str, str] = {}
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

    def _put(self, store: dict[str, Any], key: str, value: Any) -> None:
        if key not in store and len(store) >= self.max_history:
            raise AdaptiveValidationError(
                f"store capacity exceeded (max_history={self.max_history}); "
                "evidence is never silently evicted")
        store[key] = value

    @property
    def revision(self) -> int:
        """Current write revision (queries never raise it)."""
        with self._lock:
            return self._revision

    # -- observation -------------------------------------------------------------
    def observe(self, frame: ObservationFrame | Mapping[str, Any]) -> ContinuousState:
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
                if frame.stream_id != previous.stream_id or \
                        frame.environment_id != previous.environment_id:
                    raise AdaptiveValidationError(
                        "observation crosses stream or environment; rejected")
                if frame.time_index <= previous.time_index:
                    raise AdaptiveValidationError(
                        "observation time_index must strictly increase within "
                        "a stream/environment; backwards time rejected")
                previous_frame_id = self._current_frame_id
            if frame.frame_id in self._frames:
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
                revision=len(self._states))
            self._put(self._frames, frame.frame_id, frame)
            self._put(self._states, state.state_id, state)
            self._current_state_id = state.state_id
            self._current_frame_id = frame.frame_id
            self._revision_next()
            return state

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
            if len(hs.members) > self.max_hypotheses:
                raise AdaptiveValidationError(
                    f"hypothesis set exceeds max_hypotheses={self.max_hypotheses}")
            for m in hs.members:
                if m.status not in (HypothesisStatus.CANDIDATE, HypothesisStatus.SHADOW):
                    raise AdaptiveValidationError(
                        "cannot install PUBLISHED/REJECTED/QUARANTINED members; "
                        "nothing in this module publishes hypotheses")
            self._hypothesis_set = hs
            self._revision_next()

    # -- prediction --------------------------------------------------------------
    def predict(self, action: int, *,
                frame_id: Optional[str] = None) -> PredictionRecord:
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
            action = _int(action, "action")
            if frame_id is not None:
                frame_id = _text(frame_id, "frame_id")
                if frame_id != self._current_frame_id:
                    raise AdaptiveValidationError(
                        "predict frame_id must be the current state's frame")
            else:
                frame_id = self._current_frame_id
            if state.status is not StateStatus.ACTIVE:
                record = PredictionRecord(
                    prediction_id=self._new_id("prediction"),
                    frame_id=frame_id,
                    state_revision=state.revision,
                    hypothesis_predictions={},
                    action=action,
                    environment_id=state.environment_id,
                    time_index=state.time_index,
                    status=PredictionStatus.ABSTAIN)
                self._put(self._predictions, record.prediction_id, record)
                self._revision_next()
                return record
            if self._hypothesis_set is None:
                raise AdaptiveValidationError(
                    "no hypothesis set installed; cannot predict")
            hs = self._hypothesis_set
            predictions = hs.predictions(state.values, action)
            chosen_id = max(hs.beliefs, key=lambda hid: (hs.beliefs[hid], hid))
            record = PredictionRecord(
                prediction_id=self._new_id("prediction"),
                frame_id=frame_id,
                state_revision=state.revision,
                hypothesis_predictions=predictions,
                action=action,
                environment_id=state.environment_id,
                time_index=state.time_index,
                status=PredictionStatus.OPEN,
                chosen_hypothesis_id=chosen_id)
            self._put(self._predictions, record.prediction_id, record)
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
            if pid not in self._predictions:
                raise AdaptiveValidationError("unknown prediction_id")
            record = self._predictions[pid]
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
            source_frame = self._frames.get(record.frame_id)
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
                "ledger_event_ref": observed_frame.ledger_event_ref,
                "ledger_event_sha256": observed_frame.ledger_event_sha256})
            self._predictions[pid] = new_record
            self._put(self._errors, pid, field)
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
            if pid not in self._predictions:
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
            self._put(self._attributions, pid, case)
            self._revision_next()
            return case

    # -- probe planning ---------------------------------------------------------------
    def propose_probe(self, prediction_id: str) -> ProbePlan:
        """Freeze one discriminating probe over the installed hypothesis set.

        Uses the prediction's source-frame values as the deterministic probe
        input, chooses the discriminating action with maximum separation
        (ties to the lowest action) among the set's shared action domain,
        and computes a deterministic expected information gain. No action is
        executed; without real verification or reversibility the plan stays
        PROPOSED/UNRESOLVED. A set without any discriminating action raises a
        stable ``discrimination=0`` validation error and no probe is stored.
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            if pid not in self._predictions:
                raise AdaptiveValidationError("unknown prediction_id")
            record = self._predictions[pid]
            if record.status is PredictionStatus.ABSTAIN:
                raise AdaptiveValidationError(
                    "an ABSTAIN prediction cannot drive a probe")
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            hs = self._hypothesis_set
            source_frame = self._frames.get(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError("prediction source frame is missing")
            input_values = source_frame.values
            best_action: Optional[int] = None
            best_disc = -1.0
            best_outcomes: Optional[Mapping[str, Mapping[str, float]]] = None
            for action in hs.actions:
                outcomes = hs.predictions(input_values, action)
                disc = _predicted_discrimination(outcomes)
                if disc > best_disc or (
                        disc == best_disc and (
                            best_action is None or action < best_action)):
                    best_action = action
                    best_disc = disc
                    best_outcomes = outcomes
            if best_action is None or best_disc <= 0.0 or best_outcomes is None:
                raise AdaptiveValidationError(
                    "probe discrimination=0; no action in the hypothesis set "
                    "distinguishes at least two member predictions; a "
                    "nondiscriminating action is not an information-gain probe")
            ig = _expected_information_gain(hs.beliefs, best_outcomes)
            plan = ProbePlan(
                probe_id=self._new_id(
                    "probe", {"prediction_id": pid, "action": best_action}),
                prediction_id=pid,
                hypothesis_ids=tuple(h for h in best_outcomes),
                chosen_action=best_action,
                predicted_outcomes_by_hypothesis=best_outcomes,
                prior_beliefs=hs.beliefs,
                expected_information_gain=ig,
                predicted_discrimination=best_disc,
                stop_conditions=("complete_outcome_observed",))
            self._put(self._probes, plan.probe_id, plan)
            self._revision_next()
            return plan

    # -- probe settlement ---------------------------------------------------------------
    def settle_probe(self, probe_id: str,
                     observed_frame: ObservationFrame | Mapping[str, Any],
                     ledger_event_ref: str, ledger_event_sha256: str) -> ProbePlan:
        """Settle a probe with a COMPLETE, strictly aligned observed frame.

        Posterior is computed by an explicit deterministic likelihood:
        ``P(outcome | h) = 1`` exactly when the observed frame values equal
        hypothesis ``h``'s predicted outcome, else 0. A COMPLETE, aligned,
        ledger-bound observation updates beliefs and raises
        ``competition_revision`` into a NEW HypothesisSet (parents are never
        overwritten and nothing is ever published). Any unaligned or unknown
        observation returns the plan as UNRESOLVED with beliefs unchanged.
        """
        with self._lock:
            probe_ref = _text(probe_id, "probe_id")
            if probe_ref not in self._probes:
                raise AdaptiveValidationError("unknown probe_id")
            plan = self._probes[probe_ref]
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
            record = self._predictions.get(plan.prediction_id)
            if record is None:
                raise AdaptiveValidationError("probe prediction is missing")
            source_frame = self._frames.get(record.frame_id)
            if source_frame is None:
                raise AdaptiveValidationError("probe prediction source frame is missing")
            aligned = (
                observed_frame.quality is ObservationQuality.COMPLETE and
                observed_frame.stream_id == source_frame.stream_id and
                observed_frame.environment_id == record.environment_id and
                observed_frame.time_index == record.time_index + 1)
            if not aligned:
                unresolved = ProbePlan.from_dict({
                    **plan.to_dict(), "status": ProbeStatus.UNRESOLVED.value,
                    "ledger_event_ref": ref, "ledger_event_sha256": sha256})
                self._probes[probe_ref] = unresolved
                self._revision_next()
                return unresolved
            observed_values = observed_frame.values
            posterior: dict[str, float] = {}
            total = 0.0
            for hyp_id in plan.hypothesis_ids:
                prior = plan.prior_beliefs.get(hyp_id, 0.0)
                if prior <= 0.0:
                    continue
                if plan.predicted_outcomes_by_hypothesis[hyp_id] == observed_values:
                    posterior[hyp_id] = float(prior)
                    total += float(prior)
            if total <= 0.0:
                unresolved = ProbePlan.from_dict({
                    **plan.to_dict(), "status": ProbeStatus.UNRESOLVED.value,
                    "ledger_event_ref": ref, "ledger_event_sha256": sha256})
                self._probes[probe_ref] = unresolved
                self._revision_next()
                return unresolved
            for hyp_id in posterior:
                posterior[hyp_id] /= total
            if self._hypothesis_set is None:
                raise AdaptiveValidationError("no hypothesis set installed")
            current_set = self._hypothesis_set
            beliefs: dict[str, float] = {}
            for member in current_set.members:
                beliefs[member.hypothesis_id] = float(
                    posterior.get(member.hypothesis_id, 0.0))
            new_set = HypothesisSet(
                set_id=current_set.set_id,
                members=tuple(current_set.members),
                beliefs=beliefs,
                competition_revision=current_set.competition_revision + 1)
            settled = ProbePlan.from_dict({
                **plan.to_dict(), "status": ProbeStatus.SETTLED.value,
                "ledger_event_ref": ref, "ledger_event_sha256": sha256})
            self._probes[probe_ref] = settled
            self._hypothesis_set = new_set
            self._revision_next()
            return settled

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
        """
        with self._lock:
            pid = _text(prediction_id, "prediction_id")
            if pid not in self._predictions:
                raise AdaptiveValidationError("unknown prediction_id")
            record = self._predictions[pid]
            if record.status is not PredictionStatus.RESOLVED:
                raise AdaptiveValidationError(
                    "repair requires a RESOLVED prediction (fully aligned error)")
            if record.ledger_event_ref is None or record.ledger_event_sha256 is None:
                raise AdaptiveValidationError(
                    "repair requires a complete observed ledger fact (ref/hash); "
                    "a missing ledger reference is diagnostic-only")
            field = self._errors.get(pid)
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
            new_effect = float(cell.observed) - (
                float(cell.predicted) - float(old_effect))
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
            self._put(self._repairs, proposal.repair_id, proposal)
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
                "action": _int(item["action"], "action"),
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
            if rid not in self._repairs:
                raise AdaptiveValidationError("unknown repair_id")
            proposal = self._repairs[rid]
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

            def expected_new(old_pred: Mapping[str, float], action: int,
                             ) -> dict[str, float]:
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
                expected = expected_new(rec["old_prediction"], int(rec["action"]))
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
            if rid not in self._repairs:
                raise AdaptiveValidationError("unknown repair_id")
            proposal = self._repairs[rid]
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
            if len(hs.members) >= self.max_hypotheses:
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
            self._put(self._conditions, proposal.condition_id, proposal)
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
            self._put(self._goals, proposal.goal_id, proposal)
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
            if cid not in self._conditions:
                raise AdaptiveValidationError("unknown condition_id")
            proposal = self._conditions[cid]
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
            if gid not in self._goals:
                raise AdaptiveValidationError("unknown goal_id")
            proposal = self._goals[gid]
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

    def read_hypotheses(self) -> Optional[HypothesisSet]:
        """Return the frozen installed HypothesisSet (or None)."""
        with self._lock:
            return self._hypothesis_set

    def read_prediction(self, prediction_id: Optional[str] = None,
                        ) -> PredictionRecord | tuple[PredictionRecord, ...]:
        """Return one frozen prediction or every stored prediction."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._predictions.values())
            pid = _text(prediction_id, "prediction_id")
            if pid not in self._predictions:
                raise AdaptiveValidationError("unknown prediction_id")
            return self._predictions[pid]

    def read_error(self, prediction_id: Optional[str] = None,
                   ) -> ErrorField | tuple[ErrorField, ...]:
        """Return one frozen error field or every stored error field."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._errors.values())
            pid = _text(prediction_id, "prediction_id")
            if pid not in self._errors:
                raise AdaptiveValidationError("unknown prediction_id")
            return self._errors[pid]

    def read_attribution(self, prediction_id: Optional[str] = None,
                         ) -> AttributionCase | tuple[AttributionCase, ...]:
        """Return one frozen attribution case or every stored case."""
        with self._lock:
            if prediction_id is None:
                return tuple(self._attributions.values())
            pid = _text(prediction_id, "prediction_id")
            if pid not in self._attributions:
                raise AdaptiveValidationError("unknown prediction_id")
            return self._attributions[pid]

    def read_probe(self, probe_id: Optional[str] = None,
                   ) -> ProbePlan | tuple[ProbePlan, ...]:
        """Return one frozen probe plan or every stored plan."""
        with self._lock:
            if probe_id is None:
                return tuple(self._probes.values())
            pid = _text(probe_id, "probe_id")
            if pid not in self._probes:
                raise AdaptiveValidationError("unknown probe_id")
            return self._probes[pid]

    def read_repair(self, repair_id: Optional[str] = None,
                    ) -> RepairProposal | tuple[RepairProposal, ...]:
        """Return one frozen repair proposal or every stored proposal."""
        with self._lock:
            if repair_id is None:
                return tuple(self._repairs.values())
            rid = _text(repair_id, "repair_id")
            if rid not in self._repairs:
                raise AdaptiveValidationError("unknown repair_id")
            return self._repairs[rid]

    def read_condition(self, condition_id: Optional[str] = None,
                       ) -> ConditionProposal | tuple[ConditionProposal, ...]:
        """Return one frozen condition proposal or every stored proposal."""
        with self._lock:
            if condition_id is None:
                return tuple(self._conditions.values())
            cid = _text(condition_id, "condition_id")
            if cid not in self._conditions:
                raise AdaptiveValidationError("unknown condition_id")
            return self._conditions[cid]

    def read_goal(self, goal_id: Optional[str] = None,
                  ) -> GoalProposal | tuple[GoalProposal, ...]:
        """Return one frozen goal proposal or every stored proposal."""
        with self._lock:
            if goal_id is None:
                return tuple(self._goals.values())
            gid = _text(goal_id, "goal_id")
            if gid not in self._goals:
                raise AdaptiveValidationError("unknown goal_id")
            return self._goals[gid]

    # -- serialization -------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON snapshot of every bounded public state."""
        with self._lock:
            return {
                "schema": self.SCHEMA,
                "version": 1,
                "core_id": self.core_id,
                "config": {"max_history": self.max_history,
                           "max_hypotheses": self.max_hypotheses},
                "revision": self._revision,
                "ordinal": self._ordinal,
                "current_state_id": self._current_state_id,
                "current_frame_id": self._current_frame_id,
                "frames": [f.to_dict() for f in self._frames.values()],
                "states": [s.to_dict() for s in self._states.values()],
                "hypothesis_set": None if self._hypothesis_set is None
                else self._hypothesis_set.to_dict(),
                "predictions": [p.to_dict() for p in self._predictions.values()],
                "errors": [e.to_dict() for e in self._errors.values()],
                "attributions": [a.to_dict() for a in self._attributions.values()],
                "probes": [p.to_dict() for p in self._probes.values()],
                "repairs": [r.to_dict() for r in self._repairs.values()],
                "conditions": [c.to_dict() for c in self._conditions.values()],
                "goals": [g.to_dict() for g in self._goals.values()],
                "repair_trace": dict(self._repair_trace)}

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
        if set(value) != expected_keys:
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
            core._put(core._frames, frame.frame_id, frame)
        states = value.get("states")
        if not isinstance(states, (list, tuple)):
            raise AdaptiveValidationError("core states must be a sequence")
        for item in states:
            state = ContinuousState.from_dict(item)
            core._put(core._states, state.state_id, state)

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

        hypothesis_set = value.get("hypothesis_set")
        if hypothesis_set is not None:
            hs = HypothesisSet.from_dict(hypothesis_set)
            if len(hs.members) > core.max_hypotheses:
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
            core._put(core._predictions, record.prediction_id, record)
        errors = value.get("errors")
        if not isinstance(errors, (list, tuple)):
            raise AdaptiveValidationError("core errors must be a sequence")
        for item in errors:
            error_field = ErrorField.from_dict(item)
            core._put(core._errors, error_field.prediction_id, error_field)
        attributions = value.get("attributions")
        if not isinstance(attributions, (list, tuple)):
            raise AdaptiveValidationError("core attributions must be a sequence")
        for item in attributions:
            case = AttributionCase.from_dict(item)
            core._put(core._attributions, case.prediction_id, case)
        probes = value.get("probes")
        if not isinstance(probes, (list, tuple)):
            raise AdaptiveValidationError("core probes must be a sequence")
        for item in probes:
            plan = ProbePlan.from_dict(item)
            core._put(core._probes, plan.probe_id, plan)
        repairs = value.get("repairs")
        if not isinstance(repairs, (list, tuple)):
            raise AdaptiveValidationError("core repairs must be a sequence")
        for item in repairs:
            proposal = RepairProposal.from_dict(item)
            core._put(core._repairs, proposal.repair_id, proposal)
        conditions = value.get("conditions")
        if not isinstance(conditions, (list, tuple)):
            raise AdaptiveValidationError("core conditions must be a sequence")
        for item in conditions:
            proposal = ConditionProposal.from_dict(item)
            core._put(core._conditions, proposal.condition_id, proposal)
        goals = value.get("goals")
        if not isinstance(goals, (list, tuple)):
            raise AdaptiveValidationError("core goals must be a sequence")
        for item in goals:
            proposal = GoalProposal.from_dict(item)
            core._put(core._goals, proposal.goal_id, proposal)
        trace = value.get("repair_trace")
        if trace is None:
            trace = {}
        if not isinstance(trace, Mapping):
            raise AdaptiveValidationError("repair_trace must be a mapping")
        for key, val in trace.items():
            core._repair_trace[_text(key, "repair_trace key")] = _text(
                val, "repair_trace value")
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