"""One declared-target identity contract for observation, evidence and comparison.

The reference subject observes, acts and learns across *targets* (a window, a
region, a display, the whole desktop).  ``environment_holdout`` evidence means
"the same action on a **different** target", and the drive's environment gap
measures "how many different targets this action identity was really observed
on".  Both are only meaningful when the target has one identity that is the
same everywhere it appears:

    declaration -> observation frame -> durable evidence entry -> comparison

Before this contract, the continuous runtime hardcoded the frame's capture
label (``"continuous-observer"``) and fell back to it as the target, so every
evidence entry carried that one constant: cross-target evidence could never
exist (the repair chain waited forever) and the drive's environment gap was a
saturated constant.

The identity is derived from the body's **own declaration** -- the organ
``target_scope`` facts the real-machine authorization already matches against
(``capture_scope`` / ``display_id`` / ``process`` / ``process_id`` / ``hwnd`` /
``region``).  It is deliberately *not* derived from a frame id string, a window
title, a transport label, or a string handed in by a caller.

Properties this module guarantees:

* deterministic and reproducible -- the same declaration always yields the same
  string (no wall clock, no random source, no ordering dependence);
* different targets are decidable differences -- a different hwnd, region,
  process, process id or display yields a different string;
* fail-closed -- a declaration that cannot determine a stable identity (for
  example a window declared only by a title) yields the explicit
  :data:`UNDECLARED_TARGET_ID` marker plus a stable reason code, never a
  fabricated constant identity;
* legacy-safe -- transport labels written by earlier runs
  (:data:`LEGACY_UNDECLARED_TARGET_IDS`) are read as "undeclared target" and can
  never stand in for a second target in a cross-target comparison.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "CAPTURE_SCOPES",
    "LEGACY_UNDECLARED_TARGET_IDS",
    "SOURCE_SEGMENT_IDENTITY_PREFIX",
    "SOURCE_SEGMENT_SCOPE",
    "TARGET_IDENTITY_FACT_KEYS",
    "TARGET_IDENTITY_SCHEMA",
    "UNDECLARED_REASON_DISPLAY_NEEDS_DISPLAY_ID",
    "UNDECLARED_REASON_FACTS_MALFORMED",
    "UNDECLARED_REASON_REGION_NEEDS_REGION",
    "UNDECLARED_REASON_SCOPE_INVALID",
    "UNDECLARED_REASON_SCOPE_UNDECLARED",
    "UNDECLARED_REASON_SEGMENT_NEEDS_PARTITION",
    "UNDECLARED_REASON_WINDOW_NEEDS_HWND_OR_PROCESS",
    "UNDECLARED_TARGET_ID",
    "TargetIdentityResolution",
    "TargetIdentityUndetermined",
    "declared_target_identity",
    "is_canonical_declared_target_identity",
    "is_declared_target_identity",
    "resolve_declared_target_identity",
    "target_identity_differs",
]

#: Version tag inside every derived identity document.
TARGET_IDENTITY_SCHEMA = "body-declared-target-v1"

#: The declared capture surfaces a body can be bound to (the body surface
#: vocabulary, not a task/device name).  ``source-segment`` is the declared
#: **non-screen** domain: a read-only source whose declared partition manifest
#: maps the reading position to one partition identity
#: (``source-segment:<index>:<sha256(title)[:16]>``).  The screen scopes keep
#: their exact former meaning and document format; the new domain is additive.
CAPTURE_SCOPES = ("desktop", "display", "window", "region", "source-segment")

#: The declared non-screen capture domain (one declared partition of a
#: read-only source; the partition of the moment is per-observation).
SOURCE_SEGMENT_SCOPE = "source-segment"

#: Prefix of every source-segment partition identity.  The digest is the first
#: 16 hex digits of sha256 over the declared partition title -- stable,
#: recomputable and free of any transport label.
SOURCE_SEGMENT_IDENTITY_PREFIX = "source-segment:"

#: The declared target facts that form the identity.  ``window_title`` is
#: deliberately absent: a title is a relabellable label, so it can never be an
#: identity (the real-machine grant matching refuses to match on it for the
#: same reason).  The source-segment facts are additive: a screen declaration
#: carries neither of them, and a source-segment declaration carries neither
#: screen fact.
TARGET_IDENTITY_FACT_KEYS = (
    "capture_scope", "display_id", "process", "process_id", "hwnd", "region",
    "segment_index", "segment_title_digest")

#: Stable marker for "this observation carries no declared target identity".
#: It is a refusal marker, not an identity: it is excluded from every
#: "different target" comparison.
UNDECLARED_TARGET_ID = "target:undeclared"

#: Transport/legacy labels earlier runs wrote where a target identity belongs.
#: They are read as "undeclared target" and must never count as another target.
LEGACY_UNDECLARED_TARGET_IDS = frozenset({"continuous-observer"})

UNDECLARED_REASON_SCOPE_UNDECLARED = "target-scope-undeclared"
UNDECLARED_REASON_SCOPE_INVALID = "target-scope-invalid"
UNDECLARED_REASON_FACTS_MALFORMED = "target-facts-malformed"
UNDECLARED_REASON_WINDOW_NEEDS_HWND_OR_PROCESS = "window-target-needs-hwnd-or-process"
UNDECLARED_REASON_REGION_NEEDS_REGION = "region-target-needs-region"
UNDECLARED_REASON_DISPLAY_NEEDS_DISPLAY_ID = "display-target-needs-display-id"
UNDECLARED_REASON_SEGMENT_NEEDS_PARTITION = "source-segment-target-needs-partition"

_JSON_SEPARATORS = (",", ":")
_IDENTITY_PREFIX = "target:"
_SEGMENT_TITLE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{16}")
_SEGMENT_IDENTITY_PATTERN = re.compile(r"source-segment:(0|[1-9][0-9]*):([0-9a-f]{16})")


class TargetIdentityUndetermined(ValueError):
    """The declaration cannot determine a stable target identity (fail closed)."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(f"{reason_code}: {detail}")
        self.reason_code = reason_code
        self.detail = detail


@dataclass(frozen=True)
class TargetIdentityResolution:
    """One honest answer to "which target does this body declare?".

    Either a derived identity (``reason_code is None``) or the undeclared
    marker plus a stable reason.  There is no third state and no fallback.
    """

    target_id: str
    reason_code: str | None
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("target identity must be a non-empty string")
        if not isinstance(self.detail, str) or not self.detail:
            raise ValueError("target identity detail must be a non-empty string")
        if self.reason_code is None:
            if not is_declared_target_identity(self.target_id):
                raise ValueError(
                    "a declared target identity must not be the undeclared marker")
        else:
            if not isinstance(self.reason_code, str) or not self.reason_code:
                raise ValueError("an undeclared target must name a stable reason code")
            if self.target_id != UNDECLARED_TARGET_ID:
                raise ValueError(
                    "an undetermined target can only carry the undeclared marker")

    @property
    def declared(self) -> bool:
        return self.reason_code is None


class _MalformedFact(ValueError):
    """One declared fact cannot be read as the fact it claims to be."""


def _optional_text(facts: Mapping[str, Any], key: str) -> str | None:
    value = facts.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _MalformedFact(f"declared {key} must be a string or None")
    stripped = value.strip()
    if not stripped:
        raise _MalformedFact(f"declared {key} is blank")
    return stripped


def _optional_int(facts: Mapping[str, Any], key: str) -> int | None:
    value = facts.get(key)
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        # A bool is never an int handle/pid and no string is parsed into one.
        raise _MalformedFact(f"declared {key} must be a positive int or None")
    return value


def _optional_non_negative_int(facts: Mapping[str, Any], key: str) -> int | None:
    value = facts.get(key)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        # A bool is never an index and no string is parsed into one.  Unlike a
        # process id / handle, the first declared partition is index 0.
        raise _MalformedFact(f"declared {key} must be a non-negative int or None")
    return value


def _optional_segment_digest(facts: Mapping[str, Any], key: str) -> str | None:
    value = facts.get(key)
    if value is None:
        return None
    if not isinstance(value, str) \
            or _SEGMENT_TITLE_DIGEST_PATTERN.fullmatch(value) is None:
        raise _MalformedFact(
            f"declared {key} must be 16 lowercase hex digits "
            "(sha256 of the declared partition title, truncated)")
    return value


def _optional_region(facts: Mapping[str, Any]) -> tuple[int, ...] | None:
    value = facts.get("region")
    if value is None:
        return None
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(type(item) is not int for item in value)
            or value[2] <= 0 or value[3] <= 0):
        raise _MalformedFact(
            "declared region must be (x, y, width, height) positive ints")
    return tuple(value)


def _undeclared(reason_code: str, detail: str) -> TargetIdentityResolution:
    return TargetIdentityResolution(
        target_id=UNDECLARED_TARGET_ID, reason_code=reason_code, detail=detail)


def resolve_declared_target_identity(
    scope: Mapping[str, Any] | None,
) -> TargetIdentityResolution:
    """Derive the declared target identity from one organ ``target_scope``.

    Returns the derived identity, or -- fail closed -- the undeclared marker
    with a stable reason code.  Nothing is guessed and nothing is coerced: a
    declaration that cannot name its target is reported, never replaced by a
    default identity.
    """
    if scope is None:
        facts: Mapping[str, Any] = {}
    elif isinstance(scope, Mapping):
        facts = scope
    else:
        return _undeclared(
            UNDECLARED_REASON_SCOPE_UNDECLARED,
            "the body declares no target scope mapping, so no target identity "
            "can be derived")
    raw_scope = facts.get("capture_scope")
    if raw_scope is None:
        return _undeclared(
            UNDECLARED_REASON_SCOPE_UNDECLARED,
            "the body declares no capture_scope, so the target surface is "
            "unknown and no identity can be derived")
    if not isinstance(raw_scope, str) or not raw_scope.strip():
        return _undeclared(
            UNDECLARED_REASON_SCOPE_INVALID,
            "the declared capture_scope is not a non-empty surface name")
    capture_scope = raw_scope.strip()
    if capture_scope not in CAPTURE_SCOPES:
        return _undeclared(
            UNDECLARED_REASON_SCOPE_INVALID,
            f"the declared capture_scope {capture_scope!r} is outside "
            f"{CAPTURE_SCOPES!r}")

    try:
        display_id = _optional_text(facts, "display_id")
        process = _optional_text(facts, "process")
        process_id = _optional_int(facts, "process_id")
        hwnd = _optional_int(facts, "hwnd")
        region = _optional_region(facts)
    except _MalformedFact as exc:
        return _undeclared(UNDECLARED_REASON_FACTS_MALFORMED, str(exc))

    if capture_scope == SOURCE_SEGMENT_SCOPE:
        # 声明的非屏幕分区域：身份 = 域 + 分区摘要（段序 + 标题的确定性摘要）。
        # 缺任何一项都失败闭合——运行级声明说不出"这一刻属于哪个段"时，绝不
        # 拿一个域级/常量字符串冒充段身份。
        try:
            segment_index = _optional_non_negative_int(facts, "segment_index")
            segment_digest = _optional_segment_digest(facts, "segment_title_digest")
        except _MalformedFact as exc:
            return _undeclared(UNDECLARED_REASON_FACTS_MALFORMED, str(exc))
        if segment_index is None or segment_digest is None:
            return _undeclared(
                UNDECLARED_REASON_SEGMENT_NEEDS_PARTITION,
                "the declared source-segment target names no partition "
                "(segment_index + segment_title_digest); which declared "
                "partition one observation belongs to is not determined, and "
                "no run-level identity is fabricated in its place")
        target_id = (
            f"{SOURCE_SEGMENT_IDENTITY_PREFIX}{segment_index}:{segment_digest}")
        return TargetIdentityResolution(
            target_id=target_id, reason_code=None,
            detail=("declared source-segment partition identity derived from "
                    "the body's own target scope facts"))

    if capture_scope == "window" and hwnd is None \
            and process is None and process_id is None:
        return _undeclared(
            UNDECLARED_REASON_WINDOW_NEEDS_HWND_OR_PROCESS,
            "the declared window target names neither an hwnd nor a process; a "
            "window title is a relabellable label and is never an identity")
    if capture_scope == "region" and region is None:
        return _undeclared(
            UNDECLARED_REASON_REGION_NEEDS_REGION,
            "the declared region target names no region rectangle, so the "
            "captured surface is undetermined")
    if capture_scope == "display" and display_id is None:
        return _undeclared(
            UNDECLARED_REASON_DISPLAY_NEEDS_DISPLAY_ID,
            "the declared display target names no display id, so which "
            "physical surface is captured is undetermined")

    document = {
        "schema": TARGET_IDENTITY_SCHEMA,
        "capture_scope": capture_scope,
        "display_id": display_id,
        "process": process,
        "process_id": process_id,
        "hwnd": hwnd,
        "region": None if region is None else list(region),
    }
    target_id = _IDENTITY_PREFIX + json.dumps(
        document, ensure_ascii=False, sort_keys=True,
        separators=_JSON_SEPARATORS, allow_nan=False)
    if not is_declared_target_identity(target_id):
        # Unreachable by construction: the derived document never equals a
        # legacy label.  Kept as an explicit fail-closed guard.
        return _undeclared(
            UNDECLARED_REASON_FACTS_MALFORMED,
            "the derived identity collides with an undeclared-target marker")
    return TargetIdentityResolution(
        target_id=target_id, reason_code=None,
        detail=(f"declared {capture_scope} target identity derived from the "
                "body's own target scope facts"))


def declared_target_identity(scope: Mapping[str, Any] | None) -> str:
    """The derived identity, or :class:`TargetIdentityUndetermined`."""
    resolution = resolve_declared_target_identity(scope)
    if not resolution.declared:
        raise TargetIdentityUndetermined(
            str(resolution.reason_code), resolution.detail)
    return resolution.target_id


def is_declared_target_identity(value: Any) -> bool:
    """Whether ``value`` is a real declared target identity.

    ``None``, empty/blank strings, the undeclared marker and every legacy
    transport label answer ``False``: they carry no target identity and must be
    excluded from every "different target" judgement.
    """
    if not isinstance(value, str):
        return False
    if not value or value != value.strip():
        return False
    if value in LEGACY_UNDECLARED_TARGET_IDS:
        return False
    if value == UNDECLARED_TARGET_ID:
        return False
    return True


def is_canonical_declared_target_identity(value: Any) -> bool:
    """Whether ``value`` is an identity **this contract itself derives**.

    Stricter than :func:`is_declared_target_identity`: a well-formed identity
    is one the facts it carries re-derive, byte for byte.  Screen documents are
    re-serialised in the exact canonical form (schema + declared scope rule),
    and a source-segment identity is re-derived from its own index and title
    digest.  An arbitrary non-empty string -- a caller label, a transport name,
    a hand-written constant -- cannot pass: a frame can only carry an identity
    that is decidable from a declaration.

    This is a fail-closed gate, never a relaxation: everything that answered
    ``False`` before still answers ``False``.
    """
    if not is_declared_target_identity(value):
        return False
    if value.startswith(SOURCE_SEGMENT_IDENTITY_PREFIX):
        match = _SEGMENT_IDENTITY_PATTERN.fullmatch(value)
        if match is None:
            return False
        facts = {
            "capture_scope": SOURCE_SEGMENT_SCOPE,
            "segment_index": int(match.group(1)),
            "segment_title_digest": match.group(2),
        }
        try:
            return declared_target_identity(facts) == value
        except (TargetIdentityUndetermined, ValueError, TypeError):
            return False
    if not value.startswith(_IDENTITY_PREFIX):
        return False
    document = value[len(_IDENTITY_PREFIX):]
    try:
        parsed = json.loads(document)
    except ValueError:
        return False
    if not isinstance(parsed, dict):
        return False
    try:
        return declared_target_identity(parsed) == value
    except (TargetIdentityUndetermined, ValueError, TypeError):
        return False


def target_identity_differs(other: Any, current: Any) -> bool:
    """Whether two values are two **declared**, different targets.

    Only declared identities can differ.  An undeclared value (a legacy
    constant, a missing field or the explicit marker) is never "another
    target", so it can never fabricate cross-target evidence.
    """
    return (
        is_declared_target_identity(other)
        and is_declared_target_identity(current)
        and other != current
    )
