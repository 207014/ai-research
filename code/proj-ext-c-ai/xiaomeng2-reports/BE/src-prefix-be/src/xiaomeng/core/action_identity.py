"""Explicit action-identity layering for the one persistent subject.

The project has three different things that were previously conflated under a
single ``hash(full_intent) % 16`` index:

* **P - parameter identity.**  The exact identity of one action intent, defined
  by ``action_type`` plus a strict canonical JSON encoding of ``parameters``.
  It has no modulus and no fixed slot count, so two different parameter values
  of the same action type are never merged.  All parameter-conditioned Drive
  memory (error EMA, visit counts, fatigue debt) is keyed by this identity.

* **T - type ordinal.**  The ordinal of an action *type* inside an explicitly
  declared core action domain (``core_action_domain``).  This is the only layer
  the ``AdaptiveCore`` hypotheses, the P1 ledger action integer, the governed
  memory integer domain and the evidence-pool action may use.  A parameter
  identity must never be passed where T is required; a T ordinal must never be
  used as a parameter key.

* **L - ledger model.**  The P1 ledger's own action schema.  Its ``n_actions`` is
  fixed at genesis and the action is an ordinal in that domain.  This module
  changes neither the schema nor the domain.

**Strictness.**  Two intents share an identity only when their full canonical
content is byte-for-byte equal.  The canonical encoding therefore refuses every
ambiguity instead of coercing it:

* object keys must be real strings -- ``{1: ...}`` and ``{"1": ...}`` are
  different identities and the former is rejected, never stringified;
* every value is JSON-native and every number is finite -- ``NaN``/``inf`` and
  arbitrary objects (whose ``__str__`` could collide with a real string) are
  rejected, so no ``default=str`` coercion exists;
* mappings/sequences are deep-frozen, so mutating the caller's object after the
  identity was computed cannot change that identity;
* constructing :class:`ActionIdentity` from a raw pair tuple rejects duplicate
  keys instead of silently letting the last one win.

Digest equality is used as a fast index, not as a proof: sha256 injectivity is
**not** claimed.  Restore and any cross-source comparison re-verify the complete
canonical content (see :func:`verify_action_identity`), so "same digest, different
content" is a detected conflict rather than a silent merge.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping

__all__ = [
    "ACTION_IDENTITY_SCHEMA",
    "ActionIdentity",
    "CoreActionDomain",
    "DESKTOP_INPUT_ACTION_DOMAIN",
    "EVIDENCE_ACTION_SCHEMA",
    "canonical_action_digest",
    "canonical_action_document",
    "canonical_action_parameters_json",
    "canonical_parameters",
    "core_action_domain_of",
    "verify_action_identity",
]

ACTION_IDENTITY_SCHEMA = "xiaomeng.action-identity.v1"
EVIDENCE_ACTION_SCHEMA = "core-type-ordinal-v1"

# The canonical desktop input vocabulary the generic subject boundary speaks.
# It declares no task, game, device or window knowledge: it is the set of
# canonical input action *types* a desktop body can accept.  A host that
# genuinely cannot parameter-condition an action must declare a domain that
# omits it rather than fabricating a slot.
DESKTOP_INPUT_ACTION_DOMAIN: tuple[str, ...] = (
    "move", "move_relative", "click", "button_down", "button_up",
    "key", "key_down", "key_up", "scroll", "write",
)

_JSON_SEPARATORS = (",", ":")


def _freeze_json(value: Any, path: str) -> Any:
    """Validate and deep-freeze one JSON value (rejecting every ambiguity)."""
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number: {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path} object keys must be strings, got "
                    f"{type(key).__name__}: {key!r}")
            frozen[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    raise TypeError(
        f"{path} value is not JSON-native: {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    """Return a fresh mutable JSON-native copy of a frozen value."""
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def canonical_parameters(parameters: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a deep-frozen canonical copy of an action parameter mapping.

    The input is never referenced again: nested mappings become immutable
    proxies and nested sequences become tuples, so later mutation of the
    caller's object cannot alter the identity derived from it.  Non-string
    keys, non-finite numbers and non-JSON values are rejected, never coerced.
    """
    if not isinstance(parameters, Mapping):
        raise TypeError("action parameters must be a mapping")
    return _freeze_json(parameters, "parameters")


def canonical_action_parameters_json(parameters: Mapping[str, Any]) -> str:
    """Canonical JSON string of the parameters (strict, finite, sorted keys)."""
    frozen = canonical_parameters(parameters)
    return json.dumps(
        _thaw_json(frozen), ensure_ascii=False, sort_keys=True,
        separators=_JSON_SEPARATORS, allow_nan=False,
    )


def canonical_action_document(action_type: str, parameters: Mapping[str, Any]) -> str:
    """Full canonical identity document for one intent (type + parameters)."""
    if not isinstance(action_type, str) or not action_type.strip():
        raise ValueError("action_type must be a non-empty string")
    document = {
        "action_type": action_type,
        "parameters": _thaw_json(canonical_parameters(parameters)),
    }
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True,
        separators=_JSON_SEPARATORS, allow_nan=False,
    )


def canonical_action_digest(action_type: str, parameters: Mapping[str, Any]) -> str:
    """Exact parameter-level action identity digest (layer P).

    The digest indexes the full canonical document returned by
    :func:`canonical_action_document`.  Equal digests are treated as the same
    identity only after the complete canonical content is also re-verified.
    """
    return hashlib.sha256(
        canonical_action_document(action_type, parameters).encode("utf-8")
    ).hexdigest()


def verify_action_identity(
    action_type: str, parameters: Mapping[str, Any], digest: str,
    *, canonical_document: str | None = None,
) -> bool:
    """Re-verify one identity claim against its complete canonical content.

    Returns ``False`` (never raises) for a malformed claim, a digest that does
    not match the recomputed document, or -- the conflict case -- the same
    claimed digest paired with a different canonical document.
    """
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    try:
        document = canonical_action_document(action_type, parameters)
    except (TypeError, ValueError):
        return False
    if canonical_document is not None and document != canonical_document:
        # Same claimed digest, different full content: a detected conflict.
        return False
    return hashlib.sha256(document.encode("utf-8")).hexdigest() == digest


@dataclass(frozen=True)
class ActionIdentity:
    """One exact parameter-level action identity with recomputable content."""

    action_type: str
    parameters: tuple[tuple[str, Any], ...]
    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, str) or not self.action_type.strip():
            raise ValueError("action_type must be a non-empty string")
        if not isinstance(self.digest, str) or len(self.digest) != 64:
            raise ValueError("digest must be a sha256 hex string")
        seen: set[str] = set()
        frozen: list[tuple[str, Any]] = []
        for key, value in self.parameters:
            if not isinstance(key, str):
                raise TypeError("action parameter keys must be strings")
            if key in seen:
                raise ValueError(f"duplicate action parameter key: {key!r}")
            seen.add(key)
            frozen.append((key, _freeze_json(value, f"parameters.{key}")))
        object.__setattr__(self, "parameters", tuple(sorted(frozen, key=lambda kv: kv[0])))
        recomputed = canonical_action_digest(
            self.action_type, self.parameter_dict())
        if recomputed != self.digest:
            raise ValueError("action identity digest does not match its content")

    @classmethod
    def of(cls, action_type: str, parameters: Mapping[str, Any]) -> "ActionIdentity":
        frozen = canonical_parameters(parameters)
        return cls(
            action_type=action_type,
            parameters=tuple(frozen.items()),
            digest=canonical_action_digest(action_type, frozen),
        )

    def parameter_dict(self) -> dict[str, Any]:
        """A fresh mutable copy; mutating it cannot change this identity."""
        return {key: _thaw_json(value) for key, value in self.parameters}

    def canonical_document(self) -> str:
        return canonical_action_document(self.action_type, self.parameter_dict())

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "parameters": self.parameter_dict(),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class CoreActionDomain:
    """An explicit action-type -> ordinal projection for the core/ledger layer.

    The ordinal is valid only against this declared domain.  Callers that hold a
    parameter-level intent must project through :meth:`ordinal`; a missing type
    returns ``None`` (never ``0``) so the caller can report the boundary.
    """

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        names = tuple(self.names)
        if not names:
            raise ValueError("core action domain cannot be empty")
        if any(not isinstance(item, str) or not item.strip() for item in names):
            raise ValueError("core action domain names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("core action domain cannot contain duplicate names")
        object.__setattr__(self, "names", names)

    @classmethod
    def declared(cls, names: Iterable[str]) -> "CoreActionDomain":
        """Build from declared names.  Names are validated, never coerced."""
        return cls(tuple(names))

    def ordinal(self, action_type: str) -> int | None:
        """Project a type name to its ordinal, or ``None`` if not declared."""
        if not isinstance(action_type, str):
            return None
        try:
            return self.names.index(action_type)
        except ValueError:
            return None

    def name(self, ordinal: int) -> str | None:
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            return None
        if 0 <= ordinal < len(self.names):
            return self.names[ordinal]
        return None

    def contains(self, action_type: str) -> bool:
        return self.ordinal(action_type) is not None

    def as_dict(self) -> dict[str, Any]:
        return {"schema": ACTION_IDENTITY_SCHEMA, "names": list(self.names)}


def core_action_domain_of(value: Any) -> CoreActionDomain | None:
    """Coerce a host-declared domain into :class:`CoreActionDomain` or ``None``.

    Accepts a :class:`CoreActionDomain`, any non-empty sequence of real strings,
    or a callable returning either.  A declaration that is absent, malformed, or
    contains a non-string name yields ``None`` (an undeclared domain the caller
    must report), never a coerced name.
    """
    if callable(value):
        try:
            value = value()
        except Exception:  # noqa: BLE001 - a broken accessor is an undeclared domain
            return None
    if isinstance(value, CoreActionDomain):
        return value
    if isinstance(value, (tuple, list)) and value:
        try:
            return CoreActionDomain.declared(value)
        except (TypeError, ValueError):
            return None
    return None
