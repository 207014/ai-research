"""Explicit runtime configuration; no inherited machine-specific paths.

This module also owns the **explicit user action grant** contract
(``ExplicitActionGrant``): one declarative value object that says exactly
which action type, target identity, parameter allowance, reversibility,
permission ceiling and risk ceiling a user granted.  It only validates and
normalizes that declaration - it is not wired into the live loop here and it
authorizes nothing by itself.  ``ActionGate`` remains the single authorization
point, and the upper layer (operator/CLI) must confirm the *source* of a
declaration; a digest identifies content and is never authentication.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from xiaomeng.core.action_gate import (
    ActionSpec,
    AuthorizationVerdict,
    PermissionLevel,
    RiskLevel,
)
from xiaomeng.core.action_identity import (
    canonical_action_parameters_json,
    canonical_parameters,
)
from xiaomeng.events.models import OrganStatus


@dataclass(frozen=True)
class DesktopPolicy:
    enabled: bool = False
    allowed_processes: tuple[str, ...] = ()
    allowed_window_titles: tuple[str, ...] = ()
    allowed_region: tuple[int, int, int, int] | None = None
    max_actions_per_minute: int = 12
    verification_failure_limit: int = 2

    def __post_init__(self) -> None:
        if self.max_actions_per_minute < 1 or self.verification_failure_limit < 1:
            raise ValueError("desktop safety limits must be positive")
        if self.enabled and not (self.allowed_processes or self.allowed_window_titles or self.allowed_region):
            raise ValueError("enabled desktop control needs an explicit containment boundary")


@dataclass(frozen=True)
class PermissionPolicy:
    """User-selected organ scopes shared by the installed subject runtime.

    Scope values are intentionally descriptive rather than task-specific.  A
    provider still has to be attached and healthy before any scope can produce
    evidence or dispatch an action.
    """

    displays: tuple[str, ...] = ()
    windows: tuple[str, ...] = ()
    regions: tuple[tuple[int, int, int, int], ...] = ()
    full_desktop: bool = False
    computer_audio: bool = False
    microphone: bool = False
    physical_input: bool = False
    virtual_input: bool = False
    command_line: bool = False
    filesystem: tuple[str, ...] = ()
    plugins: bool = False

    def __post_init__(self) -> None:
        for name in ("displays", "windows", "filesystem"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or any(
                not isinstance(item, str) or not item.strip() for item in values
            ):
                raise ValueError(f"{name} must contain non-empty strings")
        if not isinstance(self.regions, tuple):
            raise ValueError("regions must be a tuple")
        for region in self.regions:
            if (not isinstance(region, tuple) or len(region) != 4 or
                    any(type(value) is not int for value in region) or
                    region[2] <= 0 or region[3] <= 0):
                raise ValueError("regions must contain (x, y, width, height) tuples")
        for name in (
            "full_desktop", "computer_audio", "microphone", "physical_input",
            "virtual_input", "command_line", "plugins",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool")

    def scopes(self) -> frozenset[str]:
        """Return canonical permission scopes for registry/UI inspection."""
        scopes: set[str] = set()
        scopes.update(f"display:{item}" for item in self.displays)
        scopes.update(f"window:{item}" for item in self.windows)
        scopes.update(
            f"region:{x},{y},{width},{height}"
            for x, y, width, height in self.regions
        )
        for enabled, scope in (
            (self.full_desktop, "desktop.full"),
            (self.computer_audio, "audio.computer"),
            (self.microphone, "audio.microphone"),
            (self.physical_input, "input.physical"),
            (self.virtual_input, "input.virtual"),
            (self.command_line, "command_line"),
            (self.plugins, "plugins"),
        ):
            if enabled:
                scopes.add(scope)
        scopes.update(f"filesystem:{item}" for item in self.filesystem)
        return frozenset(scopes)


@dataclass(frozen=True)
class RuntimeConfig:
    data_root: Path
    desktop: DesktopPolicy = field(default_factory=DesktopPolicy)
    organ_overrides: dict[str, OrganStatus] = field(default_factory=dict)
    generation: str = "bootstrap"
    subject_generation: int = 0
    permissions: PermissionPolicy = field(default_factory=PermissionPolicy)
    # Optional storage-budget override (bytes).  None = read
    # configs/storage_budget.json (the single source of the 100GB default).
    storage_budget_bytes: int | None = None
    # Evidence-pool count ceiling.  None = unbounded (the default since
    # M-G2; the unified storage budget gates pool writes instead).  An
    # explicit positive integer keeps the legacy bounded behavior.
    evidence_pool_limit: int | None = None
    # M-G4 CRP schema growth.  Default OFF: admitting CRP candidates
    # consumes hypothesis-set ordinals, which would shift every later
    # repair/LEARNED id and break the M1 anchor chain on streams that
    # predate growth.  The M-G4 pilot and long-run enable it explicitly.
    schema_growth_enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.data_root, Path):
            object.__setattr__(self, "data_root", Path(self.data_root))
        if not isinstance(self.permissions, PermissionPolicy):
            raise ValueError("permissions must be a PermissionPolicy")
        if type(self.schema_growth_enabled) is not bool:
            raise ValueError("schema_growth_enabled must be a bool")
        if type(self.subject_generation) is not int or self.subject_generation < 0:
            raise ValueError("subject_generation must be a non-negative integer")
        if self.storage_budget_bytes is not None and (
            type(self.storage_budget_bytes) is not int or self.storage_budget_bytes <= 0
        ):
            raise ValueError("storage_budget_bytes must be a positive integer or None")
        if self.evidence_pool_limit is not None and (
            type(self.evidence_pool_limit) is not int or self.evidence_pool_limit < 1
        ):
            raise ValueError("evidence_pool_limit must be a positive integer or None")

    def resolve_storage_budget(self) -> "StorageBudget":
        """Resolve the effective storage budget (injection wins over config)."""
        from xiaomeng.neural.budget import StorageBudget, load_default_budget

        if self.storage_budget_bytes is not None:
            return StorageBudget(total_bytes=self.storage_budget_bytes)
        return load_default_budget()

    @property
    def ledger_root(self) -> Path:
        return self.data_root / "ledger"

    @property
    def episode_root(self) -> Path:
        return self.data_root / "episodes"

    @property
    def artifact_root(self) -> Path:
        return self.data_root / "artifacts"

    @property
    def subject_root(self) -> Path:
        return self.data_root / "subject"

    @property
    def subject_active_path(self) -> Path:
        return self.subject_root / "active.json"

    @property
    def subject_best_path(self) -> Path:
        return self.subject_root / "best-verified.json"

    def create_layout(self) -> None:
        for path in (self.data_root, self.ledger_root, self.episode_root,
                     self.artifact_root, self.subject_root):
            path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Explicit user action grant
#
# One declarative primitive, to be wired once into the unique live
# authorization path (see the module docstring).  Design boundaries:
#
# * **No default grant.**  Every safety field is required and has no dataclass
#   default.  There is no "allow every action", no implicit ``LOW`` risk and no
#   automatic ``reversible=True``: a grant is only what was declared.
# * **Exact target, never a title.**  A window target is an OS handle (plus,
#   for the ``window`` scope, the exact owning process name) or a process
#   identity or an exact pixel rectangle.  Window titles are not part of the
#   matching identity at all, so a relabelled window cannot gain authority and
#   a body known only by a title can never match (fail closed).
# * **Complete parameter allowance.**  Every parameter of a declared action
#   needs an explicit inclusive range (int/float) or enumeration (enum,
#   and key/string via enumeration or an explicit maximum length).  Missing or
#   extra parameters, non-finite numbers, bools used as numbers and
#   out-of-range values are refused, never defaulted or coerced.
# * **Fail closed on what this build cannot verify.**  Irreversible grants and
#   P2/P3 permission ceilings are declarable (they record user intent) but the
#   resulting surface is never releasable: this build has no trusted
#   confirmation verification, so those actions stay withheld.  The
#   ``ActionGate`` confirmation semantics are the reference.
# * **Intersection only.**  :meth:`ExplicitActionGrant.intersect_with_body`
#   consumes the body's own declared action domain and parameter schema
#   (``BodyDescriptor``/``OrganSpec`` data, parsed with the existing
#   ``ActionParameterSchema.from_declaration`` contract) and reports only the
#   shared surface.  Nothing here can widen the grant or the body.
# * **The digest is not a credential.**  ``declaration_digest()`` is content
#   identity for audit and normalization; it authenticates nobody.  The source
#   of a declaration must be confirmed by the upper layer (operator/CLI).
# ---------------------------------------------------------------------------

GRANT_SCHEMA = "xiaomeng.explicit-action-grant.v1"

# The target identity dimensions an explicit grant may name.  "desktop" and
# "display" are deliberately absent: whole-desktop input needs its own explicit
# full-desktop authorization (see ``DesktopPolicy``), which this grant does not
# express.
TARGET_SCOPES: tuple[str, ...] = ("window", "process", "hwnd", "region")

GRANT_AUTHORITY_NOTE = (
    "read-only contract: an ExplicitActionGrant validates and normalizes one "
    "explicitly declared user grant. Its digest is content identity, not "
    "authentication, and this object authorizes nothing by itself. The upper "
    "layer (operator/CLI) must confirm the source of the declaration, and the "
    "core ActionGate remains the single authorization point."
)

_GRANT_KEYS = frozenset({
    "schema", "source", "target", "actions", "reversible",
    "max_risk_level", "max_permission_level",
})
_TARGET_KEYS = frozenset({"scope", "process", "process_id", "hwnd", "region"})
_ALLOWANCE_KEYS = frozenset({"kind", "choices", "minimum", "maximum", "max_length"})
# The keys a body's declared target scope may carry (see ``describe``).  The
# title is accepted as an observed fact but never used to match a grant.
_OBSERVED_TARGET_KEYS = frozenset({
    "capture_scope", "display_id", "window_title", "process", "process_id",
    "hwnd", "region",
})

_PERMISSION_ORDER: tuple[PermissionLevel, ...] = (
    PermissionLevel.P0, PermissionLevel.P1,
    PermissionLevel.P2, PermissionLevel.P3,
)
_RISK_ORDER: tuple[RiskLevel, ...] = (
    RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL,
)
# Only these permission levels can be released by this build: P2/P3 require a
# trusted confirmation verification that does not exist yet.
_RELEASABLE_PERMISSION_LEVELS = (PermissionLevel.P0, PermissionLevel.P1)


class InvalidActionGrant(ValueError):
    """The declaration is not a usable explicit grant; it is refused, not fixed."""


def _reject_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = set(mapping) - set(allowed)
    if unknown:
        raise InvalidActionGrant(
            f"{where} has undeclared field(s) {sorted(str(name) for name in unknown)}; "
            f"declared fields are {sorted(allowed)}")


@dataclass(frozen=True)
class ExplicitGrantTarget:
    """The exact target identity a user grant is bound to.

    Each scope names one identity dimension and requires its own fields:

    * ``window``  - an OS window handle, optionally narrowed by the exact
      owning process name / process id;
    * ``hwnd``    - the bare window handle;
    * ``process`` - the exact process name, optionally narrowed by process id;
    * ``region``  - an exact ``(x, y, width, height)`` rectangle, optionally
      narrowed by the exact process name.

    Matching is exact on every declared field.  A window **title** is not part
    of this contract: titles are labels that can be relabelled, so matching on
    them would be guessing.
    """

    scope: str
    process: str | None = None
    process_id: int | None = None
    hwnd: int | None = None
    region: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.scope not in TARGET_SCOPES:
            raise InvalidActionGrant(
                f"target scope must be one of {TARGET_SCOPES}, got {self.scope!r}")
        if self.process is not None:
            if not isinstance(self.process, str) or not self.process.strip():
                raise InvalidActionGrant(
                    "target process must be a non-empty string or None")
            object.__setattr__(self, "process", self.process.strip())
        if self.process_id is not None and (
                type(self.process_id) is not int or self.process_id <= 0):
            raise InvalidActionGrant("target process_id must be a positive int or None")
        if self.hwnd is not None and (type(self.hwnd) is not int or self.hwnd <= 0):
            raise InvalidActionGrant("target hwnd must be a positive int or None")
        if self.region is not None:
            if (not isinstance(self.region, (tuple, list)) or len(self.region) != 4
                    or any(type(value) is not int for value in self.region)
                    or self.region[2] <= 0 or self.region[3] <= 0):
                raise InvalidActionGrant(
                    "target region must be (x, y, width, height) positive ints")
            object.__setattr__(self, "region", tuple(self.region))

        if self.scope == "window" and self.hwnd is None:
            raise InvalidActionGrant(
                "a window target must name an exact hwnd; a title is not an identity")
        if self.scope == "hwnd":
            if self.hwnd is None:
                raise InvalidActionGrant("an hwnd target must name its hwnd")
            if self.process is not None or self.process_id is not None \
                    or self.region is not None:
                raise InvalidActionGrant(
                    "an hwnd target cannot carry process/region narrowing; "
                    "declare the scope those fields belong to")
        if self.scope == "process":
            if self.process is None:
                raise InvalidActionGrant("a process target must name its process")
            if self.hwnd is not None or self.region is not None:
                raise InvalidActionGrant(
                    "a process target cannot carry hwnd/region fields")
        if self.scope == "region":
            if self.region is None:
                raise InvalidActionGrant("a region target must name its region")
            if self.hwnd is not None or self.process_id is not None:
                raise InvalidActionGrant(
                    "a region target cannot carry hwnd/process_id fields")

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"scope": self.scope}
        if self.process is not None:
            payload["process"] = self.process
        if self.process_id is not None:
            payload["process_id"] = self.process_id
        if self.hwnd is not None:
            payload["hwnd"] = self.hwnd
        if self.region is not None:
            payload["region"] = list(self.region)
        return payload

    def matches(self, observed: Mapping[str, Any]) -> bool:
        """Whether the *observed* target facts are exactly this declared target.

        ``observed`` is the body-declared target scope (the same mapping
        ``describe(...)`` publishes).  Every declared field must be observed
        and exactly equal; an unobserved field, a different value, a different
        capture surface or a body known only by a title all return ``False``.
        Malformed observed facts are refused instead of guessed.
        """
        if not isinstance(observed, Mapping):
            raise InvalidActionGrant("observed target facts must be a mapping")
        _reject_unknown(observed, _OBSERVED_TARGET_KEYS, "observed target facts")
        capture_scope = observed.get("capture_scope")
        if not isinstance(capture_scope, str) or not capture_scope.strip():
            raise InvalidActionGrant(
                "observed target facts must declare a capture_scope")

        if self.scope == "region":
            if capture_scope != "region":
                return False
            observed_region = observed.get("region")
            if not isinstance(observed_region, (tuple, list)) \
                    or len(observed_region) != 4:
                return False
            if any(type(value) is not int for value in observed_region):
                return False
            if tuple(observed_region) != self.region:
                return False
        else:
            # window / hwnd / process are all a *window* identity; a
            # whole-desktop or display body has no matching grant here.
            if capture_scope != "window":
                return False

        # Identity fields are compared exactly: a bool never stands in for an
        # int handle/pid, even though Python treats True == 1.
        if self.hwnd is not None:
            observed_hwnd = observed.get("hwnd")
            if type(observed_hwnd) is not int or observed_hwnd != self.hwnd:
                return False
        if self.process_id is not None:
            observed_pid = observed.get("process_id")
            if type(observed_pid) is not int or observed_pid != self.process_id:
                return False
        if self.process is not None:
            observed_process = observed.get("process")
            if not isinstance(observed_process, str) or not observed_process.strip():
                return False
            # Full-name equality only: never a substring or a fuzzy label.
            if observed_process.strip().casefold() != self.process.casefold():
                return False
        return True


@dataclass(frozen=True)
class ExplicitParameterAllowance:
    """One parameter's complete allowed range or enumeration.

    * ``int`` / ``float`` require an explicit inclusive ``minimum`` and
      ``maximum`` - an unbounded numeric allowance is refused, so a grant can
      never silently cover every coordinate.
    * ``enum`` requires a non-empty ``choices`` tuple.
    * ``key`` / ``string`` require an explicit enumeration (``choices``) or an
      explicit ``max_length``; an unbounded text grant is refused.

    The kind vocabulary and the name/choices shape validation are the shared
    declared-parameter contract (:class:`~xiaomeng.neural.action_parameters.ParameterSpec`),
    not a second copy of it.  This allowance only narrows what a body already
    accepts: the body's own dispatch validation stays authoritative for the
    physical action.
    """

    name: str
    kind: str
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[str, ...] = ()
    max_length: int | None = None

    def __post_init__(self) -> None:
        from xiaomeng.neural.action_parameters import ActionParameterError, ParameterSpec

        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidActionGrant("parameter allowance name must be a non-empty string")
        if self.name != self.name.strip():
            raise InvalidActionGrant(
                "parameter allowance name must not carry surrounding whitespace; "
                "it is refused instead of being normalized")
        object.__setattr__(self, "name", self.name)
        choices = tuple(self.choices)
        if any(not isinstance(item, str) or not item for item in choices):
            raise InvalidActionGrant("parameter allowance choices must be non-empty strings")
        if len(set(choices)) != len(choices):
            raise InvalidActionGrant("parameter allowance choices cannot contain duplicates")
        if self.kind == "enum":
            # Reuse the shared declared-parameter validation for the kind and
            # the enum choices (non-empty, unique, non-empty strings).
            try:
                ParameterSpec(name=self.name, kind="enum", choices=choices)
            except ActionParameterError as exc:
                raise InvalidActionGrant(str(exc)) from exc
        else:
            try:
                ParameterSpec(name=self.name, kind=self.kind)
            except ActionParameterError as exc:
                raise InvalidActionGrant(str(exc)) from exc
        object.__setattr__(self, "choices", choices)

        if self.kind in ("int", "float"):
            if choices:
                raise InvalidActionGrant(
                    f"numeric parameter {self.name!r} cannot declare choices")
            if self.max_length is not None:
                raise InvalidActionGrant(
                    f"numeric parameter {self.name!r} cannot declare max_length")
            for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
                if bound is None:
                    raise InvalidActionGrant(
                        f"numeric parameter {self.name!r} must declare an explicit "
                        f"inclusive {label}; an unbounded range is refused")
                if type(bound) is bool or not isinstance(bound, (int, float)):
                    raise InvalidActionGrant(
                        f"numeric parameter {self.name!r} {label} must be a finite number")
                if not math.isfinite(float(bound)):
                    raise InvalidActionGrant(
                        f"numeric parameter {self.name!r} {label} must be finite")
            if self.kind == "int":
                for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
                    if type(bound) is not int:
                        raise InvalidActionGrant(
                            f"int parameter {self.name!r} {label} must be an int")
            if float(self.minimum) > float(self.maximum):
                raise InvalidActionGrant(
                    f"parameter {self.name!r} minimum cannot exceed its maximum")
        elif self.kind == "enum":
            if self.minimum is not None or self.maximum is not None or self.max_length is not None:
                raise InvalidActionGrant(
                    f"enum parameter {self.name!r} cannot declare numeric bounds "
                    "or max_length")
        else:  # key / string
            if self.minimum is not None or self.maximum is not None:
                raise InvalidActionGrant(
                    f"{self.kind} parameter {self.name!r} cannot declare numeric bounds")
            if self.max_length is not None and (
                    type(self.max_length) is not int or self.max_length < 1):
                raise InvalidActionGrant(
                    f"{self.kind} parameter {self.name!r} max_length must be a "
                    "positive int or None")
            if not choices and self.max_length is None:
                raise InvalidActionGrant(
                    f"{self.kind} parameter {self.name!r} must declare an explicit "
                    "enumeration or a maximum length; an unbounded grant is refused")

    def check(self, value: Any) -> str | None:
        """Return a refusal reason code for ``value``, or ``None`` if allowed."""
        if self.kind == "int":
            if type(value) is not int:
                return "parameter_type_mismatch"
            return None if self.minimum <= value <= self.maximum else "parameter_out_of_range"
        if self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return "parameter_type_mismatch"
            number = float(value)
            if not math.isfinite(number):
                return "parameter_not_finite"
            return None if self.minimum <= number <= self.maximum else "parameter_out_of_range"
        if self.kind == "enum":
            return None if isinstance(value, str) and value in self.choices \
                else "parameter_value_not_allowed"
        # key / string: a non-empty string, optionally enumerated/bounded.
        if not isinstance(value, str) or not value:
            return "parameter_value_not_allowed"
        if self.choices and value not in self.choices:
            return "parameter_value_not_allowed"
        if self.max_length is not None and len(value) > self.max_length:
            return "parameter_value_not_allowed"
        return None

    def allows(self, value: Any) -> bool:
        """True only when ``value`` is inside this explicit allowance."""
        return self.check(value) is None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.choices:
            payload["choices"] = list(self.choices)
        if self.minimum is not None:
            payload["minimum"] = self.minimum
        if self.maximum is not None:
            payload["maximum"] = self.maximum
        if self.max_length is not None:
            payload["max_length"] = self.max_length
        return payload


@dataclass(frozen=True)
class ExplicitGrantDecision:
    """One read-only evaluation of an ``ActionSpec`` against a grant.

    The verdict reuses the core authorization vocabulary.  ``GRANTED`` here
    means "this declaration covers the request and this build can release it";
    it is still not a credential - ``ActionGate`` remains the authorization
    point.  ``NEEDS_CONFIRMATION`` is the fail-closed hold for irreversible
    actions and P2/P3, which this build cannot verify.
    """

    action_id: str
    action_type: str
    verdict: AuthorizationVerdict
    reasons: tuple[str, ...]
    parameter_hash: str | None
    grant_digest: str
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))

    @property
    def authorized(self) -> bool:
        return self.verdict is AuthorizationVerdict.GRANTED


@dataclass(frozen=True)
class BodyGrantRejection:
    """One granted action the body declaration cannot support (fail closed)."""

    action_type: str
    reason: str
    detail: str


@dataclass(frozen=True)
class BodyGrantIntersection:
    """The shared surface of one body declaration and one user grant.

    ``action_types`` contains only actions that are declared by *both* the body
    and the grant with a compatible parameter allowance.  ``rejected`` records
    the grant entries the body cannot support, so nothing is silently dropped.
    ``releasable`` is additionally False when the grant's own declared
    reversibility or permission ceiling makes it unreleasable in this build.
    """

    action_types: tuple[str, ...]
    rejected: tuple[BodyGrantRejection, ...]
    target_matched: bool
    release_ready: bool
    grant_digest: str
    body_parameter_digest: str

    @property
    def releasable(self) -> bool:
        return bool(self.action_types) and self.target_matched and self.release_ready

    def summary(self) -> Mapping[str, Any]:
        return MappingProxyType({
            "schema": GRANT_SCHEMA,
            "granted_action_types": list(self.action_types),
            "rejected": [
                {"action_type": item.action_type, "reason": item.reason,
                 "detail": item.detail}
                for item in self.rejected
            ],
            "target_matched": self.target_matched,
            "release_ready": self.release_ready,
            "releasable": self.releasable,
            "grant_digest": self.grant_digest,
            "body_parameter_digest": self.body_parameter_digest,
            "digest_is_authorization": False,
            "authority_note": GRANT_AUTHORITY_NOTE,
        })


@dataclass(frozen=True)
class ExplicitActionGrant:
    """One explicit user grant declaration (see the module-level contract).

    Fields are intentionally defaultless: there is no implicit action set, no
    implicit ``LOW`` risk ceiling and no implicit ``reversible=True``.
    """

    source: str
    target: ExplicitGrantTarget
    actions: Mapping[str, tuple[ExplicitParameterAllowance, ...]]
    reversible: bool
    max_risk_level: RiskLevel
    max_permission_level: PermissionLevel

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise InvalidActionGrant("grant source must be a non-empty string")
        object.__setattr__(self, "source", self.source.strip())
        if not isinstance(self.target, ExplicitGrantTarget):
            raise InvalidActionGrant("grant target must be an ExplicitGrantTarget")
        if type(self.reversible) is not bool:
            raise InvalidActionGrant(
                "grant reversible must be an exact bool; it is never inferred")
        if not isinstance(self.max_risk_level, RiskLevel):
            raise InvalidActionGrant("grant max_risk_level must be a RiskLevel")
        if not isinstance(self.max_permission_level, PermissionLevel):
            raise InvalidActionGrant(
                "grant max_permission_level must be a PermissionLevel")
        if not isinstance(self.actions, Mapping) or not self.actions:
            raise InvalidActionGrant(
                "an explicit grant must declare at least one action; "
                "an empty or missing action set is not a grant")
        actions: dict[str, tuple[ExplicitParameterAllowance, ...]] = {}
        for action_type, allowances in self.actions.items():
            if not isinstance(action_type, str) or not action_type.strip():
                raise InvalidActionGrant(
                    "grant action types must be non-empty strings"
                )
            # No silent normalization: " click " must not merge into "click".
            if action_type != action_type.strip():
                raise InvalidActionGrant(
                    f"grant action type {action_type!r} carries surrounding "
                    "whitespace; it is refused instead of being normalized")
            if not isinstance(allowances, (tuple, list)) or not allowances:
                raise InvalidActionGrant(
                    f"action {action_type!r} must declare at least one parameter "
                    "allowance; completeness is required")
            specs = tuple(allowances)
            if any(not isinstance(spec, ExplicitParameterAllowance) for spec in specs):
                raise InvalidActionGrant(
                    f"action {action_type!r} allowances must be "
                    "ExplicitParameterAllowance objects")
            names = [spec.name for spec in specs]
            if len(set(names)) != len(names):
                raise InvalidActionGrant(
                    f"action {action_type!r} declares a parameter allowance twice")
            actions[action_type] = specs
        object.__setattr__(self, "actions", MappingProxyType(actions))
        # The content digest is computed once, from the validated declaration.
        object.__setattr__(self, "_declaration_digest", self._compute_digest())

    # -- declaration parsing ------------------------------------------------
    @classmethod
    def from_declaration(cls, declaration: Mapping[str, Any]) -> "ExplicitActionGrant":
        """Parse one declarative grant document; unknown fields are refused."""
        if not isinstance(declaration, Mapping):
            raise InvalidActionGrant("grant declaration must be a mapping")
        _reject_unknown(declaration, _GRANT_KEYS, "grant declaration")
        if declaration.get("schema") != GRANT_SCHEMA:
            raise InvalidActionGrant(
                f"grant declaration schema must be {GRANT_SCHEMA!r}")
        for required in ("source", "target", "actions", "reversible",
                         "max_risk_level", "max_permission_level"):
            if required not in declaration:
                raise InvalidActionGrant(
                    f"grant declaration is missing the explicit field {required!r}")

        target = cls._target_from_declaration(declaration["target"])
        actions = cls._actions_from_declaration(declaration["actions"])
        risk = declaration["max_risk_level"]
        if not isinstance(risk, str) or risk not in tuple(item.value for item in RiskLevel):
            raise InvalidActionGrant(
                "max_risk_level must be one of "
                f"{[item.value for item in RiskLevel]}, got {risk!r}")
        permission = declaration["max_permission_level"]
        if not isinstance(permission, str) \
                or permission not in tuple(item.value for item in PermissionLevel):
            raise InvalidActionGrant(
                "max_permission_level must be one of "
                f"{[item.value for item in PermissionLevel]}, got {permission!r}")
        reversible = declaration["reversible"]
        if type(reversible) is not bool:
            raise InvalidActionGrant("reversible must be an exact bool")
        return cls(
            source=declaration["source"],
            target=target,
            actions=MappingProxyType(actions),
            reversible=reversible,
            max_risk_level=RiskLevel(risk),
            max_permission_level=PermissionLevel(permission),
        )

    @staticmethod
    def _target_from_declaration(payload: Any) -> ExplicitGrantTarget:
        if not isinstance(payload, Mapping):
            raise InvalidActionGrant("grant target must be a mapping")
        _reject_unknown(payload, _TARGET_KEYS, "grant target")
        scope = payload.get("scope")
        if not isinstance(scope, str) or scope not in TARGET_SCOPES:
            raise InvalidActionGrant(
                f"grant target scope must be one of {TARGET_SCOPES}")
        process = payload.get("process")
        if process is not None and (not isinstance(process, str) or not process.strip()):
            raise InvalidActionGrant("grant target process must be a non-empty string")
        for name in ("process_id", "hwnd"):
            value = payload.get(name)
            if value is not None and type(value) is not int:
                raise InvalidActionGrant(f"grant target {name} must be an int or None")
        region = payload.get("region")
        if region is not None:
            if not isinstance(region, (tuple, list)) or len(region) != 4 \
                    or any(type(value) is not int for value in region):
                raise InvalidActionGrant(
                    "grant target region must be a 4-element int sequence")
            region = tuple(region)
        return ExplicitGrantTarget(
            scope=scope, process=process, process_id=payload.get("process_id"),
            hwnd=payload.get("hwnd"), region=region)

    @staticmethod
    def _actions_from_declaration(
        payload: Any,
    ) -> dict[str, tuple[ExplicitParameterAllowance, ...]]:
        if not isinstance(payload, Mapping) or not payload:
            raise InvalidActionGrant(
                "grant actions must be a non-empty mapping of action -> parameters")
        actions: dict[str, tuple[ExplicitParameterAllowance, ...]] = {}
        for action_type, parameters in payload.items():
            if not isinstance(action_type, str) or not action_type.strip():
                raise InvalidActionGrant("grant action types must be non-empty strings")
            if not isinstance(parameters, Mapping) or not parameters:
                raise InvalidActionGrant(
                    f"action {action_type!r} must declare at least one parameter")
            specs: list[ExplicitParameterAllowance] = []
            for name, spec in parameters.items():
                if not isinstance(name, str) or not name.strip():
                    raise InvalidActionGrant(
                        "parameter allowance names must be non-empty strings")
                if not isinstance(spec, Mapping):
                    raise InvalidActionGrant(
                        f"parameter {name!r} of {action_type!r} must declare an "
                        "explicit specification mapping")
                _reject_unknown(
                    spec, _ALLOWANCE_KEYS,
                    f"parameter {name!r} of action {action_type!r}")
                kind = spec.get("kind")
                if not isinstance(kind, str):
                    raise InvalidActionGrant(
                        f"parameter {name!r} of {action_type!r} must declare a kind")
                choices = spec.get("choices", ())
                if not isinstance(choices, (tuple, list)):
                    raise InvalidActionGrant(
                        f"parameter {name!r} of {action_type!r} choices must be a sequence")
                specs.append(ExplicitParameterAllowance(
                    name=name, kind=kind, minimum=spec.get("minimum"),
                    maximum=spec.get("maximum"), choices=tuple(choices),
                    max_length=spec.get("max_length")))
            actions[action_type] = tuple(specs)
        return actions

    # -- read-only summary and identity -------------------------------------
    def declaration_document(self) -> dict[str, Any]:
        return {
            "schema": GRANT_SCHEMA,
            "source": self.source,
            "target": self.target.as_dict(),
            "actions": {
                action_type: [
                    spec.as_dict()
                    for spec in sorted(
                        self.actions[action_type], key=lambda item: item.name)
                ]
                for action_type in sorted(self.actions)
            },
            "reversible": self.reversible,
            "max_risk_level": self.max_risk_level.value,
            "max_permission_level": self.max_permission_level.value,
        }

    def _compute_digest(self) -> str:
        document = canonical_action_parameters_json(self.declaration_document())
        return hashlib.sha256(document.encode("utf-8")).hexdigest()

    def declaration_digest(self) -> str:
        """Content identity of this declaration - **not** authentication.

        The canonical encoding is the shared ``core.action_identity``
        canonicalization (sorted keys, finite JSON, refused ambiguity).  The
        digest proves nothing about who declared the content: the upper layer
        must confirm the declaration source.
        """
        return self._declaration_digest

    def normalized_summary(self) -> Mapping[str, Any]:
        """Read-only normalized view of the declaration, for audit and UI."""
        return MappingProxyType({
            **self.declaration_document(),
            "digest": self.declaration_digest(),
            "digest_is_authorization": False,
            "authority_note": GRANT_AUTHORITY_NOTE,
        })

    def release_ready(self) -> bool:
        """Whether this build could ever release the declared surface.

        False for an irreversible grant and for any P2/P3 ceiling: this build
        has no trusted confirmation verification, so those never release.
        """
        return bool(self.reversible) and \
            self.max_permission_level in _RELEASABLE_PERMISSION_LEVELS

    # -- evaluation ---------------------------------------------------------
    def evaluate(
        self,
        action_spec: ActionSpec,
        *,
        observed_target: Mapping[str, Any] | None = None,
    ) -> ExplicitGrantDecision:
        """Evaluate one ``ActionSpec`` against this grant (read-only).

        Refusals are fail closed: an undeclared action, an unobserved or
        different target, an incomplete / extra / out-of-range / non-finite
        parameter, a reversibility mismatch or a ceiling breach all block.
        Irreversible actions and P2/P3 stay ``NEEDS_CONFIRMATION`` because this
        build cannot verify a user confirmation.

        ``ActionSpec.window_id`` / ``target_entity`` / ``device_id`` are never
        consulted: they are labels (``window_id`` is a window title in the
        screen body), and a label is not a target identity.  Only the observed
        target facts passed in here are matched.
        """
        if not isinstance(action_spec, ActionSpec):
            raise TypeError("evaluate expects a core ActionSpec")

        def blocked(*reasons: str) -> ExplicitGrantDecision:
            return self._decision(
                action_spec, AuthorizationVerdict.BLOCKED, tuple(reasons))

        action_type = action_spec.action_type
        if not isinstance(action_type, str) or not action_type.strip():
            return blocked("invalid_action_type: action_type must be a non-empty string")
        if action_type not in self.actions:
            return blocked(
                f"no_explicit_grant: action type {action_type!r} is not declared "
                "in this grant")
        try:
            parameters = canonical_parameters(action_spec.parameters)
        except (TypeError, ValueError) as exc:
            return blocked(f"invalid_parameters: {exc}")

        allowances = {spec.name: spec for spec in self.actions[action_type]}
        extra = sorted(set(parameters) - set(allowances))
        if extra:
            return blocked(
                f"parameter_undeclared: {extra} is not part of the declared "
                f"allowance for {action_type!r}")
        for name in sorted(allowances):
            if name not in parameters:
                return blocked(
                    f"parameter_missing: {name!r} is required for {action_type!r} "
                    "and is never defaulted")
        for name in sorted(allowances):
            reason = allowances[name].check(parameters[name])
            if reason is not None:
                return blocked(f"{reason}: {name!r} of {action_type!r}")

        if observed_target is None:
            return blocked(
                "target_not_matched: no observed target facts were supplied; a "
                "grant is never matched by label or title")
        if not self.target.matches(observed_target):
            return blocked(
                "target_not_matched: the observed target is not the exact "
                "declared target identity")

        reversible = action_spec.reversible
        if type(reversible) is not bool:
            return blocked(
                "invalid_reversible: ActionSpec.reversible must be an exact bool, "
                f"got {type(reversible).__name__}")
        if reversible is not self.reversible:
            return blocked(
                f"reversibility_mismatch: the grant declares reversible="
                f"{self.reversible} and the action declares reversible={reversible}")

        risk_level = action_spec.risk_level
        if not isinstance(risk_level, RiskLevel):
            return blocked(
                f"invalid_risk_level: expected a RiskLevel, got {risk_level!r}")
        if _RISK_ORDER.index(risk_level) > _RISK_ORDER.index(self.max_risk_level):
            return blocked(
                f"risk_above_ceiling: {risk_level.value} exceeds the declared "
                f"maximum {self.max_risk_level.value}")
        permission_level = action_spec.permission_level
        if not isinstance(permission_level, PermissionLevel):
            return blocked(
                "invalid_permission_level: expected a PermissionLevel, got "
                f"{permission_level!r}")
        if _PERMISSION_ORDER.index(permission_level) \
                > _PERMISSION_ORDER.index(self.max_permission_level):
            return blocked(
                f"permission_above_ceiling: {permission_level.value} exceeds the "
                f"declared maximum {self.max_permission_level.value}")

        if not self.reversible:
            return self._decision(
                action_spec, AuthorizationVerdict.NEEDS_CONFIRMATION,
                ("trusted_confirmation_missing: this grant declares an "
                 "irreversible action and this build has no trusted confirmation "
                 "verification, so it cannot be released",))
        if self.max_permission_level not in _RELEASABLE_PERMISSION_LEVELS:
            return self._decision(
                action_spec, AuthorizationVerdict.NEEDS_CONFIRMATION,
                ("trusted_confirmation_missing: this grant declares a "
                 f"{self.max_permission_level.value} permission ceiling and this "
                 "build has no trusted confirmation verification, so it cannot be "
                 "released",))

        return self._decision(
            action_spec, AuthorizationVerdict.GRANTED, (),
            parameter_hash=action_spec.compute_parameter_hash())

    def _decision(
        self,
        action_spec: ActionSpec,
        verdict: AuthorizationVerdict,
        reasons: tuple[str, ...],
        *,
        parameter_hash: str | None = None,
    ) -> ExplicitGrantDecision:
        return ExplicitGrantDecision(
            action_id=str(getattr(action_spec, "action_id", "")),
            action_type=str(getattr(action_spec, "action_type", "")),
            verdict=verdict,
            reasons=reasons,
            parameter_hash=parameter_hash,
            grant_digest=self.declaration_digest(),
            summary=self.normalized_summary(),
        )

    # -- body intersection --------------------------------------------------
    def intersect_with_body(
        self,
        *,
        action_domain: Sequence[str],
        parameter_schema: Mapping[str, Any],
        observed_target: Mapping[str, Any],
    ) -> BodyGrantIntersection:
        """Intersect this grant with a body's own declaration (never a union).

        ``action_domain`` and ``parameter_schema`` are the body's declared
        contract (``BodyDescriptor.action_domain`` and the input organ's
        ``parameter_schema`` / ``metadata["action_parameters"]``).  They are
        parsed with the existing declared-parameter contract, so no body
        parameter encoding or candidate set is copied here.  A grant entry the
        body cannot support is reported in ``rejected``; it is never widened,
        repaired or silently dropped.
        """
        domain = self._validate_action_domain(action_domain)
        body_schema = self._parse_body_schema(domain, parameter_schema)
        granted: list[str] = []
        rejected: list[BodyGrantRejection] = []
        for action_type in sorted(self.actions):
            allowances = self.actions[action_type]
            if action_type not in body_schema.action_order:
                rejected.append(BodyGrantRejection(
                    action_type, "action_not_declared_by_body",
                    f"the body does not declare action {action_type!r}"))
                continue
            body_specs = body_schema.layout_for(action_type)
            grant_names = {spec.name for spec in allowances}
            body_names = {spec.name for spec in body_specs}
            if grant_names != body_names:
                rejected.append(BodyGrantRejection(
                    action_type, "parameter_allowance_mismatch",
                    "the grant must declare exactly the body's parameters "
                    f"{sorted(body_names)}; the grant declares {sorted(grant_names)}"))
                continue
            mismatch: str | None = None
            enum_widening: list[str] = []
            for body_spec in body_specs:
                allowance = next(
                    spec for spec in allowances if spec.name == body_spec.name)
                if allowance.kind != body_spec.kind:
                    mismatch = (
                        f"parameter {body_spec.name!r} is declared {body_spec.kind!r} "
                        f"by the body and {allowance.kind!r} by the grant")
                    break
                if body_spec.kind == "enum":
                    undeclared = [
                        choice for choice in allowance.choices
                        if choice not in body_spec.choices
                    ]
                    if undeclared:
                        enum_widening.extend(undeclared)
            if enum_widening:
                rejected.append(BodyGrantRejection(
                    action_type, "enum_choice_not_declared_by_body",
                    f"choices {sorted(enum_widening)} are not declared by the body"))
                continue
            if mismatch is not None:
                rejected.append(BodyGrantRejection(
                    action_type, "parameter_allowance_mismatch", mismatch))
                continue
            granted.append(action_type)
        return BodyGrantIntersection(
            action_types=tuple(granted),
            rejected=tuple(rejected),
            target_matched=self.target.matches(observed_target),
            release_ready=self.release_ready(),
            grant_digest=self.declaration_digest(),
            body_parameter_digest=body_schema.digest(),
        )

    @staticmethod
    def _validate_action_domain(action_domain: Sequence[str]) -> tuple[str, ...]:
        if isinstance(action_domain, (str, bytes)) or not isinstance(
                action_domain, Sequence):
            raise InvalidActionGrant(
                "body action_domain must be a sequence of action names")
        names = tuple(action_domain)
        if not names:
            raise InvalidActionGrant("body action_domain cannot be empty")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise InvalidActionGrant(
                "body action_domain must contain non-empty strings")
        if len(set(names)) != len(names):
            raise InvalidActionGrant("body action_domain cannot contain duplicates")
        return names

    @staticmethod
    def _parse_body_schema(domain: tuple[str, ...], parameter_schema: Mapping[str, Any]):
        """Parse the body's declared parameter schema with the shared contract."""
        # Deferred import: keeps this module's import graph light and avoids a
        # configuration -> neural -> runtime.configuration cycle.
        from xiaomeng.neural.action_parameters import (
            ActionParameterError,
            ActionParameterSchema,
        )

        if not isinstance(parameter_schema, Mapping):
            raise InvalidActionGrant(
                "body parameter_schema must be the body's declared mapping")
        try:
            return ActionParameterSchema.from_declaration(domain, parameter_schema)
        except ActionParameterError as exc:
            raise InvalidActionGrant(
                f"body parameter declaration is not usable: {exc}") from exc
