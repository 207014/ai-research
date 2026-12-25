"""Screen-only production body: real display capture and real desktop input.

Observations come from a real `WindowsDesktopBackend`; actions are injected
through the same backend wrapped in a policy-contained
`DesktopEnvironmentAdapter`.  No sandbox adapter, virtual keyboard/mouse, game
rules, reward, terminal, or restart state is involved.

Contract (`EnvironmentBody` / `ProductionWindow`): ``action_domain`` is a tuple
of canonical action names; ``dispatch_intent`` validates the full
``(action_type, parameters)`` pair and returns whether real input was accepted
(a receipt is **not** verification); ``poll_transition`` carries the causal
``action_lifecycle_id``, ``reward=0.0`` and ``terminal=False``;
``verify_transition`` only reports a local pixel change and never assigns task
credit.  Input is disabled until explicitly authorized; capturing frames never
authorizes input; whole-desktop input needs an explicit full-desktop grant;
``release_all`` de-authorizes and releases this body's own input.

**Causal bracket by capture-arrival sequence.**  A consequence may only be
verified when the frames really bracket the dispatch:
``before.value <= dispatch.value < after.value`` in one identical capture
stream, using the transport's own arrival counter (see
:class:`~xiaomeng.environments.screen_contracts.FrameSequence`).  The host
monotonic clock is deliberately not the ordering authority: on Windows it can
advance in ~16 ms steps, so a fast action's effect and its dispatch share one
reading and no clock bracket can ever hold for it.  A frame without a
sequence, sequences from different streams, or a stream whose counter
regressed are refused with a stable reason and stay INCONCLUSIVE -- never
approximated with the clock and never fabricated.

**Durable dispatch receipts.**  Before any real input is sent, the body
atomically *reserves* the causal ``action_id`` in an
:mod:`~xiaomeng.environments.screen.action_receipts` store, binding the full
canonical ``(action_type, parameters)`` document and the physical target.  After
the executor answers, it settles the reservation with the receipt.  A repeat of
the same id and intent is a no-op refusal; the same id with different
parameters/target is a conflict; and a reservation left ``RESERVED`` by a crash
has an unknown physical outcome and is refused, never replayed.  With an
explicit ``data_root`` the store is a durable SQLite file under that root and
has no fixed id capacity.  Without one it is the explicit bounded in-memory
fallback -- it never writes to a user home directory or a hidden temp
directory.  This is at-most-once *decision* durability, not a claim of physical
cross-process exactly-once: a crash can leave an unknown outcome, which is
reported as unknown rather than silently retried.
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from xiaomeng.continuous.action_lifecycle import ActionLifecycleManager
from xiaomeng.continuous.continuous_controller import ContinuousController
from xiaomeng.continuous.continuous_observer import ContinuousFrameObserver
from xiaomeng.core.action_identity import (
    canonical_action_digest,
    canonical_action_document,
)
from xiaomeng.core.environment_adapter import ActionIntent, TransitionEvidence
from xiaomeng.environments.screen.action_receipts import (
    STATUS_DECLINED,
    STATUS_DISPATCHED,
    ActionReceiptStore,
    default_receipt_path,
    open_action_receipt_store,
)
from xiaomeng.desktop.adapter import (
    DesktopEnvironmentAdapter,
    DesktopInputRefused,
    DesktopReceipt,
)
from xiaomeng.desktop.windows_backend import WindowsDesktopBackend
from xiaomeng.environments.pixel_verifier import PixelVerifier
from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence
from xiaomeng.runtime.body_boundary import BodyDescriptor, BodyTransition, OrganSpec
from xiaomeng.runtime.configuration import DesktopPolicy
from xiaomeng.runtime.environment_registry import (
    AdapterRegistration,
    register_environment_adapter,
)
from xiaomeng.runtime.perception import register_frame_observer_provider

SCREEN_ENVIRONMENT_ID = "screen-teaching"
SCREEN_ENVIRONMENT_VERSION = "screen-v1"
SCREEN_DEFAULT_TITLE = "XiaoMeng Screen"

# Canonical names equal the real desktop action types.  Only these strings cross
# the subject boundary; the mapping to a native control stays inside the body.
ACTION_DOMAIN: tuple[str, ...] = (
    "move", "move_relative", "click", "button_down", "button_up",
    "key", "key_down", "key_up", "scroll", "write",
)

# Production's current dispatcher flattens the intent to this one action type
# and puts the canonical name in ``parameters["key"]``.  That transport form
# carries no action parameters, so it is rejected for every action below (all
# parameters are required); no default action is fabricated.
_TRANSPORT_ACTION_TYPE = "input"
_TRANSPORT_PARAMETER_KEYS = frozenset({"key", "monotonic_ns", "action_lifecycle_id"})
_BUTTONS: tuple[str, ...] = ("left", "right", "middle")

_ACTION_KEY_PREFIX = "screen"
_VERIFIER_ID = "xiaomeng.environments.screen.production_body.ScreenPixelVerifier"
_VISION_ORGAN_ID = "screen_vision"
_INPUT_ORGAN_ID = "screen_input"
_OBSERVER_PROVIDER_ID = "screen-teaching"

# The durable receipt store (`action_receipts`) removes the old fixed id wall:
# with an explicit data_root, dedup grows with disk and >4096 ids execute.
# This constant is only the explicit capacity of the **memory** fallback used
# when no data_root is supplied.  It never evicts an old id (which would reopen
# a replay window); once full it fails new input closed.
_ACTION_ID_CAPACITY = 4096


def _receipt_target_key(
    *,
    capture_scope: str,
    display_id: str | None,
    window_title: str,
    target_process: str,
    target_process_id: int | None,
    target_hwnd: int | None,
    region: tuple[int, int, int, int] | None,
) -> str:
    """Canonical binding of the physical target an action id is bound to.

    Idempotency must bind the *target* as well as the intent: the same causal id
    on a different display/window/process is a conflict, not a repeat.  The key
    is plain data (no keyboard semantics, no policy).
    """
    document = {
        "capture_scope": capture_scope,
        "display_id": display_id,
        "window_title": window_title,
        "target_process": target_process,
        "target_process_id": target_process_id,
        "target_hwnd": target_hwnd,
        "region": None if region is None else list(region),
    }
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False)


@dataclass(frozen=True)
class _ParameterSpec:
    name: str
    kind: str  # "int" | "string" | "key" | "enum"
    choices: tuple[str, ...] = ()


# The one parameter contract, used for both dispatch validation and the
# descriptor schema.  Every parameter is required: a missing one is rejected
# instead of silently becoming a different action.
_ACTION_CONTRACTS: Mapping[str, tuple[_ParameterSpec, ...]] = MappingProxyType({
    "move": (_ParameterSpec("x", "int"), _ParameterSpec("y", "int")),
    "move_relative": (_ParameterSpec("dx", "int"), _ParameterSpec("dy", "int")),
    "click": (_ParameterSpec("button", "enum", _BUTTONS),),
    "button_down": (_ParameterSpec("button", "enum", _BUTTONS),),
    "button_up": (_ParameterSpec("button", "enum", _BUTTONS),),
    "key": (_ParameterSpec("key", "key"),),
    "key_down": (_ParameterSpec("key", "key"),),
    "key_up": (_ParameterSpec("key", "key"),),
    "scroll": (_ParameterSpec("amount", "int"),),
    "write": (_ParameterSpec("text", "string"),),
})

_CANONICAL_TO_ACTION_TYPE: Mapping[str, str] = MappingProxyType(
    {name: name for name in ACTION_DOMAIN})


def _parameter_schema() -> dict[str, dict[str, object]]:
    """Declare the contract for descriptor consumers, including enum choices."""
    schema: dict[str, dict[str, object]] = {}
    for action, specs in _ACTION_CONTRACTS.items():
        entry: dict[str, object] = {}
        for spec in specs:
            if spec.kind == "enum":
                entry[spec.name] = {"kind": "enum", "choices": list(spec.choices)}
            else:
                entry[spec.name] = {"kind": spec.kind}
        schema[action] = entry
    return schema


@dataclass(frozen=True)
class _PendingAction:
    """One accepted physical action awaiting its causal transition (native)."""

    action_id: str
    canonical_action: str
    action_type: str
    parameters: Mapping[str, Any]
    receipt: DesktopReceipt
    dispatched_ns: int
    # The capture-arrival sequence this body had already seen when the real
    # input left.  A frame that arrives *after* the dispatch must carry a
    # strictly larger value in the same stream; the clock reading above stays
    # diagnostic only (it cannot order events on a coarse 16 ms clock).
    dispatched_sequence: "FrameSequence | None"


@dataclass(frozen=True)
class _IssuedTransition:
    """Body-issued record a later verification must bind back to."""

    action_id: str
    canonical_action: str
    dispatch_mono_ns: int
    dispatch_sequence: "FrameSequence | None"


class InputNotAuthorized(PermissionError):
    """Raised when input authorization is refused without a valid grant."""


# -- Input-authorization failure classes (typed facts, never string matching) --
# ``start()`` authorizes input at one instant.  When the containment check
# refuses there, the body must know *why* the attempt failed before deciding
# whether a later attempt may be made at all:
#
# ``RECOVERABLE_CONTAINMENT`` is the adapter's/driver's own *uninjected* verdict
# about the target's current state -- the declared window is not the foreground
# target, the target is temporarily unavailable, or the operation is outside
# the authorized area.  Those are conditions the outside world owns and may fix
# by itself, so a later attempt is allowed; that attempt runs the **entire**
# check chain again (foreground, bound target, region, permission) and only the
# body's own verdict can grant it.  Nothing about the checks themselves changes.
#
# ``NOT_RECOVERABLE`` is everything else: a real fault inside the driver, a
# missing explicit grant/destination declaration, a failing input release, or
# anything this body cannot classify.  Those keep their fail-closed meaning and
# are **never** re-authorized automatically -- that standing position is not
# relaxed here.
AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT = "recoverable_containment"
AUTHORIZATION_FAILURE_NOT_RECOVERABLE = "not_recoverable"


def authorization_failure_class(exc: BaseException) -> str:
    """Classify one authorization failure by its typed verdict.

    ``DesktopInputRefused`` (and the drivers' subclasses of it) and the
    adapter's containment ``PermissionError`` are the two ways the real
    containment/foreground verdict reaches this body while nothing has been
    injected; both are recoverable containment conditions.  ``InputNotAuthorized``
    is this body's *own* grant/policy refusal (it subclasses ``PermissionError``)
    and is not recoverable by waiting; every other exception is a real fault or
    unclassifiable and stays fail-closed.
    """
    if isinstance(exc, DesktopInputRefused):
        return AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT
    if isinstance(exc, PermissionError) and not isinstance(exc, InputNotAuthorized):
        return AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT
    return AUTHORIZATION_FAILURE_NOT_RECOVERABLE


class ScreenProductionBody:
    """Real capture in and real input out; no game knowledge."""

    action_domain = ACTION_DOMAIN
    title = SCREEN_DEFAULT_TITLE
    headless_surface = False
    # This body observes a real physical surface (a real desktop/display/window
    # capture through ``WindowsDesktopBackend``), and it declares exactly that on
    # its descriptor.  The declaration is the provenance fact the acceptance
    # authority reads from the durable boot record; a sandbox body must declare
    # ``synthetic`` and can then never pass acceptance as capability evidence.
    observation_source = "physical"

    def __init__(
        self,
        *,
        backend: Any,
        capture_scope: str = "display",
        display_id: str | None = None,
        window_title: str = "",
        region: tuple[int, int, int, int] | None = None,
        target_process: str = "desktop",
        target_process_id: int | None = None,
        target_hwnd: int | None = None,
        target_hz: float = 60.0,
        motion_period_seconds: float | None = None,
        enable_input: bool = False,
        allow_full_desktop_input: bool = False,
        min_changed_fraction: float = 0.001,
        data_root: Any = None,
        receipt_store: ActionReceiptStore | None = None,
        memory_receipt_capacity: int | None = None,
    ) -> None:
        if capture_scope not in {"desktop", "display", "window", "region"}:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        if not isinstance(target_hz, (int, float)) or target_hz <= 0:
            raise ValueError("target_hz must be positive")
        if not isinstance(enable_input, bool) or not isinstance(allow_full_desktop_input, bool):
            raise TypeError("input authorization flags must be bool")
        for name, value in (("target_process_id", target_process_id), ("target_hwnd", target_hwnd)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{name} must be an int or None")
        self._backend = backend
        self._capture_scope = capture_scope
        self._display_id = display_id
        self._window_title = str(window_title or "")
        self._region = region
        self._target_process = str(target_process or "desktop")
        self._target_process_id = target_process_id
        self._target_hwnd = target_hwnd
        self._target_hz = float(target_hz)
        period = (1.0 / max(1.0, float(target_hz))
                  if motion_period_seconds is None else float(motion_period_seconds))
        if period < 0.0:
            raise ValueError("motion_period_seconds cannot be negative")
        self._motion_period_ns = int(period * 1_000_000_000)
        # A construction-time request only asks `start` to authorize; it never
        # opens input by itself.
        self._enable_input_requested = enable_input
        self._allow_full_desktop_input = allow_full_desktop_input

        # Durable (or explicitly memory-bounded) execution receipts.  The
        # target key binds idempotency to this body's declared physical target.
        self._receipt_target_key = _receipt_target_key(
            capture_scope=capture_scope,
            display_id=display_id,
            window_title=self._window_title,
            target_process=self._target_process,
            target_process_id=target_process_id,
            target_hwnd=target_hwnd,
            region=region,
        )
        if receipt_store is not None:
            for method_name in ("reserve", "settle", "lookup", "close"):
                if not callable(getattr(receipt_store, method_name, None)):
                    raise TypeError(
                        "receipt_store must provide reserve/settle/lookup/close")
            self._receipts = receipt_store
        else:
            if memory_receipt_capacity is None:
                memory_receipt_capacity = _ACTION_ID_CAPACITY
            path = (
                default_receipt_path(data_root, SCREEN_ENVIRONMENT_ID)
                if data_root is not None else None
            )
            self._receipts = open_action_receipt_store(
                path=path,
                namespace=SCREEN_ENVIRONMENT_ID,
                memory_capacity=memory_receipt_capacity,
            )
        self._last_receipt_failure: tuple[str, ...] = ()

        self._lock = threading.RLock()
        self._closed = True
        self._started = False
        self._pending: _PendingAction | None = None
        # Released in-flight intents (a dispatched action whose transition the
        # subject never observed inside its window): counted so the release is
        # auditable instead of invisible.  The injected input is not undone.
        self._abandoned_in_flight = 0
        self._last_abandoned: dict[str, Any] | None = None
        self._input_authorized = False
        self._authorization_reason = "input disabled by default"
        # Every authorization attempt and its outcome, as facts: the count of
        # attempts that actually ran the checks, the attempts this body ran on
        # behalf of a runtime retry request, and the last failure (its typed
        # class, the real reason and the detail).  ``_input_revoked`` keeps an
        # explicit operator revoke distinct from "never authorized": only the
        # operator may reopen a revoked body.
        self._authorization_attempts = 0
        self._authorization_retry_attempts = 0
        self._authorization_failure: dict[str, Any] | None = None
        self._input_revoked = False
        self._last_dispatch_reason = "no dispatch yet"
        self._last_release_failures: tuple[str, ...] = ()
        self.action_lifecycle = ActionLifecycleManager()
        self._pixel_verifier = PixelVerifier(min_changed_fraction=min_changed_fraction)
        self._desktop_adapter: DesktopEnvironmentAdapter | None = None
        self._issued_transitions: "OrderedDict[str, _IssuedTransition]" = OrderedDict()
        # The newest capture-arrival sequence this body has handed out, and (if
        # any) the one stream that violated its own strictly non-decreasing
        # contract.  Both are observations of the real capture path, never
        # values this body computes for a frame itself.
        self._last_seen_sequence: FrameSequence | None = None
        self._sequence_regression: tuple[str, str] | None = None

    @property
    def capture_scope(self) -> str:
        return self._capture_scope

    @property
    def display_id(self) -> str | None:
        return self._display_id

    @property
    def window_title(self) -> str:
        return self._window_title

    @property
    def target_process_id(self) -> int | None:
        return self._target_process_id

    @property
    def target_hwnd(self) -> int | None:
        return self._target_hwnd

    @property
    def input_authorized(self) -> bool:
        with self._lock:
            return self._input_authorized

    @property
    def authorization_reason(self) -> str:
        with self._lock:
            return self._authorization_reason

    @property
    def authorization_attempts(self) -> int:
        """How many attempts actually ran the authorization checks."""
        with self._lock:
            return self._authorization_attempts

    @property
    def authorization_retry_attempts(self) -> int:
        """How many retries a runtime requested through this body's retry entry."""
        with self._lock:
            return self._authorization_retry_attempts

    @property
    def input_authorization_failure(self) -> Mapping[str, Any] | None:
        """The last recorded authorization failure, or ``None``.

        Read-only copy.  The record is ``{"class", "reason", "detail",
        "attempts", "source"}`` where ``class`` is one of the two typed
        :data:`AUTHORIZATION_FAILURE_*` facts -- never a guess from a message.
        A successful (re-)authorization clears it.
        """
        with self._lock:
            failure = self._authorization_failure
            return None if failure is None else dict(failure)

    @property
    def input_authorization_retryable(self) -> bool:
        """Whether a later authorization attempt is allowed at all.

        True only for a *recoverable containment* failure of a running,
        non-revoked body whose input is still closed and whose adapter was
        cleanly dropped.  A real fault, a grant/policy refusal, a failing
        release, a fail-closed stopped or revoked body reports False: those keep
        their fail-closed meaning and are never re-authorized automatically.
        """
        with self._lock:
            if self._closed or self._input_revoked or self._input_authorized:
                return False
            if self._desktop_adapter is not None:
                return False
            failure = self._authorization_failure
            if failure is None:
                return False
            return failure["class"] == AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT

    @property
    def last_dispatch_reason(self) -> str:
        with self._lock:
            return self._last_dispatch_reason

    @property
    def input_policy(self) -> DesktopPolicy | None:
        """The input policy this body currently enforces (read-only).

        ``None`` while input is not authorized.  When input is authorized the
        returned ``DesktopPolicy`` is the live declaration the adapter itself
        checks against: a caller may read its declared limits (for example to
        pace its own dispatch attempts to ``max_actions_per_minute``) but can
        neither widen nor replace it through this property.
        """
        with self._lock:
            adapter = self._desktop_adapter
            if not self._input_authorized or adapter is None:
                return None
            return adapter.policy

    @property
    def input_stopped(self) -> bool:
        """Whether this body still holds a stopped input adapter.

        True when the adapter that was authorized has stopped (a real driver
        fault, the verification failure limit, or an explicit stop) and is
        still retained.  A refusal that injected nothing (foreground/containment
        verdict, rolling-minute limit) never sets it: those attempts stay
        recorded on ``last_dispatch_reason`` and the body may try again on a
        later cycle.  A body that never authorized input, or whose adapter was
        cleanly released and dropped, reports False: in those cases the body's
        own refusal reason stays the recorded fact.
        """
        with self._lock:
            adapter = self._desktop_adapter
            return adapter is not None and adapter.stopped

    @property
    def release_failures(self) -> tuple[str, ...]:
        return self._last_release_failures

    @property
    def action_id_capacity_exhausted(self) -> bool:
        """True only for the memory fallback once its explicit capacity is full.

        A durable receipt store has no fixed id capacity, so this stays False
        and ids beyond 4096 keep executing.
        """
        return bool(self._receipts.capacity_exhausted)

    @property
    def durable_action_receipts(self) -> bool:
        """True when execution receipts persist under an explicit data_root."""
        return bool(getattr(self._receipts, "durable", False))

    @property
    def receipt_target_key(self) -> str:
        """The canonical physical-target binding idempotency is keyed against."""
        return self._receipt_target_key

    @property
    def last_receipt_failure(self) -> tuple[str, ...]:
        return self._last_receipt_failure

    @property
    def capture_backend(self) -> str:
        metadata = getattr(self._backend, "performance_metadata", None)
        if isinstance(metadata, Mapping):
            return str(metadata.get("backend", "desktop"))
        return "desktop"

    def authorize_input(self, *, full_desktop: bool = False) -> DesktopPolicy:
        """Open this body's own input and return the enforced policy.

        Authorization is separate from capture.  The grant is bound to the
        declared target; a ``desktop`` body additionally needs
        ``full_desktop=True`` (or the construction-time flag).  Fail-closed:
        an invalid binding raises and leaves input disabled.

        This is the explicit operator/grant entry point.  Every call that runs
        the checks is recorded, and a failure is recorded with its typed class
        (see :data:`AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT`) so a later
        attempt can be decided from facts rather than from a remembered
        one-shot failure.  The checks themselves are identical on every
        attempt.
        """
        return self._authorize_input(full_desktop=full_desktop, source="explicit")

    def retry_input_authorization(self, *, full_desktop: bool | None = None) -> DesktopPolicy:
        """Retry authorization after a *recoverable* failure.

        The body-side entry a runtime uses when an action needs dispatch but
        the recorded failure is a recoverable containment condition (the
        declared target was not in the foreground/temporarily unavailable when
        ``start()`` authorized).  It re-runs the **full** authorization path --
        every containment check, the same declaration, the same limits -- and
        can only open input when those checks now pass.

        Fail-closed refusals (never automatic re-authorization):

        * a fail-closed stopped adapter (real driver fault, verification
          failure limit, explicit stop) -- the stopped state is retained;
        * an explicitly revoked/released body -- only the operator's own
          :meth:`authorize_input` may reopen it;
        * a non-recoverable failure (a real fault, a missing grant, an
          unclassifiable error);
        * a body whose input was never requested.
        """
        with self._lock:
            if self._closed:
                raise InputNotAuthorized("screen body is not running")
            adapter = self._desktop_adapter
            if self._input_authorized and adapter is not None and adapter.stopped:
                reason = (
                    "input is fail-closed stopped (a real driver fault, the "
                    "verification failure limit, or an explicit stop); automatic "
                    "re-authorization is refused")
                raise InputNotAuthorized(reason)
            if self._input_revoked:
                raise InputNotAuthorized(
                    "input was explicitly released/revoked; automatic "
                    "re-authorization is refused and only an explicit operator "
                    "authorization may reopen it")
            if self._input_authorized:
                return self._build_input_policy(enabled=True)
            failure = self._authorization_failure
            if failure is None:
                raise InputNotAuthorized(
                    "no recorded authorization failure to retry; refusing to "
                    "authorize a body whose input was never requested")
            if failure["class"] != AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT:
                raise InputNotAuthorized(
                    "the recorded authorization failure is not recoverable "
                    f"({failure['reason']}); automatic re-authorization is refused")
            self._authorization_retry_attempts += 1
        requested = (self._allow_full_desktop_input if full_desktop is None
                     else bool(full_desktop))
        return self._authorize_input(
            full_desktop=requested or self._allow_full_desktop_input,
            source="retry")

    def _authorize_input(self, *, full_desktop: bool, source: str) -> DesktopPolicy:
        """One recorded authorization attempt (the checks are always the same)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("screen body is not running")
            if self._input_authorized:
                return self._build_input_policy(enabled=True)
            self._authorization_attempts += 1
            try:
                policy, adapter = self._open_input_locked(full_desktop=full_desktop)
            except BaseException as exc:  # noqa: BLE001 - record and re-raise
                self._record_authorization_failure(exc, source=source)
                raise
            # The adapter is only retained after ``resume()`` verified the real
            # bound target, so a failed attempt leaves nothing behind.
            self._desktop_adapter = adapter
            self._authorization_failure = None
            self._input_revoked = False
            self._input_authorized = True
            self._authorization_reason = (
                f"input authorized ({source}; scope={self._capture_scope})")
            return policy

    def _open_input_locked(
        self, *, full_desktop: bool,
    ) -> tuple[DesktopPolicy, DesktopEnvironmentAdapter]:
        """Build the containment and verify the real target; fail closed."""
        retained = self._desktop_adapter
        if retained is not None:
            # A previous revoke could not release every held input.  Retry
            # before re-authorizing; if it still fails, refuse rather than
            # drop the failed adapter and lose the retry path.
            failures = tuple(retained.emergency_stop("input_revoked"))
            if failures:
                self._last_release_failures = failures
                self._authorization_reason = (
                    "cannot re-authorize while input release is failing: "
                    + "; ".join(failures))
                raise InputNotAuthorized(self._authorization_reason)
            self._desktop_adapter = None
        if self._capture_scope == "desktop" and not (
            full_desktop or self._allow_full_desktop_input
        ):
            self._authorization_reason = (
                "full-desktop input requires explicit full-desktop authorization")
            raise InputNotAuthorized(self._authorization_reason)
        policy = self._build_input_policy(enabled=True)
        adapter = DesktopEnvironmentAdapter(policy, self._backend, self._backend)
        adapter.resume()  # verifies the real bound target before any input
        return policy, adapter

    def _record_authorization_failure(self, exc: BaseException, *, source: str) -> None:
        """Record one failed attempt truthfully (class, reason, detail)."""
        klass = authorization_failure_class(exc)
        detail = f"{type(exc).__name__}: {exc}"
        reason = f"authorization failed closed ({klass}): {detail}"
        self._authorization_failure = {
            "class": klass,
            "reason": reason,
            "detail": detail,
            "attempts": self._authorization_attempts,
            "source": str(source),
        }
        self._authorization_reason = reason

    def _build_input_policy(self, *, enabled: bool) -> DesktopPolicy:
        """Containment for the declared target; no implicit fallback."""
        scope = self._capture_scope
        processes: list[str] = []
        titles: list[str] = []
        allowed_region: tuple[int, int, int, int] | None = None
        if scope in {"desktop", "display", "region"}:
            processes.append(self._target_process or "desktop")
        if scope == "window":
            if self._window_title.strip():
                titles.append(self._window_title)
            if not titles:
                # Named only by handle/pid: use the title the OS resolved.  If
                # nothing resolves there is no containment and the policy below
                # raises, leaving input closed.
                try:
                    _process, resolved_title = self._backend.target_identity()
                except Exception as exc:  # noqa: BLE001 - fail closed
                    raise InputNotAuthorized(
                        f"cannot resolve declared window target: {type(exc).__name__}: {exc}"
                    ) from exc
                if resolved_title and not str(resolved_title).startswith("NOT_VERIFIED:"):
                    titles.append(str(resolved_title))
        if scope == "region":
            allowed_region = self._region
        return DesktopPolicy(
            enabled=enabled,
            allowed_processes=tuple(dict.fromkeys(processes)),
            allowed_window_titles=tuple(dict.fromkeys(titles)),
            allowed_region=allowed_region,
        )

    def start(self) -> None:
        with self._lock:
            if self._started and not self._closed:
                return
            self._closed = False
            self._started = True
            self._pending = None
            enable = self._enable_input_requested
        if enable:
            # One authorization attempt at startup -- not the only one that may
            # ever happen.  A recoverable containment failure (the declared
            # target was not in the foreground/unavailable at this instant) is
            # recorded with its class so a later explicit retry, which re-runs
            # every check, can open input once the real condition holds; a real
            # fault, a revoked grant or a fail-closed stop stays closed forever.
            try:
                self._authorize_input(
                    full_desktop=self._allow_full_desktop_input, source="startup")
            except Exception as exc:  # noqa: BLE001 - capture-only must still work
                with self._lock:
                    self._input_authorized = False
                    failure = self._authorization_failure
                    detail = (f"{type(exc).__name__}: {exc}"
                              if failure is None else failure["detail"])
                    klass = (AUTHORIZATION_FAILURE_NOT_RECOVERABLE
                             if failure is None else failure["class"])
                    self._authorization_reason = (
                        f"input requested but authorization failed closed "
                        f"({klass}): {detail}")

    def release_all(self) -> tuple[str, ...]:
        """De-authorize input and release held keys/buttons; capture stays open.

        This is the revoke hook the production input provider forwards to.
        Returns release failure descriptions (empty when clean).
        """
        with self._lock:
            self._input_authorized = False
            self._authorization_reason = "input released"
            # An explicit revoke is not a failure to retry: it closes the
            # automatic path for good, and only the operator's own
            # ``authorize_input`` may reopen the body.
            self._input_revoked = True
            self._authorization_failure = None
            self._pending = None
            adapter = self._desktop_adapter
        # No adapter means this body never opened input, so it must not touch
        # real device state (the backend may be the operator's live keyboard).
        if adapter is None:
            self._last_release_failures = ()
            return self._last_release_failures
        failures = tuple(adapter.emergency_stop("input_revoked"))
        with self._lock:
            # Keep a failed adapter so a later release_all can retry it; only a
            # clean release drops it.  Input stays disabled either way.
            if not failures and self._desktop_adapter is adapter:
                self._desktop_adapter = None
        self._last_release_failures = failures
        return failures

    def close(self) -> None:
        """Close the body and release the input it owns."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.release_all()
        close = getattr(self._backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                self._last_release_failures += (f"close:{type(exc).__name__}:{exc}",)
        try:
            self._receipts.close()
        except Exception as exc:  # noqa: BLE001 - best-effort teardown
            self._last_receipt_failure = (f"close:{type(exc).__name__}:{exc}",)

    def capture(self) -> FramePacket:
        """Capture one real frame; never authorizes or injects input.

        The packet's own capture-arrival sequence (when the transport reports
        one) is recorded as the newest sequence this body has seen, and the
        stream's declared non-decreasing contract is checked here rather than
        assumed: a value below the previous value of the *same* stream is a
        broken counter and that stream is refused for causal evidence instead
        of being reused.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("screen body is not running")
            backend = self._backend
        packet = backend.capture_packet()
        sequence = getattr(packet, "sequence", None)
        if isinstance(sequence, FrameSequence):
            with self._lock:
                previous = self._last_seen_sequence
                if (previous is not None and previous.source == sequence.source
                        and sequence.value < previous.value):
                    self._sequence_regression = (
                        sequence.source,
                        f"capture sequence regressed for stream {sequence.source!r}: "
                        f"{sequence.value} < {previous.value}")
                self._last_seen_sequence = sequence
        return packet

    def dispatch_intent(self, intent: ActionIntent, *, action_id: str) -> bool:
        """Validate, reserve, then execute one intent as real input.

        ``True`` means the real executor accepted the injection.  A receipt is
        not an outcome: the subject must still observe and verify.

        The causal id is durably reserved *before* the executor is called and
        settled immediately after, so a replay of an already-consumed id, a
        same-id-different-intent conflict, and a crash-unknown reservation are
        all refused without touching real input.
        """
        if not isinstance(intent, ActionIntent):
            self._reject("intent is not an ActionIntent")
            return False
        if not isinstance(action_id, str) or not action_id.strip():
            self._reject("action_id must be a non-empty string")
            return False
        resolved = self._resolve_intent(intent)
        if resolved is None:
            return False
        canonical, action_type, parameters = resolved
        with self._lock:
            if self._closed:
                self._reject("body is closed")
                return False
            if not self._input_authorized or self._desktop_adapter is None:
                self._reject("input is not authorized")
                return False
            if self._pending is not None:
                # One physical action is in flight until poll_transition takes it.
                self._reject(f"an action is already in flight: {self._pending.action_id}")
                return False
            adapter = self._desktop_adapter
            # Reserve the causal id (full canonical intent + physical target)
            # before any real input.  Every refusal path here sends nothing.
            try:
                reservation = self._receipts.reserve(
                    action_id=action_id,
                    canonical_action=canonical,
                    action_document=canonical_action_document(canonical, parameters),
                    parameter_digest=canonical_action_digest(canonical, parameters),
                    target_key=self._receipt_target_key,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed, no fake success
                self._last_receipt_failure = (
                    f"reserve:{type(exc).__name__}:{exc}",)
                self._reject(
                    "execution receipt could not be reserved; no input sent "
                    f"({type(exc).__name__}: {exc})")
                return False
            if not reservation.accepted:
                self._reject(reservation.reason)
                return False
            try:
                receipt = adapter.execute(action_id, action_type, dict(parameters))
            except Exception as exc:  # noqa: BLE001 - fail closed, no fake success
                # The reservation stays RESERVED: the physical outcome is
                # unknown and a replay is refused, never retried.
                self._last_receipt_failure = (
                    f"execute:{type(exc).__name__}:{exc}",)
                self._reject(
                    "executor error; action_id outcome unknown, replay refused: "
                    f"{type(exc).__name__}: {exc}")
                return False
            if not isinstance(receipt, DesktopReceipt) or not receipt.dispatched:
                declined_reason = getattr(receipt, "reason", "executor declined")
                self._settle_receipt(
                    action_id, STATUS_DECLINED, str(declined_reason))
                self._reject(f"not dispatched: {declined_reason}")
                return False
            self._settle_receipt(action_id, STATUS_DISPATCHED, receipt.reason)
            self._pending = _PendingAction(
                action_id=action_id,
                canonical_action=canonical,
                action_type=action_type,
                parameters=MappingProxyType(dict(parameters)),
                receipt=receipt,
                dispatched_ns=time.monotonic_ns(),
                # Snapshot of the newest frame this body had seen when the real
                # input left.  This is the causal cut the after frame must be
                # strictly newer than; the clock reading above is diagnostics.
                dispatched_sequence=self._last_seen_sequence,
            )
            self._last_dispatch_reason = (
                f"dispatched {canonical} via {action_type}; effect unverified")
            return True

    def _settle_receipt(self, action_id: str, status: str, reason: str) -> bool:
        """Record the executor's answer; a failure leaves the row unknown."""
        try:
            self._receipts.settle(
                action_id, status=status, reason=reason,
                mono_ns=time.monotonic_ns())
            return True
        except Exception as exc:  # noqa: BLE001 - physical fact outranks bookkeeping
            self._last_receipt_failure = (
                f"settle:{type(exc).__name__}:{exc}",)
            return False

    def _resolve_intent(
        self, intent: ActionIntent
    ) -> tuple[str, str, Mapping[str, Any]] | None:
        """Return (canonical name, action type, parameters) or reject.

        Accepts the canonical form (``action_type`` in ``action_domain``) and
        the legacy transport form (canonical name in ``parameters["key"]``).
        The legacy form carries no parameters and is rejected for every action.
        """
        action_type = str(intent.action_type)
        raw = dict(intent.parameters)
        if action_type == _TRANSPORT_ACTION_TYPE:
            canonical = str(raw.get("key", "")).strip()
            parameters = {k: v for k, v in raw.items() if k not in _TRANSPORT_PARAMETER_KEYS}
        else:
            canonical = action_type
            parameters = raw
        if canonical not in ACTION_DOMAIN:
            self._reject(f"unsupported action: {canonical!r}")
            return None
        ok, reason = self._validate_parameters(canonical, parameters)
        if not ok:
            self._reject(f"invalid parameters for {canonical}: {reason}")
            return None
        return canonical, _CANONICAL_TO_ACTION_TYPE[canonical], parameters

    @staticmethod
    def _validate_parameters(canonical: str, parameters: Mapping[str, Any]) -> tuple[bool, str]:
        specs = _ACTION_CONTRACTS[canonical]
        extra = set(parameters) - {spec.name for spec in specs}
        if extra:
            return False, f"unknown parameter(s) {sorted(extra)}"
        for spec in specs:
            if spec.name not in parameters:
                return False, f"missing required parameter {spec.name!r}"
            value = parameters[spec.name]
            if spec.kind == "int":
                if isinstance(value, bool) or not isinstance(value, int):
                    return False, f"{spec.name!r} must be an int"
            elif spec.kind == "string":
                if not isinstance(value, str) or not value:
                    return False, f"{spec.name!r} must be a non-empty string"
            elif spec.kind == "key":
                # Sent verbatim to the real driver; never language-mapped.
                if (not isinstance(value, str) or not value.strip()
                        or value != value.strip()
                        or any(char.isspace() or ord(char) < 32 for char in value)):
                    return False, (
                        f"{spec.name!r} must be a plain key name "
                        "(non-empty, no whitespace/control characters)")
            elif spec.kind == "enum":
                if not isinstance(value, str) or value not in spec.choices:
                    return False, f"{spec.name!r} must be one of {list(spec.choices)}"
        return True, "ok"

    def _reject(self, reason: str) -> None:
        with self._lock:
            self._last_dispatch_reason = reason

    def continue_episode(self) -> bool:
        """A display never terminates or restarts, so there is no continuation."""
        return False

    def abandon_in_flight(self, reason: str) -> bool:
        """Release an accepted-but-unobserved dispatch intent (never undo it).

        The input really was injected; this only clears the "still in flight"
        bookkeeping.  The subject has already recorded that action honestly as
        ``outcome=UNKNOWN`` with no episode and no learning credit.  Keeping the
        intent would make the body refuse every later dispatch with
        "an action is already in flight" and lock the subject for the rest of
        the run (measured: ``data/text-pilot-4`` spun 565 of 600 cycles).
        """
        with self._lock:
            pending = self._pending
            if pending is None:
                return False
            self._pending = None
            self._abandoned_in_flight += 1
            self._last_abandoned = {
                "action_id": pending.action_id,
                "canonical_action": pending.canonical_action,
                "reason": str(reason),
            }
            self._last_dispatch_reason = (
                f"in-flight intent abandoned: {reason}; the injected input "
                f"({pending.canonical_action}) is not undone")
        return True

    def poll_transition(self, mono_ns: int) -> BodyTransition | None:
        with self._lock:
            pending = self._pending
            if pending is None or self._closed:
                return None
            if mono_ns - pending.dispatched_ns < self._motion_period_ns:
                return None
            self._pending = None
            transition_id = (
                f"screen-transition:{pending.action_id}:{pending.receipt.monotonic_ns}")
            # Issue the transition record a later verification must bind back to.
            # (Replay is already blocked durably at dispatch by the receipt.)
            self._issued_transitions[transition_id] = _IssuedTransition(
                action_id=pending.action_id,
                canonical_action=pending.canonical_action,
                dispatch_mono_ns=pending.dispatched_ns,
                dispatch_sequence=pending.dispatched_sequence,
            )
        return BodyTransition(
            transition_id=transition_id,
            action=pending.canonical_action,
            effective_action=pending.canonical_action,
            reward=0.0,
            terminal=False,
            terminal_reason=None,
            reason=f"real input dispatched: {pending.receipt.reason}",
            frame_ids=(),
            action_lifecycle_id=pending.action_id,
            native=pending,
        )

    @staticmethod
    def _sequence_label(sequence: FrameSequence | None) -> str:
        """Printable identity of a sequence, or the explicit absence marker."""
        return "none" if sequence is None else sequence.label

    def _causal_bracket_rejection(
        self,
        issued: _IssuedTransition,
        before: FramePacket,
        after: FramePacket,
    ) -> str | None:
        """Why these frames are not a causal bracket, or ``None`` when they are.

        The bracket is expressed in the capture **arrival sequence** the
        transport itself counted, never in the host clock: on Windows the
        monotonic clock can advance in ~16 ms steps, so a real action's effect
        and the dispatch can share one reading and a clock bracket would then
        be structurally unsatisfiable for every fast action.

        Required, all in one identical stream namespace:

        * ``before.value <= dispatch.value`` -- the before frame is not newer
          than what this body had already seen when the input left;
        * ``dispatch.value < after.value`` -- the after frame is a frame that
          arrived *after* the dispatch (an equal value is the same surface read
          again, not a consequence).

        Anything that cannot express that order honestly -- no sequence on
        either side, sequences from different streams, or a stream that
        violated its own non-decreasing contract -- is refused with a stable
        reason instead of being approximated with the clock.
        """
        dispatch_sequence = issued.dispatch_sequence
        before_sequence = getattr(before, "sequence", None)
        after_sequence = getattr(after, "sequence", None)
        if dispatch_sequence is None:
            return (
                "frames do not bracket the action dispatch: the dispatch has no "
                "capture-arrival sequence (this body had seen no sequenced frame "
                "when the input left); causal order cannot be proven and is not "
                "approximated by the clock")
        for side, sequence in (("before", before_sequence), ("after", after_sequence)):
            if not isinstance(sequence, FrameSequence):
                return (
                    f"frames do not bracket the action dispatch: the {side} frame "
                    f"carries no capture-arrival sequence "
                    f"(dispatch={self._sequence_label(dispatch_sequence)}); causal "
                    "order cannot be proven and is not approximated by the clock")
        sources = {before_sequence.source, dispatch_sequence.source, after_sequence.source}
        if len(sources) != 1:
            return (
                "frames do not bracket the action dispatch: the capture-arrival "
                "sequences are not comparable (before="
                f"{self._sequence_label(before_sequence)}, dispatch="
                f"{self._sequence_label(dispatch_sequence)}, after="
                f"{self._sequence_label(after_sequence)}); only one identical "
                "counting stream can order them")
        regression = self._sequence_regression
        if regression is not None and regression[0] == dispatch_sequence.source:
            return (
                "frames do not bracket the action dispatch: "
                f"{regression[1]}; this stream is refused as causal evidence")
        if not (before_sequence.value <= dispatch_sequence.value
                < after_sequence.value):
            return (
                "frames do not bracket the action dispatch by capture sequence "
                f"(before={self._sequence_label(before_sequence)}, dispatch="
                f"{self._sequence_label(dispatch_sequence)}, after="
                f"{self._sequence_label(after_sequence)}); need "
                "before<=dispatch<after in one stream")
        return None

    def verify_transition(
        self,
        transition: BodyTransition,
        *,
        before: FramePacket,
        after: FramePacket,
    ) -> TransitionEvidence:
        """Local pixel-change evidence only; reward is always 0.0.

        The transition must be one this body issued (recorded at
        ``poll_transition``), its action identity must match the issued causal
        record, and the frames must bracket the real dispatch **by capture
        arrival sequence**: ``before.value <= dispatch.value < after.value`` in
        one identical stream namespace (see ``_causal_bracket_rejection``).
        Two frames captured after the action cannot prove it happened, so a
        structural mismatch is refused and any bracket that cannot be proven is
        INCONCLUSIVE, never a fabricated pixel verification.
        """
        native = getattr(transition, "native", None)
        if not isinstance(native, _PendingAction):
            raise TypeError(
                "screen verifier requires the native transition produced by this body")
        with self._lock:
            issued = self._issued_transitions.get(transition.transition_id)
        if issued is None:
            raise ValueError(
                "transition is not an issued record of this body: "
                f"{transition.transition_id!r}")
        if native.action_id != issued.action_id:
            raise ValueError("native action_id does not match the issued causal action")
        if transition.action_lifecycle_id != issued.action_id:
            raise ValueError("action_lifecycle_id does not match the issued causal action")
        if (transition.action != issued.canonical_action
                or transition.effective_action != issued.canonical_action):
            raise ValueError("transition action does not match the issued canonical action")
        if native.canonical_action != issued.canonical_action:
            raise ValueError("native canonical action does not match the issued action")
        if native.receipt.action_id != issued.action_id:
            raise ValueError("receipt action_id does not match the issued causal action")
        bracket_rejection = self._causal_bracket_rejection(issued, before, after)
        if bracket_rejection is not None:
            # Not a usable consequence of this injection; never fake pixel credit.
            return TransitionEvidence(
                before=before,
                after=after,
                action=transition.effective_action,
                verification_status="INCONCLUSIVE",
                reason=bracket_rejection,
                reward=0.0,
                terminal=False,
                terminal_reason=None,
                evidence_refs=(transition.transition_id, native.receipt.action_id),
                metadata={
                    "verifier": "screen-pixel-local-v2", "task_credit": False,
                    "causal_order_rejected": True,
                    "before_sequence": self._sequence_label(
                        getattr(before, "sequence", None)),
                    "dispatch_sequence": self._sequence_label(issued.dispatch_sequence),
                    "after_sequence": self._sequence_label(
                        getattr(after, "sequence", None)),
                    "dispatch_mono_ns": int(issued.dispatch_mono_ns),
                },
            )
        verification = self._pixel_verifier.verify(before, after)
        status = "VERIFIED" if verification.verified else "INCONCLUSIVE"
        return TransitionEvidence(
            before=before,
            after=after,
            action=transition.effective_action,
            verification_status=status,
            reason=(
                f"{verification.reason}; local pixel observation only, no task reward "
                f"(action_id={native.action_id}, action={native.canonical_action}); "
                "causal order by capture sequence in one stream: "
                f"{self._sequence_label(getattr(before, 'sequence', None))} <= "
                f"{self._sequence_label(issued.dispatch_sequence)} < "
                f"{self._sequence_label(getattr(after, 'sequence', None))}"),
            reward=0.0,
            terminal=False,
            terminal_reason=None,
            evidence_refs=(
                verification.evidence_ref,
                transition.transition_id,
                native.receipt.action_id,
            ),
            metadata={
                "verifier": "screen-pixel-local-v2",
                "changed_fraction": float(verification.changed_fraction),
                "changed_pixels": int(verification.changed_pixels),
                "causal_action_id": native.action_id,
                "causal_order_proof": "capture-arrival-sequence",
                "before_sequence": self._sequence_label(
                    getattr(before, "sequence", None)),
                "dispatch_sequence": self._sequence_label(issued.dispatch_sequence),
                "after_sequence": self._sequence_label(
                    getattr(after, "sequence", None)),
                "task_credit": False,
            },
        )

    def canonical_action(self, action: Any) -> str | None:
        if action is None:
            return None
        if isinstance(action, str):
            return action
        raise TypeError("policy action must be a string or None")

    def reset_action_lifecycle(self) -> ActionLifecycleManager:
        with self._lock:
            self._pending = None
            self.action_lifecycle = ActionLifecycleManager()
            return self.action_lifecycle

    def new_controller(self, policy: Callable[..., Any], *, shadow: bool) -> Any:
        return ContinuousController(
            policy, self.action_lifecycle, shadow=shadow, min_confidence=0.0)


class ScreenBody(ScreenProductionBody):
    """Compatibility alias for the assembled screen body type."""


def frame_observer_factory(
    capture: Any,
    *,
    target_hz: float = 60.0,
    buffer_size: int = 240,
    **_options: Any,
) -> ContinuousFrameObserver:
    return ContinuousFrameObserver(capture, target_hz=target_hz, buffer_size=buffer_size)


def _resolve_scope(
    *,
    capture_scope: str,
    display_id: str | None,
    window_title: str,
    process: str | None,
    process_id: int | None,
    hwnd: int | None,
    region: tuple[int, int, int, int] | None,
) -> dict[str, Any]:
    return {
        "capture_scope": capture_scope,
        "display_id": display_id,
        "window_title": window_title,
        "process": process,
        "process_id": process_id,
        "hwnd": hwnd,
        "region": region,
    }


def _adapter_config(
    *,
    environment_config: Any,
    capture_scope: str,
    display_id: str | None,
    region: tuple[int, int, int, int] | None,
    window_title: str,
    process: str | None,
    process_id: int | None,
    hwnd: int | None,
    enable_input: bool,
    allow_full_desktop_input: bool,
) -> dict[str, Any]:
    """Merge explicit binding parameters with adapter config; unknown keys fail."""
    config = environment_config if isinstance(environment_config, dict) else {}
    allowed = {
        "capture_scope", "display_id", "region", "window_title",
        "process", "process_id", "hwnd",
        "enable_input", "allow_full_desktop_input",
    }
    unknown = set(config) - allowed
    if unknown:
        raise TypeError(f"unsupported screen environment_config keys: {sorted(unknown)}")
    merged: dict[str, Any] = {
        "capture_scope": str(config.get("capture_scope", capture_scope)),
        "display_id": config.get("display_id", display_id),
        "region": config.get("region", region),
        "window_title": str(config.get("window_title", window_title)),
        "process": config.get("process", process),
        "process_id": config.get("process_id", process_id),
        "hwnd": config.get("hwnd", hwnd),
        "enable_input": bool(config.get("enable_input", enable_input)),
        "allow_full_desktop_input": bool(
            config.get("allow_full_desktop_input", allow_full_desktop_input)),
    }
    if merged["capture_scope"] not in {"desktop", "display", "window", "region"}:
        raise ValueError("capture_scope must be desktop, display, window, or region")
    if merged["region"] is not None and not isinstance(merged["region"], tuple):
        merged["region"] = tuple(int(value) for value in merged["region"])
    if merged["process"] is not None:
        merged["process"] = str(merged["process"])
        if not merged["process"].strip():
            raise ValueError("process must be a non-empty string or None")
    for name in ("process_id", "hwnd"):
        value = merged[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError(f"{name} must be an int or None")
    return merged


def describe(
    *,
    data_root: Any = None,
    seed: int = 0,
    window_title: str = "",
    headless: bool = False,
    capture_scope: str = "display",
    display_id: str | None = None,
    region: tuple[int, int, int, int] | None = None,
    process: str | None = None,
    process_id: int | None = None,
    hwnd: int | None = None,
    environment_config: Any = None,
    observer_hz: float = 60.0,
    observer_buffer_size: int = 240,
    enable_input: bool = False,
    allow_full_desktop_input: bool = False,
    **_options: Any,
) -> BodyDescriptor:
    """Declare the screen body for this run.  Pure data; no game rules."""
    if _options:
        raise TypeError(f"unsupported screen adapter options: {sorted(_options)}")
    merged = _adapter_config(
        environment_config=environment_config,
        capture_scope=capture_scope,
        display_id=display_id,
        region=region,
        window_title=window_title,
        process=process,
        process_id=process_id,
        hwnd=hwnd,
        enable_input=enable_input,
        allow_full_desktop_input=allow_full_desktop_input,
    )
    scope = _resolve_scope(
        capture_scope=merged["capture_scope"],
        display_id=merged["display_id"],
        window_title=merged["window_title"],
        process=merged["process"],
        process_id=merged["process_id"],
        hwnd=merged["hwnd"],
        region=merged["region"],
    )
    return BodyDescriptor(
        environment_id=SCREEN_ENVIRONMENT_ID,
        environment_version=SCREEN_ENVIRONMENT_VERSION,
        action_domain=ACTION_DOMAIN,
        stream_id="screen-teaching",
        permission_scope="desktop",
        ledger_namespace=SCREEN_ENVIRONMENT_ID,
        title=SCREEN_DEFAULT_TITLE,
        verifier_id=_VERIFIER_ID,
        action_key_prefix=_ACTION_KEY_PREFIX,
        input_action_type=_TRANSPORT_ACTION_TYPE,
        input_action_types=(_TRANSPORT_ACTION_TYPE,) + ACTION_DOMAIN,
        input_device_id="desktop",
        vision_organ_id=_VISION_ORGAN_ID,
        input_organ_id=_INPUT_ORGAN_ID,
        organ_specs=(
            OrganSpec(
                organ_id=_VISION_ORGAN_ID, kind="vision", modality="VISION",
                permission_scope="desktop:vision",
                capabilities=("capture_display", "capture_window", "capture_region"),
                target_scope=dict(scope),
            ),
            OrganSpec(
                organ_id=_INPUT_ORGAN_ID, kind="desktop_input", modality="ACTION",
                permission_scope="desktop",
                capabilities=ACTION_DOMAIN,
                parameter_schema=_parameter_schema(),
                target_scope=dict(scope),
            ),
        ),
        motion_period_seconds=1.0 / max(1.0, float(observer_hz)),
        poll_interval_seconds=0.005,
        frame_observer_factory=frame_observer_factory,
        # Real capture from the physical desktop/display/window surface; the
        # acceptance authority only accepts physical provenance.
        observation_source="physical",
        metadata={
            "capture_scope": merged["capture_scope"],
            "target_scope": scope,
            "action_parameters": _parameter_schema(),
            "input_default_disabled": True,
            "capture_does_not_authorize_input": True,
            "desktop_requires_explicit_full_desktop_input": True,
            "transport_action_type": _TRANSPORT_ACTION_TYPE,
            "continuation": None,
        },
    )


def build_body(
    *,
    data_root: Any = None,
    seed: int = 0,
    window_title: str = "",
    headless: bool = False,
    capture_scope: str = "display",
    display_id: str | None = None,
    region: tuple[int, int, int, int] | None = None,
    process: str | None = None,
    process_id: int | None = None,
    hwnd: int | None = None,
    environment_config: Any = None,
    observer_hz: float = 60.0,
    observer_buffer_size: int = 240,
    enable_input: bool = False,
    allow_full_desktop_input: bool = False,
    **_options: Any,
) -> ScreenProductionBody:
    """Assemble the real screen body; input stays disabled unless requested."""
    if _options:
        raise TypeError(f"unsupported screen adapter options: {sorted(_options)}")
    merged = _adapter_config(
        environment_config=environment_config,
        capture_scope=capture_scope,
        display_id=display_id,
        region=region,
        window_title=window_title,
        process=process,
        process_id=process_id,
        hwnd=hwnd,
        enable_input=enable_input,
        allow_full_desktop_input=allow_full_desktop_input,
    )
    target_process = str(merged["process"]) if merged["process"] else "desktop"
    backend = WindowsDesktopBackend(
        target_process=target_process,
        target_title=merged["window_title"] or "",
        allowed_region=merged["region"],
        capture_scope=merged["capture_scope"],
        display_id=merged["display_id"],
        target_process_id=merged["process_id"],
        target_hwnd=merged["hwnd"],
    )
    backend.select_target(
        capture_scope=merged["capture_scope"],
        target_title=merged["window_title"] or "",
        target_process=target_process,
        target_process_id=merged["process_id"],
        target_hwnd=merged["hwnd"],
        allowed_region=merged["region"],
        display_id=merged["display_id"],
    )
    return ScreenProductionBody(
        backend=backend,
        capture_scope=merged["capture_scope"],
        display_id=merged["display_id"],
        window_title=merged["window_title"],
        region=merged["region"],
        target_process=target_process,
        target_process_id=merged["process_id"],
        target_hwnd=merged["hwnd"],
        target_hz=float(observer_hz),
        motion_period_seconds=1.0 / max(1.0, float(observer_hz)),
        enable_input=bool(merged["enable_input"]),
        allow_full_desktop_input=bool(merged["allow_full_desktop_input"]),
        data_root=data_root,
    )


register_frame_observer_provider(_OBSERVER_PROVIDER_ID, frame_observer_factory)

register_environment_adapter(AdapterRegistration(
    environment_id=SCREEN_ENVIRONMENT_ID,
    describe=describe,
    build_body=build_body,
    default=True,
))


__all__ = [
    "ACTION_DOMAIN",
    "AUTHORIZATION_FAILURE_NOT_RECOVERABLE",
    "AUTHORIZATION_FAILURE_RECOVERABLE_CONTAINMENT",
    "SCREEN_DEFAULT_TITLE",
    "SCREEN_ENVIRONMENT_ID",
    "SCREEN_ENVIRONMENT_VERSION",
    "InputNotAuthorized",
    "ScreenBody",
    "ScreenProductionBody",
    "authorization_failure_class",
    "build_body",
    "describe",
    "frame_observer_factory",
]
