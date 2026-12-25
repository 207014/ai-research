"""Hot-pluggable organ registry for the one persistent subject.

The registry is deliberately small and policy-oriented.  It owns organ
identity, health, permission scopes, and attachment state; the actual sensor
or actuator remains in its existing adapter.  A detached organ is represented
as unavailable and can never produce synthetic evidence.
"""
from __future__ import annotations

import time
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import inspect
from threading import RLock
from typing import Any, Callable, Mapping

from xiaomeng.events.models import Modality, OrganStatus


class OrganKind(str, Enum):
    VISION = "vision"
    AUDIO = "audio"
    TEXT = "text"
    # The language organ is a text-modality mouth.  Keeping the value equal
    # to TEXT preserves checkpoint compatibility while exposing the explicit
    # organ role used by the dual-channel dispatcher.
    LANGUAGE_MODEL = "text"
    DESKTOP_INPUT = "desktop_input"
    COMMAND_LINE = "command_line"
    PLUGIN = "plugin"


@dataclass(frozen=True)
class OrganDescriptor:
    """Detached, serializable view of one organ's runtime state."""

    organ_id: str
    kind: OrganKind
    modality: Modality
    status: OrganStatus
    permission_scope: str
    capabilities: tuple[str, ...] = ()
    parameter_schema: Mapping[str, Any] = field(default_factory=dict)
    target_scope: Mapping[str, Any] = field(default_factory=dict)
    provider_name: str | None = None
    attached: bool = False
    last_error: str | None = None
    revision: int = 0
    updated_mono_ns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "organ_id": self.organ_id,
            "kind": self.kind.value,
            "modality": self.modality.value,
            "status": self.status.value,
            "permission_scope": self.permission_scope,
            "capabilities": list(self.capabilities),
            "parameter_schema": deepcopy(dict(self.parameter_schema)),
            "target_scope": deepcopy(dict(self.target_scope)),
            "provider_name": self.provider_name,
            "attached": self.attached,
            "last_error": self.last_error,
            "revision": self.revision,
            "updated_mono_ns": self.updated_mono_ns,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OrganDescriptor":
        required = {
            "organ_id", "kind", "modality", "status", "permission_scope",
            "capabilities", "provider_name", "attached", "last_error",
            "revision", "updated_mono_ns",
        }
        optional = {"parameter_schema", "target_scope"}
        if not isinstance(value, Mapping) or required - set(value) or set(value) - required - optional:
            raise ValueError("organ descriptor fields are invalid")
        for key in optional:
            if not isinstance(value.get(key, {}), Mapping):
                raise ValueError(f"organ {key} must be a mapping")
        organ_id = str(value["organ_id"]).strip()
        permission_scope = str(value["permission_scope"]).strip()
        if not organ_id or not permission_scope:
            raise ValueError("organ identity and permission scope are required")
        capabilities = value["capabilities"]
        if not isinstance(capabilities, (list, tuple)) or any(
            not isinstance(item, str) or not item for item in capabilities
        ):
            raise ValueError("organ capabilities are invalid")
        if type(value["revision"]) is not int or value["revision"] < 0:
            raise ValueError("organ revision is invalid")
        if type(value["updated_mono_ns"]) is not int or value["updated_mono_ns"] < 0:
            raise ValueError("organ clock is invalid")
        return cls(
            organ_id=organ_id,
            kind=OrganKind(str(value["kind"])),
            modality=Modality(str(value["modality"])),
            status=OrganStatus(str(value["status"])),
            permission_scope=permission_scope,
            capabilities=tuple(capabilities),
            parameter_schema=deepcopy(dict(value.get("parameter_schema", {}))),
            target_scope=deepcopy(dict(value.get("target_scope", {}))),
            provider_name=None if value["provider_name"] is None else str(value["provider_name"]),
            attached=bool(value["attached"]),
            last_error=None if value["last_error"] is None else str(value["last_error"]),
            revision=int(value["revision"]),
            updated_mono_ns=int(value["updated_mono_ns"]),
        )


@dataclass(frozen=True)
class OrganPermission:
    """Explicit user-controlled scope for an organ."""

    organ_id: str
    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    revision: int = 0

    def permits(self, scope: str) -> bool:
        scope = str(scope).strip()
        return scope in self.allowed and scope not in self.denied

    def to_dict(self) -> dict[str, Any]:
        return {
            "organ_id": self.organ_id,
            "allowed": sorted(self.allowed),
            "denied": sorted(self.denied),
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OrganPermission":
        required = {"organ_id", "allowed", "denied", "revision"}
        if not isinstance(value, Mapping) or set(value) != required:
            raise ValueError("organ permission fields are invalid")
        allowed, denied = value["allowed"], value["denied"]
        if not isinstance(allowed, (list, tuple)) or not isinstance(denied, (list, tuple)):
            raise ValueError("organ permission scopes are invalid")
        if type(value["revision"]) is not int or value["revision"] < 0:
            raise ValueError("organ permission revision is invalid")
        return cls(
            organ_id=str(value["organ_id"]),
            allowed=frozenset(str(item) for item in allowed),
            denied=frozenset(str(item) for item in denied),
            revision=int(value["revision"]),
        )


@dataclass(frozen=True)
class OrganEventContext:
    """Identity every organ event must carry into the shared lifecycle."""

    session_id: str
    environment_id: str
    generation: str
    permission_scope: str
    logical_tick: int


@dataclass(frozen=True)
class OrganDispatchReceipt:
    """Provider-neutral result for one authorized organ dispatch."""

    action_id: str
    dispatched: bool
    reason: str
    monotonic_ns: int


class OrganRegistry:
    """Thread-safe registry with attach/detach and permission operations."""

    def __init__(self, *, session_id: str, environment_id: str, generation: str) -> None:
        if not session_id.strip() or not environment_id.strip() or not generation.strip():
            raise ValueError("organ registry identity cannot be empty")
        self.session_id = session_id
        self.environment_id = environment_id
        self.generation = generation
        self._lock = RLock()
        self._organs: dict[str, OrganDescriptor] = {}
        self._permissions: dict[str, OrganPermission] = {}
        self._providers: dict[str, Any] = {}
        # Per-organ dispatch locks serialize an authorization check and its
        # provider invocation against revoke/detach for the same organ.  They
        # are created lazily under ``_lock`` so two threads cannot build two
        # different locks for one organ.
        self._dispatch_locks: dict[str, Any] = {}

    def register(
        self,
        organ_id: str,
        *,
        kind: OrganKind | str,
        modality: Modality | str,
        permission_scope: str,
        capabilities: tuple[str, ...] = (),
        parameter_schema: Mapping[str, Any] | None = None,
        target_scope: Mapping[str, Any] | None = None,
        status: OrganStatus = OrganStatus.UNAVAILABLE,
        provider: Any | None = None,
    ) -> OrganDescriptor:
        organ_id = str(organ_id).strip()
        scope = str(permission_scope).strip()
        if not organ_id or not scope:
            raise ValueError("organ_id and permission_scope are required")
        with self._lock:
            if organ_id in self._organs:
                raise ValueError(f"organ already registered: {organ_id}")
            descriptor = OrganDescriptor(
                organ_id=organ_id,
                kind=kind if isinstance(kind, OrganKind) else OrganKind(str(kind)),
                modality=modality if isinstance(modality, Modality) else Modality(str(modality)),
                status=status,
                permission_scope=scope,
                capabilities=tuple(str(item) for item in capabilities),
                parameter_schema=dict(parameter_schema or {}),
                target_scope=dict(target_scope or {}),
                provider_name=None if provider is None else type(provider).__name__,
                attached=provider is not None,
                updated_mono_ns=time.monotonic_ns(),
            )
            self._organs[organ_id] = descriptor
            self._permissions[organ_id] = OrganPermission(organ_id, frozenset(), frozenset())
            if provider is not None:
                self._providers[organ_id] = provider
            return descriptor

    def attach(self, organ_id: str, provider: Any, *, status: OrganStatus = OrganStatus.AVAILABLE) -> OrganDescriptor:
        if provider is None:
            raise TypeError("organ provider cannot be None")
        with self._lock:
            current = self._require(organ_id)
            if current.status is OrganStatus.DISABLED:
                raise PermissionError(f"organ is disabled: {organ_id}")
            self._providers[organ_id] = provider
            updated = self._replace(current, status=status, provider_name=type(provider).__name__, attached=True, last_error=None)
            self._organs[organ_id] = updated
            return updated

    def detach(self, organ_id: str, *, reason: str = "detached") -> OrganDescriptor:
        provider = None
        # Serialize detach with dispatch/observe/revoke of the same organ so a
        # provider is never closed while an authorized invocation is still
        # using it.  The status/attached fields are only ever made more
        # unavailable, so this cannot resurrect the organ.
        with self._organ_lock(organ_id):
            with self._lock:
                current = self._require(organ_id)
                provider = self._providers.pop(organ_id, None)
                updated = self._replace(current, status=OrganStatus.UNAVAILABLE, provider_name=None, attached=False, last_error=reason)
                self._organs[organ_id] = updated
            # Release provider-owned resources after the registry state is
            # already unavailable. A failing cleanup must not resurrect the
            # organ or make a revoked permission appear active.
            if provider is not None:
                cleanup_errors: list[str] = []
                # Release transient held input before closing the provider: a
                # provider may implement close() without releasing input, or
                # may expose only release_all().
                release = getattr(provider, "release_all", None)
                if callable(release):
                    try:
                        result = release()
                        if isinstance(result, (list, tuple)) and result:
                            cleanup_errors.append(
                                "release_all " + "; ".join(str(item) for item in result))
                    except Exception as exc:
                        cleanup_errors.append(f"release_all {type(exc).__name__}: {exc}")
                cleanup = getattr(provider, "close", None)
                if not callable(cleanup):
                    cleanup = getattr(provider, "stop", None)
                if callable(cleanup):
                    try:
                        cleanup()
                    except Exception as exc:
                        cleanup_errors.append(f"cleanup {type(exc).__name__}: {exc}")
                if cleanup_errors:
                    with self._lock:
                        # An operator may hot-plug a replacement while the old
                        # provider is closing.  Write the error only while the
                        # organ is still detached; the status/attached fields
                        # are never changed here, so this cannot resurrect it.
                        if self._providers.get(organ_id) is None and organ_id in self._organs:
                            current = self._organs[organ_id]
                            updated = self._replace(
                                current,
                                last_error=f"{reason}; " + "; ".join(cleanup_errors))
                            self._organs[organ_id] = updated
            return updated

    def detach_all(self, *, reason: str = "detached") -> tuple[OrganDescriptor, ...]:
        """Detach every currently attached provider through one authority.

        Shutdown and operator reset paths use this method so newly added
        hot-pluggable organs (for example a plugin or command-line provider)
        cannot be forgotten by a hard-coded list in a runtime.
        """
        with self._lock:
            organ_ids = tuple(
                organ_id for organ_id, descriptor in self._organs.items()
                if descriptor.attached or organ_id in self._providers
            )
        detached: list[OrganDescriptor] = []
        for organ_id in organ_ids:
            try:
                detached.append(self.detach(organ_id, reason=reason))
            except KeyError:
                # A concurrent registry owner may have removed the organ
                # between snapshot and detach; teardown remains idempotent.
                continue
        return tuple(detached)

    def set_status(self, organ_id: str, status: OrganStatus, *, error: str | None = None) -> OrganDescriptor:
        with self._lock:
            current = self._require(organ_id)
            if status is OrganStatus.AVAILABLE and organ_id not in self._providers:
                raise ValueError("an unattached organ cannot be marked available")
            updated = self._replace(current, status=status, last_error=error)
            self._organs[organ_id] = updated
            return updated

    def grant(self, organ_id: str, scope: str | None = None) -> OrganPermission:
        with self._lock:
            descriptor = self._require(organ_id)
            selected = descriptor.permission_scope if scope is None else str(scope).strip()
            if not selected:
                raise ValueError("permission scope cannot be empty")
            current = self._permissions[organ_id]
            updated = OrganPermission(organ_id, current.allowed | {selected}, current.denied - {selected}, current.revision + 1)
            self._permissions[organ_id] = updated
            return updated

    def revoke(self, organ_id: str, scope: str | None = None) -> OrganPermission:
        # Hold the per-organ lock across the whole revocation: denying the
        # scope and running the provider release are one indivisible step with
        # respect to an in-flight dispatch/observe.  When revoke returns there
        # is no old-authorized invocation still in flight, and the release has
        # been attempted.
        with self._organ_lock(organ_id):
            with self._lock:
                descriptor = self._require(organ_id)
                selected = descriptor.permission_scope if scope is None else str(scope).strip()
                if not selected:
                    raise ValueError("permission scope cannot be empty")
                current = self._permissions[organ_id]
                updated = OrganPermission(organ_id, current.allowed - {selected}, current.denied | {selected}, current.revision + 1)
                self._permissions[organ_id] = updated
                provider = self._providers.get(organ_id)
            # Revocation must not leave actuator state behind.  The permission
            # is already revoked above, so a provider release hook runs
            # afterwards and a failing cleanup can neither re-grant the scope
            # nor make a revoked organ appear active.  Only providers that
            # actually expose the hook (for example the desktop body) are
            # touched.
            release_error: str | None = None
            if provider is not None:
                release = getattr(provider, "release_all", None)
                if callable(release):
                    try:
                        result = release()
                    except Exception as exc:
                        release_error = f"{type(exc).__name__}: {exc}"
                    else:
                        if isinstance(result, (list, tuple)) and result:
                            release_error = "; ".join(str(item) for item in result)
            if release_error is not None:
                with self._lock:
                    # Surface the incomplete cleanup on the organ that failed.
                    # A concurrent reattach must not inherit the old error, and
                    # the permission stays revoked regardless of the release
                    # outcome.
                    if self._providers.get(organ_id) is provider and organ_id in self._organs:
                        current = self._organs[organ_id]
                        self._organs[organ_id] = self._replace(
                            current,
                            last_error=f"revoke release incomplete: {release_error}")
            return updated

    def _organ_lock(self, organ_id: str) -> Any:
        """Return the per-organ dispatch lock, creating it under the registry lock.

        Dispatch/observe and revoke/detach both take this lock, so a call that
        already passed ``permits`` can never enter the provider after ``revoke``
        has returned: the permission update and the provider release happen
        while the same lock is held.  Lock order is always organ lock then
        registry lock; both are reentrant, so a provider callback that touches
        the registry on the same thread cannot deadlock.  The per-organ scope
        (rather than one global lock) keeps one organ's long invocation from
        blocking the subject's other organs.
        """
        with self._lock:
            lock = self._dispatch_locks.get(organ_id)
            if lock is None:
                lock = threading.RLock()
                self._dispatch_locks[organ_id] = lock
            return lock

    def permits(self, organ_id: str, scope: str | None = None) -> bool:
        with self._lock:
            descriptor = self._require(organ_id)
            selected = descriptor.permission_scope if scope is None else str(scope).strip()
            return descriptor.status not in {OrganStatus.DISABLED, OrganStatus.UNAVAILABLE} and self._permissions[organ_id].permits(selected)

    def provider(self, organ_id: str, *, scope: str | None = None) -> Any:
        with self._lock:
            self._require(organ_id)
            if not self.permits(organ_id, scope):
                raise PermissionError(f"organ permission is not granted: {organ_id}")
            try:
                return self._providers[organ_id]
            except KeyError as exc:
                raise RuntimeError(f"organ is not attached: {organ_id}") from exc

    def observe(self, organ_id: str, *, scope: str | None = None) -> Any:
        # Observation is an authorized access: holding the per-organ lock keeps
        # a capture that passed its permission check from running after a
        # revoke/detach of the same organ returns.
        with self._organ_lock(organ_id):
            provider = self.provider(organ_id, scope=scope)
            observe = getattr(provider, "observe", None) or getattr(provider, "capture", None)
            if not callable(observe):
                error = TypeError(f"organ provider has no observe/capture method: {organ_id}")
                self.set_status(organ_id, OrganStatus.DEGRADED, error=str(error))
                raise error
            try:
                return observe()
            except Exception as exc:
                self.set_status(organ_id, OrganStatus.DEGRADED, error=f"{type(exc).__name__}: {exc}")
                raise

    def dispatch(
        self,
        organ_id: str,
        action_id: str,
        action_type: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        authorization_token: str | None = None,
        parameter_hash: str | None = None,
        scope: str | None = None,
    ) -> OrganDispatchReceipt:
        """Dispatch one action through an attached, permitted organ provider.

        Providers remain responsible for real execution and may expose either
        ``dispatch`` or ``execute``.  The registry owns the common boundary:
        no provider, unhealthy permission state, or failed provider call can
        be represented as successful evidence.
        """
        if not str(action_id).strip() or not str(action_type).strip():
            raise ValueError("action_id and action_type are required")
        payload = {} if parameters is None else dict(parameters)
        # The authorization check (``provider``) and the actual invocation are
        # both inside the per-organ lock.  ``revoke`` takes the same lock before
        # it denies the scope and releases input, so an apply that already
        # passed ``permits`` can never reach the provider after revoke returns.
        #
        # Lock-order note: the organ lock is always taken before the registry
        # lock, and both are reentrant.  Providers that call back into this
        # registry on the same thread (for example ``set_status`` below) are
        # therefore safe.  A provider must not dispatch another organ while it
        # is being dispatched, because that would create a cross-organ
        # lock cycle; no provider in this runtime does so.
        with self._organ_lock(organ_id):
            provider = self.provider(organ_id, scope=scope)
            method = getattr(provider, "dispatch", None)
            if not callable(method):
                method = getattr(provider, "execute", None)
            if not callable(method):
                error = TypeError(f"organ provider has no dispatch/execute method: {organ_id}")
                self.set_status(organ_id, OrganStatus.DEGRADED, error=str(error))
                raise error
            now = time.monotonic_ns()
            try:
                result = self._invoke_dispatch(
                    method,
                    action_id=action_id,
                    action_type=action_type,
                    parameters=payload,
                    authorization_token=authorization_token,
                    parameter_hash=parameter_hash,
                    scope=scope,
                )
                if isinstance(result, OrganDispatchReceipt):
                    receipt = result
                elif all(hasattr(result, field) for field in ("action_id", "dispatched", "reason", "monotonic_ns")):
                    receipt = OrganDispatchReceipt(
                        action_id=str(result.action_id),
                        dispatched=bool(result.dispatched),
                        reason=str(result.reason),
                        monotonic_ns=int(result.monotonic_ns),
                    )
                elif isinstance(result, Mapping):
                    receipt = OrganDispatchReceipt(
                        action_id=str(result.get("action_id", action_id)),
                        dispatched=bool(result.get("dispatched", result.get("success", False))),
                        reason=str(result.get("reason", "provider dispatch completed")),
                        monotonic_ns=int(result.get("monotonic_ns", now)),
                    )
                elif isinstance(result, bool):
                    receipt = OrganDispatchReceipt(
                        action_id=action_id, dispatched=result,
                        reason="provider dispatch completed" if result else "provider rejected action",
                        monotonic_ns=now,
                    )
                else:
                    raise TypeError("organ provider returned no valid dispatch receipt")
                if receipt.action_id != action_id:
                    raise ValueError("organ dispatch receipt action identity mismatch")
                if receipt.monotonic_ns < 0:
                    raise ValueError("organ dispatch receipt clock is invalid")
                return receipt
            except Exception as exc:
                self.set_status(organ_id, OrganStatus.DEGRADED, error=f"{type(exc).__name__}: {exc}")
                raise

    @staticmethod
    def _invoke_dispatch(method: Callable[..., Any], **values: Any) -> Any:
        """Call providers using the parameters they explicitly support."""
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return method(values["action_id"], values["action_type"], values["parameters"])
        parameters = signature.parameters
        if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
            return method(**values)
        kwargs = {
            name: value for name, value in values.items()
            if name in parameters
            and parameters[name].kind is not inspect.Parameter.POSITIONAL_ONLY
        }
        positional = [
            values[name] for name in ("action_id", "action_type", "parameters")
            if name in parameters and parameters[name].kind is inspect.Parameter.POSITIONAL_ONLY
        ]
        for name in ("action_id", "action_type", "parameters"):
            if name in parameters and parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                kwargs[name] = values[name]
        return method(*positional, **kwargs)

    def descriptor(self, organ_id: str) -> OrganDescriptor:
        with self._lock:
            return self._require(organ_id)

    def permission(self, organ_id: str) -> OrganPermission:
        with self._lock:
            self._require(organ_id)
            return self._permissions[organ_id]

    def snapshot(self) -> tuple[OrganDescriptor, ...]:
        with self._lock:
            return tuple(self._organs.values())

    def permissions_snapshot(self) -> tuple[OrganPermission, ...]:
        with self._lock:
            return tuple(self._permissions.values())

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": "xiaomeng-organ-registry-v1",
                "identity": {
                    "session_id": self.session_id,
                    "environment_id": self.environment_id,
                    "generation": self.generation,
                },
                "organs": [item.to_dict() for item in self._organs.values()],
                "permissions": [item.to_dict() for item in self._permissions.values()],
            }

    def restore_from_dict(self, value: Mapping[str, Any]) -> tuple[OrganDescriptor, ...]:
        """Restore descriptors and permissions without fabricating providers.

        A checkpoint records what was attached at the time it was written, but
        providers are process-local objects and are deliberately not serialized.
        A descriptor marked attached is therefore restored as available only
        when the current process has reattached a provider with the same id.
        Detached or missing providers remain unavailable until an explicit
        ``attach`` call supplies the real organ again.
        """
        restored = type(self).from_dict(value)
        if (
            restored.session_id != self.session_id
            or restored.environment_id != self.environment_id
            or restored.generation != self.generation
        ):
            raise ValueError("organ registry identity does not match the live subject")
        with self._lock:
            # Checkpoint metadata is authoritative for organs it contains.
            # Providers remain process-local, so only a provider already
            # attached to this live registry can become available again.
            for organ_id, descriptor in restored._organs.items():
                provider = self._providers.get(organ_id)
                if descriptor.attached and provider is not None:
                    status = descriptor.status
                    attached = True
                    provider_name = type(provider).__name__
                    last_error = descriptor.last_error
                else:
                    # DISABLED is an explicit operator state and survives a
                    # restart; every other missing-provider state is unavailable.
                    status = (OrganStatus.DISABLED
                              if descriptor.status is OrganStatus.DISABLED
                              else OrganStatus.UNAVAILABLE)
                    self._providers.pop(organ_id, None)
                    attached = False
                    provider_name = None
                    last_error = (descriptor.last_error
                                  or "provider unavailable after checkpoint restore")
                self._organs[organ_id] = OrganDescriptor(
                    organ_id=descriptor.organ_id,
                    kind=descriptor.kind,
                    modality=descriptor.modality,
                    status=status,
                    permission_scope=descriptor.permission_scope,
                    capabilities=descriptor.capabilities,
                    parameter_schema=deepcopy(dict(descriptor.parameter_schema)),
                    target_scope=deepcopy(dict(descriptor.target_scope)),
                    provider_name=provider_name,
                    attached=attached,
                    last_error=last_error,
                    revision=descriptor.revision,
                    updated_mono_ns=descriptor.updated_mono_ns,
                )
                self._permissions[organ_id] = restored._permissions[organ_id]
            return tuple(self._organs.values())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OrganRegistry":
        if not isinstance(value, Mapping) or set(value) != {"schema", "identity", "organs", "permissions"}:
            raise ValueError("organ registry fields are invalid")
        if value["schema"] != "xiaomeng-organ-registry-v1":
            raise ValueError("organ registry schema mismatch")
        identity = value["identity"]
        if not isinstance(identity, Mapping) or set(identity) != {"session_id", "environment_id", "generation"}:
            raise ValueError("organ registry identity is invalid")
        registry = cls(**{key: str(identity[key]) for key in ("session_id", "environment_id", "generation")})
        organs = value["organs"]
        if not isinstance(organs, (list, tuple)):
            raise ValueError("organ registry organs are invalid")
        seen_organs: set[str] = set()
        for raw in organs:
            descriptor = OrganDescriptor.from_dict(raw)
            if descriptor.organ_id in seen_organs:
                raise ValueError("organ registry contains duplicate organ ids")
            seen_organs.add(descriptor.organ_id)
            registry._organs[descriptor.organ_id] = descriptor
            registry._permissions[descriptor.organ_id] = OrganPermission(descriptor.organ_id)
        permissions = value["permissions"]
        if not isinstance(permissions, (list, tuple)):
            raise ValueError("organ registry permissions are invalid")
        seen_permissions: set[str] = set()
        for raw in permissions:
            permission = OrganPermission.from_dict(raw)
            if permission.organ_id not in registry._organs:
                raise ValueError("permission references unknown organ")
            if permission.organ_id in seen_permissions:
                raise ValueError("organ registry contains duplicate permission ids")
            seen_permissions.add(permission.organ_id)
            registry._permissions[permission.organ_id] = permission
        return registry

    def event_context(self, organ_id: str, *, logical_tick: int, scope: str | None = None) -> OrganEventContext:
        descriptor = self.descriptor(organ_id)
        selected = descriptor.permission_scope if scope is None else str(scope).strip()
        if not self.permits(organ_id, selected):
            raise PermissionError(f"organ permission is not granted: {organ_id}")
        if type(logical_tick) is not int or logical_tick < 0:
            raise ValueError("logical_tick must be a non-negative integer")
        return OrganEventContext(self.session_id, self.environment_id, self.generation, selected, logical_tick)

    def _require(self, organ_id: str) -> OrganDescriptor:
        key = str(organ_id).strip()
        try:
            return self._organs[key]
        except KeyError as exc:
            raise KeyError(f"unknown organ: {key}") from exc

    @staticmethod
    def _replace(current: OrganDescriptor, **changes: Any) -> OrganDescriptor:
        values = {field: getattr(current, field) for field in current.__dataclass_fields__}
        values.update(changes)
        values["revision"] = current.revision + 1
        values["updated_mono_ns"] = time.monotonic_ns()
        return OrganDescriptor(**values)


__all__ = ["OrganKind", "OrganDescriptor", "OrganPermission", "OrganEventContext", "OrganDispatchReceipt", "OrganRegistry"]
