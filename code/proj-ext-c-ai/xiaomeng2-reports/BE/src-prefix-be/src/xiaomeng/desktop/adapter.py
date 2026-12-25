"""Contained desktop adapter. Dispatch is impossible without explicit policy."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from xiaomeng.environments.screen_contracts import FrameSequence
from xiaomeng.events.models import OrganStatus
from xiaomeng.runtime.configuration import DesktopPolicy


@dataclass(frozen=True)
class DesktopFrame:
    pixels: np.ndarray
    monotonic_ns: int
    target_id: str
    capture_id: str | None = None
    source_id: str = "desktop"
    # The transport's own capture-arrival sequence (see ``FrameSequence``).
    # ``monotonic_ns`` stays the capture's clock reading for diagnostics; the
    # sequence is what a consumer may order two frames by. ``None`` means this
    # transport exposes no arrival counter.
    sequence: FrameSequence | None = None
    _digest_cache: str | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.monotonic_ns, int) or isinstance(self.monotonic_ns, bool) or self.monotonic_ns < 0:
            raise ValueError("desktop frame clock must be a non-negative integer")
        if not isinstance(self.target_id, str) or not self.target_id.strip():
            raise ValueError("desktop frame target_id cannot be empty")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("desktop frame source_id cannot be empty")
        if self.sequence is not None and not isinstance(self.sequence, FrameSequence):
            raise TypeError("desktop frame sequence must be a FrameSequence or None")
        pixels = np.asarray(self.pixels)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.size == 0:
            raise ValueError("desktop frame pixels must be a non-empty HxWx3/4 image")
        if pixels.dtype != np.uint8:
            raise TypeError("desktop frame pixels must use uint8")
        # The ordinary constructor is the defensive boundary for callers that
        # do not own the provider buffer. Native capture adapters use
        # from_owned_pixels below to freeze their already-owned allocation
        # without paying a second full-resolution copy.
        frozen = np.array(pixels, dtype=np.uint8, copy=True, order="C")
        frozen.setflags(write=False)
        object.__setattr__(self, "pixels", frozen)

    @classmethod
    def from_owned_pixels(
        cls,
        *,
        pixels: np.ndarray,
        monotonic_ns: int,
        target_id: str,
        capture_id: str | None = None,
        source_id: str = "desktop",
        sequence: FrameSequence | None = None,
    ) -> "DesktopFrame":
        """Freeze a newly allocated provider buffer without a second copy."""
        if not isinstance(monotonic_ns, int) or isinstance(monotonic_ns, bool) or monotonic_ns < 0:
            raise ValueError("desktop frame clock must be a non-negative integer")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("desktop frame target_id cannot be empty")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("desktop frame source_id cannot be empty")
        if sequence is not None and not isinstance(sequence, FrameSequence):
            raise TypeError("desktop frame sequence must be a FrameSequence or None")
        owned = np.asarray(pixels)
        if owned.ndim != 3 or owned.shape[2] not in (3, 4) or owned.size == 0:
            raise ValueError("desktop frame pixels must be a non-empty HxWx3/4 image")
        if owned.dtype != np.uint8:
            raise TypeError("desktop frame pixels must use uint8")
        if not owned.flags.c_contiguous or not owned.flags.owndata or not owned.flags.writeable:
            raise ValueError("owned desktop frame pixels must be a writable contiguous allocation")
        owned.setflags(write=False)
        frame = object.__new__(cls)
        object.__setattr__(frame, "pixels", owned)
        object.__setattr__(frame, "monotonic_ns", monotonic_ns)
        object.__setattr__(frame, "target_id", target_id)
        object.__setattr__(frame, "capture_id", capture_id)
        object.__setattr__(frame, "source_id", source_id)
        object.__setattr__(frame, "sequence", sequence)
        object.__setattr__(frame, "_digest_cache", None)
        return frame

    @classmethod
    def from_frozen_pixels(
        cls,
        *,
        pixels: np.ndarray,
        monotonic_ns: int,
        target_id: str,
        capture_id: str | None = None,
        source_id: str = "desktop",
        sequence: FrameSequence | None = None,
    ) -> "DesktopFrame":
        """Reuse an existing contiguous read-only provider buffer."""
        frozen = np.asarray(pixels)
        if frozen.ndim != 3 or frozen.shape[2] not in (3, 4) or frozen.size == 0:
            raise ValueError("desktop frame pixels must be a non-empty HxWx3/4 image")
        if frozen.dtype != np.uint8:
            raise TypeError("desktop frame pixels must use uint8")
        if frozen.flags.writeable or not frozen.flags.c_contiguous:
            raise ValueError("frozen desktop frame pixels must be read-only and contiguous")
        if not isinstance(monotonic_ns, int) or isinstance(monotonic_ns, bool) or monotonic_ns < 0:
            raise ValueError("desktop frame clock must be a non-negative integer")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("desktop frame target_id cannot be empty")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("desktop frame source_id cannot be empty")
        if sequence is not None and not isinstance(sequence, FrameSequence):
            raise TypeError("desktop frame sequence must be a FrameSequence or None")
        frame = object.__new__(cls)
        object.__setattr__(frame, "pixels", frozen)
        object.__setattr__(frame, "monotonic_ns", monotonic_ns)
        object.__setattr__(frame, "target_id", target_id)
        object.__setattr__(frame, "capture_id", capture_id)
        object.__setattr__(frame, "source_id", source_id)
        object.__setattr__(frame, "sequence", sequence)
        object.__setattr__(frame, "_digest_cache", None)
        return frame

    @property
    def frame_id(self) -> str:
        """Stable provider identity, distinct from the monotonic clock."""
        return self.capture_id or f"{self.target_id}:{self.monotonic_ns}:{self.digest}"

    @property
    def digest(self) -> str:
        cached = self._digest_cache
        if cached is not None:
            return cached
        digest = hashlib.sha256(memoryview(self.pixels).cast("B")).hexdigest()
        object.__setattr__(self, "_digest_cache", digest)
        return digest


class DesktopCapture(Protocol):
    def capture(self) -> DesktopFrame: ...
    def target_identity(self) -> tuple[str, str]: ...  # process, window title


class DesktopDriver(Protocol):
    def move(self, x: int, y: int) -> None: ...
    def move_relative(self, dx: int, dy: int) -> None: ...
    def click(self, button: str) -> None: ...
    def button_down(self, button: str) -> None: ...
    def button_up(self, button: str) -> None: ...
    def key(self, key: str) -> None: ...
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...
    def scroll(self, amount: int) -> None: ...
    def window_action(self, action: str, parameters: dict[str, object]) -> None: ...
    def write(self, text: str) -> None: ...


@dataclass(frozen=True)
class DesktopReceipt:
    action_id: str
    dispatched: bool
    reason: str
    monotonic_ns: int


class DesktopInputRefused(RuntimeError):
    """A driver's own verdict that this operation must not run.

    Raised by a desktop driver that checked its containment/foreground and
    availability rules and decided the operation cannot be delivered *before*
    anything was injected: the declared window is not in the foreground, the
    target window is unavailable, the coordinates are outside the authorized
    area.  ``DesktopEnvironmentAdapter.execute`` records this as the attempt's
    refusal -- no input left the body, so the body stays usable and a later
    attempt (for example after the target is back in the foreground) is
    allowed.  Any other exception is a real driver fault and still stops the
    body permanently; a driver that cannot classify its own failure must raise
    something else.
    """


class DesktopRateLimitReached(RuntimeError):
    """The adapter's own rolling-minute limit refused this attempt.

    The declared ``DesktopPolicy.max_actions_per_minute`` check runs before any
    driver call, so nothing was injected.  The refusal is recorded and the body
    stays usable: once the rolling minute admits another action the next
    attempt is dispatched under the same, unchanged limit.
    """


class DesktopEnvironmentAdapter:
    """Policy-contained executor with no fallback data or implicit target selection."""

    def __init__(self, policy: DesktopPolicy, capture: DesktopCapture, driver: DesktopDriver) -> None:
        self._policy = policy
        self._capture = capture
        self._driver = driver
        self._stopped = not policy.enabled
        self._failure_count = 0
        self._action_times: list[int] = []
        # Release errors from the most recent stop/close.  These are retained
        # instead of swallowed so a stuck key/button cannot disappear from the
        # audit when cleanup fails.
        self._release_failures: tuple[str, ...] = ()

    @property
    def health(self) -> OrganStatus:
        return OrganStatus.DISABLED if not self._policy.enabled else (OrganStatus.DEGRADED if self._stopped else OrganStatus.AVAILABLE)

    @property
    def release_failures(self) -> tuple[str, ...]:
        """Failed input releases from the last stop/close, for observer visibility."""
        return self._release_failures

    @property
    def policy(self) -> DesktopPolicy:
        """The policy this body currently enforces (read-only declaration).

        The returned value is the frozen policy object itself: a caller can
        read the declared limits (for example to pace its own dispatch
        attempts to them) but cannot widen, replace or bypass them through
        this property.
        """
        return self._policy

    @property
    def stopped(self) -> bool:
        """Whether this body's dispatch has been fail-closed stopped.

        Set by ``emergency_stop`` (a real driver fault, the verification
        failure limit) and by ``close``; cleared only by an explicit
        ``resume``/``select_target`` with a rebuilt policy.  Read-only.

        A refusal that injected nothing (containment/foreground verdict,
        rolling-minute limit) never sets this: such a refusal is the attempt's
        recorded fact and leaves the body able to try again.
        """
        return self._stopped

    def release_all(self) -> tuple[str, ...]:
        """Best-effort release of this body's held input without stopping it.

        Exposed as the release hook used by revoke and close paths.  Providers
        that do not hold input simply return no failures.  Failures are
        retained on ``release_failures`` so a revoked-but-stuck input stays
        observable even though the revoke caller discards the return value.
        """
        release = getattr(self._driver, "release_all", None)
        if not callable(release):
            self._release_failures = ()
            return ()
        try:
            result = release()
        except Exception as exc:
            failures = (f"release_all:{type(exc).__name__}:{exc}",)
        else:
            failures = tuple(str(item) for item in result) if isinstance(result, (tuple, list)) else ()
        self._release_failures = failures
        return failures

    def emergency_stop(self, reason: str = "operator_stop") -> tuple[str, ...]:
        """Stop the body first, then best-effort release held input.

        The stopped state is committed before any provider call so a failing or
        slow release can never resurrect dispatch.  Release errors are returned
        and retained on the adapter rather than being swallowed.
        """
        self._stopped = True
        return self.release_all()

    def resume(self) -> None:
        if not self._policy.enabled:
            raise RuntimeError("desktop body is disabled by policy")
        self._validate_target()
        self._stopped = False
        self._failure_count = 0

    def select_target(self, *, policy: DesktopPolicy | None = None, **selection: object) -> None:
        """Rebind the existing desktop body to one explicit capture source.

        The provider owns the native stream and performs the actual switch;
        this adapter only exposes the operation through the same body used by
        observation and action dispatch.  Providers without this capability
        are rejected instead of silently creating a second capture path.
        """
        selector = getattr(self._capture, "select_target", None)
        if not callable(selector):
            raise RuntimeError("desktop capture provider does not support target selection")
        if self._stopped:
            raise RuntimeError("desktop body is stopped")
        selector(**selection)
        # A target switch invalidates the old action containment.  Require a
        # matching policy when the caller changes the source; otherwise leave
        # the body stopped until an explicit resume with a rebuilt adapter.
        if policy is None:
            self._stopped = True
            return
        if not isinstance(policy, DesktopPolicy):
            raise TypeError("policy must be DesktopPolicy")
        if not policy.enabled:
            self._stopped = True
            object.__setattr__(self, "_policy", policy)
            return
        object.__setattr__(self, "_policy", policy)
        self._stopped = False
        self._validate_target()
        self._failure_count = 0

    def close(self) -> None:
        """Release optional capture/driver resources at lifecycle teardown.

        Cleanup is best effort: a failing release or provider close is
        recorded on ``release_failures`` but never aborts teardown.
        """
        seen: set[int] = set()
        failures: list[str] = []
        for provider in (self._capture, self._driver):
            release = getattr(provider, "release_all", None)
            if callable(release):
                try:
                    result = release()
                    if isinstance(result, (tuple, list)):
                        failures.extend(str(item) for item in result)
                except Exception as exc:
                    failures.append(f"release_all:{type(exc).__name__}:{exc}")
            close = getattr(provider, "close", None)
            if callable(close) and id(provider) not in seen:
                seen.add(id(provider))
                try:
                    close()
                except Exception as exc:
                    failures.append(f"close:{type(exc).__name__}:{exc}")
        self._release_failures = tuple(failures)
        self._stopped = True

    def observe(self) -> DesktopFrame:
        if self._stopped:
            raise RuntimeError("desktop body is stopped")
        self._validate_target()
        return self._capture.capture()

    def execute(self, action_id: str, action_type: str, parameters: dict[str, object], authorization_token: str | None = None, parameter_hash: str | None = None) -> DesktopReceipt:
        now = time.monotonic_ns()
        if self._stopped:
            return DesktopReceipt(action_id, False, "desktop body stopped", now)
        # A containment verdict and the rolling-minute limit refuse this attempt
        # *before* any input leaves the body.  Nothing was injected, so the
        # refusal is this attempt's recorded fact and the body stays usable: the
        # condition (foreground, declared window, rolling minute) may recover by
        # the next cycle.  Only a real driver fault inside the injection path
        # stops the body permanently (``emergency_stop`` / ``_dispatch_failure``),
        # and anything this adapter cannot classify is treated as such a fault.
        try:
            self._validate_target()
        except PermissionError as exc:
            return self._refused(action_id, str(exc), now)
        except DesktopInputRefused as exc:
            return self._refused(action_id, str(exc), now)
        except Exception as exc:  # noqa: BLE001 - unclassifiable: fail closed
            return self._dispatch_failure(action_id, exc, now)

        # Verify coordinates are within allowed region
        if action_type in {"move", "click"} and self._policy.allowed_region:
            x, y = parameters.get("x"), parameters.get("y")
            if x is not None and y is not None:
                rx, ry, rw, rh = self._policy.allowed_region
                if not (rx <= int(x) < rx + rw and ry <= int(y) < ry + rh):
                    return self._refused(
                        action_id,
                        f"coordinates ({x},{y}) outside allowed region", now)

        try:
            self._rate_limit(now)
        except DesktopRateLimitReached as exc:
            return self._refused(action_id, str(exc), now)

        try:
            if action_type == "move":
                self._driver.move(int(parameters["x"]), int(parameters["y"]))
            elif action_type == "move_relative":
                self._driver.move_relative(int(parameters["dx"]), int(parameters["dy"]))
            elif action_type == "click":
                self._driver.click(str(parameters.get("button", "left")))
            elif action_type == "button_down":
                self._driver.button_down(str(parameters.get("button", "left")))
            elif action_type == "button_up":
                self._driver.button_up(str(parameters.get("button", "left")))
            elif action_type == "key":
                self._driver.key(str(parameters["key"]))
            elif action_type == "key_down":
                self._driver.key_down(str(parameters["key"]))
            elif action_type == "key_up":
                self._driver.key_up(str(parameters["key"]))
            elif action_type == "scroll":
                self._driver.scroll(int(parameters["amount"]))
            elif action_type == "window":
                self._driver.window_action(str(parameters["action"]), dict(parameters))
            elif action_type == "write":
                self._driver.write(str(parameters["text"]))
            else:
                return DesktopReceipt(action_id, False, "unsupported desktop action", now)
        except DesktopInputRefused as exc:
            # The driver refused before injecting anything (foreground/containment
            # verdict): record the real reason; this attempt sent nothing and the
            # body stays usable for a later cycle.
            return self._refused(action_id, str(exc), now)
        except Exception as exc:  # noqa: BLE001 - unclassifiable: fail closed
            return self._dispatch_failure(action_id, exc, now)
        self._action_times.append(now)
        return DesktopReceipt(action_id, True, "dispatched; effect unverified", now)

    def _refused(self, action_id: str, detail: str, now: int) -> DesktopReceipt:
        """Record a refusal that injected nothing and left the body usable.

        The detail is the body's/driver's own verdict verbatim (foreground,
        declared window, coordinates, rolling-minute limit).  No limit, gate or
        containment rule is touched here: only the earlier behavior of
        permanently disabling the body after such a refusal is removed.
        """
        return DesktopReceipt(action_id, False, f"dispatch refused: {detail}", now)

    def _dispatch_failure(self, action_id: str, exc: BaseException, now: int) -> DesktopReceipt:
        """A real driver fault: fail closed and stop this body permanently."""
        failures = self.emergency_stop("dispatch_failure")
        reason = f"dispatch blocked: {type(exc).__name__}"
        if failures:
            # A blocked dispatch that could not fully release its input is
            # still stopped, but the incomplete cleanup stays visible.
            reason = f"{reason}; input release incomplete ({len(failures)})"
        return DesktopReceipt(action_id, False, reason, now)

    def verify_change(self, before: DesktopFrame, after: DesktopFrame, expected_change: bool = True, minimum_changed_fraction: float = 0.001) -> str:
        """Verify visual outcome. expected_change=False allows legitimate no-change actions."""
        if before.target_id != after.target_id or after.monotonic_ns <= before.monotonic_ns:
            self._record_failure()
            return "INCONCLUSIVE"
        if before.pixels.shape != after.pixels.shape:
            self._record_failure()
            return "INCONCLUSIVE"
        changed = float(np.count_nonzero(before.pixels != after.pixels)) / float(before.pixels.size)
        
        if expected_change:
            if changed >= minimum_changed_fraction:
                self._failure_count = 0
                return "VERIFIED"
            else:
                self._record_failure()
                return "FAILED"
        else:
            # No-change is expected; any change is suspicious but not necessarily wrong
            self._failure_count = 0
            return "VERIFIED" if changed < minimum_changed_fraction else "VERIFIED_WITH_UNEXPECTED_CHANGE"

    def _validate_target(self) -> None:
        process, title = self._capture.target_identity()
        process_ok = bool(self._policy.allowed_processes) and process in self._policy.allowed_processes
        title_ok = bool(self._policy.allowed_window_titles) and title in self._policy.allowed_window_titles
        if not (process_ok or title_ok or self._policy.allowed_region):
            raise PermissionError("desktop target outside configured containment")

    def _rate_limit(self, now: int) -> None:
        cutoff = now - 60_000_000_000
        self._action_times = [stamp for stamp in self._action_times if stamp >= cutoff]
        if len(self._action_times) >= self._policy.max_actions_per_minute:
            raise DesktopRateLimitReached("desktop action rate limit reached")

    def _record_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self._policy.verification_failure_limit:
            self.emergency_stop("verification_failure_limit")
