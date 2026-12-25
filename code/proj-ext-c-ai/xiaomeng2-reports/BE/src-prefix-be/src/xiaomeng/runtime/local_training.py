"""Direct local teaching-window runtime; sandbox is regression-only."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping

from xiaomeng.desktop.adapter import DesktopEnvironmentAdapter, DesktopFrame
from xiaomeng.desktop.contracts import DESKTOP_INPUT_CAPABILITIES
from xiaomeng.desktop.windows_backend import WindowsDesktopBackend
from xiaomeng.runtime.configuration import DesktopPolicy, RuntimeConfig
from xiaomeng.runtime.environment_identity import CAPTURE_SCOPES, environment_identity
from xiaomeng.runtime.evidence_runtime import (
    LEGACY_ENVIRONMENT_ID,
    EvidenceRuntime,
)
from xiaomeng.runtime.lifecycle import CycleResult, LifecycleCoordinator
from xiaomeng.runtime.visual_organ import PersistentVisualOrgan
from xiaomeng.runtime.continuous_subject import (
    ContinuousSubjectRuntime,
    SubjectRuntimeSnapshot,
)
from xiaomeng.runtime.organs import OrganKind, OrganRegistry
from xiaomeng.events.models import Modality, OrganStatus
from xiaomeng.modalities.audio.capture import AudioCapture
from xiaomeng.modalities.audio.provider import AudioProvider


class _VisualOrganDesktopCapture:
    """Expose the persistent organ's newest real frame to the desktop body.

    The capture worker remains the sole owner of native screen acquisition.
    Lifecycle reads the latest immutable packet produced by that worker, so
    the subject does not open a second capture loop for each prediction.
    """

    def __init__(self, organ: PersistentVisualOrgan, backend: WindowsDesktopBackend) -> None:
        self._organ = organ
        self._backend = backend
        self._last_frame_id: str | None = None

    def target_identity(self) -> tuple[str, str]:
        return self._backend.target_identity()

    def capture(self) -> DesktopFrame:
        latest = self._organ.latest()
        if latest is None:
            # Seed the stream only once when a caller observes immediately
            # after attach; subsequent frames are always worker-owned.
            packet = self._backend.capture_packet()
            self._last_frame_id = packet.frame_id
            return DesktopFrame.from_frozen_pixels(
                pixels=packet.pixels,
                monotonic_ns=packet.mono_ns,
                target_id=packet.source,
                capture_id=packet.frame_id,
                source_id=packet.source,
            )
        # The lifecycle advances the core only on new evidence. Wait briefly
        # for the persistent observer when its cadence is below the subject
        # scheduler, instead of replaying the same frame identity.
        deadline = time.monotonic() + 0.25
        while (
            self._last_frame_id is not None
            and latest is not None
            and latest[0].frame_id == self._last_frame_id
            and time.monotonic() < deadline
        ):
            time.sleep(0.001)
            latest = self._organ.latest()
        if latest is None:
            raise RuntimeError("persistent visual organ has no current frame")
        sample, _estimate = latest
        if self._last_frame_id == sample.frame_id:
            raise RuntimeError("persistent visual organ produced no new frame")
        self._last_frame_id = sample.frame_id
        # ``FrameSample`` carries pixels and frame identity only; the capture
        # source is the body's own observable target, exactly as
        # ``capture_packet`` labels the packets this organ was fed.
        process, title = self._backend.target_identity()
        source = f"{process}:{title}"
        return DesktopFrame.from_frozen_pixels(
            pixels=sample.pixels,
            monotonic_ns=sample.mono_ns,
            target_id=source,
            capture_id=sample.frame_id,
            source_id=source,
        )

    def close(self) -> None:
        # The backend is owned by LocalTeachingRuntime and is closed there.
        return


@dataclass
class LocalTeachingRuntime:
    """A real local teaching-window body with explicit target containment."""

    config: RuntimeConfig
    body: DesktopEnvironmentAdapter
    lifecycle: LifecycleCoordinator
    visual_organ: PersistentVisualOrgan
    subject_runtime: ContinuousSubjectRuntime | None = None
    audio_captures: tuple[AudioCapture, ...] = ()
    audio_providers: tuple[AudioProvider, ...] = ()
    stopped: bool = False

    @staticmethod
    def _target_process(capture_scope: str, process: str | None) -> str:
        """The process name the body is bound to for one capture scope."""
        return process or (
            "desktop" if capture_scope in {"desktop", "display", "region"}
            else "<title-bound>")

    @staticmethod
    def _environment_id_for(
        *,
        capture_scope: str,
        process: str | None,
        window_title: str | None,
        display_id: str | None,
        region: tuple[int, int, int, int] | None,
    ) -> str:
        """Derive the environment identity from the observable binding facts.

        The identity comes from what the body is actually bound to (capture
        scope plus process, window title, display, or region) -- never from a
        fixed label.  ``<title-bound>`` is a placeholder the body uses until
        the operating system resolves a real target, so it is never taken as
        an observable process name; a caller-supplied real process name still
        is.  ``environment_identity`` rejects a scope whose facts are missing,
        so an unbound target cannot invent an environment either.
        """
        if capture_scope not in CAPTURE_SCOPES:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        declared = process.strip() if isinstance(process, str) else None
        observable_process = declared if declared and declared != "<title-bound>" else None
        title = window_title.strip() if isinstance(window_title, str) else None
        if capture_scope == "window" and observable_process is None and not title:
            raise ValueError(
                "window capture needs an observable process or window title to "
                "identify the environment")
        if capture_scope == "display" and not display_id:
            raise ValueError("display capture requires display_id")
        if capture_scope == "region" and region is None:
            raise ValueError("region capture requires region")
        return environment_identity(
            capture_scope=capture_scope,
            process=observable_process,
            window_title=title or None,
            display_id=display_id,
            region=region,
        )

    @classmethod
    def create(
        cls,
        *,
        data_root: Path,
        window_title: str,
        process: str | None = None,
        region: tuple[int, int, int, int] | None = None,
        process_id: int | None = None,
        hwnd: int | None = None,
        capture_scope: str = "window",
        display_id: str | None = None,
        audio_sources: tuple[str, ...] = (),
        audio_device_ids: tuple[str | None, ...] = (),
        audio_block_duration_s: float = 0.1,
    ) -> "LocalTeachingRuntime":
        if capture_scope not in CAPTURE_SCOPES:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        if capture_scope == "window" and not window_title and not process and not process_id and not hwnd:
            raise ValueError("a teaching window title or process, process id, or hwnd is required for window capture")
        if capture_scope == "display" and not display_id:
            raise ValueError("display capture requires display_id")
        if capture_scope == "region" and region is None:
            raise ValueError("region capture requires region")
        if any(source not in {"microphone", "system_audio"} for source in audio_sources):
            raise ValueError("audio_sources must contain microphone or system_audio")
        if audio_device_ids and len(audio_device_ids) != len(audio_sources):
            raise ValueError("audio_device_ids must align with audio_sources")
        if audio_block_duration_s <= 0:
            raise ValueError("audio_block_duration_s must be positive")
        backend = WindowsDesktopBackend(
            target_process=cls._target_process(capture_scope, process),
            target_title=window_title,
            allowed_region=region,
            target_process_id=process_id,
            target_hwnd=hwnd,
            capture_scope=capture_scope,
            display_id=display_id,
        )
        # Containment is declared before the body is resumed.  A window named
        # only by process id or handle declares no title, so the policy is
        # completed from the real window the operating system resolves for
        # that explicit handle.  The user named the exact target; nothing is
        # selected implicitly, and the resolved identity is then enforced by
        # the body for the whole run.
        allowed_processes: tuple[str, ...] = (
            (process,) if process
            else (("desktop",) if capture_scope in {"desktop", "display", "region"} else ())
        )
        allowed_window_titles: tuple[str, ...] = (window_title,) if window_title else ()
        resolved_title: str | None = None
        resolved_process: str | None = None
        if capture_scope == "window" and not window_title and not process:
            resolved_process, candidate_title = backend.target_identity()
            if candidate_title and not candidate_title.startswith("NOT_VERIFIED:"):
                resolved_title = candidate_title
                allowed_window_titles = (resolved_title,)
            # An unresolvable handle leaves containment empty, so the body
            # refuses to resume instead of running against a placeholder.
        policy = DesktopPolicy(
            enabled=True,
            allowed_processes=allowed_processes,
            allowed_window_titles=allowed_window_titles,
            allowed_region=region,
        )
        # Environment identity is derived from the observable target binding
        # facts of *this* body, so two different windows are two environments
        # and the same window reopened is the same environment.  The ledger,
        # events, episodes, and audio organs all carry this one identity; the
        # subject identity stays the data root's own and is never forked here.
        # A target named only by handle is identified by what the operating
        # system resolved for it, never by a placeholder.
        environment_id = cls._environment_id_for(
            capture_scope=capture_scope,
            process=process or resolved_process,
            window_title=window_title or resolved_title,
            display_id=display_id,
            region=region,
        )
        config = RuntimeConfig(data_root=data_root, desktop=policy)
        body = DesktopEnvironmentAdapter(policy, backend, backend)
        body.resume()  # verifies the actual foreground target before returning
        visual_organ = PersistentVisualOrgan(target_hz=120.0, buffer_size=240)
        visual_organ.start()
        visual_organ.attach(backend.capture_packet)
        # Register the two body surfaces explicitly so vision consumes the
        # persistent worker stream while input remains bound to the real body.
        registry = OrganRegistry(
            session_id=config.data_root.name,
            environment_id=environment_id,
            generation=config.generation,
        )
        registry.register(
            "desktop_input", kind=OrganKind.DESKTOP_INPUT,
            modality=Modality.ACTION, permission_scope="desktop",
            capabilities=("move", "move_relative", "click", "button_down", "button_up", "key", "key_down", "key_up", "scroll", "write"),
            parameter_schema={"move": {"x": "int", "y": "int"}, "move_relative": {"dx": "int", "dy": "int"}, "key_down": {"key": "string"}, "key_up": {"key": "string"}, "scroll": {"amount": "int"}, "window": {"action": "activate|minimize|maximize|restore|close"}},
            target_scope={"capture_scope": capture_scope, "region": region},
            status=body.health, provider=body,
        )
        registry.grant("desktop_input", "desktop")
        visual_capture = _VisualOrganDesktopCapture(visual_organ, backend)
        registry.register(
            "desktop_vision", kind=OrganKind.VISION,
            modality=Modality.VISION, permission_scope="desktop",
            capabilities=("observe_screen", "capture_display", "capture_window", "capture_region"),
            status=OrganStatus.AVAILABLE, provider=visual_capture,
        )
        registry.grant("desktop_vision", "desktop")
        # One data root is one subject identity.  Open (not create) the
        # evidence runtime so a second run on the same root recovers the
        # checkpointed ledger and continues the same causal account instead
        # of forking a new one; a lock held by a live session still fails
        # closed.
        evidence = EvidenceRuntime.open(
            config, environment_id=environment_id,
            session_id=config.data_root.name,
            legacy_environment_id=LEGACY_ENVIRONMENT_ID,
            # The legacy "desktop" label named full-desktop capture.  Only the
            # full-desktop environment may reuse that account; a window or
            # display target is a different environment and gets its own.
            alias_legacy_root=capture_scope == "desktop")
        lifecycle = LifecycleCoordinator(
            config, body, evidence=evidence, organ_registry=registry,
            environment_id=environment_id)
        captures: list[AudioCapture] = []
        providers: list[AudioProvider] = []
        for index, source in enumerate(audio_sources):
            capture = AudioCapture(
                "loopback" if source == "system_audio" else "microphone",
                device_id=(audio_device_ids[index] if audio_device_ids else None),
                block_duration=audio_block_duration_s,
                enabled=True,
            )
            provider = AudioProvider(
                config.data_root / "audio" / source,
                session_id=config.data_root.name,
                environment_id=environment_id,
                generation=config.generation,
                enabled=True,
            )
            captures.append(capture)
            providers.append(provider)
        return cls(
            config=config, body=body, lifecycle=lifecycle,
            visual_organ=visual_organ,
            audio_captures=tuple(captures), audio_providers=tuple(providers),
        )

    def observe(self) -> DesktopFrame:
        """Capture one real frame; no synthetic fallback."""
        return self.body.observe()

    def target_identity(self) -> tuple[str, str]:
        """The observable process and window title this body is bound to."""
        return self.body._capture.target_identity()

    def select_capture(
        self,
        *,
        capture_scope: str,
        window_title: str = "",
        process: str | None = None,
        process_id: int | None = None,
        hwnd: int | None = None,
        region: tuple[int, int, int, int] | None = None,
        display_id: str | None = None,
    ) -> None:
        """Switch capture source on the same living subject and body."""
        if capture_scope not in CAPTURE_SCOPES:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        if capture_scope == "display" and not display_id:
            raise ValueError("display capture requires display_id")
        if capture_scope == "region" and region is None:
            raise ValueError("region capture requires region")
        if capture_scope == "window" and not (window_title.strip() or process or process_id or hwnd):
            raise ValueError("window capture requires title, process, process id, or hwnd")
        target_process = self._target_process(capture_scope, process)
        # Derive the environment identity before anything changes: a target
        # whose observable facts cannot identify an environment must fail
        # closed without having rebound the body or opened another account.
        # A window named only by handle is identified by what the operating
        # system resolved for it, so the body is asked first.
        resolved_process, resolved_title = self.target_identity()
        environment_id = self._environment_id_for(
            capture_scope=capture_scope,
            process=process or resolved_process,
            window_title=window_title or (
                None if str(resolved_title).startswith("NOT_VERIFIED:")
                else resolved_title),
            display_id=display_id,
            region=region,
        )
        policy = DesktopPolicy(
            enabled=True,
            allowed_processes=(target_process,) if target_process else (),
            allowed_window_titles=(window_title,) if window_title else (),
            allowed_region=region,
            max_actions_per_minute=self.config.desktop.max_actions_per_minute,
            verification_failure_limit=self.config.desktop.verification_failure_limit,
        )
        self.body.select_target(
            policy=policy,
            capture_scope=capture_scope,
            target_title=window_title,
            target_process=target_process,
            target_process_id=process_id,
            target_hwnd=hwnd,
            allowed_region=region,
            display_id=display_id,
        )
        object.__setattr__(self.config, "desktop", policy)
        # The body is bound; the environment identity now follows the target
        # that was actually bound.  This is a relabel of *where* the one
        # subject is living, never a second subject: the evidence account of
        # the new environment is opened and the same subject boundary joins
        # both accounts.
        previous = self.lifecycle.environment_id
        try:
            self.lifecycle.rebind_environment(environment_id)
        except Exception:
            # The account of the new environment could not be opened; put the
            # body back on the environment whose evidence is still open rather
            # than continuing to file facts under a label that has no account.
            try:
                self.body.select_target(
                    policy=object.__getattribute__(self.config, "desktop"),
                    capture_scope=capture_scope,
                    target_title=window_title,
                    target_process=target_process,
                    target_process_id=process_id,
                    target_hwnd=hwnd,
                    allowed_region=region,
                    display_id=display_id,
                )
            except Exception:
                self.body.emergency_stop("environment_rebind_failed")
            raise
        if previous != environment_id:
            object.__setattr__(self, "audio_providers", tuple(
                AudioProvider(
                    provider.root,
                    session_id=provider.session_id,
                    environment_id=environment_id,
                    generation=provider.generation,
                    enabled=provider.status is not OrganStatus.DISABLED,
                )
                for provider in self.audio_providers
            ))

    def run_action(
        self,
        *,
        action_id: str,
        action_type: str,
        parameters: dict[str, object],
        authorization_ref: str = "local-teaching-window",
    ) -> CycleResult:
        """Run one explicitly selected, authorized, independently verified action."""
        return self.lifecycle.run_desktop_cycle(
            action_id=action_id,
            action_type=action_type,
            parameters=parameters,
            prediction_id=None,
            authorization_ref=authorization_ref,
        )

    def start(
        self,
        *,
        action_selector: Callable[[int, Any], Mapping[str, Any] | None] | None = None,
        drive: Any | None = None,
        audio_observer: Callable[[int], Iterable[Any]] | None = None,
        max_cycles: int | None = None,
    ) -> ContinuousSubjectRuntime:
        """Start the one continuous subject loop against the live desktop."""
        if self.subject_runtime is None:
            observer = audio_observer
            if observer is None and self.audio_captures:
                observer = self._capture_audio_events
            self.subject_runtime = self.lifecycle.start_continuous_runtime(
                action_selector=action_selector,
                drive=drive,
                audio_observer=observer,
                checkpoint_every=1,
                idle_seconds=0.01,
                max_cycles=max_cycles,
            )
        else:
            if action_selector is not None or drive is not None or audio_observer is not None:
                raise RuntimeError("continuous subject is already configured")
            self.subject_runtime.start_background(max_cycles=max_cycles)
        return self.subject_runtime

    def _capture_audio_events(self, _logical_tick: int) -> tuple[Any, ...]:
        events: list[Any] = []
        for capture, provider in zip(self.audio_captures, self.audio_providers):
            for packet in capture.drain(limit=8):
                try:
                    events.append(provider.record(packet).event)
                except Exception:
                    # A malformed/device-failed packet degrades its own organ;
                    # the visual/action subject remains alive and recoverable.
                    continue
        return tuple(events)

    def pause(self) -> None:
        if self.subject_runtime is not None:
            self.subject_runtime.pause()

    def resume(self) -> None:
        if self.subject_runtime is not None:
            self.subject_runtime.resume()

    def wait(self, *, timeout: float | None = None) -> SubjectRuntimeSnapshot | None:
        """Block until the continuous subject loop stops, then report it.

        Returns ``None`` when no loop was started.  The caller stays on one
        identity: the returned snapshot is the scheduler's own durable view
        (status, logical tick, crash count, last error).
        """
        runtime = self.subject_runtime
        if runtime is None:
            return None
        thread = getattr(runtime, "_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        return runtime.snapshot

    def stop(self, reason: str = "operator_stop") -> None:
        """Release the whole body: loop, organs, audio captures, and ledger.

        Order matters.  The scheduler is stopped and joined first so no cycle
        can still be reading the vision organ or dispatching input while the
        body is torn down.  Only then are the durable subject state, the
        audio organs, the persistent visual organ, and the desktop body
        released.  Repeating the call is a no-op, so a CLI ``finally`` block
        can always call it.
        """
        if self.stopped:
            return
        if self.subject_runtime is not None:
            self.subject_runtime.stop()
            self.wait(timeout=10.0)
        try:
            # Checkpoints the evidence chain and releases the durable path
            # locks so the next process resumes one continuous identity.
            self.lifecycle.close(reason=reason)
        finally:
            for capture in self.audio_captures:
                capture.stop()
            self.visual_organ.stop()
            self.body.emergency_stop(reason)
            self.body.close()
            self.stopped = True
