"""Screen-only EnvironmentAdapter for governed virtual teaching actions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Protocol

from xiaomeng.core.contracts import Action, EvidenceStatus, Observation, Outcome, VerificationStatus
from .pixel_verifier import PixelVerifier
from .screen_contracts import FramePacket
from .virtual_action_bridge import (
    ACTION_KEY_TAP,
    ACTION_MOUSE_CLICK,
    ACTION_MOUSE_MOVE,
    ActionDispatch,
    VirtualActionBridge,
)
from xiaomeng.modalities.vision.learner import VisualLearnerV2


class FrameSource(Protocol):
    def capture(self) -> FramePacket: ...


@dataclass(frozen=True)
class _PendingAction:
    action_id: str
    provisional_outcome_id: str
    before: FramePacket
    event_refs: tuple[str, ...]


class ScreenTeachingAdapter:
    """Environment adapter whose observations are derived exclusively from pixels."""

    environment_id = "screen-teaching"
    environment_version = "v1"
    action_space = (ACTION_KEY_TAP, ACTION_MOUSE_MOVE, ACTION_MOUSE_CLICK)
    action_space_ref = "screen-teaching-v1"

    def __init__(self, frame_source: FrameSource, action_bridge: VirtualActionBridge,
                 verifier: Optional[PixelVerifier] = None, visual_learner: Optional[VisualLearnerV2] = None):
        self._frame_source = frame_source
        self._action_bridge = action_bridge
        self._verifier = verifier or PixelVerifier()
        self._visual_factory = lambda: VisualLearnerV2(analysis_max_side=160, analysis_mode="preview")
        self._visual_learner = visual_learner or self._visual_factory()
        self._last_frame: Optional[FramePacket] = None
        self._seen_frame_ids: set[str] = set()
        self._pending: Optional[_PendingAction] = None
        self._last_dispatch: Optional[ActionDispatch] = None
        self._last_verification = None
        self._interrupted = False
        self._outcome_sequence = 0

    @property
    def last_frame(self) -> Optional[FramePacket]:
        return self._last_frame

    def reset(self) -> Observation:
        reset = getattr(self._frame_source, "reset", None)
        if callable(reset):
            reset()
        self._action_bridge.reset()
        self._visual_learner = self._visual_factory()
        self._last_frame = None
        self._seen_frame_ids.clear()
        self._pending = None
        self._interrupted = False
        return self.observe()

    def observe(self) -> Observation:
        packet = self._frame_source.capture()
        if packet.frame_id in self._seen_frame_ids:
            raise RuntimeError("frame source reused a frame_id within one session")
        if self._last_frame is not None and packet.mono_ns <= self._last_frame.mono_ns:
            raise RuntimeError("frame source returned a non-monotonic frame")
        self._seen_frame_ids.add(packet.frame_id)
        self._last_frame = packet
        visual = self._visual_learner.feed_frame(
            packet.pixels,
            ts=packet.mono_ns / 1_000_000_000.0,
            color_patch=packet.pixels,
            color_order="BGRA",
        )
        frame_data = visual["frame"] if visual is not None else {}
        signature = tuple(float(value) for value in frame_data.get("signature_64", ()))
        return Observation(
            observation_id=f"obs-{packet.frame_id}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=signature,
            metadata={
                "frame_id": packet.frame_id,
                "frame_ref": packet.evidence_ref,
                "width": packet.width,
                "height": packet.height,
                "color_order": packet.color_order,
                "change_magnitude": float(frame_data.get("change_magnitude", 0.0)),
                "roi_count": int(frame_data.get("roi_count", 0)),
                "object_count": len(frame_data.get("objects", ())),
            },
            evidence_status=EvidenceStatus.OBSERVED,
            source_ref=packet.evidence_ref,
            mono_ns=packet.mono_ns,
        )

    def execute(self, action: Action) -> Outcome:
        invalid = self._validate_action(action)
        if self._interrupted:
            return self._outcome(action, None, VerificationStatus.FAILED, EvidenceStatus.INCONCLUSIVE, "interrupted", ())
        if invalid is not None:
            return self._outcome(action, None, VerificationStatus.FAILED, EvidenceStatus.OBSERVED, invalid, ())
        if self._last_frame is None:
            return self._outcome(action, None, VerificationStatus.INCONCLUSIVE, EvidenceStatus.INCONCLUSIVE, "missing before frame", ())
        if self._pending is not None:
            return self._outcome(action, None, VerificationStatus.FAILED, EvidenceStatus.INCONCLUSIVE, "another action is awaiting verification", ())
        provisional = self._outcome(action, None, VerificationStatus.UNVERIFIED, EvidenceStatus.OBSERVED, "virtual action pending verification", ())
        pending = _PendingAction(action.action_id, provisional.outcome_id, self._last_frame, ())
        self._pending = pending
        try:
            dispatch = self._action_bridge.dispatch(action)
        except Exception as error:
            self._pending = None
            reason = str(error) if isinstance(error, (TypeError, ValueError)) else f"virtual dispatch failed: {type(error).__name__}"
            return self._outcome(action, None, VerificationStatus.FAILED, EvidenceStatus.INCONCLUSIVE, reason, ())
        self._pending = _PendingAction(action.action_id, provisional.outcome_id, self._last_frame, dispatch.event_refs)
        return self._outcome(action, None, VerificationStatus.UNVERIFIED, EvidenceStatus.OBSERVED, "virtual action dispatched", dispatch.event_refs, outcome_id=provisional.outcome_id)

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        pending = self._pending
        if self._interrupted or pending is None:
            return self._outcome(action, None, VerificationStatus.INCONCLUSIVE, EvidenceStatus.INCONCLUSIVE, "no active action evidence", ())
        if action.action_id != pending.action_id or outcome.action_id != action.action_id or outcome.outcome_id != pending.provisional_outcome_id:
            return self._outcome(action, None, VerificationStatus.INCONCLUSIVE, EvidenceStatus.INCONCLUSIVE, "outcome does not match pending action", ())
        self._pending = None
        after_observation = self.observe()
        after_packet = self._last_frame
        assert after_packet is not None
        verification = self._verifier.verify(pending.before, after_packet)
        refs = tuple(dict.fromkeys(pending.event_refs + (verification.evidence_ref, pending.before.evidence_ref, after_packet.evidence_ref)))
        if not verification.verified:
            return self._outcome(action, after_observation, VerificationStatus.INCONCLUSIVE, EvidenceStatus.INCONCLUSIVE, verification.reason, refs)
        return self._outcome(action, after_observation, VerificationStatus.VERIFIED, EvidenceStatus.ACTION_VERIFIED, verification.reason, refs)

    def interrupt(self) -> None:
        self._interrupted = True
        self._pending = None
        self._action_bridge.reset()
        callback = getattr(self._frame_source, "interrupt", None)
        if callable(callback):
            callback()

    def resume(self) -> None:
        self._interrupted = False
        callback = getattr(self._frame_source, "resume", None)
        if callable(callback):
            callback()

    def _validate_action(self, action: Action) -> Optional[str]:
        if action.environment_id != self.environment_id or action.action_code not in self.action_space:
            return "action outside screen contract"
        if action.action_space_ref != self.action_space_ref:
            return "action_space_ref does not match screen contract"
        if action.permission_level != "sandbox":
            return "permission_level is not sandbox"
        if action.reversible is not True:
            return "sandbox actions must be reversible"
        return None

    def _outcome(self, action: Action, observation: Optional[Observation], verification: VerificationStatus,
                 evidence: EvidenceStatus, reason: str, refs: tuple[str, ...], outcome_id: Optional[str] = None) -> Outcome:
        if outcome_id is None:
            self._outcome_sequence += 1
            digest = hashlib.sha256(f"{action.action_id}:{self._outcome_sequence}:{reason}:{refs}".encode("utf-8")).hexdigest()[:16]
            outcome_id = f"screen-outcome-{digest}"
        return Outcome(
            outcome_id=outcome_id,
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=observation,
            verification_status=verification,
            evidence_status=evidence,
            terminal=False,
            reason=reason,
            evidence_refs=refs,
        )
