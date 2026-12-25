"""Environment-neutral continuous perception and action timing contracts."""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from xiaomeng.environments.screen_contracts import FrameSequence


class TrackingStatus(str, Enum):
    TRACKED = "TRACKED"
    PARTIAL = "PARTIAL"
    LOST = "LOST"
    INCONCLUSIVE = "INCONCLUSIVE"


class ActionStatus(str, Enum):
    PENDING = "PENDING"
    HELD = "HELD"
    CHANGED = "CHANGED"
    RELEASED = "RELEASED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class FrameSample:
    frame_id: str
    mono_ns: int
    pixels: np.ndarray
    state_hash: str
    visual_ref: str
    capture_latency_ns: int
    space_id: str = ""
    # The transport's own arrival sequence, carried through analysis exactly as
    # it was read from the source packet.  It is not recomputed here: the
    # counting authority is the capture backend and re-deriving it would invent
    # a second, incomparable counter.  ``None`` when the transport exposes none.
    sequence: FrameSequence | None = None

    def __post_init__(self) -> None:
        if self.mono_ns < 0 or self.capture_latency_ns < 0:
            raise ValueError("frame timing cannot be negative")
        if not isinstance(self.space_id, str):
            raise TypeError("frame space_id must be a string")
        if self.sequence is not None and not isinstance(self.sequence, FrameSequence):
            raise TypeError("frame sequence must be a FrameSequence or None")
        pixels = np.asarray(self.pixels)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("continuous frame must be BGRA")
        if pixels.dtype != np.uint8:
            raise TypeError("continuous frame pixels must use uint8")
        # FramePacket has already established this exact immutability boundary.
        # Keep it rather than copying a 4K frame again at capture cadence.
        if pixels.flags.writeable or not pixels.flags.c_contiguous:
            pixels = np.array(pixels, dtype=np.uint8, copy=True, order="C")
            pixels.setflags(write=False)
        object.__setattr__(self, "pixels", pixels)


@dataclass(frozen=True)
class MotionEstimate:
    """Motion inferred only from consecutive full-frame pixels."""
    frame_id: str
    previous_frame_id: str | None
    changed_fraction: float
    centroid_px: tuple[float, float] | None
    displacement_px: tuple[float, float] | None
    velocity_px_per_s: tuple[float, float] | None
    trajectory_px: tuple[tuple[float, float], ...]
    confidence: float
    source_frame_ids: tuple[str, ...]
    status: TrackingStatus


@dataclass(frozen=True)
class ActionLifecycle:
    action_id: str
    requested_action: str
    started_mono_ns: int
    last_observed_mono_ns: int
    changed_mono_ns: int | None
    released_mono_ns: int | None
    status: ActionStatus
    input_event_refs: tuple[str, ...]
    decision_reason: str

    def observe(self, mono_ns: int) -> "ActionLifecycle":
        if mono_ns < self.last_observed_mono_ns:
            raise ValueError("action observation time regressed")
        return replace(self, last_observed_mono_ns=mono_ns, status=ActionStatus.HELD if self.status is ActionStatus.PENDING else self.status)

    def change(self, action: str, mono_ns: int, reason: str) -> "ActionLifecycle":
        if not action or mono_ns < self.last_observed_mono_ns:
            raise ValueError("invalid action change")
        return replace(self, requested_action=action, last_observed_mono_ns=mono_ns,
                       changed_mono_ns=mono_ns, status=ActionStatus.CHANGED, decision_reason=reason)

    def release(self, mono_ns: int) -> "ActionLifecycle":
        if mono_ns < self.last_observed_mono_ns:
            raise ValueError("action release time regressed")
        return replace(self, last_observed_mono_ns=mono_ns, released_mono_ns=mono_ns, status=ActionStatus.RELEASED)
