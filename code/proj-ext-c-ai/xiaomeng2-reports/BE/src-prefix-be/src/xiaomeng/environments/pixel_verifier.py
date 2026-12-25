"""Strict pixel evidence verification for screen teaching actions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .screen_contracts import FramePacket


@dataclass(frozen=True)
class PixelVerification:
    before_ref: str
    after_ref: str
    changed_fraction: float
    changed_pixels: int
    verified: bool
    reason: str
    evidence_ref: str


class PixelVerifier:
    """Compare fresh same-format frames without cropping or implicit resizing.

    The "newer frame" guard is expressed in the transport's capture-arrival
    sequence when both packets carry one (see ``FrameSequence``): the clock
    reading cannot order two captures on a machine whose monotonic clock
    advances in ~16 ms steps, where a real consequence and its cause routinely
    share one reading.  Packets without a sequence keep the clock guard, and a
    pair where only one side carries a sequence is refused rather than mixed.
    """

    def __init__(self, min_changed_fraction: float = 0.001, channel_delta: int = 8):
        if not 0.0 <= min_changed_fraction <= 1.0:
            raise ValueError("min_changed_fraction must be within [0, 1]")
        if channel_delta < 0:
            raise ValueError("channel_delta must be non-negative")
        self.min_changed_fraction = min_changed_fraction
        self.channel_delta = channel_delta

    def verify(self, before: FramePacket, after: FramePacket) -> PixelVerification:
        before_sequence = getattr(before, "sequence", None)
        after_sequence = getattr(after, "sequence", None)
        if before_sequence is not None or after_sequence is not None:
            if before_sequence is None or after_sequence is None:
                return self._inconclusive(
                    before, after, "only one frame carries a capture sequence")
            if before_sequence.source != after_sequence.source:
                return self._inconclusive(
                    before, after, "frame capture sequences are not comparable")
            if after_sequence.value <= before_sequence.value:
                return self._inconclusive(
                    before, after,
                    "after frame is not a newer arrival in its capture stream")
        elif after.mono_ns <= before.mono_ns:
            return self._inconclusive(before, after, "after frame is not newer")
        if before.pixels.shape != after.pixels.shape:
            return self._inconclusive(before, after, "frame dimensions differ")
        delta = np.abs(after.pixels.astype(np.int16) - before.pixels.astype(np.int16))
        changed = np.any(delta > self.channel_delta, axis=2)
        changed_pixels = int(changed.sum())
        changed_fraction = changed_pixels / float(changed.size)
        verified = changed_fraction >= self.min_changed_fraction
        evidence = hashlib.sha256(changed.tobytes()).hexdigest()[:16]
        return PixelVerification(
            before_ref=before.evidence_ref,
            after_ref=after.evidence_ref,
            changed_fraction=changed_fraction,
            changed_pixels=changed_pixels,
            verified=verified,
            reason="pixel change observed" if verified else "insufficient pixel change",
            evidence_ref=f"pixel-diff:{before.frame_id}:{after.frame_id}:{evidence}",
        )

    @staticmethod
    def _inconclusive(before: FramePacket, after: FramePacket, reason: str) -> PixelVerification:
        return PixelVerification(
            before_ref=before.evidence_ref,
            after_ref=after.evidence_ref,
            changed_fraction=0.0,
            changed_pixels=0,
            verified=False,
            reason=reason,
            evidence_ref=f"pixel-diff-inconclusive:{before.frame_id}:{after.frame_id}",
        )
