"""Generic full-frame motion estimation; no game object/color assumptions."""
from __future__ import annotations

from collections import deque
from threading import Lock

import numpy as np

try:  # OpenCV keeps the hot pixel operation in native code and releases GIL.
    import cv2
except Exception:  # pragma: no cover - optional acceleration boundary
    cv2 = None

from .continuous_contracts import FrameSample, MotionEstimate, TrackingStatus


class GenericMotionTracker:
    """Estimates scene motion from full-frame differences and short trajectories.

    ``estimate`` is callable from more than one thread on the same instance: the
    production runtime polls one visual organ from both the observation loop and
    the transition worker, and an organ may estimate on its caller's thread.
    ``_history`` is therefore only ever read or written under
    ``_history_lock``, and every caller receives an immutable snapshot instead
    of iterating the live deque.  The estimate math itself is unchanged and
    runs outside the lock.
    """

    def __init__(self, history: int = 8, diff_threshold: float = 0.01) -> None:
        self._history: deque[tuple[FrameSample, tuple[float, float] | None]] = deque(maxlen=max(3, history))
        # The lock covers deque bookkeeping only: an O(1) peek/append plus the
        # O(maxlen) snapshot copy.  No pixel work happens under it, so a second
        # observer never waits for another thread's frame math.
        self._history_lock = Lock()
        self.diff_threshold = float(diff_threshold)

    def _previous_entry(self) -> tuple[FrameSample, tuple[float, float] | None] | None:
        """Last committed sample, read as one atomic step."""
        with self._history_lock:
            return self._history[-1] if self._history else None

    def _commit(
        self,
        sample: FrameSample,
        centroid: tuple[float, float] | None,
        *,
        reset: bool,
    ) -> tuple[tuple[FrameSample, tuple[float, float] | None], ...]:
        """Append this sample and return the post-append immutable snapshot.

        ``reset`` (a different display/region or resolution) and the append share
        one critical section, so a reset can never interleave with another
        thread's append.  The returned tuple is an owned snapshot: iterating it
        cannot observe a concurrent mutation.
        """
        with self._history_lock:
            if reset:
                self._history.clear()
            self._history.append((sample, centroid))
            return tuple(self._history)

    def estimate(self, sample: FrameSample) -> MotionEstimate:
        previous = self._previous_entry()
        centroid = None
        changed_fraction = 0.0
        displacement = velocity = None
        status = TrackingStatus.PARTIAL
        source_ids = (sample.frame_id,)
        if previous:
            prior_sample, prior_centroid = previous
            if prior_sample.space_id != sample.space_id or prior_sample.pixels.shape != sample.pixels.shape:
                status = TrackingStatus.INCONCLUSIVE
            else:
                current_rgb = sample.pixels[:, :, :3]
                previous_rgb = prior_sample.pixels[:, :, :3]
                if cv2 is not None:
                    # ``absdiff`` is equivalent to the previous int16
                    # subtraction for uint8 pixels, but avoids allocating a
                    # full-frame temporary with twice the element width.
                    diff = cv2.absdiff(current_rgb, previous_rgb)
                    mask = np.any(diff > 8, axis=2).astype(np.uint8, copy=False)
                else:
                    diff = np.abs(
                        current_rgb.astype(np.int16) - previous_rgb.astype(np.int16)
                    )
                    mask = np.max(diff, axis=2) > 8
                if cv2 is not None:
                    # Keep counting and first moments in native code.  The
                    # previous ``nonzero`` path allocated one coordinate
                    # array per changed pixel, which became a measurable
                    # training-time cost under frequent motion.
                    changed_count = int(cv2.countNonZero(mask))
                    changed_fraction = changed_count / float(mask.size)
                    if changed_count:
                        moments = cv2.moments(mask, binaryImage=True)
                        centroid = (
                            float(moments["m10"] / changed_count),
                            float(moments["m01"] / changed_count),
                        )
                else:
                    changed_fraction = float(mask.mean())
                    ys, xs = np.nonzero(mask)
                    if len(xs):
                        centroid = (float(xs.mean()), float(ys.mean()))
                dt = (sample.mono_ns - prior_sample.mono_ns) / 1_000_000_000.0
                if dt > 0 and prior_centroid is not None and centroid is not None:
                    displacement = (centroid[0] - prior_centroid[0], centroid[1] - prior_centroid[1])
                    velocity = (displacement[0] / dt, displacement[1] / dt)
                    status = TrackingStatus.TRACKED if changed_fraction >= self.diff_threshold else TrackingStatus.PARTIAL
                    source_ids = (prior_sample.frame_id, sample.frame_id)
                elif changed_fraction >= self.diff_threshold:
                    status = TrackingStatus.PARTIAL
                else:
                    status = TrackingStatus.TRACKED
        reset = previous is not None and status is TrackingStatus.INCONCLUSIVE
        if reset:
            # A different display/region or resolution has no shared pixel
            # coordinate system. Start fresh instead of joining trajectories.
            centroid = None
        # Commit and snapshot in one step, then iterate the owned snapshot:
        # the live deque is never traversed while another thread can append.
        snapshot = self._commit(sample, centroid, reset=reset)
        trajectory = tuple(point for _, point in snapshot if point is not None)
        confidence = 0.0 if status is TrackingStatus.INCONCLUSIVE else min(1.0, 0.25 + changed_fraction * 4.0)
        return MotionEstimate(sample.frame_id, previous[0].frame_id if previous else None,
                              changed_fraction, centroid, displacement, velocity,
                              trajectory, confidence, source_ids, status)


# Explicit compatibility name for the Snake adapter, while implementation stays generic.
SnakeMotionTracker = GenericMotionTracker
