# -*- coding: utf-8 -*-
"""Where to look when something surprises you.

B2 measures *how* unexpected a cycle was and names the dimension responsible
(``NoveltySignal.driver``). This module answers the next question: *where in the
picture is that?* -- so attention can be directed instead of sprayed.

The design follows the only reference that matters here, which is how a person
actually reacts when startled. There are three reactions, and which one happens
depends on whether the surprise has a location:

1. **Something moved in your peripheral vision.** You know roughly where. Your
   eyes go straight there. -> DIRECTED. This is the ``sig_NN`` case (the 8x8
   scene-signature grid is spatial) and the ``obj_K_*`` case (a specific object
   slot).

2. **The room went dark, or something just feels wrong.** There is no location
   to look at, and a person does not stare at one arbitrary point -- they scan,
   and they look at the most prominent things first. -> SCAN. This is every
   whole-frame aggregate dimension: ``luma_mean``, ``luma_std``, ``roi_count``,
   the ``gabor_*`` energy statistics, and ``ori_N`` (an area-weighted sum over
   all objects, so it belongs to no single place). Inventing a fixation point
   for these would be fabrication.

3. **You just walked into an unfamiliar room.** For the first few seconds you do
   not dart your eyes at every fluctuation, because you have no idea yet what
   counts as normal. -> NOTHING. This is BASELINE, and it is also NORMAL: when
   nothing is surprising, a person does not scrutinise, and neither should the
   subject. Not looking is the honest and the cheap answer.

Peripheral localisation is coarse, which is why a directed fixation is a
*padded region* rather than a point -- ``FovealInspector.fixate_at`` already
expands a small box toward the fixation size, matching the way a saccade lands
on an area and then resolves it.

Two correctness details that are easy to get wrong and are pinned by tests:

* ``sig_NN`` is row-major (``bins.reshape(-1)`` over an 8x8 array), so
  row = NN // 8 and column = NN % 8. Getting this backwards sends attention to
  the wrong place.
* ``obj_K_*`` refers to the K-th object in the encoder's ranking, which is
  ``sorted(objects, key=(-area_ratio, object_id))``. This module must apply the
  *same* key, or slot 0 here is a different object than slot 0 in the
  observation vector.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from xiaomeng.learning.novelty import NoveltyLevel, NoveltySignal
from xiaomeng.modalities.vision.learner import FrameObjects

__all__ = [
    "AttentionMode",
    "AttentionDirective",
    "AttentionRouter",
]

# The scene signature is an 8x8 grid flattened row-major.
_SIGNATURE_GRID = 8

# Dimensions that describe the whole frame and therefore have no location.
_GLOBAL_DIMENSIONS = frozenset({
    "luma_mean", "luma_std", "roi_count",
    "gabor_mean_energy_log", "gabor_max_energy_log",
    "gabor_energy_p90_log", "corner_count",
})

_SIG_PATTERN = re.compile(r"^sig_(\d{2})$")
_OBJECT_PATTERN = re.compile(r"^obj_(\d+)_")
_ORIENTATION_PATTERN = re.compile(r"^ori_(\d+)$")


class AttentionMode(str, Enum):
    """How attention should be spent, mirroring the three human reactions."""

    NOTHING = "NOTHING"      # nothing surprising, or cannot judge yet
    DIRECTED = "DIRECTED"    # the surprise has a location: look there
    SCAN = "SCAN"            # the surprise has no location: survey and scan


@dataclass(frozen=True)
class AttentionDirective:
    """One attention decision. Immutable, serializable, fully explained.

    ``boxes`` is non-empty only for DIRECTED and SCAN. Each box is native pixel
    coordinates ``(x0, y0, x1, y1)`` ready for ``FovealInspector.fixate_at``.
    """

    mode: AttentionMode
    boxes: Tuple[Tuple[int, int, int, int], ...]
    driver: Optional[str]
    novelty_level: NoveltyLevel
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.mode, AttentionMode):
            raise ValueError("mode must be an AttentionMode")
        boxes = tuple(tuple(int(v) for v in box) for box in self.boxes)
        for box in boxes:
            if len(box) != 4:
                raise ValueError("each box must be (x0, y0, x1, y1)")
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"box is empty or inverted: {box}")
        object.__setattr__(self, "boxes", boxes)
        if self.mode is AttentionMode.NOTHING and boxes:
            raise ValueError("NOTHING mode must not carry fixation boxes")
        if self.mode is not AttentionMode.NOTHING and not boxes:
            raise ValueError(f"{self.mode.value} mode requires at least one box")
        if not str(self.reason).strip():
            raise ValueError("reason must be a non-empty string")

    @property
    def should_look(self) -> bool:
        """True when the subject should spend a native-resolution fixation."""
        return self.mode is not AttentionMode.NOTHING

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "boxes": [list(box) for box in self.boxes],
            "driver": self.driver,
            "novelty_level": self.novelty_level.value,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AttentionDirective":
        keys = {"mode", "boxes", "driver", "novelty_level", "reason"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise ValueError("attention directive fields are invalid")
        return cls(
            mode=AttentionMode(str(value["mode"])),
            boxes=tuple(tuple(b) for b in value["boxes"]),
            driver=None if value["driver"] is None else str(value["driver"]),
            novelty_level=NoveltyLevel(str(value["novelty_level"])),
            reason=str(value["reason"]),
        )


class AttentionRouter:
    """Maps a novelty signal plus a survey into where to look.

    Stateless: the directive is a pure function of (novelty, survey, frame
    shape), so identical inputs always give identical outputs.
    """

    def __init__(self, *, signature_grid: int = _SIGNATURE_GRID) -> None:
        if signature_grid < 1:
            raise ValueError("signature_grid must be positive")
        self.signature_grid = int(signature_grid)

    def route(
        self,
        novelty: NoveltySignal,
        survey: FrameObjects,
        *,
        frame_height: int,
        frame_width: int,
        survey_side: int = 320,
        max_boxes: int = 3,
    ) -> AttentionDirective:
        """Decide where -- or whether -- to look this cycle.

        Args:
            novelty: the B2 assessment for this cycle.
            survey: the low-resolution whole-frame pass already computed by the
                observation encoder. Reused, never recomputed.
            frame_height: native frame height in pixels.
            frame_width: native frame width in pixels.
            survey_side: the resolution the survey was taken at. Object boxes
                live in that analysed plane, so mapping them back to native
                pixels requires the real value -- assuming a default here would
                silently send attention to the wrong place whenever the caller
                surveyed at another cap.
            max_boxes: hard cap on boxes for a SCAN. DIRECTED yields at most one
                box because one surprise has one location.

        Returns:
            An :class:`AttentionDirective`. NOTHING when there is no reason to
            look; that is the common case and it costs nothing.
        """
        if not isinstance(novelty, NoveltySignal):
            raise TypeError("route requires a NoveltySignal")
        if frame_height < 1 or frame_width < 1:
            raise ValueError("frame dimensions must be positive")
        if survey_side < 16:
            raise ValueError("survey_side must be at least 16 pixels")
        if max_boxes < 1:
            raise ValueError("max_boxes must be at least 1")

        # Reaction 3: cannot judge yet, or nothing surprising. A person does not
        # scrutinise a normal scene and does not dart at noise while still
        # learning what normal means.
        if novelty.level in (NoveltyLevel.BASELINE, NoveltyLevel.NORMAL):
            return AttentionDirective(
                mode=AttentionMode.NOTHING,
                boxes=(),
                driver=novelty.driver,
                novelty_level=novelty.level,
                reason=(f"novelty {novelty.level.value}: nothing to look at"),
            )

        driver = novelty.driver
        scan = lambda reason: self._scan(          # noqa: E731 - local helper
            survey, frame_height, frame_width, max_boxes,
            driver, novelty.level, reason, survey_side)

        if driver is None:
            # Surprising but no dimension was named; nothing to localise.
            return scan("surprising but no driver dimension was named")

        # Reaction 1a: a scene-signature cell moved. That cell IS a location.
        matched = _SIG_PATTERN.match(driver)
        if matched:
            index = int(matched.group(1))
            box = self._signature_cell_box(index, frame_height, frame_width)
            if box is not None:
                return AttentionDirective(
                    mode=AttentionMode.DIRECTED, boxes=(box,), driver=driver,
                    novelty_level=novelty.level,
                    reason=(f"signature cell {index} deviated; looking at that "
                            f"region natively"),
                )
            return scan(f"signature cell {index} is outside the frame grid")

        # Reaction 1b: a specific object slot deviated. Look at that object.
        matched = _OBJECT_PATTERN.match(driver)
        if matched:
            slot = int(matched.group(1))
            box = self._object_slot_box(
                survey, slot, frame_height, frame_width, survey_side)
            if box is not None:
                return AttentionDirective(
                    mode=AttentionMode.DIRECTED, boxes=(box,), driver=driver,
                    novelty_level=novelty.level,
                    reason=(f"object slot {slot} deviated; looking at that "
                            f"object natively"),
                )
            return scan(f"object slot {slot} is absent from this survey")

        # Reaction 2: whole-frame aggregate (luma, gabor stats, roi_count,
        # orientation). No location exists, so scan the prominent structure.
        if (driver in _GLOBAL_DIMENSIONS
                or _ORIENTATION_PATTERN.match(driver)):
            return scan(f"{driver} is a whole-frame measure with no location; "
                        f"scanning prominent structure")

        # An unknown dimension is not silently treated as global. Say so.
        return scan(f"driver {driver} is not a recognised dimension; scanning "
                    f"rather than guessing a location")

    # -- box construction -------------------------------------------------
    def _signature_cell_box(
        self, index: int, height: int, width: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Native box for one cell of the row-major signature grid.

        The signature divides the *analysed* plane into grid x grid, and the
        analysis plane is a proportional downsample of the frame, so cell
        (row, col) covers the same fraction of the native frame. Computing
        directly from native fractions avoids double rounding.
        """
        cells = self.signature_grid * self.signature_grid
        if not 0 <= index < cells:
            return None
        row, col = divmod(index, self.signature_grid)
        x0 = int(col * width / self.signature_grid)
        y0 = int(row * height / self.signature_grid)
        x1 = int((col + 1) * width / self.signature_grid)
        y1 = int((row + 1) * height / self.signature_grid)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def _object_slot_box(
        self, survey: FrameObjects, slot: int, height: int, width: int,
        survey_side: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Native box for the object the encoder placed in ``slot``.

        The encoder ranks by ``(-area_ratio, object_id)``. This must use the
        identical key, otherwise slot 0 here names a different object than
        slot 0 in the observation vector and attention lands on the wrong thing.

        The stored bbox is in analysed-plane pixels; it is mapped to native
        using the exact integer ratios the downsampler used.
        """
        ranked = sorted(
            survey.objects,
            key=lambda item: (-float(item.area_ratio), int(item.object_id)))
        if not 0 <= slot < len(ranked):
            return None
        candidate = ranked[slot]

        # Recover the analysed plane size the way learner._resize computes it:
        # nh = int(h * scale), nw = int(w * scale) with scale = min(1, side/max).
        # The inverse ratio must use those truncated integers, not 1/scale.
        scale = min(1.0, survey_side / max(height, width))
        analysed_h = max(1, int(height * scale))
        analysed_w = max(1, int(width * scale))
        ratio_y = height / analysed_h
        ratio_x = width / analysed_w

        x0, y0, x1, y1 = candidate.bbox
        box = (
            int(round(float(x0) * ratio_x)), int(round(float(y0) * ratio_y)),
            int(round(float(x1) * ratio_x)), int(round(float(y1) * ratio_y)),
        )
        x0 = max(0, min(box[0], width - 1))
        y0 = max(0, min(box[1], height - 1))
        x1 = max(x0 + 1, min(box[2], width))
        y1 = max(y0 + 1, min(box[3], height))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def _scan(
        self,
        survey: FrameObjects,
        height: int,
        width: int,
        max_boxes: int,
        driver: Optional[str],
        level: NoveltyLevel,
        reason: str,
        survey_side: int,
    ) -> AttentionDirective:
        """Scan the most prominent structure; degrade to the frame centre.

        A person who senses something wrong but cannot place it looks at the
        biggest, most prominent things first. When the survey found nothing at
        all there is still a sensible default: the centre of the field, which is
        where a fixation naturally rests.
        """
        boxes: List[Tuple[int, int, int, int]] = []
        for slot in range(min(max_boxes, max(len(survey.objects), 0))):
            box = self._object_slot_box(
                survey, slot, height, width, survey_side)
            if box is not None:
                boxes.append(box)
        if not boxes:
            quarter_w, quarter_h = max(1, width // 4), max(1, height // 4)
            boxes = [(quarter_w, quarter_h,
                      min(width, quarter_w * 3), min(height, quarter_h * 3))]
        return AttentionDirective(
            mode=AttentionMode.SCAN,
            boxes=tuple(boxes[:max_boxes]),
            driver=driver,
            novelty_level=level,
            reason=reason,
        )
