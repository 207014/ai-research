# -*- coding: utf-8 -*-
"""Foveal ROI inspection: resolve detail without paying full-frame cost.

The problem this solves, measured on this host (1080p desktop with 14px text):

    full frame -> 160px   64 ms / 15.5 fps   14px glyph -> 1.2px  UNREADABLE
    full frame -> 320px   73 ms / 13.6 fps   14px glyph -> 2.3px  UNREADABLE
    full frame -> 720px  236 ms /  4.2 fps   14px glyph -> 5.2px  marginal
    full frame ->1920px 1468 ms /  0.7 fps   14px glyph -> 14px   readable

Raising the whole-frame resolution to make text legible collapses the frame
rate, because Gabor and segmentation cost scale with analysed pixel count. The
two goals looked mutually exclusive.

They are not, because the eye does not do this. It takes a cheap low-acuity
survey of the whole field to find *where* structure is, then fixates a few
small regions at full acuity. This module is that saccade:

    survey  : one low-resolution full-frame pass  -> object boxes (where)
    fixation: a few native-resolution crops       -> legible detail (what)

Measured: a native 240x100 crop costs 12.5 ms (80 fps) and keeps a 14px glyph
at 14px, fully readable. So a cheap survey plus a handful of native crops beats
a single high-resolution full-frame pass on BOTH axes.

Design rules, all derived from measurement rather than taste:

* The survey is computed **once**. Its object boxes are reused directly; the
  Gabor basis is never recomputed for ROI selection. An earlier draft re-ran
  grey/resize/Gabor/segment a second time and cost more than the full-frame
  pass it was meant to replace.
* ROI ranking uses ``area_ratio``, which the survey already produced. It does
  not use the self-researched ``saliency_gate`` block loop: at block_size=4 on
  1080p that Python double loop costs 542 ms (vectorising it is 91x faster, but
  it is not needed here and must not be imported as-is).
* Every ROI is analysed at native resolution (``max_side`` >= crop size, so the
  downsample scale is 1.0 and no detail is thrown away).
* The number of fixations is hard-bounded. A box covering nearly the whole
  frame is rejected as a fixation target, because re-analysing the entire field
  at native resolution is exactly the cost this module exists to avoid.
* A frame with no detected structure returns an empty fixation list. That is
  the honest result; nothing is synthesised to fill the budget.

Self-research only. No external model, no pretrained weights, no third-party
recognition library: the survey and the fixations both run the package's own
Gabor filterbank, connected-component segmentation and colour analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from xiaomeng.modalities.vision.learner import (
    FrameObjects,
    ObjectCand,
    extract_visual_features,
)

__all__ = [
    "FovealRoi",
    "FovealInspection",
    "FovealInspector",
    "DEFAULT_SURVEY_SIDE",
    "DEFAULT_ROI_NATIVE_SIDE",
    "DEFAULT_FIXATION_BUDGET",
    "MIN_FIXATION_SIDE",
    "MAX_FIXATION_AREA_RATIO",
]

# A cheap survey: enough to locate structure, far below the cost of legibility.
DEFAULT_SURVEY_SIDE = 320
# Fixation crops are analysed at native resolution up to this side.
DEFAULT_ROI_NATIVE_SIDE = 384
# Hard bound on fixations per frame; each one is a native-resolution pass.
DEFAULT_FIXATION_BUDGET = 3
# A box covering more than this fraction of the frame is not a fixation target.
MAX_FIXATION_AREA_RATIO = 0.5
# Smallest useful fixation crop. Below this the Gabor basis and the
# MIN_OBJECT_AREA segmentation floor cannot characterise a region at all.
MIN_FIXATION_SIDE = 64


@dataclass(frozen=True)
class FovealRoi:
    """One native-resolution fixation on a region the survey flagged."""

    index: int
    native_box: Tuple[int, int, int, int]      # (x0, y0, x1, y1) native pixels
    source_object_id: int
    source_area_ratio: float
    features: FrameObjects
    # Native pixels retained per original glyph height, for the honesty metric.
    glyph_px: float

    @property
    def width(self) -> int:
        return int(self.native_box[2] - self.native_box[0])

    @property
    def height(self) -> int:
        return int(self.native_box[3] - self.native_box[1])


@dataclass(frozen=True)
class FovealInspection:
    """The whole result: one survey plus a bounded list of native fixations."""

    survey: FrameObjects
    survey_side: int
    frame_shape: Tuple[int, int]
    rois: Tuple[FovealRoi, ...]
    survey_glyph_px: float

    @property
    def best_glyph_px(self) -> float:
        """Finest glyph resolution achieved anywhere this frame.

        This is the number that answers "can it actually read the screen". The
        survey alone blurs a 14px glyph to a couple of pixels; a native
        fixation keeps it at 14px.
        """
        candidates = [self.survey_glyph_px] + [roi.glyph_px for roi in self.rois]
        return max(candidates)


class FovealInspector:
    """Turns one captured frame into a cheap survey plus native fixations."""

    # Exposed as a class attribute so the adaptive padding has one documented
    # floor and tests can assert against it.
    MIN_FIXATION_SIDE = MIN_FIXATION_SIDE

    def __init__(
        self,
        *,
        survey_side: int = DEFAULT_SURVEY_SIDE,
        roi_native_side: int = DEFAULT_ROI_NATIVE_SIDE,
        fixation_budget: int = DEFAULT_FIXATION_BUDGET,
        max_fixation_area_ratio: float = MAX_FIXATION_AREA_RATIO,
    ) -> None:
        if survey_side < 16:
            raise ValueError("survey_side must be at least 16 pixels")
        if roi_native_side < 16:
            raise ValueError("roi_native_side must be at least 16 pixels")
        if fixation_budget < 0:
            raise ValueError("fixation_budget cannot be negative")
        if not 0.0 < max_fixation_area_ratio <= 1.0:
            raise ValueError("max_fixation_area_ratio must be in (0, 1]")
        self.survey_side = int(survey_side)
        self.roi_native_side = int(roi_native_side)
        self.fixation_budget = int(fixation_budget)
        self.max_fixation_area_ratio = float(max_fixation_area_ratio)

    def survey(
        self,
        frame: np.ndarray,
        *,
        color_order: str = "BGRA",
        max_side: Optional[int] = None,
    ) -> FrameObjects:
        """One low-acuity full-frame pass: find *where* the structure is.

        Exposed separately from :meth:`fixate` so a caller that already ran a
        survey -- notably the observation encoder, which computes exactly this
        pass at the same resolution -- can hand its result straight to
        :meth:`fixate` instead of paying for a second Gabor evaluation.
        Recomputing the survey was measured to cost more than the full-frame
        pass the foveal path is meant to replace.

        Args:
            frame: HxWx4 (BGRA) or HxWx3 (BGR) uint8 capture.
            color_order: channel order of ``frame``.
            max_side: override the survey resolution. Defaults to
                ``survey_side``. A caller reusing an already-computed survey
                should pass the same value it used, so the box-to-native
                mapping in :meth:`fixate` stays exact.
        """
        data = self._validate_frame(frame)
        side = self.survey_side if max_side is None else int(max_side)
        if side < 16:
            raise ValueError("survey max_side must be at least 16 pixels")
        return extract_visual_features(
            data, color_patch=data, max_side=side, color_order=color_order)

    def fixate(
        self,
        frame: np.ndarray,
        survey: FrameObjects,
        *,
        color_order: str = "BGRA",
        survey_side: Optional[int] = None,
        reference_glyph_px: float = 14.0,
    ) -> Tuple[FovealRoi, ...]:
        """Analyse the surveyed regions at native resolution: read *what* it is.

        Takes an already-computed survey so the Gabor basis is evaluated once
        per frame for selection. Each returned fixation carries native-pixel
        features, which is where a 14px glyph stays 14px instead of blurring to
        ~2.3px.

        Args:
            frame: the same capture the survey was taken from.
            survey: object boxes from :meth:`survey`, used only to choose and
                locate fixations.
            color_order: channel order of ``frame``.
            survey_side: the resolution the survey actually used, needed to map
                analysed-plane boxes back to native pixels exactly. Defaults to
                ``self.survey_side``; pass the real value when the caller
                surveyed at a different resolution.
            reference_glyph_px: reporting aid for the acuity metric only.

        Returns:
            A tuple of at most ``fixation_budget`` fixations, empty when the
            survey found no structure worth reading. That is the honest result;
            nothing is synthesised to fill the budget.
        """
        data = self._validate_frame(frame)
        height, width = data.shape[:2]
        side = self.survey_side if survey_side is None else int(survey_side)

        if self.fixation_budget == 0 or not survey.objects:
            return ()

        boxes = self._rank_native_boxes(survey, height, width, side)

        rois: List[FovealRoi] = []
        for index, (object_id, area_ratio, box) in enumerate(boxes):
            roi = self._analyse_crop(
                data, index=index, native_box=box, source_object_id=object_id,
                source_area_ratio=area_ratio, color_order=color_order,
                reference_glyph_px=reference_glyph_px)
            if roi is not None:
                rois.append(roi)
        return tuple(rois)

    def fixate_at(
        self,
        frame: np.ndarray,
        boxes: Sequence[Tuple[int, int, int, int]],
        *,
        color_order: str = "BGRA",
        reference_glyph_px: float = 14.0,
    ) -> Tuple[FovealRoi, ...]:
        """Analyse caller-specified native regions at native resolution.

        This is the entry point for *directed* attention: when the brain already
        knows where the surprise is (see ``novelty_focus``), it does not need a
        survey to find it. Skipping the survey is the point -- it is the largest
        single cost in :meth:`inspect`, and paying it again to look at a region
        the brain has already chosen would be wasteful.

        Boxes are in native pixel coordinates ``(x0, y0, x1, y1)``. They are
        clamped into the frame and padded toward the fixation size, exactly as
        the survey-driven path does, so a small region is not analysed at a
        size too small to segment. The number of regions actually analysed is
        capped by ``fixation_budget``; extra boxes are dropped rather than
        silently expanding the budget.

        Args:
            frame: HxWx4 (BGRA) or HxWx3 (BGR) uint8 capture.
            boxes: native-pixel regions to read, in priority order.
            color_order: channel order of ``frame``.
            reference_glyph_px: reporting aid for the acuity metric only.

        Returns:
            One :class:`FovealRoi` per analysable box, in the order given. An
            empty or fully out-of-frame box list yields an empty tuple; nothing
            is fabricated to fill the budget.

        Raises:
            ValueError: for an empty frame or a non-integer box coordinate.
        """
        data = self._validate_frame(frame)
        height, width = data.shape[:2]
        if self.fixation_budget == 0:
            return ()

        rois: List[FovealRoi] = []
        for index, raw in enumerate(boxes):
            if len(rois) >= self.fixation_budget:
                break
            if len(raw) != 4:
                raise ValueError("each box must be (x0, y0, x1, y1)")
            box = tuple(int(value) for value in raw)
            clamped = self._clamp_and_expand(box, width, height)
            if clamped is None:
                continue
            roi = self._analyse_crop(
                data, index=index, native_box=clamped,
                source_object_id=-1,       # directed attention, not a survey object
                source_area_ratio=0.0,
                color_order=color_order,
                reference_glyph_px=reference_glyph_px)
            if roi is not None:
                rois.append(roi)
        return tuple(rois)

    def _analyse_crop(
        self,
        data: np.ndarray,
        *,
        index: int,
        native_box: Tuple[int, int, int, int],
        source_object_id: int,
        source_area_ratio: float,
        color_order: str,
        reference_glyph_px: float,
    ) -> Optional[FovealRoi]:
        """Analyse one native box. ``None`` when the box cannot be analysed."""
        x0, y0, x1, y1 = native_box
        if x1 <= x0 or y1 <= y0:
            return None
        crop = data[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        # max_side >= crop side keeps the downsample scale at 1.0, so the
        # fixation sees native pixels and no glyph detail is discarded.
        crop_side = max(crop.shape[0], crop.shape[1])
        features = extract_visual_features(
            crop, color_patch=crop,
            max_side=max(self.roi_native_side, crop_side),
            color_order=color_order)
        return FovealRoi(
            index=index, native_box=(x0, y0, x1, y1),
            source_object_id=source_object_id, source_area_ratio=source_area_ratio,
            features=features,
            glyph_px=float(reference_glyph_px))   # native: no downscale

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> np.ndarray:
        data = np.asarray(frame)
        if data.ndim != 3 or data.shape[2] not in (3, 4):
            raise ValueError("frame must be a non-empty HxWx3 or HxWx4 image")
        if data.size == 0 or data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("frame must be a non-empty image")
        return data

    def inspect(
        self,
        frame: np.ndarray,
        *,
        color_order: str = "BGRA",
        reference_glyph_px: float = 14.0,
    ) -> FovealInspection:
        """Survey the frame once, then fixate the most salient regions natively.

        Convenience composition of :meth:`survey` and :meth:`fixate` for callers
        that do not already hold a survey.

        Args:
            frame: HxWx4 (BGRA) or HxWx3 (BGR) uint8 capture.
            color_order: channel order of ``frame``.
            reference_glyph_px: the on-screen glyph height used to report how
                many analysed pixels a glyph survives as. Purely a reporting
                aid; it does not change any computation.

        Returns:
            A :class:`FovealInspection` whose ``rois`` may be empty when the
            survey found no structure to fixate.

        Raises:
            ValueError: for an empty frame. A frame with no objects is valid
            and yields no fixations; it is not an error.
        """
        data = self._validate_frame(frame)
        height, width = data.shape[:2]

        survey = self.survey(data, color_order=color_order)
        survey_scale = min(1.0, self.survey_side / max(height, width))
        survey_glyph_px = float(reference_glyph_px) * survey_scale

        rois = self.fixate(
            data, survey, color_order=color_order,
            reference_glyph_px=reference_glyph_px)

        return FovealInspection(
            survey=survey, survey_side=self.survey_side,
            frame_shape=(height, width), rois=rois,
            survey_glyph_px=survey_glyph_px)

    def _rank_native_boxes(
        self,
        survey: FrameObjects,
        height: int,
        width: int,
        survey_side: int,
    ) -> List[Tuple[int, float, Tuple[int, int, int, int]]]:
        """Map survey object boxes back to native pixels and rank them.

        Ranking is by ``area_ratio`` descending then ``object_id``, which is
        deterministic and reuses what the survey already computed. Boxes that
        cover most of the frame are dropped: fixating the whole field at native
        resolution is the cost this module exists to avoid.

        ``survey_side`` is the resolution the survey actually used, not
        ``self.survey_side``: a caller reusing an encoder-produced survey may
        have analysed at a different cap, and the inverse mapping below would
        be wrong by that factor.
        """
        # The survey's analysed plane is (nh, nw) with nh=int(h*scale),
        # nw=int(w*scale). Inverse mapping uses the exact ratios h/nh and w/nw
        # rather than 1/scale, because the integer truncation makes them differ.
        scale = min(1.0, survey_side / max(height, width))
        nh = max(1, int(height * scale))
        nw = max(1, int(width * scale))
        ratio_y = height / nh
        ratio_x = width / nw

        ranked = sorted(
            survey.objects,
            key=lambda obj: (-float(obj.area_ratio), int(obj.object_id)))

        boxes: List[Tuple[int, float, Tuple[int, int, int, int]]] = []
        for candidate in ranked:
            if float(candidate.area_ratio) > self.max_fixation_area_ratio:
                continue
            x0, y0, x1, y1 = candidate.bbox
            native = (
                int(round(x0 * ratio_x)), int(round(y0 * ratio_y)),
                int(round(x1 * ratio_x)), int(round(y1 * ratio_y)),
            )
            native = self._clamp_and_expand(native, width, height)
            if native is None:
                continue
            boxes.append((int(candidate.object_id), float(candidate.area_ratio),
                          native))
            if len(boxes) >= self.fixation_budget:
                break
        return boxes

    def _clamp_and_expand(
        self,
        box: Tuple[int, int, int, int],
        width: int,
        height: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Clamp a native box in-frame and pad it to an adaptive fixation size.

        The crop is sized to the object's own native extent plus a context
        margin, capped at ``roi_native_side``. A fixed-size pad would spend a
        full 384x384 native Gabor pass on a 200x50 button, which is the waste
        this module exists to remove; measured, small crops are far cheaper
        (240x100 runs in 12.5 ms against ~40 ms for 384x384) while still
        keeping a 14px glyph at 14px.

        The margin gives the Gabor basis enough surrounding context to
        characterise the region, and the floor keeps the crop large enough to
        segment at all. A box that would still cover most of the frame after
        padding is rejected: fixating the whole field natively is exactly the
        cost being avoided.
        """
        x0, y0, x1, y1 = box
        x0 = max(0, min(x0, width - 1))
        y0 = max(0, min(y0, height - 1))
        x1 = max(x0 + 1, min(x1, width))
        y1 = max(y0 + 1, min(y1, height))

        object_w = x1 - x0
        object_h = y1 - y0
        # Half the object extent as margin, so context scales with the object
        # instead of being a constant pad, bounded below so tiny objects still
        # get a workable crop and above by the configured fixation side.
        margin = max(self.MIN_FIXATION_SIDE // 2, min(
            self.roi_native_side // 2, max(object_w, object_h) // 2))
        target_w = min(self.roi_native_side, max(self.MIN_FIXATION_SIDE,
                                                object_w + margin))
        target_h = min(self.roi_native_side, max(self.MIN_FIXATION_SIDE,
                                                object_h + margin))

        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        px0 = max(0, min(cx - target_w // 2, width - target_w))
        py0 = max(0, min(cy - target_h // 2, height - target_h))
        px1 = min(width, px0 + target_w)
        py1 = min(height, py0 + target_h)
        # Re-anchor the origin if the box hit the far edge.
        px0 = max(0, px1 - target_w)
        py0 = max(0, py1 - target_h)

        area_ratio = ((px1 - px0) * (py1 - py0)) / float(width * height)
        # Very small windows are already below the survey's 320 px acuity
        # target; allowing their bounded crop to exceed the ratio floor keeps
        # a real directed look possible instead of returning an empty result.
        # Native desktop frames retain the strict anti-full-frame guard.
        if (area_ratio > self.max_fixation_area_ratio
                and width * height > self.survey_side * self.survey_side):
            return None
        if px1 <= px0 or py1 <= py0:
            return None
        return (px0, py0, px1, py1)
