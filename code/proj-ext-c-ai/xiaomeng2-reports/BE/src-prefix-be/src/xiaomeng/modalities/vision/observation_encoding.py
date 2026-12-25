# -*- coding: utf-8 -*-
"""Fixed-dimension visual observation encoding for the adaptive core.

Why this module exists
----------------------
``LifecycleCoordinator._observation_frame`` used to hand ``AdaptiveCore`` only
``luma_mean`` and ``luma_std``. The self-research vision pipeline in
``learner.py`` already extracts ~164 dimensions of object-level structure from
the same frame, so more than 98% of what the eye measured was thrown away
before it reached the brain. Two frames with identical global brightness but
completely different object content were indistinguishable to the subject.

This module is the optic nerve: it turns one captured frame into a
**fixed-dimension** vector of bounded finite floats.

Hard contract, derived from ``adaptive_core``
---------------------------------------------
1. ``ObservationFrame.values`` is ``Mapping[str, float]``; every value must be
   finite and ``abs(value) <= _MAX_ABS`` (1e6).
2. The dimension set must be **identical for every frame**. ``compute_error``
   aligns the union of predicted and observed dimensions; a dimension present
   in one frame and absent in another becomes a ``MISSING`` cell, which makes
   the whole error field ``UNRESOLVED`` and blocks prediction learning.
   Scenes without objects therefore zero-fill the object slots instead of
   dropping them.
3. ``luma_mean`` keeps its historical raw 0-255 scale because the P1 ledger and
   the audit bridge already consume it as a prediction input.

Unbounded measures are compressed with ``log1p`` rather than clipped, so the
transform stays monotone and no information is silently flattened.

The object-identity block (T12, appended 2026-09-09)
---------------------------------------------------
The 133 dimensions above are frozen: their definitions and their order are
never re-interpreted, because the P1 ledger already holds evidence against
them.  A fixed-width **object identity block** is therefore *appended* after
them, produced by the package's own colour-mode identity channel
(``object_identity.encode_object_identity``):

* width is fixed and independent of resolution and of the environment:
  ``IDENTITY_SLOTS`` slots x ``IDENTITY_SLOT_DIMENSIONS``;
* slot 0 is the most salient foreground object, the remaining slots follow by
  descending area; ``is_frame`` and ``is_surround`` regions never occupy a
  slot, because a window frame or the scene background does not move with the
  action under study;
* a scene with fewer objects than slots zero-fills the empty slots.  That is
  not synthetic evidence: a real object always has ``area_ratio > 0``, so an
  all-zero slot is unambiguously "no object", never "an object at the origin";
* if the identity channel is *unavailable* (import failure, encoder exception,
  wrong return type) the frame is refused with ``IdentityChannelError``
  instead of being silently zero-filled.  A degraded sense must report failure
  rather than emit replacement evidence; zero-filling a broken channel would
  make a failure indistinguishable from an empty scene.

Self-research only: no external model, no pretrained weights, no third-party
recognition library. Everything here is derived from the package's own Gabor
filterbank, connected-component segmentation and colour analysis.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from xiaomeng.modalities.vision import object_identity
from xiaomeng.modalities.vision.learner import (
    GABOR_BACKEND_PINNED,
    GABOR_DIRS,
    FrameObjects,
    extract_visual_features,
)

__all__ = [
    "OBSERVATION_DIMENSIONS",
    "MAX_OBSERVATION_MAGNITUDE",
    "TOP_OBJECT_SLOTS",
    "SPATIAL_GRID_LEVELS",
    "DEFAULT_ANALYSIS_SIDE",
    "IDENTITY_SLOTS",
    "IDENTITY_SLOT_DIMENSIONS",
    "IDENTITY_DIMENSIONS",
    "DEFAULT_IDENTITY_ANALYSIS_SIDE",
    "IdentityChannelError",
    "encode_visual_observation",
    "encode_visual_observation_with_survey",
]

# Object slots kept per frame. Extra objects are still counted in ``roi_count``
# and still contribute to the aggregate orientation histogram; only the
# per-object detail is limited, because a fixed dimension set is mandatory.
TOP_OBJECT_SLOTS = 2

# Coarse retinotopic structure is kept independently of object segmentation.
# This gives the core stable spatial evidence when a frame contains no
# segmentable object (or when an object detector is degraded).  The grids are
# deliberately small and fixed so they remain cheap at desktop capture rates.
SPATIAL_GRID_LEVELS = (2, 4)
_SPATIAL_GRID_STATS = ("luma", "contrast")

# Every value emitted is bounded by this magnitude, far inside the 1e6 limit
# that ``adaptive_core._scalar`` enforces.
MAX_OBSERVATION_MAGNITUDE = 1000.0

_SIGNATURE_CELLS = 64
_PER_OBJECT_DIMS = (
    "area_ratio", "aspect_log", "fill_ratio", "centroid_x", "centroid_y",
    "orientation_dominance", "mean_saturation",
)

# ---------------------------------------------------------------------------
# 对象身份块（追加在既有 133 维之后；既有维度定义与顺序不变）
# ---------------------------------------------------------------------------
# 槽位数固定，与分辨率、与环境无关。3 个槽位足以覆盖"最显著对象 + 其余主要
# 对象"的常见情形，同时让宽度保持很小。
IDENTITY_SLOTS = 3

# 每个槽位的维度。全部是对象自身与环境无关的视觉量：
#   centroid_x / centroid_y  归一化质心（分析分辨率下 [0, 1]）
#   area_ratio               区域面积 / 分析像素总数
#   luma                     区域平均相对亮度 [0, 1]
#   chroma                   Lab 色度 sqrt(a*^2 + b*^2)，与色相无关的"颜色强度"
# 不含任何颜色常量、对象名称或坐标约定。
IDENTITY_SLOT_DIMENSIONS: Tuple[str, ...] = (
    "centroid_x", "centroid_y", "area_ratio", "luma", "chroma",
)

IDENTITY_DIMENSIONS: Tuple[str, ...] = tuple(
    f"ident_{slot}_{name}"
    for slot in range(IDENTITY_SLOTS)
    for name in IDENTITY_SLOT_DIMENSIONS
)

# 身份通道自己的分析边长上限。对象几何（质心、面积、颜色均值）在 2 倍降采样
# 下基本不变，而颜色模式发现与连通域分割的开销随边长平方增长，因此这里默认
# 用比整条视觉管线更小的分析面，把单帧代价压回观察预算内。实测见
# ``docs/architecture/T12-对象身份接入观测-20260909.md``。
DEFAULT_IDENTITY_ANALYSIS_SIDE = 160

# The canonical, frozen dimension list. Built once so that callers and tests
# can assert against a single authority instead of re-deriving it.
# 前 133 维是历史契约，顺序与定义一律不变；身份块只在末尾追加。
OBSERVATION_DIMENSIONS: Tuple[str, ...] = (
    (
        "luma_mean",
        "luma_std",
        "roi_count",
        "gabor_mean_energy_log",
        "gabor_max_energy_log",
        "gabor_energy_p90_log",
        "corner_count",
    )
    + tuple(f"sig_{index:02d}" for index in range(_SIGNATURE_CELLS))
    + tuple(
        f"spatial_{level}_{stat}_{index:02d}"
        for level in SPATIAL_GRID_LEVELS
        for stat in _SPATIAL_GRID_STATS
        for index in range(level * level)
    )
    + tuple(f"ori_{direction}" for direction in range(GABOR_DIRS))
    + tuple(
        f"obj_{slot}_{name}"
        for slot in range(TOP_OBJECT_SLOTS)
        for name in _PER_OBJECT_DIMS
    )
    + IDENTITY_DIMENSIONS
)


class IdentityChannelError(ValueError):
    """对象身份通道不可用：拒绝该帧，而不是用零填充冒充真实观测。

    继承 ``ValueError``，因此既有把视觉编码异常视为"感官不可用"的调用方无需
    改动即可继续如实上报失败。
    """


def _identity_slot_records(observation: Any) -> List[Any]:
    """按槽位顺序返回对象记录：最显著优先，其余按面积降序。

    只使用 ``object_identity`` 的公开接口（``foreground_objects`` 已排除
    ``is_frame`` 与 ``is_surround``，``most_salient_object`` 是它的显著度接口）。
    排序键全部是通用视觉量，不含任何环境特化常量。
    """
    foreground = list(observation.foreground_objects)
    if not foreground:
        return []
    salient = object_identity.most_salient_object(observation)
    ordered: List[Any] = []
    salient_id: int | None = None
    if salient is not None:
        ordered.append(salient)
        salient_id = int(salient.identity_id)
    rest = [record for record in foreground
            if salient_id is None or int(record.identity_id) != salient_id]
    rest.sort(key=lambda record: (
        -float(record.area_ratio),
        float(record.centroid[1]),
        float(record.centroid[0]),
        tuple(int(value) for value in record.color_code),
        int(record.pixel_count),
        int(record.identity_id),
    ))
    ordered.extend(rest)
    return ordered


def _encode_identity(pixels: np.ndarray, *, color_order: str, max_side: int) -> Any:
    """调用身份通道；不可用时如实抛错，绝不返回替代数据。"""
    try:
        observation = object_identity.encode_object_identity(
            pixels, color_order=color_order, max_side=max_side)
    except Exception as exc:  # noqa: BLE001 - 任何通道内部失败都必须是可追踪的拒绝
        raise IdentityChannelError(
            f"对象身份通道编码失败（{type(exc).__name__}: {exc}）") from exc
    if not isinstance(observation, object_identity.ObjectIdentityObservation):
        raise IdentityChannelError(
            "对象身份通道返回了非 ObjectIdentityObservation 的结果："
            f"{type(observation).__name__}")
    return observation


def _identity_block(
    pixels: np.ndarray,
    *,
    color_order: str,
    max_side: int,
) -> Dict[str, float]:
    """把一帧编码成定宽对象身份块。

    空槽位填 0.0：真实对象的 ``area_ratio`` 恒大于 0（受最小可见面积约束），
    因此"整槽全 0"只可能是"没有这个槽位"，不存在与真实对象的混淆。
    """
    observation = _encode_identity(
        pixels, color_order=color_order, max_side=max_side)
    records = _identity_slot_records(observation)
    values: Dict[str, float] = {}
    for slot in range(IDENTITY_SLOTS):
        if slot < len(records):
            record = records[slot]
            slot_values = [
                float(record.centroid[0]),
                float(record.centroid[1]),
                float(record.area_ratio),
                float(record.luma),
                float(record.chroma),
            ]
        else:
            slot_values = [0.0] * len(IDENTITY_SLOT_DIMENSIONS)
        for name, raw in zip(IDENTITY_SLOT_DIMENSIONS, slot_values):
            key = f"ident_{slot}_{name}"
            values[key] = _bounded(raw, key)
    return values


def _bounded(value: Any, name: str) -> float:
    """Coerce one measure to a bounded finite float, rejecting the rest."""
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"visual observation {name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"visual observation {name} is not finite")
    if abs(number) > MAX_OBSERVATION_MAGNITUDE:
        # log1p keeps the ordering of a genuinely large measure instead of
        # clipping it onto a ceiling where different scenes look identical.
        number = math.copysign(math.log1p(abs(number)), number)
    return number


def _validate_frame(frame: np.ndarray) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a numpy array")
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("frame must be a non-empty HxWx3 or HxWx4 image")
    if frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("frame must be a non-empty image")
    data = np.asarray(frame)
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise ValueError("frame contains non-finite pixels")
    return data


def _aggregate_orientation(features: FrameObjects) -> List[float]:
    """Sum each object's orientation histogram, weighted by its area.

    Area weighting means a large window frame contributes more to the scene's
    dominant edge directions than a small icon, which is what the aggregate is
    meant to express.
    """
    total = np.zeros(GABOR_DIRS, dtype=np.float64)
    for candidate in features.objects:
        histogram = np.asarray(candidate.orientation_hist, dtype=np.float64)
        if histogram.size != GABOR_DIRS:
            continue
        total += histogram * max(float(candidate.area_ratio), 0.0)
    return [float(value) for value in total]


def _object_slot_values(candidate: Any) -> List[float]:
    """Encode one object into the fixed per-object dimension order."""
    centroid = list(candidate.centroid_2d)
    histogram = np.asarray(candidate.orientation_hist, dtype=np.float64)
    dominance = float(histogram.max()) if histogram.size else 0.0
    return [
        float(candidate.area_ratio),
        math.log1p(max(float(candidate.aspect), 0.0)),
        float(candidate.fill_ratio),
        float(centroid[0]) if centroid else 0.0,
        float(centroid[1]) if centroid else 0.0,
        dominance,
        float(candidate.mean_saturation),
    ]


def _luma_stats(channels: np.ndarray) -> Tuple[float, float]:
    """Compute exact historical luma statistics without a full float copy."""
    return (float(channels.mean(dtype=np.float64)),
            float(channels.std(dtype=np.float64)))


def _spatial_grid_values(channels: np.ndarray) -> Dict[str, float]:
    """Return fixed multi-scale regional brightness and contrast measures.

    The calculation uses the captured pixels directly and proportional cell
    boundaries, so it works for any display/window resolution, including very
    small frames used by degraded sensors.  Values are normalized to [0, 1]
    and carry no task or object labels.
    """
    # A single compact grayscale plane is shared by all levels.  It is bounded
    # by the uint8 capture contract, while float inputs are handled honestly.
    gray = np.asarray(channels, dtype=np.float32).mean(axis=2)
    height, width = gray.shape
    values: Dict[str, float] = {}
    for level in SPATIAL_GRID_LEVELS:
        for row in range(level):
            y0 = int(row * height / level)
            y1 = int((row + 1) * height / level)
            for col in range(level):
                x0 = int(col * width / level)
                x1 = int((col + 1) * width / level)
                index = row * level + col
                # Every non-empty input has at least one pixel per cell when
                # level <= 4; retain zero for pathological empty slices.
                cell = gray[y0:y1, x0:x1]
                if cell.size:
                    mean = float(cell.mean(dtype=np.float64)) / 255.0
                    contrast = float(cell.std(dtype=np.float64)) / 255.0
                else:
                    mean = contrast = 0.0
                values[f"spatial_{level}_luma_{index:02d}"] = mean
                values[f"spatial_{level}_contrast_{index:02d}"] = contrast
    return values


# The survey resolution is shared with directed attention.  Keeping this as a
# single authority prevents ROI coordinates from drifting when the analysis
# cap changes.
DEFAULT_ANALYSIS_SIDE = 320


def encode_visual_observation_with_survey(
    frame: np.ndarray,
    *,
    color_order: str = "BGRA",
    max_side: int = DEFAULT_ANALYSIS_SIDE,
    identity_max_side: int = DEFAULT_IDENTITY_ANALYSIS_SIDE,
) -> Tuple[Dict[str, float], Any]:
    """Return the fixed observation vector and the exact survey it reused."""
    return _encode(
        frame, color_order=color_order, max_side=max_side,
        identity_max_side=identity_max_side)


def encode_visual_observation(
    frame: np.ndarray,
    *,
    color_order: str = "BGRA",
    max_side: int = DEFAULT_ANALYSIS_SIDE,
    identity_max_side: int = DEFAULT_IDENTITY_ANALYSIS_SIDE,
) -> Dict[str, float]:
    """Encode one captured frame into the fixed-dimension observation vector.

    Args:
        frame: HxWx4 (BGRA) or HxWx3 (BGR) uint8 capture, as delivered by the
            desktop and screen adapters.
        color_order: channel order of ``frame``; validated by ``learner`` and by
            the object identity channel.
        max_side: analysis resolution cap passed to the feature extractor.
        identity_max_side: analysis resolution cap for the appended object
            identity block.  It is a separate knob because the identity block
            only needs object geometry, which survives a smaller analysis side,
            while its cost grows with the square of that side.

    Returns:
        A ``dict`` whose keys are exactly ``OBSERVATION_DIMENSIONS`` and whose
        values are bounded finite floats.

    Raises:
        ValueError: for an empty frame, non-finite float pixels or an unknown
            colour order. A missing or degraded sense reports failure rather
            than emitting synthetic replacement evidence.
        IdentityChannelError: when the object identity channel is unavailable or
            fails. This is a ``ValueError`` subclass, so existing callers that
            treat encoder failures as an unavailable sense keep working.
        TypeError: for a non-array frame or a non-numeric measure.
    """
    values, _survey = _encode(
        frame, color_order=color_order, max_side=max_side,
        identity_max_side=identity_max_side)
    return values


def _encode(
    frame: np.ndarray,
    *,
    color_order: str,
    max_side: int,
    identity_max_side: int = DEFAULT_IDENTITY_ANALYSIS_SIDE,
) -> Tuple[Dict[str, float], Any]:
    """Single implementation shared by the vector and survey entry points."""
    data = _validate_frame(frame)

    channels = data[:, :, :3]
    luma_mean, luma_std = _luma_stats(channels)

    # colour analysis needs the colour plane aligned with the analysed gray
    # plane, so the frame itself is passed as its own colour patch.
    #
    # ``gabor_backend="pinned"``: 观测向量是"帧 → 主体感知"的唯一入口，同一帧
    # 必须编码出同一个向量。视觉基元的后端由进程级可变状态决定（测量阈值、
    # 基座测量期间的临时 CPU 降级、设备故障），若让它逐帧重算，同一帧可能在
    # CPU 与 OpenCL 之间来回切换，148 维里出现 1e-10 ~ 8e-8 的差异，进而在
    # DN 输入/预测误差/竞争/生长里造成不可追溯的抖动。pinned 让每个帧尺寸
    # 的后端一次定型、此后不再改变（见 T29 文档）。
    features = extract_visual_features(
        data, color_patch=data, max_side=max_side, color_order=color_order,
        gabor_backend=GABOR_BACKEND_PINNED)

    gabor_stats = features.gabor_stats
    signature = [float(value) for value in features.signature_64]
    if len(signature) != _SIGNATURE_CELLS:
        raise ValueError(
            f"scene signature must have {_SIGNATURE_CELLS} dimensions, "
            f"got {len(signature)}")

    # Largest objects first: the slot order is deterministic and the two slots
    # always describe the most prominent structure in the frame.
    ranked = sorted(
        features.objects,
        key=lambda item: (-float(item.area_ratio), int(item.object_id)))

    values: Dict[str, float] = {
        "luma_mean": luma_mean,
        "luma_std": luma_std,
        "roi_count": float(features.roi_count),
        "gabor_mean_energy_log": math.log1p(max(float(gabor_stats.get("mean_energy", 0.0)), 0.0)),
        "gabor_max_energy_log": math.log1p(max(float(gabor_stats.get("max_energy", 0.0)), 0.0)),
        "gabor_energy_p90_log": math.log1p(max(float(gabor_stats.get("energy_percentile90", 0.0)), 0.0)),
        "corner_count": float(gabor_stats.get("corner_count", 0)),
    }

    # Region-level evidence complements the edge signature and segmented
    # objects.  It is always emitted, including flat/degraded scenes.
    values.update(_spatial_grid_values(channels))

    for index, cell in enumerate(signature):
        values[f"sig_{index:02d}"] = _bounded(cell, f"sig_{index:02d}")

    orientation = _aggregate_orientation(features)
    for direction in range(GABOR_DIRS):
        name = f"ori_{direction}"
        values[name] = _bounded(orientation[direction], name)

    for slot in range(TOP_OBJECT_SLOTS):
        if slot < len(ranked):
            slot_values = _object_slot_values(ranked[slot])
        else:
            slot_values = [0.0] * len(_PER_OBJECT_DIMS)
        for name, raw in zip(_PER_OBJECT_DIMS, slot_values):
            key = f"obj_{slot}_{name}"
            values[key] = _bounded(raw, key)

    # Appended object identity block.  It runs on the same pixels but is a
    # separate channel with its own analysis side, so a failure there is a
    # refusal (IdentityChannelError), never a silently zero-filled block.
    values.update(_identity_block(
        data, color_order=color_order, max_side=identity_max_side))

    for key in values:
        values[key] = _bounded(values[key], key)

    missing = set(OBSERVATION_DIMENSIONS) - set(values)
    unexpected = set(values) - set(OBSERVATION_DIMENSIONS)
    if missing or unexpected:
        raise AssertionError(
            f"observation dimensions drifted: missing={sorted(missing)} "
            f"unexpected={sorted(unexpected)}")
    return values, features
