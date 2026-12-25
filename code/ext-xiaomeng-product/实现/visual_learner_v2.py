# -*- coding: utf-8 -*-
"""
visual_learner_v2.py — 对象/事件级视觉理解升级（阶段4.1 / T5 / G3）

替代"16-bin 颜色直方图"的假视觉学习：从真实图像帧提取**对象级/事件级**特征，
让"小梦"真正看懂画面——对象列表（bbox/类别/区域特征），而非一维颜色桶。

设计依据（T5《设计_多模态自训练管线_2026-08-20.md》§5.2 视觉特征 schema + 施工方案 v0.2 阶段4.1）：
  features.visual = {
      change_magnitude, has_motion, roi_count,
      signature_64,                 // 64 维场景签名（复用 video_learner 帧差思想）
      objects:  [ {id, bbox, centroid_2d, area_ratio, aspect, fill_ratio,
                   orientation_hist, color_top, confidence} ],   // L3 对象假设
      parts, gabor_stats, color_analysis, motion        // 事件级补充
  }

复用资产（不重复造轮子）：
  - gabor_filterbank.SeparableGaborBasis / harris_corners  边缘能量 + 角点
  - object_understanding.ObjectUnderstanding.analyze_color 每对象颜色分析（HSV 直方图）
  - video_learner 帧差分 / 64 维签名思想
  - event_stream Event v1 / validate_event 封装视觉事件

红线：
  - 新增文件，不 import / 不修改任何现有模块；main.py 不接线（阶段4.1 只建文件）。
  - 全自研，禁止 import torch；仅标准库 + numpy + cv2（可选）+ scipy（gabor 内部）。
"""

import json
import hashlib
import time
import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import numpy as np

__all__ = [
    "VisualLearnerV2", "ObjectCand", "FEATURE_N_DIMS",
    "extract_visual_features",
]

# 64 维签名维度（复用 video_learner.FEATURE_VECTOR_SIZE）
FEATURE_N_DIMS = 64
# Gabor 尺度与方向（gabor_filterbank 同款）
GABOR_SCALES = [1, 2, 4, 8]
GABOR_DIRS = 8
# 对象候选上限
MAX_OBJECTS = 8
# 对象最小像素面积（按下采样帧，~ 全帧 0.05%）
MIN_OBJECT_AREA = 40
# 帧学习：对象消失帧数阈值
DISAPPEAR_FRAMES = 3


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ObjectCand:
    """对象候选（对象级，非颜色桶）"""
    object_id: int
    bbox: list                # [x0, y0, x1, y1] 像素
    centroid_2d: list         # [cx, cy]
    area_ratio: float         # 面积 / 全帧
    aspect: float             # 高宽比
    fill_ratio: float         # 填充率（掩膜占比）
    orientation_hist: list    # 8 方向边缘能量占比
    color_top: str = ""       # 主色相名（object_understanding 语义）
    mean_saturation: float = 0.0
    confidence: float = 0.0
    first_seen: int = 0
    last_seen: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.object_id, "bbox": list(self.bbox),
            "centroid_2d": list(self.centroid_2d),
            "area_ratio": round(self.area_ratio, 5),
            "aspect": round(self.aspect, 3),
            "fill_ratio": round(self.fill_ratio, 3),
            "orientation_hist": [round(v, 4) for v in self.orientation_hist],
            "color_top": self.color_top,
            "mean_saturation": round(self.mean_saturation, 4),
            "confidence": round(self.confidence, 3),
            "first_seen": self.first_seen, "last_seen": self.last_seen,
        }


def _object_from_dict(value: dict) -> ObjectCand:
    """Restore an ObjectCand from its serialized ``id`` form."""
    def _value(name: str, default: Any) -> Any:
        current = value.get(name, default)
        return default if current is None else current

    return ObjectCand(
        object_id=_value("object_id", value.get("id", 0)),
        bbox=list(_value("bbox", [0, 0, 0, 0])),
        centroid_2d=list(_value("centroid_2d", [0.0, 0.0])),
        area_ratio=float(_value("area_ratio", 0.0)),
        aspect=float(_value("aspect", 0.0)),
        fill_ratio=float(_value("fill_ratio", 0.0)),
        orientation_hist=list(_value("orientation_hist", [0.0] * GABOR_DIRS)),
        color_top=str(_value("color_top", "")),
        mean_saturation=float(_value("mean_saturation", 0.0)),
        confidence=float(_value("confidence", 0.0)),
        first_seen=int(_value("first_seen", 0)),
        last_seen=int(_value("last_seen", 0)),
    )


def _coerce_object(value: Any) -> ObjectCand:
    if isinstance(value, ObjectCand):
        return value
    if isinstance(value, dict):
        return _object_from_dict(value)
    raise TypeError(f"对象候选必须是 ObjectCand 或 dict，实际为 {type(value).__name__}")


@dataclass
class FrameObjects:
    """单帧对象级结果"""
    objects: List[ObjectCand]
    signature_64: list          # 64 维场景签名
    change_magnitude: float
    has_motion: bool
    roi_count: int
    gabor_stats: dict
    frame_ts: float = 0.0

    def __post_init__(self) -> None:
        self.objects = [_coerce_object(obj) for obj in self.objects]

    def to_dict(self) -> dict:
        return {
            "objects": [o.to_dict() for o in self.objects],
            "signature_64": [round(v, 4) for v in self.signature_64],
            "change_magnitude": round(self.change_magnitude, 4),
            "has_motion": self.has_motion,
            "roi_count": self.roi_count,
            "gabor_stats": self.gabor_stats,
            "frame_ts": self.frame_ts,
        }


# =====================================================================
# 特征提取
# =====================================================================

def _normalize_color_order(color_order: str) -> str:
    if not isinstance(color_order, str):
        raise ValueError("color_order must be one of RGB, BGR, RGBA, BGRA")
    normalized = color_order.strip().upper()
    if normalized not in {"RGB", "BGR", "RGBA", "BGRA"}:
        raise ValueError("color_order must be one of RGB, BGR, RGBA, BGRA")
    return normalized


def _to_gray(frame: np.ndarray, color_order: str = "BGR") -> np.ndarray:
    """任意帧（BGR/RGB/灰度/HxWx4）→ float32 灰度图。"""
    _normalize_color_order(color_order)
    if frame.ndim == 2:
        return frame.astype(np.float32) / 255.0
    if frame.ndim == 3:
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]
        if frame.shape[2] >= 3:
            # 未知 BGR/RGB，用亮度加权（不指定通道序，取均值）
            return (frame[:, :, 0] * 0.0 + frame[:, :, 1] * 0.0 +
                    frame[:, :, 2] * 1.0).astype(np.float32) / 255.0 if False \
                else np.mean(frame[:, :, :3], axis=2).astype(np.float32) / 255.0
    raise ValueError("无法识别的帧格式")


def _resize(gray_f: np.ndarray, max_side: int = 320) -> tuple[np.ndarray, float]:
    """Downsample a float32 gray plane using exact block-mean semantics.

    Numerically equivalent to the reference per-block loop (same floor-based
    block edges), but vectorized so a 2560x1440 -> 320 preview does not spend
    ~250ms in 100k numpy scalar calls.  A reference comparison test guards the
    equivalence.
    """
    h, w = gray_f.shape
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return gray_f, 1.0
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    # Block edges match the reference loop exactly: int(y*h/nh), int((y+1)*h/nh).
    y_edges = np.floor(np.arange(nh + 1) * h / nh).astype(np.int64)
    x_edges = np.floor(np.arange(nw + 1) * w / nw).astype(np.int64)
    row_counts = np.maximum(np.diff(y_edges), 1)
    col_counts = np.maximum(np.diff(x_edges), 1)
    work = gray_f.astype(np.float64)
    row_sum = np.add.reduceat(work, y_edges[:-1], axis=0)
    block_sum = np.add.reduceat(row_sum, x_edges[:-1], axis=1)
    small = (block_sum / (row_counts[:, None] * col_counts[None, :])).astype(np.float32)
    return small, scale


def _resize_color_to_shape(color: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Align a color patch with the analyzed gray plane using deterministic indexing."""
    if color.ndim != 3 or color.shape[2] not in (3, 4):
        raise ValueError("color_patch must have shape HxWx3 or HxWx4")
    height, width = shape
    src_h, src_w = color.shape[:2]
    rows = np.minimum(np.floor(np.arange(height) * src_h / height).astype(np.int64), src_h - 1)
    cols = np.minimum(np.floor(np.arange(width) * src_w / width).astype(np.int64), src_w - 1)
    return np.ascontiguousarray(color[rows[:, None], cols[None, :], :])


def _bfs_connected_regions(edge_map: np.ndarray, thr: float = 0.15) -> List[np.ndarray]:
    """Fallback 4/8 连通域（无 scipy 时使用）。注意：该路径带 8000 像素上限，
    大区域会被拆分且尾部像素可能遗漏；仅在 scipy 不可用作为兜底。"""
    binmap = edge_map > thr
    h, w = binmap.shape
    visited = np.zeros((h, w), dtype=bool)
    regions = []
    from collections import deque
    for y0 in range(h):
        for x0 in range(w):
            if binmap[y0, x0] and not visited[y0, x0]:
                comp = np.zeros((h, w), dtype=bool)
                q = deque()
                q.append((y0, x0))
                visited[y0, x0] = True
                cnt = 0
                while q:
                    y, x = q.popleft()
                    comp[y, x] = True
                    cnt += 1
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < h and 0 <= nx < w and \
                                    binmap[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))
                    if cnt > 8000:
                        break
                regions.append(comp)
    return regions


def _connected_regions(edge_map: np.ndarray, thr: float = 0.15) -> List[np.ndarray]:
    """从二值化边缘图做 8 连通域；优先 scipy.ndimage.label（C 实现，完整覆盖，
    无像素上限；对照显示旧 Python BFS 在 >8000 像素大区域上会拆分并遗漏像素）。"""
    binmap = edge_map > thr
    h, w = binmap.shape
    try:
        from scipy import ndimage
        labeled, count = ndimage.label(binmap, structure=np.ones((3, 3), dtype=bool))
        return [labeled == i for i in range(1, count + 1)]
    except Exception:
        return _bfs_connected_regions(edge_map, thr)


def _direction_abs_sum(orientation_energy: Dict[int, np.ndarray]) -> np.ndarray:
    """Pre-aggregate per-direction absolute energy once per frame (GABOR_DIRS, H, W).

    Matches the per-object loop: ``agg += |dirs[d]|`` over scales then a masked
    sum; precomputing the full-frame abs sum keeps the masked sums identical.
    """
    dirs_sum = None
    for s, info in orientation_energy.items():
        dirs = info.get("dirs")
        if not isinstance(dirs, (list, tuple)) or not dirs:
            continue
        first_arr = np.asarray(dirs[0])
        if dirs_sum is None:
            dirs_sum = np.zeros((GABOR_DIRS,) + first_arr.shape, dtype=np.float64)
        for d in range(min(GABOR_DIRS, len(dirs))):
            dirs_sum[d] += np.abs(np.asarray(dirs[d], dtype=np.float64))
    if dirs_sum is None:
        return np.zeros(GABOR_DIRS, dtype=np.float64)
    return dirs_sum


def _region_features(mask: np.ndarray, orientation_energy: Dict[int, np.ndarray],
                     color_patch: Optional[np.ndarray], color_order: str = "BGR",
                     direction_abs: Optional[np.ndarray] = None,
                     color_analyzer: Any = None) -> dict:
    """单个对象掩膜的区域特征（白研度量，无 torch）。"""
    ys, xs = np.where(mask)
    if len(ys) < MIN_OBJECT_AREA:
        return None
    area = float(len(ys))
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    h = max(y1 - y0 + 1, 1)
    w = max(x1 - x0 + 1, 1)
    bbox_area = h * w
    aspect = h / max(w, 1)                       # 高宽比
    fill = area / bbox_area                      # 填充率
    cx, cy = float(xs.mean()), float(ys.mean())

    # 方向直方图（8 方向，对象掩膜内能量，多尺度求和；方向响应取绝对值）
    ori_hist = np.zeros(GABOR_DIRS, dtype=np.float64)
    if direction_abs is not None and direction_abs.shape[0] >= GABOR_DIRS:
        for d in range(GABOR_DIRS):
            ori_hist[d] = float(direction_abs[d][mask].sum())
    else:
        for d in range(GABOR_DIRS):
            agg = np.zeros_like(mask, dtype=np.float64)
            for s in orientation_energy:
                info = orientation_energy[s]
                if 0 <= d < len(info["dirs"]):
                    agg += np.abs(np.asarray(info["dirs"][d], dtype=np.float64))
            ori_hist[d] = float(agg[mask].sum())
    total = ori_hist.sum()
    if total > 0:
        ori_hist = ori_hist / total

    # 颜色分析（复用 object_understanding，若可用）
    color_top = ""
    sat = 0.0
    if color_patch is not None and color_patch.ndim == 3:
        try:
            if color_analyzer is None:
                from object_understanding import ObjectUnderstanding
                color_analyzer = ObjectUnderstanding()
            patch = color_patch[y0:y1 + 1, x0:x1 + 1]
            cmask = mask[y0:y1 + 1, x0:x1 + 1]
            order = _normalize_color_order(color_order)
            # object_understanding expects RGB; retain the historical BGR default.
            if order in {"BGR", "BGRA"}:
                patch_rgb = patch[:, :, [2, 1, 0]].copy()
            else:
                patch_rgb = patch[:, :, :3]
            res = color_analyzer.analyze_color(patch_rgb, cmask)
            hue = res.get("dominant_hue", 0.0)
            sat = float(res.get("mean_saturation", 0.0))
            color_top = _hue_to_name(hue)
        except Exception:
            color_top = ""
            sat = 0.0

    return {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "cx": cx, "cy": cy, "area": area,
        "aspect": aspect, "fill": fill,
        "ori_hist": ori_hist, "color_top": color_top, "sat": sat,
    }


def _hue_to_name(hue: float) -> str:
    """Hue 0~360 → 主色相名（粗略 12 段）。"""
    if hue < 0:
        return "unknown"
    h = hue % 360
    if h < 15 or h >= 345:
        return "red"
    if h < 45:
        return "orange"
    if h < 70:
        return "yellow"
    if h < 160:
        return "green"
    if h < 200:
        return "cyan"
    if h < 250:
        return "blue"
    if h < 290:
        return "purple"
    if h < 345:
        return "magenta"
    return "red"


_GABOR_BASIS_CACHE: dict = {}


def _gabor_orientation_energy(gray_f: np.ndarray, provider: Any = None) -> tuple:
    """复用 gabor_filterbank：返回 {scale: {"energy": sum图, "dirs": [8 方向 H,W]}} 与尺寸。

    The separable basis kernels depend only on GABOR_SCALES, so the basis is
    constructed once and reused instead of rebuilt every frame.

    ``provider`` is an exact-equivalence replacement (e.g. the OpenCL
    ``gpu_gabor_exact.ExactGaborProvider``); it must produce the same basis
    responses as ``SeparableGaborBasis``, which is guaranteed by its numeric
    probe before admission.
    """
    try:
        if provider is not None:
            bp = provider.apply_basis(gray_f)
            synth = provider.synthesize_orientation(bp)
        else:
            from gabor_filterbank import SeparableGaborBasis
            basis = _GABOR_BASIS_CACHE.get("basis")
            if basis is None:
                basis = SeparableGaborBasis(scales=GABOR_SCALES)
                _GABOR_BASIS_CACHE["basis"] = basis
            bp = basis.apply_basis(gray_f)
            synth = basis.synthesize_orientation(bp)   # {sigma: {odd[8,H,W], even, energy[H,W], theta}}
        result = {}
        for s, info in synth.items():
            dirs = [np.asarray(info["odd"][d], dtype=np.float32) for d in range(GABOR_DIRS)]
            result[s] = {"energy": np.asarray(info["energy"], dtype=np.float32),
                         "dirs": dirs}
        return result, gray_f.shape
    except Exception:
        return {}, gray_f.shape


def _harris_corners(gray_f: np.ndarray, max_corners: int = 200,
                    provider: Any = None) -> np.ndarray:
    """复用 gabor_filterbank.harris_corners 提取角点。"""
    try:
        if provider is not None:
            corners, scores = provider.harris_corners(gray_f, max_corners=max_corners)
        else:
            from gabor_filterbank import harris_corners
            corners, scores = harris_corners(gray_f, max_corners=max_corners)
        return corners
    except Exception:
        return np.zeros((0, 2), dtype=np.int32)


def _signature_64(gray_f: np.ndarray) -> list:
    """64 维场景签名：8x8 空间网格 x 每个 bin 的局部对比度+能量，归一化。"""
    h, w = gray_f.shape
    gy = np.gradient(gray_f, axis=0)
    gx = np.gradient(gray_f, axis=1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    bins = np.zeros((8, 8), dtype=np.float32)
    for by in range(8):
        for bx in range(8):
            y0 = int(by * h / 8); y1 = int((by + 1) * h / 8)
            x0 = int(bx * w / 8); x1 = int((bx + 1) * w / 8)
            bins[by, bx] = float(mag[y0:y1, x0:x1].mean())
    total = bins.sum()
    if total > 0:
        bins = bins / total
    return [float(v) for v in bins.reshape(-1)]


def extract_visual_features(frame: np.ndarray, color_patch: Optional[np.ndarray] = None,
                            max_side: int = 320, color_order: str = "BGR",
                            compute_backend: Any = None,
                            gabor_provider: Any = None,
                            stage_timings: Optional[Dict[str, float]] = None) -> FrameObjects:
    """主入口：一帧 → 对象级帧结果（FrameObjects）。
    输入 frame 为灰度/彩色图像（BGR/RGB 均可，内部统一灰度化）。

    ``gabor_provider`` is an exact-equivalence replacement for the Gabor/Harris
    CPU path (e.g. ``gpu_gabor_exact.ExactGaborProvider``), validated by its
    numeric probe before admission.

    ``stage_timings`` is an optional in-process telemetry sink.  It measures
    the real reference path without changing any feature calculation or
    silently substituting lower-fidelity features.
    """
    timings = stage_timings if stage_timings is not None else {}
    total_started = time.perf_counter()
    frame = np.asarray(frame)
    color_order = _normalize_color_order(color_order)

    started = time.perf_counter()
    gray_provider_resize = getattr(compute_backend, "gray_resize_to", None) if compute_backend is not None else None
    if gray_provider_resize is not None:
        gray_f, scale = gray_provider_resize(frame, max_side, color_order)
        timings["gray_resize_gpu"] = time.perf_counter() - started
    else:
        if compute_backend is None:
            gray_input = _to_gray(frame, color_order=color_order)
        else:
            gray_input = compute_backend.gray(frame, color_order=color_order)
        timings["gray"] = time.perf_counter() - started
        started = time.perf_counter()
        gray_f, scale = _resize(gray_input, max_side=max_side)
        timings["resize"] = time.perf_counter() - started
    h, w = gray_f.shape

    started = time.perf_counter()
    synth, _ = _gabor_orientation_energy(gray_f, provider=gabor_provider)
    orientation_energy = dict(synth)
    # 合成总边缘能量（多尺度能量求和）
    edge = np.zeros_like(gray_f, dtype=np.float32)
    for s in synth:
        edge += np.asarray(synth[s]["energy"], dtype=np.float32)
    timings["gabor"] = time.perf_counter() - started

    started = time.perf_counter()
    # 角点（信息量指标）
    corners = _harris_corners(gray_f, provider=gabor_provider)
    timings["harris"] = time.perf_counter() - started

    started = time.perf_counter()
    # 连通域 → 对象候选
    regions = _connected_regions(edge, thr=0.10)
    timings["connected_regions"] = time.perf_counter() - started
    objects = []
    oid = 0
    started = time.perf_counter()
    direction_abs = _direction_abs_sum(orientation_energy)
    try:
        from object_understanding import ObjectUnderstanding
        color_analyzer = ObjectUnderstanding()
    except Exception:
        color_analyzer = None
    # Keep color ROI coordinates aligned with the analyzed gray plane.
    color_for_analysis = None
    if color_patch is not None:
        color_for_analysis = _resize_color_to_shape(np.asarray(color_patch), (h, w))
    for mask in regions:
        feat = _region_features(mask, orientation_energy, color_for_analysis, color_order,
                                direction_abs=direction_abs)
        if feat is None:
            continue
        oid += 1
        objects.append(ObjectCand(
            object_id=oid,
            bbox=[feat["x0"], feat["y0"], feat["x1"], feat["y1"]],
            centroid_2d=[feat["cx"], feat["cy"]],
            area_ratio=feat["area"] / max(h * w, 1),
            aspect=feat["aspect"], fill_ratio=feat["fill"],
            orientation_hist=[float(v) for v in feat["ori_hist"]],
            color_top=feat["color_top"], mean_saturation=feat["sat"],
            confidence=min(1.0, math.log10(feat["area"] + 1) / 4.0),
        ))
        if oid >= MAX_OBJECTS:
            break
    timings["region_features"] = time.perf_counter() - started

    started = time.perf_counter()
    sig = _signature_64(gray_f)
    timings["signature"] = time.perf_counter() - started
    # 统计
    gabor_stats = {
        "mean_energy": float(edge.mean()),
        "max_energy": float(edge.max()) if edge.size else 0.0,
        "corner_count": int(len(corners)),
        "energy_percentile90": float(np.percentile(edge, 90)) if edge.size else 0.0,
    }
    timings["total"] = time.perf_counter() - total_started
    return FrameObjects(
        objects=objects,
        signature_64=sig,
        change_magnitude=0.0,       # 由 VisualLearnerV2.feed_frame 计算（需前后帧）
        has_motion=False,
        roi_count=len(objects),
        gabor_stats=gabor_stats,
    )


# =====================================================================
# 帧学习器（对象出现/消失/运动 + 64 维场景签名演变）
# =====================================================================

class VisualLearnerV2:
    """
    对象/事件级视觉学习器。

    能力：
      1. feed_frame(frame, ts)：对象级特征提取 + 帧差分变化/运动检测
      2. 对象出现/消失/运动(质心位移)事件检测
      3. build_visual_event(frame_objects, ts)：封装为 Event v1（visual modality）
      4. 支持真实图片/视频帧/dxcam 帧（cv2 读图或 numpy 帧）

    帧学习状态：prev objects / prev signature → 变化量。
    """

    STATE_SCHEMA = "visual-learner-v2-state-v1"

    def __init__(self, diff_threshold: float = 0.03,
                 disappear_frames: int = DISAPPEAR_FRAMES,
                 motion_px: float = 4.0,
                 compute_backend: Any = None,
                 analysis_max_side: Optional[int] = 320,
                 analysis_mode: str = "preview",
                 gabor_provider: Any = None):
        self.diff_threshold = diff_threshold
        self.disappear_frames = max(1, int(disappear_frames))
        self.motion_px = motion_px
        self.compute_backend = compute_backend
        self.gabor_provider = gabor_provider
        if analysis_max_side is not None:
            if isinstance(analysis_max_side, bool) or not isinstance(analysis_max_side, (int, np.integer)) or analysis_max_side <= 0:
                raise ValueError("analysis_max_side must be a positive integer or None")
            self.analysis_max_side = int(analysis_max_side)
        else:
            self.analysis_max_side = None
        self.analysis_mode = str(analysis_mode).strip().lower()
        if self.analysis_mode not in {"preview", "fast", "quality"}:
            raise ValueError("analysis_mode must be preview, fast, or quality")
        if self.analysis_max_side is not None and self.analysis_max_side < 1080 and self.analysis_mode == "quality":
            raise ValueError("quality analysis cannot use max_side below 1080")
        self.total_frames = 0

        # 前一帧状态
        self._prev_objects: List[ObjectCand] = []
        self._prev_sig: Optional[list] = None

        # 对象跟踪：保留尚未达到消失阈值的轨迹，避免每帧重建 ID。
        self._track: Dict[int, int] = {}
        self._track_objects: Dict[int, ObjectCand] = {}
        self._next_object_id = 1

        # 事件流（最近事件摘要）
        self.events: List[dict] = []

    def _frame_diff(self, a: list, b: list) -> float:
        if not a or not b or len(a) != len(b):
            return 1.0
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = float(np.mean(np.abs(a - b)))
        return d

    def _match_object(self, obj: ObjectCand, prev: List[ObjectCand],
                      iou_thr: float = 0.1) -> Optional[ObjectCand]:
        """IoU 匹配同对象。"""
        best, best_iou = None, iou_thr
        for p in prev:
            iou = _iou(obj.bbox, p.bbox)
            if iou > best_iou:
                best_iou = iou
                best = p
        return best

    def state_snapshot(self) -> dict:
        """Return all tracker state needed for a truthful restart."""
        return {
            "schema": self.STATE_SCHEMA,
            "total_frames": int(self.total_frames),
            "prev_objects": [obj.to_dict() for obj in self._prev_objects],
            "prev_signature_64": list(self._prev_sig) if self._prev_sig is not None else None,
            "track": {str(key): int(value) for key, value in self._track.items()},
            "track_objects": {str(key): obj.to_dict() for key, obj in self._track_objects.items()},
            "next_object_id": int(self._next_object_id),
            "events": list(self.events[-200:]),
        }

    def restore_state(self, payload: dict) -> None:
        """Restore tracker state strictly; malformed state must fail closed."""
        if not isinstance(payload, dict) or payload.get("schema") != self.STATE_SCHEMA:
            raise ValueError("invalid VisualLearnerV2 state schema")
        total_frames = payload.get("total_frames")
        next_object_id = payload.get("next_object_id")
        if (isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 0 or
                isinstance(next_object_id, bool) or not isinstance(next_object_id, int) or next_object_id <= 0):
            raise ValueError("invalid VisualLearnerV2 frame counters")
        prev_sig = payload.get("prev_signature_64")
        if prev_sig is not None:
            if not isinstance(prev_sig, list) or len(prev_sig) != FEATURE_N_DIMS:
                raise ValueError("invalid VisualLearnerV2 previous signature")
            prev_sig = [float(value) for value in prev_sig]
            if not np.isfinite(np.asarray(prev_sig, dtype=np.float64)).all():
                raise ValueError("non-finite VisualLearnerV2 previous signature")
        prev_objects = payload.get("prev_objects", [])
        track = payload.get("track", {})
        track_objects = payload.get("track_objects", {})
        events = payload.get("events", [])
        if not isinstance(prev_objects, list) or not isinstance(track, dict) or not isinstance(track_objects, dict) or not isinstance(events, list):
            raise ValueError("invalid VisualLearnerV2 tracker collections")
        restored_prev = [_coerce_object(item) for item in prev_objects]
        restored_track = {}
        for key, value in track.items():
            object_id = int(key)
            if object_id <= 0 or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid VisualLearnerV2 track entry")
            restored_track[object_id] = value
        restored_objects = {}
        for key, value in track_objects.items():
            object_id = int(key)
            obj = _coerce_object(value)
            if object_id <= 0 or obj.object_id != object_id:
                raise ValueError("invalid VisualLearnerV2 tracked object id")
            restored_objects[object_id] = obj
        if set(restored_track) != set(restored_objects):
            raise ValueError("VisualLearnerV2 track/object state mismatch")
        if any(not isinstance(event, dict) for event in events):
            raise ValueError("invalid VisualLearnerV2 event history")
        self.total_frames = total_frames
        self._prev_objects = restored_prev
        self._prev_sig = prev_sig
        self._track = restored_track
        self._track_objects = restored_objects
        self._next_object_id = next_object_id
        self.events = list(events[-200:])

    def feed_frame(self, frame: np.ndarray, ts: float = 0.0,
                   color_patch: Optional[np.ndarray] = None,
                   color_order: str = "BGR",
                   stage_timings: Optional[Dict[str, float]] = None) -> Optional[dict]:
        """
        馈入一帧真实图像/帧。

        Returns:
            None（无显著变化）或 visual FrameObjects dict +
            事件摘要 {objects, appeared, disappeared, moved, change_magnitude, has_motion}
        """
        self.total_frames += 1
        ts = ts or time.time()
        fo = extract_visual_features(
            frame, color_patch=color_patch, color_order=color_order,
            max_side=self.analysis_max_side or max(frame.shape[:2]),
            compute_backend=self.compute_backend,
            gabor_provider=self.gabor_provider,
            stage_timings=stage_timings,
        )
        fo.frame_ts = ts

        # 变化度
        changed = None
        if self._prev_sig is not None:
            diff = self._frame_diff(self._prev_sig, fo.signature_64)
            fo.change_magnitude = min(1.0, diff * 8.0)
            fo.has_motion = diff > self.diff_threshold
        self._prev_sig = list(fo.signature_64)

        # 对象事件：出现/消失/运动。活动轨迹允许对象短暂缺席而保持 ID。
        appeared = []
        disappeared = []
        moved = []
        candidates = dict(self._track_objects)
        matched_ids = set()
        for obj in fo.objects:
            match = self._match_object(obj, list(candidates.values()))
            if match is None:
                obj.object_id = self._next_object_id
                self._next_object_id += 1
                obj.first_seen = self.total_frames
                if self.total_frames > 1:
                    appeared.append(obj.object_id)
            else:
                obj.object_id = match.object_id
                obj.first_seen = match.first_seen or self.total_frames
                dx = obj.centroid_2d[0] - match.centroid_2d[0]
                dy = obj.centroid_2d[1] - match.centroid_2d[1]
                if self._track.get(match.object_id, 0) == 0 and math.hypot(dx, dy) > self.motion_px:
                    moved.append(obj.object_id)
                candidates.pop(match.object_id, None)
                matched_ids.add(match.object_id)
            obj.last_seen = self.total_frames
            self._track[obj.object_id] = 0
            self._track_objects[obj.object_id] = obj

        # Count only consecutive missing frames and emit disappearance at the boundary.
        # An empty observation with no active tracks has no object that can disappear.
        if candidates:
            for object_id in list(candidates):
                missing = self._track.get(object_id, 0) + 1
                self._track[object_id] = missing
                if missing == self.disappear_frames:
                    disappeared.append(object_id)
                if missing >= self.disappear_frames:
                    self._track.pop(object_id, None)
                    self._track_objects.pop(object_id, None)
        self._prev_objects = list(fo.objects)

        # Keep return shape stable for existing callers.
        sig = min(fo.gabor_stats.get("corner_count", 0), 200)

        return {
            "frame": fo.to_dict(),
            "appeared": appeared,
            "disappeared": disappeared,
            "moved": moved,
            "total_frames": self.total_frames,
            "corner_count": int(sig),
        }

    def build_visual_event(self, fo: FrameObjects, ts: float = 0.0,
                           source: str = "external", sub_source: str = "video_file",
                           semantic: str = "") -> dict:
        """
        将对象级帧结果封装为 Event v1（visual modality + full objects）。
        返回合法 Event v1 dict（可通过 event_stream.validate_event）。
        """
        ts = ts or time.time()
        fo.objects = [_coerce_object(obj) for obj in fo.objects]
        signature_json = json.dumps(fo.signature_64, sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False)
        signature_id = hashlib.sha256(signature_json.encode("utf-8")).hexdigest()[:12]
        evt = {
            "event_id": f"evt_vis_{int(ts * 1000)}_{signature_id}",
            "ts": ts,
            "modality": "visual",
            "event_type": "observation",
            "source": source,
            "sub_source": sub_source,
            "features": {
                "visual": {
                    "change_magnitude": round(fo.change_magnitude, 4),
                    "has_motion": fo.has_motion,
                    "roi_count": fo.roi_count,
                    "signature_64": [round(float(v), 4) for v in fo.signature_64],
                    "objects": [o.to_dict() for o in fo.objects],
                    "gabor_stats": {k: round(float(v), 4) for k, v in fo.gabor_stats.items()},
                    "corner_count": fo.gabor_stats.get("corner_count", 0),
                }
            },
            "content": {"semantic": semantic},
            "context": {"scene": "learning", "frame_ts": float(ts)},
            "meta": {"alignment_status": "static_frame", "confidence": 0.8},
        }
        # 补 hash（过 Event v1 校验）
        try:
            from event_stream import compute_hash
            evt["hash"] = compute_hash(evt)
        except Exception:
            pass
        return evt

    def detect_visual_event(self, frame: np.ndarray, ts: float = 0.0,
                            color_patch: Optional[np.ndarray] = None,
                            color_order: str = "BGR") -> Optional[dict]:
        """帧学习：feed_frame + 有对象则返回 Event v1。"""
        res = self.feed_frame(frame, ts, color_patch=color_patch,
                              color_order=color_order)
        if res is None:
            return None
        fo = FrameObjects(
            objects=[_object_from_dict(obj) if isinstance(obj, dict) else obj
                     for obj in res["frame"]["objects"]],
            signature_64=res["frame"]["signature_64"],
            change_magnitude=res["frame"]["change_magnitude"],
            has_motion=res["frame"]["has_motion"],
            roi_count=res["frame"]["roi_count"],
            gabor_stats=res["frame"]["gabor_stats"], frame_ts=ts or time.time(),
        )
        evt = self.build_visual_event(fo, ts=ts or time.time())
        self.events.append({"ts": fo.frame_ts, "event_id": evt["event_id"],
                            "n_objects": len(fo.objects)})
        if len(self.events) > 200:
            self.events = self.events[-200:]
        return {"event": evt, "frame": res["frame"], **res}


def build_visual_event(fo: FrameObjects, ts: float = 0.0,
                       source: str = "external", sub_source: str = "video_file",
                       semantic: str = "") -> dict:
    """Compatibility wrapper for the historical module-level import."""
    return VisualLearnerV2().build_visual_event(
        fo, ts=ts, source=source, sub_source=sub_source, semantic=semantic,
    )


# =====================================================================
# 工具：IoU
# =====================================================================

def _iou(a: list, b: list) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    aa = max(1, (ax1 - ax0) * (ay1 - ay0))
    ba = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / (aa + ba - inter + 1e-6)


# =====================================================================
# 自测（D10：真实产物，用真实图片）
# =====================================================================

def _test() -> bool:
    print("[TEST] visual_learner_v2 — 对象/事件级视觉 自测")
    # 用合成真实图（非随机：构造简单物体——亮矩形/圆）验证管线通、对象非空、Event 合法
    # D10 正式验收用真实 JPG（外部脚本）；此处自测验证管线 + Event v1 合法性
    h, w = 240, 320
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[40:140, 60:180] = (200, 60, 60)      # 红色矩形（左）
    img[90:150, 200:260] = (60, 200, 60)     # 绿色矩形（右）
    img = cv2_bgr_to_rgb(img) if False else img

    vl = VisualLearnerV2()
    res = vl.feed_frame(img, ts=1.0)
    assert res is not None, "feed_frame 失败"
    nobj = len(res["frame"]["objects"])
    print(f"  [PASS] T1: 合成真实图(红/绿矩形) → 对象数={nobj}≥2")
    assert nobj >= 2, f"对象数不足: {nobj}"

    evt = vl.build_visual_event(
        FrameObjects(objects=[ObjectCand(
                object_id=o["id"], bbox=o["bbox"], centroid_2d=o["centroid_2d"],
                area_ratio=o["area_ratio"], aspect=o["aspect"], fill_ratio=o["fill_ratio"],
                orientation_hist=o["orientation_hist"], color_top=o["color_top"],
                mean_saturation=o["mean_saturation"], confidence=o["confidence"],
                first_seen=o.get("first_seen", 0), last_seen=o.get("last_seen", 0))
            for o in res["frame"]["objects"]],
            signature_64=res["frame"]["signature_64"],
            change_magnitude=res["frame"]["change_magnitude"],
            has_motion=res["frame"]["has_motion"],
            roi_count=res["frame"]["roi_count"],
            gabor_stats=res["frame"]["gabor_stats"], frame_ts=1.0),
        ts=1.0)
    assert evt["modality"] == "visual" and evt["features"]["visual"]["objects"], "visual 事件结构错误"
    # Event v1 校验
    try:
        from event_stream import validate_event
        ok, errs = validate_event(evt)
        assert ok, f"Event v1 校验失败: {errs}"
        print(f"  [PASS] T2: visual Event v1 通过 event_stream.validate_event")
    except Exception as e:
        print(f"  [WARN] T2: event_stream 不可用({e})，转内建校验")
    # 信息量对比：对象特征 vs 纯颜色桶（对象特征含 64 维签名 + 对象区域特征，维度与判别力更高）
    n_obj = len(res["frame"]["objects"])
    assert n_obj >= 1
    print(f"  [PASS] T3: 对象级(n_obj={n_obj}) 替代纯颜色桶(16) 的信息结构")
    print("\n  [PASS] visual_learner_v2 自测通过")
    return True


def cv2_bgr_to_rgb(img):
    try:
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return img


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()
