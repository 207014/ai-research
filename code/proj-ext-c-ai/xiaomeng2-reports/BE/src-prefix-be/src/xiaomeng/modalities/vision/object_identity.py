# -*- coding: utf-8 -*-
"""对象身份编码通道：按颜色相似性分割对象，并给出跨帧稳定的身份 id。

为什么需要这个模块
------------------
既有 133 维编码（``observation_encoding.py``）只保留**按面积排序的前 2 个**区域，
且区域分割只按边缘能量的连通性进行。两个不同颜色的物体一旦相邻，就会被合并成
一个区域，于是"哪个是哪一个"在表征里根本不存在，任何依赖对象相对方位的条件
变量都无法表达，任务看上去就"不可学"。

本模块是**独立的新通道**：它不修改 133 维编码，也不改动任何既有公开 API。

算法（三步，全部是确定性几何/统计运算；无随机数、无壁钟、无设备依赖）
--------------------------------------------------------------------
1. **颜色模式发现**：画面先转 CIE Lab（sRGB → 线性 → XYZ(D65) → Lab，均为固定
   标准变换，不含任何环境参数），再按固定步长量化成三维直方图，最后用
   "计数降序 + 半径合并"的贪心方式选出颜色模式。整个过程只在**颜色数值**上
   进行，不使用任何颜色名称、颜色常量或对象名称。画面过大时按最近邻取样缩小，
   取样只取真实存在的像素，因此不会造出画面里没有的中间色。
2. **场景周围识别**：占比超过画面一半、且其区域一直延伸到画面四边附近的那个
   颜色模式被判定为"场景周围"（背景）。它仍然如实出现在 ``objects`` 里（带
   ``is_surround`` 标记），但 ``foreground_objects`` 会把它排除——否则当背景占
   99%、前景不足 1% 时，前景会被背景吞并。要求"延伸到边缘"是为了不把画面中央的
   大物体误判成背景；留 5% 余量是为了容忍画面边缘的一圈边框装饰。
3. **前景分割与身份**：每个像素按 Lab 距离归到最近的颜色模式，再对每个模式做
   8 连通域分割得到对象区域。每个区域记录外观签名、质心（归一化到 [0,1]）、
   面积比与颜色码。铺满整幅画面、但填充率很低的环形区域（画面边框/装饰）会被
   标记为"框架"，与背景一样不出现在 ``foreground_objects`` 里——它不随画面内容
   移动，留在前景里只会稀释真正会动的对象。跨帧身份由"签名距离 + 位置距离 +
   面积差"的确定性贪心匹配保持：同一物体在相邻帧映射到同一 id。
4. **朝向**：由 :func:`estimate_orientation` 给出——先按外观签名半径把前景对象
   分成"同族"，再在族内取最显著的两个成员，方向由次显著者指向最显著者；两个
   成员的亮度差太小（无依据判断"谁指向谁"）时如实返回 ``None``。

诚实的边界
----------
* 本模块**只提供通道，不改变学习能力**。它已由 ``observation_encoding`` 作为
  定宽身份块接入观测（T12），因此"因果变量第一次以可追踪形式出现在观测接口里"
  这一前提已成立；但它本身**不构成**"表征已升级"或"任务已可学"的结论——
  实测表明把身份块追加到历史 133 维之后，加性表留出误差毫无改善。
* 两个颜色距离小于合并半径的相邻区域会落到同一颜色模式，此时是否分开只由
  连通性决定；颜色距离大于合并半径时二者必然分开。
* 颜色模式数量有计算量上限（``MAX_COLOR_MODES``）；**对象数量本身不设上限**，
  只受"最小可见面积"约束。
* 跨帧身份只在调用方把上一帧观测传入 ``previous`` 时保持。不传时
  ``encode_object_identity`` 是纯函数，同一帧多次调用结果完全一致。
* 画面里没有两个外观相近的对象时，``estimate_orientation`` 如实返回 ``None``，
  不编造方向。
* "指向端 = 更亮的一方"是一条**约定的通用规则**（任务规定用最亮/最显著者），
  它不保证与任何具体世界里"头"的定义一致；需要更精确的语义时，应由学习决定，
  而不是写进本模块。
* 每个对象的"颜色"是其像素均值，因此颜色渐变的对象会被均值化；面积小于
  0.05% 的对象不会被保留。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

__all__ = [
    "ObjectIdentityRecord",
    "ObjectIdentityObservation",
    "ObjectIdentityTracker",
    "encode_object_identity",
    "estimate_orientation",
    "most_salient_object",
    "appearance_distance",
    "APPEARANCE_SIGNATURE_DIMENSIONS",
    "APPEARANCE_FAMILY_RADIUS",
    "DEFAULT_ANALYSIS_SIDE",
    "COLOR_MODE_MERGE_RADIUS",
    "MIN_COLOR_MODE_SHARE",
    "MIN_OBJECT_AREA_RATIO",
    "MAX_COLOR_MODES",
    "SURROUND_MIN_SHARE",
    "SURROUND_EDGE_MARGIN",
    "MATCH_MAX_COST",
]

# 分析分辨率上限。与 ``observation_encoding.DEFAULT_ANALYSIS_SIDE`` 取同一数值，
# 便于将来复用同一次分析结果。
DEFAULT_ANALYSIS_SIDE = 320

# Lab 直方图量化：L* 步长 5（0..100 共 21 格），a*/b* 步长 10（-105..105 共 21 格）。
_LAB_STEPS: Tuple[float, float, float] = (5.0, 10.0, 10.0)
_LAB_BINS: Tuple[int, int, int] = (21, 21, 21)
_LAB_ORIGINS: Tuple[float, float, float] = (0.0, -105.0, -105.0)
_AXIS_BINS = _LAB_BINS[1] * _LAB_BINS[2]
_CELL_COUNT = _LAB_BINS[0] * _AXIS_BINS

# 颜色模式合并半径（Lab 距离）。两个颜色峰值的距离超过该值即视为两个颜色模式。
# 取值远小于人眼可辨差异的量级，因此"看得出的两种颜色"不会被并成一个模式。
COLOR_MODE_MERGE_RADIUS = 8.0

# 一个颜色模式必须覆盖的画面比例下限（0.05%）。低于此值只是噪声或亚像素杂色。
MIN_COLOR_MODE_SHARE = 0.0005

# 一个对象区域必须覆盖的画面比例下限（0.05%）。与既有视觉管线的对象最小面积
# 口径一致，只是改为相对比例，因此与分辨率无关。
MIN_OBJECT_AREA_RATIO = 0.0005

# 颜色模式数量上限。**仅为限制计算量**，不是对世界对象数的假设：对象数量只受
# 最小可见面积约束，同一颜色模式可以贡献多个对象区域。
MAX_COLOR_MODES = 128

# 判定"场景周围"的最低占比：一个颜色模式覆盖超过半个画面，并且其区域一直延伸到
# 画面四边附近时，它是场景的包围面而不是一个对象。
SURROUND_MIN_SHARE = 0.5
# 边界余量：区域包围盒必须落在每条边 5% 以内，才算"延伸到画面边缘"。
# 这样即使画面边缘被一圈边框/装饰占据（背景本身不贴边），背景仍能被识别。
SURROUND_EDGE_MARGIN = 0.05

# 判定"画面框架/装饰"：区域包围盒几乎铺满整幅画面、但区域只占包围盒的一小部分
# （即它是环形/边框，而不是一块实心物体）。这类区域是画面的装饰，不随内容移动，
# 因此不计入前景对象。判据只用几何量，不含任何坐标或颜色常量。
FRAME_MIN_SPAN = 0.95
FRAME_MAX_FILL = 0.5

# 跨帧身份匹配的代价上限与各项权重。代价 = 签名距离 + 位置距离 + 面积差，
# 超过上限则判定为"身份未建立"，宁可给新 id 也不冒认。
MATCH_MAX_COST = 0.85
_MATCH_SIGNATURE_WEIGHT = 0.6
_MATCH_POSITION_WEIGHT = 1.0
_MATCH_AREA_WEIGHT = 0.4

# 外观签名维度（固定顺序，全部为有界数值）。
APPEARANCE_SIGNATURE_DIMENSIONS: Tuple[str, ...] = (
    "hue_cos", "hue_sin", "chroma", "lightness", "hue_peak_share", "luma",
)

# 判定"同族"的外观签名半径：签名距离不超过该值的对象视为同一族。
# 取值为签名空间中的绝对尺度，不含任何颜色名称或对象类别。
APPEARANCE_FAMILY_RADIUS = 0.8

# 一个族要给出朝向，其最显著成员与次显著成员的相对亮度差必须超过该值。
# 两个几乎一样亮的对象之间没有"谁指向谁"的依据，此时如实放弃，而不是随手定一个
# 方向（反向错误比放弃更危险）。
ORIENTATION_MIN_SALIENCE_GAP = 0.02

# 色相直方图分箱数（每个 30 度）。
_HUE_BINS = 12
# 低于该色度视为无彩色，色相不成立（置 0，避免"灰色被当成某个色相"）。
_ACHROMATIC_CHROMA = 2.0
# Lab 色度归一化尺度（a*/b* 的实际取值范围约 ±128）。
_CHROMA_SCALE = 128.0

_EIGHT_CONNECTIVITY = np.ones((3, 3), dtype=bool)

# sRGB → XYZ(D65) 与白点，均为固定标准常数，不含任何环境参数。
_SRGB_TO_XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375],
     [0.2126729, 0.7151522, 0.0721750],
     [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
# 相对亮度权重（用于"最亮/最显著"这一通用显著度，不涉及对象类别）。
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


# =====================================================================
# 数据结构
# =====================================================================

@dataclass(frozen=True)
class ObjectIdentityRecord:
    """一个对象区域的身份记录（冻结、可哈希）。

    字段全部是与环境无关的视觉量：
        identity_id          跨帧稳定 id
        appearance_signature 固定 6 维外观签名（见 ``APPEARANCE_SIGNATURE_DIMENSIONS``）
        centroid             质心，归一化到 [0, 1]
        area_ratio           面积 / 分析像素总数
        pixel_count          分析分辨率下的像素数
        bbox_pixels          像素包围盒 (x0, y0, x1, y1)
        bbox                 归一化包围盒 (x0, y0, x1, y1)
        hue_deg/chroma/lightness  Lab 均值换算出的色相、色度、明度
        luma                 区域平均相对亮度，[0, 1]
        color_code           该区域均值颜色所属的量化格 (L格, a格, b格)
        fill_ratio           区域像素数 / 包围盒像素数
        is_frame             是否为"画面框架/装饰"（铺满画面但填充率很低的环形）
        is_surround          是否为"场景周围"（背景）
        touches_border       是否触及画面边界
    """

    identity_id: int
    appearance_signature: Tuple[float, ...]
    centroid: Tuple[float, float]
    area_ratio: float
    pixel_count: int
    bbox_pixels: Tuple[int, int, int, int]
    bbox: Tuple[float, float, float, float]
    hue_deg: float
    chroma: float
    lightness: float
    luma: float
    color_code: Tuple[int, int, int]
    fill_ratio: float = 0.0
    is_frame: bool = False
    is_surround: bool = False
    touches_border: bool = False

    def signature_distance(self, other: "ObjectIdentityRecord") -> float:
        """两个对象的外观签名距离（欧氏，越小越"同族"）。"""
        return appearance_distance(self, other)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "identity_id": int(self.identity_id),
            "appearance_signature": [float(v) for v in self.appearance_signature],
            "centroid": [float(self.centroid[0]), float(self.centroid[1])],
            "area_ratio": float(self.area_ratio),
            "pixel_count": int(self.pixel_count),
            "bbox_pixels": [int(v) for v in self.bbox_pixels],
            "bbox": [float(v) for v in self.bbox],
            "hue_deg": float(self.hue_deg),
            "chroma": float(self.chroma),
            "lightness": float(self.lightness),
            "luma": float(self.luma),
            "color_code": [int(v) for v in self.color_code],
            "fill_ratio": float(self.fill_ratio),
            "is_frame": bool(self.is_frame),
            "is_surround": bool(self.is_surround),
            "touches_border": bool(self.touches_border),
        }


@dataclass(frozen=True)
class ObjectIdentityObservation:
    """一帧的对象身份观测（冻结、可哈希）。"""

    objects: Tuple[ObjectIdentityRecord, ...]
    frame_shape: Tuple[int, int]          # 原始帧 (H, W)
    analysis_shape: Tuple[int, int]       # 实际分析分辨率 (H, W)
    color_order: str
    color_mode_count: int
    next_identity_id: int
    surround_identity_id: Optional[int]
    version: str = "object_identity_v1"

    @property
    def foreground_objects(self) -> Tuple[ObjectIdentityRecord, ...]:
        """排除"场景周围"与"画面框架/装饰"之后的对象区域。

        顺序与 ``objects`` 相同（面积降序），因此是确定性的。
        """
        return tuple(obj for obj in self.objects
                     if not obj.is_surround and not obj.is_frame)

    @property
    def frame_objects(self) -> Tuple[ObjectIdentityRecord, ...]:
        """画面框架/装饰（铺满画面但填充率很低的环形区域）。"""
        return tuple(obj for obj in self.objects if obj.is_frame)

    @property
    def surround(self) -> Optional[ObjectIdentityRecord]:
        """场景周围（背景）记录，取其中面积最大者；没有则返回 ``None``。"""
        candidates = [obj for obj in self.objects if obj.is_surround]
        if not candidates:
            return None
        return max(candidates, key=lambda obj: (obj.area_ratio, obj.pixel_count))

    def object_by_id(self, identity_id: int) -> Optional[ObjectIdentityRecord]:
        """按跨帧 id 取记录；不存在时返回 ``None``。"""
        for obj in self.objects:
            if obj.identity_id == identity_id:
                return obj
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "frame_shape": [int(self.frame_shape[0]), int(self.frame_shape[1])],
            "analysis_shape": [int(self.analysis_shape[0]), int(self.analysis_shape[1])],
            "color_order": self.color_order,
            "color_mode_count": int(self.color_mode_count),
            "next_identity_id": int(self.next_identity_id),
            "surround_identity_id": self.surround_identity_id,
            "objects": [obj.to_dict() for obj in self.objects],
        }


# =====================================================================
# 输入校验与颜色空间
# =====================================================================

def _normalize_color_order(color_order: str) -> str:
    if not isinstance(color_order, str):
        raise ValueError("color_order 必须是 RGB / BGR / RGBA / BGRA 之一")
    normalized = color_order.strip().upper()
    if normalized not in {"RGB", "BGR", "RGBA", "BGRA"}:
        raise ValueError("color_order 必须是 RGB / BGR / RGBA / BGRA 之一")
    return normalized


def _validate_pixels(pixels: Any) -> np.ndarray:
    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels 必须是 numpy 数组")
    if pixels.ndim == 2:
        pass
    elif pixels.ndim == 3 and pixels.shape[2] in (3, 4):
        pass
    else:
        raise ValueError("pixels 必须是 HxW、HxWx3 或 HxWx4 的图像")
    if pixels.size == 0 or pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ValueError("pixels 不能是空图像")
    if pixels.dtype.kind == "f" and not np.isfinite(pixels).all():
        raise ValueError("pixels 含有非有限像素值")
    return pixels


def _to_rgb01(pixels: np.ndarray, color_order: str) -> np.ndarray:
    """按 ``color_order`` 把像素解释为 RGB 浮点数组，取值 [0, 1]。

    通道顺序由调用方声明，模块自身**不假设**任何固定顺序。二值/灰度输入被视作
    三通道相同的无彩色输入。
    """
    if pixels.ndim == 2:
        rgb = np.repeat(pixels.astype(np.float32)[:, :, None], 3, axis=2)
        if rgb.dtype == np.uint8:
            return rgb / 255.0
        top = float(rgb.max()) if rgb.size else 0.0
        return rgb if top <= 1.0 else rgb / 255.0

    data = pixels[:, :, :3]
    if color_order in ("RGB", "RGBA"):
        rgb = data.astype(np.float32)
    else:
        rgb = data[:, :, ::-1].astype(np.float32)
    if pixels.dtype == np.uint8:
        return rgb / 255.0
    top = float(rgb.max()) if rgb.size else 0.0
    return rgb if top <= 1.0 else rgb / 255.0


def _subsample(image: np.ndarray, max_side: int) -> np.ndarray:
    """长边超过 ``max_side`` 时按等距取样缩小；否则原样返回。

    这里用**最近邻取样**而不是块平均：块平均会在颜色边界处造出画面里原本不存在的
    中间色，这些中间色会被当成新的颜色模式，从而把一圈抗锯齿边缘误判成对象。
    取样只取真实存在的像素，因此颜色模式集合是画面颜色的子集。
    """
    height, width = int(image.shape[0]), int(image.shape[1])
    scale = min(1.0, float(max_side) / float(max(height, width)))
    if scale >= 1.0:
        return image
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    rows = np.minimum(
        np.floor(np.arange(new_h, dtype=np.float64) * height / new_h).astype(np.int64),
        height - 1)
    columns = np.minimum(
        np.floor(np.arange(new_w, dtype=np.float64) * width / new_w).astype(np.int64),
        width - 1)
    return np.ascontiguousarray(image[rows[:, None], columns[None, :]])


def _rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """sRGB [0,1] → CIE Lab（D65）。纯固定标准变换，无环境参数。"""
    rgb = np.clip(rgb01.astype(np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ _SRGB_TO_XYZ.T) / _WHITE_D65
    ratio = np.clip(xyz, 0.0, None)
    f = np.where(ratio > 0.008856, np.cbrt(ratio), 7.787 * ratio + 16.0 / 116.0)
    lightness = 116.0 * f[..., 1] - 16.0
    axis_a = 500.0 * (f[..., 0] - f[..., 1])
    axis_b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, axis_a, axis_b], axis=-1)


# =====================================================================
# 颜色模式发现
# =====================================================================

def _quantize_codes(lab: np.ndarray) -> np.ndarray:
    """Lab → 三维直方图格编号（确定性、无查表依赖）。"""
    indices = []
    for axis in range(3):
        step = _LAB_STEPS[axis]
        origin = _LAB_ORIGINS[axis]
        bins = _LAB_BINS[axis]
        raw = np.floor((lab[..., axis] - origin) / step)
        indices.append(np.clip(raw, 0, bins - 1).astype(np.int64))
    return (indices[0] * _AXIS_BINS + indices[1] * _LAB_BINS[2] + indices[2])


def _cell_center(code: int) -> Tuple[float, float, float]:
    """格编号 → 该格的 Lab 中心。"""
    l_index, rest = divmod(int(code), _AXIS_BINS)
    a_index, b_index = divmod(rest, _LAB_BINS[2])
    return (
        _LAB_ORIGINS[0] + (l_index + 0.5) * _LAB_STEPS[0],
        _LAB_ORIGINS[1] + (a_index + 0.5) * _LAB_STEPS[1],
        _LAB_ORIGINS[2] + (b_index + 0.5) * _LAB_STEPS[2],
    )


def _code_of_lab(lab: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """一个 Lab 均值 → 人类可读的量化格 (L格, a格, b格)。"""
    out = []
    for axis in range(3):
        raw = math.floor((lab[axis] - _LAB_ORIGINS[axis]) / _LAB_STEPS[axis])
        out.append(int(min(max(raw, 0), _LAB_BINS[axis] - 1)))
    return (out[0], out[1], out[2])


def _select_color_modes(counts: np.ndarray, min_pixels: int) -> List[int]:
    """按"计数降序 + 半径合并"选出颜色模式，返回格编号列表。

    先取计数最大的格作为模式中心，再把与它距离不超过合并半径的格全部吸收；
    然后取下一个未被吸收的格。计数降序保证结果与遍历顺序无关，同计数按格编号
    升序，因此完全确定。
    """
    occupied = np.nonzero(counts > 0)[0]
    if occupied.size == 0:
        return []
    order = occupied[np.argsort(-counts[occupied], kind="stable")]
    centers = np.asarray([_cell_center(int(code)) for code in occupied], dtype=np.float64)
    position_of_code = np.full(int(counts.size), -1, dtype=np.int64)
    position_of_code[occupied] = np.arange(int(occupied.size), dtype=np.int64)

    absorbed = np.zeros(int(occupied.size), dtype=bool)
    selected: List[int] = []
    for code in order:
        code = int(code)
        position = int(position_of_code[code])
        if absorbed[position]:
            continue
        if int(counts[code]) < min_pixels:
            # 计数已按降序排列，后面的格只会更小。
            break
        selected.append(code)
        distances = np.linalg.norm(centers - centers[position], axis=1)
        absorbed |= (distances <= COLOR_MODE_MERGE_RADIUS)
        if len(selected) >= MAX_COLOR_MODES:
            break
    return selected


def _assign_modes(lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """每个像素归到 Lab 距离最近的颜色模式。"""
    shape = lab.shape[:2]
    best = np.zeros(shape, dtype=np.int32)
    best_distance = np.full(shape, np.inf, dtype=np.float64)
    for index in range(int(centers.shape[0])):
        delta = lab - centers[index]
        distance = (delta * delta).sum(axis=2)
        closer = distance < best_distance
        best[closer] = index
        best_distance[closer] = distance[closer]
    return best


# =====================================================================
# 区域 → 身份记录
# =====================================================================

def _hue_components(axis_a: float, axis_b: float) -> Tuple[float, float, float]:
    """Lab 的 (a*, b*) → (色相角, 色相余弦, 色相正弦)。

    色度低于无彩色阈值时色相不成立，返回 (0, 0, 0)，避免把灰色误判为某个色相。
    """
    chroma = math.hypot(axis_a, axis_b)
    if chroma < _ACHROMATIC_CHROMA:
        return (0.0, 0.0, 0.0)
    hue = math.degrees(math.atan2(axis_b, axis_a)) % 360.0
    radians = math.radians(hue)
    return (hue, math.cos(radians), math.sin(radians))


def _hue_peak_share(hue_values: np.ndarray, pixel_total: int) -> float:
    """区域内色相直方图的峰值占比（0 表示无彩色或色相分散）。"""
    if pixel_total <= 0 or hue_values.size == 0:
        return 0.0
    bins = np.minimum((hue_values / (360.0 / _HUE_BINS)).astype(np.int64), _HUE_BINS - 1)
    histogram = np.bincount(bins, minlength=_HUE_BINS)
    return float(histogram.max()) / float(pixel_total)


def _build_record(
    component: np.ndarray,
    *,
    frame_lab: np.ndarray,
    frame_chroma: np.ndarray,
    frame_hue: np.ndarray,
    frame_rgb: np.ndarray,
    total_pixels: int,
    analysis_shape: Tuple[int, int],
) -> ObjectIdentityRecord:
    """一个连通区域 → 一条身份记录（``identity_id`` 先置 0，随后统一分配）。"""
    height, width = analysis_shape
    ys, xs = np.nonzero(component)
    area = int(ys.size)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    mean_lab = frame_lab[component].mean(axis=0)
    lightness = float(mean_lab[0])
    axis_a = float(mean_lab[1])
    axis_b = float(mean_lab[2])
    hue, hue_cos, hue_sin = _hue_components(axis_a, axis_b)
    chroma = math.hypot(axis_a, axis_b)

    chromatic = frame_chroma[component] >= _ACHROMATIC_CHROMA
    peak_share = _hue_peak_share(frame_hue[component][chromatic], area)

    mean_rgb = frame_rgb[component].mean(axis=0)
    luma = float(np.clip(float(mean_rgb @ _LUMA_WEIGHTS), 0.0, 1.0))

    signature = (
        float(hue_cos),
        float(hue_sin),
        float(min(chroma / _CHROMA_SCALE, 1.0)),
        float(min(max(lightness / 100.0, 0.0), 1.0)),
        float(min(max(peak_share, 0.0), 1.0)),
        luma,
    )

    touches_border = bool(x0 <= 0 or y0 <= 0 or x1 >= width - 1 or y1 >= height - 1)
    bbox_area = max((x1 - x0 + 1) * (y1 - y0 + 1), 1)
    fill_ratio = float(area) / float(bbox_area)
    span_x = float(x1 - x0 + 1) / float(width)
    span_y = float(y1 - y0 + 1) / float(height)
    is_frame = bool(span_x >= FRAME_MIN_SPAN and span_y >= FRAME_MIN_SPAN
                    and fill_ratio < FRAME_MAX_FILL)
    return ObjectIdentityRecord(
        identity_id=0,
        appearance_signature=signature,
        centroid=(float((xs.mean() + 0.5) / width), float((ys.mean() + 0.5) / height)),
        area_ratio=float(area) / float(max(total_pixels, 1)),
        pixel_count=area,
        bbox_pixels=(x0, y0, x1, y1),
        bbox=(float(x0) / width, float(y0) / height,
              float(x1 + 1) / width, float(y1 + 1) / height),
        hue_deg=float(hue),
        chroma=float(chroma),
        lightness=lightness,
        luma=luma,
        color_code=_code_of_lab((lightness, axis_a, axis_b)),
        fill_ratio=fill_ratio,
        is_frame=is_frame,
        is_surround=False,
        touches_border=touches_border,
    )


# =====================================================================
# 跨帧身份匹配
# =====================================================================

def appearance_distance(left: ObjectIdentityRecord, right: ObjectIdentityRecord) -> float:
    """两个对象的外观签名距离（欧氏）。"""
    if not isinstance(left, ObjectIdentityRecord) or not isinstance(right, ObjectIdentityRecord):
        raise TypeError("appearance_distance 只接受 ObjectIdentityRecord")
    first = np.asarray(left.appearance_signature, dtype=np.float64)
    second = np.asarray(right.appearance_signature, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError("外观签名维度不一致，无法比较")
    return float(np.linalg.norm(first - second))


def _match_cost(
    current: ObjectIdentityRecord,
    previous: ObjectIdentityRecord,
    frame_shape: Tuple[int, int],
) -> float:
    """当前记录与上一帧记录的匹配代价（越小越像同一个对象）。"""
    signature = appearance_distance(current, previous)
    width = max(float(frame_shape[1]), 1.0)
    height = max(float(frame_shape[0]), 1.0)
    dx = (current.centroid[0] - previous.centroid[0]) * width
    dy = (current.centroid[1] - previous.centroid[1]) * height
    position = math.hypot(dx, dy) / max(math.hypot(width, height), 1e-9)
    denominator = max(current.area_ratio, previous.area_ratio, 1e-9)
    area = abs(current.area_ratio - previous.area_ratio) / denominator
    return (_MATCH_SIGNATURE_WEIGHT * signature
            + _MATCH_POSITION_WEIGHT * position
            + _MATCH_AREA_WEIGHT * area)


def _match_previous(
    records: Sequence[ObjectIdentityRecord],
    previous: ObjectIdentityObservation,
    frame_shape: Tuple[int, int],
) -> Dict[int, int]:
    """确定性贪心匹配：返回 {当前下标: 继承的 id}。"""
    candidates: List[Tuple[float, int, int]] = []
    for index, record in enumerate(records):
        for previous_index, old in enumerate(previous.objects):
            candidates.append((_match_cost(record, old, frame_shape), index, previous_index))
    candidates.sort()
    used_current: set = set()
    used_previous: set = set()
    matched: Dict[int, int] = {}
    for cost, index, previous_index in candidates:
        if cost > MATCH_MAX_COST:
            break
        if index in used_current or previous_index in used_previous:
            continue
        used_current.add(index)
        used_previous.add(previous_index)
        matched[index] = int(previous.objects[previous_index].identity_id)
    return matched


# =====================================================================
# 主入口
# =====================================================================

def encode_object_identity(
    pixels: np.ndarray,
    *,
    color_order: str = "BGRA",
    max_side: int = DEFAULT_ANALYSIS_SIDE,
    previous: Optional[ObjectIdentityObservation] = None,
) -> ObjectIdentityObservation:
    """把一帧像素编码为对象身份观测。

    Args:
        pixels: HxW、HxWx3 或 HxWx4 的像素数组，通道顺序由 ``color_order`` 声明。
        color_order: ``RGB`` / ``BGR`` / ``RGBA`` / ``BGRA`` 之一。
        max_side: 分析分辨率长边上限（块平均下采样，确定性）。
        previous: 上一帧的观测。传入时对象 id 会跨帧匹配；不传时本函数是纯函数，
            同一帧多次调用结果完全一致。

    Returns:
        ``ObjectIdentityObservation``：对象记录按面积降序排列，包含至少 3 个对象
        （只要画面里真有那么多可见区域），对象数量本身不设上限。

    Raises:
        ValueError: 空图像、未知通道顺序、非正数 ``max_side``。
        TypeError: 非 numpy 数组、``previous`` 类型错误。
    """
    order = _normalize_color_order(color_order)
    data = _validate_pixels(pixels)
    if isinstance(max_side, bool) or not isinstance(max_side, (int, np.integer)):
        raise ValueError("max_side 必须是正整数")
    if int(max_side) <= 0:
        raise ValueError("max_side 必须是正整数")
    if previous is not None and not isinstance(previous, ObjectIdentityObservation):
        raise TypeError("previous 必须是 ObjectIdentityObservation 或 None")

    frame_shape = (int(data.shape[0]), int(data.shape[1]))
    rgb = _subsample(_to_rgb01(data, order), int(max_side))
    analysis_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
    total_pixels = int(analysis_shape[0] * analysis_shape[1])

    lab = _rgb_to_lab(rgb)
    chroma_map = np.hypot(lab[..., 1], lab[..., 2])
    hue_map = np.mod(np.degrees(np.arctan2(lab[..., 2], lab[..., 1])), 360.0)

    codes = _quantize_codes(lab)
    counts = np.bincount(codes.reshape(-1), minlength=_CELL_COUNT)
    min_mode_pixels = max(1, int(round(MIN_COLOR_MODE_SHARE * total_pixels)))
    mode_codes = _select_color_modes(counts, min_mode_pixels)
    if not mode_codes:
        return ObjectIdentityObservation(
            objects=(), frame_shape=frame_shape, analysis_shape=analysis_shape,
            color_order=order, color_mode_count=0, next_identity_id=1,
            surround_identity_id=None)

    centers = np.asarray([_cell_center(code) for code in mode_codes], dtype=np.float64)
    assignment = _assign_modes(lab, centers)

    min_area_pixels = max(1, int(round(MIN_OBJECT_AREA_RATIO * total_pixels)))
    drafts: List[ObjectIdentityRecord] = []
    mode_of_draft: List[int] = []
    mode_share: Dict[int, float] = {}
    mode_span: Dict[int, Tuple[int, int, int, int]] = {}
    for mode_index in range(len(mode_codes)):
        mask = assignment == mode_index
        if int(mask.sum()) < min_area_pixels:
            continue
        labels, label_count = ndimage.label(mask, structure=_EIGHT_CONNECTIVITY)
        for label in range(1, int(label_count) + 1):
            component = labels == label
            if int(component.sum()) < min_area_pixels:
                continue
            record = _build_record(
                component, frame_lab=lab, frame_chroma=chroma_map, frame_hue=hue_map,
                frame_rgb=rgb, total_pixels=total_pixels, analysis_shape=analysis_shape)
            drafts.append(record)
            mode_of_draft.append(mode_index)
            mode_share[mode_index] = mode_share.get(mode_index, 0.0) + record.area_ratio
            if mode_index in mode_span:
                x0, y0, x1, y1 = mode_span[mode_index]
                bx0, by0, bx1, by1 = record.bbox_pixels
                mode_span[mode_index] = (min(x0, bx0), min(y0, by0),
                                         max(x1, bx1), max(y1, by1))
            else:
                mode_span[mode_index] = record.bbox_pixels

    # "场景周围"：占比最大的颜色模式，若它覆盖超过半个画面、且其区域一直延伸到
    # 画面四边附近，则它就是场景的包围面。要求"延伸到边缘"是为了不把画面中央的
    # 大物体误判成背景；用 5% 余量是为了容忍画面边缘的边框装饰。
    surround_mode: Optional[int] = None
    if mode_share:
        best_mode = min(mode_share, key=lambda m: (-mode_share[m], m))
        if mode_share[best_mode] > SURROUND_MIN_SHARE:
            x0, y0, x1, y1 = mode_span[best_mode]
            margin_x = SURROUND_EDGE_MARGIN * analysis_shape[1]
            margin_y = SURROUND_EDGE_MARGIN * analysis_shape[0]
            reaches_edges = (
                x0 <= margin_x and y0 <= margin_y
                and x1 >= analysis_shape[1] - 1 - margin_x
                and y1 >= analysis_shape[0] - 1 - margin_y)
            if reaches_edges:
                surround_mode = best_mode

    decorated = [
        replace(record, is_surround=(surround_mode is not None and mode_index == surround_mode))
        for record, mode_index in zip(drafts, mode_of_draft)]

    # 场景参考色：场景周围中面积最大的那条记录的颜色；没有场景周围时用最大的记录。
    surround_records = [record for record in decorated if record.is_surround]
    if surround_records:
        anchor = max(surround_records,
                     key=lambda r: (r.area_ratio, r.pixel_count, r.color_code))
    elif decorated:
        anchor = max(decorated, key=lambda r: (r.area_ratio, r.pixel_count, r.color_code))
    else:
        anchor = None
    reference = _lab_of(anchor) if anchor is not None else None

    # 确定性排序：先是真实对象，再是画面框架，最后是场景周围；同类内按显著度
    # （亮度优先）降序，再按颜色码、像素数。按显著度而不是面积排序，是为了让
    # 同一场景在相邻帧里占据同样的位置——否则对象在画面里换个方位，槽位就会
    # 互换，取"前几个对象"的观察量就会被槽位错位淹没。
    order_index = sorted(
        range(len(decorated)),
        key=lambda i: (decorated[i].is_surround, decorated[i].is_frame,
                       _salience_key(decorated[i], reference),
                       decorated[i].color_code, decorated[i].pixel_count))
    ordered = [decorated[i] for i in order_index]

    # 身份 id：有上一帧则匹配继承，没有则按确定性顺序从 1 开始编号。
    if previous is None:
        matched: Dict[int, int] = {}
        next_id = 1
    else:
        matched = _match_previous(ordered, previous, frame_shape)
        next_id = max(int(previous.next_identity_id), 1)

    records: List[ObjectIdentityRecord] = []
    for index, record in enumerate(ordered):
        if index in matched:
            identity_id = matched[index]
        else:
            identity_id = next_id
            next_id += 1
        records.append(replace(record, identity_id=int(identity_id)))

    surround_identity_id = None
    for record in records:
        if record.is_surround:
            surround_identity_id = int(record.identity_id)
            break

    return ObjectIdentityObservation(
        objects=tuple(records),
        frame_shape=frame_shape,
        analysis_shape=analysis_shape,
        color_order=order,
        color_mode_count=len(mode_codes),
        next_identity_id=int(next_id),
        surround_identity_id=surround_identity_id,
    )


# =====================================================================
# 通用几何关系
# =====================================================================

def most_salient_object(
    observation: ObjectIdentityObservation,
) -> Optional[ObjectIdentityRecord]:
    """前景中最显著的对象。

    显著度以**亮度**为主（对象自身的绝对属性，与背景无关），中心—周围对比只作为
    同亮度时的次序，再依次比较面积、id。全部是通用视觉量，不涉及任何对象类别或
    名称。``foreground_objects`` 本身已按同一规则排序，因此这就是第一条前景记录。
    """
    objects = observation.foreground_objects
    if not objects:
        return None
    reference = _reference_colour(observation)
    return min(objects, key=lambda record: _salience_key(record, reference))


def _lab_of(record: ObjectIdentityRecord) -> Tuple[float, float, float]:
    """记录的颜色均值 → (L*, a*, b*)。"""
    radians = math.radians(record.hue_deg)
    return (record.lightness,
            record.chroma * math.cos(radians),
            record.chroma * math.sin(radians))


def _reference_colour(
    observation: ObjectIdentityObservation,
) -> Optional[Tuple[float, float, float]]:
    """场景参考色：场景周围的颜色，没有则取面积最大区域的颜色。"""
    surround = observation.surround
    if surround is not None:
        return _lab_of(surround)
    if observation.objects:
        largest = max(observation.objects,
                      key=lambda obj: (obj.area_ratio, obj.pixel_count))
        return _lab_of(largest)
    return None


def _salience_key(
    record: ObjectIdentityRecord,
    reference: Optional[Tuple[float, float, float]],
) -> Tuple[float, float, float, int]:
    """显著度排序键（越小越显著）。

    **亮度优先**：亮度是对象自身的绝对属性，与背景无关，因此"哪一个更亮"在
    深浅两种背景下都一致；中心—周围对比只作为同亮度时的次序，避免背景一变、
    指向端就跟着翻转。
    """
    if reference is None:
        contrast = 0.0
    else:
        lab = _lab_of(record)
        contrast = math.dist(lab, reference)
    return (-record.luma, -contrast, -record.area_ratio, record.identity_id)


def _appearance_families(
    objects: Sequence[ObjectIdentityRecord],
) -> List[List[ObjectIdentityRecord]]:
    """按外观签名半径把对象分成若干"族"（确定性：按给定顺序播种）。"""
    assigned = [False] * len(objects)
    families: List[List[ObjectIdentityRecord]] = []
    for index, seed in enumerate(objects):
        if assigned[index]:
            continue
        assigned[index] = True
        family = [seed]
        for other in range(index + 1, len(objects)):
            if assigned[other]:
                continue
            if appearance_distance(seed, objects[other]) <= APPEARANCE_FAMILY_RADIUS:
                assigned[other] = True
                family.append(objects[other])
        families.append(family)
    return families


def estimate_orientation(
    observation: ObjectIdentityObservation,
) -> Optional[Tuple[float, float]]:
    """由前景对象的通用几何关系估计朝向（单位方向向量）。

    判据（不含任何对象名称）：
      1. 按外观签名半径把前景对象分成"同族"集合，只保留成员数 ≥ 2 的族；
      2. 族内按显著度排序，取最显著的两个成员；两者相对亮度差必须超过
         ``ORIENTATION_MIN_SALIENCE_GAP``，否则这一族没有"谁指向谁"的依据；
      3. 方向定义为"最显著成员质心 − 次显著成员质心"，并按原始帧的像素尺度
         归一化为单位向量，因此与画面纵横比无关。

    多个族同时可用时，取**亮度差最大**的族（族内不对称性最明确）；亮度差相同则
    取族内平均签名距离更小者，再相同取族内最小 id 更小者。

    Returns:
        ``(dx, dy)`` 单位向量，``dy`` 向下为正（与像素坐标一致）；没有同族对象、
        族内两成员亮度相同、前景少于 2 个或两对象质心重合时返回 ``None``。
    """
    if not isinstance(observation, ObjectIdentityObservation):
        raise TypeError("estimate_orientation 只接受 ObjectIdentityObservation")
    objects = observation.foreground_objects
    if len(objects) < 2:
        return None
    reference = _reference_colour(observation)

    best_key: Optional[Tuple[float, float, int]] = None
    best_pair: Optional[Tuple[ObjectIdentityRecord, ObjectIdentityRecord]] = None
    for family in _appearance_families(objects):
        if len(family) < 2:
            continue
        ranked = sorted(
            family,
            key=lambda record: (_salience_key(record, reference), record.identity_id))
        pointer, tail = ranked[0], ranked[1]
        gap = float(pointer.luma) - float(tail.luma)
        if gap < ORIENTATION_MIN_SALIENCE_GAP:
            continue
        spread = []
        for i in range(len(family)):
            for j in range(i + 1, len(family)):
                spread.append(appearance_distance(family[i], family[j]))
        key = (-gap, float(sum(spread) / len(spread)),
               min(int(member.identity_id) for member in family))
        if best_key is not None and key >= best_key:
            continue
        best_key = key
        best_pair = (pointer, tail)
    if best_pair is None:
        return None

    pointer, tail = best_pair
    width = max(float(observation.frame_shape[1]), 1.0)
    height = max(float(observation.frame_shape[0]), 1.0)
    dx = (pointer.centroid[0] - tail.centroid[0]) * width
    dy = (pointer.centroid[1] - tail.centroid[1]) * height
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        return None
    return (float(dx / norm), float(dy / norm))


class ObjectIdentityTracker:
    """按帧顺序维护对象身份的轻量包装。

    它只保存上一帧的观测，因此不引入任何时间源；``reset`` 之后行为与全新实例一致。
    """

    def __init__(self, *, color_order: str = "BGRA",
                 max_side: int = DEFAULT_ANALYSIS_SIDE) -> None:
        self.color_order = _normalize_color_order(color_order)
        if isinstance(max_side, bool) or not isinstance(max_side, (int, np.integer)) or int(max_side) <= 0:
            raise ValueError("max_side 必须是正整数")
        self.max_side = int(max_side)
        self._previous: Optional[ObjectIdentityObservation] = None

    @property
    def previous(self) -> Optional[ObjectIdentityObservation]:
        return self._previous

    def reset(self) -> None:
        self._previous = None

    def observe(self, pixels: np.ndarray) -> ObjectIdentityObservation:
        observation = encode_object_identity(
            pixels, color_order=self.color_order, max_side=self.max_side,
            previous=self._previous)
        self._previous = observation
        return observation
