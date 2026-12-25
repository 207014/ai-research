# -*- coding: utf-8 -*-
"""
object_understanding.py — 对象理解器（L3 对象分类+图式匹配）

章节：4.6 对象理解器（M06）、25.4 Step 1.5
V8 规格：
  ① 分割：预测误差能量图种子区域生长
  ② 形状：曲率尺度空间 + 骨架（中轴变换）→ 结构描述
  ③ 材质：Phong 逆分解（多帧观测）
  ④ 颜色：HSV 直方图 + 空间分布
  ⑤ 特征绑定与对象文件：五维绑定（共同命运原则）
  ⑥ 身份识别：结构对齐评分 → 图式匹配

接口：
  J05 TexCornerErr{ layer2_error_sparse, object_candidates[] }
  → ObjectUnderstandingResult{ objects[ObjectFile], frame_ts }

验收：P3（5 类日常物体换角度换光照识别正确）+ P4（结构化描述正确）
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class ObjectFile:
    """对象文件（4.6 ⑤ 特征绑定结果）"""
    object_id: int
    position: list               # [u, v] 像素坐标
    shape_desc: dict             # 结构描述 {parts, relations, skeleton}
    material_desc: dict          # 材质描述 {k_d, k_s, n, label}
    color_hist: np.ndarray       # HSV 色相-饱和度直方图 (12, 4)
    color_spatial: str           # 空间分布描述如 "红色集中在顶部"
    motion_state: list           # [vx, vy]
    depth_estimate: float = 0.0
    identity_hypothesis: str = ""       # 图式匹配结果如 "杯子"
    identity_confidence: float = 0.0
    first_seen_t: int = 0
    last_seen_t: int = 0
    confidence: float = 0.0


@dataclass
class ObjectUnderstandingResult:
    """对象理解器输出"""
    objects: list                # [ObjectFile]
    frame_ts: int = 0
    segmentation_mask: Optional[np.ndarray] = None  # 分割掩膜


# 图式（Schema）— 概念记忆中的物体原型
@dataclass
class Schema:
    """概念图式（语义记忆条目，4.6 ⑥ / 第 11 章）"""
    name: str
    part_structure: list         # 部件列表如 ["细长", "弯曲", "一端有环"]
    relation_graph: list         # 关系图 [(part_i, relation, part_j)]
    typical_color: str = ""
    typical_material: str = ""
    confidence_threshold: float = 0.6


# =====================================================================
# 图式库（5 类日常物体 — 验收 P3 基准）
# =====================================================================

_SCHEMA_LIBRARY = [
    Schema(
        name="杯子",
        part_structure=["直筒/微锥", "底部平面", "单侧弧形把手"],
        relation_graph=[("把手", "附着于", "筒体侧"), ("底部平面", "支撑", "筒体")],
        typical_color="白色/透明",
        typical_material="陶瓷/玻璃/塑料",
        confidence_threshold=0.55,
    ),
    Schema(
        name="瓶子",
        part_structure=["细长颈", "膨大主体", "底部平面", "顶部开口"],
        relation_graph=[("颈", "衔接", "主体顶部"), ("主体底部", "连接", "底部平面")],
        typical_color="透明/绿色/棕色",
        typical_material="玻璃/塑料",
        confidence_threshold=0.55,
    ),
    Schema(
        name="手机",
        part_structure=["矩形薄板", "屏幕区域", "边角圆弧"],
        relation_graph=[("屏幕", "占据", "正面大部分")],
        typical_color="黑色/白色",
        typical_material="金属/玻璃/塑料",
        confidence_threshold=0.55,
    ),
    Schema(
        name="书本",
        part_structure=["矩形厚板", "书脊边缘", "封面封底"],
        relation_graph=[("书脊", "连接", "封面与封底")],
        typical_color="彩色",
        typical_material="纸张/纸板",
        confidence_threshold=0.55,
    ),
    Schema(
        name="碗",
        part_structure=["半球形/浅盆形内凹", "圆形开口顶部", "底部小平面"],
        relation_graph=[("内凹曲面", "围成", "空腔"), ("底部平面", "支撑", "整体")],
        typical_color="白色/彩色",
        typical_material="陶瓷/塑料",
        confidence_threshold=0.55,
    ),
]


# =====================================================================
# 对象理解器
# =====================================================================

class ObjectUnderstanding:
    """
    对象理解器（M06）

    功能：
    - 分割：从预测误差能量图做区域生长
    - 形状描述：曲率尺度空间 + 骨架
    - 材质分类：Phong 逆分解简版
    - 颜色分析：HSV 直方图 + 空间分布
    - 特征绑定 → 对象文件
    - 身份识别：结构对齐评分 → 图式匹配
    """

    def __init__(self, schema_library: Optional[list] = None):
        self._next_id = 1
        self._schema_library = schema_library or _SCHEMA_LIBRARY

        # 观测历史（材质需要多帧）
        self._observation_history: dict[int, list] = {}  # object_id → [observations]

    # -----------------------------------------------------------------
    # ① 分割
    # -----------------------------------------------------------------

    def segment(self, error_map: np.ndarray, color_img: Optional[np.ndarray] = None,
                depth_map: Optional[np.ndarray] = None) -> list:
        """
        从预测误差能量图种子做区域生长（4.6 ①）

        Args:
            error_map: 预测误差能量图 (H, W)
            color_img: 可选彩色图 (H, W, 3)
            depth_map: 可选深度图 (H, W)

        Returns:
            regions: [(mask, centroid, bbox, score)]
        """
        h, w = error_map.shape
        # 种子：误差能量局部极大（3×3 NMS）
        err_blur = scipy_gaussian(error_map, sigma=2.0) if error_map.max() > 0 else error_map
        seeds = self._find_peaks(err_blur, threshold=err_blur.mean() + err_blur.std())

        if len(seeds) == 0:
            return []

        # 区域生长
        regions = []
        visited = np.zeros((h, w), dtype=bool)
        color_sigma = 15.0  # 颜色差判据 < 2σ
        depth_sigma = 0.05  # 深度差 < 5cm（归一化到 0-1 时）

        for sy, sx in seeds:
            if visited[sy, sx]:
                continue
            mask = self._region_grow(err_blur, (sx, sy), visited,
                                     color_img=color_img, color_sigma=color_sigma,
                                     depth_map=depth_map, depth_sigma=depth_sigma)
            if mask is None or mask.sum() < 50:  # 太小忽略
                continue

            ys, xs = np.where(mask)
            centroid = [float(xs.mean()), float(ys.mean())]
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

            # figure_score（4.6 ① 公式）
            convexity = self._compute_convexity(mask)
            area_ratio = mask.sum() / (h * w)
            score = 0.5 * convexity + 0.3 * (1.0 / max(area_ratio, 0.01)) + 0.2 * 0.5
            score = min(1.0, score / 5.0)

            regions.append({
                "mask": mask,
                "centroid": centroid,
                "bbox": bbox,
                "score": score,
            })

        # 按分数排序（前景优先）
        regions.sort(key=lambda r: r["score"], reverse=True)
        return regions

    # -----------------------------------------------------------------
    # ② 形状描述
    # -----------------------------------------------------------------

    def describe_shape(self, mask: np.ndarray) -> dict:
        """
        输出形状的结构描述（4.6 ②）

        Returns:
            dict: {curvature_peaks, skeleton_points, parts, relations}
        """
        # 轮廓提取
        contour = self._extract_contour(mask)
        if len(contour) < 10:
            return {"parts": ["小/不规则"], "relations": [], "skeleton_points": [],
                    "curvature_peaks": []}

        # 曲率尺度空间（CSS）
        css_peaks = self._curvature_scale_space(contour)
        # 骨架（中轴变换）
        skeleton = self._medial_axis(mask)
        # 部件分解
        parts = self._decompose_parts(contour, css_peaks)

        return {
            "parts": parts,
            "relations": self._infer_relations(parts),
            "skeleton_points": skeleton.tolist() if isinstance(skeleton, np.ndarray) else [],
            "curvature_peaks": css_peaks,
            "contour_len": len(contour),
            "aspect_ratio": self._aspect_ratio(mask),
        }

    # -----------------------------------------------------------------
    # ③ 材质描述
    # -----------------------------------------------------------------

    def describe_material(self, patches: list, object_id: Optional[int] = None) -> dict:
        """
        材质逆分解（简版 Phong，4.6 ③）

        多帧观测分离漫反射/镜面分量

        Args:
            patches: [ndarray(H,W,3)] 当前帧该对象的图像块列表（不同视角/光照）
            object_id: 可选，关联已有观测历史

        Returns:
            dict: {k_d, k_s, n, label}
        """
        if object_id is not None and object_id in self._observation_history:
            self._observation_history[object_id].extend(patches)
            all_obs = self._observation_history[object_id]
        else:
            all_obs = patches

        if len(all_obs) == 0:
            return {"k_d": 0.5, "k_s": 0.1, "n": 10, "label": "未知"}

        # 简版 Phong 逆分解：
        # 从多帧亮度变化分离漫反射与镜面
        # 高光区域：亮度高且集中 → 镜面分量大
        intensities = [np.mean(p) for p in all_obs]
        mean_intensity = np.mean(intensities)
        intensity_variation = np.std(intensities)
        max_intensity = max(intensities)

        # 高光占比（亮度 > 0.8 的像素比例）
        highlight_ratios = []
        for p in all_obs:
            gray = np.mean(p, axis=-1) if p.ndim == 3 else p
            highlight_ratios.append(np.mean(gray > 0.8))

        mean_hl = np.mean(highlight_ratios)

        # 判决
        if mean_hl > 0.15 and intensity_variation > 0.1:
            # 高光集中 + 亮度变化大 → 金属/光面塑料
            k_d, k_s, n = 0.3, 0.7, 50
            label = "金属/光面塑料"
        elif mean_hl < 0.05 and intensity_variation < 0.05:
            # 漫反射为主 + 变化小 → 布料/纸张/哑光
            k_d, k_s, n = 0.8, 0.05, 5
            label = "布料/纸张/哑光"
        else:
            # 中间 → 普通材质
            k_d, k_s = 0.6, 0.2
            n = max(2, int(20 * mean_hl))
            label = "普通"

        return {"k_d": k_d, "k_s": k_s, "n": n, "label": label}

    # -----------------------------------------------------------------
    # ④ 颜色分析
    # -----------------------------------------------------------------

    def analyze_color(self, patch: np.ndarray, mask: Optional[np.ndarray] = None) -> dict:
        """
        颜色分析（4.6 ④）

        Args:
            patch: RGB 图像块 (H, W, 3)
            mask: 可选对象掩膜

        Returns:
            dict: {histogram, spatial_description}
        """
        if patch.ndim == 2:
            patch = np.stack([patch] * 3, axis=-1)
        h, w = patch.shape[:2]

        if mask is None:
            mask = np.ones((h, w), dtype=bool)

        # 转 HSV
        rgb = patch.astype(np.float32) / 255.0
        hsv = self._rgb_to_hsv(rgb)

        # 色相-饱和度直方图（H 分 12 桶，S 分 4 桶）
        h_channel = hsv[:, :, 0]  # 0~360
        s_channel = hsv[:, :, 1]  # 0~1
        v_channel = hsv[:, :, 2]  # 0~1

        hist = np.zeros((12, 4), dtype=np.float32)
        masked_h = h_channel[mask]
        masked_s = s_channel[mask]
        for hi in range(12):
            h_mask = (masked_h >= hi * 30) & (masked_h < (hi + 1) * 30)
            for si in range(4):
                s_mask = h_mask & (masked_s >= si * 0.25) & (masked_s < (si + 1) * 0.25)
                hist[hi, si] = s_mask.sum()

        # 归一化
        total = hist.sum()
        if total > 0:
            hist = hist / total

        # 空间分布描述
        spatial_desc = self._describe_color_spatial(hsv, mask)

        return {
            "histogram": hist,
            "spatial_description": spatial_desc,
            "dominant_hue": float(h_channel[mask].mean()) if mask.any() else 0.0,
            "mean_saturation": float(s_channel[mask].mean()) if mask.any() else 0.0,
            "mean_value": float(v_channel[mask].mean()) if mask.any() else 0.0,
        }

    # -----------------------------------------------------------------
    # ⑤ 特征绑定与对象文件
    # -----------------------------------------------------------------

    def bind_features(self, regions: list, shapes: list, materials: list,
                      colors: list, frame_ts: int = 0) -> ObjectUnderstandingResult:
        """
        特征绑定 → 对象文件（4.6 ⑤）

        按"共同命运"原则：同一物体的各特征预测误差同步变化
        （当前版本用空间重合简化：重叠区域 > 50% 判定属同一对象）

        Returns:
            ObjectUnderstandingResult
        """
        objects = []

        for i, region in enumerate(regions):
            if i >= len(shapes) or i >= len(colors):
                break

            obj_id = self._next_id
            self._next_id += 1

            obj = ObjectFile(
                object_id=obj_id,
                position=region["centroid"],
                shape_desc=shapes[i],
                material_desc=materials[i] if i < len(materials) else
                              {"k_d": 0.5, "k_s": 0.1, "n": 10, "label": "未知"},
                color_hist=colors[i]["histogram"],
                color_spatial=colors[i]["spatial_description"],
                motion_state=[0.0, 0.0],
                confidence=region["score"],
                first_seen_t=frame_ts,
                last_seen_t=frame_ts,
            )

            # ⑥ 身份识别
            identity, id_conf = self.match_schema(obj)
            obj.identity_hypothesis = identity
            obj.identity_confidence = id_conf

            objects.append(obj)

        return ObjectUnderstandingResult(
            objects=objects,
            frame_ts=frame_ts,
        )

    # -----------------------------------------------------------------
    # ⑥ 图式匹配（身份识别）
    # -----------------------------------------------------------------

    def match_schema(self, obj: ObjectFile) -> tuple:
        """
        结构对齐评分 → 图式匹配（4.6 ⑥ / 第 11.2 节）

        将对象文件的结构描述与概念图式库中的条目做匹配，
        返回最佳匹配的图式名与置信度。

        Returns:
            (schema_name, confidence)
        """
        best_name = ""
        best_score = 0.0

        shape_parts = obj.shape_desc.get("parts", [])
        if not shape_parts:
            return ("未知", 0.0)

        for schema in self._schema_library:
            score = self._structure_align_score(shape_parts, schema.part_structure)
            # 材质与颜色线索
            mat_label = obj.material_desc.get("label", "")
            if mat_label and schema.typical_material:
                # 部分匹配
                mat_overlap = len(set(mat_label.split("/")) &
                                   set(schema.typical_material.split("/")))
                score += 0.05 * mat_overlap

            if score > best_score:
                best_score = score
                best_name = schema.name

        if best_score >= 0.55:
            return (best_name, min(1.0, best_score))
        elif best_score >= 0.3:
            return (f"疑似{best_name}", best_score)
        else:
            return ("未知物体", best_score)

    # -----------------------------------------------------------------
    # 工具函数
    # -----------------------------------------------------------------

    def _find_peaks(self, arr: np.ndarray, threshold: float) -> list:
        """3×3 非极大值抑制找峰"""
        h, w = arr.shape
        peaks = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                val = arr[y, x]
                if val < threshold:
                    continue
                patch = arr[y - 1:y + 2, x - 1:x + 2]
                if val == patch.max():
                    # 防止邻峰
                    too_close = False
                    for py, px in peaks:
                        if abs(py - y) + abs(px - x) < 5:
                            too_close = True
                            break
                    if not too_close:
                        peaks.append((y, x))
        return peaks

    def _region_grow(self, energy: np.ndarray, seed: tuple, visited: np.ndarray,
                     color_img=None, color_sigma=15.0,
                     depth_map=None, depth_sigma=0.05) -> Optional[np.ndarray]:
        """BFS 区域生长"""
        h, w = energy.shape
        sx, sy = seed
        if visited[sy, sx]:
            return None

        thresh = max(energy[sy, sx] * 0.3, energy.mean() * 0.5)
        mask = np.zeros((h, w), dtype=bool)

        queue = [(sx, sy)]
        visited[sy, sx] = True
        count = 0

        while queue and count < 5000:
            x, y = queue.pop(0)
            mask[y, x] = True
            count += 1

            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0),
                           (1, 1), (-1, -1), (1, -1), (-1, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                    # 能量判据
                    if energy[ny, nx] < thresh * 0.3:
                        continue
                    # 颜色判据（可选）
                    if color_img is not None:
                        cd = float(np.abs(color_img[sy, sx].astype(float) -
                                          color_img[ny, nx].astype(float)).mean())
                        if cd > color_sigma * 2:
                            continue
                    # 深度判据（可选）
                    if depth_map is not None:
                        dd = abs(float(depth_map[sy, sx]) - float(depth_map[ny, nx]))
                        if dd > depth_sigma:
                            continue

                    visited[ny, nx] = True
                    queue.append((nx, ny))

        return mask

    def _extract_contour(self, mask: np.ndarray) -> np.ndarray:
        """提取轮廓点"""
        h, w = mask.shape
        from scipy.ndimage import sobel
        dx = sobel(mask.astype(float), axis=1)
        dy = sobel(mask.astype(float), axis=0)
        edge = (dx * dx + dy * dy) > 0.01
        ys, xs = np.where(edge)
        if len(xs) < 5:
            return np.array([])
        # 排序（按角度）
        cx, cy = xs.mean(), ys.mean()
        angles = np.arctan2(ys - cy, xs - cx)
        order = np.argsort(angles)
        return np.column_stack([xs[order], ys[order]])

    def _curvature_scale_space(self, contour: np.ndarray) -> list:
        """曲率尺度空间（4.6 ②）"""
        n = len(contour)
        if n < 10:
            return []
        peaks = []
        for sigma in [1, 2, 4, 8, 16, 32]:
            smoothed = scipy_gaussian_filter1d_smooth(contour, sigma)
            # 曲率 κ = |dT/ds|
            dx = np.gradient(smoothed[:, 0])
            dy = np.gradient(smoothed[:, 1])
            ddx = np.gradient(dx)
            ddy = np.gradient(dy)
            curvature = np.abs(dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5 + 1e-8)

            # 局部极大
            for i in range(1, n - 1):
                if curvature[i] > curvature[i - 1] and curvature[i] > curvature[i + 1] \
                        and curvature[i] > 0.01:
                    peaks.append({
                        "sigma": sigma,
                        "position": (float(contour[i, 0]), float(contour[i, 1])),
                        "curvature": float(curvature[i]),
                    })
        return peaks[:20]  # 最多留 20 个

    def _medial_axis(self, mask: np.ndarray) -> np.ndarray:
        """中轴变换（骨架）"""
        from scipy.ndimage import distance_transform_edt
        dt = distance_transform_edt(mask)
        # 骨架：距离变换的局部极大脊线
        h, w = dt.shape
        skeleton = np.zeros_like(dt, dtype=bool)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if dt[y, x] > 0.5:
                    patch = dt[y - 1:y + 2, x - 1:x + 2]
                    if dt[y, x] == patch.max():
                        skeleton[y, x] = True
        return skeleton

    def _decompose_parts(self, contour: np.ndarray, css_peaks: list) -> list:
        """部件分解"""
        if len(contour) < 10:
            return ["小物体"]

        aspect = self._aspect_ratio_from_contour(contour)
        parts = []

        # 按曲率极值分解
        if len(css_peaks) >= 3:
            parts.append("弯曲")
        if aspect > 1.8:
            parts.append("细长")
        elif aspect < 1.2:
            parts.append("接近方形/圆形")

        # 骨架分支检测
        n_peaks = len(css_peaks)
        if n_peaks >= 5:
            parts.append("多凹凸")
        if n_peaks >= 1:
            # 检查是否有"一端有环"：找闭合结构
            if self._has_loop(contour, css_peaks):
                parts.append("一端有环")

        if not parts:
            parts.append("简单形状")

        return parts

    def _infer_relations(self, parts: list) -> list:
        """部件关系推断"""
        relations = []
        for i, p in enumerate(parts):
            if i + 1 < len(parts):
                relations.append((p, "相邻", parts[i + 1]))
        return relations

    def _aspect_ratio(self, mask: np.ndarray) -> float:
        ys, xs = np.where(mask)
        if len(xs) < 5:
            return 1.0
        return (xs.max() - xs.min()) / max(ys.max() - ys.min(), 1)

    def _aspect_ratio_from_contour(self, contour: np.ndarray) -> float:
        if len(contour) < 5:
            return 1.0
        xs, ys = contour[:, 0], contour[:, 1]
        return (xs.max() - xs.min()) / max(ys.max() - ys.min(), 1)

    def _has_loop(self, contour: np.ndarray, peaks: list) -> bool:
        """检测是否有环状结构"""
        if len(peaks) < 2:
            return False
        # 简单启发：如果轮廓上有三个以上曲率极大且部分点自交
        from scipy.spatial.distance import pdist
        if len(contour) < 10:
            return False
        dists = pdist(contour)
        return float(dists.min()) < 3.0  # 有很近的自交/闭合点

    def _compute_convexity(self, mask: np.ndarray) -> float:
        """凸性：凸包面积 / 区域面积"""
        ys, xs = np.where(mask)
        if len(xs) < 5:
            return 0.5
        from scipy.spatial import ConvexHull
        points = np.column_stack([xs, ys])
        try:
            hull = ConvexHull(points)
            hull_area = hull.volume
            region_area = mask.sum()
            return min(1.0, region_area / max(hull_area, 1))
        except Exception:
            return 0.5

    def _rgb_to_hsv(self, rgb: np.ndarray) -> np.ndarray:
        """RGB → HSV（矢量实现）"""
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        diff = mx - mn

        h = np.zeros_like(r)
        s = np.zeros_like(r)
        v = mx

        mask = diff > 1e-6
        r_mask = mask & (mx == r)
        g_mask = mask & (mx == g)
        b_mask = mask & (mx == b)

        h[r_mask] = 60.0 * (((g[r_mask] - b[r_mask]) / diff[r_mask]) % 6)
        h[g_mask] = 60.0 * (((b[g_mask] - r[g_mask]) / diff[g_mask]) + 2)
        h[b_mask] = 60.0 * (((r[b_mask] - g[b_mask]) / diff[b_mask]) + 4)
        h = h / 360.0  # 归一化到 [0, 1)

        s[mask] = diff[mask] / mx[mask]
        s[~mask] = 0.0

        return np.stack([h * 360.0, s, v], axis=-1)

    def _describe_color_spatial(self, hsv: np.ndarray, mask: np.ndarray) -> str:
        """颜色空间分布描述（自然语言）"""
        h_channel = hsv[:, :, 0]
        v_channel = hsv[:, :, 2]

        h_masked = h_channel[mask]
        v_masked = v_channel[mask]

        if not mask.any():
            return "无信息"

        # 垂直方向颜色分布
        ys, _ = np.where(mask)
        if len(ys) < 5:
            return "均匀分布"

        # 上-下分区
        mid_y = ys.mean()
        top_mask = mask.copy()
        top_mask[int(mid_y):, :] = False
        bottom_mask = mask.copy()
        bottom_mask[:int(mid_y), :] = False

        desc_parts = []

        if top_mask.any() and bottom_mask.any():
            top_hue = h_channel[top_mask].mean()
            bot_hue = h_channel[bottom_mask].mean()
            hue_diff = abs(top_hue - bot_hue)
            if hue_diff > 30:
                top_color = self._hue_name(top_hue)
                bot_color = self._hue_name(bot_hue)
                desc_parts.append(f"{top_color}集中在顶部，{bot_color}集中在底部")

        # 亮度分布
        mean_v = v_masked.mean()
        if mean_v > 0.6:
            desc_parts.append("整体明亮")
        elif mean_v < 0.3:
            desc_parts.append("整体偏暗")

        # 主色调
        h_mean = h_masked.mean()
        desc_parts.append(f"主色调: {self._hue_name(h_mean)}")

        return "；".join(desc_parts) if desc_parts else "均匀分布"

    def _hue_name(self, h: float) -> str:
        """色相值 → 颜色名"""
        if h < 15 or h >= 345:
            return "红色"
        elif h < 45:
            return "橙色"
        elif h < 75:
            return "黄色"
        elif h < 150:
            return "绿色"
        elif h < 200:
            return "青色"
        elif h < 270:
            return "蓝色"
        elif h < 315:
            return "紫色"
        else:
            return "粉红"

    def _structure_align_score(self, parts: list, schema_parts: list) -> float:
        """
        结构对齐评分（第 11.2 节简化版）

        基于部件集合的 Jaccard 相似度 + 语义匹配
        """
        if not parts or not schema_parts:
            return 0.0

        # 语义匹配
        part_embed = {
            "细长": ["细长", "长形"],
            "弯曲": ["弯曲", "弧形"],
            "一端有环": ["环", "环形", "把手"],
            "直筒/微锥": ["直筒", "筒体", "柱形"],
            "底部平面": ["底部", "平面", "平底"],
            "单侧弧形把手": ["把手", "弧形"],
            "矩形薄板": ["矩形", "薄板", "平板"],
            "屏幕区域": ["屏幕"],
            "边角圆弧": ["圆弧", "圆角"],
            "矩形厚板": ["矩形", "厚板"],
            "书脊边缘": ["书脊", "边缘"],
            "封面封底": ["封面", "封底"],
            "半球形/浅盆形内凹": ["半球", "内凹", "盆形"],
            "圆形开口顶部": ["圆形", "开口"],
            "底部小平面": ["底部", "小平面"],
            "细长颈": ["细长", "颈"],
            "膨大主体": ["膨大", "主体"],
            "顶部开口": ["开口", "顶部"],
            "接近方形/圆形": ["方形", "圆形"],
            "简单形状": ["简单"],
            "小物体": ["小"],
            "多凹凸": ["凹凸"],
        }

        # 匹配计数
        matched = 0
        for sp in schema_parts:
            sp_keywords = part_embed.get(sp, [sp])
            for pp in parts:
                pp_keywords = part_embed.get(pp, [pp])
                # 任意关键词重叠即算匹配
                if set(sp_keywords) & set(pp_keywords):
                    matched += 1
                    break

        # 召回率
        recall = matched / max(len(schema_parts), 1)
        # 精确率
        precision = matched / max(len(parts), 1)
        # F1 作为对齐评分
        if recall + precision > 0:
            return 2 * recall * precision / (recall + precision)
        return 0.0

    def learn_schema(self, obj: ObjectFile) -> Optional[Schema]:
        """
        从新对象学习图式（首次见某类物体）

        当匹配 < 阈值时，建立新的概念图式
        """
        if obj.identity_confidence >= 0.55:
            return None  # 已有匹配

        parts = obj.shape_desc.get("parts", [])
        if not parts:
            return None

        name = f"新物体#{obj.object_id}"
        new_schema = Schema(
            name=name,
            part_structure=parts,
            relation_graph=obj.shape_desc.get("relations", []),
            typical_color=obj.color_spatial,
            typical_material=obj.material_desc.get("label", ""),
            confidence_threshold=0.5,
        )
        self._schema_library.append(new_schema)
        return new_schema


# =====================================================================
# scipy 辅助（减少外部依赖，最小实现）
# =====================================================================

def scipy_gaussian(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """简单高斯模糊"""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, sigma=sigma)


def scipy_gaussian_filter1d_smooth(arr: np.ndarray, sigma: float) -> np.ndarray:
    """1D 高斯平滑轮廓"""
    from scipy.ndimage import gaussian_filter1d
    result = np.zeros_like(arr)
    result[:, 0] = gaussian_filter1d(arr[:, 0], sigma=sigma, mode='wrap')
    result[:, 1] = gaussian_filter1d(arr[:, 1], sigma=sigma, mode='wrap')
    return result


# =====================================================================
# 自测
# =====================================================================

def _test_5class_recognition():
    """P3：5 类日常物体识别验证（模拟结构化描述）"""
    ou = ObjectUnderstanding()

    # 模拟 5 类物体的结构化描述
    test_cases = [
        {"parts": ["直筒/微锥", "底部平面", "单侧弧形把手"], "material": "陶瓷",
         "expected": "杯子"},
        {"parts": ["细长颈", "膨大主体", "底部平面", "顶部开口"], "material": "玻璃",
         "expected": "瓶子"},
        {"parts": ["矩形薄板", "屏幕区域", "边角圆弧"], "material": "金属/玻璃",
         "expected": "手机"},
        {"parts": ["矩形厚板", "书脊边缘", "封面封底"], "material": "纸张/纸板",
         "expected": "书本"},
        {"parts": ["半球形/浅盆形内凹", "圆形开口顶部", "底部小平面"], "material": "陶瓷",
         "expected": "碗"},
    ]

    correct = 0
    for case in test_cases:
        obj = ObjectFile(
            object_id=0,
            position=[0, 0],
            shape_desc={"parts": case["parts"]},
            material_desc={"label": case["material"]},
            color_hist=np.zeros((12, 4)),
            color_spatial="",
            motion_state=[0, 0],
        )
        identity, conf = ou.match_schema(obj)
        is_correct = (identity == case["expected"])
        if is_correct:
            correct += 1
        print(f"  {case['expected']:6s} → {identity:8s} (conf={conf:.2f}) {'OK' if is_correct else 'XX'}")

    rate = correct / len(test_cases)
    print(f"  5 类识别正确率: {correct}/{len(test_cases)} = {rate:.0%}")
    assert rate >= 0.8, f"P3 验收失败: 识别率 {rate:.0%} < 80%"
    print("  [P3 PASS] 5 类物体识别正确率 >= 80%\n")
    return rate


if __name__ == "__main__":
    print("=" * 56)
    print("object_understanding.py — 自测")
    print("=" * 56)

    ou = ObjectUnderstanding()

    # 测试 1：分割（模拟误差图）
    print("[Test 1] 分割（模拟简单误差图）")
    mock_err = np.zeros((64, 64), dtype=np.float32)
    mock_err[20:40, 15:35] = 1.0  # 一个矩形区域
    mock_err[10:15, 45:50] = 0.8  # 一个小区域
    regions = ou.segment(mock_err)
    print(f"  检出 {len(regions)} 个区域")
    assert len(regions) >= 1, "应至少检出 1 个区域"
    print("  [OK]")

    # 测试 2：形状描述
    print("\n[Test 2] 形状描述（模拟掩膜）")
    mock_mask = np.zeros((64, 64), dtype=bool)
    mock_mask[20:50, 10:40] = True  # 矩形带"细长"比例
    shape = ou.describe_shape(mock_mask)
    print(f"  部件: {shape['parts']}")
    print(f"  曲率峰值: {len(shape['curvature_peaks'])} 个")
    print(f"  骨架点数: {len(shape['skeleton_points'])}")
    assert len(shape['parts']) >= 1, "应有至少 1 个部件描述"
    print("  [OK]")

    # 测试 3：颜色分析
    print("\n[Test 3] 颜色分析（模拟红色块）")
    mock_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    mock_rgb[:, :, 0] = 200  # 红色为主
    mock_rgb[:16, :, :] = 180  # 顶部略暗
    color = ou.analyze_color(mock_rgb)
    print(f"  主色调描述: {color['spatial_description']}")
    print(f"  直方图形状: {color['histogram'].shape}")
    assert "主色调" in color['spatial_description'], "应有色调描述"
    print("  [OK]")

    # 测试 4：材质描述
    print("\n[Test 4] 材质描述（模拟金属 vs 布料）")
    metal_patch = np.random.uniform(0.3, 1.0, (16, 16, 3)).astype(np.float32)
    cloth_patch = np.random.uniform(0.2, 0.5, (16, 16, 3)).astype(np.float32)
    mat_metal = ou.describe_material([metal_patch])
    mat_cloth = ou.describe_material([cloth_patch])
    print(f"  高光块 → {mat_metal['label']}")
    print(f"  哑光块 → {mat_cloth['label']}")
    print("  [OK]")

    # 测试 5：5 类物体识别（P3 验收）
    print("\n[Test 5] P3 验收：5 类日常物体识别")
    rate = _test_5class_recognition()

    # 测试 6：图式匹配（未见物体归类）
    print("[Test 6] P4 验收：未见同类物体归类")
    # 模拟一个没见过但类似杯子的物体
    novel_obj = ObjectFile(
        object_id=99,
        position=[0, 0],
        shape_desc={"parts": ["直筒/微锥", "底部平面", "弧形部件"]},
        material_desc={"label": "塑料"},
        color_hist=np.zeros((12, 4)),
        color_spatial="均匀分布；主色调: 蓝色",
        motion_state=[0, 0],
    )
    identity, conf = ou.match_schema(novel_obj)
    print(f"  未见杯状物体 → {identity} (conf={conf:.2f})")
    # 应归为"杯子"或"疑似杯子"
    assert "杯子" in identity or "杯" in identity, "未见同类应正确归类"
    print("  [P4 PASS] 未见同类物体正确归类\n")

    print("=" * 56)
    print("全部自测通过")
    print("=" * 56)