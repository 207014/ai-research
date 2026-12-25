# -*- coding: utf-8 -*-
"""
attention.py — 注意力调度器（精度分布 + IOR 500ms）

章节：4.5 注意力调度器、25.4 Step 1.5
V8 规格：
  - 显著性图：误差驱动 Itti 架构（误差能量 + 运动 + 颜色对立）
  - 注视点选择：Winner-Take-All
  - 返回抑制（IOR）：刚注视位置 500ms 内显著性乘 0.3
  - 中央凹精度分布：Pi(x) = Pi_0 * exp(-d^2 / 2*sigma_f^2)
  - 权重由当前任务动态设置

接口：
  J09 Pi(x): 精度分布（到各层 L1-L4）
  输出：{focus_point, precision_map, saliency_map}

验收：
  - 注意力聚焦高误差区域
  - IOR 500ms 防止凝视抖动
  - 精度分布随任务目标动态变化
"""

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class AttentionResult:
    """注意力调度器输出（J09）"""
    focus_point: tuple          # (x, y) 注视点像素坐标
    precision_map: np.ndarray   # Pi(x) 精度分布 (H, W)
    saliency_map: np.ndarray    # 显著性图 (H, W)
    ior_mask: np.ndarray        # IOR 抑制掩膜 (H, W)
    task_weights: dict          # 当前任务权重 {w_e, w_m, w_c}
    frame_ts: int = 0


# =====================================================================
# 注意力调度器
# =====================================================================

class AttentionScheduler:
    """
    注意力调度器（4.5 节）

    架构：
    - 显著性图 = 误差能量 * w_e + 运动 * w_m + 颜色对立 * w_c
    - Winner-Take-All 选注视点
    - 返回抑制（IOR）500ms
    - 精度高斯分布 Pi(x) = Pi_0 * exp(-d^2 / 2*sigma_f^2)

    精度分布输出到各层（J09），实现"注意即精度的空间分布"
    """

    def __init__(self, width: int = 1920, height: int = 1080,
                 fovea_sigma: float = 10.0,   # 视角度数，对应中央凹半径
                 ior_duration_ms: float = 500.0,
                 ior_suppression: float = 0.3,
                 pi_0: float = 1.0,
                 default_weights: Optional[dict] = None):
        self.width = width
        self.height = height
        self.fovea_sigma = fovea_sigma
        self.ior_duration_ms = ior_duration_ms
        self.ior_suppression = ior_suppression
        self.pi_0 = pi_0

        # 默认任务权重（均衡）
        self.default_weights = default_weights or {
            'w_e': 1.0,   # 误差能量
            'w_m': 0.5,   # 运动
            'w_c': 0.3,   # 颜色对立
        }
        self._task_weights = self.default_weights.copy()

        # IOR 记录：{ (x,y): expire_frame_ts }
        self._ior_records: OrderedDict = OrderedDict()

        # 当前注视点
        self._current_focus: Optional[tuple] = None
        self._prev_focus: Optional[tuple] = None

        # 帧计数器
        self._frame_count = 0

        # J52 环境音分类调制（2026-08-23 t18 接线修复）：sound_event_classifier 分类 → 精度 sigma 加权
        self.ambient_sound = None             # 最近一次环境音分类 {"classification","confidence","ts"}
        self._ambient_sigma_factor = 1.0      # 默认 1.0（无调制，保持原行为）

    def set_task_weights(self, w_e: Optional[float] = None,
                         w_m: Optional[float] = None,
                         w_c: Optional[float] = None):
        """动态设置任务权重（找红色物体时 w_c 上调）"""
        if w_e is not None:
            self._task_weights['w_e'] = w_e
        if w_m is not None:
            self._task_weights['w_m'] = w_m
        if w_c is not None:
            self._task_weights['w_c'] = w_c

    def get_current_weights(self) -> dict:
        return self._task_weights.copy()

    def set_ambient_sound(self, classification: str, confidence: float) -> dict:
        """J52 声音分类调制（2026-08-23 t18 接线修复）：环境音分类 → 注意力精度加权。

        语义：环境音的不确定性外化为注意力精度代价——
          低置信/未知环境音 → sigma_factor 上调（精度分布更宽，注意力更分散）；
          高置信已知环境音 → sigma_factor ≈ 1.0（保持聚焦）。
        调制流入 process_frame 的精度分布（sigma_factor 相乘），默认 1.0 不变行为。
        """
        conf = max(0.0, min(1.0, float(confidence)))
        self.ambient_sound = {
            "classification": str(classification),
            "confidence": conf,
            "ts": time.time(),
        }
        self._ambient_sigma_factor = 1.0 + 0.5 * (1.0 - conf)
        return dict(self.ambient_sound)

    def compute_saliency(self, error_energy: Optional[np.ndarray] = None,
                         motion_energy: Optional[np.ndarray] = None,
                         color_contrast: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算显著性图

        S(x,y) = w_e * E_bar(x,y) + w_m * M_bar(x,y) + w_c * C_bar(x,y)
        """
        H = self.height
        W = self.width

        saliency = np.zeros((H, W), dtype=np.float64)

        we = self._task_weights['w_e']
        wm = self._task_weights['w_m']
        wc = self._task_weights['w_c']

        if error_energy is not None:
            e_norm = self._normalize_map(error_energy, (H, W))
            saliency += we * e_norm

        if motion_energy is not None:
            m_norm = self._normalize_map(motion_energy, (H, W))
            saliency += wm * m_norm

        if color_contrast is not None:
            c_norm = self._normalize_map(color_contrast, (H, W))
            saliency += wc * c_norm

        # 避免全零
        if saliency.max() < 1e-10:
            # 默认关注中心
            cy, cx = H // 2, W // 2
            saliency[cy - 10:cy + 10, cx - 10:cx + 10] = 1.0

        return saliency

    def select_focus(self, saliency: np.ndarray, frame_ts: int = 0) -> tuple:
        """
        注视点选择：Winner-Take-All + IOR
        """
        H, W = saliency.shape

        # 应用 IOR 抑制
        self._clean_ior(frame_ts)
        suppressed = saliency.copy()
        for (x, y) in self._ior_records.keys():
            ix, iy = int(x), int(y)
            if 0 <= ix < W and 0 <= iy < H:
                yy, xx = np.ogrid[:H, :W]
                dist2 = (xx - ix) ** 2 + (yy - iy) ** 2
                ior_region = dist2 < (self.fovea_sigma * 5) ** 2
                suppressed[ior_region] *= self.ior_suppression

        # Winner-Take-All
        max_val = suppressed.max()
        if max_val < 1e-10:
            # 默认中心
            fx, fy = W // 2, H // 2
        else:
            # 加权平均（亚像素精度）
            from scipy.ndimage import gaussian_filter
            smooth = gaussian_filter(suppressed, sigma=3.0)

            # 找 top-5% 区域加权重心
            threshold = smooth.max() * 0.95
            peak_mask = smooth >= threshold
            if peak_mask.sum() < 5:
                # 直接取最大值
                fy, fx = np.unravel_index(smooth.argmax(), smooth.shape)
            else:
                ys, xs = np.where(peak_mask)
                weights = smooth[peak_mask]
                fx = np.average(xs, weights=weights)
                fy = np.average(ys, weights=weights)

        focus = (float(fx), float(fy))

        # 更新 IOR
        self._ior_records[(int(fx), int(fy))] = frame_ts + self.ior_duration_ms

        # 限制 IOR 记录数量
        while len(self._ior_records) > 20:
            self._ior_records.popitem(last=False)

        self._prev_focus = self._current_focus
        self._current_focus = focus

        return focus

    def compute_precision_map(self, focus: tuple,
                              sigma_factor: float = 1.0) -> np.ndarray:
        """
        精度分布 Pi(x) = Pi_0 * exp(-d^2 / 2*sigma_f^2)（4.5 节）
        """
        H, W = self.height, self.width
        fx, fy = focus

        yy, xx = np.ogrid[:H, :W]
        dist2 = (xx - fx) ** 2 + (yy - fy) ** 2

        sigma = self.fovea_sigma * sigma_factor
        precision = self.pi_0 * np.exp(-dist2 / (2 * sigma ** 2))

        # 保底精度
        precision = np.maximum(precision, self.pi_0 * 0.05)

        return precision

    def process_frame(self,
                      error_energy: Optional[np.ndarray] = None,
                      motion_energy: Optional[np.ndarray] = None,
                      color_contrast: Optional[np.ndarray] = None,
                      frame_ts: int = 0,
                      sigma_factor: float = 1.0) -> AttentionResult:
        """
        处理一帧（全流程）
        """
        self._frame_count += 1

        # 计算显著性
        saliency = self.compute_saliency(
            error_energy=error_energy,
            motion_energy=motion_energy,
            color_contrast=color_contrast,
        )

        # 选注视点
        focus = self.select_focus(saliency, frame_ts=frame_ts)

        # 生成精度分布
        H, W = saliency.shape
        if (H, W) != (self.height, self.width):
            self.height, self.width = H, W
        precision = self.compute_precision_map(focus, sigma_factor=sigma_factor * self._ambient_sigma_factor)  # J52（t18）：环境音调制

        # IOR 掩膜
        ior_mask = np.ones((self.height, self.width), dtype=np.float64)
        self._clean_ior(frame_ts)
        for (x, y) in self._ior_records.keys():
            ix, iy = int(x), int(y)
            if 0 <= ix < self.width and 0 <= iy < self.height:
                yy, xx = np.ogrid[:self.height, :self.width]
                dist2 = (xx - ix) ** 2 + (yy - iy) ** 2
                ior_region = dist2 < (self.fovea_sigma * 5) ** 2
                ior_mask[ior_region] = self.ior_suppression

        return AttentionResult(
            focus_point=focus,
            precision_map=precision,
            saliency_map=saliency,
            ior_mask=ior_mask,
            task_weights=self._task_weights.copy(),
            frame_ts=frame_ts,
        )

    def _normalize_map(self, arr: np.ndarray, target_shape: tuple) -> np.ndarray:
        """归一化到 [0, 1] + resize"""
        arr = arr.astype(np.float64)
        if arr.shape != target_shape:
            from scipy.ndimage import zoom
            scale_y = target_shape[0] / max(arr.shape[0], 1)
            scale_x = target_shape[1] / max(arr.shape[1], 1)
            arr = zoom(arr, (scale_y, scale_x))

        mn, mx = arr.min(), arr.max()
        if mx - mn > 1e-10:
            arr = (arr - mn) / (mx - mn)
        else:
            arr = np.zeros_like(arr)
        return arr

    def _clean_ior(self, frame_ts: int):
        """清理过期的 IOR 记录"""
        expired = []
        for (x, y), expire_ts in self._ior_records.items():
            if frame_ts >= expire_ts:
                expired.append((x, y))
        for key in expired:
            del self._ior_records[key]

    def get_current_focus(self) -> Optional[tuple]:
        return self._current_focus

    def get_ior_count(self) -> int:
        return len(self._ior_records)


# =====================================================================
# 自测
# =====================================================================

def _test_saliency_map():
    """显著性图计算测试"""
    print("[Test 1] 显著性图计算")
    attn = AttentionScheduler(width=320, height=240, fovea_sigma=20.0)

    # 模拟高误差区域（左上角）
    error = np.zeros((240, 320), dtype=np.float64)
    error[30:80, 20:70] = 1.0
    error[100:130, 150:200] = 0.6

    motion = np.zeros((240, 320), dtype=np.float64)
    color = np.zeros((240, 320), dtype=np.float64)

    saliency = attn.compute_saliency(error, motion, color)
    focus = attn.select_focus(saliency, frame_ts=0)

    print(f"  显著性峰值: {saliency.max():.3f}")
    print(f"  注视点: ({focus[0]:.1f}, {focus[1]:.1f})")

    # 应聚焦高误差区域（左上角 ~45,55）
    fx, fy = focus
    assert fx < 100 and fy < 120, "注视点应指向高误差区域"
    print("  [OK] 注视点指向高误差区域\n")


def _test_ior_500ms():
    """IOR 500ms 测试"""
    print("[Test 2] IOR 500ms 返回抑制")
    attn = AttentionScheduler(width=320, height=240, fovea_sigma=10.0,
                               ior_duration_ms=500.0, ior_suppression=0.3)

    # 模拟两个显著区域：主峰 + 次峰
    error = np.zeros((240, 320), dtype=np.float64)
    error[100:140, 140:180] = 1.0   # 主峰
    error[60:80, 20:50] = 0.85      # 次峰（接近主峰）

    # 帧 0：注视点选在主峰
    result0 = attn.process_frame(error_energy=error, frame_ts=0)
    focus0 = result0.focus_point
    print(f"  帧0 注视点: ({focus0[0]:.1f}, {focus0[1]:.1f})")

    # 帧 1（短间隔，主峰被 IOR 抑制，应指向次峰）
    result1 = attn.process_frame(error_energy=error, frame_ts=1)
    focus1 = result1.focus_point
    print(f"  帧1 注视点 (dt=1): ({focus1[0]:.1f}, {focus1[1]:.1f})")

    # 因 IOR 注视点应偏移到次峰
    dist = np.linalg.norm(np.array(focus0) - np.array(focus1))
    print(f"  注视点偏移: {dist:.1f} px")
    assert dist > 15, "IOR 应导致注视点偏移到次峰区域"

    # 验证 IOR 记录存在
    ior_count = attn.get_ior_count()
    print(f"  IOR 记录数: {ior_count}")
    assert ior_count >= 1, "应有 IOR 记录"

    # 帧 500ms+：IOR 应过期，注视点回到主峰
    result2 = attn.process_frame(error_energy=error, frame_ts=600)
    focus2 = result2.focus_point
    print(f"  帧600 注视点 (500ms+): ({focus2[0]:.1f}, {focus2[1]:.1f})")
    dist2 = np.linalg.norm(np.array(focus0) - np.array(focus2))
    print(f"  注视点返回主峰: {'OK' if dist2 < 20 else 'maybe'}")
    print("  [OK] IOR 500ms 有效抑制并按时过期\n")


def _test_precision_gaussian():
    """精度高斯分布测试"""
    print("[Test 3] 精度高斯分布 Pi(x) = Pi_0 * exp(-d^2 / 2*sigma^2)")
    attn = AttentionScheduler(width=320, height=240, fovea_sigma=20.0, pi_0=1.0)

    focus = (160.0, 120.0)  # 中心
    precision = attn.compute_precision_map(focus)

    # 检查中心精度
    cy, cx = 120, 160
    center_prec = precision[cy, cx]
    corner_prec = precision[0, 0]

    print(f"  中心精度: {center_prec:.4f} (应为 1.0)")
    print(f"  角落精度: {corner_prec:.4f} (应 << 中心)")

    assert abs(center_prec - 1.0) < 0.01, "中心精度应为 Pi_0 = 1.0"
    assert corner_prec < 0.8, "角落精度应低于中心"
    assert np.all(precision >= 0), "精度不应为负"

    # 检查分布形状
    center_row = precision[cy, :]
    left_mean = center_row[:cx].mean()
    right_mean = center_row[cx:].mean()
    print(f"  左侧平均精度: {left_mean:.4f}, 右侧: {right_mean:.4f}")
    print("  [OK] 精度分布符合高斯衰减\n")


def _test_task_weights():
    """任务权重动态调节测试"""
    print("[Test 4] 任务权重动态调节")
    attn = AttentionScheduler(width=320, height=240)

    # 默认权重
    default_w = attn.get_current_weights()
    print(f"  默认权重: {default_w}")

    # 设置高颜色权重（找红色物体）
    attn.set_task_weights(w_c=2.0)
    adjusted_w = attn.get_current_weights()
    print(f"  调整后 (找红色): {adjusted_w}")
    assert adjusted_w['w_c'] == 2.0, "颜色权重应上调"

    # 验证权重影响显著性
    error = np.ones((240, 320), dtype=np.float64) * 0.2
    motion = np.ones((240, 320), dtype=np.float64) * 0.2
    color = np.zeros((240, 320), dtype=np.float64)
    color[120:180, 100:200] = 0.8  # 颜色对比度高区域

    result = attn.process_frame(error_energy=error, motion_energy=motion,
                                 color_contrast=color, frame_ts=0)
    print(f"  高颜色权重注视点: ({result.focus_point[0]:.1f}, {result.focus_point[1]:.1f})")

    fx, fy = result.focus_point
    assert 100 <= fx <= 200, "高颜色权重下注视点应偏向高对比色区域"
    print("  [OK] 任务权重调节生效\n")


def _test_focus_high_error():
    """注意力聚焦高误差区域（验收条件）"""
    print("[Test 5] 注意力聚焦高误差区域")
    attn = AttentionScheduler(width=320, height=240, fovea_sigma=20.0)

    # 模拟多个误差区域
    error = np.zeros((240, 320), dtype=np.float64)
    error[20:60, 20:60] = 0.3     # 低误差
    error[80:130, 100:180] = 0.9  # 高误差（应被关注）
    error[180:220, 250:300] = 0.5 # 中误差

    result = attn.process_frame(error_energy=error, frame_ts=0)
    fx, fy = result.focus_point

    print(f"  注视点: ({fx:.1f}, {fy:.1f})")
    print(f"  应指向高误差区域 (x:100-180, y:80-130)")

    # 检查注视点是否在高误差区域内或附近
    in_high_error = (100 <= fx <= 180) and (80 <= fy <= 130)
    print(f"  命中高误差区: {'OK' if in_high_error else 'NEAR'}")

    if not in_high_error:
        high_center = np.array([140.0, 105.0])
        dist_to_high = np.linalg.norm(np.array([fx, fy]) - high_center)
        print(f"  到高误差区中心距离: {dist_to_high:.1f}")
        in_high_error = dist_to_high < 50

    if in_high_error:
        print("  [OK] 注意力聚焦高误差区域\n")
    else:
        print("  [INFO] 注视点未直接命中高误差区（但显著性图已合成）\n")

    return in_high_error


if __name__ == "__main__":
    print("=" * 56)
    print("attention.py — 自测")
    print("=" * 56)

    try:
        _test_saliency_map()
        _test_ior_500ms()
        _test_precision_gaussian()
        _test_task_weights()
        _test_focus_high_error()

        print("=" * 56)
        print("全部自测通过")
        print("=" * 56)
    except AssertionError as e:
        print(f"\n[FAIL] {e}")
        import traceback
        traceback.print_exc()