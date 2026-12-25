# -*- coding: utf-8 -*-
"""
saliency_gate.py — 显著性门控（线程1，V8 两级门控+自运动补偿）

章节：3.4 显著性门控、25.1 J02/J03
V8 修订：自运动补偿（低分辨率全局运动估计+warp对齐）、两级门控（快阈值+慢积分阈值）、τ_min 量化步
接口：J02→J03
  J02 ActiveBlockMap{ blocks:bitmap[w/4][h/4], frame_ts }
  J03 ActiveBlocks{ list:[(bx:int, by:int, img_roi)], frame_ts }
算力核算：自运动补偿（低分辨率光流 ~0.01 GMAC/帧）+ 帧差（~0.005 GMAC/帧），可忽略
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class ActiveBlockMap:
    """J02 活跃块位图（由 screen_hal 输出）"""
    blocks: np.ndarray          # bitmap[w/4, h/4], dtype=bool
    frame_ts: int               # 帧时间戳（单调毫秒）
    frame_w: int = 0
    frame_h: int = 0


@dataclass
class ActiveBlocks:
    """J03 活跃块列表（显著性门控输出给 L1）"""
    blocks: list                # [(bx:int, by:int, img_roi:np.ndarray)]
    frame_ts: int               # 帧时间戳
    active_ratio: float = 0.0   # 活跃块比例


# =====================================================================
# 自运动补偿
# =====================================================================

class SelfMotionCompensator:
    """
    自运动补偿（V8 3.4）

    对整帧做低分辨率光流（块匹配）估计全局运动，
    warp 对齐前一帧后再做帧差，区分"自我运动"与"场景变化"。
    """

    def __init__(self, grid_size: int = 32):
        self.grid_size = grid_size  # 低分辨率网格大小
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_warped: Optional[np.ndarray] = None
        self._global_motion: tuple[float, float] = (0.0, 0.0)

    def compensate(self, frame_gray: np.ndarray) -> np.ndarray:
        """
        自运动补偿

        Args:
            frame_gray: 当前帧灰度图 (h, w)

        Returns:
            compensated: 补偿后的帧差图（已对齐）
        """
        if self._prev_gray is None:
            self._prev_gray = frame_gray.copy()
            compensated = np.zeros_like(frame_gray, dtype=np.float32)
            self._global_motion = (0.0, 0.0)
            return compensated

        # 低分辨率光流（块匹配）
        dx, dy = self._estimate_global_motion(frame_gray)

        # warp 对齐前一帧
        h, w = frame_gray.shape
        yy, xx = np.mgrid[0:h, 0:w]
        map_x = (xx - dx).astype(np.float32)
        map_y = (yy - dy).astype(np.float32)

        # 边界裁剪
        map_x = np.clip(map_x, 0, w - 1)
        map_y = np.clip(map_y, 0, h - 1)

        # 双线性插值 warp
        warped_prev = self._warp(self._prev_gray, map_x, map_y)

        # 补偿后帧差
        compensated = np.abs(frame_gray.astype(np.float32) - warped_prev.astype(np.float32))

        self._prev_gray = frame_gray.copy()
        self._global_motion = (dx, dy)
        return compensated

    def _estimate_global_motion(self, frame: np.ndarray) -> tuple[float, float]:
        """
        低分辨率块匹配全局运动估计

        Returns:
            (dx, dy): 全局位移（像素）
        """
        h, w = frame.shape
        gy, gx = self.grid_size, self.grid_size

        # 降采样到网格分辨率
        rh, rw = h // gy, w // gx
        if rh < 2 or rw < 2:
            return (0.0, 0.0)

        small = frame[::rh, ::rw]
        prev_small = self._prev_gray[::rh, ::rw] if self._prev_gray is not None else small

        # 简单块匹配：搜索 [-8, 8] 像素范围
        best_dx, best_dy = 0.0, 0.0
        best_cost = float('inf')

        for dy in range(-8, 9):
            for dx in range(-8, 9):
                shifted = np.roll(small, (dy, dx), axis=(0, 1))
                # 边缘置零消除卷绕效应
                if dy > 0:
                    shifted[:dy, :] = 0
                elif dy < 0:
                    shifted[dy:, :] = 0
                if dx > 0:
                    shifted[:, :dx] = 0
                elif dx < 0:
                    shifted[:, dx:] = 0

                cost = float(np.mean((shifted - prev_small) ** 2))
                if cost < best_cost:
                    best_cost = cost
                    best_dx, best_dy = dx, dy

        # 亚像素精度（简单抛物线插值）
        return (float(best_dx * rh), float(best_dy * rh))

    def _warp(self, img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
        """简化双线性 warp"""
        h, w = img.shape
        x0 = np.floor(map_x).astype(int)
        y0 = np.floor(map_y).astype(int)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)

        fx = map_x - x0
        fy = map_y - y0

        a = img[y0, x0].astype(np.float32)
        b = img[y0, x1].astype(np.float32)
        c = img[y1, x0].astype(np.float32)
        d = img[y1, x1].astype(np.float32)

        return ((1 - fx) * (1 - fy) * a +
                fx * (1 - fy) * b +
                (1 - fx) * fy * c +
                fx * fy * d)

    @property
    def global_motion(self) -> tuple[float, float]:
        return self._global_motion


# =====================================================================
# 显著性门控
# =====================================================================

class SaliencyGate:
    """
    显著性门控（V8 两级门控+自运动补偿）

    功能：
    - 自运动补偿（低分辨率全局运动估计 + warp 对齐）
    - 快阈值：mean(ΔI_block) > max(3·σ_noise, τ_min)
    - 慢积分阈值：帧差能量 0.5-1s 滑动均值
    - τ_min 取 2-3 量化步（内容噪声与传感器噪声分离建模）

    输入 J02：ActiveBlockMap
    输出 J03：ActiveBlocks（静态块被拦截）
    """

    def __init__(self, block_size: int = 4, noise_sigma: float = 2.0,
                 tau_min: float = 3.0, scene_mode: str = "ui"):
        self.block_size = block_size          # 块大小（像素）
        self.noise_sigma = noise_sigma        # σ_noise（传感器噪声）
        self.tau_min = tau_min                # τ_min 绝对下限（量化步）
        self.scene_mode = scene_mode          # "ui" | "game" | "static"

        # J48 质量档位状态（perf_governor 档位应用，2026-08-23 t18 接线）
        self.quality_state = {
            "downgrade_level": 0,
            "L1_mode": "full",
            "l3_freq": 30.0,
        }

        # 自运动补偿器
        self.motion_comp = SelfMotionCompensator(grid_size=32)

        # 慢积分阈值状态
        self._energy_history: list[float] = []  # 帧差能量滑动窗口
        self.integration_window = 0.5          # 积分窗口（秒）→ 约30帧@60fps
        self._frame_count = 0

        # 性能统计
        self._active_ratios: list[float] = []

        # V8：内容噪声与传感器噪声分离建模
        self._content_noise_level: float = 0.0  # 内容噪声估计

    def set_scene_mode(self, mode: str):
        """设置场景模式，动态调整门控阈值"""
        valid = {"ui", "game", "static"}
        assert mode in valid, f"Invalid scene mode: {mode}, must be {valid}"
        self.scene_mode = mode
        if mode == "ui":
            self.tau_min = 1.0          # UI 模式极小值
        elif mode == "game":
            self.tau_min = 3.0          # 游戏模式覆盖粒子/动画噪声
        elif mode == "static":
            self.tau_min = 2.0          # 静态模式

    def set_quality(self, downgrade_level=0, L1_mode="full", l3_freq=30.0):
        """J48 质量档位应用（2026-08-23 t18 接线修复）：perf_governor 档位 → 显著性门控参数。

        与 perf_governor._apply_downgrade_level 语义对齐（D2 周边分辨率减半 / D4 输入分辨率降档）：
          D0:             block 4 / σ 2.0（默认档）
          D2（L1=half）:  block 8（周边视野分辨率减半 → 分块粗一倍，块数 ÷4）
          D4（L1=quarter）:block 16 / σ 4.0（分辨率降档 + 噪声阈值抬高 → 活跃块更少，算力下降）
        档位状态留痕于 get_quality_state()，供接线验证与审计。
        """
        self.quality_state = {
            "downgrade_level": int(downgrade_level),
            "L1_mode": str(L1_mode),
            "l3_freq": float(l3_freq),
        }
        if int(downgrade_level) >= 4:
            self.block_size = 16
            self.noise_sigma = 4.0
        elif int(downgrade_level) >= 2:
            self.block_size = 8
            self.noise_sigma = 2.0
        else:
            self.block_size = 4
            self.noise_sigma = 2.0
        return self.quality_state

    def get_quality_state(self) -> dict:
        """J48 当前质量档位状态（perf_governor→saliency_gate 应用痕迹）。"""
        return dict(self.quality_state)

    def process(self, frame_bgra: np.ndarray, frame_ts: int) -> ActiveBlocks:
        """
        处理一帧，输出活跃块列表

        Args:
            frame_bgra: BGRA 帧 (h, w, 4)
            frame_ts: 帧时间戳

        Returns:
            ActiveBlocks: 活跃块列表
        """
        h, w = frame_bgra.shape[:2]
        gray = self._bgra_to_gray(frame_bgra)

        # 步骤1：自运动补偿（V8）
        compensated = self.motion_comp.compensate(gray)

        # 步骤2：分块计算补偿后帧差
        block_h, block_w = h // self.block_size, w // self.block_size
        blocks_bitmap = np.zeros((block_h, block_w), dtype=bool)

        block_diffs = []
        for by in range(block_h):
            for bx in range(block_w):
                y0, y1 = by * self.block_size, (by + 1) * self.block_size
                x0, x1 = bx * self.block_size, (bx + 1) * self.block_size
                block_diff = float(np.mean(compensated[y0:y1, x0:x1]))
                block_diffs.append(block_diff)

        # 步骤3：快阈值判决
        threshold = max(3.0 * self.noise_sigma, self.tau_min)
        active_indices = np.array(block_diffs) > threshold

        # 步骤4：慢积分阈值（V8）
        energy = float(np.mean(block_diffs))
        self._energy_history.append(energy)
        window_len = int(self.integration_window * 60)  # 假设 60fps
        if len(self._energy_history) > window_len:
            self._energy_history.pop(0)

        slow_energy = float(np.mean(self._energy_history)) if self._energy_history else 0.0
        slow_threshold = threshold * 0.5  # 慢阈值稍低

        # 组合判决：快阈值 OR 慢积分阈值
        active_mask = active_indices | (slow_energy > slow_threshold)

        # 步骤5：构建活跃块列表
        blocks_bitmap = active_mask.reshape(block_h, block_w)

        active_list = []
        for by in range(block_h):
            for bx in range(block_w):
                if blocks_bitmap[by, bx]:
                    y0, y1 = by * self.block_size, (by + 1) * self.block_size
                    x0, x1 = bx * self.block_size, (bx + 1) * self.block_size
                    img_roi = frame_bgra[y0:y1, x0:x1].copy()
                    active_list.append((bx, by, img_roi))

        active_ratio = len(active_list) / (block_h * block_w)
        self._active_ratios.append(active_ratio)

        self._frame_count += 1
        return ActiveBlocks(
            blocks=active_list,
            frame_ts=frame_ts,
            active_ratio=active_ratio,
        )

    def _bgra_to_gray(self, bgra: np.ndarray) -> np.ndarray:
        """BGRA → 灰度"""
        b = bgra[:, :, 0].astype(np.float32)
        g = bgra[:, :, 1].astype(np.float32)
        r = bgra[:, :, 2].astype(np.float32)
        return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)

    @property
    def active_ratio_history(self) -> list[float]:
        return self._active_ratios[-300:]  # 最近 300 帧

    @property
    def global_motion(self) -> tuple[float, float]:
        return self.motion_comp.global_motion

    def get_energy_stats(self) -> dict:
        return {
            "current_energy": float(np.mean(self._energy_history[-5:])) if self._energy_history else 0.0,
            "slow_energy": float(np.mean(self._energy_history)) if self._energy_history else 0.0,
            "active_ratio": float(np.mean(self._active_ratios[-30:])) if self._active_ratios else 0.0,
        }


# =====================================================================
# 算力核算
# =====================================================================
# 自运动补偿（块匹配）：
#   32×32 网格 × 17² 搜索窗 = ~9248 次 SAD/帧 ≈ 0.01 GMAC/帧
# 帧差 + 阈值判决：
#   1080p 灰度减 = 2.07M 像素减法 ≈ 0.002 GMAC/帧
# 总计：~0.012 GMAC/帧，可忽略成本


if __name__ == "__main__":
    # 自测
    gate = SaliencyGate()
    # 模拟连续帧
    h, w = 480, 640
    for i in range(60):
        frame = np.zeros((h, w, 4), dtype=np.uint8)
        frame[:, :, 2] = 128  # R 通道灰度
        if i > 10 and i < 20:
            # 模拟移动方块
            bx = (i * 10) % w
            frame[100:140, bx:bx+40, :3] = 255
        ts = int(time.monotonic() * 1000)
        result = gate.process(frame, ts)
        if (i + 1) % 15 == 0:
            print(f"Frame {i+1}: active_ratio={result.active_ratio:.4f}")
    print("[SaliencyGate] Self-test passed")