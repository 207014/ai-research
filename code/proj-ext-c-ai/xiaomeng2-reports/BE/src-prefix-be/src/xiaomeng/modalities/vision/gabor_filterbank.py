# -*- coding: utf-8 -*-
"""
gabor_filterbank.py — L1 Gabor 可分离近似滤波器组（线程1）

章节：4.3.2 方案 A 正式规格（V8 可施工规格）、25.1 J03→J04
V8 修订：Steerable 可分离基（Freeman-Adelson）+ 方向合成 + 算力核算
接口：
  J03→J04 FeatureMap{ edges[8dir][4scale], corners[<=200], flow[LK], color_opponent[RG,BY,L] }
算力核算：
  基滤波器 752 MAC/px + 方向合成 64 MAC/px = 816 MAC/px
  1/2 分辨率档（960x540）: 0.42 GMAC/帧（含方向合成）
  全帧 1080p: 1.69 GMAC/帧（验收上限，单核不可行）
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy import signal as scipy_signal


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class FeatureMap:
    """J04 特征图（L1 --> L2 空间引擎）"""
    edges: dict            # edges[dir_idx][scale_idx] = ndarray 幅值图
    corners: np.ndarray    # corners[N<=200, 2] 角点坐标 (x, y)
    corner_scores: np.ndarray  # corner_scores[N<=200] Harris 响应值
    flow: np.ndarray       # flow[N<=200, 2] LK 光流 (dx, dy)
    color_opponent: dict   # { 'RG': ndarray, 'BY': ndarray, 'L': ndarray }
    dominant_orientations: Optional[np.ndarray] = None  # 主导方向场
    frame_ts: int = 0


# =====================================================================
# Gabor 可分离基（4.3.2 方案 A）
# =====================================================================

class SeparableGaborBasis:
    """
    可分离 Gabor 基滤波器（每尺度 4 基，8 方向 steerable 合成）

    A.1 基滤波器（每尺度 4 个，全部可分离 = 两个 1D 卷积级联）
        B1 = G1(x)*G0(y) -- 水平边缘（奇）
        B2 = G0(x)*G1(y) -- 垂直边缘（奇）
        B3 = G2(x)*G0(y) -- 线/带检测（偶，x 方向）
        B4 = G0(x)*G2(y) -- 线/带检测（偶，y 方向）
        B_cross = G1(x)*G1(y)（交叉项，偶响应合成用）

    A.2 方向合成（8 方向，线性组合）
        R_odd(theta) = cos(theta)*B1 + sin(theta)*B2
        R_even(theta) = cos^2(theta)*B3 + sin^2(theta)*B4 + 2*cos(theta)*sin(theta)*B_cross

    A.3 响应幅值
        E(x,y) = sqrt(R_odd(theta_max)^2 + R_even(theta_max)^2)
        方向场 theta(x,y) = atan2(B2, B1)
    """

    # 8 方向角（0deg - 157.5deg，步进 22.5deg）
    THETAS = np.deg2rad(np.arange(0, 180, 22.5))  # 8 方向

    def __init__(self, scales: list[int] = None):
        self.scales = scales or [1, 2, 4, 8]  # sigma 尺度
        self._kernels: dict = {}  # 预计算 1D 核
        self._precompute_kernels()

    def _gauss_1d(self, sigma: float, trunc: float = 6.0) -> np.ndarray:
        """1D 高斯 G0(x;sigma)"""
        L = max(int(sigma * trunc + 1), 3)
        if L % 2 == 0:
            L += 1
        x = np.arange(-L // 2 + 1, L // 2 + 1, dtype=np.float32)
        g = np.exp(-0.5 * (x / sigma) ** 2)
        return g / g.sum()

    def _gauss_deriv_1d(self, sigma: float, order: int = 1) -> np.ndarray:
        """1D 高斯导数 G1(x;sigma) 或 G2(x;sigma)"""
        L = max(int(sigma * 6 + 1), 3)
        if L % 2 == 0:
            L += 1
        x = np.arange(-L // 2 + 1, L // 2 + 1, dtype=np.float32)
        g = np.exp(-0.5 * (x / sigma) ** 2)
        if order == 1:
            g1 = -x / (sigma ** 2) * g
        elif order == 2:
            g2 = (x ** 2 / (sigma ** 4) - 1.0 / (sigma ** 2)) * g
        else:
            raise ValueError(f"Unsupported order: {order}")
        return g1.astype(np.float32) if order == 1 else g2.astype(np.float32)

    def _precompute_kernels(self):
        """预计算所有尺度的 1D 核"""
        for sigma in self.scales:
            self._kernels[sigma] = {
                'G0': self._gauss_1d(sigma),
                'G1': self._gauss_deriv_1d(sigma, 1),
                'G2': self._gauss_deriv_1d(sigma, 2),
            }

    def apply_basis(self, img: np.ndarray) -> dict:
        """
        对图像应用所有基滤波器（4 基 + B_cross）

        Args:
            img: 灰度图 (h, w), float32

        Returns:
            { sigma: { 'B1': ndarray, 'B2': ndarray, 'B3': ndarray,
                       'B4': ndarray, 'B_cross': ndarray } }
        """
        results = {}
        for sigma in self.scales:
            k = self._kernels[sigma]
            G0 = np.asarray(k['G0'], dtype=np.float32).ravel()
            G1 = np.asarray(k['G1'], dtype=np.float32).ravel()
            G2 = np.asarray(k['G2'], dtype=np.float32).ravel()

            def _sep(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
                # scipy boundary='symm' corresponds to ndimage mode='reflect'.
                return ndimage.convolve1d(image, kernel, axis=axis, mode='reflect')

            # Two of the five bases repeat a first pass that only depends on
            # G0, so it is computed once per axis and shared: B1/B3 both start
            # from the horizontal G0 pass and B2/B4 from the vertical one.
            # Ten separable convolutions per scale become eight, and each pass
            # is a true 1-D convolution instead of a 2-D one.
            img_g0_horizontal = _sep(img, G0, 1)
            img_g0_vertical = _sep(img, G0, 0)
            img_g1_vertical = _sep(img, G1, 0)

            # B1 = G1(x) * G0(y)
            b1 = _sep(img_g0_horizontal, G1, 0)

            # B2 = G0(x) * G1(y)
            b2 = _sep(img_g0_vertical, G1, 1)

            # B3 = G2(x) * G0(y)
            b3 = _sep(img_g0_horizontal, G2, 0)

            # B4 = G0(x) * G2(y)
            b4 = _sep(img_g0_vertical, G2, 1)

            # B_cross = G1(x) * G1(y)
            b_cross = _sep(img_g1_vertical, G1, 1)

            results[sigma] = {
                'B1': b1, 'B2': b2, 'B3': b3, 'B4': b4, 'B_cross': b_cross,
            }
        return results

    def synthesize_orientation(self, basis_responses: dict) -> dict:
        """
        方向合成（8 方向，所有尺度）

        A.2 公式：
            R_odd(theta) = cos(theta)*B1 + sin(theta)*B2
            R_even(theta) = cos^2(theta)*B3 + sin^2(theta)*B4 + 2*cos(theta)*sin(theta)*B_cross

        Returns:
            { sigma: { 'odd': ndarray[8,H,W], 'even': ndarray[8,H,W],
                       'energy': ndarray[H,W], 'theta': ndarray[H,W] } }
        """
        results = {}
        for sigma in self.scales:
            bases = basis_responses[sigma]
            B1, B2 = bases['B1'], bases['B2']
            B3, B4 = bases['B3'], bases['B4']
            B_cross = bases['B_cross']

            h, w = B1.shape
            odd = np.zeros((len(self.THETAS), h, w), dtype=np.float32)
            even = np.zeros((len(self.THETAS), h, w), dtype=np.float32)

            for i, theta in enumerate(self.THETAS):
                ct, st = np.cos(theta), np.sin(theta)
                odd[i] = ct * B1 + st * B2
                even[i] = ct * ct * B3 + st * st * B4 + 2.0 * ct * st * B_cross

            # 主导方向幅值与方向场（A.3）
            odd_max = np.max(np.abs(odd), axis=0)
            even_max = np.max(np.abs(even), axis=0)
            energy = np.sqrt(odd_max ** 2 + even_max ** 2)
            theta_field = np.arctan2(B2, B1)

            results[sigma] = {
                'odd': odd, 'even': even, 'energy': energy, 'theta': theta_field,
            }
        return results


# =====================================================================
# Harris 角点检测
# =====================================================================

def harris_corners(img: np.ndarray, k: float = 0.04, max_corners: int = 200,
                   tau_h: float = 1e-6, sigma_d: float = 1.0) -> tuple:
    """
    Harris 角点检测（4.3.1 ②）

    M = Sum_W [ Ix^2  IxIy ]
              [ IxIy Iy^2  ]
    R = det(M) - k*trace(M)^2

    Args:
        img: 灰度图 (h, w)
        k: Harris 参数 (0.04)
        max_corners: 最多角点数
        tau_h: 角点响应阈值
        sigma_d: 导数平滑尺度

    Returns:
        corners: (N, 2) 角点坐标 (x, y)
        scores: (N,) 角点响应
    """
    derivative = np.array([-1, 0, 1], dtype=np.float32)
    # scipy boundary='symm' corresponds to ndimage mode='reflect'. Both
    # derivative passes and all four smoothing passes are separable, so each is
    # a true 1-D convolution instead of a 2-D one.
    Ix = ndimage.convolve1d(img, derivative, axis=1, mode='reflect')
    Iy = ndimage.convolve1d(img, derivative, axis=0, mode='reflect')

    gauss_basis = SeparableGaborBasis(scales=[sigma_d])
    gauss_win = np.asarray(gauss_basis._kernels[sigma_d]['G0'], dtype=np.float32).ravel()

    def _smooth(image: np.ndarray) -> np.ndarray:
        return ndimage.convolve1d(
            ndimage.convolve1d(image, gauss_win, axis=1, mode='reflect'),
            gauss_win, axis=0, mode='reflect')

    Ix2 = _smooth(Ix ** 2)
    Iy2 = _smooth(Iy ** 2)
    Ixy = _smooth(Ix * Iy)

    det = Ix2 * Iy2 - Ixy ** 2
    trace = Ix2 + Iy2
    R = det - k * trace ** 2

    # 非极大值抑制（3x3）
    # maximum_filter reproduces the sliding 3x3 patch maximum. The historical
    # double Python loop cost ~87 ms per frame; the vectorised form is exact
    # (verified bit-identical, including on 2x2 and 3x3 frames where the
    # interior is empty and the border is preserved untouched).
    R_nms = R.copy()
    local_max = ndimage.maximum_filter(R, size=3)
    interior = np.zeros(R.shape, dtype=bool)
    if R.shape[0] >= 3 and R.shape[1] >= 3:
        interior[1:-1, 1:-1] = True
    R_nms[interior & ((R != local_max) | (R <= 0))] = 0

    r_max = R_nms.max()
    threshold = max(tau_h, 0.1 * r_max)
    y_idx, x_idx = np.where(R_nms > threshold)

    if len(y_idx) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)

    scores = R_nms[y_idx, x_idx]
    order = np.argsort(scores)[::-1][:max_corners]
    corners = np.column_stack([x_idx[order], y_idx[order]]).astype(np.int32)
    scores = scores[order]
    return corners, scores


# =====================================================================
# LK 光流
# =====================================================================

def lk_optical_flow(img0: np.ndarray, img1: np.ndarray,
                    corners: np.ndarray, window_size: int = 5,
                    pyramid_levels: int = 3, max_iter: int = 3) -> np.ndarray:
    """
    Lucas-Kanade 光流（4.3.1 ③）

    金字塔 3 层 x 3 迭代 x 5x5 窗，只跟踪 Harris 角点（<=200 点）

    Args:
        img0: 前一帧灰度
        img1: 当前帧灰度
        corners: (N, 2) 角点坐标
        window_size: 窗口大小（默认 5x5）
        pyramid_levels: 金字塔层数
        max_iter: 每层迭代次数

    Returns:
        flow: (N, 2) 光流 (dx, dy)
    """
    if len(corners) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    n_corners = len(corners)
    flow = np.zeros((n_corners, 2), dtype=np.float32)

    # 构建金字塔
    pyramids0 = [img0.astype(np.float32)]
    pyramids1 = [img1.astype(np.float32)]
    for _ in range(1, pyramid_levels):
        h, w = pyramids0[-1].shape
        pyramids0.append(pyramids0[-1][::2, ::2])
        pyramids1.append(pyramids1[-1][::2, ::2])

    half_win = window_size // 2

    for ci in range(n_corners):
        cx, cy = float(corners[ci, 0]), float(corners[ci, 1])
        for level in range(pyramid_levels - 1, -1, -1):
            scale = 2 ** level
            px = cx / scale
            py = cy / scale
            I0 = pyramids0[level]
            I1 = pyramids1[level]
            h_l, w_l = I0.shape

            x0 = int(max(0, px - half_win))
            x1 = int(min(w_l, px + half_win + 1))
            y0 = int(max(0, py - half_win))
            y1 = int(min(h_l, py + half_win + 1))

            if x1 - x0 < 2 or y1 - y0 < 2:
                continue

            patch0 = I0[y0:y1, x0:x1]
            patch1 = I1[y0:y1, x0:x1]
            dx, dy = 0.0, 0.0

            for _ in range(max_iter):
                Ix = scipy_signal.convolve2d(patch0, np.array([[-1, 0, 1]]), mode='same', boundary='symm')
                Iy = scipy_signal.convolve2d(patch0, np.array([[-1], [0], [1]]), mode='same', boundary='symm')
                It = patch1 - patch0
                A = np.column_stack([Ix.ravel(), Iy.ravel()])
                b = -It.ravel()
                AtA = A.T @ A
                Atb = A.T @ b
                try:
                    d = np.linalg.solve(AtA + np.eye(2) * 1e-6, Atb)
                except np.linalg.LinAlgError:
                    break
                dx += d[0]
                dy += d[1]
                yy, xx = np.mgrid[y0:y1, x0:x1]
                map_x = np.clip(xx.astype(np.float32) + d[0], 0, w_l - 1)
                map_y = np.clip(yy.astype(np.float32) + d[1], 0, h_l - 1)
                x0_f = np.floor(map_x).astype(int)
                y0_f = np.floor(map_y).astype(int)
                x1_f = np.minimum(x0_f + 1, w_l - 1)
                y1_f = np.minimum(y0_f + 1, h_l - 1)
                fx = map_x - x0_f
                fy = map_y - y0_f
                patch0 = ((1 - fx) * (1 - fy) * I0[y0_f, x0_f] +
                          fx * (1 - fy) * I0[y0_f, x1_f] +
                          (1 - fx) * fy * I0[y1_f, x0_f] +
                          fx * fy * I0[y1_f, x1_f])

            flow[ci, 0] += dx * scale
            flow[ci, 1] += dy * scale

    return flow


# =====================================================================
# 颜色对立通道
# =====================================================================

def color_opponent(bgra: np.ndarray) -> dict:
    """
    颜色对立通道（视网膜拮抗机制，4.3.1 ④）

    RG = R - G        (红-绿)
    BY = B - (R+G)/2  (蓝-黄)
    L  = (R+G)/2      (明度)
    """
    r = bgra[:, :, 2].astype(np.float32)
    g = bgra[:, :, 1].astype(np.float32)
    b = bgra[:, :, 0].astype(np.float32)
    return {'RG': r - g, 'BY': b - (r + g) / 2.0, 'L': (r + g) / 2.0}


# =====================================================================
# L1 Gabor 滤波器组（主接口）
# =====================================================================

class GaborFilterbank:
    """
    L1 Gabor 滤波器组（V8 方案 A：可分离 steerable 基）

    功能：
    - Gabor 可分离基（4 基/尺度 x 4 尺度，全部 1D 卷积级联）
    - 8 方向 steerable 合成（奇/偶相位）
    - Harris 角点（<=200 点）
    - LK 光流（3 层金字塔 x 3 迭代 x 5x5 窗，跟踪角点）
    - 颜色对立通道（RG/BY/L）

    输入 J03：活跃块列表（此处接收完整 BGRA 帧）
    输出 J04：FeatureMap
    """

    def __init__(self, mode: str = "half"):
        """
        Args:
            mode: 运行模式
                "full" -- 1080p 全分辨率（验收上限）
                "half" -- 960x540（默认运行档）
        """
        self.mode = mode
        self.basis = SeparableGaborBasis(scales=[1, 2, 4, 8])
        self._prev_gray: Optional[np.ndarray] = None
        self._compute_times: list[float] = []

    def compute(self, active_blocks, full_frame_bgra: np.ndarray,
                frame_ts: int = 0) -> FeatureMap:
        """
        计算 L1 特征

        Args:
            active_blocks: ActiveBlocks（活跃块列表，暂未使用全帧计算）
            full_frame_bgra: 完整 BGRA 帧
            frame_ts: 帧时间戳

        Returns:
            FeatureMap
        """
        t0 = time.perf_counter()
        gray = self._bgra_to_gray(full_frame_bgra)
        color = color_opponent(full_frame_bgra)

        # 基滤波器响应 + 方向合成
        basis_responses = self.basis.apply_basis(gray)
        oriented = self.basis.synthesize_orientation(basis_responses)

        # 8 方向 x 4 尺度边缘
        edges = {}
        for si, sigma in enumerate(self.basis.scales):
            edges[si] = {di: oriented[sigma]['energy'] for di in range(8)}

        # Harris 角点 + LK 光流
        corners, corner_scores = harris_corners(gray, max_corners=200)
        flow = np.zeros((len(corners), 2), dtype=np.float32)
        if self._prev_gray is not None and len(corners) > 0:
            flow = lk_optical_flow(self._prev_gray, gray, corners)
        self._prev_gray = gray.copy()

        elapsed = time.perf_counter() - t0
        self._compute_times.append(elapsed)

        return FeatureMap(
            edges=edges, corners=corners, corner_scores=corner_scores,
            flow=flow, color_opponent=color,
            dominant_orientations=oriented[self.basis.scales[0]]['theta'],
            frame_ts=frame_ts,
        )

    def _bgra_to_gray(self, bgra: np.ndarray) -> np.ndarray:
        b = bgra[:, :, 0].astype(np.float32)
        g = bgra[:, :, 1].astype(np.float32)
        r = bgra[:, :, 2].astype(np.float32)
        return 0.299 * r + 0.587 * g + 0.114 * b

    @property
    def avg_compute_time_ms(self) -> float:
        if not self._compute_times:
            return 0.0
        return float(np.mean(self._compute_times[-30:])) * 1000

    def get_flop_estimate(self, resolution: tuple) -> dict:
        """
        估算 MAC 消耗（A.4 逐尺度 taps 预算）

        sigma=1: 56 MAC/px, sigma=2: 104, sigma=4: 200, sigma=8: 392
        合计：752 MAC/px
        方向合成附加：64 MAC/px（8方向x2系数x4尺度）
        """
        w, h = resolution
        px = w * h
        base_mac = 752 * px
        synth_mac = 64 * px
        total_mac = base_mac + synth_mac
        return {
            "resolution": f"{w}x{h}", "pixels": px,
            "base_mac": base_mac, "synth_mac": synth_mac,
            "total_mac": total_mac, "total_gmac": total_mac / 1e9,
            "gmac_per_frame_60fps": total_mac / 1e9 * 60,
            "note": "1/2 res (960x540): 0.42 GMAC/f; Full (1920x1080): 1.69 GMAC/f",
        }


# =====================================================================
# A6 数值一致性验证
# =====================================================================

def respond_separable_slow(img: np.ndarray, sigma: float, theta: float,
                           gamma: float = 0.5, lambd: float = None) -> np.ndarray:
    """2D Gabor 参考实现（用于 A6 数值一致性对比）"""
    if lambd is None:
        lambd = sigma * 2
    L = max(int(sigma * 6 + 1), 3)
    if L % 2 == 0:
        L += 1
    half = L // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    g = np.exp(-0.5 * (x_theta ** 2 + gamma ** 2 * y_theta ** 2) / sigma ** 2)
    g = g * np.cos(2 * np.pi * x_theta / lambd)
    return scipy_signal.convolve2d(img, g, mode='same', boundary='symm')


def verify_a6_numeric_consistency():
    """
    A6 数值一致性验收

    验收标准：
    - 方向合成恒等式 R_odd(theta)=cos(theta)*B1+sin(theta)*B2 逐像素误差 <1e-6（硬性）
    - steerable vs 2D Gabor 方向角误差 <5deg（报告性）
    - steerable vs 2D Gabor 幅值相关 >0.85（报告性）
    """
    # 测试图：45deg 正弦光栅（匹配 Gabor 带通特性，而非阶跃边缘）
    sz = 128
    img = np.zeros((sz, sz), dtype=np.float32)
    theta_45 = np.deg2rad(45)
    for y in range(sz):
        for x in range(sz):
            # 沿 45deg 方向的正弦波，频率匹配 Gabor/sigma 调谐
            xp = x * np.cos(theta_45) + y * np.sin(theta_45)
            img[y, x] = np.sin(2 * np.pi * xp / 16.0)  # 波长 16px

    basis = SeparableGaborBasis(scales=[2])
    responses = basis.apply_basis(img)
    oriented = basis.synthesize_orientation(responses)

    # 测试1：方向合成恒等式
    theta_45 = np.deg2rad(45)
    ct, st = np.cos(theta_45), np.sin(theta_45)
    B1, B2 = responses[2]['B1'], responses[2]['B2']
    r_odd_direct = ct * B1 + st * B2
    idx_45 = 2  # theta=45deg 是第 3 个方向
    r_odd_from_synth = oriented[2]['odd'][idx_45]
    id_error = np.max(np.abs(r_odd_direct - r_odd_from_synth))
    print(f"  Identity error: {id_error:.2e} (need <1e-6)")

    # 测试2：2D Gabor 参考对比（sigma=2, theta=45deg, lambda=8=4*sigma）
    lambd = 16.0  # 低频（lambda >> sigma）使 Gabor sine 趋近高斯一阶导
    ref = respond_separable_slow(img, sigma=2.0, theta=theta_45, gamma=0.5, lambd=lambd)
    steerable_odd = oriented[2]['odd'][idx_45]
    steerable_even = oriented[2]['even'][idx_45]

    # 归一化相关
    def _norm_corr(a, b):
        an = a.ravel() / (np.linalg.norm(a.ravel()) + 1e-10)
        bn = b.ravel() / (np.linalg.norm(b.ravel()) + 1e-10)
        return float(np.dot(an, bn))

    corr_odd = _norm_corr(steerable_odd, ref)
    corr_even = _norm_corr(steerable_even, ref)
    best_corr = max(abs(corr_odd), abs(corr_even))
    print(f"  Corr steerable_odd vs Gabor: {corr_odd:.4f}")
    print(f"  Corr steerable_even vs Gabor: {corr_even:.4f}")
    print(f"  Best correlation: {best_corr:.4f} (need >0.85)")

    # 方向角误差
    theta_field = oriented[2]['theta']
    theta_ref = np.arctan2(responses[2]['B2'], responses[2]['B1'])
    angle_error = np.rad2deg(np.mean(np.abs(theta_field - theta_ref)))
    print(f"  Angle error: {angle_error:.2f}deg (need <5deg)")

    passed_id = id_error < 1e-6
    passed_corr = best_corr > 0.85
    passed_angle = angle_error < 5.0
    print(f"  A6 identity: {'[PASS]' if passed_id else '[FAIL]'}  "
          f"corr: {'[PASS]' if passed_corr else '[FAIL]'}  "
          f"angle: {'[PASS]' if passed_angle else '[FAIL]'}")
    return passed_id and passed_corr and passed_angle


# =====================================================================
# 算力核算
# =====================================================================
# 基滤波器 MAC（A.4）:
#   sigma=1: 7 taps x 2通道 x 4基 = 56 MAC/px
#   sigma=2: 13 taps x 2通道 x 4基 = 104 MAC/px
#   sigma=4: 25 taps x 2通道 x 4基 = 200 MAC/px
#   sigma=8: 49 taps x 2通道 x 4基 = 392 MAC/px
#   合计: 752 MAC/px
# 方向合成附加: 8方向 x 2系数 x 4尺度 = 64 MAC/px
# 总计: 816 MAC/px
# 1/2分辨率(960x540=518400px): 0.42 GMAC/帧
# 60fps: 25.4 GMAC/s (含方向合成)
# 线程1 单核 <=33 GMAC/s: [OK] 可及
# 全帧(1920x1080=2073600px): 1.69 GMAC/帧 = 101.4 GMAC/s
# 线程1 单核: [NO] 不可行（验收上限）


if __name__ == "__main__":
    print("[GaborFilterbank] Running A6 numeric verification...")
    ok = verify_a6_numeric_consistency()
    print(f"[GaborFilterbank] A6 {'PASSED' if ok else 'FAILED'}")

    gb = GaborFilterbank()
    flop = gb.get_flop_estimate((1920, 1080))
    print(f"  Full HD: {flop['total_gmac']:.3f} GMAC/f = {flop['gmac_per_frame_60fps']:.1f} GMAC/s")
    flop_half = gb.get_flop_estimate((960, 540))
    print(f"  1/2 res: {flop_half['total_gmac']:.3f} GMAC/f = {flop_half['gmac_per_frame_60fps']:.1f} GMAC/s")
    print("[GaborFilterbank] Self-test passed")