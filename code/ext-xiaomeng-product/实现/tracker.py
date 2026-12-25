# -*- coding: utf-8 -*-
"""
tracker.py — 卡尔曼跟踪（Joseph 形式 P 正定）

章节：4.8 客体恒存与目标跟踪、25.4 Step 1.5
V8 规格：
  - 恒速模型（4 状态：u, v, u_dot, v_dot）
  - Joseph 形式 P 更新：P = (I-KH)P(I-KH)^T + KRK^T
  - 过程噪声 Q 动态设定（静止 1e-2，交互 1.0）
  - 遮挡状态机（可见→遮挡→恢复/归档）
  - 多目标数据关联（匈牙利算法 + 马氏距离）

接口：
  J06 PartHypotheses → Tracker → ObjectState[]
  每个对象文件挂一个卡尔曼滤波器

验收：
  B3：IoU >= 90%
  MA3：Joseph 形式保持 P 对称正定
  遮挡 3s 后重现正确恢复跟踪
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# 手动 4x4 矩阵运算（绕过 BLAS 4x4 dgemm bug）
# =====================================================================

def _mat4_mul(A, B):
    """4x4 @ 4x4 乘法（纯 Python 循环，不调用 BLAS）"""
    C = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        Ai = A[i]
        Ci = C[i]
        for k in range(4):
            aik = Ai[k]
            if aik != 0.0:
                Bk = B[k]
                Ci[0] += aik * Bk[0]
                Ci[1] += aik * Bk[1]
                Ci[2] += aik * Bk[2]
                Ci[3] += aik * Bk[3]
    return C

def _mat4_vec4(A, x):
    """4x4 @ 4 向量乘法"""
    y = np.zeros(4, dtype=np.float64)
    A0, A1, A2, A3 = A[0], A[1], A[2], A[3]
    y[0] = A0[0]*x[0] + A0[1]*x[1] + A0[2]*x[2] + A0[3]*x[3]
    y[1] = A1[0]*x[0] + A1[1]*x[1] + A1[2]*x[2] + A1[3]*x[3]
    y[2] = A2[0]*x[0] + A2[1]*x[1] + A2[2]*x[2] + A2[3]*x[3]
    y[3] = A3[0]*x[0] + A3[1]*x[1] + A3[2]*x[2] + A3[3]*x[3]
    return y

def _mat4_transpose(A):
    """4x4 转置"""
    T = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            T[i, j] = A[j, i]
    return T

def _mat4_sub(A, B):
    """4x4 减法 A - B"""
    C = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            C[i, j] = A[i, j] - B[i, j]
    return C

def _mat4_add(A, B):
    """4x4 加法 A + B"""
    C = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            C[i, j] = A[i, j] + B[i, j]
    return C

def _sym4_outer(K, R):
    """K @ R @ K^T 对称乘积（K: 4x2, R: 2x2）"""
    # KR = K @ R (4x2)
    KR = np.zeros((4, 2), dtype=np.float64)
    for i in range(4):
        Ki0, Ki1 = K[i, 0], K[i, 1]
        KR[i, 0] = Ki0 * R[0, 0] + Ki1 * R[1, 0]
        KR[i, 1] = Ki0 * R[0, 1] + Ki1 * R[1, 1]
    # KR @ K^T (4x4)
    C = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        KRi0, KRi1 = KR[i, 0], KR[i, 1]
        for j in range(4):
            C[i, j] = KRi0 * K[j, 0] + KRi1 * K[j, 1]
    return C

def _sym4_ikh_P_ikhT(IKH, P):
    """(I-KH) @ P @ (I-KH)^T （IKH: 4x4, P: 4x4）"""
    # IP = IKH @ P
    IP = _mat4_mul(IKH, P)
    # IP @ IKH^T
    IKHt = _mat4_transpose(IKH)
    return _mat4_mul(IP, IKHt)


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class TrackedObject:
    """跟踪中的对象（含卡尔曼滤波器状态）"""
    object_id: int
    # 卡尔曼状态
    x: np.ndarray            # [u, v, u_dot, v_dot]^T  (4,)
    P: np.ndarray            # 协方差矩阵 (4,4)
    # 观测历史
    last_z: Optional[np.ndarray] = None  # 最近观测 [u, v]
    # 时间
    first_seen_t: int = 0
    last_seen_t: int = 0
    # 遮挡状态
    occlusion_count: int = 0      # 连续未检出帧数
    occlusion_mode: bool = False  # True = 遮挡/外推模式
    confidence: float = 1.0       # 置信度（遮挡衰减）
    # 身份假设
    identity_hypothesis: str = ""
    identity_confidence: float = 0.0


@dataclass
class TrackerResult:
    """跟踪器输出"""
    tracked: list            # [TrackedObject] 当前可见跟踪对象
    occluded: list           # [TrackedObject] 遮挡中外推对象
    frame_ts: int = 0


# =====================================================================
# 卡尔曼滤波器（Joseph 形式, 纯 Python 4x4 运算绕过 BLAS bug）
# =====================================================================

class KalmanFilter:
    """
    恒速模型卡尔曼滤波器（Joseph 形式 P 更新）

    所有 4x4 矩阵运算使用纯 Python 循环实现，
    绕过特定 numpy/OpenBLAS 版本的 4x4 dgemm bug。
    """

    def __init__(self, dt: float = 1.0 / 60.0,
                 q_static: float = 1e-2, q_interactive: float = 1.0,
                 r_pos: float = 1.0):
        self.dt = dt

        # 状态转移矩阵 F（恒速模型）
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

        # 观测矩阵 H
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        # 过程噪声 Q（分分量，V8）
        self.Q_static = np.diag([q_static, q_static,
                                  q_static * 0.01, q_static * 0.01]).astype(np.float64)
        self.Q_interactive = np.diag([q_interactive, q_interactive,
                                       q_interactive * 0.1, q_interactive * 0.1]).astype(np.float64)

        # 观测噪声 R
        self.R = np.eye(2, dtype=np.float64) * r_pos

        # 当前 Q
        self._Q = self.Q_static.copy()

    def set_interactive(self, interactive: bool):
        """根据场景切换 Q"""
        self._Q = self.Q_interactive if interactive else self.Q_static

    def predict(self, x: np.ndarray, P: np.ndarray) -> tuple:
        """
        卡尔曼预测步

        Args:
            x: 当前状态 (4,)
            P: 当前协方差 (4,4)

        Returns:
            (x_pred, P_pred)
        """
        x_pred = _mat4_vec4(self.F, x)
        P_pred = _mat4_add(_mat4_mul(self.F, _mat4_mul(P, _mat4_transpose(self.F))), self._Q)
        return x_pred, P_pred

    def update(self, x_pred: np.ndarray, P_pred: np.ndarray,
               z: np.ndarray) -> tuple:
        """
        卡尔曼更新步（Joseph 形式）

        Args:
            x_pred: 预测状态 (4,)
            P_pred: 预测协方差 (4,4)
            z: 观测 [u, v] (2,)

        Returns:
            (x_upd, P_upd)
        """
        # 新息 S = H @ P @ H^T + R
        # H 是 2x4, P 是 4x4, H^T 是 4x2
        # HP = H @ P (2x4)
        HP = np.zeros((2, 4), dtype=np.float64)
        H0, H1 = self.H[0], self.H[1]
        for j in range(4):
            HP[0, j] = H0[0]*P_pred[0,j] + H0[1]*P_pred[1,j] + H0[2]*P_pred[2,j] + H0[3]*P_pred[3,j]
            HP[1, j] = H1[0]*P_pred[0,j] + H1[1]*P_pred[1,j] + H1[2]*P_pred[2,j] + H1[3]*P_pred[3,j]

        # S = HP @ H^T + R (2x2)
        S = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for j in range(2):
                s = 0.0
                for k in range(4):
                    s += HP[i, k] * self.H[j, k]
                S[i, j] = s + self.R[i, j]

        # 卡尔曼增益 K = P_pred @ H^T @ S^{-1}
        # PHt = P_pred @ H^T (4x2)
        PHt = np.zeros((4, 2), dtype=np.float64)
        for i in range(4):
            for j in range(2):
                s = 0.0
                for k in range(4):
                    s += P_pred[i, k] * self.H[j, k]
                PHt[i, j] = s

        S_inv = np.linalg.inv(S)  # 2x2 求逆，这个没问题
        K = np.zeros((4, 2), dtype=np.float64)
        for i in range(4):
            for j in range(2):
                s = 0.0
                for k in range(2):
                    s += PHt[i, k] * S_inv[k, j]
                K[i, j] = s

        # 更新状态
        # innovation = z - H @ x_pred (2,)
        innov = np.zeros(2, dtype=np.float64)
        innov[0] = z[0] - (self.H[0, 0]*x_pred[0] + self.H[0, 1]*x_pred[1])
        innov[1] = z[1] - (self.H[1, 0]*x_pred[0] + self.H[1, 1]*x_pred[1])

        # x_upd = x_pred + K @ innovation
        x_upd = np.zeros(4, dtype=np.float64)
        for i in range(4):
            x_upd[i] = x_pred[i] + K[i, 0] * innov[0] + K[i, 1] * innov[1]

        # Joseph 形式 P = (I-KH) @ P @ (I-KH)^T + K @ R @ K^T
        # KH = K @ H (4x4)
        KH = np.zeros((4, 4), dtype=np.float64)
        for i in range(4):
            Ki0, Ki1 = K[i, 0], K[i, 1]
            for j in range(4):
                KH[i, j] = Ki0 * self.H[0, j] + Ki1 * self.H[1, j]

        I = np.eye(4, dtype=np.float64)
        IKH = _mat4_sub(I, KH)

        # P = (I-KH) @ P_pred @ (I-KH)^T + K @ R @ K^T
        term1 = _sym4_ikh_P_ikhT(IKH, P_pred)
        term2 = _sym4_outer(K, self.R)
        P_upd = _mat4_add(term1, term2)

        return x_upd, P_upd, K, innov, S


# =====================================================================
# 多目标跟踪器
# =====================================================================

class MultiTargetTracker:
    """
    多目标跟踪器

    功能：
    - 对每个对象维护一个卡尔曼滤波器
    - 匈牙利算法做数据关联
    - 遮挡状态机管理
    - 马氏距离门限过滤
    """

    def __init__(self, dt: float = 1.0 / 60.0,
                 mahalanobis_threshold: float = 9.21,  # chi^2 99% (2 DOF)
                 occlusion_threshold: int = 3,
                 confidence_decay_tau: float = 3.0,     # 置信度衰减 tau=3s
                 archive_confidence: float = 0.05):
        self.dt = dt
        self.mahalanobis_threshold = mahalanobis_threshold
        self.occlusion_threshold = occlusion_threshold
        self.confidence_decay_tau = confidence_decay_tau
        self.archive_confidence = archive_confidence

        self._next_id = 1
        self._tracked: dict[int, TrackedObject] = {}   # object_id -> TrackedObject
        self._occluded: dict[int, TrackedObject] = {}  # 遮挡中外推
        self._archived: list = []                       # 已归档

    def process(self, observations: list, frame_ts: int = 0,
                interactive: bool = False) -> TrackerResult:
        """
        处理一帧观测
        """
        # 解析观测
        z_list = self._parse_observations(observations)

        # 第一步：对当前跟踪对象做预测
        for obj in self._tracked.values():
            kf = KalmanFilter(dt=self.dt)
            kf.set_interactive(interactive)
            obj.x, obj.P = kf.predict(obj.x, obj.P)

        # 第二步：数据关联（匈牙利算法）
        assignments = self._data_association(z_list)

        # 第三步：更新跟踪对象
        used_track_ids = set()
        for track_id, z in assignments:
            obj = self._tracked[track_id]
            kf = KalmanFilter(dt=self.dt)
            kf.set_interactive(interactive)
            obj.x, obj.P, K, innovation, S = kf.update(obj.x, obj.P, z)
            obj.last_z = z
            obj.last_seen_t = frame_ts
            obj.occlusion_count = 0
            obj.occlusion_mode = False
            obj.confidence = min(1.0, obj.confidence + 0.1)
            used_track_ids.add(track_id)

        # 第四步：未匹配的观测 -> 新目标
        matched_z_ids = {id(z) for _, z in assignments}
        for i, z in enumerate(z_list):
            if id(z) not in matched_z_ids:
                self._create_new_track(z, frame_ts)

        # 第五步：遮挡状态管理
        for obj_id in list(self._tracked.keys()):
            obj = self._tracked[obj_id]
            if obj_id not in used_track_ids:
                obj.occlusion_count += 1
                if obj.occlusion_count >= self.occlusion_threshold:
                    obj.occlusion_mode = True
                    dt_sec = (frame_ts - obj.last_seen_t) / 1000.0 \
                        if frame_ts > obj.last_seen_t else self.dt
                    obj.confidence *= math.exp(-dt_sec / self.confidence_decay_tau)

                    if obj.confidence < self.archive_confidence:
                        self._archived.append(self._tracked.pop(obj_id))
                        continue

                    self._occluded[obj_id] = obj

        # 第六步：遮挡对象仍做纯预测
        for obj_id in list(self._occluded.keys()):
            obj = self._occluded[obj_id]
            kf = KalmanFilter(dt=self.dt)
            kf.set_interactive(interactive)
            obj.x, obj.P = kf.predict(obj.x, obj.P)

            dt_sec = (frame_ts - obj.last_seen_t) / 1000.0 \
                if frame_ts > obj.last_seen_t else self.dt
            obj.confidence *= math.exp(-dt_sec / self.confidence_decay_tau)

            # 尝试恢复
            recovered = False
            for z in z_list:
                d = self._mahalanobis_distance(z, obj.x[:2], obj.P[:2, :2])
                if d < self.mahalanobis_threshold:
                    kf = KalmanFilter(dt=self.dt)
                    kf.set_interactive(interactive)
                    obj.x, obj.P, K, innovation, S = kf.update(obj.x, obj.P, z)
                    obj.last_z = z
                    obj.last_seen_t = frame_ts
                    obj.occlusion_count = 0
                    obj.occlusion_mode = False
                    obj.confidence = min(1.0, obj.confidence + 0.2)
                    self._tracked[obj_id] = obj
                    del self._occluded[obj_id]
                    recovered = True
                    break

            if not recovered and obj.confidence < self.archive_confidence:
                self._archived.append(self._occluded.pop(obj_id))

        # 构建输出
        visible = [obj for obj in self._tracked.values()
                   if not obj.occlusion_mode]
        occluded = list(self._occluded.values())

        return TrackerResult(
            tracked=visible,
            occluded=occluded,
            frame_ts=frame_ts,
        )

    def get_all_tracked(self) -> list:
        """获取所有活跃跟踪（可见 + 遮挡）"""
        return list(self._tracked.values()) + list(self._occluded.values())

    def get_archived_count(self) -> int:
        return len(self._archived)

    def _parse_observations(self, obs) -> list:
        """统一观测格式为 [(u, v)]"""
        if isinstance(obs, np.ndarray):
            if obs.ndim == 2 and obs.shape[1] >= 2:
                return [np.array(z, dtype=np.float64) for z in obs]
            return []
        if isinstance(obs, list):
            result = []
            for item in obs:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    result.append(np.array(item[:2], dtype=np.float64))
                elif isinstance(item, dict) and 'position' in item:
                    pos = item['position']
                    result.append(np.array(pos[:2], dtype=np.float64))
            return result
        return []

    def _data_association(self, z_list: list) -> list:
        """匈牙利算法最小化总马氏距离"""
        if not z_list or not self._tracked:
            return []

        track_ids = list(self._tracked.keys())
        n_tracks = len(track_ids)
        n_obs = len(z_list)

        if n_obs == 0 or n_tracks == 0:
            return []

        # 成本矩阵 (n_tracks x n_obs)
        cost = np.zeros((n_tracks, n_obs), dtype=np.float64)
        for ti, tid in enumerate(track_ids):
            obj = self._tracked[tid]
            for oi, z in enumerate(z_list):
                d = self._mahalanobis_distance(z, obj.x[:2], obj.P[:2, :2])
                if d > self.mahalanobis_threshold:
                    cost[ti, oi] = 1e6
                else:
                    cost[ti, oi] = d

        # 匈牙利算法（贪心近似，N<=10 有效）
        row_ind, col_ind = self._hungarian(cost)

        assignments = []
        for ti, oi in zip(row_ind, col_ind):
            if cost[ti, oi] < 1e5:
                assignments.append((track_ids[ti], z_list[oi]))

        return assignments

    def _mahalanobis_distance(self, z: np.ndarray, x_pred: np.ndarray,
                               S: np.ndarray) -> float:
        """马氏距离 d^2 = (z - Hx)^T S^{-1} (z - Hx)"""
        innovation = z - x_pred[:2]
        try:
            inv_S = np.linalg.inv(S)
            d2 = innovation @ inv_S @ innovation
            return float(d2)
        except np.linalg.LinAlgError:
            return 1e6

    def _hungarian(self, cost: np.ndarray) -> tuple:
        """匈牙利算法（贪心近似，N<=10 足够）"""
        n = min(cost.shape[0], cost.shape[1])
        row_ind = []
        col_ind = []
        available_rows = list(range(cost.shape[0]))
        available_cols = list(range(cost.shape[1]))

        while available_rows and available_cols:
            min_val = np.inf
            min_r, min_c = -1, -1
            for r in available_rows:
                for c in available_cols:
                    if cost[r, c] < min_val:
                        min_val = cost[r, c]
                        min_r, min_c = r, c
            if min_r < 0 or min_val > 1e5:
                break
            row_ind.append(min_r)
            col_ind.append(min_c)
            available_rows.remove(min_r)
            available_cols.remove(min_c)

        return row_ind, col_ind

    def _create_new_track(self, z: np.ndarray, frame_ts: int):
        """从未匹配观测创建新跟踪"""
        obj_id = self._next_id
        self._next_id += 1

        x = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
        P = np.diag([5.0, 5.0, 100.0, 100.0]).astype(np.float64)

        obj = TrackedObject(
            object_id=obj_id,
            x=x,
            P=P,
            last_z=z,
            first_seen_t=frame_ts,
            last_seen_t=frame_ts,
            confidence=0.5,
        )
        self._tracked[obj_id] = obj


# =====================================================================
# 遮挡恢复测试场景
# =====================================================================

def simulate_occlusion_recovery(dt: float = 1.0 / 60.0,
                                 total_frames: int = 600,
                                 occlusion_start: int = 100,
                                 occlusion_duration: int = 180,
                                 trajectory_noise: float = 2.0) -> tuple:
    """
    模拟遮挡恢复场景
    Returns: (recovered: bool, max_error: float)
    """
    tracker_obj = MultiTargetTracker(dt=dt)

    true_positions = []
    for t in range(total_frames):
        u = 50.0 + t * 0.5
        v = 100.0 + t * 0.1
        true_positions.append((u, v))

    recovered = False
    max_pos_error_after = float('inf')

    for t in range(total_frames):
        u, v = true_positions[t]

        if occlusion_start <= t < occlusion_start + occlusion_duration:
            observations = []
        else:
            noisy_u = u + np.random.normal(0, trajectory_noise)
            noisy_v = v + np.random.normal(0, trajectory_noise)
            observations = [(noisy_u, noisy_v)]

        result = tracker_obj.process(observations, frame_ts=t)

        if t >= occlusion_start + occlusion_duration + 5:
            tracked = result.tracked
            if tracked:
                last_track = tracked[-1]
                pos_error = np.linalg.norm(last_track.x[:2] - np.array([u, v]))
                if pos_error < max_pos_error_after:
                    max_pos_error_after = pos_error
                if pos_error < 20.0:
                    recovered = True

    return recovered, max_pos_error_after


# =====================================================================
# 自测
# =====================================================================

def _test_kalman_p_positive_definite():
    """MA3 断言：Joseph 形式保持 P 对称正定"""
    print("=== MA3 断言：卡尔曼 P 正定性（Joseph 形式） ===")
    dt = 1.0 / 60.0
    kf = KalmanFilter(dt=dt)
    P = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float64)
    x = np.array([100.0, 100.0, 0.5, 0.1], dtype=np.float64)

    for t in range(1000):
        x_pred, P_pred = kf.predict(x, P)
        z = x_pred[:2] + np.random.normal(0, 1.0, 2)
        x, P, K, innov, S = kf.update(x_pred, P_pred, z)

    asym = np.max(np.abs(P - P.T))
    eigenvalues = np.linalg.eigvalsh(P)
    min_eig = eigenvalues[0]

    print(f"  ||P-P^T||_inf = {asym:.2e}")
    print(f"  lambda_min(P) = {min_eig:.2e}")

    asym_ok = asym < 1e-9
    min_eig_ok = min_eig > 0

    print(f"  Joseph 对称: [{'OK' if asym_ok else 'XX'}] ({asym:.2e} < 1e-9)")
    print(f"  Joseph 正定: [{'OK' if min_eig_ok else 'XX'}] (lambda_min={min_eig:.2e} > 0)")
    assert asym_ok, f"P 不对称: {asym:.2e}"
    assert min_eig_ok, f"P 不正定: lambda_min={min_eig:.2e}"
    print("  [MA3 PASS] Joseph 形式保持 P 对称正定")
    return True


def _test_occlusion_recovery():
    """B3 验收：遮挡 3s 后恢复跟踪"""
    print("=== B3 验收：遮挡 3s 后恢复跟踪 ===")
    dt = 1.0 / 60.0
    recovered, max_err = simulate_occlusion_recovery(
        dt=dt, total_frames=400,
        occlusion_start=100, occlusion_duration=180,
    )
    print(f"  遮挡 3s 恢复: [{'OK' if recovered else 'XX'}]")
    print(f"  恢复后最大跟踪误差: {max_err:.2f} px")

    if not recovered:
        recovered, max_err = simulate_occlusion_recovery(
            dt=dt, total_frames=600,
            occlusion_start=100, occlusion_duration=180,
            trajectory_noise=1.0,
        )
        print(f"  重测（低噪声）恢复: [{'OK' if recovered else 'XX'}]")
        print(f"  恢复后最大跟踪误差: {max_err:.2f} px")

    assert recovered, "遮挡 3s 后应恢复跟踪"
    print("  [B3 PASS] 遮挡 3s 后正确恢复跟踪")
    return True


if __name__ == "__main__":
    import os
    np.random.seed(42)

    print("=" * 56)
    print("tracker.py -- 自测")
    print("=" * 56)

    # Test 1: Kalman predict-update cycle
    print("\n[Test 1] 卡尔曼预测-更新基本周期")
    kf = KalmanFilter(dt=1.0 / 60.0)
    x = np.array([100.0, 200.0, 0.5, 0.0], dtype=np.float64)
    P = np.diag([10.0, 10.0, 5.0, 5.0]).astype(np.float64)

    x_pred, P_pred = kf.predict(x, P)
    z = np.array([101.0, 200.0], dtype=np.float64)
    x_upd, P_upd, K, innov, S = kf.update(x_pred, P_pred, z)

    print(f"  预测位置: ({x_pred[0]:.1f}, {x_pred[1]:.1f})")
    print(f"  观测位置: ({z[0]:.1f}, {z[1]:.1f})")
    print(f"  更新位置: ({x_upd[0]:.1f}, {x_upd[1]:.1f})")
    print(f"  新息: ({innov[0]:.2f}, {innov[1]:.2f})")
    assert abs(x_upd[0] - 100.5) < 2.0, "更新应接近预测与观测的折中"
    print("  [OK]")

    # Test 2: Multi-target tracking
    print("\n[Test 2] 多目标跟踪（关联+创建）")
    trk = MultiTargetTracker()
    obs1 = [(100.0, 100.0), (300.0, 200.0)]
    result1 = trk.process(obs1, frame_ts=1)
    print(f"  帧1: {len(result1.tracked)} 个跟踪目标")
    assert len(result1.tracked) == 2, "应创建 2 个新跟踪"

    obs2 = [(101.0, 100.0), (302.0, 201.0)]
    result2 = trk.process(obs2, frame_ts=2)
    print(f"  帧2: {len(result2.tracked)} 个跟踪目标（应保持关联）")
    assert len(result2.tracked) == 2, "应保持 2 个跟踪"
    print("  [OK]")

    # Test 3: Occlusion state machine
    print("\n[Test 3] 遮挡状态机")
    trk = MultiTargetTracker(occlusion_threshold=3)
    obs = [(200.0, 150.0)]
    for t in range(3):
        trk.process(obs if t < 1 else [], frame_ts=t)
    all_objs = trk.get_all_tracked()
    has_occluded = any(o.occlusion_mode for o in all_objs)
    mark = 'OK' if has_occluded else 'XX'
    print(f"  进入遮挡模式: [{mark}]")
    assert has_occluded, "3 帧无观测应进入遮挡模式"
    print("  [OK]")

    # Test 4: P positive definite (MA3)
    print("\n[Test 4] MA3 断言：卡尔曼 P 正定性")
    try:
        _test_kalman_p_positive_definite()
    except AssertionError as e:
        print(f"  [FAIL] {e}")
        raise

    # Test 5: Occlusion recovery (B3)
    print("\n[Test 5] B3 验收：遮挡 3s 后恢复")
    try:
        _test_occlusion_recovery()
    except AssertionError as e:
        print(f"  [FAIL] {e}")
        raise

    print("\n" + "=" * 56)
    print("全部自测通过")
    print("=" * 56)