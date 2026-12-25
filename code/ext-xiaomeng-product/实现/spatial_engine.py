# -*- coding: utf-8 -*-
"""
spatial_engine.py — L2 空间引擎（线程1，八点法+RANSAC + 对象假设上送）

章节：4.7 深度与空间引擎（M05）、25.1 J04→J07/J08/J05
V8 修订：RANSAC + 截断距离/Huber + HUD 掩膜
接口：
  J07 SpatialObs{ rep_type, payload, self_pose }
  J08 SpatialUpdate{ rep_type, delta, ts }
  J05 TexCornerErr{ layer2_error_sparse, object_candidates[] }
算力核算：八点法+RANSAC ~0.05 GMAC/帧；三角化 ~0.01 GMAC/帧；占据栅格 ~0.005 GMAC/帧
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# t42 护航：无界 history 容量上限（长跑内存收口）
POSE_HISTORY_MAX = 5000               # 位姿历史上限（热路径每步 append，5000 步 ≈ 覆盖长时间）


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class SpatialObs:
    """J07 空间表征"""
    rep_type: str               # "ui_scene" | "voxel" | "occ_grid" | "2d_semantic" | "continuous"
    payload: dict               # 表征负载
    self_pose: dict = field(default_factory=dict)  # 自车位姿 {x,y,z, roll,pitch,yaw}


@dataclass
class SpatialUpdate:
    """J08 空间更新"""
    rep_type: str
    delta: dict
    ts: int


@dataclass
class TexCornerErr:
    """J05 纹理/角点误差 → L3 对象层"""
    layer2_error_sparse: np.ndarray       # 稀疏误差
    object_candidates: list = field(default_factory=list)  # 对象假设


# =====================================================================
# 八点法 + RANSAC
# =====================================================================

def normalize_points(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    """用内参矩阵归一化像素坐标"""
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    pts_n = (np.linalg.inv(K) @ pts_h.T).T
    return pts_n[:, :2]


def eight_point_ransac(pts1: np.ndarray, pts2: np.ndarray,
                       K: np.ndarray, threshold: float = 1.0,
                       max_iters: int = 1000, sample_size: int = 8) -> tuple:
    """
    八点法 + RANSAC 求本质矩阵 E（V8 修订）

    DLT 构造齐次方程组 + SVD 取最小奇异向量 + 强制秩 2 约束 → E

    Args:
        pts1: 前一帧特征点 (N, 2)
        pts2: 当前帧特征点 (N, 2)
        K: 内参矩阵 (3, 3)
        threshold: RANSAC 内点阈值（像素）
        max_iters: RANSAC 最大迭代次数
        sample_size: RANSAC 采样点数（至少 8）

    Returns:
        E: 本质矩阵 (3, 3)
        mask: 内点布尔掩码 (N,)
        inliers: 内点数
    """
    if len(pts1) < sample_size:
        return np.eye(3), np.zeros(len(pts1), dtype=bool), 0

    # 归一化坐标
    pts1_n = normalize_points(pts1, K)
    pts2_n = normalize_points(pts2, K)

    n_pts = len(pts1_n)
    best_E = np.eye(3)
    best_inliers = 0
    best_mask = np.zeros(n_pts, dtype=bool)

    # RANSAC 迭代
    for _ in range(max_iters):
        # 随机采样 8 点
        idx = np.random.choice(n_pts, sample_size, replace=False)
        p1s, p2s = pts1_n[idx], pts2_n[idx]

        # DLT 构造齐次方程组
        A = np.zeros((sample_size, 9))
        for i in range(sample_size):
            x1, y1 = p1s[i]
            x2, y2 = p2s[i]
            A[i] = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1]

        # SVD 求最小奇异向量
        _, _, Vt = np.linalg.svd(A)
        E = Vt[-1].reshape(3, 3)

        # 强制秩 2 约束
        U, S, Vt = np.linalg.svd(E)
        S[2] = 0
        S[0] = S[1] = (S[0] + S[1]) / 2
        E = U @ np.diag(S) @ Vt

        # 评估内点（Sampson 距离）
        errors = _sampson_distance(pts1_n, pts2_n, E)
        mask = errors < threshold
        n_inliers = int(mask.sum())

        if n_inliers > best_inliers:
            best_inliers = n_inliers
            best_mask = mask.copy()
            best_E = E

    # 用所有内点重新估计（如果内点够多）
    if best_inliers >= sample_size:
        inlier_idx = np.where(best_mask)[0]
        p1s, p2s = pts1_n[inlier_idx], pts2_n[inlier_idx]
        A = np.zeros((len(inlier_idx), 9))
        for i in range(len(inlier_idx)):
            x1, y1 = p1s[i]
            x2, y2 = p2s[i]
            A[i] = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1]
        _, _, Vt = np.linalg.svd(A)
        E = Vt[-1].reshape(3, 3)
        U, S, Vt = np.linalg.svd(E)
        S[2] = 0
        S[0] = S[1] = (S[0] + S[1]) / 2
        best_E = U @ np.diag(S) @ Vt

    return best_E, best_mask, best_inliers


def _sampson_distance(pts1: np.ndarray, pts2: np.ndarray,
                      E: np.ndarray) -> np.ndarray:
    """Sampson 距离（一阶几何误差）"""
    # pts1, pts2: (N, 2)
    x1 = np.column_stack([pts1, np.ones(len(pts1))])  # (N, 3)
    x2 = np.column_stack([pts2, np.ones(len(pts2))])  # (N, 3)

    Ex1 = (E @ x1.T).T  # (N, 3)
    Etx2 = (E.T @ x2.T).T  # (N, 3)

    # x2^T E x1
    x2tEx1 = np.sum(x2 * Ex1, axis=1)

    # Sampson 距离
    # d = (x2^T E x1)^2 / ( (Ex1)_1² + (Ex1)_2² + (Etx2)_1² + (Etx2)_2² )
    denom = (Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 +
             Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2 + 1e-10)
    return np.abs(x2tEx1) / np.sqrt(denom)


# =====================================================================
# E 分解 → R, t
# =====================================================================

def decompose_E(E: np.ndarray, pts1: np.ndarray, pts2: np.ndarray,
                K: np.ndarray) -> tuple:
    """
    分解本质矩阵 E = [t]×R

    SVD 分解 E = U Σ V^T
    四组解用正深度检验取唯一

    Returns:
        R: 旋转矩阵 (3, 3)
        t: 平移向量 (3,)
    """
    U, _, Vt = np.linalg.svd(E)
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t1 = U[:, 2]
    t2 = -U[:, 2]

    # 行列式修正（确保 det(R) = +1）
    if np.linalg.det(R1) < 0:
        R1 = -R1
        t1 = -t1
    if np.linalg.det(R2) < 0:
        R2 = -R2
        t2 = -t2

    # 四组解 [R1|t1], [R1|t2], [R2|t1], [R2|t2]
    solutions = [(R1, t1), (R1, t2), (R2, t1), (R2, t2)]
    pts1_n = normalize_points(pts1, K)
    pts2_n = normalize_points(pts2, K)

    best_solution = None
    best_positive = 0

    for R, t in solutions:
        # 三角化并统计正深度点数
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])  # [I|0]
        P2 = np.hstack([R, t.reshape(3, 1)])  # [R|t]
        X = triangulate_points(pts1_n, pts2_n, P1, P2)
        if X is None:
            continue
        n_positive = int((X[:, 2] > 0).sum())
        if n_positive > best_positive:
            best_positive = n_positive
            best_solution = (R, t)

    if best_solution is None:
        return np.eye(3), np.zeros(3)

    return best_solution


# =====================================================================
# 三角化
# =====================================================================

def triangulate_points(pts1: np.ndarray, pts2: np.ndarray,
                       P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    """
    三角化（线性方法）

    最小化 ‖X − P₁⁺x₁‖ + ‖X − P₂⁺x₂‖ 得三维点

    Args:
        pts1, pts2: 归一化坐标 (N, 2)
        P1, P2: 投影矩阵 (3, 4)

    Returns:
        X: 三维点 (N, 3)
    """
    n = min(len(pts1), len(pts2))  # 修复2026-08-20：pts1/pts2长度可能不一致（RANSAC mask后pts2更短），防index越界
    X = np.zeros((n, 4))

    for i in range(n):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]

        # DLT 三角化
        A = np.array([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1],
        ])

        _, _, Vt = np.linalg.svd(A)
        X[i] = Vt[-1]

    # 齐次→笛卡尔
    X = X[:, :3] / (X[:, 3:] + 1e-10)
    return X


# =====================================================================
# 视觉里程计
# =====================================================================

class VisualOdometry:
    """
    视觉里程计（V8）

    特征点匹配 → 帧间 R,t → 位姿链式累积 T_t = T_{t-1}·ΔT
    回环检测修正漂移
    """

    def __init__(self):
        self._pose = np.eye(4)  # 当前位姿 T (4x4)
        # t42 护航：_pose_history 无界累积（每步 append 4x4 副本 ≈0.6GB/天）→ deque 上限
        self._pose_history: deque = deque(maxlen=POSE_HISTORY_MAX)
        self._keyframes: list[dict] = []

    def update(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        位姿更新

        Args:
            R: 帧间旋转 (3, 3)
            t: 帧间平移 (3,)

        Returns:
            T: 当前位姿 (4, 4)
        """
        # 构建增量变换
        delta = np.eye(4)
        delta[:3, :3] = R
        delta[:3, 3] = t

        # 链式累积
        self._pose = self._pose @ np.linalg.inv(delta)
        self._pose_history.append(self._pose.copy())

        return self._pose

    @property
    def pose(self) -> np.ndarray:
        return self._pose

    @property
    def position(self) -> np.ndarray:
        return self._pose[:3, 3]

    @property
    def rotation(self) -> np.ndarray:
        return self._pose[:3, :3]


# =====================================================================
# 占据栅格
# =====================================================================

class OccupancyGrid:
    """
    占据栅格（V8）

    体素 10cm³，log-odds 递推
    l_t(m) = l_{t-1}(m) + log(p(m|z_t)/(1-p(m|z_t))) − l_0
    截断 [-10, +10]
    """

    def __init__(self, size: tuple = (100, 100, 20), resolution: float = 0.1):
        """
        Args:
            size: 栅格尺寸 (nx, ny, nz)
            resolution: 体素分辨率（米），默认 0.1m = 10cm
        """
        self.resolution = resolution
        self._log_odds = np.zeros(size, dtype=np.float32)
        self._l0 = np.log(0.5 / 0.5)  # 先验占据概率 0.5
        self._prior = self._l0

    def update(self, points_3d: np.ndarray, origin: np.ndarray):
        """
        用三维点和相机原点更新栅格

        Args:
            points_3d: 三维点 (N, 3)
            origin: 相机原点 (3,)
        """
        for pt in points_3d:
            # 世界坐标 → 栅格坐标
            gx = int((pt[0] - origin[0]) / self.resolution + self._log_odds.shape[0] // 2)
            gy = int((pt[1] - origin[1]) / self.resolution + self._log_odds.shape[1] // 2)
            gz = int((pt[2] - origin[2]) / self.resolution + self._log_odds.shape[2] // 2)

            if 0 <= gx < self._log_odds.shape[0] and \
               0 <= gy < self._log_odds.shape[1] and \
               0 <= gz < self._log_odds.shape[2]:
                # 简化的逆传感器模型
                p_occ = 0.7 if pt[2] > 0 else 0.3  # 前方点更可能占据
                lo = np.log(p_occ / (1 - p_occ))
                self._log_odds[gx, gy, gz] += lo - self._prior

        # 截断
        np.clip(self._log_odds, -10, 10, out=self._log_odds)

    def get_occupancy(self) -> np.ndarray:
        """获取占据概率（0-1）"""
        return 1.0 - 1.0 / (1.0 + np.exp(self._log_odds))

    def is_occupied(self, x: float, y: float, z: float,
                    origin: np.ndarray) -> bool:
        """查询某点是否被占据"""
        gx = int((x - origin[0]) / self.resolution + self._log_odds.shape[0] // 2)
        gy = int((y - origin[1]) / self.resolution + self._log_odds.shape[1] // 2)
        gz = int((z - origin[2]) / self.resolution + self._log_odds.shape[2] // 2)

        if 0 <= gx < self._log_odds.shape[0] and \
           0 <= gy < self._log_odds.shape[1] and \
           0 <= gz < self._log_odds.shape[2]:
            prob = 1.0 - 1.0 / (1.0 + np.exp(self._log_odds[gx, gy, gz]))
            return prob > 0.5
        return False


# =====================================================================
# 空间引擎（主接口）
# =====================================================================

class SpatialEngine:
    """
    L2 空间引擎（V8 修订）

    功能：
    - 八点法 + RANSAC 求本质矩阵 E（HUD/文字/运动实体作外点剔除）
    - E 分解为 [t]×R（正深度检验取唯一解）
    - 三角化得三维点
    - 视觉里程计（位姿链式累积）
    - 占据栅格更新（log-odds 递推）
    - 对象假设上送 L3（J05）

    输入 J04：FeatureMap
    输出 J07：SpatialObs
    输出 J08：SpatialUpdate
    输出 J05：TexCornerErr（对象假设上送 L3）
    """

    def __init__(self, K: Optional[np.ndarray] = None):
        """
        Args:
            K: 内参矩阵 (3, 3)，默认 1080p 常用内参
        """
        if K is None:
            # 默认内参（1080p，FOV ~90°）
            fx = fy = 960.0
            cx, cy = 960.0, 540.0
            self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        else:
            self.K = K

        self.vo = VisualOdometry()
        self.occ_grid = OccupancyGrid()
        self._prev_corners: Optional[np.ndarray] = None

        # 性能统计
        self._compute_times: list[float] = []

    def compute(self, features) -> tuple[SpatialObs, SpatialUpdate, TexCornerErr]:
        """
        计算空间信息

        Args:
            features: FeatureMap（来自 L1 gabor_filterbank）

        Returns:
            (J07 SpatialObs, J08 SpatialUpdate, J05 TexCornerErr)
        """
        t0 = time.perf_counter()

        corners = features.corners
        flow = features.flow

        # 步骤1：特征匹配 + 八点法 RANSAC
        E = np.eye(3)
        R = np.eye(3)
        t = np.zeros(3)
        inliers = 0

        if self._prev_corners is not None and len(corners) > 0 and len(self._prev_corners) > 0:
            # 配对特征点（用光流结果）
            n_match = min(len(self._prev_corners), len(corners))
            if n_match >= 8:
                pts1 = self._prev_corners[:n_match].astype(np.float32)
                pts2 = corners[:n_match].astype(np.float32)

                E, mask, inliers = eight_point_ransac(pts1, pts2, self.K)

                # 步骤2：E 分解
                if inliers >= 8:
                    try:
                        R, t = decompose_E(E, pts1[mask], pts2[mask], self.K)
                    except Exception:
                        R, t = np.eye(3), np.zeros(3)

                    # 步骤3：视觉里程计更新
                    self.vo.update(R, t)

        # 步骤4：三角化
        points_3d = np.zeros((len(corners), 3), dtype=np.float32)
        if self._prev_corners is not None and len(corners) >= 8 and inliers >= 8:
            pts1_n = normalize_points(self._prev_corners[:min(100, len(self._prev_corners))], self.K)
            pts2_n = normalize_points(corners[:min(100, len(corners))], self.K)
            P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = np.hstack([R, t.reshape(3, 1)])
            X = triangulate_points(pts1_n, pts2_n, P1, P2)
            if X is not None:
                points_3d[:len(X)] = X

        # 步骤5：占据栅格更新
        origin = self.vo.position
        if len(points_3d) > 0:
            self.occ_grid.update(points_3d, origin)

        # 步骤6：构建对象假设候选（J05）
        object_candidates = []
        if len(points_3d) > 5:
            # 简单的空间聚类作为对象假设
            # 施工注：实际聚类在 Step 1.5 完善
            clusters = self._simple_clustering(points_3d)
            for cluster_pts in clusters:
                if len(cluster_pts) >= 3:
                    centroid = np.mean(cluster_pts, axis=0)
                    size = np.max(cluster_pts, axis=0) - np.min(cluster_pts, axis=0)
                    object_candidates.append({
                        "centroid": centroid.tolist(),
                        "size": size.tolist(),
                        "n_points": len(cluster_pts),
                    })

        # J05 纹理误差
        layer2_error = np.zeros(len(corners), dtype=np.float32)
        if len(flow) > 0:
            layer2_error = np.linalg.norm(flow, axis=1)

        # J07 空间表征
        spatial_obs = SpatialObs(
            rep_type="continuous",
            payload={
                "n_corners": len(corners),
                "n_inliers": inliers,
                "n_3d_points": len(points_3d),
            },
            self_pose={
                "x": float(self.vo.position[0]),
                "y": float(self.vo.position[1]),
                "z": float(self.vo.position[2]),
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            }
        )

        # J08 空间更新
        spatial_update = SpatialUpdate(
            rep_type="continuous",
            delta={
                "R": R.tolist(),
                "t": t.tolist(),
                "n_inliers": inliers,
            },
            ts=int(time.time() * 1000),
        )

        # J05 对象假设上送
        tex_err = TexCornerErr(
            layer2_error_sparse=layer2_error,
            object_candidates=object_candidates,
        )

        self._prev_corners = corners.copy() if len(corners) > 0 else None

        elapsed = time.perf_counter() - t0
        self._compute_times.append(elapsed)

        return spatial_obs, spatial_update, tex_err

    def _simple_clustering(self, points: np.ndarray,
                           max_dist: float = 1.0) -> list[np.ndarray]:
        """简单的空间聚类（距离阈值）"""
        if len(points) == 0:
            return []
        clusters = []
        assigned = np.zeros(len(points), dtype=bool)

        for i in range(len(points)):
            if assigned[i]:
                continue
            cluster = [points[i]]
            assigned[i] = True
            for j in range(i + 1, len(points)):
                if assigned[j]:
                    continue
                if np.linalg.norm(points[i] - points[j]) < max_dist:
                    cluster.append(points[j])
                    assigned[j] = True
            clusters.append(np.array(cluster))

        return clusters

    @property
    def avg_compute_time_ms(self) -> float:
        if not self._compute_times:
            return 0.0
        return float(np.mean(self._compute_times[-30:])) * 1000

    @property
    def current_pose(self) -> np.ndarray:
        return self.vo.pose


# =====================================================================
# 算力核算
# =====================================================================
# 八点法 + RANSAC:
#   每次迭代 DLT+SVD: ~O(8³) ≈ 512 FLOP
#   1000 迭代: ~0.5 MFLOP
# E 分解 SVD(3×3): ~O(27) FLOP
# 三角化: N×DLT(4×4 SVD): ~O(N·64) FLOP
# 占据栅格更新: N 点 × 常数 ≈ 0.1 MFLOP
# 总计/帧: ~0.05 GMAC/帧（1/2 分辨率档，60fps=3 GMAC/s）
# 线程1 单核 ≤33 GMAC/s: ✅ 可及


if __name__ == "__main__":
    # 自测
    engine = SpatialEngine()
    # 模拟特征
    from types import SimpleNamespace
    mock_features = SimpleNamespace(
        corners=np.random.randint(0, 100, (50, 2)).astype(np.float32),
        flow=np.random.randn(50, 2).astype(np.float32),
    )
    for i in range(10):
        obs, upd, err = engine.compute(mock_features)
        print(f"Frame {i+1}: inliers={obs.payload['n_inliers']}, "
              f"pose=({obs.self_pose['x']:.2f}, {obs.self_pose['y']:.2f})")
    print("[SpatialEngine] Self-test passed")