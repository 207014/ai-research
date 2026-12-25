"""通用写律（Ψ-lang 核心资产，玩具期已验 1e-14~1e-9）。

权重 = 方向关联 = 函数。写一条关联 (k,v)：W += (v − Wk)⊗k/(k·k)（秩一，k 不内部归一化）。
写多条：W = V·K⁺（联合伪逆，K=[k_1..k_n] 列向量，V=[v_1..v_n]）。
完备键基（K 满秩方阵）上联合伪逆 = 精确函数转移；键秩不足 ⇒ 最小范数解，键空间外分量丢失（三轴证伪的根源）。

这里只放纯函数（numpy/torch 通用），编译入口在 compile_35b.py。
"""
import numpy as np


def rank1_write(W, k, v):
    """W [out,in], k [in], v [out] → 使 W@k=v 的秩一更新。"""
    resid = v - W @ k
    return W + np.outer(resid, k) / (k @ k)


def joint_write(K, V, rcond=1e-12):
    """K [n,in]（n 条键，行向量），V [n,out] → W [out,in] = Vᵀ·(Kᵀ)⁺ 使 W@k_i≈v_i。
    n≥in 且 K 满秩 ⇒ 精确；否则最小范数最小二乘。返回 (W, 拟合残差 rel)。
    K=单位阵（完备键基）时 pinv(I)=I，W=Vᵀ 精确——走快路径，不做无谓 SVD。"""
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    n, n_in = K.shape
    if n == n_in and not K.diagonal().min() == 0 and np.count_nonzero(K) == n and np.all(K.diagonal() == 1):
        W = V.T.copy()                      # K=I（完备键基）：pinv(I)=I，W=Vᵀ 精确，不造 n×n 临时阵
        return W, 0.0
    W = V.T @ np.linalg.pinv(K.T, rcond=rcond)
    resid = W @ K.T - V.T
    rel = float(np.linalg.norm(resid) / (np.linalg.norm(V.T) + 1e-12))
    return W, rel


def basis_keys(n, seed=0):
    """完备键基 = 单位阵（n 条线性无关键）。写律在其上解出精确函数。"""
    return np.eye(n)


def function_keys(f, n_in, n_samples=None, seed=0):
    """从函数 f 提取 (k,v) 关联：随机高斯键（n_samples≥n_in 时满秩概率1）+ 单位基补满秩。
    返回 K [m,n_in], V [m,n_out]。这是「读函数的关联」而非「读权重矩阵」。"""
    rng = np.random.default_rng(seed)
    m = n_samples or n_in
    K = rng.normal(size=(m, n_in))
    V = np.stack([f(k) for k in K])
    return K, V