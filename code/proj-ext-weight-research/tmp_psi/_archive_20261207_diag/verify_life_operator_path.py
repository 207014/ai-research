# 主线独立复核 B（life 通路盘点）的三项关键结论，在 S1 真实几何上跑。
# 不改任何源码；只调用 life 现成函数。
import sys
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.gdn import gdn_recurrent
from life.model.config import S1

print("S1:", "d", S1.d, "heads", S1.heads, "dk", S1.dk, "dv", S1.dv,
      "pattern", S1.pattern, "pkm_layers", S1.pkm_layers, "pkm_sub", S1.pkm_sub)

H, dk, dv = S1.heads, S1.dk, S1.dv
rng = np.random.default_rng(0)


def qr_basis(n, seed):
    A = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(A)
    return Q.astype(np.float32)


def run(keys, vals, query, g_val=0.0, beta=1.0):
    """keys/vals [T,dk or dv] 单头；返回读出与末态 S。"""
    T = keys.shape[0]
    k = torch.tensor(keys[None, None], dtype=torch.float32)
    v = torch.tensor(vals[None, None], dtype=torch.float32)
    q = torch.tensor(query[None, None], dtype=torch.float32)
    g = torch.full((1, 1, T), g_val, dtype=torch.float32)
    b = torch.full((1, 1, T), beta, dtype=torch.float32)
    S0 = torch.zeros(1, 1, dk, dv, dtype=torch.float32)
    out, S = gdn_recurrent(q, k, v, g, b, S0)
    return out.numpy(), S.numpy()


# 1) 正交基键装配一个 64x64 算子：S 应等于 M^T，读出应等于 M^T q
Q = qr_basis(dk, 0)                 # 行=正交键
M = rng.standard_normal((dk, dv)).astype(np.float32)
# delta 是误差驱动：S←S+k⊗β(v−Sᵀk)。要 S=Mᵀ 须喂 v_i = M k_i（不是 Mᵀk_i）。
vals = (M @ Q.T).T.astype(np.float32)
out, S = run(Q, vals, Q)
err_S = float(np.abs(S[0, 0] - M.T).max())
# 读出 out[t] = Sᵀ k_t = M k_t
err_read = float(np.abs(out[0, 0] - vals).max())
print("正交键装配 S==M^T 最大误差:", err_S, " 读出==M k_t 最大误差:", err_read)

# 2) 同键重写（覆写而非累加）：先写 M1 再写 M2，S 应为 M2^T
v1 = (M @ Q.T).T.astype(np.float32)
M2 = rng.standard_normal((dk, dv)).astype(np.float32)
v2 = (M2 @ Q.T).T.astype(np.float32)
keys2 = np.concatenate([Q, Q], 0)
vals2 = np.concatenate([v1, v2], 0)
q2 = np.concatenate([Q, Q], 0)
out2, S2 = run(keys2, vals2, q2)
print("同键重写 S==M2^T 最大误差:", float(np.abs(S2[0, 0] - M2.T).max()))

# 3) 随机非正交键（干涉）
R = rng.standard_normal((dk, dk)).astype(np.float32)
R /= np.linalg.norm(R, axis=1, keepdims=True)
vR = (M @ R.T).T.astype(np.float32)
outR, SR = run(R, vR, R)
den = np.linalg.norm(M.T)
print("随机单位键装配 相对误差:", float(np.linalg.norm(SR[0, 0] - M.T) / den))

# 4) onorm 剥尺度：读出方向是否随 S 整体缩放不变（用真实 onorm 形式）
def onorm(x, gamma, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * gamma

gamma = np.ones(dv, dtype=np.float32)
r1 = out[0, 0, -1]
for scale in (2.0, 10.0):
    r2 = r1 * scale
    a, b = onorm(r1, gamma), onorm(r2, gamma)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"onorm 尺度×{scale}: cos={cos:.6f}")