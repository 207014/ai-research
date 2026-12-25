"""最小二乘内核：Gram 累积在设备上用 fp32；小规模的正规方程搬到主机用 fp64 精确解。

为什么不是全程 fp32：右逆（WWᵀ）与带岭的 Gram 条件数在 1e4~1e8。实测 fp32 共轭梯度跑满 m 步残差仍大于 1
（64×64 良态方程残差 5.47），fp64 直接解精确到 1e-6。fp32 的精度撑不住这些方程。
为什么不全程 fp64：DML 不支持 fp64，也没有 linalg.solve（会静默回退 CPU）。
所以分工是：**大矩阵乘（Gram、算子作用、gather）留在设备上；线性求解这一步（几百见方的小矩阵）搬主机用 fp64。**
CPU 与 DML 走同一份代码。
"""
import torch


def gram(K, chunk=8192):
    """KᵀK（设备上 fp32，分块累加）。"""
    G = None
    for i in range(0, K.shape[0], chunk):
        Kc = K[i:i + chunk]
        G = Kc.T @ Kc if G is None else G + Kc.T @ Kc
    return G


def host_solve(G, B, lam=0.0):
    """解 (G + lam·mean(diag(G))·I)·X = B，G 对称正定。G、B 在任意设备上；求解搬到主机用 fp64。
    lam 是相对量：跟着 Gram 自己的尺度走，不是一个定死的小数。
    约定：G [m,m] 配 B [N,m]；G [C,m,m] 配 B [C,m]（每批一个右端）、[C,k,m]（右端在最后一维）或 [C,m,k]（右端在倒数第二维）。
    返回与 B 同形状、同设备同 dtype。"""
    m = G.shape[-1]
    reg = lam * G.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)          # [C,1] 或 [1]
    i = torch.arange(m, device=G.device)
    eye = (i[:, None] == i[None, :]).to(G.dtype)
    Gd = (G + reg.unsqueeze(-1) * eye).to("cpu", torch.float64)
    Bd = B.to("cpu", torch.float64)
    if Gd.dim() == 2:                                    # [m,m] · Xᵀ = Bᵀ
        Xd = torch.linalg.solve(Gd, Bd.T).T
    elif Bd.dim() == Gd.dim() - 1:                       # 每批一个右端 [C,m]
        Xd = torch.linalg.solve(Gd, Bd.unsqueeze(-1)).squeeze(-1)
    elif Bd.shape[-1] == m:                              # 右端在最后一维 [C,k,m]
        Xd = torch.linalg.solve(Gd, Bd.transpose(-1, -2)).transpose(-1, -2)
    else:                                                # 右端在倒数第二维 [C,m,k]
        Xd = torch.linalg.solve(Gd, Bd)
    return Xd.to(device=B.device, dtype=B.dtype)


def solve_ls(K, Y, lam=0.0):
    """写律的「改量」形：ΔW = Y·K⁺（K [N,in]、Y [N,out]）→ [out,in]。
    目标 = 当前输出 + Y 时，W 的最小二乘解就是 W + ΔW。"""
    return host_solve(gram(K), Y.T @ K, lam)


def right_inv(W, r, lam=0.0):
    """最小范数拉回 r·W⁺ = r·(WWᵀ)⁻¹·W。W [out,in]，r [N,out] → [N,in]（W 列空间里的最小范数解）。"""
    return host_solve(W @ W.T, r, lam) @ W


def rms(x):
    return x.pow(2).mean(-1).sqrt()


def silu_deriv(p):
    s = torch.sigmoid(p)
    return s * (1 + p * (1 - s))


def quad_step(r, f):
    """回退线搜索：f(η) = 按 η 倍的步子走完后，函数**实际交付**的改变量。
    先按 1 走；交付后残差变小就收；否则减半再试；都不如不动就再往小处试，最后都不行就不动。
    步长由函数自己的响应定，不是定死的常数。线性步（输出侧）按 1 走必然变小，不需要它。"""
    e0 = (r * r).sum()
    for e in (1.0, 0.5, 0.1, 0.01):
        d = f(e)
        if bool(((r - d) ** 2).sum() < e0):
            return e, d
    return 0.0, torch.zeros_like(r)
