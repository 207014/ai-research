"""逐块求解。每一步：解线性最小二乘 → 用函数自己的响应定步长 → 记下实际交付了多少（从残差里扣掉）。

每块四步（自顶向下时逐块调用，r 就地更新）：
  1 混合器输出侧   GDN wo / SWA wo + MemRead wo   线性，线搜索必给 1
  2 FFN·PKM 输出侧 w3 / PKM w2                   线性
  3 FFN·PKM 输入侧 w1·w2（Gauss-Newton）/ 值表（联合最小二乘）  非线性或换键
  4 混合器输入侧   GDN wv / SWA wv                键 = ∂输出/∂该权重（effective）或位置自身的输入（naive）

第 4 步是负责人点名的坑：v(s) 被所有 t≥s 读。effective 的键是 o(t) 对 wv 的雅可比
K_i(t) = Σ_s a(t,s)·silu'(p_i(s))·xc_i(s)（xc = 值通道卷积作用在输入上；一个 chunk 的窗口接成一条序列，
状态跨窗口带），naive 的键只有 s=t 那一项。
"""
import torch
import torch.nn.functional as F

from life.model.memory import PKMemory
from life.model.model import FFN
from life.train.writelaw.capture import gdn_run, swa_from_capture
from life.train.writelaw.linalg import gram, host_solve, quad_step, right_inv, rms, silu_deriv, solve_ls


class BlockCap:
    """一块在一个 chunk 上的样本量（按窗口顺序拼好）。"""

    def __init__(self, model, l, recs):
        self.cfg, self.blk, self.l, self.recs = model.cfg, model.blocks[l], l, recs
        self.nw = len(recs)
        self.B, self.T = recs[0]["ids"].shape
        self.N = self.nw * self.B * self.T
        self.D = self.cfg.d

    def flat(self, name):
        return torch.cat([r[self.l][name].reshape(self.B * self.T, -1) for r in self.recs])

    def rows(self, r, wi):
        return r[wi * self.B * self.T:(wi + 1) * self.B * self.T]

    def last(self, d):
        return d.view(self.nw, self.B, self.T, -1)[-1]


@torch.no_grad()
def block_mix_out(bc, r, opt):
    """混合器输出侧。G 块：wo 的键是 u；A 块：SWA wo 与 MemRead wo 对块输出相加 ⇒ 键并排做联合伪逆。"""
    blk = bc.blk
    lam = opt["ridge"]
    r0 = float(rms(r).mean())
    if blk.kind == "G":
        mix = blk.mix
        U = bc.flat("u")
        dW = solve_ls(U, r, lam)
        mix.wo.weight.copy_(mix.wo.weight + dW)
        Wo = mix.wo.weight
    else:
        mix = blk.mix
        m_ = mix.H * mix.dh
        mkey = torch.zeros(bc.N, bc.D, dtype=r.dtype, device=r.device)
        for rec in bc.recs:
            c = rec[bc.l]
            if "mkey" in c:                                   # MemRead 的键按段算，摊回每个 token
                gi = c["cross"][1]["grp"]
                valid = gi >= 0
                mkey.index_add_(0, gi[valid], c["mkey"][valid])
        U = torch.cat([bc.flat("o"), mkey], -1)
        dW = solve_ls(U, r, lam)
        mix.wo.weight.copy_(mix.wo.weight + dW[:, :m_])
        blk.cross.wo.weight.copy_(blk.cross.wo.weight + dW[:, m_:])
        Wo = torch.cat([mix.wo.weight, blk.cross.wo.weight], 1)
    dy = U @ dW.T
    r -= dy
    return {"xm": bc.flat("x") + U @ Wo.T, "pred": bc.last(dy), "r0": r0, "r": float(rms(r).mean())}


def _pkm_parts(bc, xf):
    """PKM 在当前权重、当前输入上的读值路径：门、格子、有效权重、y_pkm。"""
    ffn = bc.blk.ffn
    gate = F.silu(ffn.w1(xf))
    idx, w, room = ffn.lookup(xf)                                          # eval 模式：纯计算，不记使用次数
    om = room[..., None] * w                                              # [N,H,k] 每格在本 token 的有效权重
    y_pkm = (om[..., None] * F.embedding(idx, ffn.values[0].weight)).sum((1, 2))
    return gate, idx, om, y_pkm


@torch.no_grad()
def block_ffn_out(bc, xm, r, opt):
    """FFN / PKM 输出侧。键在混合器改完后重算（是新的）。返回 xf、h（进门 w3/w2 的量）与 PKM 的读值路径。"""
    ffn = bc.blk.ffn
    lam = opt["ridge"]
    r0 = float(rms(r).mean())
    xf = bc.blk.n2(xm)
    pk = None
    if isinstance(ffn, FFN):
        h = F.silu(ffn.w1(xf)) * ffn.w2(xf)
        dW3 = solve_ls(h, r, lam)
        ffn.w3.weight.copy_(ffn.w3.weight + dW3)
        dy = h @ dW3.T                                          # 只交付改变量（r 是「该补的量」，不含这一层原本的输出）
    else:
        gate, idx, om, y_pkm = _pkm_parts(bc, xf)
        h = y_pkm * gate
        dW2 = solve_ls(h, r, lam)
        ffn.w2.weight.copy_(ffn.w2.weight + dW2)
        dy = h @ dW2.T
        pk = (gate, idx, om, y_pkm)
    r -= dy
    return {"xf": xf, "h": h, "pk": pk, "pred": bc.last(dy), "r0": r0, "r": float(rms(r).mean())}


@torch.no_grad()
def block_ffn_in(bc, st, r, opt):
    """FFN 输入侧 w1·w2：目标经 w3 的右逆拉回到 h；silu(a)·b 的最小范数 Gauss-Newton 一步把同一个 δh 拆给 (a,b)。
    步长由线搜索定：线性化在大步长下不准，函数自己说该走多远。"""
    ffn = bc.blk.ffn
    lam = opt["ridge"]
    xf, h = st["xf"], st["h"]
    W3 = ffn.w3.weight
    a, b = ffn.w1(xf), ffn.w2(xf)
    rho = right_inv(W3, r, lam)                                         # [N,ffn]
    sa, sb = F.silu(a), F.silu(b)
    da, db = silu_deriv(a) * b, sa                                           # ∂h/∂a、∂h/∂b
    den = da * da + db * db
    den = den + lam * den.mean() + 1e-30                                     # 相对阻尼：饱和单元不让它把步子放大成噪声
    w10, w20 = ffn.w1.weight, ffn.w2.weight
    dW1 = solve_ls(xf, a + rho * da / den, lam) - w10
    dW2 = solve_ls(xf, b + rho * db / den, lam) - w20
    da1, db1 = xf @ dW1.T, xf @ dW2.T
    r0 = float(rms(r).mean())
    eta, dy = quad_step(r, lambda e: (F.silu(a + e * da1) * (b + e * db1) - h) @ W3.T)
    w10.copy_(w10 + eta * dW1)
    w20.copy_(w20 + eta * dW2)
    r -= dy
    lin = (da * da1 + sb * db1) @ W3.T                                       # 一阶预测（Gauss-Newton 的线性化）
    return {"pred": bc.last(dy), "lin": bc.last(lin), "eta": eta, "r0": r0, "r": float(rms(r).mean())}


def _value_cg(nrows, d, idx, om, gate, rho, lam, max_iter, chunk=2048):
    """值表的联合最小二乘（写律用在稀疏值表上）：min_δV Σ_n ‖rho_n − Σ_c jw_{n,c} ⊙ δV[idx_{n,c}]‖² + λ‖δV‖²。
    每个 token 读 H·k 个格子——逐格各算各的会把同一份目标记 H·k 遍，所以必须联合解。
    矩阵自由：J·P = Σ_c jw⊙P[idx]（gather 求和），Jᵀ·u = 按格 index_add；全程留在设备上、fp32。
    解法：共轭梯度解正规方程（JᵀJ + λI），截断到 max_iter 拍或残差不再下降为止（迭代写律）。
    不用 Jacobi：token 读多个格子时 D⁻¹JᵀJ 的最大特征值约 (1+√(读数/被读数))² > 2，Jacobi 会发散。
    返回 (δV, 拍数, 真残差相对值)。"""
    jw = om[..., None] * gate[:, None, None, :]                                # [N,H,k,D] 每个 token 在每格上的有效系数
    C = idx.shape[1] * idx.shape[2]
    fl = jw.reshape(idx.shape[0], C, d)
    flat = idx.reshape(-1)
    lam_abs = lam * (fl * fl).sum() / nrows                                     # 相对岭：跟算子自己的尺度走

    def J(P):
        out = torch.empty_like(rho)
        for i in range(0, idx.shape[0], chunk):
            out[i:i + chunk] = (fl[i:i + chunk] * P[idx[i:i + chunk]].reshape(-1, C, d)).sum(1)
        return out

    def JT(u):
        out = torch.zeros(nrows, d, dtype=u.dtype, device=u.device)
        for i in range(0, idx.shape[0], chunk):
            out.index_add_(0, flat[i * C:(i + chunk) * C], (fl[i:i + chunk] * u[i:i + chunk, None, :]).reshape(-1, d))
        return out

    def A(P):
        return JT(J(P)) + lam_abs * P

    b = JT(rho)
    x = torch.zeros(nrows, d, dtype=fl.dtype, device=fl.device)
    r, p = b.clone(), b.clone()
    bn = b.norm().clamp(min=1e-30)
    rs, it = (r * r).sum(), 0
    for it in range(1, max_iter + 1):
        Ap = A(p)
        al = rs / (p * Ap).sum().clamp(min=1e-30)
        x, r = x + al * p, r - al * Ap
        rs_new = (r * r).sum()
        if bool(rs_new.sqrt() <= 1e-5 * bn) or not bool(rs_new < rs):          # 够准了，或残差不再下降
            break
        p = r + (rs_new / rs.clamp(min=1e-30)) * p
        rs = rs_new
    return x, it, float((b - A(x)).norm() / bn)

    def J(P):
        out = torch.empty_like(rho)
        for i in range(0, idx.shape[0], chunk):
            out[i:i + chunk] = (fl[i:i + chunk] * P[idx[i:i + chunk]].reshape(-1, C, d)).sum(1)
        return out

    def JT(u):
        out = torch.zeros(nrows, d, dtype=u.dtype, device=u.device)
        for i in range(0, idx.shape[0], chunk):
            out.index_add_(0, flat[i * C:(i + chunk) * C], (fl[i:i + chunk] * u[i:i + chunk, None, :]).reshape(-1, d))
        return out

    diag = JT(torch.ones_like(rho))                                             # 每格每维的 Σ jw²
    den = diag + lam_abs
    x = torch.zeros(nrows, d, dtype=fl.dtype, device=fl.device)
    r0 = rho.pow(2).mean().sqrt().clamp(min=1e-30)
    r_prev, r_cur, it = r0, r0, 0
    for it in range(1, max_sweeps + 1):
        res = rho - J(x)
        r_cur = res.pow(2).mean().sqrt()
        if it > 1 and bool(r_cur >= 0.9 * r_prev):                              # 不再明显下降：用上一拍的解
            break
        r_prev = r_cur
        x = (JT(res) + diag * x) / den
    return x, it, float(r_cur / r0)


@torch.no_grad()
def block_pkm_in(bc, st, r, opt):
    """PKM 值表：g = y_pkm ⊙ silu(W1·xf)，y_pkm = Σ_格 om·V[格]。块的目标经 w2 的右逆拉回到 g 空间（记 rho）；
    目标就是 rho 本身，雅可比里已经带着门（∂g/∂V = om·gate），不再另除门；
    对值表做联合最小二乘，步长由线搜索定。"""
    ffn = bc.blk.ffn
    lam = opt["ridge"]
    gate, idx, om, y_pkm = st["pk"]
    Vt = ffn.values[0].weight
    W2 = ffn.w2.weight
    rho = right_inv(W2, r, lam)                                   # 块的目标经 w2 的右逆拉回到 g（门不动）
    r0 = float(rms(r).mean())
    V0 = Vt.clone()
    dV, it, res = _value_cg(V0.shape[0], V0.shape[1], idx, om, gate, rho, lam, opt["pkm_max_iter"])
    eta, dy = quad_step(r, lambda e: ((om[..., None] * F.embedding(idx, V0 + e * dV)).sum((1, 2)) - y_pkm) * gate @ W2.T)
    Vt.copy_(V0 + eta * dV)
    r -= dy
    return {"pred": bc.last(dy), "eta": eta, "cg_iters": it, "cg_res": res, "r0": r0, "r": float(rms(r).mean())}


def _tri_inv(A, C):
    """(I − A)⁻¹，A 严格下三角 [B,H,N,C,C]。CPU 上用三角求解；DML 上没有这个算子（会静默回退 CPU），
    改用前代法逐行推：T_i = e_i + Σ_{j<i} A_ij·T_j（同一个解，每一步都在设备上算）。"""
    eye = torch.eye(C, dtype=A.dtype, device=A.device).expand_as(A)
    if A.device.type == "cpu":
        return torch.linalg.solve_triangular(eye - A, eye, upper=False, unitriangular=True)
    rows = [eye[..., i, :] for i in range(C)]
    for i in range(1, C):
        rows[i] = rows[i] + A[..., i, :i] @ torch.stack(rows[:i], -2)
    return torch.stack(rows, -2)


def _delta_mix(q, k, V, gg, beta, S, C):
    """delta 递推对**向量值**的同式版（gdn_chunk 只广播向量值，这里 V [B,H,T,dv,D]）：返回 o = Σ_s a(t,s)·V(s) 与新状态。
    公式与 gdn_chunk 逐行相同，只是 beta 多广播一维、状态把 dv·D 并成一行。"""
    B, H, T, dk = q.shape
    dv, D = V.shape[-2], V.shape[-1]
    pad = (-T) % C
    if pad:
        q, k, V = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(V, (0, 0, 0, 0, 0, pad))
        gg, beta = F.pad(gg, (0, pad)), F.pad(beta, (0, pad))
    N = q.shape[2] // C
    q, k, V = q.reshape(B, H, N, C, dk), k.reshape(B, H, N, C, dk), V.reshape(B, H, N, C, dv, D)
    gg, beta = gg.reshape(B, H, N, C), beta.reshape(B, H, N, C)
    vb, kb = V * beta[..., None, None], k * beta[..., None]
    gc = gg.cumsum(-1)
    i = torch.arange(C, device=q.device)
    lower, strict = (i[:, None] >= i[None, :]).to(q.dtype), (i[:, None] > i[None, :]).to(q.dtype)
    decay = (gc[..., :, None] - gc[..., None, :]).exp() * lower
    Tm = _tri_inv(-((kb @ k.transpose(-1, -2)) * decay) * strict, C)
    u = Tm @ vb.reshape(B, H, N, C, dv * D)                                   # [B,H,N,C,dv·D]
    w = Tm @ (kb * gc.exp()[..., None])                                        # [B,H,N,C,dk]
    S2 = S.reshape(B, H, dk, dv * D)
    outs = []
    for n in range(N):
        qn, kn = q[:, :, n], k[:, :, n]
        attn = ((qn @ kn.transpose(-1, -2)) * decay[:, :, n]) * lower
        v_new = (u[:, :, n] - w[:, :, n] @ S2).reshape(B, H, C, dv * D)
        outs.append((qn * gc[:, :, n, :, None].exp()) @ S2 + attn @ v_new)
        last = gc[:, :, n, -1]
        S2 = S2 * last.exp()[..., None, None] + (kn * (last[..., None] - gc[:, :, n]).exp()[..., None]).transpose(-1, -2) @ v_new
    return torch.stack(outs, 2).reshape(B, H, N * C, dv * D)[:, :, :T].reshape(B, H, T, dv, D), S2.reshape(B, H, dk, dv, D)


@torch.no_grad()
def block_mix_in(bc, r, opt):
    """混合器输入侧 wv。键 = ∂输出/∂wv（effective）或位置自身的输入（naive）。"""
    return _wv_gdn(bc, r, opt) if bc.blk.kind == "G" else _wv_swa(bc, r, opt)


def _xc(g, xn, hx, kk):
    """值通道卷积作用在输入上：xc_i(s) = Σ_j c_{i,j}·xn(s−j) → [B,H,T,dv,D]（D 维原样保留）。
    预激活 p_i(s) = xc_i(s)·W_i —— 卷积与 wv 可交换：conv(wv·xn) = wv·conv(xn)。
    只用广播乘加（不用分组卷积）：每个 (通道, 维) 的抽头对输入是同一组数。"""
    T = xn.shape[1]
    tv = g.conv.weight[-g.H * g.dv:, 0, -kk:].flip(-1).view(g.H, g.dv, kk)     # tv[..., j] 配 xn(s−j)
    xa = torch.cat([hx, xn], 1)                                               # [B,T+kk−1,D]
    out = None
    for j in range(kk):
        t = tv[:, :, j][None, :, None, :, None] * xa[:, kk - 1 - j: kk - 1 - j + T][:, None, :, None, :]
        out = t if out is None else out + t
    return out                                                                 # [B,H,T,dv,D]


def _wv_gdn(bc, r, opt):
    """GDN 的 wv。o(t) = Σ_{s≤t} a(t,s)·silu(xc_i(s)·W_i) + (继承状态的贡献)，对 v 严格线性。
    目标 Δo：块的误差 → wo 的右逆 → 门 → onorm 的逆（最小范数，切向分量归一化会吃掉）。
    effective：键 K_i(t) = Σ_s a(t,s)·silu'(p_i(s))·xc_i(s) —— o(t) 对 W_i 的雅可比，用「拿 sp·xc 当值跑一遍 delta 递推」
               得到（值是 D 维向量，状态 [B,H,dk,dv,D]，跨窗口带）。
    naive：    位置独立，键只有 s=t 那一项（把这一层当成逐位置 MLP）。
    步长由线搜索定：换了 wv 就把全部窗口按新权重重跑一遍，看 u 实际变了多少。"""
    g, cfg, D = bc.blk.mix, bc.cfg, bc.D
    H, dv, dk, kk = g.H, g.dv, g.dk, cfg.conv_k
    B, T = bc.B, bc.T
    lam = opt["ridge"]
    Wo, wv0 = g.wo.weight, g.wv.weight.clone()
    naive = opt["vkey"] == "naive"
    G = torch.zeros(H, dv, D, D, dtype=r.dtype, device=r.device)
    Cx = torch.zeros(H, dv, D, dtype=r.dtype, device=r.device)
    Sx = torch.zeros(B, H, dk, dv, D, dtype=r.dtype, device=r.device)
    u_old = []
    for wi, rec in enumerate(bc.recs):
        c = rec[bc.l]
        R = gdn_run(g, c["xn"], rec["st0"].get(bc.l))
        u_old.append(c["u"].reshape(B * T, H * dv))
        hx = c["hist_xn"][:, c["hist_xn"].shape[1] - (kk - 1):]
        xc = _xc(g, c["xn"], hx, kk)                                                    # [B,H,T,dv,D]
        p = (xc * wv0.view(H, dv, D)[None, :, None]).sum(-1)                          # [B,H,T,dv] 预激活
        V = silu_deriv(p).unsqueeze(-1) * xc                                           # [B,H,T,dv,D]
        if naive:                                                                # 只管自己这个位置的输出
            K = V * ((R["q"] * R["k"]).sum(-1) * R["beta"])[..., None, None]    # a(t,t)·sp(t)·xc(t)
        else:
            K, Sx = _delta_mix(R["q"], R["k"], V, R["gg"], R["beta"], Sx, cfg.chunk)
        Kf = K.permute(1, 3, 0, 2, 4).reshape(H, dv, B * T, D)
        G += Kf.transpose(-1, -2) @ Kf
        rho = right_inv(Wo, bc.rows(r, wi), lam).view(B, T, H, dv)
        on = rho / R["gate"] / g.onorm.weight
        o = R["o"].transpose(1, 2)                                                     # [B,T,H,dv]
        obar = o / o.pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-12)
        on = on - obar * (obar * on).sum(-1, keepdim=True)
        dO = (on * rms(o)[..., None]).transpose(1, 2)                                  # [B,H,T,dv]
        Cx += (Kf.transpose(-1, -2) @ dO.permute(1, 3, 0, 2).reshape(H, dv, B * T, 1)).squeeze(-1)
    dW = host_solve(G, Cx, lam).reshape(H * dv, D)

    def f(e):
        g.wv.weight.copy_(wv0 + e * dW)
        out, st = [], None
        for wi, rec in enumerate(bc.recs):
            R = gdn_run(g, rec[bc.l]["xn"], st)
            st = {"S": R["S"], "conv": R["conv"]}
            out.append((R["u"].reshape(B * T, H * dv) - u_old[wi]) @ Wo.T)
        return torch.cat(out)
    r0 = float(rms(r).mean())
    eta, dy = quad_step(r, f)
    g.wv.weight.copy_(wv0 + eta * dW)
    r -= dy
    return {"pred": bc.last(dy), "eta": eta, "r0": r0, "r": float(rms(r).mean())}


def _wv_swa(bc, r, opt):
    """SWA 的 wv。o(t) = Σ_s a(t,s)·v(s)，v = W_v·xn 无非线性 ⇒ 键是 Σ_s a(t,s)·xn(s)（缓存里的旧位置也参与）。"""
    a, cfg, D = bc.blk.mix, bc.cfg, bc.D
    H, Hkv, dh = a.H, a.Hkv, a.dh
    B, T = bc.B, bc.T
    lam = opt["ridge"]
    Wo, wv0 = a.wo.weight, a.wv.weight.clone()
    G = torch.zeros(H, D, D, dtype=r.dtype, device=r.device)
    Cx = torch.zeros(H, dh, D, dtype=r.dtype, device=r.device)               # 右端：每头 dh 行、每行 D 维
    parts, o_old = [], []
    for wi, rec in enumerate(bc.recs):
        p = swa_from_capture(a, rec[bc.l])
        parts.append(p)
        o_old.append(rec[bc.l]["o"].reshape(B * T, H * dh))
        rho = right_inv(Wo, bc.rows(r, wi), lam).view(B, T, H, dh)
        if cfg.attn_gate:
            rho = rho / torch.sigmoid(a.wg(rec[bc.l]["xn"])).view(B, T, H, dh)
        if opt["vkey"] == "naive":                                               # 位置独立：只管自己这个位置的输出
            K = p["p"].diagonal(dim1=-2, dim2=-1)[..., None] * p["xn"][:, None]  # a(t,t)·xn(t)
        else:
            K = p["p"] @ p["X"][:, None]                                         # [B,H,T,D] 有效键
        Kh = K.permute(1, 0, 2, 3).reshape(H, B * T, D)
        G += Kh.transpose(1, 2) @ Kh
        Cx += rho.permute(2, 0, 1, 3).reshape(H, dh, B * T) @ Kh                      # [H,dh,B*T] @ [H,B*T,D] → [H,dh,D]
    dW = host_solve(G, Cx, lam)                                                  # [H,dh,D] 每头自己的行

    def f(e):
        a.wv.weight.copy_(wv0 + e * dW.reshape(H * dh, D))
        out = []
        for wi, p in enumerate(parts):
            v = a.wv(p["X"]).view(B, p["X"].shape[1], Hkv, dh)
            if Hkv != H:
                v = v.repeat_interleave(H // Hkv, 1)
            o = p["p"] @ v.transpose(1, 2)
            if cfg.n_sink:
                o = o + p["psink"] @ a.sink_v.unsqueeze(0)
            out.append((o.transpose(1, 2).reshape(B * T, H * dh) - o_old[wi]) @ Wo.T)
        return torch.cat(out)
    r0 = float(rms(r).mean())
    eta, dy = quad_step(r, f)
    a.wv.weight.copy_(wv0 + eta * dW.reshape(H * dh, D))        # [H,dh,D] → [H·dh,D]
    r -= dy
    return {"pred": bc.last(dy), "eta": eta, "r0": r0, "r": float(rms(r).mean())}
