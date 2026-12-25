"""写律训练器的驱动：读出层求解、一个 chunk 的全部求解、训练主循环、自检。"""
import math
import random
import time

import torch
import torch.nn.functional as F

from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.model.model import FFN
from life.train.train import StreamSource
from life.train.writelaw.capture import (Capture, collect_chunk, gdn_mix_matrix, gdn_run, gdn_state_matrix,
                                         swa_from_capture)
from life.train.writelaw.linalg import gram, host_solve, rms
from life.train.writelaw.solvers import (BlockCap, _xc, block_ffn_in, block_ffn_out, block_mix_in, block_mix_out,
                                          block_pkm_in)

DEFAULT_OPT = {"vkey": "effective", "ridge": 1e-6, "fit_gain": True, "w_in": 1.0,
               "ffn_in": True, "pkm_in": True, "readout": True, "pkm_max_iter": 20}


# ---------------------------------------------------------------------------------------------
# 读出（绑定的 emb）与状态目标
# ---------------------------------------------------------------------------------------------
def _rows_solve(G, M, diag, chunk=256):
    """逐行解 e_v = (G + diag_v·I)⁻¹·m_v。G [d,d] 共享、diag_v 各行不同 ⇒ 分批把 diag 加进去再批量共轭梯度。"""
    eye = torch.arange(G.shape[-1], device=G.device)
    eye = (eye[:, None] == eye[None, :]).to(G.dtype)
    out = torch.empty_like(M)
    for i in range(0, M.shape[0], chunk):
        Gc = G.unsqueeze(0) + diag[i:i + chunk].view(-1, 1, 1) * eye
        out[i:i + chunk] = host_solve(Gc, M[i:i + chunk])
    return out


def readout_solve(E_old, n, y, ids, r_in=None, w_in=1.0, lam=1e-6, fit_gain=True, gamma_old=1.0):
    """读出 = 绑定 emb 的 E [V,d] 的联合伪逆解，解的是**改变量** ΔE。返回 (E_new, n* [V,d], γ_new)。

    读出角色：min Σ_t ‖onehot(y_t) − (E_old + ΔE)·n_t‖² ⇒ (G + λI)·ΔE_v = M_v − E_old,v·G，M_v = Σ_{y=v} n_t。
    输入角色（同一个 E 还是输入嵌入）：min w_in·Σ_t ‖ΔE[tok_t] − r_t‖² ⇒ 逐行加 w_in·N_v·I、右端加 w_in·Σ_{tok=v} r_t。
    解改变量而不是绝对值：这一轮既没当输入也没当目标的 token 行右端为零 ⇒ ΔE_v = 0，原样保留。
    整体增益 γ：LS 的 one-hot 目标把 logit 压到 d/V 量级（秩 d 瓶颈），γ 由本轮样本上的交叉熵一维凸最小化定。
    状态目标：n*(v) = 归一化的 pinv(E)·onehot(v) —— E 作用上去最接近 one-hot 的最小范数状态。
    """
    V_, d = E_old.shape
    Eo = E_old / gamma_old                                    # 去掉上一轮的增益，回到解方程的尺度
    G = gram(n)
    l0 = lam * G.diagonal().mean()
    M = torch.zeros(V_, d, dtype=n.dtype, device=n.device).index_add_(0, y, n) - Eo @ G
    diag = torch.full((V_,), l0, dtype=n.dtype, device=n.device)
    if r_in is not None and w_in > 0:
        M = M.index_add_(0, ids, w_in * r_in)
        diag = diag.index_add_(0, ids, torch.full_like(ids, w_in, dtype=n.dtype))
    E = Eo + _rows_solve(G, M, diag)
    pinvT = host_solve(E.T @ E, E, lam).T                                  # [d,V] 每列 = pinv(E)·onehot(v)
    nstar = pinvT.T / rms(pinvT.T).clamp(min=1e-12)[:, None]
    gamma = 1.0
    if fit_gain:
        sub = torch.arange(0, n.shape[0], max(1, n.shape[0] // 4096), device=n.device)   # 等距抽样，不用随机数
        z1, ysub = n[sub] @ E.T, y[sub]                                          # CE(γ) 对 γ>0 凸（logit 线性于 γ）
        lo, hi, gr = math.log(1e-3), math.log(1e6), (math.sqrt(5) - 1) / 2

        def ce(gm):
            return float(F.cross_entropy(z1 * math.exp(gm), ysub))
        c1, c2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        f1, f2 = ce(c1), ce(c2)
        for _ in range(28):
            if f1 < f2:
                hi, c2, f2 = c2, c1, f1
                c1 = hi - gr * (hi - lo)
                f1 = ce(c1)
            else:
                lo, c1, f1 = c1, c2, f2
                c2 = lo + gr * (hi - lo)
                f2 = ce(c2)
        gamma = math.exp(0.5 * (lo + hi))
    return E * gamma, nstar, gamma


# ---------------------------------------------------------------------------------------------
# 一个 chunk 的全部求解
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def solve_chunk(model, recs, opt, state=None):
    """读出 → 自顶向下逐块 → 输入角色。返回统计（各步前后残差、步长、读出增益）。
    state：训练器自己的状态（上一轮的读出增益 γ）；新模型从 γ=1 起。"""
    cfg = model.cfg
    D, nw = cfg.d, len(recs)
    B, T = recs[0]["ids"].shape
    state = state if state is not None else {}
    xl = torch.cat([rec["xl"].reshape(B * T, D) for rec in recs])
    y = torch.cat([rec["y"].reshape(-1) for rec in recs])
    ids = torch.cat([rec["ids"].reshape(-1) for rec in recs])
    n = torch.cat([rec["n"].reshape(B * T, D) for rec in recs])
    stats = {"N": nw * B * T}
    E = model.emb.weight
    if opt["readout"]:
        E_new, nstar, gamma = readout_solve(E, n, y, ids, None, 0.0, opt["ridge"], opt["fit_gain"], state.get("gamma", 1.0))
        E.copy_(E_new)
    else:
        nstar, gamma = E / rms(E)[:, None], 1.0
    tgt = nstar[y]
    r = rms(xl)[:, None] * (tgt - n)
    stats.update(gamma=gamma, r0=float(rms(r).mean()),
                 cos=float(((n * tgt).sum(-1) / (rms(n) * rms(tgt)).clamp(min=1e-12)).mean()))
    for l in range(cfg.n_layers - 1, -1, -1):
        bc = BlockCap(model, l, recs)
        s1 = block_mix_out(bc, r, opt)
        st = block_ffn_out(bc, s1["xm"], r, opt)
        if isinstance(bc.blk.ffn, FFN):
            s3 = block_ffn_in(bc, st, r, opt) if opt["ffn_in"] else None
        else:
            s3 = block_pkm_in(bc, st, r, opt) if opt["pkm_in"] else None
        s4 = block_mix_in(bc, r, opt) if opt["vkey"] != "none" else None
        stats[f"L{l}"] = {"mix_out": [s1["r0"], s1["r"]], "ffn_out": [st["r0"], st["r"]],
                          "ffn_in": [s3["r0"], s3["r"]] if s3 else None, "ffn_in_eta": s3["eta"] if s3 else None,
                          "mix_in": [s4["r0"], s4["r"]] if s4 else None, "mix_in_eta": s4["eta"] if s4 else None}
    stats["r_end"] = float(rms(r).mean())
    if opt["readout"] and opt["w_in"] > 0:            # 输入角色：同一个 E 还是输入嵌入，剩下来的误差归给 x0 = E[tok]
        E_new, _, gamma = readout_solve(E, n, y, ids, r, opt["w_in"], opt["ridge"], opt["fit_gain"], gamma)
        E.copy_(E_new)
    state["gamma"] = gamma
    return stats


@torch.no_grad()
def eval_ce(model, source, T, n_win, device, window=256):
    """一条流上的逐 token 交叉熵（无梯度、eval 模式、一座新库）。"""
    B = source.B
    ctx = model.new_ctx(B, [TorchLibrary(model.cfg.card_dim, device=device) for _ in range(B)])
    tot, n = 0.0, 0
    for _ in range(n_win):
        x, y, _ = source.next(T)
        out = model(x.to(device), ctx, targets=y.to(device), window=window, opt={})
        tot += float(out["nll"].sum())
        n += out["nll"].numel()
    return tot / n


@torch.no_grad()
def replay_ce(model, recs, windows, device):
    """用当前权重把一个 chunk 的同一批 token 按同样的窗口再跑一遍（对照用：解之前 vs 解之后）。"""
    B = recs[0]["ids"].shape[0]
    ctx = model.new_ctx(B, [TorchLibrary(model.cfg.card_dim, device=device) for _ in range(B)])
    tot, n = 0.0, 0
    for rec, w in zip(recs, windows):
        out = model(rec["ids"], ctx, targets=rec["y"], window=w, opt={})
        tot += float(out["nll"].sum())
        n += out["nll"].numel()
    return tot / n


def train_writelaw(model, source, T=128, total_tokens=1_000_000, windows_per_chunk=32, seed=0, device=None,
                   opt=None, held=None, held_every=20, on_chunk=None):
    """写律训练主循环。一个 chunk = windows_per_chunk 个窗口：真实前向 → 全部写律求解 → 下一 chunk。
    每个 chunk 用一座新库（下层一动旧库失效）。held：callable(model) → 留出损失；每隔 held_every 个 chunk 量一次。"""
    o = dict(DEFAULT_OPT)
    o.update(opt or {})
    cfg = model.cfg
    device = device or next(model.parameters()).device
    model.eval()
    rnd = random.Random(seed)
    n_chunks = max(1, total_tokens // (windows_per_chunk * source.B * T))
    cap = Capture(model)
    hist, t_fwd, t_solve, state = [], 0.0, 0.0, {"gamma": 1.0}
    try:
        for c in range(n_chunks):
            windows = [rnd.choice(cfg.window_train) for _ in range(windows_per_chunk)]
            t0 = time.time()
            recs, ce = collect_chunk(model, cap, source, T, windows, device)
            t1 = time.time()
            st = solve_chunk(model, recs, o, state)
            t2 = time.time()
            t_fwd += t1 - t0
            t_solve += t2 - t1
            rec = {"chunk": c + 1, "tokens": (c + 1) * windows_per_chunk * source.B * T, "train_ce": ce,
                   "sec_fwd": t_fwd, "sec_solve": t_solve, "gamma": st["gamma"], "r0": st["r0"], "r_end": st["r_end"],
                   "layers": {k: v for k, v in st.items() if k.startswith("L")}}
            if held is not None and (c == 0 or (c + 1) % held_every == 0):
                rec["held_ce"] = held(model)
            hist.append(rec)
            if on_chunk is not None:
                on_chunk(rec)
            del recs
    finally:
        cap.remove()
    return hist


# ---------------------------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------------------------
def _toy(seed=0):
    from life.model.config import Config
    from life.model.model import LifeModel
    from life.model import vocab as V
    torch.manual_seed(seed)
    text = "春天来了，小草从土里探出头来。夏天炎热，树木茂盛。秋天收获，冬天寒冷。\n" * 60
    voc = V.Vocab.build(text, 1024)
    cfg = Config(vocab_size=voc.size, d=64, pattern="GGAG", heads=2, dk=32, dv=32, ffn=128, conv_k=4, chunk=16,
                 window_max=32, window_train=(16, 32), card_dim=64, k_ret=2, ret_rounds=2, cand_m=8, unit_cap=16,
                 min_gap=3, fan=3, ev_fetch_cap=4, pkm_layers=(3,), pkm_sub=16, pkm_heads=2, pkm_k=4, pkm_dq=32)
    m = LifeModel(cfg, voc.end_ids).eval()
    a, b = voc.encode(text)[:256], voc.encode(text)[256:512]
    ids = torch.tensor([a, b])
    return m, ids, torch.cat([ids[:, 1:], ids[:, :1]], 1)


class _Src:
    def __init__(self, ids, y, B=2):
        self.ids, self.y, self.B = ids, y, B

    def next(self, T):
        return self.ids[:, :T], self.y[:, :T], None


def _rel(pred, act):
    return float((pred - act).pow(2).sum().sqrt() / act.pow(2).sum().sqrt().clamp(min=1e-12))


def _cos(pred, act):
    return float((pred * act).sum() / (pred.pow(2).sum().sqrt() * act.pow(2).sum().sqrt() + 1e-12))


def _real_block_out(model, l, rec):
    """用模型自己的模块，在取到的输入上重跑这一块（对拍用）：从窗口开始时的状态 st0 起。"""
    blk = model.blocks[l]
    c = rec[l]
    x = c["x"]
    if blk.kind == "G":
        y, _ = blk.mix(c["xn"], rec["st0"].get(l))
        x = x + y
    else:
        xn, pos, window, cache = c["swa"]
        y, _ = blk.mix(c["xn"], pos, window, rec["kv0"].get(l))
        x = x + y
        if "cross" in c:
            x = x + blk.cross(*c["cross"])
    return x + blk.ffn(blk.n2(x))


@torch.no_grad()
def selftest(seed=0, verbose=True):
    """自检：① 钩子取量重算 = 真实前向的量 ② 读出界（秩 d 投影）③ 逐个求解器的预测/实测 ④ 一个 chunk 上损失确实降。"""
    m, ids, y = _toy(seed)
    cfg = m.cfg
    dev = torch.device("cpu")
    wins = [32] * 16
    cap = Capture(m)
    recs, ce0 = collect_chunk(m, cap, _Src(ids, y), 64, wins, dev)
    res = {"n": recs[0]["ids"].numel() * len(recs), "ce_init": ce0}
    # ① 取量一致性：GDN 的 A·v + 继承状态的贡献 = o；SWA 的 p·v + p_sink·sv = o
    worst_g, worst_a, worst_u, worst_p = 0.0, 0.0, 0.0, 0.0
    for l, blk in enumerate(m.blocks):
        for rec in recs:
            c = rec[l]
            if blk.kind == "G":
                g = blk.mix
                R = gdn_run(g, c["xn"], rec["st0"].get(l))
                worst_u = max(worst_u, _rel(R["u"], c["u"]))
                hx = c["hist_xn"][:, c["hist_xn"].shape[1] - (g.cfg.conv_k - 1):]
                p_xc = (_xc(g, c["xn"], hx, g.cfg.conv_k) * g.wv.weight.view(g.H, g.dv, cfg.d)[None, :, None]).sum(-1)
                worst_p = max(worst_p, _rel(p_xc, R["p"]))               # xc·W = 模型卷积出来的预激活
                S0 = rec["st0"][l]["S"] if l in rec["st0"] else None
                o2 = (gdn_mix_matrix(R["q"], R["k"], R["gg"], R["beta"]) @ R["v"]).transpose(1, 2)
                if S0 is not None:                                  # 窗口开头继承下来的快权重对 o 的贡献
                    Ab = gdn_state_matrix(R["q"], R["k"], R["gg"], R["beta"])
                    o2 = o2 + (Ab @ (S0.unsqueeze(-3) * R["k"].unsqueeze(-2)).sum(-2)).transpose(1, 2)
                worst_g = max(worst_g, _rel(o2, R["o"].transpose(1, 2)))
            else:
                a = blk.mix
                p = swa_from_capture(a, c)
                v = c["v"].view(*c["v"].shape[:2], a.Hkv, a.dh)
                if p["has"]:                                       # 缓存里的旧值也参与（模型前向就是这样）
                    v = torch.cat([p["v_cache"], v], 1)
                if a.Hkv != a.H:
                    v = v.repeat_interleave(a.H // a.Hkv, 1)
                o = p["p"] @ v.transpose(1, 2) + (p["psink"] @ a.sink_v.unsqueeze(0) if cfg.n_sink else 0)
                worst_a = max(worst_a, _rel(o.transpose(1, 2).reshape(c["o"].shape), c["o"]))
    res["gdn_u_rel"], res["gdn_mix_rel"], res["swa_attn_rel"], res["gdn_p_rel"] = worst_u, worst_g, worst_a, worst_p
    # ② 读出界：随机特征 / 按类聚团的特征上，LS one-hot 读出的真类 logit
    torch.manual_seed(seed + 1)
    Vn, d, N = 2048, 64, 100000
    yy = torch.multinomial(torch.softmax(torch.randn(Vn) * 1.5, 0), N, replacement=True)
    cen = torch.randn(Vn, d)
    res["readout_bound"] = {}
    for name, feat in (("random", torch.randn(N, d)), ("clustered", cen[yy] + 0.3 * torch.randn(N, d))):
        n = feat / rms(feat)[:, None]
        E = host_solve(gram(n), torch.zeros(Vn, d).index_add_(0, yy, n), 1e-6)               # 每行 = 该类的白化类心
        z = n @ E.T
        res["readout_bound"][name] = {"true_logit": float(z.gather(1, yy[:, None])[:, 0].mean()), "d_over_V": d / Vn,
                                      "ce": float(F.cross_entropy(z, yy)), "lnV": math.log(Vn)}
    # ③ 逐个求解器：预测补了多少 vs 用模型模块实跑补了多少（第一个窗口，状态从零起，逐位可比）；残差该降不该升
    o = dict(DEFAULT_OPT)
    one = recs[:1]
    r_n = one[0]["n"].reshape(-1, cfg.d)
    yl, idl = one[0]["y"].reshape(-1), one[0]["ids"].reshape(-1)
    E_new, nstar, _ = readout_solve(m.emb.weight, r_n, yl, idl, None, 0.0)
    m.emb.weight.copy_(E_new)
    r = rms(one[0]["xl"].reshape(-1, cfg.d))[:, None] * (nstar[yl] - r_n)
    steps = {}
    for l in range(cfg.n_layers - 1, -1, -1):
        bc = BlockCap(m, l, one)
        before = _real_block_out(m, l, one[0])
        s1 = block_mix_out(bc, r, o)
        mid = _real_block_out(m, l, one[0])
        st = block_ffn_out(bc, s1["xm"], r, o)
        after_out = _real_block_out(m, l, one[0])
        s3 = block_ffn_in(bc, st, r, o) if isinstance(bc.blk.ffn, FFN) else block_pkm_in(bc, st, r, o)
        after_in = _real_block_out(m, l, one[0])
        s4 = block_mix_in(bc, r, o)
        after_all = _real_block_out(m, l, one[0])
        steps[f"L{l}_{bc.blk.kind}_{'PKM' if isinstance(bc.blk.ffn, PKMemory) else 'FFN'}"] = {
            "mix_out_rel": _rel(s1["pred"], mid - before), "ffn_out_rel": _rel(st["pred"], after_out - mid),
            "ffn_in_rel": _rel(s3["pred"], after_in - after_out), "ffn_in_r": [s3["r0"], s3["r"]],
            "ffn_in_cos_lin": _cos(s3.get("lin", s3["pred"]), after_in - after_out),
            "mix_in_rel": _rel(s4["pred"], after_all - after_in), "mix_in_r": [s4["r0"], s4["r"]]}
    res["steps"] = steps
    # ④ 一个 chunk 上：解之前 vs 解之后，同一批 token 上的损失；逐项关掉看是谁在起作用
    for tag, ov in (("effective", {}), ("naive", {"vkey": "naive"}), ("none", {"vkey": "none"}),
                    ("w_in0", {"w_in": 0.0}), ("no_pkm_in", {"pkm_in": False}), ("no_ffn_in", {"ffn_in": False})):
        m2, ids2, y2 = _toy(seed)
        cap2 = Capture(m2)
        recs2, c0 = collect_chunk(m2, cap2, _Src(ids2, y2), 64, wins, dev)
        st = solve_chunk(m2, recs2, dict(DEFAULT_OPT, **ov))
        c1 = replay_ce(m2, recs2, wins, dev)
        cap2.remove()
        res[f"fit_{tag}"] = {"ce_before": c0, "ce_after_same_tokens": c1, "r0": st["r0"], "r_end": st["r_end"], "gamma": st["gamma"]}
    cap.remove()
    if verbose:
        for k, v in res.items():
            print(f"  {k}: {v}")
    ok = (res["gdn_u_rel"] < 1e-4 and res["gdn_mix_rel"] < 1e-3 and res["swa_attn_rel"] < 1e-4 and res["gdn_p_rel"] < 1e-4
          and res["fit_effective"]["ce_after_same_tokens"] < res["fit_effective"]["ce_before"])
    print("SELFTEST", "PASS" if ok else "FAIL")
    return res
class _Replay:
    """把一个 chunk 的 token 按原窗口顺序重放（局部目标每解一块都要用新权重重跑前向）。"""

    def __init__(self, recs):
        self.recs, self.i = recs, 0
        self.B = recs[0]["ids"].shape[0]

    def next(self, T):
        r = self.recs[self.i]
        self.i += 1
        return r["ids"], r["y"], None


@torch.no_grad()
def solve_chunk_local(model, cap, recs, windows, device, opt, state, mode="greedy", passes=1):
    """局部目标（贪心逐块）：不假设上层是恒等映射。每块各自把「自己输出的状态」变成读出能读对的方向
    n* = 归一化 pinv(E)·onehot(y)，自底向上逐块解；解完一块就用新权重重跑前向，下一块的输入才是新的。

    与 solve_chunk（恒等拉回、自顶向下、整块共用一个 r）的区别只有两处：r 是每块自己输出状态上的局部量；
    顺序是自底向上。四个求解器（输出侧、FFN/PKM 输入侧、混合器输入侧）原样复用。

    mode="last"：只解最后一块（它的局部目标就是真实目标）；mode="greedy"：每块都解。
    读出 E 在一遍之内固定（目标方向才固定），每遍结束后在新的最终状态上重解一次读出。
    """
    cfg = model.cfg
    B, T = recs[0]["ids"].shape
    D = cfg.d
    y = torch.cat([r["y"].reshape(-1) for r in recs])
    ids = torch.cat([r["ids"].reshape(-1) for r in recs])

    def forward():
        return collect_chunk(model, cap, _Replay(recs), T, windows, device)[0]

    cur = recs
    n0 = torch.cat([r["n"].reshape(B * T, D) for r in cur])
    E_new, nstar, gamma = readout_solve(model.emb.weight, n0, y, ids, None, 0.0, opt["ridge"], opt["fit_gain"], state.get("gamma", 1.0))
    model.emb.weight.copy_(E_new)
    state["gamma"] = gamma
    order = list(range(cfg.n_layers)) if mode == "greedy" else [cfg.n_layers - 1]
    stats = {"gamma0": gamma, "passes": []}
    for p in range(passes):
        ps = {"blocks": {}}
        tgt = nstar[y]
        for l in order:
            cur = forward()                                          # 用当前权重重跑（下层已改）
            out_l = torch.cat([_real_block_out(model, l, rec).reshape(B * T, D) for rec in cur])
            n_l = model.fnorm(out_l)
            r = rms(out_l)[:, None] * (tgt - n_l)                    # 这一块自己的局部目标
            bc = BlockCap(model, l, cur)
            s1 = block_mix_out(bc, r, opt)
            st = block_ffn_out(bc, s1["xm"], r, opt)
            if isinstance(bc.blk.ffn, FFN):
                s3 = block_ffn_in(bc, st, r, opt) if opt["ffn_in"] else None
            else:
                s3 = block_pkm_in(bc, st, r, opt) if opt["pkm_in"] else None
            s4 = block_mix_in(bc, r, opt) if opt["vkey"] != "none" else None
            ps["blocks"][f"L{l}"] = {"local_r": [float(rms(out_l).mean()), float(rms(r).mean())],
                                     "mix_out": [s1["r0"], s1["r"]], "ffn_out": [st["r0"], st["r"]],
                                     "ffn_in": [s3["r0"], s3["r"]] if s3 else None, "ffn_in_eta": s3["eta"] if s3 else None,
                                     "mix_in": [s4["r0"], s4["r"]] if s4 else None, "mix_in_eta": s4["eta"] if s4 else None}
        cur = forward()
        n1 = torch.cat([r["n"].reshape(B * T, D) for r in cur])
        E_new, nstar, gamma = readout_solve(model.emb.weight, n1, y, ids, None, 0.0, opt["ridge"], opt["fit_gain"], gamma)
        model.emb.weight.copy_(E_new)
        state["gamma"] = gamma
        ps["gamma"] = gamma
        ps["cos_final"] = float(((n1 * nstar[y]).sum(-1) / (rms(n1) * rms(nstar[y])).clamp(min=1e-12)).mean())
        stats["passes"].append(ps)
    return stats
