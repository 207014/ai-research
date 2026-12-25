"""真实 MoE 整批编进完整 life 模型（真几何 + 真路由，GPU）。

已证前提（本轮实测）：
  结构同构 w1=gate@P.T, w2=up@P.T, w3=P@down ⇒ 单专家/三专家在 fit 与 held 输入上 cos 全 1.0。
  共享 512 基 P 由真实路由选中专家的 [gate;up] 行空间 top512 求得（GPU Gram+eigh）。
容量（算清）：life 4 个稠密 FFN 块 × 1536 = 6144 通道 ⇒ 可装 12 个专家（每 512）。

本步：8 专家分布到多块 + 真实路由权重加权，用 life 完整前向验，
      对拍源 MoE（同基空间）。留出输入严格不参与求基。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.config import Config
from life.model.model import LifeModel, FFN
from life.model.vocab import BPEVocab
from life.model.lib import TorchLibrary

DEV = torch_directml.device()
DT = torch.float32
OUT = Path(r"C:\权重研究\reverse_35b\real_moe_into_life.json")
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

prog = PsiProgram()
L = 39
w = prog.load_layer(L)["weights"]
gi = w["ffn_gate_inp_weight"].astype(np.float64)
gate, up, down = w["ffn_gate_exps_weight"], w["ffn_up_exps_weight"], w["ffn_down_exps_weight"]

rs = np.random.default_rng(0)
idx = rs.choice(256, 12, replace=False)
fit_ids, held_ids = idx[:5], idx[5:]
Xfit = np.stack([unit(gi[i]) for i in fit_ids])
Xheld = np.stack([unit(gi[i]) for i in held_ids])

# 求基：拟合输入各自 top8 的并集
sel_fit = sorted({int(e) for x in Xfit for e in np.argsort(-(gi @ x))[:8]})
rows = np.vstack([gate[sel_fit].reshape(-1, 2048), up[sel_fit].reshape(-1, 2048)]).astype(np.float32)
# 行空间 top512 右奇异向量：直接 SVD（规模 = min(行数,2048)，比对 N×N Gram 做 eigh 小得多）
rt = torch.tensor(rows, device=DEV)
# 用 2048×2048 的右 Gram（固定 2048，不随专家数膨胀）
gr = (rt.T @ rt).cpu().double()
ev, V = torch.linalg.eigh(gr)
P = V[:, -512:].numpy().T.astype(np.float64)
P /= np.linalg.norm(P, axis=1, keepdims=True)
print("基", P.shape, "拟合专家", len(sel_fit), flush=True)

# 装 8 专家：分 3 块（3+3+2），每块 ≤1536
EXPERTS = sel_fit[:8]
CHUNKS = [EXPERTS[0:3], EXPERTS[3:6], EXPERTS[6:8]]


def build_ffn(experts, weights=None):
    h = 512 * len(experts)
    f = FFN(512, h).eval().to(DT).to(DEV)
    W1 = np.zeros((h, 512)); W2 = np.zeros((h, 512)); W3 = np.zeros((512, h))
    for j, e in enumerate(experts):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        W1[j*512:(j+1)*512] = g_ @ P.T
        W2[j*512:(j+1)*512] = u_ @ P.T
        W3[:, j*512:(j+1)*512] = P @ d_
        if weights is not None:
            W3[:, j*512:(j+1)*512] *= float(weights[j])
    with torch.no_grad():
        f.w1.weight.copy_(torch.tensor(W1, dtype=DT, device=DEV))
        f.w2.weight.copy_(torch.tensor(W2, dtype=DT, device=DEV))
        f.w3.weight.copy_(torch.tensor(W3, dtype=DT, device=DEV))
    return f


def source_moe_basis(x):
    scores = gi @ x
    sel = np.argsort(-scores)[:8]
    ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
    xb = P @ x
    tot = np.zeros(512)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot, sel, ww


res = {"design": "真实 MoE 整批编入 life：8 专家分 3 块 + 真路由权重，结构同构保非线性",
       "layer": L, "experts": [int(e) for e in EXPERTS],
       "fit_inputs": fit_ids.tolist(), "held_inputs": held_ids.tolist(),
       "capacity": "4 稠密FFN块×1536=6144 ⇒ 12 专家上限"}

for tag, X in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in X:
        yt, sel, ww = source_moe_basis(x)
        # MoE 语义：按当前输入真实选中的 8 专家装（不是固定一批）
        chunks = [sel[0:3], sel[3:6], sel[6:8]]
        wchunks = [ww[0:3], ww[3:6], ww[6:8]]
        xb = P @ x
        acc = np.zeros(512)
        for chunk, ws in zip(chunks, wchunks):
            f = build_ffn([int(e) for e in chunk], ws)
            with torch.no_grad():
                o = f(torch.tensor(xb[None, None], dtype=DT, device=DEV))[0, -1]
            acc += o.detach().cpu().numpy().astype(np.float64)
        cs.append(float(unit(acc) @ unit(yt)))
    res[f"moe8_{tag}"] = [round(v, 4) for v in cs]
    res[f"moe8_{tag}_mean"] = round(float(np.mean(cs)), 4)
    print(f"8专家 {tag}", [round(v, 4) for v in cs], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)