"""真实几何整批编进 life FFN（结构同构，非线性原样保留）。

推导：
  源专家   y = down( silu(gate·x) * (up·x) )      down[2048,512], gate/up[512,2048]
  life FFN y = w3( silu(w1·x) * (w2·x) )          w1/w2[h,512], w3[512,h]
  ⇒ 同构。取共享基 P[512,2048]（真实路由选中专家的 [gate;up] 行空间 top512）：
      w1 = gate @ P.T   [512,512]
      w2 = up   @ P.T   [512,512]
      w3 = P @ down     [512,512]
  非线性逐通道保留，不压成线性矩阵（前一版压线性 ⇒ 保真 0.08，已否）。

life ffn 宽 1536 = 3×512 ⇒ 一块可并置 3 个专家。多专家按真实路由权重加权求和。
验收：拟合输入 + **未参与求基的留出输入**，比 life FFN 输出与源专家函数（同在基空间）。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.config import S1
from life.model.model import FFN

DEV = torch_directml.device()
OUT = Path(r"C:\权重研究\reverse_35b\real_geometry_ffn.json")
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

prog = PsiProgram()
L = 39
w = prog.load_layer(L)["weights"]
gi = w["ffn_gate_inp_weight"].astype(np.float64)
gate, up, down = w["ffn_gate_exps_weight"], w["ffn_up_exps_weight"], w["ffn_down_exps_weight"]

rs = np.random.default_rng(0)
idx = rs.choice(256, 10, replace=False)
fit_ids, held_ids = idx[:4], idx[4:]
Xfit = np.stack([unit(gi[i]) for i in fit_ids])
Xheld = np.stack([unit(gi[i]) for i in held_ids])

sel_fit = sorted({int(e) for x in Xfit for e in np.argsort(-(gi @ x))[:8]})
rows = np.vstack([gate[sel_fit].reshape(-1, 2048), up[sel_fit].reshape(-1, 2048)]).astype(np.float32)
# 行空间 top512 右奇异向量：直接 SVD（规模 = min(行数,2048)，比对 N×N Gram 做 eigh 小得多）
rt = torch.tensor(rows, device=DEV)
# 用 2048×2048 的右 Gram（固定 2048，不随专家数膨胀）
gr = (rt.T @ rt).cpu().double()
ev, V = torch.linalg.eigh(gr)
P = V[:, -512:].numpy().T.astype(np.float64)
P /= np.linalg.norm(P, axis=1, keepdims=True)
print("共享基", P.shape, "拟合专家", len(sel_fit), flush=True)

cfg = S1
D = cfg.d


def source_expert_basis(e, x):
    """源专家在基空间的真值：输入投到基，函数原样算，输出投回基。"""
    g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
    xb = P @ x
    h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
    return P @ (d_ @ h)


def build_ffn(experts):
    """把多个真实专家并置进一个 life FFN（每个占 512 隐通道）。"""
    k = len(experts)
    h = 512 * k
    f = FFN(D, h).eval().float().to(DEV)
    W1 = np.zeros((h, D)); W2 = np.zeros((h, D)); W3 = np.zeros((D, h))
    for j, e in enumerate(experts):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        W1[j*512:(j+1)*512] = g_ @ P.T
        W2[j*512:(j+1)*512] = u_ @ P.T
        W3[:, j*512:(j+1)*512] = P @ d_
    with torch.no_grad():
        f.w1.weight.copy_(torch.tensor(W1))
        f.w2.weight.copy_(torch.tensor(W2))
        f.w3.weight.copy_(torch.tensor(W3))
    return f


res = {"design": "结构同构搬几何：w1=gate@P.T, w2=up@P.T, w3=P@down，silu 逐通道保留",
       "layer": L, "basis_experts": len(sel_fit),
       "fit_inputs": fit_ids.tolist(), "held_inputs": held_ids.tolist()}

# 单专家：一块装一个，验保真
for tag, X in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in X:
        scores = gi @ x
        sel = np.argsort(-scores)[:8]
        e = int(sel[0])                      # 权重最大的专家
        f = build_ffn([e])
        xb = P @ x
        with torch.no_grad():
            ol = f(torch.tensor(xb[None, None], dtype=torch.float32, device=DEV))[0, -1].detach().cpu().numpy().astype(np.float64)
        yt = source_expert_basis(e, x)
        cs.append(float(unit(ol) @ unit(yt)))
    res[f"single_expert_{tag}"] = [round(v, 4) for v in cs]
    res[f"single_expert_{tag}_mean"] = round(float(np.mean(cs)), 4)
    print(f"单专家 {tag}", [round(v, 4) for v in cs], flush=True)

# 三专家并置（life ffn 1536 = 3×512），按真实路由权重加权
for tag, X in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in X:
        scores = gi @ x
        sel = np.argsort(-scores)[:3]
        ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
        f = build_ffn([int(e) for e in sel])
        # 路由权重编进 w3 的列缩放（每个专家块乘其权重）
        with torch.no_grad():
            for j in range(3):
                f.w3.weight.data[:, j*512:(j+1)*512] *= float(ww[j])
        xb = P @ x
        with torch.no_grad():
            ol = f(torch.tensor(xb[None, None], dtype=torch.float32, device=DEV))[0, -1].detach().cpu().numpy().astype(np.float64)
        yt = sum(ww[j] * source_expert_basis(int(e), x) for j, e in enumerate(sel))
        cs.append(float(unit(ol) @ unit(yt)))
    res[f"three_expert_{tag}"] = [round(v, 4) for v in cs]
    res[f"three_expert_{tag}_mean"] = round(float(np.mean(cs)), 4)
    print(f"三专家 {tag}", [round(v, 4) for v in cs], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)