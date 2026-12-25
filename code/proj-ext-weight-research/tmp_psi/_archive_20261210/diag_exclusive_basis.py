"""诊断：真实语句残差下，共享512基 vs 每输入专属基 的 MoE 保真对比。
若专属基显著高于共享基，说明 0.91 是共享基不够（真实分布激活专家多），动态专属基是正路。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_program import PsiProgram

DEV = torch_directml.device()
DT = torch.float32
OUT = Path(r"C:\权重研究\reverse_35b\diag_exclusive_basis.json")
ROOT = Path(r"C:\权重研究")
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

D = ROOT / "reverse_35b" / "activations_long"
rows = [json.loads(l) for l in (D / "manifest.jsonl").open(encoding="utf-8")]
r = [x for x in rows if x["name"] == "hc_mixed-39"][0]
X = np.fromfile(D / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
print("真实语句残差", X.shape, flush=True)

prog = PsiProgram()
L = 39
w = prog.load_layer(L)["weights"]
gi = w["ffn_gate_inp_weight"].astype(np.float64)
gate, up, down = w["ffn_gate_exps_weight"], w["ffn_up_exps_weight"], w["ffn_down_exps_weight"]


def top_basis(experts, k=512):
    rows_w = np.vstack([gate[experts].reshape(-1, 2048), up[experts].reshape(-1, 2048)]).astype(np.float32)
    rt = torch.tensor(rows_w, device=DEV)
    ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())
    P = V[:, -k:].numpy().T.astype(np.float64)
    return P


def moe_with_basis(x, sel, ww, P):
    xb = P @ x
    tot = np.zeros(512)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot


def moe_exact(x, sel, ww):
    """全 2048 维精确 MoE（真值）。"""
    tot = np.zeros(2048)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ x) * (u_ @ x)
        tot += ww[k] * (d_ @ h)
    return tot


# 共享基：所有 token 的 sel 并集
sel_all = sorted({int(e) for x in X for e in np.argsort(-(gi @ x))[:8]})
P_shared = top_basis(sel_all)
print("共享基专家并集", len(sel_all), flush=True)

res = {"n_tokens": int(len(X)), "shared_basis_experts": len(sel_all), "rows": []}
for i, x in enumerate(X):
    scores = gi @ x
    sel = np.argsort(-scores)[:8]
    ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
    yt = moe_exact(x, sel, ww)
    y_shared = moe_with_basis(x, sel, ww, P_shared)
    P_excl = top_basis([int(e) for e in sel])   # 每输入专属基
    y_excl = moe_with_basis(x, sel, ww, P_excl)
    y_shared_2048 = P_shared.T @ y_shared
    y_excl_2048 = P_excl.T @ y_excl
    res["rows"].append({
        "i": i,
        "shared_cos": round(float(unit(y_shared_2048) @ unit(yt)), 4),
        "excl_cos": round(float(unit(y_excl_2048) @ unit(yt)), 4),
    })
    print(i, "shared", res["rows"][-1]["shared_cos"], "excl", res["rows"][-1]["excl_cos"], flush=True)

res["shared_mean"] = round(float(np.mean([r_["shared_cos"] for r_ in res["rows"]])), 4)
res["excl_mean"] = round(float(np.mean([r_["excl_cos"] for r_ in res["rows"]])), 4)
print("共享基均值", res["shared_mean"], "专属基均值", res["excl_mean"], flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
