"""扩维扫描：真实语句残差下，基维 d 从 512 到 2048，MoE 保真曲线。
d=2048（满秩）时 P.T@P=I，保真应到 1.0；看 d 多大够用，决定扩到多少。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_program import PsiProgram

DEV = torch_directml.device()
OUT = Path(r"C:\权重研究\reverse_35b\diag_dim_scan.json")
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

sel_all = sorted({int(e) for x in X for e in np.argsort(-(gi @ x))[:8]})
rows_w = np.vstack([gate[sel_all].reshape(-1, 2048), up[sel_all].reshape(-1, 2048)]).astype(np.float32)
rt = torch.tensor(rows_w, device=DEV)
ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())
print("专家并集", len(sel_all), flush=True)


def moe_exact(x, sel, ww):
    tot = np.zeros(2048)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ x) * (u_ @ x)
        tot += ww[k] * (d_ @ h)
    return tot


res = {"n_tokens": len(X), "n_experts": len(sel_all), "scan": []}
for d in [512, 768, 1024, 1280, 1536, 1792, 2048]:
    P = V[:, -d:].numpy().T.astype(np.float64)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    cs = []
    for x in X:
        scores = gi @ x
        sel = np.argsort(-scores)[:8]
        ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
        yt = moe_exact(x, sel, ww)
        xb = P @ x
        y_hat = np.zeros(2048)
        for k, e in enumerate(sel):
            g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
            h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
            y_hat += ww[k] * (d_ @ h)
        cs.append(float(unit(y_hat) @ unit(yt)))
    res["scan"].append({"d": d, "mean_cos": round(float(np.mean(cs)), 4), "min_cos": round(float(np.min(cs)), 4)})
    print(f"d={d} mean={np.mean(cs):.4f} min={np.min(cs):.4f}", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
