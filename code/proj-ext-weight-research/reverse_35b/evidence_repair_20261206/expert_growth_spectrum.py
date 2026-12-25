# 生长规律探针:专家权重SVD谱形(幂律=分形自相似)+跨专家/跨层谱形一致性(同一生长律签名)
import sys, json, time
import numpy as np
import torch
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi"]
from psi_lang_program import PsiProgram

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
prog = PsiProgram()


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


def spectrum(mat):
    # mat [R,C] -> 奇异值降序 (用较小侧Gram eigh)
    g = gpu(mat)
    if g.shape[0] <= g.shape[1]:
        gr = (g @ g.T).cpu().numpy().astype(np.float64)
    else:
        gr = (g.T @ g).cpu().numpy().astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(gr), 0, None)[::-1]
    return np.sqrt(ev)


def powerlaw_exp(sv):
    # log-log 线性拟合斜率(幂律指数);取前80%避免噪声尾
    n = max(8, int(len(sv) * 0.8))
    y = np.log(sv[:n] + 1e-12); x = np.log(np.arange(1, n + 1))
    A = np.vstack([x, np.ones(n)]).T
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - (slope * x + _)
    r2 = 1 - resid.var() / max(y.var(), 1e-12)
    return float(slope), float(r2)


layers = set(range(0, prog.n_layers, 5))
exps = list(range(0, 256, 32))
recs = []
specs = []
for block in prog.iter_layers():
    layer = block["layer"]
    if layer not in layers:
        continue
    weights = block["weights"]
    gate = weights["ffn_gate_exps_weight"]; down = weights["ffn_down_exps_weight"]
    for e in exps:
        sg = spectrum(np.asarray(gate[e]))
        sd = spectrum(np.asarray(down[e]))
        eg, rg = powerlaw_exp(sg); ed, rd = powerlaw_exp(sd)
        recs.append({"layer": layer, "expert": e, "gate_exp": eg, "gate_r2": rg,
                     "down_exp": ed, "down_r2": rd})
        specs.append(np.log(sg[:64] + 1e-12))
    print(f"L{layer} gate幂律指数均值{np.mean([r['gate_exp'] for r in recs if r['layer']==layer]):.3f} "
          f"R2均值{np.mean([r['gate_r2'] for r in recs if r['layer']==layer]):.3f} {time.time()-t0:.0f}s", flush=True)

# 跨专家谱形一致性:log谱相关
S = np.stack(specs); S = S - S.mean(1, keepdims=True)
Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
corr = Sn @ Sn.T
off = corr[~np.eye(len(corr), dtype=bool)]
gate_exps = [r["gate_exp"] for r in recs]; gate_r2 = [r["gate_r2"] for r in recs]
summary = {"device": str(DEV), "n_experts_sampled": len(recs),
           "gate_powerlaw_exp_mean": float(np.mean(gate_exps)),
           "gate_powerlaw_exp_std": float(np.std(gate_exps)),
           "gate_powerlaw_r2_mean": float(np.mean(gate_r2)),
           "down_powerlaw_exp_mean": float(np.mean([r["down_exp"] for r in recs])),
           "cross_expert_logspectrum_corr_mean": float(off.mean()),
           "interpretation": "幂律R2高+指数跨专家一致+谱形高相关=同一分形生长律签名(C生长算法有结构基础);R2低/指数散=无统一幂律生长",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\expert_growth_spectrum_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)