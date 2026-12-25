# 分形自相似探针:权重子块跨尺度谱指数是否不变(树类比->递归生成规则可行?)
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


def spec_exp(mat):
    g = gpu(mat)
    gr = (g @ g.T if g.shape[0] <= g.shape[1] else g.T @ g).cpu().numpy().astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(gr), 0, None)[::-1]
    sv = np.sqrt(ev)
    n = max(8, int(len(sv) * 0.8))
    y = np.log(sv[:n] + 1e-12); x = np.log(np.arange(1, n + 1))
    A = np.vstack([x, np.ones(n)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - (y - (slope * x + intercept)).var() / max(y.var(), 1e-12)
    return float(slope), float(r2)


recs = []
for block in prog.iter_layers():
    layer = block["layer"]
    if layer % 10 != 0:
        continue
    gate = block["weights"]["ffn_gate_exps_weight"]
    for e in (0, 64, 128, 192):
        m = np.asarray(gate[e])          # [512,2048]
        full = spec_exp(m)
        half = spec_exp(m[:256, :1024])
        quart = spec_exp(m[:128, :512])
        # 跨尺度指数差(自相似=差~0)
        recs.append({"layer": layer, "expert": e, "full": full[0], "half": half[0], "quart": quart[0],
                     "full_r2": full[1], "scale_diff_half": abs(full[0] - half[0]),
                     "scale_diff_quart": abs(full[0] - quart[0])})
    print(f"L{layer} 全尺度指数{np.mean([r['full'] for r in recs if r['layer']==layer]):.3f} "
          f"半尺度差{np.mean([r['scale_diff_half'] for r in recs if r['layer']==layer]):.3f} "
          f"四分之一差{np.mean([r['scale_diff_quart'] for r in recs if r['layer']==layer]):.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"device": str(DEV),
           "scale_diff_half_mean": float(np.mean([r["scale_diff_half"] for r in recs])),
           "scale_diff_quart_mean": float(np.mean([r["scale_diff_quart"] for r in recs])),
           "interpretation": "跨尺度指数差~0=分形自相似(递归生成规则可行);差大=非自相似,生长律非简单分形",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\expert_fractal_selfsim_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)