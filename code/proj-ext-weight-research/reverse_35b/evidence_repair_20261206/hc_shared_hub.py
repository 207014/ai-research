# HC控制共享枢纽探针:40层hc down_inject控制行堆叠有效秩,验owner"4流共享256枢纽->1线"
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
W = prog.source_width


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


rows = []
shapes = {}
for block in prog.iter_layers():
    layer = block["weights"]
    for kind in ("hc_ffn", "hc_attn"):
        name = f"blk_{block['layer']}_{kind}_down_inject_weight"
        try:
            t = np.asarray(prog.tensor(name))
        except Exception:
            continue
        shapes[kind] = list(t.shape)
        rows.append(gpu(t.reshape(-1, W)))
R = torch.cat(rows, 0)
print(f"HC控制行堆叠 {tuple(R.shape)} 形状{shapes}", flush=True)
Rn = R / R.norm(dim=1, keepdim=True).clamp_min(1e-9)
gr = (Rn.T @ Rn).cpu().numpy().astype(np.float64)   # 宽侧[2048,2048]同非零谱,避免行侧OOM
ev = np.clip(np.linalg.eigvalsh(gr), 0, None)[::-1]
en = np.cumsum(ev) / max(ev.sum(), 1e-12)
r50 = int((en < 0.50).sum()) + 1
r90 = int((en < 0.90).sum()) + 1
r99 = int((en < 0.99).sum()) + 1
summary = {"device": str(DEV), "control_rows": int(R.shape[0]), "shapes": shapes,
           "rank50": r50, "rank90": r90, "rank99": r99,
           "interpretation": "秩~256=共享枢纽(owner例证实,HC可压缩);秩~行数=各层独立无共享枢纽",
           "top_eigenvalue_frac": float(ev[0] / ev.sum())}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\hc_shared_hub_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)