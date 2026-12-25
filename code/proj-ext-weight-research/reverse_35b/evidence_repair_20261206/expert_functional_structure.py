# 跨专家功能结构探针:256专家在自然输入上的输出行为是否聚成少数可复用模板(程序生成路线第一探针)
# 中心化去格式glue(16913教训:平均输出方向=格式glue非语义),量专家间功能相似与有效模板数
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi"]
from psi_lang_program import PsiProgram
from analyze_activations import Snapshot

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
prog = PsiProgram()
snap = Snapshot(r"C:\权重研究\reverse_35b\activations")
snap.require_valid()
W = prog.source_width


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


# 收集多层自然残差输入(专家前混合),跨域多样
Xs = []
for block in prog.iter_layers():
    layer = block["layer"]
    row, _, _ = snap.ffn_input(layer)
    Xs.append(gpu(snap.read(row)).reshape(-1, W))
X = torch.cat(Xs, 0)
if len(X) > 256:
    X = X[torch.randperm(len(X), device=DEV)[:256]]
X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-9) * 146.0
N = len(X)
print(f"自然输入 {N} 条", flush=True)

report = {}
for block in prog.iter_layers():
    layer, weights = block["layer"], block["weights"]
    gate = gpu(weights["ffn_gate_exps_weight"])   # [256,512,W]
    up = gpu(weights["ffn_up_exps_weight"])
    down = gpu(weights["ffn_down_exps_weight"])   # [256,W,512]
    E = gate.shape[0]
    # 每专家在N输入上的输出 [E,W,N],按32专家分组批量(避免广播物化OOM)
    outs = []
    Xt = X.T  # [W,N]
    for s in range(0, E, 32):
        gg, uu, dd = gate[s:s+32], up[s:s+32], down[s:s+32]
        a = F.silu(gg @ Xt) * (uu @ Xt)   # [g,512,N]
        outs.append(dd @ a)               # [g,W,N]
    out = torch.cat(outs, 0).reshape(E, -1)  # [E,W*N]
    out = out - out.mean(0, keepdim=True)          # 跨专家中心化:去共同格式方向
    outn = out / out.norm(dim=1, keepdim=True).clamp_min(1e-9)
    sim = outn @ outn.T                            # [E,E] 功能余弦
    # 功能有效模板数:对 [E,E] Gram 做小矩阵 eigh(避免 DirectML svdvals CPU 回退)
    ax = torch.arange(E, device=DEV)
    ident = (ax[:, None] == ax[None, :]).float()
    gram = (sim + ident).cpu().numpy().astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(gram), 0, None)[::-1]
    en = np.cumsum(ev) / ev.sum()
    r90 = int((en < 0.90).sum()) + 1
    r99 = int((en < 0.99).sum()) + 1
    sim.fill_diagonal_(0)
    # 高相似对(>0.8)比例
    hi = float((sim > 0.8).float().mean().item())
    report[layer] = {"functional_rank90": r90, "functional_rank99": r99,
                     "high_sim_pair_frac": hi, "max_offdiag_sim": float(sim.max().item())}
    if layer % 8 == 0:
        print(f"L{layer} 功能秩90%={r90} 99%={r99} 高相似对={hi:.3f} {time.time()-t0:.0f}s", flush=True)

r90s = [v["functional_rank90"] for v in report.values()]
r99s = [v["functional_rank99"] for v in report.values()]
summary = {"device": str(DEV), "inputs": N,
           "functional_rank90_median": float(np.median(r90s)),
           "functional_rank99_median": float(np.median(r99s)),
           "high_sim_pair_frac_median": float(np.median([v["high_sim_pair_frac"] for v in report.values()])),
           "interpretation": "功能秩<<256且高相似对多=专家函数聚成少数可复用模板,程序生成路线有结构基础;秩~256=各专家独立无共享模板",
           "layers": report}
out_path = r"C:\权重研究\reverse_35b\evidence_repair_20261206\expert_functional_structure_gpu.json"
with open(out_path, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time()-t0:.0f}s", flush=True)