# 动态取砖杠杆量:单输入路由8专家的firing通道数+联合有效输入维,判是否落进life512/FFN预算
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


rows = []
for block in prog.iter_layers():
    layer, weights = block["layer"], block["weights"]
    gi = gpu(weights["ffn_gate_inp_weight"])          # [256,W]
    gate = gpu(weights["ffn_gate_exps_weight"])       # [256,512,W]
    up = gpu(weights["ffn_up_exps_weight"])
    mixed_row, ids_row, _ = snap.ffn_input(layer)
    X = gpu(snap.read(mixed_row)).reshape(-1, W)
    if len(X) > 4:
        X = X[:4]
    ids = snap.read(ids_row).reshape(-1, 8).astype(np.int64)[:len(X)]
    n = len(X)
    fire_counts, joint_ranks, active_dims = [], [], []
    for i in range(n):
        x = X[i]
        sel = ids[i]
        g = gate[sel]; u = up[sel]                    # [8,512,W]
        xc = x[None, :, None].expand(8, -1, -1)       # [8,W,1] GPU bmm避免addmv回退
        act = (F.silu(torch.bmm(g, xc)) * torch.bmm(u, xc)).squeeze(2)  # [8,512]
        mag = act.abs()
        thr = mag.max() * 0.05                        # firing阈值=峰值5%
        fire = (mag > thr)
        fire_counts.append(int(fire.sum().item()))    # 8专家合计firing通道
        # 联合有效输入维:firing通道的gate/up读方向堆叠SVD能量99%秩
        rd = torch.cat((g[fire], u[fire]), 0)         # [2*fire,W]
        if len(rd) > 1:
            rd = rd / rd.norm(dim=1, keepdim=True).clamp_min(1e-9)
            gr = (rd @ rd.T).cpu().numpy().astype(np.float64)
            ev = np.clip(np.linalg.eigvalsh(gr), 0, None)[::-1]
            en = np.cumsum(ev) / max(ev.sum(), 1e-12)
            r99 = int((en < 0.99).sum()) + 1
        else:
            r99 = len(rd)
        joint_ranks.append(r99)
        active_dims.append(int(fire.sum().item()))
    rows.append({"layer": layer, "positions": n,
                 "fire_channels_mean": float(np.mean(fire_counts)),
                 "fire_channels_max": max(fire_counts),
                 "joint_input_rank99_mean": float(np.mean(joint_ranks)),
                 "joint_input_rank99_max": max(joint_ranks)})
    if layer % 8 == 0:
        print(f"L{layer} firing均值{np.mean(fire_counts):.0f}/4096 联合输入秩99%均值{np.mean(joint_ranks):.0f} {time.time()-t0:.0f}s", flush=True)

summary = {"device": str(DEV),
           "fire_channels_mean_median": float(np.median([r["fire_channels_mean"] for r in rows])),
           "joint_input_rank99_mean_median": float(np.median([r["joint_input_rank99_mean"] for r in rows])),
           "joint_input_rank99_max": max(r["joint_input_rank99_max"] for r in rows),
           "budget_note": "life d512;FFN1536通道=24块64通道砖;PKM每token64砖。联合输入秩<=512则单输入函数life装得下",
           "layers": rows}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\expert_dynamic_fire_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)