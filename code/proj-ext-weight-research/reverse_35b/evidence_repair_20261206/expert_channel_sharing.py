# C路线通道共享探针:专家=通道选择?量gate行/up行/down列跨专家近重复率,判唯一通道字典能否大幅压缩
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
NS = 2048  # 每层采样通道数


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


def share_stats(rows, expert_of, thr=0.95):
    # rows [N,W] 已归一化; expert_of [N] 来源专家
    n = len(rows)
    sim = rows @ rows.T
    sim.fill_diagonal_(-1)
    cross = expert_of[:, None] != expert_of[None, :]
    hit = (sim > thr) & cross
    has_dup = hit.any(1)
    pair_frac = float(hit.float().sum().item()) / (n * (n - 1))
    return float(has_dup.float().mean().item()), pair_frac, float(sim.max().item())


rows_out = []
rng = np.random.RandomState(0)
for block in prog.iter_layers():
    layer, weights = block["layer"], block["weights"]
    gate = weights["ffn_gate_exps_weight"]   # [256,512,W] mmap
    up = weights["ffn_up_exps_weight"]
    down = weights["ffn_down_exps_weight"]   # [256,W,512]
    E, H, _ = gate.shape
    rec = {"layer": layer}
    for name, mat in (("gate", gate), ("up", up)):
        flat = np.asarray(mat).reshape(E * H, W)
        idx = rng.choice(len(flat), NS, replace=False)
        r = gpu(flat[idx])
        r = r / r.norm(dim=1, keepdim=True).clamp_min(1e-9)
        eof = torch.tensor(idx // H, device=DEV)
        rec[name] = share_stats(r, eof)
    # down列: [E,W,H] -> 列向量 [E*H, W]
    dflat = np.asarray(down).transpose(0, 2, 1).reshape(E * H, W)
    idx = rng.choice(len(dflat), NS, replace=False)
    r = gpu(dflat[idx]); r = r / r.norm(dim=1, keepdim=True).clamp_min(1e-9)
    rec["down"] = share_stats(r, torch.tensor(idx // H, device=DEV))
    rows_out.append(rec)
    if layer % 8 == 0:
        print(f"L{layer} gate跨专家近重复行占比{rec['gate'][0]:.3f} up{rec['up'][0]:.3f} down{rec['down'][0]:.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"device": str(DEV), "sample_per_layer": NS, "threshold": 0.95,
           "gate_dup_row_frac_median": float(np.median([r["gate"][0] for r in rows_out])),
           "up_dup_row_frac_median": float(np.median([r["up"][0] for r in rows_out])),
           "down_dup_col_frac_median": float(np.median([r["down"][0] for r in rows_out])),
           "interpretation": "近重复占比高=通道跨专家共享,唯一通道字典可压缩(C可行);占比~0=通道独立,C须找非线性生长律",
           "layers": rows_out}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\expert_channel_sharing_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)