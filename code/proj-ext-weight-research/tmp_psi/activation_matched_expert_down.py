# 动态激活匹配写律编译专家down:dl=down_out.T@pinv(swiglu.T)拟合动态swiglu->down映射,held-out验
import sys, json, time
import numpy as np
import torch
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi"]
from psi_lang_program import PsiProgram
from analyze_activations import Snapshot

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
prog = PsiProgram()
W = prog.source_width


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


# 收集多dump的L39动态激活:swiglu(hidden),down_out,expert ids
_A = r"C:\权重研究\reverse_35b\activations"
import os as _os
if not _os.path.exists(_A + "\\manifest.jsonl"): _A = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D
snaps = [Snapshot(_A)]
import glob, os
_MT = r"C:\权重研究\reverse_35b\multitask"
if not _os.path.isdir(_MT): _MT = r"D:\权重研究_dump\old_activations_archive\multitask"
for d in glob.glob(_MT + "\\*"):
    if not os.path.isdir(d):
        continue
    s = Snapshot(d)
    if not s.errors:
        snaps.append(s)
layer = 39
HID, OUT, IDS = [], [], []
for s in snaps:
    try:
        hr = s.matches(f"ffn_moe_swiglu-{layer}")
        dr = s.matches(f"ffn_moe_down-{layer}")
        _, ir, _ = s.ffn_input(layer)
        if len(hr) != 1 or len(dr) != 1:
            continue
        h = gpu(s.read(hr[0])).reshape(-1, 512)
        o = gpu(s.read(dr[0])).reshape(-1, W)
        ids = s.read(ir).reshape(-1, 8).astype(np.int64).flatten()
        HID.append(h); OUT.append(o); IDS.append(ids)
    except Exception:
        continue
HID = torch.cat(HID, 0); OUT = torch.cat(OUT, 0); IDS = np.concatenate(IDS)
N = len(HID)
print(f"动态激活样本 {N} (专家槽)", flush=True)
# held-out split:前70%拟合,后30%验
cut = int(N * 0.7)
uniq = np.unique(IDS)
cos_fit, cos_hold = [], []
for e in uniq:
    mask = IDS == e
    idx = np.where(mask)[0]
    if len(idx) < 4:
        continue
    fit_idx = idx[idx < cut]; hold_idx = idx[idx >= cut]
    if len(fit_idx) < 2 or len(hold_idx) < 1:
        continue
    h_fit = HID[fit_idx].cpu().numpy().astype(np.float64); o_fit = OUT[fit_idx].cpu().numpy().astype(np.float64)
    # 激活匹配写律:dl = o_fit.T @ pinv(h_fit.T)  [2048,512] (numpy pinv既定编译法)
    dl = gpu(o_fit.T @ np.linalg.pinv(h_fit.T))
    h_hold = HID[hold_idx]; o_hold = OUT[hold_idx]
    pred = h_hold @ dl.T
    c = float((pred * o_hold).sum() / (pred.norm() * o_hold.norm()).clamp_min(1e-9))
    cos_hold.append(c)
summary = {"device": str(DEV), "layer": layer, "n_samples": N, "n_experts": len(cos_hold),
           "activation_matched_down_heldout_cos_mean": float(np.mean(cos_hold)) if cos_hold else None,
           "activation_matched_down_heldout_cos_min": float(np.min(cos_hold)) if cos_hold else None,
           "note": "cos~1=激活匹配写律动态编译down成立(proven GDN法扩展专家);低=样本少或swiglu->down非纯线性"}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\activation_matched_expert_down_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)