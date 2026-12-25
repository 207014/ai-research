# 动态vs静态输入投影决定性测试:per-input活跃通道动态投影(~400<512) vs 静态Pin(top512能量),验动态fit512绕静态墙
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
_A = r"C:\权重研究\reverse_35b\activations"
import os as _os
if not _os.path.exists(_A + "\\manifest.jsonl"): _A = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D
snap = Snapshot(_A)
snap.require_valid()
W = prog.source_width


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


layer = 39
block = next(b for b in prog.iter_layers() if b["layer"] == layer)
weights = block["weights"]
gate = np.asarray(weights["ffn_gate_exps_weight"]).astype(np.float64)
up = np.asarray(weights["ffn_up_exps_weight"]).astype(np.float64)
down = np.asarray(weights["ffn_down_exps_weight"]).astype(np.float64)
mixed_row, ids_row, _ = snap.ffn_input(layer)
X = gpu(snap.read(mixed_row)).reshape(-1, W)
ids = snap.read(ids_row).reshape(len(X), 8).astype(np.int64)
# 扩样本:多dump收集L39输入
import glob, os
Xs = [X]; ids_list = [ids]
_MT = r"C:\权重研究\reverse_35b\multitask"
if not _os.path.isdir(_MT): _MT = r"D:\权重研究_dump\old_activations_archive\multitask"
for d in glob.glob(_MT + "\\*"):
    try:
        s2 = Snapshot(d)
        if s2.errors:
            continue
        mr, ir, _ = s2.ffn_input(layer)
        Xs.append(gpu(s2.read(mr)).reshape(-1, W))
        ids_list.append(s2.read(ir).reshape(-1, 8).astype(np.int64))
    except Exception:
        continue
X = torch.cat(Xs, 0); ids = np.concatenate(ids_list, 0)

# 静态Pin:每专家[gate;up]SVD top512(能量,跨输入平均)
static_cos, dynamic_cos = [], []
for i in range(len(X)):
    x = X[i].cpu().numpy().astype(np.float64)
    for k in range(8):
        e = ids[i, k]
        g, u, d = gate[e], up[e], down[e]
        full = d @ ((g @ x) / (1 + np.exp(-np.clip(g @ x, -30, 30))) * (u @ x))
        # 静态
        gu = np.vstack([g, u]); _, _, Vt = np.linalg.svd(gu, full_matrices=False); Pin = Vt[:512]
        xl = Pin @ x
        hs = (g @ Pin.T @ xl); hs = (hs / (1 + np.exp(-np.clip(hs, -30, 30)))) * (u @ Pin.T @ xl)
        Ud, _, _ = np.linalg.svd(d, full_matrices=False); Pout = Ud[:, :512].T
        ys = Pout.T @ ((Pout @ d) @ hs)
        static_cos.append(float(full @ ys / (np.linalg.norm(full) * np.linalg.norm(ys) + 1e-9)))
        # 动态:per-input活跃通道(|act|>5%峰值)的gate/up行做投影基(<=512方向)
        act = (g @ x) / (1 + np.exp(-np.clip(g @ x, -30, 30))) * (u @ x)
        thr = np.abs(act).max() * 0.05
        active = np.where(np.abs(act) > thr)[0]
        if len(active) > 256:
            active = active[np.argsort(-np.abs(act[active]))[:256]]
        rd = np.vstack([g[active], u[active]])           # [2*active,2048] 活跃读方向
        # 动态投影:x onto rd行空间(最小二乘),再重构hidden用活跃通道
        coef = np.linalg.lstsq(rd.T, x, rcond=None)[0]   # rd.T[2048,2a] coef[2a]
        xr = rd.T @ coef                                  # 重构x(活跃方向)
        hd = (g @ xr); hd = (hd / (1 + np.exp(-np.clip(hd, -30, 30)))) * (u @ xr)
        yd = d @ hd
        dynamic_cos.append(float(full @ yd / (np.linalg.norm(full) * np.linalg.norm(yd) + 1e-9)))
summary = {"device": str(DEV), "layer": layer, "n_expert_evals": len(static_cos),
           "static_pin_cos_mean": float(np.mean(static_cos)),
           "dynamic_active_cos_mean": float(np.mean(dynamic_cos)),
           "dynamic_active_cos_min": float(np.min(dynamic_cos)),
           "note": "动态>>静态=per-input活跃投影fit512绕静态墙(owner方向证实);动态~静态=活跃方向也超512"}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\dynamic_vs_static_projection_multidump_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)