# Ψ-lang 核心编译算法:35B专家软件->生长life权重->held-out下游行为验证.对比基生长算法(普通vs重要度加权)
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi"]
from psi_lang_program import PsiProgram
from psi_lang_compiler import compile_expert_input_basis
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


def relative(p, r):
    return float(((p - r).square().sum() / r.square().sum().clamp_min(1e-20)).sqrt().item())


reports = []
for block in prog.iter_layers():
    layer, weights = block["layer"], block["weights"]
    if layer % 5 != 0:
        continue
    if layer + 1 < prog.n_layers:
        prefix = f"blk_{layer+1}_hc_attn_"
        dn = gpu(prog.tensor(prefix + "down_inject_weight")[-4:]).reshape(4, 4, W)
        gn = gpu(prog.tensor(prefix + "norm_weight")).reshape(4, W)
        consumer = (dn * gn).reshape(16, W) * 0.25
    else:
        dh = gpu(prog.tensor("output_hc_down_weight")[:4]).reshape(4, 4, W)
        gh = gpu(prog.tensor("output_hc_norm_weight")).reshape(4, W)
        consumer = (dh * gh).reshape(16, W) * 0.25
    axes = torch.arange(W, device=DEV)
    content_read = ((axes[None, :] // (W // 64)) == axes[:64, None]).float() / (W // 64) ** 0.5
    output_read = torch.cat((content_read, consumer))
    mixed_row, ids_row, probs_row = snap.ffn_input(layer)
    X = gpu(snap.read(mixed_row)).reshape(-1, W)
    ids = snap.read(ids_row).reshape(len(X), 8).astype(np.int64)
    probs = gpu(snap.read(probs_row)).reshape(len(X), 8)
    uniq, inv = np.unique(ids.flatten(), return_inverse=True)
    inv_t = torch.tensor(inv.astype(np.int64), dtype=torch.long, device=DEV)
    g = gpu(np.asarray(weights["ffn_gate_exps_weight"][uniq]))
    u = gpu(np.asarray(weights["ffn_up_exps_weight"][uniq]))
    d = gpu(np.asarray(weights["ffn_down_exps_weight"][uniq]))
    U = len(uniq)
    emit = torch.bmm(output_read[None].expand(U, -1, -1), d)        # [U,80,512]
    importance = emit.square().sum(1).clamp_min(1e-24).sqrt()       # [U,512]
    # 源完整下游(批量bmm,无addmv)
    Xrow = X[:, None, :].expand(-1, 8, -1).reshape(len(X) * 8, W)
    cur = Xrow[:, :, None]                                          # [N8,W,1]
    act_full = F.silu(torch.bmm(g[inv_t], cur)) * torch.bmm(u[inv_t], cur)
    full = (torch.bmm(emit[inv_t], act_full)).squeeze(2)            # [N8,80]
    full_moe = (full.view(len(X), 8, 80) * probs[:, :, None]).sum(1)
    row = {"layer": layer, "n": len(X), "unique": U}
    for name, imp in (("plain", None), ("weighted", importance)):
        Pin = compile_expert_input_basis(g, u, rank=512, importance=imp)
        gl = torch.bmm(g, Pin.transpose(1, 2)); ul = torch.bmm(u, Pin.transpose(1, 2))
        xl = torch.bmm(Pin[inv_t], cur)
        act_life = F.silu(torch.bmm(gl[inv_t], xl)) * torch.bmm(ul[inv_t], xl)
        life = (torch.bmm(emit[inv_t], act_life)).squeeze(2)
        life_moe = (life.view(len(X), 8, 80) * probs[:, :, None]).sum(1)
        row[name] = relative(life_moe, full_moe)
    reports.append(row)
    if layer % 8 == 0:
        print(f"L{layer} plain{row['plain']:.4f} weighted{row['weighted']:.4f} {time.time()-t0:.0f}s", flush=True)

summary = {"device": str(DEV),
           "plain_mean": float(np.mean([r["plain"] for r in reports])),
           "weighted_mean": float(np.mean([r["weighted"] for r in reports])),
           "plain_median": float(np.median([r["plain"] for r in reports])),
           "weighted_median": float(np.median([r["weighted"] for r in reports])),
           "interpretation": "下游误差~1%=编译算法对得上软件;weighted<plain=重要度加权生长算法更优;~39%=输入基投影损失",
           "layers": reports}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\compile_algorithm_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)