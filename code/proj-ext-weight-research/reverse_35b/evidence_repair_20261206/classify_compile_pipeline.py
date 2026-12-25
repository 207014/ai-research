# Ψ-lang 批量分类编译管线:35B软件(专家函数)按功能分类->写律生长life权重->held-out行为验证
# owner愿景:软件深度解析批量分类->算法逆向生长权重干净排好对上软件,零训练非手写非复制
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi"]
from psi_lang_program import PsiProgram
from psi_lang_compiler import compile_expert_input_basis, compile_expert_channel_tiles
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


# 取一层,按路由功能分类专家(用真实转储的路由ids统计哪些专家被哪些输入选)
layer = 39
block = next(b for b in prog.iter_layers() if b["layer"] == layer)
weights = block["weights"]
gate = weights["ffn_gate_exps_weight"]; up = weights["ffn_up_exps_weight"]; down = weights["ffn_down_exps_weight"]
mixed_row, ids_row, probs_row = snap.ffn_input(layer)
X = gpu(snap.read(mixed_row)).reshape(-1, W)
ids = snap.read(ids_row).reshape(len(X), 8).astype(np.int64)
probs = gpu(snap.read(probs_row)).reshape(len(X), 8)
# 软件分类:按专家被选频率分组(枢纽=高频,专用=低频)——统计分类
freq = np.bincount(ids.flatten(), minlength=256)
order = np.argsort(-freq)
hub = order[:16]    # 高频枢纽专家
print(f"L{layer} 枢纽专家(高频16): {hub.tolist()} 频率{freq[hub].tolist()}", flush=True)

# 编译枢纽专家函数进 life 形状权重:每专家专属输入基(512)+精确发射折叠
# 下游消费=next HC or head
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

g_hub = gpu(np.asarray(gate[hub])); u_hub = gpu(np.asarray(up[hub])); d_hub = gpu(np.asarray(down[hub]))
Pin = compile_expert_input_basis(g_hub, u_hub, rank=512)   # [16,512,W] 生长输入基
gl = torch.bmm(g_hub, Pin.transpose(1, 2))                 # [16,512,512] life gate
ul = torch.bmm(u_hub, Pin.transpose(1, 2))
emit = torch.bmm(output_read[None].expand(16, -1, -1), d_hub)  # [16,80,512] 精确发射


def relative(p, r):
    return float(((p - r).square().sum() / r.square().sum().clamp_min(1e-20)).sqrt().item())


# held-out:用真实输入X,life形状专家函数 vs 源完整专家函数(下游读数)
errs = []
for i in range(len(X)):
    x = X[i]
    sel = ids[i]; pr = probs[i]
    # 源完整 MoE 下游输出
    full = torch.zeros(80, device=DEV)
    life = torch.zeros(80, device=DEV)
    for k in range(8):
        e = sel[k]
        if e not in hub:
            continue
        j = int(np.where(hub == e)[0][0])
        act_full = F.silu(gpu(np.asarray(gate[e])) @ x) * (gpu(np.asarray(up[e])) @ x)
        full += pr[k] * (output_read @ (gpu(np.asarray(down[e])) @ act_full))
        xl = Pin[j] @ x
        act_life = F.silu(gl[j] @ xl) * (ul[j] @ xl)
        life += pr[k] * (emit[j] @ act_life)
    if full.norm() > 1e-6:
        errs.append(relative(life, full))
summary = {"device": str(DEV), "layer": layer, "hub_experts": hub.tolist(),
           "heldout_downstream_rel_l2_mean": float(np.mean(errs)) if errs else None,
           "heldout_downstream_rel_l2_max": float(np.max(errs)) if errs else None,
           "n_eval": len(errs),
           "interpretation": "枢纽专家life形状编译下游误差~1%=分类编译管线对得上软件;大=输入基投影损失(容量墙)"}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\classify_compile_pipeline_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)