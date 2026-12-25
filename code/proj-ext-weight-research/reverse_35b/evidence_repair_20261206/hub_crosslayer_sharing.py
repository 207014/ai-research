# 枢纽专家跨层权重共享核实:hub专家(128/176/235/222)跨层权重是否真相同(可压缩)还是仅选择频率高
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


hubs = [128, 176, 235, 222, 0, 64]
# 收集各层 hub 专家 gate 权重
gate_by_layer = {}
for block in prog.iter_layers():
    layer = block["layer"]
    g = block["weights"]["ffn_gate_exps_weight"]
    gate_by_layer[layer] = {e: gpu(np.asarray(g[e])) for e in hubs}

layers = sorted(gate_by_layer)
recs = []
for e in hubs:
    cos_pairs = []
    for i in range(len(layers)):
        for j in range(i + 1, len(layers)):
            a = gate_by_layer[layers[i]][e].flatten()
            b = gate_by_layer[layers[j]][e].flatten()
            c = float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-9))
            cos_pairs.append(c)
    recs.append({"expert": e, "cross_layer_cos_mean": float(np.mean(cos_pairs)),
                 "cross_layer_cos_max": float(np.max(cos_pairs)),
                 "cross_layer_cos_min": float(np.min(cos_pairs))})
    print(f"专家{e} 跨层gate权重cos 均值{np.mean(cos_pairs):.4f} 最大{np.max(cos_pairs):.4f} {time.time()-t0:.0f}s", flush=True)

summary = {"device": str(DEV),
           "interpretation": "跨层cos~1.0=权重真共享(枢纽可压缩,40层塌成少数);cos~0=各层独立权重,枢纽仅选择频率高非权重共享",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\hub_crosslayer_sharing_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)