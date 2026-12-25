# 完整动态专家管线:life FFN动态firing(gate/up)+GDN S动态施加down,512空间,vs源局部专家函数
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi", r"D:\研究\life"]
from psi_lang_program import PsiProgram
from life.model.gdn import gdn_recurrent
from life.model.model import FFN

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
prog = PsiProgram()
d = 512


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


layer = 39
block = next(b for b in prog.iter_layers() if b["layer"] == layer)
down = np.asarray(block["weights"]["ffn_down_exps_weight"][235]).astype(np.float64)
gate = np.asarray(block["weights"]["ffn_gate_exps_weight"][235]).astype(np.float64)
up = np.asarray(block["weights"]["ffn_up_exps_weight"][235]).astype(np.float64)
gu = np.vstack([gate, up]); _, _, Vt = np.linalg.svd(gu, full_matrices=False); Pin = Vt[:512]
Ud, _, _ = np.linalg.svd(down, full_matrices=False); Pout = Ud[:, :512].T
gl = (gate @ Pin.T).astype(np.float32); ul = (up @ Pin.T).astype(np.float32)
dl = (Pout @ down).astype(np.float32)

rng = np.random.RandomState(0)
XL = rng.randn(64, 512).astype(np.float32)
XLn = XL / np.linalg.norm(XL, axis=1, keepdims=True) * 10
# 源局部专家函数(512空间)
hid_src = (gl @ XLn.T)
hid_src = (hid_src / (1 + np.exp(-np.clip(hid_src, -30, 30)))) * (ul @ XLn.T)
target = (dl @ hid_src).T            # [64,512]

# life FFN动态firing: w1=gl,w2=ul,w3=I 输出hidden
ffn = FFN(d, d).to(DEV).float()
ffn.w1.weight.data = gpu(gl); ffn.w2.weight.data = gpu(ul)
_ax = torch.arange(d, device=DEV)
ffn.w3.weight.data = (_ax[:, None] == _ax[None, :]).float()
with torch.no_grad():
    hidden = ffn(gpu(XLn)[None])[0].cpu().numpy()   # [64,512] 动态firing
# GDN S动态施加down:S=dlᵀ,读Sᵀhidden
S = torch.zeros(1, 1, d, d, device=DEV)
eye = np.eye(512, dtype=np.float32)
kg = gpu(eye)[None, None]; vg = gpu(dl.T.copy())[None, None]
kn = kg / kg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
g0 = torch.zeros(1, 1, 512, device=DEV); b1 = torch.ones(1, 1, 512, device=DEV)
for _ in range(3):
    _, S = gdn_recurrent(kn, kn, vg, g0, b1, S)
qg = gpu(hidden)[None, None]
qn = qg / qg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
k0 = torch.zeros_like(qn); v0 = torch.zeros_like(qn); b0 = torch.zeros(1, 1, 64, device=DEV)
outs, _ = gdn_recurrent(qn, k0, v0, g0, b0, S)
read = outs[0, 0].cpu().numpy()
cos = [float(read[i] @ target[i] / (np.linalg.norm(read[i]) * np.linalg.norm(target[i]) + 1e-9)) for i in range(64)]
summary = {"device": str(DEV), "mechanism": "life FFN动态firing + GDN S动态down 完整专家管线",
           "cos_mean": float(np.mean(cos)), "cos_min": float(np.min(cos)),
           "note": "cos~1=完整动态专家管线成立(两边动态);低=非线性firing或S施加须改进"}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\dynamic_expert_pipeline_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)