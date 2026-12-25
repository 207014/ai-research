# 动态核心机制:life GDN快权S动态生成+施加专家局部函数(512空间),delta写S读Sᵀh,验动态按需fit512
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
sys.path[:0] = [r"C:\权重研究\tools", r"C:\权重研究\tmp_psi", r"D:\研究\life"]
from psi_lang_program import PsiProgram
from life.model.gdn import gdn_recurrent

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
prog = PsiProgram()
W = prog.source_width
d = 512


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


# 取L39一个专家的局部down函数(512x512 via 自然基),测GDN S动态持有+施加
layer = 39
block = next(b for b in prog.iter_layers() if b["layer"] == layer)
down = np.asarray(block["weights"]["ffn_down_exps_weight"][235])  # [2048,512]
gate = np.asarray(block["weights"]["ffn_gate_exps_weight"][235])
up = np.asarray(block["weights"]["ffn_up_exps_weight"][235])
# 输入自然基512
gu = np.vstack([gate, up]).astype(np.float64)
_, _, Vt = np.linalg.svd(gu, full_matrices=False)
Pin = Vt[:512]                       # [512,2048]
Ud, _, _ = np.linalg.svd(down.astype(np.float64), full_matrices=False)
Pout = Ud[:, :512].T                 # [512,2048]
dl = (Pout @ down.astype(np.float64)).astype(np.float32)   # [512,512] 局部down
gl = (gate.astype(np.float64) @ Pin.T).astype(np.float32)
ul = (up.astype(np.float64) @ Pin.T).astype(np.float32)

rng = np.random.RandomState(0)
H = rng.randn(64, 512).astype(np.float32)
Hn = H / np.linalg.norm(H, axis=1, keepdims=True) * 10
# 目标:dl @ h (局部down施加)
target = (dl @ Hn.T).T               # [64,512]

# GDN S动态写入dl:Sᵀq=dl@q => S=dlᵀ.用delta从k=基,v=dlᵀ列写S
S = torch.zeros(1, 1, d, d, device=DEV)
eye = np.eye(512, dtype=np.float32)
dlT = dl.T.copy()                    # S目标=dlᵀ使Sᵀq=dl q
kg = gpu(eye)[None, None]            # [1,1,512,512] k=基
vg = gpu(dlT)[None, None]            # v=dlᵀ行(=dl列)
kn = kg / kg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
g0 = torch.zeros(1, 1, 512, device=DEV); b1 = torch.ones(1, 1, 512, device=DEV)
for _ in range(3):                   # 多遍delta收敛
    _, S = gdn_recurrent(kn, kn, vg, g0, b1, S)
# 动态读:Sᵀh
qg = gpu(Hn)[None, None]
qn = qg / qg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
k0 = torch.zeros_like(qn); v0 = torch.zeros_like(qn); b0 = torch.zeros(1, 1, 64, device=DEV)
outs, _ = gdn_recurrent(qn, k0, v0, g0, b0, S)
read = outs[0, 0].cpu().numpy()
cos = [float(read[i] @ target[i] / (np.linalg.norm(read[i]) * np.linalg.norm(target[i]) + 1e-9)) for i in range(64)]
summary = {"device": str(DEV), "mechanism": "GDN S动态持有+施加512x512专家局部down",
           "cos_mean": float(np.mean(cos)), "cos_min": float(np.min(cos)),
           "note": "cos~1=GDN快权动态生成施加512函数成立(动态按需fit512,绕静态墙);低=delta写矩阵须改进"}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\gdn_dynamic_function_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)