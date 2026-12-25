"""功能级译码一个专家:拆成 512 对(检测方向, 输出方向)原语,写进 life FFN,验证复现同一函数。
专家 y = down @ (SiLU(gate@x) * (up@x))。第 i 个隐藏通道 = 一对原语:
  检测 = (gate[i], up[i]) 两个 2048 维方向; 输出 = down[:,i] 2048 维方向。
life FFN 同构: w3(silu(w1 x)*w2 x),所以 w1行=gate, w2行=up, w3列=down。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.model import FFN

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
LAYER, EXPERT = 38, 206

program = PsiProgram()
block = program.load_layer(LAYER)
w = block["weights"]
gate = np.asarray(w["ffn_gate_exps_weight"][EXPERT]).astype(np.float64)
up = np.asarray(w["ffn_up_exps_weight"][EXPERT]).astype(np.float64)
down = np.asarray(w["ffn_down_exps_weight"][EXPERT]).astype(np.float64)
print(f"expert L{LAYER}e{EXPERT} gate{gate.shape} up{up.shape} down{down.shape}", flush=True)


def source_function(x):
    g = gate @ x
    u = up @ x
    return down @ ((g / (1 + np.exp(-g))) * u)


# Input projection: the expert reads 2048 dims, life carries 512. Use the expert's own read space.
gu = np.vstack([gate, up])
_, _, vt = np.linalg.svd(gu, full_matrices=False)
Pin = vt[:512]
ud, _, _ = np.linalg.svd(down, full_matrices=False)
Pout = ud[:, :512].T

gate_l = gate @ Pin.T
up_l = up @ Pin.T
down_l = Pout @ down

ffn = FFN(512, 512).to(DEVICE).eval()
ffn.w1.weight.data = torch.tensor(gate_l, dtype=torch.float32, device=DEVICE)
ffn.w2.weight.data = torch.tensor(up_l, dtype=torch.float32, device=DEVICE)
ffn.w3.weight.data = torch.tensor(down_l, dtype=torch.float32, device=DEVICE)

rng = np.random.RandomState(0)
trials = []
for trial in range(64):
    x2048 = rng.randn(2048)
    x2048 /= np.linalg.norm(x2048) / 10
    x512 = x2048 @ Pin.T
    target = Pout @ source_function(x2048)
    with torch.no_grad():
        got = ffn(torch.tensor(x512, dtype=torch.float32, device=DEVICE)[None])[0].cpu().numpy().astype(np.float64)
    cos = float(got @ target / (np.linalg.norm(got) * np.linalg.norm(target) + 1e-12))
    rel = float(np.linalg.norm(got - target) / (np.linalg.norm(target) + 1e-12))
    trials.append({"cos": cos, "rel_l2": rel})

summary = {
    "question": "Can one expert be decoded into (detector, output) primitives and rewritten in life's FFN?",
    "layer": LAYER, "expert": EXPERT,
    "primitives": int(gate.shape[0]),
    "construction": "w1 row i = gate[i] @ Pin.T, w2 row i = up[i] @ Pin.T, w3 column i = Pout @ down[:,i]",
    "input_basis": "top-512 right singular vectors of [gate; up]",
    "output_basis": "top-512 left singular vectors of down (transposed to 512x2048)",
    "cos_mean": float(np.mean([t["cos"] for t in trials])),
    "cos_min": float(np.min([t["cos"] for t in trials])),
    "rel_l2_mean": float(np.mean([t["rel_l2"] for t in trials])),
    "trials": len(trials),
    "note": "Inputs are random directions in the source 2048-space, projected by the expert's own read basis. "
            "This verifies the primitive decomposition and rewrite, not behaviour on real text.",
}
out = ROOT / "evidence_repair_20261206" / "expert_primitive_decode.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
