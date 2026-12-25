"""批量译码全部 10240 个专家为(检测,输出)原语对,测每个的保真度,形成完整预制件库。
输出投影精确无损(down 列空间<=512);损失只在输入侧 [gate;up] 1024->512 截断。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_program import PsiProgram

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
RANK = 512
PROBES = 16

program = PsiProgram()
rng = np.random.RandomState(0)
probe_x = rng.randn(PROBES, 2048)
probe_x /= np.linalg.norm(probe_x, axis=1, keepdims=True) / 10
probe_gpu = torch.tensor(probe_x, dtype=torch.float32, device=DEVICE)

records = []
count = 0
for layer in range(program.n_layers):
    block = program.load_layer(layer)
    w = block["weights"]
    gate_all = np.asarray(w["ffn_gate_exps_weight"])
    up_all = np.asarray(w["ffn_up_exps_weight"])
    down_all = np.asarray(w["ffn_down_exps_weight"])
    for expert in range(gate_all.shape[0]):
        gate = gate_all[expert].astype(np.float64)
        up = up_all[expert].astype(np.float64)
        down = down_all[expert].astype(np.float64)

        down_gpu = torch.tensor(down, dtype=torch.float32, device=DEVICE)
        gram_out = (down_gpu.T @ down_gpu).cpu().numpy().astype(np.float64)
        ev_out, vec_out = np.linalg.eigh(gram_out)
        keep = ev_out > max(ev_out[-1] * 1e-10, 1e-12)
        pout = (down @ vec_out[:, keep] / np.sqrt(ev_out[keep])).T

        gu = np.vstack([gate, up])
        gu_gpu = torch.tensor(gu, dtype=torch.float32, device=DEVICE)
        gram_in = (gu_gpu @ gu_gpu.T).cpu().numpy().astype(np.float64)
        ev_in, vec_in = np.linalg.eigh(gram_in)
        order = np.argsort(ev_in)[::-1][:RANK]
        pin = (vec_in[:, order].T @ gu) / np.sqrt(np.maximum(ev_in[order], 1e-12))[:, None]

        captured = float(ev_in[order].sum() / max(ev_in.sum(), 1e-12))
        x512 = probe_x @ pin.T
        g = gate @ probe_x.T
        u = up @ probe_x.T
        source = ((g / (1 + np.exp(-g))) * u).T @ down.T
        target = source @ pout.T
        gl = torch.tensor(gate @ pin.T, dtype=torch.float32, device=DEVICE)
        ul = torch.tensor(up @ pin.T, dtype=torch.float32, device=DEVICE)
        dl = torch.tensor(pout @ down, dtype=torch.float32, device=DEVICE)
        xg = torch.tensor(x512, dtype=torch.float32, device=DEVICE)
        gg = xg @ gl.T
        uu = xg @ ul.T
        got = ((gg / (1 + torch.exp(-gg))) * uu) @ dl.T
        got = got.cpu().numpy().astype(np.float64)
        num = (got * target).sum(1)
        den = np.linalg.norm(got, axis=1) * np.linalg.norm(target, axis=1) + 1e-12
        records.append({"layer": layer, "expert": expert,
                        "input_energy_captured": captured,
                        "cos_mean": float((num / den).mean()),
                        "cos_min": float((num / den).min()),
                        "output_rank": int(keep.sum())})
        count += 1
    print(f"layer {layer} done, {count} experts, {time.time() - STARTED:.0f}s", flush=True)

cos = np.array([r["cos_mean"] for r in records])
energy = np.array([r["input_energy_captured"] for r in records])
summary = {
    "question": "Decode all 10240 experts into (detector, output) primitives; how faithfully does each rewrite?",
    "experts": len(records),
    "primitives_per_expert": RANK,
    "total_primitives": len(records) * RANK,
    "output_projection": "exact (down column space is at most 512-dimensional)",
    "cos_mean_over_experts": float(cos.mean()),
    "cos_median": float(np.median(cos)),
    "cos_p10": float(np.percentile(cos, 10)),
    "cos_min": float(cos.min()),
    "input_energy_captured_mean": float(energy.mean()),
    "input_energy_captured_p10": float(np.percentile(energy, 10)),
    "note": "Fidelity is measured on random directions in the source 2048-space, projected by each expert's "
            "own read basis. The loss is entirely the 1024->512 input truncation; the output side is exact.",
}
out = ROOT / "evidence_repair_20261206" / "all_experts_primitive_decode.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump({"summary": summary, "records": records}, stream, ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
