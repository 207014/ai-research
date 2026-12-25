"""解析输出头的结构:它的主导方向对应什么词,即模型「偏好怎么说」的规则。
纯权重解析,不抓激活。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")

head = np.load(WT / "output_weight.npy", mmap_mode="r")
print("output head", head.shape, head.dtype, flush=True)
rows = torch.tensor(np.array(head[:200000], copy=True), dtype=torch.float32, device=DEVICE)
centre = rows.mean(0, keepdim=True)
rows = rows - centre

torch.manual_seed(0)
K = 64
omega = torch.randn(rows.shape[1], K + 16, device=DEVICE)
sample = rows @ omega
for _ in range(2):
    sample = rows @ (rows.T @ sample)
q, _ = torch.linalg.qr(sample)
small = (q.T @ rows) @ (rows.T @ q)
eigenvalues, eigenvectors = np.linalg.eigh(small.cpu().numpy().astype(np.float64))
order = np.argsort(eigenvalues)[::-1][:K]
singular = np.sqrt(np.maximum(eigenvalues[order], 1e-12))
directions = (rows.T @ (q @ torch.tensor(eigenvectors[:, order], dtype=torch.float32,
                                         device=DEVICE))) / torch.tensor(singular, dtype=torch.float32,
                                                                        device=DEVICE)
directions = torch.nn.functional.normalize(directions, dim=0)
projection = rows @ directions
print(f"decomposed {time.time() - STARTED:.0f}s", flush=True)

vocab_path = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS")
tokens = None
for candidate in ROOT.parent.glob("**/tokenizer*.json"):
    tokens = candidate
    break
summary = {
    "question": "What do the dominant directions of the output head encode?",
    "method": "Randomised SVD of the centred output head on GPU; top tokens per direction by projection.",
    "head_shape": list(head.shape),
    "directions": [],
}
top = torch.topk(projection, 12, dim=0)
for index in range(K):
    ids = top.indices[:, index].tolist()
    summary["directions"].append({
        "rank": index,
        "singular_value": float(singular[index]),
        "energy_share": float(singular[index] ** 2 / (singular ** 2).sum()),
        "top_token_ids": ids,
    })
out = ROOT / "evidence_repair_20261206" / "output_head_structure.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
np.savez(ROOT / "evidence_repair_20261206" / "output_head_directions.npz",
         directions=directions.cpu().numpy(), singular=singular)
print(json.dumps({k: v for k, v in summary.items() if k != "directions"}, ensure_ascii=False), flush=True)
print("top-5 directions energy:", [round(d["energy_share"], 4) for d in summary["directions"][:5]], flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
