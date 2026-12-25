"""检验:源40层里是否存在可无损丢弃的冗余层(权重相同/恒等/零)。
若有,深度壁垒可松动;若全部互异且非零,40层必须逐层实现。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
LAYERS = range(40)
PROBES = ("ssm_out_weight", "ffn_gate_inp_weight", "hc_ffn_down_inject_weight")


def flat(layer, name):
    path = WT / f"blk_{layer}_{name}.npy"
    if not path.exists():
        return None
    return np.load(path, mmap_mode="r").astype(np.float64).ravel()


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


report = {}
for name in PROBES:
    rows = {layer: flat(layer, name) for layer in LAYERS}
    present = [layer for layer, row in rows.items() if row is not None]
    norms = {layer: float(np.linalg.norm(rows[layer])) for layer in present}
    pairs = [(a, b) for i, a in enumerate(present) for b in present[i + 1:]]
    cosines = [cosine(rows[a], rows[b]) for a, b in pairs]
    report[name] = {
        "layers_present": len(present),
        "missing_layers": [layer for layer in LAYERS if layer not in present],
        "min_norm": min(norms.values()),
        "max_norm": max(norms.values()),
        "max_pairwise_cosine": max(cosines),
        "mean_pairwise_cosine": float(np.mean(cosines)),
        "pairs_at_cosine_above_0.9": int(sum(c > 0.9 for c in cosines)),
    }

summary = {
    "question": "Are any of the source's 40 layers exactly redundant, so that fewer than 40 stages suffice?",
    "probes": report,
    "any_zero_or_duplicate_layer": bool(any(row["min_norm"] == 0.0 or row["pairs_at_cosine_above_0.9"] > 0
                                            for row in report.values())),
    "note": "Exact redundancy means identical or zero weights. Similar-but-different layers still have to be "
            "realised, so a low pairwise cosine does not license dropping a layer.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\source_layer_redundancy.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
