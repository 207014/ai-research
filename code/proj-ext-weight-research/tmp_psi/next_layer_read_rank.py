"""决定性判据:下一层实际读走源层输出的多少维?
若下一层的读取矩阵行空间秩<=512,则512维残差足以无损承载该层输出(不管用谁的算法);
若秩=2048(满),则该层输出的全部方向都参与后续计算,d=512 必然有损。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
LAYERS = (0, 9, 19, 29, 38)
LIFE_D = 512


def weight(layer, name):
    path = WT / f"blk_{layer}_{name}.npy"
    return np.load(path, mmap_mode="r").astype(np.float64) if path.exists() else None


def stacked_reads(layer):
    """Every next-layer matrix that reads the 2048-wide block output of `layer`."""
    parts = []
    for name, width in (("hc_ffn_down_inject_weight", 2048), ("ffn_gate_inp_weight", 2048),
                        ("attn_qkv_gate_weight", 2048), ("attn_q_weight", 2048),
                        ("attn_k_weight", 2048), ("attn_v_weight", 2048)):
        matrix = weight(layer, name)
        if matrix is None:
            continue
        matrix = matrix.reshape(matrix.shape[0], -1)
        parts.append(matrix[:, :width])
    return np.concatenate(parts, axis=0)


report = {}
for layer in LAYERS:
    reads = stacked_reads(layer + 1)
    singular = np.linalg.svd(reads, compute_uv=False)
    energy = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    report[str(layer)] = {
        "next_layer": layer + 1,
        "read_rows": int(reads.shape[0]),
        "columns": int(reads.shape[1]),
        "rank_99": int(np.searchsorted(energy, 0.99) + 1),
        "rank_999": int(np.searchsorted(energy, 0.999) + 1),
        "rank_9999": int(np.searchsorted(energy, 0.9999) + 1),
        "numerical_rank": int((singular > singular[0] * 1e-6).sum()),
    }

summary = {
    "question": "How many dimensions of a source layer's output does the next layer actually read?",
    "life_d": LIFE_D,
    "layers": report,
    "worst_rank_9999": max(row["rank_9999"] for row in report.values()),
    "reads_fit_in_512": bool(all(row["rank_9999"] <= LIFE_D for row in report.values())),
    "note": "Row-space rank of the stacked next-layer read matrices. A rank above 512 means more than 512 "
            "directions of the block output enter the next layer's computation, so a 512-dim residual cannot "
            "carry that layer's output without loss, whatever algorithm is used to encode it.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\next_layer_read_rank.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
