"""无损接口判据:源各层可达流形维数 vs life 的 d=512。
对每层的四流残差(l_last,8192维)与块输出(ffn_out/linear_attn_out,2048维):
训练段做SVD,报告各能量阈值的秩、是否被样本数封顶、512维下的held-out残差,
并给出"若装不下,d 需要多少"。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
DUMP = Path(r"C:\权重研究\reverse_35b\activations_manifold_long")
if not (DUMP / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    DUMP = Path(r"D:\权重研究_dump\old_activations_archive\activations_manifold_long")
LIFE_D = 512
LAYERS = (0, 9, 19, 29, 38)
# Source attention layers are 3,7,11,...,39; their mixer output is attn_output, not linear_attn_out.
MIXER = {layer: ("attn_output" if layer % 4 == 3 else "linear_attn_out") for layer in LAYERS}
PROBES = {"l_last": 8192, "ffn_out": 2048, "linear_attn_out": 2048, "attn_output": 2048}

rows = [json.loads(line) for line in (DUMP / "manifest.jsonl").open(encoding="utf-8")]


def load(name, layer):
    """Concatenate every ubatch record of one tensor in manifest order."""
    parts = []
    for row in rows:
        if row["name"] != f"{name}-{layer}":
            continue
        data = np.fromfile(DUMP / row["file"], dtype=np.float32)
        shape = tuple(reversed(row["ne"]))
        parts.append(data.reshape(shape).reshape(-1, PROBES[name]))
    return np.concatenate(parts, axis=0) if parts else None


def analyse(matrix):
    cut = int(len(matrix) * 0.8)
    train, hold = matrix[:cut], matrix[cut:]
    _, singular, vt = np.linalg.svd(train, full_matrices=False)
    energy = np.cumsum(singular.astype(np.float64) ** 2) / np.sum(singular.astype(np.float64) ** 2)
    def rank_at(level):
        return int(np.searchsorted(energy, level) + 1)
    keep = vt[:LIFE_D]
    residual = hold - (hold @ keep.T) @ keep
    return {
        "samples": int(len(matrix)),
        "columns": int(matrix.shape[1]),
        "sample_limited": bool(len(train) <= matrix.shape[1]),
        "rank_99": rank_at(0.99),
        "rank_999": rank_at(0.999),
        "rank_9999": rank_at(0.9999),
        "numerical_rank": int((singular > singular[0] * 1e-6).sum()),
        "heldout_residual_relative_l2_at_512": float(np.linalg.norm(residual) / np.linalg.norm(hold)),
    }


report, missing = {}, {}
for layer in LAYERS:
    report[str(layer)] = {}
    for name in ("l_last", "ffn_out", MIXER[layer]):
        matrix = load(name, layer)
        if matrix is None:
            missing.setdefault(str(layer), []).append(name)
            continue
        report[str(layer)][name] = analyse(matrix)

fits = [row["heldout_residual_relative_l2_at_512"] for layer in report.values() for row in layer.values()]
limited = [row["sample_limited"] for layer in report.values() for row in layer.values()]
needs = [row["rank_9999"] for layer in report.values() for row in layer.values()]
summary = {
    "question": "Is the reachable manifold of each source layer small enough for life's d=512 residual?",
    "life_d": LIFE_D,
    "layers": report,
    "missing_probes": missing,
    "worst_heldout_residual_at_512": max(fits),
    "worst_rank_9999": max(needs),
    "any_sample_limited": any(limited),
    "verdict": None if any(limited) else bool(max(fits) < 0.01),
    "note": "sample_limited means the training rows are fewer than the columns, so the rank is capped by the "
            "sample count and no verdict is licensed. verdict is the interface test only; it says nothing "
            "about GDN head coupling or about capability.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\source_manifold_vs_life_d512.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
