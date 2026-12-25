"""多节点无损判据:源GDN全部头合起来的联合秩,对比life 5个G块的总容量(5*8*64=2560)。
联合秩<=2560且held-out残差~0 => 多节点无损转换可行;否则给出A路线需要的确切维度。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
LIFE_TOTAL = 5 * 8 * 64          # 5 G blocks * 8 heads * 64 dims


def load(directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / "manifest.jsonl").open(encoding="utf-8")]
    def get(name):
        row = next(row for row in rows if row["name"] == f"{name}-0")
        data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
        return data.reshape(tuple(reversed(row["ne"])))
    return {
        "q": get("q_conv_predelta")[0].reshape(-1, 16 * 128),
        "k": get("k_conv_predelta")[0].reshape(-1, 16 * 128),
        "v": get("v_conv_predelta")[0].reshape(-1, 32 * 128),
    }


def _dd(name):  # 旧转储已移D(49号§5.3)
    d = ROOT / name
    return d if (d / "manifest.jsonl").exists() else Path(r"D:\权重研究_dump\old_activations_archive") / name
train = [load(_dd("activations_long3")), load(_dd("activations_long4"))]
hold = load(_dd("activations_long2"))
CAT = {key: np.concatenate([row[key] for row in train]) for key in train[0]}


def report(rows_train, rows_hold):
    _, singular, vt = np.linalg.svd(rows_train, full_matrices=False)
    energy = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    def rank_at(level):
        return int(np.searchsorted(energy, level) + 1)
    keep = vt[:LIFE_TOTAL]
    residual = rows_hold - (rows_hold @ keep.T) @ keep
    return {
        "columns": int(rows_train.shape[1]),
        "samples": int(rows_train.shape[0]),
        "sample_limited": bool(rows_train.shape[0] <= rows_train.shape[1]),
        "rank_99": rank_at(0.99),
        "rank_999": rank_at(0.999),
        "rank_9999": rank_at(0.9999),
        "numerical_rank": int((singular > singular[0] * 1e-6).sum()),
        "heldout_residual_relative_l2_at_life_total": float(np.linalg.norm(residual) / np.linalg.norm(rows_hold)),
    }


joint = {name: report(CAT[name], hold[name]) for name in ("q", "k", "v")}
sample_limited = any(row["sample_limited"] for row in joint.values())
heldout_covered = all(row["heldout_residual_relative_l2_at_life_total"] < 0.01 for row in joint.values())
summary = {
    "question": "Can all source GDN heads jointly fit in the total capacity of life's five G blocks without loss?",
    "life_total_dims": LIFE_TOTAL,
    "train_tokens": int(len(CAT["v"])),
    "heldout_tokens": int(len(hold["v"])),
    "joint": joint,
    "sample_limited": sample_limited,
    "heldout_covered_by_training_span": heldout_covered,
    "lossless_within_life_total": None if sample_limited or not heldout_covered else bool(
        all(row["rank_9999"] <= LIFE_TOTAL for row in joint.values())),
    "note": "Joint rank across all heads of one source layer, measured on real dynamic trajectories. "
            "With fewer samples than columns the rank is capped by the sample count, and the held-out residual "
            "shows whether the training span covers new inputs; in that case no capacity verdict is licensed. "
            "life's five G blocks are sequential, so even a passing rank is an upper bound, not a construction.",
}
out = ROOT / "evidence_repair_20261206" / "gdn_joint_rank_vs_life_capacity.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
