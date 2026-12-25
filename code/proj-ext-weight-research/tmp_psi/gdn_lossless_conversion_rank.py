"""无损转换的可行性判据:源GDN动态轨迹(q/k/v)与快权S的真实秩。
若每头轨迹秩<=64且held-out投影残差~0,则128->64存在无损坐标变换;否则任何截断都有损。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
SSM_A = np.load(WT / "blk_0_ssm_a.npy").astype(np.float64).reshape(-1)


def load(directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / "manifest.jsonl").open(encoding="utf-8")]
    def get(name):
        row = next(row for row in rows if row["name"] == f"{name}-0")
        data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
        return data.reshape(tuple(reversed(row["ne"])))
    tokens = get("q_conv_predelta").shape[2]
    return {
        "q": get("q_conv_predelta")[0],
        "k": get("k_conv_predelta")[0],
        "v": get("v_conv_predelta")[0],
        "gate": get("gate")[0, 0],
        "beta": get("beta_sigmoid")[0, :, :, 0],
    }


def _dd(name):  # 旧转储已移D(49号§5.3)
    d = ROOT / name
    return d if (d / "manifest.jsonl").exists() else Path(r"D:\权重研究_dump\old_activations_archive") / name
train = [load(_dd("activations_long3")), load(_dd("activations_long4"))]
hold = load(_dd("activations_long2"))
CAT = {key: np.concatenate([row[key] for row in train]) for key in train[0]}
LIMIT = 64


def rank_report(rows_train, rows_hold):
    _, singular, vt = np.linalg.svd(rows_train, full_matrices=False)
    energy = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    def rank_at(level):
        return int(np.searchsorted(energy, level) + 1)
    numerical = int((singular > singular[0] * 1e-6).sum())
    keep = vt[:LIMIT]
    residual = rows_hold - (rows_hold @ keep.T) @ keep
    return {
        "rank_99": rank_at(0.99),
        "rank_999": rank_at(0.999),
        "rank_9999": rank_at(0.9999),
        "numerical_rank": numerical,
        "heldout_residual_relative_l2_at_64": float(np.linalg.norm(residual) / np.linalg.norm(rows_hold)),
    }


def state_rank(sequence, head):
    k = sequence["k"][:, head % 16]
    v = sequence["v"][:, head]
    gate = sequence["gate"][:, head]
    beta = sequence["beta"][:, head]
    state = np.zeros((128, 128))
    for t in range(len(k)):
        state *= np.exp(gate[t])
        delta = (v[t] - state.T @ k[t]) * beta[t]
        state += np.outer(k[t], delta)
    singular = np.linalg.svd(state, compute_uv=False)
    energy = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    return {
        "rank_999": int(np.searchsorted(energy, 0.999) + 1),
        "rank_9999": int(np.searchsorted(energy, 0.9999) + 1),
        "numerical_rank": int((singular > singular[0] * 1e-6).sum()),
    }


per_head = {"q": [], "k": [], "v": []}
for head in range(32):
    k_head = head % 16
    per_head["q"].append(rank_report(CAT["q"][:, k_head], hold["q"][:, k_head]))
    per_head["k"].append(rank_report(CAT["k"][:, k_head], hold["k"][:, k_head]))
    per_head["v"].append(rank_report(CAT["v"][:, head], hold["v"][:, head]))
states = [state_rank(CAT, head) for head in range(32)]


def worst(rows, key):
    return max(row[key] for row in rows)


summary = {
    "question": "Does a lossless coordinate conversion from source 128-dim GDN heads into life 64-dim heads exist?",
    "limit_per_life_head": LIMIT,
    "train_tokens": int(len(CAT["q"])),
    "heldout_tokens": int(len(hold["q"])),
    "worst_head": {
        name: {key: worst(rows, key) for key in ("rank_99", "rank_999", "rank_9999", "numerical_rank")}
        for name, rows in per_head.items()
    },
    "worst_heldout_residual_at_64": {name: worst(rows, "heldout_residual_relative_l2_at_64") for name, rows in per_head.items()},
    "worst_state": {key: worst(states, key) for key in ("rank_999", "rank_9999", "numerical_rank")},
    "lossless_at_64": bool(all(worst(rows, "rank_9999") <= LIMIT for rows in per_head.values())
                           and worst(states, "rank_9999") <= LIMIT),
    "note": "Ranks are measured on real dynamic trajectories and the resulting fast-weight state, not on static weights. "
            "A rank above 64 means no coordinate change can make a 64-dim life head carry that head without loss.",
}
out = ROOT / "evidence_repair_20261206" / "gdn_lossless_conversion_rank.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
