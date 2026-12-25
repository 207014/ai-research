"""推导:两个连续delta更新能否合并成一次(决定life的G块数能否少于源GDN层数)。
单步: S' = g*S + k⊗delta, delta=(v-g*S^T k)b —— 相对旧状态的增量秩<=1。
两步: S2 = g2*g1*S0 + g2*k1⊗d1 + k2⊗d2 —— 相对旧状态的增量秩<=2。
若实测秩为2且两秩一分量不平行,则任何单步参数都无法复现两步,块数不可压缩。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
rng = np.random.RandomState(0)
TRIALS = 200
DK = 128


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


ranks, parallel = [], []
for _ in range(TRIALS):
    S0 = rng.randn(DK, DK) * 0.1
    g1, g2 = np.exp(-np.abs(rng.randn()) * 0.05), np.exp(-np.abs(rng.randn()) * 0.05)
    k1, k2 = unit(rng.randn(DK)), unit(rng.randn(DK))
    v1, v2 = rng.randn(DK), rng.randn(DK)
    b1, b2 = rng.uniform(0.2, 1.0, 2)
    S1 = g1 * S0 + np.outer(k1, (v1 - g1 * S0.T @ k1) * b1)
    S2 = g2 * S1 + np.outer(k2, (v2 - g2 * S1.T @ k2) * b2)
    increment = S2 - (g1 * g2) * S0
    singular = np.linalg.svd(increment, compute_uv=False)
    ranks.append(int((singular > singular[0] * 1e-10).sum()))
    term1 = g2 * np.outer(k1, (v1 - g1 * S0.T @ k1) * b1)
    term2 = np.outer(k2, (v2 - g2 * S1.T @ k2) * b2)
    cos = abs(term1.ravel() @ term2.ravel()) / (np.linalg.norm(term1) * np.linalg.norm(term2) + 1e-12)
    parallel.append(float(cos))

summary = {
    "question": "Can two consecutive delta-rule updates be merged into one life GDN step?",
    "trials": TRIALS,
    "increment_rank_min": int(min(ranks)),
    "increment_rank_max": int(max(ranks)),
    "increment_rank_two_fraction": float(np.mean(np.array(ranks) == 2)),
    "max_cosine_between_the_two_rank_one_terms": float(max(parallel)),
    "single_step_increment_rank": 1,
    "interpretation": "A single life step adds at most a rank-one increment to the decayed state, while two "
                      "consecutive source updates add a rank-two increment whose two terms are not parallel. "
                      "No choice of (g,k,v,beta) in one step can reproduce it, so one life G block cannot "
                      "realise two source GDN layers.",
    "consequence": "Exact realisation of the source's 30 GDN layers needs 30 life G blocks; life's 5 G blocks "
                   "cannot be made lossless by any weight assignment.",
    "note": "Exact arithmetic on synthetic inputs, no model load. Structural argument, independent of tokens.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\gdn_depth_merge.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
