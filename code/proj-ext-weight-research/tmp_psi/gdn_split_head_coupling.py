"""推导而非试错:life多头并联能否无损承载源GDN单个耦合头。
源: S[128,128], kv=S^T k, delta=(v-kv)b, S+=k⊗delta, out=S^T q。
对照: 同样4个64x64头, 只改一件事——每头的kv是否跨键半求和。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
rng = np.random.RandomState(0)
T, DK = 48, 128
HALF = DK // 2


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


k = unit(rng.randn(T, DK))
q = unit(rng.randn(T, DK))
v = rng.randn(T, DK)
gate = -np.abs(rng.randn(T)) * 0.05
beta = rng.uniform(0.2, 1.0, T)


def source():
    S = np.zeros((DK, DK))
    out = []
    for t in range(T):
        S *= np.exp(gate[t])
        delta = (v[t] - S.T @ k[t]) * beta[t]
        S += np.outer(k[t], delta)
        out.append(S.T @ q[t])
    return np.array(out)


def blocks(coupled):
    heads = [[np.zeros((HALF, HALF)) for _ in range(2)] for _ in range(2)]
    out = []
    for t in range(T):
        decay = np.exp(gate[t])
        for i in range(2):
            for j in range(2):
                heads[i][j] *= decay
        kv = np.zeros(DK)
        for i in range(2):
            ki = k[t, i * HALF:(i + 1) * HALF]
            for j in range(2):
                kv[j * HALF:(j + 1) * HALF] += heads[i][j].T @ ki
        for i in range(2):
            ki = k[t, i * HALF:(i + 1) * HALF]
            for j in range(2):
                sl = slice(j * HALF, (j + 1) * HALF)
                seen = kv[sl] if coupled else heads[i][j].T @ ki
                heads[i][j] += np.outer(ki, (v[t, sl] - seen) * beta[t])
        step = np.zeros(DK)
        for i in range(2):
            qi = q[t, i * HALF:(i + 1) * HALF]
            for j in range(2):
                step[j * HALF:(j + 1) * HALF] += heads[i][j].T @ qi
        out.append(step)
    return np.array(out)


src = source()
independent = blocks(coupled=False)
coupled = blocks(coupled=True)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


RANK = 100
summary = {
    "question": "Can life's independent 64x64 heads jointly carry one coupled 128x128 source head without loss?",
    "tokens": T,
    "independent_heads_relative_l2": rel(independent, src),
    "coupled_heads_relative_l2": rel(coupled, src),
    "interpretation": "The same four 64x64 heads reproduce the source exactly once each head's kv is summed "
                      "across key halves, and fail when each head uses only its own half. The failure is "
                      "within-step coupling between heads, not capacity: life's heads cannot exchange kv "
                      "inside one step, so splitting one source head across them is lossy by construction.",
    "state_numbers_for_rank_100_head": RANK * (2 * DK - RANK),
    "life_state_entries_per_head": 64 * 64,
    "source_state_entries_per_head": DK * DK,
    "life_residual_between_blocks": 512,
    "note": "Exact arithmetic on synthetic inputs, no model load. The coupling is structural, so it does not "
            "depend on the particular tokens or on any measured activation.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\gdn_split_head_coupling.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
