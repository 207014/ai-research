"""推导:源GDN头的无损拆分轴是值轴还是键轴?
源: S[128,128], kv=S^T k, delta=(v-kv)b, S+=k⊗delta, out=S^T q。
对照A 值轴拆: 2个头, 各 dk=128(完整键空间) dv=64, 各自独立跑delta律, 输出拼接。
对照B 键轴拆: 4个头, 各 dk=64 dv=64, 独立跑delta律, 输出按值半相加(已知有损)。"""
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


def value_split():
    """Two heads, each keeps the whole key space and one value half."""
    heads = [np.zeros((DK, HALF)) for _ in range(2)]
    out = []
    for t in range(T):
        decay = np.exp(gate[t])
        step = []
        for j in range(2):
            sl = slice(j * HALF, (j + 1) * HALF)
            heads[j] *= decay
            heads[j] += np.outer(k[t], (v[t, sl] - heads[j].T @ k[t]) * beta[t])
            step.append(heads[j].T @ q[t])
        out.append(np.concatenate(step))
    return np.array(out)


def key_split():
    """Four heads, each keeps one key half and one value half."""
    heads = [[np.zeros((HALF, HALF)) for _ in range(2)] for _ in range(2)]
    out = []
    for t in range(T):
        decay = np.exp(gate[t])
        for i in range(2):
            for j in range(2):
                heads[i][j] *= decay
        step = np.zeros(DK)
        for i in range(2):
            ki = k[t, i * HALF:(i + 1) * HALF]
            qi = q[t, i * HALF:(i + 1) * HALF]
            for j in range(2):
                sl = slice(j * HALF, (j + 1) * HALF)
                heads[i][j] += np.outer(ki, (v[t, sl] - heads[i][j].T @ ki) * beta[t])
                step[sl] += heads[i][j].T @ qi
        out.append(step)
    return np.array(out)


src = source()


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


summary = {
    "question": "Which axis of a source GDN head can be split across independent life heads without loss?",
    "tokens": T,
    "value_axis_split_relative_l2": rel(value_split(), src),
    "key_axis_split_relative_l2": rel(key_split(), src),
    "interpretation": "Splitting the value axis is exact because each head still contracts over the whole key "
                      "space, which is all the delta rule needs; splitting the key axis is lossy because each "
                      "head's kv misses the other key half. So the binding life requirement is dk>=128, while "
                      "dv may stay 64.",
    "required_life_head": {"dk": 128, "dv": 64},
    "heads_per_source_layer": 32 * (128 // 64),
    "state_entries_per_source_layer": 32 * (128 * 128),
    "note": "Exact arithmetic on synthetic inputs, no model load. Same update order as the source: "
            "decay, then kv, then update, then read.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\gdn_split_axis.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
