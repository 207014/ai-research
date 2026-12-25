"""容量曲线:真实词向量(真实语义重叠)下,写律能装多少关联,随维度怎么变。
键=源模型真实token嵌入(PCA降到d),值=随机方向,每条事实占一个神经元(同KnowledgeFFN数学)。
测:精确键检索率、带噪键检索率、以及真实键的重叠分布(对照人工簇0.7-0.9)。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
OUT = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\real_key_capacity_curve.json")
ALPHA, NOISE, TEST_KEYS = 5.0, 0.15, 256

embeddings = np.load(WT / "token_embd_weight.npy", mmap_mode="r")
rng = np.random.RandomState(0)
pool = np.array(embeddings[rng.choice(embeddings.shape[0], 20000, replace=False)], dtype=np.float64)
centre = pool.mean(0)
pool -= centre
_, _, vt = np.linalg.svd(pool, full_matrices=False)
basis = {d: vt[:d] for d in (256, 512, 1024, 2048)}


def unit(matrix):
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)


def overlap(keys):
    gram = keys @ keys.T
    np.fill_diagonal(gram, -np.inf)
    off = gram[~np.eye(len(keys), dtype=bool)]
    return {"mean_cosine": float(off.mean()), "p99_cosine": float(np.percentile(off, 99)),
            "max_cosine": float(off.max()), "mean_nearest_neighbour_cosine": float(gram.max(axis=1).mean())}


def trial(d, count):
    keys = unit(pool[:count] @ basis[d].T)
    values = unit(rng.randn(count, d))
    hidden = 3 * d
    if count > hidden:
        raise ValueError("count exceeds the neuron budget")
    gate = np.zeros((hidden, d))
    up = np.zeros((hidden, d))
    down = np.zeros((d, hidden))
    gate[:count] = ALPHA * keys
    up[:count] = ALPHA * keys
    down[:, :count] = ALPHA * values.T

    def retrieve(queries, expected):
        activation = gate @ queries.T
        activation = (activation / (1.0 + np.exp(-activation))) * (up @ queries.T)
        out = unit((down @ activation).T)
        scores = out @ values.T
        return float((np.argmax(scores, axis=1) == expected).mean())

    pick = rng.choice(count, min(TEST_KEYS, count), replace=False)
    exact = retrieve(keys[pick], pick)
    noisy = retrieve(unit(keys[pick] + rng.randn(len(pick), d) * NOISE), pick)
    return {"d": d, "N": count, "neurons": hidden, "exact_key_accuracy": exact,
            "noisy_key_accuracy": noisy, "key_overlap": overlap(keys[:min(count, 512)])}


records = []
for d in (256, 512, 1024, 2048):
    for factor in (0.5, 1.0, 2.0, 3.0):
        count = int(d * factor)
        record = trial(d, count)
        records.append(record)
        print(f"d={d} N={count} exact={record['exact_key_accuracy']:.3f} "
              f"noisy={record['noisy_key_accuracy']:.3f} "
              f"overlap mean={record['key_overlap']['mean_cosine']:.3f} "
              f"p99={record['key_overlap']['p99_cosine']:.3f}", flush=True)

summary = {
    "question": "With real semantic keys, how many associations fit as a function of dimension?",
    "keys": "source token embeddings, PCA to d, unit normalised",
    "write_law": "one neuron per fact, gate/up row = alpha*key, down column = alpha*value, "
                 "forward = down @ (silu(gate@x) * (up@x))",
    "alpha": ALPHA,
    "noise_for_noisy_keys": NOISE,
    "records": records,
    "note": "Real embeddings replace the artificial clusters used earlier (cosine 0.7-0.9 within a cluster). "
            "The overlap numbers here show how severe real semantic overlap actually is.",
}
with OUT.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"artifact {OUT} {time.time() - STARTED:.0f}s", flush=True)
