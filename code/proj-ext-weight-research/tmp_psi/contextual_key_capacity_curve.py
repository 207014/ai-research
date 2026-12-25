"""上下文键容量:用源模型真实文本里的残差状态当键(不是静态词向量),测写律能否装下。
同一写律、同一判据,与 real_key_capacity_curve.py 的静态词向量结果对照。
重点看真实上下文键的重叠分布,以及是否出现干涉。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
DUMP = ROOT / "activations_layers_all"
if not (DUMP / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    DUMP = Path(r"D:\权重研究_dump\old_activations_archive\activations_layers_all")
PROBE_LAYER = 38
STREAMS, WIDTH = 4, 2048
ALPHA, NOISE, TEST_KEYS, STRIDE = 5.0, 0.15, 256, 1

rows = [json.loads(line) for line in (DUMP / "manifest.jsonl").open(encoding="utf-8")]
parts = []
for row in rows:
    if row["name"] != f"l_last-{PROBE_LAYER}":
        continue
    data = np.fromfile(DUMP / row["file"], dtype=np.float32).astype(np.float64)
    parts.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS * WIDTH))
states = np.concatenate(parts, axis=0)[::STRIDE]
print(f"contextual keys {states.shape}", flush=True)

rng = np.random.RandomState(0)
pool = states - states.mean(0)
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
        return float((np.argmax(out @ values.T, axis=1) == expected).mean())

    pick = rng.choice(count, min(TEST_KEYS, count), replace=False)
    return {"d": d, "N": count, "exact_key_accuracy": retrieve(keys[pick], pick),
            "noisy_key_accuracy": retrieve(unit(keys[pick] + rng.randn(len(pick), d) * NOISE), pick),
            "key_overlap": overlap(keys[:min(count, 512)])}


records = []
for d in (256, 512, 1024, 2048):
    for factor in (0.5, 1.0, 2.0, 3.0):
        count = min(int(d * factor), len(pool))
        if count < 8:
            continue
        record = trial(d, count)
        records.append(record)
        print(f"d={d} N={count} exact={record['exact_key_accuracy']:.3f} "
              f"noisy={record['noisy_key_accuracy']:.3f} "
              f"overlap p99={record['key_overlap']['p99_cosine']:.3f} "
              f"nn={record['key_overlap']['mean_nearest_neighbour_cosine']:.3f}", flush=True)

summary = {
    "question": "Do contextual keys cluster more tightly than static embeddings, and does that break the write law?",
    "keys": f"source residual states at layer {PROBE_LAYER} on real text, every {STRIDE}th position, PCA to d",
    "write_law": "one neuron per fact, gate/up row = alpha*key, down column = alpha*value, "
                 "forward = down @ (silu(gate@x) * (up@x))",
    "alpha": ALPHA,
    "noise_for_noisy_keys": NOISE,
    "records": records,
    "comparison": "static token embeddings gave p99 cosine 0.07-0.18 and 1.000 exact accuracy up to N=3d",
    "note": "Noisy-key accuracy above chance is the evidence that this is a continuous function, not a lookup table.",
}
out = ROOT / "evidence_repair_20261206" / "contextual_key_capacity_curve.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
