"""在 life 自己的模块代码里复测写律容量:life 的 FFN + RMSNorm,GPU 前向。
与 numpy 版 contextual_key_capacity_curve.py 在 d=512 的结果对照,验证结论能否迁移到 life 代码。
同时检查 DirectML 三维批量 matmul 是否与二维一致(life 块内走三维)。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"D:\研究\life")
from life.model.model import FFN

STARTED = time.time()
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")
ROOT = Path(r"C:\权重研究\reverse_35b")
DUMP = ROOT / "activations_layers_all"
if not (DUMP / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    DUMP = Path(r"D:\权重研究_dump\old_activations_archive\activations_layers_all")
PROBE_LAYER, STREAMS, WIDTH = 38, 4, 2048
D, H, ALPHA, NOISE, TEST_KEYS = 512, 1536, 5.0, 0.15, 256

rows = [json.loads(line) for line in (DUMP / "manifest.jsonl").open(encoding="utf-8")]
parts = []
for row in rows:
    if row["name"] != f"l_last-{PROBE_LAYER}":
        continue
    data = np.fromfile(DUMP / row["file"], dtype=np.float32).astype(np.float64)
    parts.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS * WIDTH))
states = np.concatenate(parts, axis=0)
pool = states - states.mean(0)
_, _, vt = np.linalg.svd(pool, full_matrices=False)
basis = vt[:D]

rng = np.random.RandomState(0)


def unit(matrix):
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)


def gpu(array):
    return torch.tensor(np.array(array, copy=True), dtype=torch.float32, device=DEVICE)


norm = torch.nn.RMSNorm(D).to(DEVICE)
norm.weight.data.fill_(1.0)
ffn = FFN(D, H).to(DEVICE).eval()


def retrieve(keys, values, queries, expected):
    with torch.no_grad():
        out = ffn(norm(gpu(queries)))
    out = unit(out.cpu().numpy().astype(np.float64))
    return float((np.argmax(out @ values.T, axis=1) == expected).mean())


records = []
for count in (256, 512, 1024, 1536):
    keys = unit(pool[:count] @ basis.T)
    values = unit(rng.randn(count, D))
    gate = np.zeros((H, D))
    up = np.zeros((H, D))
    down = np.zeros((D, H))
    gate[:count] = ALPHA * keys
    up[:count] = ALPHA * keys
    down[:, :count] = ALPHA * values.T
    ffn.w1.weight.data = gpu(gate)
    ffn.w2.weight.data = gpu(up)
    ffn.w3.weight.data = gpu(down)
    pick = rng.choice(count, min(TEST_KEYS, count), replace=False)
    record = {"N": count, "exact_key_accuracy": retrieve(keys, values, keys[pick], pick),
              "noisy_key_accuracy": retrieve(keys, values, unit(keys[pick] + rng.randn(len(pick), D) * NOISE), pick)}
    records.append(record)
    print(f"life FFN d={D} N={count} exact={record['exact_key_accuracy']:.3f} "
          f"noisy={record['noisy_key_accuracy']:.3f}", flush=True)

# life blocks feed the FFN with [B,T,D]; check that the 3D path agrees with the 2D path here.
probe = gpu(unit(pool[:64] @ basis.T))
with torch.no_grad():
    flat = ffn(norm(probe))
    batched = ffn(norm(probe)[None])[0]
shape_gap = float((flat - batched).abs().max().item())

summary = {
    "question": "Does the write-law capacity result hold inside life's own FFN module on the GPU?",
    "device": str(DEVICE),
    "module": "life.model.model.FFN(d=512, h=1536) preceded by RMSNorm, weights set by the write law",
    "keys": f"source residual states at layer {PROBE_LAYER}, PCA to {D}",
    "records": records,
    "numpy_reference_d512": "exact 0.977-0.996, noisy 0.879-0.957 (contextual_key_capacity_curve.json)",
    "ffn_3d_vs_2d_max_abs_gap": shape_gap,
    "note": "If 3d_vs_2d gap is not ~0, life's block path (which passes [B,T,D]) would not reproduce this "
            "result on DirectML and the 2D measurement above would not transfer to life blocks.",
}
out = ROOT / "evidence_repair_20261206" / "life_ffn_write_capacity.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
