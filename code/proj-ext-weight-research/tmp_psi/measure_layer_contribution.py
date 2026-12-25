"""测每层对最终输出的边际贡献(一阶):从基准残差扣掉该层增量后重算logits。
用法: python measure_layer_contribution.py [dump目录] [基准层]
默认用 activations_layers_all 与基准层39;旧转储末层被裁剪,可传 38 作基准。
一阶测量,不含跳过该层后后续层重算的二阶效应。"""
import json
import sys
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
DUMP = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "activations_layers_all")
if not (DUMP / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    DUMP = Path(r"D:\权重研究_dump\old_activations_archive") / DUMP.name
BASELINE = int(sys.argv[2]) if len(sys.argv) > 2 else 39
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 1
STREAMS, WIDTH = 4, 2048

rows = [json.loads(line) for line in (DUMP / "manifest.jsonl").open(encoding="utf-8")]


def records(layer):
    parts = []
    for row in rows:
        if row["name"] != f"l_last-{layer}":
            continue
        data = np.fromfile(DUMP / row["file"], dtype=np.float32).astype(np.float64)
        parts.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS, WIDTH))
    if not parts:
        raise ValueError(f"missing l_last-{layer}")
    return parts


def weight(name):
    return np.load(WT / f"{name}.npy").astype(np.float64)


gamma = weight("output_hc_norm_weight").reshape(STREAMS, WIDTH)
w_down = weight("output_hc_down_weight")
w_up = weight("output_hc_up_weight")
out = weight("output_weight")


def mixed(residual):
    normed = residual / np.sqrt((residual ** 2).mean(-1, keepdims=True) + 1e-6)
    xn = normed * gamma
    lo = (xn.reshape(1, -1) @ w_down.T) / STREAMS
    lo = lo / (1.0 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(STREAMS, WIDTH)
    return (xn / (1.0 + np.exp(-gate))).mean(0)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


all_layers = {layer: records(layer) for layer in range(BASELINE + 1)}
results, positions, skipped = [], 0, 0
for index, base_record in enumerate(all_layers[BASELINE]):
    reference = all_layers[0][index]
    if len(base_record) == 0 or len(reference) == 0:
        skipped += 1
        continue
    # The baseline layer may be cropped to its last token; other layers are not.
    if len(base_record) == len(reference):
        pairs = [(pos, pos) for pos in range(len(reference))]
    else:
        pairs = [(len(reference) - 1, len(base_record) - 1)]
    for ref_pos, base_pos in pairs[::STRIDE]:
        final = base_record[base_pos]
        base = out @ mixed(final)
        base_top = int(np.argmax(base))
        base_p = softmax(base)

        def at(layer):
            record = all_layers[layer][index]
            if len(record) == len(reference):
                return record[ref_pos]
            if layer != BASELINE:
                raise ValueError(f"layer {layer} is cropped but is not the baseline layer")
            return record[base_pos]

        batch = [(layer, final - (at(layer) - at(layer - 1))) for layer in range(1, BASELINE + 1)]
        for start in range(0, len(batch), 32):
            chunk = batch[start:start + 32]
            stacked = np.stack([mixed(residual) for _, residual in chunk])
            scores = stacked @ out.T
            for (layer, _), row in zip(chunk, scores):
                p = softmax(row)
                results.append({
                    "layer": layer,
                    "kl": float(np.sum(base_p * (np.log(base_p + 1e-300) - np.log(p + 1e-300)))),
                    "logits_relative_l2": float(np.linalg.norm(row - base) / np.linalg.norm(base)),
                    "flipped": bool(int(np.argmax(row)) != base_top),
                })
        positions += 1

per_layer = {}
for layer in range(1, BASELINE + 1):
    picks = [row for row in results if row["layer"] == layer]
    per_layer[layer] = {
        "mean_kl": float(np.mean([row["kl"] for row in picks])),
        "max_kl": float(np.max([row["kl"] for row in picks])),
        "mean_logits_relative_l2": float(np.mean([row["logits_relative_l2"] for row in picks])),
        "top1_flips": int(sum(row["flipped"] for row in picks)),
        "samples": len(picks),
    }

order = sorted(per_layer, key=lambda layer: per_layer[layer]["mean_kl"])
summary = {
    "question": "Which source layers contribute least to the output, and are therefore candidates to skip?",
    "dump": DUMP.name,
    "baseline_layer": BASELINE,
    "position_stride": STRIDE,
    "positions": positions,
    "skipped_empty_records": skipped,
    "method": "First-order: remove layer L's increment from the baseline residual and recompute logits. "
              "Excludes second-order effects of later layers recomputing on a changed residual.",
    "layers_ranked_least_impact_first": order,
    "per_layer": {str(layer): per_layer[layer] for layer in order},
    "note": "Candidates only. When the baseline is not the final layer, the baseline logits are not the model's "
            "true logits; relative comparison between layers still holds.",
}
out_path = ROOT / "evidence_repair_20261206" / f"layer_marginal_contribution_{DUMP.name}_L{BASELINE}.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"dump={DUMP.name} baseline=L{BASELINE} positions={positions}", flush=True)
print("least impact:", [(layer, round(per_layer[layer]["mean_kl"], 4)) for layer in order[:8]], flush=True)
print("most impact:", [(layer, round(per_layer[layer]["mean_kl"], 4)) for layer in order[-8:]], flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
