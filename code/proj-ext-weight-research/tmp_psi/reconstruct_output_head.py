"""重建源模型输出头并用旧转储验证:残差->result_norm->logits。
验证通过后,才能用「从最终残差里扣掉某层增量」来测该层对输出的边际贡献。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
# 旧激活转储已移 D（49号§5.3）；先查 C 原路径，缺失回退 D 归档同名目录。
DUMP = ROOT / "activations"
if not (DUMP / "manifest.jsonl").exists():
    DUMP = Path(r"D:\权重研究_dump\old_activations_archive\activations")

rows = [json.loads(line) for line in (DUMP / "manifest.jsonl").open(encoding="utf-8")]


def read(name):
    row = next(row for row in rows if row["name"] == name)
    data = np.fromfile(DUMP / row["file"], dtype=np.float32).astype(np.float64)
    return data.reshape(tuple(reversed(row["ne"])))


def weight(name):
    return np.load(WT / f"{name}.npy").astype(np.float64)


residual = read("l_last-39").reshape(4, 2048)
expected_norm = read("result_norm").reshape(-1)
expected_logits = read("result_output").reshape(-1)

gamma = weight("output_hc_norm_weight")
w_down = weight("output_hc_down_weight")
w_up = weight("output_hc_up_weight")
out = weight("output_weight")
print("shapes", residual.shape, gamma.shape, w_down.shape, w_up.shape, out.shape, flush=True)


def head(residual):
    streams = residual.reshape(4, 2048)
    normed = streams / np.sqrt((streams ** 2).mean(-1, keepdims=True) + 1e-6)
    xn = normed * gamma.reshape(4, 2048)
    lo = (xn.reshape(1, -1) @ w_down.T) / 4.0
    lo = lo / (1.0 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(4, 2048)
    mixed = (xn / (1.0 + np.exp(-gate))).mean(0)
    return mixed, out @ mixed


mixed, logits = head(residual)


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


top_expected = np.argsort(expected_logits)[-5:][::-1]
top_built = np.argsort(logits)[-5:][::-1]
summary = {
    "device": "cpu-lapack (compile math only, no model forward)",
    "result_norm_relative_l2": rel(mixed, expected_norm),
    "result_output_relative_l2": rel(logits, expected_logits),
    "top5_expected": top_expected.tolist(),
    "top5_rebuilt": top_built.tolist(),
    "top1_match": bool(top_expected[0] == top_built[0]),
    "note": "Reconstruction of the source output head from the dumped final residual, checked against the "
            "dumped result_norm and result_output. Only if this matches can per-layer increments be removed "
            "from the final residual to measure their marginal effect on the output.",
}
out_path = ROOT / "evidence_repair_20261206" / "output_head_reconstruction.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
