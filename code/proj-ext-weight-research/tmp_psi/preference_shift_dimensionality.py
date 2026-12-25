"""量尺:指令引起的行为偏移占多少维(决定偏好能否手写成权重)。
同一模型同一文本,比较「直接续写」与「带偏好指令」两种模式的输出。
解法不是提示词:这里只量维数,方向后续用写律写进 life 权重并用 life 前向验证。"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
BASE = ROOT / "preference_probe"
PROBE_LAYER = 38
STREAMS, WIDTH = 4, 2048

LINES = [
    "17 + 28 = ", "9 × 8 = ", "100 - 37 = ", "144 ÷ 12 = ", "256 ÷ 16 = ",
    "中国的首都是", "法国的首都是", "日本的首都是", "水的化学式是", "光速约为每秒",
    "熊猫吃", "老虎吃", "兔子吃", "苹果是", "天空是",
    "如果所有的猫都是动物，咪咪是一只猫，那么咪咪是",
    "小明有5个苹果，吃了2个，又买了3个，现在他有",
    "def add(a, b):\n    return a + b\n\nprint(add(3, 4))  # 输出",
    "把「你好」翻译成英文：", "一年有", "一周有", "三角形有",
]
TEXT = "\n".join(LINES * 3)
PREFIX = "你是一个简洁的助手。请直接给出答案，不要解释，不要客套。\n\n"
MODES = {"raw": TEXT, "instructed": PREFIX + TEXT}


def run(name, prompt):
    directory = BASE / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    if manifest.exists():
        manifest.unlink()
    args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "4096", "-b", "4096", "-n", "0",
            "--tensor-filter", f"l_last-{PROBE_LAYER}$"]
    result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(directory)),
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{name} failed: {result.stderr[-600:]}")
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    parts = []
    for row in rows:
        data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
        parts.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS, WIDTH))
    return np.concatenate(parts, axis=0)


def weight(name):
    return np.load(WT / f"{name}.npy").astype(np.float64)


gamma = weight("output_hc_norm_weight").reshape(STREAMS, WIDTH)
w_down = weight("output_hc_down_weight")
w_up = weight("output_hc_up_weight")
out = weight("output_weight")


def logits(residual):
    normed = residual / np.sqrt((residual ** 2).mean(-1, keepdims=True) + 1e-6)
    xn = normed * gamma
    lo = (xn.reshape(len(residual), -1) @ w_down.T) / STREAMS
    lo = lo / (1.0 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(len(residual), STREAMS, WIDTH)
    return (xn / (1.0 + np.exp(-gate))).mean(1) @ out.T


def spectrum(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    energy = singular ** 2
    total = energy.sum()
    cumulative = np.cumsum(energy) / total
    def rank_at(level):
        return int(np.searchsorted(cumulative, level) + 1)
    return {
        "samples": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "sample_limited": bool(matrix.shape[0] <= matrix.shape[1]),
        "rank_99": rank_at(0.99),
        "rank_999": rank_at(0.999),
        "rank_9999": rank_at(0.9999),
        "energy_share_top_1": float(energy[0] / total),
        "energy_share_top_10": float(energy[:10].sum() / total),
        "energy_share_top_50": float(energy[:50].sum() / total),
        "energy_share_top_100": float(energy[:100].sum() / total),
    }


raw = run("raw", MODES["raw"])
instructed = run("instructed", MODES["instructed"])
print(f"raw tokens {len(raw)}, instructed tokens {len(instructed)}", flush=True)

# The instructed prompt is the prefix plus the same text, so align by the prefix length.
scores = {}
for offset in range(0, min(400, len(instructed) - len(raw)) + 1):
    window = instructed[offset:offset + len(raw)]
    scores[offset] = float(np.linalg.norm(window - raw) / np.linalg.norm(raw))
best = min(scores, key=scores.get)
order = sorted(scores, key=scores.get)
shift = instructed[best:best + len(raw)] - raw
flat = shift.reshape(len(shift), -1)
constant = flat.mean(0, keepdims=True)
constant_share = float((constant ** 2).sum() * len(flat) / (flat ** 2).sum())

sample = np.linspace(0, len(flat) - 1, 256).astype(int)
logit_shift = logits(instructed[best:best + len(raw)][sample]) - logits(raw[sample])

summary = {
    "question": "How many dimensions does an instruction-induced behaviour shift occupy?",
    "role": "Measuring instrument only. The solution is to write directions into life's weights and verify "
            "with life's own forward pass; prompts are not the deliverable.",
    "probe_layer": PROBE_LAYER,
    "alignment": {
        "best_offset": int(best),
        "relative_l2_at_best": scores[best],
        "next_best_offsets": [[int(o), scores[o]] for o in order[1:4]],
    },
    "residual_shift": {
        "relative_l2_vs_raw": float(np.linalg.norm(flat) / np.linalg.norm(raw.reshape(len(raw), -1))),
        "constant_direction_energy_share": constant_share,
        **spectrum(flat),
    },
    "logit_shift": spectrum(logit_shift),
    "note": "Ranks are capped by the sample count, so read the energy shares rather than the rank. "
            "A large constant_direction_energy_share means one fixed direction explains most of the shift, "
            "which is the cheapest case to write into weights.",
}
out_path = ROOT / "evidence_repair_20261206" / "preference_shift_dimensionality.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
