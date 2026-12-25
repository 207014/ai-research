"""层消融:跳过若干层重跑源模型,量最终残差与输出变化。
开关:环境变量 LLAMA_SKIP_LAYERS(我们自己的 llama.cpp 构建,默认关)。"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
BASE = ROOT / "ablation"
if not BASE.exists():  # 旧转储已移D(49号§5.3)；重跑会新建C目录(独立目录纪律另核)
    BASE = Path(r"D:\权重研究_dump\old_activations_archive\ablation")
PROBE_LAYER = 38          # uncropped, so every position is comparable
STREAMS, WIDTH = 4, 2048

SOURCES = [
    (Path(r"C:\权重研究\psi_lang_principles.md"), 2500),
    (Path(r"C:\aimodels\llama.cpp\src\models\qwen4exp.cpp"), 1500),
    (Path(r"C:\权重研究\35b_general_language_analysis.md"), 1200),
]
PROMPT = "\n\n".join(path.read_text(encoding="utf-8", errors="replace")[:limit] for path, limit in SOURCES)

CONFIGS = {
    "baseline": "",
    "skip_6": "6",
    "skip_6_17": ",".join(str(layer) for layer in range(6, 18)),
    "skip_1_30": ",".join(str(layer) for layer in range(1, 31)),
}


def run(name, skip):
    directory = BASE / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    if manifest.exists():
        manifest.unlink()
    args = [str(EXE), "-m", str(MODEL), "-p", PROMPT, "-ngl", "99", "-c", "4096", "-b", "4096", "-n", "0",
            "--tensor-filter", f"l_last-{PROBE_LAYER}$"]
    env = dict(os.environ, LLAMA_DUMP_DIR=str(directory))
    if skip:
        env["LLAMA_SKIP_LAYERS"] = skip
    else:
        env.pop("LLAMA_SKIP_LAYERS", None)
    result = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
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


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


base_residual = run("baseline", "")
base_logits = logits(base_residual)
base_p = softmax(base_logits)
base_top = np.argmax(base_logits, axis=1)
summary = {
    "question": "How much does the source output change when layers are skipped entirely?",
    "probe_layer": PROBE_LAYER,
    "positions": int(len(base_residual)),
    "note": "Skipped layers are dropped completely (no mixer, no FFN, no state update) via LLAMA_SKIP_LAYERS "
            "in our own llama.cpp build. Logits are computed from the probed residual with the validated "
            "output head, so they are not the model's own logits but are comparable across configurations.",
    "configs": {},
}
for name, skip in CONFIGS.items():
    if name == "baseline":
        continue
    residual = run(name, skip)
    if len(residual) != len(base_residual):
        summary["configs"][name] = {"error": f"position count {len(residual)} != {len(base_residual)}"}
        continue
    scores = logits(residual)
    p = softmax(scores)
    kl = np.sum(base_p * (np.log(base_p + 1e-300) - np.log(p + 1e-300)), axis=1)
    summary["configs"][name] = {
        "skipped_layers": skip.count(",") + 1,
        "residual_relative_l2": float(np.linalg.norm(residual - base_residual) / np.linalg.norm(base_residual)),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "top1_agreement": float((np.argmax(scores, axis=1) == base_top).mean()),
    }

out_path = ROOT / "evidence_repair_20261206" / "layer_skip_ablation.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
