"""逆向 35B 的推理过程:逐层算 logits,看答案词的排名在哪一层冒出来。
用已验证的输出头对每层残差求 logits(中间层残差格式与末层一致)。"""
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
DUMP = ROOT / "reasoning_probe"
STREAMS, WIDTH = 4, 2048

PROMPTS = {
    "arith_17_28": "17 + 28 = ",
    "arith_9_8": "9 × 8 = ",
    "logic_cat": "如果所有的猫都是动物，咪咪是一只猫，那么咪咪是",
    "capital": "中国的首都是",
}


def run(name, prompt):
    directory = DUMP / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    if manifest.exists():
        manifest.unlink()
    args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "512", "-n", "0",
            "--tensor-filter", "result_output"]
    for layer in range(40):
        args += ["--tensor-filter", f"l_last-{layer}$"]
    result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(directory)),
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{name} failed: {result.stderr[-600:]}")
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]

    def read(name):
        row = next(row for row in rows if row["name"] == name)
        data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
        return data.reshape(tuple(reversed(row["ne"])))

    final_logits = read("result_output").reshape(-1)
    residuals = {}
    for layer in range(40):
        try:
            residuals[layer] = read(f"l_last-{layer}").reshape(-1, STREAMS, WIDTH)[-1]
        except StopIteration:
            continue
    return final_logits, residuals


def weight(name):
    return np.load(WT / f"{name}.npy").astype(np.float64)


gamma = weight("output_hc_norm_weight").reshape(STREAMS, WIDTH)
w_down = weight("output_hc_down_weight")
w_up = weight("output_hc_up_weight")
out = weight("output_weight")


def logits(residual):
    normed = residual / np.sqrt((residual ** 2).mean(-1, keepdims=True) + 1e-6)
    xn = normed * gamma
    lo = (xn.reshape(1, -1) @ w_down.T) / STREAMS
    lo = lo / (1.0 + np.exp(-lo))
    gate = (lo @ w_up.T).reshape(STREAMS, WIDTH)
    return out @ (xn / (1.0 + np.exp(-gate))).mean(0)


report = {}
for name, prompt in PROMPTS.items():
    final_logits, residuals = run(name, prompt)
    answer = int(np.argmax(final_logits))
    trajectory = []
    for layer in sorted(residuals):
        scores = logits(residuals[layer])
        rank = int((scores > scores[answer]).sum()) + 1
        trajectory.append({"layer": layer, "answer_rank": rank,
                           "answer_logit": float(scores[answer]),
                           "top1_is_answer": bool(int(np.argmax(scores)) == answer)})
    first_top1 = next((row["layer"] for row in trajectory if row["top1_is_answer"]), None)
    report[name] = {"prompt": prompt, "answer_token": answer,
                    "first_layer_where_answer_is_top1": first_top1,
                    "trajectory": trajectory}
    print(f"{name}: answer={answer} first_top1_layer={first_top1} "
          f"rank_at_L0={trajectory[0]['answer_rank']} rank_at_L20={trajectory[20]['answer_rank']} "
          f"rank_at_L39={trajectory[-1]['answer_rank']}", flush=True)

summary = {
    "question": "At which layer does the answer to a reasoning prompt emerge?",
    "method": "Per-layer logits computed from each layer's residual with the validated output head; "
              "the answer token is the model's own argmax at the final position.",
    "prompts": report,
    "note": "Intermediate residuals are not the final residual, so these logits are a probe of where the "
            "answer is assembled, not the model's own intermediate predictions.",
}
out_path = ROOT / "evidence_repair_20261206" / "reasoning_answer_emergence.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
