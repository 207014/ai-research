"""因果验证(本地):去掉输出头某方向后,该方向偏好的词概率是否下降。
用已验证到 1e-7 的本地输出头重建,对最终隐状态做投影去除,再算 logits。"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
EV = ROOT / "evidence_repair_20261206"
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DUMP = ROOT / "head_ablation_local"

PROMPTS = [
    "请列出三个优点，用加粗标题。",
    "What are the benefits of exercise? Use bold headings.",
    "解释一下光合作用，分点说明。",
]
head = np.load(WT / "output_weight.npy").astype(np.float64)
directions = np.load(EV / "output_head_directions.npz")["directions"]
structure = json.loads((EV / "output_head_structure.json").read_text(encoding="utf-8"))


def hidden(prompt, index):
    directory = DUMP / f"p{index}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    if manifest.exists():
        manifest.unlink()
    args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "512", "-n", "0",
            "--tensor-filter", "result_norm"]
    result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(directory)),
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-400:])
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    row = next(row for row in rows if row["name"] == "result_norm")
    data = np.fromfile(directory / row["file"], dtype=np.float32).astype(np.float64)
    return data.reshape(tuple(reversed(row["ne"]))).reshape(-1)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


hiddens = [hidden(prompt, index) for index, prompt in enumerate(PROMPTS)]
print(f"captured {len(hiddens)} hidden states {time.time() - STARTED:.0f}s", flush=True)

report = {}
for direction in (0, 1, 8):
    d = directions[:, direction]
    ids = structure["directions"][direction]["top_token_ids"]
    rows = []
    for index, h in enumerate(hiddens):
        full = softmax(head @ h)
        ablated = softmax(head @ (h - (h @ d) * d))
        rows.append({
            "prompt": PROMPTS[index],
            "target_mass_full": float(full[ids].sum()),
            "target_mass_ablated": float(ablated[ids].sum()),
            "drop_ratio": float(1 - ablated[ids].sum() / max(full[ids].sum(), 1e-12)),
            "kl": float(np.sum(full * (np.log(full + 1e-300) - np.log(ablated + 1e-300)))),
        })
    report[str(direction)] = {
        "top_tokens": structure["directions"][direction].get("top_tokens", [])[:6],
        "mean_drop_ratio": float(np.mean([r["drop_ratio"] for r in rows])),
        "mean_kl": float(np.mean([r["kl"] for r in rows])),
        "prompts": rows,
    }
    print(f"direction {direction}: drop={report[str(direction)]['mean_drop_ratio']:.3f} "
          f"kl={report[str(direction)]['mean_kl']:.3f}", flush=True)

summary = {
    "question": "Does removing an output-head direction causally reduce the behaviour it encodes?",
    "method": "Project the direction out of the final hidden state, recompute logits with the locally "
              "validated output head (1e-7), compare probability mass on that direction's top tokens.",
    "directions": report,
    "note": "A large drop on the direction's own tokens with a small overall KL means the direction controls "
            "that specific behaviour rather than degrading the model generally.",
}
out = EV / "head_direction_causal.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
