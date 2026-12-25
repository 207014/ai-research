"""抓偏好的动态轨迹:第33-39层在多个不同输入下的实际残差序列。
这是激活匹配写律的输入(不是静态方向提取);编译与 held-out 验在下一步。"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DUMP = ROOT / "preference_trajectory"
STREAMS, WIDTH = 4, 2048
LAYERS = tuple(range(33, 40))

CONTEXTS = [
    "请解释为什么天空是蓝色的。", "写一段关于春天的短文。", "如何提高工作效率？",
    "介绍一下人工智能的发展历史。", "帮我写一封请假邮件。", "解释一下什么是通货膨胀。",
    "推荐几本适合入门的编程书。", "说明为什么运动对身体有益。", "描述一下你理想中的城市。",
    "讲讲如何学好一门外语。", "分析远程办公的利弊。", "解释量子计算的基本原理。",
    "如果明天下雨，我应该带什么？", "比较火车和飞机出行的优缺点。", "怎样才能保持专注？",
    "解释一下复利的作用。", "写一句鼓励朋友的话。", "说明垃圾分类的意义。",
    "如何看待人工智能对就业的影响？", "介绍一下光合作用的过程。", "给出三个减压的方法。",
    "解释为什么冬天会下雪。", "谈谈阅读的好处。", "如何规划一次旅行？",
]

DUMP.mkdir(parents=True, exist_ok=True)
manifest = DUMP / "manifest.jsonl"
if manifest.exists():
    manifest.unlink()
prompt = "\n".join(CONTEXTS)
args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "2048", "-b", "2048", "-n", "0"]
for layer in LAYERS:
    args += ["--tensor-filter", f"l_last-{layer}$"]
result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(DUMP)),
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
if result.returncode != 0:
    raise RuntimeError(result.stderr[-800:])
rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
trajectories = {}
for layer in LAYERS:
    parts = []
    for row in rows:
        if row["name"] != f"l_last-{layer}":
            continue
        data = np.fromfile(DUMP / row["file"], dtype=np.float32)
        parts.append(data.reshape(tuple(reversed(row["ne"]))).reshape(-1, STREAMS * WIDTH))
    trajectories[str(layer)] = np.concatenate(parts, axis=0)
    print(f"layer {layer}: {trajectories[str(layer)].shape} {time.time() - STARTED:.0f}s", flush=True)

np.savez_compressed(ROOT / "evidence_repair_20261206" / "preference_tail_trajectory.npz", **trajectories)
summary = {
    "question": "Capture the dynamic trajectory of the tail layers across many inputs (input to activation-matched compile).",
    "contexts": len(CONTEXTS),
    "layers": list(LAYERS),
    "positions": int(trajectories[str(LAYERS[0])].shape[0]),
    "note": "This is dynamic capture, not static direction extraction. The compile step fits weights that "
            "reproduce this trajectory and must be verified on held-out inputs.",
}
out = ROOT / "evidence_repair_20261206" / "preference_tail_trajectory.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
