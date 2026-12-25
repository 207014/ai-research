"""编入知识第一步：把 35B 真实词嵌入写进 life CORE 的 emb（认字坐标）。
35B 词嵌入 512 维 → CORE d1024：前 512 维写真实嵌入，后 512 维零。
存 emb bin（f32），供 Rust 训练加载（先编再训练）。
"""
import sys, json
from pathlib import Path
import numpy as np

EMB35 = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
print("35B emb", EMB35.shape, flush=True)
D = 1024
V = EMB35.shape[0]
emb = np.zeros((V, D), np.float32)
emb[:, :512] = EMB35[:, :512].astype(np.float32)
# 归一化到 std=d^-0.5 量级（和初始化一致，避免尺度爆）
scale = (D ** -0.5) / max(float(emb[:, :512].std()), 1e-9)
emb[:, :512] *= scale
OUT = Path(r"C:\权重研究\reverse_35b\compiled_emb.bin")
emb.tofile(OUT)
print("saved", OUT, "shape", emb.shape, "std", round(float(emb.std()), 4), flush=True)
