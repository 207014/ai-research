"""编入知识：把 contextual_knowledge 关联（35B emb 坐标）用写律编进 CORE MLP。
正负拆分：up=[I;-I] (d->2d), down=[W;-W] (2d->d)，relu 后恢复线性 W。
W = V·K⁺（联合伪逆，35B emb 512 维），扩到 d=1024（前512=W，后512零）。
存 MLP bin（up/down f32），供 Rust 加载（先编再训练）。
"""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\研究\life")
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
# surface map 索引 + emb（与 intelligence_state_law 同源）
SM = np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz", allow_pickle=False)
IDX = {str(s): i for i, s in enumerate(SM["surfaces"])}
EMB = SM["emb"].astype(np.float64)
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)

pairs = [(r[0], r[1]) for r in CK if r[0] in IDX and r[1] in IDX and r[0] != "X" and r[1] != "Y"]
K = np.stack([unit(EMB[IDX[a]]) for a, _ in pairs])
V = np.stack([unit(EMB[IDX[b]]) for _, b in pairs])
W512 = V.T @ np.linalg.pinv(K.T)   # (512,512)
print("pairs", len(pairs), "W512", W512.shape, flush=True)

D = 1024
W = np.zeros((D, D), np.float64)
W[:512, :512] = W512
# 正负拆分
I = np.eye(D)
up = np.concatenate([I, -I], axis=1).astype(np.float32)     # (D, 2D)
down = np.concatenate([W.T, -W.T], axis=0).astype(np.float32)   # (2D, D)
OUT = Path(r"C:\权重研究\reverse_35b\compiled_mlp.bin")
np.concatenate([up.ravel(), down.ravel()]).tofile(OUT)
print("saved", OUT, "up", up.shape, "down", down.shape, flush=True)
# 验证线性恢复：down @ relu(up @ x) == W @ x
x = np.random.default_rng(0).standard_normal(D)
rec = np.maximum(x @ up, 0) @ down
print("linear recover err", float(np.linalg.norm(rec - W @ x) / max(np.linalg.norm(W @ x), 1e-9)), flush=True)
