# 验负责人论点：同输入不同结果 = 状态依赖（智能机制），不是测量噪声。
# 只读已有 preference_probe dump。若偏移差异随「状态差异」同步变化，则支持状态依赖解释。
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究\reverse_35b\preference_probe")

def load(mode):
    d = ROOT / mode
    parts = []
    for l in (d / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        a = np.fromfile(d / r["file"], dtype=np.float32).astype(np.float64)
        parts.append(a.reshape(tuple(reversed(r["ne"]))).reshape(-1, 4, 2048))
    return np.concatenate(parts, 0)

raw = load("raw")
ins = load("instructed")[17:17 + len(raw)]
shift = ins - raw
n1, m = 157, 156   # 三遍 157/157/156，取前 156 对齐

R = [raw.reshape(len(raw), -1)[i*n1:i*n1+m] for i in range(3)]
D = [shift.reshape(len(shift), -1)[i*n1:i*n1+m] for i in range(3)]

def cos(a, b):
    return (a*b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1), 1e-30)

rows = []
for i, j in ((0, 1), (0, 2), (1, 2)):
    state_cos = cos(R[i], R[j])          # 同句同位置，两遍之间「状态」相似度
    shift_cos = cos(D[i], D[j])          # 两遍之间「偏移」相似度
    # 状态差 vs 偏移差（相对各自范数）
    ds = np.linalg.norm(R[i]-R[j], axis=-1) / np.linalg.norm(R[i], axis=-1)
    dd = np.linalg.norm(D[i]-D[j], axis=-1) / np.maximum(np.linalg.norm(D[i], axis=-1), 1e-30)
    r = float(np.corrcoef(ds, dd)[0, 1])
    rows.append(dict(pair=f"{i}-{j}",
                     state_cos_median=float(np.median(state_cos)),
                     shift_cos_median=float(np.median(shift_cos)),
                     corr_state_diff_vs_shift_diff=r,
                     state_rel_diff_median=float(np.median(ds)),
                     shift_rel_diff_median=float(np.median(dd))))
    print(rows[-1])

# 关键对照：同一遍内部、相邻位置（状态连续演化）的偏移相似度
adj = cos(D[0][:-1], D[0][1:])
print("同一遍相邻位置 偏移余弦中位:", round(float(np.median(adj)), 4))

# 同句同位置在 raw 里就已不同 → 差异不是 instructed 独有
print("raw 自身跨遍余弦中位 0-1:", round(float(np.median(cos(R[0], R[1]))), 4))

out = dict(claim="同输入不同输出=状态依赖；偏移差异应随状态差异同步",
           pairs=rows,
           adjacent_shift_cos_median=float(np.median(adj)),
           note="prefill 确定性，无采样随机；三遍前缀历史不同→状态不同")
p = Path(r"C:\权重研究\reverse_35b\verify_state_dependence.json")
with p.open("x", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", p)