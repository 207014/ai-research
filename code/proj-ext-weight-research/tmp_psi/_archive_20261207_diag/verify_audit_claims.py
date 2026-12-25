# 主线独立复核 C（量具审计）的关键指控，不采信转述。
# 读法沿用 preference_shift_dimensionality.py:50-52（reversed(ne) → [T,4,2048]）。
# 只读已有 dump，不跑模型、不新采集。
import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究\reverse_35b\preference_probe")
STREAMS, WIDTH = 4, 2048
OFFSET = 17  # C 报告的前缀 token 数，下面用能量最小偏移独立复核

def load(mode):
    d = ROOT / mode
    rows = [json.loads(l) for l in (d / "manifest.jsonl").open(encoding="utf-8")]
    parts = []
    for r in rows:
        a = np.fromfile(d / r["file"], dtype=np.float32).astype(np.float64)
        parts.append(a.reshape(tuple(reversed(r["ne"]))).reshape(-1, STREAMS, WIDTH))
    return np.concatenate(parts, 0)

raw, ins = load("raw"), load("instructed")
print("shapes", raw.shape, ins.shape)

# 1) 对齐是否唯一最小
scores = {o: float(np.linalg.norm(ins[o:o+len(raw)] - raw) / np.linalg.norm(raw))
          for o in range(0, len(ins) - len(raw) + 1)}
best = min(scores, key=scores.get)
order = sorted(scores, key=scores.get)[:3]
print("best_offset", best, "rel", round(scores[best], 6), "next", [(o, round(scores[o], 4)) for o in order[1:]])

shift = ins[best:best+len(raw)] - raw
flat = shift.reshape(len(shift), -1)

def spec(m):
    e = np.linalg.svd(m, compute_uv=False) ** 2
    c = np.cumsum(e) / e.sum()
    return dict(n=len(m), rank99=int(np.searchsorted(c, .99) + 1),
                top1=round(float(e[0]/e.sum()), 4),
                top10=round(float(e[:10].sum()/e.sum()), 4),
                top100=round(float(e[:100].sum()/e.sum()), 4))

print("ALL 470 (含3遍):", spec(flat))

# 2) 三遍切分：470 = 157+157+156（C 报告）
n1 = 157
reps = [flat[:n1], flat[n1:2*n1], flat[2*n1:]]
print("rep lens", [len(r) for r in reps])
m = min(len(r) for r in reps)
R = np.stack([r[:m] for r in reps])            # [3, m, 8192]

def medcos(a, b):
    num = (a*b).sum(-1)
    den = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    return float(np.median(num/np.maximum(den, 1e-30)))

print("跨遍同位置 偏移余弦中位: 0-1", round(medcos(R[0], R[1]), 4),
      "0-2", round(medcos(R[0], R[2]), 4), "1-2", round(medcos(R[1], R[2]), 4))
rawflat = raw.reshape(len(raw), -1)
rawR = np.stack([r[:m] for r in (rawflat[:n1], rawflat[n1:2*n1], rawflat[2*n1:])])
print("对照 原始残差跨遍余弦中位 0-1:", round(medcos(rawR[0], rawR[1]), 4))

# 3) 遍间偏差占总偏移能量份额
mean = R.mean(0)
between = ((R - mean)**2).sum()
total = (R**2).sum()
print("遍间偏差能量份额:", round(float(between/total), 4))

# 4) 按句/遍平均后的谱（句一致成分）
print("按遍平均后:", spec(mean))
print("只取第一遍:", spec(R[0]))

# 5) 逐流缩放占偏移能量份额（C 报 12.7%）
rn = np.linalg.norm(raw.reshape(len(raw), -1), axis=-1)
sn = np.linalg.norm(ins[best:best+len(raw)].reshape(len(raw), -1), axis=-1)
ratio = sn/np.maximum(rn, 1e-30)
scale_only = (ratio - 1.0)[:, None] * raw.reshape(len(raw), -1)
print("纯逐流缩放能量份额:", round(float((scale_only**2).sum()/(flat**2).sum()), 4),
      "范数比 mean", round(float(ratio.mean()), 4),
      "p5/p95", [round(float(np.percentile(ratio, q)), 3) for q in (5, 95)])

out = dict(best_offset=int(best), rel_l2=scores[best], all=spec(flat),
           mean_over_reps=spec(mean), first_rep=spec(R[0]),
           between_rep_energy_share=float(between/total),
           cross_rep_shift_cos_median=[medcos(R[0], R[1]), medcos(R[0], R[2]), medcos(R[1], R[2])],
           raw_cross_rep_cos_median=medcos(rawR[0], rawR[1]),
           pure_scaling_energy_share=float((scale_only**2).sum()/(flat**2).sum()))
p = Path(r"C:\权重研究\reverse_35b\verify_audit_claims.json")
with p.open("x", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", p)