# 量运行时标度：RMSNorm 在 block6 输入处的 rms(h6)，用来解析地定门槛增益 G。
# pre = G·(emb·w)/rms(h6)；素材词 emb·w = ±1（精确）⇒ |pre| = G/rms(h6)。
# 要 float64 下 silu 精确下溢为 0，需 pre ≤ -800（exp(-800)=0）⇒ G = 800·max_rms。
import sys, json
import numpy as np, torch
sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
d = np.load(r"C:\权重研究\tmp_psi\coref_gate_dirs.npz")
sw, pw, ow, kw, verb = [d[k].tolist() for k in ("sw", "pw", "ow", "kw", "verb")]
material = d["material"].tolist()

# 捕获 block6 的输入 h6（n1 之前），算 rms
cap = {}
blk6 = sk.m.blocks[6]
_orig = blk6.forward
def hook(x, st, **kw_):
    cap["rms"] = x.pow(2).mean(-1).sqrt().detach().cpu().numpy()
    return _orig(x, st, **kw_)
blk6.forward = hook

import random
seqs = []
for i in material:
    seqs.append([i])
random.seed(5)
for _ in range(30):
    seqs.append([random.choice(sw), verb, random.choice(pw)])
words = ow
random.seed(3)
for _ in range(30):
    a, b, c = random.sample(words, 3)
    seqs.append([a, b, c, a])
random.seed(1)
for _ in range(30):
    ws = random.sample(words, 6)
    ids = [w for w in ws]
    seq = []
    for i in range(5):
        seq += [ids[i], ids[i+1]]
    seqs.append(seq + [ids[0]])

rms_all = []
with torch.no_grad():
    for s in seqs:
        sk.forward_h(s)
        rms_all.append(cap["rms"].ravel())
rms_all = np.concatenate(rms_all)
print("rms(h6) over %d token-positions: min %.4f median %.4f max %.4f" % (
    len(rms_all), rms_all.min(), np.median(rms_all), rms_all.max()))
G = int(np.ceil(800 * rms_all.max()))
print("derived G = 800 * max_rms =", G)
print("min |pre| for material = G/max_rms = %.1f (需 >=800)" % (G / rms_all.max()))
json.dump(dict(rms_min=float(rms_all.min()), rms_median=float(np.median(rms_all)),
               rms_max=float(rms_all.max()), G=G),
          open(r"C:\权重研究\tmp_psi\coref_gate_scale.json", "w"))