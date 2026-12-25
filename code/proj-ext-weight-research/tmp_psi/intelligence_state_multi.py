"""波次1：状态机多规律共存 + 连续演化。
扩展 intelligence_state_law.py：单规律 → 多规律共存不干涉 + 连续演化。
机制不变（delta律、写读错开一拍、wo恒等读出）。
判据：①多规律共存不干涉 ②连续演化（加新规律旧不毁）③空状态答不出（非词库）④泛化。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.gdn import GDN

OUT = Path(r"C:\权重研究\reverse_35b\intelligence_state_multi.json")
SM = np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz", allow_pickle=False)
IDX = {str(s): i for i, s in enumerate(SM["surfaces"])}
EMB = SM["emb"].astype(np.float32)
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))

cfg = S1
D, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
dev = torch.device("cpu")
torch.manual_seed(0)
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
vec = lambda w: unit(EMB[IDX[w]]) if w in IDX else None

avail = [r for r in CK if r[0] in IDX and r[1] in IDX and r[0] != "X" and r[1] != "Y"]
doms = sorted({r[2] for r in avail})
pairs = []
for d in doms:
    ds = [(r[0], r[1]) for r in avail if r[2] == d]
    pairs.extend(ds[:4])
pairs = pairs[:dk]
N = len(pairs)
print("多规律 N=", N, "pairs:", pairs, flush=True)

K = np.stack([vec(a) for a, _ in pairs])
Vt = np.linalg.svd(K - K.mean(0), full_matrices=False)[2]
basis = np.zeros((dk, D), np.float32)
nb = min(dk, Vt.shape[0]); basis[:nb] = Vt[:nb]
if nb < dk:
    extra = np.linalg.qr(np.random.default_rng(0).standard_normal((D, dk)))[0][:, nb:dk].T
    basis[nb:] = extra[:dk - nb]

GAIN = 30.0

def build(value_source):
    g = GDN(cfg, band=(1e6, 1e9)).to(dev).eval()
    with torch.no_grad():
        for p in g.parameters():
            p.zero_()
        g.onorm.weight.fill_(1.0)
        g.conv.weight.zero_()
        g.conv.weight[:2 * H * dk, 0, -2] = 1.0
        g.conv.weight[2 * H * dk:, 0, -1] = 1.0
        Wq = np.zeros((H * dk, D), np.float32); Wq[:dk] = basis
        Wv = np.zeros((H * dv, D), np.float32); Wv[:dv] = value_source
        g.wq.weight.copy_(torch.tensor(Wq * GAIN))
        g.wk.weight.copy_(torch.tensor(Wq * GAIN))
        g.wv.weight.copy_(torch.tensor(Wv * GAIN))
        g.wb.bias.fill_(20.0)
        g.A_log.fill_(float(np.log(1e-9))); g.dt_bias.fill_(0.5413)
        g.wg.weight.zero_()
        Wo = np.zeros((D, H * dv), np.float32)
        Wo[:dv, :dv] = np.eye(dv, dtype=np.float32)
        g.wo.weight.copy_(torch.tensor(Wo))
    return g

def run(g, words, state=None):
    x = torch.tensor(np.stack([vec(w) for w in words])[None])
    with torch.no_grad():
        o, st = g(x, state)
    return o[0].numpy(), st

cos = lambda u, v: float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))

def wmap_of(ps):
    Ktr = np.stack([vec(a) for a, _ in ps])
    Vtr = np.stack([vec(b) for _, b in ps])
    W = Vtr.T @ np.linalg.pinv(Ktr.T)
    bv = np.zeros((dv, D), np.float32); bv[:dv] = W[:dv]
    return bv

res = {"N": N, "pairs": pairs, "design": "多规律共存：delta律+正交键+写读错开+wo恒等"}

# 判据1：多规律共存——写全部 N 对，每对取回，互不串扰
bv = wmap_of(pairs)
g = build(bv)
_, st = run(g, [a for a, _ in pairs])
retrieve = {}
for a, b in pairs:
    o, _ = run(g, [a], st)
    retrieve[f"{a}->{b}"] = cos(o[-1][:dv], vec(b)[:dv])
res["multi_rule_retrieve"] = retrieve
res["multi_rule_mean_cos"] = float(np.mean(list(retrieve.values())))
res["multi_rule_min_cos"] = float(np.min(list(retrieve.values())))

# 判据2：连续演化——固定权重，状态续写最后一条，验前 N-1 不毁+新能取
if N >= 2:
    train5 = pairs[:-1]
    newp = pairs[-1]
    bv2 = wmap_of(pairs)
    g2 = build(bv2)
    _, st2 = run(g2, [a for a, _ in train5])
    old_before = {f"{a}->{b}": cos(run(g2, [a], st2)[0][-1][:dv], vec(b)[:dv]) for a, b in train5}
    _, st2b = run(g2, [newp[0]], st2)
    old_after = {f"{a}->{b}": cos(run(g2, [a], st2b)[0][-1][:dv], vec(b)[:dv]) for a, b in train5}
    o_new, _ = run(g2, [newp[0]], st2b)
    res["continuous_train"] = train5
    res["continuous_new"] = newp
    res["continuous_old_before_mean"] = float(np.mean(list(old_before.values())))
    res["continuous_old_after_mean"] = float(np.mean(list(old_after.values())))
    res["continuous_new_cos"] = cos(o_new[-1][:dv], vec(newp[1])[:dv])

# 判据3：非词库——空状态答不出
probe = pairs[0][0]
o_empty, _ = run(g, [probe])
o_exp, _ = run(g, [probe], st)
res["empty_out_norm"] = float(np.linalg.norm(o_empty[-1]))
res["exp_out_norm"] = float(np.linalg.norm(o_exp[-1]))
res["same_input_diff_state_cos"] = cos(o_empty[-1], o_exp[-1])

# 判据4：泛化——留出对（Wmap 不含它，线性外推）
if N >= 2:
    held = pairs[-1]
    bv_h = wmap_of(pairs[:-1])
    gh = build(bv_h)
    _, sth = run(gh, [a for a, _ in pairs[:-1]])
    o_h, _ = run(gh, [held[0]], sth)
    res["held_pair"] = held
    res["held_cos"] = cos(o_h[-1][:dv], vec(held[1])[:dv])

for k, v in res.items():
    print(k, ":", v, flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
