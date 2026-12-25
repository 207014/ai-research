"""偏好方向写律批量生成原型。
验证：把"输入情境→偏好转向方向"编码成关联，用 GDN delta 律写进状态，
批量生成偏好方向、驱动骨架（不同情境→不同输出方向）。
机制同 intelligence_state_multi.py（键→值写状态），值=偏好转向方向（64维正交向量）。
判据：①多条偏好共存取回 ②空状态答不出（非词库）③偏好驱动（不同情境→不同输出）④连续演化。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.gdn import GDN

OUT = Path(r"C:\权重研究\reverse_35b\preference_direction_write.json")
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
keys = []
for d in doms:
    ds = [r[0] for r in avail if r[2] == d]
    keys.extend(ds[:4])
keys = keys[:dk]
N = len(keys)
print("偏好情境键 N=", N, keys, flush=True)

# 转向方向：dv 维正交向量（代表不同偏好方向）
rng = np.random.default_rng(0)
Q = np.linalg.qr(rng.standard_normal((dv, N)))[0]
dirs = Q[:, :N].T  # N 个正交方向，每维 dv
print("转向方向正交性（非对角应≈0）:", float(np.abs(dirs @ dirs.T - np.eye(N)).max()), flush=True)

K = np.stack([vec(a) for a in keys])
Vt = np.linalg.svd(K - K.mean(0), full_matrices=False)[2]
basis = np.zeros((dk, D), np.float32)
nb = min(dk, Vt.shape[0]); basis[:nb] = Vt[:nb]
if nb < dk:
    extra = np.linalg.qr(rng.standard_normal((D, dk)))[0][:, nb:dk].T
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

def wmap_of(ks, ds):
    Ktr = np.stack([vec(a) for a in ks])
    W = ds.T @ np.linalg.pinv(Ktr.T)
    bv = np.zeros((dv, D), np.float32); bv[:dv] = W[:dv]
    return bv

res = {"N": N, "keys": keys, "design": "偏好方向写律：输入情境→转向方向，delta律写状态，wo恒等读出驱动"}

# 判据1+3：写全部偏好，共存取回 + 驱动（不同情境→不同输出）
bv = wmap_of(keys, dirs)
g = build(bv)
_, st = run(g, keys)
retrieve = {}
outs = {}
for i, k in enumerate(keys):
    o, _ = run(g, [k], st)
    out = o[-1][:dv]
    outs[k] = out
    retrieve[k] = cos(out, dirs[i])
res["preference_retrieve"] = retrieve
res["preference_mean_cos"] = float(np.mean(list(retrieve.values())))
res["preference_min_cos"] = float(np.min(list(retrieve.values())))

# 判据3：偏好驱动——不同情境输出方向应彼此分离（cos 低）
vals = list(outs.values())
offdiag = []
for i in range(len(vals)):
    for j in range(i + 1, len(vals)):
        offdiag.append(cos(vals[i], vals[j]))
res["preference_driver_offdiag_max_cos"] = float(max(offdiag))
res["preference_driver_offdiag_mean_cos"] = float(np.mean(offdiag))

# 判据2：非词库——空状态答不出
probe = keys[0]
o_empty, _ = run(g, [probe])
o_exp, _ = run(g, [probe], st)
res["empty_out_norm"] = float(np.linalg.norm(o_empty[-1]))
res["exp_out_norm"] = float(np.linalg.norm(o_exp[-1]))
res["same_input_diff_state_cos"] = cos(o_empty[-1], o_exp[-1])

# 判据4：连续演化——加新偏好，旧不毁+新能取
if N >= 2:
    train = keys[:-1]
    newk = keys[-1]
    newdir = dirs[-1]
    bv2 = wmap_of(keys, dirs)
    g2 = build(bv2)
    _, st2 = run(g2, train)
    old_before = {k: cos(run(g2, [k], st2)[0][-1][:dv], dirs[i]) for i, k in enumerate(train)}
    _, st2b = run(g2, [newk], st2)
    old_after = {k: cos(run(g2, [k], st2b)[0][-1][:dv], dirs[i]) for i, k in enumerate(train)}
    o_new, _ = run(g2, [newk], st2b)
    res["continuous_old_before_mean"] = float(np.mean(list(old_before.values())))
    res["continuous_old_after_mean"] = float(np.mean(list(old_after.values())))
    res["continuous_new_cos"] = cos(o_new[-1][:dv], newdir)

for k, v in res.items():
    print(k, ":", v, flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
