"""偏好驱动骨架完整任务原型（整体运作版）。
核心：事实与偏好是同一个整体状态的两个方面，不是两个模块拼接。
整体键空间，事实键/偏好键用不同正交方向；状态 S 整体累积；读出时整体协调涌现。
验证：同一事实，不同偏好→不同输出（偏好在整体里驱动），事实取回正确，非词库。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.gdn import GDN

OUT = Path(r"C:\权重研究\reverse_35b\preference_drive_skeleton.json")
SM = np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz", allow_pickle=False)
IDX = {str(s): i for i, s in enumerate(SM["surfaces"])}
EMB = SM["emb"].astype(np.float32)

cfg = S1
D, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
dev = torch.device("cpu")
torch.manual_seed(0)
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
vec = lambda w: unit(EMB[IDX[w]]) if w in IDX else None

facts = [("中国", "北京"), ("法国", "巴黎")]
rng = np.random.default_rng(0)

# 整体键空间 dk=64：事实键方向 + 偏好键方向，都用正交方向，不割裂两路
fact_keys = np.stack([vec(a) for a, _ in facts])      # (2, D)
fact_vals = np.stack([vec(b) for _, b in facts])      # (2, D)

# 整体键基：前 2 个方向给事实键，后 2 个方向给偏好键（都在 dk 维键空间里）
Kall = np.vstack([fact_keys, rng.standard_normal((2, D))])
Vt = np.linalg.svd(Kall - Kall.mean(0), full_matrices=False)[2]
basis = np.zeros((dk, D), np.float32)
nb = min(dk, Vt.shape[0]); basis[:nb] = Vt[:nb]
if nb < dk:
    ex = np.linalg.qr(rng.standard_normal((D, dk)))[0][:, nb:dk].T
    basis[nb:] = ex[:dk - nb]

# 偏好键方向：键空间里与事实键正交的方向（用 basis 的后两行）
pref_key_dirs = basis[2:4]   # (2, D)，偏好键方向
# 偏好输入向量：偏好键方向本身（激活对应偏好键）
pref_vecs = pref_key_dirs.copy()   # (2, D)
# 偏好转向值（dv 维正交）
Qp = np.linalg.qr(rng.standard_normal((dv, 2)))[0]
pref_dirs = Qp[:, :2].T   # (2, dv)

# 事实值投影到 dv 维（用 basis 的前两行）
fact_val_proj = fact_vals @ basis[:2].T   # (2, dv)

GAIN = 30.0

def build():
    g = GDN(cfg, band=(1e6, 1e9)).to(dev).eval()
    with torch.no_grad():
        for p in g.parameters():
            p.zero_()
        g.onorm.weight.fill_(1.0)
        g.conv.weight.zero_()
        g.conv.weight[:2 * H * dk, 0, -2] = 1.0
        g.conv.weight[2 * H * dk:, 0, -1] = 1.0
        # wq/wk：整体键基，事实键和偏好键都在这个整体映射里
        Wq = np.zeros((H * dk, D), np.float32); Wq[:dk] = basis
        # wv：整体值映射，前两行事实值，后两行偏好转向（整体矩阵，不割裂）
        Wv = np.zeros((H * dv, D), np.float32)
        Wf = fact_val_proj.T @ np.linalg.pinv(fact_keys.T)   # (dv, D) 事实映射
        Wp = pref_dirs.T @ np.linalg.pinv(pref_vecs.T)       # (dv, D) 偏好映射
        Wv[:2] = Wf[:2]
        Wv[2:4] = Wp[:2] * 2.0   # 偏好转向放大，提升驱动分离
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
    x = torch.tensor(np.stack(words)[None])
    with torch.no_grad():
        o, st = g(x, state)
    return o[0].numpy(), st

cos = lambda u, v: float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))

g = build()
res = {"design": "整体运作：事实键+偏好键在整体键空间，状态整体累积，读出整体协调涌现",
       "facts": facts, "pref_dirs_orthogonal": float(np.abs(pref_dirs @ pref_dirs.T - np.eye(2)).max())}

# 写阶段：整体写事实（状态存事实）；偏好经 wv 在读出时映射（减少错位干扰）
_, st = run(g, [fact_keys[0], fact_keys[1]])

# 判据1：读出——整体输入（事实+偏好），整体读出，输出=事实+偏好转向
combos = [(fact_keys[i], pref_vecs[j]) for i in range(len(facts)) for j in range(2)]
reads = {}
for idx, (fa, pv) in enumerate(combos):
    i, j = idx // 2, idx % 2
    combo = fa + pv
    o, _ = run(g, [combo], st)
    out = o[-1][:dv]
    reads[f"{facts[i][0]}+{'简洁' if j==0 else '详细'}"] = {
        "fact_cos": cos(out[:2], fact_val_proj[i][:2]),
        "pref_cos": cos(out[2:4], pref_dirs[j][:2]),
        "out": out.tolist(),
    }
res["reads"] = reads

# 判据2：偏好驱动——同一事实，不同偏好→不同输出（整体里偏好驱动）
same_fact_diff_pref = []
for i in range(2):
    o1 = np.array(reads[f"{facts[i][0]}+简洁"]["out"])
    o2 = np.array(reads[f"{facts[i][0]}+详细"]["out"])
    same_fact_diff_pref.append(cos(o1, o2))
res["same_fact_diff_pref_cos"] = same_fact_diff_pref

# 判据3：非词库——空状态答不出
probe = facts[0][0]
probe_combo = vec(probe) + pref_vecs[0]
o_empty, _ = run(g, [probe_combo])
o_exp, _ = run(g, [probe_combo], st)
res["empty_out_norm"] = float(np.linalg.norm(o_empty[-1]))
res["exp_out_norm"] = float(np.linalg.norm(o_exp[-1]))
res["same_input_diff_state_cos"] = cos(o_empty[-1], o_exp[-1])

for k, v in res.items():
    print(k, ":", v, flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
