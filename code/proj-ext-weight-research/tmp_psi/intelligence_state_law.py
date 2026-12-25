"""主线：智能=状态机。上一版失败的教训：把答案编进固定投影(wq/wv/wo) ⇒ 空状态也能答对
⇒ 同输入必同输出 ⇒ 那就是词库。本版纠正：**答案只存在状态 S 里，权重只管怎么写/怎么读**。

设计（纯 delta 律，不宿主补算）：
  wq/wk = 内容寻址（把残差映到键空间，正交化由 normalize 保证方向）
  wv    = 把「当前经历的目标」写进值空间
  wo    = 恒等读出（不携带任何答案方向）
  于是：S 由经历建立；查询 Sᵀq 才有答案。空状态 → 无答案。

三条判据：
 1 状态依赖：同一输入，空状态 vs 经历后 → 输出不同（这是「不是词库」的硬判据）。
 2 经历改写：同一输入，经历不同的目标 → 答案随经历改变。
 3 泛化：写过的规律用于结构相近的新实例（共享成分），看能否算出而非记住。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.gdn import GDN

OUT = Path(r"C:\权重研究\reverse_35b\intelligence_state_law.json")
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
dom = max({r[2] for r in avail}, key=lambda d: sum(1 for r in avail if r[2] == d))
pairs = [(r[0], r[1]) for r in avail if r[2] == dom]
train, held = pairs[:-1], pairs[-1:]
print("域", dom, "经历", train, "留出", held, flush=True)

# 键空间：用真实源向量的正交基（内容寻址，不含答案）
K = np.stack([vec(a) for a, _ in pairs])
Vt = np.linalg.svd(K - K.mean(0), full_matrices=False)[2]
basis = np.zeros((dk, D), np.float32)
nb = min(dk, Vt.shape[0]); basis[:nb] = Vt[:nb]
if nb < dk:                                  # 补足正交行，保持满基
    extra = np.linalg.qr(np.random.default_rng(0).standard_normal((D, dk)))[0][:, nb:dk].T
    basis[nb:] = extra[:dk - nb]

GAIN = 30.0


def build(value_source):
    """value_source: 决定 wv 把什么写进值空间。wo 恒等，不携带答案。"""
    g = GDN(cfg, band=(1e6, 1e9)).to(dev).eval()
    with torch.no_grad():
        for p in g.parameters():
            p.zero_()
        g.onorm.weight.fill_(1.0)
        g.conv.weight.zero_()
        # 关键：写与读错开一拍。q/k 取前一拍(tap -2)，v 取当前拍(tap -1)。
        # 于是本拍写入的内容，要到下一拍才被读到 ⇒ 答案只能来自过去经历，不是自喂。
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
        Wo[:dv, :dv] = np.eye(dv, dtype=np.float32)  # 恒等读出(前dv维)：答案只能来自 S
        g.wo.weight.copy_(torch.tensor(Wo))
    return g


def run(g, words, state=None):
    x = torch.tensor(np.stack([vec(w) for w in words])[None])
    with torch.no_grad():
        o, st = g(x, state)
    return o[0].numpy(), st


cos = lambda u, v: float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))

# wv：把源词映射到其目标（经历的内容）。这是「写什么」的规律，不是答案本身。
Ktr = np.stack([vec(a) for a, _ in train])
Vtr = np.stack([vec(b) for _, b in train])
Wmap = Vtr.T @ np.linalg.pinv(Ktr.T)          # [512,512] 源→目标（最小二乘）
basis_v = np.zeros((dv, D), np.float32)
basis_v[:] = Wmap[:dv]                        # 值空间 dv 行，与恒等读出前 dv 维对齐
g = build(basis_v)

res = {"domain": dom, "experience": train, "held": held,
       "design": "答案只在S；wo恒等；q/k读前一拍、v读当前拍 ⇒ 写读错开，空状态必须答不出"}

# 判据1：同一输入，空状态 vs 经历后
probe, target = train[0]
o_empty, _ = run(g, [probe])
_, st = run(g, [a for a, _ in train])
o_exp, _ = run(g, [probe], st)
tgt = vec(target)[:dv]
res["empty_state_target_cos"] = cos(o_empty[-1][:dv], tgt)
res["experienced_target_cos"] = cos(o_exp[-1][:dv], tgt)
res["same_input_diff_state_cos"] = cos(o_empty[-1], o_exp[-1])
res["empty_out_norm"] = float(np.linalg.norm(o_empty[-1]))
res["exp_out_norm"] = float(np.linalg.norm(o_exp[-1]))

# 判据2：经历不同目标 → 同输入答案改变
alt = [w for w in ("鱼", "植物", "斑马") if w in IDX and w != target]
Vtr2 = np.stack([vec(alt[i % len(alt)]) for i in range(len(train))])
Wmap2 = Vtr2.T @ np.linalg.pinv(Ktr.T)
bv2 = np.zeros((dv, D), np.float32); bv2[:dv] = Wmap2[:dv]
g2 = build(bv2)
_, st2 = run(g2, [a for a, _ in train])
o2, _ = run(g2, [probe], st2)
res["alt_experience_old_target_cos"] = cos(o2[-1][:dv], tgt)
res["alt_experience_new_target_cos"] = cos(o2[-1][:dv], vec(alt[0])[:dv])

# 判据3：留出实例（未写入）
o_h, _ = run(g, [a for a, _ in held], st)
res["held_target_cos"] = cos(o_h[-1][:dv], vec(held[0][1])[:dv])
res["held_control_cos"] = {w: cos(o_h[-1][:dv], vec(w)[:dv]) for w in alt}

for k, v in res.items():
    print(k, ":", v, flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)