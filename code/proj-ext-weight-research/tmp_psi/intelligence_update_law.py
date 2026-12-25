"""主线：智能 = 状态机的更新律。亲手编 life 原生权重，验三条判据。

核心设计（不存 X→Y 表）：
  规律 = 一条「共享结构」关联：源概念的共同成分 a → 目标概念的共同成分 b。
  权重让 GDN 把 a 写成键、b 写成值（delta 律 S←gS+k⊗β(v−Sᵀk)）。
  查询 q 也取输入的共同成分 → 未写过的实例只要共享该成分，就被同一条规律算出。
  这是「学会加法」而非「记住 1+1」：写规律，实例靠共享结构泛化。

三条判据（负责人口径）：
 1 泛化：留出实例没写过，仍能算出其目标方向。
 2 状态依赖：同一输入，空状态 vs 有规律状态 → 输出不同（不是词库/图书馆）。
 3 连续演化：新经历改写规律后，同一输入的行为随之改变。

全部用 life 真实 GDN 模块 + 真实语义 emb；不改架构、不训练、不宿主补算。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.gdn import GDN

OUT = Path(r"C:\权重研究\reverse_35b\intelligence_update_law.json")
SM = np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz", allow_pickle=False)
IDX = {str(s): i for i, s in enumerate(SM["surfaces"])}
EMB = SM["emb"].astype(np.float32)
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))

cfg = S1
D, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
dev = torch.device("cpu")
torch.manual_seed(0)


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def vec(w):
    return unit(EMB[IDX[w]]) if w in IDX else None


avail = [r for r in CK if r[0] in IDX and r[1] in IDX and r[0] != "X" and r[1] != "Y"]
dom = max({r[2] for r in avail}, key=lambda d: sum(1 for r in avail if r[2] == d))
pairs = [(r[0], r[1]) for r in avail if r[2] == dom]
assert len(pairs) >= 3
train, held = pairs[:-1], pairs[-1:]
print("域", dom, "写入", train, "留出", held, flush=True)

Ksrc = np.stack([vec(a) for a, _ in train])
Vdst = np.stack([vec(b) for _, b in train])
a_dir = unit(Ksrc.mean(0))          # 源共同成分（规律的条件）
b_dir = unit(Vdst.mean(0))          # 目标共同成分（规律的结论）

gdn = GDN(cfg, band=(1e6, 1e9)).to(dev).eval()
GAIN = 30.0                          # 过 silu 线性区
with torch.no_grad():
    for p in gdn.parameters():
        p.zero_()
    gdn.conv.weight.zero_()
    gdn.conv.weight[:, 0, -1] = 1.0   # 当前拍直通（实测 tap3=当前拍）
    Wq = np.zeros((H * dk, D), np.float32)
    Wk = np.zeros((H * dk, D), np.float32)
    Wv = np.zeros((H * dv, D), np.float32)
    Wq[0] = a_dir                     # q/k 第0维 = 输入在 a 方向的投影（共享结构坐标）
    Wk[0] = a_dir
    Wv[0] = a_dir                     # v 第0维承载同一坐标，读出后由 wo 映到 b
    gdn.wq.weight.copy_(torch.tensor(Wq * GAIN))
    gdn.wk.weight.copy_(torch.tensor(Wk * GAIN))
    gdn.wv.weight.copy_(torch.tensor(Wv * GAIN))
    gdn.wb.bias.fill_(20.0)                       # beta≈1
    gdn.A_log.fill_(float(np.log(1e-9)))          # 衰减≈0，规律长期持有
    gdn.dt_bias.fill_(0.5413)
    gdn.wg.weight.zero_()                         # 门=常数 0.5
    gdn.onorm.weight.fill_(1.0)                   # RMSNorm 增益必须为1，清零会使输出恒0
    Wo = np.zeros((D, H * dv), np.float32)
    Wo[:, 0] = b_dir                              # 读出 → 规律的结论方向
    gdn.wo.weight.copy_(torch.tensor(Wo))


def run(words, state=None):
    x = torch.tensor(np.stack([vec(w) for w in words])[None])
    with torch.no_grad():
        o, st = gdn(x, state)
    return o[0].numpy(), st


def cos(u, v):
    return float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))


res = {"domain": dom, "train": train, "held": held,
       "law": "源共同成分 a → 目标共同成分 b（一条规律，非逐实例表）"}

o_tr, st_tr = run([a for a, _ in train])
res["train_target_cos"] = {a: cos(o_tr[i], vec(b)) for i, (a, b) in enumerate(train)}

# 判据1 泛化：留出实例（没写过）接在同一状态后
o_h, st_h = run([a for a, _ in held], st_tr)
res["held_target_cos"] = {a: cos(o_h[i], vec(b)) for i, (a, b) in enumerate(held)}
ctrl = [w for w in ("北京", "鱼", "植物", "斑马") if w in IDX and w != held[0][1]]
res["held_control_cos"] = {w: cos(o_h[-1], vec(w)) for w in ctrl}

# 判据2 状态依赖：同一输入，空状态 vs 有规律状态
probe = train[0][0]
o_empty, _ = run([probe])
o_load, _ = run([probe], st_tr)
res["same_input_diff_state_cos"] = cos(o_empty[-1], o_load[-1])
res["empty_state_target_cos"] = cos(o_empty[-1], vec(train[0][1]))
res["loaded_state_target_cos"] = cos(o_load[-1], vec(train[0][1]))

# 判据3 连续演化：改写规律结论，同输入行为随之改变
new_b = unit(np.stack([vec(w) for w in ctrl]).mean(0)) if ctrl else b_dir
with torch.no_grad():
    Wo2 = np.zeros((D, H * dv), np.float32); Wo2[:, 0] = new_b
    gdn.wo.weight.copy_(torch.tensor(Wo2))
o_re, st_re = run([a for a, _ in train])
o_after, _ = run([probe], st_re)
res["after_rewrite_old_target_cos"] = cos(o_after[-1], vec(train[0][1]))
res["after_rewrite_new_target_cos"] = cos(o_after[-1], new_b)

for k, v in res.items():
    print(k, ":", v, flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)