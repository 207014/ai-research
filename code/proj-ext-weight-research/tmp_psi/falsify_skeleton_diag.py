# -*- coding: utf-8 -*-
"""证伪实验补充诊断：
1) 「写进去但读不出」的决定性证明：同一前向里，概念位置的 K 区读出 vs 句末位置读出。
2) 锯子/尺子 未写入的根因：复刻 install 的 kmeans，找同格碰撞伙伴。
3) 多token答案能否靠续读补全：read_K 出首token后 append 再读。
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton, K
from life.model.lib import TorchLibrary

t0 = time.time()
CK = json.loads(Path(r"C:\权重研究\reverse_35b\contextual_knowledge.json").read_text(encoding="utf-8"))
sk = Skeleton(); lv = sk.lv
first_ans = {}
for a, b, c in CK:
    if a in ("X", "Y") or not lv.encode(a) or not lv.encode(b):
        continue
    first_ans.setdefault(a, b)
pairs = list(first_ans.items())
sk.install_knowledge(pairs)
pkm = sk.m.blocks[5].ffn
cfg = sk.cfg
n = cfg.pkm_sub

def forward_all_h(ids):
    lib = TorchLibrary(card_dim=512, dtype=sk.dtype, device=sk.dev)
    ctx = sk.m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = sk.m(torch.tensor([ids], device=sk.dev), ctx, window=128)
    return o["h"][0].detach().cpu().numpy()

def kread(h):
    hv = h[K]; on = float(np.linalg.norm(hv))
    p = int(np.argmax(sk.enK @ (hv / (on + 1e-9))))
    return lv.decode([p]), round(on, 4)

res = {"pos_vs_end_readout": [], "write_collision": {}, "multitoken_continuation": []}

# 1) 概念位置 vs 句末位置（同一前向）
cases = [("中国。", "中国", "北京"), ("法国。", "法国", "巴黎"),
         ("法国的首都是", "法国", "巴黎"),
         ("中国江苏网4月14日讯", "中国", "北京"),
         ("美国军方担忧,新的雷达系统使得中国可以追踪美国战斗机、轰炸机和侦察机的行踪", "中国", "北京")]
for sent, a, b in cases:
    ids = lv.encode(sent); ia = lv.encode(a)
    pos = None
    for i in range(len(ids) - len(ia) + 1):
        if ids[i:i + len(ia)] == ia:
            pos = i + len(ia) - 1; break
    h = forward_all_h(ids)
    at_con = kread(h[pos]) if pos is not None else None
    at_end = kread(h[-1])
    row = dict(sent=sent, concept=a, answer=b, concept_pos=pos,
               read_at_concept=at_con, read_at_end=at_end)
    res["pos_vs_end_readout"].append(row)
    print(row, flush=True)

# 2) 复刻 install 的捕获+kmeans，找 锯子/尺子 的同格伙伴
cap = {}
_pf = pkm.forward
def capf(x):
    xf = x.reshape(-1, cfg.d)
    q = pkm.qn(pkm.wq(xf).view(-1, cfg.pkm_heads, 2, cfg.pkm_dq // 2))
    cap["q"] = q.detach().clone()
    return _pf(x)
pkm.forward = capf
QQ = []
for a, b in pairs:
    ia = lv.encode(a)
    lib = TorchLibrary(card_dim=512, dtype=sk.dtype, device=sk.dev)
    ctx = sk.m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        sk.m(torch.tensor([ia], device=sk.dev), ctx, window=128)
    QQ.append(cap["q"][-1].cpu().numpy())
pkm.forward = _pf
QQ = np.stack(QQ).astype(np.float64)
q1, q2 = QQ[:, 0, 0, :], QQ[:, 0, 1, :]
nz = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
def kmeans(X, k, it=40):
    rs = np.random.default_rng(0)
    cen = X[rs.choice(len(X), min(k, len(X)), replace=False)].copy()
    for _ in range(it):
        lab = (X @ cen.T).argmax(1)
        for ci in range(k):
            mk = lab == ci
            if mk.sum():
                cen[ci] = X[mk].mean(0)
    cen = nz(cen)
    return cen, (X @ cen.T).argmax(1)
c1, l1 = kmeans(nz(q1), n)
c2, l2 = kmeans(nz(q2), n)
grid = {a: int(l1[i]) * n + int(l2[i]) for i, (a, b) in enumerate(pairs)}
from collections import defaultdict
by_grid = defaultdict(list)
for a, g in grid.items():
    by_grid[g].append(a)
V = pkm.values[0].weight.data.cpu().numpy()
for a in ("锯子", "尺子"):
    g = grid[a]
    partners = by_grid[g]
    ok = bool(np.allclose(V[g], sk.emb35[lv.encode(first_ans[a])[0]], atol=1e-6))
    res["write_collision"][a] = dict(grid=g, same_grid_concepts=partners,
                                     value_equals_own_answer=ok,
                                     answers=[first_ans[p] for p in partners])
    print("写入碰撞:", a, res["write_collision"][a], flush=True)
res["install_grid_kmeans"] = grid

# 3) 多token答案续读
for a, b in [("俄罗斯", "莫斯科"), ("加拿大", "渥太华"), ("医生", "诊断和治疗疾病")]:
    ids = lv.encode(a)
    seq = list(ids); got = []
    for _ in range(len(lv.encode(b))):
        p = sk.read_K(seq); got.append(p); seq = seq + [p]
    res["multitoken_continuation"].append(dict(
        concept=a, answer=b, answer_ids=lv.encode(b), read_sequence=got,
        decoded=[lv.decode([p]) for p in got]))
    print("续读:", a, b, [lv.decode([p]) for p in got], flush=True)

out = Path(r"C:\权重研究\reverse_35b\skeleton_format_falsification_diag.json")
out.write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), **res),
                          ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", out, f"({time.time()-t0:.1f}s)", flush=True)