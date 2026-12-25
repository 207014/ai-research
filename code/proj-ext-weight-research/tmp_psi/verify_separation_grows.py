"""可验推断：学习轮数增加 → 格子重叠下降、可分性上升？（不预设任何分区）

已量（query_separation.json）：教前 gap 0.2369 → 教3轮 0.2465，类间相似 0.266→0.231。
⇒ **它自己在学着分开**，方向对但幅度小。且教前已有分离（类内0.63/0.37 vs 类间0.27）。
⇒ 「重叠42%」不是没分开，是分得不够；学习正在往分开走。

推断：轮数↑ ⇒ 重叠↓、gap↑、命中↑、未教乱变↓。
若不成立（重叠不降或乱变不降）⇒ 「靠学习自己分」这条路在当前配置下不成立，须另找。

纯观察 + 正常教学，**不划任何分区、不指定任何映射**。
"""
import sys, json, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.model import vocab as V
from life.train.data import load_vocab
from life.run.life import Life

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\separation_grows.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(sd, strict=True)
life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0, sleep={"lr": 2e-3})
life.error_scaled_lr = False
pkms = [b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory)]


def gen(prefix, n=4):
    ids = voc.encode(prefix)
    if not ids:
        return ""
    sc, sl, st = life.ctx, life.lib, life.tail
    life.lib = TorchLibrary(cfg.card_dim)
    life.ctx = m.new_ctx(1, [life.lib])
    life.tail = []
    try:
        lg = life.feed([V.SPECIAL_ID["<外>"]] + ids)
        out = []
        for _ in range(n):
            tk = life.pick(lg, [V.STOP] + life.content_ids)
            if tk == V.STOP:
                break
            out.append(tk)
            lg = life.feed([tk])
        return voc.decode(out)
    finally:
        life.ctx, life.lib, life.tail = sc, sl, st


def cells(text):
    ids = voc.encode(text)
    if not ids:
        return set()
    lib = TorchLibrary(cfg.card_dim)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    for p in pkms:
        p.record = []
    with torch.no_grad():
        m(torch.tensor([ids]), ctx, window=256)
    out = set()
    for li, p in enumerate(pkms):
        for rec in p.record:
            for g in rec.reshape(-1).tolist():
                out.add((li, int(g)))
        p.record = None
    return out


def snapshot():
    fc = set()
    for q, a in FACTS:
        fc |= cells(q + a)
    cc = set()
    for p in CTRL:
        cc |= cells(p)
    inter = fc & cc
    f = {q: (a, gen(q)) for q, a in FACTS}
    hit = sum(1 for q, (a, o) in f.items() if a in o)
    disc = 0
    anss = [a for _, a in FACTS]
    for i, (q, a) in enumerate(FACTS):
        o = f[q][1]
        if a in o and not any(anss[j] in o for j in range(len(FACTS)) if j != i):
            disc += 1
    c = {p: gen(p) for p in CTRL}
    return dict(n_fact_cells=len(fc), n_ctrl_cells=len(cc), n_inter=len(inter),
                overlap_frac=len(inter) / max(len(cc), 1),
                hit=hit, disc=disc, ctrl_out=c)


res = {"design": "纯观察：轮数↑ 重叠是否↓、命中是否↑；不划分区不指定映射", "rounds": []}
s = snapshot()
c0 = s["ctrl_out"]
res["rounds"].append(dict(round=0, **{k: v for k, v in s.items() if k != "ctrl_out"},
                          ctrl_changed=0))
print(f"轮0: 重叠 {s['overlap_frac']:.3f} 命中 {s['hit']}/9 可分 {s['disc']}", flush=True)
t0 = time.time()
done_rounds = 0
for rnd in (1, 3, 6, 12):
    for _ in range(rnd - done_rounds):
        for q, a in FACTS:
            ids = voc.encode(q + a)
            na = len(voc.encode(q))
            if not ids or na >= len(ids):
                continue
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)
    done_rounds = rnd
    s = snapshot()
    ch = sum(1 for p in CTRL if s["ctrl_out"][p] != c0[p])
    res["rounds"].append(dict(round=rnd, **{k: v for k, v in s.items() if k != "ctrl_out"},
                             ctrl_changed=ch))
    print(f"轮{rnd}: 重叠 {s['overlap_frac']:.3f} 命中 {s['hit']}/9 可分 {s['disc']} "
          f"未教乱变 {ch}/10 ({time.time()-t0:.0f}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)