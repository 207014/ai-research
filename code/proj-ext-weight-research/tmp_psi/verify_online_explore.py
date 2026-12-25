"""受控对照：在线开探索，能否让「学会事实」与「弄乱日常」解耦？

机制缺口（已核）：探索加成受 self.training 门控，在线走 m.eval() ⇒ 在线无探索
⇒ 无「用新格」压力 ⇒ 新经历落已在用的格子 ⇒ 与日常重叠 42% ⇒ 改知识必然串味。

已加独立开关 explore_online（只影响选格加成与 usage 记账，不动身份缓存/调用记录/读值权重）。

三档，其余全同（同 s2、同 9 事实、同 12 轮、lr 2e-3、误差驱动关）：
  A 在线不探索（现状）
  B 在线开探索 explore=0.1（配置默认值）
  C 在线开探索 explore=0.5（更强，看趋势）
  D 不学零对照
判据三条同时看：**命中↑ 且 重叠↓ 且 未教乱变↓**。缺一即不算解耦。
"""
import sys, json, time
from pathlib import Path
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
OUT = Path(r"C:\权重研究\reverse_35b\online_explore_effect.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]
ROUNDS = 12

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def run(explore_online, explore_val, online=True):
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3}, online=online)
    life.error_scaled_lr = False
    pkms = [b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory)]
    for p in pkms:
        p.explore_online = explore_online
        p.explore = explore_val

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

    def snap():
        fc = set()
        for q, a in FACTS:
            fc |= cells(q + a)
        cc = set()
        for p in CTRL:
            cc |= cells(p)
        f = {q: (a, gen(q)) for q, a in FACTS}
        hit = sum(1 for q, (a, o) in f.items() if a in o)
        anss = [a for _, a in FACTS]
        disc = 0
        for i, (q, a) in enumerate(FACTS):
            o = f[q][1]
            if a in o and not any(anss[j] in o for j in range(len(FACTS)) if j != i):
                disc += 1
        return dict(overlap=len(fc & cc) / max(len(cc), 1), hit=hit, disc=disc,
                    ctrl={p: gen(p) for p in CTRL})

    s0 = snap()
    t0 = time.time()
    for _ in range(ROUNDS):
        for q, a in FACTS:
            ids = voc.encode(q + a)
            na = len(voc.encode(q))
            if not ids or na >= len(ids):
                continue
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)
    s1 = snap()
    ch = sum(1 for p in CTRL if s0["ctrl"][p] != s1["ctrl"][p])
    return dict(overlap_before=round(s0["overlap"], 4), overlap_after=round(s1["overlap"], 4),
                hit=s1["hit"], disc=s1["disc"], n=len(FACTS), ctrl_changed=ch,
                seconds=round(time.time() - t0, 1))


res = {"rounds": ROUNDS, "criterion": "命中↑ AND 重叠↓ AND 未教乱变↓ 三者同时"}
for tag, eo, ev, on in (("A 不探索(现状)", False, 0.1, True),
                        ("B 开探索0.1", True, 0.1, True),
                        ("C 开探索0.5", True, 0.5, True),
                        ("D 不学零对照", False, 0.1, False)):
    r = run(eo, ev, on)
    res[tag] = r
    print(f"{tag}: 命中 {r['hit']}/{r['n']} 可分 {r['disc']}  "
          f"重叠 {r['overlap_before']}→{r['overlap_after']}  未教乱变 {r['ctrl_changed']}/10 "
          f"({r['seconds']}s)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)