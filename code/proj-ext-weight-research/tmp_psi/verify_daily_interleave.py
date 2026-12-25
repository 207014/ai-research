"""补第二处实验失真：真实生活里日常经历须进库，睡眠才有的复习。

上一组（cat_with_sleep）B/C 日常更差（4/10）的根因：库里 2700+ 条几乎全是事实句，
**日常经历从未进库**（探针 write=False 且从未 perceive 日常句）⇒ 睡眠只复习事实
⇒ 更多事实更新 ⇒ 漂移更大。「新旧一起复习」的旧的一半不在库里。

真实生活：日常说话与学新事实**交织**，两者都进库，睡眠按年龄抽全库 ⇒ 新旧一起复习。
本组把日常句也作为经历 perceive（在线目标=外部文本，与事实同口径），交织进行：
  每轮：9 事实 + 10 日常句（顺序打散），每 10 轮睡一觉。
对照：
  A 交织+睡24（真实生活形态）
  B 交织不睡（分离睡眠贡献）
  C 只事实+睡24（上一组 B 复跑，作失真对照）
判据三条同时：命中/可分、日常保持原样、（睡眠 d_new/d_old 记账）。
底子冻只值表学，300 轮。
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
from life.run import sleep as SLP
import life.run.life as RL
from life.train.train import make_opt

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\daily_interleave.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
# 日常经历句（进库、在线学）：与探针不同文本，探针只量不学
DAILY_EXP = ["今天天气很好", "我去商店买东西", "他说的话有道理", "这个问题不难",
             "明天早上出发", "我们一起去看看", "昨天下午下雨", "他们都在家里",
             "这件事情重要", "为什么要这样"]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
base_cfg = dict(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
                window_max=256, window_train=(64, 128, 256), card_dim=256,
                pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def run(interleave, sleep_every, rounds=300):
    cfg = Config(**base_cfg)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3, "steps": 24})
    life.error_scaled_lr = False
    orig_up = SLP.upper_params
    only_v = lambda model, **kw: [model.mem_values.weight]
    SLP.upper_params = only_v
    RL.upper_params = only_v
    life.opts = make_opt(m, 2e-3, 0.01, [m.mem_values.weight])
    rng = np.random.default_rng(7)

    def gen(prefix, n=4):
        ids = voc.encode(prefix)
        if not ids:
            return ""
        sc, sl, st = life.ctx, life.lib, life.tail
        life.lib = TorchLibrary(cfg.card_dim)
        life.ctx = m.new_ctx(1, [life.lib])
        life.ctx.write = False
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

    def snap():
        f = {q: (a, gen(q)) for q, a in FACTS}
        hit = sum(1 for q, (a, o) in f.items() if a in o)
        anss = [a for _, a in FACTS]
        disc = sum(1 for i, (q, a) in enumerate(FACTS)
                   if a in f[q][1] and not any(anss[j] in f[q][1]
                                              for j in range(len(FACTS)) if j != i))
        return hit, disc, {p: gen(p) for p in CTRL}

    def teach(text, na):
        ids = voc.encode(text)
        if not ids or na >= len(ids):
            return
        toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
        mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
        life.perceive(toks, mask)

    h0, d0, c0 = snap()
    t0 = time.time()
    hist = []
    for r in range(rounds):
        items = [(q + a, len(voc.encode(q))) for q, a in FACTS]
        if interleave:
            # 日常句整句都是外部真值（na=0：全句学习，与真实听人说话同口径）
            items += [(t, 0) for t in DAILY_EXP]
            order = rng.permutation(len(items))
            items = [items[i] for i in order]
        for text, na in items:
            teach(text, na)
        if sleep_every and (r + 1) % sleep_every == 0:
            life.sleep()
        if (r + 1) % 100 == 0:
            h, d, c = snap()
            same = sum(1 for p in CTRL if c[p] == c0[p])
            hist.append(dict(round=r + 1, hit=h, disc=d, ctrl_same=same))
            print(f"  轮{r+1}: 命中{h}/9 可分{d} 日常保持{same}/10 ({time.time()-t0:.0f}s)", flush=True)
    SLP.upper_params = orig_up
    RL.upper_params = orig_up
    h, d, c = snap()
    same = sum(1 for p in CTRL if c[p] == c0[p])
    dn = [x["d_new"] for x in life.sleeper.log if x.get("d_new") is not None]
    do = [x["d_old"] for x in life.sleeper.log if x.get("d_old") is not None]
    return dict(hit=h, disc=d, ctrl_same=same, hist=hist, lib_n=life.lib.n,
                sleeps=len(life.sleeper.log),
                d_new_mean=float(np.mean(dn)) if dn else None,
                d_old_mean=float(np.mean(do)) if do else None,
                seconds=round(time.time() - t0, 1),
                facts_after={q: gen(q) for q, _ in FACTS},
                ctrl_after=c)


res = {"design": "日常经历进库+交织+睡眠（真实生活形态）vs 失真对照", "rounds": 300}
for tag, il, se in (("A 交织+睡24", True, 10),
                    ("B 交织不睡", True, 0),
                    ("C 只事实+睡24(失真对照)", False, 10)):
    print(tag, flush=True)
    r = run(il, se)
    res[tag] = r
    print(f"{tag}: 命中 {r['hit']}/9 可分 {r['disc']} 日常保持 {r['ctrl_same']}/10 "
          f"库{r['lib_n']} 睡{r['sleeps']}觉 d_new={r['d_new_mean']} d_old={r['d_old_mean']} "
          f"({r['seconds']}s)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)