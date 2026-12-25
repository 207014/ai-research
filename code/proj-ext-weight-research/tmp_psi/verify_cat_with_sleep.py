"""补齐被我漏掉的关联：猫式学习 + 睡眠复习一起跑。

我此前所有猫式/加格/探索实验都只调 perceive，**从未调 sleep()**——
而现行路线的学习=在线+睡眠两条，睡眠从库按年龄抽全库复习（新旧一起），
正是「防只会新的」的现成机制。E3✅ 但我的实验没接上它。这是漏掉的关联。

已核代码：perceive 走主 ctx（write=True）⇒ 事实进库；sleep→consolidate
从库抽非见证句 learn_replay（与在线同一 CE+learn_step），见证句只量不学。

对照（同 s2、同 9 事实、底子冻只值表学）：
  A 只在线 300 轮（已知 2/9、日常 6/10）——复跑作基线
  B 在线+每 10 轮睡一觉（steps=24 默认）
  C 在线+每 10 轮睡一觉（steps=48 加倍复习）
  D 不学零对照
判据三条同时：命中/可分 ↑、日常保持原样 ↑、（重叠）。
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
OUT = Path(r"C:\权重研究\reverse_35b\cat_with_sleep.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
base_cfg = dict(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
                window_max=256, window_train=(64, 128, 256), card_dim=256,
                pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def run(sleep_every, sleep_steps, online=True, rounds=300):
    cfg = Config(**base_cfg)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3, "steps": sleep_steps}, online=online)
    life.error_scaled_lr = False
    # 底子冻：只值表可学（在线与睡眠共用 upper_params ⇒ 两条都只改值表）
    orig_up = SLP.upper_params
    only_v = lambda model, **kw: [model.mem_values.weight]
    SLP.upper_params = only_v
    RL.upper_params = only_v
    life.opts = make_opt(m, 2e-3, 0.01, [m.mem_values.weight])

    def gen(prefix, n=4):
        ids = voc.encode(prefix)
        if not ids:
            return ""
        sc, sl, st = life.ctx, life.lib, life.tail
        life.lib = TorchLibrary(cfg.card_dim)
        life.ctx = m.new_ctx(1, [life.lib])
        life.ctx.write = False           # 探针不入库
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

    h0, d0, c0 = snap()
    t0 = time.time()
    hist = []
    for r in range(rounds):
        for q, a in FACTS:
            ids = voc.encode(q + a)
            na = len(voc.encode(q))
            if not ids or na >= len(ids):
                continue
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)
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
    return dict(hit=h, disc=d, ctrl_same=same, hist=hist,
                lib_n=life.lib.n, sleeps=len(life.sleeper.log),
                seconds=round(time.time() - t0, 1),
                facts_after={q: gen(q) for q, _ in FACTS})


res = {"design": "猫式+睡眠复习一起（补漏掉的关联）；底子冻只值表学", "rounds": 300}
for tag, se, ss, on in (("A 只在线(基线)", 0, 24, True),
                        ("B 在线+睡24", 10, 24, True),
                        ("C 在线+睡48", 10, 48, True),
                        ("D 不学零对照", 0, 24, False)):
    print(tag, flush=True)
    r = run(se, ss, on, rounds=300 if on else 12)
    res[tag] = r
    print(f"{tag}: 命中 {r['hit']}/9 可分 {r['disc']} 日常保持 {r['ctrl_same']}/10 "
          f"库{r['lib_n']}条 睡{r['sleeps']}觉 ({r['seconds']}s)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)