"""猫式学习：底子不动，只改局部关联。受控对照。

负责人类比：猫也会一点点学东西，但学新东西不会忘掉怎么走路。
⇒ 底子（稠密 θ，5.19M，全量更新全局影响）不动；
   只让**天然局部**的通道学：值表 M（4.19M，SparseAdam 只改读到的行）。
   快权重 delta 律本来就无反传局部写，不用动。

这不是分区/触发器：不指定哪格存什么，格子仍由它自己按内容匹配选；
只是**更新范围**限制在「本次实际读到的行」——这正是猫的「只改这次经历的关联」。

三档，其余全同（同 s2、同 9 事实、同 12 轮、lr 2e-3、误差驱动关）：
  A 原样（稠密+值表都学）——已知：命中8/9 但日常输出全变
  B 只值表学（稠密冻）
  C 只值表学 + 加格256（新经历有新格可用）
  D 不学零对照
判据：命中 / 反事实可分 / **日常输出回到原样的比例** / 重叠。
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
OUT = Path(r"C:\权重研究\reverse_35b\cat_learning.json")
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


def run(only_values, grow_to, online=True, rounds=12):
    cfg = Config(**base_cfg)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3}, online=online)
    life.error_scaled_lr = False
    if grow_to:
        life.grow_memory(grow_to)
    if only_values:
        Vp = m.mem_values.weight
        # 只值表可学：upper_params 只留值表；同时 only_grad 也须只开值表
        orig_up = SLP.upper_params
        def only_v(model, **kw):
            return [model.mem_values.weight]
        SLP.upper_params = only_v
        RL.upper_params = only_v
        life.opts = make_opt(m, 2e-3, 0.01, [Vp])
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
    for _ in range(rounds):
        for q, a in FACTS:
            ids = voc.encode(q + a)
            na = len(voc.encode(q))
            if not ids or na >= len(ids):
                continue
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)
    h1, d1, c1 = snap()
    same = sum(1 for p in CTRL if c0[p] == c1[p])
    # 恢复 upper_params
    if only_values:
        SLP.upper_params = orig_up
        RL.upper_params = orig_up
    return dict(hit=h1, disc=d1, ctrl_same=same, n_ctrl=len(CTRL),
                seconds=round(time.time() - t0, 1),
                facts_after={q: gen(q) for q, _ in FACTS})


res = {"design": "猫式：底子(稠密θ)不动，只改局部关联(值表稀疏行)", "rounds": 12}
for tag, ov, g, on in (("A 原样全学", False, None, True),
                       ("B 只值表学", True, None, True),
                       ("C 只值表+加格256", True, 256, True),
                       ("D 不学零对照", False, None, False)):
    r = run(ov, g, on)
    res[tag] = r
    print(f"{tag}: 命中 {r['hit']}/9 可分 {r['disc']}  "
          f"日常输出保持原样 {r['ctrl_same']}/10 ({r['seconds']}s)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)