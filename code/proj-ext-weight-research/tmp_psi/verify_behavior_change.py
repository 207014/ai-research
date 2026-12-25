"""行为判据：经历是否改变了它以后怎么做（不是 unseen 损失）。

设计（两条必须同时成立，缺一即不能称「学到」）：
  1 **教过的能答出**：喂「A→B」经历后，给 A 前缀，贪心生成应趋向 B。
  2 **没教的不变坏**：未教过的探针，经历前后输出不应大幅乱变（否则只是漂移）。

对照三档（同初始权重、同探针、同经历序列）：
  A 误差驱动（当前默认）
  B 恒定小 lr 8.11e-5（同等改动量，已证与A的nll表现相当）
  C online=False 不学（零对照：行为不该变）
用贪心（temp=0）避免采样噪声；量 top1 命中与编辑距离。
"""
import sys, json, time, random, importlib
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import VALIDATION
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.vocab import BPEVocab
from life.model import vocab as V
from life.run.life import Life

OUT = Path(r"C:\权重研究\reverse_35b\behavior_change.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")
voc = BPEVocab.from_file(str(TOK))
sd = torch.load(str(INIT), weights_only=True)["model"]

# 教的事实（用真实中文，模型词表内）；探针＝给前半，期望后半
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"),
         ("日本的首都是", "东京"), ("熊猫爱吃", "竹子"),
         ("水的化学式是", "H2O"), ("一年有", "四季")]
# 未教探针（不该乱变）
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上", "我们一起"]


def gen(life, prefix, n=6):
    """贪心续写，**独立状态**：每次探针新建 ctx+库，避免探针间状态串扰。
    已查清：不隔离时前一探针的生成内容进快权重/库，污染后一探针（不学档也 6/6 变）。"""
    ids = voc.encode(prefix)
    if not ids:
        return ""
    saved_ctx, saved_lib, saved_tail = life.ctx, life.lib, life.tail
    life.lib = TorchLibrary(VALIDATION.card_dim)
    life.ctx = life.m.new_ctx(1, [life.lib])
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
        life.ctx, life.lib, life.tail = saved_ctx, saved_lib, saved_tail


def probe(life):
    return {p: gen(life, p) for p, _ in FACTS}, {p: gen(life, p) for p in CTRL}


def teach(life, rounds=3):
    """喂「A→B」经历：整句作为外界内容，B 是学习目标。"""
    for _ in range(rounds):
        for a, b in FACTS:
            ids = voc.encode(a + b)
            if not ids:
                continue
            na = len(voc.encode(a))
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)


res = {"design": "行为判据：教过的能答出 AND 没教的不变坏；探针独立状态（已修串扰）",
       "facts": FACTS, "ctrl": CTRL, "greedy": True}

for tag, es, lr, online in (("A 误差驱动", True, 2e-3, True),
                            ("B 恒定小lr", False, 8.11e-5, True),
                            ("C 不学(零对照)", True, 2e-3, False)):
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), temp=0.0,
                sleep={"lr": lr}, online=online)
    life.error_scaled_lr = es
    if not es:
        def setlr():
            for opt in life.opts:
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
        life._set_online_lr = setlr
    f0, c0 = probe(life)
    t0 = time.time()
    teach(life, rounds=3)
    f1, c1 = probe(life)
    h0 = sum(1 for (p, b) in FACTS if b in f0.get(p, ""))
    h1 = sum(1 for (p, b) in FACTS if b in f1.get(p, ""))
    # 区分性判据：答对自己的 AND 不答别家的（防「某词被整体推高」的假命中）
    others = [b for _, b in FACTS]
    disc1 = sum(1 for (p, b) in FACTS
                if b in f1.get(p, "") and not any(o in f1.get(p, "") for o in others if o != b))
    # 同一答案覆盖几个不同问题（=词频偏置强度）
    from collections import Counter
    cnt = Counter(f1.get(p, "") for p, _ in FACTS)
    top_share = cnt.most_common(1)[0][1] if cnt else 0
    ctrl_changed = sum(1 for p in CTRL if c0.get(p) != c1.get(p))
    res[tag] = dict(hit_before=h0, hit_after=h1, discriminative_hit=disc1, same_answer_max=top_share, n_facts=len(FACTS),
                    ctrl_changed=ctrl_changed, n_ctrl=len(CTRL),
                    facts_before=f0, facts_after=f1,
                    ctrl_before=c0, ctrl_after=c1,
                    online_steps=life.online_steps, seconds=round(time.time() - t0, 1))
    print(f"{tag}: 命中 {h0}→{h1}/{len(FACTS)} 区分性命中 {disc1} 同答案最多覆盖 {top_share} 问  未教变化 {ctrl_changed}/{len(CTRL)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    print(f"   教后输出: {[f1.get(p,'') for p,_ in FACTS]}", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)