"""行为严判据：一把尺子，挡住本轮踩过的全部四种假成功。

必须挡住的假成功（都是本轮实测踩过的）：
 1 **词频偏置**：教「中国→北京」后，问法国/日本也答北京 ⇒ 只是某词被推高。
   → 反事实配对：同前缀换主体，答案必须跟着换。
 2 **状态串扰**：探针间生成内容进快权重/库，不学档也「行为变了」。
   → 每探针独立 ctx+库；且必须有「不学」零对照，其变化须为 0。
 3 **少改冒充学会**：误差门控把步长压到 1.4%，退化少但没学进。
   → 必须有「同等总改动量的恒定小 lr」对照档。
 4 **样本太小**：6 事实 6 探针，1 分波动即「显著」。
   → 扩样本；报样本量；用配对统计而非绝对命中数。

判据（三条同时成立才算「经历改变了后果」）：
 A 教过的答对（命中）
 B **反事实可分**：换主体答案跟着换（同一模板不同主体，答案互不相同且各自正确）
 C 未教探针不乱变（变化率有界），且零对照档变化=0

用法：python ruler_behavior_strict.py [--rounds 3] [--facts N]
"""
import sys, json, time, argparse, random
from pathlib import Path
from collections import Counter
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

TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:/研究/evidence/growth_20261202_fixed/pretrained/weights.pt")
OUT = Path(r"C:\权重研究\reverse_35b\ruler_behavior_strict.json")

# 反事实组：同一模板，不同主体 → 不同答案。这是判据 B 的核心。
GROUPS = [
    ("的首都是", [("中国", "北京"), ("法国", "巴黎"), ("日本", "东京"),
                  ("德国", "柏林"), ("英国", "伦敦"), ("意大利", "罗马")]),
    ("爱吃", [("熊猫", "竹子"), ("老虎", "肉"), ("兔子", "草"), ("猫", "鱼")]),
]
# 未教探针（与事实无关，不该乱变）
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上", "我们一起",
        "昨天下午", "他们都在", "这件事情", "为什么要"]


def build(voc, sd, lr, error_scaled, online):
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), temp=0.0,
                sleep={"lr": lr}, online=online)
    life.error_scaled_lr = error_scaled
    if not error_scaled:
        def setlr():
            for opt in life.opts:
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
        life._set_online_lr = setlr
    return life


def gen_isolated(life, prefix, n=4):
    """贪心续写，独立 ctx+库（挡假成功2）。"""
    ids = life.v.encode(prefix)
    if not ids:
        return ""
    sc, sl, st = life.ctx, life.lib, life.tail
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
        return life.v.decode(out)
    finally:
        life.ctx, life.lib, life.tail = sc, sl, st


def probe_all(life):
    facts, ctrl = {}, {}
    for tmpl, pairs in GROUPS:
        for subj, ans in pairs:
            facts[subj + tmpl] = (ans, gen_isolated(life, subj + tmpl))
    for p in CTRL:
        ctrl[p] = gen_isolated(life, p)
    return facts, ctrl


def teach(life, rounds):
    for _ in range(rounds):
        for tmpl, pairs in GROUPS:
            for subj, ans in pairs:
                ids = life.v.encode(subj + tmpl + ans)
                na = len(life.v.encode(subj + tmpl))
                if not ids or na >= len(ids):
                    continue
                toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
                mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
                life.perceive(toks, mask)


def score(facts):
    """A 命中；B 反事实可分（同模板内答案互不相同且各自正确）。"""
    hit = sum(1 for k, (ans, out) in facts.items() if ans in out)
    disc = 0
    total_pairs = 0
    for tmpl, pairs in GROUPS:
        outs = [facts.get(s + tmpl, ("", ""))[1] for s, _ in pairs]
        anss = [a for _, a in pairs]
        # 每个主体：答对自己 且 不含同组其他答案
        for i, (s, a) in enumerate(pairs):
            o = outs[i]
            if a in o and not any(anss[j] in o for j in range(len(pairs)) if j != i):
                disc += 1
        total_pairs += len(pairs)
    same_max = Counter(o for _, o in facts.values()).most_common(1)[0][1] if facts else 0
    return hit, disc, total_pairs, same_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    voc = BPEVocab.from_file(str(TOK))
    sd = torch.load(str(INIT), weights_only=True)["model"]
    n_facts = sum(len(p) for _, p in GROUPS)
    res = {"design": "严判据：A命中 B反事实可分 C未教不乱变；四档含零对照与等效小lr",
           "n_facts": n_facts, "n_ctrl": len(CTRL), "rounds": a.rounds,
           "guards": ["词频偏置→反事实", "状态串扰→独立探针+零对照",
                      "少改冒充→等效小lr对照", "样本小→报样本量"]}
    for tag, es, lr, on in (("A 误差驱动", True, 2e-3, True),
                            ("B 等效小lr", False, 8.11e-5, True),
                            ("C 原样大lr", False, 2e-3, True),
                            ("D 不学零对照", True, 2e-3, False)):
        life = build(voc, sd, lr, es, on)
        f0, c0 = probe_all(life)
        h0, d0, npair, sm0 = score(f0)
        t0 = time.time()
        teach(life, a.rounds)
        f1, c1 = probe_all(life)
        h1, d1, _, sm1 = score(f1)
        changed = sum(1 for p in CTRL if c0[p] != c1[p])
        res[tag] = dict(hit_before=h0, hit_after=h1,
                        disc_before=d0, disc_after=d1, n_pairs=npair,
                        same_answer_max_before=sm0, same_answer_max_after=sm1,
                        ctrl_changed=changed, n_ctrl=len(CTRL),
                        online_steps=life.online_steps,
                        seconds=round(time.time() - t0, 1),
                        facts_after={k: v[1] for k, v in f1.items()})
        print(f"{tag}: 命中 {h0}→{h1}/{n_facts}  反事实可分 {d0}→{d1}/{npair}  "
              f"同答案最多 {sm1}  未教变化 {changed}/{len(CTRL)} ({time.time()-t0:.0f}s)", flush=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()