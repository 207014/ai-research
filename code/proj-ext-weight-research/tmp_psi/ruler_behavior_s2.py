"""用**真训过的 s2 权重**（会说话）重跑行为严尺子，四道防线不变。

前提纠正：此前用 growth_20261202_fixed/pretrained（冒烟权重，120题算术全答竖线、
日常输入输出乱码），README 明写「不是能力验收」。在不会说话的地基上试
「经历改变后果」，教前命中全0是没有可改的正确行为，不是学得慢。

s2 实测会说通顺中文（「今天天气」→「，我们都在看见我们的手机」），
中文见证损失 3.82（该线最低）。虽然事实仍不对（首都答「一个人」），但**有可评价的行为**。

配置随 checkpoint：词表5393、d256、heads4、dk/dv64、ffn768、pkm_sub128、card256。
四道防线：反事实配对／独立探针+零对照／等效小lr对照／报样本量。
"""
import sys, json, time, argparse
from pathlib import Path
from collections import Counter
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model import vocab as V
from life.train.data import load_vocab
from life.run.life import Life

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\ruler_behavior_s2.json")

GROUPS = [
    ("的首都是", [("中国", "北京"), ("法国", "巴黎"), ("日本", "东京"),
                  ("德国", "柏林"), ("英国", "伦敦")]),
    ("爱吃", [("熊猫", "竹子"), ("老虎", "肉"), ("兔子", "草"), ("猫", "鱼")]),
]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def build(lr, error_scaled, online):
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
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
    ids = voc.encode(prefix)
    if not ids:
        return ""
    sc, sl, st = life.ctx, life.lib, life.tail
    life.lib = TorchLibrary(cfg.card_dim)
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
        life.ctx, life.lib, life.tail = sc, sl, st


def probe_all(life):
    facts = {}
    for tmpl, pairs in GROUPS:
        for subj, ans in pairs:
            facts[subj + tmpl] = (ans, gen_isolated(life, subj + tmpl))
    ctrl = {p: gen_isolated(life, p) for p in CTRL}
    return facts, ctrl


def teach(life, rounds):
    for _ in range(rounds):
        for tmpl, pairs in GROUPS:
            for subj, ans in pairs:
                ids = voc.encode(subj + tmpl + ans)
                na = len(voc.encode(subj + tmpl))
                if not ids or na >= len(ids):
                    continue
                toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
                mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
                life.perceive(toks, mask)


def score(facts):
    hit = sum(1 for k, (ans, out) in facts.items() if ans in out)
    disc = 0
    npair = 0
    for tmpl, pairs in GROUPS:
        outs = [facts.get(s + tmpl, ("", ""))[1] for s, _ in pairs]
        anss = [a for _, a in pairs]
        for i, (s, a) in enumerate(pairs):
            o = outs[i]
            if a in o and not any(anss[j] in o for j in range(len(pairs)) if j != i):
                disc += 1
        npair += len(pairs)
    same_max = Counter(o for _, o in facts.values()).most_common(1)[0][1] if facts else 0
    return hit, disc, npair, same_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    n_facts = sum(len(p) for _, p in GROUPS)
    res = {"checkpoint": str(CK), "vocab": voc.size,
           "premise_fix": "改用真训过会说通顺中文的 s2（此前用冒烟权重，输出乱码）",
           "n_facts": n_facts, "n_ctrl": len(CTRL), "rounds": a.rounds}
    for tag, es, lr, on in (("A 误差驱动", True, 2e-3, True),
                            ("B 等效小lr", False, 8.11e-5, True),
                            ("C 原样大lr", False, 2e-3, True),
                            ("D 不学零对照", True, 2e-3, False)):
        life = build(lr, es, on)
        f0, c0 = probe_all(life)
        h0, d0, npair, sm0 = score(f0)
        t0 = time.time()
        teach(life, a.rounds)
        f1, c1 = probe_all(life)
        h1, d1, _, sm1 = score(f1)
        changed = sum(1 for p in CTRL if c0[p] != c1[p])
        res[tag] = dict(hit_before=h0, hit_after=h1, disc_before=d0, disc_after=d1,
                        n_pairs=npair, same_answer_max_after=sm1,
                        ctrl_changed=changed, n_ctrl=len(CTRL),
                        online_steps=life.online_steps, seconds=round(time.time() - t0, 1),
                        facts_before={k: v[1] for k, v in f0.items()},
                        facts_after={k: v[1] for k, v in f1.items()})
        print(f"{tag}: 命中 {h0}→{h1}/{n_facts}  反事实可分 {d0}→{d1}/{npair}  "
              f"同答案最多 {sm1}  未教变化 {changed}/{len(CTRL)} ({time.time()-t0:.0f}s)", flush=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()