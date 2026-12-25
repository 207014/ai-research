"""连续生命养育入口（完整成品）：统一核心 v2 串起时间接地+来源规则+在线学习+交错重放巩固+持久化。
像养人一样顺序喂经历（先A后B），睡眠复习旧的，测学新快（悟性）+不忘旧（防遗忘）。
用法：python -m life.core.nurture --out D:/研究/evidence/nurture_20261203 --steps 600
"""
import argparse
import json
import os
import random
import time

import torch

from life.core.config import CoreConfig
from life.core.model import CoreModel
from life.core.life import CoreLife
from life.core.curriculum import rule_episode
from life.model import vocab as V
from life.train.data import real_time_tokens


def build(out, lr=3e-3, wd=0.1, base=None, random_init=False):
    """base=None：随机初始化 + 历史配置（机制验证用，历史养成实验走这条）。
    base=<预训练输出目录>：**正式 pipeline（先学再冻）**——加载预训练权重 + 同一词表 → 冻字典 → 进生命阶段。
    base + random_init：**对照臂**——用预训练的同一配置与词表，但**不加载权重**（随机初始化），
      使「有没有预训练权重」成为唯一变量（否则配置差异与权重差异混在一起）。
    预训练与生命阶段必须共用同一词表（否则『认字坐标』对不上、课程符号走字节回退）。
    预训练用 --extra-chars 把课程符号强制入表。"""
    if base:
        # 有 bpe.json 则是 BPE 词表（语言预训练），否则是字符级（数学/机制验证）
        if os.path.exists(os.path.join(base, "bpe.json")):
            voc = V.BPEVocab.from_file(os.path.join(base, "vocab.json"))
        else:
            voc = V.Vocab(json.load(open(os.path.join(base, "vocab.json"), encoding="utf-8")))
        ck = torch.load(os.path.join(base, "base.pt"), weights_only=True)
        cfg = CoreConfig(**ck["cfg"])
        m = CoreModel(cfg)
        if not random_init:
            m.load_state_dict(ck["model"])
        m.freeze_base()          # 预训练学好的字典在此冻住（emb）；层按 cfg.n_lo 冻
        print(f"base {base} random_init={random_init}: vocab={voc.size} d={cfg.d} L={cfg.n_layers} "
              f"n_lo={cfg.n_lo} params={m.param_count()/1e6:.1f}M "
              f"可训={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.1f}M", flush=True)
    else:
        voc = V.Vocab.build("abcdefghXYZW→？。", 256)
        cfg = CoreConfig(vocab_size=voc.size, d=128, n_layers=4, heads=2, dk=64, dv=64,
                         n_lo=1, beta_max=2.0, chunk=32, use_mlp=True, ffn=256)
        m = CoreModel(cfg)
    return CoreLife(m, voc, lr=lr, wd=wd, seed=0, path=out, replay_steps=32), voc


def grounded_tick(life, voc, ids, targets):
    """一拍：现实时间接地 + 经历，来源规则只学外界答案+时间。"""
    tt = real_time_tokens(voc)
    W, T = V.SPECIAL_ID["<外>"], V.SPECIAL_ID["<时>"]
    toks = [T] + tt + [V.STOP, W] + ids + [V.STOP]
    mask = [False] + [True] * len(tt) + [False, False] + [False] * len(ids) + [False]
    off = len(tt) + 3
    for t in targets:
        mask[off + t] = True
    life.states = life.m.init_state(1)
    life.perceive(toks, mask)


@torch.no_grad()
def measure(life, voc, suffix, n=60, seed=999):
    rng = random.Random(seed)
    hit = 0
    for _ in range(n):
        ids, tg, _suf = rule_episode(voc, rng, 3, (suffix,), True)
        st = life.m.init_state(1)
        lg = life.predict(torch.tensor([ids[:-1]]), st)
        pred = lg[0].argmax(-1)
        hit += int(all(pred[t - 1].item() == ids[t] for t in tg[-5:]))
    return round(hit / n, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/研究/evidence/nurture_20261203")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--base", default=None,
                    help="预训练输出目录（含 base.pt + vocab.json）。给则走『先学再冻』正式 pipeline；不给则随机初始化。")
    ap.add_argument("--random-init", action="store_true",
                    help="与 --base 合用：用其配置与词表但**不加载权重**（对照臂，唯一变量=有没有预训练权重）。")
    a = ap.parse_args()
    torch.set_num_threads(14)
    os.makedirs(a.out, exist_ok=True)
    life, voc = build(a.out, base=a.base, random_init=a.random_init)
    rng = random.Random(0)
    log = []
    t0 = time.time()
    # 养A（追加X），学习中周期睡眠巩固
    for step in range(a.steps):
        ids, tg, _suf = rule_episode(voc, rng, 3, ("X",), True)
        grounded_tick(life, voc, ids, tg)
        if (step + 1) % 50 == 0:
            life.sleep()
    life.sleep()
    a1 = measure(life, voc, "X")
    log.append({"phase": "A_learned", "A": a1})
    print(f"学A后 A={a1} ({time.time()-t0:.0f}s)", flush=True)
    # 养B（追加Y），周期睡眠交错复习旧A
    for step in range(a.steps):
        ids, tg, _suf = rule_episode(voc, rng, 3, ("Y",), True)
        grounded_tick(life, voc, ids, tg)
        if (step + 1) % 50 == 0:
            life.sleep()
    life.sleep()
    b1 = measure(life, voc, "Y")
    a2 = measure(life, voc, "X")
    log.append({"phase": "B_learned", "B": b1, "A_retained": a2})
    print(f"学B后 B={b1} A保留={a2} ({time.time()-t0:.0f}s)", flush=True)
    life.save()
    json.dump({"log": log, "config": {"steps": a.steps}}, open(os.path.join(a.out, "nurture.json"), "w"), indent=1)
    print("DONE", log, flush=True)


if __name__ == "__main__":
    main()