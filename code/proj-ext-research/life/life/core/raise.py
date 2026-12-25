"""统一核心养育/组合实验：融 CoT+压缩(权重衰减)+组合课程进律，跑模型看组合迁移。
held-out 规则参数（训练 X/Y → 测 Z/W）测真归纳。对照 CoT vs 无 CoT。诚实报，不冒充。
用法：python -m life.core.raise --steps 800 --out D:/研究/evidence/core_compose_20261203
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from life.core.config import CoreConfig
from life.core.model import CoreModel
from life.core.life import CoreLife
from life.core.curriculum import rule_episode, rule_stream, WORDS
from life.model import vocab as V


def make_vocab():
    return V.Vocab.build("abcdefghXYZW→？。", 256)


def build(voc, wd=0.1, lr=3e-3):
    cfg = CoreConfig(vocab_size=voc.size, d=128, n_layers=4, heads=2, dk=64, dv=64,
                     n_lo=1, hl_base=4.0, beta_max=2.0, chunk=32)
    m = CoreModel(cfg)
    life = CoreLife(m, voc, lr=lr, wd=wd, seed=0)
    return life


def train(life, voc, steps, cot, suffixes=("X", "Y"), k_study=3, seed=0):
    rng = random.Random(seed)
    for _ in range(steps):
        ids, targets, _ = rule_episode(voc, rng, k_study, suffixes, cot)
        mask = [False] * len(ids)
        for t in targets:
            mask[t] = True
        life.states = life.m.init_state(1)        # 每 episode 独立任务（MLC 式），权重跨 episode 学
        life.perceive(ids, mask)


@torch.no_grad()
def measure(life, voc, suffixes, cot, k_study=3, n=120, seed=999):
    """held-out 规则参数答案级 EM（一个答案 token 全对才算对）。"""
    rng = random.Random(seed)
    m = life.m
    hit = tot = 0
    suffix_hit = suffix_tot = 0
    for _ in range(n):
        ids, targets, suf = rule_episode(voc, rng, k_study, suffixes, cot)
        x = torch.tensor([ids[:-1]])
        y = torch.tensor([ids[1:]])
        st = m.init_state(1)
        lg = life.predict(x, st)
        pred = lg[0].argmax(-1)
        # targets 是 ids 空间下标；预测位置 = t-1
        runs = []
        for t in targets:
            p = t - 1
            if runs and p == runs[-1][-1] + 1:
                runs[-1].append(p)
            else:
                runs.append([p])
        for r in runs:
            tot += 1
            hit += int(all(pred[p].item() == ids[p + 1] for p in r))
        if cot:
            # 中间符号（suffix）发射对不对：答案第一个 token
            p0 = targets[0] - 1
            suffix_tot += 1
            suffix_hit += int(pred[p0].item() == ids[targets[0]])
    return {"em": round(hit / max(tot, 1), 4), "n": tot,
            "suffix_em": round(suffix_hit / max(suffix_tot, 1), 4) if cot else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--out", default="D:/研究/evidence/core_compose_20261203")
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    torch.set_num_threads(14)
    os.makedirs(a.out, exist_ok=True)
    voc = make_vocab()
    out = {"config": {"steps": a.steps, "wd": a.wd}, "arms": {}}
    t0 = time.time()
    for seed in [int(s) for s in a.seeds.split(",")]:
        for cot in (False, True):
            tag = f"cot{int(cot)}_seed{seed}"
            life = build(voc, wd=a.wd)
            train(life, voc, a.steps, cot, seed=seed)
            held = measure(life, voc, ("Z", "W"), cot, seed=999 + seed)
            train_em = measure(life, voc, ("X", "Y"), cot, seed=999 + seed)
            out["arms"][tag] = {"heldout": held, "train": train_em, "sec": round(time.time() - t0, 1)}
            print(tag, "heldout", held, "train", train_em, flush=True)
    json.dump(out, open(os.path.join(a.out, "compose.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()