"""养育入口（24 号流式稀疏学习的落地）：像教人一样持续喂经历，边活边学。

每一拍都带一路现实时间感知（北京时间，永不断）和经历并进同一个输入/学习口：
  <时>时间<止> + 经历
时间从外部真实时钟来、模型造不出，持续接地锚住内部，杜绝闭环空转放大噪声；时间本身也是可学感知。
经历里的内容/答案是学习目标（masked CE），结构 token 只当上下文。在线学习 + 定期睡眠共用同一学习函数。

负责人定的教法（2026-12-02）：一个个喂，不混（先语言后数学，后面可用语言教数学）。
分开喂必须配睡眠跨全库复习旧的（pick_replay 按年龄抽全库），防顺序遗忘——架构已带。
  --subject language  对话经历（语言=理解，长线，量 unseen nats/字）
  --subject math      带步骤算术（数学=计算推理，可验证，量答案级 exact-match）
用法：python -m life.tools.raise --subject language --out D:/研究/evidence/raise_lang_20261202 --steps 200
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from life.model import vocab as V
from life.model.config import VALIDATION
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.run.life import Life
from life.train.data import real_time_tokens, dialogue_turns
from life.train.stages import arithmetic_stream, _eval_exact, _make_episode, rule_induction_stream
from life.tools.growth_curve import load_split, doc_tokens, eval_docs, ROOT

TOK = "checkpoints/tokenizer/vocab.json"
INIT = "D:/研究/evidence/growth_20261202_fixed/pretrained/weights.pt"


def log(*a):
    print(*a, flush=True)


def math_tick(life, voc, make, rng):
    """一拍数学经历：时间感知 + 一道带步骤算术，答案是学习目标，时间也学。"""
    ids, targets = make(rng)
    tt = real_time_tokens(voc)
    W, T = V.SPECIAL_ID["<外>"], V.SPECIAL_ID["<时>"]
    toks = [T] + tt + [V.STOP, W] + ids + [V.STOP, V.SELF]
    mask = [False] + [True] * len(tt) + [False, False] + [False] * len(ids) + [False, False]
    off = len(tt) + 3
    for t in targets:
        mask[off + t] = True
    life.perceive(toks, mask)


def language_tick(life, voc, d):
    """一拍语言经历：时间感知 + 一段对话。对话内容（外部训练范例）是学习目标，结构 token 当上下文。"""
    tt = real_time_tokens(voc)
    dlg = doc_tokens(d, voc, True)
    toks = [V.SPECIAL_ID["<时>"]] + tt + [V.STOP] + dlg
    mask = [False] + [True] * len(tt) + [False] + [V.is_content(i) for i in dlg]
    life.perceive(toks, mask)


def composition_tick(life, voc, rng, k_study=3, max_nd=2, offsets=(0, 1, 2)):
    """一拍组合经历（26 §3.2）：时间感知 + 一个规则归纳 episode（k study + 1 query）。
    只有 query 答案是学习目标（study 当前缀上下文，mask=False），时间也学。offset 潜规则不在词面，须从 study 归纳。"""
    ids, targets, _ = _make_episode(voc, rng, k_study, max_nd, offsets)
    tt = real_time_tokens(voc)
    W, T = V.SPECIAL_ID["<外>"], V.SPECIAL_ID["<时>"]
    toks = [T] + tt + [V.STOP, W] + ids + [V.STOP, V.SELF]
    mask = [False] + [True] * len(tt) + [False, False] + [False] * len(ids) + [False, False]
    off = len(tt) + 3
    for t in targets:
        mask[off + t] = True
    life.perceive(toks, mask)


@torch.no_grad()
def measure_math(m, voc, seed, max_nd=3, T=128, n_windows=8, B=2):
    wi = arithmetic_stream(voc, n_tokens=4096, max_nd=max_nd)
    em, n = _eval_exact(m, wi, T, n_windows, B, seed=seed, window=256)
    return em, n


@torch.no_grad()
def measure_composition(m, voc, seed, k_study=3, max_nd=2, exam_offsets=(3,), T=128, n_windows=8, B=2):
    """held-out 正迁移：结构同(add_offset)/表面异(新操作数)/参数异(exam_offsets 未在训练出现)。量 query 答案级 exact-match。"""
    wi = rule_induction_stream(voc, n_tokens=4096, k_study=k_study, max_nd=max_nd, offsets=exam_offsets)
    em, n = _eval_exact(m, wi, T, n_windows, B, seed=seed, window=256)
    return em, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=["language", "math", "composition"], default="language")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--sleep-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--T", type=int, default=128, help="数学每拍算术流 token 数")
    ap.add_argument("--max-nd", type=int, default=2, help="数学练习位数")
    ap.add_argument("--exam-seed", type=int, default=7777)
    ap.add_argument("--exam-nd", type=int, default=3, help="数学考卷位数（没练过，防背答案）")
    ap.add_argument("--k-study", type=int, default=3, help="组合：每 episode study 句数")
    ap.add_argument("--train-offsets", default="0,1,2", help="组合：训练潜规则 offset（逗号分隔）")
    ap.add_argument("--exam-offsets", default="3", help="组合：held-out 考卷 offset（未在训练出现）")
    ap.add_argument("--eval-docs", type=int, default=60, help="语言评测见证对话篇数")
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--fresh", action="store_true", help="不加载预训练，从零养")
    a = ap.parse_args()
    torch.set_num_threads(14)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    voc = BPEVocab.from_file(TOK)
    m = LifeModel(VALIDATION, voc.end_ids)
    if not a.fresh:
        m.load_state_dict(torch.load(a.init, weights_only=True)["model"], strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), window=256, temp=0.5, seed=7,
                path=str(out), sleep=dict(steps=6, rep_len=256, lr=2e-3))
    rnd = random.Random(42)
    t0 = time.time()

    if a.subject == "math":
        make = arithmetic_stream(voc, n_tokens=a.T, max_nd=a.max_nd)
        metric = "exact_match"
        v0, n0 = measure_math(m, voc, a.exam_seed, a.exam_nd)
        log(f"initial {metric} {v0:.4f} ({n0} answers, nd<={a.exam_nd})")
        hist = [{"step": 0, metric: v0, "n": n0}]
        for step in range(1, a.steps + 1):
            math_tick(life, voc, make, rnd)
            if step % a.sleep_every == 0:
                life.sleep()
            if step % a.eval_every == 0 or step == a.steps:
                v, n = measure_math(m, voc, a.exam_seed, a.exam_nd)
                hist.append({"step": step, metric: v, "n": n, "lib": life.lib.n,
                             "online_steps": life.online_steps, "sec": round(time.time() - t0, 1)})
                log(f"step {step} {metric} {v:.4f} ({n}) lib {life.lib.n} {time.time()-t0:.0f}s")
    elif a.subject == "composition":
        train_off = tuple(int(x) for x in a.train_offsets.split(","))
        exam_off = tuple(int(x) for x in a.exam_offsets.split(","))
        metric = "exact_match"
        v0, n0 = measure_composition(m, voc, a.exam_seed, a.k_study, a.max_nd, exam_off)
        log(f"initial {metric} {v0:.4f} ({n0} answers, held-out offset {exam_off})")
        hist = [{"step": 0, metric: v0, "n": n0}]
        for step in range(1, a.steps + 1):
            composition_tick(life, voc, rnd, a.k_study, a.max_nd, train_off)
            if step % a.sleep_every == 0:
                life.sleep()
            if step % a.eval_every == 0 or step == a.steps:
                v, n = measure_composition(m, voc, a.exam_seed, a.k_study, a.max_nd, exam_off)
                hist.append({"step": step, metric: v, "n": n, "lib": life.lib.n,
                             "online_steps": life.online_steps, "sec": round(time.time() - t0, 1)})
                log(f"step {step} {metric} {v:.4f} ({n}) lib {life.lib.n} {time.time()-t0:.0f}s")
    else:
        split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
        train_dlg = [d for d in split["live"]["dlg"] if len(dialogue_turns(d)) >= 2]
        wit_dlg = split["witness"]["dlg"]
        if not train_dlg:
            raise SystemExit("没有可用对话训练数据")
        metric = "nats_per_char"
        v0, c0 = eval_docs(m, voc, wit_dlg, True, max_docs=a.eval_docs)
        log(f"initial {metric} {v0:.4f} ({c0} chars, {len(wit_dlg)} witness dlg)")
        hist = [{"step": 0, metric: v0, "chars": c0}]
        for step in range(1, a.steps + 1):
            language_tick(life, voc, train_dlg[rnd.randrange(len(train_dlg))])
            if step % a.sleep_every == 0:
                life.sleep()
            if step % a.eval_every == 0 or step == a.steps:
                v, c = eval_docs(m, voc, wit_dlg, True, max_docs=a.eval_docs)
                hist.append({"step": step, metric: v, "chars": c, "lib": life.lib.n,
                             "online_steps": life.online_steps, "sec": round(time.time() - t0, 1)})
                log(f"step {step} {metric} {v:.4f} lib {life.lib.n} {time.time()-t0:.0f}s")

    life.save()
    json.dump({"subject": a.subject, "initial": hist[0][metric], "history": hist,
               "config": {"steps": a.steps, "subject": a.subject}},
              open(out / "raise_log.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log("DONE", hist[-1])


if __name__ == "__main__":
    main()
