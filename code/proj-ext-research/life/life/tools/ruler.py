"""一把尺子：给任意一个课程 checkpoint，量同一套六个数。每轮训练前后都拿它量，数字才能互相对。

  zh_loss     中文见证损失（阶段1/2 的验收数；越低越好，随机 = ln 词表 ≈ 8.59）
  fact_acc    事实远召回答案准确率（阶段3；事实在 512 token 外，必须翻库）
  arith_em    带步骤算术 exact-match（阶段4；整道答案全对才算对）
  life_late   生活后半生选对臂比例（阶段5；评测时不带老师）
  fmt_rate    续写一段没见过的文章时，前 40 个 token 里格式记号（<果><体><自><动>…）占的比例。
              纯文章模型应接近 0；它只会"过日子"时接近 1。
  n_*         各指标的样本量（样本太小的数不要信）

用法：python -m life.tools.ruler checkpoints/s5_d256.pt [more ckpts...]
      加 --skip-life 可跳过最慢的生活评测。只读，不写任何 checkpoint。
"""
import argparse
import random
import sys

import torch

from life.model import vocab as V
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.train import stages
from life.train.data import load_texts, load_vocab, make_stream
from life.train.train import StreamSource

ROOT = "D:/语料/四类预训练语料_最终整理"


def load(ck):
    """按 checkpoint 自带的词表建模型并严格加载。宽度写死 256：这把尺子只量 S0。"""
    voc = load_vocab(ck.rstrip("/\\") + "/vocab.json")
    cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768, window_max=256,
                 window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(torch.load(ck.rstrip("/\\") + "/weights.pt", weights_only=True)["model"], strict=True)
    return m.eval(), voc, cfg


@torch.no_grad()
def zh_loss(m, voc, cfg, wi_texts, n=8):
    src = StreamSource(make_stream(wi_texts, voc), B=2, seed=99)
    ctx = m.new_ctx(2, [TorchLibrary(cfg.card_dim) for _ in range(2)])
    ls = []
    for _ in range(n):
        x, y, _ = src.next(256)
        ls.append(m(x, ctx, targets=y, window=256)["loss"].item())
    return sum(ls) / len(ls), n * 512


@torch.no_grad()
def fmt_rate(m, voc, cfg, wi_texts, n_prompts=12, n_new=40):
    """贪心续写（每个生成的 token 喂回作下一步输入）。返回前 n_new 个 token 里格式记号的比例。"""
    fmt_ids = set(range(V.N_SPECIAL))
    rnd = random.Random(11)
    docs = [t for t in wi_texts if len(t) > 300]
    rates = []
    for t in rnd.sample(docs, min(n_prompts, len(docs))):
        ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim)])
        lg = m(torch.tensor([voc.encode(t[:120])]), ctx, window=256)["logits"][0, -1]
        out = []
        for _ in range(n_new):
            nxt = int(lg.argmax())
            out.append(nxt)
            lg = m(torch.tensor([[nxt]]), ctx, window=256)["logits"][0, -1]
        rates.append(sum(i in fmt_ids for i in out) / len(out))
    return sum(rates) / len(rates), len(rates) * n_new


def measure(ck, cache, with_life=True):
    m, voc, cfg = load(ck)
    r = {}
    if "wi" not in cache:
        _, wi = load_texts(ROOT, ["01_中文语料"], limit=20000)
        _, ev3 = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=20000)
        cache["wi"], cache["ev3"] = wi, ev3
    r["zh_loss"], r["n_zh"] = zh_loss(m, voc, cfg, cache["wi"])
    f = cache["ev3"](m, n_windows=24, B=2)
    r["fact_acc"], r["n_fact"] = f["answer_acc"], f["n_targets"]
    a = stages.stage4(voc)[1](m, n_windows=24, B=2, T=256)
    r["arith_em"], r["n_arith"] = a["exact_match"], a["n_answers"]
    r["fmt_rate"], r["n_fmt"] = fmt_rate(m, voc, cfg, cache["wi"])
    if with_life:
        l = stages.stage5(voc)[1](m, n_lives=12, temp=0.3, max_len=16)
        r["life_late"], r["n_life"] = l["late_best_rate"], l["n_actions"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--skip-life", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(14)
    cache, rows = {}, []
    for ck in a.ckpts:
        r = measure(ck, cache, with_life=not a.skip_life)
        rows.append((ck, r))
        print("measured", ck.replace("\\", "/").split("/")[-1], flush=True)
    print("\n%-16s %8s %9s %9s %10s %9s" % ("checkpoint", "zh_loss", "fact_acc", "arith_em", "life_late", "fmt_rate"))
    print("%-16s %8s %9s %9s %10s %9s" % ("", "(low=better)", "", "", "(late best)", "(fmt junk)"))
    for ck, r in rows:
        name = ck.replace("\\", "/").rstrip("/").split("/")[-1]
        life = ("%.3f" % r["life_late"]) if "life_late" in r else "  -  "
        print("%-16s %8.3f %9.3f %9.3f %10s %9.3f" % (name, r["zh_loss"], r["fact_acc"], r["arith_em"], life, r["fmt_rate"]))
    print("\nsample sizes (last ckpt):", {k: v for k, v in rows[-1][1].items() if k.startswith("n_")})


if __name__ == "__main__":
    main()
