"""目标：让 unseen 损失**低于起点**（正向收益），不只是少破坏。

已量（200拍语言，同数据同权重）：
  在线2e-3+睡2e-3 → Δ+0.929；在线2e-4+睡2e-3 → Δ+0.179；不学 → Δ0
更新次数：在线235 + 睡眠96（steps=24×4次）= 331，**睡眠占29%且仍用2e-3**
⇒ B档残余 +0.179 可疑来自睡眠侧。

四候选各有依据（非扫参）：
  1 两侧都用课程收敛值 2e-4
  2 在线再降10× 到 2e-5，隔离睡眠贡献
  3 两侧2e-4 + 睡更勤（每25拍，复习占比翻倍）
  4 在线2e-4 + 完全不睡（纯在线上限）
判据：unseen nats/字，**是否 < 起点 4.5432**。
"""
import sys, json, time, random, importlib
from pathlib import Path
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import VALIDATION
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.vocab import BPEVocab
from life.run.life import Life
from life.train.data import dialogue_turns
from life.tools.growth_curve import load_split, eval_docs, ROOT

_raise = importlib.import_module("life.tools.raise")
language_tick = _raise.language_tick

OUT = Path(r"C:\权重研究\reverse_35b\seek_positive_gain.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")
STEPS = 200

voc = BPEVocab.from_file(str(TOK))
split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
train_dlg = [d for d in split["live"]["dlg"] if len(dialogue_turns(d)) >= 2]
wit_dlg = split["witness"]["dlg"]

res = {"steps": STEPS, "goal": "unseen nats/字 < 起点（正向收益）",
       "known": {"online2e-3_sleep2e-3": 0.9286, "online2e-4_sleep2e-3": 0.1789,
                 "no_learn": 0.0},
       "update_counts": "在线235 + 睡眠96(steps24×4) = 331，睡眠占29%"}


def run(online_lr, sleep_lr, sleep_every):
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(torch.load(str(INIT), weights_only=True)["model"], strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), sleep={"lr": sleep_lr})

    def patched():
        for opt in life.opts:
            for g in opt.param_groups:
                g["lr"] = online_lr * g.get("lr_mult", 1.0)
    life._set_online_lr = patched
    rnd = random.Random(0)
    v0, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
    hist = {"0": round(v0, 4)}
    t0 = time.time()
    for step in range(1, STEPS + 1):
        language_tick(life, voc, train_dlg[rnd.randrange(len(train_dlg))])
        if sleep_every and step % sleep_every == 0:
            life.sleep()
        if step % 50 == 0:
            v, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
            hist[str(step)] = round(v, 4)
    return dict(history=hist, delta=round(hist[str(STEPS)] - hist["0"], 4),
                online_steps=life.online_steps, lib=life.lib.n,
                seconds=round(time.time() - t0, 1))


for tag, olr, slr, se in (("1 两侧2e-4", 2e-4, 2e-4, 50),
                          ("2 在线2e-5/睡2e-3", 2e-5, 2e-3, 50),
                          ("3 两侧2e-4+睡每25拍", 2e-4, 2e-4, 25),
                          ("4 在线2e-4 不睡", 2e-4, 2e-3, None)):
    r = run(olr, slr, se)
    res[tag] = r
    sign = "✅转正" if r["delta"] < 0 else "仍退化"
    print(f"{tag}: {r['history']} Δ{r['delta']:+.4f} {sign} ({r['seconds']}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)