"""现行路线（连续生命循环）退化的受控诊断：只改在线学习率，其余全同。

已量现状（raise.py 原样，语言 200 拍）：
  unseen nats/字 4.6047 → 5.2311 → 5.5728 → 5.6880 → 5.6414（越学越差 +1.04）
  online_steps 每 50 拍仅约 56 次；库 0→2367 条。

可疑点（读代码）：life.py:149 _set_online_lr 直接把 lr 设成 sleeper.lr（默认 2e-3），
  **在线没有余弦衰减**（课程训练那边有 set_lr）。每拍全速改上层，可能持续破坏预训练表示。
  但这只是可疑，必须对照。

对照：同初始权重 / 同对话数据 / 同 200 拍 / 同睡眠节奏，只改在线 lr。
判据：unseen nats/字（越低越好），与 README 同口径（eval_docs）。
"""
import sys, json, time, random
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
import importlib
_raise = importlib.import_module("life.tools.raise")
language_tick = _raise.language_tick

OUT = Path(r"C:\权重研究\reverse_35b\online_lr_diagnosis.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")
STEPS, SLEEP_EVERY = 200, 50

voc = BPEVocab.from_file(str(TOK))
split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
train_dlg = [d for d in split["live"]["dlg"] if len(dialogue_turns(d)) >= 2]
wit_dlg = split["witness"]["dlg"]
print("训练对话", len(train_dlg), "见证", len(wit_dlg), flush=True)

res = {"steps": STEPS, "sleep_every": SLEEP_EVERY,
       "baseline_asis": {"0": 4.6047, "50": 5.2311, "100": 5.5728, "150": 5.6880, "200": 5.6414},
       "suspect": "life.py:149 在线 lr 固定=sleeper.lr，无余弦衰减",
       "criterion": "unseen nats/字，eval_docs 同口径"}

for lr, online in ((2e-3, True), (2e-4, True), (2e-3, False)):
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(torch.load(str(INIT), weights_only=True)["model"], strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim),
                sleep={"lr": lr}, online=online)
    rnd = random.Random(0)
    hist = {}
    v0, c0 = eval_docs(m, voc, wit_dlg, True, max_docs=20)
    hist["0"] = round(v0, 4)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        language_tick(life, voc, train_dlg[rnd.randrange(len(train_dlg))])
        if step % SLEEP_EVERY == 0:
            life.sleep()
            v, c = eval_docs(m, voc, wit_dlg, True, max_docs=20)
            hist[str(step)] = round(v, 4)
    res[f"lr={lr} online={online}"] = dict(history=hist, online_steps=life.online_steps,
                           lib=life.lib.n, seconds=round(time.time() - t0, 1))
    print(f"lr={lr} online={online}: {hist}  online_steps={life.online_steps} ({time.time()-t0:.0f}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)