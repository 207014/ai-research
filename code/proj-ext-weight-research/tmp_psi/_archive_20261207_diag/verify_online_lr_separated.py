"""分离在线 lr 与睡眠 lr——上一轮把两者一起降了，是混淆。

读代码确认：life.py:152 在线 `_set_online_lr` 用 sleeper.lr；make_opt 也用 sleeper.lr。
⇒ 上一轮降 lr 同时削弱了睡眠复习，无法归因。

结构性差异（已算）：课程训练 set_lr 有余弦+warmup，3000步末期降到 2e-4（base 的 1/10）；
在线全程恒定 2e-3，相当于一辈子在「最热」阶段。2e-4 正是课程收敛时用的值。

本轮：在线 lr 独立可设，睡眠 lr 固定 2e-3 不变。四档：
  A 在线2e-3 / 睡眠2e-3（原样）
  B 在线2e-4 / 睡眠2e-3（只降在线）
  C 在线2e-3 / 睡眠2e-3 但不睡（看睡眠贡献）
  D online=False（零对照，量具）
判据：unseen nats/字；同时报 d_old 若能取到。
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

OUT = Path(r"C:\权重研究\reverse_35b\online_lr_separated.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")
STEPS, SLEEP_EVERY = 200, 50

voc = BPEVocab.from_file(str(TOK))
split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
train_dlg = [d for d in split["live"]["dlg"] if len(dialogue_turns(d)) >= 2]
wit_dlg = split["witness"]["dlg"]

res = {"steps": STEPS, "note": "在线 lr 与睡眠 lr 分离；上一轮两者同降是混淆",
       "structural": "课程训练末期 lr=2e-4（base 1/10），在线全程 2e-3 无衰减"}


def run(online_lr, sleep_lr, do_sleep, online=True):
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(torch.load(str(INIT), weights_only=True)["model"], strict=True)
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim),
                sleep={"lr": sleep_lr}, online=online)
    # 在线 lr 独立：包住 _set_online_lr，只改在线那一步的 lr
    orig = life._set_online_lr

    def patched():
        for opt in life.opts:
            for g in opt.param_groups:
                g["lr"] = online_lr * g.get("lr_mult", 1.0)
    life._set_online_lr = patched
    rnd = random.Random(0)
    hist = {}
    v0, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
    hist["0"] = round(v0, 4)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        language_tick(life, voc, train_dlg[rnd.randrange(len(train_dlg))])
        if do_sleep and step % SLEEP_EVERY == 0:
            life.sleep()
        if step % SLEEP_EVERY == 0:
            # 睡眠后把 lr 恢复成在线值（sleep 内部会重设 opts）
            v, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
            hist[str(step)] = round(v, 4)
    return dict(history=hist, online_steps=life.online_steps, lib=life.lib.n,
                seconds=round(time.time() - t0, 1))


for tag, olr, slr, ds, on in (("A 原样 在线2e-3/睡2e-3", 2e-3, 2e-3, True, True),
                              ("B 只降在线 2e-4/睡2e-3", 2e-4, 2e-3, True, True),
                              ("C 在线2e-3 不睡", 2e-3, 2e-3, False, True),
                              ("D 不学(零对照)", 2e-3, 2e-3, True, False)):
    r = run(olr, slr, ds, on)
    res[tag] = r
    print(f"{tag}: {r['history']} online_steps={r['online_steps']} ({r['seconds']}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)