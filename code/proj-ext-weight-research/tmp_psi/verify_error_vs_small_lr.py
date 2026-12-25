"""决定性对照：误差驱动 vs **同等总改动量的恒定小 lr**。

问题：误差驱动 (nll/lnV)^8 把步长压到 lr 的 1.4%（nll 6.09→系数0.014），
总改动量降到原样的 0.0406 倍 ⇒ 等效恒定 lr ≈ 8.11e-5。
所以「退化减 95%」可能主要来自「几乎不学」，而非「该改才改」。

必须分辨：两档总改动量相当，只有一档按误差分配。
  A 误差驱动（默认 lr 2e-3，(nll/lnV)^8）
  B 恒定 lr 8.11e-5（算出的等效值），不看误差
判据：unseen nats/字 Δ。**若 A 明显优于 B ⇒ 误差分配本身有价值；若相当 ⇒ 只是少改。**
同时报实际总改动量，确认两档可比。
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
from life.run.life import Life
from life.run.sleep import upper_params
from life.train.data import dialogue_turns
from life.tools.growth_curve import load_split, eval_docs, ROOT

_raise = importlib.import_module("life.tools.raise")
language_tick = _raise.language_tick

OUT = Path(r"C:\权重研究\reverse_35b\error_vs_small_lr.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")
STEPS = 200
EQ_LR = 8.11e-5      # 由实测总改动量比 0.0406 × 2e-3 算出

voc = BPEVocab.from_file(str(TOK))
split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
train_dlg = [d for d in split["live"]["dlg"] if len(dialogue_turns(d)) >= 2]
wit_dlg = split["witness"]["dlg"]


def run(error_scaled, base_lr):
    m = LifeModel(VALIDATION, voc.end_ids)
    sd = torch.load(str(INIT), weights_only=True)["model"]
    m.load_state_dict(sd, strict=True)
    ref = {n: p.detach().clone() for n, p in m.named_parameters()}
    life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), sleep={"lr": base_lr})
    life.error_scaled_lr = error_scaled

    def setlr():
        for opt in life.opts:
            for g in opt.param_groups:
                g["lr"] = base_lr * g.get("lr_mult", 1.0)
    life._set_online_lr = setlr
    rnd = random.Random(0)
    v0, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
    hist = {"0": round(v0, 4)}
    t0 = time.time()
    for step in range(1, STEPS + 1):
        language_tick(life, voc, train_dlg[rnd.randrange(len(train_dlg))])
        if step % 50 == 0:
            life.sleep()
            v, _ = eval_docs(m, voc, wit_dlg, True, max_docs=20)
            hist[str(step)] = round(v, 4)
    moved = sum(float((p.detach() - ref[n]).norm()) ** 2
                for n, p in m.named_parameters()) ** 0.5
    return dict(history=hist, delta=round(hist[str(STEPS)] - hist["0"], 4),
                total_param_move=round(moved, 4),
                online_steps=life.online_steps, seconds=round(time.time() - t0, 1))


res = {"steps": STEPS, "equivalent_lr": EQ_LR,
       "question": "误差分配本身有价值，还是只是少改？",
       "criterion": "两档总改动量相当时比 Δ"}
for tag, es, lr in (("A 误差驱动 lr2e-3", True, 2e-3),
                    (f"B 恒定 lr{EQ_LR}", False, EQ_LR)):
    r = run(es, lr)
    res[tag] = r
    print(f"{tag}: Δ{r['delta']:+.4f} 总改动 {r['total_param_move']:.4f} "
          f"hist={r['history']} ({r['seconds']}s)", flush=True)

a, b = res["A 误差驱动 lr2e-3"], res[f"B 恒定 lr{EQ_LR}"]
res["move_ratio_A_over_B"] = round(a["total_param_move"] / max(b["total_param_move"], 1e-9), 4)
res["verdict"] = ("误差分配有价值" if a["delta"] < b["delta"] - 0.01
                  else "两档相当⇒只是少改" if abs(a["delta"] - b["delta"]) <= 0.01
                  else "误差分配更差")
print("总改动比 A/B =", res["move_ratio_A_over_B"], "判定:", res["verdict"], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)