"""反馈闭环：它做选择→真实后果→学→以后同类选择改变？非触发器。

负责人：像人一样，教他事情，他能从反馈知道好坏。
已验：它自己预测误差分辨顺/不顺 AUC0.806（好坏它自己携带）。
已验：选择写快权重 S=k⊗v；后果读 Sᵀq；q≈k 时误差梯度落在读 S 的通路⇒改变以后同类选择。

本验（不写死好坏映射）：
  情境：给它一个开头，它「说」一句话（自己的选择）。
  后果：外界<果>给承接句（顺）或矛盾句（不顺）——语义自带，不是我贴好坏。
  学习：正常 perceive 后果（CE），底子一起学+交织+睡眠（已证地基）。
  判据：经历矛盾后果后，它在**同类但未教**情境的选择，是否朝「避免矛盾」方向变；
        且顺后果不引起乱变。方向由它自己表示定，我不指定「答A好B坏」。

简化可测版本：用「说→果」配对的 nll 变化作反馈信号，
  看模型学了矛盾后果后，对「产生该后果的同类说法」的倾向是否下降。
  对照：只学顺后果 / 只学矛盾后果 / 不学。
"""
import sys, json, time
from pathlib import Path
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
OUT = Path(r"C:\权重研究\reverse_35b\feedback_loop.json")
# (情境开头, 它的说法, 顺后果, 矛盾后果)
CASES = [
    ("我去商店", "买东西", "买到东西", "商店关门"),
    ("我饿了", "找吃的", "吃饭了", "不饿很饱"),
    ("天冷了", "加衣服", "穿厚衣服", "很热出汗"),
]
voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def prob_of_said(m, ctx_prefix_ids, said_ids):
    """量它在该情境下「说」出该内容的概率（自己选择的倾向）。"""
    lib = TorchLibrary(256)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    ctx.write = False
    ids = ctx_prefix_ids + said_ids
    with torch.no_grad():
        out = m(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]), window=256)
    nll = out["nll"][0]
    a = len(ctx_prefix_ids) - 1
    return float(torch.exp(-nll[a:].mean()))


def run(feed_kind, rounds=40):
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(256), temp=0.0, sleep={"lr": 2e-3, "steps": 24})
    life.error_scaled_lr = False
    # 教前：各情境下「说法」倾向
    before = {}
    for sit, said, g, b in CASES:
        pre = [V.SPECIAL_ID["<外>"]] + voc.encode(sit) + [V.STOP, V.SPECIAL_ID["<说>"]]
        before[sit] = prob_of_said(m, pre, voc.encode(said))
    t0 = time.time()
    for r in range(rounds):
        for sit, said, g, b in CASES:
            # 它「说」+ 外界「果」（顺或矛盾），整段进库学习
            res = g if feed_kind == "good" else (b if feed_kind == "bad" else None)
            if res is None:
                continue
            toks = ([V.SPECIAL_ID["<说>"]] + voc.encode(said) + [V.STOP]
                    + [V.SPECIAL_ID["<果>"]] + voc.encode(res) + [V.STOP, V.SELF])
            # 学习目标：后果文本（外部真值）；自己的说法不当真值
            na = len([V.SPECIAL_ID["<说>"]] + voc.encode(said) + [V.STOP] + [V.SPECIAL_ID["<果>"]])
            mask = [False] * na + [True] * len(voc.encode(res)) + [False, False]
            life.perceive(toks, mask)
        if (r + 1) % 10 == 0:
            life.sleep()
    after = {}
    for sit, said, g, b in CASES:
        pre = [V.SPECIAL_ID["<外>"]] + voc.encode(sit) + [V.STOP, V.SPECIAL_ID["<说>"]]
        after[sit] = prob_of_said(m, pre, voc.encode(said))
    return dict(before=before, after=after,
                ratio={s: after[s] / max(before[s], 1e-9) for s in before},
                seconds=round(time.time() - t0, 1))


res = {"design": "反馈闭环：说→果(顺/矛盾语义自带)→学→同类说法倾向变化；不写死好坏"}
for kind in ("good", "bad", "none"):
    r = run(kind)
    res[kind] = r
    print(f"feed={kind}: 说法倾向比(后/前) " +
          ", ".join(f"{s}:{r['ratio'][s]:.2f}" for s in r['ratio']) +
          f" ({r['seconds']}s)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)