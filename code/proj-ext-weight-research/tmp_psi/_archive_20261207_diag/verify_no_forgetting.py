"""验证根治：课程续训时旧课会不会塌。同一把尺子的中文见证损失作判据。

改动：life/train/train.py 加 protect_lower（默认 True），用架构已有的
      sleep.upper_params + only_grad —— 与在线学习同一范围（冻 emb/fnorm/建卡头/前 n_lo 层）。
      实测冻住 26.4% 参数（3.36M / 12.74M）。

对照：同一 checkpoint、同一新课数据、同一步数，只切 protect_lower。
判据：**旧课中文见证损失的变化**（不是总 loss）。README 已量：s2 中文 3.82 是该线最低。

checkpoint 兼容：s2 缺 pos_w（后加的位置融合权重，零初始化=起步等于没借，
              见 model.py:145 注释），补 0 不改变旧行为。
"""
import sys, json, time, random
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model import vocab as V
from life.train.data import load_texts, load_vocab, make_stream
from life.train.train import StreamSource, train
from life.train import stages

ROOT = "D:/语料/四类预训练语料_最终整理"
CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\no_forgetting_check.json")
STEPS = 600          # 加长看趋势：是持续塌还是趋于稳定
T, B = 128, 2

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = torch.load(str(CK / "weights.pt"), weights_only=True)["model"]


def fresh():
    m = LifeModel(cfg, voc.end_ids)
    s = dict(sd)
    if "pos_w" not in s:
        s["pos_w"] = torch.zeros(())      # 零=起步等于没借，不改旧行为
    m.load_state_dict(s, strict=True)
    return m.eval()


# 中文见证集（旧课能力的尺子）
tr, wi = load_texts(ROOT, ("01_中文语料",), limit=3000)
print("语料", len(tr), "见证", len(wi), flush=True)
wit_ids = []
for t_ in wi[:40]:
    ids = voc.encode(t_ if isinstance(t_, str) else str(t_))
    if len(ids) > 8:
        wit_ids.append(ids[:256])
print("见证段", len(wit_ids), flush=True)


def zh_loss(m):
    """中文见证损失：与 ruler 同口径（masked CE 的平均 nll）。"""
    m.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for ids in wit_ids:
            lib = TorchLibrary(cfg.card_dim)
            ctx = m.new_ctx(1, [lib], identity=[[]])
            x = torch.tensor([ids[:-1]])
            y = torch.tensor([ids[1:]])
            out = m(x, ctx, targets=y, window=256)
            nll = out["nll"]
            tot += float(nll.sum()); cnt += nll.numel()
    return tot / max(cnt, 1)


# 新课：事实课（阶段3），与 s3b 同一门
make3, ev3 = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=3000)

res = {"steps": STEPS, "checkpoint": str(CK), "n_witness": len(wit_ids),
       "change": "train.py protect_lower 用 sleep.upper_params（冻26.4%参数）"}

for tag, protect in (("全量更新(原样)", False), ("只上层(根治)", True)):
    m = fresh()
    before = zh_loss(m)
    t0 = time.time()
    train(m, StreamSource(make3, B=B, seed=1), T=T, steps=STEPS,
          lr=2e-3, log=0, use_teacher=True, protect_lower=protect)
    after = zh_loss(m)
    res[tag] = dict(zh_before=round(before, 4), zh_after=round(after, 4),
                    delta=round(after - before, 4), seconds=round(time.time() - t0, 1))
    print(f"{tag}: 中文损失 {before:.4f} → {after:.4f}  Δ{after-before:+.4f}  ({time.time()-t0:.0f}s)", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)