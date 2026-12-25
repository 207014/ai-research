"""为什么它没学会把事实与语言分开存？——量查询侧的可分性。

负责人否决「格子分区」：那是条件触发器（我预先划片替它摆好答案位置）。
读代码确认：**格子由 k1/k2 半键按内容匹配选出**（memory.py:47-58），不是我指定
⇒ 「自己分」的机制本来就有。重叠 42% 说明**它还没学会分**，不是没有分的能力。

已量：半键本身区分度好（键间 |cos| 均值 0.10）。
故问题在**查询侧**：不同内容产生的查询若太像，就会选到同一批格子。

本测（纯观察，不预设任何分区）：
  1 取事实句与日常句，各算 PKM 查询 q
  2 量「事实类查询」与「日常类查询」的可分性（类内 vs 类间余弦）
  3 若类间 ≈ 类内 ⇒ 它的表示还没把两类分开 ⇒ 重叠是**表示问题**不是存储问题
  4 并量：教之后查询是否变得更可分（学习有没有在改善分离）
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.model import vocab as V
from life.train.data import load_vocab
from life.run.life import Life

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\query_separation.json")
FACTS = ["中国的首都是北京", "法国的首都是巴黎", "日本的首都是东京",
         "德国的首都是柏林", "英国的首都是伦敦",
         "熊猫爱吃竹子", "老虎爱吃肉", "兔子爱吃草", "猫爱吃鱼"]
DAILY = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
         "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def queries(m, texts):
    """收集每句在第一个 PKM 层的查询向量（末 token），独立状态。"""
    pkm = next(b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory))
    out = []
    for t in texts:
        ids = voc.encode(t)
        if not ids:
            continue
        lib = TorchLibrary(cfg.card_dim)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        box = {}
        hk = pkm.register_forward_pre_hook(lambda mo, inp, box=box: box.__setitem__("x", inp[0].detach()))
        with torch.no_grad():
            m(torch.tensor([ids]), ctx, window=256)
        hk.remove()
        x = box["x"].reshape(-1, cfg.d)
        q = pkm.qn(pkm.wq(x[-1:]).view(1, pkm.H, 2, cfg.pkm_dq // 2))
        out.append(q.detach().reshape(-1).numpy().astype(np.float64))
    return np.stack(out)


def sep(A, B):
    nz = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    An, Bn = nz(A), nz(B)
    intra = []
    for M in (An, Bn):
        C = M @ M.T
        np.fill_diagonal(C, np.nan)
        intra.append(float(np.nanmean(C)))
    inter = float((An @ Bn.T).mean())
    return dict(intra_fact=intra[0], intra_daily=intra[1], inter=inter,
                gap=float(np.mean(intra) - inter))


def build():
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    return m


m = build()
A0, B0 = queries(m, FACTS), queries(m, DAILY)
s0 = sep(A0, B0)
print("教前：", {k: round(v, 4) for k, v in s0.items()}, flush=True)

# 教 3 轮（与严尺子同口径）
life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0, sleep={"lr": 2e-3})
life.error_scaled_lr = False
for _ in range(3):
    for t in FACTS:
        ids = voc.encode(t)
        # 末 1-2 token 作目标（答案），前缀作上下文
        na = max(1, len(ids) - 2)
        toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
        mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
        life.perceive(toks, mask)
A1, B1 = queries(m, FACTS), queries(m, DAILY)
s1 = sep(A1, B1)
print("教后：", {k: round(v, 4) for k, v in s1.items()}, flush=True)
print(f"可分性 gap（类内−类间）：{s0['gap']:.4f} → {s1['gap']:.4f}", flush=True)
print("⇒ gap 增大=学习在改善分离；不变/减小=没学会分", flush=True)

res = dict(design="纯观察：格子由内容匹配选出，不预设分区；量查询侧可分性",
           before=s0, after=s1, gap_change=s1["gap"] - s0["gap"])
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)