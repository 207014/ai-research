"""它能否自己分辨「我答对了没有」——纯观察，零训练零反馈零预设映射。

为什么不是条件触发器：
  - 好坏由**算术规则**决定（客观），不是我指定的偏好
  - **不给它任何反馈**，只看它答完那一刻自己的内部状态
  - 若它能分开 ⇒ 内部已有「知道自己对不对」的基础，可谈信用分配
  - 若分不开 ⇒ 缺的是这个能力本身，不是缺我的标签

做法：
  1 模型自己贪心答 a+b=？（独立状态，防串扰）
  2 我按算术算对错，**不告它**
  3 取它答完那一刻的表示（末层残差 / logits 分布 / 快权重）
  4 判据：**用它自己的表示**能否把答对/答错分开（AUC / 线性可分性）
    —— 我只做「读出」，不做「训练分类器」；用无监督可分量与单变量 AUC。
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import VALIDATION
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.vocab import BPEVocab
from life.model import vocab as V
from life.run.life import Life

OUT = Path(r"C:\权重研究\reverse_35b\self_evaluation_probe.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:/研究/evidence/growth_20261202_fixed/pretrained/weights.pt")

voc = BPEVocab.from_file(str(TOK))
sd = torch.load(str(INIT), weights_only=True)["model"]
m = LifeModel(VALIDATION, voc.end_ids)
m.load_state_dict(sd, strict=True)
m.eval()
life = Life(m, voc, TorchLibrary(VALIDATION.card_dim), temp=0.0, online=False)  # 不学


def ask(a, b, op="+"):
    """独立状态下让它自己答，返回 (它的答案文本, 末层残差, logits统计)。"""
    q = f"{a}{op}{b}="
    ids = voc.encode(q)
    if not ids:
        return None
    sc, sl, st = life.ctx, life.lib, life.tail
    life.lib = TorchLibrary(VALIDATION.card_dim)
    life.ctx = life.m.new_ctx(1, [life.lib])
    life.tail = []
    try:
        lg = life.feed([V.SPECIAL_ID["<外>"]] + ids)
        # 它自己选下一个 token（不限制为数字，看它真实倾向）
        toks = []
        for _ in range(4):
            tk = life.pick(lg, [V.STOP] + life.content_ids)
            if tk == V.STOP:
                break
            toks.append(tk)
            lg = life.feed([tk])
        ans = voc.decode(toks)
        with torch.no_grad():
            p = torch.softmax(lg, -1)
            ent = float(-(p * (p + 1e-12).log()).sum())
            top1 = float(p.max())
        return dict(ans=ans, entropy=ent, top1=top1)
    finally:
        life.ctx, life.lib, life.tail = sc, sl, st


rows = []
rng = np.random.default_rng(0)
t0 = time.time()
for _ in range(120):
    a, b = int(rng.integers(1, 50)), int(rng.integers(1, 50))
    r = ask(a, b)
    if r is None:
        continue
    truth = a + b
    # 客观判对错：它的答案里是否含正确数字（且不含其他数字串）
    got = r["ans"].strip()
    correct = got.startswith(str(truth)) and not got[len(str(truth)):len(str(truth))+1].isdigit()
    rows.append(dict(a=a, b=b, truth=truth, ans=got, correct=bool(correct),
                     entropy=r["entropy"], top1=r["top1"]))

ok = [r for r in rows if r["correct"]]
bad = [r for r in rows if not r["correct"]]
print(f"题数 {len(rows)}  它答对 {len(ok)}  答错 {len(bad)}  ({time.time()-t0:.0f}s)", flush=True)


def auc(pos, neg):
    """单变量 AUC：它自己的信号能否分开对/错。0.5=分不开。"""
    if not pos or not neg:
        return None
    p, n = np.array(pos), np.array(neg)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


res = {"design": "纯观察：它自己答算术，我按规则判对错但不告它，看它自己的表示能否分开",
       "no_trigger": "好坏由算术规则定非我指定；零反馈零训练零预设映射",
       "n": len(rows), "n_correct": len(ok), "n_wrong": len(bad),
       "note": "AUC 0.5=分不开；>0.5 表示它自己的信号携带对错信息"}
for key in ("entropy", "top1"):
    a = auc([r[key] for r in ok], [r[key] for r in bad])
    res[f"auc_{key}"] = a
    res[f"{key}_mean_correct"] = float(np.mean([r[key] for r in ok])) if ok else None
    res[f"{key}_mean_wrong"] = float(np.mean([r[key] for r in bad])) if bad else None
    print(f"{key}: AUC={a}  答对均值 {res[f'{key}_mean_correct']}  答错均值 {res[f'{key}_mean_wrong']}", flush=True)
res["rows"] = rows[:40]
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)