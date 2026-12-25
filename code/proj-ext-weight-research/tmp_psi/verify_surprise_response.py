"""最小判据：喂「已掌握」vs「意外」内容，权重移动量是否不同？

推理（25号文档 §2.1）：只有快权重是误差驱动；AdamW/SparseAdam 把梯度大小归一化，
所以「我已预测对、不用改」这个信息收不到 ⇒ 已会的也被全额改写。

本测直接量，不需长训练：
  1. 取真实文本，按模型当前 nll 分成「已掌握」（低 nll）与「意外」（高 nll）两组
  2. 各喂一次在线更新，量权重实际移动范数
  3. 同时量快权重 S 的移动（对照：它应该误差驱动）
判据：若两组慢权重移动量相近 ⇒ 推理成立；若已掌握组明显更小 ⇒ 推理错，须重找。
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
from life.tools.growth_curve import load_split, doc_tokens, ROOT

OUT = Path(r"C:\权重研究\reverse_35b\surprise_response.json")
TOK = LIFE / "checkpoints" / "tokenizer" / "vocab.json"
INIT = Path(r"D:\研究\evidence\growth_20261202_fixed\pretrained\weights.pt")

voc = BPEVocab.from_file(str(TOK))
split = load_split(ROOT, need_pretrain=200, need_live=2000, need_witness=200)
docs = split["live"]["dlg"][:120]

m = LifeModel(VALIDATION, voc.end_ids)
m.load_state_dict(torch.load(str(INIT), weights_only=True)["model"], strict=True)
m.eval()

# 1) 按当前 nll 给文档打分，分「已掌握」与「意外」
scored = []
with torch.no_grad():
    for d in docs:
        ids = doc_tokens(d, voc, True)
        ids = [i for i in ids if V.is_content(i)]
        if len(ids) < 40:
            continue
        ids = ids[:128]
        lib = TorchLibrary(VALIDATION.card_dim)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        out = m(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]), window=256)
        scored.append((float(out["nll"].mean()), ids))
scored.sort(key=lambda x: x[0])
n = len(scored)
low = scored[:n // 3]      # 已掌握（nll 最低三分之一）
high = scored[-(n // 3):]  # 意外（最高三分之一）
print(f"可用文档 {n}；已掌握组 nll 均值 {np.mean([s for s,_ in low]):.4f}，"
      f"意外组 {np.mean([s for s,_ in high]):.4f}", flush=True)


def measure(group, tag):
    """各喂一次在线更新，量慢权重与快权重的移动。"""
    mm = LifeModel(VALIDATION, voc.end_ids)
    mm.load_state_dict(torch.load(str(INIT), weights_only=True)["model"], strict=True)
    life = Life(mm, voc, TorchLibrary(VALIDATION.card_dim))
    life.online = True
    rows = []
    for nll, ids in group[:12]:
        # 慢权重快照（只上层可动的那些）
        from life.run.sleep import upper_params
        ps = [p for p in upper_params(mm)]
        before = [p.detach().clone() for p in ps]
        # 快权重须量「本步增量」而非总范数（总范数是累积状态，量具错）
        s_before = {l: st["S"].detach().clone() for l, st in life.ctx.gdn.items()}
        toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
        mask = [False] + [V.is_content(i) for i in ids] + [False, False]
        life.perceive(toks, mask)
        moved = sum(float((p.detach() - b).norm()) ** 2 for p, b in zip(ps, before)) ** 0.5
        # 快权重移动
        smove = 0.0
        for l, st in life.ctx.gdn.items():
            b = s_before.get(l)
            smove += float((st["S"] - (b if b is not None else torch.zeros_like(st["S"]))).norm())
        rows.append(dict(nll=round(nll, 4), slow_move=moved, fast_S_delta=smove))
    arr = np.array([[r["nll"], r["slow_move"], r["fast_S_delta"]] for r in rows])
    res = dict(tag=tag, n=len(rows),
               nll_mean=round(float(arr[:, 0].mean()), 4),
               slow_move_mean=float(arr[:, 1].mean()),
               slow_move_median=float(np.median(arr[:, 1])),
               fast_S_delta_mean=float(arr[:, 2].mean()),
               rows=rows)
    print(f"{tag}: nll {res['nll_mean']:.4f}  慢权重移动均值 {res['slow_move_mean']:.6f} "
          f"中位 {res['slow_move_median']:.6f}  快权重S范数 {res['fast_S_delta_mean']:.3f}", flush=True)
    return res


res = {"design": "已掌握(低nll) vs 意外(高nll)，各喂一次在线更新，量权重移动",
       "criterion": "两组慢权重移动相近⇒推理成立；已掌握组明显更小⇒推理错",
       "n_docs": n}
res["mastered"] = measure(low, "已掌握")
res["surprising"] = measure(high, "意外")
r = res["surprising"]["slow_move_mean"] / max(res["mastered"]["slow_move_mean"], 1e-12)
res["ratio_surprise_over_mastered"] = r
res["fast_ratio"] = res["surprising"]["fast_S_delta_mean"] / max(res["mastered"]["fast_S_delta_mean"], 1e-12)
print(f"\n慢权重 意外/已掌握 移动比 = {r:.4f}   （≈1 ⇒ 不看误差）", flush=True)
print(f"快权重 意外/已掌握 S范数比 = {res['fast_ratio']:.4f}", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)