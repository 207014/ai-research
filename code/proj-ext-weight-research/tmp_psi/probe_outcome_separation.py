"""B2 最小可验：它自己的表示能否分辨「顺/不顺」的后果？不贴标签、不预设映射。

负责人：不是条件触发器就可以。⇒ 好坏不由我指定，须由它自己的表示读出。

设计（纯观察，零训练零反馈零预设）：
  造两类真实经历，差异**自带**于经历文本，不是我贴的好坏标签：
    顺：它「说」了一句话，外界「果」回应与它说的**一致/承接**（如 说「我去商店」→果「买到东西」）
    不顺：外界「果」回应与它说的**矛盾/否定**（如 说「我去商店」→果「商店关门」）
  我不告诉它哪段好。只看它读完整段经历后，**内部状态/对后果的预测误差**能否分开两类。

判据：用它自己的信号（对<果>的 nll、隐状态方向）做区分，AUC>0.5 表示它自己携带好坏信息。
若分不开 ⇒ 缺的是「后果评价」能力本身，须先让它学会分辨，而非我贴标签。

注意：这里「顺/不顺」的构造是**语义承接 vs 矛盾**，是语言自带的，不是我规定「A好B坏」。
      模型若已会语言，应能感到矛盾句更「意外」。这验的是它有没有这个基础。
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
from life.model import vocab as V
from life.train.data import load_vocab

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\outcome_separation.json")
# (它说的, 顺后果, 不顺后果) —— 承接 vs 矛盾，语义自带
PAIRS = [
    ("我去商店", "买到东西", "商店关门"),
    ("今天下雨", "带了雨伞", "晴天出太阳"),
    ("我饿了", "吃饭了", "不饿很饱"),
    ("他去上学", "学到知识", "学校放假"),
    ("天冷了", "穿厚衣服", "很热出汗"),
    ("我累了", "休息睡觉", "精力充沛"),
]
voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(sd, strict=True)
m.eval()


def nll_of_result(said, result):
    """独立状态：先喂它说的+<果>头，再量对后果文本的逐token nll（它自己的预测误差）。"""
    lib = TorchLibrary(256)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    ctx.write = False
    pre = [V.SPECIAL_ID["<说>"]] + voc.encode(said) + [V.STOP, V.SPECIAL_ID["<果>"]]
    rids = voc.encode(result)
    ids = pre + rids
    with torch.no_grad():
        out = m(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]), window=256)
    nll = out["nll"][0]
    a = len(pre) - 1
    return float(nll[a:].mean())


rows = []
for said, good, bad in PAIRS:
    ng = nll_of_result(said, good)
    nb = nll_of_result(said, bad)
    rows.append(dict(said=said, good=good, bad=bad, nll_good=ng, nll_bad=nb))
    print(f"{said}: 顺nll {ng:.3f}  不顺nll {nb:.3f}  差 {nb-ng:+.3f}", flush=True)

g = np.array([r["nll_good"] for r in rows])
b = np.array([r["nll_bad"] for r in rows])
# AUC：不顺的nll是否系统性高于顺（它自己感到矛盾更意外）
auc = float((b[:, None] > g[None, :]).mean() + 0.5 * (b[:, None] == g[None, :]).mean())
res = dict(design="纯观察：顺=承接/不顺=矛盾，语义自带非我贴标签；量它对后果的nll",
           auc_bad_gt_good=auc, mean_good=float(g.mean()), mean_bad=float(b.mean()),
           rows=rows)
print(f"AUC(不顺nll>顺nll) = {auc:.3f}  (0.5=分不开, 1=完全分开)", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)