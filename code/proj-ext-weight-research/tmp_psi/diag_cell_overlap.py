"""副作用真来源：教事实与未教探针是否读到**同一批值表格子**？

已否的假设：冻 wb（写入门）无效、冻 wb+半键无效 ⇒ 不是写入门。
剩余嫌疑：值表格子共用。值表虽稀疏更新（只改读到的行），
但若教事实与未教探针命中同一批格子，改那些格子必然串味。

直接量：用 PKMemory.record 收集每 token 读到的格子编号，
        算「教事实用的格子」与「未教探针用的格子」的交集。
不改任何东西，纯观察。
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

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\cell_overlap.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(sd, strict=True)
m.eval()

pkms = [b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory)]
print("PKM 层数", len(pkms), "每层格数", cfg.pkm_sub ** 2, flush=True)


def cells_of(text):
    """独立状态下前向，收集读到的格子。"""
    ids = voc.encode(text)
    if not ids:
        return set()
    lib = TorchLibrary(cfg.card_dim)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    for p in pkms:
        p.record = []
    with torch.no_grad():
        m(torch.tensor([ids]), ctx, window=256)
    out = set()
    for li, p in enumerate(pkms):
        for rec in p.record:
            for g in rec.reshape(-1).tolist():
                out.add((li, int(g)))
        p.record = None
    return out


fact_cells = set()
per_fact = {}
for q, a in FACTS:
    c = cells_of(q + a)
    per_fact[q] = len(c)
    fact_cells |= c
ctrl_cells = {}
for p in CTRL:
    ctrl_cells[p] = cells_of(p)
all_ctrl = set().union(*ctrl_cells.values())

inter = fact_cells & all_ctrl
res = dict(n_fact_cells=len(fact_cells), n_ctrl_cells=len(all_ctrl),
           n_intersection=len(inter),
           overlap_frac_of_ctrl=len(inter) / max(len(all_ctrl), 1),
           overlap_frac_of_fact=len(inter) / max(len(fact_cells), 1),
           per_ctrl={p: dict(n=len(c), shared=len(c & fact_cells),
                             frac=len(c & fact_cells) / max(len(c), 1))
                     for p, c in ctrl_cells.items()})
print(f"教事实用格 {len(fact_cells)}  未教探针用格 {len(all_ctrl)}  交集 {len(inter)}", flush=True)
print(f"交集占未教探针格 {res['overlap_frac_of_ctrl']:.3f}  占教事实格 {res['overlap_frac_of_fact']:.3f}", flush=True)
for p, v in res["per_ctrl"].items():
    print(f"  {p}: 用格{v['n']} 与教事实共用{v['shared']} ({v['frac']:.3f})", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)