"""副作用来源诊断：学会 5 条时，改动落在哪些部件？未教探针为何 9/10 乱变？

已知：值表在线走 sparse_grad（只改读到的行）⇒ 副作用不来自值表。
      稠密 θ 走 AdamW 全量 ⇒ 嫌疑在此。
本测量：教 3 轮前后，逐部件权重移动范数（归一化到自身范数），
        并与「未教探针输出变化」并列，看哪些部件动得多。
不改任何东西，纯诊断。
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
OUT = Path(r"C:\权重研究\reverse_35b\side_effect_diagnosis.json")
GROUPS = [("的首都是", [("中国", "北京"), ("法国", "巴黎"), ("日本", "东京"),
                        ("德国", "柏林"), ("英国", "伦敦")]),
          ("爱吃", [("熊猫", "竹子"), ("老虎", "肉"), ("兔子", "草"), ("猫", "鱼")])]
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
life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0, sleep={"lr": 2e-3})
life.error_scaled_lr = False        # C 档：原样大 lr，学会 5 条那档


def gen(prefix, n=4):
    ids = voc.encode(prefix)
    if not ids:
        return ""
    sc, sl, st = life.ctx, life.lib, life.tail
    life.lib = TorchLibrary(cfg.card_dim)
    life.ctx = life.m.new_ctx(1, [life.lib])
    life.tail = []
    try:
        lg = life.feed([V.SPECIAL_ID["<外>"]] + ids)
        out = []
        for _ in range(n):
            tk = life.pick(lg, [V.STOP] + life.content_ids)
            if tk == V.STOP:
                break
            out.append(tk)
            lg = life.feed([tk])
        return voc.decode(out)
    finally:
        life.ctx, life.lib, life.tail = sc, sl, st


before = {n: p.detach().clone() for n, p in m.named_parameters()}
c0 = {p: gen(p) for p in CTRL}
t0 = time.time()
for _ in range(3):
    for tmpl, pairs in GROUPS:
        for subj, ans in pairs:
            ids = voc.encode(subj + tmpl + ans)
            na = len(voc.encode(subj + tmpl))
            if not ids or na >= len(ids):
                continue
            toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
            mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
            life.perceive(toks, mask)
c1 = {p: gen(p) for p in CTRL}

# 逐部件相对移动
rows = []
for n, p in m.named_parameters():
    b = before[n]
    dn = float((p.detach() - b).norm())
    bn = float(b.norm())
    rows.append(dict(param=n, move=dn, base=bn, rel=dn / max(bn, 1e-12)))
rows.sort(key=lambda r: -r["rel"])

# 按部件归类
def bucket(n):
    if n.startswith("mem_values"): return "值表M"
    if ".ffn.k1" in n or ".ffn.k2" in n: return "PKM半键"
    if ".ffn." in n: return "FFN/PKM投影"
    if ".mix." in n: return "GDN/注意力"
    if ".cross" in n or "ret" in n: return "记忆读头"
    return "其他"

agg = {}
for r in rows:
    b = bucket(r["param"])
    a = agg.setdefault(b, dict(move2=0.0, base2=0.0, n=0))
    a["move2"] += r["move"] ** 2
    a["base2"] += r["base"] ** 2
    a["n"] += 1
for b, a in agg.items():
    a["rel"] = (a["move2"] ** 0.5) / max(a["base2"] ** 0.5, 1e-12)

changed = sum(1 for p in CTRL if c0[p] != c1[p])
res = dict(ctrl_changed=changed, n_ctrl=len(CTRL), seconds=round(time.time() - t0, 1),
           by_bucket={k: dict(rel=round(v["rel"], 6), n=v["n"]) for k, v in agg.items()},
           top10=rows[:10], ctrl_before=c0, ctrl_after=c1)
print(f"未教探针变化 {changed}/{len(CTRL)}", flush=True)
for b, a in sorted(agg.items(), key=lambda kv: -kv[1]["rel"]):
    print(f"  {b:14s} 相对移动 {a['rel']:.6f}  ({a['n']} 个张量)", flush=True)
print("动得最多前5:", [(r["param"], round(r["rel"], 5)) for r in rows[:5]], flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)