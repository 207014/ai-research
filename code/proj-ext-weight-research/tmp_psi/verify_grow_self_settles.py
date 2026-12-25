"""加格后它能否**自己**安顿好新格？——不替它定任何规则。

已核实的关联（读代码，非猜）：
  值表/usage/半键/mm.n/bg_presence/cfg.pkm_sub/优化器状态(按乘积键重映射) 都已处理；
  **k=32 不变**而候选半键数翻倍 ⇒ 旧半键被挤出概率上升（与「新格抢旧格」同一件事两面）；
  算力：半键打分随 n 线性涨（128→256 翻倍）。
已实测：加格瞬间 logits 差 0.03–0.12、约35%读取跑到随机新格（「保功能」未完全保住）。
已实测：**新半键能学**（33/128 行有梯度，变化幅度与旧行同量级）⇒ 不该替它定方向。

故正确问题：**学下去它会不会自己把新格安顿好**（旧查询回到旧格、新知识用新格）？
判据（三条同时，缺一不算）：
  ①命中保住或上升 ②未教探针输出**回到加格前**（功能恢复）③重叠下降
对照：不加格 vs 加格，同教学轮数。零预设映射、零分区。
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
from life.model.memory import PKMemory
from life.model import vocab as V
from life.train.data import load_vocab
from life.run.life import Life

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\grow_self_settles.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
base_cfg = dict(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
                window_max=256, window_train=(64, 128, 256), card_dim=256,
                pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))


def run(grow_to, rounds, explore_online=False):
    cfg = Config(**base_cfg)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3})
    life.error_scaled_lr = False
    if grow_to:
        life.grow_memory(grow_to)
    pkms = [b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory)]
    for p in pkms:
        p.explore_online = explore_online

    def gen(prefix, n=4):
        ids = voc.encode(prefix)
        if not ids:
            return ""
        sc, sl, st = life.ctx, life.lib, life.tail
        life.lib = TorchLibrary(cfg.card_dim)
        life.ctx = m.new_ctx(1, [life.lib])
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

    def cells(text):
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

    def snap():
        fc = set()
        for q, a in FACTS:
            fc |= cells(q + a)
        cc = set()
        for p in CTRL:
            cc |= cells(p)
        f = {q: (a, gen(q)) for q, a in FACTS}
        hit = sum(1 for q, (a, o) in f.items() if a in o)
        anss = [a for _, a in FACTS]
        disc = sum(1 for i, (q, a) in enumerate(FACTS)
                   if a in f[q][1] and not any(anss[j] in f[q][1]
                                              for j in range(len(FACTS)) if j != i))
        return dict(overlap=len(fc & cc) / max(len(cc), 1), hit=hit, disc=disc,
                    ctrl={p: gen(p) for p in CTRL},
                    unused=int((m.mem_values.usage == 0).sum()))

    s0 = snap()
    t0 = time.time()
    hist = []
    done = 0
    for r in rounds:
        for _ in range(r - done):
            for q, a in FACTS:
                ids = voc.encode(q + a)
                na = len(voc.encode(q))
                if not ids or na >= len(ids):
                    continue
                toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
                mask = [False] + [False] * na + [True] * (len(ids) - na) + [False, False]
                life.perceive(toks, mask)
        done = r
        s = snap()
        # 未教探针是否回到「加格前」的原始输出
        back = sum(1 for p in CTRL if s["ctrl"][p] == s0["ctrl"][p])
        hist.append(dict(round=r, hit=s["hit"], disc=s["disc"],
                         overlap=round(s["overlap"], 4), unused=s["unused"],
                         ctrl_same_as_start=back))
    return dict(start=dict(hit=s0["hit"], overlap=round(s0["overlap"], 4), unused=s0["unused"]),
                hist=hist, seconds=round(time.time() - t0, 1))


res = {"criterion": "命中保住 AND 未教探针回到加格前 AND 重叠下降",
       "note": "新半键能学（已验33/128行有梯度）⇒ 不替它定方向，看它自己安顿"}
for tag, g, eo in (("A 不加格", None, False),
                   ("B 加格256", 256, False),
                   ("C 加格256+在线探索", 256, True)):
    r = run(g, [1, 3, 12, 30], eo)
    res[tag] = r
    print(f"{tag}: 起点命中{r['start']['hit']} 未用格{r['start']['unused']}", flush=True)
    for h in r["hist"]:
        print(f"   轮{h['round']:2d}: 命中{h['hit']}/9 可分{h['disc']} 重叠{h['overlap']} "
              f"未用格{h['unused']} 未教回到起点{h['ctrl_same_as_start']}/10", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)