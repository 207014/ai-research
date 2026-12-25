"""受控对照：冻写入门 wb 能否去掉副作用、保住学习？

诊断依据：教 3 轮后动得最多前 5 全是 GDN 的 wb（写入门），相对移动 0.16–0.30。
假设：学的是「往快权重写多少」而非知识；写入门改 ⇒ 所有后续状态更新变 ⇒ 未教乱变。
上一轮只改优化器无效（only_grad 每步重开梯度），现已在 upper_params 加开关真冻。

四档，其余全同（同 s2、同 9 事实、同 3 轮、同 lr 2e-3、误差驱动关）：
  A 原样（wb 可动）
  B 冻 wb
  C 冻 wb + 半键 k1/k2（PKM 寻址也冻，只学值与投影）
  D 不学零对照
判据：命中 / 反事实可分 / 未教乱变，三条同时看。
"""
import sys, json, time
from pathlib import Path
from collections import Counter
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
from life.run import sleep as SLP

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\writegate_effect.json")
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


def run(freeze_wb, freeze_keys, online=True):
    SLP.FREEZE_WRITE_GATE = freeze_wb
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(sd, strict=True)
    life = Life(m, voc, TorchLibrary(cfg.card_dim), temp=0.0,
                sleep={"lr": 2e-3}, online=online)
    life.error_scaled_lr = False
    if freeze_keys:
        # 半键也冻：包一层 upper_params
        orig = SLP.upper_params
        def filtered(model, **kw):
            ps = orig(model, **kw)
            keep = {id(p) for n, p in model.named_parameters()
                    if ".ffn.k1" not in n and ".ffn.k2" not in n}
            return [p for p in ps if id(p) in keep]
        SLP.upper_params = filtered
        import life.run.life as RL
        RL.upper_params = filtered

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

    def probe():
        f = {s + t: (a, gen(s + t)) for t, ps in GROUPS for s, a in ps}
        c = {p: gen(p) for p in CTRL}
        return f, c

    f0, c0 = probe()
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
    f1, c1 = probe()
    hit = sum(1 for k, (a, o) in f1.items() if a in o)
    disc = 0
    for tmpl, pairs in GROUPS:
        anss = [a for _, a in pairs]
        for i, (s, a) in enumerate(pairs):
            o = f1.get(s + tmpl, ("", ""))[1]
            if a in o and not any(anss[j] in o for j in range(len(pairs)) if j != i):
                disc += 1
    ch = sum(1 for p in CTRL if c0[p] != c1[p])
    sm = Counter(o for _, o in f1.values()).most_common(1)[0][1]
    return dict(hit=hit, disc=disc, n=len(f1), ctrl_changed=ch, same_max=sm,
                seconds=round(time.time() - t0, 1),
                facts_after={k: v[1] for k, v in f1.items()})


res = {}
for tag, fwg, fk, on in (("A 原样", False, False, True),
                         ("B 冻wb", True, False, True),
                         ("C 冻wb+半键", True, True, True),
                         ("D 不学", False, False, False)):
    r = run(fwg, fk, on)
    res[tag] = r
    print(f"{tag}: 命中 {r['hit']}/{r['n']}  可分 {r['disc']}  同答案最多 {r['same_max']}  "
          f"未教乱变 {r['ctrl_changed']}/10 ({r['seconds']}s)", flush=True)
SLP.FREEZE_WRITE_GATE = False
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)