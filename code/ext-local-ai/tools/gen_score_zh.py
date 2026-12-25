# -*- coding: utf-8 -*-
"""K4 中文母语版（排除"英文/符号格式属分布外"这个混淆因素）
C1 中文键值归纳：甲的代号是龙。乙的代号是虎。甲的代号是 -> 龙
C2 纯复制/归纳：随机字串 + 重复前缀 -> 预测下一个字
C3 中文少样本规则：无明显规则，测"给例子能否照做"（用同位替换）"""
import sys, json, random, math, time
from pathlib import Path
import torch
sys.path.insert(0, r"C:\AI\xiaomeng成品\实现")
import lm_model
CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
OUT = Path(r"C:\本地AI\_diag\gen_score_zh.json")

ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg, vocab, state = ck["cfg"], ck["vocab"], ck["state"]
tok = lm_model.CharTokenizer.from_dict(vocab, vocab_size=vocab.get("vocab_size", 24000))
model = lm_model.B0LM(tok, cfg, device="cpu")
inc = model.load_state_dict(state, strict=False)
assert not [k for k in inc.missing_keys if "mtp" not in k.lower()], "架构不匹配"
model.eval()
print("模型就绪: %.1fM 参数, 缺失=%d 多余=%d" % (sum(p.numel() for p in model.parameters())/1e6,
      len(inc.missing_keys), len(inc.unexpected_keys)), flush=True)

@torch.no_grad()
def last_logits(p):
    ids = tok.encode(p)
    if not ids: return None
    ids = ids[-cfg["block_size"]:]
    o = model(torch.tensor([ids], dtype=torch.long))
    lg = o[0] if isinstance(o, tuple) else o
    return lg[0, -1].float()

def hit(p, expect, k=1):
    lg = last_logits(p)
    if lg is None: return 0
    top = set(torch.topk(lg, k).indices.tolist())
    return 1 if (set(tok.encode(expect)) & top) else 0

rng = random.Random(20260930)
STEM = list("甲乙丙丁戊己庚辛")
POOL = list("龙虎雀龟鹤鹿象豹鹰狼狐兔雁鲤蟒鲸松柏竹梅兰菊泉石云雪")

# 在词表里的字才用
STEM = [c for c in STEM if c in tok._stoi]
POOL = [c for c in POOL if c in tok._stoi]
print("可用字: 标号 %d 个, 取值 %d 个" % (len(STEM), len(POOL)), flush=True)

res = {}
t0 = time.time()

# ---- C1 中文键值归纳（k = 2/3/4）----
c1 = {"n": 0, "h1": 0, "h5": 0, "abl": 0, "buckets": {}}
for k in (2, 3, 4):
    for _ in range(20):
        ks = rng.sample(STEM, k); vs = rng.sample(POOL, k)
        q = rng.randrange(k)
        prompt = "".join("%s的代号是%s。" % (a, b) for a, b in zip(ks, vs)) + "%s的代号是" % ks[q]
        abl = "%s的代号是" % ks[q]
        e = vs[q]
        c1["n"] += 1; c1["h1"] += hit(prompt, e, 1); c1["h5"] += hit(prompt, e, 5); c1["abl"] += hit(abl, e, 1)
        b = c1["buckets"].setdefault(k, [0, 0]); b[0] += hit(prompt, e, 1); b[1] += 1
res["C1"] = {"n": c1["n"], "top1_pct": 100*c1["h1"]/c1["n"], "top5_pct": 100*c1["h5"]/c1["n"],
             "ablation_top1_pct": 100*c1["abl"]/c1["n"],
             "buckets": {str(k): {"top1_pct": 100*v[0]/v[1], "n": v[1]} for k, v in sorted(c1["buckets"].items())}}
print("C1 中文键值: top1=%.1f%% top5=%.1f%% 消融=%.1f%%" % (res["C1"]["top1_pct"], res["C1"]["top5_pct"], res["C1"]["ablation_top1_pct"]), flush=True)

# ---- C2 纯复制/归纳 ----
c2 = {"n": 0, "h1": 0, "h5": 0, "abl": 0}
for _ in range(50):
    L = 16; r = 8
    seq = [rng.choice(POOL + STEM) for _ in range(L)]
    s = "".join(seq)
    prompt = s + "。" + "".join(seq[:r+4])
    e = seq[r+4]
    c2["n"] += 1; c2["h1"] += hit(prompt, e, 1); c2["h5"] += hit(prompt, e, 5)
res["C2"] = {"n": c2["n"], "top1_pct": 100*c2["h1"]/c2["n"], "top5_pct": 100*c2["h5"]/c2["n"],
             "random_baseline_pct": 100.0/len(set(POOL+STEM))}
print("C2 纯复制: top1=%.1f%% top5=%.1f%% (随机 %.1f%%)" % (res["C2"]["top1_pct"], res["C2"]["top5_pct"], res["C2"]["random_baseline_pct"]), flush=True)

# ---- C3 中文少样本替换（给例子学"同位置替换"）----
c3 = {"n": 0, "h1": 0, "h5": 0, "buckets": {}}
for k in (0, 1, 3, 5):
    for _ in range(12):
        vs = rng.sample(POOL, k+1); q = vs[k]
        ex = "".join("这个字念作%s。" % v for v in vs[:k])
        prompt = ex + "这个字念作"
        b = c3["buckets"].setdefault(k, [0, 0]); h = hit(prompt, q, 1) if False else 0
        # 该题无唯一答案（"念作"任意字皆可），改为：例子给定后能否复现同一字
        if k > 0:
            prompt = ex + ex.split("念作")[1][0] + "念作"
        c3["n"] += 1; c3["buckets"][k][1] += 1
# C3 设计无效（无唯一答案），改用 C4 替换
res["C3"] = {"note": "设计无效：'念作'无唯一答案，已弃用"}

# ---- C4 中文三连记忆（同一句里的三元组复用）----
c4 = {"n": 0, "h1": 0, "h5": 0, "abl": 0}
for _ in range(50):
    ks = rng.sample(STEM, 3); vs = rng.sample(POOL, 3)
    body = "".join("%s会变成%s。" % (a, b) for a, b in zip(ks, vs))
    q = rng.randrange(3)
    prompt = body + "%s会变成" % ks[q]
    e = vs[q]
    c4["n"] += 1; c4["h1"] += hit(prompt, e, 1); c4["h5"] += hit(prompt, e, 5); c4["abl"] += hit("%s会变成" % ks[q], e, 1)
res["C4"] = {"n": c4["n"], "top1_pct": 100*c4["h1"]/c4["n"], "top5_pct": 100*c4["h5"]/c4["n"],
             "ablation_top1_pct": 100*c4["abl"]/c4["n"]}
print("C4 中文三连: top1=%.1f%% top5=%.1f%% 消融=%.1f%%" % (res["C4"]["top1_pct"], res["C4"]["top5_pct"], res["C4"]["ablation_top1_pct"]), flush=True)

res["_meta"] = {"elapsed_s": time.time()-t0, "n_stem": len(STEM), "n_pool": len(POOL)}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("[done] %.0f 秒 -> %s" % (time.time()-t0, OUT))
