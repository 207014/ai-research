# -*- coding: utf-8 -*-
"""探针：归纳能力到底依赖什么？
P1 复制跨度扫描：重复前缀长度 r = 2/4/8/12 → 准确率曲线（测"诱导头"是否依赖跨度）
P2 长关系模板绑定：把"甲的代号是龙"换成更长的自然句 → 是否提升绑定准确率
P3 直接绑定（无关系词）："甲龙。乙虎。甲" -> 龙  （最短距离的绑定）"""
import sys, json, random, time
from pathlib import Path
import torch
sys.path.insert(0, r"C:\AI\xiaomeng成品\实现")
import lm_model
CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg, vocab, state = ck["cfg"], ck["vocab"], ck["state"]
tok = lm_model.CharTokenizer.from_dict(vocab, vocab_size=vocab.get("vocab_size", 24000))
model = lm_model.B0LM(tok, cfg, device="cpu")
inc = model.load_state_dict(state, strict=False)
assert not [k for k in inc.missing_keys if "mtp" not in k.lower()]
model.eval()
print("模型就绪", flush=True)

@torch.no_grad()
def lg1(p):
    ids = tok.encode(p)[-cfg["block_size"]:]
    if not ids: return None
    o = model(torch.tensor([ids], dtype=torch.long))
    l = o[0] if isinstance(o, tuple) else o
    return l[0, -1].float()

def hit(p, e, k=1):
    l = lg1(p)
    if l is None: return 0
    return 1 if (set(tok.encode(e)) & set(torch.topk(l, k).indices.tolist())) else 0

rng = random.Random(20260930)
STEM = [c for c in "甲乙丙丁戊己庚辛" if c in tok._stoi]
POOL = [c for c in "龙虎雀龟鹤鹿象豹鹰狼狐兔雁鲤蟒鲸松柏竹梅兰菊泉石云雪" if c in tok._stoi]
out = {}

# P1 复制跨度扫描
print("-- P1 复制跨度扫描 --", flush=True)
p1 = {}
for r in (2, 4, 8, 12):
    h = 0; n = 40
    for _ in range(n):
        seq = [rng.choice(POOL + STEM) for _ in range(20)]
        prompt = "".join(seq) + "。" + "".join(seq[:r])
        e = seq[r]
        h += hit(prompt, e, 1)
    p1[r] = 100.0*h/n
    print("   重复跨度 r=%2d -> top1 %.1f%%" % (r, p1[r]), flush=True)
out["P1_copy_span"] = p1

# P2 长关系模板绑定
print("-- P2 长模板绑定 --", flush=True)
p2 = {"n": 0, "h1": 0, "abl": 0}
TPL = "%s负责看守北边的那道石门，这条规矩一直没变过。"
for _ in range(30):
    ks = rng.sample(STEM, 2); vs = rng.sample(POOL, 2)
    body = "".join("据老辈人讲，" + (TPL % a).replace("石门", "石门") for a in [])  # placeholder
    body = "".join("据老辈人讲，%s负责看守北边的那道石门，这条规矩一直没变过。" % a for a in ks)
    # 用值替换占位，构造真正的绑定
    body = "".join("据老辈人讲，%s负责看守%s那道石门，这条规矩一直没变过。" % (a, b) for a, b in zip(ks, vs))
    q = rng.randrange(2)
    prompt = body + "据老辈人讲，%s负责看守" % ks[q]
    e = vs[q]
    p2["n"] += 1; p2["h1"] += hit(prompt, e, 1)
    p2["abl"] += hit("据老辈人讲，%s负责看守" % ks[q], e, 1)
out["P2_long_template"] = {"n": p2["n"], "top1_pct": 100.0*p2["h1"]/p2["n"], "ablation_top1_pct": 100.0*p2["abl"]/p2["n"]}
print("   长模板绑定 top1=%.1f%% 消融=%.1f%%" % (out["P2_long_template"]["top1_pct"], out["P2_long_template"]["ablation_top1_pct"]), flush=True)

# P3 最短距离绑定（无关系词）
print("-- P3 直连绑定 --", flush=True)
p3 = {"n": 0, "h1": 0, "abl": 0}
for k in (2, 3):
    for _ in range(20):
        ks = rng.sample(STEM, k); vs = rng.sample(POOL, k)
        q = rng.randrange(k)
        prompt = "".join("%s%s。" % (a, b) for a, b in zip(ks, vs)) + "%s" % ks[q]
        e = vs[q]
        p3["n"] += 1; p3["h1"] += hit(prompt, e, 1); p3["abl"] += hit("%s" % ks[q], e, 1)
out["P3_direct_bind"] = {"n": p3["n"], "top1_pct": 100.0*p3["h1"]/p3["n"], "ablation_top1_pct": 100.0*p3["abl"]/p3["n"]}
print("   直连绑定 top1=%.1f%% 消融=%.1f%%" % (out["P3_direct_bind"]["top1_pct"], out["P3_direct_bind"]["ablation_top1_pct"]), flush=True)

Path(r"C:\本地AI\_diag\gen_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("[done] -> C:/本地AI/_diag/gen_probe.json")
