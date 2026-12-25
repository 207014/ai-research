# -*- coding: utf-8 -*-
"""K4 评分器：B0LM 泛化能力测试（CPU / 只读 / 含消融）
两道保险：① 权重加载完整性 ② 困惑度健康检查 —— 任一不过就停下报错，不出假结论"""
import sys, json, math, time
from pathlib import Path
import torch

sys.path.insert(0, r"C:\AI\xiaomeng成品\实现")
import lm_model

CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
G = Path(r"C:\本地AI\spec\gen")
OUT = Path(r"C:\本地AI\_diag\gen_score_result.json")
DEV = "cpu"

def log(*a): print(*a, flush=True)

log("[1] 载入检查点 (mmap)")
ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg = ck["cfg"]; vocab = ck["vocab"]; state = ck["state"]
log("    cfg:", {k: cfg.get(k) for k in ("n_layer","n_embd","n_head","n_kv_head","block_size","vocab_size","qk_norm")})

log("[2] 构建模型")
tok = lm_model.CharTokenizer.from_dict(vocab, vocab_size=vocab.get("vocab_size", 24000))
model = lm_model.B0LM(tok, cfg, device=DEV)
inc = model.load_state_dict(state, strict=False)
missing = [k for k in inc.missing_keys]
unexpected = [k for k in inc.unexpected_keys]
log("    缺失键 %d | 多余键 %d" % (len(missing), len(unexpected)))
mtp_missing = [k for k in missing if "mtp" in k.lower()]
real_missing = [k for k in missing if "mtp" not in k.lower()]
log("    非 MTP 的缺失键 %d 个" % len(real_missing))
for k in real_missing[:8]: log("       MISSING:", k)
for k in unexpected[:5]: log("       UNEXPECTED:", k)
model.eval()
nparam = sum(p.numel() for p in model.parameters())
log("    参数量: %s (%.1f M)" % (format(nparam, ","), nparam/1e6))

if real_missing:
    log("!! 中止：存在非 MTP 的缺失权重 -> 当前代码与归档检查点架构不一致，跑出来的数字不可信")
    OUT.write_text(json.dumps({"abort": "architecture_mismatch", "missing": real_missing[:50],
                              "unexpected": unexpected[:50]}, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(2)

@torch.no_grad()
def last_logits(prompt):
    ids = tok.encode(prompt)
    if not ids: return None
    ids = ids[-cfg["block_size"]:]
    x = torch.tensor([ids], dtype=torch.long)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[0, -1].float()

log("[3] 困惑度健康检查")
probe_txt = "人工智能的发展需要长期积累。今天我们把模型接入了记忆系统，让它能够记住每一次任务的经过与结果。"
ids = tok.encode(probe_txt)
x = torch.tensor([ids[:-1]], dtype=torch.long)
with torch.no_grad():
    o = model(x); lg = o[0] if isinstance(o, tuple) else o
    tgt = torch.tensor(ids[1:], dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(lg[0].float(), tgt)
ppl = math.exp(float(loss))
log("    探测句 ppl = %.2f  (随机基线 ≈ %d)" % (ppl, len(tok._itos)))
if ppl > 300:
    log("!! 中止：困惑度异常高 -> 模型未正确加载，泛化结论不可信")
    OUT.write_text(json.dumps({"abort": "ppl_too_high", "ppl": ppl}, ensure_ascii=False), encoding="utf-8")
    sys.exit(3)

def topk_hit(prompt, expect, k):
    lg = last_logits(prompt)
    if lg is None: return 0
    top = torch.topk(lg, k).indices.tolist()
    exp_ids = set(tok.encode(expect))
    return 1 if (exp_ids & set(top)) else 0

def load(name):
    return [json.loads(l) for l in (G / ("items_%s.jsonl" % name)).open(encoding="utf-8")]

def strip_pairs(prompt):
    toks = prompt.strip().split()
    return toks[-1] if toks else prompt

results = {}
t0 = time.time()
for name in ("T1", "T2", "T3", "T4", "T5", "T6"):
    rows = load(name)
    hit1 = hit5 = 0; abl1 = 0; n = 0
    buckets = {}
    for r in rows:
        p = r["prompt"]; e = r["expect"]
        h1 = topk_hit(p, e, 1); h5 = topk_hit(p, e, 5)
        hit1 += h1; hit5 += h5; n += 1
        # 消融：只留问句（去掉上下文里的映射）
        if name in ("T1", "T2", "T4", "T6", "T5"):
            abl1 += topk_hit(strip_pairs(p), e, 1)
        key = r.get("k", r.get("domain", "-"))
        b = buckets.setdefault(key, [0, 0]); b[0] += h1; b[1] += 1
    if name == "T5":
        ok = 0
        for r in rows:
            if topk_hit(r["prompt"], r["expect"], 1) and topk_hit(r["pair_second"], r["expect_second"], 1): ok += 1
        results[name] = {"n": n, "top1_pct": 100.0*hit1/n, "top5_pct": 100.0*hit5/n,
                         "ablation_top1_pct": 100.0*abl1/n, "dual_correct_pct": 100.0*ok/n,
                         "buckets": {str(k): {"top1_pct": 100.0*v[0]/v[1], "n": v[1]} for k, v in sorted(buckets.items(), key=lambda x: str(x[0]))}}
    elif name == "T6":
        clean = sum(topk_hit(r["prompt_clean"], r["expect"], 1) for r in rows)
        results[name] = {"n": n, "top1_pct": 100.0*hit1/n, "top5_pct": 100.0*hit5/n,
                         "ablation_top1_pct": 100.0*abl1/n, "clean_top1_pct": 100.0*clean/n,
                         "noise_cost_pp": 100.0*clean/n - 100.0*hit1/n}
    elif name == "T3":
        results[name] = {"n": n, "top1_pct": 100.0*hit1/n, "top5_pct": 100.0*hit5/n,
                         "buckets": {str(k): {"top1_pct": 100.0*v[0]/v[1], "n": v[1]} for k, v in sorted(buckets.items())}}
    else:
        results[name] = {"n": n, "top1_pct": 100.0*hit1/n, "top5_pct": 100.0*hit5/n,
                         "ablation_top1_pct": 100.0*abl1/n,
                         "buckets": {str(k): {"top1_pct": 100.0*v[0]/v[1], "n": v[1]} for k, v in sorted(buckets.items(), key=lambda x: str(x[0]))}}
    log("  %-3s n=%3d  top1=%5.1f%%  top5=%5.1f%%  %s" % (name, n, results[name]["top1_pct"],
        results[name]["top5_pct"], ("消融 top1=%.1f%%" % results[name]["ablation_top1_pct"]) if "ablation_top1_pct" in results[name] else ""))

res = {"ckpt": CK, "ppl_probe": ppl, "params_M": nparam/1e6,
       "missing_mtp": len(mtp_missing), "missing_real": 0, "elapsed_s": time.time()-t0, "results": results}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
log("[done] %.1f 秒 -> %s" % (time.time()-t0, OUT))
