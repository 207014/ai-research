# -*- coding: utf-8 -*-
"""47号步骤5：原生编译整链模型 行为级验收（不追 bit-exact）。
A 独立前向 forward(ids)（不读转储）对 prompt_001 top1=198；
B 开放生成：held-out 10条＋5条中文前缀，贪心续写20 token，报原始字符串；
C held-out 下一词 top1（逐位置，一次前向每位置行皆有效——全算子因果/逐位置）；
D 结果写 reverse_35b/native_behavior_verify.json。

复用：native_full 已验原语（FAST f32 自洽路径，USE_Q8=False，权重纯 mmap，私有<8GB）；
分词器：Qwen3.5-9B-tokenizer/tokenizer.json（已与源 GGUF tokenizer 元数据逐条核对：
247587 merges 全同、248070 词全同；GGUF 多出 250 个 [PAD] 占位到 248320）。
等价门：状态版/向量化原语 vs 已验循环原语（同 f32），整链 vs 原 full f64 路径。
断点续跑：taskA/等价门已验存盘则复用（mmap 与稠密副本读同一 f32 字节，逐位一致）。
CPU numpy 18 线程，正常优先级。不跑 35B 服务，不编辑 D:\研究\life。
"""
import os, sys, json, time, ctypes, gc
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
os.environ["USE_Q8"] = "0"
os.environ["FAST"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "18"
os.environ["OMP_NUM_THREADS"] = "18"
os.environ["MKL_NUM_THREADS"] = "18"
sys.path.insert(0, r"C:\权重研究\tmp_psi")
from pathlib import Path
import numpy as np
import native_full as nf
from tokenizers import Tokenizer

ROOT = Path(r"C:\权重研究")
OUT = ROOT / "reverse_35b" / "native_behavior_verify.json"
TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json"
HELD = ROOT / "reverse_35b" / "native_heldout_20261208.json"
PREFIXES = ["今天天气", "我们一起去", "中国的首都是", "他说的话", "我喜欢"]
GEN_N = 20

k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
hproc = k32.GetCurrentProcess()
k32.SetPriorityClass(hproc, 0x20)   # NORMAL_PRIORITY_CLASS
PRIO = hex(k32.GetPriorityClass(hproc))

tk = Tokenizer.from_file(TOK)
enc = lambda s: tk.encode(s, add_special_tokens=False).ids
dec = lambda ids: tk.decode(ids)

R = {"scope": "47号步骤5 行为级验收：独立前向＋开放生成＋held-out下一词top1（非bit-exact）",
     "config": {"USE_Q8": False, "FAST_f32": True, "threads": 18, "priority": PRIO,
                "greedy_tokens": GEN_N, "weights": "pure mmap（私有<8GB，OS页缓存承载热权重）"},
     "t0": time.strftime("%Y-%m-%d %H:%M:%S")}


def save():
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)


def log(*a):
    try:
        print(*a, flush=True)
    except UnicodeEncodeError:
        print(*(str(x).encode("utf-8", "replace").decode("utf-8", "replace") for x in a), flush=True)


# ---------- 断点续跑 ----------
RESUME = False
prevC, prevB = [], []
if OUT.exists():
    prev = json.load(open(OUT, encoding="utf-8"))
    if "taskA" in prev and "equivalence_gates" in prev:
        RESUME = True
        for kk in ("encode_check", "hc_init_check", "taskA", "equivalence_gates"):
            R[kk] = prev[kk]
        R["resumed_from"] = prev.get("t0")
        prevC = prev.get("taskC", {}).get("per_text", [])
        prevB = prev.get("taskB", {}).get("samples", [])
        log("RESUME: taskA/gates reused;", len(prevC), "heldout done,", len(prevB), "gen samples done")

if not RESUME:
    # ---------- encode 核对 ----------
    d1 = nf.DUMP / "prompt_001_dialogue_01"
    req = json.load(open(d1 / "request.json", encoding="utf-8"))
    gt_ids = nf.token_ids_from_log(d1)
    my_ids = enc(req["prompt"])
    R["encode_check"] = {
        "tokenizer": TOK,
        "tokenizer_vs_gguf": "merges 247587 全同；tokens 248070 全同（GGUF 补 [PAD] 到 248320）",
        "prompt_001_text": req["prompt"],
        "n_tokens_dump": len(gt_ids), "n_tokens_encode": len(my_ids),
        "ids_exact_match": my_ids == gt_ids,
    }
    log("encode match:", my_ids == gt_ids, len(my_ids))
    assert my_ids == gt_ids

    emb_d = nf.get(d1, "model.input_embed")
    hc_d = nf.get(d1, "hc_init").reshape(-1, 4, 2048)
    hc_maxabs = max(float(np.abs(hc_d[:, s, :] - emb_d).max()) for s in range(4))
    R["hc_init_check"] = {"rule": "hc_init[:,s,:] = input_embed 四流相同", "maxabs_vs_dump": hc_maxabs}
    assert hc_maxabs == 0.0

    # ---------- 任务A + 整链等价门 ----------
    nf.FAST = False
    t0 = time.time()
    _, rn_ref, logits_ref = nf.full(my_ids, d1)
    ref_top1 = int(logits_ref[-1].argmax())
    ref_last = np.array(logits_ref[-1], dtype=np.float64)
    t_ref = time.time() - t0
    log(f"original full (f64 weights) {t_ref:.1f}s top1 {ref_top1}")
    del logits_ref, rn_ref
    gc.collect()

    nf.FAST = True
    t0 = time.time()
    chain = nf.NativeChain()
    logits = chain.prefill(my_ids)
    t_eng = time.time() - t0
    top1 = int(logits[-1].argmax())
    lo_dump = nf.get(d1, "result_output")
    rel_dump = nf.rel(logits[-1].astype(np.float64), lo_dump)
    rel_ref = nf.rel(logits[-1].astype(np.float64), ref_last)
    dump_top1 = int(lo_dump.argmax())
    R["taskA"] = {
        "prompt": "prompt_001_dialogue_01", "n_tokens": len(my_ids),
        "independent_forward_top1": top1, "dump_result_output_top1": dump_top1,
        "original_full_f32act_top1": ref_top1,
        "top1_match_dump": top1 == dump_top1,
        "rel_logits_vs_dump": rel_dump, "rel_logits_vs_original_path": rel_ref,
        "prefill_s": round(t_eng, 2), "original_full_s": round(t_ref, 2),
        "note": "rel~0.17 为源 IQ4_XS 量化权重 vs 反量化 npy 的既判误差；判据是 top1。",
    }
    log(f"A: top1 {top1} dump {dump_top1} rel_dump {rel_dump:.4f} rel_ref {rel_ref:.6f} prefill {t_eng:.1f}s")
    save()

    # ---------- 原语等价门 ----------
    gates = {}
    emb_tab = np.load(nf.W / "token_embd_weight.npy", mmap_mode="r")
    emb32 = np.stack([emb_tab[i] for i in my_ids]).astype(np.float32)
    R4 = np.repeat(emb32[:, None, :], 4, 1)
    m0, _ = nf.hc_mix(R4, 0, "attn")
    o_loop = nf.gdn_forward(0, m0)
    st = {"S": {0: np.zeros((32, 128, 128), np.float32)}, "conv": {0: np.zeros((3, 8192), np.float32)}}
    o_st = nf.gdn_forward_st(0, m0, st)
    gates["gdn_L0_loop_vs_state"] = nf.rel(o_st, o_loop)
    a_loop = nf.attn_forward(3, m0)
    ast = {"K": {3: []}, "V": {3: []}, "n": 0}
    a_st = nf.attn_forward_st(3, m0, ast)
    gates["attn_L3_loop_vs_state"] = nf.rel(a_st, a_loop)
    x4 = m0[:4]
    mo_loop, idx_loop = nf.moe(x4, 0)
    mo_fast, idx_fast = nf.moe_fast(x4, 0)
    gates["moe_L0_loop_vs_grouped"] = nf.rel(mo_fast, mo_loop)
    gates["moe_L0_router_idx_equal"] = bool((idx_loop == idx_fast).all())
    pe64 = nf.ple_emb(my_ids)
    pe32 = nf.ple_emb_ctx([], my_ids)
    gates["ple_emb_ctx_vs_orig"] = nf.rel(pe32.astype(np.float64), pe64)
    p_loop = nf.ple_forward(R4, pe32, 1)
    pst = {"ple_hist": np.zeros(((nf.PLE_CONV_K - 1) * nf.PLE_DIL, 8192), np.float32)}
    p_st = nf.ple_forward_st(R4, pe32, pst, 1)
    gates["ple_L1_loop_vs_state"] = nf.rel(p_st, p_loop)
    ch2 = nf.NativeChain()
    ch2.prefill(my_ids[:38])
    for tid in my_ids[38:]:
        last_inc = ch2.step(tid)
    gates["incremental_vs_prefill_last_rel"] = nf.rel(last_inc, logits[-1])
    gates["incremental_top1_equal"] = int(last_inc.argmax()) == top1
    R["equivalence_gates"] = gates
    log("gates:", json.dumps(gates))
    save()
    assert gates["gdn_L0_loop_vs_state"] < 5e-4
    assert gates["attn_L3_loop_vs_state"] < 5e-4
    assert gates["moe_L0_loop_vs_grouped"] < 5e-4 and gates["moe_L0_router_idx_equal"]
    assert gates["ple_L1_loop_vs_state"] < 5e-4
    assert gates["incremental_top1_equal"]
    del chain, ch2, logits, R4, m0, o_loop, o_st, a_loop, a_st, pe64, pe32, p_loop, p_st, emb32
    gc.collect()

# ---------- 任务C＋任务B ----------
held = json.load(open(HELD, encoding="utf-8"))
R["taskC"] = {"per_text": list(prevC),
              "note": "分母=每文本 T-1 个下一词位置；top1=argmax logits[t] vs ids[t+1]"}
R["taskB"] = {"samples": list(prevB), "decoding": "greedy", "n_new_tokens": GEN_N}
doneC = {r["id"] for r in prevC}
doneB = {s["id"] for s in prevB}
tot = sum(r["n_pred"] for r in prevC)
corr = sum(r["top1_correct"] for r in prevC)
corr5 = sum(r["top5_correct"] for r in prevC)


def gen20(ch, lg):
    new = []
    cur = int(lg[-1].argmax())
    for _ in range(GEN_N):
        new.append(cur)
        cur = int(ch.step(cur).argmax())
    return new


for hh in held:
    if hh["id"] in doneC and hh["id"] in doneB:
        continue
    t0 = time.time()
    ids = enc(hh["text"])
    ch = nf.NativeChain()
    lg = ch.prefill(ids)
    if hh["id"] not in doneC:
        preds = lg[:-1].argmax(1)
        tgt = np.array(ids[1:])
        c1 = int((preds == tgt).sum())
        top5 = np.argpartition(-lg[:-1], 5, axis=1)[:, :5]
        c5 = int((top5 == tgt[:, None]).any(1).sum())
        n = len(tgt)
        tot += n; corr += c1; corr5 += c5
        ex = []
        for t in range(n):
            if len(ex) < 6 and (t < 3 or preds[t] == tgt[t]):
                ex.append({"pos": t, "ctx_tail": dec(ids[max(0, t-8):t+1]),
                           "true": dec([int(tgt[t])]), "pred": dec([int(preds[t])]),
                           "hit": bool(preds[t] == tgt[t])})
        rec = {"id": hh["id"], "category": hh["category"], "n_tokens": len(ids),
               "n_pred": n, "top1_correct": c1, "top1_acc": round(c1/n, 4),
               "top5_correct": c5, "top5_acc": round(c5/n, 4), "examples": ex}
        R["taskC"]["per_text"].append(rec)
    else:
        rec = next(r for r in R["taskC"]["per_text"] if r["id"] == hh["id"])
        c1, n, c5 = rec["top1_correct"], rec["n_pred"], rec["top5_correct"]
    if hh["id"] not in doneB:
        new = gen20(ch, lg)
        cont = dec(new)
        R["taskB"]["samples"].append({"id": hh["id"], "kind": "heldout", "prefix": hh["text"],
                                      "continuation": cont, "new_ids": new})
    else:
        cont = next(s for s in prevB if s["id"] == hh["id"])["continuation"]
    el = time.time() - t0
    rec["elapsed_s"] = round(el, 1)
    save()
    log(f"{hh['id']}: top1 {c1}/{n} ({c1/n:.3f}) top5 {c5/n:.3f} | {el:.0f}s | GEN: {cont!r}")
    del lg, ch
    gc.collect()

R["taskC"]["total"] = {"n_pred": tot, "top1_correct": corr, "top1_acc": round(corr/tot, 4),
                       "top5_correct": corr5, "top5_acc": round(corr5/tot, 4)}
log(f"C total: top1 {corr}/{tot} = {corr/tot:.4f}  top5 {corr5}/{tot} = {corr5/tot:.4f}")
save()

for p in PREFIXES:
    pid = f"prefix_{p}"
    if pid in doneB:
        continue
    t0 = time.time()
    ids = enc(p)
    ch = nf.NativeChain()
    lg = ch.prefill(ids)
    new = gen20(ch, lg)
    cont = dec(new)
    R["taskB"]["samples"].append({"id": pid, "kind": "prefix", "prefix": p,
                                  "continuation": cont, "new_ids": new})
    save()
    log(f"prefix {p!r} -> {cont!r}  ({time.time()-t0:.0f}s)")
    del lg, ch
    gc.collect()

R["elapsed_total_s"] = round(time.time() - time.mktime(time.strptime(R["t0"], "%Y-%m-%d %H:%M:%S")), 1)
save()
log("DONE ->", OUT)