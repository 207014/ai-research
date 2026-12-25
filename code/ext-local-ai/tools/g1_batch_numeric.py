# -*- coding: utf-8 -*-
"""G1 前置实验：Vulkan 上 batch=1 vs batch=gamma 的数值一致性
判据：逐位置 max|logit差| < 1e-5（照搬小梦 J4 门禁）
只读模型；显存约 12.7 GB（ngl=41）；内存受控。"""
import argparse, ctypes as C, json, sys, time
from pathlib import Path
import numpy as np

LLAMA = Path(r"D:\aimx\build\llama-vulkan\bin\Release\llama.dll")

class ModelParams(C.Structure):
    _fields_ = [("devices", C.c_void_p), ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32), ("split_mode", C.c_int), ("load_mode", C.c_int),
        ("lazy_mode", C.c_int), ("main_gpu", C.c_int32), ("tensor_split", C.c_void_p),
        ("progress_callback", C.c_void_p), ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p), ("vocab_only", C.c_bool), ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool), ("no_host", C.c_bool), ("no_alloc", C.c_bool), ("load_mtp", C.c_bool)]

class ContextParams(C.Structure):
    _fields_ = [("n_ctx", C.c_uint32), ("n_batch", C.c_uint32), ("n_ubatch", C.c_uint32),
        ("n_seq_max", C.c_uint32), ("n_rs_seq", C.c_uint32), ("n_outputs_max", C.c_uint32),
        ("n_outputs_max_per_seq", C.c_uint32), ("n_threads", C.c_int32), ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int), ("rope_scaling_type", C.c_int), ("pooling_type", C.c_int),
        ("attention_type", C.c_int), ("flash_attn_type", C.c_int), ("rope_freq_base", C.c_float),
        ("rope_freq_scale", C.c_float), ("yarn_ext_factor", C.c_float), ("yarn_attn_factor", C.c_float),
        ("yarn_beta_fast", C.c_float), ("yarn_beta_slow", C.c_float), ("yarn_orig_ctx", C.c_uint32),
        ("defrag_thold", C.c_float), ("cb_eval", C.c_void_p), ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int), ("type_v", C.c_int), ("abort_callback", C.c_void_p),
        ("abort_callback_data", C.c_void_p), ("embeddings", C.c_bool), ("offload_kqv", C.c_bool),
        ("no_perf", C.c_bool), ("op_offload", C.c_bool), ("swa_full", C.c_bool),
        ("kv_unified", C.c_bool), ("samplers", C.c_void_p), ("n_samplers", C.c_size_t), ("ctx_other", C.c_void_p)]

class Batch(C.Structure):
    _fields_ = [("n_tokens", C.c_int32), ("token", C.POINTER(C.c_int32)), ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)), ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))), ("logits", C.POINTER(C.c_int8))]

def bind(lib):
    lib.llama_backend_init.argtypes = []; lib.llama_backend_init.restype = None
    lib.llama_backend_free.argtypes = []; lib.llama_backend_free.restype = None
    lib.llama_model_default_params.argtypes = []; lib.llama_model_default_params.restype = ModelParams
    lib.llama_context_default_params.argtypes = []; lib.llama_context_default_params.restype = ContextParams
    lib.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]; lib.llama_model_load_from_file.restype = C.c_void_p
    lib.llama_model_free.argtypes = [C.c_void_p]; lib.llama_model_free.restype = None
    lib.llama_init_from_model.argtypes = [C.c_void_p, ContextParams]; lib.llama_init_from_model.restype = C.c_void_p
    lib.llama_free.argtypes = [C.c_void_p]; lib.llama_free.restype = None
    lib.llama_model_get_vocab.argtypes = [C.c_void_p]; lib.llama_model_get_vocab.restype = C.c_void_p
    lib.llama_vocab_n_tokens.argtypes = [C.c_void_p]; lib.llama_vocab_n_tokens.restype = C.c_int32
    lib.llama_tokenize.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_int32), C.c_int32, C.c_bool, C.c_bool]
    lib.llama_tokenize.restype = C.c_int32
    lib.llama_batch_get_one.argtypes = [C.POINTER(C.c_int32), C.c_int32]; lib.llama_batch_get_one.restype = Batch
    lib.llama_decode.argtypes = [C.c_void_p, Batch]; lib.llama_decode.restype = C.c_int32
    lib.llama_get_logits.argtypes = [C.c_void_p]; lib.llama_get_logits.restype = C.POINTER(C.c_float)
    lib.llama_get_logits_ith.argtypes = [C.c_void_p, C.c_int32]; lib.llama_get_logits_ith.restype = C.POINTER(C.c_float)
    lib.llama_memory_clear.argtypes = [C.c_void_p, C.c_bool] if hasattr(lib, "llama_memory_clear") else None

def tok_ids(lib, vocab, text, add_special=True):
    raw = text.encode("utf-8"); cap = max(512, len(raw) * 2 + 32)
    arr = (C.c_int32 * cap)()
    n = lib.llama_tokenize(vocab, raw, len(raw), arr, cap, add_special, True)
    if n < 0:
        cap = -n + 32; arr = (C.c_int32 * cap)()
        n = lib.llama_tokenize(vocab, raw, len(raw), arr, cap, add_special, True)
    if n < 0: raise RuntimeError("tokenize failed %d" % n)
    return [int(arr[i]) for i in range(n)]

def make_batch(ids, positions, want_logits):
    n = len(ids)
    tok = (C.c_int32 * n)(*ids)
    pos = (C.c_int32 * n)(*positions)
    nseq = (C.c_int32 * n)(*([1] * n))
    seq0 = (C.c_int32 * 1)(0)
    seqs = (C.POINTER(C.c_int32) * n)(*[C.cast(seq0, C.POINTER(C.c_int32))] * n)
    lg = (C.c_int8 * n)(*([1 if w else 0 for w in want_logits]))
    b = Batch(); b.n_tokens = n
    b.token = C.cast(tok, C.POINTER(C.c_int32)); b.embd = None
    b.pos = C.cast(pos, C.POINTER(C.c_int32)); b.n_seq_id = C.cast(nseq, C.POINTER(C.c_int32))
    b.seq_id = C.cast(seqs, C.POINTER(C.POINTER(C.c_int32))); b.logits = C.cast(lg, C.POINTER(C.c_int8))
    return b, (tok, pos, nseq, seq0, seqs, lg)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--ngl", type=int, default=41)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gammas", default="2,4,8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lib = C.CDLL(str(LLAMA)); bind(lib); lib.llama_backend_init()
    print("[1] 载入模型 (ngl=%d) ..." % a.ngl, flush=True)
    mp = lib.llama_model_default_params(); mp.n_gpu_layers = a.ngl
    model = lib.llama_model_load_from_file(a.model.encode(), mp)
    if not model: raise RuntimeError("模型载入失败")
    vocab = lib.llama_model_get_vocab(model)
    n_vocab = int(lib.llama_vocab_n_tokens(vocab))
    print("    n_vocab =", n_vocab, flush=True)

    def new_ctx():
        cp = lib.llama_context_default_params()
        cp.n_ctx = a.ctx; cp.n_batch = a.ctx; cp.n_ubatch = min(512, a.ctx)
        cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = a.threads
        cp.flash_attn_type = 1
        return lib.llama_init_from_model(model, cp)

    text = Path(a.prompt_file).read_text(encoding="utf-8", errors="ignore")
    pids = tok_ids(lib, vocab, text)
    print("[2] prompt tokens =", len(pids), flush=True)

    result = {"prompt_tokens": len(pids), "n_vocab": n_vocab, "ngl": a.ngl, "runs": []}

    for gamma in [int(x) for x in a.gammas.split(",")]:
        drafts = pids[-gamma:] if len(pids) > gamma else pids[:]
        prompt = pids[:-gamma]
        base = len(prompt)
        print("[run] gamma=%d  prompt=%d  drafts=%s" % (gamma, base, drafts), flush=True)

        # A 路径：一次 decode gamma 个（要每个位置的 logits）
        ctxA = new_ctx()
        b0, keep0 = make_batch(prompt, list(range(base)), [False] * (base - 1) + [True])
        rc = lib.llama_decode(ctxA, b0)
        if rc != 0: raise RuntimeError("A prompt decode rc=%d" % rc)
        bA, keepA = make_batch(drafts, list(range(base, base + gamma)), [True] * gamma)
        rc = lib.llama_decode(ctxA, bA)
        if rc != 0: raise RuntimeError("A batch decode rc=%d" % rc)
        LA = []
        for i in range(gamma):
            p = lib.llama_get_logits_ith(ctxA, i)
            LA.append(np.ctypeslib.as_array(p, shape=(n_vocab,)).astype(np.float32).copy())

        # B 路径：逐个 decode
        ctxB = new_ctx()
        b1, keep1 = make_batch(prompt, list(range(base)), [False] * (base - 1) + [True])
        rc = lib.llama_decode(ctxB, b1)
        if rc != 0: raise RuntimeError("B prompt decode rc=%d" % rc)
        LB = []
        for i in range(gamma):
            bi, keepi = make_batch([drafts[i]], [base + i], [True])
            rc = lib.llama_decode(ctxB, bi)
            if rc != 0: raise RuntimeError("B step %d rc=%d" % (i, rc))
            p = lib.llama_get_logits_ith(ctxB, 0)
            LB.append(np.ctypeslib.as_array(p, shape=(n_vocab,)).astype(np.float32).copy())

        per_pos = []
        for i in range(gamma):
            d = np.abs(LA[i] - LB[i])
            per_pos.append({"pos": i, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                            "argmax_A": int(LA[i].argmax()), "argmax_B": int(LB[i].argmax()),
                            "argmax_equal": bool(int(LA[i].argmax()) == int(LB[i].argmax()))})
            print("    pos %d: max|d|=%.3e  argmax A=%d B=%d %s" % (i, per_pos[-1]["max_abs_diff"],
                  per_pos[-1]["argmax_A"], per_pos[-1]["argmax_B"], "OK" if per_pos[-1]["argmax_equal"] else "**不同**"), flush=True)

        result["runs"].append({"gamma": gamma, "per_pos": per_pos,
                               "max_abs_diff": max(p["max_abs_diff"] for p in per_pos),
                               "all_argmax_equal": all(p["argmax_equal"] for p in per_pos)})
        lib.llama_free(ctxA); lib.llama_free(ctxB)
        del LA, LB

    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] 报告:", a.out, flush=True)
    for r in result["runs"]:
        print("   gamma=%d  max|Δ|=%.3e  argmax 全同=%s" % (r["gamma"], r["max_abs_diff"], r["all_argmax_equal"]))
    lib.llama_model_free(model); lib.llama_backend_free()

main()
