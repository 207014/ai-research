# -*- coding: utf-8 -*-
"""G1b 端到端验证：把"顺序 greedy 生成"与"分批一次性解码"的 argmax 链逐位置比对。
这才是推测解码真正依赖的性质：argmax 链是否一致。"""
import argparse, ctypes as C, json
from pathlib import Path
import numpy as np
exec(open(r"C:\本地AI\tools\g1_batch_numeric.py", encoding="utf-8").read().split("def main()")[0])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--ngl", type=int, default=41)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gen", type=int, default=32, help="生成多少 token 做比对")
    ap.add_argument("--chunk", type=int, default=8, help="每个批次多大")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lib = C.CDLL(str(LLAMA)); bind(lib); lib.llama_backend_init()
    print("[1] 载入模型 ngl=%d ..." % a.ngl, flush=True)
    mp = lib.llama_model_default_params(); mp.n_gpu_layers = a.ngl
    model = lib.llama_model_load_from_file(a.model.encode(), mp)
    vocab = lib.llama_model_get_vocab(model); n_vocab = int(lib.llama_vocab_n_tokens(vocab))
    text = Path(a.prompt_file).read_text(encoding="utf-8", errors="ignore")
    pids = tok_ids(lib, vocab, text)
    print("[2] prompt tokens =", len(pids), " n_vocab =", n_vocab, flush=True)

    def new_ctx():
        cp = lib.llama_context_default_params()
        cp.n_ctx = a.ctx; cp.n_batch = a.ctx; cp.n_ubatch = min(512, a.ctx)
        cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = a.threads
        cp.flash_attn_type = 1
        return lib.llama_init_from_model(model, cp)

    def logits_at(ctx, i):
        p = lib.llama_get_logits_ith(ctx, i)
        return np.ctypeslib.as_array(p, shape=(n_vocab,)).astype(np.float32)

    # 路径 B：逐 token greedy 生成
    ctxB = new_ctx()
    b, k = make_batch(pids, list(range(len(pids))), [False]*(len(pids)-1) + [True])
    assert lib.llama_decode(ctxB, b) == 0
    seqB = []; next_tok = int(logits_at(ctxB, len(pids) - 1).argmax())
    for step in range(a.gen):
        seqB.append(next_tok)
        bi, ki = make_batch([next_tok], [len(pids) + step], [True])
        assert lib.llama_decode(ctxB, bi) == 0
        next_tok = int(logits_at(ctxB, 0).argmax())
    print("[3] 顺序 greedy 前 %d 个 token: %s" % (a.gen, seqB[:12]), flush=True)

    # 路径 A：把这些 token 按 chunk 分批一次性解码
    ctxA = new_ctx()
    b2, k2 = make_batch(pids, list(range(len(pids))), [False]*(len(pids)-1) + [True])
    assert lib.llama_decode(ctxA, b2) == 0
    seqA = []; pos = len(pids); i = 0
    while i < a.gen:
        ch = seqB[i:i+a.chunk]
        ba, ka = make_batch(ch, list(range(pos, pos+len(ch))), [True]*len(ch))
        assert lib.llama_decode(ctxA, ba) == 0
        for j in range(len(ch)):
            seqA.append(int(logits_at(ctxA, j).argmax()))
        pos += len(ch); i += len(ch)

    same = sum(1 for x, y in zip(seqA, seqB) if x == y)
    print("[4] 分批解码 argmax 链 vs 顺序链：%d/%d 相同" % (same, a.gen), flush=True)
    diffs = [{"i": i, "seq": seqB[i], "batch": seqA[i]} for i in range(a.gen) if seqA[i] != seqB[i]]
    if diffs: print("    第一个分歧:", diffs[0], flush=True)
    res = {"gen": a.gen, "chunk": a.chunk, "ngl": a.ngl, "prompt_tokens": len(pids),
           "agree": same, "total": a.gen, "all_same": same == a.gen, "diffs": diffs[:10],
           "seqB": seqB, "seqA": seqA}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done]", a.out, "| 全同 =", res["all_same"], flush=True)
    lib.llama_free(ctxA); lib.llama_free(ctxB); lib.llama_model_free(model); lib.llama_backend_free()

main()
