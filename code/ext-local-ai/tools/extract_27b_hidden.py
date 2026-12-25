# -*- coding: utf-8 -*-
"""决定性实验：27B 的隐藏态里，"乘积"是否可线性读出？
逐层探针：对每一层的隐藏态做同一个最小范数最小二乘读数器，看留出宏平均。
全部同一套切分：训练乘积 {1,2,3,6,9} / 留出 {0,4,5,7,8}
"""
import argparse, ctypes as C, json, time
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

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ngl", type=int, default=41)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()

lib = C.CDLL(str(LLAMA))
lib.llama_backend_init.argtypes = []; lib.llama_backend_init.restype = None
lib.llama_model_default_params.argtypes = []; lib.llama_model_default_params.restype = ModelParams
lib.llama_context_default_params.argtypes = []; lib.llama_context_default_params.restype = ContextParams
lib.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]; lib.llama_model_load_from_file.restype = C.c_void_p
lib.llama_init_from_model.argtypes = [C.c_void_p, ContextParams]; lib.llama_init_from_model.restype = C.c_void_p
lib.llama_model_get_vocab.argtypes = [C.c_void_p]; lib.llama_model_get_vocab.restype = C.c_void_p
lib.llama_tokenize.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_int32), C.c_int32, C.c_bool, C.c_bool]
lib.llama_tokenize.restype = C.c_int32
lib.llama_batch_get_one.argtypes = [C.POINTER(C.c_int32), C.c_int32]; lib.llama_batch_get_one.restype = Batch
lib.llama_decode.argtypes = [C.c_void_p, Batch]; lib.llama_decode.restype = C.c_int32
lib.llama_get_memory.argtypes = [C.c_void_p]; lib.llama_get_memory.restype = C.c_void_p
lib.llama_memory_clear.argtypes = [C.c_void_p, C.c_bool]; lib.llama_memory_clear.restype = None
lib.llama_set_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32, C.c_bool]; lib.llama_set_embeddings_layer_inp.restype = None
lib.llama_get_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32]; lib.llama_get_embeddings_layer_inp.restype = C.POINTER(C.c_float)
lib.llama_n_embd.argtypes = [C.c_void_p]; lib.llama_n_embd.restype = C.c_int32
lib.llama_n_layer.argtypes = [C.c_void_p]; lib.llama_n_layer.restype = C.c_int32
lib.llama_model_free.argtypes = [C.c_void_p]; lib.llama_free.argtypes = [C.c_void_p]

print("[1] 载入 27B (ngl=%d) ..." % a.ngl, flush=True)
t0 = time.time()
mp = lib.llama_model_default_params(); mp.n_gpu_layers = a.ngl
model = lib.llama_model_load_from_file(a.model.encode(), mp)
if not model: raise RuntimeError("load failed")
hidden = int(lib.llama_n_embd(model)); layers = int(lib.llama_n_layer(model))
print("    hidden=%d layers=%d  载入 %.0fs" % (hidden, layers, time.time()-t0), flush=True)

cp = lib.llama_context_default_params()
cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1
cp.n_outputs_max = 512; cp.n_outputs_max_per_seq = 512
cp.n_threads = a.threads; cp.n_threads_batch = a.threads; cp.flash_attn_type = 1; cp.no_perf = True
ctx = lib.llama_init_from_model(model, cp)
for lid in range(layers): lib.llama_set_embeddings_layer_inp(ctx, lid, True)
vocab = lib.llama_model_get_vocab(model)

def tok_ids(text):
    raw = text.encode(); cap = 256
    arr = (C.c_int32 * cap)()
    n = lib.llama_tokenize(vocab, raw, len(raw), arr, cap, True, True)
    if n < 0: raise RuntimeError("tokenize fail")
    return [int(arr[i]) for i in range(n)]

TRAIN_P = {1,2,3,6,9}; HOLD_P = {0,4,5,7,8}
pairs = [(x,y) for x in range(10) for y in range(10) if x*y in TRAIN_P or x*y in HOLD_P]
print("[2] 题目 %d 道（训练 %d / 留出 %d）" % (len(pairs),
      sum(1 for x,y in pairs if x*y in TRAIN_P), sum(1 for x,y in pairs if x*y in HOLD_P)), flush=True)

feats = np.zeros((len(pairs), layers, hidden), dtype=np.float32)
for i, (x, y) in enumerate(pairs):
    ids = tok_ids("%d*%d=" % (x, y))
    lib.llama_memory_clear(lib.llama_get_memory(ctx), True)
    carr = (C.c_int32 * len(ids))(*ids)
    rc = lib.llama_decode(ctx, lib.llama_batch_get_one(carr, len(ids)))
    if rc != 0: raise RuntimeError("decode rc=%d at %d*%d" % (rc, x, y))
    for lid in range(layers):
        ptr = lib.llama_get_embeddings_layer_inp(ctx, lid)
        if not ptr: raise RuntimeError("null layer %d" % lid)
        v = np.ctypeslib.as_array(ptr, shape=(512*hidden,))
        feats[i, lid] = np.array(v[(len(ids)-1)*hidden : len(ids)*hidden], copy=True)
print("[3] 隐藏态提取完成 %.0fs  形状 %s" % (time.time()-t0, feats.shape), flush=True)

np.savez_compressed(a.out, feats=feats, pairs=np.array(pairs), train_mask=np.array([x*y in TRAIN_P for x,y in pairs]))
print("[4] 已存", a.out, flush=True)
lib.llama_free(ctx); lib.llama_model_free(model)
print("[done] %.0fs" % (time.time()-t0), flush=True)
