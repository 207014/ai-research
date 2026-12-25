#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capture real Nex per-layer hidden inputs through the llama C API.

The converter's cheap router-direction probes are useful for a smoke test,
but they do not represent the recurrent/attention hidden-state distribution
seen during normal text generation.  This tool enables llama.cpp's existing
``embeddings_layer_inp`` outputs, runs calibration texts, and stores a bounded
sample of the actual input to every layer.  It does not alter model weights.

The output is a NumPy ``.npz`` with ``layer_000`` ... ``layer_039`` arrays of
shape ``[samples, hidden]`` (float16) plus a small JSON metadata sidecar.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np


LLAMA = Path(r"C:\aimx\build\llama-vulkan\bin\Release\llama.dll")
HIDDEN = 2048
LAYERS = 40


class ModelParams(C.Structure):
    _fields_ = [
        ("devices", C.c_void_p),
        ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32),
        ("split_mode", C.c_int),
        ("load_mode", C.c_int),
        ("lazy_mode", C.c_int),
        ("main_gpu", C.c_int32),
        ("tensor_split", C.c_void_p),
        ("progress_callback", C.c_void_p),
        ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p),
        ("vocab_only", C.c_bool),
        ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool),
        ("no_host", C.c_bool),
        ("no_alloc", C.c_bool),
        ("load_mtp", C.c_bool),
    ]


class ContextParams(C.Structure):
    _fields_ = [
        ("n_ctx", C.c_uint32),
        ("n_batch", C.c_uint32),
        ("n_ubatch", C.c_uint32),
        ("n_seq_max", C.c_uint32),
        ("n_rs_seq", C.c_uint32),
        ("n_outputs_max", C.c_uint32),
        ("n_outputs_max_per_seq", C.c_uint32),
        ("n_threads", C.c_int32),
        ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int),
        ("rope_scaling_type", C.c_int),
        ("pooling_type", C.c_int),
        ("attention_type", C.c_int),
        ("flash_attn_type", C.c_int),
        ("rope_freq_base", C.c_float),
        ("rope_freq_scale", C.c_float),
        ("yarn_ext_factor", C.c_float),
        ("yarn_attn_factor", C.c_float),
        ("yarn_beta_fast", C.c_float),
        ("yarn_beta_slow", C.c_float),
        ("yarn_orig_ctx", C.c_uint32),
        ("defrag_thold", C.c_float),
        ("cb_eval", C.c_void_p),
        ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int),
        ("type_v", C.c_int),
        ("abort_callback", C.c_void_p),
        ("abort_callback_data", C.c_void_p),
        ("embeddings", C.c_bool),
        ("offload_kqv", C.c_bool),
        ("no_perf", C.c_bool),
        ("op_offload", C.c_bool),
        ("swa_full", C.c_bool),
        ("kv_unified", C.c_bool),
        ("samplers", C.c_void_p),
        ("n_samplers", C.c_size_t),
        ("ctx_other", C.c_void_p),
    ]


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


def configure_api(lib: C.CDLL) -> None:
    lib.llama_backend_init.argtypes = []
    lib.llama_backend_init.restype = None
    lib.llama_backend_free.argtypes = []
    lib.llama_backend_free.restype = None
    lib.llama_model_default_params.argtypes = []
    lib.llama_model_default_params.restype = ModelParams
    lib.llama_context_default_params.argtypes = []
    lib.llama_context_default_params.restype = ContextParams
    lib.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]
    lib.llama_model_load_from_file.restype = C.c_void_p
    lib.llama_model_free.argtypes = [C.c_void_p]
    lib.llama_model_free.restype = None
    lib.llama_init_from_model.argtypes = [C.c_void_p, ContextParams]
    lib.llama_init_from_model.restype = C.c_void_p
    lib.llama_free.argtypes = [C.c_void_p]
    lib.llama_free.restype = None
    lib.llama_model_get_vocab.argtypes = [C.c_void_p]
    lib.llama_model_get_vocab.restype = C.c_void_p
    lib.llama_tokenize.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_int32), C.c_int32, C.c_bool, C.c_bool]
    lib.llama_tokenize.restype = C.c_int32
    lib.llama_batch_get_one.argtypes = [C.POINTER(C.c_int32), C.c_int32]
    lib.llama_batch_get_one.restype = Batch
    lib.llama_decode.argtypes = [C.c_void_p, Batch]
    lib.llama_decode.restype = C.c_int32
    lib.llama_get_memory.argtypes = [C.c_void_p]
    lib.llama_get_memory.restype = C.c_void_p
    lib.llama_memory_clear.argtypes = [C.c_void_p, C.c_bool]
    lib.llama_memory_clear.restype = None
    lib.llama_set_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32, C.c_bool]
    lib.llama_set_embeddings_layer_inp.restype = None
    lib.llama_get_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32]
    lib.llama_get_embeddings_layer_inp.restype = C.POINTER(C.c_float)
    lib.llama_n_embd.argtypes = [C.c_void_p]
    lib.llama_n_embd.restype = C.c_int32
    lib.llama_n_layer.argtypes = [C.c_void_p]
    lib.llama_n_layer.restype = C.c_int32


def tokenize(lib: C.CDLL, vocab: C.c_void_p, text: str) -> list[int]:
    raw = text.encode("utf-8")
    capacity = max(256, len(raw) * 2 + 16)
    arr = (C.c_int32 * capacity)()
    n = lib.llama_tokenize(vocab, raw, len(raw), arr, capacity, True, True)
    if n < 0:
        capacity = -n + 16
        arr = (C.c_int32 * capacity)()
        n = lib.llama_tokenize(vocab, raw, len(raw), arr, capacity, True, True)
    if n < 0:
        raise RuntimeError(f"tokenization failed for {text[:40]!r}: {n}")
    return [int(arr[i]) for i in range(n)]


def iter_texts(path: Path) -> Iterable[str]:
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield line


def main() -> None:
    ap = argparse.ArgumentParser(description="采集 Nex 每层真实 hidden 输入，用于函数级专家聚类")
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-file", required=True, help="每行一条校准文本")
    ap.add_argument("--output", required=True, help="输出 .npz")
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--seed", type=int, default=20260927)
    args = ap.parse_args()
    if args.max_samples <= 0 or args.batch <= 0:
        raise ValueError("max-samples 和 batch 必须大于 0")

    lib = C.CDLL(str(LLAMA))
    configure_api(lib)
    lib.llama_backend_init()
    model = C.c_void_p()
    ctx = C.c_void_p()
    try:
        mp = lib.llama_model_default_params()
        mp.n_gpu_layers = int(args.gpu_layers)
        mp.vocab_only = False
        model = C.c_void_p(lib.llama_model_load_from_file(str(Path(args.model).resolve()).encode(), mp))
        if not model:
            raise RuntimeError("llama_model_load_from_file failed")
        hidden = int(lib.llama_n_embd(model))
        layers = int(lib.llama_n_layer(model))
        if hidden <= 0 or layers <= 0:
            raise RuntimeError(f"invalid model shape hidden={hidden}, layers={layers}")
        cp = lib.llama_context_default_params()
        cp.n_ctx = max(4096, min(32768, args.batch * 8))
        cp.n_batch = args.batch
        cp.n_ubatch = args.batch
        cp.n_seq_max = 1
        cp.n_outputs_max = args.batch
        cp.n_outputs_max_per_seq = args.batch
        cp.n_threads = min(4, max(1, os.cpu_count() or 1))
        cp.n_threads_batch = min(4, max(1, os.cpu_count() or 1))
        cp.embeddings = False
        cp.no_perf = True
        ctx = C.c_void_p(lib.llama_init_from_model(model, cp))
        if not ctx:
            raise RuntimeError("llama_init_from_model failed")
        for lid in range(layers):
            lib.llama_set_embeddings_layer_inp(ctx, lid, True)

        texts = list(iter_texts(Path(args.text_file)))
        if not texts:
            raise ValueError("校准文本为空")
        vocab = C.c_void_p(lib.llama_model_get_vocab(model))
        rng = random.Random(args.seed)
        per_layer: list[list[np.ndarray]] = [[] for _ in range(layers)]
        total_tokens = 0
        for ti, text in enumerate(texts):
            ids = tokenize(lib, vocab, text)
            if not ids:
                continue
            # A separate sequence per text keeps recurrent state boundaries
            # honest.  The model memory is cleared before the next text.
            lib.llama_memory_clear(lib.llama_get_memory(ctx), True)
            for start in range(0, len(ids), args.batch):
                chunk = ids[start : start + args.batch]
                carr = (C.c_int32 * len(chunk))(*chunk)
                batch = lib.llama_batch_get_one(carr, len(chunk))
                rc = int(lib.llama_decode(ctx, batch))
                if rc != 0:
                    raise RuntimeError(f"llama_decode failed text={ti} offset={start} rc={rc}")
                for lid in range(layers):
                    ptr = lib.llama_get_embeddings_layer_inp(ctx, lid)
                    if not ptr:
                        raise RuntimeError(f"layer {lid} hidden output is null")
                    view = np.ctypeslib.as_array(ptr, shape=(args.batch * hidden,))
                    per_layer[lid].append(np.array(view[: len(chunk) * hidden], copy=True).reshape(len(chunk), hidden))
                    # Sampling is applied after capture so every layer sees
                    # exactly the same token rows.
                total_tokens += len(chunk)

        arrays: dict[str, np.ndarray] = {}
        for lid, parts in enumerate(per_layer):
            if not parts:
                raise RuntimeError(f"layer {lid} collected no hidden states")
            joined = np.concatenate(parts, axis=0)
            if len(joined) > args.max_samples:
                idx = sorted(rng.sample(range(len(joined)), args.max_samples))
                joined = joined[idx]
            arrays[f"layer_{lid:03d}"] = joined.astype(np.float16)
        out = Path(args.output).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        meta = {
            "model": str(Path(args.model).resolve()),
            "text_file": str(Path(args.text_file).resolve()),
            "hidden": hidden,
            "layers": layers,
            "total_tokens": total_tokens,
            "samples_per_layer": {k: int(v.shape[0]) for k, v in arrays.items()},
            "dtype": "float16",
            "seed": args.seed,
        }
        out.with_suffix(out.suffix + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    finally:
        if ctx:
            lib.llama_free(ctx)
        if model:
            lib.llama_model_free(model)
        lib.llama_backend_free()


if __name__ == "__main__":
    main()

