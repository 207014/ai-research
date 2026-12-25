# -*- coding: utf-8 -*-
"""int8 同源 numpy 参照生成（内存安全版）。
monkeypatch native_full：load → int8 反量化（非专家权重，临时）；moe_fast → 逐 expert 反量化
（与 torch expert_weight 同式，峰值 ~12MiB 而非 3GiB/层）。这样 torch(int8) vs numpy(int8)
是同权重同公式对拍（rel≤1e-3 门）。产物 _gate_ref_int8.npz。不改 native_full 源码。
逐序列落盘（_tmp_*_int8.npy），断点续传。
"""
import os, sys, time, gc
os.environ["USE_Q8"] = "0"; os.environ["FAST"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "18"; os.environ["OMP_NUM_THREADS"] = "18"
sys.path.insert(0, r"C:\权重研究\tmp_psi")
from pathlib import Path
import numpy as np
import native_full as nf

INT8_MM = Path(r"D:\权重研究_dump\qwen4_int8_mmap")
ROOT = Path(r"C:\权重研究")
_i8cache = {}
_orig_load = nf.load


def _parts(n):
    if n not in _i8cache:
        _i8cache[n] = (np.load(INT8_MM / (n + ".q.npy"), mmap_mode="r"),
                       np.load(INT8_MM / (n + ".scale.npy"), mmap_mode="r"))
    return _i8cache[n]


def load_int8(n):
    qf = INT8_MM / (n + ".q.npy")
    if qf.exists():
        q, s = _parts(n)
        return q.astype(np.float32) * s   # 临时，不缓存稠密
    return _orig_load(n)


def moe_int8(x, L):
    """nf.moe_fast 同式，但专家逐 e 反量化（内存安全）。路由/归一/共享专家完全同式。"""
    T = x.shape[0]
    router = load_int8(f"blk_{L}_ffn_gate_inp_weight")
    scores = x @ router.T
    idx = np.argsort(-scores, axis=1)[:, :8]
    p = np.exp(scores - scores.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    w = np.take_along_axis(p, idx, 1); w /= w.sum(1, keepdims=True)
    gq, gs = _parts(f"blk_{L}_ffn_gate_exps_weight")
    uq, us = _parts(f"blk_{L}_ffn_up_exps_weight")
    dq, ds = _parts(f"blk_{L}_ffn_down_exps_weight")
    out = np.zeros((T, 2048), dtype=np.float32)
    flat = idx.ravel()
    order = np.argsort(flat, kind="stable")
    sf = flat[order]
    bounds = np.searchsorted(sf, np.arange(257))
    wf = w.ravel()[order]
    for e in range(256):
        a, b = bounds[e], bounds[e+1]
        if a == b:
            continue
        rows = order[a:b] // 8
        xe = x[rows]
        ge = gq[e].astype(np.float32) * gs[e]
        ue = uq[e].astype(np.float32) * us[e]
        de = dq[e].astype(np.float32) * ds[e]
        h = nf.silu(xe @ ge.T) * (xe @ ue.T)
        out[rows] += wf[a:b][:, None] * (h @ de.T)
    gsh = load_int8(f"blk_{L}_ffn_gate_shexp_weight"); ush = load_int8(f"blk_{L}_ffn_up_shexp_weight")
    dsh = load_int8(f"blk_{L}_ffn_down_shexp_weight"); gi = load_int8(f"blk_{L}_ffn_gate_inp_shexp_weight")
    shh = nf.silu(x @ gsh.T) * (x @ ush.T)
    sh = shh @ dsh.T
    return out + sh * nf.sig(x @ gi)[:, None], idx


nf.load = load_int8
nf.moe_fast = moe_int8

# NativeChain.__init__ 直接 np.load f32 emb（绕过 load）⇒ 子类覆盖为 int8 反量化，与 torch 同源。
_OrigChain = nf.NativeChain
_emb_int8 = None


class _Int8Chain(_OrigChain):
    def __init__(self):
        super().__init__()
        global _emb_int8
        if _emb_int8 is None:
            q, s = _parts("token_embd_weight")
            _emb_int8 = q.astype(np.float32) * s   # 一次反量化，缓存（2GiB，与 torch frozen emb 同值）
        self._emb = _emb_int8


nf.NativeChain = _Int8Chain


def fwd(ids, tag):
    tmp = ROOT / "tmp_psi" / f"_tmp_{tag}_int8.npy"
    if tmp.exists():
        print(f"{tag}: reused", flush=True)
        return np.load(tmp)
    t0 = time.time()
    lg = nf.forward(ids)
    np.save(tmp, lg.astype(np.float32))
    print(f"{tag} int8 ref: {time.time()-t0:.1f}s", flush=True)
    gc.collect()
    return lg.astype(np.float32)


def gen():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json")
    out = {}
    ids16 = np.load(ROOT / "tmp_psi" / "_gate_ref_ids.npy").tolist()
    out["t16_ids"] = np.array(ids16); out["t16_logits"] = fwd(ids16, "t16")
    ids50 = np.load(ROOT / "tmp_psi" / "_gate_ref_long_ids.npy").tolist()
    out["t50_ids"] = np.array(ids50); out["t50_logits"] = fwd(ids50, "t50")
    for sit, said in [("我去商店", "买东西"), ("我饿了", "找吃的"), ("天冷了", "加衣服")]:
        pre = f"用户：{sit}\n助手："
        ids = tk.encode(pre + said, add_special_tokens=False).ids
        npre = len(tk.encode(pre, add_special_tokens=False).ids)
        lg = fwd(ids, f"probe_{sit}")
        out[f"probe_{sit}_ids"] = np.array(ids)
        out[f"probe_{sit}_npre"] = np.array(npre)
        out[f"probe_{sit}_logits"] = lg
    np.savez(ROOT / "tmp_psi" / "_gate_ref_int8.npz", **out)
    print("saved _gate_ref_int8.npz", flush=True)


if __name__ == "__main__":
    gen()