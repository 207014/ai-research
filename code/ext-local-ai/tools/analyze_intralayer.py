# -*- coding: utf-8 -*-
"""层内低秩谱：W 本身的前 256 个奇异值能量占比。只读。"""
import json, numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
GGUF = r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf"
LAYERS = [0, 16, 32, 48]; KINDS = ["ffn_gate", "ffn_down", "attn_qkv", "ssm_out"]
NP_ = 256
rd = GGUFReader(GGUF, mode="r"); tmap = {t.name: t for t in rd.tensors}
rng = np.random.RandomState(7)
out = {}
for kind in KINDS:
    for li in LAYERS:
        nm = "blk.%d.%s.weight" % (li, kind)
        if nm not in tmap: continue
        t = tmap[nm]; ne = [int(x) for x in t.shape]
        W = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(ne[1], ne[0])
        m, n = W.shape
        Om = rng.randn(n, NP_).astype(np.float32); Y = W @ Om; Q, _ = np.linalg.qr(Y); B = Q.T @ W
        s = np.linalg.svd(B, compute_uv=False); en = s**2; tot = float(en.sum())
        cum = np.cumsum(en)/tot
        def at(r): return float(cum[min(r, NP_)-1])
        out["%s_L%d" % (kind, li)] = {"shape":[m,n], "top1":float(en[0]/tot), "top16":at(16), "top64":at(64), "top128":at(128), "top256":at(256)}
        print("%-9s L%-3d %sx%s top1=%.3f top16=%.3f top64=%.3f top256=%.3f" % (kind, li, m, n, en[0]/tot, at(16), at(64), at(256)), flush=True)
        del W, Y, Q, B
json.dump(out, open(r"C:\本地AI\_diag\intralayer_spectrum.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("done")
