# -*- coding: utf-8 -*-
"""层内低秩谱（修正版）：以 ||W||_F^2 为分母，给出绝对能量占比。只读。"""
import json, numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
GGUF = r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf"
LAYERS = [0, 16, 32, 48]; KINDS = ["ffn_gate", "ffn_down", "attn_qkv", "ssm_out"]
NP_ = 512
rd = GGUFReader(GGUF, mode="r"); tmap = {t.name: t for t in rd.tensors}
rng = np.random.RandomState(11)
out = {}
for kind in KINDS:
    for li in LAYERS:
        nm = "blk.%d.%s.weight" % (li, kind)
        if nm not in tmap: continue
        t = tmap[nm]; ne = [int(x) for x in t.shape]
        W = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(ne[1], ne[0])
        m, n = W.shape
        fro2 = float(np.sum(W.astype(np.float64)**2))       # 真实总能量
        Om = rng.randn(n, NP_).astype(np.float32)
        Y = W @ Om; Q, _ = np.linalg.qr(Y); B = Q.T @ W
        s = np.linalg.svd(B, compute_uv=False); en = (s.astype(np.float64))**2
        sampled = float(en.sum())
        cum = np.cumsum(en) / fro2                            # 绝对占比
        rec = {"shape":[m,n], "fro2":fro2, "sampled_frac": sampled/fro2,
               "top1":float(cum[0]), "top16":float(cum[15]), "top64":float(cum[63]),
               "top128":float(cum[127]), "top256":float(cum[255]), "top512":float(cum[511])}
        # 达到 50/80/90% 总能量所需秩（若采样内达到）
        for p in (0.5, 0.8, 0.9):
            idx = int(np.searchsorted(cum, p))
            rec["rank_for_%d" % int(p*100)] = (idx+1) if idx < NP_ else None
        out["%s_L%d" % (kind, li)] = rec
        print("%-9s L%-3d %5dx%-5d 采样覆盖率%.3f | top1=%.3f top16=%.3f top64=%.3f top256=%.3f | rank@50%%=%s rank@80%%=%s rank@90%%=%s"
              % (kind, li, m, n, sampled/fro2, cum[0], cum[15], cum[63], cum[255], rec["rank_for_50"], rec["rank_for_80"], rec["rank_for_90"]), flush=True)
        del W, Y, Q, B
json.dump(out, open(r"C:\本地AI\_diag\intralayer_spectrum_fixed.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("done")
