# -*- coding: utf-8 -*-
"""测量 dense 27B 真实 FFN 激活稀疏度与热神经元覆盖率（修正版：走 quants.dequantize）。
只读，不改模型、不写项目目录。"""
import os, json, time
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF = r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf"
NPZ  = r"C:\本地AI\_diag\hidden_small.npz"
OUT  = r"C:\本地AI\_diag\sparsity_report.json"
SAMPLE_PER_LAYER = 16
LAYERS_TO_CHECK  = [0, 16, 32, 48, 63]

rd = GGUFReader(GGUF, mode="r")
tmap = {t.name: t for t in rd.tensors}
d = np.load(NPZ)
print("hidden layers:", len(d.keys()), "shape:", d[sorted(d.keys())[0]].shape, flush=True)

def load_W(layer, kind):
    """返回 [out, in] 的 float32 权重（ggml ne=(in,out) -> reshape(out,in)）"""
    t = tmap["blk.%d.%s.weight" % (layer, kind)]
    ne = [int(x) for x in t.shape]           # [in, out]
    raw = t.data
    q = t.tensor_type
    flat = dequantize(raw, q) if raw.dtype == np.uint8 else np.asarray(raw, dtype=np.float32)
    n_in, n_out = ne[0], ne[1]
    return np.asarray(flat, dtype=np.float32).reshape(n_out, n_in), (n_in, n_out)

def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

report = {"model": os.path.basename(GGUF), "samples_per_layer": SAMPLE_PER_LAYER, "layers": {}}
for li in LAYERS_TO_CHECK:
    key = "layer_%03d" % li
    if key not in d:
        continue
    h = np.asarray(d[key][:SAMPLE_PER_LAYER], dtype=np.float32)
    t0 = time.time()
    Wg, sg = load_W(li, "ffn_gate")   # [17408, 5120]
    Wu, su = load_W(li, "ffn_up")
    Wd, sd = load_W(li, "ffn_down")   # [5120, 17408]
    gate_pre = h @ Wg.T               # [S,17408]
    up_pre   = h @ Wu.T
    act = silu(gate_pre) * up_pre
    down_norm = np.linalg.norm(Wd, axis=0)   # 每个中间神经元的输出权重范数 [17408]
    score = np.mean(np.abs(act), axis=0) * down_norm
    total = float(np.sum(score))
    order = np.argsort(-score)
    cum = np.cumsum(score[order]) / max(total, 1e-30)
    n = score.shape[0]
    def k_for(p):
        k = int(np.searchsorted(cum, p) + 1); return k, k / n
    amax = float(np.max(np.abs(act)))
    eps = {("%.0e" % e): float(np.mean(np.abs(act) < e * amax)) for e in [1e-6,1e-5,1e-4,1e-3,1e-2]}
    k90,r90 = k_for(0.90); k95,r95 = k_for(0.95); k99,r99 = k_for(0.99)
    report["layers"][str(li)] = {"shapes":{"gate":sg,"up":su,"down":sd},"inter":n,
        "act_sparsity_rel":eps,
        "neurons_for_90pct":k90,"ratio_90pct":r90,"neurons_for_95pct":k95,"ratio_95pct":r95,
        "neurons_for_99pct":k99,"ratio_99pct":r99,
        "top10pct_energy":float(cum[int(n*0.10)-1]),"top20pct_energy":float(cum[int(n*0.20)-1]),
        "top30pct_energy":float(cum[int(n*0.30)-1])}
    print("L%-3d 稀疏(|act|<0.001*max)=%.1f%% | 覆盖90%%输出需 %.1f%% 神经元(%d/%d) | 前10%%/20%%/30%%神经元能量占比 %.1f%%/%.1f%%/%.1f%% | %.0fs"
          % (li, eps["1e-03"]*100, r90*100, k90, n, cum[int(n*0.10)-1]*100, cum[int(n*0.20)-1]*100, cum[int(n*0.30)-1]*100, time.time()-t0), flush=True)
    del Wg, Wu, Wd, gate_pre, up_pre, act

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("报告:", OUT, flush=True)
