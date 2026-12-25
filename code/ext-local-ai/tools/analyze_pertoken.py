# -*- coding: utf-8 -*-
"""逐 token 分析：每个 token 需要多少神经元才能覆盖 90% 输出；跨 token 的热集并集有多大。"""
import json
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF = r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf"
NPZ  = r"C:\本地AI\_diag\hidden_small.npz"
OUT  = r"C:\本地AI\_diag\pertoken_report.json"
LAYERS = [0, 8, 16, 24, 32, 40, 48, 56, 63]
NS = 64

rd = GGUFReader(GGUF, mode="r"); tmap = {t.name: t for t in rd.tensors}
d = np.load(NPZ)

def load_W(layer, kind):
    t = tmap["blk.%d.%s.weight" % (layer, kind)]
    ne = [int(x) for x in t.shape]
    flat = dequantize(t.data, t.tensor_type)
    return np.asarray(flat, dtype=np.float32).reshape(ne[1], ne[0])

def silu(x): return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

res = {}
for li in LAYERS:
    h = np.asarray(d["layer_%03d" % li][:NS], dtype=np.float32)
    Wg = load_W(li,"ffn_gate"); Wu = load_W(li,"ffn_up"); Wd = load_W(li,"ffn_down")
    act = silu(h @ Wg.T) * (h @ Wu.T)                # [S, I]
    dn = np.linalg.norm(Wd, axis=0)                  # [I]
    contrib = np.abs(act) * dn[None, :]              # [S, I]
    tot = contrib.sum(axis=1, keepdims=True)
    rel = contrib / np.maximum(tot, 1e-30)
    order = np.argsort(-rel, axis=1)
    sorted_rel = np.take_along_axis(rel, order, axis=1)
    cum = np.cumsum(sorted_rel, axis=1)
    n = rel.shape[1]
    k90 = (np.searchsorted(cum[0], 0.90) + 1)
    ks = []
    sets = []
    for s in range(rel.shape[0]):
        k = int(np.searchsorted(cum[s], 0.90) + 1)
        ks.append(k); sets.append(set(order[s, :k].tolist()))
    ks = np.array(ks)
    union = set().union(*sets)
    inter = set.intersection(*sets)
    pair = []
    for i in range(0, min(len(sets), 12)):
        for j in range(i+1, min(len(sets), 12)):
            a, b = sets[i], sets[j]
            pair.append(len(a & b) / max(1, len(a | b)))
    res[str(li)] = {"samples": int(rel.shape[0]), "inter": int(n),
        "k90_mean": float(ks.mean()), "k90_p50": float(np.median(ks)), "k90_p90": float(np.percentile(ks,90)),
        "k90_ratio_mean": float(ks.mean()/n),
        "union_ratio": len(union)/n, "intersection_ratio": len(inter)/n,
        "jaccard_mean": float(np.mean(pair)) if pair else None}
    print("L%-3d 每token覆盖90%%需 均值%.1f%%(p50 %.1f%%, p90 %.1f%%) | 64个token热集并集 %.1f%% | 交集 %.1f%% | 两两Jaccard %.2f"
          % (li, ks.mean()/n*100, np.median(ks)/n*100, np.percentile(ks,90)/n*100, len(union)/n*100, len(inter)/n*100, np.mean(pair) if pair else -1), flush=True)
    del Wg, Wu, Wd, act, contrib
json.dump(res, open(OUT,"w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("报告:", OUT)
