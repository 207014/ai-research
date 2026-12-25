# -*- coding: utf-8 -*-
"""T2: 跨层共享基座低秩性测量。
W = W_bar + Delta_i ; 用随机化 SVD 估 Delta_i 的前 128 个奇异值。
判据：若前几十个奇异值就吃掉大部分能量 -> 共享基座+低秩 delta 成立。
只读模型。"""
import json, time
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF = r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf"
LAYERS = [0, 8, 16, 24, 32, 40, 48, 56, 63]
KINDS  = ["ffn_gate", "ffn_down"]
NPROJ  = 128
OUT = r"C:\本地AI\_diag\crosslayer_report.json"

rd = GGUFReader(GGUF, mode="r"); tmap = {t.name: t for t in rd.tensors}

def load_W(layer, kind):
    t = tmap["blk.%d.%s.weight" % (layer, kind)]
    ne = [int(x) for x in t.shape]
    a = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
    return a.reshape(ne[1], ne[0])          # [out, in]

rng = np.random.RandomState(20260930)
report = {"layers": LAYERS, "nproj": NPROJ, "results": {}}

for kind in KINDS:
    print("=== %s ===" % kind, flush=True)
    # pass1: 均值基座
    acc = None; n = 0; norms = {}
    for li in LAYERS:
        W = load_W(li, kind)
        norms[li] = float(np.linalg.norm(W))
        acc = W.copy() if acc is None else acc + W
        n += 1
        del W
    Wbar = acc / n
    del acc
    print("  基座 W_bar 完成, ||W_bar||_F = %.1f" % float(np.linalg.norm(Wbar)), flush=True)

    # pass2: 每层 Delta 谱
    for li in LAYERS:
        t0 = time.time()
        W = load_W(li, kind)
        D = W - Wbar
        fro_D = float(np.linalg.norm(D)); fro_W = float(np.linalg.norm(W))
        # 随机化 SVD: D (m x n), m=out, n=in
        m, ncol = D.shape
        Om = rng.randn(ncol, NPROJ).astype(np.float32)
        Y = D @ Om                                     # m x NPROJ
        Q, _ = np.linalg.qr(Y)
        B = Q.T @ D                                    # NPROJ x n
        s = np.linalg.svd(B, compute_uv=False)         # 前 NPROJ 个奇异值
        en = s ** 2
        tot = float(en.sum())
        frac = np.cumsum(en) / max(tot + (fro_D**2 - tot), 1e-30)   # 相对 Delta 总能量
        # 压缩账：U(m x r)+V(n x r)，8bit 存 -> bytes = r*(m+n)
        bytes_full_q6 = fro_W  # 占位，真实字节另算
        rows = []
        for r in [64, 128, 256, 512, 1024, 2048, 4096]:
            if r <= NPROJ:
                rows.append({"rank": r, "delta_energy_kept": float(frac[r-1])})
            else:
                # 超出测量范围：用谱衰减保守外推（线性外推能量比例）
                rows.append({"rank": r, "delta_energy_kept": None})
        report["results"].setdefault(kind, {})[str(li)] = {
            "shape": [int(m), int(ncol)],
            "fro_W": fro_W, "fro_D": fro_D,
            "rel_residual": fro_D / max(fro_W, 1e-30),
            "sigma_top8": [float(x) for x in s[:8]],
            "cum_energy": rows,
            "top1_energy": float(en[0]/max(fro_D**2,1e-30)),
            "top16_energy": float(en[:16].sum()/max(fro_D**2,1e-30)),
            "top64_energy": float(en[:64].sum()/max(fro_D**2,1e-30)),
        }
        print("  L%-3d ||D||/||W||=%.3f | top1/top16/top64 能量占比 %.3f/%.3f/%.3f | %.0fs"
              % (li, fro_D/max(fro_W,1e-30), en[0]/max(fro_D**2,1e-30), en[:16].sum()/max(fro_D**2,1e-30), en[:64].sum()/max(fro_D**2,1e-30), time.time()-t0), flush=True)
        del W, D, Y, Q, B
    del Wbar

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("报告:", OUT, flush=True)
