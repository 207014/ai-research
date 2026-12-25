# C非线性生长试:随机非线性特征层(扩维)+写律关联层,能否分离相关语义keys(干涉墙建设性突破试)
import sys, json, time
import numpy as np

t0 = time.time()
rng = np.random.RandomState(0)
d, h = 512, 1536


def norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def silu(g):
    return g / (1 + np.exp(-np.clip(g, -30, 30)))


def make_clustered(N, nclus, spread):
    bases = norm(rng.randn(nclus, d))
    keys, syns, vals = [], [], []
    for i in range(N):
        b = bases[i % nclus]
        keys.append(norm(b + rng.randn(d) * spread))
        syns.append(norm(b + rng.randn(d) * spread * 0.5))
        vals.append(norm(rng.randn(d)))
    return np.stack(keys), np.stack(syns), np.stack(vals)


recs = []
for N in (256, 512):
    for nclus, spread in ((32, 0.3), (64, 0.5)):
        keys, syns, vals = make_clustered(N, nclus, spread)
        vn = norm(vals)
        # 非线性特征层:随机W1扩维到h,silu非线性(手写,无梯度)
        for feat_scale in (1.0, 3.0):
            W1 = rng.randn(h, d) / np.sqrt(d) * feat_scale
            feat = silu(keys @ W1.T)          # [N,h]
            feat_syn = silu(syns @ W1.T)
            feat = norm(feat); feat_syn = norm(feat_syn)
            # 关联层:联合pinv写律 gate=pinv(feat.T),down=vals
            G = np.linalg.pinv(feat.T) * 5.0  # [N,h]
            D = np.zeros((d, N)); D[:, :N] = vals.T * 5.0
            hit = 0
            for i in range(N):
                act = G @ feat_syn[i]         # 键检测激活
                out = norm(D @ act)
                hit += (int(np.argmax(vn @ out)) == i)
            recs.append({"N": N, "nclus": nclus, "spread": spread, "feat_scale": feat_scale,
                         "nonlinear_acc": hit / N})
        print(f"N{N} 簇{nclus} spread{spread} 非线性特征生长 {recs[-2]['nonlinear_acc']:.3f}/{recs[-1]['nonlinear_acc']:.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"d": d, "h": h, "baseline_linear_acc": "~0.0(growth_interference)",
           "interpretation": "非线性特征生长>>0=非线性扩维分离相关语义(干涉墙可破);仍~0=须更深/更高维",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_nonlinear.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)