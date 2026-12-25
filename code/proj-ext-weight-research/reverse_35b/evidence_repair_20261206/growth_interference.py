# C生长干涉管理:聚类相关keys(模拟真实语义重叠),顺序秩一 vs 联合pinv写律,held-out泛化对比
import sys, json, time
import numpy as np
sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_compiler import rank1_write, gen_association

t0 = time.time()
rng = np.random.RandomState(0)
d, h = 512, 1536


def norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def make_clustered(N, nclus, spread):
    # nclus 个簇基,每簇内概念=基+spread扰动(相关重叠),同义词更近
    bases = norm(rng.randn(nclus, d))
    keys, syns, vals = [], [], []
    for i in range(N):
        b = bases[i % nclus]
        keys.append(norm(b + rng.randn(d) * spread))
        syns.append(norm(b + rng.randn(d) * spread * 0.5))
        vals.append(norm(rng.randn(d)))
    return np.stack(keys), np.stack(syns), np.stack(vals)


def grow_seq(keys, vals):
    ffn_g = np.zeros((h, d)); ffn_u = np.zeros((h, d)); ffn_d = np.zeros((d, h))
    for i in range(len(keys)):
        n = i % h
        ffn_g[n] += 5 * keys[i]; ffn_u[n] += 5 * keys[i]; ffn_d[:, n] += 5 * vals[i]
    return ffn_g, ffn_u, ffn_d


def grow_joint(keys, vals):
    # 联合pinv:G=pinv(K.T)[N,d]使G@K.T≈I(键解相关),down列=vals
    K = keys; V = vals
    G = np.linalg.pinv(K.T) * 5.0   # [N,d]
    if G.shape[0] < h:
        G = np.vstack([G, np.zeros((h - G.shape[0], d))])
    D = np.zeros((d, h)); D[:, :len(V)] = V.T * 5.0
    return G, G.copy(), D


def test(ffn, syns, vals):
    g, u, dn = ffn
    vn = norm(vals)
    hit = 0
    for i in range(len(syns)):
        x = syns[i]
        act = (g @ x) / (1 + np.exp(-(g @ x))) * (u @ x)
        out = norm(dn @ act)
        hit += (int(np.argmax(vn @ out)) == i)
    return hit / len(syns)


recs = []
for N in (256, 512, 1024):
    for nclus, spread in ((32, 0.3), (64, 0.5)):
        keys, syns, vals = make_clustered(N, nclus, spread)
        a_seq = test(grow_seq(keys, vals), syns, vals)
        a_joint = test(grow_joint(keys, vals), syns, vals)
        recs.append({"N": N, "nclus": nclus, "spread": spread, "seq_acc": a_seq, "joint_acc": a_joint})
        print(f"N{N} 簇{nclus} spread{spread} 顺序{a_seq:.3f} 联合pinv{a_joint:.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"d": d, "h": h, "interpretation": "联合pinv>顺序=干涉管理有效(真实语义可生长);两者均低=相关keys容量墙",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_interference.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)