# C动态生长破干涉墙试:life真实GDN delta律(误差驱动)生长相关keys关联 vs 静态写律,held-out分离
import sys, json, time
import numpy as np
import torch
import torch_directml
sys.path.insert(0, r"D:\研究\life")
from life.model.gdn import gdn_recurrent

DEV = torch_directml.device()
if DEV.type == "cpu":
    raise RuntimeError("GPU required")
t0 = time.time()
rng = np.random.RandomState(0)
d = 512


def norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def gpu(a):
    return torch.tensor(np.array(a, copy=True), dtype=torch.float32, device=DEV)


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
for N in (128, 256, 512):
    for nclus, spread in ((32, 0.3), (64, 0.5)):
        keys, syns, vals = make_clustered(N, nclus, spread)
        vn = norm(vals)
        # delta生长:q=k=keys,v=vals,g=0,beta=1 -> S误差驱动写残差
        S = torch.zeros(1, 1, d, d, device=DEV)
        kg = gpu(keys)[None, None]   # [1,1,N,d]
        vg = gpu(vals)[None, None]
        g0 = torch.zeros(1, 1, N, device=DEV)
        b1 = torch.ones(1, 1, N, device=DEV)
        kn = kg / kg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        _, S = gdn_recurrent(kn, kn, vg, g0, b1, S)
        # held-out读:q=syns,k=0,beta=0(只读不写)
        qg = gpu(syns)[None, None]
        qn = qg / qg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        k0 = torch.zeros_like(qn); v0 = torch.zeros_like(qn)
        b0 = torch.zeros(1, 1, N, device=DEV)
        outs, _ = gdn_recurrent(qn, k0, v0, g0, b0, S)
        read = outs[0, 0].cpu().numpy()   # [N,d]
        readn = norm(read)
        hit = 0
        for i in range(N):
            hit += (int(np.argmax(vn @ readn[i])) == i)
        recs.append({"N": N, "nclus": nclus, "spread": spread, "delta_acc": hit / N})
        print(f"N{N} 簇{nclus} spread{spread} delta动态生长 held-out {hit/N:.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"d": d, "baseline_static_acc": "~0.0(growth_interference/nonlinear)",
           "interpretation": "delta动态>>0=误差驱动生长破干涉墙(C option1成立);仍~0=动态也破不了须扩维",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_delta_dynamic_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)