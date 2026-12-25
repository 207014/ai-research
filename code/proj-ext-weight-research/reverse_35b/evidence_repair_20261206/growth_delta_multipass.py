# C多遍delta生长(合life连续经验+睡眠重放):相关keys多遍误差驱动是否收敛分离干涉墙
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
for N in (256, 512):
    for nclus, spread in ((32, 0.3), (64, 0.5)):
        keys, syns, vals = make_clustered(N, nclus, spread)
        vn = norm(vals)
        kg = gpu(keys)[None, None]; vg = gpu(vals)[None, None]
        kn = kg / kg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        qg = gpu(syns)[None, None]
        qn = qg / qg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        S = torch.zeros(1, 1, d, d, device=DEV)
        accs = []
        for passes in (1, 5, 20, 50):
            # 每阶段补跑 passes-上次 遍
            prev = accs[-1][0] if accs else 0
            g0 = torch.zeros(1, 1, N, device=DEV); b1 = torch.ones(1, 1, N, device=DEV)
            for _ in range(passes - prev):
                _, S = gdn_recurrent(kn, kn, vg, g0, b1, S)
            k0 = torch.zeros_like(qn); v0 = torch.zeros_like(qn); b0 = torch.zeros(1, 1, N, device=DEV)
            outs, _ = gdn_recurrent(qn, k0, v0, g0, b0, S)
            readn = norm(outs[0, 0].cpu().numpy())
            hit = sum(int(np.argmax(vn @ readn[i])) == i for i in range(N))
            accs.append((passes, hit / N))
        recs.append({"N": N, "nclus": nclus, "spread": spread, "acc_by_passes": accs})
        print(f"N{N} 簇{nclus} spread{spread} " + " ".join(f"{p}遍{a:.3f}" for p, a in accs) + f" {time.time()-t0:.0f}s", flush=True)

summary = {"d": d, "interpretation": "多遍delta收敛到高准=误差驱动多遍生长破干涉墙(life连续学习本性,C option1成立);仍低=须扩维",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_delta_multipass_gpu.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)