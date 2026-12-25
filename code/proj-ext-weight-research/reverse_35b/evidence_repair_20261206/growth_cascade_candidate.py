# 分形乘法级联生长候选:递归块乘随机因子(树状分形构造)能否长出实测干净幂律谱(-0.256/R2 0.882)
import json, time
import numpy as np

t0 = time.time()
rng = np.random.RandomState(1)


def spec_exp(sv):
    n = max(8, int(len(sv) * 0.8))
    y = np.log(sv[:n] + 1e-12); x = np.log(np.arange(1, n + 1))
    A = np.vstack([x, np.ones(n)]).T
    s, b = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - (y - (s * x + b)).var() / max(y.var(), 1e-12)
    return float(s), float(r2)


def spectrum(W):
    ev = np.clip(np.linalg.eigvalsh(W @ W.T), 0, None)[::-1]
    return np.sqrt(ev)


def cascade(levels, base=2, noise=0.5):
    # 从1x1递归块乘随机因子+噪声,长到 base^levels 见方(分形自相似构造)
    W = np.array([[1.0]])
    for _ in range(levels):
        r, c = W.shape
        F = rng.randn(base, base) * noise + 1.0      # 块因子
        W = np.kron(W, F) + rng.randn(r * base, c * base) * noise * 0.1
    return W


recs = []
for levels in (6, 7, 8, 9):           # 64,128,256,512 见方
    for noise in (0.3, 0.5, 0.8):
        W = cascade(levels, noise=noise)
        e, r2 = spec_exp(spectrum(W))
        recs.append({"levels": levels, "noise": noise, "size": W.shape[0], "exp": e, "r2": r2})
    print(f"levels{levels} 指数{recs[-1]['exp']:.3f} R2{recs[-1]['r2']:.3f} {time.time()-t0:.0f}s", flush=True)

best = max(recs, key=lambda r: r["r2"])
summary = {"target_exp": -0.256, "target_r2": 0.882,
           "best_r2": best["r2"], "best_exp": best["exp"], "best_cfg": best,
           "interpretation": "级联谱指数~-0.256且R2>=0.88=分形乘法构造匹配实测生长律;否则生长律非简单级联",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_cascade_candidate.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)