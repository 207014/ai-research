# 生成规则候选测试:迭代Ψ-lang秩一写律长出的权重谱 vs 实测-0.25幂律.匹配则写律=生长原语候选
import sys, json, time
import numpy as np
sys.path.insert(0, r"C:\权重研究\tools")
from psi_lang_compiler import rank1_write

t0 = time.time()
rng = np.random.RandomState(0)
R, C = 512, 2048


def spec_exp(sv):
    n = max(8, int(len(sv) * 0.8))
    y = np.log(sv[:n] + 1e-12); x = np.log(np.arange(1, n + 1))
    A = np.vstack([x, np.ones(n)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - (y - (slope * x + intercept)).var() / max(y.var(), 1e-12)
    return float(slope), float(r2)


def spectrum(W):
    ev = np.clip(np.linalg.eigvalsh(W @ W.T), 0, None)[::-1]
    return np.sqrt(ev)


recs = []
# 几种生长规则候选,各长到不同步数看谱指数
for rule in ("rank1_random", "rank1_hebb", "gaussian_iid"):
    W = rng.randn(R, C) * 0.01
    for step in (256, 1024, 4096, 16384):
        if rule == "gaussian_iid":
            W = rng.randn(R, C) / np.sqrt(C)
        else:
            for _ in range(step - (recs[-1]["step"] if recs and recs[-1]["rule"] == rule else 0)):
                k = rng.randn(C); k /= np.linalg.norm(k)
                if rule == "rank1_random":
                    v = rng.randn(R)
                else:  # hebb: v 与当前 W@k 相关(自组织)
                    v = W @ k + rng.randn(R) * 0.5
                W = rank1_write(W, k, v)
        sv = spectrum(W)
        e, r2 = spec_exp(sv)
        recs.append({"rule": rule, "step": step, "exp": e, "r2": r2})
    print(f"{rule}: 末指数{recs[-1]['exp']:.3f} R2{recs[-1]['r2']:.3f} {time.time()-t0:.0f}s", flush=True)

summary = {"target_exp": -0.256, "target_r2": 0.882,
           "interpretation": "某规则谱指数~-0.256且R2高=该生长规则候选匹配实测;全不匹配=生长律非这些简单规则",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_rule_candidate.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)