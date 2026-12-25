# C生长种子缩放测试:写律生长N条关联进life d512 FFN,结构化概念几何 keys,held-out同义泛化容量曲线
import sys, json, time
import numpy as np
sys.path.insert(0, r"C:\权重研究\tools")
from psi_generative_primitives import KnowledgeFFN, GenerativeEmbedding

t0 = time.time()
rng = np.random.RandomState(0)
d, h = 512, 1536   # life S1 FFN 尺寸


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


# 构造 N 个概念,每个概念有共享基方向+同义扰动(生长几何),值=随机输出方向
def make_concepts(N):
    emb = GenerativeEmbedding(d)
    facts = []
    for i in range(N):
        base = norm(rng.randn(d))
        # 同义词:基+小扰动(held-out用)
        emb.vecs[f"c{i}"] = base
        emb.vecs[f"c{i}_syn"] = norm(base + rng.randn(d) * 0.15)
        val = norm(rng.randn(d))
        facts.append((f"c{i}", val))
    return emb, facts


recs = []
for N in (64, 256, 512, 1024, 1536):
    emb, facts = make_concepts(N)
    ffn = KnowledgeFFN(d, h)
    for kin, val in facts:
        ffn.write_fact(emb.get(kin), val, alpha=5.0)
    # held-out:同义词检索(训练只写c_i,测c_i_syn)
    hit = 0
    for i in range(N):
        out = ffn.forward(emb.get(f"c{i}_syn"))
        # 读出:与所有值方向比cos,取top1
        vals = np.stack([v for _, v in facts])
        vn = vals / (np.linalg.norm(vals, axis=1, keepdims=True) + 1e-9)
        on = norm(out)
        top = int(np.argmax(vn @ on))
        hit += (top == i)
    recs.append({"N": N, "heldout_syn_acc": hit / N, "neurons_used": int((np.linalg.norm(ffn.gate, axis=1) > 0).sum())})
    print(f"N{N} held-out同义泛化{hit/N:.3f} 神经元{recs[-1]['neurons_used']}/{h} {time.time()-t0:.0f}s", flush=True)

summary = {"d": d, "h": h, "interpretation": "泛化随N衰减曲线=生长容量;高N仍高泛化=生长种子可扩展;骤降=容量墙",
           "records": recs}
out = r"C:\权重研究\reverse_35b\evidence_repair_20261206\growth_seed_scaling.json"
with open(out, "x", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time()-t0:.0f}s", flush=True)