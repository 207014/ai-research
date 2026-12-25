# 诊断 3 步长链 50%：为什么第2步起复读同一个词。
# 复用 life_transitive_pure 的构造（import 会跑它的评估，故用 exec 截取构造段）。
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
head = src.split("# 独立单token词池")[0]
g = {}
exec(compile(head, "transitive_head", "exec"), g)
lv, m, A, B, enA, predict = g["lv"], g["m"], g["A"], g["B"], g["enA"], g["predict"]

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
random.seed(1)


def hA(ids):
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=512, dtype=torch.float64)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = m(torch.tensor([ids]), ctx, window=128)
    h = o["h"][0, -1].numpy()
    return h[A]


def scores(ids, topk=4):
    ha = hA(ids)
    s = enA @ (ha / (np.linalg.norm(ha) + 1e-9))
    idx = np.argsort(-s)[:topk]
    return [(lv.decode([int(i)]), round(float(s[i]), 4)) for i in idx]


# 取一条 3 步链，逐步看打分
chain = random.sample(wids, 4)
name = lambda i: lv.decode([i])
print("链:", "→".join(name(c) for c in chain), flush=True)
ctx_seq = []
for i in range(3):
    ctx_seq += [chain[i], chain[i + 1]]
print("上下文:", [name(c) for c in ctx_seq], flush=True)

q = chain[0]
for step in range(3):
    seq = ctx_seq + [q]
    sc = scores(seq)
    want = name(chain[step + 1])
    print(f"\nstep{step} 查询={name(q)} 期望={want}", flush=True)
    print("  top4:", sc, flush=True)
    # 期望词得分 vs 当前查询词自身得分（自匹配诊断）
    ha = hA(seq)
    s = enA @ (ha / (np.linalg.norm(ha) + 1e-9))
    print(f"  期望词分={s[chain[step+1]]:.4f}  查询词自身分={s[q]:.4f}", flush=True)
    p = predict(seq)
    print(f"  实选={name(p)}", flush=True)
    q = p

# 关键对照：把生成 token 也累积进上下文，看是否解锁
print("\n=== 对照：上下文累积生成 token ===", flush=True)
cur = list(ctx_seq)
q = chain[0]
for step in range(3):
    p = predict(cur + [q])
    print(f"step{step} 查询={name(q)} 实选={name(p)} 期望={name(chain[step+1])}", flush=True)
    cur = cur + [q, p]
    q = p