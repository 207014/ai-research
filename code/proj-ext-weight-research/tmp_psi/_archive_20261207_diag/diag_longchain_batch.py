# 批量诊断：3步链失败的具体形态（重复token? 自匹配? 打分接近?）
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
exec(compile(src.split("# 独立单token词池")[0], "head", "exec"), globals())

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
nm = lambda i: lv.decode([int(i)])


def hA(ids):
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=512, dtype=torch.float64)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = m(torch.tensor([ids]), ctx, window=128)
    return o["h"][0, -1].numpy()[A]


def sc(ids):
    ha = hA(ids)
    return enA @ (ha / (np.linalg.norm(ha) + 1e-9))


random.seed(1)
fails = []
for t in range(30):
    chain = random.sample(wids, 4)
    ctx_seq = []
    for i in range(3):
        ctx_seq += [chain[i], chain[i + 1]]
    q = chain[0]
    gen = []
    trace = []
    for step in range(3):
        s = sc(ctx_seq + [q])
        p = int(np.argmax(s))
        want = chain[step + 1]
        trace.append(dict(step=step, q=nm(q), want=nm(want), got=nm(p),
                          want_s=round(float(s[want]), 4), got_s=round(float(s[p]), 4),
                          q_self_s=round(float(s[q]), 4)))
        gen.append(p)
        q = p
    if gen[-1] != chain[-1]:
        fails.append((chain, trace))

print(f"3步失败 {len(fails)}/30", flush=True)
for chain, tr in fails[:6]:
    print("\n链:", "→".join(nm(c) for c in chain), flush=True)
    for r in tr:
        flag = "" if r["got"] == r["want"] else "  ✗"
        print(f"  step{r['step']} q={r['q']} 期望={r['want']}({r['want_s']}) 实选={r['got']}({r['got_s']}) 自身={r['q_self_s']}{flag}", flush=True)