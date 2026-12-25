# B缓冲已正确（cos1.0）。坏在 A7 匹配：q(A区当前) vs k(B区缓冲)。
# A7 权重 WQ7[A,A]=I, WK7[A,B]=I ⇒ 打分 = <A区当前, B区缓冲>。
# 若查询词在链中出现两次(上下文中 a0 a1 a1 a2 ...)，缓冲里同词出现在多个位置 → 应能匹配。
# 量：每个位置的 B 缓冲内容 vs 末位 A 区查询，看最大匹配分与 argmax 位置。
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
exec(compile(src.split("# 独立单token词池")[0], "head", "exec"), globals())
words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
nm = lambda i: lv.decode([int(i)])


def get_n7(ids):
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=512, dtype=torch.float64)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    box = {}
    hk = m.blocks[7].n1.register_forward_hook(lambda mo, i, o: box.__setitem__("x", i[0].detach().cpu().numpy()))
    with torch.no_grad():
        m(torch.tensor([ids]), ctx, window=128)
    hk.remove()
    return box["x"][0]


def analyze(chain, tag):
    seq = []
    for i in range(3):
        seq += [chain[i], chain[i + 1]]
    ids = seq + [chain[0]]
    n7 = get_n7(ids)
    Tn = len(n7)
    # n1 权重放大后：A7 实际 q/k 用的是 n1(x)。取归一化后并乘 n1 增益
    w = m.blocks[7].n1.weight.detach().cpu().numpy()
    x = n7 / np.sqrt((n7 ** 2).mean(-1, keepdims=True) + 1e-6) * w
    qA = x[-1, A]                     # 末位查询（A区）
    kB = x[:, B]                      # 各位置缓冲（B区），WK7[A,B]=I → 取 B 的前128维当作 A 坐标
    kB_as_A = x[:, 128:256]
    scores = kB_as_A @ qA
    print(f"\n[{tag}] {'→'.join(nm(c) for c in chain)}  查询={nm(chain[0])}", flush=True)
    print("  位置:", [nm(t) for t in ids], flush=True)
    print("  A7匹配分:", [round(float(s), 3) for s in scores], flush=True)
    j = int(np.argmax(scores))
    print(f"  argmax位置={j}({nm(ids[j])})  该位的下一词={nm(ids[j+1]) if j+1<Tn else 'END'}", flush=True)
    print(f"  期望下一词={nm(chain[1])}", flush=True)
    # 查询词在上下文出现的位置
    occ = [i for i, t in enumerate(ids) if t == chain[0]]
    print(f"  查询词出现位置={occ}（末位是查询自身）", flush=True)


random.seed(1)
chains = [random.sample(wids, 4) for _ in range(30)]
analyze(chains[0], "样本0")
# 找失败样本
for ch in chains:
    seq = []
    for i in range(3):
        seq += [ch[i], ch[i + 1]]
    n7 = get_n7(seq + [ch[0]])
    w = m.blocks[7].n1.weight.detach().cpu().numpy()
    x = n7 / np.sqrt((n7 ** 2).mean(-1, keepdims=True) + 1e-6) * w
    s = x[:, 128:256] @ x[-1, A]
    j = int(np.argmax(s))
    if j == len(s) - 1:
        analyze(ch, "失败(选中自身)")
        break