# 归纳头为何在部分链上完全不触发（自身分=1.0）？
# 假设：A3 prev-token 头的位置匹配依赖序列长度/位置；链长固定但词不同 → 应是内容而非位置。
# 逐量：A3 注意力分布（是否 peaked 在 t-1）、B 缓冲内容、A7 匹配分。
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
exec(compile(src.split("# 独立单token词池")[0], "head", "exec"), globals())

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
nm = lambda i: lv.decode([int(i)])
E_np = E


def probe(ids):
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=512, dtype=torch.float64)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    grab = {}

    def mk(name):
        def hook(mod, inp, out):
            grab[name] = inp[0].detach().cpu().numpy()
        return hook

    h3 = m.blocks[3].n1.register_forward_hook(mk("n1_3"))
    h7 = m.blocks[7].n1.register_forward_hook(mk("n1_7"))
    with torch.no_grad():
        o = m(torch.tensor([ids]), ctx, window=128)
    h3.remove(); h7.remove()
    h = o["h"][0, -1].numpy()
    return h, grab


def report(chain, tag):
    ctx_seq = []
    for i in range(3):
        ctx_seq += [chain[i], chain[i + 1]]
    ids = ctx_seq + [chain[0]]
    h, grab = probe(ids)
    ha = h[A]
    s = enA @ (ha / (np.linalg.norm(ha) + 1e-9))
    q = chain[0]
    print(f"\n[{tag}] 链 {'→'.join(nm(c) for c in chain)}", flush=True)
    print(f"  自身分={s[q]:.4f} 期望分={s[chain[1]]:.4f}", flush=True)
    n7 = grab["n1_7"][0]      # [T,512] 进入 A7 的归一化前残差
    Tn = len(n7)
    # A7: q 读 A 区当前，k 读 B 区（缓冲）→ 看 B 区是否携带 prev-token 内容
    Bn = n7[:, B]
    An = n7[:, A]
    print(f"  B区范数 末位={np.linalg.norm(Bn[-1]):.3f} 均值={np.linalg.norm(Bn,axis=1).mean():.3f}", flush=True)
    print(f"  A区范数 末位={np.linalg.norm(An[-1]):.3f}", flush=True)
    # B 缓冲末位与哪个词 emb 最近（应=前一个词）
    bb = Bn[-1] / (np.linalg.norm(Bn[-1]) + 1e-9)
    eb = E_np[:lv.size, A]
    ebn = eb / (np.linalg.norm(eb, axis=1, keepdims=True) + 1e-9)
    sims = ebn @ bb
    top = np.argsort(-sims)[:3]
    print("  B缓冲末位最近词:", [(nm(i), round(float(sims[i]), 3)) for i in top], flush=True)
    print("  应为(前一个词):", nm(ctx_seq[-1]), flush=True)


random.seed(1)
chains = [random.sample(wids, 4) for _ in range(30)]
# 找一条成功、一条失败
ok_c = bad_c = None
for ch in chains:
    ctx_seq = []
    for i in range(3):
        ctx_seq += [ch[i], ch[i + 1]]
    ha = None
    h, _ = probe(ctx_seq + [ch[0]])
    s = enA @ (h[A] / (np.linalg.norm(h[A]) + 1e-9))
    if int(np.argmax(s)) == ch[1] and ok_c is None:
        ok_c = ch
    if int(np.argmax(s)) == ch[0] and bad_c is None:
        bad_c = ch
    if ok_c is not None and bad_c is not None:
        break
report(ok_c, "成功")
report(bad_c, "失败")