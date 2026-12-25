# 3步长链失败：推导解（非扫参）
#
# 已量事实：上下文 a0 a1 a1 a2 a2 a3 + 查询 a0。B缓冲 pos0=a0(序列首无前一词，落回自身)、pos1=a0。
# A7 打分 = <R(6)q, R(d)k>，pos0/pos1 内容键相同 ⇒ 差值纯由 RoPE：
#   score(5) − score(6) = Σ_i a_i² [cos(5θ_i) − cos(6θ_i)],  θ_i = base^(-i/half)
# 恒等式 cos(5θ)−cos(6θ) = 2 sin(5.5θ) sin(0.5θ) > 0  ⟺  5.5θ < π  ⟺  θ < 0.5712
# 一般地，对距离 d 与 d+1，需 θ < π/(2d+1)。取 d_max=12 ⇒ θ < 0.1257 ⇒ i ≥ 58（base 1e4, half 256）。
# 故：把 A7 的 wq/wk 中 i<58 的旋转对置零 ⇒ 剩余每一项都非负 ⇒ 近因必胜，二义消除。
# 这是 35B partial RoPE 的纯权重等价（内容放非快速旋转维），不改架构、不 patch forward。
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
exec(compile(src.split("# 独立单token词池")[0], "head", "exec"), globals())

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
half = 512 // 2
base = 10000.0
theta = base ** (-np.arange(half) / half)
CUT = int(np.ceil(np.log(1 / (np.pi / 25)) / np.log(base) * half))   # 推导出的阈值
print(f"推导阈值: θ<π/25={np.pi/25:.4f} ⇒ i≥{CUT}（θ_{CUT}={theta[CUT]:.4f}）", flush=True)


def run(n, trials=30, seed=1):
    random.seed(seed)
    ok = 0
    for t in range(trials):
        ch = random.sample(wids, n + 1)
        seq = []
        for i in range(n):
            seq += [ch[i], ch[i + 1]]
        q = ch[0]
        gen = []
        for st in range(n):
            p = predict(seq + [q])
            gen.append(p)
            q = p
        ok += (gen[-1] == ch[-1])
    return ok


swa7 = m.blocks[7].mix
wq0 = swa7.wq.weight.data.clone()
wk0 = swa7.wk.weight.data.clone()
print("基线:", {n: run(n) for n in (1, 2, 3)}, flush=True)

# 置零快速旋转对：pair i 的两个分量是 dim i 与 dim i+half
keep = np.ones(512, dtype=bool)
keep[:CUT] = False
keep[half:half + CUT] = False
kt = torch.tensor(keep, dtype=torch.bool)
swa7.wq.weight.data = wq0.clone()
swa7.wk.weight.data = wk0.clone()
swa7.wq.weight.data[~kt] = 0.0
swa7.wk.weight.data[~kt] = 0.0
res = {n: run(n) for n in (1, 2, 3, 4)}
print(f"推导修正后（置零 i<{CUT} 的旋转对）:", res, flush=True)

import json
out = dict(derivation="score(d)-score(d+1)=Σ a_i²·2sin((2d+1)θ_i/2)sin(θ_i/2)>0 ⟺ θ_i<π/(2d+1)",
           base=base, half=half, d_max=12, cut_index=CUT, theta_at_cut=float(theta[CUT]),
           kept_content_dims=int(128 - CUT),
           baseline={n: run(n) for n in ()} if False else None,
           after_fix=res)
p = Path(r"C:\权重研究\reverse_35b\longchain_derived_fix.json")
with p.open("w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", p, flush=True)