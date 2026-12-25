# 3步长链 50% 真根因（已诊断）：序列首位置 pos0 的 B 缓冲落回自身（conv 零历史），
# 于是「查询词==pos0自身」与「查询词==pos1的前一词」两处匹配分完全相同 → 平局，
# RoPE 微差决定胜负：选 pos1 取回下一词(对)，选 pos0 取回自身(复读)。
# 纯权重修法候选（都不改架构、不 patch forward）：
#  A. A3 写 B 的幅度加大 → 真前一词成分更强（pos0 无前一词，相对更弱）
#  B. A7 的 k 侧减去「当拍词」成分：WK7[A,B]=I 改为 I 作用于 (B - A) 差分坐标
#  C. A3 的 wv 用 B-A 差分（缓冲只存「前一词 − 当拍词」），pos0 差分≈0 → 不匹配
import sys, numpy as np, torch, random
from pathlib import Path

src = Path(r"C:\权重研究\tmp_psi\life_transitive_pure.py").read_text(encoding="utf-8")
exec(compile(src.split("# 独立单token词池")[0], "head", "exec"), globals())

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
wids = [lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
T64 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)


def run(n=3, trials=30, seed=1):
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


swa3, swa7 = m.blocks[3].mix, m.blocks[7].mix
wo3 = swa3.wo.weight.data.clone()
wv3 = swa3.wv.weight.data.clone()
wk7 = swa7.wq.weight.data.clone()
print("基线: 1步", run(1), "2步", run(2), "3步", run(3), flush=True)

# --- A: 加大 A3 写 B 幅度 ---
for g in (1.5, 2.0, 3.0):
    swa3.wo.weight.data = wo3.clone()
    swa3.wo.weight.data[B, A] = T64(np.eye(128) * g)
    print(f"A) A3 wo[B,A]×{g}: 3步 {run(3)}", flush=True)
swa3.wo.weight.data = wo3.clone()

# --- C: A3 的 wv 写成差分 (前一词 − 当拍词)。---
# 当前 WV[A,A]=I 取当拍词，经 A3 的位置移位后写入 B ⇒ B=前一词。
# 改为 WV[A,A]=I 且 WV[A,B]=-I：B_out = 前一词 − 前一位置的B(=前前一词)，不是想要的。
# 正解：让 B 只携带「前一词」而 pos0 为零 → 需要 wv 读「移位后 − 当拍」。
# A3 的 k 已移位（选 t-1），v 读当拍 A。改 v 为 (移位后A − 当拍A) 需第二路输入，单头做不到。
# 故试 B：A7 的 k 读 (B − A) 差分坐标 —— pos0 处 B==A ⇒ 差分 0 ⇒ 不匹配。
F = 50.0 * np.sqrt(512)
for alpha in (1.5, 2.0, 3.0, 5.0):
    WK = np.zeros((512, 512))
    WK[A, B] = np.eye(128)
    WK[A, A] = -np.eye(128) * alpha      # 减去当拍词成分
    swa7.wk.weight.data = T64(WK * F)
    print(f"B) A7 wk[A,B]=I, wk[A,A]=-{alpha}I: 1步 {run(1)} 2步 {run(2)} 3步 {run(3)}", flush=True)