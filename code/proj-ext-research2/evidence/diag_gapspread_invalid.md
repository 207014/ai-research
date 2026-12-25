# gapSpread 判据无效：独立历史设计的数学必然伪 FAIL（2026-11-27）

> 主代理独立复算 + 研究已验证机制实证。结论：gapSpread 不能判远端信号；须改为跨 target 概率排序。
> 这纠正主会话 v2.12 的 64 步诊断判据，不推翻纯衰减 SNR 数学界。

## 一、数学推导（为什么 gapSpread 必然≈0）

独立历史模型 M_i：只学一个 needle K→V_i。设 filler 对 K 行的总计数为 N，target V_i 在 filler 中计数 c_i（选定的 target 通常 c_i=0），Dirichlet 先验 α。

- 有 needle：p(V_i|M_i) = (c_i+1+α)/(N+1+αV)
- 无 needle：p(V_i|M_0) = (c_i+α)/(N+αV)
- **绝对 gap** = 1/(N+1+αV)，与 i 无关（所有 target 都只增加 1 个计数）

因此无论机制是否正确，只要采用"每模型一个 target + 绝对 gap spread"判据，gapSpread 都必然接近 0。这是**判据设计缺陷**，不是信号缺失。

## 二、研究已验证机制的实证（verify_r1_sam_reference.js）

- 机制：SparseContextMemory(order=3,V=256,α=0.5)，研究 verify_sparse_context_memory.js:12-42 同款逻辑（NIAH 50k/500k exact 64/64）。
- 设计：K=77，targets=[199,100,55,7]，每 target 独立历史，needle 埋 t=0，20000 filler，查询 K。
- 绝对 gap：4 个 target 全为 **0.00481919**，gapSpread=0 → 旧判据会误报 FAIL。
- **正确判据（跨 target 排序）**：对每个 i，比较 p(V_i|M_i) 与 p(V_i|M_j), j≠i：
  - p_own = 0.007246
  - max p_other = 0.002415
  - **4/4 排序正确** → 机制能区分 needle target。

## 三、对主会话回执的影响

- 主会话 v2.12 修正测量后：64 步 gap spread 2.545607e-8 < 1e-6，判 FAIL。该判据与上述数学推导同形，因此**不能作为机制 FAIL 证据**；须用跨 target 排序重测。
- 纯衰减 SNR 界仍成立：α=.999, lag=20000 时注入贡献 2.04e-12、SNR≤9.12e-11，固定 α<1 不可能维持任意远端可测信号。这是**理论边界**，不依赖 gapSpread 实验。
- 64 步短程诊断的实测判定：**INVALID（判据缺陷），待跨 target 排序重测**。不得据旧数值判纯衰减路线 FAIL，也不得调参续命。

## 四、正确 R1 判据（冻结）

1. **跨 target 排序**：每模型 M_i 只学 K→V_i；对每个 i，p(V_i|M_i) > p(V_i|M_j)（j≠i）。报告 top-1 正确数或 own-vs-other margin。
2. **候选检索**：query K 的 TopK 候选是否包含 needle 的 value（NIAH exact recall），与预测排序分开报告。
3. **filler 稳定性**：同 marker、两种等长 filler 下 effect 同向且 drift 小（逐 marker，不跨 marker 混算）。
4. **测量装置**：探针不学 payload；embedding 入 checkpoint；状态可推进但载荷不学习。

## 五、边界

- 本纠正只说明 gapSpread 判据无效，不证明纯衰减路线能过 R1；SNR 界仍预示 20000 步不可行。
- 不声称内容寻址能力/生命/通用智能；不调参。
