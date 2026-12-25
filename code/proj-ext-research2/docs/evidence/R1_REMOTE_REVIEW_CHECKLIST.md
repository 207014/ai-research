# 递归连续状态(h_t)核验清单（看结果前冻结，2026-11-27）

> 用途：递归状态实现交付后主代理逐条核。依据：spec/13、主会话审计、verify_remote_signal_baseline.js。

## 一、源码审查（防走歪）

- [ ] 一个 state C_t=(q,γ,v)：h_t 是连续载荷 v 的一部分（递归状态向量），不是第二个记忆模块/独立 agent。
- [ ] 一个更新：写律是 §9.11:4041 `M←α_m M+η(e_y−p)h_tᵀ`，只是把 q 从 prev 单热换成 h_t；无自造公式。
- [ ] 一个读出：`logits=M·h_t`（不是 M[prevByte] 单行），softmax 得分布。
- [ ] h_t 递归：`h_t=α_h h_{t−1}+(1−α_h)embed(x_t)`，embed 确定性投影（资源合同）；α_h 有来源标注、不拍脑袋。
- [ ] **无窗口**：源码无 slice(-maxK)/CTX/可变阶 D 当预测输入；h_t 来自全历史递归。
- [ ] snapshot/restore 含 h_t、M、q、γ、游标、RNG；逐位续训一致。
- [ ] 文件头标"指数衰减非无限精确记忆"（信息论边界 §6.15:757）+ 无因果/生命/通用智能 声称。
- [ ] 不改 v1 spm_core.js/acceptance.js；不碰 seed；纯 Node.js。

## 二、验收数字真实性（实跑）

- [ ] 主代理实跑递归版 acceptance，退出码与自报一致。
- [ ] R1（远端特异性，两套判据都要过）：
  - 判据A（跨 target 排序，2026-11-27 纠正后）：**固定 needle K**，4 个不同远端 target V_i 各建独立历史模型 M_i（只学 K→V_i）。对每个 i，比较 p(V_i|M_i, needle) 与 p(V_i|M_j, needle), j≠i；要求 **4/4 own > maxOther**。报告 own-vs-other margin/top-1 正确数。
    - 旧判据 gapSpread 已撤回：独立历史下每模型 needle 只增加 1 个计数，绝对 gap=1/分母，与 target 无关，gapSpread 数学必然≈0（diag_gapspread_invalid.md）。绝对 gap 只作描述，不作 PASS/FAIL。
  - 判据B（filler 对照，主会话审计提出）：**同长度不同 filler**——needle 相同、filler 内容不同但等长，p(V|needle) 应稳定（不随 filler 内容漂移）；若换 filler 后信号消失/暴涨，说明测的是 filler 模式而非远端关联。
    - 陷阱（主会话两次实测暴露）：不能把不同 marker 的基线差异算进 filler 效应，否则两种 filler 两边相等、假 FAIL。正确形式（主会话第二次修正）：**逐 marker 比较两种 filler 的最大差值**——对每个 marker M，算 Δ_filler(M)=|effect(M,filler1)−effect(M,filler2)|，其中 effect(M,f)=p(V|needle M→V, filler f)−p(V|needle 其他→V, filler f)（同一 marker 内对照，marker 基线被抵消）。所有 M 的 Δ_filler 应小（信号稳定）。核回传数值时须确认它用的是这个逐 marker 形式，不是跨 marker 混算。
  - 判据C（测量装置）：探针评估时状态可继续推进但**载荷不学习**（外部审计 EXTERNAL_AUDIT_G1_G10 §3 的"测试回写模型"错误）；主会话已独立发现此 bug 并在修。核对其回传源码确认。
- [ ] R2（一阶不退化）：V1 训练前后 CE 下降仍过，或不劣于 v1 基线 3.204225（主代理实跑锚点）。
- [ ] R3（保持/续活）：V2 退化 ≤0.3、V3 checkpoint 逐位一致。
- [ ] R4（无窗口）：源码审查确认。
- [ ] R5（边界）：无因果声称；不把指数衰减冒充无限精确记忆。

## 三、判定

- R1 PASS + R2-R5 PASS = 远端信号真越过有限窗口，且一阶能力不退化 → 递归状态方向成立（owner"经历改变主体"的关键一步）。
- R1 FAIL = 递归状态仍没保住远端关联，如实报，不调 α_h 续命。
- 任一走歪项命中 → 退回；不标记目标完成。
- 不声称因果理解/生命/通用智能；不拿验证器 PASS 当能力。
