---
id: proj-ws-continuous-field
title: continuous_field：连续逆熵场全链条实验（四层正结果 + 一层负结果）
type: project
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 一套可复现的连续时间学习机制实验：固定步长 Euler 连续形变、闭环自生成、结构质量生长、开放图搜索四层都有实验证据（开环/闭环各 90/90），最后一层「原语自生成」是明确的负结果——没有合取原语时纯 tanh+深度+线性读出对奇偶函数停在随机水平（4/6/8 位最高 0.57），加一个 k 阶乘积特征直接 1.00。结论是缺合取原语与远端信用分配，不是宽度/深度/算力。
tags: [连续时间, 逆熵, 负结果, 实验, 信用分配]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/continuous_field
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "全文读完 continuous_field/FINAL.md(69 行)；README.md(24.7 KB) 只读结构未逐段；run_experiment.py/ctfield/field.py/tools/primitive_limit.py/tools/structure_field.py 已逐字保留但未读正文"
deletion_readiness: partial
what_would_be_lost: "①`runs/` 下 8 个运行目录（tuning_seeds_0_4、closed_loop_0_4/5_9、heldout_seeds_5_9、structure_field*、structure_probe、structure_search）的原始读数与 report.md——FINAL.md 只给了汇总数字，逐 seed 明细会消失；②`README.md`(24.7 KB) 与 `tools/structure_field.py`(18 KB) 的完整方法叙述（脚本已保留，README 未保留）；③10 个 .md 与 36 个 .json/20 个 .npz 的中间产物。"
references:
  - "continuous_field/FINAL.md:14-20（四层正结果 + 第 5 层负结果的读数表）"
  - "FINAL.md:24-33（primitive_limit 判定实验：4/6/8 位奇偶的三种编码对照）"
  - "FINAL.md:35-43（本地规则只有一阶视野 ⇒ 无法完成远端信用分配）"
  - "FINAL.md:45-52（唯一正确的下一步：伴随状态 λ 的连续时间 adjoint）"
  - "FINAL.md:69（`ctfield/field.py` 默认关闭时主实验逐位不变、max diff=0）"
salvaged_code:
  - code/ws-continuous-field/run_experiment.py
  - code/ws-continuous-field/ctfield/field.py
  - code/ws-continuous-field/ctfield/config.py
  - code/ws-continuous-field/ctfield/metrics.py
  - code/ws-continuous-field/tools/primitive_limit.py
  - code/ws-continuous-field/tools/structure_field.py
relations:
  - type: evidence_for
    target: exp-ws-brain3-local-credit-cannot-build-conjunction
    evidence: "FINAL.md:8-10 与 :24-33 的 primitive_limit 判定实验：4/6/8 位奇偶 1 层 tanh 0.450/0.487/0.506、2 层 0.450/0.545/0.572、加 k 阶乘积特征全 1.000"
  - type: contradicts
    target: exp-ws-brain3-local-credit-cannot-build-conjunction
    inferred: false
    evidence: "FINAL.md:35-43 明确「本地规则（Oja、归一化 LMS、结构质量相关驱动）只看到自己那一层的一阶相关，看不到乘法需要的远端信用分配」，与该经验的结论方向一致；本边作为同向证据而非冲突，见 note"
    note: "本意是并列证据；真正的冲突面在「再加一层」这一解法上被实验否定（FINAL.md:42）。"
---

## 是什么

`continuous_field/`：一组围绕「连续时间场 + 本地学习规则」的实验代码与运行记录（99 文件 / 3.46 MB：`.json`×36、`.py`×21、`.npz`×20、`.md`×10）。FINAL.md 的定位自述：**「一个完整的、可复现的负结果 + 四层正结果」**。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么这条路走到「原语不可约」**：场里的本地规则（Oja / 归一化 LMS / 结构质量驱动）只能改局部权重与选结构，看不见「一个 k 阶特征的收益要反传到 k 层权重」这条链（FINAL.md:35-43）。
**为什么「再加一层」被否定**：随机两层 tanh 在 parity 上仍停在随机水平，加一个 k 阶乘积特征就直接 100% ⇒ 缺的是合取原语，不是宽度/深度/算力。

## ★ 怎么实现（方法、命令、参数、阈值）

复现命令（FINAL.md 给出）：`run_experiment.py --seeds 5`（开环 90/90）、`run_experiment.py --feedback`（闭环 90/90，比开环低约 14 点）、`tools/structure_field.py`（parity12 新比特 0.43→0.98）、`tools/structure_field.py --open-graph`（0.47→0.89）、`tools/primitive_limit.py`（4/6/8 位奇偶最高 0.57 vs 加乘积特征 1.00）。
下一步实现（未做）：`τ_λ dλ/dt = -λ + (∂f/∂s)ᵀλ + (∂loss/∂s)` 与 `dK/dt += η·λ⊗u`。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- continuous_field/FINAL.md:14-20（四层正结果 + 第 5 层负结果的读数表）
- FINAL.md:24-33（primitive_limit 判定实验：4/6/8 位奇偶的三种编码对照）
- FINAL.md:35-43（本地规则只有一阶视野 ⇒ 无法完成远端信用分配）
- FINAL.md:45-52（唯一正确的下一步：伴随状态 λ 的连续时间 adjoint）
- FINAL.md:69（`ctfield/field.py` 默认关闭时主实验逐位不变、max diff=0）

## ★ 完成了什么（状态 + 可复算读数）

done（负结果 + 四层正结果）。6 个脚本（run_experiment.py、ctfield/{field,config,metrics}.py、tools/{primitive_limit,structure_field}.py）逐字保留在 `code/ws-continuous-field/`（含子目录）。
读数：开环/闭环 seeds 0–9 各 **90/90**；parity12 新比特 0.43 → **0.98**（结构场）与 0.47 → **0.89**（开放图）；奇偶 1 层/2 层/加乘积 = 0.450/0.450/**1.000**（4 位）等。
**未完成**：`runs/` 8 个运行目录的逐 seed 明细未进库。

## 到哪一步（事实层）

层次与读数（全部来自 FINAL.md 的表格，且给了复现命令）：

| 层 | 机制 | 证据读数 | 复现命令 |
|---|---|---|---|
| 1 连续形变 | 固定步长 Euler；s/K/W/P/Q 全由失配场连续形变，包内无 if/阈值 | 开环 seeds 0–9：**90/90**；失配峰值→后期 −42%；新比特无泄漏 | `run_experiment.py --seeds 5` |
| 2 闭环自生成 | 采样输出回灌输入流，环境只给结果信号 | 闭环 seeds 0–9：**90/90**；比开环低约 14 个点（暴露偏差，真实退化） | `run_experiment.py --feedback ...` |
| 3 结构质量 | 合取节点质量 `a_j` 从 0 连续生长，驱动用目标流中心化协方差² | parity12 新比特：固定场 0.43 vs 结构场 **0.98** | `tools/structure_field.py` |
| 4 开放图 | 父节点随机变异 + 掩码自指优先 + 质量选择；首个全掩码后冻结 | parity12 新比特：固定场 0.47 vs 开放图 **0.89**（54/655/387 步找到全掩码） | `tools/structure_field.py --open-graph` |
| 5 原语自生成 | 只给 tanh + 线性混合 + 深度，不给乘积 | 4/6/8 位奇偶最高 **0.57**；给一个 k 阶乘积特征 → **1.00** | `tools/primitive_limit.py` |

第 5 层的判定实验表格（FINAL.md:24-33，训练/测试各 4096 个独立样本，随机 tanh 特征 + 最小二乘读出）：

| k 位奇偶 | 1 层 tanh | 2 层 tanh | 2 层 + 显式 k 阶乘积 |
|---|---|---|---|
| 4 | 0.450 | 0.450 | **1.000** |
| 6 | 0.487 | 0.545 | **1.000** |
| 8 | 0.506 | 0.572 | **1.000** |

## 结论与留下的资产（语义层）

1. **负结果的价值在于定位**：深度从 1 层加到 2 层几乎不动（0.450→0.450、0.487→0.545、0.506→0.572），加一个乘积特征就 100%——所以瓶颈是「合取原语不可约」，不是宽度/深度/算力。
2. **机制解释**：场里的本地规则（Oja、归一化 LMS、结构质量相关驱动）只做两件事——改局部权重、选结构；它们回答不了「深层隐藏权重该往哪改才能合成一个乘法」，因为乘法需要**远端信用分配**（k 阶特征的收益要反传到 k 层权重上），本地规则只看自己那层的一阶相关。
3. **唯一正确的下一步（FINAL.md:45-52）**：给连续场加一个伴随状态 `λ(t)`，与状态/权重同一条时间线连续积分——即连续时间 equilibrium propagation / adjoint 方法。代码块原文：

```text
τ_λ dλ/dt = -λ + (∂f/∂s)ᵀ λ + (∂loss/∂s)
dK/dt  += η · λ ⊗ u   （用伴随代替局部失配）
```

4. **兼容性事实**：`ctfield/field.py` 默认关闭时主实验逐位不变，已核对 **max diff = 0**（FINAL.md:69）——即新增机制不以破坏旧读数为代价。

## 坑与教训

- 闭环比开环低约 14 个点不是噪声，是**暴露偏差的真实退化**，FINAL.md 明确标注出来而不是藏掉。
- 「再加一层/再调参」在这条路线上已被实验否定；把它当负面清单比当待办更准确。

## 待办 / 可清理项

`deletion_readiness: partial`（注意：本字段在知识库里以 project 卡为准）。若用户要删，先保 `runs/*/report.md` 与 `README.md`。`cleanup_candidate: false`。