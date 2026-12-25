---
id: exp-ws-tanh-numeric-collapse
title: 经验：tanh 饱和把离散整数坍缩——所有数字符号的动作 embedding 变成同一个
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 动作语义编码把整数参数走连续 tanh 通道，结果 `tanh(45)…tanh(57)` 全部求值为 1.0，导致 0–9 与减号的 `emit_symbol` 动作 embedding **完全相同**、在读出中不可区分。修法是对 `parameter.codepoint` 在 ASCII 可打印范围 [32,126] 改用**离散 token**（`codepoint:<n>`），其他整数（dx/dy）仍保持连续编码。代价明确：embedding 身份改变 ⇒ 旧 checkpoint 失效、必须重训。
tags: [数值坍塌, tanh, 离散编码, checkpoint, 教训, 小梦]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/M1-状态分析报告-20261004.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "M1-状态分析报告-20261004.md 全文 508 行；本案例在 §1.4（:141-183），含提交信息、修复代码、影响评估与两条新增测试"
deletion_readiness: partial
what_would_be_lost: "原文已逐字保留；本卡内联了问题、修复代码、影响评估与测试名，但 `action_semantics.py` 周边实现（token 生成全貌）未进库。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/M1-状态分析报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/M1-状态分析报告-20261004.md
    source_sha256: 8f4abb7cf97f3971cd2a3e6389e2500e6c465e795713b7c4e45ffb77632724b3
    copied_at: 2026-11-02
reproduce: |
  【如何检测（照抄）】对每个候选码点验证 embedding 是否唯一：
  ```python
  import math
  vals = list(range(32, 127))
  sat = [v for v in vals if math.tanh(v) == 1.0]      # 本例 45..57 全部 == 1.0
  print(len(sat), sat[:5])
  ```
  判据：**若两个本应不同的离散参数经编码后向量相同 ⇒ 坍缩已发生**；更快的探针是比较 `emit_symbol` 动作的 embedding（不同数字符号应互不相同）。
  【修法（照抄，`action_semantics.py:95-99`）】
  ```python
  if type(value) is int and path == "parameter.codepoint":
      if 32 <= value <= 126:          # ASCII 可打印范围：保留离散身份
          add_token(f"codepoint:{value}")
          return
  ```
  边界：**只对 `parameter.codepoint` 生效**；`dx/dy` 等其他整数仍走连续编码（不要顺手全改）。
  【判据与测试】新增 `test_codepoint_parameters_are_not_collapsed`（不同码点有不同 embedding）与 `test_non_codepoint_integers_unchanged`（其他整数编码不变）；连同已有 4 个测试全绿。
  【代价（必须写明）】embedding 身份改变 ⇒ **旧 checkpoint 失效、必须重训**；报告原文把它列进"影响评估"而不是隐藏。
  【失败表现与排查】①修复后旧权重加载报维度/身份不一致 ⇒ 预期行为，需重训；②只有部分码点不同 ⇒ 检查是否落在 [32,126] 之外（超出范围未走离散分支）。

relations:
  - type: caused_by
    target: know-ws-m1-content-pipeline-status
    evidence: "报告 :141-183 是 M1 §1.4 的一节，标注为「✅ 提交76283fe」的已完成项"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "报告 :175-176 把「破坏兼容：旧checkpoint失效」「需重训」明确写进影响评估而不是隐藏，是同一纪律的实例"
---

## 发生了什么

**问题（报告 `:152-155` 原文）**：

- `tanh(45)`, `tanh(48)`, …, `tanh(57)` **全部求值为 1.0**；
- 导致所有数字符号（0–9）与减号的 `emit_symbol` 动作 embedding **完全相同**；
- 在 readout 中**不可区分**。

**修复（`action_semantics.py:95-99` 原文，提交 `76283fe` "Fix numeric collapse bug in action semantics"）**：

```python
# Fix: preserve discrete integer identity for codepoint parameters
# instead of collapsing them through tanh saturation (tanh(45..57) all = 1.0)
if type(value) is int and path == "parameter.codepoint":
    # ASCII printable range [32, 126]
    if 32 <= value <= 126:
        add_token(f"codepoint:{value}")
        return
```

**策略**：对 `parameter.codepoint` 的整数值使用**离散 token** 而非连续 tanh 编码；ASCII 可打印范围 [32,126] 保留离散身份；**其他整数参数（dx, dy 等）仍用连续编码**。

## 根因（不是表象）

**编码通道选择与参数语义不匹配**：码点是**离散身份**（45 与 57 是不同符号），却走了为**连续量**设计的 tanh 通路。在饱和区里，连续编码对输入不敏感——所以"每个码点不同"这一事实在 embedding 层被抹掉了。这不是 bug 在计算，而是**表示层设计错误**：任何超出饱和区的整数都退化成同一个向量。

## 代价

报告 `:173-177` 明确了三条影响：

- ✅ 修复正确：不同码点现在有不同 embedding；
- ⚠️ **破坏兼容：旧 checkpoint 失效**（embedding 身份改变）；
- ⚠️ **需重训**：必须重新训练才能评估 M1 统一语义的效果；
- ✅ 无回归：所有 4 个已有测试通过（另有 2 个新增测试）。

## 下次怎么做

1. **离散身份不要过连续压缩函数**：凡参数语义是"某个具体符号/枚举/编号"，就用离散 token（或 embedding 查表），不要走 tanh/sigmoid 类饱和通道。
2. **在修复时就写明兼容性代价**：本例把"旧 checkpoint 失效 + 需重训"直接写进报告的"影响评估"，这是能让后续决策（何时冻结合同）有据可依的关键一步。
3. **为坍缩写专门测试**：修复同时新增两条——`test_codepoint_parameters_are_not_collapsed`（验证不同码点有不同 embedding）与 `test_non_codepoint_integers_unchanged`（验证其他整数编码不变）。第二条尤其重要：**防止修复蔓延**。
4. **同类风险清单**：任何"整数/枚举经连续编码"的地方都要检查饱和区（dx/dy 保持连续是刻意的，但要有边界测试）。

## 当时的现场证据

- 提交：`commit 76283fe0edd51ca915a4f8c22e6fcf94a9efffb6`，`Author: Codex <codex@local>`，`Date: Sun Oct 4 12:44:56 2026 +0800`，message `Fix numeric collapse bug in action semantics`（`:145-149` 原文）。
- 该修复属于 M1 的"已完成"清单（`:436` 表格行："动作语义坍塌修复 ✅ 已修复 —— 证据=提交76283fe，位置=`action_semantics.py:95-99`"）。
- 与它并列的技术风险（`:381-388`）："action_semantics 修复**已破坏旧 checkpoint**，任何进一步修改 composition identity 也会破坏 checkpoint ⇒ 每次修复都需要重新训练，M7 能力验收延后"。