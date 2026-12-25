---
id: know-ws-local-llm-27b-contract-freeze-advice
title: （已被推翻）曾建议用稠密 27B 做合同冻结类任务
type: knowledge
status: superseded
created: 2026-11-02
updated: 2026-11-02
summary: 这是一条**被实测推翻的建议**：因 Qwen3.8-27B 的 SWE-bench Pro 61.7 / LiveCodeBench 90.3 是候选里最高的，曾建议用 27B 稠密模型做「合同冻结」这类长结构化输出任务。实测证明它在 6800 XT 上只有 16.05 t/s，300 行模块要跑 20 分钟以上，建议作废。保留此卡是为了让「谁推翻了谁」可追溯。
tags: [负结果, 本地模型, 选型, superseded]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/实测tok-s报告.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/本地大模型选型报告.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "实测tok-s报告.md 全文 95 行（作废声明在 :65-68）、本地大模型选型报告.md 全文 185 行"
deletion_readiness: partial
what_would_be_lost: "原文已逐字保留在 code/ws-ops-docs/；本条作为「被推翻的旧结论」的追溯条目本身不可再生（若无此卡，读者会以为从未有过该建议）。"
salvaged_code:
  - path: code/ws-ops-docs/实测tok-s报告.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/实测tok-s报告.md
    source_sha256: 156f034f759aaaa26f9d20ebd1a08cfbdbb41e4d8c030f6ccdd7a6a094f76cc4
    copied_at: 2026-11-02
relations:
  - type: superseded_by
    target: know-ws-local-llm-40tps-selection
    evidence: "实测tok-s报告.md:68 原文「原先"用它做合同冻结"的建议**作废**——稠密 27B 在这张卡上就是慢」；新口径见该卡「稠密速度 = 带宽 ÷ 体积」表"
---

## 结论（当时的建议，现已作废）

因 **Qwen3.8-27B** 的 SWE-bench Pro **61.7**、LiveCodeBench v6 **90.3** 是当时候选池里最高的（`本地大模型选型报告.md:69`），曾建议「要更高能力上限就用 Qwen3.8-27B」，并把它列为「能力天花板的合同冻结/长结构化输出任务」候选。

## 成立条件与边界

该建议**只在「速度不计入判据」时成立**。项目的硬指标自始就是 `tg128 ≥ 40 tok/s`（`本地大模型选型报告.md:4`），而这一条从未被 27B 稠密模型满足——所以这个建议从提出起就与硬指标冲突，只是当时没有实测数字可以裁决。

## 证据（推翻它的读数）

- 实测 tg128 = **16.05 t/s**（`实测tok-s报告.md:19`），而 MoE 同批为 62–76 t/s；差距 **4.6 倍**（`:23-33`）。
- 影响量级（`实测tok-s报告.md:67` 原文）：**「16 t/s 意味着一个 300 行的 Rust 模块要跑 20 分钟以上，实测下来不可用。」**
- 诊断已排除配置性问题（核显干扰 / flash-attn / 层回落 CPU），确认差距是架构本身（`:37-45`）。

## 反例 / 已被证伪的相关说法

- 旧说法：**「能力最强的就是最适合做合同冻结的」** → 证伪：合同冻结需要一次性输出约 8,000 token（P0-03 实测 7983 token），在 16 t/s 下要 8 分钟以上，且期间占满显存。
- 旧说法：**「MTP 可以把它救回来」** → 部分成立但有边界：Qwen3.8-27B **没有官方 MTP 量化版**（unsloth 只出普通 GGUF），拿不到 1.4–2x 加速（`本地大模型选型报告.md:99`）。