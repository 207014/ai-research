---
id: exp-ws-doc-done-vs-runtime-verified
title: 经验：文档/配置「完成」不等于运行验收通过——一轮 10 项交付里有 4 项待运行验证
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: DSH「取长补短」一轮 10 项改造里，交付说明把「配置/文档完成」与「运行验收」分开记：B/C/D/E 的运行验收需重启 DSH 后人工确认，F1（自动记忆）与 G（winmcp）也只能在重启后验证，H 只在 headless 会话里验证过描述。另有 F2 定时任务首跑事故：把含两处凭据的会话发给了外部 API，任务随即注销。教训：能力声称必须按「已验证 / 未验证」分栏，且外发数据必须先脱敏。
tags: [验收, dsh, 未验证声明, 凭据, 教训]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/DSH-取长补短-交付说明-20261022.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/acceptance/验收结果-20261022.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "DSH-取长补短-交付说明-20261022.md 读 180/240 行（:1-60 与 :61-180）；acceptance/验收结果-20261022.md 全文 33 行"
deletion_readiness: partial
what_would_be_lost: "两份原文未逐字保留（交付说明 17 KB / 验收结果 3.8 KB）；本卡内联了「完成 vs 未验证」的分栏结论与 F2 事故，但逐项验证命令与 14 个 profile 条目的细节未进库。"
relations:
  - type: evidence_for
    target: proj-ws-dsh-plugins
    evidence: "交付说明:5「B/C/D/E 的运行时验收需要重启 DSH 后人工确认」——插件装好≠行为可用，与插件需重启才生效的机制一致"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "交付说明:157 独立复审发现的问题清单（F2 输入侧未脱敏、非法 JSON 推进状态、未完成 turn 被总结等）与该清单「不可静默 / 谁写谁不验」两性质同源"
  - type: caused_by
    target: exp-ws-plugin-needs-restart-not-hot-reload
    evidence: "交付说明:5 与 :107 都写「重启 DSH 后」才验证，根因是插件装配在运行期不重载"
---

## 发生了什么

一轮 DSH 改造交付了 10 项（A/B/C/D/E/F1/F2/G/H/I/J），交付说明把每项标成**「完成」或「完成但运行验收待做」**两种状态，并在多处显式写「未验证：…」。重启后才可验证的项至少 4 个（B 浏览器可见窗口与登录保持、C Office 渲染自查、D 危险确认的权限切换、E 新会话技能列表）；G（`mcp__winmcp__*` 是否出现）与 F1（记忆是否被看到、8 轮 + 6 小时是否真的触发沉淀）同样只能重启后确认；H 只在**真实 headless 会话**里验证了工具描述被替换（`:140`）。

## 根因（不是表象）

1. **装配时机**：DSH 的插件/配置在启动装配期解析一次，运行期不重载 → 「文件已改」与「行为已变」之间有一步重启（`exp-ws-plugin-needs-restart-not-hot-reload`）。
2. **验收层级混用**：「配置合法（`dump-config` exit=0）」是**静态检查**，与「行为可用」不是一回事。交付说明把两者分开记，正是为了避免把前者当后者。

## 代价

**F2 定时任务首跑发生真实事故**（`:14` 原文）：「F2 首次试跑（10:55）曾把一份**含两处凭据**的会话发给 `api.deepseek.com`」；处理是**注销该任务**，脚本/日志/状态/5 条自动主题移入 `.trash-20261022`，改由 F1 本地插件接管，且**发送前会跳过含密钥的 turn**（`:14` 与 `:104`）。

独立复审（`:157`）另外发现并修复了 9 类问题，其中多条与「未验证就上线」同源：**F2 输入侧未脱敏、非法 JSON 推进状态、未完成 turn 被总结、runtime-context 混入、日志/debug 可能落密钥、archive 保留名、技能改在共享 junction 源、AGENTS.md 浏览器事实、计划任务电池设置**。

## 下次怎么做

1. **交付表必须分两栏**：「已完成（含证据）」与「未验证（需什么条件才能验）」。本轮的写法可直接复用（`:21-29` 的总览表 + 各节末尾的「未验证」行）。
2. **任何外发数据的路径都要先过脱敏**，并在失败后**注销该任务**而不是继续跑（F2 的处理方式）。
3. **谁写谁不验**：本轮实际跑过一次只读子代理复审，才捞出上面 9 类问题（`:157`）——自审不会发现这些。
4. **静态检查不能替代行为验收**：`dump-config exit=0`、YAML 合法、无 BOM 都只是「配置没写错」。

## 当时的现场证据

- `DSH-取长补短-交付说明-20261022.md:5` 原文：「结论：A、B（配置）、C（文档）、D（规则）、E、F1、G、H、J、I（流程）均已落地；B/C/D/E 的运行时验收需要重启 DSH 后人工确认。」
- `:65` 「**未验证**：真实 docx 的完整渲染检查。」
- `:89` 「**未验证**：重启后新会话的技能列表是否出现这 4 个；让模型加载其中一个。」
- `:107` 「**未验证**：重启 DSH 后新会话是否看到记忆；真实 8 轮 + 6 小时触发是否写入。」
- `:130` 「**未验证**：DSH 启动后 `mcp__winmcp__*` 是否出现、截图/点击是否可用。」
- `acceptance/验收结果-20261022.md:17`（A 项）自评**「部分通过」**：headless 新会话工具列表只有 `['run_code']`，Native 对照 25 个工具；且「headless 禁用了凭据存储，无法跑真实模型 3 步任务」。
- 同文件 `:31-33` 的「未完成/需人工确认」三条与本卡结论一致。