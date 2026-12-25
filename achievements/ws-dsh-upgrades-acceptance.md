---
id: ach-ws-dsh-upgrades-acceptance
title: 成果：DSH「取长补短」九项改造逐项验收（含三条被拒/部分通过）
type: achievement
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 一轮把 DSH 改造成「能看屏幕、能持久登录、有技能、会自动记忆、有危险操作确认」的改造，交付后逐项验收：9 项里 7 项通过、1 项部分通过（PTC run_code 可用但 3 步实操待做）、1 项未测（Office 渲染）。验收每项都给了可复核证据（工具清单、Cookie 库字段、被拒错误串、request/header 快照）。
tags: [dsh, 验收, 成果, 插件, 权限]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/acceptance/验收结果-20261022.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/DSH-取长补短-交付说明-20261022.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/acceptance
confidence: high
unread: false
material_only: true
extraction:
  read_level: full
  files_read: 2
  notes: "全文读完 acceptance/验收结果-20261022.md(33 行)；DSH-取长补短-交付说明 读前 60/240 行（含总览表与 A/B/C 三节）"
deletion_readiness: partial
what_would_be_lost: "①验收结果的**证据文件本身在工作区根**：acceptance-winmcp-desktop*.png（3 张，共 2.28 MB）、acceptance-bilibili-*.png（4 张）、acceptance-edit-guard-test.txt(73 B)、bilibili-home-20261022.png；②`acceptance/` 目录 11 文件（6 个 PTC yml + 3 个解析脚本 + 1 个日志）。本卡保留了逐项结论与关键证据串，但图片与 yml 未逐字保留。"
reproduce: |
  1) 【证据原料可再生】验收证据是截图与文本：`acceptance-winmcp-desktop*.png`(3 张 / 2.28 MB)、`acceptance-bilibili-*.png`(4 张)、`bilibili-home-20261022.png`、`acceptance-edit-guard-test.txt`(73 B) —— **重新跑一遍验收步骤即可再拍**（步骤见正文 9 项与 `acceptance/验收结果-20261022.md:31-33` 的三条待办）。
  2) 【必须重启才可复现的项】B（可见窗口/登录保持）、C（Office 渲染自查）、D（权限切换）、E（新会话技能列表）、G（`mcp__winmcp__*` 是否出现）、F1（8 轮+6 小时触发沉淀）——**重启 DSH 后逐项重做**是唯一复现路径（插件装配期解析一次，运行期不重载）。
  3) 【判据（可核对）】G：本会话可见 **17 个** winmcp 工具 + `Screenshot` 成功 + `Snapshot` 返回含坐标的 UI 树；J：`workspace-write` 下写桌面被拒并返回 `[sandbox: file access denied under workspace-write mode]`，带审批升级经批准后成功；H：未读直接 `edit` 被拒（`file has not been read`）；A：headless `DSH_TOOLS_MODE=ptc` 工具列表只有 `['run_code']`、Native 对照 **25** 个工具。
  4) 【判档】截图/文本可再生、`.png` 属原料不进库 ⇒ 本卡只留步骤与判据；证据本体若要留档需单独决策（当前未搬进 `code/`）。

relations:
  - type: caused_by
    target: proj-ws-dsh-plugins
    evidence: "交付说明:5「H/J 没有重打包 app.asar，而是用 DSH 官方插件 API 实现同等效果，已用真实 headless 会话验证」——H（工具描述重写）与 F1（自动记忆）由本地插件实现"
  - type: evidence_for
    target: know-ws-theory-gate-tiering
    evidence: "验收 :16 J 项记录的沙箱拒绝串 `[sandbox: file access denied under workspace-write mode]` 与「带审批升级重试」流程，同属权限/闸门机制的一手现场"
---

## 成果是什么

对 DSH（DeepSeek Harness）的一轮能力补强，交付物分 10 项（A/B/C/D/E/F1/F2/G/H/I/J），验收按项逐条给证据。核心是把能力加在**插件层**而不是改安装包：H（17 个工具描述重写）与 F1（每轮召回 + turn/end 沉淀记忆）都由本地插件实现。

## 可复算的读数

验收表（`acceptance/验收结果-20261022.md:10-18` 原文，每条都带关键证据）：

| # | 验收项 | 结果 | 关键证据（原文摘要） |
|---|---|---|---|
| 1 | G：`mcp__winmcp__*` 存在并截桌面图 | 通过 | 本会话可见 **17 个** winmcp 工具；`Screenshot` 截全桌面；`Snapshot` 返回含 DSH 窗口按钮/输入框坐标的 UI 树 |
| 2 | B1：浏览器有可见窗口 | 通过 | 桌面截图可见 Edge 打开 bilibili（`acceptance-winmcp-desktop-browser.png`、`...-loggedin.png`） |
| 3 | B2：B 站登录保持 | 通过（进程级） | 持久 profile 的 Cookies 库含 `SESSDATA`/`DedeUserID`/`bili_jct`；关进程再开后头像出现、无登录按钮 |
| 4 | E：四个技能出现并加载一个 | 通过 | 目录含 `implement`/`triage`/`retro`/`handoff`；实际加载 `handoff`，base dir 为 `C:\Users\<user>\.dsh\skills\handoff`；`grill-me` 不在目录 |
| 5 | F1：记忆召回 + 沉淀 | 通过 | 说出 MEMORY.md 第一条；验收期间 11:31:23 自动沉淀触发：**25 turns**、跳过 **2 个含密钥 turn**、新增 1 条偏好主题，MEMORY.md **4→5 条** |
| 6 | H：新工具描述、先读再改 | 通过 | request/header 中 `read`/`edit` 为新描述；未读直接 `edit` 被拒（`file has not been read`）；read 后 edit 成功 |
| 7 | J：越界写审批 | 通过 | `workspace-write` 下写桌面被拒：`[sandbox: file access denied under workspace-write mode]`；带审批升级重试经批准成功；切 `danger-full-access` 后直接成功无审批 |
| 8 | A：PTC 的 run_code | **部分通过** | headless `DSH_TOOLS_MODE=ptc` 新会话工具列表只有 `['run_code']`；Native 对照 **25 个**工具；`agent-preset-registry.default` 仍为 `standard`；headless 禁用了凭据存储，无法跑真实模型 3 步任务 |
| 9 | C：Office 渲染自查 | **本轮未测** | 用户本轮未要求 |

另有 C（Office 渲染）在交付说明里记为「文档完成，运行验收待做」，D（危险操作确认）记为「规则完成，权限切换待用户」，B/C/D/E 的运行时验收需重启 DSH 后人工确认（交付说明:5）。

## 交付物位置

- 验收报告：`acceptance/验收结果-20261022.md`
- 证据图片与文本：工作区根 `acceptance-*.png`（实测 **8 个 / 5 MB**）、`acceptance-edit-guard-test.txt`
- 每项的证据文件清单见验收报告 `:20-27`

## 复现方式

1. 重启 DSH 后逐项复跑 B/C/D/E（报告 `:31-33` 的「未完成/需人工确认」三条）；
2. PTC 3 步实操：GUI 新建任务选 PTC mode，跑一个三步小任务；
3. Office 渲染自查：按 AGENTS.md 的强制流程渲染并目检。

## 未被验证的部分

- **B2 的「DSH 完全重启后登录保持」未验证**：需托盘退出 DSH 再启动（会结束会话）；cookie 已确认落盘，报告写「预期保持」。
- **PTC 的 3 步实操未做**：只验证了底层 `run_code` 呈现与工具列表。
- **Office 渲染自查未测**。
- 本卡的读数全部来自 2026-10-22 的验收报告，**本轮我没有复跑任何一项**。