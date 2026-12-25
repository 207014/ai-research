---
id: proj-ws-daygo-review
title: Daygo 只读代码审查：一份「AI 主写 + 人类裁决」的第三方 Go 项目审计样本
type: project
status: done
created: 2026-11-02
updated: 2026-11-02
summary: 对一个第三方开源项目（Jwz-git/Daygo，main @ 8f96626，MIT，35 stars，2026-09-09 创建）做的**只读**代码审查：结论是"不是 README 工程"，代码质量约 8/10；同时给出 5 条缺陷与技术债（`Run()` 350 行单函数、每次 Open 都跑 UPDATE 且硬编码 14400 与 `time.Now()` 绕过测试时钟、前端 runner 靠传递依赖、v1 范围外代码已落地、诊断面不一致），并按证据等级区分「已核」与「仅文档声明」。
tags: [代码审查, 只读, go, 证据分级, ai协作]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "report.md 全文 33 行读完；同目录的数据产物（commits.txt 14.5 KB、tree_flat.txt 100 KB、go_src.txt 6.6 KB、go_test.txt 5.1 KB、tree3.mjs 2.1 KB、4 张 PNG）**未读**"
deletion_readiness: partial
what_would_be_lost: "report.md 与同目录的 `commits.txt`(14.5 KB) 与 `tree_flat.txt`(100 KB) 是**审查当时的仓库快照**（提交序列与文件树），删掉后无法复算报告里的文件计数（223 个 Go 源文件、154 个 `_test.go`、跨层分布在 app/storage/platform/analysis/ai）。"
references:
  - "daygo-review/report.md:4（结论：不是 README 工程；代码质量约 8/10）"
  - "report.md:7（仓库/语言规模读数）"
  - "report.md:10（分层：main.go 493 B、app.go 唯一 import wails、gate.sh 交叉构建证明核心不依赖 GUI）"
  - "report.md:13（retry 指数退避+抖动；LLM 输出按不可信数据；SQLite 打开方式）"
  - "report.md:16（已核的安全项：Credential Manager、SSRF 防护）"
  - "report.md:19-24（5 条缺陷/技术债）"
  - "report.md:26-30（AI 协作强度：AGENTS.md 26 KB、gate.sh 覆盖项、28 篇 ADR、零 Co-Authored-By）"
salvaged_code:
  - path: code/ws-daygo-review/report.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review/report.md
    source_sha256: f756994ed4e2789be187f88c1f99912f2e6ccc5af3707645abff18f39825da18
    copied_at: 2026-11-02
  - path: code/ws-daygo-review/commits.txt
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review/commits.txt
    source_sha256: 1d09db1308df243470cdc8074c50c83e7d15f0dd13759c593b14de8f7b6ba744
    copied_at: 2026-11-02
  - path: code/ws-daygo-review/tree3.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review/tree3.mjs
    source_sha256: 3c85088c22e4c0fc1d544d5f86a1503cb6405d15df8e9be370e6c5966548b095
    copied_at: 2026-11-02
  - path: code/ws-daygo-review/go_src.txt
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review/go_src.txt
    source_sha256: 45d96bddd98890e9960f501d324d5e55f522978f2b53f8920381d50742fb0536
    copied_at: 2026-11-02
  - path: code/ws-daygo-review/go_test.txt
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/daygo-review/go_test.txt
    source_sha256: 7d77b6d1702b9b5a308818eca1da782b2713e396bd951d448a4e4d35532edabd
    copied_at: 2026-11-02
relations:
  - type: evidence_for
    target: dec-ws-keep-negative-evidence
    evidence: "报告 :15-17 显式分「已核」与「未核」两栏（如 SSRF 防护「是真做了」vs 屏蔽应用脱敏占位帧与资源处理器「仅见文档声明，未读实现」）"
  - type: depends_on
    target: know-ws-asar-bundle-probing
    evidence: "同属「只读探针」工具箱：一个读 Electron 归档与 bundle，一个读 Go 仓库结构与提交序列"
---

## 是什么

一份**只读**的第三方代码审查（对象：`Jwz-git/Daygo`，`main @ 8f96626`），产物是 `report.md`(4,987 B) + 数据快照（`commits.txt` 14.5 KB、`tree_flat.txt` 100 KB、`go_src.txt` 6.6 KB、`go_test.txt` 5.1 KB、`tree3.mjs` 2.1 KB、4 张页面/时间线截图）。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么审查要分「已核/未核」两栏**：报告明确区分「我亲自核验」与「仅为项目文档自述」—— 前者才可作为结论，后者只能标注（`dec-ws-keep-negative-evidence` 的不可静默）。
**为什么结论落在「风险不在正确性、在体量与自研基础设施」**：抽查的 Go 核心达到有纪律团队水准（错误包装/context/事务/锁/SQLite 配置），但 v1 范围外代码已落地（chat 115 KB、agentbridge 约 98 KB）。

## ★ 怎么实现（方法、命令、参数、阈值）

审查方法：GitHub API/tree 取规模 → 抽查源码（`cmd/daygo/main.go`、`internal/app/app.go`、`storage/{open,pragma}.go`、`ai/{retry,structured}.go`、`analysis/validator.go`、`favicon/guard.go`）→ 看门禁 `scripts/gate.sh`（`CGO_ENABLED=0` 三平台交叉构建 + go test/vet/gofmt + 前端 test/typecheck/build + check-docs）→ 看协作痕迹（AGENTS.md/CLAUDE.md 符号链接/ADR/commit 格式与 Validation 段）。
判据：结论里每条都挂文件或数字（如 main.go 493 B、`_test.go` 154 个 ≈ 源码 83%、299 前端用例）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- daygo-review/report.md:4（结论：不是 README 工程；代码质量约 8/10）
- report.md:7（仓库/语言规模读数）
- report.md:10（分层：main.go 493 B、app.go 唯一 import wails、gate.sh 交叉构建证明核心不依赖 GUI）
- report.md:13（retry 指数退避+抖动；LLM 输出按不可信数据；SQLite 打开方式）
- report.md:16（已核的安全项：Credential Manager、SSRF 防护）
- report.md:19-24（5 条缺陷/技术债）
- report.md:26-30（AI 协作强度：AGENTS.md 26 KB、gate.sh 覆盖项、28 篇 ADR、零 Co-Authored-By）

## ★ 完成了什么（状态 + 可复算读数）

done。`report.md`(4,987 B / 33 行) 全文读完；同目录快照产物（`commits.txt` 14.5 KB、`tree_flat.txt` 100 KB、`go_src.txt`、`go_test.txt`、`tree3.mjs`）已逐字保留在 `code/ws-daygo-review/`。
读数：仓库 **25.8 MB**（Go 2.42 MB、TS 1.11 MB、Vue 824 KB）；`internal` 下 **223 个 Go 源文件 + 154 个测试**；MIT、35 stars、2026-09-09 创建。

## 到哪一步（事实层）

- 目录实测：11 文件 / 1.72 MB（4 张 PNG 占 1.67 MB）。
- 仓库规模（报告 `:7`）：**25.8 MB**；其中 Go 2.42 MB、TS 1.11 MB、Vue 824 KB、C++ 169 KB、Swift 100 KB；`internal` 下 **223 个 Go 源文件（1.34 MB）+ 154 个 `_test.go`（1.11 MB，≈源码 83%）**；分层文件/测试数：app 102/44、storage 76/40、platform 92/23、analysis 21/13、ai 30/12；前端 `frontend/tests` **51 个 `.test.ts`**（自研 runner，commit 记录 **299 用例**）、`src/api` 27 个薄模块、9 种语言包、5 个 workflow。许可 MIT，35 stars，2026-09-09 创建。

## 结论与留下的资产（语义层）

**总判（`:4` 原文）**：**不是"README 工程"**；抽查的 Go 核心达到有纪律团队的交付水准——分层边界由**文档 + 门禁双重约束**落实，错误包装/context/事务/锁/SQLite 配置写法专业，测试不是空壳；工程化程度高，**AI 协作痕迹极强且制度化**；主要风险不在正确性，而在**体量、自研基础设施与 v1 范围外代码**。代码质量约 **8/10**（个人/小团队尺度）。

**分层为什么成立（`:10`）**：`cmd/daygo/main.go` 仅 **493 字节**，只做 mcp/agentcli/app.Run 三路分发；`internal/app/app.go` 是**唯一 import wails 的层**（并嵌入 `frontend.Assets`）；`scripts/gate.sh` 用 `CGO_ENABLED=0` 对 linux/darwin/windows 交叉构建 `./internal/...`，**证明核心不依赖 GUI**；`storage/open.go` 顶部注释声明纯 Go 驱动只在此包；`storage/pragma.go` 把 WAL/NORMAL/busy_timeout/foreign_keys **写进 DSN 而非 open 后执行语句**，并逐条读回校验；只读实例 `mode=ro` + `query_only` 双保险，写事务 `_txlock=immediate`。报告点名"取锁顺序（写锁→只读降级→捕获锁）与 `store.go` 的 Read/Write/withDefaultTimeout 是最扎实的两处"。

**错误处理与并发（`:13`）**：`ai/retry.go` 指数退避 + 抖动 + Retry-After + 限流专用 15s 基线 + 单次 2min 超时，**sleep 走 ctx**；`Store` 订阅表在互斥内 close 避免 send/close 竞态；Close 对 nil 幂等并用 `errors.Join`；**LLM 输出按不可信数据处理**——`ai/structured.go` 用 jsonschema/v6 校验并从噪声文本括号配平提取 JSON，`analysis/validator.go` 把越界/重叠/缺口转成人类可读 issue 交纠正循环。

**安全（`:16`，分已核/未核）**：已核——pragma 固定值与 AGENTS.md 一致；Windows 密钥走 `advapi32` Credential Manager（CREDENTIALW 布局、大小上限、CredFree），前端 provider DTO **只有 `hasSecret`、无读取绑定**；`favicon/guard.go` 在 `DialContext` 中解析后校验 IP 并**直连已校验地址**，另加 RFC 5735/6598/6890 保留段与 253 字符/读取上限 ⇒ **SSRF 防护是真做了**。未核——屏蔽应用脱敏占位帧、资源处理器"数字 ID + 目录包含"（仅见文档声明，未读实现）。

**AI 协作强度：高（置信度高）（`:26-30`）**：`AGENTS.md` **26 KB** 写依赖方向规则、隐私红线、提交格式、门禁，并有原句"**测试挂了就改期望是本项目要防的主要失效模式**"；`CLAUDE.md` 是 **9 字节符号链接**（tree mode 120000）指向它；`scripts/gate.sh` 一条命令覆盖 `go test ./internal/...`、vet、gofmt、三平台交叉构建、前端 test/typecheck/build、`check-docs`（69 文档）、NSIS 安装器夹具；`docs/decisions` **28 篇 ADR**、`docs/modules` 11 篇执行册；commit 全为 `<area>: <lowercase imperative>`，**正文带 Validation 与未验证项**（28 条中 11 条含 Validation、7 条提 gate），例 `cf40279`："Verified with 299 frontend unit tests… **No browser visual check and no real Wails authorization run**"。
**署名事实**：作者 Jwz-git 26 条 / AwayC 5 条 / stilton 2 条，**零 Co-Authored-By、零 Claude/Copilot/Codex 字样**；分支模型 main 稳定 / test 开发，CI 只在 test 上跑——即"**AI 执行、人类署名**，痕迹在流程而非署名"。

## 坑与教训

报告列出的 5 条缺陷/技术债（`:19-24`）：

1. `internal/app/app.go` 的 `Run()` 约 **350 行单函数**，塞入装配、锁、清理、agent socket、维护、分析、提醒、更新器 ⇒ **组合根过胖、端到端不可测**（`backend.go` 已 32 KB）。
2. `storage/open.go` 的 `sanitizeCorruptCards`：RW 下**每次 Open 都执行一次 UPDATE**，阈值 **14400 硬编码**、`time.Now()` **绕过 `Store.clock` 测试时钟**、错误被 `_ =` 丢弃 —— 与同文件"环境失败绝不写库"的克制不一致。
3. `frontend/scripts/run-unit-tests.mjs` import 了 `esbuild` 与 `@vue/compiler-sfc`，但 **package.json 未声明**这两个 devDependency（靠 vite / @vitejs/plugin-vue 的传递依赖）⇒ **升级即断**，且无覆盖率。
4. **范围与体量**：AGENTS.md 自述 chat/agent "v1 不交付"，但 `internal/chat` 115 KB（9 文件/5 测试）、agentbridge+agentread+agentcli+mcp 约 98 KB 已落地；`analysis/service.go` 74 KB、`docs/05-interface-contract.md` **146 KB** —— 单文件 review 成本高。
5. **诊断面不一致**：app.go 多处 `log.Printf`，而非 storage 的 observer/breadcrumb。

## 待办 / 可清理项

`deletion_readiness: partial`。若用户要删，建议先保留 `commits.txt` 与 `tree_flat.txt`（审查当时快照，报告里的计数靠它们复算）与 `report.md`；4 张 PNG（1.67 MB）是页面截图，可另议。`cleanup_candidate: false`。