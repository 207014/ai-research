# Daygo 只读代码审查（Jwz-git/Daygo, main @ 8f96626）

## 结论
不是"README 工程"。抽查的 Go 核心达到有纪律团队的交付水准：分层边界由文档 + 门禁双重约束落实，错误包装、context、事务、锁、SQLite 配置写法专业；测试不是空壳。工程化程度高，AI 协作痕迹极强且制度化。主要风险不在正确性，而在体量、自研基础设施与 v1 范围外代码。

## 数据（GitHub API / tree）
仓库 25.8 MB；Go 2.42 MB、TS 1.11 MB、Vue 824 KB、C++ 169 KB、Swift 100 KB。internal 下 223 个 Go 源文件（1.34 MB）+ 154 个 `_test.go`（1.11 MB，≈源码 83%）；app 102 文件/44 测试、storage 76/40、platform 92/23、analysis 21/13、ai 30/12。前端 `frontend/tests` 51 个 `.test.ts`（自研 runner，commit 记录 299 用例）、`src/api` 27 个薄模块、9 种语言包。5 个 workflow。MIT，35 stars，2026-09-09 创建。

## 分层：文档声明基本成立
`cmd/daygo/main.go` 仅 493 字节，只做 mcp / agentcli / app.Run 三路分发。`internal/app/app.go` 是唯一 import wails 的层（并嵌入 `frontend.Assets`）。`scripts/gate.sh` 用 `CGO_ENABLED=0` 对 linux/darwin/windows 交叉构建 `./internal/...`，证明核心不依赖 GUI。`storage/open.go` 顶部注释声明纯 Go 驱动只在此包；`storage/pragma.go` 把 WAL/NORMAL/busy_timeout/foreign_keys 写进 DSN（而非 open 后执行语句），并逐条读回校验；只读实例 `mode=ro` + `query_only` 双保险，写事务 `_txlock=immediate`。取锁顺序（写锁→只读降级→捕获锁）与 `store.go` 的 Read/Write/withDefaultTimeout 是最扎实的两处。

## 错误处理与并发
`ai/retry.go`：指数退避 + 抖动 + Retry-After + 限流专用 15s 基线 + 单次 2min 超时，sleep 走 ctx。`Store` 订阅表在互斥内 close，避免 send/close 竞态；Close 对 nil 幂等并 `errors.Join`。LLM 输出按不可信数据：`ai/structured.go` 用 jsonschema/v6 校验并从噪声文本括号配平提取 JSON；`analysis/validator.go` 把越界/重叠/缺口转成人类可读 issue 交纠正循环。

## 安全：已核与未核
已核：pragma 固定值与 AGENTS.md 一致；Windows 密钥走 advapi32 Credential Manager（CREDENTIALW 布局、大小上限、CredFree），前端 provider DTO 只有 `hasSecret`、无读取绑定；`favicon/guard.go` 在 DialContext 中解析后校验 IP 并直连已校验地址，另加 RFC 5735/6598/6890 保留段与 253 字符/读取上限——SSRF 防护是真做了。
未核：屏蔽应用脱敏占位帧、资源处理器"数字 ID + 目录包含"（仅见文档声明，未读实现）。

## 缺陷 / 技术债
1. `internal/app/app.go` `Run()` 约 350 行单函数，塞入装配、锁、清理、agent socket、维护、分析、提醒、更新器——组合根过胖，端到端不可测（backend.go 已 32 KB）。
2. `storage/open.go` `sanitizeCorruptCards`：RW 下每次 Open 都执行一次 UPDATE，阈值 14400 硬编码、`time.Now()` 绕过 `Store.clock` 测试时钟、错误被 `_ =` 丢弃，与同文件"环境失败绝不写库"的克制不一致。
3. `frontend/scripts/run-unit-tests.mjs` import 了 `esbuild` 与 `@vue/compiler-sfc`，但 package.json 未声明这两个 devDependency，靠 vite / @vitejs/plugin-vue 的传递依赖；升级即断，且无覆盖率。
4. 范围与体量：AGENTS.md 自述 chat / agent "v1 不交付"，但 `internal/chat` 115 KB（9 文件/5 测试）、agentbridge+agentread+agentcli+mcp 约 98 KB 已落地；`analysis/service.go` 74 KB、`docs/05-interface-contract.md` 146 KB，单文件 review 成本高。
5. 诊断面不一致：app.go 多处 `log.Printf`，而非 storage 的 observer/breadcrumb。

## AI 协作强度：高（置信度高）
- `AGENTS.md` 26 KB：依赖方向规则、隐私红线、提交格式、门禁、"测试挂了就改期望是本项目要防的主要失效模式"；`CLAUDE.md` 是 9 字节符号链接（tree mode 120000）指向它。
- `scripts/gate.sh` 一条命令覆盖 `go test ./internal/...`、vet、gofmt、三平台交叉构建、前端 test/typecheck/build、`check-docs`（69 文档）、NSIS 安装器夹具（windows-installer-check.yml 在 windows-2025 上装 NSIS 后跑）。
- `docs/decisions` 28 篇 ADR、`docs/modules` 11 篇执行册；commit 全为 `<area>: <lowercase imperative>`，正文带 Validation 与未验证项（28 条中 11 条含 Validation、7 条提 gate），如 `cf40279`："Verified with 299 frontend unit tests… No browser visual check and no real Wails authorization run"。
- 作者 Jwz-git 26 条 / AwayC 5 条 / stilton 2 条，**零** Co-Authored-By、零 Claude/Copilot/Codex 字样；分支模型 main 稳定 / test 开发，CI 只在 test 上跑——即"AI 执行、人类署名"，痕迹在流程而非署名。

## 判断
代码质量约 8/10（个人/小团队尺度）；"agent 主写 + 人类裁决"的协作模式，且已把该模式写成仓库治理规则。
