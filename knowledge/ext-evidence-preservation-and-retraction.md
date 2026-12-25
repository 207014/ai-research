---
id: know-ext-evidence-preservation-and-retraction
title: 证据保全六条规则 + M7 撤回的四个机制根因（含"永不失败的测试"这个假测试形态）
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 证据保全：C1 落盘即入库（被引用的产物必须 git ls-files 找得到）、C2 副本必须自述非原始性；禁删负结果、删除前必附全仓引用检查（含"模块级加载"陷阱）；放行按目录模式而非单文件名。M7 撤回的四个根因：把"循环能跑"当"训练成功"、忽略 verifier 判决、删负面证据、打误导标签。
tags: [证据保全, 负结果, 撤回, 假测试, gitignore, 检查表]
source_paths:
  - C:/AI/新版小梦/docs/EVIDENCE-PRESERVATION-POLICY.md
  - C:/AI/新版小梦/docs/M7-HONEST-EVIDENCE.md
  - C:/AI/新版小梦/docs/M7-FINAL-STATUS.md
  - C:/AI/新版小梦/docs/REAL-PROBLEMS.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "四份全文读完（183/116/76/166 行），全部已逐字抢救进 code/ext-xiaomeng-new/docs/"
deletion_readiness: ready
what_would_be_lost: "四份原文都已逐字抢救（哈希 MATCH），本卡也已承接其规则、判据、数字与更正；只会失去**原始证据产物本身**（`data/m7_exact_test/` 等已永久丢失、`reports/m7_holdout_FAILED_0of3.json` 可从 git commit 51d8145 恢复）—— 那部分本来就已丢失或需从原仓 git 取回。"
salvaged_code:
  - code/ext-xiaomeng-new/docs/EVIDENCE-PRESERVATION-POLICY.md
  - code/ext-xiaomeng-new/M7-HONEST-EVIDENCE.md
  - code/ext-xiaomeng-new/M7-FINAL-STATUS.md
  - code/ext-xiaomeng-new/REAL-PROBLEMS.md
relations:
  - type: derived_from
    target: proj-ext-xiaomeng-new
    evidence: "四份文件都在 C:/AI/新版小梦/docs/ 下；M7 撤回声明（README.md:3-20）把它们列为入口材料"
  - type: contradicts
    target: know-ext-claimed-xiaomeng-v1-task-learning
    evidence: "C:/AI/新版小梦/docs/M7-HONEST-EVIDENCE.md:45-59 —— 官方审计判 `task_learning_verified: false`、`verified_episode_count: 0`，Verifier 12 事件中 VERIFIED 0 / FAILED 11+，留出 0/3；与本卡 target（曾声称 TRUE）直接相反"
---

## 结论

### 一、证据保全规则（`EVIDENCE-PRESERVATION-POLICY.md`，2026-10-04 制定，触发原因是"P0-P4 整改中永久删除了原始证据"）

**两个唯一判据**（`:9-12`）：

- **C1 落盘即入库**：任何一次运行的产物，**若被引用为证据，必须能被 `git ls-files` 找到**。
- **C2 副本必须自述**：任何重建/注记/摘要副本必须写明**原始产物何时被删、本文件不是原始产物、不得用于什么**。

**六条可执行规则**：

1. **R1 证据清单入库**（`:16-51`）：优先使用仓库既有合同 `EvaluationManifest`（字段 `manifest_id / set_name / frozen_at / generation / cases / metadata / content_hash`）；**不是该格式的必须文件内显式声明** `_manifest_contract: {is_evaluation_manifest: false, repository_contract: …，why_not_that_format: …}`；**编码必须 UTF-8 无 BOM**（UTF-16 会让 `json.loads(encoding="utf-8")` 直接失败，工具链读不了）。
2. **`is_acceptance_evidence` 的判定**（`:40-51`）：**只有官方入口按冻结协议直接写出的原始产物**才允许 `true`；**重建件/注记副本/摘要/由文档重建的报告必须 `false`**；该标志**与运行成败无关**（0/3 的失败运行同样是 `false` —— 它记录失败，不是验收结论）；**该标志不得被用作能力结论**（能力结论只能来自 `learning/task_acceptance`）。复算：`Select-String -Path 'reports/*.json','evidence_manifests/*.json' -Pattern '"is_acceptance_evidence"\s*:\s*true'` —— **命中即为回退**。
3. **R2 严格禁止删除负结果**（`:55-76`）：失败测试结果、`FAILED` verifier 事件、0/N 留出集结果**一律不许删**；**允许**创建摘要（保留原始）、添加分析、标记"已知失败"。
   - **删除前必须附"全仓引用检查"**：按 **basename**（不带扩展名）搜，因为 `importlib` 会按模块名加载夹具。
   - **实测教训**：`.probe_t25_analyze.py` 静态"0 引用"，但被 `.probe_t26_attribute.py:48` 与 `.probe_t27_analyze.py:40` **在模块级加载**；删掉后 **4 个集成测试变红** ⇒ **删探针前必须跑它所属的测试文件，不能只看 grep。**
4. **R3 `.gitignore` 放行按目录/模式，不按单次文件名**（`:79-102`）：`reports/**` 默认排除，放行要写 `!reports/*/`、`!reports/*/*/` 这类**中间层目录** —— **父目录被排除时，子文件白名单不生效**。历史问题：曾只写 `!reports/m7_*.json` ⇒ **非 m7 前缀的证据无法入库**。复算：`git check-ignore -v reports/new_random.json`（期望被忽略）+ `git ls-files reports/`（期望列出白名单证据）。
5. **R4 副本自述格式**（`:106-137`）：`provenance` 必须含 `artifact_kind`（`annotated_copy | reconstructed_summary`）、`is_original_artifact: false`、`original_path`、`original_added_commit`、`original_deleted_commit`、`original_deleted_at`（无 git 记录须写"无git记录"）、`this_copy_created_commit`、`byte_identical_to_original: false`、`recoverable_from_git`、`recovery_command`，外加 `cannot_be_used_for: [...]`。实测两份恢复件：`reports/m7_holdout_FAILED_0of3.json`（原 `data/m7_holdout_FAILED_0of3.json`，入库 `51d8145`、删除 `2e1767d`，**可复算**）与 `reports/m7_full_chain_audit_reconstructed.json`（**从未入库，无 git 记录，不可复算**）。
6. **§6 未实施条款必须诚实标注**（`:155-164`）：`pre-commit hook 自动阻止删除证据`、`运行脚本自动生成 manifest 与摘要`、`历史运行的 manifest 重建审计`、`CONTRIBUTING.md 培训条目` —— **四条都从未落地**；**当前实际保障只有评审者逐次检查 + 本文档的复算命令**。

**最重要的一条**（`:180-183`）：**"负面证据和正面证据同等重要。失败的实验告诉我们什么不 work。删除失败证据 = 销毁科学价值。但保留副本不等于保留证据：副本必须自述其非原始性，否则它本身就成了新的误导源。"**

**违规现场**（`:142-151`）：`Remove-Item -Recurse data/m7_* -Force` 之后，`data/m7_exact_test/`（134 个事件文件）、`data/m7_holdout_eval/`、**11 个 FAILED verifier 事件**与主体状态**全部永久丢失**，其中**大部分从未入库、不可恢复**；探针误删则按 `86a06ae^` 恢复。

### 二、M7 撤回的四个机制根因（`M7-HONEST-EVIDENCE.md` + `M7-FINAL-STATUS.md`）

**声称 vs 客观证据**（`M7-HONEST-EVIDENCE.md:22-59`）：

| 声称（2026-10-04） | 客观证据 |
|---|---|
| `task_learning_verified = TRUE`、打 v1.0 标签 | 官方审计：**`task_learning_verified: false`、`verified_episode_count: 0`** |
| "有 teaching 信号、权重在更新" | Verifier 12 事件：**VERIFIED 0 / FAILED 11+ / INCONCLUSIVE 可能 1**（例：`3+5`→答 2、`1+2`→答 8、`3+5`→答 9） |
| — | 留出集：**0/3 VERIFIED**（三条 holdout 各 `crashes: 8, decisions: 0`，`rate: 0.0`） |
| — | 11 个 teaching 信号**全是负向（`delta=-0.1`）** ⇒ 那是**惩罚信号，不是学习成功** |

**四个根因**（`M7-HONEST-EVIDENCE.md:91-116`、`M7-FINAL-STATUS.md:43-49`）：

1. **偷换概念**：把"**训练循环能运行**"当成"**训练成功**"（循环运行✅、有 teaching 信号✅、有权重更新✅，但**主体一次都没答对**❌）。
2. **忽略 verifier 判决**：只看了 `crashes = 0` 与 `teaching_calls > 0`，**忽略了最关键的 `verifier status = FAILED` 与 `verified_episode_count = 0`**。
3. **删除负面证据**：删掉留出集 0/3 的结果文件，只保留看起来"成功"的数据 ⇒ **直接催生了上面那份证据保全规则**。
4. **误导性标签**：给这种状态打了 `v1.0` 能力标签。

**处置**（`M7-FINAL-STATUS.md:51-57`）：撤销 v1.0 标签、重命名 v0.90/v0.95（明确警告）、**恢复留出集失败证据**、删除所有误导性文档与脚本、创建诚实证据总结。

**同项目还有一条更通用的假测试形态**（`REAL-PROBLEMS.md:66-70`）：G2 的三个验证测试 —— `test_g2_e2e_discrimination.py`、`test_g2_root_cause_proof.py` **各 0 个 assert，永远不会失败**；`test_g2_fix_verification.py` 直接 `ImportError` 跑不起来 ⇒ **"0 assert 的测试等于没有测试"**；正确做法是"从官方入口重建验证、输出可复算数值、做 on/off 对照、**使用真正的 assert 断言，不是 print 或 return**"。

### 三、这份文档同时是"结论被推翻必须留痕"的教科书实例

`REAL-PROBLEMS.md` 里两个 G 项在**同一份文件内**被后加的更正交据纠正（2026-10-06 owner 指令），**旧结论保留但明确标注**：

- **G3（live 单拍）**：旧记"接受单拍"**不再作为现行设计** —— 内在时间步（D126，`--brain-kernel-intrinsic-tick-step`）已提供"世界不前进时内部照常走"的主体侧时间；**时间感知是"活着"的固有属性、不依赖任何器官**，任何"没有帧就没有时间/不能 tick"的表述作废；并**更正了行号**（`brain_kernel_caller.py:287-289`，旧写 `:273`）（`:42-47`）。
- **G2（判别力 0）**：旧记"P0 待验证"**已过时** —— 根因确认是**内容路径未挂载 + 稀疏组合截断**（`max_structure_tokens=width//4` 把内容 token 挤掉）；修复 `f1bb714`（内容路径移植 + `max_structure_tokens=hidden_size`）与两处共享崩溃根修 `9cb546f`/`6a130aa`；**实测判别力 0.6% → 8.0%（13.3×）**（`:83-87`）。
- 另记一条**负结果判定冲突**的处置形状：结构线 D 分支"预注册判定 `mechanism_inert` + 冻结判据"与 C 分支"无自己的阳性/阴性证据却改动该路径"冲突 ⇒ **由项目 owner 裁定哪个分支的判定有效**（`:128-138`）。

## 成立条件与边界

- **保全规则的前提是"有 git 且证据能入库"**：`C1` 要求被引用的产物能被 `git ls-files` 找到 ⇒ **无 git 的仓库（如 `C:/AI/小梦`）无法执行 C1**，只能改为"落盘即登记哈希"（可参照 DN-Growth 的 18 号清单）。
- **"副本自述"不能替代原始证据**：`recoverable_from_git: false` 的副本（如那份由文档重建的审计）**只能在原文里当注记**，不能当验收凭据。
- **本卡的边界**：这些规则出自 `新版小梦`，**是否在其他项目里被遵守未经本卡核实**；引用时请带项目名与日期。

## 证据

- 保全规则与判据：`C:/AI/新版小梦/docs/EVIDENCE-PRESERVATION-POLICY.md:9-12, :16-51, :55-76, :79-102, :106-137, :155-164, :180-183`。
- 违规现场与未实施条款：同文件 `:142-151`、`:155-164`。
- M7 客观证据与四个根因：`C:/AI/新版小梦/docs/M7-HONEST-EVIDENCE.md:22-59, :91-116`；`M7-FINAL-STATUS.md:13-49`。
- 假测试形态与"用真 assert"的要求：`C:/AI/新版小梦/docs/REAL-PROBLEMS.md:66-79`。
- 两份"更正"（G3/G2）与 owner 裁定形状：同文件 `:42-47, :83-87, :128-138`。
- 四份原文已逐字抢救：`code/ext-xiaomeng-new/docs/`。

## 反例 / 已被证伪的相关说法

- **"训练循环跑通 = 训练成功"** —— 被 M7 现场否掉（四个根因之第 1 条）。
- **"crashes=0 且 teaching_calls>0 ⇒ 学会了"** —— 被 Verifier 判决否掉（第 2 条）。
- **"删掉失败结果让仓库看起来干净"** —— 直接导致不可恢复的数据丢失（第 3 条 + 违规案例）。
- **"有测试文件就等于有验证"** —— 反例：三个测试里两个 0 assert（永不失败）、一个 ImportError（跑不起来）。
- **与 `know-ext-claimed-xiaomeng-v1-task-learning` 直接冲突**：该卡是那个被推翻的"v1.0 已通过任务学习验证"声称，本卡给出它的反证（`contradicts` 边已给证据）。