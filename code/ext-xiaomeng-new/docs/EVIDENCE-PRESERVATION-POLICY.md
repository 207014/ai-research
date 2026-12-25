# 证据保全规则（可执行版）

**制定日期**：2026-10-04
**触发原因**：P0-P4 整改中永久删除了原始证据（见文末违规案例）
**本文性质**：规则 + 逐条可复算命令。凡不能落到命令的条款，一律标注"未实施"。

---

## 0. 两个判据（唯一入口）

**C1 落盘即入库**：任何一次运行的产物，若被引用为证据，必须能被 `git ls-files` 找到。
**C2 副本必须自述**：任何重建/注记/摘要副本必须写明原始产物何时被删、本文件不是原始产物、不得用于什么。

---

## 1. R1 证据清单入库（对应 C1）

**路径**：`evidence_manifests/` 或 `reports/`

**格式**：优先使用仓库既有合同
`src/xiaomeng/evaluation/manifests.py::EvaluationManifest`
（字段：manifest_id / set_name / frozen_at / generation / cases / metadata / content_hash）。
若某文件**不是** EvaluationManifest（例如运行报告副本），必须在文件内显式写：

```json
"_manifest_contract": {
  "is_evaluation_manifest": false,
  "repository_contract": "src/xiaomeng/evaluation/manifests.py::EvaluationManifest",
  "why_not_that_format": "<具体原因>"
}
```

**编码必须是 UTF-8 无 BOM**。UTF-16 会让 `json.loads(encoding="utf-8")` 直接失败，工具链无法读取。

**复算**：
```powershell
python -c "import json,io; json.load(io.open('<file>', encoding='utf-8'))"
```

### is_acceptance_evidence 的判定规则（修正旧文档的错误示例）

* 只有**官方入口按冻结协议直接写出**的原始产物，才允许 `is_acceptance_evidence: true`。
* **重建件 / 注记副本 / 摘要 / 由文档重建的报告**：必须 `false`。
* 该标志**与运行成败无关**：0/3 的失败运行同样是 false（它记录失败，不是验收结论）。
* 该标志**不得被用作能力结论**；能力结论只能来自 `learning/task_acceptance`。

**复算**：
```powershell
Select-String -Path 'reports/*.json','evidence_manifests/*.json' -Pattern '"is_acceptance_evidence"\s*:\s*true'
```
（命中即为回退，需逐条说明为何它是原始官方产物。）

---

## 2. R2 禁止删除负结果（对应 C1）

**严格禁止**删除失败/负面证据：失败测试结果、FAILED verifier 事件、0/N 留出集结果。

**允许**：创建摘要（保留原始）、添加分析、标记"已知失败"。

### 删除前必须附"全仓引用检查"

任何删除操作，交付里必须附：

```powershell
# 1) 字面名（不带扩展名，否则会漏掉 importlib 按模块名加载的夹具）
Select-String -Path (Get-ChildItem -Recurse -File -Include *.py,*.md,*.json,*.sh | %% FullName) -Pattern '<basename>'
# 2) 区分活跃引用与归档引用
#    活跃 = 命中路径不含 /docs/，且不是文件自身
```

**教训（2026-10-04 实测）**：
``.probe_t25_analyze.py`` 静态"0 引用"，但被 `.probe_t26_attribute.py:48` 与
`.probe_t27_analyze.py:40` 在**模块级**加载，删除后 4 个集成测试变红。
删探针前必须跑它所属的测试文件，不能只看 grep。

---

## 3. R3 .gitignore 放行规则（对应 C1，覆盖真实落盘路径）

`reports/**` 默认排除。放行按**目录/模式**，不按单次文件名：

```gitignore
reports/**
# 证据保全：关键证据允许入库
!reports/*_FAILED_*.json
!reports/*_reconstructed.json
!reports/*_evidence.json
# 父目录被排除时子文件白名单不生效，必须先放行中间层目录
!reports/*/
!reports/*/*/
!reports/**/*.sh
!reports/**/*.md
```

**复算**（新报告必须被忽略；白名单文件必须被跟踪）：
```powershell
git check-ignore -v reports/new_random.json      # 期望：命中 reports/**，即被忽略
git ls-files reports/                            # 期望：列出白名单内的证据文件
```

**历史问题**：曾只写 `!reports/m7_*.json`，导致非 m7 前缀的证据无法入库。

---

## 4. R4 副本自述格式（对应 C2）

重建/注记副本必须含：

```json
"provenance": {
  "artifact_kind": "annotated_copy | reconstructed_summary",
  "is_original_artifact": false,
  "original_path": "<原始路径，若从未入库则说明>",
  "original_added_commit": "<sha 或 null>",
  "original_deleted_commit": "<sha 或 null>",
  "original_deleted_at": "<时间，若无 git 记录须写明'无git记录'>",
  "this_copy_created_commit": "<sha>",
  "byte_identical_to_original": false,
  "recoverable_from_git": true,
  "recovery_command": "<可直接执行的命令，或 null>"
},
"cannot_be_used_for": ["<具体禁止用途>"]
```

**复算**（恢复件必须能被复算或明确标注不可复算）：
```powershell
git show <original_added_commit>:<original_path>   # recoverable_from_git=true 时
```

### 当前两份恢复件的实测取证

| 文件 | 原始路径 | 原始入库 | 原始删除 | 可复算 |
|---|---|---|---|---|
| reports/m7_holdout_FAILED_0of3.json | data/m7_holdout_FAILED_0of3.json | 51d8145 (2026-10-04 16:27:42) | 2e1767d (2026-10-04 16:31:10) | 是 |
| reports/m7_full_chain_audit_reconstructed.json | 从未入库 | 无 | 无 git 记录 | 否 |

---

## 5. 违规案例（历史，勿重犯）

**案例1：P0-P4 整改中的删除**

```powershell
Remove-Item -Recurse data/m7_* -Force
```

**后果**：`data/m7_exact_test/`（134 事件）、`data/m7_holdout_eval/`、11 个 FAILED verifier 事件、主体状态全部永久丢失；其中大部分**从未入库，不可恢复**。

**案例2：探针脚本误删（2026-10-04，已修复）**
删除"看似无用"的 4 个探针，打红 4 个集成测试；已按 `86a06ae^` 恢复。见 §2 教训。

---

## 6. 未实施条款（诚实标注）

以下条款曾写在本文件中但**从未落地**，现明确标注为未实施，不构成承诺：

* ❌ pre-commit hook 自动阻止删除证据
* ❌ 运行脚本自动生成 manifest 与摘要
* ❌ 历史运行的 manifest 重建审计
* ❌ CONTRIBUTING.md 培训条目

**当前实际保障**：只有评审者逐次检查 + 本文档的复算命令。

---

## 7. 提交前检查清单（可复算）

- [ ] 删除过 data/ 或 reports/ 文件？→ 附"全仓引用检查"输出
- [ ] 新增证据文件？→ `git ls-files` 能列出
- [ ] 是重建/注记副本？→ 有 `provenance` + `cannot_be_used_for` + `is_acceptance_evidence: false`
- [ ] 文件是 UTF-8？→ `json.load(encoding='utf-8')` 通过
- [ ] 引用了别的文件/脚本？→ 引用前已 `ls`/`Test-Path` 确认存在

---

**最重要的一条**：

## 负面证据和正面证据同等重要

失败的实验告诉我们什么不 work。删除失败证据 = 销毁科学价值。
但**保留副本不等于保留证据**：副本必须自述其非原始性，否则它本身就成了新的误导源。
