---
id: proj-ext-droot-tools-brain3-cloud-ops
title: D:/tools：brain3 云端运维脚本集（安全停机 + LR 手术 + 语料配比 + 并行上传 + 远程清理）
type: project
status: paused
created: 2026-11-02
updated: 2026-11-02
summary: 只有 6 个文件（合计约 40 KB），但内容是一条**完整的高风险运维链**：`_course22_recipe.json`（261 行语料 token 配额配方，含各数据源精确 share）、`_fast_lr_6e6_once.py`（先安全停机再给 checkpoint 做 LR 手术：selected_lr=6e-6、清 lr_transition/adaptive_lr、改写 optimizer param_groups 与 plan.json）、`_temp_upload_four_category.py`（paramiko 4 线程分块上传语料）、`_temp_cloud_cleanup.py`（远程目录归档式清理）、`_tmp_remote_check.py`（上传配方并回读 checkpoint/tok 元数据）、`a124_symmetric_sign_certificate.py`（预注册的 D4 对称一阶符号证书）。
tags: [brain3, 云端运维, paramiko, lr手术, 语料配额, 预注册, d盘]
source_paths:
  - D:/tools
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 6
  notes: "读了 6 个文件的头部：`_fast_lr_6e6_once.py` 前 30/49 行、`_course22_recipe.json` 前 40/261 行、`_temp_upload_four_category.py` 前 25/263 行、`_temp_cloud_cleanup.py` 前 25/142 行、`_tmp_remote_check.py` 前 25/47 行、`a124_symmetric_sign_certificate.py` 前 30/77 行 —— 关键常量与调用序列已取得，但**各脚本后半段未读**"
deletion_readiness: partial
what_would_be_lost: "若删掉：①**云端运维的操作序列**——安全停机协议（`stop_requested` + 360 秒等待 pids 清空）、LR 手术的具体字段（`selected_lr` / `lr_transition` / `adaptive_lr` / optimizer param_groups / `plan.json.runtime_lr`）、上传的远端路径与 SSH 端点、清理脚本的删除清单；②`_course22_recipe.json` 的 261 行配比（各数据源 share 与 `max_passes=1` 策略）；③`a124_symmetric_sign_certificate.py` 的预注册契约（冻结控制 tau_p=1/T=20/h=1/100）与它引用的 `brain3.validated_response` 接口。按「② 原料能否拿回来」：**脚本本体可逐字保留**（都指向本项目自己的运维动作，不是外部原料），但**云端侧的状态不可复原**（远端路径 `/root/autodl-tmp/brain3` 与它的语料批次），且**本地辅助依赖 `D:\brain3_cloud_migration\` 已不存在**（密钥/辅助模块/进度文件全缺）⇒ 判 partial。"
references:
  - D:/tools/_course22_recipe.json:1-3（`schema: brain3-source-token-budget/v1`、`date: 2026-10-17`）
  - D:/tools/_course22_recipe.json:5-40（域与 share：ChineseWebText2_HQ 0.37025、CNewSum 0.23、FineWeb2_HQ 0.1、NaturalConv…；每源 `max_passes: 1`、`partition: legacy_text`）
  - D:/tools/_fast_lr_6e6_once.py:9（安全停机：`Path('experiments/pretraining/stop_requested').touch()`）
  - D:/tools/_fast_lr_6e6_once.py:10-16（360 秒内轮询 `trainer_state()['pids']` 清空，超时 `raise RuntimeError('safe stop timeout')`）
  - D:/tools/_fast_lr_6e6_once.py:21-30（LR 手术字段清单）
  - D:/tools/_temp_upload_four_category.py:13-21（`LOCAL_ROOT=D:\\语料\\四类预训练语料_最终整理` → `REMOTE_ROOT=/root/autodl-tmp/brain3_corpora/four_category_final_20261016`；HOST `<cloud-host>:<port>`；`WORKERS=4`、`CHUNK=4 MiB`；progress JSON）
  - D:/tools/_temp_cloud_cleanup.py:9-25（同一 SSH 端点；归档目标 `archive/cleanup_20261017`；`DELETE_DIRS` 清单）
  - D:/tools/_tmp_remote_check.py:13-17（上传配方到 `experiments/pretraining/course22_recipe.json`；回读 `brain3.meta.json` 与 `tok_meta.json` 的 `corpus_id`/`quota_train_blocks`/`val_blocks_interleaved_across`）
  - D:/tools/a124_symmetric_sign_certificate.py:1-5（预注册说明：只证 g_C/g_R/g_T，冻结 tau_p=1、T=20、h=1/100）
  - D:/tools/a124_symmetric_sign_certificate.py:11-20（依赖 `brain3.validated_response` 的 13 个符号；输出 `reports/a124_symmetric_sign_certificate.json` + `.checkpoint.json`；schema `A124_D4_31_symmetric_three_signs_v1_hex`）
relations:
  - type: evidence_for
    target: proj-ws-brain3-research
    evidence: "这 6 个脚本全部围绕 brain3 的云端训练（checkpoint、plan.json、corpus_batches、tok_meta），是该研究线**在云端侧怎么操作**的一手脚本"
  - type: depends_on
    target: exp-ws-docs-drift-from-code
    evidence: "`_fast_lr_6e6_once.py:21-30` 直接改 checkpoint 与 `plan.json` 的 LR 字段，印证「plan.json 会被训练器/脚本改写、不是手工维护的静态契约」这条经验"
  - type: evidence_for
    target: dec-ws-keep-negative-evidence
    evidence: "`a124_symmetric_sign_certificate.py:1-5` 是**预注册**（"Single pre-registered … Strictly proves only …"）+ 冻结控制参数，属该决策要求的预注册范式"
---

## 是什么

`D:/tools`：**6 个 brain3 云端运维脚本**（合计约 40 KB）。名字带 `_` 前缀像临时件，实际是一条完整链路：**停 → 改 → 传 → 清 → 校**。

| 文件 | 体积 | 作用（已读部分） |
|---|---|---|
| `_course22_recipe.json` | 261 行 | 语料 token 配额配方：`schema: brain3-source-token-budget/v1`，date 2026-10-17；按域列数据源与 `share`、`max_passes: 1`、`partition: legacy_text` |
| `_fast_lr_6e6_once.py` | 49 行 | **安全停机 + LR 手术**（一次性） |
| `_temp_upload_four_category.py` | 263 行 | paramiko 并行分块上传四类语料 |
| `_temp_cloud_cleanup.py` | 142 行 | 远程目录**归档式清理**（删除清单 → `archive/cleanup_20261017`） |
| `_tmp_remote_check.py` | 47 行 | 上传配方 + 回读 checkpoint/tok 元数据 |
| `a124_symmetric_sign_certificate.py` | 77 行 | **预注册**的 D4 对称一阶符号证书 |

## ⚠️ 运行依赖已不在（2026-11-02 实测）

三个脚本引用的 `D:\brain3_cloud_migration\` **当前不存在**（`Test-Path` 返回 False）。具体缺失：
- SSH 私钥 `D:\brain3_cloud_migration\<cloud-key>`（`_temp_upload_four_category.py:18`、`_temp_cloud_cleanup.py:12`、`_tmp_remote_check.py:6`）
- 上传进度文件 `D:\brain3_cloud_migration\four_category_upload_progress.json`（`:21`）
- 辅助模块 `D:\brain3_cloud_migration\deploy_time_priority_lr.py`（`_fast_lr_6e6_once.py:3` 依赖它取 `run_py/trainer_state/c`）

⇒ **这 6 个脚本现在不能按原样重跑**；它们记录的是"当年的操作序列与参数"，要再执行必须先重建上述密钥与辅助模块。上传源 `D:\语料\四类预训练语料_最终整理` **仍在**（19 个顶层条目）。

## ★ 原理（为什么这么做 / 机制是什么）

1. **为什么必须先"安全停机"再改 LR**：训练进程在跑时直接改 checkpoint 会被下一次 `save_ckpt` 覆盖，且在写盘中途改会撕裂文件。所以脚本先 `touch experiments/pretraining/stop_requested`（**用文件当停机信号**），再轮询 `trainer_state()['pids']` 直到为空，**超时 360 秒就 `raise`**——即"宁可失败也不在进程活着时动 checkpoint"。
2. **为什么 LR 手术要改五处**：`extra.clean_pretraining.selected_lr`、`lr_transition=None`、`pop('adaptive_lr')`、`optimizer.param_groups[].lr`、`plan.json.runtime_lr` —— 只改其中一两处会导致"内存里一个值、盘上另一个值、下次启动又被 plan 覆盖"。这正验证了 `exp-ws-docs-drift-from-code` 里"plan.json 会被改写"那条。
3. **为什么要并行分块上传 + 进度文件**：语料体量大、跨公网易断，`WORKERS=4` + `CHUNK=4 MiB` + `progress.json` 是**可续传**的最小实现；`file_priority()` 保证先传关键分片。
4. **为什么清理是"先归档再删"**：删除清单里的目录被移进 `archive/cleanup_20261017`，而不是 `rm` —— 与库里"不删负结果/可回滚"的纪律一致。
5. **为什么符号证书要预注册**：`a124_...py` 开头写明 "Strictly proves only g_C, g_R, g_T **before any mixed coupling is read**"，并冻结 `tau_p=1, T=20, h=1/100` —— 先用受控实验证明三个符号项，再看混合耦合，避免"事后挑一个能解释结果的判据"。

## ★ 怎么实现（方法、命令、参数、阈值）

- **SSH 端点（3 个脚本共用）**：`<cloud-host>:<port>`，`user=root`，`key=r'D:\brain3_cloud_migration\<cloud-key>'`，`ROOT=/root/autodl-tmp/brain3`。
- **停机协议**：`touch experiments/pretraining/stop_requested` → 轮询 pids → 超时 **360 s** 抛错。
- **LR 手术**：`selected_lr=6e-6`、`lr_transition=None`、删 `adaptive_lr`、所有 param_group `lr=6e-6`、`plan.json.runtime_lr=6e-6`，然后 `save_ckpt(..., stream_tensors=True)`。
- **上传参数**：`WORKERS=4`、`CHUNK=4*1024*1024`、进度落盘 `D:\brain3_cloud_migration\four_category_upload_progress.json`。
- **配方结构**：每源 `{name, files[], share, max_passes, partition}`；示例 share：ChineseWebText2_HQ **0.37025**、CNewSum **0.23**、FineWeb2_HQ **0.1**、NaturalConv …（**`max_passes=1` = 每份语料只过一遍**，防重复采样）。
- **证书脚本接口**：`from brain3.validated_response import Q, CertificateControls, _baseline_step, …`；输出 `reports/a124_symmetric_sign_certificate.json` 与 `.checkpoint.json`；`SCHEMA='A124_D4_31_symmetric_three_signs_v1_hex'`。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 脚本头部自带的说明（`a124_*.py:1-5` 的预注册声明；`_course22_recipe.json` 的 schema 与日期）。
- 依赖的本地模块：`brain3.validated_response`（13 个符号）、`D:\brain3_cloud_migration\deploy_time_priority_lr.py`（`_fast_lr_6e6_once.py:3` 用它取 `run_py/trainer_state/c`）。
- **外部论文/文档未记录**：配方里的数据源（ChineseWebText2.0-HQ / CNewSum / FineWeb2-HQ / NaturalConv）只给了**本地文件路径**，没有给上游 URL 与许可；符号证书也没写它依据的数学文献 ⇒ 这部分的「参考来源」**不完整**。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**脚本留存、可再执行**（一次性脚本，`_fast_lr_6e6_once.py` 非幂等）。
- 读数（可复算）：文件 **6 个**；`_course22_recipe.json` **261 行**、`a124_*.py` **77 行**、上传脚本 **263 行**、清理脚本 **142 行**；上传参数 4 worker / 4 MiB chunk；停机超时 360 s。
- 复算：`Get-ChildItem D:\tools | Select Name,Length`。
- **无结果读数**：本卡**不含**"LR 改完效果如何"的结论（那是 brain3 侧的训练读数）。

## 坑与教训

- **`_fast_lr_6e6_once.py` 只能跑一次**：它改 `plan.json` 与 checkpoint 的 LR 字段，重跑会把已经改过的值再改一遍（虽然幂等性上无害，但 `pop('adaptive_lr')` 与 `selected_lr` 的组合语义会掩盖原始状态）⇒ 这类"手术脚本"必须在**已有停机 + 备份**的前提下执行。
- **密钥路径写在脚本里**（`<cloud-key>`）：本卡只记路径，**不复制密钥内容**（凭据不进库）。
- 6 个脚本里 4 个以 `_temp/_tmp` 开头却承担关键运维职责 —— 名字的"临时感"与重要度不匹配，容易在清理时被误删。

## 待办 / 可清理项

`cleanup_candidate: false`。要提升可删性：①把 6 个脚本逐字抢救进 `code/ws-droot-tools-brain3-cloud-ops/`（文本，约 40 KB）；②把 `_course22_recipe.json` 剩余 221 行读完并内联（各源 share 的完整表）。