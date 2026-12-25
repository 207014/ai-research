# CNO Runtime

`D:\嵌合` 是一个全新的独立项目，目标是验证"计算基底上的原生生物候选"，不依赖 `D:\智能涌现` 的 M6 世界。

当前阶段：**B0 已实现并通过验证**（B0b 18/18、B0d 24/24，3 个 seed，全部落在 `manifests/b0_receipt.json`）。

B0 只验证两件事：

1. 进程被强制终止后，主体可以从自己的持久状态恢复；
2. 最近状态被破坏后，主体能自己检测、回滚到最近的有效状态，并继续运行。

当前阶段明确不做：

- M6 物质世界；
- 二维地图；
- GPU；
- 遗传突变；
- 人类评分；
- 多主体生态；
- 连续思维或 通用智能 宣称。

先证明"自维持"这个最低门槛，再增加复制、工具、迁移和进化。

详细执行文档见：[docs/B0方案书.md](docs/B0方案书.md)。

## 实现结构

```text
cno_runtime/
├─ protocol.py    固定 JSON/状态/事件格式、canonical JSON、SHA256、退出码、异常
├─ checkpoint.py  3 slot 轮换、meta 九条校验、临时目录 + 原子替换、主体事件日志
├─ organism.py    主体：扫描恢复、静默重放、先输出后提交、fail-closed
└─ runner.py      测试器：init/run/kill/corrupt/extend/resume/verify/protocol-check/run-suite/verify-suite
tests/
├─ test_checkpoint.py     protocol + checkpoint 单元级（含 F1–F8 构造）
├─ test_recovery.py       进程级恢复：强杀、幂等重启、crash 窗口、fail-closed、输入损坏
└─ test_fault_injection.py 进程级 F1–F8，逐故障独立运行
manifests/
├─ b0_manifest.json  冻结的实验协议（kill 位置、故障集合、seed/重复次数）
└─ b0_receipt.json   B0 汇总 receipt（由原始文件重算，不由主体自报）
```

每个实验 run 目录布局：

```text
work/runs/<suite>/seed<seed>/<run>/
├─ input.jsonl            宿主写入的输入（只追加）
├─ events.jsonl           完整事件表（宿主侧，用于 extend）
├─ output.jsonl           主体写的输出，按 seq 去重
├─ organism_events.jsonl  主体自己的事件日志（START/CHECKPOINT_COMMITTED/CHECKPOINT_REJECTED/ROLLBACK/STOP）
├─ final_state.json       主体正常停止时写出的最终状态（canonical bytes）
├─ checkpoints/slot_00X/  3 个轮换 slot
├─ run_meta.json          测试器记录：seed、事件数、故障、各次退出码
├─ receipt.json           §13 规定的 14 字段 receipt
└─ verify_detail.json     逐项判据明细（额外诊断，不进入 receipt）
```

## 验证命令

```powershell
cd D:\嵌合
python -m pytest -q
python -m cno_runtime.runner protocol-check
python -m cno_runtime.runner run-suite --suite b0b --seeds 0 1 2
python -m cno_runtime.runner run-suite --suite b0d --seeds 0 1 2
python -m cno_runtime.runner verify-suite --suite b0
```

最近一次结果：

```text
pytest: 60 passed
B0b: 18/18 PASS   (kill_after_seq = 1,2,5,11,17,29 × seed 0,1,2)
B0d: 24/24 PASS   (payload,meta_hash,truncate,delete_meta,delete_payload,identity,event_seq,delete_all × seed 0,1,2)
duplicate_output: 0
missing_output: 0
no_valid_checkpoint_fail_closed: PASS
gate::distinct_seeds: PASS
gate::process_kill_runs: PASS
gate::all_kill_positions_covered: PASS
B0: PASS
```

18 个强杀 run 全部命中"output 已 fsync、state/checkpoint 未提交"窗口（每个 run 的
`organism_events.jsonl` 都有一条 `REPLAY events=1`），即 exactly-once 是被真正验证的，
不是杀在提交之后碰巧通过。

## 实现约定（供审计）

- 输出先 fsync 再更新状态再写 checkpoint；恢复时对 `output` 已有 seq 的事件只做状态重放，不重复输出。
- 启动不读"最新文件名"，只按内容校验全部 slot；坏 slot 必须写出 `CHECKPOINT_REJECTED` 并带具体 reason。
- 有效 slot 之间的 `event_seq` 必须严格递增，用来识别"旧状态贴上更大代数"的一致篡改。
- 覆盖最旧 slot 时先写 `.slot.tmp`、双 fsync、重读验证，再把旧目录原子挪为 `.slot.old`、换入新目录、最后删除旧目录。
- 新主体诞生必须由宿主 `init` 写下的 `genesis_intent.json` 授权；否则缺 slot 一律退出 41，不伪造默认状态。
- 状态里 `generation` 固定为 0（为后续复制预留），提交代数记录在 slot 的 `meta.generation`。
- `CNO_STEP_DELAY_MS` / `CNO_KILL_WINDOW=after_output` 是唯一为故障注入存在的挂钩：只在事件之间停一下，默认 0，不改变状态语义。

方案书未写死、由实现确定的细节（observations 语义、42 的边界、run 目录结构、锚定窗口、稳健性取舍）全部记在 [docs/实现注记.md](docs/实现注记.md)。
