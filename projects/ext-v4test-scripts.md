---
id: proj-ext-v4test-scripts
title: C:\v4test_scripts——GPT-SoVITS V4 零样本推理的 9 个验收/调试脚本（59.6 KB）
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: '9 文件 / 59,604 B：GPT-SoVITS V4 零样本推理的测试脚本（run_acceptance_suite、run_v4_server.bat、verify_weights、infer_v4_standalone 等）。依赖的 C:\AI\DeepSeek harness\09_临时\v4test 已不在盘上。9 文件已全量入 code/ext-v4test-scripts。'
tags: [GPT-SoVITS, TTS, 零样本, 推理, 验收, 语音克隆]
source_paths:
  - C:/v4test_scripts
  - C:/v4test_scripts/run_v4_server.bat
  - C:/v4test_scripts/run_green_gate.bat
  - C:/v4test_scripts/run_acceptance_suite.py
  - C:/v4test_scripts/infer_v4_standalone.py
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 6
  notes: "读全部 9 个文件的头部（run_acceptance_suite 前 20 + 尾 20 行、install_all_deps 前 20、verify_weights/infer/fix 前 18、v2_ecapa 前 18、green_gate 前 18、两个 bat 全文），读文件名/字节；读 run_v4_server.bat 的整套 api.py 参数。**未读** 5 个 py 的中后段全部逻辑（只读头部），未跑。"
deletion_readiness: partial
what_would_be_lost: "9 文件 / 59,604 B 已全部逐字入 code/ext-v4test-scripts（无需原目录也能读代码）。原目录若删，只失去原件的物理副本/mtime；**已失去**（不在盘上）的上游依赖：C:\\AI\\DeepSeek harness\\09_临时\\v4test（pretrained 的 s2Gv4.pth / s1v3.ckpt / vocoder.pth、src/api.py）与 09_临时\\finetune（TA_SHIM、ref_audio_xier_long.wav、data、samples）——这些是更早的目录，本轮 Test-Path=False。因此本目录的脚本不能直接重跑。"
material_only: false
reproduce: |
  1) 全量 9 文件在 code/ext-v4test-scripts/（59,604 B）。原路径 C:\v4test_scripts 已存在但依赖的 C:\AI\DeepSeek harness\09_临时\v4test 与 \finetune 本轮 Test-Path=False ⇒ 无法重跑。
  2) 原设计流程（脚本所写）：
     - 依赖：`python C:\v4test_scripts\install_all_deps.py` → pip 装 ffmpeg-python、x-transformers、rotary-embedding-torch、torchmetrics==1.5.0、einx、loguru、frozendict、torch-einops-utils、win32-setctime。
     - 服务：`run_v4_server.bat` → cd `...\09_临时\v4test\src`，PYTHONPATH 加 `...\finetune\scripts\ta_shim`，`python api.py -s ...\v4test\pretrained\s2Gv4.pth -g ...\s1v3.ckpt -dr ...\finetune\weights\ref_audio_xier_long.wav -dt "太阳从东方升起，照耀着这片大地。" -dl zh -d cpu -p 9880 -a 127.0.0.1 -fp`。
     - 验收入口：`run_green_gate.bat` → `python run_acceptance_suite.py`；判据例：`check("V2 best ECAPA > 0.65", max(v2_sims) > 0.65)`；V4 权重大小门槛 `s2Gv4.pth >= 700 MB`、`vocoder.pth >= 50 MB`、`s1v3.ckpt >= 140 MB`；最后 `passed=…, failed=…`、全过打印 `ALL TESTS PASSED - Green Gate Clear`。
  3) 单点：`verify_weights.py` 查三个权重；`infer_v4_standalone.py` / `fix_and_run_v4.py` 用 `pretrained/{s2Gv4.pth,vocoder.pth,s1v3.ckpt}` + ref_audio 直接推理；`v2_ecapa_and_freq.py` 对 V2 样本做 ECAPA 相似度与频率分析。
cleanup_candidate: true
cleanup_reason: "9 个脚本全量已入 code/ext-v4test-scripts（59,604 B）；原目录是一组孤立的 GPT-SoVITS v4 验收脚本，它依赖的 v4test/finetune 目录早在盘上不存在（Test-Path False）→ 删除原目录不损失代码。"
references:
  - "C:/v4test_scripts/run_v4_server.bat（api.py -s/-g/-dr/-dt/-dl/-d cpu/-p 9880/-a 127.0.0.1/-fp）"
  - "C:/v4test_scripts/run_green_gate.bat（PYTHONPATH=ta_shim + run_acceptance_suite.py）"
  - "C:/v4test_scripts/run_acceptance_suite.py（check 9. V4 权重门槛 700/50/140 MB；ECAPA > 0.65）"
  - "C:/v4test_scripts/install_all_deps.py（依赖清单）"
salvaged_code:
  - code/ext-v4test-scripts/fix_and_run_v4.py
  - code/ext-v4test-scripts/green_gate_final.py
  - code/ext-v4test-scripts/infer_v4_standalone.py
  - code/ext-v4test-scripts/install_all_deps.py
  - code/ext-v4test-scripts/run_acceptance_suite.py
  - code/ext-v4test-scripts/run_green_gate.bat
  - code/ext-v4test-scripts/run_v4_server.bat
  - code/ext-v4test-scripts/v2_ecapa_and_freq.py
  - code/ext-v4test-scripts/verify_weights.py

---

## 是什么

`C:\v4test_scripts` 是 **GPT-SoVITS V4 零样本推理**的一小组验收/调试脚本：**9 文件 / 59,604 B**（无子目录）。

| 文件 | 字节 | 作用（读到的头） |
|---|---:|---|
| `fix_and_run_v4.py` | 19,143 | V4 零样本推理修正版（写 4 个测试 WAV） |
| `green_gate_final.py` | 7,885 | green-gate 验收（ta_shim 修复、V4 权重验证、V2 基线） |
| `infer_v4_standalone.py` | 10,173 | V4 零样本直推（不依赖 api.py） |
| `install_all_deps.py` | 1,603 | 安装 GPT-SoVITS V4 推理依赖 |
| `run_acceptance_suite.py` | 8,706 | `GPT-SoVITS green-gate acceptance test suite` |
| `run_green_gate.bat` | 414 | 设 PYTHONPATH=ta_shim → 跑 suite |
| `run_v4_server.bat` | 672 | 起 `api.py` 服务（cpu，端口 9880） |
| `v2_ecapa_and_freq.py` | 5,962 | V2 的 ECAPA 相似度 + 频率分析 |
| `verify_weights.py` | 5,046 | 验证 V4 权重（s2Gv4.pth / vocoder.pth / s1v3.ckpt）是否存在且大小达标 |

**关键现状**：脚本引用的 `C:\AI\DeepSeek harness\09_临时\v4test` 与 `...\09_临时\finetune`（模型、ref 音频、ta_shim、api.py）**本轮 Test-Path = False** ⇒ 脚本不能直接重跑。

## ★ 原理（它为什么这么做 / 机制是什么）

**读到的是 GPT-SoVITS 的两段式零样本 TTS 验收**（从参数/文件名/README-less 代码反推，未读全部实现）：
- V4 pretrained 三件：`s2Gv4.pth`（SoVITS 声学）、`s1v3.ckpt`（GPT 语言模型）、`vocoder.pth`（声码器）；参考音频 `ref_audio_xier_long.wav` + 参考文本 `太阳从东方升起，照耀着这片大地。`、语言 `zh`。
- 用 `api.py` 起本地服务（`-d cpu -p 9880 -fp`）做零样本推理；`-fp` 与 `ta_shim`（torchaudio 兼容层）是当时的坑修法。
- `run_acceptance_suite.py` 的 green-gate 检查按编号列（#9 V4 权重最低大小：700/50/140 MB；V2 ECAPA 相似度 >0.65 等）→ 全部通过才 `ALL TESTS PASSED - Green Gate Clear`。
- 本卡不声称当时这些验收是否通过（未运行，也没有结果日志）。

## ★ 怎么实现（方法、命令、参数、阈值）

- 依赖：`python install_all_deps.py` → pip 装 `ffmpeg-python`、`x-transformers`、`rotary-embedding-torch`、`torchmetrics==1.5.0`、`einx`、`loguru`、`frozendict`、`torch-einops-utils`、`win32-setctime`。
- 服务参数（run_v4_server.bat）：`cd /d "C:\AI\DeepSeek harness\09_临时\v4test\src"`；`set PYTHONPATH=%TA_SHIM%;...`；`python api.py -s ...\pretrained\s2Gv4.pth -g ...\pretrained\s1v3.ckpt -dr ...\finetune\weights\ref_audio_xier_long.wav -dt "太阳从东方升起，照耀着这片大地。" -dl zh -d cpu -p 9880 -a 127.0.0.1 -fp`。
- 验收：`run_green_gate.bat` → `python run_acceptance_suite.py`；`check("V2 best ECAPA > 0.65", max(v2_sims) > 0.65, …)`；V4 权重阈值 700/50/140 MB；`if failures: sys.exit(1)`。
- 判据：以上阈值来自脚本原文；**本轮未跑（依赖目录已不存在）**。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 脚本自身：`run_v4_server.bat`、`run_green_gate.bat`、`run_acceptance_suite.py`、`install_all_deps.py`。
- 上游：**GPT-SoVITS**（脚本 docstring 称 `GPT-SoVITS V4`）—— 未记录具体仓库 URL/commit（本卡不编）。
- 依赖路径：`C:\AI\DeepSeek harness\09_临时\v4test`、`...\09_临时\finetune`（已在盘上不存在）。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**孤立的旧脚本**（mtime 2026-08-20；依赖已不在）。
- 读数：9 文件 / 59,604 B；`run_acceptance_suite.py` 8,706 B；头 (`install_all_deps.py`) 依赖 9 个包；阈值 0.65 / 700 / 50 / 140 MB。
- 已入 `code/ext-v4test-scripts`：9 文件 / 59,604 B。
- **无运行结果读数**：目录里没有结果 JSON 或日志（只有脚本）。

## 到哪一步（事实层）

- `C:\v4test_scripts` 只有 9 个文件；`C:\AI\DeepSeek harness\09_临时` 不在（Test-Path False）。
- 没有 README / requirements.txt / 输出目录。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

- 9 个脚本在 code，读/抄可复现。
- 要重跑须先重建缺失的 `v4test` + `finetune` 目录（模型权重、ta_shim、ref audio）——**其来源/下载地址未记录**（GPT-SoVITS 上游、具体 V4 权重发布页没有写）。因此只能 `partial`。

## 关键代码

```bat
REM run_v4_server.bat（全文要点）
cd /d "C:\AI\DeepSeek harness\09_临时\v4test\src"
set TA_SHIM=C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim
set PYTHONPATH=%TA_SHIM%;%PYTHONPATH%
python api.py ^
  -s "...\v4test\pretrained\s2Gv4.pth" -g "...\v4test\pretrained\s1v3.ckpt" ^
  -dr "...\finetune\weights\ref_audio_xier_long.wav" ^
  -dt "太阳从东方升起，照耀着这片大地。" -dl zh -d cpu -p 9880 -a 127.0.0.1 -fp
```

```python
# run_acceptance_suite.py 尾部
for name, min_mb in [("s2Gv4.pth", 700), ("vocoder.pth", 50), ("s1v3.ckpt", 140)]:
    check(f"V4 {name} >= {min_mb}MB", exists and size_mb >= min_mb, ...)
print(f"\n== RESULT: passed={len(passed)}, failed={len(failures)} ==")
```

## 坑与教训

1. **只留脚本不留依赖 = 不能重跑**：这 9 个脚本引用的 v4test/finetune 都已不在盘上；补卡时不能写 "按此可跑"。
2. **ta_shim 必须在 import speechbrain/torchaudio 之前**（`green_gate_final.py:5-8` 注释），否则坏。
3. **用 `-d cpu`**（run_v4_server.bat）——当时不是 GPU 路径。
4. **模型门槛写死在脚本里**（s2Gv4 700 MB、vocoder 50 MB、s1v3 140 MB；ECAPA>0.65）：复现判据就按这三档。

## 待办 / 可清理项

- **可清理（原目录）**：9 文件 59,604 B 全在 code；如确认不需要原件，可删 `C:\v4test_scripts`（`cleanup_candidate: true`）。
- **需要另找**：GPT-SoVITS V4 的权重/源码/ref audio 从哪来（本轮没找到记录）。
