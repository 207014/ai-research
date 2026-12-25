---
id: exp-ext-gpu-env-broken-interpreter
title: "gpu_env 解释器断链：base Python 被清理连带删除，torch/DML 包完好，embeddable 3.10.11 可复活"
type: experience
status: active
created: 2026-12-24
updated: 2026-12-24
summary: "清理连带删了 base Python 3.10.11，gpu_env（现 D:\\权重研究）报 No Python at；torch/DML/numpy 包完好。修法已验证：embeddable 3.10.11 + ._pth 指向 site-packages，CPU/DML 全通。保 venv 须连 base 解释器一起保。"
tags: [gpu_env, venv, python310, embeddable, directml, 环境修复, 清理连带损伤, 2026-12]
source_paths:
  - D:/权重研究/gpu_env/pyvenv.cfg
  - D:/权重研究/gpu_env/Scripts/python.exe
  - D:/权重研究/gpu_env/Lib/site-packages
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "pyvenv.cfg 全文、torch/version.py 全文、site-packages 目录清单实测；断链报错与修复验证均为本会话实际运行输出（2026-12-24）。"
---

## 发生了什么

> **2026-12-24 负责人纠正**：电脑（C 盘）重装过。base Python（AppData）与 C:\权重研究 的消失、各项目 train.log/checkpoint 的缺失，都应按「重装丢失」理解，不是「从未存在」；下文「清理连带」的归因据此修正——12-18 清理台账记录的是当时事实，最终丢失发生在重装。缺档的旧读数标「自述（回执毁于重装）」，不许凭空补数据。

2026-12-24 复核 D 盘时发现：所有研究项目的文档/脚本都写 `C:\权重研究\gpu_env\Scripts\python.exe`，但该路径已不存在。实际状态：

1. `C:\权重研究` 整目录已不在（12-18 台账说 gpu_env 保留，之后被移到 `D:\权重研究\gpu_env`，顶层 mtime 2026-12-23 19:01；`D:\权重研究\_archive_20261210_c_tmp\gates-tmp` 是台账 §6 记过的 ACL 拒删空目录，也一并迁来）。
2. `D:\权重研究\gpu_env\Scripts\python.exe` 运行报 **`No Python at '"C:\Users\<user>\AppData\Local\Programs\Python\Python310\python.exe'`**——venv launcher 是按 pyvenv.cfg 的 home 找 base 解释器的，而 base Python 3.10.11 已被删除（12-18 清理连带；AppData 属 C 盘用户目录）。全机再无可用 Python（WindowsApps 下是商店占位 stub）。
3. **包本体完好**：`Lib\site-packages` 28,686 文件 / 1.58 GB，torch 2.4.1+cpu（torch_cpu.dll 232 MB 在）、torch_directml 0.2.5.dev240914（DirectML.dll 在）、numpy 2.2.6、torchvision 0.19.1、sympy/networkx/jinja2 等依赖齐全。坏的只是「解释器入口」，不是环境本体。

## 根因（不是表象）

venv 不是自包含环境：`Scripts\python.exe` 只是一个 launcher，靠 `pyvenv.cfg` 的 `home` 指向 base 安装取 python310.dll 与标准库。清理时把「环境」理解成 site-packages 目录保留了，但它依赖的 base 解释器在另一个位置（AppData），没有被识别为依赖 ⇒ 断链。**教训：保 venv 必须连 base 解释器一起保，或把运行时文件复制进 venv 使其自包含。**

## 代价

- 断链之后所有训练命令（各研究项目的启动脚本）都跑不起来；断链前的实验用的是尚存的解释器（具体时点未考证，不编）。
- 各项目 start.ps1 仍硬编码 `C:\权重研究\gpu_env` 且部分指向已被重写删除的训练脚本——双重失效。

## 下次怎么做（已验证的修复配方）

**方案 A（已实测，不动用户文件）**：官方 Python 3.10.11 embeddable zip（npmmirror 镜像 `https://registry.npmmirror.com/-/binary/python/3.10.11/python-3.10.11-embed-amd64.zip`，8.6 MB）解压到任意目录，把 `python310._pth` 改为（UTF-8 无 BOM；路径含中文时**不能用 ASCII 写**，会变 `????`）：

```
python310.zip
.
D:\权重研究\gpu_env\Lib\site-packages
import site
```

验证输出（2026-12-24 实测）：`sys.version` = 3.10.11；`import torch` → 2.4.1+cpu，CPU matmul OK；`torch_directml.is_available()` → True，`device()` → privateuseone:0，DML matmul OK；用修复后的解释器复算一个研究项目的 3000 步基准，读数与原 JSON 逐位一致（CPU 4 线程）。

**持久副本已建**（2026-12-24）：`C:\Users\<user>\.codex\py310\torch\python.exe`（带 torch/DML）与 `C:\Users\<user>\.codex\py310\stdlib\python.exe`（纯 stdlib，跑 kb.py），均已验证可用。

**方案 B（未执行，改动用户资产需负责人点头）**：把 embeddable 的 python.exe/python310.dll/python310.zip/*.pyd 复制进 `gpu_env\Scripts\`（或改 pyvenv.cfg 的 home 指向 embeddable 目录），让原路径直接可用；同时把 start.ps1 的 $py 改成新路径。

**长期**：换 V100/CUDA 后重装环境时，直接用完整安装版 Python 并把安装目录列入保留清单；或每个项目用自包含 embeddable+._pth，不再依赖 AppData。

## 当时的现场证据

- `Get-Content D:\权重研究\gpu_env\pyvenv.cfg`：`home = C:\Users\<user>\AppData\Local\Programs\Python\Python310`、`version = 3.10.11`。
- `& D:\权重研究\gpu_env\Scripts\python.exe -c "print('ok')"` → `No Python at '"C:\Users\<user>\AppData\Local\Programs\Python\Python310\python.exe'`。
- `Test-Path C:\权重研究` → False；`torch\version.py` → `__version__ = '2.4.1+cpu'`。
- 修复验证会话产物：work/pyfix/（embeddable+._pth）与 3000 步复算日志/结果 JSON（在会话工作目录，非本库）。
