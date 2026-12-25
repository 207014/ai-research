---
id: proj-ext-alife
references:
  - C:/AI/智能涌现/alife/gpu/m6_config.py
  - C:/AI/智能涌现/alife/gpu/m6_geometry.py
  - D:/智能涌现/alife/gpu/m6_observer.py
  - "无外部论文/仓库参考（只依赖 Taichi 与自身同族模块）"
title: D:\alife——只有 1 个文件的 M6 观测缓冲片段（与智能涌现的同名副本不同）
type: project
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 这个根只有 gpu/m6_observer.py 一个文件（3,938 B，sha256 70A43FC5…），已读完：M6 的只观测 GPU 打包缓冲，把已提交状态聚成少数连续数组以减少每帧传输；类注释明写"派生显示草稿、从不 checkpoint、从不被动力学读取"。注意 D:\智能涌现 下有同名但内容不同的副本（6,046 B）。
tags: [alife, M6, GPU, 观测缓冲, 片段]
source_paths:
  - D:/alife/gpu/m6_observer.py
  - D:/智能涌现/alife/gpu/m6_observer.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "读 D:/alife/gpu/m6_observer.py 全文(117行)；对 D:/智能涌现 的同名文件做了 SHA256 与体量比对（未读其内容）"
deletion_readiness: ready
what_would_be_lost: "删掉 D:/alife 只会失去这 1 个 3,938 B 文件本身 —— 它已**逐字抢救**（sha256 与原件一致：70A43FC5597CAA69040E276382A827DE7A16B9FCB24D1F778AA9286C67F5F619）。**但**它与 `D:/智能涌现/alife/gpu/m6_observer.py`（6,046 B，sha256 A7EC1E276D19F15940D34CEDC0209F75AF8B4D30339E20F95780CBCAB0D7D5BD）**内容不同** ⇒ 删掉本目录后，若日后要判断"哪一份是当时的版本"，就只剩本卡的记录，没有第二份可比。"
salvaged_code:
  - code/ext-alife/m6_observer.py
relations:
  - type: derived_from
    target: proj-ext-emergence
    evidence: "D:/alife/gpu/m6_observer.py:1-11 —— 头注释写「Observer-only GPU packing buffers for M6」并 import `.m6_config` / `.m6_geometry` / `. init_vulkan`；而 D:/智能涌现/alife/gpu/ 下存在完整的 m6_* 家族（m6_config.py 9,384 B、m6_engine.py 31,029 B 等）⇒ 本目录是那条线的拆出片段"
---

## 是什么

`D:\alife` 这个根**只有一个文件**：`gpu\m6_observer.py`（3,938 B，mtime 2026-11-01）。它属于《培养皿》/智能涌现 的 **M6** 线（`proj-ext-emergence`）：**只观测的 GPU 打包缓冲**。

原文头注释（`m6_observer.py:1-6` 逐字）：

> Observer-only GPU packing buffers for M6.
> **The live viewer must never change world dynamics.** These buffers only gather already-committed world state into a few contiguous arrays so **observation does not force dozens of independent GPU->CPU transfers per frame.**

类注释（`:77`）：**"Derived display scratch. Never checkpointed and never read by M6 dynamics."**

## 到哪一步（事实层）

**它做什么**（`m6_observer.py:14-73`）：一个 Taichi kernel `_pack_motion_state`，把**已经提交**的世界状态压进四块连续数组：

| 数组 | 形状 | 内容 |
|---|---|---|
| `body_float` | (N, 7) | `pos_x, pos_y, vel_x, vel_y, work_energy, mass, radius`（`mass = Σmaterial / material_scale`；`radius = body_radius_from_material(...)`） |
| `body_int` | (N, 5) | `pid, phase, genome_len, (phase==1 且 builder_slot>=0 且 builder_pid>=0), builder_pid` |
| `junction_int` | (B, 3) | `alive, a, b` |
| `junction_float` | (B, 4) | `strength, rest_length, last_energy_flow, permeability` |

`M6ObserverBuffers.__init__` 用 `cfg.n_max` / `cfg.max_junctions` 决定 `N`/`B`；`pack_motion(units, junctions, cfg)` 是唯一入口。

## 结论与留下的资产（语义层）

**可复用的设计原则只有一条，但它很硬**：**观测不得改变动力学。** 具体做法是把"渲染/查看所需的读"与"世界状态的推进"彻底分离：

- 缓冲是**派生展示草稿**（derived display scratch），**从不进 checkpoint**（因此不会污染持久状态与哈希）；
- **从不被 M6 动力学读取**（所以查看器的开/关不可能改变演化）；
- 聚成**少数连续数组**后再传输，把"每帧几十次独立 GPU→CPU 拷贝"压成几次批量拷贝（性能动机明确写在注释里）。

⇒ 这条"**只读视图必须是纯派生、不进状态、不被动力学读**"的纪律，适用于任何"实时查看器 + 演进模拟"的组合。

## 坑与教训

1. **同名文件的第二份已经分歧**：`D:/智能涌现/alife/gpu/m6_observer.py` = 6,046 B / sha256 `A7EC1E27…`，本目录 = 3,938 B / sha256 `70A43FC5…`。**两份内容不同**（本卡实测哈希）。**本卡不判断哪份是"当前的"** —— 这需要第二份历史线索（例如 git、或调用方 import 路径）。
2. **片段不能单独运行**：它 `import .m6_config` / `.m6_geometry` / `. init_vulkan`，而同目录下只有它自己 ⇒ 在这个根里**不可执行**。
3. **"派生草稿不进 checkpoint"是必须写明的**：否则后人会把显示缓冲当状态保存，破坏"同一 seed 逐位一致"的验收前提（`proj-ext-emergence` 的 M2 验收正是逐字节一致）。

## 待办 / 可清理项

- 若要收敛 `D:\` 根目录，本目录**可以删**（唯一文件已逐字抢救）；但**先确认 `D:/智能涌现/alife/gpu/m6_observer.py` 仍在新线里**，否则会把 M6 观测层的两个版本同时丢掉。

> **删除就绪度口径**：`D:\alife` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`ready`**（唯一文件已读 + 已逐字抢救 + sha256 一致）。

## ★ 原理（它为什么这么做 / 机制是什么）

**观测不得改变动力学** —— 这是 `m6_observer.py` 本身写下的原理：把"渲染/查看所需的读"与"世界状态推进"彻底分离，缓冲是**派生展示草稿**（不进 checkpoint、不被动力学读），并把几十次逐帧 GPU→CPU 拷贝压成几次批量拷贝。

## ★ 参考了什么

- **上游模块集**：`C:/AI/智能涌现/alife/gpu/` 的 `m6_config.py`(9,384 B)、`m6_geometry.py` 等同族文件 —— 本目录的 `m6_observer.py:9-11` 逐字 `import` 它们（`from . import init_vulkan` / `from .m6_config import M6Config` / `from .m6_geometry import body_radius_from_material`）。
- **同名对照件**：`D:/智能涌现/alife/gpu/m6_observer.py`（6,046 B，sha256 `A7EC1E27…`，与本目录 3,938 B / `70A43FC5…` **内容不同**）。
- **外部论文/仓库**：**无**（只依赖 Taichi 与自身同族模块；盘上没有外部参考记录）。