# 冻结基线（CPU reference）

按《培养皿》总执行规约 v1.0，本项目现在有两个冻结 tag，职责不同：

| tag | 指向 | 含义 |
|---|---|---|
| `stage1-frozen` | commit `91f368a`（2026-10-31 16:00:08） | **纯 Stage 1 快照**：五条原始规则、20 条左右测试、Stage 1 正式结果与消融结果。用于历史对照。 |
| `stage1-cpu-frozen` | 本文件所在提交（含 Stage 2A 可选 R6 代码，`transfer_tau=0` 默认关闭） | **CPU 黄金参考（golden reference）**：以后 GPU 版必须复现它的科学结论。规则部分不再修改；只允许修 bug（单独提交并说明）。 |

两个 tag 的关系：`stage1-cpu-frozen` 的 Stage 1 行为与 `stage1-frozen` **逐位一致**（`transfer_tau=0` 时 `_transfer_contact` 整段不执行、不消耗 RNG；`python -m alife.run stage2a` 的 `freeze_ok=true`、`freeze_diffs=[]` 即此项校验）。

**关于 stage1-cpu-frozen 之后的工程改动**：tag 之后有过两类非规则改动，均已验证不改变动力学：

1. **空槽位池（最小堆）**：把每步 `np.flatnonzero(~alive)` 改为可放大的空槽池；分配顺序与旧实现一致，默认配置 stage1 seed0 8000 步与冻结结果 `frozen_diff = 0`（final_pop 1617、max_cluster 209 完全一致）。
2. **工程上限配置化 + 多世界 CLI**：`--grid/--ninit/--nmax/--steps/--sample-every/--frame-every` 与 `multiworld`；默认值不变，因此默认实验仍与冻结基线逐位可比；放大后的运行是新实验，不可与冻结结果逐位比较。

所有 GPU 工作都在 `alife/gpu/` 新目录，不改 CPU 规则文件；`stage1-cpu-frozen` 作为历史锚点保留，黄金参考以"默认配置 `frozen_diff=0`"为准。

## 冻结纪律

1. CPU reference 不新增生命机制。Stage 2A/B/C、Stage 3 已按 v1.0 降级为**未来可选实验**，当前不继续开发。
2. 新功能（GPU 版、开放遗传）只能放在新目录/新模块，**不得改动 CPU `alife/engine.py` 的世界规则**。
3. 生物灭绝不是程序崩溃：程序 crash 可从 checkpoint 恢复；`alive_count == 0` 记 `EXTINCTION`，不允许自动复活旧种群。
4. 不预先写死未知工程参数（世界尺寸、MAX_PARTICLES、world 数量、checkpoint 间隔、f32/f64 方案、genome 上限、内部状态数量）；必须测量后决定并写进文档。

## 复现 CPU reference

```powershell
cd D:\智能涌现
python -m pytest tests
python -m alife.run stage1
python -m alife.run ablate
```

环境：Windows 11 + Python 3.10.11、numpy 2.2.6、scipy 1.15.3、matplotlib 3.10.9、pytest 9.1.1。

## 当前主线（M0 → M1）

- **M0（已完成）**：本文件 + 两个 tag；21 条测试全绿；Stage 1 结果保留在 `results/`。
- **M1（进行中）**：先测清 AMD GPU 型号/驱动/Windows/Python，再在独立 `.venv-gpu` 验证 Taichi + Vulkan（`20.0` / `Vulkan GPU OK`），然后新建 `alife/gpu/`，按 GPU-1 场 → GPU-6 分裂的顺序迁移，每步做 CPU/GPU 对照；GPU 版必须复现 Stage 1 的科学结论，否则不合格。
- M2（长期运行）与 M3（开放遗传）在 M1 验收通过之前不开始。

## 大文件说明

`results/stage1/seed0_frames.npz`（约 106 MB）不进入 git（`.gitignore` 排除 `*.npz`），但可由冻结代码 + 固定 seed 逐位重放；GIF/PNG/JSON 均入库。
