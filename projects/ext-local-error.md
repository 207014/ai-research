---
id: proj-ext-local-error
references:
  - D:/局部误差/THEORY.md
  - D:/局部误差/docs/CANONICAL_CONDUCTANCE_THEORY.md
  - D:/局部误差/docs/CANONICAL_NEURON_SPEC.md
  - D:/局部误差/docs/PROJECT_ROADMAP.md
  - D:/局部误差/reports/v5_crossturn_acceptance.json
  - D:/局部误差/reports/a124_kappa3_strict_certificate.json
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-sparse-readout-frozen-acceptance.md:11
  - "外部论文/上游仓库未记录"
title: 局部误差——数字神经元 / 固定材料数字神经生命的唯一工作区（canonical 2026-11-02 已换为 DigitalNeuralLife）
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "局部误差/数字神经元/逆熵连续思维工作区。2026-11-02 唯一项目表把 canonical 从已实现的 DivisionLocalErrorField 改为 brain3/digital_neural_life.py 的 DigitalNeuralLife（固定材料本体）；A124 §41 最终静态反证审计是唯一 gate，未通过前禁止实现与训练。"
tags: [局部误差, 数字神经元, 电导, 连续时间, 验收, canonical, A124]
source_paths:
  - D:/局部误差
  - D:/局部误差/docs/PROJECT_ROADMAP.md
  - D:/局部误差/README.md
  - D:/局部误差/THEORY.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 8
  notes: "2026-12-18 复读 README(81行)、AGENTS(48行)、docs/PROJECT_ROADMAP.md(68行, 更新 2026-11-02)、docs/CANONICAL_NEURON_SPEC.md(315行, 11-02 版)、THEORY.md 的目录与 §40.45–§41 标题/关键行、brain3/digital_neural_life.py 与 brain3/local_error_division.py 的关键类/配置/连续速率/neural_predict/observe/checkpoint 段，并实测目录/报告数与哈希。THEORY.md 618,033 B 未逐行读完（只读关键小节定位与摘句）；未跑任何测试（只读整理，kb.py 留给 lead）。"
deletion_readiness: keep
what_would_be_lost: "若现在删掉 D:/局部误差（实测 1,365 文件 / 7,700,014,612 B / 7.17 GB），会永久失去：(1) reports/ 100 个文件 64,310,903 B（99 JSON + 1 PKL；47 个 a124*、53 个 v5*）——v5 验收、A124 严格证书与 2026-11-02 18:36 的 48,130,283 B a124_validated_mixed_truth_cone_block.checkpoint.json 均未复制；(2) archive/ 490 文件 7,613,127,991 B（7.09 GB），含 v3_sparse_readout.pt 4,890,269 B（sha256 7bc56736…，唯一冻结旧产物）；(3) brain3/ 97 个模块 2,137,598 B 中未复制的其余模块，以及 tests/ 102 个 1,739,654 B、tools/ 137 个 1,319,698 B 的其余部分；(4) 正在进行的 A124 §41 理论审计原始状态。本卡已把文档、THEORY、canonical 5 个核心模块与旧 field 等 16 个文件逐字复制到 code/ext-local-error/，但报告与归档未进库 ⇒ keep（仍在推进，不可删）。"
salvaged_code:
  - code/ext-local-error/architecture_guard.py
  - code/ext-local-error/CANONICAL_NEURON_SPEC.md
  - code/ext-local-error/CANONICAL_NEURON_SPEC_20261029.md
  - code/ext-local-error/CANONICAL_CONDUCTANCE_THEORY.md
  - code/ext-local-error/PROJECT_ROADMAP.md
  - code/ext-local-error/THEORY.md
  - code/ext-local-error/digital_neural_life.py
  - code/ext-local-error/material_world.py
  - code/ext-local-error/local_structure.py
  - code/ext-local-error/mechanochemistry.py
  - code/ext-local-error/spatial_resource.py
  - code/ext-local-error/canonical.json
  - code/ext-local-error/canonical_config.py
  - code/ext-local-error/v5_canonical_gq_acceptance.py
  - code/ext-local-error/v5_disjoint_precheck.py
  - code/ext-local-error/v5_readout_credit_acceptance.py
---

## 是什么

`D:\局部误差` 是「局部误差 / 数字神经元 / 逆熵连续思维」方向的独立工作区。`README.md:3` 的两条边界仍成立：**不是 Brain3 语言模型的替代副本，不接回原项目**。唯一状态入口是 `docs/PROJECT_ROADMAP.md`（唯一项目表，更新时间 **2026-11-02**）与 `AGENTS.md`；README 只说明目录结构与验证方式。

**⚠️ 2026-12-18 复核发现的版本变化（必须按此读）**：2026-11-01 的旧卡把 `DivisionLocalErrorField` 写成 canonical 唯一实现；**2026-11-02 的 `docs/PROJECT_ROADMAP.md:26-31` 与 `docs/CANONICAL_NEURON_SPEC.md:1-24` 已把 canonical 改为 `brain3/digital_neural_life.py` 的 `DigitalNeuralLife`（56,188 B，固定材料本体）**，并把 `local_error_division.py / DivisionLocalErrorField` 降为「只保留为历史实验与旧证据，不再是 canonical 路径」。`docs/CANONICAL_NEURON_SPEC.md` 的新版是 7,859 B（2026-11-02；题目「固定数字材料上的单一数字神经生命」），旧 3,473 B 一页稿（2026-10-29）只是历史。本卡两者都只读复制（`CANONICAL_NEURON_SPEC_20261029.md` = 旧稿）。
**当前唯一 gate**：`PROJECT_ROADMAP.md:26-33` 写 **A124：完成 `THEORY.md §41` 最终静态反证审计；当前禁止实现**。只有在最终 reproduction/evolution 闭环与全部 §41 方程同时自洽后，才冻结理论并进入一次性 canonical 根替换实现。**训练仍禁止**。`docs/CANONICAL_NEURON_SPEC.md:4` 也写「THEORY §40.45–§40.58 已冻结；统一实现进行中；禁止训练」。⇒ 本卡把 `DivisionLocalErrorField` 当**历史已验证实现**、把 `DigitalNeuralLife` 当**当前 canonical 源码**记录，两者绝不混同。

## 到哪一步（事实层，2026-11-02 的 roadmap）

- 工作区实测：**1,365 文件 / 7,700,014,612 B / 7.17 GB**（含 `.git` 410 文件 16,211,612 B）。`archive/` 490 文件 7,613,127,991 B（7.09 GB）；`reports/` 100 文件 64,310,903 B（99 JSON + 1 PKL；47 a124*、53 v5*）；`brain3/` 97 文件 2,137,598 B；`tests/` 102 文件 1,739,654 B；`tools/` 137 文件 1,319,698 B；`docs/` 16 文件 411,825 B；`THEORY.md` **618,033 B**；`docs/PROJECT_ROADMAP.md` 9,625 B（mtime 2026-11-02 14:25）；`brain3/digital_neural_life.py` **56,188 B**（mtime 2026-11-02 12:57）；`brain3/local_error_division.py` **109,101 B**（2026-10-31 14:58）；`brain3/architecture_guard.py` 5,170 B。
- **当前 canonical 模块（roadmap 最高优先 = THEORY §41）**：`brain3/digital_neural_life.py`（`DigitalNeuralLife`、`DigitalNeuralLifeConfig`）、`brain3/material_world.py`、`brain3/local_structure.py`、`brain3/mechanochemistry.py`、`brain3/spatial_resource.py`，另有 `hex7_*` 的 nematic characterization 模块。`docs/CANONICAL_NEURON_SPEC.md:11-37` 明确禁用 `_divide_once / split_accumulator / parent_of / copy(parent.W/R/G/Q/...) / global ensemble readout / component controller / external fitness manager / replay / BPTT / world-truth shortcut`。
- **上一代已实现字段（历史实验与旧证据）**：`brain3/local_error_division.py` 的 `DivisionLocalErrorField`。`per_dim_conductance=True` 时每个 H 维度有独立电导/膜电位，细胞为多区室单位；默认关闭保留旧细胞级路径。
- **当前唯一动作原文（roadmap:28-59）**：`A124：完成 THEORY.md §41 最终静态反证审计；当前禁止实现。` 必须一次闭合 12 条（fixed N_mat、开放代谢、polar+nematic 共用 e/D 账本、λ_org=1/40 的 hφ(e) 周转、局部 (h,z) 遗传、bounded-utility probe + physical differential reproduction、每材料 H_i、付费方向、scalar/vector 锥系数、local next-observation credit、M_i H_i→同一 polar order、neural energy 全结算）。必须退出的旧路径：`_divide_once / split_accumulator / parent_of / copy(parent...) / global mean/ensemble readout / component controller / external fitness ranking/population manager`。`THEORY.md` 已到 §41.10，最新报告文件 mtime 2026-11-02 18:36（晚于 roadmap 14:25）；本卡没有读到「§41 最终审计 PASSED」的结论，**不把最新报告当通过**。
- **已归档**（`README.md:29-44`，只作历史证据，不再维护、不再作为当前定义、也不进当前测试/导入）：`archive/legacy_brain3_system_2026-10-30/`、`archive/legacy_docs/evolution_prep_2026-10-30/`、`archive/legacy_neurons/`、`archive/legacy_tests/`、`archive/legacy_tools/`、`archive/v2_credit_binding/`。**不要再从归档里捡回旧任务、旧 split、旧接口或旧"下一步"。**
- **硬规则**（`README.md:46-63`、`AGENTS.md:12-23`）：理论先过再写实现/训练；一个实现、一个名字、一份定义；不新建第二张项目表；不调参、不重跑碰运气；禁止 replay/外部记忆/条件触发补丁；旧文档不作当前依据；进化/发育排在带界资格迹 credit 之后；基因型编「机制语法」不是参数向量；选择压必须带「不学习/记答案/换世界」三个对照。
- **当前验证命令（`README.md:65-73`，本卡未执行）**：`cd D:\局部误差; $env:PYTHONPATH="D:\局部误差"; python -m pytest -q tests; python -X utf8 -m brain3.architecture_guard --seal-sources; python -m pytest -q tests/test_architecture_sync.py`。边界（`README.md:75-81`）：局部误差神经元是唯一实现、不是 通用智能 也不是语言模型；**未通过 credit / 动作闭环 / ΔE 验收前，不训练、不宣称逆熵**。

## ★ 原理（它为什么这么做 / 机制是什么）

**A124 canonical 的物理本体**（`docs/CANONICAL_NEURON_SPEC.md`，11-02）：没有软件 Cell，只有固定数量 `N_mat` 的 material unit；body 只是 ordinary compact-support 交互图的只读连通分量，动力学从不读 component id。增长 = 自由材料被真实 polar mechanics 带入 contact support；分裂 = ordinary pair support 自然断开；没有 `grow()/split()` API。每个材料持同一类局部状态：`x_i,e_i`、nematic `S_i,P_i,G_S,i`、polar `m_i,p_i` + temporary probe/command + `G_m,i,G_p,i`、heredity `h_i,z_i`、neural `H_i`（d=8）与 somatic 有符号系数 `A0_i,AN_ij,AC_i,P_i,M_i`（每系数 `(s,a), s≥|a|`）。
**两矩与统一资源账**：polar 一阶矩 `(m,p)∈{m≥‖p‖}` 供有头尾动量交换/主动移动/捕获；nematic 二阶矩 `S≥0` 供无头尾局部收缩。二者共用同一 `e/D` 账本与同一组常数 `kappa_s=4, active_force_scale=1, maintenance_rate=0.1, probe_max=0.2, probe_attempt_rate=1, probe_mean_lifetime=1, growth_mobility=0.01, removal_mobility=0.01, credit_gain=0.05`，**没有第二套 actuator/locomotion gain**。`lambda_org = maintenance_rate/kappa_s = 1/40`，`X_dot_turn = -lambda_org[1-phi(e)]X`；`e=0` 时所有 persistent organized state 连续退相，无 dead/reset。`phi(e)=e/(e+e_half)`，e=0 ⇒ 所有 debit 精确为 0。
**局部 credit（A123→A124）**：每个材料只预测自己的下一份局部观测 `o_hat_i=tanh(P_i H_i^-)`，`L_i=1/2‖o_hat−o^+‖²`，`r_i=(o_hat−o^+)(1−o_hat²)`；**用预测相之后的 `H^-`（不是当前 H）**：`g_P=-r H^-`；`delta=(P^T r)(1−β)φ(e)(1−tanh²(u^-))`；`g_A0=-δ H^-`、`g_AN=-δ N^-`（N=Σ k_ij H_j）、`g_AC=-δ H^- c`。`k_ij=0 ⇒` 跨 cut 神经项与 credit 精确为 0。一拍 credit 是局部观测的精确梯度，不做 BPTT/全局 loss；学习流把 `(s,a)` 在 L1 切锥的闭式投影上走（零连接收到非零 g 即同时出生正结构 s 与正确符号 a），不需要随机初始化 W/R。
**旧 DivisionLocalErrorField 的机制（历史已实现）**：旧 `local_error_division.py` 头注写「continuous local-error field v2 — controlled alternative ... not a replacement until passes same benchmark」；核心是单一连续 `H_prev` 状态 + 电导突触 / 连续时间（`continuous_time=True`）+ 局部误差预测器 `G/Q`，所有更新在 `@torch.no_grad()` 下用局部 `ex/ey` 做（不经过 autograd/全局 loss），并带连续衰减避免离散阈值。`per_dim_conductance=True` 时每个 H 维独立电导/膜电位，默认关闭。它的验证读数（下节）是「组件已证」而非 通用智能。

## ★ 怎么实现（方法、命令、参数、阈值）

### A. 当前 canonical：`DigitalNeuralLife`（`brain3/digital_neural_life.py`，56,188 B）

- `DigitalNeuralLifeConfig`（`:34-89`）：`hidden_dim=8, observation_dim=4, genome_dim=8, hidden_tau=1.0, drag=1.0, kappa_s=4.0, e_half=1.0, active_force_scale=1.0, maintenance_rate=0.10, probe_max=0.20, probe_attempt_rate=1.0, probe_mean_lifetime=1.0, credit_gain=0.05, growth_mobility=0.01, removal_mobility=0.01`；`lambda_org = maintenance_rate/kappa_s`。构造检查 `genome_dim == hidden_dim`（canonical genome bias 是固定 identity embedding）。`DigitalNeuralLife.SCHEMA = "digital-neural-life-v1"`（`:238`）。
- 状态（`:240-360+`）：`positions[n,spatial_dim], resources[n], dissipation[n]`；`S,G_S`（nematic）、`polar_m,polar_p,G_polar_*`、polar/nematic temporary probes（`active, m/p, capacity, u, descriptor, surplus`）；`genome_h, genome_z, G_genome` + genome probe；`H[n,8]`；signed 组织系数 `A0_s/A0 (n,8,8)`、`AN_s/AN (n,n,8,8)`、`AC_s/AC (n,8,8,spatial_dim)`、`P_s/P (n,4,8)`、`M_s/M (n,spatial_dim,8)` + `G_M_*`；motor probe；command 状态等。**注意 AN 仍是 pair-indexed `(n,n,8,8)`（`digital_neural_life.py:335-338`），不是 blueprint §8.6 的 material-local `AN_i`——见「已知缺口」。**
- **`continuous_rates(environment=None)`（`:1012-1155`）返回完整瞬时 canonical 材料 ledgers**：contact/cohesive/nematic 力 → `p_eff = polar_p + polar_probe_p (+command_p)`，traction = `active_force_scale * phi(e) * p_eff`，velocity = total_force/drag，`drag_diss=drag*‖velocity‖²`；含 nematic work、polar work、structure/genome/somatic turnover、motor credit、temporary maintenance、think（`-maintenance_rate*phi*mean(H²)`）以及环境 `SpatialResourceField.rates` 的 source/internal；`resource_dot`、`dissipation_dot`、`operating_surplus`、`mechanical_power_residual` 全部返回；`accumulate_probe_surplus` 按 active probe 累积 surplus。该函数是**模型本身**（返回的连续速率），不隐藏通用 Euler 积分器；cone/resource 不变量是连续模型性质，要由训练用数值 solver 保持。
- **`neural_predict(dt)`（`:1173-1198`）**：必须先 `begin_command()`；`beta=exp(-dt/hidden_tau)`；`K=contact_matrix()`；`u = A0 H0 + Σ_ij K_ij AN_ij H_j + AC:(H0⊗command_descriptor) + genome_bias()`；`Hpred = beta H0 + (1−beta) phi tanh(u)`；`pred = tanh(P Hpred)`。缓存 `_H_before`、`_H_pred`、`_u_pred`、`_last_prediction`，只允许一开一收。
- **`neural_observe(observation, dt)`（`:1218-1297`）**：校验 `observation∈[−1,1]^{n×4}`；`residual=(pred−obs)(1−pred²)`；`delta=(P^T residual)(1−beta)phi(e)(1−tanh²(u_pred))`；`gP=-residual⊗H_pred`、`gA0=-δ⊗H_before`、`gAN=-δ*K*H_before`、`gAC=-δ⊗H_before⊗command_descriptor`；四族走 `_signed_credit_rates(s,a,g,phi)`：`vs,va = l1_tangent_project(s,a,0,g)`，`rs=growth_mobility*phi*vs`，`ra=...*va`，`store=-kappa_s Σrs`，`plast=-kappa_s Σ|ra|`；返回 `g_*`、`*_s_dot`、`*_dot`、`resource_store_dot`、`dissipation_plastic_dot`、`local_loss`、`H_next`。`apply_neural_plastic_rates(rates,dt)`（`:1304-1334`）把速率按闭式投影走一步；若直线步会离开 L1 锥 **抛 RuntimeError 要求减小 dt**，不静默 clip；`resource<0` 也抛错。
- 其他：`state_dict` / `save` / `load`（`SCHEMA=digital-neural-life-v1`）与 `material_world / local_structure / mechanochemistry / spatial_resource` 配套。**已知缺口**：`D:\闭环\CLOSED_LOOP_BLUEPRINT.md`（已逐字复制 `code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT.md`）附录 E 列 G1–G14，其中 G1（`u += genome_bias()` 把 z 直接加进 preactivation，违反 §40.59.2 no-answer）和 G2（pair-indexed AN 与 §40.60 冲突）**在本卡实读的 11-02 源码仍存在**：`digital_neural_life.py:1189` 有 `+ self.genome_bias()`，`:335-344` 的 `AN_s` 形状 `(n,n,8,8)`。⇒ 不能把 canonical 源码称「已无缺口」。

### B. 旧 DivisionLocalErrorField 的验证口径与严格 checkpoint（历史实现，`brain3/local_error_division.py`，109,101 B）

- 配置 `DivisionLocalErrorConfig`（`:27-158`）：`n_cells=128, n_cells_init=32, state_dim=8, input_dim=16, output_dim=8, context_dim=2`；大量可选旗标默认关：`continuous_time=False, continuous_dt=0.1, continuous_tau_input/hidden/binding=1.0, continuous_input_trace=True, conductance_synapse=False, per_dim_conductance=False, conductance_tau=0.5, direct_sum_readout=False, sparse_readout=False, ...`。`SCHEMA = "local-error-division-v1"`。
- **状态推进**：`think(ticks=1, context)`（`:1408-1455`）在 `continuous_time=True` 时循环 `ticks` 次 `_continuous_step(zero, context, prev_h)`，更新 `H_prev`、`thought_ticks`、history、hidden/input/binding traces；否则 `H=tanh(W x + R H_prev + bias)*gate` 多拍；返回 `_predict(H_prev, context)`。**`advance(x, context)`（`:1457-1506`，`@torch.no_grad`）是推理期步进：只改 H/thickness 类状态，不改 W/R/G/Q、mass、replay、split**；`reset_thought()` 清 ThinkState（历史字段·旧语义）。`_predict` 用 `Q`、`G` 和 context readout。
- **局部更新**：`_local_update(x,y,context,weight,update_state,update_scales)`（`:1534-1737`）全程 `@torch.no_grad()`；自己算 `x_hat=G h`、`y_hat`（direct_sum/ensemble/CE/MSE 等模式）、`ex=xn−x_hat`、`ey=yn−prob`，`delta=(G^T ex + Q^T ey_z)*(1−h²)`，再按 `max_delta` 限幅；`W += w*lr_input*delta⊗xn`、`R += ...delta⊗H_prev`、`G += ...ex⊗h`、`Q += ...ey_z⊗h`；每个梯度更新后做 **smooth L1 收缩** `buf -= l1*buf/(|buf|+1e-8)` 并 clamp `max_weight`。没有 autograd 穿过 population、没有全局 task loss。可选 `sparse_readout` 用 `sparse_W` 的局部误差外积、`sparse_wd`、`_clip_sparse_W`；`per_dim_conductance` 分支在 `_continuous_step` / `_conductance_step`（地方代码）中让每维 H 有独立电导/膜电位。
- **严格 checkpoint**：`save(path)`（`:1932-2021`）把 `schema, config=asdict(cfg), tensors{...条件字段}, thought_ticks, division_count, split_accumulator, last_error 等` 写 `path.with_suffix(suffix+".tmp")` 后 `os.replace` 原子替换；按配置条件包含 `synapse_mask/state_gain/obs_register/O_int.../A/toggle_sign/obs_var.../D/sparse_bias/.../w_syn/E_syn/g_syn/V_cond/W_c` 等。`load(path)`（`:2024-2115`）校验 `payload.schema == "local-error-division-v1"`，用保存的 config 重建同形 field，**逐项校验 tensor key 集合完全相等**（`set(payload["tensors"]) != expected ⇒ RuntimeError`）、逐个 shape 相等，才 `detach().clone().float()` 填回；重建 `a=sigmoid(logit_a)`，`parent_of.long()`，`_clip_sparse_W()`；没有静默兼容分支。复现它的读数是历史证据，**不是 canonical 训练许可**。
- **验证**（README 命令见上，本卡未执行）：test 文件 `tests/test_local_error_division.py` 10,306 B、`tests/test_local_error_continuous_time.py` 5,049 B、`tests/test_architecture_sync.py` 217 B；`reports/v5_*.json` 53 份、A124 47 份（含 11-02 18:36 的最新报告）。

## ★ 参考了什么

- **本仓自持理论/规范**：`D:/局部误差/THEORY.md`（§40.45–§40.64；§41.1–§41.10 最终 canonical 根闭环）、`docs/CANONICAL_NEURON_SPEC.md`（2026-11-02 版，逐字在 `code/ext-local-error/`）、`docs/CANONICAL_CONDUCTANCE_THEORY.md`、`docs/PROJECT_ROADMAP.md`（唯一表）。
- **验收读数（自产）**：`reports/v5_crossturn_acceptance.json`、`v5_continuous_time_validation.json`、`v5_neuron_binding_trace_validation.json`、`v5_delta_e.json`、`v5_reachability_acceptance.json`、`reports/a124_kappa3_strict_certificate.json`、`reports/a124_hex7_*` 系列（未逐份复制进 code/）；冻结产物 `archive/legacy_brain3_system_2026-10-30/artifacts/v3_sparse_readout.pt`（4,890,269 B，sha256 7bc5673688a5d4c7251cec572f314c62c74f820653c70db6e7b67393004c8578）。
- **本仓文档**：`D:/局部误差/README.md`、`D:/局部误差/AGENTS.md`。
- **外部记忆库**：`C:/Users/<user>/.dsh/memory/topics/local-error-*.md`（旧卡引用的 memory topic；本卡未逐条复读）。
- **论文/外部仓库**：**未记录**（项目未声明以某篇论文为机制来源；「不是 通用智能、不是语言模型」是自定边界）。

## ★ 完成了什么（状态 + 可复算读数）

**2026-11-01 的旧卡有一张 v5 状态表；2026-12-18 复核时，它仍是 `docs/PROJECT_ROADMAP.md` 里保留的历史状态行，但 canonical 已经从 DivisionLocalErrorField 切换**。下表是 11-01 读到的旧表摘录，**只作历史组件证据**，不是 DigitalNeuralLife 的结果：

| 主线 | 状态（旧表） | 已证证据（原文摘） | 当前边界（旧表） |
|---|---|---|---|
| 神经元机制：电导突触、连续 H、数字优势 | 组件已证 | `reports/v5_reachability_acceptance.json`：电导可当顺序记忆；输入迹单独不够 | `W_c` 异质性必要性未证；只在低秩任务里测过 |
| 连续时间线：ThinkState、跨 turn 状态、checkpoint | 已证（小任务） | `reports/v5_crossturn_acceptance.json`：3/3，seen/heldout=1.0；reset=0.25；checkpoint diff=0 | 4 类、2 turn、5 万 episode；**不是通用连续思维** |
| 局部学习：延迟顺序记忆、弱初始化、直接相加读出 | 已证（first cue） | 3/3，first-cue seen/heldout=1.0 | second-cue 规则在旧 split 上 held=0；已定位为训练 split 可识别性失败，不是表示失败 |
| 连续学习 / 抗遗忘 / 逆熵 | **未证** | **高斯 MI 估计器已作废**（5.31/6.06 bits > log2(5)）；一步梯度/一次 loss 不能证明 | 停止离线 toy 证明；转入闭环轨迹逆熵 |
| 闭环逆熵度量（**代理，不是热力学熵**） | 理论定义中 | `e_t=-log p(o_{t+1}\|S_t,a_t)`；滑动窗口斜率 `D=(e_{t-W+1}-e_t)/(W-1)`；算力归一 `cost_gain=(e_start-e_end)/(步数×每步成本)` | 当前无动作接口，指标不可跑 |
| canonical credit（感觉/传出副本分离） | A123 理论通过，待实现 | `THEORY.md`：旧时序错位与发育真值泄漏由源码直接证明；additive action input 对双稳 belief 翻转数学不可能；`R_eff(c)=R+Σc_qR_cor[q]` 对 1-bit 与 8-state transition 有构造性充分证明；一拍 CE 梯度给出 `ΔR_cor∝−δ·H·c`，零连接无共现自锁 | 旧表当时写「canonical 源码仍把 `m_in=input+action`」；11-02 的 canonical 已换 `DigitalNeuralLife`，该行只说明旧 field 的问题 |
| 逐维输入结构 | A109 诊断完成；**canonical ΔE 未通过** | `reports/v5_m_alignment_diagnostic.json`：24/24 `(b,z,a)` 矩阵通过；`reports/v5_delta_e.json`：唯一 `TRAIN=50000` 结果 | `delta_ratio=.2402968 < .25` 且 `sanity_marg=false` ⇒ 验收失败；历史 certificate 不可迁移 |
| 动作闭环 | 旧外部 policy 路线已被 A124 §41 取代 | action = 同一 local polar material order；`M H` 与 isotropic exploration 形成 physical command，corollary 为同一事件的内部副本 | 不再实现第二套 `π_φ(a\|S)` policy API 或外部 RL action channel |
| 数字神经生命统一体（A124） | **最终训练前理论静态反证审计中；尚未 PASSED，尚未授权实现/训练** | `THEORY.md §41`：`E_store+D=E0+P_in t`；finite-horizon no-blowup；`r_*=m_a=1/10`、`psi(r)=r/(r_*+\|r\|)` bounded lifetime credit；`h phi(e)` unified living gate；one-node `J=IK/(lambda+K)` exact；blank charging；directional contact exact left/right decomposition | **当前唯一 gate：完成 §41 最终静态反证审计并闭合真实 reproduction/evolution cycle。期间不运行程序、不做 morphology/task 测试、不修改实现；理论全链同时自洽后才进入一次性 canonical 根实现** |

**关键硬数字（来自旧卡读到的报告/roadmap，本卡未重跑）**：
- 连续时间线：3 个种子 3/3，seen/heldout=1.0，reset 掉到 0.25，checkpoint reload diff = 0（只在小任务、4 类、2 turn、5 万 episode）。
- 连续时间阶数判据被修正两次：`R!=0` 才是有效判据；指数欧拉全局阶是 **1** 不是 2，判据最终改为 `slope >= 0.9`。
- 绑定维在只读读出阶段被 `mass` 漂移关掉；冻结 `mass_lr=0` 后 `on_top1` 1.0/1.0/0.96875、`off_top1` 全 0.03125。
- 高斯 MI 估计器给 **5.31 / 6.06 bits > log2(5)** ⇒ 直接作废。
- A124 `reports/a124_kappa3_strict_certificate.json` 给 `kappa_3 ∈ [0.04165677740037637, 0.06324429331835368]`；`THEORY.md §40.17` 把 strict determinant 化成 sign+product-dominance 证书。**但 11-02 的 `PROJECT_ROADMAP.md` 把 HEX7 m3+ strict DC 降为 nematic characterization，不再阻塞 growth/scission 实现**；`D3->cutoff` 路线已 REJECTED。
- 截至 2026-12-18 的实测文件：`reports/` 100 文件（99 JSON + 1 PKL，47 a124* / 53 v5*），最新 `a124_validated_mixed_truth_cone_block.checkpoint.json` 48,130,283 B，mtime 2026-11-02 18:36；`archive/` 490 文件 7.09 GB。**最新报告不等于 gate 通过**。

## 坑与教训

1. **「唯一实现」会过期**：11-01 的旧卡写 `DivisionLocalErrorField` 是 canonical；11-02 唯一项目表已换成 `DigitalNeuralLife`。整理旧卡必须以 `updated` 日期新的唯一项目表/规范为准，不能沿用旧结论。`docs/CANONICAL_NEURON_SPEC.md` 也从 3,473 B 变为 7,859 B；我们已经把两版都留档（`CANONICAL_NEURON_SPEC_20261029.md` 为旧稿）。
2. **旧规格要求修但未修的缺口仍在**：`D:\闭环\CLOSED_LOOP_BLUEPRINT.md` 附录 E 列出 G1–G14（genome_bias=z 直接加入 preactivation、AN pair-indexed、缺物理观测生成器、无积分器等）；11-02 canonical 代码中 `digital_neural_life.py:1189` 的 `+ self.genome_bias()` 与 `:335-344` 的 `AN` 形状仍可复核。不要用「canonical」三字抹掉缺口。
3. **验收判据被实测修正过两次**：① 判据必须用 `R!=0`（`R=0` 的指数欧拉对分段常值平衡精确，测不出阶数）；② 指数欧拉全局阶是 1 不是 2，判据最终改 `slope >= 0.9` ⇒ 先跑再看会把判据写错。
4. **只读阶段不等于什么都不动**：绑定维在只读训练的读出阶段被 mass 漂移关掉；冻结 `mass_lr=0` 后达标。
5. **归档不是当前定义**：旧 Brain3 系统、旧 v2 credit binding 都在 `archive/`，规则明写不要捡回旧任务/旧接口/旧下一步。
6. **估量器本身也会被证伪**：高斯 MI 估计器 5.31/6.06 bits > log2(5) ⇒ 作废；「能跑出数」不等于「量对」。
7. **canonical 源码 ≠ 已通过验收**：`LOCAL_TRAINING_READINESS` 之外的 `THEORY.md §41` 自述「统一实现进行中；禁止训练」；A124 最新原始报告不等于 PASS，必须看预注册 gate 的收据结论。

## 待办 / 可清理项

- **不要删**（`deletion_readiness: keep`）：项目仍在推进，`reports/` 100 份与 `archive/` 7.09 GB 是唯一凭据，本卡只复制了 16 个文件（docs/THEORY/5 个 canonical 模块/旧 field 等）。
- `reports/` 未复制进 `code/`：若要以后允许删除，至少还应复制 100 份报告与 `archive/legacy_brain3_system_2026-10-30/artifacts/v3_sparse_readout.pt`（4,890,269 B）；本卡不冒充已拷贝。
- `docs/CANONICAL_NEURON_SPEC.md` 旧 3,473 B 一页稿已留档为 `CANONICAL_NEURON_SPEC_20261029.md`，仅供历史；不要把旧稿的 parent-copy/split 语义当现行（roadmap 更新规则第 3 条已明确）。
- 与 `D:\贝叶斯大脑` 不写 `derived_from` 边：事实只有共用 `brain3/` 包名且本仓有 `archive/legacy_brain3_system_2026-10-30/`；`README.md:3` 明确「不是 Brain3 语言模型的替代副本，不接回原项目」，在 `D:\贝叶斯大脑` 的 md 中 grep `局部误差|DivisionLocalErrorField|local_error` 零命中 ⇒ 无交接/迁移记录，不编边。
- 本卡没有运行 `pytest`、`architecture_guard`，也没有跑 `kb.py validate`（后者由 lead 统一跑）；read_level 的 full 指已读关键文档+关键 code 段，不含 THEORY 618KB 的逐行通读。
