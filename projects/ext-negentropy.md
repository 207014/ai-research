---
id: proj-ext-negentropy
references:
  - D:/逆熵/research_findings.md:13-17
  - https://doi.org/10.1162/neco.1989.1.2.270
  - https://doi.org/10.1023/A:1022633531479
  - https://doi.org/10.1038/s41467-020-17236-y
  - "大语料的具体上游未记录"
title: 逆熵——单场固定步长动力学，以及它自己写明的"六件不能确认的事"
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "一个模型、一个状态场、一条更新链：输入/状态/输出/反馈/预测/自模型/结构可塑性都在同一固定步长积分器里，无预训练权重、无检索记忆、无训练推理切换。'逆熵'是工程定义，不是热力学第二定律的反例；README 自列六件不能确认的事，并记录顿悟探针负结果（query 命中 0.0005、冻结未见组合 0.0）。源码、tests、artifacts 已逐字进 code/。"
tags: [逆熵, 单场动力学, 负结果, 证据边界, 语料探针]
source_paths:
  - D:/逆熵
  - D:/逆熵/README.md
  - D:/逆熵/inverse_entropy_field.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "2026-12-18 复核：README.md(120行) 与 inverse_entropy_field.py(666行) 的 FieldConfig、_step_kernel 方程、step/step_frozen、state_dict/checkpoint 关键段均实读；research_findings.md 为旧卡已读；结果数字取自 README/回执。已把 5 个 py、3 个 tests、176 个 artifacts、requirements.txt、README/research_findings 共 187 个有效文件（16,286,301 B；另 tests/__pycache__ 3 个 pyc 47,786 B，合计 190 文件 16,334,087 B）逐字复制进 code/ext-negentropy/，并确认 3 份旧副本 SHA256 与原件一致。未逐行读 corpus_experiment.py(53,841 B) 等实验脚本。"
deletion_readiness: ready
what_would_be_lost: "已无技术内容损失：D:/逆熵 原目录实测 236 文件 / 47,325,384 B，其中 5 个 py（核心 inverse_entropy_field.py 29,116 B，另有 experiment.py 15,965 B、corpus_experiment.py 53,841 B、corpus_audit.py 10,413 B、insight_experiment.py 16,432 B）、3 个 tests、176 个 artifacts（16,107,088 B）与 README/research_findings 全部逐字复制进 code/ext-negentropy/（190 文件 / 16,334,087 B，其中有效内容 187 文件 16,286,301 B + tests/__pycache__ 3 个 pyc 47,786 B）；只有顶层 __pycache__ 41 文件 30,987,405 B 与 .pytest_cache 5 文件 3,892 B 可再生的缓存未复制。大语料/具体上游在盘上本来未记录（README:100-101 自己如此声明）⇒ 删原目录只剩原目录自身。"
cleanup_candidate: true
cleanup_reason: "源码 5 py、tests 3、artifacts 176、README/research_findings/requirements 共 190 文件已全量逐字复制进 code/ext-negentropy/（逐个 SHA256 与原目录一致），删除 D:/逆熵 不会丢任何未复制的技术内容；剩余只是可重建 __pycache__/.pytest_cache 与原目录壳体。"
salvaged_code:
  - code/ext-negentropy/inverse_entropy_field.py
  - code/ext-negentropy/research_findings.md
  - code/ext-negentropy/README.md
  - code/ext-negentropy/requirements.txt
  - code/ext-negentropy/experiment.py
  - code/ext-negentropy/corpus_experiment.py
  - code/ext-negentropy/corpus_audit.py
  - code/ext-negentropy/insight_experiment.py
  - code/ext-negentropy/tests/test_field.py
  - code/ext-negentropy/tests/test_corpus_experiment.py
  - code/ext-negentropy/tests/test_insight_experiment.py
  - code/ext-negentropy/artifacts/corpus_bounded_probe_20261028/result.json
  - code/ext-negentropy/artifacts/insight_20261028/insight_result.json
  - code/ext-negentropy/artifacts/corpus/stream_results.json
relations:
  - type: depends_on
    target: proj-ext-bayesian-brain
    evidence: "D:/逆熵/README.md:94-105 —— 「吸取 D:\\贝叶斯大脑 Brain3 的项目经验」一节逐条列出 Brain3 用失败验证清楚的边界（teacher-forced loss 下降≠自由回应、记忆命中≠内容进入工作上下文、保存运行时状态≠参数真正学习…），并写明「因此当前语料实验在同一个 InverseEntropyField 实现上分别记录 validation_online_prequential / validation_frozen / free_generation / domain_metrics」⇒ 本项目的度量设计依赖那些教训"
---

## 是什么

`D:\逆熵` 是"单场逆熵动力学实验"。设计声明（`README.md:3` 原文）：

> 这个目录只有一个模型、一个状态场和一条更新链。输入、状态、输出、反馈、预测、自模型和结构可塑性都在同一个固定步长积分器里演化。**没有预训练权重、Transformer、专家路由、检索记忆，也没有训练阶段和推理阶段的切换。**

**"逆熵"在这里是工程定义**（`:5`）：系统持续接收外部输入，利用**状态能量、协方差参与率和结构场**维持自身的可组织性。**它不是热力学第二定律的反例，也不能仅凭这些数值推出智能或 通用智能。**

## ★ 怎么实现（方法、命令、参数、阈值）

**每一步做什么（`README.md:9-37`，可直接照抄的机制描述）**：

1. 输入特征进入同一连续输入场的**两个时间尺度**：`dc/dt = (u_in - c)/tau_context`、`du/dt = (u_in - u)/tau_input`；状态与可塑性使用 `0.5(u + c)`（`u` 保留当前步对齐，`c` 保留最近输入流的连续影响），`P` 只预测当前快输入 `u`；反馈场同样连续平滑 `dy/dt = (y_in - y)/tau_feedback`。
2. 状态推进：`ds/dt = [-s + tanh(Σ K_i u + input_lift·u + feedback_lift·y_previous + W_eff·s + A·action_previous) + homeostasis + open_drive] / tau_state`；有效递归传导 `W_eff = W + structural_gain·tanh(G)/sqrt(state_dim)`（`W` 普通递归传导，`G` 连续结构场 —— 它是直接的有效传导项，因此 `W` 很小时 `G` 仍能改变路径，**没有离散增删边**）。
3. 输出：`p = softmax((Q s + B u_in + output_bias)/temperature)`，再按该分布随机采样动作；采样动作进入下一步状态与环境输入。
4. 连续失配：`P` 预测当前输入；`R` 预测状态变化；延迟反馈与延迟动作比较得到动作失配；**延迟的 Q 和状态资格迹把反馈归因到更早的状态**。
5. 用固定显式欧拉步长更新 `K/W/P/Q/output_bias/B/A/R/G`；每个更新都是**比例项 + 衰减项**，没有误差阈值和阶段开关。延迟环形缓冲只保存时间对齐所需的状态、动作、读出和资格迹，**不提供地址化记忆检索**。

**延迟反馈的配法（`:39-45`）**：反馈在第 t 步到达时，更新使用环形缓冲中第 `t-d` 步的动作、状态和读出，其中 `d = delay_steps` ⇒ **结果不会被错误地用于当前刚生成的动作**。**资格迹是局部、对角近似，不是精确 RTRL，也不是完整时间梯度** —— "它能表达'历史活动和晚到反馈相乘'的机制，但**不能单凭代码声称信用分配已经正确**"。

**代码级配置与方程（`inverse_entropy_field.py`，29,116 B / 666 行，本卡实读）**：

- `FieldConfig`（`:35-122`）：`vocab_size=16, input_dim=32, state_dim=48, time_scales=(1.0, 8.0, 64.0), dt=0.05, tau_input=0.50, tau_context=4.00, tau_readout=16.00, tau_feedback=0.50, tau_state=1.00, tau_plasticity=1.00, tau_covariance=24.0, tau_action_field=12.0, delay_steps=4`；学习率 `eta_k=0.90, eta_w=0.55, eta_p=0.75, eta_q=0.70, eta_action=0.35, eta_structure=0.30, eta_self_model=0.45`；衰减 `lambda_k=0.08, lambda_w=0.12, lambda_p=0.10, lambda_q=0.10, lambda_action=0.12, lambda_structure=0.10, lambda_self_model=0.14`；稳定性 `homeostasis_gain=0.16, structural_gain=0.45, target_state_energy=0.80, target_effective_dimension=12.0, open_forcing_gain=0.22, open_drive_gain=0.12, input_drive_gain=0.70, feedback_drive_gain=0.35, softmax_temperature=1.0, epsilon=1e-8`。v3 新增 `output_bias` 与 `B`（输入→输出）是同一场的可塑传导：`lambda_output_bias=0.01, eta_output_bias=0.35, lambda_input_output=0.001, eta_input_output=3.0`。构造时校验 dt ≤ 所有时间常数（否则抛错）。
- 状态初始化（`InverseEntropyField.__init__ :425-474`）：`s[48]`、`u[32]`、`input_context[32]`、`y[16]`、`K[len(time_scales),48,32]`、`W[48,48]`、`P[32,48]`、`Q[16,48]`、`output_bias[16]`、`B[16,32]`、`A[48,16]`、`G[48,48]`、`R[48,48]`；固定随机输入编码 `input_codes` / `task_codes` 从 `rng.normal` 列归一，无预训练权重。`encode_input(idx, task_weights) = normalize(input_codes[:,idx]+task_codes@task_weights)`。
- `_step_kernel`（`:154-419`，numba 可选）每步：先更新 `input_context += dt/tau_context*(feature−context)`、`u += dt/tau_input*(feature−u)`、`y += dt/tau_feedback*(feedback−y)`；`effective_input=0.5(u+context)`；`soft_topology=tanh(G)`，`W_eff=W+structural_gain*tanh(G)/sqrt(state_dim)`；`s += dt/tau_state*(−s+tanh(ΣK_i u + input_lift·u + feedback_lift·y_prev + W_eff s + A action_prev)+homeostasis+open_drive)`；`homeostasis = covariance_drive + energy_drive + diversity_gap*input_open_signal`，`open_drive = gain*diversity_gap*orthogonal_open_drive`（向未占据方向）；`covariance` 用 24-s 指数窗口递推，`effective_dimension=tr(Σ)²/tr(Σ²)`。输出 `p=softmax((Q s+B·u+output_bias)/temperature)` 后按 `rng.random` 采样；预测误差 `u−P s_old`、延迟反馈误差 `feedback−mass*delayed_action`、自模型误差 `(s−s_old)−R s_old`。资格迹用对角近似 `trace_decay=(1−state_factor)+state_factor*activation_deriv*diag(W_eff)`；`K` 每个时间尺度各自 `dt/time_scales[i]` 学习（`-λK+η(delayed_state_error⊗delayed_elig_k + prediction_state_error⊗elig_k_prev + self_model_error⊗elig_k − αK·input_energy)`）；W、G、A、P、Q、B、R、output_bias 均为「比例项−衰减项」固定步长欧拉，无阈值/阶段开关。
- `step` (`:551-553`)=`_step_with_learning_scale(...,1.0)`；`step_frozen` (`:555-563`)=同一 kernel 但 `learning_scale=0`，只冻结慢权重 K/W/P/Q/output_bias/B/A/G/R 的更新，**状态/读出/资格迹/延迟环仍按因果演化**；用于冻结回放，不是第二模型/第二推理分支。
- 诊断与持久化：`metrics()` (`:570-591`) 报告 `prediction_energy/action_energy/output_entropy/self_model_energy/effective_dimension/state_energy/...` 与各权重范数、`soft_topology_mean`；`state_dict()` 深拷贝 36 个数组+RNG bit_generator；`parameter_digest()` 只对 `K,W,P,Q,output_bias,B,A,G,R` 的 float64 连续字节做 SHA-256（`:607-614`）。`save_checkpoint`（`:616-635`）写 schema `inverse-entropy-field-checkpoint/v3` + config + state + digest，写唯一临时文件、flush+fsync、`os.replace` 原子替换；`from_checkpoint`（`:638-653`）校验 schema、必须含 `input_context/input_history/B`、`load_state_dict` 后重算 digest 必须等于保存值，否则 ValueError。
- **验证命令（README:107-118，本卡未重跑）**：`python -m pytest -q tests`（README 自述 **31 项通过**，2026-10-28）；`python experiment.py`；`python corpus_audit.py`；`python corpus_experiment.py`；`python insight_experiment.py`。结果写 `artifacts/`。

## ★ 完成了什么（状态 + 可复算读数）

**已完成的检查（2026-10-28，`README.md:60-66`）**：`py_compile` 五个模块通过；`python -m pytest -q tests` **31 项通过**；小机制流 **3 个随机种子 × 8400 固定积分步**全部数值有限。小机制流的在线交叉熵约从 **2.058–2.063 降到 2.020–2.029**（八类均匀基准 **2.0794**）；**晚段有效维度约 2.33–2.36**（配置目标 16）；软结构强度约 **1.2–1.3×10⁻⁴** ⇒ "结构场已经有连续驱动，但还没有出现明显结构重组"。**"这些事件是反复循环的七个手写提示，不能证明语言学习。"**

**★ 六件"不能确认"的事（`README.md:75-82` 逐字要点）**：学会中文语言；自由生成；冻结后的泛化；长期保持旧行为；**真正的热力学逆熵**；通用智能。⇒ **这张清单本身就是项目最值钱的资产之一：它把"能跑出数字"和"能声称能力"分开了。**

**大语料结果的证据边界（`:84-92`）**：

- `artifacts/corpus/stream_results.json` 是**旧回执**，缺少当前源指纹，**不能代表新增 `B`、`output_bias` 和 v3 checkpoint 边界后的源码**。
- 2026-10-28 启动过一次当前 v3 长流，但**按顿悟验收原则主动停止**：它只覆盖 shell 0/1、不能测长期绑定 ⇒ 只留下 `artifacts/corpus_current_20261028_v3/` 下半截 trace，**没有写 `stream_results.json`，因此不登记为正式能力结果**。
- **真正闭合的是一个有边界的真实语料探针**：`artifacts/corpus_bounded_probe_20261028/result.json` —— 20 万训练步、8 万在线验证步、同一训练现场的 8 万冻结回放。新 `B`/偏置场把助手验证 CE 降到约 **4.1961**，低于该截断集的训练助手边际基线 **4.6709**；冻结回放约 **4.3394**，仍低于边际基线。⇒ **"这证明当前场能承载局部字节结构，不能证明中文或顿悟。"** 128 步自由回接**没有重复 8-gram**，但唯一字节比例约 **0.727**，**仍是高熵字节流**。

**★ 顿悟探针的负结果（`:90`，逐字读数）**：真正的 shell-2/顿悟探针在 `insight_experiment.py`，用一个 `InverseEntropyField`，让同一 cue 经过可变干扰后在共享 query 处回答；训练后复制同一场做冻结未见组合，撤掉反馈，再做四个 cue 的反事实检查。回执 `artifacts/insight_20261028/insight_result.json`：**训练 query 命中率只有 0.0005**，**冻结撤反馈未见组合为 0.0**；shell 0/1 的局部多数类基线 **0.25**、全词表机会 **0.0625**、两标准误机会阈值 **0.0733** —— **模型两者都没有超过**；四个反事实 cue 的输出**都落在同一结束符**，分离度 **1/4**。⇒ **"当前实现没有形成可验证的长期绑定或顿悟候选。"**

**它从 Brain3 学来的验收标准（`:92`）**：**只有在"冻结未见组合 + 反馈后撤 + 反事实分离"同时通过后，才允许把突变称为顿悟。** 参数 digest 改变、局部 CE 下降、状态能量变化和一次训练窗口的跳升**都不够**。

**它从 Brain3 学来的六条边界（`:96`）**：teacher-forced loss 下降 ≠ 自由回应；记忆命中 ≠ 内容进入工作上下文；保存运行时状态 ≠ 参数真正学习；高频复制和不停止可以让总指标看起来正常；tiny 课次只能证明工程闭环；旧 checkpoint 或旧回执不能冒充当前实现结果。

## 坑与教训

1. **"有界探针"是可复用的诚实做法**：与其拿一条覆盖不全的长流当能力结果，不如明确"这次只覆盖 shell 0/1、不能测长期绑定"主动停止，并只登记边界清楚的探针。
2. **四类度量分开记录**（`:98-105`）：`validation_online_prequential`（在线适应）/ `validation_frozen`（参数固定，只让状态与读出演化）/ `free_generation`（采样字节回接为下一输入，报重复 8-gram、唯一字节比例、输出熵）/ `domain_metrics`（按来源分别统计 CE、top-1、输出熵）。**不分开就会把在线适应读成学会了。**
3. **`parameter_digest()` + 原子 `save_checkpoint()`/`from_checkpoint()`** 用来区分"传导场变化了"与"重载后还能复现同一行为"（`:105`）。
4. **旧回执会冒充当前结果**：`stream_results.json` 缺当前源指纹 ⇒ 必须声明"不适用于当前实现"。
5. **结构场强度小 ≠ 没用**：`G` 是直接加进 `W_eff` 的项，所以 `W` 很小时 `G` 仍能改变路径 —— 这条解决了"结构场乘在小 W 上会在数学上失去作用"的问题（`:73`）。

## 待办 / 可清理项

- `artifacts/corpus_current_20261028_v3/` 是**半截 trace**（已声明不登记为正式结果）；**仅建议**保留为"主动停止"的证据，不要当无效数据删。
- `artifacts/corpus/stream_results.json` 是**已声明过期的旧回执** ⇒ 只作历史对照保留（现已逐字进 `code/ext-negentropy/artifacts/corpus/`）；不要拿它代表当前源码。
- 2026-12-18 已全量逐字复制：5 个 py + `tests/` 3 个 + `artifacts/` 176 个 + README/research_findings/requirements（共 190 文件 / 16,334,087 B，SHA256 与原目录一致）。只缺 `__pycache__` 30,987,405 B 与 `.pytest_cache` 3,892 B 的可再生缓存。**原目录已可删**（`deletion_readiness: ready`），删前让 lead 用 `kb.py validate` 确认 `salvaged_code` 路径；本卡不执行任何删除。
- 未读：`corpus_experiment.py`(53,841 B)、`experiment.py`(15,965 B)、`corpus_audit.py`(10,413 B)、`insight_experiment.py`(16,432 B) 的内部逐行；README 的读数/回执足以支撑本卡，但下次改这些实验脚本前要打开源码。

> **删除就绪度口径**：`D:\逆熵` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`ready`** —— 过程/代码/回执已全部逐字进 `code/ext-negentropy/`（190 文件 / 16.33 MB）；原目录无任何未复制技术资产。`what_would_be_lost` 只有可再生缓存与原目录壳体；大语料上游本来未记录。

## ★ 原理（它为什么这么做 / 机制是什么）

**延迟反馈必须靠"时间对齐的信用痕迹"**：反馈在第 t 步到达时，更新用环形缓冲里第 `t-d` 步的动作/状态/读出；资格迹是**局部对角近似**（不是精确 RTRL、也不是完整时间梯度）。并且**只在"冻结未见组合 + 反馈后撤 + 反事实分离"三项同时通过时才允许称之为顿悟**。

## ★ 参考了什么

- **论文（同仓带 DOI 记录）**：`D:/逆熵/research_findings.md:13-17` 逐条 —— **Williams & Zipser 1989**（RTRL，doi:10.1162/neco.1989.1.2.270）、**Sutton 1988**（TD 与后向视图，doi:10.1023/A:1022633531479）、**Bellec et al. 2020**（e-prop，doi:10.1038/s41467-020-17236-y）。
- **该文件的查证限度（逐字）**：其参考文献页与摘要层面可核，**部分页面有付费墙**（`research_findings.md` 的查证限度说明；本卡未逐条复核）。
- **本仓实现与回执**：`D:/逆熵/inverse_entropy_field.py`(29,116 B，已抢救)、`artifacts/corpus_bounded_probe_20261028/result.json`、`artifacts/insight_20261028/insight_result.json`。
- **输入语料上游**：**未记录**（大语料的具体来源未在 README 中登记）。
