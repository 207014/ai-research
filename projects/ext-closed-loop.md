---
id: proj-ext-closed-loop
title: 闭环图纸（通用智能 完整闭环 v1.2）——固定材料上的逆熵连续思维自进化规格书
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "《逆熵连续思维自进化 通用智能·完整闭环图纸》v1.2（2026-11-02，1,385 行 / 76,438 B）：把局部误差的固定材料/局部 credit、智能涌现的资源账、逆熵的单场/延迟、嵌合的 exactly-once 收束为 13 步单主体规格书；只有图纸与 13/13 恒等式自检，无生产实现。原目录 11 文件 284,742 B 已全量逐字复制 ⇒ ready。"
tags: [闭环图纸, 逆熵, 连续思维, 自进化, 局部误差, 规格书, 未实现]
source_paths:
  - D:/闭环
  - D:/闭环/CLOSED_LOOP_BLUEPRINT.md
  - D:/闭环/CLOSED_LOOP_BLUEPRINT_v1.2.md
  - D:/闭环/CLOSED_LOOP_PATCH_v1.1.md
  - D:/闭环/_verify/verify_core.py
  - D:/闭环/_verify/check_blueprint.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "2026-12-18 实读：CLOSED_LOOP_BLUEPRINT.md 的 v1.2 正文关键节（1–540 行全读：§0 资产地图、§1 形式化、§2 连续思维、§3 局部 credit、§4 动作、§5 自进化、§6 通用性、§7 闭环总装；749–1000 行：§8.6 13 步代码、§8.7 捕获/断裂、§8.8 checkpoint；1060–1385 行：§8.9 物理/进化层、§9 验收、§10 追溯、附录 A–G、§11 补丁、结论）；未逐行读 540–749 行的 §8.2–8.5 变量/代码定义与 §8.1 目录树。CLOSED_LOOP_PATCH_v1.1.md 读 P0–P1 段；_verify/verify_core.log 与 check_blueprint.log 全文。未运行验证脚本、未实现/训练（只读整理）。"
deletion_readiness: ready
what_would_be_lost: "无技术内容损失：D:/闭环 实测 11 文件 / 284,742 B 已全部逐字复制到 code/ext-closed-loop/，逐个 SHA256 比对各副本一致。包括 CLOSED_LOOP_BLUEPRINT.md 与 v1.2 副本（各 76,438 B，sha256 187752CE…，两者字节相同）、v1.1 备份 69,045 B（F79F93F0…）、v1.1 补丁 9,380 B（E8B0B915…）及 _verify/ 7 个脚本/日志。删除只会失去原目录及其时间戳（本卡已记）；本目录无生产实现、无模型权重、无外部下载依赖。"
reproduce: "1) 先读 code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT.md §0–§1（本体与总目标）；2) 按 §7.1 的 13 步固定时序实现 §8.6 的代码/配置；3) 实现前按 §9.1 的 14 条+§1.6 I1–I8 做一次集中验收，再按 §9.2 预注册（W=512、T=20000、3 seeds、学习/随机/无动作三对照）做闭环逆熵验收，§9.4 的 V1/V2 只跑一次并如实登记；4) 复核恒等式可看 _verify/verify_core.log（13/13 PASS）与 _verify/check_blueprint.log（11 个代码块 ast.parse、9 块 exec、8 tick 小世界）；本卡未替用户执行。"
salvaged_code:
  - code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT.md
  - code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT_v1.2.md
  - code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT_v1.1_backup.md
  - code/ext-closed-loop/CLOSED_LOOP_PATCH_v1.1.md
  - code/ext-closed-loop/_verify/verify_core.py
  - code/ext-closed-loop/_verify/verify_core.log
  - code/ext-closed-loop/_verify/check_blueprint.py
  - code/ext-closed-loop/_verify/check_blueprint.log
  - code/ext-closed-loop/_verify/patch_v12.py
  - code/ext-closed-loop/_verify/patch_v12_lenient.py
  - code/ext-closed-loop/_verify/section_8_9.md
cleanup_candidate: true
cleanup_reason: "纯规格书+自检脚本 11 文件 284,742 B 已全量逐字复制到 code/ext-closed-loop/（逐个 SHA256 一致），无生产实现、无权重、无外部引用；删除原目录不丢内容。"
references:
  - D:/局部误差/THEORY.md
  - D:/局部误差/docs/CANONICAL_NEURON_SPEC.md
  - D:/智能涌现/CNO_V1_THEORY.md
  - D:/逆熵/inverse_entropy_field.py
  - D:/逆熵/research_findings.md
  - D:/嵌合/README.md
  - D:/嵌合/docs/B0方案书.md
  - D:/贝叶斯大脑/docs/BRAIN3_ARCHITECTURE.md
  - D:/知识库/SCHEMA.md
relations:
  - type: derived_from
    target: proj-ext-local-error
    evidence: "D:/闭环/CLOSED_LOOP_BLUEPRINT.md §0 资产地图：D:\\局部误差\\THEORY.md §40.45–§40.59 + docs\\CANONICAL_NEURON_SPEC.md 提供固定材料本体、polar/nematic、捕获/断裂、遗传/选择、固定材料神经场、局部 credit、资源账 → 本文 §1/§3/§4/§5/§8；§7.4 也列「局部 credit/锥流/遗传 ← D:\\局部误差 §40.45–§40.59」"
  - type: derived_from
    target: proj-ext-negentropy
    evidence: "D:/闭环/CLOSED_LOOP_BLUEPRINT.md §0 资产地图：D:\\逆熵（inverse_entropy_field.py、research_findings.md）提供单场连续动力学、延迟信用、结构场、三类熵区分、闭环逆熵度量 → 本文 §2/§1.4/§9.2；§7.4 又回到「单场连续动力学 InverseEntropyField」"
  - type: derived_from
    target: proj-ext-emergence
    evidence: "D:/闭环/CLOSED_LOOP_BLUEPRINT.md §0 资产地图：D:\\智能涌现\\CNO_V1_THEORY.md 提供组织熵 O、work/热账、计算吞吐、能量闭合式、验收边界 → 本文 §1.5/§6.4/§9；§7.4 说复用四 reservoir 闭合式与计算付 work、不复用 microcode"
  - type: depends_on
    target: proj-ext-hem
    evidence: "D:/闭环/CLOSED_LOOP_BLUEPRINT.md §8.8 checkpoint（exactly-once 协议）[冻结]：「规则（来自 D:\\嵌合 B0，逐条照抄）」——meta 九条校验、内容校验 slot、event_seq 严格递增、原子轮换、genesis fail-closed；§7.4 也把 exactly-once 与恢复列为直接复用 D:\\嵌合 B0"
  - type: depends_on
    target: proj-ext-bayesian-brain
    evidence: "D:/闭环/CLOSED_LOOP_BLUEPRINT.md §0 资产地图把 D:\\贝叶斯大脑 与知识库并列为「已踩过的坑、被推翻的声称、exactly-once 恢复协议、验收纪律」资产；§9.3 失败模式表 F1/F8/F9 引用 Brain3 的 teacher-forced loss≠自由生成、checkpoint 覆盖丢最好结果等教训"
---

## 是什么

`D:\闭环` 是 **《逆熵连续思维自进化通用智能 · 完整闭环图纸》v1.2**（2026-11-02，权威版本；`CLOSED_LOOP_BLUEPRINT.md` 76,438 B / 1,385 行，和 `CLOSED_LOOP_BLUEPRINT_v1.2.md` **字节相同**，sha256 `187752CE…`）。它是一份**可实现规格书**，不是已实现系统：`版本：v1.2（2026-11-02，权威版；含 v1.1 合取基补丁 + 复核阻断项修复，见附录 F）`、`定位：可实现规格书。照着本文件逐节实现，不需要再做机制探索；每一节给符号、方程、常数、代码、验收判据。` 全文用四类标签 `[冻结]`（既有资产已成立）、`[推导]`、`[图纸定义]`（工程约定，写死不再调参）、`[缺口]`（无依据，不许假设填）。**它本身没有生产代码/模型/权重**；`_verify/` 只有自检脚本与日志。

**资产地图（§0）**：它「不是新理论，而是把四条既有资产线闭合成一个主体」——`D:\局部误差\THEORY.md §40.45–§40.59 + docs/CANONICAL_NEURON_SPEC.md`（固定材料本体、polar/nematic、捕获/断裂、遗传/选择、神经场、局部 credit、资源账 → §1/§3/§4/§5/§8）；`D:\智能涌现\CNO_V1_THEORY.md`（组织熵 O、work/热账、计算吞吐、能量闭合式、验收边界 → §1.5/§6.4/§9）；`D:\逆熵`（单场连续动力学、延迟信用、结构场、三类熵区分、闭环逆熵度量 → §2/§1.4/§9.2）；`D:\知识库` + `D:\贝叶斯大脑` + `D:\嵌合`（踩过的坑、被推翻声称、exactly-once 恢复协议、验收纪律 → §6/§8.5/§9.3）。组装三原则：①单一本体（只有一个固定材料世界 `MaterialWorld`，身体/神经/动作/遗传/选择都是同一批材料的局部组织态，无第二套 Cell/Agent/Policy）；②无免费项（思维/存储/塑形/移动/复制/修复都从局部 `e_i` 扣、记入耗散 `D_i`，`e_i=0` 时速率精确为 0）；③无中央旁路（无全局 readout/global loss/BPTT/replay/外部 GA/component router；跨材料通信只乘普通物理接触核 `k_ij`）。

## ★ 原理（它为什么这么做 / 机制是什么）

**本体与目标（§1）**：固定材料数 `N_mat`（世界创建时定死）；材料 `i` 有 `x_i∈R², v_i, e_i≥0, D_i≥0`；body = ordinary compact-support 交互图的连通分量（只读诊断，动力学从不读 component id）。接触核 `k_ij=(1−(r_ij/r_c)²)² (r_ij<r_c)，否则 0`。材料还持 `(m_i,p_i)∈L={m≥‖p‖}` polar 一阶矩、`S_i∈Sym_+²` nematic 二阶矩、`(h_i,z_i)` 遗传程序态（`0≤h≤1, |z_k|≤h`）、`H_i∈[-1,1]^8` 连续思维态、`A0_i,AN_i,AC_i,P_i,M_i` 有符号组织系数（每个 `(s,a)`，`s≥|a|` 是占用组织量、`a` 是有效系数）、`c_i` 本步 motor descriptor、`o_i∈[-1,1]^4` 局部观测。总目标 `F_total=Σ_i F_i`，`F_i = 1/2‖o_hat_i−o_i^+‖² + 1/2‖H_i−H_i^-‖²_{Σ^-1} + κ_sΣs + m_aφ(e_i)(1/d)‖H_i‖²`；**它不是反传 loss**，只是记账与验收对象；实现用逐材料、逐系数的 §3 精确一拍局部 credit 下降 `F_i`。

**连续思维（§2）**：预测相先发生、不读新感觉：`N_i=Σ_{j≠i}k_ij H_j`，`u_i^- = A0_i H_i + AN_i N_i + AC_i:(H_i⊗c_i)+b_i（b_i=0）`；`H_i^- = βH_i+(1−β)φ(e_i)tanh(u_i^-)`，`β=exp(−dt/τ_H)`、`dt=1/16、τ_H=1 ⇒ β≈0.9394`。新观测到后才有后验 `u_i^post = A0 H^- + AN N^- + AC:(H^-⊗c)+B0 o^+`、`H_i^+ = βH^- +(1−β)φ(e_i)tanh(u^post)`，`B0=[I4;0_4]`（4×8 满列秩）；**`o` 绝不进预测相，`c` 绝不进 sensory receptor**（A123 因果分离）。cube 不变性：`|tanh|≤1、0≤φ≤1` ⇒ `|H^-|≤β+(1−β)=1`（与系数大小无关）。`e=0 ⇒ φ=0 ⇒ H` 按 β 衰减，不清零、不 reset；只有 `e=0` 才允许衰减到 0。"思维不停"判据是每 tick 预测相执行且 `F_i(t+dt)≤F_i(t)+1e-9`；连续 K=64 tick 不降且 H 到边界记 attractor，不是停机。体容量 `dim H_C=8|C|` 随捕获/断裂自动变化，无 `grow()/split()`。
**局部信用（§3，A123 在固定材料上的局部化）**：`o_hat_i=tanh(P_i H_i^-)`，`L_i=1/2‖o_hat−o^+‖²`，`r_i=(o_hat−o^+)(1−o_hat²)`；**credit 必须用 `H^-` 不是 H**：`g_P=-r H^-`（误用 H 会偏 `1/β≈1.065` 倍、实测相对误差 4.9e-2→用 H^- 2.3e-10）、`δ_i=(P_i^T r_i)(1−β)φ(e)(1−tanh²(u^-))`、`g_A0=-δH^-`、`g_AN=-δN^-`、`g_AC=-δ H^- c`。零连接出生：`(s,a)` 在 L1 切锥上投影 `v=Π_T(0,g)`（闭式 5 分支，实测与数值最优 gap=0），`(s,a)_dot=μ_syn φ(e) v`，`μ_syn=1/100`；`e` 同时扣 store `κ_s μ φ v_s` 与 plast `κ_s μ φ |v_a|`、耗散同样记。严格时序：预测→后验→motor 提议→实际 polar 命令并形成 corollary→下一 tick 的预测用 corollary；不许先读感觉再预测/命令进受体/真值进核心。因 `L_i` 只依赖自己的 `P_i,H_i^-,o_i^+`，跨材料只经 `k_ij H_j`，所以一拍 local credit 是精确梯度，**不需要 BPTT/全局 CE**（但不是全时间梯度）。
**动作/身体（§4）**：`y_i=M_iH_i+ξ_i`、`c_i=y_i/(1+‖y_i‖)`；`(m,p)_eff=(m,p)_persistent+(m,p)_probe+(m,p)_cmd`，probe 为独立均匀 `q=a_probe u`、`v~U(S¹)` 并保证 `e_2=e−κ_s q−κ_s m_cmd≥0`；只有一条 polar traction law（`t=active_force_scale·φ(e)·p_eff`、`τ_v v_dot=t−drag v`）和 nematic `S_i`，无第二套 actuator。**连续身体 = 神经身体**：物理接触核同时是唯一跨材料神经边；机械切 ⇒ 神经切（`k_ij=0` 则神经项与 credit 精确 0）。捕获/断裂是普通 compact-support 图自动事件（有 closed-form witness / polar bridge theorem），无软件回调。
**自进化（§5）**：每材料带 `(h_i,z_i)`（`0≤h≤1`、`|z_k|≤h`）；`T_h=Σ_{j≠i}k_ij h_j`、`c_i=ν_g φ(e_i)(1−h_i)`、`h_dot=c_iT_h−λ_org[1−φ]h_i`，`z` 同式；复制付真实 `κ_s c_i T_h`。变异=box-cone mutation probe（有完整方向覆盖）；选择=真实资源后果（无外部 fitness ranking/population manager）。**no-answer theorem**：8 维 genome 只通过唯一 exp decoder 进入正标量系数（`τ_H, e_half, α_act, ν_probe, τ_probe, β_A, μ_plus, μ_minus`），禁止直接进 additive H bias/predictor logit/motor descriptor/sensory channel；所以 H=0、somatic=0、观测=0 时预测必 0，与 z 无关。周转 `λ_org=m_a/κ_s=1/40`；`e=0` 时组织态按 exp 连续退相，无 dead/reset。
**边界（§6/§9.5）**：通用性必要条件=冻结重放 + 反事实分离 + 可识别性预检；**不能声称**中文语言、自由生成、泛化到未见任务族、热力学逆熵、通用智能；「通用性」只按 §6.3 三条，「逆熵」只按 §9.2 三组对照，「自进化」只按 §5 物理选择。任何「完成/学会/能力」声明必须同时给判据与三组/三条对照，缺一不作数。

## ★ 怎么实现（方法、命令、参数、阈值）

**目录/模块（§8.1）**：`dnl/{cfg.py, world.py, neural.py, life.py, genome.py, resources.py, checkpoint.py, tests/}`，单文件可运行版可直接照 §8.2–§8.6。**固定常数（附录 B）**：`kappa_s=4, e_half=1, active_force_scale=1, maintenance_rate=0.1, probe_max=0.2, probe_attempt_rate=1, probe_mean_lifetime=1, credit_gain=0.05, growth_mobility=0.01, removal_mobility=0.01, lambda_org=1/40, d=8, m_o=4, d_g=8, hidden_tau=1, drag=1, r_c=1.25, 最大拉伸力=6, 压缩刚度=96, dt=1/16`；全部常数只许出现在 `Cfg`（禁止魔法数）。`Cfg` 还须有 `tau_reward_baseline=10`、`tau_obs` 等（§11.5 J2/J3）。
**13 步 `step()` 严格顺序（§7.1；§8.6 定稿版可逐行对照）**：
```
1 感知采样 o_i(t) ← 物理量（不注入外部真值）
2 预测相 H^- = βH + (1−β)φ(e)tanh(u)，u = A0H + AN·N + AC:(H⊗c) + Q:(H⊗H)（Q 后被 §11.1 降级）
3 后验相 H^+ = βH^- + (1−β)φ(e)tanh(u + B0 o)
4 局部 credit r,δ,g_P,g_A0,g_AN,g_AC,g_Q（用 H^-/N^-）
5 动作 y=M H^+ + ξ；c=y/(1+‖y‖)；从 e 扣 command 本金
6 probe 出生：无偏 (u,v) 采样、扣本金；到期只退本身本金
7 资源输运（源/流失+邻域浓度差；先于力学）
8 力学：t=φ(e)p_eff + F_coh + F_nem；v=合力/drag；x+=v dt；付 drag‖v‖²
9 周转：S/polar/(h,z)/(s,a)/H 的 -λ_org[1−φ] 与 repair 分账
10 遗传：h_dot=cT_h−λ[1−φ]h，z 同；复制付 κ_s c T_h
11 塑性：每条 (s,a) 走 L1 切锥流；store/plastic 分账
12 结算断言：e≥0（否则整步拒绝不 clip）；cube/锥/账本残差断言
13 捕获/断裂诊断（只读连通分量）；每 N tick 原子 checkpoint
```
**增量修正（v1.1 §11 + v1.2 附录 F）**：
- 合取项：原 `u+=Q:(H⊗H)` 的 `g_Q=-δH_rH_s` 是 `|H|²` 二阶小量（实测 H~5e-3 时与线性 g 幅度 200:1、平衡点 |a*|=0.0125δ vs 需 |a|~1/|H|²=4e4 差 6 个数量级）。v1.1 改为可观测坐标 `τ←τ+(dt/tau_obs)(o−τ)`、`B=τ⊗o`（16 个特征）、`o_hat=tanh(P·[H^-;flatten(B)])`、`P` 宽度 `d+m_o²=8+16=24`、`g_P[a,8+4(k−1)+l]=−r[a]τ_k o_l`（|g|≤|r|）；**Q 降级为诊断项**；`|g_conj|≥|r|min(1,|τ_k||o_l|)`（不乘 |H|²）是 J1 断言。
- 周转守恒：旧 `X(1−a)` 一阶拆分产生 2.10e-2 漂移（a=1.5625e-3，a²/2≈1.22e-6/步×2000）；v1.1 改为 `a=λ_org(1−φ)dt; X'=X exp(−a); Δ_org=κ_s(X−X')` 成对记 D、repair `e−=κ_sλ_orgφXdt` 成对记 D ⇒ `Δ(e+κ_sΣX+D)=0` 逐笔精确（J4）。
- 其他 v1.2 修正（附录 F，12 条）：AC 前向补回 `H[s]`、周转补 dt 并 exp + 成对记账、复制成本按实际 h 增量付（clip 不付费）、`T_h` 明确 Σ_{j≠i} 不含 self、周转覆盖全部 (s,a)+polar+h、assert 补 PSD/`s≥|a|`/J1/J2/J3、有限步长锥回投（a 越界补 s 并按 store 付资源）、step() 返回逐材料 L（不给全局标量）、资源输运先于力学且 probe 出生乘 φ(e)、补 §8.9 物理/进化层、D_dot 与 e_dot 一致化、§8.8 恢复协议补成 8 条（meta 九校验、fail-closed 41/44）。
- 阈值/断言（§9.1）：实现后训练前一次集中验收 14 条（canonical import 不依赖 DivisionLocalErrorField；无 `_divide_once/split_accumulator/parent_of/parent clone`；跨材料项严格乘 contact kernel；physical cut ⇒ 跨 body neural Jacobian exact 0；polar/nematic/genome/synapse temporary+turnover 守恒；锥正向不变；e=0 边界 debit 0；local prediction credit 与 corollary 时序；motor-biased command 不污染 unbiased estimator；无 global readout/fitness/replay/BPTT/world-truth；J1 合取幅度；J2 信用寿命 `τ_A ≥ k_max·dt/ln(|μ|/(2σ_μ))`；J3 选择/基线 `η_z ≥ 2γσ_probe/(|Â|τ_probe)`、`τ_r̄ ≥ 10τ_probe`；J4 逐笔周转守恒）。外加不变量 I1–I8。
- **预注册验收（§9.2）**：`e_t=-log p(o_{t+1}|S_t,a_t)`，`D_W=(e_{t-W+1}-e_t)/(W-1)`，`eta=(e_start-e_end)/(steps×cost)`；**W=512、T=20000 tick、seeds=3**；三组对照=学习/随机动作/无动作（同世界同初始化）；只有当学习组 eta 显著>0 且 95% CI 不含 0、随机和无动作组均不显著为正，才称「闭环逆熵行为」，否则只登记机制层；e_t 是代理度量，不是热力学熵。§9.4 V1（k=2,3,4 奇偶；k≥3 级联学习性为缺口、不预设通过）与 V2（无 replay 保持 10000 tick）**只跑一次**。
- **代码骨架/关键函数**：`DigitalNeuralLife.__init__` 分配 x,v,e,D,polar_m/p,probe/command, S,h,z,H,c,o,tau,A0,AN,AC,Q,P,M（全为 `(s,a)` 对）；`_sense()` 由 φ(e)、contact 密度、资源梯度、速度生成 4 通道 `o`；`_neural(o,k)` 做预测/后验/credit；`_motor(Hp)` 退上拍本金→`y=M Hp+0.05 noise`→`c=y/(1+‖y‖)`→原子扣 command 本金→probe 到期退本金/Bernoulli 出生；`_mechanics(k)` 用 `p_eff=polar_p+probe_p+cmd_p` 算 v、x、drag work；step 后段做 inflow/outflow、exp 周转、遗传、塑性、结算断言。完整可抄代码在 `code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT.md` §8.2–§8.9（已逐字复制）。**注意**：这仍是图纸中的代码；没有 `dnl/` 生产实现、没有模型权重、没有训练结果。
- **checkpoint（§8.8）**：来自嵌合 B0 的 exactly-once 协议：meta 九条校验（schema/generation/event_seq/payload_bytes/payload_sha256/organism_id/committed/previous_sha256/+slot digest）、启动按内容校验全部 slot（不信最新文件名）、坏 slot 写 `CHECKPOINT_REJECTED` 带 reason、有效 slot 的 event_seq 严格递增、覆盖最旧 slot 写 `.slot.tmp`→双 fsync→重读校验→旧目录原子挪 `.slot.old`→换新→删旧、genesis 必须有 `genesis_intent.json` 否则退出 41；每一步断言 I1–I8。
- **物理层（§8.9）**：cohesive/nematic 力、polar/nematic/genome/motor 的 exact local probe 估计量、`decode_genome(z,cfg)` 唯一 exp decoder（`tau_h=cfg.tau_h*exp(z0)` 等 8 项，`|z|≤1 ⇒ θ∈[θ0/e,eθ0]`、`beta_A<3/20`）、选择只在诊断里算 `x_ell` 与 `r_ell`，**动力学从不读 `r_ell`**。

## ★ 参考了什么

- **四条母资产（蓝图 §0 原文；本卡已实读对应 docs）**：`D:/局部误差/THEORY.md`（§40.45–§40.59）与其 `docs/CANONICAL_NEURON_SPEC.md`；`D:/智能涌现/CNO_V1_THEORY.md`；`D:/逆熵/inverse_entropy_field.py`、`research_findings.md`；`D:/嵌合/README.md`、`docs/B0方案书.md`。
- **验收纪律/失败教训**：`D:/贝叶斯大脑/docs/BRAIN3_ARCHITECTURE.md`、`D:/知识库/SCHEMA.md`、`D:/知识库` 的 `ws-continuous-field.md`、`ws-brain3-local-credit-cannot-build-conjunction`、`ext-measurement-protocol-v1` 等（§10 资产追溯表列）。
- **v1.1 补丁**：`D:/闭环/CLOSED_LOOP_PATCH_v1.1.md`（9,380 B）—— 四缺陷推导闭合，原文说「全部为推理与既有实测读数，不含新实验」。
- **论文/外部仓库**：**未记录**；§10 的追溯全部指向本地资产，没有 DOI/URL。
- **本卡依据的实测日志**：`D:/闭环/_verify/verify_core.log`（13/13 PASS）与 `check_blueprint.log`（4 PASS）；均已复制到 `code/ext-closed-loop/_verify/`。

## ★ 完成了什么（状态 + 可复算读数）

**文档状态**：只有图纸，无生产实现/无模型/无权重/无仓库训练。`D:\闭环` 实测 **11 文件 / 284,742 B**：`CLOSED_LOOP_BLUEPRINT.md` 与 `_v1.2.md` 各 **76,438 B** 且 SHA256 同为 `187752CE8497724011CB75A4ACACF39F679496F08B8E08B1D28F64758C1A8650`；`_v1.1_backup.md` 69,045 B（F79F93F0…）；`CLOSED_LOOP_PATCH_v1.1.md` 9,380 B（E8B0B915…）；`_verify/` 7 个文件（verify_core.py 14,039 B、check_blueprint.py 3,106 B、patch_v12.py 22,278 B、patch_v12_lenient.py 7,715 B、section_8_9.md 4,268 B、verify_core.log 1,800 B、check_blueprint.log 235 B）。**已全量逐字复制到 `code/ext-closed-loop/`（11/11，逐个 SHA256 一致，本卡复核）**。
**既有自检读数（日志为原文，本卡没有重跑）**：
- `_verify/verify_core.log`：**13/13 ok=true**，包括 P credit 用 H^- 与中心差分 `max_rel_err=2.322e-10`、δ 对 ∂L/∂u `3.855e-11`、A0/AN exact credit `6.035e-11`、L1 切锥投影闭式 gap `0.000e+00`、`e+κ_s s+D` 逐笔守恒 `3.553e-15`、cube 正向不变 `max|H|=0.988907`、Lorentz/PSD 锥加法封闭 margin 0、E[Y_s]=g_s / E[Y_a]=g_a MC（Ys 0.6779±0.1883 vs 0.7；Ya −1.3075±0.0951 vs −1.3）、θ∈[θ0/e,eθ0] 且 `β_A<3/20`（max 0.135914<0.15）、λ_org=0.025/μ=0.01/P_think≤m_a、κ_sΣs≤E_total 构造例 86≤100（及翻倍反例 172>100）、合取项 Q 的 cube 与 credit 1.795e-10。
- `_verify/check_blueprint.log`：4 行 PASS——全部 Python 代码块 `ast.parse`（blocks=11）、标题结构（headings=79）、关键块 exec 无异常（9 块）、小世界 8 tick 运行有限且 I1/I3 成立（`L_last=0.82174, max|H|=0.20936, min_e=1.5551`）。只证明纸面代码能解析/小跑，不等于训练或能力。
**已知缺口（蓝图自己登记，不许被「v1.2」冲掉）**：附录 E 的 G1–G8、G13、G14 仍列（G1 `digital_neural_life.py` 用 `genome_bias()=z` 直接加进 preactivation，无 exp decoder；G2 `AN` 仍 pair-indexed O(N²d²)；G3 缺物理观测生成器；G4 无积分器；G5 冻结范围口径；G6 无 replay 长期保持未证；G7 k≥3 合取学习性未证；G8 通用性无正证据；G13 `Th=h+contact@h` 含 self；G14 §8.6 未覆盖物理层/§8.9 补）；§11.6 另记 G9–G12 与 G7 收窄（G9 合取信用被 l1 压死→τ⊗o 替换；G10 信用寿命下界；G11 选择/探索/基线不等式；G12 turnover 守恒→exp）。**G1/G2 在 11-02 的 canonical 代码仍可复核**（`digital_neural_life.py:1189` 的 `+ self.genome_bias()` 与 `:335-344` 的 `AN_s (n,n,8,8)`）；这说明蓝图不是现状的完成报告，而是待实现规格。**不得把本图纸称为已实现、已训练、已过 §9.2 验收、已达成 通用智能**。

## 到哪一步（事实层）

- 无 git 仓库、无 README、无模型权重；仅有 4 个 Markdown 与 7 个 `_verify` 脚本/日志（11 文件）。
- `CLOSED_LOOP_PATCH_v1.1.md` 是 v1.1 补丁不是第二图纸（原文声明「用法：按 §P 的落点并入主图纸…并入后主图纸即为 v1.1」）；v1.2 已把补丁内容真正并入（正文 §11 + 附录 F）。
- 该图纸可复用于实现 `dnl/`，但 `D:\闭环` 本身未被引用为已实现代码；蓝图 §8.6/§8.9 的伪代码只经 `ast.parse`/小世界 8 tick 检查，不是完整运行验证。`D:\局部误差\docs\PROJECT_ROADMAP.md`（11-02）当前 gate 是 §41 最终静态审计，明文禁止实现/训练；本图纸 §9 的先验验收尚未启动。

## 关键代码（自足性）

完整单文件版在 `code/ext-closed-loop/CLOSED_LOOP_BLUEPRINT.md` §8.6（13 步 `DigitalNeuralLife.step()`，含 `_sense/_neural/_motor/_mechanics/_plastic` 与 `assert_invariants`）与 §8.9（物理/进化层）。本卡只内联最关键的 1 拍局部 credit 口径（演示）：

```python
# 来自 §3.2 / §8.6（c 为 corollary，Hm 为预测相之后的 H^-，r 用 Hm）
pred = np.tanh(np.einsum("ncr,nr->nc", P, Xb))   # Xb = [Hm ; flatten(tau⊗o)]
r = (pred - o) * (1.0 - pred ** 2)
gP = -np.einsum("nc,nr->ncr", r, Xb)
delta = np.einsum("ncr,nc->nr", P, r)[:, :d] * (1 - beta) * phi[:, None] * (1 - np.tanh(u) ** 2)
gA0 = -np.einsum("nr,ns->nrs", delta, H)          # H 为进入预测相的 H（作 H_before）
gAN = -np.einsum("nr,ns->nrs", delta, N)          # N = k @ H
```

（`l1_tangent` 闭式投影 5 分支见 §3.3/§8.6；`Q:(H⊗H)` 已降级为诊断，生产用 §11.1 的 `τ⊗o` 可观测合取基。完整代码逐字复制，不在此二次改写。）

## 坑与教训

1. **「表示性 = 学习性」是假的**：`Q:(H⊗H)` 导数对（1.96e-10）但当 H~5e-3 时信用被 |H|² 压到 200:1、差 6 个数量级 ⇒ 必须换成有界可观测坐标 `τ⊗o`（§11.1）。
2. **用错 `H` vs `H^-`** 会把 credit 偏 ~1.065 倍：实测 4.9e-2 相对误差、改对后 2.3e-10。理论口径必须用真实计算核。
3. **一阶拆分破坏守恒**：`X(1−a)` 造成 2000 tick 漂移 2.10e-2；改 `exp(−a)` + 成对记账后逐笔残差 3.55e-15。任何收益率拆分先验证账能闭合。
4. **「读得懂代码」不等于「能做出决定」**：蓝图 §1.1 记录大量已否决路线（MoE、多模型、第二答案网络、用更多 tick 等同更聪明…）——先读理由和数字，不要重提。
5. **濒临的已知缺口（G1–G14）是明文**：不要把 v1.2 的漂亮自检当作生产实现；§9.3 失败模式表 F1–F10 必须逐项防空（如 teacher-forced loss↓≠自由生成、参数 digest 变化≠学会、单一聚合指标掩盖失败、重复呈现灌水、tanh 饱和坍缩）。
6. **管线只验了纸面**：`check_blueprint.py` 只 `ast.parse`+9 块 exec+8 tick 小世界；它没有训练、没有 §9.2 的 20000×3 seed 三组对照、没有验证所有实现。**删除就绪 ≠ 能力就绪**。

## 待办 / 可清理项

- **原目录可清理**（`cleanup_candidate: true`）：`D:\闭环` 11 文件 284,742 B 已 100% 逐字复制到 `code/ext-closed-loop/`（逐个 sha256 一致），删只丢原目录壳体与时间戳；本卡不执行删除。删前让 lead 的 `kb.py validate` 确认路径。
- 若要推进图纸：按 §0–§1 读起，再 §7 时序实现 §8 代码，最后 §9 一次集中验收；**在实现前先修 §附录 E 的 G1/G2 等已知源码缺口**，并按 `PROJECT_ROADMAP.md` 11-02 的 A124 §41 当前 gate（禁止实现/训练）取得授权后再动，不能以本图纸绕过现行 theory gate。
- 未读全文：§8.2–§8.5（540–749 行）的逐行代码/变量定义没有在本卡读；本卡用到的常数来自附录 B 与 §8.6；重建前应按需读 `CLOSED_LOOP_BLUEPRINT.md` 对应节。
