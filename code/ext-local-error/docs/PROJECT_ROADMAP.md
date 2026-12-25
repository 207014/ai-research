# 唯一项目表（只更新此表）

> **本文件是局部误差项目唯一状态表。**
>
> 以后项目状态、证据、边界、下一 gate，只更新本表。
> 其他文档只作为历史、证据或临时协议，不再维护项目进度；不得新建第二张项目表。

更新时间：2026-11-02

| 主线 | 状态 | 已证证据 | 当前边界 | 下一 gate |
|---|---|---|---|---|
| 神经元机制：电导突触、连续 H、数字优势 | 组件已证 | `reports/v5_reachability_acceptance.json`：电导可当顺序记忆；输入迹单独不够；`reports/v5_crossturn_precheck.json`：H 可分、checkpoint 精确 | `W_c` 异质性必要性未证；只在低秩任务里测过 | 不追单点消融；机制证据已够，转入连续学习 |
| 连续时间线：ThinkState、跨 turn 状态、checkpoint | 已证（小任务） | `reports/v5_crossturn_acceptance.json`：3/3，seen/heldout=1.0；reset=0.25；checkpoint diff=0；`reports/v5_canonical_thinkstate.json`：A-E 通过 | 4 类、2 turn、5 万 episode；不是通用连续思维 | 更长 turn / 多段延迟，先理论 |
| 局部学习：延迟顺序记忆、弱初始化、直接相加读出 | 已证（first cue） | `reports/v5_reachability_acceptance.json`：3/3，first-cue seen/heldout=1.0 | second-cue 规则在旧 split 上 held=0；已定位为训练 split 可识别性失败，不是表示失败 | 6-cue 可识别 split 已计算；还差局部学习泛化见证，理论未全过 |
| 连续学习 / 抗遗忘 / 逆熵 | 未证 | 高斯 MI 估计器已作废（5.31/6.06 bits > log2(5)）；一步梯度/一次 loss 不能证明 | 离线 toy 上继续加证明没有意义 | 停止 toy 证明；转入闭环轨迹逆熵 |
| 闭环逆熵度量（代理，不是热力学熵） | 理论定义中 | `e_t=-log p(o_{t+1}|S_t,a_t)`；滑动窗口斜率 `D=(e_{t-W+1}-e_t)/(W-1)`；算力归一 `cost_gain=(e_start-e_end)/(步数×每步成本)` | 当前无动作接口；指标不可跑 | 预注册 W/T/seeds/阈值 + 冻结/随机动作/无动作对照 |
| 最小世界 / 动作观测模型 | 通道分离：几何必需 | 40 tick 观测单独翻 7/9 慢维；|u_c| 0.605~4.019，单通道 40 tick 驱动 2.38~7.14；掩码测试跨实例取 R/tau | 不剪观测通路，慢维必被观测翻；掩码需同实例派生 | 在同一个 field 上生成掩码并断言，再 credit |
| 进化 / 发育搜索 | **旧路线已被 A124 §41 取代** | 旧“外部小种群+R/tau 搜索”不再是 canonical；A124 改为 material-local bounded causal variation + physical differential reproduction | 不再建立 16–64 外部 population manager，也不再把外部 task score 当 fitness | 只随 A124 唯一 gate 推进；本行不再单独开实现/实验 |
| 通道分离 / 手掩码 | 仅几何存在性，不是 canonical | 慢维观测通道=0、快维动作通道=0；同 field 派生+断言；|T u_a|>u_c(R)>|T u_o| | 手掩码=手写细胞类型，不能算 credit 通过 | 只做一次几何验证；canonical 无掩码 credit 另记 |
| canonical credit（感觉 / 传出副本分离） | A123 理论通过，待实现 | `THEORY.md`：旧时序错位与发育真值泄漏由源码直接证明；additive action input 对双稳 belief 翻转数学不可能；`R_eff(c)=R+Σc_qR_cor[q]` 对 1-bit 与 8-state transition 有构造性充分证明；一拍 CE 梯度给出 `ΔR_cor∝-δ·H·c`，零连接无共现自锁 | canonical 源码仍把 `m_in=input+action`；旧 `A/Q_int/M_int/begin_toggle` 仍可绕过状态转移；尚未完成 24 项反事实身份验收 | 实现 A123：input_dim 固定 4、感觉与 corollary 张量分离、R_cor 一拍局部 credit、预测只从 predicted state 读出；仅跑一次 24 项因果验收，不跑 50000 |
| 读出身份证 | A123 重定义 | 预测必须是 `S_t --c_t--> S^-_{t+1} -> P(o_{t+1})`；动作不得直接进入 logits；世界真值 `w/z` 不得进入 core | 旧 direct-action/readout interaction 仍在源码 | A123 canonical 禁用旧 shortcut，通用 G 只读 predicted state |
| 逐维输入结构 | A109 诊断完成；canonical ΔE 未通过 | `reports/v5_m_alignment_diagnostic.json`：24/24 `(b,z,a)` 矩阵通过；Q/M 公式与梯度、pre-action `H_prev` 时序、逐维 toggle 诊断通过；真实驱动与隐藏响应分列；`reports/v5_delta_e.json`：唯一 `TRAIN=50000` 结果 | 诊断契约成立不等于 z 已长期可靠形成、b*z 选择性已学会或 canonical 已收敛；第八慢维未在 40 tick 内翻转；canonical `delta_ratio=.2402968<.25` 且 `sanity_marg=false`，验收失败；历史 certificate 不可迁移 | 保留失败边界；后续若推进须另行注册，不在 A109 内调参或重跑 |
| 动作闭环 | **旧外部 policy 路线已被 A124 §41 取代** | action = 同一 local polar material order；`M H` 与 isotropic exploration 形成 physical command，corollary 为同一事件的内部副本 | 不再实现第二套 `π_φ(a|S)` policy API 或外部 RL action channel | 只随 A124 canonical 根实现推进 |
| 价值 / 驱力 | **不设独立全局 value/reward 模块** | A124 §41.4 用 local operating-resource utility 的 finite-lifetime causal consequence；selection 来自 differential physical reproduction | 禁止外部 task reward / global fitness 注入生命 core | 高阶目标只能由局部预测、资源后果与进化动力学自己形成 |
| 通用智能 / 逆熵连续思维 | 长期目标，未证 | 只有组件级证据 | 不能从 4 类任务外推 通用智能 | 按上面 gate 逐级推进，不跨级宣称 |
| 数字神经生命统一体（A124） | **最终训练前理论静态反证审计中；尚未 PASSED，尚未授权实现/训练。** §41 已关闭开放代谢、真 blank、bounded causal credit、paid directional neural matter 等根矛盾；当前只剩把“真实 reproduction”与“单纯 scission/re-contact 拓扑振荡”严格分开并完成最终闭环审计 | THEORY §41：`E_store+D=E0+P_in t`；finite-horizon no-blowup；`r_*=m_a=1/10`、`psi(r)=r/(r_*+|r|)` 逐样本 bounded lifetime credit；`h phi(e)` unified living gate；one-node `J=IK/(lambda+K)` exact；blank charging；directional contact exact left/right decomposition；§40.47 capture 与 §40.64 scission lemmas 保留 | **训练与实现都继续禁止。** 当前 §41.8 的 repeated topology cycle 不能冒充完整代际 reproduction theorem；最终静态审计未结束前不得把理论标成通过。源码仍有旧 finite-source/reverse-exchange/h=0 physiology 等冲突路径 | **当前唯一 gate：完成 §41 最终静态反证审计并闭合真实 reproduction/evolution cycle。** 期间不运行程序、不做 morphology/task 测试、不修改实现；理论全链同时自洽后才进入一次性 canonical 根实现 |

## 当前唯一动作

```text
A124：完成 THEORY.md §41 最终静态反证审计；当前禁止实现。

只有最终 reproduction/evolution 闭环与全部 §41 方程同时自洽后，才冻结理论并进入一次性 canonical 根替换实现。

实现必须一次闭合：
  1. fixed N_mat：body 只由 ordinary compact-support graph 的连通分量事后定义。
  2. open metabolism：固定空间 source density；environment nutrient -> internal e 单向守恒捕获；无 global finite wallet。
  3. active material：polar first moment + existing nematic S/P，共用同一 e/D ledger；全部 living actuation 乘 h*phi(e)。
  4. organized turnover：lambda_org=1/40；somatic repair 乘 h*phi(e)，h=0 时即使高资源也连续退相。
  5. heredity：每材料 local (h,z) contact-catalysed copy；h=0 是 exact blank；无 parent/child clone。
  6. variation/selection：bounded-utility finite-lifetime local probe + physical differential reproduction；runtime 禁止 1/a inverse covariance；无 external GA。
  7. neural field：每固定材料 H_i；scalar contact aggregate + instantaneous vector contact moment；无 persistent pair state。
  8. paid direction：gradient receptor/contact/corollary/motor 的长期方向都存为 Lorentz vector organized state；无免费 Q/frame。
  9. somatic synapse：每 scalar signed coefficient=(s,a), s>=|a|；vector coefficient=(s,b), s>=||b||；strict zero 可由 local credit 出生。
 10. causal learning：local next-observation prediction 给 scalar/vector recurrent/contact/receptor/corollary coefficient local credit；无 BPTT/replay/global task loss。
 11. motor：M_i H_i 只作用于同一 physical polar order；同一 c_i 作为 corollary copy。
 12. neural energy：storage/repair/plastic rearrangement/thinking 全结算到 local e/D。

必须从 canonical 路径退出：
  _divide_once / split_accumulator / parent_of / copy(parent.W/R/G/Q/...)
  global mean/ensemble readout feeding dynamics
  component controller/router
  external fitness ranking/population manager

旧 HEX7 m3+ strict DC 继续作为 nematic characterization，不再阻塞 growth/scission 实现；
D3->cutoff 路线已解析 REJECTED，禁止再为它浪费 strict runner 时间。

训练仍禁止。统一实现全部完成后只做一次集中最终验收；验收通过才授权训练。
```
## 更新规则

```text
1. 项目状态只改本表。
2. 新实验只写 report；通过/失败写进本表一行，不新增项目表。
3. 不新增第二套定义；A124 canonical 以 THEORY.md §41 为最高优先定义。旧 docs/CANONICAL_NEURON_SPEC.md 中 parent-copy/split 语义属于历史，不得覆盖 §41。
4. 一次只推进一个 gate。
5. 不把组件证据写成 通用智能。
```
