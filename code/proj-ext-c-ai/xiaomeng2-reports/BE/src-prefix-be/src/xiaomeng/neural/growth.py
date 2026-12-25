# -*- coding: utf-8 -*-
"""DN 误差驱动的可回退结构生长（T14）。

**这个模块解决什么问题**

T13 已经建立了 DN 的读取路径（预测由节点/边/latent 算出来），也证明了"结构生长
改变预测"。但 T13 的三种生长操作（`hidden-node` / `hidden-node-input` /
`feed-forward-edge`）是**人（脚本）调用**的，权重是人给的常数，而且只记录
`changed/inert`、**不接受也不回退**。这违反核心铁律：

> 我们做的是无限学习、无限成长、无限生长的数字生命，不是条件触发机器人。

因此本模块把"显式生长"改成**闭环**：

```text
主体自己已持久化的真实转移
        │  （按时间分成 support / holdout）
        ├─ support：逐维系统性残差 → 有界候选变异（≤ K）
        │
        └─ holdout：只用于判定，绝不可用于提议
                    │
                    ├─ 改善超过门槛 → ACCEPTED（记录已验证世代快照）
                    └─ 否则            → REJECTED（图回滚到提交前，不留半成品）
                                        │
                    后续证据若退化超过容忍度 → ROLLED_BACK（恢复已验证世代）
```

**关键设计：生长是"增量"，不是"拟合"**

用户明确指示："错了可以自己纠正，和人一样，人是唯一参考对象。"

因此本模块**不**用"让误差最小的解析最优值"去替换权重，也**不**用观察均值去直接
设定预测幅度。那样做等于把"正确答案"从数据里一次性算出来塞进结构，是外部的、
一次性的拟合，不是主体自己一点点长出来的能力。本模块的做法是：

```text
每一次变异都从**当前结构**出发，只按主体自己最近经历给出的误差信号走一小步：

  权重：  w_new = w_old + mean_i( r_i · a_i )      （r=残差, a=输入激活）
  幅度：  basis_new = basis_old + mean_i( r_i ) · w_new
```

- 步长就是 `1/|support|` 的均值——它由**证据条数**决定，不是调出来的超参数；
- 幅度变化按 `w_new` 缩放：若边还没有方向（`w=0`），幅度**不动**，先长出方向；
- 于是能力是**多次经历累积**出来的：一轮只走一小步，走错就被留出门拦下并回滚，
  走对了就留在结构里，下一轮从新的结构继续长。

这不是"训练一个外部模型"（对照铁律逐条）

| 铁律条款 | 本模块如何满足 |
| --- | --- |
| 不得在证据门之外维护第二套可学习参数 | 本模块**没有任何**可学习参数：增量由 support 残差按上面两条写死的式子算出，并且**只**写进 DN 的节点/边（`dn-weight:<w>` 与输出节点 `latent[0]`）。模块自身只持有真实转移证据，不持有权重、偏置、学习率、动量。 |
| 不得放宽证据门 | 每一次 `CREATE` / `CONNECT` / `RETIRE` 都走 `DigitalNeuronGraph.propose_mutation` + `commit_mutation`，携带 ≥2 条独立 `evidence_refs` 与非空 `support`/`counterexamples`/`holdout_markers`；证据不足时图直接拒绝，本模块如实返回 `REJECTED`，**绝不补伪造引用**。 |
| 不得为某个环境写专用识别器 | 本模块不认识任何环境/任务/颜色/对象名：`DNTransitionEvidence.action` 只是**规范串**（原样交给 `encode_action`），观察是纯数值向量。 |
| 不得用"增加变异数量"冒充成长 | 每次循环候选数 ≤ `MAX_CANDIDATES_PER_CYCLE`（K=2），且每个候选都必须通过留出门槛；被接受的数量由证据决定，不由我们决定。 |
| 生长必须改变预测 | 每个决定都记录 `holdout_error_before/after`；若一次提交没有改变任何留出预测，记为 `changed=False / inert=True` 并**拒绝**（不当作生长）。 |
| 生长必须能变差也能被回退 | `rollback_after_degradation()` 用同一口径比较"接受时刻的留出误差"与"后续证据上的留出误差"，退化超过容忍度就恢复已验证世代快照（真的写回磁盘）。 |
| 不得硬编码环境/设备 | 无设备探测、无壁钟、无随机数；所有排序都是内容/时间索引的确定性排序。 |

**提议规则（写死，可复现）**

1. **support / holdout 切分**：证据按 `time_index` 升序；前
   `floor(len * SUPPORT_FRACTION)` 条为 support，其余为 holdout
   （`SUPPORT_FRACTION = 0.8`）。holdout 是**最近**的转移，因此判定用的是
   "生长之后才发生的经历"，而不是同一批经历的自证。
2. **逐维系统性残差**（只用 support）：

   ```text
   pred[i, j] = 当前 DN 在 support 转移 i 上第 j 维的预测
   obs[i, j]  = 同一转移真实 after 观察的第 j 维（原始单位）
   R_sys[j]   = Σ_i (obs[i, j] − pred[i, j]) / |support|      （有符号均值）
   ```

   `R_sys` 是**方向性偏差**：单次噪声在均值里相互抵消，只有系统性偏差会留下。
3. **候选排序**：只保留 `|R_sys[j]| > 该维 support 残差标准误` 的维（否则还不算
   系统性），按 `(|R_sys[j]|, j)` 降序取前 K 个。
4. **增量映射**（写死，不含任何环境知识）：见上文"生长是增量，不是拟合"。

**判定规则与门槛推导（不是魔数）**

- 口径：**留出误差** = 对该次转移的所有预测维取 `Σ_j |obs[j] − pred[j]|`，再对
  holdout 的转移取**均值**（原始观察单位，与 `core_bridge` /
  `production.dn_read_summary` 同一口径），记为 `E`。
- 对每个候选，在 holdout 上算 `E_before` / `E_after`，令 `d_i` 为第 i 条 holdout
  转移的改善量（`误差前 − 误差后`）。
- 门槛由**留出集自身的离散度**给出：

  ```text
  SE = 总体标准差(d_i) / sqrt(n)          （改善量均值的标准误）
  接受条件：mean(d) > SE   且   d_i > 0 的转移占比 ≥ 2/3
  ```

  - `mean(d) > SE`：改善必须大于"留出集自身离散度能解释的量"，否则可能是同一批
    数据的抖动；
  - `占比 ≥ 2/3`：非参数符号检验的保守形式——改善必须对**多数**留出转移成立，
    而不是被少数极端转移拉高的均值；
  - 两条同时满足才接受；否则 `REJECTED` 并把图恢复到提交前（原子写回）。
- **回退容忍度**用同一个 `SE` 口径：若后续证据上的留出误差比"接受时刻记录的留出
  误差"高出的量 `> SE`，且变差的转移占比 ≥ 2/3，则回退。

**可回退（真的写回磁盘）**

接受一个候选时保存**提交前**的 `GraphSnapshot`（含 revision / 节点 / 边 /
mutation 摘要 / 预算，自带 `snapshot_hash` 校验）。回退时用
`DigitalNeuronGraph.from_snapshot()` 重建图、替换 `ComputeSubgraph` 的图实例并
`save()` 原子落盘，因此重启后读到的就是回退后的结构。

**诚实边界**

- 本模块只写 DN 的节点/边；不写 P1 账本，不改动作选择，不改 `AdaptiveCore`；
- 本模块不宣称"学会了"、不宣称 DN 更准。DN 当前前向是"加权和 + clamp"，误差比
  加性表大是**已知事实**（T13 实测均值约 863 vs 36）；
- 本模块不保证改善一定发生：没有系统性偏差、或留出证据不支持时，它必须**如实
  拒绝**，`REJECTED` 是正常结果，不是失败。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field, replace, fields
from collections import deque
from operator import mul as _mul
from types import MappingProxyType
from typing import Any, Callable, Mapping, MutableMapping, Sequence

from xiaomeng.core.action_identity import (
    canonical_action_document,
    canonical_parameters,
)
from xiaomeng.core.contracts import VerificationStatus
from xiaomeng.neural.action_parameters import (
    ACTION_ENCODING_DECLARED_SCHEMA,
    ActionParameterError,
    encode_action_parameters,
)
from xiaomeng.neural.compute_subgraph import (
    HIDDEN_KIND,
    SCHEMA_TAG,
    ComputeSubgraph,
    ComputeSubgraphError,
    encode_action,
)
from xiaomeng.neural.dual_prediction import (
    DN_INPUT_DIMENSIONS,
    dn_input_vector,
    observation_bucket_means,
)
from xiaomeng.neural.graph import (
    PREVIEW_CLONE_POLICY,
    DigitalNeuronGraph,
    GraphSnapshot,
)
from xiaomeng.neural.inference import DN_INPUT_KIND, DN_OUTPUT_KIND, parse_dn_weight
from xiaomeng.neural.multi_output import (
    OBSERVATION_READOUT_TAG_PREFIX,
    READOUT_AFFINE,
    is_observation_readout,
    output_sort_key,
)
from xiaomeng.neural.growth_objective import (
    OBJECTIVE_VERSION_INFO_GATE,
    OBJECTIVE_VERSION_RAW_SUM,
    RAW_UNIT_SUM,
    ErrorObjective,
    information_gate_objective,
)

__all__ = [
    "GROWTH_SCHEMA_TAG",
    "MAX_ATTEMPTS_PER_CYCLE",
    "MAX_CANDIDATES_PER_CYCLE",
    "MAX_EVIDENCE_WINDOW",
    "MAX_HIDDEN_ATTEMPTS_PER_CYCLE",
    "MAX_HIDDEN_CANDIDATES_PER_CYCLE",
    "MAX_HIDDEN_PREVIEWS_PER_CYCLE",
    "MIN_EVIDENCE_FOR_CYCLE",
    "OBSERVATION_READOUT_TAG_PREFIX",
    "OPERATING_POINT",
    "SUPPORT_FRACTION",
    "CANDIDATE_FAIRNESS_POLICY_VERSION",
    "CANDIDATE_EVIDENCE_SCHEMA",
    "CANDIDATE_EVIDENCE_STRATEGY_VERSION",
    "JOINT_READOUT_POLICY_VERSION",
    "JOINT_CANDIDATE_FAIRNESS_POLICY_VERSION",
    "ACTION_CONSEQUENCE_POLICY_VERSION",
    "ACTION_CONSEQUENCE_COVERAGE_SCHEMA",
    "JOINT_SUPPORT_PRIORITY_VERSION",
    "ACTION_COUPLED_PRIORITY_VERSION",
    "PROJECTION_READOUT_POLICY_VERSION",
    "ACCEPTANCE_EFFECT_POLICY_VERSION",
    "MIN_PAIRED_EFFECT_SIZE",
    "VERDICT_SUPERVISION_SCHEMA",
    "VERDICT_SUPERVISION_TOKENS",
    "VERDICT_SUPERVISION_VERSION",
    "VERDICT_SUPERVISION_INDICATOR_OFF",
    "VERDICT_SUPERVISION_INDICATOR_ON",
    "VerdictSupervisionPolicy",
    "TIMELINE_ALIGNMENT_SCHEMA",
    "TIMELINE_FACT_SCHEMA",
    "TIMELINE_REFUSAL_CODES",
    "TIMELINE_SCHEMA",
    "TIMELINE_VERSION",
    "TimelinePolicy",
    "timeline_entries",
    "timeline_lag_histogram",
    "timeline_last_verdict",
    "timeline_window",
    "OBJECT_IDENTITY_BLOCK_SOURCES",
    "OBJECT_IDENTITY_EXTENT_SOURCES",
    "OBJECT_IDENTITY_FACT_SCHEMA",
    "OBJECT_IDENTITY_SCHEMA",
    "OBJECT_IDENTITY_VERSION",
    "OBJECT_TOKEN_REFUSAL_CODES",
    "OBJECT_TOKEN_SCHEMA",
    "ObjectIdentityPolicy",
    "declared_object_token",
    "object_block_canonical",
    "object_block_values",
    "object_identity_token",
    "MIN_HIDDEN_READOUT_DISTINCT_VALUES",
    "CREDIT_TARGET_MODES",
    "CREDIT_TARGET_DIMENSION_NAMES",
    "CREDIT_TARGET_REFUSAL_CODES",
    "CreditTargetPolicy",
    "ActionCoupledPriorityPolicy",
    "CandidateFairnessPolicy",
    "JointReadoutPolicy",
    "JointCandidateFairnessPolicy",
    "ActionConsequencePolicy",
    "ProjectionReadoutPolicy",
    "AcceptanceEffectPolicy",
    "acceptance_verdict",
    "DNGrowthCandidate",
    "DNGrowthDecision",
    "DNGrowthError",
    "candidate_evidence_width_bound",
    "validate_candidate_evidence",
    "DNHiddenPathwayCandidate",
    "DNTransitionEvidence",
    "DNVerifiedGeneration",
    "DNErrorDrivenGrowth",
    "action_code_for",
    "basis_increment",
    "candidate_fairness",
    "is_observation_readout",
    "systematic_residuals",
    "weight_increment",
]

# 生长记录的身份标签：写进事件的 payload，便于审计"这批结构是谁提的"。
GROWTH_SCHEMA_TAG = "dn-error-driven-growth-v1"

# §H2/S2 声明：预览轻克隆策略（唯一取值 = 合同版本；None = 关闭，走 `snapshot()` +
# `from_snapshot()` 的老路，逐位不变）。声明后**只读预览**用的克隆走
# `DigitalNeuronGraph.preview_clone`：按引用共享冻结对象、复用内容摘要、跳过重复
# 拓扑校验（省掉实测 0.158 s + 0.142 s/次），且克隆禁止落盘。
PREVIEW_CLONE_OFF = None

# §H2/S3 声明：图锁作用域。`whole-cycle`（默认，逐位不变）= 后台生长线程整轮持有
# `graph_lock`；`preview-outside-lock` = 外层不再整轮持有，改由生长模块在**每次图
# 变异**处取同一把锁（`mutation_lock`），预览/枚举/前向都在锁外做。判定顺序、门、
# 预算、证据窗口一行不改，改的只是"锁落在哪些语句上"。
GROWTH_LOCK_SCOPES = ("whole-cycle", "preview-outside-lock")
DEFAULT_GROWTH_LOCK_SCOPE = "whole-cycle"

# 每次循环最多**接受**多少个变异（有界；见模块文档"不得用增加变异数量冒充成长"）。
MAX_CANDIDATES_PER_CYCLE = 2
# 每次循环最多**尝试**多少个候选：被留出门拒绝的候选不占"接受额度"，于是允许沿
# 残差排序继续往下试，直到凑满接受额度或试完这个上限。它是算力上限，不是学习容量上限。
MAX_ATTEMPTS_PER_CYCLE = 6
# 证据窗口上限（真实转移条数）。它是**内存/代价**上限，不是学习容量上限：
# 更早的证据仍然持久化在 episode 链里，窗口只是本轮提议的输入。
MAX_EVIDENCE_WINDOW = 64
# 切分函数的**下界**：少于它时 `_split_window` 直接返回"全部 support / 空 holdout"。
# 注意：它**不是**"一趟可用生长"的最小窗口 —— 80/20 切分在 4、5 条时 holdout 只有
# 1 条，判定无法进行。可用窗口的真实下界由 `minimum_cycle_evidence()` 从同一套切分
# 几何推导，绝不硬编码一个与实际切分不符的数（阶段A 修复）。
MIN_EVIDENCE_FOR_CYCLE = 4
# 回退后的**冷静期**（新增证据条数）：刚回退过的世代不允许立刻被同一批经历重新接受，
# 否则会出现"接受 → 回退 → 又接受 → 又回退"的抖动（实测：无冷静期时同一维在一批
# 证据上反复接受/回退 5 次）。冷静期只影响"何时再提议"，不影响判定标准。
ROLLBACK_COOLDOWN_EVIDENCE = 8
# support 占比：前 80% 用于提议，后 20% 只用于判定（holdout 永远是最新经历）。
SUPPORT_FRACTION = 0.8
# support 集上限（条数）。提议只需要"最近一段经历的方向性偏差"，因此取窗口里**最近**
# 的这一段：它是算力上限，不是学习容量上限（更早的证据仍然完整保留在 episode 链与
# 判定用的 holdout 里）。实测 51 条 support 会让一轮生长花 0.5 s，而生长跑在独立
# 线程上、其 CPU 占用直接决定观察线程的节奏；16 条把单轮压到 0.2 s 量级，同时
# 残差的方向估计仍然来自真实经历（不是采样、不是合成）。
# **§Y**：这个数是**默认值**（未声明时逐位不变）。想改"一轮提议用多少条 support"
# 就走**声明**（`GatedReadoutPolicy.max_support_items`，`--dn-gated-support-items`），
# 不改这个常量：常量改了就**所有** run 一起变，声明只对声明了它的那一条 run 生效。
MAX_SUPPORT_ITEMS = 16


def _split_geometry(total: int,
                    max_support_items: int | None = None) -> tuple[int, int]:
    """按 80/20 规则给出 ``(support_start, support_stop)``（唯一实现，行为逐位不变）。

    ``total >= MIN_EVIDENCE_FOR_CYCLE`` 时，support 取"前 80% 里最近的
    ``max_support_items`` 条"（缺省 = 模块声明的 ``MAX_SUPPORT_ITEMS``），holdout 是
    其余；少于下界时全部当作 support、holdout 为空（调用方据此不判定）。生产侧与
    恢复侧都从这里取切分几何，避免"诊断/门控"与"真实切分"各写一份而互相不符。

    ``max_support_items`` 是**调用方声明**的支撑集上限：``None`` = 未声明 = 现状
    （**默认路径逐位不变**）。声明的上界只改变"support 取哪一段"（起点前推、
    80/20 的分界点与 holdout 一个字不变）—— 它是**输入几何的声明**，不是判据：
    留出门、逐维配对门、结构健康门、接受额度、所有阈值都由别处的声明管。
    """
    if total < MIN_EVIDENCE_FOR_CYCLE:
        return 0, total
    boundary = int(math.floor(total * SUPPORT_FRACTION))
    support_size = max(2, min(boundary, total - 2))
    if max_support_items is None:
        support_size = min(support_size, MAX_SUPPORT_ITEMS)
    else:
        support_size = min(support_size, max_support_items)
    start = max(0, boundary - support_size)
    return start, boundary


# 前向结果缓存上限（条数）。它是内存上限，不是学习容量：缓存只用于"同一份结构上
# 复用同一条证据的预测"，结构一变就按维作废。
MAX_PREDICTION_CACHE = 512
# "上一世代"图实例的缓存上限（个数）。快照不可变，重建一次即可复用；
# 超过上限时整体清空（内存上限，不是学习容量）。
MAX_SNAPSHOT_GRAPH_CACHE = 4

# 结构健康轴（F2）一次判定扫描多少条证据（等距抽样，见 `_health_evidence`）。
# 它是**代价上限**，不是学习容量上限：健康轴问的是"结构有没有把信息压掉"，那是一个
# 结构性性质，用这批经历的等距样本就能回答；而留出门用的是全部 holdout，没有被削弱。
HEALTH_SCAN_EVIDENCE = 8
# 结构健康报告缓存上限（按图的快照摘要）。快照不可变，同一张图重建一次即可复用。
MAX_HEALTH_CACHE = 8

# --- 检查点格式 v3：每代一条摘要 + 只给**回滚目标**留完整图 ----------------------
# 背景（真机核到，`data/step2-goalbind-L0-3`）：修复前每条 verified 生长代都把
# **整张图**的完整快照写进检查点的 `dn_growth_control.verified`。实测 metadata
# 161,823,975 B 里 `verified` 占 161,397,298 B（99.6%），其中 35 份完整图快照
# 154,444,136 B（每份 ≈ 4.4 MB，而活图本身 4.4 MB）；320 个周期里整张图只长了
# 38 个节点 + 46 条边 ⇒ 约 117 KB 的真实变化被存成 147.8 MB，代价随代数线性增长
# （每份检查点多 154 MB、恢复多 18.5 s、`cli accept` 的只读核验多 17–28 s）。
#
# v3 契约（**不是**放宽任何门）：
# * 每一代**仍然各有一条记录**，并保留它的全部判定事实：代数、维、权重、输出基、
#   创建/替换的边与节点 id、`graph_revision`、`snapshot_hash`、
#   `holdout_mean_error` / `holdout_error_standard_error` / `holdout_size`、
#   接受时刻证据条数、`holdout_evidence_refs`、通路与读出坐标；
# * **只有回滚目标**（`last_verified`，最新一代）额外携带完整图快照与它那批留出
#   证据：回退只读这一个世代（`degraded()` / `rollback_after_degradation()` 都只取
#   `last_verified`），所以"回滚目标逐位可取"是这条格式的前提，不是它的代价；
# * 完整图本身仍然**每次运行结束（终局检查点）落一份**：耐久图文件
#   （`neural/compute_graph.json`，每次接受原子写）与 `neural_archive` 的 mutation
#   账本来就是那份图的历史；检查点里的这条快照只为"回退"存在，不承担图的历史；
# * 旧格式（v2：每代都带完整图）**继续可读**：`restore_control_state` 同时接受
#   v2 与 v3，v2 记录逐条带快照、语义与修复前逐位相同（双格式 + 迁移声明）；
# * `generation == len(verified)` 与"代数恰好是 1..n"两条校验**保持不变**：记录链
#   仍然一代一条、不许有缺口、不许裁剪——这是**显式声明的契约**，不是被放宽的门；
# * 代价（如实声明）：重启之后再发生回退时，新的回滚目标没有随文件带来的快照
#   （v3 只为当时的 `last_verified` 存快照）⇒ 配对退化预检在**这一种**情况下
#   不可用：`_paired_degradation` 抛 `DNGrowthError`、`degraded()` 返回 False、
#   `rollback_after_degradation()` 返回 None（失败闭合：不猜、不假装没退化），
#   并由 `rollback_target_available` 只读可查；下一代被接受后自动恢复可用。
GROWTH_CONTROL_VERSION = 3
GROWTH_CONTROL_READABLE_VERSIONS = (2, 3)
VERIFIED_SNAPSHOT_POLICY_VERSION = "dn-growth-verified-snapshot-v1"
VERIFIED_SNAPSHOT_POLICY_RETAINED = "rollback-target-only"
VERIFIED_SNAPSHOT_RECORD_CHAIN_CONTRACT = (
    "every accepted generation keeps exactly one summary record; the chain must be "
    "generations 1..n with no gap and no trimming (generation == len(verified)); "
    "only the newest record (the rollback target) carries the full graph snapshot")
VERIFIED_SNAPSHOT_FULL_GRAPH_CADENCE = (
    "one full graph snapshot per checkpoint (the rollback target) plus the durable "
    "graph file written per accepted growth; the v2 format's per-generation full "
    "graph copies are not written again")

# 缓存未命中哨兵（`None` 是合法值：前向弃权）。
_MISSING = object()
# "构造时未显式给出 fairness_policy" 的哨兵：只有**省略**该参数时才回退到进程内
# 默认策略；显式传 `None` 表示"就是修复前调度"（生产配置走这条，绝不读全局上下文）。
_UNSET = object()

# --- 隐藏读出通路（T19） ------------------------------------------------------
# 每轮最多**接受**多少个隐藏通路候选：与残差修正共用同一个接受额度
# （`MAX_CANDIDATES_PER_CYCLE`），这里只再限一层"每轮最多提议几个"。
MAX_HIDDEN_CANDIDATES_PER_CYCLE = 1
# 每轮最多**尝试**几个隐藏通路候选（算力上限；被留出门拒绝的候选不占接受额度）。
MAX_HIDDEN_ATTEMPTS_PER_CYCLE = 1
# 每轮最多对几个隐藏候选做"真实同图前向"预对账（**算力上限，不是学习容量/接受额度**：
# 它不改变 `limit`、`max_attempts`、`MAX_HIDDEN_*` 或任何门，只决定"解析排序靠前的
# 候选里最多验几个真实前向"。`propose_hidden` 只返回通过真实前向对账的候选；一个都
# 不通过就本轮返回空（fail-closed），绝不提交一个真实前向不支持的候选）。
MAX_HIDDEN_PREVIEWS_PER_CYCLE = 8
# 读出激活的操作点：clamp 把激活限制在 [0, 1]，因此**可响应区间**的中点是 0.5。
# 它不是可调参数，而是激活函数本身的性质（同 `_connect_group` 用 Σ|w|=1 把前激活
# 压进 [-1,1] 是同一类归一化）：操作点放在端点会让读出贴边饱和，实测那样长出来的
# 结构在留出上等于常数（惰性）。它由**观察输入节点**那条边承担。
OPERATING_POINT = 0.5

# --- 通用候选公平性（candidate fairness） -------------------------------------
#
# **已证工程阻断**：`grow()` 先跑残差候选；生产残差候选总能填满
# `MAX_CANDIDATES_PER_CYCLE`，于是 `accepted >= limit` 提前返回，
# `propose_hidden` 从未被调用。而隐藏读出通路是**唯一**能读动作码坐标
# （`readout_coordinate_kind="action-code"`）的候选族。结果是参数通道在结构上
# 无法被生长使用，参数-后果关系永远学不进去。
#
# 修复是**通用候选公平性**：当隐藏通路因额度被残差耗尽而连续被跳过达到阈值时，
# 为隐藏通路预留有界的接受槽，使它在**同一总预算内**获得机会。策略只看
# "隐藏通路是否被额度饿死"这一控制流事实，不引用任何动作名、参数名、环境或任务
# 规则；不接受手工连边、不提高预算、不放宽任何证据门/留出门/健康门。
CANDIDATE_FAIRNESS_POLICY_VERSION = "candidate-fairness-turn-taking-v1"


@dataclass(frozen=True)
class CandidateFairnessPolicy:
    """版本化的通用候选公平性策略（只在显式启用时生效）。

    - ``starvation_cycles``：隐藏通路连续因额度被跳过多少轮后触发预留；
    - ``reserved_hidden_slots``：触发后从总接受额度中为隐藏通路预留的槽数；
      预留后残差通路的有效接受上限 = ``limit - reserved_hidden_slots``（≥0），
      因此**总接受上限不变**。
    """

    version: str = CANDIDATE_FAIRNESS_POLICY_VERSION
    starvation_cycles: int = 1
    reserved_hidden_slots: int = 1

    def __post_init__(self) -> None:
        if self.version != CANDIDATE_FAIRNESS_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown candidate fairness policy version {self.version!r}; "
                f"expected {CANDIDATE_FAIRNESS_POLICY_VERSION!r}")
        if isinstance(self.starvation_cycles, bool) or not isinstance(
                self.starvation_cycles, int) or self.starvation_cycles < 1:
            raise DNGrowthError("starvation_cycles must be a positive integer")
        if isinstance(self.reserved_hidden_slots, bool) or not isinstance(
                self.reserved_hidden_slots, int) or self.reserved_hidden_slots < 1:
            raise DNGrowthError("reserved_hidden_slots must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version,
                "starvation_cycles": self.starvation_cycles,
                "reserved_hidden_slots": self.reserved_hidden_slots}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CandidateFairnessPolicy":
        return cls(version=str(payload.get("version")),
                   starvation_cycles=int(payload.get("starvation_cycles")),
                   reserved_hidden_slots=int(payload.get("reserved_hidden_slots")))


# 进程内默认策略（**仅由显式上下文管理器设置**）。生产默认是 `None` ⇒ 逐位不变。
_DEFAULT_FAIRNESS_LOCK = threading.Lock()
_DEFAULT_FAIRNESS_POLICY: CandidateFairnessPolicy | None = None


def default_candidate_fairness_policy() -> CandidateFairnessPolicy | None:
    """当前进程内默认公平性策略（`None` = 不启用，生产默认）。"""
    with _DEFAULT_FAIRNESS_LOCK:
        return _DEFAULT_FAIRNESS_POLICY


@contextlib.contextmanager
def candidate_fairness(policy: CandidateFairnessPolicy | None):
    """进程内**显式**启用候选公平性，退出时还原（可嵌套 try/finally 语义）。

    只在 ``DNErrorDrivenGrowth`` **构造时**被读取，因此调用方必须在建立 runtime
    （即构造生长闭环）之前进入本上下文。它绝不改变任何持久图、健康门或预算；
    策略本身会写进 ``control_state()`` 并在恢复时校验，因此启用与未启用不会互相
    静默套用。
    """
    global _DEFAULT_FAIRNESS_POLICY
    if policy is not None and not isinstance(policy, CandidateFairnessPolicy):
        raise DNGrowthError("candidate_fairness expects a CandidateFairnessPolicy or None")
    with _DEFAULT_FAIRNESS_LOCK:
        previous = _DEFAULT_FAIRNESS_POLICY
        _DEFAULT_FAIRNESS_POLICY = policy
    try:
        yield policy
    finally:
        with _DEFAULT_FAIRNESS_LOCK:
            _DEFAULT_FAIRNESS_POLICY = previous


# --- 多坐标联合读出（joint multi-coordinate readout） -------------------------
#
# **已证表达阻断**：既有 `DNHiddenPathwayCandidate` 的 `readout_latent` 只有一个非零
# 坐标（观察坐标**或**动作码坐标）。真实前向里读出激活是
# `clamp(Σ_k input_k · latent_k)`、`input = 观察 ⊕ 动作码`，因此"状态通道 × 动作通道"
# 的**联合**读出在候选族里不可表达；任意长度训练都搜不到它——是可证的表达不可达 /
# 不可搜索，不是训练不足。
#
# 修复是新增一支**联合候选**：`readout_latent` 至少一个观察坐标与一个动作码坐标非零，
# 权重只由当前 support 的 before/action/after 残差闭式最小二乘决定。它是 **Tier1
# additive joint**（加性前组合 + `clamp` 分段线性），**不是**乘积/交互/世界模型；
# `growth_health.interaction_ratio` 只作诊断。
#
# 联合**只在显式启用本策略、且候选公平性策略为隐藏通路预留了接受槽**的那一轮尝试；
# 默认 `None` ⇒ 逐位等同修复前行为。策略整体写进 `control_state()` 并在恢复时校验，
# 旧控制态（无该键）在未启用联合时兼容。
JOINT_READOUT_POLICY_VERSION = "joint-multi-coordinate-readout-v1"


@dataclass(frozen=True)
class JointReadoutPolicy:
    """版本化的多坐标联合读出策略（只在显式启用时生效）。

    - ``min_support_items``：提出联合候选所需的最小 support 条数（样本不足拒绝）；
    - ``min_distinct_values``：任一被选坐标在 support 上的最小不同取值数
      （参数通道只有恒量 / 观察坐标退化均在此拒绝）；
    - ``max_condition_number``：设计矩阵 ``[1, z_o, z_a]`` 的条件数上限
      （两坐标共线 → 秩不足/病态拒绝）。因为两个标准化列均值为 0，条件数闭式为
      ``(1 + |corr(z_o, z_a)|) / (1 − |corr(z_o, z_a)|)``；
    - ``max_joint_previews_per_cycle``：每轮最多对几个联合解析候选做真实同图前向
      对账（**算力上限，不是学习容量/接受额度**）。
    """

    version: str = JOINT_READOUT_POLICY_VERSION
    min_support_items: int = 6
    min_distinct_values: int = 3
    max_condition_number: float = 100.0
    max_joint_previews_per_cycle: int = 6
    # "联合是否优于对应单坐标候选"的**相对**优势下限（**排除浮点噪声**，不是放宽）：
    # 第二坐标完全无贡献时联合与单坐标在数学上相等，逐位浮点比较会随机判"更优"。
    # 只有 `joint_after < best_single·(1 − eps)` 才算真正更优。
    min_relative_advantage: float = 1e-6

    def __post_init__(self) -> None:
        if self.version != JOINT_READOUT_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown joint readout policy version {self.version!r}; "
                f"expected {JOINT_READOUT_POLICY_VERSION!r}")
        for name in ("min_support_items", "min_distinct_values",
                     "max_joint_previews_per_cycle"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DNGrowthError(f"{name} must be a positive integer")
        advantage = self.min_relative_advantage
        if isinstance(advantage, bool) or not isinstance(advantage, (int, float)) \
                or not math.isfinite(float(advantage)) or not 0.0 <= float(advantage) < 1.0:
            raise DNGrowthError(
                "min_relative_advantage must be a finite number in [0, 1)")
        if self.min_distinct_values < 3:
            # 两点必共线（`|corr| = 1`）⇒ 联合会在秩上退化；< 3 的坐标不足以
            # 支撑一个可辨识的加性联合，如实拒绝而不是放松。
            raise DNGrowthError("min_distinct_values must be at least 3")
        number = self.max_condition_number
        if isinstance(number, bool) or not isinstance(number, (int, float)) \
                or not math.isfinite(float(number)) or float(number) <= 1.0:
            raise DNGrowthError("max_condition_number must be a finite number > 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "min_support_items": self.min_support_items,
            "min_distinct_values": self.min_distinct_values,
            "max_condition_number": self.max_condition_number,
            "max_joint_previews_per_cycle": self.max_joint_previews_per_cycle,
            "min_relative_advantage": self.min_relative_advantage,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "JointReadoutPolicy":
        return cls(
            version=str(payload.get("version")),
            min_support_items=int(payload.get("min_support_items")),
            min_distinct_values=int(payload.get("min_distinct_values")),
            max_condition_number=float(payload.get("max_condition_number")),
            max_joint_previews_per_cycle=int(
                payload.get("max_joint_previews_per_cycle")),
            min_relative_advantage=float(
                payload.get("min_relative_advantage", 1e-6)))


# --- 有界可学投影读出（bounded projection readout，D1/R2） --------------------
#
# **已证表达阻断（视角 A §13.1，逐条核到）**：真机图 `data/step2-goalbind-L0-3`
# （rev 3688）521 个输出节点**入度分布 {1: 504, 2: 17}** —— 没有任何输出有 ≥3 条
# 入边；隐藏读出节点的 `latent` 非零项实测全部是**单坐标或"观察+动作码"两坐标**
# （代码侧 `_affine_hidden_candidate` 的 `argmax|c_k|` 与 `_joint_candidate` 的
# 恰好两坐标）。⇒ **可表达函数类里没有"两个观察坐标的函数"**：`0.5·x_j + 0.5·x_k`
# 这一类（哪怕是最简单的加法的一半）在原理上不可表达 —— 这是**候选类**问题，
# 不是参数问题、材料问题或训练量问题。
#
# 修复是**新增**一支候选：读出权重由**全部输入坐标**上的（有界）最小二乘给出，
# 而不是"一个坐标"。它只加一族候选，不改任何门：
#
#   * 门/证据/留出/原子提交/确定性：与既有隐藏通路**逐条相同**（同一个
#     `DNHiddenPathwayCandidate`、同一个 `_reconcile_hidden_candidate`、
#     同一个 `evaluate_hidden`、同一个留出门与结构健康门）；
#   * **有界**：投影方向在**标准化坐标**下的 L2/L1 预算**显式声明**（策略字段），
#     最小二乘解越界时按**等比投影**回到界内（可行解，不是"越界也能提交"）；
#     维度上限也声明（`max_coordinates`，逐坐标前向贪心选入，正交最小二乘复核）；
#   * **退化坐标拒绝保留**：`_distinct_value_count(column) >= min_distinct_values`
#     （T73 判据：一个坐标在 support 上只有 2 个取值时 `|corr| ≡ 1`，那是共线性假象）
#     对**每一个**入选坐标逐条应用，一个都不豁免；
#   * 默认 `None` ⇒ 一行都不执行 ⇒ 既有行为与历史记录**逐位不变**。
PROJECTION_READOUT_POLICY_VERSION = "bounded-projection-readout-v1"


@dataclass(frozen=True)
class ProjectionReadoutPolicy:
    """版本化的**有界可学投影读出**策略（只在显式启用时生效）。

    - ``min_support_items``：提出投影候选所需的最小 support 条数（样本不足拒绝）；
    - ``min_distinct_values``：任一入选坐标在 support 上的最小不同取值数
      （保留 T73 退化坐标拒绝，**不许小于 3**：两点必共线）；
    - ``max_coordinates``：投影最多几个非零坐标（**有界**，同时是前向贪心的步数上限）；
    - ``l2_bound`` / ``l1_bound``：投影方向在**标准化坐标**下的 L2/L1 预算。
      标准化列方差恰为 1 ⇒ 权重是**无量纲**的"每个标准差多少预测单位"，
      因此界与观察量程、维数无关；越界时按等比投影回界内（可行解）。
    - ``max_condition_number``：入选坐标设计矩阵的条件数上限（共线 ⇒ 病态 ⇒ 拒绝）；
    - ``max_previews_per_cycle``：每轮最多对几个投影候选做真实同图前向对账
      （**算力上限，不是学习容量/接受额度**）。
    """

    version: str = PROJECTION_READOUT_POLICY_VERSION
    min_support_items: int = 4
    # 默认 = `MIN_HIDDEN_READOUT_DISTINCT_VALUES`（3）那个常量在模块下方定义
    # （T73 登记处），这里写数值并在 `__post_init__` 里做同一条下界校验，
    # 不把模块级顺序变成隐式契约。
    min_distinct_values: int = 3
    max_coordinates: int = 8
    l2_bound: float = 1.0
    l1_bound: float = 2.0
    max_condition_number: float = 100.0
    max_previews_per_cycle: int = 4

    def __post_init__(self) -> None:
        if self.version != PROJECTION_READOUT_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown projection readout policy version {self.version!r}; "
                f"expected {PROJECTION_READOUT_POLICY_VERSION!r}")
        for name in ("min_support_items", "min_distinct_values", "max_coordinates",
                     "max_previews_per_cycle"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DNGrowthError(f"{name} must be a positive integer")
        if self.min_distinct_values < 3:
            # 与 `JointReadoutPolicy` 同一条几何理由：两点必共线 ⇒ `|corr| ≡ 1`
            # ⇒ 该坐标的"拟合得好"没有信息。放松这条等于把共线性假象当结构。
            raise DNGrowthError("min_distinct_values must be at least 3")
        if self.min_support_items < 2:
            raise DNGrowthError("min_support_items must be at least 2")
        for name in ("l2_bound", "l1_bound"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise DNGrowthError(f"{name} must be a finite positive number")
        number = self.max_condition_number
        if isinstance(number, bool) or not isinstance(number, (int, float)) \
                or not math.isfinite(float(number)) or float(number) <= 1.0:
            raise DNGrowthError("max_condition_number must be a finite number > 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "min_support_items": self.min_support_items,
            "min_distinct_values": self.min_distinct_values,
            "max_coordinates": self.max_coordinates,
            "l2_bound": self.l2_bound,
            "l1_bound": self.l1_bound,
            "max_condition_number": self.max_condition_number,
            "max_previews_per_cycle": self.max_previews_per_cycle,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProjectionReadoutPolicy":
        return cls(
            version=str(payload.get("version")),
            min_support_items=int(payload.get("min_support_items")),
            min_distinct_values=int(payload.get("min_distinct_values")),
            max_coordinates=int(payload.get("max_coordinates")),
            l2_bound=float(payload.get("l2_bound")),
            l1_bound=float(payload.get("l1_bound")),
            max_condition_number=float(payload.get("max_condition_number")),
            max_previews_per_cycle=int(payload.get("max_previews_per_cycle")))


def _clamp_unit(value: float) -> float:
    """`clamp(v) = min(1, max(0, v))` —— 与 `multi_output._clamp` **同一个公式**
    （`multi_output.py:173`）。它只在这里用来复算一条读出特征的激活，以便让
    "输出层联合最小二乘"看到的列与真实前向逐位一致。"""
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


# --- 门控分层读出候选族（M3，R2） ---------------------------------------------
#
# **已证表达阻断（主线程独立复算 + 本文件作者零运行复算，两条独立证据）**：今天的
# 输出维是 `pred_c = b_c + γ_c·clamp(u·x)` —— **单个线性投影的单调分段线性函数**
# （`clamp` 只有一个膝点）。`l+r` / `l−r` 这类**带运算符分支**的函数不是任何单个
# 线性投影的单调函数：同一个投影值在两支上对应不同答案。⇒ 缺的不是坐标数（D1 投影
# 族已有 ≤8 坐标），是**分支**。
#
# 修复是**新增一族候选**：按**声明的上下文槽位**（一个声明的观察维名，例如语句框架
# 的运算符槽位）分层，在**每层自己的行**上用**既有**的"有界投影 + 正交最小二乘"机器
# 拟合**该层自己的目标**；门控系数（那条上下文坐标上的权重）用**闭式**给出。它只加
# 一族候选，不改任何门：
#
#   * 门/证据/留出/原子提交/确定性：与既有隐藏通路**逐条相同**（同一个
#     `DNHiddenPathwayCandidate`、同一个 `_reconcile_hidden_candidate`（真实同图
#     前向）、同一个 `evaluate_hidden`、同一个留出门与结构健康门、同一个最小效应量）；
#   * **不引入新非线性、不引入梯度、不引入任何可调常数**：每层只用既有的逐坐标前向
#     贪心 + 正交最小二乘（`_projection_least_squares`）选坐标，方向由**原始坐标上带
#     截距的最小二乘**给出（读出节点没有偏置项，能真正持有的形状就是无截距线性型），
#     门控系数由**闭式**给出（见 `_propose_gated_hidden` 的文档）；
#   * **结构侧必须能同时持有 ≥2 条读出边**：由 `commit_hidden_readout_pathway` 的
#     `extra_readout_features` / `preserve_readout_features`（M1）承担；默认关闭时
#     那条路径逐位不变；
#   * 默认 `None` ⇒ 一行都不执行 ⇒ 既有行为与历史记录**逐位不变**。
GATED_READOUT_POLICY_VERSION = "gated-layered-readout-v1"
# 一维允许持有的读出特征数**声明上界**（M1 的结构上界；先做 K ≤ 2 这一步）。
MAX_GATED_READOUT_FEATURES = 2
# 分层数上界（v1 只做二值上下文：`stmt_sym_01` 的两条取值）。
MAX_GATED_READOUT_LAYERS = 2
# 每层最少几条 support 才拟合（低于它一律拒绝，绝不用"少样本上的共线假象"当结构）。
MIN_GATED_LAYER_ITEMS = 4
# 数值容差（不是模型常数）：判定"某个前激活是否已经跨过 clamp 的 0/1 折点"时，
# 只用来吸收浮点噪声。
GATED_READOUT_TOLERANCE = 1e-12
# R2f：门控族**构造期内部故障**的失败闭合出口。
# 为什么需要它：`_gated_existing_features` 里 `float(DNWeight)` 这类缺陷会从
# `_gated_candidate` 一路穿出 `grow()`，生产按失败闭合记成**整轮** `FAILED_CLOSED`
# （那一轮什么都不判定）；R2e 真机 9 轮里 4 轮（round 5/6/7/9）就是这样丢掉的。
# 现在这一族在**每个输出维**的构造调用处失败闭合：**该维**记一条可读拒绝
# （基码 `gated-construction-failed`），**其余维照常提议**，整轮不再崩。
# 子原因是**异常类名**（纯记账、不参与判定；不含消息 ⇒ 不含内容/地址、长度有界），
# 且**有界**：最多保留 `GATED_CONSTRUCTION_ERROR_KINDS` 种，其余并入 `other`
# ⇒ 报告体积不随异常种类数增长。
GATED_CONSTRUCTION_FAILURE_CODE = "gated-construction-failed"
GATED_CONSTRUCTION_ERROR_KINDS = 8


@dataclass(frozen=True)
class GatedReadoutPolicy:
    """版本化的**门控分层读出**策略（只在显式启用时生效）。

    - ``context_dimension``：**声明的观察维名**（必须出现在本条通道自己声明的观察维
      序里；按与误差口径同一个分桶规则解析成 fed 坐标下标，失败闭合）。它承载
      "分支信号"——只给**已声明的观察坐标**，绝不给运算符含义/答案/算式规则；
    - ``max_features``：本维最多持有几条读出特征（≤
      `MAX_GATED_READOUT_FEATURES`，即 M1 的声明上界）；
    - ``max_layers``：最多分几层（≤ `MAX_GATED_READOUT_LAYERS`）；
    - ``min_support_items`` / ``min_distinct_values``：与既有两族**同一条**退化坐标
      判据（两点必共线，`|corr| ≡ 1` 是共线假象，不许当结构）；
    - ``max_coordinates`` / ``l2_bound`` / ``l1_bound`` / ``max_condition_number``：
      与 `ProjectionReadoutPolicy` 逐字同义（有界 + 共线拒绝）；
    - ``max_previews_per_cycle``：每轮最多对几个门控候选做真实同图前向对账
      （**算力上限，不是学习容量/接受额度**）；
    - §U 的两个**声明开关**（都默认关闭 ⇒ 数值口径与搜索顺序逐位不变，见字段注释）：
      ``normalized_direction_solve``（方向求解的尺度口径）与 ``guard_prefix_search``
      （首个满足守卫的坐标前缀）。它们不动任何门/判据/权重/上界。
    """

    context_dimension: str
    version: str = GATED_READOUT_POLICY_VERSION
    max_features: int = MAX_GATED_READOUT_FEATURES
    max_layers: int = MAX_GATED_READOUT_LAYERS
    min_support_items: int = 4
    min_distinct_values: int = 3
    max_coordinates: int = 8
    l2_bound: float = 1.0
    l1_bound: float = 2.0
    max_condition_number: float = 100.0
    max_previews_per_cycle: int = 2
    # §U 声明开关（两个都默认 ``False`` ⇒ 数值口径与搜索顺序逐位不变）：
    #
    # * ``normalized_direction_solve``：层方向的最小二乘改在**每列各自归一化**的坐标
    #   上解（仿射 ``z = (x − m)/s``；列张成的空间不变 ⇒ 解完按同一比例 ``1/s`` 回代
    #   成原始坐标），条件数读数因此取在**归一化 Gram** 上。语义仍是**已声明的**
    #   ``max_condition_number`` 上界，那个数一个未改：改的只是数值口径 —— "原始坐标
    #   + 常数 1 列"把**单位差别**（观察量级 1e-2…1e0 与常数 1.0）读成病态，而那个
    #   读数回答的并不是"共线"。关闭时那一跳仍是原写法、原读数。
    # * ``guard_prefix_search``：门控层构造改成"**首个满足既有符号/门控守卫的坐标
    #   前缀**"：逐列加、每加一列把**同一份**守卫检查跑一次，通过即停。列数上限仍是
    #   ``max_coordinates``；它只改**搜索顺序**，不改守卫判据、不改任何阈值/预算。
    normalized_direction_solve: bool = False
    guard_prefix_search: bool = False
    # §V2：候选集合限为"**决策帧上非退化**的列"（默认 ``False`` ⇒ 逐位不变）。
    #
    # "决策帧"= 本条证据**实际用的输入帧**（`TaskFrameBindingPolicy` 声明的那一帧；
    # 未声明帧对齐时就是转移自己的 before 帧）。判据**复用已声明的**
    # `min_distinct_values`（不是新阈值）：一列在**这一层的行上**的不同取值个数少于它
    # ⇒ 这一层上它没有可辨识的变化（常数/饱和），不进候选集合；同一判据也用在
    # **本层自己的最小二乘设计矩阵**上——先前构造出的特征若在本层行上退化，它的贡献
    # 是一个已知常数（与既有 `flat_constant` 同一条处理），不进设计矩阵。理由：§U 核到
    # `settled|wide` 卡在 `gated-layer-ls`，根因正是"激活列在这一层上几乎恒定
    # （197 行范围 [0.875187, 1.000000]）⇒ 与常数列近共线 ⇒ 已声明条件数上界拒绝"。
    decision_frame_columns_only: bool = False
    # §Y：**声明的**支撑集上限（条数）——本轮提议的**输入几何**。默认 ``None`` =
    # 未声明 = 模块声明的 `MAX_SUPPORT_ITEMS`（16，**默认路径逐位不变**）。
    #
    # 显式声明（例如 40/51）时 `DNErrorDrivenGrowth._split_window` 用它切 support：
    # 80/20 的**分界点与 holdout 一个字不改**，只是 support 的起点前推（取更早的那些
    # 行）。动机（§W 敏感性表，152 格零运行）：声明路径唯一可达的 support=16 让门控
    # 层的少数层只有 2–3 行 < 已声明的层下限 4 ⇒ 34 格 0 成功；把上限抬到 40/51
    # （仍在**已声明的**证据窗口 64 条内）后 `settled|window` 的真族能构造出留出
    # R²>0 的候选。它不是判据：留出门/逐维配对门/结构健康门/接受额度/所有阈值都由
    # 别处的声明管，这里只声明"一轮提议看多少行真实经历"。
    max_support_items: int | None = None

    def __post_init__(self) -> None:
        if self.version != GATED_READOUT_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown gated readout policy version {self.version!r}; "
                f"expected {GATED_READOUT_POLICY_VERSION!r}")
        name = str(self.context_dimension).strip()
        if not name:
            raise DNGrowthError(
                "a gated readout policy needs a declared context dimension name; "
                "an empty declaration is refused instead of being read as 'off'")
        object.__setattr__(self, "context_dimension", name)
        for field in ("max_features", "max_layers", "min_support_items",
                      "min_distinct_values", "max_coordinates",
                      "max_previews_per_cycle"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DNGrowthError(f"{field} must be a positive integer")
        if self.max_features > MAX_GATED_READOUT_FEATURES:
            raise DNGrowthError(
                "max_features exceeds the declared structural bound "
                f"{MAX_GATED_READOUT_FEATURES}; raising the bound is a different "
                "contract, not a policy tweak")
        if self.max_layers > MAX_GATED_READOUT_LAYERS:
            raise DNGrowthError(
                "max_layers exceeds the declared bound "
                f"{MAX_GATED_READOUT_LAYERS}; raising it is a different contract")
        if self.min_layers_required() > self.max_layers:
            raise DNGrowthError(
                "a gated readout needs at least two declared context values but "
                f"max_layers is {self.max_layers}")
        if self.min_distinct_values < 3:
            raise DNGrowthError("min_distinct_values must be at least 3")
        for field in ("l2_bound", "l1_bound"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise DNGrowthError(f"{field} must be a finite positive number")
        number = self.max_condition_number
        if isinstance(number, bool) or not isinstance(number, (int, float)) \
                or not math.isfinite(float(number)) or float(number) <= 1.0:
            raise DNGrowthError("max_condition_number must be a finite number > 1")
        for field in ("normalized_direction_solve", "guard_prefix_search",
                      "decision_frame_columns_only"):
            # §U：开关必须是**声明的布尔**（写 0/1 或别的真值一律拒绝：一个声明
            # 不该靠"真值性"生效）。
            if not isinstance(getattr(self, field), bool):
                raise DNGrowthError(
                    f"{field} must be a declared boolean switch (True/False)")
        # §Y：声明的支撑集上限要么**不声明**（None = 模块声明），要么是一个能构成
        # 一趟可用切分的整数：`>= 2`（80/20 切分自己要求每侧至少两条，声明一个比它
        # 更小的数会把既有不变量弄坏 ⇒ 失败闭合，绝不静默夹到 2）；`<= 已声明的
        # 证据窗口`（support 只可能取自窗口内，"比窗口还大"是另一份合同）。
        if self.max_support_items is not None:
            declared = self.max_support_items
            if isinstance(declared, bool) or not isinstance(declared, int) \
                    or declared < 2:
                raise DNGrowthError(
                    "max_support_items must be an integer >= 2 (the 80/20 split "
                    "itself keeps at least two transitions on each side), or None "
                    "for the module declaration; a declaration is never clamped")
            if declared > MAX_EVIDENCE_WINDOW:
                raise DNGrowthError(
                    "max_support_items exceeds the declared evidence window "
                    f"{MAX_EVIDENCE_WINDOW}; raising the evidence window is a "
                    "different contract, not a policy tweak")

    @staticmethod
    def min_layers_required() -> int:
        """门控族至少需要两层（一层就没有"分支"可言）。"""
        return 2

    def resolve(self, dimension_names: Sequence[str], width: int) -> int:
        """把声明的上下文维名解析成 **fed 坐标下标**（失败闭合，绝不猜下标）。

        解析与误差口径**同一个分桶实现**（`_observation_bucket_index`）——它就是把
        one-hot 观察喂给 `observation_bucket_means` 读回非零桶，因此"生长看的是哪一
        个坐标"与"误差对齐看的是哪一个桶"不可能各写一份。维名不在声明维序里、
        或解析出的坐标落在动作码区一律抛错。
        """
        declared = tuple(str(name) for name in dimension_names)
        if self.context_dimension not in declared:
            raise DNGrowthError(
                f"declared context dimension {self.context_dimension!r} is not part "
                "of this channel's declared observation dimensions; the declaration "
                "is refused instead of being silently dropped")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise DNGrowthError("a gated readout needs a positive observation width")
        index = declared.index(self.context_dimension)
        coordinate = _observation_bucket_index(index, width, len(declared))
        if coordinate >= width:
            raise DNGrowthError(
                f"declared context dimension {self.context_dimension!r} resolves to "
                f"coordinate {coordinate}, outside the observation region "
                f"(< {width}); a branch signal must be a declared observation "
                "coordinate")
        return coordinate

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "version": self.version,
            "context_dimension": self.context_dimension,
            "max_features": self.max_features,
            "max_layers": self.max_layers,
            "min_support_items": self.min_support_items,
            "min_distinct_values": self.min_distinct_values,
            "max_coordinates": self.max_coordinates,
            "l2_bound": self.l2_bound,
            "l1_bound": self.l1_bound,
            "max_condition_number": self.max_condition_number,
            "max_previews_per_cycle": self.max_previews_per_cycle,
        }
        # §U：两个声明开关**只在打开时**才进载荷 ⇒ 默认关闭的序列化（连同落进生长
        # 事件/控制态的字节）与修复前**逐字相同**（"默认关闭逐位不变"的第一级证据）。
        if self.normalized_direction_solve:
            payload["normalized_direction_solve"] = True
        if self.guard_prefix_search:
            payload["guard_prefix_search"] = True
        if self.decision_frame_columns_only:
            payload["decision_frame_columns_only"] = True
        # §Y：声明的支撑集上限**只在声明时**才进载荷 ⇒ 未声明时的序列化（连同落进
        # 生长事件/控制态的字节）与修复前**逐字相同**（"默认关闭逐位不变"第一级证据）。
        if self.max_support_items is not None:
            payload["max_support_items"] = int(self.max_support_items)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GatedReadoutPolicy":
        return cls(
            context_dimension=str(payload.get("context_dimension")),
            version=str(payload.get("version") or GATED_READOUT_POLICY_VERSION),
            max_features=int(payload.get("max_features",
                                         MAX_GATED_READOUT_FEATURES)),
            max_layers=int(payload.get("max_layers", MAX_GATED_READOUT_LAYERS)),
            min_support_items=int(payload.get("min_support_items", 4)),
            min_distinct_values=int(payload.get("min_distinct_values", 3)),
            max_coordinates=int(payload.get("max_coordinates", 8)),
            l2_bound=float(payload.get("l2_bound", 1.0)),
            l1_bound=float(payload.get("l1_bound", 2.0)),
            max_condition_number=float(payload.get("max_condition_number", 100.0)),
            max_previews_per_cycle=int(payload.get("max_previews_per_cycle", 2)),
            # §U：缺键 = 关闭（旧载荷逐字还原成同一份策略）。
            normalized_direction_solve=bool(
                payload.get("normalized_direction_solve", False)),
            guard_prefix_search=bool(payload.get("guard_prefix_search", False)),
            decision_frame_columns_only=bool(
                payload.get("decision_frame_columns_only", False)),
            # §Y：缺键 = 未声明（旧载荷逐字还原成同一份策略）。
            max_support_items=(
                None if payload.get("max_support_items") is None
                else int(payload.get("max_support_items"))))


# --- 投影候选的预览/尝试优先级（§L） ------------------------------------------
#
# **已证机制饿死**（真机 `data/g3-g2-L0c-1`，本工作项开工前逐条复算）：
# 投影候选每轮**构造出** 400–508 个（considered 562/轮），而预览名额只有
# `max_previews_per_cycle`（声明值 4）⇒ 每轮只有**最先构造的 4 个**（= 输出维号最小的
# 四个）被真实同图对账，其余按 `projection-preview-budget` 逐条拒绝
# （该根 9 轮合计 4276 constructed / 4240 preview-budget / 36 kept）。
# 更关键的是：这 36 个 kept 的投影候选**一个都没有进入生长事件**
# （43/43 条 `production_dn_growth` 事件的 pathway 只有 basis-only /
# residual-correction / hidden-readout，readout_coordinates 长度 ≤ 2 且 joint 者才非空）
# —— 因为选择端 `_select_hidden_candidates` 的**统一排序键**前缀是"动作耦合优先"
# （§I），投影候选在它之后，而每轮隐藏尝试额度只有 1 ⇒ 它连"被试一次"都拿不到。
# ⇒ 只重排**预览**名额在这批实测上**不可能改变任何决定**（kept 36 → attempted 0）。
#
# 修复是**版本化的尝试顺序**（只在显式声明时生效）：把"读出坐标里含**声明的**
# 答案/判定维"或"同时读观察区与动作码区"的候选排到前面。顺序**显式声明**如下：
#
#   tier 0：``readout_coordinates`` 与**声明的优先维**相交（条件 a）
#   tier 1：``readout_coordinates`` 里**同时**有 ``< input_dim``（观察区）与
#           ``>= input_dim``（动作码区）的坐标（条件 b）
#   tier 2：其余
#
# 同一 tier 内**确定性 tie-break**：按候选的**构造序**（观察节点迭代序 × 输出维号
# 升序）——即修复前的顺序，因此同 tier 内一个候选都不换位。
# 前缀整体作用在**同一张排序键**上（`_hidden_priority_sort_key`），并且投影族的
# **预览名额**按同一 tier 顺序发放（`_propose_projection_hidden`）。它不改变：
# 候选总数、任何门的判据、接受判据（含最小效应量）、任何权重、任何预算
# （`limit` / `max_attempts` / `MAX_HIDDEN_*` / `max_previews_per_cycle` 一字未改）；
# 被排到前面的候选仍要自己通过全部门才会被接受。
# 默认 ``None`` ⇒ 前缀为空元组 ⇒ 排序、预览顺序与候选载荷**逐位等同修复前**。
PROJECTION_PREVIEW_PRIORITY_VERSION = "dn-projection-preview-priority-v1"


@dataclass(frozen=True)
class ProjectionPreviewPriorityPolicy:
    """**声明的**投影候选预览/尝试优先级（默认 ``None`` = 关闭，逐位不变）。

    ``priority_dimensions`` 是**声明的观察维名**（有序，去空白）：它们的输出维下标由
    `resolve` 按与误差口径**同一个分桶实现**（`_observation_bucket_index`）解析——
    本模块不猜维名、不猜下标；解析不出来（维名不在本条通道自己声明的观察维序里）
    一律**失败闭合**，绝不静默丢掉一份声明。
    """

    priority_dimensions: tuple[str, ...]
    version: str = PROJECTION_PREVIEW_PRIORITY_VERSION

    def __post_init__(self) -> None:
        if self.version != PROJECTION_PREVIEW_PRIORITY_VERSION:
            raise DNGrowthError(
                f"unknown projection preview priority version {self.version!r}; "
                f"expected {PROJECTION_PREVIEW_PRIORITY_VERSION!r}")
        names = tuple(str(name).strip() for name in self.priority_dimensions)
        if not names:
            raise DNGrowthError(
                "a declared projection preview priority needs at least one "
                "priority dimension name; an empty declaration is refused instead "
                "of being read as 'off'")
        if any(not name for name in names):
            raise DNGrowthError(
                "a declared projection preview priority dimension name cannot be "
                "empty")
        object.__setattr__(self, "priority_dimensions", names)

    def resolve(self, dimension_names: Sequence[str], width: int) -> tuple[int, ...]:
        """维名 → 输出维下标（有序、去重；分桶规则与误差口径**同一个实现**）。

        解析不出来的维名、或解析出的下标越过声明宽度一律抛错：那时给出任何优先维
        都是编的。重复维名（或两个维名落进同一个桶）**去重**而不是报错——这是一份
        "哪些维算优先"的集合声明，不是"一维一个目标"的映射（后者是判定监督的规则）。
        """
        declared = tuple(str(name) for name in dimension_names)
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise DNGrowthError(
                "projection preview priority needs a positive output width")
        resolved: list[int] = []
        for name in self.priority_dimensions:
            if name not in declared:
                raise DNGrowthError(
                    f"declared projection preview priority dimension {name!r} is "
                    "not part of this channel's declared observation dimensions; "
                    "the declaration is refused instead of being silently dropped")
            index = declared.index(name)
            bucket = _observation_bucket_index(index, width, len(declared))
            if bucket not in resolved:
                resolved.append(bucket)
        return tuple(resolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "priority_dimensions": list(self.priority_dimensions),
            "tier_rule": (
                "0 = the candidate's readout coordinates include a declared "
                "priority dimension; 1 = the readout coordinates include both an "
                "observation coordinate (< input_dim) and an action-code "
                "coordinate (>= input_dim); 2 = the rest"),
            "tie_break": ("construction order (observation-node iteration order, "
                          "then output dimension ascending)"),
            "changes_any_gate": False,
            "changes_any_budget": False,
        }

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any],
    ) -> "ProjectionPreviewPriorityPolicy":
        return cls(
            version=str(payload.get("version")),
            priority_dimensions=tuple(
                str(name) for name in (payload.get("priority_dimensions") or ())))


# --- 门控候选的尝试顺序（R2e） ------------------------------------------------
#
# **与 §L 是同一堵墙、同一份实现**。R2d 真机（`data/r2-gated-fix-1`，9 轮）实测：
# 门控族 `considered 887 / constructed 18 / previewed 18 / reconciled 18 / kept 18`
# 但 **`entered_evaluation 0` / `accepted 0`** —— 候选**造出来了、也拿到了预览名额**
# （每轮 2 条 = 声明值 `max_previews_per_cycle`，预览这一关**不是**瓶颈），却一条都没
# 进判定。原因与 §L 在 `data/g3-g2-L0c-1` 上核到的**是同一处代码**：`propose_hidden`
# 把门控候选与其它族混进**同一个**排序键（`_hidden_priority_sort_key`），由
# `_select_hidden_candidates` 取前 `limit` 条，而 `limit = MAX_HIDDEN_CANDIDATES_PER_CYCLE
# = 1` ⇒ 18 条门控候选被其它族挤掉，`evaluate_hidden` 一次都没被调用。
#
# §L 的解法是"把同一条声明规则也作用在**隐藏候选尝试顺序**上"（它的原文：只重排预览
# 名额在这批实测上不可能改变任何决定）。R2e **复用的就是这一条已经声明、已经验收过的
# 机制**：给门控候选一个**显式声明的 tier**，写在**同一份实现**里
# （`_preview_priority_prefix` —— 没有第二份排序键、没有第二个选择器）。
#
#   tier `gated_tier`（声明值 0）：候选带 `gated=True`（门控族构造出来的）
#   tier `other_tier`（声明值 1）：其余全部候选
#
# 同一 tier 内**确定性 tie-break**：回落到既有排序键（动作耦合前缀 + 修复前排序键），
# 因此非门控候选之间**一个都不换位**（前缀对它们是同一个常数）。
#
# **不做什么（红线）**：不加预览名额、不加候选/尝试预算（`limit` / `max_previews_per_cycle`
# / `MAX_HIDDEN_*` / `max_attempts` 一字未改）、不改任何门/判据/权重。它只决定
# "同一批候选里**谁先被试**"；被排到前面的候选仍要自己通过全部门（留出门 / 逐维配对门
# / 结构健康门 / 最小效应量）才会被接受。真机 `data/r2-gated-fix-1` 的预览名额本来就被
# 门控族用满（`previewed = 2/轮 = max_previews_per_cycle`）⇒ 预览侧**无墙可修**，
# 因此本工作项**不动**门控族的预览顺序（与 §L 在投影族上改预览顺序的情形不同，理由
# 是落盘实测：那里 constructed 400–508 vs previews 4，这里 previewed 恰好等于声明上界）。
#
# 默认 `None` ⇒ 前缀为空元组 ⇒ 排序、选择与候选载荷**逐位等同修复前**。
GATED_ATTEMPT_PRIORITY_VERSION = "dn-gated-attempt-priority-v1"
# 声明的 tier 取值：门控族在前（0 < 1）。两个数都是**声明**，不是从数据里调出来的；
# 本策略刻意**不提供**任何可调数值入口（`--dn-gated-attempt-priority` 是开关），
# 因此不可能被当成一个"权重旋钮"来试。
GATED_ATTEMPT_TIER_GATED = 0
GATED_ATTEMPT_TIER_OTHER = 1


@dataclass(frozen=True)
class GatedAttemptPriorityPolicy:
    """**声明的**门控候选尝试优先级（默认 ``None`` = 关闭，排序逐位不变）。

    与 §L 的 `ProjectionPreviewPriorityPolicy` **共用同一份实现**：tier 由
    `_preview_priority_prefix` 返回、由 `_hidden_priority_sort_key` 拼接进唯一的排序键。
    两个 tier 是策略的字段（进 control_state、恢复时逐字对账），不是散落的常数。
    """

    version: str = GATED_ATTEMPT_PRIORITY_VERSION
    gated_tier: int = GATED_ATTEMPT_TIER_GATED
    other_tier: int = GATED_ATTEMPT_TIER_OTHER

    def __post_init__(self) -> None:
        if self.version != GATED_ATTEMPT_PRIORITY_VERSION:
            raise DNGrowthError(
                f"unknown gated attempt priority version {self.version!r}; "
                f"expected {GATED_ATTEMPT_PRIORITY_VERSION!r}")
        for name, value in (("gated_tier", self.gated_tier),
                            ("other_tier", self.other_tier)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DNGrowthError(
                    f"gated attempt priority {name} must be a non-negative integer; "
                    f"got {value!r}")
        if self.gated_tier == self.other_tier:
            # 两个 tier 相同 ⇒ 前缀对每个候选都是同一个常数 ⇒ 一个候选都不换位。
            # 一条**空转**的声明是"看起来打开了、其实没打开"，因此失败闭合。
            raise DNGrowthError(
                "gated attempt priority needs two distinct tiers; a declaration "
                "whose tiers are equal would order nothing and is refused instead "
                "of being read as 'off'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "gated_tier": int(self.gated_tier),
            "other_tier": int(self.other_tier),
            "tier_rule": (
                "the attempt order prefix is the declared tier: candidates built by "
                "the gated layered family (gated=True) take gated_tier, every other "
                "candidate takes other_tier; lower tier is attempted first"),
            "tie_break": ("within one tier the pre-existing key decides "
                          "(action-coupled prefix, then the pre-fix sort key), so no "
                          "two non-gated candidates change places relative to each "
                          "other"),
            "composition": (
                "when the projection preview priority is declared too, its tier is "
                "the first element of the same prefix tuple (declared concatenation "
                "order: projection tier, then gated tier)"),
            "changes_any_gate": False,
            "changes_any_budget": False,
            "changes_any_preview_slot": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GatedAttemptPriorityPolicy":
        return cls(
            version=str(payload.get("version")),
            gated_tier=int(payload.get("gated_tier", GATED_ATTEMPT_TIER_GATED)),
            other_tier=int(payload.get("other_tier", GATED_ATTEMPT_TIER_OTHER)))


# --- 接受判据的最小效应量（D1/R3） -------------------------------------------
#
# **为什么必须加**：真机 `data/step2-goalbind-L0-3` 上有一条 `hidden-readout
# dim 512` 以 `dimension_paired_gain = 0.000803`（该维绝对误差改善 **0.08%**）被
# 接受并记作一次"结构生长"；同一批里 `dim 518` 的 `0.75` 才是真正的结构变化。
# 判据此前只要求"改善超过配对标准误"（`gain > paired_se`），于是一个**统计上显著
# 但物理上不值一提**的改善也会占掉一次生长额度和一个世代。
#
# **下限从哪来（不是从数据里调出来的常数）**：观察编码的值域是**单位区间 [0, 1]**
# （声明的事实：`DNInferenceAudit` 在构造时强制 `0 ≤ a ≤ 1`），目标口径是
# `dn-objective-raw-unit-sum-v1`（原始单位逐维求和）⇒ "1.0 = **一个完整的观察维
# 幅度**"。于是下限直接声明成单位区间的一个比例，与观察量程同轴、与维数无关。
ACCEPTANCE_EFFECT_POLICY_VERSION = "paired-dimension-min-effect-v1"
# 最小效应量 = 单位观察区间的 1%（0.01 预测单位）。它比**符号身份编码**的最小
# 间隔（`declared-symbol-identity-v1`：(k+1)/(N+1) ⇒ 相邻符号间隔 1/(N+1) ≥ 1/11
# ≈ 0.0909）小一个数量级 ⇒ 它排除的是"比编码自身的分辨率还小"的改善，
# 而不是任何一种真实的结构变化。
MIN_PAIRED_EFFECT_SIZE = 0.01


@dataclass(frozen=True)
class AcceptanceEffectPolicy:
    """版本化的**最小效应量**声明（只在显式启用时叠加在配对判据之上）。

    它**只加一条**：``paired_gain >= min_effect_size``（绝对值下限，单位 = 预测
    单位）。既有的三条（配对改善 > 配对标准误、总账不得被拖差、逐条改善占比
    ≥ 2/3）**一条不改**——因此这是**更严**的判据，不是放松。
    """

    version: str = ACCEPTANCE_EFFECT_POLICY_VERSION
    min_effect_size: float = MIN_PAIRED_EFFECT_SIZE

    def __post_init__(self) -> None:
        if self.version != ACCEPTANCE_EFFECT_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown acceptance effect policy version {self.version!r}; "
                f"expected {ACCEPTANCE_EFFECT_POLICY_VERSION!r}")
        value = self.min_effect_size
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0.0:
            raise DNGrowthError(
                "min_effect_size must be a finite positive number (prediction "
                "units; the observation range is the declared unit interval)")

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "min_effect_size": self.min_effect_size}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AcceptanceEffectPolicy":
        return cls(
            version=str(payload.get("version")),
            min_effect_size=float(payload.get("min_effect_size")))


# ---------------------------------------------------------------------------
# K1（§K）：**判定成为一等可学目标** —— 声明的监督配对（默认关闭）
# ---------------------------------------------------------------------------
# 为什么（坑 7，有证据）：判定只进三处"改行为"的地方（身份级后果门、情境条件化、
# 探索分层），**不进预测/生长**：`DNTransitionEvidence` 没有 verdict 字段，于是
# "这一次产出被环境判成什么"在**结构上**无法被拟合。本段加两件**声明式**的东西：
#
#   1. 转移证据可以**带着**这一次的真实判定（以及它的配对键：情境 / 题内容身份；
#      动作身份本来就在证据上）——默认字段为空 ⇒ 未声明的运行逐位不变；
#   2. 生长可以在**声明的目标维**上把目标从"下一帧该维的观察值"换成"这一次产出被
#      环境判成什么"（该维自己指示的那个判定），走的还是**同一条闭式残差通路**
#      （`propose` 的系统性残差 + 仿射增量）与**同一批门**（留出门、逐维配对门、
#      结构健康门、最小效应量）——**不新增门、不放宽门、不改任何权重**。
#
# 目标维按**声明的观察维名**给出（运行时按声明的维序解析成输出维下标；生长模块
# 不认识任何环境、维名或任务）。
VERDICT_SUPERVISION_VERSION = "dn-verdict-supervision-v1"
VERDICT_SUPERVISION_SCHEMA = "dn-verdict-supervision-policy-v1"
# 被监督的判定 token = 环境验证器自己声明的三值（来源 = 核心层的枚举，唯一一份）。
# `UNVERIFIED` **不是**一次判定（"没有判定" ≠ "一次判定"），因此绝不参与配对。
VERDICT_SUPERVISION_TOKENS: tuple[str, ...] = (
    VerificationStatus.VERIFIED.value,
    VerificationStatus.FAILED.value,
    VerificationStatus.INCONCLUSIVE.value,
)
# 声明的指示值：目标 = "这一维自己指示的那个判定**真的发生了**" ⇒ 1.0 / 0.0。
# 与观察编码里的判定指示维（`self_verdict_*`：恰好一维为 1.0）同一个语义、同一个
# 单位区间；因此监督目标与观察目标同轴，最小效应量的单位（单位区间）不变。
VERDICT_SUPERVISION_INDICATOR_ON = 1.0
VERDICT_SUPERVISION_INDICATOR_OFF = 0.0


# ---------------------------------------------------------------------------
# §AD（= §Z §5.1/§5.2）：**时间线存储 + 判定只走时间线**（默认关闭）
# ---------------------------------------------------------------------------
# 为什么（已实测）：判定今天进了三个地方，**都不是"独立信号"**；而且帧里的四个判定
# 指示维是**上一条转移的判定**（`reports/T/numbers.txt` 第 5 段：VERIFIED 的 30 行里
# 28 行 failed=1、只有 2 行 verified=1）⇒ 任何"把帧里的判定当本条的判定"的消费者都
# 读的是一格错位的数。
#
# 本段加三件**声明式、默认关闭**的东西：
#   1. `TimelinePolicy`：声明"判定按**位置**存、按**位置**读"（回读上界**复用**
#      已声明的 `MAX_EVIDENCE_WINDOW`，**不新增数值**）；
#   2. 两个**只读**回读 API（①"上一次的判定是什么" ②"N 步之前发生了什么"），
#      定义在**本条通道自己已有的窗口**上（`_split_window` 的同一份窗口）；
#   3. **判定只走时间线**：声明时，判定监督的目标值由时间线按 `time_index` 读出
#      （`_target_value` 是**唯一**的目标口径替换点），帧里的判定维**降级为只读
#      事实**（不进任何目标、不进任何门控）；读不出来（不在时间线里 / 窗口不足）
#      **失败闭合**——那一条不进门控、不落账为"已对齐"，绝不补、不猜、不用别的行顶替。
#
# 红线（与其它声明式策略同一条）：不改任何门/判据/权重/预算/阈值，一个数都不改。
TIMELINE_VERSION = "dn-timeline-v1"
TIMELINE_SCHEMA = "dn-timeline-policy-v1"
TIMELINE_FACT_SCHEMA = "dn-timeline-fact-v1"
TIMELINE_ALIGNMENT_SCHEMA = "dn-timeline-alignment-v1"
# 回读"没有可核的事实"的稳定原因码（闭集；只记账，不参与任何判定）。
TIMELINE_REFUSAL_CODES: tuple[str, ...] = (
    "time-index-not-in-timeline",   # t 不在时间线里
    "no-earlier-verdict",           # 没有严格小于 t 的条目
    "window-shorter-than-steps",    # 窗口不足 N 步
    "no-declared-verdict",          # 那一条没有已声明的判定
    "position-fact-unavailable",    # 帧自报的位置事实取不到
    "position-not-in-timeline",     # 帧自报的那条产出不在时间线里
)


@dataclass(frozen=True)
class TimelinePolicy:
    """**声明的**时间线存储（默认 ``None`` = 关闭，逐位不变）。

    与其它声明式策略同一条纪律：它只决定"判定**按位置**存/读"，**不加任何预算/
    名额/门/判据/权重**，也**不带任何数值参数** —— 回读上界**复用**已声明的
    ``MAX_EVIDENCE_WINDOW``（64），不新增一个可被当旋钮拧的数。
    """

    version: str = TIMELINE_VERSION

    def __post_init__(self) -> None:
        if self.version != TIMELINE_VERSION:
            raise DNGrowthError(
                f"unknown timeline policy version {self.version!r}; expected "
                f"{TIMELINE_VERSION!r}")

    @property
    def readback_bound(self) -> int:
        """回读窗口的上界：**已声明的** `MAX_EVIDENCE_WINDOW`（不新增数值）。"""
        return int(MAX_EVIDENCE_WINDOW)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TIMELINE_SCHEMA,
            "version": self.version,
            "fact_schema": TIMELINE_FACT_SCHEMA,
            "readback_bound": self.readback_bound,
            "readback_bound_source": "MAX_EVIDENCE_WINDOW (already declared)",
            "readback": [
                "last-verdict-before: the verdict of the most recent timeline "
                "entry whose time_index is STRICTLY less than t",
                "window-before: the (time_index, verdict) list of the entries in "
                "[t-N, t), N <= readback_bound",
            ],
            "failure_closed": (
                "t not in the timeline / window shorter than N / no declared "
                "verdict ⇒ the answer is 'no checkable fact', never a substitute"),
            "verdict_is_read_only_fact": True,
            "changes_any_gate": False,
            "changes_any_budget": False,
            "changes_any_weight": False,
            "carries_answer_or_arithmetic_rule": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TimelinePolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("a timeline policy must be a mapping")
        if payload.get("schema") not in (None, TIMELINE_SCHEMA):
            raise DNGrowthError(
                f"unknown timeline policy schema {payload.get('schema')!r}")
        return cls(version=str(payload.get("version") or TIMELINE_VERSION))


def timeline_entries(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """把一批池条目规范化成**时间线条目**（纯函数；可逐字复算）。

    只保留时间线自己的七个字段；``time_index`` 必须是**非负整数**且**严格单调**
    （同一份时间线里两个条目共用一个位置是不可核的），判定必须是已声明的三值或
    ``None``（没有判定）。任何不符一律抛错——宁可拒绝整条时间线，也不给一条
    位置含糊的账。
    """
    entries: list[dict[str, Any]] = []
    previous: int | None = None
    for row in rows:
        if not isinstance(row, Mapping):
            raise DNGrowthError("a timeline entry must be a mapping")
        index = row.get("time_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise DNGrowthError(
                "a timeline entry needs a non-negative integer time_index; got "
                f"{index!r}")
        if previous is not None and index <= previous:
            raise DNGrowthError(
                f"timeline time_index must be strictly increasing; got {index!r} "
                f"after {previous!r}")
        previous = index
        verdict = row.get("verdict")
        if verdict is not None and verdict not in VERDICT_SUPERVISION_TOKENS:
            raise DNGrowthError(
                f"undeclared verdict token {verdict!r} on the timeline; the "
                f"declared tokens are {list(VERDICT_SUPERVISION_TOKENS)}")
        entries.append({
            "time_index": int(index),
            "episode_ref": row.get("episode_ref"),
            "decision_frame_id": row.get("decision_frame_id"),
            "verdict": verdict,
            "verdict_fact_index": row.get("verdict_fact_index"),
            "object_token": row.get("object_token"),
            "tag_size": row.get("tag_size"),
        })
    return tuple(entries)


def timeline_last_verdict(
    entries: Sequence[Mapping[str, Any]], time_index: int,
) -> dict[str, Any]:
    """**回读①**："上一次的判定是什么" —— 严格小于 ``t`` 的**最近一条**。

    返回 ``{"verdict": …, "time_index": …, "refusal": …}``。失败闭合（三种情形
    各自给稳定原因码，**绝不**用别的行顶替）：``t`` 不在时间线里 ⇒
    ``time-index-not-in-timeline``；没有严格小于 ``t`` 的条目 ⇒
    ``no-earlier-verdict``；最近那条自己没有已声明判定 ⇒ ``no-declared-verdict``。
    """
    if isinstance(time_index, bool) or not isinstance(time_index, int):
        raise DNGrowthError("a timeline readback needs an integer time_index")
    ordered = tuple(entries)
    known = any(int(row["time_index"]) == int(time_index) for row in ordered)
    if not known:
        return {"verdict": None, "time_index": None,
                "refusal": "time-index-not-in-timeline"}
    earlier = [row for row in ordered if int(row["time_index"]) < int(time_index)]
    if not earlier:
        return {"verdict": None, "time_index": None, "refusal": "no-earlier-verdict"}
    row = earlier[-1]
    verdict = row.get("verdict")
    if verdict is None:
        return {"verdict": None, "time_index": int(row["time_index"]),
                "refusal": "no-declared-verdict"}
    return {"verdict": str(verdict), "time_index": int(row["time_index"]),
            "refusal": None}


def timeline_window(
    entries: Sequence[Mapping[str, Any]], time_index: int, steps: int,
) -> dict[str, Any]:
    """**回读②**："N 步之前发生了什么" —— 窗口 ``[t-N, t)`` 的条目列表。

    ``steps`` 必须落在 ``1..MAX_EVIDENCE_WINDOW``（复用已声明的上界，不新增数值）。
    失败闭合：``t`` 不在时间线里 / 窗口里的条目数不足 ``N`` ⇒ ``items`` 为 ``None``
    并给稳定原因码，**不补、不猜、不用别的行顶替**。
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise DNGrowthError("timeline window steps must be a positive integer")
    if steps > int(MAX_EVIDENCE_WINDOW):
        raise DNGrowthError(
            f"timeline window steps {steps} exceeds the declared readback bound "
            f"MAX_EVIDENCE_WINDOW = {int(MAX_EVIDENCE_WINDOW)}; raising that bound "
            "is a different contract")
    if isinstance(time_index, bool) or not isinstance(time_index, int):
        raise DNGrowthError("a timeline readback needs an integer time_index")
    ordered = tuple(entries)
    known = any(int(row["time_index"]) == int(time_index) for row in ordered)
    if not known:
        return {"items": None, "steps": int(steps),
                "refusal": "time-index-not-in-timeline"}
    earlier = [row for row in ordered if int(row["time_index"]) < int(time_index)]
    window = earlier[-int(steps):]
    if len(window) < int(steps):
        return {"items": None, "steps": int(steps),
                "refusal": "window-shorter-than-steps"}
    return {
        "items": [{"time_index": int(row["time_index"]),
                   "verdict": row.get("verdict"),
                   "object_token": row.get("object_token"),
                   "tag_size": row.get("tag_size")} for row in window],
        "steps": int(steps),
        "refusal": None,
    }


def timeline_lag_histogram(lags: Sequence[int | None]) -> dict[str, Any]:
    """``frame_verdict_lag`` 的**直方图**（只读记账；不参与任何判定）。

    ``lags`` 是每条转移的"帧自报的判定序号与本条 ``time_index`` 的差"；``None`` =
    那一条**没有可核的事实**（帧自报的位置取不到 / 那条产出不在时间线里），单独
    计数并如实报 —— **绝不**当成 0（那会把"没测到"伪装成"对齐"）。
    """
    counts: dict[str, int] = {}
    unresolved = 0
    for lag in lags:
        if lag is None:
            unresolved += 1
            continue
        counts[str(int(lag))] = counts.get(str(int(lag)), 0) + 1
    return {
        "items": len(lags),
        "unresolved": unresolved,
        "histogram": dict(sorted(counts.items(), key=lambda pair: int(pair[0]))),
        "is_constant_zero": bool(counts) and set(counts) == {"0"},
    }


# ---------------------------------------------------------------------------
# §AE（= §Z §4.1/§4.2/§4.3）：**对象身份 + 范围声明**（默认关闭、**无任何数值旋钮**）
# ---------------------------------------------------------------------------
# 为什么需要它（§Z §4.3 在真实转移上实测）：帧**只声明起点不声明终点**
# （`statement_start_offset`），槽位里落在语句之后的是**后文**（等号、下一个算式、
# 散文里的数字会顶进槽位）⇒ 同一道题在不同窗口位置给出**不同**的槽位取值
# （q-supervised-dim-1 上 **20/20 道题**在 41 维内容块上都有 >1 个取值）。
# 因此"身份"缺的不是一个哈希，而是**对象的范围**。本段落地三件事：
#   * **身份块** = **运行自己声明的**内容块（`block_source` 闭集 v1 只有
#     ``declared-frame-content-block``）：声明入口给**维名 + 槽位下标**，本模块
#     不认识任何模态、词表或语义（文字通道声明的是语句框架槽位）；
#   * **范围（extent）** = **帧合同声明的对象长度**（`extent_source` 闭集 v1 只有
#     ``declared-object-extent``）：它是**位置事实**，由**环境自己的验证器**给出
#     （帧载荷里的那一行 + 帧自己的事实块），**不是主体侧的规则**；
#   * **身份令牌** ``token(D)`` = canonical(块内每一维的**已声明**取值)：逐位比较
#     （float64 位模式，``float.hex()``），**不引入任何容差**。
# 令牌是**帧自己已声明坐标的纯函数**：不依赖时间、帧序号、窗口偏移、历史 ⇒
# 同一个东西两次出现给出同一个 token；不同东西不撞成同一个。
# **一个数都不加**：没有阈值、没有容差、没有上界旋钮、没有名额。
OBJECT_IDENTITY_VERSION = "dn-object-identity-v1"
OBJECT_IDENTITY_SCHEMA = "dn-object-identity-policy-v1"
OBJECT_IDENTITY_FACT_SCHEMA = "dn-object-identity-fact-v1"
# 令牌自己的声明名字（写进池事实 `timeline_facts` 与逐轮落账）。
OBJECT_TOKEN_SCHEMA = "dn-object-token-v1"
# `block_source` / `extent_source` 是**闭集**（v1 各只有一个成员；未知取值失败闭合，
# 绝不静默回退到另一条来源）。
OBJECT_IDENTITY_BLOCK_SOURCES: tuple[str, ...] = ("declared-frame-content-block",)
OBJECT_IDENTITY_EXTENT_SOURCES: tuple[str, ...] = ("declared-object-extent",)
# "没有可核的事实"的稳定原因码（闭集；只记账，不参与任何判定；**绝不补、不猜**）。
OBJECT_TOKEN_REFUSAL_CODES: tuple[str, ...] = (
    "no-decision-frame",                   # 这一条没有解析出决策帧身份
    "decision-frame-not-in-frame-ledger",  # 决策帧不在运行时的帧账本里
    "frame-fact-unavailable",              # 环境自己的身体读不到那一帧的声明事实
    "no-declared-extent",                  # 那一帧的事实里没有已声明的对象长度
    "extent-outside-declared-block",       # 声明的长度落在块外（< 1 或 > 槽位数）
    "content-block-not-declared",          # 这条通道没有声明内容块
    "content-block-dimension-missing",     # 声明的块维名不在观察维序里
    "frame-values-width-mismatch",         # 帧值与观察维序宽度不一致
)


@dataclass(frozen=True)
class ObjectIdentityPolicy:
    """**声明的**对象身份（默认 ``None`` = 关闭，逐位不变；**没有数值字段**）。

    与其它声明式策略同一条纪律：它只决定"身份从哪里来"（内容块的**来源**与对象长度
    的**来源**），**不加任何门/判据/权重/预算/阈值**，也**不带任何可被当旋钮拧的数**
    —— 块内取值逐位比较、令牌由声明公式给出，没有容差、没有上界、没有名额。
    两个来源都是**闭集**（v1 各只有一个成员）：块来自**运行自己声明的**内容块维名，
    对象长度来自**帧合同声明的**位置事实（由环境自己的验证器给出）。
    """

    version: str = OBJECT_IDENTITY_VERSION
    block_source: str = OBJECT_IDENTITY_BLOCK_SOURCES[0]
    extent_source: str = OBJECT_IDENTITY_EXTENT_SOURCES[0]

    def __post_init__(self) -> None:
        if self.version != OBJECT_IDENTITY_VERSION:
            raise DNGrowthError(
                f"unknown object identity policy version {self.version!r}; "
                f"expected {OBJECT_IDENTITY_VERSION!r}")
        if self.block_source not in OBJECT_IDENTITY_BLOCK_SOURCES:
            # 未知来源失败闭合：一条"看起来声明了、其实没有实现"的来源是空转声明。
            raise DNGrowthError(
                f"unknown object identity block source {self.block_source!r}; the "
                f"declared sources are {list(OBJECT_IDENTITY_BLOCK_SOURCES)}")
        if self.extent_source not in OBJECT_IDENTITY_EXTENT_SOURCES:
            raise DNGrowthError(
                f"unknown object identity extent source {self.extent_source!r}; the "
                f"declared sources are {list(OBJECT_IDENTITY_EXTENT_SOURCES)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": OBJECT_IDENTITY_SCHEMA,
            "version": self.version,
            "block_source": self.block_source,
            "extent_source": self.extent_source,
            "fact_schema": OBJECT_IDENTITY_FACT_SCHEMA,
            "token_schema": OBJECT_TOKEN_SCHEMA,
            "token_rule": (
                "token(D) = canonical(the DECLARED value of every dimension in the "
                "block, in declared order); each value is compared bitwise "
                "(float64 bit pattern, float.hex()), with NO tolerance"),
            "block_rule": (
                "the block is the frame's own declared content block (declared "
                "dimension names + their declared slot indices) restricted to the "
                "declared object extent: block(D) = {content dimension d : "
                "slot(d) < L(D)}"),
            "extent_rule": (
                "L(D) is the object length the FRAME CONTRACT declares as a POSITION "
                "fact; it comes from this environment's own verifier (the statement "
                "it recognised), never from a rule on the subject side and never "
                "from a statistic"),
            "refusal_codes": list(OBJECT_TOKEN_REFUSAL_CODES),
            "carries_answer_or_arithmetic_rule": False,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
            "has_numeric_knobs": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ObjectIdentityPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("an object identity policy must be a mapping")
        if payload.get("schema") not in (None, OBJECT_IDENTITY_SCHEMA):
            raise DNGrowthError(
                f"unknown object identity policy schema {payload.get('schema')!r}")
        return cls(
            version=str(payload.get("version") or OBJECT_IDENTITY_VERSION),
            block_source=str(payload.get("block_source")
                             or OBJECT_IDENTITY_BLOCK_SOURCES[0]),
            extent_source=str(payload.get("extent_source")
                              or OBJECT_IDENTITY_EXTENT_SOURCES[0]))


def object_block_values(
    *, dimension_names: Sequence[str], values: Sequence[float],
    content_block: Mapping[str, Any], extent: int,
) -> tuple[tuple[str, float], ...]:
    """一帧的已声明坐标 + **已声明的对象长度** → 身份块（声明顺序；失败闭合）。

    规则（可复算，写死）：按**内容块自己的声明顺序**逐项取 ``(维名, 槽位下标)``，
    只保留 ``slot < extent`` 的项，取值 = 该维名在**这条通道声明的观察维序**里的那
    一维的值。声明块里出现一个不属于该维序的维名、宽度不一致、长度落在块外
    ⇒ **抛错**（宁可拒绝，也不给一个"看起来对"的块）。
    """
    declared = tuple(str(name) for name in dimension_names)
    row = tuple(values)
    if len(row) != len(declared):
        raise DNGrowthError(
            f"the frame carries {len(row)} values but this channel declares "
            f"{len(declared)} observation dimensions; a frame's values are only "
            "readable against the dimension order they were declared with")
    if not isinstance(content_block, Mapping):
        raise DNGrowthError("the declared content block must be a mapping")
    names = content_block.get("dimension_names")
    slots = content_block.get("slot_indices")
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) or not names:
        raise DNGrowthError(
            "the declared content block must name at least one dimension")
    if isinstance(slots, (str, bytes)) or not isinstance(slots, Sequence) \
            or len(slots) != len(names):
        raise DNGrowthError(
            "the declared content block must give one slot index per dimension")
    width = max(int(slot) for slot in slots) + 1
    if isinstance(extent, bool) or not isinstance(extent, int) \
            or extent < 1 or extent > width:
        raise DNGrowthError(
            f"the declared object extent {extent!r} is outside the declared "
            f"content block (1..{width})")
    block: list[tuple[str, float]] = []
    for name, slot in zip(names, slots):
        if int(slot) >= int(extent):
            continue
        key = str(name)
        if key not in declared:
            raise DNGrowthError(
                f"the declared content block names dimension {key!r}, which is not "
                "part of this channel's declared observation dimensions")
        block.append((key, float(row[declared.index(key)])))
    if not block:
        raise DNGrowthError(
            "the declared object extent selects no dimension at all; an empty "
            "block has no identity")
    return tuple(block)


def object_block_canonical(block: Sequence[tuple[str, float]]) -> str:
    """身份块 → **规范串**（纯函数；逐位、无容差；令牌就是它的摘要）。

    每一维写成 ``维名=float64 位模式的十六进制``（``float.hex()`` 是双精度值的**无损**
    规范写法），按声明顺序用 ``|`` 连接。**没有容差、没有四舍五入、没有近似**：
    两个块给出同一个规范串 ⇔ 它们的维名序列与每一个 float64 位模式都逐位相同。
    """
    entries: list[str] = []
    for item in block:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise DNGrowthError(
                f"an identity block entry must be a (dimension, value) pair; got "
                f"{item!r}")
        name, value = str(item[0]), item[1]
        if not name:
            raise DNGrowthError("an identity block needs non-empty dimension names")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DNGrowthError(
                f"the declared value of {name!r} must be a real number")
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise DNGrowthError(
                f"the declared value of {name!r} must be finite")
        entries.append(f"{name}={number.hex()}")
    if not entries:
        raise DNGrowthError("an empty identity block has no identity")
    return "|".join(entries)


def object_identity_token(block: Sequence[tuple[str, float]]) -> str:
    """身份块 → **对象身份令牌**（纯函数；帧自己已声明坐标的函数）。

    令牌 = ``dn-object-token-v1:<规范串的 sha256 前 32 位十六进制>``；规范串由
    `object_block_canonical` 给出（逐位、无容差）。它**不依赖**时间、帧序号、窗口
    偏移或历史——块相同的两次出现必然给出同一个令牌。
    """
    canonical = object_block_canonical(block)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return f"{OBJECT_TOKEN_SCHEMA}:{digest}"


def _object_identity_fact(
    *, token: str | None, block_size: int | None, extent: int | None,
    refusal: str | None, source: str, canonical: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": OBJECT_IDENTITY_FACT_SCHEMA,
        "object_token": token,
        "object_block_size": block_size,
        "object_extent": extent,
        "object_token_source": source,
        # 令牌对应的**规范串**（= 块本身；令牌是它的摘要）。它让"同一个令牌的全部
        # 出现，块取值逐位相同"这条判据**可以直接核对**，而不是只能相信摘要。
        "object_block_canonical": canonical,
        "refusal": refusal,
    }


def declared_object_token(
    *, dimension_names: Sequence[str], values: Sequence[float],
    content_block: Any, extent: Any, source: str, refusal: str | None = None,
) -> dict[str, Any]:
    """**唯一**的对象身份事实实现：一帧的已声明坐标 → 令牌（失败闭合）。

    返回 ``dn-object-identity-fact-v1``：``object_token`` / ``object_block_size`` /
    ``object_extent`` / ``object_token_source`` / ``object_block_canonical`` /
    ``refusal``。任何一步读不出来（没有声明内容块 / 长度缺失或落在块外 / 维名不在
    观察维序里 / 宽度不符）⇒ 令牌与块大小都是 ``None``、``refusal`` 是**稳定原因码**，
    **绝不补一个值、绝不猜一个块、绝不用邻近的帧顶替**。

    ``refusal`` 是给**调用方**用的入口：当调用方已经知道读不出来的原因（例如"这一条
    没有决策帧身份"或"环境读不到那一帧的事实"）时，它把那个稳定原因码传进来，本条
    照旧失败闭合（令牌为 ``None``）——**原因码不会被改写成另一个原因**。
    """
    if refusal is not None:
        code = str(refusal)
        return _object_identity_fact(
            token=None, block_size=None, extent=None, refusal=code, source=code)
    if not isinstance(content_block, Mapping):
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="content-block-not-declared", source="content-block-not-declared")
    names = content_block.get("dimension_names")
    slots = content_block.get("slot_indices")
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) or not names \
            or isinstance(slots, (str, bytes)) or not isinstance(slots, Sequence) \
            or len(slots) != len(names):
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="content-block-not-declared", source="content-block-not-declared")
    declared = tuple(str(name) for name in dimension_names)
    if extent is None:
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="no-declared-extent", source="no-declared-extent")
    width = max(int(slot) for slot in slots) + 1
    if isinstance(extent, bool) or not isinstance(extent, int) \
            or extent < 1 or extent > width:
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="extent-outside-declared-block",
            source="extent-outside-declared-block")
    if len(tuple(values)) != len(declared):
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="frame-values-width-mismatch",
            source="frame-values-width-mismatch")
    for name in names:
        if str(name) not in declared:
            return _object_identity_fact(
                token=None, block_size=None, extent=None,
                refusal="content-block-dimension-missing",
                source="content-block-dimension-missing")
    try:
        block = object_block_values(
            dimension_names=declared, values=values,
            content_block=content_block, extent=int(extent))
    except DNGrowthError:
        return _object_identity_fact(
            token=None, block_size=None, extent=None,
            refusal="extent-outside-declared-block",
            source="extent-outside-declared-block")
    return _object_identity_fact(
        token=object_identity_token(block), block_size=len(block),
        extent=int(extent), refusal=None, source=str(source),
        canonical=object_block_canonical(block))


# ---------------------------------------------------------------------------
# §AF（= §Z §3.1/§3.3/§3.4）：**资格痕迹（tag）**（默认关闭、**无任何数值旋钮**）
# ---------------------------------------------------------------------------
# 为什么需要它（§33 + §T/§V + §41 的证据链）：判定监督改的是"**被拟合那一维**的目标
# 值"，而"**读哪一列**"从来没有任何东西携带"做决定时哪些坐标在场"。§Z 的 E1 就是
# 那条**资格痕迹**：一次决策发生的那一刻，**任务内容坐标里哪些是活的**（在场、非退化）。
#
# 形式化（§Z §3.1，写死、纯函数、可复算）：
#   tag(t) = Live_t ∩ Causal_t
#   Live_t(c) = (x_t[c] ≠ x_{t-1}[c]) ∧ (x_t[c] ∉ {0.0,+1.0,−1.0}) ∧ (support(c) ≥ 1)
#   x_t       = dn_input_vector(D_t) ⊕ action_code(t)   （**同一份实现**：
#               `_fed_vector` → `dn_forward_input` → `dual_prediction.dn_input_vector`）
#   D_t       = 这一条的**决策帧**（§V 的 `settled-observation` 解析：判定的输入帧
#               就是证据自己的 `before` —— 运行时把它按决策帧的值构造），
#               x_{t-1} = **上一个决策帧**（上一条证据的 `before`），逐位相等、**零容差**
#   Causal_t  = **运行自己声明的**任务内容坐标块（帧合同的声明维名 → fed 坐标，
#               映射复用**同一个分桶实现** `_observation_bucket_index`）
#
# 诚实标注（照抄 §Z §3.1(3)，不假装更硬）：在 squash 下 |x|<1 恒成立，因此"未饱和"
# 这一半**几乎是空条件**（它排除的是"恰好取 0.0 的已声明域外/缺失值"与无观察支撑的
# 占位 0.0）；**承重的一半是"有变化"**。`support(c)` 用**同一个分桶规则**
# （`bucket = (index*width)//count`）逐桶复算（文字通道 width == count ⇒ 每桶恰好 1 维）。
#
# **一个数都不加**：没有阈值、没有容差、没有上界旋钮、没有名额。tag 是**派生物**，
# **不进证据池**（池条目一个键都不新增 ⇒ 池 sha 不变），只做只读逐轮落账 + 可选的
# 声明式列筛选（第二段，默认关闭）。
ELIGIBILITY_TAG_VERSION = "dn-eligibility-tag-v1"
ELIGIBILITY_TAG_SCHEMA = "dn-eligibility-tag-policy-v1"
ELIGIBILITY_TAG_FACT_SCHEMA = "dn-eligibility-tag-fact-v1"
# `mode` 是**闭集**：v1 只有一个取值（"决策帧上活的 ∩ 声明任务内容维"）。
ELIGIBILITY_TAG_MODES: tuple[str, ...] = ("decision-frame-live-content",)
# 内容块的来源码（闭集；v1 只读**运行自己声明的**内容维名）。
ELIGIBILITY_TAG_CONTENT_SOURCES: tuple[str, ...] = (
    "declared-task-frame-content",   # 帧合同自己声明的任务内容维族
    "declared-frame-content-block",  # 通道声明的内容块（§AE 的同一份声明）
)
# "没有可核的事实"的稳定原因码（闭集；只记账，**绝不补、绝不猜、绝不顶替**）。
ELIGIBILITY_TAG_REFUSAL_CODES: tuple[str, ...] = (
    "no-previous-decision-frame",     # 这一条之前没有决策帧（窗口最旧那条）
    "frame-values-unreadable",        # 决策帧的已声明坐标读不出来（宽度/动作身份）
    "no-declared-task-content-block",  # 这条通道没有声明任务内容块 ⇒ tag = ∅（失败闭合）
)
# `tag_size` 直方图的桶是**固定的 7 个**（有界 ⇒ 载荷体积不随证据增长）。
# §Z §3.3 的示例把最后一桶写成 "13-22"（那是那批数据上的观测最大值）；这里用**开口**
# 的 "13+"，使任何尺寸都有桶可落（闭口桶会把更大的尺寸静默丢掉）。
ELIGIBILITY_TAG_HISTOGRAM_BUCKETS: tuple[str, ...] = (
    "0", "1-2", "3-4", "5-6", "7-8", "9-12", "13+")
# 第二段的**列筛选**只落在**门控分层读出**这一族（§Z §3.2 的落点表点名的三处；
# §AB 的零运行判据也正是在这一族上）。其余候选族**未加**筛选：逐轮账里的
# `columns_used_outside_tag` 会把任何族的越界列**如实暴露**出来，绝不掩盖。
ELIGIBILITY_TAG_COLUMN_FILTER_SCOPE = "gated-layered-readout"


@dataclass(frozen=True)
class EligibilityTagPolicy:
    """**声明的**资格痕迹（默认 ``None`` = 关闭，逐位不变；**没有数值字段**）。

    与其它声明式策略同一条纪律：它只决定"**决策时哪些任务内容坐标在场**"这条事实
    **怎么算/怎么读出**，**不加任何门/判据/权重/预算/阈值**，也**不带任何可被当旋钮
    拧的数** —— 逐位比较、零容差、桶由声明公式给出，没有上界、没有名额。

    * ``mode`` 是**闭集**（v1 只有一个成员 ``decision-frame-live-content``）；
    * ``tag_columns_only`` 是**第二段**的开关（默认 ``False`` = 第一段**只读记录**，
      一个候选都不改）：打开时门控族的候选列必须 ⊆ 该行集上 tag 的并集，
      列被筛空 ⇒ **失败闭合**（原因码 ``tag-support-too-small``，**绝不**退回"全部列"）。
    """

    version: str = ELIGIBILITY_TAG_VERSION
    mode: str = ELIGIBILITY_TAG_MODES[0]
    tag_columns_only: bool = False

    def __post_init__(self) -> None:
        if self.version != ELIGIBILITY_TAG_VERSION:
            raise DNGrowthError(
                f"unknown eligibility tag policy version {self.version!r}; "
                f"expected {ELIGIBILITY_TAG_VERSION!r}")
        if self.mode not in ELIGIBILITY_TAG_MODES:
            # 未知模式失败闭合：一条"看起来声明了、其实没有实现"的模式是空转声明。
            raise DNGrowthError(
                f"unknown eligibility tag mode {self.mode!r}; the declared modes "
                f"are {list(ELIGIBILITY_TAG_MODES)}")
        if not isinstance(self.tag_columns_only, bool):
            raise DNGrowthError(
                "eligibility tag tag_columns_only must be a declared boolean "
                f"(got {self.tag_columns_only!r}); it is a switch, not a knob")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ELIGIBILITY_TAG_SCHEMA,
            "version": self.version,
            "mode": self.mode,
            "fact_schema": ELIGIBILITY_TAG_FACT_SCHEMA,
            "columns_source": ELIGIBILITY_TAG_CONTENT_SOURCES[0],
            "columns_source_rule": (
                "the task-content coordinates are the ones the RUN ITSELF declares "
                "(the frame contract's own declared content dimension names, mapped "
                "to fed coordinates by the same bucketing implementation the "
                "readout uses); nothing is hardcoded on the subject side"),
            "tag_rule": (
                "tag(t) = Live_t ∩ Causal_t; Live_t(c) = (x_t[c] != x_{t-1}[c]) and "
                "(x_t[c] not in {0.0,+1.0,-1.0}) and (support(c) >= 1), compared "
                "BITWISE with NO tolerance; x_t is the fed vector (projected "
                "observation plus action code) of the DECISION frame and x_{t-1} of "
                "the PREVIOUS decision frame; Causal_t is the declared task-content "
                "block"),
            "live_honesty": (
                "under the declared squash |x| < 1 always holds, so the "
                "'not saturated' half only excludes exact 0.0 (declared "
                "outside/missing values and unsupported buckets); the load-bearing "
                "half is 'has changed'"),
            "refusal_codes": list(ELIGIBILITY_TAG_REFUSAL_CODES),
            "tag_columns_only": self.tag_columns_only,
            "column_filter_scope": ELIGIBILITY_TAG_COLUMN_FILTER_SCOPE,
            "column_filter_failure_closure": (
                "an empty filtered column set refuses the candidate with "
                "'tag-support-too-small'; the declaration is never silently ignored "
                "and never falls back to all columns"),
            "carries_content": False,
            "has_numeric_knobs": False,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EligibilityTagPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("an eligibility tag policy must be a mapping")
        if payload.get("schema") not in (None, ELIGIBILITY_TAG_SCHEMA):
            raise DNGrowthError(
                f"unknown eligibility tag policy schema {payload.get('schema')!r}")
        return cls(
            version=str(payload.get("version") or ELIGIBILITY_TAG_VERSION),
            mode=str(payload.get("mode") or ELIGIBILITY_TAG_MODES[0]),
            tag_columns_only=bool(payload.get("tag_columns_only", False)))


def declared_bucket_support(count: int, width: int) -> tuple[int, ...]:
    """每个输出桶的**已观察维数**（纯函数；与 `dn_input_vector` 同一个分桶规则）。

    ``bucket = (index * width) // count`` 是 `observation_bucket_means` 里那一条
    **唯一**的分桶规则（`dn_input_vector` 用的是同一份）。文字通道 ``width == count``
    ⇒ 每个桶恰好 1 维（§AB 实测 `support(c) ∈ {1}`）；这里**不假设**这一点，逐桶实算。
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DNGrowthError("the observed dimension count must be a positive integer")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise DNGrowthError("the bucket width must be a positive integer")
    counts = [0] * width
    for index in range(count):
        counts[(index * width) // count] += 1
    return tuple(counts)


def declared_task_content_coordinates(
    *, content_dimensions: Sequence[str], dimension_names: Sequence[str],
    width: int,
) -> tuple[int, ...]:
    """**声明的任务内容维名** → fed 坐标（复用**同一个**分桶实现；失败闭合）。

    维名不在**这条通道自己声明的观察维序**里 ⇒ 抛错（宁可拒绝，也不给一个"看起来
    对"的坐标集）。返回顺序 = 声明顺序（去重后按坐标升序，使"并集/直方图"与顺序无关）。
    """
    declared = tuple(str(name) for name in dimension_names)
    if isinstance(content_dimensions, (str, bytes)) \
            or not isinstance(content_dimensions, Sequence) or not content_dimensions:
        raise DNGrowthError(
            "the declared task content block must name at least one dimension")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise DNGrowthError("the task content block needs a positive fed width")
    coordinates: set[int] = set()
    for name in content_dimensions:
        key = str(name)
        if key not in declared:
            raise DNGrowthError(
                f"the declared task content dimension {key!r} is not part of this "
                "channel's declared observation dimensions; the declaration is "
                "refused instead of being silently dropped")
        index = declared.index(key)
        bucket = _observation_bucket_index(index, width, len(declared))
        coordinates.add(int(bucket))
    return tuple(sorted(coordinates))


def eligibility_tag(
    *, current: Sequence[float], previous: Sequence[float],
    causal_coordinates: Sequence[int], support: Sequence[int],
) -> tuple[int, ...]:
    """``tag(t) = Live_t ∩ Causal_t``（**纯函数**；逐位相等、**零容差**）。

    ``current`` / ``previous`` 是这一条与**上一条**的 fed 向量（投影后的观察 ⊕
    动作码）；``support`` 是逐桶的已观察维数（`declared_bucket_support`）；
    ``causal_coordinates`` 是声明的任务内容坐标。宽度不一致一律抛错。
    """
    now = tuple(float(value) for value in current)
    before = tuple(float(value) for value in previous)
    if len(now) != len(before):
        raise DNGrowthError(
            "the two decision frames must have the same fed width; got "
            f"{len(now)} and {len(before)}")
    counts = tuple(int(value) for value in support)
    if len(counts) != len(now):
        raise DNGrowthError(
            f"the declared bucket support has {len(counts)} buckets but the fed "
            f"vector has width {len(now)}")
    causal = tuple(int(value) for value in causal_coordinates)
    if any(value < 0 or value >= len(now) for value in causal):
        raise DNGrowthError(
            "a declared task content coordinate lies outside the fed vector; a "
            "coordinate that cannot be read is never silently dropped")
    live: list[int] = []
    for coordinate in causal:
        value = now[coordinate]
        if value == before[coordinate]:
            continue
        if value in (0.0, 1.0, -1.0):
            continue
        if counts[coordinate] < 1:
            continue
        live.append(coordinate)
    return tuple(live)


def eligibility_tag_bucket(size: int) -> str:
    """`tag_size` → **固定的 7 个桶**之一（有界 ⇒ 载荷体积不随证据增长）。"""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise DNGrowthError("a tag size must be a non-negative integer")
    for label, upper in (("0", 0), ("1-2", 2), ("3-4", 4), ("5-6", 6),
                         ("7-8", 8), ("9-12", 12)):
        if size <= upper:
            return label
    return ELIGIBILITY_TAG_HISTOGRAM_BUCKETS[-1]


def eligibility_tag_histogram(sizes: Sequence[int]) -> dict[str, int]:
    """`tag_size` 直方图：**七个桶全在**（没有观测到的桶也写 0，绝不缺键）。"""
    counts = {label: 0 for label in ELIGIBILITY_TAG_HISTOGRAM_BUCKETS}
    for size in sizes:
        counts[eligibility_tag_bucket(int(size))] += 1
    return counts


@dataclass(frozen=True)
class VerdictSupervisionPolicy:
    """**声明的**判定监督策略（默认 ``None`` = 关闭，逐位不变）。

    ``targets`` 是 ``(观察维名, 判定 token)`` 的有序对：每个声明的目标维都指名
    "它指示的是哪一条判定"。维名必须出现在**这条通道自己声明的观察维序**里；下标由
    `resolve` 按与误差口径**同一个分桶规则**（`observation_bucket_means`）解析——
    本模块不猜维名、不猜下标，解析不出来就**失败闭合**。
    """

    targets: tuple[tuple[str, str], ...]
    version: str = VERDICT_SUPERVISION_VERSION

    def __post_init__(self) -> None:
        if self.version != VERDICT_SUPERVISION_VERSION:
            raise DNGrowthError(
                f"unknown verdict supervision policy version {self.version!r}; "
                f"expected {VERDICT_SUPERVISION_VERSION!r}")
        pairs = tuple(self.targets)
        if not pairs:
            raise DNGrowthError(
                "a declared verdict supervision needs at least one target "
                "dimension; an empty declaration is refused instead of being "
                "read as 'off'")
        seen: set[str] = set()
        for entry in pairs:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise DNGrowthError(
                    "every declared verdict target must be a (dimension name, "
                    f"verdict token) pair; got {entry!r}")
            name, token = str(entry[0]).strip(), str(entry[1]).strip()
            if not name:
                raise DNGrowthError(
                    "a declared verdict target needs a non-empty dimension name")
            if token not in VERDICT_SUPERVISION_TOKENS:
                raise DNGrowthError(
                    f"unknown supervised verdict token {token!r}; the declared "
                    f"tokens are {list(VERDICT_SUPERVISION_TOKENS)} (an "
                    "undeclared verdict is never read as one of the three)")
            if name in seen:
                raise DNGrowthError(
                    f"dimension {name!r} is declared twice as a verdict target; "
                    "one dimension carries one supervised target")
            seen.add(name)
        object.__setattr__(self, "targets", tuple(
            (str(name).strip(), str(token).strip()) for name, token in pairs))

    @property
    def dimension_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.targets)

    def resolve(
        self, dimension_names: Sequence[str], width: int,
    ) -> dict[int, str]:
        """维名 → 输出维下标（分桶规则与误差口径**同一个实现**；失败闭合）。

        解析不出来的维名、或解析出的下标越过声明宽度一律抛错：那时给出任何目标
        都是编的。
        """
        declared = tuple(str(name) for name in dimension_names)
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise DNGrowthError("verdict supervision needs a positive output width")
        resolved: dict[int, str] = {}
        for name, token in self.targets:
            if name not in declared:
                raise DNGrowthError(
                    f"declared verdict target dimension {name!r} is not part of "
                    f"this channel's declared observation dimensions; the "
                    "declaration is refused instead of being silently dropped")
            index = declared.index(name)
            bucket = _observation_bucket_index(index, width, len(declared))
            if bucket in resolved:
                raise DNGrowthError(
                    f"declared verdict target dimensions {name!r} and another "
                    "one land in the same output bucket; one bucket cannot carry "
                    "two supervised targets")
            resolved[bucket] = token
        return resolved

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VERDICT_SUPERVISION_SCHEMA,
            "version": self.version,
            "targets": [[name, token] for name, token in self.targets],
            "verdict_tokens": list(VERDICT_SUPERVISION_TOKENS),
            "indicator_on": VERDICT_SUPERVISION_INDICATOR_ON,
            "indicator_off": VERDICT_SUPERVISION_INDICATOR_OFF,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VerdictSupervisionPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("a verdict supervision policy must be a mapping")
        if payload.get("schema") not in (None, VERDICT_SUPERVISION_SCHEMA):
            raise DNGrowthError(
                f"unknown verdict supervision schema {payload.get('schema')!r}")
        raw = payload.get("targets")
        if not isinstance(raw, (list, tuple)):
            raise DNGrowthError(
                "a verdict supervision policy needs its declared targets; a "
                "missing target list is refused instead of being read as 'off'")
        return cls(
            version=str(payload.get("version") or VERDICT_SUPERVISION_VERSION),
            targets=tuple((str(item[0]), str(item[1])) for item in raw))


# ---------------------------------------------------------------------------
# §AG：E2 **教学通道（teaching modulator）**——"这次经历要不要落进结构"
# ---------------------------------------------------------------------------
# 为什么（§Z §6.1/§6.2）：判定今天进了三个地方，**都不是"独立信号"**：
#   ① 观察向量的三维（`self_verdict_*`）——与其它输入无区别，而且**滞后一格**；
#   ② 监督目标值（把"下一帧该维的值"换成 1.0/0.0）——§33 实测 190 条事件里只被碰过 4 次；
#   ③ 选择侧的情境后果项——只影响动作选择，不进门控写入。
# E2 只做一件事：把环境验证器自己的三值判定按**已声明的映射**变成一个**门**：
#
#     写(t, c) 允许  ⟺  c ∈ tag(t)（E1：在哪写）  ∧  gate(t) = open（E2：这次要不要写）
#
# **不携带内容**（三条硬约束，由单测钉住）：
#   ① `gate` 的取值域**只有** `{open, withhold}` 两个字符串（没有符号、没有幅度）；
#   ② 判定的**任何数值形式**（1.0/0.0、token 字符串、答案、算式）**不进**任何拟合目标、
#      任何设计矩阵、任何权重（E2 声明时**不声明**判定监督 ⇒ `_supervised_target`
#      恒返回 None，`_target_value` 只返回观察值；两者同开 ⇒ 拒绝启动）；
#   ③ **答案/算式规则一个字都不进主体**：主体只看到"这一次经历要不要写"。
#
# **映射表是闭集**（两个成员，选哪条由**零运行测量**决定，不是偏好）：
#   * `confirmed-only`：VERIFIED→open；FAILED/INCONCLUSIVE/无判定→withhold。
#     §Z §6.2 / §AB 零运行实测（254 个窗）：少数层（非零上下文那一层）开行数
#     min/中位/max = 0/1/2，**少数层 ≥ 4（声明下限）的窗 = 0/254** ⇒ **预先证伪**
#     （门控分层族在**任何**窗口都构造不出来）。
#   * `decisive`：VERIFIED/FAILED→open；INCONCLUSIVE/无判定→withhold。
#     实测开行数 49/51/51、少数层 7/11/15、≥4 的窗 **254/254** ⇒ **v1 落这条**。
#   ⇒ **"选映射"这件事本身就是可证伪判据**：A 被零运行数据直接否掉。
#   **诚实标注**（照抄 §Z §6.2）：B 在今天的证据上**几乎不筛行**（318/319 条判定都是
#   "决断"的）⇒ E2 在行这一维上的实际作用是"**排除未决经历**"（1/319）；它的承重部分是
#   (i) 判定**不再是目标/内容**（只做门），(ii) **坐标维**的写入被 tag 限住（E1）。
#
# **判定只从证据对象自己的字段读**（§Z §6.2 的唯一来源 `item.verdict`）：**不读帧里的
# 判定维**（§T：那是"上一条的判定"，滞后一格），也**不走时间线**（§AD 的
# `--dn-timeline` 要求判定监督，而 E2 与判定监督**互斥** ⇒ 两者不可能同时在场）。
# **一个数都没有**：没有阈值、没有容差、没有幅度、没有名额；`gate` 只有两个字符串取值。
TEACHING_MODULATOR_VERSION = "dn-teaching-modulator-v1"
TEACHING_MODULATOR_SCHEMA = "dn-teaching-modulator-policy-v1"
TEACHING_MODULATOR_FACT_SCHEMA = "dn-teaching-modulator-fact-v1"
# `mapping` 是**闭集**（v1 只有这两个成员；未知映射失败闭合，绝不退回默认）。
TEACHING_MODULATOR_MAPPINGS: tuple[str, ...] = ("confirmed-only", "decisive")
# `gate` 的**取值域**：只有这两个字符串（**没有符号、没有幅度**）。
TEACHING_MODULATOR_GATE_VALUES: tuple[str, ...] = ("open", "withhold")
TEACHING_MODULATOR_GATE_OPEN = "open"
TEACHING_MODULATOR_GATE_WITHHOLD = "withhold"
# 映射规则（**逐字**写进声明；判定 token 由环境验证器给出，本模块不造 token）。
# 表里只列**映射到 open** 的 token（未列出的一律 withhold）；`inconclusive` 是**已声明
# 的三值之一**，它按映射规则**有据地** withhold（不是"读不出"⇒ 不记原因码）。
TEACHING_MODULATOR_MAPPING_RULES: dict[str, tuple[tuple[str, str], ...]] = {
    # (判定 token, gate) —— 未列出的 token / 无判定 ⇒ withhold（失败闭合）。
    "confirmed-only": (("VERIFIED", TEACHING_MODULATOR_GATE_OPEN),),
    "decisive": (("VERIFIED", TEACHING_MODULATOR_GATE_OPEN),
                 ("FAILED", TEACHING_MODULATOR_GATE_OPEN)),
}
# **已声明**的判定 token（与 §K 的 `VERDICT_SUPERVISION_TOKENS` **同一份**取值）：
# 落在这一组里但不在映射表里 ⇒ 按映射规则 withhold（**没有**"读不出"原因码）；
# 不在这组里 ⇒ `unknown-verdict-token`（失败闭合，绝不把它读成三值之一）。
TEACHING_MODULATOR_DECLARED_VERDICTS: tuple[str, ...] = VERDICT_SUPERVISION_TOKENS
# "这一次经历读不出可核的判定"的稳定原因码（闭集；只记账，**绝不猜、绝不顶替**）。
TEACHING_MODULATOR_REFUSAL_CODES: tuple[str, ...] = (
    "no-declared-verdict",       # 这一条没有已声明的三值判定 ⇒ withhold（失败闭合）
    "unknown-verdict-token",     # 判定 token 不在映射表里 ⇒ withhold（失败闭合）
    "modulator-row-set-too-small",   # 门控开行 ∩ 完整案行 不足已声明的下限 ⇒ 不构造
)
# 列条件（`c ∈ tag`）的作用域：与 §AF 已声明的 `column_filter_scope` **同一族**。
TEACHING_MODULATOR_COLUMN_SCOPE = ELIGIBILITY_TAG_COLUMN_FILTER_SCOPE


@dataclass(frozen=True)
class TeachingModulatorPolicy:
    """**声明的**教学通道（默认 ``None`` = 关闭，逐位不变；**没有任何数值字段**）。

    它只做一件事：把环境验证器自己的三值判定按**已声明的映射**变成一个**二值门**，
    并声明"写允许 = ``c ∈ tag(t)`` ∧ ``gate(t) = open``"这条规则。它**不携带内容**：

    * ``mapping`` 是**闭集**（``confirmed-only`` / ``decisive``）；未知取值失败闭合；
    * ``gate`` 的取值域只有 ``{open, withhold}``（**没有符号、没有幅度**）；
    * 判定的数值形式（1.0/0.0/token/答案/算式）**不进**任何目标/设计矩阵/权重 ——
      声明 E2 时**不声明**判定监督（两者同开 ⇒ 拒绝启动，见 `DNErrorDrivenGrowth`）；
    * 行集：拟合行集换成"**完整案行 ∩ gate 开行**"（三处落点见 §Z §6.3）；
    * 列集：由 E1 的 tag 限住（``column_condition`` = ``c-in-tag``，作用域 = 门控分层
      读出族）—— 写规则本身就是"两半"，只声明 gate 一半等于少实现一半，因此
      **声明 E2 会激活 E1 的列筛选**（``activates_tag_column_filter``）。
    """

    version: str = TEACHING_MODULATOR_VERSION
    mapping: str = TEACHING_MODULATOR_MAPPINGS[1]

    def __post_init__(self) -> None:
        if self.version != TEACHING_MODULATOR_VERSION:
            raise DNGrowthError(
                f"unknown teaching modulator version {self.version!r}; "
                f"expected {TEACHING_MODULATOR_VERSION!r}")
        if self.mapping not in TEACHING_MODULATOR_MAPPINGS:
            # 未知映射失败闭合：一条"看起来声明了、其实没有实现"的映射是空转声明。
            raise DNGrowthError(
                f"unknown teaching modulator mapping {self.mapping!r}; the declared "
                f"mappings are {list(TEACHING_MODULATOR_MAPPINGS)}")

    def gate_for(self, verdict: str | None) -> tuple[str, str | None]:
        """这一条的 ``gate`` 与"读不出可核事实"的原因码（**纯函数**）。

        取值域**只有** ``{open, withhold}``：没有第三态、没有幅度、没有符号。判定缺失
        或不在映射表里 ⇒ ``withhold`` + 稳定原因码（失败闭合，**绝不**猜一个判定、
        **绝不**用邻近的行顶替）。
        """
        token = None if verdict is None else str(verdict).strip()
        if not token:
            return TEACHING_MODULATOR_GATE_WITHHOLD, "no-declared-verdict"
        for declared, gate in TEACHING_MODULATOR_MAPPING_RULES[self.mapping]:
            if token == declared:
                return gate, None
        if token in TEACHING_MODULATOR_DECLARED_VERDICTS:
            # 已声明的三值之一（v1 里只有 `inconclusive`）：按**映射规则** withhold，
            # 这是一条有据的读法（不是"读不出"）⇒ 不记原因码。
            return TEACHING_MODULATOR_GATE_WITHHOLD, None
        return TEACHING_MODULATOR_GATE_WITHHOLD, "unknown-verdict-token"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TEACHING_MODULATOR_SCHEMA,
            "version": self.version,
            "mapping": self.mapping,
            "mappings": list(TEACHING_MODULATOR_MAPPINGS),
            "mapping_rules": {
                name: [[token, gate] for token, gate in rules]
                for name, rules in TEACHING_MODULATOR_MAPPING_RULES.items()},
            "unlisted_verdicts": TEACHING_MODULATOR_GATE_WITHHOLD,
            "gate_values": list(TEACHING_MODULATOR_GATE_VALUES),
            "write_rule": (
                "write(t, c) is allowed iff c in tag(t) (E1: where) and gate(t) = open "
                "(E2: whether this experience is written into the structure)"),
            "gate_source": (
                "the environment verifier's own three-valued verdict carried by the "
                "transition itself (item.verdict); the frame's verdict indicator "
                "dimensions are NOT read (they lag one step, see the timeline work) "
                "and the timeline is not used (it requires verdict supervision, which "
                "is mutually exclusive with this declaration)"),
            "row_set_rule": (
                "the fit row set becomes (complete-case rows) AND (gate-open rows): a "
                "row is a complete case only if every column the candidate uses lies "
                "in that row's tag (applied where the columns are known - the per-layer "
                "least-squares row set); rows without a readable or non-empty tag can "
                "never be complete cases and are dropped"),
            "row_set_failure_closure": (
                "fewer rows than the ALREADY DECLARED min_support_items / "
                "MIN_GATED_LAYER_ITEMS refuses the candidate with "
                "'modulator-row-set-too-small' (the thresholds are unchanged); the "
                "declaration is never silently ignored and never falls back to all rows"),
            "column_condition": "c-in-tag",
            "column_condition_scope": TEACHING_MODULATOR_COLUMN_SCOPE,
            "activates_tag_column_filter": True,
            "column_filter_failure_closure": (
                "an empty filtered column set refuses the candidate with "
                "'tag-support-too-small' (the same declared code the tag's own second "
                "stage uses)"),
            "mutually_exclusive_with": ["verdict_supervision"],
            "mapping_choice": {
                "rule": ("the mapping is chosen by a ZERO-RUN measurement on the real "
                         "transitions, not by preference"),
                "confirmed_only": (
                    "falsified: the windows whose minority layer (the non-zero context "
                    "layer) has >= MIN_GATED_LAYER_ITEMS open rows = 0/254 (a gated "
                    "layered family cannot be built in ANY window)"),
                "decisive": ("landed: 254/254 windows keep a buildable minority layer "
                             "(49/51/51 open rows, 7/11/15 minority-layer rows)"),
                "evidence": ("reports/AB/tag-probe.json (recomputed by this work item "
                             "in reports/AG/ag-modulator-probe-q.json)"),
            },
            "carries_content": False,
            "has_numeric_knobs": False,
            "changes_any_gate": False,
            "changes_any_criterion": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TeachingModulatorPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("a teaching modulator policy must be a mapping")
        if payload.get("schema") not in (None, TEACHING_MODULATOR_SCHEMA):
            raise DNGrowthError(
                f"unknown teaching modulator schema {payload.get('schema')!r}")
        return cls(
            version=str(payload.get("version") or TEACHING_MODULATOR_VERSION),
            mapping=str(payload.get("mapping") or TEACHING_MODULATOR_MAPPINGS[1]))


# ---------------------------------------------------------------------------
# §AI：**信用目标（credit target）**——把"她自己那一次被验证的产出"当成学习目标
# ---------------------------------------------------------------------------
# 为什么（`docs/architecture/全系统理顺-为什么还不行-20260924.md` §4；逐条有证据）：
#   七次修（表达力/构造/排序/配对/支撑行数/选择额度/列选择）全部有判据、全部修掉，
#   **水位七次都没动** ⇒ 不是"某个零件坏了"：**所有器官都在管"写在哪"，没有一个在管
#   "写什么"**。生长拟合的目标一直是**下一帧观察**（世界模型）；§K 试过把**判定**当目标，
#   但挂在**判定指示维**（515/516/517）上，而判定 = "世界会不会说我对" = 不可见答案的
#   函数 ⇒ 几乎不可学（实测：约 190 条事件里被监督维只被碰 4 次）。行为证据相反：
#   **按题任一尝试 0.55、按题首次 0.05** ⇒ 她能在同一道题里试出来，但不把"试对了什么"
#   留下来。果蝇的教学信号 **54.96% 打在读出层（MBON）** = 打在**产出**那一侧。
#
# 本段加一条**声明式、默认关闭**的信用目标（**不注入任何外部答案**）：
#
#     目标维 = **她自己产出的符号维**（自观察通道，**不是**判定指示维）
#     目标值 = 她**当时实际产出的那个符号的已声明取值**（从她自己的自观察读）
#     门     = E2 的 `gate`（VERIFIED/FAILED→open、INCONCLUSIVE/无判定→withhold）
#     列     = E1 的 `tag`（写只在"当时在场的坐标"上）
#
#   ⇒ 合起来就是果蝇那条**三因子规则**：在场标记（tag）× 教学信号（gate）× 本地状态
#     （她自己产出的符号）。**可学性**：目标是**她自己的产出**（可观测、非外部注入），
#     教学信号只有**一位**（这次被验证了/没有）⇒ "在这个情境里，我产出的这个符号是对的"
#     这件事**能一次暴露就写进结构**；而"判定"是结果的函数、结果依赖不可见答案 ⇒ 学不到。
#
# 三条硬约束（与 §AF/§AG 同一条纪律）：
#   ① **没有数值字段**：不新增任何阈值/幅度/名额/权重；不改任何门/判据/预算；
#   ② **判定一个数值都不进目标**（§AG 的代码级保证不变）：目标值取自**自观察**通道，
#      与判定 token、1.0/0.0 指示值无关；声明 E2 时 `_supervised_target` 依旧永不接受判定；
#   ③ **失败闭合**：读不出"她产出了一个**已声明符号**"（声明空值/域外码位/维号越界/
#      维名解析不出来/门不是 open）⇒ **那一条不替换**（目标回到观察值）+ 稳定原因码，
#      **绝不猜、绝不顶替、绝不用别的行**。
#
# **可达性（写死，且必须如实报告）**：§Q 已实测"**选哪一维**由误差大小决定"（判定目标维
#   在约 190 条事件里只被碰过 4 次）⇒ 一条只换目标值、不管维序的声明**结构上必然空转**。
#   因此本声明**同时**把目标维放进**既有**的 §Q 优先前缀实现
#   （`_supervised_dimension_scan_order` + `_preview_priority_prefix`，同一份实现、
#   **不新增任何数值**）：目标维排在同一批候选的**最前**。被排到前面的候选仍要自己
#   通过**全部**门 —— 它只改"谁先被试"，不改任何判据/预算/权重。
CREDIT_TARGET_VERSION = "dn-credit-target-v1"
CREDIT_TARGET_SCHEMA = "dn-credit-target-policy-v1"
CREDIT_TARGET_FACT_SCHEMA = "dn-credit-target-fact-v1"
# `mode` 是**闭集**（v1 只有一个成员；未知取值失败闭合，绝不退回默认）。
CREDIT_TARGET_MODES: tuple[str, ...] = ("own-verified-production",)
# 目标维的**声明维名**（唯一来源 = 这条通道自己声明的观察维序；本臂的规范序里它是
# **维 518**）。取 identity 通道而不是 squash 通道（`self_produced_symbol`，维 512）的理由
# 写在 `encoding.py` 第 4 条合同自己的说明里：squash 把本环境那 11 个产出符号压进
# 学习机制自身分辨率之下（整条带宽 1.371e-04、相邻数字间隔 1.523e-05，比 Drive 声明的
# 可比带下限还低约 4 个数量级），而 identity 通道的相邻符号相隔 1/12 ≈ 8.3e-2。
# **它是声明，不是猜测**：维名解析不出来（这条通道的合同里没有该维）⇒ 拒绝构造。
CREDIT_TARGET_DIMENSION_NAMES: tuple[str, ...] = ("self_produced_symbol_identity",)
CREDIT_TARGET_DIMENSION_NAME = CREDIT_TARGET_DIMENSION_NAMES[0]
# 自观察通道的**声明取值域**（由编码合同声明，本模块只照抄，不自造一个尺子）：
#   已声明符号域内的真实产出 ∈ (0, 1]；0.0 = 那个码位不在声明的产出符号域里；
#   -1.0 = 声明空值（**没有产出**）。⇒ "读出了她产出的一个已声明符号" ⟺ value > 0.0。
CREDIT_TARGET_ABSENT_VALUE = -1.0
CREDIT_TARGET_OUTSIDE_VALUE = 0.0
# "这一条没有可替换的产出目标"的稳定原因码（闭集；只记账，**绝不猜、绝不顶替**）。
CREDIT_TARGET_REFUSAL_CODES: tuple[str, ...] = (
    "gate-withheld",                      # E2 的门这一条不开（含无判定/未决/未知 token）
    "no-production",                      # 自观察通道是声明空值 ⇒ 她没有产出
    "production-outside-declared-domain",  # 产出码位不在声明的产出符号域里
    "production-dimension-unavailable",    # 这一条的观察向量比声明的维号短
    "production-not-finite",               # 取值不是有限数（拒绝，不拿它当目标）
)


@dataclass(frozen=True)
class CreditTargetPolicy:
    """**声明的**信用目标（默认 ``None`` = 关闭，逐位不变；**没有任何数值字段**）。

    它只声明三件事：**目标维**（自观察通道里"她产出的符号"那一维）、**目标值的读法**
    （她自己的观察帧里那一维的值 = 她那次产出的**已声明取值**）、以及**谁给门**（E2）。
    它**不携带内容**：不带答案、不带算式、不带判定、不带维号表（维号由**这条通道自己
    声明的观察维序**按与误差口径同一个分桶规则解析出来，解析不出来就失败闭合）。
    """

    version: str = CREDIT_TARGET_VERSION
    mode: str = CREDIT_TARGET_MODES[0]
    dimension_name: str = CREDIT_TARGET_DIMENSION_NAME

    def __post_init__(self) -> None:
        if self.version != CREDIT_TARGET_VERSION:
            raise DNGrowthError(
                f"unknown credit target version {self.version!r}; expected "
                f"{CREDIT_TARGET_VERSION!r}")
        if self.mode not in CREDIT_TARGET_MODES:
            # 未知模式失败闭合：一条"看起来声明了、其实没有实现"的模式是空转声明。
            raise DNGrowthError(
                f"unknown credit target mode {self.mode!r}; the declared modes are "
                f"{list(CREDIT_TARGET_MODES)}")
        if self.dimension_name not in CREDIT_TARGET_DIMENSION_NAMES:
            # 维名也是**闭集**：本策略不接一份任意维名表（那会让"目标维是谁"变成调用方
            # 的一个可拧的旋钮），只接受已声明的那一个自观察通道维名。
            raise DNGrowthError(
                f"unknown credit target dimension {self.dimension_name!r}; the "
                f"declared dimensions are {list(CREDIT_TARGET_DIMENSION_NAMES)}")

    def resolve(self, dimension_names: Sequence[str], width: int) -> int:
        """维名 → 输出维下标（分桶规则与误差口径**同一个实现**；失败闭合）。"""
        declared = tuple(str(name) for name in dimension_names)
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise DNGrowthError("the credit target needs a positive output width")
        if self.dimension_name not in declared:
            raise DNGrowthError(
                f"declared credit target dimension {self.dimension_name!r} is not "
                "part of this channel's declared observation dimensions; the "
                "declaration is refused instead of being silently dropped")
        index = declared.index(self.dimension_name)
        bucket = _observation_bucket_index(index, width, len(declared))
        if bucket != index:
            # 只有 1:1 分桶（桶数 = 观察维数）时"产出维"才与"输出维"逐字对应；否则
            # 目标会落在另一维上 —— 那时任何目标都是编的，失败闭合。
            raise DNGrowthError(
                f"the declared credit target dimension {self.dimension_name!r} lands "
                f"in output bucket {bucket} instead of its own dimension {index}; a "
                "target cannot be placed honestly through a non-1:1 bucketing")
        return bucket

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CREDIT_TARGET_SCHEMA,
            "version": self.version,
            "mode": self.mode,
            "modes": list(CREDIT_TARGET_MODES),
            "dimension_name": self.dimension_name,
            "dimension_names": list(CREDIT_TARGET_DIMENSION_NAMES),
            "target_value_rule": (
                "the declared value of the symbol she actually produced, read from "
                "HER OWN self-observation channel of the transition's own frame "
                "(after[dimension]); no external quantity is read - no answer, no "
                "arithmetic rule, no verdict dimension, no action parameter"),
            "gate_rule": (
                "the gate is E2's gate (TeachingModulatorPolicy.gate_for(item.verdict)) "
                "and the target is replaced only on gate = open; on withhold the "
                "target stays the observed value"),
            "column_rule": (
                "the columns stay E1's tag (c in tag(t)); this declaration adds no "
                "column rule of its own"),
            "value_domain": {
                "declared_symbol_range": "(0, 1]",
                "outside_declared_domain": CREDIT_TARGET_OUTSIDE_VALUE,
                "declared_absent_value": CREDIT_TARGET_ABSENT_VALUE,
            },
            "refusal_codes": list(CREDIT_TARGET_REFUSAL_CODES),
            "reachability_rule": (
                "the declared dimension is put FIRST in the EXISTING §Q priority "
                "prefix (scan order + unified sort key); this orders candidates only "
                "and changes no gate, no criterion, no weight, no budget"),
            "mutually_exclusive_with": ["verdict_supervision"],
            "requires": ["teaching_modulator"],
            "carries_external_answer": False,
            "carries_verdict_value": False,
            "has_numeric_knobs": False,
            "changes_any_gate": False,
            "changes_any_criterion": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CreditTargetPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("a credit target policy must be a mapping")
        if payload.get("schema") not in (None, CREDIT_TARGET_SCHEMA):
            raise DNGrowthError(
                f"unknown credit target schema {payload.get('schema')!r}")
        return cls(
            version=str(payload.get("version") or CREDIT_TARGET_VERSION),
            mode=str(payload.get("mode") or CREDIT_TARGET_MODES[0]),
            dimension_name=str(payload.get("dimension_name")
                               or CREDIT_TARGET_DIMENSION_NAME))


def _observation_bucket_index(index: int, width: int, count: int) -> int:
    """观察第 ``index`` 维落进哪个输出桶——用误差口径**同一个**分桶实现回答。

    `observation_bucket_means` 是那个规则的唯一实现（``bucket = index*width // count``），
    这里只把一个 one-hot 观察喂给它、读回非零桶，因此不存在"第二份分桶公式"。
    """
    values = {str(position): (1.0 if position == index else 0.0)
              for position in range(count)}
    buckets = observation_bucket_means(
        values, width, dimensions=tuple(str(position) for position in range(count)))
    hits = [position for position, value in enumerate(buckets) if value != 0.0]
    if len(hits) != 1:
        raise DNGrowthError(
            f"observation dimension {index} does not land in exactly one output "
            f"bucket ({hits!r}); a supervised target cannot be placed honestly")
    return hits[0]


# ---------------------------------------------------------------------------
# §Q：**被监督的目标维必须真的被候选维选择包含**（声明的维覆盖，默认关闭）
# ---------------------------------------------------------------------------
# 为什么（有证据，主线程扫事件核到）：四个真机根共约 190 条生长事件里，被监督的判定
# 维 515/516/517 **一共只被碰过 4 次**（只有 515；516/517 一次都没有）。判定监督
# 接线是真的（`applied` 45/45），但监督改的是"**被拟合那一维**的目标值"，而
# "**选哪一维**"由误差大小决定 —— 判定指示维误差小 ⇒ 几乎永远不被选中。
# ⇒ **不是"她学不会"，是"她根本没在学那一维"。**
#
# 本段加一条**声明式、有界、默认关闭**的维覆盖（派发单的选项 (a)：维优先）：
# 声明了判定监督时，**被监督的那些维**占候选维**扫描顺序的优先前缀**，于是
#   * 门控族的逐维扫描（`for index in range(len(outputs))`；§N 核到的结构性墙：
#     `considered` 是升序前缀、最大 119 < 515 ⇒ 判定目标维**结构上不可达**）
#     从声明的目标维开始；
#   * 投影族的预览名额发放顺序与**统一排序键**（`_preview_priority_prefix`）把
#     落在声明的目标维上的候选排在前面。
# **一个数都不改**：不加预览名额（`max_previews_per_cycle`）、不加候选/尝试预算
# （`limit` / `MAX_HIDDEN_*` / `max_attempts` 一字未改）、不改任何门/判据/权重/
# 最小效应量。被排到前面的候选仍要自己通过全部门才会被接受。
#
# **维名只有一个来源**：本策略**不带自己的维名表**，它读的就是同一条运行里
# `VerdictSupervisionPolicy` 声明的那些目标维（同一份分桶实现 `resolve`）——
# 两份名单不可能不一致，也不可能"覆盖了一个没被监督的维"。
#
# 选 (a) 而不是 (b)（保留 k 个候选位）的理由：(b) 要**新造一个可调名额 k**，而在
# "每个数都必须是声明、不许偷偷加预算"的纪律下，多一个数就多一个能被当旋钮拧的
# 东西；(a) 只有一条纯函数规则（声明维前置），无新数值、可回退、恢复后逐位可复现。
#
# 默认 `None` ⇒ 扫描顺序 = `range(width)`、排序键前缀为空元组 ⇒ **逐位不变**。
SUPERVISED_DIMENSION_COVERAGE_VERSION = "dn-supervised-dimension-coverage-v1"
SUPERVISED_DIMENSION_COVERAGE_SCHEMA = "dn-supervised-dimension-coverage-policy-v1"
# 唯一实现的模式：声明的目标维占**扫描/尝试顺序的优先前缀**（选项 (a)）。
SUPERVISED_DIMENSION_COVERAGE_MODE = "priority-prefix"
# 逐轮落账里"某个被监督维本轮没被提议"的**可读原因码**（只记账，不参与任何判定）。
# 有界：本元组就是全部取值（`<code>:<细节>` 时基码仍取这里的取值）。
SUPERVISED_DIMENSION_CODES: tuple[str, ...] = (
    "proposed",                       # 构造成功并对账通过，被返回
    "not-visited",                    # 本轮扫描没走到它
    "scan-budget-exhausted",          # 该族**声明的**预览额度已用完（额度一个数未改）
    "construction-refused",           # 构造器拒绝（细节 = 它自己的拒绝码）
    "not-reconcilable",               # 构造出来了，真实同图前向对账没通过
    "not-selected-by-attempt-budget",  # 构造/对账都过了，但统一选择没拿到名额
)
# `visited_dimensions` 是**只读报告**的有界截断（不是预算、不参与任何判定）：
# 与 `GATED_CONSTRUCTION_ERROR_KINDS` 同一条纪律 —— 报告体积不随维数增长。
SUPERVISED_DIMENSION_VISITED_TRACE = 16


@dataclass(frozen=True)
class SupervisedDimensionCoveragePolicy:
    """**声明的**被监督维覆盖（默认 ``None`` = 关闭，扫描顺序与排序键逐位不变）。

    与其它声明式策略同一条纪律：它只决定"同一批候选里**哪些维先被试**"，
    **不加任何预算/名额**、不改任何门/判据/权重；被排到前面的候选仍要自己通过
    全部门。它**不带维名表**——被覆盖的维就是同一条运行里声明的那份判定监督的
    目标维（`VerdictSupervisionPolicy.targets` 解析出来的输出维下标）。
    """

    version: str = SUPERVISED_DIMENSION_COVERAGE_VERSION
    mode: str = SUPERVISED_DIMENSION_COVERAGE_MODE

    def __post_init__(self) -> None:
        if self.version != SUPERVISED_DIMENSION_COVERAGE_VERSION:
            raise DNGrowthError(
                f"unknown supervised dimension coverage version {self.version!r}; "
                f"expected {SUPERVISED_DIMENSION_COVERAGE_VERSION!r}")
        if self.mode != SUPERVISED_DIMENSION_COVERAGE_MODE:
            # 一条"看起来打开了、其实没有实现"的模式是空转声明，因此失败闭合。
            raise DNGrowthError(
                f"unknown supervised dimension coverage mode {self.mode!r}; the "
                f"only implemented mode is "
                f"{SUPERVISED_DIMENSION_COVERAGE_MODE!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SUPERVISED_DIMENSION_COVERAGE_SCHEMA,
            "version": self.version,
            "mode": self.mode,
            "dimension_source": (
                "the declared verdict supervision targets (one source of truth; this "
                "policy carries no dimension list of its own, so the covered set and "
                "the supervised set cannot disagree)"),
            "rule": (
                "the declared supervised dimensions occupy the priority prefix of the "
                "candidate dimension scan (gated family) and of the preview/attempt "
                "order (projection family preview slots and the unified hidden "
                "candidate sort key); the remaining dimensions keep their ascending "
                "order"),
            "tie_break": (
                "within one tier the pre-existing key decides (action-coupled prefix, "
                "then the pre-fix sort key); the remaining dimensions keep ascending "
                "order, so no two non-supervised candidates change places"),
            "composition": (
                "when the projection preview priority and/or the gated attempt "
                "priority are declared too, this tier is the first element of the same "
                "prefix tuple (declared concatenation order: supervised-dimension "
                "tier, then projection tier, then gated tier)"),
            "reason_codes": list(SUPERVISED_DIMENSION_CODES),
            "changes_any_gate": False,
            "changes_any_budget": False,
            "changes_any_preview_slot": False,
            "changes_any_weight": False,
        }

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any],
    ) -> "SupervisedDimensionCoveragePolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError(
                "a supervised dimension coverage policy must be a mapping")
        if payload.get("schema") not in (None, SUPERVISED_DIMENSION_COVERAGE_SCHEMA):
            raise DNGrowthError(
                "unknown supervised dimension coverage schema "
                f"{payload.get('schema')!r}")
        return cls(
            version=str(payload.get("version")
                       or SUPERVISED_DIMENSION_COVERAGE_VERSION),
            mode=str(payload.get("mode") or SUPERVISED_DIMENSION_COVERAGE_MODE))


# ---------------------------------------------------------------------------
# §V：**任务目标（答案/判定）配到哪一帧**（声明的帧对齐，默认关闭）
# ---------------------------------------------------------------------------
# 为什么（§T 实测，主线程已核过，319 条真实转移逐行）：
#   判定证据**自己**把"被判定那道题"绑到**上一条转移的 after 帧**（settled frame）：
#     judged_problem_binding.observation_frame_source = "settled-transition-after-observation"
#     reason = "bound-to-settled-observation-frame"（318/319；row0 是 no-observation-frame）。
#   逐行核对：`before_values[i]` 配 `answer[i]` ⇒ 语句匹配 20/319、逐行算术一致 35/317；
#              `after_values[i-1]` 配 `answer[i]` ⇒ 语句匹配 **318/319**、算术一致 **317/317**。
#   ⇒ **被判定的那道题不在本条的 before 帧里**。§K/§N/§Q 的监督把 verdict[i] 配到
#     before[i]，量的因此是一个**配对错位的映射**（正确配对下那个精确解留出 R²=+1.000000）。
#
# 本段只做**一件事**：把"任务目标的输入帧"变成**显式声明**。它**不改任何门/判据/权重/
# 上界**，也不把任何算式/答案规则写进主体 —— 它只说"用哪一帧的**已声明观察坐标**"。
# 输入帧身份与配对自检（语句匹配 / 答案一致）**逐条落账**，使"这一条用的是哪一帧"可复算。
#
# 两个模式（默认 = `transition-before` = 现状，逐位不变）：
#   * `transition-before`：输入帧 = 本条转移自己的 before 帧（修复前口径）；
#   * `settled-observation`：输入帧 = **判定证据自己绑定的那一帧**
#     （`judged_problem_binding.observation_frame`，即上一条转移的 after 帧）。
TASK_FRAME_BINDING_VERSION = "dn-task-frame-binding-v1"
TASK_FRAME_BINDING_SCHEMA = "dn-task-frame-binding-policy-v1"
# 有界闭集：只有这两个取值（未知取值失败闭合，绝不"看起来打开了其实没实现"）。
TASK_FRAME_BINDING_MODES: tuple[str, ...] = (
    "transition-before",
    "settled-observation",
)
# 默认模式（= 现状）。默认声明**不产生任何键**（旧载荷逐位不变）。
TASK_FRAME_BINDING_DEFAULT = "transition-before"
# 输入帧身份的**来源码**（闭集，只记账）：这一条证据实际用的输入帧是谁给的。
TASK_FRAME_SOURCE_CODES: tuple[str, ...] = (
    "transition-before-frame",                 # 本条转移自己的 before 帧
    "settled-transition-after-observation",    # 判定证据自己绑定的 settled 帧
    "unresolved",                              # 解析不出来（失败闭合，不顶替）
)


@dataclass(frozen=True)
class TaskFrameBindingPolicy:
    """**声明的**帧对齐（默认 ``None`` = 关闭，证据构造逐位不变）。

    与其它声明式策略同一条纪律：它**只决定"任务目标的输入帧取哪一帧"**，不加任何
    预算/名额、不改任何门/判据/权重/上界。它**不带任何算式/答案规则**：被对齐的是
    **已声明的观察坐标**，帧身份与配对自检由运行时从**环境自己落账的事实**逐条抄录。
    """

    mode: str = TASK_FRAME_BINDING_DEFAULT
    version: str = TASK_FRAME_BINDING_VERSION

    def __post_init__(self) -> None:
        if self.version != TASK_FRAME_BINDING_VERSION:
            raise DNGrowthError(
                f"unknown task frame binding version {self.version!r}; "
                f"expected {TASK_FRAME_BINDING_VERSION!r}")
        if self.mode not in TASK_FRAME_BINDING_MODES:
            raise DNGrowthError(
                f"unknown task frame binding mode {self.mode!r}; the declared "
                f"modes are {list(TASK_FRAME_BINDING_MODES)} (an undeclared mode "
                "is never read as one of them)")
        if type(self.mode) is not str:  # pragma: no cover - 防御性
            raise DNGrowthError("task frame binding mode must be a string")

    @property
    def settled_observation(self) -> bool:
        """输入帧是否取"判定证据自己绑定的那一帧"。"""
        return self.mode == "settled-observation"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TASK_FRAME_BINDING_SCHEMA,
            "version": self.version,
            "mode": self.mode,
            "input_frame": (
                "the transition's own before frame"
                if not self.settled_observation else
                "the frame the judged-problem evidence itself bound "
                "(judged_problem_binding.observation_frame; the previous "
                "transition's after observation)"),
            "changes_any_gate": False,
            "changes_any_budget": False,
            "changes_any_weight": False,
            "carries_answer_or_arithmetic_rule": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskFrameBindingPolicy":
        if not isinstance(payload, Mapping):
            raise DNGrowthError("a task frame binding policy must be a mapping")
        if payload.get("schema") not in (None, TASK_FRAME_BINDING_SCHEMA):
            raise DNGrowthError(
                f"unknown task frame binding schema {payload.get('schema')!r}")
        raw = payload.get("mode")
        if raw is None:
            raise DNGrowthError(
                "a task frame binding policy needs its declared mode; a missing "
                "mode is refused instead of being read as 'off'")
        return cls(version=str(payload.get("version")
                               or TASK_FRAME_BINDING_VERSION),
                   mode=str(raw))


def task_frame_pairing_rates(
    checks: Sequence[tuple[bool | None, bool | None]],
) -> dict[str, Any]:
    """逐条配对自检的**在线可读**汇总（纯记账，不参与任何判定）。

    ``checks`` 是每条证据的 ``(语句匹配, 答案一致)``；``None`` = 那一条**没有**可核的
    事实（帧解析不出来 / 环境没给），**绝不**当成 False，也绝不从比率的分母里悄悄丢掉
    —— 两个比率各自的分母是"**这一项**有事实可核"的条数，两者都如实报；`unresolved`
    是"两项都没有可核事实"的条数（同样如实报）。

    比率定义与 §T 的逐行核对**同一件事**（同一批真实转移）：
      * 语句匹配：这一条**实际用的输入帧**上的题面 == 判定证据自己落账的题面；
      * 答案一致：这一条**实际用的输入帧**上的那道题的答案 == 独立答案。
    """
    statement_rows = [s for s, _ in checks if s is not None]
    answer_rows = [a for _, a in checks if a is not None]
    statement = sum(1 for value in statement_rows if value)
    answer = sum(1 for value in answer_rows if value)
    return {
        "items": len(checks),
        "statement_checkable": len(statement_rows),
        "answer_checkable": len(answer_rows),
        "unresolved": sum(1 for s, a in checks if s is None and a is None),
        "statement_match": statement,
        "answer_match": answer,
        "statement_match_rate": (
            None if not statement_rows else statement / len(statement_rows)),
        "answer_match_rate": (
            None if not answer_rows else answer / len(answer_rows)),
    }


def acceptance_verdict(
    *,
    paired_dimension: bool,
    total_mean: float,
    standard_error: float,
    fraction: float,
    paired_gain: float | None,
    paired_se: float | None,
    min_effect_size: float | None = None,
) -> tuple[bool, str, dict[str, float | None]]:
    """接受判据的**唯一实现**（`_acceptance_verdict` 与历史重算脚本共用一份）。

    输入是**已经由证据算好的标量**（而不是逐条列表），因此同一份算术可以在两类
    调用方上逐位一致：生产侧从 support/holdout 逐条算，历史重算式从**当时落账的
    标量**读回。没有第二份判据实现，也没有"重算时用另一套规则"的空间。

    - ``paired_dimension=False``：修复前的判据
      ``total_mean > standard_error 且 fraction >= 2/3``（逐位不变）；
    - ``paired_dimension=True``：``gain > paired_se 且 gain > 0``、
      ``total_mean >= -standard_error``、``fraction >= 2/3``；
    - ``min_effect_size`` 非 None（显式声明）时**再叠加** ``gain >= min_effect_size``。
    """
    if not paired_dimension or paired_gain is None or paired_se is None:
        ok = total_mean > standard_error and fraction >= 2.0 / 3.0
        return ok, "holdout-gate-v1", {
            "dimension_paired_gain": None, "dimension_paired_se": None}
    gain = float(paired_gain)
    paired_se_value = float(paired_se)
    dim_ok = gain > paired_se_value and gain > 0.0
    total_ok = total_mean >= -standard_error
    fraction_ok = fraction >= 2.0 / 3.0
    if min_effect_size is None:
        ok = dim_ok and total_ok and fraction_ok
        return ok, "paired-dimension-v1", {
            "dimension_paired_gain": gain, "dimension_paired_se": paired_se_value}
    effect_ok = gain >= float(min_effect_size)
    ok = dim_ok and total_ok and fraction_ok and effect_ok
    return ok, "paired-dimension-v2-min-effect", {
        "dimension_paired_gain": gain, "dimension_paired_se": paired_se_value,
        "min_effect_size": float(min_effect_size)}


# --- 联合候选公平调度（joint candidate turn-taking） --------------------------
#
# **已证可达性阻断**：`propose_hidden(limit=1)` 先对单坐标候选做真实同图对账，
# 再把通过了 §3 全部拒绝门的联合候选并入同一池按同一排序键取前 `limit` 个。单坐标
# 候选一旦占位，**联合候选虽然被构造、被真实对账、被 `kept`，却从未进入
# `evaluate_hidden`/holdout**（v3 报告 `joint_decisions=0`）。这不是拟合失败，而是
# 候选族在同一预算内的**选择顺序**问题。
#
# 修复是**版本化的公平调度**：当联合候选真实通过同一批门（同等合法）时，在**同一
# 总候选/接受预算**内按确定的轮次给它有限、可审计的尝试机会；不放宽任何证据/留出/
# 健康/回退门，不强制接受，也不给联合候选更高分。默认 `None` ⇒ 逐位等同修复前。
JOINT_CANDIDATE_FAIRNESS_POLICY_VERSION = "joint-candidate-turn-taking-v1"

# --- 动作后果最小修复（2026-09-13） -------------------------------------------
#
# **已由 64 训练审计确证的原理缺陷**：生长的 15 条决策全部是
# `joint=False` / `readout_coordinate_kind=None` / `pathway=residual-correction`
# 的逐维常数修正；只改"观察节点→输出节点权重 + 输出基"。它能把留出**总误差**
# 压下去（`holdout-gate-passed`），但对"同一 before、不同动作参数"的**预测差分**
# 没有任何要求：affine 读数下常数 basis 修正在差分里逐位抵消，却照样通过。
#
# 修复分三层（全部**只在显式配置动作后果策略时**启用，默认逐位等同修复前）：
#   1. 声明参数编码下，证据必须携带完整动作身份（缺则失败闭合，绝不用空 default）；
#   2. 该模式下 observation-only 候选在**提交前**显式拒绝（不得伪装成参数学习）；
#   3. 新增"动作条件配对差分门"：同一/相近 before、不同参数的预测差分 vs after 差分，
#      须方向一致且改善超过预登记的严格门（`se_multiplier * SE` 且 paired_groups 足够）。
#
# 预登记常量集中在 `ActionConsequencePolicy` 里，不是现场调参；`no_signal` 合法。
ACTION_CONSEQUENCE_POLICY_VERSION = "dn-action-consequence-v1"

# ---------------------------------------------------------------------------
# before 分组的**版本化口径**（动作条件配对差分门用）
#
# 版本只是分组口径的标识，不改任何门值（min_paired_groups / se_multiplier /
# min_directional_agreement 与以前逐位相同）。两个口径都确定、可复算：
#
# - ``PAIRED_GROUPING_VERSION``（默认，v2）：逐坐标绝对容差**保守 complete-link**。
#   候选 before 必须与目标组**每一个已归入成员**逐坐标差都 ``<= before_tolerance``
#   才允许归入（逐坐标 AND，且对全组），因此组内**任意两成员**的逐坐标差都
#   ``<= before_tolerance``（归纳不变式：旧组已满足任意 pair <= 容差，新成员又与
#   每个旧成员 <= 容差）。在满足条件的组里取与该组**代表**（首个成员）逐坐标最大差
#   最小者（并列取最早建立的组）；没有满足条件的组就新建组。组代表取**首个成员**
#   的 before（不随成员漂移）。
# - ``PAIRED_GROUPING_VERSION_TOLERANCE_V1``（历史 v1）：逐坐标容差**只与组代表**
#   比较的最近邻。两成员各自距代表 <= 容差时可相距至多 2×容差，所以组内任意 pair
#   并不保证 <= 容差——这是一个已被 v2 取代的**有缺陷**口径，仅保留为**只读复算**
#   分支，逐位复现旧分组与旧诊断（历史报告/控制态可读可复算），绝不作为新默认。
# - ``PAIRED_GROUPING_VERSION_LEGACY``：逐坐标 ``round(before_decimals)`` 精确
#   分桶，**逐位**复现修复前的分组与诊断，供历史报告只读复算。
PAIRED_GROUPING_VERSION = "dn-paired-grouping-complete-link-v2"
PAIRED_GROUPING_VERSION_TOLERANCE_V1 = "dn-paired-grouping-tolerance-v1"
PAIRED_GROUPING_VERSION_LEGACY = "dn-paired-grouping-rounded-v1"
PAIRED_GROUPING_VERSIONS = (
    PAIRED_GROUPING_VERSION,
    PAIRED_GROUPING_VERSION_TOLERANCE_V1,
    PAIRED_GROUPING_VERSION_LEGACY)
# 使用 ``before_tolerance`` 的口径（v2 complete-link 与历史 v1 只与代表比较）。
# legacy rounded 不使用容差。
PAIRED_GROUPING_TOLERANCE_VERSIONS = (
    PAIRED_GROUPING_VERSION, PAIRED_GROUPING_VERSION_TOLERANCE_V1)
PAIRED_GROUP_DIAGNOSTICS_SCHEMA = "dn-paired-group-diagnostics-v3"
PAIRED_GROUP_DIAGNOSTICS_SCHEMA_TOLERANCE_V1 = "dn-paired-group-diagnostics-v2"
# 动作条件配对覆盖预检的只读 schema（不参与判定；见
# `DNErrorDrivenGrowth.action_consequence_coverage`）。版本化以便审计侧识别口径。
ACTION_CONSEQUENCE_COVERAGE_SCHEMA = "dn-action-consequence-coverage-v1"
# 显式参数后果模式下，联合候选 preview 前的 support-only 优先级口径。
# 这只是验证顺序信号，不是接受门；没有真实 paired support 时保持旧排序。
JOINT_SUPPORT_PRIORITY_VERSION = "dn-joint-support-action-priority-v1"


@dataclass(frozen=True)
class ActionConsequencePolicy:
    """版本化的"动作后果"验收策略（只在显式启用时生效）。

    - ``before_decimals``：旧分组口径下把 before 规范化为分组键的小数位；
      **预登记常量**，不是现场调参。取 0 表示按整数桶分组。新口径下仅作为
      口径记录/兼容保留，不参与分组。
    - ``grouping_version``：before 分组的**版本化口径**，取值只能来自
      ``PAIRED_GROUPING_VERSIONS``。默认 ``PAIRED_GROUPING_VERSION``（v2，保守
      complete-link，组内任意两成员逐坐标差都 <= 容差）；历史
      ``PAIRED_GROUPING_VERSION_TOLERANCE_V1`` 只与组代表比较（组内 pair 不保证
      <= 容差），仅为只读复算保留；传 legacy 版本则逐位复现旧的舍入分桶。
    - ``before_tolerance``：逐坐标绝对容差（默认 v2 口径使用）。v2 下仅当候选 before
      与目标组**每个成员**的**每个**坐标绝对差都 ``<= before_tolerance`` 时才归入
      （逐坐标 AND 且对全组，保证组内任意 pair <= 容差）。**预登记常量**，不是现场调参。
    - ``min_paired_groups``：至少覆盖多少个 (before-group, 维度) 组合才允许声明改善；
    - ``se_multiplier``：配对 gain 必须超过 ``se_multiplier * paired_se``（严格门）；
    - ``min_directional_agreement``：预测差分与 after 差分方向一致的成对占比下限；
    - ``require_joint_candidate``：动作后果模式下是否要求候选必须是显式联合候选
      （至少一个观察坐标 + 一个完整参数动作坐标）。为真时 observation-only 候选被拒。
    """

    version: str = ACTION_CONSEQUENCE_POLICY_VERSION
    before_decimals: int = 3
    grouping_version: str = PAIRED_GROUPING_VERSION
    before_tolerance: float = 1e-3
    min_paired_groups: int = 4
    se_multiplier: float = 2.0
    min_directional_agreement: float = 0.75
    require_joint_candidate: bool = True

    def __post_init__(self) -> None:
        if self.version != ACTION_CONSEQUENCE_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown action consequence policy version {self.version!r}; "
                f"expected {ACTION_CONSEQUENCE_POLICY_VERSION!r}")
        if isinstance(self.before_decimals, bool) or not isinstance(self.before_decimals, int) \
                or self.before_decimals < 0:
            raise DNGrowthError("before_decimals must be a non-negative integer")
        if self.grouping_version not in PAIRED_GROUPING_VERSIONS:
            raise DNGrowthError(
                f"unknown paired grouping version {self.grouping_version!r}; "
                f"expected one of {PAIRED_GROUPING_VERSIONS!r}")
        tolerance = self.before_tolerance
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
                or not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
            raise DNGrowthError(
                "before_tolerance must be a finite number >= 0")
        if isinstance(self.min_paired_groups, bool) \
                or not isinstance(self.min_paired_groups, int) \
                or self.min_paired_groups < 1:
            raise DNGrowthError("min_paired_groups must be a positive integer")
        factor = self.se_multiplier
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) \
                or not math.isfinite(float(factor)) or float(factor) <= 0.0:
            raise DNGrowthError("se_multiplier must be a finite number > 0")
        agreement = self.min_directional_agreement
        if isinstance(agreement, bool) or not isinstance(agreement, (int, float)) \
                or not math.isfinite(float(agreement)) or not 0.0 <= float(agreement) <= 1.0:
            raise DNGrowthError(
                "min_directional_agreement must be a finite number in [0, 1]")
        if not isinstance(self.require_joint_candidate, bool):
            raise DNGrowthError("require_joint_candidate must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "before_decimals": self.before_decimals,
            "grouping_version": self.grouping_version,
            "before_tolerance": self.before_tolerance,
            "min_paired_groups": self.min_paired_groups,
            "se_multiplier": self.se_multiplier,
            "min_directional_agreement": self.min_directional_agreement,
            "require_joint_candidate": self.require_joint_candidate,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionConsequencePolicy":
        """从策略字典**失败闭合**地恢复，绝不猜测/静默升级。

        - 旧文档（本轮分组口径引入前）没有 ``grouping_version`` 键：其真实语义是
          **逐位 round 分桶**，因此按 ``PAIRED_GROUPING_VERSION_LEGACY`` 解释，
          **绝不**静默套用新的容差口径（那会把历史策略改成另一种判定）；
        - 显式声明**容差口径**（v2 complete-link 或历史 v1）却缺 ``before_tolerance``：
          拒绝，不替调用方发明容差；显式声明的 v1 文档按 v1 解释，**绝不**静默升级为
          v2（分组语义不同会悄悄改变判定），口径不一致由 ``__post_init__`` 与
          控制态恢复分别失败闭合；
        - 其余字段**不**做 ``bool``/``int``/``float``/``str`` 强制转换：原本的值直接交给
          ``__post_init__`` 校验，字符串/``bool``/非 finite/未知版本一律失败闭合，
          不会被强转成"看起来合法"的值绕过校验；
        - 结构不完整（缺必需标量键）或非 Mapping 同样失败闭合。

        旧的**完整**真实策略字典（无分组键、无容差键）保持可读：除分组/容差外的
        字段必须齐全，分组缺省按 legacy、容差缺省保留预登记默认（legacy 不参与分组）。
        """
        if not isinstance(payload, Mapping):
            raise DNGrowthError(
                "action consequence policy payload must be a mapping, got "
                f"{type(payload).__name__}")
        required = ("version", "before_decimals", "min_paired_groups",
                    "se_multiplier", "min_directional_agreement",
                    "require_joint_candidate")
        missing = [key for key in required if key not in payload]
        if missing:
            raise DNGrowthError(
                "action consequence policy payload is incomplete; missing "
                f"required keys {missing!r}")
        if "grouping_version" in payload:
            grouping_version = payload["grouping_version"]
        else:
            # 旧文档没有分组键 ⇒ 按 legacy rounded 解释（绝不静默升级为容差口径）。
            grouping_version = PAIRED_GROUPING_VERSION_LEGACY
        if "before_tolerance" in payload:
            before_tolerance = payload["before_tolerance"]
        elif grouping_version in PAIRED_GROUPING_TOLERANCE_VERSIONS:
            raise DNGrowthError(
                "action consequence policy declares a tolerance grouping "
                "version but omits before_tolerance; refusing to invent a "
                "tolerance")
        else:
            # legacy 口径不使用容差：保留预登记默认，字段形状保持完整。
            before_tolerance = 1e-3
        return cls(
            version=payload["version"],
            before_decimals=payload["before_decimals"],
            grouping_version=grouping_version,
            before_tolerance=before_tolerance,
            min_paired_groups=payload["min_paired_groups"],
            se_multiplier=payload["se_multiplier"],
            min_directional_agreement=payload["min_directional_agreement"],
            require_joint_candidate=payload["require_joint_candidate"])


@dataclass(frozen=True)
class JointCandidateFairnessPolicy:
    """版本化的联合候选公平调度（只在显式启用时生效）。

    - ``turn_period``：每隔多少个"隐藏通路真正获得机会"的轮次，让联合候选优先尝试
      一次；
    - ``joint_turn_offset``：相位，取值 ``[0, turn_period)``。`turn % turn_period ==
      joint_turn_offset` 的轮次为联合优先轮；
    - ``max_joint_attempts_per_cycle``：联合优先轮内最多让几个联合候选占位。硬上限
      是 ``MAX_HIDDEN_CANDIDATES_PER_CYCLE``，因此**不可能**通过它抬高总候选/接受预算。

    调度只依赖"候选族是否同等通过真实同图对账"这一控制流事实：不引用任何动作名/
    参数名/环境/任务规则，也不"为了学参数"硬挑。联合候选仍要走同一套留出门、逐维
    配对门、结构健康门与回退判定；被轮次选中只是**尝试机会**，不是接受。
    """

    version: str = JOINT_CANDIDATE_FAIRNESS_POLICY_VERSION
    turn_period: int = 2
    # 相位默认 1：轮次从 1 开始，`turn % 2 == 1` ⇒ **第一次**真正获得机会的隐藏轮就
    # 是联合轮。常见情形下每个 arm 只有一次隐藏机会（单坐标候选一旦占位就再难提出
    # 可行候选），相位 0 会让联合永远拿不到那一次机会——那正是本策略要修的可达性
    # 缺陷。之后严格交替（联合 / 单坐标 / 联合 …），不是永久优先。
    joint_turn_offset: int = 1
    max_joint_attempts_per_cycle: int = 1

    def __post_init__(self) -> None:
        if self.version != JOINT_CANDIDATE_FAIRNESS_POLICY_VERSION:
            raise DNGrowthError(
                f"unknown joint candidate fairness policy version {self.version!r}; "
                f"expected {JOINT_CANDIDATE_FAIRNESS_POLICY_VERSION!r}")
        if isinstance(self.turn_period, bool) or not isinstance(self.turn_period, int) \
                or self.turn_period < 1:
            raise DNGrowthError("turn_period must be a positive integer")
        if isinstance(self.joint_turn_offset, bool) \
                or not isinstance(self.joint_turn_offset, int) \
                or not 0 <= self.joint_turn_offset < self.turn_period:
            raise DNGrowthError(
                "joint_turn_offset must be an integer in [0, turn_period)")
        if isinstance(self.max_joint_attempts_per_cycle, bool) \
                or not isinstance(self.max_joint_attempts_per_cycle, int) \
                or self.max_joint_attempts_per_cycle < 1:
            raise DNGrowthError(
                "max_joint_attempts_per_cycle must be a positive integer")
        if self.max_joint_attempts_per_cycle > MAX_HIDDEN_CANDIDATES_PER_CYCLE:
            # 公平调度只能在**同一**总候选/接受预算内重新分配尝试机会；任何超过
            # 既有隐藏候选上限的值都是在抬高预算，失败闭合。
            raise DNGrowthError(
                "max_joint_attempts_per_cycle cannot exceed "
                "MAX_HIDDEN_CANDIDATES_PER_CYCLE (the fairness policy may only "
                "reorder attempts inside the same budget, never raise it)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "turn_period": self.turn_period,
            "joint_turn_offset": self.joint_turn_offset,
            "max_joint_attempts_per_cycle": self.max_joint_attempts_per_cycle,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "JointCandidateFairnessPolicy":
        return cls(
            version=str(payload.get("version")),
            turn_period=int(payload.get("turn_period")),
            joint_turn_offset=int(payload.get("joint_turn_offset", 1)),
            max_joint_attempts_per_cycle=int(
                payload.get("max_joint_attempts_per_cycle", 1)))


# --- 动作耦合读出的选择优先级（本轮） ------------------------------------------
#
# **已证选择缺陷**（真机 `data/exp-rot-4`，521 维文字形状，`affine` 读数）：
# 目标维 518（`self_produced_symbol_identity`）的隐藏读出候选**确实被构造出来**
# （读出坐标 523 = 声明的动作身份坐标，support |corr| = 1.0，support 误差
# 0.216183 → 1.04e-16，真实同图前向对账通过），但它**排在第 109/347 位**，而
# `propose_hidden` 每轮只对解析排序靠前的 `MAX_HIDDEN_PREVIEWS_PER_CYCLE`（8）个
# 候选做真实前向对账 ⇒ 它从未被预览、更从未进入判定。排序键的第一项是
# **support 上的绝对误差下降量**，而该量天然由误差量级决定：观察窗口维（`cp_*`
# / `sym_*`）的误差在 0.6 量级，目标维只有 0.216 —— "谁能把大误差压下去"压倒了
# "这一维的后果到底由谁决定"。
#
# 修复是**版本化的选择优先级**（只在显式启用时生效）：在**同一预览/接受预算**内，
# 把"证据表明其后果由动作码解释得比任何观察坐标都更好"的候选排到前面。判据全部
# 来自 support（`_hidden_candidate` / `_joint_candidate` 本来就要扫的坐标相关性，
# 不增加任何扫描）：`best_action_corr > best_observation_corr`，其中
# `best_observation_corr` / `best_action_corr` 分别是该维与**观察区**
# （坐标 < input_dim）和**动作区**（坐标 ≥ input_dim）里相关性最强的那个坐标的
# |corr|。策略不引用任何维号、动作名、参数名、环境或任务规则；它不放宽任何门、
# 不提高任何预算、不改变判定语义，只重排同一批候选的尝试顺序。默认 `None` ⇒
# 排序与候选载荷**逐位等同修复前**。
ACTION_COUPLED_PRIORITY_VERSION = "dn-action-coupled-readout-priority-v1"


@dataclass(frozen=True)
class ActionCoupledPriorityPolicy:
    """版本化的"动作耦合读出优先"策略（只在显式启用时生效）。

    它没有可调参数：判据与顺序完全由 support 证据与既有排序键给出，版本号只标识
    规则语义（"动作解释优于观察解释的维先试"）。任何未知版本一律失败闭合。
    """

    version: str = ACTION_COUPLED_PRIORITY_VERSION

    def __post_init__(self) -> None:
        if self.version != ACTION_COUPLED_PRIORITY_VERSION:
            raise DNGrowthError(
                f"unknown action-coupled priority policy version {self.version!r}; "
                f"expected {ACTION_COUPLED_PRIORITY_VERSION!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionCoupledPriorityPolicy":
        return cls(version=str(payload.get("version")))


class DNGrowthError(ValueError):
    """生长模块的输入或状态不满足契约。"""


# ---------------------------------------------------------------------------
# 学习状态显式合同（2026-09-13）
#
# 修复的缺陷：生产把"证据不足、根本没有候选被判定"与"证据完整、候选被门拒绝"
# 都记成同一个 ``REJECTED``，于是缺证据被错误地当成候选失败写进持久事件与报告。
# 这里给出**唯一**的归类实现：只从记录里**实际存在**的字段推导
# ``no_evidence`` / ``candidate_failed`` / ``accepted``（以及非候选失败的
# ``rolled_back`` / ``failed_closed``）。缺字段或未知状态一律抛
# ``DNGrowthError``，绝不猜测。本函数**只归类**，不改任何门、阈值或候选生成。
# ---------------------------------------------------------------------------
GROWTH_LEARNING_STATUS_SCHEMA = "dn-growth-learning-status-v2"
LEARNING_STATUS_NO_EVIDENCE = "no_evidence"
LEARNING_STATUS_CANDIDATE_FAILED = "candidate_failed"
LEARNING_STATUS_ACCEPTED = "accepted"
LEARNING_STATUS_ROLLED_BACK = "rolled_back"
LEARNING_STATUS_FAILED_CLOSED = "failed_closed"

GROWTH_LEARNING_STATUSES = (
    LEARNING_STATUS_NO_EVIDENCE,
    LEARNING_STATUS_CANDIDATE_FAILED,
    LEARNING_STATUS_ACCEPTED,
    LEARNING_STATUS_ROLLED_BACK,
    LEARNING_STATUS_FAILED_CLOSED,
)

# ---------------------------------------------------------------------------
# 评测阶段显式合同（2026-09-13, v2）
#
# 缺陷 v1 的遗留：把**提交前的结构前置拒绝**（observation-only / 单坐标 hidden
# 候选无法证明动作后果）与"证据完整但候选被门拒绝"混在一起，于是 52 条结构预筛
# 被统计成 52 次候选失败。修复分两个正交轴，**不新增/不放松任何门**：
#
# - ``evaluation_stage``：``not_attempted``（没有候选进入判定）/ ``precondition``
#   （候选在提交前被结构前置条件显式拒绝）/ ``evaluation``（候选真正进入 holdout
#   与配对差分门的判定）。
# - ``evaluated`` / ``precondition_rejected``：上者的两个布尔投影，逐条落账。
#
# 学习状态仍是 v1 的五个值；结构前置拒绝如实归入 ``no_evidence``（附结构原因），
# ``candidate_failed`` 只留给**真正进入判定且证据完整**的候选失败。旧记录没有这
# 三个字段时，用**既有 status/reason/holdout/paired 字段**可靠推出同一阶段；
# 推不出（未知形态）一律抛 ``DNGrowthError``，绝不猜测。
# ---------------------------------------------------------------------------
GROWTH_EVALUATION_STAGE_SCHEMA = "dn-growth-evaluation-stage-v1"
EVALUATION_STAGE_NOT_ATTEMPTED = "not_attempted"
EVALUATION_STAGE_PRECONDITION = "precondition"
EVALUATION_STAGE_EVALUATION = "evaluation"

GROWTH_EVALUATION_STAGES = (
    EVALUATION_STAGE_NOT_ATTEMPTED,
    EVALUATION_STAGE_PRECONDITION,
    EVALUATION_STAGE_EVALUATION,
)

# 提交前**结构前置条件**拒绝：候选连判定都没进，不是因为证据不足。命中即
# ``precondition``（still ``no_evidence`` in learning status，但带结构原因）。
_PRECONDITION_REJECTION_MARKERS = (
    "action-consequence-requires-joint",
)

# 根本没有候选进入候选阶段的显式跳过（窗口不完整 / 证据太少 / 回退冷静期 /
# 记忆中的已知拒绝）。命中即 ``not_attempted``。
_NOT_ATTEMPTED_MARKERS = (
    "dn-growth-refused",
    "dn-growth-not-attempted",
    "no-candidate-proposed",
    "evidence window is incomplete",
    "skipped_evidence_window_incomplete",
    "skipped_support_too_small",
    "skipped_holdout_too_small",
    "skipped_evidence_incomplete",
    "skipped_rollback_cooldown",
    "holdout-gate-rejected-remembered",
)

# 证据不足的显式标记：命中任一即判 ``no_evidence``（继续观察，不记 negative learning）。
_NO_EVIDENCE_MARKERS = (
    "action-consequence-no-paired-evidence",
    "action-consequence-too-few-paired-groups",
    "action-consequence-unmeasurable",
    "holdout-not-measurable",
    "fewer than two independent evidence_refs",
    "no counterexamples",
    "dn-growth-not-attempted",
    "dn-growth-refused",
    "evidence window is incomplete",
    "evidence-window-incomplete",
    "skipped_evidence_window_incomplete",
    "skipped_support_too_small",
    "skipped_holdout_too_small",
    "skipped_evidence_incomplete",
    "skipped_rollback_cooldown",
    "rollback-cooldown",
    "support-too-small",
    "holdout-too-small",
    "evidence-incomplete",
    "no-candidate-proposed",
)


def _is_finite_number(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _record_reason_text(record: Mapping[str, Any]) -> str:
    parts = []
    for key in ("reason", "diagnostic", "rejection_reason"):
        value = record.get(key)
        if isinstance(value, str):
            parts.append(value)
    consequence = record.get("action_consequence")
    if isinstance(consequence, Mapping):
        value = consequence.get("rejection_reason")
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts)


def _record_paired_metrics(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    consequence = record.get("action_consequence")
    if isinstance(consequence, Mapping):
        paired = consequence.get("paired_metrics")
        if isinstance(paired, Mapping):
            return paired
    paired = record.get("paired_metrics")
    return paired if isinstance(paired, Mapping) else None


def _record_policy(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    consequence = record.get("action_consequence")
    if isinstance(consequence, Mapping):
        policy = consequence.get("policy")
        if isinstance(policy, Mapping):
            return policy
    policy = record.get("action_consequence_policy")
    return policy if isinstance(policy, Mapping) else None


def _explicit_evaluation_stage(
    record: Mapping[str, Any]) -> tuple[str, bool, bool] | None:
    """读取新版记录里的显式评测阶段字段；三字段都缺失时返回 ``None``（旧记录）。

    显式字段自相矛盾（``evaluation_stage`` 与 ``evaluated``/
    ``precondition_rejected`` 不一致，或取值非法）一律抛错：不猜测。
    """
    stage = record.get("evaluation_stage")
    evaluated = record.get("evaluated")
    precondition = record.get("precondition_rejected")
    if stage is None and evaluated is None and precondition is None:
        return None
    if not isinstance(stage, str) or stage not in GROWTH_EVALUATION_STAGES:
        raise DNGrowthError(
            f"growth record has invalid evaluation_stage {stage!r}; expected one "
            f"of {GROWTH_EVALUATION_STAGES}")
    if evaluated is not None and not isinstance(evaluated, bool):
        raise DNGrowthError("growth record evaluated must be a bool when present")
    if precondition is not None and not isinstance(precondition, bool):
        raise DNGrowthError(
            "growth record precondition_rejected must be a bool when present")
    expected_evaluated = stage == EVALUATION_STAGE_EVALUATION
    expected_precondition = stage == EVALUATION_STAGE_PRECONDITION
    if evaluated is not None and bool(evaluated) != expected_evaluated:
        raise DNGrowthError(
            "growth record evaluated contradicts evaluation_stage; refusing to "
            "classify a self-inconsistent record")
    if precondition is not None and bool(precondition) != expected_precondition:
        raise DNGrowthError(
            "growth record precondition_rejected contradicts evaluation_stage; "
            "refusing to classify a self-inconsistent record")
    return stage, expected_evaluated, expected_precondition


def _derive_evaluation_stage(record: Mapping[str, Any]) -> str:
    """从**旧记录实际存在的字段**可靠推出评测阶段（仅用于缺显式字段的旧记录）。

    依赖顺序：显式的跳过/前置拒绝原因 → 状态 → holdout/paired 证据。推不出同一
    阶段（未知形态）一律抛 ``DNGrowthError``，绝不猜测。
    """
    raw_status = record.get("status")
    if not isinstance(raw_status, str) or not raw_status.strip():
        raise DNGrowthError("growth record has no status; cannot classify stage")
    status = raw_status.strip()
    reason_text = _record_reason_text(record)
    if status == "NOT_ATTEMPTED":
        return EVALUATION_STAGE_NOT_ATTEMPTED
    if any(marker in reason_text for marker in _NOT_ATTEMPTED_MARKERS):
        return EVALUATION_STAGE_NOT_ATTEMPTED
    if any(marker in reason_text for marker in _PRECONDITION_REJECTION_MARKERS):
        return EVALUATION_STAGE_PRECONDITION
    if status in ("ACCEPTED", "ROLLED_BACK", "FAILED_CLOSED",
                  "COMMITTED_UNPERSISTED"):
        return EVALUATION_STAGE_EVALUATION
    if status == "REJECTED":
        holdout_size = record.get("holdout_size")
        positive_holdout = (isinstance(holdout_size, int)
                            and not isinstance(holdout_size, bool)
                            and holdout_size > 0)
        if positive_holdout or _record_paired_metrics(record) is not None:
            return EVALUATION_STAGE_EVALUATION
        if any(marker in reason_text for marker in _NO_EVIDENCE_MARKERS):
            return EVALUATION_STAGE_NOT_ATTEMPTED
        raise DNGrowthError(
            "REJECTED record has no interpretable evaluation evidence "
            "(no explicit stage, no positive holdout/paired evidence, no known "
            "reason); refusing to guess whether it was evaluated")
    raise DNGrowthError(
        f"unknown growth record status {status!r}; refusing to guess an "
        "evaluation stage")


def classify_growth_evaluation(record: Mapping[str, Any]) -> dict[str, Any]:
    """把一条生长记录归入显式评测阶段（唯一权威，只读实际字段）。

    返回 ``{schema, evaluation_stage, evaluated, precondition_rejected, source}``。
    新版记录带显式字段时直接读取并做一致性校验（``source="explicit"``）；旧记录
    缺字段时按实际证据可靠推出（``source="derived"``）；推不出一律抛错。
    """
    if not isinstance(record, Mapping):
        raise DNGrowthError("growth record must be a mapping")
    explicit = _explicit_evaluation_stage(record)
    if explicit is not None:
        stage, evaluated, precondition = explicit
        source = "explicit"
    else:
        stage = _derive_evaluation_stage(record)
        evaluated = stage == EVALUATION_STAGE_EVALUATION
        precondition = stage == EVALUATION_STAGE_PRECONDITION
        source = "derived"
    return {
        "schema": GROWTH_EVALUATION_STAGE_SCHEMA,
        "evaluation_stage": stage,
        "evaluated": evaluated,
        "precondition_rejected": precondition,
        "source": source,
    }


def classify_growth_learning_status(record: Mapping[str, Any]) -> str:
    """把一条生长记录归类为显式学习状态（唯一权威，只读实际证据字段）。

    - ``accepted``：完整成对 holdout + 结构健康 + 图确实前进；
    - ``candidate_failed``：**真正进入判定**且证据完整但候选被门拒绝（保留原因）；
    - ``no_evidence``：证据不足 / 无候选被判定 / **提交前结构前置拒绝**；
    - ``rolled_back``：已接受世代配对退化被回退；
    - ``failed_closed``：引擎或持久化失败闭合。

    缺字段、非有限值或未知 ``status`` 一律抛 ``DNGrowthError``：拒绝猜测。
    """
    if not isinstance(record, Mapping):
        raise DNGrowthError("growth record must be a mapping")
    raw_status = record.get("status")
    if not isinstance(raw_status, str) or not raw_status.strip():
        raise DNGrowthError("growth record has no status; cannot classify")
    status = raw_status.strip()
    reason_text = _record_reason_text(record)
    window = record.get("window_contract")
    window_complete = (bool(window.get("complete"))
                       if isinstance(window, Mapping) else None)
    holdout_size = record.get("holdout_size")
    paired = _record_paired_metrics(record)

    if status == "ACCEPTED":
        if not isinstance(holdout_size, int) or isinstance(holdout_size, bool) \
                or holdout_size <= 0:
            raise DNGrowthError(
                "ACCEPTED record lacks a positive holdout_size; refusing to "
                "classify an acceptance without complete paired holdout evidence")
        if not _is_finite_number(record.get("holdout_error_before")) \
                or not _is_finite_number(record.get("holdout_error_after")):
            raise DNGrowthError(
                "ACCEPTED record lacks finite holdout_error_before/after")
        if record.get("changed") is not True:
            raise DNGrowthError("ACCEPTED record must have changed is True")
        before_rev = record.get("graph_revision_before")
        after_rev = record.get("graph_revision_after")
        advanced = (isinstance(before_rev, int) and isinstance(after_rev, int)
                    and after_rev > before_rev)
        if not advanced and not record.get("created_node_id") \
                and not record.get("created_edge_id"):
            raise DNGrowthError(
                "ACCEPTED record shows no graph advancement (revision/created id)")
        consequence = record.get("action_consequence")
        if isinstance(consequence, Mapping):
            if consequence.get("rejection_reason") is not None:
                raise DNGrowthError(
                    "ACCEPTED consequence record still carries a rejection_reason")
            if consequence.get("observation_coordinate") is None \
                    or consequence.get("action_coordinate") is None:
                raise DNGrowthError(
                    "ACCEPTED consequence record lacks observation/action "
                    "coordinates")
            if paired is None:
                raise DNGrowthError(
                    "ACCEPTED consequence record lacks paired_metrics")
            policy = _record_policy(record)
            if policy is None:
                raise DNGrowthError(
                    "ACCEPTED consequence record lacks its action consequence policy")
            verdict_ok, verdict_reason = _static_action_consequence_verdict(
                paired, policy)
            if not verdict_ok:
                raise DNGrowthError(
                    f"ACCEPTED consequence record fails the re-derived paired gate: "
                    f"{verdict_reason}")
        health = record.get("structural_health")
        if health is not None:
            if not isinstance(health, Mapping) or health.get("passed") is not True:
                raise DNGrowthError(
                    "ACCEPTED record has a structural health result that did not pass")
        return LEARNING_STATUS_ACCEPTED

    if status == "ROLLED_BACK":
        if not reason_text.startswith("rollback-after-degradation"):
            raise DNGrowthError(
                "ROLLED_BACK record lacks a rollback-after-degradation reason")
        if not _is_finite_number(record.get("holdout_error_before")) \
                or not _is_finite_number(record.get("holdout_error_after")):
            raise DNGrowthError(
                "ROLLED_BACK record lacks finite holdout_error_before/after")
        return LEARNING_STATUS_ROLLED_BACK

    if status in ("FAILED_CLOSED", "COMMITTED_UNPERSISTED"):
        return LEARNING_STATUS_FAILED_CLOSED

    if status == "NOT_ATTEMPTED":
        return LEARNING_STATUS_NO_EVIDENCE

    if status == "REJECTED":
        # 评测阶段优先：提交前的结构前置拒绝 / 根本没进候选阶段，都是"没有候选被
        # 真正判定"，如实归 `no_evidence`（旧记录缺显式字段时按原因/证据推出）。
        # 只有真正进入 holdout/配对门判定的候选失败才可能是 `candidate_failed`。
        evaluation = classify_growth_evaluation(record)
        if evaluation["evaluation_stage"] in (
                EVALUATION_STAGE_NOT_ATTEMPTED,
                EVALUATION_STAGE_PRECONDITION):
            return LEARNING_STATUS_NO_EVIDENCE
        # 证据不足的显式信号优先：此时候选没有（或无法）被完整判定。
        if window_complete is False:
            return LEARNING_STATUS_NO_EVIDENCE
        if any(marker in reason_text for marker in _NO_EVIDENCE_MARKERS):
            return LEARNING_STATUS_NO_EVIDENCE
        if paired is not None:
            policy = _record_policy(record)
            if policy is None:
                raise DNGrowthError(
                    "REJECTED record with paired_metrics lacks its policy; cannot "
                    "tell whether the paired gate had enough evidence")
            paired_count = paired.get("paired_count")
            paired_groups = paired.get("paired_groups")
            if not isinstance(paired_count, int) or not isinstance(paired_groups, int):
                raise DNGrowthError(
                    "REJECTED record has non-integer paired counts; refusing to guess")
            if paired_count < 1:
                return LEARNING_STATUS_NO_EVIDENCE
            min_groups = policy.get("min_paired_groups")
            if not isinstance(min_groups, int) or isinstance(min_groups, bool):
                raise DNGrowthError(
                    "action consequence policy lacks an integer min_paired_groups")
            if paired_groups < min_groups:
                return LEARNING_STATUS_NO_EVIDENCE
        if isinstance(holdout_size, int) and not isinstance(holdout_size, bool) \
                and holdout_size > 0:
            if not reason_text.strip():
                raise DNGrowthError(
                    "candidate failure record has no reason; refusing to classify")
            return LEARNING_STATUS_CANDIDATE_FAILED
        if holdout_size in (None, 0):
            # 既没有完整证据也没有配对指标，只能如实归为"没有可判定证据"。
            return LEARNING_STATUS_NO_EVIDENCE
        raise DNGrowthError(
            f"REJECTED record has an uninterpretable holdout_size {holdout_size!r}")

    raise DNGrowthError(
        f"unknown growth record status {status!r}; refusing to guess a learning state")


def _static_action_consequence_verdict(
    metrics: Mapping[str, Any], policy: Mapping[str, Any],
) -> tuple[bool, str]:
    """按记录内的策略**复算**配对差分门（与 `action_conditioned_verdict` 同判据）。

    只用于审计/归类（`classify_growth_learning_status`），不参与生产判定。
    """
    for key in ("min_paired_groups", "se_multiplier", "min_directional_agreement"):
        if key not in policy:
            raise DNGrowthError(
                f"action consequence policy lacks {key!r}; cannot re-derive the gate")
    min_groups = int(policy["min_paired_groups"])
    se_multiplier = float(policy["se_multiplier"])
    min_agreement = float(policy["min_directional_agreement"])
    paired_count = int(metrics.get("paired_count", 0))
    paired_groups = int(metrics.get("paired_groups", 0))
    if paired_count < 1:
        return False, "action-consequence-no-paired-evidence"
    if paired_groups < min_groups:
        return False, "action-consequence-too-few-paired-groups"
    gain = float(metrics.get("paired_gain", 0.0))
    se = float(metrics.get("paired_se", 0.0))
    if gain <= 0.0:
        return False, "action-consequence-no-directional-gain"
    if not gain > se_multiplier * se:
        return False, "action-consequence-gain-below-se-multiplier"
    if float(metrics.get("directional_agreement", 0.0)) < min_agreement:
        return False, "action-consequence-direction-disagreement"
    return True, "action-consequence-gate-passed"


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DNGrowthError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise DNGrowthError(f"{name} must be finite")
    return number


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DNGrowthError(f"{name} must be a non-empty string")
    return value.strip()


def _health_summary(health: Mapping[str, Any]) -> str:
    """把一份结构健康判定压成一行可审计的文本（用于拒绝原因与接受理由）。"""

    def show(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.6f}"

    rejects = health.get("hard_rejects") or ()
    return (
        f"sensitivity_ratio={show(health.get('sensitivity_ratio'))}, "
        f"effective_dim_ratio={show(health.get('effective_dim_ratio'))}, "
        f"clamp_delta={show(health.get('clamp_delta'))}, "
        f"readout={health.get('readout')!r}, "
        f"scanned_evidence={health.get('evidence_n')}, "
        f"hard_rejects={list(rejects)}"
        + (f" ({health.get('statement')})" if health.get("statement") else ""))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / float(len(values))


def _abs_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    """``|corr(left, right)|``；任一侧方差为 0 时返回 0（"没有变化"⇒"没有信息"）。

    用来在多个观察通道之间**尺度无关**地选择"哪个通道的激活最解释这条残差"。
    不引入任何阈值常数：并列时由调用方按通道序取最小。
    """
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = _mean(left)
    right_mean = _mean(right)
    covariance = sum((left[i] - left_mean) * (right[i] - right_mean)
                     for i in range(len(left)))
    left_var = sum((value - left_mean) ** 2 for value in left)
    right_var = sum((value - right_mean) ** 2 for value in right)
    if left_var <= 0.0 or right_var <= 0.0:
        return 0.0
    return abs(covariance) / math.sqrt(left_var * right_var)


def _standard_error(values: Sequence[float]) -> float:
    """均值标准误：``总体标准差 / sqrt(n)``。

    它由**样本自身的离散度**给出，是本模块唯一的门槛尺度，不是调出来的常数：
    "改善/退化是否超过这个量"等价于"这是不是超出该批留出证据自身抖动能解释的
    范围"。样本数 < 2 时返回 0（无法估计离散度，此时门槛为 0，由 2/3 占比条件
    单独把关）。
    """
    if len(values) < 2:
        return 0.0
    center = _mean(values)
    variance = sum((value - center) ** 2 for value in values) / float(len(values))
    return math.sqrt(variance) / math.sqrt(float(len(values)))


def _bounded(values: Sequence[str], limit: int) -> tuple[str, ...]:
    """取前 ``limit`` 条（确定性切片；证据门只要求独立引用与非空证据组）。

    **保持修复前语义**：默认（legacy / content-hash / 未显式配置）路径逐位不变。
    动作后果模式需要"证据引用与本轮 support/holdout 同属最近窗口"时，走
    :func:`_recent`，而不是全局改这里的取头行为——全局取尾会改动默认模式写入图的
    证据引用，从而改变默认模式的持久图 revision/hash，违背"显式 opt-in、默认不变"。
    """
    return tuple(str(item) for item in list(values)[:limit])


def _recent(values: Sequence[str], limit: int) -> tuple[str, ...]:
    """取**最近** `limit` 条（确定性尾切片）。

    只在动作后果模式（显式 `ActionConsequencePolicy` + 声明参数编码 + 显式联合策略）
    里替代 :func:`_bounded`，使提交给图证据门的引用不再是**最早**的 episode，而与本轮
    最近窗口拟合的 support/holdout 同窗（2026-09-13 审计：旧 `_bounded` 取头会把
    ``evidence_refs``/``support``/``counterexamples``/``holdout_markers`` 钉死最早
    episode）。默认模式继续走 `_bounded`。
    """
    return tuple(str(item) for item in list(values)[-limit:])


CANDIDATE_EVIDENCE_SCHEMA = "dn-candidate-raw-evidence-v1"
CANDIDATE_EVIDENCE_STRATEGY_VERSION = "same-forward-candidate-evidence-v2"
CANDIDATE_EVIDENCE_LEGACY_STRATEGY_VERSION = "same-forward-candidate-evidence-v1"
CANDIDATE_EVIDENCE_MAX_ROWS = 64
CANDIDATE_EVIDENCE_MAX_WIDTH = 256


def candidate_evidence_width_bound(declared_width: int) -> int:
    """候选预测捕获的宽度上界：**至少覆盖声明的观察宽度**。

    上界是内存/代价上界（每维一行浮点），**不是学习门**。但当它小于声明的观察
    宽度时，它就不再是上界而是一道永远关闭的门：实测（真实语料、窗口 1024）每一
    条证据的预测宽度都是 1024 > 256，`_error_of` 在捕获第 0 行时就抛
    ``candidate prediction capture exceeds bound``，被如实归入
    ``holdout-not-measurable``——任何候选都**永远**无法测量。

    因此本上界跟随**声明的**观察宽度（`DNErrorDrivenGrowth(observation_dimensions=
    ...)`），对既有视觉通道（148 维）逐位不变；非法宽度失败闭合。
    """
    if isinstance(declared_width, bool) or not isinstance(declared_width, int) \
            or declared_width < 0:
        raise DNGrowthError("declared observation width must be a non-negative int")
    return max(CANDIDATE_EVIDENCE_MAX_WIDTH, int(declared_width))


def _candidate_payload_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def _candidate_prediction_hash(rows: Any) -> str | None:
    try:
        encoded = json.dumps(rows, ensure_ascii=True, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()


def validate_candidate_evidence(
    evidence: Mapping[str, Any], *,
    max_width: int = CANDIDATE_EVIDENCE_MAX_WIDTH,
) -> bool:
    """Read-only validator for persisted raw candidate evidence.

    It recomputes prediction array shapes/hashes and the candidate digest.  Missing
    fields, malformed arrays, non-finite numbers, or unverifiable unavailable
    measurements are rejected without modifying the supplied mapping.

    ``max_width`` 是允许的预测宽度上界（缺省是修复前的 256）。声明了更宽观察的
    通道（例如文字窗口 1024）必须按**同一个**推导上界
    （`candidate_evidence_width_bound`）校验，否则它自己写出的合法记录会被判成
    损坏。上界本身不是判定：判定的仍然是内容摘要与哈希。
    """
    if isinstance(max_width, bool) or not isinstance(max_width, int) \
            or max_width < 1:
        raise TypeError("max_width must be a positive integer")
    if not isinstance(evidence, Mapping):
        return False
    required = (
        "schema", "candidate_id", "candidate_digest", "strategy_version",
        "graph_before_hash", "graph_after_hash", "graph_revision_before",
        "graph_revision_after", "support_refs", "holdout_refs",
        "action_parameters", "prediction_before", "prediction_after",
        "prediction_shapes", "prediction_hashes", "support_metrics",
        "holdout_metrics", "paired_metrics", "candidate_payload",
    )
    if any(key not in evidence for key in required):
        return False
    if evidence.get("schema") != CANDIDATE_EVIDENCE_SCHEMA:
        return False
    if not all(isinstance(evidence.get(key), str) and evidence[key]
               for key in ("candidate_id", "candidate_digest", "strategy_version",
                           "graph_before_hash", "graph_after_hash")):
        return False
    if (type(evidence.get("graph_revision_before")) is not int
            or type(evidence.get("graph_revision_after")) is not int
            or evidence["graph_revision_before"] < 0
            or evidence["graph_revision_after"] < 0):
        return False
    for key in ("support_refs", "holdout_refs"):
        values = evidence.get(key)
        if not isinstance(values, list) or len(values) > CANDIDATE_EVIDENCE_MAX_ROWS \
                or any(not isinstance(item, str) or not item for item in values):
            return False
    for key in ("support_metrics", "holdout_metrics", "paired_metrics"):
        if not isinstance(evidence.get(key), Mapping):
            return False
        status = evidence[key].get("status")
        if status not in ("measured", "unavailable"):
            return False
        if status == "unavailable" and not isinstance(evidence[key].get("reason"), str):
            return False
    actions = evidence.get("action_parameters")
    if not isinstance(actions, Mapping):
        return False
    unavailable = actions.get("status") == "unavailable"
    if unavailable and (not isinstance(actions.get("reason"), str)
                        or not actions["reason"]):
        return False
    for split in ("support", "holdout"):
        rows = actions.get(split)
        if not isinstance(rows, list):
            return False
        if unavailable:
            if rows or evidence[split + "_metrics"].get("status") != "unavailable":
                return False
            continue
        refs = evidence[split + "_refs"]
        if len(rows) != len(refs):
            return False
        for ref, row in zip(refs, rows):
            if (not isinstance(row, Mapping) or row.get("evidence_ref") != ref
                    or not isinstance(row.get("action"), str) or not row["action"]
                    or (row.get("action_type") is not None
                        and not isinstance(row["action_type"], str))
                    or not isinstance(row.get("parameters"), Mapping)):
                return False
    if not isinstance(evidence.get("candidate_payload"), Mapping):
        return False
    shapes = evidence.get("prediction_shapes")
    hashes = evidence.get("prediction_hashes")
    before = evidence.get("prediction_before")
    after = evidence.get("prediction_after")
    if not isinstance(shapes, Mapping) or not isinstance(hashes, Mapping):
        return False
    for key in ("before", "after"):
        if key not in hashes or not isinstance(hashes[key], str):
            return False
    for phase, rows in (("before", before), ("after", after)):
        if not isinstance(rows, Mapping):
            return False
        phase_shapes = shapes.get(phase)
        if not isinstance(phase_shapes, Mapping):
            return False
        for split in ("support", "holdout"):
            values = rows.get(split)
            shape = phase_shapes.get(split)
            if not isinstance(values, list) or not isinstance(shape, list) \
                    or len(shape) != 2 or any(type(n) is not int or n < 0 for n in shape):
                return False
            if len(values) != shape[0] or len(values) > CANDIDATE_EVIDENCE_MAX_ROWS:
                return False
            if unavailable and (values or shape != [0, 0]):
                return False
            if evidence[split + "_metrics"].get("status") == "measured" and (
                    len(values) != len(evidence[split + "_refs"]) or shape[1] == 0):
                return False
            if any(not isinstance(row, list) or len(row) != shape[1]
                   or len(row) > max_width
                   or any(isinstance(value, bool) or not isinstance(value, (int, float))
                          or not math.isfinite(float(value)) for value in row)
                   for row in values):
                return False
        strategy = evidence["strategy_version"]
        if strategy == CANDIDATE_EVIDENCE_LEGACY_STRATEGY_VERSION:
            # v1 emitted this fixed order before the outer file writer sorted keys.
            ordered = {"support": rows["support"], "holdout": rows["holdout"]}
            encoded = json.dumps(ordered, ensure_ascii=True, separators=(",", ":"),
                                 allow_nan=False).encode("utf-8")
            prediction_hash = hashlib.sha256(encoded).hexdigest()
        elif strategy == CANDIDATE_EVIDENCE_STRATEGY_VERSION:
            prediction_hash = _candidate_prediction_hash(rows)
        else:
            return False
        if prediction_hash != hashes[phase]:
            return False
    digest_payload = {key: value for key, value in evidence.items()
                      if key != "candidate_digest"}
    try:
        if _candidate_payload_digest(digest_payload) != evidence["candidate_digest"]:
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _paired_before_groups(

    items: Sequence["DNTransitionEvidence"],
    policy: "ActionConsequencePolicy",
) -> "dict[tuple[float, ...], list[int]]":
    """动作条件配对差分门的**唯一** before 分组实现（版本化、确定性、可复算）。

    三种口径：

    - ``PAIRED_GROUPING_VERSION``（默认，v2）：逐坐标绝对容差**保守 complete-link**。
      按 ``items`` 的原始顺序单遍处理；每条证据的 before 当且仅当与目标组**每一个
      已归入成员**逐坐标差都 ``<= before_tolerance`` 时才允许归入，并在所有满足条件
      的组里取与该组**代表**（首个成员，不随成员漂移）逐坐标最大差最小者（并列取最早
      建立的组）；没有满足条件的组就新建组。因为旧组在归入前已满足"任意两成员逐坐标
      差 <= 容差"，新成员又与每个旧成员 <= 容差，所以**组内任意两成员**逐坐标差
      ``<= before_tolerance`` 始终成立。任一坐标超出容差即不合并（逐坐标 AND，对全组），
      绝不做 OR 合并。
    - ``PAIRED_GROUPING_VERSION_TOLERANCE_V1``（历史 v1，只读复算）：逐坐标绝对容差
      最近邻，但**只与本组代表比较**，不校验其它成员。两成员各自距代表 <= 容差时
      可相距至多 2×容差，因此组内任意 pair 不保证 <= 容差——这是被 v2 取代的旧口径，
      逐位复现旧分组，仅供历史报告/控制态复算，绝不作为新默认。
    - ``PAIRED_GROUPING_VERSION_LEGACY``：逐坐标 ``round(before_decimals)`` 精确
      分桶，**逐位**复现修复前的分组，供历史报告只读复算。

    所有口径都只依赖 ``items`` 的顺序与 ``policy`` 的预登记常量：无随机源、不看
    壁钟，同一输入任何时刻得到同一分组。容差口径（v2 / v1）下 before 含非 finite
    坐标时抛 ``DNGrowthError``（失败闭合），绝不把 NaN/inf 当成"相近"。
    """
    version = policy.grouping_version
    groups: dict[tuple[float, ...], list[int]] = {}
    if version == PAIRED_GROUPING_VERSION_LEGACY:
        # 逐位复现旧行为：不额外校验 finite，不改变任何分组结果。
        for index, item in enumerate(items):
            key = tuple(round(float(value), policy.before_decimals)
                        for value in item.before)
            groups.setdefault(key, []).append(index)
        return groups
    tolerance = float(policy.before_tolerance)
    complete_link = version == PAIRED_GROUPING_VERSION
    representatives: list[tuple[float, ...]] = []
    # 每组的全部成员 before：complete-link 分支要求候选与**每个**成员都在容差内，
    # 从而维持"组内任意 pair <= 容差"的不变式；v1 分支不使用（只比代表）。
    members: list[list[tuple[float, ...]]] = []
    for index, item in enumerate(items):
        before = tuple(float(value) for value in item.before)
        for value in before:
            if not math.isfinite(value):
                raise DNGrowthError(
                    "paired grouping requires finite before coordinates; a "
                    "non-finite before cannot be grouped honestly")
        best_position: int | None = None
        best_distance = math.inf
        for position, representative in enumerate(representatives):
            if len(representative) != len(before):
                raise DNGrowthError(
                    "before vectors have inconsistent widths; refusing to group "
                    "transitions of different observation dimensions")
            representative_distance = max(
                (abs(before[coordinate] - representative[coordinate])
                 for coordinate in range(len(before))),
                default=0.0)
            if representative_distance > tolerance:
                continue
            if complete_link and not all(
                    max((abs(before[coordinate] - member[coordinate])
                         for coordinate in range(len(before))), default=0.0)
                    <= tolerance
                    for member in members[position]):
                # 只与代表近、却与组内某个成员相差超过容差 ⇒ 归入会破坏
                # "组内任意 pair <= 容差"的合同，保守地拒绝该组。
                continue
            if representative_distance < best_distance:
                best_distance = representative_distance
                best_position = position
        if best_position is None:
            representatives.append(before)
            members.append([before])
            groups[before] = [index]
        else:
            members[best_position].append(before)
            groups[representatives[best_position]].append(index)
    return groups


# §AD：这些证据字段取值为 ``None`` 时**不写进 JSON 载荷**（控制态/内存导出）。
# 理由：``None`` 同时表示"没声明时间线"与"没有可核的位置事实"，两者都不是一条**事实**；
# 写一个 ``null`` 键会让**未声明**的运行的控制态载荷与修复前不同（违约）。真正需要
# 区分两者的地方是**池条目**（`timeline_facts.refusal`）与逐轮对齐报告
# （``verdict_unresolved``），那里两者是分开如实记的。
EVIDENCE_JSON_OMITTED_WHEN_NONE: frozenset[str] = frozenset(
    ("verdict_fact_index", "frame_verdict_lag"))


@dataclass(frozen=True)
class DNTransitionEvidence:
    """主体自己经历的一条真实转移（用于提议与判定）。

    ``before`` / ``after`` 是**真实观察向量**（规范维度顺序，原始单位）；
    ``action`` 是动作规范串，原样交给 `ComputeSubgraph.encode_action`，本模块
    不解释它的语义；``time_index`` 只用于确定性排序（不用于学习）。

    **参数级动作（本轮）**：可选 ``action_type`` + ``parameters`` 给出这条转移的
    完整参数意图。给出后，本模块在生产前向与留出前向上都走
    `ComputeSubgraph.predict_with_parameters`（同一个声明编码），因此"生长拟合的
    输入"与"生产前向的输入"逐位一致。缺参数（声明模式下）会被编码合同拒绝，
    绝不用空 default 顶替。

    **K1（§K）判定的监督配对**：可选 ``verdict`` / ``problem`` / ``situation`` 三个
    字段把"**这一次产出被环境判成什么**"连同它的配对键（情境 / 题内容身份；动作
    身份本来就在证据上）逐字带在转移证据上。三个字段默认都是空串 ⇒ **未声明的运行
    逐位不变**（`as_dict` / 控制态载荷里连键都不出现）；给了 ``verdict`` 就必须是
    环境验证器自己声明的三值之一（``UNVERIFIED`` 或任何其它取值一律拒绝——"没有
    判定"绝不冒充一次判定）。这些字段**不是**答案、不是规则：题内容身份是"这一行
    是什么"的摘要，判定是环境自己给出的结论。
    """

    time_index: int
    action: str
    before: tuple[float, ...]
    after: tuple[float, ...]
    evidence_ref: str
    action_type: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)
    # K1：这一次产出被环境判成什么（声明三值之一，或空 = 未声明）。
    verdict: str = ""
    # K1：配对键——被判的那道题的**内容身份**与这一次的情境键（空 = 未声明）。
    problem: str = ""
    situation: str = ""
    # §V：这一条**任务目标（答案/判定）实际用的输入帧**的可复算身份（空 = 未声明）。
    # 只在声明了 `TaskFrameBindingPolicy` 时由运行时逐条写入；默认全是空串 ⇒
    # `as_dict()` / 控制态载荷里连键都不出现，未声明的运行逐位不变。
    # 它们是**只读事实**：帧身份字符串 + 两个布尔自检（`None` = 没有可核的事实）。
    task_frame_id: str = ""
    task_frame_source: str = ""
    task_frame_statement_match: bool | None = None
    task_frame_answer_match: bool | None = None
    # §AD：**时间线的只读位置事实**（默认 ``None`` = 未声明时间线 ⇒ `as_dict()` /
    # 控制态载荷里连键都不出现，未声明的运行逐位不变）。
    #   * ``verdict_fact_index``：这条判定**真正判的那条产出**的时间线序号；
    #   * ``frame_verdict_lag``：帧自报的判定序号与本条 ``time_index`` 的差
    #     （**如实记下"帧带的判定更早"这条事实**，不是被修法掩盖）。
    # 两者都**只读**：不进任何目标、不进任何门控、不参与任何判定。
    verdict_fact_index: int | None = None
    frame_verdict_lag: int | None = None
    # §AE：**对象身份令牌**（空 = 未声明对象身份 ⇒ `as_dict()` / 控制态载荷里连键
    # 都不出现，未声明的运行逐位不变）。它是**帧自己已声明坐标的纯函数**（内容块 ×
    # 已声明的对象长度），由运行时按**唯一**实现 `declared_object_token` 算出后逐字
    # 带在证据上；**只读**：不进任何目标、不进任何门控、不参与任何判定。
    object_token: str = ""
    # 规范意图文档（只由 __post_init__ 从 action_type/parameters 派生）。
    intent_document: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.time_index, bool) or not isinstance(self.time_index, int) \
                or self.time_index < 0:
            raise DNGrowthError("time_index must be a non-negative integer")
        action = _text(self.action, "action")
        before = tuple(_finite(value, "before") for value in self.before)
        after = tuple(_finite(value, "after") for value in self.after)
        if not before or len(before) != len(after):
            raise DNGrowthError("before and after must be non-empty and equally wide")
        ref = _text(self.evidence_ref, "evidence_ref")
        verdict = str(self.verdict).strip()
        if verdict and verdict not in VERDICT_SUPERVISION_TOKENS:
            raise DNGrowthError(
                f"undeclared verdict token {verdict!r} on a transition; the "
                f"declared tokens are {list(VERDICT_SUPERVISION_TOKENS)} (a "
                "transition without a declared verdict leaves the field empty, "
                "which is not one of the three)")
        problem = str(self.problem).strip()
        situation = str(self.situation).strip()
        action_type = str(self.action_type).strip()
        if action_type:
            try:
                frozen = canonical_parameters(self.parameters)
                document = canonical_action_document(action_type, self.parameters)
            except (TypeError, ValueError) as exc:
                raise DNGrowthError(
                    f"action parameters are not a canonical identity: {exc}")
        else:
            if self.parameters:
                raise DNGrowthError(
                    "action_type is required when parameters are given; an unnamed "
                    "parameter set is not a canonical action identity")
            frozen = MappingProxyType({})
            document = ""
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "before", before)
        object.__setattr__(self, "after", after)
        object.__setattr__(self, "evidence_ref", ref)
        object.__setattr__(self, "action_type", action_type)
        object.__setattr__(self, "parameters", frozen)
        object.__setattr__(self, "intent_document", document)
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "problem", problem)
        object.__setattr__(self, "situation", situation)
        # §V：帧身份与配对自检都是**只读事实**。空帧身份 ⇒ 三个字段一律回到声明空值
        # （绝不出现"有一个帧身份但没来源"这种半截事实）。
        frame_id = str(self.task_frame_id).strip()
        frame_source = str(self.task_frame_source).strip()
        if not frame_id and not frame_source:
            object.__setattr__(self, "task_frame_id", "")
            object.__setattr__(self, "task_frame_source", "")
            object.__setattr__(self, "task_frame_statement_match", None)
            object.__setattr__(self, "task_frame_answer_match", None)
        else:
            if frame_source not in TASK_FRAME_SOURCE_CODES:
                raise DNGrowthError(
                    f"undeclared task frame source {frame_source!r}; the declared "
                    f"sources are {list(TASK_FRAME_SOURCE_CODES)}")
            if not frame_id:
                raise DNGrowthError(
                    "a task frame source without a frame identity is a half fact; "
                    "refusing it instead of recording an unverifiable frame")
            for name, value in (("task_frame_statement_match",
                                 self.task_frame_statement_match),
                                ("task_frame_answer_match",
                                 self.task_frame_answer_match)):
                if value is not None and type(value) is not bool:
                    raise DNGrowthError(
                        f"{name} must be a bool or None (None = no checkable fact)")
            object.__setattr__(self, "task_frame_id", frame_id)
            object.__setattr__(self, "task_frame_source", frame_source)
        # §AD：时间线的两条只读位置事实必须是"非负整数或 None"（绝不出现半截事实：
        # 一个负数序号、一个布尔、一个字符串）。它们不改任何行为，只是账。
        for name, value in (("verdict_fact_index", self.verdict_fact_index),
                            ("frame_verdict_lag", self.frame_verdict_lag)):
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)):
                raise DNGrowthError(
                    f"{name} must be an integer or None (None = no checkable fact)")
            if value is not None and int(value) < 0:
                raise DNGrowthError(
                    f"{name} must be non-negative; a negative position is not a "
                    "position in any timeline")
        # §AE：对象身份令牌是一个**非空字符串或空串**（空 = 未声明）；它不是位置、
        # 不是判定，也不含任何答案或算式规则。
        token = str(self.object_token).strip()
        if token and not token.startswith(f"{OBJECT_TOKEN_SCHEMA}:"):
            raise DNGrowthError(
                f"undeclared object token {token!r}; the declared token form is "
                f"{OBJECT_TOKEN_SCHEMA}:<hex> (a token from another scheme is never "
                "read as one of this one)")
        object.__setattr__(self, "object_token", token)

    @property
    def width(self) -> int:
        return len(self.before)

    @property
    def has_intent(self) -> bool:
        """是否携带完整参数意图（声明编码模式必须为真）。"""
        return bool(self.action_type)

    def action_cache_key(self) -> str:
        """动作部分的确定性缓存键：有意图用完整规范文档，否则用动作串。"""
        return self.intent_document or self.action

    @property
    def has_verdict(self) -> bool:
        """这一条转移是否带着**已声明**的判定（空 = 未声明，不是"某个判定"）。"""
        return bool(self.verdict)

    def verdict_pairing(self) -> dict[str, Any] | None:
        """这条转移的**监督配对**（情境 / 动作身份 / 题内容身份 → 判定），或 ``None``。

        只在真的带着一次已声明判定时给出；未声明时**不编**一份缺键的配对。它是
        只读事实（可逐字进报告与账本），不含答案、不含任何规则。
        """
        if not self.verdict:
            return None
        return {
            "schema": VERDICT_SUPERVISION_SCHEMA,
            "situation": self.situation or None,
            "action": self.action,
            "action_type": self.action_type or None,
            "action_identity": (self.action_cache_key() if self.has_intent else None),
            "problem": self.problem or None,
            "verdict": self.verdict,
        }

    def as_dict(self) -> dict[str, Any]:
        record = {"time_index": self.time_index, "action": self.action,
                  "action_type": self.action_type or None,
                  "parameters": (dict(self.parameters) if self.has_intent else None),
                  "width": self.width, "evidence_ref": self.evidence_ref}
        if self.verdict or self.problem or self.situation:
            # K1 的声明事实：**只在真的带上时**出现（未声明的运行逐位不变）。
            record["verdict"] = self.verdict or None
            record["problem"] = self.problem or None
            record["situation"] = self.situation or None
        if self.task_frame_id or self.task_frame_source:
            # §V 的声明事实：**只在真的带上时**出现（未声明的运行逐位不变）。
            record["task_frame_id"] = self.task_frame_id or None
            record["task_frame_source"] = self.task_frame_source or None
            record["task_frame_statement_match"] = self.task_frame_statement_match
            record["task_frame_answer_match"] = self.task_frame_answer_match
        if self.verdict_fact_index is not None or self.frame_verdict_lag is not None:
            # §AD 的声明事实：**只在真的带上时**出现（未声明的运行逐位不变）。
            record["verdict_fact_index"] = self.verdict_fact_index
            record["frame_verdict_lag"] = self.frame_verdict_lag
        if self.object_token:
            # §AE 的声明事实：**只在真的带上时**出现（未声明的运行逐位不变）。
            record["object_token"] = self.object_token
        return record


@dataclass(frozen=True)
class DNGrowthCandidate:
    """一个由 support 残差提出的候选变异（还未提交）。

    一次候选提交的是**两件必须同时成立的事**（见
    `ComputeSubgraph.commit_residual_correction`）：

    - ``weight``：`观察输入节点 → 输出节点` 那条直连边的**新**权重
      （``= 当前权重 + 增量``）；
    - ``output_basis``：该输出节点的**新**预测基 ``latent[0]``
      （``= 当前基 + 增量``）。

    为什么幅度必须由基承担：当前前向是 ``prediction_j = activation(output_j) ·
    latent_j[0]`` 且 ``activation`` 被 clamp 到 [0,1]，所以"只加一条边"最多只能把
    该维预测移动 ≤ 1 个观察单位，而原始观察可达数百。方向由边承担、幅度由基承担，
    两者一起长。

    ``replaces_edge_id`` 非空时表示该 (观察输入, 输出) 之间已有直连边，提交必须
    "RETIRE 旧边 + CONNECT 新边" **原子**完成。
    """

    dimension: int
    weight: float
    output_basis: float
    current_weight: float
    current_basis: float
    weight_delta: float
    basis_delta: float
    systematic_residual: float
    support_dispersion: float
    observation_node_id: str
    output_node_id: str
    replaces_edge_id: str | None = None
    # Affine readout can correct a constant residual by changing only the output
    # intercept.  Such a candidate must not add an observation edge.
    basis_only: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) \
                or self.dimension < 0:
            raise DNGrowthError("dimension must be a non-negative integer")
        for name in ("weight", "output_basis", "current_weight", "current_basis",
                     "weight_delta", "basis_delta", "systematic_residual",
                     "support_dispersion"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        object.__setattr__(self, "observation_node_id",
                           _text(self.observation_node_id, "observation_node_id"))
        object.__setattr__(self, "output_node_id",
                           _text(self.output_node_id, "output_node_id"))
        if self.replaces_edge_id is not None:
            object.__setattr__(self, "replaces_edge_id",
                               _text(self.replaces_edge_id, "replaces_edge_id"))
        if not isinstance(self.basis_only, bool):
            raise DNGrowthError("basis_only must be a boolean")

    def as_dict(self) -> dict[str, Any]:
        return {"dimension": self.dimension, "weight": self.weight,
                "output_basis": self.output_basis,
                "current_weight": self.current_weight,
                "current_basis": self.current_basis,
                "weight_delta": self.weight_delta,
                "basis_delta": self.basis_delta,
                "systematic_residual": self.systematic_residual,
                "support_dispersion": self.support_dispersion,
                "observation_node_id": self.observation_node_id,
                "output_node_id": self.output_node_id,
                "replaces_edge_id": self.replaces_edge_id,
                "basis_only": self.basis_only}


@dataclass(frozen=True)
class DNHiddenPathwayCandidate:
    """一个由 support 残差提出的**隐藏读出通路**候选（T19；还未提交）。

    与 `DNGrowthCandidate` 的区别：后者只改"一条观察→输出直连边 + 该输出节点的预测
    基"，每个输出维仍然是"观察的一个标量投影 + clamp"；本候选长出的是一个**隐藏节点**
    加上它到该输出维的通路：

    .. code-block:: text

        观察输入节点 ──(bias_weight)──┐
                                      ├──▶ 新输出节点（latent[0] = output_basis）
        新隐藏读出节点 ──(readout_weight)──┘

    读出节点带 `observation-readout:<摘要>` 标签，前向里它的激活由**原始输入向量**
    （观察 ⊕ 动作码）直接决定（`multi_output.is_observation_readout`），因此主体的
    隐藏层第一次真正随观察变化——而不是只看一个被 clamp 饱和成常数的输入标量。

    规则（全部由 support 证据给出，没有可调常数）：

    .. code-block:: text

        t_i      = obs_i / (2·mean_support(obs))        ← 目标激活，均值 = 操作点
        z_i,k    = (y_i,k − μ_k) / σ_k                  ← support 上的标准化输入坐标
        c_k      = mean_i( (t_i − mean(t)) · z_i,k )    ← 一步规则（逐坐标）
        k*       = argmax_k |c_k|                       ← 证据选出**一个**坐标
        latent   = e_k* / (σ_k* · max_i |y_i,k*/σ_k*|)  ← 前激活落在 [-1, 1]
        act_i    = clamp( bias·a_obs + clamp(latent·y_i) )
        basis'   = Σ_i(obs_i · act_i) / Σ_i(act_i²)     ← 一步幅度规则（线性参数即精确解）

    `bias = OPERATING_POINT` 把读出变化放到激活范围的中点，使响应既不贴 0 也不贴 1
    饱和（贴边时读出等于常数，结构就是惰性的）。
    """

    dimension: int
    readout_coordinate: int
    readout_coordinate_kind: str
    readout_latent: tuple[float, ...]
    readout_weight: float
    bias_weight: float
    output_basis: float
    current_basis: float
    basis_delta: float
    systematic_residual: float
    support_dispersion: float
    correlation: float
    coordinate_mean: float
    coordinate_scale: float
    support_error_before: float
    support_error_after: float
    activation_mean: float
    activation_dispersion: float
    output_node_id: str
    observation_node_id: str
    retired_edge_ids: tuple[str, ...] = ()
    # 多坐标联合读出（v1）：``joint=True`` 时 ``readout_latent`` 至少一个观察坐标
    # （``< input_dim``）与一个动作码坐标（``>= input_dim``）非零，
    # ``readout_coordinates`` 恰为全部非零坐标。单坐标候选保持原语义（默认 False/()）。
    joint: bool = False
    readout_coordinates: tuple[int, ...] = ()
    matrix_condition: float | None = None
    interaction_ratio: float | None = None
    # 有界可学投影（D1/R2）：``projection=True`` 时 ``readout_latent`` 的非零坐标
    # 是**逐坐标前向贪心 + 正交最小二乘**在全部输入坐标上选出的（可以多于两个、
    # 也可以全是观察坐标），``readout_coordinates`` 恰为全部非零坐标，
    # ``projection_bounds`` 是这次拟合的**声明界审计**（L2/L1 实测值与界、坐标数、
    # 是否发生等比投影）。默认 False/None ⇒ 既有候选的载荷与原记录**逐位不变**。
    projection: bool = False
    projection_bounds: dict[str, Any] | None = None
    # 门控分层读出（M1+M3/R2）：``gated=True`` 时 ``gated_features`` 是本次要**同时**
    # 装上的全部新读出特征（有序 ``((latent, weight), ...)``），
    # ``preserved_readout_nodes`` 是本维**已有**读出特征（``((node_id, weight), ...)``，
    # 源节点不退休、边按新权重重建 = 累积而不是替换），``gated_report`` 是这次构造的
    # 只读审计（层值 / 坐标 / 符号 / 门控系数 / 各层激活区间 / 拒绝原因）。
    # 默认 False/() ⇒ 既有候选的载荷与原记录**逐位不变**。
    gated: bool = False
    gated_features: tuple[tuple[tuple[float, ...], float], ...] = ()
    preserved_readout_nodes: tuple[tuple[str, float], ...] = ()
    gated_report: dict[str, Any] | None = None
    # 显式参数后果模式下的 support-only 预览排序审计字段。None/空值表示旧路径。
    priority_basis: str | None = None
    priority_version: str | None = None
    priority_score: float | None = None
    support_paired_priority: dict[str, Any] | None = None
    support_paired_metrics: dict[str, Any] | None = None
    support_prediction_rows: tuple[dict[str, Any], ...] = ()
    # 动作耦合优先（``ACTION_COUPLED_PRIORITY_VERSION``）的 support-only 审计记录：
    # ``best_observation_correlation`` / ``best_action_correlation`` / ``excess``。
    # 只在显式启用该策略时非 None（未启用时逐位等同修复前：候选载荷里没有这个键）。
    action_coupling: dict[str, Any] | None = None

    # �?`DNGrowthCandidate` 共用�?决策字段"（`_decision` �?`_remembered` 用它。
    # 构造同一种决定记录，两种通路的审计口径因此完全一致）�?
    @property
    def weight(self) -> float:
        return self.readout_weight

    @property
    def current_weight(self) -> float:
        return 0.0

    @property
    def weight_delta(self) -> float:
        return self.readout_weight

    @property
    def replaces_edge_id(self) -> None:
        return None

    def __post_init__(self) -> None:
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) \
                or self.dimension < 0:
            raise DNGrowthError("dimension must be a non-negative integer")
        if isinstance(self.readout_coordinate, bool) \
                or not isinstance(self.readout_coordinate, int) \
                or self.readout_coordinate < 0:
            raise DNGrowthError("readout_coordinate must be a non-negative integer")
        kind = _text(self.readout_coordinate_kind, "readout_coordinate_kind")
        if kind not in ("observation", "action-code"):
            raise DNGrowthError(
                "readout_coordinate_kind must be observation or action-code")
        for name in ("readout_weight", "bias_weight", "output_basis", "current_basis",
                     "basis_delta", "systematic_residual", "support_dispersion",
                     "correlation", "coordinate_mean", "coordinate_scale",
                     "support_error_before", "support_error_after",
                     "activation_mean", "activation_dispersion"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        latent = tuple(_finite(value, "readout_latent") for value in self.readout_latent)
        if not latent or not any(value != 0.0 for value in latent):
            raise DNGrowthError("readout_latent must contain a non-zero weight")
        object.__setattr__(self, "readout_latent", latent)
        object.__setattr__(self, "readout_coordinate_kind", kind)
        object.__setattr__(self, "output_node_id",
                           _text(self.output_node_id, "output_node_id"))
        object.__setattr__(self, "observation_node_id",
                           _text(self.observation_node_id, "observation_node_id"))
        object.__setattr__(self, "retired_edge_ids",
                           tuple(str(item) for item in self.retired_edge_ids))
        if not isinstance(self.joint, bool):
            raise DNGrowthError("joint must be a boolean")
        if not isinstance(self.projection, bool):
            raise DNGrowthError("projection must be a boolean")
        coordinates = tuple(self.readout_coordinates)
        for value in coordinates:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DNGrowthError(
                    "readout_coordinates must be non-negative integers")
        if self.joint or self.projection:
            if len(coordinates) < 2:
                raise DNGrowthError(
                    "a joint or projection readout candidate needs at least two "
                    "coordinates")
            if len(set(coordinates)) != len(coordinates):
                raise DNGrowthError("readout_coordinates must be distinct")
            non_zero = tuple(index for index, value in enumerate(latent)
                             if value != 0.0)
            if non_zero != coordinates:
                raise DNGrowthError(
                    "readout_coordinates must list exactly the non-zero latent "
                    "coordinates")
        elif coordinates:
            raise DNGrowthError(
                "readout_coordinates is only meaningful for a joint or projection "
                "candidate")
        object.__setattr__(self, "readout_coordinates", coordinates)
        if self.projection_bounds is not None:
            if not isinstance(self.projection_bounds, Mapping):
                raise DNGrowthError("projection_bounds must be a mapping or None")
            if self.projection_bounds.get("version") \
                    != PROJECTION_READOUT_POLICY_VERSION:
                raise DNGrowthError(
                    "projection_bounds records an unknown projection policy version "
                    f"{self.projection_bounds.get('version')!r}")
            record = {
                key: _finite(self.projection_bounds.get(key),
                             f"projection_bounds.{key}")
                for key in ("l2_norm", "l1_norm", "l2_bound", "l1_bound")}
            enabled = self.projection_bounds.get("rescaled")
            if not isinstance(enabled, bool):
                raise DNGrowthError("projection_bounds.rescaled must be a boolean")
            count = self.projection_bounds.get("coordinates")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise DNGrowthError(
                    "projection_bounds.coordinates must be a positive integer")
            record["version"] = PROJECTION_READOUT_POLICY_VERSION
            record["rescaled"] = enabled
            record["coordinates"] = count
            object.__setattr__(self, "projection_bounds",
                               MappingProxyType(record))
        if self.projection and self.projection_bounds is None:
            raise DNGrowthError(
                "a projection candidate must carry its declared bounds audit")
        if self.matrix_condition is not None:
            object.__setattr__(self, "matrix_condition",
                               _finite(self.matrix_condition, "matrix_condition"))
        if self.interaction_ratio is not None:
            object.__setattr__(self, "interaction_ratio",
                               _finite(self.interaction_ratio, "interaction_ratio"))
        if self.action_coupling is not None:
            if not isinstance(self.action_coupling, Mapping):
                raise DNGrowthError(
                    "action_coupling must be a mapping or None")
            if self.action_coupling.get("version") != ACTION_COUPLED_PRIORITY_VERSION:
                raise DNGrowthError(
                    "action_coupling records an unknown priority policy version "
                    f"{self.action_coupling.get('version')!r}")
            record = {
                key: _finite(self.action_coupling.get(key), f"action_coupling.{key}")
                for key in ("best_observation_correlation", "best_action_correlation",
                            "excess")}
            record["version"] = ACTION_COUPLED_PRIORITY_VERSION
            object.__setattr__(self, "action_coupling", MappingProxyType(record))

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "pathway": "hidden-readout",
            "joint": self.joint,
            "readout_coordinates": list(self.readout_coordinates),
            "matrix_condition": self.matrix_condition,
            "interaction_ratio": self.interaction_ratio,
            "dimension": self.dimension,
            "readout_coordinate": self.readout_coordinate,
            "readout_coordinate_kind": self.readout_coordinate_kind,
            "readout_weight": self.readout_weight,
            "bias_weight": self.bias_weight,
            "output_basis": self.output_basis,
            "current_basis": self.current_basis,
            "basis_delta": self.basis_delta,
            "systematic_residual": self.systematic_residual,
            "support_dispersion": self.support_dispersion,
            "correlation": self.correlation,
            "coordinate_mean": self.coordinate_mean,
            "coordinate_scale": self.coordinate_scale,
            "support_error_before": self.support_error_before,
            "support_error_after": self.support_error_after,
            "activation_mean": self.activation_mean,
            "activation_dispersion": self.activation_dispersion,
            "output_node_id": self.output_node_id,
            "observation_node_id": self.observation_node_id,
            "retired_edge_ids": list(self.retired_edge_ids),
        }
        # These fields exist only for the explicit parameter-consequence path.  Keep
        # the legacy candidate report shape unchanged for every other path.
        if self.priority_basis is not None or self.priority_version is not None:
            result.update({
                "priority_basis": self.priority_basis,
                "priority_version": self.priority_version,
                "priority_score": self.priority_score,
                "support_paired_priority": self.support_paired_priority,
                "support_paired_metrics": self.support_paired_metrics,
                "support_prediction_rows": [dict(row)
                                            for row in self.support_prediction_rows],
            })
        # 动作耦合优先的审计记录只在显式启用该策略时出现：未启用时候选载荷与
        # 修复前逐字节相同。
        if self.action_coupling is not None:
            result["action_coupling"] = dict(self.action_coupling)
        # 有界可学投影的两个字段同理：非投影候选的载荷与修复前逐字节相同。
        if self.projection:
            result["projection"] = True
            result["projection_bounds"] = (
                None if self.projection_bounds is None
                else dict(self.projection_bounds))
        # 门控分层读出的字段同理：非门控候选的载荷与修复前逐字节相同。
        if self.gated:
            result["gated"] = True
            result["gated_features"] = [
                {"latent": list(latent), "weight": weight}
                for latent, weight in self.gated_features]
            result["preserved_readout_nodes"] = [
                {"node_id": node_id, "weight": weight}
                for node_id, weight in self.preserved_readout_nodes]
            result["gated_report"] = (None if self.gated_report is None
                                      else dict(self.gated_report))
        return result


@dataclass(frozen=True)
class DNVerifiedGeneration:
    """一个通过留出判定的"已验证世代"：**提交前**的快照 + 接受时刻的留出误差。

    保存的是提交前的快照，因此回退该世代就是"RETIRE 这条生长、恢复到它之前"。

    ``holdout_evidence`` 保存**当初用于接受判定的那批留出转移**。退化检测必须在这
    同一批证据上做：否则"留出集随窗口滚动"会带来纯粹的分布漂移，被误判成"这条生长
    退化了"，从而级联回退掉本来有效的结构（实测过：一批数据里连续回退 4 代）。
    分布漂移不是退化——那是下一轮 support 残差该重新提议的事。
    """

    generation: int
    dimension: int
    weight: float
    output_basis: float
    edge_id: str | None
    node_id: str | None
    replaced_edge_id: str | None
    graph_revision: int
    # 检查点 v3：**只有回滚目标**（最新一代）随文件带完整图快照；更早的世代只有
    # 摘要（`snapshot_hash` + `graph_revision` + 接受记录），因此这里允许 `None`。
    # 内存里的记录仍是修复前的形态（一代一份快照），`control_state()` 在**导出时**
    # 才按"只留回滚目标"落盘（见 `VERIFIED_SNAPSHOT_POLICY_RETAINED`）。
    snapshot: GraphSnapshot | None
    holdout_mean_error: float
    holdout_error_standard_error: float
    holdout_size: int
    accepted_at_evidence: int
    holdout_evidence: tuple[DNTransitionEvidence, ...] = ()
    pathway: str = "residual-correction"
    readout_node_id: str | None = None
    readout_coordinate: int | None = None
    # 联合候选的全部读出坐标；单坐标/旧记录为空元组（默认值 ⇒ 旧控制态兼容）。
    readout_coordinates: tuple[int, ...] = ()
    # 该世代**提交前**那张图的摘要身份。v3 里即使没有随文件带来的完整图，这一项
    # 也必须在（它是"这条记录描述的是哪张图"的唯一身份）；旧记录本来就有它。
    snapshot_hash: str | None = None
    # 该世代接受判定所用的那批留出转移的**引用**（内容身份，不是数值）。v3 的摘要
    # 记录不再随文件带整批数值，但"这条接受用的是哪些经历"必须在（否则接受记录无法
    # 被独立复核）；`holdout_evidence` 仍在时以它为准。
    holdout_evidence_refs: tuple[str, ...] = ()

    def effective_snapshot_hash(self) -> str | None:
        """这条记录描述的**提交前图**的摘要：有完整图时以图为准（自证）。"""
        if self.snapshot is not None:
            return self.snapshot.snapshot_hash
        return self.snapshot_hash

    def as_dict(self) -> dict[str, Any]:
        return {"generation": self.generation, "dimension": self.dimension,
                "weight": self.weight, "output_basis": self.output_basis,
                "edge_id": self.edge_id, "node_id": self.node_id,
                "replaced_edge_id": self.replaced_edge_id,
                "graph_revision": self.graph_revision,
                "snapshot_hash": self.effective_snapshot_hash(),
                "holdout_mean_error": self.holdout_mean_error,
                "holdout_error_standard_error": self.holdout_error_standard_error,
                "holdout_size": self.holdout_size,
                "accepted_at_evidence": self.accepted_at_evidence,
                "pathway": self.pathway,
                "readout_node_id": self.readout_node_id,
                "readout_coordinate": self.readout_coordinate,
                "readout_coordinates": list(self.readout_coordinates),
                "holdout_evidence_refs": ([item.evidence_ref
                                           for item in self.holdout_evidence]
                                          or list(self.holdout_evidence_refs))}


@dataclass(frozen=True)
class DNGrowthDecision:
    """一个候选的完整判定记录（ACCEPTED / REJECTED / ROLLED_BACK）。"""

    dimension: int
    weight: float
    output_basis: float
    current_weight: float
    current_basis: float
    weight_delta: float
    basis_delta: float
    status: str
    reason: str
    systematic_residual: float
    support_dispersion: float
    holdout_size: int
    holdout_error_before: float | None
    holdout_error_after: float | None
    holdout_improvement: float | None
    holdout_standard_error: float | None
    improved_fraction: float | None
    changed: bool
    inert: bool
    graph_revision_before: int
    graph_revision_after: int
    nodes_before: int
    nodes_after: int
    edges_before: int
    edges_after: int
    created_edge_id: str | None = None
    created_node_id: str | None = None
    replaced_edge_id: str | None = None
    evidence_refs: tuple[str, ...] = ()
    support: tuple[str, ...] = ()
    counterexamples: tuple[str, ...] = ()
    holdout_markers: tuple[str, ...] = ()
    pathway: str = "residual-correction"
    readout_coordinate: int | None = None
    readout_coordinate_kind: str | None = None
    readout_node_id: str | None = None
    bias_weight: float | None = None
    retired_edge_ids: tuple[str, ...] = ()
    # 多坐标联合读出（v1）：``joint=False`` 时为空/None，逐位等同修复前记录。
    joint: bool = False
    readout_coordinates: tuple[int, ...] = ()
    matrix_condition: float | None = None
    interaction_ratio: float | None = None
    # §L：投影候选标记（**只在候选真的来自投影族时为 True**）。默认 False ⇒
    # `as_dict()` 不写这两个键 ⇒ 既有记录的载荷**逐位不变**；为 True 时事件里能
    # 直接数出"投影候选进生长事件的条数"（不必再从坐标数/条件数反推）。
    projection: bool = False
    projection_bounds: dict[str, Any] | None = None
    # R2e：门控候选标记（**只在声明了门控尝试优先级、且候选真的来自门控族**时为
    # True）。默认 False ⇒ `as_dict()` 不写这两个键 ⇒ 未声明时的记录载荷逐位不变。
    gated: bool = False
    gated_report: dict[str, Any] | None = None
    same_input_prediction_changed: bool | None = None
    same_input_prediction_max_delta: float | None = None
    same_input_prediction_dim_delta: float | None = None
    # 结构健康判定（F2）：``None`` 表示该轴未启用（或未走到那一步）。启用时带上
    # 提交前后的成对指�?+ 逐条条件 + 结论，使"为什么接�?拒绝"可独立复核。
    structural_health: dict[str, Any] | None = None
    # 目标口径（F3）：判定所依据的聚合口径版本、活维数与其内容摘要。
    # **必须**逐条落账：`dimension_order_digest` 对目标口径沉默（T51 §3.4），
    # 没有这个标记时，新旧口径下的 `holdout_error_*` 会被静默混算。
    objective_version: str = OBJECTIVE_VERSION_RAW_SUM
    alive_dimension_count: int | None = None
    alive_dimensions_digest: str | None = None
    # 接受判据的身份（T60）：``holdout-gate-v1`` = 修复前那条（总账显著改善）；
    # ``paired-dimension-v1`` = 逐维配对（候选自己那一维显著改善 + 总账守卫）。
    # **必须逐条落账**：两种判据下的 `holdout_improvement` 不是同一个意思，
    # 没有这个标记就会被静默混算。
    gate_kind: str = "holdout-gate-v1"
    dimension_paired_gain: float | None = None
    dimension_paired_se: float | None = None
    # 最小效应量（D1/R3）：启用时判据是 `paired-dimension-v2-min-effect`，该字段记录
    # **当时声明的下限**（预测单位）。默认 None ⇒ 旧记录逐位不变。
    min_effect_size: float | None = None
    # 动作后果（2026-09-13）：只在显式动作后果模式下非 None。带策略、成对差分指标、
    # 动作响应与拒绝原因；**必须逐条落账**，否则无法区分"逐维常数修正"与"动作条件
    # 预测改善"。``None`` = 该轴未启用（逐位等同修复前记录）。
    action_consequence: dict[str, Any] | None = None
    # 评测阶段显式标记（2026-09-13, v2）：候选是否通过结构前置条件、真正进入
    # holdout/配对门判定。``precondition_rejected=True``（等价
    # ``evaluation_stage="precondition"``, ``evaluated=False``）表示该候选在提交前被
    # 结构前置条件显式拒绝——这是结构预筛，不是候选失败，也不是原始样本丢失。
    # ``not_attempted`` = 根本没有候选进入候选阶段。
    evaluation_stage: str = EVALUATION_STAGE_EVALUATION
    evaluated: bool = True
    precondition_rejected: bool = False
    # 本轮证据窗口的只读契约（条数/时间范围/动作身份/尺度口径/完整性）。
    window_contract: dict[str, Any] | None = None
    # 有界、可复算的真实候选前向证据；旧记录没有该字段时保持兼容。
    candidate_evidence: dict[str, Any] | None = None
    growth_policy_version: str = "joint-affine-basis-fallback-v2"

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "schema": GROWTH_SCHEMA_TAG,
            "growth_policy_version": self.growth_policy_version,
            "pathway": self.pathway,
            "dimension": self.dimension,
            "weight": self.weight,
            "output_basis": self.output_basis,
            "current_weight": self.current_weight,
            "current_basis": self.current_basis,
            "weight_delta": self.weight_delta,
            "basis_delta": self.basis_delta,
            "status": self.status,
            "reason": self.reason,
            "systematic_residual": self.systematic_residual,
            "support_dispersion": self.support_dispersion,
            "holdout_size": self.holdout_size,
            "holdout_error_before": self.holdout_error_before,
            "holdout_error_after": self.holdout_error_after,
            "holdout_improvement": self.holdout_improvement,
            "holdout_standard_error": self.holdout_standard_error,
            "improved_fraction": self.improved_fraction,
            "changed": self.changed,
            "inert": self.inert,
            "graph_revision_before": self.graph_revision_before,
            "graph_revision_after": self.graph_revision_after,
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "edges_before": self.edges_before,
            "edges_after": self.edges_after,
            "created_edge_id": self.created_edge_id,
            "created_node_id": self.created_node_id,
            "replaced_edge_id": self.replaced_edge_id,
            "readout_coordinate": self.readout_coordinate,
            "readout_coordinate_kind": self.readout_coordinate_kind,
            "readout_node_id": self.readout_node_id,
            "bias_weight": self.bias_weight,
            "retired_edge_ids": list(self.retired_edge_ids),
            "joint": self.joint,
            "readout_coordinates": list(self.readout_coordinates),
            "matrix_condition": self.matrix_condition,
            "interaction_ratio": self.interaction_ratio,
            "same_input_prediction_changed": self.same_input_prediction_changed,
            "same_input_prediction_max_delta": self.same_input_prediction_max_delta,
            "same_input_prediction_dim_delta": self.same_input_prediction_dim_delta,
            "structural_health": self.structural_health,
            "objective_version": self.objective_version,
            "alive_dimension_count": self.alive_dimension_count,
            "alive_dimensions_digest": self.alive_dimensions_digest,
            "gate_kind": self.gate_kind,
            "dimension_paired_gain": self.dimension_paired_gain,
            "dimension_paired_se": self.dimension_paired_se,
            "min_effect_size": self.min_effect_size,
            "action_consequence": self.action_consequence,
            "evaluation_stage": self.evaluation_stage,
            "evaluated": self.evaluated,
            "precondition_rejected": self.precondition_rejected,
            "window_contract": self.window_contract,
            "candidate_evidence": self.candidate_evidence,
            "evidence_refs": list(self.evidence_refs),
            "support": list(self.support),
            "counterexamples": list(self.counterexamples),
            "holdout_markers": list(self.holdout_markers),
        }
        if self.projection:
            # §L：**只在候选真的来自投影族时**才写这两个键 ⇒ 既有记录（含联合/
            # 单坐标/残差候选）的载荷逐位不变；而"投影候选进生长事件的条数"从此
            # 可以直接数，不必从坐标数/条件数反推。
            payload["projection"] = True
            payload["projection_bounds"] = (
                None if self.projection_bounds is None
                else dict(self.projection_bounds))
        if self.gated:
            # R2e：同上——只在声明了门控尝试优先级**且**候选真的来自门控族时才写
            # 这两个键。R2d 留下的缺口正是"门控候选到底有没有进事件、进的那条是谁
            # 说不清"；写上它以后，判据②（有没有门控候选被接受）由事件本身逐条回答，
            # 不必再从轮级计数里反推。
            payload["gated"] = True
            payload["gated_report"] = (None if self.gated_report is None
                                       else dict(self.gated_report))
        return payload


def _evidence_to_json(item: DNTransitionEvidence) -> dict[str, Any]:
    """JSON-safe evidence payload: derived fields dropped, frozen maps thawed.

    ``DNTransitionEvidence.parameters`` is a frozen mapping and ``intent_document``
    is derived (``init=False``); both are reconstructed on restore, so they must
    not be passed back into the constructor or handed to ``json.dumps`` raw.

    §AD：``EVIDENCE_JSON_OMITTED_WHEN_NONE`` 里的字段在取值为 ``None`` 时**不写键**
    —— 这正是"未声明时间线时控制态载荷逐字节相同"的那一条；"没有可核的事实"与
    "没有声明"在控制态里因此同形，而两者在**池条目**（`timeline_facts` 的
    ``refusal``）与逐轮对齐报告（``verdict_unresolved``）里是分开如实记的。
    """
    payload: dict[str, Any] = {}
    for spec in fields(item):
        if not spec.init:
            continue
        value = getattr(item, spec.name)
        if value is None and spec.name in EVIDENCE_JSON_OMITTED_WHEN_NONE:
            continue
        payload[spec.name] = dict(value) if spec.name == "parameters" else value
    return payload


def action_code_for(shape: Any, item: DNTransitionEvidence) -> tuple[float, ...]:
    """一条证据在给定形状下的动作码（与生产前向**同一条**编码）。

    - 声明参数编码：必须携带完整意图，用 ``encode_action_parameters`` 按声明布局
      编码（缺参/未知参数被拒绝）；
    - 内容哈希编码：沿用修复前的 ``encode_action(动作串, 通道数)``。
    """
    if int(getattr(shape, "action_channels", 0)) <= 0:
        return ()
    if getattr(shape, "action_encoding", None) == ACTION_ENCODING_DECLARED_SCHEMA:
        schema = getattr(shape, "action_schema", None)
        if schema is None:
            raise DNGrowthError(
                "declared action encoding without a schema; refusing to encode")
        if not item.has_intent:
            raise DNGrowthError(
                "declared action encoding requires the evidence to carry a full "
                "action_type + parameters; a bare action name is not enough")
        return encode_action_parameters(schema, item.action_type, item.parameters)
    return encode_action(item.action, int(shape.action_channels))


def dn_forward_input(
    item: DNTransitionEvidence,
    width: int,
    *,
    dimensions: Sequence[str] = DN_INPUT_DIMENSIONS,
) -> tuple[float, ...]:
    """把一条转移证据的 ``before`` 观察投影成 **DN 计算子图的输入向量**（唯一权威）。

    **必须与生产前向走同一条投影。** 生产侧是 `runtime.core_bridge._dn_forward` →
    `dual_prediction.dn_input_vector`：按规范维序取值 → 逐维
    ``squash(v) = v / (1 + |v|)`` → 按 ``(index * width) // count`` 分桶。

    **T46 查明的缺陷（本函数就是那个修复）**：在这之前，生长闭环在四处直接喂
    **原始观察值**（`_predict` / `_predict_on_graph` / `_fed_vector` / `_activation`）。
    原始观察的全维均值约 **6.07**，经输入节点的 ``clamp`` 后恒为 **1.0**；
    而生产实际喂的是 squash 后的向量（均值 **0.145**），激活是 **0.145**。
    于是 ``weight_increment = mean(r·a)/mean(a²)`` 在 ``a ≡ 1`` 时退化成 ``mean(r)``，
    与 ``basis_increment`` **完全相同** ⇒ ``Δw ≡ Δbasis`` ⇒ 叠加创世
    （``current_weight = 0``、``current_basis = 1.0``）恒等地长出 ``w = basis − 1``，
    并把 10 个输出通道钉成饱和常数。**生长因此一直在优化生产并不运行的那个前向**，
    "留出改善了"与"部署改善了"之间没有任何已被证明的联系。

    实现上只调用 `dn_input_vector` **这一个**权威投影；``dimensions`` 取规范维序的
    前 ``len(item.before)`` 项，使小形状（机制测试）与生产形状走**同一条算法**，
    并在 148 维生产情形下与生产**逐位相同**。取值多于规范维数时**拒绝猜测**（失败闭合）。
    """
    ordered = tuple(float(value) for value in item.before)
    if not ordered:
        raise DNGrowthError("transition evidence must carry a non-empty observation")
    canonical = tuple(str(name) for name in dimensions)
    if not canonical or any(not name.strip() for name in canonical):
        raise DNGrowthError("observation dimension names must be non-empty")
    names = canonical[:len(ordered)]
    if len(names) != len(ordered):
        raise DNGrowthError(
            "transition evidence carries more observation values than there are "
            "canonical dimension names; refusing to guess their names")
    return dn_input_vector({name: value for name, value in zip(names, ordered)},
                           width, dimensions=names)


def systematic_residuals(residuals: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """逐维**有符号**系统性残差（每维在全部样本上的均值）。

    单次噪声在均值里相互抵消；只有方向一致的偏差会留下非零值。这正是
    "系统性"与"单次噪声"的分界，也是候选排序的依据。
    """
    if not residuals:
        raise DNGrowthError("residuals cannot be empty")
    width = len(residuals[0])
    if width < 1:
        raise DNGrowthError("residuals must be non-empty per sample")
    if any(len(row) != width for row in residuals):
        raise DNGrowthError("all residual rows must share the same width")
    count = float(len(residuals))
    return tuple(sum(float(row[index]) for row in residuals) / count
                 for index in range(width))


def _diagnostics_note(diagnostics: MutableMapping[str, Any] | None) -> Callable[[str], None]:
    """T73 只读诊断的计数器工厂：不传收集器时返回**真正的 no-op**。

    为什么做成工厂而不是在每处写 `if diagnostics is not None:`：调用点有十几处，
    写成条件会让纯计算路径被诊断语句淹没；这里保证"不传 = 一行都不执行"。
    """
    if diagnostics is None:
        return _noop_note

    def note(stage: str) -> None:
        diagnostics[stage] = int(diagnostics.get(stage, 0)) + 1

    return note


def _noop_note(stage: str) -> None:
    return None


def _evidence_digest(support: Sequence[DNTransitionEvidence]) -> str:
    """support 的**内容摘要**（全量，不采样）。

    只记条数会重新掉进"证据集合"那个坑（T72 已把它排除过一次，复核方明确提醒）——
    所以摘要必须覆盖每条证据的**内容**：`(time_index, action, before, after)`。
    实测开销（复核方）：support 16 条 × 148 维 = **0.693 ms**，占转移间隔 483ms 的 **0.14%**；
    窗口 64 条也只要 2.871 ms ⇒ 不必退化成廉价采样。

    **每轮只调用一次**（不是每维、不是每次提交），所以锁内累积可忽略。
    """
    digest = hashlib.sha256()
    for item in support:
        digest.update(f"{item.time_index}\x1f{item.action_cache_key()}\x1f".encode("utf-8"))
        for value in item.before:
            digest.update(f"{float(value)!r}\x1e".encode("utf-8"))
        digest.update(b"\x1d")
        for value in item.after:
            digest.update(f"{float(value)!r}\x1e".encode("utf-8"))
        digest.update(b"\x1c")
    return digest.hexdigest()


def _diagnostic_window_fields(
    evidence: Sequence[DNTransitionEvidence],
    support: Sequence[DNTransitionEvidence],
    holdout: Sequence[DNTransitionEvidence],
    health_evidence: Sequence[DNTransitionEvidence],
    graph: Any,
) -> dict[str, Any]:
    """Return the immutable identity of one hidden-pathway decision window.

    These fields are audit metadata only.  In particular, they are captured
    before candidate evaluation can mutate the graph and are never consulted
    by an acceptance gate.
    """
    def bounds(items: Sequence[DNTransitionEvidence]) -> tuple[int | None, int | None]:
        indexes = [int(item.time_index) for item in items]
        return (min(indexes), max(indexes)) if indexes else (None, None)

    evidence_first, evidence_last = bounds(evidence)
    support_first, support_last = bounds(support)
    holdout_first, holdout_last = bounds(holdout)
    health_first, health_last = bounds(health_evidence)
    return {
        "graph_snapshot_hash": graph.snapshot().snapshot_hash,
        "evidence_digest": _evidence_digest(evidence),
        "evidence_size": len(evidence),
        "evidence_time_first": evidence_first,
        "evidence_time_last": evidence_last,
        "support_digest": _evidence_digest(support),
        "support_size": len(support),
        "support_time_first": support_first,
        "support_time_last": support_last,
        "holdout_digest": _evidence_digest(holdout),
        "holdout_size": len(holdout),
        "holdout_time_first": holdout_first,
        "holdout_time_last": holdout_last,
        "health_evidence_digest": _evidence_digest(health_evidence),
        "health_evidence_size": len(health_evidence),
        "health_evidence_time_first": health_first,
        "health_evidence_time_last": health_last,
    }


def _distinct_value_count(column: Sequence[float]) -> int:
    """一个坐标在 support 上的**不同取值个数**（精确浮点相等，T73 判据用）。

    为什么不用容差：T73 那个坐标的两个值相差 `3.97e-5`，是**真实差异**不是噪声；
    加容差等于引入一个可调常数（与 T71「参数全部由证据给出、没有可调常数」相悖）。

    调用方必须传**该坐标自己的列**。标准化列也可用（`(v − μ)/σ` 在同一列上逐条
    单射 ⇒ 不同值个数逐位不变），但**不要去复用 `propose_hidden` 里那个名叫
    `column` 的局部变量**——它属于构造 `columns` 的循环，与目标坐标无关。
    """
    return len({float(value) for value in column})


# T73：隐藏读出坐标的**最小不同取值个数**。
#
# 由**纯几何**给出，不是调出来的：
#   * `m = 1`：坐标是常数 ⇒ 贡献不了任何随条目变化的东西（现由 `scale <= 0` 排除）；
#   * `m = 2`：**两点恒确定一条直线** ⇒ 相关系数的理论最大值恰好 `= 1.0`
#     ⇒ `|corr|` 判据在这里**没有任何信息**（它必然"完美拟合"）；
#   * `m = 3`：第一次**有可能不共线** ⇒ 判据开始有信息。
#
# T73 实测（`data/t73-hidden-diagnostics`，生产 support 16 条）：
#   * 被选中的坐标在 support 上只有 **2** 个值、`|corr| = 1.0000000000000007`；
#   * 该输出维上有 **8 个**坐标 `|corr|` 恰好 `= 1.0`，**全部 `m = 2`**；
#   * 真正有判别力的坐标（`m = 4`、`|corr| = 0.999984247908`）反而排在后面；
#   * 接受后对预测的实际摆动只有 **13.586**，而该维输出基是 **148839.29**
#     ⇒ 它**只是把偏置搬了个位置**，结构上依然表达不了逐条差异。
#
# 各 `m` 的候选实测分布（`|corr| >= 1-1e-12` 的比例）：
#   `m = 2` **5.9%**（62/1056）、`m = 3` **0%**、`m = 4` **0%**
#   ⇒ `m = 3` 已经**有判别力**，不必收紧到 4（取最小的失败闭合，
#     同时保留最多的提议多样性）。
MIN_HIDDEN_READOUT_DISTINCT_VALUES = 3


def _hidden_candidate_signature(candidate: Any) -> tuple:
    """隐藏候选的**可比签名**（T73 对账用）：只取判定相关的数值，不含对象身份。"""
    return (int(candidate.dimension), int(candidate.readout_coordinate),
            float(candidate.readout_weight), float(candidate.bias_weight),
            float(candidate.output_basis),
            float(candidate.support_error_before), float(candidate.support_error_after))


def _hidden_candidate_family(candidate: Any) -> str:
    """候选族标签（只用于**审计记录**，不参与任何判定或额度计算）。

    ``joint`` 仍是公平调度的唯一族标志（`_select_hidden_candidates` 只按它轮转）；
    本函数把"有界可学投影"在**记录里**如实标成第三族，避免审计时把它读成单坐标候选。
    """
    if getattr(candidate, "joint", False):
        return "joint"
    if getattr(candidate, "projection", False):
        return "projection"
    return "single"


def affine_weight_increment(residuals: Sequence[float],
                            activations: Sequence[float], *, digits: int = 6) -> float:
    """Joint intercept/slope least-squares fit; MAE gates still verify it.

    Constant activity has no identifiable slope: use the intercept alone.
    """
    if not residuals or len(residuals) != len(activations):
        raise DNGrowthError("residuals and activations must be nonempty and equally long")
    rs = [_finite(r, "residual") for r in residuals]
    xs = [_finite(a, "activation") for a in activations]
    rm, xm = _mean(rs), _mean(xs)
    centered = [x - xm for x in xs]
    variance = math.fsum(x * x for x in centered)
    if variance == 0.0:
        return 0.0
    covariance = math.fsum((r - rm) * x for r, x in zip(rs, centered))
    return round(covariance / variance, digits)


def weight_increment(
    residuals: Sequence[float], activations: Sequence[float], *, digits: int = 6
) -> float:
    """权重增量（写死的映射，不含任何环境知识、不含超参数）。

    .. code-block:: text

        Δw = mean_i( r_i · a_i ) / mean_i( a_i² )

    - ``r_i`` 是第 i 条 support 转移在该维的残差（``obs − pred``）；
    - ``a_i`` 是观察输入节点在第 i 条 support 转移上的激活（[0,1]）。
      **⚠️ T46/F0**：它必须是**投影后** DN 输入向量下的激活（生产前向的口径，
      实测量级 **0.145**），由 `dn_forward_input` 统一提供。此前调用方喂的是
      **原始观察值**，于是 ``a ≡ 1``。

    含义：把"每条经历的误差信号乘以它自己的输入激活"取平均，再按**输入自身的
    平方均值**归一化。归一化让权重自己长到一个稳定的尺度——残差在各条经历上
    一致时 ``w → mean(r·a)/mean(a²)``，此时 ``w·a`` 在 support 上**最小二乘地
    拟合残差均值**，即"错了就把这一整步挪过去"。残差为零时增量为零（此时不提议）。

    **F0 更正说明**：在 ``a ≡ 1`` 的错误口径下，本函数退化成 ``mean(r)``（与
    `basis_increment` 完全相同）⇒ ``Δw ≡ Δbasis`` ⇒ 叠加创世
    （``current_weight = 0``、``current_basis = 1.0``）恒等得到 ``w = basis − 1``。
    那**不是**本公式的设计意图，而是输入口径错误造成的代数副产品（见 T46）。

    这与"人一样，错了就往对的方向挪一点"一致：它不解析求最优值，而是让权重随
    经历累积生长；步长由**证据本身**（残差与激活）决定，没有任何外部超参数。
    """
    if len(residuals) != len(activations):
        raise DNGrowthError("residuals and activations must be equally long")
    if not residuals:
        raise DNGrowthError("residuals cannot be empty")
    denominator = sum(float(a) * float(a) for a in activations) / float(len(activations))
    if denominator <= 0.0:
        raise DNGrowthError(
            "observation input activation is identically zero on the support set; "
            "an edge from it could not change any prediction")
    numerator = sum(float(r) * float(a) for r, a in zip(residuals, activations)) \
        / float(len(residuals))
    return round(numerator / denominator, digits)


def basis_increment(
    residuals: Sequence[float], weight: float, *, digits: int = 6
) -> float:
    """预测基增量（写死的映射，不含任何环境知识、不含超参数）。

    .. code-block:: text

        Δbasis = mean_i( r_i )          （w_new ≠ 0 时）
        Δbasis = 0                       （w_new = 0 时）

    - 幅度由**残差均值**给出：预测基直接承载"预测的幅度"，它每次只长一个残差的
      量，于是预测一步步逼近真实观察，而不是一步跳到最优值；
    - 边还没有方向（``w_new = 0``）时幅度**不动**：先长出方向，再长幅度。这与
      "结构先立起来、再调幅度"的顺序一致，也避免在方向未定时把幅度推到错误方向。
    - ``weight`` 只用于判断"方向是否已立起来"，**不**参与幅度计算——否则幅度会随
      权重二次放大，一步就把预测推到与观察无关的量级（实测过，会被留出门拦下）。
    """
    if not residuals:
        raise DNGrowthError("residuals cannot be empty")
    value = _finite(weight, "weight")
    if value == 0.0:
        return 0.0
    return round(_mean([float(item) for item in residuals]), digits)


class DNErrorDrivenGrowth:
    growth_policy_version = "joint-affine-basis-fallback-v2"
    """误差驱动 + 留出判定 + 可回退的 DN 结构生长闭环。

    实例只持有：计算子图、有界证据窗口、已验证世代指针。**不持有任何权重**——
    权重只存在于图的边与输出节点基里。
    """

    def __init__(
        self,
        subgraph: ComputeSubgraph,
        *,
        health_policy: Any | None = None,
        action_domain: Sequence[str] = (),
        observation_dimensions: Sequence[str] | None = None,
        objective: ErrorObjective | None = None,
        paired_dimension_gate: bool = False,
        fairness_policy: CandidateFairnessPolicy | None | object = _UNSET,
        joint_policy: JointReadoutPolicy | None = None,
        joint_candidate_fairness_policy: JointCandidateFairnessPolicy | None = None,
        action_consequence_policy: ActionConsequencePolicy | None = None,
        action_coupled_priority_policy: ActionCoupledPriorityPolicy | None = None,
        projection_policy: ProjectionReadoutPolicy | None = None,
        projection_preview_priority_policy: (
            ProjectionPreviewPriorityPolicy | None) = None,
        gated_readout_policy: GatedReadoutPolicy | None = None,
        gated_attempt_priority_policy: (
            GatedAttemptPriorityPolicy | None) = None,
        acceptance_effect_policy: AcceptanceEffectPolicy | None = None,
        verdict_supervision: VerdictSupervisionPolicy | None = None,
        supervised_dimension_coverage: (
            SupervisedDimensionCoveragePolicy | None) = None,
        task_frame_binding: TaskFrameBindingPolicy | None = None,
        timeline: TimelinePolicy | None = None,
        object_identity: ObjectIdentityPolicy | None = None,
        eligibility_tag: EligibilityTagPolicy | None = None,
        eligibility_content_dimensions: Sequence[str] | None = None,
        teaching_modulator: TeachingModulatorPolicy | None = None,
        credit_target: CreditTargetPolicy | None = None,
        candidate_evidence_writer: Callable[[Mapping[str, Any]], None] | None = None,
        preview_clone_policy: str | None = PREVIEW_CLONE_OFF,
        growth_lock_scope: str = DEFAULT_GROWTH_LOCK_SCOPE,
        mutation_lock: Any | None = None,
    ) -> None:
        if not isinstance(subgraph, ComputeSubgraph):
            raise TypeError("subgraph must be a ComputeSubgraph")
        # §H2/S2：预览轻克隆（None = 关闭，逐位不变）。取值只有合同版本一个。
        if preview_clone_policy not in (None, PREVIEW_CLONE_POLICY):
            raise DNGrowthError(
                "preview_clone_policy must be None (off) or the declared contract "
                f"{PREVIEW_CLONE_POLICY!r}; got {preview_clone_policy!r}")
        self._preview_clone_policy = preview_clone_policy
        # §H2/S3：图锁作用域。`preview-outside-lock` 时**必须**给同一把图锁，
        # 否则"图变异"会没有任何互斥——配置冲突，失败闭合，绝不静默降级。
        if growth_lock_scope not in GROWTH_LOCK_SCOPES:
            raise DNGrowthError(
                f"growth_lock_scope must be one of {GROWTH_LOCK_SCOPES}; "
                f"got {growth_lock_scope!r}")
        if growth_lock_scope != DEFAULT_GROWTH_LOCK_SCOPE and mutation_lock is None:
            raise DNGrowthError(
                f"growth_lock_scope={growth_lock_scope!r} requires the same graph "
                "lock the readers use (mutation_lock); without it graph mutations "
                "would run with no mutual exclusion")
        self._growth_lock_scope = str(growth_lock_scope)
        self._mutation_lock = mutation_lock
        if action_consequence_policy is not None \
                and not isinstance(action_consequence_policy, ActionConsequencePolicy):
            raise TypeError(
                "action_consequence_policy must be an ActionConsequencePolicy or None")
        if projection_policy is not None and not isinstance(
                projection_policy, ProjectionReadoutPolicy):
            raise TypeError(
                "projection_policy must be a ProjectionReadoutPolicy or None")
        if projection_preview_priority_policy is not None and not isinstance(
                projection_preview_priority_policy,
                ProjectionPreviewPriorityPolicy):
            raise TypeError(
                "projection_preview_priority_policy must be a "
                "ProjectionPreviewPriorityPolicy or None")
        if projection_preview_priority_policy is not None \
                and projection_policy is None:
            # 没有投影候选族时这条声明**必然是空转**的（一行都不执行）：一条被
            # 静默丢掉的声明是"看起来打开了、其实没打开"，因此失败闭合。
            raise DNGrowthError(
                "projection_preview_priority_policy requires projection_policy: "
                "without the projection candidate family there is nothing for the "
                "declared preview/attempt priority to order")
        if acceptance_effect_policy is not None and not isinstance(
                acceptance_effect_policy, AcceptanceEffectPolicy):
            raise TypeError(
                "acceptance_effect_policy must be an AcceptanceEffectPolicy or None")
        if verdict_supervision is not None and not isinstance(
                verdict_supervision, VerdictSupervisionPolicy):
            raise TypeError(
                "verdict_supervision must be a VerdictSupervisionPolicy or None")
        if credit_target is not None and not isinstance(
                credit_target, CreditTargetPolicy):
            raise TypeError(
                "credit_target must be a CreditTargetPolicy or None")
        if supervised_dimension_coverage is not None and not isinstance(
                supervised_dimension_coverage, SupervisedDimensionCoveragePolicy):
            raise TypeError(
                "supervised_dimension_coverage must be a "
                "SupervisedDimensionCoveragePolicy or None")
        if supervised_dimension_coverage is not None and verdict_supervision is None:
            # §Q：被覆盖的维**只有一个来源**（同一份判定监督声明的目标维）。没有
            # 那份声明时本声明**必然是空转**的（一行都不执行）⇒ 失败闭合，绝不
            # 静默丢掉一份声明，也绝不让本策略自带第二份维名表。
            raise DNGrowthError(
                "supervised_dimension_coverage requires verdict_supervision: the "
                "covered dimensions are exactly the declared supervised target "
                "dimensions, and without that declaration the coverage declaration "
                "would order nothing")
        if gated_readout_policy is not None and not isinstance(
                gated_readout_policy, GatedReadoutPolicy):
            raise TypeError(
                "gated_readout_policy must be a GatedReadoutPolicy or None")
        if gated_attempt_priority_policy is not None and not isinstance(
                gated_attempt_priority_policy, GatedAttemptPriorityPolicy):
            raise TypeError(
                "gated_attempt_priority_policy must be a "
                "GatedAttemptPriorityPolicy or None")
        if gated_attempt_priority_policy is not None \
                and gated_readout_policy is None:
            # 没有门控候选族时这条声明**必然是空转**的（一行都不执行）：一条被
            # 静默丢掉的声明是"看起来打开了、其实没打开"，因此失败闭合（与 §L 的
            # `projection_preview_priority_policy requires projection_policy` 同一条
            # 纪律）。
            raise DNGrowthError(
                "gated_attempt_priority_policy requires gated_readout_policy: "
                "without the gated candidate family there is nothing for the "
                "declared attempt order to order")
        if acceptance_effect_policy is not None and not paired_dimension_gate:
            # 最小效应量**叠加在**配对判据之上（它检查的是 `dimension_paired_gain`）。
            # 没有配对判据时不要一个"看起来更严、其实作用在另一条判据上"的声明：
            # 配置冲突，失败闭合。
            raise DNGrowthError(
                "acceptance_effect_policy requires paired_dimension_gate: the minimum "
                "effect size is an additional condition on the paired dimension gain, "
                "which only exists when the paired gate is enabled")
        if action_coupled_priority_policy is not None and not isinstance(
                action_coupled_priority_policy, ActionCoupledPriorityPolicy):
            raise TypeError(
                "action_coupled_priority_policy must be an "
                "ActionCoupledPriorityPolicy or None")
        if fairness_policy is not _UNSET and fairness_policy is not None \
                and not isinstance(fairness_policy, CandidateFairnessPolicy):
            raise TypeError("fairness_policy must be a CandidateFairnessPolicy or None")
        if joint_policy is not None and not isinstance(joint_policy, JointReadoutPolicy):
            raise TypeError("joint_policy must be a JointReadoutPolicy or None")
        if joint_candidate_fairness_policy is not None and not isinstance(
                joint_candidate_fairness_policy, JointCandidateFairnessPolicy):
            raise TypeError(
                "joint_candidate_fairness_policy must be a "
                "JointCandidateFairnessPolicy or None")
        if joint_candidate_fairness_policy is not None and joint_policy is None:
            # 公平调度只在有联合候选可调度时才有意义；没有联合策略却开联合调度
            # 是配置冲突，失败闭合而不是静默忽略。
            raise DNGrowthError(
                "joint_candidate_fairness_policy requires joint_policy: there is no "
                "joint candidate family to schedule fairly without it")
        if action_consequence_policy is not None and action_consequence_policy.require_joint_candidate \
                and joint_policy is None:
            # 要求"显式联合候选"的动作后果模式，没有联合候选族就永远无法满足；
            # 这是配置冲突，失败闭合而不是静默降级成 observation-only。
            raise DNGrowthError(
                "action_consequence_policy.require_joint_candidate requires an "
                "explicit joint_policy: without it no action-conditioned candidate "
                "can ever be proposed, so the mode could never accept")
        if action_consequence_policy is not None \
                and action_consequence_policy.require_joint_candidate:
            # 构造器失败闭合（2026-09-13, v2）：显式动作后果模式依赖的四个能力必须
            # 已经就位，缺一即拒绝构造——绝不静默配置出一个"看起来在验收参数后果、
            # 其实永远拿不到联合候选或读数口径不符"的实验。
            if joint_candidate_fairness_policy is None:
                raise DNGrowthError(
                    "action_consequence_policy.require_joint_candidate requires an "
                    "explicit joint candidate fairness policy: joint candidates are "
                    "only attempted in the slot that fairness policy reserves, so "
                    "without it the mode could never evaluate a joint candidate")
            if getattr(subgraph.shape, "output_readout", None) != READOUT_AFFINE:
                raise DNGrowthError(
                    "action_consequence_policy.require_joint_candidate requires an "
                    "affine output readout: the paired effect difference is only "
                    "defined without the output clamp, and a clamped-basis readout "
                    "would silently change what the gate measures")
            if getattr(subgraph.shape, "action_encoding", None) \
                    != ACTION_ENCODING_DECLARED_SCHEMA:
                raise DNGrowthError(
                    "action_consequence_policy.require_joint_candidate requires the "
                    "declared parameter action encoding "
                    f"({ACTION_ENCODING_DECLARED_SCHEMA!r}): a bare content-hash "
                    "action token carries no parameter identity to condition on")
        if joint_policy is not None:
            resolved_fairness = (
                default_candidate_fairness_policy() if fairness_policy is _UNSET
                else fairness_policy)
            if resolved_fairness is None:
                # 联合候选只在公平性策略真正为隐藏通路预留了接受槽的那一轮尝试；
                # 没有公平性策略就没有预留槽，联合会永远拿不到机会。显式启用联合
                # 却不开公平性是配置冲突，失败闭合而不是静默地永不触发。
                raise DNGrowthError(
                    "joint_policy requires an explicit candidate fairness policy: "
                    "joint candidates are only attempted in a reserved hidden "
                    "slot, which only the fairness policy can grant")
        self._subgraph = subgraph
        # 结构健康轴（F2）。``None`` = 该轴**不参与判�?*，既有判定语义逐位不变
        # （机制测试与历史对照因此仍然可比）。生产显式传�?`HealthPolicy()`。
        # 于是"接受一个候�?在部署侧多一道结构健康条件。
        #
        # ``action_domain`` 必须�?*知道动作域的那一�?*声明（生产是
        # `core_bridge.action_domain`）：健康轴要�?固定动作 / 动作�?做条件化扫描。
        # 顺序即契约。生长模块自己不猜动作、也不从证据里反推动作域——那会把
        # "证据里恰好出现过哪些动作"当成"动作域是什�?。
        self._health_policy = health_policy
        self._action_domain = tuple(str(token) for token in action_domain)
        # 观察维序（本轮：声明式观察编码）。缺省 = 内置视觉维序，既有判定/记录
        # 逐位不变。声明了另一条观察通道的身体（例如文字）传入**它自己声明的**
        # 维序，`dn_forward_input` 才可能按同一条投影构造 DN 输入——绝不拿另一条
        # 通道的维度名去命名这一条通道的观察（那正是 T32 修掉的错位缺陷）。
        canonical_dims = (tuple(DN_INPUT_DIMENSIONS) if observation_dimensions is None
                          else tuple(str(name) for name in observation_dimensions))
        if not canonical_dims or any(not name.strip() for name in canonical_dims):
            raise DNGrowthError("observation dimension names must be non-empty")
        if len(set(canonical_dims)) != len(canonical_dims):
            raise DNGrowthError("observation dimension names must be unique")
        self._observation_dimensions = canonical_dims
        # 候选预测捕获的宽度上界跟随**声明的**观察宽度（见
        # `candidate_evidence_width_bound`）。视觉通道（148）下与修复前逐位相同。
        self._evidence_width_bound = candidate_evidence_width_bound(len(canonical_dims))
        self._health_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._health_evidence_override: tuple[DNTransitionEvidence, ...] | None = None
        # 目标聚合口径（F3）。``None`` �?修复前的**原始单位逐维求和**，判定逐位不变。
        # 换成"逐维信息�?（`growth_objective.OBJECTIVE_VERSION_INFO_GATE`）时。
        # 掩码必须由调用方�?*一轮生长开始时**�?support 钉住（见 `pin_objective`），
        # 否则同一轮的 error_before / error_after 可能落在两个不同掩码上，
        # "改善�?就成了口径变化的产物。
        self._objective: ErrorObjective = objective or RAW_UNIT_SUM
        # 逐维配对判据（T60）。默认**关**：既有的四道路径（残差修正 / 隐藏通路 /
        # 回退 / 预检）判定与历史记录**逐位不变**，8 条护栏测试继续可比。
        #
        # 为什么需要它（人是怎么学的）：人调准了一样东西之后，保留它的条件是
        # "**我刚修的那样东西确实变好了** + 别的地方没明显变坏"；他**不会**要求
        # "我全身 148 项指标的总账必须显著变好"。而修复前的判据把"显著变好"作用在
        # **148 维的总账**上：一个维的改善（量级 5）在总账里只有 5/85 ≈ 0.06，
        # 而总账的逐行抖动通常 0.1~0.5 ⇒ 中维与小维的修正**永远学不进去**
        # （实测：200 步 77~84 次判定只通过 6 次）。
        self._paired_dimension_gate = bool(paired_dimension_gate)
        self._evidence: list[DNTransitionEvidence] = []
        self._verified: list[DNVerifiedGeneration] = []
        self._generation = 0
        # 被留出门拒绝过的候选签�?�?拒绝时的证据条数。同一签名在同一批证据上
        # 重试只会重复同一个拒绝（浪费一次有界的生长机会），因此先记住它；等
        # 证据窗口明显变化（新增超过半�?support）后再允许重试。
        # Monotonic evidence clock.  Window length is bounded, so len(_evidence)
        # cannot be used as a timestamp once the window starts dropping items.
        self._evidence_serial = 0
        self._rejected: dict[tuple[Any, ...], int] = {}
        self._health_rejected: set[tuple[Any, ...]] = set()
        # T73 只会读诊断：默认 **None**（⇒ `propose_hidden` 收到 `diagnostics=None`，
        # 逐位等同改动前）。打开后，每次隐藏通路调用会额外做一次**同一时刻、同一批
        # evidence** 的 direct 调用，把两份指纹一起记下来 —— 时间变量被消掉，
        # "指纹不同"就只能归因于调用路径本身（复核方 2026-09-10 的对账设计）。
        # **同时记轮级控制流**（`cycles_*`）：因为 `accepted >= limit` 的提前返回在
        # `propose_hidden` **外面**，不记的话"这一轮根本没调用"与"调用了但返回空"
        # 在报告里长得一模一样（复核方指出的盲区）。
        # **不写事件、不写账本**：报告由调用方自行落独立文件。
        self._hidden_diagnostics: dict[str, Any] | None = None
        # 本轮 `grow()` 的显式跳过原因（只读；供生产把"缺证据、没有候选被判定"
        # 如实落账为 `no_evidence`）。`None` = 本轮真的进入了候选判定。
        self._last_cycle_skip: str | None = None
        # 后台生长线程（生产用；默认不启动，机制语义与同步调用完全一致）。
        self._worker: threading.Thread | None = None
        self._worker_lock: Any | None = None
        self._worker_wakeup = threading.Event()
        self._worker_stop = threading.Event()
        self._worker_state = threading.Lock()
        self._worker_queue = 0
        self._worker_busy = False
        self._worker_error_list: list[str] = []
        self._cycle_runner: Callable[[], None] = self._default_cycle_runner
        # 前向缓存�?*逐维**结构版本 �?预测）：只有被改写的那一维会失效。
        self._structure_epoch = 0
        self._dimension_epoch: dict[int, int] = {}
        self._prediction_cache: dict[
            tuple[str, str], tuple[tuple[float, ...] | None, tuple[int, ...]]] = {}
        # **上一世代**的前向缓存（T18/T19 性能）：退化预检每一条真实转移都要在
        # "该世代提交前的图"上再前向一遍。那个图与证据都�?*不可�?*的，因此
        # ``(快照摘要, 证据 id, 动作) �?预测`` 可以复用；图的实例也按快照摘要缓存，
        # 避免每次都从快照重建（实�?39 ms/次）。这是纯缓存：同一份图 + 同一条证。
        # 得到逐位相同的预测，判定语义不变。
        self._snapshot_graph_cache: dict[str, DigitalNeuronGraph] = {}
        self._snapshot_prediction_cache: dict[
            tuple[str, str, str], tuple[float, ...] | None] = {}
        # 回退冷静期：回退发生后记录当时的证据条数，之后要等新。
        # `ROLLBACK_COOLDOWN_EVIDENCE` 条证据才允许再次提议，避免同一批经。
        # 反复"接受 �?回退 �?又接�?�?又回退"的抖动。
        self._rollback_at: int | None = None
        # 通用候选公平性（C1）。构造时显式给定；缺省读进程内默认（生产默认 None）。
        # ``_hidden_starved_cycles`` 只统计"隐藏通路因额度被跳过"的轮数，用于触发
        # 有界预留；它随 control_state 持久化，因此恢复后调度一致。
        self._fairness_policy: CandidateFairnessPolicy | None = (
            default_candidate_fairness_policy()
            if fairness_policy is _UNSET else fairness_policy)
        self._hidden_starved_cycles = 0
        # 已产生过多少条生长决定（含拒绝）。用于"公平性只能在生长开始前启用"。
        self._decisions_made = 0
        # 多坐标联合读出（v1）：显式配置项，无全局上下文。默认 None ⇒ 旧行为。
        # 策略整体进 control_state 并做恢复校验；`_joint_report` 是**只读诊断**
        # （不写事件/账本），记录尝试、拒绝原因、selected coordinates、condition。
        self._joint_policy: JointReadoutPolicy | None = joint_policy
        # 联合候选公平调度（v1）：显式配置项，默认 None ⇒ 逐位等同修复前的选择顺序
        # （联合候选只有在统一排序键下胜出才会被返回）。启用后 `grow()` 在每个"隐藏
        # 通路真正获得机会"的轮次推进 `_joint_turn_index`（同一轮 live/direct 双调用
        # 读到同一个值，指纹对账不受影响），选择端据此在**同一预算内**轮转。
        self._joint_candidate_fairness_policy: JointCandidateFairnessPolicy | None = (
            joint_candidate_fairness_policy)
        # 动作后果验收策略（2026-09-13）：显式配置项，默认 None ⇒ 逐位等同修复前。
        # **动作后果模式** = 该策略非 None 且 shape 为声明参数编码且 joint_policy 非 None。
        self._action_consequence_policy: ActionConsequencePolicy | None = (
            action_consequence_policy)
        # 动作耦合读出优先（本轮）：显式配置项，默认 None ⇒ 隐藏通路的排序键与
        # 候选载荷**逐位等同修复前**。启用后只在**同一预览/接受预算内**重排候选
        # 的尝试顺序（判据见 `ACTION_COUPLED_PRIORITY_VERSION` 的说明），并把
        # support-only 证据（观察/动作两侧的最强相关性与其差值）写进候选载荷。
        self._action_coupled_priority_policy: ActionCoupledPriorityPolicy | None = (
            action_coupled_priority_policy)
        # 有界可学投影读出（D1/R2）：显式配置项，默认 None ⇒ 一行都不执行 ⇒
        # 候选族/排序/记录**逐位等同修复前**。启用后新增一族候选，共用同一预算与门。
        self._projection_policy: ProjectionReadoutPolicy | None = projection_policy
        # 投影候选的轮级只读报告（有界，最近 32 轮；不写事件、不写账本）。
        self._projection_report: list[dict[str, Any]] = []
        # §L：投影候选的预览/尝试优先级（默认 None ⇒ 前缀为空元组 ⇒ 排序与预览顺序
        # **逐位等同修复前**）。优先维按**本条通道自己声明的**观察维序解析；解析不
        # 出来即拒绝构造（失败闭合），绝不猜维名/下标。
        self._projection_preview_priority_policy: (
            ProjectionPreviewPriorityPolicy | None) = (
            projection_preview_priority_policy)
        self._preview_priority_dims: tuple[int, ...] = (
            () if projection_preview_priority_policy is None
            else projection_preview_priority_policy.resolve(
                canonical_dims, int(subgraph.shape.output_dim)))
        # 本轮投影族的轮级记录（`grow()` 把"进了判定 / 被接受 / 被门拒绝"记回同一轮）。
        # 它只是**同一个 dict 对象**的引用（报告本身仍有界，最近 32 轮），不新增账本。
        self._projection_current_round: dict[str, Any] | None = None
        # M3（R2）：门控分层读出。默认 None ⇒ 一行都不执行（既有候选族、排序与预算
        # 逐位不变）。声明的上下文维名在这里**一次性**解析成 fed 坐标下标；解析不出来
        # 一律拒绝构造（失败闭合，绝不猜维名/下标）。
        self._gated_readout_policy: GatedReadoutPolicy | None = gated_readout_policy
        self._gated_context_coordinate: int | None = (
            None if gated_readout_policy is None
            else gated_readout_policy.resolve(canonical_dims,
                                              int(subgraph.shape.input_dim)))
        # 门控候选的轮级只读报告（有界，最近 32 轮；不写事件、不写账本）。
        self._gated_report: list[dict[str, Any]] = []
        self._gated_current_round: dict[str, Any] | None = None
        # R2e：门控候选的**尝试顺序**（默认 None ⇒ 前缀为空元组 ⇒ 排序与选择**逐位
        # 等同修复前**）。它只决定"同一批候选里谁先被试"，与 §L 共用同一份实现
        # （`_preview_priority_prefix`）。
        self._gated_attempt_priority_policy: (
            GatedAttemptPriorityPolicy | None) = gated_attempt_priority_policy
        # 最小效应量（D1/R3）：显式配置项，默认 None ⇒ 判据与历史记录逐位不变。
        self._acceptance_effect_policy: AcceptanceEffectPolicy | None = (
            acceptance_effect_policy)
        # K1（§K）：判定监督（默认 None ⇒ 目标仍是"下一帧该维的观察值"，逐位不变）。
        # 目标维按**声明的观察维名**解析成输出维下标（同一条分桶规则）；解析不出来
        # 一律失败闭合。策略整体进 control_state，恢复时逐字对账。
        self._verdict_supervision: VerdictSupervisionPolicy | None = (
            verdict_supervision)
        self._verdict_targets: dict[int, str] = (
            {} if verdict_supervision is None
            else verdict_supervision.resolve(
                canonical_dims, int(subgraph.shape.output_dim)))
        # 本轮监督是否**真的**在用（由 `_pin_verdict_supervision` 在每轮开始时按
        # "整窗都带已声明判定"钉住）；`None` = 尚未钉住。
        self._verdict_supervision_active: bool | None = None
        self._verdict_supervision_reason: str | None = None
        # §Q：被监督维覆盖（默认 None ⇒ 扫描顺序 = range(width)、排序键前缀为空元组
        # ⇒ 逐位不变）。**维名表只有一个来源**：这里直接读上面那份判定监督解析出来的
        # 输出维（`_verdict_targets` 的键，按声明顺序），本策略自己不带维名表。
        self._supervised_dimension_coverage: (
            SupervisedDimensionCoveragePolicy | None) = (
            supervised_dimension_coverage)
        self._supervised_dimensions: tuple[int, ...] = (
            () if supervised_dimension_coverage is None
            else tuple(int(index) for index in self._verdict_targets))
        self._supervised_dimension_set: frozenset[int] = frozenset(
            self._supervised_dimensions)
        # §V：任务目标的**输入帧对齐**（默认 None ⇒ 证据构造与配对逐位不变）。
        if task_frame_binding is not None and not isinstance(
                task_frame_binding, TaskFrameBindingPolicy):
            raise DNGrowthError(
                "task_frame_binding must be a TaskFrameBindingPolicy or None")
        self._task_frame_binding: TaskFrameBindingPolicy | None = (
            task_frame_binding)
        self._task_frame_report: list[dict[str, Any]] = []
        # §AD：时间线存储（默认 None ⇒ 判定仍取证据自己的字段、回读 API 不启用，
        # 逐位不变）。声明时**判定只走时间线**（`_supervised_target` 的唯一替换点），
        # 帧里的判定维降级为只读事实。
        if timeline is not None and not isinstance(timeline, TimelinePolicy):
            raise DNGrowthError(
                "timeline must be a TimelinePolicy or None")
        self._timeline: TimelinePolicy | None = timeline
        # 逐轮只读落账（有界，最近 32 轮；只在声明时创建记录）。
        self._timeline_alignment_report: list[dict[str, Any]] = []
        self._timeline_verdict_readbacks: int = 0
        self._timeline_refusals: dict[str, int] = {}
        # §AE：对象身份 + 范围声明（默认 None ⇒ 令牌不出现、逐轮落账不启用，逐位不变）。
        # 它是**声明**：令牌的来源与范围由声明给出；令牌本身由运行时按唯一实现算出后
        # 逐字带在证据上，这里只做**只读**的逐轮落账（三条判据的在线版本）。
        if object_identity is not None and not isinstance(
                object_identity, ObjectIdentityPolicy):
            raise DNGrowthError(
                "object_identity must be an ObjectIdentityPolicy or None")
        self._object_identity: ObjectIdentityPolicy | None = object_identity
        # 逐轮只读落账（有界）：身份冲突（同一道题两个令牌）/ 令牌撞车（两道题同一个
        # 令牌）/ 漂移（同一个令牌两次出现但块取值不同）/ 读不出可核事实的条数。
        self._object_identity_report_rows: list[dict[str, Any]] = []
        self._object_identity_digest_tokens: dict[str, str] = {}
        self._object_identity_conflicts: int = 0
        self._object_identity_collisions: int = 0
        # §AF：资格痕迹（默认 None ⇒ 一个 tag 都不算、一个候选都不改，逐位不变）。
        # 它是**派生物**：tag 不进证据池、不参与任何门/判据/权重/预算，只在**生长线程**
        # 里算（`grow()` / `propose` 一侧），并落一份**有界**的只读逐轮账。
        if eligibility_tag is not None and not isinstance(
                eligibility_tag, EligibilityTagPolicy):
            raise DNGrowthError(
                "eligibility_tag must be an EligibilityTagPolicy or None")
        self._eligibility_tag: EligibilityTagPolicy | None = eligibility_tag
        # 声明的任务内容维名（**唯一来源** = 运行自己声明的编码合同；本模块不认识任何
        # 模态/维名/语义）。未声明时是 None ⇒ tag = ∅ + 稳定原因码（失败闭合）。
        self._eligibility_content_dimensions: tuple[str, ...] = (
            () if eligibility_content_dimensions is None
            else tuple(str(name) for name in eligibility_content_dimensions))
        # 坐标集是**声明**的纯函数（一次算好；算不出来 = 失败闭合，不猜）。
        self._eligibility_causal: tuple[int, ...] | None = None
        self._eligibility_causal_source: str = (
            ELIGIBILITY_TAG_CONTENT_SOURCES[0]
            if self._eligibility_content_dimensions
            else "no-declared-task-content-block")
        # 窗口最旧那条的**前一条**（只留一条；只被 tag 路径读，别的路径一个字不看）。
        # 没有它，窗口最旧那一条就"没有上一个决策帧" ⇒ 如实记原因码，绝不顶替。
        self._eligibility_predecessor: DNTransitionEvidence | None = None
        # 逐轮只读账（有界，最近 32 轮；只在声明时创建记录）+ 支持集上的并集缓存。
        self._eligibility_rounds: list[dict[str, Any]] = []
        self._eligibility_support_cache: tuple[Any, dict[str, Any]] | None = None
        # §AG：E2 教学通道（默认 None ⇒ 一个 gate 都不算、一个候选都不改，逐位不变）。
        # 它是**声明**：门 = 环境验证器自己的三值判定按**已声明的映射**给出的二值门；
        # 判定**不进**任何目标/设计矩阵/权重（声明 E2 时判定监督必然不在场）。
        if teaching_modulator is not None and not isinstance(
                teaching_modulator, TeachingModulatorPolicy):
            raise DNGrowthError(
                "teaching_modulator must be a TeachingModulatorPolicy or None")
        if teaching_modulator is not None and verdict_supervision is not None:
            # 失败闭合（§Z §6.3）：同一份判定**不能既当门又当目标**。两者同开时
            # 判定的数值形式（1.0/0.0）会同时进目标口径与门控口径，"这一次经历要不要
            # 写"与"这一维该学什么"就绑在同一份信号上——那正是 E2 要避免的形态。
            raise DNGrowthError(
                "teaching_modulator and verdict_supervision cannot both be declared: "
                "the same verdict would be both a GATE (E2) and a TARGET (K1), which "
                "is exactly the coupling this organ exists to break; declare the gate "
                "and leave the verdict out of every target")
        if teaching_modulator is not None and eligibility_tag is None:
            # 写规则 = "c ∈ tag(t) ∧ gate(t) = open"：没有 tag 声明时"在哪写"那一半
            # 没有已声明的答案 ⇒ 这条声明必然是空转的，入口失败闭合。
            raise DNGrowthError(
                "teaching_modulator requires eligibility_tag: the declared write rule "
                "is 'c in tag(t) AND gate(t) = open', and without the declared tag "
                "there is no answer to 'where may this be written'")
        self._teaching_modulator: TeachingModulatorPolicy | None = teaching_modulator
        # 逐轮只读账（有界，最近 32 轮；只在声明时创建记录）+ 行集掩码缓存。
        self._modulator_rounds: list[dict[str, Any]] = []
        self._modulator_cache: tuple[Any, dict[str, Any]] | None = None
        # §AI：**信用目标**（默认 None ⇒ 目标口径与维序逐位不变）。它是**声明**：
        # 目标维 = 她自己产出的符号维（自观察通道），目标值 = 她那次产出的**已声明
        # 取值**（从她自己的观察帧读，不引任何外部量），门 = E2 的 gate，列 = E1 的 tag。
        if credit_target is not None and teaching_modulator is None:
            # 门**只有一个来源**（E2 的 `gate_for`）。没有 E2 时这条声明没有门
            # ⇒ 目标会在**每一条**经历上被替换（"什么时候写"这一半没有已声明的
            # 答案）⇒ 必然是空转/失控的声明，失败闭合，绝不静默丢掉它。
            raise DNGrowthError(
                "credit_target requires teaching_modulator: the declared target is "
                "replaced only on gate = open, and the gate has exactly one declared "
                "source (E2); without that declaration there is no answer to 'when is "
                "this production credited' (a silently inert declaration is refused)")
        if credit_target is not None and verdict_supervision is not None:
            # 语义冲突**显式拒绝**（虽然 E2 与判定监督本就互斥 ⇒ 三者不可能同时在场）：
            # 同一份判定不能既当门又当目标，而信用目标的门就是那份判定。
            raise DNGrowthError(
                "credit_target cannot be combined with verdict_supervision: the credit "
                "target's gate is E2's gate, and the same verdict cannot be both a "
                "GATE (E2) and a TARGET (K1); refusing to start")
        self._credit_target: CreditTargetPolicy | None = credit_target
        # 目标维（按**本条通道自己声明的**观察维序解析；解析不出来即拒绝构造）。
        # 未声明时是 None ⇒ 下面所有路径都不进入（逐位不变）。
        self._credit_dimension: int | None = (
            None if credit_target is None
            else credit_target.resolve(canonical_dims, int(subgraph.shape.output_dim)))
        # 逐轮只读账（有界，最近 32 轮；只在声明时创建记录）。
        self._credit_rounds: list[dict[str, Any]] = []
        self._credit_current_round: dict[str, Any] | None = None
        # 逐轮只读报告（有界，最近 32 轮；只在声明时创建记录）。
        self._supervised_report: list[dict[str, Any]] = []
        self._supervised_current_round: dict[str, Any] | None = None
        self._joint_turn_index = 0
        # 本轮证据窗口契约（只读审计字段；由 grow() 在开始时钉住，随每条决定落账）。
        self._active_window_contract: dict[str, Any] | None = None
        # Candidate evidence is assembled from one evaluation context and is never
        # used by a gate.  It is intentionally transient; only its JSON projection
        # is carried by the decision record.
        self._candidate_evidence_context: dict[str, Any] | None = None
        self._raw_prediction_sink: list[list[float]] | None = None
        # 候选捕获**归属发起它的线程**：`_breathe()` 在逐条证据之间显式释放图谱锁
        # （T18/T19 的观察节奏要求），退化预检线程（`ProductionRuntime._dn_precheck_loop`
        # → `degraded()` → `_paired_degradation()`）会在这些窗口里用同一个对象跑
        # `errors()` / `errors_on_graph()`。没有归属判断时，预检的预测会被追加进
        # 候选的捕获列表，`len(rows) != len(evidence)` 使候选被误判为
        # `holdout-not-measurable: candidate measurement did not capture every forward`
        # （实测负载下 21 次跨线程追加 ⇒ 6 条假拒绝记录），甚至可能把别人的预测混进
        # 候选证据行。归属判断只排除**不属于这次测量**的追加，判定门槛一字未改。
        self._raw_prediction_sink_owner: int | None = None
        self._candidate_evidence_writer = candidate_evidence_writer
        self._joint_report: list[dict[str, Any]] = []
        self._joint_holdout_records: list[dict[str, Any]] = []
        # 只读的候选选择审计（被跳过/尝试/预算守恒），有界。
        self._joint_selection_records: list[dict[str, Any]] = []

    @property
    def fairness_policy(self) -> CandidateFairnessPolicy | None:
        """当前生效的候选公平性策略（``None`` = 修复前的调度，逐位不变）。"""
        return self._fairness_policy

    @property
    def joint_policy(self) -> JointReadoutPolicy | None:
        """当前生效的多坐标联合读出策略（``None`` = 不提出联合候选）。"""
        return self._joint_policy

    @property
    def joint_candidate_fairness_policy(self) -> JointCandidateFairnessPolicy | None:
        """当前生效的联合候选公平调度（``None`` = 修复前的选择顺序）。"""
        return self._joint_candidate_fairness_policy

    @property
    def gated_readout_policy(self) -> GatedReadoutPolicy | None:
        """当前生效的门控分层读出策略（``None`` = 不提出门控候选，逐位不变）。"""
        return self._gated_readout_policy

    @property
    def gated_attempt_priority_policy(self) -> GatedAttemptPriorityPolicy | None:
        """R2e：当前生效的门控候选尝试优先级（``None`` = 修复前的排序，逐位不变）。"""
        return self._gated_attempt_priority_policy

    @property
    def supervised_dimension_coverage(self) -> SupervisedDimensionCoveragePolicy | None:
        """§Q：当前生效的被监督维覆盖声明（``None`` = 关闭，扫描顺序逐位不变）。"""
        return self._supervised_dimension_coverage

    @property
    def supervised_dimensions(self) -> tuple[int, ...]:
        """**解析出来的**被监督维（输出维下标，按声明顺序）；未声明时为空元组。"""
        return self._supervised_dimensions

    @property
    def task_frame_binding(self) -> TaskFrameBindingPolicy | None:
        """§V：当前生效的帧对齐声明（``None`` = 关闭，证据构造逐位不变）。"""
        return self._task_frame_binding

    def task_frame_report(self) -> dict[str, Any] | None:
        """§V：**逐条落账**的"这一条用的输入帧是谁" + 配对自检汇总（只读）。

        未声明帧对齐时返回 ``None``（报告里连键都不出现 ⇒ 旧载荷逐位不变）。声明时
        给出**当前证据窗口**里每一条的帧身份与两个自检，外加两个比率 —— 它们是 §T
        那两个比率（语句匹配率、逐行算术一致率）的**在线可读**版本。这两个比率
        **不参与任何判定**，也**不喂给任何学习路径**：它们是"配对到底对不对"的
        可复算读数。
        """
        if self._task_frame_binding is None:
            return None
        items = tuple(self._evidence)
        rows: list[dict[str, Any]] = []
        checks: list[tuple[bool | None, bool | None]] = []
        sources: dict[str, int] = {}
        unresolved = 0
        for item in items:
            frame_id = item.task_frame_id or None
            if frame_id is None:
                unresolved += 1
            sources[item.task_frame_source or "unresolved"] = (
                sources.get(item.task_frame_source or "unresolved", 0) + 1)
            checks.append((item.task_frame_statement_match,
                           item.task_frame_answer_match))
            rows.append({
                "evidence_ref": item.evidence_ref,
                "time_index": int(item.time_index),
                "action": item.action,
                "task_frame_id": frame_id,
                "task_frame_source": item.task_frame_source or None,
                "statement_match": item.task_frame_statement_match,
                "answer_match": item.task_frame_answer_match,
            })
        report = dict(self._task_frame_binding.to_dict())
        report["evidence_count"] = len(items)
        report["unresolved_items"] = unresolved
        report["source_histogram"] = dict(sorted(sources.items()))
        report["pairing"] = task_frame_pairing_rates(checks)
        report["items"] = rows
        return report

    def _supervised_dimension_scan_order(self, width: int) -> tuple[int, ...]:
        """§Q/§AI 候选维**扫描顺序**：声明的维占优先前缀，其余维升序。

        未声明维覆盖**也**未声明信用目标时**逐字返回** ``tuple(range(width))`` ⇒ 每一族
        "逐维扫描"的顺序、候选构造顺序与记录**逐位等同开工前**。声明后它只是把声明的
        那些维前置（确定性：声明顺序 + 其余升序），不改任何预算/门/判据。

        §AI：信用目标声明的**产出维**同样占优先前缀（**同一份实现**，不另造一套）——
        §Q 已实测"选哪一维由误差大小决定"（判定目标维在约 190 条事件里只被碰过 4 次），
        因此一条只换目标值、不管维序的声明**结构上必然空转**；这里只把产出维排到
        同一批候选的**最前**，被排到前面的候选仍要自己通过全部门。
        """
        credit_prefix = tuple(
            index for index in self._credit_dimension_scan_prefix() if 0 <= index < width)
        if self._supervised_dimension_coverage is None:
            if not credit_prefix:
                return tuple(range(width))
            chosen_credit = frozenset(credit_prefix)
            return credit_prefix + tuple(index for index in range(width)
                                        if index not in chosen_credit)
        prefix = credit_prefix + tuple(
            index for index in self._supervised_dimensions if 0 <= index < width)
        chosen = self._supervised_dimension_set | frozenset(credit_prefix)
        return prefix + tuple(index for index in range(width)
                              if index not in chosen)

    def _supervised_dimension_tier(self, candidate: Any) -> int:
        """§Q 候选的**维覆盖 tier**（只在声明了本策略时被调用）。

        ``0`` = 候选自己的**输出维**是声明的被监督维；``1`` = 其余。它只按候选
        自带的维号分档，不读数据、不做任何猜测。未声明时**不被调用**（调用点先看
        策略是否为 ``None``），因此默认路径上连一次比较都不发生。
        """
        dimension = getattr(candidate, "dimension", None)
        if dimension is None:
            return 1
        return 0 if int(dimension) in self._supervised_dimension_set else 1

    def _begin_supervised_dimension_round(self) -> dict[str, Any] | None:
        """§Q 逐轮落账：开一轮记录（未声明维覆盖时返回 ``None``，一行都不执行）。

        有界（最近 32 轮）、只读（不写事件、不写账本、不碰图），并且**只在声明时**
        才被创建 ⇒ 未声明时记录形状与开工前逐位相同。
        """
        if self._supervised_dimension_coverage is None:
            return None
        names = tuple(name for name, _token in
                      (self._verdict_supervision.targets
                       if self._verdict_supervision is not None else ()))
        record: dict[str, Any] = {
            "round": len(self._supervised_report) + 1,
            "policy": self._supervised_dimension_coverage.to_dict(),
            "supervised_dimension_names": list(names),
            "supervised_dimensions": [int(index)
                                      for index in self._supervised_dimensions],
            "scan_prefix": [int(index) for index in self._supervised_dimensions],
            "visited_dimensions": [],
            "visited_dimension_count": 0,
            "visited_trace_bound": SUPERVISED_DIMENSION_VISITED_TRACE,
            "visited_truncated": False,
            "proposed_dimensions": [],
            "selected_dimensions": [],
            "visited_by_family": {},
            "supervised_outcomes": {
                str(int(index)): {
                    "families": [],
                    "attempted": False,
                    "proposed": False,
                    "selected": False,
                    "code": "not-visited",
                }
                for index in self._supervised_dimensions},
            "events_on_supervised_dimensions": 0,
            "event_dimensions": [],
        }
        self._supervised_report.append(record)
        if len(self._supervised_report) > 32:
            del self._supervised_report[:len(self._supervised_report) - 32]
        return record

    def _note_supervised_dimension_visit(self, dimension: int, family: str) -> None:
        """记一次"这一维的构造被真的尝试过"（未声明维覆盖时一行都不执行）。"""
        # §AI：同一份调用点也喂**信用目标**的逐轮账（只在声明了信用目标、且这一维
        # 就是声明的产出维时才写；未声明时下面这一行不执行 ⇒ 逐位不变）。
        if self._credit_dimension is not None \
                and int(dimension) == int(self._credit_dimension):
            self._note_credit_dimension_visit()
        record = self._supervised_current_round
        if record is None:
            return
        record["visited_dimension_count"] = int(
            record["visited_dimension_count"]) + 1
        if len(record["visited_dimensions"]) < SUPERVISED_DIMENSION_VISITED_TRACE:
            record["visited_dimensions"].append(int(dimension))
        else:
            record["visited_truncated"] = True
        per_family = record["visited_by_family"].setdefault(
            str(family), {"dimensions": [], "count": 0})
        per_family["count"] = int(per_family["count"]) + 1
        if len(per_family["dimensions"]) < SUPERVISED_DIMENSION_VISITED_TRACE:
            per_family["dimensions"].append(int(dimension))
        entry = record["supervised_outcomes"].get(str(int(dimension)))
        if entry is not None and str(family) not in entry["families"]:
            entry["families"].append(str(family))
        if entry is not None and not entry["attempted"]:
            entry["attempted"] = True
            if entry["code"] == "not-visited":
                entry["code"] = "construction-refused"

    def _note_supervised_dimension_outcome(
        self, dimension: int, code: str, *, family: str | None = None,
    ) -> None:
        """记一次被监督维的**结果码**（只对被监督维生效；未声明时一行都不执行）。"""
        # §AI：同一份调用点也喂**信用目标**的逐轮账（只在声明了信用目标、且这一维
        # 就是声明的产出维时才写）。原因码取值域 = §Q 的同一份闭集
        # （`SUPERVISED_DIMENSION_CODES`），本工作项不新增一个码。
        if self._credit_dimension is not None \
                and int(dimension) == int(self._credit_dimension):
            self._note_credit_dimension_outcome(str(code), str(family or ""))
        record = self._supervised_current_round
        if record is None:
            return
        entry = record["supervised_outcomes"].get(str(int(dimension)))
        if entry is None:
            return
        entry["code"] = str(code)
        entry["attempted"] = True
        if family is not None and str(family) not in entry["families"]:
            entry["families"].append(str(family))

    def _note_supervised_dimension_proposed(self, dimension: int) -> None:
        """记一次"这一维的候选被真的提议出来"（构造 + 对账都过）。"""
        # §AI：同一份调用点也喂信用目标的逐轮账（只对声明的产出维生效）。
        if self._credit_dimension is not None \
                and int(dimension) == int(self._credit_dimension):
            self._note_credit_dimension_outcome("proposed", "")
        record = self._supervised_current_round
        if record is None:
            return
        if int(dimension) not in record["proposed_dimensions"]:
            record["proposed_dimensions"].append(int(dimension))
        entry = record["supervised_outcomes"].get(str(int(dimension)))
        if entry is not None:
            entry["proposed"] = True
            entry["attempted"] = True
            entry["code"] = "proposed"

    def _note_supervised_dimension_selected(self, dimension: int) -> None:
        """记一次"这一维真的进了本轮的隐藏候选选择"（名额 ≤ 既有 `limit`）。"""
        record = self._supervised_current_round
        if record is None:
            return
        if int(dimension) not in record["selected_dimensions"]:
            record["selected_dimensions"].append(int(dimension))
        entry = record["supervised_outcomes"].get(str(int(dimension)))
        if entry is not None:
            entry["selected"] = True

    def _note_supervised_dimension_event(self, candidate: Any) -> None:
        """§Q：把"这一轮的隐藏候选**进了判定**"记到本轮维覆盖记录上。

        只记账（`events_on_supervised_dimensions` 就是派发单要的那个数），不参与
        任何判定；未声明维覆盖时一行都不执行。
        """
        record = self._supervised_current_round
        if record is None:
            return
        dimension = int(getattr(candidate, "dimension", -1))
        if int(dimension) not in record["event_dimensions"]:
            record["event_dimensions"].append(int(dimension))
        if dimension in self._supervised_dimension_set:
            record["events_on_supervised_dimensions"] = int(
                record["events_on_supervised_dimensions"]) + 1

    def supervised_dimension_coverage_report(self) -> dict[str, Any] | None:
        """§Q 被监督维覆盖的**只读**逐轮报告（未声明时为 ``None``）。

        逐轮给出：声明的被监督维（含解析出的输出维下标）、扫描优先前缀、本轮真的
        被尝试过的维（有界截断 + 计数）、真的被提议/被选中的维、**每个被监督维
        本轮的结果码**（`SUPERVISED_DIMENSION_CODES`），以及 `grow()` 回填的
        `events_on_supervised_dimensions`。它不写事件、不写账本、不碰图。
        """
        if self._supervised_dimension_coverage is None:
            return None
        return {
            "schema": SUPERVISED_DIMENSION_COVERAGE_SCHEMA,
            "version": SUPERVISED_DIMENSION_COVERAGE_VERSION,
            "policy": self._supervised_dimension_coverage.to_dict(),
            "supervised_dimensions": [int(index)
                                      for index in self._supervised_dimensions],
            "rounds": [dict(round_) for round_ in self._supervised_report],
            "changes_any_gate": False,
            "changes_any_budget": False,
            "changes_any_weight": False,
            "note": ("维覆盖只改**扫描/尝试顺序**：声明的被监督维先被试；预览名额、"
                     "候选/尝试预算、留出门、逐维配对门、结构健康门与最小效应量"
                     "一个数未改，被排到前面的候选仍要自己通过全部门"),
        }

    @property
    def gated_context_coordinate(self) -> int | None:
        """声明的上下文槽位解析出的 **fed 坐标下标**（未声明时为 ``None``）。"""
        return self._gated_context_coordinate

    @property
    def action_consequence_policy(self) -> ActionConsequencePolicy | None:
        """当前生效的动作后果验收策略（``None`` = 该轴不参与，判定逐位不变）。"""
        return self._action_consequence_policy

    @property
    def action_coupled_priority_policy(self) -> ActionCoupledPriorityPolicy | None:
        """当前生效的动作耦合读出优先策略（``None`` = 修复前的排序，逐位不变）。"""
        return self._action_coupled_priority_policy

    @property
    def projection_policy(self) -> ProjectionReadoutPolicy | None:
        """当前生效的有界可学投影读出策略（``None`` = 不提出投影候选，逐位不变）。"""
        return self._projection_policy

    @property
    def projection_preview_priority_policy(
        self,
    ) -> ProjectionPreviewPriorityPolicy | None:
        """当前生效的投影候选预览/尝试优先级（``None`` = 修复前的顺序，逐位不变）。"""
        return self._projection_preview_priority_policy

    @property
    def preview_priority_dimensions(self) -> tuple[int, ...]:
        """**解析出来的**优先维（输出维下标，按声明顺序去重）；未声明时为空元组。"""
        return self._preview_priority_dims

    @property
    def acceptance_effect_policy(self) -> AcceptanceEffectPolicy | None:
        """当前生效的最小效应量声明（``None`` = 修复前的配对判据，逐位不变）。"""
        return self._acceptance_effect_policy

    @property
    def verdict_supervision(self) -> VerdictSupervisionPolicy | None:
        """当前生效的判定监督策略（``None`` = 关闭，目标口径逐位不变）。"""
        return self._verdict_supervision

    def verdict_supervision_report(self) -> dict[str, Any] | None:
        """判定监督的**只读**报告（未声明时为 ``None``；不写事件、不写账本）。

        逐轮钉住的三个事实：声明的目标维（**维名 + 解析出的输出维下标**）、这一轮
        是否真的在用（= 整窗都带已声明判定）、以及没在用时的稳定原因码。它只描述
        目标口径，不含任何权重/门/判定。
        """
        if self._verdict_supervision is None:
            return None
        return {
            "schema": VERDICT_SUPERVISION_SCHEMA,
            "version": VERDICT_SUPERVISION_VERSION,
            "declared_targets": [[name, token]
                                 for name, token in self._verdict_supervision.targets],
            "resolved_targets": [[int(index), token]
                                 for index, token in sorted(self._verdict_targets.items())],
            "applied": self._verdict_supervision_active,
            "reason": self._verdict_supervision_reason,
            "indicator_on": VERDICT_SUPERVISION_INDICATOR_ON,
            "indicator_off": VERDICT_SUPERVISION_INDICATOR_OFF,
            "changes_any_weight": False,
            "adds_any_gate": False,
            "note": ("目标只在**声明的目标维**上从'下一帧该维的观察值'换成'这一次产出"
                     "被环境判成什么'；误差、留出门、逐维配对门、结构健康门与最小"
                     "效应量全部照旧作用在同一个目标上"),
        }

    def _action_coupling_record(
        self, best_observation_correlation: float, best_action_correlation: float,
    ) -> dict[str, Any] | None:
        """按显式策略构造 support-only 的"动作耦合"审计记录（未启用时为 ``None``）。

        ``excess = best_action_correlation - best_observation_correlation``：观察区
        （坐标 ``< input_dim``）与动作区（坐标 ``>= input_dim``）各自最强的那个坐标
        与目标的相关性之差。它全部来自本次提议**本来就要算**的相关系数，不含任何
        阈值、常数或环境知识；未启用策略时返回 ``None``，候选载荷因此逐字节不变。
        """
        if self._action_coupled_priority_policy is None:
            return None
        return {
            "version": ACTION_COUPLED_PRIORITY_VERSION,
            "best_observation_correlation": round(float(best_observation_correlation), 12),
            "best_action_correlation": round(float(best_action_correlation), 12),
            "excess": round(float(best_action_correlation)
                            - float(best_observation_correlation), 12),
        }

    def _candidate_readout_coordinates(self, candidate: Any) -> tuple[int, ...]:
        """候选的**读出坐标集合**（多坐标时是全部坐标，单坐标时是那一个）。

        两种候选共用：投影/联合候选带 ``readout_coordinates``（可能为空元组，旧
        记录形态），单坐标候选带 ``readout_coordinate``。它只被排序/记账读，不参与
        任何门。
        """
        coordinates = getattr(candidate, "readout_coordinates", ()) or ()
        if coordinates:
            return tuple(int(value) for value in coordinates)
        single = getattr(candidate, "readout_coordinate", None)
        return () if single is None else (int(single),)

    def _projection_preview_tier(self, candidate: Any) -> int:
        """候选的**声明优先级 tier**（§L；只被排序与记账读，不参与任何门）。

        ``0`` = 读出坐标里含**声明的**优先维（条件 a）；
        ``1`` = 读出坐标里同时有观察区（``< input_dim``）与动作码区
        （``>= input_dim``）的坐标（条件 b）；
        ``2`` = 其余。未声明策略时本函数不被调用（调用点先看策略是否为 None）。
        """
        coordinates = self._candidate_readout_coordinates(candidate)
        if self._preview_priority_dims and any(
                coordinate in self._preview_priority_dims
                for coordinate in coordinates):
            return 0
        width = int(self._subgraph.shape.input_dim)
        has_observation = any(coordinate < width for coordinate in coordinates)
        has_action = any(coordinate >= width for coordinate in coordinates)
        if has_observation and has_action:
            return 1
        return 2

    def _gated_attempt_tier(self, candidate: Any) -> int:
        """R2e：门控候选的**尝试 tier**（只在声明了本策略时被调用）。

        只按候选**自己带的标志**（`gated`，由门控族构造时置位）分档：门控族
        `gated_tier`、其余 `other_tier`。不读数据、不看维号、不做任何猜测。
        """
        policy = self._gated_attempt_priority_policy
        if policy is None:
            return 0
        if bool(getattr(candidate, "gated", False)):
            return int(policy.gated_tier)
        return int(policy.other_tier)

    def _preview_priority_prefix(self, candidate: Any) -> tuple[float, ...]:
        """排序键的**前缀**：声明的预览/尝试优先级（未声明策略时返回空元组）。

        它**只**决定"同一批候选里谁先被试"：tier 小的排前面；前缀里只有 tier 一项
        ⇒ 同一 tier 内落到既有排序键（动作耦合前缀 + 修复前排序键），一个候选都不
        换位。默认（策略 ``None``）返回 ``()`` ⇒ 排序键与修复前**逐位相同**。

        R2e：**唯一一份实现**同时承载两条声明——§L 的投影预览优先级（声明时占前缀
        第 0 位）与 R2e 的门控尝试优先级（声明时占下一位）。拼接顺序就是声明顺序，
        逐字写在 `GatedAttemptPriorityPolicy.to_dict()` 的 ``composition`` 里；两条都
        未声明时前缀为空元组。

        §Q：声明的**被监督维覆盖**占**最前**一位（候选的输出维是声明的被监督维 ⇒
        tier 0，其余 ⇒ tier 1）。未声明时这一位**根本不存在**（不是常数 0）⇒ 前缀
        与开工前逐位相同。

        §AI：声明的**信用目标**再占一位（候选的输出维是声明的**产出维** ⇒ tier 0）。
        与 §Q 同一条纪律：它只决定"同一批候选里谁先被试"，不加任何预算/名额；未声明
        时这一位**根本不存在**（不是常数 0）。
        """
        prefix: tuple[float, ...] = ()
        if self._supervised_dimension_coverage is not None:
            prefix = prefix + (float(self._supervised_dimension_tier(candidate)),)
        if self._credit_target is not None:
            prefix = prefix + (float(self._credit_dimension_tier(candidate)),)
        if self._projection_preview_priority_policy is not None:
            prefix = prefix + (float(self._projection_preview_tier(candidate)),)
        if self._gated_attempt_priority_policy is not None:
            prefix = prefix + (float(self._gated_attempt_tier(candidate)),)
        return prefix

    def _projection_decision_marker(self, candidate: Any) -> dict[str, Any]:
        """§L 的**投影候选记账标记**（只在声明了 §L 的优先级策略时给出）。

        为什么由**声明**决定而不是由候选种类决定：这是"不声明新开关时记录逐位不变"
        这条红线的直接后果——未声明 §L 时（哪怕声明了 `--dn-projection-readout`）
        判定载荷必须与修复前**逐位相同**，一个键都不加；声明 §L 后，事件里能直接数出
        "投影候选进生长事件的条数"，`data/g3-g2-L0c-1` 那种"kept 36 / 进事件 0 但
        说不清是哪一种 0"的缺口因此被补上。
        """
        if self._projection_preview_priority_policy is None:
            return {}
        if not getattr(candidate, "projection", False):
            return {}
        bounds = getattr(candidate, "projection_bounds", None)
        return {"projection": True,
                "projection_bounds": None if bounds is None else dict(bounds)}

    def _gated_decision_marker(self, candidate: Any) -> dict[str, Any]:
        """R2e 的**门控候选记账标记**（只在声明了门控尝试优先级时给出）。

        与 §L 的投影标记同一条纪律、同一个理由：未声明本工作项的开关时（哪怕声明了
        `--dn-gated-readout`）判定载荷必须与修复前**逐位相同**，一个键都不加；声明后，
        事件里能直接数出"门控候选进生长事件的条数"，并带着这次构造的只读审计
        （层值 / 坐标 / 符号 / 门控系数 / 界）。R2b/R2d 那种"kept 18 / 进事件 0 且
        说不清是哪一种 0"的缺口因此被补上——但**默认关闭时一个键都不多写**。
        """
        if self._gated_attempt_priority_policy is None:
            return {}
        if not getattr(candidate, "gated", False):
            return {}
        report = getattr(candidate, "gated_report", None)
        return {"gated": True,
                "gated_report": None if report is None else dict(report)}

    def _reads_action_code(self, candidate: Any) -> bool:
        """候选的读出是否真的指向**动作码区**（坐标 ``>= input_dim``）。"""
        width = int(self._subgraph.shape.input_dim)
        if bool(getattr(candidate, "joint", False)):
            return any(int(coordinate) >= width
                       for coordinate in getattr(candidate, "readout_coordinates", ()))
        return str(getattr(candidate, "readout_coordinate_kind", "")) == "action-code"

    def _action_coupled_priority_prefix(self, candidate: Any) -> tuple[float, float]:
        """候选排序键的**前缀**：动作耦合证据优先（未启用策略时返回空元组）。

        只在显式启用 ``ActionCoupledPriorityPolicy`` 时非空，因此未启用时排序键与
        修复前**逐位相同**。启用后：

        * ``(0.0, -excess)``：候选读出动作码坐标，且证据表明**动作码比任何观察
          坐标都更好地解释了这一维的后果**（``excess > 0``），按 ``excess`` 降序；
        * ``(1.0, 0.0)``：其余候选保持彼此之间的既有排序（前缀相等 ⇒ 回落到既有
          排序键），只是在动作耦合候选之后尝试。

        这是**尝试顺序**的重排：预览数、候选/接受预算、留出门、健康门、回退判定
        一字未改；被排到前面的候选仍要自己通过全部门才会被接受。
        """
        if self._action_coupled_priority_policy is None:
            return ()
        record = getattr(candidate, "action_coupling", None)
        if not isinstance(record, Mapping) or not self._reads_action_code(candidate):
            return (1.0, 0.0)
        excess = float(record.get("excess", 0.0))
        if excess > 0.0:
            return (0.0, -excess)
        return (1.0, 0.0)

    def _hidden_priority_sort_key(self, candidate: Any) -> tuple[Any, ...]:
        """隐藏候选的统一排序键：声明的优先级前缀 + 动作耦合前缀 + 修复前的排序键。

        §L 的优先级前缀（`_preview_priority_prefix`）只在**显式声明**时非空，且它只
        决定"同一批候选里谁先被试"——候选总数、任何门、接受判据、任何预算与权重
        一字未改；被排到前面的候选仍要自己通过全部门才会被接受。
        """
        return self._preview_priority_prefix(candidate) \
            + self._action_coupled_priority_prefix(candidate) \
            + self._hidden_sort_key(candidate)

    def _joint_priority_sort_key(self, candidate: Any) -> tuple[Any, ...]:
        """联合候选的排序键：动作耦合前缀 + 既有的联合排序键。"""
        return self._action_coupled_priority_prefix(candidate) \
            + self._joint_candidate_sort_key(candidate)

    @property
    def parameter_consequence_mode(self) -> bool:
        """是否处于**动作后果模式**。

        三个条件同时成立才是：显式动作后果策略、声明参数编码、显式联合策略。
        任一缺失都返回 ``False`` ⇒ 判定逐位等同修复前（旧 content-hash / 未配置行为
        完全兼容）。这不是"学习容量开关"，只是"要不要把动作条件预测当回事"的门。
        """
        if self._action_consequence_policy is None or self._joint_policy is None:
            return False
        return (getattr(self._subgraph.shape, "action_encoding", None)
                == ACTION_ENCODING_DECLARED_SCHEMA)

    @property
    def last_cycle_skip(self) -> str | None:
        """最近一次 `grow()` 的显式跳过原因（``None`` = 真的判定过候选）。

        只读，用于生产把"缺证据、没有任何候选被判定"如实落账为
        `no_evidence`，而不是混成候选失败。取值：``evidence-window-incomplete`` /
        ``support-too-small`` / ``holdout-too-small`` / ``evidence-incomplete`` /
        ``rollback-cooldown`` / ``no-candidate-proposed``；判定过候选时为 ``None``。
        """
        return self._last_cycle_skip

    def _graph_evidence(self, values: Sequence[str], limit: int) -> tuple[str, ...]:
        """写入图证据门的引用切片。

        动作后果模式取**最近**窗口（与本轮 support/holdout 同窗），默认模式保持
        修复前的取头语义（默认逐位不变）。这是本轮唯一与窗口方向有关的选择点。
        """
        if self.parameter_consequence_mode:
            return _recent(values, limit)
        return _bounded(values, limit)


    def joint_diagnostics_report(self) -> dict[str, Any]:
        """只读联合候选诊断（不写事件、不写账本、不参与任何判定）。

        返回最近若干轮（有界）的记录：尝试/拒绝原因/selected coordinates/
        matrix condition/单个候选的联合与两个单坐标消融实测 support 误差，以及
        进入留出判定后的留出误差与结论。**不是**学习证据。
        """
        return {
            "policy": None if self._joint_policy is None
            else self._joint_policy.to_dict(),
            "fairness_policy": (
                None if self._joint_candidate_fairness_policy is None
                else self._joint_candidate_fairness_policy.to_dict()),
            "rounds": [dict(item) for item in self._joint_report],
            "selections": [dict(item) for item in self._joint_selection_records],
            "holdout": [dict(item) for item in self._joint_holdout_records],
        }

    def enable_candidate_fairness(
        self, policy: CandidateFairnessPolicy
    ) -> None:
        """在**任何生长发生之前**显式启用公平性（供直接构造生长实例的调用方）。

        已经产生过决定/generation 时拒绝——中途切换调度会把同一批证据上的行为
        切成两段，无法归因。
        """
        if not isinstance(policy, CandidateFairnessPolicy):
            raise TypeError("policy must be a CandidateFairnessPolicy")
        if self._decisions_made > 0 or self._generation > 0:
            raise DNGrowthError(
                "candidate fairness must be enabled before any growth decision; "
                "switching mid-run would split one evidence history across two "
                "scheduling policies")
        self._fairness_policy = policy
        self._hidden_starved_cycles = 0

    # -- 只读状�?-------------------------------------------------------------
    @property
    def subgraph(self) -> ComputeSubgraph:
        return self._subgraph

    @property
    def evidence_count(self) -> int:
        return len(self._evidence)

    @property
    def evidence(self) -> tuple[DNTransitionEvidence, ...]:
        return tuple(self._evidence)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def verified_generations(self) -> tuple[DNVerifiedGeneration, ...]:
        return tuple(self._verified)

    @property
    def last_verified(self) -> DNVerifiedGeneration | None:
        return self._verified[-1] if self._verified else None

    @property
    def preview_clone_policy(self) -> str | None:
        """§H2/S2 声明（None = 关闭，预览走修复前路径）。"""
        return self._preview_clone_policy

    @property
    def growth_lock_scope(self) -> str:
        """§H2/S3 声明（默认 ``whole-cycle`` = 修复前行为）。"""
        return self._growth_lock_scope

    def control_state(self) -> dict[str, Any]:
        """Versioned, JSON-safe scheduler state for the production checkpoint.

        v3（本轮，见 `GROWTH_CONTROL_VERSION` 的声明）：每代一条摘要记录，**只有
        回滚目标**（最新一代）带完整图快照与它那批留出证据。v2（每代都带完整图）
        由 `restore_control_state` 继续读取；导出一律用 v3。
        """
        return {
            "version": GROWTH_CONTROL_VERSION,
            "policy_version": self.growth_policy_version,
            "evidence_serial": self._evidence_serial,
            "rollback_at": self._rollback_at,
            "rejected": [[list(signature), at] for signature, at in self._rejected.items()],
            "health_rejected": [list(signature) for signature in self._health_rejected],
            "generation": self._generation,
            # 通用候选公平性（C1/C2）：None = 修复前调度。启用时写版本化策略，
            # 恢复端据此做**显式**匹配（不一致一律拒绝，绝不静默套用）。
            "fairness_policy": (None if self._fairness_policy is None
                                else self._fairness_policy.to_dict()),
            # 多坐标联合读出策略（v1）：None = 不提出联合候选。旧控制态没有该键，
            # 在未启用联合的实例上按旧行为兼容（`.get` 返回 None）。
            "joint_policy": (None if self._joint_policy is None
                             else self._joint_policy.to_dict()),
            # 联合候选公平调度（v1）：与 `joint_policy` 一样属于耐久调度契约。
            # None = 修复前选择顺序；旧控制态没有该键，在未启用的实例上按旧行为
            # 兼容（`.get` 返回 None）。`joint_turn_index` 是确定轮转的可审计位置，
            # 随控制态持久，使同根重启后的调度顺序可复现。
            "joint_candidate_fairness_policy": (
                None if self._joint_candidate_fairness_policy is None
                else self._joint_candidate_fairness_policy.to_dict()),
            # 动作后果验收策略（2026-09-13）：None = 该轴不参与。旧控制态没有该键，
            # 在未启用的实例上按旧行为兼容（`.get` 返回 None）。
            "action_consequence_policy": (
                None if self._action_consequence_policy is None
                else self._action_consequence_policy.to_dict()),
            # 动作耦合读出优先（本轮）：同样属于耐久调度契约。None = 修复前的排序；
            # 旧控制态没有该键，在未启用的实例上按旧行为兼容（`.get` 返回 None）。
            "action_coupled_priority_policy": (
                None if self._action_coupled_priority_policy is None
                else self._action_coupled_priority_policy.to_dict()),
            # 有界可学投影读出（D1/R2）：None = 不提出投影候选（修复前行为）。旧控制态
            # 没有该键，在未启用的实例上按旧行为兼容（`.get` 返回 None）；启用时逐字
            # 对账（策略决定候选族与界，必须在重启后是同一条）。
            "projection_policy": (None if self._projection_policy is None
                                  else self._projection_policy.to_dict()),
            # M3（R2）门控分层读出：**只在声明时出现**（未声明时控制态载荷与修复前
            # 逐字节相同：连"声明了但没有"这个键都不写）。`restore_control_state` 对
            # 未声明的实例要求该键缺席（旧控制态因此天然兼容），启用时逐字对账。
            **(dict() if self._gated_readout_policy is None else {
                "gated_readout_policy": self._gated_readout_policy.to_dict()}),
            # §L：投影候选的预览/尝试优先级。与判定监督同一条纪律：**只在声明时
            # 出现**（未声明时控制态载荷逐字节相同：连"声明了但没有"这个键都不写）。
            **(dict() if self._projection_preview_priority_policy is None else {
                "projection_preview_priority_policy":
                    self._projection_preview_priority_policy.to_dict()}),
            # R2e：门控候选的尝试顺序属于**调度契约**（同一份图不能在另一条调度规则
            # 下继续生长）。同样**只在声明时出现**（未声明时控制态载荷逐字节相同）。
            **(dict() if self._gated_attempt_priority_policy is None else {
                "gated_attempt_priority_policy":
                    self._gated_attempt_priority_policy.to_dict()}),
            # 最小效应量（D1/R3）：None = 修复前的配对判据。旧控制态没有该键。
            "acceptance_effect_policy": (
                None if self._acceptance_effect_policy is None
                else self._acceptance_effect_policy.to_dict()),
            # K1（§K）判定监督：**只在声明时出现**（未声明时控制态载荷与修复前
            # 逐字节相同：连"声明了但没有"这个键都不写）。`restore_control_state`
            # 对未声明的实例要求该键缺席（旧控制态因此天然兼容），启用时逐字对账。
            **(dict() if self._verdict_supervision is None else {
                "verdict_supervision": self._verdict_supervision.to_dict()}),
            # §Q：被监督维覆盖属于**候选顺序契约**（同一份图不能在另一套维顺序下
            # 继续生长）。同样**只在声明时出现**（未声明时控制态载荷逐字节相同）。
            **(dict() if self._supervised_dimension_coverage is None else {
                "supervised_dimension_coverage":
                    self._supervised_dimension_coverage.to_dict()}),
            # §V：帧对齐属于**输入帧契约**（同一份图不能在"任务目标配到另一帧"的
            # 口径下继续生长）。同样**只在声明时出现**（未声明时控制态载荷逐字节相同）。
            **(dict() if self._task_frame_binding is None else {
                "task_frame_binding": self._task_frame_binding.to_dict()}),
            # §AD：时间线存储（判定按位置读）**只在声明时出现**（未声明时控制态载荷
            # 与修复前逐字节相同）。声明时逐字对账，冲突失败闭合。
            **(dict() if self._timeline is None else {
                "timeline": self._timeline.to_dict()}),
            # §AE：对象身份 + 范围声明**只在声明时出现**（未声明时控制态载荷与修复前
            # 逐字节相同）。声明时逐字对账，冲突失败闭合。
            **(dict() if self._object_identity is None else {
                "object_identity": self._object_identity.to_dict()}),
            # §AF：资格痕迹（tag 的计算口径 + 第二段的列筛选开关）**只在声明时出现**
            # （未声明时控制态载荷与修复前逐字节相同）。声明时逐字对账，冲突失败闭合。
            **(dict() if self._eligibility_tag is None else {
                "eligibility_tag": self._eligibility_tag.to_dict()}),
            # §AG：E2 教学通道（映射 + 写规则 + 行集/列集口径）**只在声明时出现**
            # （未声明时控制态载荷与修复前逐字节相同）。声明时逐字对账，冲突失败闭合。
            **(dict() if self._teaching_modulator is None else {
                "teaching_modulator": self._teaching_modulator.to_dict()}),
            # §AI：信用目标（目标维 + 目标值读法 + 门/列来源 + 维序前缀）属于
            # **目标口径与候选顺序契约**（同一份图不能在"产出维是目标"与"不是目标"
            # 两种口径下继续生长）。**只在声明时出现**（未声明时控制态载荷与修复前
            # 逐字节相同：连"声明了但没有"这个键都不写）。
            **(dict() if self._credit_target is None else {
                "credit_target": self._credit_target.to_dict()}),
            "joint_turn_index": self._joint_turn_index,
            "hidden_starved_cycles": self._hidden_starved_cycles,
            # §H2/S2：预览轻克隆声明（None = 关闭，旧控制态天然兼容）。
            "preview_clone_policy": self._preview_clone_policy,
            # §H2/S3：图锁作用域声明（"whole-cycle" = 旧行为，旧控制态天然兼容）。
            "growth_lock_scope": self._growth_lock_scope,
            "evidence": [_evidence_to_json(e) for e in self._evidence],
            "verified": [self._verified_record_json(g, retain_full=index == len(self._verified) - 1)
                         for index, g in enumerate(self._verified)],
            "verified_snapshot_policy": self.verified_snapshot_policy(),
        }

    def _verified_record_json(self, generation: DNVerifiedGeneration, *,
                              retain_full: bool) -> dict[str, Any]:
        """一条已验证世代记录：摘要永远在，完整图与留出批次**只给回滚目标**。

        `retain_full` 由调用方按"是不是最新一代"给出；即使给出 True，没有内存快照
        （重启 + 回退之后的形态）也如实记 `snapshot: None`，绝不编造一张图。
        """
        record = {f.name: getattr(generation, f.name) for f in fields(generation)
                  if f.name not in ('snapshot', 'holdout_evidence')}
        record["snapshot_hash"] = generation.effective_snapshot_hash()
        retained = bool(retain_full and generation.snapshot is not None)
        record["snapshot"] = (generation.snapshot.as_dict() if retained else None)
        record["snapshot_retained"] = retained
        record["holdout_evidence"] = ([_evidence_to_json(e)
                                       for e in generation.holdout_evidence]
                                      if retained else [])
        # JSON 友好：留出引用一律是列表（与 `as_dict()` 同形，往返后逐字节稳定）。
        record["holdout_evidence_refs"] = list(generation.holdout_evidence_refs)
        # 同上：坐标一律是列表，使"内存导出"与"落盘再读回来"的记录逐字节同形
        # （旧格式在这一点上不对称：内存里是元组、读回来是列表）。
        record["readout_coordinates"] = list(generation.readout_coordinates)
        return record

    @property
    def rollback_target_available(self) -> bool:
        """回滚目标（`last_verified`）此刻是否带**可用**的提交前完整图。

        v3 只为最新一代保留快照；重启之后再回退一代时新目标没有随文件带来的图，
        此时配对退化预检不可用（失败闭合），本属性如实为 False。
        """
        generation = self.last_verified
        return bool(generation is not None and generation.snapshot is not None)

    def verified_snapshot_policy(self) -> dict[str, Any]:
        """v3 检查点里"每代留什么"的**显式声明**（只读；随控制态持久化）。

        它不是门、也不是判据：只是把"记录链完整 + 只留回滚目标 + 完整图按运行边界
        落盘"这条契约写成可对账的字段，使任何读者都能独立复核格式与可用性。
        """
        generation = self.last_verified
        return {
            "version": VERIFIED_SNAPSHOT_POLICY_VERSION,
            "control_version": GROWTH_CONTROL_VERSION,
            "readable_control_versions": list(GROWTH_CONTROL_READABLE_VERSIONS),
            "retained": VERIFIED_SNAPSHOT_POLICY_RETAINED,
            "generation_records": len(self._verified),
            "retained_generation": (None if generation is None
                                    else generation.generation),
            "retained_snapshot_hash": (None if generation is None
                                       else generation.effective_snapshot_hash()),
            "retained_graph_revision": (None if generation is None
                                        else generation.graph_revision),
            "rollback_target_available": self.rollback_target_available,
            "dropped_full_snapshots": sum(
                1 for g in self._verified if g is not generation),
            "record_chain_contract": VERIFIED_SNAPSHOT_RECORD_CHAIN_CONTRACT,
            "full_graph_cadence": VERIFIED_SNAPSHOT_FULL_GRAPH_CADENCE,
        }

    def restore_control_state(self, state: Mapping[str, Any]) -> bool:
        """Restore only state matching this policy; reject incompatible snapshots.

        **双格式**（迁移声明，见 `GROWTH_CONTROL_VERSION`）：v2 = 每代都带完整图的
        旧格式（逐条按修复前语义读入，一条都不少）；v3 = 每代一条摘要 + 只给回滚
        目标带图。两个版本都接受；未知版本一律拒绝（失败闭合）。
        """
        if not isinstance(state, Mapping) \
                or state.get("version") not in GROWTH_CONTROL_READABLE_VERSIONS:
            return False
        if state.get("policy_version") != self.growth_policy_version:
            return False
        # 候选公平性策略也是调度契约的一部分：实例启用策略时，保存态必须记录
        # **同一版本化策略**；实例未启用时，保存态也不得带策略。任一不一致即拒绝
        # 恢复（失败闭合），绝不在旧策略状态上静默套用新调度。
        saved_fairness = state.get("fairness_policy")
        if self._fairness_policy is None:
            if saved_fairness is not None:
                return False
        else:
            if saved_fairness != self._fairness_policy.to_dict():
                return False
        # 多坐标联合读出策略同样是调度契约的一部分：未启用时保存态必须没有该键
        # （旧控制态天然兼容）；启用时必须逐字相同，否则拒绝恢复（失败闭合）。
        saved_joint = state.get("joint_policy")
        if self._joint_policy is None:
            if saved_joint is not None:
                return False
        else:
            if saved_joint != self._joint_policy.to_dict():
                return False
        # 联合候选公平调度同样是调度契约的一部分：未启用时保存态必须没有该键
        # （旧控制态天然兼容）；启用时必须逐字相同，否则拒绝恢复（失败闭合）。
        saved_joint_fairness = state.get("joint_candidate_fairness_policy")
        if self._joint_candidate_fairness_policy is None:
            if saved_joint_fairness is not None:
                return False
        else:
            if saved_joint_fairness != self._joint_candidate_fairness_policy.to_dict():
                return False
        # 动作后果验收策略同样是调度/判定契约的一部分：未启用时保存态必须没有该键
        # （旧控制态天然兼容）；启用时必须逐字相同，否则拒绝恢复（失败闭合）。
        #
        # ``grouping_version`` 是**版本化的分组语义**：它决定 before 如何成组，进而
        # 决定 paired_gain/SE/组数。显式声明口径不同的控制态（例如历史 v1
        # representative-only 或 legacy rounded）**绝不**能被静默套用到一个 v2 实例上，
        # 否则同一份证据会被另一种规则重新分组而悄悄改变判定——因此先显式比对分组
        # 版本，不一致即拒绝恢复；随后仍要求整份策略字典逐字相同。
        saved_consequence = state.get("action_consequence_policy")
        if self._action_consequence_policy is None:
            if saved_consequence is not None:
                return False
        else:
            configured = self._action_consequence_policy.to_dict()
            if not isinstance(saved_consequence, Mapping):
                return False
            # 分组版本**显式**比对：口径不同（含缺失该键的旧形态）立即拒绝，绝不
            # 静默套用另一种分组语义。
            if saved_consequence.get("grouping_version") \
                    != configured["grouping_version"]:
                return False
            if saved_consequence != configured:
                return False
        # 动作耦合读出优先同样属于耐久调度契约：未启用时保存态必须没有该键
        # （旧控制态天然兼容）；启用时必须逐字相同，否则拒绝恢复（失败闭合）。
        saved_coupled = state.get("action_coupled_priority_policy")
        if self._action_coupled_priority_policy is None:
            if saved_coupled is not None:
                return False
        else:
            if saved_coupled != self._action_coupled_priority_policy.to_dict():
                return False
        # 有界可学投影读出与最小效应量同样属于耐久契约：未启用时保存态必须没有该键
        # （旧控制态天然兼容）；启用时必须逐字相同，否则拒绝恢复（失败闭合）——
        # 在另一族候选或另一条判据下打开同一份图，等于静默换了一套生长规则。
        saved_projection = state.get("projection_policy")
        if self._projection_policy is None:
            if saved_projection is not None:
                return False
        else:
            if saved_projection != self._projection_policy.to_dict():
                return False
        # M3（R2）：门控分层读出属于**候选族契约**的一部分（它决定"哪些分支结构可以
        # 被提议"）。未声明时保存态必须没有该键（旧控制态天然兼容），声明时必须逐字
        # 相同，否则拒绝恢复（失败闭合）——在另一族候选下打开同一份图，等于静默换了
        # 一套生长规则。
        saved_gated = state.get("gated_readout_policy")
        if self._gated_readout_policy is None:
            if saved_gated is not None:
                return False
        elif saved_gated != self._gated_readout_policy.to_dict():
            return False
        # §L：预览/尝试优先级属于**调度契约**的一部分（它决定同一批候选里谁先被试），
        # 同一份图/控制态不能在另一条调度规则下继续生长。未声明时保存态必须没有该
        # 键（旧控制态天然兼容），声明时必须逐字相同，否则失败闭合。
        saved_preview_priority = state.get("projection_preview_priority_policy")
        if self._projection_preview_priority_policy is None:
            if saved_preview_priority is not None:
                return False
        elif saved_preview_priority != (
                self._projection_preview_priority_policy.to_dict()):
            return False
        # R2e：门控候选的尝试顺序同属**调度契约**。未声明时保存态必须没有该键
        # （旧控制态天然兼容），声明时必须逐字相同，否则失败闭合。
        saved_gated_attempt = state.get("gated_attempt_priority_policy")
        if self._gated_attempt_priority_policy is None:
            if saved_gated_attempt is not None:
                return False
        elif saved_gated_attempt != (
                self._gated_attempt_priority_policy.to_dict()):
            return False
        saved_effect = state.get("acceptance_effect_policy")
        if self._acceptance_effect_policy is None:
            if saved_effect is not None:
                return False
        else:
            if saved_effect != self._acceptance_effect_policy.to_dict():
                return False
        # K1（§K）：判定监督属于**目标口径契约**的一部分——同一份图不能在另一套
        # 目标上继续生长（那会让历史误差与新一代误差不可比）。未声明时保存态必须
        # 没有该声明（旧控制态天然兼容），声明时必须逐字相同，否则失败闭合。
        saved_supervision = state.get("verdict_supervision")
        if self._verdict_supervision is None:
            if saved_supervision is not None:
                return False
        else:
            if saved_supervision != self._verdict_supervision.to_dict():
                return False
        # §Q：被监督维覆盖属于**候选顺序契约**的一部分——同一份图不能在另一套维
        # 扫描/尝试顺序下继续生长（那会让"哪一维先被试"的历史不可比）。未声明时
        # 保存态必须没有该声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_coverage = state.get("supervised_dimension_coverage")
        if self._supervised_dimension_coverage is None:
            if saved_coverage is not None:
                return False
        else:
            if saved_coverage != self._supervised_dimension_coverage.to_dict():
                return False
        # §V：帧对齐属于**输入帧契约**——同一份图不能在"任务目标配到另一帧"的口径下
        # 继续生长（历史误差与新一代误差会落在两个不同的输入帧上）。未声明时保存态
        # 必须没有该声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_task_frame = state.get("task_frame_binding")
        if self._task_frame_binding is None:
            if saved_task_frame is not None:
                return False
        elif saved_task_frame != self._task_frame_binding.to_dict():
            return False
        # §AD：时间线存储属于**判定口径契约**——同一份图不能在"判定按位置读"与
        # "判定取证据自己的字段"两种口径下继续生长（历史误差与新一代误差会落在两个
        # 不同的判定来源上）。未声明时保存态必须没有该声明（旧控制态天然兼容），
        # 声明时必须逐字相同。
        saved_timeline = state.get("timeline")
        if self._timeline is None:
            if saved_timeline is not None:
                return False
        elif saved_timeline != self._timeline.to_dict():
            return False
        # §AE：对象身份 + 范围声明属于**身份口径契约**——同一份图不能在"对象的范围
        # 由帧合同声明"与"范围未声明"两种口径下继续生长（同一个令牌会代表两个不同的
        # 块）。未声明时保存态必须没有该声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_identity = state.get("object_identity")
        if self._object_identity is None:
            if saved_identity is not None:
                return False
        elif saved_identity != self._object_identity.to_dict():
            return False
        # §AF：资格痕迹属于**候选列口径契约**——同一份图不能在"列必须 ⊆ tag"与
        # "列不设约束"两种口径下继续生长（第二段的筛选会改变"哪一列被试过"的历史）。
        # 未声明时保存态必须没有该声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_eligibility = state.get("eligibility_tag")
        if self._eligibility_tag is None:
            if saved_eligibility is not None:
                return False
        elif saved_eligibility != self._eligibility_tag.to_dict():
            return False
        # §AG：教学通道属于**写入口径契约**——同一份图不能在"门控写入按已声明的映射
        # 开/闭"与"不设门"两种口径下继续生长（它改变"哪一批行被写进结构"的历史）。
        # 未声明时保存态必须没有该声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_modulator = state.get("teaching_modulator")
        if self._teaching_modulator is None:
            if saved_modulator is not None:
                return False
        elif saved_modulator != self._teaching_modulator.to_dict():
            return False
        # §AI：信用目标属于**目标口径 + 候选顺序契约**——同一份图不能在"产出维是
        # 目标、且它占扫描优先前缀"与"不是"两种口径下继续生长（目标口径变了，
        # 历史误差与新一代误差就落在两个不同的目标上）。未声明时保存态必须没有该
        # 声明（旧控制态天然兼容），声明时必须逐字相同。
        saved_credit = state.get("credit_target")
        if self._credit_target is None:
            if saved_credit is not None:
                return False
        elif saved_credit != self._credit_target.to_dict():
            return False
        # §H2/S2：预览轻克隆同样属于契约的一部分——未声明时保存态必须没有该声明
        # （旧控制态天然兼容），声明时必须逐字相同，否则拒绝恢复（失败闭合）。
        saved_preview = state.get("preview_clone_policy")
        if self._preview_clone_policy is None:
            if saved_preview is not None:
                return False
        elif saved_preview != self._preview_clone_policy:
            return False
        # §H2/S3：图锁作用域是**调度契约**的一部分：换一种持锁方式会让"图 revision
        # 与控制态推进"的原子边界不同，因此同一份控制态不能跨作用域套用（失败闭合）。
        saved_scope = state.get("growth_lock_scope", DEFAULT_GROWTH_LOCK_SCOPE)
        if saved_scope != self._growth_lock_scope:
            return False
        saved_turn = state.get("joint_turn_index", 0)
        if type(saved_turn) is not int or saved_turn < 0:
            return False
        starved = state.get("hidden_starved_cycles", 0)
        if type(starved) is not int or starved < 0:
            return False
        try:
            serial = state['evidence_serial']
            evidence = [DNTransitionEvidence(**e) for e in state['evidence']]
            if len(evidence) > MAX_EVIDENCE_WINDOW or any(e.width != self._subgraph.shape.input_dim for e in evidence):
                return False
            rollback = state['rollback_at']
            generation = state['generation']
            if type(serial) is not int or serial < len(evidence):
                return False
            if rollback is not None and (type(rollback) is not int or not 0 <= rollback <= serial):
                return False
            rejected = {tuple(item[0]): item[1] for item in state['rejected']}
            health = {tuple(item) for item in state['health_rejected']}
            if any(type(at) is not int or not 0 <= at <= serial for at in rejected.values()) or not health <= rejected.keys():
                return False
            verified = []
            for record in state['verified']:
                payload = dict(record)
                # `snapshot_retained` 是导出端的**派生**字段，不是记录字段。
                payload.pop('snapshot_retained', None)
                snapshot_payload = payload.get('snapshot')
                payload['holdout_evidence'] = tuple(
                    DNTransitionEvidence(**e)
                    for e in (payload.get('holdout_evidence') or ()))
                # 留出引用：v3 摘要记录不再带整批数值，但引用必须在。v2 旧记录没有
                # 这个字段，从它带来的整批证据里派生（内容身份来自 `evidence_ref`）。
                refs = payload.get('holdout_evidence_refs')
                if refs is None:
                    refs = [item.evidence_ref for item in payload['holdout_evidence']]
                payload['holdout_evidence_refs'] = tuple(str(item) for item in refs)
                if snapshot_payload is None:
                    # v3 摘要记录：没有随文件带来的完整图。摘要身份必须在，否则这
                    # 条记录无法与任何一张图对账——拒绝恢复（失败闭合，绝不补默认值）。
                    if not payload.get('snapshot_hash'):
                        return False
                    payload['snapshot'] = None
                else:
                    snap = DigitalNeuronGraph.from_snapshot(snapshot_payload).snapshot()
                    if snap.subject_id != self._subgraph.graph.subject_id:
                        return False
                    recorded = payload.get('snapshot_hash')
                    if recorded is not None and recorded != snap.snapshot_hash:
                        # 记录声明的摘要与随文件带来的图不一致：这份状态自相矛盾。
                        return False
                    payload['snapshot'] = snap
                    payload['snapshot_hash'] = snap.snapshot_hash
                verified.append(DNVerifiedGeneration(**payload))
            # **显式声明的契约**（v3 未放宽，见 `VERIFIED_SNAPSHOT_RECORD_CHAIN_CONTRACT`）：
            # 记录链一代一条、代数恰好 1..n。v3 只是把"每代带整张图"换成"每代带摘要"，
            # 记录数与代数**不因裁剪而变**：缺号/被裁的记录一律拒绝恢复。这条校验在
            # v2 与 v3 上完全一样，不是门，也不允许被当成门来放宽。
            if type(generation) is not int or generation != len(verified):
                return False
            if [g.generation for g in verified] != list(range(1, generation + 1)):
                return False
            if self._subgraph.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
                # 恢复的每一条证据都必须满足**当前的参数编码合同**：缺参数、未知
                # 动作类型、参数类型不符都会被 `action_code_for` 拒绝，从而整次
                # 恢复失败闭合——绝不把一条无法编码的旧证据当成合法证据。
                for e in evidence:
                    action_code_for(self._subgraph.shape, e)
                for g in verified:
                    for e in g.holdout_evidence:
                        action_code_for(self._subgraph.shape, e)
        except (ValueError, TypeError, KeyError):
            return False
        self._evidence_serial, self._rollback_at = serial, rollback
        self._rejected, self._health_rejected = rejected, health
        self._generation, self._verified = generation, verified
        self._evidence = evidence
        self._hidden_starved_cycles = starved
        self._joint_turn_index = saved_turn
        self._invalidate_predictions()
        return True

    @property
    def in_rollback_cooldown(self) -> bool:
        """是否处于回退后的冷静期（此期间不再提议新变异）。"""
        if self._rollback_at is None:
            return False
        return self._evidence_serial - self._rollback_at < ROLLBACK_COOLDOWN_EVIDENCE

    def observe(self, evidence: DNTransitionEvidence) -> None:
        """追加一条真实转移证据（有界窗口：超出上限时丢弃最旧的）。"""
        if not isinstance(evidence, DNTransitionEvidence):
            raise TypeError("evidence must be DNTransitionEvidence")
        if evidence.width != self._subgraph.shape.input_dim:
            raise DNGrowthError(
                f"evidence width {evidence.width} does not match the subgraph "
                f"input width {self._subgraph.shape.input_dim}")
        # 失败闭合：声明参数编码下缺完整动作身份的证据**不可观察**。若放它进来，
        # 它会在 `action_code_for` 那里被拒（也可能被空 default 顶替），使证据集合
        # 在运行期与恢复期不一致。这里在入口就拒绝，绝不用空 default。
        shape = self._subgraph.shape
        if shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA \
                and getattr(shape, "action_channels", 0) > 0:
            if not evidence.has_intent or not evidence.action_cache_key():
                raise DNGrowthError(
                    "declared action encoding requires a complete action identity "
                    f"(action_type + parameters); evidence {evidence.evidence_ref} "
                    "carries only a bare action name and cannot be observed")
            try:
                action_code_for(shape, evidence)
            except ActionParameterError as exc:
                # 半份意图（缺参/多参/未知类型/非有限值）不是完整动作身份：在入口
                # 统一失败闭合为 DNGrowthError，绝不用空 default 顶替。
                raise DNGrowthError(
                    "declared action encoding rejected an incomplete or invalid "
                    f"action identity for evidence {evidence.evidence_ref}: {exc}") \
                    from exc
        self._evidence.append(evidence)
        self._evidence_serial += 1
        if len(self._evidence) > MAX_EVIDENCE_WINDOW:
            dropped = len(self._evidence) - MAX_EVIDENCE_WINDOW
            if self._eligibility_tag is not None:
                # §AF：被挤出窗口的**最后一条**就是新窗口最旧那条的"上一个决策帧"。
                # 只留一条（有界），且只被 tag 路径读；未声明时这一行不执行（逐位不变）。
                self._eligibility_predecessor = self._evidence[dropped - 1]
            del self._evidence[:dropped]
        # K1（§K）：判定监督的可用性随窗口变化（未声明策略时是空操作）。在这里
        # （唯一追加点）重钉，使**任何**消费者（提议、留出判定、退化预检）在任何
        # 时刻看到同一份口径——绝不让"这一轮有监督、下一轮没有"这种切换发生在
        # 两次误差测量之间（那会把口径变化读成结构退化）。
        if self._verdict_supervision is not None:
            self._pin_verdict_supervision(self._evidence)
        # §AD：时间线的**逐轮在线自检**（`verdict_alignment_ok` + `frame_verdict_lag`
        # 直方图）。同样在这一个唯一追加点重算，使任何消费者看到的都是同一份账；
        # 未声明时间线时这一行不执行（逐位不变）。它**只记账**：不改任何门/判据/
        # 权重，也不喂给任何学习路径。
        if self._timeline is not None:
            self._timeline_alignment(self._evidence)
        # §AE：对象身份的**逐轮在线自检**（同一道题两个令牌 / 两道题同一个令牌 /
        # 同一令牌块取值漂移 / 读不出可核事实的条数）。同样在这一个唯一追加点重算；
        # 未声明对象身份时这一行不执行（逐位不变）。它**只记账**：不改任何门/判据/
        # 权重，也不喂给任何学习路径。
        if self._object_identity is not None:
            self._object_identity_alignment(self._evidence)

    # -- 误差口径（唯一�?-----------------------------------------------------
    def errors(self, evidence: Sequence[DNTransitionEvidence]) -> tuple[float, ...]:
        """对每条转移给出留出误差 ``Σ_j |obs[j] − pred[j]|``（原始观察单位）。

        预测不可得（abstain）时**拒绝**评估，而不是用 0 顶替——否则"误差下降"
        可能只是 DN 从"给出预测"退化成"弃权"。

        每次评估之间显式让出（`_breathe`：释放生长锁并让出 GIL）：这条循环在生产里
        跑在**生长线程或转移线程**上，而观察线程必须保住自己的采集节奏；不让出时实测
        capture_hz 会从 48 掉到 38、并跌破 30 Hz 底线。逐条让出还使"持锁最长时长"
        从"整批留出前向"降到"单条前向"。
        """
        values: list[float] = []
        for item in evidence:
            values.append(self._error_of(item))
            self._breathe()
        return tuple(values)

    def errors_on_graph(
        self, graph: DigitalNeuronGraph, evidence: Sequence[DNTransitionEvidence],
        *, cache_key: str | None = None,
    ) -> tuple[float, ...]:
        """在**指定图**上测量留出误差（只读，不改变任何状态）。

        用于"配对比较"：同一批转移上，当前图 vs 某个历史世代快照的误差之差，
        才能把"这条生长带来的影响"和"换了一批经历带来的分布漂移"分开。

        ``cache_key`` 给出该图的**内容身份**（世代快照摘要）时，逐条预测按
        ``(快照摘要, 证据 id, 动作)`` 复用：图与证据都不可变，因此复用得到的
        预测与原计算逐位相同（判定语义不变），只是不再每条证据都新建一次子图。
        逐条之间显式让出（`_breathe`），使持锁最长时长降到"单条前向"。
        """
        values: list[float] = []
        for item in evidence:
            values.append(self._error_of(item, graph=graph, cache_key=cache_key))
            self._breathe()
        return tuple(values)

    def mean_error(self, evidence: Sequence[DNTransitionEvidence]) -> float:
        values = self.errors(evidence)
        if not values:
            raise DNGrowthError("no evidence to measure")
        return _mean(values)

    def _error_of(self, item: DNTransitionEvidence,
                  *, graph: DigitalNeuronGraph | None = None,
                  cache_key: str | None = None) -> float:
        prediction = (self._predict(item) if graph is None
                      else self._predict_on_graph(graph, item, cache_key=cache_key))
        if prediction is None:
            raise DNGrowthError(
                "dn forward abstained on an evidence transition; the error cannot "
                "be measured honestly")
        # Only the thread that opened this capture may append to it: the graph
        # lock is released between evidence items (`_breathe`), so the
        # degradation-precheck thread legitimately predicts on the same object
        # in that window.  Those predictions are not part of this candidate's
        # measurement and must never enter its captured rows.
        sink = self._raw_prediction_sink
        if (sink is not None
                and self._raw_prediction_sink_owner == threading.get_ident()):
            if (len(sink) >= CANDIDATE_EVIDENCE_MAX_ROWS
                    or len(prediction) > self._evidence_width_bound):
                raise DNGrowthError(
                    "candidate prediction capture exceeds bound: prediction width "
                    f"{len(prediction)} > declared bound {self._evidence_width_bound}")
            sink.append([float(value) for value in prediction])
        observed = observation_bucket_means(
            {str(index): value for index, value in enumerate(item.after)},
            len(prediction),
            dimensions=tuple(str(index) for index in range(len(item.after))),
        )
        # K1（§K）：声明的目标维上，目标换成"这一次产出被环境判成什么"（同一条
        # 闭式残差通路、同一批门；未声明监督时 `_target_value` 原样返回观察值）。
        # 聚合方式由**目标口径**决定（F3）：默认仍是"原始单位逐维求和"，与改动前
        # 逐位相同；换成逐维信息门时只累加"在这批证据上真的动过"的维（见
        # `growth_objective`）。维数与掩码不匹配时 `aggregate` 抛错，不截断、不补零。
        return self._objective.aggregate(
            [abs(self._target_value(item, index, observed[index]) - prediction[index])
             for index in range(len(prediction))])

    def _prediction_value(self, graph, result):
        """Bind predictions to declared output channels before caching/scoring."""
        if result is None:
            return None
        from .multi_output import output_channel_index
        expected = self._subgraph.shape.output_channels
        nodes = [graph.node(node_id) for node_id in result.output_node_ids]
        if (len(result.prediction) != expected or len(nodes) != expected
                or any(node is None for node in nodes)
                or tuple(output_channel_index(node) for node in nodes)
                != tuple(range(expected))):
            raise DNGrowthError("prediction output-channel identity differs from declared shape")
        return tuple(result.prediction)

    def _forward_on(self, subgraph: ComputeSubgraph, item: DNTransitionEvidence):
        """在给定子图上对一条证据前向：与生产前向**同一条**编码路径。"""
        inputs = dn_forward_input(
            item, self._subgraph.shape.input_dim,
            dimensions=self._observation_dimensions)
        if subgraph.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            return subgraph.predict_with_parameters(
                inputs, item.action_type, item.parameters)
        return subgraph.predict_with_action(inputs, item.action)

    def _predict_on_graph(
        self, graph: DigitalNeuronGraph, item: DNTransitionEvidence,
        *, cache_key: str | None = None,
    ) -> tuple[float, ...] | None:
        """在指定图上前向（用于配对比较；图是只读快照，可按内容身份缓存）。

        为什么需要缓存：退化预检**每一条真实转移**都要在"该世代提交前的图"上再前向
        一遍。不缓存时每条证据都要新建一个 `ComputeSubgraph` 并重新解析拓扑，实测
        ``_paired_degradation`` 单次 87 ms（其中 ``from_snapshot`` 39 ms、13 条前向
        45 ms），乘上每转移一次就是每 200 步约 18 s 的纯 CPU。缓存键包含**图的快照
        摘要**，因此换世代、换证据、换动作都会重新计算，**不会**返回过期预测。
        """
        key = None if cache_key is None else (
            cache_key, item.evidence_ref, item.action_cache_key())
        if key is not None:
            cached = self._snapshot_prediction_cache.get(key, _MISSING)
            if cached is not _MISSING:
                return cached  # type: ignore[return-value]
        subgraph = ComputeSubgraph(
            subject_id=self._subgraph.subject_id, shape=self._subgraph.shape)
        subgraph.adopt_graph(graph)
        result = self._forward_on(subgraph, item)
        value = self._prediction_value(graph, result)
        if key is not None:
            if len(self._snapshot_prediction_cache) >= MAX_PREDICTION_CACHE:
                self._snapshot_prediction_cache.clear()
                self._snapshot_graph_cache.clear()
            self._snapshot_prediction_cache[key] = value
        return value

    def _snapshot_graph(self, snapshot: GraphSnapshot) -> DigitalNeuronGraph:
        """按快照摘要缓存"提交前的图"实例（快照不可变，重建一次即可）。"""
        cached = self._snapshot_graph_cache.get(snapshot.snapshot_hash)
        if cached is not None:
            return cached
        if len(self._snapshot_graph_cache) >= MAX_SNAPSHOT_GRAPH_CACHE:
            self._snapshot_graph_cache.clear()
            self._snapshot_prediction_cache.clear()
        graph = DigitalNeuronGraph.from_snapshot(snapshot)
        self._snapshot_graph_cache[snapshot.snapshot_hash] = graph
        return graph

    def _predict(self, item: DNTransitionEvidence) -> tuple[float, ...] | None:
        """一次前向（带**逐维**结构版本缓存）。

        为什么按维缓存：一次残差修正只改**一个**输出节点（该输出节点的基与它那条
        直连边），因此只有预测向量的**那一维**会变（输出节点排序键是通道下标，见
        `multi_output.output_sort_key`）。若按"整图版本"缓存，每次提交都要把全部
        64 条证据、148 维重算一遍；按维缓存后，提交只让被改的那一维失效，其余
        147 维的预测直接复用。

        这一优化不改变任何判定语义：缓存键里带的是"该维最后一次变化时的版本号"，
        版本号只在**该维**真的被改写时递增，因此任何维的缓存命中都等价于"该维结构
        自那次计算以来未变"。
        """
        key = (item.evidence_ref, item.action_cache_key())
        cached = self._prediction_cache.get(key)
        if cached is not None:
            value, epochs = cached
            if value is None:
                return None
            if all(epochs[index] == self._dimension_epoch.get(index)
                   for index in range(len(value))):
                return value
        result = self._forward_on(self._subgraph, item)
        value = self._prediction_value(self._subgraph.graph, result)
        if len(self._prediction_cache) >= MAX_PREDICTION_CACHE:
            self._prediction_cache.clear()
        if value is None:
            self._prediction_cache[key] = (None, ())
            return None
        self._prediction_cache[key] = (
            value, tuple(self._dimension_epoch.get(index, 0)
                         for index in range(len(value))))
        return value

    def _invalidate_dimension(self, dimension: int) -> None:
        """只让**该维**的缓存失效（结构上只有这一维的预测会变）。"""
        self._dimension_epoch[dimension] = self._dimension_epoch.get(dimension, 0) + 1

    def _invalidate_predictions(self) -> None:
        """让**全部**维的缓存失效（回退/换图时必须用这个）。"""
        self._structure_epoch += 1
        self._prediction_cache.clear()
        self._health_cache.clear()
        for index in range(self._subgraph.shape.output_dim):
            self._dimension_epoch[index] = self._dimension_epoch.get(index, 0) + 1

    # -- 目标口径（F3）与结构健康轴（F2�?-------------------------------------
    @property
    def objective(self) -> ErrorObjective:
        """当前生效的目标聚合口径（默认：修复前的原始单位逐维求和）。"""
        return self._objective

    @property
    def paired_dimension_gate(self) -> bool:
        """是否启用**逐维配对**接受判据（默认 False ⇒ 修复前的判据逐位不变）。"""
        return self._paired_dimension_gate

    def dimension_errors(
        self, evidence: Sequence[DNTransitionEvidence], dimension: int,
    ) -> tuple[float, ...]:
        """**某一维**在每条证据上的绝对误差（与聚合口径的误差项同源）。

        与 `errors()` 的唯一区别：这里取单维而不是聚合。轻量——`_predict` 按
        （证据 id, 动作）缓存，且提交只会让**被改写的那一维**失效（见
        `_invalidate_dimension`），因此"提交前测一次、提交后再测一次"的第二次几乎
        全是缓存命中，只重算候选那一维。

        维号越界或前向弃权时**拒绝**（抛 `DNGrowthError`），不用 0 顶替。
        """
        width = self._subgraph.shape.output_dim
        if isinstance(dimension, bool) or not isinstance(dimension, int) \
                or not 0 <= dimension < width:
            raise DNGrowthError(f"dimension {dimension!r} is outside [0, {width})")
        values: list[float] = []
        for item in evidence:
            prediction = self._predict(item)
            if prediction is None or len(prediction) <= dimension:
                raise DNGrowthError(
                    "dn forward abstained (or returned a short vector) on an "
                    "evidence transition; a single-dimension error cannot be "
                    "measured honestly")
            observed = observation_bucket_means(
                {str(index): value for index, value in enumerate(item.after)},
                len(prediction),
                dimensions=tuple(str(index) for index in range(len(item.after))),
            )
            # K1（§K）：目标口径的唯一替换点（未声明监督时逐位等于旧行为）。
            values.append(abs(
                self._target_value(item, dimension, observed[dimension])
                - prediction[dimension]))
            self._breathe()
        return tuple(values)

    def dimension_predictions(
        self, evidence: Sequence[DNTransitionEvidence], dimension: int,
    ) -> tuple[float, ...]:
        """候选维在每条证据上的**预测值**（与 `dimension_errors` 同源同尺度）。

        存在的唯一理由：动作条件配对差分门需要"提交前 / 提交后"两个时刻的预测，
        才能在**差分**上判断结构是否真的改变了动作条件预测。前向弃权或维越界时
        拒绝（抛 `DNGrowthError`），绝不用 0 顶替。
        """
        width = self._subgraph.shape.output_dim
        if isinstance(dimension, bool) or not isinstance(dimension, int) \
                or not 0 <= dimension < width:
            raise DNGrowthError(f"dimension {dimension!r} is outside [0, {width})")
        values: list[float] = []
        for item in evidence:
            prediction = self._predict(item)
            if prediction is None or len(prediction) <= dimension:
                raise DNGrowthError(
                    "dn forward abstained (or returned a short vector) on an "
                    "evidence transition; a prediction cannot be measured honestly")
            values.append(float(prediction[dimension]))
            self._breathe()
        return tuple(values)

    def window_contract(self) -> dict[str, Any]:
        """本轮证据窗口的只读契约（不参与任何判定，仅供审计与失败闭合）。

        记录条数、时间范围、输入/输出维度、动作身份编号与摘要、尺度与误差口径。
        ``complete=False`` 表示窗口里有证据缺 before/action/after/evidence_ref 或
        （声明编码下）缺完整动作身份——调用方据此**不提议**。
        """
        shape = self._subgraph.shape
        items = tuple(self._evidence)
        declared = (getattr(shape, "action_encoding", None)
                    == ACTION_ENCODING_DECLARED_SCHEMA)
        complete = all(
            bool(item.before) and bool(item.after) and bool(item.evidence_ref)
            and bool(item.action)
            and (item.has_intent if declared else True)
            for item in items) if items else False
        indexes = [int(item.time_index) for item in items]
        keys = sorted({item.action_cache_key() for item in items})
        digest = hashlib.sha256("\x1f".join(keys).encode("utf-8")).hexdigest()
        verdicts = sum(1 for item in items if item.has_verdict)
        record = {
            "schema": "dn-growth-window-v1",
            "evidence_count": len(items),
            "time_first": min(indexes) if indexes else None,
            "time_last": max(indexes) if indexes else None,
            "input_dim": int(shape.input_dim),
            "output_dim": int(shape.output_dim),
            "action_encoding": getattr(shape, "action_encoding", None),
            "action_count": len(keys),
            "action_identity_digest": digest,
            "complete": bool(complete),
            "scale": "raw-observation-units",
            "error_metric": "sum_abs_per_transition_mean_over_holdout",
            "readout": getattr(shape, "output_readout", None),
        }
        if self._verdict_supervision is not None:
            # K1（§K）：只在声明了判定监督时出现（未声明的运行逐位不变）。它只报
            # 事实：窗口里有多少条带已声明判定、这一轮的目标维与是否在用。
            record["verdict_pairing"] = {
                "declared_verdicts": verdicts,
                "undeclared_verdicts": len(items) - verdicts,
                "supervision": self.verdict_supervision_report(),
            }
        if self._supervised_dimension_coverage is not None:
            # §Q：只在声明了维覆盖时出现（未声明的运行逐位不变）。这里只报**声明
            # 本身与顺序契约**（有界、常数大小）；逐轮的维账目在生长事件上
            # （`supervised_dimension_coverage`，与 `gated_diagnostics` 同一条纪律），
            # 因为窗口契约会随**每一条**决定落账。
            record["supervised_dimension_coverage"] = {
                "policy": self._supervised_dimension_coverage.to_dict(),
                "supervised_dimensions": [int(index)
                                          for index in self._supervised_dimensions],
                "scan_prefix": [int(index) for index in self._supervised_dimensions],
                "changes_any_gate": False,
                "changes_any_budget": False,
                "changes_any_weight": False,
            }
        if self._credit_target is not None:
            # §AI：只在声明了信用目标时出现（未声明的运行逐位不变）。只报**声明本身
            # 与顺序契约**（有界、常数大小）；逐轮的取值账目在生长事件上
            # （`credit_target`，与 §Q/§AG 同一条纪律）。
            record["credit_target"] = {
                "policy": self._credit_target.to_dict(),
                "dimension_name": self._credit_target.dimension_name,
                "dimension": (None if self._credit_dimension is None
                              else int(self._credit_dimension)),
                "scan_prefix": ([int(self._credit_dimension)]
                                if self._credit_dimension is not None else []),
                "carries_external_answer": False,
                "changes_any_gate": False,
                "changes_any_budget": False,
                "changes_any_weight": False,
            }
        return record

    def _observed_dimension(
        self, item: DNTransitionEvidence, dimension: int, output_width: int,
    ) -> float:
        observed = observation_bucket_means(
            {str(index): value for index, value in enumerate(item.after)},
            output_width,
            dimensions=tuple(str(index) for index in range(len(item.after))))
        # K1（§K）：目标口径的唯一替换点（未声明监督时逐位等于旧行为）。
        return self._target_value(item, dimension, float(observed[dimension]))

    def action_conditioned_paired_metrics(
        self,
        evidence: Sequence[DNTransitionEvidence],
        dimension: int,
        *,
        before_predictions: Sequence[float],
        after_predictions: Sequence[float],
    ) -> dict[str, Any]:
        """动作条件配对差分指标（只读；不改任何状态）。

        把证据按**同一/相近 before**分组，分组口径由 ``ActionConsequencePolicy``
        **版本化**给出（默认逐坐标容差最近邻；legacy 版本逐坐标 round 分桶）；
        组内取**动作身份不同**的成对样本，比较"after 差分"与"预测差分"：

        - ``obs_diff = after_i[d] - after_j[d]``；
        - ``pred_diff_before/after = pred_before/after_i[d] - pred_before/after_j[d]``；
        - 逐对 gain = ``|obs_diff - pred_diff_before| - |obs_diff - pred_diff_after|``。

        常数 basis 修正在 affine 读数下使 ``pred_diff_before == pred_diff_after``
        ⇒ 逐对 gain 恒为 0 ⇒ 门必拒。返回不参与判定的计数与摘要；判定在
        `action_conditioned_verdict` 里**只有一份实现**。
        """
        policy = self._action_consequence_policy
        if policy is None:
            raise DNGrowthError("action consequence policy is not enabled")
        items = tuple(evidence)
        width = self._subgraph.shape.output_dim
        if len(before_predictions) != len(items) or len(after_predictions) != len(items):
            raise DNGrowthError("paired metrics require one prediction per evidence item")
        # 非 finite 的预测不能进入差分门（失败闭合）：NaN/inf 的差分会让"改善超过
        # SE"这类比较失去意义，绝不用它蒙混通过。
        for value in tuple(before_predictions) + tuple(after_predictions):
            if not math.isfinite(float(value)):
                raise DNGrowthError(
                    "paired metrics require finite predictions; a non-finite "
                    "prediction cannot be compared honestly")
        groups = _paired_before_groups(items, policy)
        # **独立单位是 before 组，不是组内的成对样本**：同一 before 组里 i-j、i-k、
        # j-k 等配对共享 before 与成员，彼此相关，不能当作独立观测去算 SE（否则会
        # 把 SE 压小、把相关对的数量当成样本量）。因此逐对 gain 先在组内取均值，
        # 再对**独立的组均值**求 gain 与 SE；paired_groups 记录独立组数。
        group_gains: list[float] = []
        pair_gains: list[float] = []
        agree = 0
        directional = 0
        action_spread: list[float] = []
        for members in groups.values():
            if len(members) < 2:
                continue
            preds_in_group = [float(after_predictions[i]) for i in members]
            obs_in_group = [self._observed_dimension(items[i], dimension, width)
                            for i in members]
            if len(set(preds_in_group)) > 1:
                action_spread.append(max(preds_in_group) - min(preds_in_group))
            gains_this_group: list[float] = []
            obs_diffs: list[float] = []
            after_diffs: list[float] = []
            for left_pos in range(len(members)):
                for right_pos in range(left_pos + 1, len(members)):
                    i = members[left_pos]
                    j = members[right_pos]
                    if items[i].action_cache_key() == items[j].action_cache_key():
                        continue
                    obs_diff = obs_in_group[left_pos] - obs_in_group[right_pos]
                    before_diff = (float(before_predictions[i])
                                   - float(before_predictions[j]))
                    after_diff = (float(after_predictions[i])
                                  - float(after_predictions[j]))
                    gains_this_group.append(abs(obs_diff - before_diff)
                                            - abs(obs_diff - after_diff))
                    obs_diffs.append(obs_diff)
                    after_diffs.append(after_diff)
            if not gains_this_group:
                continue
            pair_gains.extend(gains_this_group)
            group_gains.append(_mean(gains_this_group))
            mean_obs = _mean(obs_diffs)
            # 方向一致同样按**独立组**汇总：组内平均 obs 差与平均 after 预测差同号。
            if abs(mean_obs) > 1e-12:
                directional += 1
                if (mean_obs > 0.0) == (_mean(after_diffs) > 0.0):
                    agree += 1
        gain = _mean(group_gains) if group_gains else 0.0
        se = _standard_error(group_gains)
        agreement = (agree / float(directional)) if directional else 0.0
        before_dim = len(tuple(items[0].before)) if items else 0
        bucket_sizes = [len(members) for members in groups.values()]
        singleton_buckets = sum(1 for size in bucket_sizes if size < 2)
        pairable_buckets = sum(1 for size in bucket_sizes if size >= 2)
        # 只读诊断（不参与任何判定，不改变 decimals/容差/SE/组数/分组规则）。分工：
        # - legacy 口径逐位复现旧诊断 schema v1（历史报告只读复算）；
        # - 历史 v1 容差口径逐位复现旧诊断 schema v2（representative-only，历史报告
        #   只读复算，绝不改写成 v2 complete-link 的描述）；
        # - 默认 v2 口径给出 schema v3 + complete-link 的 merge_rule/说明，足以在任意
        #   时刻复算同一分组（组内任意 pair <= 容差）。
        if policy.grouping_version == PAIRED_GROUPING_VERSION_LEGACY:
            diagnostics: dict[str, Any] = {
                "schema": "dn-paired-group-diagnostics-v1",
                "before_dim": before_dim,
                "before_buckets_total": len(groups),
                "before_bucket_singletons": singleton_buckets,
                "before_buckets_pairable": pairable_buckets,
                "before_buckets_with_differing_action_pairs": len(group_gains),
                "evidence_items": len(items),
                "max_theoretical_pairs_floor_n_over_2": len(items) // 2,
                "max_theoretical_groups_floor_n_over_2": len(items) // 2,
                "grouping_note": (
                    "groups are the exact per-coordinate rounded before vector "
                    f"({before_dim}-dim, round to {policy.before_decimals} decimals); "
                    "this is coordinate rounding, NOT semantic similarity, and it "
                    "uses the same before_decimals as the gate (unchanged)"),
            }
        elif policy.grouping_version == PAIRED_GROUPING_VERSION_TOLERANCE_V1:
            # 逐位冻结：v1 只与组代表比较，组内 pair 不保证 <= 容差。历史报告的
            # 诊断必须保持原样可复算，不能改写成 complete-link。
            diagnostics = {
                "schema": PAIRED_GROUP_DIAGNOSTICS_SCHEMA_TOLERANCE_V1,
                "grouping_version": policy.grouping_version,
                "grouping": (
                    "per-coordinate-absolute-tolerance-nearest-neighbor"),
                "tolerance_scope": "per-coordinate",
                "before_tolerance": policy.before_tolerance,
                "before_decimals": policy.before_decimals,
                "group_representative": "first-member",
                "merge_rule": "all-coordinates-within-tolerance-AND",
                "distance": "max-abs-per-coordinate",
                "recomputable": True,
                "before_dim": before_dim,
                "before_buckets_total": len(groups),
                "before_bucket_singletons": singleton_buckets,
                "before_buckets_pairable": pairable_buckets,
                "before_buckets_with_differing_action_pairs": len(group_gains),
                "evidence_items": len(items),
                "max_theoretical_pairs_floor_n_over_2": len(items) // 2,
                "max_theoretical_groups_floor_n_over_2": len(items) // 2,
                "grouping_note": (
                    "groups are formed by per-coordinate absolute tolerance "
                    f"(<= {policy.before_tolerance}) nearest-neighbor: a before joins "
                    "an existing group only if EVERY coordinate is within tolerance "
                    "of that group's first member, ties go to the earliest group, and "
                    "the rule never merges on a single coordinate (conservative AND); "
                    "this is coordinate proximity, NOT semantic similarity"),
            }
        else:
            diagnostics = {
                "schema": PAIRED_GROUP_DIAGNOSTICS_SCHEMA,
                "grouping_version": policy.grouping_version,
                "grouping": (
                    "per-coordinate-absolute-tolerance-complete-link"),
                "tolerance_scope": "per-coordinate",
                "before_tolerance": policy.before_tolerance,
                "before_decimals": policy.before_decimals,
                "group_representative": "first-member",
                "merge_rule": (
                    "all-coordinates-within-tolerance-of-every-member-AND"
                    "-all-pairs-within-tolerance"),
                "distance": "max-abs-per-coordinate",
                "recomputable": True,
                "before_dim": before_dim,
                "before_buckets_total": len(groups),
                "before_bucket_singletons": singleton_buckets,
                "before_buckets_pairable": pairable_buckets,
                "before_buckets_with_differing_action_pairs": len(group_gains),
                "evidence_items": len(items),
                "max_theoretical_pairs_floor_n_over_2": len(items) // 2,
                "max_theoretical_groups_floor_n_over_2": len(items) // 2,
                "grouping_note": (
                    "groups are formed by per-coordinate absolute tolerance "
                    f"(<= {policy.before_tolerance}) conservative complete-link: a "
                    "before joins an existing group only if EVERY coordinate is within "
                    "tolerance of EVERY member already in that group (not merely the "
                    "group's first member), so any two members are within tolerance "
                    "per coordinate; among eligible groups it picks the one whose "
                    "first-member representative is nearest (ties go to the earliest "
                    "group), and the rule never merges on a single coordinate "
                    "(conservative AND); this is coordinate proximity, NOT semantic "
                    "similarity"),
            }
        return {
            "paired_count": len(pair_gains),
            "paired_groups": len(group_gains),
            "paired_gain": gain,
            "paired_se": se,
            "directional_pairs": directional,
            "directional_agreement": agreement,
            "max_action_spread": max(action_spread) if action_spread else 0.0,
            "before_decimals": policy.before_decimals,
            "grouping_version": policy.grouping_version,
            "before_tolerance": policy.before_tolerance,
            "diagnostics": diagnostics,
        }

    def action_conditioned_verdict(self, metrics: Mapping[str, Any]) -> tuple[bool, str]:
        """动作条件配对差分门的**唯一**判定实现（预登记严格门，不是现场调参）。"""
        policy = self._action_consequence_policy
        if policy is None:
            raise DNGrowthError("action consequence policy is not enabled")
        if int(metrics.get("paired_count", 0)) < 1:
            return False, "action-consequence-no-paired-evidence"
        if int(metrics.get("paired_groups", 0)) < policy.min_paired_groups:
            return False, "action-consequence-too-few-paired-groups"
        gain = float(metrics.get("paired_gain", 0.0))
        se = float(metrics.get("paired_se", 0.0))
        if gain <= 0.0:
            return False, "action-consequence-no-directional-gain"
        if not gain > policy.se_multiplier * se:
            return False, "action-consequence-gain-below-se-multiplier"
        if float(metrics.get("directional_agreement", 0.0)) \
                < policy.min_directional_agreement:
            return False, "action-consequence-direction-disagreement"
        return True, "action-consequence-gate-passed"

    def action_consequence_coverage(self) -> dict[str, Any]:
        """动作条件配对覆盖的**只读预检**（不写状态、不参与判定、不训练）。

        用**实际** ``_split_window()`` 得到的 support/holdout（holdout 就是配对门真正
        测量的那一段），再用**同一份** :func:`_paired_before_groups` 分组；组内按
        ``action_cache_key``（完整动作身份）统计**不同身份**的个数。只回答"这个有界的
        当前窗口里，有多少个 before 组同时含至少两个不同动作身份"——即配对覆盖是否
        达到预登记 ``min_paired_groups``。

        **这不是**统计独立性、方向、gain 或学习的证明：覆盖足够只说明"可配对"，不说明
        差分方向 / 改善 / 学得到；覆盖不足只反映**当前窗口**，不证明永久不可达。空窗口
        与"同一 before 的重复同动作"都如实报 ``insufficient``，绝不调用
        ``action_conditioned_paired_metrics`` 去凑指标（也就不存在用虚拟 ``prediction=0``
        顶替的情形）。

        ``holdout_refs`` 与每个组的成员 refs / 身份键都是**真实引用**，足以就地复算同一
        分组；数据量以有界证据窗口（``MAX_EVIDENCE_WINDOW``）为上限。``status`` 取值：
        ``adequate`` / ``insufficient`` / ``not_applicable``（未启用动作后果策略）。
        """
        window, support, holdout = self._split_window()
        holdout_refs = [item.evidence_ref for item in holdout]
        policy = self._action_consequence_policy
        if policy is None:
            return {
                "schema": ACTION_CONSEQUENCE_COVERAGE_SCHEMA,
                "scope": "current-window-only",
                "status": "not_applicable",
                "reason": "action-consequence-policy-not-enabled",
                "policy": None,
                "window_count": len(window),
                "support_count": len(support),
                "holdout_count": len(holdout),
                "max_possible_groups": len(holdout) // 2,
                "before_groups_total": None,
                "groups_with_differing_action_identities": 0,
                "min_required_groups": None,
                "holdout_refs": holdout_refs,
                "groups": [],
                "statement": (
                    "not applicable: no action-consequence policy is enabled for "
                    "this instance; no grouping or coverage is computed"),
            }
        groups = _paired_before_groups(holdout, policy)
        group_records: list[dict[str, Any]] = []
        qualified = 0
        for representative, members in groups.items():
            identities: list[str] = []
            for index in members:
                key = holdout[index].action_cache_key()
                if key not in identities:
                    identities.append(key)
            differing = len(identities) > 1
            if differing:
                qualified += 1
            group_records.append({
                "representative": [float(value) for value in representative],
                "member_count": len(members),
                "distinct_action_identities": len(identities),
                "has_differing_action_identities": differing,
                "members": [
                    {
                        "holdout_index": index,
                        "evidence_ref": holdout[index].evidence_ref,
                        "action_cache_key": holdout[index].action_cache_key(),
                    }
                    for index in members
                ],
            })
        min_required = int(policy.min_paired_groups)
        if not window:
            status, reason = "insufficient", "empty-window"
        elif len(holdout) < 2:
            status, reason = "insufficient", "holdout-too-small"
        elif qualified == 0:
            status, reason = (
                "insufficient", "no-group-with-differing-action-identities")
        elif qualified < min_required:
            status, reason = (
                "insufficient", "too-few-groups-with-differing-action-identities")
        else:
            status, reason = (
                "adequate", "enough-groups-with-differing-action-identities")
        return {
            "schema": ACTION_CONSEQUENCE_COVERAGE_SCHEMA,
            "scope": "current-window-only",
            "status": status,
            "reason": reason,
            "policy": policy.to_dict(),
            "window_count": len(window),
            "support_count": len(support),
            "holdout_count": len(holdout),
            "max_possible_groups": len(holdout) // 2,
            "before_groups_total": len(groups),
            "groups_with_differing_action_identities": qualified,
            "min_required_groups": min_required,
            "holdout_refs": holdout_refs,
            "groups": group_records,
            "statement": (
                "current-window-only pairing coverage: counts before-groups that "
                "contain at least two distinct complete action identities. This does "
                "NOT establish statistical independence, prediction direction, gain, "
                "or learning; an insufficient count reflects only this bounded "
                "window and does NOT prove permanent unreachability"),
        }

    def _acceptance_verdict(
        self,
        improvements: Sequence[float],
        standard_error: float,
        fraction: float,
        dimension_paired: tuple[Sequence[float], Sequence[float]] | None,
    ) -> tuple[bool, str, dict[str, float | None]]:
        """本次接受的**唯一**判定实现（`evaluate` 与 `evaluate_hidden` 共用，不复制）。

        ``dimension_paired`` = ``(该维提交前的逐条误差, 提交后的逐条误差)``；
        判据未启用时为 ``None``。

        **默认（未启用）**：修复前的判据
        ``mean(improvements) > standard_error 且 fraction >= 2/3``，逐位不变。

        **启用后**（三条同时成立）：

        1. ``gain > se``：候选**自己那一维**的**配对**改善超过**配对差自己的**标准误
           —— 这才是"我修的那样东西确实变好了"；用配对差自己的离散度，而不是复用
           总账的 SE（两者数值不同，混用会把"这一维修好了"淹没在 148 维的抖动里）；
        2. ``mean(improvements) >= -standard_error``：**总账不得被显著拖差**
           —— 这条是守卫，专门堵"用一维的好处掩盖整体退化"；
        3. ``fraction >= 2/3``：逐条改善占比的下限继续保留。

        **这不是放松**：判据**多**了一个检验（而不是把任何阈值调小），总账继续被检查。
        """
        total_mean = _mean(improvements)
        min_effect_size = (None if self._acceptance_effect_policy is None
                           else self._acceptance_effect_policy.min_effect_size)
        if not self._paired_dimension_gate or dimension_paired is None:
            # 未启用配对判据时最小效应量**不参与**（构造器已拒绝这种配置组合），
            # 这里再显式传 None，保证"判据的唯一实现"里没有第二条隐含分支。
            return acceptance_verdict(
                paired_dimension=False, total_mean=total_mean,
                standard_error=standard_error, fraction=fraction,
                paired_gain=None, paired_se=None, min_effect_size=None)
        before, after = dimension_paired
        paired = [float(before[index]) - float(after[index])
                  for index in range(len(before))]
        gain = _mean(paired) if paired else 0.0
        paired_se = _standard_error(paired)
        return acceptance_verdict(
            paired_dimension=True, total_mean=total_mean,
            standard_error=standard_error, fraction=fraction,
            paired_gain=gain, paired_se=paired_se,
            min_effect_size=min_effect_size)

    def pin_objective(self, support: Sequence[DNTransitionEvidence]) -> ErrorObjective:
        """用 **support** 钉住这一轮的目标口径，并返回它。

        **只在 support 上估计**：holdout 的数值不得参与口径的确定（与 `propose`
        现有纪律一致——holdout 只以标记形式进入提议）。取的是**分桶后**的量，
        与 `_error_of` 里误差项的表示完全对齐（生产 148 维下分桶是 1:1，两者相同）。

        为什么必须"钉住"而不是每次调用现算：一轮生长里的 `error_before` 与
        `error_after` 必须落在**同一份**掩码上，否则"改善量"会被口径变化污染。
        """
        if self._objective.version != OBJECTIVE_VERSION_INFO_GATE:
            return self._objective
        items = tuple(support)
        if not items:
            raise DNGrowthError(
                "the information-gate objective needs support evidence to pin its "
                "mask; refusing to measure with an unpinned objective")
        width = self._subgraph.shape.output_dim
        sources, targets = [], []
        for item in items:
            sources.append(observation_bucket_means(
                {str(index): value for index, value in enumerate(item.before)},
                width,
                dimensions=tuple(str(index) for index in range(len(item.before)))))
            raw_target = observation_bucket_means(
                {str(index): value for index, value in enumerate(item.after)},
                width,
                dimensions=tuple(str(index) for index in range(len(item.after))))
            # K1（§K）：掩码与误差必须落在**同一个目标**上；声明监督时目标维上取的
            # 就是监督值（未声明时逐位等于 raw_target ⇒ 旧口径不变）。
            targets.append(tuple(
                self._target_value(item, index, raw_target[index])
                for index in range(width)))
        self._objective = information_gate_objective(sources, targets)
        return self._objective

    def _pin_verdict_supervision(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> None:
        """钉住这一轮的**监督是否在用**（K1；未声明策略时是空操作）。

        规则（失败闭合，只有一个条件）：声明了监督策略时，**整窗**（support + holdout
        都在内，它们来自同一个有界证据窗口）每一条转移都必须带着**已声明**的判定；
        缺一条就**这一轮不用监督**，并记稳定原因码。绝不把两种目标口径混在同一轮里
        （那会让 `error_before` / `error_after` 落在两个不同的目标上，"改善量"就成了
        口径变化的产物），也绝不把"缺判定的那一条"悄悄丢掉（那会静默改变证据集合）。
        """
        if self._verdict_supervision is None:
            self._verdict_supervision_active = None
            self._verdict_supervision_reason = None
            return
        items = tuple(evidence)
        missing = [item.evidence_ref for item in items if not item.has_verdict]
        if missing:
            self._verdict_supervision_active = False
            self._verdict_supervision_reason = (
                "verdict-supervision-window-incomplete: "
                f"{len(missing)} of {len(items)} transitions carry no declared "
                f"verdict (first: {missing[0]!r}); the round is refused instead of "
                "mixing supervised and unsupervised targets")
            return
        self._verdict_supervision_active = True
        self._verdict_supervision_reason = None

    def _supervised_target(self, item: DNTransitionEvidence, dimension: int) -> float | None:
        """这一轮在**这一维**上的监督目标值，或 ``None``（该维不受监督 / 未声明的判定）。

        目标 = "这一维自己指示的那个判定**真的发生了**" ⇒ ``1.0`` / ``0.0``。判定
        是环境验证器自己给出的三值，值域与观察指示维同一个单位区间。

        **§AD：声明了时间线时，判定只走时间线** —— 判定 token 由
        `_timeline_verdict_for` 按 ``time_index`` 从时间线读出（帧里的判定维**不进
        这里**）；读不出来（不在时间线里 / 没有已声明判定）⇒ 返回 ``None``：那一条
        **不受监督**，绝不拿帧维或邻近的行顶替。未声明时间线时逐位等于修复前
        （读证据自己的字段）。

        **§AG：声明了教学通道（E2）时这里永不接受判定**（第一行早退）：判定只当门
        （`gate` 只有两个字符串取值），它的任何数值形式都不进目标口径。这不是"配置上
        恰好互斥"——`__init__` 拒绝两者同开，这里再加一条**代码级**的保证，使这条
        性质无法被未来的接线绕过。

        **§AI：声明了信用目标时**，**产出维**（她自己产出的符号维）上的目标是"她
        那一次产出的**已声明取值**"（从她自己的自观察读；见 `_credit_target_value`），
        而且**只在 E2 的 gate = open 的那一条上**成立。它排在 E2 早退**之前**，因为
        它**返回的永远不是判定**：取值来自自观察通道，与判定 token、1.0/0.0 指示值
        无关（单测钉住这条）。gate ≠ open / 读不出"她产出了一个已声明符号" ⇒ 返回
        ``None``（那一条的目标回到观察值），原因码逐轮落账，**绝不猜、绝不顶替**。
        """
        if self._credit_target is not None \
                and dimension == self._credit_dimension:
            value, _reason = self._credit_target_value(item)
            return value
        if self._teaching_modulator is not None:
            # E2 在场 ⇒ 判定**不是**目标（只当门）；绝不返回 1.0/0.0。
            return None
        if self._verdict_supervision_active is not True:
            return None
        token = self._verdict_targets.get(dimension)
        if token is None:
            return None
        verdict = (self._timeline_verdict_for(item) if self._timeline is not None
                   else (item.verdict or None))
        if not verdict:
            return None
        return (VERDICT_SUPERVISION_INDICATOR_ON if verdict == token
                else VERDICT_SUPERVISION_INDICATOR_OFF)

    # -- §AI：信用目标（只读；目标口径与维序的唯一落点） ----------------------
    def credit_target(self) -> CreditTargetPolicy | None:
        """当前生效的信用目标声明（``None`` = 关闭，目标口径与维序逐位不变）。"""
        return self._credit_target

    @property
    def credit_dimension(self) -> int | None:
        """声明的产出维（解析出来的**输出维下标**；未声明时为 ``None``）。"""
        return self._credit_dimension

    def _credit_target_value(
        self, item: DNTransitionEvidence,
    ) -> tuple[float | None, str | None]:
        """这一条上"**她自己那一次产出的已声明取值**"，或 ``(None, 原因码)``。

        读法（**唯一一份实现**，全部来自她自己的观察帧，**不引任何外部量**）：

        1. 门 = **E2 的 gate**（`TeachingModulatorPolicy.gate_for(item.verdict)`）；
           ≠ ``open`` ⇒ ``(None, "gate-withheld")`` —— 这一次经历不被记学分；
        2. 取值 = **这一条转移自己的观察帧**里**产出维**的值（`item.after[dimension]`）。
           它就是自观察通道声明的"最近一次耐久产出的**声明符号身份值**"；
        3. 取值域按**编码合同的声明**判读（不是自造的阈值）：``> 0.0`` = 她产出了一个
           **已声明符号**；``0.0`` = 那个码位不在声明的产出符号域里；``-1.0`` = 声明
           空值（没有产出）；非有限数一律拒绝。

        读不出"她产出了一个已声明符号"时**失败闭合**：返回 ``None`` + 稳定原因码，
        那一条的目标回到观察值。**它返回的永远不是判定**：判定 token / 1.0/0.0 指示值
        一个都不读（§AG 的代码级保证不变）。
        """
        if self._credit_target is None or self._credit_dimension is None:
            return None, None
        modulator = self._teaching_modulator
        if modulator is None:
            # 构造器已经拒绝这种组合（门只有一个来源）；这里如实失败闭合。
            return None, "gate-withheld"
        gate, _gate_reason = modulator.gate_for(item.verdict)
        if gate != TEACHING_MODULATOR_GATE_OPEN:
            return None, "gate-withheld"
        values = tuple(item.after)
        index = int(self._credit_dimension)
        if index >= len(values):
            return None, "production-dimension-unavailable"
        value = float(values[index])
        if not math.isfinite(value):
            return None, "production-not-finite"
        if value == CREDIT_TARGET_ABSENT_VALUE:
            return None, "no-production"
        if not value > CREDIT_TARGET_OUTSIDE_VALUE:
            return None, "production-outside-declared-domain"
        return value, None

    def _credit_note_gate_refusal(self, gate_reason: str | None) -> None:
        """门这一条不开的**E2 自己的**原因码（只记账；不改任何判定）。"""
        record = self._credit_current_round
        if record is None:
            return
        key = str(gate_reason or "mapped-withhold")
        histogram = record["gate_refusals"]
        histogram[key] = int(histogram.get(key, 0)) + 1

    def _pin_credit_target(self, evidence: Sequence[DNTransitionEvidence]) -> None:
        """钉住这一轮的信用目标逐条取值（只读落账；未声明时是空操作）。

        与 `_pin_verdict_supervision` 同一条纪律：**一轮一份**记录，把"这一轮里
        每一条经历的目标值 / 它为什么没被替换"逐条写下来，使判据 ②（目标值逐条
        等于她自己那次产出）**可复算**，而不是只能从"这一轮没有事件"去猜。
        **它不参与任何判定**：取值就是 `_credit_target_value` 的返回值（纯函数）。
        """
        if self._credit_target is None:
            self._credit_current_round = None
            return
        items = tuple(evidence)
        record: dict[str, Any] = {
            "schema": CREDIT_TARGET_FACT_SCHEMA,
            "round": len(self._credit_rounds) + 1,
            "support_size": len(items),
            "dimension": None if self._credit_dimension is None
            else int(self._credit_dimension),
            "gate_open_rows": 0,
            "gate_withheld_rows": 0,
            "applied_rows": 0,
            "refused_rows": 0,
            "refusals": {},
            "gate_refusals": {},
            "evidence_refs": [],
            "target_values": [],
            "target_value_digest": None,
            "dimension_outcome": None,
            "dimension_outcome_family": None,
        }
        self._credit_current_round = record
        self._credit_rounds.append(record)
        if len(self._credit_rounds) > 32:
            del self._credit_rounds[:len(self._credit_rounds) - 32]
        values: list[float | None] = []
        digests: list[str] = []
        refs: list[str] = []
        for item in items:
            refs.append(str(item.evidence_ref))
            modulator = self._teaching_modulator
            gate, gate_reason = (None, None) if modulator is None else (
                modulator.gate_for(item.verdict))
            if gate == TEACHING_MODULATOR_GATE_OPEN:
                record["gate_open_rows"] = int(record["gate_open_rows"]) + 1
            else:
                record["gate_withheld_rows"] = int(record["gate_withheld_rows"]) + 1
                key = str(gate_reason or "mapped-withhold")
                histogram = record["gate_refusals"]
                histogram[key] = int(histogram.get(key, 0)) + 1
            value, reason = self._credit_target_value(item)
            if value is None:
                record["refused_rows"] = int(record["refused_rows"]) + 1
                histogram = record["refusals"]
                histogram[str(reason)] = int(histogram.get(str(reason), 0)) + 1
                values.append(None)
                digests.append(f"{item.evidence_ref}:none:{reason}")
            else:
                record["applied_rows"] = int(record["applied_rows"]) + 1
                values.append(value)
                digests.append(f"{item.evidence_ref}:{value!r}")
        record["evidence_refs"] = refs
        record["target_values"] = values
        record["target_value_digest"] = hashlib.sha256(
            "\x1f".join(digests).encode("utf-8")).hexdigest()

    def credit_target_report(self) -> dict[str, Any] | None:
        """信用目标的**只读**报告（未声明时为 ``None``；不写事件、不写账本）。

        逐轮给出：声明的产出维（维名 + 解析出的**输出维下标**）、这一轮的
        gate 开/闭行数、**每一条经历上实际使用的目标值**（或它为什么没被替换）、
        以及产出维在这一轮**为什么被写/没被写**（原因码取值域 = §Q 同一份闭集）。
        它只描述目标口径与维序，不含任何权重/门/判据/预算。
        """
        if self._credit_target is None:
            return None
        modulator = self._teaching_modulator
        return {
            "schema": CREDIT_TARGET_SCHEMA,
            "version": CREDIT_TARGET_VERSION,
            "policy": self._credit_target.to_dict(),
            "dimension_name": self._credit_target.dimension_name,
            "dimension": (None if self._credit_dimension is None
                          else int(self._credit_dimension)),
            "gate_source": {
                "policy": "E2-teaching-modulator",
                "mapping": None if modulator is None else modulator.mapping,
                "gate_values": list(TEACHING_MODULATOR_GATE_VALUES),
                "gate_rule": ("VERIFIED/FAILED -> open, INCONCLUSIVE/undeclared -> "
                              "withhold under the arm's declared mapping "
                              "(decisive)"),
                "verdict_never_a_target": True,
            },
            "column_source": "E1-eligibility-tag (c in tag(t)); unchanged",
            "reachability": {
                "mechanism": "the EXISTING priority prefix (scan order + unified "
                             "sort key); orders candidates only",
                "scan_prefix": [int(self._credit_dimension)]
                if self._credit_dimension is not None else [],
                "changes_any_budget": False,
                "changes_any_gate": False,
            },
            "rounds": [dict(round_) for round_ in self._credit_rounds],
            "round_count": len(self._credit_rounds),
            "carries_external_answer": False,
            "changes_any_gate": False,
            "changes_any_criterion": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }

    def _credit_dimension_scan_prefix(self) -> tuple[int, ...]:
        """声明的产出维占**扫描顺序**的优先前缀（未声明时是空元组）。"""
        if self._credit_target is None or self._credit_dimension is None:
            return ()
        return (int(self._credit_dimension),)

    def _credit_dimension_tier(self, candidate: Any) -> int:
        """候选的**产出维 tier**（``0`` = 候选的输出维就是声明的产出维，否则 ``1``）。

        与 §Q 的 `_supervised_dimension_tier` 同一条纪律：只按候选自带的维号分档，
        不读数据、不做任何猜测；未声明时**不被调用**。
        """
        dimension = getattr(candidate, "dimension", None)
        if dimension is None or self._credit_dimension is None:
            return 1
        return 0 if int(dimension) == int(self._credit_dimension) else 1

    def _note_credit_dimension_visit(self) -> None:
        """产出维被扫到一次（只记账；不参与任何判定）。"""
        record = self._credit_current_round
        if record is None:
            return
        visits = record.get("dimension_visits")
        record["dimension_visits"] = int(visits or 0) + 1

    def _note_credit_dimension_outcome(self, code: str, family: str) -> None:
        """产出维这一轮的**第一条**结果码（只记账；取值域 = §Q 同一份闭集）。"""
        record = self._credit_current_round
        if record is None:
            return
        if record.get("dimension_outcome") is None:
            record["dimension_outcome"] = str(code)
            record["dimension_outcome_family"] = str(family)

    # -- §AD：时间线回读（只读；**不喂给任何学习路径**，不在决策路径上） --------
    def timeline_facts(self) -> tuple[dict[str, Any], ...]:
        """本条通道**自己已有的窗口** → 时间线条目（只读、可逐字复算）。

        时间线是**位置索引**：每个条目由它自己的 ``time_index`` 定位，判定来自**环境
        验证器自己**的三值（证据对象上逐字带着的那个字段），没有判定就是 ``None``。
        窗口本身就是有界窗口（``MAX_EVIDENCE_WINDOW``），因此时间线**有界**。
        """
        return timeline_entries(tuple(
            {"time_index": int(item.time_index),
             "episode_ref": f"episode:{item.evidence_ref}",
             "decision_frame_id": item.task_frame_id or None,
             "verdict": item.verdict or None,
             "verdict_fact_index": item.verdict_fact_index,
             "object_token": item.object_token or None,
             "tag_size": None}
            for item in sorted(self._evidence, key=lambda row: row.time_index)))

    def timeline_last_verdict_before(self, time_index: int) -> dict[str, Any]:
        """**回读①**："上一次的判定是什么"（严格小于 ``t`` 的最近一条）。

        失败闭合：``t`` 不在时间线里 / 没有更早的条目 / 那一条没有已声明判定 ⇒
        返回"没有可核的事实"（``verdict=None`` + 稳定原因码），**不补、不猜、不用
        别的行顶替**。这是**只读**查询：它不参与任何判定、不喂给任何学习路径。
        """
        answer = timeline_last_verdict(self.timeline_facts(), int(time_index))
        self._note_timeline_readback(answer.get("refusal"))
        return answer

    def timeline_window_before(self, time_index: int, steps: int) -> dict[str, Any]:
        """**回读②**："N 步之前发生了什么"（窗口 ``[t-N, t)``，``N ≤ 64``）。

        ``N`` 的上界**复用**已声明的 ``MAX_EVIDENCE_WINDOW``（不新增数值）。失败
        闭合：``t`` 不在时间线里 / 窗口里的条目不足 ``N`` ⇒ "没有可核的事实"，
        **不补、不猜、不用别的行顶替**。只读查询，不参与任何判定。
        """
        answer = timeline_window(self.timeline_facts(), int(time_index), int(steps))
        self._note_timeline_readback(answer.get("refusal"))
        return answer

    def _note_timeline_readback(self, refusal: Any) -> None:
        """回读的**逐条落账**（只读计数；只记事实，不做任何判定）。"""
        self._timeline_verdict_readbacks += 1
        if isinstance(refusal, str) and refusal:
            self._timeline_refusals[refusal] = (
                self._timeline_refusals.get(refusal, 0) + 1)

    def _timeline_verdict_for(self, item: DNTransitionEvidence) -> str | None:
        """这一条转移在**时间线**上的判定（按 ``time_index`` 位置读），或 ``None``。

        **失败闭合**：这一条不在时间线里 ⇒ ``None``（那一条不进门控、不落账为
        "已对齐"）。它**不读帧里的判定维** —— 帧维是**只读事实**，不是"本条的判定"。
        """
        verdicts = {int(entry["time_index"]): entry["verdict"]
                    for entry in self.timeline_facts()}
        return verdicts.get(int(item.time_index))

    def _timeline_alignment(self, evidence: Sequence[DNTransitionEvidence]) -> dict[str, Any]:
        """逐轮**在线自检**：`verdict_alignment_ok` + `frame_verdict_lag` 直方图。

        - ``verdict_alignment_ok``：时间线读出的判定 == **判定证据自己落账的判定**
          （两者都取不到时如实记 ``None``，**不并进分母**）；
        - ``frame_verdict_lag``：帧自报的判定序号与本条 ``time_index`` 的差（由运行时
          从环境自己的位置事实复算后逐条带在证据上）；没有可核事实的那条**单独计数**。

        它**只记账**：不参与任何判定、不改任何门/判据/权重，也不喂给任何学习路径。
        """
        items = tuple(evidence)
        entries = self.timeline_facts()
        timeline = {int(entry["time_index"]): entry["verdict"]
                    for entry in entries}
        aligned = 0
        mismatched = 0
        unresolved = 0
        lags: list[int | None] = []
        for item in items:
            recorded = item.verdict or None
            read_back = timeline.get(int(item.time_index))
            if recorded is None and read_back is None:
                unresolved += 1
            elif recorded is not None and read_back is not None and recorded == read_back:
                aligned += 1
            else:
                mismatched += 1
            lags.append(item.frame_verdict_lag)
        # 两个**回读 API** 每轮各跑一次（就**最新**的那条位置）：①"上一次的判定是什么"
        # ②"N 步之前发生了什么"（N = 已声明的 `MAX_EVIDENCE_WINDOW`）。它们的失败
        # （窗口不足 N / 位置不在时间线里）如实进 `readback_refusals`，绝不补、不猜。
        if entries:
            latest = int(entries[-1]["time_index"])
            self._note_timeline_readback(
                timeline_last_verdict(entries, latest).get("refusal"))
            self._note_timeline_readback(
                timeline_window(entries, latest,
                                int(MAX_EVIDENCE_WINDOW)).get("refusal"))
        report = {
            "schema": TIMELINE_ALIGNMENT_SCHEMA,
            "policy": None if self._timeline is None else self._timeline.to_dict(),
            "items": len(items),
            "verdict_alignment_ok": aligned,
            "verdict_mismatched": mismatched,
            "verdict_unresolved": unresolved,
            "verdict_alignment_rate": (
                None if (aligned + mismatched) == 0
                else aligned / (aligned + mismatched)),
            "frame_verdict_lag": timeline_lag_histogram(lags),
            "readbacks": int(self._timeline_verdict_readbacks),
            "readback_refusals": dict(sorted(self._timeline_refusals.items())),
            "changes_any_gate": False,
            "changes_any_weight": False,
        }
        if self._timeline is not None:
            self._timeline_alignment_report.append(report)
            del self._timeline_alignment_report[:-32]
        return report

    def timeline_report(self) -> dict[str, Any] | None:
        """§AD 的**只读**汇总（未声明时间线时为 ``None``：报告里连键都不出现）。"""
        if self._timeline is None:
            return None
        latest = (self._timeline_alignment_report[-1]
                  if self._timeline_alignment_report else None)
        return {
            "schema": TIMELINE_ALIGNMENT_SCHEMA,
            "policy": self._timeline.to_dict(),
            "rounds": len(self._timeline_alignment_report),
            "latest": latest,
            "readbacks": int(self._timeline_verdict_readbacks),
            "readback_refusals": dict(sorted(self._timeline_refusals.items())),
            "is_read_only": True,
        }

    # -- §AE：对象身份（只读；**不喂给任何学习路径**，不在决策路径上） -----------
    def _object_identity_alignment(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> dict[str, Any]:
        """逐轮**在线自检**：三条判据里**这条通道自己看得到**的那两条。

        * **同一性**：同一道题（题内容身份）出现多次 ⇒ 令牌必须相同
          （不同 ⇒ ``identity_conflicts`` +1，**如实计数**，绝不掩盖）；
        * **可分性**：两道**不同**的题给出同一个令牌 ⇒ ``token_collisions`` +1；
        * **失败闭合**：这一条没有可核的令牌（帧/范围读不出来）⇒ 单独计数
          ``tokens_without_extent``，**绝不并进**上面两条的分子分母。

        **不漂移**那条判据要的是**块**本身，而这条通道只拿到令牌（块的摘要）——
        它由运行时按**唯一**实现算好后逐字带在证据上，因此**不漂移**的在线版本在
        运行时侧（`_dn_object_identity_report`）如实记账；这里**不猜一个块**。
        本方法**只记账**：不参与任何判定、不改任何门/判据/权重，也不喂给任何学习路径。
        """
        items = tuple(evidence)
        present = 0
        without = 0
        for item in items:
            token = item.object_token or ""
            digest = item.problem or ""
            if not token:
                without += 1
                continue
            present += 1
            if not digest:
                continue
            known = self._object_identity_digest_tokens.get(digest)
            if known is None:
                self._object_identity_digest_tokens[digest] = token
            elif known != token:
                self._object_identity_conflicts += 1
            if any(other_token == token and other != digest
                   for other, other_token in self._object_identity_digest_tokens.items()):
                self._object_identity_collisions += 1
        while len(self._object_identity_digest_tokens) > MAX_EVIDENCE_WINDOW:
            self._object_identity_digest_tokens.pop(
                next(iter(self._object_identity_digest_tokens)), None)
        report = {
            "schema": OBJECT_IDENTITY_FACT_SCHEMA,
            "items": len(items),
            "tokens_present": present,
            "tokens_without_extent": without,
            "identity_conflicts": int(self._object_identity_conflicts),
            "token_collisions": int(self._object_identity_collisions),
            "distinct_problems": len(self._object_identity_digest_tokens),
            "block_drifts": None,
            "block_drifts_source": (
                "runtime-side (this channel holds the token, not the block)"),
            "changes_any_gate": False,
            "changes_any_weight": False,
            "feeds_no_learning_path": True,
        }
        if self._object_identity is not None:
            self._object_identity_report_rows.append(report)
            del self._object_identity_report_rows[:-32]
        return report

    def object_identity_report(self) -> dict[str, Any] | None:
        """§AE 的**只读**汇总（未声明对象身份时为 ``None``：报告里连键都不出现）。"""
        if self._object_identity is None:
            return None
        latest = (self._object_identity_report_rows[-1]
                  if self._object_identity_report_rows else None)
        return {
            "schema": OBJECT_IDENTITY_FACT_SCHEMA,
            "policy": self._object_identity.to_dict(),
            "rounds": len(self._object_identity_report_rows),
            "latest": latest,
            "is_read_only": True,
            "feeds_no_learning_path": True,
        }

    # -- §AF：资格痕迹（tag；**派生物**，只在生长线程算，**不在决策路径上**） ------
    def _eligibility_causal_coordinates(self) -> tuple[int, ...]:
        """声明的任务内容坐标（**缓存**；失败闭合时给空集 + 稳定原因码）。

        坐标集是"声明的任务内容维名 → fed 坐标"的纯函数（**同一个**分桶实现
        `_observation_bucket_index`）。维名不在本通道声明的观察维序里 ⇒ 抛错（宁可
        拒绝，也不给一个"看起来对"的坐标集）。
        """
        if self._eligibility_causal is None:
            self._eligibility_causal = declared_task_content_coordinates(
                content_dimensions=self._eligibility_content_dimensions,
                dimension_names=self._observation_dimensions,
                width=int(self._subgraph.shape.input_dim))
        return self._eligibility_causal

    def eligibility_tag_columns(self) -> dict[str, Any]:
        """本实例的 tag 坐标块（**只读**；未声明内容块时为失败闭合）。"""
        if not self._eligibility_content_dimensions:
            return {"source": "no-declared-task-content-block",
                    "coordinates": [], "count": 0}
        return {"source": self._eligibility_causal_source,
                "coordinates": [int(value)
                                for value in self._eligibility_causal_coordinates()],
                "count": len(self._eligibility_causal_coordinates())}

    def _eligibility_tag_fact(
        self, item: DNTransitionEvidence,
        previous: DNTransitionEvidence | None,
    ) -> dict[str, Any]:
        """**一条转移**的 tag 事实（纯函数；读不出来 ⇒ 失败闭合 + 稳定原因码）。

        规则写死在 §Z §3.1：``tag = Live(决策帧 vs 上一个决策帧) ∩ 声明任务内容维``。
        读不出来（没有上一个决策帧 / 决策帧坐标读不出 / 没有声明内容块）⇒
        ``size = None`` + 原因码，**绝不补一个尺寸、绝不用邻近的帧顶替**。
        """
        row: dict[str, Any] = {
            "time_index": int(item.time_index),
            "tag_size": None,
            "columns": (),
            "refusal": None,
        }
        if previous is None:
            row["refusal"] = "no-previous-decision-frame"
            return row
        if not self._eligibility_content_dimensions:
            row["refusal"] = "no-declared-task-content-block"
            return row
        try:
            causal = self._eligibility_causal_coordinates()
            current = self._fed_vector(item)
            before = self._fed_vector(previous)
            # `support(c)` 按 fed 坐标给：观察区 = 该桶的已观察维数（**同一个**分桶
            # 规则），动作码区（c >= input_dim）**没有观察支撑** ⇒ 记 0。动作码区本来
            # 也不进 Causal，因此这两件事都只是把口径写完整，不改任何一条 tag。
            shape = self._subgraph.shape
            counts = declared_bucket_support(
                len(tuple(item.before)), int(shape.input_dim)) + (
                (0,) * int(getattr(shape, "action_channels", 0)))
            tag = eligibility_tag(current=current, previous=before,
                                  causal_coordinates=causal, support=counts)
        except Exception:  # noqa: BLE001 - 读不出来就如实记，绝不猜一个 tag
            row["refusal"] = "frame-values-unreadable"
            return row
        row["tag_size"] = len(tag)
        row["columns"] = tuple(int(value) for value in tag)
        return row

    def _eligibility_predecessor_for(
        self, items: Sequence[DNTransitionEvidence],
    ) -> DNTransitionEvidence | None:
        """``items`` 里**最旧那条**的上一条（窗口挤出时留下的那一条），或 ``None``。

        只在"它确实是紧邻的上一条"时返回（中间还夹着别的证据 ⇒ 如实返回 ``None``，
        绝不拿更早的那条顶替）。
        """
        if not items:
            return None
        first = int(items[0].time_index)
        candidate = self._eligibility_predecessor
        if candidate is None or int(candidate.time_index) >= first:
            return None
        if any(int(item.time_index) > int(candidate.time_index)
               and int(item.time_index) < first for item in self._evidence):
            return None
        return candidate

    def _eligibility_note_round(
        self, items: Sequence[DNTransitionEvidence], *,
        predecessor: DNTransitionEvidence | None = None,
        row_set: str = "evidence-window",
    ) -> dict[str, Any]:
        """**逐轮只读落账**（§Z §3.3 的三项）：尺寸直方图 / 来源码 / 失败闭合计数。

        它在**生长线程**里被调用（`grow()` 的入口与门控族的列入口），**只算不选**：
        一个候选都不改、一个门都不碰。返回这一轮的记录（同时进有界账本）。
        """
        rows: list[dict[str, Any]] = []
        refusals: dict[str, int] = {}
        sizes: list[int] = []
        empty = 0
        allowed: set[int] = set()
        previous = predecessor
        for item in items:
            row = self._eligibility_tag_fact(item, previous)
            previous = item
            rows.append(row)
            if row["tag_size"] is None:
                code = str(row["refusal"] or "no-declared-task-content-block")
                refusals[code] = refusals.get(code, 0) + 1
                continue
            size = int(row["tag_size"])
            sizes.append(size)
            if size == 0:
                empty += 1
            allowed.update(row["columns"])
        columns = self.eligibility_tag_columns()
        record: dict[str, Any] = {
            "schema": ELIGIBILITY_TAG_FACT_SCHEMA,
            "policy": self._eligibility_tag.to_dict(),
            "columns_source": columns["source"],
            "columns_in_any_tag": len(allowed),
            "row_set": str(row_set),
            "window_items": len(rows),
            "tagged_items": len(sizes),
            "empty_tag_items": empty,
            "tag_size_hist": eligibility_tag_histogram(sizes),
            "tag_size_min": (min(sizes) if sizes else None),
            "tag_size_max": (max(sizes) if sizes else None),
            "refusal_codes": dict(sorted(refusals.items())),
            "support_items": None,
            "support_untagged_rows": None,
            "support_columns_in_any_tag": None,
            "columns_used_by_candidates": [],
            "columns_used_outside_tag": [],
            "rows": rows,
            "is_read_only": True,
            "feeds_no_learning_path": True,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
        }
        self._eligibility_rounds.append(record)
        del self._eligibility_rounds[:-32]
        return record

    def _eligibility_support_tags(
        self, support: Sequence[DNTransitionEvidence],
    ) -> dict[str, Any]:
        """**支持行集**上的 tag 并集（缓存；第二段列筛选与只读对账都读它）。

        行集变化 ⇒ 重算；并集与"没有 tag 的支持行数"一起返回。**一个候选都不改**。
        本轮的**窗口账**（`grow()` 在轮首建的）已经覆盖这些行时，直接**读它的行**，
        不再重算一次（同一份 tag、同一轮）；只有窗口账覆盖不到时才现场算一份支持集账
        （探针路径：`propose`/`_gated_candidate` 被直接调用，没有经过 `grow()`）。
        """
        items = tuple(support)
        if not items:
            return {"allowed": frozenset(), "untagged": 0}
        key = (len(items), int(items[0].time_index), int(items[-1].time_index))
        if self._eligibility_support_cache is not None \
                and self._eligibility_support_cache[0] == key:
            return self._eligibility_support_cache[1]
        record = (self._eligibility_rounds[-1]
                  if self._eligibility_rounds else None)
        if record is not None and record.get("row_set") == "evidence-window":
            wanted = {int(item.time_index) for item in items}
            known = {int(row["time_index"]): row for row in record["rows"]}
            if wanted <= set(known):
                allowed: set[int] = set()
                untagged = 0
                for index in sorted(wanted):
                    row = known[index]
                    if row["tag_size"] is None:
                        untagged += 1
                        continue
                    allowed.update(row["columns"])
                answer = {"allowed": frozenset(allowed), "untagged": untagged}
                record["support_items"] = len(items)
                record["support_untagged_rows"] = untagged
                record["support_columns_in_any_tag"] = len(allowed)
                self._eligibility_support_cache = (key, answer)
                return answer
        record = self._eligibility_note_round(
            items, predecessor=self._eligibility_predecessor_for(items),
            row_set="support")
        allowed = set()
        untagged = 0
        for row in record["rows"]:
            if row["tag_size"] is None:
                untagged += 1
                continue
            allowed.update(row["columns"])
        answer = {"allowed": frozenset(allowed), "untagged": untagged}
        record["support_items"] = len(items)
        record["support_untagged_rows"] = untagged
        record["support_columns_in_any_tag"] = len(allowed)
        self._eligibility_support_cache = (key, answer)
        return answer

    def _eligibility_note_candidate_columns(
        self, coordinates: Sequence[int], *, allowed: frozenset[int] | None,
    ) -> None:
        """把这一条门控候选**真的用了的列**记进本轮账（只读；第二段的硬核对）。"""
        if not self._eligibility_rounds:
            return
        record = self._eligibility_rounds[-1]
        used = {int(value) for value in coordinates}
        known = {int(value) for value in record["columns_used_by_candidates"]}
        record["columns_used_by_candidates"] = sorted(known | used)
        outside = {int(value) for value in record["columns_used_outside_tag"]}
        if allowed is not None:
            outside |= {value for value in used if value not in allowed}
        record["columns_used_outside_tag"] = sorted(outside)

    def eligibility_tag_report(self) -> dict[str, Any] | None:
        """§AF 的**只读**汇总（未声明资格痕迹时为 ``None``：报告里连键都不出现）。"""
        if self._eligibility_tag is None:
            return None
        latest = (self._eligibility_rounds[-1]
                  if self._eligibility_rounds else None)
        return {
            "schema": ELIGIBILITY_TAG_FACT_SCHEMA,
            "policy": self._eligibility_tag.to_dict(),
            "columns": self.eligibility_tag_columns(),
            "rounds": len(self._eligibility_rounds),
            "latest": latest,
            "is_read_only": True,
            "feeds_no_learning_path": True,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
        }

    # -- §AG：E2 教学通道（门 = 二值；**判定不进任何目标/设计矩阵/权重**） ----------
    def _modulator_row_facts(
        self, items: Sequence[DNTransitionEvidence],
    ) -> dict[str, Any]:
        """一个行集上**逐行**的 (gate, 完整案) 事实（缓存；**只读**，一个候选都不改）。

        逐行事实：
        * ``gate`` ∈ ``{"open", "withhold"}``（**只有这两个字符串**）——由**已声明的
          映射**作用在**证据对象自己的三值判定**（``item.verdict``）上；缺失/未知
          token ⇒ ``withhold`` + 稳定原因码（失败闭合，绝不猜、绝不用邻近的行顶替）；
        * ``tag_size`` / ``tag_columns`` —— §AF 的 tag（**同一份纯函数**；本轮窗口账
          覆盖这些行时直接读它的行，不重算）；
        * ``keep`` —— 行集级的**必要条件**：``gate == open`` ∧ tag 可读 ∧ tag 非空
          （候选至少用一列 ⇒ 空 tag 的行在任何列上都不可能是"完整案"）。
          候选级的**充分条件**（该候选用到的列都在这一行的 tag 里）在**列已确定**的
          落点（逐层最小二乘行集）应用，见 `_gated_layer_projection`。
        """
        rows = tuple(items)
        key = (len(rows), int(rows[0].time_index) if rows else -1,
               int(rows[-1].time_index) if rows else -1)
        if self._modulator_cache is not None and self._modulator_cache[0] == key:
            return self._modulator_cache[1]
        facts: list[dict[str, Any]] = []
        for item in rows:
            gate, refusal = self._teaching_modulator.gate_for(item.verdict)
            facts.append({"time_index": int(item.time_index), "gate": gate,
                          "gate_refusal": refusal, "tag_size": None,
                          "tag_columns": (), "keep": False})
        # tag 事实：本轮窗口账覆盖这些行时直接读它的行（**同一份 tag、同一轮**），
        # 覆盖不到才现场算一份（探针路径：`propose`/`_gated_candidate` 被直接调用）。
        wanted = {int(item.time_index) for item in rows}
        known: dict[int, dict[str, Any]] = {}
        for record in reversed(self._eligibility_rounds):
            if record.get("row_set") != "evidence-window":
                continue
            candidate = {int(row["time_index"]): row for row in record["rows"]}
            if wanted <= set(candidate):
                known = candidate
                break
        previous: DNTransitionEvidence | None = self._eligibility_predecessor_for(rows)
        if previous is None and rows:
            # 本轮窗口账覆盖不到这些行（探针路径）：那一条的"上一个决策帧"就是**本条
            # 通道窗口里紧邻的上一条**（与 `_eligibility_note_round` 逐行推进同一口径）。
            # 找不到（它不在窗口里 / 它是最旧的一条）⇒ 如实返回 None（失败闭合）。
            ordered = sorted(self._evidence, key=lambda row: int(row.time_index))
            first = int(rows[0].time_index)
            for position, row in enumerate(ordered):
                if int(row.time_index) == first and position > 0:
                    previous = ordered[position - 1]
                    break
        for item, fact in zip(rows, facts):
            row = known.get(int(item.time_index))
            if row is None:
                row = self._eligibility_tag_fact(item, previous)
            previous = item
            fact["tag_size"] = row["tag_size"]
            fact["tag_columns"] = tuple(int(value) for value in row["columns"])
            fact["keep"] = bool(
                fact["gate"] == TEACHING_MODULATOR_GATE_OPEN
                and row["tag_size"] is not None
                and int(row["tag_size"]) >= 1)
        allowed: set[int] = set()
        for fact in facts:
            if fact["keep"]:
                allowed.update(fact["tag_columns"])
        answer = {"facts": facts, "allowed": frozenset(allowed)}
        self._modulator_cache = (key, answer)
        return answer

    def _modulator_row_indices(
        self, items: Sequence[DNTransitionEvidence],
    ) -> tuple[list[int], dict[str, Any]]:
        """一个行集上**被门放行的行**（按位置；行集级的必要条件）。"""
        answer = self._modulator_row_facts(items)
        return ([position for position, fact in enumerate(answer["facts"])
                 if fact["keep"]], answer)

    def _modulator_note_round(
        self, items: Sequence[DNTransitionEvidence], *, row_set: str,
    ) -> dict[str, Any]:
        """**逐轮只读落账**（有界，最近 32 轮）：门的开/闭、tag 命中列数、掩码后行数。

        它**只记账**：不改任何门/判据/权重/预算；未声明 E2 时一行都不执行。
        """
        answer = self._modulator_row_facts(items)
        facts = answer["facts"]
        refusals: dict[str, int] = {}
        open_items = 0
        for fact in facts:
            if fact["gate"] == TEACHING_MODULATOR_GATE_OPEN:
                open_items += 1
            if fact["gate_refusal"]:
                code = str(fact["gate_refusal"])
                refusals[code] = refusals.get(code, 0) + 1
        kept = [position for position, fact in enumerate(facts) if fact["keep"]]
        record: dict[str, Any] = {
            "schema": TEACHING_MODULATOR_FACT_SCHEMA,
            "policy": self._teaching_modulator.to_dict(),
            "row_set": str(row_set),
            "row_set_key": [len(facts), (int(facts[0]["time_index"]) if facts else -1),
                            (int(facts[-1]["time_index"]) if facts else -1)],
            "items": len(facts),
            "gate_open_items": open_items,
            "gate_withheld_items": len(facts) - open_items,
            "gate_refusal_codes": dict(sorted(refusals.items())),
            "tag_readable_items": sum(1 for fact in facts
                                      if fact["tag_size"] is not None),
            "tag_empty_items": sum(1 for fact in facts
                                   if fact["tag_size"] == 0),
            "tag_columns_in_row_set": len(answer["allowed"]),
            "write_rows_before_mask": len(facts),
            "write_rows_after_mask": len(kept),
            "write_rows_dropped": len(facts) - len(kept),
            "complete_case_rows_min": None,
            "complete_case_rows_max": None,
            "refusal_codes": {},
            "rows": [{"time_index": int(fact["time_index"]), "gate": fact["gate"],
                      "gate_refusal": fact["gate_refusal"],
                      "tag_size": fact["tag_size"], "keep": bool(fact["keep"])}
                     for fact in facts],
            "is_read_only": True,
            "feeds_no_learning_path": True,
            "carries_content": False,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }
        self._modulator_rounds.append(record)
        del self._modulator_rounds[:-32]
        return record

    def _modulator_note_support_round(
        self, items: Sequence[DNTransitionEvidence],
    ) -> dict[str, Any] | None:
        """支持行集上的**只读**逐轮账（同一份行集不重复记；**只记账**）。

        与 §AF 的支持集账同一条纪律：本轮**窗口账**已经覆盖这批行时不再记一份
        （同一份 gate/tag、同一轮），只有窗口账覆盖不到时才现场记（探针路径：
        `propose` 被直接调用、没有经过 `grow()`）。
        """
        rows = tuple(items)
        if not rows:
            return None
        key = (len(rows), int(rows[0].time_index), int(rows[-1].time_index))
        for record in reversed(self._modulator_rounds):
            if record.get("row_set") == "support" \
                    and tuple(record.get("row_set_key") or ()) == key:
                return record
        return self._modulator_note_round(rows, row_set="support")

    def _modulator_note_refusal(self, code: str, amount: int = 1) -> None:
        """把一次**失败闭合**记进本轮只读账（只记账；不参与任何判定）。"""
        if not self._modulator_rounds:
            return
        record = self._modulator_rounds[-1]
        refusals = record["refusal_codes"]
        refusals[code] = int(refusals.get(code, 0)) + int(amount)

    def _modulator_note_complete_cases(self, count: int) -> None:
        """把一次**候选级**完整案行数记进本轮只读账（min/max；只记账）。"""
        if not self._modulator_rounds:
            return
        record = self._modulator_rounds[-1]
        value = int(count)
        low = record.get("complete_case_rows_min")
        high = record.get("complete_case_rows_max")
        record["complete_case_rows_min"] = value if low is None else min(int(low), value)
        record["complete_case_rows_max"] = value if high is None else max(int(high), value)

    def teaching_modulator_report(self) -> dict[str, Any] | None:
        """§AG 的**只读**汇总（未声明教学通道时为 ``None``：报告里连键都不出现）。"""
        if self._teaching_modulator is None:
            return None
        latest = (self._modulator_rounds[-1] if self._modulator_rounds else None)
        return {
            "schema": TEACHING_MODULATOR_FACT_SCHEMA,
            "policy": self._teaching_modulator.to_dict(),
            "gate_values": list(TEACHING_MODULATOR_GATE_VALUES),
            "rounds": len(self._modulator_rounds),
            "latest": latest,
            "is_read_only": True,
            "feeds_no_learning_path": True,
            "carries_content": False,
            "changes_any_gate": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "changes_any_threshold": False,
        }

    def modulator_gate(self, item: DNTransitionEvidence) -> str:
        """这一条经历的 ``gate``（**只有两个字符串取值**；公开只读入口，供审计/单测）。

        判定只从**证据对象自己的字段**读；缺失/未知 token ⇒ ``withhold``。
        """
        if self._teaching_modulator is None:
            return TEACHING_MODULATOR_GATE_OPEN
        return self._teaching_modulator.gate_for(item.verdict)[0]

    def _modulator_tag_filter_active(self) -> bool:
        """``c ∈ tag`` 那一半是否生效（E2 声明即生效；E1 自己的第二段开关也算）。"""
        if self._eligibility_tag is None:
            return False
        return bool(self._eligibility_tag.tag_columns_only
                    or self._teaching_modulator is not None)

    def _target_value(
        self, item: DNTransitionEvidence, dimension: int, observed: float,
    ) -> float:
        """一条证据在**这一维**上的目标值（监督目标优先，否则就是观察到的值）。

        这是"目标口径"的**唯一**替换点：提议的残差、留出误差、逐维配对误差与健康
        轴读到的目标都走它，因此监督声明下的四个消费者看到的是**同一个**目标，
        门一条都不新增、一条都不放宽。

        §AD：声明了时间线时，监督目标里的判定来自**时间线**（`_supervised_target`），
        帧里的判定维**不进这里** —— 它们只是观察里的只读事实。

        §AG：声明了**教学通道（E2）**时这里**永不接受判定** —— 判定只当门，任何数值
        形式（1.0/0.0/token）都不进目标口径。这条不只是"配置上互斥"：`_supervised_target`
        里还有一条**代码级**的早退（见那里的第一行），使这条保证无法被未来的接线绕过。
        """
        supervised = self._supervised_target(item, dimension)
        return float(observed) if supervised is None else float(supervised)

    def objective_report(self) -> dict[str, Any]:
        """当前目标口径的完整描述（含**全部**活维下标）。

        账本里每条判定只记版本 + 活维数 + 掩码摘要（逐条记 148 个下标是冗余的，
        而摘要足以判定"两条判定是否用了同一份掩码"）；需要完整名单时用这个方法，
        它进的是运行报告而不是逐条账本。
        """
        report = dict(self._objective.report())
        alive = self._objective.alive
        report["alive_dimension_indices"] = (
            None if alive is None else [index for index, flag in enumerate(alive)
                                        if flag])
        return report

    @property
    def health_policy(self) -> Any | None:
        """当前的结构健康策略；``None`` 表示该轴不参与判定。"""
        return self._health_policy

    @property
    def action_domain(self) -> tuple[str, ...]:
        """健康轴扫描用的动作域（顺序即契约：第 0 个是"固定动作"）。"""
        return self._action_domain

    def _health_evidence(self) -> tuple[DNTransitionEvidence, ...]:
        """健康扫描用的证据切片：**确定性等距抽样**，上限 `HEALTH_SCAN_EVIDENCE` 条。

        为什么必须限流：一次 `health_metrics` 是 ``len(evidence) × (1 + 动作数)`` 次
        前向，而生产的一次前向约 10 毫秒量级。全窗口（64 条 × 5）直接是 320 次前向，
        前后各一次就 640 次——生长线程会把观察线程的采集节奏挤垮。抽样取等距而不是
        取前 N 条：等距保留"这批经历的整个时间跨度"，取前缀会只看最旧的一段。

        抽样规则是确定性的（只由窗口长度与上限决定，不含随机源、不看壁钟），因此
        同一批证据任何时刻都得到同一个切片，判定可复现。
        """
        window = (self._health_evidence_override
                  if self._health_evidence_override is not None
                  else tuple(self._evidence))
        return self._health_evidence_from(window)

    @staticmethod
    def _health_evidence_from(
        window: Sequence[DNTransitionEvidence],
    ) -> tuple[DNTransitionEvidence, ...]:
        """Select the deterministic health scan subset from one window snapshot."""
        if len(window) <= HEALTH_SCAN_EVIDENCE:
            return tuple(window)
        stride = len(window) // HEALTH_SCAN_EVIDENCE
        sampled = tuple(window[::stride])[:HEALTH_SCAN_EVIDENCE]
        return sampled

    def _declared_action_codes(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> dict[str, tuple[float, ...]]:
        """给每个动作域成员绑定一个**真实参数意图**并算出声明编码码。

        健康轴探测"动作身份"时必须有一条真实参数码；这里按规范证据顺序
        ``(time_index, evidence_ref, action)`` 取每个动作类型**首次出现**的那条
        真实转移的 ``parameters``，交给 ``encode_action_parameters``（与生产前向
        同一个版本化编码器）。这不是伪造：参数值来自主体真实经历；顺序是内容决定
        的确定性顺序。

        拿不到真实参数意图（或该意图在当前合同下不可编码）的动作**不放进映射**：
        健康轴会据此如实返回"不可测"并保持拒绝，而不是用动作名哈希或空参数顶替。
        绑定用的是**同一批健康扫描证据**，因此提交前后的 before/after 测量严格可比。
        """
        shape = self._subgraph.shape
        schema = getattr(shape, "action_schema", None)
        if schema is None or not self._action_domain:
            return {}
        ordered = sorted(
            tuple(evidence), key=lambda item: (item.time_index, item.evidence_ref, item.action))
        codes: dict[str, tuple[float, ...]] = {}
        for token in self._action_domain:
            bound = next(
                (item for item in ordered
                 if item.has_intent and item.action_type == token), None)
            if bound is None:
                continue
            try:
                codes[token] = tuple(
                    encode_action_parameters(schema, token, bound.parameters))
            except ActionParameterError:
                # 一条真实意图在当前合同下不可编码 = 合同失败，不是可测量输入。
                # 如实省略，让健康轴返回不可测并拒绝（失败闭合）。
                continue
        return codes

    def _declared_action_intents(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> tuple[tuple[str, tuple[float, ...]], ...]:
        """按**完整参数意图**绑定动作码（C3），每个不同意图一条码。

        与 `_declared_action_codes` 的区别：后者对每个动作**类型**只取首次出现的
        参数意图（同类型下多个不同参数值只探测 1 个码 ⇒ 参数值敏感性不可测）。
        本方法遍历证据里**所有不同的** ``(action_type, parameters)`` 意图，按
        ``(time_index, evidence_ref, action)`` 的确定性顺序、以规范意图文档为标签、
        用**同一版本化编码器** `encode_action_parameters` 各算一条码。

        缺参/未知/非法参数由编码器拒绝（如实省略该意图）；一条都绑不上时返回空，
        健康轴据此如实返回"不可测"并保持拒绝，绝不用动作名哈希或空默认伪造。
        """
        shape = self._subgraph.shape
        schema = getattr(shape, "action_schema", None)
        if schema is None:
            return ()
        ordered = sorted(
            tuple(evidence),
            key=lambda item: (item.time_index, item.evidence_ref, item.action))
        intents: list[tuple[str, tuple[float, ...]]] = []
        seen: set[str] = set()
        for item in ordered:
            if not item.has_intent:
                continue
            try:
                label = canonical_action_document(item.action_type, item.parameters)
            except (TypeError, ValueError):
                continue
            if label in seen:
                continue
            try:
                code = tuple(encode_action_parameters(
                    schema, item.action_type, item.parameters))
            except ActionParameterError:
                # 一条真实意图在当前合同下不可编码 = 合同失败，不是可测量输入。
                # 如实省略，让健康轴返回不可测并拒绝（失败闭合）。
                continue
            seen.add(label)
            intents.append((label, code))
        return tuple(intents)

    def _health_metrics_of(
        self,
        graph: DigitalNeuronGraph,
        evidence_window: Sequence[DNTransitionEvidence] | None = None,
    ) -> dict[str, Any]:
        """在指定图上算一次结构健康指标（只读；按图的快照身份缓存）。

        **读数模式必须与形状声明一致**：健康轴测的必须是生产真正跑的那条前向，
        否则又是一次"生长优化一个生产不运行的式子"（T46）。因此这里把
        ``shape.output_readout`` 原样传下去，绝不使用前向的默认值。
        """
        from xiaomeng.neural.growth_health import health_metrics

        health_evidence = (self._health_evidence() if evidence_window is None
                           else self._health_evidence_from(evidence_window))
        key = (graph.snapshot().snapshot_hash, _evidence_digest(health_evidence))
        cached = self._health_cache.get(key)
        if cached is not None:
            return cached
        health_kwargs: dict[str, Any] = dict(
            width=self._subgraph.shape.input_dim,
            action_domain=self._action_domain,
            readout=self._subgraph.shape.output_readout,
            # 健康轴必须按**这条通道自己声明的**维序投影（与 `dn_forward_input`
            # 的其余调用点同一个口径）：缺省的 148 个视觉维名对 1024 维文字观察
            # 会直接抛"观察值多于规范维名"，把已提交的候选回滚成"量不出来"。
            dimensions=self._observation_dimensions)
        if self._subgraph.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            # 只在声明参数编码时把合同传下去：旧契约（内容哈希）调用保持**逐位
            # 不变**，包括既有测试替身对 `health_metrics` 的关键字签名。
            health_kwargs["action_encoding"] = self._subgraph.shape.action_encoding
            # 健康轴必须用**同一版本化编码器**给每个被探测动作绑定真实参数码，
            # 否则动作通路会被标成 broken、成对健康门永远拒绝（审计发现的阻断）。
            # 按**完整意图**绑定：同一动作类型下的多个不同参数值各自可测，
            # 不再退化成"每类型首个码 ⇒ 参数值敏感性恒不可测"。
            health_kwargs["action_intents"] = self._declared_action_intents(health_evidence)
        report = health_metrics(graph, health_evidence, **health_kwargs)
        if len(self._health_cache) >= MAX_HEALTH_CACHE:
            self._health_cache.clear()
        self._health_cache[key] = report
        return report

    def _health_gate(
        self,
        snapshot: GraphSnapshot,
        evidence_window: Sequence[DNTransitionEvidence] | None = None,
    ) -> dict[str, Any] | None:
        """成对结构健康判定；``None`` 表示该轴不参与（策略未启用）。

        判定用的是**提交前的图**（`snapshot` 重建，与前向缓存同一份实例）与**提交后
        的当前图**，两者都在同一批证据切片上测量，因此比较的是"这次生长带来的结构
        变化"，不是"换了一批经历"。

        **失败闭合**：本方法只返回判定，不吞异常。度量本身算不出来（例如动作通路
        损坏、图里没有可达输出）时 `passed` 不是 `True`，调用方必须据此拒绝，而
        **不是**当成"没意见"。任何抛出的异常都由调用方按"提交失败"处理并回滚——
        绝不允许"因为量不出来所以放行"。
        """
        if self._health_policy is None:
            return None
        from xiaomeng.neural.growth_health import paired_health_verdict

        health_evidence = (self._health_evidence() if evidence_window is None
                           else self._health_evidence_from(evidence_window))
        before = self._health_metrics_of(self._snapshot_graph(snapshot), evidence_window)
        after = self._health_metrics_of(self._subgraph.graph, evidence_window)
        # 误差改善是已知的（调用点只在留出门通过之后才问健康轴），如实带上：
        # 条件 3（clamp 上升）只有在**没有**对应误差改善时才算退化。
        before = dict(before)
        before["error_improved"] = True
        verdict = paired_health_verdict(before, after, policy=self._health_policy)
        return {
            "before": before, "after": after,
            "sensitivity_ratio": verdict.get("sensitivity_ratio"),
            "effective_dim_ratio": verdict.get("effective_dim_ratio"),
            "clamp_delta": verdict.get("clamp_delta"),
            "hard_rejects": list(verdict.get("hard_rejects") or ()),
            "conditions": dict(verdict.get("conditions") or {}),
            "passed": verdict.get("passed"),
            "statement": verdict.get("statement"),
            "evidence_n": len(health_evidence),
            "readout": self._subgraph.shape.output_readout,
        }

    # -- 提议（只�?support�?-------------------------------------------------
    def split(self) -> tuple[tuple[DNTransitionEvidence, ...],
                             tuple[DNTransitionEvidence, ...]]:
        """按时间把证据切成 support / holdout（holdout 是最新经历）。

        support 取"前 80% 里**最近**的若干条"：提议要的是最近一段经历的方向性偏差，
        用最靠近 holdout 的那段最合适；holdout 不受这个上限影响，判定仍然用完整的
        留出集。那个上限**缺省**是模块声明的 `MAX_SUPPORT_ITEMS`；`§Y` 起可以由
        `GatedReadoutPolicy.max_support_items` **显式声明**（默认 None ⇒ 逐位不变）。
        """
        _window, support, holdout = self._split_window()
        return support, holdout

    def declared_support_items(self) -> int | None:
        """本实例**声明**的 support 上限（``None`` = 未声明 = 模块声明的默认值）。

        唯一来源是门控策略的同名字段（与 §V2 的布尔叠加同一个位置）：声明随策略
        一起进控制态并逐字对账，重启时冲突失败闭合。`§Y` 只声明**输入几何**，
        不改任何门/判据/权重/预算。
        """
        policy = self._gated_readout_policy
        if policy is None:
            return None
        return policy.max_support_items

    def _split_window(self) -> tuple[
        tuple[DNTransitionEvidence, ...],
        tuple[DNTransitionEvidence, ...],
        tuple[DNTransitionEvidence, ...],
    ]:
        """Copy the evidence window once, then derive both split partitions."""
        ordered = tuple(sorted(tuple(self._evidence), key=lambda item: item.time_index))
        start, boundary = _split_geometry(
            len(ordered), max_support_items=self.declared_support_items())
        # 切分点：support 取前 80% 里**最近**的一段（越靠近 holdout 越能反映当前
        # 状况），holdout 是其余（判定用完整留出集，不受 support 上限影响）。
        return ordered, ordered[start:boundary], ordered[boundary:]

    @classmethod
    def minimum_cycle_evidence(cls) -> int:
        """Smallest bounded window that the split rule can turn into a real cycle.

        Derived from the **same** 80/20 geometry as `_split_window` (each side must
        hold at least two transitions), so a reported "minimum" can never disagree
        with the partition actually used.  ``MIN_EVIDENCE_FOR_CYCLE`` stays the
        split function's lower bound; it is deliberately not equal to this value.
        """
        total = MIN_EVIDENCE_FOR_CYCLE
        while True:
            start, boundary = _split_geometry(total)
            if boundary - start >= 2 and total - boundary >= 2:
                return total
            total += 1

    @staticmethod
    def _short_split_reason(
        support: Sequence[DNTransitionEvidence],
        holdout: Sequence[DNTransitionEvidence],
    ) -> str | None:
        """Name the side that is actually too short (never a blanket label).

        The 80/20 rule can leave a two-transition support with a one-transition
        holdout; calling that ``support-too-small`` would misattribute the cause
        and hide why no cycle can run.  ``None`` means the split is usable.
        """
        if len(support) < 2:
            return "support-too-small"
        if len(holdout) < 2:
            return "holdout-too-small"
        return None

    def _basis_increment(
        self,
        residuals: Sequence[float],
        activations: Sequence[float],
        delta: float,
        new_weight: float,
    ) -> float:
        """输出基增量：**必须与前向的读数代数同源**（T68）。

        同一个 `mean(r)` 落在两处：跳过边的贡献 `Δw·a`，与输出节点的预测基 `latent[0]`。
        两处相加还是互补，**取决于读数怎么把 `pre` 变成预测**：

        * ``clamped-basis``：``prediction = clamp(pre, 0, 1) × basis``。跳过边把 `pre`
          顶过 1 之后就被 clamp 抹成一个"开关"，**它的量级不进入预测**，数值全由
          `basis` 承担 ⇒ `Δbasis = mean(r)`（T14 以来的原样，逐位不变）。
          这里 `w` 的职责是**方向**、`basis` 的职责是**幅度**，两者不重复。
        * ``affine``：``prediction = basis + pre``。`pre` 里的 `Δw·a` **直接进入预测**，
          于是它和 `basis` 变成**同一个幅度轴上的两份** ⇒ 若仍取 `Δbasis = mean(r)`，
          总位移就是 `2·mean(r)`（实测：预测/观测 = 1.99 / 1.96 / 1.94，误差与原样持平，
          生长净效果为 0，见 T68）。

        按 T14 的**原设计分工**（`Δw` 管方向、`Δbasis` 管幅度），affine 下取互补值：

        .. code-block:: text

            Δbasis = mean(r) − Δw · ā        （ā = support 上该观察节点的平均激活）

        这样"**随条目变化的那份**"（`Δw·(a_i − ā)`）留在边上、"**与条目无关的常量那份**"
        由 basis 承担，两者相加恰好 `mean(r)`：

        .. code-block:: text

            Δprediction_i = Δbasis + Δw·a_i = mean(r) + Δw·(a_i − ā)
                          ⇒ mean_i(Δprediction) = mean(r)

        `a` 在 support 上为常数时它恰好退化成 0，两处写入自动一致。
        """
        base = basis_increment(residuals, new_weight)
        if self._subgraph.shape.output_readout != READOUT_AFFINE or base == 0.0:
            return base
        activation_mean = _mean([float(value) for value in activations])
        return round(base - delta * activation_mean, 6)

    def propose(
        self,
        support: Sequence[DNTransitionEvidence],
        *,
        holdout_markers: Sequence[str],
        evidence_refs: Sequence[str],
        counterexamples: Sequence[str],
        limit: int = MAX_CANDIDATES_PER_CYCLE,
    ) -> tuple[DNGrowthCandidate, ...]:
        """在 **support** 上提出有界候选（绝不接触 holdout 的数值）。

        ``holdout_markers`` 只作为证据标记写进变异（供图的证据门与审计使用），
        **不参与**残差计算或候选排序。

        §AG：声明了教学通道（E2）时，**拟合行集**换成"完整案行 ∩ gate 开行"
        （§Z §6.3 的第一处落点）——这里是残差族的**写入口**：残差、离散度、逐通道
        激活与后续所有门都只在**被门放行的行**上算。未声明 E2 时这一整段不执行
        （逐位不变）；行被筛到不足 2 条时沿用**既有**的下界（不新增阈值）。
        """
        if limit < 1:
            raise DNGrowthError("limit must be a positive integer")
        if len(support) < 2:
            return ()
        if len(tuple(evidence_refs)) < 2 or not tuple(counterexamples) \
                or not tuple(holdout_markers):
            # 证据不完整时不提议：宁可这一步不做，也不提交一条证据不足的变异。
            return ()
        if self._teaching_modulator is not None:
            # §AG 第一处落点：写入口的行集 = 完整案行 ∩ gate 开行。
            keep_positions, _facts = self._modulator_row_indices(support)
            self._modulator_note_support_round(support)
            if len(keep_positions) < 2:
                # 行集不足：沿用 `propose` 既有的下界（**没有新阈值**），如实记账。
                self._modulator_note_refusal("modulator-row-set-too-small")
                return ()
            if len(keep_positions) != len(support):
                support = [support[position] for position in keep_positions]
        predictions = [self._predict(item) for item in support]
        if any(item is None for item in predictions):
            return ()
        width = self._subgraph.shape.input_dim
        observed = [
            observation_bucket_means(
                {str(index): value for index, value in enumerate(item.after)},
                width,
                dimensions=tuple(str(index) for index in range(len(item.after))),
            )
            for item in support
        ]
        # K1（§K）：声明的目标维上，系统性残差是"这一次产出被环境判成什么"与预测之
        # 差（未声明监督时 `_target_value` 原样返回观察值 ⇒ 逐位不变）。残差的算术、
        # 通道选择、增量公式与后续所有门一行都没改。
        rows = [[self._target_value(support[i], j, observed[i][j])
                 - predictions[i][j] for j in range(width)]
                for i in range(len(support))]
        systematic = systematic_residuals(rows)
        dispersion = [_standard_error([rows[i][j] for i in range(len(support))])
                      for j in range(width)]
        observation_nodes = self._input_nodes()
        outputs = self._output_nodes()
        if not observation_nodes or len(outputs) != width:
            return ()
        # **逐通道**算激活：每个观察通道各自读观察向量的不同部分（形状校验保。
        # 通道数与划分一致）。多通道�?用哪个通道"必须**显式选择**——T44-A 的缺。
        # 就是静默取第一个（而且取到的还不是原通道，而是 node_id 排序最小的那个）。
        channel_activations: list[list[float]] = []
        for node in observation_nodes:
            values = [self._activation(node.node_id, item) for item in support]
            if any(value is None for value in values):
                return ()
            channel_activations.append([float(value) for value in values])
        # 系统性判据：方向性偏差的绝对值必须超过该维在 support 上的残差离散度。
        # 离散度为 0（每条经历的偏差完全一致）时，任何非零偏差都算系统性——那正是
        # 最该被修正的情况。
        ranked = sorted(
            (index for index in range(width)
             if abs(systematic[index]) > dispersion[index]
             and abs(systematic[index]) > 0.0),
            key=lambda index: (-abs(systematic[index]), index))
        candidates: list[DNGrowthCandidate] = []
        for index in ranked:
            if len(candidates) >= limit:
                break
            output = outputs[index]
            residuals = [rows[i][index] for i in range(len(support))]
            # 该维�?*哪个通道**来修：取"激活与该维残差相关性最�?的那个通道。
            #
            # 为什么用相关性而不�?激活最�?�?幅度最�?：相关性是**尺度无关**的，
            # 因此不需要引入任何阈值常数；�?激活最�?幅度最�?会把选择交给量级
            # （T39-C 实测：多通道的敏感度收益正比�?*通道幅度**而不是它覆盖哪些维，
            # 用幅度选通道等于�?谁嗓门大"当成"谁有信息"）。
            # 并列时按通道序取最�?�?无随机源、可复现。
            channel = max(
                range(len(observation_nodes)),
                key=lambda c: (_abs_correlation(residuals, channel_activations[c]),
                               -c))
            activations = channel_activations[channel]
            observation_node = observation_nodes[channel]
            current_edge = self._direct_edge(output.node_id, observation_node.node_id)
            current_weight = 0.0
            if current_edge is not None:
                current_weight = parse_dn_weight(current_edge.edge_kind).value
            current_basis = float(output.latent_state[0])
            # In affine mode, separate the constant component from the input-dependent
            # component.  A basis-only candidate changes the intercept while preserving
            # every incoming edge, so the health gate measures the same sensitivity.
            basis_candidate = None
            if self._subgraph.shape.output_readout == READOUT_AFFINE:
                basis = round(current_basis + systematic[index], 6)
                basis_after = _mean([
                    abs(float(residuals[i]) - float(systematic[index]))
                    for i in range(len(residuals))])
                direct_after = None
                try:
                    delta = affine_weight_increment(residuals, activations)
                except DNGrowthError:
                    delta = 0.0
                if delta != 0.0:
                    new_weight_probe = round(current_weight + delta, 6)
                    if new_weight_probe != 0.0:
                        new_basis_probe = round(
                            current_basis
                            + self._basis_increment(
                                residuals, activations, delta, new_weight_probe), 6)
                        direct_after = _mean([
                            abs(float(residuals[i]) - (
                                (new_basis_probe - current_basis)
                                + delta * float(activations[i])))
                            for i in range(len(residuals))])
                if basis_after <= (direct_after if direct_after is not None
                                   else float("inf")) and basis != current_basis:
                    basis_candidate = DNGrowthCandidate(
                        dimension=index, weight=current_weight, output_basis=basis,
                        current_weight=current_weight, current_basis=current_basis,
                        weight_delta=0.0, basis_delta=round(basis - current_basis, 6),
                        systematic_residual=systematic[index],
                        support_dispersion=dispersion[index],
                        observation_node_id=observation_node.node_id,
                        output_node_id=output.node_id, replaces_edge_id=None,
                        basis_only=True)
            if basis_candidate is not None:
                candidates.append(basis_candidate)
                continue
            try:
                delta = (affine_weight_increment(residuals, activations)
                         if self._subgraph.shape.output_readout == READOUT_AFFINE
                         else weight_increment(residuals, activations))
            except DNGrowthError:
                continue
            if delta == 0.0:
                continue
            new_weight = round(current_weight + delta, 6)
            if new_weight == 0.0:
                continue
            new_basis = round(
                current_basis
                + self._basis_increment(residuals, activations, delta, new_weight), 6)
            # ?? T68: this guard is specific to clamped-basis readout.
            if new_basis == 0.0 and self._subgraph.shape.output_readout != READOUT_AFFINE:
                continue
            candidates.append(DNGrowthCandidate(
                dimension=index, weight=new_weight, output_basis=new_basis,
                current_weight=current_weight, current_basis=current_basis,
                weight_delta=delta,
                basis_delta=round(new_basis - current_basis, 6),
                systematic_residual=systematic[index],
                support_dispersion=dispersion[index],
                observation_node_id=observation_node.node_id,
                output_node_id=output.node_id,
                replaces_edge_id=(None if current_edge is None
                                  else current_edge.edge_id)))
        return tuple(candidates)

    # -- 隐藏读出通路的提议（T19；同样只�?support�?--------------------------
    def _note_hidden_cycle(self, outcome: str, amount: int = 1) -> None:
        """记一次**轮级控制流**（未打开诊断时是彻底的 no-op）。

        ``outcome`` 取值：``total`` / ``hidden_invoked`` / ``skipped_limit`` /
        ``skipped_evidence_incomplete`` / ``skipped_rollback_cooldown`` /
        ``skipped_support_too_small`` / ``skipped_holdout_too_small``。报告里会用
        ``hidden_invoked + Σ skipped_* == total`` 做自检 —— **这条等式成立，报告才可信**。
        """
        if self._hidden_diagnostics is not None:
            key = f"cycles_{outcome}"
            self._hidden_diagnostics[key] = int(self._hidden_diagnostics.get(key, 0)) + amount

    def enable_hidden_diagnostics(self) -> None:
        """打开 T73 的隐藏通路对账（**只读诊断**，默认关闭）。

        打开后：每次 `grow()` 走到隐藏通路时，会在 **live 调用之后立刻**用同一批
        `evidence` 对象再 direct 调一次，把两份指纹与两份候选签名一起记下来；
        **每一轮 `grow()` 的去向都会被记**（含"因接受满额而根本没调用隐藏通路"）。

        **不写事件、不写账本、不改图**：报告由调用方自行落独立文件。
        """
        if self._hidden_diagnostics is None:
            self._hidden_diagnostics = {"rounds": []}

    def hidden_diagnostics_report(self) -> dict[str, Any]:
        """T73 对账报告：轮级控制流 + 逐轮 live/direct 双指纹。

        **先看控制流**（复核方指出的盲区）：`accepted >= limit` 的提前返回发生在
        `propose_hidden` **外面**，所以"没调用"与"返回空"必须能分开：

        * `hidden_invoked + Σ skipped_* == cycles_total` 必须成立（`accounting_ok`），
          否则报告不可信；
        * `skipped_limit == total` ⇒ 答案就是**残差通路吃满了接受额度，隐藏通路从没被调用过**。

        **再看指纹判据**：

        * 指纹一致而结果不同 ⇒ 差异在**函数之外**（调用时序 / 图锁 / 证据窗口的实时变化）；
        * 指纹不同 ⇒ 差异点直接落在某个指纹项上。
        """
        if self._hidden_diagnostics is None:
            return {"enabled": False, "verdict": "not-enabled", "rounds": 0, "detail": []}
        diag = self._hidden_diagnostics
        rounds = list(diag.get("rounds", ()))
        total = int(diag.get("cycles_total", 0))
        invoked = int(diag.get("cycles_hidden_invoked", 0))
        skipped = {key: int(value) for key, value in diag.items()
                   if key.startswith("cycles_skipped")}
        accounting_ok = (invoked + sum(skipped.values()) == total)
        identical = sum(1 for item in rounds if item["fingerprints_identical"])
        same_result = sum(1 for item in rounds if item["results_identical"])
        if not accounting_ok:
            verdict = "accounting-broken"
        elif total and not invoked:
            verdict = "hidden-never-invoked"
        elif not rounds:
            verdict = "no-rounds"
        elif identical == len(rounds):
            verdict = "fingerprints-agree"
        else:
            verdict = "fingerprints-differ"
        return {
            "enabled": True,
            "cycles_total": total,
            "cycles_hidden_invoked": invoked,
            "cycles_skipped": skipped,
            "accounting_ok": accounting_ok,
            "rounds": len(rounds),
            "fingerprints_identical": identical,
            "results_identical": same_result,
            "verdict": verdict,
            "detail": rounds,
        }

    def propose_hidden(
        self,
        support: Sequence[DNTransitionEvidence],
        *,
        holdout_markers: Sequence[str],
        evidence_refs: Sequence[str],
        counterexamples: Sequence[str],
        limit: int = MAX_HIDDEN_CANDIDATES_PER_CYCLE,
        diagnostics: MutableMapping[str, Any] | None = None,
        allow_joint: bool = False,
    ) -> tuple[DNHiddenPathwayCandidate, ...]:
        """在 support 上提出**隐藏读出通路**候选（绝不接触 holdout 的数值）。

        为什么需要它：`DNGrowthCandidate` 只能改"一条直连边 + 该输出节点的预测基"，
        于是每个输出维的预测始终是"观察的一个标量投影 × 基 + clamp"；而生产的观察
        输入节点激活被 clamp 饱和成常数，DN 实际上只能预测"每个动作一个常数"。
        本方法让主体长出一个**读原始观察的隐藏节点**，使隐藏活动模式随观察变化。

        为什么只选**一个**输入坐标：support 条数（缺省 ≤ `MAX_SUPPORT_ITEMS`；§Y 起
        可由声明抬高，见 `_split_geometry`）远小于输入
        坐标数，而坐标之间高度共线——把多个坐标按逐坐标一步规则叠加，共同模态会淹没
        目标信号（实测：这样的读出在留出上几乎恒定，改善接近 0）。取 `argmax |c_k|`
        是**没有阈值、没有可调参数**的确定性选择，也让每次生长只走一小步。

        **`diagnostics`（T73，只读诊断）**：传入一个可变映射时，本方法把"这一次调用
        看到的状态"与"逐级计数"写进它。**这是纯观测**：

        * **返回值与判定语义一位不变**（不传时 `None`，逐位等同改动前）；
        * 不写任何事件、不写账本、不碰图 —— 因此**不会改变 `persistence` 对账与
          `RETIRED vs ACCEPTED` 判据的分母**（复核方明确要求：diagnostics 不得进事件存储）；
        * 记录项：入口级早退计数（`entry_*`）、逐维阶段计数（`stage_*`）、候选数、
          图 revision、证据窗口长度、support 大小与时间范围、**support 内容摘要**
          （全量 `(time_index, action, before, after)` 的 sha256 —— 实测 16×148 只要
          0.693 ms、占转移间隔 0.14%，所以不必退化成采样）、以及 `_input_nodes()` /
          `_output_nodes()` 抛错时的**原文**；
        * 摘要**每轮只算一次**（不是每维、不是每次提交），因此锁内累积可忽略。
        """
        note = _diagnostics_note(diagnostics)
        if limit < 1:
            raise DNGrowthError("limit must be a positive integer")
        # §L：本轮投影族的轮级记录起点。入口在这里清空 ⇒ 早退（返回空）的调用不会
        # 把判定回填到上一轮的记录上；默认（未声明投影策略）时它恒为 None。
        self._projection_current_round = None
        # §Q：本轮维覆盖记录起点（未声明维覆盖时恒为 None ⇒ 一行都不执行）。
        self._supervised_current_round = self._begin_supervised_dimension_round()
        if diagnostics is not None:
            diagnostics["support_size"] = len(support)
            diagnostics["evidence_len"] = len(self._evidence)
            diagnostics["support_digest"] = _evidence_digest(support)
            indexes = [int(item.time_index) for item in support]
            diagnostics["support_time_first"] = min(indexes) if indexes else None
            diagnostics["support_time_last"] = max(indexes) if indexes else None
            graph = self._subgraph.graph
            diagnostics["graph_snapshot_hash"] = graph.snapshot().snapshot_hash
            diagnostics["evidence_digest"] = _evidence_digest(self._evidence)
            diagnostics["evidence_size"] = len(self._evidence)
            diagnostics["graph_revision"] = getattr(graph, "revision", None)
            diagnostics["graph_nodes"] = len(graph.nodes)
            diagnostics["graph_edges"] = len(graph.edges)
        if len(support) < 2:
            note("entry_support_lt_2")
            return ()
        if len(tuple(evidence_refs)) < 2 or not tuple(counterexamples) \
                or not tuple(holdout_markers):
            note("entry_evidence_incomplete")
            return ()
        shape = self._subgraph.shape
        width = shape.input_dim
        predictions = [self._predict(item) for item in support]
        if any(item is None for item in predictions):
            note("entry_predictions_unavailable")
            return ()
        observed = [
            observation_bucket_means(
                {str(index): value for index, value in enumerate(item.after)},
                width,
                dimensions=tuple(str(index) for index in range(len(item.after))),
            )
            for item in support
        ]
        # K1（§K）：声明的目标维上，系统性残差是"这一次产出被环境判成什么"与预测之
        # 差（未声明监督时 `_target_value` 原样返回观察值 ⇒ 逐位不变）。残差的算术、
        # 通道选择、增量公式与后续所有门一行都没改。
        rows = [[self._target_value(support[i], j, observed[i][j])
                 - predictions[i][j] for j in range(width)]
                for i in range(len(support))]
        systematic = systematic_residuals(rows)
        dispersion = [_standard_error([rows[i][j] for i in range(len(support))])
                      for j in range(width)]
        try:
            observation_nodes = self._input_nodes()
            outputs = self._output_nodes()
        except BaseException as exc:
            # T55 之后多通道图上 `_single_node` 会抛 `DNGrowthError`。若它抛了又被
            # 上层吞掉，表现就**完全等同于"隐藏通路静默返回空"**（复核方提醒）——
            # 所以这里如实记下原文再原样抛出，绝不改变行为。
            if diagnostics is not None:
                diagnostics["error"] = f"{type(exc).__name__}: {exc}"
            raise
        if diagnostics is not None:
            diagnostics["input_nodes"] = len(observation_nodes)
            diagnostics["output_nodes"] = len(outputs)
            diagnostics["width"] = width
        if not observation_nodes or len(outputs) != width:
            note("entry_node_shape_mismatch")
            return ()
        fed = [self._fed_vector(item) for item in support]
        if any(len(vector) != width + shape.action_channels for vector in fed):
            note("entry_fed_width_mismatch")
            return ()
        # 每个输入坐标只标准化一次（148 �?× 152 坐标 × 16 �?support 的重复计算是
        # 纯浪费：观察矩阵�?*所�?*输出维都是同一份）。
        columns: list[tuple[int, float, float, tuple[float, ...]]] = []
        count = float(len(support))
        for coordinate in range(len(fed[0])):
            column = [float(vector[coordinate]) for vector in fed]
            mean = _mean(column)
            scale = math.sqrt(sum((value - mean) ** 2 for value in column) / count)
            if scale <= 0.0:
                continue
            columns.append((coordinate, mean, scale,
                            tuple((value - mean) / scale for value in column)))
        if not columns:
            note("entry_no_columns")
            return ()
        candidates: list[DNHiddenPathwayCandidate] = []
        # **逐通道**提议：每个观察通道各给一轮机会。之前这里也�?`_single_node`。
        # 于是多通道图下"哪个通道能长出读出结�?�?node_id 排序决定（T44-A 的形态）。
        for observation_node in observation_nodes:
            for index in self._supervised_dimension_scan_order(width):
                self._note_supervised_dimension_visit(index, "single")
                if index in self._supervised_dimension_set \
                        and self._supervised_current_round is not None:
                    # §Q：只在声明了维覆盖、且这一维是被监督维时，才为它单独接一个
                    # **只读**的 note 收集器（把这一维自己的第一条拒绝码留下来）。
                    # 未声明时走 else 那条**逐字不变**的调用（连一个包装都不建）。
                    sink: dict[str, str] = {}

                    def _dimension_note(code: str, _sink: dict[str, str] = sink,
                                        _note: Callable[[str], None] = note) -> None:
                        _note(code)
                        _sink.setdefault("code", str(code))

                    candidate = self._hidden_candidate(
                        index, support, fed, columns, observed, predictions,
                        systematic, dispersion, observation_node, outputs[index],
                        note=_dimension_note)
                    if candidate is None:
                        self._note_supervised_dimension_outcome(
                            index, sink.get("code") or "construction-refused")
                else:
                    candidate = self._hidden_candidate(
                        index, support, fed, columns, observed, predictions,
                        systematic, dispersion, observation_node, outputs[index],
                        note=note)
                if candidate is not None:
                    candidates.append(candidate)
        # 候选排序：�?*support 上可期望的改善量**降序（这�?这条候选由证据给出。
        # 预期收益"），并列时按系统性残差、再按维号、最后按通道身份。留出门始终。
        # 唯一裁判。K=1 时新增的最后一个键恒等 �?与改动前逐位相同（排序稳定）。
        # 显式启用 `ActionCoupledPriorityPolicy` 时，键前面多一段**动作耦合前缀**
        # （见 `_action_coupled_priority_prefix`）：未启用时前缀为空元组，排序逐位
        # 等同修复前。
        candidates.sort(key=self._hidden_priority_sort_key)
        if diagnostics is not None:
            diagnostics["candidates_total"] = len(candidates)
        # 真实同图前向对账（合同 C2）：解析式只决定**验证顺序**；只有实测 support
        # 改善的候选才被返回，且返回的 support_error_* 就是实测值（不是解析声称值）。
        feasible_singles: list[DNHiddenPathwayCandidate] = []
        previewed = 0
        for candidate in candidates:
            if len(feasible_singles) >= limit or previewed >= MAX_HIDDEN_PREVIEWS_PER_CYCLE:
                break
            previewed += 1
            reconciled = self._reconcile_hidden_candidate(
                candidate, support, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers))
            if reconciled is None:
                note("preview_rejected")
                self._note_supervised_dimension_outcome(
                    int(candidate.dimension), "not-reconcilable", family="single")
                continue
            feasible_singles.append(reconciled)
            self._note_supervised_dimension_proposed(int(candidate.dimension))
        single_infeasible = previewed - len(feasible_singles)
        # 有界可学投影（D1/R2）：**只在显式启用投影策略时**执行。默认 `None` ⇒
        # 一行都不执行 ⇒ 既有候选族、排序与预算逐位不变。它们走的是**同一条**
        # 真实同图前向对账，并进入**同一个**候选预算/排序/门（不新开额度）。
        if self._projection_policy is not None:
            feasible_singles.extend(self._propose_projection_hidden(
                support, fed, columns, observed, predictions, systematic, dispersion,
                observation_nodes, outputs, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers)))
        # 门控分层读出（M1+M3/R2）：**只在显式启用门控策略时**执行。默认 `None` ⇒
        # 一行都不执行 ⇒ 既有候选族、排序与预算逐位不变。它们走的是**同一条**真实
        # 同图前向对账，并进入**同一个**候选预算/排序/门（不新开额度）。
        if self._gated_readout_policy is not None:
            feasible_singles.extend(self._propose_gated_hidden(
                support, fed, columns, observed, predictions, systematic, dispersion,
                observation_nodes, outputs, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers)))
        # 多坐标联合读出（v1）：**只在显式启用且公平性为本轮预留了接受槽**时由
        # `grow()` 传入 `allow_joint=True`。默认 False ⇒ 一行都不执行，逐位不变。
        joint_feasible: list[DNHiddenPathwayCandidate] = []
        if allow_joint and self._joint_policy is not None:
            joint_feasible = self._propose_joint_hidden(
                support, fed, columns, observed, predictions, systematic, dispersion,
                observation_nodes, outputs, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers), note=note,
                diagnostics=diagnostics)
        # 选择发生在**两类候选都走完同一真实同图对账之后**：默认按统一排序键取前
        # `limit`；显式启用联合候选公平调度时，在同一预算内按确定轮次给同等合法的
        # 联合候选有限尝试机会（不改排序键、不抬高预算、不强制接受）。
        selected, selection = self._select_hidden_candidates(
            feasible_singles, joint_feasible, limit)
        # §Q：逐轮落账——哪些被监督维真的进了选择、哪些构造/对账过了却没拿到名额
        # （未声明维覆盖时 `_supervised_current_round` 恒为 None ⇒ 一行都不执行）。
        for candidate in feasible_singles:
            self._note_supervised_dimension_proposed(int(candidate.dimension))
        for candidate in joint_feasible:
            self._note_supervised_dimension_proposed(int(candidate.dimension))
        for candidate in selected:
            self._note_supervised_dimension_selected(int(candidate.dimension))
        chosen_ids = {id(candidate) for candidate in selected}
        selected_dimensions = {int(candidate.dimension) for candidate in selected}
        for candidate in tuple(feasible_singles) + tuple(joint_feasible):
            if id(candidate) in chosen_ids or int(candidate.dimension) in selected_dimensions:
                # 这一维**已经**拿到了名额（同维的另一条候选胜出）⇒ 逐维账目记
                # "已选中"，绝不把同一维的两条候选混成一条"没拿到名额"。
                continue
            self._note_supervised_dimension_outcome(
                int(candidate.dimension), "not-selected-by-attempt-budget",
                family=_hidden_candidate_family(candidate))
        if diagnostics is not None:
            diagnostics["candidates_infeasible"] = single_infeasible
            diagnostics["candidates_returned"] = len(selected)
            diagnostics["joint_selection"] = selection
        return selected

    @staticmethod
    def _hidden_sort_key(item: DNHiddenPathwayCandidate) -> tuple[Any, ...]:
        """单坐标与联合候选共用的**统一排序键**（修复前口径，逐位不变）。"""
        return (-(item.support_error_before - item.support_error_after),
                -abs(item.systematic_residual),
                item.dimension,
                item.observation_node_id)

    def _select_hidden_candidates(
        self,
        singles: Sequence[DNHiddenPathwayCandidate],
        joints: Sequence[DNHiddenPathwayCandidate],
        limit: int,
    ) -> tuple[tuple[DNHiddenPathwayCandidate, ...], dict[str, Any] | None]:
        """在同一总候选预算内选择隐藏候选（统一排序 + 版本化联合公平调度）。

        两类候选都已经分别走完 `_reconcile_hidden_candidate` 的**同一真实同图前向
        对账**，这里只做选择：

        * 未启用 `JointCandidateFairnessPolicy`（默认）：两类合并后按统一排序键取前
          `limit` 个，与修复前逐位相同；
        * 启用：在 `turn % turn_period == joint_turn_offset` 的轮次，先取**真实通过
          全部门**的联合候选（最多 `max_joint_attempts_per_cycle` 个，且不超过
          `limit`），其余名额再按统一排序键从单坐标候选补满；非联合轮次按统一排序键
          先取单坐标候选，名额有余时才轮到联合。返回数量恒 ≤ `limit`，总接受/尝试
          预算与所有门都不变。
        """
        ordered_singles = sorted(singles, key=self._hidden_priority_sort_key)
        ordered_joints = sorted(joints, key=self._hidden_priority_sort_key)
        policy = self._joint_candidate_fairness_policy
        if policy is None:
            combined = ordered_singles + ordered_joints
            combined.sort(key=self._hidden_priority_sort_key)
            selected_by_key = tuple(combined[:limit])
            self._note_gated_attempt_order(
                ordered_singles, ordered_joints, selected_by_key, limit)
            return selected_by_key, None
        turn = int(self._joint_turn_index)
        joint_due = (turn % policy.turn_period) == policy.joint_turn_offset
        selected: list[DNHiddenPathwayCandidate] = []
        if joint_due and ordered_joints:
            selected.extend(
                ordered_joints[:min(policy.max_joint_attempts_per_cycle, limit)])
        remaining = limit - len(selected)
        if remaining > 0 and ordered_singles:
            selected.extend(ordered_singles[:remaining])
            remaining = limit - len(selected)
        if remaining > 0 and not joint_due and ordered_joints:
            selected.extend(ordered_joints[:remaining])
        chosen = {id(item) for item in selected}
        skipped: list[dict[str, Any]] = []
        for item in ordered_singles:
            if id(item) in chosen:
                continue
            skipped.append({
                "family": "single", "dimension": item.dimension,
                "reason": ("budget-limit" if joint_due
                           else "filled-by-single-budget"),
            })
        for index, item in enumerate(ordered_joints):
            if id(item) in chosen:
                continue
            if not joint_due:
                reason = "joint-family-turn-not-due"
            elif index >= policy.max_joint_attempts_per_cycle:
                reason = "joint-attempt-limit"
            else:
                reason = "budget-limit"
            skipped.append({
                "family": "joint", "dimension": item.dimension,
                "readout_coordinates": list(item.readout_coordinates),
                "reason": reason,
            })
        selection = {
            "turn_index": turn,
            "turn_period": policy.turn_period,
            "joint_turn_offset": policy.joint_turn_offset,
            "joint_due": joint_due,
            "max_joint_attempts_per_cycle": policy.max_joint_attempts_per_cycle,
            "available": {"single": len(ordered_singles), "joint": len(ordered_joints)},
            "selected": [
                {
                    "family": _hidden_candidate_family(item),
                    "dimension": item.dimension,
                    "readout_coordinates": list(item.readout_coordinates),
                    "support_error_before": item.support_error_before,
                    "support_error_after": item.support_error_after,
                }
                for item in selected
            ],
            "skipped": skipped,
            "limit": limit,
            "selected_count": len(selected),
            "joint_selected": sum(1 for item in selected if item.joint),
            "single_selected": sum(1 for item in selected if not item.joint),
            "budget_conserved": len(selected) <= limit,
        }
        self._joint_selection_records.append(selection)
        if len(self._joint_selection_records) > 32:
            del self._joint_selection_records[:len(self._joint_selection_records) - 32]
        self._note_gated_attempt_order(
            ordered_singles, ordered_joints, selected, limit)
        return tuple(selected), selection

    def _note_gated_attempt_order(
        self,
        ordered_singles: Sequence[DNHiddenPathwayCandidate],
        ordered_joints: Sequence[DNHiddenPathwayCandidate],
        selected: Sequence[DNHiddenPathwayCandidate],
        limit: int,
    ) -> None:
        """R2e **只读**逐轮落账：这一轮"谁被选中去判定"、门控族有几个候选在场。

        只在**声明了**门控尝试优先级时写（未声明时轮记录一个键都不加、控制态与
        事件载荷逐位不变）。它**只记账**：不改选择、不改判定、不进任何预算。
        目的正是 R2d 报告里"`entered_evaluation = 0` 但说不清是被谁挤掉的"那个缺口
        —— 现在每轮都能读出"场上有 2 个门控候选，被选中的是 `single` 族"这种事实。
        """
        if self._gated_attempt_priority_policy is None:
            return
        record = self._gated_current_round
        if record is None or self._gated_readout_policy is None:
            return
        ordered = list(ordered_singles) + list(ordered_joints)
        chosen = {id(item) for item in selected}
        record["attempt_order"] = {
            "policy": self._gated_attempt_priority_policy.to_dict(),
            "limit": int(limit),
            "available": {
                "gated": sum(1 for item in ordered
                             if getattr(item, "gated", False)),
                "other": sum(1 for item in ordered
                             if not getattr(item, "gated", False)),
            },
            # 选中的候选（按**选择顺序**，第 0 个 = 真机上真正被试的那一条）：
            "selected": [
                {
                    "family": _hidden_candidate_family(item),
                    "gated": bool(getattr(item, "gated", False)),
                    "dimension": int(getattr(item, "dimension", -1)),
                    "support_error_before": float(item.support_error_before),
                    "support_error_after": float(item.support_error_after),
                }
                for item in selected
            ],
            # 在场但**没被选中**的门控候选（只读诊断：为什么不是它）：
            "gated_not_selected": [
                {
                    "dimension": int(getattr(item, "dimension", -1)),
                    "rank_in_order": index,
                    "support_gain": float(item.support_error_before
                                          - item.support_error_after),
                }
                for index, item in enumerate(ordered)
                if getattr(item, "gated", False) and id(item) not in chosen
            ][:8],
        }

    # -- 多坐标联合读出（v1） -------------------------------------------------
    @staticmethod
    def _joint_reject(record: MutableMapping[str, Any], reason: str) -> None:
        counts = record.setdefault("rejected", {})
        counts[reason] = int(counts.get(reason, 0)) + 1

    def _joint_round_record(self, support: Sequence[DNTransitionEvidence]) -> dict:
        record: dict[str, Any] = {
            "round": len(self._joint_report) + 1,
            "support_size": len(support),
            "considered": 0, "constructed": 0, "reconciled": 0, "kept": 0,
            "rejected": {},
        }
        self._joint_report.append(record)
        # 只读诊断有界：只保留最近 32 轮。
        if len(self._joint_report) > 32:
            del self._joint_report[:len(self._joint_report) - 32]
        return record

    def _joint_candidate(
        self, index: int, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_node: Any, output_node: Any, policy: JointReadoutPolicy,
        note: Callable[[str], None] = _noop_note,
    ) -> tuple[DNHiddenPathwayCandidate | None, str | None]:
        """按合同 §2.2 构造一个联合候选；失败闭合，返回 ``(None, 拒绝码)``。

        权重只来自 support 的 before（经生产同一条 `dn_forward_input`）⊕ 动作码与
        after 的闭式最小二乘；坐标只按证据相关度选，不引用任何动作名/环境/设备规则。
        """
        shape = self._subgraph.shape
        width = shape.input_dim
        count = float(len(support))
        targets = [float(row[index]) for row in observed]
        target_mean = _mean(targets)
        centered_target = [value - target_mean for value in targets]
        target_scale = math.sqrt(
            sum(value * value for value in centered_target) / count)
        if target_scale <= 0.0:
            return None, "joint-target-flat"
        observation_choice = None
        action_choice = None
        for coordinate, mean, scale, column in columns:
            values = [float(vector[coordinate]) for vector in fed]
            if _distinct_value_count(values) < policy.min_distinct_values:
                continue
            correlation = sum(column[i] * centered_target[i]
                              for i in range(len(targets))) / count / target_scale
            entry = (abs(correlation), coordinate, mean, scale, column, correlation)
            if coordinate < width:
                if observation_choice is None or entry[0] > observation_choice[0]:
                    observation_choice = entry
            else:
                if action_choice is None or entry[0] > action_choice[0]:
                    action_choice = entry
        if observation_choice is None:
            return None, "joint-missing-varying-observation"
        if action_choice is None:
            # 参数通道只有恒量（或没有动作码坐标）时如实拒绝。
            return None, "joint-missing-varying-action"
        _mo, o, mu_o, sd_o, z_o, corr_o = observation_choice
        _ma, a, mu_a, sd_a, z_a, _corr_a = action_choice
        r = sum(z_o[i] * z_a[i] for i in range(len(targets))) / count
        r = max(-1.0, min(1.0, r))
        if 1.0 - abs(r) <= 1e-12:
            return None, "joint-rank-deficient"
        condition = (1.0 + abs(r)) / (1.0 - abs(r))
        if not math.isfinite(condition) or condition > policy.max_condition_number:
            return None, "joint-ill-conditioned"
        sy_o = sum(z_o[i] * targets[i] for i in range(len(targets)))
        sy_a = sum(z_a[i] * targets[i] for i in range(len(targets)))
        denominator = count * (1.0 - r * r)
        w_o = (sy_o - r * sy_a) / denominator
        w_a = (sy_a - r * sy_o) / denominator
        if w_o == 0.0 or w_a == 0.0:
            return None, "joint-degenerate-weight"
        p = [w_o * z_o[i] + w_a * z_a[i] for i in range(len(targets))]
        offset = w_o * mu_o / sd_o + w_a * mu_a / sd_a
        peak = max(p[i] + offset for i in range(len(targets)))
        if peak <= 0.0:
            return None, "joint-pre-nonpositive"
        alpha = 1.0 / peak
        latent = [0.0] * shape.hidden_width
        latent[o] = alpha * w_o / sd_o
        latent[a] = alpha * w_a / sd_a
        pre = [alpha * (p[i] + offset) for i in range(len(targets))]
        act = [0.0 if value < 0.0 else (1.0 if value > 1.0 else value)
               for value in pre]
        activation_mean = _mean(act)
        variance = sum((value - activation_mean) ** 2 for value in act) / count
        if variance <= 0.0:
            return None, "joint-activation-flat"
        covariance = sum((targets[i] - target_mean) * (act[i] - activation_mean)
                         for i in range(len(targets))) / count
        readout_weight = covariance / variance
        if readout_weight == 0.0:
            return None, "joint-readout-weight-zero"
        basis = target_mean - readout_weight * activation_mean
        before = _mean([abs(targets[i] - float(predictions[i][index]))
                        for i in range(len(support))])
        after = _mean([abs(targets[i] - (basis + readout_weight * act[i]))
                       for i in range(len(support))])
        if not (after < before):
            return None, "joint-no-support-gain"
        current_basis = float(output_node.latent_state[0])
        return DNHiddenPathwayCandidate(
            dimension=index, readout_coordinate=o,
            readout_coordinate_kind="observation",
            readout_latent=tuple(latent), readout_weight=readout_weight,
            bias_weight=0.0, output_basis=basis, current_basis=current_basis,
            basis_delta=round(basis - current_basis, 12),
            systematic_residual=float(systematic[index]),
            support_dispersion=float(dispersion[index]),
            correlation=corr_o, coordinate_mean=float(mu_o),
            coordinate_scale=float(sd_o),
            support_error_before=before, support_error_after=after,
            activation_mean=float(activation_mean),
            activation_dispersion=math.sqrt(variance),
            output_node_id=output_node.node_id,
            observation_node_id=observation_node.node_id,
            joint=True, readout_coordinates=(o, a),
            matrix_condition=float(condition),
            action_coupling=self._action_coupling_record(
                observation_choice[0], action_choice[0])), None

    def _joint_ablation(
        self, joint: DNHiddenPathwayCandidate,
        support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float], coordinate: int,
        observation_node: Any, output_node: Any,
    ) -> DNHiddenPathwayCandidate | None:
        """联合候选在**单个坐标**上的对应单坐标候选（供"联合是否更优"对照）。

        这里走的是既有 affine 单坐标拟合（`_affine_hidden_candidate`），即生产
        候选选择器对同一坐标本该提出的那条候选；调用方再用**真实同图前向**对账它。
        绝不把联合的激活直接劈开充当对照。
        """
        info = next((item for item in columns if item[0] == coordinate), None)
        if info is None:
            return None
        _, mean, scale, column = info
        targets = [float(row[joint.dimension]) for row in observed]
        target_mean = _mean(targets)
        centered_target = [value - target_mean for value in targets]
        target_scale = math.sqrt(
            sum(value * value for value in centered_target) / len(targets))
        if target_scale <= 0.0:
            return None
        correlation = sum(column[i] * centered_target[i]
                          for i in range(len(targets))) / len(targets) / target_scale
        return self._affine_hidden_candidate(
            joint.dimension, coordinate, correlation, mean, scale, support, fed,
            targets, predictions, systematic, dispersion, observation_node,
            output_node)

    def _joint_support_candidate_predictions(
        self,
        candidate: DNHiddenPathwayCandidate,
        support: Sequence[DNTransitionEvidence],
        *,
        evidence_refs: Sequence[str],
        counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> tuple[tuple[float, ...], ...] | None:
        """Forward a candidate on a throw-away graph using support only.

        This is a ranking probe, not an acceptance preview: it never mutates
        the live graph, consumes the preview budget, or reads holdout values.
        The returned values are real production forwards, not analytic or
        fabricated predictions.
        """
        preview = ComputeSubgraph(
            subject_id=self._subgraph.subject_id, shape=self._subgraph.shape)
        # §H2/S2：同上（排序预览用的图）。
        preview.adopt_graph(self._preview_graph())
        try:
            preview.commit_hidden_readout_pathway(
                output_node=candidate.output_node_id,
                readout_latent=candidate.readout_latent,
                bias_weight=candidate.bias_weight,
                readout_weight=candidate.readout_weight,
                output_basis=candidate.output_basis,
                observation_node=candidate.observation_node_id,
                evidence_refs=tuple(evidence_refs),
                support=tuple(f"support-transition:{item.evidence_ref}"
                              for item in support[:4]),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers),
                extra_readout_features=tuple(
                    (latent, weight) for latent, weight in
                    getattr(candidate, "gated_features", ())[1:]),
                preserve_readout_features=tuple(
                    getattr(candidate, "preserved_readout_nodes", ())),
                max_readout_features=max(
                    1, len(getattr(candidate, "gated_features", ()))
                    + len(getattr(candidate, "preserved_readout_nodes", ()))))
        except Exception:  # noqa: BLE001 - unavailable signal fails closed
            return None
        try:
            return self._hidden_support_predictions(preview, support)
        except Exception:  # noqa: BLE001 - unavailable signal fails closed
            return None

    def _joint_support_action_priority(
        self,
        candidate: DNHiddenPathwayCandidate,
        support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        observed: Sequence[Sequence[float]],
        predictions: Sequence[Sequence[float]],
        *,
        evidence_refs: Sequence[str] = (),
        counterexamples: Sequence[str] = (),
        holdout_markers: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Return a support-only action-conditioned ranking signal.

        The existing paired metric is deliberately reused with the current
        real support predictions and the candidate's real support forwards.
        Missing pair/prediction data is unavailable, never a zero-filled
        synthetic score, so the caller keeps the legacy order in that case.
        """
        policy = self._action_consequence_policy
        base: dict[str, Any] = {
            "version": JOINT_SUPPORT_PRIORITY_VERSION,
            "basis": "support-action-conditioned-paired-metrics",
            "paired_count": 0,
            "paired_groups": 0,
            "priority_score": None,
            "available": False,
            "reason": None,
        }
        if not (self.parameter_consequence_mode and policy is not None):
            base["reason"] = "action-consequence-policy-unavailable"
            return base
        if not support or len(predictions) != len(support) \
                or len(fed) != len(support) or len(observed) != len(support):
            base["reason"] = "support-predictions-unavailable"
            return base
        dimension = candidate.dimension
        if any(len(row) <= dimension for row in predictions) \
                or any(len(row) <= dimension for row in observed):
            base["reason"] = "candidate-dimension-predictions-unavailable"
            return base
        after = self._joint_support_candidate_predictions(
            candidate, support, evidence_refs=evidence_refs,
            counterexamples=counterexamples, holdout_markers=holdout_markers)
        if after is None or len(after) != len(support):
            base["reason"] = "candidate-support-predictions-unavailable"
            return base
        try:
            metrics = self.action_conditioned_paired_metrics(
                support, dimension,
                before_predictions=tuple(float(row[dimension])
                                         for row in predictions),
                after_predictions=tuple(float(row[dimension])
                                        for row in after))
        except Exception as exc:  # noqa: BLE001 - missing signal falls back honestly
            base["reason"] = f"support-paired-metrics-unmeasurable: {exc}"
            return base
        paired_count = int(metrics.get("paired_count", 0))
        score = float(metrics.get("paired_gain", 0.0))
        base.update({
            "paired_count": paired_count,
            "paired_groups": int(metrics.get("paired_groups", 0)),
            "metrics": metrics,
            "priority_score": score if paired_count > 0 and math.isfinite(score)
            else None,
            "available": paired_count > 0 and math.isfinite(score),
            "reason": None if paired_count > 0 and math.isfinite(score)
            else "no-differing-action-pairs",
        })
        if base["available"]:
            base["after_predictions"] = after
        return base

    def _annotate_joint_support_priority(
        self,
        candidate: DNHiddenPathwayCandidate,
        support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        observed: Sequence[Sequence[float]],
        predictions: Sequence[Sequence[float]],
        *,
        evidence_refs: Sequence[str] = (),
        counterexamples: Sequence[str] = (),
        holdout_markers: Sequence[str] = (),
    ) -> DNHiddenPathwayCandidate:
        """Attach the pre-preview support priority without changing candidate gates."""
        if not self.parameter_consequence_mode:
            return candidate
        priority = self._joint_support_action_priority(
            candidate, support, fed, observed, predictions,
            evidence_refs=evidence_refs, counterexamples=counterexamples,
            holdout_markers=holdout_markers)
        return replace(
            candidate,
            priority_basis=(JOINT_SUPPORT_PRIORITY_VERSION
                            if priority["available"] else
                            "legacy-support-mae-fallback"),
            priority_version=JOINT_SUPPORT_PRIORITY_VERSION,
            priority_score=(float(priority["priority_score"])
                            if priority["available"] else None),
            support_paired_priority=priority,
            support_paired_metrics=priority.get("metrics"),
            support_prediction_rows=(
                self._support_prediction_rows(
                    support, predictions, priority["after_predictions"],
                    candidate.dimension)
                if priority.get("available") else ()))

    def _hidden_support_predictions(
        self, subgraph: ComputeSubgraph,
        support: Sequence[DNTransitionEvidence],
    ) -> tuple[tuple[float, ...], ...] | None:
        """Read real production predictions for every support transition."""
        rows: list[tuple[float, ...]] = []
        for item in support:
            try:
                result = self._forward_on(subgraph, item)
                value = self._prediction_value(subgraph.graph, result)
            except DNGrowthError:
                return None
            if value is None:
                return None
            rows.append(tuple(float(number) for number in value))
        return tuple(rows)

    @staticmethod
    def _support_prediction_rows(
        support: Sequence[DNTransitionEvidence],
        before: Sequence[Sequence[float]],
        after: Sequence[Sequence[float]],
        dimension: int,
    ) -> tuple[dict[str, Any], ...]:
        """Keep complete real before/after vectors for preview auditability."""
        return tuple({
            "evidence_ref": item.evidence_ref,
            "before_predictions": [float(value) for value in before[index]],
            "after_predictions": [float(value) for value in after[index]],
            "before_prediction": float(before[index][dimension]),
            "after_prediction": float(after[index][dimension]),
        } for index, item in enumerate(support))

    def _joint_candidate_sort_key(
        self, item: DNHiddenPathwayCandidate,
    ) -> tuple[Any, ...]:
        """Use support action priority only in explicit parameter mode."""
        legacy = (
            -(item.support_error_before - item.support_error_after),
            -abs(item.systematic_residual), item.dimension)
        if not self.parameter_consequence_mode:
            return legacy
        priority = item.support_paired_priority or {}
        if priority.get("available") is not True:
            return (1, 0.0) + legacy
        return (0, -float(priority.get("priority_score", 0.0))) + legacy

    # -- 有界可学投影读出（D1/R2） ---------------------------------------------
    def _projection_candidate(
        self, index: int, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_node: Any, output_node: Any,
        policy: ProjectionReadoutPolicy,
    ) -> tuple[DNHiddenPathwayCandidate | None, str | None]:
        """用**全部输入坐标**上的有界最小二乘构造一个投影候选；失败闭合。

        与既有两条隐藏通路（单坐标 `_affine_hidden_candidate`、两坐标
        `_joint_candidate`）共用**同一个**候选类型、同一张真实图对账、同一套门；
        差别只在于"读出读几个坐标、权重从哪来"：

        .. code-block:: text

            t_i        = 该输出维在 support 上的观察值（原始单位）
            z_i,k      = (x_i,k − μ_k) / σ_k           ← 标准化输入坐标（σ_k > 0）
            ρ(r, z_k)  = Σ_i r_i·z_i,k / (‖r‖·√n)      ← 残差与坐标的相关系数
            k*         = argmax_k |ρ|                  ← 逐坐标前向贪心（并列取小坐标）
            入选条件   : |ρ| > 1/√(n−1)                 ← 与 T14/T19 同一条"没有可调常数"判据
                        ∧ 该坐标在 support 上不同取值 ≥ 3（T73 退化坐标拒绝，逐条）
            停止条件   : 残差上再无满足条件的坐标，或入选数达到 `max_coordinates`
            w          = argmin_w ‖Z_sel·w − t‖²        ← 正交最小二乘复核（闭式正规方程）
            界         : w ← w · min(1, L2_bound/‖w‖₂, L1_bound/‖w‖₁)   ← 等比投影回界内
            latent_j   = w_j / σ_j，再整体缩放使 support 前激活峰值 = 1
            act_i      = clamp(Σ_j latent_j·x_i,j)      ← 生产同一条前向
            readout_weight / output_basis = **与 affine 单坐标候选同一条**一维闭式最小二乘

        为什么"贪心 + 复核"而不是"一次全坐标最小二乘"：support 条数（≤16）远小于
        输入坐标数（生产 521），全坐标最小二乘是**欠定**的——它必然在 support 上完美
        拟合、在留出上等于噪声（视角 A §13.5 的警告）。贪心把非零坐标数**有界**地
        限住（`max_coordinates`），正交复核保证入选的权重是**最小二乘**解而不是
        "逐坐标叠加"（后者会被共同模态淹没，实测改善接近 0）。

        它**不是**乘积/交互/递归：前向仍是"线性投影 + clamp + 线性读数"。
        """
        count = float(len(support))
        if len(support) < policy.min_support_items:
            return None, "projection-support-too-small"
        targets = [float(row[index]) for row in observed]
        target_mean = _mean(targets)
        centered_target = [value - target_mean for value in targets]
        total_squares = sum(value * value for value in centered_target)
        if total_squares <= 0.0:
            # 该维在 support 上完全没有变化：没有任何"随输入变化"的读出可长。
            return None, "projection-target-flat"
        width = int(self._subgraph.shape.input_dim)
        # T73 退化坐标拒绝：**逐坐标**应用，一个都不豁免（`m <= 2` 时 `|corr| ≡ 1`
        # ⇒ "拟合得好"没有信息）。判据读标准化列是安全的：`(v−μ)/σ` 在同一列上
        # 逐条单射 ⇒ 不同取值个数逐位不变。
        eligible = [
            (coordinate, mean, scale, column)
            for coordinate, mean, scale, column in columns
            if _distinct_value_count(column) >= policy.min_distinct_values]
        if not eligible:
            return None, "projection-no-eligible-coordinate"
        threshold = 1.0 / math.sqrt(max(1.0, count - 1.0))
        # **逐坐标前向贪心**：每一步都在**全部**合格坐标（"全部输入坐标"）上取
        # 残差相关最强的那个，再用正交最小二乘复核权重。它不做入口预筛——预筛会
        # 漏掉"边际相关低、但联合起来才有贡献"的坐标（那正是"两个坐标的函数"这一
        # 类的常见形态），而**有界**已经由 `max_coordinates`（步数上限）承担。
        chosen: list[int] = []
        weights: list[float] = []
        condition = 1.0
        residual = list(centered_target)
        for _step in range(policy.max_coordinates):
            residual_norm = math.sqrt(sum(map(_mul, residual, residual)))
            if residual_norm <= 0.0:
                break
            best_position = None
            best_value = 0.0
            for position, (coordinate, _mean_value, _scale, column) in enumerate(eligible):
                if position in chosen:
                    continue
                projection = sum(map(_mul, residual, column))
                value = abs(projection) / (residual_norm * math.sqrt(count))
                if value <= threshold:
                    continue
                if best_position is None or value > best_value or (
                        value == best_value
                        and coordinate < eligible[best_position][0]):
                    best_position, best_value = position, value
            if best_position is None:
                break
            chosen.append(best_position)
            solved = self._projection_least_squares(
                [eligible[position][3] for position in chosen], centered_target, policy)
            if solved is None:
                # 秩不足/病态：**不**退回"少一个坐标"的另一条规则（那会引入第二份
                # 判据），如实拒绝这一次拟合。
                return None, "projection-ill-conditioned"
            weights, condition = solved
            fitted = [sum(weights[position] * eligible[chosen[position]][3][i]
                          for position in range(len(chosen)))
                      for i in range(len(targets))]
            residual = [centered_target[i] - fitted[i] for i in range(len(targets))]
        if len(chosen) < 2:
            # 本族按定义要求**至少两个**非零坐标：单坐标解由**既有**的单坐标族
            # （`_affine_hidden_candidate`）表达，这里再发一条同名同形的候选只会白占
            # 一次预览/接受预算，还会让"投影族"这个名字失去含义。
            return None, ("projection-no-coordinate-selected" if not chosen
                          else "projection-single-coordinate-only")
        # 声明界：越界时**等比投影**回界内（可行解；不越界、不放宽）。实现只有一份
        # （`_projection_rescale_to_bounds`）——门控路径（R2d）调用的是同一个 helper，
        # 不是第二份写法。
        weights, l2_norm, l1_norm, rescaled = self._projection_rescale_to_bounds(
            weights, policy)
        squared_error = sum(
            (centered_target[i] - sum(weights[position]
                                      * eligible[chosen[position]][3][i]
                                      for position in range(len(chosen)))) ** 2
            for i in range(len(targets)))
        multiple_correlation = math.sqrt(
            max(0.0, 1.0 - squared_error / total_squares))
        coordinates = sorted(eligible[position][0] for position in chosen)
        latent = [0.0] * self._subgraph.shape.hidden_width
        for position, weight in zip(chosen, weights):
            coordinate, _mean_value, scale, _column = eligible[position]
            latent[coordinate] = weight / scale
        pre = [sum(latent[coordinate] * float(vector[coordinate])
                   for coordinate in coordinates) for vector in fed]
        peak = max(pre)
        if peak <= 0.0:
            # 前激活在 support 上非正 ⇒ 读出要么恒 0 要么只走负半轴，长不出随输入
            # 变化的通路（clamp 把负半轴压成常数）。如实拒绝。
            return None, "projection-pre-nonpositive"
        alpha = 1.0 / peak
        latent = [value * alpha for value in latent]
        activations = [0.0 if value < 0.0 else (1.0 if value > 1.0 else value)
                       for value in (pre_value * alpha for pre_value in pre)]
        activation_mean = _mean(activations)
        variance = sum((value - activation_mean) ** 2
                       for value in activations) / count
        if variance <= 0.0:
            return None, "projection-activation-flat"
        covariance = sum((targets[i] - target_mean) * (activations[i] - activation_mean)
                         for i in range(len(targets))) / count
        readout_weight = covariance / variance
        if readout_weight == 0.0:
            return None, "projection-readout-weight-zero"
        basis = round(target_mean - readout_weight * activation_mean, 12)
        current_basis = float(output_node.latent_state[0])
        before = _mean([abs(targets[i] - float(predictions[i][index]))
                        for i in range(len(support))])
        after = _mean([abs(targets[i] - (basis + readout_weight * activations[i]))
                       for i in range(len(support))])
        if not (after < before):
            return None, "projection-no-support-gain"
        first_coordinate, first_mean, first_scale, _column = eligible[chosen[0]]
        return DNHiddenPathwayCandidate(
            dimension=index, readout_coordinate=first_coordinate,
            readout_coordinate_kind=(
                "observation" if first_coordinate < width else "action-code"),
            readout_latent=tuple(latent), readout_weight=readout_weight,
            bias_weight=0.0, output_basis=basis, current_basis=current_basis,
            basis_delta=round(basis - current_basis, 12),
            systematic_residual=float(systematic[index]),
            support_dispersion=float(dispersion[index]),
            correlation=float(multiple_correlation),
            coordinate_mean=float(first_mean), coordinate_scale=float(first_scale),
            support_error_before=before, support_error_after=after,
            activation_mean=float(activation_mean),
            activation_dispersion=math.sqrt(variance),
            output_node_id=output_node.node_id,
            observation_node_id=observation_node.node_id,
            projection=True, readout_coordinates=tuple(coordinates),
            matrix_condition=float(condition),
            projection_bounds={
                "version": PROJECTION_READOUT_POLICY_VERSION,
                "l2_norm": float(l2_norm), "l1_norm": float(l1_norm),
                "l2_bound": float(policy.l2_bound),
                "l1_bound": float(policy.l1_bound),
                "coordinates": len(coordinates), "rescaled": bool(rescaled)}), None

    @staticmethod
    def _projection_least_squares(
        columns: Sequence[Sequence[float]], targets: Sequence[float],
        policy: ProjectionReadoutPolicy,
    ) -> tuple[list[float], float] | None:
        """入选坐标上的闭式最小二乘（正规方程 + 主元消去），秩不足/病态即拒绝。

        返回 ``(权重, 条件数估计)``。条件数估计取消去过程中最大与最小主元之比
        （对对称正定的 Gram 矩阵，它是 ``cond_2`` 的下界估计，足够回答"能不能解"）。
        没有 ridge、没有任何可调参数：解不出来就**不提议**（失败闭合）。
        """
        size = len(columns)
        if size == 0:
            return None
        gram = [[sum(columns[left][i] * columns[right][i]
                     for i in range(len(targets)))
                 for right in range(size)] for left in range(size)]
        rhs = [sum(columns[left][i] * targets[i] for i in range(len(targets)))
               for left in range(size)]
        # 增广矩阵 + 主元消去（同一份实现同时给出解与主元比）。
        matrix = [gram[row][:] + [rhs[row]] for row in range(size)]
        pivots: list[float] = []
        for column in range(size):
            pivot_row = max(range(column, size),
                            key=lambda row: (abs(matrix[row][column]), -row))
            if abs(matrix[pivot_row][column]) <= 0.0:
                return None
            matrix[column], matrix[pivot_row] = matrix[pivot_row], matrix[column]
            pivot = matrix[column][column]
            pivots.append(abs(pivot))
            for row in range(column + 1, size):
                factor = matrix[row][column] / pivot
                if factor == 0.0:
                    continue
                for index in range(column, size + 1):
                    matrix[row][index] -= factor * matrix[column][index]
        solution = [0.0] * size
        for row in range(size - 1, -1, -1):
            total = matrix[row][size] - sum(
                matrix[row][index] * solution[index] for index in range(row + 1, size))
            solution[row] = total / matrix[row][row]
        if any(not math.isfinite(value) for value in solution):
            return None
        condition = max(pivots) / min(pivots)
        if not math.isfinite(condition) or condition > policy.max_condition_number:
            return None
        return solution, float(condition)

    @staticmethod
    def _projection_rescale_to_bounds(
        weights: Sequence[float], policy: Any,
    ) -> tuple[list[float], float, float, bool]:
        """声明的有界预算 `l2_bound` / `l1_bound`：越界时**等比投影**回界内。

        返回 ``(权重, l2_norm, l1_norm, rescaled)``。**这是唯一一份实现**：投影族
        （`_projection_candidate`）与门控族（`_gated_layer_projection`）都调用它 ——
        声明了就必须执行，而且不许写成两份（两份会各自漂移）。等比缩放只把尺度压回
        声明预算内，不改变方向的构成（`factor = min(1, l2_bound/l2_norm,
        l1_bound/l1_norm)`；不引入任何新常数、不放宽任何界）。
        """
        l2_norm = math.sqrt(sum(value * value for value in weights))
        l1_norm = sum(abs(value) for value in weights)
        factor = 1.0
        if l2_norm > policy.l2_bound:
            factor = min(factor, policy.l2_bound / l2_norm)
        if l1_norm > policy.l1_bound:
            factor = min(factor, policy.l1_bound / l1_norm)
        rescaled = factor < 1.0
        if rescaled:
            weights = [value * factor for value in weights]
            l2_norm *= factor
            l1_norm *= factor
        return list(weights), float(l2_norm), float(l1_norm), bool(rescaled)

    def _propose_projection_hidden(
        self, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_nodes: Sequence[Any], outputs: Sequence[Any], *,
        evidence_refs: Sequence[str], counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> list[DNHiddenPathwayCandidate]:
        """提出-对账这一轮的投影候选（**只在显式启用投影策略时**被调用）。

        与联合候选走同一纪律：解析构造 → **真实同图前向对账**（
        `_reconcile_hidden_candidate`）→ 只有实测 support 收益为正的才返回。
        轮级计数写在有界只读报告里（最近 32 轮），供审计"为什么没提议"。

        §L（只在**显式声明**预览/尝试优先级时改变顺序，默认逐位不变）：

        * **构造阶段一行未变**：仍按"观察节点序 × 输出维升序"逐条构造，`considered`
          与 `constructed` 以及**构造侧**的拒绝直方图（含 `projection-preview-budget`）
          与修复前逐条同义；
        * **预览名额的发放顺序**改为按 `(tier, 构造序)` 升序 —— 满足声明条件（读出
          坐标含声明的优先维 / 同时读观察区与动作码区）的候选**先拿到**名额；同一
          tier 内仍是构造序（确定性 tie-break，等于修复前顺序）。名额总数
          （`max_previews_per_cycle`）一个也不加。

        轮级账目除了原有的 `considered / constructed / reconciled / kept` 与**按原因
        分组**的 `rejected`，还显式记 `previewed`（真的做了真实同图对账的候选数）、
        按 tier 的构造/预览直方图，以及 `grow()` 回填的 `entered_evaluation /
        accepted / gate_rejected`（"进了判定没进"与"被门拒了"从此可分）。
        """
        policy = self._projection_policy
        priority = self._projection_preview_priority_policy
        record: dict[str, Any] = {
            "round": len(self._projection_report) + 1,
            "support_size": len(support),
            "considered": 0, "constructed": 0, "reconciled": 0, "kept": 0,
            "rejected": {},
        }
        if priority is not None:
            # §L 的逐轮账目**只在声明时加键**：未声明时轮级载荷与修复前**逐字节
            # 相同**（连这些键都不写），这也是"默认关闭记录逐位不变"的一部分。
            record.update({
                "previewed": 0,
                "preview_budget_per_cycle": int(policy.max_previews_per_cycle),
                "tier_rule_version": priority.version,
                "constructed_by_tier": {}, "previewed_by_tier": {},
                "previewed_dimensions": [], "accepted_dimensions": [],
                "entered_evaluation_by_tier": {}, "accepted_by_tier": {},
                "entered_evaluation": 0, "accepted": 0,
                "gate_rejected": {},
            })
        self._projection_report.append(record)
        if len(self._projection_report) > 32:
            del self._projection_report[:len(self._projection_report) - 32]
        # `grow()` 把"这一轮的投影候选进了判定/被接受/被门拒"回填到**这个** dict 上。
        self._projection_current_round = record
        # 第一阶段：构造（顺序、计数与拒绝码与修复前逐条相同）。
        constructed: list[tuple[int, int, DNHiddenPathwayCandidate]] = []
        order = 0
        for observation_node in observation_nodes:
            for index in self._supervised_dimension_scan_order(len(outputs)):
                record["considered"] += 1
                self._note_supervised_dimension_visit(index, "projection")
                candidate, reason = self._projection_candidate(
                    index, support, fed, columns, observed, predictions,
                    systematic, dispersion, observation_node, outputs[index], policy)
                order += 1
                if candidate is None:
                    counts = record["rejected"]
                    code = reason or "projection-unknown-rejection"
                    counts[code] = int(counts.get(code, 0)) + 1
                    self._note_supervised_dimension_outcome(index, code,
                                                            family="projection")
                    continue
                record["constructed"] += 1
                constructed.append((order, index, candidate))
        # 第二阶段：预览名额的发放（§L 的唯一顺序改动；未声明时 tier 恒为 0，
        # 因此 `(0, order)` 升序 == 修复前的构造序，逐位不变）。
        # §Q：声明的被监督维占**最前**一位（未声明维覆盖时这一位恒为 0 ⇒ 顺序
        # 与修复前逐位相同）。
        tier_of: dict[int, int] = {}
        supervised_tier_of: dict[int, int] = {}
        for order, _index, candidate in constructed:
            tier = (0 if priority is None
                    else self._projection_preview_tier(candidate))
            tier_of[order] = tier
            supervised_tier_of[order] = (
                0 if self._supervised_dimension_coverage is None
                else self._supervised_dimension_tier(candidate))
            if priority is None:
                # 未声明优先级时没有 tier 可言：直方图留空（顺序 = 构造序，逐位不变）。
                continue
            key = str(tier)
            counts = record["constructed_by_tier"]
            counts[key] = int(counts.get(key, 0)) + 1
        results: list[DNHiddenPathwayCandidate] = []
        previews = 0
        for order, _index, candidate in sorted(
                constructed,
                key=lambda item: (supervised_tier_of[item[0]], tier_of[item[0]],
                                  item[0])):
            if previews >= policy.max_previews_per_cycle:
                counts = record["rejected"]
                counts["projection-preview-budget"] = int(
                    counts.get("projection-preview-budget", 0)) + 1
                self._note_supervised_dimension_outcome(
                    int(candidate.dimension), "scan-budget-exhausted",
                    family="projection")
                continue
            previews += 1
            if priority is not None:
                record["previewed"] += 1
                record["previewed_dimensions"].append(int(candidate.dimension))
                counts = record["previewed_by_tier"]
                key = str(tier_of[order])
                counts[key] = int(counts.get(key, 0)) + 1
            reconciled = self._reconcile_hidden_candidate(
                candidate, support, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers))
            if reconciled is None:
                counts = record["rejected"]
                counts["projection-not-reconcilable"] = int(
                    counts.get("projection-not-reconcilable", 0)) + 1
                self._note_supervised_dimension_outcome(
                    int(candidate.dimension), "not-reconcilable",
                    family="projection")
                continue
            record["reconciled"] += 1
            record["kept"] += 1
            results.append(reconciled)
        return results

    def _note_projection_decision(
        self, candidate: Any, status: str, reason: str,
    ) -> None:
        """把"这一轮里**投影**候选的判定"回填到本轮轮级记录（§L 的逐轮账目）。

        只记账，不参与任何判定：`entered_evaluation`（真的走了全部门）、`accepted`
        与其维号、以及**按门拒绝原因分组**的 `gate_rejected`（拒绝码 = 判定
        `reason` 的稳定前缀，即 `code: detail` 里的 `code`）。没有声明投影策略时
        一行都不执行。
        """
        record = self._projection_current_round
        declared = self._projection_preview_priority_policy is not None
        if (not declared or record is None
                or not getattr(candidate, "projection", False)):
            return
        tier = str(self._projection_preview_tier(candidate))
        record["entered_evaluation"] = int(record.get("entered_evaluation", 0)) + 1
        counts = record["entered_evaluation_by_tier"]
        counts[tier] = int(counts.get(tier, 0)) + 1
        if status == "ACCEPTED":
            record["accepted"] = int(record.get("accepted", 0)) + 1
            accepted = record["accepted_by_tier"]
            accepted[tier] = int(accepted.get(tier, 0)) + 1
            record.setdefault("accepted_dimensions", []).append(
                int(getattr(candidate, "dimension", -1)))
            return
        # 拒绝码 = 判定 `reason` 的稳定前缀：先取 `code: detail` 里的 `code`，再剥掉
        # 可能的括号说明（例如 `paired-dimension-gate-not-passed (requires ...)`）。
        code = (str(reason).split(":", 1)[0].split("(", 1)[0].strip()
                or "unknown-gate-rejection")
        rejected = record["gate_rejected"]
        rejected[code] = int(rejected.get(code, 0)) + 1

    def projection_diagnostics_report(self) -> dict[str, Any]:
        """有界只读的投影候选轮级报告（不写事件、不写账本，供审计/测试）。

        §L：除轮级记录外，另给**声明的优先级策略**（含解析出的优先维）与保留窗口内
        的**合计**（considered / constructed / previewed / kept / entered_evaluation /
        accepted + 按原因合并的拒绝直方图）——"没提出 / 提了没轮到预览 / 预览了没进
        判定 / 进了判定被门拒"从此四件事各自可读。
        """
        report: dict[str, Any] = {
            "version": PROJECTION_READOUT_POLICY_VERSION,
            "policy": (None if self._projection_policy is None
                       else self._projection_policy.to_dict()),
            "rounds": [dict(round_) for round_ in self._projection_report]}
        if self._projection_preview_priority_policy is not None:
            # §L：**只在声明时**给合计与声明本身（未声明时报告的键集与修复前相同）。
            merged: dict[str, int] = {}
            for round_ in self._projection_report:
                for key in ("considered", "constructed", "previewed", "reconciled",
                            "kept", "entered_evaluation", "accepted"):
                    merged[key] = merged.get(key, 0) + int(round_.get(key, 0))
                for group in ("rejected", "gate_rejected"):
                    for code, count in (round_.get(group) or {}).items():
                        merged[f"{group}:{code}"] = (
                            merged.get(f"{group}:{code}", 0) + int(count))
            report["preview_priority_policy"] = (
                self._projection_preview_priority_policy.to_dict())
            report["preview_priority_dimensions"] = list(self._preview_priority_dims)
            report["retained_rounds"] = len(self._projection_report)
            report["totals"] = merged
        return report

    def _gated_layer_projection(
        self, rows: Sequence[int], targets: Sequence[float],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        fed: Sequence[Sequence[float]], policy: GatedReadoutPolicy,
        prefix_limit: int | None = None,
        modulator_refusal: dict[str, Any] | None = None,
        modulator_tag_columns: Sequence[Sequence[int]] | None = None,
    ) -> tuple[list[int], list[float], float, dict[str, Any]] | None:
        """在**这一层的行**上选坐标，再在**原始坐标**上做带截距最小二乘。

        坐标选择与 `_projection_candidate` **同一条规则**（逐坐标前向贪心、判据
        ``|ρ| > 1/√(n−1)``、逐坐标 T73 退化拒绝、停止条件 = 无合格坐标或达到
        ``max_coordinates``），最小二乘与条件数判据复用**同一个**
        `_projection_least_squares`（一份实现，不是第二份）。

        两处**必须**的差别：

        1. 列是在**全部 support 行**上标准化的，因此在本层子集上它不再是零均值 ——
           直接套 ``Σr·c/(‖r‖√n)`` 得到的是协方差而不是相关系数（实测：本层上真正
           相关 0.87 的坐标会被算成 0.49，于是选错坐标、整族拟合不出来）。判据因此在
           本层上**重新中心化**列（与 `_projection_candidate` 在"全部行"上的口径一致，
           判据本身一字未改）；
        2. 读出节点**没有偏置项**（`multi_output.py:225-228` 的前激活是
           ``Σ_k x_k·latent_k``），它能真正持有的形状只能是**无截距**线性型。方向因此
           由"原始坐标 + 常数 1 列"上的最小二乘给出（常数部分由输出基承担），而不是把
           标准化空间里带截距的解换算回原始坐标——后者会带上一个由列均值决定的偏移，
           那个偏移会让形状在层内变号，从而无法在另一层上被 clamp 压成常数/零。

        **R2d 最小修法（只改"选不出的那一列"的失败处理，判据/上界/常数一律不动）**：
        贪心里若某一列**让设计矩阵解不出来**（已声明的 `max_condition_number` 拒绝、
        精确奇异、解非有限），旧行为是"整个层返回 None"，现在是**只把这一列标记为
        不合格、继续找下一列**；只有"一列都没选中"（`chosen` 为空）才失败 ⇒ 返回
        `None` 的语义与原因码（`gated-layer-fit`）一字未变。被拒的列在本层内不再参与
        后续步（确定性；不引入任何新阈值、不改任何上界）。

        **声明的有界预算真的执行（R2d 诚实修复）**：`l2_bound` / `l1_bound` 与投影族
        调用**同一份** `_projection_rescale_to_bounds`（不是第二份写法）。门控族的
        方向定义在**原始坐标**上（读出没有偏置项），所以界作用在这一份拟合给出的方向
        上——即真正变成读出声明的那个向量；`l2_norm` / `l1_norm` / `rescaled` 逐层写进
        只读审计（`gated_diagnostics_report` → 生长事件的 `gated_diagnostics`）。

        返回 ``(chosen_coordinates, raw_weights, condition, bounds)``，`bounds` 是只读
        的界账（`l2_norm` / `l1_norm` / `l2_bound` / `l1_bound` / `rescaled`）。

        **§U 两个声明开关（默认关闭 ⇒ 上面的写法逐位不变）**

        * ``policy.normalized_direction_solve``（T1，尺度口径）：最后一跳（方向）改在
          **每列各自归一化**的坐标上解：``z_j = (x_j − m_j)/s_j``（`m_j`/`s_j` 是这一列
          **在本层行上**的均值与均方根偏差）。列张成的空间不变（``span{1, x_j}`` 被仿射
          坐标保持），所以解按 ``w_j = β_j / s_j`` **逐位回代**成原始坐标方向；条件数
          读数取在**归一化 Gram** 上（`max/min` 主元比，仍是同一个已声明上界）。它改的
          是"量的单位"，不是判据：关闭时 `condition` 与方向都是原口径。
        * ``prefix_limit``（T2 用的机械口径，不是行为开关）：只把贪心的步数上界压到
          ``min(prefix_limit, max_coordinates)`` ⇒ 返回的是**同一个确定性贪心的前 k 列
          前缀**。`None`（默认）= 原步数上界，逐位不变。
        """
        count = float(len(rows))
        if len(rows) < max(policy.min_support_items, MIN_GATED_LAYER_ITEMS):
            return None
        centered = [targets[i] - _mean([targets[j] for j in rows]) for i in rows]
        total = sum(value * value for value in centered)
        if total <= 0.0:
            return None
        eligible: list[tuple[int, list[float], float]] = []
        for coordinate, _mean_value, scale, column in columns:
            if _distinct_value_count([column[i] for i in rows]) \
                    < policy.min_distinct_values:
                continue
            values = [column[row] for row in rows]
            center = _mean(values)
            centered_column = [value - center for value in values]
            if math.sqrt(sum(map(_mul, centered_column, centered_column))) <= 0.0:
                continue
            eligible.append((coordinate, centered_column, float(scale)))
        if not eligible:
            return None
        threshold = 1.0 / math.sqrt(max(1.0, count - 1.0))
        chosen: list[int] = []
        condition = 1.0
        residual = list(centered)
        # R2d：让**列**不合格，而不是让**层**失败。一列在某一步让设计矩阵解不出来，
        # 就把它标记为不合格并在本层的后续步里也跳过（确定性；无新常数）。
        refused: set[int] = set()
        # §U/T2：`prefix_limit` 只把步数上界压小（默认 `None` = 原上界，逐位不变）；
        # 它给出的是**同一个确定性贪心的前 k 列**。
        steps = policy.max_coordinates if prefix_limit is None \
            else max(1, min(int(prefix_limit), policy.max_coordinates))
        for _step in range(steps):
            # 残差也要**在本层上中心化**再算相关：它的均值部分是"这一层还没被任何
            # 特征承载的那个常数"，而常数由输出基承担、不是一个新坐标的信号。
            residual_center = _mean(residual)
            centered_residual = [value - residual_center for value in residual]
            norm = math.sqrt(sum(map(_mul, centered_residual, centered_residual)))
            if norm <= 0.0:
                break
            solved = None
            while True:
                best_position = None
                best_value = 0.0
                for position, (coordinate, centered_column,
                               _scale) in enumerate(eligible):
                    if position in chosen or position in refused:
                        continue
                    if any(max(abs(centered_column[index]
                                   - eligible[other][1][index])
                               for index in range(len(rows)))
                           <= GATED_READOUT_TOLERANCE for other in chosen):
                        # 这一列的取值与某个已入选列**逐位相同**（真机窗口里同一符号的
                        # 远距离复现就是这种列）：再选它只会让设计矩阵精确奇异，不带来
                        # 任何新信息。判据只用"列是否相同"，没有阈值。
                        continue
                    column_norm = math.sqrt(
                        sum(map(_mul, centered_column, centered_column)))
                    value = abs(sum(map(_mul, centered_residual,
                                        centered_column))) / (norm * column_norm)
                    if value <= threshold:
                        continue
                    if best_position is None or value > best_value or (
                            value == best_value
                            and coordinate < eligible[best_position][0]):
                        best_position, best_value = position, value
                if best_position is None:
                    break
                trial = chosen + [best_position]
                attempted = self._projection_least_squares(
                    [eligible[position][1] for position in trial], centered,
                    policy)
                if attempted is None:
                    # R2d 最小修法：这一列解不出来 ⇒ **跳过这一列**、继续找下一列
                    # （旧行为是整层 `return None`）。判据本身就是已声明的条件数上界。
                    refused.add(best_position)
                    continue
                chosen.append(best_position)
                solved = attempted
                break
            if solved is None:
                # 这一步再没有一列可用 ⇒ 带着已有的 `chosen` 收工（`chosen` 非空合法，
                # 一个都没有时由下面的 `if not chosen` 失败闭合）。
                break
            _standard_weights, condition = solved
            fitted = [sum(_standard_weights[position]
                          * eligible[chosen[position]][1][index]
                          for position in range(len(chosen)))
                      for index in range(len(rows))]
            residual = [centered[index] - fitted[index]
                        for index in range(len(rows))]
        if not chosen:
            # 唯一保留的层失败语义（原因码 `gated-layer-fit` 由调用方给出）。
            return None
        # 方向：原始坐标 + 常数 1 列上的最小二乘（截距由输出基承担，不进形状）。
        # ⚠️ 设计矩阵与目标都必须**只取这一层的行**：`_projection_least_squares` 在
        # 传入序列的**全部**元素上算正规方程，混进别层的行等于用别层的目标定方向。
        # 列用**原始坐标** + 常数 1 列：读出节点没有偏置项，形状必须是原始坐标上的
        # 无截距线性型；常数部分由输出基承担。标准化空间里带截距的解换算回原始坐标会
        # 带上一个由列均值决定的偏移，那个偏移会让形状在层内变号（实测：本层上正确
        # 方向 (左−右) 会被算成 (1.10·左 − 0.98·右)，留出 R² 掉到 0.72）。
        #
        # §AG 第三处落点（**逐层最小二乘行集**）：声明了教学通道（E2）时，这里的行集
        # 再夹一次**候选级的充分条件**——"该层用到的列都在这一行的 tag 里"（完整案行
        # 的严格形式）。列在这一步才确定，因此这是唯一能按列夹行的落点。不足已声明的
        # `min_support_items` / `MIN_GATED_LAYER_ITEMS`（**一个数未改**）⇒ 失败闭合
        # （原因码 `tag-support-too-small`，由调用方读 `modulator_refusal`）。
        ls_rows = list(rows)
        if self._teaching_modulator is not None:
            chosen_coordinates = [eligible[position][0] for position in chosen]
            tag_columns = tuple(modulator_tag_columns or ())
            strict = [i for i in ls_rows
                      if all(coordinate in tag_columns[i]
                             for coordinate in chosen_coordinates)]
            self._modulator_note_complete_cases(len(strict))
            if len(strict) < max(policy.min_support_items, MIN_GATED_LAYER_ITEMS):
                if modulator_refusal is not None:
                    modulator_refusal["code"] = "tag-support-too-small"
                    modulator_refusal["chosen_coordinates"] = list(chosen_coordinates)
                    modulator_refusal["complete_case_rows"] = len(strict)
                return None
            ls_rows = strict
        design = [[fed[i][eligible[position][0]] for i in ls_rows]
                  for position in chosen]
        design.append([1.0] * len(ls_rows))
        scales: list[float] | None = None
        if policy.normalized_direction_solve:
            # §U/T1：把每一列入选坐标在**本层的行上**做一次仿射归一化再解
            # （`z = (x − m)/s`，`s` = 本层均方根偏差）。列张成的空间不变 ⇒ 解按
            # `w_j = β_j / s_j` 回代成**原始坐标**方向；条件数读数因此落在
            # **归一化 Gram** 上：它量的还是同一个已声明上界，但不再把"单位差别"
            # （观察量级 1e-2…1e0 与常数 1.0）读成共线。`s_j > 0` 由"入选列在本层
            # 上非常数"保证（上面的 eligible 过滤用的是同一列的仿射像）。
            scales = []
            normalized = []
            for position in range(len(chosen)):
                values = [fed[i][eligible[position][0]] for i in ls_rows]
                center = _mean(values)
                spread = math.sqrt(
                    sum((value - center) ** 2 for value in values) / len(ls_rows))
                if spread <= 0.0:
                    # 本层上常数 ⇒ 与常数 1 列精确共线（上面的过滤已排除仿射像，
                    # 这里只做同一事实的浮点兜底）：失败闭合，绝不猜一个尺度。
                    return None
                scales.append(spread)
                normalized.append([(value - center) / spread for value in values])
            design = normalized + [[1.0] * len(ls_rows)]
        solved = self._projection_least_squares(
            design, [targets[i] for i in ls_rows], policy)
        if solved is None:
            return None
        raw_weights, condition = solved
        if scales is not None:
            # 归一化解 → 原始坐标方向（截距仍由输出基承担，不进形状）。
            raw_weights = [raw_weights[position] / scales[position]
                           for position in range(len(chosen))]
        # 声明界真的执行：与 `_projection_candidate` 是**同一份**等比投影写法。
        direction, l2_norm, l1_norm, rescaled = self._projection_rescale_to_bounds(
            raw_weights[:len(chosen)], policy)
        return ([eligible[position][0] for position in chosen], list(direction),
                float(condition),
                {"l2_norm": l2_norm, "l1_norm": l1_norm,
                 "l2_bound": float(policy.l2_bound),
                 "l1_bound": float(policy.l1_bound),
                 "rescaled": rescaled})

    def _gated_existing_features(
        self, output_node: Any, fed: Sequence[Sequence[float]],
    ) -> tuple[tuple[tuple[str, float], ...], list[list[float]], list[tuple[int, ...]]]:
        """本维**已有**的可学读出特征：``((node_id, weight), ...)`` + 逐条激活列。

        只认带 ``observation-readout:`` 标签的 VERIFIED 隐藏节点（与提交端同一条判据），
        激活按生产同一条前向算：``clamp(Σ_k latent_k·fed_k)``。没有任何已有特征时返回
        三个空值 ⇒ 调用方走"第一次装特征"的路径。
        """
        graph = self._subgraph.graph
        incoming = [edge for edge in graph.active_edges
                    if edge.target_node == output_node.node_id]
        incoming.sort(key=lambda edge: edge.edge_id)
        preserved: list[tuple[str, float]] = []
        activations: list[list[float]] = []
        coordinates: list[tuple[int, ...]] = []
        for edge in incoming:
            node = graph.node(edge.source_node)
            if node is None or node.lifecycle != "VERIFIED" \
                    or node.node_kind != HIDDEN_KIND:
                continue
            if not any(isinstance(ref, str)
                       and ref.startswith(OBSERVATION_READOUT_TAG_PREFIX)
                       for ref in node.evidence_refs):
                continue
            # R2f：`parse_dn_weight` 返回的是 `DNWeight`（值 + 解析诊断），**不是**浮点。
            # 修前这里是 `weight = parse_dn_weight(...)` + `weight is None or weight == 0.0`
            # + `float(weight)` ⇒ 三处"拿 DNWeight 当数用"：`is None` 恒假（解析器从不
            # 返回 None）、`== 0.0` 恒假（dataclass 与 float 不可比）、`float(weight)` 抛
            # `TypeError` 并穿出 `grow()`。现在与同文件读权重的**同一份写法**
            # （见 `current_weight = parse_dn_weight(...).value`）取 `.value`：
            # 解析失败的边其 `value` 就是 0.0 ⇒ 与"不可解析/零权一律不保留"的原意一致。
            weight = parse_dn_weight(edge.edge_kind).value
            if weight == 0.0:
                continue
            latent = [float(value) for value in node.latent_state]
            activations.append([
                _clamp_unit(sum(latent[position] * vector[position]
                           for position in range(min(len(latent), len(vector)))))
                for vector in fed])
            coordinates.append(tuple(position for position, value in
                                     enumerate(latent) if value != 0.0))
            # `weight` 已是 `.value`（浮点）；这里不再套 `float()`，使"拿 DNWeight 当数
            # 用"这件事**无法**在这个表达式上复发（R2e 的那一行正是它）。
            preserved.append((node.node_id, weight))
        return tuple(preserved), activations, coordinates

    def _note_gated_construction_failure(
        self, record: MutableMapping[str, Any], exc: BaseException,
    ) -> None:
        """把门控族的**构造期内部故障**记成一条可读拒绝（只记账，绝不改判定）。

        R2f：`float(DNWeight)` 这类缺陷此前会从 `_gated_candidate` 穿出 `grow()`
        ⇒ 生产按失败闭合把**整轮**记成 `FAILED_CLOSED`（R2e 真机 9 轮里 4 轮）。
        现在这一族在**每个输出维**的构造调用处失败闭合：该维写一条**基码**
        `gated-construction-failed`（进 `rejected` 直方图，与其它拒绝码同一形状），
        其余维照常提议；`considered` 与拒绝码因此重新自洽。

        子原因是**异常类名**：声明式、确定、可读，且
        * 不含异常消息（不泄漏任何内容，长度有界）；
        * 种类数有界（最多 `GATED_CONSTRUCTION_ERROR_KINDS` 种，其余并入 `other`）。
        """
        rejected = record["rejected"]
        rejected[GATED_CONSTRUCTION_FAILURE_CODE] = int(
            rejected.get(GATED_CONSTRUCTION_FAILURE_CODE, 0)) + 1
        kinds = record["construction_errors"]
        kind = type(exc).__name__
        # `other` 自己占一个名额 ⇒ 键总数**不超过** `GATED_CONSTRUCTION_ERROR_KINDS`。
        if kind not in kinds and len(kinds) >= GATED_CONSTRUCTION_ERROR_KINDS - 1:
            kind = "other"
        kinds[kind] = int(kinds.get(kind, 0)) + 1

    def _propose_gated_hidden(
        self, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_nodes: Sequence[Any], outputs: Sequence[Any], *,
        evidence_refs: Sequence[str], counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> list[DNHiddenPathwayCandidate]:
        """提出-对账这一轮的门控分层候选（**只在显式启用门控策略时**被调用）。

        **族定义（声明式、闭式、无梯度、无可调常数）**

        分层：上下文槽位（一个**声明的观察维名**，例如语句框架的运算符槽位）在 support
        上的**不同取值**就是层；按取值**降序**处理（确定性）。

        每层一个读出特征，形状在该层**自己的行**上、对该层**自己的目标**拟合：

        1. 坐标选择与最小二乘：`_gated_layer_projection`（既有机器 + 原始坐标带截距
           最小二乘，因为读出没有偏置项）；
        2. **符号**：上下文取值为 0 的那一层**门控项恒为 0**（`g·0 ≡ 0`），门控在那里
           **不可能**把任何东西压到 0 —— 所以指向别层的特征必须在那一层上**靠自己的
           符号**已经是 clamp 死区（前激活 ≤ 0）。符号因此是**闭式**的：形状在零上下文
           层上非负就取 −1，否则取 +1；两层都不可行就**失败闭合**；
        3. **门控系数（闭式）**：
           * 零上下文层自己的特征（门控项在自己层恒为 0）：门控只用来把**别的层**
             （上下文 > 0）推到**饱和**（前激活 ≥ 自己层的峰值 ⇒ 归一化后 activation
             ≡ 1，于是那一层上它只贡献一个**常数**，斜率由另一条特征承担 —— 这正是
             "分支"的来源）。取**恰好**让另一层最小值等于自己层峰值的那一个系数
             （`g = (peak_own − min_other) / z_other`），不引入任何余量常数；
           * 上下文 > 0 层自己的特征：门控项在自己层是常数抬升 `L1 = g·z_own`。L1 由
             **该层自己的仿射拟合**（`target = c + slope·shape`，同一份最小二乘机器）
             与**共享输出基**的一致性给出：`L1 = γ/slope`，其中
             `γ = c − b − Σ_other_weights` 是"该层截距与共享基之差"。
             ⇒ 这一条是"一个输出维同时持有两条特征"能**精确**表达分支函数的代数条件，
             全部由该层自己的数据算出，不含任何答案/运算符含义；
        4. 归一化：`α = 1/max(本层前激活)`（本层峰值 = 1 ⇒ 本层不饱和；别的层可能被
           clamp 成常数或 0 —— 那是分支机制本身）；
        5. 输出层：`[1, 已有特征列…, 新特征列…]` 上的**联合最小二乘**（闭式正规方程）
           给出共享输出基与每条特征的读出权重。

        与既有族同一条纪律：解析构造 → **真实同图前向对账**
        （`_reconcile_hidden_candidate`）→ 只有实测 support 收益为正的才返回；随后走
        **同一个** `evaluate_hidden`（留出门 / 逐维配对门 / 结构健康门 / 最小效应量）。
        轮级计数写在有界只读报告里（最近 32 轮），供审计"为什么没提议"。
        """
        policy = self._gated_readout_policy
        coordinate = self._gated_context_coordinate
        record: dict[str, Any] = {
            "round": len(self._gated_report) + 1,
            "policy": None if policy is None else policy.to_dict(),
            "context_coordinate": coordinate,
            "support_size": len(support),
            "considered": 0, "constructed": 0, "reconciled": 0, "kept": 0,
            "previewed": 0, "entered_evaluation": 0, "accepted": 0,
            "rejected": {}, "not_separable": {}, "construction_errors": {},
            "dimensions": {},
        }
        self._gated_report.append(record)
        if len(self._gated_report) > 32:
            del self._gated_report[:len(self._gated_report) - 32]
        self._gated_current_round = record
        if policy is None or coordinate is None:
            return []
        count = float(len(support))
        context = [float(vector[coordinate]) for vector in fed]
        layer_values = sorted({round(context[index], 12)
                               for index in range(len(support))}, reverse=True)
        minimum = max(policy.min_support_items, MIN_GATED_LAYER_ITEMS)
        if len(layer_values) < GatedReadoutPolicy.min_layers_required() \
                or len(layer_values) > policy.max_layers:
            record["rejected"]["gated-layer-count"] = 1
            return []
        layers: list[tuple[float, list[int]]] = []
        for value in layer_values:
            indexes = [index for index in range(len(support))
                       if round(context[index], 12) == value]
            if len(indexes) < minimum:
                record["rejected"]["gated-layer-too-small"] = 1
                return []
            layers.append((value, indexes))
        results: list[DNHiddenPathwayCandidate] = []
        previews = 0
        for index in self._supervised_dimension_scan_order(len(outputs)):
            if previews >= policy.max_previews_per_cycle:
                record["rejected"]["gated-preview-budget"] = int(
                    record["rejected"].get("gated-preview-budget", 0)) + 1
                # §Q：被监督维的"为什么这轮没被提议"如实记成**声明的**预览额度
                # （额度一个数未改；未声明维覆盖时这行不执行）。
                self._note_supervised_dimension_outcome(
                    index, "scan-budget-exhausted", family="gated")
                continue
            record["considered"] += 1
            self._note_supervised_dimension_visit(index, "gated")
            try:
                candidate, reason = self._gated_candidate(
                    index, support, fed, columns, observed, predictions, systematic,
                    dispersion, outputs[index], observation_nodes, layers, context,
                    policy, coordinate)
            except Exception as exc:  # noqa: BLE001 - 构造期内部故障 = 这一维可读地拒绝
                # R2f：这一条边界把"这一族的构造期异常"变成**可读拒绝**，而不是让
                # 它穿出 `grow()`（生产会把整轮记成 `FAILED_CLOSED`：那一维已计入
                # `considered`，却既不构造也不写拒绝码，账目对不上）。**只记账**：
                # 不改任何门/判据/权重，也不改变任何一维的提议结果（除"不再抛"）。
                self._note_gated_construction_failure(record, exc)
                self._note_supervised_dimension_outcome(
                    index, "construction-refused", family="gated")
                continue
            if candidate is None:
                code = reason or "gated-unknown-rejection"
                # R2d 只读子原因：`<基码>|<子原因>` 的时候，基码仍按原样进拒绝直方图
                # （与旧报告的键**一字不差**），子原因单独进 `not_separable`
                # （只读、不参与任何判定）。
                base, _separator, sub_reason = code.partition("|")
                record["rejected"][base] = int(record["rejected"].get(base, 0)) + 1
                if sub_reason:
                    sub = record["not_separable"]
                    sub[sub_reason] = int(sub.get(sub_reason, 0)) + 1
                self._note_supervised_dimension_outcome(
                    index, "construction-refused", family="gated")
                continue
            record["constructed"] += 1
            previews += 1
            record["previewed"] = int(record.get("previewed", 0)) + 1
            reconciled = self._reconcile_hidden_candidate(
                candidate, support, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers))
            if reconciled is None:
                record["rejected"]["gated-not-reconcilable"] = int(
                    record["rejected"].get("gated-not-reconcilable", 0)) + 1
                self._note_supervised_dimension_outcome(
                    index, "not-reconcilable", family="gated")
                continue
            record["reconciled"] += 1
            record["kept"] += 1
            results.append(reconciled)
        return results

    def _gated_layer_sign_gate(
        self, value: float, own_indexes: Sequence[int],
        others: Sequence[int], context: Sequence[float],
        shape: Sequence[float], targets: Sequence[float],
        policy: GatedReadoutPolicy, basis: float | None,
        weights: Sequence[float], columns_all: Sequence[Sequence[float]],
    ) -> tuple[float | None, float, list[str], str | None]:
        """门控层自己的**符号/门控一致性守卫**（**唯一一份**实现）。

        从 `_gated_candidate` 的逐层循环里原样抽出（逐条检查的顺序、子原因字符串、
        返回码一字未改），使"默认路径"与"§U 前缀搜索"跑的是同一份守卫：
        `_gated_candidate` 与 `_gated_layer_projection` 的前缀搜索都调它。

        返回 ``(sign, gate, attempted, blocked)``：

        * ``sign`` 非 ``None`` ⇒ 这一层可行（`gate` 是闭式门控系数）；
        * ``blocked`` 非 ``None`` ⇒ 这一层被**确定性的**一条检查挡死，取值是既有
          原因码（``gated-zero-layer-first`` / ``gated-layer-affine`` /
          ``gated-layer-slope-zero`` / ``gated-consistency-zero`` /
          ``gated-lift-nonpositive``）；调用方按原样失败闭合；
        * 两者皆 ``None`` ⇒ 两个符号都不可行（``attempted`` 是逐符号的首因，进
          `not_separable` 只读子原因）。
        """
        sign: float | None = None
        gate = 0.0
        count = len(context)
        zero_others = [row for row in others if abs(context[row]) <= 1e-12]
        live_others = [row for row in others if abs(context[row]) > 1e-12]
        # R2d 只读子原因（**不参与判定**）：`sign is None` 现在有 5 种阻塞条件，
        # 而它们此前在轮级报告里共用同一个码 `gated-layer-not-separable`。
        # 每个符号尝试只记**检查顺序上的第一条**阻塞原因（append 与代码顺序一致）。
        attempted: list[str] = []
        for candidate_sign in (1.0, -1.0):
            signed = [candidate_sign * shape[row] for row in range(count)]
            if any(signed[row] > GATED_READOUT_TOLERANCE
                   for row in zero_others):
                attempted.append("zero-other-positive")
                continue
            if abs(value) <= 1e-12:
                if any(signed[row] < -GATED_READOUT_TOLERANCE
                       for row in own_indexes):
                    attempted.append("own-negative")
                    continue
                candidate_gate = 0.0
                peak = max(signed[row] for row in own_indexes)
                for row in live_others:
                    candidate_gate = max(
                        candidate_gate,
                        (peak - min(signed[other] for other in live_others))
                        / context[row])
            else:
                # 该层自己的仿射拟合：target = c + slope·signed（同一份最小二乘机器）
                if basis is None:
                    return None, 0.0, attempted, "gated-zero-layer-first"
                others_constant = sum(
                    weights[position] for position in range(len(columns_all)))
                # ⚠️ 同样**只取本层的行**：把别层的行混进来会把"这一层自己的
                # 斜率/截距"算成跨层的折中（实测：真斜率 −1 被算成 −0.59，
                # 于是门控抬升偏小、整族拟合不出来）。
                affine = self._projection_least_squares(
                    [[signed[row] for row in own_indexes],
                     [1.0] * len(own_indexes)],
                    [targets[row] for row in own_indexes], policy)
                if affine is None:
                    return None, 0.0, attempted, "gated-layer-affine"
                slope, _intercept = affine[0][0], affine[0][1]
                if slope == 0.0:
                    return None, 0.0, attempted, "gated-layer-slope-zero"
                c_layer = _mean([targets[row] for row in own_indexes]) \
                    - slope * _mean([signed[row] for row in own_indexes])
                gamma = c_layer - basis - others_constant
                if gamma == 0.0:
                    return None, 0.0, attempted, "gated-consistency-zero"
                lift = gamma / slope
                if not math.isfinite(lift) or lift <= 0.0:
                    return None, 0.0, attempted, "gated-lift-nonpositive"
                candidate_gate = lift / value
            pre = [signed[row] + candidate_gate * context[row]
                   for row in range(count)]
            if min(pre[row] for row in own_indexes) < -GATED_READOUT_TOLERANCE:
                attempted.append("gated-own-negative")
                continue
            peak_own = max(pre[row] for row in own_indexes)
            if peak_own <= 0.0:
                attempted.append("peak-nonpositive")
                continue
            for other in live_others:
                shifted = pre[other]
                if -GATED_READOUT_TOLERANCE < shifted < peak_own \
                        - GATED_READOUT_TOLERANCE:
                    # 跨过 clamp 的折点（0 或本层峰值）⇒ 那一层不再是仿射/常数，
                    # 如实拒绝这一支，绝不"凑一个门控"。
                    attempted.append("knee-crossing")
                    break
            else:
                sign, gate = candidate_sign, candidate_gate
                break
        return sign, gate, attempted, None

    @staticmethod
    def _gated_layer_not_separable_code(
        value: float, attempted: Sequence[str],
    ) -> str:
        """`gated-layer-not-separable` 的**只读**子原因（基码与旧行为一字不差）。"""
        layer_kind = ("zero-context-layer" if abs(value) <= 1e-12
                      else "live-context-layer")
        reasons = (list(attempted) + ["not-attempted", "not-attempted"])[:2]
        return ("gated-layer-not-separable|%s:%s+%s"
                % (layer_kind, reasons[0], reasons[1]))

    def _gated_candidate(
        self, index: int, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        output_node: Any, observation_nodes: Sequence[Any],
        layers: Sequence[tuple[float, list[int]]],
        context: Sequence[float], policy: GatedReadoutPolicy, coordinate: int,
    ) -> tuple[DNHiddenPathwayCandidate | None, str | None]:
        """构造**一个**输出维上的门控分层候选（失败闭合，绝不猜）。"""
        targets = [float(row[index]) for row in observed]
        # §AF 第二段（**声明的**列筛选；默认关闭 ⇒ 下面三行一行都不执行，逐位不变）：
        # 候选的列必须 ⊆ **该行集上 tag 的并集**。列被筛空 ⇒ 失败闭合（原因码
        # `tag-support-too-small`），**绝不**退回"全部列"、绝不静默丢掉这份声明。
        allowed: frozenset[int] | None = None
        if self._eligibility_tag is not None:
            allowed = self._eligibility_support_tags(support)["allowed"]
        # §AG 第二处落点（**门控贪心步**）：行集换成"完整案行 ∩ gate 开行"。
        # 行集级的**必要条件**在这里一次算好（gate 开 ∧ tag 可读 ∧ tag 非空）；
        # 候选级的**充分条件**（该层用到的列都在这一行的 tag 里）在列已确定的
        # 逐层最小二乘行集上应用（`_gated_layer_projection`）。
        modulator_keep: tuple[bool, ...] | None = None
        modulator_tag_columns: tuple[tuple[int, ...], ...] | None = None
        if self._teaching_modulator is not None:
            keep_positions, facts = self._modulator_row_indices(support)
            self._modulator_note_support_round(support)
            allowed = facts["allowed"]          # 列条件的行集 = 被门放行的行
            modulator_keep = tuple(position in set(keep_positions)
                                   for position in range(len(support)))
            modulator_tag_columns = tuple(
                tuple(int(value) for value in fact["tag_columns"])
                for fact in facts["facts"])
        if self._modulator_tag_filter_active():
            # 写规则的另一半：`c ∈ tag`（作用域 = 门控分层读出族；E2 声明即生效）。
            columns = [entry for entry in columns if entry[0] in (allowed or frozenset())]
            if not columns:
                return None, "tag-support-too-small"
        if modulator_keep is not None:
            minimum = max(policy.min_support_items, MIN_GATED_LAYER_ITEMS)
            for _value, own_indexes in layers:
                masked = [position for position in own_indexes
                          if modulator_keep[position]]
                if len(masked) < minimum:
                    # 行集不足已声明的下限（`min_support_items` /
                    # `MIN_GATED_LAYER_ITEMS`，**一个数未改**）⇒ 不构造。
                    self._modulator_note_refusal("modulator-row-set-too-small")
                    return None, "tag-support-too-small"
        existing_nodes, existing_columns, existing_coordinates = (
            self._gated_existing_features(output_node, fed))
        if len(existing_nodes) + len(layers) > policy.max_features:
            return None, "gated-feature-bound"
        width = int(self._subgraph.shape.input_dim)
        audit: list[dict[str, Any]] = []
        features: list[tuple[tuple[float, ...], float]] = []
        columns_all: list[list[float]] = list(existing_columns)
        basis: float | None = None
        weights: list[float] = []
        zero_layers = [entry for entry in layers if entry[0] == 0.0]
        live_layers = [entry for entry in layers if entry[0] != 0.0]
        for value, own_indexes in list(zero_layers) + list(live_layers):
            own = set(own_indexes)
            others = [row for row in range(len(support)) if row not in own]
            # §U/T2：`guard_prefix_search` 打开时，层构造改成"**首个满足既有符号/
            # 门控守卫的坐标前缀**"：从贪心的前 1 列开始，每加一列把**同一份**守卫
            # （`_gated_layer_sign_gate`）跑一次，通过即停；列数上限仍是
            # `max_coordinates`，守卫判据一个未改。关闭时这个循环只跑一次、
            # `prefix_limit=None`（= 原步数上界）⇒ 与修复前逐位相同。
            search = bool(policy.guard_prefix_search)
            limit: int | None = 1 if search else None
            blocked: str | None = None
            row_subset = (list(own_indexes) if modulator_keep is None else
                          [position for position in own_indexes
                           if modulator_keep[position]])
            modulator_refusal: dict[str, Any] = {}
            while True:
                solved = self._gated_layer_projection(
                    row_subset, targets, columns, fed, policy,
                    prefix_limit=limit, modulator_refusal=modulator_refusal,
                    modulator_tag_columns=modulator_tag_columns)
                if solved is None:
                    if modulator_refusal.get("code"):
                        # §AG 第三处落点（**逐层最小二乘行集**）：该层用到的列在
                        # 完整案行上不足已声明的下限 ⇒ 失败闭合（既有阈值，一个未改）。
                        self._modulator_note_refusal(
                            str(modulator_refusal["code"]))
                        return None, str(modulator_refusal["code"])
                    if not search or limit >= policy.max_coordinates:
                        return None, "gated-layer-fit"
                    # §U/T2：**这个前缀连方向都拟合不出来**（已声明的条件数上界/
                    # 精确奇异/无合格列）⇒ 它当然也不可能"满足守卫"，加一列再试。
                    # 前缀全部试完还是解不出来 ⇒ 仍然是原来的 `gated-layer-fit`。
                    limit += 1
                    continue
                chosen, raw_weights, condition, bounds = solved
                shape = [sum(raw_weights[position] * fed[row][chosen[position]]
                             for position in range(len(chosen)))
                         for row in range(len(support))]
                sign, gate, attempted, blocked = self._gated_layer_sign_gate(
                    value, own_indexes, others, context, shape, targets, policy,
                    basis, weights, columns_all)
                if sign is not None:
                    break
                if not search or blocked == "gated-zero-layer-first":
                    # 默认路径（以及搜索路径上的**结构性**阻塞）：按旧行为失败闭合。
                    # `gated-zero-layer-first` 是层的处理顺序问题（零上下文层还没
                    # 构造出共享输出基），换前缀救不了它。
                    if blocked is not None:
                        return None, blocked
                    return None, self._gated_layer_not_separable_code(
                        value, attempted)
                if len(chosen) >= policy.max_coordinates:
                    # 前缀已经到了声明上限：再没有"下一列"可试。
                    return None, (blocked if blocked is not None else
                                  self._gated_layer_not_separable_code(
                                      value, attempted))
                next_limit = len(chosen) + 1
                if limit is not None and next_limit > limit:
                    limit = next_limit
                    continue
                # 贪心在这一前缀上就再没有列可加（返回的列数少于请求步数）⇒
                # 前缀穷尽；用**最后一个**前缀的中断码/子原因失败闭合（诚实：
                # 不掩盖真实原因）。
                return None, (blocked if blocked is not None else
                              self._gated_layer_not_separable_code(
                                  value, attempted))
            pre = [sign * shape[row] + gate * context[row]
                   for row in range(len(support))]
            alpha = 1.0 / max(pre[row] for row in own_indexes)
            activation = [_clamp_unit(alpha * pre[row])
                          for row in range(len(support))]
            latent = [0.0] * self._subgraph.shape.hidden_width
            for position, coordinate_index in enumerate(chosen):
                latent[coordinate_index] = alpha * sign * raw_weights[position]
            latent[coordinate] += alpha * gate
            features.append((tuple(latent), 0.0))
            columns_all.append(activation)
            # `weights` 与 `columns_all` **同步增长**（占位 0.0，本层的逐层最小二乘
            # 紧接着会把它写成真实权重）：这样"本层上平坦的旧特征"的贡献始终可读。
            weights.append(0.0)
            audit.append({
                "layer": value, "rows": len(own_indexes),
                "coordinates": list(chosen), "sign": sign, "gate": gate,
                "lift": gate * value, "condition": condition,
                "bounds": dict(bounds),
                "activation_range": [min(activation[row] for row in own_indexes),
                                     max(activation[row] for row in own_indexes)],
            })
            # 本层自己的最小二乘（**只在本层的行上**）：它给出共享输出基与到目前已构造
            # 特征的权重。只在本层上算不是省事，而是唯一正确的口径——别的层上这一条
            # 特征按构造是 clamp 死区（activation ≡ 0），把它们混进来只会把共享基拉向
            # 另一个层的水平。跨层一致性由**下一步的门控抬升**（`lift = γ/slope`）负责。
            #
            # 本层上**平坦**（饱和成常数或恒为 0）的旧特征不进设计矩阵：常数列与截距列
            # 共线，混进去只会让最小二乘秩不足；它们的贡献是一个**已知常数**
            # （`flat_constant`），从本层目标里减掉即可。
            varying: list[int] = []
            for position in range(len(columns_all)):
                values = [columns_all[position][row] for row in own_indexes]
                if policy.decision_frame_columns_only:
                    # §V2：**决策帧上非退化**的列才进设计矩阵。判据复用**已声明的**
                    # `min_distinct_values`（不引入任何新阈值）：本层行上取值种类不足
                    # ⇒ 这一层上它没有可辨识的变化，它的贡献是一个已知常数，与既有
                    # 的 `flat_constant` 走同一条处理。列取值与既有容差判据**或**在
                    # 一起（关闭时逐位等于原写法）。
                    if _distinct_value_count(values) >= policy.min_distinct_values:
                        varying.append(position)
                    continue
                if max(values) - min(values) > GATED_READOUT_TOLERANCE:
                    varying.append(position)
            flat_constant = sum(weights[position]
                                for position in range(len(columns_all))
                                if position not in varying)
            solved_layer = self._projection_least_squares(
                [[1.0] * len(own_indexes)]
                + [[columns_all[position][row] for row in own_indexes]
                   for position in varying],
                [targets[row] - flat_constant for row in own_indexes], policy)
            if solved_layer is None and policy.decision_frame_columns_only:
                # §V2：已声明的条件数上界在本层上被触发了 ⇒ 逐步剔除**本层行上变化
                # 最小**的那一列再解（并列取位置最大 ⇒ 确定性）。判据仍然只有**已声明
                # 的** `max_condition_number`（`_projection_least_squares` 自己的返回值），
                # 没有引入任何新阈值；剔到没有可剔的列仍解不出来 ⇒ 原因码一字不变
                # （`gated-layer-ls`），失败闭合。
                reduced = list(varying)
                while reduced and solved_layer is None:
                    spans = {}
                    for position in reduced:
                        values = [columns_all[position][row] for row in own_indexes]
                        spans[position] = (max(values) - min(values), -position)
                    reduced.remove(min(reduced, key=lambda p: spans[p]))
                    solved_layer = self._projection_least_squares(
                        [[1.0] * len(own_indexes)]
                        + [[columns_all[position][row] for row in own_indexes]
                           for position in reduced],
                        [targets[row] - flat_constant for row in own_indexes],
                        policy)
                if solved_layer is not None:
                    flat_constant += sum(weights[position] for position in varying
                                         if position not in reduced)
                    varying = reduced
            if solved_layer is None:
                return None, "gated-layer-ls"
            basis = solved_layer[0][0]
            for position, weight in zip(varying, solved_layer[0][1:]):
                weights[position] = weight
        if basis is None:
            return None, "gated-no-layer"
        # 输出层**联合**最小二乘：`[1, 已有特征列…, 新特征列…]`（含常数 1 列 ⇒
        # 解的第一项就是共享输出基，其余是每条特征的读出权重）。构造一致时它就是
        # 精确解（留出 R² 的门槛由单测钉死）。
        solved_joint = self._projection_least_squares(
            [[1.0] * len(support)]
            + [[column[row] for row in range(len(support))]
               for column in columns_all], targets, policy)
        if solved_joint is None:
            return None, "gated-joint-ls"
        basis = solved_joint[0][0]
        weights = list(solved_joint[0][1:])
        model = [basis + sum(weights[position] * columns_all[position][row]
                             for position in range(len(columns_all)))
                 for row in range(len(support))]
        before = _mean([abs(targets[row] - float(predictions[row][index]))
                        for row in range(len(support))])
        after = _mean([abs(targets[row] - model[row])
                       for row in range(len(support))])
        if not (after < before):
            return None, "gated-no-support-gain"
        preserved = tuple(
            (node_id, float(weights[position]))
            for position, (node_id, _old) in enumerate(existing_nodes))
        final_features = tuple(
            (tuple(latent), float(weights[len(existing_nodes) + position]))
            for position, (latent, _placeholder) in enumerate(features))
        first_latent, first_weight = final_features[0]
        current_basis = float(output_node.latent_state[0])
        first_coordinate = int(audit[0]["coordinates"][0])
        if self._eligibility_tag is not None:
            # §AF：把这一条候选**真的用了的列**记进本轮只读账（第二段的硬核对：
            # 列集 ⊆ tag 的并集）。只记账：它不参与任何门/判据/权重。
            self._eligibility_note_candidate_columns(
                [int(value) for layer in audit
                 for value in layer["coordinates"]], allowed=allowed)
        return DNHiddenPathwayCandidate(
            dimension=index,
            readout_coordinate=first_coordinate,
            readout_coordinate_kind=(
                "observation" if first_coordinate < width else "action-code"),
            readout_latent=first_latent, readout_weight=first_weight,
            bias_weight=0.0, output_basis=basis, current_basis=current_basis,
            basis_delta=round(basis - current_basis, 12),
            systematic_residual=float(systematic[index]),
            support_dispersion=float(dispersion[index]),
            correlation=1.0,
            coordinate_mean=0.0, coordinate_scale=1.0,
            support_error_before=before, support_error_after=after,
            activation_mean=_mean([columns_all[len(existing_columns)][row]
                                   for row in range(len(support))]),
            activation_dispersion=1.0,
            output_node_id=output_node.node_id,
            observation_node_id=observation_nodes[0].node_id,
            gated=True, gated_features=final_features,
            preserved_readout_nodes=preserved,
            gated_report={"policy": policy.to_dict(),
                          "context_coordinate": coordinate,
                          "features": len(final_features),
                          "preserved": len(preserved),
                          "layers": audit}), None

    def _note_gated_decision(
        self, candidate: Any, status: str, reason: str,
    ) -> None:
        """把"这一轮里**门控**候选的判定"回填到本轮轮级记录（只记账，不判定）。"""
        record = self._gated_current_round
        if record is None or not getattr(candidate, "gated", False):
            return
        record["entered_evaluation"] = int(record.get("entered_evaluation", 0)) + 1
        dimension = int(getattr(candidate, "dimension", -1))
        dimensions = record.setdefault("dimensions", {})
        entry = dimensions.setdefault(str(dimension), {})
        report = getattr(candidate, "gated_report", None) or {}
        entry["features_added"] = len(getattr(candidate, "gated_features", ()))
        entry["features_preserved"] = len(
            getattr(candidate, "preserved_readout_nodes", ()))
        entry["layers"] = [layer.get("layer") for layer in report.get("layers", ())]
        if status == "ACCEPTED":
            record["accepted"] = int(record.get("accepted", 0)) + 1
            entry["features_after"] = (entry["features_added"]
                                       + entry["features_preserved"])
            entry["accepted"] = True
            return
        code = (str(reason).split(":", 1)[0].split("(", 1)[0].strip()
                or "unknown-gate-rejection")
        rejected = record.setdefault("gate_rejected", {})
        rejected[code] = int(rejected.get(code, 0)) + 1

    def gated_diagnostics_report(self) -> dict[str, Any]:
        """有界只读的门控候选轮级报告（不写事件、不写账本，供审计/测试）。

        给出每轮的 `considered / constructed / previewed / reconciled / kept /
        entered_evaluation / accepted`、**按原因分组**的拒绝计数，以及**每个输出维
        当前持有的特征数与层标签**（`dimensions`）——"没提议 / 提议了没轮到预览 /
        预览了没进判定 / 进了判定被门拒"四件事从此各自可读。

        R2d：另给 `gated-layer-not-separable` 的**只读子原因**（`not_separable`，
        逐轮 + `totals` 的 `not_separable:<层>:<正号首因>+<负号首因>`）——这个出口
        此前只有一种码，"放宽拟合后墙挪到哪里"读不出来。只加字段，不改判定。

        R2f：另给**构造期内部故障**的失败闭合出口（`rejected` 基码
        `gated-construction-failed` + 只读子原因 `construction_errors:<异常类名>`，
        逐轮 + `totals`）——这类故障此前会穿出 `grow()` 把整轮打成 `FAILED_CLOSED`。
        只加字段，不改任何门/判据/权重。
        """
        report: dict[str, Any] = {
            "version": GATED_READOUT_POLICY_VERSION,
            "policy": (None if self._gated_readout_policy is None
                       else self._gated_readout_policy.to_dict()),
            "context_coordinate": self._gated_context_coordinate,
            "max_features": MAX_GATED_READOUT_FEATURES,
            "rounds": [dict(round_) for round_ in self._gated_report],
        }
        if self._gated_report:
            merged: dict[str, int] = {}
            for round_ in self._gated_report:
                for key in ("considered", "constructed", "previewed", "reconciled",
                            "kept", "entered_evaluation", "accepted"):
                    merged[key] = merged.get(key, 0) + int(round_.get(key, 0))
                for group in ("rejected", "gate_rejected", "not_separable",
                              "construction_errors"):
                    for code, count in (round_.get(group) or {}).items():
                        merged[f"{group}:{code}"] = (
                            merged.get(f"{group}:{code}", 0) + int(count))
                # R2e：尝试顺序的只读合计（只在声明了尝试优先级时该键才存在）。
                order = round_.get("attempt_order")
                if isinstance(order, dict):
                    for name in ("gated", "other"):
                        available = (order.get("available") or {}).get(name, 0)
                        merged[f"attempt_order:available:{name}"] = (
                            merged.get(f"attempt_order:available:{name}", 0)
                            + int(available))
                    selected = order.get("selected") or []
                    merged["attempt_order:selected"] = (
                        merged.get("attempt_order:selected", 0) + len(selected))
                    merged["attempt_order:selected:gated"] = (
                        merged.get("attempt_order:selected:gated", 0)
                        + sum(1 for item in selected
                              if item.get("gated")))
                    for item in selected:
                        family = str(item.get("family"))
                        merged[f"attempt_order:selected:{family}"] = (
                            merged.get(f"attempt_order:selected:{family}", 0) + 1)
            report["totals"] = merged
            report["retained_rounds"] = len(self._gated_report)
        if self._gated_attempt_priority_policy is not None:
            report["attempt_priority_policy"] = (
                self._gated_attempt_priority_policy.to_dict())
        return report

    def _propose_joint_hidden(
        self, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_nodes: Sequence[Any], outputs: Sequence[Any], *,
        evidence_refs: Sequence[str], counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
        note: Callable[[str], None] = _noop_note,
        diagnostics: MutableMapping[str, Any] | None = None,
    ) -> list[DNHiddenPathwayCandidate]:
        """构造 + 真实同图对账联合候选（合同 §3/§4）；只读，不改任何持久状态。"""
        policy = self._joint_policy
        if policy is None:
            return []
        shape = self._subgraph.shape
        width = shape.input_dim
        record = self._joint_round_record(support)
        if shape.action_channels < 1:
            self._joint_reject(record, "joint-no-action-channel")
            note("joint_no_action_channel")
            return []
        if shape.output_readout != READOUT_AFFINE:
            self._joint_reject(record, "joint-reading-not-affine")
            note("joint_reading_not_affine")
            return []
        if len(support) < policy.min_support_items:
            self._joint_reject(record, "joint-support-too-small")
            note("joint_support_too_small")
            return []
        if not observation_nodes or len(outputs) != width:
            self._joint_reject(record, "joint-node-shape-mismatch")
            return []
        if not columns:
            self._joint_reject(record, "joint-no-columns")
            return []
        observation_node = observation_nodes[0]
        analytic: list[DNHiddenPathwayCandidate] = []
        for index in range(width):
            record["considered"] += 1
            candidate, reason = self._joint_candidate(
                index, support, fed, columns, observed, predictions, systematic,
                dispersion, observation_node, outputs[index], policy, note=note)
            if candidate is None:
                self._joint_reject(record, reason or "joint-unknown-rejection")
                continue
            record["constructed"] += 1
            analytic.append(candidate)
        # In explicit parameter-consequence mode, rank before preview using only
        # real support paired action-coordinate response.  The legacy key remains
        # the complete fallback when support pairing is unavailable.
        if self.parameter_consequence_mode and self._action_consequence_policy is not None:
            analytic = [self._annotate_joint_support_priority(
                candidate, support, fed, observed, predictions,
                evidence_refs=evidence_refs, counterexamples=counterexamples,
                holdout_markers=holdout_markers)
                        for candidate in analytic]
            record["priority_version"] = JOINT_SUPPORT_PRIORITY_VERSION
            record["priority_basis"] = "support-action-conditioned-paired-metrics"
            record["priority_fallback"] = "legacy-support-mae-fallback"
            record["priority_candidates"] = [
                {
                    "dimension": candidate.dimension,
                    "readout_coordinates": list(candidate.readout_coordinates),
                    "available": bool((candidate.support_paired_priority or {}).get(
                        "available") is True),
                    "priority_score": candidate.priority_score,
                    "reason": (candidate.support_paired_priority or {}).get(
                        "reason"),
                }
                for candidate in analytic]
        analytic.sort(key=self._joint_priority_sort_key)
        results: list[DNHiddenPathwayCandidate] = []
        details: list[dict[str, Any]] = []
        previews = 0
        for candidate in analytic:
            if previews >= policy.max_joint_previews_per_cycle:
                break
            previews += 1
            detail: dict[str, Any] = {
                "dimension": candidate.dimension,
                "readout_coordinates": list(candidate.readout_coordinates),
                "matrix_condition": candidate.matrix_condition,
                "analytic_after": candidate.support_error_after,
            }
            reconciled = self._reconcile_hidden_candidate(
                candidate, support, evidence_refs=tuple(evidence_refs),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers))
            if reconciled is None:
                self._joint_reject(record, "joint-not-reconcilable")
                detail["decision"] = "joint-not-reconcilable"
                details.append(detail)
                continue
            record["reconciled"] += 1
            detail["realized_after"] = reconciled.support_error_after
            ablations: list[DNHiddenPathwayCandidate] = []
            ablation_failed = False
            for coordinate in reconciled.readout_coordinates:
                ablation = self._joint_ablation(
                    reconciled, support, fed, columns, observed, predictions,
                    systematic, dispersion, coordinate, observation_node,
                    outputs[reconciled.dimension])
                if ablation is None:
                    ablation_failed = True
                    break
                single = self._reconcile_hidden_candidate(
                    ablation, support, evidence_refs=tuple(evidence_refs),
                    counterexamples=tuple(counterexamples),
                    holdout_markers=tuple(holdout_markers))
                if single is None:
                    ablation_failed = True
                    break
                ablations.append(single)
            if ablation_failed or len(ablations) != 2:
                self._joint_reject(record, "joint-ablation-not-reconcilable")
                detail["decision"] = "joint-ablation-not-reconcilable"
                details.append(detail)
                continue
            detail["single_coordinate_after"] = [
                item.support_error_after for item in ablations]
            best_single = min(item.support_error_after for item in ablations)
            threshold = best_single - policy.min_relative_advantage * abs(best_single)
            if not (reconciled.support_error_after < threshold):
                self._joint_reject(record, "joint-no-single-coordinate-advantage")
                detail["decision"] = "joint-no-single-coordinate-advantage"
                details.append(detail)
                continue
            record["kept"] += 1
            detail["decision"] = "kept"
            details.append(detail)
            results.append(reconciled)
        record["candidates"] = details[:policy.max_joint_previews_per_cycle]
        if diagnostics is not None:
            diagnostics["joint_round"] = record["round"]
            diagnostics["joint_considered"] = record["considered"]
            diagnostics["joint_constructed"] = record["constructed"]
            diagnostics["joint_reconciled"] = record["reconciled"]
            diagnostics["joint_kept"] = record["kept"]
        return results

    def _hidden_support_error(
        self, subgraph: ComputeSubgraph,
        support: Sequence[DNTransitionEvidence], dimension: int,
    ) -> float | None:
        """在**给定子图**上用生产同一条前向测某一维的 support 平均绝对误差。

        前向弃权、输出通道身份不符或维越界时返回 ``None``（调用方据此拒绝候选，
        绝不用解析式或 0 顶替）。
        """
        total = 0.0
        for item in support:
            try:
                result = self._forward_on(subgraph, item)
                value = self._prediction_value(subgraph.graph, result)
            except DNGrowthError:
                return None
            if value is None or len(value) <= dimension:
                return None
            observed = observation_bucket_means(
                {str(index): item_value for index, item_value in enumerate(item.after)},
                len(value),
                dimensions=tuple(str(index) for index in range(len(item.after))))
            total += abs(float(observed[dimension]) - float(value[dimension]))
        return total / float(len(support))

    def _reconcile_hidden_candidate(
        self, candidate: DNHiddenPathwayCandidate,
        support: Sequence[DNTransitionEvidence], *,
        evidence_refs: Sequence[str], counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> DNHiddenPathwayCandidate | None:
        """把候选的 support 收益换成**真实同图前向**上的实测值；不可行即拒绝。

        只读 support（不碰 holdout、不改任何持久状态）：先把候选的原子提交施加到当前
        图的**快照克隆**上（新 `ComputeSubgraph` 且 `path=None` ⇒ 不落盘、不改主体），
        再用生产同一条前向测提交前后的 support 误差。只有实测 ``after < before`` 且
        前向未弃权才返回**把 support_error_before/after 替换为实测值**的候选；否则
        返回 ``None``（fail-closed：真实前向不支持的候选绝不返回）。
        """
        if len(support) < 2:
            return None
        before = self._hidden_support_error(self._subgraph, support, candidate.dimension)
        if before is None:
            return None
        preview = ComputeSubgraph(
            subject_id=self._subgraph.subject_id, shape=self._subgraph.shape)
        # §H2/S2：预览用的图（声明轻克隆时复用摘要/跳过重复校验，见 `_preview_graph`）。
        preview.adopt_graph(self._preview_graph())
        try:
            preview.commit_hidden_readout_pathway(
                output_node=candidate.output_node_id,
                readout_latent=candidate.readout_latent,
                bias_weight=candidate.bias_weight,
                readout_weight=candidate.readout_weight,
                output_basis=candidate.output_basis,
                observation_node=candidate.observation_node_id,
                evidence_refs=tuple(evidence_refs),
                support=tuple(f"support-transition:{item.evidence_ref}"
                              for item in support[:4]),
                counterexamples=tuple(counterexamples),
                holdout_markers=tuple(holdout_markers),
                extra_readout_features=tuple(
                    (latent, weight) for latent, weight in
                    getattr(candidate, "gated_features", ())[1:]),
                preserve_readout_features=tuple(
                    getattr(candidate, "preserved_readout_nodes", ())),
                max_readout_features=max(
                    1, len(getattr(candidate, "gated_features", ()))
                    + len(getattr(candidate, "preserved_readout_nodes", ()))))
        except Exception:  # noqa: BLE001 - 预览提交失败 = 候选不可行，如实拒绝
            return None
        after = self._hidden_support_error(preview, support, candidate.dimension)
        if after is None or not (after < before):
            return None
        return replace(candidate, support_error_before=before, support_error_after=after)

    def _fed_vector(self, item: DNTransitionEvidence) -> tuple[float, ...]:
        """读出节点读到的输入向量：``观察 ⊕ 动作码``（与 `predict_with_action` 同式）。

        T46/F0：``观察`` 这一半必须是**投影后的** DN 输入向量（`dn_forward_input`），
        不是原始观察值——否则读出的操作点与生产的操作点不是同一个。
        """
        shape = self._subgraph.shape
        code = action_code_for(shape, item)
        return dn_forward_input(
            item, shape.input_dim,
            dimensions=self._observation_dimensions) + tuple(code)

    def _affine_hidden_candidate(
        self,
        index: int,
        coordinate: int,
        correlation: float,
        mean: float,
        scale: float,
        support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        targets: Sequence[float],
        predictions: Sequence[Any],
        systematic: Sequence[float],
        dispersion: Sequence[float],
        observation_node: Any,
        output_node: Any,
        note: Callable[[str], None] = _noop_note,
        action_coupling: dict[str, Any] | None = None,
    ) -> DNHiddenPathwayCandidate | None:
        """``affine`` 读数下的隐藏读出候选：**按真实接线与读数代数重新推导**。

        真实接线（`compute_subgraph.commit_hidden_readout_pathway`）：

        .. code-block:: text

            观察输入节点 ──(bias_weight)──┐
                                          ├──▶ 新输出节点（latent[0] = output_basis）
            新隐藏读出节点 ──(readout_weight)──┘

        两条边都落在**输出节点**上；读出节点的激活**只**来自它自己的 `latent` 与拼接
        输入向量（`predict_with_action` 把整条 ``观察 ⊕ 动作码`` 交给它），
        **没有偏置项**。`affine` 下的预测因此是

        .. code-block:: text

            prediction_i = output_basis + bias_weight · a_i + readout_weight · act_i
            act_i        = clamp(x_i / M)        （M = support 上该坐标的最大值）

        乘法读数那一套（``target = 值 / (2·均值)`` 把目标钉到 0.5 的操作点、
        ``basis = 最小二乘尺度`` 把 0.5 的激活放大回原始单位、``bias`` 把操作点搬到
        中点）全部建立在 ``clamp(pre,0,1) × basis`` 与 ``a ≡ 1`` 之上，`affine` 下不成立。
        这里改按**原始单位**做一元最小二乘，参数全部由证据给出、没有可调常数：

        .. code-block:: text

            ā  = mean_i(act_i)
            γ  = Σ_i (t_i − t̄)(act_i − ā) / Σ_i (act_i − ā)²      → readout_weight
            β  = t̄ − γ · ā                                        → output_basis
            bias_weight = 0

        三处理由（都不是省事）：

        * ``act = x/M`` 让 ``clamp`` **永不生效**（``x ≤ M``）⇒ 逐条变化**全部**保留；
          ``M`` 是数据自己的量程，不是引入的常数；
        * 分工与直连通路一致（T14）：``readout_weight·act`` 承担**随条目变化的那份**、
          ``output_basis`` 承担**与条目无关的那份**；
        * ``bias_weight = 0``：`affine` 下 ``bias_weight·a_i ≈ 常数``，而 ``output_basis``
          已经是常数 ⇒ 两者在**同一个轴上**，同时非零就是又一次"双写"（T68 实测会把
          修正翻倍、并让留出门把正确候选判成无效）。
        """
        count = float(len(support))
        width = self._subgraph.shape.input_dim
        column = [float(fed[i][coordinate]) for i in range(len(support))]
        magnitude = max(column)
        if magnitude <= 0.0:
            # 该坐标在 support 上全为 0（或为负）：没有可归一化的量程 ⇒ 不提议。
            note("stage_magnitude_nonpositive")
            return None
        activations = [min(1.0, max(0.0, value / magnitude)) for value in column]
        activation_mean = _mean(activations)
        centered = [value - activation_mean for value in activations]
        square = sum(value * value for value in centered) / count
        if square == 0.0:
            # 读出在 support 上恒定：只能贡献一个常数，不构成"随输入变化"的结构。
            note("stage_activation_flat")
            return None
        target_mean = _mean([float(value) for value in targets])
        covariance = sum((float(targets[i]) - target_mean) * centered[i]
                         for i in range(len(support))) / count
        readout_weight = covariance / square
        if readout_weight == 0.0:
            note("stage_readout_weight_zero")
            return None
        basis = round(target_mean - readout_weight * activation_mean, 12)
        current_basis = float(output_node.latent_state[0])
        before = _mean([abs(float(targets[i]) - float(predictions[i][index]))
                        for i in range(len(support))])
        after = _mean([abs(float(targets[i]) - (basis + readout_weight * activations[i]))
                       for i in range(len(support))])
        if not (after < before):
            # 这一坐标在 support 上换不来改善 ⇒ 不提议（与另一支同一判据）。
            note("stage_no_support_gain")
            return None
        note("stage_would_propose")
        latent = [0.0] * self._subgraph.shape.hidden_width
        latent[coordinate] = 1.0 / magnitude
        return DNHiddenPathwayCandidate(
            dimension=index, readout_coordinate=coordinate,
            readout_coordinate_kind=("observation" if coordinate < width else "action-code"),
            readout_latent=tuple(latent), readout_weight=readout_weight,
            bias_weight=0.0, output_basis=basis,
            current_basis=current_basis,
            basis_delta=round(basis - current_basis, 12),
            systematic_residual=float(systematic[index]),
            support_dispersion=float(dispersion[index]),
            correlation=float(correlation),
            coordinate_mean=float(mean), coordinate_scale=float(scale),
            support_error_before=before, support_error_after=after,
            activation_mean=activation_mean,
            activation_dispersion=math.sqrt(square),
            output_node_id=output_node.node_id,
            observation_node_id=observation_node.node_id,
            action_coupling=action_coupling)

    def _hidden_candidate(
        self, index: int, support: Sequence[DNTransitionEvidence],
        fed: Sequence[Sequence[float]],
        columns: Sequence[tuple[int, float, float, tuple[float, ...]]],
        observed: Sequence[Sequence[float]], predictions: Sequence[Sequence[float]],
        systematic: Sequence[float], dispersion: Sequence[float],
        observation_node: Any, output_node: Any,
        note: Callable[[str], None] = _noop_note,
    ) -> DNHiddenPathwayCandidate | None:
        """按模块文档里的写死规则构造一个隐藏读出通路候选（失败即不提议）。

        ``note`` 是 T73 的只读诊断计数器（默认 `_noop_note` ⇒ **一行都不执行**）。
        **两条分派路径都必须把 note 传下去**：生产跑 `affine`，若插桩只落在
        `clamped-basis` 那条分支上，观察到的"没有候选"其实就是"没有记录"
        —— 那会是 T71 的第四个变体（契约分裂）。有测试专门钉死 affine 路径也收到 note。
        """
        shape = self._subgraph.shape
        width = shape.input_dim
        targets = [float(row[index]) for row in observed]
        center = _mean(targets)
        if center == 0.0:
            note("stage_center_zero")
            return None
        # 目标激活：均�?= 操作点（0.5），使读出落在可响应区间。
        target = [value / (2.0 * center) for value in targets]
        target_mean = _mean(target)
        centered = tuple(value - target_mean for value in target)
        count = float(len(support))
        target_scale = math.sqrt(sum(value * value for value in centered) / count)
        if target_scale <= 0.0:
            # 该维的观察在 support 上完全没有变化：没有"随输入变�?的读出可长。
            note("stage_target_flat")
            return None
        # 相关系数门槛：n 个样本上相关系数的零假设标准误是 1/sqrt(n-1)，因。
        # |corr| > 1/sqrt(n-1) 就是"这个方向不是噪声"的经典判据（只依赖样本数。
        # 不含任何可调常数）。它�?T14 选输出维�?系统性残�?> 残差离散�?同一精神。
        threshold = 1.0 / math.sqrt(max(1.0, count - 1.0))
        scored: list[tuple[float, int, float, float, float]] = []
        # 动作耦合证据（只在显式启用优先策略时收集；未启用时**一行都不执行**）：
        # 观察区与动作区各自最强的 |corr|。这两个值本来就在下面的循环里算出来，
        # 因此不增加任何扫描或数据访问。
        best_observation_correlation = 0.0
        best_action_correlation = 0.0
        width = int(shape.input_dim)
        for coordinate, mean, scale, column in columns:
            correlation = sum(map(_mul, centered, column)) / count / target_scale
            if self._action_coupled_priority_policy is not None:
                if coordinate < width:
                    best_observation_correlation = max(
                        best_observation_correlation, abs(correlation))
                else:
                    best_action_correlation = max(
                        best_action_correlation, abs(correlation))
            if abs(correlation) <= threshold:
                continue
            scored.append((abs(correlation), coordinate, correlation, mean, scale))
        if not scored:
            note("stage_no_significant_coordinate")
            return None
        action_coupling = self._action_coupling_record(
            best_observation_correlation, best_action_correlation)
        # �?|相关| 降序；并列时取更小的坐标（确定性）。
        scored.sort(key=lambda item: (-item[0], item[1]))
        activation_observation = [
            self._activation(observation_node.node_id, item) for item in support]
        if any(value is None for value in activation_observation):
            return None
        for _magnitude, coordinate, correlation, mean, scale in scored:
            if shape.output_readout == READOUT_AFFINE:
                # ⚠️ T73 判据：**退化坐标一律拒绝**。一个坐标在 support 上只有
                # `m <= 2` 个不同取值时，`m = 2` **恒**给出 `|corr| = 1`（两点必共线），
                # 于是它必然挤掉所有真实信号 —— 那不是"拟合得好"，是**共线性假象**
                # （生产实测：选出的是它，接受后只是把偏置搬了个位置）。
                # 判据只对 `affine` 生效；`clamped-basis` 那条分支**有意不加**
                # （它有 `clamp` 饱和与 `dispersion_act == 0` 两道既有保护，
                # 且历史上没有它选出退化坐标的证据）—— 见 `MIN_HIDDEN_READOUT_DISTINCT_VALUES`。
                #
                # ⚠️ **列的来源必须是 `fed` 现场取**，不能复用 `columns` 那个循环的
                # `column` 变量：`propose_hidden` 里构造 `columns` 时也用名叫 `column`
                # 的**局部变量**，而本函数的参数 `columns` 只带 `(coordinate, mean,
                # scale, 标准化列)` —— 名字撞上就会静默拿到**错的那一列**
                # （我自己在这里踩过：拿到的是最后一个坐标的列，判据因此全部误拒）。
                if _distinct_value_count(
                        [float(vector[coordinate]) for vector in fed]) \
                        < MIN_HIDDEN_READOUT_DISTINCT_VALUES:
                    note("stage_coordinate_too_few_values")
                    continue
                # ⚠️ T71：下面这一整套（`target → 0.5`、`bias` 钉操作点、`basis = 尺度`）
                # 是**乘法读数**（`prediction = clamp(pre,0,1) × basis`）的代数，在
                # `affine`（`prediction = basis + pre`）下按构造就是错的，而且它算出的
                # 读出激活 `clamp(bias·a + inner)` 与真实接线**不是同一个前向**
                # （真实前向里读出节点没有偏置项）。affine 下走另一支。
                candidate = self._affine_hidden_candidate(
                    index, coordinate, correlation, mean, scale, support, fed, targets,
                    predictions, systematic, dispersion, observation_node, output_node,
                    note=note, action_coupling=action_coupling)
                if candidate is not None:
                    return candidate
                continue
            # ⚠️ T73 登记：**这条分支有意不加** `MIN_HIDDEN_READOUT_DISTINCT_VALUES`
            # 判据 —— 乘法读数这边有 `clamp` 饱和与下面的 `dispersion_act == 0`
            # 两道既有保护，且没有任何一根真实数据根上出现过它选出退化坐标的证据
            # ⇒ 保持逐位不变（历史可比）。**残余风险**：`m = 2` 的坐标在这里同样会
            # 给出 `|corr| = 1`，将来若切换/启用这条分支，**必须同步这条判据**，
            # 否则就是一次有意留下的 T71 式契约分裂。
            # 读出权重就是**一步规则的系数本身**（不再另做归一化）：它已经把投影的
            # 尺度标定�?能预测目标激活的那一�?（p 的标准差 �?|corr|·sd(t)），因此
            # 在留出上不会因为 support 的极值而贴边饱和。投影里的直流（c·μ/σ）由偏置
            # 边抵消，使操作点落在激活范围的中点。
            latent = [0.0] * shape.hidden_width
            latent[coordinate] = correlation * target_scale / scale
            bias = OPERATING_POINT - correlation * target_scale * mean / scale
            activations: list[float] = []
            for i in range(len(support)):
                pre = latent[coordinate] * float(fed[i][coordinate])
                inner = 0.0 if pre < 0.0 else (1.0 if pre > 1.0 else pre)
                total = bias * float(activation_observation[i]) + inner
                activations.append(
                    0.0 if total < 0.0 else (1.0 if total > 1.0 else total))
            activation_mean = _mean(activations)
            dispersion_act = math.sqrt(
                sum((value - activation_mean) ** 2 for value in activations) / count)
            if dispersion_act == 0.0:
                # 读出�?support 上恒定（贴边饱和或该坐标无变化）：这样的"隐藏结构"
                # 只能贡献一个常数，不可能承�?隐藏活动模式随输入变�?——如实跳过，
                # 绝不把它当成生长（这正是 `inert` 的定义）。
                continue
            square = sum(value * value for value in activations) / count
            if square <= 0.0:
                continue
            basis = sum(targets[i] * activations[i]
                        for i in range(len(support))) / (square * count)
            if basis == 0.0:
                continue
            before = _mean([abs(targets[i] - float(predictions[i][index]))
                            for i in range(len(support))])
            after = _mean([abs(targets[i] - basis * activations[i])
                           for i in range(len(support))])
            if not (after < before):
                continue
            return DNHiddenPathwayCandidate(
                dimension=index, readout_coordinate=coordinate,
                readout_coordinate_kind=(
                    "observation" if coordinate < width else "action-code"),
                readout_latent=tuple(latent), readout_weight=1.0,
                bias_weight=round(bias, 12), output_basis=round(basis, 12),
                current_basis=float(output_node.latent_state[0]),
                basis_delta=round(basis - float(output_node.latent_state[0]), 12),
                systematic_residual=float(systematic[index]),
                support_dispersion=float(dispersion[index]),
                correlation=correlation,
                coordinate_mean=mean, coordinate_scale=scale,
                support_error_before=before, support_error_after=after,
                activation_mean=activation_mean,
                activation_dispersion=dispersion_act,
                output_node_id=output_node.node_id,
                observation_node_id=observation_node.node_id,
                action_coupling=action_coupling)
        return None

    # -- 判定 + 提交（提交失败或判定不通过即回滚到提交前） --------------------
    def evaluate(
        self,
        candidate: DNGrowthCandidate,
        *,
        holdout: Sequence[DNTransitionEvidence],
        evidence_refs: Sequence[str],
        support: Sequence[str],
        counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> DNGrowthDecision:
        """提交一个候选并在 **holdout** 上判定；不通过则把图恢复到提交前。"""
        graph = self._subgraph.graph
        before_revision = graph.revision
        before_nodes, before_edges = len(graph.nodes), len(graph.edges)
        holdout_values = tuple(holdout)
        raw = self._new_candidate_capture(candidate, holdout_values)
        # 动作后果模式：残差候选只改观察边/输出基，无法证明动作参数后果，**提交前**
        # 显式拒绝（直接调用 evaluate 的路径也被这条守住）。
        if (self.parameter_consequence_mode
                and self._action_consequence_policy is not None
                and self._action_consequence_policy.require_joint_candidate):
            observation_coordinate, action_coordinate = (
                self.candidate_action_consequence_coordinates(candidate))
            return self._consequence_rejection(
                candidate,
                "action-consequence-requires-joint: an observation-only residual "
                "candidate cannot demonstrate an action-parameter consequence; "
                "explicitly rejected before commit (no structure changed)",
                evidence_refs=evidence_refs, support=support,
                counterexamples=counterexamples, holdout_markers=holdout_markers,
                holdout_size=len(holdout_values),
                observation_coordinate=observation_coordinate,
                action_coordinate=action_coordinate, joint=False)
        try:
            error_before = self._measure_candidate_phase(raw, "before")
        except DNGrowthError as exc:
            return self._decision(
                candidate, "REJECTED", f"holdout-not-measurable: {exc}",
                None, None, None, None, None, False, before_revision,
                before_nodes, before_edges, evidence_refs, support,
                counterexamples, holdout_markers, holdout_size=len(holdout_values))
        mean_before = _mean(error_before)
        standard_error = _standard_error(error_before)
        # 提交前的**必要**预筛（不是放宽门槛，而是省掉注定失败的提交）：留出误差的
        # 改善量在每条转移上都不可能超过该维系统性残差的绝对值，因此。
        # |系统性残差| �?门槛，mean(d) > 门槛 必然不成立。这样的候选直接如实拒绝，
        # 既不浪费一次有界尝试，也不会因�?提交又回�?扰动结构。
        # The legacy global-SE prefilter is not a necessary condition for
        # paired-dimension acceptance: unrelated output variance cannot veto
        # a gain measured against its own paired SE. Keep the legacy path intact.
        if (not self._paired_dimension_gate
                and abs(candidate.systematic_residual) <= standard_error):
            return self._decision(
                candidate, "REJECTED",
                ("holdout-gate-cannot-pass: |systematic_residual| "
                 f"{abs(candidate.systematic_residual):.6f} <= standard error "
                 f"{standard_error:.6f}, so the mean improvement cannot exceed the "
                 "gate; no structure is committed"),
                mean_before, None, None, standard_error, None, False,
                before_revision, before_nodes, before_edges, evidence_refs, support,
                counterexamples, holdout_markers, holdout_size=len(holdout_values))
        # 快照只在真正要提交之前取：预测阶段不需要它。
        # 测量"提交�?的留出误差是只读的，此时没有任何变异在飞，因此先让出一次，
        # 让转移线程的读取路径有机会插进来（见 `_breathe`；不改变任何判定）。
        self._breathe()
        # 逐维配对判据（T60）：**提交前**先测候选那一维；未启用时不测（零额外代价）。
        dimension_before = (self.dimension_errors(holdout_values, candidate.dimension)
                            if self._paired_dimension_gate else None)
        # §H2/S3：**事务段**（图变异 + 判定 + 回退 + 控制态推进 + 落盘）整段在
        # `_mutation_section()` 里：`whole-cycle`（默认）下它是空操作（外层已经在
        # 整轮持锁），`preview-outside-lock` 下它取同一把图锁 ⇒ 读取路径与预检
        # 仍然与图变异互斥，而**只读前段**（上面已跑完的捕获/提交前测量/预筛）
        # 与整个提议阶段（`propose*`）都在锁外。判定顺序、门、预算一行不改。
        with self._mutation_section():
            return self._evaluate_transaction(
                candidate, raw=raw, graph=graph, holdout_values=holdout_values,
                error_before=error_before, mean_before=mean_before,
                standard_error=standard_error,
                before_revision=before_revision, before_nodes=before_nodes,
                before_edges=before_edges, evidence_refs=evidence_refs,
                support=support, counterexamples=counterexamples,
                holdout_markers=holdout_markers,
                dimension_before=dimension_before)
    
    def _evaluate_transaction(
        self, candidate: DNGrowthCandidate, *, raw: Mapping[str, Any],
        graph: DigitalNeuronGraph, holdout_values: Sequence[DNTransitionEvidence],
        error_before: Sequence[float], mean_before: float, standard_error: float,
        before_revision: int,
        before_nodes: int, before_edges: int, evidence_refs: Sequence[str],
        support: Sequence[str], counterexamples: Sequence[str],
        holdout_markers: Sequence[str], dimension_before: Any,
    ) -> DNGrowthDecision:
        """`evaluate` 的**事务段**（§H2/S3）：从取回滚快照到控制态推进 + 落盘。

        逐字节等于拆分前 `evaluate` 的后半段；拆分只为把**只读前段**（构造捕获、
        提交前留出测量、旧的预筛）留在锁外，使 `preview-outside-lock` 下每次图锁
        持有 ≈ 单个候选的事务（实测 ~1.8 s）而不是整轮（~20 s）。
        """
        snapshot = graph.snapshot()
        created: dict[str, str] = {}
        try:
            created = self._commit(
                candidate, evidence_refs=evidence_refs, support=support,
                counterexamples=counterexamples,
                holdout_markers=holdout_markers)
            error_after = self._measure_candidate_phase(raw, "after")
        except Exception as exc:  # noqa: BLE001 - 提交失败必须回滚，绝不留半成。
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED", f"commit-failed: {type(exc).__name__}: {exc}",
                mean_before, None, None, standard_error, None, False, before_revision,
                before_nodes, before_edges, evidence_refs, support,
                counterexamples, holdout_markers, holdout_size=len(holdout_values))
        mean_after = _mean(error_after)
        improvements = [error_before[index] - error_after[index]
                        for index in range(len(error_before))]
        fraction = sum(1 for value in improvements if value > 0.0) / float(
            len(improvements))
        changed = any(abs(value) > 1e-12 for value in improvements)
        summary = (f"mean_improvement={_mean(improvements):.6f}, "
                   f"standard_error={standard_error:.6f}, "
                   f"improved_fraction={fraction:.6f}, "
                   f"holdout_n={len(improvements)}")
        if not changed:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "dn-growth-inert: the committed structure does not change any "
                "holdout prediction; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, False, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values))
        # 判据的唯一实现（默认逐位不变；打开逐维配对后见 `_acceptance_verdict`）。
        if self._paired_dimension_gate:
            # 这是**提交之后**的只读测量：它抛错时图已经被改写，若不在此回滚就会留下
            # "结构已提交、却没有任何判定落账"的半成品（阶段A 事务恢复）。
            try:
                dimension_after = self.dimension_errors(
                    holdout_values, candidate.dimension)
            except Exception as exc:  # noqa: BLE001 - 提交后量不出来必须回滚
                self._restore(snapshot)
                return self._decision(
                    candidate, "REJECTED",
                    "post-commit-measurement-failed: "
                    f"{type(exc).__name__}: {exc}; the committed structure was "
                    "restored before any decision was recorded",
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, True, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values))
            dimension_paired = (dimension_before, dimension_after)
        else:
            dimension_paired = None
        gate_ok, gate_kind, gate_extra = self._acceptance_verdict(
            improvements, standard_error, fraction, dimension_paired)
        summary = summary + (
            "" if gate_extra["dimension_paired_gain"] is None else
            f", dimension_paired_gain={gate_extra['dimension_paired_gain']:.6f}, "
            f"dimension_paired_se={gate_extra['dimension_paired_se']:.6f}, "
            f"gate_kind={gate_kind}")
        if not gate_ok:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                ("holdout-gate-not-passed (requires mean improvement > standard "
                 "error AND improved fraction >= 2/3): " if gate_kind
                 == "holdout-gate-v1" else
                 "paired-dimension-gate-not-passed (requires the candidate's own "
                 "dimension to improve beyond its paired standard error, the total "
                 "error not to get significantly worse, AND improved fraction "
                 ">= 2/3): ") + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), gate_kind=gate_kind,
                dimension_paired_gain=gate_extra["dimension_paired_gain"],
                dimension_paired_se=gate_extra["dimension_paired_se"],
                min_effect_size=gate_extra.get("min_effect_size"))
        # 第二道（结构健康，F2）：留出门只�?误差降了没有"，它**看不�?*"信息被压。
        # 了没�?。实测（T44-C）：误差确实降了 3.6 倍的候选，把有效输出维数从 63 压到
        # 11、系数病态到 �?.4e10 ——留出门照样给它通过。因此接受之前再加一�?*成对**
        # 结构健康条件（与提交前的同一张图比较，见 growth_health）。
        #
        # 位置很关键：放在留出�?*通过之后**，所以被拒的候选不付测量代价；也放。
        # `_generation += 1` 与落�?*之前**，所以拒绝时结构一定被恢复（回滚路径与
        # 留出门失败完全相同，不留半成品）。
        try:
            health = self._health_gate(snapshot)
        except Exception as exc:  # noqa: BLE001 - 量不出来就不放行（失败闭合）
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "structural-health-unmeasurable: "
                f"{type(exc).__name__}: {exc}; failing closed rather than accepting "
                "growth whose structural effect could not be measured; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values))
        if health is not None and health["passed"] is not True:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "structural-health-gate-not-passed: " + _health_summary(health)
                + "; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), structural_health=health)
        next_generation = self._generation + 1
        verified_generation = DNVerifiedGeneration(
            generation=next_generation, dimension=candidate.dimension,
            weight=candidate.weight, output_basis=candidate.output_basis,
            edge_id=created.get("edge_id"),
            node_id=created.get("node_id"),
            replaced_edge_id=candidate.replaces_edge_id,
            graph_revision=graph.revision, snapshot=snapshot,
            snapshot_hash=snapshot.snapshot_hash,
            holdout_mean_error=mean_after,
            holdout_error_standard_error=standard_error,
            holdout_size=len(holdout_values),
            accepted_at_evidence=len(self._evidence),
            holdout_evidence=holdout_values,
            holdout_evidence_refs=tuple(item.evidence_ref
                                        for item in holdout_values),
            pathway=("basis-only" if candidate.basis_only
                      else "residual-correction"))
        self._generation = next_generation
        self._verified.append(verified_generation)
        # 被接受的结构必须落盘：否则重启后子图回到旧结构，"生长"只存在于内存里。
        # 保存是原子写（graph.save：临时文�?+ fsync + os.replace）；保存失败**�?*
        # 静默：状态改�?COMMITTED_UNPERSISTED 并带上原因，同时图仍然保留在内存。
        # （回退指针也仍然有效）。
        save_error: str | None = None
        try:
            self._subgraph.save()
        except Exception as exc:  # noqa: BLE001 - 如实记录，绝不假装已持久。
            save_error = f"{type(exc).__name__}: {exc}"
        try:
            if save_error is not None:
                return self._decision(
                    candidate, "COMMITTED_UNPERSISTED",
                    "holdout-gate-passed but the grown structure could not be persisted: "
                    f"{save_error}; " + summary,
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, True, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values),
                    created_edge_id=created.get("edge_id"),
                    created_node_id=created.get("node_id"),
                    structural_health=health)
            return self._decision(
                candidate, "ACCEPTED",
                "holdout-gate-passed: " + summary
                + (f"; structural-health-gate-passed: {_health_summary(health)}"
                   if health is not None else ""),
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), created_edge_id=created.get("edge_id"),
                created_node_id=created.get("node_id"), structural_health=health,
                # 被接受的判定**同样**必须记下当时用的是哪套判据与逐维配对数——
                # 否则账本里"接受"这一类记录会缺口径，跨版本就不可比（T60 实测发现的缺口）。
                gate_kind=gate_kind,
                dimension_paired_gain=gate_extra["dimension_paired_gain"],
                dimension_paired_se=gate_extra["dimension_paired_se"],
                min_effect_size=gate_extra.get("min_effect_size"))
        except Exception as exc:  # noqa: BLE001 - 判定记录失败必须连控制态一起回滚
            self._rollback_failed_accept(snapshot, next_generation, exc)
            raise

    def evaluate_hidden(
        self,
        candidate: DNHiddenPathwayCandidate,
        *,
        holdout: Sequence[DNTransitionEvidence],
        evidence_refs: Sequence[str],
        support: Sequence[str],
        counterexamples: Sequence[str],
        holdout_markers: Sequence[str],
    ) -> DNGrowthDecision:
        """提交一个隐藏读出通路候选并在 **holdout** 上判定；不通过即恢复到提交前。

        与 `evaluate` 同一套判定（留出误差均值、留出集自身离散度给出的门槛、2/3 占比、
        惰性拒绝、接受即落盘），额外记录**同一输入 + 同一动作**下前向输出是否真的改变
        （外部评审要求的那条因果链：结构变化 → 隐藏活动模式变化 → 前向输出变化）。
        """
        graph = self._subgraph.graph
        before_revision = graph.revision
        before_nodes, before_edges = len(graph.nodes), len(graph.edges)
        holdout_values = tuple(holdout)
        raw = self._new_candidate_capture(candidate, holdout_values)
        try:
            error_before = self._measure_candidate_phase(raw, "before")
        except DNGrowthError as exc:
            return self._decision(
                candidate, "REJECTED", f"holdout-not-measurable: {exc}",
                None, None, None, None, None, False, before_revision,
                before_nodes, before_edges, evidence_refs, support,
                counterexamples, holdout_markers, holdout_size=len(holdout_values))
        mean_before = _mean(error_before)
        standard_error = _standard_error(error_before)
        reference = holdout_values[-1] if holdout_values else None
        reference_before = self._predict(reference) if reference is not None else None
        # 动作后果模式：提交**前**先取候选维在留出上的预测（差分门的"前"基线）。
        # 只读，未提交任何结构；不可测时如实拒绝而不是用 0 顶替。
        consequence_before_preds: tuple[float, ...] | None = None
        if self.parameter_consequence_mode:
            try:
                consequence_before_preds = self.dimension_predictions(
                    holdout_values, candidate.dimension)
            except DNGrowthError as exc:
                return self._decision(
                    candidate, "REJECTED",
                    f"action-consequence-unmeasurable: {exc}",
                    mean_before, None, None, standard_error, None, False,
                    before_revision, before_nodes, before_edges, evidence_refs,
                    support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values),
                    action_consequence={
                        "mode": "parameter-consequence",
                        "rejection_reason": f"action-consequence-unmeasurable: {exc}",
                        "paired_metrics": None, "forward_preview": None})
        # 测量"提交�?的留出误差与参照前向都是只读的；此处让出一次（不改变判定）。
        self._breathe()
        # 逐维配对判据（T60）：与 `evaluate` **同一套**实现（隐藏通路也走同一条路）。
        dimension_before = (self.dimension_errors(holdout_values, candidate.dimension)
                            if self._paired_dimension_gate else None)
        # §H2/S3：**事务段**（隐藏通路提交 + 判定 + 回退 + 控制态推进 + 落盘）。
        # 与 `evaluate` 同一条纪律：`whole-cycle`（默认）下是空操作，
        # `preview-outside-lock` 下只在这里取图锁。
        with self._mutation_section():
            return self._evaluate_hidden_transaction(
                candidate, raw=raw, graph=graph, holdout_values=holdout_values,
                error_before=error_before, mean_before=mean_before,
                standard_error=standard_error,
                reference=reference, reference_before=reference_before,
                consequence_before_preds=consequence_before_preds,
                before_revision=before_revision, before_nodes=before_nodes,
                before_edges=before_edges, evidence_refs=evidence_refs,
                support=support, counterexamples=counterexamples,
                holdout_markers=holdout_markers,
                dimension_before=dimension_before)
    
    def _evaluate_hidden_transaction(
        self, candidate: DNHiddenPathwayCandidate, *, raw: Mapping[str, Any],
        graph: DigitalNeuronGraph, holdout_values: Sequence[DNTransitionEvidence],
        error_before: Sequence[float], mean_before: float, standard_error: float,
        reference: Any,
        reference_before: Any, consequence_before_preds: Any,
        before_revision: int, before_nodes: int, before_edges: int,
        evidence_refs: Sequence[str], support: Sequence[str],
        counterexamples: Sequence[str], holdout_markers: Sequence[str],
        dimension_before: Any,
    ) -> DNGrowthDecision:
        """`evaluate_hidden` 的**事务段**（§H2/S3）：与 `_evaluate_transaction` 同一拆分。

        逐字节等于拆分前 `evaluate_hidden` 的后半段。
        """
        snapshot = graph.snapshot()
        created: dict[str, Any] = {}
        try:
            created = self._commit_hidden(
                candidate, evidence_refs=evidence_refs, support=support,
                counterexamples=counterexamples, holdout_markers=holdout_markers)
            error_after = self._measure_candidate_phase(raw, "after")
        except Exception as exc:  # noqa: BLE001 - 提交失败必须回滚，绝不留半成。
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED", f"commit-failed: {type(exc).__name__}: {exc}",
                mean_before, None, None, standard_error, None, False, before_revision,
                before_nodes, before_edges, evidence_refs, support,
                counterexamples, holdout_markers, holdout_size=len(holdout_values))
        mean_after = _mean(error_after)
        improvements = [error_before[index] - error_after[index]
                        for index in range(len(error_before))]
        fraction = sum(1 for value in improvements if value > 0.0) / float(
            len(improvements))
        changed = any(abs(value) > 1e-12 for value in improvements)
        forward_changed = False
        forward_delta: float | None = None
        dim_delta: float | None = None
        if reference is not None and reference_before is not None:
            # **提交之后**的参照前向：抛错同样必须回滚（阶段A 事务恢复）。
            try:
                reference_after = self._predict(reference)
            except Exception as exc:  # noqa: BLE001 - 提交后参照前向失败必须回滚
                self._restore(snapshot)
                return self._decision(
                    candidate, "REJECTED",
                    "post-commit-measurement-failed: "
                    f"{type(exc).__name__}: {exc}; the committed hidden pathway was "
                    "restored before any decision was recorded",
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, changed, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values), pathway="hidden-readout")
            if reference_after is not None:
                deltas = [abs(float(reference_after[index]) - float(reference_before[index]))
                          for index in range(len(reference_before))]
                forward_delta = max(deltas)
                dim_delta = deltas[candidate.dimension]
                forward_changed = forward_delta > 1e-12
        summary = (f"mean_improvement={_mean(improvements):.6f}, "
                   f"standard_error={standard_error:.6f}, "
                   f"improved_fraction={fraction:.6f}, "
                   f"holdout_n={len(improvements)}, "
                   f"same_input_forward_changed={forward_changed}, "
                   f"same_input_forward_max_delta="
                   f"{'None' if forward_delta is None else f'{forward_delta:.6f}'}")
        extra = dict(pathway="hidden-readout",
                     readout_coordinate=candidate.readout_coordinate,
                     readout_coordinate_kind=candidate.readout_coordinate_kind,
                     bias_weight=candidate.bias_weight,
                     retired_edge_ids=tuple(created.get("retired_edge_ids", ())),
                     same_input_prediction_changed=forward_changed,
                     same_input_prediction_max_delta=forward_delta,
                     same_input_prediction_dim_delta=dim_delta,
                     readout_node_id=created.get("readout_node_id"),
                     joint=getattr(candidate, "joint", False),
                     readout_coordinates=tuple(
                         getattr(candidate, "readout_coordinates", ())),
                     matrix_condition=getattr(candidate, "matrix_condition", None),
                     interaction_ratio=getattr(candidate, "interaction_ratio", None))
        # §L：投影候选在事件里**自报家门**（未声明 §L 时返回空字典 ⇒ 载荷逐位不变）。
        extra.update(self._projection_decision_marker(candidate))
        # R2e：门控候选同理（未声明本工作项的开关时返回空字典 ⇒ 载荷逐位不变）。
        extra.update(self._gated_decision_marker(candidate))
        if getattr(candidate, "joint", False):
            # 联合候选进入留出判定后的**只读**记录（不写事件/账本）。
            self._joint_holdout_records.append({
                "dimension": candidate.dimension,
                "readout_coordinates": list(candidate.readout_coordinates),
                "matrix_condition": candidate.matrix_condition,
                "holdout_mean_before": mean_before,
                "holdout_mean_after": mean_after,
            })
            if len(self._joint_holdout_records) > 32:
                del self._joint_holdout_records[:len(self._joint_holdout_records) - 32]
        if not changed:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "dn-growth-inert: the committed hidden pathway does not change any "
                "holdout prediction; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, False, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), **extra)
        if not forward_changed:
            # 留出预测变了、但"同一输入 + 同一动作"下前向输出没变，说明改变来自别处。
            # 如实拒绝并回滚，绝不把它记成"隐藏结构改变了预�?。
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "dn-growth-inert-on-reference-input: the holdout predictions moved "
                "but the forward output for the same input and action did not; "
                + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), **extra)
        # 判据的唯一实现（与 `evaluate` 共用同一个函数，**不复制第二份逻辑**）。
        if self._paired_dimension_gate:
            # **提交之后**的只读测量：抛错必须回滚（阶段A 事务恢复）。
            try:
                dimension_after = self.dimension_errors(
                    holdout_values, candidate.dimension)
            except Exception as exc:  # noqa: BLE001 - 提交后量不出来必须回滚
                self._restore(snapshot)
                return self._decision(
                    candidate, "REJECTED",
                    "post-commit-measurement-failed: "
                    f"{type(exc).__name__}: {exc}; the committed hidden pathway was "
                    "restored before any decision was recorded",
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, True, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values), **extra)
            dimension_paired = (dimension_before, dimension_after)
        else:
            dimension_paired = None
        gate_ok, gate_kind, gate_extra = self._acceptance_verdict(
            improvements, standard_error, fraction, dimension_paired)
        extra = {**extra,
                 "gate_kind": gate_kind,
                 "dimension_paired_gain": gate_extra["dimension_paired_gain"],
                 "dimension_paired_se": gate_extra["dimension_paired_se"],
                 "min_effect_size": gate_extra.get("min_effect_size")}
        if not gate_ok:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                ("holdout-gate-not-passed (requires mean improvement > standard "
                 "error AND improved fraction >= 2/3): " if gate_kind
                 == "holdout-gate-v1" else
                 "paired-dimension-gate-not-passed (requires the candidate's own "
                 "dimension to improve beyond its paired standard error, the total "
                 "error not to get significantly worse, AND improved fraction "
                 ">= 2/3): ") + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), **extra)
        # 动作后果门（2026-09-13）：只在显式模式下启用。要求候选显式联合（观察 + 完整
        # 参数动作坐标），且"同一/相近 before、不同参数"的预测差分在留出上方向一致、
        # 改善超过预登记严格门（gain > se_multiplier*SE 且 paired_groups 足够）。
        # 常数 basis 修正在 affine 读数下差分逐位不变 ⇒ paired_gain==0 ⇒ 必被拒。
        if self.parameter_consequence_mode:
            observation_coordinate, action_coordinate = (
                self.candidate_action_consequence_coordinates(candidate))
            consequence: dict[str, Any] = {
                "mode": "parameter-consequence",
                "policy": (None if self._action_consequence_policy is None
                           else self._action_consequence_policy.to_dict()),
                "candidate_joint": bool(getattr(candidate, "joint", False)),
                "observation_coordinate": observation_coordinate,
                "action_coordinate": action_coordinate,
                "paired_metrics": None,
                "forward_preview": {
                    "same_input_prediction_changed": forward_changed,
                    "same_input_prediction_max_delta": forward_delta,
                },
                "rejection_reason": None,
            }
            extra = {**extra, "action_consequence": consequence}
            consequence_ok = True
            consequence_reason = "action-consequence-gate-passed"
            if observation_coordinate is None or action_coordinate is None:
                consequence_ok = False
                consequence_reason = (
                    "action-consequence-requires-joint: candidate does not carry "
                    "both an observation and an action-parameter coordinate")
            elif consequence_before_preds is None:
                consequence_ok = False
                consequence_reason = "action-consequence-unmeasurable"
            else:
                try:
                    after_preds = self.dimension_predictions(
                        holdout_values, candidate.dimension)
                    paired = self.action_conditioned_paired_metrics(
                        holdout_values, candidate.dimension,
                        before_predictions=consequence_before_preds,
                        after_predictions=after_preds)
                    consequence["paired_metrics"] = paired
                    consequence_ok, consequence_reason = (
                        self.action_conditioned_verdict(paired))
                except Exception as exc:  # noqa: BLE001 - 提交后量不出来即失败闭合并回滚
                    consequence_ok = False
                    consequence_reason = f"action-consequence-unmeasurable: {exc}"
            consequence["rejection_reason"] = (
                None if consequence_ok else consequence_reason)
            if not consequence_ok:
                self._restore(snapshot)
                return self._decision(
                    candidate, "REJECTED",
                    consequence_reason + "; " + summary,
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, True, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values), **extra)
        # 第二道（结构健康，F2）：�?`evaluate` 同一道条件、同一个位置（留出门通过之后。
        # 记世代与落盘之前），因此隐藏读出通路同样不能�?误差降了但信息被压掉"时通过。
        try:
            health = self._health_gate(snapshot)
        except Exception as exc:  # noqa: BLE001 - 量不出来就不放行（失败闭合）
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "structural-health-unmeasurable: "
                f"{type(exc).__name__}: {exc}; failing closed rather than accepting "
                "growth whose structural effect could not be measured; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), **extra)
        if health is not None and health["passed"] is not True:
            self._restore(snapshot)
            return self._decision(
                candidate, "REJECTED",
                "structural-health-gate-not-passed: " + _health_summary(health)
                + "; " + summary,
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), structural_health=health, **extra)
        next_generation = self._generation + 1
        verified_generation = DNVerifiedGeneration(
            generation=next_generation, dimension=candidate.dimension,
            weight=candidate.readout_weight, output_basis=candidate.output_basis,
            edge_id=created.get("edge_id"), node_id=created.get("node_id"),
            replaced_edge_id=None, graph_revision=graph.revision, snapshot=snapshot,
            snapshot_hash=snapshot.snapshot_hash,
            holdout_mean_error=mean_after,
            holdout_error_standard_error=standard_error,
            holdout_size=len(holdout_values),
            accepted_at_evidence=len(self._evidence),
            holdout_evidence=holdout_values,
            holdout_evidence_refs=tuple(item.evidence_ref
                                        for item in holdout_values), pathway="hidden-readout",
            readout_node_id=created.get("readout_node_id"),
            readout_coordinate=candidate.readout_coordinate,
            readout_coordinates=tuple(
                getattr(candidate, "readout_coordinates", ())))
        self._generation = next_generation
        self._verified.append(verified_generation)
        save_error: str | None = None
        try:
            self._subgraph.save()
        except Exception as exc:  # noqa: BLE001 - 如实记录，绝不假装已持久。
            save_error = f"{type(exc).__name__}: {exc}"
        try:
            if save_error is not None:
                return self._decision(
                    candidate, "COMMITTED_UNPERSISTED",
                    "holdout-gate-passed but the grown hidden pathway could not be "
                    f"persisted: {save_error}; " + summary,
                    mean_before, mean_after, _mean(improvements), standard_error,
                    fraction, True, before_revision, before_nodes, before_edges,
                    evidence_refs, support, counterexamples, holdout_markers,
                    holdout_size=len(holdout_values),
                    created_edge_id=created.get("edge_id"),
                    created_node_id=created.get("node_id"), structural_health=health,
                    **extra)
            return self._decision(
                candidate, "ACCEPTED",
                "holdout-gate-passed: " + summary
                + (f"; structural-health-gate-passed: {_health_summary(health)}"
                   if health is not None else ""),
                mean_before, mean_after, _mean(improvements), standard_error,
                fraction, True, before_revision, before_nodes, before_edges,
                evidence_refs, support, counterexamples, holdout_markers,
                holdout_size=len(holdout_values), created_edge_id=created.get("edge_id"),
                created_node_id=created.get("node_id"), structural_health=health,
                **extra)
        except Exception as exc:  # noqa: BLE001 - 判定记录失败必须连控制态一起回滚
            self._rollback_failed_accept(snapshot, next_generation, exc)
            raise

    def _commit_hidden(self, candidate: DNHiddenPathwayCandidate, *,
                       evidence_refs: Sequence[str], support: Sequence[str],
                       counterexamples: Sequence[str],
                       holdout_markers: Sequence[str]) -> dict[str, Any]:
        """提交一次隐藏读出通路生长（原子；证据不足时由图的证据门抛错，不吞错）。

        ``observation_node`` 显式传**候选拟合时实际使用**的那一个观察节点，使提交后
        前向里的 `bias_weight` 边源与候选的 `activation_observation` 是同一个节点；
        省略时提交端会退化成"排序最前的观察节点"（多通道下就是本次修掉的那个错配）。
        """
        created = self._subgraph.commit_hidden_readout_pathway(
            output_node=candidate.output_node_id,
            readout_latent=candidate.readout_latent,
            bias_weight=candidate.bias_weight,
            readout_weight=candidate.readout_weight,
            output_basis=candidate.output_basis,
            observation_node=candidate.observation_node_id,
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers),
            extra_readout_features=tuple(
                (latent, weight) for latent, weight in
                getattr(candidate, "gated_features", ())[1:]),
            preserve_readout_features=tuple(
                getattr(candidate, "preserved_readout_nodes", ())),
            max_readout_features=max(
                1, len(getattr(candidate, "gated_features", ()))
                + len(getattr(candidate, "preserved_readout_nodes", ()))))
        self._invalidate_dimension(candidate.dimension)
        return dict(created)

    def grow(
        self,
        *,
        evidence_refs: Sequence[str],
        counterexamples: Sequence[str],
        limit: int = MAX_CANDIDATES_PER_CYCLE,
        max_attempts: int = MAX_ATTEMPTS_PER_CYCLE,
    ) -> tuple[DNGrowthDecision, ...]:
        """跑一轮闭环：回退检查 → 提议 → 逐个判定。返回全部决定（含拒绝）。

        ``limit`` 是本轮**接受额度**；被拒绝的候选不占额度，因此会沿残差排序继续
        往下试，直到接受满额或试完 ``max_attempts``。写进变异的证据是**真实引用**
        的有界切片（见 `_bounded`）：证据门只要求 ≥2 条独立引用与三组非空证据。
        """
        if self._preview_clone_policy == PREVIEW_CLONE_POLICY:
            # §H2/S2：同一份未变内容只算一次摘要（**值逐位相同**，只是不再重算；
            # 真机一轮 16–46 次 snapshot ⇒ 省掉的是重复 sha256，不是任何信息）。
            self._subgraph.graph.enable_snapshot_digest_cache()
        evidence_window, support, holdout = self._split_window()
        decisions: list[DNGrowthDecision] = []
        self._last_cycle_skip = None
        # §AF：**在生长线程里**给这一轮的窗口算一次资格痕迹（只读落账；一个候选都
        # 不改）。未声明时这一行不执行（逐位不变），因此决策路径（`cycle.*`）与
        # 证据构造路径都**一个字不动**。
        if self._eligibility_tag is not None:
            self._eligibility_support_cache = None
            self._eligibility_note_round(
                evidence_window, predecessor=self._eligibility_predecessor)
        # §AG：E2 教学通道的**逐轮只读落账**（门的开/闭、tag 命中列数、掩码后行数）。
        # 同样只在**生长线程**里算，一个候选都不改；未声明 E2 时这一行不执行。
        if self._teaching_modulator is not None:
            self._modulator_cache = None
            self._modulator_note_round(evidence_window, row_set="evidence-window")
        self._decisions_made += 1
        self._note_hidden_cycle("total")
        # 本轮证据窗口契约（只读）：缺 before/action/after/evidence_ref 或声明编码下
        # 缺完整动作身份 => 不提议，如实返回空。绝不补伪造引用。
        self._active_window_contract = self.window_contract()
        if not self._active_window_contract.get("complete"):
            self._note_hidden_cycle("skipped_evidence_window_incomplete")
            self._last_cycle_skip = "evidence-window-incomplete"
            return ()
        short = self._short_split_reason(support, holdout)
        if short is not None:
            self._note_hidden_cycle("skipped_" + short.replace("-", "_"))
            self._last_cycle_skip = short
            return ()
        # K1（§K）：声明的判定监督在**这一轮开始时**按"整窗都带已声明判定"钉住。
        # 声明了监督却缺判定的轮次**不提议**（绝不在同一轮里混两种目标口径）。
        self._pin_verdict_supervision(evidence_window)
        # §AI：信用目标的**逐条取值**在同一时刻钉住（只读落账；未声明时是空操作）。
        # 它不改"这一轮提议不提议"：门不开的那一条只是**不被记学分**（目标回到观察
        # 值），其余照旧 —— 那是 E2 的写规则本身，不是本声明新加的条件。
        self._pin_credit_target(evidence_window)
        if self._verdict_supervision is not None \
                and self._verdict_supervision_active is not True:
            self._note_hidden_cycle("skipped_verdict_supervision_unavailable")
            self._last_cycle_skip = "verdict-supervision-unavailable"
            return ()
        # 目标口径的掩码在**这一轮开始时**�?support 钉住：本轮全�?error_before /
        # error_after 必须落在同一份掩码上（默认的原始单位和口径下这是空操作）。
        self.pin_objective(support)
        self._forget_stale_rejections()
        rollback = self.rollback_after_degradation(holdout)
        if rollback is not None:
            decisions.append(rollback)
            # 结构变了，旧候选的拒绝记忆不再成立。
            self._rejected.clear()
            self._health_rejected.clear()
            evidence_window, support, holdout = self._split_window()
            short = self._short_split_reason(support, holdout)
            if short is not None:
                self._note_hidden_cycle("skipped_" + short.replace("-", "_"))
                return tuple(decisions)
            # 回退检查本身已经用同一份掩码测过；support 不变时这里也是空操作。
            # 但显式再钉一次，保证"分隔点变了但 support 没变"这类情形不留下歧义。
            self.pin_objective(support)
        markers = tuple(f"holdout-transition:{item.evidence_ref}" for item in holdout)
        support_tags = tuple(f"support-transition:{item.evidence_ref}" for item in support)
        refs = tuple(evidence_refs)
        counter = tuple(counterexamples)
        if len(refs) < 2 or not counter:
            self._note_hidden_cycle("skipped_evidence_incomplete")
            # 证据门要�?�? 条独立引用与三组非空证据；不足时**不提�?*。
            # 绝不补伪造引用。
            self._last_cycle_skip = "evidence-incomplete"
            return tuple(decisions)
        if self.in_rollback_cooldown:
            self._note_hidden_cycle("skipped_rollback_cooldown")
            # 回退后冷静期：这一批经历刚刚被判定"不该�?，不允许立刻再长回去。
            # 回退检查已经在上面跑过，这里只是不再提议新变异。
            self._last_cycle_skip = "rollback-cooldown"
            return tuple(decisions)
        accepted = 0
        attempts = 0
        # 通用候选公平性（C1）：隐藏通路连续被额度跳过达到阈值时，本轮从**同一总
        # 接受额度**里为它预留有界槽位（残差通路的有效上限相应下调），使
        # `propose_hidden` 不再被饿死。总 `limit` / `max_attempts` 与所有门不变。
        residual_limit = limit
        reserved_slots = 0
        if (self._fairness_policy is not None
                and self._hidden_starved_cycles >= self._fairness_policy.starvation_cycles):
            reserved_slots = min(self._fairness_policy.reserved_hidden_slots, limit)
            residual_limit = max(0, limit - reserved_slots)
        residual_candidates = self.propose(
            support, holdout_markers=markers, evidence_refs=refs,
            counterexamples=counter, limit=max(limit, max_attempts))
        # 提议阶段只读图；它结束后立刻让出一次（�?`_breathe`）。
        self._breathe()
        pending = deque(residual_candidates)
        # 动作后果模式（2026-09-13）：显式联合策略 + 声明参数编码 + 动作后果策略三者
        # 同时成立时，observation-only 残差候选**在提交前显式拒绝**——它无法证明
        # "同一 before、不同参数"的预测后果，不得混进参数学习记录里伪装通过。
        consequence_required = (
            self.parameter_consequence_mode
            and self._action_consequence_policy is not None
            and self._action_consequence_policy.require_joint_candidate)
        if consequence_required:
            for candidate in residual_candidates:
                observation_coordinate, action_coordinate = (
                    self.candidate_action_consequence_coordinates(candidate))
                decisions.append(self._consequence_rejection(
                    candidate,
                    "action-consequence-requires-joint: an observation-only residual "
                    "candidate cannot demonstrate an action-parameter consequence; "
                    "explicitly rejected before commit (no structure changed)",
                    evidence_refs=self._graph_evidence(refs, 4),
                    support=self._graph_evidence(support_tags, 4),
                    counterexamples=self._graph_evidence(counter, 2),
                    holdout_markers=self._graph_evidence(markers, 2),
                    holdout_size=len(holdout),
                    observation_coordinate=observation_coordinate,
                    action_coordinate=action_coordinate, joint=False))
            pending.clear()
        while pending:
            if accepted >= residual_limit or attempts >= max_attempts:
                break
            candidate = pending.popleft()
            signature = self._signature(candidate)
            if signature in self._rejected:
                # 同一候选在同一批证据上已被拒绝过：如实记为 rejected-remembered。
                # 不再重复提交（不浪费有界的生长机会，也不伪装成新的尝试）。
                decisions.append(self._remembered(candidate, signature))
                if signature in self._health_rejected:
                    alternative = self._basis_alternative(candidate)
                    if alternative is not None:
                        pending.appendleft(alternative)
                continue
            attempts += 1
            previous_health_window = self._health_evidence_override
            self._health_evidence_override = self._health_evidence_from(evidence_window)
            try:
                decision = self.evaluate(
                    candidate, holdout=holdout, evidence_refs=self._graph_evidence(refs, 4),
                    support=self._graph_evidence(support_tags, 4),
                    counterexamples=self._graph_evidence(counter, 2),
                    holdout_markers=self._graph_evidence(markers, 2))
            finally:
                self._health_evidence_override = previous_health_window
            if decision.status == "ACCEPTED":
                accepted += 1
            else:
                self._rejected[signature] = self._evidence_serial
                if decision.reason.startswith('structural-health-gate-not-passed'):
                    self._health_rejected.add(signature)
                    alternative = self._basis_alternative(candidate)
                    if alternative is not None:
                        pending.appendleft(alternative)
            decisions.append(decision)
            # 候选之间显式让出（不改变任何判定）：见 `_breathe`。
            self._breathe()
        # 隐藏读出通路（T19）：只在还有接受额度时提议，且每轮最多尝试一个有界次数。
        # 放在残差修正之后，因此残差修正仍然优先占用接受额度——隐藏结构不�?更高�?
        # 的变异，它只是另一类候选，胜负同样由留出证据决定。
        if accepted >= limit:
            # ⚠️ 这一条提前返回在 `propose_hidden` **外面** —— 不记的话，"这一轮根本没
            # 调用隐藏通路"与"调用了但返回空"在报告里长得一模一样（复核方指出的盲区，
            # 而我自己正是在这里把 `calls == 1` 期望成了 1、实测 0）。
            self._note_hidden_cycle("skipped_limit")
            if self._fairness_policy is not None:
                # 公平性只在显式启用时计数；生产默认 None ⇒ 逐位不变。
                self._hidden_starved_cycles += 1
            return tuple(decisions)
        hidden_attempts = 0
        if self._fairness_policy is not None:
            # 隐藏通路本轮真的获得机会： starving 计数清零。
            self._hidden_starved_cycles = 0
        self._note_hidden_cycle("hidden_invoked")
        watched = self._hidden_diagnostics is not None
        live_sink: dict[str, Any] = {}
        diagnostic_window = (_diagnostic_window_fields(
            evidence_window, support, holdout,
            self._health_evidence_from(evidence_window),
            self._subgraph.graph)
            if watched else None)
        # 多坐标联合（v1）只在**显式启用策略且本轮确有公平保留槽**时尝试；否则
        # allow_joint=False，`propose_hidden` 逐位等同修复前行为。
        # 动作后果模式（consequence_required）下，observation-only 候选已被显式拒绝、
        # 不占接受额度，因此联合候选**天然**有预算；此时不再依赖"隐藏通路被饿死到
        # 阈值"才开联合，否则联合永远拿不到机会（可达性阻断）。这只是把同一预算内的
        # 机会给到唯一有资格的动作条件候选，不放宽任何门。
        allow_joint = self._joint_policy is not None and (
            bool(reserved_slots) or consequence_required)
        if allow_joint and self._joint_candidate_fairness_policy is not None:
            # 只在联合候选**真正可以尝试**的轮次推进轮转位置；同一轮的 live/direct
            # 双调用读到同一个值，T73 指纹对账因此逐位一致。计数随控制态持久，重启
            # 后调度顺序可复现。
            self._joint_turn_index += 1
        hidden_candidates = self.propose_hidden(
            support, holdout_markers=markers, evidence_refs=refs,
            counterexamples=counter, limit=MAX_HIDDEN_CANDIDATES_PER_CYCLE,
            diagnostics=(live_sink if watched else None), allow_joint=allow_joint)
        if watched:
            live_sink.update(diagnostic_window or {})
            # **同一时刻、同一批 evidence 对象**再 direct 调一次（T73 对账设计）：
            # 直接调用与 live 调用只差"调用路径"，时间变量被消掉。
            direct_sink: dict[str, Any] = {}
            direct_candidates = self.propose_hidden(
                support, holdout_markers=markers, evidence_refs=refs,
                counterexamples=counter, limit=MAX_HIDDEN_CANDIDATES_PER_CYCLE,
                diagnostics=direct_sink, allow_joint=allow_joint)
            direct_sink.update(diagnostic_window or {})
            self._hidden_diagnostics["rounds"].append({
                "live": live_sink,
                "direct": direct_sink,
                "live_candidates": [_hidden_candidate_signature(item)
                                    for item in hidden_candidates],
                "direct_candidates": [_hidden_candidate_signature(item)
                                      for item in direct_candidates],
                "fingerprints_identical": live_sink == direct_sink,
                "results_identical": ([_hidden_candidate_signature(item)
                                       for item in hidden_candidates]
                                      == [_hidden_candidate_signature(item)
                                          for item in direct_candidates]),
            })
        self._breathe()
        for candidate in hidden_candidates:
            if accepted >= limit or hidden_attempts >= MAX_HIDDEN_ATTEMPTS_PER_CYCLE:
                break
            signature = self._signature(candidate)
            if signature in self._rejected:
                decisions.append(self._remembered(candidate, signature))
                continue
            if consequence_required:
                observation_coordinate, action_coordinate = (
                    self.candidate_action_consequence_coordinates(candidate))
                if observation_coordinate is None or action_coordinate is None:
                    # 单坐标隐藏候选只读观察（或只读动作），没有"观察⊕动作"联合关系；
                    # 在参数学习模式下显式拒绝，绝不提交、绝不伪装通过。
                    decisions.append(self._consequence_rejection(
                        candidate,
                        "action-consequence-requires-joint: a hidden candidate "
                        "without both an observation and an action-parameter "
                        "coordinate cannot demonstrate an action consequence; "
                        "explicitly rejected before commit (no structure changed)",
                        evidence_refs=self._graph_evidence(refs, 4),
                        support=self._graph_evidence(support_tags, 4),
                        counterexamples=self._graph_evidence(counter, 2),
                        holdout_markers=self._graph_evidence(markers, 2),
                        holdout_size=len(holdout),
                        observation_coordinate=observation_coordinate,
                        action_coordinate=action_coordinate,
                        joint=bool(getattr(candidate, "joint", False))))
                    continue
            hidden_attempts += 1
            previous_health_window = self._health_evidence_override
            self._health_evidence_override = self._health_evidence_from(evidence_window)
            try:
                decision = self.evaluate_hidden(
                    candidate, holdout=holdout, evidence_refs=self._graph_evidence(refs, 4),
                    support=self._graph_evidence(support_tags, 4),
                    counterexamples=self._graph_evidence(counter, 2),
                    holdout_markers=self._graph_evidence(markers, 2))
            finally:
                self._health_evidence_override = previous_health_window
            if decision.status == "ACCEPTED":
                accepted += 1
            else:
                self._rejected[signature] = self._evidence_serial
            # §L：投影候选的逐轮账目回填（未声明投影策略时 `_projection_current_round`
            # 恒为 None ⇒ 一行都不执行，判定与记录逐位不变）。
            self._note_projection_decision(candidate, decision.status, decision.reason)
            # M3（R2）：门控候选的逐轮账目回填（未声明门控策略时 `_gated_current_round`
            # 恒为 None ⇒ 一行都不执行，判定与记录逐位不变）。
            self._note_gated_decision(candidate, decision.status, decision.reason)
            # §Q：维覆盖的逐轮账目回填（未声明维覆盖时一行都不执行）：这一轮的隐藏
            # 候选**进了判定**的维、以及其中落在被监督维上的条数。
            self._note_supervised_dimension_event(candidate)
            decisions.append(decision)
            self._breathe()
        if not decisions:
            # 真的进入了候选阶段，但没有任何候选被提出（残差与隐藏通路都为空）。
            # 生产据此如实记 `no_evidence`，不记候选失败。
            self._last_cycle_skip = "no-candidate-proposed"
        return tuple(decisions)

    def _breathe(self) -> None:
        """在两个候选之间**显式让出**：释放生长锁并让出 GIL，然后重新取回。

        为什么（T18/T19）：生长轮在后台线程里持着与读取路径互斥的锁。一轮里可能连续
        判定多个候选，每个候选都要在留出集上反复前向；不显式让出时，一次生长轮会把锁
        连续占用整轮（实测最长 2.72 s），转移线程的竞争结算前向只能干等。这里在**没有
        任何变异在飞**的时刻（一个候选已经判定完、下一个还没开始）释放锁并让出 GIL，
        于是转移线程/观察线程有机会插进来。

        **不改变任何判定语义**：让出只发生在候选之间，候选顺序、门槛、留出误差、
        回退判定都逐条不变。锁不是本线程持有时（同步调用路径）只让出 GIL。
        """
        lock = self._worker_lock
        owned = getattr(lock, "_is_owned", None) if lock is not None else None
        if lock is None or owned is None or not owned():
            time.sleep(0)
            return
        lock.release()
        try:
            time.sleep(0)
        finally:
            lock.acquire()

    def _basis_alternative(self, candidate: DNGrowthCandidate) -> DNGrowthCandidate | None:
        """Support-fitted intercept alternative after a restored health rejection.

        The queue sends this through the same attempt budget, rejection memory,
        holdout evaluation and health gate as every other direct candidate.
        """
        if candidate.basis_only or self._subgraph.shape.output_readout != READOUT_AFFINE:
            return None
        basis = round(candidate.current_basis + candidate.systematic_residual, 6)
        if basis == candidate.current_basis:
            return None
        return replace(candidate, basis_only=True, weight=candidate.current_weight,
            weight_delta=0.0, output_basis=basis,
            basis_delta=round(basis-candidate.current_basis, 6), replaces_edge_id=None)

    def _signature(self, candidate: Any) -> tuple[Any, ...]:
        if isinstance(candidate, DNHiddenPathwayCandidate):
            if getattr(candidate, "joint", False):
                # 联合候选用独立签名，绝不与同维单坐标候选的拒绝记忆相撞。
                # 签名必须**扁平且 JSON 可往返**：它会被写进控制态
                # （`[[list(signature), at]]`）再读回并转成 dict 键；若把坐标元组
                # 嵌成嵌套列表，读回后 `tuple(item[0])` 会残留一个 list，dict/set
                # 键因此不可哈希。坐标直接展开成标量，往返后逐位相等。
                return ("hidden-readout-joint", candidate.dimension,
                        *tuple(candidate.readout_coordinates),
                        candidate.readout_weight, candidate.output_basis)
            # 单坐标候选保持原来的 5 元签名**逐位不变**（旧控制态兼容）。
            return ("hidden-readout", candidate.dimension, candidate.readout_coordinate,
                    candidate.readout_weight, candidate.output_basis)
        return ("basis-only" if candidate.basis_only else "residual-correction",
                candidate.dimension, candidate.weight, candidate.output_basis)

    def _forget_stale_rejections(self) -> None:
        """证据明显变化后允许重试：新增超过半个 support 即作废拒绝记忆。"""
        support, _ = self.split()
        window = max(1, len(support) // 2)
        for signature, at in list(self._rejected.items()):
            if self._evidence_serial - at >= window:
                del self._rejected[signature]
                self._health_rejected.discard(signature)

    @staticmethod
    def _degradation_of(
        generation: DNVerifiedGeneration, errors: Sequence[float]
    ) -> tuple[float, float, float]:
        """``(退化量, 容忍度, 变差占比)``——回退判定与预检共用的唯一口径。"""
        mean_now = _mean(errors)
        degradation = mean_now - generation.holdout_mean_error
        worse = sum(1 for value in errors
                    if value > generation.holdout_mean_error)
        return degradation, generation.holdout_error_standard_error, \
            worse / float(len(errors))

    def _paired_degradation(
        self, generation: DNVerifiedGeneration,
        evidence: Sequence[DNTransitionEvidence],
    ) -> tuple[float, float, float]:
        """**配对**退化判定：``(退化量, 容忍度, 变差占比)``。

        在同一批（新）证据上同时测量**当前图**与**该世代提交前的图**（快照重建，
        只读）的留出误差，令 ``d_i = 旧图误差_i − 当前图误差_i``：

        - ``d_i > 0`` 表示这条生长让第 i 条经历**更准**；
        - ``d_i < 0`` 表示它让第 i 条经历**更差**。

        于是"退化量 = ``−mean(d)``"完全归因于**这条生长**，与"留出集随窗口滚动带来
        的分布漂移"无关——漂移会同时抬高两侧的误差，配对后相互抵消。容忍度仍取
        接受时刻记录的均值标准误（同一口径）。

        性能（T18/T19）：上一代的图按**快照摘要**缓存、上一代的前向按
        ``(快照摘要, 证据 id, 动作)`` 缓存——两者都不可变，复用得到的数值逐位相同，
        判定语义不变。生产每一条真实转移都会调用本方法，不缓存时实测 87 ms/次。
        """
        reference = tuple(evidence)
        if not reference:
            raise DNGrowthError("no evidence to compare")
        if generation.snapshot is None:
            # v3 只为回滚目标留完整图：重启 + 回退之后新目标没有随文件带来的图，
            # 配对退化预检因此**不可用**。这里显式抛错（`degraded()` 与
            # `rollback_after_degradation()` 都把它转成"没有退化证据"），绝不拿
            # 当前图或别的世代的图顶替——那会把"测不了"伪造成"没退化"。
            raise DNGrowthError(
                "paired degradation check unavailable: verified generation "
                f"{generation.generation} carries no pre-submit graph snapshot in "
                "this control state (checkpoint v3 retains one full snapshot for the "
                "rollback target only; see rollback_target_available)")
        cache_key = generation.snapshot.snapshot_hash
        previous = self._snapshot_graph(generation.snapshot)
        current_errors = self.errors(reference)
        previous_errors = self.errors_on_graph(previous, reference,
                                               cache_key=cache_key)
        improvements = [previous_errors[index] - current_errors[index]
                        for index in range(len(reference))]
        worse = sum(1 for value in improvements if value < 0.0)
        return (-_mean(improvements), generation.holdout_error_standard_error,
                worse / float(len(improvements)))

    def degraded(self, evidence: Sequence[DNTransitionEvidence]) -> bool:
        """**只读**预检：这条生长在给定证据上是否已经退化（不改状态）。

        生产主链每次转移都可以调它（代价 = 两批前向，且大多命中缓存），一旦为真
        就立刻请求一轮生长去执行回退——这样"退化"不必等到下一个生长周期才被发现。
        真正的回退动作仍然只发生在 `rollback_after_degradation()` 里。

        不可用即"没有退化证据"：检查点 v3 只为回滚目标留完整图，重启 + 回退之后
        新目标没有图（`rollback_target_available` 为 False）⇒ 预检**测不了**，
        这里如实返回 False（与"没有已验证世代"时同一条路径），绝不猜。
        """
        generation = self.last_verified
        if generation is None or len(evidence) < 2:
            return False
        try:
            degradation, tolerance, fraction = self._paired_degradation(
                generation, evidence)
        except DNGrowthError:
            return False
        return degradation > tolerance and fraction >= 2.0 / 3.0

    def _remembered(self, candidate: DNGrowthCandidate,
                    signature: tuple[int, float, float]) -> DNGrowthDecision:
        graph = self._subgraph.graph
        objective = self._objective
        return DNGrowthDecision(
            dimension=candidate.dimension, weight=candidate.weight,
            output_basis=candidate.output_basis,
            current_weight=candidate.current_weight,
            current_basis=candidate.current_basis,
            weight_delta=candidate.weight_delta,
            basis_delta=candidate.basis_delta, status="REJECTED",
            reason=("holdout-gate-rejected-remembered: this candidate was already "
                    f"rejected at evidence count {self._rejected.get(signature)} "
                    "and the evidence has not changed enough to retry"),
            systematic_residual=candidate.systematic_residual,
            support_dispersion=candidate.support_dispersion, holdout_size=0,
            holdout_error_before=None, holdout_error_after=None,
            holdout_improvement=None, holdout_standard_error=None,
            improved_fraction=None, changed=False, inert=False,
            graph_revision_before=graph.revision, graph_revision_after=graph.revision,
            nodes_before=len(graph.nodes), nodes_after=len(graph.nodes),
            edges_before=len(graph.edges), edges_after=len(graph.edges),
            replaced_edge_id=candidate.replaces_edge_id,
            # 隐藏通路候选也会走这条记忆路径：``basis_only`` 只存在于残差候选，
            # 用 ``getattr`` 取默认值，绝不因候选种类不同而崩。
            pathway=("basis-only" if getattr(candidate, "basis_only", False)
                      else ("hidden-readout"
                            if isinstance(candidate, DNHiddenPathwayCandidate)
                            else "residual-correction")),
            joint=getattr(candidate, "joint", False),
            readout_coordinates=tuple(getattr(candidate, "readout_coordinates", ())),
            matrix_condition=getattr(candidate, "matrix_condition", None),
            interaction_ratio=getattr(candidate, "interaction_ratio", None),
            # 记忆中的拒绝也必须带上口径：否则同一批判定里会出�?没有口径"的记录，
            # �?这条判定用的是哪套目�?恰恰是跨版本可比的前提。
            objective_version=objective.version,
            alive_dimension_count=objective.alive_count,
            alive_dimensions_digest=objective.mask_digest,
            # 同一批证据上的已知拒绝只是跳过重试，没有进入本轮判定：显式记
            # ``not_attempted``，绝不冒充一次新的候选评估。
            evaluation_stage=EVALUATION_STAGE_NOT_ATTEMPTED,
            evaluated=False,
            precondition_rejected=False,
            # §L：投影候选在"记忆中的拒绝"这条路径上也自报家门（未声明时为空 ⇒
            # 载荷逐位不变）。
            projection=bool(self._projection_decision_marker(candidate)),
            projection_bounds=self._projection_decision_marker(candidate).get(
                "projection_bounds"),
            # R2e：门控候选同样在"记忆中的拒绝"这条路径上自报家门（未声明时为空 ⇒
            # 载荷逐位不变）。
            gated=bool(self._gated_decision_marker(candidate)),
            gated_report=self._gated_decision_marker(candidate).get(
                "gated_report"))

    def candidate_action_consequence_coordinates(
        self, candidate: Any) -> tuple[int | None, int | None]:
        """返回候选携带的 ``(观察坐标, 动作参数坐标)``；缺一则对应项为 None。

        动作参数坐标的判据：``joint=True`` 且 ``readout_coordinates`` 里同时存在
        ``< input_dim``（观察）与 ``>= input_dim``（观察⊕动作码拼接向量的动作区）
        的坐标。**不引用任何动作名/参数名/环境规则**，只看坐标落在哪个区域。
        """
        width = int(self._subgraph.shape.input_dim)
        coordinates = tuple(int(value) for value in
                            getattr(candidate, "readout_coordinates", ()) or ())
        observation = next((value for value in coordinates if value < width), None)
        action = next((value for value in coordinates if value >= width), None)
        if not getattr(candidate, "joint", False):
            return observation, None
        return observation, action

    def _consequence_rejection(
        self, candidate: Any, reason: str, *,
        evidence_refs: Sequence[str], support: Sequence[str],
        counterexamples: Sequence[str], holdout_markers: Sequence[str],
        holdout_size: int, observation_coordinate: int | None = None,
        action_coordinate: int | None = None, joint: bool = False,
        pathway: str | None = None,
    ) -> DNGrowthDecision:
        """动作后果模式下的**显式结构前置拒绝**（不提交、不改图、不伪装通过）。

        ``pathway`` 默认按候选来源解析：隐藏通路候选保留 ``hidden-readout``，
        残差候选记 ``observation-only-rejected``——单坐标 hidden 拒绝**绝不能**被
        伪写成 observation-only（那会丢掉候选来源）。这条拒绝发生在提交前，记录显式
        标 ``evaluation_stage="precondition"`` / ``evaluated=False`` /
        ``precondition_rejected=True``：它是结构预筛，不是候选失败。
        """
        if pathway is None:
            pathway = ("hidden-readout"
                       if isinstance(candidate, DNHiddenPathwayCandidate)
                       else "observation-only-rejected")
        graph = self._subgraph.graph
        return self._decision(
            candidate, "REJECTED", reason,
            None, None, None, None, None, False, graph.revision,
            len(graph.nodes), len(graph.edges), evidence_refs, support,
            counterexamples, holdout_markers, holdout_size=holdout_size,
            pathway=pathway, joint=bool(joint),
            readout_coordinates=tuple(
                value for value in (observation_coordinate, action_coordinate)
                if value is not None),
            action_consequence={
                "mode": "parameter-consequence",
                "candidate_joint": bool(joint),
                "observation_coordinate": observation_coordinate,
                "action_coordinate": action_coordinate,
                "rejection_reason": reason,
                "forward_preview": None,
                "paired_metrics": None,
            },
            evaluation_stage=EVALUATION_STAGE_PRECONDITION,
            evaluated=False,
            precondition_rejected=True,
            # §L：结构前置拒绝也保留投影标记（未声明时为空 ⇒ 载荷逐位不变）。
            projection=bool(self._projection_decision_marker(candidate)),
            projection_bounds=self._projection_decision_marker(candidate).get(
                "projection_bounds"),
            # R2e：结构前置拒绝同样保留门控标记（未声明时为空 ⇒ 载荷逐位不变）。
            gated=bool(self._gated_decision_marker(candidate)),
            gated_report=self._gated_decision_marker(candidate).get(
                "gated_report"),
        )

    def rollback_after_degradation(
        self, evidence: Sequence[DNTransitionEvidence]
    ) -> DNGrowthDecision | None:
        """在给定证据上做**配对**退化判定，若退化就回退。

        ``evidence`` 就是**新经历**：在同一批新经历上同时测量"当前图"和"该世代提交
        前的图"，差值才归因于这条生长（见 `_paired_degradation`）。容忍度取接受时刻
        记录的留出误差均值标准误（同一口径）。
        """
        generation = self.last_verified
        if generation is None or len(evidence) < 2:
            return None
        try:
            degradation, tolerance, fraction = self._paired_degradation(
                generation, evidence)
            errors = self.errors(evidence)
        except DNGrowthError:
            return None
        if not (degradation > tolerance and fraction >= 2.0 / 3.0):
            return None
        mean_now = _mean(errors)
        graph = self._subgraph.graph
        before_revision = graph.revision
        before_nodes, before_edges = len(graph.nodes), len(graph.edges)
        # §H2/S3：回退是**一次图变异 + 控制态推进**，两者必须在同一个临界区里
        # 完成——否则（`preview-outside-lock` 下）检查点可能读到"图已回退、控制态
        # 还留着一代"的中间态，而窗口对账会把它当成一次恢复（正是那段注释里
        # "graph can never be ahead of a control"要挡住的事）。默认作用域下是空操作。
        with self._mutation_section():
            self._restore(generation.snapshot)
            self._verified.pop()
            self._generation = max(0, self._generation - 1)
            # 回退后进入冷静期：同一批经历不允许立刻把刚被否掉的结构再长回来。
            self._rollback_at = self._evidence_serial
        return DNGrowthDecision(
            dimension=generation.dimension, weight=generation.weight,
            output_basis=generation.output_basis, current_weight=0.0,
            current_basis=0.0, weight_delta=0.0, basis_delta=0.0,
            status="ROLLED_BACK",
            reason=("rollback-after-degradation: paired comparison on "
                    f"{len(errors)} transitions shows this growth made the DN "
                    f"worse by {degradation:.6f} > tolerance {tolerance:.6f}, and "
                    f"{fraction:.6f} >= 2/3 of those transitions got worse; "
                    f"restored verified generation {generation.generation} "
                    f"(revision {generation.graph_revision}, "
                    f"snapshot {generation.snapshot.snapshot_hash[:16]})"),
            systematic_residual=0.0, support_dispersion=0.0,
            holdout_size=len(errors),
            holdout_error_before=generation.holdout_mean_error,
            holdout_error_after=mean_now,
            holdout_improvement=-degradation,
            holdout_standard_error=tolerance, improved_fraction=fraction,
            changed=True, inert=False,
            graph_revision_before=before_revision,
            graph_revision_after=self._subgraph.graph.revision,
            nodes_before=before_nodes, nodes_after=len(self._subgraph.graph.nodes),
            edges_before=before_edges, edges_after=len(self._subgraph.graph.edges),
            created_edge_id=generation.edge_id,
            created_node_id=generation.node_id,
            replaced_edge_id=generation.replaced_edge_id,
            pathway=generation.pathway,
            objective_version=self._objective.version,
            alive_dimension_count=self._objective.alive_count,
            alive_dimensions_digest=self._objective.mask_digest)

    # -- 内部 ----------------------------------------------------------------
    def _input_nodes(self):
        """全部**活动**观察输入节点（按 `(layer, node_id)` 确定性排序）。

        存在的理由：生产的形状今天是 `input_channels = 1`，但"多观察入口"是 F4 的方向。
        一旦图里有多个 `dn-input` 节点，"这条通路在用哪个通道"就不再是不言自明的事，
        必须显式遍历（F4 落地的目标）或显式报错（今天的状态，见 `_single_node`）。
        """
        return sorted(
            (node for node in self._subgraph.graph.active_nodes
             if node.node_kind == DN_INPUT_KIND),
            key=lambda node: (node.layer, node.node_id))

    def _single_node(self, kind: str):
        """取**唯一**的同类活动节点；多于一个时**抛错**，绝不静默折叠成第一个。

        T44-A 的实测缺陷：把图改成 4 个 `dn-input` 节点后，`propose` 产出的 135 个候选
        **全部**指向同一个节点，另外 3 个 0 个候选——因为这里原来是
        ``return candidates[0]``。"静默取第一个"正是那种"看起来在生长、其实只动了一条
        通道"的缺陷形态：它会一路通过留出门与落盘，审计里什么都看不出来。

        因此这里改成失败闭合：同类节点多于 1 个时抛 `DNGrowthError`，并把全部 node_id
        列出来。多通道的正确做法是**显式遍历通道**（F4），而不是替调用方挑一个。
        这条改动对生产的单通道形状**逐位无影响**（候选数恒为 1）。
        """
        candidates = sorted(
            (node for node in self._subgraph.graph.active_nodes
             if node.node_kind == kind),
            key=lambda node: (node.layer, node.node_id))
        if not candidates:
            return None
        if len(candidates) > 1:
            ids = ", ".join(node.node_id for node in candidates)
            raise DNGrowthError(
                f"{len(candidates)} active {kind!r} nodes exist ({ids}); this pathway "
                "targets exactly one observation channel, and silently picking the "
                "first is the T44-A defect (candidates would all point at one "
                "channel while the others are never grown). Enumerate the channels "
                "explicitly instead of collapsing them here.")
        return candidates[0]

    def _output_nodes(self):
        """按 `multi_output.output_sort_key`（通道下标 → layer → node_id）排序。

        这个顺序必须与 `forward_multi` 构造预测向量时用的顺序**完全一致**，否则
        "第 j 维"在提议与判定两侧指向不同的节点，判定就成了假的。
        """
        return sorted(
            (node for node in self._subgraph.graph.active_nodes
             if node.node_kind == DN_OUTPUT_KIND),
            key=output_sort_key)

    def _activation(self, node_id: str, item: DNTransitionEvidence) -> float | None:
        """观察输入节点在该转移上的激活（与 `multi_output.forward_multi` 同式）。

        T46/F0：这里必须用**投影后的** DN 输入向量（`dn_forward_input`）与该节点的
        latent 做内积，才等于生产前向里那一次内积。此前直接拿原始观察值做内积，
        得到的激活恒为 1.0（原始全维均值约 6.07 被 clamp 到上界），
        而生产实际是 0.145 —— 这正是 ``Δw ≡ Δbasis`` 与 ``w = basis − 1`` 的来源。
        """
        node = self._subgraph.graph.node(node_id)
        if node is None:
            return None
        vector = dn_forward_input(
            item, self._subgraph.shape.input_dim,
            dimensions=self._observation_dimensions)
        pre = sum(vector[index] * float(node.latent_state[index])
                  for index in range(min(len(vector), len(node.latent_state))))
        if not math.isfinite(pre):
            return None
        return 0.0 if pre < 0.0 else (1.0 if pre > 1.0 else float(pre))

    def _direct_edge(self, target: str, observation_node_id: str):
        """**指定观察通道**到该输出节点的直连边（若有）。

        F4 之前这里自己去取"唯一的"观察节点（`_single_node`）——多通道图下那就成了
        静默折叠（T44-A）。现在"哪个通道"是**必填参数**，由调用方（`propose`）显式给出，
        因此"改的是哪条通道"在候选里可核对。

        它同时是"当前权重"的来源：改权重 = RETIRE 旧边 + CONNECT 新边。
        """
        edges = sorted(
            (edge for edge in self._subgraph.graph.active_edges
             if edge.target_node == target
             and edge.source_node == observation_node_id),
            key=lambda edge: edge.edge_id)
        return None if not edges else edges[0]

    # -- §H2/S2+S3：预览图与"图变异临界区" ------------------------------------
    def _preview_graph(self) -> DigitalNeuronGraph:
        """只读预览用的图实例。

        未声明 `preview_clone_policy` 时**逐位不变**：`from_snapshot(snapshot())`
        （每次重算内容摘要 + 重跑全量拓扑校验）。声明 `preview-clone-no-rehash-v1`
        时走 `DigitalNeuronGraph.preview_clone`：共享不可变对象、复用摘要、跳过
        重复校验；克隆只用于预览/排序，绝不落盘、绝不作为回滚目标。
        """
        graph = self._subgraph.graph
        if self._preview_clone_policy == PREVIEW_CLONE_POLICY:
            # 先让来源图把摘要算好/命中缓存，克隆再继承它——否则克隆的第一次
            # `snapshot()` 会自己重算一遍（那正是要省掉的那 0.158 s）。
            graph.enable_snapshot_digest_cache()
            graph.content_digest()
            return DigitalNeuronGraph.preview_clone(graph)
        return DigitalNeuronGraph.from_snapshot(graph.snapshot())

    @contextlib.contextmanager
    def _mutation_section(self) -> Any:
        """图变异的临界区（§H2/S3）。

        `whole-cycle`（默认）：什么都不做——调用方（后台生长线程）已经整轮持有
        同一把图锁，行为逐位不变。
        `preview-outside-lock`：只在这里取同一把图锁（可重入），于是预览/枚举/
        前向在锁外，**图变异与读取路径仍然互斥**。
        """
        lock = self._mutation_lock
        if self._growth_lock_scope == DEFAULT_GROWTH_LOCK_SCOPE or lock is None:
            yield
            return
        with lock:
            yield

    def _commit(self, candidate: DNGrowthCandidate, *, evidence_refs: Sequence[str],
                support: Sequence[str], counterexamples: Sequence[str],
                holdout_markers: Sequence[str]) -> dict[str, str | None]:
        """提交一次结构变异（原子；证据不足时由图的证据门抛错，本方法不吞错）。"""
        with self._mutation_section():
            if candidate.basis_only:
                created = self._subgraph.commit_output_basis_correction(
                    output_node=candidate.output_node_id,
                    output_basis=candidate.output_basis,
                    evidence_refs=tuple(evidence_refs), support=tuple(support),
                    counterexamples=tuple(counterexamples),
                    holdout_markers=tuple(holdout_markers))
            else:
                created = self._subgraph.commit_residual_correction(
                    observation_node=candidate.observation_node_id,
                    output_node=candidate.output_node_id, weight=candidate.weight,
                    output_basis=candidate.output_basis,
                    replaces_edge_id=candidate.replaces_edge_id,
                    evidence_refs=tuple(evidence_refs), support=tuple(support),
                    counterexamples=tuple(counterexamples),
                    holdout_markers=tuple(holdout_markers))
        # 结构变了：只让**被改写的这一维**的缓存失效（该修正只改一个输出节点）。
        self._invalidate_dimension(candidate.dimension)
        return created

    def _restore(self, snapshot: GraphSnapshot) -> None:
        """把图恢复到一个快照（真的替换图实例并原子落盘，不是只记录）。"""
        with self._mutation_section():
            restored = DigitalNeuronGraph.from_snapshot(snapshot)
            self._subgraph.adopt_graph(restored)
            self._subgraph.save()
        self._invalidate_predictions()


    def _rollback_failed_accept(self, snapshot: GraphSnapshot, generation: int,
                                exc: Exception) -> None:
        """回滚一次"控制态已推进、但判定没能落账"的接受。

        接受只有在 `_decision` 返回之后才成立。若它在 `_generation/_verified`
        推进与 `save()` 之后抛错，图、控制态与全部派生缓存必须一起回到提交前快照，
        否则会留下"结构已长、账上没有对应判定"的半成品（重启时会被当成真实前沿）。
        """
        del self._verified[-1:]
        self._generation = max(0, generation - 1)
        try:
            self._restore(snapshot)
        except Exception as restore_exc:  # noqa: BLE001 - 双重故障必须显式合并上报
            raise DNGrowthError(
                "growth-decision-failed and restore failed: "
                f"decision={type(exc).__name__}: {exc}; "
                f"restore={type(restore_exc).__name__}: {restore_exc}") from exc

    # -- 后台生长线程（生产用；不改变任何机制语义�?---------------------------
    #
    # 为什么需要它：一轮生长要在留出集上反复前�?+ 多次 commit_mutation，实。
    # 0.4�?.4 s。若在转移结算线程里同步做，观察线程会被饿到（实�?capture_hz
    # �?46 掉到 30、tier 降到 degraded_30hz）。因此把**生长**搬到独立线程。
    # 转移线程只做入队（常数代价）。机制本身没有变化：所有判定仍。
    # `grow()` 里同步完成，只是不在观察/结算线程上。
    def start_worker(self, *, graph_lock: Any | None = None,
                     cycle_runner: Callable[[], None] | None = None) -> None:
        """启动后台生长线程。

        - ``graph_lock``：与读取路径互斥的可重入锁（生产里由运行时提供）；
        - ``cycle_runner``：一轮生长的实现；缺省用"从证据窗口取真实引用再
          `grow()`"。运行时可以传自己的实现，以便把决定写进**既有**事件。
        """
        if self._worker is not None:
            return
        self._worker_lock = graph_lock
        if cycle_runner is not None:
            self._cycle_runner = cycle_runner
        self._worker = threading.Thread(
            target=self._worker_loop, name="xiaomeng-dn-growth", daemon=True)
        self._worker.start()

    def stop_worker(self, *, drain: bool = True, timeout: float = 60.0) -> None:
        """停止后台生长线程；``drain=True`` 时先跑完已入队的轮次。"""
        worker = self._worker
        if worker is None:
            return
        if drain:
            self.wait_for_growth(timeout=timeout)
        self._worker_stop.set()
        self._worker_wakeup.set()
        worker.join(timeout=timeout)
        self._worker = None
        self._worker_wakeup.clear()
        self._worker_stop.clear()

    def request_cycle(self) -> bool:
        """请求一轮生长（不阻塞）。返回是否已入队（无 worker 时返回 False）。"""
        if self._worker is None:
            return False
        self._worker_queue += 1
        self._worker_wakeup.set()
        return True

    def wait_for_growth(self, *, timeout: float = 60.0) -> bool:
        """等待已入队的生长轮次跑完（返回是否在超时前清空）。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._worker_state:
                if self._worker_queue == 0 and not self._worker_busy:
                    return True
            time.sleep(0.005)
        with self._worker_state:
            return self._worker_queue == 0 and not self._worker_busy

    @property
    def worker_running(self) -> bool:
        return self._worker is not None

    @property
    def worker_thread(self) -> threading.Thread | None:
        """The background growth thread (``None`` when no worker was started).

        Used by the runtime checkpoint path to avoid draining from inside the
        growth thread itself (which would wait on itself).
        """
        return self._worker

    @property
    def worker_errors(self) -> tuple[str, ...]:
        with self._worker_state:
            return tuple(self._worker_error_list)

    def _worker_loop(self) -> None:
        while True:
            self._worker_wakeup.wait()
            if self._worker_stop.is_set():
                return
            with self._worker_state:
                pending = self._worker_queue
                self._worker_queue = 0
                self._worker_busy = pending > 0
            if not pending:
                self._worker_wakeup.clear()
                continue
            try:
                if self._worker_lock is None:
                    self._cycle_runner()
                else:
                    with self._worker_lock:
                        self._cycle_runner()
            except Exception as exc:  # noqa: BLE001 - 生长失败绝不拖垮主体
                with self._worker_state:
                    self._worker_error_list.append(f"{type(exc).__name__}: {exc}")
            finally:
                with self._worker_state:
                    self._worker_busy = False
            # 让出 GIL：生长是�?Python 的密集计算，而观察线程必须在自己的节奏上
            # 完成采集/分析。这里显式让出一次，使观察线程不会被一整轮生长挡住。
            time.sleep(0)
            self._worker_wakeup.clear()

    def _default_cycle_runner(self) -> None:
        refs, counter = self._evidence_refs()
        self.grow(evidence_refs=refs, counterexamples=counter)

    def _evidence_refs(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """从证据窗口给出真实引用与反例组（供后台线程的默认轮次使用）。"""
        refs = tuple(f"episode:{item.evidence_ref}" for item in self._evidence)
        counter = tuple(f"verification_event:{item.evidence_ref}"
                        for item in self._evidence)
        return refs, counter

    def _new_candidate_capture(self, candidate, holdout):
        _, support, _ = self._split_window()
        context = {
            "candidate": candidate, "support": tuple(support), "holdout": holdout,
            "graph_before": self._subgraph.graph.snapshot(),
        }
        self._candidate_evidence_context = context
        return context

    def _measure_candidate_phase(self, context, phase):
        holdout_errors, holdout_rows = self._capture_candidate_errors(context["holdout"])
        support_errors, support_rows = self._capture_candidate_errors(context["support"])
        context[phase] = {"support": support_rows, "holdout": holdout_rows}
        context[phase + "_errors"] = {"support": support_errors, "holdout": holdout_errors}
        context["graph_" + phase] = self._subgraph.graph.snapshot()
        return holdout_errors

    def _capture_candidate_errors(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> tuple[tuple[float, ...], list[list[float]]]:
        rows: list[list[float]] = []
        if self._raw_prediction_sink is not None:
            raise DNGrowthError("nested candidate prediction capture")
        self._raw_prediction_sink = rows
        self._raw_prediction_sink_owner = threading.get_ident()
        try:
            errors = self.errors(evidence)
            if len(rows) != len(evidence):
                raise DNGrowthError("candidate measurement did not capture every forward")
            return errors, rows
        finally:
            self._raw_prediction_sink = None
            self._raw_prediction_sink_owner = None

    def _candidate_support_items(
        self, holdout: Sequence[DNTransitionEvidence],
    ) -> tuple[DNTransitionEvidence, ...]:
        holdout_ids = {item.evidence_ref for item in holdout}
        support = tuple(item for item in self._evidence
                        if item.evidence_ref not in holdout_ids)
        return support[-CANDIDATE_EVIDENCE_MAX_ROWS:]

    @staticmethod
    def _candidate_metric(
        values: Sequence[float] | None, *, measured: bool = True,
        reason: str | None = None,
    ) -> dict[str, Any]:
        if not measured or values is None:
            return {"status": "unavailable", "reason": reason or "not-measured"}
        numbers = [float(value) for value in values]
        return {
            "status": "measured",
            "count": len(numbers),
            "mean": (_mean(numbers) if numbers else None),
            "standard_error": (_standard_error(numbers) if numbers else None),
            "values": numbers[:CANDIDATE_EVIDENCE_MAX_ROWS],
        }

    def _prediction_rows(
        self, evidence: Sequence[DNTransitionEvidence],
    ) -> list[list[float]] | None:
        """Capture bounded real forward rows; abstention/exception is unavailable."""
        if len(evidence) > CANDIDATE_EVIDENCE_MAX_ROWS:
            return None
        rows: list[list[float]] = []
        try:
            for item in evidence:
                prediction = self._predict(item)
                if prediction is None \
                        or len(prediction) > self._evidence_width_bound:
                    return None
                values = [float(value) for value in prediction]
                if any(not math.isfinite(value) for value in values):
                    return None
                rows.append(values)
        except Exception:  # noqa: BLE001 - evidence must fail closed
            return None
        return rows

    @staticmethod
    def _candidate_action_parameters(
        support: Sequence[DNTransitionEvidence],
        holdout: Sequence[DNTransitionEvidence],
    ) -> dict[str, list[dict[str, Any]]]:
        def rows(items: Sequence[DNTransitionEvidence]) -> list[dict[str, Any]]:
            return [{
                "evidence_ref": item.evidence_ref,
                "action": item.action,
                "action_type": item.action_type or None,
                "parameters": dict(item.parameters),
            } for item in items[:CANDIDATE_EVIDENCE_MAX_ROWS]]
        return {"support": rows(support), "holdout": rows(holdout)}

    def _candidate_evidence(
        self, candidate: Any, *, graph_before: GraphSnapshot,
        graph_after: GraphSnapshot, support: Sequence[DNTransitionEvidence],
        holdout: Sequence[DNTransitionEvidence],
        prediction_before: Mapping[str, Any] | None,
        prediction_after: Mapping[str, Any] | None,
        support_metrics: Mapping[str, Any],
        holdout_metrics: Mapping[str, Any],
        paired_metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        def rows_or_empty(value: Mapping[str, Any] | None) -> dict[str, list[list[float]]]:
            if value is None:
                return {"support": [], "holdout": []}
            return {"support": list(value.get("support", [])),
                    "holdout": list(value.get("holdout", []))}
        before = rows_or_empty(prediction_before)
        after = rows_or_empty(prediction_after)
        support_width = len(before["support"][0]) if before["support"] else 0
        holdout_width = len(before["holdout"][0]) if before["holdout"] else 0
        payload = candidate.as_dict()
        evidence: dict[str, Any] = {
            "schema": CANDIDATE_EVIDENCE_SCHEMA,
            "candidate_id": (
                f"{payload.get('pathway', type(candidate).__name__)}:"
                f"{payload.get('dimension', 'unknown')}:"
                f"{_candidate_payload_digest(payload)[:24]}"),
            "strategy_version": CANDIDATE_EVIDENCE_STRATEGY_VERSION,
            "graph_before_hash": graph_before.snapshot_hash,
            "graph_after_hash": graph_after.snapshot_hash,
            "graph_revision_before": graph_before.revision,
            "graph_revision_after": graph_after.revision,
            "support_refs": [item.evidence_ref for item in support[:CANDIDATE_EVIDENCE_MAX_ROWS]],
            "holdout_refs": [item.evidence_ref for item in holdout[:CANDIDATE_EVIDENCE_MAX_ROWS]],
            "action_parameters": self._candidate_action_parameters(support, holdout),
            "prediction_before": before,
            "prediction_after": after,
            "prediction_shapes": {
                "before": {
                    "support": [len(before["support"]), support_width],
                    "holdout": [len(before["holdout"]), holdout_width],
                },
                "after": {
                    "support": [len(after["support"]),
                                len(after["support"][0]) if after["support"] else 0],
                    "holdout": [len(after["holdout"]),
                                 len(after["holdout"][0]) if after["holdout"] else 0],
                },
            },
            "prediction_hashes": {
                "before": _candidate_prediction_hash(before),
                "after": _candidate_prediction_hash(after),
            },
            "support_metrics": dict(support_metrics),
            "holdout_metrics": dict(holdout_metrics),
            "paired_metrics": dict(paired_metrics),
            "candidate_payload": payload,
        }
        evidence["candidate_digest"] = _candidate_payload_digest(evidence)
        return evidence

    def _unavailable_candidate_evidence(
        self, candidate: Any, *, reason: str,
        support_refs: Sequence[str], holdout_refs: Sequence[str],
        graph_before: GraphSnapshot | None = None,
    ) -> dict[str, Any]:
        graph = self._subgraph.graph.snapshot()
        before = graph if graph_before is None else graph_before
        unavailable = {"status": "unavailable", "reason": str(reason)}
        if max(len(support_refs), len(holdout_refs)) > CANDIDATE_EVIDENCE_MAX_ROWS:
            raise DNGrowthError("candidate evidence references exceed bound")
        evidence = self._candidate_evidence(
            candidate, graph_before=before, graph_after=graph,
            support=(), holdout=(), prediction_before=None,
            prediction_after=None, support_metrics=unavailable,
            holdout_metrics=unavailable, paired_metrics=unavailable)
        evidence["support_refs"] = list(support_refs)
        evidence["holdout_refs"] = list(holdout_refs)
        evidence["action_parameters"] = {
            **unavailable, "support": [], "holdout": []}
        evidence["candidate_digest"] = _candidate_payload_digest({
            key: value for key, value in evidence.items() if key != "candidate_digest"})
        return evidence

    def _decision(
        self, candidate: Any, status: str, reason: str,
        error_before: float | None, error_after: float | None,
        improvement: float | None, standard_error: float | None,
        fraction: float | None, changed: bool, revision_before: int,
        nodes_before: int, edges_before: int,
        evidence_refs: Sequence[str], support: Sequence[str],
        counterexamples: Sequence[str], holdout_markers: Sequence[str],
        *, holdout_size: int = 0, created_edge_id: str | None = None,
        created_node_id: str | None = None,
        pathway: str | None = None,
        readout_coordinate: int | None = None,
        readout_coordinate_kind: str | None = None,
        readout_node_id: str | None = None,
        bias_weight: float | None = None,
        retired_edge_ids: Sequence[str] = (),
        joint: bool = False,
        readout_coordinates: Sequence[int] = (),
        matrix_condition: float | None = None,
        interaction_ratio: float | None = None,
        projection: bool = False,
        projection_bounds: Mapping[str, Any] | None = None,
        gated: bool = False,
        gated_report: Mapping[str, Any] | None = None,
        same_input_prediction_changed: bool | None = None,
        same_input_prediction_max_delta: float | None = None,
        same_input_prediction_dim_delta: float | None = None,
        structural_health: dict[str, Any] | None = None,
        objective_version: str | None = None,
        gate_kind: str = "holdout-gate-v1",
        dimension_paired_gain: float | None = None,
        dimension_paired_se: float | None = None,
        min_effect_size: float | None = None,
        action_consequence: dict[str, Any] | None = None,
        evaluation_stage: str = EVALUATION_STAGE_EVALUATION,
        evaluated: bool = True,
        precondition_rejected: bool = False,
        candidate_evidence: dict[str, Any] | None = None,
    ) -> DNGrowthDecision:
        graph = self._subgraph.graph
        objective = self._objective
        context = self._candidate_evidence_context
        self._candidate_evidence_context = None
        if candidate_evidence is None and context is not None and context["candidate"] is candidate:
            if "before" in context and "after" in context:
                metrics = {}
                for split in ("support", "holdout"):
                    metrics[split] = {
                        "status": "measured",
                        "before": self._candidate_metric(context["before_errors"][split]),
                        "after": self._candidate_metric(context["after_errors"][split]),
                    }
                paired = (action_consequence or {}).get("paired_metrics")
                candidate_evidence = self._candidate_evidence(
                    candidate, graph_before=context["graph_before"],
                    graph_after=context["graph_after"], support=context["support"],
                    holdout=context["holdout"], prediction_before=context["before"],
                    prediction_after=context["after"], support_metrics=metrics["support"],
                    holdout_metrics=metrics["holdout"], paired_metrics=(
                        {"status": "measured", "values": paired} if paired is not None
                        else {"status": "unavailable", "reason": "paired gate not measured"}))
            else:
                candidate_evidence = self._unavailable_candidate_evidence(
                    candidate, reason=reason, graph_before=context["graph_before"],
                    support_refs=[item.evidence_ref for item in context["support"]],
                    holdout_refs=[item.evidence_ref for item in context["holdout"]])
            if not validate_candidate_evidence(
                    candidate_evidence, max_width=self._evidence_width_bound):
                raise DNGrowthError("candidate raw evidence failed validation")
        if self._candidate_evidence_writer is not None and candidate_evidence is not None:
            self._candidate_evidence_writer(candidate_evidence)
        resolved_pathway = pathway
        if resolved_pathway is None:
            resolved_pathway = ("basis-only" if getattr(candidate, "basis_only", False)
                                else "residual-correction")
        return DNGrowthDecision(
            dimension=candidate.dimension, weight=candidate.weight,
            output_basis=candidate.output_basis,
            current_weight=candidate.current_weight,
            current_basis=candidate.current_basis,
            weight_delta=candidate.weight_delta,
            basis_delta=candidate.basis_delta,
            status=status, reason=reason,
            systematic_residual=candidate.systematic_residual,
            support_dispersion=candidate.support_dispersion,
            holdout_size=holdout_size,
            holdout_error_before=error_before, holdout_error_after=error_after,
            holdout_improvement=improvement, holdout_standard_error=standard_error,
            improved_fraction=fraction, changed=changed, inert=not changed,
            graph_revision_before=revision_before,
            graph_revision_after=graph.revision, nodes_before=nodes_before,
            nodes_after=len(graph.nodes), edges_before=edges_before,
            edges_after=len(graph.edges), created_edge_id=created_edge_id,
            created_node_id=created_node_id,
            replaced_edge_id=candidate.replaces_edge_id,
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers), pathway=resolved_pathway,
            readout_coordinate=readout_coordinate,
            readout_coordinate_kind=readout_coordinate_kind,
            readout_node_id=readout_node_id, bias_weight=bias_weight,
            retired_edge_ids=tuple(retired_edge_ids),
            joint=joint, readout_coordinates=tuple(readout_coordinates),
            matrix_condition=matrix_condition, interaction_ratio=interaction_ratio,
            projection=bool(projection),
            projection_bounds=(None if projection_bounds is None
                               else dict(projection_bounds)),
            gated=bool(gated),
            gated_report=(None if gated_report is None
                          else dict(gated_report)),
            same_input_prediction_changed=same_input_prediction_changed,
            same_input_prediction_max_delta=same_input_prediction_max_delta,
            same_input_prediction_dim_delta=same_input_prediction_dim_delta,
            structural_health=structural_health,
            objective_version=objective_version or objective.version,
            alive_dimension_count=objective.alive_count,
            alive_dimensions_digest=objective.mask_digest,
            gate_kind=gate_kind,
            dimension_paired_gain=dimension_paired_gain,
            dimension_paired_se=dimension_paired_se,
            min_effect_size=min_effect_size,
            action_consequence=action_consequence,
            evaluation_stage=evaluation_stage,
            evaluated=evaluated,
            precondition_rejected=precondition_rejected,
            window_contract=self._active_window_contract,
            candidate_evidence=candidate_evidence)
