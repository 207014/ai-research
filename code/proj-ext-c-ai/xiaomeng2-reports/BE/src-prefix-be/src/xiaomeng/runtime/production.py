"""Single production runtime for continuous local training (environment-agnostic).

The runtime owns boot, recovery, continuous observation, prediction settlement,
durable evidence, structure growth and shutdown.  It knows **no** concrete
environment: a concrete environment is attached as a generic body declared by
an adapter (`xiaomeng.runtime.environment_registry`), described by a pure-data
descriptor (`xiaomeng.runtime.body_boundary.BodyDescriptor`), and reached only
through canonical records (`BodyTransition` / `TransitionEvidence`).

边界（T23 / G5）：

```text
具体环境 → 环境适配器 → 通用数字身体 → 主体核心 / DN → 通用学习与结构生长
                 ↑                                             │
                 └─────────────────────────────────────────────┘
```

主体核心允许知道：规范动作串 + 动作域、观察帧与由它导出的固定维数值向量
（含质量/作用域元数据）、转移的规范记录、**独立验证结果**、器官声明、身份
命名空间。主体核心不得知道：具体环境的方向枚举、规则、分数含义、碰撞语义、
固定动作解释。因此本文件**不导入任何具体环境模块**。
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import struct
import tempfile
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock, RLock, Thread, current_thread
from collections import deque
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence

import numpy as np


def persist_genesis_snapshot(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish fsynced bytes exclusively; refuse unsupported directory durability."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=True, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)
        tmp.unlink(missing_ok=True)
        from xiaomeng.core.p1_ledger_wal import fsync_directory
        if not fsync_directory(path):
            raise OSError("genesis published but directory durability unconfirmed")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
from xiaomeng.core.action_gate import (
    ActionGate,
    ActionSpec,
    AuthorizationResult,
    AuthorizationVerdict,
    PermissionLevel,
    RiskLevel,
)
from xiaomeng.core.environment_adapter import ActionIntent, TransitionEvidence
from xiaomeng.core.p1_ledger import (
    OutcomeFact,
    PredictionLifecycleLedger,
    PredictionView,
    SettlementView,
)
from xiaomeng.core.p1_ledger_wal import canonical_digest
from xiaomeng.core.target_identity import (
    UNDECLARED_REASON_SEGMENT_NEEDS_PARTITION,
    TargetIdentityResolution,
    is_canonical_declared_target_identity,
)
from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence
from xiaomeng.events.models import ArtifactRef, CanonicalEvent, Modality, OrganStatus
from xiaomeng.episodes.repository import (
    EpisodeAssembler,
    EpisodeChronologyError,
    EpisodeRepository,
    LearningEpisode,
    order_episodes,
)
from xiaomeng.learning.behavior_evidence import (
    ParameterPredictionEvidence,
    measure_behavior_evidence,
    not_measured_parameter_evidence,
)
from xiaomeng.learning.human_learning import HumanLearningAssessment
from xiaomeng.learning.transition_learner import VerifiedTransitionLearner
from xiaomeng.learning.adaptive_core import AdaptiveCore
from xiaomeng.learning.verified_binding import (
    PROBLEM_IDENTITY_FACT_KEY,
    VERIFIED_BINDING_SCHEMA,
    VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION,
    ObjectProductionDeclaration,
    problem_identity_for_statement,
)
from xiaomeng.learning.internal_value import DECLARED_INTERNAL_VALUE_MODES
from xiaomeng.runtime.body_facts import (
    RuntimeCycleFacts,
    body_anchored_facts_from_cycle,
)
from xiaomeng.learning.consequence_conditioning import (
    DECLARED_ABSTENTION_TOKENS,
    INTO_VOID_FACT_KEY as DECLARED_INTO_VOID_FACT_KEY,
    SITUATION_AGGREGATION_BY_TARGET_PENDING,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2,
    SITUATION_FACT_SOURCE_DISPATCH_DECLARATION,
    SITUATION_SOURCE_DECLARATION_UNAVAILABLE,
    mechanism_declaration,
    read_tie_break,
    require_declared_aggregation,
    require_declared_fact_source,
    situation_aggregation_declaration,
    situation_fact_source_declaration,
    situation_key_of,
)
from xiaomeng.learning.internal_language import InternalLanguageCore, LanguageObservation
from xiaomeng.learning.exploration_tiers import exploration_declaration
from xiaomeng.learning.goal_matching import (
    GOAL_DIRECTED_MATCHING_SCHEMA,
    goal_matching_declaration,
    goal_matching_mechanism_schema,
    goal_segment_instance,
)
from xiaomeng.memory.governance import GovernedMemoryStore
from xiaomeng.modalities.vision.observation_encoding import (
    DEFAULT_ANALYSIS_SIDE,
    OBSERVATION_DIMENSIONS,
    encode_visual_observation,
)
from xiaomeng.runtime.observation_encoding import (
    ObservationEncodingDeclaration,
    ObservationPayloadView,
    declaration_identity,
    declared_observation_dimensions,
    observation_world_payload,
    payload_view_from_frame,
    resolve_observation_encoder,
    validate_encoded_observation,
)
# The one accepted-set run order and restart-boundary derivation, shared with
# the acceptance authority (it imports the same function): the runtime must not
# state a second criterion beside the authority's.
from xiaomeng.runtime.verified_run_order import verified_run_order
from xiaomeng.neural.action_parameters import (
    ACTION_ENCODING_CONTENT_HASH,
    ACTION_ENCODING_DECLARED_SCHEMA,
    ACTION_ENCODING_MODES,
    ActionParameterError,
    ActionParameterSchema,
    declared_identity_coordinates,
)
from xiaomeng.neural.compute_subgraph import (
    SCHEMA_TAG as COMPUTE_SCOPE,
    OUTPUT_READOUT_MODES,
    READOUT_AFFINE,
    READOUT_CLAMPED_BASIS,
    ComputeSubgraph,
    SubgraphShape,
    compute_graph_path,
    forward_contract_path,
)
from xiaomeng.neural.dual_prediction import DN_INPUT_DIMENSIONS, dn_input_vector
from xiaomeng.neural.growth import (
    ACTION_CONSEQUENCE_COVERAGE_SCHEMA,
    GROWTH_EVALUATION_STAGE_SCHEMA,
    GROWTH_LEARNING_STATUS_SCHEMA,
    LEARNING_STATUS_FAILED_CLOSED,
    LEARNING_STATUS_NO_EVIDENCE,
    MAX_ATTEMPTS_PER_CYCLE,
    MAX_CANDIDATES_PER_CYCLE,
    MAX_EVIDENCE_WINDOW,
    ActionConsequencePolicy,
    ActionCoupledPriorityPolicy,
    AcceptanceEffectPolicy,
    CandidateFairnessPolicy,
    DNErrorDrivenGrowth,
    DNGrowthError,
    DNTransitionEvidence,
    DEFAULT_GROWTH_LOCK_SCOPE,
    GROWTH_LOCK_SCOPES,
    GatedReadoutPolicy,
    GatedAttemptPriorityPolicy,
    JointCandidateFairnessPolicy,
    JointReadoutPolicy,
    ProjectionPreviewPriorityPolicy,
    ProjectionReadoutPolicy,
    SupervisedDimensionCoveragePolicy,
    TaskFrameBindingPolicy,
    TeachingModulatorPolicy,
    TimelinePolicy,
    VerdictSupervisionPolicy,
    _evidence_digest,
    classify_growth_evaluation,
    classify_growth_learning_status,
    declared_object_token,
    object_block_canonical,
    task_frame_pairing_rates,
    TIMELINE_FACT_SCHEMA,
    OBJECT_IDENTITY_FACT_SCHEMA,
    OBJECT_TOKEN_SCHEMA,
    TEACHING_MODULATOR_GATE_OPEN,
    TEACHING_MODULATOR_MAPPING_RULES,
    ObjectIdentityPolicy,
    EligibilityTagPolicy,
    ELIGIBILITY_TAG_FACT_SCHEMA,
    CreditTargetPolicy,
)
from xiaomeng.neural.graph import PREVIEW_CLONE_POLICY
from xiaomeng.neural.growth_health import HealthPolicy
from xiaomeng.neural.growth_objective import OBJECTIVE_VERSION_INFO_GATE
from xiaomeng.learning.hypothesis_competition import (
    CANDIDATE_SCORING_SCHEMA,
    DN_DIMENSION_CONTRACT_VERSION,
    DN_HYPOTHESIS_ID,
    DNHypothesisBinding,
    MIN_RESIDUAL_SAMPLES,
    candidate_action_scoring,
    dimension_contract_report,
    holdout_window_size,
    influence_weights,
    member_residual_scale,
)
from xiaomeng.runtime.body_boundary import (
    BodyDescriptor,
    BodyTransition,
    VerificationOutcome,
    descriptor_target_identity,
    validate_environment_body,
)
from xiaomeng.runtime.configuration import (
    DesktopPolicy,
    ExplicitActionGrant,
    InvalidActionGrant,
    RuntimeConfig,
)
from xiaomeng.runtime.environment_registry import AdapterRegistration, resolve_environment
from xiaomeng.runtime.perception import (
    ActionLifecycleManagerView,
    ActionLifecycleView,
    ControllerDecisionView,
    FrameSampleView,
    MotionEstimateView,
    NeutralObserverStats,
    status_value,
)
from xiaomeng.runtime.recovery import RecoveryCoordinator
from xiaomeng.runtime.full_chain_audit import (
    FullChainAuditor,
    account_identity,
    discover_ledger_accounts,
)
from xiaomeng.runtime.visual_organ import PersistentVisualOrgan
from xiaomeng.runtime.subject_state import (
    REPLACE_SCHEMA as SUBJECT_REPLACE_SCHEMA,
    SubjectStateStore,
)
from xiaomeng.runtime.subject_cognition import SubjectCognition
from xiaomeng.runtime.phase_timing import (
    PHASE_TIMING_SCHEMA,
    LockPhaseProbe,
    PhaseTiming,
)
from xiaomeng.runtime.continuous_subject import (
    ContinuousSubjectRuntime,
    SubjectRuntimeSnapshot,
)
from xiaomeng.neural.drive import (
    CANDIDATE_TELEMETRY_DIMENSIONS as DRIVE_CANDIDATE_TELEMETRY_DIMENSIONS,
    DriveSelector, action_digest_of)
from xiaomeng.memory.archive import (
    default_receipt_archive_path as _default_receipt_archive_path,
)
from xiaomeng.runtime.subject_retention import (
    SubjectRetention,
    SubjectRetentionError,
    archive_failure,
    ensure_subject_retention,
    retention_failure_message,
)
from xiaomeng.runtime.core_bridge import (
    AdaptiveCoreTransitionBridge,
    dn_not_consulted_path,
)
from xiaomeng.runtime.core_defaults import generic_observation_hypotheses
from xiaomeng.runtime.subject_ledger_boundary import SubjectLedgerBoundary
from xiaomeng.runtime.organs import OrganKind, OrganRegistry
from xiaomeng.runtime.control_plane import ControlPlane
from xiaomeng.training.visual_policy import VisualTransitionPolicy
from xiaomeng.runtime.multimodal_coordinator import MultiModalCoordinator
from xiaomeng.modalities.audio.provider import AudioProvider


# 策略只返回"规范动作串（或环境原生动作对象）/ 置信度 / 理由"；把原生动作
# 对象规范成串由**适配器**完成（`body.canonical_action`），主体层不认识任何
# 环境枚举。
PolicyHook = Callable[
    [MotionEstimateView, tuple[MotionEstimateView, ...]],
    tuple[Any, float, str],
]
RecoveryHook = Callable[[tuple[str, ...]], None]


class LiveActionDenied(ValueError):
    """A live selector intent was refused authorization (not a program bug).

    Missing or exceeding the body's declared safety is a **normal refusal**: the
    subject must keep observing, must not dispatch, must not predict, and must
    not create an episode or learning credit.  This is a ``ValueError`` subclass
    so a direct caller still treats an unsafe intent as a value error, while the
    live cycle can tell a refusal apart from a structurally invalid intent.  A
    malformed intent stays a plain ``TypeError``/``ValueError`` (a schema-invalid
    program error) and is never silently turned into a normal denial.
    """

    def __init__(
        self,
        reason: str,
        detail: str,
        *,
        action_id: str = "",
        action_type: str = "",
        permission_state: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.reason = str(reason)
        self.detail = str(detail)
        self.action_id = str(action_id)
        self.action_type = str(action_type)
        self.permission_state = dict(permission_state or {})


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    """确定性线性插值分位数；空序列返回 None（绝不伪造 0）。"""
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _note_phase(owner: Any, name: str, seconds: float) -> float:
    """§C 只读分相计时：把一次相位耗时记进 `owner` 的累加器。

    `owner` 没有计时器时（只读视图、单元测试桩、别的宿主对象）静默跳过：
    **观测绝不允许改变被测对象的既有行为**，也绝不允许因为"没有计时器"而失败。
    """
    observer = getattr(owner, "_observe_phase", None)
    if observer is None:
        return 0.0
    try:
        return float(observer(name, seconds))
    except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
        return 0.0


def _note_cycle_phase(owner: Any, name: str, seconds: float) -> float:
    """§C 只读分相计时：同时记进全局累加器与**本周期**的分相记录。"""
    recorder = getattr(owner, "_cycle_phase", None)
    if recorder is None:
        return _note_phase(owner, name, seconds)
    try:
        return float(recorder(name, seconds))
    except Exception:  # noqa: BLE001
        return 0.0


def _note_cycle_phase_pair(owner: Any, name: str, seconds: float,
                           cpu_seconds: float) -> float:
    """§R 第 17 条只读并列账：一条样本同时记墙钟秒与 `process_time()` 差值。

    只在**真的量了两把钟**的地方调用；`owner` 没有并列记录器时退回既有的
    `_note_cycle_phase`（墙钟照记、CPU 样本不记），观测绝不改变行为、绝不抛。
    """
    recorder = getattr(owner, "_cycle_phase_pair", None)
    if recorder is None:
        return _note_cycle_phase(owner, name, seconds)
    try:
        return float(recorder(name, seconds, cpu_seconds))
    except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
        return _note_cycle_phase(owner, name, seconds)


@contextmanager
def _phase_span(owner: Any, name: str) -> Iterator[None]:
    """§R 只读 span：把一段代码的 `perf_counter` 差值记进该周期与全局累加器。

    **只读**：不参与任何选择/授权/派发/生长/门；`owner` 没有计时器时整段只是
    一个 `perf_counter` 差值（甚至更少）——观测绝不改变被观测的行为。
    """
    started = time.perf_counter()
    try:
        yield
    finally:
        _note_cycle_phase(owner, name, time.perf_counter() - started)


# ---------------------------------------------------------------------------
# §R 阶段 2：把闭环里的学习工作挪出闭环（**默认关闭**，一个数都不改）
# ---------------------------------------------------------------------------
# 声明载体：进程环境变量 `XIAOMENG_LIVE_LEARNING_OFFLOAD`。**为什么是环境变量
# 而不是一个新的 CLI 开关**：本工作项的落点被限制在
# `runtime/phase_timing.py` / `runtime/production.py` / `neural/drive.py` 三个文件里，
# `runtime/cli.py`（argparse 的选项表，`--live-checkpoint-cadence` 的 choices 就在
# 那里）不在落点内；因此这里用**显式、可读、可复算**的进程级声明，并且把它的取值
# 逐字写进运行摘要（`live_learning_offload` 一节），使"这次运行声明了什么"不需要
# 靠命令行历史去猜。未设置/未知取值 ⇒ `None` ⇒ **今天的每一行代码原样执行**
# （`_settle_live_checkpoint` 的第一条分支就是"没有声明时逐位走旧路径"）。
LIVE_LEARNING_OFFLOAD_ENV = "XIAOMENG_LIVE_LEARNING_OFFLOAD"
# 声明取值：把"每周期一次的检查点元数据构建/入队/等生长排空/等图锁"从闭环节奏里
# 拿掉，改成一个**有界的后台延迟检查点**；同时给后台生长一个**有界的预算**
# （每窗口限轮 + 限时，超出的请求**延后**而不是丢弃）。
LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT = "deferred-checkpoint-bounded-v1"
# §X（速度线第二阶段）：**同一个声明的第二个取值**——v1 的每一条行为逐条不变
# （延迟检查点 64、后台生长有界预算 4 轮/300 s），**只有治理记忆耐久同步的有界
# 节拍**从"每 16 个已结算转移一次"放长到"每 64 个已结算转移一次"。
# **为什么是扩展取值而不是新增一个同构声明**：同一个载体（一个进程级环境变量）、
# 同一节运行摘要、同一套"未设置 ⇒ 一行新代码都不执行 / 未知取值拒绝启动"的
# 失败闭合；第二个开关只会多一个"声明了 A 忘了 B"的静默失败面。取值名把整包
# 行为写全，单变量对比就是"v1 vs v2"这一个字符串。
LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT_V2 = "deferred-checkpoint-bounded-v2"
DECLARED_LIVE_LEARNING_OFFLOADS = (
    LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT,
    LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT_V2,
)
# 有界预算的**显式取值**（进摘要、进报告；一个都不是可调魔法数）。为什么是这些
# 数：① 延迟检查点每 **64** 个已结算转移最多构建一次（320 周期的一轮最多 5 次，
# 与 §O 设计里"每 320 周期 5 段"同量级）；② 后台生长**每 16 条新证据**（= 今天
# 的 `_dn_growth_period`，同一个数，不改）算一个窗口，每窗口最多 **4** 轮、
# **300.0** 秒（实测基线是每窗口 1 轮、单轮最长 140.2 s）。超出预算的请求**延后**
# 到下一个有额度的窗口，绝不静默丢弃（计数进 `deferred_requests`）。
LIVE_DEFERRED_CHECKPOINT_INTERVAL = 64
# 治理记忆的**耐久同步**（`store.synchronize_durable`：读整条耐久 WAL 并逐条重算
# 摘要）今天**每个周期**都被调用一次，实测 **1170.5 ms/周期**（占 `cycle.selector`
# 的 94.7% —— 见 `reports/R/latency-phase1.json`）。声明打开时把它改成**有界节拍**：
# 每 `LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL` 个已结算转移最多同步一次，其余周期用
# **上一次同步完成的**状态做决策（决策输入的新鲜度因此滞后 ≤ 16 个转移，这一条
# 如实写进摘要与报告；判据/权重/门一个数未改）。
#
# §X 的距离账（为什么是"放长节拍"而不是"挪进后台线程"）：§R 阶段 2b 的逐周期记录
# 里，闭环 P95 = 1279.4 ms 是**第 17 大的那个周期**，而 17 个最大的周期**全部**是
# 治理记忆同步周期（`offload.memory_sync` 在场，2.4–5.1 s/次）；把 19 个同步周期
# 从 319 个周期里剔掉，剩下的 300 个周期的 P50/P90/P95 = **142.8 / 181.0 / 257.5 ms**
# ⇒ **尾巴的形状就是"同步次数 > 5% 的周期"**。而**后台线程解不掉它**：
# `GovernedMemoryStore.synchronize_durable` 全程持有 store 自己的 `RLock`
# （`governance.py:2152/2167`），而闭环里每一周期的 `store.decide()` 取的是**同一把**
# 锁（`governance.py:2440`）⇒ 后台同步期间闭环的 decide 会**照样阻塞**同样长的时间；
# `memory/governance.py` 不在本工作项落点内，切片式同步不可实现。**有界节拍**因此
# 是这条约束下的正确形状：同步次数被显式声明（≤ ceil(已结算/间隔)+1），闭环只付
# 它自己那一份；决策输入新鲜度的上界 = 同一个数，逐字进摘要。
LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL = 16
LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL_V2 = 64
LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL_BY_DECLARATION = {
    LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT:
        LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL,
    LIVE_LEARNING_OFFLOAD_DEFERRED_CHECKPOINT_V2:
        LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL_V2,
}
LIVE_OFFLOAD_GROWTH_ROUNDS_PER_WINDOW = 4
LIVE_OFFLOAD_GROWTH_SECONDS_PER_WINDOW = 300.0


def _offload_growth_budget_allows(owner: Any) -> bool:
    """§R 阶段 2 的有界预算判据（在 `owner` 上查一次；没有这个判据的宿主恒 True）。

    与 `_note_phase` 同一条纪律：**没有声明（没有这个判据）的宿主一行新语义都不
    带上**——只读视图、单元测试桩、`run(steps)` 的窗口夹具因此逐位不变。判据自己
    抛异常时同样返回 True（一个坏掉的限流器绝不能静默停掉学习；异常情形由预算
    计数的**缺失**如实暴露，报告里逐条说明）。
    """
    checker = getattr(owner, "_offload_growth_budget_allows", None)
    if checker is None:
        return True
    try:
        return bool(checker())
    except Exception:  # noqa: BLE001 - 见 docstring：绝不因此停掉一轮学习
        return True


def live_learning_offload_declaration(
        environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """读一次进程级声明（默认关闭）。未知取值**失败闭合**（拒绝启动）。

    只读环境变量；没有声明时返回 `None`（调用方一行新代码都不执行）。
    """
    source = os.environ if environ is None else environ
    raw = source.get(LIVE_LEARNING_OFFLOAD_ENV)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip()
    if value not in DECLARED_LIVE_LEARNING_OFFLOADS:
        raise ValueError(
            f"{LIVE_LEARNING_OFFLOAD_ENV}={value!r} is not a declared "
            f"live-learning offload; the declared values are "
            f"{list(DECLARED_LIVE_LEARNING_OFFLOADS)} (a declaration that is "
            "silently ignored is refused instead)")
    return {
        "schema": "production-live-learning-offload-v1",
        "declaration": value,
        "source": LIVE_LEARNING_OFFLOAD_ENV,
        "deferred_checkpoint_interval_transitions": LIVE_DEFERRED_CHECKPOINT_INTERVAL,
        "memory_sync_interval_transitions":
            LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL_BY_DECLARATION[value],
        "background_growth_rounds_per_window": LIVE_OFFLOAD_GROWTH_ROUNDS_PER_WINDOW,
        "background_growth_seconds_per_window": LIVE_OFFLOAD_GROWTH_SECONDS_PER_WINDOW,
        "window_evidence": None,  # 由运行期填入（= 今天的 `_dn_growth_period`，未改）
        "changes_any_gate": False,
        "changes_any_weight": False,
        "changes_any_verdict": False,
        "task_credit": False,
        "scope": (
            "moves checkpoint metadata build / write submit / growth drain / graph "
            "lock wait out of the closed loop onto a bounded background deferral, "
            "and bounds background growth by declared rounds and seconds per window; "
            "no gate, criterion, weight or budget value is changed; the declared "
            "memory-sync cadence bounds how often governed-memory durability sync "
            "runs inside the closed loop (every "
            f"{LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL_BY_DECLARATION[value]} settled "
            "transitions at most)"),
    }


def _residual_stats(values: Sequence[float]) -> dict[str, Any]:
    """一组误差总量的统计口径：计数、均值、p50、p90、极值。"""
    items = [float(item) for item in values]
    if not items:
        return {"count": 0, "mean": None, "p50": None, "p90": None,
                "min": None, "max": None}
    return {
        "count": len(items),
        "mean": sum(items) / len(items),
        "p50": _quantile(items, 0.5),
        "p90": _quantile(items, 0.9),
        "min": min(items),
        "max": max(items),
    }


def _paired_delta_stats(dn_values: Sequence[float],
                        core_values: Sequence[float]) -> dict[str, Any]:
    """逐转移配对差值（DN - 加性表）的统计；两侧必须一一对应。"""
    if len(dn_values) != len(core_values):
        return {"paired_count": 0, "note": "paired series differ in length; not compared"}
    deltas = [float(dn) - float(core) for dn, core in zip(dn_values, core_values)]
    return {"paired_count": len(deltas), "dn_minus_core": _residual_stats(deltas)}


@dataclass(frozen=True)
class ProductionConfig:
    """Configuration for one durable production training account.

    环境相关的一切都是**不透明选项**：主体核心只知道"选哪个环境"和"把哪些
    选项原样转交给适配器"。`environment_config` 是适配器自己的配置对象（主体
    从不读取它的字段）；`adapter_options` 是适配器自己的关键字选项（主体从不
    检查它们的名字，未知选项由适配器自己的签名拒绝）。
    """

    data_root: Path
    seed: int = 0
    session_id: str = "production"
    generation: str = "bootstrap"
    # None 表示"由登记表决定"：恰好一个适配器时取它，零个或多个都失败闭合。
    environment_id: str | None = None
    environment_config: Any = None
    adapter_options: Mapping[str, Any] = field(default_factory=dict)
    headless: bool = False
    # 空串表示"用适配器声明的标题"；主体层不携带任何环境名。
    window_title: str = ""
    observer_hz: float = 120.0
    observer_buffer_size: int = 240
    shadow: bool = False
    # 统一 phase 学习门（生产 heldout 用）。False 时**唯一**的 SubjectCognition
    # 拒绝一切已学状态写入（precision/novelty/Drive EMA、证据池、schema/拓扑
    # 生长），观察、预测、独立验证与 P1 账本事实照常。默认 True = 修复前行为。
    learning_enabled: bool = True
    journal_limit: int = 512
    policy_path: Path | None = None
    audio_sources: tuple[str, ...] = ()
    audio_device_ids: tuple[str | None, ...] = ()
    audio_block_duration_s: float = 0.1
    # DN 输出读数模式（F1）。默认是修复前的 ``clamped-basis``，因此既有数据根与
    # 既有报告逐位不变。``affine`` 去掉输出端 clamp，是**新契约**：它必须落在新的
    # 数据根上（图旁边的前向契约记录会让旧根拒绝以新契约打开，见 compute_subgraph）。
    dn_output_readout: str = READOUT_CLAMPED_BASIS
    # DN 动作码编码合同（本轮）。默认是修复前的**内容哈希码**，因此既有数据根与
    # 既有报告逐位不变。``dn-action-parameter-encoding-v1`` 是本轮新增的**显式
    # 参数编码**合同：它必须配新数据根（图旁边的前向契约记录会让旧根拒绝以新合同
    # 打开），并且要求挂载 body 声明完整的参数 schema——声明不全时失败闭合，绝不
    # 退回内容哈希。
    dn_action_encoding: str = ACTION_ENCODING_CONTENT_HASH
    # DN 候选公平性策略（本轮）。默认 ``None`` = 修复前的调度（残差优先、隐藏通路
    # 仅在额度有余时才尝试），因此既有数据根/报告逐位不变。显式给出
    # ``CandidateFairnessPolicy`` 时，生产生长闭环**直接**以该策略构造（不依赖任何
    # 进程内全局上下文），策略会写进主体检查点并在重启时与其比对：未知/冲突一律
    # 失败闭合，绝不静默套用另一套调度。
    dn_candidate_fairness_policy: CandidateFairnessPolicy | None = None
    # DN 多坐标联合读出策略（本轮）。默认 ``None`` = 不提出联合候选，既有数据根/
    # 报告/行为逐位不变。显式给出 ``JointReadoutPolicy`` 时它**直接**进入生长闭环
    # （不读任何进程内全局上下文），并写进控制态/检查点；重启时逐字对账，冲突
    # 失败闭合。联合候选只在公平性策略真正为隐藏通路预留了接受槽的那一轮尝试，
    # 因此必须同时显式给出 ``dn_candidate_fairness_policy``。
    dn_joint_readout_policy: JointReadoutPolicy | None = None
    # DN 联合候选公平调度（本轮）。默认 ``None`` = 修复前的选择顺序（联合候选只有
    # 在统一排序键下胜出才被返回），既有数据根/报告/行为逐位不变。显式给出
    # ``JointCandidateFairnessPolicy`` 时，它**直接**进入生长闭环（不读任何进程内
    # 全局上下文），在**同一总预算**内按确定轮次给同等合法的联合候选有限尝试机会；
    # 它不抬高预算、不放宽任何门、不强制接受。策略写进控制态/检查点，重启逐字对账，
    # 冲突失败闭合。必须同时显式给出 ``dn_joint_readout_policy``。
    dn_joint_candidate_fairness_policy: JointCandidateFairnessPolicy | None = None
    # 显式用户动作授权（本轮接线）。默认 ``None`` = 接线前的行为：live 安全解析
    # 完全走原有路径（无 action_safety 声明的 mapping intent 仍按
    # ``authorization_incomplete`` 拒绝）。显式给出 ``ExplicitActionGrant`` 时它
    # 成为 live 派发**唯一**的授权来源，身体声明只作上限（动作域/参数 schema/
    # 已声明上限的交集）；P2/P3、不可逆、risk 高于 MEDIUM 与
    # ``allow_irreversible`` 一律不放行（本构建没有可信确认机制）。裸 mapping/
    # 字符串一律拒绝，绝不静默换一份授权。``ActionGate`` 仍是唯一授权点。
    action_grant: ExplicitActionGrant | None = None
    # DN 动作后果验收策略（2026-09-13）。默认 ``None`` = 该轴不参与，既有数据根/
    # 报告/行为逐位不变。显式给出 ``ActionConsequencePolicy`` 时，生长闭环在
    # **声明参数编码 + 显式 joint policy** 同时成立的情况下进入动作后果模式：
    # observation-only 残差候选被显式拒绝；只有携带"观察 + 完整参数动作坐标"的联合
    # 候选才进入新增的"动作条件配对差分门"。它不注入任何环境后果答案，也不放宽任何
    # 既有门；策略写进控制态/检查点，重启逐字对账，冲突失败闭合。
    dn_action_consequence_policy: ActionConsequencePolicy | None = None
    # 动作耦合读出优先（本轮）。默认 ``None`` = 修复前的隐藏候选排序，既有数据根/
    # 报告/行为逐位不变。显式给出 ``ActionCoupledPriorityPolicy`` 时，隐藏读出通路
    # 在**同一预览/接受预算内**把"证据表明动作码比任何观察坐标更好地解释了这一维
    # 后果"的候选排到前面（判据全部来自 support 的相关性，见 growth 模块的同名常量）；
    # 它不抬高预算、不放宽任何门、不强制接受。策略写进控制态/检查点，重启逐字对账，
    # 冲突失败闭合。
    dn_action_coupled_priority_policy: ActionCoupledPriorityPolicy | None = None
    # 有界可学投影读出（D1/R2）。默认 ``None`` = 不提出投影候选，既有数据根/报告/
    # 行为逐位不变。显式给出 ``ProjectionReadoutPolicy`` 时，隐藏读出通路的权重由
    # **全部输入坐标**上的有界（声明的 L2/L1 预算）最小二乘给出，而不是"一个坐标"
    # ——这是"两个观察坐标的函数"（哪怕 `0.5·x_j + 0.5·x_k`）在候选类里可表达的最低
    # 必要条件。它不新开预算、不放宽任何门（同一条真实同图对账、同一个留出门/逐维
    # 配对门/结构健康门、同一个原子提交）。策略写进控制态/检查点，重启逐字对账。
    dn_projection_readout_policy: ProjectionReadoutPolicy | None = None
    # M1+M3（R2）**门控分层读出**。默认 ``None`` = 关闭：不提出任何门控候选、
    # 一维仍只持有 1 条读出边，既有数据根/报告/行为逐位不变。显式给出
    # ``GatedReadoutPolicy`` 时，隐藏读出通路多一族候选：按**声明的上下文维**（一个
    # 已声明的观察坐标，例如语句框架的运算符槽位）分层，在每层自己的行上用既有的
    # "有界投影 + 正交最小二乘"机器拟合该层自己的目标，门控系数闭式。它走的是
    # **同一条**真实同图前向对账与**同一批门**（留出门 / 逐维配对门 / 结构健康门 /
    # 最小效应量），不新开预算、不放宽任何门。策略写进控制态/检查点，重启逐字对账，
    # 冲突失败闭合。
    dn_gated_readout_policy: GatedReadoutPolicy | None = None
    # §L **投影候选的预览/尝试优先级**。默认 ``None`` = 修复前的顺序（逐位不变）：
    # 投影族每轮构造 400+ 个候选而预览名额只有 4 个，且选择端的排序键前缀是"动作
    # 耦合优先" ⇒ 投影候选连"被试一次"都拿不到（真机 `data/g3-g2-L0c-1`：9 轮
    # constructed 4276 / preview-budget 4240 / kept 36 / **进生长事件 0**）。显式给出
    # ``ProjectionPreviewPriorityPolicy`` 时，把"读出坐标里含**声明的**答案/判定维"
    # （tier 0）或"同时读观察区与动作码区"（tier 1）的候选排到前面——**同一批候选、
    # 同一份预算、同一套门**，只改尝试顺序（顺序规则与确定性 tie-break 见策略类）。
    # 策略写进控制态/检查点，重启逐字对账，冲突失败闭合。
    dn_projection_preview_priority_policy: (
        ProjectionPreviewPriorityPolicy | None) = None
    # R2e **门控候选的尝试顺序**（与 §L 是**同一堵墙、同一份实现**）。默认 ``None`` =
    # 修复前的统一排序（逐位不变）。R2d 真机实测：门控族 9 轮 constructed 18 /
    # previewed 18 / kept 18，但 `entered_evaluation = 0` —— 候选造出来了、预览名额也
    # 拿满了（2/轮 = 声明值 `max_previews_per_cycle`，预览**不是**瓶颈），却在
    # `_select_hidden_candidates` 的统一排序里被其它族挤掉，而每轮隐藏尝试额度只有 1
    # （`MAX_HIDDEN_CANDIDATES_PER_CYCLE`）。显式给出 ``GatedAttemptPriorityPolicy`` 时
    # 门控族候选取声明的 tier（门控 0 / 其余 1）——**同一批候选、同一份预算、同一套门**，
    # 只改"谁先被试"（确定性 tie-break = 既有排序键）。不加预览名额、不改任何门/判据/
    # 权重。策略写进控制态/检查点，重启逐字对账，冲突失败闭合。
    dn_gated_attempt_priority_policy: (
        GatedAttemptPriorityPolicy | None) = None
    # 接受判据的**最小效应量**（D1/R3）。默认 ``None`` = 修复前的配对判据，历史
    # 记录逐位不变。显式给出 ``AcceptanceEffectPolicy`` 时在配对判据上**再叠加**
    # 一条声明式下限（``paired_gain >= min_effect_size``，单位 = 预测单位，观察值域
    # 是声明的单位区间）——它排除"比编码分辨率还小"的改善被记成一次结构生长，
    # 是**更严**的判据，并要求 ``paired_dimension_gate`` 已启用（生产常开）。声明写进
    # 控制态/检查点，重启逐字对账。
    dn_acceptance_effect_policy: AcceptanceEffectPolicy | None = None
    # §H2/S2：预览轻克隆策略。默认 ``None`` = 关闭（预览走 `snapshot()` +
    # `from_snapshot()`，逐位不变）。声明 ``preview-clone-no-rehash-v1`` 后，**只读
    # 预览**用的克隆复用来源图的内容摘要、跳过重复校验、继承已验证对象，并被标记为
    # 禁止落盘；判定输入/门/预算/事件 schema 一行不动。声明写进控制态/检查点。
    dn_preview_clone_policy: str | None = None
    # §H2/S3：图锁作用域。默认 ``whole-cycle`` = 修复前行为（后台生长线程整轮持
    # 图锁，逐位不变）。``preview-outside-lock`` 时外层不再整轮持有：生长模块只在
    # 每次**图变异事务**（提交 + 判定 + 回退 + 控制态推进 + 落盘）处取同一把图锁，
    # 提议/预览/前向在锁外；判定顺序、门、预算、证据窗口一行不改。声明写进控制态。
    dn_growth_lock_scope: str = DEFAULT_GROWTH_LOCK_SCOPE
    # K1（§K）**判定成为一等可学目标**。默认 ``None`` = 关闭：转移证据不带判定、
    # 目标维仍是"下一帧该维的观察值"，逐位不变。显式给出 ``VerdictSupervisionPolicy``
    # 时，这一条运行里（a）每条被采纳的转移证据带着环境**自己给出的**判定与它的配对
    # 键（情境 / 题内容身份），（b）生长在**声明的目标维**上把目标换成"这一次产出被
    # 判成什么"，走的还是同一条闭式残差通路与同一批门（留出门、逐维配对门、结构健康
    # 门、最小效应量）——不新增门、不放宽门、不改任何权重。策略写进控制态/检查点，
    # 重启逐字对账，冲突失败闭合。
    dn_verdict_supervision_policy: VerdictSupervisionPolicy | None = None

    # §Q **被监督的目标维必须真的被候选维选择包含**。默认 ``None`` = 关闭（扫描
    # 顺序 = ``range(width)``、排序键前缀为空元组 ⇒ 逐位不变）。显式给出时，**被监督
    # 的那些维**（就是上面那份判定监督声明的目标维——只有这一个来源）占候选维扫描的
    # **优先前缀**（门控族的逐维扫描、投影族的预览名额、统一隐藏候选排序键）。它只改
    # "哪些维先被试"：不加预览名额、不加候选/尝试预算、不改任何门/判据/权重/最小
    # 效应量；被排到前面的候选仍要自己通过全部门。策略写进控制态/检查点，重启逐字
    # 对账，冲突失败闭合。
    dn_supervised_dimension_coverage_policy: (
        SupervisedDimensionCoveragePolicy | None) = None

    # §V **任务目标（答案/判定）配到哪一帧**。默认 ``None`` = 关闭（输入帧 = 本条转移
    # 自己的 before 帧，证据构造逐位不变）。显式给出 ``settled-observation`` 时，每条
    # 证据的**输入帧**改成判定证据**自己绑定**的那一帧
    # （``judged_problem_binding.observation_frame``，即上一条转移的 after 帧）—— 那才是
    # 被判定那道题所在的帧。它不改任何门/判据/权重/上界，也不带任何算式/答案规则：
    # 输入帧身份与配对自检（语句匹配 / 答案一致）逐条落账，解析不出来的那一条**失败
    # 闭合**（不观察，绝不顶替一帧）。策略写进控制态/检查点，重启逐字对账。
    dn_task_frame_binding_policy: TaskFrameBindingPolicy | None = None

    # §AD：**时间线存储**（判定按位置存、按位置读）。默认 ``None`` = 关闭，逐位不变。
    # 声明后：①每条被接纳的转移在**既有**池条目里多一个可选声明块
    # （``timeline_facts``，schema ``dn-timeline-fact-v1``，**0 新 I/O**）；
    # ②两个**只读**回读 API 可用（"上一次的判定是什么" / "N 步之前发生了什么"，
    # N ≤ 已声明的 ``MAX_EVIDENCE_WINDOW``）；③**判定只走时间线**（判定监督的目标值
    # 由时间线按 ``time_index`` 读出，帧里的判定维降级为只读事实）。
    # 它不改任何门/判据/权重/预算/阈值，一个数都不改；失败闭合（读不出来就不进门控、
    # 不落账为"已对齐"）。策略写进控制态，重启逐字对账。
    dn_timeline_policy: TimelinePolicy | None = None

    # §AE：**对象身份 + 范围声明**（"看见过一个东西，才能记住它、并且区分它"）。
    # 默认 ``None`` = 关闭，逐位不变。声明后：①这一条转移的**决策帧**（§V 解析出的
    # 那一帧）按**已声明的内容块**（帧合同自己声明的维名 + 槽位下标）与**已声明的
    # 对象长度**（帧合同里的位置事实，由环境自己的验证器给出）算出一个**身份令牌**，
    # 逐字写进既有池条目 ``timeline_facts`` 的 ``object_token`` / ``object_block_size``
    # / ``object_extent``（**0 新 I/O**，搭同一条追加）；②三条判据（同一性 / 可分性 /
    # 不漂移）的**只读**在线落账。令牌是**帧自己已声明坐标的纯函数**（不依赖时间、
    # 帧序号、窗口偏移、历史），逐位比较、**不引入任何容差**；读不出可核事实时
    # **失败闭合**（令牌为 ``None`` + 稳定原因码，不补、不猜、不用邻近的帧顶替）。
    # 它不带任何数值旋钮：没有阈值、没有容差、没有上界、没有名额；不改任何门/判据/
    # 权重/预算。策略写进控制态，重启逐字对账，冲突失败闭合。
    dn_object_identity_policy: ObjectIdentityPolicy | None = None

    # §AF：**资格痕迹（tag）**（"做决定时哪些任务内容坐标在场"）。默认 ``None`` =
    # 关闭，逐位不变。声明后：①在**生长线程**里给每一轮的窗口算 tag
    # （``tag = Live(决策帧 vs 上一个决策帧) ∩ 声明任务内容维``，纯函数、逐位比较、
    # **零容差**）并落一份**有界**的只读逐轮账（尺寸直方图 / 来源码 / 失败闭合计数）；
    # ②（可选的第二段，``tag_columns_only``，默认 ``False``）把门控族的候选列筛成
    # "⊆ 该行集上 tag 的并集"，筛空 ⇒ **失败闭合**（``tag-support-too-small``）。
    # tag 是**派生物**：它不进证据池（池条目一个键都不新增）、不参与任何门/判据/权重/
    # 预算，也**不在决策路径上**（`cycle.*` 一个字不动）。没有帧对齐声明时"哪一帧是
    # 决策帧"没有已声明的答案 ⇒ 这条声明必然是空转的，失败闭合。
    dn_eligibility_tag_policy: EligibilityTagPolicy | None = None

    # §AG：**教学通道（E2）**（"这一次经历要不要落进结构"）。默认 ``None`` = 关闭，
    # 逐位不变。声明后：①环境验证器自己的三值判定按**已声明的映射**（闭集）变成一个
    # **二值门**（``gate ∈ {open, withhold}``，**没有符号、没有幅度**）；②写规则 =
    # "``c ∈ tag(t)`` ∧ ``gate(t) = open``"：拟合**行集**换成"完整案行 ∩ gate 开行"
    # （三处落点），**列集**由 E1 的 tag 限住；③行/列不足时按**既有**阈值失败闭合
    # （``min_support_items`` / ``MIN_GATED_LAYER_ITEMS`` / ``MAX_SUPPORT_ITEMS``，
    # **一个数不改**）。判定的**任何数值形式**都不进任何目标/设计矩阵/权重：它与
    # 判定监督**互斥**（同开 ⇒ 拒绝启动）。它不进证据池、不在决策路径上。
    dn_teaching_modulator_policy: TeachingModulatorPolicy | None = None

    # §AI：**信用目标（credit target）**（"写什么"）。默认 ``None`` = 关闭，逐位不变。
    # 声明后：**产出维**（自观察通道 `self_produced_symbol_identity`）上的目标是
    # "她自己那一次产出的**已声明取值**"（从她自己的观察帧读，**不注入任何外部量**），
    # 且**只在 E2 的 gate = open 的那一条上**成立；列仍由 E1 的 tag 限住。
    # 目标维排进**既有**的 §Q 优先前缀（只改"谁先被试"，不改任何门/判据/权重/预算）。
    # 它要求 E2 在场（门只有一个来源），并与判定监督互斥（同开 ⇒ 拒绝启动）。
    dn_credit_target_policy: CreditTargetPolicy | None = None

    # "已验证的一次暴露即绑定"（§D/D2）。默认 ``False`` = 旧路径逐位不变。打开后
    # Drive 多读一条**声明式、有界**的偏好项：``(题内容身份, 精确动作身份)`` 上一次
    # VERIFIED 即绑定（n = 1，没有统计门），同一对上一条 FAILED 即撤回；题身份由身体
    # 自己声明。它不替代既有统计生长、不改任何门。
    drive_verified_binding: bool = False

    # §AK：把上面那条绑定**从动作身份级提到对象身份级**、绑的是**产出**。默认
    # ``None`` = 关闭（那条打分槽逐位等于今天）。取值 = **已声明的观察维名**（她自己的
    # 自观察里那条"产出符号的声明身份值"所在的维，本通道 = `self_produced_symbol_identity`）。
    # 它**自己就是使能者**（与 `drive_verified_binding` 并列）：声明它 ⇒ 既有的
    # `binding["term"]` 槽存在，槽里放对象级事实（键 = E1b 的 `object_token`，
    # 值 = 她那次被验证的产出）。**不新增打分项、不改任何权重/门/判据/预算。**
    drive_object_production_binding: str | None = None
    # 内部价值通道（声明式，默认 ``None`` = 未声明 = 该打分槽不存在，逐位不变）：
    # 把**身体锚定、她无法伪造**的事实折成稳态偏差，再加一条**有界**打分项。
    # 不是门、不是目标；未声明时转发键集与选择轨迹逐字段不变。
    drive_internal_value: str | None = None

    # §AO：**逐候选耐久遥测**。默认 ``False`` = 关闭（事件与池条目逐字节不变）。
    # 打开后：每一个候选在**选择那一刻**已经算出的量（误差/分歧/分数/后果门事实/
    # 分歧可比带记录）与该候选自己的 DN 预测在**声明两维**（`drive.CANDIDATE_TELEMETRY_DIMENSIONS`）
    # 上的取值，逐条写进**既有**结算事件与**既有**证据池条目。它**只记录**：不改任何
    # 打分、门、权重、预算；上界 = 候选数 × 固定字段数。声明时两个维名必须都在**本条
    # 通道自己声明的观察维序**里（否则拒绝启动，绝不发一条注定写空值的声明）。
    drive_candidate_telemetry: bool = False

    def __post_init__(self) -> None:
        root = Path(self.data_root)
        if not str(root):
            raise ValueError("data_root cannot be empty")
        if type(self.learning_enabled) is not bool:
            raise ValueError("learning_enabled must be a bool")
        if not self.session_id.strip() or not self.generation.strip():
            raise ValueError("session_id and generation cannot be empty")
        if self.dn_candidate_fairness_policy is not None and not isinstance(
                self.dn_candidate_fairness_policy, CandidateFairnessPolicy):
            raise ValueError(
                "dn_candidate_fairness_policy must be a CandidateFairnessPolicy or "
                "None; a bare mapping/string would silently pick a different "
                "scheduler, which is not allowed")
        if self.dn_joint_readout_policy is not None and not isinstance(
                self.dn_joint_readout_policy, JointReadoutPolicy):
            raise ValueError(
                "dn_joint_readout_policy must be a JointReadoutPolicy or None; a "
                "bare mapping/string would silently pick a different candidate "
                "family, which is not allowed")
        if self.dn_verdict_supervision_policy is not None and not isinstance(
                self.dn_verdict_supervision_policy, VerdictSupervisionPolicy):
            raise ValueError(
                "dn_verdict_supervision_policy must be a VerdictSupervisionPolicy "
                "or None; a bare mapping/string would silently declare a "
                "different supervised target, which is not allowed")
        if self.dn_supervised_dimension_coverage_policy is not None and not isinstance(
                self.dn_supervised_dimension_coverage_policy,
                SupervisedDimensionCoveragePolicy):
            raise ValueError(
                "dn_supervised_dimension_coverage_policy must be a "
                "SupervisedDimensionCoveragePolicy or None; a bare mapping/string "
                "would silently declare a different dimension order, which is not "
                "allowed")
        if self.dn_task_frame_binding_policy is not None and not isinstance(
                self.dn_task_frame_binding_policy, TaskFrameBindingPolicy):
            raise ValueError(
                "dn_task_frame_binding_policy must be a TaskFrameBindingPolicy or "
                "None; a bare mapping/string would silently declare a different "
                "input frame, which is not allowed")
        if self.dn_timeline_policy is not None and not isinstance(
                self.dn_timeline_policy, TimelinePolicy):
            raise ValueError(
                "dn_timeline_policy must be a TimelinePolicy or None; a bare "
                "mapping/string would silently declare a different verdict "
                "readback, which is not allowed")
        # §AH：时间线**不再要求**判定监督（旧检查已删）。这条声明有三件事，只有第 3
        # 件（"判定只走时间线" = 替换判定监督的目标口径）需要监督；第 1 件（既有池
        # 条目的 `timeline_facts` 块 = 位置事实 + 判定 + 对象令牌的**耐久载体**）与
        # 第 2 件（两个只读回读 + 逐轮对齐自检）**无监督时照样执行** ⇒ 旧检查拒绝的是
        # 一条**非空转**的声明（过严的接线依赖）。§Z §2.5 又把 E1c 定为 E1/E1b 的硬
        # 前提，而 E2 与判定监督互斥 ⇒ 保留旧检查会让"E1c/E1b 与 E2 同时在场"永远
        # 不可能（§AG 实测到的结构矛盾）。没有放宽任何门/判据/权重/预算；未声明时
        # 逐位不变（本分支不执行时一个字节都不写）。
        if self.dn_object_identity_policy is not None and not isinstance(
                self.dn_object_identity_policy, ObjectIdentityPolicy):
            raise ValueError(
                "dn_object_identity_policy must be an ObjectIdentityPolicy or "
                "None; a bare mapping/string would silently declare a different "
                "identity, which is not allowed")
        if self.dn_object_identity_policy is not None \
                and self.dn_timeline_policy is None:
            # §AE：对象令牌的**逐轮落账**搭在池条目的 `timeline_facts` 块里（那是
            # "§AD 的 object_token 字段"，本工作项把它填上）；没有那份声明时令牌
            # 没有任何落账处 —— 一条被静默丢掉的声明是"看起来打开了、其实没打开"，
            # 因此失败闭合。
            raise ValueError(
                "dn_object_identity_policy requires dn_timeline_policy: the object "
                "token is booked inside the existing timeline fact block, and "
                "without that declaration there is no place for it to be recorded "
                "(a silently inert declaration is refused)")
        if self.dn_object_identity_policy is not None \
                and self.dn_task_frame_binding_policy is None:
            # §AE：身份必须挂在**决策帧**上（§Z §4.1(4)：与 §V 同一个解析）。没有
            # 帧对齐声明时"哪一帧是决策帧"没有已声明的答案 ⇒ 令牌无从谈起，失败闭合。
            raise ValueError(
                "dn_object_identity_policy requires dn_task_frame_binding_policy: "
                "the token is a function of the DECISION frame, and without the "
                "declared frame alignment there is no declared decision frame "
                "(a silently inert declaration is refused)")
        if self.dn_eligibility_tag_policy is not None and not isinstance(
                self.dn_eligibility_tag_policy, EligibilityTagPolicy):
            raise ValueError(
                "dn_eligibility_tag_policy must be an EligibilityTagPolicy or "
                "None; a bare mapping/string would silently declare a different "
                "tag, which is not allowed")
        if self.dn_eligibility_tag_policy is not None \
                and (self.dn_task_frame_binding_policy is None
                     or not self.dn_task_frame_binding_policy.settled_observation):
            # §AF：tag 的**两个决策帧**来自 §V 的 `settled-observation` 解析（这一条
            # 证据的输入帧 = 决策帧）。没有那条声明时"决策帧是谁"没有已声明的答案
            # ⇒ 这条声明必然是空转的（一行都算不出来），失败闭合，绝不静默丢掉它。
            raise ValueError(
                "dn_eligibility_tag_policy requires dn_task_frame_binding_policy "
                "with settled-observation: the tag compares the DECISION frame "
                "with the PREVIOUS decision frame, and without that declared "
                "alignment there is no declared decision frame (a silently inert "
                "declaration is refused)")
        if self.dn_teaching_modulator_policy is not None and not isinstance(
                self.dn_teaching_modulator_policy, TeachingModulatorPolicy):
            raise ValueError(
                "dn_teaching_modulator_policy must be a TeachingModulatorPolicy or "
                "None; a bare mapping/string would silently declare a different "
                "gate, which is not allowed")
        if self.dn_teaching_modulator_policy is not None \
                and self.dn_verdict_supervision_policy is not None:
            # §AG：同一份判定**不能既当门又当目标**（失败闭合，拒绝启动）。
            raise ValueError(
                "dn_teaching_modulator_policy cannot be combined with "
                "dn_verdict_supervision_policy: the same verdict would be both a "
                "GATE (E2) and a TARGET (K1); refusing to start")
        if self.dn_teaching_modulator_policy is not None \
                and self.dn_eligibility_tag_policy is None:
            # §AG：写规则 = "c ∈ tag(t) ∧ gate(t) = open"：没有 tag 声明时"在哪写"
            # 那一半没有已声明的答案 ⇒ 这条声明必然是空转的，失败闭合。
            raise ValueError(
                "dn_teaching_modulator_policy requires dn_eligibility_tag_policy: "
                "the declared write rule is 'c in tag(t) AND gate(t) = open', and "
                "without the declared tag there is no answer to 'where may this be "
                "written' (a silently inert declaration is refused)")
        if self.dn_supervised_dimension_coverage_policy is not None \
                and self.dn_verdict_supervision_policy is None:
            # §Q：被覆盖的维只有**一个来源**（同一份判定监督声明的目标维）⇒ 没有
            # 那份声明时本声明必然是空转的，失败闭合，绝不静默丢掉一份声明。
            raise ValueError(
                "dn_supervised_dimension_coverage_policy requires "
                "dn_verdict_supervision_policy: the covered dimensions are exactly "
                "the declared supervised target dimensions")
        if self.dn_credit_target_policy is not None and not isinstance(
                self.dn_credit_target_policy, CreditTargetPolicy):
            raise ValueError(
                "dn_credit_target_policy must be a CreditTargetPolicy or None; a bare "
                "mapping/string would silently declare a different target, which is "
                "not allowed")
        if self.dn_credit_target_policy is not None \
                and self.dn_teaching_modulator_policy is None:
            # §AI：门**只有一个来源**（E2）。没有 E2 时"什么时候记学分"没有已声明的
            # 答案 ⇒ 这条声明必然是空转/失控的，失败闭合（与 §L/§Q 同一条纪律）。
            raise ValueError(
                "dn_credit_target_policy requires dn_teaching_modulator_policy: the "
                "declared target is replaced only on gate = open, and the gate has "
                "exactly one declared source (E2); without it there is no answer to "
                "'when is this production credited' (a silently inert declaration is "
                "refused)")
        if self.dn_credit_target_policy is not None \
                and self.dn_verdict_supervision_policy is not None:
            # §AI：显式的语义冲突拒绝（虽然 E2 与判定监督本就互斥 ⇒ 三者不可能同时
            # 在场）：信用目标的门就是那份判定。
            raise ValueError(
                "dn_credit_target_policy cannot be combined with "
                "dn_verdict_supervision_policy: the credit target's gate is E2's gate, "
                "and the same verdict cannot be both a GATE (E2) and a TARGET (K1); "
                "refusing to start")
        if self.drive_object_production_binding is not None:
            # §AK：这条声明**替换**（不是并列）既有那条绑定打分槽的键与值，因此它
            # 必须与"槽存在"一起成立；只有 DIM 一个字符串，形状不对就失败闭合。
            if not isinstance(self.drive_object_production_binding, str) \
                    or not self.drive_object_production_binding.strip():
                raise ValueError(
                    "drive_object_production_binding must be a declared observation "
                    "dimension name (a non-empty string) or None")
            object.__setattr__(self, "drive_object_production_binding",
                               self.drive_object_production_binding.strip())
            if not self.drive_verified_binding:
                raise ValueError(
                    "drive_object_production_binding requires drive_verified_binding: "
                    "the declaration replaces the key and the value of the one "
                    "existing binding term, so the slot itself must exist "
                    "(a silently inert declaration is refused)")
            if self.dn_teaching_modulator_policy is None:
                # 写入门开（E2 的 gate 是**唯一**来源）：没有 E2 时"这一次经历要不要
                # 被写"没有已声明的答案 ⇒ 失败闭合（与 §AI 的信用目标同一条纪律）。
                raise ValueError(
                    "drive_object_production_binding requires "
                    "dn_teaching_modulator_policy: the binding is written only on "
                    "gate = open, and the gate has exactly one declared source (E2); "
                    "without it the declaration would be silently inert")
            if self.dn_object_identity_policy is None:
                # 键 = E1b 的**对象身份令牌**（唯一来源）。没有那份声明时池条目里
                # 连 `object_token` 都没有 ⇒ 键无从谈起，失败闭合。
                raise ValueError(
                    "drive_object_production_binding requires "
                    "dn_object_identity_policy: the key IS the declared object "
                    "identity token, and without that declaration no token is "
                    "recorded (a silently inert declaration is refused)")
        if self.drive_internal_value is not None:
            # 一条**声明**（闭集取值）：未知取值、空白一律失败闭合，绝不静默当缺省。
            mode = self.drive_internal_value
            if not isinstance(mode, str) or not mode.strip():
                raise ValueError(
                    "drive_internal_value must be one of the declared internal value "
                    f"modes ({', '.join(DECLARED_INTERNAL_VALUE_MODES)}) or None")
            mode = mode.strip()
            if mode not in DECLARED_INTERNAL_VALUE_MODES:
                raise ValueError(
                    f"unknown drive_internal_value {mode!r}; the declared modes are "
                    f"{DECLARED_INTERNAL_VALUE_MODES} (an unknown mode is refused "
                    "instead of being silently read as the default)")
            object.__setattr__(self, "drive_internal_value", mode)
        if type(self.drive_candidate_telemetry) is not bool:
            raise ValueError(
                "drive_candidate_telemetry must be a bool (it is a switch: the field "
                "set it writes is the declared closed set in the drive module, not a "
                "caller-supplied list)")
        if self.dn_joint_readout_policy is not None \
                and self.dn_candidate_fairness_policy is None:
            raise ValueError(
                "dn_joint_readout_policy requires dn_candidate_fairness_policy: "
                "joint candidates are only attempted in a reserved hidden slot, "
                "which only the candidate fairness policy can grant")
        if self.dn_joint_candidate_fairness_policy is not None and not isinstance(
                self.dn_joint_candidate_fairness_policy,
                JointCandidateFairnessPolicy):
            raise ValueError(
                "dn_joint_candidate_fairness_policy must be a "
                "JointCandidateFairnessPolicy or None; a bare mapping/string would "
                "silently pick a different scheduler, which is not allowed")
        if self.dn_joint_candidate_fairness_policy is not None \
                and self.dn_joint_readout_policy is None:
            raise ValueError(
                "dn_joint_candidate_fairness_policy requires dn_joint_readout_policy: "
                "there is no joint candidate family to schedule fairly without it")
        if self.dn_action_consequence_policy is not None \
                and not isinstance(self.dn_action_consequence_policy,
                                   ActionConsequencePolicy):
            raise ValueError(
                "dn_action_consequence_policy must be an ActionConsequencePolicy or "
                "None; a bare mapping/string would silently pick a different gate, "
                "which is not allowed")
        if self.dn_action_consequence_policy is not None:
            if self.dn_action_consequence_policy.require_joint_candidate \
                    and self.dn_joint_readout_policy is None:
                raise ValueError(
                    "dn_action_consequence_policy.require_joint_candidate requires "
                    "dn_joint_readout_policy: without a joint candidate family no "
                    "action-conditioned candidate can ever be proposed")
            if self.dn_action_consequence_policy.require_joint_candidate \
                    and self.dn_joint_candidate_fairness_policy is None:
                raise ValueError(
                    "dn_action_consequence_policy.require_joint_candidate requires "
                    "dn_joint_candidate_fairness_policy: joint candidates are only "
                    "attempted in the slot the joint fairness policy reserves, so "
                    "without it the mode could never evaluate one")
            if self.dn_action_consequence_policy.require_joint_candidate \
                    and self.dn_output_readout != READOUT_AFFINE:
                raise ValueError(
                    "dn_action_consequence_policy.require_joint_candidate requires "
                    "dn_output_readout='affine': the paired effect difference is "
                    "only defined without the output clamp")
            if self.dn_action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
                raise ValueError(
                    "dn_action_consequence_policy requires "
                    "dn_action_encoding=dn-action-parameter-encoding-v1: a bare "
                    "content-hash action token carries no parameter identity to "
                    "condition on")
        if self.dn_action_coupled_priority_policy is not None and not isinstance(
                self.dn_action_coupled_priority_policy, ActionCoupledPriorityPolicy):
            raise ValueError(
                "dn_action_coupled_priority_policy must be an "
                "ActionCoupledPriorityPolicy or None; a bare mapping/string would "
                "silently pick a different candidate order, which is not allowed")
        if self.dn_projection_readout_policy is not None and not isinstance(
                self.dn_projection_readout_policy, ProjectionReadoutPolicy):
            raise ValueError(
                "dn_projection_readout_policy must be a ProjectionReadoutPolicy or "
                "None; a bare mapping/string would silently pick different declared "
                "bounds, which is not allowed")
        if self.dn_gated_readout_policy is not None and not isinstance(
                self.dn_gated_readout_policy, GatedReadoutPolicy):
            raise ValueError(
                "dn_gated_readout_policy must be a GatedReadoutPolicy or None; a "
                "bare mapping/string would silently declare a different context "
                "dimension, which is not allowed")
        if self.dn_projection_preview_priority_policy is not None and not isinstance(
                self.dn_projection_preview_priority_policy,
                ProjectionPreviewPriorityPolicy):
            raise ValueError(
                "dn_projection_preview_priority_policy must be a "
                "ProjectionPreviewPriorityPolicy or None; a bare mapping/string "
                "would silently pick a different attempt order, which is not allowed")
        if (self.dn_projection_preview_priority_policy is not None
                and self.dn_projection_readout_policy is None):
            raise ValueError(
                "dn_projection_preview_priority_policy requires "
                "dn_projection_readout_policy: without the projection candidate "
                "family the declared priority would order nothing (a declaration "
                "that is silently inert is refused)")
        if self.dn_gated_attempt_priority_policy is not None and not isinstance(
                self.dn_gated_attempt_priority_policy,
                GatedAttemptPriorityPolicy):
            raise ValueError(
                "dn_gated_attempt_priority_policy must be a "
                "GatedAttemptPriorityPolicy or None; a bare mapping/string would "
                "silently pick a different attempt order, which is not allowed")
        if (self.dn_gated_attempt_priority_policy is not None
                and self.dn_gated_readout_policy is None):
            raise ValueError(
                "dn_gated_attempt_priority_policy requires dn_gated_readout_policy: "
                "without the gated candidate family the declared attempt order would "
                "order nothing (a declaration that is silently inert is refused)")
        if self.dn_acceptance_effect_policy is not None and not isinstance(
                self.dn_acceptance_effect_policy, AcceptanceEffectPolicy):
            raise ValueError(
                "dn_acceptance_effect_policy must be an AcceptanceEffectPolicy or "
                "None; a bare mapping/string would silently pick a different minimum "
                "effect size, which is not allowed")
        # §H2/S2+S3：两条声明的取值域在 RuntimeConfig 这一层就校验（未知值失败
        # 闭合，绝不静默退回另一种调度/克隆语义）。
        if self.dn_preview_clone_policy not in (None, PREVIEW_CLONE_POLICY):
            raise ValueError(
                "dn_preview_clone_policy must be None (off) or the declared contract "
                f"{PREVIEW_CLONE_POLICY!r}; got {self.dn_preview_clone_policy!r}")
        if self.dn_growth_lock_scope not in GROWTH_LOCK_SCOPES:
            raise ValueError(
                f"dn_growth_lock_scope must be one of {GROWTH_LOCK_SCOPES}; "
                f"got {self.dn_growth_lock_scope!r}")
        if self.action_grant is not None and not isinstance(
                self.action_grant, ExplicitActionGrant):
            raise ValueError(
                "action_grant must be an ExplicitActionGrant or None; a bare "
                "mapping/string would silently pick another authorization "
                "source, which is not allowed")
        if self.dn_output_readout not in OUTPUT_READOUT_MODES:
            raise ValueError(
                f"dn_output_readout must be one of {OUTPUT_READOUT_MODES}, "
                f"got {self.dn_output_readout!r}")
        if self.dn_action_encoding not in ACTION_ENCODING_MODES:
            raise ValueError(
                f"dn_action_encoding must be one of {ACTION_ENCODING_MODES}, "
                f"got {self.dn_action_encoding!r}")
        if self.environment_id is not None and (
                not isinstance(self.environment_id, str)
                or not self.environment_id.strip()):
            raise ValueError("environment_id must be a non-empty string or None")
        if not isinstance(self.adapter_options, Mapping):
            raise TypeError("adapter_options must be a mapping")
        if any(not isinstance(key, str) or not key.strip() for key in self.adapter_options):
            raise TypeError("adapter option keys must be non-empty strings")
        if self.observer_hz <= 0 or self.observer_buffer_size < 3:
            raise ValueError("observer settings must be positive")
        if self.journal_limit < 8:
            raise ValueError("journal_limit must be at least 8")
        if any(source not in {"microphone", "system_audio"} for source in self.audio_sources):
            raise ValueError("audio sources must be microphone or system_audio")
        if self.audio_device_ids and len(self.audio_device_ids) != len(self.audio_sources):
            raise ValueError("audio_device_ids must align with audio_sources")
        if self.audio_block_duration_s <= 0:
            raise ValueError("audio_block_duration_s must be positive")
        object.__setattr__(self, "data_root", root)
        object.__setattr__(self, "adapter_options", dict(self.adapter_options))


_LEDGER_READ_SKEW_MARKER = "retained journal must be complete from sequence 1"

# Frame artifacts are content-addressed and may be requested concurrently by
# the run loop and the transition worker (same pixels -> same path).  Bounded
# retry for the same-content persist: three attempts with a short backoff, then
# fail closed with the real OS error rather than dropping evidence.
_ARTIFACT_PERSIST_ATTEMPTS = 3
_ARTIFACT_PERSIST_RETRY_SECONDS = 0.005

# Versioned schema for the running-time DN growth window that rides the subject
# checkpoint: graph revision/hash + control_state + evidence frontier, captured
# together under the one graph lock.  A control carrying this schema is
# reconciled exactly on restore; a mismatch fails closed instead of silently
# resetting the scheduler to legacy defaults.
DN_GROWTH_WINDOW_SCHEMA = "dn-growth-window-v1"

# The honest terminal outcome for a dispatched action whose causal transition
# was never observed inside the effect window: there is no measured
# consequence, so this is neither success nor failure.
DN_ACTION_OUTCOME_UNKNOWN = "production-action-outcome-unknown-v1"

# The one event stream for the shared repair chain in production (2026-09-17
# mechanism finding: the chain existed only on the legacy lifecycle host).  Every
# stage conclusion (PROPOSED / waiting for evidence / QUARANTINED / VALIDATED /
# LEARNED, plus the stable decline reasons) is written into this **existing**
# event store; no report file and no second ledger is created.
PRODUCTION_LEARNING_LOOP_SOURCE = "production_learning_loop"
PRODUCTION_LEARNING_LOOP_SCHEMA = "production-learning-loop-v1"

# The production evidence basis of that chain, declared explicitly.  Production
# already treats independent-verification *status* as irrelevant for
# prediction-error experience (see ``_dn_evidence_admits_episode``): a real
# settled transition with an ALIGNED error field, a RESOLVED PREDICTION
# attribution and a complete ledger fact is real experience, whether or not the
# environment's consequence verdict was VERIFIED.  Capability credit and
# ``task_learning_verified`` keep their own gates (the admission resolver), and
# the five real evidence groups plus the hard-negative gate still decide
# promotion -- nothing is loosened here.
PRODUCTION_REPAIR_EVIDENCE_BASIS = "prediction-error-experience-status-independent"

# The one versioned learning-admission declaration written into the existing
# action and independent-verification event payloads of every settled episode.
# It binds the run boundary minted at boot, the run's learning gate and the real
# ``observation.changed`` flag, and carries a content hash over exactly those
# fields (no clock, pid, event id or counter).  The declaration is generated
# before the events are persisted, so the canonical event hash covers it; a
# frozen run still declares (``learning_enabled=False``) but can never admit.
ADMISSION_SCHEMA = "xiaomeng.learning-admission/v1"

# Stable refusal codes of the one admission criterion.  They are recorded
# verbatim (report / recovery accounting) and never rewritten into a different
# claim; a partial, conflicting or corrupt declaration is refused, never
# reclassified as legacy.
ADMISSION_CAUSAL_EVENT_UNAVAILABLE = "causal_event_unavailable"
ADMISSION_EPISODE_REBUILD_MISMATCH = "episode_rebuild_mismatch"
ADMISSION_PARTIAL_DECLARATION = "partial_declaration"
ADMISSION_CONFLICTING_DECLARATIONS = "conflicting_declarations"
ADMISSION_CORRUPT_DECLARATION = "corrupt_declaration"
ADMISSION_RUN_ID_NOT_IN_CHAIN = "run_id_not_in_verified_chain"
ADMISSION_HELDOUT_DECLARED = "heldout_declared"
ADMISSION_OBSERVATION_UNCHANGED = "observation_unchanged"

_ADMISSION_FIELDS = ("schema", "run_id", "learning_enabled", "observation_changed")
_ADMISSION_KEYS = frozenset((*_ADMISSION_FIELDS, "admission_hash"))


def _learning_gate_enabled(owner: Any) -> bool:
    """The unified learning gate read from its owning instance.

    Production always carries the shared cognition object, whose
    ``learning_enabled`` is the one phase gate.  A bare harness (unit-level
    window tests bind the DN methods to a controlled ``self``) has no cognition
    and keeps the historical ungated behaviour, mirroring the existing
    ``_error_feedback_enabled`` getattr fallback in the same methods.
    """
    cognition = getattr(owner, "cognition", None)
    if cognition is None:
        return True
    return bool(getattr(cognition, "learning_enabled", False))


def _declared_identity_coordinates_report(shape: Any) -> dict[str, Any]:
    """boot / 轨迹共用的那一份"声明的动作参数身份坐标"记录。

    **只在声明了坐标时返回这个键**（未声明时返回空 dict）：旧路径的描述符、boot
    记录、轨迹与事件因此一个字节都不多。记录本身是纯数据（动作类型 + 参数名 +
    块内偏移 + 名字/公式/值域/域外取值/缺失规则），来自声明布局，不在这里做第二套
    解读。模块级函数：失败闭合路径上的假 runtime 不需要为实现这一项补接口。
    """
    schema = getattr(shape, "action_schema", None)
    records = declared_identity_coordinates(
        schema if isinstance(schema, ActionParameterSchema) else None)
    if not records:
        return {}
    return {"declared_identity_coordinates": [dict(item) for item in records]}


def _observation_encodings_report(subgraph: Any) -> dict[str, Any]:
    """只读：子图对"本根各环境的观察编码身份与来源"的如实报告。

    直接读前向契约记录 + 本次运行的声明（`ComputeSubgraph.observation_
    encoding_report`）。报告失败绝不放行任何一条编造条目：读不出就如实标
    ``unavailable``，也绝不阻断 boot/运行摘要的其余部分（模块级函数：失败闭合
    路径上的假 runtime 不需要为实现这一项补接口）。
    """
    try:
        return dict(subgraph.observation_encoding_report())
    except Exception as exc:  # noqa: BLE001 - 报告失败只影响报告本身
        return {
            "status": "unavailable",
            "error": f"{type(exc).__name__}: {exc}",
            "diagnostic": (
                "the per-environment observation encoding report could not be "
                "read; no entry is fabricated"),
        }


@dataclass(frozen=True)
class EpisodeAdmission:
    """One episode's resolution under the single run-bound admission criterion.

    ``decision`` is ``admitted`` / ``refused`` / ``legacy``.  ``scope`` is
    ``run`` when the declaration binds the episode to the *current* run and
    ``recovery`` otherwise (a historical run's declaration, an undeclared
    episode, or evidence so damaged that no declaration could be read).
    ``experience`` is the growth-evidence eligibility: it is true for admitted
    and legacy episodes *and* for unchanged observations inside a training run
    (status/change-independent prediction-error experience), false for heldout
    and for every refused/corrupt/episode-unavailable case.  Both consumers
    (learner credit and DN growth evidence) read this one object, so the two
    sets cannot drift apart.
    """

    episode_id: str
    scope: str
    decision: str
    reason: str | None
    experience: bool

    @property
    def admitted(self) -> bool:
        return self.decision == "admitted"

    @property
    def legacy(self) -> bool:
        return self.decision == "legacy"


class EpisodeAdmissionResolver:
    """The one criterion deciding whether a persisted episode may be consumed.

    Every consumer (the report, constructor learner recovery, DN evidence
    recovery, and the live settle path) builds one resolver over the *same*
    inputs -- the verified run-lifecycle bindings, the run's learning gate and
    the episode's four canonical events -- so no consumer can drift from
    another.

    The criterion, in order:

    * the four canonical events must all be present, hash-valid and readable
      (otherwise ``causal_event_unavailable``);
    * :class:`EpisodeAssembler` must rebuild the *complete* persisted episode
      record from exactly those events (otherwise
      ``episode_rebuild_mismatch``);
    * neither declaration -> ``legacy``: pre-declaration history keeps its old
      credit and is marked legacy, never presented as new-training proof;
    * a *present* but non-mapping value (JSON null/string/list/boolean) ->
      ``corrupt_declaration`` on its own: the key's presence is an unreadable
      declaration claim, so it can never fall back to the legacy rule;
    * one declaration half absent -> ``partial_declaration``; two different
      halves -> ``conflicting_declarations``; a pair whose schema/types/hash do
      not strictly verify -> ``corrupt_declaration``.  None of these falls back
      to the legacy rule;
    * the declared ``run_id`` must hit the verified run-lifecycle chain with the
      episode's own session/environment (otherwise
      ``run_id_not_in_verified_chain``); the current run is validated exactly
      like a historical one -- its boot-verified boundary is part of the same
      chain, so there is no current-run bypass;
    * admitted only when the declaring run had its gate on and the observation
      actually changed; a heldout declaration is refused
      (``heldout_declared``) and can never admit.
    """

    def __init__(
        self, *,
        assembler: EpisodeAssembler,
        run_bindings: Mapping[str, tuple[str, str]],
        run_chain_verified: bool,
        current_run_id: str | None,
    ) -> None:
        self._assembler = assembler
        self._run_bindings = dict(run_bindings)
        self._run_chain_verified = bool(run_chain_verified)
        self._current_run_id = current_run_id

    def resolve(
        self,
        episode: LearningEpisode,
        events: Sequence[CanonicalEvent | None],
    ) -> EpisodeAdmission:
        """Resolve one persisted episode; never raises for damaged evidence."""
        if len(events) != 4:
            raise ValueError("an episode admission resolves exactly four events")
        before, action, after, verification = events
        action_present, action_value = self._declaration_half(action)
        verification_present, verification_value = self._declaration_half(verification)
        action_declaration = (dict(action_value)
                              if action_present and isinstance(action_value, Mapping)
                              else None)
        verification_declaration = (
            dict(verification_value)
            if verification_present and isinstance(verification_value, Mapping)
            else None)
        declared_run_id = None
        for declaration in (action_declaration, verification_declaration):
            if declaration is not None and isinstance(declaration.get("run_id"), str):
                declared_run_id = declaration["run_id"]
                break
        if any(event is None for event in events):
            return self._refused(episode, declared_run_id,
                                 ADMISSION_CAUSAL_EVENT_UNAVAILABLE)
        replayed = self._rebuild(episode, (before, action, after, verification))
        if replayed is None:
            return self._refused(episode, declared_run_id,
                                 ADMISSION_EPISODE_REBUILD_MISMATCH)
        # A *present* but unreadable value (JSON null/string/list/boolean) is a
        # declaration claim that cannot be verified: it is corrupt on its own and
        # can never fall back to the legacy no-declaration rule -- the key's
        # presence wins over the absence of its pair.
        if ((action_present and action_declaration is None)
                or (verification_present and verification_declaration is None)):
            return self._refused(episode, declared_run_id,
                                 ADMISSION_CORRUPT_DECLARATION)
        if not action_present and not verification_present:
            # Both keys absent: pre-declaration history.  It keeps its old
            # credit and is marked legacy; that is not an admission claim.
            return EpisodeAdmission(
                episode_id=episode.episode_id, scope="recovery",
                decision="legacy", reason=None, experience=True)
        if not action_present or not verification_present:
            return self._refused(episode, declared_run_id,
                                 ADMISSION_PARTIAL_DECLARATION)
        if action_declaration != verification_declaration:
            return self._refused(episode, declared_run_id,
                                 ADMISSION_CONFLICTING_DECLARATIONS)
        declaration = action_declaration
        if not self._declaration_valid(declaration):
            return self._refused(episode, declared_run_id,
                                 ADMISSION_CORRUPT_DECLARATION)
        declared_run_id = declaration["run_id"]
        scope = self._scope(declared_run_id)
        if not self._run_chain_verified:
            return EpisodeAdmission(
                episode_id=episode.episode_id, scope=scope, decision="refused",
                reason=ADMISSION_RUN_ID_NOT_IN_CHAIN, experience=False)
        binding = self._run_bindings.get(declared_run_id)
        if binding is None or binding != (replayed.session_id,
                                          replayed.environment_id):
            return EpisodeAdmission(
                episode_id=episode.episode_id, scope=scope, decision="refused",
                reason=ADMISSION_RUN_ID_NOT_IN_CHAIN, experience=False)
        if not declaration["learning_enabled"]:
            return EpisodeAdmission(
                episode_id=episode.episode_id, scope=scope, decision="refused",
                reason=ADMISSION_HELDOUT_DECLARED, experience=False)
        if not declaration["observation_changed"]:
            # No learner credit, but a training run's growth evidence is
            # deliberately change-independent prediction-error experience.
            return EpisodeAdmission(
                episode_id=episode.episode_id, scope=scope, decision="refused",
                reason=ADMISSION_OBSERVATION_UNCHANGED, experience=True)
        return EpisodeAdmission(
            episode_id=episode.episode_id, scope=scope, decision="admitted",
            reason=None, experience=True)

    # -- internals -----------------------------------------------------------
    def _scope(self, declared_run_id: Any) -> str:
        if (self._current_run_id is not None
                and isinstance(declared_run_id, str)
                and declared_run_id == self._current_run_id):
            return "run"
        return "recovery"

    def _refused(self, episode: LearningEpisode, declared_run_id: Any,
                 reason: str) -> EpisodeAdmission:
        return EpisodeAdmission(
            episode_id=episode.episode_id, scope=self._scope(declared_run_id),
            decision="refused", reason=reason, experience=False)

    def _rebuild(self, episode: LearningEpisode,
                 events: Sequence[CanonicalEvent]) -> LearningEpisode | None:
        before, action, after, verification = events
        try:
            replayed = self._assembler.assemble(
                before=before, action=action, after=after,
                verification=verification,
                prediction_id=episode.prediction_id,
                authorization_ref=episode.authorization_ref,
                execution_ref=episode.execution_ref,
                generation=episode.generation,
                error_attribution=episode.error_attribution,
                action_key=episode.action_key,
            )
        except Exception:  # noqa: BLE001 - damaged evidence is a refusal, not a crash
            return None
        # The assembler rebuilds every persisted field (identity, session,
        # environment, action key, status, references); a differing record is a
        # different claim and is never consumed as this episode.
        return replayed if replayed == episode else None

    @staticmethod
    def _declaration_half(event: CanonicalEvent | None) -> tuple[bool, Any]:
        """``(key_present, value)`` for one event's ``learning_admission``.

        The distinction is load-bearing: a *missing* key is pre-declaration
        history (legacy), while a present-but-unreadable value (JSON
        null/string/list/boolean) is a corrupt declaration claim.  Collapsing
        the two would silently hand historical credit to tampered evidence.
        """
        if event is None:
            return False, None
        payload = getattr(event, "payload", None)
        if not isinstance(payload, Mapping):
            return False, None
        if "learning_admission" not in payload:
            return False, None
        return True, payload["learning_admission"]

    @staticmethod
    def _declaration_valid(declaration: Mapping[str, Any]) -> bool:
        """True only for the exact declared schema, types and field-set hash."""
        if set(declaration) != _ADMISSION_KEYS:
            return False
        if declaration.get("schema") != ADMISSION_SCHEMA:
            return False
        if (not isinstance(declaration.get("run_id"), str)
                or not declaration["run_id"]):
            return False
        if type(declaration.get("learning_enabled")) is not bool:
            return False
        if type(declaration.get("observation_changed")) is not bool:
            return False
        fields = {name: declaration[name] for name in _ADMISSION_FIELDS}
        return declaration.get("admission_hash") == canonical_digest(fields)


def _is_ledger_read_skew(error: BaseException) -> bool:
    """True only for the ledger-head/WAL read-skew that a re-read can resolve.

    ``memory.consumer.synchronize_durable`` reads ``ledger.ledger_state`` and the
    durable WAL in two separate lock acquisitions.  A transition committed in
    between makes the two views disagree by exactly the appended records, and the
    consumer reports it as an incomplete journal.  The condition is transient and
    a re-read is exact; anything else must keep failing closed.
    """
    seen = 0
    current: BaseException | None = error
    while current is not None and seen < 8:
        if _LEDGER_READ_SKEW_MARKER in str(current):
            return True
        current = current.__cause__ or current.__context__
        seen += 1
    return False


@dataclass(frozen=True)
class PredictionIdentity:
    """Identity bound from one prediction issue to its settlement.

    ``action_type`` / ``action_parameters_hash`` record the exact subject intent
    the prediction was issued for, and ``authorization_hash`` is the ActionGate
    ``parameter_hash`` of the same ``ActionSpec``.  A pre-dispatch prediction and
    the authorization record of the dispatched action therefore carry the same
    binding, so settlement can assert "same action parameters" instead of
    inferring it from the adapter's native action name.
    """

    prediction_id: str
    trace_id: str
    action_id: str
    command_id: str
    operation_id: str
    action_type: str = ""
    action_parameters_hash: str = ""
    authorization_hash: str | None = None


@dataclass(frozen=True)
class ProductionRunResult:
    """Detached result of one finite production invocation."""

    status: str
    transitions: int
    episodes: int
    shadow_decisions: int
    # 观察统计：由挂载的通用观察器给出（未挂载时为中性零值，绝不伪造帧）。
    observer: Any
    pending_predictions: int
    episode_paths: tuple[str, ...]
    capture_timing: dict[str, object] = field(default_factory=dict)
    # DN 读取路径汇总（新增字段并带默认值：既有构造与既有断言逐位不变）。
    dn_read_path: dict[str, object] = field(default_factory=dict)
    # DN 误差驱动生长汇总（T14；同样带默认值）。
    dn_growth: dict[str, object] = field(default_factory=dict)
    # 假设竞争汇总（T16；同样带默认值）。
    hypothesis_competition: dict[str, object] = field(default_factory=dict)
    # 候选动作评分链汇总（T31/L1；同样带默认值：既有构造与既有断言逐位不变）。
    candidate_action_scoring: dict[str, object] = field(default_factory=dict)
    # DN 逐维命名契约标记（T33）：运行时实例上**实际使用**的维序摘要与结构检查
    # 结果。它使运行结果能自证"这一次是在哪一条契约下生成的"（同样带默认值）。
    dimension_contract: dict[str, object] = field(default_factory=dict)
    # 主体检查点的实际代价与节流（T18；同样带默认值）。
    subject_checkpoint: dict[str, object] = field(default_factory=dict)
    # 派生快照（learner / governed memory / P1 检查点）的实际代价与节流（T18）。
    derived_flush: dict[str, object] = field(default_factory=dict)
    # 启动成本单独列：设备校验 / 创世 / 首次状态加载（T27；同样带默认值）。
    boot_cost: dict[str, object] = field(default_factory=dict)
    # 派发被拒的真实原因汇总（按动作身份/类型与原因类别计数；F2）。
    dispatch_rejections: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "transitions": self.transitions,
            "episodes": self.episodes,
            "shadow_decisions": self.shadow_decisions,
            "observer": self.observer.to_dict(),
            "pending_predictions": self.pending_predictions,
            "episode_paths": list(self.episode_paths),
            "capture_timing": dict(self.capture_timing),
            "dn_read_path": dict(self.dn_read_path),
            "dn_growth": dict(self.dn_growth),
            "hypothesis_competition": dict(self.hypothesis_competition),
            "candidate_action_scoring": dict(self.candidate_action_scoring),
            "dimension_contract": dict(self.dimension_contract),
            "subject_checkpoint": dict(self.subject_checkpoint),
            "derived_flush": dict(self.derived_flush),
            "boot_cost": dict(self.boot_cost),
            "dispatch_rejections": dict(self.dispatch_rejections),
        }


# ---------------------------------------------------------------------------
# 动作后观察等待窗口的**推导常数**（声明事实 → 窗口；没有一个是"猜"出来的）
# ---------------------------------------------------------------------------
# 窗口必须至少覆盖"身体产生新的一帧所需的**声明**时间"×一个有界的倍数：
#
# * `EFFECT_WAIT_NEW_FRAME_MULTIPLE`（2 个声明的帧周期）作用于两个同义的声明：
#   身体描述符声明的 `motion_period_seconds`（身体自己的新帧/移动节奏）与观察器
#   器官自己声明的**活跃**观察节奏（`ObserverStats.target_hz`／`active_target_hz`，
#   即它当前真正打算以多快产出新帧；真机上采集降档后该声明就是降档后的节奏）。
#   真机证据（`data/live-pilot-13`）：描述符声明 120 Hz（8.33 ms）、配置声明
#   120 Hz，而观察器自己的声明是 CPU 存活档 1 Hz（recent_pipeline_hz≈1.05 Hz），
#   旧窗口却只有 config 推导出的 50 ms → 0.05 s 内拿不到新帧，绝大多数"动作后
#   观察"被判不可用、episode 被作废。
# * `EFFECT_WAIT_CONFIGURED_MULTIPLE`（6 个观察周期）是**既有**规则，按
#   `config.observer_hz`（本运行声明的观察目标）计算，保持不变（不放松、不缩水）。
#
# 上层还有一个**有界上限**（`EFFECT_WAIT_MAX_SECONDS`）：声明的节奏若慢到离谱
# （例如 0.2 Hz），窗口被夹到上限并如实标注 `clamped_by_ceiling=true`，绝不无限等待。
EFFECT_WAIT_NEW_FRAME_MULTIPLE = 2.0
EFFECT_WAIT_CONFIGURED_MULTIPLE = 6.0
EFFECT_WAIT_MAX_SECONDS = 2.0
# 连配置声明都读不到时的最后兜底（只可能出现在退化/测试替身上）：数值等于
# 历史默认配置（120 Hz）下既有推导给出的 50 ms，不是新拍的数。
EFFECT_WAIT_FALLBACK_SECONDS = 0.05


@dataclass(frozen=True)
class EffectWaitDeclaration:
    """动作后观察窗口的推导记录（数值可复算、来源诚实标注）。

    ``source`` 只取两种值：

    * ``"declared"``：窗口由**声明事实**推导出（描述符的移动周期 / 观察器自己
      声明的活跃节奏 / 配置的观察目标），且未被上限夹住；
    * ``"default"``：声明缺失或非法，使用既有默认（同样是可复算的配置事实），
      并在记录里如实标注（各声明项为 ``None``）。

    ``floor_seconds`` 是夹上限**之前**的推导下界：上限生效时它仍被完整记下，
    这样"窗口为什么是 2 s"可以一眼复算。
    """

    seconds: float
    source: str
    floor_seconds: float
    requested_seconds: float | None
    ceiling_seconds: float
    clamped_by_ceiling: bool
    motion_period_seconds: float | None
    observer_hz: float | None
    observer_hz_declared: bool
    configured_observer_hz: float | None

    def as_record(self) -> dict[str, Any]:
        return {
            "seconds": float(self.seconds),
            "source": str(self.source),
            "declared": self.source == "declared",
            "floor_seconds": float(self.floor_seconds),
            "requested_seconds": (None if self.requested_seconds is None
                                  else float(self.requested_seconds)),
            "ceiling_seconds": float(self.ceiling_seconds),
            "clamped_by_ceiling": bool(self.clamped_by_ceiling),
            "motion_period_seconds": (None if self.motion_period_seconds is None
                                      else float(self.motion_period_seconds)),
            "observer_hz": (None if self.observer_hz is None
                            else float(self.observer_hz)),
            "observer_hz_declared": bool(self.observer_hz_declared),
            "configured_observer_hz": (None if self.configured_observer_hz is None
                                      else float(self.configured_observer_hz)),
            "new_frame_multiple": float(EFFECT_WAIT_NEW_FRAME_MULTIPLE),
            "configured_multiple": float(EFFECT_WAIT_CONFIGURED_MULTIPLE),
        }


@dataclass(frozen=True)
class AfterFrameObservation:
    """动作后观察的诚实结果：只承载真实捕获，绝不复制动作前帧。

    ``frame`` 是等待窗口内真实捕获到的、严格晚于动作前帧的最新一帧；整个
    窗口内没有出现任何新帧时为 ``None``。``changed`` 表示该帧与动作前帧的
    画面变化比例是否达到 ``effect_changed_fraction``。

    只有 ``changed`` 为真时，``after_frame`` 才给出可用的"动作后果"证据。
    "没有新帧"与"有新帧但画面未变"都不是动作后果，调用方必须按
    INCONCLUSIVE 处理，并且不得让它进入学习证据。

    ``diagnosis`` 把三种不同的失败分开，避免混为一谈：

    - ``OBSERVER_STREAM_STALLED``：等待期内观察器官从未给出新 ``frame_id``
      （器官级问题，等再久也没有真实后果）；
    - ``OBSERVATION_TOO_EARLY``：观察窗口短于环境移动周期，等待被提前结束；
    - ``ENVIRONMENT_NO_EFFECT``：已等满移动周期、观察流确实在推进，但画面
      与动作前帧没有达到阈值的变化（环境级结论）。

    "不可用"（``frame is None``）只有一个诚实的含义：**按声明推导出的窗口已经
    等满**，且窗口内**从未出现任何**严格晚于动作前帧的新帧（``frames_seen == 0``）。
    只要拿到过新帧（哪怕画面没有变化），返回的就是那帧（``changed=False``、
    ``diagnosis=ENVIRONMENT_NO_EFFECT``），调用方必须走正常的"未变化"路径，
    不得把它当成"没有观察"。

    ``wait_ns`` 是本次实际使用的窗口（由声明推导，可能被上限夹住），
    ``frames_seen`` 是等待期间真实看到的、严格晚于动作前帧的**不同**新帧数：
    这两个数字加在一起，才能把"窗口太短"与"观察流真的没动"分开。

    **派发游标（因果下界的对象）**：``frames_seen`` 的判据是"晚于动作前帧"，
    而"动作前帧"是本运行时自己缓存的最后一帧——它可能比派发还新，也可能与派发
    毫无先后关系。真正的因果下界是**派发时刻观察流的游标**（身体已经交出的最新
    一帧的到达序号）。帧序可比的观察流上，候选帧必须**严格晚于派发游标**才算
    "动作后的证据"；只晚于动作前帧、却不晚于派发游标的帧不是后果（身体的夹逼
    也会拒绝它），把它当后果只会白作废一次 episode。``dispatch_cursor`` 是这次
    等待所用的游标标签（``None`` = 该观察流不携带可比序号，沿用既有判据），
    ``frames_advanced_before_cursor`` 是"只晚于动作前帧、不晚于派发游标"的
    不同帧数（诊断用：它们说明流确实在动，只是还没越过派发那一刻）。
    """

    frame: FramePacket | None
    changed: bool
    changed_fraction: float
    waited_ns: int
    reason: str
    diagnosis: str
    first_new_frame_after_ns: int | None = None
    wait_ns: int = 0
    frames_seen: int = 0
    dispatch_cursor: str | None = None
    frames_advanced_before_cursor: int = 0

    @property
    def new_frame_seen(self) -> bool:
        """等待期内是否真的看到过新帧（决定"不可用"是否诚实）。"""
        return self.frames_seen > 0

    @property
    def after_frame(self) -> FramePacket | None:
        """可用的动作后证据帧；未观察到真实变化时为 None。"""
        return self.frame if self.changed else None

    def strictly_after(self, before_frame: FramePacket) -> bool:
        """成功路径的不变量：真实新帧、且时间戳严格晚于动作前帧。"""
        return (
            self.frame is not None
            and self.frame.frame_id != before_frame.frame_id
            and self.frame.mono_ns > before_frame.mono_ns
        )


class ProductionWindow(Protocol):
    """通用身体契约（结构型）：只声明主体核心真正会调用的部分。

    具体环境的所有语义（方向枚举、规则、原生状态、验证规则）都在适配器一侧；
    这里的字段与方法名都是通用的。完整契约见
    `xiaomeng.runtime.body_boundary.EnvironmentBody`，并在挂载时用
    `validate_environment_body` 做失败闭合校验。
    """

    title: str
    action_lifecycle: ActionLifecycleManagerView

    @property
    def action_domain(self) -> tuple[str, ...]: ...

    def start(self) -> None: ...
    def capture(self) -> FramePacket: ...
    def close(self) -> None: ...
    def dispatch_intent(self, intent: ActionIntent, *, action_id: str) -> bool: ...
    def continue_episode(self) -> bool: ...
    def poll_transition(self, mono_ns: int) -> BodyTransition | None: ...
    def abandon_in_flight(self, reason: str) -> bool: ...
    def verify_transition(self, transition: BodyTransition, *,
                          before: FramePacket, after: FramePacket) -> TransitionEvidence: ...
    def canonical_action(self, action: Any) -> str | None: ...
    def reset_action_lifecycle(self) -> Any: ...
    def new_controller(self, policy: PolicyHook, *, shadow: bool) -> Any: ...


class _ProductionInputProvider:
    """Registry adapter for the environment body's actuator organ.

    The runtime sends an opaque input intent.  Any mapping from that intent to
    a native environment control is owned by the attached body; the accepted
    intent types are declared by the body's descriptor, not hardcoded here.

    T30：同一个执行器官也承载**续局意图**。描述符声明了
    `ContinuationCapability` 时，主体提出的续局意图（动作类型由描述符声明，
    主体层没有任何字面量）与输入意图走**同一个入口**（`dispatch_intent`）、
    同一个器官、同一个权限域——续局因此不再是一条旁路，而是一条普通动作。
    """

    def __init__(self, runtime: "ProductionRuntime") -> None:
        self.runtime = runtime

    def dispatch(self, *, action_id: str, action_type: str,
                 parameters: dict[str, Any], **_: Any) -> dict[str, Any]:
        descriptor = self.runtime.descriptor
        continuation = descriptor.continuation
        if continuation is not None and action_type == continuation.action_type:
            mode = str(parameters.get("mode", continuation.mode))
            if mode not in continuation.modes:
                return {"action_id": action_id, "dispatched": False,
                        "reason": f"undeclared continuation mode: {mode!r}"}
            intent = ActionIntent(
                action_type=continuation.action_type,
                parameters={"mode": mode},
                expected_effect=continuation.expected_effect_payload,
                target_id=continuation.target_id,
                reversible=continuation.reversible,
                permission_level=continuation.permission_level,
            )
            return self._deliver(action_id, intent, reason="continuation")
        if action_type not in descriptor.input_action_types:
            return {"action_id": action_id, "dispatched": False,
                    "reason": "unsupported production action type"}
        # Preserve the full intent: the subject's action_type and every declared
        # parameter cross the boundary unchanged.  The old behaviour collapsed
        # every action to a single ``key`` string, which destroyed
        # parameterized actions (mouse deltas, buttons, text).  An intent with
        # no parameters is *not* filled in with a fabricated key: the attached
        # body decides whether the (possibly empty) parameter set is legal and
        # rejects it otherwise.
        spec = descriptor.organ(descriptor.input_organ_id)
        schema = spec.parameter_schema if isinstance(spec.parameter_schema, Mapping) else {}
        declared = schema.get(action_type) if isinstance(schema, Mapping) else None
        _BOOKKEEPING = {"monotonic_ns", "action_lifecycle_id", "prediction_id",
                        "authorization_ref"}
        payload = {key: value for key, value in parameters.items()
                   if key not in _BOOKKEEPING}
        if isinstance(declared, Mapping) and declared:
            unknown = set(payload) - set(declared)
            if unknown:
                return {"action_id": action_id, "dispatched": False,
                        "reason": f"undeclared parameters for {action_type!r}: "
                                  f"{sorted(unknown)}"}
        # Only the declared parameters cross to the body.  The causal action id
        # is delivered separately through ``dispatch_intent(action_id=...)``;
        # injecting lifecycle/time bookkeeping into ``parameters`` made strict
        # bodies reject otherwise-valid intents.
        intent = ActionIntent(action_type=action_type, parameters=dict(payload))
        return self._deliver(action_id, intent, reason="input")


    def _deliver(self, action_id: str, intent: ActionIntent, *, reason: str) -> dict[str, Any]:
        if self.runtime.window is None:
            return {"action_id": action_id, "dispatched": False,
                    "reason": "production window unavailable"}
        dispatch_intent = getattr(self.runtime.window, "dispatch_intent", None)
        if not callable(dispatch_intent):
            return {"action_id": action_id, "dispatched": False,
                    "reason": "environment body has no intent dispatcher"}
        accepted = bool(dispatch_intent(intent, action_id=action_id))
        if accepted:
            return {"action_id": action_id, "dispatched": True,
                    "reason": f"{reason} accepted"}
        # The body's own refusal reason is the *real* fact a later diagnosis
        # needs (foreground mismatch / action already in flight / driver
        # unavailable).  A body that declares ``last_dispatch_reason`` has it
        # appended verbatim; a body without that property contributes nothing
        # fabricated.  The bool alone used to collapse every refusal into
        # "input rejected", which made the live run's 107 rejections
        # undiagnosable.
        body_reason = getattr(self.runtime.window, "last_dispatch_reason", None)
        if isinstance(body_reason, str) and body_reason.strip() \
                and body_reason.strip() not in str(reason):
            return {"action_id": action_id, "dispatched": False,
                    "reason": f"{reason} rejected: {body_reason.strip()}",
                    "body_reason": body_reason.strip()}
        return {"action_id": action_id, "dispatched": False,
                "reason": f"{reason} rejected"}

    def close(self) -> None:
        return

    def release_all(self) -> tuple[str, ...]:
        """Forward a registry revoke/detach to the body's safe release path."""
        window = self.runtime.window
        if window is None:
            return ()
        release = getattr(window, "release_all", None)
        if callable(release):
            try:
                result = release()
                return () if result is None else tuple(str(item) for item in result)
            except Exception as exc:  # noqa: BLE001 - release must keep going
                return (f"body.release_all {type(exc).__name__}: {exc}",)
        emergency = getattr(window, "emergency_stop", None)
        if callable(emergency):
            try:
                emergency("organ_revoked")
            except Exception as exc:  # noqa: BLE001
                return (f"body.emergency_stop {type(exc).__name__}: {exc}",)
        return ()


class _ProductionVisionProvider:
    """Registry-owned view of the window capture source."""

    def __init__(self, window: ProductionWindow) -> None:
        self.window = window

    def capture(self) -> FramePacket:
        return self.window.capture()

    def close(self) -> None:
        return



class EventStore:
    """Append-only canonical event and frame-artifact store.

    The permission scope written on every event is supplied by the caller (the
    attached body's descriptor), so the subject layer carries no environment
    identity of its own.
    """

    def __init__(self, root: Path, *, permission_scope: str = "production") -> None:
        if not isinstance(permission_scope, str) or not permission_scope.strip():
            raise ValueError("permission_scope must be a non-empty string")
        self.permission_scope = permission_scope
        self.root = Path(root)
        self.event_root = self.root / "events"
        self.artifact_root = self.root / "artifacts" / "frames"
        self.event_root.mkdir(parents=True, exist_ok=True)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        # Serializes run-lifecycle appends made through this one instance.
        # There is no cross-instance/process writer lock: two stores appending
        # to the same root can still fork the chain, which read-time
        # verification refuses instead of repairing (see the boundary notes).
        self._lifecycle_lock = RLock()
        # Serializes frame-artifact persistence made through this one instance.
        # A frame artifact is content-addressed (its path is the digest of the
        # exact pixel buffer), so two threads of the same runtime -- the run
        # loop archiving the latest sample and the transition worker persisting
        # the before/after evidence of that same frame -- routinely ask for the
        # *same* path. Concurrent `os.replace` onto one destination fails on
        # Windows with WinError 5 (access denied; measured: 4 threads persisting
        # one identical frame -> 2 failures on the first attempt), and an
        # artifact write failure is fail-closed: it aborts the transition and
        # the whole run. Serializing check/write/replace/read per instance makes
        # the intra-process interleaving impossible without weakening anything:
        # every caller still gets an ArtifactRef whose digest is recomputed from
        # the real bytes on disk (or from the exact bytes written).
        self._artifact_lock = Lock()

    # -- run lifecycle facts (facts only: no training or learning admission) --
    #
    # Run start/end facts are appended into this same canonical event store.
    # Cross-run order is carried only by explicit predecessor event_id +
    # content_hash links; wall/monotonic timestamps are recorded but never
    # used for ordering.  A boundary admits no training, changes no prediction
    # state, and a declared ``teardown["clean"]`` boolean stays caller
    # evidence rather than learning.
    RUN_LIFECYCLE_SCHEMA = "xiaomeng.run-lifecycle/v1"
    # Reserved producer labels for boundary facts.  A boundary is recognized
    # only when its reserved source, the lifecycle schema and the payload kind
    # all agree; a reserved source carrying a stripped or foreign schema (or
    # the reverse) is refused, never skipped as an unknown legacy event.
    RUN_START_SOURCE = "production_run_start"
    RUN_END_SOURCE = "production_run_end"
    _RUN_START_KIND = "start"
    _RUN_END_KIND = "end"
    _RUN_KIND_BY_SOURCE = {RUN_START_SOURCE: "start", RUN_END_SOURCE: "end"}

    # Process identity is per-interpreter evidence only: pid plus an opaque id
    # minted once per live interpreter and the first-use clock readings.  Equal
    # values mean the same live process instance; they never prove a clean
    # restart and are never consumed as learning.
    _process_identity_lock = Lock()
    _process_identity_facts: dict[str, Any] | None = None

    @dataclass(frozen=True)
    class RunLifecycleBoundary:
        """One verified run boundary pair, ordered only by explicit hash links."""

        run_id: str
        start_event_id: str
        start_content_hash: str
        end_event_id: str | None
        end_content_hash: str | None
        end_clean: bool | None
        history_boundary: str
        predecessor_run_id: str | None
        predecessor_start_event_id: str | None
        predecessor_start_content_hash: str | None
        predecessor_end_event_id: str | None
        predecessor_end_content_hash: str | None
        same_process_instance_as_predecessor: bool | None
        state: str
        interrupted_declared_by_event_id: str | None
        start_event: CanonicalEvent
        end_event: CanonicalEvent | None

    @classmethod
    def _process_identity_evidence(cls) -> dict[str, Any]:
        """Return per-interpreter identity facts (evidence, never a claim)."""
        with cls._process_identity_lock:
            if cls._process_identity_facts is None:
                cls._process_identity_facts = {
                    "pid": os.getpid(),
                    "process_instance_id": uuid.uuid4().hex,
                    "first_use_wall_ns": time.time_ns(),
                    "first_use_monotonic_ns": time.monotonic_ns(),
                }
            return dict(cls._process_identity_facts)

    @staticmethod
    def _same_process_instance(previous: CanonicalEvent,
                               current: Mapping[str, Any]) -> bool:
        process = previous.payload.get("process")
        if not isinstance(process, Mapping):
            return False
        return (process.get("process_instance_id") == current.get("process_instance_id")
                and process.get("pid") == current.get("pid"))

    @staticmethod
    def _declared_teardown_facts(teardown: Any, *, where: str) -> dict[str, Any]:
        """Require explicit teardown facts; a bare bool is not an end record."""
        if not isinstance(teardown, Mapping):
            raise TypeError(f"run lifecycle: teardown facts must be a mapping ({where})")
        facts = dict(teardown)
        if type(facts.get("clean")) is not bool:
            raise ValueError(
                f"run lifecycle: teardown facts require a boolean 'clean' ({where})")
        reason = facts.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"run lifecycle: teardown facts require a non-empty 'reason' string ({where})")
        return facts

    @staticmethod
    def _persist_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != encoded:
                raise RuntimeError(f"event identity collision: {path.name}")
            return
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def persist(self, event: CanonicalEvent) -> Path:
        path = self.event_root / f"{event.event_id}.json"
        payload = event.to_dict()
        payload["content_hash"] = event.content_hash
        self._persist_json(path, payload)
        return path

    def verify_all(self) -> tuple[CanonicalEvent, ...]:
        """Reload event files and verify hashes and referenced artifacts."""
        events: list[CanonicalEvent] = []
        # Audio evidence uses a content-addressed ``audio-event-*`` identity;
        # verify every canonical event file rather than assuming a visual
        # event prefix.
        for path in sorted(self.event_root.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            artifact_data = data.get("artifact")
            artifact = ArtifactRef.from_dict(artifact_data) if artifact_data else None
            event = CanonicalEvent(
                event_id=data["event_id"], session_id=data["session_id"], environment_id=data["environment_id"],
                modality=data["modality"], source=data["source"], monotonic_ns=data["monotonic_ns"],
                wall_time_ns=data["wall_time_ns"], health=data["health"], artifact=artifact,
                payload=data.get("payload", {}), generation=data.get("generation", "bootstrap"),
                permission_scope=data.get("permission_scope", "local"),
            )
            if data.get("content_hash") != event.content_hash:
                raise RuntimeError(f"event content hash mismatch: {path.name}")
            if artifact and not Path(artifact.path).exists():
                raise RuntimeError(f"event artifact missing: {artifact.path}")
            events.append(event)
        return tuple(events)

    def persist_frame(self, frame: FramePacket) -> ArtifactRef:
        pixels = np.ascontiguousarray(frame.pixels)
        identity = hashlib.sha256()
        identity.update(json.dumps({"dtype": pixels.dtype.str, "shape": pixels.shape},
                                   sort_keys=True).encode("utf-8"))
        identity.update(memoryview(pixels).cast("B"))
        # Capture counters can restart; content and array layout own artifact identity.
        path = self.artifact_root / f"frame-{identity.hexdigest()}.npy"
        # The artifact path is a content digest, so callers that hold the same
        # pixels (the run loop archiving the latest sample and the transition
        # worker persisting that same frame as before/after evidence) target one
        # path.  The instance lock removes that intra-process race; the bounded
        # retry below additionally absorbs interference from outside the process
        # (an indexer or scanner briefly holding a handle).  Both paths always
        # end in a digest recomputed from the real bytes -- no fabricated
        # evidence, and a persistent failure is still raised, never swallowed.
        with self._artifact_lock:
            failure: BaseException | None = None
            for attempt in range(_ARTIFACT_PERSIST_ATTEMPTS):
                if path.exists():
                    try:
                        return ArtifactRef.from_file(path, "application/x-numpy")
                    except OSError as exc:
                        # Another writer is replacing this same-content artifact
                        # right now; read again instead of reporting a failure.
                        failure = exc
                else:
                    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
                    digest = hashlib.sha256()
                    size_bytes = 0
                    try:
                        with temporary.open("wb") as stream:
                            # Hash the exact serialized artifact while it is written.
                            # Reading every native-resolution frame back immediately
                            # after writing doubled disk and memory-bandwidth pressure
                            # on the capture path without adding evidence.
                            class _DigestingWriter:
                                def write(self, payload: bytes) -> int:
                                    nonlocal size_bytes
                                    written = stream.write(payload)
                                    if written is None:
                                        written = len(payload)
                                    if written != len(payload):
                                        raise OSError("short frame-artifact write")
                                    digest.update(payload)
                                    size_bytes += written
                                    return written

                                def flush(self) -> None:
                                    stream.flush()

                                def __getattr__(self, name: str) -> Any:
                                    return getattr(stream, name)

                            np.save(_DigestingWriter(), np.asarray(frame.pixels), allow_pickle=False)
                            stream.flush()
                        os.replace(temporary, path)
                    except OSError as exc:
                        # A concurrent same-content writer may have won the
                        # replace; the next attempt verifies the destination
                        # bytes and returns the digest computed from them.
                        failure = exc
                    else:
                        return ArtifactRef(
                            str(path.resolve()), digest.hexdigest(),
                            "application/x-numpy", size_bytes,
                        )
                    finally:
                        try:
                            if temporary.exists():
                                temporary.unlink()
                        except OSError:
                            # Cleanup failure must never mask the persistence
                            # result; the dotted temp name is inert.
                            pass
                if attempt + 1 < _ARTIFACT_PERSIST_ATTEMPTS:
                    time.sleep(_ARTIFACT_PERSIST_RETRY_SECONDS * (attempt + 1))
            assert failure is not None
            raise failure

    def persist_frame_event(
        self,
        *,
        frame: FramePacket,
        session_id: str,
        environment_id: str,
        generation: str,
        source: str,
        monotonic_ns: int | None = None,
    ) -> CanonicalEvent:
        artifact = self.persist_frame(frame)
        event = CanonicalEvent(
            event_id=f"event-{uuid.uuid4().hex}",
            session_id=session_id,
            environment_id=environment_id,
            modality=Modality.VISION,
            source=source,
            monotonic_ns=frame.mono_ns if monotonic_ns is None else monotonic_ns,
            wall_time_ns=time.time_ns(),
            health=OrganStatus.AVAILABLE,
            artifact=artifact,
            payload={
                "frame_id": frame.frame_id,
                "frame_digest": artifact.sha256,
                # ``persist_frame`` already hashed the exact serialized
                # artifact. Reuse that digest instead of hashing the native
                # pixel buffer a second time while the capture loop runs.
                "visual_ref": f"frame:{frame.frame_id}:{artifact.sha256[:16]}",
                "width": frame.width,
                "height": frame.height,
                "color_order": frame.color_order,
                # 载荷种类逐字来自帧：恢复时据此选回**同一条**观察编码器，
                # 绝不按另一条通道的口径重新编码已持久化的证据。
                "payload_kind": str(getattr(
                    frame, "payload_kind", "bgra-image")),
                # The declared target identity the body carried with this frame
                # (``None`` when the packet was not produced by a body that
                # declared its target). It is the same identity the evidence
                # pool entry and the repair chain use -- never the transport
                # ``source`` label.
                "target_id": frame.target_id or None,
                # The transport's own capture-arrival sequence exactly as the
                # sender reported it (``<stream>#<value>``), or ``None`` when
                # this transport exposes none. Recorded so the causal bracket a
                # body's verifier used can be re-read from this run's own
                # durable evidence; the clock reading above stays diagnostic.
                "capture_sequence": (
                    None if getattr(frame, "sequence", None) is None
                    else frame.sequence.label),
            },
            generation=generation,
            permission_scope=self.permission_scope,
        )
        self.persist(event)
        return event

    def persist_system_event(
        self,
        *,
        session_id: str,
        environment_id: str,
        generation: str,
        source: str,
        payload: dict[str, Any],
        monotonic_ns: int | None = None,
    ) -> CanonicalEvent:
        event = CanonicalEvent(
            event_id=f"event-{uuid.uuid4().hex}",
            session_id=session_id,
            environment_id=environment_id,
            modality=Modality.SYSTEM,
            source=source,
            monotonic_ns=max(0, time.monotonic_ns() if monotonic_ns is None else monotonic_ns),
            wall_time_ns=time.time_ns(),
            health=OrganStatus.AVAILABLE,
            artifact=None,
            payload=payload,
            generation=generation,
            permission_scope=self.permission_scope,
        )
        self.persist(event)
        return event

    def append_run_start(
        self,
        *,
        run_id: str,
        session_id: str,
        environment_id: str,
        generation: str,
        source: str,
        previous_interrupted: bool = False,
        ledger_anchor: Mapping[str, Any] | None = None,
        monotonic_ns: int | None = None,
    ) -> CanonicalEvent:
        """Append one run-start boundary fact to this canonical store.

        The boundary links the previous run by ``event_id`` + ``content_hash``
        (and the previous end when one exists); order never comes from
        wall/monotonic time.  The first start explicitly declares pre-existing
        history to be legacy and not a verified run.  An unterminated previous
        run can only be closed by an explicit ``previous_interrupted=True``
        declaration; a clean boundary is never inferred.  ``run_id`` must be
        unique, and ``ledger_anchor`` is optional caller evidence recorded
        verbatim and never fabricated.  This is a lifecycle fact, not training
        admission and not a learning judgement.
        """
        for name, value in (("run_id", run_id), ("session_id", session_id),
                            ("environment_id", environment_id), ("generation", generation),
                            ("source", source)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"run lifecycle: {name} must be a non-empty string")
        if source != self.RUN_START_SOURCE:
            raise ValueError(
                f"run lifecycle: run starts are written with the reserved source "
                f"{self.RUN_START_SOURCE!r}; refusing source {source!r}")
        if type(previous_interrupted) is not bool:
            raise TypeError("run lifecycle: previous_interrupted must be bool")
        if ledger_anchor is not None and not isinstance(ledger_anchor, Mapping):
            raise TypeError("run lifecycle: ledger_anchor must be a mapping or None")

        with self._lifecycle_lock:
            records = self._verified_run_boundaries()
            if any(record.run_id == run_id for record in records):
                raise ValueError(
                    f"run lifecycle: run_id {run_id!r} already has a verified start boundary")
            previous = records[-1] if records else None
            if previous is None:
                if previous_interrupted:
                    raise ValueError(
                        "run lifecycle: no predecessor run exists; previous_interrupted=True "
                        "cannot be declared")
                predecessor = None
            else:
                if previous.state == "unterminated":
                    if not previous_interrupted:
                        raise ValueError(
                            f"run lifecycle: previous run {previous.run_id!r} has no verified "
                            "end; pass previous_interrupted=True to declare it interrupted "
                            "explicitly, never clean")
                elif previous_interrupted:
                    raise ValueError(
                        f"run lifecycle: previous run {previous.run_id!r} already ended; it "
                        "cannot be declared interrupted")
                predecessor = {
                    "start": {"event_id": previous.start_event_id,
                              "content_hash": previous.start_content_hash},
                    "end": (None if previous.end_event_id is None else {
                        "event_id": previous.end_event_id,
                        "content_hash": previous.end_content_hash}),
                    "state": ("ended" if previous.end_event_id is not None
                              else "declared_interrupted"),
                    "same_process_instance": self._same_process_instance(
                        previous.start_event, self._process_identity_evidence()),
                }
            payload: dict[str, Any] = {
                "schema": self.RUN_LIFECYCLE_SCHEMA,
                "kind": self._RUN_START_KIND,
                "run_id": run_id,
                "predecessor": predecessor,
                "history_boundary": (None if predecessor is not None else {
                    "prior_event_count": len(list(self.event_root.glob("*.json"))),
                    "prior_verified_run": None,
                    "legacy_history_is_verified_run": False,
                    "declaration": (
                        "existing canonical event history contains no verified run boundary; "
                        "it is legacy history and is not a verified run"),
                }),
                "process": self._process_identity_evidence(),
                "ledger_anchor": None if ledger_anchor is None else dict(ledger_anchor),
            }
            return self.persist_system_event(
                session_id=session_id,
                environment_id=environment_id,
                generation=generation,
                source=source,
                payload=payload,
                monotonic_ns=monotonic_ns,
            )

    def append_run_end(
        self,
        *,
        run_id: str,
        start_event_id: str,
        source: str,
        teardown: Mapping[str, Any],
        ledger_anchor: Mapping[str, Any] | None = None,
        monotonic_ns: int | None = None,
    ) -> CanonicalEvent:
        """Append one run-end boundary that binds this run's own start.

        The end must reference the ``event_id`` of the run's start boundary;
        ``session_id``/``environment_id``/``generation`` are inherited from
        that start so the pair cannot drift.  ``teardown`` carries explicit
        caller facts (a boolean ``clean`` plus a non-empty ``reason``) and is
        recorded verbatim: a declared clean teardown is evidence, not a
        learning or admission judgement.
        """
        for name, value in (("run_id", run_id), ("start_event_id", start_event_id),
                            ("source", source)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"run lifecycle: {name} must be a non-empty string")
        if source != self.RUN_END_SOURCE:
            raise ValueError(
                f"run lifecycle: run ends are written with the reserved source "
                f"{self.RUN_END_SOURCE!r}; refusing source {source!r}")
        if ledger_anchor is not None and not isinstance(ledger_anchor, Mapping):
            raise TypeError("run lifecycle: ledger_anchor must be a mapping or None")
        facts = self._declared_teardown_facts(teardown, where=f"run {run_id!r}")

        with self._lifecycle_lock:
            records = self._verified_run_boundaries()
            record = next((item for item in records if item.run_id == run_id), None)
            if record is None:
                raise ValueError(
                    f"run lifecycle: run_id {run_id!r} has no verified start boundary")
            if record.start_event_id != start_event_id:
                raise ValueError(
                    f"run lifecycle: start_event_id {start_event_id!r} is not this run's "
                    "verified start boundary")
            if record.end_event_id is not None:
                raise ValueError(
                    f"run lifecycle: run {run_id!r} already has an end boundary")
            if record.state == "declared_interrupted":
                raise ValueError(
                    f"run lifecycle: run {run_id!r} was explicitly declared interrupted by "
                    f"{record.interrupted_declared_by_event_id!r}; a late end would rewrite "
                    "the recorded boundary")
            start = record.start_event
            payload: dict[str, Any] = {
                "schema": self.RUN_LIFECYCLE_SCHEMA,
                "kind": self._RUN_END_KIND,
                "run_id": run_id,
                "start": {"event_id": start.event_id, "content_hash": start.content_hash},
                "teardown": facts,
                "process": self._process_identity_evidence(),
                "ledger_anchor": None if ledger_anchor is None else dict(ledger_anchor),
            }
            return self.persist_system_event(
                session_id=start.session_id,
                environment_id=start.environment_id,
                generation=start.generation,
                source=source,
                payload=payload,
                monotonic_ns=monotonic_ns,
            )

    def verify_run_lifecycle(self) -> tuple["EventStore.RunLifecycleBoundary", ...]:
        """Verify and return run boundaries in explicit hash-link order.

        Every canonical event file is reloaded and its full content hash is
        rechecked.  Duplicate or misplaced ids, missing anchors, fabricated
        end links, duplicate run ids, and forks (several successors of one
        predecessor, several genesis starts, cycles, disconnected chains) are
        refused instead of repaired.  States are only ``ended``,
        ``declared_interrupted`` or ``unterminated``: a run is never inferred
        clean from a missing end.
        """
        with self._lifecycle_lock:
            return self._verified_run_boundaries()

    def _read_run_boundary_events(self) -> tuple[dict[str, CanonicalEvent], int]:
        """Reload canonical event files, verifying every full content hash.

        Returns boundary events by ``event_id`` plus the total number of event
        files present.  A duplicate/misplaced event id, a non-canonical file,
        or any content-hash mismatch fails the read closed.

        A boundary fact is recognized only when the reserved source, the
        lifecycle schema and the payload kind agree with each other.  A
        reserved source whose schema was stripped or replaced (or a lifecycle
        schema carried by a foreign source) is refused instead of being
        silently reclassified as legacy, so a tampered boundary cannot hide
        from chain verification by removing its schema tag.
        """
        boundaries: dict[str, CanonicalEvent] = {}
        total = 0
        for path in sorted(self.event_root.glob("*.json")):
            total += 1
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"run lifecycle: unreadable event file {path.name}: {exc}") from exc
            event_id = data.get("event_id") if isinstance(data, Mapping) else None
            if not isinstance(event_id, str) or not event_id:
                raise RuntimeError(
                    f"run lifecycle: event file {path.name} has no canonical event_id")
            if event_id != path.stem:
                raise RuntimeError(
                    f"run lifecycle: duplicate or misplaced event id {event_id!r} in "
                    f"file {path.name!r}")
            document = dict(data)
            stored_hash = document.pop("content_hash", None)
            try:
                event = CanonicalEvent.from_dict(document)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"run lifecycle: event file {path.name} is not canonical: {exc}") from exc
            if stored_hash != event.content_hash:
                raise RuntimeError(
                    f"run lifecycle: event content hash mismatch: {path.name}")
            reserved_kind = self._RUN_KIND_BY_SOURCE.get(event.source)
            claims_schema = event.payload.get("schema") == self.RUN_LIFECYCLE_SCHEMA
            if reserved_kind is None and not claims_schema:
                # An ordinary event from another producer; not a boundary fact.
                continue
            if reserved_kind is None or not claims_schema:
                raise RuntimeError(
                    f"run lifecycle: event {path.name} source/schema do not both match a "
                    "boundary fact; a reserved source or a boundary schema alone is refused")
            if event.payload.get("kind") != reserved_kind:
                raise RuntimeError(
                    f"run lifecycle: boundary event {path.name} source {event.source!r} does "
                    f"not match kind {event.payload.get('kind')!r}")
            if event.modality is not Modality.SYSTEM:
                raise RuntimeError(
                    f"run lifecycle: boundary event {path.name} is not a SYSTEM fact")
            boundaries[event.event_id] = event
        return boundaries, total

    def _verified_run_boundaries(self) -> tuple["EventStore.RunLifecycleBoundary", ...]:
        events, _ = self._read_run_boundary_events()
        starts: dict[str, CanonicalEvent] = {}
        run_ids: set[str] = set()
        ends_by_start: dict[str, CanonicalEvent] = {}
        for event in events.values():
            payload = event.payload
            run_id = payload.get("run_id")
            if not isinstance(run_id, str) or not run_id.strip():
                raise RuntimeError(
                    f"run lifecycle: boundary event {event.event_id} has an empty run_id")
            process = payload.get("process")
            if (not isinstance(process, Mapping)
                    or not isinstance(process.get("process_instance_id"), str)
                    or not process.get("process_instance_id")
                    or type(process.get("pid")) is not int):
                raise RuntimeError(
                    f"run lifecycle: boundary event {event.event_id} lacks process-identity "
                    "evidence")
            if payload.get("kind") == self._RUN_START_KIND:
                if run_id in run_ids:
                    raise RuntimeError(
                        f"run lifecycle: duplicate run_id {run_id!r} across boundary starts")
                run_ids.add(run_id)
                starts[event.event_id] = event
            else:
                anchor = payload.get("start")
                anchor_id = anchor.get("event_id") if isinstance(anchor, Mapping) else None
                if not isinstance(anchor_id, str) or not anchor_id:
                    raise RuntimeError(
                        f"run lifecycle: end boundary {event.event_id} has no start anchor")
                if anchor_id in ends_by_start:
                    raise RuntimeError(
                        f"run lifecycle: duplicate end boundary for start {anchor_id!r}")
                ends_by_start[anchor_id] = event
        for start_id, end in ends_by_start.items():
            start = starts.get(start_id)
            if start is None:
                raise RuntimeError(
                    f"run lifecycle: missing anchor: end {end.event_id!r} references start "
                    f"{start_id!r}")
            anchor = end.payload["start"]
            if anchor.get("content_hash") != start.content_hash:
                raise RuntimeError(
                    f"run lifecycle: anchor mismatch: end {end.event_id!r} does not bind "
                    f"start {start_id!r}")
            if end.payload.get("run_id") != start.payload.get("run_id"):
                raise RuntimeError(
                    f"run lifecycle: end {end.event_id!r} run_id does not match its start "
                    f"{start_id!r}")
            if (end.session_id, end.environment_id, end.generation) != (
                    start.session_id, start.environment_id, start.generation):
                raise RuntimeError(
                    f"run lifecycle: end {end.event_id!r} identity fields do not match its "
                    f"start {start_id!r}")
            try:
                self._declared_teardown_facts(end.payload.get("teardown"), where=end.event_id)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"run lifecycle: invalid end boundary: {exc}") from exc
        successors: dict[str, list[str]] = {}
        roots: list[str] = []
        for start_id, start in starts.items():
            payload = start.payload
            predecessor = payload.get("predecessor")
            if predecessor is None:
                boundary = payload.get("history_boundary")
                if not isinstance(boundary, Mapping) or boundary.get(
                        "legacy_history_is_verified_run") is not False:
                    raise RuntimeError(
                        f"run lifecycle: genesis boundary {start_id} must explicitly declare "
                        "that prior history is not a verified run")
                roots.append(start_id)
                continue
            if not isinstance(predecessor, Mapping):
                raise RuntimeError(
                    f"run lifecycle: start {start_id} has an invalid predecessor record")
            anchor = predecessor.get("start")
            anchor_id = anchor.get("event_id") if isinstance(anchor, Mapping) else None
            predecessor_start = starts.get(anchor_id) if isinstance(anchor_id, str) else None
            if predecessor_start is None:
                raise RuntimeError(
                    f"run lifecycle: missing anchor: start {start_id} references predecessor "
                    f"start {anchor_id!r}")
            if anchor_id == start_id:
                raise RuntimeError(f"run lifecycle: chain cycle at start {start_id}")
            if anchor.get("content_hash") != predecessor_start.content_hash:
                raise RuntimeError(
                    f"run lifecycle: anchor mismatch: start {start_id} does not bind "
                    f"predecessor {anchor_id}")
            actual_end = ends_by_start.get(anchor_id)
            end_link = predecessor.get("end")
            if actual_end is None:
                if end_link is not None:
                    raise RuntimeError(
                        f"run lifecycle: fabricated end link on start {start_id}; predecessor "
                        f"{anchor_id} has no verified end")
                if predecessor.get("state") != "declared_interrupted":
                    raise RuntimeError(
                        f"run lifecycle: unterminated predecessor {anchor_id} is not declared "
                        "interrupted")
            else:
                if not isinstance(end_link, Mapping):
                    raise RuntimeError(
                        f"run lifecycle: start {start_id} omits the end anchor of predecessor "
                        f"{anchor_id}")
                if (end_link.get("event_id") != actual_end.event_id
                        or end_link.get("content_hash") != actual_end.content_hash):
                    raise RuntimeError(
                        f"run lifecycle: start {start_id} does not bind the end of "
                        f"predecessor {anchor_id}")
                if predecessor.get("state") != "ended":
                    raise RuntimeError(
                        f"run lifecycle: predecessor {anchor_id} is ended but start "
                        f"{start_id} does not say so")
            if type(predecessor.get("same_process_instance")) is not bool:
                raise RuntimeError(
                    f"run lifecycle: start {start_id} lacks process-identity evidence")
            successors.setdefault(anchor_id, []).append(start_id)
        if starts and len(roots) != 1:
            raise RuntimeError(
                f"run lifecycle: chain has {len(roots)} unanchored starts; exactly one "
                "genesis boundary is required")
        for predecessor_id, successor_ids in successors.items():
            if len(successor_ids) > 1:
                raise RuntimeError(
                    f"run lifecycle: chain fork: predecessor {predecessor_id} has "
                    f"{len(successor_ids)} successor starts")
        order: list[str] = []
        seen: set[str] = set()
        current = roots[0] if roots else None
        while current is not None:
            if current in seen:
                raise RuntimeError(f"run lifecycle: chain cycle at start {current}")
            seen.add(current)
            order.append(current)
            following = successors.get(current, ())
            current = following[0] if following else None
        if len(order) != len(starts):
            raise RuntimeError("run lifecycle: chain is disconnected or cyclic")
        records: list[EventStore.RunLifecycleBoundary] = []
        for start_id in order:
            start = starts[start_id]
            payload = start.payload
            predecessor = payload.get("predecessor")
            end = ends_by_start.get(start_id)
            successor_ids = successors.get(start_id, ())
            successor = starts[successor_ids[0]] if successor_ids else None
            interrupted_by = None
            if end is None and successor is not None and (
                    successor.payload["predecessor"].get("state") == "declared_interrupted"):
                interrupted_by = successor.event_id
            state = "ended" if end is not None else (
                "declared_interrupted" if interrupted_by is not None else "unterminated")
            predecessor_start = (starts[predecessor["start"]["event_id"]]
                                 if predecessor is not None else None)
            predecessor_end = (ends_by_start.get(predecessor_start.event_id)
                               if predecessor_start is not None else None)
            records.append(EventStore.RunLifecycleBoundary(
                run_id=payload["run_id"],
                start_event_id=start.event_id,
                start_content_hash=start.content_hash,
                end_event_id=None if end is None else end.event_id,
                end_content_hash=None if end is None else end.content_hash,
                end_clean=None if end is None else bool(end.payload["teardown"]["clean"]),
                history_boundary=("legacy_history_not_a_verified_run" if predecessor is None
                                  else "linked_verified_predecessor"),
                predecessor_run_id=(None if predecessor_start is None
                                    else predecessor_start.payload["run_id"]),
                predecessor_start_event_id=(None if predecessor_start is None
                                            else predecessor_start.event_id),
                predecessor_start_content_hash=(None if predecessor_start is None
                                                else predecessor_start.content_hash),
                predecessor_end_event_id=(None if predecessor_end is None
                                          else predecessor_end.event_id),
                predecessor_end_content_hash=(None if predecessor_end is None
                                              else predecessor_end.content_hash),
                same_process_instance_as_predecessor=(
                    None if predecessor is None
                    else predecessor.get("same_process_instance")),
                state=state,
                interrupted_declared_by_event_id=interrupted_by,
                start_event=start,
                end_event=end,
            ))
        return tuple(records)


def default_policy(
    _estimate: MotionEstimateView,
    _history: tuple[MotionEstimateView, ...],
) -> tuple[Any, float, str]:
    """Fail closed until a verified project policy candidate is loaded."""
    return None, 0.0, "no verified production policy candidate; abstain"


class LegacySubjectRootConflict(RuntimeError):
    """A data root belongs to the legacy desktop authority; refuse before writing."""


def _refuse_incompatible_legacy_root(metadata: Any) -> None:
    """Refuse a legacy desktop subject root rather than claim lossless compat.

    The legacy path files its evidence under a different ledger/journal identity
    and owns desktop-only metadata (``evidence_runtime``, ``subject_runtime``)
    that production cannot preserve.  Opening it here would fork the causal
    account while merging the old metadata forward, which is a false claim of
    compatibility.  Refuse before any write; an operator who wants production on
    this root must migrate it explicitly to a new data root.
    """
    if not isinstance(metadata, Mapping):
        return
    production = metadata.get("production")
    if isinstance(production, Mapping) and production.get("environment_id"):
        return
    authority = metadata.get("subject_lifecycle_authority")
    if isinstance(authority, Mapping) and authority.get("legacy_compatibility"):
        raise LegacySubjectRootConflict(
            "data root is owned by the legacy desktop lifecycle authority and "
            "cannot be opened losslessly by ProductionRuntime; migrate it to a "
            "new data root instead of merging incompatible evidence accounts")


def _journal_declared_ledger_id(path: Path) -> str | None:
    """有界窥视治理日志首帧声明的 `ledger_id`；无法判定时返回 None。

    只读前 16 字节头部与首帧正文，不做完整校验（严格校验仍由
    `GovernedMemoryStore.open_durable` 完成）。返回 None 表示"说不清"，
    调用方必须按失败闭合处理（把它交给严格校验，而不是另开一个新日志）。
    """
    try:
        with path.open("rb") as stream:
            header = stream.read(16)
            if len(header) != 16:
                return None
            _magic, body_length = struct.unpack(">8sQ", header)
            if not 0 < body_length <= 4 * 1024 * 1024:
                return None
            body = stream.read(body_length)
    except OSError:
        return None
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(decoded, dict):
        return None
    operations = decoded.get("operations")
    if not isinstance(operations, (list, tuple)) or len(operations) != 1 \
            or not isinstance(operations[0], dict):
        return None
    ledger_id = operations[0].get("ledger_id")
    return ledger_id if isinstance(ledger_id, str) and ledger_id else None


def _run_dn_growth_cycle(runtime: Any) -> None:
    """`_dn_growth_cycle` 的实体（§C 分相计时只包在调用处，语义逐位不变）。"""
    if runtime._dn_growth is None or runtime._dn_subgraph is None:
        return
    if not getattr(runtime, "_error_feedback_enabled", True):
        return
    if not _learning_gate_enabled(runtime):
        # 统一学习门关闭：不提议、不判定、不提交任何生长 —— 冻结运行只有
        # 已恢复的历史证据窗口和读取路径，事实链继续。
        return
    if runtime._dn_subgraph.graph is None:  # pragma: no cover - 防御性
        return
    # 证据异常已经显式落账（FAILED_CLOSED，原因在锁外持久化）：标记是**持续**
    # 拒绝，绝不在这里消费/清空。当前与后续每一轮都不提议、不判定、不提交；只有
    # 显式证据恢复才能重新放行。这里不写任何记录——原因已落账，且本方法在生长
    # 线程持有的图锁内运行，不得在锁内做持久化。
    if runtime._dn_evidence_refusal is not None:
        return
    log = tuple(runtime._dn_evidence_log)
    # C5（2026-09-13）：生长只在**独立后果证据齐备**时进行。证据窗口缺
    # before/action/after/evidence_ref 或（声明编码下）缺完整动作身份时，不提议、
    # 不用空证据生长；如实记 NOT_ATTEMPTED，绝不补伪造引用。
    #
    # 学习状态显式合同（2026-09-13）：这些分支都**没有任何候选被判定**，因此
    # `learning_status == no_evidence`（继续观察，不记 negative learning），
    # 不再混成 `REJECTED`（候选失败）。
    try:
        window_contract = runtime._dn_growth.window_contract()
    except Exception as exc:  # noqa: BLE001 - 版本不支持的窗口一律失败闭合
        window_contract = {"schema": "dn-growth-window-v1", "complete": False,
                           "error": f"{type(exc).__name__}: {exc}"}
    if not window_contract.get("complete"):
        runtime._record_dn_growth({
            "status": "NOT_ATTEMPTED", "operation": "error-driven-cycle",
            "diagnostic": ("dn-growth-refused: evidence window is incomplete "
                           "(missing before/action/after/evidence_ref or full "
                           "action identity); no fabricated evidence is added"),
            "evidence_count": len(log),
            "window_contract": window_contract})
        return
    # 最小可用窗口由生长模块的**切分几何**推导（阶段A 修复）：80/20 切分在 4、5
    # 条时 holdout 只有 1 条，根本无法判定。原先硬编码 "at least 4"，与真实切分
    # 不符。这里用同一个推导值做门控与诊断，宁可提前如实记 NOT_ATTEMPTED，也不
    # 发起一轮注定无法切分的生长。阈值本身没有放松或收紧判定标准。
    minimum = runtime._dn_growth.minimum_cycle_evidence()
    if len(log) < minimum:
        runtime._record_dn_growth({
            "status": "NOT_ATTEMPTED", "operation": "error-driven-cycle",
            "diagnostic": (f"dn-growth-not-attempted: only {len(log)} persisted "
                           f"transitions are available; at least {minimum} are "
                           "required to split support (>=2) and holdout (>=2) "
                           "under the 80/20 window rule"),
            "evidence_count": len(log),
            "window_contract": window_contract})
        return
    refs, counter, _ = runtime._dn_growth_evidence_refs(log)
    if len(refs) < 2 or not counter:
        # 没有任何候选被判定：这是**证据不足**，不是候选失败。
        runtime._record_dn_growth({
            "status": "NOT_ATTEMPTED", "operation": "error-driven-cycle",
            "diagnostic": ("dn-growth-refused: fewer than two independent "
                           "evidence_refs or no counterexamples are available; "
                           "no fabricated reference is ever added"),
            "evidence_refs": list(refs), "counterexamples": list(counter),
            "evidence_count": len(log),
            "window_contract": window_contract})
        return
    runtime._dn_growth_cycles += 1
    try:
        decisions = runtime._dn_growth.grow(
            evidence_refs=refs, counterexamples=counter,
            limit=runtime._dn_growth_limit, max_attempts=runtime._dn_growth_attempts)
    except Exception as exc:  # noqa: BLE001 - 失败闭合：主体照常运行
        runtime._record_dn_growth({
            "status": "FAILED_CLOSED", "operation": "error-driven-cycle",
            "diagnostic": f"{type(exc).__name__}: {exc}",
            "evidence_count": len(log),
            "window_contract": window_contract})
        return
    # 最新前沿（记录每条决定时一并落账）：episode 数、图 revision、证据窗口契约。
    # 它使"这条接受发生在哪个前沿上"可独立复核；不改变任何判定。
    frontier = {
        "episode_count": len(runtime.episodes.load_all()),
        "graph_revision": int(runtime._dn_subgraph.graph.revision),
        "evidence_window_contract": window_contract,
    }
    for decision in decisions:
        record = decision.as_dict()
        record["operation"] = "error-driven-cycle"
        record["evidence_count"] = len(log)
        frame_report_reader = getattr(runtime, "_dn_task_frame_binding_report", None)
        frame_declared_reader = getattr(
            runtime, "_task_frame_binding_declared", None)
        if (callable(frame_declared_reader) and frame_declared_reader()
                and callable(frame_report_reader)):
            # §V：每条决定都带上**逐条落账**的输入帧身份与配对自检（未声明时这个键
            # 根本不出现 ⇒ 事件载荷逐位不变）。
            record["task_frame_binding"] = frame_report_reader()
        timeline_declared_reader = getattr(runtime, "_timeline_declared", None)
        timeline_report_reader = getattr(
            runtime, "_dn_timeline_readback_report", None)
        if (callable(timeline_declared_reader) and timeline_declared_reader()
                and callable(timeline_report_reader)):
            # §AD：每条决定都带上时间线回读 + 逐轮在线自检（`frame_verdict_lag`
            # 直方图 + `verdict_alignment_ok`）。未声明时间线时这个键根本不出现
            # ⇒ 事件载荷逐位不变。
            record["timeline"] = timeline_report_reader()
        record["graph_path"] = (None if runtime._dn_subgraph.path is None
                                else str(runtime._dn_subgraph.path))
        record["frontier"] = frontier
        runtime._record_dn_growth(record)
        if runtime._dn_growth_persistence_failed:
            break
    if not decisions:
        # grow() 明确跳过了候选阶段（窗口不完整 / support 过小 / 证据不完整 /
        # 回退冷静期 / 无可提议候选）。生产显式补记 `no_evidence`，使"缺证据"
        # 在持久事件与报告里可见，且**不占用任何 negative-learning 计数**。
        skip = getattr(runtime._dn_growth, "last_cycle_skip", None) or "no-candidate-proposed"
        runtime._record_dn_growth({
            "status": "NOT_ATTEMPTED", "operation": "error-driven-cycle",
            "diagnostic": (f"dn-growth-no-evidence: the growth cycle was skipped "
                           f"({skip}); no candidate was judged and no negative "
                           "learning is recorded"),
            "evidence_count": len(log),
            "window_contract": window_contract,
            "growth_cycle_skip": skip})
    support, holdout = runtime._dn_growth.split()
    if holdout:
        runtime._dn_growth_last_holdout = {
            "support": len(support), "holdout": len(holdout),
            "mean_error": runtime._dn_growth.mean_error(holdout),
        }


class ProductionRuntime:
    """Own boot, recovery, continuous observation, training, and shutdown.

    环境无关：环境由适配器登记并通过 `BodyDescriptor` 声明，主体核心只按
    通用契约运行。`environment_id` / `environment_version` 是**实例**属性
    （来自描述符），不再是写死在主体层里的常量。
    """

    def __init__(
        self,
        config: ProductionConfig,
        *,
        policy: PolicyHook | None = None,
        recovery_hook: RecoveryHook | None = None,
        window: ProductionWindow | None = None,
        action_gate: ActionGate | None = None,
        effect_wait_seconds: float | None = None,
        effect_poll_seconds: float = 0.005,
        effect_changed_fraction: float = 0.001,
        error_feedback_enabled: bool = True,
        learning_enabled: bool | None = None,
        drive_exploration_mechanism: str | None = None,
        drive_exploration_interval: int | None = None,
    ) -> None:
        # 声明的**探索分层与轮转**（缺省关闭）：声明在这里逐字段校验（未知机制 /
        # 非法周期 / 半份声明一律拒绝启动），并原样交给 Drive。不声明时这里一个
        # 分支都不产生，运行时的行为与这条机制出现之前逐位相同。
        self._drive_exploration = exploration_declaration(
            drive_exploration_mechanism, drive_exploration_interval)
        # -- 环境适配器解析（唯一的"选环境"入口） --------------------------------
        self._registration: AdapterRegistration = resolve_environment(config.environment_id)
        self._body_options: dict[str, Any] = {
            "data_root": Path(config.data_root),
            "seed": int(config.seed),
            "window_title": config.window_title,
            "headless": bool(config.headless),
            "environment_config": config.environment_config,
            "observer_hz": float(config.observer_hz),
            "observer_buffer_size": int(config.observer_buffer_size),
            **dict(config.adapter_options),
        }
        descriptor = self._registration.descriptor_for(**self._body_options)
        self._descriptor: BodyDescriptor = descriptor
        # -- 声明式观察编码（本轮：文字等非视觉通道） ------------------------------
        # 描述符声明了自己的观察编码时，主体层按声明取用**登记在案**的实现，
        # 并按声明的维序/范围工作；声明了却取不到实现即**失败闭合**（拒绝启动），
        # 绝不静默回退到内置视觉编码——那会把一个通道的观察伪装成另一个通道的。
        # 未声明（None）= 内置视觉编码，既有环境行为逐位不变。
        self._observation_encoding: ObservationEncodingDeclaration | None = (
            descriptor.observation_encoding
            if isinstance(descriptor.observation_encoding,
                          ObservationEncodingDeclaration) else None)
        self._observation_encoder: Any = None
        if self._observation_encoding is not None:
            self._observation_encoder = resolve_observation_encoder(
                self._observation_encoding.encoding_id)
        self._observation_dimensions: tuple[str, ...] = (
            declared_observation_dimensions(descriptor))
        if config.drive_candidate_telemetry:
            # §AO：声明的两个预测维必须都在**本条通道自己声明的观察维序**里（这份
            # 维序只有到这里才存在 ⇒ 核对放在这里，与 §AK 的维序核对同一条纪律）。
            # 核不过 ⇒ 拒绝启动（绝不发一条注定写空值的声明：那会让"落账了"变成假象）。
            missing = [name for name in DRIVE_CANDIDATE_TELEMETRY_DIMENSIONS
                       if name not in self._observation_dimensions]
            if missing:
                raise ValueError(
                    "drive_candidate_telemetry declares prediction dimensions "
                    f"{missing!r} that are not part of this channel's declared "
                    "observation dimensions; the telemetry would silently record "
                    "nulls, so the declaration is refused instead")
        # The descriptor title is a **label**, never a binding constraint.  The
        # real body treats a non-empty ``window_title`` as a required caption
        # match, so injecting the placeholder title here would make every
        # process/pid/hwnd-bound run unable to find its own window (measured:
        # "declared external window was not found" on a real target).  The label
        # is therefore recorded on ``self`` for reporting, while the body keeps
        # exactly the target the operator declared.
        self.environment_title = descriptor.title
        if not config.window_title.strip():
            config = replace(config, window_title=descriptor.title)
        self.environment_id = descriptor.environment_id
        self.environment_version = descriptor.environment_version
        self.config = config
        if effect_wait_seconds is not None and effect_wait_seconds < 0:
            raise ValueError("effect_wait_seconds cannot be negative")
        if effect_poll_seconds <= 0:
            raise ValueError("effect_poll_seconds must be positive")
        if not 0.0 < effect_changed_fraction < 1.0:
            raise ValueError("effect_changed_fraction must be within (0, 1)")
        self._visual_policy: VisualTransitionPolicy | None = None
        if policy is not None:
            self.policy = policy
        elif config.policy_path is not None:
            self._visual_policy = VisualTransitionPolicy.load(config.policy_path)
            self.policy = self._visual_policy.decide
        else:
            self.policy = default_policy
        self.recovery_hook = recovery_hook
        self.window = window
        self.action_gate = action_gate or ActionGate()
        self.runtime_config = RuntimeConfig(data_root=config.data_root, generation=config.generation)
        if not isinstance(error_feedback_enabled, bool):
            raise TypeError("error_feedback_enabled must be bool")
        self._error_feedback_enabled = error_feedback_enabled
        # 统一 phase 学习门：一个 bool 拥有共享 SubjectCognition 里的全部已学
        # 状态写入（precision/novelty/Drive EMA、证据池、schema/拓扑生长）。
        # None = "未显式配置"：由账户配置决定；只有配置也没有声明时才回退到
        # True（门之前的行为）。显式非 bool 一律拒绝，绝不强转。
        if learning_enabled is None:
            learning_enabled = getattr(config, "learning_enabled", True)
        if type(learning_enabled) is not bool:
            raise TypeError("learning_enabled must be bool")
        self._learning_enabled = learning_enabled
        self.events = EventStore(
            config.data_root, permission_scope=descriptor.permission_scope)
        # Run lifecycle fact fields (narrow wiring): exactly one start fact
        # before the first cycle and one end fact after the final checkpoint,
        # checkpoint worker and core teardown.  They are bookkeeping facts for
        # the subject lifecycle, never training admission or learning credit.
        self._run_id: str | None = None
        self._run_start_event: CanonicalEvent | None = None
        self._run_end_event: CanonicalEvent | None = None
        self._run_previous_interrupted = False
        self.episodes = EpisodeRepository(config.data_root / "episodes")
        self.assembler = EpisodeAssembler()
        self.learner = VerifiedTransitionLearner()
        # Constructor learner recovery runs through the one admission resolver
        # (`EpisodeAdmissionResolver`): admitted and legacy episodes are
        # ingested, refused ones are only accounted for -- never ingested, never
        # deleted, and never reclassified as legacy.
        self._admission_run_bindings: dict[str, tuple[str, str]] = {}
        self._admission_chain_verified = False
        self._admission_recovery_report: dict[str, Any] = {
            "status": "NOT_ATTEMPTED", "admitted": 0, "refused": 0,
            "legacy": 0, "run_chain_verified": False}
        # The last settled episode's resolved admission (read-only reporting).
        self._last_episode_admission: EpisodeAdmission | None = None
        self._recover_learner_admissions()
        # Production training shares the same subject checkpoint consumed by
        # LifecycleCoordinator.  The attached environment loop remains the sole owner of its
        # observation/action lifecycle, while this store makes its verified
        # learning evidence part of the persistent subject identity.
        # §C 只读分相计时：逐相位累加器 + 逐周期有界记录。它只读 `perf_counter`
        # 差值，不参与任何选择/授权/派发/生长/判定（见 `phase_timing` 模块）。
        self._phase_timing = PhaseTiming()
        # 逐周期分相记录的暂存（由 `_live_cycle` 建立、由各段填入、在周期收口时
        # 提交给 `_phase_timing` 的有界逐周期记录）。
        self._cycle_phase_record: dict[str, Any] | None = None
        # 上一次检查点元数据构建的分相（挂在触发它的那个周期上）。
        self._last_checkpoint_phase_record: dict[str, Any] | None = None
        self._subject_store = SubjectStateStore(
            config.data_root / "subject" / "active.json",
            config.data_root / "subject" / "best-verified.json",
            # §C 只读分相计时：把"检查点序列化"与"检查点落盘"两段的实测耗时
            # 记进运行摘要。回调只做累加，不改变写入语义（失败闭合逐位不变）。
            phase_observer=self._observe_phase,
        )
        # T27：启动成本单独记账（OpenCL 设备校验 / 创世 / 首次状态加载）。
        # 这三项都是**每进程一次**的启动工作，不属于"运行期连续性停顿"，
        # 因此必须单独报，而不是混进稳态窗口的最大停顿里。
        self._boot_timings: dict[str, float] = {}
        self._device_warmup_report: dict[str, Any] = {}
        # 与观察侧的 OpenCL 初始化超时同量级（`_OPENCL_INIT_TIMEOUT_SECONDS=5.0`）：
        # 预热超时既不失败也不等待，只是把它如实记为 timeout。
        self._device_warmup_timeout = 5.0
        _state_load_started = time.perf_counter()
        restored_subject = self._subject_store.load()
        self._boot_timings["state_load_seconds"] = (
            time.perf_counter() - _state_load_started)
        _refuse_incompatible_legacy_root(restored_subject.metadata)
        self._subject_core = restored_subject.core or AdaptiveCore(
            core_id="xiaomeng-subject")
        # 保留策略接线（T17）：有界内存工作集 + 数据根下的耐久归档。
        # 归档路径永远跟随本次运行的数据根（<data_root>/neural_archive/…），
        # max_history 保持有界；归档不可用时**拒绝启动**（失败闭合），绝不静默
        # 退化成"无归档运行"——工作集一满，那等于拒绝之后的每一次观察。
        self._subject_retention: SubjectRetention = ensure_subject_retention(
            self._subject_core, config.data_root)
        declared_identity_keys = self._declared_action_identity_keys()
        self._declared_identity_keys = declared_identity_keys
        self._declared_identity_action_types = frozenset(
            str(name) for name in self.descriptor.action_domain
        ) if declared_identity_keys else frozenset()
        if self._subject_core.read_hypotheses() is None:
            self._subject_core.install_hypothesis_set(
                generic_observation_hypotheses(
                    dimensions=self._observation_dimensions,
                    action_keys=declared_identity_keys))
        # 说明（接线未完成，如实留痕）：`generic_observation_hypotheses(action_keys=…)`
        # 与桥的 `action_key` 都已具备并能被测试单独验证，但**生产侧尚未激活**——
        # DN 成员注册时按计算子图的动作序号建 `action_effect` 键
        # （`adaptive_core` 的 DN 成员零效应），而"假设集成员必须共享同一动作域"
        # 是硬校验。只激活一侧会让域变成 [0]、把预测推向
        # "action … is outside the hypothesis set action domain"。
        # 下一步必须**一起**改：DN 成员的键也要按同一批声明身份建。
        # DN 计算子图的读/写互斥：后台生长线程会提交结构变异并替换图实例，读取路径
        # 必须与它互斥，否则一次前向可能读到"节点集已换、边集未换"的中间状态。
        self._dn_graph_lock = RLock()
        # §C 只读分相计时：后台生长线程与调度器检查点共用同一把 `_dn_graph_lock`；
        # 这两个探针把"等锁/持锁"时长记下来，**互斥语义与真锁逐位相同**（同一个
        # 可重入锁对象的透传上下文管理器）。
        self._growth_lock_probe = LockPhaseProbe(
            self._dn_graph_lock, self._phase_timing,
            wait_phase="growth.graph_lock_wait",
            hold_phase="growth.graph_lock_hold",
            # §H2/S1：`hold` 记的是"从进到出的跨度"（里面可能夹着 `_breathe` 的让锁），
            # `owned` 记的是**真的持有**的累计，`release_phase` 按次记"区段所有者让了
            # 几次锁"——三个数一起看才能分辨"整轮抱锁"与"分段持锁/候选间让锁"。
            # 只读观测，不改任何互斥/超时/失败行为。
            owned_phase="growth.graph_lock_owned",
            release_phase="growth.graph_lock_release_count")
        self._checkpoint_lock_probe = LockPhaseProbe(
            self._dn_graph_lock, self._phase_timing,
            wait_phase="checkpoint.lock_wait",
            hold_phase="checkpoint.lock_hold")
        self._core_bridge = AdaptiveCoreTransitionBridge(
            self._subject_core, stream_id=descriptor.stream_id,
            environment_id=self.environment_id,
            action_domain=descriptor.action_domain,
            forward_lock=self._dn_graph_lock,
            # 声明式观察编码（None = 内置视觉编码，行为逐位不变）：编码器、声明
            # 与规范维序一起注入，桥的两处前向（观察编码 / DN 输入投影）共用同一份。
            observation_encoder=self._observation_encoder,
            observation_encoding=self._observation_encoding,
            observation_dimensions=self._observation_dimensions,
            action_keys=declared_identity_keys,
            action_intents=self._declared_action_identity_intents(),
            # §X 只读 span：桥内部两处前向（DN 对比 / 假设竞争探针）在
            # `_dn_graph_lock` 上的**等锁/持锁**时长记进既有分相累加器与逐周期记录。
            # 只读回调（`_cycle_phase` 的同一份语义），不参与任何判定。
            phase_observer=self._cycle_phase)
        # Frozen-arm experiments retain observations/evidence but disable only
        # error-consuming updates; the bridge flag is instance-scoped.  The
        # unified learning gate owns competition too (it writes learned
        # weights), so error_feedback_enabled keeps its own legacy semantics and
        # can only narrow -- never widen -- that gate.
        self._core_bridge.competition_enabled = (
            bool(error_feedback_enabled) and bool(self._learning_enabled))
        # 既有假设集合的动作域必须覆盖运行时真正使用的动作下标，否则用真实动作
        # 结算竞争会被拒绝（propose_probe 的域检查）。只在**通用**集合上按运行时
        # 动作域重建并保留成员 belief，不触碰其它集合。
        self._align_generic_hypothesis_domain()
        # -- DN 真实读取路径（T13） -------------------------------------------
        # 计算子图的创世/恢复发生在 boot()：创世证据取自 P1 账本身份与检查点
        # 内容摘要，两者在 boot 之前都还不存在。打开失败一律失败闭合：子图保持
        # None，每一次转移都如实记录 dn-not-attached，绝不伪造 DN 预测。
        self._dn_subgraph: ComputeSubgraph | None = None
        self._dn_open_report: dict[str, Any] = {
            "status": "NOT_ATTEMPTED",
            "reason": "production runtime has not booted yet",
        }
        self._dn_path_counts: dict[str, int] = {}
        # "观察量级 vs DN 输出量级"的运行级累计（只读汇总；逐转移事实写进
        # `dn_read_path`，见 `_record_dn_read_path`）。
        self._dn_scale_totals: dict[str, Any] = {
            "count": 0, "observation_mean_abs": 0.0,
            "prediction_mean_abs": 0.0, "ratio_sum": 0.0, "ratio_count": 0,
            "ratios": [], "last": None,
        }
        self._dn_error_totals: list[float] = []
        self._core_error_totals: list[float] = []
        self._dn_growth_records: list[dict[str, Any]] = []
        self._dn_growth_persistence_failed = False
        self._dn_growth_persistence_errors: list[str] = []
        self._dn_growth: DNErrorDrivenGrowth | None = None
        # 共享修复链（本轮修复③）：与旧 LifecycleCoordinator 用的是**同一个**
        # `RepairLearningChain` 组件（不是第二套算法）。懒建：它的宿主契约需要
        # core/证据池/事件流，只有真正走到结算阶段才绑定。计数只记录"这条链真的
        # 落成了几个候选"，供运行摘要与测试如实核对（不是学习 credit）。
        self._repair_chain: Any = None
        self._repair_chain_candidates_grown = 0
        self._repair_chain_errors: list[str] = []
        # Why growth refused to start (None = started or not attempted).  A
        # recovery failure keeps growth off and preserves the durable control
        # instead of observing an empty/partial evidence set over it.
        self._dn_growth_refused_reason: str | None = None
        # Why every growth cycle is refused after a real transition could not be
        # constructed/observed.  Armed **inside** ``_dn_graph_lock`` at the failure
        # point, this is a *persistent* refusal: it is never cleared automatically,
        # so every later growth cycle and degradation precheck is refused until an
        # explicit evidence recovery (e.g. a restart that rebuilds a complete
        # window) governs again.  It never clears the runtime window or durable
        # episodes: the failing transition stays persisted in its episode chain.
        self._dn_evidence_refusal: str | None = None
        self._dn_evidence_log: list[DNTransitionEvidence] = []
        # §V：**帧账本**（frame_id → 那一帧的观察值）。只在声明了帧对齐时写入；默认
        # 关闭时它恒为空（零写入、零读取 ⇒ 证据构造逐位不变）。有界，上界是"证据窗口
        # 之外还够回溯一条 settled 帧"的量级。
        self._dn_frame_ledger: dict[str, tuple[float, ...]] = {}
        self._dn_frame_order: deque[str] = deque()
        # §V：逐条落账的"这一条用的输入帧是谁"（有界；只在声明时写入）。
        self._dn_task_frame_rows: deque[dict[str, Any]] = deque(
            maxlen=MAX_EVIDENCE_WINDOW)
        self._dn_task_frame_refusals: dict[str, int] = {}
        self._dn_task_frame_report: dict[str, Any] = {}
        # §V：最近一条证据的帧对齐事实（写耐久证据池用；未声明时恒为 None）。
        self._dn_last_task_frame_row: dict[str, Any] | None = None
        # §AD：**时间线**（只在声明时写入；未声明时下面三件恒为空 ⇒ 逐位不变）。
        #   * `_dn_timeline_sink_index`：耐久汇聚处记录下标 → 时间线序号（有界，
        #     上界 = 已声明的 MAX_EVIDENCE_WINDOW；**不新增数值**）。它让"帧自报的
        #     判定记录下标"能被映射到**时间线**上的一条位置；
        #   * `_dn_last_timeline_row`：最近一条证据的时间线事实（写耐久池用）；
        #   * `_dn_timeline_lags`：逐条的 `frame_verdict_lag`（只读账）。
        self._dn_timeline_sink_index: dict[int, int] = {}
        self._dn_last_timeline_row: dict[str, Any] | None = None
        self._dn_timeline_lags: deque[int | None] = deque(
            maxlen=MAX_EVIDENCE_WINDOW)
        self._dn_timeline_refusals: dict[str, int] = {}
        self._dn_timeline_readback_calls: int = 0
        # §AE：对象身份的**只读**逐轮落账（只在声明时写入；未声明时下面这些恒为空，
        # 因此任何报告里都不出现）。三条判据（同一性 / 可分性 / 不漂移）在这里有
        # **在线版本**：题内容身份 → 令牌、令牌 → 规范块、以及三个计数。
        self._dn_object_identity_digest_tokens: dict[str, str] = {}
        self._dn_object_identity_token_blocks: dict[str, str] = {}
        self._dn_object_identity_refusals: dict[str, int] = {}
        self._dn_object_identity_items: int = 0
        self._dn_object_identity_tokens_present: int = 0
        self._dn_object_identity_conflicts: int = 0
        self._dn_object_identity_collisions: int = 0
        self._dn_object_identity_drifts: int = 0
        self._dn_growth_cycles = 0
        self._dn_growth_last_holdout: dict[str, Any] | None = None
        self._dn_evidence_clock = 0
        # 触发计数（本轮修复②）：自上一次生长周期触发以来新接纳的证据条数。它必须
        # 跨重启连续，因此每个检查点都随控制态窗口持久化，boot 时由
        # `_dn_trigger_counter_reconciliation` 从持久化窗口 + 窗口之后新恢复出来的
        # 证据条数重建；重建报告（依据/保存值/追加值/结果）随运行摘要可读。
        self._dn_evidence_since_cycle = 0
        self._dn_trigger_counter_report: dict[str, Any] = {
            "status": "NOT-ATTEMPTED",
            "reason": "dn growth has not been started yet",
            "saved": None, "appended": None, "restored": None,
            "period": self._dn_growth_period, "window_schema": None,
            "basis": None,
        }
        # Running-checkpoint window cache: the window is serialized only when
        # its cheap change stamp moves, so the hot transition path does not
        # re-serialize the full control state on every checkpoint.
        self._dn_window_cache: dict[str, Any] | None = None
        self._dn_window_stamp: tuple[Any, ...] | None = None
        self._dn_control_restore = "not-started"
        self._dn_evidence_recovery_report: dict[str, Any] = {
            "status": "NOT_ATTEMPTED",
            "selected": 0,
            "skipped_missing_event": 0,
            "skipped_invalid_time": 0,
        }
        # -- 退化预检（T18）：生长自己的只读判定，跑在**生长侧**线程上 -----------
        # 为什么不能留在转移线程：实测 400 步里每一条转移都在转移线程上付
        # `paired_degradation`（87.6 ms/条，含一次 `graph.from_snapshot`），
        # 合计 48.4 s（占进程 CPU 8.7%），把"观察→结算→生长"这条链的每一环都
        # 拉长。预检本身是**只读**判定，它的唯一效果是"请求一轮生长"；因此它
        # 与生长轮一样属于生长侧，不该占用实时循环。
        # 因果绑定没有变：它拿的是**同一把** `_dn_graph_lock`、同一张图、同一段
        # 真实证据窗口、同一个 `degraded()` 判定；真正的回退动作仍然只发生在
        # 生长轮里。信号会被合并（合并量如实计数），绝不静默丢弃。
        self._dn_precheck_thread: Thread | None = None
        self._dn_precheck_wakeup = Event()
        self._dn_precheck_stop = Event()
        self._dn_precheck_state = Lock()
        self._dn_precheck_signals = 0
        self._dn_precheck_evaluations = 0
        self._dn_precheck_requests = 0
        self._dn_precheck_paced = 0
        # 预检**不可用**的次数（本轮 §B）：检查点 v3 只为回滚目标留完整图，重启 +
        # 回退之后新的回滚目标没有随文件带来的图 ⇒ 配对退化预检测不了。如实计数并
        # 进运行摘要，绝不把"测不了"混进"没退化"。
        self._dn_precheck_unavailable = 0
        self._dn_precheck_errors: list[str] = []
        self._dn_precheck_last_error: str | None = None
        # 主体检查点的元数据缓存（见 `_active_subject_metadata`）：每次检查点都
        # 重新读盘并解析 19 MB 检查点，只为取 4 KB 元数据，实测 1.39 s/次。
        self._subject_metadata_stamp: tuple[int, int, int] | None = None
        self._subject_metadata_cache: dict[str, Any] = {}
        self._subject_metadata_reads = 0
        self._dn_reference_values: Mapping[str, float] | None = None
        self._dn_reference_action: str | None = None
        # 参数级动作意图（本轮）：真实转移的 action_type + parameters，供 DN 前向
        # 参照与重启审计；空表达"这条转移没有声明参数"（不伪造）。
        self._dn_reference_action_type: str | None = None
        self._dn_reference_parameters: Mapping[str, Any] | None = None
        # -- 假设竞争（T16） ---------------------------------------------------
        # 每一次真实转移的竞争结算记录（既有事件的负载来源，不是第二套账本）。
        self._competition_records: list[dict[str, Any]] = []
        self._competition_counts: dict[str, int] = {}
        self._prediction_source_counts: dict[str, int] = {}
        self._dn_member_id: str | None = None
        self._dn_member_report: dict[str, Any] = {
            "status": "NOT_ATTEMPTED",
            "reason": "production runtime has not booted yet",
        }
        # -- DN 逐维命名契约（T33） -------------------------------------------
        # 运行时实例上**实际使用**的维序的契约报告。boot 之前只有"声明契约"，
        # 因此 `runtime_instance_verified` 为 False —— 不把默认参数当成事实。
        self._dimension_contract: dict[str, Any] = dict(
            dimension_contract_report((), expected=self._observation_dimensions))
        self._dimension_contract.update({
            "runtime_instance_verified": False,
            "runtime_instance_source": "not-attached-yet",
            "structural_check": "PENDING",
            "structural_check_detail": (
                "no dn hypothesis binding instance has been registered yet; only "
                "the declared contract is reported, never a default argument"),
        })
        # 上一次运行留给本次检查点的契约声明（旧口径识别用）：旧检查点里旧口径的
        # DN 残差统计不得当作当前证据。
        self._previous_dimension_contract: dict[str, Any] | None = None
        self._dn_residual_caliber: dict[str, Any] = {
            "status": "NOT_EVALUATED",
            "reason": "boot has not reached the dn hypothesis member attach step",
        }
        # 上一次派发的授权判定与器官回执（既有事件的负载来源；只记录，不参与派发）。
        # 用 FIFO 队列做 1:1 归属：每一次**被派发接受**的动作压入一条记录，随后由它
        # 触发的那次转移结算时取走（见 `_action_authorization_for`）。
        self._pending_action_authorizations: list[dict[str, Any]] = []
        self._action_authorization_dropped = 0
        self._action_authorization_sequence = 0
        self._subject_generation = restored_subject.generation
        # -- 候选动作评分链（T31 / L1：**只评分、不派发**） ---------------------
        # 逐决策的评分记录（既有事件的负载来源，不是第二套账本）。有界保留，
        # 以免长跑时内存随决策数增长；写进事件的记录与它逐字段相同。
        self._action_scoring_records: deque[dict[str, Any]] = deque(maxlen=4096)
        self._action_scoring_counts: dict[str, int] = {}
        self._action_scoring_last: dict[str, Any] | None = None
        # 候选动作的成员预测缓存：键 = (观察身份, 图 revision)。观察只在真实转移
        # 之后改变，因此 DN 前向只在观察变化时付一次，而不是每个决策都付。
        self._action_scoring_prediction_cache: dict[Any, Any] = {}
        self._action_scoring_prediction_cache_hits = 0
        self._action_scoring_prediction_cache_misses = 0
        # 只读的 DN 前向绑定（候选动作评分专用）：参数仍留在 DN 里，本对象不持有
        # 任何权重/基/学习率，也不提交任何图变异。
        self._action_scoring_dn_binding: DNHypothesisBinding | None = None
        self._action_scoring_dn_binding_subgraph_id: int | None = None
        # 评分链那个绑定实例自己的契约报告（与竞争绑定分别核验，互不掩盖）。
        self._action_scoring_contract: dict[str, Any] | None = None
        self._action_scoring_dn_forwards = 0
        self._action_scoring_dn_abstains = 0
        self._action_scoring_errors: list[str] = []
        # 派发时刻观察流的游标（身体已经交出的最新一帧的到达序号）。它是动作
        # 后果的**因果下界对象**：动作后证据必须严格晚于它，而不是只比本运行时
        # 缓存的动作前帧新。绑定到那一次派发的 action_id，转移结算时逐字核对。
        self._dispatch_capture_cut: dict[str, Any] | None = None
        # 触发本次转移的那一次派发所对应的评分记录（转移事件引用它）。
        self._pending_action_scoring: dict[str, Any] | None = None
        self._transition_action_scoring: dict[str, Any] | None = None
        self._last_scored_requested_action: str | None = None
        self._subject_metadata: dict[str, Any] = dict(restored_subject.metadata)
        # This is the last human-reference assessment written for the subject.
        # It is evidence metadata, never a replacement for the causal episode
        # chain.  Keeping it on the runtime prevents a later derived flush
        # from silently replacing a completed assessment with the default one.
        self._human_learning_assessment: HumanLearningAssessment | None = None
        language_state = self._subject_metadata.get("internal_language")
        try:
            self._language = (InternalLanguageCore.from_dict(language_state)
                              if isinstance(language_state, dict) else InternalLanguageCore())
        except (TypeError, ValueError, KeyError):
            self._language = InternalLanguageCore()
        # Cross-environment identity index; P1 remains the lifecycle authority.
        # 失败闭合：根上已有环境账本、却没有持久主体身份清单时，绝不新建一个
        # 身份把这些账本改挂到"第二个主体"上（那正是主体身份分叉）；缺清单就
        # 拒绝启动并写明根上还有哪些账户。全新根（无账户）照常由首次 boot 建立
        # 身份清单。
        existing_accounts = discover_ledger_accounts(config.data_root).accounts
        identity_manifest = config.data_root / "subject" / "identity.json"
        if existing_accounts and not identity_manifest.exists():
            raise RuntimeError(
                "data root carries environment ledger accounts "
                f"({[account.namespace for account in existing_accounts]!r}) but no "
                f"subject identity manifest at {identity_manifest}; refusing to "
                "attribute existing ledgers to a new subject identity")
        self._subject_boundary = SubjectLedgerBoundary(config.data_root)
        # 本根上属于同一主体的环境账本清单（boot 时快照；见 boot()）。
        self._ledger_account_inventory: dict[str, Any] | None = None
        # 独立验证**规则**完全在适配器一侧；主体核心只接收验证结果。
        self.ledger: PredictionLifecycleLedger | None = None
        self.governed_memory: GovernedMemoryStore | None = None
        # T28：治理记忆归档声明的**最后已知快照**。收尾会先关闭归档再落最后一份
        # 检查点，因此声明必须在关闭之前取好；否则检查点会把"已关闭"写成
        # "没有归档"，重启时就失去可校验的归档头。
        self._governed_memory_declaration: dict[str, Any] | None = None
        self.controller: Any = None
        # 通用观察器的**实现**由适配器声明（感觉器官实现，不是环境规则）；
        # 未声明时按登记表取唯一的通用实现，取不到就失败闭合（不伪造帧）。
        self.visual_organ = PersistentVisualOrgan(
            target_hz=config.observer_hz,
            buffer_size=config.observer_buffer_size,
            observer_factory=descriptor.frame_observer_factory,
        )
        self.organ_registry = OrganRegistry(
            session_id=config.session_id,
            environment_id=self.environment_id,
            generation=config.generation,
        )
        # 器官声明来自适配器：主体核心只登记它声明的东西，不猜测任何器官。
        for spec in descriptor.organ_specs:
            self.organ_registry.register(
                spec.organ_id, kind=spec.kind, modality=spec.modality,
                permission_scope=spec.permission_scope,
                capabilities=spec.capabilities,
                parameter_schema=dict(spec.parameter_schema),
                target_scope=dict(spec.target_scope),
            )
        self.control_plane = ControlPlane(
            registry=self.organ_registry,
            lifecycle=self,
            conversation_path=config.data_root / "control" / "conversation.jsonl",
        )
        self._pending: PredictionIdentity | None = None
        self._last_frame_id: str | None = None
        self._last_frame: FrameSampleView | None = None
        # 身体**声明**的目标身份（`descriptor.target_scope` 推导；一轮运行内恒定）。
        # 未声明时缓存的就是"未声明"结论与稳定原因，绝不退化成常量身份。
        self._target_identity: TargetIdentityResolution | None = None
        self._target_identity_reported = False
        # 本运行时写入事件时间戳时共用的严格单调因果键（见 `_causal_clock_ns`）。
        self._causal_chain_mono_ns = 0
        # 动作后观察的有界等待必须覆盖环境自身的移动周期：观察窗口短于移动
        # 周期时，绝大多数"动作后观察"都发生在动作生效之前（见
        # docs/architecture/决定性根因-观察等待短于移动周期-20260909.md）。
        # 窗口**由声明事实推导**（描述符声明的移动周期、观察器器官声明的活跃
        # 节奏、配置声明的观察目标），显式传入的 effect_wait_seconds 只能把它
        # **加长**，不能把它压低：真机 `data/live-pilot-13` 的 0.05 s 固定窗口
        # 与 1 Hz 的真实采集节奏不匹配，绝大多数派发因此拿不到动作后帧。
        # 推导逻辑与依据见 `_effect_wait_declaration`。
        self._requested_effect_wait_seconds: float | None = (
            None if effect_wait_seconds is None else float(effect_wait_seconds))
        self._effect_wait_ns = 0
        self._refresh_effect_wait_ns()
        self._effect_poll_seconds = float(effect_poll_seconds)
        self._effect_changed_fraction = float(effect_changed_fraction)
        self._transition_count = 0
        # Full AdaptiveCore checkpoints are intentionally amortized.  The
        # append-only ledger and episode files already make every transition
        # durable; rewriting the multi-megabyte subject envelope on every
        # frame monopolizes the GIL and starves visual analysis.  We force a
        # checkpoint at terminal/shutdown boundaries and at this bounded
        # interval so interrupted runs remain recoverable.
        self._checkpoint_transition_interval = 4
        # T18：检查点的**实际**间隔不再是一个固定数字，而是由它自己实测的代价
        # 推出来的。理由（实测，见 docs/architecture/T18-...md）：工作集写满后
        # 一次检查点要 1.9–3.7 s，而一条转移只要 0.5–1.4 s；固定"每 4 条转移
        # 写一次"意味着检查点吃掉 40–53% 的进程 CPU，观察器被 GIL 饿到
        # capture_p90 63 ms、tier=below_30hz。
        # 规则：检查点消耗的 CPU 不得超过循环自身 CPU 的 `_checkpoint_cost_budget`，
        # 于是 interval ≥ 单次写耗时 /(budget × 单条转移耗时)，下界仍是原来的 4，
        # 上界 64（保证崩溃恢复窗口有界）。所有实际值与节流量都写进运行摘要。
        self._checkpoint_cost_budget = 0.10
        self._checkpoint_max_interval = 64
        self._checkpoint_save_seconds = 0.0
        self._transition_span_seconds = 0.0
        self._checkpoint_writes = 0
        self._checkpoint_skipped = 0
        self._last_checkpoint_transition = 0
        self._last_best_checkpoint_transition = 0
        # §C（2026-09-22）live 路径的检查点节奏声明：
        #   "every-cycle"（默认，逐位等于修复前）= 每个已结算转移都落派生快照；
        #   "measured" = 用**它自己实测代价**推导的间隔（`_effective_checkpoint_
        #   interval()`，与 `run(steps)` 路径逐条同规则）。回退 = 一行声明。
        self._live_checkpoint_cadence = "every-cycle"
        self._live_settled_transitions = 0
        self._live_checkpoint_transition = 0
        self._live_best_checkpoint_transition = 0
        self._transition_started_at = 0.0
        self._episode_paths: list[str] = []
        self._shadow_decisions = 0
        self._last_archived_frame_ns = 0
        self._archive_interval_ns = 500_000_000
        self._visual_pipeline_evented = False
        self._prediction_attempt = 0
        self._last_policy_event_ns = 0
        self._last_policy_event_key: tuple[object, ...] | None = None
        self._last_policy_decision_ns = 0
        self._policy_period_ns = 33_333_333
        self._last_durable_flush_ns = 0
        self._durable_flush_interval_ns = 1_000_000_000
        # T18：派生快照（learner / governed memory / P1 检查点）的实际间隔同样由它
        # 自己实测的代价推出。实测（工作集写满后）：一次 flush 要 2.7 s，而固定
        # "每 1 秒一次"意味着这个工作线程几乎一直在跑，占掉进程 CPU 的 54%，把
        # 观察器压在 20 Hz。规则与主体检查点一致：任何**派生**写占用时间线不得超过
        # `_derived_write_budget_fraction`，于是间隔 ≥ 单次耗时 / budget。
        # 逐条持久化的 WAL / episode / event / 归档不受影响（它们仍是同步写）。
        self._derived_write_budget_fraction = 0.10
        self._durable_flush_max_interval_ns = 60_000_000_000
        self._durable_flush_seconds = 0.0
        self._durable_flush_runs = 0
        self._durable_flush_deferred = 0
        # 只对"读偏斜"这一种可识别、可重读的瞬时条件做有界重试（见
        # `_is_ledger_read_skew`）；次数如实计数，超过上界仍然失败闭合。
        self._derived_flush_read_skew_attempts = 3
        self._derived_flush_read_skew_retries = 0
        # 让**派生写**与转移提交互斥（见 `_durable_flush_once`）：转移提交与
        # `synchronize_durable` 的两次读（ledger_state / WAL）并发时会产生
        # 纯读偏斜。转移启动在这把锁下进行，因此派生写期间不会有新的提交开始。
        self._ledger_quiesce_lock = Lock()
        self._durable_flush_in_ledger = False
        self._derived_flush_quiesce_waits = 0
        self._derived_flush_quiesce_wait_seconds = 0.0
        self._derived_flush_quiesce_stalls = 0
        self._durable_flush_state_lock = Lock()
        self._durable_flush_wakeup = Event()
        self._durable_flush_stop = Event()
        self._durable_flush_thread: Thread | None = None
        self._durable_flush_error: BaseException | None = None
        # A boolean request closes the race where a producer signals the
        # one-shot worker while it is finishing.  Event.set() alone can be
        # consumed just before the worker exits, leaving a derived snapshot
        # (learner/checkpoint/governed memory) stale until the next interval.
        self._durable_flush_pending = False
        # -- 主体检查点的后台写（T26）------------------------------------------
        # 检查点是**派生快照**：逐条证据（WAL/episode/事件/归档）在转移边界上
        # 已经独立持久化。因此把它从主循环里搬到一个专用工作线程上写：
        # 主线程不再被 19 MB 的序列化+落盘占住（实测最长 24.7 s → 时间膨胀），
        # 而写入本身仍然"原子替换 + fsync + 完成后刷新小侧车"。
        # 所有合并/延后都**如实计数**（见 `subject_checkpoint_summary`）。
        self._checkpoint_state_lock = Lock()
        self._checkpoint_wakeup = Event()
        self._checkpoint_stop = Event()
        self._checkpoint_thread: Thread | None = None
        self._checkpoint_error: BaseException | None = None
        # T39：检查点写入**耗尽**的独立账目（不是"重试后成功"的瞬时冲突）。
        # 它只增不减，并随运行末事件与 `subject_checkpoint_summary` 如实可见。
        self._checkpoint_write_failures = 0
        self._last_checkpoint_write_failure: str | None = None
        self._checkpoint_request: dict[str, Any] | None = None
        self._checkpoint_pending = False
        self._checkpoint_in_progress = False
        self._checkpoint_coalesced = 0
        self._checkpoint_pending_at_stop = 0
        self._checkpoint_async_writes = 0
        self._checkpoint_sync_writes = 0
        self._checkpoint_force_waits = 0
        self._checkpoint_force_wait_seconds = 0.0
        # -- §R 阶段 2：声明的"把学习挪出闭环"（**默认关闭**）------------------
        # 未声明时 `_live_offload is None` ⇒ 下面每一个分支都不执行（今天的
        # 行为逐位不变）；声明时闭环节奏里不再有"检查点元数据构建 / 入队 / 等生长
        # 排空 / 等图锁"，它们改在**一个有界的后台延迟线程**上做，并且后台生长的
        # 轮数与秒数有**声明式预算**（超出的请求延后，不丢）。
        self._live_offload = live_learning_offload_declaration()
        self._offload_state_lock = Lock()
        self._offload_wakeup = Event()
        self._offload_stop = Event()
        self._offload_thread: Thread | None = None
        self._offload_pending_verified = False
        self._offload_pending = False
        self._offload_builds = 0
        self._offload_build_seconds = 0.0
        self._offload_build_max_seconds = 0.0
        self._offload_coalesced = 0
        self._offload_failures = 0
        self._offload_last_failure: str | None = None
        self._offload_last_build_transition = 0
        self._offload_loop_settled = 0
        # 后台生长的有界预算占用（每窗口 = `_dn_growth_period` 条新证据）。
        self._offload_growth_window_rounds = 0
        self._offload_growth_window_seconds = 0.0
        self._offload_growth_window_started_seconds = 0.0
        self._offload_growth_windows = 0
        self._offload_growth_deferred = 0
        self._offload_growth_rounds_total = 0
        self._offload_growth_window_max_rounds = 0
        self._offload_growth_window_max_seconds = 0.0
        # 治理记忆耐久同步的有界节拍（声明打开时才有非零值）。
        self._offload_memory_syncs = 0
        self._offload_memory_sync_skipped = 0
        self._offload_memory_sync_seconds = 0.0
        self._offload_memory_sync_max_seconds = 0.0
        self._offload_memory_synced_transition = 0
        self._transition_thread: Thread | None = None
        self._transition_result: tuple[BodyTransition, BaseException | None] | None = None
        self._transition_verified = False
        self._transition_state_lock = Lock()
        self._transition_in_flight = False
        self._stop = Event()
        self._booted = False
        self._shutdown = False
        # 环境选择"等待/退出"而不续局时置位：运行摘要必须如实报告 TERMINAL，
        # 不能把"主体在终局停下来了"记成"跑满了预算"。
        self._terminal_stopped = False
        # Audio organs are opt-in and independently hot-pluggable.  Their
        # device callbacks never run on the visual capture/control thread.
        self._audio_captures: list[Any] = []
        self._audio_providers: dict[str, AudioProvider] = {}
        self._audio_organ_ids: dict[str, str] = {}
        self._audio_events: deque[CanonicalEvent] = deque(maxlen=128)
        self._audio_events_lock = Lock()
        self._audio_stop = Event()
        self._audio_thread: Thread | None = None
        self._multimodal: MultiModalCoordinator | None = None
        # Shared cognition (same object/methods the legacy coordinator uses):
        # precision, novelty, segmenter, schema growth, topology binding,
        # evidence pool and the drive graph live here, not in a parallel
        # LifecycleCoordinator.
        self._cognition = SubjectCognition(
            core=self._subject_core,
            config=self.runtime_config,
            organ_registry=self.organ_registry,
            metadata=self._subject_metadata,
            emit=self._cognition_emit,
            governed_memory_decision=self.governed_memory_decision,
            subject_generation=lambda: self._subject_generation,
            # 显式传入解析后的严格 bool：生产运行的每一个已学状态写入都由这个
            # 对象自己的门控制，而不是逐个调用点冻结。
            learning_enabled=self._learning_enabled,
        )
        self._selector: Callable[[int, AdaptiveCore], Mapping[str, Any] | None] | None = None
        self._continuous_runtime: ContinuousSubjectRuntime | None = None
        self._live_lock = RLock()
        self._resolved_input_intents: dict[str, tuple[str, dict[str, Any]]] = {}
        self._pending_decision_intent: tuple[str, dict[str, Any]] | None = None
        self._last_core_transition: Any = None
        self._run_active = False
        self._audio_observer: Callable[[int], Iterable[Any]] | None = None
        # Read-only per-cycle observability.  Default off: when disabled the live
        # cycle builds no records and behaves byte-for-byte as before.  When an
        # experiment installs an observer (or keeps records) each cycle publishes
        # one JSON-safe record binding before/action/parameters/selection/
        # prediction/authorization/after/verification/error of the *same* causal
        # identity.  It never dispatches, authorizes or grants credit.
        self._cycle_observer: Callable[[Mapping[str, Any]], None] | None = None
        self._live_cycle_records: list[dict[str, Any]] = []
        self._collect_live_cycles = False
        self._cycle_observer_errors = 0
        self._live_cycle_stash: dict[str, Any] = {}
        # 本周期**选择那一刻**捕获的身体声明情境事实（缺省 None：不声明"派发时刻
        # 来源"时从不写入，池条目照旧在写的时候读一次）。
        self._cycle_declared_situation_fact: dict[str, Any] | None = None
        # 最近一次结算里**身体自己声明**的验证元数据（`TransitionEvidence.metadata`
        # 的 JSON 安全副本；没有身体验证器时为空 dict）。证据池条目在写耐久记录时
        # 从它逐字取身体声明的弃答事实（见 `_declared_abstention_fact`）；它不是
        # 任何判定输入，也不跨周期复用（每次 `_process_transition` 开头重置）。
        self._last_environment_verification: dict[str, Any] = {}
        self._last_live_dispatch_report: dict[str, Any] | None = None
        # 最近一次"等待身体签发转移"的**事实**（等了多久/轮询几次/窗口凭什么
        # 声明）：与 `_last_live_dispatch_report` 同级，只记录、不判定。
        self._last_live_transition_wait: dict[str, Any] | None = None
        # Dispatch refusals (a real body answered "nothing was sent"), keyed by
        # the exact action identity, with the body's own reason and a
        # diagnosis-only reason class.  This is the run-summary view of the
        # same facts the durable events carry; it never changes dispatch
        # behavior and never grants credit.
        self._dispatch_rejection_records: list[dict[str, Any]] = []
        self._dispatch_rejection_class_counts: dict[str, int] = {}
        # Live input pacing to the body's own declared limit (see
        # ``live_pacing_delay_seconds``).  These are read-only facts of this
        # runtime's own attempts; they never change the body's policy and never
        # invent a limit when no usable declaration is readable.
        self._live_dispatch_attempts = 0
        self._live_dispatch_accepted = 0
        self._live_dispatch_attempt_times: list[float] = []
        self._live_accepted_dispatch_times: list[float] = []
        self._live_dispatch_intervals: list[float] = []
        self._live_last_accepted_dispatch: float | None = None
        self._live_pacing_state = "not_attempted"
        self._live_pacing_reason = "no_live_dispatch_attempted"
        self._live_pacing_waits = 0
        self._live_pacing_waited_seconds = 0.0
        self._live_pacing_last_wait_seconds = 0.0
        self._live_input_stopped_reason: str | None = None
        self._live_input_stopped_reported = False
        # Explicit, recorded input re-authorization attempts (see
        # ``_ensure_live_dispatch_available``): the runtime's own facts about
        # when it asked the body to re-run the containment checks and what the
        # body answered.  They never widen a policy, never retry a
        # non-recoverable failure, and never grant learning credit.
        self._live_reauthorization_attempts = 0
        self._live_reauthorization_granted = 0
        self._live_reauthorization_refused = 0
        self._live_reauthorization_consecutive_failures = 0
        self._live_reauthorization_last_result: str | None = None
        self._live_reauthorization_last_reason: str | None = None
        self._live_reauthorization_last_detail: str | None = None
        self._live_reauthorization_stopped_reason: str | None = None

    @property
    def descriptor(self) -> BodyDescriptor:
        """本次运行的通用身体描述符（适配器声明，主体核心只读）。"""
        return self._descriptor

    @property
    def core_action_domain(self) -> tuple[str, ...]:
        """The explicitly declared action-type -> ordinal projection (layer T).

        This is the only domain the AdaptiveCore hypotheses, the P1 ledger and
        the governed-memory integer action may use.  It is declared once by the
        core bridge and never derived from a parameter hash.
        """
        return tuple(self._core_bridge.action_domain)

    def _core_action_ordinal(self, action_type: str) -> int | None:
        domain = self._core_bridge.action_domain
        try:
            return domain.index(str(action_type))
        except ValueError:
            return None

    @property
    def subject_core(self) -> AdaptiveCore:
        """Return the shared persistent subject core used by production."""
        return self._subject_core

    @property
    def language(self) -> InternalLanguageCore:
        return self._language

    @property
    def effect_wait_seconds(self) -> float:
        """当前生效的动作后观察等待时长（秒）。"""
        return self._effect_wait_ns / 1_000_000_000

    @property
    def effect_changed_fraction(self) -> float:
        """画面变化判定阈值，与 lifecycle.py 的验证门槛同义。"""
        return self._effect_changed_fraction

    def submit_text_event(self, event: CanonicalEvent) -> None:
        """接收一条真实文字事件，身份判定与视觉/动作通道**同一来源**。

        文字通道原先写死桌面环境标签，与视觉/动作通道（都按描述符声明的
        `environment_id` 判定）不一致：在非桌面环境上真实文字事件会被错误拒绝。
        现在三条通道用同一个身份：本次运行描述符声明的 `self.environment_id`
        （主体层不出现任何环境名）。
        """
        if not isinstance(event, CanonicalEvent) or event.modality is not Modality.TEXT:
            raise TypeError("submit_text_event requires a canonical TEXT event")
        if (event.session_id != self.config.session_id
                or event.environment_id != self.environment_id):
            raise ValueError("text event scope does not match production subject")
        observation = self._language.observe(event, context_refs=(event.event_id,))
        if observation is not None:
            self._subject_metadata["internal_language"] = self._language.to_dict()
            self.events.persist(event)
            # 低频、显式的真实文字事件：调用方返回后应当能读到它，强制落盘。
            self._save_subject_state(force=True)

    def express_language(self, cue: str | None = None, *, limit: int = 24) -> str | None:
        return self._language.express(cue, limit=limit)

    @property
    def subject_store(self) -> SubjectStateStore:
        """Return the active/best store shared with the lifecycle runtime."""
        return self._subject_store

    @property
    def subject_retention(self) -> SubjectRetention:
        """Return the resolved retention state of the shared subject core."""
        return self._subject_retention

    def subject_retention_report(self) -> dict[str, Any]:
        """Return the live retention diagnostics (working set + archive)."""
        status = self._subject_core.archive_status()
        return {
            **self._subject_retention.to_dict(),
            "working_set": dict(status["working_set"]),
            "archive_open": bool(status["archive_open"]),
            "archived_records": int(status["archived_records"]),
            "archived_head_sha256": status["archived_head_sha256"],
        }

    def _retention_failure_report(self, error: BaseException) -> str:
        """Record one durable-archive failure and return a diagnosable line.

        The archive law is fail-closed: the write is refused and nothing is
        dropped, so the subject must stop instead of continuing without
        retention.  The failure is also written to the append-only event store
        as its own auditable event; when even that write fails (for example a
        full disk) the failure is reported instead of being swallowed.
        """
        event_id: str | None = None
        event_error: str | None = None
        try:
            event = self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="subject_retention_failure",
                payload={
                    "kind": "durable_archive_unavailable",
                    "archive_path": self._subject_core.archive_path,
                    "max_history": self._subject_core.max_history,
                    "cause": f"{type(error).__name__}: {error}",
                    "evidence_preserved": True,
                    "action": "refuse_write_and_stop",
                    "transition_count": self._transition_count,
                },
            )
            event_id = event.event_id
        except Exception as exc:  # 归档已不可用：事件写入失败必须如实上报
            event_error = f"{type(exc).__name__}: {exc}"
        return retention_failure_message(
            error, path=self._subject_core.archive_path,
            event_id=event_id, event_error=event_error)

    @property
    def subject_ledger_boundary(self) -> SubjectLedgerBoundary:
        """Return the durable identity join for all environment ledgers."""
        return self._subject_boundary

    @property
    def core_bridge(self) -> AdaptiveCoreTransitionBridge:
        """Return the sole bridge from production evidence into the subject."""
        return self._core_bridge

    # -- DN 计算子图（真实读取路径） -------------------------------------------
    @property
    def dn_subgraph(self) -> ComputeSubgraph | None:
        """已打开的生产 DN 计算子图；打开失败或未 boot 时为 None。"""
        return self._dn_subgraph

    @property
    def dn_open_report(self) -> dict[str, Any]:
        """计算子图的打开/恢复/失败闭合报告（可审计，不含任何预测数值）。"""
        return dict(self._dn_open_report)

    @property
    def dn_reference_transition(self) -> dict[str, Any] | None:
        """最近一次**真实**转移的 DN 前向参照（观察值 + 动作）。

        生长的"同一输入"必须来自真实观测，不能是伪造的探针；没有真实转移之前
        返回 None（此时生长会被如实拒绝）。
        """
        if self._dn_reference_values is None or self._dn_reference_action is None:
            return None
        return {"action": self._dn_reference_action,
                "action_type": self._dn_reference_action_type,
                "parameters": (None if self._dn_reference_parameters is None
                               else dict(self._dn_reference_parameters)),
                "values": dict(self._dn_reference_values)}

    def _dn_reference_forward(self, inputs: Sequence[float]):
        """在最近真实参照转移上做一次 DN 前向（按当前动作编码合同）。

        显式参数编码下必须拿到该转移的 action_type + parameters；拿不到就返回
        ``None``（如实弃权），绝不用动作名回退成内容哈希。
        """
        if self._dn_subgraph is None:
            return None
        if self._dn_subgraph.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            if self._dn_reference_action_type is None:
                return None
            return self._dn_subgraph.predict_with_parameters(
                inputs, self._dn_reference_action_type,
                {} if self._dn_reference_parameters is None
                else self._dn_reference_parameters)
        return self._dn_subgraph.predict_with_action(inputs, self._dn_reference_action)

    def dn_compute_shape(self) -> SubgraphShape:
        """生产 DN 计算子图的形状（唯一权威定义，按运行时观察维度动态取值）。

        选值理由（最小满足构造校验，不做任何调参）：

        - ``input_dim = output_dim = len(OBSERVATION_DIMENSIONS)``：DN 必须看到
          每一个观察维，也必须能给出每一维的预测，否则误差口径与加性表不可比
          （维度随 `observation_encoding` 变化自动跟随，不硬编码）；
        - ``input_channels = 1``：输入通道最小取值。因为 ``input_dim`` 与观察
          维数 1:1，`dn_input_vector` 不会把多个观察维平均进同一个输入位；
        - ``hidden_width = input_dim + action_channels``：构造校验要求
          ``hidden_width >= input_dim + action_channels``，取等号；
        - ``hidden_layers = 1``：构造校验要求至少一层，取最小值；
        - ``hidden_channels = output_channels = output_dim``：每个预测维拥有自己
          的输出节点，而校验要求 ``output_channels <= hidden_channels``，取等号；
        - ``action_channels = len(action_domain)``：内容哈希编码下动作码维数等于
          动作域大小；显式参数编码下则等于**声明参数布局的宽度**（见
          `_dn_action_schema`）。
        - ``output_readout = config.dn_output_readout``：读数模式**必须显式取自配置**
          （默认修复前的 ``clamped-basis``），绝不在这里写死，也绝不"自动选择"。
        - ``action_encoding = config.dn_action_encoding``：动作编码合同同样**必须
          显式取自配置**（默认修复前的内容哈希码）。声明参数编码时布局由挂载 body
          的器官参数 schema 决定；声明不全即失败闭合（`_open_dn_read_path` 记录
          FAILED_CLOSED，DN 不接入），绝不退回内容哈希。
        """
        observation_width = len(self._observation_dimensions)
        if self.config.dn_action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            schema = self._dn_action_schema()
            action_channels = schema.width
            return SubgraphShape(
                input_dim=observation_width,
                hidden_width=observation_width + action_channels,
                hidden_layers=1,
                output_dim=observation_width,
                input_channels=1,
                hidden_channels=observation_width,
                output_channels=observation_width,
                action_channels=action_channels,
                output_readout=self.config.dn_output_readout,
                action_encoding=ACTION_ENCODING_DECLARED_SCHEMA,
                action_schema=schema,
            )
        action_channels = len(self._core_bridge.action_domain)
        return SubgraphShape(
            input_dim=observation_width,
            hidden_width=observation_width + action_channels,
            hidden_layers=1,
            output_dim=observation_width,
            input_channels=1,
            hidden_channels=observation_width,
            output_channels=observation_width,
            action_channels=action_channels,
            output_readout=self.config.dn_output_readout,
        )

    def _declared_action_identity_keys(self) -> tuple[str, ...] | None:
        """本次运行是否用**声明的参数级动作身份**建键（全可枚举时），否则 None。

        一个**显式声明为空参数**的动作（body 的 ``parameter_schema`` 里给了空映射）
        是"这个动作没有参数"的声明：它恰好有一个身份（空参数集），因此同样可枚举。
        没有任何声明的动作仍然失败闭合（返回 None，不补一个空布局）。
        """
        if self.config.dn_action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
            return None
        declared_domain = getattr(self.descriptor, "action_domain", None)
        if not isinstance(declared_domain, tuple) or not declared_domain:
            return None
        spec = self.descriptor.organ(self.descriptor.input_organ_id)
        declaration = getattr(spec, "parameter_schema", None)
        if not isinstance(declaration, Mapping) or not declaration:
            return None
        keys: list[str] = []
        for action_type in declared_domain:
            parameters = declaration.get(str(action_type))
            if not isinstance(parameters, Mapping):
                return None
            names = [name for name in parameters if name != "kind"]
            combinations: list[dict[str, Any]] = [{}]
            for name in names:
                declared = parameters.get(name)
                if not isinstance(declared, Mapping):
                    return None
                values = declared.get("values")
                if values is None:
                    values = declared.get("choices")
                if not isinstance(values, (list, tuple)) or not values:
                    return None
                combinations = [dict(item, **{name: value})
                                for item in combinations for value in values]
                if len(combinations) > 256:
                    return None
            if not combinations:
                return None
            for intent in combinations:
                keys.append("p:" + action_digest_of(str(action_type), dict(intent)))
        if not keys or len(set(keys)) != len(keys):
            return None
        return tuple(sorted(keys))

    def _declared_action_identity_intents(self) -> dict[
            str, tuple[str, dict[str, Any]]]:
        """`{身份键: (动作类型, 参数)}`——与 `_declared_action_identity_keys` 同一份
        枚举（含显式声明的零参数动作），供 DN 绑定把自己的动作码翻出来（主体按身份
        提问时不再弃权）。"""
        intents: dict[str, tuple[str, dict[str, Any]]] = {}
        if self.config.dn_action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
            return intents
        declared_domain = getattr(self.descriptor, "action_domain", None)
        if not isinstance(declared_domain, tuple) or not declared_domain:
            return intents
        spec = self.descriptor.organ(self.descriptor.input_organ_id)
        declaration = getattr(spec, "parameter_schema", None)
        if not isinstance(declaration, Mapping) or not declaration:
            return intents
        for action_type in declared_domain:
            parameters = declaration.get(str(action_type))
            if not isinstance(parameters, Mapping):
                return {}
            names = [name for name in parameters if name != "kind"]
            combinations: list[dict[str, Any]] = [{}]
            for name in names:
                declared = parameters.get(name)
                if not isinstance(declared, Mapping):
                    return {}
                values = declared.get("values")
                if values is None:
                    values = declared.get("choices")
                if not isinstance(values, (list, tuple)) or not values:
                    return {}
                combinations = [dict(item, **{name: value})
                                for item in combinations for value in values]
                if len(combinations) > 256:
                    return {}
            for intent in combinations:
                key = "p:" + action_digest_of(str(action_type), dict(intent))
                intents[key] = (str(action_type), dict(intent))
        return intents

    def _live_action_identity_key(
        self, action_type: str, parameters: Mapping[str, Any] | None,
    ) -> str | None:
        """本次运行里这一次动作的**声明参数身份**键（不用身份键时为 None）。"""
        keys = getattr(self, "_declared_identity_keys", None)
        if keys is None or parameters is None:
            return None
        name = str(action_type)
        if name not in getattr(self, "_declared_identity_action_types", ()):
            return None
        key = "p:" + action_digest_of(name, dict(parameters))
        return key if key in keys else None

    def _dn_action_schema(self) -> ActionParameterSchema:
        """从挂载 body 的**声明**构建动作参数编码布局（显式参数编码模式）。

        schema 来自描述符的输入器官 ``parameter_schema``（纯数据，body 自己声明），
        主体层不认识任何具体参数名或环境规则。任一动作域成员缺少声明、声明格式非法
        时抛错——由 `_open_dn_read_path` 失败闭合，绝不用空布局或内容哈希顶替。
        """
        spec = self.descriptor.organ(self.descriptor.input_organ_id)
        declaration = spec.parameter_schema if isinstance(
            getattr(spec, "parameter_schema", None), Mapping) else {}
        if not declaration:
            raise ActionParameterError(
                "the attached body declares no action parameter schema; the "
                "parameter encoding contract cannot be built and the content-hash "
                "contract is not silently substituted")
        return ActionParameterSchema.from_declaration(
            tuple(self._core_bridge.action_domain), declaration)

    def _dn_genesis_evidence_refs(self) -> tuple[str, str]:
        """创世证据引用：两条**真实、独立、内容可核验**的持久身份。

        1. P1 账本 id（本次运行的数据根在账本里的持久身份）；
        2. P1 检查点文件的 sha256 内容摘要（磁盘上真实存在的字节）。

        这里**不**声称创世结构是从数据里学出来的：计算子图的创世结构是**结构
        先验**，它的证据是"主体在什么持久身份下诞生了这条结构"，而不是"这条结构
        被数据支持"。权重生长才需要支持/反例/保留集证据（见 `grow_dn_read_path`）。
        不使用壁钟、不使用随机数、不针对任何环境名或设备名。
        """
        ledger_id = (
            self.ledger.ledger_id if self.ledger is not None
            else f"xiaomeng:{self.environment_id}:{self.config.data_root.resolve()}"
        )
        if self.checkpoint_path.exists():
            digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        else:
            digest = hashlib.sha256(f"p1-ledger:{ledger_id}".encode("utf-8")).hexdigest()
        return f"p1-ledger:{ledger_id}", f"p1-checkpoint-sha256:{digest}"

    def _warm_device_validation(self) -> dict[str, Any]:
        """T27：在 boot 阶段预触**每进程一次**的设备校验（见 §测量窗口定义）。

        只做"让驱动先热起来"这一件事：调用的是与观察侧创建加速跟踪器**完全相同**
        的 `BackendProbe().probe()` 路径（设备选择逻辑属于模态层，主体层不点名
        任何设备或后端），**不缓存任何校验结论、不跳过任何检查**。超时/异常都
        不影响启动，如实记录进 `boot_cost_summary()`。
        """
        started = time.perf_counter()
        try:
            from xiaomeng.modalities.vision.device_runtime import warm_device_validation
            report = warm_device_validation(timeout=self._device_warmup_timeout)
        except Exception as exc:  # 设备预热失败绝不阻断启动（失败闭合）
            report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        elapsed = time.perf_counter() - started
        report = dict(report)
        report["wall_seconds"] = elapsed
        self._device_warmup_report = report
        self._boot_timings["device_validation_seconds"] = elapsed
        return report

    # -- §C 只读分相计时（不改任何门；见 runtime/phase_timing.py） -------------

    def _observe_phase(self, name: str, seconds: float) -> float:
        """记一次相位耗时（只读）。任何时钟异常都不影响调用方。"""
        try:
            return self._phase_timing.observe(name, seconds)
        except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
            return 0.0

    def _cycle_phase(self, name: str, seconds: float) -> float:
        """把一次相位耗时同时记进全局累加器与**本周期**的分相记录。"""
        self._observe_phase(name, seconds)
        record = self._cycle_phase_record
        if record is not None:
            record[name] = float(seconds)
        return seconds

    def _cycle_phase_pair(self, name: str, seconds: float,
                          cpu_seconds: float) -> float:
        """§R 第 17 条只读并列账：同一条周期样本同时记墙钟秒与 CPU 秒。

        `time.process_time()` 是**本进程所有线程**的 CPU 秒（含后台生长与检查点
        线程），因此"墙钟 − CPU"直接给出"这一段被别人抢走/在等"的量级；两个数
        并列写进既有分相记录（键 `name` 与 `name  + ".cpu"`），供报告分辨
        "自己变重"与"被抢 GIL"。只读，不参与任何判定。
        """
        self._observe_phase(name, seconds)
        try:
            self._observe_phase(f"{name}.cpu", cpu_seconds)
        except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
            pass
        record = self._cycle_phase_record
        if record is not None:
            record[name] = float(seconds)
            record[f"{name}.cpu"] = float(cpu_seconds)
        return seconds

    def phase_timing_summary(self) -> dict[str, Any]:
        """本次运行的分相计时只读视图（运行摘要的一节，可复算）。"""
        return self._phase_timing.summary()

    def boot_cost_summary(self) -> dict[str, Any]:
        """启动成本单独列（T27）：设备校验 / 创世 / 首次状态加载。"""
        return {
            "state_load_seconds": self._boot_timings.get("state_load_seconds"),
            "dn_genesis_seconds": self._boot_timings.get("dn_genesis_seconds"),
            "device_validation_seconds": self._boot_timings.get(
                "device_validation_seconds"),
            "device_validation": dict(self._device_warmup_report),
            "window_definition": (
                "稳态连续性测量窗口从 boot 完成之后开始；boot 阶段的一次性事件"
                "（设备校验 / 创世 / 首次状态加载）不计入运行期停顿，但必须单独报"
                "（见 docs/architecture/T27-尾延迟收尾与测量窗口定义-20260909.md）"),
        }

    def _open_dn_read_path(self) -> None:
        """打开（恢复或创世）DN 计算子图，并把它接进生产主链。

        失败闭合：任何异常都只被记录，绝不抛给主链；子图保持 None，于是每一次
        转移都如实记为 ``dn-not-attached``，既有加性表路径照常工作。
        """
        shape = self.dn_compute_shape()
        path = compute_graph_path(self.config.data_root)
        evidence_refs = self._dn_genesis_evidence_refs()
        recovering = path.exists()
        # 观察编码合同**按环境**声明：把本次运行声明的编码身份按本运行的环境写进
        # 前向契约记录，并在打开既有根时只核对**本环境**的条目（同环境不一致即
        # 失败闭合，绝不混用两种观察单位；不同环境各自的编码允许不同——这是"一个
        # 主体跨多个环境"的前提）。未声明观察编码的身体（既有视觉路径）身份为
        # None：既有根的记录里没有这一项，两侧都为 None，行为逐位不变。
        declared_encoding = getattr(self, "_observation_encoding", None)
        observation_identity = (
            None if declared_encoding is None
            else declaration_identity(declared_encoding))
        subgraph = ComputeSubgraph(
            subject_id=self._subject_core.core_id, shape=shape, path=path,
            environment_id=self.environment_id,
            observation_encoding=observation_identity)
        try:
            pending = path.parent / "graph.genesis.pending.json"
            if pending.exists():
                raise RuntimeError("incomplete genesis publication; automatic recovery refused")
            if not recovering:
                persist_genesis_snapshot(pending, {
                    "schema": "dn-genesis-pending-v1",
                    "subject_id": self._subject_core.core_id,
                    "session_id": self.config.session_id})
            graph = subgraph.open(evidence_refs=evidence_refs)
            snapshot = graph.snapshot()
            snapshot_hash = snapshot.snapshot_hash
            if not recovering:
                policy = self.config.dn_action_consequence_policy
                persist_genesis_snapshot(path.parent / "graph.genesis.json", {
                    "schema": "dn-subject-genesis-v1",
                    "subject_id": self._subject_core.core_id,
                    "session_id": self.config.session_id,
                    "environment_id": self.environment_id,
                    "snapshot": snapshot.as_dict(),
                    "graph_hash": snapshot_hash,
                    "graph_revision": snapshot.revision,
                    "shape": shape.to_dict(),
                    "action_encoding": shape.action_encoding,
                    "action_consequence_policy": None if policy is None else policy.to_dict(),
                    "evidence_refs": list(evidence_refs),
                })
                pending.unlink()
                from xiaomeng.core.p1_ledger_wal import fsync_directory
                if not fsync_directory(pending):
                    raise OSError("genesis completion durability unconfirmed")
        except Exception as exc:  # noqa: BLE001 - 失败闭合，绝不伪造 DN 预测
            self._dn_subgraph = None
            self._core_bridge.attach_dn_subgraph(None)
            self._dn_open_report = {
                "status": "FAILED_CLOSED",
                "path": str(path),
                "shape": shape.to_dict(),
                "action_encoding": shape.action_encoding,
                "action_schema_digest": (None if shape.action_schema is None
                                         else shape.action_schema.digest()),
                "recovering": recovering,
                "evidence_refs": list(evidence_refs),
                "observation_encoding": observation_identity,
                # 本根**各环境**的观察编码身份与来源（本次声明/既有记录），只读、
                # 读不出就如实标 unavailable：boot 与运行摘要因此能直接回答"这个
                # 根上每个环境各自用哪个观察单位"。
                "observation_encodings": _observation_encodings_report(subgraph),
                # 声明了动作参数身份坐标时，把**同一份声明**写进 boot 报告（未声明
                # 时这个键根本不出现：旧路径的 boot 记录逐字节不变）。
                **_declared_identity_coordinates_report(shape),
                "error": f"{type(exc).__name__}: {exc}",
                "diagnostic": (
                    "dn-not-attached: compute subgraph could not be opened; the "
                    "existing additive-table path continues and no DN prediction "
                    "is fabricated"),
            }
            return
        self._dn_subgraph = subgraph
        self._core_bridge.attach_dn_subgraph(subgraph)
        self._dn_open_report = {
            "status": "RESTORED" if recovering else "GENESIS",
            "path": str(path),
            "shape": shape.to_dict(),
            "action_encoding": shape.action_encoding,
            "action_schema_digest": (None if shape.action_schema is None
                                     else shape.action_schema.digest()),
            # 本图输入所在的观察合同身份（未声明观察编码时为 None）：boot 事件与
            # 运行摘要因此能直接回答"这张图是按哪条编码长出来的"。
            "observation_encoding": observation_identity,
            # 本根**各环境**的观察编码身份与来源（本次声明/既有记录）：同一根上
            # 不同环境用不同编码是允许的，且必须可审计。
            "observation_encodings": _observation_encodings_report(subgraph),
            # 声明了动作参数身份坐标时，把**同一份声明**（名字/公式/值域/域外取值/
            # 缺失规则）写进 boot 报告；未声明时这个键根本不出现，boot 记录逐字节
            # 与今天相同。
            **_declared_identity_coordinates_report(shape),
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "revision": graph.revision,
            "snapshot_hash": snapshot_hash,
            "evidence_refs": list(evidence_refs),
        }

    def _align_generic_hypothesis_domain(self) -> None:
        """把**通用**假设集合的动作域对齐到运行时真正使用的动作下标。

        只重建集合 id 为 `generic-observation-transition-set` 的集合（其它来源的
        假设集合原样不动），并保留既有成员 belief。理由：竞争要用**真实动作**结算，
        而 `propose_probe(action=...)` 只接受集合自身动作域内的动作；DN 成员的动作码
        也按同一个下标域编码。对齐后成员集合与动作域仍由既有校验把关。
        """
        current = self._subject_core.read_hypotheses()
        if current is None or current.set_id != "generic-observation-transition-set":
            return
        declared_identity_keys = getattr(self, "_declared_identity_keys", None)
        domain = tuple(range(len(self._core_bridge.action_domain)))
        # 动作键必须与本次运行其它地方（创世/DN 成员/预测/补丁/分组）同一批：
        # 使用声明的参数身份时，对账也要按身份键比、按身份键重建，否则每次 boot
        # 都会把身份键的集合替换回序号键（那正是"装上的是 [0]"的成因）。
        expected_keys = (tuple(str(key) for key in declared_identity_keys)
                         if declared_identity_keys
                         else tuple(str(index) for index in domain))
        declared = set(self._observation_dimensions)
        observed = self._generic_hypothesis_dimensions(current)
        # 维序比较用**集合**：持久化往返可能重排参数键序（顺序事实由输出通道
        # 的 `dimension_order` 契约负责，不靠假设集合里的参数键序）。判据要回答
        # 的问题只有"这条先验覆盖的是不是当前通道的那些观察维"。
        if {str(key) for key in current.actions} == set(expected_keys) \
                and observed == declared:
            return
        self._subject_core.install_hypothesis_set(
            generic_observation_hypotheses(
                actions=None if declared_identity_keys else domain,
                action_keys=declared_identity_keys,
                beliefs=dict(current.beliefs),
                dimensions=self._observation_dimensions))

    @staticmethod
    def _generic_hypothesis_dimensions(hypotheses: Any) -> set[str] | None:
        """通用假设集合当前声明的观察维集合（只读；读不到就返回 None）。

        判据只读成员自己声明的 ``action_effect`` 维度：一条通道换了观察维
        （例如换到文字通道）时，旧先验的维度必须被显式重建，而不是留在集合里
        与新的观察对不上（那会让每一维都变成 MISSING 单元）。
        """
        try:
            member = hypotheses.member("generic-transition-a")
            effects = member.parameters["action_effect"]
            first = next(iter(effects.values()))
            return {str(name) for name in first}
        except Exception:  # noqa: BLE001 - 读不到就按"未声明"处理
            return None

    def _attach_dn_hypothesis_member(self) -> None:
        """把已打开的 DN 计算子图登记为假设集合的一个成员（T16）。

        失败闭合：任何异常都只被如实记录，成员不登记，于是竞争仍只在既有成员之间
        进行——绝不伪造一个 DN 成员，也绝不让既有链失败。

        T33：登记前后各加一步**只读**记录——
        ① 对**实际登记进核心的那个绑定实例**做逐维命名契约的逐位结构检查
        （`dimension_order` 必须逐位等于规范维序），不通过就把它摘掉（失败闭合）；
        ② 记录旧检查点里 DN 残差统计的处置：用当前绑定从保留经历重放重建，或
        在没有重放素材时如实清空——旧口径统计**不得**当作当前证据。
        """
        if self._dn_subgraph is None:
            self._dn_member_id = None
            self._dn_member_report = {
                "status": "NOT_ATTACHED",
                "reason": "compute subgraph is not open; no dn hypothesis member "
                          "is registered and no dn prediction is fabricated",
                "open_report": self.dn_open_report,
            }
            return
        self._previous_dimension_contract = \
            self._previous_dimension_contract_declaration()
        loaded_samples = self._dn_member_residual_samples()
        try:
            member_id = self._core_bridge.attach_dn_hypothesis(self._dn_subgraph)
            registered = self._subject_core.member_binding(member_id)
            try:
                contract = self._check_dn_binding_dimension_contract(
                    registered, source="competition-binding")
            except Exception:
                # 失败闭合：把一个命名无法核验的成员从竞争里摘掉，绝不让它参与
                # 竞争（否则它的预测会以错的维度配对进入似然与评分）。
                try:
                    self._core_bridge.attach_dn_hypothesis(None)
                except Exception:  # noqa: BLE001 - 摘不掉也如实记录在报告里
                    pass
                raise
            self._dimension_contract = dict(contract)
            self._dn_residual_caliber = self._dn_residual_caliber_report(
                loaded_samples)
            hypotheses = self._subject_core.read_hypotheses()
            self._dn_member_id = member_id
            self._dn_member_report = {
                "status": "REGISTERED",
                "member_id": member_id,
                "relation_kind": (None if hypotheses is None
                                  or hypotheses.member(member_id) is None
                                  else hypotheses.member(member_id).relation_kind),
                "members": ([] if hypotheses is None
                            else [m.hypothesis_id for m in hypotheses.members]),
                "beliefs": ({} if hypotheses is None else dict(hypotheses.beliefs)),
                "prediction_source": (
                    "compute-subgraph-forward (predict_with_parameters); probes are "
                    "action-ordinal only, so this member abstains from ordinal "
                    "competition instead of fabricating a parameter code"
                    if self._dn_subgraph.shape.action_encoding
                    == ACTION_ENCODING_DECLARED_SCHEMA
                    else "compute-subgraph-forward (predict_with_action)"),
                "parameters_held_outside_dn": False,
                # T33：实际登记的那个绑定实例上的逐维命名契约（逐位结构检查）。
                "dimension_contract": dict(contract),
                "residual_caliber": dict(self._dn_residual_caliber),
            }
        except Exception as exc:  # noqa: BLE001 - 失败闭合，绝不伪造成员
            self._dn_member_id = None
            self._dn_member_report = {
                "status": "FAILED_CLOSED",
                "error": f"{type(exc).__name__}: {exc}",
                "reason": "the dn member could not be registered; the competition "
                          "continues among the existing members only",
                "dimension_contract": dict(self._dimension_contract),
            }

    def _dn_member_residual_samples(self) -> dict[str, int] | None:
        """当前核心上 DN 成员的残差统计规模（登记**之前/之后**各读一次，用于口径记录）。

        两种计数都如实给出：``dimension_samples`` 是"逐维样本数之和"（充分统计量自己的
        计数），``transitions`` 是它对应的**已结算转移条数**（每一条真实经历给每个观察维
        各记一次，因此两者恰好差一个观察维数）。重放报告的 ``replayed`` 用的是后者。
        """
        try:
            stats = self._subject_core.hypothesis_stats(DN_HYPOTHESIS_ID)
        except Exception:  # noqa: BLE001 - 读不到如实给 None，不猜
            return None
        if stats is None:
            return None
        try:
            counts = dict(stats.counts)
        except Exception:  # noqa: BLE001 - 统计结构异常时如实给 None
            return None
        dimensions = len(counts)
        total = int(sum(counts.values()))
        return {
            "dimension_samples": total,
            "dimensions": dimensions,
            "transitions": (total // dimensions) if dimensions else 0,
        }

    def _dn_residual_caliber_report(
        self, loaded: dict[str, int] | None,
    ) -> dict[str, Any]:
        """登记之后：DN 残差统计当前描述的是哪一个模型的证据（只读记录）。

        T32 §8 第 1 条：既有检查点里的 DN 残差统计是在**旧命名口径**下累积的，因此
        不得当作当前证据。既有实现已经在每次登记时用**当前绑定**对保留的已结算经历
        重新打分（`_replay_member_residuals`），没有可重放经历时如实清空。本方法
        只把这件事记录下来，使"有没有把旧口径统计当证据"可被独立核对。
        """
        after = self._dn_member_residual_samples()
        try:
            replay = dict(self._subject_core.dn_replay_report())
        except Exception:  # noqa: BLE001 - 取不到如实给空报告
            replay = {}
        replayed = int(replay.get("replayed") or 0)
        loaded_transitions = 0 if loaded is None else int(loaded["transitions"])
        if replayed > 0:
            action = "replayed-with-current-binding-from-retained-evidence"
        elif loaded_transitions:
            action = "cleared-no-replay-material"
        else:
            action = "fresh-no-prior-dn-residual-statistics"
        previous = self._previous_dimension_contract
        return {
            "schema": "dn-residual-caliber-v1",
            "contract_version": DN_DIMENSION_CONTRACT_VERSION,
            "previous_checkpoint_contract_version": (
                None if previous is None else previous.get("contract_version")),
            "previous_checkpoint_contract_matches": (
                None if previous is None
                else previous.get("contract_version") == DN_DIMENSION_CONTRACT_VERSION),
            "loaded_dn_residual_transitions": (
                None if loaded is None else loaded["transitions"]),
            "loaded_dn_residual_dimension_samples": (
                None if loaded is None else loaded["dimension_samples"]),
            "dn_residual_transitions_after_attach": (
                None if after is None else after["transitions"]),
            "dn_residual_dimension_samples_after_attach": (
                None if after is None else after["dimension_samples"]),
            "replay": replay,
            "action": action,
            "policy": (
                "dn residual statistics loaded from a checkpoint are never treated "
                "as current evidence: they are re-scored with the currently "
                "registered binding from retained settled evidence, and honestly "
                "cleared when there is no replay material"),
        }

    def dn_member_report(self) -> dict[str, Any]:
        """本次运行 DN 假设成员的登记结果（如实记录，不隐藏失败）。"""
        return dict(self._dn_member_report)

    def _record_competition(self, competition: Any) -> None:
        """累计一次竞争结算（供既有事件与运行摘要使用）。"""
        if competition is None:
            return
        record = competition.as_record()
        self._competition_records.append(record)
        status = str(record.get("status", "UNKNOWN"))
        self._competition_counts[status] = self._competition_counts.get(status, 0) + 1
        source = str(record.get("prediction_source", "none"))
        self._prediction_source_counts[source] = \
            self._prediction_source_counts.get(source, 0) + 1

    def competition_summary(self) -> dict[str, Any]:
        """假设竞争的如实汇总：结算计数、UNRESOLVED 原因分类、权威归属计数。

        误差口径：每个成员的 ``mean_absolute_residual`` 是**同一次转移**上
        ``Σ|真实观测 - 该成员预测| / 维度数``（原始观察单位），因此所有成员在同一
        口径下可比。这里只如实统计，不做任何调参、不指定权威。
        """
        reasons: dict[str, int] = {}
        for record in self._competition_records:
            if str(record.get("status")) != "SETTLED":
                reason = str(record.get("unresolved_reason") or "unknown")
                key = reason.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
        hypotheses = self._subject_core.read_hypotheses()
        return {
            "schema": "hypothesis-competition-v1",
            "likelihood_rule": "student-t-on-own-residuals (see "
                               "xiaomeng.learning.hypothesis_competition)",
            "min_residual_samples": MIN_RESIDUAL_SAMPLES,
            "dn_member": self.dn_member_report(),
            "settlements": len(self._competition_records),
            "status_counts": dict(sorted(self._competition_counts.items())),
            "unresolved_reasons": dict(sorted(reasons.items())),
            "prediction_source_counts": dict(sorted(
                self._prediction_source_counts.items())),
            "beliefs": {} if hypotheses is None else dict(hypotheses.beliefs),
            "competition_revision": (None if hypotheses is None
                                     else hypotheses.competition_revision),
            "records": [dict(item) for item in self._competition_records],
        }

    # -- 候选动作评分链（T31 / L1：只评分、不派发） ------------------------------
    def _check_dn_binding_dimension_contract(self, binding: Any, *,
                                             source: str) -> dict[str, Any]:
        """对一个**运行时实例**做逐位结构检查，并返回契约报告（只读）。

        判据（T33 第 0 步，硬要求）：`binding.dimension_order` 必须**逐位等于**
        **本次运行的规范维序**：未声明观察编码时是 `DN_INPUT_DIMENSIONS`（既有
        环境），声明了观察编码时是**该通道自己声明的维度序**（例如文字通道的
        码位窗口维）。这里读的是**实例上的实际值**——不是"构造函数的默认参数是
        它"，也不是"文档说它是它"。因为构造 DN 输入所用的序与给输出通道命名所用
        的序在 `DNHypothesisBinding` 内部是**同一个**序，"实例上的这个序逐位等于
        该通道的规范维序"就等价于"第 k 个预测 ↔ 第 k 个观察维"成立。

        不相等时抛出 `RuntimeError`：调用方必须**失败闭合**（不登记、不使用该绑定），
        绝不把一个命名无法核验的预测接进竞争或评分链。本方法只读，不修改绑定。
        """
        order = getattr(binding, "dimension_order", None)
        if order is None:
            raise RuntimeError(
                f"dn binding from {source} exposes no dimension_order; the "
                "per-dimension naming contract cannot be verified")
        # 本次运行的规范维序：声明了观察编码就是该通道声明的维序，未声明就是内置
        # 视觉维序。方法也可能被绑定在一个不带该属性的只读视图上（单元测试直接
        # 调用本方法的静态用法），此时按"未声明"处理，绝不用别的通道的名字顶替。
        declared = getattr(self, "_observation_dimensions", None)
        expected = (tuple(declared) if declared is not None
                    else tuple(DN_INPUT_DIMENSIONS))
        report = dimension_contract_report(order, expected=expected)
        report.update({
            "runtime_instance_verified": True,
            "runtime_instance_source": source,
            "canonical_order_source": (
                "declared-observation-encoding"
                if getattr(self, "_observation_encoding", None) is not None
                else "builtin-visual"),
            "structural_check": ("PASS" if report["matches_canonical"] else "FAIL"),
            "structural_check_detail": (
                "the runtime instance's dimension_order equals the run's declared "
                "canonical dimension order element by element"
                if report["matches_canonical"] else
                "the runtime instance's dimension_order differs from the run's "
                "declared canonical dimension order at index "
                f"{report['first_mismatch_index']}; the binding is refused "
                "(fail-closed) instead of being used with misaligned naming"),
        })
        if not report["matches_canonical"]:
            raise RuntimeError(
                "dn per-dimension naming contract violated by "
                f"{source}: first mismatch at index "
                f"{report['first_mismatch_index']} "
                f"(instance digest {report['dimension_order_digest']} != canonical "
                f"{report['canonical_dimension_order_digest']})")
        return report

    def _dimension_contract_fields(self) -> dict[str, Any]:
        """每条证据都带的最小契约标记（本次运行**实际使用**的维序摘要）。

        它使一条 L2 证据能够自证"我是在哪一条命名契约下生成的"：探针用自己的
        `DN_INPUT_DIMENSIONS` 独立重算摘要就能核对，无需相信运行时的说法。
        """
        report = self._dimension_contract
        return {
            "dimension_contract_version": DN_DIMENSION_CONTRACT_VERSION,
            "dimension_order_digest": report.get("dimension_order_digest"),
            "canonical_dimension_order_digest": report.get(
                "canonical_dimension_order_digest"),
            "dimension_count": report.get("dimension_count"),
            "dimension_order_matches_canonical": bool(
                report.get("matches_canonical")),
            "dimension_order_source": report.get("runtime_instance_source"),
            "dimension_order_runtime_verified": bool(
                report.get("runtime_instance_verified")),
        }

    def dimension_contract_summary(self) -> dict[str, Any]:
        """本次运行的 DN 逐维命名契约标记（只读；写进事件、检查点与运行结果）。

        三项合起来才构成"这条证据自证在正确契约下生成"：
        ① 运行时**实例**上实际维序的摘要与逐位结构检查结果；
        ② 契约版本标签；
        ③ 旧口径 DN 残差统计的处置（用当前绑定重放重建 / 无重放素材时如实清空 /
        本来就没有）。第 ③ 项是 T32 §8 第 1 条的落地：旧检查点里旧口径的残差统计
        **不得**当作当前证据。
        """
        report = dict(self._dimension_contract)
        report["contract_version"] = DN_DIMENSION_CONTRACT_VERSION
        report["residual_caliber"] = dict(self._dn_residual_caliber)
        report["scoring_binding_contract"] = (
            None if self._action_scoring_contract is None
            else dict(self._action_scoring_contract))
        report["previous_checkpoint_declaration"] = (
            None if self._previous_dimension_contract is None
            else dict(self._previous_dimension_contract))
        report["previous_checkpoint_contract_version"] = (
            None if self._previous_dimension_contract is None
            else self._previous_dimension_contract.get("contract_version"))
        report["previous_checkpoint_contract_matches"] = (
            None if self._previous_dimension_contract is None
            else self._previous_dimension_contract.get("contract_version")
            == DN_DIMENSION_CONTRACT_VERSION)
        return report

    def _previous_dimension_contract_declaration(self) -> dict[str, Any] | None:
        """上一个运行留在检查点里的契约声明（旧口径识别；解析不到就如实给 None）。"""
        candidate = self._subject_metadata.get("dimension_contract")
        if not isinstance(candidate, Mapping):
            try:
                candidate = self._active_subject_metadata().get("dimension_contract")
            except Exception:  # noqa: BLE001 - 读不到就不是失败闭合点，如实当"没有声明"
                candidate = None
        return dict(candidate) if isinstance(candidate, Mapping) else None

    def _scoring_dn_binding(self) -> DNHypothesisBinding | None:
        """候选动作评分专用的**只读** DN 前向绑定（参数仍留在 DN 里）。

        它只被用来问"给定这个观察和某个候选动作，DN 预测什么"，不提交任何图变异、
        不写账本、不影响竞争结算用的那个绑定（竞争绑定在 `AdaptiveCore` 里，参数
        同样留在 DN 里）。子图不可用/尚未打开时返回 None（失败闭合）。
        """
        subgraph = self._dn_subgraph
        if subgraph is None:
            self._action_scoring_dn_binding = None
            self._action_scoring_dn_binding_subgraph_id = None
            return None
        if (self._action_scoring_dn_binding is not None
                and self._action_scoring_dn_binding_subgraph_id == id(subgraph)):
            return self._action_scoring_dn_binding
        try:
            binding = DNHypothesisBinding(
                subgraph, self._core_bridge.action_domain,
                dimensions=self._observation_dimensions)
            report = self._check_dn_binding_dimension_contract(
                binding, source="candidate-scoring-binding")
        except Exception as exc:  # noqa: BLE001 - 失败闭合，绝不用替代预测
            self._action_scoring_errors.append(
                f"dn-scoring-binding: {type(exc).__name__}: {exc}")
            self._action_scoring_dn_binding = None
            self._action_scoring_dn_binding_subgraph_id = None
            self._action_scoring_contract = None
            return None
        self._action_scoring_contract = report
        if not bool(self._dimension_contract.get("runtime_instance_verified")):
            # 竞争绑定还没建立时（例如只跑评分链的离线调用），评分绑定自己的
            # 实例检查结果就是当前可用的最强证据，如实提升为本次运行的契约标记。
            self._dimension_contract = dict(report)
        self._action_scoring_dn_binding = binding
        self._action_scoring_dn_binding_subgraph_id = id(subgraph)
        return binding

    def _candidate_action_base_scores(
        self, estimate: Any, history: tuple[Any, ...],
    ) -> tuple[tuple[str, ...], dict[str, float], dict[str, float], str] | None:
        """现有策略**自己**的候选动作与基础分（只读；绝不改变策略的任何状态）。

        基础分是"策略自己的排序键"的单调编码（越大越好）：

        - 最近原型策略：``基础分 = −特征距离``，并列时用 ``−支撑数``，再按动作域顺序
          （与 `VisualTransitionPolicy.decide_legal` 的排序键同构）；
        - 平衡探索策略：``基础分 = −使用次数``，并列时按动作域顺序
          （与 `BalancedExplorationPolicy.decide` 的 ``min(counts, index)`` 同构）；
        - 其它策略（自定义函数 / 无候选策略）：**如实返回 None**——不猜、不伪造候选，
          评分链记 ``NO_CANDIDATE_SCORES`` 并跳过。

        本方法只读策略的公开属性（原型、计数），不调用策略本身，因此不会推进
        任何策略内部状态（例如探索策略的帧计数与计数表）。
        """
        allowed = tuple(getattr(self.window, "action_domain", ())) \
            if self.window is not None else None
        visual = self._visual_policy
        if visual is not None:
            prototypes = tuple(getattr(visual, "prototypes", ()) or ())
            if not prototypes:
                return None
            current = VisualTransitionPolicy.features(estimate, history)
            best: dict[str, tuple[float, float]] = {}
            for prototype in prototypes:
                if allowed is not None and prototype.action not in allowed:
                    continue
                if prototype.action not in self._core_bridge.action_domain:
                    continue
                distance = math.sqrt(sum(
                    (a - b) ** 2 for a, b in zip(current, prototype.feature_mean)))
                key = (distance, -float(prototype.support))
                if prototype.action not in best or key < best[prototype.action]:
                    best[prototype.action] = key
            if not best:
                return None
            order = tuple(name for name in self._core_bridge.action_domain
                          if name in best)
            return (order,
                    {name: -best[name][0] for name in order},
                    {name: best[name][1] for name in order},
                    "nearest-prototype-negative-distance")
        owner = getattr(self.policy, "__self__", None)
        if owner is None and hasattr(self.policy, "counts") \
                and hasattr(self.policy, "actions"):
            # 可调用**对象**形式的策略（而不是绑定方法）也允许提供候选分：
            # 判据只有"它自己有没有计数与动作域"，与具体策略类型无关。
            owner = self.policy
        counts = getattr(owner, "counts", None)
        actions = getattr(owner, "actions", None)
        if counts is not None and actions:
            order = tuple(name for name in self._core_bridge.action_domain
                          if name in tuple(actions)
                          and (allowed is None or name in allowed))
            if not order:
                return None
            return (order,
                    {name: -float(counts[name]) for name in order},
                    {name: 0.0 for name in order},
                    "least-used-negative-count")
        return None

    def _holdout_member_errors(self) -> tuple[dict[str, float | None], int]:
        """留出窗口上每个成员的平均绝对残差（只读既有竞争记录）。

        留出 = **时间上最近 20%** 的已结算真实转移（与 T19 的 support/holdout
        切分同一口径）。没有足够证据时返回空字典与窗口 0，调用方据此给出**零影响权**。
        """
        settled = [record for record in self._competition_records
                   if str(record.get("status")) == "SETTLED"]
        window = holdout_window_size(len(settled))
        if window == 0:
            return {}, 0
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for record in settled[-window:]:
            stats_by_member = record.get("member_stats") or {}
            if not isinstance(stats_by_member, Mapping):
                continue
            for hid, stats in stats_by_member.items():
                if not isinstance(stats, Mapping):
                    continue
                value = stats.get("mean_absolute_residual")
                if value is None:
                    continue
                totals[str(hid)] = totals.get(str(hid), 0.0) + float(value)
                counts[str(hid)] = counts.get(str(hid), 0) + 1
        return ({hid: totals[hid] / counts[hid] for hid in totals}, window)

    def _scoring_member_predictions(
        self, values: Mapping[str, float], candidates: tuple[str, ...],
    ) -> tuple[dict[str, dict[str, Mapping[str, float]]], dict[str, str]]:
        """每个成员对**每个候选动作**的预测（只读，带缓存）。

        - 加性表成员：走它们自己的 ``HypothesisModel.predict``；
        - DN 成员：走**只读的** DN 前向绑定（`predict_with_action`），参数留在 DN 里；
        - 任何成员对某个动作弃权/抛错：如实记进 diagnostics，**不补替代预测**。

        缓存键含"观察身份 + 图 revision"：观察只在真实转移之后改变，因此 DN 前向
        只在观察变化时付一次代价，而不是每个决策都付。
        """
        hypotheses = self._subject_core.read_hypotheses()
        if hypotheses is None:
            return {}, {"hypothesis_set": "absent"}
        state = self._subject_core.read_state()
        revision = None
        graph = getattr(self._dn_subgraph, "graph", None)
        if graph is not None:
            revision = getattr(graph, "revision", None)
        key = (None if state is None else state.state_id, revision, candidates)
        cached = self._action_scoring_prediction_cache.get(key)
        if cached is not None:
            self._action_scoring_prediction_cache_hits += 1
            predictions, diagnostics = cached
            return {hid: dict(per_action) for hid, per_action in predictions.items()}, \
                dict(diagnostics)
        self._action_scoring_prediction_cache_misses += 1
        domain = self._core_bridge.action_domain
        binding = self._scoring_dn_binding()
        predictions: dict[str, dict[str, Mapping[str, float]]] = {}
        diagnostics: dict[str, str] = {}
        for member in hypotheses.members:
            hid = member.hypothesis_id
            per_action: dict[str, Mapping[str, float]] = {}
            for action in candidates:
                try:
                    index = domain.index(action)
                except ValueError:
                    diagnostics[f"{hid}:{action}"] = "action outside the runtime action domain"
                    continue
                try:
                    if hid == self._dn_member_id and binding is not None:
                        self._action_scoring_dn_forwards += 1
                        # T33：评分链的 DN 前向必须和**转移路径/竞争路径**用同一把图锁
                        # （`_dn_graph_lock` 与生长轮共用）。否则生长线程正在换图时，
                        # 一次前向可能读到"节点集已换、边集未换"的中间状态：实测
                        # 24 条可重算记录里有 1 条的 DN 预测无法在同一个图 revision 上
                        # 复现（偏移差 0.0104）。加锁后评分记录里的预测全部可复现。
                        with self._dn_graph_lock:
                            per_action[action] = binding.predict(values, index)
                    elif hid == self._dn_member_id:
                        self._action_scoring_dn_abstains += 1
                        diagnostics[f"{hid}:{action}"] = \
                            "dn scoring binding unavailable (subgraph not open)"
                    else:
                        per_action[action] = member.predict(values, index)
                except Exception as exc:  # noqa: BLE001 - 弃权如实记录，绝不伪造预测
                    if hid == self._dn_member_id:
                        self._action_scoring_dn_abstains += 1
                    diagnostics[f"{hid}:{action}"] = f"{type(exc).__name__}: {exc}"
            predictions[hid] = per_action
        if len(self._action_scoring_prediction_cache) > 4:
            self._action_scoring_prediction_cache.clear()
        self._action_scoring_prediction_cache[key] = (predictions, diagnostics)
        return predictions, diagnostics

    def _latest_competition_winner(self) -> tuple[str | None, str | None]:
        """最近一次已结算竞争的胜出成员（``chosen_hypothesis_id``）与来源说明。"""
        for record in reversed(self._competition_records):
            if str(record.get("status")) == "SETTLED":
                return record.get("chosen_member_id"), "latest-settled-competition"
        return None, "no-settled-competition-yet"

    def _score_candidate_actions(
        self, estimate: Any, history: tuple[Any, ...], requested_action: str | None,
        decision_frame_id: str | None, base: Any = None,
    ) -> dict[str, Any]:
        """为一次决策计算候选动作评分链（**只计算、不派发**）。

        返回一个可写进既有事件的记录；任何一步缺少证据都**失败闭合**到
        ``status=NO_*`` 并写明原因，绝不用替代值把评分链凑出来。
        """
        # 决策类型（所有记录都带，包括失败闭合的那些）：`new-action` = 现有策略
        # **改变了**它请求的动作；`hold` = 策略保持同一个动作；`abstain` = 弃权。
        if requested_action is None:
            decision_kind = "abstain"
        elif requested_action == self._last_scored_requested_action:
            decision_kind = "hold"
        else:
            decision_kind = "new-action"
        self._last_scored_requested_action = requested_action
        if base is None:
            base = self._candidate_action_base_scores(estimate, history)
        if base is None:
            return {"schema": CANDIDATE_SCORING_SCHEMA, "status": "NO_CANDIDATE_SCORES",
                    "reason": ("the existing policy exposes no candidate action scores; "
                               "the scoring chain is skipped rather than invented"),
                    "requested_action": requested_action,
                    "decision_kind": decision_kind,
                    "decision_frame_id": decision_frame_id}
        candidates, base_scores, _tie, base_kind = base
        state = self._subject_core.read_state()
        if state is None:
            return {"schema": CANDIDATE_SCORING_SCHEMA, "status": "NO_OBSERVATION",
                    "reason": "no observation has been ingested into the subject core yet",
                    "requested_action": requested_action,
                    "decision_kind": decision_kind,
                    "decision_frame_id": decision_frame_id,
                    "candidate_actions": list(candidates)}
        hypotheses = self._subject_core.read_hypotheses()
        if hypotheses is None:
            return {"schema": CANDIDATE_SCORING_SCHEMA, "status": "NO_HYPOTHESIS_SET",
                    "reason": "no hypothesis set is installed; no competition weight exists",
                    "requested_action": requested_action,
                    "decision_kind": decision_kind,
                    "decision_frame_id": decision_frame_id,
                    "candidate_actions": list(candidates)}
        beliefs = {str(hid): float(value) for hid, value in hypotheses.beliefs.items()}
        holdout_errors, window = self._holdout_member_errors()
        weights = influence_weights(beliefs, holdout_errors)
        predictions, diagnostics = self._scoring_member_predictions(
            state.values, candidates)
        scales = {hid: member_residual_scale(self._subject_core.hypothesis_stats(hid))
                  for hid in beliefs}
        chosen, chosen_source = self._latest_competition_winner()
        record = candidate_action_scoring(
            observation_id=state.state_id,
            decision_frame_id=decision_frame_id,
            candidates=candidates,
            base_scores=base_scores,
            base_score_kind=base_kind,
            current_values=state.values,
            predictions_by_member=predictions,
            scales=scales,
            weights=weights,
            chosen_hypothesis_id=chosen,
            dn_member_id=self._dn_member_id,
            holdout_errors=holdout_errors,
            holdout_window=window,
            beliefs=beliefs,
            diagnostics=diagnostics,
            graph_revision=(None if getattr(self._dn_subgraph, "graph", None) is None
                            else self._dn_subgraph.graph.revision),
        )
        record["status"] = "SCORED"
        record["chosen_hypothesis_source"] = chosen_source
        record["observation_frame_id"] = self._observation_frame_id(state)
        record["observation_time_index"] = state.time_index
        record["observation_stream_id"] = state.stream_id
        record["observation_environment_id"] = state.environment_id
        record["requested_action"] = requested_action
        record["decision_kind"] = decision_kind
        # 未接管证据：实际请求的动作来自**现有策略**，评分链只记录。
        record["dispatch_matches_rank_base"] = requested_action == record["rank_base"]
        record["dispatch_matches_rank_with_dn"] = \
            requested_action == record["rank_with_dn"]
        record["scoring_does_not_dispatch"] = True
        if not weights:
            record["dn_contribution_reason"] = \
                "no member has holdout evidence yet; every influence weight is 0"
        elif self._dn_member_id is None:
            record["dn_contribution_reason"] = "no dn member is registered"
        elif float(weights.get(self._dn_member_id, 0.0)) == 0.0:
            record["dn_contribution_reason"] = \
                "the dn member has no holdout evidence, so its influence weight is 0"
        else:
            record["dn_contribution_reason"] = None
        return record

    def _observation_frame_id(self, state: Any) -> str | None:
        """当前状态对应的**真实观察帧 id**（只读；解析不到就如实给 None）。"""
        try:
            frames = self._subject_core.read_frame()
        except Exception:  # noqa: BLE001 - 解析失败不是失败闭合点，如实给 None
            return None
        if not isinstance(frames, tuple):
            return None
        for frame in frames:
            if (frame.stream_id == state.stream_id
                    and frame.environment_id == state.environment_id
                    and frame.time_index == state.time_index):
                return frame.frame_id
        return None

    def _record_action_scoring(self, record: dict[str, Any]) -> dict[str, Any]:
        """保存一次决策的评分记录（有界内存 + 计数），并留作转移事件的负载。

        T33：**每一条**评分记录（含失败闭合的那些）都带上本次运行的逐维命名契约
        标记，因此写进既有事件与检查点的每条 L2 证据都能自证是在哪一条契约下
        生成的（`dimension_order_digest` 由运行时实例上实际使用的序算出）。
        """
        for name, value in self._dimension_contract_fields().items():
            record.setdefault(name, value)
        self._action_scoring_records.append(record)
        status = str(record.get("status", "UNKNOWN"))
        self._action_scoring_counts[status] = \
            self._action_scoring_counts.get(status, 0) + 1
        self._action_scoring_last = record
        return record

    def candidate_action_scoring_summary(self) -> dict[str, Any]:
        """候选动作评分链的如实汇总（只统计可测量的量，不声称任何行为影响）。

        ``score_delta_caused_by_dn`` 的分布只覆盖**已评分**（``status=SCORED``）的
        决策；未评分的决策按状态分类计数，绝不混进"0 变化"里。
        """
        deltas: list[float] = []
        ranking_changed_by_dn = 0
        ranking_changed_by_prediction = 0
        dn_only_differs = 0
        dispatch_matches_base = 0
        dispatch_matches_with_dn = 0
        scored = 0
        dn_weights: list[float] = []
        kinds: dict[str, int] = {}
        new_action = 0
        new_action_scored = 0
        new_action_matches_base = 0
        new_action_matches_with_dn = 0
        for record in self._action_scoring_records:
            kind = str(record.get("decision_kind") or "unknown")
            kinds[kind] = kinds.get(kind, 0) + 1
            if kind == "new-action":
                new_action += 1
            if str(record.get("status")) != "SCORED":
                continue
            scored += 1
            if bool(record.get("ranking_changed_by_dn")):
                ranking_changed_by_dn += 1
            if bool(record.get("ranking_differs_from_base_dn_only")):
                dn_only_differs += 1
            if bool(record.get("ranking_changed_by_prediction")):
                ranking_changed_by_prediction += 1
            if bool(record.get("dispatch_matches_rank_base")):
                dispatch_matches_base += 1
            if bool(record.get("dispatch_matches_rank_with_dn")):
                dispatch_matches_with_dn += 1
            if kind == "new-action":
                new_action_scored += 1
                if bool(record.get("dispatch_matches_rank_base")):
                    new_action_matches_base += 1
                if bool(record.get("dispatch_matches_rank_with_dn")):
                    new_action_matches_with_dn += 1
            weight = float(record.get("dn_influence_weight") or 0.0)
            dn_weights.append(weight)
            for item in record.get("candidates") or ():
                if not isinstance(item, Mapping):
                    continue
                deltas.append(abs(float(item.get("score_delta_caused_by_dn") or 0.0)))
        nonzero = sum(1 for value in deltas if value != 0.0)
        return {
            "schema": CANDIDATE_SCORING_SCHEMA,
            "layer": "L1: competition changes candidate action scores only; "
                     "the dispatched action still comes from the existing policy",
            "scoring_does_not_dispatch": True,
            "decisions_recorded": len(self._action_scoring_records),
            "status_counts": dict(sorted(self._action_scoring_counts.items())),
            "scored_decisions": scored,
            "candidate_score_entries": len(deltas),
            "score_delta_caused_by_dn_nonzero": nonzero,
            "score_delta_caused_by_dn_nonzero_fraction": (
                None if not deltas else nonzero / float(len(deltas))),
            "score_delta_caused_by_dn_abs": _residual_stats(
                [abs(value) for value in deltas if value != 0.0]),
            "ranking_changed_by_prediction": ranking_changed_by_prediction,
            "ranking_changed_by_dn": ranking_changed_by_dn,
            "dn_only_ranking_differs_from_base": dn_only_differs,
            "decision_kinds": dict(sorted(kinds.items())),
            "new_action_decisions": new_action,
            "new_action_scored_decisions": new_action_scored,
            "new_action_dispatch_matches_rank_base": new_action_matches_base,
            "new_action_dispatch_matches_rank_with_dn": new_action_matches_with_dn,
            "dispatch_matches_rank_base": dispatch_matches_base,
            "dispatch_matches_rank_with_dn": dispatch_matches_with_dn,
            "dn_influence_weight": _residual_stats(
                [value for value in dn_weights if value > 0.0]),
            "dn_influence_weight_zero_decisions": sum(
                1 for value in dn_weights if value == 0.0),
            "dn_member_id": self._dn_member_id,
            # T33：评分链自己的契约标记（每条记录都带，见 `_record_action_scoring`）。
            "dimension_contract": self.dimension_contract_summary(),
            "dn_forwards": self._action_scoring_dn_forwards,
            "dn_abstains": self._action_scoring_dn_abstains,
            "prediction_cache": {
                "hits": self._action_scoring_prediction_cache_hits,
                "misses": self._action_scoring_prediction_cache_misses,
            },
            "errors": list(self._action_scoring_errors[-8:]),
            # 摘要里只带**有界样本**（逐决策的完整记录写在既有事件里，且保存在
            # `_action_scoring_records` 有界内存中；这里避免把上千条记录塞进运行结果）。
            "records_retained": len(self._action_scoring_records),
            "records": [dict(item) for item in list(self._action_scoring_records)[-4:]],
        }

    def _transition_scoring_record(self, dispatched_action: str | None) -> dict[str, Any] | None:
        """本次转移的评分记录副本（补上"实际派发了什么动作"这一事实）。

        只读：不修改被记录的那份，因此事件里的记录与内存记录逐字段一致。
        """
        record = self._transition_action_scoring
        if record is None:
            return None
        item = dict(record)
        item["dispatched_action"] = dispatched_action
        item["scoring_matches_transition"] = \
            record.get("requested_action") == dispatched_action
        item["takeover"] = False
        item["no_takeover_evidence"] = (
            "the dispatched action is the existing policy's own request; the scoring "
            "chain is recorded only and is never read by the dispatch path")
        return item

    def _record_dn_read_path(self, dn_read_path: Any) -> None:
        """累计一次转移的 DN 读取路径（用于既有事件与运行摘要）。"""
        if dn_read_path is None:
            return
        path = dn_read_path.path
        self._dn_path_counts[path] = self._dn_path_counts.get(path, 0) + 1
        comparison = getattr(dn_read_path, "scale_comparison", None)
        if isinstance(comparison, Mapping):
            totals = self._dn_scale_totals
            totals["count"] += 1
            totals["observation_mean_abs"] += float(
                comparison.get("observation_mean_abs") or 0.0)
            totals["prediction_mean_abs"] += float(
                comparison.get("prediction_mean_abs") or 0.0)
            ratio = comparison.get("ratio")
            if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) \
                    and math.isfinite(float(ratio)):
                totals["ratio_sum"] += float(ratio)
                totals["ratio_count"] += 1
                # 逐转移比值**同时**如实留存：运行级"两侧比"取均值之比（稳定量），
                # 但离散度也必须看得见——只看均值之比会掩盖"某次转移的量级差了
                # 一个数量级"。真机实测（文字根）：均值之比稳定在 1.37–1.46，
                # 而逐转移比值在 1.5–6 之间跳，均值之比的旧算法因此偶发越界。
                ratios = totals["ratios"]
                ratios.append(float(ratio))
                del ratios[:-256]
            totals["last"] = dict(comparison)

    def _dn_scale_summary(self) -> dict[str, Any]:
        """运行级"观察量级 vs DN 输出量级"事实（只读汇总，不参与任何判定）。

        逐转移的事实已经写进 `dn_read_path`（既有 P1 预测/结算事件）；这里给出
        运行级均值与**是否落在声明的可比带内**，使"信号是否可比"一眼可诊断。
        没有任何已测量转移时如实返回 ``status="unmeasured"``，绝不编一个比值。

        **口径（2026-09-17 修正）**：``ratio`` 是**两侧均值之比**
        ``prediction_mean_abs / observation_mean_abs``——这正是"两侧是否同一量级"
        要问的那个量。旧算法取**逐转移比值之和的平均**，分母小的那一次转移就能把
        它顶飞：真机文字根上均值之比稳定在 1.37–1.46，而均值之比算法在 1.5–6 之间
        跳，导致同一个未改动的树上同一条断言时过时不过。逐转移比值的离散度不隐藏，
        一并如实给出（``ratio_per_transition``），因为"某次转移差一个数量级"这件事
        必须看得见。
        """
        from xiaomeng.neural.drive import DISAGREEMENT_SCALE_BAND
        totals = self._dn_scale_totals
        count = int(totals["count"])
        low, high = float(DISAGREEMENT_SCALE_BAND[0]), float(
            DISAGREEMENT_SCALE_BAND[1])
        if count < 1:
            return {
                "schema": "dn-observation-scale-comparison-v1",
                "status": "unmeasured",
                "transitions": 0,
                "declared_band": [low, high],
                "reason": ("no transition carried a measured DN error field; no "
                           "scale ratio is fabricated"),
            }
        observation_mean = float(totals["observation_mean_abs"]) / count
        prediction_mean = float(totals["prediction_mean_abs"]) / count
        ratio = (None if observation_mean <= 0.0
                 else prediction_mean / observation_mean)
        ratios = sorted(float(item) for item in totals.get("ratios") or ())
        return {
            "schema": "dn-observation-scale-comparison-v1",
            "status": "measured",
            "transitions": count,
            "observation_mean_abs": observation_mean,
            "prediction_mean_abs": prediction_mean,
            "ratio": ratio,
            "ratio_basis": "prediction_mean_abs/observation_mean_abs",
            "ratio_per_transition": {
                "count": len(ratios),
                "min": ratios[0] if ratios else None,
                "median": ratios[len(ratios) // 2] if ratios else None,
                "max": ratios[-1] if ratios else None,
            },
            "declared_band": [low, high],
            "inside_declared_band": (
                None if ratio is None else bool(low <= ratio <= high)),
            "unit": "observation-encoded-units",
            "last_transition": totals["last"],
            "note": ("per-transition facts are written into dn_read_path in the "
                     "existing P1 prediction/settlement events; this summary is a "
                     "read-only aggregation and never feeds any decision"),
        }


    def dn_read_summary(self) -> dict[str, Any]:
        """本次运行 DN 读取路径与两侧误差的如实汇总（口径见下）。

        误差口径：DN 侧与加性表侧都取**同一次转移**的
        ``total_absolute_residual``（Σ|真实观察 - 预测|，观察原始单位），
        逐转移配对后统计均值与分位数。DN 前向是"加权和 + clamp"，表达力有限，
        因此 DN 误差比加性表差是**预期结果**，这里只如实统计，不做任何调参。
        """
        counts = dict(sorted(self._dn_path_counts.items()))
        total = sum(counts.values())
        dn_computed = counts.get("dn-action-conditioned", 0) + counts.get(
            "dn-observation-only", 0)
        return {
            "open_report": self.dn_open_report,
            "transitions_observed": total,
            "path_counts": counts,
            "dn_prediction_count": dn_computed,
            "dn_abstain_count": total - dn_computed,
            "dn_error_stats": _residual_stats(self._dn_error_totals),
            "core_error_stats": _residual_stats(self._core_error_totals),
            # "观察量级 vs DN 输出量级"的运行级事实（含声明的可比带与是否落在
            # 带内）：编码合同的量纲问题因此一眼可诊断，而不是靠事后反推。
            "observation_dn_scale": self._dn_scale_summary(),
            "paired_error_deltas": _paired_delta_stats(
                self._dn_error_totals, self._core_error_totals),
            "error_space": "observation-raw (Σ|residual| over all observation dims)",
            "growth_records": [dict(item) for item in self._dn_growth_records],
        }

    # -- DN 误差驱动生长闭环（T14） -------------------------------------------
    # 有界自动循环：每 `_dn_growth_period` 次真实转移最多尝试 K 个变异。
    # 选值理由见 docs/architecture/T14-误差驱动的可回退结构生长-20260909.md：
    # - N = 16：一次生长至少要 4 条证据才能切出 support/holdout；N=8 时 80 次转移
    #   会跑 10 轮，实测把观察器从 48 Hz 压到 38 Hz 并跌破 30 Hz 底线（tier
    #   below_30hz）；N=16 时 5 轮，观察器回到 46.7/43.3 Hz、与"完全不生长"的
    #   基线（48.1/46.1）相差 < 3%，且仍在运行中持续生长；
    # - K = 2（接受额度）：一轮最多让两个维度长结构，且每个都必须过留出门，
    #   因此"接受量"由证据决定，不由我们决定；尝试上限 6 是算力上限。
    _dn_growth_period = 16
    # C5（2026-09-13）：落检查点导出 DN 窗口前，最多等待多少秒让已入队的生长轮跑完。
    # 有界，绝不让检查点无限期阻塞；超时则如实按当前前沿导出，由重启对账失败闭合兜底。
    _dn_checkpoint_drain_seconds = 5.0
    _dn_growth_limit = MAX_CANDIDATES_PER_CYCLE
    _dn_growth_attempts = MAX_ATTEMPTS_PER_CYCLE
    # 解释器线程切换量子（秒）。见 `run()` 里的实测对照：60 Hz 观察要求下，
    # 1 ms 量子让观察线程每帧被 GIL 交接挡住几十毫秒；0.5 ms 即可满足。
    _switch_interval_seconds = 0.0005

    def dn_growth_state(self) -> DNErrorDrivenGrowth | None:
        """当前生长闭环（子图未打开时为 None，此时生长如实不发生）。"""
        return self._dn_growth

    def dn_action_consequence_coverage(self) -> dict[str, Any]:
        """动作条件配对覆盖预检的唯一生产入口（只读转发，不复制逻辑）。

        与生长轮、读取路径共用同一把 ``_dn_graph_lock``：读取期间底层证据窗口/
        图不会被生长线程换走。底层方法只读、不写状态、不训练。

        约束：生长闭环未建立（None）时**显式**返回 ``not_applicable``，绝不用
        ``adequate`` 或空覆盖顶替；底层异常**原样抛出**，绝不吞掉后返回"足够"。
        """
        with self._dn_graph_lock:
            growth = self._dn_growth
            if growth is None:
                return {
                    "schema": ACTION_CONSEQUENCE_COVERAGE_SCHEMA,
                    "scope": "current-window-only",
                    "status": "not_applicable",
                    "reason": "dn-growth-not-started",
                    "policy": None,
                    "window_count": 0,
                    "support_count": 0,
                    "holdout_count": 0,
                    "max_possible_groups": 0,
                    "before_groups_total": None,
                    "groups_with_differing_action_identities": 0,
                    "min_required_groups": None,
                    "holdout_refs": [],
                    "groups": [],
                    "statement": (
                        "not applicable: the DN growth loop is not started for "
                        "this runtime; no coverage is computed"),
                }
            return growth.action_consequence_coverage()

    def dn_growth_summary(self) -> dict[str, Any]:
        """本次运行 DN 结构生长的如实汇总（计数 + 留出误差前后 + 证据条数）。"""
        counts: dict[str, int] = {}
        for record in self._dn_growth_records:
            status = str(record.get("status", "UNKNOWN"))
            counts[status] = counts.get(status, 0) + 1
        # 学习状态显式合同（2026-09-13）：按**唯一推导函数**对全部记录（含旧根/
        # 旧报告里没有该字段的记录）复算 `no_evidence` / `candidate_failed` /
        # `accepted`（以及非候选失败的 rolled_back / failed_closed）。不能归类的
        # 记录显式进入 `learning_status_unclassified`，绝不静默当成候选失败。
        learning_counts: dict[str, int] = {}
        stage_counts: dict[str, int] = {}
        evaluated_total = 0
        precondition_rejected_total = 0
        unclassified: list[dict[str, Any]] = []
        for index, record in enumerate(self._dn_growth_records):
            try:
                learning = classify_growth_learning_status(record)
            except DNGrowthError as exc:
                unclassified.append({
                    "index": index, "status": record.get("status"),
                    "axis": "learning_status",
                    "error": f"{type(exc).__name__}: {exc}"})
            else:
                learning_counts[learning] = learning_counts.get(learning, 0) + 1
            try:
                evaluation = classify_growth_evaluation(record)
            except DNGrowthError as exc:
                unclassified.append({
                    "index": index, "status": record.get("status"),
                    "axis": "evaluation_stage",
                    "error": f"{type(exc).__name__}: {exc}"})
            else:
                stage = evaluation["evaluation_stage"]
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
                evaluated_total += int(bool(evaluation["evaluated"]))
                precondition_rejected_total += int(
                    bool(evaluation["precondition_rejected"]))
        return {
            "schema": "dn-error-driven-growth-v1",
            "learning_status_schema": GROWTH_LEARNING_STATUS_SCHEMA,
            "learning_status_counts": dict(sorted(learning_counts.items())),
            "learning_status_unclassified": unclassified,
            # 评测阶段显式合同（2026-09-13, v2）：结构预筛（precondition）与真正进入
            # 判定（evaluation）分开计数，`evaluated_total` 才是"真实尝试"数。
            "evaluation_stage_schema": GROWTH_EVALUATION_STAGE_SCHEMA,
            "evaluation_stage_counts": dict(sorted(stage_counts.items())),
            "evaluated_total": evaluated_total,
            "precondition_rejected_total": precondition_rejected_total,
            "period_transitions": self._dn_growth_period,
            "max_accepted_per_cycle": self._dn_growth_limit,
            "max_attempts_per_cycle": self._dn_growth_attempts,
            "evidence_window": MAX_EVIDENCE_WINDOW,
            "cycles": self._dn_growth_cycles,
            "growth_started": self._dn_growth is not None,
            "refused": self._dn_growth_refused_reason,
            "cycle_evidence_refusal": self._dn_evidence_refusal,
            "counts": dict(sorted(counts.items())),
            "generations": None if self._dn_growth is None
            else self._dn_growth.generation,
            "evidence_count": None if self._dn_growth is None
            else self._dn_growth.evidence_count,
            "last_holdout": self._dn_growth_last_holdout,
            # 结构健康轴（F2）当时生效的策略：判定数字（`structural_health`）只有配上
            # 阈值才能被解读，因此策略本身必须进报告，而不是只存在于代码版本里。
            # 未启用时为 None（`None` 表示该轴不参与判定，不是"全默认阈值"）。
            "health_policy": self._dn_health_policy_dict(),
            "objective": None if self._dn_growth is None
            else self._dn_growth.objective_report(),
            "readout_contract": None if self._dn_subgraph is None
            else self._dn_subgraph.shape.output_readout,
            # 动作后果验收（2026-09-13）：策略 / 是否处于动作后果模式 / 证据窗口契约。
            # 未启用时策略为 None、模式 False，判定与记录逐位等同修复前。
            "action_consequence_policy": (
                None if self._dn_growth is None
                or self._dn_growth.action_consequence_policy is None
                else self._dn_growth.action_consequence_policy.to_dict()),
            "parameter_consequence_mode": (
                False if self._dn_growth is None
                else self._dn_growth.parameter_consequence_mode),
            # 动作耦合读出优先（本轮）：未启用时策略为 None，隐藏候选排序与载荷
            # 逐位等同修复前。
            "action_coupled_priority_policy": (
                None if self._dn_growth is None
                or self._dn_growth.action_coupled_priority_policy is None
                else self._dn_growth.action_coupled_priority_policy.to_dict()),
            "evidence_window_contract": (
                None if self._dn_growth is None
                else self._dn_growth.window_contract()),
            # 检查点格式（本轮 §B）：每代一条摘要 + **只给回滚目标**留完整图（v3）。
            # 这里把"这份控制态是哪个格式、回滚目标此刻有没有图、完整图按什么节奏
            # 落盘"如实带进运行摘要：读者不必反推，也看得见"配对退化预检此刻是否
            # 可用"（不可用时是失败闭合，不是"没退化"）。
            "verified_snapshot_policy": (
                None if self._dn_growth is None
                else self._dn_growth.verified_snapshot_policy()),
            # §H2/S2+S3 的两条声明（只读回显）：默认值在这里也如实写出，读者不必
            # 反推"这一轮到底是不是整轮持锁 / 预览有没有走轻克隆"。
            "preview_clone_policy": (
                None if self._dn_growth is None
                else self._dn_growth.preview_clone_policy),
            "growth_lock_scope": (
                None if self._dn_growth is None
                else self._dn_growth.growth_lock_scope),
            # 动作条件配对覆盖预检（只读）：经唯一生产入口在 `_dn_graph_lock`
            # 内读取底层生长方法；生长未建立时该入口显式报 not_applicable。
            "action_consequence_coverage": (
                self.dn_action_consequence_coverage()),
            "precheck": {
                "thread": "xiaomeng-dn-precheck",
                "causal_binding": ("same forward_lock, same evidence window, same "
                                   "degraded() judgement as the growth cycle"),
                "signals": self._dn_precheck_signals,
                "evaluations": self._dn_precheck_evaluations,
                "coalesced": max(0, self._dn_precheck_signals
                                 - self._dn_precheck_evaluations),
                "pending_at_stop": max(0, self._dn_precheck_signals
                                       - self._dn_precheck_evaluations),
                "rollback_requests": self._dn_precheck_requests,
                "paced_yields": self._dn_precheck_paced,
                # §B：回滚目标没有随文件带来的完整图（v3 + 重启 + 回退之后的形态）
                # ⇒ 预检测不了。这里如实计数，使"能力暂时不可用"可见、可审计。
                "unavailable": self._dn_precheck_unavailable,
                "last_error": self._dn_precheck_last_error,
                "errors": list(self._dn_precheck_errors),
            },
            "records": [dict(item) for item in self._dn_growth_records],
            "persistence": self._dn_growth_persistence_consistency(),
            "evidence_recovery": dict(self._dn_evidence_recovery_report),
            # §V：帧对齐（只在声明时出现；未声明时报告里连这个键都不写）。
            **({} if not (
                callable(getattr(self, "_task_frame_binding_declared", None))
                and self._task_frame_binding_declared())
               else {"task_frame_binding": self._dn_task_frame_binding_report()}),
            # §AD：时间线回读 + 逐轮在线自检（只在声明时出现；未声明时报告里连这个
            # 键都不写）。它**只读**：不参与任何判定，也不喂给任何学习路径。
            **({} if not (callable(getattr(self, "_timeline_declared", None))
                          and self._timeline_declared())
               else {"timeline": self._dn_timeline_readback_report()}),
            # §AE：对象身份 + 范围声明的逐轮落账（只在声明时出现；未声明时报告里连
            # 这个键都不写）。它**只读**：不参与任何判定，也不喂给任何学习路径。
            **({} if not (callable(getattr(self, "_object_identity_declared", None))
                          and self._object_identity_declared())
               else {"object_identity": self._dn_object_identity_report()}),
            # §AF：资格痕迹的逐轮只读账（只在声明时出现；未声明时报告里连这个键都
            # 不写）。它**只读**：不参与任何判定，也不喂给任何学习路径。
            **({} if not (callable(getattr(self, "_eligibility_tag_declared", None))
                          and self._eligibility_tag_declared()
                          and callable(getattr(getattr(self, "_dn_growth", None),
                                               "eligibility_tag_report", None)))
               else {"eligibility_tag":
                     self._dn_growth.eligibility_tag_report()}),
            # §AG：教学通道的逐轮只读账（只在声明时出现；未声明时报告里连这个键都
            # 不写）。它**只读**：不参与任何判定，也不喂给任何学习路径。
            **({} if not (callable(getattr(self, "_teaching_modulator_declared", None))
                          and self._teaching_modulator_declared()
                          and callable(getattr(getattr(self, "_dn_growth", None),
                                               "teaching_modulator_report", None)))
               else {"teaching_modulator":
                     self._dn_growth.teaching_modulator_report()}),
            # 触发计数的来源与重建依据（本轮修复②）：使"这次生长排程是在哪个计数
            # 上做的、它从哪来"在运行摘要里可直接读到，而不是只活在进程内存里。
            "trigger_counter": {
                **{key: value for key, value in self._dn_trigger_counter_report.items()},
                "current": int(self._dn_evidence_since_cycle),
            },
        }

    @staticmethod
    def _growth_record_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
        """Stable identity used to reconcile a decision with its event."""
        return (
            record.get("operation"), record.get("graph_revision_before"),
            record.get("graph_revision_after"), record.get("created_node_id"),
            record.get("created_edge_id"), record.get("status"),
        )

    def _dn_growth_persistence_consistency(self) -> dict[str, Any]:
        """Report whether in-memory accepted decisions have durable events.

        Revision deltas are only an auxiliary signal: different mutations can
        consume different numbers of graph revisions.  The decision identity
        is reconciled field by field instead.
        """
        runtime_records = [dict(item) for item in self._dn_growth_records]
        runtime_keys = {
            self._growth_record_key(item)
            for item in runtime_records
            if item.get("status") == "ACCEPTED"
        }
        durable_records: list[dict[str, Any]] = []
        audit_error: str | None = None
        try:
            durable_records = [
                dict(event.payload)
                for event in self.events.verify_all()
                if event.source == "production_dn_growth"
            ]
        except Exception as exc:  # report uncertainty; never turn it into PASS
            audit_error = f"{type(exc).__name__}: {exc}"
        durable_keys = {
            self._growth_record_key(item)
            for item in durable_records
            if item.get("status") == "ACCEPTED"
        }
        missing = sorted(runtime_keys - durable_keys, key=repr)
        return {
            "status": ("UNKNOWN" if audit_error else
                       ("PASS" if not missing else "FAIL")),
            "runtime_accepted": len(runtime_keys),
            "durable_accepted": len(durable_keys),
            "missing_decisions": len(missing),
            "missing_keys": [list(key) for key in missing],
            "persistence_failed": self._dn_growth_persistence_failed,
            "errors": list(self._dn_growth_persistence_errors),
            "audit_error": audit_error,
        }

    def _dn_health_policy_dict(self) -> dict[str, Any] | None:
        """当时生效的结构健康策略；未启用时返回 ``None``（不是"全默认阈值"）。"""
        if self._dn_growth is None:
            return None
        policy = self._dn_growth.health_policy
        return None if policy is None else dict(policy.as_dict())

    def _dn_control_evidence_digest(self) -> str:
        # Recovery renumbers the bounded window. Bind durable episode identity,
        # order, the **full action identity** (type + canonical parameters), the
        # action-code contract it was encoded under, and exact values rather than
        # process-local time indices. Dropping type/parameters here would let a
        # restored control claim to match evidence whose parameters differ.
        shape = None if self._dn_subgraph is None else self._dn_subgraph.shape
        encoding = None if shape is None else shape.action_encoding
        schema_digest = (None if shape is None or shape.action_schema is None
                         else shape.action_schema.digest())
        rows = [(e.evidence_ref, e.action, e.action_type, e.intent_document,
                 encoding, schema_digest, e.before, e.after)
                for e in self._dn_evidence_log]
        return hashlib.sha256(json.dumps(rows, ensure_ascii=True,
            separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

    def _dn_window_frontier(self) -> tuple[Any, ...]:
        """证据窗口 + episode 前沿的**廉价身份令牌**（缓存 stamp 用）。

        缓存的旧实现只用 ``(graph.revision, growth_cycles, len(records))`` 做 stamp：
        证据被追加、但还没到生长周期（``len(records)`` / ``growth_cycles`` 不变）时，
        检查点会命中旧缓存并导出**落后于真实证据/episode 前沿的窗口**。这里给出一个
        在同一把 ``_dn_graph_lock`` 内读取的廉价前沿令牌，使缓存命中能够证明
        ``evidence_digest`` / ``evidence_count`` / episode 前沿都未移动：

        - ``_dn_evidence_clock``：每条成功 ``observe`` 的转移在锁内自增，恢复时按
          重建后的条数重置；它是证据窗口的单调追加见证。
        - ``(time_index, evidence_ref, action_type, action)`` 身份元组：``DNTransitionEvidence``
          是 frozen 且由**内容寻址**的 episode 身份重建，同一 ``evidence_ref`` 不可能对应
          不同内容；因此该身份元组相同 ⇒ ``_dn_control_evidence_digest()`` 相同。
        - ``len(self._episode_paths)``：生产运行期每次 ``episodes.persist`` 后自增，是
          本进程内 episode 耐久前沿的单调见证（episode 的唯一写者就是本运行期）。

        刻意**不**在这里重算 ``_dn_control_evidence_digest()`` 或
        ``episodes.load_all()``：那正是每周期被缓存掉的全量序列化/磁盘读取；只在
        stamp 移动、缓存真失效时才重建。令牌只做整数/字符串比较，不做浮点序列化。
        """
        return (
            self._dn_evidence_clock,
            len(self._dn_evidence_log),
            len(self._episode_paths),
            tuple((item.time_index, item.evidence_ref, item.action_type,
                   item.action) for item in self._dn_evidence_log),
        )

    def _dn_window_snapshot(self) -> dict[str, Any] | None:
        """Capture graph + control + evidence frontier as one consistent window.

        Everything is read under the single ``_dn_graph_lock`` that the growth
        worker also holds for a whole cycle, so the exported ``graph_hash`` and
        the exported ``control_state()`` describe the same graph revision and
        the graph can never be ahead of a control recorded in the same window
        (which would be a false recovery).  Returns ``None`` when growth is not
        active, in which case no control is exported at all.

        The serialization is cached against a cheap change stamp (graph
        revision + growth-cycle/decision counters + the evidence/episode
        frontier token from :meth:`_dn_window_frontier`).  The stamp is read
        **inside** ``_dn_graph_lock`` so a concurrent evidence append cannot be
        missed, and a cached window is only reused when that token proves the
        ``evidence_digest`` / ``evidence_count`` / episode frontier have not
        moved; otherwise the window is rebuilt.  This keeps the per-transition
        checkpoint path from re-serializing the full control state while never
        exporting a window that lags the real evidence frontier.

        The snapshot is taken at build time; the async checkpoint worker writes
        it later, so a graph mutation in between is still possible.  That
        residual window is detected on restore by
        :data:`DN_GROWTH_WINDOW_SCHEMA` reconciliation and fails closed instead
        of being silently reset.
        """
        if self._dn_growth is None or self._dn_subgraph is None:
            return None
        # C5（2026-09-13）：快照前先 **drain** 已入队的生长轮。否则导出的
        # control/window 可能停在"队列里还有一轮没跑完"的中途前沿，与最新
        # episode/graph 前沿不对账。绝不在生长线程自身上 drain（会自等）。
        # drain 在**取锁之前**完成：锁内绝不等待 worker/join（避免死锁）。
        #
        # §C 只读分相计时：drain 的**实等时长**与它是否超时如实记下来
        # （它发生在检查点元数据构建里，也就是调度器周期线程上）。
        worker = self._dn_growth.worker_thread
        if worker is not None and current_thread() is not worker:
            _drain_started = time.perf_counter()
            _drained = True
            try:
                _drained = self._dn_growth.wait_for_growth(
                    timeout=self._dn_checkpoint_drain_seconds)
            except Exception:  # noqa: BLE001 - drain 失败不阻塞检查点，失败闭合由对账兜底
                _drained = False
            _note_cycle_phase(self, "checkpoint.growth_drain",
                              time.perf_counter() - _drain_started)
            if not _drained:
                _note_phase(self, "checkpoint.growth_drain_timeout_count", 0.0)
        _lock_started = time.perf_counter()
        with self._dn_graph_lock:
            _note_cycle_phase(self, "checkpoint.graph_lock_wait",
                              time.perf_counter() - _lock_started)
            graph = self._dn_subgraph.graph
            revision = int(graph.revision)
            # stamp 与缓存检查都在锁内：否则并发的证据追加可能在"读 stamp"与
            # "用缓存"之间发生，命中一个证据前沿已经落后的旧窗口。
            stamp = (revision, self._dn_growth_cycles,
                     len(self._dn_growth_records), self._dn_window_frontier())
            cached = self._dn_window_cache
            if cached is not None and self._dn_window_stamp == stamp:
                _note_phase(self, "checkpoint.window_cache_hit_count", 0.0)
                return dict(cached)
            _rebuild_started = time.perf_counter()
            graph_hash = graph.snapshot().snapshot_hash
            evidence_digest = self._dn_control_evidence_digest()
            episode_ids = sorted(e.episode_id for e in self.episodes.load_all())
            control = self._dn_growth.control_state()
            _note_cycle_phase(self, "checkpoint.window_rebuild",
                              time.perf_counter() - _rebuild_started)
            window = {
                "window_schema": DN_GROWTH_WINDOW_SCHEMA,
                "graph_hash": graph_hash,
                "graph_revision": revision,
                "evidence_digest": evidence_digest,
                "evidence_count": len(self._dn_evidence_log),
                "episode_ids": episode_ids,
            }
            window["window_digest"] = hashlib.sha256(json.dumps(
                window, ensure_ascii=True, separators=(',', ':'),
                allow_nan=False).encode('utf-8')).hexdigest()
            # 只读附加审计字段：**不进入 window_digest**（digest 的输入键集是既有契约，
            # 追加进摘要会破坏既有自洽复算）。
            window["evidence_window_contract"] = self._dn_growth.window_contract()
            # 触发计数（本轮修复②）：自上一次生长周期触发以来新接纳（observe 成功）
            # 的证据条数。它是**调度事实**，必须与窗口一起耐久——修复前它只存活在
            # 进程内存里、每次启动归零，于是真机每轮只累计 11–12 条（< 周期 16），
            # 跨轮也永远凑不满一个周期，一次生长都没跑过。与
            # `evidence_window_contract` 一样是只读附加字段，不进入 window_digest。
            window["evidence_since_cycle"] = int(self._dn_evidence_since_cycle)
            window.update(control)
            self._dn_window_cache = window
            self._dn_window_stamp = stamp
            return window

    def _refuse_dn_growth(self, reason: str) -> None:
        """Refuse to start the growth loop; preserve the durable control.

        Called when the recovered evidence set cannot be rebuilt completely.
        Growth is left off so the subject keeps running read-only, and the
        previously durable graph/control/checkpoint are not replaced by empty
        evidence.  The refusal is recorded as a real system event when the event
        store can accept it; a failed audit write never re-opens growth.
        """
        self._dn_growth_refused_reason = str(reason)
        self._dn_growth = None
        self._dn_evidence_log = []
        self._dn_evidence_clock = 0
        report = dict(self._dn_evidence_recovery_report)
        report["status"] = "FAILED_CLOSED"
        report["growth_started"] = False
        report["refused_reason"] = self._dn_growth_refused_reason
        self._dn_evidence_recovery_report = report
        try:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_dn_growth_refused",
                payload={
                    "schema": "dn-growth-refused-v1",
                    "status": "FAILED_CLOSED",
                    "reason": self._dn_growth_refused_reason,
                    "growth_started": False,
                    "durable_control_preserved": True,
                    "evidence_recovery": dict(report),
                })
        except Exception:  # noqa: BLE001 - the refusal must hold even if the audit write fails
            self._dn_growth_persistence_errors.append(
                "dn-growth-refusal event could not be persisted")

    @staticmethod
    def _dn_trigger_counter_reconciliation(
        control: Any, *, appended: Any, period: int,
    ) -> tuple[int | None, str | None]:
        """Rebuild the durable DN trigger counter (one implementation).

        The exported control window carries ``evidence_since_cycle``: the number
        of newly accepted evidence transitions observed since the last period
        trigger.  ``appended`` is the number of recovered transitions that were
        durably appended **after** that window was written (the runtime counts
        them while restoring the evidence window).  The reconstruction is
        therefore exactly ``persisted counter + appended``:

        * the window's own evidence is never counted twice (it is already
          represented by the persisted counter), and
        * evidence accumulated after the window is never dropped (otherwise a
          real run could never complete a period across a restart — the defect
          this counter exists to remove).

        Nothing is guessed.  A value that cannot be reconciled is refused with a
        stable reason and the caller must keep growth off:

        * ``trigger-counter-missing``: a running-checkpoint window without the
          field — the counter was never durably recorded for this data root;
        * ``trigger-counter-invalid``: non-int / negative persisted value, or a
          non-int / negative ``appended`` count (the two sides must describe the
          same evidence frontier);
        * ``trigger-counter-not-below-period``: the recorded value is already at
          or beyond the period, so window and counter contradict each other
          (a live counter would have been reset at the trigger).

        The period/limit/attempt numbers are untouched: this function only
        reconstructs the count they are compared against.
        """
        if type(period) is not int or period <= 0:
            return None, "trigger-counter-invalid"
        if not isinstance(control, Mapping):
            return None, "trigger-counter-invalid"
        if "evidence_since_cycle" not in control:
            return None, "trigger-counter-missing"
        raw = control.get("evidence_since_cycle")
        if type(raw) is not int or raw < 0:
            return None, "trigger-counter-invalid"
        if raw >= period:
            return None, "trigger-counter-not-below-period"
        if type(appended) is not int or appended < 0:
            return None, "trigger-counter-invalid"
        return raw + appended, None

    def _start_dn_growth(self) -> None:
        """在子图打开之后建立生长闭环，并从**已持久化**的真实 episode 恢复证据。

        恢复失败（缺帧文件、编码异常）一律失败闭合：生长闭环保持 None，于是后续
        每一次转移都只做读取路径记录，生长如实不发生——绝不伪造证据。失败时**不**
        用空证据重建 control，也不覆盖已持久化的 graph/control/checkpoint。

        生长跑在**独立后台线程**上（`xiaomeng-dn-growth`）：一轮生长要在留出集上
        反复前向并多次 `commit_mutation`（实测 0.4–1.4 s），若在转移结算线程里同步
        做，会饿死观察线程（实测 capture_hz 由 46 掉到 30、tier 降到 degraded_30hz）。
        转移线程只做入队（常数代价），判定机制本身没有任何变化。
        """
        if self._dn_subgraph is None:
            self._dn_growth = None
            return
        # 结构健康轴（F2）在生产侧显式启用：留出门只看"误差降了没有"，它看不见
        # "信息被压掉没有"（实测 T44-C：误差降 3.6 倍的候选把有效维数从 63 压到 11）。
        # 策略阈值是**相对**的（与提交前的同一张图比较），因此不同形状/尺度的工作区间
        # 都适用，不引入全局常数。
        #
        # `allow_clamp_rise_with_gain=False` 是**按验收口径定的**，不是随手取的值：
        # T45 §3 的验收句写的是"**不得用 clamp 率换误差收益**"。模块默认是 True
        # （误差改善可以豁免 clamp 上升），那样第 3 条硬拒条件在"误差降了、clamp 却涨了"
        # 这种情形下永远不会触发——而那正是这条条件被设计来拦下的退化形态。因此生产侧
        # 取严格值：clamp 上升超过上限即拒，不接受"用坍缩换误差"的辩解。
        #
        # `action_domain` 由**知道动作域的那一层**声明（这里是动作域的唯一权威
        # `core_bridge.action_domain`），生长模块不猜、也不从证据里反推。
        #
        # 目标口径（F3）：**本版本关闭**（用模块默认的"原始单位逐维求和"）。
        #
        # 为什么关掉（T63 §4/§4.1 的实测，不是口味问题）：信息门的判据是"这一维在这批
        # 经历里有没有**状态转移**"。可一个维完全可以**一点都不变、却被预测错得很离谱**
        # （常数偏置）——而修这种维只需要一个常数（`Δbasis = mean(残差)`），是**最便宜、
        # 收益最大**的修正。实测（`data/t60-paired-gate`，同一批证据 + 同一张创世图 +
        # 同样 10 轮内存生长）：维 142/147/137/0 在信息门里被判"死"（`after == before`），
        # 因此生长永远不去修它们；它们的误差合计 274，占全部误差 873 的 **31%**。
        # 一旦不设门，这四个维**一次就被修好**（88.61→6.87、81.57→1.42、76.20→0.62）。
        # 结果：不设门 E 5.9008 → **0.7671（−87.0%）**；只开信息门 → **2.5517（−56.8%）**，
        # **差 3.3 倍**。F2 健康轴与 T60 逐维判据实测几乎中性（2.5519 / 2.5235）。
        #
        # 这也修正了 T43-B/T51 的框架：当年把"给从不变化的维长 basis"当成**浪费**，
        # 但**对一个不变的维，常数预测本来就是对的**；真正的病是 674 倍的量级差。
        #
        # 模块 `neural/growth_objective.py` 与它的 14 条测试**保留**（口径本身没有错，
        # 只是"用'有没有转移'当唯一判据"是错的）；`objective_version` 仍然逐条落账，
        # 因此新旧口径的误差记录不会被静默混算。
        #
        # 要重新打开它，前提是先给出**修正过的判据**（例如"该维不变**且**它当前已经被
        # 预测得足够好"才排除——"足够好"要用相对量而不是新常数），并且实测证明
        # E 不再被抬高。在那之前，生产用默认口径。
        #
        # `action_domain` 由**知道动作域的那一层**声明（这里是动作域的唯一权威
        # `core_bridge.action_domain`），生长模块不猜、也不从证据里反推。
        self._dn_growth = DNErrorDrivenGrowth(
            self._dn_subgraph,
            health_policy=HealthPolicy(allow_clamp_rise_with_gain=False),
            action_domain=tuple(self._core_bridge.action_domain),
            # 观察维序与**本条通道的声明**一致：声称了别的观察编码的身体
            # （例如文字）用它自己声明的维度名，未声明时逐位等于内置视觉维序。
            observation_dimensions=self._observation_dimensions,
            # 逐维配对判据（T60）：**人是怎么学的** —— 人调准了一样东西，保留它的条件是
            # "我刚修的那样确实变好了 + 别处没明显变坏"，他不会要求"全身 148 项指标的
            # 总账必须显著变好"才肯保留。旧判据把"显著变好"作用在总账上，于是中维与小维
            # 的修正永远学不进去。打开后新增一条"候选自己那一维的配对改善"检验，
            # **总账守卫继续保留**（不得被拖差），`fraction ≥ 2/3` 也保留。
            paired_dimension_gate=True,
            # 显式候选公平性策略**直接来自 config**（不读进程内全局上下文）。
            # 默认 None = 修复前调度；显式给出时策略进入生长闭环并写进控制态/检查点。
            fairness_policy=self.config.dn_candidate_fairness_policy,
            # 显式多坐标联合读出策略同样**直接来自 config**，默认 None = 不提出
            # 联合候选（既有行为逐位不变）。
            joint_policy=self.config.dn_joint_readout_policy,
            # 联合候选公平调度（本轮）同样**直接来自 config**：默认 None = 修复前
            # 的选择顺序；显式给出时在同一预算内轮转，不读任何全局上下文。
            joint_candidate_fairness_policy=(
                self.config.dn_joint_candidate_fairness_policy),
            # 动作后果验收策略（2026-09-13）：默认 None = 该轴不参与。显式给出时
            # 进入动作后果模式（声明参数编码 + 显式 joint policy 同时成立）。
            action_consequence_policy=self.config.dn_action_consequence_policy,
            # 动作耦合读出优先（本轮）：同样**直接来自 config**，默认 None =
            # 修复前的隐藏候选排序（逐位不变）。
            action_coupled_priority_policy=(
                self.config.dn_action_coupled_priority_policy),
            # 有界可学投影读出（D1/R2）与最小效应量（D1/R3）：同样**直接来自
            # config**，默认 None = 修复前行为（逐位不变）。
            projection_policy=self.config.dn_projection_readout_policy,
            # M1+M3（R2）：门控分层读出（默认 None = 关闭，逐位不变）。上下文维由
            # 生长模块按**本条通道自己声明的**观察维序解析（同一份分桶实现）；
            # 解析不出来即拒绝构造。
            gated_readout_policy=self.config.dn_gated_readout_policy,
            # R2e：门控候选的尝试顺序（默认 None = 修复前的统一排序，逐位不变）。
            gated_attempt_priority_policy=(
                self.config.dn_gated_attempt_priority_policy),
            # §L：投影候选的预览/尝试优先级（默认 None = 修复前的顺序，逐位不变）。
            projection_preview_priority_policy=(
                self.config.dn_projection_preview_priority_policy),
            acceptance_effect_policy=self.config.dn_acceptance_effect_policy,
            # K1（§K）：判定监督（默认 None = 关闭，逐位不变）。目标维由生长模块
            # 按**本条通道自己声明的**观察维序解析；解析不出来即拒绝构造。
            verdict_supervision=self.config.dn_verdict_supervision_policy,
            # §Q：被监督维覆盖（默认 None = 关闭，扫描/尝试顺序逐位不变）。被覆盖的
            # 维由生长模块直接从上面那份判定监督声明的目标维取（同一份解析）——
            # 生产侧不另传维名，因此两份名单不可能不一致。
            supervised_dimension_coverage=(
                self.config.dn_supervised_dimension_coverage_policy),
            # §V：任务目标的输入帧对齐（默认 None = 关闭，证据构造逐位不变）。
            task_frame_binding=self.config.dn_task_frame_binding_policy,
            # §AD：时间线存储（默认 None = 关闭，判定口径与回读逐位不变）。
            timeline=self.config.dn_timeline_policy,
            # §AE：对象身份 + 范围声明（默认 None = 关闭，令牌与逐轮落账都不出现）。
            object_identity=self.config.dn_object_identity_policy,
            # §AF：资格痕迹（默认 None = 关闭，一个 tag 都不算、一个候选都不改）。
            # 任务内容维名**只有一个来源**：这条通道自己声明的编码合同（见
            # `_dn_eligibility_content_dimensions`）——生长模块不猜维名、不猜下标。
            eligibility_tag=self.config.dn_eligibility_tag_policy,
            eligibility_content_dimensions=(
                self._dn_eligibility_content_dimensions()),
            # §AG：教学通道（默认 None = 关闭，一个 gate 都不算、一个候选都不改）。
            # 判定只从证据对象自己的字段读（帧里的判定维**不进**门）；与判定监督
            # **互斥**（配置层已拒绝同开，生长模块里再拒绝一次）。
            teaching_modulator=self.config.dn_teaching_modulator_policy,
            # §AI：信用目标（默认 None = 关闭，目标口径与维序逐位不变）。目标维由生长
            # 模块按**本条通道自己声明的**观察维序解析；解析不出来即拒绝构造。门只有
            # 一个来源（上面那条 E2 声明），列仍由 E1 的 tag 限住。
            credit_target=self.config.dn_credit_target_policy,
            candidate_evidence_writer=self._persist_dn_candidate_evidence,
            # §H2/S2：预览轻克隆（默认 None = 关闭，逐位不变）。
            preview_clone_policy=self.config.dn_preview_clone_policy,
            # §H2/S3：图锁作用域（默认 whole-cycle = 整轮持锁，逐位不变）。声明
            # `preview-outside-lock` 时把**同一把图锁的探针**交给生长模块，由它在
            # 每次图变异事务处取锁；外层 worker 不再整轮持有（见 `start_worker`）。
            growth_lock_scope=self.config.dn_growth_lock_scope,
            mutation_lock=self._growth_lock_probe,
        )
        # §V：帧对齐声明（运行时侧只读持有；未声明时为 None ⇒ 下面所有路径都不进入）。
        self._dn_task_frame_binding_policy = (
            self.config.dn_task_frame_binding_policy)
        recovered = self._recover_dn_evidence()
        recovery_report = self._dn_evidence_recovery_report
        if recovery_report.get("status") != "READY":
            # Fail closed: never observe an empty or partial evidence set over a
            # durable control that was built from a complete one.  Growth stays
            # off (read-only path only) and the old graph/control/checkpoint are
            # left untouched; starting growth here would silently overwrite them
            # with empty evidence.
            self._refuse_dn_growth(
                f"evidence recovery {recovery_report.get('status')}: "
                f"{recovery_report.get('error') or 'unknown'}")
            return
        self._dn_evidence_log = list(recovered)
        # 时间索引必须严格递增：恢复出来的证据排在前面，新转移接在后面。
        self._dn_evidence_clock = len(self._dn_evidence_log)
        for item in self._dn_evidence_log:
            try:
                self._dn_growth.observe(item)
            except Exception as exc:  # noqa: BLE001 - 单条恢复证据不可观察 = 失败闭合
                # A single unobservable recovered item would silently shrink the
                # recovered set; refuse growth instead of continuing past it.
                self._refuse_dn_growth(
                    f"recovered evidence {item.evidence_ref} could not be "
                    f"observed: {type(exc).__name__}: {exc}")
                return
        control = self._subject_metadata.get("dn_growth_control")
        self._dn_control_restore = "legacy-missing"
        if isinstance(control, dict):
            episode_ids = sorted(e.episode_id for e in self.episodes.load_all())
            saved_ids = control.get('episode_ids')
            if not isinstance(saved_ids, list) or not set(saved_ids) <= set(episode_ids):
                raise RuntimeError('DN control episode frontier lost records; explicit recovery required')
            current_hash = self._dn_subgraph.graph.snapshot().snapshot_hash
            is_window = control.get("window_schema") == DN_GROWTH_WINDOW_SCHEMA
            if control.get("graph_hash") != current_hash:
                if is_window:
                    # The running checkpoint records graph + control together, so
                    # a durable graph that no longer matches means the control is
                    # a stale prefix of a graph that has advanced.  Applying it
                    # would be a false recovery; silently resetting to legacy
                    # defaults would drop scheduler state.  Fail closed, preserve
                    # the durable graph/control, and report the unresolved window.
                    self._refuse_dn_growth(
                        "DN growth window inconsistent with the durable graph: "
                        f"control graph_hash={control.get('graph_hash')!r} "
                        f"revision={control.get('graph_revision')!r} but durable "
                        f"graph_hash={current_hash!r} "
                        f"revision={self._dn_subgraph.graph.revision}; growth "
                        "refused, durable graph/control preserved, explicit "
                        "recovery required")
                    self._dn_control_restore = "refused-window-mismatch"
                    return
                if saved_ids != episode_ids:
                    # Legacy control without a window schema: an interrupted run
                    # can durably append episodes after its last clean checkpoint.
                    # The current graph and reconstructed evidence are
                    # authoritative; never apply stale rejection ages or rollback
                    # generations to that later frontier.
                    self._dn_control_restore = "rebuilt-after-episode-advance"
                else:
                    # Legacy behavior: the neural archive is authoritative and
                    # only scheduler state is discarded (kept for old data roots).
                    self._dn_control_restore = "discarded-graph-mismatch"
            else:
                # Candidate fairness is part of the durable scheduler contract.  A
                # restart must open the graph under exactly the recorded policy;
                # an unknown or conflicting policy is refused explicitly instead of
                # silently rescheduling the same evidence under different rules.
                configured_fairness = (
                    None if self.config.dn_candidate_fairness_policy is None
                    else self.config.dn_candidate_fairness_policy.to_dict())
                if control.get("fairness_policy") != configured_fairness:
                    raise RuntimeError(
                        "DN candidate fairness policy mismatch: the durable control "
                        f"records {control.get('fairness_policy')!r} but the runtime "
                        f"config declares {configured_fairness!r}; refusing to open "
                        "the learned graph under a different scheduler (pass the "
                        "recorded policy or create a new data root)")
                configured_joint = (
                    None if self.config.dn_joint_readout_policy is None
                    else self.config.dn_joint_readout_policy.to_dict())
                # 多坐标联合读出策略也属于耐久调度契约：旧控制态没有该键（None），
                # 在未启用联合的实例上兼容；启用时逐字对账，冲突失败闭合。
                if control.get("joint_policy") != configured_joint:
                    raise RuntimeError(
                        "DN joint readout policy mismatch: the durable control "
                        f"records {control.get('joint_policy')!r} but the runtime "
                        f"config declares {configured_joint!r}; refusing to open "
                        "the learned graph under a different candidate family")
                configured_joint_fairness = (
                    None if self.config.dn_joint_candidate_fairness_policy is None
                    else self.config.dn_joint_candidate_fairness_policy.to_dict())
                # 联合候选公平调度也属于耐久调度契约：旧控制态没有该键（None），
                # 在未启用的实例上兼容；启用时逐字对账，冲突失败闭合。
                if control.get("joint_candidate_fairness_policy") \
                        != configured_joint_fairness:
                    raise RuntimeError(
                        "DN joint candidate fairness policy mismatch: the durable "
                        f"control records "
                        f"{control.get('joint_candidate_fairness_policy')!r} but the "
                        f"runtime config declares {configured_joint_fairness!r}; "
                        "refusing to open the learned graph under a different "
                        "joint candidate scheduler")
                configured_consequence = (
                    None if self.config.dn_action_consequence_policy is None
                    else self.config.dn_action_consequence_policy.to_dict())
                # 动作后果验收策略也属于耐久判定契约：旧控制态没有该键（None），
                # 在未启用的实例上兼容；启用时逐字对账，冲突失败闭合。
                if control.get("action_consequence_policy") != configured_consequence:
                    raise RuntimeError(
                        "DN action consequence policy mismatch: the durable control "
                        f"records {control.get('action_consequence_policy')!r} but the "
                        f"runtime config declares {configured_consequence!r}; "
                        "refusing to open the learned graph under a different "
                        "action-consequence gate")
                configured_coupled = (
                    None if self.config.dn_action_coupled_priority_policy is None
                    else self.config.dn_action_coupled_priority_policy.to_dict())
                # 动作耦合读出优先也属于耐久调度契约：旧控制态没有该键（None），
                # 在未启用的实例上兼容；启用时逐字对账，冲突失败闭合。
                if control.get("action_coupled_priority_policy") != configured_coupled:
                    raise RuntimeError(
                        "DN action-coupled priority policy mismatch: the durable "
                        f"control records "
                        f"{control.get('action_coupled_priority_policy')!r} but the "
                        f"runtime config declares {configured_coupled!r}; refusing to "
                        "open the learned graph under a different candidate order")
                configured_projection = (
                    None if self.config.dn_projection_readout_policy is None
                    else self.config.dn_projection_readout_policy.to_dict())
                # 有界可学投影读出也属于耐久契约：旧控制态没有该键（None），在未启用
                # 的实例上兼容；启用时逐字对账（界也是策略的一部分），冲突失败闭合。
                if control.get("projection_policy") != configured_projection:
                    raise RuntimeError(
                        "DN projection readout policy mismatch: the durable control "
                        f"records {control.get('projection_policy')!r} but the runtime "
                        f"config declares {configured_projection!r}; refusing to open "
                        "the learned graph under a different candidate family/bounds")
                configured_gated = (
                    None if self.config.dn_gated_readout_policy is None
                    else self.config.dn_gated_readout_policy.to_dict())
                # M1+M3（R2）门控分层读出也属于耐久候选族契约：旧控制态没有该键
                # （None），在未启用的实例上兼容；启用时逐字对账（上下文维是策略的
                # 一部分），冲突失败闭合。`restore_control_state` 里还有同一份对账
                # （生长模块自己那一层），这里是生产侧显式的第一道。
                if control.get("gated_readout_policy") != configured_gated:
                    raise RuntimeError(
                        "DN gated readout policy mismatch: the durable control "
                        f"records {control.get('gated_readout_policy')!r} but the "
                        f"runtime config declares {configured_gated!r}; refusing to "
                        "open the learned graph under a different branch context")
                configured_effect = (
                    None if self.config.dn_acceptance_effect_policy is None
                    else self.config.dn_acceptance_effect_policy.to_dict())
                # 最小效应量同属判据契约：旧控制态没有该键（None），未启用时兼容；
                # 启用时逐字对账，冲突失败闭合（同一份图不能在另一条判据下继续生长）。
                if control.get("acceptance_effect_policy") != configured_effect:
                    raise RuntimeError(
                        "DN acceptance effect policy mismatch: the durable control "
                        f"records {control.get('acceptance_effect_policy')!r} but the "
                        f"runtime config declares {configured_effect!r}; refusing to "
                        "open the learned graph under a different acceptance criterion")
                configured_supervision = (
                    None if self.config.dn_verdict_supervision_policy is None
                    else self.config.dn_verdict_supervision_policy.to_dict())
                # K1（§K）判定监督属于**目标口径契约**：旧控制态没有该键（None），
                # 在未启用的实例上兼容；启用时逐字对账，冲突失败闭合（同一份图不能
                # 在另一套监督目标下继续生长——那会让历史误差与新一代误差不可比）。
                if control.get("verdict_supervision") != configured_supervision:
                    raise RuntimeError(
                        "DN verdict supervision policy mismatch: the durable control "
                        f"records {control.get('verdict_supervision')!r} but the "
                        f"runtime config declares {configured_supervision!r}; refusing "
                        "to open the learned graph under a different supervised target")
                configured_coverage = (
                    None if self.config.dn_supervised_dimension_coverage_policy is None
                    else self.config.dn_supervised_dimension_coverage_policy.to_dict())
                # §Q 被监督维覆盖属于**候选顺序契约**：旧控制态没有该键（None），
                # 在未启用的实例上兼容；启用时逐字对账，冲突失败闭合（同一份图不能
                # 在另一套维扫描/尝试顺序下继续生长——那会让"哪一维先被试"的历史
                # 不可比）。`restore_control_state` 里还有同一份对账（生长模块自己
                # 那一层），这里是生产侧显式的第一道。
                if control.get("supervised_dimension_coverage") != configured_coverage:
                    raise RuntimeError(
                        "DN supervised dimension coverage policy mismatch: the "
                        "durable control records "
                        f"{control.get('supervised_dimension_coverage')!r} but the "
                        f"runtime config declares {configured_coverage!r}; refusing to "
                        "open the learned graph under a different dimension order")
                configured_task_frame = (
                    None if self.config.dn_task_frame_binding_policy is None
                    else self.config.dn_task_frame_binding_policy.to_dict())
                # §V 帧对齐属于**输入帧契约**：旧控制态没有该键（None），在未启用的
                # 实例上兼容；启用时逐字对账，冲突失败闭合（同一份图不能在"任务目标
                # 配到另一帧"的口径下继续生长——那会让历史误差与新一代误差不可比）。
                if control.get("task_frame_binding") != configured_task_frame:
                    raise RuntimeError(
                        "DN task frame binding policy mismatch: the durable control "
                        f"records {control.get('task_frame_binding')!r} but the "
                        f"runtime config declares {configured_task_frame!r}; refusing "
                        "to open the learned graph under a different input frame")
                configured_timeline = (
                    None if self.config.dn_timeline_policy is None
                    else self.config.dn_timeline_policy.to_dict())
                # §AD 时间线属于**判定口径契约**：旧控制态没有该键（None），在未启用
                # 的实例上兼容；启用时逐字对账，冲突失败闭合（同一份图不能在"判定按
                # 位置读"与"判定取证据字段"两种口径下继续生长）。
                if control.get("timeline") != configured_timeline:
                    raise RuntimeError(
                        "DN timeline policy mismatch: the durable control records "
                        f"{control.get('timeline')!r} but the runtime config "
                        f"declares {configured_timeline!r}; refusing to open the "
                        "learned graph under a different verdict readback")
                configured_object_identity = (
                    None if self.config.dn_object_identity_policy is None
                    else self.config.dn_object_identity_policy.to_dict())
                # §AE 对象身份属于**身份口径契约**：旧控制态没有该键（None），在未启用
                # 的实例上兼容；启用时逐字对账，冲突失败闭合（同一份图不能在"对象的
                # 范围由帧合同声明"与"范围未声明"两种口径下继续生长——同一个令牌会
                # 代表两个不同的块）。
                if control.get("object_identity") != configured_object_identity:
                    raise RuntimeError(
                        "DN object identity policy mismatch: the durable control "
                        f"records {control.get('object_identity')!r} but the runtime "
                        f"config declares {configured_object_identity!r}; refusing "
                        "to open the learned graph under a different object identity")
                configured_eligibility_tag = (
                    None if self.config.dn_eligibility_tag_policy is None
                    else self.config.dn_eligibility_tag_policy.to_dict())
                # §AF 资格痕迹属于**候选列口径契约**：第二段的列筛选会改变"哪一列被
                # 试过"的历史，第一段的落账也挂在同一个口径上 ⇒ 旧控制态没有该键
                # （None）时兼容；启用时逐字对账，冲突失败闭合。
                if control.get("eligibility_tag") != configured_eligibility_tag:
                    raise RuntimeError(
                        "DN eligibility tag policy mismatch: the durable control "
                        f"records {control.get('eligibility_tag')!r} but the runtime "
                        f"config declares {configured_eligibility_tag!r}; refusing "
                        "to open the learned graph under a different eligibility tag")
                configured_modulator = (
                    None if self.config.dn_teaching_modulator_policy is None
                    else self.config.dn_teaching_modulator_policy.to_dict())
                # §AG 教学通道属于**写入口径契约**：门会改变"哪一批行被写进结构"的
                # 历史 ⇒ 旧控制态没有该键（None）时兼容；启用时逐字对账，冲突失败闭合。
                if control.get("teaching_modulator") != configured_modulator:
                    raise RuntimeError(
                        "DN teaching modulator policy mismatch: the durable control "
                        f"records {control.get('teaching_modulator')!r} but the "
                        f"runtime config declares {configured_modulator!r}; refusing "
                        "to open the learned graph under a different write gate")
                configured_credit_target = (
                    None if self.config.dn_credit_target_policy is None
                    else self.config.dn_credit_target_policy.to_dict())
                # §AI 信用目标属于**目标口径 + 候选顺序契约**：目标维与它的优先前缀会
                # 改变"哪一维被写进结构"的历史 ⇒ 旧控制态没有该键（None）时兼容；
                # 启用时逐字对账，冲突失败闭合。
                if control.get("credit_target") != configured_credit_target:
                    raise RuntimeError(
                        "DN credit target policy mismatch: the durable control "
                        f"records {control.get('credit_target')!r} but the runtime "
                        f"config declares {configured_credit_target!r}; refusing to "
                        "open the learned graph under a different credit target")
                if not self._dn_growth.restore_control_state(control):
                    raise RuntimeError(
                        'invalid DN growth control snapshot (policy or state '
                        'inconsistent with the durable control)')

                # The graph is unchanged, so the restored scheduler state is
                # valid.  Episodes durably appended after the checkpoint are
                # observed on top of the restored window instead of discarding
                # the scheduler state (which would be a silent reset).
                known = {e.evidence_ref for e in self._dn_growth.evidence}
                appended = 0
                for item in recovered:
                    if item.evidence_ref in known:
                        continue
                    try:
                        self._dn_growth.observe(item)
                    except Exception as exc:  # noqa: BLE001 - fail closed
                        self._refuse_dn_growth(
                            f"post-checkpoint evidence {item.evidence_ref} could "
                            f"not be observed: {type(exc).__name__}: {exc}")
                        self._dn_control_restore = "refused-window-append"
                        return
                    known.add(item.evidence_ref)
                    appended += 1
                self._dn_evidence_log = list(self._dn_growth.evidence)
                if (appended == 0
                        and self._dn_control_evidence_digest()
                        != control.get('evidence_digest')):
                    raise RuntimeError('invalid saved DN evidence digest')
                self._dn_evidence_clock = max(
                    (e.time_index for e in self._dn_evidence_log), default=-1) + 1
                self._dn_control_restore = (
                    "restored" if appended == 0 else "restored-and-advanced")
                # 触发计数的耐久重建（本轮修复②）：控制态窗口记录了"导出那一刻
                # 自上次生长周期以来新接纳的证据条数"，窗口之后新恢复出来的证据
                # （appended）同样是"新接纳"。两件事必须同时成立：窗口里的旧证据
                # **不得被重复计数**，窗口之后已累积的新证据数**不得丢失**——真机
                # 每轮只累计 11–12 条，丢一条就永远凑不满一个周期。任何不自洽
                # （字段缺失/类型不符/为负/已达周期）一律失败闭合：写明原因并让
                # 生长**不启动**，绝不用 0 或"整个窗口"顶替。
                restored, reason = self._dn_trigger_counter_reconciliation(
                    control, appended=appended,
                    period=self._dn_growth_period)
                if reason is not None:
                    self._dn_trigger_counter_report = {
                        "status": "REFUSED-INCONSISTENT",
                        "reason": reason,
                        "saved": control.get("evidence_since_cycle"),
                        "appended": appended,
                        "restored": None,
                        "period": self._dn_growth_period,
                        "window_schema": control.get("window_schema"),
                        "basis": (
                            "running-checkpoint window must carry the trigger "
                            "counter; window and counter are not reconcilable"),
                    }
                    self._refuse_dn_growth(
                        "DN growth trigger counter is not consistent with the "
                        f"durable window: reason={reason}, "
                        f"evidence_since_cycle={control.get('evidence_since_cycle')!r}, "
                        f"appended_since_window={appended}, "
                        f"period={self._dn_growth_period}, "
                        f"window_schema={control.get('window_schema')!r}; growth is "
                        "refused instead of guessing the accumulated evidence count")
                    self._dn_control_restore = (
                        "refused-trigger-counter-inconsistent")
                    return
                self._dn_evidence_since_cycle = restored
                self._dn_trigger_counter_report = {
                    "status": "PERSISTED-RESTORED",
                    "reason": None,
                    # 重建是一次**加**：appended 的条目只算一次（窗口内的条目已经
                    # 含在 saved 里）。重建值可能因此 ≥ 周期（例如崩溃发生在检查点
                    # 写入之后），此时下一次接纳会立即触发**至多一次**尝试并归零——
                    # 只会更保守（绝不比"每累计一个周期触发一次"更频繁），周期数值
                    # 与尝试上限都没有被改动。
                    "saved": control.get("evidence_since_cycle"),
                    "appended": appended,
                    "restored": restored,
                    "period": self._dn_growth_period,
                    "window_schema": control.get("window_schema"),
                    "basis": "persisted counter + transitions appended after the window",
                }
        if self._dn_trigger_counter_report.get("status") == "NOT-ATTEMPTED":
            # 没有可对账的窗口：旧控制态（无 window_schema）或旧数据根从未持久化过
            # 这个计数。这里显式从 0 开始并如实记录依据——不猜、也不把恢复出来的
            # 历史窗口当成"新接纳的证据"（那会凭空制造一次触发）。
            self._dn_evidence_since_cycle = 0
            self._dn_trigger_counter_report = {
                "status": "ABSENT-NO-DURABLE-COUNTER",
                "reason": ("the durable control carries no window with a trigger "
                           "counter (legacy control or a fresh root)"),
                "saved": None,
                "appended": None,
                "restored": 0,
                "period": self._dn_growth_period,
                "window_schema": (control.get("window_schema")
                                  if isinstance(control, dict) else None),
                "basis": self._dn_control_restore,
            }
        # §C 只读分相计时：把"等图锁"与"持图锁跑完一轮生长"分开记账。探针是
        # **同一个可重入锁**的透传上下文管理器，互斥/重入/异常释放语义逐位相同。
        # §H2/S3：`whole-cycle` 时把探针交给 worker（整轮持锁，互斥语义与修复前
        # 逐位相同）；`preview-outside-lock` 时 worker 不持外层锁，改由生长模块在
        # 每次图变异事务处取同一把锁（`mutation_lock`，同一个探针）。
        outer_lock = (None if self.config.dn_growth_lock_scope
                      == "preview-outside-lock" else self._growth_lock_probe)
        self._dn_growth.start_worker(graph_lock=outer_lock,
                                     cycle_runner=self._dn_growth_cycle)
        self._start_dn_precheck()

    def _stop_dn_growth(self, *, timeout: float = 60.0) -> None:
        """停止后台生长线程（先跑完已入队的轮次，再落盘退出）。"""
        self._stop_dn_precheck(timeout=min(30.0, timeout))
        if self._dn_growth is None:
            return
        try:
            self._dn_growth.stop_worker(drain=True, timeout=timeout)
        except Exception:  # noqa: BLE001 - 关闭失败不得影响主体关闭
            pass

    @staticmethod
    def _dn_evidence_admits_episode(episode: Any) -> bool:
        """The one growth-evidence admission predicate (status-independent).

        A real transition is admitted to the growth evidence set when its
        complete causal chain exists: persisted episode identity plus
        before/action/after/verification events.  The independent verification
        **status** is deliberately not part of admission.  Growth consumes these
        transitions as prediction-error experience, not as capability credit, so
        filtering recovery to ``VERIFIED`` (the previous behavior) erased
        ``FAILED`` / ``INCONCLUSIVE`` experiences and silently changed the set
        across a restart; promoting ``INCONCLUSIVE`` to a success would be the
        same error in the opposite direction.  Both the runtime append path and
        recovery call this predicate so the two sets cannot diverge.
        """
        return bool(
            getattr(episode, "episode_id", None)
            and getattr(episode, "before_event_id", None)
            and getattr(episode, "action_event_id", None)
            and getattr(episode, "after_event_id", None)
            and getattr(episode, "verification_event_id", None)
            and getattr(episode, "action_key", None))

    def _recover_dn_evidence(self) -> tuple[DNTransitionEvidence, ...]:
        """从 episode 链重建真实转移证据（before/after 帧 → 观察向量）。

        观察向量由**已持久化的帧artifact**重新编码得到，编码规则与生产读取路径
        完全一致（`encode_visual_observation` + `dn_input_vector` 的维度顺序），
        因此恢复出来的证据与当次运行时主体真正看到的一致，不是合成数据。

        准入由**同一个** `EpisodeAdmissionResolver` 决定（与运行期
        `_dn_append_evidence` 完全一致）：heldout（冻结声明）与损坏/部分/冲突/
        run 绑定不成立的 episode 被**排除**并如实计数（冻结阶段绝不再入 DN），
        其余（含未变观察的训练经历、以及无声明的 legacy 历史）保留；准入与验证
        状态无关（VERIFIED / FAILED / INCONCLUSIVE 一视同仁，作为预测误差经历
        而非能力 credit）。保留集合里任何一条 episode 的因果链或artifact不可
        恢复时，整次恢复**失败闭合**（返回空集并如实记录），绝不悄悄缩小集合。
        """
        if self._dn_subgraph is None:
            return ()
        width = self._dn_subgraph.shape.input_dim
        resolver = self._admission_resolver(current_run_id=None)
        episodes: list[LearningEpisode] = []
        excluded_heldout = 0
        excluded_refused = 0
        for item in self.episodes.load_all():
            decision = resolver.resolve(item, self._load_episode_events(item))
            if decision.experience:
                episodes.append(item)
            elif decision.reason == ADMISSION_HELDOUT_DECLARED:
                excluded_heldout += 1
            else:
                excluded_refused += 1
        exclusions = {
            "excluded_heldout": excluded_heldout,
            "excluded_refused": excluded_refused,
        }
        try:
            events = {event.event_id: event for event in self.events.verify_all()}
        except Exception as exc:  # recovery must fail closed, never invent order
            self._dn_evidence_recovery_report = {
                "status": "FAILED_CLOSED",
                "error": f"{type(exc).__name__}: {exc}",
                "selected": 0,
                "admitted_total": len(episodes),
                "skipped_missing_event": 0,
                "skipped_invalid_time": 0,
                **exclusions,
            }
            return ()
        ordered: list[tuple[int, int, str, Any]] = []
        for episode in episodes:
            before = events.get(episode.before_event_id)
            action = events.get(episode.action_event_id)
            after = events.get(episode.after_event_id)
            verification = events.get(episode.verification_event_id)
            chain = (before, action, after, verification)
            missing = any(item is None for item in chain)
            times = (() if missing
                     else tuple(getattr(item, "monotonic_ns", None) for item in chain))
            wall_times = (() if missing
                          else tuple(getattr(item, "wall_time_ns", None) for item in chain))
            invalid = (
                any(type(value) is not int or value < 0 for value in times)
                or any(type(value) is not int or value < 0 for value in wall_times)
                or any(left > right for left, right in zip(wall_times, wall_times[1:])))
            if missing or invalid:
                # This episode was admitted by the runtime predicate but its
                # causal chain is not recoverable.  Dropping it would silently
                # change the evidence set, so refuse the whole recovery.
                self._dn_evidence_recovery_report = {
                    "status": "FAILED_CLOSED",
                    "error": (
                        f"admitted episode {episode.episode_id} has an incomplete "
                        "or non-causal event chain"),
                    "selected": 0,
                    "admitted_total": len(episodes),
                    "skipped_missing_event": 1 if missing else 0,
                    "skipped_invalid_time": 1 if invalid else 0,
                    **exclusions,
                }
                return ()
            # wall_time_ns survives process restarts. monotonic_ns is retained
            # only as a deterministic tie-breaker within one wall-clock tick.
            ordered.append((wall_times[0], times[0], episode.episode_id, episode))
        ordered.sort(key=lambda item: (item[0], item[1], item[2]))
        selected = [item[3] for item in ordered[-MAX_EVIDENCE_WINDOW:]]
        out: list[DNTransitionEvidence] = []
        for index, episode in enumerate(selected):
            try:
                before = self._dn_observation_from_event(episode.before_event_id, width)
                after = self._dn_observation_from_event(episode.after_event_id, width)
            except Exception as exc:  # noqa: BLE001 - 缺证据就失败闭合，绝不造数
                self._dn_evidence_recovery_report = {
                    "status": "FAILED_CLOSED",
                    "error": (
                        f"admitted episode {episode.episode_id} artifact is "
                        f"missing or invalid: {type(exc).__name__}: {exc}"),
                    "selected": 0,
                    "admitted_total": len(episodes),
                    "skipped_missing_event": 0,
                    "skipped_invalid_time": 0,
                }
                return ()
            action_event = events.get(episode.action_event_id)
            action_payload = (action_event.payload
                              if action_event is not None
                              and isinstance(getattr(action_event, "payload", None), Mapping)
                              else {})
            recovered_type = action_payload.get("action_type")
            recovered_parameters = action_payload.get("action_parameters")
            recovered_hash = action_payload.get("action_parameters_hash")
            has_type = isinstance(recovered_type, str) and bool(recovered_type.strip())
            if self._dn_subgraph.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA \
                    and not has_type:
                # 显式参数编码下，旧证据没有持久化的参数意图就无法合法重放。
                # 这不是"少恢复几条"，而是证据集合无法完整重建 —— 失败闭合。
                self._dn_evidence_recovery_report = {
                    "status": "FAILED_CLOSED",
                    "error": (
                        f"admitted episode {episode.episode_id} has no persisted "
                        "action_type/parameters; legacy evidence cannot be recovered "
                        "under the declared parameter encoding"),
                    "selected": 0,
                    "admitted_total": len(episodes),
                    "skipped_missing_event": 0,
                    "skipped_invalid_time": 0,
                }
                return ()
            type_parameters = (dict(recovered_parameters)
                               if has_type and isinstance(recovered_parameters, Mapping)
                               else {})
            if has_type and isinstance(recovered_hash, str) and recovered_hash:
                try:
                    recomputed = action_digest_of(str(recovered_type), type_parameters)
                except Exception:  # noqa: BLE001 - malformed intent is not a valid identity
                    recomputed = None
                if recomputed != recovered_hash:
                    # 动作身份与持久摘要不符（或摘要不可复算）：绝不拿它当证据。
                    self._dn_evidence_recovery_report = {
                        "status": "FAILED_CLOSED",
                        "error": (
                            f"admitted episode {episode.episode_id} action identity "
                            "does not match its persisted parameter hash"),
                        "selected": 0,
                        "admitted_total": len(episodes),
                        "skipped_missing_event": 0,
                        "skipped_invalid_time": 0,
                        **exclusions,
                    }
                    return ()
            # 动作名优先取**实际生效**的 effective_action（自推进时 requested
            # action 为 None），其次动作事件里的 action，最后才回退解析 episode key
            # ——旧根没有前两项，key 解析是它唯一的来源，如实标注为 legacy。
            persisted_action = action_payload.get("effective_action")
            if not (isinstance(persisted_action, str) and persisted_action.strip()):
                persisted_action = action_payload.get("action")
            if isinstance(persisted_action, str) and persisted_action.strip():
                action_name = str(persisted_action)
            else:
                action_name = str(episode.action_key).split(":", 1)[-1]
            # K1（§K）：声明了判定监督时，**恢复出来的证据**也必须带着与运行期
            # 同一份配对事实——否则重启后窗口里会混进"没有判定"的旧证据，那一轮就
            # 只能不用监督（每轮的窗口契约要求整窗一致）。判定取 episode 自己记的
            # 那个结论；题身份取环境验证事件里判定**自己落账**的绑定摘要（同一份
            # 事实、同一个唯一实现算出的摘要，逐字照抄，绝不重算）。
            pairing = self._dn_recovered_verdict_pairing(episode, verification)
            out.append(DNTransitionEvidence(
                time_index=index,
                action=action_name,
                before=before, after=after, evidence_ref=episode.episode_id,
                action_type=(str(recovered_type) if has_type else ""),
                parameters=type_parameters,
                verdict=pairing.get("verdict", ""),
                problem=pairing.get("problem", ""),
                situation=pairing.get("situation", ""),
            ))
        self._dn_evidence_recovery_report = {
            "status": "READY",
            "selected": len(selected),
            "admitted_total": len(episodes),
            "available_verified": sum(
                1 for item in episodes
                if getattr(item, "verification_status", None) == "VERIFIED"),
            "ordered_with_timestamps": len(ordered),
            "skipped_missing_event": 0,
            "skipped_invalid_time": 0,
            **exclusions,
            "run_chain_verified": bool(self._admission_chain_verified),
            "admission": ("run-bound declaration pair via the shared resolver; "
                          "status- and change-independent for training experience"),
            "ordering": "before_event.wall_time_ns,monotonic_ns,episode_id",
        }
        return tuple(out)

    def _dn_observation_from_event(self, event_id: str, width: int) -> tuple[float, ...]:
        """把一条已持久化的帧事件重新编码为 DN 输入向量（真实观察，原始单位）。

        编码规则与本次运行的**声明**完全一致：未声明观察编码时逐位沿用内置视觉
        编码；声明了另一条通道（例如文字）时用同一个已解析的编码器重新编码，载荷
        种类/标签逐字取自已持久化的帧事件——绝不按另一条通道的口径重算。
        """
        path = self.events.event_root / f"{event_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        artifact = payload["artifact"]
        frame_payload = payload["payload"]
        pixels = np.load(artifact["path"], allow_pickle=False)
        if self._observation_encoder is None:
            values = encode_visual_observation(
                pixels, color_order=frame_payload["color_order"],
                max_side=DEFAULT_ANALYSIS_SIDE)
        else:
            view = ObservationPayloadView(
                payload=pixels,
                payload_kind=str(frame_payload.get(
                    "payload_kind", "bgra-image")),
                payload_label=str(frame_payload.get("color_order", "")),
                frame_id=str(frame_payload.get("frame_id", event_id)),
                metadata={},
            )
            values = validate_encoded_observation(
                self._observation_encoding, self._observation_encoder(view))
        return tuple(float(values[name])
                     for name in self._observation_dimensions[:width])

    def _dn_growth_evidence_refs(
        self, log: Sequence[DNTransitionEvidence]
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """从真实 episode 里取生长证据：引用 / 反例 / 保留集标记。

        - ``evidence_refs``：这些 episode 的 ``episode:<id>`` 与
          ``prediction:<id>``（磁盘上真实存在、逐条独立）；
        - ``counterexamples``：同一次转移的**独立验证事件** id
          （``verification_event:<id>``）——它不是编造的反例，而是"这些后果同样可以
          由别的结构解释"的独立见证；
        - ``holdout_markers``：本轮留出集里的 episode id。

        任何一组为空时返回空元组，调用方据此**不提议**（证据门不得放宽）。
        """
        by_id = {item.episode_id: item for item in self.episodes.load_all()}
        refs: list[str] = []
        counter: list[str] = []
        markers: list[str] = []
        for item in log:
            episode = by_id.get(item.evidence_ref)
            if episode is None:
                continue
            refs.append(f"episode:{episode.episode_id}")
            if episode.prediction_id:
                refs.append(f"prediction:{episode.prediction_id}")
            counter.append(f"verification_event:{episode.verification_event_id}")
            markers.append(f"episode:{episode.episode_id}")
        return tuple(dict.fromkeys(refs)), tuple(dict.fromkeys(counter)), tuple(markers)

    def _dn_verdict_pairing_facts(self, verdict: str | None = None) -> dict[str, str]:
        """K1（§K）：这条转移的**监督配对事实**（未声明判定监督时是空字典）。

        只在声明了 ``dn_verdict_supervision_policy`` 时读：判定（环境自己给的）、
        被判的那道题的**内容摘要**（§F 的唯一实现，逐字照抄判定账目）与这一次的
        情境键（唯一的拼键实现 + **声明事实**）。三个事实都**不是**答案、不是规则：
        题身份只说明"这一行是什么"，判定是环境给出的三值。

        §AG：声明了**教学通道（E2）**时也把**判定**带在证据上 —— 那是 E2 的门的
        **唯一来源**（§Z §6.2：`gate(t)` 由环境验证器自己的三值判定给出）。**只带判定**：
        监督配对事实（题身份 / 情境键）**一个都不加**（它们属于 §K 的目标口径，E2 与它
        互斥）。未声明监督**也**未声明 E2 时仍是空字典 ⇒ 证据对象逐位不变。
        """
        # 只看**这条运行自己声明的**策略：没有 config（鸭子类型的测试替身）或两
        # 条声明都没有时一律是空字典 ⇒ 证据对象与修复前逐位相同。
        config = getattr(self, "config", None)
        supervision = getattr(config, "dn_verdict_supervision_policy", None)
        modulator = getattr(config, "dn_teaching_modulator_policy", None)
        if supervision is None and modulator is None:
            return {}
        facts: dict[str, str] = {}
        token = str(verdict or "").strip()
        if token:
            facts["verdict"] = token
        if supervision is None:
            # §AG：E2 只要**判定**这一条事实（门的输入）；配对事实一个字都不加。
            return facts
        binding = self._judged_problem_binding_fact()
        if binding:
            facts["problem"] = binding
        try:
            problem_fact = self._situation_key_for_dn_evidence()
        except Exception:  # noqa: BLE001 - 取不到就不写，绝不推断一个键
            problem_fact = None
        if problem_fact:
            facts["situation"] = problem_fact
        return facts

    def _dn_recovered_verdict_pairing(
        self, episode: Any, verification_event: Any,
    ) -> dict[str, str]:
        """K1（§K）：恢复证据的监督配对事实（未声明判定监督时是空字典）。

        判定取 episode 自己记下的 ``verification_status``；题身份取**判定账目**里
        的 ``judged_problem_binding.statement_digest``（那是判定自己落账的那道题，
        摘要由身体用唯一实现算好）；情境键取该 episode 的**耐久池条目**自己落进的
        那个键（读的是同一条键规则，绝不在这里另拼一份）。

        §AG：声明了**教学通道（E2）**时也把**判定**带在证据上（E2 的门的唯一来源）；
        **只带判定**（题身份/情境键不加）。两条声明都没有时仍是空字典。
        """
        config = getattr(self, "config", None)
        supervision = getattr(config, "dn_verdict_supervision_policy", None)
        modulator = getattr(config, "dn_teaching_modulator_policy", None)
        if supervision is None and modulator is None:
            return {}
        facts: dict[str, str] = {}
        status = getattr(episode, "verification_status", None)
        token = str(status or "").strip()
        if token:
            facts["verdict"] = token
        if supervision is None:
            # §AG：E2 只要**判定**这一条事实；配对事实一个字都不加。
            return facts
        payload = getattr(verification_event, "payload", None)
        # （上面已确认本运行声明了这条策略；未声明时本函数在入口就返回空字典。）
        environment = (payload.get("environment_verification")
                       if isinstance(payload, Mapping) else None)
        binding = (environment.get("judged_problem_binding")
                   if isinstance(environment, Mapping) else None)
        digest = (binding.get("statement_digest")
                  if isinstance(binding, Mapping) else None)
        if isinstance(digest, str) and digest.strip():
            facts["problem"] = digest.strip()
        conditioning = self.consequence_conditioning_declaration()
        if conditioning is not None:
            aggregation = self.situation_aggregation_declaration()
            declared = (SITUATION_AGGREGATION_BY_TARGET_PENDING
                        if aggregation is None else aggregation["aggregation"])
            entry = None
            for candidate in self._cognition.evidence_pool:
                if candidate.get("evidence_ref") == f"episode:{episode.episode_id}":
                    entry = candidate
                    break
            if entry is not None:
                key = situation_key_of(entry, mechanism=conditioning.mechanism,
                                       aggregation=declared)
                if key:
                    facts["situation"] = key
        return facts

    def _situation_key_for_dn_evidence(self) -> str | None:
        """这一次的**声明情境键**（唯一的拼键实现；取不到就是 ``None``）。

        事实来源与本周期池条目的 ``situation_facts`` 同源（身体自己的声明），键形由
        本运行**声明**的机制 + 聚合方式决定；两种声明都缺时返回 ``None``（不推断）。
        """
        conditioning = self.consequence_conditioning_declaration()
        if conditioning is None:
            return None
        aggregation = self.situation_aggregation_declaration()
        declared = (SITUATION_AGGREGATION_BY_TARGET_PENDING if aggregation is None
                    else aggregation["aggregation"])
        facts = self._situation_facts_for_pool_entry()
        if not facts:
            return None
        entry = {"target_id": self._declared_target_identity(),
                 "situation_facts": dict(facts)}
        return situation_key_of(entry, mechanism=conditioning.mechanism,
                                aggregation=declared)

    def _task_frame_binding_declared(self) -> bool:
        """§V：本次运行是否声明了帧对齐（未声明 ⇒ 下面的路径一个字节都不走）。"""
        policy = getattr(self, "_dn_task_frame_binding_policy", None)
        return bool(policy is not None and policy.settled_observation)

    def _remember_dn_frame(self, frame_id: Any, values: Mapping[str, float]) -> None:
        """§V：把一帧的**观察值**记进有界帧账本（只在声明帧对齐时被调用）。

        帧身份是运行时交回来的 ``frame_id``（与判定证据里的
        ``observation_frame.frame_id`` 同一个字符串）；值就是这一帧的真实规范维值。
        有界：超出上界时丢最旧的（那时如实解析不出来，绝不顶替一帧）。
        """
        key = "" if frame_id is None else str(frame_id)
        if not key or not isinstance(values, Mapping):
            return
        try:
            row = tuple(float(values[name]) for name in self._observation_dimensions)
        except Exception:  # noqa: BLE001 - 记不下就不记，绝不猜一帧的值
            return
        if key not in self._dn_frame_ledger:
            self._dn_frame_order.append(key)
        self._dn_frame_ledger[key] = row
        while len(self._dn_frame_order) > MAX_EVIDENCE_WINDOW * 4:
            oldest = self._dn_frame_order.popleft()
            self._dn_frame_ledger.pop(oldest, None)

    def _dn_judged_frame_fact(self) -> Mapping[str, Any] | None:
        """§V：判定证据**自己绑定**的那一帧（``observation_frame``），或 ``None``。

        唯一来源是环境验证记录里的 ``judged_problem_binding``：它自己落账了
        ``observation_frame`` / ``observation_frame_source`` / 题身份与题面。取不到
        就如实返回 ``None``（绝不猜一帧、绝不用本条的 before 帧顶替）。
        """
        record = getattr(self, "_last_environment_verification", None)
        if not isinstance(record, Mapping):
            return None
        binding = record.get("judged_problem_binding")
        if not isinstance(binding, Mapping):
            return None
        frame = binding.get("observation_frame")
        return frame if isinstance(frame, Mapping) else None

    def _dn_input_frame_fact(self, frame_id: str) -> Mapping[str, Any] | None:
        """§V：帧账本（**环境自己的**）里那一帧上的声明事实，或 ``None``。

        只读、可复算：帧身份 + 那一刻的当前题身份/题面/独立答案。环境没有这个入口
        （别的通道/单元测试桩）时如实返回 ``None`` ⇒ 那一条的配对自检记为"没有可核的
        事实"（``None``），绝不猜。
        """
        body = getattr(self, "window", None)
        reader = getattr(body, "observation_frame_fact", None)
        if not callable(reader):
            return None
        try:
            fact = reader(str(frame_id))
        except Exception:  # noqa: BLE001 - 读不到就不写，绝不伪造一个事实
            return None
        return fact if isinstance(fact, Mapping) else None

    def _dn_resolve_task_frame(
        self, *, before_frame_id: Any, before_values: Mapping[str, float],
    ) -> tuple[tuple[float, ...] | None, str, dict[str, Any]]:
        """§V：解析这一条**任务目标实际用的输入帧**（值 + 身份 + 逐条落账）。

        返回 ``(输入帧值 或 None, 来源码, 逐条落账)``。规则（**失败闭合**）：

        * 未声明帧对齐时**不被调用**（调用点先看声明）；
        * ``settled-observation``：输入帧 = 判定证据自己绑定的那一帧
          （``judged_problem_binding.observation_frame.frame_id``）。该帧在帧账本里
          查得到 ⇒ 用它；查不到 ⇒ 返回 ``None``（那一条**不观察**，原因码写清楚），
          **绝不**用本条的 before 帧顶替；
        * 配对自检（语句匹配 / 答案一致）逐条从**环境自己的事实**抄录：这一条实际用的
          那一帧上的题面/答案 vs 判定证据自己落账的题面/独立答案。两者都取不到时如实
          记 ``None``（不是 False）。
        """
        policy = getattr(self, "_dn_task_frame_binding_policy", None)
        row: dict[str, Any] = {
            "evidence_frame_id": (None if before_frame_id is None
                                  else str(before_frame_id)),
            "judged_frame_id": None,
            "input_frame_id": None,
            "input_frame_source": "unresolved",
            "statement_match": None,
            "answer_match": None,
            "refusal": None,
        }
        frame = self._dn_judged_frame_fact()
        judged_statement = None
        judged_answer = None
        if frame is not None:
            frame_id = frame.get("frame_id")
            row["judged_frame_id"] = None if frame_id is None else str(frame_id)
            judged_statement = frame.get("statement")
        record = getattr(self, "_last_environment_verification", None)
        if isinstance(record, Mapping):
            raw_answer = record.get("independent_answer")
            judged_answer = raw_answer if isinstance(raw_answer, str) else None
        if policy is not None and policy.settled_observation:
            frame_id = row["judged_frame_id"]
            if frame_id is None:
                row["refusal"] = "no-observation-frame"
                return None, "unresolved", row
            values = self._dn_frame_ledger.get(frame_id)
            if values is None:
                row["refusal"] = "settled-frame-not-in-frame-ledger"
                return None, "unresolved", row
            row["input_frame_id"] = frame_id
            row["input_frame_source"] = "settled-transition-after-observation"
        else:  # pragma: no cover - 调用点只在声明时进入
            row["input_frame_id"] = row["evidence_frame_id"]
            row["input_frame_source"] = "transition-before-frame"
            values = None
        fact = (None if row["input_frame_id"] is None
                else self._dn_input_frame_fact(row["input_frame_id"]))
        if fact is not None:
            frame_statement = fact.get("statement")
            if isinstance(judged_statement, str) and isinstance(frame_statement, str):
                row["statement_match"] = bool(frame_statement == judged_statement)
            frame_answer = fact.get("answer")
            if isinstance(judged_answer, str) and isinstance(frame_answer, str):
                row["answer_match"] = bool(frame_answer == judged_answer)
        return values, str(row["input_frame_source"]), row

    def _dn_task_frame_pool_fact(self) -> dict[str, Any] | None:
        """§V：这一条证据的帧对齐事实（写进耐久证据池），或 ``None``（未声明）。

        只在声明了帧对齐时给（否则 ``None`` ⇒ 池条目里连键都不出现）。内容是运行时
        刚刚从**环境自己的事实**里抄录的那一行（帧身份 + 来源 + 两个配对自检），
        逐字照抄、不做二次推断。
        """
        if not (callable(getattr(self, "_task_frame_binding_declared", None))
                and self._task_frame_binding_declared()):
            return None
        row = getattr(self, "_dn_last_task_frame_row", None)
        return None if not isinstance(row, Mapping) else dict(row)

    def _dn_task_frame_binding_report(self) -> dict[str, Any]:
        """§V：**逐条落账**的"这一条用的输入帧是谁" + 配对自检（在线可读）。

        只在声明了帧对齐时被调用（调用点先看声明）。两个比率就是 §T 那两个比率
        （语句匹配率、逐行算术一致率）的在线版本：分母是**有事实可核**的条数，
        "没有可核的事实"的条数单独如实报（不是 False，也不从分母里悄悄丢掉）。
        它**不参与任何判定**，也**不喂给任何学习路径**。
        """
        policy = getattr(self, "_dn_task_frame_binding_policy", None)
        rows = [dict(row) for row in self._dn_task_frame_rows]
        checks = [(row.get("statement_match"), row.get("answer_match"))
                  for row in rows]
        report: dict[str, Any] = (
            {} if policy is None else dict(policy.to_dict()))
        report.update({
            "evidence_count": len(self._dn_evidence_log),
            "ledger_items": len(rows),
            "refusals": dict(sorted(self._dn_task_frame_refusals.items())),
            "pairing": task_frame_pairing_rates(checks),
            "items": rows,
        })
        return report

    # -- §AD：时间线（声明式、默认关闭；回读**只读**，不在决策路径上） -----------
    def _timeline_declared(self) -> bool:
        """本运行是否声明了时间线（唯一判据 = 配置里的那条声明）。

        受控 self（单元测试的鸭子类型宿主）上没有 ``config`` ⇒ 与"这条运行没声明"
        同义，如实按未声明处理（与 `_observation_dimensions` 的取法同一条惯例）。
        """
        config = getattr(self, "config", None)
        return getattr(config, "dn_timeline_policy", None) is not None

    def _dn_judged_sink_record_index(self) -> int | None:
        """环境验证器自己记下的"这条判定判的是哪条产出"的**耐久汇聚处记录下标**。

        唯一来源是判定证据自己落账的 metadata（`sink.record_index` = 这次产出写进
        汇聚处的那条记录的字节偏移下标）。取不到（没有产出 / 弃答 / 半截事实）⇒
        ``None``，**绝不**用邻近的下标或本条序号顶替。
        """
        record = getattr(self, "_last_environment_verification", None)
        if not isinstance(record, Mapping):
            return None
        sink = record.get("sink")
        index = sink.get("record_index") if isinstance(sink, Mapping) else None
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return None
        return int(index)

    def _dn_timeline_verdict_fact_index(self, *, time_index: int) -> int | None:
        """这条判定的"真正判的那条产出"的时间线序号（**失败闭合**）。

        唯一来源是**环境验证器自己**记下的汇聚处记录下标
        （`_dn_judged_sink_record_index`，即它判的是哪条产出），再按运行自己维护的
        "汇聚处记录下标 → 时间线序号"映射换算。取不到那条记录（没有判定 / 产出没进过
        时间线）⇒ ``None``，**绝不**用本条的序号顶替。
        """
        index = self._dn_judged_sink_record_index()
        if index is None:
            return None
        mapped = self._dn_timeline_sink_index.get(int(index))
        return None if mapped is None else int(mapped)

    def _dn_frame_verdict_lag(
        self, *, time_index: int, before_frame_id: Any,
    ) -> int | None:
        """``frame_verdict_lag``：**帧自报的判定序号**与本条 ``time_index`` 的差。

        帧自报的判定序号 = 这一条转移**自己的 before 帧**里那条位置事实
        （``self_judged_record_index``，环境自己的身体逐字给出的"这条判定判的是哪条
        产出"）。它按运行自己的映射换算成时间线序号，再与本条的序号相减。

        失败闭合（三种情形都给 ``None``，**绝不**当成 0）：帧身份取不到 / 帧不在身体
        的帧账本里 / 那条产出不在时间线上。``None`` 在直方图里**单独计数**，不并进
        "对齐"的分子分母。
        """
        if before_frame_id is None:
            return None
        body = getattr(self, "window", None)
        reader = getattr(body, "observation_frame_fact", None)
        if not callable(reader):
            return None
        try:
            fact = reader(str(before_frame_id))
        except Exception:  # noqa: BLE001 - 读不到就不写，绝不伪造一个事实
            return None
        if not isinstance(fact, Mapping):
            return None
        judged_index = fact.get("self_judged_record_index")
        if isinstance(judged_index, bool) or not isinstance(judged_index, int):
            return None
        mapped = self._dn_timeline_sink_index.get(int(judged_index))
        if mapped is None:
            return None
        return int(time_index) - int(mapped)

    def _dn_timeline_pool_fact(self) -> dict[str, Any] | None:
        """§AD：这一条证据的**时间线事实**（写进耐久证据池），或 ``None``（未声明）。

        只在声明时间线时给（否则 ``None`` ⇒ 池条目里连键都不出现，且**零新 I/O**：
        它搭的是这一条既有池条目的追加）。schema = ``dn-timeline-fact-v1``；
        七个字段逐字照抄运行时从**环境自己的事实**里读到的那一行，不做二次推断。
        """
        if not self._timeline_declared():
            return None
        row = getattr(self, "_dn_last_timeline_row", None)
        return None if not isinstance(row, Mapping) else dict(row)

    def _dn_timeline_readback_report(self) -> dict[str, Any]:
        """§AD：**只读**的时间线回读（两个规格要求的问题）+ 逐轮在线自检。

        ① "上一次的判定是什么"：按 ``time_index`` 严格小于 $t$ 的**最近一条**池条目的
           ``verdict``（回读实现是生长模块里那份**唯一**实现，这里只给数据）；
        ② "N 步之前发生了什么"：窗口 $[t-N, t)$ 的条目列表，$N \\le$ **已声明的**
           ``MAX_EVIDENCE_WINDOW``（不新增数值）。

        **失败闭合**：$t$ 不在池里 / 窗口不足 $N$ ⇒ 返回"没有可核的事实"，**不补、
        不猜、不用别的行顶替**。它**不参与任何判定**，也**不喂给任何学习路径**。
        """
        from xiaomeng.neural.growth import (
            timeline_entries, timeline_lag_histogram, timeline_last_verdict,
            timeline_window)
        entries = timeline_entries(tuple(
            {"time_index": int(row.get("time_index")),
             "episode_ref": row.get("evidence_ref"),
             "decision_frame_id": (
                 None if not isinstance(row.get("task_frame_binding"), Mapping)
                 else row["task_frame_binding"].get("input_frame_id")),
             "verdict": row.get("verification"),
             "verdict_fact_index": (
                 None if not isinstance(row.get("timeline_facts"), Mapping)
                 else row["timeline_facts"].get("verdict_fact_index")),
             "object_token": (
                 None if not isinstance(row.get("timeline_facts"), Mapping)
                 else row["timeline_facts"].get("object_token")),
             "tag_size": (
                 None if not isinstance(row.get("timeline_facts"), Mapping)
                 else row["timeline_facts"].get("tag_size"))}
            for row in self._cognition.evidence_pool
            if isinstance(row.get("time_index"), int)
            and not isinstance(row.get("time_index"), bool)))
        self._dn_timeline_readback_calls += 1
        latest = None
        if entries:
            latest = int(entries[-1]["time_index"])
            last_verdict = timeline_last_verdict(entries, latest)
            window = timeline_window(
                entries, latest, int(MAX_EVIDENCE_WINDOW))
            # 另外给一次"**最大的可满足 N**"（= min(池条数-1, 已声明的上界)）的回读：
            # 池比 N 短时上面那次如实报 `window-shorter-than-steps`（失败闭合），
            # 这一行让"回读真的能读出窗口"也有原始数字可核。它不是新数值（两个
            # 已声明的量取小），也不参与任何判定。
            satisfiable = min(max(len(entries) - 1, 1), int(MAX_EVIDENCE_WINDOW))
            window_satisfiable = timeline_window(entries, latest, satisfiable)
        else:
            last_verdict = {"verdict": None, "time_index": None,
                            "refusal": "time-index-not-in-timeline"}
            window = {"items": None, "steps": int(MAX_EVIDENCE_WINDOW),
                      "refusal": "time-index-not-in-timeline"}
            window_satisfiable = {"items": None,
                                  "steps": int(MAX_EVIDENCE_WINDOW),
                                  "refusal": "time-index-not-in-timeline"}
        growth_report = None
        growth = getattr(self, "_dn_growth", None)
        reader = getattr(growth, "timeline_report", None)
        if callable(reader):
            growth_report = reader()
        policy = getattr(getattr(self, "config", None), "dn_timeline_policy", None)
        return {
            "schema": "dn-timeline-readback-v1",
            "policy": None if policy is None else policy.to_dict(),
            "pool_items": len(entries),
            "latest_time_index": latest,
            "readback_1_last_verdict_before": last_verdict,
            "readback_2_window_before": window,
            "readback_2_window_before_at_max_satisfiable": window_satisfiable,
            "lags": timeline_lag_histogram(tuple(self._dn_timeline_lags)),
            "refusals": dict(sorted(self._dn_timeline_refusals.items())),
            "growth_side": growth_report,
            "is_read_only": True,
            "feeds_no_learning_path": True,
            # §AE：对象身份的逐轮落账（只在声明时出现；未声明时连这个键都不写）。
            **({} if not (callable(getattr(self, "_object_identity_declared", None))
                          and self._object_identity_declared())
               else {"object_identity": self._dn_object_identity_report()}),
        }

    # -- §AE：对象身份 + 范围声明（声明式、默认关闭；令牌**只读**） --------------
    def _object_identity_declared(self) -> bool:
        """本运行是否声明了对象身份（唯一判据 = 配置里的那条声明）。

        受控 self（单元测试的鸭子类型宿主）上没有 ``config`` ⇒ 与"这条运行没声明"
        同义，如实按未声明处理（与 `_timeline_declared` 同一条惯例）。
        """
        config = getattr(self, "config", None)
        return getattr(config, "dn_object_identity_policy", None) is not None

    def _dn_object_identity_content_block(self) -> dict[str, Any] | None:
        """这条通道**声明的内容块**（维名 + 槽位下标 + 对象长度的维名），或 ``None``。

        **唯一来源**是观察编码声明自己（`parameters` 里的 ``content_block_*`` 一组
        键）：运行时**不认识**任何模态、维名或语义，也不另写一份块声明——主体代码里
        没有一处认识"语句"。没有声明时返回 ``None``（那一条失败闭合）。
        """
        declaration = getattr(self, "_observation_encoding", None)
        params = getattr(declaration, "parameters", None)
        if not isinstance(params, Mapping):
            return None
        if params.get("content_block_source") != "declared-frame-content-block":
            return None
        names = params.get("content_block_dimensions")
        slots = params.get("content_block_slot_indices")
        extent_dimension = params.get("content_block_extent_dimension")
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) \
                or not names or isinstance(slots, (str, bytes)) \
                or not isinstance(slots, Sequence) or len(slots) != len(names) \
                or not isinstance(extent_dimension, str) or not extent_dimension:
            return None
        return {
            "block_source": "declared-frame-content-block",
            "dimension_names": tuple(str(name) for name in names),
            "slot_indices": tuple(int(slot) for slot in slots),
            "extent_dimension": str(extent_dimension),
        }

    def _eligibility_tag_declared(self) -> bool:
        """本运行是否声明了资格痕迹（唯一判据 = 配置里的那条声明）。

        受控 self（单元测试的鸭子类型宿主）上没有 ``config`` ⇒ 与"这条运行没声明"
        同义，如实按未声明处理（与 `_timeline_declared` 同一条惯例）。
        """
        config = getattr(self, "config", None)
        return getattr(config, "dn_eligibility_tag_policy", None) is not None

    # -- §AG：教学通道（声明式、默认关闭；门只有两个取值） ------------------------
    def _teaching_modulator_declared(self) -> bool:
        """本运行是否声明了教学通道（唯一判据 = 配置里的那条声明）。

        受控 self（单元测试的鸭子类型宿主）上没有 ``config`` ⇒ 与"这条运行没声明"
        同义，如实按未声明处理（与 `_timeline_declared` 同一条惯例）。
        """
        config = getattr(self, "config", None)
        return getattr(config, "dn_teaching_modulator_policy", None) is not None

    def _dn_eligibility_content_dimensions(self) -> tuple[str, ...] | None:
        """§AF：tag 的**任务内容维名**（**唯一来源** = 这条通道自己声明的编码合同）。

        两条声明族按**同一份**编码声明读取（本方法不硬编码任何维名，也不认识任何
        模态/语义）：

        * 帧合同自己声明的语句框架族（``statement_frame_start_dimension`` +
          ``statement_frame_symbol_dimensions`` + ``statement_frame_code_point_dimensions``）
          —— §Z §3.1(4) 对文字通道写死的那一组（共 41 维，规范序 521–561）；
        * 否则退到通道声明的**内容块**（§AE 的同一份声明 ``content_block_*``）。

        两者都取不到 ⇒ ``None``（tag = ∅ + 稳定原因码 ``no-declared-task-content-block``，
        **失败闭合**，绝不退回"全部坐标"）。
        """
        declaration = getattr(self, "_observation_encoding", None)
        params = getattr(declaration, "parameters", None)
        if not isinstance(params, Mapping):
            return None
        start = params.get("statement_frame_start_dimension")
        symbols = params.get("statement_frame_symbol_dimensions")
        code_points = params.get("statement_frame_code_point_dimensions")
        if isinstance(start, str) and start and isinstance(symbols, Sequence) \
                and not isinstance(symbols, (str, bytes)) and symbols \
                and isinstance(code_points, Sequence) \
                and not isinstance(code_points, (str, bytes)) and code_points:
            return (str(start), *(str(name) for name in symbols),
                    *(str(name) for name in code_points))
        block = self._dn_object_identity_content_block()
        if block is None:
            return None
        return tuple(str(name) for name in block["dimension_names"])

    def _dn_object_identity_fact(self, *, frame_id: Any) -> dict[str, Any]:
        """这一条转移的**对象身份事实**（唯一实现 = `declared_object_token`）。

        决策帧 = §V 解析出的那一帧（`frame_row["input_frame_id"]`）；它的**已声明坐标**
        取自运行时自己的帧账本（与 §V 用的是**同一份**值），**对象长度**取自环境自己的
        帧事实（`declared_object_extent`，由环境验证器给出）。**失败闭合**（五种稳定
        原因码，绝不补、不猜、不用邻近的帧顶替）：没有决策帧身份 / 决策帧不在帧账本里 /
        环境读不到那一帧的事实 / 那一帧没有已声明的对象长度 / 长度落在声明的块外。
        """
        block = self._dn_object_identity_content_block()
        if block is None:
            return declared_object_token(
                dimension_names=(), values=(), content_block=None, extent=None,
                source="content-block-not-declared")
        if frame_id is None:
            return declared_object_token(
                dimension_names=(), values=(), content_block=block, extent=None,
                source="no-decision-frame", refusal="no-decision-frame")
        key = str(frame_id)
        values = self._dn_frame_ledger.get(key)
        if values is None:
            return declared_object_token(
                dimension_names=(), values=(), content_block=block, extent=None,
                source="decision-frame-not-in-frame-ledger",
                refusal="decision-frame-not-in-frame-ledger")
        fact = self._dn_input_frame_fact(key)
        if fact is None:
            return declared_object_token(
                dimension_names=(), values=(), content_block=block, extent=None,
                source="frame-fact-unavailable", refusal="frame-fact-unavailable")
        extent = fact.get(block["extent_dimension"])
        return declared_object_token(
            dimension_names=self._observation_dimensions, values=values,
            content_block=block, extent=extent,
            source=("declared-frame-content-block+declared-object-extent"))

    def _dn_note_object_identity(
        self, fact: Mapping[str, Any], *, problem_digest: Any,
    ) -> None:
        """§AE：把这一条的令牌与**三条判据的在线版本**记进只读账本。

        ① **同一性**：同一道题（题内容身份）出现多次 ⇒ 令牌必须相同（不同即
           ``identity_conflicts`` +1）；② **可分性**：两道**不同**的题给出同一个令牌
           ⇒ ``token_collisions`` +1；③ **不漂移**：同一个令牌的全部出现，块取值必须
           **逐位相同**（规范串不同 ⇒ ``block_drifts`` +1）。读不出可核事实的那一条
           单独计数（``refusals``），**绝不并进**上面三条的分子分母。
        它**只记账**：不参与任何判定、不改任何门/判据/权重，也不喂给任何学习路径。
        """
        self._dn_object_identity_items += 1
        token = fact.get("object_token")
        refusal = fact.get("refusal")
        if not isinstance(token, str) or not token:
            code = str(refusal or "no-declared-extent")
            self._dn_object_identity_refusals[code] = (
                self._dn_object_identity_refusals.get(code, 0) + 1)
            return
        self._dn_object_identity_tokens_present += 1
        canonical = fact.get("object_block_canonical")
        digest = problem_digest if isinstance(problem_digest, str) else ""
        if digest:
            known = self._dn_object_identity_digest_tokens.get(digest)
            if known is None:
                self._dn_object_identity_digest_tokens[digest] = token
            elif known != token:
                self._dn_object_identity_conflicts += 1
            if any(other_token == token and other != digest
                   for other, other_token
                   in self._dn_object_identity_digest_tokens.items()):
                self._dn_object_identity_collisions += 1
        if isinstance(canonical, str) and canonical:
            known_block = self._dn_object_identity_token_blocks.get(token)
            if known_block is None:
                self._dn_object_identity_token_blocks[token] = canonical
            elif known_block != canonical:
                self._dn_object_identity_drifts += 1
        while len(self._dn_object_identity_digest_tokens) > MAX_EVIDENCE_WINDOW:
            self._dn_object_identity_digest_tokens.pop(
                next(iter(self._dn_object_identity_digest_tokens)), None)
        while len(self._dn_object_identity_token_blocks) > MAX_EVIDENCE_WINDOW:
            self._dn_object_identity_token_blocks.pop(
                next(iter(self._dn_object_identity_token_blocks)), None)

    def _dn_object_identity_report(self) -> dict[str, Any]:
        """§AE：**只读**的对象身份逐轮落账（三条判据的在线版本 + 失败闭合计数）。

        它**不参与任何判定**，也**不喂给任何学习路径**；只在声明对象身份时被调用
        （未声明时运行摘要与生长事件里连这个键都不出现）。
        """
        policy = getattr(
            getattr(self, "config", None), "dn_object_identity_policy", None)
        block = self._dn_object_identity_content_block()
        return {
            "schema": OBJECT_IDENTITY_FACT_SCHEMA,
            "policy": None if policy is None else policy.to_dict(),
            "content_block": (None if block is None else {
                "block_source": block["block_source"],
                "dimension_count": len(block["dimension_names"]),
                "extent_dimension": block["extent_dimension"],
            }),
            "items": int(self._dn_object_identity_items),
            "tokens_present": int(self._dn_object_identity_tokens_present),
            "tokens_without_extent": int(
                self._dn_object_identity_items
                - self._dn_object_identity_tokens_present),
            "identity_conflicts": int(self._dn_object_identity_conflicts),
            "token_collisions": int(self._dn_object_identity_collisions),
            "block_drifts": int(self._dn_object_identity_drifts),
            "distinct_problems": len(self._dn_object_identity_digest_tokens),
            "distinct_tokens": len(self._dn_object_identity_token_blocks),
            "refusals": dict(sorted(self._dn_object_identity_refusals.items())),
            "is_read_only": True,
            "feeds_no_learning_path": True,
            "changes_any_gate": False,
            "changes_any_weight": False,
        }

    def _dn_append_evidence(self, *, episode: Any, before: Mapping[str, float],
                            after: Mapping[str, float], action: str,
                            action_type: str | None = None,
                            parameters: Mapping[str, Any] | None = None,
                            admission: "EpisodeAdmission | None" = None,
                            verdict: str | None = None,
                            before_frame_id: Any = None,
                            after_frame_id: Any = None,
                            timeline_index: int | None = None) -> None:
        """把一条真实转移加入生长证据窗口，并按周期触发一轮有界生长。

        证据来自主体**自己**这一次转移的真实观察（``core_transition.before/after``
        的规范维度值），不是合成数据；按时间索引递增入队，超出窗口上限时丢弃最旧
        的（更早的证据仍持久化在 episode 链里）。

        准入由**同一个** ``EpisodeAdmissionResolver`` 决定（运行期传入刚刚结算的
        那条转移的决议；恢复期用同一个 resolver 重建）：heldout（冻结声明）或
        损坏/不可核验的 episode 绝不进入证据窗口，而未变观察在训练运行里仍然是
        与状态无关的预测误差经历。运行期与重启后的证据集合因此不会分叉。
        """
        if self._dn_growth is None or self._dn_subgraph is None:
            return
        if not _learning_gate_enabled(self):
            # 冻结运行：生长证据窗口不注入任何新经历（已恢复的历史仍在窗口里，
            # 事实与读取路径继续）。
            return
        if not self._dn_evidence_admits_episode(episode):
            return
        if admission is not None and not admission.experience:
            # 准入判据已经拒绝这条 episode（heldout / 部分 / 冲突 / 损坏 /
            # run 绑定不成立）：预测误差经历不得重新接纳被拒绝的证据。
            return
        # 窗口原子同步（阶段A 修复）：`observe` 成功才把这条真实转移写进运行期窗口，
        # 且"按当前时钟构造证据 / growth.observe / 追加有界窗口 / 推进周期计数"在同一次
        # 持锁内完成。修复前是"先 append 再 observe、异常被吞"：observe 拒绝（宽度或声明
        # 编码下动作身份不完整）时运行期窗口会多出一条生长模块从未观察到的证据，而恢复期
        # 恰恰是从 `growth.evidence` 重建窗口的 —— 同一段真实经历在重启前后会落入不同的
        # 证据集合。这里 observe 在前、失败则两侧都不变，绝不制造分叉。
        trigger = False
        refusal: str | None = None
        # §C 只读分相计时：本段（证据构造 + observe + 有界窗口追加）的**实等锁**
        # 与总时长。它跑在周期线程上，因此等锁的时长直接进周期间隔。
        _evidence_started = time.perf_counter()
        _lock_wait_started = time.perf_counter()
        with self._dn_graph_lock:
            _note_cycle_phase(self, "evidence.graph_lock_wait",
                              time.perf_counter() - _lock_wait_started)
            item: DNTransitionEvidence | None = None
            try:
                width = self._dn_subgraph.shape.input_dim
                typed = (str(action_type) if isinstance(action_type, str)
                         and action_type.strip() else None)
                # 观察维序取自**本次运行的声明**（未声明时逐位等于内置视觉维序；
                # 只读视图/单元测试桩上缺该属性时同样按"未声明"处理）。
                dimensions = tuple(getattr(
                    self, "_observation_dimensions", DN_INPUT_DIMENSIONS))
                # K1（§K）：声明了判定监督时把这一次的**监督配对**一起带上（未声明
                # 时是空字典 ⇒ 证据对象逐位不变）。读取器在**受控 self**（单元测试
                # 的鸭子类型宿主）上可能不存在——那与"这条运行没声明"同义，如实按
                # 未声明处理（与上面 `_observation_dimensions` 的取法同一条惯例）。
                pairing_reader = getattr(self, "_dn_verdict_pairing_facts", None)
                pairing = (pairing_reader(verdict)
                           if callable(pairing_reader) else {})
                # §V：声明了帧对齐时，先把这一条的两帧记进**帧账本**（供下一条解析
                # settled 帧用），再解析**这一条任务目标实际用的输入帧**。未声明时
                # 下面两行都不执行 ⇒ 证据构造与配对逐位不变。
                # 受控 self（单元测试的鸭子类型宿主）上没有这些入口 ⇒ 与"这条运行
                # 没声明"同义，如实按未声明处理（与 `_observation_dimensions` 的取法
                # 同一条惯例）。
                input_values: Mapping[str, float] = before
                frame_source = ""
                frame_row: dict[str, Any] | None = None
                skipped = False
                declared_reader = getattr(
                    self, "_task_frame_binding_declared", None)
                resolve_reader = getattr(self, "_dn_resolve_task_frame", None)
                remember_reader = getattr(self, "_remember_dn_frame", None)
                if callable(declared_reader) and declared_reader():
                    if callable(remember_reader):
                        remember_reader(before_frame_id, before)
                        remember_reader(after_frame_id, after)
                    resolved, frame_source, frame_row = resolve_reader(
                        before_frame_id=before_frame_id, before_values=before)
                    if resolved is None:
                        # 失败闭合：解析不出"被判定那道题所在的那一帧"时，这一条
                        # **不进入学习**（原因码逐条落账），绝不拿本条的 before 帧顶替。
                        #
                        # **不**走 `refusal` 那条通道：那条通道武装的是**持续**拒绝
                        # 标记（"证据集被破坏、主体不该再学"），而"这一条的判定证据
                        # 自己没有绑到任何帧"是**声明规则自己的边界**（§T 实测：row0
                        # 就是 `no-observation-frame`，318/319 之外的那一条）——用整轮
                        # 拒绝去表达它会让**整条臂**一次生长都做不了。因此这里只如实
                        # 计数 + 逐条落账，窗口里少这一条，其余照常。
                        self._dn_task_frame_rows.append(frame_row)
                        key = str(frame_row.get("refusal") or "unresolved")
                        self._dn_task_frame_refusals[key] = (
                            self._dn_task_frame_refusals.get(key, 0) + 1)
                        skipped = True
                    else:
                        input_values = dict(zip(dimensions[:width], resolved[:width]))
                if item is None and refusal is None and not skipped:
                    # §AD：声明时间线时，这一条的两条**只读位置事实**（判定真正判的
                    # 那条产出在时间线上的序号；帧自报的判定序号与本条序号的差）。
                    # 未声明时两行都不执行、两个参数都是默认 ``None`` ⇒ 证据对象
                    # 逐位不变。受控 self（单元测试的鸭子类型宿主）上没有这些入口
                    # ⇒ 与"这条运行没声明"同义（与 `_task_frame_binding_declared`
                    # 的取法同一条惯例）。
                    timeline_row: dict[str, Any] | None = None
                    verdict_fact_index: int | None = None
                    frame_verdict_lag: int | None = None
                    object_identity_token = ""
                    timeline_declared = getattr(self, "_timeline_declared", None)
                    if callable(timeline_declared) and timeline_declared():
                        # **先登记"这一条产出"在时间线上的位置**，再读回它：判定的
                        # `sink_index` 就是这条转移自己产出的那条记录（环境验证器
                        # 自己记的），因此"这条判定真正判的那条产出"的序号正是本条
                        # 的序号 —— 这个结论来自**登记**，不是推断。
                        position = (int(self._dn_evidence_clock)
                                    if timeline_index is None
                                    else int(timeline_index))
                        record_index = self._dn_judged_sink_record_index()
                        if record_index is not None:
                            self._dn_timeline_sink_index[int(record_index)] = position
                            while len(self._dn_timeline_sink_index) \
                                    > MAX_EVIDENCE_WINDOW:
                                oldest = next(iter(self._dn_timeline_sink_index))
                                self._dn_timeline_sink_index.pop(oldest, None)
                        verdict_fact_index = self._dn_timeline_verdict_fact_index(
                            time_index=position)
                        frame_verdict_lag = self._dn_frame_verdict_lag(
                            time_index=position, before_frame_id=before_frame_id)
                        if frame_verdict_lag is None:
                            self._dn_timeline_refusals["position-fact-unavailable"] = (
                                self._dn_timeline_refusals.get(
                                    "position-fact-unavailable", 0) + 1)
                        timeline_row = {
                            "schema": TIMELINE_FACT_SCHEMA,
                            "time_index": position,
                            "episode_ref": f"episode:{episode.episode_id}",
                            "decision_frame_id": (
                                None if frame_row is None
                                else frame_row.get("input_frame_id")),
                            "verdict": (None if not pairing.get("verdict")
                                        else str(pairing["verdict"])),
                            "verdict_fact_index": verdict_fact_index,
                            "object_token": None,
                            "tag_size": None,
                            "object_token_source": "E1b-not-implemented",
                            "tag_size_source": "E1-not-implemented",
                        }
                        # §AE：声明了对象身份时把**这一条决策帧**的身份令牌算出来
                        # （唯一实现 `declared_object_token`）并逐字写进这一行；读不出
                        # 可核事实时令牌如实为 None + 稳定原因码（**不补、不猜**）。
                        # 未声明时这一支一行不执行 ⇒ 池条目逐字节不变（连 `object_token`
                        # 的来源码都仍是 "E1b-not-implemented"）。
                        object_identity_declared = getattr(
                            self, "_object_identity_declared", None)
                        if callable(object_identity_declared) \
                                and object_identity_declared():
                            object_fact = self._dn_object_identity_fact(
                                frame_id=(None if frame_row is None
                                          else frame_row.get("input_frame_id")))
                            self._dn_note_object_identity(
                                object_fact, problem_digest=pairing.get("problem"))
                            timeline_row["object_token"] = object_fact["object_token"]
                            timeline_row["object_token_source"] = (
                                object_fact["object_token_source"])
                            timeline_row["object_block_size"] = (
                                object_fact["object_block_size"])
                            timeline_row["object_extent"] = object_fact["object_extent"]
                            timeline_row["object_identity_refusal"] = (
                                object_fact["refusal"])
                            object_identity_token = str(
                                object_fact["object_token"] or "")
                    item = DNTransitionEvidence(
                        time_index=self._dn_evidence_clock,
                        action=str(action),
                        before=tuple(float(input_values[name])
                                     for name in dimensions[:width]),
                        after=tuple(float(after[name])
                                    for name in dimensions[:width]),
                        evidence_ref=str(episode.episode_id),
                        action_type="" if typed is None else typed,
                        parameters=(dict(parameters) if isinstance(parameters, Mapping)
                                    and typed is not None else {}),
                        verdict=pairing.get("verdict", ""),
                        problem=pairing.get("problem", ""),
                        situation=pairing.get("situation", ""),
                        # §V：帧身份与配对自检（只读事实；未声明时全是声明空值 ⇒
                        # 证据对象逐位不变）。
                        task_frame_id=("" if frame_row is None
                                       else str(frame_row.get("input_frame_id") or "")),
                        task_frame_source=frame_source,
                        task_frame_statement_match=(
                            None if frame_row is None
                            else frame_row.get("statement_match")),
                        task_frame_answer_match=(
                            None if frame_row is None
                            else frame_row.get("answer_match")),
                        # §AD：时间线的两条只读位置事实（未声明时都是 None ⇒
                        # 证据对象与 as_dict() 逐位不变）。
                        verdict_fact_index=verdict_fact_index,
                        frame_verdict_lag=frame_verdict_lag,
                        # §AE：对象身份令牌（未声明时是空串 ⇒ 证据对象与 as_dict()
                        # 逐位不变）。
                        object_token=object_identity_token,
                    )
                    if frame_row is not None:
                        self._dn_task_frame_rows.append(frame_row)
                        self._dn_last_task_frame_row = frame_row
                    if timeline_row is not None:
                        self._dn_last_timeline_row = timeline_row
                        self._dn_timeline_lags.append(frame_verdict_lag)
            except Exception as exc:  # noqa: BLE001 - 如实取原因，绝不静默跳过
                refusal = (f"evidence-construct-failed: "
                           f"{type(exc).__name__}: {exc}")
            if item is not None:
                _observe_started = time.perf_counter()
                try:
                    self._dn_growth.observe(item)
                except Exception as exc:  # noqa: BLE001 - 如实取原因，绝不静默跳过
                    refusal = (f"evidence-observe-failed: "
                               f"{type(exc).__name__}: {exc}")
                    item = None
                _note_cycle_phase(self, "evidence.observe",
                                  time.perf_counter() - _observe_started)
            if item is not None:
                self._dn_evidence_clock += 1
                self._dn_evidence_log.append(item)
                if len(self._dn_evidence_log) > MAX_EVIDENCE_WINDOW:
                    del self._dn_evidence_log[:len(self._dn_evidence_log) - MAX_EVIDENCE_WINDOW]
                self._dn_evidence_since_cycle += 1
                trigger = self._dn_evidence_since_cycle >= self._dn_growth_period
                if trigger:
                    self._dn_evidence_since_cycle = 0
                    # §R 阶段 2（只在显式声明时）：后台生长的**有界预算**。
                    # 拒绝的是"这个窗口里再多开一轮"，不是这条证据——它把这一轮
                    # **延后**到下一个有额度的窗口（`deferred_requests` 如实计数），
                    # 学习事件因此不会被静默丢掉。未声明时这一行返回 True，
                    # `trigger` 逐位不变。
                    if not _offload_growth_budget_allows(self):
                        trigger = False
            if refusal is not None:
                # 证据异常必须在**同一把图锁内**武装**持续**拒绝标记：否则后台生长
                # 线程可能在释放锁之后、标记设置之前进入 `_dn_growth_cycle`，在一个
                # 缺失真实转移的窗口上提交生长。这里只置标记（常数代价），不落盘、
                # 不 join；标记此后不会自动清除，因此当前与后续每一轮生长/退化预检
                # 都被拒绝。
                self._dn_evidence_refusal = str(refusal)
        _note_cycle_phase(self, "evidence.total",
                          time.perf_counter() - _evidence_started)
        if refusal is not None:
            # 原因在**锁外**安全持久化：持有图锁时不做磁盘写入或任何 join。拒绝标记
            # 已在锁内武装，这里只落那条 FAILED_CLOSED，绝不改窗口历史。
            self._dn_refuse_cycle_evidence(refusal)
            return
        if not trigger:
            # 每一条真实转移都要做一次**只读**退化预检（`degraded()`：留出集上的
            # 配对前向，大多命中缓存），一旦发现已接受的生长在后续经历上退化，
            # 就立刻请求一轮生长去执行回退。T18 起，这个预检**不再在转移线程上
            # 同步做**，而是交给生长侧的预检线程（同一把锁、同一段证据、同一个
            # 判定函数）；转移线程只发一个信号（常数代价）。真正的回退动作仍然
            # 只发生在生长轮里。
            self._dn_request_precheck()
        else:
            # 只入队，不在转移线程上跑生长：一轮生长 0.2–0.6 s，同步做会饿死
            # 观察线程。判定仍然完整发生在后台线程里。
            if not self._dn_growth.request_cycle():
                # 没有后台生长线程时才会走到这个同步 fallback。它必须持有与后台
                # 生长线程/读取路径**同一把** `_dn_graph_lock`：否则它会在转移线程上
                # 并发改写图，而预检线程与检查点读取路径都在该锁下读同一张图。
                # 这里只加锁、不 join 任何线程，因此不会出现"锁内 join"死锁。
                with self._dn_graph_lock:
                    self._dn_growth_cycle()

    def _dn_refuse_cycle_evidence(self, reason: str) -> None:
        """Persist the reason for an evidence failure; never clears the marker.

        ``_dn_evidence_refusal`` is armed **inside** ``_dn_graph_lock`` by the
        caller (see ``_dn_append_evidence``) so a concurrent growth cycle can never
        observe a window that is missing a real transition and commit.  This method
        only writes the failure record and must run **after** the lock is released:
        holding the graph lock while doing a durable write (or any join) is
        forbidden.  The marker is persistent — it is never cleared automatically and
        the runtime window / durable episodes are left untouched — so every later
        growth or degradation-precheck cycle stays refused until an explicit
        evidence recovery governs again.
        """
        refusal = str(reason)
        if self._dn_evidence_refusal is None:
            # Defensive: normal arming happens under the lock in the caller.  This
            # path only ever arms; it must never clear an already-armed refusal.
            self._dn_evidence_refusal = refusal
        record = {
            "status": "FAILED_CLOSED",
            "operation": "error-driven-cycle",
            "diagnostic": (
                f"dn-growth-refused: {refusal}; growth stays refused on every "
                "later cycle while a real transition is missing from the evidence "
                "window"),
            "evidence_count": len(self._dn_evidence_log),
            "cycle_refusal": refusal,
        }
        try:
            self._record_dn_growth(record)
        except Exception as exc:  # noqa: BLE001 - 记录失败不得拖垮转移结算
            self._dn_growth_persistence_errors.append(
                "dn-growth-cycle-refusal could not be recorded: "
                f"{type(exc).__name__}: {exc}")

    def _dn_request_precheck(self) -> None:
        """Signal the growth-side precheck thread (constant cost, never blocks)."""
        if self._dn_growth is None:
            return
        with self._dn_precheck_state:
            self._dn_precheck_signals += 1
        self._dn_precheck_wakeup.set()

    def _start_dn_precheck(self) -> None:
        if self._dn_precheck_thread is not None and self._dn_precheck_thread.is_alive():
            return
        self._dn_precheck_stop.clear()
        self._dn_precheck_wakeup.clear()
        self._dn_precheck_thread = Thread(
            target=self._dn_precheck_loop, name="xiaomeng-dn-precheck", daemon=True)
        self._dn_precheck_thread.start()

    def _stop_dn_precheck(self, *, timeout: float = 30.0) -> None:
        thread = self._dn_precheck_thread
        if thread is None:
            return
        self._dn_precheck_stop.set()
        self._dn_precheck_wakeup.set()
        thread.join(timeout=timeout)
        self._dn_precheck_thread = None
        # 关闭前把还没被评估的那一个信号**如实补做一次**（不是跳过）：
        # 否则最后一条真实经历上的退化可能来不及被预检看到。
        with self._dn_precheck_state:
            pending = self._dn_precheck_signals - self._dn_precheck_evaluations
            if pending > 0:
                self._dn_precheck_evaluations += 1
        if pending <= 0:
            return
        try:
            degraded = self._dn_growth_degraded()
        except Exception as exc:  # noqa: BLE001 - 如实记录，绝不误判
            with self._dn_precheck_state:
                self._dn_precheck_last_error = f"{type(exc).__name__}: {exc}"
            return
        if degraded:
            with self._dn_precheck_state:
                self._dn_precheck_requests += 1
            growth = self._dn_growth
            if growth is not None:
                growth.request_cycle()

    def _dn_precheck_loop(self) -> None:
        """生长侧的只读退化预检线程。

        - **因果绑定**：用 `self._dn_graph_lock`（与生长轮、读取路径同一把锁）、
          `self._dn_growth.split()` 切出的同一段真实证据、以及生长模块自己的
          `degraded()`；它不持有任何第二套状态，也不修改任何结构。
        - **合并而不丢弃**：信号在它忙时合并成一次评估，合并量记进
          `dn_growth_summary()['precheck']['coalesced']`，可审计。
        - **让出**：观察器跌破自己的底线时，评估之间显式让出更长的 CPU 时间片
          （`paced` 计数）。生长不是实时路径，观察是。
        """
        while not self._dn_precheck_stop.is_set():
            self._dn_precheck_wakeup.wait(timeout=0.2)
            if self._dn_precheck_stop.is_set():
                return
            with self._dn_precheck_state:
                if not self._dn_precheck_wakeup.is_set():
                    continue
                self._dn_precheck_wakeup.clear()
            with self._dn_precheck_state:
                self._dn_precheck_evaluations += 1
            try:
                degraded = self._dn_growth_degraded()
            except Exception as exc:  # noqa: BLE001 - 预检失败如实记录，绝不误判
                message = f"{type(exc).__name__}: {exc}"
                with self._dn_precheck_state:
                    self._dn_precheck_last_error = message
                    if len(self._dn_precheck_errors) < 32:
                        self._dn_precheck_errors.append(message)
                degraded = False
            if degraded:
                with self._dn_precheck_state:
                    self._dn_precheck_requests += 1
                growth = self._dn_growth
                if growth is not None and not growth.request_cycle():
                    # 没有后台生长线程时如实就地执行一轮（仍然在生长侧线程上）。
                    # 与转移线程的同步 fallback 一样，必须持有同一把 `_dn_graph_lock`：
                    # 否则该轮生长会与读取路径并发改写同一张图。这里不 join 任何线程。
                    with self._dn_graph_lock:
                        self._dn_growth_cycle()
            # 显式让出 CPU：观察器跌破底线时让得更久。生长有富余，观察没有。
            try:
                below = self.visual_organ.stats().below_required_floor
            except Exception:  # noqa: BLE001 - 统计失败按不降级处理
                below = False
            if below:
                with self._dn_precheck_state:
                    self._dn_precheck_paced += 1
                time.sleep(0.002)
            else:
                time.sleep(0)

    def _dn_growth_degraded(self) -> bool:
        """只读退化预检（在生长线程持有的同一把锁下进行，绝不与提交并发）。

        持续证据拒绝期间直接返回 False：预检的唯一效果是请求一轮生长，而那一轮
        必然被拒绝，因此这里不再产生任何可能提交生长的请求（本函数本就不提交）。

        §C 只读分相计时：本函数跑在预检线程上，把"等锁 / split / degraded() 单次
        调用"三段分别记下来——这三段与周期线程争同一把图锁，是"生长活动拖慢
        周期"的候选机理之一。判定与返回值逐位不变。
        """
        if self._dn_growth is None:
            return False
        if self._dn_evidence_refusal is not None:
            return False
        if not self._dn_growth.rollback_target_available \
                and self._dn_growth.last_verified is not None:
            # §B：检查点 v3 只为回滚目标留完整图。重启 + 回退之后新的回滚目标**存在
            # 但没有随文件带来的图** ⇒ 配对退化预检**不可用**。如实计数（进运行摘要），
            # 返回 False —— 绝不把"测不了"当成"没退化"，也绝不拿别的世代的图顶替。
            # 还没有任何已验证世代时不走这条（那是"无可退化"，语义不同，照旧走原有
            # 路径与分相计时）。
            with self._dn_precheck_state:
                self._dn_precheck_unavailable += 1
            return False
        _total_started = time.perf_counter()
        try:
            _lock_started = time.perf_counter()
            with self._dn_graph_lock:
                _note_phase(self, "precheck.graph_lock_wait",
                                    time.perf_counter() - _lock_started)
                _split_started = time.perf_counter()
                _, holdout = self._dn_growth.split()
                _note_phase(self, "precheck.split",
                                    time.perf_counter() - _split_started)
                if len(holdout) < 2:
                    return False
                _degraded_started = time.perf_counter()
                result = self._dn_growth.degraded(holdout)
                _note_phase(self, "precheck.degraded",
                                    time.perf_counter() - _degraded_started)
                return result
        except Exception:  # noqa: BLE001 - 预检失败如实不触发，绝不误判
            return False
        finally:
            _note_phase(self, "precheck.total",
                                time.perf_counter() - _total_started)

    def _annotate_learning_status(self, record: dict[str, Any]) -> None:
        """在落账前用**唯一推导函数**写入显式学习状态与评测阶段（缺字段⇒失败闭合）。

        推导抛错时该记录以 ``learning_status="failed_closed"`` 落账并附
        ``learning_status_error``：绝不默认当成 accepted，也绝不默认当成
        candidate_failed。评测阶段同理由**唯一推导函数**补齐；新版记录自带的显式
        字段优先（``setdefault``），推不出时不伪造阶段，只记
        ``evaluation_stage_error``（由汇总进入 unclassified，绝不猜测）。
        """
        try:
            record["learning_status"] = classify_growth_learning_status(record)
            record["learning_status_error"] = None
        except DNGrowthError as exc:
            record["learning_status"] = LEARNING_STATUS_FAILED_CLOSED
            record["learning_status_error"] = f"{type(exc).__name__}: {exc}"
        try:
            evaluation = classify_growth_evaluation(record)
        except DNGrowthError as exc:
            record["evaluation_stage_error"] = f"{type(exc).__name__}: {exc}"
        else:
            record.setdefault("evaluation_stage", evaluation["evaluation_stage"])
            record.setdefault("evaluated", evaluation["evaluated"])
            record.setdefault("precondition_rejected",
                              evaluation["precondition_rejected"])
            record["evaluation_stage_error"] = None

    def _persist_dn_candidate_evidence(self, evidence: Mapping[str, Any]) -> None:
        from xiaomeng.neural.growth import (
            candidate_evidence_width_bound,
            validate_candidate_evidence,
        )
        # 校验上界跟随**声明的**观察宽度（这条通道自己的宽度），而不是修复前写死
        # 的 256：否则本运行写出的合法记录会被自己的校验判成损坏。
        max_width = candidate_evidence_width_bound(
            len(getattr(self, "_observation_dimensions", ()) or ()))
        if not validate_candidate_evidence(evidence, max_width=max_width):
            raise ValueError("invalid candidate evidence refused")
        digest = evidence["candidate_digest"]
        path = compute_graph_path(self.config.data_root).parent / "candidate-evidence" / f"{digest}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != evidence or not validate_candidate_evidence(
                    saved, max_width=max_width):
                raise ValueError("candidate evidence digest collision or corruption")
            return
        persist_genesis_snapshot(path, evidence)

    def _record_dn_growth(self, record: dict[str, Any]) -> dict[str, Any]:
        """Annotate + append + persist one growth record (ordering is the contract)."""
        self._annotate_learning_status(record)
        self._dn_growth_records.append(record)
        self._dn_persist_growth(record)
        return record

    def _dn_growth_cycle(self) -> None:
        """有界自动生长一轮；任何失败都如实记录，绝不影响主体运行。

        §C 只读分相计时：本方法跑在后台生长线程上（并且整轮持有图锁），因此
        "一轮生长实际跑了多久"必须与周期耗时分开报——它才是"生长活动"这一
        协变量的量化形式。判定与副作用逐位不变。
        """
        _growth_started = time.perf_counter()
        try:
            _run_dn_growth_cycle(self)
        finally:
            _note_phase(self, "growth.cycle",
                        time.perf_counter() - _growth_started)

    def dn_growth_evidence(self, *, limit: int = 4) -> dict[str, tuple[Any, ...]]:
        """从本主体**已持久化**的真实证据里取生长证据（不伪造、不补时间戳）。

        - ``evidence_refs``：最近若干条已验证 episode 的 episode_id 与
          prediction_id（独立引用，各自指向磁盘上真实存在的记录）；
        - ``support``：这些 episode 的**逐条**已验证转移身份
          （``verified_transition:<episode_id>|<action_key>|<verification_status>``），
          逐条独立、互不重复，且是真实发生过的事实；
        - ``counterexamples``：同一次转移的**独立验证事件 id**。它不是编造的反例，
          而是"这些后果同样可以由别的结构解释"的独立见证——独立验证者本来就有
          可能给出相反的结论，用它作为反例组可以避免证据自证；
        - ``holdout_markers``：更早（未参与本次生长）的已验证 episode id；若没有
          更早的 episode，则用主体账本 id 作为保留集标记（保留集必须非空）。

        证据不足时（例如没有任何已验证 episode）返回的元组可能少于 2 个引用，
        此时图的证据门会直接拒绝生长——本方法**不补**任何伪造引用。
        """
        episodes = tuple(self.episodes.load_all())
        verified = [item for item in episodes if item.verification_status == "VERIFIED"]
        recent = verified[-limit:]
        refs: list[str] = []
        for episode in recent:
            refs.append(f"episode:{episode.episode_id}")
            if episode.prediction_id:
                refs.append(f"prediction:{episode.prediction_id}")
        support = tuple(
            f"verified_transition:{episode.episode_id}|{episode.action_key}"
            f"|{episode.verification_status}"
            for episode in recent)
        counterexamples = tuple(
            f"verification_event:{episode.verification_event_id}" for episode in recent)
        earlier = verified[:-limit] if limit else verified
        holdout = tuple(f"episode:{episode.episode_id}" for episode in earlier)
        if not holdout:
            holdout = (f"p1-ledger:{self.ledger.ledger_id}" if self.ledger is not None
                       else f"data-root:{self.config.data_root.resolve()}",)
        return {
            "evidence_refs": tuple(dict.fromkeys(refs)),
            "support": support,
            "counterexamples": counterexamples,
            "holdout_markers": holdout,
        }

    def grow_dn_read_path(
        self,
        *,
        operation: str,
        weight: float = 0.5,
        node_id: str | None = None,
        evidence_refs: Sequence[str] | None = None,
        support: Sequence[object] | None = None,
        counterexamples: Sequence[object] | None = None,
        holdout_markers: Sequence[object] | None = None,
    ) -> dict[str, Any]:
        """用真实证据在 DN 计算子图上生长一条结构，并如实记录它是否改变了预测。

        ``operation``（全部走 `graph.propose_mutation` + `commit_mutation`，
        证据不足时图**直接拒绝**，本方法如实返回 ``status=REJECTED``）：

        - ``"hidden-node"``：在既有隐藏层同层新增一个隐藏节点，并连一条**出边**
          到输出节点。此时新节点没有任何入边，激活恒为 0，因此预测**不变**——
          这是**惰性生长**，被记为 ``inert=True``，绝不冒充生长。
        - ``"hidden-node-input"``：给指定隐藏节点（``node_id``）连一条来自观察
          输入节点的**入边**，使它真正进入前向。
        - ``"feed-forward-edge"``：直接连一条观察输入节点 → 输出节点的边。

        ``changed`` 只陈述"同一输入、同一动作下 DN 预测是否变化"这一事实，
        **不**声称变化是改善：DN 误差可能变差，那也如实报告。
        """
        if self._dn_subgraph is None:
            return self._dn_growth_refused(
                operation, "dn-not-attached: no compute subgraph is open")
        graph = self._dn_subgraph.graph
        if self._dn_reference_values is None or self._dn_reference_action is None:
            return self._dn_growth_refused(
                operation, "dn-growth-refused: no real observed reference transition yet")
        evidence = self.dn_growth_evidence()
        refs = tuple(evidence_refs) if evidence_refs is not None else evidence["evidence_refs"]
        evidence = {
            "evidence_refs": refs,
            "support": tuple(support) if support is not None else evidence["support"],
            "counterexamples": (tuple(counterexamples) if counterexamples is not None
                                else evidence["counterexamples"]),
            "holdout_markers": (tuple(holdout_markers) if holdout_markers is not None
                                else evidence["holdout_markers"]),
        }
        inputs = dn_input_vector(
            self._dn_reference_values, self._dn_subgraph.shape.input_dim,
            dimensions=self._observation_dimensions)
        before = self._dn_reference_forward(inputs)
        before_prediction = None if before is None else tuple(before.prediction)
        state_before = (graph.revision, len(graph.nodes), len(graph.edges))
        try:
            created = self._dn_commit_growth(operation, weight=weight, node_id=node_id,
                                             evidence=evidence)
        except Exception as exc:  # noqa: BLE001 - 证据门拒绝就是拒绝，如实记录
            return self._dn_growth_refused(
                operation, f"{type(exc).__name__}: {exc}", evidence=evidence,
                state_before=state_before, before_prediction=before_prediction)
        after = self._dn_reference_forward(inputs)
        after_prediction = None if after is None else tuple(after.prediction)
        changed = (before_prediction is not None and after_prediction is not None
                   and before_prediction != after_prediction)
        # 结构生长必须落盘：否则重启后子图回到旧结构，"生长改变预测"就只存在于
        # 内存里。保存是原子写（graph.save：临时文件 + fsync + os.replace）。
        save_error: str | None = None
        try:
            self._dn_subgraph.save()
        except Exception as exc:  # noqa: BLE001 - 如实记录，绝不假装已持久化
            save_error = f"{type(exc).__name__}: {exc}"
        record = {
            "operation": operation,
            "status": "COMMITTED" if save_error is None else "COMMITTED_UNPERSISTED",
            "save_error": save_error,
            "graph_path": None if self._dn_subgraph.path is None
            else str(self._dn_subgraph.path),
            "weight": float(weight),
            "created_node_id": created.get("node_id"),
            "created_edge_id": created.get("edge_id"),
            "graph_revision_before": state_before[0],
            "graph_revision_after": graph.revision,
            "nodes_before": state_before[1],
            "nodes_after": len(graph.nodes),
            "edges_before": state_before[2],
            "edges_after": len(graph.edges),
            "reference_action": self._dn_reference_action,
            "reference_input_dims": len(inputs),
            "prediction_before": None if before_prediction is None else list(before_prediction),
            "prediction_after": None if after_prediction is None else list(after_prediction),
            "changed": changed,
            "inert": not changed,
            "diagnostic": None if changed else (
                "dn-growth-inert: the committed structure does not change the DN "
                "prediction for the reference input (e.g. a node with no incoming "
                "edge has zero activation)"),
            "evidence_refs": list(evidence["evidence_refs"]),
            "support": list(evidence["support"]),
            "counterexamples": list(evidence["counterexamples"]),
            "holdout_markers": list(evidence["holdout_markers"]),
        }
        self._dn_growth_records.append(record)
        self._dn_persist_growth(record)
        return dict(record)

    def _dn_growth_refused(self, operation: str, diagnostic: str, *,
                           evidence: Mapping[str, Any] | None = None,
                           state_before: tuple[int, int, int] | None = None,
                           before_prediction: tuple[float, ...] | None = None,
                           ) -> dict[str, Any]:
        """生长被拒绝/无法进行时的如实记录（不写任何结构，不伪造预测）。"""
        record = {
            "operation": operation,
            "status": "REJECTED",
            "diagnostic": diagnostic,
            "changed": False,
            "inert": False,
            "evidence_refs": list((evidence or {}).get("evidence_refs", ())),
            "support": list((evidence or {}).get("support", ())),
            "counterexamples": list((evidence or {}).get("counterexamples", ())),
            "holdout_markers": list((evidence or {}).get("holdout_markers", ())),
            "graph_revision_before": None if state_before is None else state_before[0],
            "graph_revision_after": None if self._dn_subgraph is None
            else self._dn_subgraph.graph.revision,
            "prediction_before": None if before_prediction is None
            else list(before_prediction),
            "prediction_after": None,
        }
        self._dn_growth_records.append(record)
        self._dn_persist_growth(record)
        return dict(record)

    def _dn_commit_growth(self, operation: str, *, weight: float,
                          node_id: str | None,
                          evidence: Mapping[str, Any]) -> dict[str, Any]:
        """提交一次结构变异；证据不足时由图的证据门抛错（本方法不吞错）。"""
        if not _learning_gate_enabled(self):
            # 防务性失败闭合：统一学习门关闭时任何生长提交都必须被拒绝，
            # 即使调用方绕过了生长轮的入口检查。
            raise RuntimeError(
                "dn growth commit refused: the unified learning gate is off")
        assert self._dn_subgraph is not None
        graph = self._dn_subgraph.graph
        shape = self._dn_subgraph.shape
        refs = tuple(evidence["evidence_refs"])
        extra = {
            "support": tuple(evidence["support"]),
            "counterexamples": tuple(evidence["counterexamples"]),
            "holdout_markers": tuple(evidence["holdout_markers"]),
        }
        observation_node = self._dn_node_id("dn-input")
        output_node = self._dn_node_id("dn-output")
        if operation == "feed-forward-edge":
            if observation_node is None or output_node is None:
                raise ValueError("compute subgraph has no observation/output node")
            mutation = graph.propose_mutation(
                "CONNECT",
                payload={
                    "source_node": observation_node,
                    "target_node": output_node,
                    "edge_kind": f"dn-weight:{float(weight)!r}",
                    "scope": COMPUTE_SCOPE,
                },
                evidence_refs=refs, lifecycle="VERIFIED", **extra)
            graph.commit_mutation(mutation)
            return {"edge_id": graph.edges[-1].edge_id}
        if operation == "hidden-node":
            if output_node is None:
                raise ValueError("compute subgraph has no output node")
            mutation = graph.propose_mutation(
                "CREATE",
                payload={"node": {
                    "node_kind": "dn-hidden",
                    "latent_state": [1.0] * shape.hidden_width,
                    "scope": COMPUTE_SCOPE,
                    "layer": shape.hidden_layers,
                }},
                evidence_refs=refs, lifecycle="VERIFIED", **extra)
            graph.commit_mutation(mutation)
            new_node = graph.nodes[-1].node_id
            mutation = graph.propose_mutation(
                "CONNECT",
                payload={
                    "source_node": new_node,
                    "target_node": output_node,
                    "edge_kind": f"dn-weight:{float(weight)!r}",
                    "scope": COMPUTE_SCOPE,
                },
                evidence_refs=refs, lifecycle="VERIFIED", **extra)
            graph.commit_mutation(mutation)
            return {"node_id": new_node, "edge_id": graph.edges[-1].edge_id}
        if operation == "hidden-node-input":
            if observation_node is None or node_id is None:
                raise ValueError(
                    "hidden-node-input requires an observation node and a node_id")
            mutation = graph.propose_mutation(
                "CONNECT",
                payload={
                    "source_node": observation_node,
                    "target_node": node_id,
                    "edge_kind": f"dn-weight:{float(weight)!r}",
                    "scope": COMPUTE_SCOPE,
                },
                evidence_refs=refs, lifecycle="VERIFIED", **extra)
            graph.commit_mutation(mutation)
            return {"edge_id": graph.edges[-1].edge_id}
        raise ValueError(f"unsupported dn growth operation: {operation}")

    def _dn_node_id(self, kind: str) -> str | None:
        """按 ``(layer, node_id)`` 取该类型里确定性最小的节点 id。"""
        if self._dn_subgraph is None:
            return None
        candidates = sorted(
            (node for node in self._dn_subgraph.graph.active_nodes
             if node.node_kind == kind),
            key=lambda node: (node.layer, node.node_id))
        return None if not candidates else candidates[0].node_id

    def _dn_projection_diagnostics(self) -> dict[str, Any] | None:
        """投影族的**轮级拒绝明细**（有界只读），或 ``None``（没声明这条策略）。

        §G3 缺口：生长事件只记"被提交/被拒的候选"，于是"投影族一次都没进事件"在
        生产侧无法区分"根本没提出"与"提了被拒"。这里把生长模块自己已有的有界报告
        （最近 32 轮的 considered/constructed/reconciled/kept 与拒绝原因直方图）
        附在**每一条**生长事件上 —— 只在声明了该策略时出现，未声明时载荷逐位不变。
        """
        growth = self._dn_growth
        reader = getattr(growth, "projection_diagnostics_report", None)
        if growth is None or not callable(reader):
            return None
        report = reader()
        policy = report.get("policy") if isinstance(report, dict) else None
        return report if policy is not None else None

    def _dn_gated_diagnostics(self) -> dict[str, Any] | None:
        """门控族的**轮级账目**（有界只读），或 ``None``（没声明这条策略）。

        M3（R2）缺口：生长事件只记"被提交/被拒的赢家"，于是"门控候选一次都没进事件"
        在生产侧无法区分"根本没提出"与"提了被拒"。这里把生长模块自己已有的有界报告
        （最近 32 轮的 considered/constructed/previewed/reconciled/kept/entered/
        accepted + 按原因分组的拒绝直方图 + 每个输出维当前持有的特征数与层标签）
        附在**每一条**生长事件上 —— 只在声明了该策略时出现，未声明时载荷逐位不变。
        """
        growth = self._dn_growth
        reader = getattr(growth, "gated_diagnostics_report", None)
        if growth is None or not callable(reader):
            return None
        report = reader()
        policy = report.get("policy") if isinstance(report, dict) else None
        return report if policy is not None else None

    def _dn_persist_growth(self, record: Mapping[str, Any]) -> None:
        """Persist a growth decision and close persistence failures explicitly.

        The graph may already be durable when the audit event fails. In that
        case further growth is frozen and a separately scannable failure event
        is attempted; neither path is silently treated as a successful audit.
        """
        payload_record = dict(record)
        diagnostics = self._dn_projection_diagnostics()
        if diagnostics is not None:
            # 只加一个键（声明了投影策略时才有）；未声明时 dict(record) 逐位不变。
            payload_record["projection_diagnostics"] = diagnostics
        # K1（§K）：把判定监督的**目标维与这一轮到底用没用**附在同一条生长事件上
        # （只在声明了该策略时出现；未声明时载荷逐位不变）。"缺判定的轮次不提议"
        # 这件事因此可逐条复算，而不是只能从"这一轮没有事件"去猜。
        supervision = getattr(self._dn_growth, "verdict_supervision_report", None)
        supervision_record = supervision() if callable(supervision) else None
        if supervision_record is not None:
            payload_record["verdict_supervision"] = supervision_record
        # §Q：把被监督维覆盖的**逐轮账目**附在同一条生长事件上（只在声明了维覆盖时
        # 出现；未声明时载荷逐位不变）。"哪些维被试过 / 被监督维这轮为什么没被提议"
        # 因此可逐条复算，而不是只能从"这一轮没有事件"去猜。
        coverage = getattr(
            self._dn_growth, "supervised_dimension_coverage_report", None)
        coverage_record = coverage() if callable(coverage) else None
        if coverage_record is not None:
            payload_record["supervised_dimension_coverage"] = coverage_record
        # M1+M3（R2）：门控族的轮级账目同一条纪律——只在声明了该策略时出现
        # （未声明时载荷逐位不变），"门控候选到底提没提、被谁挤掉"因此可逐条复算。
        gated = self._dn_gated_diagnostics()
        if gated is not None:
            payload_record["gated_diagnostics"] = gated
        # §AF：资格痕迹的**逐轮只读账**（tag 尺寸直方图 / 来源码 / 失败闭合计数 /
        # 候选真的用了哪些列、哪些越出 tag）。只在声明了这条策略时出现；未声明时
        # 载荷逐位不变（读者返回 None ⇒ 连键都不写）。
        tag_reader = getattr(self._dn_growth, "eligibility_tag_report", None)
        tag_record = tag_reader() if callable(tag_reader) else None
        if tag_record is not None:
            payload_record["eligibility_tag"] = tag_record
        # §AG：教学通道的**逐轮只读账**（门的开/闭行数 / tag 命中列数 / 掩码后行数 /
        # 完整案行数 / 失败闭合计数）。只在声明了这条策略时出现；未声明时载荷逐位
        # 不变（读者返回 None ⇒ 连键都不写）。
        modulator_reader = getattr(
            self._dn_growth, "teaching_modulator_report", None)
        modulator_record = modulator_reader() if callable(modulator_reader) else None
        if modulator_record is not None:
            payload_record["teaching_modulator"] = modulator_record
        # §AI：信用目标的**逐轮只读账**（声明的产出维 + 维名 + 解析出的维号 +
        # gate 开/闭行数 + 每一条经历上实际使用的目标值/它为什么没被替换 + 产出维
        # 这一轮为什么被写/没被写）。只在声明了这条策略时出现；未声明时载荷逐位不变
        # （读者返回 None ⇒ 连键都不写）。
        credit_reader = getattr(self._dn_growth, "credit_target_report", None)
        credit_record = credit_reader() if callable(credit_reader) else None
        if credit_record is not None:
            payload_record["credit_target"] = credit_record
        try:
            event = self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_dn_growth",
                payload=payload_record,
            )
            if isinstance(record, dict):
                record["persisted_event_id"] = event.event_id
                record["persistence_status"] = "PERSISTED"
            return
        except Exception as exc:  # noqa: BLE001 - failure is closed below
            message = f"{type(exc).__name__}: {exc}"
            self._dn_growth_persistence_failed = True
            self._dn_growth_persistence_errors.append(message)
            if isinstance(record, dict):
                record["persistence_status"] = "FAILED_CLOSED"
                record["persistence_error"] = message
            failure_payload = {
                "schema": "dn-growth-persistence-failure-v1",
                "status": "FAILED_CLOSED",
                "original_status": record.get("status"),
                "error": message,
                "original_record": dict(payload_record),
                "graph_mutation_retained": True,
                "further_growth_blocked": True,
            }
            try:
                failure_event = self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_dn_growth_persistence_failure",
                    payload=failure_payload,
                )
                if isinstance(record, dict):
                    record["failure_event_id"] = failure_event.event_id
                return
            except Exception as failure_exc:  # noqa: BLE001 - surface both causes
                failure_message = f"{type(failure_exc).__name__}: {failure_exc}"
                self._dn_growth_persistence_errors.append(failure_message)
                raise RuntimeError(
                    "growth decision persistence and failure closure both failed: "
                    f"primary={message}; closure={failure_message}") from failure_exc

    def assess_human_learning(
        self,
        *,
        held_out: Iterable[LearningEpisode] = (),
        behavior_change_observed: bool = False,
        restart_recovered: bool = False,
        parameter_evidence: ParameterPredictionEvidence | None = None,
        ordered_episodes: Iterable[LearningEpisode] | None = None,
    ) -> HumanLearningAssessment:
        """Assess the current subject from complete production evidence.

        The behaviour/restart links are **measured** from the real episodes the
        complete runtime already persisted, via
        :func:`xiaomeng.learning.behavior_evidence.measure_behavior_evidence`;
        the caller cannot upgrade the result by asserting the legacy booleans.
        The caller must still provide ``held_out`` episodes from a genuinely
        held-out run, and may pass an **independent** parameter-level evaluation
        through ``parameter_evidence``.

        One evidence-verified chronology is used for **both** the behaviour
        measurement and the evaluator, and it contains exactly the episodes the
        learner accepted (``learner.accepted_episodes()``).  Episodes the
        runtime persisted without admitting them to the learner -- for example
        an unchanged observation -- are **not** ingested here and are not
        counted in any number; their only trace is the
        ``human_learning_evidence_population`` diagnostic recorded in the
        subject metadata.  The accepted set is verified against the complete
        repository's canonical events, attributed to the run that admitted each
        episode (its own ``learning_admission.run_id``) and ordered by the
        **verified run chain** through the same
        :func:`xiaomeng.runtime.verified_run_order.verified_run_order`
        derivation the acceptance authority calls: production writes one fixed
        session id for every run, and a machine reboot restarts the monotonic
        clock, so a single-session ``monotonic_ns`` sort cannot order runs and
        is never used to.  The restart boundary is that same chain fact (the
        first episode of the last contributing run) and there is no caller
        parameter for it: when the chain is unreadable, cannot attribute an
        episode, covers only one contributing run or contradicts the episode
        clocks, the boundary is refused with ``None`` and a stable reason, never
        degraded to a clock-derived guess.  ``ordered_episodes`` may supply
        that chronology explicitly, but it must be the evidenced chain order of
        exactly the episodes the learner holds: a missing, extra, duplicated,
        altered or merely reordered record is refused before any checkpoint is
        written.  An arbitrary order is never trusted.

        Fail-closed by default: when no independent parameter evaluation is
        supplied the channel is recorded as the explicit not-measured state, so
        the assessment can never reach ``LEARNED`` on an unmeasured parameter
        consequence.  The result is persisted in the subject checkpoint and
        learner snapshot, so a later training flush cannot erase the evidence.
        """
        accepted = self.learner.accepted_episodes()
        events = {event.event_id: event for event in self.events.verify_all()}
        if ordered_episodes is None:
            episodes = order_episodes(accepted, events).episodes
        else:
            supplied = tuple(ordered_episodes)
            chronology = order_episodes(supplied, events)
            if chronology.episodes != supplied:
                raise ValueError(
                    "ordered_episodes is not the evidenced chronology of its own "
                    "events; refusing to reorder or trust a caller-supplied sequence")
            episodes = supplied
        # The run order and the restart boundary are the verified chain's facts,
        # derived by the one shared function (the acceptance authority calls the
        # same one).  An unverifiable chain is a refusal, not a fallback: the
        # empty chain yields ``run_chain_unverified`` with no boundary, and the
        # sequence stays the evidence-verified ``order_episodes`` result.
        try:
            chain_records: tuple[Any, ...] = self.events.verify_run_lifecycle()
        except Exception:  # noqa: BLE001 - an unverifiable chain is a refusal
            chain_records = ()
        run_order = verified_run_order(episodes, events, chain_records)
        if ordered_episodes is not None and run_order.episodes != episodes:
            raise ValueError(
                "ordered_episodes is not the verified-run-chain order of the "
                "learner's accepted episodes; refusing a caller sequence the "
                "verified chain does not support")
        episodes = run_order.episodes
        restart_boundary = run_order.boundary.index
        persisted = self.episodes.load_all()
        accepted_ids = {episode.episode_id for episode in accepted}
        persisted_by_id = {episode.episode_id: episode for episode in persisted}
        for episode in accepted:
            # An event-rebuilt record alone is not evidence: the accepted
            # episode must correspond to a persisted repository record, field
            # for field.  A caller-accepted, never-persisted episode (or one
            # whose stored fields differ) is refused before any write.
            stored = persisted_by_id.get(episode.episode_id)
            if stored is None:
                raise EpisodeChronologyError(
                    "missing_persisted_episode",
                    f"learner-accepted episode {episode.episode_id!r} has no "
                    "persisted repository record; an event-rebuilt record is not "
                    "a persisted episode",
                    episode_id=episode.episode_id, session_id=episode.session_id)
            if stored != episode:
                raise EpisodeChronologyError(
                    "persisted_episode_mismatch",
                    f"learner-accepted episode {episode.episode_id!r} differs from "
                    "its persisted repository record",
                    episode_id=episode.episode_id, session_id=episode.session_id)
        unaccepted_ids = sorted(
            episode.episode_id for episode in persisted
            if episode.episode_id not in accepted_ids)
        population = {
            "schema": "human-learning-evidence-population-v1",
            "accepted": len(accepted),
            "persisted": len(persisted),
            "unaccepted": len(unaccepted_ids),
            "unaccepted_episode_ids": unaccepted_ids,
            "admission": (
                "learner-accepted-only: persisted-but-unaccepted episodes are "
                "reported as a diagnostic, never ingested or counted"),
        }
        self._subject_metadata["human_learning_evidence_population"] = population
        # 同一份"已验证运行链"边界事实的对外记录：形状与验收报告的 chronology
        # 字段完全一致（basis + 稳定 reason），使运行期与权威验收可以逐字段对账，
        # 而不是各自给出一套判据。
        restart_boundary_fact = run_order.boundary.as_record()
        self._subject_metadata["human_learning_restart_boundary"] = restart_boundary_fact
        parameter_channel = (parameter_evidence if parameter_evidence is not None
                             else not_measured_parameter_evidence(
                                 "production assessment ran without an independent "
                                 "parameter-level evaluation; the parameter channel "
                                 "is unmeasured and cannot support LEARNED"))
        behavior_evidence = measure_behavior_evidence(
            episodes, restart_boundary=restart_boundary,
            parameter_evidence=parameter_channel)
        assessment = self.learner.human_learning_assessment(
            held_out=tuple(held_out),
            behavior_evidence=behavior_evidence,
            parameter_evidence=parameter_channel,
            ordered_episodes=episodes,
        )
        self._human_learning_assessment = assessment
        self._subject_metadata["human_learning_assessment"] = assessment.to_dict()
        # 显式、低频、带证据的调用：调用方在返回后应当能读到这份评估，
        # 因此强制落盘（等待时长进 `force_waits`）。
        self._save_subject_state(force=True)
        # 落盘会从活动检查点重建 `_subject_metadata`，因此把诊断重新挂回，
        # 使调用方在返回后仍能读到本次评估的 evidence population 与边界事实。
        self._subject_metadata["human_learning_evidence_population"] = population
        self._subject_metadata["human_learning_restart_boundary"] = restart_boundary_fact
        if self._learning_gate_open():
            self.learner.snapshot(self.learner_snapshot_path, assessment=assessment)
        return assessment

    def _active_subject_metadata(self) -> dict[str, Any]:
        """Read the active checkpoint's metadata, cached while the file is ours.

        Why: the metadata section is ~4 KB, but the only supported way to read it
        re-parses the whole 19 MB checkpoint.  Measured at full working set that
        is 1.39 s per checkpoint, 43 % of the checkpoint cost, on the run loop.

        Correctness condition: any external writer replaces the file atomically,
        so its identity changes.  The cache is therefore keyed on
        ``(inode, size, mtime_ns)``; any external replacement invalidates it and
        the next call re-reads from disk.  Nothing is invented: a cache hit
        returns exactly the metadata this process last wrote.

        T24：生产主体是**唯一**的生命周期权威，因此"外部写者"只可能发生在
        本次进程之外（例如另一个生产运行、或旧桌面路径在此前写过的检查点）。
        旧桌面路径一旦检测到生产主体已占用该数据根就会拒绝启动。
        """
        stamp = self._active_subject_metadata_stamp()
        if stamp is not None and stamp == self._subject_metadata_stamp:
            return dict(self._subject_metadata_cache)
        metadata = self._subject_store.read_active_metadata()
        self._subject_metadata_reads += 1
        self._subject_metadata_stamp = stamp
        self._subject_metadata_cache = dict(metadata)
        return dict(metadata)

    def _active_subject_metadata_stamp(self) -> tuple[int, int, int] | None:
        try:
            stat = self._subject_store.active_path.stat()
        except OSError:
            return None
        return (int(getattr(stat, "st_ino", 0)), int(stat.st_size),
                int(stat.st_mtime_ns))

    def _remember_active_subject_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Record what this process just wrote so the next read can be cached."""
        self._subject_metadata_cache = dict(metadata)
        self._subject_metadata_stamp = self._active_subject_metadata_stamp()

    def _effective_checkpoint_interval(self) -> int:
        """检查点间隔：由它自己的实测代价推出，不是拍脑袋的数字。

        ``interval ≥ 单次检查点耗时 / (budget × 单条转移耗时)``，下界保持既有
        的 4（证据链本来就逐条持久化，检查点只是派生快照），上界 64 保证崩溃
        恢复窗口有界。测量未就绪时返回既有 4。
        """
        save = self._checkpoint_save_seconds
        span = self._transition_span_seconds
        if save <= 0.0 or span <= 0.0:
            return self._checkpoint_transition_interval
        needed = int(math.ceil(save / (self._checkpoint_cost_budget * span)))
        return max(self._checkpoint_transition_interval,
                   min(self._checkpoint_max_interval, needed))

    def live_checkpoint_cadence_declaration(self) -> str:
        """live 路径的检查点节奏声明（§C）：`every-cycle` / `measured`。"""
        return str(self._live_checkpoint_cadence)

    def declared_live_checkpoint_every(self) -> "int | Callable[[], int]":
        """交给调度器的检查点间隔**声明**（§C 修复的唯一开关）。

        - ``every-cycle``：常量 1 —— 每个周期都落检查点，**逐位等于修复前行为**；
        - ``measured``：把 ``_effective_checkpoint_interval()``（T18 已声明的
          "间隔由实测代价推导"规则，`run(steps)` 路径一直在用）交给调度器每周期
          重新求值。它只改"多久落一次派生快照"，不改**落什么**、不改任何门；
          证据链（账本/episode/事件）仍逐条耐久，收尾与终局仍然强制落盘。
        """
        if self._live_checkpoint_cadence == "measured":
            return self._effective_checkpoint_interval
        if getattr(self, "_live_offload", None) is not None:
            # §R 阶段 2（只在显式声明时）：调度器自己的检查点也走**有界节拍**
            # （每 `LIVE_DEFERRED_CHECKPOINT_INTERVAL` 个已结算转移一次），否则
            # 闭环节奏省下的钱会被"调度器每周期一份"在邻接周期之间重新花掉
            # （实测：阶段 2 的 `checkpoint.metadata_build` 330 次 / 529.7 s、
            # `checkpoint.lock_wait` 590.1 s 全在调度器线程上，把 873 s 墙钟推到了
            # `cycle.*` 之外）。
            return LIVE_DEFERRED_CHECKPOINT_INTERVAL
        return 1

    def _settle_live_checkpoint(self, *, verified: bool) -> None:
        """已结算转移处的派生检查点（live 路径）。

        §C 修复：修复前 live 路径对**每一个**已结算 episode 都重建整份元数据并
        入队一份检查点，完全绕过了它自己已经声明的间隔合同（`run(steps)` 路径的
        `_drain_transition_result` 一直按 `_effective_checkpoint_interval()` 节流）。
        `every-cycle` 声明下这里逐位等于修复前（无条件落盘 + `save_best` 默认规则）；
        `measured` 声明下与 `_drain_transition_result` 逐条同规则（含 `save_best`
        的间隔与"被跳过的次数如实计数"）。
        """
        self._live_settled_transitions += 1
        # 没有这个字段的宿主（既有单元测试桩、只读视图）走**逐位相同**的旧路径：
        # `getattr` 的缺省就是"没有声明"。
        if getattr(self, "_live_offload", None) is not None:
            # §R 阶段 2：声明的"把学习挪出闭环"。闭环节奏里**不做**元数据构建、
            # 不入队、不等生长排空、不等图锁——只记两个整数并把"欠着的检查点"
            # 交给有界后台延迟线程（每 `interval` 个已结算转移最多一次）。
            self._defer_live_checkpoint(verified=verified)
            return
        if self._live_checkpoint_cadence != "measured":
            # 修复前行为：每个已结算转移一份（`save_best` 保持既有默认 True）。
            self._save_subject_state(verified=verified)
            self._live_checkpoint_transition = self._live_settled_transitions
            if verified:
                self._live_best_checkpoint_transition = self._live_settled_transitions
            return
        interval = self._effective_checkpoint_interval()
        since_last = (self._live_settled_transitions
                      - self._live_checkpoint_transition)
        should_checkpoint = since_last >= interval
        if not should_checkpoint and since_last >= self._checkpoint_transition_interval:
            self._checkpoint_skipped += 1
        if should_checkpoint:
            save_best = verified and (
                self._live_settled_transitions
                - self._live_best_checkpoint_transition >= interval * 2)
            self._save_subject_state(verified=verified, save_best=save_best)
            self._live_checkpoint_transition = self._live_settled_transitions
            if save_best:
                self._live_best_checkpoint_transition = self._live_settled_transitions
        elif verified:
            # 代数在内存里保持单调；下一次检查点/收尾会把事实落盘。
            self._subject_generation += 1

    # -- §R 阶段 2：有界的后台"延迟检查点"（只在显式声明时才存在） -------------
    def _defer_live_checkpoint(self, *, verified: bool) -> None:
        """把这条已结算转移"欠着的检查点"交给后台（闭环节奏里只做整数计数）。

        **有界**：① 每 `LIVE_DEFERRED_CHECKPOINT_INTERVAL` 个已结算转移最多触发
        一次构建；② 任何时刻最多**一个**构建在飞（新的请求合并进同一个待办，
        被合并的次数如实计数）；③ 后续的元数据/落盘失败**绝不影响闭环**（记一条
        既有失败账户 + 运行摘要，主体继续跑 ⇒ 与设计 §3.0 的失败闭合一致）。
        """
        state = self._live_offload or {}
        interval = int(state.get("deferred_checkpoint_interval_transitions")
                       or LIVE_DEFERRED_CHECKPOINT_INTERVAL)
        with self._offload_state_lock:
            self._offload_loop_settled += 1
            self._offload_pending = True
            if verified:
                self._offload_pending_verified = True
            due = (self._live_settled_transitions
                   - self._offload_last_build_transition) >= interval
            if not due:
                return
            if self._offload_thread is not None and self._offload_thread.is_alive():
                # 上一次构建还没做完：这条请求合并进去（如实计数），**绝不**在
                # 闭环节奏上等待它。
                self._offload_coalesced += 1
                return
            self._offload_stop.clear()
            self._offload_wakeup.clear()
            worker = Thread(target=self._offload_build_loop,
                            name="xiaomeng-live-checkpoint-deferral", daemon=True)
            self._offload_thread = worker
            worker.start()
        self._offload_wakeup.set()

    def _offload_build_loop(self) -> None:
        """后台延迟线程：构建一次检查点元数据并交给既有检查点工作线程写。

        构建、`wait_for_growth` 排空与图锁等待**全部**发生在这个线程上，因此
        闭环节奏不再付这三笔钱。构建失败**失败闭合**：记一条既有失败账户 +
        运行摘要，线程退出，等下一个间隔再试；主体继续跑。
        """
        while True:
            self._offload_wakeup.wait()
            with self._offload_state_lock:
                self._offload_wakeup.clear()
                if self._offload_stop.is_set():
                    self._offload_thread = None
                    return
                pending = self._offload_pending
                verified = self._offload_pending_verified
                self._offload_pending = False
                self._offload_pending_verified = False
                if not pending:
                    self._offload_thread = None
                    return
                self._offload_builds += 1
                self._offload_last_build_transition = self._live_settled_transitions
            started = time.perf_counter()
            try:
                # `verified` 与今天逐条同义：它只决定"代数是否前进"与 `save_best`
                # 的既有单调规则，判据本身一个数未改。
                self._save_subject_state(verified=verified)
                elapsed = time.perf_counter() - started
                with self._offload_state_lock:
                    self._offload_build_seconds += elapsed
                    self._offload_build_max_seconds = max(
                        self._offload_build_max_seconds, elapsed)
                    self._live_checkpoint_transition = self._live_settled_transitions
            except BaseException as exc:  # noqa: BLE001 - 后台失败绝不进闭环
                elapsed = time.perf_counter() - started
                with self._offload_state_lock:
                    self._offload_failures += 1
                    self._offload_last_failure = f"{type(exc).__name__}: {exc}"
                    self._offload_build_seconds += elapsed
                    self._offload_build_max_seconds = max(
                        self._offload_build_max_seconds, elapsed)
                try:
                    # 失败**必须**可审计：沿用既有的检查点失败事件账户（同一份
                    # payload 形状；"构建阶段"失败时替换报告为空，如实为空）。
                    self._record_checkpoint_write_failure(exc)
                except BaseException:  # noqa: BLE001 - 诊断绝不掩盖真实失败
                    pass
            # 只读分相计时：延迟构建的实测耗时（它**不在**闭环节奏里，因此不进
            # `cycle.*`，只进全局累加器，供报告与摘要分开读）。
            _note_phase(self, "offload.checkpoint_build", elapsed)
            with self._offload_state_lock:
                if self._offload_pending:
                    continue  # 构建期间又来了新的请求：同一线程再做一次
                self._offload_thread = None
                return

    def _stop_offload_thread(self) -> None:
        """收口：等后台延迟线程退出（有界），失败闭合地如实报错。"""
        if self._live_offload is None:
            return
        worker = self._offload_thread
        if worker is not None and worker is not current_thread():
            with self._offload_state_lock:
                self._offload_stop.set()
                self._offload_wakeup.set()
            worker.join(timeout=180.0)
            if worker.is_alive():
                raise RuntimeError("live checkpoint deferral worker did not stop")

    def _memory_sync_due(self) -> bool:
        """§R 阶段 2：治理记忆耐久同步是否到点（有界节拍，只读判据）。

        计数用 `_live_settled_transitions`（live 路径每个已结算转移自增一次）。
        拿不到这个计数的宿主（没有 live 循环）恒 True ⇒ 与今天逐位相同。
        §X：间隔**从声明本身读**（v1 = 16、v2 = 64；没有声明时用 v1 的 16 兜底，
        与 §R 逐位相同）。
        """
        settled = getattr(self, "_live_settled_transitions", None)
        if not isinstance(settled, int):
            return True
        interval = int((self._live_offload or {}).get(
            "memory_sync_interval_transitions")
            or LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL)
        return (settled - self._offload_memory_synced_transition) >= interval

    def _note_memory_sync_done(self) -> None:
        """记一次治理记忆耐久同步（只读计数；秒数从既有分相累加器读，不新增计时）。"""
        with self._offload_state_lock:
            self._offload_memory_syncs += 1
            self._offload_memory_synced_transition = int(
                getattr(self, "_live_settled_transitions", 0) or 0)
            try:
                phase = self._phase_timing.phase("offload.memory_sync")
                total = phase.get("total_seconds") or 0.0
                maximum = phase.get("max_seconds") or 0.0
            except Exception:  # noqa: BLE001 - 读不到就如实为 0
                total, maximum = 0.0, 0.0
            self._offload_memory_sync_seconds = float(total)
            self._offload_memory_sync_max_seconds = float(maximum)

    def _offload_growth_budget_allows(self) -> bool:
        """§R 阶段 2（只读判据，只影响"这一窗再开不开一轮"）：后台生长的有界预算。

        调用点恰好是"一个新证据窗口刚刚满"（`_dn_evidence_since_cycle` 到达
        `_dn_growth_period` 时）。窗口 = `_dn_growth_period` 条新证据（**今天的
        同一个数，未改**）。每个窗口最多 `LIVE_OFFLOAD_GROWTH_ROUNDS_PER_WINDOW`
        轮、最多 `LIVE_OFFLOAD_GROWTH_SECONDS_PER_WINDOW` 秒（秒数直接读既有
        `growth.cycle` 分相累加器的总量，不新增计时）。超出的请求**延后**（如实
        计数进 `growth_deferred_requests`），证据本身不丢：生长下一轮看到的窗口
        仍带着这些证据（`_dn_evidence_log` 上限 64、耐久池同一条都不少）。
        **未声明时恒 True**（`trigger` 逐位不变）。
        """
        if self._live_offload is None:
            return True
        total_seconds = self._offload_growth_seconds_total()
        with self._offload_state_lock:
            # 先结算**上一个**窗口的实测占用（轮数与秒数的峰值，供预算核对）。
            self._offload_growth_window_max_rounds = max(
                self._offload_growth_window_max_rounds,
                self._offload_growth_window_rounds)
            self._offload_growth_window_max_seconds = max(
                self._offload_growth_window_max_seconds,
                self._offload_growth_window_seconds)
            self._offload_growth_windows += 1
            self._offload_growth_window_rounds = 0
            self._offload_growth_window_seconds = 0.0
            self._offload_growth_window_started_seconds = total_seconds
            if (LIVE_OFFLOAD_GROWTH_ROUNDS_PER_WINDOW <= 0
                    or LIVE_OFFLOAD_GROWTH_SECONDS_PER_WINDOW <= 0.0):
                self._offload_growth_deferred += 1
                return False
            self._offload_growth_window_rounds += 1
            self._offload_growth_rounds_total += 1
            return True

    def _offload_growth_seconds_total(self) -> float:
        """后台生长已用墙钟秒（读既有 `growth.cycle` 分相累加器；只读、无新增计时）。"""
        try:
            phase = self._phase_timing.phase("growth.cycle")
        except Exception:  # noqa: BLE001 - 读不到就是 0.0，绝不因此改变判定
            return 0.0
        total = phase.get("total_seconds")
        return 0.0 if total is None else float(total)

    def _offload_growth_seconds_used(self) -> float:
        """本窗口已用生长秒数（窗口开始时的总量与现在之差）。"""
        return max(0.0, self._offload_growth_seconds_total()
                   - self._offload_growth_window_started_seconds)

    def live_learning_offload_summary(self) -> dict[str, Any] | None:
        """§R 阶段 2 的只读账目（没有声明时返回 `None` ⇒ 摘要里连这个键都没有）。"""
        if self._live_offload is None:
            return None
        with self._offload_state_lock:
            builds = self._offload_builds
            record = {
                **self._live_offload,
                "window_evidence": self._dn_growth_period,
                "loop_settled_transitions": self._offload_loop_settled,
                "deferred_builds": builds,
                "deferred_build_seconds_total": self._offload_build_seconds,
                "deferred_build_seconds_max": self._offload_build_max_seconds,
                "deferred_coalesced": self._offload_coalesced,
                "deferred_failures": self._offload_failures,
                "deferred_last_failure": self._offload_last_failure,
                "deferred_builds_bound": (
                    self._offload_loop_settled // LIVE_DEFERRED_CHECKPOINT_INTERVAL
                    + 1),
                "deferred_builds_within_bound": (
                    builds <= self._offload_loop_settled
                    // LIVE_DEFERRED_CHECKPOINT_INTERVAL + 1),
                "growth_windows": self._offload_growth_windows,
                "growth_rounds_total": self._offload_growth_rounds_total,
                "growth_deferred_requests": self._offload_growth_deferred,
                "growth_window_rounds_now": self._offload_growth_window_rounds,
                "growth_window_max_rounds": max(
                    self._offload_growth_window_max_rounds,
                    self._offload_growth_window_rounds),
                "growth_window_max_seconds": max(
                    self._offload_growth_window_max_seconds,
                    self._offload_growth_seconds_used()),
                "growth_rounds_within_budget": (
                    self._offload_growth_window_max_rounds
                    <= LIVE_OFFLOAD_GROWTH_ROUNDS_PER_WINDOW),
                "growth_seconds_within_budget": (
                    self._offload_growth_window_max_seconds
                    <= LIVE_OFFLOAD_GROWTH_SECONDS_PER_WINDOW),
                "loop_checkpoint_builds": 0,
                "loop_checkpoint_drain_seconds": 0.0,
                "loop_graph_lock_wait_seconds": 0.0,
                "memory_sync_interval_transitions": (
                    self._live_offload.get("memory_sync_interval_transitions")
                    or LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL),
                "memory_syncs": self._offload_memory_syncs,
                "memory_sync_skipped": self._offload_memory_sync_skipped,
                "memory_sync_seconds_total": self._offload_memory_sync_seconds,
                "memory_sync_seconds_max": self._offload_memory_sync_max_seconds,
                "memory_decision_input_staleness_transitions_upper_bound": (
                    self._live_offload.get("memory_sync_interval_transitions")
                    or LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL),
                "durability": (
                    "the append-only ledger, episode, event and neural-archive "
                    "records stay durable per transition; the derived subject "
                    "checkpoint is now built and written on the bounded background "
                    "deferral (and force-written at the terminal boundary)"),
            }
        return record

    def subject_checkpoint_summary(self) -> dict[str, Any]:
        """检查点的实际代价、推导出的间隔与节流量（如实、可审计）。"""
        return {
            "base_interval_transitions": self._checkpoint_transition_interval,
            "effective_interval_transitions": self._effective_checkpoint_interval(),
            "cost_budget_fraction": self._checkpoint_cost_budget,
            "max_interval_transitions": self._checkpoint_max_interval,
            "writes": self._checkpoint_writes,
            "skipped_against_base_cadence": self._checkpoint_skipped,
            "measured_save_seconds_ema": self._checkpoint_save_seconds,
            "measured_transition_seconds_ema": self._transition_span_seconds,
            # §C：live 路径的节奏声明与它自己的计数（修复前没有这两个字段）。
            "live_cadence_declaration": self.live_checkpoint_cadence_declaration(),
            "live_settled_transitions": self._live_settled_transitions,
            "live_last_checkpoint_transition": self._live_checkpoint_transition,
            "durability": (
                "the append-only ledger, episode, event and neural-archive records "
                "remain durable per transition; this checkpoint is derived state and "
                "is force-written at terminal/shutdown boundaries"),
            "metadata_reads": self._subject_metadata_reads,
            # T26：后台写线程的可审计账目。`coalesced` = 尚未落盘就被更新状态
            # 替换掉的中间快照数（最新状态总是会落盘）；`pending_at_stop` =
            # 收尾时仍需写完的请求数；`force_waits` = 终局/关闭边界上等待落盘
            # 的次数与总时长。没有一次写入被静默丢弃。
            "async_writes": self._checkpoint_async_writes,
            "sync_writes": self._checkpoint_sync_writes,
            "coalesced_requests": self._checkpoint_coalesced,
            "pending_at_stop": self._checkpoint_pending_at_stop,
            "in_progress": self._checkpoint_in_progress,
            "force_waits": self._checkpoint_force_waits,
            "force_wait_seconds": self._checkpoint_force_wait_seconds,
            "worker_error": (None if self._checkpoint_error is None
                             else f"{type(self._checkpoint_error).__name__}: "
                                  f"{self._checkpoint_error}"),
            # T39：写入**耗尽**（不是重试后成功的瞬时冲突）的次数与最后一次现场。
            # 耐久诊断事件（source=production_checkpoint_failure）载有目标路径、
            # 原始异常与每次尝试的耗时；这里是同一事实的运行期视图。
            "write_failures": self._checkpoint_write_failures,
            "last_write_failure": self._last_checkpoint_write_failure,
            # T27：分片索引的命中/回退/写失败（派生索引，失败必须可审计）。
            "checkpoint_index": self._subject_store.index_report(),
            # T28：治理记忆 receipt 归档的声明（路径/条目数/链头/工作集），
            # 使检查点能回答"我的治理证据归档在哪、链头是什么"。
            "governed_memory_archive": (
                None if self.governed_memory is None
                else self.governed_memory.receipt_archive_declaration()),
        }

    def _save_subject_state(self, *, verified: bool = False, save_best: bool = True,
                            force: bool = False) -> None:
        """Persist production evidence beside the shared subject core.

        Metadata is merged from the active checkpoint so sibling metadata written
        by an earlier authority (for example the legacy desktop path on a data
        root that predates production) is not erased by an environment run.
        ``save_best_verified`` remains monotonic and therefore cannot regress
        a previously validated subject generation.

        T26：序列化 + 落盘交给 `xiaomeng-subject-checkpoint` 工作线程（见
        `_checkpoint_worker_loop`）。主线程只做便宜的部分：代数递增、元数据
        合并、请求入队。`force=True` 时等待该请求真正落盘（终局/关闭边界），
        并把等待时长如实计数。
        """
        if verified:
            # A verified production episode is a new subject generation even
            # when the shared AdaptiveCore has no topology mutation yet.  The
            # generation lets the monotonic best checkpoint retain the newest
            # learner evidence without replacing a better core revision.
            self._subject_generation += 1
        metadata = self._build_subject_checkpoint_metadata()
        request = {
            "generation": self._subject_generation,
            "metadata": dict(metadata),
            # 最佳代只由有学习权的运行推进：冻结运行绝不改写 rollback 锚点。
            "save_best": bool(verified and save_best and self._learning_gate_open()),
        }
        self._submit_checkpoint(request, force=force)

    def _build_subject_checkpoint_metadata(self) -> dict[str, Any]:
        """Assemble the complete subject checkpoint metadata.

        The continuous live host reuses this exact builder for its scheduler
        checkpoints, so both writers persist the same fields (production
        marker, dimension contract, DN growth control, human assessment,
        governed-memory declaration, shared cognition fragment) and neither can
        erase the other's state.
        """
        _metadata_started = time.perf_counter()
        try:
            return self._build_subject_checkpoint_metadata_inner()
        finally:
            # §C 只读分相计时：检查点"重建"这一段（元数据 + DN 窗口 + 控制态）
            # 的实测耗时。它发生在调用者线程上（调度器周期线程），因此直接进
            # 周期间隔。只读观测，元数据内容逐位不变。
            _note_cycle_phase(self, "checkpoint.metadata_build",
                              time.perf_counter() - _metadata_started)

    def _build_subject_checkpoint_metadata_inner(self) -> dict[str, Any]:
        metadata = self._active_subject_metadata()
        if not metadata:
            metadata = dict(self._subject_metadata)
        estimates = self.learner.estimates()
        metadata["production"] = {
            "environment_id": self.environment_id,
            "environment_version": self.environment_version,
            "session_id": self.config.session_id,
            "transitions": self._transition_count,
            "episodes": sum(item.support for item in estimates),
            "verified_episodes": sum(item.verified_successes for item in estimates),
            "learner_estimates": [
                {
                    "environment_id": item.environment_id,
                    "action_key": item.action_key,
                    "support": item.support,
                    "verified_successes": item.verified_successes,
                    "failures": item.failures,
                    "inconclusive": item.inconclusive,
                }
                for item in estimates
            ],
        }
        metadata["internal_language"] = self._language.to_dict()
        # Shared cognition state rides the same checkpoint as the core: a live
        # host switch cannot drop precision/segmenter/growth.
        metadata.update(self._cognition.checkpoint_fragment())
        # 统一 phase 学习门属于主体状态：每个检查点都记录本次运行是否有权获得
        # 已学状态，使 heldout 检查点可以从它自己的元数据里审计。
        metadata["learning_enabled"] = self._cognition.learning_enabled
        metadata["subject_lifecycle_authority"] = {
            "authority": "production-runtime",
            "writer": "production",
            "legacy_compatibility": False,
        }
        # T33：逐维命名契约标记写进主体检查点，使"这个检查点里的 DN 残差统计是在
        # 哪一条契约下累积的"在重启时可判：契约不同 → 旧口径统计不得当作当前证据
        # （重放重建，或没有重放素材时如实清空，见 `_dn_residual_caliber_report`）。
        metadata["dimension_contract"] = self.dimension_contract_summary()
        # 候选公平性策略也属于**配置契约**：与 `dn_growth_control` 里的同名策略一起
        # 落检查点，使"配置/控制态/检查点"三者可逐条对账；不一致时重启失败闭合。
        metadata["dn_candidate_fairness_policy"] = (
            None if self.config.dn_candidate_fairness_policy is None
            else self.config.dn_candidate_fairness_policy.to_dict())
        # 多坐标联合读出策略同样落检查点：配置/控制态/检查点三者可逐条对账。
        metadata["dn_joint_readout_policy"] = (
            None if self.config.dn_joint_readout_policy is None
            else self.config.dn_joint_readout_policy.to_dict())
        # 联合候选公平调度同样落检查点：配置/控制态/检查点三者可逐条对账。
        metadata["dn_joint_candidate_fairness_policy"] = (
            None if self.config.dn_joint_candidate_fairness_policy is None
            else self.config.dn_joint_candidate_fairness_policy.to_dict())
        # 动作后果验收策略同样落检查点：配置/控制态/检查点三者可逐条对账。
        metadata["dn_action_consequence_policy"] = (
            None if self.config.dn_action_consequence_policy is None
            else self.config.dn_action_consequence_policy.to_dict())
        # Export the DN growth window on **every** checkpoint while growth is
        # active, not only at shutdown.  The window is captured under the one
        # graph lock, so the recorded graph hash and control state describe the
        # same revision; a durable graph that advanced past a recorded control
        # is detected on restore and fails closed (never a legacy reset).  The
        # residual capture->write window is documented in the contract and is
        # not claimed to be atomic.
        if self._booted and self._dn_growth is not None \
                and self._dn_subgraph is not None:
            window = self._dn_window_snapshot()
            if window is not None:
                metadata["dn_growth_control"] = window
        if self._human_learning_assessment is not None:
            # Additive provenance marker: this assessment came from the measured
            # behavior-evidence path (``assess_human_learning``), so it is an
            # evidence-backed record, not a no-evidence snapshot.  No other
            # field changes; a reader (acceptance) can therefore tell the two
            # durable records apart instead of mistaking the snapshot for a
            # verdict.
            metadata["human_learning_assessment"] = {
                **self._human_learning_assessment.to_dict(),
                "assessment_source": "measured_behavior_evidence"}
        else:
            # Recompute the conservative baseline whenever new episodes arrive;
            # retaining an old zero-evidence assessment would make the subject
            # checkpoint disagree with its append-only episode repository.
            metadata["human_learning_assessment"] = {
                **self.learner.human_learning_assessment().to_dict(),
                "assessment_source": "no_evidence_snapshot"}
        # 评估证据 population 诊断（accepted / persisted / 未接纳计数）随检查点
        # 持久化，使"上一次评估覆盖了哪些 episode"重启后仍可审计。它只是计数，
        # 不是学习信用；未接纳的 episode 绝不因此进入 learner 或任何数值。
        population = self._subject_metadata.get("human_learning_evidence_population")
        if isinstance(population, dict):
            metadata["human_learning_evidence_population"] = dict(population)
        # 上次评估所依据的重启边界事实（已验证运行链推导，含拒绝原因码）同样
        # 随检查点保留：运行期自己给出的边界必须可事后对账，而不是只活在内存里。
        restart_boundary_fact = self._subject_metadata.get(
            "human_learning_restart_boundary")
        if isinstance(restart_boundary_fact, dict):
            metadata["human_learning_restart_boundary"] = dict(restart_boundary_fact)
        if self.governed_memory is not None:
            # T28：每次落检查点都刷新治理记忆归档声明（路径/条目数/链头/工作集），
            # 使"归档头 == 检查点声明"在运行期每一步都成立、重启时可逐字校验。
            # 收尾会先关闭归档再落最后一份检查点；关闭后取到的声明是"空"的，
            # 因此**只在取到非空声明时**更新快照，避免把已声明过的归档头抹掉。
            try:
                current = self.governed_memory.receipt_archive_declaration()
            except BaseException:
                current = None
            if isinstance(current, dict) and (
                    current.get("records") or current.get("head_sha256")):
                self._governed_memory_declaration = current
        if self._governed_memory_declaration is not None:
            metadata["governed_memory_retention"] = dict(
                self._governed_memory_declaration)
        self._subject_metadata = dict(metadata)
        self._remember_active_subject_metadata(metadata)
        return dict(metadata)


    # ------------------------------------------------------------ 检查点工作线程

    def _write_subject_checkpoint(self, request: Mapping[str, Any], *,
                                  sync: bool = False) -> None:
        """The one strict checkpoint write, shared by the worker and the stop path.

        `save_active` is authoritative and `save_best_verified` stays monotonic;
        whichever raises leaves the caller to report the failure.  Nothing here
        records a success that did not happen.  The measured write time and the
        write counters are the same ones the worker has always reported;
        ``sync=True`` marks a terminal write performed in the caller thread
        (counted separately from the background worker's writes).
        """
        started = time.perf_counter()
        self._subject_store.save_active(
            self._subject_core,
            generation=int(request["generation"]),
            metadata=request["metadata"],
        )
        if request["save_best"]:
            self._subject_store.save_best_verified(
                self._subject_core,
                generation=int(request["generation"]),
                metadata=request["metadata"],
            )
        elapsed = time.perf_counter() - started
        # §C 只读分相计时：整次写入（active [+ best]）的实测耗时。序列化与落盘
        # 两段由 `SubjectStateStore` 的只读 `phase_observer` 分别记账（见
        # `_observe_phase` 的接线），这里只记总时长与它所在的线程。
        _note_phase(self, "checkpoint.write_total", elapsed)
        self._checkpoint_save_seconds = (
            elapsed if self._checkpoint_save_seconds <= 0.0
            else 0.5 * self._checkpoint_save_seconds + 0.5 * elapsed)
        if sync:
            self._checkpoint_sync_writes += 1
        else:
            self._checkpoint_async_writes += 1
        self._checkpoint_writes += 1

    def _record_checkpoint_write_failure(self, exc: BaseException) -> None:
        """Durable, best-effort diagnosis of one **exhausted** checkpoint write.

        Reuses the existing canonical event stream (no new report file or
        directory) and the store's existing replace account: the record carries
        the replaced target path, the original exception, the attempt count, each
        attempt's duration and the total backoff waited.  Writing the diagnosis
        must never mask the real failure, so a failure here is swallowed -- the
        counters (`_checkpoint_write_failures`, `_last_checkpoint_write_failure`)
        and the store's `atomic_replace_report()` still carry the fact.
        """
        self._checkpoint_write_failures += 1
        self._last_checkpoint_write_failure = f"{type(exc).__name__}: {exc}"
        try:
            report = self._subject_store.atomic_replace_report()
        except BaseException:  # noqa: BLE001 - diagnosis is not allowed to mask
            report = {}
        try:
            sidecar = self._subject_store.sidecar_replace_report()
        except BaseException:  # noqa: BLE001
            sidecar = {}
        attempt_seconds = list(report.get("last_attempt_seconds") or ())
        payload = {
            # 复用既有替换 schema（不是新的报告文件/目录/文档类型）。
            "schema": SUBJECT_REPLACE_SCHEMA,
            "source": "subject-state-atomic-replace",
            "target_path": report.get("last_path"),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "winerror": getattr(exc, "winerror", None),
            },
            "original_error": report.get("first_error"),
            "last_error": report.get("last_error"),
            "attempts": len(attempt_seconds),
            "attempts_total": report.get("attempts"),
            "retries": report.get("retries"),
            "failures_total": report.get("failures"),
            "max_attempts": report.get("max_attempts"),
            "attempt_seconds": attempt_seconds,
            "waited_seconds": report.get("waited_seconds"),
            "replace": dict(report),
            "sidecar_replace": dict(sidecar),
            "scope": (
                "diagnosis only: the bounded replace retries were exhausted, the "
                "checkpoint was NOT treated as written and the previous "
                "authoritative bytes are unchanged; the checkpoint worker stops "
                "fail-closed and every later submit reports this failure until the "
                "terminal (stop-boundary) save re-attempts it in the caller thread"),
        }
        try:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_checkpoint_failure",
                payload=payload,
            )
        except BaseException:  # noqa: BLE001 - never mask the checkpoint failure
            pass

    def _submit_checkpoint(self, request: Mapping[str, Any], *, force: bool = False) -> None:
        """Queue one derived checkpoint; coalesce (and count) instead of blocking.

        ``force`` marks a terminal (stop-boundary) checkpoint.  T39: when the
        worker is already dead with a sticky error, a forced submit no longer
        depends on that dead thread -- it performs the same strict write
        **synchronously in the calling thread**, so a stop path can still
        converge (and still fails closed if the write fails again).  Non-forced
        submits keep the sticky refusal unchanged: the live loop must never
        claim a checkpoint that was not written.
        """
        inline = False
        with self._checkpoint_state_lock:
            error = self._checkpoint_error
            if error is not None:
                if not force:
                    raise RuntimeError("subject checkpoint worker failed") from error
                # The sticky error is already counted; forget it so the terminal
                # attempt below is a real write rather than a shortcut.
                self._checkpoint_error = None
                self._checkpoint_request = None
                self._checkpoint_pending = False
                inline = True
            else:
                if self._checkpoint_request is not None:
                    # 上一份请求还没写：用更新的状态替换它。被替换掉的快照数
                    # 如实计数（`coalesced`），绝不静默。
                    self._checkpoint_coalesced += 1
                self._checkpoint_request = dict(request)
                self._checkpoint_pending = True
                worker = self._checkpoint_thread
                if worker is None or not worker.is_alive():
                    self._checkpoint_stop.clear()
                    self._checkpoint_wakeup.clear()
                    worker = Thread(target=self._checkpoint_worker_loop,
                                    name="xiaomeng-subject-checkpoint", daemon=True)
                    self._checkpoint_thread = worker
                    worker.start()
                self._checkpoint_wakeup.set()
        if inline:
            try:
                self._write_subject_checkpoint(dict(request), sync=True)
            except BaseException as exc:
                self._record_checkpoint_write_failure(exc)
                with self._checkpoint_state_lock:
                    self._checkpoint_error = exc
                raise
            return
        if force:
            started = time.perf_counter()
            worker.join(timeout=180.0)
            waited = time.perf_counter() - started
            self._checkpoint_force_waits += 1
            self._checkpoint_force_wait_seconds += waited
            # §C 只读分相计时：终局/关闭边界上"等落盘完成"的实等时长。
            _note_phase(self, "checkpoint.force_wait", waited)
            if worker.is_alive():
                raise RuntimeError("subject checkpoint worker did not finish")
            with self._checkpoint_state_lock:
                if self._checkpoint_error is not None:
                    raise RuntimeError("subject checkpoint worker failed") from self._checkpoint_error

    def _checkpoint_worker_loop(self) -> None:
        """Write queued subject checkpoints off the main loop, draining requests.

        **必须在队列为空时确定性地退出**（在锁内置 `_checkpoint_thread=None`）：
        否则 `_submit_checkpoint(force=True)` 的 `join` 会等一个"已经写完但还挂在
        `Event.wait()` 上"的线程，直到超时——T26 第一版就是这样在 400 步收尾时
        报出 `subject checkpoint worker did not finish`。退出判定与入队都在同一
        把锁内，因此"线程退出"与"新请求入队"不可能互相错过。
        """
        while True:
            self._checkpoint_wakeup.wait()
            with self._checkpoint_state_lock:
                self._checkpoint_wakeup.clear()
                if self._checkpoint_stop.is_set():
                    self._checkpoint_thread = None
                    return
                request = self._checkpoint_request
                self._checkpoint_request = None
                self._checkpoint_pending = False
                if request is None:
                    self._checkpoint_thread = None
                    return
                self._checkpoint_in_progress = True
            try:
                self._write_subject_checkpoint(request)
            except BaseException as exc:  # 失败闭合：绝不当成"写过了"
                # The durable diagnosis is written **before** the sticky error is
                # published, so any observer that can see `worker_error` can also
                # find the durable record (the event payload's `attempts` etc.).
                self._record_checkpoint_write_failure(exc)
                with self._checkpoint_state_lock:
                    self._checkpoint_error = exc
                    self._checkpoint_in_progress = False
                    self._checkpoint_thread = None
                return
            with self._checkpoint_state_lock:
                self._checkpoint_in_progress = False
                if self._checkpoint_request is None:
                    # 队列已空：退出，让下一次提交重新起线程（避免 join 挂死）。
                    self._checkpoint_thread = None
                    return

    def _stop_checkpoint_worker(self) -> None:
        """Drain the queued checkpoint, then stop the worker (fail closed)."""
        with self._checkpoint_state_lock:
            pending = self._checkpoint_pending or self._checkpoint_request is not None
            if pending:
                self._checkpoint_pending_at_stop += 1
        worker = self._checkpoint_thread
        if worker is not None and worker is not current_thread():
            worker.join(timeout=180.0)
            if worker.is_alive():
                self._checkpoint_stop.set()
                self._checkpoint_wakeup.set()
                raise RuntimeError("subject checkpoint worker did not stop")
        self._checkpoint_stop.set()
        self._checkpoint_wakeup.set()
        with self._checkpoint_state_lock:
            if self._checkpoint_error is not None:
                error = self._checkpoint_error
                self._checkpoint_error = None
                raise RuntimeError("subject checkpoint worker failed") from error

    @classmethod
    def create(
        cls,
        *,
        data_root: Path,
        seed: int = 0,
        window_title: str = "",
        policy: PolicyHook | None = None,
        recovery_hook: RecoveryHook | None = None,
        shadow: bool = False,
        headless: bool = False,
        session_id: str = "production",
        generation: str = "bootstrap",
        window: ProductionWindow | None = None,
        action_gate: ActionGate | None = None,
        policy_path: Path | None = None,
        audio_sources: tuple[str, ...] = (),
        audio_device_ids: tuple[str | None, ...] = (),
        audio_block_duration_s: float = 0.1,
        effect_wait_seconds: float | None = None,
        effect_poll_seconds: float = 0.005,
        effect_changed_fraction: float = 0.001,
        error_feedback_enabled: bool = True,
        learning_enabled: bool | None = None,
        environment_id: str | None = None,
        environment_config: Any = None,
        dn_output_readout: str = READOUT_CLAMPED_BASIS,
        dn_action_encoding: str = ACTION_ENCODING_CONTENT_HASH,
        dn_candidate_fairness_policy: CandidateFairnessPolicy | None = None,
        dn_joint_readout_policy: JointReadoutPolicy | None = None,
        dn_joint_candidate_fairness_policy: JointCandidateFairnessPolicy | None = None,
        dn_action_consequence_policy: ActionConsequencePolicy | None = None,
        dn_action_coupled_priority_policy: ActionCoupledPriorityPolicy | None = None,
        dn_projection_readout_policy: ProjectionReadoutPolicy | None = None,
        dn_gated_readout_policy: GatedReadoutPolicy | None = None,
        # §V2：把"候选集合限为决策帧上非退化的列"叠到上面那条门控声明上（默认关）。
        # 它是同一条声明的**布尔叠加**（不是第二个策略对象）：缺省时门控策略逐位不变。
        dn_gated_readout_decision_frame_columns: bool = False,
        # §Y：把"一轮提议用多少条 support"作为**声明**叠到同一条门控策略上
        # （默认 None = 未声明 = 模块声明的 `MAX_SUPPORT_ITEMS`，逐位不变）。
        # 与 §V2 同一手法：不是第二个策略对象、不改任何常量；声明随策略进控制态
        # 并逐字对账，重启时冲突失败闭合。
        dn_gated_readout_support_items: int | None = None,
        # §AC：把 §U 已交付的两个声明开关接上生产入口 —— T1（方向求解的尺度口径，
        # `normalized_direction_solve`）与 T2（首个满足既有守卫的坐标前缀，
        # `guard_prefix_search`）。与 §V2 同一手法：**同一条门控策略上的布尔叠加**
        # （不是第二个策略对象），默认 False = 未声明 ⇒ 门控策略逐位不变；声明随策略
        # 进控制态并逐字对账，重启时冲突失败闭合。实现早已在 growth.py（§U 交付），
        # 这里只接线：不改任何门/判据/权重/预算，也不改任何默认值。
        dn_gated_readout_normalized_direction_solve: bool = False,
        dn_gated_readout_guard_prefix_search: bool = False,
        dn_gated_attempt_priority_policy: (
            GatedAttemptPriorityPolicy | None) = None,
        dn_projection_preview_priority_policy: (
            ProjectionPreviewPriorityPolicy | None) = None,
        dn_acceptance_effect_policy: AcceptanceEffectPolicy | None = None,
        dn_verdict_supervision_policy: VerdictSupervisionPolicy | None = None,
        dn_supervised_dimension_coverage_policy: (
            SupervisedDimensionCoveragePolicy | None) = None,
        # §V：任务目标（答案/判定）的**输入帧对齐**（默认 None = 关闭，逐位不变）。
        dn_task_frame_binding_policy: TaskFrameBindingPolicy | None = None,
        # §AD：时间线存储（默认 None = 关闭，判定口径与回读逐位不变）。
        dn_timeline_policy: TimelinePolicy | None = None,
        # §AE：对象身份 + 范围声明（默认 None = 关闭，令牌与逐轮落账都不出现）。
        dn_object_identity_policy: ObjectIdentityPolicy | None = None,
        # §AF：资格痕迹（默认 None = 关闭，一个 tag 都不算、一个候选都不改）。
        dn_eligibility_tag_policy: EligibilityTagPolicy | None = None,
        # §AG：教学通道（默认 None = 关闭，一个 gate 都不算、一个候选都不改）。
        dn_teaching_modulator_policy: TeachingModulatorPolicy | None = None,
        # §AI：信用目标（默认 None = 关闭，目标口径与维序逐位不变）。
        dn_credit_target_policy: CreditTargetPolicy | None = None,
        dn_preview_clone_policy: str | None = None,
        dn_growth_lock_scope: str = DEFAULT_GROWTH_LOCK_SCOPE,
        drive_verified_binding: bool = False,
        # §AK：把那条绑定提到**对象身份级**、绑的是**产出**（默认 None = 关闭；
        # 取值 = 已声明的观察维名，那条维上是"她最近一次耐久产出的声明符号身份"）。
        drive_object_production_binding: str | None = None,
        drive_internal_value: str | None = None,
        # §AO：逐候选耐久遥测（默认 False = 关闭；事件与池条目逐字节不变）。
        drive_candidate_telemetry: bool = False,
        action_grant: ExplicitActionGrant | None = None,
        drive_exploration_mechanism: str | None = None,
        drive_exploration_interval: int | None = None,
        **adapter_options: Any,
    ) -> "ProductionRuntime":
        """构造生产运行时。

        `environment_id` 省略时由登记表决定（恰好一个适配器才允许）；
        `environment_config` 与 `**adapter_options` 是**适配器自己的**配置与
        关键字选项，主体核心原样转交、从不读取。未知选项由适配器签名拒绝。
        """
        if environment_config is not None and "environment_config" in adapter_options:
            raise TypeError("environment_config was passed twice")
        if type(dn_gated_readout_decision_frame_columns) is not bool:
            raise TypeError(
                "dn_gated_readout_decision_frame_columns must be bool")
        if dn_gated_readout_decision_frame_columns:
            # §V2：这条开关只对门控族的列选择有意义 ⇒ 没有门控声明时它是空转的，
            # 失败闭合，绝不静默丢掉一份声明。
            if dn_gated_readout_policy is None:
                raise ValueError(
                    "dn_gated_readout_decision_frame_columns requires "
                    "dn_gated_readout_policy: without the gated candidate family the "
                    "declared column restriction would restrict nothing")
            if not dn_gated_readout_policy.decision_frame_columns_only:
                from dataclasses import replace as _dc_replace

                dn_gated_readout_policy = _dc_replace(
                    dn_gated_readout_policy, decision_frame_columns_only=True)
        if dn_gated_readout_support_items is not None:
            # §Y：声明的支撑行数只对门控族的声明有意义（它是**同一条策略**的字段）
            # ⇒ 没有门控声明时它是空转的，失败闭合，绝不静默丢掉一份声明。
            if dn_gated_readout_policy is None:
                raise ValueError(
                    "dn_gated_readout_support_items requires "
                    "dn_gated_readout_policy: the declared support bound is a field "
                    "of that policy, and a silently inert declaration is refused")
            if type(dn_gated_readout_support_items) is not int:
                raise TypeError(
                    "dn_gated_readout_support_items must be an int or None")
            declared = dn_gated_readout_policy.max_support_items
            if declared is None:
                from dataclasses import replace as _dc_replace  # noqa: F811

                dn_gated_readout_policy = _dc_replace(
                    dn_gated_readout_policy,
                    max_support_items=dn_gated_readout_support_items)
            elif declared != dn_gated_readout_support_items:
                # 策略自己已经声明了一个**不同的**上界 ⇒ 冲突失败闭合（绝不静默
                # 用其中一个顶替另一个：两个都写进耐久契约的数必须一致）。
                raise ValueError(
                    "dn_gated_readout_support_items conflicts with the gated policy's "
                    f"own declaration ({declared} != "
                    f"{dn_gated_readout_support_items})")
        # §AC：§U 已交付的两个声明开关（T1 尺度口径 / T2 守卫前缀搜索）——同一条
        # 门控策略上的布尔叠加。默认 False = 未声明 ⇒ 策略逐位不变；打开时必须先有
        # 门控族（否则这条声明是空转的 ⇒ 失败闭合，绝不静默丢掉一份声明）。
        for flag_name, flag_value, field_name in (
                ("dn_gated_readout_normalized_direction_solve",
                 dn_gated_readout_normalized_direction_solve,
                 "normalized_direction_solve"),
                ("dn_gated_readout_guard_prefix_search",
                 dn_gated_readout_guard_prefix_search,
                 "guard_prefix_search"),
        ):
            if type(flag_value) is not bool:
                raise TypeError(f"{flag_name} must be bool")
            if not flag_value:
                continue
            if dn_gated_readout_policy is None:
                raise ValueError(
                    f"{flag_name} requires dn_gated_readout_policy: the declared "
                    "switch is a field of that policy, and a silently inert "
                    "declaration is refused")
            if not getattr(dn_gated_readout_policy, field_name):
                from dataclasses import replace as _dc_replace  # noqa: F811

                dn_gated_readout_policy = _dc_replace(
                    dn_gated_readout_policy, **{field_name: True})
        # 显式传入的 phase 学习门必须是严格 bool（None = 未显式配置，用账户
        # 配置的默认 True）；先于 ProductionConfig 构造拒绝，避免强转。
        if learning_enabled is not None and type(learning_enabled) is not bool:
            raise TypeError("learning_enabled must be bool")
        config = ProductionConfig(
            data_root=Path(data_root),
            seed=seed,
            session_id=session_id,
            generation=generation,
            environment_id=environment_id,
            environment_config=environment_config,
            adapter_options=dict(adapter_options),
            headless=headless,
            window_title=window_title,
            shadow=shadow,
            policy_path=policy_path,
            learning_enabled=True if learning_enabled is None else learning_enabled,
            audio_sources=tuple(audio_sources),
            audio_device_ids=tuple(audio_device_ids),
            audio_block_duration_s=audio_block_duration_s,
            dn_output_readout=dn_output_readout,
            dn_action_encoding=dn_action_encoding,
            dn_candidate_fairness_policy=dn_candidate_fairness_policy,
            dn_joint_readout_policy=dn_joint_readout_policy,
            dn_joint_candidate_fairness_policy=dn_joint_candidate_fairness_policy,
            dn_action_consequence_policy=dn_action_consequence_policy,
            dn_action_coupled_priority_policy=dn_action_coupled_priority_policy,
            dn_projection_readout_policy=dn_projection_readout_policy,
            dn_gated_readout_policy=dn_gated_readout_policy,
            dn_projection_preview_priority_policy=(
                dn_projection_preview_priority_policy),
            dn_gated_attempt_priority_policy=dn_gated_attempt_priority_policy,
            dn_acceptance_effect_policy=dn_acceptance_effect_policy,
            dn_verdict_supervision_policy=dn_verdict_supervision_policy,
            dn_supervised_dimension_coverage_policy=(
                dn_supervised_dimension_coverage_policy),
            dn_task_frame_binding_policy=dn_task_frame_binding_policy,
            dn_timeline_policy=dn_timeline_policy,
            dn_object_identity_policy=dn_object_identity_policy,
            dn_eligibility_tag_policy=dn_eligibility_tag_policy,
            dn_teaching_modulator_policy=dn_teaching_modulator_policy,
            dn_credit_target_policy=dn_credit_target_policy,
            dn_preview_clone_policy=dn_preview_clone_policy,
            dn_growth_lock_scope=dn_growth_lock_scope,
            drive_verified_binding=bool(drive_verified_binding),
            drive_object_production_binding=drive_object_production_binding,
            drive_internal_value=drive_internal_value,
            drive_candidate_telemetry=bool(drive_candidate_telemetry),
            action_grant=action_grant,
        )
        if window is None and headless:
            # 身体由适配器工厂构造；主体核心不知道它是哪一个环境。
            window = cls._build_body_for(config)
        return cls(
            config,
            policy=policy,
            recovery_hook=recovery_hook,
            window=window,
            action_gate=action_gate,
            effect_wait_seconds=effect_wait_seconds,
            effect_poll_seconds=effect_poll_seconds,
            effect_changed_fraction=effect_changed_fraction,
            error_feedback_enabled=error_feedback_enabled,
            learning_enabled=True if learning_enabled is None else learning_enabled,
            drive_exploration_mechanism=drive_exploration_mechanism,
            drive_exploration_interval=drive_exploration_interval,
        )

    @staticmethod
    def _declared_target_binding(config: "ProductionConfig") -> str | None:
        """The non-title identity the operator bound, or ``None`` for title-only.

        A declared process/process_id/hwnd/region/display is an exact identity;
        the window caption then carries no matching role at all.  Returning the
        binding's name (not a boolean) keeps the caller's intent visible in the
        failure path when a target cannot be resolved.
        """
        options = dict(config.adapter_options)
        for name in ("hwnd", "process_id", "process", "region", "display_id"):
            value = options.get(name)
            if value not in (None, "", (), []):
                return name
        return None

    @staticmethod
    def _build_body_for(config: ProductionConfig) -> ProductionWindow:
        """按描述符解析出的适配器工厂构造身体，并做结构校验（失败闭合）。"""
        registration = resolve_environment(config.environment_id)
        # An exact identity (process/pid/hwnd/region/display) is the whole
        # binding: the body treats a non-empty ``window_title`` as a required
        # caption match, so forwarding the display label would make the run
        # unable to find its own target (measured on a real window).  The label
        # stays on ``config.window_title`` for reporting only.
        body_title = ("" if ProductionRuntime._declared_target_binding(config)
                      else config.window_title)
        options: dict[str, Any] = {
            "data_root": Path(config.data_root),
            "seed": int(config.seed),
            "window_title": body_title,
            "headless": bool(config.headless),
            "environment_config": config.environment_config,
            "observer_hz": float(config.observer_hz),
            "observer_buffer_size": int(config.observer_buffer_size),
            **dict(config.adapter_options),
        }
        body = registration.build_body(**options)
        descriptor = registration.descriptor_for(**options)
        validate_environment_body(body, descriptor)
        return body

    @property
    def checkpoint_path(self) -> Path:
        return self.config.data_root / "ledger" / self.descriptor.ledger_namespace / "checkpoint.json"

    @property
    def wal_path(self) -> Path:
        return self.config.data_root / "ledger" / self.descriptor.ledger_namespace / "ledger.wal"

    @property
    def trust_anchor_path(self) -> Path:
        return (self.config.data_root / "ledger" / self.descriptor.ledger_namespace
                / "ledger.trust-anchor")

    @property
    def learner_snapshot_path(self) -> Path:
        return self.config.data_root / "learner" / "transitions.json"

    @property
    def observer(self) -> PersistentVisualOrgan:
        self._require_booted()
        return self.visual_organ

    @property
    def action_lifecycle(self) -> ActionLifecycleManagerView:
        self._require_booted()
        assert self.window is not None
        return self.window.action_lifecycle

    @property
    def current_prediction(self) -> PredictionIdentity | None:
        return self._pending

    @property
    def booted(self) -> bool:
        return self._booted and not self._shutdown

    def attach_window(self, window: ProductionWindow) -> None:
        """Attach an already-created dedicated body before boot."""
        if self._booted:
            raise RuntimeError("cannot attach a window after boot")
        if not isinstance(getattr(window, "title", None), str) or not window.title.strip():
            raise ValueError("attached body title cannot be empty")
        validate_environment_body(window, self.descriptor)
        self.window = window

    def boot(self) -> "ProductionRuntime":
        """Open or recover durable state, invoke recovery, and launch/attach."""
        if self._shutdown:
            raise RuntimeError("production runtime has been shut down")
        if self._booted:
            return self
        self.runtime_config.create_layout()
        # Shared cognition recovery must run on the production boot path too.
        # The legacy coordinator restores its event segmenter (and, only when
        # the configuration explicitly enables it, schema growth) right after
        # the topology binding exists; production otherwise fed every real
        # observation into a segmenter that was never initialised, so the
        # narrative-layer state was silently absent from every checkpoint.
        # This is fail-closed: a durable segmenter payload that does not parse
        # raises SubjectCognitionRecoveryError and aborts the boot before any
        # write.  schema_growth_enabled stays the configuration boundary
        # (default False) -- nothing is enabled unconditionally here.
        self._cognition.restore_schema()
        # 本 run 的账本账户 = **本环境描述符声明的命名空间**。一个主体根上可以
        # 有多个环境账户（既有设计：每个环境自己的 P1 账本是它的生命周期权威，
        # 账本不合并、不互相写）：本账户不存在时由这次 boot 创建（declared
        # genesis），已存在时按它自己的事实全量核对。传 `declared_environment_id`
        # 让账户自报身份与环境不一致时**带名字地**失败闭合——绝不借用/顶替别的
        # 环境账户，也绝不静默退化。歧义（没点名又有多本账）依旧是错误。
        recovery_report = RecoveryCoordinator(self.config.data_root).inspect(
            namespace=self.descriptor.ledger_namespace,
            declared_environment_id=self.environment_id,
            allow_uncreated_account=True)
        if recovery_report.status == "BLOCKED":
            raise RuntimeError("production recovery blocked: " + "; ".join(recovery_report.errors))
        # 本根上属于同一主体的环境账本清单（本次运行声明 + 既有记录）。它在任何
        # 写入**之前**取好：主体边界链被篡改/属于另一个主体时在这里就失败闭合，
        # 且 boot 事件与运行摘要读的是同一份快照，绝不事后补记。
        self._ledger_account_inventory = self._build_ledger_account_inventory(
            declared_account_present=recovery_report.account_present)
        self.events.verify_all()
        # -- run lifecycle fact: verify the existing boundary chain and record
        # the real start before any body, input or observation path starts.  A
        # tampered or forked boundary chain fails the boot closed here instead
        # of after the organs are live.  An unterminated predecessor is closed
        # by an explicit interrupted declaration: the recovery inspection above
        # already ran and a BLOCKED report raised before this point.  This is
        # this boot's recovery-check fact, NOT proof that another writer has
        # died: production holds no exclusive data-root lock, so the declared
        # interruption is not a multi-process safety guarantee.
        records = self.events.verify_run_lifecycle()
        # The boot's own verification is the authoritative chain view for the
        # admission resolver: historical run ids are bound to the session and
        # environment their verified start boundary declares.
        self._admission_run_bindings = {
            record.run_id: (record.start_event.session_id,
                            record.start_event.environment_id)
            for record in records
        }
        self._admission_chain_verified = True
        self._run_previous_interrupted = bool(
            records and records[-1].state == "unterminated")
        self._run_id = f"run-{uuid.uuid4().hex}"
        self._run_start_event = self.events.append_run_start(
            run_id=self._run_id,
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source=EventStore.RUN_START_SOURCE,
            previous_interrupted=self._run_previous_interrupted,
        )
        # This run is part of the *same* verified chain: its start fact was just
        # written through the store's lifecycle lock with exactly this binding,
        # so current-run episodes are validated against it like any other run
        # (no current-run bypass in the resolver).
        self._admission_run_bindings[self._run_id] = (
            self.config.session_id, self.environment_id)
        ledger_root = self.checkpoint_path.parent
        ledger_root.mkdir(parents=True, exist_ok=True)
        recovered: tuple[str, ...] = ()
        try:
            if self.checkpoint_path.exists():
                # Read only the checkpoint's pre-load entry claims to identify
                # predictions that this boot must recover.  Looking at every
                # retained recovery event would invoke the hook repeatedly on
                # later clean boots.
                checkpoint_payload = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                recovered = tuple(
                    str(entry["prediction_id"])
                    for entry in checkpoint_payload.get("entries", ())
                    if entry.get("lifecycle_state") == "PENDING"
                )
                self.ledger = PredictionLifecycleLedger.load_checkpoint(
                    self.checkpoint_path,
                    durable_wal_path=self.wal_path,
                    durable_wal_lock_path=ledger_root / "ledger.lock",
                    durable_trust_anchor_path=self.trust_anchor_path,
                )
            else:
                self.ledger = PredictionLifecycleLedger(
                    state_dim=1,
                    n_actions=len(self._core_bridge.action_domain),
                    journal_limit=self.config.journal_limit,
                    generation_id=self.config.generation,
                    environment_id=self.environment_id,
                    ledger_id=f"xiaomeng:{self.environment_id}:{self.config.data_root.resolve()}",
                    durable_wal_path=self.wal_path,
                    durable_wal_lock_path=ledger_root / "ledger.lock",
                    durable_trust_anchor_path=self.trust_anchor_path,
                )
                self.ledger.save_checkpoint(self.checkpoint_path)
            # 账户归属核对（不得借用/顶替别的环境账户）：载入的账本自报身份必须
            # 就是本 run 的环境；不一致即失败闭合，绝不静默采用别的环境的账本。
            if self.ledger.environment_id != self.environment_id:
                raise RuntimeError(
                    "production ledger account belongs to a different environment: "
                    f"account {self.descriptor.ledger_namespace!r} declares "
                    f"{self.ledger.environment_id!r}, this run is "
                    f"{self.environment_id!r}; refusing to borrow or substitute "
                    "another environment's ledger account")
            governance_path = self._governance_journal_path()
            governance_path.parent.mkdir(parents=True, exist_ok=True)
            # 治理记忆的 receipt 归档（T28）：路径**永远跟随本次运行的数据根**
            # （<data_root>/memory_archive/…），不写家目录/临时目录；工作集保持
            # 有界，最旧 receipt 先 fsync 进归档再离开内存。归档不可用 →
            # 拒绝启动（失败闭合），绝不静默退化成"无归档继续跑"。
            governance_archive = self._governance_archive_path()
            governance_archive.parent.mkdir(parents=True, exist_ok=True)
            if governance_path.exists():
                # 重启时先用**检查点声明的归档头**校验既有链：声明了 N 条就必须
                # 至少读到 N 条且链头逐字相同，否则拒绝启动（失败闭合）。
                declared = self._subject_store.read_governed_memory_declaration()
                self.governed_memory = GovernedMemoryStore.open_durable(
                    governance_path, self.ledger, archive_path=governance_archive,
                    expect_archive_records=declared.get("records"),
                    expect_archive_head_sha256=declared.get("head_sha256"))
            else:
                self.governed_memory = GovernedMemoryStore.create_durable(
                    governance_path, self.ledger, max_events=2048, max_records=512,
                    store_id=f"xiaomeng-memory:{self.config.session_id}",
                    permission_scope=self.descriptor.permission_scope,
                    archive_path=governance_archive,
                )
            self._subject_metadata["governed_memory_retention"] = (
                self.governed_memory.receipt_archive_declaration())
            self._governed_memory_declaration = dict(
                self._subject_metadata["governed_memory_retention"])
            # External verified outcomes remain audit-only under the DN boundary.
            # The durable governed path is still exercised and persisted each boot.
            if recovered:
                self._persist_recovery_events(recovered)
                for prediction_id in recovered:
                    recovered_entry = next(
                        (item for item in self.ledger.get_history()
                         if item.prediction_id == prediction_id), None)
                    self._subject_boundary.record(
                        event="recovered", environment_id=self.environment_id,
                        session_id=self.config.session_id,
                        generation_id=self.config.generation,
                        ledger_id=self.ledger.ledger_id,
                        prediction_id=prediction_id,
                        trace_id=None if recovered_entry is None else recovered_entry.trace_id,
                        lifecycle_state="INCONCLUSIVE",
                        refs={"hook": "PredictionLifecycleLedger.load_checkpoint"},
                    )
                if self.recovery_hook:
                    self.recovery_hook(recovered)
                self.ledger.save_checkpoint(self.checkpoint_path)
            # DN 真实读取路径：在 P1 账本与检查点都已就绪之后、**观察器官线程启动
            # 之前**打开（恢复或创世）计算子图。创世是 GIL 密集的一次性结构建立
            # （实测 148 维形状约 16 秒），放在观察器启动之前可以确保它不会与
            # 视觉线程的 OpenCL 探测（5 秒超时）争用 CPU；恢复路径约 0.1 秒。
            # 失败闭合，绝不抛给 boot。
            _genesis_started = time.perf_counter()
            self._open_dn_read_path()
            self._boot_timings["dn_genesis_seconds"] = (
                time.perf_counter() - _genesis_started)
            # DN 以**假设集合成员**身份参与竞争（T16）：预测来自 DN 拓扑，belief
            # 由同一条残差似然规则更新。子图未打开时如实记为未登记，绝不伪造成员。
            self._attach_dn_hypothesis_member()
            # 生长闭环在子图打开之后建立，并从已持久化的 episode 链恢复真实证据
            # （缺证据就少恢复，绝不造数）。它不改变任何既有语义。
            self._start_dn_growth()
            # T27：把**每进程一次**的设备校验（首次创建 `cl.Context`/`cl.CommandQueue`
            # 的驱动初始化，实测 350–420 ms 且不释放 GIL）在观察器官线程启动**之前**
            # 预触一次，使稳态连续性测量窗口里不再出现这一次性停顿。
            # 校验本身**没有削弱**：`OpenCLMotionTracker.create()` 仍然自己重新
            # 探测一遍（同一 `BackendProbe` 路径、同一判定），这里只是让驱动先热起来。
            # 超时/失败都不影响启动（失败闭合，设备可用性仍由原调用点判定）。
            self._warm_device_validation()
            self.visual_organ.start()
            # 观察器启动后它才声明自己的活跃节奏；等待窗口在这里先按声明刷新
            # 一次（随后每个周期/每次结算前都会再按当前声明刷新）。
            self._refresh_effect_wait_ns()
            self._launch_or_attach_window()
            assert self.window is not None
            descriptor = self.descriptor
            vision_spec = descriptor.organ(descriptor.vision_organ_id)
            input_spec = descriptor.organ(descriptor.input_organ_id)
            self.organ_registry.attach(
                vision_spec.organ_id, _ProductionVisionProvider(self.window))
            self.organ_registry.grant(vision_spec.organ_id, vision_spec.permission_scope)
            self.organ_registry.attach(input_spec.organ_id, _ProductionInputProvider(self))
            self.organ_registry.grant(input_spec.organ_id, input_spec.permission_scope)
            self.visual_organ.attach(lambda: self.organ_registry.observe(
                vision_spec.organ_id, scope=vision_spec.permission_scope))
            self._start_audio_organs()
            self.controller = self.window.new_controller(
                self._policy_decision, shadow=self.config.shadow)
            self._booted = True
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_boot",
                payload={
                    "mode": "shadow" if self.config.shadow else "autonomous",
                    "surface": ("headless" if bool(getattr(
                        self.window, "headless_surface", self.config.headless))
                        else "visible_local_window"),
                    "capture_backend": getattr(self.window, "capture_backend", "renderer"),
                    # Provenance declaration of the attached body's descriptor:
                    # whether these observations come from a real source at all.
                    # ``physical`` = a real physical surface (a real screen);
                    # ``external`` = a real external source that is not a
                    # physical surface (e.g. a read-only real text stream),
                    # recorded under its own label and never rewritten to
                    # ``physical``; ``synthetic`` = a sandbox/simulated/fixture
                    # body; ``unknown`` = not declared (the default).  The
                    # acceptance authority reads this durable fact from the
                    # verified run's boot record and fails closed on anything
                    # synthetic/unknown/foreign.
                    "observation_source": descriptor.observation_source,
                    # 本条通道**自己声明的**观察编码（未声明 = 内置视觉编码）。
                    # 它让"这一次运行按哪条编码、哪些维度观察"成为耐久事实：
                    # 恢复、审计与验收读的是同一条声明，不是事后推断。
                    "observation_encoding": (
                        None if self._observation_encoding is None
                        else self._observation_encoding.as_record()),
                    "window_title": self.window.title,
                    "recovered_prediction_ids": list(recovered),
                    "vision_pipeline": self.visual_organ.stats().to_dict(),
                    # 本次运行的动作后观察等待窗口（由声明推导：描述符的移动
                    # 周期、观察器自己声明的活跃节奏、配置声明的观察目标）以及
                    # 观察器自己测得的采集节奏估计：启动即可看出两者是否匹配。
                    "effect_wait_declaration": self.effect_wait_declaration(),
                    "observer_cadence": self._observer_cadence_record(),
                    "dn_read_path": dict(self._dn_open_report),
                    # DN 作为假设成员的登记结果（T16）：失败也如实写在既有 boot 事件里。
                    "dn_hypothesis_member": self.dn_member_report(),
                    # DN 逐维命名契约标记（T33）：本次运行**实际使用**的维序摘要、
                    # 实例上的逐位结构检查结果、以及旧口径 DN 残差统计的处置。
                    "dimension_contract": self.dimension_contract_summary(),
                    # 保留策略（T17）：有界工作集 + 数据根下的耐久归档，启动即可审计。
                    "subject_retention": self.subject_retention_report(),
                    "audio_organs": [
                        {"source": source, "status": capture.status.state.value,
                         "device": capture.status.device, "backend": capture.status.backend,
                         "packets": capture.status.packets, "dropped_packets": capture.status.dropped_packets}
                        for source, capture in zip(self.config.audio_sources, self._audio_captures)
                    ],
                    "organ_registry": self.organ_registry.to_dict(),
                    # 运行生命周期事实（窄接线）：真实 start 已在任何身体/输入/观察
                    # 路径启动前写入同一 canonical 事件账；这里把"恢复检查发生过"
                    # 与 run 身份写进既有 boot 事件，不新增第二本账。
                    "run_lifecycle": {
                        "run_id": self._run_id,
                        "start_event_id": self._run_start_event.event_id,
                        "previous_interrupted_declared": self._run_previous_interrupted,
                        "recovery": {
                            "status": recovery_report.status,
                            "namespace": recovery_report.ledger_namespace,
                            "namespace_resolution": recovery_report.namespace_resolution,
                            # 谁的账户（本环境）、账户在不在、账户自己声明的环境、
                            # 根上还有哪些账户：拒绝路径与正常路径都读同一组事实。
                            "declared_environment_id": self.environment_id,
                            "account_present": recovery_report.account_present,
                            "account_environment_id": recovery_report.account_environment_id,
                            "available_accounts": list(recovery_report.available_accounts),
                            "errors": list(recovery_report.errors),
                        },
                        # 本根上属于同一主体的环境账本清单
                        # （environment_id → ledger_namespace → subject/lineage 身份，
                        # 来源区分本次运行声明 / 既有记录）。
                        "ledger_account": self.ledger_account_inventory(),
                        "writer_exclusivity": (
                            "no exclusive data-root lock is held; the explicit interrupted "
                            "declaration is this boot's recovery-check fact, not proof that "
                            "another writer has stopped and not a multi-process safety claim"),
                    },
                },
            )
            return self
        except BaseException:
            # Audio capture is started after the window and visual organ.  If
            # any later boot step fails, stop its worker before re-raising so
            # a failed boot cannot leave a live device thread behind.
            try:
                self._stop_audio_organs()
            except Exception:
                pass
            # The visual organ is started before the window/audio providers.
            # A later boot failure must therefore stop it as well; otherwise a
            # failed boot leaves a capture worker alive without a subject.
            try:
                self.visual_organ.detach()
                self.visual_organ.stop()
            except Exception:
                pass
            for spec in self.descriptor.organ_specs:
                try:
                    self.organ_registry.detach(spec.organ_id, reason="production boot failed")
                except (KeyError, ValueError):
                    pass
            if self.window is not None:
                try:
                    self.window.close()
                except Exception:
                    pass
            if self.ledger is not None:
                try:
                    self.ledger.close()
                except Exception:
                    pass
            raise

    # -- 环境账本归属（一个主体、多个环境） --------------------------------------
    def ledger_account_inventory(self) -> dict[str, Any]:
        """本根上属于同一主体的环境账本清单（boot 快照；只读视图）。

        `environment_id → ledger_namespace → subject/lineage 身份`，`source` 区分
        `declared_by_this_run`（本次运行描述符声明的账户，即使尚未创建）与
        `existing_record`（根上既有账户）。boot 事件与运行摘要读的是**同一份**
        boot 快照（在任何写入之前取好），不事后补记、不按目录名推断环境身份。
        """
        if self._ledger_account_inventory is None:
            self._ledger_account_inventory = self._build_ledger_account_inventory(
                declared_account_present=self._declared_account_present())
        return json.loads(json.dumps(self._ledger_account_inventory))

    def _declared_account_present(self) -> bool:
        namespace = self.descriptor.ledger_namespace
        return any(account.namespace == namespace
                   for account in discover_ledger_accounts(self.config.data_root).accounts)

    def _build_ledger_account_inventory(
        self, *, declared_account_present: bool,
    ) -> dict[str, Any]:
        """Build the one-subject environment-ledger inventory (boot snapshot).

        每条记录把环境账本接到**同一个主体身份**上（既有的
        `SubjectLedgerBoundary`：先整体校验边界链，篡改或异主体即失败闭合），并
        给出该环境 P1 账本 id 上已登记的边界条目数——"这本环境账本属于这个主体"
        的耐久证据。其它环境的账户只作为事实列出（`existing_record`），绝不当作
        本 run 的账户：`is_this_run` / `declared_ledger_namespace` 是唯一的归属
        声明。
        """
        declared_namespace = self.descriptor.ledger_namespace
        boundary_index = self._subject_boundary.environment_index()
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for account in discover_ledger_accounts(self.config.data_root).accounts:
            identity = account_identity(account)
            boundary_records = 0
            if identity.ledger_id is not None:
                boundary_records = sum(
                    int(item["ledger_ids"].get(identity.ledger_id, 0))
                    for item in boundary_index.values())
            entries.append({
                "environment_id": identity.environment_id,
                "ledger_namespace": account.namespace,
                "account_present": True,
                "source": "existing_record",
                "is_this_run": account.namespace == declared_namespace,
                "layout": account.style,
                "subject_id": self._subject_boundary.subject_id,
                "lineage_id": self._subject_boundary.lineage_id,
                "boundary_records": boundary_records,
                "diagnostic": identity.error,
            })
            seen.add(account.namespace)
        if declared_namespace not in seen:
            entries.append({
                "environment_id": self.environment_id,
                "ledger_namespace": declared_namespace,
                "account_present": False,
                "source": "declared_by_this_run",
                "is_this_run": True,
                "layout": None,
                "subject_id": self._subject_boundary.subject_id,
                "lineage_id": self._subject_boundary.lineage_id,
                "boundary_records": 0,
                "diagnostic": "account is not created yet; this boot creates it",
            })
        entries.sort(key=lambda item: str(item["ledger_namespace"]))
        return {
            "schema": "xiaomeng-environment-ledger-inventory-v1",
            "subject_id": self._subject_boundary.subject_id,
            "lineage_id": self._subject_boundary.lineage_id,
            "this_environment_id": self.environment_id,
            "declared_ledger_namespace": declared_namespace,
            # 本环境声明的账户在恢复核对时还不存在 → 这次 boot 创建它。
            "created_by_this_boot": not declared_account_present,
            "accounts": entries,
        }

    def _governance_archive_path(self) -> Path:
        """治理记忆 receipt 归档的路径（随数据根走，与环境名无关）。

        与 T17 的主体证据归档同构：`<data_root>/memory_archive/…`。路径**不含**
        任何环境/后端标识，也不含会话名；同一个数据根永远指向同一个归档文件，
        因此检查点声明的归档头可以跨重启逐字校验。
        """
        return _default_receipt_archive_path(self.config.data_root)

    def _governance_journal_path(self) -> Path:
        """治理记忆日志的路径（与 P1 账本身份对齐，环境无关）。

        治理日志在**格式上**绑定一个 P1 账本身份（`genesis.ledger_id`），而 P1
        账本按环境的持久命名空间隔离（动作域不同，不能共用一本账）。因此同一个
        `data_root` 上切换环境时，把另一个环境的日志交给 `open_durable` 会被
        正确地拒绝（"journal ledger identity does not match the supplied ledger"）。

        规则（不含任何环境名）：

        1. `memory/governance.journal` 不存在 → 继续用它（既有布局，零迁移）；
        2. 它存在、且首帧声明的 `ledger_id` **与本账本一致** → 继续用它；
        3. 它存在但属于**另一个**账本（例如同一个数据根上换了一个环境）→ 使用
           `memory/<环境命名空间>/governance.journal`，而不是把一个不匹配的日志
           交给 `open_durable` 去拒绝（那会让"换环境"直接启动失败）；
        4. 首帧无法解析（损坏/半写）→ 仍然交给它，让 `open_durable` 严格校验并
           **大声失败**，绝不因为解析失败就静默换一个新日志。
        """
        legacy = self.config.data_root / "memory" / "governance.journal"
        if not legacy.exists():
            return legacy
        declared = _journal_declared_ledger_id(legacy)
        if declared is None or (self.ledger is not None and declared == self.ledger.ledger_id):
            return legacy
        return (self.config.data_root / "memory" / self.descriptor.ledger_namespace
                / "governance.journal")

    def _persist_recovery_events(self, prediction_ids: tuple[str, ...]) -> None:
        for prediction_id in prediction_ids:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_recovery",
                payload={
                    "status": "RECOVERED_INCONCLUSIVE",
                    "prediction_id": prediction_id,
                    "hook": "PredictionLifecycleLedger.load_checkpoint",
                },
            )

    def _start_audio_organs(self) -> None:
        """Start only explicitly granted live audio organs."""
        if not self.config.audio_sources:
            return
        try:
            from xiaomeng.modalities.audio.capture import AudioCapture
        except ImportError as exc:
            raise RuntimeError(
                "live audio was explicitly requested but the raw-acoustic dependency is unavailable"
            ) from exc
        device_ids = self.config.audio_device_ids or (None,) * len(self.config.audio_sources)
        for index, (source, device_id) in enumerate(zip(self.config.audio_sources, device_ids)):
            capture = AudioCapture(
                source="loopback" if source == "system_audio" else "microphone",
                device=device_id,
                block_frames=max(1, round(16_000 * self.config.audio_block_duration_s)),
                queue_size=16,
            )
            provider = AudioProvider(
                self.config.data_root / "audio",
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
            )
            try:
                capture.start()
            except BaseException:
                # The capture is a process-local resource.  If opening a
                # device fails, release any partially initialized stream
                # before boot unwinds the rest of the subject.
                try:
                    capture.stop()
                except Exception:
                    pass
                raise
            self._audio_captures.append(capture)
            # Key providers by source *and slot*.  Configurations may request
            # more than one microphone or loopback stream; keying by source
            # alone silently replaced the first provider and broke its organ
            # permission and event ownership.
            provider_key = f"{source}:{index}"
            self._audio_providers[provider_key] = provider
            organ_id = f"audio_{source}_{index}"
            scope = f"audio:{source}:{index}"
            self.organ_registry.register(
                organ_id, kind=OrganKind.AUDIO, modality=Modality.AUDIO,
                permission_scope=scope, capabilities=("raw_pcm", "observe"),
            )
            self.organ_registry.attach(organ_id, capture)
            self.organ_registry.grant(organ_id, scope)
            self._audio_organ_ids[f"{source}:{index}"] = organ_id
        self._audio_stop.clear()
        self._audio_thread = Thread(target=self._audio_loop, name="xiaomeng-audio-evidence", daemon=True)
        self._audio_thread.start()
        self._multimodal = MultiModalCoordinator(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            association_root=self.config.data_root / "associations",
            grounding_root=self.config.data_root / "grounding",
            audio_provider=next(iter(self._audio_providers.values()), None),
        )
        self.events.persist_system_event(
            session_id=self.config.session_id, environment_id=self.environment_id,
            generation=self.config.generation, source="production_audio_attach",
            payload={"sources": list(self.config.audio_sources), "count": len(self._audio_captures)},
        )

    def _audio_loop(self) -> None:
        """Bounded non-blocking drain and durable audio recording worker."""
        while not self._audio_stop.is_set():
            drained = 0
            for index, capture in enumerate(tuple(self._audio_captures)):
                source = (
                    self.config.audio_sources[index]
                    if index < len(self.config.audio_sources)
                    else ("system_audio" if getattr(capture, "source", "microphone") == "loopback" else "microphone")
                )
                provider_key = f"{source}:{index}"
                organ_id = self._audio_organ_ids.get(provider_key)
                if organ_id is not None and not self.organ_registry.permits(
                    organ_id, f"audio:{source}:{index}"
                ):
                    continue
                try:
                    packets = capture.drain(limit=4)
                except Exception as exc:
                    self.events.persist_system_event(
                        session_id=self.config.session_id, environment_id=self.environment_id,
                        generation=self.config.generation, source="production_audio_error",
                        payload={"error": type(exc).__name__, "message": str(exc)},
                    )
                    continue
                provider = self._audio_providers.get(provider_key)
                if provider is None:
                    continue
                for packet in packets:
                    try:
                        result = provider.record(packet)
                        self.events.persist(result.event)
                        with self._audio_events_lock:
                            self._audio_events.append(result.event)
                        drained += 1
                    except Exception as exc:
                        self.events.persist_system_event(
                            session_id=self.config.session_id, environment_id=self.environment_id,
                            generation=self.config.generation, source="production_audio_error",
                            payload={"source": source, "error": type(exc).__name__, "message": str(exc)},
                            monotonic_ns=getattr(packet, "start_mono_ns", None),
                        )
            if drained == 0:
                self._audio_stop.wait(0.02)

    def _audio_events_for(self, mono_ns: int, window_ns: int = 500_000_000) -> tuple[CanonicalEvent, ...]:
        with self._audio_events_lock:
            return tuple(
                event for event in self._audio_events
                if abs(event.monotonic_ns - mono_ns) <= window_ns
            )

    def _stop_audio_organs(self) -> None:
        self._audio_stop.set()
        # Detach through the registry first so the permission/status boundary
        # changes before the provider is closed.  This is the same ordering as
        # operator unplug and prevents a concurrent drain from recording after
        # revocation.  Captures that failed before registration are cleaned up
        # directly as a boot-failure fallback.
        registered = set(self._audio_organ_ids.values())
        detached_ids: set[str] = set()
        for organ_id in tuple(registered):
            try:
                self.organ_registry.detach(organ_id, reason="production audio stopped")
                detached_ids.add(organ_id)
            except (KeyError, ValueError):
                pass
        for index, capture in enumerate(tuple(self._audio_captures)):
            source = self.config.audio_sources[index] if index < len(self.config.audio_sources) else None
            if source is not None and self._audio_organ_ids.get(f"{source}:{index}") in detached_ids:
                continue
            try:
                capture.stop()
            except Exception:
                pass
        if self._audio_thread is not None and self._audio_thread is not current_thread():
            self._audio_thread.join(timeout=5.0)
        self._audio_thread = None
        self._audio_captures.clear()
        self._audio_providers.clear()
        self._audio_organ_ids.clear()

    def _launch_or_attach_window(self) -> None:
        if self.window is None:
            # 可见/无头身体都由适配器工厂构造，主体核心只做结构校验。
            self.window = self._build_body_for(self.config)
        validate_environment_body(self.window, self.descriptor)
        self.window.start()

    def _normalize_policy_action(
        self, action: Any,
    ) -> tuple[str, dict[str, Any]] | None:
        """Extract a full (action_type, parameters) intent, or None for legacy."""
        if isinstance(action, ActionIntent):
            return (action.action_type, dict(action.parameters))
        if isinstance(action, Mapping):
            action_type = str(action.get("action_type", "")).strip()
            if not action_type:
                return None
            parameters = action.get("parameters", {})
            if not isinstance(parameters, Mapping):
                raise TypeError("policy action parameters must be a mapping")
            return (action_type, dict(parameters))
        return None

    def _resolve_input_intent(
        self, action_name: str,
        override: tuple[str, dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Resolve a canonical action name to (action_type, parameters).

        Bodies that declare each canonical action as its own input type (the
        parameterized screen contract) receive the action type unchanged; legacy
        bodies keep the historical ``{"key": action}`` carrier.  No parameter
        is ever fabricated for an action that declared none.
        """
        if override is not None:
            return override
        cached = self._resolved_input_intents.get(str(action_name))
        if cached is not None:
            return cached
        if action_name in self.descriptor.input_action_types:
            return (str(action_name), {})
        return (self.descriptor.input_action_type, {"key": str(action_name)})

    def _policy_decision(
        self,
        estimate: MotionEstimateView,
        history: tuple[MotionEstimateView, ...],
    ) -> tuple[str | None, float, str]:
        # 候选动作的**基础分**必须在策略被调用**之前**读取：探索策略会在自己内部
        # 更新使用计数，读晚了就与"它做这个决定时手里的分数"不一致。
        base = None
        try:
            base = self._candidate_action_base_scores(estimate, history)
        except Exception as exc:  # noqa: BLE001 - 只读观测绝不影响策略调用
            self._action_scoring_errors.append(
                f"base-scores: {type(exc).__name__}: {exc}")
        if self._visual_policy is not None:
            allowed = tuple(getattr(self.window, "action_domain", ())) if self.window is not None else None
            result = self._visual_policy.decide_legal(estimate, history, allowed)
        else:
            result = self.policy(estimate, history)
        if not isinstance(result, tuple) or len(result) != 3:
            raise TypeError("production policy must return (action, confidence, reason)")
        action, confidence, reason = result
        # A policy may return a canonical string / environment-native object
        # (legacy) or a full intent (``ActionIntent`` or a mapping with
        # ``action_type`` + ``parameters``).  The full intent is preserved
        # out-of-band so the controller's string lifecycle cannot collapse it;
        # the canonical string is only the lifecycle's action name.
        resolved = self._normalize_policy_action(action)
        if resolved is not None:
            self._resolved_input_intents[resolved[0]] = resolved
            action = resolved[0]
        # 环境原生动作对象（例如某个枚举）由**适配器**规范成串；主体层不认识
        # 任何环境枚举，也不维护"看到 X 就做 Y"的映射。
        action = self.window.canonical_action(action) if self.window is not None else action
        if action is not None and (not isinstance(action, str) or not action.strip()):
            raise TypeError("policy action must be a non-empty string or None")
        if resolved is not None and action is not None and action != resolved[0]:
            # The body canonicalized the action name; keep the full intent
            # addressable under the canonical name as well.
            self._resolved_input_intents[str(action)] = (str(action), dict(resolved[1]))
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError("policy confidence must be numeric")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("policy confidence must be between 0 and 1")
        if not isinstance(reason, str):
            raise TypeError("policy reason must be a string")
        # 候选动作评分链（T31 / L1）：**只计算、只记录**。它在现有策略已经给出
        # 动作之后运行，返回值不参与这里的任何分支——因此**不可能**改变派发。
        self._score_and_record_actions(estimate, history, action, None, base)
        return action, float(confidence), reason

    # 候选动作评分链（T31）默认开启；置 False **只用于离线代价对照**（A/B），
    # 不改变任何判定语义，也不影响动作派发（评分链本来就不参与派发）。
    candidate_action_scoring_enabled = True

    def _score_and_record_actions(
        self,
        estimate: MotionEstimateView,
        history: tuple[MotionEstimateView, ...],
        requested_action: str | None,
        decision_frame_id: str | None,
        base: Any = None,
    ) -> dict[str, Any] | None:
        """计算并保存一次决策的候选动作评分链；任何异常都失败闭合为"未评分"。

        为什么整段包在 try/except 里：评分链是**只读观测**，它绝不允许让主体主链
        失败。失败时如实写一条 ``SCORING_ERROR`` 记录（含异常类型），不补默认分。
        """
        if not self.candidate_action_scoring_enabled:
            return None
        try:
            record = self._score_candidate_actions(
                estimate, history, requested_action, decision_frame_id, base)
        except Exception as exc:  # noqa: BLE001 - 只读观测绝不影响主体主链
            self._action_scoring_errors.append(
                f"score: {type(exc).__name__}: {exc}")
            record = {"schema": CANDIDATE_SCORING_SCHEMA, "status": "SCORING_ERROR",
                      "error": f"{type(exc).__name__}: {exc}",
                      "requested_action": requested_action,
                      "decision_frame_id": decision_frame_id}
        return self._record_action_scoring(record)

    def run(self, steps: int) -> ProductionRunResult:
        """Run a finite continuous session and settle every observed transition."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        self.boot()
        assert self.window is not None and self.controller is not None and self.ledger is not None
        if steps == 0:
            timing = self.window.capture_timing_stats().to_dict() if callable(getattr(self.window, "capture_timing_stats", None)) else {}
            self.shutdown("zero_step_run")
            return ProductionRunResult(
                status="COMPLETED",
                transitions=0,
                episodes=0,
                shadow_decisions=0,
                observer=self.visual_organ.stats(),
                pending_predictions=len(self.ledger.get_pending()),
                episode_paths=(),
                capture_timing=timing,
                dn_read_path=self.dn_read_summary(),
                dn_growth=self.dn_growth_summary(),
                hypothesis_competition=self.competition_summary(),
                candidate_action_scoring=self.candidate_action_scoring_summary(),
                dimension_contract=self.dimension_contract_summary(),
                subject_checkpoint=self.subject_checkpoint_summary(),
                derived_flush=self.durable_flush_summary(),
                boot_cost=self.boot_cost_summary(),
                dispatch_rejections=self.dispatch_rejection_summary(),
            )
        self._stop.clear()
        self._terminal_stopped = False
        status = "COMPLETED"
        observation_count = 0
        poll_count = 0
        previous_switch_interval = sys.getswitchinterval()
        # The settlement worker performs bounded Python bookkeeping between
        # native I/O calls.  A shorter interpreter quantum prevents that work
        # from starving the independent capture/analysis threads.  Restore
        # the process setting when this production session ends.
        #
        # T18 实测（安静环境、同一台机器、交替跑、各 100 次转移）：
        #   1.0 ms → capture/analysis 41.0/39.4 Hz，recent 23.1 Hz，tier=degraded_30hz，
        #            capture 服务时间 p90 32 ms（观察器每帧要被 GIL 交接挡几十毫秒）
        #   0.5 ms → 56.7/55.7 Hz，recent 56.0 Hz，tier=normal_60hz，p90 0 ms
        #   0.2 ms → 56.4/55.4 Hz，与 0.5 ms 同级（更细已无收益）
        # 生长判定在同一次 A/B 里**逐条一致**（ACCEPTED 10 / REJECTED 11，6 轮），
        # 说明这不是"放宽观察要求"，而是让观察线程真正拿到解释器。
        sys.setswitchinterval(self._switch_interval_seconds)
        try:
            while not self._stop.is_set():
                if status == "TERMINAL":
                    break
                self._pump_window()
                self._drain_transition_result()
                if not self.config.shadow and self._transition_count >= steps:
                    status = "COMPLETED"
                    break
                latest = self.visual_organ.latest()
                if latest is not None and latest[0].frame_id != self._last_frame_id:
                    sample, estimate = latest
                    self._last_frame_id = sample.frame_id
                    self._last_frame = sample
                    if not self._visual_pipeline_evented:
                        self.events.persist_system_event(
                            session_id=self.config.session_id,
                            environment_id=self.environment_id,
                            generation=self.config.generation,
                            source="production_vision_pipeline",
                            payload={
                                "capture_backend": getattr(self.window, "capture_backend", "renderer"),
                                "observer": self.visual_organ.stats().to_dict(),
                            },
                            monotonic_ns=sample.mono_ns,
                        )
                        self._visual_pipeline_evented = True
                    # Full-rate visual history stays in memory. Persist a real
                    # frame only while it is causally bound to an active input
                    # or transition; this is evidence, never a screen video.
                    lifecycle = getattr(self.window.action_lifecycle, "current", None)
                    evidence_bound = (
                        self._transition_in_flight
                        or lifecycle is not None
                        and status_value(lifecycle.status)
                        in self.descriptor.active_action_statuses
                    )
                    if evidence_bound and sample.mono_ns - self._last_archived_frame_ns >= self._archive_interval_ns:
                        self.events.persist_frame_event(
                            frame=self._packet_from_sample(sample),
                            session_id=self.config.session_id,
                            environment_id=self.environment_id,
                            generation=self.config.generation,
                            source="production_continuous_observer",
                            monotonic_ns=sample.mono_ns,
                        )
                        self._last_archived_frame_ns = sample.mono_ns
                    recorder = getattr(self.window, "recorder", None)
                    if recorder is not None and recorder.active and evidence_bound and sample.mono_ns - self._last_archived_frame_ns == 0:
                        recorder.record_frame(
                            frame_id=sample.frame_id,
                            mono_ns=sample.mono_ns,
                            visual_ref=sample.visual_ref,
                            motion={"changed_fraction": estimate.changed_fraction, "displacement_px": estimate.displacement_px, "velocity_px_per_s": estimate.velocity_px_per_s, "trajectory_px": estimate.trajectory_px, "confidence": estimate.confidence, "status": status_value(estimate.status)},
                            action_id=self.window.action_lifecycle.current.action_id if self.window.action_lifecycle.current else None,
                            pixels=sample.pixels,
                        )
                    observe_input_frame = getattr(self.window, "observe_input_frame", None)
                    if callable(observe_input_frame):
                        observe_input_frame(sample.frame_id)
                    if (
                        not self._transition_in_flight
                        and sample.mono_ns - self._last_policy_decision_ns >= self._policy_period_ns
                    ):
                        history = tuple(item[1] for item in self.visual_organ.recent())
                        decision = self.controller.on_perception(estimate, history)
                        self._handle_policy_decision(decision, sample, estimate)
                        self._last_policy_decision_ns = sample.mono_ns
                    observation_count += 1
                    if self.config.shadow and observation_count >= max(steps, 1):
                        break
                # The attached body owns its native timing and transition
                # semantics.  The subject only asks whether a causal effect
                # is ready; it never reads engine state.
                poll_transition = getattr(self.window, "poll_transition", None)
                transition = (
                    None if self.config.shadow or self._transition_in_flight or not callable(poll_transition)
                    else poll_transition(time.monotonic_ns())
                )
                if transition is not None:
                    before_frame = (
                        self._packet_from_sample(self._last_frame)
                        if self._last_frame is not None
                        else self.window.capture()
                    )
                    refresh = getattr(self.window, "refresh_display", None)
                    if callable(refresh):
                        refresh()
                    self._start_transition_processing(transition, before_frame)
                else:
                    poll_count += 1
                    # An abstaining or blocked policy must still have a finite,
                    # observable run boundary instead of spinning forever.
                    if not self.config.shadow and poll_count >= max(steps * 200, 200):
                        status = "NO_PROGRESS"
                        break
                    time.sleep(self.descriptor.poll_interval_seconds)
            if steps == 0 or self.config.shadow or self._transition_count >= steps:
                status = "COMPLETED" if status != "TERMINAL" else status
            if self._terminal_stopped and status == "COMPLETED":
                # 环境在终局选择"等待/退出"：主体没有跑满预算，如实报告 TERMINAL。
                status = "TERMINAL"
        except BaseException:
            status = "FAILED"
            if not self._shutdown:
                self.shutdown("runtime_exception")
            raise
        finally:
            observer_stats = self.visual_organ.stats()
            if not self._shutdown:
                self.shutdown("run_complete")
            sys.setswitchinterval(previous_switch_interval)
        assert self.ledger is not None
        timing = self.window.capture_timing_stats().to_dict() if callable(getattr(self.window, "capture_timing_stats", None)) else {}
        return ProductionRunResult(
            status=status,
            transitions=self._transition_count,
            episodes=len(self._episode_paths),
            shadow_decisions=self._shadow_decisions,
            observer=observer_stats,
            pending_predictions=len(self.ledger.get_pending()),
            episode_paths=tuple(self._episode_paths),
            capture_timing=timing,
            dn_read_path=self.dn_read_summary(),
            dn_growth=self.dn_growth_summary(),
            hypothesis_competition=self.competition_summary(),
            candidate_action_scoring=self.candidate_action_scoring_summary(),
            dimension_contract=self.dimension_contract_summary(),
            subject_checkpoint=self.subject_checkpoint_summary(),
            derived_flush=self.durable_flush_summary(),
            boot_cost=self.boot_cost_summary(),
            dispatch_rejections=self.dispatch_rejection_summary(),
        )

    def stop(self, reason: str = "operator_stop") -> None:
        self._stop.set()
        if self._booted and not self._shutdown:
            self.shutdown(reason)

    def _start_transition_processing(self, transition: BodyTransition, before_frame: FramePacket) -> None:
        """Process one transition off the capture/control thread."""
        with self._transition_state_lock:
            if self._transition_in_flight:
                raise RuntimeError("a production transition is already in flight")
            # 派生写（`_durable_flush_once`）在 `_ledger_quiesce_lock` 下读账本；
            # 新的转移提交必须等它读完，否则两次读之间会出现读偏斜。
            with self._ledger_quiesce_lock:
                if self._durable_flush_in_ledger:
                    self._derived_flush_quiesce_stalls += 1
            self._transition_result = None
            self._transition_verified = False
            self._transition_in_flight = True
            self._transition_started_at = time.perf_counter()
            # 触发这条转移的那一次派发所对应的评分记录（同一时刻快照，避免被
            # 主线程后续决策覆盖）。它只被转移事件引用，不参与任何判定。
            # 注意：**不**在这里清空 `_pending_action_scoring`——同一个动作会被
            # 保持若干个决策，其后的每一次转移都由**同一个**决策产生，因此它们
            # 应当携带同一条评分记录，直到下一次派发把它替换掉。
            self._transition_action_scoring = self._pending_action_scoring
            worker = Thread(
                target=self._process_transition_worker,
                args=(transition, before_frame),
                name="xiaomeng-transition-processing",
                daemon=True,
            )
            self._transition_thread = worker
            worker.start()

    def _process_transition_worker(self, transition: BodyTransition, before_frame: FramePacket) -> None:
        error: BaseException | None = None
        verified = False
        try:
            episode = self._process_transition(transition, before_frame=before_frame, display_refreshed=True)
            verified = episode is not None and episode.verification_status == "VERIFIED"
        except BaseException as exc:
            error = exc
        with self._transition_state_lock:
            self._transition_verified = verified
            self._transition_result = (transition, error)

    def _drain_transition_result(self) -> None:
        """Join a completed transition and perform main-thread episode control."""
        with self._transition_state_lock:
            worker = self._transition_thread
            if worker is None or worker.is_alive():
                return
        worker.join()
        with self._transition_state_lock:
            result = self._transition_result
            self._transition_thread = None
            self._transition_result = None
            self._transition_in_flight = False
            # 本次转移的评分记录已被结算事件引用；这里只清引用，记录本身仍在
            # `_action_scoring_records` 里（有界内存）供运行摘要使用。
            self._transition_action_scoring = None
        if result is None:
            raise RuntimeError("transition worker completed without a result")
        transition, error = result
        verified = self._transition_verified
        if error is not None:
            archive_error = archive_failure(error)
            if archive_error is not None:
                # 归档失败 = 证据写入被如实拒绝。绝不静默丢证据，也绝不降级继续：
                # 用专用、可诊断的错误终止本次运行，并把失败写进事件账。
                raise SubjectRetentionError(
                    self._retention_failure_report(archive_error)) from error
            raise RuntimeError("production transition processing failed") from error
        self._transition_count += 1
        if self._transition_started_at > 0.0:
            span = time.perf_counter() - self._transition_started_at
            self._transition_span_seconds = (
                span if self._transition_span_seconds <= 0.0
                else 0.5 * self._transition_span_seconds + 0.5 * span)
        # Make every completed production transition visible to the shared
        # subject checkpoint before the next capture cycle begins.  This keeps
        # an interrupted run resumable without introducing a second learner
        # or event ledger.  T18: 实际间隔由 `_effective_checkpoint_interval()`
        # 按实测代价推出；被跳过的次数如实计数，绝不静默。
        interval = self._effective_checkpoint_interval()
        since_last = self._transition_count - self._last_checkpoint_transition
        should_checkpoint = since_last >= interval
        if not should_checkpoint and since_last >= self._checkpoint_transition_interval:
            self._checkpoint_skipped += 1
        if should_checkpoint:
            # Active state is refreshed at the configured checkpoint cadence.
            # The best verified snapshot is intentionally written less often:
            # it is a rollback anchor, while the append-only ledger, episode,
            # and event records already durably retain every transition.
            save_best = verified and (
                self._transition_count - self._last_best_checkpoint_transition
                >= interval * 2
            )
            # T26：这里只把派生快照**入队**（主线程耗时 = 合并元数据 + 入队），
            # 真正的序列化/落盘由 `xiaomeng-subject-checkpoint` 工作线程完成，
            # 它的实测耗时进入 `_checkpoint_save_seconds`（见工作线程）。
            self._save_subject_state(verified=verified, save_best=save_best)
            self._last_checkpoint_transition = self._transition_count
            if save_best:
                self._last_best_checkpoint_transition = self._transition_count
        elif verified:
            # Keep generation accounting monotonic in memory; the next active
            # checkpoint and the final shutdown flush persist it.
            self._subject_generation += 1
        if transition.terminal:
            # 终局链（唯一一条，真实身体与测试夹具共用）：
            #   ① 环境报告终局事实（`BodyTransition.terminal` / `terminal_reason`）；
            #   ② 主体**观察**终局状态（真实捕获 + 可寻址证据，捕获失败如实记为不可用）；
            #   ③ 主体按描述符声明的续局能力提出**普通动作意图**（`ActionIntent`），
            #      经权限检查 → `ActionGate` → 器官派发交给环境执行；
            #   ④ 环境按自己的规则执行（继续 / 重开 / 等待 / 退出）并回报结果；
            #   ⑤ 主体对"续局前 / 续局后"两次真实观察做前后验证（真实像素变化），
            #      并记录环境自己的独立验证结论。
            # 主体侧**没有**任何续局开关字段：能不能续、怎么续由环境自己决定；
            # 授权被拒绝时**不执行、不观察**，如实停在终局（失败闭合）。
            terminal_observation, terminal_frame = self._observe_lifecycle_state("terminal")
            self.events.persist_system_event(
                session_id=self.config.session_id, environment_id=self.environment_id,
                generation=self.config.generation, source="production_episode_terminal",
                payload={"reason": transition.terminal_reason,
                         "transition_count": self._transition_count,
                         "continuation": "environment_boundary",
                         "observation": terminal_observation},
            )
            self._cancel_pending("episode_terminal")
            self.window.reset_action_lifecycle()
            self.controller = self.window.new_controller(
                self._policy_decision, shadow=self.config.shadow)
            continuation = self._continue_after_terminal(terminal_frame)
            self.events.persist_system_event(
                session_id=self.config.session_id, environment_id=self.environment_id,
                generation=self.config.generation, source="production_episode_boundary",
                payload={"continued": continuation["continued"],
                         "transition_count": self._transition_count,
                         "subject_state_preserved": True,
                         "state_preserved": True,
                         "continuation_source": continuation["continuation_source"],
                         "continuation_intent": continuation["intent"],
                         "continuation_authorization": continuation["authorization"],
                         "continuation_verification": continuation["independent_verification"],
                         "after_observation": continuation["observation"],
                         "observation_verification": continuation["verification"]},
            )
            if not continuation["continued"]:
                # 环境选择"等待/退出"：主体如实停在这里，不假装继续。
                self._terminal_stopped = True
                self._stop.set()
            else:
                self._last_frame_id = None
                self._last_frame = None

    def _observe_lifecycle_state(
        self, phase: str,
    ) -> tuple[dict[str, Any], FramePacket | None]:
        """对一次生命周期事实做**主体自己的**真实观察（捕获 + 可寻址证据）。

        环境报告的事实（终局、续局结果）只有被主体看到才进入记录。这里捕获一帧
        真实画面并把帧工件持久化；捕获失败时如实记 `available=False`，绝不伪造帧。
        返回 (可审计记录, 真实帧或 None)。
        """
        if self.window is None:
            return ({"phase": phase, "available": False,
                     "error": "no environment body attached"}, None)
        try:
            frame = self.window.capture()
        except BaseException as exc:
            return ({"phase": phase, "available": False,
                     "error": f"{type(exc).__name__}: {exc}"}, None)
        frame = self._declared_target_frame(frame)
        event = self.events.persist_frame_event(
            frame=frame,
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_episode_lifecycle_observation",
        )
        return ({
            "phase": phase,
            "available": True,
            "frame_id": frame.frame_id,
            "mono_ns": int(frame.mono_ns),
            "event_ref": event.event_id,
            "evidence_ref": frame.evidence_ref,
            "artifact_sha256": None if event.artifact is None else event.artifact.sha256,
        }, frame)

    def _continue_after_terminal(
        self, terminal_frame: FramePacket | None,
    ) -> dict[str, Any]:
        """终局之后的续局：**一条普通的主体动作**，走完整授权链（T30）。

        链路与输入动作完全同构：

        ```text
        ① 主体按描述符声明的 ContinuationCapability 构造 ActionIntent
           （action_type / mode / expected_effect / target / reversible 全部来自
             **环境声明**，主体不猜任何环境语义）
        ② 权限检查：执行器官必须对声明的权限域持有授权
        ③ ActionGate 授权（V0/V1/V2）——不通过即**失败闭合**：环境不会被执行、
           不做续局后观察，运行如实停在终局并留下授权审计事件
        ④ 器官派发 → 身体的通用 dispatch_intent → 环境按自己的规则执行
           （继续 / 重开 / 等待 / 退出）并如实回报
        ⑤ 主体重新观察（真实捕获）→ changed_fraction / strictly_after
        ⑥ 环境的**独立验证**（verify_continuation），主体只记录结论
        ```

        主体侧没有任何续局开关：可见身体声明"等待"、测试夹具声明"重开"，
        走的是同一条链，差别只在环境自己的答案。
        """
        capability = self.descriptor.continuation
        action_id = (f"production:{self.config.session_id}:"
                     f"{'none' if capability is None else capability.action_type}:"
                     f"{self._transition_count}")
        intent: dict[str, Any] = {
            "type": None if capability is None else capability.action_type,
            "proposed_by": "subject",
            "executed_by": "environment_body",
            "payload": {},
            "action_id": action_id,
        }
        if capability is None:
            # 描述符没有声明续局能力：主体**不执行**任何续局动作（失败闭合）。
            return {"continued": False, "continuation_source": "capability_not_declared",
                    "intent": {**intent,
                               "result": "descriptor declares no continuation capability"},
                    "observation": None, "verification": None,
                    "authorization": None, "independent_verification": None}
        intent.update({
            "payload": {"mode": capability.mode},
            "expected_effect": capability.expected_effect_payload,
            "target_id": capability.target_id,
            "reversible": capability.reversible,
            "permission_level": capability.permission_level,
            "risk_level": capability.risk_level,
            "organ_id": capability.actuator_organ_id,
            "permission_scope": capability.permission_scope,
        })
        authorization_payload: dict[str, Any] = {
            "action_id": action_id,
            "action_type": capability.action_type,
            "mode": capability.mode,
            "expected_effect": capability.expected_effect_payload,
            "target_id": capability.target_id,
            "reversible": capability.reversible,
            "permission_level": capability.permission_level,
            "risk_level": capability.risk_level,
            "organ_id": capability.actuator_organ_id,
            "permission_scope": capability.permission_scope,
        }

        # ② 权限检查：执行器官对声明的权限域是否有授权。
        if not self.organ_registry.permits(
                capability.actuator_organ_id, capability.permission_scope):
            authorization_payload.update({
                "scope_permitted": False,
                "verdict": "PERMISSION_SCOPE_DENIED",
                "block_reason": "organ permission is not granted",
                "block_details": "the actuator organ does not permit the declared scope",
                "parameter_hash": None,
                "executed": False,
            })
            self._record_continuation_authorization(authorization_payload)
            return {"continued": False, "continuation_source": "permission_scope_denied",
                    "intent": {**intent,
                               "result": "organ permission is not granted",
                               "authorization": authorization_payload},
                    "observation": None, "verification": None,
                    "authorization": authorization_payload,
                    "independent_verification": None}

        # ③ ActionGate：与输入动作同一个门，判据一字不改。
        spec = ActionSpec(
            action_id=action_id,
            action_type=capability.action_type,
            parameters={"mode": capability.mode},
            expected_effect=capability.expected_effect_payload,
            target_entity=capability.target_id,
            device_id=self.descriptor.input_device_id,
            window_id=None if self.window is None else self.window.title,
            reversible=capability.reversible,
            risk_level=RiskLevel(capability.risk_level),
            permission_level=PermissionLevel(capability.permission_level),
        )
        authorization = self.action_gate.authorize_action(spec)
        authorization_payload.update({
            "scope_permitted": True,
            "verdict": authorization.verdict.value,
            "block_reason": (None if authorization.block_reason is None
                             else authorization.block_reason.value),
            "block_details": authorization.block_details,
            "parameter_hash": authorization.parameter_hash,
            "audit_seq": authorization.audit_seq,
            "expires_at_mono_ns": authorization.expires_at_mono_ns,
        })
        if authorization.verdict is not AuthorizationVerdict.GRANTED:
            # 失败闭合：意图被拒绝 ⇒ 环境**不会**被执行，也没有续局后观察。
            authorization_payload["executed"] = False
            self._record_continuation_authorization(authorization_payload)
            return {"continued": False, "continuation_source": "action_gate_blocked",
                    "intent": {**intent,
                               "result": f"action gate: {authorization.verdict.value}",
                               "authorization": authorization_payload},
                    "observation": None, "verification": None,
                    "authorization": authorization_payload,
                    "independent_verification": None}

        # ④ 器官派发 → 身体通用入口 → 环境执行。
        try:
            receipt = self.organ_registry.dispatch(
                capability.actuator_organ_id, action_id, capability.action_type,
                {"mode": capability.mode},
                authorization_token=authorization.parameter_hash,
                parameter_hash=authorization.parameter_hash,
                scope=capability.permission_scope,
            )
        except BaseException as exc:
            authorization_payload.update({
                "executed": False,
                "dispatch_error": f"{type(exc).__name__}: {exc}",
            })
            self._record_continuation_authorization(authorization_payload)
            return {"continued": False, "continuation_source": "environment_error",
                    "intent": {**intent, "result": f"{type(exc).__name__}: {exc}",
                               "authorization": authorization_payload},
                    "observation": None, "verification": None,
                    "authorization": authorization_payload,
                    "independent_verification": None}
        executed = bool(receipt.dispatched)
        authorization_payload.update({
            "executed": executed,
            "receipt_reason": receipt.reason,
            "receipt_monotonic_ns": int(receipt.monotonic_ns),
        })
        self._record_continuation_authorization(authorization_payload)
        if not executed:
            independent = self._verify_continuation(
                capability, executed=False, terminal_frame=terminal_frame,
                after_frame=None, measurement=None, action_id=action_id)
            return {"continued": False, "continuation_source": "environment_declined",
                    "intent": {**intent, "result": "environment declined",
                               "authorization": authorization_payload},
                    "observation": None, "verification": None,
                    "authorization": authorization_payload,
                    "independent_verification": independent}

        # ⑤ 主体重新观察 + ⑥ 环境的独立验证。
        observation, after_frame = self._observe_lifecycle_state("after_continuation")
        measurement: dict[str, Any] | None = None
        if terminal_frame is not None and after_frame is not None:
            fraction = self._changed_fraction(terminal_frame, after_frame)
            measurement = {
                "changed_fraction": fraction,
                "threshold": self._effect_changed_fraction,
                "world_changed": bool(fraction >= self._effect_changed_fraction),
                "strictly_after": bool(
                    after_frame.frame_id != terminal_frame.frame_id
                    and after_frame.mono_ns > terminal_frame.mono_ns),
                "before_frame_id": terminal_frame.frame_id,
                "after_frame_id": after_frame.frame_id,
            }
        independent = self._verify_continuation(
            capability, executed=True, terminal_frame=terminal_frame,
            after_frame=after_frame, measurement=measurement, action_id=action_id)
        return {"continued": True, "continuation_source": "environment_continue",
                "intent": {**intent, "result": "environment executed",
                           "authorization": authorization_payload},
                "observation": observation, "verification": measurement,
                "authorization": authorization_payload,
                "independent_verification": independent}

    def _record_continuation_authorization(self, payload: dict[str, Any]) -> None:
        """把一次续局授权（含拒绝）写进既有事件链，保证可审计。"""
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_continuation_authorization",
            payload=dict(payload),
        )

    def _verify_continuation(
        self,
        capability: Any,
        *,
        executed: bool,
        terminal_frame: FramePacket | None,
        after_frame: FramePacket | None,
        measurement: dict[str, Any] | None,
        action_id: str,
    ) -> dict[str, Any]:
        """环境的独立验证结论；适配器没有提供验证器时如实记 INCONCLUSIVE。

        主体**不替环境判定**（与转移验证同一条规则）：它只把
        `verify_continuation` 的结论原样记录下来。
        """
        before_ref = "" if terminal_frame is None else terminal_frame.evidence_ref
        after_ref = "" if after_frame is None else after_frame.evidence_ref
        verify = None if self.window is None else getattr(
            self.window, "verify_continuation", None)
        if callable(verify):
            outcome = verify(
                ActionIntent(action_type=capability.action_type,
                             parameters={"mode": capability.mode},
                             expected_effect=capability.expected_effect_payload,
                             target_id=capability.target_id,
                             reversible=capability.reversible,
                             permission_level=capability.permission_level),
                executed=executed, before=terminal_frame, after=after_frame,
                changed_fraction=None if measurement is None else measurement["changed_fraction"],
                strictly_after=None if measurement is None else measurement["strictly_after"],
            )
            if not isinstance(outcome, VerificationOutcome):
                raise TypeError("body.verify_continuation must return a VerificationOutcome")
        else:
            outcome = VerificationOutcome(
                "INCONCLUSIVE",
                "attached body provides no independent continuation verifier; the subject "
                "does not judge environment rules itself",
                0.0, before_ref, after_ref,
            )
        payload = {
            "verifier_id": capability.verifier_id or self.descriptor.verifier_id,
            "status": outcome.status,
            "reason": outcome.reason,
            "reward": outcome.reward,
            "action_id": action_id,
            "action_type": capability.action_type,
            "mode": capability.mode,
            "executed": executed,
            "changed_fraction": None if measurement is None else measurement["changed_fraction"],
            "world_changed": None if measurement is None else measurement["world_changed"],
            "strictly_after": None if measurement is None else measurement["strictly_after"],
            "before_frame_id": None if terminal_frame is None else terminal_frame.frame_id,
            "after_frame_id": None if after_frame is None else after_frame.frame_id,
        }
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_continuation_verifier",
            payload=payload,
        )
        return payload

    def _wait_transition_worker(self) -> None:
        """Finish an in-flight transition before closing its durable stores."""
        with self._transition_state_lock:
            worker = self._transition_thread
        if worker is None:
            return
        worker.join(timeout=30.0)
        if worker.is_alive():
            raise RuntimeError("transition worker did not finish")
        self._drain_transition_result()

    def _final_checkpoint_evidence(self) -> dict[str, Any]:
        """Read-only evidence for the final subject checkpoint (no writes).

        Uses the strict read-only validation API
        (``SubjectStateStore.validate_readonly``): envelope, core snapshot and
        the declared archive of both slots are verified without creating,
        truncating or replacing anything.  It is taken after the forced final
        save, the checkpoint-worker stop and the core close, so the earlier
        full-chain audit (written before the final save) cannot substitute for
        it and no provenance method is assumed beyond this documented API.
        """
        store = SubjectStateStore(
            self.config.data_root / "subject" / "active.json",
            self.config.data_root / "subject" / "best-verified.json",
            read_only=True,
        )
        report = store.validate_readonly()

        def _slot(slot: Any) -> dict[str, Any]:
            payload = slot.to_dict()
            return {
                "status": payload["status"],
                "valid": bool(payload["valid"]),
                "exists": bool(payload["exists"]),
                "stable": bool(payload["stable"]),
                "generation": payload["generation"],
                "revision": payload["revision"],
                "archive": payload["archive"],
            }

        return {
            "schema": report.schema,
            "read_only": bool(report.read_only),
            "scope": report.scope,
            "load_would_restore": report.load_would_restore,
            # Factual: a missing best slot means no previous-best is retained
            # for this run, and nothing here claims otherwise.
            "previous_best_retained": bool(report.best.valid),
            "active": _slot(report.active),
            "best": _slot(report.best),
        }

    def shutdown(self, reason: str = "operator_stop") -> None:
        """Stop observers, settle pending predictions, checkpoint, and close."""
        if self._shutdown:
            return
        errors: list[BaseException] = []
        # Stop the continuous subject loop and wait for the in-flight cycle
        # before tearing down its organs/body or closing the ledger.
        runtime = self._continuous_runtime
        if runtime is not None:
            try:
                self.stop_subject(reason)
            except BaseException as exc:  # noqa: BLE001
                # T39：区分两种拒绝。循环**真的没停下来**（join 超时，或循环
                # 线程仍在运行）→ 原样硬拒绝：账本与身体保持打开，这次运行
                # 保持 unterminated，绝不写一个假干净的结束。
                loop_stopped = bool(runtime.join(0.0))
                if (isinstance(exc, TimeoutError) or not loop_stopped
                        or self._checkpoint_error is None):
                    self._shutdown = True
                    raise RuntimeError(
                        "production shutdown refused: the continuous subject loop "
                        f"did not stop ({type(exc).__name__}: {exc}); the ledger and "
                        "body were left open") from exc
                # 循环已停止，唯一拒绝的是（派生）检查点写入：把它如实记账后
                # **继续收尾**。写入失败不得放大成"运行无法结束、账本与身体留在
                # 打开状态"；run end 会带 clean=false 与这条错误，绝不假装干净。
                errors.append(exc)
                if self._last_checkpoint_write_failure is not None:
                    errors.append(RuntimeError(
                        "subject checkpoint write failed (bounded retries "
                        f"exhausted): {self._last_checkpoint_write_failure}"))
                # `stop_subject` was interrupted before its own terminal saves;
                # run the ones that do not depend on the dead checkpoint worker.
                try:
                    self._persist_drive_selection()
                except BaseException as inner:  # noqa: BLE001
                    errors.append(inner)
                try:
                    self._cognition.save_drive_graph()
                except BaseException as inner:  # noqa: BLE001
                    errors.append(inner)
        self._stop.set()
        try:
            self._wait_transition_worker()
        except BaseException as exc:
            errors.append(exc)
        # 生长线程先跑完已入队的轮次再退出：否则最后一次生长可能"提交了但没落盘"，
        # 或者判定记录写了一半。
        self._stop_dn_growth()
        if self.window is not None:
            try:
                current = self.window.action_lifecycle.current
                if current is not None and status_value(current.status) in (
                        self.descriptor.active_action_statuses):
                    released = self.window.action_lifecycle.release()
                    if released is not None:
                        self._record_lifecycle(released, "RELEASED", reason)
                self.visual_organ.detach()
                for spec in self.descriptor.organ_specs:
                    try:
                        self.organ_registry.detach(spec.organ_id, reason="production shutdown")
                    except (KeyError, ValueError):
                        pass
            except BaseException as exc:
                errors.append(exc)
        try:
            self._stop_audio_organs()
        except BaseException as exc:
            errors.append(exc)
        try:
            # The registry is the sole teardown authority.  This also closes
            # any future command-line, filesystem, or plugin organs attached
            # by the control plane without requiring a hard-coded list here.
            self.organ_registry.detach_all(reason="production shutdown")
        except BaseException as exc:
            errors.append(exc)
        if self.ledger is not None:
            try:
                for pending in tuple(self.ledger.get_pending()):
                    self.ledger.cancel_prediction(
                        prediction_id=pending.prediction_id,
                        reason=reason,
                        command_id=f"production:{self.config.session_id}:cancel:{pending.prediction_id}",
                        operation_id=f"production:{self.config.session_id}:shutdown:{pending.prediction_id}",
                    )
                    self.events.persist_system_event(
                        session_id=self.config.session_id,
                        environment_id=self.environment_id,
                        generation=self.config.generation,
                        source="production_shutdown",
                        payload={
                            "prediction_id": pending.prediction_id,
                            "trace_id": pending.trace_id,
                            "settlement_status": "CANCELLED",
                            "reason": reason,
                        },
                    )
                # Complete the last queued secondary snapshot before closing
                # the durable stores.  During the hot loop this work runs in
                # the dedicated flush worker so capture and analysis remain
                # independent of JSON/fsync latency.
                self._maybe_durable_flush(force=True)
                audit = FullChainAuditor().audit(
                    self.config.data_root, require_training_episode=False,
                    namespace=self.descriptor.ledger_namespace)
                audit_path = self.config.data_root / "reports" / "full-chain-audit.json"
                audit_path.parent.mkdir(parents=True, exist_ok=True)
                audit_path.write_text(json.dumps(audit.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            except BaseException as exc:
                errors.append(exc)
        self._stop_durable_flush_worker()
        if self.window is not None:
            try:
                self.window.close()
            except BaseException as exc:
                errors.append(exc)
        if self.governed_memory is not None:
            # T28：**关闭之前**把治理记忆归档声明快照下来。收尾时
            # `close_durable()` 会关闭归档句柄，若在那之后再取声明，检查点会
            # 把"已关闭"当成"没有归档"，重启时就没有可校验的归档头了。
            try:
                self._governed_memory_declaration = (
                    self.governed_memory.receipt_archive_declaration())
            except BaseException as exc:
                errors.append(exc)
            try:
                self.governed_memory.close_durable()
            except BaseException as exc:
                errors.append(exc)
        if self.ledger is not None:
            try:
                self.ledger.close()
            except BaseException as exc:
                errors.append(exc)
        try:
            # Even an observation-only or zero-step session records the live
            # subject identity and the learner snapshot already recovered from
            # disk.  This also refreshes metadata after a clean restart.  A
            # completed run promotes its newest verified generation here;
            # periodic checkpoints keep interruption recovery bounded without
            # serializing the full core on every transition.
            # T26：这里必须**等它真正落盘**（force），否则进程退出会丢掉最后一
            # 份检查点；等待时长如实计数。
            self._save_subject_state(verified=self._transition_count > 0, force=True)
        except BaseException as exc:
            errors.append(exc)
        try:
            self._stop_offload_thread()
        except BaseException as exc:
            errors.append(exc)
        try:
            self._stop_checkpoint_worker()
        except BaseException as exc:
            errors.append(exc)
        try:
            self._subject_core.close()
        except BaseException as exc:
            errors.append(exc)
        try:
            self.visual_organ.stop()
        except BaseException as exc:
            errors.append(exc)
        # -- run lifecycle fact: the end is written only here, after the forced
        # final checkpoint, the checkpoint worker and the core closed.  An
        # early refusal above (a continuous subject loop that did not stop)
        # raises before this point, so that run stays unterminated and can
        # never be read as clean.  A clean end additionally requires the final
        # active checkpoint to be strictly valid and stable; anything else is
        # recorded as a real shutdown failure, not merely noted.
        if self._run_start_event is not None and self._run_end_event is None:
            try:
                checkpoint_evidence = self._final_checkpoint_evidence()
            except BaseException as exc:
                checkpoint_evidence = {
                    "status": "unavailable",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(exc)
            active = checkpoint_evidence.get("active")
            best = checkpoint_evidence.get("best")
            checkpoint_clean = bool(
                checkpoint_evidence.get("read_only") is True
                and isinstance(active, Mapping) and active.get("valid") is True
                and active.get("stable") is True
                and isinstance(best, Mapping) and best.get("status") in {"valid", "missing"})
            if not checkpoint_clean:
                errors.append(RuntimeError(
                    "final subject checkpoint does not support a clean run end "
                    f"(active={active if isinstance(active, Mapping) else checkpoint_evidence}, "
                    f"best={best if isinstance(best, Mapping) else None})"))
            try:
                self._run_end_event = self.events.append_run_end(
                    run_id=self._run_id,
                    start_event_id=self._run_start_event.event_id,
                    source=EventStore.RUN_END_SOURCE,
                    teardown={
                        "clean": not errors,
                        "reason": reason,
                        "errors": [f"{type(item).__name__}: {item}" for item in errors],
                        "transitions": self._transition_count,
                        "checkpoint": checkpoint_evidence,
                        "previous_interrupted_declared": self._run_previous_interrupted,
                        "scope": ("lifecycle fact only; a declared clean teardown is "
                                  "evidence and not training admission or a learning claim"),
                    },
                )
            except BaseException as exc:
                errors.append(exc)
        self._shutdown = True
        if errors:
            raise RuntimeError(
                f"production shutdown failed: {type(errors[0]).__name__}: {errors[0]}"
            ) from errors[0]

    def _pump_window(self) -> None:
        root = getattr(self.window, "_root", None)
        if root is not None:
            # The attached visible body has no window-owned observation or
            # motion timers.  Flushing the complete Tk event queue here can
            # re-enter Configure/focus handlers and hold the interpreter lock
            # while the capture and analysis workers are running.  Idle tasks
            # are sufficient to present the already-rendered frame and keep
            # the real desktop capture cadence independent of training work.
            root.update_idletasks()

    def _handle_policy_decision(
        self,
        decision: ControllerDecisionView,
        sample: FrameSampleView,
        estimate: MotionEstimateView,
    ) -> None:
        persist_policy = self._should_persist_policy_event(decision, sample)
        # 候选动作评分链（T31）：这一次决策的评分记录随**既有**策略事件一起写盘。
        # 它只被读取，从不参与下面的任何分支。
        scoring = self._action_scoring_last
        if scoring is not None:
            scoring["decision_frame_id"] = sample.frame_id
        if decision.requested_action is None:
            if persist_policy:
                self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_policy",
                    payload={
                        "mode": "shadow" if self.config.shadow else "autonomous",
                        "action": None,
                        "confidence": decision.confidence,
                        "reason": decision.reason,
                        "frame_id": sample.frame_id,
                        "tracking_status": status_value(estimate.status),
                        "executed": False,
                        "candidate_action_scoring": scoring,
                    },
                    monotonic_ns=sample.mono_ns,
                )
            return
        if not decision.executed:
            self._shadow_decisions += 1
            if persist_policy:
                self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_policy",
                    payload={
                        "mode": "shadow" if self.config.shadow else "autonomous",
                        "action": decision.requested_action,
                        "confidence": decision.confidence,
                        "reason": decision.reason,
                        "frame_id": sample.frame_id,
                        "tracking_status": status_value(estimate.status),
                        "executed": False,
                        "candidate_action_scoring": scoring,
                    },
                    monotonic_ns=sample.mono_ns,
                )
            return
        lifecycle = decision.lifecycle
        if lifecycle is None:
            return
        action_name = str(decision.requested_action)
        intent_action_type, intent_parameters = self._resolve_input_intent(
            action_name, self._pending_decision_intent)
        self._pending_decision_intent = None
        # 规范核心动作必须在**授权之前**就从已声明的 canonical 映射
        # （`_core_bridge.action_domain`）确定：`action_name` 已由适配器
        # `canonical_action` 规范成串，是否属于声明的核心动作域是唯一判据，主体
        # 不猜任何环境（例如 numeric）规则。无法确定的动作**拒绝执行**，绝不在
        # 派发后补一条 postdict 预测，也绝不先记一条 executed=True 再拒绝。
        core_domain = self._core_bridge.action_domain
        canonical_action = action_name if action_name in core_domain else None
        if canonical_action is None:
            self._record_lifecycle(
                lifecycle, "REJECTED",
                f"action {action_name!r} is outside the declared core action domain")
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_action_denial",
                payload={
                    "schema": "production-action-denial-v1",
                    "action": action_name,
                    "action_id": lifecycle.action_id,
                    "action_type": intent_action_type,
                    "parameters": dict(intent_parameters),
                    "reason": "unknown_canonical_action",
                    "detail": (
                        "action is outside the declared core action domain; "
                        "refusing to dispatch or postdict a prediction"),
                    "declared_core_action_domain": list(core_domain),
                    "predicted": False,
                    "dispatched": False,
                    "episode_created": False,
                    "learning_credit": False,
                },
                monotonic_ns=sample.mono_ns,
            )
            if persist_policy:
                self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_policy",
                    payload={
                        "mode": "shadow" if self.config.shadow else "autonomous",
                        "action": action_name,
                        "action_id": lifecycle.action_id,
                        "confidence": decision.confidence,
                        "reason": "action is outside the declared core action domain",
                        "frame_id": sample.frame_id,
                        "tracking_status": status_value(estimate.status),
                        "executed": False,
                        "candidate_action_scoring": scoring,
                    },
                    monotonic_ns=sample.mono_ns,
                )
            return
        if persist_policy:
            self.events.persist_system_event(
                session_id=self.config.session_id, environment_id=self.environment_id,
                generation=self.config.generation, source="production_policy",
                payload={"mode": "shadow" if self.config.shadow else "autonomous",
                         "action": decision.requested_action, "confidence": decision.confidence,
                         "reason": decision.reason, "frame_id": sample.frame_id,
                         "tracking_status": status_value(estimate.status), "executed": True,
                         "candidate_id": getattr(self.policy, "candidate_id", None),
                         "candidate_action_scoring": scoring},
                monotonic_ns=sample.mono_ns,
            )
        spec = ActionSpec(
            action_id=lifecycle.action_id,
            action_type=intent_action_type,
            parameters=dict(intent_parameters),
            expected_effect={"transition": True},
            target_entity=self.window.title if self.window is not None else None,
            device_id=self.descriptor.input_device_id,
            window_id=self.window.title if self.window is not None else None,
            reversible=True,
            risk_level=RiskLevel.LOW,
            permission_level=PermissionLevel.P1,
        )
        authorization = self.action_gate.authorize_action(spec)
        authorization_record = self._action_authorization_record(
            action_name, lifecycle, spec, authorization, receipt=None)
        if authorization.verdict is not AuthorizationVerdict.GRANTED:
            self._record_lifecycle(lifecycle, "REJECTED", f"action gate: {authorization.verdict.value}")
            # T33：被拒绝也如实写一条同 schema 的授权事件（`granted=false`、没有回执）。
            # 拒绝**不**登记为"最近一次派发"，因此绝不会被归属到别的动作的转移上。
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_action_authorization",
                payload={
                    **authorization_record,
                    "requested_action": decision.requested_action,
                    "dispatched_action": None,
                    "confidence": decision.confidence,
                    "decision_reason": decision.reason,
                },
                monotonic_ns=sample.mono_ns,
            )
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_policy",
                payload={
                    "action": action_name,
                    "action_id": lifecycle.action_id,
                    "executed": False,
                    "reason": f"action gate: {authorization.verdict.value}",
                    # T33：被拒绝也如实记下**授权判定本身**（不含任何回执，因为
                    # 根本没有派发）：失败闭合的证据与成功路径用同一套字段。
                    "dispatch": authorization_record,
                },
                monotonic_ns=sample.mono_ns,
            )
            return
        input_spec = self.descriptor.organ(self.descriptor.input_organ_id)
        # 预测先于派发：授权已通过、规范动作已在授权前确定，而器官还没有收到任何
        # 输入。绑定到同一次 ActionSpec 的 `parameter_hash`，结算时据此核对
        # "预测与派发同参"。
        prediction_ready = self._ensure_prediction(
            lifecycle.action_id, canonical_action, estimate,
            action_type=intent_action_type, parameters=intent_parameters,
            authorization_hash=authorization.parameter_hash)
        bound_at_dispatch = self._prediction_binding() if prediction_ready else None
        # 同上：这一次派发的因果下界 = 派发前观察流的游标。
        self._record_dispatch_capture_cut(lifecycle.action_id)
        receipt = self.organ_registry.dispatch(
            input_spec.organ_id,
            lifecycle.action_id,
            intent_action_type,
            {**intent_parameters,
             "monotonic_ns": lifecycle.last_observed_mono_ns,
             "action_lifecycle_id": lifecycle.action_id},
            scope=input_spec.permission_scope,
        )
        accepted = receipt.dispatched
        if not accepted and prediction_ready:
            # 动作没能出门：这次预测没有任何后果，按失败闭合取消，绝不让它
            # 留在待结算集合里等待一个不会到来的转移。
            self._cancel_pending("action_dispatch_rejected")
        authorization_record = self._action_authorization_record(
            action_name, lifecycle, spec, authorization,
            receipt=receipt, organ_id=input_spec.organ_id)
        if bound_at_dispatch is not None:
            authorization_record["pre_dispatch_prediction"] = bound_at_dispatch
            if not accepted:
                authorization_record["pre_dispatch_prediction_cancelled"] = (
                    "action_dispatch_rejected")
        # T33：**每一次被派发接受的动作**压入 FIFO 队列，由它触发的那次转移结算时取走。
        # 这样即使同一个生命周期里动作名不变、或同一个动作先被身体拒绝后被接受，
        # 归属也不会错位（拒绝**不**入队：它不可能产生任何后果）。
        if accepted:
            authorization_record["dispatch_sequence"] = (
                self._action_authorization_sequence)
            self._action_authorization_sequence += 1
            self._pending_action_authorizations.append(authorization_record)
            if len(self._pending_action_authorizations) > 64:
                self._pending_action_authorizations.pop(0)
                self._action_authorization_dropped += 1
        # T33：这一次派发的授权判定 + 器官回执写进**既有**事件存储（沿用 T30 为
        # 续局授权建立的同一种做法）。它只记录事实：判定仍由 `ActionGate` 作出、
        # 派发仍由器官注册表执行，本事件不参与任何分支。
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action_authorization",
            payload={
                **authorization_record,
                "frame_id": sample.frame_id,
                "requested_action": decision.requested_action,
                "dispatched_action": action_name if accepted else None,
                "confidence": decision.confidence,
                "decision_reason": decision.reason,
            },
            monotonic_ns=sample.mono_ns,
        )
        self._record_lifecycle(lifecycle, "PENDING" if accepted else "REJECTED", lifecycle.decision_reason)
        if accepted:
            # 这一次派发的候选动作评分记录：只被保存，供该动作触发的转移事件引用。
            self._pending_action_scoring = scoring
            # 没有 post-dispatch fallback：无法在派发前从已声明映射确定规范动作的
            # 意图已在上面的 `unknown_canonical_action` 分支被拒绝执行，因此这里
            # 绝不会在动作已经派发之后才补记一条"预测"。

    @staticmethod
    def _action_authorization_record(
        action_name: str, lifecycle: ActionLifecycleView, spec: ActionSpec,
        authorization: AuthorizationResult, *, receipt: Any,
        organ_id: str | None = None,
    ) -> dict[str, Any]:
        """把一次派发的**授权判定与器官回执**如实记成一个记录（纯记录，不改行为）。

        T33：为什么必须有它——动作派发链的判定（`ActionGate` 的 verdict 与
        `parameter_hash`、器官注册表真正返回的回执）以前没有落在任何既有事件里，
        于是"这条动作真的过了门"只能靠代码阅读推断。这里只**把事实写下来**：
        授权判定仍然由 `ActionGate` 作出（一行未改），派发仍然由器官注册表执行
        （一行未改），本记录不参与 `_handle_policy_decision` 的任何分支。
        """
        return {
            "schema": "production-action-authorization-v1",
            "action": action_name,
            "action_id": lifecycle.action_id,
            "action_lifecycle_id": lifecycle.action_id,
            "action_type": spec.action_type,
            "target_device_id": spec.device_id,
            "permission_level": spec.permission_level.value
            if hasattr(spec.permission_level, "value") else str(spec.permission_level),
            "risk_level": spec.risk_level.value
            if hasattr(spec.risk_level, "value") else str(spec.risk_level),
            "verdict": authorization.verdict.value,
            "granted": authorization.verdict is AuthorizationVerdict.GRANTED,
            "parameter_hash": authorization.parameter_hash,
            "block_reason": (None if authorization.block_reason is None
                             else str(authorization.block_reason.name)),
            "block_details": authorization.block_details or None,
            "audit_seq": authorization.audit_seq,
            "organ_id": organ_id,
            "organ_receipt": (None if receipt is None else {
                "action_id": receipt.action_id,
                "dispatched": bool(receipt.dispatched),
                "reason": receipt.reason,
                "monotonic_ns": int(receipt.monotonic_ns),
            }),
        }

    def _action_authorization_for(
        self, action_id: str | None, action: str | None,
    ) -> dict[str, Any] | None:
        """取走本次转移**对应的那一次**授权记录（FIFO，动作 id 与动作名都要相符）。

        为什么用队列而不是"最近一次"：动作在同一个生命周期内变化时 `action_id` 不变
        （T30 语义），而且同一个动作可能先被身体拒绝、随后被接受（例如先请求一个方向、
        等朝向变了以后同一个请求才合法）。只记"最近一次"会把某次转移归属到别的动作、
        甚至归属到一次**被拒绝**的授权上——那样结算事件就会自相矛盾。队列给出 1:1 归属；
        找不到对应记录时返回 ``None``（如实表示"这条转移没有对应的授权记录"），
        **绝不**拿别人的记录顶替。
        """
        for index, record in enumerate(self._pending_action_authorizations):
            if record.get("__consumed__"):
                continue
            if action_id is not None and record.get("action_id") != action_id:
                continue
            # 生产策略路径的记录用 `action`（主体请求的动作名）；live 路径的记录用
            # `action_type`（可直接派发的 intent 类型）。两者指同一条派发，不能因为
            # 字段名不同就让 live 的转移永远匹配不到自己的授权记录。
            record_action = record.get("action")
            if record_action is None:
                record_action = record.get("action_type")
            if action is not None and record_action != action:
                continue
            record["__consumed__"] = True
            item = {key: value for key, value in record.items() if key != "__consumed__"}
            item["matches_transition"] = True
            del self._pending_action_authorizations[index]
            return item
        return None

    @staticmethod
    def _dispatch_execution_fact(
        authorization: Mapping[str, Any] | None,
    ) -> tuple[bool, str]:
        """这条转移的"动作是否真的被执行"事实（只读，失败闭合）。

        唯一被接受的事实来源是**这条转移自己的**授权记录里那份器官回执
        （``organ_receipt.dispatched``）：它是器官在真正受理这次输入后回填的，
        因此是"已派发且回执成功"的直接证据。两条派发路径写的是同一份回执：

        * 生产策略路径（``_handle_policy_decision``）与
        * live 意图路径（``_dispatch_live_intent``）

        都只在 ``receipt.dispatched`` 为真时才把记录压进同一个 FIFO，所以取到的
        记录里这份回执就是"这一次动作出了门"。

        拿不到记录（FIFO 里没有与动作生命周期 id / 动作名相符的记录、记录被容量
        上限挤掉、或该记录已被同一条动作的上一次转移取走）时，如实返回 ``False``
        与原因：**未证实已执行**。绝不从"有 episode"、验证结论或最近一次派发报告
        之类的东西反推，也绝不新造事实。
        """
        if authorization is None:
            return False, (
                "no dispatch authorization record is attributable to this transition "
                "(no pending organ receipt matches this action lifecycle id and action "
                "name); execution is treated as unproven")
        receipt = authorization.get("organ_receipt")
        if not isinstance(receipt, Mapping):
            return False, (
                "the attributable authorization record carries no organ receipt "
                f"(organ={authorization.get('organ_id')!r}); execution is treated as "
                "unproven")
        dispatched = receipt.get("dispatched")
        if dispatched is True:
            return True, (
                "organ receipt for this dispatch reports dispatched=True "
                f"(organ={authorization.get('organ_id')!r}, "
                f"reason={receipt.get('reason')!r})")
        return False, (
            f"organ receipt for this dispatch reports dispatched={dispatched!r} "
            f"(reason={receipt.get('reason')!r}); execution is treated as unproven")


    def _should_persist_policy_event(
        self, decision: ControllerDecisionView, sample: FrameSampleView,
    ) -> bool:
        """Bound synchronous policy journaling while retaining every decision in memory."""
        key = (decision.requested_action, decision.executed, decision.reason)
        if key != self._last_policy_event_key or sample.mono_ns - self._last_policy_event_ns >= 250_000_000:
            self._last_policy_event_key = key
            self._last_policy_event_ns = sample.mono_ns
            return True
        return False

    def _record_lifecycle(self, lifecycle: ActionLifecycleView, status: str, reason: str) -> None:
        recorder = getattr(self.window, "recorder", None)
        if recorder is not None and recorder.active:
            recorder.record_action_lifecycle(
                action_id=lifecycle.action_id,
                direction=lifecycle.requested_action,
                status=status,
                mono_ns=lifecycle.last_observed_mono_ns,
                reason=reason,
            )

    @staticmethod
    def _p1_observation(estimate: MotionEstimateView | None) -> tuple[float]:
        return (float(estimate.changed_fraction),) if estimate is not None else (0.0,)

    def _cancel_pending(self, reason: str) -> None:
        if self._pending is None or self.ledger is None:
            return
        identity = self._pending
        self.ledger.cancel_prediction(
            prediction_id=identity.prediction_id,
            reason=reason,
            command_id=f"production:{self.config.session_id}:cancel:{identity.prediction_id}",
            operation_id=f"production:{self.config.session_id}:cancel-op:{identity.action_id}",
        )
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_prediction_cancel",
            payload={
                "prediction_id": identity.prediction_id,
                "subject_prediction_id": self._subject_boundary.prediction_id(
                    ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id),
                "trace_id": identity.trace_id,
                "action_id": identity.action_id,
                "reason": reason,
            },
        )
        self._subject_boundary.record(
            event="cancelled", environment_id=self.environment_id,
            session_id=self.config.session_id, generation_id=self.config.generation,
            ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id,
            trace_id=identity.trace_id, lifecycle_state="CANCELLED",
            refs={"reason": reason},
        )
        self._pending = None

    def _expire_pending(self, reason: str) -> bool:
        """Resolve a dispatched prediction whose effect window elapsed.

        The action was really dispatched, but no causal transition was observed
        inside the effect window, so there is **no measured consequence**.  The
        pending prediction is settled as ``EXPIRED`` (a no-credit terminal
        state) rather than cancelled, failed, or rewarded.  Returns ``True``
        when a pending prediction was resolved.
        """
        if self._pending is None or self.ledger is None:
            return False
        identity = self._pending
        self.ledger.expire_prediction(
            prediction_id=identity.prediction_id,
            reason=reason,
            command_id=(
                f"production:{self.config.session_id}:expire:{identity.prediction_id}"),
            operation_id=(
                f"production:{self.config.session_id}:expire-op:{identity.action_id}"),
        )
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_prediction_expiry",
            payload={
                "prediction_id": identity.prediction_id,
                "subject_prediction_id": self._subject_boundary.prediction_id(
                    ledger_id=self.ledger.ledger_id,
                    prediction_id=identity.prediction_id),
                "trace_id": identity.trace_id,
                "action_id": identity.action_id,
                "reason": reason,
                "outcome": "UNKNOWN",
                "learning_credit": False,
            },
        )
        self._subject_boundary.record(
            event="expired", environment_id=self.environment_id,
            session_id=self.config.session_id, generation_id=self.config.generation,
            ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id,
            trace_id=identity.trace_id, lifecycle_state="EXPIRED",
            refs={"reason": reason},
        )
        self._pending = None
        return True

    def _ensure_prediction(
        self,
        action_id: str,
        action_name: str,
        estimate: MotionEstimateView | None,
        *,
        action_type: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        authorization_hash: str | None = None,
    ) -> bool:
        """Issue the P1 prediction for ``action_id`` if none is pending.

        ``action_name`` must be a name in the core action domain (the index the
        adaptive core and ledger understand).  ``action_type`` / ``parameters``
        are the exact subject intent that is (or is about to be) dispatched and
        are recorded so settlement can prove it was bound to the same action.

        Returns True when a prediction for this action is pending after the
        call (fresh issue or an existing matching one), False only when nothing
        could be issued.
        """
        assert self.ledger is not None
        if self._pending is not None and self._pending.action_id != action_id:
            self._cancel_pending("action_lifecycle_changed")
        if self._pending is not None:
            return True
        action_index = self._core_bridge.action_domain.index(action_name)
        bound_type = str(action_type) if action_type is not None else str(action_name)
        bound_parameters = dict(parameters) if isinstance(parameters, Mapping) else {}
        action_parameters_hash = action_digest_of(bound_type, bound_parameters)
        self._prediction_attempt += 1
        # Keep the lifecycle action identity stable while making the durable
        # command identity unique for a later, genuinely new attempt.  Held
        # perceptions must not cancel and re-issue the same prediction.
        command_id = f"production:{self.config.session_id}:prediction:{action_id}:{self._prediction_attempt}"
        operation_id = f"production:{self.config.session_id}:issue:{action_id}:{self._prediction_attempt}"
        prediction: PredictionView = self.ledger.issue_prediction(
            self._p1_observation(estimate),
            action=action_index,
            decision="PREDICT",
            command_id=command_id,
            operation_id=operation_id,
        )
        self._pending = PredictionIdentity(
            prediction_id=prediction.prediction_id,
            trace_id=prediction.trace_id,
            action_id=action_id,
            command_id=command_id,
            operation_id=operation_id,
            action_type=bound_type,
            action_parameters_hash=action_parameters_hash,
            authorization_hash=authorization_hash,
        )
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_p1_prediction",
            payload={
                "prediction_id": prediction.prediction_id,
                "subject_prediction_id": self._subject_boundary.prediction_id(
                    ledger_id=self.ledger.ledger_id, prediction_id=prediction.prediction_id),
                "trace_id": prediction.trace_id,
                "action_id": action_id,
                "action": action_name,
                # The exact dispatched intent the prediction is bound to.
                "action_type": bound_type,
                "action_parameters_hash": action_parameters_hash,
                "authorization_hash": authorization_hash,
                "command_id": command_id,
                "operation_id": operation_id,
            },
        )
        self._subject_boundary.record(
            event="issued", environment_id=self.environment_id,
            session_id=self.config.session_id, generation_id=self.config.generation,
            ledger_id=self.ledger.ledger_id, prediction_id=prediction.prediction_id,
            trace_id=prediction.trace_id, lifecycle_state=prediction.entry.lifecycle_state.value,
            ledger_sequence=prediction.state.ledger_sequence,
            refs={"action_id": action_id, "action": action_name,
                  "action_type": bound_type,
                  "action_parameters_hash": action_parameters_hash},
        )
        self._maybe_durable_flush()
        return True

    def _prediction_binding(self) -> dict[str, Any]:
        """Read-only view of the pending prediction's action binding.

        Used to stamp the authorization record of the action that is being
        dispatched: if the prediction was issued before the dispatch, the
        authorization record itself carries the prediction id and the same
        parameter hash, so "prediction before dispatch, same action" is a
        durable fact rather than a code-reading inference.
        """
        identity = self._pending
        if identity is None:
            return {
                "prediction_id": None,
                "prediction_action_type": None,
                "prediction_action_parameters_hash": None,
                "prediction_authorization_hash": None,
            }
        return {
            "prediction_id": identity.prediction_id,
            "prediction_action_type": identity.action_type,
            "prediction_action_parameters_hash": identity.action_parameters_hash,
            "prediction_authorization_hash": identity.authorization_hash,
        }

    def _causal_clock_ns(self, floor_ns: int = 0) -> int:
        """返回本运行时写入事件所用的下一个严格单调时间戳。

        `time.monotonic_ns()` 在 Windows 上就是 `GetTickCount64()`：量化步长
        1ms（本机实测），且高负载下会成段停滞（本机实测最长 14.8ms 读数完全
        不变）。帧生产者为了让帧键严格递增，写入的是
        ``max(上一帧 + 1, 时钟读数)``，因此同一个时钟读数内产生的第 2 帧起，
        帧时间戳比时钟本身大若干纳秒。

        运行时自己写入的事件如果直接取原始时钟读数，就可能小于刚刚记录的帧
        键——两条证据的时间戳来自两个不可比的键，因果顺序断言会（正确地）
        拒绝这条证据链。这里让运行时事件与帧键共用同一条严格单调链：先取
        真实时钟，再保证严格大于链上已出现的键（``floor_ns``，即刚观察到的
        帧时间戳）。抬升幅度受帧生产者自身合成步长限制（纳秒级，远小于 1ms
        的时钟量化），它只决定事件在因果链上的次序，不改变任何观测时间。
        """
        now = time.monotonic_ns()
        candidate = floor_ns + 1 if floor_ns >= now else now
        if candidate <= self._causal_chain_mono_ns:
            candidate = self._causal_chain_mono_ns + 1
        self._causal_chain_mono_ns = candidate
        return candidate

    def _resolve_transition_intent(
        self, transition: BodyTransition,
        action_type: str | None, parameters: Mapping[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        """这条转移的完整动作意图（显式传入优先，否则取已解析意图，最后动作名）。

        绝不伪造参数：没有声明就返回空参数集，由声明编码合同决定是否拒绝。
        """
        if action_type is not None:
            return (str(action_type),
                    dict(parameters) if isinstance(parameters, Mapping) else {})
        resolved = self._resolved_input_intents.get(str(transition.effective_action))
        if resolved is not None:
            return (str(resolved[0]), dict(resolved[1]))
        return (str(transition.effective_action), {})

    def _learning_admission_declaration(self, *, observation_changed: bool) -> dict[str, Any]:
        """This run's learning-admission declaration for one settled episode.

        Generated strictly **before** the action and independent-verification
        events are persisted, so the declaration is part of the canonical event
        content rather than a post-hoc annotation.  It binds the run id minted
        at boot, the run's learning gate and the real ``observation.changed``
        flag; ``admission_hash`` covers exactly those fields (no volatile data:
        no clock, pid, event id or counter).  Without a boot run boundary the
        declaration is refused -- nothing is guessed.
        """
        run_id = self._run_id
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(
                "learning admission: no run boundary exists; refusing to declare "
                "a settled episode without the run_id minted at boot")
        declaration: dict[str, Any] = {
            "schema": ADMISSION_SCHEMA,
            "run_id": run_id,
            "learning_enabled": bool(self.cognition.learning_enabled),
            "observation_changed": bool(observation_changed),
        }
        declaration["admission_hash"] = canonical_digest(declaration)
        return declaration

    # -- one admission criterion, shared by every consumer --------------------
    def _learning_gate_open(self) -> bool:
        """The unified learning gate (see :func:`_learning_gate_enabled`)."""
        return _learning_gate_enabled(self)

    def _verified_run_bindings(self) -> tuple[dict[str, tuple[str, str]], bool]:
        """Verified run-lifecycle bindings: ``run_id -> (session, environment)``.

        Re-read from the durable chain on every call; a chain that does not
        verify yields ``({}, False)`` so every declared episode is refused
        instead of being bound to an unverified run.
        """
        try:
            records = self.events.verify_run_lifecycle()
        except RuntimeError:
            return {}, False
        return ({
            record.run_id: (record.start_event.session_id,
                            record.start_event.environment_id)
            for record in records
        }, True)

    def _admission_resolver(self, *,
                            current_run_id: str | None) -> EpisodeAdmissionResolver:
        return EpisodeAdmissionResolver(
            assembler=self.assembler,
            run_bindings=self._admission_run_bindings,
            run_chain_verified=self._admission_chain_verified,
            current_run_id=current_run_id)

    def _load_canonical_event(self, event_id: Any) -> CanonicalEvent | None:
        """Reload one canonical event file with its content hash re-verified.

        Read-only: a missing, non-canonical, hash-mismatching or *unsafe*
        reference returns ``None`` (the admission resolver then refuses that
        episode's chain as unavailable).  Nothing is repaired or invented here.

        An episode reference must be a single-file basename: separators,
        absolute paths, parent references and empty/dot names are refused before
        touching the filesystem, so a crafted episode manifest can never make
        recovery read (or credit) an event file outside the event root.  The
        loaded document must also declare exactly the requested ``event_id``.
        """
        if not isinstance(event_id, str) or not event_id:
            return None
        if Path(event_id).name != event_id or event_id in {".", ".."}:
            return None
        path = self.events.event_root / f"{event_id}.json"
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(document, Mapping):
            return None
        if document.get("event_id") != event_id or path.stem != event_id:
            return None
        stored_hash = document.get("content_hash")
        data = dict(document)
        data.pop("content_hash", None)
        try:
            event = CanonicalEvent.from_dict(data)
        except (TypeError, ValueError):
            return None
        if stored_hash != event.content_hash:
            return None
        if event.artifact is not None and not Path(event.artifact.path).exists():
            return None
        return event

    def _load_episode_events(
        self, episode: LearningEpisode,
    ) -> tuple[CanonicalEvent | None, ...]:
        return (
            self._load_canonical_event(episode.before_event_id),
            self._load_canonical_event(episode.action_event_id),
            self._load_canonical_event(episode.after_event_id),
            self._load_canonical_event(episode.verification_event_id),
        )

    def _recover_learner_admissions(self) -> dict[str, Any]:
        """Constructor learner recovery under the one admission criterion.

        Refusals are counted and kept for the report; they are never ingested
        into the learner and never deleted from the durable repository.  Legacy
        episodes (no declaration on either half) keep their historical credit
        and are explicitly marked legacy.
        """
        bindings, chain_verified = self._verified_run_bindings()
        self._admission_run_bindings = dict(bindings)
        self._admission_chain_verified = bool(chain_verified)
        resolver = self._admission_resolver(current_run_id=None)
        admitted = refused = legacy = 0
        for episode in self.episodes.load_all():
            decision = resolver.resolve(episode, self._load_episode_events(episode))
            if decision.decision == "refused":
                refused += 1
                continue
            self.learner.ingest(episode)
            if decision.legacy:
                legacy += 1
            else:
                admitted += 1
        self._admission_recovery_report = {
            # The chain is a precondition of the whole recovery: when it does not
            # verify, the run never claims a READY/verified admission pass.
            "status": "READY" if chain_verified else "BLOCKED",
            "run_chain_verified": bool(chain_verified),
            "admitted": admitted,
            "refused": refused,
            "legacy": legacy,
            "reason": (None if chain_verified else
                       "the verified run-lifecycle chain is unavailable: every "
                       "declared episode is refused; legacy history keeps only "
                       "its own old credit"),
            # The constructor's own recovery is a read: it decides credit from
            # durable declarations, it never rewrites the learner history.
            "admission": "run-bound declaration pair, verified against the run chain",
        }
        return self._admission_recovery_report

    # -- 共享修复链（与旧桌面路径同一组件，本轮修复③） ------------------------
    def _target_identity_resolution(self) -> TargetIdentityResolution:
        """This body's **declared** target identity (one expression, one cache).

        Read from the descriptor's own organ ``target_scope`` -- the same facts
        the real-machine authorization matching reads -- never from a frame id,
        a window title, a transport label or a caller-supplied string.  The
        resolution is computed once per runtime because the declaration is
        fixed for the run; it is deterministic and reproducible.
        """
        resolved = getattr(self, "_target_identity", None)
        if resolved is None:
            resolved = descriptor_target_identity(self.descriptor)
            self._target_identity = resolved
            self._record_target_identity_boundary(resolved)
        return resolved

    def _declared_target_identity(self) -> str:
        """The declared identity, or the explicit undeclared marker."""
        return self._target_identity_resolution().target_id

    def _record_target_identity_boundary(
        self, resolution: TargetIdentityResolution,
    ) -> None:
        """Report an undeclared target once, in the existing event stream.

        A body whose declaration cannot determine a stable target identity
        keeps running (observation, action and settlement are unaffected), but
        its evidence carries the undeclared marker and can never establish
        cross-target evidence.  Writing the stable reason once means a real run
        answers "why is this evidence not cross-target" from its own data root
        instead of leaving a constant-looking value unexplained.
        """
        if resolution.declared or getattr(self, "_target_identity_reported", False):
            return
        events = getattr(self, "events", None)
        persist = getattr(events, "persist_system_event", None)
        if not callable(persist):
            return
        self._target_identity_reported = True
        try:
            persist(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_target_identity",
                payload={
                    "status": "UNDECLARED",
                    "target_id": resolution.target_id,
                    "reason_code": resolution.reason_code,
                    "detail": resolution.detail,
                    "declared_target_scope": {
                        key: value
                        for key, value in self.descriptor.organ(
                            self.descriptor.input_organ_id).target_scope.items()
                        if key != "window_title"},
                    "diagnostic": (
                        "the run-level declaration names a per-observation "
                        "partition domain; each observation carries its own "
                        "declared partition identity and evidence is recorded "
                        "under that identity, so no run-level identity is "
                        "fabricated"
                        if resolution.reason_code
                        == UNDECLARED_REASON_SEGMENT_NEEDS_PARTITION else
                        "the body's declaration cannot determine a stable target "
                        "identity; evidence is recorded as an undeclared target "
                        "and is excluded from every cross-target comparison "
                        "(no constant identity is fabricated)"),
                })
        except Exception:  # noqa: BLE001 - audit wiring must not kill the loop
            pass

    @staticmethod
    def _frame_carried_target_id(frame: Any) -> str:
        """The identity the frame itself carries, when it is a **declared** one.

        A body that declares per-observation targets (a read-only source whose
        declared partition manifest maps the reading position to a partition
        identity) stamps that identity on each captured frame.  Only an
        identity this contract can re-derive from its own declaration counts
        (``is_canonical_declared_target_identity``): a transport label, a frame
        id, the undeclared marker or any caller-supplied string is not an
        identity and never becomes one here.  An empty/foreign value falls back
        to the run-level declaration (the pre-existing behavior).
        """
        carried = getattr(frame, "target_id", "")
        return carried if is_canonical_declared_target_identity(carried) else ""

    def _frame_target_id(self, frame: Any) -> str:
        """The target identity production records durably and compares against.

        One expression for both writers -- the durable evidence-pool entry and
        the repair chain's current target -- so "different target" is compared
        against exactly the identity that was stored.  When the observed frame
        carries a **declared** per-observation identity, that is the answer
        (the body's own declaration named the partition this observation
        belongs to); otherwise the run-level declaration is the answer.  The
        frame's transport ``source``, a frame id string and any caller-supplied
        value are not identities.  When nothing declares a determinable target
        the answer is the explicit undeclared marker (and a stable reason in
        the event stream), never a constant that could look like a real target.
        """
        carried = self._frame_carried_target_id(frame)
        return carried or self._declared_target_identity()

    def _declared_target_frame(self, frame: FramePacket) -> FramePacket:
        """Re-wrap one observed frame so it carries the declared target identity.

        A frame that already carries a **declared** identity (a body that
        declares per-observation partitions) is returned unchanged: re-wrapping
        it with a run-level value would replace a real declaration with the
        undeclared marker.  Frames produced by the body's own capture carry no
        target; stamping them here (once, at the evidence boundary) means the
        durable frame event and the evidence-pool entry name the same declared
        target.  The already-frozen pixel buffer is reused, never copied.
        """
        if self._frame_carried_target_id(frame):
            return frame
        identity = self._declared_target_identity()
        if getattr(frame, "target_id", "") == identity:
            return frame
        try:
            return FramePacket.from_frozen_pixels(
                frame_id=frame.frame_id, mono_ns=frame.mono_ns,
                pixels=frame.pixels, source=frame.source,
                color_order=frame.color_order, target_id=identity,
                # Re-wrapping must not drop the transport's arrival sequence:
                # the body's causal verifier reads it from this exact packet.
                sequence=getattr(frame, "sequence", None),
                # Re-wrapping must not relabel the payload either: a declared
                # non-image payload keeps its own kind verbatim.
                payload_kind=str(getattr(frame, "payload_kind", "bgra-image")))
        except (AttributeError, TypeError, ValueError):
            # The packet cannot carry the identity (a duck-typed frame without a
            # frozen buffer).  That is not fatal: the identity used for evidence
            # and comparison is derived from the declaration, never from the
            # packet, so nothing is fabricated and nothing is guessed.
            return frame

    def _repair_learning_chain(self) -> Any:
        """The shared repair chain bound to production's own durable evidence.

        Deliberately the **same** `RepairLearningChain` object the legacy
        desktop host uses (unified-contract law): one implementation of
        `read_attribution → propose_repair → validate_repair → apply`, one
        grouping rule, one set of stable stage reasons.
        """
        from xiaomeng.runtime.lifecycle import RepairLearningChain

        chain = self._repair_chain
        if chain is None:
            chain = RepairLearningChain(
                core=self._subject_core,
                # 生产自己的**耐久**证据池（`learning_evidence/transition_evidence.jsonl`
                # 的同一个对象视图），不是任何替身或第二套账本。
                evidence_pool=self._cognition.evidence_view,
                emit=self._record_repair_stage,
                # 动作序号只在同一**环境声明**下可比：跨环境的记录不得进入同一个
                # 动作池（这是收窄，不是放宽）。
                pool_scope={"environment_id": self.environment_id},
            )
            self._repair_chain = chain
        return chain

    def _record_repair_stage(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Write one repair-chain stage into production's existing event store."""
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source=PRODUCTION_LEARNING_LOOP_SOURCE,
            payload={
                "schema": PRODUCTION_LEARNING_LOOP_SCHEMA,
                "evidence_basis": PRODUCTION_REPAIR_EVIDENCE_BASIS,
                **dict(payload),
            })

    def _close_repair_learning_loop(
        self, *, episode: Any, core_transition: Any, transition: Any,
        before_frame: Any, parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Attempt the shared repair chain on one settled production transition.

        Where this runs (and why): the production settlement path has just
        produced the causal identity of this cycle -- the core prediction, its
        ALIGNED error field, the ACTION-layer fact from the organ receipt and the
        persisted episode.  The chain is called **before** this transition is
        appended to the evidence pool, exactly like the lifecycle host, so the
        support transition can never also appear in a holdout group.

        Gates (unchanged meanings): the unified phase gate and the error-feedback
        switch are the same door DN growth walks through (`_dn_growth_cycle`); a
        held-out run executes no stage of this chain at all, and an explicit
        frozen-arm run (``error_feedback_enabled=False``) consumes no error --
        promotion here *is* an error-consuming update. Nothing bypasses them.

        Evidence basis: this chain consumes prediction-error **experience**, the
        same status-independent rule the DN growth evidence already declares
        (`_dn_evidence_admits_episode`): a real settled transition with an
        ALIGNED error field, a RESOLVED PREDICTION attribution and a complete
        ledger fact is real experience whether the environment's consequence
        verdict was VERIFIED, INCONCLUSIVE or FAILED.  Capability credit,
        ``task_learning_verified`` and every acceptance gate keep their own
        conditions (the admission resolver, untouched); promotion still requires
        surviving all five real evidence groups and the hard-negative gate.

        Every conclusion is written into the existing event stream
        (`production_learning_loop`), so a real run answers "which step, why"
        directly from its own data root.
        """
        if not self._learning_gate_open() or not self._error_feedback_enabled:
            # 统一门关闭（heldout 阶段）/误差反馈被显式关闭：整条链不执行——不提议、
            # 不判定、不落成，也不写任何"跳过"事件（冻结运行不产生学习事件）。
            return
        if episode is None or core_transition is None:
            return
        effective_action = str(getattr(transition, "effective_action", "") or "")
        action_index = self._core_action_ordinal(effective_action)
        resolution = self._target_identity_resolution()
        target_id = self._frame_target_id(before_frame)
        if (is_canonical_declared_target_identity(target_id)
                and target_id != resolution.target_id):
            # 观察帧带来了身体自己声明的**逐观察**身份（声明的源分区域）：这是
            # 这一刻真实生效的目标身份，运行级身份在它面前不是"未声明原因"。
            identity_reason: str | None = None
            identity_detail = (
                "the observed frame carries the body's own declared "
                "per-observation target identity")
        else:
            # 身份本身没定下来时（身体只声明了标题等），把**稳定原因**一起写进
            # 既有事件流：跨目标证据的不可能在数据根里可读，而不是一个常量。
            identity_reason = resolution.reason_code
            identity_detail = resolution.detail
        base = {
            "episode_id": getattr(episode, "episode_id", None),
            "prediction_id": getattr(core_transition, "prediction_id", None),
            "action_index": action_index,
            "action_type": effective_action,
            "target_id": target_id,
            "target_identity_reason": identity_reason,
            "target_identity_detail": identity_detail,
            "verification_status": getattr(episode, "verification_status", None),
        }
        if action_index is None:
            # 核心动作域无法表达这个动作：没有可用的动作序号就没有"同一动作池"，
            # 如实记录这次拒绝，绝不用桶/哈希顶替动作身份。
            self._record_repair_stage("repair_action_unexpressible", {
                **base, "stage": "REPAIR_DECLINED",
                "reason_code": "action-outside-core-domain",
                "detail": ("the effective action is outside the declared core "
                           "action domain; no ordinal and no action pool can be "
                           "built without fabricating an action identity")})
            return
        try:
            outcome = self._repair_learning_chain().close(
                episode=episode,
                action_index=action_index,
                before_observation=core_transition.before,
                after_observation=core_transition.after,
                prediction_id=core_transition.prediction_id,
                target_id=target_id,
                action_key=self._live_action_identity_key(
                    str(getattr(transition, "effective_action", "") or ""),
                    parameters),
            )
        except Exception as exc:  # noqa: BLE001 - 失败闭合：主体照常运行
            self._repair_chain_errors.append(
                f"{type(exc).__name__}: {exc}")
            del self._repair_chain_errors[:-16]
            try:
                self._record_repair_stage("repair_failed_closed", {
                    **base, "stage": "FAILED_CLOSED",
                    "reason_code": "chain-exception",
                    "detail": f"{type(exc).__name__}: {exc}"})
            except Exception:  # noqa: BLE001 - 审计写入失败不得拖垮结算
                pass
            return
        if outcome.stage == "LEARNED":
            # 只有核心自己判定 VALIDATED 并真的落成候选才计数（不是 credit）。
            self._repair_chain_candidates_grown += 1

    def _process_transition(
        self,
        transition: BodyTransition,
        *,
        before_frame: FramePacket | None = None,
        display_refreshed: bool = False,
        action_type: str | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> LearningEpisode | None:
        """结算一次转移；证据链不完整（无可用动作后观察）时返回 None。"""
        assert self.ledger is not None and self.window is not None
        # 本周期身体声明的验证元数据从这里开始重新收集：上一个周期的记录绝不
        # 能被这个周期读到（宁可为空，也不复用一条过时的声明）。
        self._last_environment_verification = {}
        transition_action_type, transition_parameters = self._resolve_transition_intent(
            transition, action_type, parameters)
        before_frame = before_frame or (
            self._packet_from_sample(self._last_frame) if self._last_frame is not None else self.window.capture()
        )
        # 观测帧携带身体**声明**的目标身份：证据池条目、修复链当前目标与
        # Drive 的 env_gap 读的都是这一个身份（不是传输标签、不是帧 id）。
        before_frame = self._declared_target_frame(before_frame)
        if not display_refreshed:
            refresh = getattr(self.window, "refresh_display", None)
            if callable(refresh):
                refresh()
        # 等待窗口按**当前声明**刷新（描述符的移动周期 + 观察器自己声明的活跃
        # 节奏 + 配置声明的观察目标）：观察器降档后窗口必须跟着变长，否则
        # "动作后观察"会继续按降档前的短窗口结束。
        self._refresh_effect_wait_ns()
        # 因果下界取**这次派发的游标**（派发那一刻身体已经交出的最新一帧），
        # 不是本运行时缓存的动作前帧：后者可能比派发更新（文字流被读前进）或与
        # 派发毫无先后关系。拿不到该次派发的游标时如实为 None（沿用既有判据）。
        with _phase_span(self, "settle.after_observation"):
            observation = self._observed_after_frame(
                before_frame, dispatch_cursor=self._dispatch_cursor_for(transition))
        before_ns = before_frame.mono_ns
        if self._pending is None:
            # "没有请求动作时算哪个动作"由适配器在 `effective_action` 里给出：
            # 主体不认识环境原生状态（例如引擎里的当前朝向）。
            # 这是**派发后兜底**：把这条转移已解析出的完整参数意图绑进预测，绝不
            # 只绑动作名（那会伪造一个与真实参数不同的"同参"预测）；拿不到参数时
            # 绑定的就是空参数集，如实如此。
            self._ensure_prediction(
                transition.action_lifecycle_id or f"transition-{transition.transition_id[:16]}",
                transition.effective_action,
                None,
                action_type=transition_action_type,
                parameters=transition_parameters,
            )
        assert self._pending is not None
        identity = self._pending
        if observation.frame is None:
            if observation.new_frame_seen:
                # 不变量：等待期内核验到过新帧时，`_observed_after_frame` 必须
                # 返回那帧（未变化路径）。这里绝不允许把"有新帧但没变化"当成
                # "没有观察"——那会作废本来可以结算的经历。
                raise RuntimeError(
                    "after-observation invariant violated: a new frame was observed "
                    f"({observation.frames_seen} frame(s)) but the observation reports "
                    "no usable frame")
            # 器官级：推导出的等待窗口已经等满、且窗口内确实没有任何新帧，
            # 连"动作后看了一眼"都不成立，因此没有可用的动作后证据，也不生成
            # 学习 episode。窗口长度与"等到过第几帧"都记进既有事件，使
            # "窗口太短"与"观察流真的没动"以后可以一眼分开。
            return self._process_unobserved_transition(
                transition, before_frame, observation, identity)
        # 这里是真实捕获的、严格晚于动作前帧的一帧（可能"未变化"）。
        # 时间戳来自真实捕获，不再用 before_ns + 2 人为抬高。
        # 动作后帧同样携带身体声明的目标身份（帧证据与证据池同一个身份）。
        after_frame = self._declared_target_frame(observation.frame)
        after_ns = after_frame.mono_ns
        action_ns = before_ns + 1
        # 运行绑定的学习准入声明：在动作/验证事件持久化**之前**生成，因此它被
        # 规范事件哈希覆盖，并原样写入两个事件（同一声明、同一哈希）。冻结运行
        # 同样声明（learning_enabled=False），只是永远不能据此准入。
        admission_declaration = self._learning_admission_declaration(
            observation_changed=observation.changed)
        # Transition settlement performs several synchronous, Python-heavy
        # evidence operations.  Yield between stages so the independent
        # capture and analysis workers keep their real-time cadence while the
        # causal chain remains fully serialized and durable.
        time.sleep(0)
        with _phase_span(self, "settle.frame_events"):
            before = self.events.persist_frame_event(
                frame=before_frame,
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_observer_before",
                monotonic_ns=before_ns,
            )
        time.sleep(0)
        action_event = self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action",
            payload={
                "action_id": transition.action_lifecycle_id or identity.action_id,
                "action": transition.action,
                "effective_action": transition.effective_action,
                # 参数级意图也写进既有动作事件：重启后的生长证据恢复据此重建
                # `(action_type, parameters)`（而不是从动作名猜参数），并用
                # `action_parameters_hash` 独立核验身份未被改写。
                "action_type": transition_action_type,
                "action_parameters": dict(transition_parameters),
                "action_parameters_hash": action_digest_of(
                    transition_action_type, transition_parameters),
                "prediction_id": identity.prediction_id,
                "trace_id": identity.trace_id,
                "transition_hash": transition.transition_id,
                "frame_ids": list(transition.frame_ids),
                # 运行绑定的学习准入声明：与验证事件上的是同一声明（同一哈希），
                # 在事件持久化之前生成，因此被规范事件哈希覆盖。
                "learning_admission": dict(admission_declaration),
            },
            monotonic_ns=action_ns,
        )
        with _phase_span(self, "settle.frame_events"):
            after = self.events.persist_frame_event(
                frame=after_frame,
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_observer_after",
                monotonic_ns=after_ns,
            )
        time.sleep(0)
        # 独立验证**规则**在适配器一侧；主体核心只接收验证结果。适配器没有
        # 提供验证器时失败闭合为 INCONCLUSIVE（如实记录理由），绝不替它判定。
        body_verify = getattr(self.window, "verify_transition", None)
        environment_evidence_refs: list[str] = []
        environment_verification: dict[str, Any] = {}
        environment_verification_downgraded = False
        if callable(body_verify):
            with _phase_span(self, "settle.verify"):
                evidence = body_verify(transition, before=before_frame, after=after_frame)
                if not isinstance(evidence, TransitionEvidence):
                    raise TypeError("body.verify_transition must return a TransitionEvidence")
                # 环境侧的证据引用与验证元数据在**这里**跨过边界（转成
                # VerificationOutcome 之前）：判定语义、门与结算一行未改，只是不再
                # 把"这条判定凭什么成立"的事实丢掉。
                environment_evidence_refs = [str(ref) for ref in evidence.evidence_refs]
                environment_verification = _json_safe_evidence(
                    dict(getattr(evidence, "metadata", None) or {}))
                # 同一份身体声明在写耐久证据池条目时还要逐字用一次（情境事实 / 弃答
                # 事实）：它是**身体自己的**声明，不经过任何主体侧解读。
                self._last_environment_verification = environment_verification
                verification = VerificationOutcome(
                    evidence.verification_status, evidence.reason, evidence.reward,
                    before_frame.evidence_ref, after_frame.evidence_ref,
                )
        else:
            verification = VerificationOutcome(
                "INCONCLUSIVE",
                "attached body provides no independent verifier; the subject does not "
                "judge environment rules itself",
                0.0, before_frame.evidence_ref, after_frame.evidence_ref,
            )
        if not observation.changed:
            # 观察到的新帧与动作前帧没有达到阈值的变化：这不是可用的动作后果。
            # 环境自身的语义验证不能替代"主体看到的后果"，因此除明确的 FAILED
            # 外一律降级为 INCONCLUSIVE，且该 episode 不进入学习证据。
            downgraded = "FAILED" if verification.status == "FAILED" else "INCONCLUSIVE"
            environment_verification_downgraded = True
            environment_verification = {
                **environment_verification,
                "runtime_downgrade": {
                    "from": verification.status,
                    "to": downgraded,
                    "reason": "after observation is not a usable consequence",
                    "diagnosis": observation.diagnosis,
                },
            }
            verification = VerificationOutcome(
                downgraded,
                (
                    f"after observation is not a usable consequence: {observation.diagnosis} "
                    f"(changed_fraction={observation.changed_fraction:.6g} < "
                    f"{self._effect_changed_fraction:g}, waited={observation.waited_ns / 1e6:.1f}ms); "
                    f"environment_verifier={verification.status}: {verification.reason}"
                ),
                verification.reward if downgraded == "FAILED" else 0.0,
                verification.before_hash,
                verification.after_hash,
            )
        verification_status = verification.status
        verification_reason = verification.reason
        verification_reward = verification.reward
        verification_before_hash = verification.before_hash
        verification_after_hash = verification.after_hash
        # 验证事件与结算事件都是真实的系统事件：时间戳取真实时钟，不再用
        # after_ns + 1/+2 这类人为偏移。T22：验证键必须与 before/action/after
        # 的帧键来自同一条严格单调链——粗粒度时钟停滞时帧键可能比时钟读数大
        # 若干纳秒，直接写原始时钟读数会让"后发生的事件"时间戳小于"先发生的
        # 事件"（排序键不可比），从而被因果顺序断言（正确地）拒绝。
        verification_ns = self._causal_clock_ns(after_ns)
        verification_event = self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_independent_verifier",
            payload={
                # 验证器身份由适配器声明（谁验的），主体不判断它验得对不对。
                "verifier_id": self.descriptor.verifier_id,
                "status": verification_status,
                "reason": verification_reason,
                "transition_hash": transition.transition_id,
                "before_hash": verification_before_hash,
                "after_hash": verification_after_hash,
                "after_frame_id": after_frame.frame_id,
                "after_mono_ns": after_frame.mono_ns,
                "after_changed_fraction": observation.changed_fraction,
                "after_diagnosis": observation.diagnosis,
                "prediction_id": identity.prediction_id,
                "trace_id": identity.trace_id,
                # 环境侧**自己的**独立验证证据逐条耐久，绝不只剩一个结论：
                # 验证器算出的规范答案、被判定的语句、主体产出的符号序列、产出
                # 汇聚处的耐久摘要与源身份，以及环境给出的证据引用。以前只有
                # status/reason/reward 跨过边界，这些"这条判定凭什么成立"的事实
                # 被主体层无声丢掉（既没有计数也没有诊断）；现在按值并入同一份
                # 既有验证事件，判定语义一行未改、也没有新增任何门槛。
                "environment_evidence_refs": environment_evidence_refs,
                "environment_verification": environment_verification,
                "environment_verification_downgraded":
                    environment_verification_downgraded,
                # 同一声明也写在动作事件上（同一条 settled episode 的两个既有事件）。
                "learning_admission": dict(admission_declaration),
            },
            monotonic_ns=verification_ns,
        )
        # ACTION 层归因事实：这条转移**自己的**那一次派发的器官回执（T33 的
        # FIFO 归属，按动作生命周期 id + 动作名取走），不是"有没有 episode"之类
        # 的间接推断，也不是验证结论（INCONCLUSIVE 只说明后果没被独立验证，
        # 不说明动作没被执行）。取走一次、后面结算事件继续用同一个记录。
        transition_authorization = self._action_authorization_for(
            transition.action_lifecycle_id or identity.action_id,
            transition.effective_action)
        action_executed, action_execution_reason = self._dispatch_execution_fact(
            transition_authorization)
        core_transition = self._core_bridge.process(
            before_frame,
            after_frame,
            action=transition.effective_action,
            action_type=transition_action_type,
            parameters=transition_parameters,
            action_key=self._live_action_identity_key(
                transition_action_type, transition_parameters),
            prediction_id=identity.prediction_id,
            before_event_ref=before.event_id,
            before_event_sha256=before.content_hash,
            after_event_ref=after.event_id,
            after_event_sha256=after.content_hash,
            verification_status=verification_status,
            action_executed=action_executed,
        )
        self._last_core_transition = core_transition
        time.sleep(0)
        episode = self.assembler.assemble(
            before=before,
            action=action_event,
            after=after,
            verification=verification_event,
            prediction_id=identity.prediction_id,
            authorization_ref=f"production-{self.environment_id}-action-gate",
            execution_ref=f"{self.environment_id}:{transition.transition_id}",
            generation=self.config.generation,
            error_attribution=None if verification_status == "VERIFIED" else verification_reason,
            # 动作键命名空间由适配器声明（`<prefix>:<action>`）。使用声明参数身份
            # 的运行里再把**身份键**接上：行为改变是拿 `action_key` 的分布算的
            # （`learning/behavior_evidence.py`），只写动作名会让"发的符号变了"这件
            # 事永远测不出来（文字通道实测距离恒 0.0，连 `restart_recovered` 一起
            # 锁死）。旧合同（无身份键）保持逐字不变。
            action_key=(
                f"{self.descriptor.action_key_prefix}:"
                f"{transition.action if transition.action else 'none'}"
                + ("" if self._live_action_identity_key(
                    str(transition_action_type), transition_parameters) is None
                   else ":" + self._live_action_identity_key(
                       str(transition_action_type), transition_parameters))),
        )
        with _phase_span(self, "settle.episode_persist"):
            episode_path = self.episodes.persist(episode)
        self._episode_paths.append(str(episode_path))
        # 学习 credit 由**同一个**准入判据决定（`EpisodeAdmissionResolver`）：
        # 当前 run 也按 run id + session/env 绑定核验，不存在当前 run 绕过；
        # 冻结运行的声明是 heldout，永不准入。未变观察照旧不进 learner。
        admission = self._admission_resolver(current_run_id=self._run_id).resolve(
            episode, (before, action_event, after, verification_event))
        self._last_episode_admission = admission
        if admission.admitted:
            self.learner.ingest(episode)
        if self._multimodal is not None and observation.changed:
            audio_events = self._audio_events_for(before_ns)
            sample = self._multimodal.collect_before_action(
                before, audio_events=audio_events, window_ms=500,
            )
            self._multimodal.record_episode_association(episode, sample)
        self._subject_metadata["production_core"] = {
            "last_prediction_id": core_transition.prediction_id,
            "last_error_prediction_id": core_transition.error.prediction_id,
            "last_attribution_prediction_id": core_transition.attribution.prediction_id,
            "stream_id": self._core_bridge.stream_id,
            "environment_id": self._core_bridge.environment_id,
            # 每一次转移的 DN 读取路径都落在既有事件里；这里保留最后一次的紧凑
            # 记录，使主体检查点也能回答"上一条预测是怎么来的"。
            "dn_read_path": (None if core_transition.dn_read_path is None
                             else core_transition.dn_read_path.as_record()),
            # 同上：最后一次竞争结算的紧凑记录（谁给了预测、belief 怎么动）。
            "competition": (None if core_transition.competition is None
                            else core_transition.competition.as_record()),
            # 候选动作评分链（T31）：最后一次决策的评分记录（只记录，不派发）。
            "candidate_action_scoring": self._transition_scoring_record(
                transition.effective_action),
        }
        # DN 读取路径统计与误差配对（只读观测，不参与任何既有语义）。
        self._record_dn_read_path(core_transition.dn_read_path)
        # 假设竞争结算（T16）：记录进既有事件与运行摘要，不新造账本。
        self._record_competition(core_transition.competition)
        self._core_error_totals.append(float(core_transition.error.total_absolute_residual))
        if core_transition.dn_error is not None and core_transition.dn_error.cells:
            self._dn_error_totals.append(
                float(core_transition.dn_error.total_absolute_residual or 0.0))
        # 生长/前向的可复现参照：真实观测的 before 值 + 真实动作（不是伪造的探针）。
        self._dn_reference_values = dict(core_transition.before.values)
        self._dn_reference_action = transition.effective_action
        self._dn_reference_action_type = transition_action_type
        self._dn_reference_parameters = dict(transition_parameters)
        # 误差驱动生长闭环的有界输入：把这条**真实**转移加入证据窗口，并按周期
        # 尝试一轮生长（每 N 次转移最多 K 个变异，全部走证据门 + 留出判定）。
        self._dn_append_evidence(
            episode=episode,
            before=core_transition.before.values,
            after=core_transition.after.values,
            action=self._dn_reference_action,
            action_type=transition_action_type,
            parameters=transition_parameters,
            admission=admission,
            # K1（§K）：这一次产出被环境判成什么（未声明判定监督时这个参数不被读，
            # 证据对象逐位不变）。
            verdict=verification_status,
            # §V：两帧的**可复算帧身份**（未声明帧对齐时这两个参数不被读，证据构造
            # 与配对逐位不变）。
            before_frame_id=getattr(before_frame, "frame_id", None),
            after_frame_id=getattr(after_frame, "frame_id", None),
            # §AD：这一条转移在**耐久池**上的位置（= 池条目自己已有的单调
            # `time_index`，即核心给这条转移的序号）。未声明时间线时这个参数不被读。
            timeline_index=getattr(core_transition.before, "time_index", None),
        )
        # 共享修复链（本轮修复③）：与旧桌面路径**同一条**链、同一个组件。调用点
        # 在这条转移进入证据池**之前**（live 路径由 `_settle_live_transition` 在其后
        # append），因此 support 与留出组永远不会共用同一条转移。任何失败都只如实
        # 落账，绝不影响主体运行。
        self._close_repair_learning_loop(
            episode=episode, core_transition=core_transition,
            transition=transition, before_frame=before_frame,
            parameters=transition_parameters)
        self._maybe_durable_flush()
        settlement = self._settle_prediction(episode, verification, transition, verification_event)
        # 结算时把预测的身份绑定与该转移的授权记录放在一起核对：预测若在派发前
        # 签发，`authorization_hash` 必然等于这条动作被授权时的 `parameter_hash`。
        # 不相等（或没有绑定）如实记为 False，绝不改写成"同参"。
        # `transition_authorization` 就是上面 ACTION 层事实用的**同一条**记录
        # （每条转移只取走一次，不会在这里凭空多取一条别人的记录）。
        authorization_matches_prediction = bool(
            transition_authorization is not None
            and identity.authorization_hash is not None
            and transition_authorization.get("parameter_hash") == identity.authorization_hash)
        # 声明的"情境条件化后果"机制：把**触发这条转移的那一次选择**读到的
        # (情境, 动作身份) → 判定分布写进同一条既有结算事件。没有声明这条机制时
        # 连键都不出现（旧路径逐字不变）；有声明但选不出可读事实时，记录里如实
        # 写 None 与稳定原因，绝不用别的东西顶替一次没有记录的选择。
        conditioned_selection = self._consequence_conditioning_cycle_record()
        goal_selection = self._goal_matching_cycle_record()
        exploration_selection = self._drive_exploration_cycle_record()
        # 声明的"一次暴露即绑定"路径（§F/F1）：把**这一次选择**的逐周期绑定事实写进
        # 同一条既有结算事件。没有声明这条路径时连键都不出现。
        binding_selection = self._verified_binding_cycle_record()
        # §AO：声明的**逐候选耐久遥测**（同一份记录既进结算事件、也进池条目）。
        # 没有声明时是 None ⇒ 连键都不出现（旧路径逐字不变）。
        candidate_telemetry = self._candidate_telemetry_cycle_record()
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_p1_settlement",
            payload={
                **({} if conditioned_selection is None else {
                    "consequence_conditioning": conditioned_selection}),
                **({} if goal_selection is None else {
                    "goal_matching": goal_selection}),
                **({} if exploration_selection is None else {
                    "drive_exploration": exploration_selection}),
                **({} if binding_selection is None else {
                    "verified_binding": binding_selection}),
                **({} if candidate_telemetry is None else {
                    "candidate_telemetry": candidate_telemetry}),
                "prediction_id": identity.prediction_id,
                "subject_prediction_id": self._subject_boundary.prediction_id(
                    ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id),
                "trace_id": identity.trace_id,
                "episode_id": episode.episode_id,
                "settlement_status": settlement.entry.lifecycle_state.value,
                "ledger_sequence": settlement.ledger_sequence,
                "outcome_status": settlement.outcome.raw_status,
                # 这条预测由哪条路径产生（DN 计算 / DN 弃权 / 既有路径）：
                # 写进既有结算事件，不新造账本。
                "dn_read_path": (None if core_transition.dn_read_path is None
                                 else core_transition.dn_read_path.as_record()),
                # 同一次转移的假设竞争结算：posterior / belief 变化 / 每个成员
                # 自己的残差与似然 / 本次预测由谁给出。同样写进**既有**事件。
                "hypothesis_competition": (
                    None if core_transition.competition is None
                    else core_transition.competition.as_record()),
                # 候选动作评分链（T31 / L1）：触发这条转移的那一次决策上，每个候选
                # 动作的基础分 / DN 分 / 竞争权重 / 含 DN 与不含 DN 的最终分。它**只
                # 记录**——实际派发的动作仍由现有策略给出（见 requested_action）。
                "candidate_action_scoring": self._transition_scoring_record(
                    transition.effective_action),
                # 预测身份绑定：动作类型 / 参数摘要 / 授权哈希，以及它与本转移授权
                # 记录是否同参。这是"预测在派发前、且绑定同一动作参数"的可审计事实。
                "prediction_binding": {
                    "action_type": identity.action_type,
                    "action_parameters_hash": identity.action_parameters_hash,
                    "authorization_hash": identity.authorization_hash,
                    "authorization_matches": authorization_matches_prediction,
                },
                # T33：这条转移对应的那一次**授权判定与器官回执**（动作 id 与动作名
                # 都相符才归属；不符时如实标 `matches_transition=false`）。它使
                # "两个动作分支都真的过了门"可以从数据根里逐条核对。
                "action_authorization": transition_authorization,
                # 归因里 ACTION 层用的那条**派发/执行事实**：来源（哪份器官回执）、
                # 结论、以及拿不到回执时的原因。它只记录——判定仍由器官回执给出。
                "action_execution_fact": {
                    "executed": bool(action_executed),
                    "reason": action_execution_reason,
                },
                # 动作后观察的事实（含"严格晚于动作前帧"这一不变量），同样只记录。
                # `wait_ns` / `frames_seen` / `effect_wait_declaration` 让"这次
                # 等了多久、等到第几帧、窗口是凭什么声明的"在既有事件里可复算。
                "after_observation": {
                    "frame_id": after_frame.frame_id,
                    "mono_ns": after_frame.mono_ns,
                    "changed": bool(observation.changed),
                    "changed_fraction": float(observation.changed_fraction),
                    "strictly_after": bool(observation.strictly_after(before_frame)),
                    "diagnosis": observation.diagnosis,
                    "waited_ns": int(observation.waited_ns),
                    "wait_ns": int(observation.wait_ns),
                    "frames_seen": int(observation.frames_seen),
                    "new_frame_seen": bool(observation.new_frame_seen),
                    "first_new_frame_after_ns": observation.first_new_frame_after_ns,
                    # 因果下界的对象与"流动了但没越过派发游标"的帧数：使
                    # "只比缓存帧新"与"真的晚于派发"在同一份耐久事实里可分开。
                    "dispatch_cursor": observation.dispatch_cursor,
                    "frames_advanced_before_cursor":
                        int(observation.frames_advanced_before_cursor),
                },
                "effect_wait_declaration": self.effect_wait_declaration(),
                "observer_cadence": self._observer_cadence_record(),
                "before_frame_id": before_frame.frame_id,
            },
            monotonic_ns=time.monotonic_ns(),
        )
        self._pending = None
        recorder = getattr(self.window, "recorder", None)
        if recorder is not None and recorder.active:
            # 记录器属于适配器：主体把适配器自己的原始载荷原样传回，从不解析。
            recorder.record_transition(transition.native)
            if transition.terminal:
                recorder.finish(transition.terminal_reason or transition.reason)
        return episode

    def _process_unobserved_transition(
        self,
        transition: BodyTransition,
        before_frame: FramePacket,
        observation: AfterFrameObservation,
        identity: PredictionIdentity,
    ) -> None:
        """结算一次没有可用动作后观察的转移（fail-closed）。

        等待窗口内没有出现可用的动作后后果时，因果链缺少"动作后证据"。这里
        既不复制动作前帧、也不伪造时间戳：只记录真实发生过的动作、观察器官与
        环境的真实状态、以及"未观察到后果"的独立结论，把预测结算为
        INCONCLUSIVE，并且不生成学习 episode（证据链不完整时 assembler 不应
        被调用）。
        """
        assert self.ledger is not None and self._pending is not None
        before_ns = before_frame.mono_ns
        action_ns = before_ns + 1
        time.sleep(0)
        before = self.events.persist_frame_event(
            frame=before_frame,
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_observer_before",
            monotonic_ns=before_ns,
        )
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action",
            payload={
                "action_id": transition.action_lifecycle_id or identity.action_id,
                "action": transition.action,
                "prediction_id": identity.prediction_id,
                "trace_id": identity.trace_id,
                "transition_hash": transition.transition_id,
                "frame_ids": list(transition.frame_ids),
            },
            monotonic_ns=action_ns,
        )
        observed_ns = time.monotonic_ns()
        # 器官级/环境级分类如实记录：等待期内 frame_id 从未推进属于观察器官未
        # 提供新帧，不是"动作无后果"，也不能靠等更久掩盖。
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_observer_after_unavailable",
            payload={
                "reason": observation.reason,
                "diagnosis": observation.diagnosis,
                "changed_fraction": observation.changed_fraction,
                "changed_fraction_threshold": self._effect_changed_fraction,
                "waited_ns": observation.waited_ns,
                # 本次实际使用的窗口（按声明推导，可能被上限夹住）与它被谁推导
                # 出来的：这是"窗口太短 vs 观察流真的没动"唯一可复算的证据。
                "wait_ns": int(observation.wait_ns or self._effect_wait_ns),
                "frames_seen": int(observation.frames_seen),
                "new_frame_seen": bool(observation.new_frame_seen),
                "motion_period_ns": int(self._motion_period_seconds * 1_000_000_000),
                "first_new_frame_after_ns": observation.first_new_frame_after_ns,
                "effect_wait_declaration": self.effect_wait_declaration(),
                "observer_cadence": self._observer_cadence_record(),
                "observer_frames": self.visual_organ.stats().frame_count,
                "observer_diagnostics": {
                    name: getattr(self.visual_organ.stats(), name, None)
                    for name in ("captured_frames", "analyzed_frames", "last_error",
                                 "capture_hz", "analysis_hz")
                },
                "before_event_id": before.event_id,
                "before_frame_id": before_frame.frame_id,
                "transition_hash": transition.transition_id,
                "prediction_id": identity.prediction_id,
                "trace_id": identity.trace_id,
            },
            monotonic_ns=observed_ns,
        )
        wait_ns = int(observation.wait_ns or self._effect_wait_ns)
        reason = (
            f"after observation unavailable: {observation.diagnosis} "
            f"({observation.reason}, waited={observation.waited_ns / 1e6:.1f}ms, "
            f"wait_limit={wait_ns / 1e6:.1f}ms, "
            f"frames_seen={observation.frames_seen}, "
            f"changed_fraction={observation.changed_fraction:.6g})"
        )
        verification_event = self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_independent_verifier",
            payload={
                "verifier_id": self.descriptor.verifier_id,
                "status": "INCONCLUSIVE",
                "reason": reason,
                "transition_hash": transition.transition_id,
                "before_hash": before_frame.evidence_ref,
                "after_hash": None,
                "after_frame_id": None,
                "after_mono_ns": None,
                "after_changed_fraction": observation.changed_fraction,
                "after_diagnosis": observation.diagnosis,
                "prediction_id": identity.prediction_id,
                "trace_id": identity.trace_id,
            },
            monotonic_ns=time.monotonic_ns(),
        )
        settlement = self._settle_unobserved_prediction(transition, verification_event, reason)
        # 这一次转移没有可用的动作后观察，因此既有核心链（加性表预测）与 DN 读取
        # 路径都没有被结算。如实记为 dn-not-consulted，而不是伪装成 DN 弃权。
        dn_read_path = dn_not_consulted_path(
            identity.prediction_id,
            diagnostic=("dn-not-consulted: this transition has no usable after "
                        f"observation ({observation.diagnosis}), so neither the "
                        "additive table nor the DN read path is settled"))
        self._record_dn_read_path(dn_read_path)
        transition_authorization = self._action_authorization_for(
            transition.action_lifecycle_id or identity.action_id,
            transition.effective_action)
        # 与已观测结算路径同一条记录（同一声明、同一份事实）：未观测结算也如实
        # 写下这次选择读到的条件化事实；未声明该机制时连键都不出现。
        conditioned_selection = self._consequence_conditioning_cycle_record()
        goal_selection = self._goal_matching_cycle_record()
        exploration_selection = self._drive_exploration_cycle_record()
        binding_selection = self._verified_binding_cycle_record()
        # §AO：声明的**逐候选耐久遥测**（同一份记录既进结算事件、也进池条目）。
        # 没有声明时是 None ⇒ 连键都不出现（旧路径逐字不变）。
        candidate_telemetry = self._candidate_telemetry_cycle_record()
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_p1_settlement",
            payload={
                **({} if conditioned_selection is None else {
                    "consequence_conditioning": conditioned_selection}),
                **({} if goal_selection is None else {
                    "goal_matching": goal_selection}),
                **({} if exploration_selection is None else {
                    "drive_exploration": exploration_selection}),
                **({} if binding_selection is None else {
                    "verified_binding": binding_selection}),
                **({} if candidate_telemetry is None else {
                    "candidate_telemetry": candidate_telemetry}),
                "prediction_id": identity.prediction_id,
                "subject_prediction_id": self._subject_boundary.prediction_id(
                    ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id),
                "trace_id": identity.trace_id,
                "episode_id": None,
                "settlement_status": settlement.entry.lifecycle_state.value,
                "ledger_sequence": settlement.ledger_sequence,
                "outcome_status": settlement.outcome.raw_status,
                "diagnosis": observation.diagnosis,
                "dn_read_path": dn_read_path.as_record(),
                "candidate_action_scoring": self._transition_scoring_record(
                    transition.effective_action),
                # 预测身份绑定与同参核对（见已观测结算路径的同名字段）。
                "prediction_binding": {
                    "action_type": identity.action_type,
                    "action_parameters_hash": identity.action_parameters_hash,
                    "authorization_hash": identity.authorization_hash,
                    "authorization_matches": bool(
                        transition_authorization is not None
                        and identity.authorization_hash is not None
                        and transition_authorization.get("parameter_hash")
                        == identity.authorization_hash),
                },
                # T33：即使没有可用的动作后观察，授权判定与器官回执也如实记录
                # （"真的过门了但没有可用后果"与"没过门"是两件事，不得混同）。
                "action_authorization": transition_authorization,
                "after_observation": {
                    "frame_id": None,
                    "mono_ns": None,
                    "changed": False,
                    "changed_fraction": float(observation.changed_fraction),
                    "strictly_after": False,
                    "diagnosis": observation.diagnosis,
                    "waited_ns": int(observation.waited_ns),
                    "wait_ns": wait_ns,
                    "frames_seen": int(observation.frames_seen),
                    "new_frame_seen": bool(observation.new_frame_seen),
                },
                "effect_wait_declaration": self.effect_wait_declaration(),
                "observer_cadence": self._observer_cadence_record(),
                "before_frame_id": before_frame.frame_id,
            },
            monotonic_ns=time.monotonic_ns(),
        )
        self._pending = None
        self._maybe_durable_flush()
        recorder = getattr(self.window, "recorder", None)
        if recorder is not None and recorder.active:
            recorder.record_transition(transition.native)
            if transition.terminal:
                recorder.finish(transition.terminal_reason or transition.reason)
        return None

    def _effective_durable_flush_interval_ns(self) -> int:
        """派生快照间隔：由它自己实测的耗时推出（规则与主体检查点一致）。

        一次 flush 的实测耗时如果接近甚至超过固定间隔，这个工作线程就会长期占着
        GIL 空转（实测 2.7 s/次、1 s/次请求 → 占进程 CPU 54%）。因此间隔
        ≥ 单次耗时 / `_derived_write_budget_fraction`，上界 60 s。
        """
        cost = self._durable_flush_seconds
        if cost <= 0.0:
            return self._durable_flush_interval_ns
        needed = int(cost / self._derived_write_budget_fraction * 1_000_000_000)
        return max(self._durable_flush_interval_ns,
                   min(self._durable_flush_max_interval_ns, needed))

    def durable_flush_summary(self) -> dict[str, Any]:
        """派生快照的实际代价、推导出的间隔与延后次数（如实、可审计）。"""
        return {
            "base_interval_seconds": self._durable_flush_interval_ns / 1_000_000_000,
            "effective_interval_seconds": (
                self._effective_durable_flush_interval_ns() / 1_000_000_000),
            "cost_budget_fraction": self._derived_write_budget_fraction,
            "max_interval_seconds": self._durable_flush_max_interval_ns / 1_000_000_000,
            "runs": self._durable_flush_runs,
            "deferred_requests": self._durable_flush_deferred,
            "measured_seconds_ema": self._durable_flush_seconds,
            "read_skew_retries": self._derived_flush_read_skew_retries,
            "read_skew_retry_bound": self._derived_flush_read_skew_attempts,
            "quiesce_waits": self._derived_flush_quiesce_waits,
            "quiesce_wait_seconds": self._derived_flush_quiesce_wait_seconds,
            "transition_starts_delayed_by_derived_write":
                self._derived_flush_quiesce_stalls,
            "durability": (
                "prediction/outcome WAL, episode, event and neural-archive records "
                "remain durable per transition; learner / governed-memory / ledger "
                "checkpoints are derived snapshots and are force-written at shutdown"),
        }

    def _maybe_durable_flush(self, *, force: bool = False) -> None:
        """Queue secondary snapshots without blocking the perception hot loop.

        Prediction and outcome WAL records remain synchronous and durable at
        their lifecycle boundary.  Learner, governed-memory, and checkpoint
        snapshots are derived state, so they are written by a one-shot worker
        and synchronously awaited only for an explicit final flush.
        """
        if self.ledger is None:
            return
        now = time.monotonic_ns()
        with self._durable_flush_state_lock:
            if self._durable_flush_error is not None:
                raise RuntimeError("durable snapshot worker failed") from self._durable_flush_error
            interval = self._effective_durable_flush_interval_ns()
            if not force and now - self._last_durable_flush_ns < interval:
                self._durable_flush_deferred += 1
                return
            self._last_durable_flush_ns = now
            worker = self._durable_flush_thread
            self._durable_flush_pending = True
            if worker is None or not worker.is_alive():
                self._durable_flush_stop.clear()
                self._durable_flush_wakeup.clear()
                worker = Thread(target=self._durable_flush_once, name="xiaomeng-durable-flush", daemon=True)
                self._durable_flush_thread = worker
                worker.start()
            self._durable_flush_wakeup.set()
        if force:
            worker.join(timeout=30.0)
            if worker.is_alive():
                raise RuntimeError("durable snapshot worker did not finish")
            with self._durable_flush_state_lock:
                if self._durable_flush_error is not None:
                    raise RuntimeError("durable snapshot worker failed") from self._durable_flush_error

    def _durable_flush_once(self) -> None:
        """Persist queued derived-state snapshots without losing wakeups.

        The worker remains one-shot from the caller's perspective (it exits
        once no request is pending), but drains requests that arrive while a
        snapshot is being written.  This preserves the hot-loop nonblocking
        contract and prevents a timing race from leaving checkpoints stale.
        """
        while not self._durable_flush_stop.is_set():
            self._durable_flush_wakeup.wait()
            self._durable_flush_wakeup.clear()
            if self._durable_flush_stop.is_set():
                return
            with self._durable_flush_state_lock:
                if not self._durable_flush_pending:
                    # A spurious wakeup cannot cause an unnecessary write.
                    continue
                self._durable_flush_pending = False
            attempts = 0
            while True:
                try:
                    started = time.perf_counter()
                    # 冻结运行不写 learner 快照、也不同步治理记忆（两者都是学习
                    # 写入）；账本检查点等事实继续落盘。
                    learning_writer = self._learning_gate_open()
                    if learning_writer:
                        self.learner.snapshot(self.learner_snapshot_path)
                    # 派生写与转移提交互斥：先等这一次转移结束，再在
                    # `_ledger_quiesce_lock` 下完成对账本的两处读，期间不会有
                    # 新的转移开始。等待时长与停顿次数如实计数。
                    self._await_transition_quiescence()
                    with self._ledger_quiesce_lock:
                        self._durable_flush_in_ledger = True
                        try:
                            if (self.governed_memory is not None
                                    and learning_writer):
                                self.governed_memory.synchronize_durable(self.ledger)
                            assert self.ledger is not None
                            self.ledger.save_checkpoint(self.checkpoint_path)
                        finally:
                            self._durable_flush_in_ledger = False
                    break
                except BaseException as exc:
                    # T18 发现并如实记录的**既有**竞态：`consumer.synchronize_durable`
                    # 先读 `ledger.ledger_state`、再去读 WAL，两次读之间不原子；
                    # 期间转移线程提交一条事件就让 `len(journal) != head`，
                    # 于是它把一次纯读偏斜报成"证据链不完整"。
                    # 这里只对**这一条**可识别、可重读的偏斜做**有界重试**并计数；
                    # 其它任何异常一律照旧失败闭合（不吞错、不降级）。
                    if attempts < self._derived_flush_read_skew_attempts and \
                            _is_ledger_read_skew(exc):
                        attempts += 1
                        self._derived_flush_read_skew_retries += 1
                        time.sleep(0.2)
                        continue
                    with self._durable_flush_state_lock:
                        self._durable_flush_error = exc
                    return
            elapsed = time.perf_counter() - started
            self._durable_flush_seconds = (
                elapsed if self._durable_flush_seconds <= 0.0
                else 0.5 * self._durable_flush_seconds + 0.5 * elapsed)
            self._durable_flush_runs += 1
            # If a producer raced with the write, its pending flag is checked
            # by the next loop iteration.  Otherwise exit so a later request
            # can create a fresh worker as before.
            with self._durable_flush_state_lock:
                pending = self._durable_flush_pending
            if not pending:
                return

    def _await_transition_quiescence(self, *, timeout: float = 5.0) -> None:
        """Wait until no transition is being committed (bounded, recorded).

        Why: ``memory.consumer.synchronize_durable`` reads the ledger head and the
        durable WAL in two separate lock acquisitions.  A commit landing between
        them makes the two views disagree, and the consumer reports a transient
        read skew as an incomplete journal.  Serialising derived writes against
        commits removes the condition instead of retrying around it; the wait is
        bounded and every wait is counted in the run summary.
        """
        if self.ledger is None:
            return
        started = time.perf_counter()
        waited = False
        while time.perf_counter() - started < timeout:
            with self._transition_state_lock:
                if not self._transition_in_flight:
                    break
            waited = True
            time.sleep(0.005)
        elapsed = time.perf_counter() - started
        if waited:
            self._derived_flush_quiesce_waits += 1
            self._derived_flush_quiesce_wait_seconds += elapsed

    def _stop_durable_flush_worker(self) -> None:
        """Prevent a queued worker from touching stores during teardown."""
        self._durable_flush_stop.set()
        with self._durable_flush_state_lock:
            self._durable_flush_pending = False
        self._durable_flush_wakeup.set()
        worker = self._durable_flush_thread
        if worker is not None and worker is not current_thread():
            worker.join(timeout=30.0)
            if worker.is_alive():
                raise RuntimeError("durable snapshot worker did not stop")

    def _default_effect_wait_seconds(self) -> float:
        """由配置推导的动作后观察等待时长（秒）；声明全缺时的既有默认。

        观察窗口必须覆盖**环境自身声明的移动周期**（见适配器描述符的
        ``motion_period_seconds``），否则观察会在动作生效之前结束；同时必须
        覆盖若干个观察周期，否则独立观察线程根本没有机会真实捕获一帧新画面。
        读不到任何声明（只可能出现在退化/测试替身上）时退回既有常数
        （`EFFECT_WAIT_FALLBACK_SECONDS`，与默认 120 Hz 配置推导出的 50 ms 等价）。
        """
        motion = self._declared_motion_period_seconds()
        configured = self._configured_observer_hz_or_none()
        terms: list[float] = []
        if motion is not None:
            terms.append(EFFECT_WAIT_NEW_FRAME_MULTIPLE * motion)
        if configured is not None:
            terms.append(EFFECT_WAIT_CONFIGURED_MULTIPLE / configured)
        if not terms:
            return EFFECT_WAIT_FALLBACK_SECONDS
        return max(terms)

    @property
    def _motion_period_seconds(self) -> float:
        """环境自身的移动周期（由适配器声明）；等待窗口必须覆盖它。

        只读的"诊断/判定用"数值：声明缺失或非法时为 0.0（"没有声明"），
        绝不用别的数字冒充声明。
        """
        declared = self._declared_motion_period_seconds()
        return 0.0 if declared is None else declared

    def _declared_motion_period_seconds(self) -> float | None:
        """身体**声明**的移动/新帧周期；未声明或非法时为 ``None``（不猜）。"""
        descriptor = getattr(self, "descriptor", None)
        value = getattr(descriptor, "motion_period_seconds", None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        period = float(value)
        if not period > 0.0 or not math.isfinite(period):
            return None
        return period

    def _organ_declared_cadence_hz(self) -> tuple[float | None, bool]:
        """观察器器官**自己声明**的当前观察节奏（Hz）与它是否真的声明了。

        观察器器官通过自己的统计把"它当前打算以多快产出新帧"**声明**出来
        （``ObserverStats.target_hz``／``active_target_hz``，由降档治理器决定；
        真机 `data/live-pilot-13` 上该声明是 CPU 存活档 1 Hz，而配置里写的仍是
        120 Hz）。这是"身体产生新的一帧所需的声明时间"在观察侧的同义事实。

        器官没有声明（未启动、没有 ``stats``、值非法）时返回 ``(None, False)``：
        调用方退回配置声明的观察目标，并如实标注这不是器官自己的声明。
        """
        declared: float | None = None
        organ = getattr(self, "visual_organ", None)
        stats = getattr(organ, "stats", None)
        if callable(stats):
            try:
                snapshot = stats()
            except Exception:  # noqa: BLE001 - unreadable stats are simply undeclared
                snapshot = None
            for name in ("target_hz", "active_target_hz"):
                value = getattr(snapshot, name, None)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                cadence = float(value)
                if cadence > 0.0 and math.isfinite(cadence):
                    declared = cadence
                    break
        if declared is None:
            return None, False
        return declared, True

    def _effect_wait_declaration(self) -> EffectWaitDeclaration:
        """把声明事实换算成本次运行的动作后观察窗口（可复算，不猜）。

        下界 = max(2 × 描述符声明的移动周期, 2 × 观察器声明的活跃周期,
        6 × 配置声明的观察周期)；上界 = ``EFFECT_WAIT_MAX_SECONDS``。
        显式传入的 ``effect_wait_seconds`` 只能把下界**抬高**，不能把它压低。
        全部声明缺失/非法时退回既有默认（``source="default"``，如实标注）。
        """
        motion_period = self._declared_motion_period_seconds()
        organ_hz, observer_declared = self._organ_declared_cadence_hz()
        configured_hz = self._configured_observer_hz_or_none()
        # 生效的观察节奏：器官自己的声明与配置的声明取**较慢者**（慢的那个才
        # 决定"一帧新观察要多久才会出现"）；器官没有声明时只有配置的声明。
        observer_hz: float | None = None
        if observer_declared and organ_hz is not None:
            observer_hz = (organ_hz if configured_hz is None
                           else min(organ_hz, configured_hz))
        terms: list[float] = []
        if motion_period is not None:
            terms.append(EFFECT_WAIT_NEW_FRAME_MULTIPLE * motion_period)
        if observer_hz is not None:
            terms.append(EFFECT_WAIT_NEW_FRAME_MULTIPLE / observer_hz)
        if motion_period is None and not observer_declared:
            # 身体与观察器都没声明：使用**既有默认**（配置声明的观察周期，
            # 或最后兜底常数），并如实标注为 default。
            floor_seconds = self._default_effect_wait_seconds()
            source = "default"
        else:
            if configured_hz is not None:
                # 配置声明的观察周期是既有规则（6 个周期），始终参与下界。
                terms.append(EFFECT_WAIT_CONFIGURED_MULTIPLE / configured_hz)
            floor_seconds = max(terms)
            source = "declared"
        requested = getattr(self, "_requested_effect_wait_seconds", None)
        seconds = max(floor_seconds,
                      floor_seconds if requested is None else float(requested))
        clamped = seconds > EFFECT_WAIT_MAX_SECONDS
        if clamped:
            seconds = EFFECT_WAIT_MAX_SECONDS
        return EffectWaitDeclaration(
            seconds=float(seconds),
            source=source,
            floor_seconds=float(floor_seconds),
            requested_seconds=None if requested is None else float(requested),
            ceiling_seconds=float(EFFECT_WAIT_MAX_SECONDS),
            clamped_by_ceiling=bool(clamped),
            motion_period_seconds=motion_period,
            observer_hz=observer_hz,
            observer_hz_declared=bool(observer_declared),
            configured_observer_hz=configured_hz,
        )

    def _observer_cadence_record(self) -> dict[str, Any]:
        """观察器官自己声明的节奏 + 它自己实测的采集节奏估计（只读记录）。

        只读观测：这些数字从不参与判定，只让"等待窗口与采集节奏不匹配"这类
        问题在既有事件里一眼可见（本次等了多久、声明节奏是多少、实际估计多少）。
        """
        snapshot = None
        organ = getattr(self, "visual_organ", None)
        stats = getattr(organ, "stats", None)
        if callable(stats):
            try:
                snapshot = stats()
            except Exception:  # noqa: BLE001 - 读不到统计就是没声明
                snapshot = None
        declared_hz = None
        if snapshot is not None:
            for name in ("target_hz", "active_target_hz"):
                value = getattr(snapshot, name, None)
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and float(value) > 0.0):
                    declared_hz = float(value)
                    break
        estimate_hz = None
        for name in ("recent_pipeline_hz", "recent_analysis_hz", "analysis_hz",
                     "recent_capture_hz", "capture_hz", "actual_hz"):
            value = getattr(snapshot, name, None) if snapshot is not None else None
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and float(value) > 0.0):
                estimate_hz = float(value)
                break
        return {
            "declared_active_hz": declared_hz,
            "configured_target_hz": getattr(snapshot, "configured_target_hz", None),
            "measured_new_frame_hz": estimate_hz,
            "measured_new_frame_period_seconds": (
                None if estimate_hz is None else 1.0 / estimate_hz),
            "recent_capture_hz": getattr(snapshot, "recent_capture_hz", None),
            "recent_analysis_hz": getattr(snapshot, "recent_analysis_hz", None),
            "performance_tier": getattr(snapshot, "performance_tier", None),
            "frames_captured": getattr(snapshot, "captured_frames", None),
            "frames_analyzed": getattr(snapshot, "analyzed_frames", None),
        }

    def _configured_observer_hz_or_none(self) -> float | None:
        configured = getattr(getattr(self, "config", None), "observer_hz", None)
        if (isinstance(configured, (int, float)) and not isinstance(configured, bool)
                and float(configured) > 0.0 and math.isfinite(float(configured))):
            return float(configured)
        return None

    def _refresh_effect_wait_ns(self) -> EffectWaitDeclaration:
        """按当前声明重新推导等待窗口（每个周期/每次结算前都按事实刷新）。

        观察器的活跃节奏会被它自己的降档治理器改变（真机从 120 Hz 声明降到
        CPU 存活档 1 Hz 声明），因此窗口必须按**当前**声明刷新，而不是开机时
        算一次：否则降档之后的"动作后观察"仍然只有一个过短的窗口。
        """
        declaration = self._effect_wait_declaration()
        self._effect_wait_ns = int(declaration.seconds * 1_000_000_000)
        return declaration

    def effect_wait_declaration(self) -> dict[str, Any]:
        """只读的运行摘要视图：当前窗口与其推导来源（可复算）。"""
        return self._effect_wait_declaration().as_record()

    def _changed_fraction(self, before_frame: FramePacket, after_frame: FramePacket) -> float:
        """两帧**所观察世界**的变化比例（与 lifecycle.py 的验证门槛同构）。

        比较范围由该通道的**观察编码声明**划出：声明了 ``world_rows`` 时只比较
        载荷前 ``world_rows`` 行（世界），自观察通道（"我产出了什么 / 这次的判定"）
        不算世界的变化；未声明时整份载荷就是世界——既有环境与旧文字合同因此逐位
        不变。切片规则只有一份实现（`observation_world_payload`）。
        """
        declaration = getattr(self, "_observation_encoding", None)
        world_rows = (None if declaration is None
                      else getattr(declaration, "world_rows", None))
        before = observation_world_payload(before_frame.pixels, world_rows=world_rows)
        after = observation_world_payload(after_frame.pixels, world_rows=world_rows)
        if before.shape != after.shape:
            # 形状变化本身就是结构性变化；具体判定交给独立验证器。
            return 1.0
        return float(np.count_nonzero(before != after)) / float(before.size)

    def _capture_cursor_mark(self) -> "FrameSequence | None":
        """派发那一刻观察流的游标：身体已经交出的最新一帧的到达序号。

        这是动作后果的因果下界对象（与身体自己的夹逼同一条判据）。观察流不携带
        到达序号（例如只给时钟的采集后端）时如实返回 ``None``——绝不用时钟近似
        一个序号。
        """
        organ = getattr(self, "visual_organ", None)
        capture = getattr(organ, "latest_capture", None)
        if not callable(capture):
            return None
        try:
            packet = capture()
        except Exception:  # noqa: BLE001 - 拿不到游标就如实没有，不影响派发
            return None
        sequence = getattr(packet, "sequence", None)
        return sequence if isinstance(sequence, FrameSequence) else None

    def _record_dispatch_capture_cut(self, action_id: str) -> None:
        """把这次派发的因果下界记下来，供它触发的那次转移结算时取用。"""
        self._dispatch_capture_cut = {
            "action_id": str(action_id),
            "sequence": self._capture_cursor_mark(),
        }

    def _dispatch_cursor_for(self, transition: Any) -> "FrameSequence | None":
        """本次转移所属那一次派发的游标（action_id 不符即如实为 None）。

        身体自己在转移记录上给出 ``observation_floor``（它派发时刻**已经读到**
        的观察游标）时，那个值就是权威下界：它与身体自己的因果夹逼用的是同一个
        对象，因此主体侧的等待与身体的判定不会各用各的门槛。身体没有给出时，才
        回退到运行期在派发时刻记下的观察流游标（同一条判据的近似读取）。
        """
        declared = getattr(transition, "observation_floor", None)
        if isinstance(declared, FrameSequence):
            return declared
        cut = getattr(self, "_dispatch_capture_cut", None)
        if not isinstance(cut, Mapping):
            return None
        if cut.get("action_id") != getattr(transition, "action_lifecycle_id", None):
            return None
        sequence = cut.get("sequence")
        return sequence if isinstance(sequence, FrameSequence) else None

    @staticmethod
    def _frame_after_dispatch_cursor(
        frame: FramePacket, cursor: Any,
    ) -> bool | None:
        """这一帧是否**严格晚于派发游标**；``None`` = 游标不可用/不可比。

        游标是派发时刻观察流的到达序号（身体已经交出的最新一帧）。只有同一
        计数流里的严格更大序号才是"动作之后到达"，这与身体自己的因果夹逼
        （``派发序号 < 动作后序号``）是同一个判据；序号不可比时如实返回
        ``None``，由调用方沿用既有判据，绝不用时钟近似。
        """
        if cursor is None:
            return None
        sequence = getattr(frame, "sequence", None)
        if not isinstance(sequence, FrameSequence)                 or not isinstance(cursor, FrameSequence)                 or sequence.source != cursor.source:
            return None
        return int(sequence.value) > int(cursor.value)

    def _observed_after_frame(
        self, before_frame: FramePacket, *,
        dispatch_cursor: "FrameSequence | None" = None,
    ) -> AfterFrameObservation:
        """等待一个真实晚于动作的观察，绝不复用动作前帧。

        与 ``lifecycle.py:1781-1831`` 的桌面路径同构：在由移动周期决定的有界
        窗口内轮询独立观察线程；只有真实捕获到严格晚于动作前帧的帧才成为
        候选，并且只有画面变化达到阈值才被当作"动作后果"。

        超时绝不返回 ``before_frame``：没有可用后果时返回 ``changed=False``
        的观察（``frame`` 仍是真实捕获的帧，或 ``None`` 表示窗口内没有任何
        新帧），并按 ``diagnosis`` 区分"观察流未推进（器官级）"、"观察太早
        （等待不足）"与"动作后画面确实未变（环境级）"。

        "不可用"必须诚实：只有在**整整一个窗口**过去、并且窗口内**确实没有
        任何**严格晚于动作前帧的新帧（``frames_seen == 0``）时才返回
        ``frame=None``；只要等到过新帧，返回的就是那帧（哪怕画面没变，
        ``changed=False``），调用方走正常的"未变化"路径。等待窗口本身由声明
        推导（``_refresh_effect_wait_ns``），不是固定小常数。
        """
        wait_ns = int(self._effect_wait_ns)
        started_ns = time.monotonic_ns()
        deadline = started_ns + wait_ns
        strongest: FramePacket | None = None
        strongest_fraction = -1.0
        strongest_before_cursor = False
        first_new_frame_after_ns: int | None = None
        frames_seen = 0
        frames_before_cursor = 0
        # 游标只有在与本次观察的帧**同一条到达序号流**里才可用：判据读的是
        # 同名空间里的序号，跨流的序号不可比。不可用时如实视为没有游标——既不
        # 报一个用不上的下界，也不因此拒绝所有帧（沿用既有判据）。
        before_sequence = getattr(before_frame, "sequence", None)
        if not (isinstance(before_sequence, FrameSequence)
                and isinstance(dispatch_cursor, FrameSequence)
                and before_sequence.source == dispatch_cursor.source):
            dispatch_cursor = None
        cursor_label = (None if dispatch_cursor is None else dispatch_cursor.label)
        before_cursor_newest: str | None = None
        newest: FramePacket | None = None
        while True:
            capture = getattr(self.visual_organ, "latest_capture", None)
            if callable(capture):
                candidate = capture()
            else:
                latest = self.visual_organ.latest()
                candidate = None if latest is None else self._packet_from_sample(latest[0])
            usable = (
                candidate is not None
                and candidate.frame_id != before_frame.frame_id
                and candidate.mono_ns > before_frame.mono_ns)
            passes_cursor = (None if not usable else
                             self._frame_after_dispatch_cursor(
                                 candidate, dispatch_cursor))
            if usable and passes_cursor is False:
                # 因果下界是**派发游标**，不是缓存的动作前帧。只比动作前帧新、
                # 却不晚于派发游标的帧不能当这条动作的后果（身体的夹逼也会拒绝
                # 它）：先继续等一帧真的晚于派发游标的，同时照实观察它、计数它。
                # 窗口等满仍没有那样的帧时，它按既有语义作为"最强的一帧"返回
                # （见下方超时分支），诊断写明它没有越过派发游标。
                if candidate.frame_id != before_cursor_newest:
                    before_cursor_newest = candidate.frame_id
                    frames_before_cursor += 1
            if candidate is not None:
                if usable:
                    if first_new_frame_after_ns is None:
                        first_new_frame_after_ns = time.monotonic_ns() - started_ns
                    if newest is None or candidate.frame_id != newest.frame_id:
                        # "等到了第几帧"必须只数**不同的**新帧：同一个候选在
                        # 轮询里被反复读到不算新的观察。
                        frames_seen += 1
                        newest = candidate
                    fraction = self._changed_fraction(before_frame, candidate)
                    if (fraction >= self._effect_changed_fraction
                            and passes_cursor is not False):
                        observation = AfterFrameObservation(
                            frame=candidate, changed=True, changed_fraction=fraction,
                            waited_ns=time.monotonic_ns() - started_ns,
                            reason="CHANGED", diagnosis="AFTER_EVIDENCE_CHANGED",
                            first_new_frame_after_ns=first_new_frame_after_ns,
                            wait_ns=wait_ns, frames_seen=frames_seen,
                            dispatch_cursor=cursor_label,
                            frames_advanced_before_cursor=frames_before_cursor,
                        )
                        if not observation.strictly_after(before_frame):
                            raise RuntimeError(
                                "after-frame invariant violated: the observed frame "
                                "must be a new capture strictly later than the before frame")
                        return observation
                    if fraction > strongest_fraction:
                        strongest, strongest_fraction = candidate, fraction
                        strongest_before_cursor = passes_cursor is False
            if time.monotonic_ns() >= deadline:
                waited_ns = time.monotonic_ns() - started_ns
                if strongest is None:
                    if frames_seen:
                        # 不变量：看到过新帧就不可能落到"没有任何新帧"。
                        # 如实返回那帧（未变化路径），绝不判不可用。
                        return AfterFrameObservation(
                            frame=newest, changed=False, changed_fraction=0.0,
                            waited_ns=waited_ns, reason="UNCHANGED",
                            diagnosis="ENVIRONMENT_NO_EFFECT",
                            first_new_frame_after_ns=first_new_frame_after_ns,
                            wait_ns=wait_ns, frames_seen=frames_seen,
                            dispatch_cursor=cursor_label,
                            frames_advanced_before_cursor=frames_before_cursor,
                        )
                    # 器官级：声明推导出的窗口已经等满、且窗口内 frame_id 从未
                    # 推进——这才是"不可用"（再等也拿不到真实后果）。
                    return AfterFrameObservation(
                        frame=None, changed=False, changed_fraction=0.0,
                        waited_ns=waited_ns, reason="NO_FRAME",
                        # 观察流确实在推进、只是从未越过派发游标时，病因写清楚：
                        # 这不是"器官停了"，而是"还没有任何一帧是动作之后的"。
                        diagnosis=("NO_FRAME_AFTER_DISPATCH_CUT"
                                   if frames_before_cursor
                                   else "OBSERVER_STREAM_STALLED"),
                        first_new_frame_after_ns=None,
                        wait_ns=wait_ns, frames_seen=0,
                        dispatch_cursor=cursor_label,
                        frames_advanced_before_cursor=frames_before_cursor,
                    )
                too_early = waited_ns < int(self._motion_period_seconds * 1_000_000_000)
                # 既有语义不变：窗口等满时返回窗口内**最强**的真实一帧；达到
                # 变化阈值的帧本来会在上面立即返回（那时它必须晚于派发游标），
                # 因此这里的 changed 仍是"这一帧是否达到阈值"。只比动作前帧新、
                # 没有越过派发游标的帧另有如实诊断：它是观测事实，不是因果后果。
                reached_threshold = strongest_fraction >= self._effect_changed_fraction
                return AfterFrameObservation(
                    frame=strongest, changed=reached_threshold,
                    changed_fraction=max(0.0, strongest_fraction),
                    waited_ns=waited_ns, reason=(
                        "CHANGED" if reached_threshold else "UNCHANGED"),
                    diagnosis=("AFTER_FRAME_NOT_AFTER_DISPATCH_CUT"
                               if reached_threshold and strongest_before_cursor
                               else ("OBSERVATION_TOO_EARLY" if too_early
                                     else "ENVIRONMENT_NO_EFFECT")),
                    first_new_frame_after_ns=first_new_frame_after_ns,
                    wait_ns=wait_ns, frames_seen=frames_seen,
                    dispatch_cursor=cursor_label,
                    frames_advanced_before_cursor=frames_before_cursor,
                )
            time.sleep(self._effect_poll_seconds)

    def _packet_from_sample(self, sample: FrameSampleView) -> FramePacket:
        """Create a durable artifact boundary carrying the declared target.

        ``source`` stays the capture transport label; the packet's
        ``target_id`` is the body's own declared target identity, so the
        durable frame evidence and the evidence-pool entry name one target
        (unified-contract law).  A sample that carries a **declared**
        per-observation identity (a body whose declared partition manifest maps
        the reading position to a partition) passes it through verbatim;
        otherwise the run-level declaration is read once from the descriptor --
        never from a frame id, a transport label or a caller string.  Samples
        without such a declaration are byte-for-byte the old behavior.
        """
        carried = str(getattr(sample, "target_id", "") or "")
        target_id = (carried if is_canonical_declared_target_identity(carried)
                     else self._declared_target_identity())
        return FramePacket.from_frozen_pixels(
            frame_id=sample.frame_id,
            mono_ns=sample.mono_ns,
            pixels=sample.pixels,
            source="continuous-observer",
            target_id=target_id,
            # The sample carries the capture backend's own arrival sequence; it
            # is copied verbatim (never re-derived) so the body's causal
            # verifier sees the same counter the transport reported.
            sequence=getattr(sample, "sequence", None),
            # 载荷种类同样**逐字照抄**采样自己的声明：声明了别的观察编码的通道
            # （例如文字）在这里不能被重新标成画面；未声明的采样按既有画面契约
            # （`bgra-image`/`BGRA`），既有环境因此逐位不变。
            payload_kind=str(getattr(sample, "payload_kind", "bgra-image")),
            color_order=(
                str(getattr(sample, "payload_label", "")) or "BGRA"),
        )

    def _settle_prediction(
        self,
        episode: LearningEpisode,
        verification: VerificationOutcome,
        transition: BodyTransition,
        verification_event: CanonicalEvent,
    ) -> SettlementView:
        assert self.ledger is not None and self._pending is not None
        identity = self._pending
        status = verification.status if verification.status in {
            "VERIFIED",
            "FAILED",
            "INCONCLUSIVE",
        } else "INCONCLUSIVE"
        with _phase_span(self, "settle.ledger"):
            settlement = self.ledger.submit_outcome(
                OutcomeFact(
                    raw_status=status,
                    values=(float(transition.reward),),
                    prediction_id=identity.prediction_id,
                    trace_id=identity.trace_id,
                    source_scope="external",
                    sim_only=False,
                    evidence={
                        "episode_id": episode.episode_id,
                        "episode_hash": episode.content_hash,
                        "verification_event_id": verification_event.event_id,
                        "transition_hash": transition.transition_id,
                    },
                ),
                prediction_id=identity.prediction_id,
                trace_id=identity.trace_id,
                command_id=f"production:{self.config.session_id}:settle:{identity.prediction_id}",
                operation_id=f"production:{self.config.session_id}:settlement:{episode.episode_id}",
            )
        self._subject_boundary.record(
            event="settled", environment_id=self.environment_id,
            session_id=self.config.session_id, generation_id=self.config.generation,
            ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id,
            trace_id=identity.trace_id, lifecycle_state=settlement.entry.lifecycle_state.value,
            ledger_sequence=settlement.ledger_sequence,
            refs={"episode_id": episode.episode_id, "verification_event_id": verification_event.event_id},
        )
        return settlement

    def _settle_unobserved_prediction(
        self,
        transition: BodyTransition,
        verification_event: CanonicalEvent,
        reason: str,
    ) -> SettlementView:
        """把一次缺少动作后证据的转移结算为 INCONCLUSIVE（fail-closed）。"""
        assert self.ledger is not None and self._pending is not None
        identity = self._pending
        with _phase_span(self, "settle.ledger"):
            settlement = self.ledger.submit_outcome(
                OutcomeFact(
                    raw_status="INCONCLUSIVE",
                    values=(float(transition.reward),),
                    prediction_id=identity.prediction_id,
                    trace_id=identity.trace_id,
                    source_scope="external",
                    sim_only=False,
                    evidence={
                        "episode_id": None,
                        "verification_event_id": verification_event.event_id,
                        "transition_hash": transition.transition_id,
                        "after_observation": reason,
                    },
                ),
                prediction_id=identity.prediction_id,
                trace_id=identity.trace_id,
                command_id=f"production:{self.config.session_id}:settle:{identity.prediction_id}",
                operation_id=(
                    f"production:{self.config.session_id}:settlement:unobserved:"
                    f"{transition.transition_id[:16]}"
                ),
            )
        self._subject_boundary.record(
            event="settled", environment_id=self.environment_id,
            session_id=self.config.session_id, generation_id=self.config.generation,
            ledger_id=self.ledger.ledger_id, prediction_id=identity.prediction_id,
            trace_id=identity.trace_id, lifecycle_state=settlement.entry.lifecycle_state.value,
            ledger_sequence=settlement.ledger_sequence,
            refs={"verification_event_id": verification_event.event_id,
                  "transition_hash": transition.transition_id},
        )
        return settlement

    # ==================================================================
    # Live subject host: one continuous loop over the attached body.
    # ==================================================================

    @property
    def cognition(self) -> SubjectCognition:
        return self._cognition

    @property
    def precision(self):
        return self._cognition.precision

    @property
    def novelty(self):
        return self._cognition.novelty

    @property
    def schema_growth(self):
        return self._cognition.growth

    @property
    def binding(self):
        return self._cognition.binding

    @property
    def evidence_pool(self) -> tuple[Mapping[str, Any], ...]:
        return self._cognition.evidence_view()

    @property
    def pending_predictions(self) -> tuple[str, ...]:
        if self.ledger is None:
            return ()
        return tuple(entry.prediction_id for entry in self.ledger.get_pending())

    def learner_admission_report(self) -> dict[str, Any]:
        """Read-only statistics of the one run-bound admission criterion.

        Recomputed from durable evidence on every call: every persisted episode
        is resolved by the *same* ``EpisodeAdmissionResolver`` the constructor
        learner recovery, the DN evidence recovery and the live settle path use,
        so the report cannot state a different criterion than the consumers.

        Episodes the current run declared are in-run rows; everything else is a
        recovery row (a historical run's declaration, a legacy episode, or
        evidence too damaged to bind).  Legacy episodes keep their old credit
        and are reported explicitly as ``recovery_legacy`` -- never as
        new-training admission.  The report grants and revokes nothing.
        """
        gate = bool(self.cognition.learning_enabled)
        run_id = self._run_id
        bindings, chain_verified = self._verified_run_bindings()
        if run_id is not None:
            # This run's start boundary was written by this boot through the
            # store's lifecycle lock; it is a member of the same chain under the
            # same session/environment binding rule (no current-run bypass).
            bindings.setdefault(
                run_id, (self.config.session_id, self.environment_id))
        resolver = EpisodeAdmissionResolver(
            assembler=self.assembler, run_bindings=bindings,
            run_chain_verified=chain_verified, current_run_id=run_id)
        report: dict[str, Any] = {
            "schema": ADMISSION_SCHEMA,
            "run_id": run_id,
            "run_chain_verified": chain_verified,
            "gate": gate,
            "run_admitted": 0,
            "run_refused": 0,
            "recovery_admitted": 0,
            "recovery_refused": 0,
            "recovery_legacy": 0,
            "legacy_episode_ids": [],
            "refusals": [],
        }
        for episode in self.episodes.load_all():
            decision = resolver.resolve(
                episode, self._load_episode_events(episode))
            if decision.legacy:
                report["recovery_legacy"] += 1
                report["legacy_episode_ids"].append(episode.episode_id)
                continue
            if decision.decision == "refused":
                if decision.scope == "run":
                    report["run_refused"] += 1
                else:
                    report["recovery_refused"] += 1
                report["refusals"].append({
                    "episode_id": episode.episode_id,
                    "reason": decision.reason,
                    "scope": decision.scope,
                })
                continue
            if decision.scope == "run":
                report["run_admitted"] += 1
            else:
                report["recovery_admitted"] += 1
        return report

    @property
    def drive_state_node_id(self) -> str | None:
        return self._cognition.drive_state_node_id()

    @property
    def continuous_runtime(self) -> ContinuousSubjectRuntime | None:
        return self._continuous_runtime

    def _cognition_emit(self, source: str, payload: Mapping[str, Any],
                        permission_scope: str = "production") -> None:
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source=source,
            payload=dict(payload),
        )

    def governed_memory_decision(
        self,
        *,
        allowed_actions: tuple[int, ...],
        values: tuple[float, ...],
        target_values: tuple[float, ...] | None = None,
        logical_tick: int | None = None,
        holdout_event_ids: tuple[str, ...] = (),
    ):
        """Consume governed experience on the shared production timeline."""
        from xiaomeng.memory.governance import (
            DecisionStatus, GovernanceClock, SelectionRequest,
        )
        store = self.governed_memory
        if store is None or self.ledger is None:
            return None
        if not self._learning_gate_open():
            # 治理记忆是学习写入（选举/时钟/持久同步）：冻结运行不产生也不消费
            # 记忆决策，Drive 的推理与访问照旧继续。
            return None
        if not isinstance(allowed_actions, tuple) or not allowed_actions:
            raise ValueError("allowed_actions must be a non-empty tuple")
        values = tuple(float(value) for value in values)
        target = values if target_values is None else tuple(float(v) for v in target_values)
        if len(values) != len(target) or not values:
            raise ValueError("memory request vectors must be non-empty and equal")
        tick = int(logical_tick or 0)
        if tick < 0:
            raise ValueError("logical_tick must be non-negative")
        epoch = int.from_bytes(
            hashlib.sha256(str(self.config.generation).encode("utf-8")).digest()[:8],
            "big")
        clock = GovernanceClock(clock_epoch=epoch, mono_tick=tick)
        try:
            store.advance_clock(clock)
            if getattr(self.ledger, "ledger_id", None) == store.ledger_id:
                if getattr(store, "_durable", False):
                    # §R 阶段 2（只在显式声明时）：同步从"每周期一次"改成**有界节拍**
                    # （每 `LIVE_OFFLOAD_MEMORY_SYNC_INTERVAL` 个已结算转移最多一次），
                    # 其余周期用上一次同步完成的状态做决策。判据/权重/门一行未改；
                    # 唯一变化是**决策输入的新鲜度**（滞后 ≤ 16 个转移），如实计数。
                    if self._live_offload is not None and self._memory_sync_due():
                        with _phase_span(self, "offload.memory_sync"):
                            store.synchronize_durable(self.ledger)
                        self._note_memory_sync_done()
                    elif self._live_offload is not None:
                        self._offload_memory_sync_skipped += 1
                    else:
                        store.synchronize_durable(self.ledger)
                else:
                    store.synchronize(self.ledger)
            request = SelectionRequest(
                request_id=(f"subject-memory:{self.config.data_root.name}:{tick}:"
                            f"{self._subject_core.revision}"),
                environment_id=self.environment_id, values=values,
                target_values=target,
                allowed_actions=tuple(int(action) for action in allowed_actions),
                permission_scope=store.permission_scope,
                holdout_event_ids=tuple(str(item) for item in holdout_event_ids),
                clock=clock,
            )
            decision = store.decide(request)
            if decision.status is DecisionStatus.DECIDED:
                store.select(request)
            return decision
        except Exception:  # noqa: BLE001 - memory is an optional signal
            return None

    def _object_production_declaration(self) -> ObjectProductionDeclaration:
        """§AK：把那条对象级绑定的**声明**拼出来（四个输入全部取自既有声明）。

        * **产出维名**：配置里声明的那一条。它必须在本通道**声明的观察维序**里
          （否则失败闭合，拒绝启动——一条指向不存在的维的声明必然是空转的）；
        * **该维的声明空值**：观察编码合同**自己声明的** ``absent_value``；取不到就
          如实传 ``None``（那时只按"非正数 ⇒ 没有这条符号事实"判，规则写进记录）；
        * **门**：E2 的**已声明映射**里映射到 ``open`` 的判定 token（逐字来自那份
          声明，**不在这里另写一份映射**）；
        * **新鲜度上界**：**既有的** ``MAX_EVIDENCE_WINDOW``（不新增数字）。
        """
        dimension = self.config.drive_object_production_binding
        declared = tuple(getattr(self, "_observation_dimensions", ()) or ())
        if dimension not in declared:
            raise ValueError(
                f"drive_object_production_binding names the observation dimension "
                f"{dimension!r}, which is not part of this channel's declared "
                f"observation dimensions; a declaration pointing at a dimension "
                f"that does not exist would be silently inert, so it is refused")
        policy = self.config.dn_teaching_modulator_policy
        if policy is None:  # pragma: no cover - `__post_init__` 已拒绝
            raise ValueError(
                "drive_object_production_binding requires the declared teaching "
                "modulator: the gate has exactly one declared source")
        open_verdicts = tuple(
            token for token, gate in TEACHING_MODULATOR_MAPPING_RULES[policy.mapping]
            if gate == TEACHING_MODULATOR_GATE_OPEN)
        parameters = getattr(
            getattr(self, "_observation_encoding", None), "parameters", None)
        absent = None
        if isinstance(parameters, Mapping):
            raw = parameters.get("absent_value")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                absent = float(raw)
        return ObjectProductionDeclaration(
            produced_dimension=str(dimension), absent_value=absent,
            gate_open_verdicts=open_verdicts,
            freshness_steps=int(MAX_EVIDENCE_WINDOW))

    def create_drive(self, **drive_kwargs: object) -> DriveSelector:
        """Build the autonomous drive over the shared cognition object.

        身体**声明**了"情境条件化后果"机制时（见
        `consequence_conditioning_declaration`），这里按同一份声明把 Drive 建成
        条件化模式，并同时打开选择轨迹：轨迹只保存这一次选择**已经算出**的信号
        （不改变任何判定/打分），使"哪次产出、哪个情境、什么判定、如何影响后续
        选择"在数据根里可以直接读到。没有声明时一行都不多（旧路径逐位不变）。

        身体声明了**目标匹配**通道时（见 `declared_goal_matching`），同一份声明
        逐字交给 Drive，并同样打开选择轨迹：轨迹里逐候选写出"目标段来源标注、
        预测与目标的距离、这一项的取值"，使这一项可以**独立复算**。没有声明时
        一行都不多（旧路径逐位不变）。
        """
        declaration = self.consequence_conditioning_declaration()
        if declaration is not None:
            drive_kwargs.setdefault("consequence_conditioning", True)
            # 声明了哪条机制就把它逐字交给 Drive（v1/v2 只差这条声明；未知 id 在
            # Drive 构造里失败闭合，绝不静默回退到 v1）。
            drive_kwargs.setdefault(
                "consequence_conditioning_mechanism", declaration.mechanism)
            # 声明了聚合方式就逐字交给 Drive（缺省不声明 = 今天的行为；未知取值
            # 在 Drive 构造里失败闭合）。
            aggregation = self.situation_aggregation_declaration()
            if aggregation is not None:
                drive_kwargs.setdefault(
                    "situation_aggregation", aggregation["aggregation"])
            fact_source = self.situation_fact_source_declaration()
            if fact_source is not None:
                drive_kwargs.setdefault(
                    "situation_fact_source", fact_source["fact_source"])
            drive_kwargs.setdefault("trace_selections", True)
        # 声明的"一次暴露即绑定"路径（§D/D2）：显式声明时才交给 Drive，并同样打开
        # 选择轨迹（轨迹里逐候选写下题身份、绑定计数、证据引用与回滚计划）。没有
        # 声明时一行都不多（旧路径逐位不变）。
        if self.config.drive_verified_binding:
            # §F/F2：绑定键 = **判定落进的那道题**，只有能在选择那一刻把这道题钉住
            # 的绑题规则才让它存在。规则清单属于环境自己的声明（身体回答
            # `judged_problem_binding_pins`，主体层不认识任何具体规则）：选不出
            # 一条能钉住的规则时**拒绝启动**，绝不发一条注定静默失效的声明。
            body = getattr(self, "window", None)
            pins = getattr(body, "judged_problem_binding_pins", None)
            if callable(pins) and not pins():
                raise ValueError(
                    "--drive-verified-binding needs a judged-problem rule that "
                    "pins the judged problem at selection time: the declared "
                    "binding cannot be read before the dispatch, so the binding "
                    "key would never match the judged one (the declaration is "
                    "refused instead of being silently inert)")
            drive_kwargs.setdefault("verified_binding", True)
            drive_kwargs.setdefault("trace_selections", True)
        if self.config.drive_object_production_binding is not None:
            # §AK：对象级声明（键 = E1b 的 `object_token`、值 = 她那次被验证的产出）。
            # 三个输入**全部取自既有声明**，本工作项不新增任何数字：
            #   * 产出维名：**配置里声明的那一条**（入口已核对它在本通道声明的观察维序里）；
            #   * 该维的声明空值：观察编码合同**自己声明的** `absent_value`（取不到就
            #     如实不传 ⇒ 只按"非正数 ⇒ 没有这条符号事实"判，同样写在记录里）；
            #   * 门：E2 的 `TeachingModulatorPolicy` **已声明映射**里映射到 open 的
            #     判定 token（逐字来自那份声明；没有 E2 时 `__post_init__` 已拒绝启动）；
            #   * 新鲜度上界：**既有的** `MAX_EVIDENCE_WINDOW`（不新增数字）。
            declaration = self._object_production_declaration()
            drive_kwargs.setdefault("object_production_binding", declaration)
            drive_kwargs.setdefault("verified_binding", True)
            drive_kwargs.setdefault("trace_selections", True)
        if self.config.drive_internal_value is not None:
            # 内部价值通道：声明它 ⇒ Drive 侧出现一条**有界**打分项（不是门、不是目标）。
            drive_kwargs.setdefault(
                "internal_value_mode", self.config.drive_internal_value)
            drive_kwargs.setdefault("trace_selections", True)
        if self.config.drive_candidate_telemetry:
            # §AO：逐候选耐久遥测（只在声明时交给 Drive，并打开选择轨迹——轨迹是这
            # 一份记录唯一的取数路径，与既有各条声明同一条形状）。没有声明时一行都
            # 不多（事件与池条目逐字节不变）。
            drive_kwargs.setdefault("candidate_telemetry", True)
            drive_kwargs.setdefault("trace_selections", True)
        goal = self.declared_goal_matching()
        if goal is not None:
            # 目标匹配：机制 id、定位器与它的参数逐字交给 Drive（未知 id / 未知
            # 定位器在 Drive 构造里失败闭合，绝不静默回退）。目标段本身由身体
            # 每一帧声明，Drive 在选择时经 `declared_goal_segment()` 读它。
            drive_kwargs.setdefault("goal_matching", True)
            drive_kwargs.setdefault("goal_matching_mechanism", goal.mechanism)
            drive_kwargs.setdefault(
                "goal_matching_locator", goal.segment_locator)
            drive_kwargs.setdefault(
                "goal_matching_segment_offset", int(goal.segment_offset))
            drive_kwargs.setdefault(
                "goal_matching_segment_length", int(goal.segment_length))
            drive_kwargs.setdefault(
                "goal_matching_distance_scale", float(goal.distance_scale))
            drive_kwargs.setdefault(
                "goal_matching_weight", float(goal.preference_weight))
            drive_kwargs.setdefault("trace_selections", True)
        if self._drive_exploration is not None:
            # 声明的**探索分层与轮转**（缺省关闭）：机制 id 与周期逐字交给 Drive
            # （未知 id / 非法周期在构造里失败闭合，绝不静默回退）。层由记录事实
            # 决定、层内按身体声明的候选次序做可复算轮转；打分一行未改。声明了它
            # 就必须有轨迹（"为什么这一帧选了它不是最高分"要能逐帧复算）。
            drive_kwargs.setdefault("exploration_mechanism",
                                    self._drive_exploration.mechanism)
            drive_kwargs.setdefault("exploration_interval",
                                    int(self._drive_exploration.interval))
            drive_kwargs.setdefault("trace_selections", True)
        # §R 阶段 1（只读）：把本运行的分相计时器交给 Drive，使选择内部的六段
        # （候选/池/核心读/治理记忆/打分循环/逐候选 tie_key）有实测数字。它只是
        # 一个回调，不参与任何选择；没有计时器的宿主（单元测试桩、回放、恢复
        # 重建）拿到的是缺省 None ⇒ 一行观测代码都不执行。
        drive_kwargs.setdefault("phase_observer", self._observe_phase)
        return self._cognition.create_drive(self, **drive_kwargs)

    def _reattach_drive_phase_observer(self, drive: Any) -> None:
        """§R 阶段 1：给（回滚后重建的）选择器重新接上只读计时回调。

        只写一个回调字段，不参与任何选择；没有这个入口的对象静默跳过。
        """
        if drive is None:
            return
        attach = getattr(drive, "attach_phase_observer", None)
        if not callable(attach):
            return
        try:
            attach(self._observe_phase)
        except Exception:  # noqa: BLE001 - 观测接线绝不改变任何行为
            pass

    def drive_exploration_declaration(self) -> dict[str, Any] | None:
        """本次运行声明的探索分层与轮转（没有声明时为 ``None``）。只读。"""
        if self._drive_exploration is None:
            return None
        return self._drive_exploration.to_dict()

    def _drive_exploration_cycle_record(self) -> dict[str, Any] | None:
        """触发这条转移的那次选择上，声明的探索分层与轮转到底做了什么（只读事实）。

        没有声明这条机制时返回 ``None``（事件里连键都不出现：旧路径逐字不变）。
        声明了就把**同一份声明**（机制 / 周期 / 层的判定规则 / 轮转规则）与这一次
        选择的选择序数、是不是探索回合、取到的层、该层按身体声明次序的成员、轮转
        下标、赢家身份、以及普通打分下的最高分身份与是否被替换，逐字写下——于是
        "这一帧为什么选了它不是最高分"可以从事件独立复算。轨迹不可得时如实写
        ``None`` 与稳定原因，绝不用别的东西顶替一次没有读到的选择。
        """
        declaration = self.drive_exploration_declaration()
        if declaration is None:
            return None
        record: dict[str, Any] = {**declaration, "selection": None, "reason": None}
        trace = self._drive_selection_trace()
        if trace is None:
            record["reason"] = (
                "no drive selection trace is available for this cycle; the "
                "exploration turn of the selection is not read from another "
                "source")
            return record
        exploration = trace.get("exploration")
        if not isinstance(exploration, Mapping):
            record["reason"] = (
                "the drive selection trace carries no declared exploration "
                "record for this cycle")
            return record
        record["selection"] = {
            "logical_tick": trace.get("logical_tick"),
            "reason": trace.get("reason"),
            "chosen": (None if trace.get("chosen") is None
                       else dict(trace["chosen"])),
            **{key: exploration.get(key) for key in (
                "selection_ordinal", "turn", "turn_number", "layer",
                "layer_members", "rotation_index", "chosen_action_id",
                "top_score_action_id", "top_score", "top_score_tied",
                "top_score_tied_action_ids", "replaced_top_score",
                "reason", "candidate_tiers")},
        }
        return record

    def declared_goal_matching(self) -> Any:
        """本次运行**声明**的目标匹配通道（没有声明时为 ``None``）。

        声明只从身体描述符的 metadata 读（身体自己的声明），并且逐字段校验：
        机制 id、schema、定位器与它的参数、比较维度、距离尺度、权重都必须是已
        声明的取值，任何不符**失败闭合**（抛错），绝不静默降级成"没有声明"或换
        一条通道。
        """
        descriptor = getattr(self, "descriptor", None)
        metadata = getattr(descriptor, "metadata", None)
        raw = (metadata.get("goal_matching")
               if isinstance(metadata, Mapping) else None)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(
                "the declared goal matching must be a mapping of declared facts; "
                "a malformed declaration is refused instead of being read as "
                "'not declared'")
        declaration = goal_matching_declaration(
            raw.get("mechanism"),
            segment_locator=raw.get("segment_locator"),
            segment_offset=raw.get("segment_offset", 0),
            segment_length=raw.get("segment_length", 1),
            predicted_dimensions=tuple(raw.get("predicted_dimensions") or ()),
            distance_scale=raw.get("distance_scale", 1.0),
            value_range=tuple(raw.get("value_range") or (-1.0, 1.0)),
        )
        if declaration is None:
            raise ValueError(
                "a goal matching declaration must name a mechanism; "
                "'none'/missing inside a declaration document is refused")
        if raw.get("schema") != declaration.schema:
            raise ValueError(
                f"declared goal matching schema {raw.get('schema')!r} is not the "
                f"declared schema {declaration.schema!r}")
        if float(raw.get("preference_weight", -1.0)) != float(
                declaration.preference_weight):
            raise ValueError(
                "the declared goal-matching preference weight "
                f"{raw.get('preference_weight')!r} is not the declared weight "
                f"{declaration.preference_weight!r}; a foreign weight is refused "
                "instead of being clamped")
        return declaration

    def declared_goal_segment(self) -> dict[str, Any] | None:
        """身体**为当前观察**声明的目标段实例，或 ``None``（未声明该通道）。

        目标段由身体自己声明（它知道当前那道语句结束在源的哪里），主体只读结果。
        读回来的实例经 `goal_segment_instance` 逐字段校验（失败闭合）：结构非法
        就抛错——绝不把一份坏声明读成"没有目标"；**目标缺失是一个合法实例**
        （``declared=False`` + 闭集里的稳定原因码），Drive 对它记严格 0.0。
        """
        if self.declared_goal_matching() is None:
            return None
        body = getattr(self, "window", None)
        reader = getattr(body, "declared_goal_segment", None)
        if not callable(reader):
            return None
        instance = reader()
        if instance is None:
            return None
        return goal_segment_instance(instance)

    def consequence_conditioning_declaration(self) -> Any:
        """本次运行**声明**的情境条件化机制（没有声明时为 ``None``）。

        声明只从身体描述符的 metadata 读（身体自己的声明），并且逐字段校验：
        机制 id、schema、情境轴都必须是本层已声明的取值，任何不符**失败闭合**
        （抛错），绝不静默降级成"没有声明"或换一条机制。
        """
        descriptor = getattr(self, "descriptor", None)
        metadata = getattr(descriptor, "metadata", None)
        raw = (metadata.get("consequence_conditioning")
               if isinstance(metadata, Mapping) else None)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(
                "the declared consequence conditioning must be a mapping of "
                "declared facts; a malformed declaration is refused instead of "
                "being read as 'not declared'")
        declaration = mechanism_declaration(raw.get("mechanism"))
        if declaration is None:
            raise ValueError(
                "a consequence conditioning declaration must name a mechanism; "
                "'none'/missing inside a declaration document is refused")
        if raw.get("schema") != declaration.schema:
            raise ValueError(
                f"declared consequence conditioning schema {raw.get('schema')!r} "
                f"is not the declared schema {declaration.schema!r}")
        if raw.get("situation_axis") != declaration.situation_axis:
            raise ValueError(
                f"declared situation axis {raw.get('situation_axis')!r} is not "
                f"the declared axis {declaration.situation_axis!r}; conditioning "
                "on an undeclared axis is refused")
        return declaration

    def situation_aggregation_declaration(self) -> dict[str, Any] | None:
        """本次运行**声明**的情境键聚合方式（没有声明时为 ``None``）。

        只从身体描述符的 metadata 读（身体自己的声明）：取值必须在闭集里、且只在
        声明了 v2 时才有意义；任何不符**失败闭合**（抛错），绝不静默降级成"没有
        声明"或换一种聚合。
        """
        descriptor = getattr(self, "descriptor", None)
        metadata = getattr(descriptor, "metadata", None)
        raw = (metadata.get("situation_aggregation")
               if isinstance(metadata, Mapping) else None)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(
                "the declared situation aggregation must be a mapping of "
                "declared facts; a malformed declaration is refused instead of "
                "being read as 'not declared'")
        aggregation = require_declared_aggregation(raw.get("aggregation"))
        declaration = situation_aggregation_declaration(aggregation)
        if raw.get("schema") != declaration["schema"]:
            raise ValueError(
                f"declared situation aggregation schema {raw.get('schema')!r} "
                f"is not the declared schema {declaration['schema']!r}")
        conditioning = self.consequence_conditioning_declaration()
        if conditioning is None                 or conditioning.mechanism != (
                    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2):
            raise ValueError(
                "a situation aggregation declaration requires "
                f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; it is "
                "refused for any other declaration")
        return declaration

    def situation_fact_source_declaration(self) -> dict[str, Any] | None:
        """本次运行**声明**的情境事实来源（没有声明时为 ``None``）。

        只从身体描述符的 metadata 读（身体自己的声明）：取值必须在闭集里、只在声明了
        v2 时成立、且派发时刻来源只能与 ``pending-only`` 聚合一起声明；任何不符
        **失败闭合**（抛错），绝不静默降级成"没有声明"或换一个来源。
        """
        descriptor = getattr(self, "descriptor", None)
        metadata = getattr(descriptor, "metadata", None)
        raw = (metadata.get("situation_fact_source")
               if isinstance(metadata, Mapping) else None)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(
                "the declared situation fact source must be a mapping of "
                "declared facts; a malformed declaration is refused instead of "
                "being read as 'not declared'")
        source = require_declared_fact_source(raw.get("fact_source"))
        aggregation = self.situation_aggregation_declaration()
        declaration = situation_fact_source_declaration(
            source,
            aggregation=(
                SITUATION_AGGREGATION_BY_TARGET_PENDING if aggregation is None
                else aggregation["aggregation"]))
        if raw.get("schema") != declaration["schema"]:
            raise ValueError(
                f"declared situation fact source schema {raw.get('schema')!r} "
                f"is not the declared schema {declaration['schema']!r}")
        conditioning = self.consequence_conditioning_declaration()
        if conditioning is None                 or conditioning.mechanism != (
                    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2):
            raise ValueError(
                "a situation fact source declaration requires "
                f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; it is "
                "refused for any other declaration")
        return declaration

    def declared_situation_fact(self) -> dict[str, Any] | None:
        """身体**此刻自己声明**的情境事实，或 ``None``（取不到就是取不到）。

        这是池条目 ``situation_facts`` 的**同一份事实、同一条取用路径**
        （``self_observation.situation``），只是**在派发/选择这一刻**读一次：选择侧
        用它拼情境键，本周期写耐久池条目时用**同一份捕获**，于是"选择用的键 == 记录
        落进的键"。

        只有声明了 ``dispatch-time-declaration`` 且声明了 v2 + ``pending-only`` 时才
        返回事实；任何其它情况返回 ``None``（调用方按今天的行为回落，绝不推断）。
        """
        try:
            declaration = self.situation_fact_source_declaration()
        except ValueError:
            raise
        if declaration is None or declaration["fact_source"] != (
                SITUATION_FACT_SOURCE_DISPATCH_DECLARATION):
            return None
        facts = self._declared_situation_facts()
        if facts is None:
            return None
        # 本周期写耐久池条目时用**同一份捕获**（选择键 == 记录键）。
        self._cycle_declared_situation_fact = dict(facts)
        return facts

    def _situation_facts_for_pool_entry(self) -> dict[str, Any] | None:
        """本周期池条目要写的声明情境事实（逐字）。

        声明了"派发时刻来源"时，用**选择那一刻**捕获的同一份事实（这样"选择用的键"
        与"记录落进的键"必然是同一个）；其它情况仍如实读一次（今天的行为）。
        """
        cached = getattr(self, "_cycle_declared_situation_fact", None)
        if isinstance(cached, Mapping) and cached:
            facts = dict(cached)
        else:
            facts = self._declared_situation_facts()
        if not facts:
            return facts
        # **判定的那道题**（§D/D2，§F/F2）：环境把产出绑到某个具体题时，这条判定的
        # "题身份"必须是被判的那道题，而不是"派发时恰好打开的那道题"——后者每次
        # 呈现都不同（坑 6 的同一根因），按它绑定等于每道题只看一次就忘。
        #
        # 摘要**不在运行时算**：身体在派发时用**唯一实现**
        # （`problem_identity_for_statement`）算好、逐字写进同一条判定账目
        # （`judged_problem_binding.statement_digest`），选择侧读的是**同一份事实的
        # 同一个摘要**（身体自己的 `declared_judged_problem_identity`）。运行时只照抄
        # ——两侧各算一遍就必然错开（这正是 §F 要修的那件事）。
        binding = self._judged_problem_binding_fact()
        if binding is not None:
            facts[PROBLEM_IDENTITY_FACT_KEY] = binding
            facts["problem_identity_source"] = "judged-problem-binding"
        return facts

    def _judged_problem_binding_fact(self) -> str | None:
        """这次判定被判的那道题的**内容摘要**（身体自己的绑定实现给出的那个），或 ``None``。

        唯一来源是环境验证记录里的 ``judged_problem_binding``：那是**判定自己**落账的
        那道题（派发绑的那道题），摘要由身体用唯一实现算出并逐字写在同一份记录里。
        取不到就不改键，绝不推断一道题、也绝不在运行时重算一遍摘要。
        """
        record = getattr(self, "_last_environment_verification", None)
        if not isinstance(record, Mapping):
            return None
        binding = record.get("judged_problem_binding")
        if not isinstance(binding, Mapping):
            return None
        digest = binding.get("statement_digest")
        if isinstance(digest, str) and digest:
            return digest
        return None

    def _consequence_conditioning_cycle_record(self) -> dict[str, Any] | None:
        """这条转移所属的那次选择上，条件化机制到底读到了什么（只读事实）。

        没有声明这条机制时返回 ``None``（事件里连键都不出现：旧路径逐字不变）。
        声明了就对每一条候选如实写下：情境身份、该 (情境, 动作身份) 的判定分布
        （VERIFIED / FAILED / INCONCLUSIVE / 未声明判定的条数）、偏好、进入打分的
        有界项与最终分。轨迹不可得时如实写 ``None`` 与稳定原因——绝不用别的东西
        顶替一次没有记录的选择。
        """
        declaration = self.consequence_conditioning_declaration()
        if declaration is None:
            return None
        record: dict[str, Any] = {
            **declaration.to_dict(),
            "selection": None,
            "reason": None,
        }
        aggregation = self.situation_aggregation_declaration()
        if aggregation is not None:
            # 声明的聚合方式（同一份声明，不做第二套解读；未声明时事件里连这个键
            # 都不出现）。
            record["situation_aggregation"] = aggregation
        fact_source = self.situation_fact_source_declaration()
        if fact_source is not None:
            record["situation_fact_source"] = fact_source
        trace = self._drive_selection_trace()
        if trace is None:
            record["reason"] = (
                "no drive selection trace is available for this cycle; the "
                "conditioned facts of the selection are not read from another "
                "source")
            return record
        declared = trace.get("consequence_conditioning") or {}
        candidates = []
        for item in trace.get("candidates") or ():
            if not isinstance(item, Mapping):
                continue
            conditioned = item.get("situation_consequence")
            candidates.append({
                "action_type": item.get("action_type"),
                "action_id": item.get("action_id"),
                "parameters": dict(item.get("parameters") or {}),
                "score": item.get("score"),
                "situation_consequence": (None if not isinstance(
                    conditioned, Mapping) else dict(conditioned)),
            })
        record["selection"] = {
            "logical_tick": trace.get("logical_tick"),
            "reason": trace.get("reason"),
            "situation": declared.get("situation"),
            "situation_declared": bool(declared.get("situation_declared")),
            "chosen": (None if trace.get("chosen") is None
                       else dict(trace["chosen"])),
            "candidates": candidates,
        }
        if declaration.mechanism == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
            # 声明的聚合方式（轨迹里逐字相同的一份）与打平裁决。**只在 v2 出现**：
            # v1 的结算事件形状逐位不变。坏记录带稳定原因，绝不静默当成"没有打平"。
            declared_aggregation = declared.get("situation_aggregation")
            record["selection"]["situation_aggregation"] = (
                None if not isinstance(declared_aggregation, Mapping)
                else dict(declared_aggregation))
            # 这一次选择用的是哪一来源（"派发时刻的身体声明" / "上一条已结算条目" /
            # "身体声明不可得，已回落"）——与键本身一起落进事件，可逐条复算。
            record["selection"]["situation_source"] = declared.get(
                "situation_source")
            tie_break = declared.get("tie_break")
            try:
                tie_break_record = (None if tie_break is None
                                    else read_tie_break(tie_break))
                tie_break_reason = None
            except ValueError as exc:
                tie_break_record = None
                tie_break_reason = f"{type(exc).__name__}: {exc}"
            record["selection"]["tie_break"] = tie_break_record
            record["selection"]["tie_break_reason"] = tie_break_reason
        return record

    def _goal_matching_cycle_record(self) -> dict[str, Any] | None:
        """这条转移所属的那次选择上，目标匹配通道到底读到了什么（只读事实）。

        没有声明这条通道时返回 ``None``（事件里连键都不出现：旧路径逐字不变）。
        声明了就把**同一份声明**（机制、定位器与参数、比较维度、距离尺度、权重）
        与这一次选择的目标段实例逐字写下，并对每一条候选写出：目标段来源标注、
        预测与目标的距离、这一项的取值、以及失败闭合路径（缺失 / 没有成员预测出
        被比较的那一维）。轨迹不可得时如实写 ``None`` 与稳定原因——绝不用别的东西
        顶替一次没有读到的选择。
        """
        declaration = self.declared_goal_matching()
        if declaration is None:
            return None
        subgraph = self._dn_subgraph
        record: dict[str, Any] = {
            **declaration.to_dict(),
            # 本次运行声明的**动作参数身份坐标**（同一份声明，只读；未声明时这个键
            # 根本不出现，轨迹逐字节与今天相同）：轨迹因此能直接回答"候选的码里
            # 那条身份坐标是什么、它是怎么声明的"，不必去猜另一套口径。
            **_declared_identity_coordinates_report(
                getattr(subgraph, "shape", None)),
            "selection": None,
            "reason": None,
        }
        trace = self._drive_selection_trace()
        if trace is None:
            record["reason"] = (
                "no drive selection trace is available for this cycle; the goal "
                "segment of the selection is not read from another source")
            return record
        declared = trace.get("goal_matching") or {}
        candidates = []
        for item in trace.get("candidates") or ():
            if not isinstance(item, Mapping):
                continue
            matched = item.get("goal_match")
            candidates.append({
                "action_type": item.get("action_type"),
                "action_id": item.get("action_id"),
                "parameters": dict(item.get("parameters") or {}),
                "score": item.get("score"),
                "goal_match": (None if not isinstance(matched, Mapping)
                               else dict(matched)),
            })
        record["selection"] = {
            "logical_tick": trace.get("logical_tick"),
            "reason": trace.get("reason"),
            "goal_segment": (None if not isinstance(
                declared.get("goal_segment"), Mapping)
                else dict(declared["goal_segment"])),
            "goal_declared": bool(declared.get("goal_declared")),
            "chosen": (None if trace.get("chosen") is None
                       else dict(trace["chosen"])),
            "candidates": candidates,
        }
        return record

    def _verified_binding_cycle_record(self) -> dict[str, Any] | None:
        """这条转移所属的那次选择上，"一次暴露即绑定"这条路径到底读到了什么。

        §F/F1：每次选择的绑定事实只活在轨迹里（轨迹又被下一次选择覆盖），因此这条
        记录逐周期落进**耐久证据**（结算事件 + 证据池条目）：这一周期的题身份、绑定
        项非零的候选及其取值、"绑定项最高的候选"是否被提出 / 是否被选中、没被选中时
        被哪一项盖过（逐分量对照），以及这一次的键是不是**同一个**（读侧身份记录）。

        没有声明这条路径时返回 ``None``（事件里连键都不出现：旧路径逐字不变）。
        轨迹不可得时如实写 ``None`` 与稳定原因——绝不用别的东西顶替一次没有读到的
        选择。记录大小有界：候选条目 ≤ 本周期提出的候选数，分量表固定。
        """
        if not self.config.drive_verified_binding:
            return None
        record: dict[str, Any] = {
            "schema": VERIFIED_BINDING_SCHEMA,
            "mechanism": VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION,
            "declared_by": "drive-verified-binding",
            "selection": None,
            "reason": None,
        }
        trace = self._drive_selection_trace()
        if not isinstance(trace, Mapping):
            record["reason"] = (
                "no drive selection trace is available for this cycle; the "
                "binding facts of the selection are not read from another source")
            return record
        declared = trace.get("verified_binding")
        if not isinstance(declared, Mapping):
            record["reason"] = (
                "the selection trace carries no verified-binding facts; this "
                "cycle's selection ran without the declared path")
            return record
        cycle_facts = declared.get("cycle_facts")
        try:
            record.update({
                "problem": declared.get("problem"),
                "problem_declared": bool(declared.get("problem_declared")),
                "problem_identity": (None if not isinstance(
                    declared.get("problem_identity"), Mapping)
                    else dict(declared["problem_identity"])),
                "binding_rule": declared.get("binding_rule"),
                "withdrawal_rule": declared.get("withdrawal_rule"),
                "preference_weight": declared.get("preference_weight"),
                "penalty_max_fraction": declared.get("penalty_max_fraction"),
                "changed_by_this_path": declared.get("changed_by_this_path"),
                "cycle_facts": (None if not isinstance(cycle_facts, Mapping)
                                else json.loads(json.dumps(
                                    dict(cycle_facts), ensure_ascii=False))),
                "selection": {
                    "logical_tick": trace.get("logical_tick"),
                    "reason": trace.get("reason"),
                    "chosen": (None if trace.get("chosen") is None
                               else dict(trace["chosen"])),
                },
            })
        except Exception as exc:  # noqa: BLE001 - 只读观测绝不许弄坏循环
            record["reason"] = (
                "the per-cycle binding facts could not be copied out of the "
                f"selection trace ({type(exc).__name__}: {exc}); a failing "
                "observability copy never breaks the cycle and the facts are "
                "not read from another source")
        return record

    def _verified_binding_pool_fact(self) -> dict[str, Any] | None:
        """写进**耐久证据条目**的逐周期绑定事实（有界），或 ``None``。

        与结算事件用的是**同一份**记录（`_verified_binding_cycle_record`，同一条
        转移的同一次选择）的声明字段 + 逐周期事实：没有任何**第二份推导**。没有声明
        这条路径时 ``None``（池条目里连这个键都不出现：旧路径逐字不变）。
        """
        record = self._verified_binding_cycle_record()
        if record is None:
            return None
        return {
            "schema": record.get("schema"),
            "mechanism": record.get("mechanism"),
            "problem": record.get("problem"),
            "problem_declared": record.get("problem_declared"),
            "problem_identity": record.get("problem_identity"),
            "cycle_facts": record.get("cycle_facts"),
        }

    def _candidate_telemetry_cycle_record(self) -> dict[str, Any] | None:
        """§AO：触发这条转移的那次选择上，**逐候选遥测**到底读到了什么（只读）。

        与既有各条声明同一条纪律：每次选择的逐候选事实只活在轨迹里（轨迹被下一次
        选择覆盖），因此它逐周期落进**耐久证据**（结算事件 + 证据池条目）。记录大小
        **有界**：候选数 × 固定字段数（`drive.CANDIDATE_TELEMETRY_FIELD_COUNT`），
        与运行时长、池大小无关。

        没有声明这条遥测时返回 ``None``（事件与池条目里连键都不出现：旧路径逐字
        不变）；声明了但轨迹不可得 ⇒ 如实写 ``None`` 与稳定原因，**绝不用别的东西
        顶替**一次没有读到的选择。
        """
        if not self.config.drive_candidate_telemetry:
            return None
        record: dict[str, Any] = {
            "schema": "drive-candidate-telemetry-fact-v1",
            "declared_by": "drive-candidate-telemetry",
            "selection": None,
            "reason": None,
        }
        trace = self._drive_selection_trace()
        if not isinstance(trace, Mapping):
            record["reason"] = (
                "no drive selection trace is available for this cycle; the "
                "per-candidate telemetry is not read from another source")
            return record
        telemetry = trace.get("candidate_telemetry")
        if not isinstance(telemetry, Mapping):
            record["reason"] = (
                "the selection trace carries no candidate telemetry; this cycle's "
                "selection ran without the declared telemetry")
            return record
        try:
            record["declaration"] = telemetry.get("declaration")
            record["selection"] = telemetry.get("selection")
            record["candidates"] = json.loads(json.dumps(
                list(telemetry.get("candidates") or []), ensure_ascii=False))
            record["candidates_scored"] = int(
                telemetry.get("candidates_scored") or 0)
            record["bound"] = telemetry.get("bound")
        except Exception as exc:  # noqa: BLE001 - 只读观测绝不许弄坏循环
            record["reason"] = (
                "the per-candidate telemetry could not be copied out of the "
                f"selection trace ({type(exc).__name__}: {exc}); a failing "
                "observability copy never breaks the cycle and the facts are not "
                "read from another source")
        return record

    def _candidate_telemetry_pool_fact(self) -> dict[str, Any] | None:
        """写进**耐久证据条目**的逐候选遥测（有界），或 ``None``。

        与结算事件用的是**同一份**记录（`_candidate_telemetry_cycle_record`，同一条
        转移的同一次选择），没有第二份推导。没有声明时 ``None``（池条目里连这个键
        都不出现：旧路径逐字不变）。
        """
        return self._candidate_telemetry_cycle_record()

    def create_continuous_runtime(
        self,
        *,
        action_selector: Callable[[int, AdaptiveCore], Mapping[str, Any] | None] | None = None,
        drive: DriveSelector | None = None,
        audio_observer: Callable[[int], Iterable[Any]] | None = None,
        checkpoint_every: "int | Callable[[], int] | None" = None,
        idle_seconds: float = 0.01,
        recovery: Callable[[Exception, int], None] | None = None,
        checkpoint_cadence: str = "every-cycle",
    ) -> ContinuousSubjectRuntime:
        """Create the one continuous subject loop owned by this runtime.

        The loop reuses the shared ``ContinuousSubjectRuntime`` scheduler and
        the shared cognition object.  ``drive`` and ``action_selector`` are
        mutually exclusive selection modes; the string policy/controller path
        used by ``run(steps)`` is not involved here.

        §C（2026-09-22）：``checkpoint_cadence`` 是**声明**——
        ``every-cycle``（默认，逐位等于修复前）每个周期都落派生检查点；
        ``measured`` 用本运行自己实测代价推导的间隔（``_effective_checkpoint_
        interval()``，`run(steps)` 路径一直在用的同一规则）。显式给出
        ``checkpoint_every`` 时以显式值为准（旧契约不变）。
        """
        if checkpoint_cadence not in ("every-cycle", "measured"):
            raise ValueError(
                "checkpoint_cadence must be 'every-cycle' or 'measured'")
        self._require_booted()
        with self._live_lock:
            if self._continuous_runtime is not None:
                return self._continuous_runtime
            if self._run_active:
                raise RuntimeError(
                    "run(steps) is active on this runtime; stop it before "
                    "starting the continuous subject loop")
            if drive is not None and action_selector is not None:
                raise ValueError("pass either a drive or an explicit selector, not both")
            if drive is not None:
                self._cognition.adopt_drive(drive)
                # §R 阶段 1：重建/外部传入的选择器也要接上只读计时回调（只写回调）。
                self._reattach_drive_phase_observer(drive)
                action_selector = drive.select
            self._selector = action_selector
            self._audio_observer = audio_observer
            self._live_checkpoint_cadence = str(checkpoint_cadence)

            def cycle(logical_tick: int) -> Any:
                return self._live_cycle(logical_tick)

            self._continuous_runtime = ContinuousSubjectRuntime.from_state(
                registry=self.organ_registry,
                state_store=self._subject_store,
                cycle=cycle,
                fallback_core=self._subject_core,
                generation=self._subject_generation,
                prefer_fallback_core=True,
                checkpoint_every=(self.declared_live_checkpoint_every()
                                  if checkpoint_every is None
                                  else checkpoint_every),
                idle_seconds=idle_seconds,
                recovery=recovery,
                checkpoint_metadata=self._live_checkpoint_metadata,
                # §C 只读分相计时：调度器检查点在同一把图锁上，用透传探针把
                # "等锁/持锁"分开记账（互斥语义逐位相同）。
                checkpoint_lock=self._checkpoint_lock_probe,
                checkpoint_writer=self._live_checkpoint_writer,
            )
            # Keep the scheduler's durable generation monotonic with the
            # production generation (a verified episode may advance it).
            self._continuous_runtime.generation = max(
                self._continuous_runtime.generation, self._subject_generation)
            return self._continuous_runtime

    def start_continuous_runtime(
        self,
        *,
        action_selector: Callable[[int, AdaptiveCore], Mapping[str, Any] | None] | None = None,
        drive: DriveSelector | None = None,
        audio_observer: Callable[[int], Iterable[Any]] | None = None,
        checkpoint_every: "int | Callable[[], int] | None" = None,
        idle_seconds: float = 0.01,
        max_cycles: int | None = None,
        recovery: Callable[[Exception, int], None] | None = None,
        checkpoint_cadence: str = "every-cycle",
    ) -> ContinuousSubjectRuntime:
        runtime = self.create_continuous_runtime(
            action_selector=action_selector, drive=drive,
            audio_observer=audio_observer, checkpoint_every=checkpoint_every,
            idle_seconds=idle_seconds, recovery=recovery,
            checkpoint_cadence=checkpoint_cadence)
        runtime.start_background(max_cycles=max_cycles)
        return runtime

    def pause_subject(self) -> SubjectRuntimeSnapshot | None:
        runtime = self._continuous_runtime
        return None if runtime is None else runtime.pause()

    def resume_subject(self) -> SubjectRuntimeSnapshot | None:
        runtime = self._continuous_runtime
        return None if runtime is None else runtime.resume()

    def stop_subject(self, reason: str = "operator_stop",
                     *, timeout: float = 60.0) -> SubjectRuntimeSnapshot | None:
        """Stop the live loop, wait for the in-flight cycle, then checkpoint.

        The loop thread is joined before the final durable checkpoint and before
        any caller closes the ledger/body, so a shutdown can never race a live
        cycle.  A timeout raises; the runtime does not report STOPPED for a loop
        that is still running.
        """
        runtime = self._continuous_runtime
        if runtime is None:
            return None
        snapshot = runtime.stop_and_join(timeout=timeout)
        # Publish any selection-only memory before the durable drive-graph save.
        self._persist_drive_selection()
        self._cognition.save_drive_graph()
        self._save_subject_state(force=True)
        return snapshot

    def wait_subject(self, *, timeout: float | None = None) -> SubjectRuntimeSnapshot | None:
        runtime = self._continuous_runtime
        if runtime is None:
            return None
        thread = getattr(runtime, "_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        return runtime.snapshot

    def observe_live_cycles(
        self, observer: Callable[[Mapping[str, Any]], None] | None = None,
        *, keep_records: bool = True,
    ) -> "ProductionRuntime":
        """Enable read-only per-cycle records (optionally streaming to ``observer``).

        Purely observational: it never changes selection, authorization,
        dispatch or available evidence.  ``observer`` (when given) is called once
        per completed cycle with the record; an observer error is counted and
        swallowed so bookkeeping can never kill the subject loop.  With
        ``keep_records`` the runtime also retains a bounded in-memory window
        readable through :meth:`live_cycle_records`.
        """
        if observer is not None and not callable(observer):
            raise TypeError("cycle observer must be callable or None")
        if not isinstance(keep_records, bool):
            raise TypeError("keep_records must be a bool")
        self._cycle_observer = observer
        self._collect_live_cycles = bool(keep_records or observer is not None)
        return self

    def live_cycle_records(self) -> tuple[dict[str, Any], ...]:
        """Read-only copy of the retained per-cycle records (empty by default)."""
        return tuple(dict(record) for record in self._live_cycle_records)

    def clear_live_cycle_records(self) -> None:
        self._live_cycle_records.clear()

    def _drive_selection_trace(self) -> dict[str, Any] | None:
        """The Drive's last-selection trace, if the selector exposes one."""
        owner = getattr(self._selector, "__self__", None)
        getter = getattr(owner, "last_selection_trace", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:  # noqa: BLE001 - observability must never break the loop
            return None

    def _stash_action(self, normalized: Mapping[str, Any]) -> None:
        if not self._collect_live_cycles:
            return
        self._live_cycle_stash["action"] = {
            "action_id": normalized.get("action_id"),
            "action_type": normalized.get("action_type"),
            "parameters": dict(normalized.get("parameters") or {}),
            "source": normalized.get("source"),
            "target_id": normalized.get("target_id"),
            "permission_level": normalized.get("permission_level"),
            "reversible": normalized.get("reversible"),
            "risk_level": normalized.get("risk_level"),
        }

    def _set_cycle_outcome(self, outcome: str) -> None:
        if self._collect_live_cycles:
            self._live_cycle_stash["outcome"] = str(outcome)

    def _stash_settlement(self, core_transition: Any, episode: Any) -> None:
        if not self._collect_live_cycles:
            return
        if core_transition is None or episode is None:
            self._live_cycle_stash["settlement"] = {"outcome": "no_episode"}
            return
        error = getattr(core_transition, "error", None)
        before = getattr(core_transition, "before", None)
        after = getattr(core_transition, "after", None)
        try:
            error_record = None if error is None else error.to_dict()
        except Exception:  # noqa: BLE001 - a report field must not break the loop
            error_record = None
        # DN prediction for the same causal transition (None when the DN path
        # abstained / is not attached). Read-only observability for the report;
        # never fed back into any judgement.
        prediction = getattr(core_transition, "dn_prediction", None)
        try:
            prediction_record = (None if prediction is None
                                 else [float(value) for value in prediction])
        except Exception:  # noqa: BLE001 - report field must not break the loop
            prediction_record = None
        self._live_cycle_stash["settlement"] = {
            "outcome": "settled",
            "before_values": None if before is None else dict(before.values),
            "after_values": None if after is None else dict(after.values),
            "prediction": prediction_record,
            "error": error_record,
            "prediction_id": getattr(core_transition, "prediction_id", None),
            "episode_id": getattr(episode, "episode_id", None),
            "verification_status": getattr(episode, "verification_status", None),
        }

    def _finish_live_cycle_record(self) -> None:
        """Assemble and publish one cycle record; never raises."""
        if not self._collect_live_cycles:
            self._live_cycle_stash = {}
            return
        stash = self._live_cycle_stash
        self._live_cycle_stash = {}
        try:
            outcome = str(stash.get("outcome") or "error")
            dispatch = stash.get("dispatch")
            settlement = stash.get("settlement")
            action = stash.get("action")
            record = {
                "schema": "production-live-cycle-v1",
                "logical_tick": stash.get("logical_tick"),
                "outcome": outcome,
                "action": action,
                "parameters": (None if not isinstance(action, Mapping)
                               else dict(action.get("parameters") or {})),
                "selection": (self._drive_selection_trace()
                              if stash.get("selector_invoked") else None),
                "dispatch": dispatch,
                "authorization": (None if not isinstance(dispatch, Mapping)
                                  else dispatch.get("authorization")),
                "denial": (None if not isinstance(dispatch, Mapping)
                           else dispatch.get("denial")),
                # How this cycle's attempt was paced against the body's own
                # declared input limit (read-only fact of the attempt).
                "pacing": stash.get("pacing"),
                "settlement": settlement,
                # 本周期使用的等待窗口与它凭什么声明（只读事实），以及最近一次
                # "等待身体签发转移"的等待事实。
                "effect_wait": {
                    "declaration": self.effect_wait_declaration(),
                    "last_transition_wait": getattr(
                        self, "_last_live_transition_wait", None),
                },
                "prediction_id": (None if not isinstance(settlement, Mapping)
                                  else settlement.get("prediction_id")),
                "verification_status": (None if not isinstance(settlement, Mapping)
                                        else settlement.get("verification_status")),
                "after_observed": (isinstance(settlement, Mapping)
                                   and settlement.get("after_values") is not None),
                # A denied / UNKNOWN / not-dispatched cycle created no episode and
                # observed no consequence; only a settled transition has one.
                "episode_created": (outcome == "settled"
                                    and isinstance(settlement, Mapping)),
                "outcome_unknown": outcome == "unknown",
                "denied": outcome == "denied",
            }
        except Exception as exc:  # noqa: BLE001 - never let a record kill the loop
            record = {"schema": "production-live-cycle-v1", "outcome": "record_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        if len(self._live_cycle_records) >= 8192:
            del self._live_cycle_records[:4096]
        self._live_cycle_records.append(record)
        observer = self._cycle_observer
        if observer is not None:
            try:
                observer(record)
            except Exception:  # noqa: BLE001 - observer errors are counted, not fatal
                self._cycle_observer_errors += 1

    def subject_state(self) -> dict[str, Any]:
        snapshot = None if self._continuous_runtime is None else self._continuous_runtime.snapshot
        if snapshot is None:
            status = "STOPPED" if self._shutdown else "CREATED"
        else:
            status = snapshot.status.value
        return {
            "status": status,
            "logical_tick": 0 if snapshot is None else snapshot.logical_tick,
            "crash_count": 0 if snapshot is None else snapshot.crash_count,
            "last_error": "" if snapshot is None or snapshot.last_error is None
                          else snapshot.last_error,
            "restored_from": "none" if snapshot is None else snapshot.restored_from,
            "checkpoint_revision": 0 if snapshot is None else snapshot.checkpoint_revision,
            "drive_state_node_id": self._cognition.drive_state_node_id() or "",
            "evidence_pool_size": len(self._cognition.evidence_pool),
            "evidence_pool_durability": self._cognition.evidence_pool_write_status(),
            "pending_predictions": len(self.pending_predictions),
            "selection_mode": ("drive" if self._cognition.drive is not None
                               else ("selector" if self._selector is not None
                                     else "policy")),
            "authority": "production-runtime",
            "error_feedback_enabled": self._error_feedback_enabled,
            # 实时的统一 phase 学习门，直接从它的所有者（共享 SubjectCognition）
            # 读出，不复制第二份状态。
            "learning_enabled": self._cognition.learning_enabled,
            "drive_memory_summary": ({} if self._cognition.drive is None
                                      else self._cognition.drive.memory_summary()),
            "drive_selection_trace": (None if self._cognition.drive is None
                                       else self._cognition.drive.last_selection_trace()),
            # Real dispatch refusals with the body's own reason, by identity and
            # reason class (the live run's 107 undiagnosable refusals).
            "dispatch_rejections": self.dispatch_rejection_summary(),
            # The body-declared input limit this run paced itself to, the
            # spacing it actually achieved, and the stable reason if the body
            # stopped despite pacing.
            "live_input_pacing": self.live_input_pacing_report(),
            # 动作后观察的等待窗口：本次生效值 + 它是凭什么声明推导出来的 +
            # 观察器自己声明的节奏与它自己测得的采集节奏估计。窗口与采集节奏
            # 不匹配时，这一项即可自证（真机 live-pilot-13 的 0.05 s vs 1 Hz）。
            "effect_wait": {
                "declaration": self.effect_wait_declaration(),
                "last_transition_wait": getattr(
                    self, "_last_live_transition_wait", None),
            },
            "precision_dimensions": sorted(str(key) for key in self._cognition.precision.dimensions),
            "novelty_assessments": int(self._cognition.novelty.to_dict().get("assessments", 0)),
            # §C 只读分相计时：一个周期的时间花在哪一段（观察/选择/派发/等转移/
            # 结算 + 检查点各段 + 生长/预检线程的锁等待与单次调用）。它只读
            # `perf_counter` 差值，不参与任何选择/授权/派发/生长/判定。
            "phase_timing": self.phase_timing_summary(),
            # §R 阶段 2：只有在显式声明了"把学习挪出闭环"时这一节才出现（未声明时
            # 摘要的键集合逐位不变），它逐字写下声明取值、有界预算与实测占用。
            **({"live_learning_offload": self.live_learning_offload_summary()}
               if self._live_offload is not None else {}),
            # §C：live 路径的检查点节奏声明与它自己的计数（跑完一轮即可复算：
            # 声明是哪一个、推出来的间隔是多少、跳过多少次）。
            "subject_checkpoint": self.subject_checkpoint_summary(),
            # Run lifecycle facts (read-only view of the boundary this runtime
            # itself wrote; it never discovers or rewrites history here).
            "run_lifecycle": {
                "run_id": self._run_id,
                "start_event_id": (None if self._run_start_event is None
                                   else self._run_start_event.event_id),
                "end_event_id": (None if self._run_end_event is None
                                 else self._run_end_event.event_id),
                "state": (
                    "not_started" if self._run_start_event is None
                    else ("ended" if self._run_end_event is not None
                          else ("unterminated" if self._shutdown else "running"))),
                "previous_interrupted_declared": self._run_previous_interrupted,
            },
            # 本根上属于同一主体的环境账本清单（boot 快照）：本 run 的账户、
            # 环境身份与 subject/lineage 身份，来源区分本次运行声明 / 既有记录。
            "ledger_accounts": self.ledger_account_inventory(),
        }

    def _live_checkpoint_writer(
        self, core: AdaptiveCore, generation: int, metadata: Mapping[str, Any],
    ) -> None:
        """Single durable writer: route scheduler checkpoints through the worker.

        The scheduler never calls ``SubjectStateStore`` directly when this is
        installed, so its checkpoint and production's own checkpoint share one
        coalescing worker and cannot interleave on the active file.
        """
        envelope = dict(metadata)
        envelope["organ_registry"] = self.organ_registry.to_dict()
        self._subject_metadata = dict(envelope)
        self._submit_checkpoint({
            "generation": max(int(generation), self._subject_generation),
            "metadata": envelope,
            "save_best": False,
        })

    def _live_checkpoint_metadata(self) -> dict[str, Any]:
        # Same complete builder as `_save_subject_state`: the scheduler never
        # writes a partial metadata envelope that could erase production or DN
        # growth state.
        #
        # §C 只读分相计时：调度器在**周期线程**上紧接着一个周期做检查点，因此
        # 这一段（元数据重建 + DN 窗口 + 入队）直接进周期间隔。这里把它收进
        # 一份分相记录，交给下一个周期的逐周期记录（只读，内容逐位不变）。
        started = time.perf_counter()
        record: dict[str, Any] = {}
        previous = self._cycle_phase_record
        self._cycle_phase_record = record
        try:
            return self._build_subject_checkpoint_metadata()
        finally:
            self._cycle_phase_record = previous
            record["checkpoint.total"] = time.perf_counter() - started
            _note_phase(self, "checkpoint.total", record["checkpoint.total"])
            self._last_checkpoint_phase_record = record

    # -- live cycle ----------------------------------------------------------
    def _live_sample(self) -> tuple[Any, Any] | tuple[None, None]:
        organ = self.visual_organ
        if organ is None:
            return None, None
        latest = organ.latest()
        if latest is None:
            # The capture worker was started during boot; wait briefly for its
            # first real frame instead of reporting a frozen empty subject.
            deadline = time.monotonic() + 1.0
            while latest is None and time.monotonic() < deadline:
                time.sleep(0.002)
                latest = organ.latest()
        if latest is None:
            return None, None
        sample, estimate = latest
        return sample, estimate

    def _record_continuous_observer(self, sample: Any) -> None:
        """Record one **real** live continuous observation (audit wiring only).

        Confirmed wiring gap (2026-09-13): the live continuous runtime observes a
        real frame every cycle, but the canonical event store previously carried
        no ``production_continuous_observer`` source on this path, so the
        full-chain audit reported ``event_source:production_continuous_observer``
        as missing.  This writes the observation fact that actually happened
        (frame_id, observer stats, capture backend).  It never creates an
        observation that did not occur, and a failed audit write never affects
        the observation or dispatch path.
        """
        try:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_continuous_observer",
                payload={
                    "schema": "production-continuous-observer-v1",
                    "frame_id": getattr(sample, "frame_id", None),
                    "mono_ns": getattr(sample, "mono_ns", None),
                    "capture_backend": getattr(self.window, "capture_backend", None),
                    "observer": (self.visual_organ.stats().to_dict()
                                 if self.visual_organ is not None else None),
                },
                monotonic_ns=getattr(sample, "mono_ns", None))
        except Exception:  # noqa: BLE001 - audit wiring must not affect the loop
            pass

    def _observe_without_action(self, sample: Any) -> None:
        """Fold a real observation into the subject without inventing an action."""
        frame = self._packet_from_sample(sample)
        event = self.events.persist_frame_event(
            frame=frame, session_id=self.config.session_id,
            environment_id=self.environment_id, generation=self.config.generation,
            source="production_observation", monotonic_ns=frame.mono_ns)
        try:
            observation = self._core_bridge._observation(
                frame, event.event_id, event.content_hash)
            self._subject_core.observe_context(observation)
            self._cognition.feed_segmenter(observation)
        except Exception as exc:  # noqa: BLE001 - observation path must not die
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_observation_degraded",
                payload={"error": f"{type(exc).__name__}: {exc}"})

    _LIVE_INTENT_KEYS = frozenset({
        "action_type", "parameters", "action_id", "prediction_id",
        "authorization_ref", "target_id", "permission_level", "reversible",
        "risk_level", "expected_effect", "issued_mono_ns",
    })
    _PERMISSION_ORDER = ("P0", "P1", "P2", "P3")
    _RISK_ORDER = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

    def _normalize_selector_intent(
        self, intent: Any, logical_tick: int,
    ) -> dict[str, Any]:
        """Normalize a selector result without dropping any safety field.

        Unknown mapping keys are refused, never silently ignored.  The safety
        fields (target / permission / reversible / risk / expected effect) are
        carried through to :meth:`_resolve_live_safety`, which will not let a
        caller label an arbitrary action reversible/low-risk.
        """
        if isinstance(intent, ActionIntent):
            return {
                "source": "action_intent",
                "action_id": f"subject-action-{logical_tick}",
                "action_type": intent.action_type,
                "parameters": dict(intent.parameters),
                "target_id": intent.target_id,
                "permission_level": intent.permission_level,
                "reversible": intent.reversible,
                "risk_level": None,
                "expected_effect": dict(intent.expected_effect),
                "issued_mono_ns": intent.issued_mono_ns,
            }
        if not isinstance(intent, Mapping):
            raise TypeError("action selector must return an ActionIntent, a mapping or None")
        unknown = set(intent) - self._LIVE_INTENT_KEYS
        if unknown:
            raise ValueError(f"undeclared action-intent fields: {sorted(unknown)}")
        action_type = str(intent.get("action_type", "")).strip()
        if not action_type:
            raise ValueError("action intent action_type cannot be empty")
        parameters = intent.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise TypeError("action intent parameters must be a mapping")
        return {
            "source": "mapping",
            "action_id": str(intent.get("action_id", f"subject-action-{logical_tick}")),
            "action_type": action_type,
            "parameters": dict(parameters),
            "target_id": intent.get("target_id"),
            "permission_level": intent.get("permission_level"),
            "reversible": intent.get("reversible"),
            "risk_level": intent.get("risk_level"),
            "expected_effect": intent.get("expected_effect", {}),
            "issued_mono_ns": intent.get("issued_mono_ns"),
        }

    def _live_safety_policy(
        self, action_type: str, *, include_default: bool = True,
    ) -> Mapping[str, Any] | None:
        """The body's declared per-action safety policy, if any.

        Read from the input organ's ``target_scope["action_safety"]`` (per
        action type, or - only when ``include_default`` is true - a
        ``"default"`` entry).  Nothing is guessed when the body declares no
        policy: the caller must then carry explicit safety fields.

        Even when a policy exists it is the body's declaration, never a grant:
        with an explicit user grant attached the live path reads only the exact
        per-action entry (``include_default=False``) and only as an upper bound.
        A ``"default"`` entry can never stand in for the operator's grant.
        """
        spec = self.descriptor.organ(self.descriptor.input_organ_id)
        scope = spec.target_scope
        policy = scope.get("action_safety") if isinstance(scope, Mapping) else None
        if not isinstance(policy, Mapping):
            # The body may declare the same policy once for all its organs in
            # the descriptor metadata instead of on the input organ.
            meta = self.descriptor.metadata
            policy = meta.get("action_safety") if isinstance(meta, Mapping) else None
        if not isinstance(policy, Mapping):
            return None
        entry = policy.get(action_type)
        if entry is None and include_default:
            entry = policy.get("default")
        return entry if isinstance(entry, Mapping) else None

    def _body_target_id(self) -> str | None:
        return None if self.window is None else self.window.title

    def _observed_live_target(self) -> dict[str, Any]:
        """The body's **declared** target facts (never a title lookup).

        The input organ's declared ``target_scope`` (or the descriptor's
        ``target_scope`` metadata) names the exact capture surface and identity
        of the attached body: capture scope, display, owning process / process
        id, window handle and region.  The window title is carried along as an
        observed label only - the grant contract never matches on it, so a
        relabelled window cannot gain authority and a body known only by a
        title can never satisfy a grant target.
        """
        declared: Mapping[str, Any] = {}
        try:
            spec = self.descriptor.organ(self.descriptor.input_organ_id)
            candidate = spec.target_scope
        except (KeyError, AttributeError):
            candidate = None
        meta = self.descriptor.metadata
        if not isinstance(candidate, Mapping) or not candidate.get("capture_scope"):
            fallback = meta.get("target_scope") if isinstance(meta, Mapping) else None
            if isinstance(fallback, Mapping):
                candidate = fallback
        if isinstance(candidate, Mapping):
            declared = candidate
        return {
            "capture_scope": declared.get("capture_scope"),
            "display_id": declared.get("display_id"),
            "window_title": declared.get("window_title"),
            "process": declared.get("process"),
            "process_id": declared.get("process_id"),
            "hwnd": declared.get("hwnd"),
            "region": declared.get("region"),
        }

    def _live_action_grant(self) -> "ExplicitActionGrant | None":
        """The explicitly attached user grant, if any (never a default).

        The runtime is constructed with the grant; duck-typed test runtimes
        that never configured one (no ``config`` / no ``action_grant``) keep
        the pre-wiring live safety path.
        """
        config = getattr(self, "config", None)
        grant = getattr(config, "action_grant", None)
        return grant if isinstance(grant, ExplicitActionGrant) else None

    def _resolve_live_safety(self, intent: Mapping[str, Any]) -> dict[str, Any]:
        """Validate the intent's safety fields against the body declaration.

        When an explicit user grant is attached it is the **only** authorization
        source: the declaration is evaluated against the intent and intersected
        with the body declaration (domain, parameter schema, target), and only
        what both still support can be released.  Without one, the pre-wiring
        behavior is unchanged.
        """
        action_type = str(intent["action_type"])
        grant = self._live_action_grant()
        if grant is not None:
            return self._resolve_granted_live_safety(intent, grant=grant)
        policy = self._live_safety_policy(action_type)
        declared = dict(policy) if isinstance(policy, Mapping) else {}
        body_target = self._body_target_id()
        if (intent.get("source") == "mapping" and policy is None
                and (intent.get("permission_level") is None
                     or intent.get("reversible") is None
                     or intent.get("risk_level") is None)):
            # The body declares no action_safety policy and the caller did not
            # supply the safety fields.  This is incomplete authorization, not a
            # malformed intent: refuse it (no default LOW/reversible is invented
            # and no permission is expanded) and let the live cycle keep going.
            raise LiveActionDenied(
                "authorization_incomplete",
                "mapping intent must declare permission_level, reversible and "
                "risk_level unless the body declares an action_safety policy",
                action_id=str(intent.get("action_id") or ""),
                action_type=action_type,
                permission_state={
                    "policy_declared": False,
                    "requested_permission_level": intent.get("permission_level"),
                    "requested_reversible": intent.get("reversible"),
                    "requested_risk_level": intent.get("risk_level"),
                })
        allowed_targets = {"current_body"}
        if body_target:
            allowed_targets.add(str(body_target))
        if declared.get("target_id"):
            allowed_targets.add(str(declared["target_id"]))
        requested_target = intent.get("target_id")
        if requested_target is not None and str(requested_target) not in allowed_targets:
            raise LiveActionDenied(
                "authorization_refused",
                f"action target {requested_target!r} does not match this body's "
                f"target {body_target!r}",
                action_id=str(intent.get("action_id") or ""),
                action_type=action_type,
                permission_state={
                    "policy_declared": policy is not None,
                    "requested_target": requested_target,
                    "allowed_targets": sorted(allowed_targets),
                })
        target = (str(requested_target) if requested_target is not None
                  else str(declared.get("target_id") or body_target or "current_body"))
        permission = str(intent.get("permission_level")
                         or declared.get("permission_level") or "P1")
        if permission not in self._PERMISSION_ORDER:
            raise ValueError(f"unknown permission level {permission!r}")
        max_permission = str(declared.get("max_permission_level", "P1"))
        if max_permission not in self._PERMISSION_ORDER:
            raise ValueError(f"unknown max_permission_level {max_permission!r}")
        if (self._PERMISSION_ORDER.index(permission)
                > self._PERMISSION_ORDER.index(max_permission)):
            raise LiveActionDenied(
                "authorization_refused",
                f"permission {permission} exceeds the body's declared maximum "
                f"{max_permission}; refusing to downgrade it",
                action_id=str(intent.get("action_id") or ""),
                action_type=action_type,
                permission_state={
                    "policy_declared": policy is not None,
                    "requested_permission_level": permission,
                    "declared_max_permission_level": max_permission,
                })
        reversible = intent.get("reversible")
        if reversible is None:
            reversible = bool(declared.get("reversible", True))
        if not isinstance(reversible, bool):
            raise TypeError("action reversible must be a bool")
        if reversible is False and not bool(declared.get("allow_irreversible", False)):
            raise LiveActionDenied(
                "authorization_refused",
                "irreversible action is not allowed by the body declaration",
                action_id=str(intent.get("action_id") or ""),
                action_type=action_type,
                permission_state={
                    "policy_declared": policy is not None,
                    "requested_reversible": False,
                    "declared_allow_irreversible": bool(
                        declared.get("allow_irreversible", False)),
                })
        risk = str(intent.get("risk_level") or declared.get("risk_level") or "LOW")
        if risk not in self._RISK_ORDER:
            raise ValueError(f"unknown risk level {risk!r}")
        max_risk = str(declared.get("max_risk_level", "CRITICAL"))
        if max_risk not in self._RISK_ORDER:
            raise ValueError(f"unknown max_risk_level {max_risk!r}")
        if self._RISK_ORDER.index(risk) > self._RISK_ORDER.index(max_risk):
            raise LiveActionDenied(
                "authorization_refused",
                f"risk {risk} exceeds the body's declared maximum {max_risk}",
                action_id=str(intent.get("action_id") or ""),
                action_type=action_type,
                permission_state={
                    "policy_declared": policy is not None,
                    "requested_risk_level": risk,
                    "declared_max_risk_level": max_risk,
                })
        expected_effect = intent.get("expected_effect")
        if expected_effect is None:
            expected_effect = declared.get("expected_effect", {"transition": True})
        if not isinstance(expected_effect, Mapping):
            raise TypeError("expected_effect must be a mapping")
        return {
            "target_id": target, "permission_level": permission,
            "reversible": reversible, "risk_level": risk,
            "expected_effect": dict(expected_effect),
            "policy_declared": policy is not None,
        }

    def _resolve_granted_live_safety(
        self, intent: Mapping[str, Any], *, grant: "ExplicitActionGrant",
    ) -> dict[str, Any]:
        """Resolve one live intent when an explicit user grant is attached.

        The grant is the only authorization source.  The intent must declare
        its own ``permission_level`` / ``reversible`` / ``risk_level`` (missing
        fields stay ``authorization_incomplete``: nothing is defaulted, no risk
        is invented and no ``LOW``/``reversible=True`` is assumed), the declared
        action / parameters / target identity must be exactly inside the
        declaration, and the body declaration is consulted only as an upper
        bound (its declared action domain, parameter schema and per-action
        limits must still support the granted surface - the intersection, never
        a widening).

        Fail closed on what this build cannot verify: an irreversible action,
        a P2/P3 permission, a risk above MEDIUM and a body
        ``allow_irreversible`` are never released here (there is no trusted
        confirmation mechanism), and no confirmation reference is ever passed
        to the gate or the body.
        """
        action_type = str(intent["action_type"])
        action_id = str(intent.get("action_id") or "")
        policy = self._live_safety_policy(action_type, include_default=False)
        declared = dict(policy) if isinstance(policy, Mapping) else {}
        permission_state: dict[str, Any] = {
            "policy_declared": isinstance(policy, Mapping),
            "grant_source": grant.source,
            "grant_digest": grant.declaration_digest(),
            "requested_permission_level": intent.get("permission_level"),
            "requested_reversible": intent.get("reversible"),
            "requested_risk_level": intent.get("risk_level"),
        }

        def refuse(detail: str, **extra: Any) -> LiveActionDenied:
            return LiveActionDenied(
                "authorization_refused", detail, action_id=action_id,
                action_type=action_type,
                permission_state={**permission_state, **extra})

        missing = [
            name for name in ("permission_level", "reversible", "risk_level")
            if intent.get(name) is None
        ]
        if missing:
            # Who declares the safety class of an action?  The operator's grant
            # does: it names the exact actions it authorizes and the ceilings
            # they must stay under.  The subject only *proposes* an action, so a
            # proposal that leaves these fields out is filled from the grant's
            # own declaration - the narrowest reading of the operator's words -
            # and the grant's ceilings are still enforced below.  A value the
            # intent does declare is kept and can only ever tighten the request.
            permission_state["intent_fields_filled_from_grant"] = tuple(missing)
            if intent.get("permission_level") is None:
                intent = {**intent, "permission_level": grant.max_permission_level.value}
            if intent.get("reversible") is None:
                intent = {**intent, "reversible": grant.reversible}
            if intent.get("risk_level") is None:
                intent = {**intent, "risk_level": grant.max_risk_level.value}

        reversible = intent.get("reversible")
        if type(reversible) is not bool:
            raise TypeError("action reversible must be a bool")
        permission = str(intent.get("permission_level"))
        if permission not in self._PERMISSION_ORDER:
            raise ValueError(f"unknown permission level {permission!r}")
        risk = str(intent.get("risk_level"))
        if risk not in self._RISK_ORDER:
            raise ValueError(f"unknown risk level {risk!r}")
        if reversible is False:
            # An irreversible action is never auto-approved by a grant: this
            # build has no trusted confirmation verification, so it stays
            # withheld no matter what the grant's own declaration says.
            raise refuse(
                "an irreversible action is never released by this build: there "
                "is no trusted confirmation verification (the grant's "
                "reversible declaration is never bypassed)",
                grant_reversible=grant.reversible, requested_reversible=False)

        body_target = self._body_target_id()
        allowed_targets = {"current_body"}
        if body_target:
            allowed_targets.add(str(body_target))
        if declared.get("target_id"):
            allowed_targets.add(str(declared["target_id"]))
        requested_target = intent.get("target_id")
        if requested_target is not None and str(requested_target) not in allowed_targets:
            raise refuse(
                f"action target {requested_target!r} does not match this body's "
                f"target {body_target!r}",
                requested_target=requested_target,
                allowed_targets=sorted(allowed_targets))

        # The body's own per-action limits are upper bounds only.  Its
        # "default" entry is deliberately not read (it may never stand in for
        # the operator's grant) and ``allow_irreversible`` is never honored.
        if isinstance(policy, Mapping):
            if policy.get("reversible") is False:
                raise refuse(
                    "the body declares this action irreversible and this build "
                    "has no trusted confirmation verification",
                    body_reversible=False)
            for label, requested, order, key in (
                ("permission", permission, self._PERMISSION_ORDER,
                 "max_permission_level"),
                ("risk", risk, self._RISK_ORDER, "max_risk_level"),
            ):
                ceiling = policy.get(key)
                if ceiling is None:
                    continue
                if ceiling not in order:
                    raise ValueError(f"unknown {key} {ceiling!r}")
                if order.index(requested) > order.index(str(ceiling)):
                    raise refuse(
                        f"the request declares {label} {requested}, above the "
                        f"body's declared {key} {ceiling}",
                        **{f"declared_{key}": str(ceiling)})

        expected_effect = intent.get("expected_effect")
        if expected_effect is None:
            expected_effect = {"transition": True}
        if not isinstance(expected_effect, Mapping):
            raise TypeError("expected_effect must be a mapping")
        target = (str(requested_target) if requested_target is not None
                  else str(declared.get("target_id") or body_target or "current_body"))
        spec = ActionSpec(
            action_id=action_id,
            action_type=action_type,
            parameters=dict(intent.get("parameters") or {}),
            expected_effect=dict(expected_effect),
            target_entity=target,
            device_id=self.descriptor.input_device_id,
            window_id=None if self.window is None else self.window.title,
            reversible=reversible,
            risk_level=RiskLevel(risk),
            permission_level=PermissionLevel(permission),
        )
        observed = self._observed_live_target()
        try:
            decision = grant.evaluate(spec, observed_target=observed)
        except InvalidActionGrant as exc:
            raise refuse(
                f"the body's declared target facts cannot be matched exactly: {exc}",
                observed_target=observed) from exc
        grant_state = {
            "grant_verdict": decision.verdict.value,
            "grant_reasons": list(decision.reasons),
            "observed_target": observed,
        }
        if decision.verdict is not AuthorizationVerdict.GRANTED:
            raise refuse(
                "the explicit grant refused the action "
                f"({decision.verdict.value}): " + "; ".join(decision.reasons),
                **grant_state)

        # Anything this build cannot verify stays withheld: P2/P3, an
        # irreversible grant and a risk above MEDIUM are never released, and a
        # ceiling breach is refused instead of lowering the declared risk.
        if not grant.release_ready():
            raise refuse(
                "the grant's declared surface is not releasable by this build "
                "(irreversible or P2/P3, and there is no trusted confirmation "
                "verification)", **grant_state)
        if permission not in ("P0", "P1"):
            raise refuse(
                f"permission {permission} requires a trusted confirmation this "
                "build does not have; it is never released", **grant_state)
        if self._RISK_ORDER.index(risk) > self._RISK_ORDER.index("MEDIUM"):
            raise refuse(
                f"declared risk {risk} is above the MEDIUM ceiling this build "
                "can release without a trusted confirmation; the declared risk "
                "is never lowered to fit", **grant_state)

        # Body intersection: the body declaration can only narrow, never widen.
        body_spec = self.descriptor.organ(self.descriptor.input_organ_id)
        body_schema: Any = body_spec.parameter_schema
        if not body_schema:
            meta_schema = self.descriptor.metadata.get("action_parameters")
            if isinstance(meta_schema, Mapping):
                body_schema = meta_schema
        try:
            intersection = grant.intersect_with_body(
                action_domain=self.descriptor.action_domain,
                parameter_schema=body_schema,
                observed_target=observed)
        except InvalidActionGrant as exc:
            raise refuse(
                f"the body declaration cannot prove the granted surface: {exc}",
                **grant_state) from exc
        if action_type not in intersection.action_types or not intersection.releasable:
            rejection = next(
                (item for item in intersection.rejected
                 if item.action_type == action_type), None)
            detail = "the body declaration does not support the granted action"
            if rejection is not None:
                detail += f": {rejection.reason}: {rejection.detail}"
            raise refuse(
                detail,
                body_rejected=[
                    {"action_type": item.action_type, "reason": item.reason,
                     "detail": item.detail}
                    for item in intersection.rejected],
                target_matched=intersection.target_matched,
                **grant_state)
        return {
            "target_id": target, "permission_level": permission,
            "reversible": reversible, "risk_level": risk,
            "expected_effect": dict(expected_effect),
            "policy_declared": isinstance(policy, Mapping),
            "grant_digest": grant.declaration_digest(),
            "grant_verdict": decision.verdict.value,
        }

    def _record_live_denial(self, intent: Mapping[str, Any],
                            denial: LiveActionDenied) -> dict[str, Any]:
        """Write one observable denial record for a refused live intent.

        It records only facts: the exact action identity, the refusal reason and
        the permission state.  It never predicts, dispatches, creates an episode
        or grants learning credit, so a denied action cannot be mistaken for a
        successful one.  Returns the persisted payload for read-only observers.
        """
        permission_state = dict(denial.permission_state)
        permission_state.setdefault("requested_permission_level",
                                    intent.get("permission_level"))
        permission_state.setdefault("requested_reversible",
                                    intent.get("reversible"))
        permission_state.setdefault("requested_risk_level",
                                    intent.get("risk_level"))
        payload = {
            "schema": "production-live-action-denial-v1",
            "action_id": denial.action_id or str(intent.get("action_id") or ""),
            "action_type": denial.action_type or str(intent.get("action_type") or ""),
            "parameters": dict(intent.get("parameters") or {}),
            "intent_source": intent.get("source"),
            "reason": denial.reason,
            "detail": denial.detail,
            "permission_state": permission_state,
            "predicted": False,
            "dispatched": False,
            "episode_created": False,
            "learning_credit": False,
        }
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action_denial",
            payload=payload)
        return payload

    def _note_dispatch_rejection(self, *, action_id: str, action_type: str,
                                 reason: str) -> None:
        """Count one refused dispatch attempt by identity, reason and class.

        Called only where a real refusal already happened (organ receipt
        ``dispatched=False`` or an organ dispatch error).  It creates no
        outcome, no episode and no credit; it only keeps the run-summary view
        of the durable events' facts.
        """
        text = str(reason or "")
        klass = _dispatch_rejection_class(text)
        record = {
            "action_id": str(action_id),
            "action_type": str(action_type),
            "reason": text,
            "reason_class": klass,
        }
        if len(self._dispatch_rejection_records) >= 4096:
            del self._dispatch_rejection_records[:2048]
        self._dispatch_rejection_records.append(record)
        self._dispatch_rejection_class_counts[klass] = (
            self._dispatch_rejection_class_counts.get(klass, 0) + 1)

    def dispatch_rejection_summary(self) -> dict[str, Any]:
        """Read-only counts of refused dispatch attempts for the run summary.

        The refusal facts are the durable events' own facts (action identity +
        the body's reason); this summary just aggregates them by reason class
        and by action type/identity so a run can answer "were the refusals
        foreground, in-flight, or driver-level?" with numbers instead of one
        undifferentiated "input rejected" count.
        """
        by_type: dict[str, dict[str, int]] = {}
        by_identity: dict[str, dict[str, Any]] = {}
        for record in self._dispatch_rejection_records:
            action_type = record["action_type"]
            class_counts = by_type.setdefault(action_type, {})
            class_counts[record["reason_class"]] = (
                class_counts.get(record["reason_class"], 0) + 1)
            identity = by_identity.setdefault(record["action_id"], {
                "action_type": action_type, "count": 0,
                "by_reason_class": {}, "last_reason": None})
            identity["count"] += 1
            identity["by_reason_class"][record["reason_class"]] = (
                identity["by_reason_class"].get(record["reason_class"], 0) + 1)
            identity["last_reason"] = record["reason"]
        last = self._dispatch_rejection_records[-1] if self._dispatch_rejection_records else None
        return {
            "schema": "production-dispatch-rejection-summary-v1",
            "total": sum(self._dispatch_rejection_class_counts.values()),
            "by_reason_class": dict(sorted(
                self._dispatch_rejection_class_counts.items())),
            "by_action_type": {key: dict(sorted(value.items()))
                               for key, value in sorted(by_type.items())},
            "by_identity": {key: by_identity[key]
                            for key in sorted(by_identity)},
            "retained_records": len(self._dispatch_rejection_records),
            # The most recent refusal verbatim (the body's own reason) so a
            # reader of the run summary never has to reconstruct it.
            "last_reason": None if last is None else last["reason"],
            "last_reason_class": None if last is None else last["reason_class"],
            "last_action_id": None if last is None else last["action_id"],
            "last_action_type": None if last is None else last["action_type"],
            "learning_credit": False,
        }

    def _record_live_policy_event(
        self, intent: Mapping[str, Any], *, outcome: str, reason: str,
        authorization: Any = None,
    ) -> None:
        """Persist the **real** policy decision of one live dispatch attempt.

        Confirmed audit wiring (2026-09-13): the live dispatch path performs the
        safety resolution and ActionGate authorization for every intent, but only
        recorded ``production_action_authorization``.  The full-chain audit
        requires a ``production_policy`` source, so this writes the decision that
        actually happened (verdict, parameter hash, reason).  It never invents a
        decision: it is only called where one was already computed.  A failed
        audit write never changes dispatch behavior.
        """
        try:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_policy",
                payload={
                    "schema": "production-live-policy-v1",
                    "mode": "shadow" if self.config.shadow else "autonomous",
                    "action_id": str(intent.get("action_id")),
                    "action_type": str(intent.get("action_type")),
                    "parameters": dict(intent.get("parameters") or {}),
                    "outcome": str(outcome),
                    "reason": str(reason),
                    "verdict": (None if authorization is None
                                else getattr(authorization.verdict, "value",
                                             str(authorization.verdict))),
                    "parameter_hash": (None if authorization is None
                                       else getattr(authorization, "parameter_hash", None)),
                    "executed": str(outcome) == "dispatched",
                })
        except Exception:  # noqa: BLE001 - audit wiring must not affect dispatch
            pass

    # -- live input pacing (the body's own declared limit) -------------------
    def _live_declared_input_policy(self) -> DesktopPolicy | None:
        """The attached body's currently enforced input policy, if declared.

        Read-only: the runtime consumes the body's own declaration and never
        seeds, edits or widens it.  A body that publishes no usable policy
        yields ``None`` and the runtime then does not invent a limit.
        """
        window = self.window
        policy = getattr(window, "input_policy", None)
        return policy if isinstance(policy, DesktopPolicy) else None

    def _live_input_stopped(self) -> bool:
        """Whether the attached body still holds a fail-closed stopped adapter.

        A body that never exposed an adapter reports False: its refusals stay
        recorded facts and keep the pre-existing behavior.
        """
        window = self.window
        if window is None:
            return False
        stopped = getattr(window, "input_stopped", None)
        if stopped is None:
            return False
        try:
            return bool(stopped() if callable(stopped) else stopped)
        except Exception:  # noqa: BLE001 - a body probe must never break the loop
            return False

    # -- live input re-authorization (recoverable containment only) ----------
    def _live_input_authorization_failure(self) -> Mapping[str, Any] | None:
        """The body's own recorded input-authorization failure, if any.

        Read-only: a body that never requested input (capture-only) or declares
        no such record yields ``None`` and the pre-existing dispatch path is
        byte-for-byte unchanged.
        """
        window = self.window
        if window is None:
            return None
        failure = getattr(window, "input_authorization_failure", None)
        if callable(failure):
            try:
                failure = failure()
            except Exception:  # noqa: BLE001 - a body probe must never break the loop
                return None
        return failure if isinstance(failure, Mapping) else None

    def _live_input_authorized(self) -> bool | None:
        """The body's declared input-authorization state, or None if undeclared."""
        window = self.window
        if window is None:
            return None
        state = getattr(window, "input_authorized", None)
        return state if isinstance(state, bool) else None

    def _live_input_authorization_retryable(self) -> bool:
        """Whether the body itself still allows an authorization attempt.

        The body's own verdict (it knows whether the failure was a recoverable
        containment condition); the runtime never decides this from a reason
        string.
        """
        window = self.window
        if window is None:
            return False
        probe = getattr(window, "input_authorization_retryable", None)
        if probe is None:
            return False
        try:
            return bool(probe() if callable(probe) else probe)
        except Exception:  # noqa: BLE001 - a body probe must never break the loop
            return False

    def _attempt_live_reauthorization(
        self, intent: Mapping[str, Any], failure: Mapping[str, Any],
    ) -> str:
        """One explicit, recorded re-authorization attempt; returns its result.

        The runtime only asks the body to re-run its own checks -- it never
        seeds, edits, widens or replaces the policy, and it never passes a new
        grant.  Both the outcome and the body's own reason are recorded in the
        existing ``production_policy`` event stream and in the run summary.
        """
        window = self.window
        retry = getattr(window, "retry_input_authorization", None)
        self._live_reauthorization_attempts += 1
        attempt = self._live_reauthorization_attempts
        if not callable(retry):
            # A body that reports a recoverable failure but exposes no retry
            # entry point is treated as not retryable from here on: the stable
            # reason is recorded once and no further attempt is made.  No
            # refusal is counted here -- the body never refused anything.
            self._live_reauthorization_consecutive_failures += 1
            self._live_reauthorization_last_result = "not_retryable"
            self._live_reauthorization_last_reason = \
                LIVE_INPUT_AUTHORIZATION_FAILED_REASON
            self._live_reauthorization_last_detail = (
                "body declares no re-authorization entry point; the recorded "
                "failure is treated as not retryable")
            self._live_reauthorization_stopped_reason = \
                LIVE_INPUT_AUTHORIZATION_FAILED_REASON
            self._record_live_policy_event(
                intent, outcome="input_reauthorization_stopped",
                reason=(f"{LIVE_INPUT_AUTHORIZATION_FAILED_REASON}; "
                        f"{self._live_reauthorization_last_detail}"))
            return "not_retryable"
        try:
            retry()
        except Exception as exc:  # noqa: BLE001 - the body's verdict is the fact
            result = "refused"
            self._live_reauthorization_refused += 1
            self._live_reauthorization_consecutive_failures += 1
            detail = f"{type(exc).__name__}: {exc}"
            code = LIVE_INPUT_NOT_AUTHORIZED_REASON
        else:
            result = "granted"
            self._live_reauthorization_granted += 1
            self._live_reauthorization_consecutive_failures = 0
            detail = "the body re-ran its containment checks and granted input"
            code = LIVE_INPUT_REAUTHORIZED_REASON
        self._live_reauthorization_last_result = result
        self._live_reauthorization_last_reason = code
        self._live_reauthorization_last_detail = detail
        self._record_live_policy_event(
            intent,
            outcome=("input_reauthorized" if result == "granted"
                     else "input_reauthorization_refused"),
            reason=(f"input_reauthorization_attempt={attempt} "
                    f"result={result} class={failure.get('class')}: {detail}"))
        return result

    def _deny_unavailable_live_input(
        self, intent: Mapping[str, Any], failure: Mapping[str, Any],
    ) -> bool:
        """Deny one cycle whose body cannot be (re-)authorized; never retried.

        A non-recoverable failure (a real fault, a revoked grant, a policy
        refusal) is recorded once with one stable reason and attempts stop; a
        body that declares no retry entry point is treated the same way.  The
        intent produces no prediction, no dispatch, no episode and no learning
        credit, and the loop keeps observing.
        """
        reason = LIVE_INPUT_AUTHORIZATION_FAILED_REASON
        detail = str(failure.get("reason") or "input authorization failed closed")
        if self._live_reauthorization_stopped_reason is None:
            self._live_reauthorization_stopped_reason = reason
            self._live_reauthorization_last_result = "not_retryable"
            self._live_reauthorization_last_reason = reason
            self._live_reauthorization_last_detail = detail
            self._record_live_policy_event(
                intent, outcome="input_reauthorization_stopped",
                reason=f"{reason}; automatic re-authorization is refused: {detail}")
        payload = self._record_live_denial(
            intent,
            LiveActionDenied(
                reason, detail,
                action_id=str(intent.get("action_id") or ""),
                action_type=str(intent.get("action_type") or ""),
                permission_state={
                    "body_input_authorized": False,
                    "body_input_stopped": False,
                    "reauthorization_attempted": False,
                    "reauthorization_result": "not_retryable",
                    "authorization_failure_class": failure.get("class"),
                }))
        self._last_live_dispatch_report = {
            "outcome": "denied", "authorization": None, "denial": payload}
        return False

    def _ensure_live_dispatch_available(self, intent: Mapping[str, Any]) -> bool:
        """Make the body able to dispatch now, retrying authorization once.

        Confirmed live defect (``data/live-pilot-13``'s held-out run): the body
        authorized input only inside ``start()``; at that instant the declared
        window was not the foreground target, so ``_input_authorized`` stayed
        false for the whole run -- no declared policy was readable
        (``declared_max_actions_per_minute: null``), ``body_can_retry_dispatch``
        was false, and the run degenerated into background observation (0
        dispatches, 0 refusals) while the subject kept selecting actions.

        This is the runtime's one retry point, and it is deliberately narrow:

        * it runs only when an action actually needs dispatch (not as a
          background hammer), at most once per cycle;
        * it runs only while the body itself reports the recorded failure as a
          recoverable containment condition -- the body re-runs *every*
          containment check (foreground, bound target, region, permission) and
          only its verdict can grant the policy, so nothing is loosened here;
        * a non-recoverable failure (a real fault, a revoked grant, a
          fail-closed stop) is never retried: one stable reason is recorded and
          attempts stop (returns False: the intent is denied with the denial
          mechanism, no dispatch attempt, no prediction, no episode, no credit).

        Returns True when dispatch may proceed under the body's own policy.
        """
        failure = self._live_input_authorization_failure()
        if failure is None:
            return True
        if self._live_input_stopped():
            # The fail-closed stopped body keeps its own path (one stable
            # reason, the run stops); a stopped body is never re-authorized.
            return True
        if self._live_declared_input_policy() is not None:
            return True
        if (self._live_reauthorization_stopped_reason is not None
                or not self._live_input_authorization_retryable()):
            # Recorded once with one stable reason; attempts have stopped.
            return self._deny_unavailable_live_input(intent, failure)
        result = self._attempt_live_reauthorization(intent, failure)
        if result == "granted":
            return True
        if result == "not_retryable":
            return self._deny_unavailable_live_input(intent, failure)
        detail = str(failure.get("reason") or "input authorization failed closed")
        payload = self._record_live_denial(
            intent,
            LiveActionDenied(
                LIVE_INPUT_NOT_AUTHORIZED_REASON,
                f"{detail} (re-authorization attempt "
                f"{self._live_reauthorization_attempts} refused: "
                f"{self._live_reauthorization_last_reason})",
                action_id=str(intent.get("action_id") or ""),
                action_type=str(intent.get("action_type") or ""),
                permission_state={
                    "body_input_authorized": False,
                    "body_input_stopped": False,
                    "reauthorization_attempted": True,
                    "reauthorization_result": result,
                    "reauthorization_attempt": self._live_reauthorization_attempts,
                    "authorization_failure_class": failure.get("class"),
                }))
        self._last_live_dispatch_report = {
            "outcome": "denied", "authorization": None, "denial": payload}
        return False

    def _pace_live_dispatch(self) -> dict[str, Any]:
        """Wait until the body's declared input limit admits one more attempt.

        The wait is derived from the body's own declaration
        (``DesktopPolicy.max_actions_per_minute``).  When no usable declaration
        is readable, no limit is guessed: pacing is marked ``unenforced`` with a
        stable reason and the body's own fail-closed check stays the only
        authority.  Returns the read-only pacing record of this attempt.
        """
        policy = self._live_declared_input_policy()
        declared = None if policy is None else policy.max_actions_per_minute
        if policy is None:
            state, reason, limit = (
                "unenforced", "body_input_policy_unavailable", None)
        elif type(declared) is not int or declared < 1:
            state, reason, limit = (
                "unenforced", "body_input_policy_limit_invalid", None)
        else:
            state, reason, limit = (
                "enforced", "body_declared_max_actions_per_minute", declared)
        waited = 0.0
        if limit is not None:
            delay = live_pacing_delay_seconds(
                prior_times=tuple(self._live_dispatch_attempt_times),
                now=time.monotonic(), max_actions_per_minute=limit)
            if delay > 0:
                waited = delay
                time.sleep(delay)
        now = time.monotonic()
        self._live_dispatch_attempts += 1
        self._live_dispatch_attempt_times.append(now)
        if len(self._live_dispatch_attempt_times) > 4096:
            del self._live_dispatch_attempt_times[:2048]
        self._live_pacing_state = state
        self._live_pacing_reason = reason
        self._live_pacing_last_wait_seconds = waited
        if waited > 0:
            self._live_pacing_waits += 1
            self._live_pacing_waited_seconds += waited
        return {
            "pacing": state,
            "pacing_reason": reason,
            "declared_max_actions_per_minute": limit,
            "waited_seconds": waited,
        }

    def _wait_for_live_dispatch_pacing(self) -> bool:
        """Pace the live cycle's next attempt; True when it actually waited.

        The wait happens in the cycle (not inside the dispatch call) so the
        action's before-observation can be refreshed afterwards: a multi-second
        pacing wait must not make the dispatched action's causal antecedent a
        stale frame.  The pacing record is stashed for the per-cycle record.
        """
        if self._live_input_stopped():
            # The body already stopped: the dispatch call reports that fact and
            # the run ends, so there is no attempt worth pacing.
            return False
        report = self._pace_live_dispatch()
        if self._collect_live_cycles:
            self._live_cycle_stash["pacing"] = dict(report)
        return float(report.get("waited_seconds") or 0.0) > 0.0

    def _note_live_dispatch_accepted(self) -> None:
        """Record the accepted dispatch's own time and spacing (read-only)."""
        now = time.monotonic()
        self._live_dispatch_accepted += 1
        last = self._live_last_accepted_dispatch
        if last is not None:
            interval = now - last
            self._live_dispatch_intervals.append(interval)
            if len(self._live_dispatch_intervals) > 4096:
                del self._live_dispatch_intervals[:2048]
        self._live_last_accepted_dispatch = now
        self._live_accepted_dispatch_times.append(now)
        if len(self._live_accepted_dispatch_times) > 4096:
            del self._live_accepted_dispatch_times[:2048]

    def _report_live_input_stopped(
        self, intent: Mapping[str, Any],
    ) -> tuple[str, str]:
        """Record the body's stop **once** and stop this run from retrying.

        The durable facts are the body's own reason (already written by the
        refusal paths) and the stable runtime-side reason written here with the
        existing ``production_policy`` schema.  The continuous loop is asked to
        finish after this cycle instead of spinning on a stopped body.  No
        episode, prediction or learning credit is created, and a fail-closed
        stopped body is never re-authorized.  Returns the stable reason code and
        the detail text (both also durable in the event).
        """
        body_reason = getattr(self.window, "last_dispatch_reason", None)
        detail = LIVE_INPUT_STOPPED_DETAIL
        if isinstance(body_reason, str) and body_reason.strip():
            detail = f"{LIVE_INPUT_STOPPED_DETAIL}; body reason: {body_reason.strip()}"
        if self._live_input_stopped_reported:
            return (self._live_input_stopped_reason or LIVE_INPUT_STOPPED_REASON,
                    detail)
        self._live_input_stopped_reported = True
        self._live_input_stopped_reason = LIVE_INPUT_STOPPED_REASON
        self._record_live_policy_event(
            intent, outcome="input_stopped",
            reason=f"{LIVE_INPUT_STOPPED_REASON}; {detail}")
        runtime = self._continuous_runtime
        if runtime is not None:
            try:
                runtime.request_stop()
            except Exception:  # noqa: BLE001 - reporting must never raise
                pass
        return LIVE_INPUT_STOPPED_REASON, detail

    @staticmethod
    def _max_dispatches_in_rolling_minute(times: Sequence[float]) -> int:
        """Most accepted dispatches inside any rolling minute window."""
        start = 0
        maximum = 0
        for end in range(len(times)):
            while times[end] - times[start] > LIVE_PACING_WINDOW_SECONDS:
                start += 1
            maximum = max(maximum, end - start + 1)
        return maximum

    def live_input_pacing_report(self) -> dict[str, Any]:
        """Read-only run-summary view of pacing and stop facts.

        Declared limit, observed spacing, wait totals, refusal counts with the
        last reason, the stable input-stopped reason, and whether the body can
        still attempt a dispatch: the numbers a reader needs to tell "the
        subject paced itself inside the body's limit" apart from "the body
        refused and stopped" and from "the body refused this attempt but can
        try again" (a refusal that injected nothing leaves it usable).
        """
        policy = self._live_declared_input_policy()
        rejections = self.dispatch_rejection_summary()
        intervals = self._live_dispatch_intervals
        body_stopped = self._live_input_stopped()
        failure = self._live_input_authorization_failure()
        retryable = self._live_input_authorization_retryable()
        return {
            "pacing": self._live_pacing_state,
            "pacing_reason": self._live_pacing_reason,
            "declared_max_actions_per_minute": (
                None if policy is None else policy.max_actions_per_minute),
            "declared_verification_failure_limit": (
                None if policy is None else policy.verification_failure_limit),
            "attempts": self._live_dispatch_attempts,
            "dispatched": self._live_dispatch_accepted,
            "rejected": int(rejections["total"]),
            "rejections_last_reason": rejections["last_reason"],
            "waits": self._live_pacing_waits,
            "waited_seconds_total": round(self._live_pacing_waited_seconds, 6),
            "last_wait_seconds": round(self._live_pacing_last_wait_seconds, 6),
            "last_dispatch_interval_seconds": (
                None if not intervals else round(intervals[-1], 6)),
            "min_dispatch_interval_seconds": (
                None if not intervals else round(min(intervals), 6)),
            # The invariant the pacing exists for: inside any rolling minute the
            # body never saw more accepted actions than it declared.
            "max_dispatches_in_rolling_minute":
                self._max_dispatches_in_rolling_minute(
                    self._live_accepted_dispatch_times),
            "input_stopped_reason": self._live_input_stopped_reason,
            # Whether the attached body can still attempt a dispatch at all.
            # ``False`` only after a fail-closed stop (real driver fault,
            # verification failure limit, explicit stop) or when input can
            # neither be used nor regained; a containment or rolling-minute
            # refusal leaves it ``True`` so the next cycle may try again once
            # the condition recovers.
            "body_input_stopped": body_stopped,
            "body_can_retry_dispatch": (
                (not body_stopped) and (policy is not None or retryable)),
            # Input authorization facts (the live-pilot-13 held-out defect: the
            # body failed one containment check inside start() and no declared
            # policy was ever readable again).  These fields make "authorized",
            # "recoverable and being retried", "not authorized and not
            # retryable" and "stopped" separable in the run summary; every
            # re-authorization attempt is counted with its own result and the
            # body's own reason.
            "input_authorized": self._live_input_authorized(),
            "input_authorization_retryable": retryable,
            "input_authorization_failure": (
                None if failure is None
                else {
                    "class": failure.get("class"),
                    "reason": failure.get("reason"),
                    "attempts": failure.get("attempts"),
                }),
            "reauthorization_state": (
                ("retrying" if retryable else "stopped") if failure is not None
                else ("granted" if self._live_reauthorization_granted
                      else "not_needed")),
            "reauthorization_attempts": self._live_reauthorization_attempts,
            "reauthorization_granted": self._live_reauthorization_granted,
            "reauthorization_refused": self._live_reauthorization_refused,
            "reauthorization_consecutive_failures": (
                self._live_reauthorization_consecutive_failures),
            "reauthorization_last_result": self._live_reauthorization_last_result,
            # The last result's stable reason code and its detail text (the
            # body's own reason): "why can this body not dispatch now" is
            # answerable from the summary alone.
            "reauthorization_last_reason": self._live_reauthorization_last_reason,
            "reauthorization_last_detail": self._live_reauthorization_last_detail,
            "reauthorization_stopped_reason": (
                self._live_reauthorization_stopped_reason),
            "learning_credit": False,
        }

    def _dispatch_live_intent(
        self, intent: Mapping[str, Any], *, estimate: MotionEstimateView | None = None,
        before_frame: FramePacket | None = None,
    ) -> bool:
        """Authorize and dispatch one validated intent (fail closed).

        When the action is a canonical core-domain action, the P1 prediction is
        issued **after the gate grants it and before the organ is dispatched**,
        bound to this exact action type/parameters.  A transport-form action
        (whose canonical name is only known after the body resolves it) keeps the
        post-dispatch fallback in :meth:`_process_transition`.

        A refusal (:class:`LiveActionDenied`) is recorded as an observable denial
        and returns ``False`` without predicting or dispatching.  A
        schema-invalid intent stays a plain ``TypeError``/``ValueError`` and is
        **not** converted into a normal denial.

        The caller has already paced this attempt to the input limit the *body
        itself* declares (:meth:`_pace_live_dispatch`, so the attempt's own
        before-observation is taken after the wait).  A body whose authorized
        input has already stopped is never attempted again: the run records the
        stable reason and stops (see :data:`LIVE_INPUT_STOPPED_REASON`) instead
        of spinning on refusals.
        """
        self._require_booted()
        action_id = str(intent["action_id"])
        action_type = str(intent["action_type"])
        parameters = dict(intent["parameters"])
        if self._live_input_stopped():
            # The body already stopped itself (a real driver fault or the
            # verification failure limit).  A fail-closed stopped body is never
            # re-authorized -- that standing position is unchanged and is why
            # the recoverable-containment retry path (see
            # ``_ensure_live_dispatch_available``) refuses stopped bodies before
            # it ever reaches the body.  The refusal is kept durable through the
            # same denial mechanism as any other refusal (no prediction, no
            # dispatch, no episode, no credit), and the run stops attempting
            # with one stable reason.
            # A refusal that injected nothing (foreground/containment verdict,
            # rolling-minute limit) never sets this flag, so it is not retried
            # through this branch: it stays an ordinary recorded refusal and the
            # next cycle may attempt dispatch again.
            reason, detail = self._report_live_input_stopped(intent)
            denial_payload = self._record_live_denial(
                intent,
                LiveActionDenied(
                    reason, detail, action_id=action_id,
                    action_type=action_type,
                    permission_state={
                        "body_input_stopped": True,
                        "reauthorization_attempted": False,
                    }))
            self._last_live_dispatch_report = {
                "outcome": "input_stopped",
                "authorization": None,
                "denial": denial_payload,
            }
            return False
        try:
            safety = self._resolve_live_safety(intent)
        except LiveActionDenied as denial:
            denial_payload = self._record_live_denial(intent, denial)
            self._record_live_policy_event(
                intent, outcome="denied", reason=str(denial))
            self._last_live_dispatch_report = {
                "outcome": "denied", "authorization": None, "denial": denial_payload}
            return False
        input_spec = self.descriptor.organ(self.descriptor.input_organ_id)
        spec = ActionSpec(
            action_id=action_id,
            action_type=action_type,
            parameters=parameters,
            expected_effect=dict(safety["expected_effect"]),
            target_entity=safety["target_id"],
            device_id=self.descriptor.input_device_id,
            window_id=None if self.window is None else self.window.title,
            reversible=bool(safety["reversible"]),
            risk_level=RiskLevel(safety["risk_level"]),
            permission_level=PermissionLevel(safety["permission_level"]),
        )
        authorization = self.action_gate.authorize_action(spec)
        record: dict[str, Any] = {
            "schema": "production-live-authorization-v1",
            "action_id": action_id,
            "action_type": action_type,
            "parameters": parameters,
            "target_id": safety["target_id"],
            "permission_level": safety["permission_level"],
            "risk_level": safety["risk_level"],
            "reversible": safety["reversible"],
            "parameter_hash": authorization.parameter_hash,
            "verdict": authorization.verdict.value,
            "granted": authorization.verdict is AuthorizationVerdict.GRANTED,
            "organ_id": None,
            "organ_receipt": None,
        }
        if authorization.verdict is not AuthorizationVerdict.GRANTED:
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_action_authorization", payload=record)
            self._record_live_policy_event(
                intent, outcome="not_granted",
                reason=f"action gate: {authorization.verdict.value}",
                authorization=authorization)
            self._last_live_dispatch_report = {
                "outcome": "not_granted", "authorization": record, "denial": None}
            return False
        # 预测先于派发：授权已通过，但器官还没有收到任何输入。绑定到同一次
        # ActionSpec 的 `parameter_hash`，结算时用它核对"预测与派发同参"。
        prediction_ready = False
        if action_type in self._core_bridge.action_domain:
            prediction_ready = self._ensure_prediction(
                action_id, action_type, estimate,
                action_type=action_type, parameters=parameters,
                authorization_hash=authorization.parameter_hash)
            if prediction_ready:
                record["pre_dispatch_prediction"] = self._prediction_binding()
                # 参数条件化前向也在**派发之前**跑一次（只读审计）：证明"动作尚未
                # 发出时，主体已经用完整参数在 DN 上做过一次预测"。拿不到 pending
                # 预测（prediction_ready=False）时不跑、也不伪造这一项。
                if before_frame is not None:
                    record["dn_pre_dispatch"] = \
                        self._core_bridge.parameter_conditioned_preview(
                            before_frame, action_type, parameters)
        # 派发前记下观察流的游标：这就是这次动作后果的因果下界。
        self._record_dispatch_capture_cut(action_id)
        try:
            receipt = self.organ_registry.dispatch(
                input_spec.organ_id, action_id, action_type, parameters,
                authorization_token=authorization.parameter_hash,
                parameter_hash=authorization.parameter_hash,
                scope=input_spec.permission_scope)
        except Exception as exc:  # noqa: BLE001 - dispatch failure fails closed
            if prediction_ready:
                self._cancel_pending("live_dispatch_failed")
                record["pre_dispatch_prediction_cancelled"] = "live_dispatch_failed"
            record["organ_id"] = input_spec.organ_id
            record["dispatch_error"] = f"{type(exc).__name__}: {exc}"
            record["dispatch_rejection_class"] = _dispatch_rejection_class(
                record["dispatch_error"])
            self._note_dispatch_rejection(
                action_id=action_id, action_type=action_type,
                reason=record["dispatch_error"])
            if self._live_input_stopped():
                # The dispatch failure itself stopped the body: keep the stable
                # reason with the same durable record instead of retrying.
                record["input_stopped_reason"] = \
                    self._report_live_input_stopped(intent)[0]
            self.events.persist_system_event(
                session_id=self.config.session_id,
                environment_id=self.environment_id,
                generation=self.config.generation,
                source="production_action_authorization", payload=record)
            self._last_live_dispatch_report = {
                "outcome": "dispatch_error", "authorization": record, "denial": None}
            return False
        record["organ_id"] = input_spec.organ_id
        record["organ_receipt"] = {
            "action_id": receipt.action_id,
            "dispatched": bool(receipt.dispatched),
            "reason": receipt.reason,
        }
        if not receipt.dispatched:
            # The body's real refusal reason is a recorded fact of this attempt:
            # keep it (and a diagnosis-only class) in the same authorization
            # record and in the run summary, so "foreground / in flight /
            # driver" stay separable after the fact.  The reason text itself
            # comes from the body through the organ receipt (see
            # ``_ProductionInputProvider._deliver``).
            record["dispatch_rejection_class"] = _dispatch_rejection_class(
                receipt.reason)
            self._note_dispatch_rejection(
                action_id=receipt.action_id or action_id,
                action_type=action_type, reason=receipt.reason)
            if self._live_input_stopped():
                # The refusal was the body's own fail-closed stop (a real driver
                # fault).  Do not retry, do not fabricate a re-authorization:
                # keep one stable reason and let the run stop.  A refusal that
                # injected nothing (foreground/containment verdict, rolling
                # minute) leaves the body usable and is not reported as a stop.
                record["input_stopped_reason"] = \
                    self._report_live_input_stopped(intent)[0]
        if not receipt.dispatched and prediction_ready:
            self._cancel_pending("live_dispatch_rejected")
            record["pre_dispatch_prediction_cancelled"] = "live_dispatch_rejected"
        if receipt.dispatched:
            self._note_live_dispatch_accepted()
            # 与生产策略路径同一条 FIFO：被接受派发的授权记录入队，由它触发的
            # 那次转移结算时取走。没有这一步，live 路径的转移永远取不到自己的
            # 授权记录，结算就无法证明"预测与派发同一条动作"。
            record["dispatch_sequence"] = self._action_authorization_sequence
            self._action_authorization_sequence += 1
            self._pending_action_authorizations.append(record)
            if len(self._pending_action_authorizations) > 64:
                self._pending_action_authorizations.pop(0)
                self._action_authorization_dropped += 1
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action_authorization", payload=record)
        self._record_live_policy_event(
            intent,
            outcome=("dispatched" if receipt.dispatched else "dispatch_rejected"),
            reason=("organ dispatch accepted" if receipt.dispatched
                    else f"organ dispatch rejected: {receipt.reason}"),
            authorization=authorization)
        self._last_live_dispatch_report = {
            "outcome": ("dispatched" if receipt.dispatched else "dispatch_rejected"),
            "authorization": record, "denial": None}
        return bool(receipt.dispatched)


    def _await_live_transition(self) -> BodyTransition | None:
        """在**声明推导出的**窗口内轮询身体自己签发的转移记录。

        窗口使用与动作后观察**同一个**推导值（``_effect_wait_ns``：身体声明的
        移动周期、观察器声明的活跃节奏、配置声明的观察目标）。身体签发转移的
        门槛是它自己声明的移动周期，窗口必须覆盖它，否则每一次派发都会变成
        "窗口内没等到转移"（真机 `data/live-pilot-13` 的
        ``transition_not_observed_within_effect_window``）。

        无论等到与否，都把"等了多久、轮询了几次、身体声明的周期是多少、窗口是
        凭什么声明的"记进 ``_last_live_transition_wait``，供既有事件/摘要使用。
        """
        wait_ns = int(self._effect_wait_ns)
        started_ns = time.monotonic_ns()
        deadline = started_ns + wait_ns
        polls = 0
        poll = getattr(self.window, "poll_transition", None)
        if not callable(poll):
            self._last_live_transition_wait = {
                "available": False,
                "waited_ns": 0,
                "polls": 0,
                "wait_ns": wait_ns,
                "body_motion_period_ns": int(self._motion_period_seconds * 1e9),
                "reason": "body_has_no_transition_poll",
                "effect_wait_declaration": self.effect_wait_declaration(),
            }
            return None
        # 时钟单位必须与 deadline 一致（纳秒）：`time.monotonic()` 是秒，
        # 在 15.6 ms 粒度的 Windows 时钟上混用会让"窗口"永远不到期。
        #
        # 休眠必须**被剩余窗口夹住**：真机实测（`data/text-pilot-4`）窗口 50 ms、
        # 只轮询了 1 次、实际等了 63 ms——`time.sleep(5 ms)` 在被抢占的 Windows 上
        # 睡了约 58 ms，一次就把整个窗口睡完了。窗口内只轮询一次的"等待"不算等待，
        # 所以每次休眠不超过剩余窗口的四分之一，并且**跨过 deadline 之后仍然再轮询
        # 一次**（转移可能正好在那一刻就绪），然后才如实判"窗口内没等到"。
        poll_seconds = float(self.descriptor.poll_interval_seconds)
        while True:
            polls += 1
            transition = poll(time.monotonic_ns())
            if transition is not None:
                self._last_live_transition_wait = {
                    "available": True,
                    "outcome": "observed",
                    "waited_ns": time.monotonic_ns() - started_ns,
                    "polls": polls,
                    "wait_ns": wait_ns,
                    "body_motion_period_ns": int(self._motion_period_seconds * 1e9),
                    "effect_wait_declaration": self.effect_wait_declaration(),
                }
                return transition
            now_ns = time.monotonic_ns()
            if now_ns >= deadline:
                # 最后这一次轮询已经跨过窗口：转移可能就是在此刻就绪的，所以先
                # 再问一次，问不到才判"没等到"。绝不在窗口还没被真正问完时放弃。
                polls += 1
                transition = poll(time.monotonic_ns())
                if transition is not None:
                    self._last_live_transition_wait = {
                        "available": True,
                        "outcome": "observed",
                        "waited_ns": time.monotonic_ns() - started_ns,
                        "polls": polls,
                        "wait_ns": wait_ns,
                        "body_motion_period_ns": int(
                            self._motion_period_seconds * 1e9),
                        "effect_wait_declaration": self.effect_wait_declaration(),
                    }
                    return transition
                break
            time.sleep(min(poll_seconds,
                           max(0.0, (deadline - now_ns) / 4.0) / 1e9))
        self._last_live_transition_wait = {
            "available": True,
            "outcome": "not_observed_within_window",
            "waited_ns": time.monotonic_ns() - started_ns,
            "polls": polls,
            "wait_ns": wait_ns,
            "body_motion_period_ns": int(self._motion_period_seconds * 1e9),
            "reason": "transition_not_observed_within_effect_window",
            "effect_wait_declaration": self.effect_wait_declaration(),
        }
        # 内部价值通道：把**本周期已经持有**的身体事实折成锚点，供 Drive 在声明该通道时读
        # （未声明时没人读它 ⇒ 逐位不变）。**只填这里真的持有的字段**：其余留 None，
        # 由器官本体失败闭合（绝不补值、绝不用她自己的估计顶替）。
        _wait = self._last_live_transition_wait
        _wait_outcome = _wait.get("outcome") if isinstance(_wait, Mapping) else None
        self.body_anchored_facts = body_anchored_facts_from_cycle(RuntimeCycleFacts(
            transition_outcome=(
                None if _wait_outcome is None else str(_wait_outcome)),
            action_outcome_unknown=(
                None if _wait_outcome is None else str(_wait_outcome) == "UNKNOWN"),
            after_changed_fraction=getattr(
                self, "_last_after_changed_fraction", None),
        ))
        return None

    def _release_live_in_flight(
        self, intent: Mapping[str, Any],
    ) -> dict[str, Any]:
        """释放一条**已派发但后果未被观察到**的身体意图（绝不撤销动作本身）。

        live 路径只在"派发成功之后"轮询身体，因此一次超时之后如果没有释放，那条
        已经被接受的 in-flight 意图就永远占位：之后每一次派发都会被身体以
        ``an action is already in flight`` 拒掉（真机 `data/text-pilot-4`：一次
        24 秒处的超时之后，194 次派发全被拒、565 个循环全空转）。

        释放改变的**只有**记账：这次动作早已如实记为 ``outcome=UNKNOWN``、
        ``learning_credit=False``、无 episode 也不重试；那条产出（写进汇聚处的符号 /
        已经注入的输入）不被撤销。释放失败时不能只记一笔就继续跑——那正是空转的
        形状，所以按失败闭合停下这次运行并写明稳定理由。
        """
        release = getattr(self.window, "abandon_in_flight", None)
        reason = LIVE_IN_FLIGHT_RELEASE_REASON
        record: dict[str, Any] = {
            "supported": callable(release), "released": False,
            "reason": reason, "error": None,
        }
        if not callable(release):
            record["error"] = "body does not implement abandon_in_flight"
        else:
            try:
                record["released"] = bool(release(reason))
            except Exception as exc:  # noqa: BLE001 - 释放失败必须失败闭合
                record["error"] = f"{type(exc).__name__}: {exc}"
        if record["error"] is not None:
            self._report_live_in_flight_release_failed(intent, record)
        return record

    def _report_live_in_flight_release_failed(
        self, intent: Mapping[str, Any], record: Mapping[str, Any],
    ) -> tuple[str, str]:
        """记一次释放失败，并让本次运行停下（不在锁死的身体上空转）。"""
        detail = (f"{LIVE_IN_FLIGHT_RELEASE_FAILED_DETAIL}; "
                  f"{record.get('error')}")
        if self._live_input_stopped_reported:
            return (self._live_input_stopped_reason
                    or LIVE_IN_FLIGHT_RELEASE_FAILED_REASON, detail)
        self._live_input_stopped_reported = True
        self._live_input_stopped_reason = LIVE_IN_FLIGHT_RELEASE_FAILED_REASON
        self._record_live_policy_event(
            intent, outcome="in_flight_release_failed",
            reason=f"{LIVE_IN_FLIGHT_RELEASE_FAILED_REASON}; {detail}")
        runtime = self._continuous_runtime
        if runtime is not None:
            try:
                runtime.request_stop()
            except Exception:  # noqa: BLE001 - 报告本身绝不抛
                pass
        return LIVE_IN_FLIGHT_RELEASE_FAILED_REASON, detail


    def _settle_live_transition(
        self, transition: BodyTransition, before_frame: FramePacket,
        action_type: str, parameters: Mapping[str, Any],
    ) -> Any:
        feedback_before = (self._cognition.feedback_snapshot()
                           if self._collect_live_cycles else None)
        with _phase_span(self, "settle.process_transition"):
            episode = self._process_transition(
                transition, before_frame=before_frame, display_refreshed=False,
                action_type=action_type, parameters=parameters)
        core_transition = self._last_core_transition
        if episode is None or core_transition is None:
            self._stash_settlement(None, None)
            return episode
        # Publish the read-only cycle record from the same objects before any
        # further bookkeeping: one causal identity for this cycle.
        self._stash_settlement(core_transition, episode)
        error_field = getattr(core_transition, "error", None)
        before_obs = getattr(core_transition, "before", None)
        after_obs = getattr(core_transition, "after", None)
        if error_field is not None:
            with _phase_span(self, "settle.feedback"):
                self._cognition.consume_error_feedback(
                    error_field, str(action_type), dict(parameters),
                    enabled=self._error_feedback_enabled)
        if self._collect_live_cycles:
            self._live_cycle_stash["settlement"]["feedback"] = {
                "enabled": self._error_feedback_enabled,
                "before": feedback_before,
                "after": self._cognition.feedback_snapshot(),
            }
        if before_obs is not None:
            with _phase_span(self, "settle.segmenter"):
                self._cognition.feed_segmenter(before_obs)
        if before_obs is not None and after_obs is not None:
            # 与修复链用的是**同一个**目标身份表达式（`_frame_target_id` → 身体声明
            # 的 `target_scope`）：证据池里存的 `target_id` 就是链在比较"不同目标"
            # 时读的那个值；未声明时写的是显式未声明标记（不是传输标签）。
            target = self._frame_target_id(before_frame)
            ordinal = self._core_action_ordinal(action_type)
            if ordinal is None:
                # The core/ledger layer cannot express this action type.  Report
                # the boundary; the evidence entry still carries the exact
                # parameter identity, and no hash bucket is substituted.
                self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_evidence_action_domain",
                    payload={
                        "status": "UNEXPRESSIBLE",
                        "action_type": str(action_type),
                        "diagnostic": (
                            "action type is outside the declared core action "
                            "domain; no core ordinal is fabricated"),
                    })
            with _phase_span(self, "settle.pool_append"):
                self._cognition.append_evidence(
                    episode=episode, action_index=ordinal,
                    before_observation=before_obs, after_observation=after_obs,
                    target_id=str(target),
                    action_id=action_digest_of(str(action_type), dict(parameters)),
                    action_key=self._live_action_identity_key(
                        str(action_type), dict(parameters)),
                    # 身体**自己声明**的情境事实（逐字；未声明时 None ⇒ 池条目里连
                    # 这个键都不出现，旧根逐位不变）与身体声明的弃答事实（同上）。
                    situation_facts=self._situation_facts_for_pool_entry(),
                    abstention=self._declared_abstention_fact(),
                    into_void=self._declared_into_void_fact(),
                    # 声明的"一次暴露即绑定"路径的**逐周期事实**（§F/F1）：同一条
                    # 转移的同一次选择（与结算事件用的是同一份记录）。没有声明这条
                    # 路径时 None ⇒ 池条目里连这个键都不出现，旧根逐位不变。
                    binding_facts=self._verified_binding_pool_fact(),
                    # §AO：逐候选耐久遥测（同一份记录；只在声明时出现，未声明时
                    # None ⇒ 池条目里连这个键都不出现，旧根逐位不变）。
                    candidate_telemetry=self._candidate_telemetry_pool_fact(),
                    # §V：帧对齐的**逐条事实**（只在声明时出现；未声明时 None ⇒
                    # 池条目里连这个键都不出现，旧根逐位不变）。
                    task_frame_facts=self._dn_task_frame_pool_fact(),
                    # §AD：时间线的**逐条事实**（同上：只在声明时间线时出现，
                    # 未声明时 None ⇒ 池条目逐字节不变；**零新 I/O**，搭这一条
                    # 既有追加）。
                    timeline_facts=self._dn_timeline_pool_fact())
        with _phase_span(self, "settle.checkpoint_request"):
            self._settle_live_checkpoint(
                verified=episode.verification_status == "VERIFIED")
        return episode

    def _declared_situation_facts(self) -> dict[str, Any] | None:
        """身体**自己声明**的情境事实（逐字照抄），或 ``None``（没有声明）。

        唯一取用路径是身体自己的 ``production_facts()["self_observation"]
        ["situation"]``（自观察合同里那条声明情境码的同一个事实）。规则：

        - 身体没有这个入口、调用失败、没有 ``self_observation``、没有 ``situation``、
          或 ``statement_pending`` 不是一个真正的布尔值 → 返回 ``None``：**取不到就
          不写**，绝不推断、绝不默认 ``False``；
        - 取到时逐字带上声明事实，并写明来源是身体自己的声明（``source``），使
          "这条池条目为什么这么记"在数据根里可读。
        """
        body = getattr(self, "window", None)
        reader = getattr(body, "production_facts", None)
        if not callable(reader):
            return None
        try:
            facts = reader()
        except Exception:  # noqa: BLE001 - 读不到声明就不写，绝不伪造一个事实
            return None
        if not isinstance(facts, Mapping):
            return None
        block = facts.get("self_observation")
        situation = block.get("situation") if isinstance(block, Mapping) else None
        if not isinstance(situation, Mapping):
            return None
        pending = situation.get("statement_pending")
        if not isinstance(pending, bool):
            return None
        record: dict[str, Any] = {
            "source": "body-declaration",
            "statement_pending": bool(pending),
        }
        code = situation.get("situation_code")
        if isinstance(code, int) and not isinstance(code, bool):
            record["situation_code"] = int(code)
        problem_id = situation.get("current_problem_id")
        if isinstance(problem_id, str) and problem_id:
            record["current_problem_id"] = problem_id
        # 题身份的**稳定键**（§D/D2）：身体声明的当前语句的内容摘要。位置编号
        # （``current_problem_id`` 里的 index）每次呈现都不同，按位置绑定等于
        # "每道题只看一次就忘"；内容摘要才是"这一行是什么"的身份。摘要由身体自己
        # 声明的那道语句算出，不含答案、不含算式规则。
        statement = situation.get("current_problem_statement")
        if isinstance(statement, str) and statement:
            # 摘要只允许一份实现（§F/F2）：与身体、与选择侧、与写侧的绑定键同一个
            # 函数（`problem_identity_for_statement`），不在这里另写一遍哈希。
            record[PROBLEM_IDENTITY_FACT_KEY] = problem_identity_for_statement(
                statement)
        return record

    def declared_judged_problem_identity(
        self, *, require_pinned: bool = True,
    ) -> dict[str, Any] | None:
        """**选择侧**读的"这一次产出将被判定的那道题"的身份记录，或 ``None``。

        唯一取用路径是身体自己的声明（`declared_judged_problem_identity`，与派发绑题
        共用同一份唯一实现）；取不到、没有声明绑题规则、或这一次没拿到钉住的那道题
        一律返回 ``None``（Drive 的绑定路径据此**不绑定**，绝不退化成"按动作身份
        全局绑定"，也绝不猜一道题）。

        ``require_pinned=False``（§K/K2 的题内容身份那一层专用）把身体在**回落**到
        "派发那一刻的当前题"时给出的那份身份也交出来（``pinned`` 仍如实为
        ``False``，``reason`` 逐字保留）；绑定路径一律用缺省值，语义一字未改。
        """
        body = getattr(self, "window", None)
        reader = getattr(body, "declared_judged_problem_identity", None)
        if not callable(reader):
            return None
        try:
            identity = reader(require_pinned=require_pinned)
        except TypeError:
            # 身体没有这个关键字（另一条通道 / 旧实现）：按旧语义读一次，绝不伪造。
            try:
                identity = reader()
            except Exception:  # noqa: BLE001
                return None
        except Exception:  # noqa: BLE001 - 读不到声明就不绑定，绝不伪造
            return None
        return identity if isinstance(identity, Mapping) else None

    def _declared_abstention_fact(self) -> str | None:
        """本次结算的转移里**身体自己声明**的弃答事实码，或 ``None``。

        只从这条转移自己的验证元数据读（``abstention``），并且只接受已声明的两个
        取值；其它任何东西（缺失、形状不对、未知 token）一律返回 ``None``——读不到
        就是读不到，绝不推断。
        """
        record = self._last_environment_verification
        if not isinstance(record, Mapping):
            return None
        token = record.get("abstention")
        if isinstance(token, str) and token in DECLARED_ABSTENTION_TOKENS:
            return token
        return None

    def _declared_into_void_fact(self) -> bool | None:
        """本次结算的转移里**身体自己声明**的"发给了空气"事实，或 ``None``。

        只从这条转移自己的验证元数据读（``produced_into_void``），只接受真正的
        布尔值：缺失、形状不对（字符串 / 0 / 1）一律返回 ``None``——**取不到就不
        写**，绝不推断、绝不默认 ``False``。
        """
        record = self._last_environment_verification
        if not isinstance(record, Mapping):
            return None
        declared = record.get(DECLARED_INTO_VOID_FACT_KEY)
        return declared if isinstance(declared, bool) else None

    def _capture_live_audio(self, logical_tick: int) -> None:
        """Ingest real audio-organ events onto the shared subject timeline.

        The observer is an adapter boundary only: it must return canonical AUDIO
        events, which are persisted to the one event store and kept in the bounded
        in-process window.  No sample, transcript, or placeholder is synthesized.
        """
        observer = self._audio_observer
        if observer is None:
            return
        events = observer(logical_tick)
        if events is None:
            return
        if isinstance(events, (str, bytes)):
            raise TypeError("audio_observer must return canonical events")
        with self._audio_events_lock:
            known = {item.event_id for item in self._audio_events}
        for event in tuple(events):
            if not isinstance(event, CanonicalEvent):
                raise TypeError("audio_observer returned a non-canonical event")
            if event.modality is not Modality.AUDIO:
                raise ValueError("audio_observer returned a non-audio event")
            if event.event_id in known:
                continue
            self.events.persist(event)
            with self._audio_events_lock:
                self._audio_events.append(event)
            known.add(event.event_id)

    def _persist_drive_selection(self) -> None:
        """Publish the Drive's exact-identity selection state without an outcome.

        A chosen action can be refused before dispatch, rejected by the body, or
        produce no observed transition.  In every such case the drive's own
        visits/fatigue memory must still survive a restart, otherwise it will
        re-select the same action from the same intrinsic score.  This never
        records an outcome, error, episode, reward, or learning credit: it only
        republishes what the drive already recorded at selection time.
        """
        drive = self._cognition.drive
        if drive is None:
            return
        try:
            drive.persist_selection()
        except Exception as exc:  # noqa: BLE001 - persistence failure is reported, not hidden
            try:
                self.events.persist_system_event(
                    session_id=self.config.session_id,
                    environment_id=self.environment_id,
                    generation=self.config.generation,
                    source="production_drive_selection_persist_failure",
                    payload={
                        "schema": "production-drive-selection-persist-failure-v1",
                        "error": f"{type(exc).__name__}: {exc}",
                        "learning_credit": False,
                    })
            except Exception:  # noqa: BLE001 - never let bookkeeping kill the loop
                pass

    def _record_live_outcome_unknown(
        self, intent: Mapping[str, Any], *,
        in_flight_release: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a dispatched action whose causal transition was never observed.

        This is the honest third case: the action left the subject (the organ
        receipt said dispatched) but no before/after consequence arrived inside
        the effect window.  It is neither success nor failure, so the event is
        marked ``outcome=UNKNOWN`` with ``learning_credit=False``; the pending
        prediction is settled ``EXPIRED`` (no credit) instead of being left
        pending forever or rewritten as a failure/reward.  Nothing is resent.

        ``in_flight_release`` carries the separate fact that the body's accepted
        intent was released again (see ``_release_live_in_flight``): without it
        the body would refuse every later dispatch.  It changes no verdict — the
        release is bookkeeping, not a consequence.
        """
        action_id = str(intent.get("action_id") or "")
        action_type = str(intent.get("action_type") or "")
        parameters = dict(intent.get("parameters") or {})
        identity = self._pending
        wait = self._last_live_transition_wait
        reason = "transition_not_observed_within_effect_window"
        if isinstance(wait, Mapping) and wait.get("reason"):
            reason = str(wait["reason"])
        expired = False
        if identity is not None and (
                not action_id or identity.action_id == action_id):
            expired = self._expire_pending(reason)
        self.events.persist_system_event(
            session_id=self.config.session_id,
            environment_id=self.environment_id,
            generation=self.config.generation,
            source="production_action_outcome_unknown",
            payload={
                "schema": DN_ACTION_OUTCOME_UNKNOWN,
                "action_id": action_id or (None if identity is None else identity.action_id),
                "action_type": action_type,
                "parameters": parameters,
                "outcome": "UNKNOWN",
                "reason": reason,
                "effect_wait_seconds": float(self.effect_wait_seconds),
                "dispatched": True,
                "episode_created": False,
                "learning_credit": False,
                "retried": False,
                "prediction_id": None if identity is None else identity.prediction_id,
                "prediction_expired": bool(expired),
                # 这一次"没等到身体签发转移"的完整事实：等了多久、轮询了几次、
                # 身体声明的移动周期、窗口凭什么声明、观察器声明的节奏与它自己
                # 测得的采集节奏估计。有了这些，"窗口与采集节奏不匹配"以后一眼
                # 可诊断，而不是只剩一个布尔结论。
                "transition_wait": (None if not isinstance(wait, Mapping)
                                    else dict(wait)),
                # 这条 in-flight 意图被释放的事实：只有记账被解除，动作本身
                # （已产出的符号 / 已注入的输入）不被撤销，判定仍是 UNKNOWN。
                "in_flight_release": (None if in_flight_release is None
                                      else dict(in_flight_release)),
                "body_motion_period_ns": int(self._motion_period_seconds * 1e9),
                "effect_wait_declaration": self.effect_wait_declaration(),
                "observer_cadence": self._observer_cadence_record(),
            },
        )

    def _live_cycle(self, logical_tick: int) -> Any:
        self._require_booted()
        # §C 只读分相计时：一个周期的分相记录（观察/选择/派发/等转移/结算），
        # 外加**同一线程上紧接着发生的**检查点各段。只读，不改变任何行为。
        _cycle_started = time.perf_counter()
        _checkpoint_phase = self._last_checkpoint_phase_record
        self._last_checkpoint_phase_record = None
        self._cycle_phase_record = {
            "logical_tick": int(logical_tick),
            "checkpoint_phases": (None if not _checkpoint_phase
                                  else dict(_checkpoint_phase)),
        }
        try:
            return self._live_cycle_inner(logical_tick)
        finally:
            record = self._cycle_phase_record
            self._cycle_phase_record = None
            if record is not None:
                record["cycle.total"] = time.perf_counter() - _cycle_started
                _note_phase(self, "cycle.total", record["cycle.total"])
                self._phase_timing.record_cycle(record)
                # §C：live 路径的"一个周期 = 一次真实转移"也进实测 EMA——否则
                # `_effective_checkpoint_interval()` 在 live 路径上永远用不上实测
                # （修复前它只被 `run(steps)` 路径更新，live 的 span 恒为 0）。
                span = record["cycle.total"]
                self._transition_span_seconds = (
                    span if self._transition_span_seconds <= 0.0
                    else 0.5 * self._transition_span_seconds + 0.5 * span)

    def _live_cycle_inner(self, logical_tick: int) -> Any:
        self._capture_live_audio(logical_tick)
        if self._collect_live_cycles:
            self._live_cycle_stash = {
                "logical_tick": logical_tick, "selector_invoked": False}
        self._last_live_dispatch_report = None
        self._last_live_transition_wait = None
        # 每个周期都重新捕获：绝不把上一周期的声明事实当成这一周期的（宁可为空）。
        self._cycle_declared_situation_fact = None
        # 本周期使用的等待窗口按**当前声明**刷新一次：观察器降档（真机 120 Hz
        # 声明 → CPU 存活档 1 Hz 声明）之后，转移轮询与动作后观察必须用同一个
        # 由声明推导出的窗口，而不是开机时算出的短窗口。
        self._refresh_effect_wait_ns()
        try:
            _phase_started = time.perf_counter()
            _phase_cpu_started = time.process_time()
            sample, estimate = self._live_sample()
            _note_cycle_phase_pair(self, "cycle.sample",
                                   time.perf_counter() - _phase_started,
                                   time.process_time() - _phase_cpu_started)
            if sample is None:
                # No real observation is available: abstain.  An abstention is
                # not an action; the scheduler's idle wait prevents a busy loop.
                self._set_cycle_outcome("no_observation")
                return None
            # 确证的生产事件审计接线（2026-09-13）：live 连续观察路径真实地取得了
            # 一帧观察，但此前只落 `production_observation`（无动作分支）或什么都不
            # 落（有动作分支），使 full-chain 审计要求的 `production_continuous_observer`
            # 源缺失。这里对**每一帧真实观察**记一条系统事件（frame_id / 观察器统计 /
            # 采集后端）；不伪造任何未发生的观察，也不影响观察/派发路径。
            self._record_continuous_observer(sample)
            if self._collect_live_cycles:
                self._live_cycle_stash["selector_invoked"] = True
            _phase_started = time.perf_counter()
            _phase_cpu_started = time.process_time()
            intent = None if self._selector is None else self._selector(
                logical_tick, self._subject_core)
            _note_cycle_phase_pair(self, "cycle.selector",
                                   time.perf_counter() - _phase_started,
                                   time.process_time() - _phase_cpu_started)
            if intent is None:
                self._observe_without_action(sample)
                self._set_cycle_outcome("abstain")
                return None
            normalized = self._normalize_selector_intent(intent, logical_tick)
            self._stash_action(normalized)
            # 需要派发但身体当前不能派发（启动时包含性授权失败且尚未恢复）时，
            # 运行时在这里发起**一次**显式、有记录的再授权尝试：身体会重跑全部
            # 包含检查（前台、目标绑定、区域、权限），只有它自己的判定能授权；
            # 不可恢复的失败绝不重试。失败则以既有 denial 机制记录本周期意图
            # （无预测、无派发、无 episode、无学习信用），循环继续观察。
            if not self._ensure_live_dispatch_available(normalized):
                self._observe_without_action(sample)
                self._set_cycle_outcome("denied")
                if self._collect_live_cycles:
                    self._live_cycle_stash["dispatch"] = \
                        self._last_live_dispatch_report
                return None
            # 配速可能等待若干秒（见 `_pace_live_dispatch`：按身体声明的每分钟动作
            # 上限，绝不改动该上限）。等待跨过时间窗口后画面已经变化，所以这里
            # 重新取一次**真实现察**作为这次动作的"动作前"观察：被派发动作的因果
            # 前件不能是一张配速前的旧图。未发生等待时这一步不改变既有行为。
            if self._wait_for_live_dispatch_pacing():
                refreshed, refreshed_estimate = self._live_sample()
                if refreshed is not None:
                    sample, estimate = refreshed, refreshed_estimate
                    self._record_continuous_observer(sample)
            before_frame = self._packet_from_sample(sample)
            # 把真实运动估计交给前置预测；不再让 P1 观测恒为 (0.0,)。
            _phase_started = time.perf_counter()
            _phase_cpu_started = time.process_time()
            dispatched = self._dispatch_live_intent(
                normalized, estimate=estimate, before_frame=before_frame)
            _note_cycle_phase_pair(self, "cycle.dispatch",
                                   time.perf_counter() - _phase_started,
                                   time.process_time() - _phase_cpu_started)
            dispatch_report = self._last_live_dispatch_report
            if self._collect_live_cycles:
                self._live_cycle_stash["dispatch"] = dispatch_report
            if not dispatched:
                self._observe_without_action(sample)
                self._set_cycle_outcome(
                    str((dispatch_report or {}).get("outcome") or "not_dispatched"))
                return None
            _phase_started = time.perf_counter()
            _phase_cpu_started = time.process_time()
            transition = self._await_live_transition()
            _note_cycle_phase_pair(self, "cycle.await_transition",
                                   time.perf_counter() - _phase_started,
                                   time.process_time() - _phase_cpu_started)
            if transition is None:
                release = self._release_live_in_flight(normalized)
                self._record_live_outcome_unknown(
                    normalized, in_flight_release=release)
                self._set_cycle_outcome("unknown")
                return None
            _phase_started = time.perf_counter()
            _phase_cpu_started = time.process_time()
            result = self._settle_live_transition(
                transition, before_frame,
                str(normalized["action_type"]), dict(normalized["parameters"]))
            _note_cycle_phase_pair(self, "cycle.settle",
                                   time.perf_counter() - _phase_started,
                                   time.process_time() - _phase_cpu_started)
            self._set_cycle_outcome("settled" if result is not None else "no_episode")
            return result
        finally:
            # Persist selection memory on every exit.  The success path already
            # persisted (dirty is empty), so this is a no-op there.
            self._persist_drive_selection()
            self._finish_live_cycle_record()

    def _require_booted(self) -> None:
        if not self._booted or self.window is None:
            raise RuntimeError("production runtime is not booted")


def run_production(
    *,
    data_root: Path,
    steps: int,
    seed: int = 0,
    policy: PolicyHook | None = None,
    shadow: bool = False,
    headless: bool = False,
    window_title: str = "",
    policy_path: Path | None = None,
    audio_sources: tuple[str, ...] = (),
    audio_device_ids: tuple[str | None, ...] = (),
    audio_block_duration_s: float = 0.1,
    effect_wait_seconds: float | None = None,
    effect_poll_seconds: float = 0.005,
    effect_changed_fraction: float = 0.001,
    environment_id: str | None = None,
    environment_config: Any = None,
    dn_output_readout: str = READOUT_CLAMPED_BASIS,
    dn_action_encoding: str = ACTION_ENCODING_CONTENT_HASH,
    dn_candidate_fairness_policy: CandidateFairnessPolicy | None = None,
    dn_joint_readout_policy: JointReadoutPolicy | None = None,
    dn_joint_candidate_fairness_policy: JointCandidateFairnessPolicy | None = None,
    dn_action_consequence_policy: ActionConsequencePolicy | None = None,
    **adapter_options: Any,
) -> ProductionRunResult:
    """The one supported production training entrypoint."""
    runtime = ProductionRuntime.create(
        data_root=data_root,
        seed=seed,
        policy=policy,
        shadow=shadow,
        headless=headless,
        window_title=window_title,
        policy_path=policy_path,
        audio_sources=audio_sources,
        audio_device_ids=audio_device_ids,
        audio_block_duration_s=audio_block_duration_s,
        effect_wait_seconds=effect_wait_seconds,
        effect_poll_seconds=effect_poll_seconds,
        effect_changed_fraction=effect_changed_fraction,
        environment_id=environment_id,
        environment_config=environment_config,
        dn_output_readout=dn_output_readout,
        dn_action_encoding=dn_action_encoding,
        dn_candidate_fairness_policy=dn_candidate_fairness_policy,
        dn_joint_readout_policy=dn_joint_readout_policy,
        dn_joint_candidate_fairness_policy=dn_joint_candidate_fairness_policy,
        dn_action_consequence_policy=dn_action_consequence_policy,
        **adapter_options,
    )
    return runtime.run(steps)


# -- Live input pacing (the body's own declared limit) -------------------------
# Confirmed live defect (``data/live-pilot-11``): the runtime dispatched 12
# actions in 13.17 s and the desktop adapter's own rolling-minute check refused
# the 13th (``DesktopPolicy.max_actions_per_minute``).  The fix is *not* a
# looser limit: the body keeps its exact check, and the runtime paces its own
# dispatch attempts to the limit the body declares so the subject never walks
# into the wall.  When no usable declaration is readable, no limit is guessed:
# pacing is reported ``unenforced`` with a stable reason and the body's own
# fail-closed check remains the only authority.
#
# The wall itself (semantics of the refusal, 2026-09-16): hitting it injects
# nothing, so it is a refusal of *this attempt*, recorded with the body's own
# reason -- it no longer fail-closed stops the body permanently.  Only a real
# driver fault (an exception inside the injection path) stops the body; the
# permanent stop reported by ``LIVE_INPUT_STOPPED_REASON`` now covers those and
# the verification-failure limit.  The declared limit is still enforced by the
# same body-side check on every attempt.
LIVE_PACING_WINDOW_SECONDS = 60.0
# Slack added to the body's rolling minute before the runtime tries again.  The
# runtime records its attempt time just before the dispatch call while the body
# records the accept time slightly later, so a wider window guarantees the body
# can never count one more action inside its own minute than the runtime counted.
LIVE_PACING_WINDOW_MARGIN_SECONDS = 0.5
# Stable reason recorded when the body has already stopped: the run stops
# attempting instead of spinning on refusals, and the stopped body is never
# re-authorized (its own fail-closed stop is the standing verdict).
LIVE_INPUT_STOPPED_REASON = "body_input_stopped"
LIVE_INPUT_STOPPED_DETAIL = (
    "the body's own fail-closed stop (a real driver fault or the verification "
    "failure limit) left input unauthorized; a fail-closed stopped body is "
    "never re-authorized automatically, so the run stops attempting dispatch "
    "and reports this stable reason for human intervention")

# Stable facts for the *other* way a dispatched action ends without a measured
# consequence: the body accepted the intent, but the transition was not observed
# inside the derived effect window.  The outcome itself stays the honest
# ``UNKNOWN``; the only thing released is the body's in-flight bookkeeping, which
# would otherwise refuse every later dispatch forever.  A body that cannot
# release it is a contract fault, so the run stops instead of spinning.
LIVE_IN_FLIGHT_RELEASE_REASON = "transition_not_observed"
LIVE_IN_FLIGHT_RELEASE_FAILED_REASON = "body_in_flight_release_failed"
LIVE_IN_FLIGHT_RELEASE_FAILED_DETAIL = (
    "the body accepted a dispatch intent but did not release it after its "
    "transition was never observed inside the effect window; every later "
    "dispatch would be refused as 'already in flight', so the run stops instead "
    "of spinning on a locked body")

# Stable reason codes for the one *bounded* exception to the "never call
# authorize_input on the subject's behalf" position (see
# ``_ensure_live_dispatch_available``): when the body itself reports a
# **recoverable containment** authorization failure, the runtime asks the body
# to re-run its own checks once per needed cycle.  These are denial reasons:
# nothing is predicted, dispatched, or credited.
#   * ``body_input_not_authorized`` -- the retry was attempted and the body's
#     containment verdict refused it again (the condition has not recovered).
#   * ``body_input_authorization_failed`` -- the failure is not retryable
#     (a real fault, a revoked grant, or a body with no retry entry point); one
#     stable reason is recorded and attempts stop.
LIVE_INPUT_NOT_AUTHORIZED_REASON = "body_input_not_authorized"
LIVE_INPUT_AUTHORIZATION_FAILED_REASON = "body_input_authorization_failed"
# Stable code of a granted re-authorization (recorded as the last reason).
LIVE_INPUT_REAUTHORIZED_REASON = "body_input_reauthorized"


def live_pacing_delay_seconds(
    *, prior_times: Sequence[float], now: float, max_actions_per_minute: int,
) -> float:
    """Seconds to wait before the next body dispatch (read-only arithmetic).

    ``prior_times`` are the runtime's own dispatch-attempt times in monotonic
    seconds.  The body refuses an attempt while ``max_actions_per_minute``
    actions are inside its rolling minute, so the wait lasts until enough of the
    counted attempts have left a *wider* window (the declared window plus
    :data:`LIVE_PACING_WINDOW_MARGIN_SECONDS`).  With fewer counted attempts
    than the declared limit the wait is zero: the body's check is the only
    authority and this function never invents a budget of its own.  A missing or
    non-positive limit is refused instead of guessed.
    """
    if type(max_actions_per_minute) is not int or max_actions_per_minute < 1:
        raise ValueError(
            "declared max_actions_per_minute must be a positive integer")
    limit = max_actions_per_minute
    window = LIVE_PACING_WINDOW_SECONDS + LIVE_PACING_WINDOW_MARGIN_SECONDS
    recent = sorted(float(stamp) for stamp in prior_times
                    if float(stamp) > float(now) - window)
    if len(recent) < limit:
        return 0.0
    # The oldest attempt that must leave before the body's own window can hold
    # at most ``limit - 1`` counted attempts again.
    oldest = recent[len(recent) - limit]
    return max(0.0, oldest + window - float(now))


# -- Dispatch refusal classes (diagnosis vocabulary; text is kept verbatim) ----
# The body's own reason string is the only fact available after the fact, so it
# is classified with an explicit, ordered rule set instead of being collapsed
# into one generic "rejected" count.  The three classes the live evidence must
# be able to separate are "foreground", "in-flight" and "driver-unavailable";
# finer labels are used where the reason really says more.  Classification is
# diagnosis only: it never changes dispatch, authorization or any gate.
DISPATCH_REJECTION_CLASS_FOREGROUND = "foreground"
DISPATCH_REJECTION_CLASS_IN_FLIGHT = "in-flight"
DISPATCH_REJECTION_CLASS_DRIVER_UNAVAILABLE = "driver-unavailable"
DISPATCH_REJECTION_CLASS_DRIVER_ERROR = "driver-error"
DISPATCH_REJECTION_CLASS_DRIVER_RATE_LIMIT = "driver-rate-limit"
DISPATCH_REJECTION_CLASS_AUTHORITY = "authority"
DISPATCH_REJECTION_CLASS_UNCLASSIFIED = "unclassified"

_DISPATCH_REJECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (DISPATCH_REJECTION_CLASS_IN_FLIGHT,
     ("already in flight", "action is in flight", "in flight")),
    (DISPATCH_REJECTION_CLASS_FOREGROUND,
     ("foreground", "not the declared target", "target verification",
      "declared window", "containment", "not_verified",
      "outside allowed region", "outside region", "outside window client area",
      "outside selected display")),
    (DISPATCH_REJECTION_CLASS_DRIVER_RATE_LIMIT,
     ("rate limit", "rate-limit")),
    (DISPATCH_REJECTION_CLASS_AUTHORITY,
     ("not authorized", "unauthorized", "permission")),
    (DISPATCH_REJECTION_CLASS_DRIVER_UNAVAILABLE,
     ("stopped", "unavailable", "not attached", "no provider", "closed",
      "not running", "no such")),
    (DISPATCH_REJECTION_CLASS_DRIVER_ERROR,
     ("executor error", "dispatch blocked", "blocked", "error")),
)


def _json_safe_evidence(value: Any) -> Any:
    """环境侧的验证证据进事件载荷前的诚实转换。

    JSON 安全的标量/映射/序列原样保留（映射的键按字符串写），非有限浮点与其它
    类型如实记成"这是什么类型的值"，绝不让一条不可序列化的证据把整条既有事件链
    打断，也绝不把它悄悄丢掉。
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"representation": "non-finite float", "text": repr(value)}
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_evidence(item) for item in value]
    return {"representation": type(value).__name__, "text": str(value)[:256]}


def _dispatch_rejection_class(reason: str) -> str:
    """Classify one dispatch refusal reason string (diagnosis only)."""
    text = str(reason or "").lower()
    for label, needles in _DISPATCH_REJECTION_RULES:
        if any(needle in text for needle in needles):
            return label
    return DISPATCH_REJECTION_CLASS_UNCLASSIFIED


def __getattr__(name: str) -> Any:
    """把**适配器私有**的符号按需转发给已登记的环境适配器模块。

    环境身体类（例如某个环境自己的可见窗口类）属于适配器，不再属于主体层。
    这里不写任何环境名，也不维护符号清单：只在已登记的适配器模块里按同名查找。
    找不到时抛 AttributeError（失败闭合），因此拼写错误不会被静默吞掉。
    """
    if name.startswith("__"):
        raise AttributeError(name)
    from xiaomeng.runtime.environment_registry import discover_environment_adapters

    discover_environment_adapters()
    for environment_id in discover_environment_adapters():
        module_name = f"xiaomeng.environments.{environment_id}.production_body"
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        candidate = getattr(module, name, None)
        if candidate is not None:
            return candidate
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}; adapter-owned symbols are "
        "re-exported lazily from registered environment adapters only")


__all__ = [
    "AfterFrameObservation",
    "EffectWaitDeclaration",
    "EventStore",
    "PolicyHook",
    "PredictionIdentity",
    "ProductionConfig",
    "ProductionRunResult",
    "ProductionRuntime",
    "ProductionWindow",
    "RecoveryHook",
    "default_policy",
    "run_production",
]
