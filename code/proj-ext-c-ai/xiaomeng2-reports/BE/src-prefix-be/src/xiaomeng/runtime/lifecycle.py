"""旧桌面兼容路径：桌面观察/动作/验证的历史运行时（**不是**主体生命周期权威）。

⚠️ 处置（T24，20260909）：本模块被**显式降级**为"旧桌面兼容路径"，
而不是被接入新的 `EnvironmentBody` 边界。裁决与影响面：

- 正式主体的**唯一**生命周期权威是 `ProductionRuntime` + `EnvironmentBody`
  （环境由适配器描述符声明，主体身份/状态/记忆/预测账本只有一条链）；
- 本路径**不参与**主体身份 / 主体状态 / 主体记忆 / 预测账本：它只服务
  桌面窗口教学这一历史用法，其环境标签（默认 `desktop`）来自调用方；
- 同一 `data_root` 上只要已经存在**生产主体**的检查点，本类就**拒绝启动**
  （`LegacyDesktopLifecycleConflict`），因此两个权威不可能同时写同一份主体状态。

裁决理由与完整影响面见 `docs/architecture/T24-统一主体生命周期权威-20260909.md`。
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from xiaomeng.core.action_gate import ActionGate, ActionSpec, AuthorizationVerdict, PermissionLevel, RiskLevel
from xiaomeng.desktop.adapter import DesktopEnvironmentAdapter
from xiaomeng.core.target_identity import (
    is_declared_target_identity,
    target_identity_differs,
)
from xiaomeng.desktop.contracts import DESKTOP_INPUT_CAPABILITIES
from xiaomeng.episodes.repository import EpisodeAssembler, EpisodeRepository, LearningEpisode
from xiaomeng.events.models import CanonicalEvent, Modality, OrganStatus
from xiaomeng.learning.adaptive_core import (
    AdaptiveCore,
    AdaptiveValidationError,
    AttributionLayer,
    AttributionStatus,
    HypothesisModel,
    HypothesisSet,
    HypothesisStatus,
    ObservationFrame,
    ObservationQuality,
    RepairStatus,
    SourceScope,
)
from xiaomeng.learning.transition_learner import VerifiedTransitionLearner
from xiaomeng.learning.novelty import NoveltyAssessor, NoveltySignal
from xiaomeng.modalities.vision.observation_encoding import (
    DEFAULT_ANALYSIS_SIDE,
    OBSERVATION_DIMENSIONS,
    encode_visual_observation,
    encode_visual_observation_with_survey,
)
from xiaomeng.modalities.vision.foveal import FovealInspector
from xiaomeng.modalities.vision.novelty_focus import AttentionDirective, AttentionRouter
from xiaomeng.runtime.dual_channel import DualChannelDispatcher
from xiaomeng.neural.budget import StorageMeter, evidence_value_fn
from xiaomeng.neural.drive import (
    DRIVE_MARKER,
    DriveSelector,
    action_digest_of,
)
from xiaomeng.neural.event_segments import EventSegmenter
from xiaomeng.neural.event_slicer import EventSlicer
from xiaomeng.neural.event_tokens import TokenJournal
from xiaomeng.neural.genesis import ensure_genesis
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.neural.hypothesis_binding import HypothesisBinding
from xiaomeng.neural.precision import PrecisionTracker
from xiaomeng.neural.schema_growth import SchemaGrowth
from xiaomeng.runtime.configuration import RuntimeConfig
from xiaomeng.runtime.evidence_runtime import EvidenceRuntime
from xiaomeng.runtime.multimodal_coordinator import MultiModalCoordinator
from xiaomeng.runtime.p1_audit import P1AuditBridge
from xiaomeng.runtime.subject_state import SubjectStateStore
from xiaomeng.runtime.subject_retention import (
    SubjectRetention,
    SubjectRetentionError,
    archive_failure,
    ensure_subject_retention,
    retention_failure_message,
)
from xiaomeng.runtime.organs import OrganKind, OrganRegistry
from xiaomeng.runtime.continuous_subject import ContinuousSubjectRuntime
from xiaomeng.runtime.core_defaults import generic_observation_hypotheses
from xiaomeng.runtime.subject_cognition import SubjectCognition
from xiaomeng.runtime.subject_ledger_boundary import SubjectLedgerBoundary
from xiaomeng.core.action_identity import DESKTOP_INPUT_ACTION_DOMAIN
from xiaomeng.learning.internal_language import InternalLanguageCore, LanguageObservation
from xiaomeng.memory.governance import (
    GovernedDecision,
    GovernanceClock,
    SelectionRequest,
    DecisionStatus,
    MemoryGovernanceError,
)


@dataclass(frozen=True)
class CycleResult:
    episode: LearningEpisode | None
    status: str
    reason: str
    novelty: "NoveltySignal | None" = None
    attention: "AttentionDirective | None" = None
    fixations: tuple = ()
    memory_decision: GovernedDecision | None = None


#: 本模块是"旧桌面兼容路径"，不是主体生命周期权威（T24 裁决）。
LEGACY_DESKTOP_COMPATIBILITY = True

#: 唯一的主体生命周期权威（诊断与测试用；不含任何环境名）。
SUBJECT_LIFECYCLE_AUTHORITY = "production-runtime"


class LegacyDesktopLifecycleConflict(RuntimeError):
    """旧桌面兼容路径拒绝与生产主体共享同一个数据根。"""


def production_subject_authority(data_root: Path) -> str | None:
    """若该数据根已属于生产主体，返回一段可诊断描述；否则返回 ``None``。

    判据是**结构性的**：生产主体把 ``metadata["production"]`` 写进主体检查点
    （`SubjectStateStore` 的 active/best 信封）。这里只读该元数据段，不重建
    核心、不写入任何文件，也不依赖任何环境名——因此它对未来任何环境同样成立。
    """
    for name in ("active.json", "best-verified.json"):
        path = Path(data_root) / "subject" / name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        metadata = payload.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        production = metadata.get("production")
        if isinstance(production, Mapping) and production.get("environment_id"):
            return (f"subject/{name} records a production subject "
                    f"(environment_id={production.get('environment_id')!r}, "
                    f"session_id={production.get('session_id')!r})")
    return None


class _CycleBlocked(RuntimeError):
    """Internal control flow for a cycle that must close without learning."""


# ---------------------------------------------------------------------------
# 修复链的共用组件（两个宿主共用一份实现，见"统一契约"铁律）
# ---------------------------------------------------------------------------
# 这篇组件是 `LifecycleCoordinator._close_learning_loop / _build_validation_groups`
# 的**唯一**实现，`ProductionRuntime` 通过同一个对象接上同一条链
# （`read_attribution → propose_repair → validate_repair →
# apply_validated_candidate`）。每个阶段都给出**稳定**结论码：谁在哪一步停下、
# 为什么停下，都能在既有事件流里直接读到；证据不足时只等待，绝不伪造。

#: 阶段（闭集）。
REPAIR_STAGE_ATTRIBUTION_NOT_RESOLVED = "ATTRIBUTION_NOT_RESOLVED"
REPAIR_STAGE_REPAIR_DECLINED = "REPAIR_DECLINED"
REPAIR_STAGE_PROPOSED = "PROPOSED"
REPAIR_STAGE_WAITING_EVIDENCE = "WAITING_FOR_EVIDENCE"
REPAIR_STAGE_QUARANTINED = "QUARANTINED"
REPAIR_STAGE_REJECTED = "REJECTED"
REPAIR_STAGE_VALIDATED = "VALIDATED"
REPAIR_STAGE_LEARNED = "LEARNED"
REPAIR_STAGE_FAILED_CLOSED = "FAILED_CLOSED"

#: 等待原因（闭集；五组证据各自有稳定原因）。
REPAIR_REASON_ATTRIBUTION_NOT_RESOLVED = "attribution-not-resolved-prediction"
REPAIR_REASON_PROPOSE_DECLINED = "propose-repair-declined"
REPAIR_REASON_PREDICTION_RECORD_MISSING = "prediction-record-missing"
REPAIR_REASON_HYPOTHESIS_SET_MISSING = "hypothesis-set-missing"
REPAIR_REASON_CHOSEN_HYPOTHESIS_MISSING = "chosen-hypothesis-not-in-set"
REPAIR_REASON_PATCH_NOT_SINGLE = "patch-not-single-action-dimension"
REPAIR_REASON_SUPPORT_UNAVAILABLE = "support-evidence-unavailable"
REPAIR_REASON_INSUFFICIENT_SAME_ACTION = "insufficient-same-action-evidence"
REPAIR_REASON_NO_ENVIRONMENT_HOLDOUT = "no-environment-holdout-evidence"
REPAIR_REASON_NO_OTHER_ACTION = "no-other-action-evidence"

#: 五组证据的固定顺序（原因码取**第一个**不足的组，保证稳定可断言）。
REPAIR_GROUP_ORDER = (
    "support", "counterexamples", "temporal_holdout", "environment_holdout",
    "hard_negatives")


@dataclass(frozen=True)
class RepairLearningOutcome:
    """One explicit conclusion of the shared repair chain."""

    stage: str
    reason_code: str | None
    detail: str
    note: str
    repair_id: str | None = None
    hypothesis_id: str | None = None
    missing_groups: tuple[str, ...] = ()
    group_counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationGroupsResult:
    """五组证据的构建结果：要么齐备（``groups``），要么给出稳定等待原因。"""

    groups: "dict[str, list[dict[str, object]]] | None"
    reason_code: str | None
    detail: str
    missing_groups: tuple[str, ...]
    counts: Mapping[str, int]

    @property
    def complete(self) -> bool:
        return self.groups is not None


class RepairLearningChain:
    """`read_attribution → propose_repair → validate_repair → apply` 的唯一实现。

    宿主契约（两个宿主都必须提供同一套事实，不允许任何一方自己造一条等价链）：

    - ``core``：共享的 ``AdaptiveCore``（归因、提议、判定、落成都在它里面）；
    - ``evidence_pool``：**宿主自己的真实耐久证据池**（取值为
      ``{"stream_id","time_index","environment_id","target_id","evidence_ref",
      "action","before_values","after_values",...}`` 记录序列）；
    - ``emit(kind, payload)``：把阶段结论写进**宿主自己的既有事件流**；
    - ``pool_scope``（可选）：证据作用域过滤（例如生产侧的 ``environment_id``）。
      动作序号只在**同一环境声明**下可比，因此跨环境的记录不得进入同一动作池
      ——这是收窄，不是放宽；
    - ``on_learned``（可选）：候选落成后的宿主侧钩子（例如旧桌面路径的拓扑镜像），
      返回一段附注；钩子失败不得撤销已发生的落成。

    五组证据的全部硬要求（与旧实现逐条相同）：support = 当前这条真实转移；
    counterexamples / temporal_holdout = 同一动作池里的更晚/更早转移；
    environment_holdout = **不同目标**上的同动作转移（目标身份必须是身体声明的
    身份；未声明目标的条目——含旧数据根里的传输常量——显式排除，绝不冒充第二个
    目标）；hard_negatives = **其它动作**的转移。任何一组不足都返回稳定原因并等待。
    """

    def __init__(
        self,
        *,
        core: AdaptiveCore,
        evidence_pool: Callable[[], Iterable[Mapping[str, object]]],
        emit: Callable[[str, Mapping[str, object]], None],
        pool_scope: Mapping[str, object] | None = None,
        on_learned: "Callable[[object, object, object, str], str] | None" = None,
    ) -> None:
        if not isinstance(core, AdaptiveCore):
            raise TypeError("core must be an AdaptiveCore")
        if not callable(evidence_pool):
            raise TypeError("evidence_pool must be a callable returning the pool")
        if not callable(emit):
            raise TypeError("emit must be callable")
        self.core = core
        self._evidence_pool = evidence_pool
        self._emit = emit
        self._pool_scope = None if pool_scope is None else dict(pool_scope)
        self._on_learned = on_learned

    # -- 事件 ---------------------------------------------------------------
    def _record(self, kind: str, payload: Mapping[str, object]) -> None:
        """写一条阶段结论；事件写失败不得改变判定（如实补记失败原因）。"""
        try:
            self._emit(kind, {**dict(payload), "kind": kind})
        except Exception as exc:  # noqa: BLE001 - 审计写入失败绝不影响主体
            try:
                self._emit("repair_audit_write_failed", {
                    "kind": "repair_audit_write_failed", "failed_kind": kind,
                    "error": f"{type(exc).__name__}: {exc}"})
            except Exception:  # noqa: BLE001
                pass

    # -- 证据池 -------------------------------------------------------------
    @staticmethod
    def _validation_detail(validated: object) -> str:
        """The honest detail of a validation verdict.

        ``AdaptiveCore.validate_repair`` returns the proposal itself carrying a
        status; it has no free-text reason field.  One is therefore never
        invented: the recorded facts are the status and the cells the candidate
        targeted.  (Reading a non-existent ``.reason`` here used to raise
        AttributeError, which the production host reported as a generic
        ``chain-exception`` and thereby hid the real verdict.)
        """
        status = getattr(getattr(validated, "status", None), "value", None)
        cells = tuple(getattr(validated, "reason_error_cells", ()) or ())
        # 核心现在把"是哪一道判据否掉的"写在提案自己的参数字段里（可观测性）：
        # 念它既有的事实，绝不替它编一个理由。
        reason = getattr(validated, "validation_reason", None)
        if reason is None:
            params = getattr(validated, "parameters", None)
            if isinstance(params, Mapping):
                reason = params.get("validation_reason")
        return (f"validation status {status or 'UNKNOWN'}; "
                f"reason {reason or 'unspecified'}; "
                f"candidate target cells {list(cells)}")

    def _scoped_pool(self) -> list[dict[str, object]]:
        entries = [dict(entry) for entry in self._evidence_pool()]
        if self._pool_scope:
            entries = [
                entry for entry in entries
                if all(entry.get(key) == value
                       for key, value in self._pool_scope.items())]
        return entries

    @staticmethod
    def _environment_holdout_detail(
        *, target_id: str, undeclared: "list[Mapping[str, object]]",
    ) -> str:
        """Why the cross-target group is empty (stable, run-readable reason).

        Two cases, both honest: the current transition itself carries no
        declared target identity, or same-action pool entries carry none (a
        legacy transport constant is not a target and is never counted as one).
        """
        if not is_declared_target_identity(target_id):
            return (
                "the current transition carries no declared target identity "
                f"({target_id!r}); cross-target evidence cannot be established "
                "from an undeclared target")
        if undeclared:
            return (
                f"{len(undeclared)} same-action evidence entry/entries carry no "
                "declared target identity (a legacy transport label is not a "
                "target) and are excluded from the environment holdout group")
        return "no same-action evidence on a different declared target yet"

    # -- 五组证据 -----------------------------------------------------------
    @staticmethod
    def _entry_action_key(
        entry: Mapping[str, object], action_index: int,
    ) -> str | None:
        """条目参与分组用的动作身份键：优先**声明的参数身份**。

        证据池条目同时带着 `action`（动作类型序号）与 `action_id`/`action_key`
        （参数级身份）。按哪个分组必须与**补丁的身份**一致：补丁打在核心预测记录
        的动作键上，而该键在使用身份键的运行里就是 `action_key`。两者不一致会造出
        "补丁按类型打、却要求别的参数值一点都不许变"的矛盾门（见
        `docs/architecture/文字通道学习路径前置条件审计-20260917.md` 第 2 节）。
        未使用身份键的运行返回 None，调用方按序号分组（旧路径逐位不变）。
        """
        key = entry.get("action_key")
        if isinstance(key, str) and key.startswith("p:") and len(key) == 66:
            return key
        return None

    def build_validation_groups(
        self,
        *,
        proposal: object,
        prediction_id: str,
        action_index: int,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame,
        episode: LearningEpisode,
        target_id: str,
        action_key: str | None = None,
    ) -> ValidationGroupsResult:
        """Build the five real evidence groups a repair must survive.

        support: the current real transition.  counterexamples and
        temporal_holdout: newer/older real pool transitions with the same
        action.  environment_holdout: real transitions observed on a DIFFERENT
        target (window); if she has only ever seen one target, there is no
        cross-context evidence and the proposal waits — that is patience, not
        failure.  hard_negatives: real transitions of other actions the patch
        must leave untouched.


        **分组的身份必须与补丁的作用域一致**：补丁是按**核心动作序号**（动作类型）
        打的（``patch = {序号: {维度: 值}}`` → ``action_effect[序号]``），因此
        "其它动作必须完全不变"这条 ``hard_negatives`` 的语义**本来就是相对序号**的
        ——按序号分组是自洽的。要按参数级身份分组，前提是**补丁也按参数身份打**
        （目前不是：`action_effect` 以序号为键，一条修正对所有参数值同时生效）。
        因此这里不提前改成按身份分组；完整的层次见
        `docs/architecture/文字通道学习路径前置条件审计-20260917.md` 第 2 节。

        Every insufficiency is named (see the ``REPAIR_REASON_*`` closure) so a
        caller can never mistake "waiting for real evidence" for a verdict.
        """
        counts = {name: 0 for name in REPAIR_GROUP_ORDER}
        # 本次这一条转移用的身份键（池里的条目要么全带、要么全不带：建键方式由
        # run 的声明一次决定）。调用方没给 ⇒ 按序号分组（旧路径逐位不变）。
        this_key = (action_key if isinstance(action_key, str)
                    and action_key.startswith("p:") and len(action_key) == 66
                    else None)

        def missing(*, reason_code: str, detail: str,
                    missing_groups: Iterable[str]) -> ValidationGroupsResult:
            return ValidationGroupsResult(
                groups=None, reason_code=reason_code, detail=detail,
                missing_groups=tuple(missing_groups), counts=dict(counts))

        record = self.core.read_prediction(prediction_id)
        if record is None:
            return missing(
                reason_code=REPAIR_REASON_PREDICTION_RECORD_MISSING,
                detail=f"no prediction record for {prediction_id!r}",
                missing_groups=())
        hypotheses = self.core.read_hypotheses()
        if hypotheses is None:
            return missing(
                reason_code=REPAIR_REASON_HYPOTHESIS_SET_MISSING,
                detail="no hypothesis set is installed",
                missing_groups=())
        parent = hypotheses.member(getattr(record, "chosen_hypothesis_id", None) or "")
        if parent is None:
            return missing(
                reason_code=REPAIR_REASON_CHOSEN_HYPOTHESIS_MISSING,
                detail=("the chosen hypothesis of the prediction is not in the "
                        "current set"),
                missing_groups=())
        patch = getattr(proposal, "patch", None) or {}
        if len(patch) != 1:
            return missing(
                reason_code=REPAIR_REASON_PATCH_NOT_SINGLE,
                detail="the proposal must patch exactly one action relation",
                missing_groups=())
        (action_key, dims), = patch.items()
        if len(dims) != 1:
            return missing(
                reason_code=REPAIR_REASON_PATCH_NOT_SINGLE,
                detail="the proposal must patch exactly one dimension",
                missing_groups=())
        (patched_dim, new_effect), = dims.items()
        delta = float(new_effect) - float(parent.action_effect[action_key][patched_dim])

        support_values = getattr(before_observation, "values", None) or {}
        after_values = getattr(after_observation, "values", None) or {}
        if not support_values or not after_values:
            return missing(
                reason_code=REPAIR_REASON_SUPPORT_UNAVAILABLE,
                detail=("the current transition has no complete observation "
                        "values; support evidence cannot be built"),
                missing_groups=("support",))
        counts["support"] = 1

        def make_record(
            *,
            stream_id: str,
            time_index: int,
            environment_id: str,
            evidence_ref: str,
            action: int,
            before_values: Mapping[str, float],
            after_values: Mapping[str, float],
        ) -> dict[str, object]:
            old_prediction = dict(parent.predict(before_values, action))
            new_prediction = dict(old_prediction)
            if str(action) == action_key:
                new_prediction[patched_dim] = float(new_prediction[patched_dim]) + delta
            return {
                "stream_id": stream_id,
                "time_index": time_index,
                "environment_id": environment_id,
                "evidence_ref": evidence_ref,
                "action": action,
                "old_prediction": old_prediction,
                "new_prediction": new_prediction,
                "observed": dict(after_values),
            }

        support = [
            make_record(
                stream_id=before_observation.stream_id,
                time_index=before_observation.time_index,
                environment_id=before_observation.environment_id,
                evidence_ref=f"episode:{episode.episode_id}",
                # 记录的"动作"必须与**补丁/预测**用的动作键一致：本次运行用声明的
                # 参数身份时就是身份键，否则是动作类型序号（旧路径逐位不变）。
                action=this_key if this_key is not None else action_index,
                before_values=support_values,
                after_values=after_values,
            )
        ]
        support_key = (before_observation.stream_id, before_observation.time_index,
                       before_observation.environment_id)
        pool = self._scoped_pool()
        identity_grouping = any(
            self._entry_action_key(entry, action_index) is not None
            for entry in pool)

        def _same(entry: Mapping[str, object]) -> bool:
            key = self._entry_action_key(entry, action_index)
            if identity_grouping:
                return key == this_key
            return entry.get("action") == action_index

        def _other(entry: Mapping[str, object]) -> bool:
            key = self._entry_action_key(entry, action_index)
            if identity_grouping:
                return key is not None and key != this_key
            return (entry.get("action") is not None
                    and entry.get("action") != action_index)

        same_action = [
            entry for entry in pool
            if _same(entry)
            and str(entry.get("evidence_ref") or "")
            and (entry.get("stream_id"), entry.get("time_index"),
                 entry.get("environment_id")) != support_key
            and isinstance(entry.get("before_values"), Mapping)
            and isinstance(entry.get("after_values"), Mapping)
        ]
        other_action = [
            entry for entry in pool
            if _other(entry)
            and str(entry.get("evidence_ref") or "")
            and (entry.get("stream_id"), entry.get("time_index"),
                 entry.get("environment_id")) != support_key
            and isinstance(entry.get("before_values"), Mapping)
            and isinstance(entry.get("after_values"), Mapping)
        ]

        def from_pool(entry: Mapping[str, object]) -> dict[str, object]:
            key = self._entry_action_key(entry, action_index)
            return make_record(
                stream_id=str(entry["stream_id"]),
                time_index=int(entry["time_index"]),
                environment_id=str(entry["environment_id"]),
                evidence_ref=str(entry["evidence_ref"]),
                action=(key if key is not None else int(entry["action"])),
                before_values=entry["before_values"],
                after_values=entry["after_values"],
            )

        ordered = sorted(same_action, key=lambda entry: entry["time_index"])
        midpoint = max(1, len(ordered) // 2)
        temporal_entries = ordered[:midpoint]
        counter_entries = ordered[midpoint:] or ordered[:midpoint]
        # environment_holdout 只在**两个已声明的目标**之间成立。旧数据根里写入的
        # 传输常量（例如 "continuous-observer"）是"未声明目标"，不是"另一个目标"
        # ——把它算进来的话，同一个常量会被当成跨目标证据凭空造出来。未声明条目
        # 因此显式排除，并把原因写进等待结论（稳定、可断言）。
        env_entries = [entry for entry in same_action
                       if target_identity_differs(
                           entry.get("target_id"), target_id)]
        undeclared_entries = [
            entry for entry in same_action
            if not is_declared_target_identity(entry.get("target_id"))]
        counts["counterexamples"] = len(counter_entries[:3])
        counts["temporal_holdout"] = len(temporal_entries[:3])
        counts["environment_holdout"] = len(env_entries[:3])
        counts["hard_negatives"] = len(other_action[:3])

        insufficient = []
        if len(ordered) < 2:
            insufficient.extend(["counterexamples", "temporal_holdout"])
        if not env_entries:
            insufficient.append("environment_holdout")
        if not other_action:
            insufficient.append("hard_negatives")
        if insufficient:
            order = {name: index for index, name in enumerate(REPAIR_GROUP_ORDER)}
            first = sorted(insufficient, key=lambda name: order[name])[0]
            reason_by_group = {
                "counterexamples": REPAIR_REASON_INSUFFICIENT_SAME_ACTION,
                "temporal_holdout": REPAIR_REASON_INSUFFICIENT_SAME_ACTION,
                "environment_holdout": REPAIR_REASON_NO_ENVIRONMENT_HOLDOUT,
                "hard_negatives": REPAIR_REASON_NO_OTHER_ACTION,
            }
            detail = "insufficient real evidence groups: " + ", ".join(insufficient)
            if not env_entries:
                detail += " (" + self._environment_holdout_detail(
                    target_id=target_id, undeclared=undeclared_entries) + ")"
            return ValidationGroupsResult(
                groups=None, reason_code=reason_by_group[first],
                detail=detail, missing_groups=tuple(insufficient),
                counts=dict(counts))

        return ValidationGroupsResult(
            groups={
                "support": support,
                "counterexamples": [from_pool(entry)
                                    for entry in counter_entries[:3]],
                "temporal_holdout": [from_pool(entry)
                                     for entry in temporal_entries[:3]],
                "environment_holdout": [from_pool(entry)
                                        for entry in env_entries[:3]],
                "hard_negatives": [from_pool(entry)
                                   for entry in other_action[:3]],
            },
            reason_code=None,
            detail="all five real evidence groups are present",
            missing_groups=(), counts=dict(counts))

    # -- 主链 ---------------------------------------------------------------
    def close(
        self,
        *,
        episode: LearningEpisode,
        action_index: int,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame,
        prediction_id: str,
        target_id: str,
        action_key: str | None = None,
    ) -> RepairLearningOutcome:
        """Attempt repair -> validation -> candidate growth for one cycle.

        Every stage can decline with a stable, recorded reason; nothing is
        forced and nothing synthetic is fabricated.  A proposal that lacks real
        evidence simply stays PROPOSED inside the core until enough real
        experience accumulates.
        """
        base = {
            "episode_id": getattr(episode, "episode_id", None),
            "prediction_id": prediction_id,
            "action_index": action_index,
            "target_id": str(target_id),
            "verification_status": getattr(episode, "verification_status", None),
        }
        attribution = self.core.read_attribution(prediction_id)
        if (
            attribution.status is not AttributionStatus.RESOLVED
            or attribution.selected_layer is not AttributionLayer.PREDICTION
        ):
            self._record("repair_attribution_not_resolved", {
                **base,
                "stage": REPAIR_STAGE_ATTRIBUTION_NOT_RESOLVED,
                "reason_code": REPAIR_REASON_ATTRIBUTION_NOT_RESOLVED,
                "detail": f"attribution status={attribution.status.value!r} "
                          f"selected_layer="
                          f"{None if attribution.selected_layer is None else attribution.selected_layer.value}",
            })
            return RepairLearningOutcome(
                stage=REPAIR_STAGE_ATTRIBUTION_NOT_RESOLVED,
                reason_code=REPAIR_REASON_ATTRIBUTION_NOT_RESOLVED,
                detail="attribution not RESOLVED on PREDICTION layer",
                note="attribution not RESOLVED on PREDICTION layer")
        try:
            proposal = self.core.propose_repair(prediction_id, attribution)
        except AdaptiveValidationError as exc:
            self._record("repair_declined", {
                **base,
                "stage": REPAIR_STAGE_REPAIR_DECLINED,
                "reason_code": REPAIR_REASON_PROPOSE_DECLINED,
                "detail": str(exc),
            })
            return RepairLearningOutcome(
                stage=REPAIR_STAGE_REPAIR_DECLINED,
                reason_code=REPAIR_REASON_PROPOSE_DECLINED,
                detail=str(exc), note=f"repair declined ({exc})")
        result = self.build_validation_groups(
            proposal=proposal, prediction_id=prediction_id,
            action_index=action_index, before_observation=before_observation,
            after_observation=after_observation, episode=episode,
            target_id=target_id, action_key=action_key)
        if not result.complete:
            self._record("repair_proposed_waiting_evidence", {
                **base,
                "stage": REPAIR_STAGE_WAITING_EVIDENCE,
                "reason_code": result.reason_code,
                "detail": result.detail,
                "repair_id": proposal.repair_id,
                "missing_groups": list(result.missing_groups),
                "group_counts": dict(result.counts),
            })
            return RepairLearningOutcome(
                stage=REPAIR_STAGE_WAITING_EVIDENCE,
                reason_code=result.reason_code, detail=result.detail,
                note="proposal PROPOSED; waiting for more real evidence",
                repair_id=proposal.repair_id,
                missing_groups=result.missing_groups,
                group_counts=dict(result.counts))
        self._record("repair_proposed", {
            **base,
            "stage": REPAIR_STAGE_PROPOSED,
            "reason_code": None,
            "detail": result.detail,
            "repair_id": proposal.repair_id,
            "group_counts": dict(result.counts),
        })
        validated = self.core.validate_repair(proposal.repair_id, **result.groups)
        if validated.status is RepairStatus.QUARANTINED:
            detail = self._validation_detail(validated)
            self._record("repair_quarantined", {
                **base,
                "stage": REPAIR_STAGE_QUARANTINED,
                "reason_code": "hard-negative-violated",
                "detail": detail,
                "repair_id": proposal.repair_id,
                "group_counts": dict(result.counts),
            })
            return RepairLearningOutcome(
                stage=REPAIR_STAGE_QUARANTINED,
                reason_code="hard-negative-violated",
                detail=detail,
                note=f"repair {proposal.repair_id} QUARANTINED (hard negative violated)",
                repair_id=proposal.repair_id,
                group_counts=dict(result.counts))
        if validated.status is not RepairStatus.VALIDATED:
            detail = self._validation_detail(validated)
            self._record("repair_rejected", {
                **base,
                "stage": REPAIR_STAGE_REJECTED,
                "reason_code": f"gate-{validated.status.value.lower()}",
                "detail": detail,
                "repair_id": proposal.repair_id,
                "group_counts": dict(result.counts),
            })
            return RepairLearningOutcome(
                stage=REPAIR_STAGE_REJECTED,
                reason_code=f"gate-{validated.status.value.lower()}",
                detail=detail,
                note=f"repair {validated.status.value.lower()}",
                repair_id=proposal.repair_id,
                group_counts=dict(result.counts))
        self._record("repair_validated", {
            **base,
            "stage": REPAIR_STAGE_VALIDATED,
            "reason_code": None,
            "detail": "the repair survived all five real evidence groups",
            "repair_id": proposal.repair_id,
            "group_counts": dict(result.counts),
        })
        model = self.core.apply_validated_candidate(proposal.repair_id)
        node_note = ""
        if self._on_learned is not None:
            node_note = str(self._on_learned(
                model, proposal, episode, prediction_id) or "")
        self._record("candidate_grown", {
            **base,
            "stage": REPAIR_STAGE_LEARNED,
            "reason_code": None,
            "detail": node_note or "validated candidate promoted",
            "repair_id": proposal.repair_id,
            "hypothesis_id": model.hypothesis_id,
            "parent_hypothesis_id": proposal.parent_hypothesis_id,
            "group_counts": dict(result.counts),
        })
        return RepairLearningOutcome(
            stage=REPAIR_STAGE_LEARNED, reason_code=None,
            detail=node_note or "validated candidate promoted",
            note=(f"LEARNED: candidate {model.hypothesis_id} grown from "
                  f"{proposal.repair_id}{node_note}"),
            repair_id=proposal.repair_id, hypothesis_id=model.hypothesis_id,
            group_counts=dict(result.counts))


class LifecycleCoordinator:
    """旧桌面兼容路径（桌面观察/动作/验证），**不是**主体生命周期权威。

    T24 裁决：正式主体的生命周期权威只有 `ProductionRuntime` + `EnvironmentBody`。
    本类保留为桌面窗口教学的历史用法，并在检测到生产主体已占用同一数据根时
    拒绝启动（`LegacyDesktopLifecycleConflict`），以免出现第二个主体权威。
    """

    #: 显式标记：这是旧桌面兼容路径（T24）。
    LEGACY_DESKTOP_COMPATIBILITY = True
    SUBJECT_LIFECYCLE_AUTHORITY = SUBJECT_LIFECYCLE_AUTHORITY

    def __init__(self, config: RuntimeConfig, desktop: DesktopEnvironmentAdapter, action_gate: ActionGate | None = None, evidence: EvidenceRuntime | None = None, multimodal: MultiModalCoordinator | None = None, organ_registry: OrganRegistry | None = None, *, environment_id: str | None = None, effect_wait_seconds: float = 1.5, effect_poll_seconds: float = 0.02, effect_changed_fraction: float = 0.001) -> None:
        if effect_wait_seconds < 0 or effect_poll_seconds <= 0:
            raise ValueError("effect wait/poll settings must be non-negative/positive")
        if not 0.0 < effect_changed_fraction < 1.0:
            raise ValueError("effect changed fraction must be within (0, 1)")
        # 唯一的生命周期权威判定发生在**任何写入之前**：生产主体已经占用该
        # 数据根时直接拒绝启动（连目录布局都不创建），绝不产生第二个主体状态。
        authority = production_subject_authority(config.data_root)
        if authority is not None:
            raise LegacyDesktopLifecycleConflict(
                "the legacy desktop lifecycle is not the subject lifecycle authority "
                f"and refuses to start on a production data root: {authority}. "
                "Use ProductionRuntime for the subject, or a separate data root if the "
                "legacy desktop path is really needed.")
        config.create_layout()
        self._config = config
        self._desktop = desktop
        # Environment identity is a *label for the observable body target*, not
        # the subject's identity: moving to another window keeps one subject
        # (``SubjectLedgerBoundary`` owns subject identity) and only relabels
        # the environment.  Callers that bind a real target pass the derived
        # identity; the historical "desktop" label stays the default so
        # existing data roots and callers keep working.  An explicit identity
        # that contradicts the already-opened evidence runtime is refused
        # instead of silently splitting one subject across two accounts.
        if environment_id is not None:
            self._environment_id = str(environment_id).strip()
            if not self._environment_id:
                raise ValueError("environment_id cannot be empty")
            if (evidence is not None
                    and evidence.environment_id != self._environment_id):
                raise ValueError(
                    "explicit environment_id does not match the evidence runtime")
        elif evidence is not None:
            self._environment_id = evidence.environment_id
        else:
            self._environment_id = "desktop"
        self._effect_wait_ns = int(effect_wait_seconds * 1_000_000_000)
        self._effect_poll_seconds = float(effect_poll_seconds)
        self._effect_changed_fraction = float(effect_changed_fraction)
        self._organs = organ_registry or OrganRegistry(
            session_id=config.data_root.name,
            environment_id=self._environment_id,
            generation=config.generation,
        )
        if (
            self._organs.session_id != config.data_root.name
            or self._organs.generation != config.generation
        ):
            raise ValueError("organ registry identity does not match runtime configuration")
        if "desktop_input" not in {item.organ_id for item in self._organs.snapshot()}:
            self._organs.register(
                "desktop_input",
                kind=OrganKind.DESKTOP_INPUT,
                modality=Modality.ACTION,
                permission_scope="desktop",
                capabilities=("observe_screen", "move", "click", "key", "write"),
                status=desktop.health,
                provider=desktop,
            )
            if config.desktop.enabled:
                self._organs.grant("desktop_input", "desktop")
        self._ensure_standard_organs(config)
        self._action_gate = action_gate or ActionGate()
        # Remember whether the caller supplied an explicitly opened evidence
        # runtime.  This controls only the genesis audit event ordering; the
        # immutable topology snapshot is always created and persisted.
        self._evidence_was_opened = evidence is not None
        self._evidence = evidence or EvidenceRuntime.create(
            config, environment_id=self._environment_id,
            session_id=config.data_root.name)
        self._subject_boundary = SubjectLedgerBoundary(config.data_root)
        self._events = self._evidence.event_store
        self._last_mono = (
            self._events.events[-1].monotonic_ns if self._events.events else 0
        )
        self._p1_audit = P1AuditBridge(self._evidence.ledger)
        # 修复链共用组件（懒建）：宿主侧的 core/证据池/事件流在第一次需要时才绑定，
        # 因此恢复路径与"从未走到学习闭环"的运行都不受影响。
        self._repair_chain: RepairLearningChain | None = None
        if self._evidence.recovered_prediction_ids:
            for prediction_id in self._evidence.recovered_prediction_ids:
                self._events.append(self._event(
                    Modality.SYSTEM, "desktop_recovery",
                    {"status": "RECOVERED_INCONCLUSIVE",
                     "prediction_id": prediction_id,
                     "hook": "PredictionLifecycleLedger.load_checkpoint"},
                    permission_scope="desktop"))
                recovered_entry = next(
                    (item for item in self._evidence.ledger.get_history()
                     if item.prediction_id == prediction_id), None)
                self._subject_boundary.record(
                    event="recovered", environment_id=self._environment_id,
                    session_id=self._config.data_root.name,
                    generation_id=self._config.generation,
                    ledger_id=self._evidence.ledger.ledger_id,
                    prediction_id=prediction_id,
                    trace_id=None if recovered_entry is None else recovered_entry.trace_id,
                    lifecycle_state="INCONCLUSIVE",
                    refs={"hook": "PredictionLifecycleLedger.load_checkpoint"},
                )
        self._multimodal = multimodal
        self._episodes = EpisodeRepository(config.episode_root)
        self._assembler = EpisodeAssembler()
        self._learner = VerifiedTransitionLearner()
        self._learner.ingest_all(self._episodes.load_all())
        # The transition evidence pool, precision table and novelty baseline
        # are owned by SubjectCognition (created after the core and identity
        # exist); see the shared-cognition block below.
        self._subject_store = SubjectStateStore(
            config.subject_active_path, config.subject_best_path)
        self._checkpoint_lock = RLock()
        restored = self._subject_store.load()
        self._subject_generation = max(config.subject_generation, restored.generation)
        self._restored_metadata: dict[str, object] = dict(restored.metadata)
        self._core = restored.core or AdaptiveCore(core_id="xiaomeng-subject")
        # 保留策略接线（T17）：与生产入口同一条规则——有界内存工作集 + 数据根下的
        # 耐久归档。归档路径跟随本次运行的数据根；归档不可用时拒绝启动（失败闭合），
        # 绝不静默退化成"无归档运行"。
        self._retention: SubjectRetention = ensure_subject_retention(
            self._core, config.data_root)
        # 归档失败事件的 id（仅在失败路径上写入；用于把可审计事件与抛出的错误连起来）。
        self._retention_event_id: str | None = None
        # Language is part of the same subject checkpoint and event clock.  It
        # grows from real text events and multimodal context; no external
        # language model or parallel memory is created here.
        language_state = restored.metadata.get("internal_language")
        try:
            self._language = (InternalLanguageCore.from_dict(language_state)
                              if isinstance(language_state, Mapping)
                              else InternalLanguageCore())
        except (TypeError, ValueError, KeyError):
            self._language = InternalLanguageCore()
            self._events.append(self._event(
                Modality.SYSTEM, "internal_language",
                {"kind": "state_unavailable", "action": "cold_start"},
                permission_scope="desktop"))
        if self._core.read_hypotheses() is None:
            self._core.install_hypothesis_set(self._generic_hypotheses())
        self._dispatcher = DualChannelDispatcher(self._organs)
        self._attention = AttentionRouter()
        self._fovea = FovealInspector()
        self._continuous_runtime: ContinuousSubjectRuntime | None = None
        self._pending_audio_events: list[CanonicalEvent] = []
        self._continuous_audio_observer: Callable[[int], Iterable[CanonicalEvent]] | None = None
        self._pending_text_events: list[CanonicalEvent] = []
        # Shared cognition owns the precision table, novelty baseline, evidence
        # pool, event segmenter, schema growth, hypothesis/topology binding and
        # the drive state graph.  There is exactly one SubjectCognition per data
        # root: the production live host constructs the same object over the
        # same root instead of instantiating a parallel LifecycleCoordinator, so
        # the subject state can never be double-written.
        self._cognition = SubjectCognition(
            core=self._core,
            config=self._config,
            organ_registry=self._organs,
            metadata=restored.metadata,
            emit=self._cognition_emit,
            governed_memory_decision=self.governed_memory_decision,
            subject_generation=lambda: self._subject_generation,
        )
        # M-G1 one-way topology binding: the adaptive core stays the single
        # hypothesis authority; hypothesis-set changes are mirrored onto DN
        # nodes.  The live topology (with grown hypothesis nodes) persists
        # beside the immutable genesis snapshot.
        self._init_binding()
        # M-G3/M-G4: the segmenter and schema growth restore after the binding
        # exists (growth needs the live binding and the precision table).  Both
        # are observation-path enhancements: a wiring fault degrades that
        # component and never blocks the frame flow.
        self._cognition.restore_schema()

    @property
    def learner(self) -> VerifiedTransitionLearner:
        return self._learner

    @property
    def environment_id(self) -> str:
        """The derived identity of the environment currently being lived in.

        This labels *where* the body is bound; it never identifies the
        subject.  The subject keeps one identity and one lineage across every
        environment (``SubjectLedgerBoundary`` owns it).
        """
        return self._environment_id

    def rebind_environment(self, environment_id: str) -> str:
        """Move the same subject into another environment account.

        The environment identity is part of the durable evidence path, so a
        real target switch must open the account of the new environment
        instead of continuing to file the new environment's facts under the
        old label.  Subject identity is untouched: the same
        ``SubjectLedgerBoundary`` (subject id and lineage) joins both
        environment accounts, and the caller must already have rebound the
        physical body, so this only relabels where facts are filed.

        Returns the previous environment id so the caller can audit the move.
        """
        target = str(environment_id).strip()
        if not target:
            raise ValueError("environment_id cannot be empty")
        previous = self._environment_id
        if target == previous:
            return previous
        runtime = self._continuous_runtime
        if runtime is not None and runtime.status.value == "RUNNING":
            raise RuntimeError(
                "cannot rebind the environment while the subject loop is running")
        evidence = EvidenceRuntime.open(
            self._config, environment_id=target,
            session_id=self._config.data_root.name,
            # A live switch never claims the legacy label's account: that
            # account belongs to the environment the label described, and it
            # may still hold its own lock files.
            legacy_environment_id=None)
        if evidence.environment_id != target:
            evidence.close()
            raise RuntimeError("evidence account did not open for the bound environment")
        if evidence.ledger.environment_id != target:
            # The account's ledger can carry an earlier environment identity
            # (an account opened under the legacy "desktop" label keeps that
            # immutable identity).  The ledger is the authority for its own
            # recorded facts; the environment being lived in now is ``target``,
            # and the boundary joins both to the same subject.  Record the
            # difference so an audit can see it instead of inferring it.
            self._events.append(self._event(
                Modality.SYSTEM, "environment_binding",
                {"kind": "ledger_environment_differs",
                 "environment_id": target,
                 "ledger_environment_id": evidence.ledger.environment_id,
                 "ledger_id": evidence.ledger.ledger_id},
                permission_scope="desktop-local"))
        self._evidence = evidence
        self._events = evidence.event_store
        self._p1_audit = P1AuditBridge(evidence.ledger)
        self._last_mono = (
            self._events.events[-1].monotonic_ns if self._events.events else 0)
        self._environment_id = target
        self._subject_boundary.record(
            event="environment_rebound", environment_id=target,
            session_id=self._config.data_root.name,
            generation_id=self._config.generation,
            ledger_id=evidence.ledger.ledger_id,
            prediction_id=f"environment-switch:{previous}->{target}",
            trace_id=None,
            lifecycle_state="ENVIRONMENT_REBOUND",
            ledger_sequence=int(evidence.ledger.ledger_state.ledger_sequence),
            refs={"previous_environment_id": previous,
                  "ledger_id": evidence.ledger.ledger_id,
                  "ledger_environment_id": evidence.ledger.environment_id},
        )
        return previous

    @property
    def core(self) -> AdaptiveCore:
        """Return the live subject core for inspection by the control plane."""
        return self._core

    # -- shared cognition views (single owner: SubjectCognition) -------------
    @property
    def cognition(self) -> SubjectCognition:
        """The one shared cognition object this host reuses."""
        return self._cognition

    @property
    def _precision(self) -> PrecisionTracker:
        return self._cognition.precision

    @property
    def _novelty(self) -> NoveltyAssessor:
        return self._cognition.novelty

    @property
    def _segmenter(self):
        return self._cognition.segmenter

    @property
    def _growth(self):
        return self._cognition.growth

    @property
    def _evidence_pool(self) -> list[dict[str, object]]:
        return self._cognition.evidence_pool

    @property
    def _binding(self) -> HypothesisBinding | None:
        return self._cognition.binding

    @property
    def _binding_graph(self) -> DigitalNeuronGraph | None:
        return self._cognition.binding_graph

    @property
    def _drive(self) -> DriveSelector | None:
        return self._cognition.drive

    @property
    def _drive_graph(self) -> DigitalNeuronGraph | None:
        return self._cognition.drive_graph

    def _cognition_emit(self, source: str, payload: Mapping[str, Any],
                        permission_scope: str = "desktop") -> None:
        """Event sink handed to SubjectCognition for degradation diagnostics."""
        self._events.append(self._event(
            Modality.SYSTEM, source, dict(payload),
            permission_scope=permission_scope))

    @property
    def language(self) -> InternalLanguageCore:
        """The subject-owned language representation and growth state."""
        return self._language

    def ingest_language_event(
        self,
        event: CanonicalEvent | Mapping[str, Any],
        *,
        context_refs: tuple[str, ...] = (),
    ) -> LanguageObservation | None:
        """Consume one real text event on the unified subject timeline.

        Callers should pass the canonical event emitted by the text organ.
        Context references can point to the aligned visual/audio/action event
        ids, which grounds symbols without assigning meaning by fiat.
        """
        observation = self._language.observe(event, context_refs=context_refs)
        if observation is not None:
            self._events.append(self._event(
                Modality.TEXT, "internal_language",
                {"event_id": observation.event_id,
                 "modality": observation.modality,
                 "text_length": len(observation.text),
                 "symbol_count": self._language.symbol_count,
                 "transition_count": self._language.transition_count,
                 "context_refs": list(observation.context_refs)},
                permission_scope="text"))
            self._save_active()
        return observation

    def submit_text_event(self, event: CanonicalEvent) -> None:
        """Queue one real text-organ event for the next lifecycle window."""
        if not isinstance(event, CanonicalEvent) or event.modality is not Modality.TEXT:
            raise TypeError("submit_text_event requires a canonical TEXT event")
        if event.session_id != self._config.data_root.name or event.environment_id != self._environment_id:
            raise ValueError("text event scope does not match this subject")
        if event.health in {OrganStatus.UNAVAILABLE, OrganStatus.DISABLED}:
            raise ValueError("unavailable text event cannot be queued")
        self._pending_text_events.append(event)

    def express_language(self, cue: str | None = None, *, limit: int = 24) -> str | None:
        """Return a continuation learned by the internal language pathway."""
        return self._language.express(cue, limit=limit)

    @property
    def organ_registry(self) -> OrganRegistry:
        """Return the shared hot-pluggable organ registry."""
        return self._organs

    @property
    def core_action_domain(self) -> tuple[str, ...]:
        """The declared desktop input action-type -> ordinal projection (T).

        The legacy coordinator has no named core action domain of its own, so
        the generic desktop input vocabulary is declared explicitly here rather
        than derived from a parameter hash.  The P1 ledger's ``n_actions`` is
        fixed at genesis and remains an ordinal space; this domain indexes into
        it and never expands it.
        """
        return DESKTOP_INPUT_ACTION_DOMAIN

    def _core_action_ordinal(self, action_type: str) -> int | None:
        try:
            return DESKTOP_INPUT_ACTION_DOMAIN.index(str(action_type))
        except ValueError:
            return None

    @property
    def subject_store(self) -> SubjectStateStore:
        return self._subject_store

    @property
    def subject_ledger_boundary(self) -> SubjectLedgerBoundary:
        """Return the cross-environment prediction identity boundary."""
        return self._subject_boundary

    @property
    def continuous_runtime(self) -> ContinuousSubjectRuntime | None:
        return self._continuous_runtime

    @property
    def binding(self) -> HypothesisBinding | None:
        """The live one-way hypothesis-to-topology binding (may be None)."""
        return self._binding

    @property
    def precision(self) -> PrecisionTracker:
        """The precision-weighted error table (fed on completed cycles)."""
        return self._precision

    @property
    def novelty(self) -> NoveltyAssessor:
        """The subject's persisted per-dimension novelty baseline."""
        return self._novelty

    @property
    def schema_growth(self) -> SchemaGrowth | None:
        """The live CRP growth coordinator (None when disabled/degraded)."""
        return self._growth

    @property
    def drive(self) -> DriveSelector | None:
        """The attached autonomous drive, when one exists."""
        return self._drive

    @property
    def evidence_pool(self) -> tuple[Mapping[str, object], ...]:
        """The real transition evidence pool (read-only view for the drive)."""
        return tuple(self._evidence_pool)

    @property
    def pending_predictions(self) -> tuple[str, ...]:
        """Prediction ids still open in the P1 ledger.

        A continuous run that closes every action cycle leaves this empty;
        a non-empty tuple is an honest report that some chain did not settle.
        """
        return tuple(
            entry.prediction_id for entry in self._evidence.ledger.get_pending())

    @property
    def drive_state_node_id(self) -> str | None:
        """Live DN ``drive`` node id, i.e. the persisted drive-state revision.

        ``None`` means no drive state has ever been committed on this data
        root.  The id is read from the drive graph, never from the selector's
        private fields, so it is the same durable identity a restart restores.
        """
        return self._live_drive_node_id()

    def _live_drive_node_id(self) -> str | None:
        return self._cognition.drive_state_node_id()

    @property
    def governed_memory(self):
        """The governed memory store owned by this subject evidence runtime."""
        return self._evidence.governed_memory

    def governed_memory_decision(
        self,
        *,
        allowed_actions: tuple[int, ...],
        values: tuple[float, ...],
        target_values: tuple[float, ...] | None = None,
        logical_tick: int | None = None,
        holdout_event_ids: tuple[str, ...] = (),
    ) -> GovernedDecision | None:
        """Consume governed experience on the shared subject timeline.

        The store is synchronized only from this coordinator's P1 ledger. The
        caller supplies the subject clock and vectors; no wall clock, fallback
        action, or synthetic memory is introduced. A decision is stamped and
        emitted as a canonical SYSTEM event so later action/prediction records
        can audit exactly which memories were consumed.
        """
        store = self._evidence.governed_memory
        if store is None:
            return None
        if not isinstance(allowed_actions, tuple) or not allowed_actions:
            raise ValueError("allowed_actions must be a non-empty tuple")
        values = tuple(float(value) for value in values)
        target = values if target_values is None else tuple(float(value) for value in target_values)
        if len(values) != len(target) or not values:
            raise ValueError("memory request vectors must be non-empty and equal")
        tick = self._next_time_index() if logical_tick is None else int(logical_tick)
        if tick < 0:
            raise ValueError("logical_tick must be non-negative")
        # Runtime generations are descriptive strings (for example
        # ``bootstrap``); governance epochs are numeric and equality-only.
        # Derive a stable bounded epoch from the generation identity rather
        # than consulting time or introducing a second counter.
        generation_bytes = str(self._config.generation).encode("utf-8")
        clock_epoch = int.from_bytes(
            hashlib.sha256(generation_bytes).digest()[:8], "big")
        clock = GovernanceClock(clock_epoch=clock_epoch, mono_tick=tick)
        try:
            store.advance_clock(clock)
            if getattr(self._evidence.ledger, "ledger_id", None) == store.ledger_id:
                # Admission is read-only against P1 and idempotent in the
                # governed store; it makes newly settled experiences usable
                # before the next action is chosen.
                if getattr(store, "_durable", False):
                    store.synchronize_durable(self._evidence.ledger)
                else:
                    store.synchronize(self._evidence.ledger)
            request = SelectionRequest(
                request_id=f"subject-memory:{self._config.data_root.name}:{tick}:{self._core.revision}",
                environment_id=self._environment_id, values=values, target_values=target,
                allowed_actions=tuple(int(action) for action in allowed_actions),
                permission_scope=store.permission_scope,
                holdout_event_ids=tuple(str(item) for item in holdout_event_ids),
                clock=clock,
            )
            decision = store.decide(request)
            if decision.status is DecisionStatus.DECIDED:
                # select() is the auditable consumption write. It is stable and
                # idempotent for the same request/replay hash.
                trace = store.select(request)
                if trace.selection_id != decision.trace_ref:
                    raise MemoryGovernanceError("memory decision/selection trace mismatch")
            # ABSTAIN is a valid governed read but does not represent memory
            # consumption. Keep the canonical event stream unchanged for a
            # cold subject; only a DECIDED result (with concrete source ids)
            # emits a consumption audit event.
            if decision.status is not DecisionStatus.DECIDED:
                return decision
            payload = {
                "request_id": decision.request_id,
                "decision_id": decision.decision_id,
                "trace_ref": decision.trace_ref,
                "status": decision.status.value,
                "reason": decision.reason,
                "chosen_action": decision.chosen_action,
                "allowed_actions": list(request.allowed_actions),
                "replay_hash": decision.replay_hash,
                "source_memory_ids": sorted(use.memory_id for use in decision.uses),
                "source_event_ids": sorted(use.source_event_id for use in decision.uses),
            }
            self._events.append(self._event(
                Modality.SYSTEM, "governed_memory_decision", payload,
                permission_scope=store.permission_scope))
            return decision
        except (MemoryGovernanceError, ValueError, TypeError):
            return None

    def create_drive(self, **drive_kwargs: object) -> DriveSelector:
        """Build the autonomous drive wired to its own state graph.

        Delegates to the one shared cognition object, which is the single
        owner of the precision table, the drive graph and the persisted
        drive-node revision chain.
        """
        return self._cognition.create_drive(self, **drive_kwargs)

    def _save_drive_graph(self) -> None:
        """Persist the drive state graph atomically (same discipline)."""
        self._cognition.save_drive_graph()

    def _init_binding(self) -> None:
        """Open the DN topology and mirror the installed hypotheses onto it.

        Genesis (M-G0) is the immutable birth snapshot; hypothesis nodes
        grow in the live topology file beside it.  A binding failure is
        recorded as a SYSTEM event and never blocks the coordinator: the
        adaptive core remains the single hypothesis authority, and the
        mapping is rebuilt from the ``hypothesis:<id>`` evidence markers at
        the next checkpoint.  The live binding is owned by the shared
        cognition object.
        """
        try:
            # A caller that opened an existing EvidenceRuntime explicitly is
            # asking for the full recoverable topology audit, so genesis is
            # recorded on that shared event stream.  The legacy convenience
            # constructor creates a fresh in-memory session and keeps its
            # historical event ordering (the first event is the captured
            # observation); the immutable genesis snapshot is still persisted
            # and verified in both cases.
            genesis_evidence = self._evidence if self._evidence_was_opened else None
            graph = ensure_genesis(
                self._config, evidence=genesis_evidence,
                environment_id=self._environment_id)
            graph_path = self._config.data_root / "neural" / "graph.json"
            if graph_path.exists():
                graph = DigitalNeuronGraph.restore(graph_path)
            self._cognition.adopt_binding(HypothesisBinding(graph), graph)
            self._sync_binding_gaps()
        except Exception as exc:
            self._cognition.adopt_binding(None, None)
            self._events.append(self._event(
                Modality.SYSTEM, "topology_binding",
                {"kind": "binding_unavailable",
                 "error": f"{type(exc).__name__}: {exc}"},
                permission_scope="desktop"))

    def _rollback_binding(self, snapshot: object) -> None:
        """Roll the live topology back to a pre-cycle snapshot (shared owner)."""
        self._cognition.rollback_binding(snapshot)

    def _sync_binding_gaps(self) -> None:
        """Idempotently create DN nodes for hypotheses the topology lacks."""
        self._cognition.sync_binding_gaps()

    def _save_binding_graph(self) -> None:
        """Persist the live topology atomically (same discipline as genesis)."""
        self._cognition.save_binding_graph()

    def _bind_candidate_growth(
        self,
        model: HypothesisModel,
        repair_id: str,
        episode: LearningEpisode,
        prediction_id: str,
    ) -> str:
        """Mirror one validated candidate onto the DN topology (one-way)."""
        return self._cognition.bind_candidate_growth(
            model, repair_id, episode, prediction_id)

    def create_continuous_runtime(
        self,
        *,
        action_selector: Callable[[int, AdaptiveCore], Mapping[str, Any] | None] | None = None,
        drive: DriveSelector | None = None,
        audio_observer: Callable[[int], Iterable[CanonicalEvent]] | None = None,
        checkpoint_every: int = 1,
        idle_seconds: float = 0.01,
        recovery: Callable[[Exception, int], None] | None = None,
    ) -> ContinuousSubjectRuntime:
        """Create the one scheduler that drives this lifecycle coordinator.

        ``action_selector`` is an observation-to-intent boundary.  It may
        abstain by returning ``None``; the runtime then records a real
        observation and advances the shared subject state.  Any returned
        intent is executed only by :meth:`run_desktop_cycle`.

        ``drive`` attaches the autonomous drive (M-G2): it takes over the
        selector boundary, feeds on completed cycles, and persists its
        state on the DN topology.  Passing both a drive and an explicit
        selector is a configuration error.
        """
        if audio_observer is not None:
            self._continuous_audio_observer = audio_observer
        if self._continuous_runtime is not None:
            return self._continuous_runtime
        if drive is not None and action_selector is not None:
            raise ValueError("pass either a drive or an explicit selector, not both")
        if drive is not None:
            self._cognition.adopt_drive(drive)

        def cycle(logical_tick: int) -> CycleResult | ObservationFrame:
            self._capture_continuous_audio(
                logical_tick, self._continuous_audio_observer)
            selector = action_selector
            if drive is not None:
                # Rollback can replace the subject's Drive instance.
                current_drive = self._cognition.drive
                if current_drive is None:
                    raise RuntimeError("subject drive is unavailable")
                selector = current_drive.select
            intent = None if selector is None else selector(logical_tick, self._core)
            if intent is None:
                return self.observe_desktop()
            if not isinstance(intent, Mapping):
                raise TypeError("action_selector must return a mapping or None")
            action_type = str(intent.get("action_type", "")).strip()
            if not action_type:
                raise ValueError("action intent action_type cannot be empty")
            parameters = intent.get("parameters", {})
            if not isinstance(parameters, Mapping):
                raise TypeError("action intent parameters must be a mapping")
            return self.run_desktop_cycle(
                action_id=str(intent.get("action_id", f"subject-action-{logical_tick}")),
                action_type=action_type,
                parameters=dict(parameters),
                prediction_id=None if intent.get("prediction_id") is None else str(intent["prediction_id"]),
                authorization_ref=str(intent.get("authorization_ref", f"subject:{logical_tick}")),
            )

        self._continuous_runtime = ContinuousSubjectRuntime.from_state(
            registry=self._organs,
            state_store=self._subject_store,
            cycle=cycle,
            fallback_core=self._core,
            generation=self._subject_generation,
            prefer_fallback_core=True,
            checkpoint_every=checkpoint_every,
            idle_seconds=idle_seconds,
            recovery=recovery,
            checkpoint_metadata=self._checkpoint_metadata,
            checkpoint_lock=self._checkpoint_lock,
        )
        # A valid active/best checkpoint may contain a newer core than the
        # coordinator's initial restore.  Keep one object identity from here.
        self._core = self._continuous_runtime.core
        return self._continuous_runtime

    def start_continuous_runtime(
        self,
        *,
        action_selector: Callable[[int, AdaptiveCore], Mapping[str, Any] | None] | None = None,
        drive: DriveSelector | None = None,
        audio_observer: Callable[[int], Iterable[CanonicalEvent]] | None = None,
        checkpoint_every: int = 1,
        idle_seconds: float = 0.01,
        max_cycles: int | None = None,
        recovery: Callable[[Exception, int], None] | None = None,
    ) -> ContinuousSubjectRuntime:
        """Start the one continuous subject loop over the live desktop body.

        This is a convenience boundary for the control plane: it creates the
        same coordinator-owned cycle used by ``create_continuous_runtime`` and
        starts its scheduler, so callers cannot accidentally build a second
        visual/action loop.
        """
        runtime = self.create_continuous_runtime(
            action_selector=action_selector,
            drive=drive,
            audio_observer=audio_observer,
            checkpoint_every=checkpoint_every,
            idle_seconds=idle_seconds,
            recovery=recovery,
        )
        runtime.start_background(max_cycles=max_cycles)
        return runtime

    def _capture_continuous_audio(
        self,
        logical_tick: int,
        observer: Callable[[int], Iterable[CanonicalEvent]] | None,
    ) -> None:
        """Append real audio events to the shared timeline for this tick.

        The callback is an adapter boundary only; it must return canonical
        events from an attached audio organ.  No samples, transcripts, or
        placeholder events are synthesized here.  Events are kept until the
        next action cycle so multimodal association can use the same causal
        window as the visual before-frame.
        """
        if observer is None:
            return
        events = observer(logical_tick)
        if events is None:
            return
        if isinstance(events, (str, bytes)):
            raise TypeError("audio_observer must return canonical events")
        known_ids = {item.event_id for item in self._events.events}
        for event in tuple(events):
            if not isinstance(event, CanonicalEvent):
                raise TypeError("audio_observer returned a non-canonical event")
            if event.modality is not Modality.AUDIO:
                raise ValueError("audio_observer returned a non-audio event")
            if event.session_id != self._config.data_root.name:
                raise ValueError("audio event session does not match lifecycle")
            if event.environment_id != self._environment_id:
                raise ValueError("audio event environment does not match lifecycle")
            if event.generation != self._config.generation:
                raise ValueError("audio event generation does not match lifecycle")
            if event.health in {OrganStatus.UNAVAILABLE, OrganStatus.DISABLED}:
                raise ValueError("unavailable audio cannot enter the subject timeline")
            if event.event_id in known_ids:
                continue
            self._events.append(event)
            known_ids.add(event.event_id)
            self._last_mono = max(self._last_mono, event.monotonic_ns)
            self._pending_audio_events.append(event)

    def _record_retention_failure(self, error: BaseException) -> None:
        """Persist one durable-archive failure as its own auditable event.

        ``self._retention_event_id`` is set to the appended event id, or None
        when even that append failed (the failure is then reported by the
        raised error instead of being swallowed).
        """
        self._retention_event_id: str | None = None
        try:
            event = self._event(
                Modality.SYSTEM, "subject_retention_failure",
                {"kind": "durable_archive_unavailable",
                 "archive_path": self._core.archive_path,
                 "max_history": self._core.max_history,
                 "cause": f"{type(error).__name__}: {error}",
                 "evidence_preserved": True,
                 "action": "refuse_write_and_stop"},
                permission_scope="desktop")
            self._events.append(event)
            self._retention_event_id = event.event_id
        except Exception:
            self._retention_event_id = None

    def _save_active(self) -> None:
        """Persist the active checkpoint without dropping sibling metadata.

        The continuous runtime stores its durable clock under
        ``subject_runtime``; a blind overwrite carrying only the organ
        registry would erase the clock between checkpoints. Merge the
        on-disk metadata with the live organ registry snapshot.
        """
        with self._checkpoint_lock:
            metadata = self._checkpoint_metadata_unlocked()
            self._subject_store.save_active(
                self._core, generation=self._subject_generation, metadata=metadata)
            self._restored_metadata = dict(metadata)

    def _checkpoint_metadata(self) -> dict[str, object]:
        """Return the same complete metadata used by the active checkpoint.

        A verified-best snapshot is a recovery target for the whole subject,
        so it must retain the organ, precision, segmentation, and growth
        state alongside the core.  Reusing the active metadata builder keeps
        the two durable generations structurally equivalent.
        """
        with self._checkpoint_lock:
            return self._checkpoint_metadata_unlocked()

    def _checkpoint_metadata_unlocked(self) -> dict[str, object]:
        """Build metadata while ``_checkpoint_lock`` is held."""
        metadata = self._subject_store.read_active_metadata()
        if not metadata:
            metadata = dict(self._restored_metadata)
        metadata["organ_registry"] = self._organs.to_dict()
        # T24：显式标记"这份检查点由哪个生命周期权威写的"。生产主体写
        # `metadata["production"]`；本路径写这个标记，二者都只是**元数据**，
        # 不改变任何运行行为，但让"谁在写主体状态"可审计。
        metadata["subject_lifecycle_authority"] = {
            "authority": SUBJECT_LIFECYCLE_AUTHORITY,
            "writer": "legacy-desktop-compatibility",
            "legacy_compatibility": True,
        }
        # Precision / segmenter / schema growth are owned by the shared
        # cognition object; merge its fragment so the two writers cannot
        # disagree about the same component.
        metadata.update(self._cognition.checkpoint_fragment())
        if self._cognition.segmenter is None:
            metadata.pop("event_segmenter", None)
        if self._cognition.growth is None:
            metadata.pop("schema_growth", None)
        metadata["internal_language"] = self._language.to_dict()
        # Keep the durable evidence authorities bound to the same subject
        # checkpoint.  The ledger and governance journal remain their own
        # append-only stores; this metadata records the exact heads that were
        # visible when the core snapshot was committed, so recovery can detect
        # a mixed-era checkpoint instead of silently joining two timelines.
        try:
            ledger_state = self._evidence.ledger.ledger_state
            memory = self._evidence.governed_memory
            metadata["evidence_runtime"] = {
                "ledger_id": self._evidence.ledger.ledger_id,
                "ledger_sequence": int(ledger_state.ledger_sequence),
                "journal_tail_hash": ledger_state.journal_tail_hash,
                "memory_revision": int(memory.revision),
                "memory_ledger_head": int(memory.ledger_head),
                "memory_durable": bool(memory.durable.get("enabled", False)),
            }
        except Exception:
            # Evidence metadata is diagnostic and must never block the real
            # observation/action lifecycle when a provider is unavailable.
            metadata.pop("evidence_runtime", None)
        return metadata

    def _feed_segmenter(self, observation: ObservationFrame) -> None:
        """Fold one real observed frame into the shared event segmenter (M-G3)."""
        self._cognition.feed_segmenter(observation)

    def _consume_growth(self, tokens) -> None:
        """Feed sealed tokens into the shared CRP growth path (M-G4)."""
        self._cognition.consume_growth(tokens)

    def observe_desktop(self) -> ObservationFrame:
        """Capture and ingest one real desktop frame without inventing an action.

        This is the observation half of the continuous subject loop.  It is
        useful while no action is authorized and still advances the shared
        adaptive state and durable checkpoint.
        """
        scope = self._organ_scope("desktop_vision")
        if scope is None:
            raise PermissionError("desktop vision permission is not granted")
        frame = self._organs.observe("desktop_vision", scope=scope)
        event = self._frame_event(frame, "desktop_observation", permission_scope=scope)
        event_hash = self._events.append(event)
        observation = self._observation_frame(
            frame, time_index=self._next_time_index(),
            ledger_event_ref=event.event_id, ledger_event_sha256=event_hash,
        )
        self._core.observe_context(observation)
        self._feed_segmenter(observation)
        # Dialogue submitted through the control plane is consumed by the
        # same observation window even when the subject abstains from acting.
        # This keeps text grounded in a real visual event without introducing
        # a separate language loop.
        pending_text = tuple(self._pending_text_events)
        self._pending_text_events.clear()
        for text_event in pending_text:
            self.ingest_language_event(
                text_event, context_refs=(event.event_id,))
        self._save_active()
        self._pending_audio_events.clear()
        return observation

    def close(self, *, reason: str = "operator_stop") -> None:
        """Checkpoint the evidence chain and release the durable path locks.

        The subject core, organ registry, episode repository, learner
        evidence pool, and P1 ledger all persist through their own durable
        stores; closing finalizes them so the next coordinator (or process)
        on the same data root resumes one continuous identity.
        """
        # Stop the scheduler before closing the shared evidence store.  The
        # coordinator owns the cycle callback, so allowing it to continue
        # after close would race the event ledger and create a split subject.
        if self._continuous_runtime is not None and self._continuous_runtime.status.value not in {
            "STOPPED", "CREATED",
        }:
            self._continuous_runtime.stop()
        # Checkpoint retry for topology binding gaps: a binding failure
        # during a learning cycle never rolled back learning; the missing
        # nodes are rebuilt here from the adaptive core's authority.
        self._sync_binding_gaps()
        self._save_active()
        self._evidence.close()

    def run_desktop_cycle(
        self,
        *,
        action_id: str,
        action_type: str,
        parameters: dict[str, object],
        prediction_id: str | None,
        authorization_ref: str,
    ) -> CycleResult:
        input_scope = self._organ_scope("desktop_input")
        vision_scope = self._organ_scope("desktop_vision")
        if input_scope is None:
            return CycleResult(None, "BLOCKED", "desktop input permission is not granted")
        if vision_scope is None:
            return CycleResult(None, "BLOCKED", "desktop vision permission is not granted")
        core_snapshot = self._core.to_dict()
        binding_snapshot = (
            self._binding_graph.snapshot()
            if self._binding_graph is not None else None)
        drive_snapshot = (
            self._drive_graph.snapshot()
            if self._drive_graph is not None else None)
        p1_prediction_id: str | None = None
        p1_open = False
        dispatched = False
        memory_decision: GovernedDecision | None = None
        try:
            before_frame = self._organs.observe("desktop_vision", scope=vision_scope)
            before = self._frame_event(before_frame, "desktop_capture_before", permission_scope=vision_scope)
            before_hash = self._events.append(before)
            before_observation = self._observation_frame(
                before_frame, time_index=self._next_time_index(),
                ledger_event_ref=before.event_id, ledger_event_sha256=before_hash,
            )
            self._core.observe_context(before_observation)
            self._feed_segmenter(before_observation)
            before_luma_mean = before_observation.values["luma_mean"]
            before_digest = before_frame.digest
            # Two explicit layers, never conflated.  The canonical digest is the
            # exact parameter-level identity (used for provenance and the
            # drive's parameter memory).  The action *type* is projected to the
            # declared core ordinal, which is the only value the P1 ledger and
            # the governed-memory integer domain accept.
            action_digest = action_digest_of(action_type, parameters)
            action_index = self._core_action_ordinal(action_type)
            if action_index is None:
                raise _CycleBlocked(
                    f"action type {action_type!r} is outside the declared core "
                    "action domain; no hash bucket is substituted for an ordinal")
            action_key = f"{action_type}:{action_digest}"
            # Let previously settled P1 experience participate in this
            # transition before issuing its new prediction. The action has
            # already crossed the body's intent boundary, so the governed
            # result is evidence about the selected candidate rather than a
            # second policy or executor.
            memory_decision = self.governed_memory_decision(
                allowed_actions=(action_index,),
                values=(float(before_luma_mean),),
                target_values=(float(before_luma_mean),),
                logical_tick=before_observation.time_index,
            )
            p1_prediction = self._evidence.ledger.issue_prediction(
                (before_luma_mean,), action=action_index, decision="PREDICT",
                command_id=f"cycle:{action_id}:{before_observation.frame_id}:prediction",
            )
            p1_prediction_id = p1_prediction.entry.prediction_id
            p1_open = True
            subject_prediction_id = self._subject_boundary.prediction_id(
                ledger_id=self._evidence.ledger.ledger_id,
                prediction_id=p1_prediction_id,
            )
            self._subject_boundary.record(
                event="issued", environment_id=self._environment_id,
                session_id=self._config.data_root.name,
                generation_id=self._config.generation,
                ledger_id=self._evidence.ledger.ledger_id,
                prediction_id=p1_prediction_id,
                trace_id=p1_prediction.trace_id,
                lifecycle_state=p1_prediction.entry.lifecycle_state.value,
                ledger_sequence=p1_prediction.state.ledger_sequence,
                refs={"action_id": action_id, "action_type": action_type},
            )
            self._core.predict(
                action_index,
                prediction_id=p1_prediction_id,
                ledger_event_ref=p1_prediction_id,
                ledger_event_sha256=p1_prediction.entry.hashes["initial_fact_sha256"],
            )
            spec = ActionSpec(
                action_id=action_id, action_type=f"desktop.{action_type}", parameters=dict(parameters),
                expected_effect={"visual_change": True}, device_id="desktop", window_id=before_frame.target_id,
                prediction_id=p1_prediction_id, reversible=True, risk_level=RiskLevel.LOW,
                permission_level=PermissionLevel.P1,
            )
            authorization = self._action_gate.authorize_action(spec)
            if authorization.verdict is not AuthorizationVerdict.GRANTED:
                raise _CycleBlocked(f"action gate: {authorization.verdict.value}")
            
            # Verify parameter hash matches authorization (TOCTOU protection)
            if spec.compute_parameter_hash() != authorization.parameter_hash:
                raise _CycleBlocked("parameter hash mismatch (TOCTOU protection)")
            
            receipt = self._organs.dispatch(
                "desktop_input", action_id, action_type, parameters,
                authorization_token=getattr(authorization, "token", None),
                parameter_hash=authorization.parameter_hash,
                scope=input_scope,
            )
            if not receipt.dispatched:
                raise _CycleBlocked(receipt.reason)
            dispatched = True
            action_mono = max(receipt.monotonic_ns, before_frame.monotonic_ns + 1)
            action = self._event(Modality.ACTION, "desktop_action", {
                "action_id": action_id, "action_type": action_type, "parameters": parameters,
                "subject_prediction_id": subject_prediction_id,
                "authorization_ref": authorization_ref, "receipt_monotonic_ns": receipt.monotonic_ns,
            }, action_mono, permission_scope=input_scope)
            self._events.append(action)
            after_frame = self._observe_effect_frame(before_frame, scope=vision_scope)
            if after_frame.monotonic_ns <= before_frame.monotonic_ns:
                raise RuntimeError("desktop after-frame is not newer than before-frame")
            after = self._frame_event(after_frame, "desktop_capture_after", permission_scope=vision_scope)
            after_observation, after_survey = self._observation_frame_with_survey(
                after_frame, time_index=before_observation.time_index + 1,
                ledger_event_ref=p1_prediction_id,
                ledger_event_sha256=p1_prediction.entry.hashes["initial_fact_sha256"],
            )
            self._core.observe_context(after_observation)
            self._feed_segmenter(after_observation)
            error_field = self._core.compute_error(p1_prediction_id, after_observation)
            status = self._desktop.verify_change(before_frame, after_frame)
            # Fold the completed transition into the CRP growth buffer
            # (M-G4): the dominant-action effect fingerprint of the next
            # sealed token builds from these real (before -> after) facts.
            if self._growth is not None:
                self._growth.record_transition(
                    tick=after_observation.time_index, action=action_index,
                    effects={dim: float(after_observation.values[dim])
                             - float(before_observation.values[dim])
                             for dim in sorted(after_observation.values)},
                    verified=(status == "VERIFIED"))
            verification = self._event(Modality.VERIFICATION, "desktop_independent_verifier", {
                "status": status, "before_digest": before_frame.digest, "after_digest": after_frame.digest,
                "subject_prediction_id": subject_prediction_id,
                "executor_receipt": receipt.reason,
            }, permission_scope=input_scope)
            self._events.append_many((after, verification))
            episode = self._assembler.assemble(
                before=before, action=action, after=after, verification=verification,
                prediction_id=p1_prediction_id, authorization_ref=authorization_ref,
                execution_ref=f"desktop:{receipt.action_id}:{receipt.monotonic_ns}", generation=self._config.generation,
                action_key=action_key,
            )

            prediction_record = self._core.read_prediction(p1_prediction_id)
            attribution_case = self._core.attribute(
                p1_prediction_id,
                error_field,
                {
                    "observation_quality": "COMPLETE",
                    "representation_consistent": True,
                    "action_confirmed": receipt.dispatched,
                    # Real disagreement among competing hypotheses, computed
                    # from the stored prediction record; without this flag the
                    # PREDICTION layer stays UNRESOLVED and repair can never
                    # be proposed.
                    "prediction_disagreement": self._predictions_disagree(
                        prediction_record),
                    "evidence_refs": (verification.event_id,),
                },
            )
            
            # Multimodal coordination: only explicitly captured events are associated.
            if self._multimodal:
                sample = self._multimodal.collect_before_action(
                    before,
                    audio_events=tuple(self._pending_audio_events),
                    text_events=tuple(self._pending_text_events),
                )
                self._multimodal.record_episode_association(episode, sample)
            # Text is learned by the same subject that owns vision, audio and
            # action.  Bind it to the real window events when available.
            text_events = tuple(self._pending_text_events)
            self._pending_text_events.clear()
            for text_event in text_events:
                self.ingest_language_event(
                    text_event,
                    context_refs=(before.event_id, after.event_id, action.event_id),
                )
            
            self._episodes.persist(episode)
            # Reverse-link the episode into the event window covering its
            # effect observation (M-G3); a degraded segmenter simply has
            # unlinked episodes -- never fabricated links.
            if self._segmenter is not None:
                self._segmenter.attach_episode(
                    episode.episode_id, after_observation.time_index)
            self._learner.ingest(episode)
            p1_receipt = self._p1_audit.record(
                episode, (after_observation.values["luma_mean"],),
                action_index=action_index,
            )
            # Admit the just-settled real transition before the next subject
            # decision.  Governance is derived state: a synchronization
            # failure is recorded as an honest degradation and never turns a
            # verified action into a fabricated memory claim.
            try:
                memory_store = self._evidence.governed_memory
                if getattr(memory_store, "_durable", False):
                    memory_store.synchronize_durable(self._evidence.ledger)
                else:
                    memory_store.synchronize(self._evidence.ledger)
            except (MemoryGovernanceError, ValueError, TypeError) as exc:
                self._events.append(self._event(
                    Modality.SYSTEM, "governed_memory_sync",
                    {"status": "DEGRADED",
                     "error": f"{type(exc).__name__}: {exc}"},
                    permission_scope="desktop-local"))
            self._subject_boundary.record(
                event="settled", environment_id=self._environment_id,
                session_id=self._config.data_root.name,
                generation_id=self._config.generation,
                ledger_id=self._evidence.ledger.ledger_id,
                prediction_id=p1_receipt.prediction_id,
                trace_id=p1_prediction.trace_id,
                lifecycle_state=p1_receipt.settlement_status,
                ledger_sequence=p1_receipt.ledger_sequence,
                refs={"episode_id": episode.episode_id,
                      "verification_event_id": verification.event_id},
            )
            p1_open = False
            # Admit this newly settled ledger fact immediately so the next
            # complete cycle can consume it without waiting for shutdown.
            try:
                governed = self._evidence.governed_memory
                if getattr(governed, "_durable", False):
                    governed.synchronize_durable(self._evidence.ledger)
                else:
                    governed.synchronize(self._evidence.ledger)
            except MemoryGovernanceError as exc:
                self._events.append(self._event(
                    Modality.SYSTEM, "governed_memory_sync",
                    {"status": "DEGRADED", "error": str(exc)},
                    permission_scope="desktop-local"))
            # Close the learning loop: a verified, prediction-attributed error
            # must actually attempt repair -> validation -> candidate growth.
            # The pool is consulted BEFORE this cycle is appended so support
            # and holdouts never share the same transition.
            learning_note = self._close_learning_loop(
                episode=episode,
                action_index=action_index,
                before_observation=before_observation,
                after_observation=after_observation,
                prediction_id=p1_prediction_id,
                target_id=before_frame.target_id,
            )
            # B2/B3.5: assess surprise only after the verified transition has
            # produced a real error field.  The same survey used to encode the
            # frame is reused for directed attention; no second full-frame
            # analysis or synthetic image is introduced.
            novelty = self._novelty.assess(error_field)
            self._save_novelty_assessor()
            dispatch = self._dispatcher.decide(novelty)
            attention = None
            fixations: tuple = ()
            if novelty.is_attention_worthy:
                raw_after = np.asarray(after_frame.pixels)
                attention = self._attention.route(
                    novelty,
                    after_survey,
                    frame_height=int(raw_after.shape[0]),
                    frame_width=int(raw_after.shape[1]),
                    survey_side=DEFAULT_ANALYSIS_SIDE,
                )
                if attention.should_look:
                    order = (
                        "BGRA" if raw_after.ndim == 3 and raw_after.shape[2] == 4
                        else "BGR"
                    )
                    fixations = self._fovea.fixate_at(
                        raw_after, attention.boxes, color_order=order)
            # Completed cycles feed the precision-weighted error table and
            # the attached drive (M-G2); blocked or exceptional cycles feed
            # nothing.  Both honest verification outcomes (VERIFIED and
            # FAILED) carry real prediction error and are fed.
            self._precision.update(error_field)
            if self._drive is not None:
                # Parameter-level identity: type plus the exact parameters.
                self._drive.record_outcome(
                    str(action_type), dict(parameters), error_field)
            self._append_evidence(
                episode=episode,
                action_index=action_index,
                before_observation=before_observation,
                after_observation=after_observation,
                target_id=before_frame.target_id,
                action_id=action_digest,
            )
            self._save_active()
            if episode.verification_status == "VERIFIED":
                self._subject_store.save_best_verified(
                    self._core,
                    generation=self._subject_generation,
                    metadata=self._checkpoint_metadata(),
                )
            self._pending_audio_events.clear()
            return CycleResult(
                episode, episode.verification_status,
                f"episode persisted; learning: {learning_note}; "
                f"novelty: {novelty.level.value} z={novelty.z_score}; "
                f"dispatch: {dispatch.channel.value} ({dispatch.reason}); "
                f"attention: {attention.mode.value if attention else 'NOTHING'} "
                f"fixations={len(fixations)}",
                novelty=novelty,
                attention=attention,
                fixations=fixations,
                memory_decision=memory_decision,
            )
        except Exception as exc:
            self._pending_audio_events.clear()
            if p1_open and p1_prediction_id is not None:
                try:
                    self._evidence.ledger.cancel_prediction(
                        prediction_id=p1_prediction_id,
                        reason=f"lifecycle failure: {type(exc).__name__}",
                        command_id=f"cycle:{p1_prediction_id}:cancel",
                    )
                    self._subject_boundary.record(
                        event="cancelled", environment_id=self._environment_id,
                        session_id=self._config.data_root.name,
                        generation_id=self._config.generation,
                        ledger_id=self._evidence.ledger.ledger_id,
                        prediction_id=p1_prediction_id,
                        trace_id=None,
                        lifecycle_state="CANCELLED",
                        refs={"reason": f"lifecycle failure: {type(exc).__name__}"},
                    )
                except Exception:
                    pass
            # Keep the coordinator, scheduler, and control plane pointed at
            # one subject identity while discarding the failed cycle writes.
            self._core.restore_from_dict(core_snapshot)
            if self._core.read_hypotheses() is None:
                self._core.install_hypothesis_set(self._generic_hypotheses())
            # The topology mirror rolls back with the core: no node may
            # outlive the hypothesis the core just discarded.
            if binding_snapshot is not None:
                self._rollback_binding(binding_snapshot)
            # The drive state graph follows the same discipline: a cycle
            # whose writes were discarded leaves no state revision behind.
            if drive_snapshot is not None and self._drive_graph is not None:
                self._cognition.restore_drive_snapshot(drive_snapshot)
            if dispatched:
                self._desktop.emergency_stop(f"lifecycle_exception:{type(exc).__name__}")
            if isinstance(exc, _CycleBlocked):
                return CycleResult(None, "BLOCKED", str(exc))
            archive_error = archive_failure(exc)
            if archive_error is not None:
                # 归档失败不是"这一轮被挡住"：证据写入被如实拒绝，工作集已满，
                # 之后每一次观察都会同样失败。这里必须把它作为专用、可诊断的
                # 失败抛出，而不是伪装成一次普通 BLOCKED 让主体空转。
                self._record_retention_failure(archive_error)
                raise SubjectRetentionError(retention_failure_message(
                    archive_error, path=self._core.archive_path,
                    event_id=self._retention_event_id)) from exc
            return CycleResult(None, "BLOCKED", f"lifecycle stopped: {type(exc).__name__}: {exc}")

    _EVIDENCE_POOL_LIMIT = 4096  # legacy bounded mode; default is now None

    @staticmethod
    def _predictions_disagree(prediction_record: object) -> bool:
        """True when at least two stored hypothesis predictions differ."""
        predictions = getattr(prediction_record, "hypothesis_predictions", None) or {}
        ids = list(predictions)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = predictions[ids[i]], predictions[ids[j]]
                dims = set(a) | set(b)
                for dim in dims:
                    if a.get(dim) != b.get(dim):
                        return True
        return False

    def _close_learning_loop(
        self,
        *,
        episode: LearningEpisode,
        action_index: int,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame,
        prediction_id: str,
        target_id: str,
    ) -> str:
        """Attempt repair -> validation -> candidate growth for one cycle.

        The chain itself is the **shared** implementation
        (:class:`RepairLearningChain`), which the production runtime uses too —
        this method keeps only the legacy desktop path's own precondition (a
        VERIFIED episode) and its own event stream/permission scope.  Every
        stage can decline with a stable, recorded reason; nothing is forced and
        nothing synthetic is fabricated.  A proposal that lacks real evidence
        simply stays PROPOSED inside the core until enough life experience
        accumulates.
        """
        if episode.verification_status != "VERIFIED":
            # A failed real action is useful human-style learning evidence,
            # but it is not a positive fact.  Keep it in a durable
            # counterexample stream so later exploration/attribution can use
            # the observed error without allowing an unverified result to
            # promote a successful capability.
            if episode.verification_status == "FAILED":
                self._events.append(self._event(
                    Modality.SYSTEM,
                    "lifecycle_learning",
                    {
                        "kind": "failure_counterexample_retained",
                        "episode_id": episode.episode_id,
                        "prediction_id": prediction_id,
                        "action_index": action_index,
                        "target_id": target_id,
                        "evidence_ref": f"episode:{episode.episode_id}",
                        "promotion": "forbidden_without_independent_verified_success",
                    },
                    permission_scope="desktop",
                ))
                return "counterexample retained for error-driven exploration"
            return "pool-only (episode not VERIFIED)"
        return self._repair_learning_chain().close(
            episode=episode,
            action_index=action_index,
            before_observation=before_observation,
            after_observation=after_observation,
            prediction_id=prediction_id,
            target_id=target_id,
        ).note

    def _repair_learning_chain(self) -> RepairLearningChain:
        """The shared chain bound to this host's core/pool/event stream."""
        chain = self._repair_chain
        if chain is None:
            chain = RepairLearningChain(
                core=self._core,
                evidence_pool=lambda: self._evidence_pool,
                emit=self._record_repair_stage,
                on_learned=lambda model, proposal, episode, prediction_id: (
                    self._bind_candidate_growth(
                        model, proposal.repair_id, episode, prediction_id)),
            )
            self._repair_chain = chain
        return chain

    def _record_repair_stage(
        self, kind: str, payload: Mapping[str, object]) -> None:
        """Write one repair-chain stage into the existing lifecycle event stream."""
        self._events.append(self._event(
            Modality.SYSTEM, "lifecycle_learning", dict(payload),
            permission_scope="desktop"))

    def _build_validation_groups(
        self,
        *,
        proposal: object,
        prediction_id: str,
        action_index: int,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame,
        episode: LearningEpisode,
        target_id: str,
    ) -> dict[str, list[dict[str, object]]] | None:
        """Five-group builder: single implementation lives in the shared chain.

        Kept as a thin delegate so no second copy of the grouping rule can
        drift from the component the production runtime uses.
        """
        result = self._repair_learning_chain().build_validation_groups(
            proposal=proposal, prediction_id=prediction_id,
            action_index=action_index, before_observation=before_observation,
            after_observation=after_observation, episode=episode,
            target_id=target_id)
        return result.groups


    def _load_novelty_assessor(self) -> NoveltyAssessor:
        """Restore novelty history, degrading honestly to a cold baseline."""
        return self._cognition.novelty

    def _save_novelty_assessor(self) -> None:
        """Persist novelty state atomically (shared cognition owns it)."""
        self._cognition.save_novelty()

    def _load_evidence_pool(self) -> list[dict[str, object]]:
        """Return the shared evidence pool (single owner: SubjectCognition)."""
        return self._cognition.evidence_pool

    def _storage_meter(self) -> StorageMeter:
        """Fresh meter over the data root; value model uses the logical tick."""
        return self._cognition.storage_meter()

    def _append_evidence(
        self,
        *,
        episode: LearningEpisode,
        action_index: int,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame,
        target_id: str,
        action_id: str | None = None,
    ) -> None:
        """Persist one real transition fact into the shared evidence pool."""
        self._cognition.append_evidence(
            episode=episode,
            action_index=action_index,
            before_observation=before_observation,
            after_observation=after_observation,
            target_id=target_id,
            action_id=action_id,
        )

    def _observe_effect_frame(self, before_frame: object, *, scope: str) -> object:
        """Observe the real after-effect of a dispatched action.

        Real actuators are asynchronous: input reaches the target window
        through the OS queue and the window repaints on its own cadence, and
        the live stream also carries sub-threshold noise (focus flicker,
        compositor jitter) that is not the action's effect. Keep observing
        the vision organ until the frame differs from the before-frame by at
        least the verification bar (the same changed-fraction threshold the
        independent verifier applies) or the bounded deadline passes. The
        strongest real frame observed is returned either way and the
        independent verifier judges the outcome; no synthetic frame is ever
        produced. This mirrors the production runtime's bounded after-frame
        wait.
        """
        deadline = time.monotonic_ns() + self._effect_wait_ns
        strongest = None
        strongest_fraction = -1.0
        last_frame = None
        last_error: Exception | None = None
        while True:
            try:
                frame = self._organs.observe("desktop_vision", scope=scope)
            except Exception as exc:
                # Transient capture hiccups (stream restart, focus flicker)
                # must not abort the bounded wait; only a persistent failure
                # to observe anything at all by the deadline is an error.
                last_error = exc
                frame = None
            if frame is not None:
                last_frame = frame
                if frame.monotonic_ns > before_frame.monotonic_ns:
                    if frame.pixels.shape == before_frame.pixels.shape:
                        fraction = float(np.count_nonzero(
                            before_frame.pixels != frame.pixels)) / float(before_frame.pixels.size)
                    else:
                        # A shape change is itself a structural change; the
                        # verifier judges it INCONCLUSIVE on target grounds.
                        fraction = 1.0
                    if fraction >= self._effect_changed_fraction:
                        return frame
                    if fraction > strongest_fraction:
                        strongest, strongest_fraction = frame, fraction
            if time.monotonic_ns() >= deadline:
                if strongest is not None:
                    return strongest
                if last_frame is not None:
                    return last_frame
                raise RuntimeError(
                    f"desktop effect observation failed: {type(last_error).__name__}: {last_error}")
            time.sleep(self._effect_poll_seconds)

    def _frame_event(self, frame: object, source: str, *, permission_scope: str) -> CanonicalEvent:
        return self._event(
            Modality.VISION, source,
            {"frame_digest": frame.digest, "target_id": frame.target_id},
            frame.monotonic_ns, permission_scope=permission_scope,
        )

    def _ensure_standard_organs(self, config: RuntimeConfig) -> None:
        """Register the shared body organs and apply explicit user scopes."""
        existing = {item.organ_id for item in self._organs.snapshot()}
        if "desktop_vision" not in existing:
            self._organs.register(
                "desktop_vision",
                kind=OrganKind.VISION,
                modality=Modality.VISION,
                permission_scope="desktop",
                capabilities=("observe_screen", "capture_display", "capture_window", "capture_region"),
                status=self._desktop.health,
                provider=self._desktop,
            )
        # These are real organ slots, not synthetic providers. They stay
        # unavailable until a concrete adapter is attached through the control
        # plane, while still making permissions visible and persistent.
        for organ_id, kind, modality, scope, capabilities in (
            ("audio", OrganKind.AUDIO, Modality.AUDIO, "audio", ("computer_output", "microphone")),
            ("text", OrganKind.TEXT, Modality.TEXT, "text", ("read",)),
            ("command_line", OrganKind.COMMAND_LINE, Modality.SYSTEM, "command_line", ("execute",)),
            ("filesystem", OrganKind.PLUGIN, Modality.SYSTEM, "filesystem", ("read", "write")),
            ("plugins", OrganKind.PLUGIN, Modality.SYSTEM, "plugins", ("attach",)),
        ):
            if organ_id not in existing:
                self._organs.register(
                    organ_id,
                    kind=kind,
                    modality=modality,
                    permission_scope=scope,
                    capabilities=capabilities,
                    status=OrganStatus.UNAVAILABLE,
                )
        # Legacy DesktopPolicy is an explicit compatibility authorization for
        # the contained teaching window. Additional scopes come from the new
        # user-facing PermissionPolicy and never bypass organ health.
        if config.desktop.enabled:
            for organ_id in ("desktop_input", "desktop_vision"):
                self._organs.grant(organ_id, "desktop")
        permission_map = {
            "desktop.full": ("desktop_input", "desktop_vision"),
            "audio.computer": ("audio",),
            "audio.microphone": ("audio",),
            "input.physical": ("desktop_input",),
            "input.virtual": ("desktop_input",),
            "command_line": ("command_line",),
            "plugins": ("plugins",),
        }
        for scope in config.permissions.scopes():
            targets = permission_map.get(scope)
            if targets is None and scope.startswith(("display:", "window:", "region:")):
                targets = ("desktop_vision",)
            if targets is None and scope.startswith("filesystem:"):
                targets = ("filesystem",)
            if targets:
                for organ_id in targets:
                    self._organs.grant(organ_id, scope)
        for organ_id, status in config.organ_overrides.items():
            if organ_id not in {item.organ_id for item in self._organs.snapshot()}:
                continue
            if status is OrganStatus.AVAILABLE:
                # Availability is only valid after a real provider is attached.
                if self._organs.descriptor(organ_id).attached:
                    self._organs.set_status(organ_id, status)
            else:
                self._organs.set_status(organ_id, status)

    def _organ_scope(self, organ_id: str) -> str | None:
        """Select one currently granted scope without bypassing organ health."""
        try:
            descriptor = self._organs.descriptor(organ_id)
            permission = self._organs.permission(organ_id)
        except KeyError:
            return None
        candidates = {descriptor.permission_scope, *permission.allowed}
        for scope in sorted(candidates):
            if self._organs.permits(organ_id, scope):
                return scope
        return None

    def _observation_frame(
        self,
        frame: object,
        *,
        time_index: int,
        ledger_event_ref: str | None = None,
        ledger_event_sha256: str | None = None,
    ) -> ObservationFrame:
        observation, _survey = self._observation_frame_with_survey(
            frame,
            time_index=time_index,
            ledger_event_ref=ledger_event_ref,
            ledger_event_sha256=ledger_event_sha256,
        )
        return observation

    def _observation_frame_with_survey(
        self,
        frame: object,
        *,
        time_index: int,
        ledger_event_ref: str | None = None,
        ledger_event_sha256: str | None = None,
    ) -> tuple[ObservationFrame, Any]:
        pixels = np.asarray(frame.pixels, dtype=np.float64)
        if pixels.size == 0 or not np.isfinite(pixels).all():
            raise ValueError("desktop frame has no finite pixels")
        frame_id = f"desktop:{frame.monotonic_ns}:{frame.digest}"
        # The optic nerve keeps the full self-researched visual structure on
        # the path into the shared subject core.  The encoder emits the same
        # fixed dimension set for empty and structured scenes, so prediction
        # error remains comparable across the continuous stream.
        raw = np.asarray(frame.pixels)
        color_order = "BGRA" if raw.ndim == 3 and raw.shape[2] == 4 else "BGR"
        values, survey = encode_visual_observation_with_survey(
            raw,
            color_order=color_order,
            max_side=DEFAULT_ANALYSIS_SIDE,
        )
        observation = ObservationFrame(
            frame_id=frame_id,
            stream_id="desktop",
            time_index=time_index,
            environment_id=self._environment_id,
            values=values,
            quality=ObservationQuality.COMPLETE,
            source_scope=SourceScope.EXTERNAL,
            ledger_event_ref=ledger_event_ref,
            ledger_event_sha256=ledger_event_sha256,
        )
        return observation, survey

    def _next_time_index(self) -> int:
        state = self._core.read_state()
        return 0 if state is None else state.time_index + 1

    @staticmethod
    def _generic_hypotheses() -> HypothesisSet:
        """Install two domain-neutral transition beliefs for the shared body.

        Both members span the full fixed observation dimension set emitted by
        the optic nerve. The first is a null-effect prior; the second carries
        a small deterministic per-dimension pattern so the two candidates
        disagree interpretably on every action. Repair then has a defined old
        effect on whichever dimension the largest real prediction error lands
        on — a belief that only covered two dimensions could never be
        repaired from the other ninety-one.
        """
        return generic_observation_hypotheses()

    def _event(
        self,
        modality: Modality,
        source: str,
        payload: dict[str, object],
        monotonic_ns: int | None = None,
        *,
        permission_scope: str = "desktop-local",
    ) -> CanonicalEvent:
        source_mono = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
        monotonic_ns = max(source_mono, self._last_mono + 1)
        self._last_mono = monotonic_ns
        return CanonicalEvent(
            event_id=f"event-{uuid.uuid4().hex}", session_id=self._config.data_root.name,
            environment_id=self._environment_id, modality=modality, source=source, monotonic_ns=monotonic_ns,
            wall_time_ns=time.time_ns(), health=OrganStatus.AVAILABLE, artifact=None,
            payload=payload, generation=self._config.generation, permission_scope=permission_scope,
        )
