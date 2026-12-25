"""Shared subject cognition owned by every live host.

One object per data root owns the precision table, novelty baseline, event
segmenter, schema growth, hypothesis/topology binding, evidence pool and the
autonomous drive.  The legacy desktop coordinator and the production live host
reuse these methods instead of each carrying a private copy, so subject state is
never double-written.

Recovery is fail-closed: a component whose durable state exists but does not
parse raises ``SubjectCognitionRecoveryError`` before any write, so a damaged
checkpoint can never be silently replaced by a cold start.  Only a component
that was genuinely never persisted (missing key/file) starts uninitialized.

``learning_enabled`` is the one switch the unique production heldout mode
flips on this same object (never a second subject or trainer).  When it is
False the subject keeps running on its durable state -- restores, segmenter
observation, the same core context and fact records all continue -- but every
learned-state write is refused: precision/novelty/Drive-EMA feedback, the
learning evidence pool, schema growth (CRP candidates, quarantine, topology)
and binding-gap growth.  A heldout checkpoint still carries the restored
growth state, so a later learning run continues from it unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Mapping

from xiaomeng.learning.adaptive_core import (
    AdaptiveCore,
    HypothesisModel,
    ObservationFrame,
)
from xiaomeng.core.action_identity import EVIDENCE_ACTION_SCHEMA
from xiaomeng.episodes.repository import LearningEpisode
from xiaomeng.learning.novelty import NoveltyAssessor
from xiaomeng.neural.budget import (
    EVICTABLE_STORES,
    StorageMeter,
    evidence_value_fn,
)
from xiaomeng.neural.drive import DRIVE_MARKER, LEGACY_STATE_WIDTH, DriveSelector
from xiaomeng.neural.event_segments import EventSegmenter
from xiaomeng.neural.event_slicer import EventSlicer
from xiaomeng.neural.event_tokens import TokenJournal
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.neural.hypothesis_binding import HypothesisBinding
from xiaomeng.neural.precision import PrecisionTracker
from xiaomeng.neural.schema_growth import SchemaGrowth

__all__ = [
    "CognitionRecoveryReport",
    "SubjectCognition",
    "SubjectCognitionRecoveryError",
]


class SubjectCognitionRecoveryError(RuntimeError):
    """Durable cognition state exists but cannot be restored (fail closed)."""


@dataclass(frozen=True)
class CognitionRecoveryReport:
    precision: str
    novelty: str
    segmenter: str
    schema_growth: str
    evidence_pool_entries: int
    drive_graph: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "novelty": self.novelty,
            "segmenter": self.segmenter,
            "schema_growth": self.schema_growth,
            "evidence_pool_entries": self.evidence_pool_entries,
            "drive_graph": self.drive_graph,
        }


class SubjectCognition:
    """Persistent, host-agnostic subjective state shared by every live host."""

    def __init__(
        self,
        *,
        core: AdaptiveCore,
        config: Any,
        organ_registry: Any,
        metadata: Mapping[str, Any] | None = None,
        emit: Callable[[str, Mapping[str, Any], str], None] | None = None,
        governed_memory_decision: Callable[..., Any] | None = None,
        subject_generation: Callable[[], int] | None = None,
        schema_growth_enabled: bool | None = None,
        learning_enabled: bool | None = None,
    ) -> None:
        if not isinstance(core, AdaptiveCore):
            raise TypeError("SubjectCognition core must be an AdaptiveCore")
        self.core = core
        self.config = config
        self.organ_registry = organ_registry
        self.governed_memory_decision = governed_memory_decision
        self._subject_generation = subject_generation or (lambda: 0)
        self._emit = emit
        self._lock = RLock()
        root = Path(config.data_root)
        self._novelty_path = root / "novelty_baseline.json"
        self._evidence_dir = root / "learning_evidence"
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        self._evidence_pool_path = self._evidence_dir / "transition_evidence.jsonl"
        self._evidence_pool_limit = getattr(config, "evidence_pool_limit", None)
        # 耐久证据池的**写盘账**（只读事实；修复前写盘失败被裸 `pass` 吞掉 ⇒
        # "配置缺失/磁盘错误"在运行摘要里看起来与"正常"一样）。
        self._evidence_pool_durable_writes = 0
        self._evidence_pool_write_failures = 0
        self._last_evidence_pool_write_error: str | None = None
        self._binding_graph_path = root / "neural" / "graph.json"
        self._drive_graph_path = root / "neural" / "drive_graph.json"
        if schema_growth_enabled is None:
            schema_growth_enabled = bool(getattr(config, "schema_growth_enabled", False))
        self._schema_growth_enabled = schema_growth_enabled
        # ``None`` on the parameter means "not explicitly configured": the
        # config value (when the host declares one) then decides, and only a
        # genuinely absent declaration falls back to True.  A present but
        # non-bool value is rejected, never coerced.
        if learning_enabled is None:
            learning_enabled = getattr(config, "learning_enabled", True)
        self._learning_enabled = self._checked_learning_enabled(learning_enabled)

        restored = metadata if isinstance(metadata, Mapping) else {}
        precision_status, self.precision = self._restore_precision(restored)
        novelty_status, self.novelty = self._restore_novelty()
        self.evidence_pool = self._load_evidence_pool()
        self.segmenter: EventSegmenter | None = None
        self.growth: SchemaGrowth | None = None
        self.binding: HypothesisBinding | None = None
        self.binding_graph: DigitalNeuronGraph | None = None
        self.drive: DriveSelector | None = None
        drive_status, self.drive_graph = self._restore_drive_graph()
        self._pending_schema_metadata = dict(restored)
        self._segmenter_status = "missing"
        self._growth_status = "missing"
        self._restore_report = CognitionRecoveryReport(
            precision=precision_status, novelty=novelty_status,
            segmenter="missing", schema_growth="missing",
            evidence_pool_entries=len(self.evidence_pool), drive_graph=drive_status,
        )

    def _diagnose(self, source: str, payload: Mapping[str, Any]) -> None:
        if self._emit is not None:
            self._emit(source, dict(payload), "desktop-local")

    @staticmethod
    def _checked_learning_enabled(value: Any) -> bool:
        if type(value) is not bool:
            raise TypeError("learning_enabled must be bool")
        return value

    @property
    def learning_enabled(self) -> bool:
        """Whether this host may acquire learned state right now.

        True (default): every write entry behaves as before.  False (the
        heldout mode of the one production subject): no precision/novelty/
        Drive-EMA update, no evidence-pool entry, no schema growth and no
        topology growth may be written.  Reading, restoring durable state,
        the event segmenter's observation/current context and the shared
        core's own bookkeeping are not learning and stay live.  The value is
        read at every write entry, so switching it takes effect immediately.
        """
        return self._learning_enabled

    @learning_enabled.setter
    def learning_enabled(self, value: bool) -> None:
        checked = self._checked_learning_enabled(value)
        with self._lock:
            self._learning_enabled = checked

    @property
    def recovery_report(self) -> CognitionRecoveryReport:
        return CognitionRecoveryReport(
            precision=self._restore_report.precision,
            novelty=self._restore_report.novelty,
            segmenter=self._segmenter_status,
            schema_growth=self._growth_status,
            evidence_pool_entries=len(self.evidence_pool),
            drive_graph=self._restore_report.drive_graph,
        )

    # -- precision / novelty -------------------------------------------------
    def _restore_precision(self, metadata: Mapping[str, Any]) -> tuple[str, PrecisionTracker]:
        state = metadata.get("precision")
        if state is None:
            return "missing", PrecisionTracker()
        if not isinstance(state, Mapping):
            raise SubjectCognitionRecoveryError(
                "checkpoint precision state exists but is not a mapping")
        try:
            return "restored", PrecisionTracker.from_dict(state)
        except (TypeError, ValueError, KeyError) as exc:
            raise SubjectCognitionRecoveryError(
                f"checkpoint precision state is corrupted: {exc}") from exc

    def _restore_novelty(self) -> tuple[str, NoveltyAssessor]:
        if not self._novelty_path.exists():
            return "missing", NoveltyAssessor()
        try:
            with self._novelty_path.open("r", encoding="utf-8") as handle:
                return "restored", NoveltyAssessor.from_dict(json.load(handle))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise SubjectCognitionRecoveryError(
                f"novelty baseline exists but is corrupted: {exc}") from exc

    def save_novelty(self) -> None:
        try:
            temporary = self._novelty_path.with_suffix(".json.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(self.novelty.to_dict(), handle, ensure_ascii=False,
                          sort_keys=True)
            temporary.replace(self._novelty_path)
        except OSError:
            return

    def feedback_snapshot(self) -> dict[str, Any]:
        """Detach the feedback consumer state without scoring or selecting actions."""
        hypotheses = self.core.read_hypotheses()
        return {
            "precision": self.precision.to_dict(),
            "novelty": self.novelty.to_dict(),
            "drive_memory": None if self.drive is None else self.drive.action_memory(),
            "hypotheses": None if hypotheses is None else hypotheses.to_dict(),
        }

    def consume_error_feedback(
        self, error_field: Any, action_type: str, parameters: Mapping[str, Any],
        *, enabled: bool = True,
    ) -> None:
        """Consume a settled error without changing observation or selection state.

        The legacy ``enabled`` argument keeps its exact semantics (False =
        frozen).  The unified learning gate intersects with it: a heldout
        host writes nothing even when ``enabled`` is True.
        """
        if type(enabled) is not bool:
            raise TypeError("enabled must be bool")
        if not enabled or not self._learning_enabled:
            return
        self.precision.update(error_field)
        self.novelty.assess(error_field)
        self.save_novelty()
        if self.drive is not None:
            self.drive.record_outcome(action_type, dict(parameters), error_field)

    # -- segmenter / schema growth ------------------------------------------
    def restore_schema(self) -> None:
        """Restore the segmenter and growth after the host bound the topology.

        Startup restore is continuity, not learning: it runs unconditionally,
        including for a heldout host.  The segmenter must come back so the
        same-core current context and the token journal (fact records) keep
        flowing, and an existing durable growth state must come back as
        restored state -- never dropped -- so the heldout checkpoint keeps it
        for the next learning run.  Every growth *write* is gated separately
        at :meth:`consume_growth`.
        """
        metadata = self._pending_schema_metadata
        state = metadata.get("event_segmenter")
        if state is not None:
            try:
                self.segmenter = EventSegmenter.from_dict(
                    state, self.precision,
                    journal=TokenJournal(
                        Path(self.config.data_root) / "neural" / "event_tokens.jsonl"))
                self._segmenter_status = "restored"
            except Exception as exc:  # noqa: BLE001
                raise SubjectCognitionRecoveryError(
                    f"event segmenter state is corrupted: {exc}") from exc
        else:
            try:
                self.segmenter = EventSegmenter(
                    EventSlicer(self.precision),
                    journal=TokenJournal(
                        Path(self.config.data_root) / "neural" / "event_tokens.jsonl"))
                self._segmenter_status = "initialized"
            except Exception as exc:  # noqa: BLE001 - wiring fault, not state
                self.segmenter = None
                self._segmenter_status = "unavailable"
                self._diagnose("event_slicer", {
                    "kind": "segmenter_unavailable",
                    "error": f"{type(exc).__name__}: {exc}"})
        if not self._schema_growth_enabled:
            self.growth = None
            self._growth_status = "disabled"
            return
        growth_state = metadata.get("schema_growth")
        if growth_state is not None:
            try:
                self.growth = SchemaGrowth.from_dict(
                    growth_state, core=self.core, binding=self.binding,
                    precision=self.precision)
                self._growth_status = "restored"
            except Exception as exc:  # noqa: BLE001
                raise SubjectCognitionRecoveryError(
                    f"schema growth state is corrupted: {exc}") from exc
            return
        try:
            self.growth = SchemaGrowth(
                core=self.core, binding=self.binding, precision=self.precision)
            self._growth_status = "initialized"
        except Exception as exc:  # noqa: BLE001 - wiring fault, not state
            self.growth = None
            self._growth_status = "unavailable"
            self._diagnose("schema_growth", {
                "kind": "schema_growth_unavailable",
                "error": f"{type(exc).__name__}: {exc}"})

    def feed_segmenter(self, observation: ObservationFrame) -> None:
        """Fold one real frame into the segmenter (observation must continue).

        The segmenter observation and its token journal are the same-core
        current context / fact record and stay live under every mode; only the
        sealed-token hand-off into schema growth is a learned write and is
        gated inside :meth:`consume_growth`.
        """
        if self.segmenter is None:
            return
        try:
            result = self.segmenter.observe(
                observation.time_index, observation.values)
        except Exception as exc:  # noqa: BLE001
            self.segmenter = None
            self._segmenter_status = "degraded"
            self._diagnose("event_slicer", {
                "kind": "segmenter_degraded",
                "error": f"{type(exc).__name__}: {exc}"})
            return
        if result is not None and result.sealed_tokens and self.growth is not None:
            self.consume_growth(result.sealed_tokens)

    def consume_growth(self, tokens: Iterable[Any]) -> None:
        # Learned write (CRP tables, candidate proposals, quarantine, topology
        # mirrors): refused while the unified learning gate is off.
        if not self._learning_enabled:
            return
        try:
            for token in tokens:
                self.growth.consume(token)
        except Exception as exc:  # noqa: BLE001
            self.growth = None
            self._growth_status = "degraded"
            self._diagnose("schema_growth", {
                "kind": "schema_growth_degraded",
                "error": f"{type(exc).__name__}: {exc}"})

    # -- evidence pool -------------------------------------------------------
    def _load_evidence_pool(self) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        if not self._evidence_pool_path.exists():
            return entries
        try:
            with self._evidence_pool_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    required = {"stream_id", "time_index", "environment_id",
                                "evidence_ref", "action", "verification",
                                "before_values", "after_values"}
                    if required <= set(entry):
                        entries.append(entry)
        except OSError:
            return []
        if self._evidence_pool_limit is not None:
            entries = entries[-self._evidence_pool_limit:]
        return entries

    def _referenced_evidence_paths(self) -> tuple[Path, ...]:
        """Files referenced by durable evidence that must never be evicted.

        The live evidence pool itself and every episode the pool points at
        (``evidence_ref: episode:<id>``) are authoritative records.  The four
        first-level stores that the budget module historically treated as
        renewable are, in the real data root, exactly the authoritative /
        referenced set (frame artifacts referenced by events, episode
        manifests, the evidence pool and the durable archives); a production
        root currently has **no** proven rebuildable cache, so every one of
        them is declared protected.  A future genuinely derived cache can opt
        out by calling the meter directly with a narrower ``protected_stores``.
        """
        paths: list[Path] = [self._evidence_pool_path]
        episodes_root = Path(self.config.data_root) / "episodes"
        for entry in self.evidence_pool:
            ref = entry.get("evidence_ref")
            if isinstance(ref, str) and ref.startswith("episode:"):
                episode_id = ref.split(":", 1)[1]
                if episode_id:
                    paths.append(episodes_root / f"{episode_id}.json")
        return tuple(paths)

    def storage_meter(self) -> StorageMeter:
        state = self.core.read_state()
        now_tick = state.time_index if state is not None else 0
        return StorageMeter(
            self.config.resolve_storage_budget(), Path(self.config.data_root),
            value_fn=evidence_value_fn(now_tick=now_tick),
            protected_stores=EVICTABLE_STORES,
            protected_paths=self._referenced_evidence_paths(),
            references_complete=True)

    def append_evidence(
        self, *, episode: LearningEpisode, action_index: int | None,
        before_observation: ObservationFrame,
        after_observation: ObservationFrame, target_id: str,
        action_id: str | None = None, action_key: str | None = None,
        situation_facts: Mapping[str, object] | None = None,
        abstention: str | None = None,
        into_void: bool | None = None,
        binding_facts: Mapping[str, object] | None = None,
        task_frame_facts: Mapping[str, object] | None = None,
        timeline_facts: Mapping[str, object] | None = None,
        candidate_telemetry: Mapping[str, object] | None = None,
    ) -> bool:
        """Admit one completed cycle's evidence into the learning pool.

        Returns True when the entry was admitted to the pool (the durable
        append still handles its own OSError as before, leaving the accepted
        in-memory entry).  Returns False when the unified learning gate
        refused it: heldout experience must never enter the pool the Drive
        retrieves from, and the caller must not read a refusal as "stored".

        ``situation_facts`` / ``abstention`` / ``into_void`` are the body's **own
        declared** facts for this cycle, copied verbatim (see
        ``ProductionRuntime._declared_situation_facts`` /
        ``_declared_abstention_fact`` / ``_declared_into_void_fact``).  They are
        only written when the body really declared them: with none declared the
        entry is byte-for-byte the entry this method has always written (no key,
        no default, no inference).

        ``binding_facts`` is the **declared** "one verified exposure binds"
        path's per-cycle record for this cycle (read-only facts of the selection
        that produced this transition; see
        ``ProductionRuntime._verified_binding_pool_fact``).  It is written only
        when that path was declared: with no such declaration the entry is
        byte-for-byte the entry this method has always written.

        ``task_frame_facts`` is the §V declared frame alignment's per-item record
        for this cycle (the frame identity the task target was actually paired
        with, plus the pairing self-check; see
        ``ProductionRuntime._dn_append_evidence``).  It is written only when that
        declaration is present: with no such declaration the entry is
        byte-for-byte the entry this method has always written.

        ``candidate_telemetry`` is the §AO declared per-candidate telemetry for this
        cycle (schema ``drive-candidate-telemetry-fact-v1``: every candidate's
        already-computed error/disagreement/score/consequence-gate facts, the
        disagreement comparability record, and that candidate's own DN prediction on
        the declared dimensions; see
        ``ProductionRuntime._candidate_telemetry_pool_fact``).  It is written only
        when that declaration is present: with no such declaration the entry is
        byte-for-byte the entry this method has always written, and the record size
        is bounded by (candidates scored x fixed field count).

        ``timeline_facts`` is the §AD declared timeline's per-item record for this
        cycle (schema ``dn-timeline-fact-v1``: the position this transition takes
        on the timeline, the environment verifier's own three-valued verdict for
        it, the timeline position of the output that verdict actually judged, and
        the read-only object/tag facts; see
        ``ProductionRuntime._dn_timeline_pool_fact``).  It is written only when
        that declaration is present: with no such declaration the entry is
        byte-for-byte the entry this method has always written, and no new I/O is
        performed (it rides the existing pool append).
        """
        if not self._learning_enabled:
            return False
        entry = {
            "stream_id": before_observation.stream_id,
            "time_index": before_observation.time_index,
            "environment_id": before_observation.environment_id,
            "target_id": target_id,
            "evidence_ref": f"episode:{episode.episode_id}",
            # ``action_index`` is the core action-type ordinal (may be None when
            # the type is outside the declared domain).  ``action_id`` is the
            # exact parameter-level identity the Drive keys its gaps by.  They
            # are separate fields precisely so a bucket is never read as an
            # ordinal and an ordinal is never read as a parameter identity.
            "action": action_index,
            "action_id": action_id,
            # 声明的参数级动作身份键（`p:<64 hex>`）。修复链按它分组时，分组身份
            # 与补丁身份（核心预测记录的动作键）是同一个字符串；未使用身份键的
            # 运行里为 None，分组按序号（旧路径逐位不变）。
            "action_key": action_key,
            "action_schema": EVIDENCE_ACTION_SCHEMA,
            "verification": episode.verification_status,
            "before_values": dict(before_observation.values),
            "after_values": dict(after_observation.values),
        }
        if situation_facts is not None:
            # 身体**自己声明**的情境事实（逐字照抄；未声明时这个键不出现）。
            entry["situation_facts"] = dict(situation_facts)
        if abstention is not None:
            # 身体**自己声明**的弃答事实（逐字照抄；未声明时这个键不出现）。
            entry["abstention"] = str(abstention)
        if into_void is not None:
            # 身体**自己声明**的产出侧事实（逐字照抄；未声明时这个键不出现）。
            entry["produced_into_void"] = bool(into_void)
        if binding_facts is not None:
            # 声明的"一次暴露即绑定"路径的**逐周期事实**（§F/F1；只在声明时出现，
            # 有界、可复算：这一周期的题身份、非零项、绑定项最高的候选是否被提出 /
            # 被选中、没被选中时被哪一项盖过）。未声明这条路径时这个键不出现。
            entry["verified_binding"] = dict(binding_facts)
        if task_frame_facts is not None:
            # §V 帧对齐的**逐条事实**（只在声明 `--dn-task-frame-binding` 时出现）：
            # 这一条证据的**任务目标实际用的输入帧身份** + 配对自检（这一帧上的题面
            # /答案 vs 判定证据自己落账的题面/独立答案）。逐字照抄运行时从**环境自己
            # 的事实**里读到的值；未声明帧对齐时这个键不出现（旧根逐位不变）。
            entry["task_frame_binding"] = dict(task_frame_facts)
        if candidate_telemetry is not None:
            # §AO 逐候选遥测的**逐周期事实**（只在声明 `--drive-candidate-telemetry`
            # 时出现）：每个候选在选择那一刻已经算出的量（误差/分歧/分数/后果门事实/
            # 分歧可比带记录）与该候选自己的 DN 预测在声明两维上的取值。有界（候选数 ×
            # 固定字段数）；未声明时这个键不出现（旧根逐字节不变），也不新增任何 I/O。
            entry["candidate_telemetry"] = dict(candidate_telemetry)
        if timeline_facts is not None:
            # §AD 时间线的**逐条事实**（只在声明时间线时出现；schema
            # `dn-timeline-fact-v1`）：这一条转移在时间线上的位置、环境验证器自己
            # 的三值判定、这条判定**真正判的那条产出**的时间线序号，以及两个只读
            # 事实（对象 token / tag 尺寸）。逐字照抄运行时从**环境自己的事实**里
            # 读到的值；未声明时间线时这个键不出现（旧根逐位不变），也不新增任何
            # I/O（搭这一条既有追加）。
            entry["timeline_facts"] = dict(timeline_facts)
        self.evidence_pool.append(entry)
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
        try:
            if self._evidence_pool_limit is None:
                self.storage_meter().check(len(line.encode("utf-8")))
            with self._evidence_pool_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            if (self._evidence_pool_limit is not None
                    and len(self.evidence_pool) > self._evidence_pool_limit):
                self.evidence_pool = self.evidence_pool[-self._evidence_pool_limit:]
                with self._evidence_pool_path.open("w", encoding="utf-8") as handle:
                    for kept in self.evidence_pool:
                        handle.write(
                            json.dumps(kept, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError as exc:
            # **绝不静默**：内存条目照旧前进（与修复前逐位一致），但"耐久池到底
            # 写没写"从此有账可查。修复前这里是裸 ``pass``：运行环境的配置缺失
            # （例如 ``configs/storage_budget.json`` 读不到 ⇒ 存储预算解析失败）
            # 或磁盘错误会让整条耐久证据池**一条都不落盘**，而运行摘要里
            # ``evidence_pool_size`` 照旧增长 —— 看起来与"正常"一模一样（§G3 实测：
            # 639 个 episode、零条耐久池条目）。这里如实计数 + 留最后一条原因；
            # 第一次失败另发一条**一次性的**诊断事件（不按周期刷屏）。
            self._evidence_pool_write_failures += 1
            self._last_evidence_pool_write_error = (
                f"{type(exc).__name__}: {exc}")
            if self._evidence_pool_write_failures == 1:
                self._diagnose("subject_evidence_pool_write_failed", {
                    "status": "FAILED",
                    "path": str(self._evidence_pool_path),
                    "error": self._last_evidence_pool_write_error,
                    "note": ("the in-memory pool keeps advancing while nothing "
                             "reaches the disk; the durable pool is incomplete"),
                })
        else:
            self._evidence_pool_durable_writes += 1
        return True

    def evidence_pool_write_status(self) -> dict[str, Any]:
        """耐久证据池的写盘事实（只读；修复前这里**没有任何账**）。

        ``entries`` 是内存池条数，``durable_writes`` 是真正写进文件的条数。两者长期
        不等就说明"耐久池没落盘"——这是可以从运行摘要直接读出的事实，不再需要外部
        工具去数文件行数。
        """
        return {
            "entries": len(self.evidence_pool),
            "durable_writes": int(self._evidence_pool_durable_writes),
            "write_failures": int(self._evidence_pool_write_failures),
            "last_write_error": self._last_evidence_pool_write_error,
            "path": str(self._evidence_pool_path),
        }

    def evidence_view(self) -> tuple[Mapping[str, object], ...]:
        return tuple(self.evidence_pool)

    # -- topology binding ----------------------------------------------------
    def adopt_binding(
        self, binding: HypothesisBinding | None,
        graph: DigitalNeuronGraph | None,
    ) -> None:
        self.binding = binding
        self.binding_graph = graph

    def rollback_binding(self, snapshot: object) -> None:
        # Recovery, not learning acquisition: a failed cycle's discarded
        # writes are rolled back under every mode, including heldout.
        if self.binding is None or self.binding_graph is None:
            return
        try:
            restored = DigitalNeuronGraph.from_snapshot(snapshot)
        except Exception as exc:  # noqa: BLE001
            self._diagnose("topology_binding", {
                "kind": "binding_rollback_failed",
                "error": f"{type(exc).__name__}: {exc}"})
            return
        self.binding_graph = restored
        self.binding = HypothesisBinding(restored)
        self.save_binding_graph()

    def sync_binding_gaps(self) -> None:
        # Learned write (installs/grows DN nodes and persists graph.json):
        # refused while the unified learning gate is off.  The already
        # adopted binding graph itself is untouched by this gate.
        if not self._learning_enabled:
            return
        if self.binding is None:
            return
        hypotheses = self.core.read_hypotheses()
        if hypotheses is None:
            return
        grown_any = False
        seed_missing = False
        for member in hypotheses.members:
            if self.binding.node_id_of(member.hypothesis_id) is not None:
                continue
            provenance = member.parameters.get("_provenance") or {}
            repair_id = provenance.get("repair_id")
            if repair_id is not None:
                try:
                    self.binding.sync_candidate_grown(
                        child=member, repair_id=str(repair_id),
                        episode_ref=f"subject-checkpoint:{self._subject_generation()}")
                    grown_any = True
                except Exception as exc:  # noqa: BLE001
                    self._diagnose("topology_binding", {
                        "kind": "gap_fill_failed",
                        "hypothesis_id": member.hypothesis_id,
                        "error": f"{type(exc).__name__}: {exc}"})
            else:
                seed_missing = True
        if seed_missing:
            try:
                self.binding.sync_install(
                    hypotheses,
                    evidence_refs=(f"subject-generation:{self._subject_generation()}",))
            except Exception as exc:  # noqa: BLE001
                self._diagnose("topology_binding", {
                    "kind": "seed_install_failed",
                    "error": f"{type(exc).__name__}: {exc}"})
                return
        if grown_any or seed_missing:
            self.save_binding_graph()

    def save_binding_graph(self) -> None:
        if self.binding is None:
            return
        self._binding_graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.binding.save(self._binding_graph_path)

    def bind_candidate_growth(
        self, model: HypothesisModel, repair_id: str,
        episode: LearningEpisode, prediction_id: str,
    ) -> str:
        # Learned write (mirrors a grown candidate onto the DN topology):
        # refused while the unified learning gate is off, with the same
        # empty-note contract as a missing binding.
        if not self._learning_enabled or self.binding is None:
            return ""
        try:
            node_id = self.binding.sync_candidate_grown(
                child=model, repair_id=repair_id,
                episode_ref=f"episode:{episode.episode_id}",
                prediction_ref=prediction_id)
            self.save_binding_graph()
            return f"; topology node {node_id}"
        except Exception as exc:  # noqa: BLE001
            self._diagnose("topology_binding", {
                "kind": "candidate_binding_failed",
                "hypothesis_id": model.hypothesis_id,
                "repair_id": repair_id,
                "error": f"{type(exc).__name__}: {exc}"})
            return ""

    # -- autonomous drive ----------------------------------------------------
    def _restore_drive_graph(self) -> tuple[str, DigitalNeuronGraph | None]:
        if not self._drive_graph_path.exists():
            return "missing", None
        try:
            graph = DigitalNeuronGraph.restore(self._drive_graph_path)
        except Exception as exc:  # noqa: BLE001
            raise SubjectCognitionRecoveryError(
                f"drive state graph exists but is corrupted: {exc}") from exc
        legacy = [
            node for node in graph.nodes
            if DRIVE_MARKER in node.evidence_refs
            and node.lifecycle != "RETIRED"
            and len(node.latent_state) == LEGACY_STATE_WIDTH
        ]
        if legacy:
            # The pre-unification revision merged all parameter values into 16
            # hash buckets.  That history cannot be upgraded losslessly and must
            # not be silently reinterpreted or zeroed; refuse before any write.
            raise SubjectCognitionRecoveryError(
                "legacy 800-value hash-bucket drive state cannot be upgraded "
                "losslessly to parameter identities; refusing before any write")
        return "restored", graph

    def create_drive(self, coordinator: Any, **drive_kwargs: object) -> DriveSelector:
        with self._lock:
            if self.drive_graph is None:
                self.drive_graph = DigitalNeuronGraph(subject_id="xiaomeng-subject")
            selector = DriveSelector(
                coordinator, self.drive_graph, self.precision,
                save_topology=self.save_drive_graph, **drive_kwargs)
            self.drive = selector
            return selector

    def adopt_drive(self, drive: DriveSelector | None) -> None:
        self.drive = drive

    def save_drive_graph(self) -> None:
        with self._lock:
            if self.drive_graph is None:
                return
            self._drive_graph_path.parent.mkdir(parents=True, exist_ok=True)
            self.drive_graph.save(self._drive_graph_path)

    def drive_state_node_id(self) -> str | None:
        if self.drive_graph is None:
            return None
        live = [node for node in self.drive_graph.nodes
                if DRIVE_MARKER in node.evidence_refs
                and node.lifecycle != "RETIRED"]
        if not live:
            return None
        return max(live, key=lambda node: node.created_revision).node_id

    def restore_drive_snapshot(self, snapshot: object) -> bool:
        """Roll the drive graph back and rebind the live selector to it.

        Replacing only ``self.drive_graph`` would leave the live ``DriveSelector``
        writing into the discarded graph while :meth:`save_drive_graph` saves the
        restored one: every revision committed after the rollback would be an
        orphan and silently lost.  The selector is therefore rebuilt over the
        restored graph with its existing configuration, so its next ``persist()``
        and the next durable save agree on one graph.  A failed rebuild returns
        False (fail closed) instead of claiming a restored drive.

        TODO(subject): give ``DriveSelector`` a public ``rebind_graph`` method so
        this reconstruction does not read its private calibration fields.
        """
        try:
            restored = DigitalNeuronGraph.from_snapshot(snapshot)
        except Exception:  # noqa: BLE001
            return False
        self.drive_graph = restored
        drive = self.drive
        if drive is None:
            return True
        try:
            rebuilt = DriveSelector(
                drive._coordinator, restored, self.precision,
                fatigue_growth=drive._growth, fatigue_cap_ticks=drive._cap,
                w_error=drive._w_error, w_disagreement=drive._w_dis,
                w_gap=drive._w_gap, save_topology=self.save_drive_graph)
        except Exception as exc:  # noqa: BLE001 - fail closed, do not claim success
            self._diagnose("drive", {
                "kind": "drive_rebind_failed",
                "error": f"{type(exc).__name__}: {exc}"})
            return False
        self.drive = rebuilt
        return True

    # -- checkpoint ----------------------------------------------------------
    def checkpoint_fragment(self) -> dict[str, Any]:
        fragment: dict[str, Any] = {"precision": self.precision.to_dict()}
        if self.segmenter is not None:
            fragment["event_segmenter"] = self.segmenter.to_dict()
        if self.growth is not None:
            fragment["schema_growth"] = self.growth.to_dict()
        return fragment
