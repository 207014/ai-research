"""Authoritative Brain3 capability/stage contract.

Capability code may exist before it is trained, but no caller may activate an
ability before the checkpoint has legitimately reached the corresponding stage.
The project has one continuous cognitive body and one monotonic latest state.
There are no learning-stage branches and no alternate official versions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class LearningStage(str, Enum):
    FOUNDATION_PRETRAINING = "foundation_pretraining"
    MEMORY_PRETRAINING = "memory_pretraining"
    DIALOGUE_POSTTRAINING = "dialogue_posttraining"
    REASONING_POSTTRAINING = "reasoning_posttraining"
    EXPERIENCE_POSTTRAINING = "experience_posttraining"
    STRUCTURAL_POSTTRAINING = "structural_posttraining"
    AUTONOMOUS_LEARNING = "autonomous_learning"


@dataclass(frozen=True)
class StageCapabilities:
    offline_evidence_ingest: bool
    persistent_memory_read: bool
    teacher_forced_memory_commit: bool
    learned_memory_ranking: bool
    autonomous_read_skip: bool
    autonomous_write_skip: bool
    source_revision_actions: bool
    deep_reasoning_training: bool
    learned_compute_budget: bool
    knowledge_node_edge_learning: bool
    graph_split_merge_rewire: bool
    delayed_policy_credit: bool
    autonomous_self_directed_learning: bool
    dialogue_behavior_training: bool


_CAPABILITIES: dict[LearningStage, StageCapabilities] = {
    LearningStage.FOUNDATION_PRETRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=False,
        teacher_forced_memory_commit=False,
        learned_memory_ranking=False,
        autonomous_read_skip=False,
        autonomous_write_skip=False,
        source_revision_actions=False,
        deep_reasoning_training=False,
        learned_compute_budget=False,
        knowledge_node_edge_learning=False,
        graph_split_merge_rewire=False,
        delayed_policy_credit=False,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=False,
    ),
    LearningStage.MEMORY_PRETRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=False,
        autonomous_write_skip=False,
        source_revision_actions=False,
        deep_reasoning_training=False,
        learned_compute_budget=False,
        knowledge_node_edge_learning=False,
        graph_split_merge_rewire=False,
        delayed_policy_credit=False,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=False,
    ),
    LearningStage.DIALOGUE_POSTTRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=False,
        autonomous_write_skip=False,
        source_revision_actions=False,
        deep_reasoning_training=False,
        learned_compute_budget=False,
        knowledge_node_edge_learning=False,
        graph_split_merge_rewire=False,
        delayed_policy_credit=False,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=True,
    ),
    LearningStage.REASONING_POSTTRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=False,
        autonomous_write_skip=False,
        source_revision_actions=False,
        deep_reasoning_training=True,
        learned_compute_budget=True,
        knowledge_node_edge_learning=False,
        graph_split_merge_rewire=False,
        delayed_policy_credit=False,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=True,
    ),
    LearningStage.EXPERIENCE_POSTTRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=True,
        autonomous_write_skip=True,
        source_revision_actions=True,
        deep_reasoning_training=True,
        learned_compute_budget=True,
        knowledge_node_edge_learning=True,
        graph_split_merge_rewire=False,
        delayed_policy_credit=True,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=True,
    ),
    LearningStage.STRUCTURAL_POSTTRAINING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=True,
        autonomous_write_skip=True,
        source_revision_actions=True,
        deep_reasoning_training=True,
        learned_compute_budget=True,
        knowledge_node_edge_learning=True,
        graph_split_merge_rewire=True,
        delayed_policy_credit=True,
        autonomous_self_directed_learning=False,
        dialogue_behavior_training=True,
    ),
    LearningStage.AUTONOMOUS_LEARNING: StageCapabilities(
        offline_evidence_ingest=True,
        persistent_memory_read=True,
        teacher_forced_memory_commit=True,
        learned_memory_ranking=True,
        autonomous_read_skip=True,
        autonomous_write_skip=True,
        source_revision_actions=True,
        deep_reasoning_training=True,
        learned_compute_budget=True,
        knowledge_node_edge_learning=True,
        graph_split_merge_rewire=True,
        delayed_policy_credit=True,
        autonomous_self_directed_learning=True,
        dialogue_behavior_training=True,
    ),
}

_ORDER = tuple(LearningStage)


def capabilities(stage: LearningStage | str) -> StageCapabilities:
    return _CAPABILITIES[LearningStage(stage)]


def stage_index(stage: LearningStage | str) -> int:
    return _ORDER.index(LearningStage(stage))


def may_promote(current: LearningStage | str, target: LearningStage | str) -> bool:
    """Only the next stage can replace the current stage."""
    return stage_index(target) == stage_index(current) + 1


def require(stage: LearningStage | str, capability: str) -> None:
    caps = capabilities(stage)
    if not hasattr(caps, capability):
        raise ValueError(f"unknown Brain3 capability: {capability}")
    if not bool(getattr(caps, capability)):
        raise RuntimeError(
            f"{capability} is disabled during {LearningStage(stage).value}; "
            "complete the preceding training stage instead of bypassing the gate"
        )


def checkpoint_stage(extra: dict[str, Any] | None) -> LearningStage:
    """Historical checkpoints predate later abilities, so missing means foundation."""
    raw = (extra or {}).get("learning_stage")
    return LearningStage.FOUNDATION_PRETRAINING if raw is None else LearningStage(raw)


def stage_record(stage: LearningStage | str) -> dict[str, Any]:
    value = LearningStage(stage)
    return {
        "learning_stage": value.value,
        "capabilities": asdict(capabilities(value)),
    }


def validate_checkpoint_contract(extra: dict[str, Any] | None) -> LearningStage:
    """Validate the checkpoint's single current stage and persistent-memory identity.

    Foundation must not bind readable persistent memory. Memory-pretraining and
    every later stage bind exactly one store UUID and one monotonically advancing
    `latest_version`. `transaction_id` is only a crash-recovery receipt for the
    single accepted staging transaction that produced that latest checkpoint; it
    is not a branch selector.
    """
    payload = dict(extra or {})
    stage = checkpoint_stage(payload)
    expected = asdict(capabilities(stage))
    saved = payload.get("capabilities")
    if saved is not None and saved != expected:
        # Checkpoints written before 2026-10-20 predate the dialogue stage's
        # extra capability bit; their snapshot is an exact snapshot of the
        # authoritative record minus that one new field.  Anything else is a
        # real disagreement and must fail closed.
        legacy = dict(expected)
        legacy.pop("dialogue_behavior_training", None)
        legacy_ok = (
            saved == legacy
            and stage in (LearningStage.FOUNDATION_PRETRAINING,
                          LearningStage.MEMORY_PRETRAINING)
        )
        if not legacy_ok:
            raise ValueError(
                "checkpoint capability snapshot disagrees with authoritative learning stage")

    memory = payload.get("persistent_memory")
    if stage is LearningStage.FOUNDATION_PRETRAINING:
        if memory is not None:
            raise ValueError(
                "foundation checkpoint must not bind model-readable persistent memory")
        return stage

    if not isinstance(memory, dict):
        raise ValueError(f"{stage.value} checkpoint requires a persistent-memory reference")
    required = {"schema", "store_uuid", "latest_version"}
    if set(memory) < required:
        raise ValueError("persistent-memory checkpoint reference is incomplete")
    if not memory["schema"] or not memory["store_uuid"]:
        raise ValueError("persistent-memory checkpoint reference has empty identity")
    version = memory["latest_version"]
    if type(version) is not int or version < 0:
        raise ValueError("persistent-memory latest_version must be a nonnegative integer")
    transaction_id = memory.get("transaction_id")
    if transaction_id is not None and (
            not isinstance(transaction_id, str) or not transaction_id):
        raise ValueError("persistent-memory transaction_id must be None or a nonempty string")
    return stage


def stamp_stage(
    extra: dict[str, Any] | None,
    stage: LearningStage | str,
    *,
    persistent_memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stamp the already-authorized current stage; this does not promote it."""
    value = LearningStage(stage)
    out = dict(extra or {})
    out.update(stage_record(value))
    if persistent_memory is None:
        out.pop("persistent_memory", None)
    else:
        out["persistent_memory"] = dict(persistent_memory)
    validate_checkpoint_contract(out)
    return out


def promote_checkpoint_stage(
    extra: dict[str, Any] | None,
    target: LearningStage | str,
    *,
    evidence: dict[str, Any],
    persistent_memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replace the current stage with exactly its next stage after real evidence."""
    current = validate_checkpoint_contract(extra)
    target = LearningStage(target)
    if not may_promote(current, target):
        raise ValueError(
            f"illegal Brain3 stage transition {current.value!r} -> {target.value!r}")
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("stage promotion requires nonempty passive evaluation evidence")
    out = stamp_stage(extra, target, persistent_memory=persistent_memory)
    history = list((extra or {}).get("stage_history") or ())
    history.append({
        "from": current.value,
        "to": target.value,
        "evidence": dict(evidence),
    })
    out["stage_history"] = history
    return out


__all__ = [
    "LearningStage", "StageCapabilities", "capabilities", "stage_index",
    "may_promote", "require", "checkpoint_stage", "stage_record",
    "validate_checkpoint_contract", "stamp_stage", "promote_checkpoint_stage",
]
