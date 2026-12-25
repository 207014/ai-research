"""Explicit, evidence-bound promotion of the one Brain3 checkpoint.

Stage promotion is deliberately NOT an automatic trainer side effect.  A caller
must present a graduation receipt, bind the one persistent-memory store, and
then atomically rewrite only the checkpoint metadata.  Model/optimizer/RNG and
training position are inherited unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from .checkpoint import save_ckpt
from .learning_stages import (
    LearningStage,
    promote_checkpoint_stage,
    validate_checkpoint_contract,
)
from .persistent_memory import PersistentMemoryStore


GRADUATION_SCHEMA = "brain3-foundation-graduation-evidence/v1"
PROMOTION_SCHEMA = "brain3-stage-promotion/v1"


from .hashing import sha256_file as _sha256


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def validate_foundation_graduation_evidence(
    evidence_path: str | Path,
    checkpoint: dict[str, Any],
) -> dict[str, Any]:
    """Validate provenance/approval without inventing scientific thresholds.

    The project intentionally has no magic aggregate score that can graduate
    Foundation.  This function therefore checks that an explicit PASS decision
    is tied to this exact checkpoint and to immutable evaluation artifacts.  It
    never derives PASS from PPL or an arbitrary accuracy threshold.
    """
    path = Path(evidence_path).resolve()
    evidence = _load_json(path)
    if evidence.get("schema") != GRADUATION_SCHEMA:
        raise ValueError("foundation graduation evidence schema mismatch")
    if evidence.get("decision") != "pass":
        raise RuntimeError("Foundation graduation evidence does not approve promotion")
    if evidence.get("owner_approved") is not True:
        raise RuntimeError("Foundation promotion requires explicit owner approval")
    if int(evidence.get("checkpoint_step", -1)) != int(checkpoint["global_step"]):
        raise RuntimeError("graduation evidence belongs to a different checkpoint step")
    if int(evidence.get("seen_tokens", -1)) != int(checkpoint["seen_tokens"]):
        raise RuntimeError("graduation evidence belongs to different seen-token state")

    evaluations = evidence.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("graduation evidence must cite immutable evaluation artifacts")
    checked: list[dict[str, Any]] = []
    for item in evaluations:
        if not isinstance(item, dict) or not item.get("kind") or not item.get("path"):
            raise ValueError("each graduation evaluation needs kind/path/sha256")
        expected = str(item.get("sha256") or "")
        if len(expected) != 64:
            raise ValueError("each graduation evaluation needs a full SHA-256")
        artifact = Path(item["path"])
        if not artifact.is_absolute():
            artifact = (path.parent / artifact).resolve()
        if not artifact.is_file():
            raise FileNotFoundError(artifact)
        actual = _sha256(artifact)
        if actual != expected:
            raise RuntimeError(f"graduation evidence artifact changed: {artifact}")
        checked.append({"kind": str(item["kind"]), "path": str(artifact), "sha256": actual})

    # Controlled competency is mandatory because §7.0 explicitly forbids raw
    # next-token PPL from being the sole graduation authority.
    kinds = {row["kind"] for row in checked}
    if "foundation_controlled_competency" not in kinds:
        raise RuntimeError("graduation evidence must include controlled competency evidence")
    if not ({"heldout_language", "clean_language"} & kinds):
        raise RuntimeError("graduation evidence must include independent held-out language evidence")
    return {**evidence, "verified_evaluations": checked, "evidence_sha256": _sha256(path)}


def promote_foundation_checkpoint_to_memory(
    checkpoint_path: str | Path,
    evidence_path: str | Path,
    memory_store_path: str | Path,
    *,
    create_memory_store: bool = False,
) -> dict[str, Any]:
    """Atomically promote Foundation -> Memory while preserving all learned state."""
    checkpoint_path = Path(checkpoint_path).resolve()
    store_path = Path(memory_store_path).resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    current = validate_checkpoint_contract(checkpoint.get("extra"))
    if current is not LearningStage.FOUNDATION_PRETRAINING:
        raise RuntimeError(
            f"Foundation->Memory promotion requires foundation checkpoint, got {current.value}")

    progress = ((checkpoint.get("extra") or {}).get("clean_pretraining") or {})
    if progress.get("status") not in ("course_complete", "course_retired"):
        raise RuntimeError("Foundation promotion requires a terminal current course checkpoint")

    evidence = validate_foundation_graduation_evidence(evidence_path, checkpoint)
    with PersistentMemoryStore(store_path, create=create_memory_store) as store:
        if store.latest_version != 0:
            raise RuntimeError("Foundation->Memory must bind a version-0 memory store")
        open_tx = store.connection.execute(
            "SELECT transaction_id FROM transactions WHERE status='open' LIMIT 1"
        ).fetchone()
        if open_tx is not None:
            raise RuntimeError("cannot promote while the memory store has an open transaction")
        reference = store.checkpoint_reference()

    previous_extra = dict(checkpoint.get("extra") or {})
    promotion_evidence = {
        "schema": GRADUATION_SCHEMA,
        "decision": "pass",
        "owner_approved": True,
        "checkpoint_step": int(checkpoint["global_step"]),
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "evidence_sha256": evidence["evidence_sha256"],
        "evaluations": evidence["verified_evaluations"],
    }
    checkpoint["extra"] = promote_checkpoint_stage(
        previous_extra,
        LearningStage.MEMORY_PRETRAINING,
        evidence=promotion_evidence,
        persistent_memory=reference,
    )
    # No model/optimizer/RNG/cursor field is reconstructed or touched here.
    save_ckpt(checkpoint, str(checkpoint_path), stream_tensors=True)
    result = {
        "schema": PROMOTION_SCHEMA,
        "from": LearningStage.FOUNDATION_PRETRAINING.value,
        "to": LearningStage.MEMORY_PRETRAINING.value,
        "global_step": int(checkpoint["global_step"]),
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "memory": reference,
        "graduation_evidence_sha256": evidence["evidence_sha256"],
        "weights_optimizer_rng_cursor_unchanged": True,
    }
    receipt = checkpoint_path.with_suffix(checkpoint_path.suffix + ".stage-promotion.json")
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


MEMORY_ACCEPTANCE_SCHEMA = "brain3-memory-stage-acceptance/v1"


def validate_memory_acceptance_evidence(
    evidence_path: str | Path,
    checkpoint: dict[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Validate the memory acceptance receipt against this exact checkpoint."""
    path = Path(evidence_path).resolve()
    evidence = _load_json(path)
    if evidence.get("schema") != MEMORY_ACCEPTANCE_SCHEMA:
        raise ValueError("memory acceptance evidence schema mismatch")
    if evidence.get("passed") is not True:
        raise RuntimeError("memory acceptance evidence did not pass")
    used_splits = []
    for split in ("development", "confirmation"):
        entry = (evidence.get("splits") or {}).get(split) or {}
        checks = entry.get("checks") or {}
        if not checks or not all(bool(value) for value in checks.values()):
            raise RuntimeError(f"memory acceptance split did not pass: {split}")
        used_splits.append(split)
    expected_sha = str(evidence.get("checkpoint_sha256") or "")
    actual_sha = _sha256(Path(checkpoint_path))
    if len(expected_sha) != 64 or expected_sha != actual_sha:
        raise RuntimeError("memory acceptance evidence belongs to different weights")
    if int(evidence.get("checkpoint_step", -1)) != int(checkpoint["global_step"]):
        raise RuntimeError("memory acceptance evidence belongs to a different step")
    if int(evidence.get("seen_tokens", -1)) != int(checkpoint["seen_tokens"]):
        raise RuntimeError("memory acceptance evidence belongs to a different token count")
    return {**evidence, "verified_splits": used_splits,
            "evidence_sha256": _sha256(path), "checkpoint_sha256": actual_sha}


def promote_memory_checkpoint_to_dialogue(
    checkpoint_path: str | Path,
    acceptance_path: str | Path,
) -> dict[str, Any]:
    """Atomically upgrade Memory -> Dialogue after a passing acceptance receipt."""
    from .checkpoint import archive_checkpoint

    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    current = validate_checkpoint_contract(checkpoint.get("extra"))
    if current is not LearningStage.MEMORY_PRETRAINING:
        raise RuntimeError(
            f"Memory->Dialogue promotion requires a memory checkpoint, got {current.value}")
    evidence = validate_memory_acceptance_evidence(
        acceptance_path, checkpoint, checkpoint_path)
    step = int(checkpoint["global_step"])
    archive_checkpoint(checkpoint_path, label=f"memory_final_{step:09d}",
                       archive_dir=checkpoint_path.parent / "archive")
    previous_extra = dict(checkpoint.get("extra") or {})
    reference = previous_extra.get("persistent_memory") or {}
    if not reference.get("store_uuid"):
        raise RuntimeError("memory checkpoint lost its persistent-memory identity")
    promotion_evidence = {
        "schema": MEMORY_ACCEPTANCE_SCHEMA,
        "decision": "pass",
        "checkpoint_sha256": evidence["checkpoint_sha256"],
        "evidence_sha256": evidence["evidence_sha256"],
        "splits_passed": evidence["verified_splits"],
    }
    checkpoint["extra"] = promote_checkpoint_stage(
        previous_extra,
        LearningStage.DIALOGUE_POSTTRAINING,
        evidence=promotion_evidence,
        persistent_memory=reference,
    )
    save_ckpt(checkpoint, str(checkpoint_path), stream_tensors=True)
    result = {
        "schema": PROMOTION_SCHEMA,
        "from": LearningStage.MEMORY_PRETRAINING.value,
        "to": LearningStage.DIALOGUE_POSTTRAINING.value,
        "global_step": step,
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "memory": reference,
        "memory_acceptance_evidence_sha256": evidence["evidence_sha256"],
        "checkpoint_sha256_before_promotion": evidence["checkpoint_sha256"],
        "weights_optimizer_rng_cursor_unchanged": True,
    }
    receipt = checkpoint_path.with_suffix(checkpoint_path.suffix + ".stage-promotion.json")
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    return result



__all__ = [
    "GRADUATION_SCHEMA",
    "PROMOTION_SCHEMA",
    "validate_foundation_graduation_evidence",
    "promote_foundation_checkpoint_to_memory",
    "MEMORY_ACCEPTANCE_SCHEMA",
    "validate_memory_acceptance_evidence",
    "promote_memory_checkpoint_to_dialogue",
]
