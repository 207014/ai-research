"""Source/design gate for the single Brain3 project.

The guard has one job: bind the active source tree, the single design document
and the single project table. Model weights are mutable training state and are
never versioned by this lock; the current checkpoint is validated by identity
and structure, not by a frozen SHA.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "ARCHITECTURE_LOCK.json"
DESIGN = ROOT / "docs" / "BRAIN3_ARCHITECTURE.md"
PROJECT_TABLE = ROOT / "docs" / "PROJECT_ROADMAP.md"
TRAINING_DESIGN = ROOT / "docs" / "UNIFIED_TRAINING_PLAN.md"
CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"
PLAN = ROOT / "experiments" / "pretraining" / "plan.json"


def sha(path: Path) -> str:
    # Source/design files are text. Windows CRLF and Linux LF represent the
    # same source contract; model/corpus/tokenizer hashes remain byte-exact in
    # their own writers. This avoids migration locks depending on Git's EOL.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def active_sources() -> dict[str, str]:
    files = (sorted((ROOT / "brain3").rglob("*.py"))
             + sorted((ROOT / "tools").rglob("*.py"))
             + [ROOT / "train_current.ps1"])
    result = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        result[path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def active_documents() -> dict[str, str]:
    result = {}
    for path in (DESIGN, PROJECT_TABLE, TRAINING_DESIGN):
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8")
        if len(text) < 1000:
            raise RuntimeError(f"authoritative document is unexpectedly incomplete: {path}")
        result[path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def current_model() -> dict:
    from .learning_stages import LearningStage, validate_checkpoint_contract

    checkpoints = sorted((ROOT / "checkpoints").glob("*.pt"))
    if checkpoints != [CHECKPOINT]:
        raise RuntimeError("checkpoints/ must contain exactly one model: brain3.pt")
    cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(cp.get("extra"))
    progress = (cp.get("extra") or {}).get("clean_pretraining") or {}
    model = {
        "checkpoint": "checkpoints/brain3.pt",
        "model_class": "brain3.block_lm.Brain3BlockLM",
        "runtime_class": "brain3.continuous.Brain3Runtime",
        "dim": int(cp["config"]["dim"]),
        "global_step": int(cp["global_step"]),
        "learning_stage": stage.value,
        "cursor": int(progress.get("cursor", 0)),
        "plan_identity": progress.get("plan_identity"),
    }
    # experiments/pretraining/plan.json owns the Foundation course only. Once
    # the checkpoint has advanced to a later stage, its current trainer owns
    # that stage's data/optimizer contract; an obsolete Foundation plan cannot
    # invalidate a legitimate posttraining checkpoint.
    if stage is LearningStage.FOUNDATION_PRETRAINING and PLAN.is_file():
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if Path(plan["checkpoint"]).resolve() != CHECKPOINT.resolve():
            raise RuntimeError("training plan does not point to the unique brain3.pt")
        if plan.get("identity") != model["plan_identity"]:
            progress = (cp.get("extra") or {}).get("clean_pretraining") or {}
            confirmation = (cp.get("extra") or {}).get("pretraining_confirmation") or {}
            normal_handoff = (
                progress.get("status") in ("course_complete", "course_retired")
                and confirmation.get("capability_guard_passed") is True
            )
            recovery_handoff = (
                plan.get("course_mode") == "capability_recovery"
                and plan.get("recovery_competencies")
                and (
                    (progress.get("status") == "complete_confirmation_guard_failed"
                     and confirmation.get("capability_guard_passed") is False)
                    or (
                        progress.get("status") == "structural_recovery_handoff"
                        and plan.get("recovery_event_identity")
                        == progress.get("structural_recovery_event_identity")
                    )
                )
            )
            legitimate_handoff = (
                (normal_handoff or recovery_handoff)
                and plan.get("predecessor_plan_identity") == model["plan_identity"]
                and plan.get("predecessor_corpus_id") == progress.get("corpus_id")
            )
            for journal_name, event_key in (
                ('dynamics_repair_transaction.json', 'dynamics_repair'),
                ('context_growth_transaction.json', 'context_growth'),
            ):
                repair_journal = PLAN.parent / journal_name
                if legitimate_handoff or not repair_journal.is_file():
                    continue
                transaction = json.loads(repair_journal.read_text(encoding="utf-8"))
                repair_event = ((cp.get("extra") or {}).get(event_key) or [{}])[-1]
                successor = transaction.get("plan") or {}
                legitimate_handoff = (
                    transaction.get("status") == "prepared"
                    and successor.get("identity") == model["plan_identity"]
                    and successor.get("predecessor_plan_identity") == plan.get("identity")
                    and transaction.get("event_identity") == repair_event.get("identity")
                    and (transaction.get("result") or {}).get("global_step") == model["global_step"]
                )
            if not legitimate_handoff:
                raise RuntimeError("training plan identity disagrees with current checkpoint")
    return model


def snapshot(*, checkpoint_verified: bool = False) -> dict:
    return {
        "schema": "brain3-architecture-lock",
        "text_hash_contract": "sha256-lf-normalized",
        "scope": ("sources_documents_checkpoint" if checkpoint_verified
                  else "sources_documents"),
        "checkpoint_verified": bool(checkpoint_verified),
        # Neither architecture command runs a GPU probe or grants training
        # admission. Those gates retain their own explicit evidence.
        "hardware_verified": False,
        "training_admitted": False,
        "sealed_at": datetime.datetime.now().astimezone().isoformat(),
        "sources": active_sources(),
        "documents": active_documents(),
    }


def load_lock() -> dict:
    if not LOCK.is_file():
        raise RuntimeError("architecture lock is missing; seal after source/design review")
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    if data.get("schema") != "brain3-architecture-lock":
        raise RuntimeError("architecture lock schema mismatch")
    return data


def _check_source_contract() -> None:
    lock = load_lock()
    if lock.get("text_hash_contract") != "sha256-lf-normalized":
        raise RuntimeError("architecture lock text hash contract mismatch")
    if lock.get("sources") != active_sources():
        raise RuntimeError("active source changed after architecture seal")
    if lock.get("documents") != active_documents():
        raise RuntimeError("design/project table changed after architecture seal")


def check_sources() -> dict:
    """Check exactly the sealed text contract, without inspecting a model."""
    _check_source_contract()
    result = {"status": "ARCHITECTURE_SOURCES_SYNC_OK",
              "scope": "sources_documents", "checkpoint_verified": False,
              "hardware_verified": False, "training_admitted": False}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def check() -> dict:
    _check_source_contract()
    current_model()
    result = {"status": "ARCHITECTURE_SYNC_OK",
              "scope": "sources_documents_checkpoint", "checkpoint_verified": True,
              "hardware_verified": False, "training_admitted": False}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def _write_lock(data: dict) -> None:
    temp = LOCK.with_suffix(".json.tmp")
    if temp.exists():
        raise FileExistsError(temp)
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, LOCK)


def seal_sources() -> dict:
    """Seal source and authoritative documents while model gates stay pending."""
    _write_lock(snapshot(checkpoint_verified=False))
    return check_sources()


def seal() -> dict:
    # Keep the existing formal prerequisite: a source-only lock must never
    # make a missing or mismatched current checkpoint pass this command.
    current_model()
    _write_lock(snapshot(checkpoint_verified=True))
    return check()


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--seal", action="store_true")
    group.add_argument("--check-sources", action="store_true")
    group.add_argument("--seal-sources", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.seal:
        seal()
    elif args.check_sources:
        check_sources()
    else:
        seal_sources()


if __name__ == "__main__":
    main()
