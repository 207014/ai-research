"""Author the next Foundation course plan, with contrastive binding switched on.

Why a tool and not a hand-edited JSON
-------------------------------------

A course is immutable by design.  `train_segment` refuses to resume under a new
identity unless the *previous* course reached a terminal state -- completed and
`capability_guard_passed`, or one of the three recorded handoff states -- and
unless the new plan names that predecessor's identity and corpus id.  So the
seam where a new training method may be introduced is a course boundary, and the
boundary is decided by a guard, not by whoever is typing.

That makes the plan a derived object with a rule attached, which is exactly the
kind of thing a hand-edited file gets wrong.  The four things this computes and
a person would otherwise have to:

* a **fresh 64-hex identity**, because reusing the predecessor's would make the
  resume look like an exact continuation and be rejected for the wrong reason --
  or worse, accepted as one;
* **`predecessor_plan_identity` / `predecessor_corpus_id`** copied from the
  predecessor, because the resume check compares them against what the checkpoint
  actually recorded;
* **the mode**, which is not free: `capability_recovery` is the only mode allowed
  to inherit a failed guard, and `validate_plan` additionally refuses any
  non-recovery course whose `language_ratio` is below 4.  So switching out of a
  recovery course silently forces 4:1;
* **`contrastive_binding`**, which also changes `foundation_objective_identity`,
  so a course with binding and one without can never have their learning-rate
  evidence compared as if they described the same objective.

What it refuses to do
---------------------

It will not invent a mode the guard would not permit, and it will not write a
plan whose predecessor does not match.  If the predecessor is still `running`,
this stops and says so rather than producing a plan that would be rejected at
startup -- a rejected plan is cheap, but a plan that starts and then trips the
guard mid-save is not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.pretraining_policy import validate_plan  # noqa: E402

WORK = ROOT / "experiments" / "pretraining"
PLAN = WORK / "plan.json"

#: States a predecessor may be in and still hand off to a new course.
COMPLETED = ("course_complete", "course_retired")
FAILED_GUARD = ("complete_confirmation_guard_failed",)
RECOVERY_HANDOFF = ("structural_recovery_handoff", "dynamics_repair_handoff")

#: The binding cadence.  Half the reasoning slots, all 79 rows, 2 ticks -- the
#: depth at which `query` first enters the graph and the measured peak.
#:
#: `supply` is `unbounded`, and that is the whole reason this block changed.
#: Course 27 ran the frozen seventy-nine and measured 1.0000 on them against
#: 0.1538 on unseen items (chance 0.2628, margin -1.93): a finite set is learnable
#: by heart, so while the supply is finite the gradient only flows towards
#: remembering.  Authoring a *new* course on the frozen set would be authoring
#: the same experiment again, so the default is now the unbounded stream.  The
#: frozen value stays reachable through `--binding-supply` for the one case that
#: needs it, which is deliberately re-running the finite measurement.
BINDING_DEFAULTS = {
    "every_n_reasoning_steps": 2,
    "rows": 79,
    "ticks": 2,
    "loss_weight": 1.0,
    "supply": "unbounded",
}

#: Keys that only a recovery course may carry.  Dropping them is what makes a
#: foundation-mode plan legal, and `validate_plan` rejects a plan that keeps them.
#: `cognitive_gate_control` belongs here too -- the first version of this list
#: omitted it, so authoring a foundation course failed validation with "cognitive
#: gate control is reserved for structural capability recovery", and the probe
#: over every predecessor state is what turned that up.
RECOVERY_ONLY = (
    "cognitive_gate_start", "cognitive_gate_control",
    "recovery_event_identity", "recovery_competencies",
    "last_full_exposure",
)

#: Predecessor states this tool cannot author a successor for, because the
#: successor has to echo an identity that lives in the *checkpoint*, not in the
#: plan: `train_segment` compares `recovery_event_identity` against
#: `past["structural_recovery_event_identity"]`.  Refusing here is better than
#: emitting a plan that starts and is then rejected mid-save.
NEEDS_CHECKPOINT_IDENTITY = ("structural_recovery_handoff", "dynamics_repair_handoff")


def status_from_checkpoint(path) -> str:
    """The predecessor's terminal status, as the checkpoint actually recorded it.

    This is the authoritative one.  `brain3/pretraining.py` writes the status
    into the checkpoint's `extra["clean_pretraining"]`; it never rewrites
    `plan.json`, so a plan file read after a course finishes still says
    `"status": "running"`.

    That is not a cosmetic difference.  The first supervisor script polled
    `plan.json` and would have called this tool at the exact moment it was needed,
    been handed `"running"`, refused correctly, and quietly started nothing --
    a bug that looks identical to "the method did not help".
    """
    import torch

    checkpoint = torch.load(
        str(path), map_location="cpu", weights_only=False, mmap=True
    )
    extra = checkpoint.get("extra") or {}
    progress = extra.get("clean_pretraining") or {}
    status = progress.get("status")
    if not isinstance(status, str) or not status:
        raise SystemExit(
            f"{path} records no clean_pretraining status, so this course has "
            "not reached a terminal state yet. Nothing was written."
        )
    return status


def plan_digest(plan: dict) -> str:
    """The immutable identity, derived from the plan's own content.

    Derived rather than random so that re-authoring the same next course twice
    produces the same identity: a plan is identified by what it says, and a
    retry after a crash should not look like a different course.
    """
    payload = {key: value for key, value in plan.items() if key != "identity"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


RECEIPT_SCHEMA = "brain3-foundation-course-receipt/v1"

#: Receipt fields inherited from the predecessor's own receipt when the caller
#: supplies one.  All provenance: what this course inherited and why it exists.
RECEIPT_CARRY = (
    "corpus_id", "course_start_lr", "data_policy", "domain_sampling_weights",
    "competency_groups", "source_recipe", "specialization_order",
    "specialization_stage", "growth_gate", "cognitive_growth",
    "context_growth", "structural_recovery", "cognitive_rebirth",
    "dynamics_repair", "full_exposure_recovery", "reasoning_contract",
    "nominal_lr", "inherited_effective_lr",
)


def build_receipt(plan, predecessor_receipt, *, inherited=None):
    """The provenance record whose sha256 the plan must carry.

    `train_segment` checks two things: that `sha256(course_receipt.json)` equals
    `plan["course_receipt"]`, and that the receipt's own `plan_identity` equals
    the plan's.  So the receipt is written first and hashed into the plan, which
    is why the identity is computed with no receipt field present.

    `contrastive_binding` is recorded explicitly.  A receipt is where a reader
    looks to find what a course was optimising, and silently inheriting the
    predecessor's receipt while running a different objective is exactly the kind
    of thing that stays invisible until two runs are compared.
    """
    receipt = {"schema": RECEIPT_SCHEMA}
    for key in RECEIPT_CARRY:
        if predecessor_receipt and key in predecessor_receipt:
            receipt[key] = predecessor_receipt[key]
    receipt["plan_identity"] = plan["identity"]
    receipt["course_number"] = int(plan["course_number"])
    receipt["predecessor_plan_identity"] = plan["predecessor_plan_identity"]
    receipt["predecessor_corpus_id"] = plan["predecessor_corpus_id"]
    receipt["contrastive_binding"] = plan.get("contrastive_binding")
    for key, value in (inherited or {}).items():
        receipt[key] = value
    return receipt


def receipt_text(receipt) -> str:
    return json.dumps(receipt, ensure_ascii=False, indent=2) + chr(10)


def receipt_digest(receipt) -> str:
    """sha256 of the receipt exactly as it will be written to disk.

    Over the serialised bytes rather than a re-serialisation, because
    `train_segment` hashes the file: a difference in separators or key order would
    make the two disagree while both look correct.
    """
    return hashlib.sha256(receipt_text(receipt).encode("utf-8")).hexdigest()


def next_mode(predecessor: dict, *, prefer_recovery: bool | None = None) -> str:
    """Foundation unless the predecessor failed its guard and recovery is forced.

    A predecessor that failed its guard can only be inherited by a
    `capability_recovery` course, so that is the mode forced in that case.  A
    predecessor that completed and passed may hand off to either; foundation is
    the default because recovery exists to repair a failure, and there is none
    to repair.

    The two handoff states that carry a *transaction* identity are refused rather
    than guessed -- see `NEEDS_CHECKPOINT_IDENTITY`.
    """
    status = str(predecessor.get("status", ""))
    if status in NEEDS_CHECKPOINT_IDENTITY:
        raise SystemExit(
            f"the predecessor ended as {status!r}, whose successor must echo an "
            "identity recorded in the checkpoint rather than in the plan. This "
            "tool will not invent it. Nothing was written."
        )
    if status in COMPLETED:
        return "capability_recovery" if prefer_recovery else "foundation"
    if status in FAILED_GUARD:
        return "capability_recovery"
    raise SystemExit(
        f"the predecessor course is {status!r}, which cannot hand off; a new "
        "course may only start once it completed or recorded a handoff state. "
        "Nothing was written."
    )


def author(
    predecessor: dict,
    *,
    binding: dict | None = None,
    prefer_recovery: bool | None = None,
    recovery_competencies: list[str] | None = None,
    predecessor_receipt: dict | None = None,
    inherited: dict | None = None,
) -> dict:
    """Build the next plan from its predecessor.  Pure; writes nothing."""
    mode = next_mode(predecessor, prefer_recovery=prefer_recovery)
    plan = {
        key: value for key, value in predecessor.items()
        if key not in RECOVERY_ONLY
    }
    plan["course_number"] = int(predecessor.get("course_number", 1)) + 1
    plan["course_mode"] = mode
    plan["status"] = "running"
    plan["predecessor_plan_identity"] = predecessor["identity"]
    plan["predecessor_corpus_id"] = predecessor["corpus_id"]
    if mode == "foundation":
        # `validate_plan` refuses a non-recovery course below 4:1, so leaving
        # the recovery course's 1:1 in place would produce an illegal plan.
        plan["language_ratio"] = max(4, int(plan.get("language_ratio", 1)))
    if mode == "capability_recovery":
        # `validate_plan` refuses a recovery course without named competencies,
        # and they describe what the course is repairing, so they are the
        # caller's to state rather than this tool's to invent.  Carrying the
        # predecessor's forward is the common case; anything else is a new
        # recovery target and must be said out loud.
        competencies = recovery_competencies or predecessor.get("recovery_competencies")
        if not competencies:
            raise SystemExit(
                "the predecessor failed its guard, so the successor must be a "
                "capability_recovery course, and `validate_plan` requires named "
                "recovery competencies. Pass --recovery-competency (repeatable) "
                "or keep the predecessor's. Nothing was written."
            )
        plan["recovery_competencies"] = list(competencies)
        plan["cognitive_gate_control"] = predecessor.get(
            "cognitive_gate_control", {"mode": "full_exposure"}
        )
        plan["cognitive_gate_start"] = predecessor.get("cognitive_gate_start", 0.0)
        plan["recovery_event_identity"] = predecessor.get(
            "recovery_event_identity", predecessor["identity"]
        )
    if binding is not None:
        plan["contrastive_binding"] = dict(binding)
    else:
        plan.pop("contrastive_binding", None)
    plan.pop("identity", None)
    plan.pop("course_receipt", None)
    plan["identity"] = plan_digest(plan)
    # The receipt is built here, not in `main`, so the returned plan is complete
    # and can be validated on its own -- which is what the tests do, and what
    # caught that `author` used to hand back a plan that could never start.
    plan["course_receipt"] = receipt_digest(
        build_receipt(plan, predecessor_receipt, inherited=inherited)
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predecessor", default=str(PLAN),
                        help="the plan that just finished")
    parser.add_argument("--output", default=None,
                        help="where to write; omit to print only")
    parser.add_argument("--no-binding", action="store_true")
    parser.add_argument("--prefer-recovery", action="store_true")
    parser.add_argument("--every-n", type=int, default=None,
                        help="override the binding cadence")
    parser.add_argument("--binding-supply", default=None,
                        choices=("unbounded", "frozen_inventory"),
                        help="override the binding item supply; the default is "
                             "already 'unbounded', and 'frozen_inventory' exists "
                             "to re-run the finite measurement deliberately")
    parser.add_argument("--recovery-competency", action="append", default=None,
                        help="repeatable; required when authoring a recovery course")
    parser.add_argument("--status-from-checkpoint", action="store_true",
                        help="take the predecessor's status from the checkpoint, "
                             "which is where the trainer actually writes it")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint to read that status from")
    parser.add_argument("--predecessor-receipt", default=None,
                        help="the predecessor's course_receipt.json, carried forward")
    parser.add_argument("--receipt-out", default=None,
                        help="where to write the new course_receipt.json")
    args = parser.parse_args()

    predecessor = json.loads(Path(args.predecessor).read_text(encoding="utf-8"))
    predecessor_receipt = None
    if args.predecessor_receipt and Path(args.predecessor_receipt).is_file():
        predecessor_receipt = json.loads(
            Path(args.predecessor_receipt).read_text(encoding="utf-8"))
    if args.status_from_checkpoint:
        recorded = status_from_checkpoint(args.checkpoint)
        say = f"{predecessor.get('status')} (plan) -> {recorded} (checkpoint)"
        print(f"status: {say}", file=sys.stderr)
        predecessor["status"] = recorded
    binding = None if args.no_binding else dict(BINDING_DEFAULTS)
    if binding is not None and args.every_n:
        binding["every_n_reasoning_steps"] = args.every_n
    if binding is not None and args.binding_supply:
        binding["supply"] = args.binding_supply
    plan = author(
        predecessor, binding=binding,
        prefer_recovery=True if args.prefer_recovery else None,
        recovery_competencies=args.recovery_competency,
        predecessor_receipt=predecessor_receipt,
    )

    # Validate before anything is written, so an illegal plan never reaches disk.
    validate_plan(plan)

    if args.receipt_out:
        Path(args.receipt_out).write_text(
            receipt_text(build_receipt(plan, predecessor_receipt)), encoding="utf-8"
        )
        print(f"wrote {args.receipt_out}", file=sys.stderr)

    text = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
