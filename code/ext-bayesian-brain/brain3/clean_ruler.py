"""Record that a course boundary exists, for the frozen clean-Chinese ruler.

Why this is its own module and not a line inside `brain3.pretraining`: the ruler
needs a GPU or several minutes of CPU across 32 blocks.  A training process that
waits for that can be killed in the middle of a save, so training may neither
call the ruler nor start it implicitly.  What a handoff may do is write down that
a boundary now exists and exactly which command measures it.  That keeps the
reading an explicit, visible step in the handoff sequence instead of a timer
nobody sees, and a skipped reading leaves a durable pending record rather than
silence -- the failure this ruler already lived through once, when it went unused
for 590k updates because nothing ever asked for the next reading.

`tools/run_clean_ruler.py` refuses to measure without one of these records, so
the schedule is enforced where the GPU work happens and not in the training loop.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PENDING = ROOT / "eval" / "chinese_clean" / "pending_boundary.json"
RUNNER = Path("tools") / "run_clean_ruler.py"
BOUNDARY_SCHEMA = "brain3-clean-ruler-boundary/v1"


def ruler_command(course_number=None, *, checkpoint=None, device="auto"):
    """The one command that measures this boundary.

    The default device picks CUDA on the training box and falls back to CPU
    elsewhere, which is the same choice `evaluate_chinese_clean.py` makes.
    """
    parts = [sys.executable or "python", "-B", RUNNER.as_posix(), "--device", device]
    if course_number is not None:
        parts += ["--course", str(int(course_number))]
    if checkpoint:
        parts += ["--checkpoint", str(checkpoint)]
    return " ".join(parts)


def boundary_courses(output, plan):
    """(course that just ended, successor course or None) for one handoff.

    Handoffs that create the successor plan report both numbers; `Retire` reports
    only the course it retired, because its successor is authored afterwards from
    the same checkpoint.  The measurement belongs to the course that ended either
    way -- these are the weights that course handed on.
    """
    predecessor = output.get("predecessor_course_number")
    if predecessor is None:
        return plan.get("course_number"), None
    return predecessor, output.get("course_number")


def record_course_boundary(output, *, plan=None, checkpoint=None, path=PENDING):
    """Write the pending request for one finished course.  Never blocks.

    Called from the handoff actions in `brain3.pretraining.main`, after the
    successor plan is already durable.  It touches a few hundred bytes and never
    imports torch, so it cannot delay or endanger the handoff it is reporting.
    """
    plan = plan or {}
    predecessor, successor = boundary_courses(output, plan)
    step = output.get("global_step")
    boundary = {
        "schema": BOUNDARY_SCHEMA,
        "recorded_at": datetime.datetime.now().astimezone().isoformat(),
        "handoff_status": output.get("status") or plan.get("status"),
        "course_number": None if predecessor is None else int(predecessor),
        "successor_course_number": None if successor is None else int(successor),
        "checkpoint_step": None if step is None else int(step),
        "checkpoint": str(checkpoint or plan.get("checkpoint") or output.get("checkpoint") or ""),
        "predecessor_plan_identity": plan.get("identity") or plan.get("plan_identity"),
        "successor_plan_identity": (output.get("plan_identity")
                                    if successor is not None else None),
        "command": ruler_command(predecessor, checkpoint=checkpoint or plan.get("checkpoint")),
        "note": (
            "There is one mutable brain3.pt. Measure this boundary before the successor "
            "course trains, or these weights are gone and the reading cannot be recovered."
        ),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(boundary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return boundary
