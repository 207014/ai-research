"""Wait for the current course to finish, then start the next one with binding on.

Why this waits instead of switching now
---------------------------------------

A course is immutable.  `train_segment` refuses to resume under a new identity
unless the previous course reached a state it accepts, so the seam where a new
training method may start is a course boundary -- and the boundary is decided by
the capability guard, not by whoever wants the switch.  Forcing it would either
be rejected at startup or, worse, accepted and then trip the guard while the
process already holds the single checkpoint.

Two things this got wrong the first time, both of which would have looked exactly
like "the method did not help":

* **It read the status from `plan.json`.**  The trainer never rewrites the plan;
  it writes the terminal reason into the checkpoint's `extra["clean_pretraining"]`.
  So a plan read after the course ends still says `"running"`, and the author
  would refuse at the exact moment it was needed.
* **It read that status once.**  While the course runs the checkpoint keeps
  whatever `train_segment` set at the top of its body -- `bounded_pause` is just
  the initial value there -- so the terminal reason only appears in the final
  save, which lands moments before the process exits.

What it does
------------

Polls for the training process to exit, then polls the *checkpoint* for a
terminal status, then authors the successor with `tools/author_next_course.py`,
swaps the plan in while keeping the previous one beside it, and starts training.
If the successor refuses to start, the previous plan is put back and the log says
why.

Run it detached (`setsid nohup`), because a background process that belongs to a
session which is later torn down gets killed with it -- which is exactly how a
training run on this box died once already.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "experiments" / "pretraining"
PLAN = WORK / "plan.json"
TELEMETRY = WORK / "training.jsonl"
CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"
LOG = ROOT.parent / "brain27_supervisor.log"

TERMINAL = {
    "course_complete", "course_retired", "complete_confirmation_guard_failed",
    "structural_recovery_handoff", "dynamics_repair_handoff",
}

#: The cadence the successor course will run at, and how often this polls.
POLL_SECONDS = 300


def say(message: str) -> None:
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    try:
        with LOG.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError:
        pass


def training_alive() -> bool:
    result = subprocess.run(
        ["pgrep", "-f", "brain3.pretraining train"],
        capture_output=True, text=True,
    )
    return result.returncode == 0 and result.stdout.strip() != ""


def current_step() -> str:
    try:
        with TELEMETRY.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - 64 * 1024))
            tail = stream.read().decode("utf-8", "replace")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if line.endswith("}"):
                return str(json.loads(line).get("global_step", "?"))
    except (OSError, json.JSONDecodeError):
        pass
    return "?"


def checkpoint_status() -> str | None:
    sys.path.insert(0, str(ROOT))
    from tools.author_next_course import status_from_checkpoint

    try:
        return status_from_checkpoint(CHECKPOINT)
    except SystemExit:
        return None
    except Exception:
        return None


def wait_for_training() -> None:
    say("waiting for the current course to finish")
    while training_alive():
        say(f"still training (step {current_step()})")
        time.sleep(POLL_SECONDS)


def wait_for_terminal_status(attempts: int = 20, pause: int = 30) -> str | None:
    for attempt in range(1, attempts + 1):
        status = checkpoint_status()
        if status in TERMINAL:
            say(f"checkpoint reached a terminal status: {status}")
            return status
        say(
            f"waiting for a terminal status (checkpoint says "
            f"{status or 'unreadable'}), attempt {attempt}/{attempts}"
        )
        time.sleep(pause)
    return None


def author_successor() -> dict | None:
    # `--receipt-out` is **required**, not optional.  The author writes the
    # course receipt to disk only when asked; without it the author prints the plan
    # and returns, the supervisor swaps that plan in, and the trainer then refuses
    # to start with "Foundation course receipt or identity changed" -- because the
    # plan carries a `course_receipt` hash for a file that was never written.  This
    # is the third time this script has failed at exactly this moment, and like the
    # first two it looks precisely like "the new training method did not help" when
    # what actually happened is that nothing started.
    receipt = WORK / "course_receipt.json"
    result = subprocess.run(
        [sys.executable, "-B", "tools/author_next_course.py",
         "--status-from-checkpoint", "--checkpoint", str(CHECKPOINT),
         "--receipt-out", str(receipt)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    if result.stderr.strip():
        for line in result.stderr.strip().splitlines():
            say(f"author: {line}")
    if result.returncode != 0 or not result.stdout.strip():
        say("the author refused this predecessor state; NOT starting anything")
        return None
    plan = json.loads(result.stdout)
    if not receipt.is_file():
        say("the author wrote no course receipt; NOT starting anything")
        return None
    return plan


def current_course_number() -> int:
    """Which course `plan.json` is running, read from the plan itself."""
    return int(json.loads(PLAN.read_text(encoding="utf-8"))["course_number"])


def swap_plan(plan: dict) -> Path:
    """Install the successor, keeping the one it replaces beside it.

    Both filenames used to be hardcoded -- `plan_course27.json` for the new plan
    and `plan_course26_final.json` for the archived one -- so the first handover
    would have **overwritten Course 26's archived plan with Course 27's**.  A
    plan is the evidence of what a course was optimising, and
    `tools/author_next_course.py` refuses to build a successor unless the
    predecessor's identity matches, so destroying one is not cosmetic: it
    removes the record the next handover is checked against.

    The names now come from the plans themselves, so a third handover archives to
    `plan_course28.json` without anyone editing this file.
    """
    authored = WORK / f"plan_course{int(plan['course_number'])}.json"
    authored.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    previous = WORK / "plan_previous.json"
    if PLAN.exists():
        outgoing = current_course_number()
        previous = WORK / f"plan_course{outgoing}.json"
        previous.write_bytes(PLAN.read_bytes())
    PLAN.write_text(authored.read_text(encoding="utf-8"), encoding="utf-8")
    return previous


def start_training() -> bool:
    log = WORK / f"course{current_course_number()}_train.log"
    with log.open("a", encoding="utf-8") as stream:
        subprocess.Popen(
            [sys.executable, "-B", "-m", "brain3.pretraining", "train"],
            cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for _ in range(12):
        time.sleep(10)
        if training_alive():
            return True
    return False


def main() -> None:
    say(f"supervisor up; backup marker at {ROOT.parent / 'backups'}")
    wait_for_training()
    say("training process exited")

    status = wait_for_terminal_status()
    if status is None:
        say("no terminal status appeared; NOT starting anything")
        return

    plan = author_successor()
    if plan is None:
        return
    say(
        f"authored course {plan['course_number']}: mode={plan['course_mode']} "
        f"language_ratio={plan['language_ratio']} "
        f"binding={plan.get('contrastive_binding')}"
    )

    previous = swap_plan(plan)
    say(f"plan.json is now course {plan['course_number']}; previous kept at {previous.name}")

    if start_training():
        say("course is running")
        try:
            step = current_step()
        except Exception:
            step = "?"
        say(f"first observed step: {step}")
    else:
        say("the new course FAILED to start; restoring the previous plan")
        PLAN.write_bytes(previous.read_bytes())
        tail = (WORK / "course27_train.log").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()[-20:]
        for line in tail:
            say(f"  {line}")


if __name__ == "__main__":
    main()
