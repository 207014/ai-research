"""Run the frozen clean-Chinese ruler at a course boundary, and keep its history.

`evaluate_chinese_clean.py` is the ruler and stays its only implementation: this
tool schedules it and records the reading.  It is a separate program on purpose.
The ruler needs a GPU or several minutes of CPU across 32 blocks, so no training
process may call it, block on it, or start it implicitly -- a wait inside
`brain3.pretraining` can be killed mid-save.  The course handoff instead writes a
pending boundary (`brain3/clean_ruler.py`), and this tool is the explicit step
that runs next, before the successor course overwrites the single checkpoint.

Failing closed on the trigger is deliberate.  Without a recorded boundary there is
nothing to compare the reading against, and a ruler that measures whenever it is
called is how this instrument ended up unused for 590k updates: it ran twice in a
million steps and could never say which decision moved it.  `--force` exists for
the case where the operator knows better.

    python -B tools/run_clean_ruler.py --course 26 --device cuda
    python -B tools/run_clean_ruler.py --from-result eval/chinese_clean/latest.json --course 4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # this file is also run directly: python tools/run_clean_ruler.py
    sys.path.insert(0, str(ROOT))

from tools.clean_ruler_history import (  # noqa: E402
    HISTORY,
    PENDING,
    append_reading,
    manifest as read_manifest,
    read_history,
    read_pending,
    reading_from_result,
    write_pending,
)

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"
DEFAULT_TOKENIZER = ROOT / "tools" / "tokenizer_128k.json"
EVALUATOR = ROOT / "tools" / "evaluate_chinese_clean.py"


def measure(checkpoint, result_path, *, device, tokenizer):
    """Run the existing ruler as its own process and return the parsed result.

    Delegating instead of reimplementing keeps one ruler: this tool adds the
    schedule and the history, and touches no weights and no evaluation math.
    """
    command = [sys.executable, "-B", str(EVALUATOR), "--checkpoint", str(checkpoint),
               "--output", str(result_path), "--tokenizer", str(tokenizer),
               "--device", device]
    completed = subprocess.run(command, cwd=str(ROOT))
    if completed.returncode != 0:
        raise RuntimeError(f"the clean-Chinese ruler failed (exit {completed.returncode})")
    return json.loads(Path(result_path).read_text(encoding="utf-8"))


def require_boundary(boundary, source, force):
    """Refuse to measure without a recorded course boundary.

    A re-measurement of frozen text that nobody scheduled is the exact habit
    this instrument died of: it ran twice in a million updates and could not say
    which decision moved it.  Importing a result that already exists is exempt,
    because refusing that would leave the curve missing readings the project has
    already paid for.
    """
    if not boundary and source is None and not force:
        raise SystemExit(
            "no recorded course boundary: run a course handoff (Retire / Recalibrate / "
            "Rebirth / Repair / Context / FullExposure) first, or pass --force to measure anyway"
        )
    return boundary


def vocabulary_identity(result):
    """(model tokenizer sha, superset proof) for a reading of any vintage.

    The 2026-10-17 vocabulary repair added both fields to the result.  The step
    338,254 reading predates it and carries neither, because the tool then
    refused to print any number at all unless `checkpoint.tokenizer_hash` equalled
    the frozen manifest's block tokenizer hash.  For that reading the model
    vocabulary is the block vocabulary, and equality is a stronger statement than
    the superset proof -- so record that, not a back-filled version of it.
    """
    model = result.get("model_tokenizer_sha256")
    proof = result.get("model_vocabulary_superset_proof")
    if model and proof:
        return model, proof
    frozen = read_manifest()
    frozen_vocab = (frozen.get("model_vocabulary_superset_proof") or {}).get("block_vocab_size")
    return frozen["tokenizer_sha256"], {
        "block_vocab_size": frozen_vocab,
        "model_vocab_size": frozen_vocab,
        "relation": "model vocabulary equalled the block vocabulary under the pre-repair "
                    "equality gate, which implies the superset",
        "verified_by": "evaluate_chinese_clean.py equality gate, before the vocabulary repair",
    }


def record(result, *, course, history_path, boundary, boundary_path, source=None,
           measured_at=None):
    """Append one reading for one boundary and close that boundary out.

    The step the ruler actually measured is what gets written, always.  If it is
    not the step the boundary was recorded at, the line says so instead of being
    dropped or relabelled: a real measurement of real frozen text is evidence
    even when it is not the reading someone wanted.
    """
    migrated = source is not None
    model_tokenizer, proof = vocabulary_identity(result)
    reading = reading_from_result(
        result, course_number=course, measured_at=measured_at,
        model_tokenizer_sha256=model_tokenizer, superset_proof=proof,
        source=str(source) if migrated else "run_clean_ruler", migrated=migrated)
    append_reading(reading, history_path)
    readings, malformed = read_history(history_path)
    summary = {
        "status": "recorded",
        "course_number": course,
        "checkpoint_step": reading["checkpoint_step"],
        "ppl": reading["ppl"],
        "ce": reading["ce"],
        "no_digit_ppl": reading["no_digit_ppl"],
        "history": str(history_path),
        "readings": len(readings),
    }
    if malformed:
        summary["malformed_lines"] = malformed
    boundary_step = boundary.get("checkpoint_step")
    if boundary_step is not None and boundary_step != reading["checkpoint_step"]:
        summary["warning"] = (
            f"the pending boundary is at step {boundary_step} but the ruler measured step "
            f"{reading['checkpoint_step']}; this line is not the boundary reading"
        )
    if boundary:
        write_pending(dict(boundary, measured_at=reading["measured_at"],
                           measured_checkpoint_step=reading["checkpoint_step"],
                           measured_ppl=reading["ppl"]), boundary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--course", default="auto",
                        help="course these weights belonged to; 'auto' takes the pending boundary")
    parser.add_argument("--history", default=str(HISTORY))
    parser.add_argument("--pending", default=str(PENDING))
    parser.add_argument("--result", default=str(HISTORY.parent / "latest.json"))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--from-result",
                        help="append an existing ruler result JSON instead of measuring")
    parser.add_argument("--measured-at",
                        help="ISO timestamp of the measurement; defaults to now. Importing an "
                             "archived result must keep its own time, not the import time.")
    parser.add_argument("--force", action="store_true",
                        help="measure without a recorded course boundary")
    args = parser.parse_args()

    boundary = read_pending(args.pending)
    source = Path(args.from_result) if args.from_result else None
    require_boundary(boundary, source, args.force)
    if boundary.get("measured_at"):
        print(f"note: the boundary at step {boundary.get('checkpoint_step')} was already "
              f"measured at {boundary['measured_at']}", file=sys.stderr)

    course = None if args.course == "auto" else int(args.course)
    if course is None:
        course = boundary.get("course_number")
    if course is None:
        raise SystemExit("this reading does not know its course number; pass --course")

    result = (json.loads(source.read_text(encoding="utf-8")) if source
              else measure(args.checkpoint, args.result, device=args.device,
                           tokenizer=args.tokenizer))
    print(json.dumps(record(result, course=course, history_path=args.history,
                            boundary=boundary, boundary_path=args.pending, source=source,
                            measured_at=args.measured_at),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
