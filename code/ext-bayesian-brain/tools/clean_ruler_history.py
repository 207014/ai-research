"""The frozen clean-Chinese ruler's append-only reading log.

`eval/chinese_clean` is the only instrument in this project that measures
generalization instead of fit to the training distribution, and in about a
million updates it has run exactly twice: step 338,254 (PPL 941.20) and step
936,089 (PPL 1016.78).  One reading per era cannot attribute anything.  The
model got 0.0772 nats worse between those two points, and no intermediate
checkpoint was ever measured, so no training decision can be named as the
cause.  This file is what turns two readings into a curve.

Append-only, deliberately.  A reading is never rewritten and never deleted: a
re-run at a step that already has one is a legitimate duplicate rather than an
error to hide, and a line that later turns out to be wrong is evidence about
the ruler, not something to erase.  A reader therefore has to survive a
malformed line instead of failing on it -- one bad append must not cost the
whole history.

Standard library only.  The dashboard imports this to draw the curve and must
never be the process that pulls torch into a monitoring UI.
"""
from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "chinese_clean"
HISTORY = EVAL_DIR / "history.jsonl"
PENDING = EVAL_DIR / "pending_boundary.json"

READING_SCHEMA = "brain3-clean-ruler-reading/v1"
# The writer of a pending boundary is brain3/clean_ruler.py, which owns this
# constant; it is repeated here because the dashboard may not import brain3
# (that package imports torch).  This reader deliberately does not police it.
REQUIRED = ("measured_at", "checkpoint_step", "ppl", "ce", "no_digit_ppl",
            "eval_blocks_sha256", "model_tokenizer_sha256",
            "model_vocabulary_superset_proof")


def number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def manifest(path=EVAL_DIR / "manifest.json"):
    """The frozen set's own contract, for a result that predates its own fields."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reading_from_result(result, *, course_number=None, measured_at=None,
                        source="run_clean_ruler", migrated=False,
                        model_tokenizer_sha256=None, superset_proof=None):
    """One history line out of one `evaluate_chinese_clean` result.

    The result already carries the measurement.  What is added here is what the
    curve needs to stay interpretable a year later: which course these weights
    belonged to, when they were measured, and that the frozen blocks were still
    the frozen blocks under the model vocabulary.  The vocabulary identity may be
    passed in for a reading taken before those fields existed.
    """
    reading = {
        "schema": READING_SCHEMA,
        "measured_at": measured_at or datetime.datetime.now().astimezone().isoformat(),
        "checkpoint": str(result.get("checkpoint") or ""),
        "checkpoint_step": int(result["checkpoint_step"]),
        "course_number": None if course_number is None else int(course_number),
        "ppl": float(result["ppl"]),
        "ce": float(result["ce"]),
        "no_digit_ppl": float(result["no_digit_ppl"]),
        "digit_target_fraction": number(result.get("digit_target_fraction")),
        "blocks": result.get("blocks"),
        "targets": number(result.get("targets")),
        "eval_blocks_sha256": result["eval_blocks_sha256"],
        "block_tokenizer_sha256": (result.get("block_tokenizer_sha256")
                                   or manifest()["tokenizer_sha256"]),
        "model_tokenizer_sha256": (model_tokenizer_sha256
                                   or result.get("model_tokenizer_sha256")),
        "model_vocabulary_superset_proof": (superset_proof
                                            or result.get("model_vocabulary_superset_proof")),
        "device": result.get("device"),
        "source": source,
        "migrated": bool(migrated),
    }
    missing = [key for key in REQUIRED if reading.get(key) is None]
    if missing:
        raise ValueError("clean-ruler reading is missing " + ", ".join(missing))
    return reading


def append_reading(reading, path=HISTORY):
    """Append exactly one line; the bytes already in the file are never touched.

    Opened once in append mode and written once, so there is no read-modify-write
    window in which a crash could drop an earlier reading, and two rulers racing
    on the same box cannot interleave halves of a line.  Duplicate steps are
    appended like any other reading: the history is evidence, not a key.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(reading, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return reading


def read_history(path=HISTORY):
    """(readings, malformed).  A malformed line is counted, never fatal.

    Anything that is not a JSON object carrying this schema plus a finite PPL and
    a finite step is skipped, so a truncated append or a hand edit cannot hide the
    readings that came before it.
    """
    readings, malformed = [], 0
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return readings, malformed
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            malformed += 1
            continue
        if (not isinstance(row, dict) or row.get("schema") != READING_SCHEMA
                or number(row.get("ppl")) is None
                or number(row.get("checkpoint_step")) is None):
            malformed += 1
            continue
        readings.append(row)
    return readings, malformed


def read_pending(path=PENDING):
    """The last recorded course boundary as a dict, or {} when none is due."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_pending(boundary, path=PENDING):
    """Replace the pending request.  This is the schedule, not the history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(boundary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return boundary
