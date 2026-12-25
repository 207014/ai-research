"""Continuous mixed curriculum: one language pass plus unique arithmetic questions.

Question identities, not random seeds, separate training from selection and test.
RNG, widening arithmetic cursor, language offset and unfinished byte buffer live
in the same checkpoint as the subject. No replay, reset, or teacher answer policy.
The generator supplies examples only; the seed learns through its ordinary shell.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_world import next_arithmetic, render_case
from scripts.world_eval import (append_record, arithmetic_eval, digest, load_frozen,
                                same_path, source_shas)
from scripts.world_train import (file_identity, freeze_start, prepare_subject,
                                 rng_tuple, val_experience)
from seed.shell import ShellPaused

SAVE = ROOT / "work/curriculum/subject.json"
OUT = ROOT / "work/curriculum/telemetry.txt"


def problem(cursor, split="train"):
    """Return a unique problem and next cursor; cursor is part of teaching state."""
    case, cursor = next_arithmetic(cursor, split)
    return render_case(case).encode("utf-8"), case, cursor


def held_probe(core_or_state, *, cursor=0, n=40, split="selection"):
    """Whole teacher-forced answers on a clone, with explicit leakage role.

    Repeated teaching telemetry is selection, not a blind final exam. Even test
    identity separation from this generator does not prove earlier-life absence.
    """
    state = core_or_state.state_dict() if hasattr(core_or_state, "state_dict") else core_or_state
    cases = []
    for _ in range(n):
        case, cursor = next_arithmetic(cursor, split)
        cases.append(case)
    result = arithmetic_eval(state, cases)
    result.update(next_cursor=cursor, role=split, selection_contaminated=split == "selection",
                  leakage_scope="canonical generated question identities only; earlier-life/corpus exposure not certified")
    return result


def validate_curriculum(shell, progress, identity):
    if progress["language"] != identity:
        raise ValueError("curriculum language identity/digest changed")
    fields = ("language_offset", "math_cursor", "selection_cursor", "probe_cursor", "level",
              "processed", "generated", "fed", "consumed", "base_bytes_read")
    if any(type(progress[key]) is not int or progress[key] < 0 for key in fields):
        raise ValueError("invalid curriculum progress")
    if (progress["language_offset"] > identity["bytes"]
            or progress["consumed"] != shell.organ.bytes_read - progress["base_bytes_read"]
            or progress["fed"] != progress["consumed"] + shell.organ.unread_count
            or progress["generated"] != progress["fed"] + len(progress["buf"])
            or progress["processed"] != shell.step - progress["start"]["step"]):
        raise ValueError("curriculum cursor, buffer and organ do not form a complete snapshot")


def main(steps=20000, *, save_path=SAVE, language_path=None, source_snapshot=None,
         birth=False, log_path=OUT, eval_every=2000, config=None):
    if type(steps) is not int or steps < 0 or type(eval_every) is not int or eval_every < 0:
        raise ValueError("steps and eval_every must be nonnegative")
    save = Path(save_path).resolve()
    language_file = Path(language_path).resolve() if language_path else ROOT / "work/world/train_lang.txt"
    log = Path(log_path).resolve()
    if (same_path(save, language_file) or same_path(log, language_file) or same_path(log, save)
            or (source_snapshot and same_path(log, source_snapshot))):
        raise ValueError("curriculum output aliases input/subject")
    data = language_file.read_bytes()
    identity = file_identity(language_file, data)
    shell, source, source_sha = prepare_subject(save, source_snapshot=source_snapshot, birth=birth, config=config)
    progress = shell.progress.get("curriculum")
    if progress is None:
        # Old randomized curricula never saved RNG/buffer/difficulty. These
        # cannot be inferred from a step counter. Keep that subject untouched.
        if shell.step or shell.organ.unread_count or shell.progress:
            raise ValueError("legacy curriculum lacks RNG/buffer/difficulty provenance; refusing to reseed or reset its subject")
        progress = {"version": 2, "language": identity, "language_offset": 0,
                    "math_cursor": 0, "selection_cursor": 0, "probe_cursor": 0,
                    "level": 0, "rng": random.Random(7).getstate(),
                    "selection_rng": random.Random(99).getstate(), "buf": b"",
                    "generated": 0, "fed": 0, "consumed": 0, "base_bytes_read": shell.organ.bytes_read,
                    "processed": 0, "training_wall_seconds": 0.0,
                    "start": {"step": shell.step, "source_path": str(source or save), "source_sha256": source_sha},
                    "frozen": freeze_start(shell, save, seen_offset=0, source_path=source or save,
                                           source_sha=source_sha, scope="curriculum segment start")}
        shell.progress["curriculum"] = progress
    validate_curriculum(shell, progress, identity)
    load_frozen(progress["frozen"])
    if same_path(log, progress["frozen"]["path"]):
        raise ValueError("telemetry aliases frozen origin")
    rng, vrng = random.Random(), random.Random()
    rng.setstate(rng_tuple(progress["rng"]))
    vrng.setstate(rng_tuple(progress["selection_rng"]))
    start_step, start_consumed, start_fed = shell.step, shell.organ.bytes_read, progress["fed"]
    start_time = time.perf_counter()
    provenance = {"source_sha256": source_shas(), "language": identity,
                  "run_start_step": start_step, "start": progress["start"], "frozen": progress["frozen"],
                  "question_split": "canonical operand/operator identity; aliases never cross generated pools",
                  "earlier_life_and_language_arithmetic_leakage": "not certified; no global novelty claim"}
    status, failure = "completed", None
    try:
        append_record(log, "START", provenance)
        shell.save()
        for _ in range(steps):
            tick_start = time.perf_counter()
            if shell.paused:
                raise ShellPaused(shell.pause_reason or "shell paused")
            if shell.organ.unread_count < 2:
                buf = bytearray(progress["buf"])
                while len(buf) < 1500 and progress["language_offset"] < len(data):
                    pos = progress["language_offset"]
                    end = data.find(b"\n", pos)
                    end = len(data) if end < 0 else end + 1
                    language = data[pos:end]
                    if not language.endswith(b"\n"):
                        language += b"\n"
                    arithmetic, case, cursor = problem(progress["math_cursor"], "train")
                    # Order variation is teaching RNG, not a claim of novel questions.
                    chunk = language + arithmetic if rng.getrandbits(1) else arithmetic + language
                    buf.extend(chunk)
                    progress["generated"] += len(chunk)
                    progress["language_offset"] = end
                    progress["math_cursor"] = cursor
                    progress["level"] = case["level"]
                chunk = bytes(buf[:1500])
                shell.organ.feed(chunk)
                progress["buf"] = bytes(buf[1500:])
                progress["fed"] += len(chunk)
                progress["rng"] = rng.getstate()
            if not shell.organ.unread_count:
                status = "exhausted"
                break
            if progress["processed"] % 64 == 0:
                selection = []
                for _ in range(16):
                    raw, _, cursor = problem(progress["selection_cursor"], "selection")
                    progress["selection_cursor"] = cursor
                    selection.append(val_experience(vrng, raw))
                shell.core.growth_state["val_buffer"] = selection
                progress["selection_rng"] = vrng.getstate()
            shell.step_once()
            if shell.paused:
                raise ShellPaused(shell.pause_reason or "shell paused during heartbeat")
            progress["processed"] += 1
            progress["consumed"] = shell.organ.bytes_read - progress["base_bytes_read"]
            progress["training_wall_seconds"] += time.perf_counter() - tick_start
            if eval_every and progress["processed"] % eval_every == 0:
                cursor = progress["probe_cursor"]
                live = held_probe(shell.core, cursor=cursor)
                frozen = held_probe(load_frozen(progress["frozen"]), cursor=cursor)
                progress["probe_cursor"] = live["next_cursor"]
                append_record(log, "TELEMETRY", {"step": shell.step, "level": progress["level"],
                    "processed": progress["processed"], "consumed": progress["consumed"], "fed": progress["fed"],
                    "training_wall_seconds": progress["training_wall_seconds"],
                    "held_probe_selection": live, "frozen_selection": frozen})
                shell.save()
        validate_curriculum(shell, progress, identity)
        shell.save()
    except (ShellPaused, OSError, MemoryError, KeyboardInterrupt) as exc:
        shell.pause(exc)
        status, failure = "paused", str(exc)
        # No save after a partially assembled lesson/heartbeat.
    processed = shell.step - start_step
    wall = time.perf_counter() - start_time
    result = {"status": status, "success": status == "completed" and processed == steps,
              "requested_steps": steps, "processed": processed, "total_step": shell.step,
              "consumed": shell.organ.bytes_read - start_consumed, "fed": progress["fed"] - start_fed,
              "wall_seconds": wall, "wall_denominator_processed": processed,
              "wall_ms_per_processed": 1000 * wall / processed if processed else None,
              "save_path": str(save), "failure": failure}
    append_record(log, "SUMMARY" if result["success"] else ("PAUSED" if status == "paused" else "STOPPED"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="?", type=int, default=20000)
    parser.add_argument("--save", type=Path, default=SAVE)
    parser.add_argument("--language", type=Path)
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--birth", action="store_true")
    parser.add_argument("--log", type=Path, default=OUT)
    parser.add_argument("--eval-every", type=int, default=2000)
    args = parser.parse_args()
    result = main(args.steps, save_path=args.save, language_path=args.language,
                  source_snapshot=args.source_snapshot, birth=args.birth,
                  log_path=args.log, eval_every=args.eval_every)
    if not result["success"]:
        raise SystemExit(2)
