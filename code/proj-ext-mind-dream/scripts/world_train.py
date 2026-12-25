"""Forward-only mixed-world teaching of one persistent subject.

The shell owns life; this script owns file position, sampling RNG, counters and
measurement provenance in shell.progress. No controller, replay, fixed growth
hat or per-step whole-body snapshot. Selection is disclosed as selection, not a
final exam. Every save is made AFTER the teaching cursor matches the organ.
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

from seed.core import CoreConfig
from seed.organ import CharacterOrgan
from seed.persist import load_state, save_state
from seed.shell import LiveShell, ShellPaused
from scripts.world_eval import (NEUTRAL_ACT, append_record, arithmetic_eval, byte_obs,
                                digest, load_frozen, ngram_eval, read_pool, same_path,
                                seed_eval, source_shas)

WORLD = ROOT / "work/world"
EVAL_BYTES = 256
PROBE_N = 20


def rng_tuple(value):
    return tuple(rng_tuple(item) for item in value) if isinstance(value, (list, tuple)) else value


def file_identity(path, data):
    return {"path": str(Path(path).resolve()), "sha256": digest(data), "bytes": len(data)}


def recover_read_offset(organ, data, last_observations=None):
    """Strict legacy inference from retained queue + lifetime bytes_read.

    The old script could restart pos=0 or switch files without saving provenance.
    Such states are rejected if retained evidence does not match this exact file
    prefix. Discarded historic bytes cannot be reconstructed; no claim otherwise.
    """
    consumed = organ.bytes_read
    offset = consumed + organ.unread_count
    start = consumed - organ.cursor
    if not 0 <= start <= consumed <= offset <= len(data):
        raise ValueError("legacy byte counters cannot belong to this training-file prefix")
    if bytes(organ.queue) != data[start:offset]:
        raise ValueError("legacy queue does not match training-file prefix; refusing replay/reset")
    if consumed and not organ.queue:
        raise ValueError("legacy state lacks retained prefix evidence; provide verified teaching progress")
    if consumed and last_observations:
        wires = {k: v for k, v in last_observations.items()
                 if k.startswith("read.bit.") or k == "read.present"}
        if wires != {k: v for k, v in byte_obs(data[consumed - 1]).items()
                     if k.startswith("read.bit.") or k == "read.present"}:
            raise ValueError("legacy last input disagrees with training-file prefix")
    return offset


def validate_progress(shell, progress, data, identity):
    if progress.get("file") != identity:
        raise ValueError("training file identity/digest changed; no implicit course reset")
    offset = progress["read_offset"]
    consumed = progress["consumed"]
    seen = progress["seen_offset"]
    if any(type(value) is not int or value < 0 for value in (
            offset, consumed, seen, progress["processed"], progress["fed"])):
        raise ValueError("invalid training counters")
    if (offset != progress["fed"] or consumed != shell.organ.bytes_read
            or offset != consumed + shell.organ.unread_count or offset > len(data)
            or not consumed <= seen <= min(len(data), consumed + 1)
            or progress.get("buf", b"") not in (b"", [])):
        raise ValueError("saved teaching cursor and input organ disagree")
    start = consumed - shell.organ.cursor
    if start < 0 or bytes(shell.organ.queue) != data[start:offset]:
        raise ValueError("saved input queue is not the recorded file prefix")


def freeze_start(shell, save_path, *, seen_offset, source_path=None, source_sha=None, scope):
    """One immutable real segment-start snapshot, never recreated on resume."""
    path = Path(str(save_path) + ".frozen.json").resolve()
    snapshot = {"core": shell.core.state_dict(), "step": shell.step}
    if path.exists():
        if load_state(path) != snapshot:
            raise ValueError("a different frozen origin already exists; never overwrite it")
    else:
        save_state(path, snapshot, overwrite=False)
    return {"path": str(path), "sha256": digest(path.read_bytes()),
            "step": shell.step, "seen_offset": seen_offset, "scope": scope,
            "source_path": str(source_path) if source_path else None,
            "source_sha256": source_sha}


def val_experience(rng, data):
    if len(data) < 2:
        raise ValueError("selection needs at least two bytes")
    i = rng.randrange(len(data) - 1)
    return {"inputs": byte_obs(data[i]), "actions": dict(NEUTRAL_ACT),
            "targets": byte_obs(data[i + 1])}


def stream_eval(state, data, n=EVAL_BYTES):
    """Compatibility entry; uses the same predict-only evaluator as final scoring."""
    result = seed_eval(state, data, n)
    return result["byte_exact"], result["bit_acc"]


def prepare_subject(save, *, source_snapshot=None, birth=False, no_growth=False, config=None):
    save = Path(save).resolve()
    source = Path(source_snapshot).resolve() if source_snapshot else None
    if no_growth and (source is None or save.exists()):
        raise ValueError("no_growth requires an explicit common snapshot and a NEW isolated save path")
    if source is not None and (same_path(save, source) or save.exists()):
        raise ValueError("snapshot import cannot overwrite its source or an existing subject")
    shell = LiveShell(CharacterOrgan(), save_path=save, save_every=0,
                      config=config or CoreConfig(seed=42, learning_rate=0.04))
    source_sha = None
    if source is not None:
        state = load_state(source)
        if state is None:
            raise FileNotFoundError(source)
        source_sha = digest(source.read_bytes())
        shell.load_state_dict(state)
    elif save.exists():
        source_sha = digest(save.read_bytes())
        shell.load_or_birth()
    elif birth:
        shell.load_or_birth()
    else:
        raise FileNotFoundError(f"no subject at {save}; supply its existing snapshot (birth must be explicit)")
    return shell, source, source_sha


def telemetry(shell, progress, data, pool, n=EVAL_BYTES):
    live = shell.core.state_dict()
    frozen = load_frozen(progress["frozen"])
    seen = progress["seen_offset"]
    language = pool["language"]
    return {"step": shell.step, "processed": progress["processed"],
            "consumed": progress["consumed"], "fed": progress["fed"], "seen_offset": seen,
            "queue_unread": shell.organ.unread_count, "nodes": shell.core.node_count,
            "rewrites": shell.core.rewrite_count,
            "selection_contaminated": True,
            "selection": seed_eval(live, language, n),
            "frozen_selection": seed_eval(frozen, language, n),
            "seen_train_diagnostic": seed_eval(live, data[:seen], n),
            "ngram_order2_selection": ngram_eval(data[:seen], language, 2, n),
            "ngram_train_prefix_bytes": seen, "train_prefix_sha256": digest(data[:seen]),
            "math_selection": arithmetic_eval(live, pool["math"][:PROBE_N]),
            "math_frozen_selection": arithmetic_eval(frozen, pool["math"][:PROBE_N]),
            "error_ema_diagnostic": shell.core.growth_state.get("error_ema"),
            "frozen": progress["frozen"]}


def main(steps=60000, eval_every=10000, *, world_dir=WORLD, save_path=None,
         source_snapshot=None, no_growth=False, birth=False, log_path=None,
         train_path=None, config=None, eval_bytes=EVAL_BYTES, save_every=None):
    if type(steps) is not int or steps < 0 or type(eval_every) is not int or eval_every < 0:
        raise ValueError("steps and eval_every must be nonnegative")
    save_every = eval_every if save_every is None else save_every
    if type(save_every) is not int or save_every < 0:
        raise ValueError("save_every must be nonnegative")
    world = Path(world_dir).resolve()
    main_subject = world / "subject.json"
    if no_growth and save_path is None:
        raise ValueError("no_growth needs an explicit isolated save path")
    save = Path(save_path).resolve() if save_path else main_subject
    if no_growth and same_path(save, main_subject):
        raise ValueError("no_growth must never write the main subject")
    train_file = Path(train_path).resolve() if train_path else world / "train.txt"
    log = Path(log_path).resolve() if log_path else (
        world / "telemetry.txt" if same_path(save, main_subject)
        else Path(str(save) + ".telemetry.txt"))
    protected_data = [world / "stats.json", train_file]
    protected_data.extend(world / f"{split}{suffix}" for split in ("train", "selection", "test", "val")
                          for suffix in (".txt", "_lang.txt", "_math.jsonl"))
    if any(same_path(save, path) or same_path(log, path) for path in protected_data):
        raise ValueError("training output aliases a dataset")
    if same_path(save, log) or (source_snapshot and same_path(log, source_snapshot)):
        raise ValueError("telemetry aliases a subject/snapshot")
    data = train_file.read_bytes()
    identity = file_identity(train_file, data)
    pool = read_pool(world, "selection")
    if len(pool["data"]) < 2:
        raise ValueError("selection stream is too short")
    shell, source, source_sha = prepare_subject(
        save, source_snapshot=source_snapshot, birth=birth, no_growth=no_growth, config=config)
    progress = shell.progress.get("world")
    arm = "no_growth" if no_growth else "main"
    pool_identity = {k: v for k, v in pool.items() if k not in ("data", "language", "math")}
    if progress is None:
        if shell.progress:
            raise ValueError("different teaching stream: its queued inputs/progress need an explicit handoff")
        offset = recover_read_offset(shell.organ, data, shell.core.last_observations)
        consumed = shell.organ.bytes_read
        seen = min(len(data), consumed + int(consumed > 0 and shell.organ.unread_count > 0))
        start = {"step": shell.step, "consumed": consumed, "fed": offset,
                 "seen_offset": seen, "source_path": str(source or save), "source_sha256": source_sha,
                 "migration": "retained-prefix verified; discarded history not independently recoverable" if shell.step else "birth"}
        frozen = freeze_start(shell, save, seen_offset=seen, source_path=source or save,
                              source_sha=source_sha,
                              scope="verified repair/segment start" if shell.step else "birth")
        progress = {"version": 2, "arm": arm, "file": identity, "selection": pool_identity,
                    "read_offset": offset, "fed": offset, "consumed": consumed,
                    "seen_offset": seen, "processed": 0, "buf": b"",
                    "selection_rng": random.Random(99).getstate(), "start": start,
                    "frozen": frozen, "training_wall_seconds": 0.0, "run_wall_seconds": 0.0}
        shell.progress["world"] = progress
    else:
        validate_progress(shell, progress, data, identity)
        if progress["selection"] != pool_identity:
            raise ValueError("selection source changed; do not silently change the judge")
        if not no_growth and progress["arm"] != arm:
            raise ValueError("a no-growth control cannot become the main subject implicitly")
        load_frozen(progress["frozen"])
    if same_path(log, progress["frozen"]["path"]) or same_path(save, progress["frozen"]["path"]):
        raise ValueError("output aliases the immutable frozen origin")
    if no_growth:
        # The ONLY restricted arm: a newly imported, explicitly identified copy.
        # tick(adapt=False) suppresses trial adjudication; this instance-local
        # no-op suppresses the shell's ordinary core.develop heartbeat. No core law
        # or main instance is changed, and ordinary parameter learning remains on.
        shell.core.develop = lambda: None
        progress["arm"] = arm
        progress["control_origin"] = {"path": str(source), "sha256": source_sha,
                                      "step": shell.step, "seen_offset": progress["seen_offset"]}
    vrng = random.Random()
    vrng.setstate(rng_tuple(progress["selection_rng"]))
    run_start_step = shell.step
    consumed_start = shell.organ.bytes_read
    fed_start = progress["fed"]
    initial_processed = progress["processed"]
    window_processed = initial_processed
    window_train_wall = progress["training_wall_seconds"]
    run_start = time.perf_counter()
    provenance = {"source_sha256": source_shas(), "arm": arm, "save_path": str(save),
                  "run_start_step": run_start_step, "run_start_seen_offset": progress["seen_offset"],
                  "run_start_source_sha256": source_sha, "file": identity,
                  "selection": pool_identity, "frozen": progress["frozen"], "start": progress["start"],
                  "requested_steps": steps}
    status, failure = "completed", None
    try:
        append_record(log, "START", provenance)
        # Persist migration/origin before further life; never discard an old save
        # on a migration validation failure. This is periodic persistence, not a journal.
        validate_progress(shell, progress, data, identity)
        shell.save()
        for _ in range(steps):
            tick_start = time.perf_counter()
            if shell.paused:
                raise ShellPaused(shell.pause_reason or "shell paused")
            pos = progress["read_offset"]
            if shell.organ.unread_count < 2 and pos < len(data):
                chunk = data[pos:pos + 1500]
                shell.organ.feed(chunk)
                progress["read_offset"] += len(chunk)
                progress["fed"] += len(chunk)
            if not shell.organ.unread_count:
                status = "exhausted"
                break
            if progress["processed"] % 64 == 0:
                shell.core.growth_state["val_buffer"] = [val_experience(vrng, pool["data"]) for _ in range(16)]
                progress["selection_rng"] = vrng.getstate()
            shell.step_once(adapt=not no_growth)
            if shell.paused:
                raise ShellPaused(shell.pause_reason or "shell paused during heartbeat")
            progress["processed"] += 1
            progress["consumed"] = shell.organ.bytes_read
            progress["seen_offset"] = min(len(data), shell.organ.bytes_read + int(shell.organ.unread_count > 0))
            progress["training_wall_seconds"] += time.perf_counter() - tick_start
            if eval_every and progress["processed"] % eval_every == 0:
                row = telemetry(shell, progress, data, pool, eval_bytes)
                delta = progress["processed"] - window_processed
                wall = progress["training_wall_seconds"] - window_train_wall
                row.update(window_processed=delta, window_training_wall_seconds=wall,
                           training_ms_per_processed=1000 * wall / delta if delta else None)
                append_record(log, "TELEMETRY", row)
                window_processed = progress["processed"]
                window_train_wall = progress["training_wall_seconds"]
            if save_every and progress["processed"] % save_every == 0:
                shell.save()
        progress["run_wall_seconds"] += time.perf_counter() - run_start
        validate_progress(shell, progress, data, identity)
        shell.save()
    except (ShellPaused, OSError, MemoryError, KeyboardInterrupt) as exc:
        # Never save here: a failed feed/step/evaluation may leave partial state.
        shell.pause(exc)
        status, failure = "paused", str(exc)
    processed = shell.step - run_start_step
    wall = time.perf_counter() - run_start
    result = {"status": status, "success": status == "completed" and processed == steps,
              "requested_steps": steps, "processed": processed, "total_step": shell.step,
              "consumed": shell.organ.bytes_read - consumed_start,
              "completed_consumed": progress["consumed"] - consumed_start,
              "fed": progress["fed"] - fed_start, "total_consumed": progress["consumed"],
              "total_fed": progress["fed"], "queue_unread": shell.organ.unread_count,
              "wall_seconds": wall, "wall_denominator_processed": processed,
              "wall_ms_per_processed": 1000 * wall / processed if processed else None,
              "save_path": str(save), "failure": failure, "provenance": provenance}
    append_record(log, "SUMMARY" if result["success"] else ("PAUSED" if status == "paused" else "STOPPED"), result)
    return result


def cli(default_steps=60000, default_eval=10000):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="?", type=int, default=default_steps)
    parser.add_argument("eval_every", nargs="?", type=int, default=default_eval)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--no-growth", action="store_true")
    parser.add_argument("--birth", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    result = main(args.steps, args.eval_every, world_dir=args.world, save_path=args.save,
                  source_snapshot=args.source_snapshot, no_growth=args.no_growth,
                  birth=args.birth, log_path=args.log)
    if not result["success"]:
        raise SystemExit(2)


if __name__ == "__main__":
    cli()
