"""Continue the isolated C16 subject through C17; save the adapting endpoint before any exam.

Both arms restore the same extant life. Only the adapting course learns; paired
exam cells run autonomously on frozen forks, with no exam feedback to either arm.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lifetime_selection import selection_buffer
from scripts.world_progress import file_identity, seen_prefix, validate_cursor
from seed.persist import load_state, save_state
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, balanced_trials, mixed_trials

SOURCE = ROOT / "work/c16/subject_130640.json"
SOURCE_SHA256 = "b316f1d02d376a427ba0a66d8e8b6a7dbc636c013aaa01c334368a4f1bbfa210"
START = 130640
LEGACY_PILOT = ROOT / "evidence/c16/lifetime_pilot.json"
TIMINGS = ("visible", "short", "delayed")
SEEDS = {"course": 176741, "selection": 171616, "exam": 178173}
AUTONOMOUS = {"birth_goal", "birth_wide_goal", "program", "selection_rule"}
FEED_BYTES = 1500


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_hashes():
    scripts = ("c17_life.py", "lifetime_selection.py", "world_measurements.py",
               "world_progress.py", "world_eval.py", "build_world.py")
    paths = [*sorted((ROOT / "seed").glob("*.py")), *(ROOT / "scripts" / p for p in scripts)]
    return {path.relative_to(ROOT).as_posix(): file_identity(path)["sha256"] for path in paths}


def legacy_trials(report):
    """Rebuild C16 nuisance inputs from the archived protocol and check its IDs."""
    if report["end"] != START:
        raise ValueError("unexpected C16 pilot endpoint")
    exam = balanced_trials(report["exam"]["blocks"], seed=8173, split="exam",
                           noise_alphabet=range(192, 256))
    selection = balanced_trials(1, seed=1616, split="selection", noise_alphabet=range(128, 192))
    diagnostic = balanced_trials(8, seed=91018, split="diagnostic_after_course",
                                 noise_alphabet=range(128, 192))
    for key in ("frozen_trials", "learned_trials"):
        if [t.instance_id for t in exam] != [row["instance_id"] for row in report[key]]:
            raise ValueError("C16 exam reconstruction disagrees with archived outcomes")
    return exam, selection, diagnostic


def fresh_alphabets(old_trials):
    old = {byte for trial in old_trials for byte in trial.distractors}
    new = [byte for byte in range(256) if byte not in old]
    if len(new) < 3:
        raise ValueError("C16 leaves no disjoint C17 nuisance alphabets")
    return {split: new[i::3] for i, split in enumerate(SEEDS)}


def historical_text_selection(buffer):
    """Retain the certified C16 text windows for scoring, not replay learning."""
    text = []
    for item in buffer:
        targets = {key for step in item["sequence"] for key in step["targets"]}
        if targets and all(key.startswith("read.") for key in targets):
            text.append(copy.deepcopy(item))
    if len(text) != 2:
        raise ValueError("C16 checkpoint must supply its two historical text selection items")
    for item in text:
        for step in item["sequence"]:
            step["score_only"] = True
            step.pop("next_observations", None)  # the historic text steps contain synthetic observations
    return text


def trial_block(trial):
    return trial.instance_id.rsplit(":", 2)[0]


def load_life():
    shell = LiveShell(C16WorldOrgan(), save_every=0)
    state = load_state(SOURCE)
    if state is None:
        raise FileNotFoundError(SOURCE)
    if state["organ"].get("organ_id") != shell.organ.organ_id:
        raise ValueError("source is not an extant C16 world")
    shell.load_state_dict(state)
    if (shell.step != START or shell.step != shell.core.step_index
            or shell.step != shell.organ.clock or shell.organ.trial is not None
            or shell.organ.phase_index != 0):
        raise ValueError("source is not the completed C16 boundary at 130640")
    return shell


def text_state(lane):
    body = lane.organ
    old = lane.progress["life"]
    return {k: old[k] for k in ("read_offset", "fed", "consumed", "processed", "seen_offset")} | {
        k: getattr(body, k) for k in ("advances", "stalls", "repeats", "clock", "silence", "cursor", "unread_count")
    } | {"queue_sha256": hashlib.sha256(bytes(body.queue)).hexdigest()}


def growth_state(core):
    growth = core.growth_state
    return {k: growth.get(k, 0) for k in ("attempts", "accepted")} | {
        k: len(growth.get(k, ())) for k in ("probation", "neutral_grace", "delayed_credit")
    } | {"nodes": core.node_count, "edges": core.edge_count, "rewrites": core.rewrite_count}


def feed(lane, train):
    progress = lane.progress["life"]
    offset = progress["read_offset"]
    if lane.organ.unread_count < 2 and offset < len(train):
        chunk = train[offset:offset + FEED_BYTES]
        lane.organ.feed(chunk)
        progress["read_offset"] += len(chunk)
        progress["fed"] += len(chunk)


def outcome(lane, trial):
    return dict(lane.organ.last_outcome, block=trial_block(trial), timing=trial.timing,
                cue=trial.cue, instruction=trial.instruction, query_step=lane.step - 1,
                choice_origin=lane.core.last_selection["channel_origins"]["world.act"])


def course(lane, trials, train, *, adapt):
    body, old = lane.organ, lane.progress["life"]
    validate_cursor(lane, old, train)
    if old["seen_offset"] != seen_prefix(old, body):
        raise ValueError("saved life seen prefix disagrees with queue")
    start, growth, text = lane.step, growth_state(lane.core), text_state(lane)
    rows, receipts = [], []
    # Append at the idle boundary; retain both the text body and its counters.
    body.trials.extend(trials)
    while body.trial is not None:
        feed(lane, train)
        query = body.trial if body.phase == "query" else None
        recent = lane.core.growth_state.get("recent", ())
        lane.step_once(adapt=adapt)
        if adapt:
            previous = {id(row) for row in recent}
            receipts.extend(copy.deepcopy(row) for row in lane.core.growth_state.get("recent", ())
                            if id(row) not in previous)
        if query is not None:
            rows.append(outcome(lane, query))
    old["processed"] += lane.step - start
    old["consumed"] = body.bytes_read
    old["seen_offset"] = seen_prefix(old, body)
    validate_cursor(lane, old, train)
    end_growth = growth_state(lane.core)
    grades = {timing: actual([r for r in rows if r["timing"] == timing]) for timing in TIMINGS}
    return {"heartbeats": lane.step - start, "rows": rows, "by_timing": grades,
            "text": {"start": text, "end": text_state(lane)},
            "growth": {"start": growth, "end": end_growth, "receipts": receipts,
                       "receipts_by_reason": dict(Counter(r["reason"] for r in receipts)),
                       "delta": {k: end_growth[k] - growth[k] for k in growth}}}


def fork(lane):
    probe = LiveShell(copy.deepcopy(lane.organ), save_every=0)
    probe.core = lane.core._clone_for_eval()
    # Frozen stepping reads growth inputs but does not update the shared ledger.
    probe.core.growth_state = lane.core.growth_state
    probe.step = lane.step
    probe.progress = {"life": {"read_offset": lane.progress["life"]["read_offset"],
                               "fed": lane.progress["life"]["fed"]}}
    return probe


def assay(lane, trials, *, train):
    """Each block shares one text/clock/core prefix; each cell forks independently."""
    groups = defaultdict(list)
    for trial in trials:
        groups[trial_block(trial)].append(trial)
    idle, rows = fork(lane), []
    idle.organ.trials, idle.organ.trial_index = [], 0
    for i, block in enumerate(groups.values()):
        if i:
            feed(idle, train)
            idle.step_once(adapt=False)  # vary the exploration draw across blocks
        for trial in block:
            probe = fork(idle)
            probe.organ.trials = [trial]
            while probe.organ.trial is not None:
                feed(probe, train)
                query = probe.organ.phase == "query"
                probe.step_once(adapt=False)
                if query:
                    rows.append(outcome(probe, trial))
    return rows


def actual(rows):
    def count(group):
        return {"queries": len(group), "successes": sum(r["result"] > 0 for r in group),
                "negative": sum(r["result"] < 0 for r in group),
                "neutral": sum(r["result"] == 0 for r in group)}

    groups = defaultdict(list)
    for row in rows:
        groups[row["choice_origin"]].append(row)
    return count(rows) | {"by_origin": {k: count(v) for k, v in groups.items()}}


def instruction_pairs(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["block"], row["cue"]]
        if row["instruction"] in group:
            raise ValueError("duplicate instruction cell in exam")
        group[row["instruction"]] = row
    eligible, excluded, kinds = {}, Counter(), Counter()
    by_origin_pair = defaultdict(Counter)
    for key, group in groups.items():
        if set(group) != {-1, 1} or group[-1]["query_step"] != group[1]["query_step"]:
            raise ValueError("instruction pairs require both signs at the same query step")
        a, b = group[-1], group[1]
        origins = {a["choice_origin"], b["choice_origin"]}
        if "birth_sample" in origins:
            kind = "full_support_exploration"
            excluded[kind] += 1
        elif not origins <= AUTONOMOUS:
            kind = "not_autonomous"
            excluded[kind] += 1
        else:
            flip = a["action"] == -b["action"] and a["action"] != 0
            correct = flip and all(r["action"] == r["cue"] * r["instruction"]
                                   and r["result"] > 0 for r in (a, b))
            eligible[key] = correct
            kind = "correct" if correct else "wrong_direction" if flip else "no_flip"
            kinds[kind] += 1
        by_origin_pair[f'{a["choice_origin"]}|{b["choice_origin"]}'][kind] += 1
    n = len(eligible)
    return eligible, {"pairs": len(groups), "eligible": n, "excluded": dict(excluded),
                      "correct_flips": kinds["correct"], "wrong_direction_flips": kinds["wrong_direction"],
                      "no_flip": kinds["no_flip"], "correct_flip_rate": kinds["correct"] / n if n else None,
                      "by_origin_pair": {k: dict(v) for k, v in by_origin_pair.items()},
                      "zero_denominator_reason": None if n else "no pair with two autonomous choices"}


def exam_summary(frozen, adapted):
    for a, b in zip(frozen, adapted, strict=True):
        if any(a[k] != b[k] for k in ("instance_id", "timing", "query_step", "cue", "instruction")):
            raise ValueError("exam arms differ in trial or query clock")
    summary = {}
    for timing in TIMINGS:
        f = [r for r in frozen if r["timing"] == timing]
        a = [r for r in adapted if r["timing"] == timing]
        fp, fs = instruction_pairs(f)
        ap, ass = instruction_pairs(a)
        common = fp.keys() & ap.keys()
        gain = sum(ap[k] and not fp[k] for k in common)
        loss = sum(fp[k] and not ap[k] for k in common)
        f_actual, a_actual = actual(f), actual(a)
        summary[timing] = {
            "frozen": {"actual": f_actual, "instruction_pairs": fs},
            "adapted": {"actual": a_actual, "instruction_pairs": ass},
            "actual_success_delta": a_actual["successes"] - f_actual["successes"],
            "paired_instruction_flips": {
                "eligible": len(common), "gains": gain, "losses": loss,
                "delta": (gain - loss) / len(common) if common else None,
                "zero_denominator_reason": None if common else "no pair autonomous in both arms"}}
    return summary


def isolated_path(path, directory):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve() / directory) or path.suffix.lower() != ".json":
        raise ValueError(f"new isolated JSON path required under {ROOT / directory}")
    if path.exists():
        raise FileExistsError(path)
    return path


def run(output, *, checkpoint=None, train_blocks=9, exam_blocks=9):
    output = isolated_path(output, "evidence/c17")
    checkpoint = isolated_path(checkpoint, "work/c17") if checkpoint is not None else None
    if any(type(n) is not int or n < 3 or n % 3 for n in (train_blocks, exam_blocks)):
        raise ValueError("course and exam need positive multiples of three blocks")
    hashes, identity = source_hashes(), file_identity(SOURCE)
    if identity["sha256"] != SOURCE_SHA256:
        raise ValueError("C16 subject SHA-256 does not match the archived continuation source")
    archived_id = file_identity(LEGACY_PILOT)
    archived = load_state(LEGACY_PILOT)
    held, selection_old, diagnostic = legacy_trials(archived)
    print("C17: restoring the adapting arm at step 130640", file=sys.stderr, flush=True)
    life = load_life()
    old_course = list(life.organ.trials)
    if ([t.instance_id for t in old_course] != [r["instance_id"] for r in archived["training_outcomes"]]):
        raise ValueError("source course disagrees with archived C16 pilot")
    alphabets = fresh_alphabets(old_course + held + selection_old + diagnostic)
    training = mixed_trials(train_blocks, seed=SEEDS["course"], split="course", noise_alphabet=alphabets["course"])
    exam = mixed_trials(exam_blocks, seed=SEEDS["exam"], split="exam", noise_alphabet=alphabets["exam"])
    train_file = Path(life.progress["life"]["file"]["path"]).resolve()
    train = train_file.read_bytes()
    feed_id = {"path": str(train_file), "sha256": hashlib.sha256(train).hexdigest(), "bytes": len(train)}
    if feed_id != life.progress["life"]["file"]:
        raise ValueError("text stream differs from the source checkpoint")
    old_selection = life.core.growth_state["val_buffer"]
    text = historical_text_selection(old_selection)
    # Text comes only from the pinned C16 checkpoint, never a file fallback or exam.
    relation = selection_buffer(train_file.parent, life.progress, train, course_trials=training,
                                exam_trials=exam, noise_alphabet=alphabets["selection"],
                                seed=SEEDS["selection"], mixed=True, text_items=0)
    selection = relation + text
    selection_provenance = {
        "relationship": {"items": len(relation), "sha256": digest(relation),
                         "source": "fresh mixed world fixed-action probes"},
        "historical_text": {"items": len(text), "sha256": digest(text), "score_only": True,
                            "source": "C16 source checkpoint core.growth_state.val_buffer",
                            "source_checkpoint_sha256": identity["sha256"],
                            "source_buffer_sha256": digest(old_selection)},
    }
    life.core.growth_state["val_buffer"] = selection
    start_config = asdict(life.core.config)
    adapted_course = course(life, training, train, adapt=True)
    end = life.step
    if checkpoint is not None:
        print(f"C17: saving adapting course endpoint at step {end} before exam", file=sys.stderr, flush=True)
        save_state(checkpoint, life.state_dict(), overwrite=False)
    checkpoint_id = file_identity(checkpoint) if checkpoint is not None else None
    adapted_exam = assay(life, exam, train=train)
    del life
    # Reload instead of keeping an alias to an experience model that can adapt.
    print("C17: restoring the same C16 source for the frozen course and exam", file=sys.stderr, flush=True)
    frozen = load_life()
    frozen.core.growth_state["val_buffer"] = selection
    frozen_course = course(frozen, training, train, adapt=False)
    if frozen.step != end or frozen_course["text"]["start"] != adapted_course["text"]["start"]:
        raise ValueError("arms did not start with matching text state and run equal heartbeats")
    frozen_exam = assay(frozen, exam, train=train)
    if (identity != file_identity(SOURCE) or feed_id != file_identity(train_file)
            or archived_id != file_identity(LEGACY_PILOT) or hashes != source_hashes()):
        raise ValueError("a recorded input changed during the run; no outcome published")
    result = {
        "protocol": "c17-isolated-life/v1", "start": START, "end": end,
        "scope": "one extant life; fresh scheduled blocks and nuisance bytes, same relation law; no release",
        "source": identity, "feed": feed_id, "legacy_pilot": archived_id, "source_sha256": hashes,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "numpy": version("numpy"), "numba": version("numba"),
                    "resource_note": "live runtime resource inputs can depend on the host"},
        "core_config_sha256": digest(start_config), "core_seed": start_config["seed"],
        "exploration_rate": start_config["exploration"], "checkpoint": checkpoint_id,
        "design": {"seeds": SEEDS, "noise_alphabets": alphabets, "course_blocks": train_blocks,
                   "exam_blocks": exam_blocks, "selection_blocks": 3, "selection_items": len(selection),
                   "selection_provenance": selection_provenance,
                   "selection_sha256": digest(selection), "course_sha256": digest([asdict(t) for t in training]),
                   "exam_sha256": digest([asdict(t) for t in exam]),
                   "legacy_excluded": {"course": len(old_course), "held": len(held),
                                       "selection": len(selection_old), "diagnostic": len(diagnostic)}},
        "course": {"frozen": frozen_course, "adapted": adapted_course},
        "exam": {"protocol": "frozen both arms; matched cell start within arm, text follows each arm's own actions",
                 "by_timing": exam_summary(frozen_exam, adapted_exam), "frozen_rows": frozen_exam,
                 "adapted_rows": adapted_exam},
    }
    save_state(output, result, overwrite=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new JSON under evidence/c17")
    parser.add_argument("--checkpoint", type=Path, help="optional new pre-exam JSON under work/c17")
    parser.add_argument("--train-blocks", type=int, default=9)
    parser.add_argument("--exam-blocks", type=int, default=9)
    args = parser.parse_args()
    result = run(args.output, checkpoint=args.checkpoint, train_blocks=args.train_blocks, exam_blocks=args.exam_blocks)
    print(json.dumps({"output": str(args.output.resolve()), "start": result["start"], "end": result["end"]}))
