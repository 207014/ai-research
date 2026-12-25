"""Run one autonomous life in a text and left/right world."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.world_progress import file_identity, seen_prefix, validate_cursor
from seed.core import CoreConfig
from seed.persist import load_state, save_state
from seed.shell import LiveShell, ShellPaused
from seed.world import C16WorldOrgan, mixed_trials, practice_trials


LIFE_SAVE = ROOT / "work/life/subject.json"
LIFE_TRAIN = ROOT / "work/world_v2/train.txt"
LEGACY_LIFE_VERSION = "c17-live/v1"
LIFE_VERSION = "c17-live/v2"
TIMINGS = ("visible", "short", "delayed")
SAVE_EVERY = 64
PRACTICE_REPETITIONS = (2,) * 4 + (1,) * 4
MOVEMENTS = ("left", "right", "neutral")
OUTCOMES = ("positive", "negative", "zero")
EXPLORATORY_ORIGINS = {"birth_sample", "birth_wide_goal"}
NONEXPLORATORY_ORIGINS = {"birth_neutral", "birth_goal", "local_goal", "cell_state", "program", "selection_rule", "local_return"}


class _ReceiptWorld(C16WorldOrgan):
    before_action = None  # runner-local callback, absent from organ state_dict

    def execute(self, actions):
        phase = self.phase
        if self.before_action is not None:
            # tick has settled probation and used these edges; learn/develop
            # have not yet had an opportunity to change them.
            self.before_action(phase)
        return super().execute(actions)


class _InstructionReach:
    """Time-respecting topology only, including zero-edge same-UID paths.

    Start at the tick receiving the instruction as a current observation.
    A reached UID may carry state forward or cross one nonzero directed edge
    on the receiving beat. Only the current frontier and UID roster are kept.
    Numerical influence and use by selection are outside this measurement.
    """

    def __init__(self, core):
        self.core = core
        self.uids = self.frontier = self.instruction_step = None
        self.status = "unknown"

    def before_action(self, phase):
        core = self.core
        uids = [node.uid for node in core.nodes]
        if phase == "instruction":
            self.instruction_step = core.step_index
            self.uids = set(uids)
            self.frontier = {uids[i] for i in core._contact_indices("world.instruction")
                             if core.nodes[i].last_wake == core.neural_clock - 1}
            self.status = "unknown"
            return
        self.after_beat(set(uids))
        if self.frontier is None:
            return
        arrivals = {uids[e.target] for e in core.edges
                    if e.weight != 0.0 and uids[e.source] in self.frontier
                    and core.nodes[e.target].last_wake == core.neural_clock - 1}
        self.frontier.update(arrivals)
        if phase == "query":
            reaches_motor = any(uids[i] in self.frontier for i in core._contact_indices("world.act"))
            self.status = "reachable" if reaches_motor else "unreachable"

    def after_beat(self, uids):
        if uids != self.uids:
            # A split, exit or restoration can carry state in ways UID equality
            # cannot establish. Do not infer continuity from parent or slot IDs.
            self.frontier = None


def _life_batch(index, version=LIFE_VERSION, practice_start=None):
    mixed = mixed_trials(3, seed=index, split=version, noise_alphabet=range(256))
    if practice_start is None or not 0 <= index - practice_start < len(PRACTICE_REPETITIONS):
        return mixed
    rounds = PRACTICE_REPETITIONS[index - practice_start]
    return practice_trials(index, split=version, repetitions=rounds) + mixed


def _timing_rows(*keys):
    return {timing: dict.fromkeys(keys, 0) for timing in TIMINGS}


def _batch_beats(trials, *, reaction_window):
    return sum(trial.beats(reaction_window=reaction_window) for trial in trials)


def _movement(value):
    return "left" if value < 0 else "right" if value > 0 else "neutral"


def _outcome(result):
    return "positive" if result > 0 else "negative" if result < 0 else "zero"


def _nonexplored(reaction_origin, query_origin):
    origins = {reaction_origin, query_origin}
    if origins & EXPLORATORY_ORIGINS:
        return False
    return True if origins <= NONEXPLORATORY_ORIGINS else None


def _advance_batch(shell, progress):
    body = shell.organ
    progress["batch"] += 1
    if progress["version"] == LEGACY_LIFE_VERSION:
        progress.update(version=LIFE_VERSION, reaction_start_batch=progress["batch"],
                        legacy_relations=progress["relations"],
                        relations=_timing_rows(*MOVEMENTS, *OUTCOMES),
                        reaction_movements=_timing_rows(*MOVEMENTS, "explored"))
        body.reaction_window = True
        body.last_result, body.last_outcome = 0.0, {}
        shell.attach_organ(body)  # bind the new position wire to the same core
        shell.core.start_world_evidence()
    else:
        # Finish the batch already attached to the live body before introducing new experiences.
        progress.setdefault("practice_start_batch", progress["batch"])
    body.trials = _life_batch(progress["batch"], progress["version"], progress.get("practice_start_batch"))
    body.trial_index = 0


def _validate_relation_cursor(shell, progress):
    body = shell.organ
    version, batch_index = progress["version"], progress["batch"]
    reaction = version == LIFE_VERSION
    first = progress.get("reaction_start_batch")
    if (type(batch_index) is not int or batch_index < 0 or reaction != body.reaction_window
            or (reaction and (type(first) is not int or not 0 <= first <= batch_index))
            or (not reaction and first is not None)):
        raise ValueError("invalid relation world version or batch cursor")
    batch = _life_batch(batch_index, version)
    batch_beats = _batch_beats(batch, reaction_window=reaction)
    elapsed = (first * _batch_beats(batch, reaction_window=False) + (batch_index - first) * batch_beats
               if reaction else batch_index * batch_beats)
    practice_start = progress.get("practice_start_batch")
    if practice_start is not None:
        if not reaction or type(practice_start) is not int or not first <= practice_start <= batch_index:
            raise ValueError("invalid practice start batch")
        for offset, rounds in enumerate(PRACTICE_REPETITIONS[:batch_index - practice_start]):
            extra = practice_trials(practice_start + offset, split=version, repetitions=rounds)
            elapsed += _batch_beats(extra, reaction_window=True)
        batch = _life_batch(batch_index, version, practice_start)
    world_step = (elapsed + body.phase_index +
                  _batch_beats(batch[:body.trial_index], reaction_window=reaction))
    if body.trials != batch or not shell.step == world_step == body.clock:
        raise ValueError("saved relation world position disagrees with the heartbeat")


def _lock_life(handle):
    # Closing the handle (including on process exit) releases the writer lock.
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise ValueError("cannot acquire the life writer lock; no save changed") from exc


def _life_metrics(shell):
    body, growth = shell.organ, shell.core.growth_state
    life = shell.progress["life"]
    reaction = life["version"] == LIFE_VERSION
    emissions = body.advances + body.stalls + body.stream_emissions
    sites = growth.get("lifetime", {}).values()
    families = growth.get("families", {})
    return {"text": {"consumed_bytes": body.bytes_read, "accelerations": body.advances,
                     "stalls": body.stalls, "repeats": body.repeats,
                     "emissions": emissions, "silent_beats": shell.step - emissions},
            "relations": {timing: dict(row) for timing, row in (
                life["relations"] if reaction else _timing_rows(*MOVEMENTS, *OUTCOMES)).items()},
            "legacy_relations": {timing: dict(row) for timing, row in (
                life["legacy_relations"] if reaction else life["relations"]).items()},
            "reaction_movements": {timing: dict(row) for timing, row in (
                life["reaction_movements"] if reaction else _timing_rows(*MOVEMENTS, "explored")).items()},
            "growth": {"nodes": shell.core.node_count, "edges": shell.core.edge_count,
                       "rewrites": shell.core.rewrite_count,
                       "attempts": growth.get("attempts", 0), "accepted": growth.get("accepted", 0),
                       "lifetime_opportunities": sum(site.get("opportunities", 0) for site in sites),
                       "lifetime_initiations": sum(site.get("initiations", 0) for site in sites),
                       # Family attempts increment only after the rewrite enters live probation.
                       "applied_trial_attempts": {family: families.get(family, {}).get("attempts", 0)
                                                  for family in ("add_node", "connect")},
                       **{key: len(growth.get(key, ())) for key in
                          ("probation", "neutral_grace", "delayed_credit")}},
            "growth_reasons": dict(growth.get("reason_counts", {}))}


def _metric_delta(before, after):
    return {key: _metric_delta(before.get(key, {}), value) if isinstance(value, dict)
            else value - before.get(key, 0) for key, value in after.items()}


def _tissue(core):
    sockets = {cell.uid: [] for cell in core.nodes}
    for channel in (*core.prediction_channels, *core.action_channels):
        for index in core._contact_indices(channel):
            sockets[core.nodes[index].uid].append(channel)
    return {"cells": [{"uid": cell.uid, "parent": cell.parent_uid,
                       "surface": cell.contact_path, "sockets": sockets[cell.uid]}
                      for cell in core.nodes],
            "links": [[core.nodes[e.source].uid, core.nodes[e.target].uid]
                      for e in core.edges if e.weight != 0.0]}


def main(steps=640, *, birth=False, train_path=None, corpus=False, ask=None, reply_beats=64):
    if type(steps) is not int or steps < 0 or (not steps and not ask):
        raise ValueError("steps must be a positive number of heartbeats")
    if ask is not None and (not ask or not corpus or type(reply_beats) is not int or reply_beats < 1):
        raise ValueError("a live request requires corpus mode and time to reply")
    if LIFE_SAVE.resolve() != LIFE_SAVE:
        raise ValueError("the canonical life path must not redirect to another save")
    LIFE_SAVE.parent.mkdir(parents=True, exist_ok=True)
    with LIFE_SAVE.with_suffix(".lock").open("a+b") as lock:
        _lock_life(lock)
        return _run_life(steps, birth=birth, train_path=train_path, corpus=corpus, ask=ask, reply_beats=reply_beats)


def _run_life(steps, *, birth, train_path, corpus=False, ask=None, reply_beats=64):
    if birth and LIFE_SAVE.exists():
        raise FileExistsError(f"refusing to replace {LIFE_SAVE}; omit --birth to resume")
    saved = None if birth else load_state(LIFE_SAVE)
    if saved is None and not birth:
        raise FileNotFoundError(f"no life at {LIFE_SAVE}; pass --birth for a new life")
    body = _ReceiptWorld(trials=_life_batch(0) if birth else [], reaction_window=birth)
    if birth:
        train_path = Path(train_path or LIFE_TRAIN).resolve()
    else:
        progress = saved.get("progress", {}).get("life", {})
        if (progress.get("version") not in (LEGACY_LIFE_VERSION, LIFE_VERSION)
                or saved["organ"].get("organ_id") != body.organ_id
                or saved["core"]["step_index"] != saved["step"]):
            raise ValueError("not a matching live-world checkpoint; no legacy import or reset")
        bound_path = Path(progress["file"]["path"])
        if train_path is not None and Path(train_path).resolve() != bound_path:
            raise ValueError("resume must use the training material bound to this life")
        train_path = bound_path.resolve()
    train = train_path.read_bytes()
    if not train:
        raise ValueError(f"empty training material: {train_path}")
    identity = file_identity(train_path, data=train)
    if not birth and progress["file"] != identity:
        raise ValueError(f"training material changed since this life began: {train_path}")

    shell = LiveShell(body, save_every=0,
                      config=CoreConfig(seed=42, initial_nodes=1, initial_edges=0))
    if birth:
        shell.load_or_birth()  # no path: birth only, never load a different life
        progress = {"version": LIFE_VERSION, "file": identity, "batch": 0, "reaction_start_batch": 0,
                    "read_offset": 0, "fed": 0, "consumed": 0, "seen_offset": 0,
                    "start": {"step": 0}, "processed": 0,
                    "relations": _timing_rows(*MOVEMENTS, *OUTCOMES),
                    "legacy_relations": _timing_rows(*MOVEMENTS, *OUTCOMES),
                    "reaction_movements": _timing_rows(*MOVEMENTS, "explored")}
        shell.progress["life"] = progress
        save_state(LIFE_SAVE, shell.state_dict(), overwrite=False)
    else:
        shell.load_state_dict(saved)
        del saved
        progress = shell.progress["life"]
        validate_cursor(shell, progress, train)
        _validate_relation_cursor(shell, progress)
        if (progress["read_offset"] != body.bytes_read + body.unread_count
                or progress["seen_offset"] != seen_prefix(progress, body)):
            raise ValueError("saved text world position disagrees with the heartbeat")

    if corpus and not body.stream_training:
        body.stream_training = True
        shell.attach_organ(body)
        shell.core.start_world_evidence(reason="independently_arriving_stream")
    if corpus and steps > len(train) - body.bytes_read:
        raise ValueError("corpus budget exceeds remaining source bytes")
    lesson_beats = steps
    if body.visitor is not None:
        if ask is not None or corpus:
            raise ValueError("resume the saved visitor turn with ordinary heartbeats first")
    if ask is not None:
        utterance = list(ask.encode("utf-8"))
        steps += len(utterance) + reply_beats
    shell.save_path = LIFE_SAVE
    start = committed = shell.step
    before = after = _life_metrics(shell)
    tissue_start = tissue_saved = _tissue(shell.core)
    ids = {cell.uid for cell in shell.core.nodes}
    changes, queries, practice_queries, growth_events, text_choices = [], [], [], [], []
    return_beats = []
    visitor_outputs = []
    shell.core.growth_observer = growth_events.append
    saved_growth_count = 0
    instruction_reach = _InstructionReach(shell.core)
    motor_at_query = {}
    pulse_log = []

    def observe_action(phase):
        core = shell.core
        pulse_log.append([core.step_index, core.membrane_workers,
                          [n.uid for n in core.nodes if n.last_wake == core.neural_clock - 1], core.node_count])
        if body.reaction_window:
            instruction_reach.before_action(phase)
        if phase == "query":
            # Read the live motor before the world executes it and learning starts.
            core = shell.core
            cells = core._contact_indices("world.act")
            slope = None
            if cells and cells[0] in core._contact_indices("world.result"):
                slope = core.action_offsets["world.result"]["world.act"] + sum(
                    core.conditional_effects["world.result"]["world.act"][i] * (1 + core.nodes[i].state)
                    for i in cells)
            motor_at_query.update(motor_state=[[core.nodes[i].uid, core.nodes[i].state] for i in cells],
                                  motor_emission=core.program_actions.get("world.act"),
                                  result_action_slope_before_gain=slope)

    body.before_action = observe_action
    # Match actual queries in the same block and invocation. For v2, both
    # effective world.act beats must have known non-exploratory origins.
    pending_pairs = {}
    paired = {version: _timing_rows("pairs", "switched", "both_correct", "neither_explored",
                                   "both_correct_neither_explored")
              for version in (LEGACY_LIFE_VERSION, LIFE_VERSION)}
    for row in paired[LIFE_VERSION].values():
        row["switched_neither_explored"] = 0

    def snapshot_pairs():
        return {version: {t: dict(row) for t, row in rows.items()} for version, rows in paired.items()}

    saved_pairs = snapshot_pairs()
    reaction_origin = reaction_movement = first_scored = saved_first_scored = None
    saved_reaction_start = progress.get("reaction_start_batch")
    run_start = time.perf_counter()
    failure = None
    try:
        for i in range(1, steps + 1):
            if ask is not None and i == lesson_beats + 1:
                body.visitor = {"input": utterance, "elapsed": 0, "duration": len(utterance) + reply_beats}
                body.agreement = None
            turn = body.visitor
            listening = turn is not None and turn["elapsed"] >= len(turn["input"])
            if body.trial is None:
                _advance_batch(shell, progress)
            pos = progress["read_offset"]
            if body.unread_count < 2 and pos < len(train):
                chunk = train[pos:pos + 1500]
                body.feed(chunk)
                progress["read_offset"] = progress["fed"] = pos + len(chunk)
            phase = body.phase
            trial = body.trial
            timing = trial.timing
            practice = ":practice:" in trial.instance_id
            if phase == "query":
                pair_key = (progress["batch"], body.trial_index // 4, body.trial.cue)
                instruction = body.trial.instruction
            # Only the observer pairs an actual emission with the stream location.
            next_offset = body.bytes_read + 1 if turn is None and body.unread_count >= 2 else None
            predictions, actions = shell.step_once()
            selection = shell.core.last_selection
            if turn is not None:
                visitor_outputs.append([shell.step, listening, body.last_emission,
                                        sorted(k for k,v in selection["channel_origins"].items() if v == "birth_sample")])
                if turn["elapsed"] == turn["duration"]:
                    body.visitor = None
                    body.agreement = None
            return_beats.append({"step": shell.step, "voice_origin": selection["channel_origins"]["write.present"],
                                 "samples": selection.get("return_samples", []),
                                 "changes": selection.get("return_changes", {})})
            if next_offset is not None:
                emitted = (sum(1 << bit for bit in range(8) if actions.get(f"write.bit.{bit}", -1) > 0)
                           if actions.get("write.present", -1) > 0 else None)
                text_choices.append([shell.step, next_offset, emitted])
                if body.stream_training:
                    forecast = sum(1 << b for b in range(8) if predictions[f"read.bit.{b}"] > 0.)
                    text_choices[-1] += [forecast, train[next_offset], body.agreement]
            current = {cell.uid for cell in shell.core.nodes}
            if phase in ("instruction", "reaction"):
                instruction_reach.after_beat(current)
            if current != ids:
                changes.append({"step": shell.step, "exited": sorted(ids - current),
                                "entered": [[cell.uid, cell.parent_uid] for cell in shell.core.nodes
                                            if cell.uid not in ids]})
                ids = current
            if phase == "reaction":
                reaction_origin = shell.core.last_selection["channel_origins"]["world.act"]
                reaction_movement = body.position
                if not practice:
                    row = progress["reaction_movements"][timing]
                    row[_movement(reaction_movement)] += 1
                    row["explored"] += int(reaction_origin == "birth_sample")
            if phase == "query" and practice:
                origin = shell.core.last_selection["channel_origins"]["world.act"]
                practice_queries.append({"step": shell.step, **body.last_outcome,
                                         "cue": trial.cue, "instruction": trial.instruction,
                                         "reaction_origin": reaction_origin, "query_origin": origin,
                                         "nonexplored": _nonexplored(reaction_origin, origin)})
                reaction_origin = reaction_movement = None
            elif phase == "query":
                row = progress["relations"][timing]
                action, result = body.last_outcome["action"], body.last_outcome["result"]
                row[_movement(action)] += 1
                row[_outcome(result)] += 1
                origin = shell.core.last_selection["channel_origins"]["world.act"]
                nonexplored = origin != "birth_sample"
                if body.reaction_window:
                    nonexplored = _nonexplored(reaction_origin, origin)
                    scored = {"step": shell.step, "timing": timing, **body.last_outcome}
                    if first_scored is None:
                        first_scored = scored
                    queries.append({
                        **scored, **motor_at_query,
                        "instruction_step": instruction_reach.instruction_step,
                        "instruction_to_action_reachability": instruction_reach.status,
                        "reaction_movement": reaction_movement,
                        "reaction_origin": reaction_origin, "query_origin": origin,
                        "nonexplored": nonexplored,
                    })
                    reaction_origin = reaction_movement = None
                other = pending_pairs.pop(pair_key, None)
                if other is None:
                    pending_pairs[pair_key] = instruction, action, result, nonexplored
                elif instruction == -other[0]:
                    p = paired[progress["version"]][timing]
                    p["pairs"] += 1
                    switched = other[1] * action < 0
                    p["switched"] += int(switched)
                    correct = other[2] > 0 and result > 0
                    p["both_correct"] += int(correct)
                    if nonexplored and other[3]:
                        p["neither_explored"] += 1
                        p["both_correct_neither_explored"] += int(correct)
                        if body.reaction_window:
                            p["switched_neither_explored"] += int(switched)
            progress["processed"] = shell.step
            progress["consumed"] = body.bytes_read
            progress["seen_offset"] = seen_prefix(progress, body)
            if i == steps or shell.step % SAVE_EVERY == 0:
                metrics = _life_metrics(shell)
                shell.save()
                committed, after = shell.step, metrics
                saved_growth_count = len(growth_events)
                tissue_saved = _tissue(shell.core)
                saved_pairs = snapshot_pairs()
                saved_reaction_start = progress.get("reaction_start_batch")
                saved_first_scored = first_scored
    except (ShellPaused, OSError, MemoryError, KeyboardInterrupt) as exc:
        # Reload the last complete save next time; do not commit an interrupted beat.
        failure = str(exc) or type(exc).__name__
    queries = [row for row in queries if row["step"] <= committed]
    nonexplored_relations = _timing_rows(*OUTCOMES)
    for row in queries:
        if row["nonexplored"] is True:
            nonexplored_relations[row["timing"]][_outcome(row["result"])] += 1
    return {"status": "paused" if failure else "completed", "requested_steps": steps,
            "start_step": start, "saved_step": committed, "net_steps": committed - start,
            "actual_delta": _metric_delta(before, after), "growth_at_save": after["growth"],
            "tissue_start": tissue_start, "tissue_at_save": tissue_saved,
            "reaction_start_batch": saved_reaction_start,
            "first_scored_reaction_query": saved_first_scored,
            "instruction_reachability_scope": "temporal_topology_only",
            "local_pulses_step_workers_uids_roster_size": [p for p in pulse_log if p[0] <= committed],
            "reaction_queries": queries, "nonexplored_relations": nonexplored_relations,
            "practice_queries": [row for row in practice_queries if row["step"] <= committed],
            "text_choices_step_next_offset_emission": [row for row in text_choices if row[0] <= committed],
            "action_return_beats": [row for row in return_beats if row["step"] <= committed],
            "stream_training": body.stream_training, "request": ask,
            "visitor_step_reply_emission_exploratory_ports": [row for row in visitor_outputs if row[0] <= committed],
            "growth_events": growth_events[:saved_growth_count],
            "opposite_instructions": saved_pairs[LIFE_VERSION],
            "legacy_opposite_instructions": saved_pairs[LEGACY_LIFE_VERSION],
            "identity_changes": [event for event in changes if event["step"] <= committed],
            "wall_seconds": time.perf_counter() - run_start, "failure": failure,
            "save_path": str(LIFE_SAVE), "capability_claim_allowed": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps", nargs="?", type=int)
    p.add_argument("--corpus-bytes", type=int, help="advance this many new bytes in the bound source")
    p.add_argument("--ask", help="speak to this same subject after training; capture actual emitted bytes")
    p.add_argument("--reply-beats", type=int, default=64)
    p.add_argument("--birth", action="store_true", help="create the sole save, only if absent")
    p.add_argument("--train", type=Path, help="text training source; resume uses the source bound at birth")
    args = p.parse_args()
    try:
        if args.steps is not None and args.corpus_bytes is not None:
            p.error("choose a step budget or a corpus byte budget")
        if args.corpus_bytes is None:
            result = main(640 if args.steps is None else args.steps, birth=args.birth, train_path=args.train, ask=args.ask)
        else:
            # Bound receipt memory when consuming a whole corpus. Each printed line
            # represents a durable consecutive interval in this subject's life.
            left = args.corpus_bytes
            first = True
            while True:
                size = min(left, 1024)
                result = main(size, birth=args.birth and first, train_path=args.train, corpus=True,
                              ask=args.ask if size == left else None, reply_beats=args.reply_beats)
                left -= size
                if left == 0 or result["status"] != "completed":
                    break
                print(json.dumps(result, ensure_ascii=False), flush=True)
                first = False
    except (ValueError, OSError, ShellPaused) as exc:
        p.exit(2, f"life: {exc}\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["status"] != "completed":
        raise SystemExit(2)
