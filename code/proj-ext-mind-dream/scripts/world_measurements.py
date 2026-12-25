"""Historical C14/C16 text-window measurement and regression fixtures.

This module is not part of the live entry and has no command-line runner.
"""
from __future__ import annotations

import collections
import random
import time
from pathlib import Path

from scripts.build_world import LEAK_OVERLAP, shingles
from scripts.world_eval import append_record, byte_obs, digest, same_path, source_shas
from scripts.world_progress import file_identity, seen_prefix, validate_cursor
from seed.core import CoreConfig, SeedCore
from seed.persist import load_state, save_state
from seed.shell import LiveShell, ShellPaused
from seed.world import ClosedWorldOrgan

ROOT = Path(__file__).resolve().parents[1]


NEUTRAL_ACT = {f"write.bit.{i}": -1.0 for i in range(8)} | {"write.present": -1.0}
JUDGE_PREFIX = 24
JUDGE_WINDOW = 64   # whole sentence-window judge (prefix + answer), not full long prose
JUDGE_ITEMS = 8
RETENTION_ITEMS = 6
HELD_EVAL_ITEMS = 200


def _deep_tuple(value):
    if isinstance(value, (list, tuple)):
        return tuple(_deep_tuple(v) for v in value)
    return value


def answer_window(item, prefix_len=JUDGE_PREFIX):
    """One real answer region, including for short historical retention items."""
    if prefix_len < 1:
        raise ValueError("prefix_len must be positive")
    window = item[:JUDGE_WINDOW]
    prefix = prefix_len if len(window) > prefix_len else max(1, len(window) // 2)
    return window, prefix


def item_sequence(item: bytes, prefix_len=JUDGE_PREFIX):
    """Context-carrying whole-window experience: live the prefix, measure the rest
    of a sentence-sized window (long prose is not rolled byte-by-byte per judge)."""
    item, prefix_len = answer_window(item, prefix_len)
    seq = []
    for i in range(len(item) - 1):
        step = {"inputs": byte_obs(item[i]), "actions": dict(NEUTRAL_ACT)}
        if i >= prefix_len - 1:
            step["targets"] = byte_obs(item[i + 1])
        else:
            step["targets"] = {}
        seq.append(step)
    return {"sequence": seq, "actions": dict(NEUTRAL_ACT)}


def item_exact(state, item: bytes, prefix_len=JUDGE_PREFIX):
    item, prefix_len = answer_window(item, prefix_len)
    neutral, actions = {}, dict(NEUTRAL_ACT)
    limits = dict.fromkeys(actions, (-1.0, 1.0))
    if "world.act" in state["action_channels"]:
        from seed.world import C16WorldOrgan

        neutral = {ch: spec["neutral"] for ch, spec in C16WorldOrgan().input_semantics().items()
                   if ch.startswith("world.")}
        actions["world.act"] = 0.0
        limits["world.act"] = (0.0, 0.0)  # also silence sample.world.act inside the VM
    # Prediction/node programs can read memory and growth_inputs. Keep those
    # read-only inputs intact; adapt=False + update=False never write them. Copy
    # the executable state without copying a lifetime ledger for every question.
    light = dict(state)
    light["memory"] = {}
    light["growth_state"] = {}
    core = SeedCore.from_state_dict(light)
    core.memory = state["memory"]
    core.growth_state = state["growth_state"]
    answers = []
    for i in range(len(item) - 1):
        core.tick(byte_obs(item[i]) | neutral, forced_actions=actions, action_limits=limits,
                  traces=False, adapt=False)
        pred = core.last_predictions or {}
        core.learn(byte_obs(item[i + 1]) | neutral, update=False)
        if i >= prefix_len - 1:
            got = sum(1 << b for b in range(8) if pred.get(f"read.bit.{b}", -1.0) > 0)
            answers.append(got)
    return answer_metrics(item, prefix_len, bytes(answers))


def answer_metrics(item, prefix, predicted):
    expected = item[prefix:]
    measured = len(expected)
    correct = sum(a == b for a, b in zip(predicted, expected))
    return {"item_sha256": digest(item), "prefix_bytes": prefix,
            "window_hex": item.hex(), "expected_hex": expected.hex(),
            "predicted_hex": predicted.hex(), "measured": measured,
            "correct": correct, "exact": correct / measured if measured else None,
            "status": "measured" if measured else "unmeasured",
            "whole_correct": int(predicted == expected) if measured else None,
            "whole_answer_exact": float(predicted == expected) if measured else None,
            "mode": "teacher-forced prediction; not emitted/free-run answers"}


def ngram_items(train, items, order=2, prefix_len=JUDGE_PREFIX):
    """Train once; no counts learned from exam answers or preceding exam items."""
    if order < 1:
        raise ValueError("ngram order must be positive")
    counts = collections.defaultdict(collections.Counter)
    for i in range(len(train) - order):
        counts[train[i:i + order]][train[i + order]] += 1
    common = collections.Counter(train).most_common(1)
    fallback = common[0][0] if common else 0
    rows = []
    for item in items:
        window, prefix = answer_window(item, prefix_len)
        predicted = []
        for target in range(prefix, len(window)):
            table = counts.get(window[max(0, target - order):target])
            predicted.append(table.most_common(1)[0][0] if table else fallback)
        rows.append(answer_metrics(window, prefix, bytes(predicted)))
    return rows


def aggregate(rows):
    answered = [r for r in rows if r["measured"]]
    measured = sum(r["measured"] for r in answered)
    correct = sum(r["correct"] for r in answered)
    whole = sum(r["whole_correct"] for r in answered)
    return {"whole_answer_exact": whole / len(answered) if answered else None,
            "whole_correct": whole, "questions": len(answered),
            "unmeasured_items": len(rows) - len(answered), "items": len(rows),
            "correct": correct, "measured": measured,
            "byte_exact_diagnostic": correct / measured if measured else None,
            "statistical_unit": "question window; bytes are not independent trials",
            "rows": rows}


def load_items(path):
    return [line.encode("utf-8") for line in
            Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def selection_plan(world, progress, train):
    """Content checks cannot undo earlier selection. Keep its original sources.

    No fresh independent paper/provenance is an input to this runner, so even a
    newly shuffled or renamed historic test cannot become an acceptance exam.
    """
    selection = world / "selection_lang.txt"
    if not selection.exists():
        selection = world / "test_lang.txt"  # compatibility: selection ONLY
    candidates = load_items(selection) if selection.exists() else []
    sources = []
    exclusions = [train]
    history_complete = True
    retention = []
    for name, course in progress.items():
        if not isinstance(course, dict) or "file" not in course:
            continue
        entry = course["file"]
        path = Path(entry["path"]).resolve()
        if not path.exists():
            history_complete = False
            sources.append({**entry, "usage": f"{name}: missing historical training source"})
            continue
        identity = file_identity(path)
        if identity["sha256"] != entry["sha256"]:
            raise ValueError("historical training source changed")
        raw = path.read_bytes()
        exclusions.append(raw)  # exclude the entire source, not guessed old exposure
        sources.append({**identity, "usage": f"{name}: historical training"})
        # The old world cursor belongs to the original frozen life boundary.
        if name == "world":
            seen = course.get("seen_offset", course.get("consumed", 0))
            retention.extend(raw[:seen].split(b"\n")[:-1])
        for filename in ("val.txt", "val_lang.txt", "selection.txt", "selection_lang.txt",
                         "test.txt", "test_lang.txt"):
            pool = path.parent / filename
            if pool.exists():
                own_role = selection.name.removesuffix("_lang.txt")
                own_selection = (pool.parent == selection.parent and
                                 filename in (f"{own_role}.txt", f"{own_role}_lang.txt"))
                if not own_selection:
                    exclusions.append(pool.read_bytes())
                usage = ("historical test used by world_live v1 growth and telemetry"
                         if name == "life" and filename == "test_lang.txt"
                         and course.get("version", 1) == 1 else
                         "historical selection/evaluation; no untouched provenance")
                sources.append({**file_identity(pool), "usage": usage})
    # Keep the published test provenance even for a newly born life. Never select
    # the normal test file when an explicit selection pool exists.
    test = world / "test_lang.txt"
    if test.exists():
        sources.append({**file_identity(test),
                        "usage": "legacy test; world_live v1 selected on this filename; not a new exam"})
    # Existing splitter's normalized shingle rule, applied to the actual scored
    # window too. Short windows and contained copies must not escape by padding.
    index, signatures = {}, []
    for raw in exclusions:
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            signature = shingles(line)
            key = len(signatures)
            signatures.append(signature)
            for token in signature:
                index.setdefault(token, set()).add(key)
    kept, dropped, windows = [], 0, set()
    for item in candidates:
        independent = history_complete and len(item) > 1
        for content in (item, item[:JUDGE_WINDOW]):
            signature = shingles(content.decode("utf-8", "ignore"))
            matches = set()
            for token in signature:
                matches.update(index.get(token, ()))
            if any(len(signature & signatures[key]) / min(len(signature), len(signatures[key]))
                   >= LEAK_OVERLAP for key in matches):
                independent = False
        window_id = digest(item[:JUDGE_WINDOW])
        if independent and window_id not in windows:
            kept.append(item)
            windows.add(window_id)
        else:
            dropped += 1
    identity = file_identity(selection) if selection.exists() else None
    return kept, {"source": identity, "role": "selection; never independent acceptance",
                  "accepted_items": len(kept), "dropped_items": dropped,
                  "history_sources_complete": history_complete,
                  "historical_sources": sources,
                  "accepted_sha256": digest(b"\n".join(kept)),
                  "independent_acceptance": {"status": "refused", "questions": 0,
                      "reason": "no untouched independent paper with verified pre-use provenance supplied; historical test participated in selection",
                      "capability_claim_allowed": False}}, retention


def _check_fresh_items(items, history):
    """Reject a whole paper on a full-item OR scored-window near-copy."""
    signatures, index = [], {}

    def add(item, origin):
        signature = shingles(item.decode("utf-8", "strict"))
        key = len(signatures)
        signatures.append((signature, origin))
        for token in signature:
            index.setdefault(token, set()).add(key)

    for origin, old_items in history:
        for item in old_items:
            add(item, origin)
            # Check both directions of containment against historical windows.
            add(item[:JUDGE_WINDOW].decode("utf-8", "ignore").encode("utf-8"), origin + " (window)")
    for number, item in enumerate(items, 1):
        if len(item) < 2 or not item.decode("utf-8").strip():
            raise ValueError(f"empty/unanswerable paper question {number}")
        for part in (item, item[:JUDGE_WINDOW]):
            signature = shingles(part.decode("utf-8", "ignore"))
            matches = set()
            for token in signature:
                matches.update(index.get(token, ()))
            for key in matches:
                other, origin = signatures[key]
                if len(signature & other) / min(len(signature), len(other)) >= LEAK_OVERLAP:
                    raise ValueError(f"paper question {number} duplicates full item/scored window: {origin}")
        add(item, f"another question in this paper ({number})")
        add(item[:JUDGE_WINDOW].decode("utf-8", "ignore").encode("utf-8"),
            f"another question in this paper ({number}, window)")


def acceptance_once(subject_path, paper_path, *, provenance, history_sources,
                    output_path, expected_questions=24, matched_frozen_path=None):
    """One-shot manually isolated paper; never called by the life loop.

    provenance requires source (human origin), sha256, untouched=True and
    history_complete=True. history_sources is a nonempty list of path/sha256/role
    entries, role in training/selection/evaluation. Recorded sources and their
    existing sibling text pools must all be included. Human attestation covers
    earlier material not reconstructible from a checkpoint; it is not machine
    proof of forgotten history. Previously used papers are added automatically.
    An optional caller-supplied frozen arm must be a separate complete snapshot
    at the subject's step and with the same capability and recorded life start.

    Validation makes no predictions. After validation a no-clobber consumption
    record is installed BEFORE scoring. A failed/interrupted score still consumes
    the paper. Full items become public in that record. Only detached prediction
    states run; neither life progress, RNG, experience nor selection is written.
    """
    subject, paper, output = (Path(p).resolve() for p in (subject_path, paper_path, output_path))
    if not paper.is_relative_to(ROOT.resolve()) or not output.is_relative_to(ROOT.resolve()):
        raise ValueError("paper and output must be inside this project")
    if (not isinstance(provenance, dict) or not isinstance(provenance.get("source"), str)
            or not provenance["source"].strip()
            or provenance.get("untouched") is not True or provenance.get("history_complete") is not True):
        raise ValueError("missing paper origin/untouched attestation/complete historical provenance")
    if not history_sources:
        raise ValueError("empty historical material manifest")
    registry = ROOT / "evidence/c16/used_language_papers"
    if output.exists():
        raise FileExistsError("acceptance output already exists; never overwrite")
    subject_id = file_identity(subject)
    saved = load_state(subject)
    if saved is None or saved.get("complete", True) is not True or saved["core"].get("pending"):
        raise ValueError("acceptance needs a complete frozen subject snapshot")
    life = saved.get("progress", {}).get("life")
    if not life or "core" not in life.get("frozen", {}):
        raise ValueError("missing life training provenance or real historical frozen baseline")
    historical = life["frozen"]
    arms = {"subject": saved["core"], "frozen": historical["core"]}
    protected = [subject, paper]
    comparison = {"historical_frozen": {"role": "historical_frozen", "step": historical["step"],
                                        "steps_before_subject": saved["step"] - historical["step"]},
                  "matched_frozen": {"status": "not_supplied"}}
    progress_records = [saved["progress"]]
    if matched_frozen_path is not None:
        path = Path(matched_frozen_path).resolve()
        if any(same_path(path, other) for other in (subject, paper, output)):
            raise ValueError("matched frozen snapshot must be separate from subject, paper and output")
        identity = file_identity(path)
        if identity["sha256"] == subject_id["sha256"]:
            raise ValueError("matched frozen snapshot is a copy of the tested subject")
        matched = load_state(path)
        matched_life = (matched or {}).get("progress", {}).get("life", {})
        if (not matched or matched.get("complete") is not True or matched.get("step") != saved["step"]
                or matched.get("core", {}).get("step_index") != saved["step"]
                or not life.get("start") or matched_life.get("start") != life["start"]
                or matched_life.get("file") != life["file"]):
            raise ValueError("matched frozen snapshot must be complete, same step and same recorded life start/source")
        arms["matched_frozen"] = matched["core"]
        progress_records.append(matched["progress"])
        protected.append(path)
        comparison["matched_frozen"] = {"status": "supplied", "step": matched["step"],
                                        "snapshot": identity,
                                        "scope": "caller-supplied frozen arm; same step and recorded start/source, not proof of frozen trajectory or equal compute"}

    required = {}
    for course in (course for progress in progress_records for course in progress.values()):
        if not isinstance(course, dict) or "file" not in course:
            continue
        entry = course["file"]
        evaluation = course.get("evaluation", {})
        for old in [entry, *evaluation.get("historical_sources", []), evaluation.get("source")]:
            if old is not None:
                required.setdefault(str(Path(old["path"]).resolve()), set()).add(old["sha256"])
        # Include full training/selection/test text, not only earlier short probes.
        for split in ("train", "selection", "test", "val"):
            for suffix in (".txt", "_lang.txt"):
                sibling = Path(entry["path"]).resolve().parent / f"{split}{suffix}"
                if sibling.exists():
                    required.setdefault(str(sibling), set())
    material, manifest = {}, []
    history = []
    for entry in history_sources:
        if (not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256")
                or entry.get("role") not in ("training", "selection", "evaluation")):
            raise ValueError("historical material needs path, sha256 and role")
        path = Path(entry["path"]).resolve()
        if same_path(path, paper):
            raise ValueError("paper cannot be a historical material")
        if path.suffix.lower() != ".txt":
            raise ValueError("history_sources must name original UTF-8 text materials, not encoded score reports")
        raw = path.read_bytes()
        key = str(path)
        actual = {"path": key, "sha256": digest(raw), "bytes": len(raw)}
        if actual["sha256"] != entry["sha256"] or required.get(key, set()) - {actual["sha256"]}:
            raise ValueError(f"historical material digest mismatch: {path}")
        if not raw.strip():
            raise ValueError(f"empty historical material: {path}")
        material[key] = raw
        manifest.append({**actual, "role": entry["role"]})
        protected.append(path)
        history.append((key, [line.encode("utf-8") for line in raw.decode("utf-8").splitlines() if line.strip()]))
    if not required.keys() <= material.keys():
        raise ValueError("historical material manifest omits recorded training/selection/evaluation pools")

    from seed.world import C16WorldOrgan

    specs = [organ.describe() for organ in (ClosedWorldOrgan(), C16WorldOrgan())]
    allowed = [(set(spec.observation_channels), set(spec.action_limits)) for spec in specs]
    for role, arm in arms.items():
        if arm.get("pending"):
            raise ValueError(f"{role} has an unsettled prediction")
        capability = (set(arm["prediction_channels"]), set(arm["action_channels"]))
        if capability not in allowed:
            raise ValueError(f"{role} has incompatible text judge capability")
        if role == "matched_frozen" and capability != subject_capability:
            raise ValueError("matched frozen capability differs from subject")
        if role == "subject":
            subject_capability = capability

    train = material[str(Path(life["file"]["path"]).resolve())]
    organ = ClosedWorldOrgan()
    organ.load_state_dict(saved["organ"])
    seen = seen_prefix(life, organ)
    paper_id = file_identity(paper)
    if provenance.get("sha256") != paper_id["sha256"]:
        raise ValueError("paper digest does not match its human provenance")
    items = load_items(paper)
    if type(expected_questions) is not int or expected_questions < 1 or len(items) != expected_questions:
        raise ValueError("empty paper or unexpected question count; no partial acceptance")
    used_path = registry / f"{paper_id['sha256']}.json"
    if used_path.exists():
        raise ValueError("paper already consumed/public; use a genuinely new paper")
    protected.append(used_path)
    # Public full-paper records defeat renaming, whitespace changes and reuse of
    # previously exposed material without needing the original file to survive.
    for path in sorted(registry.glob("*.json")):
        used = load_state(path)
        history.append((str(path), [bytes.fromhex(item) for item in used["items_hex"]]))
        protected.append(path)
    if any(same_path(output, path) for path in protected):
        raise ValueError("acceptance output aliases subject, paper, history or usage record")
    _check_fresh_items(items, history)
    usage = {"status": "consumed_before_scoring", "paper_status": "public_after_use",
             "paper": paper_id, "provenance": provenance, "subject": subject_id,
             "comparison": comparison,
             "items_hex": [item.hex() for item in items], "history_sources": manifest,
             "questions": len(items), "output_path": str(output)}
    save_state(used_path, usage, overwrite=False)
    rows = {role: aggregate([item_exact(arm, item) for item in items]) for role, arm in arms.items()}
    rows["ngram"] = {str(order): aggregate(ngram_items(train[:seen], items, order))
                     for order in (1, 2, 3)}
    result = {"status": "measured", "role": "independent_once", "questions": len(items),
              "paper": paper_id, "provenance": provenance, "paper_status": "public_after_use",
              "subject": subject_id, "subject_step": saved["step"],
              "frozen_step": historical["step"], "comparison": comparison, "history_sources": manifest,
              "usage_record": str(used_path), "rows": rows,
              "train_prefix_bytes": seen, "train_prefix_sha256": digest(train[:seen]),
              "source_sha256": source_shas(), "world_measurements_sha256": file_identity(__file__)["sha256"],
              "scope": "finite paired teacher-forced text-window measurements; manual history attestation; not free-run answers, equal lifetime compute, or general language understanding",
              "general_capability_claim_allowed": False,
              "beats_frozen_on_this_paper": rows["subject"]["whole_answer_exact"] > rows["frozen"]["whole_answer_exact"],
              "beats_all_ngrams_on_this_paper": all(rows["subject"]["whole_answer_exact"] > row["whole_answer_exact"]
                                                    for row in rows["ngram"].values())}
    if "matched_frozen" in rows:
        result["beats_matched_frozen_on_this_paper"] = (
            rows["subject"]["whole_answer_exact"] > rows["matched_frozen"]["whole_answer_exact"])
    save_state(output, result, overwrite=False)
    return result


def run_legacy_measurement(steps, eval_every, *, world_dir, save_path=None,
                           source_snapshot=None, birth=False, hz=0.0, log_path=None, config=None):
    """Replay the historical measurement protocol in an explicit fixture world."""
    if type(steps) is not int or steps < 0 or type(eval_every) is not int or eval_every < 0:
        raise ValueError("steps and eval_every must be nonnegative")
    world = Path(world_dir).resolve()
    save = Path(save_path).resolve() if save_path else world / "subject.json"
    source = Path(source_snapshot).resolve() if source_snapshot else None
    if source is not None and (save_path is None or same_path(save, source) or save.exists()):
        raise ValueError("source snapshot requires an explicit NEW isolated save path; never overwrite")
    log = Path(log_path).resolve() if log_path else Path(str(save) + ".telemetry.jsonl")
    train_file = world / "train.txt"
    train = train_file.read_bytes()
    identity = {"path": str(train_file), "sha256": digest(train), "bytes": len(train)}
    protected = [p for p in world.iterdir() if p.is_file() and
                 (p.name == "stats.json" or p.suffix in (".txt", ".jsonl"))
                 and not same_path(p, log)]
    # Include named datasets even if a caller deliberately selects one as log.
    protected.extend(world / f"{split}{suffix}" for split in ("train", "selection", "test", "val")
                     for suffix in (".txt", "_lang.txt", "_math.jsonl"))
    if source:
        protected.append(source)
    if same_path(save, log) or any(same_path(out, p) for out in (save, log) for p in protected):
        raise ValueError("output aliases a dataset or source snapshot")
    organ = ClosedWorldOrgan()
    shell = LiveShell(organ, save_path=save, save_every=0,
                      config=config or CoreConfig(seed=42, learning_rate=0.04))
    if source:
        state = load_state(source)
        if state is None:
            raise FileNotFoundError(source)
        shell.load_state_dict(state)
    elif save.exists():
        shell.load_or_birth()
    elif birth:
        shell.load_or_birth()
    else:
        raise FileNotFoundError(f"no subject at {save}; pass --source-snapshot or --birth")
    progress = shell.progress.get("life")
    legacy = progress is not None and progress.get("version", 1) < 2
    if legacy and source is None:
        raise ValueError("legacy life must continue from read-only source_snapshot to a NEW isolated save")
    for course in shell.progress.values():
        if isinstance(course, dict):
            refs = [course.get("file", {}), course.get("frozen", {}),
                    course.get("continuation_source", {})]
            for ref in refs:
                if "path" in ref and any(same_path(out, ref["path"]) for out in (save, log)):
                    raise ValueError("output aliases historical training, frozen or continuation source")
    selection_items, plan, historical_retention = selection_plan(world, shell.progress, train)
    if progress is None:
        if shell.progress and not source_snapshot:
            raise ValueError("different teaching stream; explicit handoff required")
        progress = {"version": 2, "file": identity, "read_offset": 0, "fed": 0,
                    "consumed": shell.organ.bytes_read, "processed": 0,
                    "judge_rng": random.Random(99).getstate(),
                    "retention_items": [],
                    "training_wall_seconds": 0.0,
                    "frozen": {"core": shell.core.state_dict(), "step": shell.step},
                    "start": {"step": shell.step, "source": str(source_snapshot or save)},
                    "handoff_from": sorted(shell.progress.keys())}
        shell.progress["life"] = progress
    if progress["file"] != identity:
        raise ValueError("world stream identity changed; no implicit reset")
    validate_cursor(shell, progress, train)
    if legacy:
        progress["legacy_retention_items"] = progress.get("retention_items", [])
        progress["retention_items"] = []
        progress["version"] = 2
    previous_plan = progress.get("evaluation")
    if previous_plan and (previous_plan["source"] != plan["source"] or
                          previous_plan["accepted_sha256"] != plan["accepted_sha256"]):
        raise ValueError("selection source/partition changed; no implicit judge replacement")
    progress.setdefault("evaluation", plan)
    progress.setdefault("telemetry_rng", random.Random(199).getstate())
    progress["seen_offset"] = seen_prefix(progress, shell.organ)
    if not progress["retention_items"]:
        progress["retention_items"] = [it.decode("utf-8") for it in historical_retention
                                       if len(it) > 1][:RETENTION_ITEMS]
    progress.setdefault("retention_origin", {"step": progress["frozen"]["step"],
        "scope": "same historical frozen state recomputed on identical questions; no historical score invented"})
    if source:
        progress["continuation_source"] = file_identity(source)
    jr = random.Random()
    jr.setstate(_deep_tuple(progress["judge_rng"]))
    er = random.Random()
    er.setstate(_deep_tuple(progress["telemetry_rng"]))
    retention = [it.encode("utf-8") for it in progress["retention_items"]]
    # Replace the old test judge before even the first resumed autonomous tick.
    # Empty means the core's ordinary experienced-data fallback, not held-out.
    if legacy or previous_plan is None:
        shell.core.growth_state["val_buffer"] = [item_sequence(it) for it in
            jr.sample(selection_items, min(JUDGE_ITEMS, len(selection_items)))]
        progress["judge_rng"] = jr.getstate()
    run_start = time.perf_counter()
    start_step = shell.step
    status, failure = "completed", None
    try:
        append_record(log, "START", {"source_sha256": source_shas(), "file": identity,
                                     "start": progress["start"], "requested_steps": steps,
                                     "closed_loop": True, "time_channel": True,
                                     "world_measurements_sha256": digest(Path(__file__).read_bytes()),
                                     "evaluation": progress["evaluation"],
                                     "continuation_source": progress.get("continuation_source")})
        shell.save()
        period = 1.0 / hz if hz > 0 else 0.0
        for _ in range(steps):
            t0 = time.perf_counter()
            if shell.paused:
                raise ShellPaused(shell.pause_reason or "paused")
            pos = progress["read_offset"]
            if shell.organ.unread_count < 2 and pos < len(train):
                chunk = train[pos:pos + 1500]
                shell.organ.feed(chunk)
                progress["read_offset"] += len(chunk)
                progress["fed"] += len(chunk)
            if progress["processed"] % 64 == 0:
                picks = jr.sample(selection_items, min(JUDGE_ITEMS, len(selection_items)))
                shell.core.growth_state["val_buffer"] = [item_sequence(it) for it in picks]
                progress["judge_rng"] = jr.getstate()
            shell.step_once()
            progress["processed"] += 1
            progress["consumed"] = shell.organ.bytes_read
            progress["seen_offset"] = seen_prefix(progress, shell.organ)
            progress["training_wall_seconds"] += time.perf_counter() - t0
            if eval_every and progress["processed"] % eval_every == 0:
                live = shell.core.state_dict()
                frozen = progress["frozen"]["core"]
                seen = progress["seen_offset"]
                picks = er.sample(selection_items, min(HELD_EVAL_ITEMS, len(selection_items)))
                progress["telemetry_rng"] = er.getstate()
                if not retention:
                    retention = [it for it in train[:seen].split(b"\n")[:-1]
                                 if len(it) > 1][:RETENTION_ITEMS]
                    progress["retention_items"] = [it.decode("utf-8") for it in retention]
                if "retention_baseline" not in progress or len(progress["retention_baseline"]) != len(retention):
                    progress["retention_baseline"] = [item_exact(frozen, it) for it in retention]
                acceptance = progress["evaluation"]["independent_acceptance"]

                row = {"step": shell.step, "processed": progress["processed"],
                       "consumed": progress["consumed"], "fed": progress["fed"],
                       "nodes": shell.core.node_count,
                       "edges": shell.core.edge_count,
                       "rewrites": shell.core.rewrite_count,
                       "reason_counts": shell.core.growth_state.get("reason_counts", {}),
                       "agency": {"advances": shell.organ.advances,
                                  "stalls": shell.organ.stalls,
                                  "repeats": shell.organ.repeats},
                       "silence_heartbeats": shell.organ.silence,
                       "selection_contaminated": True,
                       "selection_mode": "training-disjoint selection" if selection_items else "ordinary life; experienced-data fallback; no holdout",
                       "selection_subject": aggregate([item_exact(live, it) for it in picks]),
                       "selection_frozen": aggregate([item_exact(frozen, it) for it in picks]),
                       "selection_ngram": {str(order): aggregate(ngram_items(train[:seen], picks, order))
                                           for order in (1, 2, 3)},
                       "ngram_train_prefix_bytes": seen,
                       "ngram_train_prefix_sha256": digest(train[:seen]),
                       "baseline_budget": "observed current-world prefix envelope; may include skipped transit bytes; excludes unread feed; not equal lifetime experience",
                       "independent_acceptance": acceptance,
                       # Compatibility keys explicitly refuse the obsolete held claim.
                       "held_item_subject": {**acceptance, "exact": None, "measured": 0},
                       "held_item_frozen": {**acceptance, "exact": None, "measured": 0},
                       "held_ngram2": {**acceptance, "exact": None, "measured": 0},
                       "retention_subject": [item_exact(live, it) for it in retention],
                       "retention_frozen": progress["retention_baseline"],
                       "retention_origin": progress["retention_origin"],
                       "error_ema_diagnostic": shell.core.growth_state.get("error_ema"),
                       "training_ms_per_processed":
                           1000 * progress["training_wall_seconds"] / max(1, progress["processed"])}
                append_record(log, "TELEMETRY", row)
                shell.save()
            if period:
                delay = period - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)
        shell.save()
    except (ShellPaused, OSError, MemoryError, KeyboardInterrupt) as exc:
        shell.pause(exc)
        status, failure = "paused", str(exc)
    processed = shell.step - start_step
    result = {"status": status, "success": status == "completed" and processed == steps,
              "processed": processed, "total_step": shell.step,
              "failure": failure, "wall_seconds": time.perf_counter() - run_start,
              "save_path": str(save),
              "independent_acceptance": progress["evaluation"]["independent_acceptance"],
              "capability_claim_allowed": False}
    append_record(log, "SUMMARY" if result["success"] else "PAUSED", result)
    return result
