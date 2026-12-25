"""Focused checks for the isolated runner, without running the historical life."""
import copy
import json

import pytest

from scripts import c17_life as c17
from scripts.world_progress import file_identity, seen_prefix
from seed.persist import load_state, save_state
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, balanced_trials


def row(instruction, action, origin, cue=1):
    return {"block": "block", "timing": "delayed", "cue": cue, "instruction": instruction,
            "instance_id": f"block:{cue}:{instruction}", "query_step": 100,
            "action": action, "choice_origin": origin, "result": cue * instruction * action}


def test_actual_results_keep_exploration_but_paired_flips_do_not():
    samples = [row(-1, 1, "birth_sample", -1), row(1, -1, "birth_sample", -1)]
    frozen = [row(-1, 1, "birth_goal"), row(1, 1, "birth_goal"), *samples]
    adapted = [row(-1, -1, "program"), row(1, 1, "selection_rule"), *samples]
    score = c17.exam_summary(frozen, adapted)["delayed"]
    assert score["frozen"]["actual"]["successes"] == 3
    assert score["adapted"]["actual"]["successes"] == 4
    assert score["adapted"]["actual"]["by_origin"]["birth_sample"]["successes"] == 2
    assert score["adapted"]["instruction_pairs"]["eligible"] == 1
    assert score["adapted"]["instruction_pairs"]["by_origin_pair"]["program|selection_rule"] == {
        "correct": 1}
    assert score["paired_instruction_flips"]["gains"] == 1


def test_wrong_reversal_and_zero_eligibility():
    wrong = [row(-1, 1, "birth_goal"), row(1, -1, "birth_goal")]
    sampled = [row(-1, -1, "birth_sample"), row(1, 1, "birth_sample")]
    score = c17.exam_summary(wrong, sampled)["delayed"]
    assert score["frozen"]["instruction_pairs"]["wrong_direction_flips"] == 1
    assert score["adapted"]["instruction_pairs"]["correct_flip_rate"] is None
    assert score["adapted"]["instruction_pairs"]["excluded"] == {"full_support_exploration": 1}
    assert score["paired_instruction_flips"]["delta"] is None
    assert score["paired_instruction_flips"]["zero_denominator_reason"]


def test_archived_exam_and_selection_noise_are_reserved():
    report = load_state(c17.LEGACY_PILOT)
    held, selection, diagnostic = c17.legacy_trials(report)
    assert {t.instance_id for t in held} == {r["instance_id"] for r in report["frozen_trials"]}
    assert len(selection) == 4 and len(diagnostic) == 32
    pools = c17.fresh_alphabets(held + selection + diagnostic)
    old = {byte for t in held + selection + diagnostic for byte in t.distractors}
    assert all(set(pool).isdisjoint(old) for pool in pools.values())
    assert len(set().union(*map(set, pools.values()))) == sum(map(len, pools.values()))


def make_text_selection():
    body = C16WorldOrgan()
    actions = dict.fromkeys(body.describe().action_limits, -1.0)
    return [{"actions": actions, "sequence": [
        {"inputs": body.observe(), "actions": actions, "targets": {"read.bit.0": target}}]}
        for target in (-1.0, 1.0)]


def test_historical_text_remains_score_only_without_invented_observations():
    old = make_text_selection()
    old.insert(0, {"sequence": [{"targets": {"world.result": 1.0}}]})
    snapshot = copy.deepcopy(old)
    selected = c17.historical_text_selection(old)
    assert len(selected) == 2
    for item, original in zip(selected, snapshot[1:], strict=True):
        assert item["sequence"] == [original["sequence"][0] | {"score_only": True}]
        assert "next_observations" not in item["sequence"][0]
    selected[0]["sequence"][0]["targets"]["read.bit.0"] = 0.0
    assert old == snapshot


@pytest.fixture
def continuation(tmp_path, monkeypatch):
    old = balanced_trials(32, seed=6741, split="course", noise_alphabet=range(128))
    body = C16WorldOrgan(trials=old, trial_index=len(old))
    source, train_file = tmp_path / "subject_130640.json", tmp_path / "train.txt"
    train = b"seed\n" + b"continuation\n" * 120
    train_file.write_bytes(train)
    life = LiveShell(body, save_every=0)
    life._birth()
    life.core.growth_state["val_buffer"] = make_text_selection()
    life.step = life.core.step_index = body.inner.clock = 130640
    body.inner.bytes_read = 99
    body.inner.queue, body.inner.cursor = list(train[:5]), 4
    body.stalls, body.repeats, body.advances = 7, 6, 2
    progress = {"file": file_identity(train_file), "read_offset": 5, "fed": 5,
                "consumed": 99, "processed": 640, "start": {"step": 130000},
                "frozen": {"core": "not a usable comparison arm"}}
    progress["seen_offset"] = seen_prefix(progress, body)
    life.progress["life"] = progress
    save_state(source, life.state_dict())
    monkeypatch.setattr(c17, "ROOT", tmp_path)
    monkeypatch.setattr(c17, "SOURCE", source)
    monkeypatch.setattr(c17, "SOURCE_SHA256", file_identity(source)["sha256"])
    monkeypatch.setattr(c17, "source_hashes", lambda: {"fixture": "test"})
    return source, train_file, tmp_path / "evidence/c17/out.json", tmp_path / "work/c17/life.json"


def test_checkpoint_precedes_both_exams_and_continues_exact_text(continuation, monkeypatch):
    source, train, output, checkpoint = continuation
    source_bytes = source.read_bytes()
    assay = c17.assay
    course = c17.course
    exam_starts = []
    selections = []

    def observe_course(lane, trials, train, **kwargs):
        selection = copy.deepcopy(lane.core.growth_state["val_buffer"])
        selections.append(selection)
        return course(lane, trials, train, **kwargs)

    def observe_exam(lane, trials, **kwargs):
        saved = load_state(checkpoint)
        assert not output.exists()
        assert saved["step"] == lane.step
        exam_starts.append(lane.step)
        return assay(lane, trials, **kwargs)

    monkeypatch.setattr(c17, "assay", observe_exam)
    monkeypatch.setattr(c17, "course", observe_course)
    result = c17.run(output, checkpoint=checkpoint, train_blocks=3, exam_blocks=3)
    assert exam_starts == [result["end"]] * 2
    assert source.read_bytes() == source_bytes
    assert json.loads(output.read_text(encoding="utf-8")) == result
    saved = load_state(checkpoint)
    progress = saved["progress"]["life"]
    assert progress["read_offset"] == progress["fed"] == 1505
    assert progress["consumed"] == saved["organ"]["inner"]["bytes_read"]
    assert bytes(saved["organ"]["inner"]["queue"]) == train.read_bytes()[4:1505]
    for key, start in {"stalls": 7, "repeats": 6, "advances": 2}.items():
        assert saved["organ"][key] >= start
    assert saved["organ"]["trial_index"] == len(saved["organ"]["trials"])
    assert result["course"]["frozen"]["heartbeats"] == result["course"]["adapted"]["heartbeats"]
    assert result["course"]["frozen"]["growth"]["delta"]["attempts"] == 0
    assert result["design"]["legacy_excluded"]["course"] == 128
    assert result["design"]["selection_items"] == 26
    assert selections[0] == selections[1]
    assert result["design"]["selection_provenance"]["relationship"]["items"] == 24
    historical = result["design"]["selection_provenance"]["historical_text"]
    assert historical["items"] == 2 and historical["sha256"] == c17.digest(selections[0][-2:])
    growth = result["course"]["adapted"]["growth"]
    assert growth["delta"]["attempts"] > 0
    assert any(r["reason"] == "local" for r in growth["receipts"])
    assert result["exam"]["frozen_rows"][0]["query_step"] == result["exam"]["adapted_rows"][0]["query_step"]
    with pytest.raises(FileExistsError):
        c17.run(output, checkpoint=checkpoint)


def test_refuses_unisolated_write_or_changed_feed(continuation):
    source, train, output, checkpoint = continuation
    with pytest.raises(ValueError, match="isolated"):
        c17.run(source.with_name("new.json"), checkpoint=checkpoint)
    train.write_bytes(b"different")
    with pytest.raises(ValueError, match="text stream"):
        c17.run(output, checkpoint=checkpoint)
    assert not output.exists() and not checkpoint.exists()
