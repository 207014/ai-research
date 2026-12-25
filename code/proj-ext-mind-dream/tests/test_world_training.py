"""Regression specifications for continuous teaching and prediction-only scoring.

These tests create only temporary subjects/data. They are not training evidence
or capability claims; production subjects must never be used as test fixtures.
"""
import copy
import json
import random

import pytest

from seed.core import CoreConfig, SeedCore
from seed.organ import CharacterOrgan
from seed.persist import load_state, save_state
from seed.shell import LiveShell
from scripts import build_world, curriculum_train, world_eval, world_train


@pytest.fixture(autouse=True)
def stable_machine_signal(monkeypatch):
    # Hold environment equal across interrupted/uninterrupted controlled runs.
    import seed.core as module
    monkeypatch.setattr(module, "_available_memory_bytes", lambda: 1024 ** 3)


def config():
    return CoreConfig(seed=42, initial_nodes=3, initial_edges=3)


def world(tmp_path, data=b"abcdefghijklmno\n"):
    directory = tmp_path / "world"
    directory.mkdir()
    (directory / "train.txt").write_bytes(data)
    (directory / "val.txt").write_bytes(b"held selection sample\n")
    (directory / "val_lang.txt").write_bytes(b"held selection sample\n")
    return directory


def run(directory, steps, **kwargs):
    return world_train.main(steps, 0, world_dir=directory, config=config(), **kwargs)


def snapshot(path, data=b""):
    organ = CharacterOrgan()
    organ.feed(data)
    shell = LiveShell(organ, save_path=path, save_every=0, config=config())
    shell.load_or_birth()
    shell.save()
    return shell


def test_world_save_reload_preserves_input_and_frozen_start(tmp_path):
    directory = world(tmp_path)
    split = directory / "split.json"
    uninterrupted = directory / "whole.json"
    run(directory, 7, save_path=uninterrupted, birth=True)
    first = run(directory, 3, save_path=split, birth=True)
    before = load_state(split)
    origin = copy.deepcopy(before["progress"]["world"]["frozen"])
    second = run(directory, 4, save_path=split)
    after, whole = load_state(split), load_state(uninterrupted)
    assert first["processed"] == 3 and second["processed"] == 4
    assert after["core"] == whole["core"]
    assert after["organ"] == whole["organ"]
    assert after["progress"]["world"]["frozen"] == origin
    assert after["progress"]["world"]["read_offset"] == before["progress"]["world"]["read_offset"]
    assert after["progress"]["world"]["consumed"] == 7
    assert after["progress"]["world"]["selection_rng"] == whole["progress"]["world"]["selection_rng"]


def test_consumed_fed_processed_and_wall_denominators_are_distinct(tmp_path):
    directory = world(tmp_path, b"abcdef")
    first = run(directory, 2, birth=True)
    assert first["processed"] == first["consumed"] == 2
    assert first["fed"] == 6
    assert first["queue_unread"] == 4
    assert first["wall_denominator_processed"] == 2
    second = run(directory, 20)
    assert second["processed"] == second["consumed"] == 4
    assert second["fed"] == 0
    assert second["wall_denominator_processed"] == 4
    assert second["status"] == "exhausted" and not second["success"]
    assert "STOPPED " in (directory / "telemetry.txt").read_text(encoding="utf-8")


def test_no_growth_requires_new_isolated_path_and_explicit_snapshot(tmp_path, monkeypatch):
    directory = world(tmp_path)
    source = directory / "origin.json"
    snapshot(source)
    source_bytes = source.read_bytes()
    calls = []
    original = SeedCore.develop

    def track(core):
        calls.append(core)
        return original(core)

    monkeypatch.setattr(SeedCore, "develop", track)
    main = run(directory, 2, source_snapshot=source)
    assert len(calls) == 2  # the main subject still receives autonomous develop
    main_bytes = (directory / "subject.json").read_bytes()
    calls.clear()
    control = directory / "control.json"
    result = run(directory, 2, save_path=control, source_snapshot=source, no_growth=True)
    assert result["success"] and main["success"]
    assert calls == []
    assert source.read_bytes() == source_bytes
    assert (directory / "subject.json").read_bytes() == main_bytes
    progress = load_state(control)["progress"]["world"]
    assert progress["arm"] == "no_growth"
    assert progress["control_origin"]["sha256"] == world_eval.digest(source_bytes)
    with pytest.raises(ValueError):
        run(directory, 1, no_growth=True, source_snapshot=source)
    with pytest.raises(ValueError):
        run(directory, 1, save_path=control, source_snapshot=source, no_growth=True)
    with pytest.raises(ValueError):
        run(directory, 1, save_path=directory / "another.json", no_growth=True)
    assert source.read_bytes() == source_bytes
    assert (directory / "subject.json").read_bytes() == main_bytes


def test_paused_step_is_not_success_or_a_partial_checkpoint(tmp_path, monkeypatch, capsys):
    directory = world(tmp_path)
    original = CharacterOrgan.execute

    def fail(organ, actions):
        original(organ, actions)  # input consumed before failure
        raise OSError("injected output failure")

    monkeypatch.setattr(CharacterOrgan, "execute", fail)
    result = run(directory, 5, birth=True)
    assert result["status"] == "paused" and not result["success"]
    assert result["processed"] == 0
    assert result["consumed"] == 1
    assert result["completed_consumed"] == 0
    state = load_state(directory / "subject.json")
    assert state["step"] == state["organ"]["bytes_read"] == 0
    assert "SUMMARY " not in capsys.readouterr().out


def test_legacy_state_migrates_only_with_matching_prefix(tmp_path):
    data = b"abcdefghijklmno\n"
    directory = world(tmp_path, data)
    path = directory / "subject.json"
    shell = snapshot(path, data[:10])
    for _ in range(3):
        shell.step_once()
    old = shell.state_dict()
    old["memory"] = old["core"]["memory"].pop("experience_model")
    old.pop("progress")
    save_state(path, old)
    result = run(directory, 2)
    assert result["processed"] == 2
    state = load_state(path)
    progress = state["progress"]["world"]
    assert progress["start"]["consumed"] == 3
    assert progress["read_offset"] == 10
    assert progress["consumed"] == 5
    assert "memory" not in state
    assert state["core"]["memory"]["experience_model"]


def test_legacy_replayed_or_wrong_file_is_rejected_without_overwrite(tmp_path):
    directory = world(tmp_path, b"abcdef")
    path = directory / "subject.json"
    shell = snapshot(path, b"WRONG")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="prefix"):
        run(directory, 1)
    assert path.read_bytes() == before
    assert shell.step == 0


def learned_projection(core):
    state = core.state_dict()
    names = ("config", "input_weights", "gate_weights", "prediction_weights", "prediction_bias",
             "action_effects", "observation_effects", "conditional_effects", "rules", "memory",
             "growth_state", "search_cursor", "rewrite_count", "learning_program")
    result = {name: state[name] for name in names}
    result["nodes"] = [{k: v for k, v in node.items()
                        if k not in ("state", "machine_state", "machine_inputs")}
                       for node in state["nodes"]]
    result["edges"] = [{k: v for k, v in edge.items() if k != "trace"} for edge in state["edges"]]
    return result


def test_evaluation_during_trial_changes_neither_parameters_nor_policy(tmp_path, monkeypatch):
    shell = snapshot(tmp_path / "origin.json")
    core = shell.core
    channel = "read.bit.0"
    old = core.prediction_bias[channel]
    core.prediction_bias[channel] = old + 0.1
    core.growth_state["probation"] = [{
        "position": [channel, "parameter"], "positions": [[channel, "parameter"]],
        "kind": "parameter", "birth_step": 0, "until_step": 0, "credit": 0.0,
        "undo": [{"kind": "parameter", "field": "prediction_bias", "key": channel,
                  "old": old, "delta": 0.1}],
        "ops": [{"op": "parameter", "field": "prediction_bias", "key": channel, "value": old + 0.1}]}]
    state = core.state_dict()
    before = learned_projection(core)
    clones = []
    original = SeedCore.from_state_dict

    def capture(cls, saved):
        clone = original(saved)
        clones.append(clone)
        return clone

    monkeypatch.setattr(SeedCore, "from_state_dict", classmethod(capture))
    world_eval.seed_eval(state, b"12345", 4)
    curriculum_train.held_probe(state, n=2)
    assert len(clones) == 2
    for clone in clones:
        assert learned_projection(clone) == before
        assert clone.step_index > state["step_index"]
    assert core.state_dict() == state


def test_math_scores_whole_answer_and_terminator_not_first_digit(monkeypatch):
    # The predictor gets only the first digit right. It must not pass 12+1=13.
    case = {"a": 12, "b": 1, "op": "+", "prefix": "12+1=", "answer": "13", "id": "12+1="}
    monkeypatch.setattr(SeedCore, "from_state_dict", classmethod(lambda cls, state: object()))
    monkeypatch.setattr(world_eval, "predict_pair", lambda core, cur, nxt: ord("1"))
    result = world_eval.arithmetic_eval({}, [case])
    assert result["whole_answer_exact"] == 0
    assert result["questions"] == 1 and result["answer_bytes"] == 3
    assert result["mode"] == "teacher-forced"


def test_generated_question_ids_and_near_copy_language_never_cross_pools():
    identities = {split: set() for split in build_world.SPLITS}
    for index in range(600):
        case = build_world.arithmetic_case(index)
        identities[case["split"]].add(case["id"])
        assert build_world.math_identity(case["b"], case["a"], case["op"]) == case["id"]
    assert all(identities.values())
    assert all(not identities[a] & identities[b] for a in identities for b in identities if a != b)
    rng = random.Random(10)
    items = [("language", "".join(rng.choices("abcdefghijklmnopqrstuvxyz", k=40))) for _ in range(60)]
    items.extend(("copy", text + "x") for _, text in items[:10])
    pools, _ = build_world.split_language(items, random.Random(42), 0.2, 0.2)
    for a in pools:
        for b in pools:
            if a == b:
                continue
            for _, first in pools[a]:
                for _, second in pools[b]:
                    x, y = build_world.shingles(first), build_world.shingles(second)
                    assert len(x & y) / min(len(x), len(y)) < build_world.LEAK_OVERLAP


def test_build_refuses_existing_world_before_reading_or_writing_source(tmp_path):
    directory = world(tmp_path)
    old = (directory / "train.txt").read_bytes()
    with pytest.raises(FileExistsError):
        build_world.main(tmp_path / "nonexistent-source", directory)
    assert (directory / "train.txt").read_bytes() == old
    assert build_world.normalize("甲：你好\n\n乙：早安") == "甲：你好\n\n乙：早安"


def test_legacy_val_cannot_be_claimed_as_final_test(tmp_path):
    directory = world(tmp_path)
    with pytest.raises(ValueError, match="final-test"):
        world_eval.read_pool(directory, "test")
    assert world_eval.read_pool(directory, "selection")["role"] == "selection"


def test_ngram_sees_only_observed_prefix_including_targets_not_prefetch(tmp_path, monkeypatch):
    directory = world(tmp_path)
    run(directory, 2, birth=True)
    state = load_state(directory / "subject.json")
    assert state["progress"]["world"]["seen_offset"] == 3
    budgets = []
    original = world_eval.ngram_eval

    def capture(train, *args, **kwargs):
        budgets.append(train)
        return original(train, *args, **kwargs)

    monkeypatch.setattr(world_eval, "ngram_eval", capture)
    before = (directory / "subject.json").read_bytes()
    result = world_eval.main(directory, role="selection", n=3)
    assert budgets == [b"abc"] * 3
    assert result["train_prefix_bytes"] == 3
    assert (directory / "subject.json").read_bytes() == before


def test_curriculum_rng_buffer_and_difficulty_survive_resume(tmp_path):
    language = tmp_path / "language.txt"
    language.write_bytes(b"hello\nworld\nnext lesson\n")
    split, whole = tmp_path / "split.json", tmp_path / "whole.json"
    kwargs = {"language_path": language, "eval_every": 0, "config": config()}
    curriculum_train.main(7, save_path=whole, birth=True, log_path=tmp_path / "whole.log", **kwargs)
    curriculum_train.main(3, save_path=split, birth=True, log_path=tmp_path / "split.log", **kwargs)
    origin = copy.deepcopy(load_state(split)["progress"]["curriculum"]["frozen"])
    curriculum_train.main(4, save_path=split, log_path=tmp_path / "split.log", **kwargs)
    left, right = load_state(split), load_state(whole)
    assert left["core"] == right["core"]
    assert left["organ"] == right["organ"]
    for field in ("rng", "selection_rng", "level", "math_cursor", "language_offset", "buf", "fed", "consumed"):
        assert left["progress"]["curriculum"][field] == right["progress"]["curriculum"][field]
    assert left["progress"]["curriculum"]["frozen"] == origin


def test_telemetry_is_append_only(tmp_path):
    directory = world(tmp_path)
    log = directory / "telemetry.txt"
    log.write_text("previous evidence\n", encoding="utf-8")
    run(directory, 1, birth=True)
    previous = log.read_bytes()
    run(directory, 1)
    assert log.read_bytes().startswith(previous)
    assert log.read_text(encoding="utf-8").startswith("previous evidence\n")
