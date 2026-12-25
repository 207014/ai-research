"""Mixed environment/selection contracts only; no life run or examination."""
import copy
import json
from collections import Counter, defaultdict

import pytest

from scripts import lifetime_selection as selection
from scripts.world_measurements import item_sequence
from seed import world as world_module
from seed.world import C16WorldOrgan, WorldTrial, balanced_trials


def mixed(blocks=3, **kwargs):
    return world_module.mixed_trials(
        blocks, **(dict(seed=17, split="course", noise_alphabet=range(128)) | kwargs))


def selection_args():
    return dict(course_trials=mixed(),
                exam_trials=mixed(split="exam", noise_alphabet=range(192, 256)),
                noise_alphabet=range(128, 192))


def test_each_block_has_one_timing_and_each_three_blocks_cover_all_timings():
    trials = mixed(6)
    assert trials == mixed(6)
    assert len(trials) == len({trial.instance_id for trial in trials}) == 24
    timings = []
    for start in range(0, len(trials), 4):
        block = trials[start:start + 4]
        assert len({trial.timing for trial in block}) == 1
        assert len({trial.distractors for trial in block}) == 1
        assert Counter((t.cue, t.instruction) for t in block) == {
            (c, i): 1 for c in (-1, 1) for i in (-1, 1)}
        timings.append(block[0].timing)
    assert all(set(timings[i:i + 3]) == {"visible", "short", "delayed"}
               for i in (0, 3))
    assert {len(t.distractors) for t in trials if t.timing == "visible"} == {0}
    assert {len(t.distractors) for t in trials if t.timing == "short"} == {1}
    assert {len(t.distractors) for t in trials if t.timing == "delayed"} == {2}
    assert {t.instance_id for t in trials}.isdisjoint(
        t.instance_id for t in mixed(6, split="selection"))
    assert {t.instance_id for t in trials}.isdisjoint(
        t.instance_id for t in balanced_trials(6, seed=17, split="course"))
    assert mixed(0) == []


@pytest.mark.parametrize("blocks", [-3, 1, 2, 4, True])
def test_mixed_rejects_partial_timing_groups(blocks):
    with pytest.raises(ValueError, match="blocks"):
        mixed(blocks)


@pytest.mark.parametrize("overrides", [dict(seed=True), dict(split=""),
                                     dict(noise_alphabet=()), dict(noise_alphabet=(256,))])
def test_mixed_validates_namespace_and_raw_noise(overrides):
    with pytest.raises(ValueError):
        mixed(**overrides)


@pytest.mark.parametrize("timing,noise", [("unknown", (1,)), ("visible", (1,)),
                                        ("short", ()), ("short", (1, 2)),
                                        ("delayed", ()), ("visible", (256,))])
def test_trial_rejects_inconsistent_timing(timing, noise):
    with pytest.raises(ValueError):
        WorldTrial("invalid", 1, -1, noise, timing)


def test_visible_cue_is_at_query_and_timing_cannot_predict_the_answer():
    matched = defaultdict(list)
    for trial in mixed():
        organ = C16WorldOrgan(trials=[trial])
        prefix = []
        while organ.phase != "query":
            assert organ.describe().targets == {}
            prefix.append(organ.observe())
            organ.execute({"world.act": 1.0})
            assert organ.last_outcome == {}
        query = organ.observe()
        assert query["world.cue"] == (trial.cue if trial.timing == "visible" else 0.0)
        assert query["world.instruction"] == trial.instruction
        assert query["world.result"] == 0.0
        assert organ.describe().targets == {"world.result": 1.0}
        assert len(prefix) == len(trial.distractors) + 1
        # Remove just the legitimate cue; clock, noise, phases and instruction
        # must be identical for opposite answers within each timing condition.
        matched[trial.timing, trial.instruction].append(
            (trial.cue * trial.instruction, query | {"world.cue": 0.0}))
        actual = organ.execute({"world.act": -1.0})
        assert actual["world.result"] == -trial.cue * trial.instruction
        assert actual["world.result.present"] == 1.0
        organ.execute({})
        assert organ.phase == "idle"
    for pair in matched.values():
        assert {answer for answer, _ in pair} == {-1, 1}
        assert pair[0][1] == pair[1][1]


def test_mixed_serialization_and_legacy_trial_defaults():
    legacy = WorldTrial("legacy", 1, -1, (17, 18))
    assert legacy.timing == "delayed"
    old = C16WorldOrgan(trials=[legacy]).state_dict()
    old["trials"][0].pop("timing", None)
    restored = C16WorldOrgan()
    restored.load_state_dict(old)
    assert restored.trial == legacy
    for trial in mixed():
        organ = C16WorldOrgan(trials=[trial])
        organ.feed(b"continuing body")
        while organ.phase != "idle":
            clone = C16WorldOrgan()
            clone.load_state_dict(json.loads(json.dumps(organ.state_dict())))
            assert clone.trial.timing == trial.timing
            assert clone.observe() == organ.observe()
            assert clone.execute({"world.act": 1.0}) == organ.execute({"world.act": 1.0})
            assert clone.state_dict() == organ.state_dict()


def test_mixed_selection_returns_all_twenty_four_balanced_probes(tmp_path):
    items = selection.selection_buffer(tmp_path, {}, b"old", mixed=True,
                                       text_items=0, **selection_args())
    assert len(items) == 24
    cells = Counter()
    for item in items:
        sequence = item["sequence"]
        cue, noise_count = None, 0
        scored = 0
        for index, step in enumerate(sequence):
            inputs, actual = step["inputs"], step["next_observations"]
            assert set(actual) == set(C16WorldOrgan().describe().observation_channels)
            assert actual is not inputs and actual is not step["targets"]
            if index + 1 < len(sequence):
                assert actual == sequence[index + 1]["inputs"]
                assert actual is not sequence[index + 1]["inputs"]
            if inputs["world.phase.cue"] > 0:
                cue, noise_count = inputs["world.cue"], 0
            if inputs["world.phase.noise"] > 0:
                noise_count += 1
            if inputs["world.phase.query"] > 0:
                scored += 1
                timing = ("visible", "short", "delayed")[noise_count]
                instruction, action = inputs["world.instruction"], step["actions"]["world.act"]
                cells[timing, cue, instruction, action] += 1
                assert step["targets"] == {"world.result": actual["world.result"]}
                assert actual["world.result"] == cue * instruction * action
            else:
                assert step["targets"] == {}
        assert scored == 1
    assert cells == Counter({(t, c, i, a): 1 for t in ("visible", "short", "delayed")
                             for c in (-1, 1) for i in (-1, 1) for a in (-1, 1)})


@pytest.mark.parametrize("use_mixed", [False, True])
def test_actual_is_fresh_execute_result_and_score_is_only_query_result(tmp_path, monkeypatch, use_mixed):
    captured = []
    returned = []
    original = C16WorldOrgan.execute

    def record(organ, actions):
        phase = organ.phase
        result = original(organ, actions)
        if phase == "query":
            result["world.result"] = 0.25
        captured.append(copy.deepcopy(result))
        returned.append(result)
        return result

    monkeypatch.setattr(C16WorldOrgan, "execute", record)
    items = selection.selection_buffer(tmp_path, {}, b"old", mixed=use_mixed,
                                       text_items=0, **selection_args())
    steps = [step for item in items for step in item["sequence"]]
    assert [step["next_observations"] for step in steps] == captured
    assert all(step["targets"] == {"world.result": 0.25}
               for step in steps if step["inputs"]["world.phase.query"] > 0)
    for step, result in zip(steps, returned, strict=True):
        assert step["next_observations"] is not result
        result["world.result"] = -0.5
    assert [step["next_observations"] for step in steps] == captured


def test_mixed_selection_preserves_sources_and_rejects_partition_collisions(tmp_path):
    args = selection_args()
    before = copy.deepcopy(args)
    progress = {"untouched": {"step": 3}}
    selection.selection_buffer(tmp_path, progress, b"old", mixed=True, text_items=0, **args)
    assert args == before and progress == {"untouched": {"step": 3}}
    with pytest.raises(ValueError, match="noise bytes overlap"):
        selection.selection_buffer(tmp_path, progress, b"old", mixed=True, text_items=0,
                                   **(args | {"course_trials": mixed(noise_alphabet=(128,))}))
    collision = mixed(seed=1616, split="selection", noise_alphabet=(255,))
    with pytest.raises(ValueError, match="identities overlap"):
        selection.selection_buffer(tmp_path, progress, b"old", mixed=True, text_items=0,
                                   **(args | {"exam_trials": collision}))


@pytest.mark.parametrize("overrides", [dict(mixed=1), dict(mixed=True, distractors=1)])
def test_selection_rejects_ambiguous_mixed_options(tmp_path, overrides):
    with pytest.raises(ValueError, match="mixed"):
        selection.selection_buffer(tmp_path, {}, b"old", **selection_args(), **overrides)


def test_default_selection_still_has_eight_original_two_distractor_items(tmp_path):
    items = selection.selection_buffer(tmp_path, {}, b"old", text_items=0, **selection_args())
    assert len(items) == 8
    assert all(len(item["sequence"]) == 4 for item in items)


def test_legacy_text_is_explicitly_score_only_with_unchanged_semantics(tmp_path):
    texts = [b"purple nebula\n", b"crystal asteroid\n"]
    (tmp_path / "selection_lang.txt").write_bytes(b"".join(texts))
    items = selection.selection_buffer(tmp_path, {}, b"old training\n",
                                       **selection_args())
    assert len(items) == 10
    clean, _, _ = selection.selection_plan(tmp_path, {}, b"old training\n")
    neutral_world = {k: v for k, v in C16WorldOrgan().observe().items() if k.startswith("world.")}
    for item, text in zip(items[8:], clean[:2], strict=True):
        reference = item_sequence(text)
        for step, ref in zip(item["sequence"], reference["sequence"], strict=True):
            assert step["score_only"] is True
            assert "next_observations" not in step
            assert step["inputs"] == ref["inputs"] | neutral_world
            assert step["targets"] == ref["targets"]
            assert step["actions"] == ref["actions"] | {"world.act": -1.0}


def test_mixed_text_records_complete_executed_idle_world_and_preserves_score_region(tmp_path, monkeypatch):
    texts = ["蓝色 nebula and distant stars\n".encode(),
             b"crystal asteroid through quiet night " * 3 + b"\n"]
    (tmp_path / "selection_lang.txt").write_bytes(b"".join(texts))
    captured = []
    original = C16WorldOrgan.execute

    def record(organ, actions):
        idle = organ.phase == "idle"
        before = organ.observe()
        after = original(organ, actions)
        if idle:
            captured.append((before, dict(actions), after, copy.deepcopy(after)))
        return after

    monkeypatch.setattr(C16WorldOrgan, "execute", record)
    items = selection.selection_buffer(tmp_path, {}, b"old training\n",
                                       mixed=True, **selection_args())
    assert len(items) == 26
    clean, _, _ = selection.selection_plan(tmp_path, {}, b"old training\n")
    offset = 0
    for item, text in zip(items[24:], clean[:2], strict=True):
        reference = item_sequence(text)
        assert len(item["sequence"]) == len(reference["sequence"]) < 64
        for index, (step, ref) in enumerate(zip(item["sequence"], reference["sequence"], strict=True)):
            before, actions, returned, after = captured[offset]
            offset += 1
            assert step["inputs"] == before
            assert step["actions"] == actions == ref["actions"] | {"world.act": -1.0}
            assert step["next_observations"] == after
            assert set(after) == set(C16WorldOrgan().describe().observation_channels)
            assert step["next_observations"] is not returned
            assert step["next_observations"] is not step["targets"]
            assert step.get("score_only", False) is False
            assert step["targets"] == {channel: after[channel] for channel in ref["targets"]}
            assert after["read.clock"] == (index + 1) / 32.0 - 1.0
            assert after["read.silence"] == -1.0  # text was present throughout
            byte = sum(1 << bit for bit in range(8) if after[f"read.bit.{bit}"] > 0)
            assert after["read.present"] == 1.0 and byte == text[index + 1]
            if index + 1 < len(item["sequence"]):
                assert after == item["sequence"][index + 1]["inputs"]
    assert offset == len(captured)
    for _, _, returned, _ in captured:
        returned["read.clock"] = 0.123
    assert [step["next_observations"] for item in items[24:] for step in item["sequence"]] == [
        after for _, _, _, after in captured]
