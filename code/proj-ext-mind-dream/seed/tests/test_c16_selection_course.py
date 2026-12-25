"""Small isolated D2 contracts; no formal subject, teaching or acceptance run."""
import copy
from collections import Counter

import pytest

from scripts import lifetime_selection as selection
from scripts import world_measurements
from seed.core import CoreConfig, SeedCore
from seed.world import C16WorldOrgan, balanced_trials


def scheduled():
    return dict(course_trials=balanced_trials(1, split="course", noise_alphabet=range(128)),
                exam_trials=balanced_trials(1, split="exam", noise_alphabet=range(192, 256)),
                noise_alphabet=range(128, 192))


def make_buffer(tmp_path, **overrides):
    args = scheduled() | overrides
    return selection.selection_buffer(tmp_path, {}, b"old training\n", **args)


def test_balanced_actual_executions_and_full_prefix_contract(tmp_path, monkeypatch):
    executed = []
    original = C16WorldOrgan.execute

    def capture(organ, actions):
        phase, before = organ.phase, organ.observe()
        after = original(organ, actions)
        executed.append((phase, before, dict(actions), after))
        return after

    monkeypatch.setattr(C16WorldOrgan, "execute", capture)
    items = make_buffer(tmp_path, text_items=0)
    assert len(items) == 8
    spec = C16WorldOrgan().describe()
    cells = Counter()
    for index, item in enumerate(items):
        seq = item["sequence"]
        assert len(seq) == 4  # cue, two distractions, query
        actual = executed[index * 4:(index + 1) * 4]
        for step, (phase, before, actions, after) in zip(seq, actual, strict=True):
            assert step["inputs"] == before
            assert step["actions"] == actions
            assert set(before) == set(spec.observation_channels)
            assert set(actions) == set(spec.action_limits)
            assert all(-1 <= v <= 1 for v in before.values())
            assert all(v in spec.action_values[k] for k, v in actions.items())
            assert step["targets"] == ({"world.result": after["world.result"]}
                                        if phase == "query" else {})
        first, last = seq[0], seq[-1]
        cue = first["inputs"]["world.cue"]
        instruction = last["inputs"]["world.instruction"]
        action = last["actions"]["world.act"]
        cells[cue, instruction, action] += 1
        assert last["targets"] == {"world.result": cue * instruction * action}
        assert last["inputs"]["world.cue"] == last["inputs"]["world.result"] == 0
        for step in seq[1:-1]:
            obs = step["inputs"]
            byte = sum(1 << b for b in range(8) if obs[f"world.noise.bit.{b}"] > 0)
            assert 128 <= byte < 192
    assert cells == Counter({(c, i, a): 1 for c in (-1, 1)
                             for i in (-1, 1) for a in (-1, 1)})
    for left, right in zip(items[::2], items[1::2], strict=True):
        assert [s["inputs"] for s in left["sequence"]] == [
            s["inputs"] for s in right["sequence"]]
    assert Counter(it["sequence"][-1]["targets"]["world.result"] for it in items) == {-1: 4, 1: 4}


def test_targets_come_from_execute_not_an_external_answer(tmp_path, monkeypatch):
    original = C16WorldOrgan.execute

    def changed_physics(organ, actions):
        query = organ.phase == "query"
        actual = original(organ, actions)
        if query:
            actual["world.result"] = 0.25
        return actual

    monkeypatch.setattr(C16WorldOrgan, "execute", changed_physics)
    items = make_buffer(tmp_path, text_items=0)
    assert all(item["sequence"][-1]["targets"] == {"world.result": 0.25}
               for item in items)


def test_physical_partition_and_instance_collision_are_rejected(tmp_path):
    args = scheduled()
    args["course_trials"] = balanced_trials(1, split="course", noise_alphabet=(128,))
    with pytest.raises(ValueError, match="noise bytes overlap"):
        make_buffer(tmp_path, **args)
    args = scheduled()
    args["exam_trials"] = balanced_trials(1, seed=1616, split="selection", noise_alphabet=(255,))
    with pytest.raises(ValueError, match="identities overlap"):
        make_buffer(tmp_path, **args)


def test_history_filter_text_budget_and_exact_idle_padding(tmp_path):
    old = tmp_path / "history.txt"
    old.write_bytes(b"previously taught old sentence\n")
    train = b"current training stream\n"
    (tmp_path / "selection_lang.txt").write_bytes(
        old.read_bytes() + train + b"purple nebula\ncrystal asteroid\nquiet glacier\n")
    (tmp_path / "test_lang.txt").write_bytes(b"sealed text never selected\n")
    progress = {"life": {"file": world_measurements.file_identity(old)}}
    before = copy.deepcopy(progress)
    clean, plan, _ = world_measurements.selection_plan(tmp_path, progress, train)
    assert plan["dropped_items"] == 2
    items = selection.selection_buffer(tmp_path, progress, train, **scheduled())
    assert progress == before and len(items) == 10
    idle = C16WorldOrgan().observe()
    neutral_world = {k: v for k, v in idle.items() if k.startswith("world.")}
    for item, text in zip(items[8:], clean[:2], strict=True):
        reference = world_measurements.item_sequence(text)
        for step, ref in zip(item["sequence"], reference["sequence"], strict=True):
            assert step["inputs"] == ref["inputs"] | neutral_world
            assert step["targets"] == ref["targets"]
            assert step["actions"] == ref["actions"] | {"world.act": -1.0}
        assert len(item["sequence"]) < 64


def test_missing_history_keeps_relation_selection_without_text(tmp_path):
    (tmp_path / "selection_lang.txt").write_bytes(b"purple nebula\n")
    progress = {"life": {"file": {"path": str(tmp_path / "missing"), "sha256": "missing"}}}
    items = selection.selection_buffer(tmp_path, progress, b"old", **scheduled())
    assert len(items) == 8


def test_existing_val_evaluator_accepts_items_without_changing_life(tmp_path, monkeypatch):
    import seed.core as core_module
    monkeypatch.setattr(core_module, "_available_memory_bytes", lambda: 1024 ** 3)
    spec = C16WorldOrgan().describe()
    core = SeedCore(CoreConfig(seed=7, initial_nodes=3, initial_edges=0),
                    prediction_channels=spec.observation_channels,
                    action_channels=tuple(spec.action_limits))
    (tmp_path / "selection_lang.txt").write_bytes(b"purple nebula\ncrystal asteroid\n")
    core.growth_state["val_buffer"] = make_buffer(tmp_path)
    before = copy.deepcopy(core.state_dict())
    # The exact existing consequence path receives the whole sequence; with no
    # undo the two isolated copies must agree. Never run a life heartbeat here.
    advantage, mapping = core._consequence_multi([], core.growth_state["val_buffer"])
    assert (advantage, mapping) == (0.0, 0.0)
    assert core.state_dict() == before


@pytest.mark.parametrize("budget", [-1, 3, True])
def test_text_budget_is_small_and_explicit(tmp_path, budget):
    with pytest.raises(ValueError, match="text_items"):
        make_buffer(tmp_path, text_items=budget)
