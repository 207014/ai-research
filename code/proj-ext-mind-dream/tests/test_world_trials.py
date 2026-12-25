"""Exercise world schedules and physics in isolation."""
from dataclasses import replace

import pytest

from seed import world


@pytest.mark.parametrize("repetitions", [0, 1, 2])
def test_practice_repetitions_are_two_balanced_visible_pairs(repetitions):
    trials = world.practice_trials(17, split="course", repetitions=repetitions)
    assert len(trials) == len({trial.instance_id for trial in trials}) == 4 * repetitions
    assert trials == world.practice_trials(17, split="course", repetitions=2)[:len(trials)]
    assert all(t.timing == "visible" and not t.distractors for t in trials)
    assert all(":practice:" in t.instance_id for t in trials)
    expected = {frozenset({(-1, 1), (1, 1)}), frozenset({(1, -1), (1, 1)})}
    for start in range(0, len(trials), 4):
        assert {frozenset((t.cue, t.instruction) for t in trials[i:i + 2])
                for i in (start, start + 2)} == expected


def test_practice_randomizes_order_of_conditions_and_each_pair():
    orders = set()
    for index in range(32):
        trials = world.practice_trials(index, split="course", repetitions=1)
        orders.add(tuple((t.cue, t.instruction) for t in trials))
    assert len(orders) == 8  # two condition orders, two orders within each pair


def test_practice_ids_are_disjoint_and_mixed_schedule_is_unchanged():
    args = dict(seed=17, split="course", noise_alphabet=range(128))
    old = world.mixed_trials(3, **args)
    blocks = [
        ("visible", (), [(1, 1), (1, -1), (-1, -1), (-1, 1)]),
        ("short", (53,), [(1, -1), (1, 1), (-1, -1), (-1, 1)]),
        ("delayed", (59, 82), [(1, -1), (1, 1), (-1, -1), (-1, 1)]),
    ]
    assert old == [
        world.WorldTrial(f"course:17:mixed:{block}:{cue}:{instruction}",
                         cue, instruction, noise, timing)
        for block, (timing, noise, cells) in enumerate(blocks)
        for cue, instruction in cells
    ]
    practice = [t for index, split in [(17, "course"), (18, "course"), (17, "exam")]
                for t in world.practice_trials(index, split=split, repetitions=2)]
    assert world.mixed_trials(3, **args) == old
    combined = old + world.balanced_trials(3, **args) + practice
    assert len({t.instance_id for t in combined}) == len(combined)


def test_practice_local_policies_earn_reward_from_real_query_movement():
    trials = world.practice_trials(17, split="course", repetitions=2)

    def scores(choose):
        organ = world.C16WorldOrgan(trials=trials, reaction_window=True)
        rewards = []
        while organ.trial is not None:
            observation = organ.observe()
            if organ.phase == "instruction":
                instruction = observation["world.instruction"]
            if organ.phase == "query":
                assert observation["world.instruction"] == 0.0
                action = choose(observation["world.cue"], instruction)
                rewards.append(organ.execute({"world.act": action})["world.result"])
            else:
                organ.execute({})
        return rewards

    for side in (-1, 1):
        rewards = scores(lambda cue, instruction: side)
        assert all(sorted(rewards[i:i + 2]) == [-1, 1] for i in range(0, len(trials), 2))
    assert scores(lambda cue, instruction: 0) == [0] * len(trials)
    for axis, choose in enumerate((lambda cue, instruction: cue,
                                   lambda cue, instruction: instruction)):
        rewards = scores(choose)
        for start in range(0, len(trials), 2):
            pair = trials[start:start + 2]
            varies = len({(t.cue, t.instruction)[axis] for t in pair}) == 2
            assert sum(rewards[start:start + 2]) == (2 if varies else 0)
    assert scores(lambda cue, instruction: cue * instruction) == [1] * len(trials)


def test_practice_identity_is_metadata_across_all_phases():
    trial = world.practice_trials(17, split="course", repetitions=1)[0]
    practice = world.C16WorldOrgan(trials=[trial], reaction_window=True)
    renamed = world.C16WorldOrgan(trials=[replace(trial, instance_id="other")],
                                  reaction_window=True)
    while practice.trial is not None:
        assert practice.describe() == renamed.describe()
        assert practice.input_semantics() == renamed.input_semantics()
        assert practice.observe() == renamed.observe()
        assert practice.execute({"world.act": 1}) == renamed.execute({"world.act": 1})
    assert practice.last_outcome["instance_id"] == trial.instance_id
    assert renamed.last_outcome["instance_id"] == "other"


@pytest.mark.parametrize("repetitions", [-1, 3, True])
def test_practice_repetition_limit(repetitions):
    with pytest.raises(ValueError, match="repetitions"):
        world.practice_trials(17, split="course", repetitions=repetitions)
