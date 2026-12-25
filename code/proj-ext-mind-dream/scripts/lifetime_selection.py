"""Isolated C16 prediction selection; no teaching, core access or exam use.

Install only through the existing selection evaluator, before mixed life runs::

    life.core.growth_state["val_buffer"] = selection_buffer(
        train_file.parent, life.progress, train_file.read_bytes(),
        course_trials=training, exam_trials=exam, noise_alphabet=range(128, 192))

For that example generate training with range(128) and exam with range(192, 256).
The old pilot's range(128)/range(128, 256) leaves no disjoint selection bytes.
Pass the complete scheduled course/exam trials, not just an observed prefix.
This module never modifies those trials, progress, an organ or a living core.
The returned items are selection-contaminated, never an independent exam.
Fixed probe actions measure prediction under executed actions, not policy skill.
"""
from pathlib import Path

from scripts.world_measurements import answer_window, item_sequence, selection_plan
from seed.world import C16WorldOrgan, balanced_trials, mixed_trials


def selection_buffer(world, progress, train, *, course_trials, exam_trials,
                     noise_alphabet, seed=1616, distractors=2, text_items=2, mixed=False):
    """Return 8 legacy or 24 mixed relation items, plus up to two clean texts.

    Each four-cell instance is probed in separate in-memory worlds with both
    precommitted legal actions. Neither action depends on cue or instruction.
    Prefix steps carry no scored targets; only the actual query consequence is
    measured, as one contextual item by SeedCore._exp_eval. No core is called.

    With mixed=True, return all 24 cell/action probes across three timings,
    plus at most two text items. The consumer must evaluate the complete curated
    buffer, including delayed credit; a last-16-item slice loses conditions.
    The default remains eight separate original two-distractor probes.

    Each relation step has a fresh, complete ``next_observations`` returned by
    execute, independent of the sparse ``targets`` used for scoring. Mixed text
    also executes an idle C16WorldOrgan with silent actions: its inputs, time
    wires and next readings are real observations, even during unscored prefix
    steps. Text scoring keeps the same measured region and read channels, with
    values taken from the actual next observation.

    Text uses the existing history-aware selection_plan, never acceptance_once.
    Default C16 text retains item_sequence's old inputs/targets and idle world
    padding; each step explicitly sets ``score_only=True`` and omits unknown
    ``next_observations``. A runner must honor that marker instead of inventing
    sensory consequences or learning from its synthetic clock/silence values.
    No selection input is fed to life, experience buffers, progress or the
    teaching organ here.
    """
    if type(text_items) is not int or not 0 <= text_items <= 2:
        raise ValueError("text_items must be an integer from zero to two")
    if type(mixed) is not bool:
        raise ValueError("mixed must be a boolean")
    alphabet = tuple(noise_alphabet)
    # Validate bytes/distractor count/seed through the world's canonical API.
    if mixed:
        if distractors != 2 or type(distractors) is not int:
            raise ValueError("mixed timing fixes distractors at zero, one and two")
        trials = mixed_trials(3, seed=seed, split="selection", noise_alphabet=alphabet)
    else:
        trials = balanced_trials(1, seed=seed, split="selection",
                                 distractors=distractors, noise_alphabet=alphabet)
    reserved = tuple(course_trials) + tuple(exam_trials)
    reserved_ids = {trial.instance_id for trial in reserved}
    reserved_bytes = {byte for trial in reserved for byte in trial.distractors}
    if set(alphabet) & reserved_bytes:
        raise ValueError("selection noise bytes overlap course/exam; repartition all three")
    if {trial.instance_id for trial in trials} & reserved_ids:
        raise ValueError("selection instance identities overlap course/exam")

    idle = C16WorldOrgan()
    neutral_actions = {key: -1.0 for key in idle.describe().action_limits}
    buffer = []
    for trial in trials:
        # Both actions were fixed before any observations. Every cell gets
        # exactly one of each; balanced_trials also matches nuisance/clock.
        for probe_action in (-1.0, 1.0):
            organ = C16WorldOrgan(trials=[trial])
            sequence = []
            while organ.phase != "result":
                query = organ.phase == "query"
                inputs = organ.observe()
                actions = dict(neutral_actions)
                if query:
                    actions["world.act"] = probe_action
                consequence = organ.execute(actions)
                sequence.append({"inputs": inputs, "actions": actions,
                                 "next_observations": dict(consequence),
                                 "targets": {"world.result": consequence["world.result"]}
                                 if query else {}})
            buffer.append({"sequence": sequence, "actions": dict(neutral_actions)})

    if text_items:
        clean, _, _ = selection_plan(Path(world), progress, train)
        neutral_world = {key: value for key, value in idle.observe().items()
                         if key.startswith("world.")}
        for text in clean[:text_items]:
            item = item_sequence(text)
            item["actions"] = dict(neutral_actions)
            if mixed:
                organ = C16WorldOrgan()
                organ.feed(answer_window(text)[0])
            for step in item["sequence"]:
                step["actions"] = dict(neutral_actions)
                if mixed:
                    step["inputs"] = organ.observe()
                    consequence = organ.execute(step["actions"])
                    step["next_observations"] = dict(consequence)
                    step["targets"] = {channel: consequence[channel]
                                       for channel in step["targets"]}
                else:
                    step["inputs"].update(neutral_world)
                    step["score_only"] = True
            buffer.append(item)
    return buffer
