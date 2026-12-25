from __future__ import annotations

import numpy as np

from insight_experiment import (
    BindingEpisode,
    InsightConfig,
    _feedback_for_step,
    _shell_baselines,
    advance_episode,
    field_config,
)
from inverse_entropy_field import InverseEntropyField


def test_binding_episode_padding_delivers_query_feedback() -> None:
    episode = BindingEpisode(cue=1, distractors=(5, 6))
    sequence = episode.tokens(delay_steps=4)
    query_index = sequence.index(11)
    feedback = _feedback_for_step(sequence, query_index + 4, 4, 16)

    assert feedback[1] == 1.0
    assert np.sum(feedback) == 1.0


def test_shell_baseline_reports_local_majority_floor() -> None:
    train = [BindingEpisode(cue=value, distractors=(5,)) for value in (1, 2, 3, 4)]
    heldout = [BindingEpisode(cue=value, distractors=(6, 7, 8, 9, 10, 5)) for value in (1, 2, 3, 4)]
    baseline = _shell_baselines(train, heldout, vocab_size=16)

    assert baseline["shell0_query_top1"] == 0.25
    assert baseline["shell1_query_top1"] == 0.25
    assert baseline["shell1_query_majority_token"] == 1.0


def test_frozen_binding_measurement_does_not_change_digest() -> None:
    config = InsightConfig(train_episodes=1, heldout_episodes=1, delay_steps=4)
    field = InverseEntropyField(field_config(config), seed=7)
    advance_episode(
        field,
        BindingEpisode(cue=1, distractors=(5, 6)),
        learning=True,
        teacher_feedback=True,
    )
    before = field.parameter_digest()

    advance_episode(
        field,
        BindingEpisode(cue=2, distractors=(7, 8, 9, 10, 5, 6)),
        learning=False,
        teacher_feedback=False,
    )

    assert field.parameter_digest() == before
