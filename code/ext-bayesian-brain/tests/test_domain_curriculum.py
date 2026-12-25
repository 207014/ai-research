import json
import math

import pytest
from collections import Counter

from brain3.pretraining_policy import (
    curriculum_domain_ranges, curriculum_epoch_order, curriculum_domain,
    curriculum_lr_multiplier, advance_domain_curriculum,
)

SPEC = {
    "priority_domain": "chinese",
    "priority_weights": {"chinese": .625, "english": .125, "math": .125, "code": .125},
    "balanced_weights": {"chinese": .25, "english": .25, "math": .25, "code": .25},
    "priority_lr_multiplier": 1.25, "ramp_language_blocks": 256,
    "release_priority_ce_gain": .25, "release_confirmations": 3,
}


def test_course_handoff_uses_base_lr_instead_of_last_chinese_batch_lr():
    from brain3.pretraining_policy import handoff_base_learning_rate
    progress = {'selected_lr':1.5e-6, 'adaptive_lr':{'current_factor':.5}}
    assert handoff_base_learning_rate(progress, 3.675e-6) == pytest.approx(7.5e-7)
    assert handoff_base_learning_rate({}, 1e-6) == 1e-6
    with pytest.raises(ValueError):
        handoff_base_learning_rate({'selected_lr':1e-6,'adaptive_lr':{'current_factor':-1}}, 1e-6)


def test_exact_domain_budget_and_deterministic_resume():
    corpus = {
        "train_layout": "contiguous domain ranges in metadata order",
        "train_blocks": 64,
        "quota_train_blocks": dict.fromkeys(SPEC["priority_weights"], 16),
        "val_blocks_interleaved_across": list(SPEC["priority_weights"]),
    }
    ranges = curriculum_domain_ranges(corpus)
    order = curriculum_epoch_order(ranges, SPEC["priority_weights"], 42)
    assert Counter(curriculum_domain(int(row), ranges) for row in order) == {
        "chinese": 40, "english": 8, "math": 8, "code": 8,
    }
    assert min(Counter(int(row) for row in order if row < 16).values()) == 2
    resumed = curriculum_epoch_order(ranges, SPEC["priority_weights"], 42)
    assert order[31:].tolist() == resumed[31:].tolist()
    balanced = curriculum_epoch_order(ranges, SPEC["balanced_weights"], 43)
    assert len(set(balanced.tolist())) == 64


def test_only_chinese_gets_smooth_lr_increase_and_release():
    state = {"phase": "priority", "release_streak": 0, "phase_start_language_blocks": 0}
    assert curriculum_lr_multiplier(SPEC, state, "chinese", 0) == 1
    assert curriculum_lr_multiplier(SPEC, state, "chinese", 128) == 1.125
    assert curriculum_lr_multiplier(SPEC, state, "chinese", 256) == 1.25
    for domain in ("english", "math", "code"):
        assert curriculum_lr_multiplier(SPEC, state, domain, 100000) == 1
    state.update(phase="balanced", phase_start_language_blocks=1000)
    assert curriculum_lr_multiplier(SPEC, state, "chinese", 1000) == 1.25
    assert curriculum_lr_multiplier(SPEC, state, "chinese", 1256) == 1


def test_release_needs_three_consecutive_safe_measurements():
    state = {"phase": "priority", "release_streak": 0, "phase_start_language_blocks": 0,
             "priority_reference_ce": math.log(60.)}
    validation = {"competency_ppl": {
        "chinese_core": 40., "english_core": 25., "math_core": 25., "code_core": 25.,
    }}
    assert not advance_domain_curriculum(SPEC, state, validation, 10, True)
    assert not advance_domain_curriculum(SPEC, state, validation, 20, False)
    assert state["release_streak"] == 0
    assert not advance_domain_curriculum(SPEC, state, validation, 30, True)
    state = json.loads(json.dumps(state))
    assert not advance_domain_curriculum(SPEC, state, validation, 40, True)
    assert advance_domain_curriculum(SPEC, state, validation, 50, True)
    assert state["phase"] == "balanced"
    assert state["phase_start_language_blocks"] == 50


def test_release_uses_own_progress_even_when_other_languages_have_lower_raw_ppl():
    state = {"phase": "priority", "release_streak": 0, "phase_start_language_blocks": 0,
             "priority_reference_ce": math.log(700.)}
    validation = {"competency_ppl": dict(chinese_core=500., english_core=5., math_core=5., code_core=5.)}
    assert not advance_domain_curriculum(SPEC, state, validation, 10, True)
    assert not advance_domain_curriculum(SPEC, state, validation, 20, True)
    assert advance_domain_curriculum(SPEC, state, validation, 30, True)


@pytest.mark.parametrize("peak", [2.0, 6.0])
def test_higher_chinese_rate_ramps_without_raising_other_domains(peak):
    spec = dict(SPEC, priority_lr_multiplier=peak)
    state = {"phase": "priority", "release_streak": 0, "phase_start_language_blocks": 0}
    assert curriculum_lr_multiplier(spec, state, "chinese", 0) == 1.0
    assert curriculum_lr_multiplier(spec, state, "chinese", 128) == (1.0 + peak) / 2
    assert curriculum_lr_multiplier(spec, state, "chinese", 256) == peak
    for domain in ("english", "math", "code"):
        assert curriculum_lr_multiplier(spec, state, domain, 256) == 1.0
    state.update(phase="balanced", phase_start_language_blocks=1000)
    assert curriculum_lr_multiplier(spec, state, "chinese", 1000) == peak
    assert curriculum_lr_multiplier(spec, state, "chinese", 1256) == 1.0
