"""The depth instrument is a difficulty PRIOR, and it is judged by what it is worth.

`test_depth_targets.py` pins the per-tick question ("did that tick help") and the
plan contract. This file pins the correction made to the other half: the
`depth_prior` instrument is not a continue/stop policy, its headline is not
6-way accuracy, and the number that matters is a comparison against the policy
actually in force.

What is pinned here, and why each of these is a failure mode rather than a
detail:

  * the plan key is `depth_prior`, the old key still resolves, and a plan
    carrying both is refused rather than resolved by precedence;
  * the checkpoint payload written under the retired key is still adopted, so the
    rename cannot silently throw away a head the live checkpoint already holds;
  * the headline is the prior's budget versus the quota+entropy policy's budget,
    on the SAME anchors, by the SAME realised quantity;
  * the comparison is paired, and every way a predicted budget can be
    unscoreable is counted rather than dropped;
  * scoring TOTAL gain from zero is not available as the headline, because it is
    monotone in depth and would hand the prior a free win for always answering
    "the most ticks available";
  * the two modes state the decision unit they count in, so neither can be quoted
    as the other, and neither is named as a stop decision;
  * the majority-class baseline still travels with the accuracy, because it is
    what caught the one fake result this instrument has produced.
"""
import json

import pytest
import torch

from brain3.depth_classifier import (
    DEPTH_LABELS, NO_LABEL, PLAN_MODE_DECISION_UNIT, PLAN_MODE_QUESTION,
    DepthLabel, accumulate_budget_value, budget_value_counts, budget_value_report,
    plan_mode_means,
)
from brain3.pretraining import (
    DEPTH_PRIOR_KEY, DEPTH_RETIRED_PLAN_KEY, DepthInstrument, depth_instrument_plan,
)
from brain3.pretraining_policy import DEPTH_TARGET_MODES, depth_plan_spec, validate_plan

from tests.test_depth_targets import LADDER, PLAN

DIM = 8
LABELS = DepthLabel(LADDER)


def report_of(ce, prior, quota, **kwargs):
    """One rollout straight through the counters into a finished report.

    `ce` arrives depth-MAJOR, `[n_depths, n_anchors]`, the layout the reasoning
    loss produces and the trainer hands `observe`. `budget_value_counts` reads
    it depth-last, like every other target helper here, so this is where the
    transpose belongs.
    """
    labels = kwargs.pop('labels', LABELS)
    counts = budget_value_counts(ce.t(), prior, quota, labels=labels)
    return budget_value_report(counts, **kwargs)


def probe(spec=None, dim=DIM, extra=None, seed=23):
    """A `DepthInstrument` on the canonical `depth_prior` key.

    Seeded before construction, not after: the head's `body` layer is randomly
    initialised, so a head built under a different RNG would grade its own
    predictions differently and a test asserting a rate would be asserting the
    order pytest happened to run the file in.
    """
    torch.manual_seed(seed)
    return DepthInstrument(
        depth_instrument_plan({DEPTH_PRIOR_KEY: {'enabled': True, **(spec or {})}}),
        LABELS, dim, device=torch.device('cpu'), extra=extra)


def peaks(n_anchors=5, ticks=4):
    """The measured shape: CE falls for two ticks, then climbs."""
    return torch.tensor([[6.0] * n_anchors, [4.0] * n_anchors, [3.0] * n_anchors,
                         [5.0] * n_anchors, [7.0] * n_anchors][:ticks + 1])


# ---- the plan key says what the instrument is ----------------------------

def test_the_canonical_key_is_depth_prior_and_the_retired_one_still_resolves():
    assert DEPTH_PRIOR_KEY == 'depth_prior'
    assert DEPTH_RETIRED_PLAN_KEY == 'depth_classifier'
    assert depth_instrument_plan({DEPTH_PRIOR_KEY: {'enabled': True}}) == {'enabled': True}
    assert depth_instrument_plan({DEPTH_RETIRED_PLAN_KEY: {'enabled': True}}) == {'enabled': True}
    for absent in ({}, {DEPTH_PRIOR_KEY: False}, {DEPTH_RETIRED_PLAN_KEY: False},
                   {DEPTH_PRIOR_KEY: {'enabled': False}}):
        assert depth_instrument_plan(absent) is None
    # Two spellings of one opt-in is not a precedence question.
    with pytest.raises(ValueError, match='both'):
        depth_instrument_plan({DEPTH_PRIOR_KEY: {'enabled': True},
                               DEPTH_RETIRED_PLAN_KEY: {'enabled': True}})


def test_the_contract_is_as_strict_under_the_new_name_as_it_was():
    for spec in ({'enabled': True, 'stride': 4}, {'enabled': True, 'mode': 'router'},
                 {}, 'yes', {'enabled': 1}):
        with pytest.raises(ValueError, match='depth prior'):
            depth_instrument_plan({DEPTH_PRIOR_KEY: spec})
    # The retired key's own errors still name the retired key, so a plan that has
    # not been migrated yet is told which of its keys is wrong.
    with pytest.raises(ValueError, match='unknown depth classifier plan field'):
        depth_instrument_plan({DEPTH_RETIRED_PLAN_KEY: {'enabled': True, 'stride': 4}})
    with pytest.raises(ValueError, match='depth classifier plan contract'):
        validate_plan(dict(PLAN, **{DEPTH_RETIRED_PLAN_KEY: {'enabled': True, 'stride': 4}}))
    with pytest.raises(ValueError, match='invalid depth prior plan contract'):
        validate_plan(dict(PLAN, **{DEPTH_PRIOR_KEY: {'enabled': True, 'mode': 'router'}}))
    for spec in ({'enabled': True}, {'enabled': True, 'telemetry_every': 4}):
        for key in (DEPTH_PRIOR_KEY, DEPTH_RETIRED_PLAN_KEY):
            assert validate_plan(dict(PLAN, **{key: spec}))
    assert depth_plan_spec({}) == (None, None)
    with pytest.raises(ValueError, match='both'):
        depth_plan_spec({DEPTH_PRIOR_KEY: {'enabled': True},
                         DEPTH_RETIRED_PLAN_KEY: {'enabled': True}})


def test_the_rename_cannot_silently_throw_away_the_live_checkpoint_head():
    written = probe({'enabled': True})
    written.observe(peaks(), torch.randn(1, 5, DIM), 4)
    stash = written.stash()
    # The single 18 GB checkpoint predates the rename and still carries the
    # instrument under the retired key. Rebuilding it born silent here would
    # discard every anchor it had already been shown.
    migrated = probe({'enabled': True}, extra={DEPTH_RETIRED_PLAN_KEY: stash})
    assert migrated.classifier.steps == stash['steps'] == written.classifier.steps
    assert migrated.updates == written.updates == 1
    assert migrated.labelled == written.labelled
    for name, value in written.classifier.state_dict().items():
        assert torch.equal(migrated.classifier.state_dict()[name], value)


# ---- the headline comparison ----------------------------------------------

def test_the_comparison_is_prior_budget_versus_the_policy_in_force():
    # The quota floor plus predictive entropy spent 4 ticks; the prior wanted 2.
    # Tick 2 helps on this anchor, tick 4 does not, so acting on the prior wins.
    ce = torch.tensor([[6.0], [4.0], [3.0], [5.0], [7.0]])
    report = report_of(ce, torch.tensor([2]), torch.tensor([4]))
    rates = report['marginal_tick_improvement_rate']
    assert rates['prior'] == 1.0
    assert rates['quota_on_paired_anchors'] == 0.0
    assert rates['prior_minus_quota'] == 1.0
    assert (rates['prior_improved'], rates['quota_improved']) == (1, 0)
    assert rates['higher_is_better'] is True
    assert report['paired_anchors'] == 1
    # The readout the prior's budget produced is better, and lower CE wins.
    ce_report = report['mean_ce_at_chosen_budget']
    assert (ce_report['prior'], ce_report['quota_on_paired_anchors']) == (3.0, 7.0)
    assert ce_report['prior_minus_quota'] == -4.0
    assert ce_report['lower_is_better'] is True


def test_both_sides_are_graded_on_the_same_anchors_not_two_populations():
    # Two anchors the prior can be graded on (both wanted 4 ticks, both ran to
    # 4) and one it cannot (it wanted 4, the rollout stopped at 2). Scoring the
    # quota only on the paired set is what keeps this from comparing two
    # different anchor batches.
    ce = torch.tensor([[6.0, 6.0, 6.0],
                       [4.0, 4.0, 4.0],
                       [3.0, 3.0, float('nan')],
                       [5.0, 5.0, float('nan')],
                       [7.0, 7.0, float('nan')]])
    report = report_of(ce, torch.tensor([3, 3, 3]), torch.tensor([4, 4, 2]))
    assert report['anchors'] == 3
    assert report['paired_anchors'] == 2
    assert report['prior_beyond_rollout'] == 0
    # The third anchor's columns 3 and 4 were never produced, so its prior budget
    # is unscoreable and is counted, not read off the nearest column that exists.
    assert report['prior_unobserved_depth'] == 1
    rates = report['marginal_tick_improvement_rate']
    assert rates['prior'] == rates['quota_on_paired_anchors'] == 0.0
    assert rates['prior_improved'] == rates['quota_improved'] == 0
    assert report['anchors_accounted_for'] is True


def test_a_prior_that_wants_more_depth_than_anybody_ran_is_counted_not_hidden():
    ce = torch.tensor([[6.0], [4.0], [3.0]])          # a 2-tick rollout
    report = report_of(ce, torch.tensor([3]), torch.tensor([2]))
    assert report['anchors'] == 1
    assert report['prior_beyond_rollout'] == 1
    assert report['paired_anchors'] == 0
    rates = report['marginal_tick_improvement_rate']
    assert rates['prior'] is None and rates['quota_on_paired_anchors'] is None
    assert rates['prior_minus_quota'] is None
    assert 'prior_beyond_rollout' in report['coverage_caveat']


def test_choosing_no_tick_is_counted_loudly_rather_than_scored_as_a_failure():
    # Class 0 is a real answer -- this input needs no thinking -- but it takes no
    # tick, so no marginal outcome exists. It must not be able to buy a good
    # rate by answering zero everywhere.
    ce = torch.tensor([[6.0], [4.0], [3.0]])
    report = report_of(ce, torch.tensor([0]), torch.tensor([2]))
    assert report['prior_chose_no_tick'] == 1
    assert report['paired_anchors'] == 0
    all_zero = report_of(ce, torch.zeros(1, dtype=torch.long), torch.tensor([2]))
    assert all_zero['prior_chose_no_tick'] == 1
    assert all_zero['marginal_tick_improvement_rate']['prior'] is None


def test_the_quota_rate_is_also_reported_over_its_own_whole_traffic():
    # Anchor 0: the prior and the quota both spend 2 ticks, which helps.
    # Anchor 1: the prior spends 2 ticks (helps), the quota spends 4 (flat).
    # Both sides are therefore measured on the same two anchors and disagree,
    # while the quota's own traffic gives the same 0.5 -- so the difference here
    # is the budget choice, not a change of population.
    ce = torch.tensor([[6.0, 6.0], [4.0, 7.0], [3.0, 5.0], [5.0, 9.0], [7.0, 9.0]])
    report = report_of(ce, torch.tensor([2, 2]), torch.tensor([2, 4]))
    rates = report['marginal_tick_improvement_rate']
    assert report['paired_anchors'] == 2
    assert rates['prior'] == 1.0
    assert rates['quota_on_paired_anchors'] == 0.5
    assert rates['quota_on_all_observable'] == 0.5
    assert rates['prior_minus_quota'] == 0.5
    assert report['by_budget']['4']['quota_chosen'] == 1
    assert report['by_budget']['4']['quota_rate'] == 0.0
    assert report['by_budget']['2']['prior_rate'] == 1.0


def test_the_score_is_marginal_so_answering_the_most_ticks_is_not_a_free_win():
    # Total gain from zero grows with depth, so a prior that always answered "the
    # deepest budget" would win on total gain while landing on the cliff. The
    # marginal rate is what makes that visible.
    deep_ce = torch.tensor([[6.0], [4.0], [3.0], [5.0], [9.0]])
    greedy = report_of(deep_ce, torch.tensor([3]), torch.tensor([1]))
    assert greedy['mean_ce_at_chosen_budget']['prior'] == 9.0     # worse readout
    rates = greedy['marginal_tick_improvement_rate']
    assert rates['prior'] == 0.0                                 # tick 4 hurt
    assert rates['quota_on_paired_anchors'] == 1.0               # tick 1 helped
    assert rates['prior_minus_quota'] == -1.0
    assert greedy['mean_marginal_gain_ce']['prior'] < 0.0


def test_every_figure_carries_the_sample_count_behind_it():
    ce = peaks(4)                                  # 4 anchors, 5 observed depths
    report = report_of(ce, torch.tensor([2, 3, 2, 3]), torch.full((4,), 4))
    assert report['anchors'] == 4
    assert report['paired_anchors'] == 4
    for block in ('marginal_tick_improvement_rate', 'mean_ce_at_chosen_budget',
                  'mean_marginal_gain_ce'):
        assert report[block]['prior'] is not None
        assert report[block]['quota_on_paired_anchors'] is not None
    rates = report['marginal_tick_improvement_rate']
    assert rates['prior_improved'] == int(
        rates['prior'] * report['paired_anchors'])
    assert rates['quota_improved'] == int(
        rates['quota_on_paired_anchors'] * report['paired_anchors'])
    for tick, row in report['by_budget'].items():
        assert row['ticks'] == int(tick)
        assert row['prior_rate'] is None or 0.0 <= row['prior_rate'] <= 1.0
        assert row['prior_graded'] <= row['prior_chosen']
        assert row['quota_graded'] <= row['quota_chosen']
    json.dumps(report, allow_nan=False)          # the telemetry encoder's contract


def test_a_window_accumulates_across_rollouts_without_a_device_tensor():
    # Rollout 1: the prior picks 2 ticks, where the tick pays. Rollout 2: it
    # picks 4, where it does not. Aggregated over both, the rate is exactly
    # half and the two counts say 3 and 3 -- which is the point: a window is a
    # sum over rollouts, and a reading that only ever showed the latest one would
    # have printed 0.0 here.
    first = budget_value_counts(peaks(3).t(), torch.tensor([2, 2, 2]),
                                torch.tensor([4, 4, 4]))
    second = budget_value_counts(peaks(3).t(), torch.tensor([3, 3, 3]),
                                 torch.tensor([4, 4, 4]))
    window = accumulate_budget_value(accumulate_budget_value({}, first), second)
    assert not any(torch.is_tensor(value)
                   for value in window['scalars'].values())
    report = budget_value_report(window, labels=LABELS)
    assert report['anchors'] == 6 and report['paired_anchors'] == 6
    rates = report['marginal_tick_improvement_rate']
    assert rates['prior'] == 0.5
    assert rates['quota_on_paired_anchors'] == rates['quota_on_all_observable'] == 0.0
    assert rates['prior_improved'] == 3
    assert rates['quota_improved'] == 0
    assert report['by_budget']['4']['quota_chosen'] == 6
    assert report['by_budget']['4']['quota_rate'] == 0.0
    assert report['by_budget']['2']['prior_chosen'] == 3
    assert report['by_budget']['2']['prior_rate'] == 1.0
    assert report['by_budget']['4']['prior_rate'] == 0.0
    assert report['anchors_accounted_for'] is True


def test_it_refuses_a_class_that_is_not_a_class_and_a_negative_budget():
    ce = torch.tensor([[6.0], [4.0], [3.0]])
    with pytest.raises(ValueError, match='prior classes'):
        budget_value_counts(ce.t(), torch.tensor([99]), torch.tensor([2]))
    with pytest.raises(ValueError, match='negative'):
        budget_value_counts(ce.t(), torch.tensor([1]), torch.tensor([-1]))
    with pytest.raises(ValueError, match='per anchor'):
        budget_value_counts(ce.t(), torch.tensor([1, 1]), torch.tensor([2]))
    with pytest.raises(ValueError, match='anchors, n_columns'):
        budget_value_counts(ce.unsqueeze(0), torch.tensor([1]), torch.tensor([2]))
    # A row nobody predicted is not the same as a row predicted to be zero.
    unpredicted = report_of(ce, torch.tensor([NO_LABEL]), torch.tensor([2]))
    assert unpredicted['prior_unpredicted'] == 1
    assert unpredicted['prior_chose_no_tick'] == 0


def test_a_born_silent_prior_says_no_thinking_and_is_scored_as_nothing():
    """The honest reading before the head has learned anything.

    A zero-initialised head returns a uniform distribution and its argmax is
    class 0, so every anchor is answered "needs no extra thinking". That takes no
    tick, no tick has a marginal outcome, and the comparison correctly refuses to
    produce a rate rather than scoring twelve refusals as twelve failures. The
    coverage counts are what say so.
    """
    instrument = probe({'enabled': True, 'telemetry_every': 1})
    assert torch.count_nonzero(instrument.classifier.head.weight) == 0
    instrument.observe(peaks(4), torch.randn(1, 4, DIM), 4)
    event = instrument.due_event()
    rates = event['marginal_tick_improvement_rate']
    assert event['paired_anchors'] == 0
    assert event['prior_chose_no_tick'] == 4
    assert rates['prior'] is None
    assert rates['quota_on_paired_anchors'] is None
    assert rates['prior_minus_quota'] is None
    # The quota side is still measured on its own traffic, so the event is not
    # empty: it just has no prior to compare against yet.
    assert rates['quota_on_all_observable'] is not None


def test_the_instrument_event_leads_with_the_comparison_and_keeps_the_baseline():
    instrument = probe({'enabled': True, 'telemetry_every': 4})
    torch.manual_seed(19)
    for _ in range(4):
        instrument.observe(peaks(4), torch.randn(1, 4, DIM), 4)
    event = instrument.due_event()
    assert event['headline_metric'] == 'prior_budget_value'
    assert event['anchors'] == 16
    assert event['paired_anchors'] <= event['anchors']
    assert event['anchors_accounted_for'] is True
    assert 'coverage_caveat' in event
    # The 32.6%-against-32.7% reading is still here, still labelled, and still
    # marked as the second opinion rather than the result.
    assert event['accuracy_is_the_second_opinion'] is True
    assert event['majority_class_baseline'] is not None
    assert event['lift_over_majority'] is not None
    assert event['rolling_accuracy'] is not None
    assert event['prior_steps'] == 4
    assert 'classifier_steps' not in event
    json.dumps(event, allow_nan=False)


def test_a_window_of_several_rollouts_reports_one_paired_comparison():
    instrument = probe({'enabled': True, 'telemetry_every': 3})
    torch.manual_seed(19)
    for _ in range(3):
        instrument.observe(peaks(4), torch.randn(1, 4, DIM), 4)
    event = instrument.due_event()
    assert event['window_rollouts'] == 3
    assert event['anchors'] == 12
    rates = event['marginal_tick_improvement_rate']
    if event['paired_anchors']:
        assert rates['prior'] is not None
        assert rates['prior_improved'] <= event['paired_anchors']
    assert instrument.window_budget_value == {}   # the window is cleared per event


def test_a_prior_that_learned_the_easy_case_is_graded_where_it_spends():
    """Every anchor here is best at 2 ticks, and the head is shown that."""
    instrument = probe({'enabled': True, 'telemetry_every': 200,
                        'hidden': 16, 'lr': 2e-2}, seed=4)
    torch.manual_seed(4)
    for _ in range(200):
        instrument.observe(peaks(4), torch.randn(1, 4, DIM), 4)
    event = instrument.due_event()
    assert event['anchors'] == 800
    assert event['prior_beyond_rollout'] == 0
    assert event['paired_anchors'] >= 700
    rates = event['marginal_tick_improvement_rate']
    # The prior settled on the 2-tick budget, where the tick still pays; the
    # quota spent 4, where it does not. That is the whole claim, made visible.
    assert rates['prior'] == 1.0
    assert rates['quota_on_paired_anchors'] == 0.0
    assert rates['prior_minus_quota'] == 1.0
    assert event['mean_ce_at_chosen_budget']['prior_minus_quota'] < 0.0


def test_the_comparison_cannot_steer_the_trainer_or_the_loss():
    """The prior reads `ticks_used`; nothing in the trainer reads the prior."""
    import inspect

    from brain3 import pretraining

    source = inspect.getsource(pretraining.train_segment)
    touched = {line.strip().split('(')[0].split('=')[-1].strip()
               for line in source.splitlines() if 'depth_probe.' in line}
    # The trainer constructs the instrument, hands it to the reasoning update as
    # a `probe`, rebinds it on a probe rollback, stashes it into `extra` and asks
    # it for an event. It never reads the head, which is what keeps the
    # difficulty prior an opt-in measuring device rather than a router.
    assert touched == {'depth_probe.stash', 'depth_probe.adopt',
                       'depth_probe.due_event'}
    assert 'depth_probe.classifier' not in source
    assert 'depth_probe.tick_policy' not in source
    # The only channel the instrument gets to see the trainer's budget is the
    # `ticks` argument of `reasoning_update_with_depth_instrument`, and `ticks`
    # is the trainer's own value, fixed before the instrument runs.
    assert 'ticks = int(output["ticks_used"])' in source
    assert 'probe=depth_probe' in source


# ---- the two modes cannot be conflated ------------------------------------

def test_every_mode_states_the_unit_it_counts_in_and_none_is_a_stop_decision():
    for mode in DEPTH_TARGET_MODES:
        stated = plan_mode_means(mode)
        assert stated['decision_unit'] == PLAN_MODE_DECISION_UNIT[mode]
        assert stated['question'] == PLAN_MODE_QUESTION[mode]
        # `mode` is the envelope's language-vs-reasoning field; echoing it here
        # would collide with it.
        assert 'mode' not in stated
        assert 'stop' not in stated['decision_unit']
        assert 'stop' not in stated['question']
    assert PLAN_MODE_DECISION_UNIT['best'] == 'one_tick_budget_per_input'
    assert PLAN_MODE_DECISION_UNIT['incremental'] == 'one_realised_outcome_per_executed_tick'
    assert plan_mode_means('router') == {}


def test_both_modes_report_their_own_unit_on_every_event():
    for spec, unit in (({}, 'one_tick_budget_per_input'),
                       ({'mode': 'incremental'}, 'one_realised_outcome_per_executed_tick')):
        instrument = probe(dict(spec, telemetry_every=1))
        instrument.observe(torch.tensor([[3.0, 1.0], [1.0, 2.0]]),
                           torch.randn(1, 2, DIM), 1)
        event = instrument.due_event()
        assert event['decision_unit'] == unit
        assert event['target_mode'] == spec.get('mode', 'best')


def test_only_the_prior_mode_reports_the_budget_comparison():
    """The two modes answer different questions over different denominators."""
    prior = probe({'enabled': True, 'telemetry_every': 1})
    prior.observe(torch.tensor([[3.0, 1.0], [1.0, 2.0]]), torch.randn(1, 2, DIM), 1)
    prior_event = prior.due_event()
    assert 'marginal_tick_improvement_rate' in prior_event
    assert 'realised_improvement_by_tick' not in prior_event

    per_tick = probe({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1})
    per_tick.observe(torch.tensor([[3.0, 1.0], [1.0, 2.0]]), torch.randn(1, 2, DIM), 1)
    tick_event = per_tick.due_event()
    assert 'marginal_tick_improvement_rate' not in tick_event
    assert 'realised_improvement_by_tick' in tick_event
    assert tick_event['realised_improvement_by_tick']['1']['rate'] == 0.5
    # The per-tick mode keeps its own trivial baselines, which is the lesson of
    # the 32.6% reading: a number without one is how you get fooled.
    assert tick_event['always_stop_accuracy'] == 0.5
    assert tick_event['always_continue_accuracy'] == 0.5
    assert tick_event['realised_improvement_base_rate'] == 0.5


def test_the_default_ladder_is_still_the_six_class_menu_nobody_calls_a_policy():
    assert DEPTH_LABELS.ticks == (1, 2, 4, 8, 16)
    assert [DEPTH_LABELS.ticks_for_class(i) for i in range(6)] == [0, 1, 2, 4, 8, 16]
