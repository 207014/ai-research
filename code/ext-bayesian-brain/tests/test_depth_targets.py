"""Per-tick depth supervision: the target a thinking loop can actually be trained on.

The single-point depth label answers "which budget served this anchor best",
once, after the rollout. This file pins the other question -- "did THAT tick
help" -- and pins the properties that make the difference real rather than
cosmetic:

  * a missing depth is NaN, never a gain of zero;
  * every executed tick is a decision, including ticks the menu cannot spend;
  * a continue/stop decision may read the live continuous state and nothing
    computed before the loop started;
  * the label is the realised outcome, and the post-hoc budget label is not
    quietly mixed into it;
  * every accuracy is reported beside the trivial policy that earns it for free.
"""
import json

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM, multi_depth_reasoning_loss
from brain3.depth_classifier import (
    NO_LABEL, TICK_POLICY_INPUTS, TICK_POLICY_SCHEMA, DepthLabel, TickPolicy,
    depth_accuracy, per_tick_gains, per_tick_improved, restore_tick_policy,
    tick_policy_accuracy,
)
from brain3.optim import DMLFriendlyAdamW
from brain3.pretraining import (
    DEPTH_CLASSIFIER_KEY, DepthInstrument, depth_instrument_plan,
    reasoning_update_with_depth_instrument,
)
from brain3.pretraining_policy import DEPTH_TARGET_MODES, validate_plan

LADDER = (1, 2, 4)
DIM = 4

# One complete, valid Foundation plan; the depth instrument is one opt-in key
# inside it, so a plan contract test needs a real plan and not a fragment.
PLAN = {
    'schema': 'brain3-clean-pretraining', 'initialization': 'continue_current_foundation',
    'identity': 'a' * 64, 'checkpoint': 'brain3.pt', 'course_number': 2,
    'predecessor_plan_identity': 'b' * 64, 'predecessor_corpus_id': 'c' * 64,
    'course_receipt': 'd' * 64, 'base_dim': 1024, 'target_dim': 4096, 'epochs': 1,
    'language_ratio': 4, 'warmup_blocks': 1, 'gate_blocks': 1, 'eval_every': 256,
    'save_every': 512, 'lr_control': 'heldout_validation_only', 'selected_lr': 3e-6,
    'course_start_lr': 1e-6, 'max_grad_rms': .00055, 'emergency_grad_norm': 30.,
    'validation_blocks': 24, 'validation_domain_count': 12,
    'competency_guard_ce': .025, 'source_catastrophe_guard_ce': .10,
    'validation_tokens': 4096, 'validation_reasoning_anchors': 15,
    'validation_reasoning_depths': [0, 1, 2, 4],
    'reasoning_adaptive_ticks': [1, 2, 4],
    'reasoning_uncertainty_power': 2., 'reasoning_depth_weights': [1, 1, 2],
    'reasoning_rejection_window_tokens': 4, 'reasoning_rejection_weight': .2,
    'reasoning_rejection_min_gain_ce': .05, 'validation_rejection_windows': 4,
    'competency_groups': {'x': {'domains': ['x'], 'target_ppl': None}},
}


def policy(**kwargs):
    torch.manual_seed(17)
    kwargs.setdefault('dim', DIM)
    kwargs.setdefault('hidden', 8)
    return TickPolicy(**kwargs)


def instrument(spec=None, dim=DIM, extra=None):
    torch.manual_seed(23)
    plan = {'depth_classifier': dict(spec or {'enabled': True})}
    return DepthInstrument(depth_instrument_plan(plan), DepthLabel(LADDER), dim,
                           device=torch.device('cpu'), extra=extra)


# ---- the per-tick gain ----------------------------------------------------

def test_a_tick_gain_is_the_improvement_that_tick_actually_earned():
    # ce after 0,1,2,3 ticks: 9 -> 7 helps, 7 -> 8 hurts, 8 -> 5 helps.
    gains = per_tick_gains(torch.tensor([9.0, 7.0, 8.0, 5.0]))
    assert torch.isnan(gains[0])                     # no previous depth exists
    assert gains[1:].tolist() == [2.0, -1.0, 3.0]
    assert per_tick_improved(torch.tensor([9.0, 7.0, 8.0, 5.0])).tolist() == [
        NO_LABEL, 1, 0, 1]


def test_tick_zero_has_no_gain_and_a_flat_tick_is_not_an_improvement():
    assert torch.isnan(per_tick_gains(torch.tensor([4.0]))[0])
    assert per_tick_improved(torch.tensor([4.0, 4.0, 4.0])).tolist() == [NO_LABEL, 0, 0]


def test_an_unobserved_depth_is_never_a_gain_of_zero():
    # +inf and NaN are how the loss marks a column nobody produced, and a 0.0
    # here would assert "that tick changed nothing" about a tick that never ran.
    for missing in (float('inf'), float('nan')):
        ce = torch.tensor([3.0, 1.0, missing, 2.0, 1.0])
        gains = per_tick_gains(ce)
        assert torch.isnan(gains[0])                 # tick 0 has no previous depth
        assert torch.isnan(gains[2]) and torch.isnan(gains[3])
        assert gains[1] == 2.0 and gains[4] == 1.0
        assert (per_tick_improved(ce) == NO_LABEL).tolist() == [
            True, False, True, True, False]


def test_one_missing_depth_takes_exactly_its_own_and_the_next_gain_with_it():
    # Only ticks 3 and 4 assert a comparison against the missing column 3;
    # tick 2 compares 4 with 4 and tick 5 compares 4 with 4, both of which ran.
    ce = torch.tensor([5.0, 4.0, 4.0, float('nan'), 4.0, 4.0])
    decided = torch.isfinite(per_tick_gains(ce))
    assert decided.tolist() == [False, True, True, False, False, True]


def test_a_rollout_that_reached_k_yields_exactly_k_decisions():
    labels = per_tick_improved(torch.tensor([[3.0, 1.0, 2.0], [1.0, 2.0, 2.0]]))
    assert labels.shape == (2, 3)                  # anchors, then depths
    assert labels[0].tolist() == [NO_LABEL, 1, 0]
    assert labels[1].tolist() == [NO_LABEL, 0, 0]
    assert (labels == NO_LABEL).sum() == 2          # tick 0 of two anchors


def test_every_executed_tick_decides_even_when_the_menu_cannot_spend_it():
    # A 4-tick rollout decides about ticks 1,2,3,4 -- "3 ticks" is not a budget
    # anything would spend, but the loop took that tick and has to judge it.
    labels = per_tick_improved(torch.tensor([5.0, 4.0, 3.0, 2.0, 9.0]))
    assert labels.tolist() == [NO_LABEL, 1, 1, 1, 0]
    assert len(labels) - 1 == 4


def test_the_gain_is_pure_arithmetic_on_a_detached_tensor():
    source = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    gains = per_tick_gains(source)
    assert gains.dtype is torch.float32 and gains.requires_grad is False
    assert gains.grad_fn is None
    assert gains.shape == source.shape
    with pytest.raises(ValueError):
        per_tick_gains([[1.0, 2.0]])
    with pytest.raises(ValueError):
        per_tick_gains(torch.zeros(3, 0))
    with pytest.raises(ValueError):
        per_tick_improved(torch.ones(1, 2), min_gain=float('nan'))


def test_a_margin_is_available_but_not_the_default():
    ce = torch.tensor([5.0, 4.9, 4.88])
    assert per_tick_improved(ce).tolist() == [NO_LABEL, 1, 1]
    assert per_tick_improved(ce, min_gain=0.05).tolist() == [NO_LABEL, 1, 0]


# ---- what a continue/stop decision is allowed to read ---------------------

def test_the_decision_inputs_are_the_live_continuous_state_and_nothing_else():
    import dataclasses

    from brain3.block_lm import ContinueStopPolicy, ThoughtState
    assert TICK_POLICY_INPUTS == ("state", "history_mean", "last_progress", "ticks_done")
    assert policy().input_width == 2 * DIM + 2
    # The runtime seam hands a policy exactly this evidence, so the training
    # rows must be the same evidence and not a summary taken before the loop.
    assert hasattr(ContinueStopPolicy, 'should_stop')
    fields = {field.name for field in dataclasses.fields(ThoughtState)}
    assert set(TICK_POLICY_INPUTS) <= fields
    assert TICK_POLICY_INPUTS[0] in ThoughtState.__annotations__


def test_it_is_born_exactly_undecided():
    clf = policy()
    assert torch.count_nonzero(clf.head.weight) == 0
    assert torch.count_nonzero(clf.head.bias) == 0
    rows = torch.randn(5, clf.input_width) * 9.0
    assert torch.count_nonzero(clf(rows)) == 0
    assert clf.continue_probability(rows).tolist() == [0.5] * 5
    assert clf.predict(rows).tolist() == [0] * 5


def test_its_loss_never_reaches_back_into_the_cognitive_body():
    torch.manual_seed(3)
    model = Brain3BlockLM(BlockLMConfig(vocab_size=31, dim=DIM, conv_channels=8,
                                       dilations=(1, 2)))
    clf = policy()
    rows = torch.randn(6, clf.input_width, requires_grad=True)
    clf.step(rows, torch.tensor([0, 1, 0, 1, 1, 0]))
    assert rows.grad is None
    assert not set(model.state_dict()) & set(clf.state_dict())


def test_it_fits_a_trivially_separable_decision_problem():
    torch.manual_seed(11)
    clf = policy(lr=2e-2)
    centres = torch.randn(2, clf.input_width) * 6.0
    truth = torch.arange(2).repeat_interleave(20)
    rows = centres[truth] + torch.randn(truth.numel(), clf.input_width) * 0.3
    assert clf.steps == 0
    for _ in range(400):
        record = clf.step(rows, truth)
    assert record['correct'] == truth.numel() and record['loss'] < 1e-2
    assert clf.predict(rows).tolist() == truth.tolist()
    scores = tick_policy_accuracy(clf.predict(rows), truth)
    assert scores['accuracy'] == 1.0
    # A balanced problem: both constant policies score 0.5, so the whole 0.5 of
    # accuracy is lift the classifier had to earn.
    assert scores['always_stop_accuracy'] == 0.5
    assert scores['lift_over_always_stop'] == 0.5


def test_step_refuses_unlabelled_rows_and_wrong_widths():
    clf = policy()
    rows = torch.randn(4, clf.input_width)
    with pytest.raises(ValueError, match='must be 0 or 1'):
        clf.step(rows, torch.tensor([0, 1, NO_LABEL, 1]))
    with pytest.raises(ValueError):
        clf.step(torch.randn(4, 6), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.step(rows.reshape(2, 2, clf.input_width), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.step(rows, torch.full((4,), 2, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.predict(torch.randn(4, 5))
    assert clf.step(torch.zeros(0, clf.input_width), torch.zeros(0, dtype=torch.long)) == {
        'loss': 0.0, 'correct': 0, 'n': 0}
    assert clf.steps == 0


def test_it_travels_in_extra_without_touching_the_model_state_dict():
    clf = policy()
    for _ in range(5):
        clf.step(torch.randn(8, clf.input_width), torch.zeros(8, dtype=torch.long))
    snapshot = clf.snapshot()
    assert snapshot['schema'] == TICK_POLICY_SCHEMA
    assert snapshot['inputs'] == list(TICK_POLICY_INPUTS)
    assert snapshot['dim'] == DIM and snapshot['steps'] == 5
    assert restore_tick_policy(None) is None
    restored = restore_tick_policy(snapshot)
    assert restored.input_width == clf.input_width and restored.steps == 5
    for name, value in clf.state_dict().items():
        assert torch.equal(restored.state_dict()[name], value)
    # A snapshot whose declared inputs are not the ones this build reads is a
    # different contract, not something to reinterpret in place.
    with pytest.raises(ValueError):
        restore_tick_policy(dict(snapshot, schema='other/v9'))
    with pytest.raises(ValueError):
        restore_tick_policy(dict(snapshot, inputs=['state']))
    with pytest.raises(ValueError):
        restore_tick_policy({key: value for key, value in snapshot.items()
                             if key != 'optimizer'})


# ---- accuracy that cannot be read without its baseline -------------------

def test_always_stop_scoring_is_visible_as_the_free_answer_it_is():
    realised = torch.tensor([1] + [0] * 92)          # a 1.1% improvement base rate
    scores = tick_policy_accuracy(torch.zeros(93, dtype=torch.long), realised)
    assert scores['improvement_base_rate'] == pytest.approx(1 / 93)
    assert scores['accuracy'] == pytest.approx(92 / 93)
    assert scores['always_stop_accuracy'] == pytest.approx(92 / 93)
    assert scores['lift_over_always_stop'] == pytest.approx(0.0)
    assert scores['stop_precision'] == pytest.approx(92 / 93)
    assert scores['continue_precision'] is None            # it never continued
    assert scores['fitted'] is True


def test_continue_precision_is_reported_next_to_the_base_rate_it_must_beat():
    # 7 improved out of 100; the policy continued on exactly the 7 that worked.
    realised = torch.tensor([1] * 7 + [0] * 93)
    predicted = torch.tensor([1] * 7 + [0] * 93)
    scores = tick_policy_accuracy(predicted, realised)
    assert scores['improvement_base_rate'] == pytest.approx(0.07)
    assert scores['continue_decisions'] == 7
    assert scores['continue_improved'] == 7
    assert scores['continue_precision'] == pytest.approx(1.0)
    assert scores['accuracy'] == pytest.approx(1.0)
    # A perfect policy still only lifts the trivial one by the base rate it beat.
    assert scores['always_stop_accuracy'] == pytest.approx(0.93)
    assert scores['lift_over_always_stop'] == pytest.approx(0.07)


def test_outcomes_alone_still_report_the_base_rate_and_never_invent_an_accuracy():
    scores = tick_policy_accuracy(None, torch.tensor([1, 0, 0, -1, 1]))
    assert scores['fitted'] is False and scores['accuracy'] is None
    assert (scores['decisions'], scores['ignored']) == (4, 1)
    assert scores['realised_improved'] == 2
    assert scores['improvement_base_rate'] == pytest.approx(0.5)
    assert scores['always_stop_accuracy'] == pytest.approx(0.5)
    assert scores['lift_over_always_stop'] is None


def test_the_budget_mode_also_states_its_majority_class_baseline():
    # The 32.6%-against-32.7% failure was an accuracy with nothing beside it.
    report = depth_accuracy(torch.zeros(400, dtype=torch.long),
                            torch.tensor([0] * 131 + [1] * 269))
    assert report['accuracy'] == pytest.approx(0.3275)
    assert report['majority_class'] == 1
    assert report['majority_class_baseline'] == pytest.approx(0.6725)
    empty = depth_accuracy(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    assert empty['majority_class_baseline'] is None and empty['majority_class'] is None
    with pytest.raises(ValueError):
        tick_policy_accuracy(torch.tensor([1]), torch.tensor([1, 0]))
    with pytest.raises(ValueError):
        tick_policy_accuracy(torch.tensor([0, 0]), torch.tensor([0, 3]))


# ---- the plan contract ----------------------------------------------------

def test_the_default_mode_is_the_existing_single_point_instrument():
    assert DEPTH_TARGET_MODES == ("best", "incremental")
    assert depth_instrument_plan({'depth_classifier': {'enabled': True}}).get(
        'mode') is None
    on = instrument({'enabled': True})
    assert on.mode == 'best' and on.classifier is not None and on.tick_policy is None


def test_the_incremental_mode_is_opt_in_and_its_contract_is_checked():
    on = instrument({'enabled': True, 'mode': 'incremental'})
    assert on.mode == 'incremental' and on.tick_policy is not None
    assert on.classifier is None                     # never both at once
    assert depth_instrument_plan({}) is None
    assert depth_instrument_plan({'depth_classifier': False}) is None
    with pytest.raises(ValueError, match='target mode'):
        depth_instrument_plan({'depth_classifier': {'enabled': True, 'mode': 'router'}})
    with pytest.raises(ValueError, match='unknown depth classifier plan field'):
        depth_instrument_plan({'depth_classifier': {'enabled': True, 'mode': 'best',
                                                    'stride': 4}})


def test_the_plan_validator_accepts_both_modes_and_rejects_others():
    for mode in DEPTH_TARGET_MODES:
        assert validate_plan(dict(PLAN, depth_classifier={'enabled': True, 'mode': mode}))
    assert validate_plan(dict(PLAN, depth_classifier={'enabled': True,
                                                      'telemetry_every': 4}))
    with pytest.raises(ValueError, match='depth classifier'):
        validate_plan(dict(PLAN, depth_classifier={'enabled': True, 'mode': 'router'}))
    with pytest.raises(ValueError, match='depth classifier'):
        validate_plan(dict(PLAN, depth_classifier={'enabled': True, 'mode': 'best',
                                                   'stride': 4}))


# ---- the instrument measures outcomes, and says what it cannot do --------

def test_it_measures_the_benefit_peak_and_the_cliff_tick_by_tick():
    # 5 anchors whose CE falls for two ticks and then climbs: the shape a
    # single "best depth" label cannot express.
    peaks = torch.tensor([[6.0] * 5, [4.0] * 5, [3.0] * 5,
                          [5.0] * 5, [7.0] * 5])
    probe = instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1})
    probe.observe(peaks, torch.randn(1, 5, DIM), 4)
    event = probe.due_event()
    assert event['target_mode'] == 'incremental'
    assert event['window_decisions'] == 20 and event['window_improved'] == 10
    rates = {tick: row['rate'] for tick, row in event['realised_improvement_by_tick'].items()}
    assert rates == {'1': 1.0, '2': 1.0, '3': 0.0, '4': 0.0}
    assert event['realised_improvement_base_rate'] == pytest.approx(0.5)
    assert event['always_stop_accuracy'] == pytest.approx(0.5)
    assert event['always_continue_accuracy'] == pytest.approx(0.5)
    # An anchor whose improvement was unmeasurable is not counted as a failure.
    probe.observe(torch.tensor([[3.0], [1.0], [float('nan')]]), torch.randn(1, 1, DIM), 2)
    window = probe.due_event()['realised_improvement_by_tick']
    assert window['1']['rate'] == 1.0 and window['1']['decisions'] == 1
    assert '2' not in window


def test_it_reports_the_missing_decision_evidence_instead_of_substituting_it():
    probe = instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1})
    probe.observe(torch.tensor([[3.0], [1.0]]), torch.randn(1, 1, DIM), 1)
    event = probe.due_event()
    # `ticks_done` is the loop's own counter; the rest of the continuous state
    # at the decided tick is not exported by the rollout, so nothing is fitted.
    assert event['tick_policy_inputs'] == list(TICK_POLICY_INPUTS)
    assert event['tick_policy_inputs_missing'] == ['state', 'history_mean',
                                                   'last_progress']
    assert event['tick_policy_steps'] == 0
    assert event['rollouts_without_decision_inputs'] == 1
    assert event['tick_policy_scores']['fitted'] is False
    assert event['tick_policy_scores']['scored'] == 0
    assert event['tick_policy_scores']['unpredicted'] == event['window_decisions']
    assert event['realised_improvement_base_rate'] == 1.0


def test_given_decision_rows_it_fits_and_keeps_the_baselines_beside_them():
    # `ticks_done` alone separates the two useful ticks from the two harmful
    # ones, so a policy given the real rows can learn the shape. Learning it is
    # also what proves the rows and the labels are in the same order: shuffled,
    # the same head would sit at the 0.5 base rate.
    probe = instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 60,
                        'hidden': 16, 'lr': 2e-2})
    torch.manual_seed(5)
    for _ in range(60):
        # Ticks 1 and 2 help; ticks 3 and 4 hurt -- the benefit peak, then the cliff.
        ce = torch.tensor([[6.0], [4.0], [3.0], [5.0], [7.0]])
        rows = torch.zeros(4, probe.tick_policy.input_width)
        rows[:, -1] = torch.tensor([0.0, 1.0, 2.0, 3.0])
        probe.observe(ce, torch.randn(1, 1, DIM), 4, tick_inputs=rows)
    event = probe.due_event()
    assert event['tick_policy_inputs_missing'] == []
    assert event['tick_policy_steps'] == 60
    scores = event['tick_policy_scores']
    assert scores['scored'] == 240 and scores['improvement_base_rate'] == 0.5
    # Not 1.0 and not asserted to be: what has to be pinned is that the head is
    # far above the two constant policies, which is what a mis-ordered or
    # reversed label would make impossible.
    assert scores['accuracy'] > 0.9
    assert scores['lift_over_always_stop'] > 0.4
    assert scores['accuracy'] > scores['always_stop_accuracy']
    assert scores['continue_precision'] == 1.0        # it never wasted a tick


def test_decision_rows_must_match_the_decisions_the_rollout_made():
    probe = instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1})
    ce = torch.tensor([[3.0], [1.0], [2.0]])
    with pytest.raises(ValueError, match='tick decisions'):
        probe.observe(ce, torch.randn(1, 1, DIM), 2,
                      tick_inputs=torch.zeros(5, probe.tick_policy.input_width))
    with pytest.raises(ValueError, match='declared inputs'):
        probe.observe(ce, torch.randn(1, 1, DIM), 2,
                      tick_inputs=torch.zeros(2, DIM))


def test_it_travels_in_extra_and_a_switch_of_mode_rebirths_it_born_silent():
    probe = instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1})
    probe.observe(torch.tensor([[3.0], [1.0]]), torch.randn(1, 1, DIM), 1)
    extra = {DEPTH_CLASSIFIER_KEY: probe.stash()}
    assert extra[DEPTH_CLASSIFIER_KEY]['schema'] == TICK_POLICY_SCHEMA
    assert extra[DEPTH_CLASSIFIER_KEY]['mode'] == 'incremental'
    assert extra[DEPTH_CLASSIFIER_KEY]['counters']['improved'] == 1
    resumed = instrument({'enabled': True, 'mode': 'incremental'}, extra=extra)
    assert resumed.decisions == 1 and resumed.improved == 1
    # A mode switch asks a different question, so the old head is dropped
    # rather than relabelled.
    switched = instrument({'enabled': True}, extra=extra)
    assert switched.reborn is True and switched.classifier.steps == 0
    assert torch.count_nonzero(switched.classifier.head.weight) == 0


def test_a_grown_state_width_rebirths_the_incremental_head():
    probe = instrument({'enabled': True, 'mode': 'incremental'})
    widened = instrument({'enabled': True, 'mode': 'incremental', }, dim=DIM * 2,
                         extra={DEPTH_CLASSIFIER_KEY: probe.stash()})
    assert widened.reborn is True and widened.tick_policy.dim == DIM * 2
    assert torch.count_nonzero(widened.tick_policy.head.weight) == 0


def test_either_mode_measures_its_own_question_and_never_the_other():
    incremental = instrument({'enabled': True, 'mode': 'incremental',
                              'telemetry_every': 1})
    incremental.observe(torch.tensor([[3.0], [1.0]]), torch.randn(1, 1, DIM), 1)
    event = incremental.due_event()
    assert event['window_labelled'] == 0 and event['rolling_accuracy'] is None
    assert 'per_class_accuracy' not in event
    budget = instrument({'enabled': True, 'telemetry_every': 1})
    budget.observe(torch.tensor([[3.0, 1.0], [1.0, 2.0]]), torch.randn(1, 2, DIM), 1)
    event = budget.due_event()
    assert event['window_labelled'] == 2 and 'realised_improvement_by_tick' not in event
    # One anchor wanted a tick and one did not, and a classifier born silent
    # answers "no extra thinking" to both: 0.5 accuracy against a 0.5 majority
    # class. That is the 32.6%-against-32.7% shape, now visible as zero lift
    # instead of as an impressive-looking accuracy.
    assert event['rolling_accuracy'] == pytest.approx(0.5)
    assert event['majority_class'] == 0
    assert event['majority_class_baseline'] == pytest.approx(0.5)
    assert event['lift_over_majority'] == pytest.approx(0.0)


def test_both_events_survive_the_telemetry_envelope_unchanged():
    for spec, expected in (({'enabled': True}, 'best'),
                           ({'enabled': True, 'mode': 'incremental'}, 'incremental')):
        probe = instrument(dict(spec, telemetry_every=1))
        probe.observe(torch.tensor([[3.0, 1.0], [1.0, 2.0]]), torch.randn(1, 2, DIM), 1)
        event = probe.due_event()
        assert event['target_mode'] == expected
        line = json.dumps({'event': 'depth_classifier', 'global_step': 3, 'cursor': 9,
                           'mode': 'reasoning', **event}, allow_nan=False)
        assert json.loads(line)['instrument_schema'] == 'brain3-depth-classifier/v1'


# ---- it still cannot touch the Foundation loss or the weights ------------

def test_the_incremental_instrument_cannot_move_the_foundation_loss_or_the_weights():
    def rollout(probe):
        torch.manual_seed(31)
        model = Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=DIM, conv_channels=12,
                                            dilations=(1, 2), ticks=2, n_anchors=4))
        opt = DMLFriendlyAdamW(model.parameters(), lr=1e-3, weight_decay=0.)
        x = torch.randint(1, 47, (1, 32))
        output = model.reasoning_logits(
            x, anchors=model.pick_anchor_windows(32, 3, window_tokens=2), ticks=4,
            collect_depths=True)
        loss, stats = multi_depth_reasoning_loss(output, x, protect_early=.12,
                                                 record_stats=False,
                                                 collect_depth_ce=probe is not None)
        if probe is not None:
            probe.observe(stats.pop('depth_ce'), output['state'], output['ticks_used'])
        loss.backward()
        opt.step()
        return model, float(loss)

    reference, reference_loss = rollout(None)
    with_probe, instrument_loss = rollout(
        instrument({'enabled': True, 'mode': 'incremental', 'telemetry_every': 1}))
    assert instrument_loss == reference_loss
    for (name, left), (_, right) in zip(reference.named_parameters(),
                                        with_probe.named_parameters()):
        assert torch.equal(left, right), name
