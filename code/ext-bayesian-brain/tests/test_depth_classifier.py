"""The depth classifier is an instrument born outside the cognitive body.

These tests pin the three properties everything else depends on: it is born
without an opinion, its labels mean exactly what the docstring says, and it is
carried by the checkpoint `extra` without touching the model state dict.
"""
import pytest
import torch

from brain3.depth_classifier import (
    NO_LABEL, SCHEMA, DEPTH_LABELS, DepthClassifier, DepthLabel, depth_accuracy,
    depth_label, depth_labels, per_depth_ce_matrix, restore,
)
from brain3.learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract


def classifier(**kwargs):
    torch.manual_seed(7)
    kwargs.setdefault('dim', 8)
    kwargs.setdefault('hidden', 16)
    return DepthClassifier.for_ladder(**kwargs)


# ---- born silent ---------------------------------------------------------

def test_birth_is_exactly_uniform_so_it_cannot_change_anything():
    clf = classifier()
    assert torch.count_nonzero(clf.head.weight) == 0
    assert torch.count_nonzero(clf.head.bias) == 0
    states = torch.randn(5, 8) * 12.0
    logits = clf(states)
    assert torch.count_nonzero(logits) == 0
    assert torch.allclose(torch.softmax(logits, -1), torch.full((5, 6), 1 / 6))
    assert clf.predict(states).tolist() == [0] * 5


def test_a_silent_head_still_receives_gradient():
    clf = classifier()
    loss = torch.nn.functional.cross_entropy(clf(torch.randn(6, 8)), torch.arange(6))
    loss.backward()
    assert torch.count_nonzero(clf.head.weight.grad) > 0


def test_the_instrument_is_not_a_submodule_of_the_cognitive_body():
    from brain3.block_lm import BlockLMConfig, Brain3BlockLM
    torch.manual_seed(3)
    model = Brain3BlockLM(BlockLMConfig(vocab_size=31, dim=8, conv_channels=8, dilations=(1, 2)))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    clf = classifier()
    clf.step(torch.randn(6, 8), torch.arange(6))
    assert not set(model.state_dict()) & set(clf.state_dict())
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())


# ---- the label rule ------------------------------------------------------

def test_class_zero_is_no_extra_thinking_and_the_rest_index_the_ladder():
    assert DEPTH_LABELS.ticks == (1, 2, 4, 8, 16)
    assert DEPTH_LABELS.n_classes == 6
    assert [DEPTH_LABELS.ticks_for_class(i) for i in range(6)] == [0, 1, 2, 4, 8, 16]
    assert DEPTH_LABELS.class_for_ticks(0) == 0
    assert DEPTH_LABELS.class_for_ticks(4) == 3
    assert DEPTH_LABELS.class_for_ticks(16) == 5
    assert DEPTH_LABELS.class_for_ticks(3) is None
    assert DEPTH_LABELS.depth_columns(4) == 5


def test_label_takes_the_cheapest_observed_budget():
    # A rollout that spent 4 ticks yields columns 0..4; column 3 is cheapest and
    # names 4 ticks, so it is class 3.
    assert depth_label(torch.tensor([9.0, 7.0, 5.0, 1.0, 2.0])) == 3
    assert depth_label(torch.tensor([0.0, 1.0, 4.0, 8.0, 16.0])) == 0


def test_a_column_naming_an_unselectable_budget_never_wins():
    # Column 3 is the global minimum but 3 ticks is not on the ladder, so the
    # answer is the cheapest budget the tick policy can actually spend.
    assert depth_label(torch.tensor([5.0, 4.0, 3.0, 0.5, 9.0])) == 2
    assert depth_labels(torch.tensor([[5.0, 4.0, 3.0, 0.5, 9.0]])).tolist() == [2]


def test_a_short_rollout_can_only_be_labelled_from_what_it_ran():
    assert depth_label(torch.tensor([1.0, 2.0])) == 0
    assert depth_label(torch.tensor([3.0, 1.0])) == 1
    assert depth_label(torch.tensor([7.0, 2.0, 1.0])) == 2
    # An unobserved padded column cannot drag the label away from depth 0.
    assert depth_label(torch.tensor([1.0, float('inf'), float('nan')])) == 0


def test_ties_go_to_the_shallowest_budget():
    assert depth_label(torch.tensor([1.0, 1.0, 9.0])) == 0
    assert depth_label(torch.tensor([9.0, 2.0, 2.0, 9.0])) == 1
    assert depth_label(torch.tensor([9.0, 9.0, 4.0, 4.0])) == 2


def test_an_anchor_with_nothing_usable_is_unlabelled_not_depth_zero():
    assert depth_label(torch.tensor([float('inf')] * 3)) is None
    assert depth_label(torch.tensor([float('nan')] * 3)) is None
    labels = depth_labels(torch.tensor([[1.0, 1.0], [float('nan')] * 2]))
    assert labels.tolist() == [0, NO_LABEL]


def test_labelling_handles_a_whole_anchor_batch_and_broadcast_shapes():
    ce = torch.tensor([
        [9.0, 7.0, 5.0, 1.0, 2.0],
        [1.0, 1.0, 9.0, 9.0, 9.0],
        [float('inf')] * 5,
        [3.0, 3.0, 3.0, 3.0, 3.0],
    ])
    assert depth_labels(ce).tolist() == [3, 0, NO_LABEL, 0]
    assert depth_labels(ce.unsqueeze(0)).tolist() == [[3, 0, NO_LABEL, 0]]
    with pytest.raises(ValueError):
        depth_labels(torch.zeros(4, 0))
    with pytest.raises(ValueError):
        depth_labels([[1.0, 1.0]])
    with pytest.raises(ValueError):
        depth_label(torch.zeros(2, 3))


def test_the_ce_matrix_helper_only_reshapes_the_loss_tensor():
    series = [torch.full((2, 3), float(4 - index)) for index in range(5)]
    batch = per_depth_ce_matrix(series)
    assert batch.shape == (2, 3, 5)
    assert torch.equal(batch[..., 2], series[2])
    assert depth_labels(batch).tolist() == [[3, 3, 3]] * 2
    with pytest.raises(ValueError):
        per_depth_ce_matrix([torch.zeros(2, 3)])
    with pytest.raises(ValueError):
        per_depth_ce_matrix([torch.zeros(2, 3), torch.zeros(3, 2)])


# ---- training ------------------------------------------------------------

def test_it_fits_a_trivially_separable_problem():
    torch.manual_seed(11)
    clf = classifier(hidden=16, lr=2e-2)
    centres = torch.randn(DEPTH_LABELS.n_classes, 8) * 6.0
    truth = torch.arange(DEPTH_LABELS.n_classes).repeat_interleave(20)
    states = centres[truth] + torch.randn(truth.numel(), 8) * 0.3
    assert clf.steps == 0
    for _ in range(400):
        record = clf.step(states, truth)
    assert record['correct'] == truth.numel()
    assert record['loss'] < 1e-2
    assert clf.steps == 400
    assert clf.predict(states).tolist() == truth.tolist()
    assert depth_accuracy(clf.predict(states), truth)['accuracy'] == 1.0


def test_its_loss_never_reaches_back_into_the_cognitive_body():
    clf = classifier()
    anchors = torch.randn(6, 8, requires_grad=True)
    clf.step(anchors, torch.arange(6))
    assert anchors.grad is None
    assert clf.predict(anchors).numel() == 6


def test_step_refuses_unlabelled_rows_and_wrong_widths():
    clf = classifier()
    states = torch.randn(4, 8)
    with pytest.raises(ValueError):
        clf.step(states, torch.tensor([0, 1, NO_LABEL, 3]))
    with pytest.raises(ValueError):
        clf.step(torch.randn(4, 6), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.step(states.reshape(2, 2, 8), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.step(states, torch.zeros(3, dtype=torch.long))
    with pytest.raises(ValueError):
        clf.step(states, torch.full((4,), DEPTH_LABELS.n_classes, dtype=torch.long))
    assert clf.step(torch.zeros(0, 8), torch.zeros(0, dtype=torch.long)) == {
        'loss': 0.0, 'correct': 0, 'n': 0}
    assert clf.steps == 0


# ---- carried by the checkpoint extra -------------------------------------

def test_snapshot_and_restore_round_trip():
    clf = classifier()
    states = torch.randn(12, 8)
    truth = torch.arange(12) % DEPTH_LABELS.n_classes
    for _ in range(5):
        clf.step(states, truth)
    snapshot = clf.snapshot()
    assert snapshot['schema'] == SCHEMA
    assert (snapshot['dim'], snapshot['hidden'], snapshot['n_classes']) == (8, 16, 6)
    assert snapshot['ticks'] == [1, 2, 4, 8, 16]
    assert snapshot['steps'] == 5
    assert set(snapshot) == {
        'schema', 'dim', 'hidden', 'n_classes', 'ticks', 'steps', 'state', 'optimizer'}
    assert not any(torch.is_tensor(value) and value.requires_grad
                   for value in snapshot['state'].values())

    with torch.no_grad():
        clf.head.weight.add_(3.0)          # drift away from the snapshot
    restored = restore(snapshot)
    assert restored is not None
    for name, value in snapshot['state'].items():
        assert torch.equal(restored.state_dict()[name], value)
    assert restored.steps == 5
    probe = torch.randn(6, 8)
    assert torch.equal(restored(probe), restore(snapshot)(probe))

    # A restored classifier continues identically, moments included.
    before = restored.step(probe, truth[:6])
    after = restore(snapshot).step(probe, truth[:6])
    assert before == after
    twin = restore(snapshot)
    twin.step(probe, truth[:6])
    for name, value in restored.state_dict().items():
        assert torch.equal(twin.state_dict()[name], value)


def test_training_a_restored_classifier_never_writes_back_into_the_snapshot():
    clf = classifier()
    states = torch.randn(12, 8)
    truth = torch.arange(12) % DEPTH_LABELS.n_classes
    for _ in range(5):
        clf.step(states, truth)
    snapshot = clf.snapshot()
    frozen = {name: value.clone() for name, value in snapshot['state'].items()}
    frozen_moments = {index: {key: value.clone() for key, value in group.items()
                              if torch.is_tensor(value)}
                      for index, group in snapshot['optimizer']['state'].items()}
    assert frozen_moments                        # moments exist to be corrupted
    restored = restore(snapshot)
    for _ in range(20):
        restored.step(states, truth)
    for name, value in frozen.items():
        assert torch.equal(snapshot['state'][name], value)
    for index, group in snapshot['optimizer']['state'].items():
        for key, value in frozen_moments[index].items():
            assert torch.equal(group[key], value)
    fresh = restore(snapshot)
    for name, value in snapshot['state'].items():
        assert torch.equal(fresh.state_dict()[name], value)


def test_restoring_a_missing_snapshot_is_a_clean_noop():
    assert restore(None) is None
    extra = stamp_stage({}, LearningStage.FOUNDATION_PRETRAINING)
    assert restore(extra.get('depth_classifier')) is None


def test_a_tampered_snapshot_is_rejected_rather_than_guessed():
    snapshot = classifier().snapshot()
    with pytest.raises(ValueError):
        restore(dict(snapshot, schema='other/v9'))
    with pytest.raises(ValueError):
        restore({key: value for key, value in snapshot.items() if key != 'optimizer'})
    with pytest.raises(ValueError):
        restore('not-a-dict')
    with pytest.raises(ValueError):
        restore(dict(snapshot, hidden=999))
    with pytest.raises(ValueError):
        restore(dict(snapshot, n_classes=4))
    with pytest.raises(ValueError):
        restore(dict(snapshot, ticks=[4, 2]))


def test_the_extra_carries_it_without_disturbing_the_stage_contract():
    clf = classifier()
    extra = stamp_stage({}, LearningStage.FOUNDATION_PRETRAINING)
    extra['depth_classifier'] = clf.snapshot()
    assert validate_checkpoint_contract(extra) is LearningStage.FOUNDATION_PRETRAINING
    assert 'depth_classifier' in stamp_stage(
        extra, LearningStage.FOUNDATION_PRETRAINING)
    # Unknown keys are carried verbatim, but the contract still bites on the
    # keys it does own: an instrument must not be able to buy a capability.
    with pytest.raises(ValueError):
        validate_checkpoint_contract(dict(extra, capabilities={}))


# ---- shape and accuracy reporting ----------------------------------------

def test_dim_hidden_and_n_classes_are_validated():
    for bad in (0, -4, 8.0, None):
        with pytest.raises(ValueError):
            DepthClassifier(bad, 16, 6)
        with pytest.raises(ValueError):
            DepthClassifier(8, bad, 6)
    with pytest.raises(ValueError):
        DepthClassifier(8, 16, 0)
    with pytest.raises(ValueError):
        DepthClassifier(8, 16, 3)          # the 6-class menu is fixed by the ladder
    with pytest.raises(ValueError):
        DepthClassifier(8, 16, 6, lr=0.0)
    with pytest.raises(ValueError):
        DepthClassifier(8, 16, 6, weight_decay=-1.0)
    with pytest.raises(ValueError):
        DepthClassifier.for_ladder(8, 16, labels=DepthLabel((4, 2)))
    assert DepthClassifier.for_ladder(8, 16, labels=DepthLabel((2, 4))).n_classes == 3


def test_accuracy_reports_a_breakdown_and_never_invents_a_rate():
    report = depth_accuracy(torch.tensor([0, 1, 2, 3, NO_LABEL]),
                            torch.tensor([0, 1, 3, 3, 4]))
    assert report['accuracy'] == pytest.approx(0.75)
    assert (report['correct'], report['total'], report['ignored']) == (3, 4, 1)
    assert report['per_class']['3'] == {
        'ticks': 4, 'support': 2, 'correct': 1, 'accuracy': 0.5}
    assert report['per_class']['4']['support'] == 0
    assert report['per_class']['4']['accuracy'] is None
    empty = depth_accuracy(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    assert empty['accuracy'] is None and empty['total'] == 0
    with pytest.raises(ValueError):
        depth_accuracy(torch.tensor([0, 1]), torch.tensor([0]))
    with pytest.raises(ValueError):
        depth_accuracy(torch.tensor([6]), torch.tensor([6]))
