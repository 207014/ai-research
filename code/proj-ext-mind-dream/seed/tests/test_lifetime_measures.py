"""Endpoint instrumentation gates only. No pilot training, saved subject, or new exam."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import lifetime_measures as lm
from scripts.world_measurements import item_exact
from seed.core import CoreConfig, SeedCore
from seed.world import C16WorldOrgan


def small_core():
    spec = C16WorldOrgan().describe()
    return SeedCore(CoreConfig(seed=42, initial_nodes=3, initial_edges=3),
                    prediction_channels=spec.observation_channels, action_channels=tuple(spec.action_limits))


def test_same_saved_questions_same_frozen_bytes_no_live_side_effects(monkeypatch):
    monkeypatch.setattr(lm, 'FIT_BLOCKS', 1)
    monkeypatch.setattr(lm, 'SCORE_BLOCKS', 1)
    core = small_core()
    core.growth_state['attempts'] = 5
    snapshot = core.state_dict()
    questions = ['past', '\u4e2d\u6587', 'z', 'x' * 70]
    baseline = lm.measures(core, questions)
    for row, q in zip(baseline['history']['rows'], questions, strict=True):
        assert row == item_exact(snapshot, q.encode()) | {'item_hex': q.encode().hex()}
    questions.clear()  # the end must not read mutable progress again
    out = lm.measures(core, before=json.loads(json.dumps(baseline, allow_nan=False)))
    assert out['start']['history'] == out['end']['history']
    assert out['end']['mc'] == baseline['mc'] and out['mc_delta'] == 0
    assert out['end']['resource_memory_available'] == baseline['resource_memory_available']
    assert core.state_dict() == snapshot
    assert not hasattr(core, '_choice_memory_available')


def test_retention_counts_only_distinct_nonempty_start_mastered_windows():
    def rows(predictions):
        items = [b'aAA', b'bBB', b'cCC', b'dDD', b'aAA', b'z']
        return [lm.answer_metrics(it, 1, got) for it, got in zip(items, predictions, strict=True)]

    start = rows([b'AA', b'BB', b'Cx', b'xx', b'AA', b''])
    end = rows([b'AA', b'xB', b'CC', b'xx', b'AA', b''])
    r = lm._retention(start, end)
    assert r['baseline_mastered'] == [0, 1] and r['measured_questions'] == 4
    assert r['retained'] == [0] and r['lost'] == [1] and r['retained_fraction'] == .5
    assert r['newly_correct'] == [2]
    r = lm._retention(start[2:4], end[2:4])
    assert r['status'] == 'no_baseline_mastery' and r['retained_fraction'] is None
    assert r['newly_correct'] == [0]
    assert lm._retention(start[-1:], end[-1:])['status'] == 'no_measurable_history'
    assert lm._retention([], [])['retained_fraction'] is None


def test_all_lags_balanced_conditional_on_nuisance_and_other_lags():
    fit = lm._episodes(48101, lm.FIT_BLOCKS)
    test = lm._episodes(48102, lm.SCORE_BLOCKS)
    assert not set(fit).intersection(test)
    for episodes in (fit, test):
        for i in range(0, len(episodes), 16):
            block = episodes[i:i+16]
            assert len({bytes(x & 254 for x in ep[:4]) for ep in block}) == 1
            assert all(len(ep) == 5 and ep[-1] == 0 for ep in block)
            assert len(set(block)) == 16
            labels = lm._targets(block)
            assert set(labels.ravel()) == {-1, 1} and np.all(labels.sum(axis=0) == 0)
            assert np.array_equal(labels.T @ labels, np.eye(4) * 16)


class DelayTap:
    """Diagnostic fixture: expose only a known delay tap; no labels in its protocol."""
    action_channels = tuple(lm.NEUTRAL_ACT)
    growth_state = {}
    pending = False

    def __init__(self, delay):
        self.delay = delay
        self.bits = [0.] * 5
        self.nodes = [SimpleNamespace(state=0.)]

    def _clone_for_eval(self):
        return DelayTap(self.delay)

    def tick(self, obs, *, forced_actions, action_limits, adapt, traces):
        assert not self.pending and not adapt and not traces
        assert set(obs) == set(lm.byte_obs(0)) and forced_actions == lm.NEUTRAL_ACT
        self.bits = self.bits[1:] + [obs['read.bit.0']]
        self.nodes[0].state = self.bits[-1-self.delay]
        self.pending = True
        return {}, forced_actions

    def learn(self, obs, *, update):
        assert self.pending and not update and set(obs) == set(lm.byte_obs(0))
        self.pending = False


@pytest.mark.parametrize('delay', range(5))
def test_query_only_is_floor_and_single_past_tap_maps_to_its_own_lag(delay):
    tap = DelayTap(delay)
    out = lm._mc(tap, lm._wires(tap), 100)
    target = np.eye(5)[delay, 1:]
    assert out['r2_delay_1_to_4'] == pytest.approx(target, abs=1e-5)
    assert out['fixed_mean_r2'] == 0
    assert out['permutation_floor']['mc_1_to_4'] < .15
    assert not tap.pending and tap.bits == [0.] * 5


def test_no_reselection_or_measurement_of_unsettled_core():
    core = small_core()
    with pytest.raises(ValueError, match='either'):
        lm.measures(core, ['replacement'], before={})
    core.pending = True
    with pytest.raises(ValueError, match='completed heartbeat'):
        lm.measures(core, [])
