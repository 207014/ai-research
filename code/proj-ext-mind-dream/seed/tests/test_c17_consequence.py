import pytest

from seed.core import CoreConfig, DELAYED_CREDIT_STEPS, GROWTH_GRACE_STEPS, SeedCore
from seed import write_trial
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, WorldTrial


def seed():
    return SeedCore(CoreConfig(initial_nodes=1, initial_edges=0),
                    prediction_channels=('signal',), action_channels=('move',))


def test_learning_judge_only_consumes_actual_next_observations():
    core = seed()
    item = {'inputs': {'signal': -1.}, 'targets': {}, 'actions': {'move': 1.}}
    with pytest.raises(ValueError, match='actual next'):
        core._exp_eval(core, item, learn=True)
    assert core.step_index == 0
    measured = dict(item, targets={'signal': 1.}, next_observations={'signal': 1.})
    core._exp_eval(core, {'sequence': [dict(item, next_observations={'signal': .2}), measured]}, learn=True)
    assert [r['targets'] for r in core.growth_state['exp_buffer']] == [{'signal': .2}, {'signal': 1.}]


def test_experience_undo_on_nested_frozen_shadow_never_writes_parent():
    core = seed()
    orig = core.ensure_experience()['alpha']
    a = core._choice_snapshot()
    b = a._choice_snapshot()
    b._apply_undo({'kind': 'experience', 'keys': ['alpha'], 'fields': {'alpha': .125}})
    assert b.ensure_experience()['alpha'] == .125
    assert a.ensure_experience()['alpha'] == core.ensure_experience()['alpha'] == orig


def test_legacy_prediction_memory_ref_does_not_open_a_write_trial():
    core = seed()
    core.ensure_experience()
    core.rules['prediction'] = [['ref_load', 0, 'memory', ['experience_model', 'retrieval', 'sharp']],
                                ['emit', 'prediction.gain', 0], ['halt']]
    core.rules['memory'] = [['const', 0, -1], ['emit', 'w.sharp', 0], ['halt']]
    entry = {'draw': {'draw_id': [1]}, 'birth_step': 0, 'until_step': 64, 'position': ['rule', 'memory'],
             'undo': [{'kind': 'rule', 'name': 'memory', 'old': None}]}
    core.growth_state['probation'] = [entry]
    write_trial.begin(core, entry)
    assert not getattr(core, '_write_trials', {})
    assert write_trial.finish(core, entry) == (None, 'no_current_prediction_reader')


def test_no_reader_is_reported_as_such_without_learning_shadows():
    core = seed()
    entry = {'undo': [{'kind': 'experience', 'keys': ['alpha'], 'fields': {}}], 'draw': {'draw_id': [1]}}
    write_trial.begin(core, entry)
    assert not getattr(core, '_write_trials', {})
    assert write_trial.finish(core, entry) == (None, 'no_current_prediction_reader')



@pytest.mark.parametrize('action,baseline,seed_id,instances,earned,interrupt', [
    (1, 0, 9, 25, 1.625, False), (0, 1, 9, 25, -1.625, False),
    (-1, 0, 1, 25, -18 / 11, False), (0, -1, 1, 25, 18 / 11, False),
    (1, 0, 9, 6, None, False), (1, 0, 9, 6, None, True),
])
def test_action_program_gets_bounded_time_to_earn_signed_return(
        monkeypatch, action, baseline, seed_id, instances, earned, interrupt):
    def program(value):
        return [['const', 0, value], ['emit', 'action.world.act', 0], ['halt']]

    organ = C16WorldOrgan(reaction_window=True, trials=[
        WorldTrial(str(i), 1, 1, (17, 9)) for i in range(instances)])
    shell = LiveShell(organ, config=CoreConfig(seed=seed_id, initial_nodes=1, initial_edges=0,
                                               learning_rate=0.0, exploration=0.4))
    shell.load_or_birth()
    core = shell.core
    owner = core.nodes[0].uid
    core.nodes[0].program = program(baseline)
    proposal = core.propose_rewrite({'op': 'program', 'node': 0, 'code': program(action)})
    undo = []
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    policy = core._growth_policy(owner)
    draw = {'draw_id': [1], 'owner_uid': owner, 'source_uid': policy['uid'],
            'step': 0.1, 'cap': 1.0,
            'gradient': [[1.0] + [0.0] * (len(policy['h']) - 1), [0.0] * len(policy['w'])]}
    position = ['program', owner]
    core.growth_state['probation'] = [{
        'position': position, 'positions': [position], 'ops': proposal.operations,
        'birth_step': 0, 'until_step': GROWTH_GRACE_STEPS, 'undo': undo,
        'draw': draw, 'initiator_uid': owner,
    }]
    monkeypatch.setattr(core, 'develop', lambda: None)
    shell.run(GROWTH_GRACE_STEPS + 1)
    assert core.growth_state['probation'] and policy['revision'] == 0
    assert core.nodes[0].program == program(action)
    assert core.growth_state['choice_log']
    assert all(r['support'] == [-1.0, 0.0, 1.0] and r['propensity'] == 1 / 3
               for r in core.growth_state['choice_log'])

    if interrupt:
        core.start_world_evidence()
    while core.growth_state['probation'] and shell.step <= DELAYED_CREDIT_STEPS:
        shell.step_once()
    assert not core.growth_state['probation']
    receipt = core.growth_state['recent'][-1]
    assert receipt['local_policy_return'] == (None if earned is None else pytest.approx(earned))
    assert receipt['prediction_advantage'] == 0.0
    if earned is None:
        assert receipt['status'] == 'UNKNOWN' and 'after' not in receipt
        assert draw['status'] == 'UNKNOWN' and policy['revision'] == 0
        if interrupt:
            assert receipt['step'] == GROWTH_GRACE_STEPS + 1
            assert receipt['unknown_reason'] == 'choice_evidence_interrupted'
        else:
            assert receipt['step'] == DELAYED_CREDIT_STEPS
            assert receipt['choice']['status'] == 'UNKNOWN'
    else:
        assert draw['status'] == 'settled' and policy['revision'] == 1
        assert policy['h'][0] == pytest.approx(earned * 0.1)
        assert receipt['local_policy_targets'] == [[owner, policy['uid'], 1, 1.0]]
        assert GROWTH_GRACE_STEPS < receipt['step'] < DELAYED_CREDIT_STEPS
        assert receipt['score_kind'] == 'choice_ips' and receipt['after'] == pytest.approx(earned)
    assert core.nodes[0].program == program(action if earned and earned > 0 else baseline)


def test_birth_write_choice_records_the_same_neutral_draw_and_private_writes(monkeypatch):
    def program(value):
        return [['const', 0, value], ['emit', 'action.world.act', 0], ['halt']]

    organ = C16WorldOrgan(trials=[WorldTrial(str(i), 1, 1, (17, 9)) for i in range(12)])
    shell = LiveShell(organ, config=CoreConfig(seed=1, initial_nodes=1, initial_edges=0,
                                               learning_rate=0.0, exploration=0.4))
    shell.load_or_birth()
    core = shell.core
    core.nodes[0].program = program(0)
    undo = []
    proposal = core.propose_rewrite([{'op': 'program', 'node': 0, 'code': program(1)},
                                     {'op': 'rule', 'name': 'memory',
                                      'code': [['const', 0, -1], ['emit', 'w.sharp', 0], ['halt']]}])
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    entry = {'draw': {'draw_id': [2]}, 'birth_step': 0, 'until_step': 64, 'undo': undo,
             'position': ['program', core.nodes[0].uid]}
    core.growth_state['probation'] = [entry]
    write_trial.begin(core, entry)
    cur, base = core._write_trials[(2,)]
    assert cur.ensure_experience()['retrieval'] == base.ensure_experience()['retrieval']
    monkeypatch.setattr(core, 'develop', lambda: None)
    shell.run(60)
    rows = core.growth_state['choice_log']
    assert {row['action'] for row in rows} == {-1.0, 0.0, 1.0}
    assert all(row['support'] == [-1.0, 0.0, 1.0] and row['propensity'] == 1 / 3
               and row['source'] == 'birth_sample' and row['outcome'] == row['action']
               and row['from_birth_write_trials'] == [[2]] and row['pairs'] == [[[2], 1.0, 0.0]]
               for row in rows)
    assert entry['observed_transitions'] == 60
    assert cur.ensure_experience()['retrieval']['sharp'] == -1
    assert base.ensure_experience()['retrieval']['sharp'] == 1
    assert core.ensure_experience()['retrieval']['sharp'] == -1
    obs, actions = dict(core.last_observations), dict(core.last_actions)
    core.growth_state['val_buffer'] = [{'inputs': obs, 'actions': actions, 'targets': organ.observe()}]
    assert write_trial.finish(core, entry) == ((0.0, 0.0), None)
