"""Causal learning, partial programs, numerical ordering and finite growth work."""

import json
import math
from fractions import Fraction

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.core import Edge, _pair
from mind_seed.machine import execute
from mind_seed.schema import canonical_bytes


def core():
    subject = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    subject.add_result_channel('evaluation')
    return subject


def born(path=None, *, authorize_goal=True):
    subject = core()
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(subject, organ, budget=100, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), subject.config, budget=100))
    if authorize_goal:
        runtime.set_goal(GoalSpec.feedback(), authority='owner')
    return runtime


def test_partial_node_keeps_default_state_and_its_feedback_gradient():
    subject = core()
    subject.nodes[0].program = [['input', 1, 'obs.signal'], ['halt']]
    subject.nodes[0].bias = .25
    subject.prediction_weights['evaluation'][0] = .5
    subject.tick({'obs.signal': 1}, forced_actions={'act.motor': 1})
    context = subject.capture_context()
    assert context['default_nodes'] == [True]
    assert subject.nodes[0].state != 0
    subject.learn({'obs.signal': 0}, update=False)
    before = subject.input_weights['obs.signal'][0]
    subject.learn_result(context, {'evaluation': -1})
    assert subject.input_weights['obs.signal'][0] != before


def test_explicit_node_state_still_owns_computation():
    subject = core()
    subject.nodes[0].state = .75
    subject.nodes[0].program = [['input', 0, 'previous'], ['emit', 'state', 0], ['halt']]
    subject.tick({'obs.signal': 1}, forced_actions={'act.motor': 1})
    context = subject.capture_context()
    assert context['default_nodes'] == [False]
    assert subject.nodes[0].state == .75
    subject.learn({'obs.signal': 0}, update=False)
    before = subject.input_weights['obs.signal'][0]
    subject.learn_result(context, {'evaluation': -1})
    assert subject.input_weights['obs.signal'][0] == before


def test_activation_source_survives_restore_and_partial_program_continuation():
    from dataclasses import replace
    subject = core()
    subject.config = replace(subject.config, machine_fuel=2)
    subject.nodes[0].program = [['input', 0, 'previous'], ['const', 1, 0],
                                ['emit', 'state', 0], ['halt']]
    subject.nodes[0].state = .75
    subject.tick({'obs.signal': 1}, forced_actions={'act.motor': 1})
    assert subject.default_nodes == [True]
    restored = SeedCore.from_state_dict(subject.state_dict())
    assert restored.capture_context() == subject.capture_context()
    restored.learn({'obs.signal': 0}, update=False)
    restored.tick({'obs.signal': -1}, forced_actions={'act.motor': -1})
    assert restored.nodes[0].state == .75
    assert restored.default_nodes == [False]
    assert SeedCore.from_state_dict(restored.state_dict()).default_nodes == [False]


def test_activation_sources_follow_graph_and_saved_experience_migration():
    from mind_seed.future import migration_records
    runtime = born()
    runtime.tick()
    original = runtime.core.capture_context()
    assert original['default_nodes'] == [True]
    add = [{'op': 'add_node'}]
    candidate = runtime.core.rewrite_candidate(runtime.core.propose_rewrite(add))
    assert candidate.default_nodes == [True, False]
    records = migration_records(runtime, add)
    identity = next(iter(records))
    assert records[identity]['context']['default_nodes'] == [True, False]
    assert records[identity]['original_context'] == original
    runtime.records = records
    records = migration_records(runtime, [{'op': 'delete_node', 'node': 0}])
    assert records[identity]['context']['default_nodes'] == [False]
    assert len(records[identity]['context']['states']) == 1


def test_trace_one_includes_current_feedback_and_accumulated_trace_restores():
    from dataclasses import replace
    subject = core()
    subject.config = replace(subject.config, trace_decay=1)
    subject = subject.rewrite_candidate(subject.propose_rewrite([
        {'op': 'connect', 'source': 0, 'target': 0, 'weight': 0}]))
    subject.edges[0].trace = .2
    subject.prediction_weights['evaluation'][0] = .5
    context = {'states': [.25], 'previous': [.5], 'observations': {'obs.signal': 1},
               'actions': {'act.motor': 1}, 'default_nodes': [True]}
    other = subject.clone()
    subject.learn_result(context, {'evaluation': 1})
    other.learn_result(context, {'evaluation': -1})
    assert subject.edges[0].trace != other.edges[0].trace
    subject.edges[0].trace = 2.5
    assert SeedCore.from_state_dict(subject.state_dict()).edges[0].trace == 2.5


def test_feedback_order_keeps_logit_differences_after_tanh_saturates():
    subject = core()
    goal = GoalSpec.feedback()
    subject.add_result_channel(goal.result_channel)
    subject.last_observations = {'obs.signal': 0}
    subject.prediction_bias[goal.result_channel] = 30
    subject.action_effects[goal.result_channel]['act.motor'] = 2
    assert math.tanh(28) == math.tanh(32) == 1
    actions = subject._choose_actions({}, {'act.motor': (-1, 1)}, goal,
                                      {'act.motor': (-1, 1)})
    assert actions == {'act.motor': 1}


def test_nonreading_programs_do_not_materialize_history(monkeypatch):
    subject = core()
    subject.nodes[0].program = [['input', 1, 'obs.signal'], ['halt']]
    subject.learning_program = [['halt']]
    subject.rules['selection'] = [['halt']]
    subject.rules['prediction'] = [['const', 0, 0]] + [
        ['emit', key, 0] for key in subject.output_channels] + [['halt']]
    def unused():
        raise AssertionError('this program cannot read context')
    monkeypatch.setattr(subject, 'retained_context', unused)
    subject.tick({'obs.signal': 1}, forced_actions={'act.motor': 1})
    subject.learn({'obs.signal': 0})
    subject.learn_result(subject.capture_context(), {'evaluation': 0})


def test_full_context_is_readable_and_pinned_across_a_quantum():
    subject = core()
    subject.memory['early'] = 'remember-me'
    subject.memory['large'] = 'x' * 900000
    data = subject.retained_context()
    decoded = json.loads(data)
    assert decoded['memory']['early'] == 'remember-me' and 'truncated' not in decoded
    offset = data.index(b'remember-me')
    code = [['const', 0, offset], ['recall', 1, 0], ['emit', 'byte', 1], ['halt']]
    first = execute(code, {}, fuel=1, context=data)
    assert first.status == 'Timeout'
    final = execute(code, {}, state=first.state, fuel=3, context=b'new context')
    assert final.status == 'Done' and final.outputs['byte'] == str(ord('r'))
    assert final.state['context'] == ''


def offer_memory(subject, contract):
    subject.search_cursor += 1
    return subject.propose_rewrite([{'op': 'memory', 'key': 'tiny', 'value': 1}],
                                   source='fixed_grammar')


def test_growth_migration_charges_changed_data_not_unchanged_life(monkeypatch):
    monkeypatch.setattr(SeedCore, 'next_rewrite', offer_memory)
    small, large = born(), born()
    large.core.memory['unchanged'] = 'x' * 500000
    left, right = small.develop(), large.develop()
    assert left['status'] == right['status'] == 'TRIAL_STARTED'
    assert Fraction(left['cost']) == Fraction(right['cost'])
    assert left['migration_bytes'] == right['migration_bytes'] < 1000


def test_default_trial_reaches_next_action_and_restores_in_between(tmp_path, monkeypatch):
    def offer(subject, contract):
        subject.search_cursor += 1
        return subject.propose_rewrite([{'op': 'rule', 'name': 'prediction', 'code':
            [['const', 0, 1]] + [['emit', key, 0] for key in subject.output_channels] + [['halt']]}],
            source='fixed_grammar')
    monkeypatch.setattr(SeedCore, 'next_rewrite', offer)
    runtime = born(tmp_path)
    runtime.develop()
    command = runtime.tick()['command_id']
    runtime.feedback('first', command, -1, authority='owner', search=True)
    assert runtime.growth_trial['feedbacks'] == 1
    assert runtime.growth_trial['expected_feedbacks'] == 2
    assert runtime.rewrite_due is None
    runtime.save_checkpoint()
    saved = canonical_bytes(runtime.state_dict())
    restored = born(tmp_path, authorize_goal=False)
    assert restored.restore_latest()
    assert canonical_bytes(restored.state_dict()) == saved
    command = restored.tick()['command_id']
    restored.feedback('second', command, -1, authority='owner', search=False)
    assert restored.growth_trial is None
    assert restored.core.step_index == 2


def test_invalid_byte_slot_offers_a_local_current_program_mutation():
    subject = core()
    subject.nodes[0].program = [['input', 1, 'obs.signal'], ['emit', 'state', 0], ['halt']]
    # local ordinal 7: role=node, kind=emit-register, variant=0.
    ordinal = 7
    subject.search_cursor = 2 * ordinal + 1
    proposal = subject.next_rewrite(None)
    assert proposal.source == 'local_program_mutation'
    assert proposal.operations == [{'op': 'program', 'node': 0, 'code': [
        ['input', 1, 'obs.signal'], ['emit', 'state', 1], ['halt']]}]
    assert subject.nodes[0].program[1] == ['emit', 'state', 0]
    assert subject.search_cursor == 2 * ordinal + 2


def test_implicit_program_emits_the_register_it_computed():
    subject = core()
    # prediction role=3, target_rank=0, one input atom at word_rank=1, implicit stream.
    code_rank = 2 * _pair(0, 1)
    ordinal = 7 * _pair(0, code_rank) + 3
    subject.search_cursor = 4 * ordinal + 2
    proposal = subject.next_rewrite(None)
    assert proposal.source == 'short_code_enumeration'
    code = proposal.operations[0]['code']
    assert code[0] == ['input', 1, 'obs.signal']
    assert code == [['input', 1, 'obs.signal'], ['emit', 'obs.signal', 1], ['halt']]


def test_custom_predictor_can_still_replace_birth_prediction():
    subject = core()
    subject.rules['prediction'] = [['const', 0, 0], ['emit', 'predict.default', 0],
                                   ['const', 0, -.5]] + [
        ['emit', key, 0] for key in subject.output_channels] + [['halt']]
    subject.tick({'obs.signal': 1}, forced_actions={'act.motor': 1})
    subject.learn({'obs.signal': 0})
    subject.learn_result(subject.capture_context(), {'evaluation': 1})
    assert set(subject._predict({'act.motor': 1}).values()) == {-.5}


def test_zero_predictor_and_partial_learner_keep_feedback_reaching_actions():
    subject = core()
    for container, key in subject._parameters():
        container[key] = 0.0
    # Exact instruction shape of the predictor that collapsed batch 004:
    # input writes r1; emit reads untouched r0. Its zero residual is identity.
    subject.rules['prediction'] = [['input', 1, 'state.0']] + [
        ['emit', key, 0] for key in subject.output_channels] + [['halt']]
    address = next(i for i, (container, key) in enumerate(subject._parameter_bindings())
                   if container is subject.input_weights['obs.signal'])
    subject.learning_program = [['input', 0, 'error.obs.signal'],
                                ['emit', f'set.{address}', 0], ['halt']]
    subject.tick({'obs.signal': 0}, forced_actions={'act.motor': 1})
    context = subject.capture_context()
    subject.learn({'obs.signal': 0}, update=False)
    positive, negative = subject.clone(), subject.clone()
    positive.learn_result(context, {'evaluation': 1})
    negative.learn_result(context, {'evaluation': -1})
    rate = subject.config.learning_rate / 2
    assert positive.action_effects['evaluation']['act.motor'] == rate
    assert negative.action_effects['evaluation']['act.motor'] == -rate
    goal = GoalSpec.feedback(channels=('evaluation',))
    limits, values = {'act.motor': (-1, 1)}, {'act.motor': (-1, 1)}
    assert positive._choose_actions({}, limits, goal, values) == {'act.motor': 1}
    assert negative._choose_actions({}, limits, goal, values) == {'act.motor': -1}
    assert positive.rules == negative.rules == subject.rules
    assert positive.learning_program == subject.learning_program


def test_partial_prediction_uses_composite_error_for_local_birth_update():
    subject = core()
    for container, key in subject._parameters():
        container[key] = 0.0
    subject.rules['prediction'] = [['const', 0, .5], ['emit', 'evaluation', 0], ['halt']]
    subject.tick({'obs.signal': 0}, forced_actions={'act.motor': 1})
    context = subject.capture_context()
    assert subject.last_predictions == {'obs.signal': 0, 'evaluation': math.tanh(.5)}
    subject.learn({'obs.signal': 0}, update=False)
    subject.learn_result(context, {'evaluation': 1})
    delta = 1 - math.tanh(.5)
    assert subject.prediction_bias['evaluation'] == subject.config.learning_rate * delta / 2
    assert subject._predict({'act.motor': 1}, context)['evaluation'] == math.tanh(
        .5 + subject.config.learning_rate * delta)
    restored = SeedCore.from_state_dict(subject.state_dict())
    assert restored._predict({'act.motor': 1}, context) == subject._predict({'act.motor': 1}, context)


def test_prediction_preparation_is_local_to_one_choice(monkeypatch):
    subject = core()
    subject.rules['prediction'] = [['input', 0, 'action.act.motor'],
                                   ['emit', 'evaluation', 0], ['halt']]
    subject.memory['retained'] = 'x' * 10000
    prepared, calls = [], []
    original = subject._prepare_rule
    def prepare(name, inputs):
        run = original(name, inputs)
        if name != 'prediction':
            return run
        prepared.append(name)
        def invoke(extra):
            calls.append(extra['action.act.motor'])
            return run(extra)
        return invoke
    monkeypatch.setattr(subject, '_prepare_rule', prepare)
    goal = GoalSpec.feedback(channels=('evaluation',))
    values = {'act.motor': (-1, 0, 1)}
    assert subject._choose_actions({}, {'act.motor': (-1, 1)}, goal, values) == {'act.motor': 1}
    assert prepared == ['prediction'] and calls == [-1, 0, 1]
    subject.rules['prediction'] = [['input', 0, 'resource.memory_used'],
                                   ['emit', 'evaluation', 0], ['halt']]
    left = subject._prediction_evaluator()
    first = left({'act.motor': 0})[1]['evaluation']
    subject.memory['later'] = 'another memory'
    second = subject._prediction_evaluator()({'act.motor': 0})[1]['evaluation']
    assert second > first
    assert left({'act.motor': 0})[1]['evaluation'] == first


def test_feedback_order_compares_replacement_and_composite_on_same_scale():
    subject = core()
    subject.prediction_bias['evaluation'] = .4
    subject.rules['prediction'] = [
        ['input', 0, 'action.act.motor'], ['emit', 'predict.default', 0],
        ['const', 0, .5], ['emit', 'evaluation', 0],
        ['const', 0, 0], ['emit', 'obs.signal', 0], ['halt']]
    # -1 uses a full replacement p=.5, +1 uses tanh(.4+.5) > .5.
    assert subject._choose_actions({}, {'act.motor': (-1, 1)},
        GoalSpec.feedback(channels=('evaluation',)), {'act.motor': (-1, 1)}) == {'act.motor': 1}


def test_cli_trial_defaults_match_runtime_and_keep_explicit_windows():
    from mind_seed.cli import build_parser
    from mind_seed.runtime import DEFAULT_TRIAL_FEEDBACKS
    parser = build_parser()
    for args in (['teach'], ['life', '--checkpoint-dir', 'unused',
                              '--opportunities', '1', '--resource-limit', '1']):
        assert parser.parse_args(args).trial_feedbacks == DEFAULT_TRIAL_FEEDBACKS == 2
        assert parser.parse_args(args + ['--trial-feedbacks', '1']).trial_feedbacks == 1
