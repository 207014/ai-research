"""Deterministic reachability of the Core's existing learning and VM contracts."""

import json
import math
from itertools import product
import pytest

from mind_seed import CharacterOrgan, CoreConfig, GoalSpec, SeedCore
from mind_seed.machine import number
from mind_seed.core import _pair


def _core(nodes=1):
    return SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=0, exploration=0))


def _targets(core):
    return ([('program', i) for i in range(core.node_count)]
            + [('learning_program', i) for i in core._active_parameter_slots()]
            + [('experience_program', 0)]
            + [('rule', name) for name in ('prediction', 'selection', 'proposal', 'memory')])


def _position_for(core, target, rank, stream=0, length=1):
    # Pair address, body length, and word rank without a parameter sweep.
    kind, address = target
    if kind == 'program':
        role = 0
    elif kind == 'learning_program':
        role = 1
        address = core._active_parameter_slots().index(address) * len(core.output_channels)
    elif kind == 'experience_program':
        role, address = 2, 0
        if not core.memory.get('experience_model', {}).get('modes'):
            stream = 1  # No implicit probability target exists before observation.
    else:
        role = 3 + ('prediction', 'selection', 'proposal', 'memory').index(address)
        address = 0
    code_rank = 2 * _pair(length - 1, rank) + stream
    return 4 * (7 * _pair(address, code_rank) + role) + 2


def _target(operation):
    if operation['op'] == 'program':
        return ('program', operation['node'])
    if operation['op'] == 'rule':
        return ('rule', operation['name'])
    if operation['op'] == 'experience_program':
        return ('experience_program', 0)
    output = next(ins[1] for ins in operation['code'] if ins[0] == 'emit')
    return ('learning_program', int(output.removeprefix('set.')))


@pytest.mark.parametrize('nodes', [1, 2])
def test_short_code_visits_every_role_and_rank(nodes):
    core = _core(nodes)
    expected = _targets(core)
    for rank in (0, 1):
        seen = []
        for target in expected:
            # Proposal's implicit stream compiles complete structural JSON.
            core.search_cursor = _position_for(core, target, rank,
                                               stream=int(target == ('rule', 'proposal')))
            restored = SeedCore.from_state_dict(core.state_dict())
            proposal = core.next_rewrite(None)
            assert restored.next_rewrite(None) == proposal
            assert proposal.source == 'short_code_enumeration'
            operation = proposal.operations[0]
            seen.append(_target(operation))
            body = operation['code'][2:] if target[0] == 'learning_program' or target == ('rule', 'memory') else operation['code']
            assert body[0][:2] == ['input', rank]
        assert seen == expected


def test_short_code_roles_are_fair_before_parameter_addresses_finish():
    core = _core(16)
    core.experience_observe_data(b'x')
    seen = []
    for ordinal in range(7):
        core.search_cursor = 4 * ordinal + 2
        operation = core.next_rewrite(None).operations[0]
        seen.append(_target(operation))
    assert seen == [('program', 0), ('learning_program', 0), ('experience_program', 0),
                    ('rule', 'prediction'), ('rule', 'selection'),
                    ('rule', 'proposal'), ('rule', 'memory')]


@pytest.mark.parametrize('role,key', [
    ('selection', 'current.act.motor'), ('selection', 'step'),
    ('selection', 'goal.obs.signal'), ('selection', 'parameter.0'),
    ('prediction', 'parameter.0'), ('proposal', 'parameter.0'),
])
def test_short_code_can_read_existing_rule_inputs(role, key):
    core = _core()
    role_index = 3 + ('prediction', 'selection', 'proposal', 'memory').index(role)
    explicit = role == 'proposal'
    _, inputs, outputs, _ = core._program_generation_spec(role_index, explicit=explicit)
    body = [['input', 0, key]] + ([['emit', 'rewrite.0', 0]] if explicit else [])
    atoms = core._program_atoms(inputs, outputs if explicit else ())
    rank = sum(atoms.index(ins) * len(atoms) ** i for i, ins in enumerate(body))
    core.search_cursor = _position_for(core, ('rule', role), rank, int(explicit), len(body))
    proposal = core.next_rewrite(None)
    assert proposal.operations[0]['code'][0] == ['input', 0, key]
    candidate = core.rewrite_candidate(proposal)
    if key == 'parameter.0':
        container, name = candidate._parameters()[0]
        container[name] = 0.375
    actual = candidate._rule(role, {key: 0.375})
    assert set(actual.values()) == {'3/8'}


def _cursor_for(core, target, stream, body):
    """Invert the paired finite short-code enumeration without scanning ranks."""
    role = 0 if target[0] == 'program' else 3 + ('prediction', 'selection', 'proposal', 'memory').index(target[1])
    target_rank = target[1] if role == 0 else 0
    _, inputs, outputs, _ = core._program_generation_spec(role, target_rank, explicit=bool(stream))
    atoms = core._program_atoms(inputs, outputs if stream else ())
    word_rank = sum(atoms.index(ins) * len(atoms) ** i for i, ins in enumerate(body))
    return _position_for(core, target, word_rank, stream, len(body))


@pytest.mark.parametrize('nodes', [1, 2])
@pytest.mark.parametrize('stream', [0, 1])
def test_short_code_inverse_formula_reaches_both_streams(nodes, stream):
    core = _core(nodes)
    body = [['const', 0, -1]]
    if stream:
        body += [['emit', 'state', 0]]
    core.search_cursor = _cursor_for(core, ('program', 0), stream, body)
    saved_cursor = core.search_cursor
    proposal = core.next_rewrite(None)
    expected = body + ([] if stream else [['emit', 'state', 0]]) + [['halt']]
    assert proposal.operations[0]['code'] == expected
    assert core.search_cursor == saved_cursor + 1


def test_generated_node_outputs_override_selection_and_survive_restore():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0),
                    prediction_channels=('sensor',), action_channels=('motor.a', 'motor.b'))
    core.rules['selection'] = [['const', 0, -1], ['emit', 'action.motor.a', 0],
                               ['emit', 'action.motor.b', 0], ['halt']]
    body = [['const', 0, 1], ['emit', 'action.motor.a', 0],
            ['const', 1, -1], ['emit', 'action.motor.b', 1]]
    core.search_cursor = _cursor_for(core, ('program', 0), 1, body)
    proposal = core.next_rewrite(None)
    candidate = SeedCore.from_state_dict(core.rewrite_candidate(proposal).state_dict())
    candidate.tick({'sensor': -1})
    assert candidate.last_actions == {'motor.a': 1.0, 'motor.b': -1.0}
    assert candidate.last_selection['node_channels'] == ['motor.a', 'motor.b']
    assert candidate.rules['selection'] == core.rules['selection']


def test_generated_proposal_program_can_emit_complete_independent_bytes():
    core = _core()
    operations = [{'op': 'memory', 'key': 'scratch', 'value': 1}]
    raw = json.dumps(operations, separators=(',', ':')).encode()
    # Existing writable parameter inputs carry generic data; the enumerated
    # program emits each addressed byte independently, not a task template.
    while sum(binding is not None for binding in core._parameter_bindings()) < len(raw):
        core = core.rewrite_candidate(core.propose_rewrite([{'op': 'add_node'}]))
    parameters = [(slot, binding) for slot, binding in enumerate(core._parameter_bindings())
                  if binding is not None][:len(raw)]
    for value, (_, (container, key)) in zip(raw, parameters):
        container[key] = value / 64
    body = [['const', 1, 1]] + [['add', 1, 1, 1]] * 6
    for index, (slot, _) in enumerate(parameters):
        body += [['input', 0, f'parameter.{slot}'], ['mul', 0, 0, 1],
                 ['emit', f'rewrite.{index}', 0]]
    # Give this finite representation its declared instruction quantum.
    from dataclasses import replace
    core.config = replace(core.config, machine_fuel=len(body) + 1)
    core.search_cursor = _cursor_for(core, ('rule', 'proposal'), 1, body)
    proposal = core.next_rewrite(None)
    candidate = core.rewrite_candidate(proposal)
    candidate.search_cursor = 0
    generated = candidate.next_rewrite(None)
    assert generated.source == 'proposal_rule'
    assert generated.operations == operations
    assert 'scratch' not in candidate.memory


@pytest.mark.parametrize('cursor,source', [
    (1012, 'fixed_grammar'), (1014, 'short_code_enumeration'),
])
def test_invalid_learned_proposal_preserves_existing_search_paths_and_cursor(cursor, source):
    core = _core(16)
    core.search_cursor = cursor
    container, key = core._parameters()[6]
    container[key] = 0.5
    # The learned rule found in the subject emits one NUL byte: not JSON.
    code = [['input', 0, 'parameter.6'], ['emit', 'rewrite.0', 0], ['halt']]
    baseline = SeedCore.from_state_dict(core.state_dict())
    expected = baseline.next_rewrite(None)
    assert expected.source == source
    core.rules['proposal'] = code
    proposal = core.next_rewrite(None)
    assert proposal is not None
    assert proposal.source == expected.source
    assert proposal.operations == expected.operations
    assert core.rules['proposal'] == code
    assert core.search_cursor == cursor + 1
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.search_cursor == cursor + 1
    assert restored.rules['proposal'] == code
    assert restored.next_rewrite(None) == core.next_rewrite(None)
    assert restored.search_cursor == core.search_cursor == cursor + 2


def test_generated_memory_rule_reads_real_consumers():
    core = _core()
    body = [['const', 0, -1], ['emit', 'pair.keep', 0], ['emit', 'mem.0.keep', 0],
            ['input', 1, 'state.updates'], ['emit', 'w.singles', 1]]
    # A general cross-scope program remains reachable through the complete byte stream.
    raw = json.dumps([{'op': 'rule', 'name': 'memory', 'code': body + [['halt']]}], separators=(',', ':')).encode()
    byte_rank = sum(256 ** length for length in range(len(raw))) + int.from_bytes(raw, 'big')
    core.search_cursor = 2 * byte_rank + 1
    proposal = core.next_rewrite(None)
    assert proposal.source == 'byte_enumeration'
    candidate = core.rewrite_candidate(proposal)
    candidate.ensure_experience()['updates'] = 3
    assert candidate.memory_policy()['singles'] == 3
    assert candidate.pair_decider()('a', 'b', {}, {}) == (False, 1.0)
    assert candidate.memory_decider()([(1, 0, 0)]) == [False]


def test_byte_enumeration_still_reaches_exact_original_operation():
    core = _core()
    raw = b'[{"op":"memory","key":"scratch","value":1}]'
    byte_rank = sum(256 ** length for length in range(len(raw))) + int.from_bytes(raw, 'big')
    core.search_cursor = 2 * byte_rank + 1
    proposal = core.next_rewrite(None)
    assert proposal.source == 'byte_enumeration'
    assert proposal.operations == json.loads(raw)


def test_generated_partial_learner_keeps_teacher_gradient_after_restore():
    core = _core()
    core.add_result_channel('evaluation')
    for container, key in core._parameters():
        container[key] = 0.0
    address = next(slot for slot, binding in enumerate(core._parameter_bindings())
                   if binding is not None and binding[0] is core.input_weights['obs.signal']
                   and binding[1] == 0)
    core.search_cursor = _position_for(core, ('learning_program', address), 0)
    candidate = core.rewrite_candidate(core.next_rewrite(None))
    candidate = SeedCore.from_state_dict(candidate.state_dict())

    candidate.tick({'obs.signal': 0}, forced_actions={'act.motor': 1})
    candidate.learn({'obs.signal': 0})
    context = candidate.capture_context()
    candidate.learn_result(context, {'evaluation': 1})

    # The generated learner reads error.obs.signal, absent from this feedback.
    # Its zero write must not swallow the real evaluation error: delta=1,
    # eta=.04, state=observation=0, action=1, feature norm squared=2.
    assert candidate.input_weights['obs.signal'][0] == 0
    assert candidate.prediction_bias['evaluation'] == pytest.approx(0.02)
    assert candidate.action_effects['evaluation']['act.motor'] == pytest.approx(0.02)


@pytest.mark.parametrize('sign', [-1, 1])
def test_saturated_wrong_prediction_keeps_a_real_feedback_gradient(sign):
    capability = CharacterOrgan().describe()
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0,
                               learning_rate=0.99),
                    prediction_channels=capability.observation_channels,
                    action_channels=capability.action_limits)
    core.add_result_channel('evaluation')
    for container, key in core._parameters():
        container[key] = 0.0
    for action in core.action_channels:
        core.action_effects['evaluation'][action] = sign * 20 / len(core.action_channels)
    observation = {key: 1 for key in core.prediction_channels}
    actions = {key: 1 for key in core.action_channels}
    core.tick(observation, forced_actions=actions)
    context = core.capture_context()
    core.learn(observation, update=False)
    before = core.prediction_bias['evaluation']
    assert core._predict(actions, context)['evaluation'] == sign

    core.learn_result(context, {'evaluation': sign * 0.75})

    # Nine action features, nine observations, and the intercept: norm squared=19.
    expected = core.config.learning_rate * (-sign * 0.25) / 19
    assert core.prediction_bias['evaluation'] - before == pytest.approx(expected)
    assert sign * (core.prediction_bias['evaluation'] - before) < 0
    # The same saved features can now leave the saturated region, without resets.
    for _ in range(127):
        core.learn_result(context, {'evaluation': sign * 0.75})
    prediction = core._predict(actions, context)['evaluation']
    assert 0.75 <= sign * prediction < 0.8


@pytest.mark.parametrize('nodes,actions', [(1, 1), (1, 9), (18, 9)])
@pytest.mark.parametrize('channel', ['sensory', 'feedback'])
@pytest.mark.parametrize('target', [-0.5, 0.5])
def test_normalized_readout_step_has_same_scale_across_graph_sizes(nodes, actions, channel, target):
    observation = {'obs.signal': 1.0}
    action = {f'act.{i}': 1.0 for i in range(actions)}
    core = SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=0, exploration=0,
                               learning_rate=0.99), action_channels=action)
    core.add_result_channel('evaluation')
    for container, key in core._parameters():
        container[key] = 0.0
    for node in core.nodes:
        node.bias = 0.25
    core.tick(observation, forced_actions=action)
    context = core.capture_context()
    if channel == 'sensory':
        core.learn({'obs.signal': target})
        result_channel = 'obs.signal'
    else:
        core.learn(observation, update=False)
        core.learn_result(context, {'evaluation': target})
        result_channel = 'evaluation'
    prediction = core._predict(action, context)[result_channel]
    assert prediction == pytest.approx(math.tanh(0.99 * target))
    assert 0 < prediction / target < 1


def test_birth_learning_objective_is_bound_into_rule_contract():
    contract = _core().rule_call_contract()
    # Multi-channel teaching feedback bumps the rule-call contract fail-closed:
    # certificates issued under v11 must not be reused (MULTICHANNEL_FEEDBACK_DESIGN §4.6).
    assert contract['version'] == 12
    assert contract['birth_gradient'] == {
        'loss': 'log(2*cosh(z))-target*z',
        'delta': 'target-tanh(z)',
        'rate': 'learning_rate/joint_readout_feature_squared_norm',
    }


def test_explicit_learner_can_replace_birth_gradient_and_own_parameter_writes():
    core = _core()
    core.add_result_channel('evaluation')
    for container, key in core._parameters():
        container[key] = 0.0
    address = next(slot for slot, binding in enumerate(core._parameter_bindings())
                   if binding is not None and binding[0] is core.prediction_bias
                   and binding[1] == 'evaluation')
    learner = [['const', 0, '1/2'], ['emit', f'set.{address}', 0],
               ['const', 0, 0], ['emit', 'learn.default', 0], ['halt']]
    candidate = core.rewrite_candidate(core.propose_rewrite([
        {'op': 'learning_program', 'code': learner}]))
    candidate.tick({'obs.signal': 0}, forced_actions={'act.motor': 1})
    candidate.learn({'obs.signal': 0})
    candidate.learn_result(candidate.capture_context(), {'evaluation': 1})

    assert candidate.prediction_bias['evaluation'] == 0.5
    assert candidate.action_effects['evaluation']['act.motor'] == 0


def _spanning_learner_core():
    """machine_fuel=2 so a 4-instruction learner spans two calls; it finishes by
    emitting learn.default=0 (the old program vetoing the default gradient)."""
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0,
                               machine_fuel=2, learning_rate=0.5))
    core.add_result_channel('evaluation')
    learner = [['const', 0, 0], ['const', 1, 0], ['emit', 'learn.default', 0], ['halt']]
    return core.rewrite_candidate(core.propose_rewrite([
        {'op': 'learning_program', 'code': learner}]))


def test_continuing_learner_keeps_new_scoring_birth_gradient():
    """Regression (LEARNER_CONTINUATION 2026-11-10): a learner started on a
    sensation call resumes and finishes on a scoring call, emitting
    learn.default=0. The new scoring feedback must still receive its birth
    gradient (default_learning = continuing or learn.default>0); the old
    program's completion must not cancel the new target's update."""
    core = _spanning_learner_core()
    core.tick({'obs.signal': 0.5}, forced_actions={'act.motor': 1})
    core.learn({'obs.signal': 0.5})
    assert not core.learning_state['halted']
    bias_before = core.prediction_bias['evaluation']
    core.tick({'obs.signal': 0.5}, forced_actions={'act.motor': 1})
    ctx = core.capture_context()
    core.learn({'obs.signal': 0.5}, update=False)
    core.learn_result(ctx, {'evaluation': 1})
    assert core.learning_state['halted']
    assert core.prediction_bias['evaluation'] != bias_before


def test_continuing_learner_keeps_new_sensation_birth_gradient():
    """Reverse direction (scoring -> sensation): a learner started on a scoring
    call resumes and finishes on a sensation call emitting learn.default=0; the
    new sensation target's birth gradient must still apply."""
    core = _spanning_learner_core()
    core.tick({'obs.signal': 0.5}, forced_actions={'act.motor': 1})
    ctx = core.capture_context()
    core.learn({'obs.signal': 0.5}, update=False)
    core.learn_result(ctx, {'evaluation': 1})
    assert not core.learning_state['halted']
    bias_before = core.prediction_bias['obs.signal']
    core.tick({'obs.signal': 0.5}, forced_actions={'act.motor': 1})
    core.learn({'obs.signal': 0.5})
    assert core.learning_state['halted']
    assert core.prediction_bias['obs.signal'] != bias_before


def test_generation_semantics_are_in_existing_rule_contract():
    contract = _core().rule_call_contract()
    assert contract['proposal_generation']['version'] == 6
    assert contract['proposal_generation']['streams'] == ['implicit_outputs', 'explicit_emit']


@pytest.mark.parametrize('operation', [
    {'op': 'disconnect', 'source': 0, 'target': 1},
    {'op': 'connect', 'source': 0, 'target': 0, 'weight': 0.25},
])
def test_suspended_learner_preserves_edge_parameter_addresses(operation):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, machine_fuel=2,
                               exploration=0, learning_rate=0))
    index = next(i for i, (container, key) in enumerate(core._parameters())
                 if container is core.edges[0].__dict__ and key == 'weight')
    # Without the guard, deleting edge 0 makes its old set.i address edge 1.
    unguarded = core.clone()
    unguarded.edges.pop(0)
    assert unguarded._parameters()[index][0] is unguarded.edges[0].__dict__
    assert unguarded.edges[0].source == core.edges[1].source
    learner = [['const', 0, 1], ['const', 1, 0], ['add', 0, 0, 1],
               ['emit', f'set.{index}', 0], ['halt']]
    core = core.rewrite_candidate(core.propose_rewrite([{'op': 'learning_program', 'code': learner}]))
    core.tick({'obs.signal': 0}, forced_actions={'act.motor': 0})
    core.learn({'obs.signal': 0})
    assert not core.learning_state['halted']
    before = core.state_dict()
    with pytest.raises(ValueError, match='finish or migrate'):
        core.rewrite_candidate(core.propose_rewrite([operation]))
    assert core.state_dict() == before
    with pytest.raises(ValueError, match='finish or migrate'):
        core.add_result_channel('result.additional')
    assert core.state_dict() == before
    for _ in range(2):
        core.tick({'obs.signal': 0}, forced_actions={'act.motor': 0})
        core.learn({'obs.signal': 0})
    assert core.learning_state['halted'] and core.edges[0].weight == 1
    candidate = core.rewrite_candidate(core.propose_rewrite([operation]))
    assert candidate.edge_count == core.edge_count + (1 if operation['op'] == 'connect' else -1)


def test_selection_projection_can_mask_base_learning_without_limiting_all_programs():
    core = _core()
    core.last_observations = {'obs.signal': -1}
    core.rules['selection'] = [
        ['input', 0, 'obs.signal'], ['input', 1, 'current.act.motor'],
        ['mul', 1, 1, 1], ['mul', 0, 0, 1], ['emit', 'action.act.motor', 0], ['halt'],
    ]
    # These are actual base-policy outputs fed through the installed rule's
    # contract. Changing the base output cannot change the projected sign.
    for base in (-1, -0.5, 0, 0.5, 1):
        result = core._rule('selection', {'obs.signal': -1, 'current.act.motor': base})
        assert float(number(result['action.act.motor'])) == -(base * base)
    body = [['const', 0, 1], ['emit', 'action.act.motor', 0]]
    core.search_cursor = _cursor_for(core, ('program', 0), 1, body)
    candidate = core.rewrite_candidate(core.next_rewrite(None))
    candidate.tick({'obs.signal': -1})
    assert candidate.last_actions['act.motor'] == 1
    assert candidate.rules['selection'] == core.rules['selection']


def test_character_base_objective_uses_512_declared_actions(monkeypatch):
    capability = CharacterOrgan().describe()
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0),
                    prediction_channels=capability.observation_channels,
                    action_channels=capability.action_limits)
    goal = GoalSpec.feedback()
    core.add_result_channel(goal.result_channel)
    core.last_observations = {key: -1 for key in capability.observation_channels}
    result = goal.result_channel
    core.prediction_bias[result] = 0.0
    core.prediction_weights[result] = [0.0]
    core.observation_effects[result] = {key: 0.0 for key in capability.observation_channels}
    core.conditional_effects[result] = {key: [0.0] for key in capability.action_limits}
    core.action_effects[result] = {key: 2 ** i / 512
                                   for i, key in enumerate(capability.action_limits)}
    candidates = []
    def enumerated(*axes):
        for values in product(*axes):
            candidates.append(values)
            yield values
    monkeypatch.setattr('mind_seed.core.product', enumerated)
    actions = core._choose_actions({}, capability.action_limits, goal, capability.action_values)
    assert len(capability.action_limits) == 9
    assert all(tuple(values) == (-1, 1) for values in capability.action_values.values())
    assert len(candidates) == 512
    logits = [sum(core.action_effects[result][key] * value
                  for key, value in zip(capability.action_limits, values))
              for values in candidates]
    assert len(set(logits)) == 512
    assert all(value == 1 for value in actions.values())
    assert core.last_selection['birth_sampled_channels'] == []


def test_grammar_family_slots_remain_complete(monkeypatch):
    core = _core(2)
    core.ensure_experience()
    core.rules['selection'] = [['halt']]
    # Fixed family positions persist even when another family has no targets.
    monkeypatch.setattr(core, 'propose_rewrite', lambda operations, **kwargs: operations[0])
    operations = [operation for slot in range(1200)
                  if (operation := core._structured_rewrite(slot)) is not None]
    assert {'learning', 'parameter', 'connect', 'add_node', 'delete_node',
            'memory', 'rule', 'experience'} <= {op['op'] for op in operations}
    for field in ('exploration', 'learning_rate', 'state_decay', 'trace_decay'):
        assert {0.0, 1.0} <= {op['value'] for op in operations
                              if op['op'] == 'learning' and op['field'] == field}
    assert {'op': 'rule', 'name': 'selection', 'code': []} in operations


# ── multi-channel teaching feedback (MULTICHANNEL_FEEDBACK_DESIGN §4.5/§5) ──────

def _multichannel_core(channels=("ev.c0", "ev.c1", "ev.c2"), **config):
    options = {"initial_nodes": 1, "initial_edges": 0, "exploration": 0}
    options.update(config)
    core = SeedCore(CoreConfig(**options),
                    prediction_channels=("obs.signal",), action_channels=("act.motor",))
    for channel in channels:
        core.add_result_channel(channel)
    return core


def _weight_snapshot(core):
    """Every weight-bearing parameter, excluding error-free eligibility traces."""
    import copy
    return copy.deepcopy({
        "bias": [node.bias for node in core.nodes],
        "edge_weight": [edge.weight for edge in core.edges],
        "input_weights": core.input_weights, "gate_weights": core.gate_weights,
        "prediction_weights": core.prediction_weights, "prediction_bias": core.prediction_bias,
        "action_effects": core.action_effects, "observation_effects": core.observation_effects,
        "conditional_effects": core.conditional_effects,
    })


def test_feedback_action_selection_aggregates_across_result_channels():
    """§4.5: a feedback objective sums logits over every result channel. The
    single-channel sum equals the lone logit (argmax unchanged); a multi-channel
    goal must follow the aggregate, not one silent bit."""
    core = _multichannel_core(("ev.c0", "ev.c1"))
    limits = {"act.motor": (-1.0, 1.0)}
    values = {"act.motor": (-1.0, 1.0)}
    core.last_observations = {"obs.signal": 0.0}
    for channel in ("ev.c0", "ev.c1"):
        core.prediction_bias[channel] = 0.0
        core.prediction_weights[channel] = [0.0]
        core.observation_effects[channel] = {"obs.signal": 0.0}
        core.conditional_effects[channel] = {"act.motor": [0.0]}
    # c0 alone favours +1; c1 favours -1 harder, so the sum favours -1.
    core.action_effects["ev.c0"] = {"act.motor": 0.5}
    core.action_effects["ev.c1"] = {"act.motor": -1.0}
    multi = GoalSpec.feedback(channels=("ev.c0", "ev.c1"))
    assert multi.result_channels == ("ev.c0", "ev.c1")
    assert core._choose_actions({}, limits, multi, values)["act.motor"] == -1.0
    single = GoalSpec.feedback(channels=("ev.c0",))
    assert single.result_channels == ("ev.c0",)
    assert core._choose_actions({}, limits, single, values)["act.motor"] == 1.0


def test_multichannel_learn_result_keeps_each_discrete_bit_identity():
    """§5.7 (A4): learn_result receives the discrete per-channel targets, so each
    bit moves toward its OWN target. Collapsing to a scalar magnitude would drag
    every channel the same way and fail the negative-bit assertion."""
    core = _multichannel_core(learning_rate=0.5)
    for container, key in core._parameters():
        container[key] = 0.0
    core.tick({"obs.signal": 0.0}, forced_actions={"act.motor": 0.0})
    context = core.capture_context()
    core.learn({"obs.signal": 0.0}, update=False)
    core.learn_result(context, {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0})
    assert core.prediction_bias["ev.c0"] > 0
    assert core.prediction_bias["ev.c1"] < 0
    assert core.prediction_bias["ev.c2"] > 0
    predictions = core._predict({"act.motor": 0.0}, context)
    assert predictions["ev.c0"] > 0 and predictions["ev.c1"] < 0 and predictions["ev.c2"] > 0


def test_multichannel_zero_drift_leaves_every_weight_untouched():
    """§5.5: delta=0 on every channel ⇒ credit=0 ⇒ every weight update is 0.
    Eligibility traces still advance error-free, but no weight may move."""
    core = _multichannel_core(initial_nodes=3, initial_edges=2, learning_rate=0.5)
    core.tick({"obs.signal": 0.4}, forced_actions={"act.motor": 0.7})
    context = core.capture_context()
    core.learn({"obs.signal": 0.4}, update=False)
    predictions = core._predict({"act.motor": 0.7}, context)
    targets = {channel: predictions[channel] for channel in ("ev.c0", "ev.c1", "ev.c2")}
    before = _weight_snapshot(core)
    core.learn_result(context, targets)
    assert _weight_snapshot(core) == before


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('values', [(-1.0, 1.0), (1.0, -1.0)])
def test_multichannel_saturated_replacement_has_order_independent_actions(sign, values):
    core = _multichannel_core(('ev.c0', 'ev.c1'))
    code = [['const', 0, 0], ['emit', 'predict.default', 0], ['emit', 'obs.signal', 0],
            ['const', 0, sign], ['emit', 'ev.c0', 0], ['input', 1, 'action.act.motor'],
            ['sub', 1, 1, 0], ['const', 2, 2], ['div', 1, 1, 2],
            ['emit', 'ev.c1', 1], ['halt']]
    core = core.rewrite_candidate(core.propose_rewrite([
        {'op': 'rule', 'name': 'prediction', 'code': code}]))
    core.tick({'obs.signal': 0.0}, objective=GoalSpec.feedback(channels=('ev.c0', 'ev.c1')),
              action_limits={'act.motor': (-1.0, 1.0)}, action_values={'act.motor': values})
    assert core.last_actions == {'act.motor': 1.0}


def test_single_channel_saturated_replacement_keeps_exact_endpoint_priority():
    core = _multichannel_core(('ev.c0',))
    code = [['const', 0, 0], ['emit', 'predict.default', 0], ['emit', 'obs.signal', 0],
            ['const', 0, 1], ['input', 1, 'action.act.motor'], ['sub', 1, 0, 1],
            ['const', 2, '1/18014398509481984'], ['mul', 1, 1, 2],
            ['sub', 0, 0, 1], ['emit', 'ev.c0', 0], ['halt']]
    core = core.rewrite_candidate(core.propose_rewrite([
        {'op': 'rule', 'name': 'prediction', 'code': code}]))
    core.tick({'obs.signal': 0.0}, objective=GoalSpec.feedback(channels=('ev.c0',)),
              action_limits={'act.motor': (-1.0, 1.0)},
              action_values={'act.motor': (-1.0, 1.0)})
    assert core.last_actions == {'act.motor': 1.0}


@pytest.mark.parametrize('values', [(-1.0, 1.0), (1.0, -1.0)])
def test_multichannel_nonsaturated_replacement_keeps_inverse_tanh_order(values):
    core = _multichannel_core(('ev.c0', 'ev.c1'))
    code = [['const', 0, 0], ['emit', 'predict.default', 0], ['emit', 'obs.signal', 0],
            ['const', 0, '1/4'], ['emit', 'ev.c0', 0], ['input', 1, 'action.act.motor'],
            ['const', 2, 2], ['div', 1, 1, 2], ['emit', 'ev.c1', 1], ['halt']]
    core = core.rewrite_candidate(core.propose_rewrite([
        {'op': 'rule', 'name': 'prediction', 'code': code}]))
    core.tick({'obs.signal': 0.0}, objective=GoalSpec.feedback(channels=('ev.c0', 'ev.c1')),
              action_limits={'act.motor': (-1.0, 1.0)}, action_values={'act.motor': values})
    assert core.last_actions == {'act.motor': 1.0}
