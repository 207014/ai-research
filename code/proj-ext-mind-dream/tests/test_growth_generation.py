"""Finite reachability, real call scopes, and non-installing growth proposals."""

import copy
from types import SimpleNamespace

import pytest

from mind_seed import CoreConfig, SeedCore
from mind_seed.core import (_guard_program, _pair, _proposal_literal_program,
                           _unpair, DEFAULT_PROGRAM)
from mind_seed.machine import execute
from mind_seed.schema import canonical_bytes


def core(nodes=2):
    return SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=0, exploration=0))


def short_ordinal(target, role, body, atoms, stream=0):
    word = sum(atoms.index(instruction) * len(atoms) ** i
               for i, instruction in enumerate(body))
    code = 2 * _pair(len(body) - 1, word) + stream
    return 7 * _pair(target, code) + role


def local_ordinal(role, kind, variant=0):
    return 49 * variant + 7 * kind + role


def test_pairing_is_exact_for_large_integer_ranks():
    a, b = 10 ** 110 + 17, 10 ** 90 + 31
    assert _unpair((a + b) * (a + b + 1) // 2 + b) == (a, b)


def test_pairing_reaches_two_instruction_program_without_parameter_sweep():
    for nodes in (1, 9):
        c = core(nodes)
        _, inputs, _, _ = c._program_generation_spec(0)
        atoms = c._program_atoms(inputs)
        body = [['input', 1, 'activation'], ['const', 0, 1]]
        ordinal = short_ordinal(0, 0, body, atoms)
        c.search_cursor = 4 * ordinal + 2
        proposal = c.next_rewrite(None)
        assert proposal.operations == [{'op': 'program', 'node': 0,
                                         'code': body + [['emit', 'state', 0], ['halt']]}]
        assert c.search_cursor == 4 * ordinal + 3


def test_short_body_rejects_unrepresentable_word_and_excess_length():
    c = core()
    atoms = c._program_atoms(['activation'])
    assert c._decode_program_body(_pair(0, len(atoms)), atoms) is None
    assert c._decode_program_body(_pair(4095, 0), atoms, suffix_length=1) is None


def test_structured_families_do_not_lose_node_slot():
    c = core()
    proposals = [c._structured_rewrite(i) for i in range(23)]
    assert proposals[7] is None  # No edges; disconnect keeps its place.
    assert proposals[19] is proposals[20] is None  # No experience model to reshape.
    assert proposals[8].operations[0]['op'] == 'connect'
    assert proposals[9].operations == [{'op': 'add_node'}]
    assert proposals[10].operations[0]['op'] == 'delete_node'
    assert [proposal.operations[0]['field'] for proposal in proposals[1:7]] == [
        'prediction_bias', 'input_weights', 'prediction_weights', 'action_effects',
        'observation_effects', 'conditional_effects']
    assert [proposals[i].operations[0]['name'] for i in range(14, 18)] == [
        'prediction', 'selection', 'proposal', 'memory']
    assert all(proposal.source == 'fixed_grammar' for proposal in proposals if proposal)
    c.search_cursor = 4 * 7
    assert c.next_rewrite(None) is None
    assert c.search_cursor == 4 * 7 + 1
    assert c._structured_rewrite(23 + 9).operations == [{'op': 'add_node'}]


def test_connect_family_excludes_existing_edges():
    c = core()
    c = c.rewrite_candidate(c.propose_rewrite([
        {'op': 'connect', 'source': 0, 'target': 0, 'weight': 0.25}]))
    assert c._structured_rewrite(8).operations[0] == {
        'op': 'connect', 'source': 0, 'target': 1, 'weight': -3.0}


def test_experience_generation_sorts_full_real_input_vocabulary():
    c = core()
    c.experience_observe_data(b'a')
    _, inputs, _, _ = c._program_generation_spec(2)
    assert inputs == sorted(set(inputs))
    assert set(c.growth_inputs()) <= set(inputs)
    assert any(key.startswith('feat.') for key in inputs)
    assert c._structured_rewrite(19) is not None
    assert c._structured_rewrite(20) is not None


def test_birth_parameter_targets_filter_enabled_domains_and_keep_real_slots():
    c = core()
    c.add_result_channel('evaluation')
    c._ensure_parameter_layout()
    c.bind_channels(('sensor2',), ('motor2',))
    paths = c.parameter_layout
    active = c._active_parameter_slots()
    assert active
    assert all(paths[i] is not None for i in active)
    assert not any(paths[i][:2] == ['input_weights', 'obs.signal'] for i in active)
    assert any(path[:2] == ['input_weights', 'obs.signal'] for path in paths if path)
    assert any(paths[i] == ['prediction_bias', 'evaluation'] for i in active)
    for family in range(1, 7):
        operation = c._structured_rewrite(family).operations[0]
        if operation['field'] == 'input_weights':
            assert operation['key'] == 'sensor2'
        else:
            assert operation['key'] in c.output_channels
        if operation['field'] == 'observation_effects':
            assert operation['source'] == 'sensor2'
        if operation['field'] in ('action_effects', 'conditional_effects'):
            assert operation['source'] == 'motor2'


def test_legacy_generation_does_not_materialize_parameter_layout():
    c = core()
    assert c.parameter_layout is None
    before = canonical_bytes(c.state_dict())
    c._structured_rewrite(14)
    c._structured_rewrite(21)
    c._short_program_rewrite(1)
    assert canonical_bytes(c.state_dict()) == before
    assert c.parameter_layout is None


def test_guard_rebases_jump_and_end_targets():
    code = [['const', 0, 0], ['jz', 0, 4], ['const', 1, 19],
            ['jump', 5], ['emit', 'zero', 0]]
    guarded = _guard_program(code, 'scope')
    assert guarded[:2] == [['input', 2, 'scope'], ['jz', 2, 7]]
    assert guarded[3] == ['jz', 0, 6]
    assert guarded[5] == ['jump', 7]
    original = execute(code, {}, fuel=32)
    matching = execute(guarded, {'scope': 1}, fuel=32)
    skipped = execute(guarded, {'scope': 0}, fuel=32)
    assert original.status == matching.status == skipped.status == 'Done'
    assert matching.outputs == original.outputs == {'zero': '0'}
    assert skipped.outputs == {}
    assert code[1] == ['jz', 0, 4]


def test_guard_uses_vm_register_positions_and_dynamic_keys():
    code = [['const', 1, 63], ['input', 2, [3]], ['store', [4], 5],
            ['erase', [6]], ['recall', 7, 8], ['context_size', 9],
            ['tanh', 10, 11], ['add', 12, 13, 14], ['emit', [15], 16]]
    assert _guard_program(code, 'scope')[0] == ['input', 0, 'scope']
    assert _guard_program([['const', reg, 0] for reg in range(64)], 'scope') is None


def test_memory_short_program_has_only_selected_scope_inputs_and_explicit_zero():
    c = core()
    for target, flag, wanted, absent in (
        (0, 'call.policy', 'state.updates', 'mem.0.deviation'),
        (5, 'call.pair', 'pair.left', 'state.updates'),
        (7, 'call.retention', 'mem.0.deviation', 'pair.left'),
    ):
        _, inputs, outputs, selected_flag = c._program_generation_spec(6, target)
        assert selected_flag == flag
        assert wanted in inputs and absent not in inputs
        atoms = c._program_atoms(inputs)
        ordinal = short_ordinal(target, 6, [['const', 0, 0]], atoms)
        code = c._short_program_rewrite(ordinal).operations[0]['code']
        assert execute(code, {flag: 1}, fuel=32).outputs == {outputs[0]: '0'}
        assert execute(code, {flag: 0}, fuel=32).outputs == {}


def test_learning_implicit_scope_and_explicit_cross_target_inputs():
    c = core()
    c.add_result_channel('evaluation')
    _, inputs, _, flag = c._program_generation_spec(1)
    assert flag == 'target.present.obs.signal'
    assert 'error.obs.signal' in inputs and 'error.evaluation' not in inputs
    _, inputs, outputs, flag = c._program_generation_spec(1, explicit=True)
    assert flag is None
    assert {'error.obs.signal', 'error.evaluation', 'target.present.evaluation'} <= set(inputs)
    assert 'learn.default' in outputs


def test_invalid_byte_fallback_mutates_a_current_program():
    c = core()
    original = [['input', 1, 'feat.write.bit.2'], ['emit', 'p.0', 0], ['halt']]
    c.ensure_experience()['program'] = copy.deepcopy(original)
    c.search_cursor = 19  # Invalid byte 0x08, then experience kind=1, variant=0.
    proposal = c.next_rewrite(None)
    assert proposal.source == 'local_program_mutation'
    assert proposal.operations == [{'op': 'experience_program', 'code': [
        ['input', 1, 'feat.write.bit.2'], ['emit', 'p.0', 1], ['halt']]}]
    assert c.memory['experience_model']['program'] == original
    assert c.search_cursor == 20


def test_local_scope_candidate_does_not_install_itself():
    c = core()
    code = [['input', 0, 'mem.0.deviation'], ['emit', 'mem.0.keep', 0], ['halt']]
    c.rules['memory'] = copy.deepcopy(code)
    before = canonical_bytes(c.state_dict())
    proposal = c._local_program_rewrite(local_ordinal(6, 3, 2))
    assert canonical_bytes(c.state_dict()) == before
    candidate = c.rewrite_candidate(proposal)
    assert candidate.rules['memory'] == _guard_program(code, 'call.retention')
    assert c.rules['memory'] == code


def test_local_input_mutation_uses_observed_feature_names():
    c = core()
    c.experience_observe_data(b'abc')
    model = c.memory['experience_model']
    model['program'] = [['input', 1, 'wrong'], ['halt']]
    from mind_seed.experience import observed_program_input_names
    key = next(key for key in observed_program_input_names(model) if key.startswith('feat.'))
    _, inputs, _, _ = c._program_generation_spec(2, explicit=True)
    keys = sorted(inputs)
    proposal = c._local_program_rewrite(local_ordinal(2, 0, _pair(0, keys.index(key))))
    assert proposal.operations[0]['code'][0] == ['input', 1, key]
    assert model['program'][0] == ['input', 1, 'wrong']


def test_local_insert_and_delete_rebase_only_jump_targets():
    c = core()
    c.rules['memory'] = [['jump', 3], ['jz', 0, 3], ['const', 0, 3], ['halt']]
    inserted = c._local_program_rewrite(local_ordinal(6, 4)).operations[0]['code']
    assert inserted[0] == ['jump', 4]
    assert inserted[1] == ['jz', 0, 4]
    assert inserted[2] == ['const', 0, 3]
    assert inserted[-1] == ['halt']
    deleted = c._local_program_rewrite(local_ordinal(6, 5, 2)).operations[0]['code']
    assert deleted == [['jump', 2], ['jz', 0, 2], ['halt']]


@pytest.mark.parametrize('role', range(7))
def test_local_birth_reset_is_a_proposal_for_every_role(role):
    c = core()
    proposal = c._local_program_rewrite(local_ordinal(role, 6))
    assert proposal.source == 'local_program_mutation'
    expected = DEFAULT_PROGRAM if role == 0 else None if role == 2 else []
    assert proposal.operations[0]['code'] == expected


def test_proposal_literal_emits_complete_operation_without_installing():
    c = core()
    operations = [{'op': 'add_node'}]
    code = _proposal_literal_program(operations)
    assert c._rule_fuel('proposal') == 513
    result = execute(code, {}, fuel=c._rule_fuel('proposal'))
    assert result.status == 'Done'
    raw = bytes(int(result.outputs[f'rewrite.{i}']) for i in range(len(result.outputs)))
    assert raw == canonical_bytes(operations)
    assert c.node_count == 2 and not c.rules
    c.rules['proposal'] = code
    generated = c.next_rewrite(None)
    assert generated.source == 'proposal_rule' and generated.operations == operations
    assert c.node_count == 2


def test_proposal_literal_has_exact_256_byte_capacity():
    operations = [{'op': 'memory', 'key': 'scratch', 'value': ''}]
    gap = 256 - len(canonical_bytes(operations))
    operations[0]['value'] = 'a' * gap
    code = _proposal_literal_program(operations)
    assert len(code) == 513
    assert execute(code, {}, fuel=513).status == 'Done'
    operations[0]['value'] += 'a'
    assert _proposal_literal_program(operations) is None


def test_proposal_implicit_stream_compiles_selected_structural_operation():
    c = core()
    # code_rank=18 selects structural ordinal 9 (add_node), independent of addresses.
    proposal = c._short_program_rewrite(7 * _pair(0, 18) + 5)
    code = proposal.operations[0]['code']
    assert code == _proposal_literal_program([{'op': 'add_node'}])
    assert proposal.source == 'short_code_enumeration'
    assert c.node_count == 2 and not c.rules


def test_even_node_proposal_precedes_both_birth_branches():
    c = core()
    operations = [{'op': 'memory', 'key': 'scratch', 'value': 2}]
    c.nodes[0].machine_state = execute(_proposal_literal_program(operations), {}, fuel=513).state
    for cursor in (0, 2):
        c.search_cursor = cursor
        generated = c.next_rewrite(None)
        assert generated.source == 'learned_program'
        assert generated.operations == operations
        assert c.search_cursor == cursor + 1
        assert 'scratch' not in c.memory


def test_context_reading_atoms_are_reachable_in_short_code():
    c = core()
    _, inputs, _, _ = c._program_generation_spec(0)
    atoms = c._program_atoms(inputs)
    body = [['const', 0, 0], ['recall', 1, 0], ['context_size', 0]]
    ordinal = short_ordinal(0, 0, body, atoms)
    code = c._short_program_rewrite(ordinal).operations[0]['code']
    assert code == body + [['emit', 'state', 0], ['halt']]
    result = execute(code, {}, context=b'abc', fuel=32)
    assert result.status == 'Done' and result.outputs == {'state': '3'}
    assert result.state['registers']['1'] == '97'


def test_nonfeedback_contract_keeps_original_sample_enumeration():
    c = core()
    contract = SimpleNamespace(entry='computation', node=1,
                               samples=[{'inputs': {'x': 0}, 'outputs': {'y': 0}}])
    c.search_cursor = 0
    proposal = c.next_rewrite(contract)
    assert proposal.operations == [{'op': 'program', 'node': 1, 'code': [
        ['input', 0, 'x'], ['emit', 'y', 0], ['halt']]}]
    assert c.search_cursor == 1
    assert c.next_rewrite(contract) is None
    assert c.search_cursor == 2
