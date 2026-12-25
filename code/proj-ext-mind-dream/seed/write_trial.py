"""Isolated consequences of edits that change how future experience is written."""

import copy

from seed.choice_evidence import _choice_contract, sampling_support


def edits_writes(undo):
    return any(u['kind'] == 'experience' or (u['kind'] == 'rule' and u['name'] == 'memory')
               for u in undo)


def begin(core, entry):
    undo = entry['undo']
    if not edits_writes(undo):
        return
    # Current cell/port execution cannot read the global experience model.
    # A mixed edit can still alter the real prediction or choice directly.
    if all(edits_writes([u]) for u in undo):
        entry['write_evidence'] = 'no_current_prediction_reader'
        return
    # The candidate is already installed, but neither arm has experienced a
    # post-birth write yet. Changes to these two shadows never affect the life.
    arms = core._counterfactual_clones(undo, copy_memory=True)
    for arm in arms:
        for key in ('_edge_elig', '_bias_elig', '_input_elig', '_gate_elig'):
            setattr(arm, key, copy.deepcopy(getattr(core, key)))
    core.__dict__.setdefault('_write_trials', {})[tuple(entry['draw']['draw_id'])] = arms
    entry['write_evidence'] = 'observing'
    entry['observed_transitions'] = 0


def observe(core, context, following):
    active = getattr(core, '_write_trials', None)
    if not active:
        return
    for entry in core.growth_state.get('probation', ()):
        if entry.get('write_evidence') != 'observing':
            continue
        key = tuple(entry['draw']['draw_id'])
        arms = active.get(key)
        if arms is None:
            continue
        try:
            available = core.growth_inputs()['resource.memory_available']
            for arm in arms:
                if (arm.step_index + 1 != context['step'] or
                        arm.prediction_channels != core.prediction_channels or arm.action_channels != core.action_channels):
                    raise ValueError('changed handoff')
                arm._choice_memory_available = available
                for field in ('attempts', 'accepted', 'last_delta', 'categories', 'recent'):
                    if field in core.growth_state:
                        arm.growth_state[field] = copy.deepcopy(core.growth_state[field])
                arm.tick(context['observations'], forced_actions=context['actions'], traces=True, adapt=False)
                arm.learn(following)
            entry['observed_transitions'] += 1
        except (ValueError, KeyError, IndexError, TypeError, OverflowError):
            del active[key]
            entry['write_evidence'] = 'incomparable_transition'


def finish(core, entry):
    key = tuple(entry['draw']['draw_id'])
    arms = getattr(core, '_write_trials', {}).pop(key, None)
    status = entry.get('write_evidence', 'missing_birth_anchor')
    if status != 'observing':
        return None, status
    if arms is None:
        return None, 'missing_birth_anchor'
    if entry.get('observed_transitions', 0) != core.step_index - entry['birth_step'] or not entry['observed_transitions']:
        return None, 'incomplete_future_observations'
    selection = core.growth_state.get('val_buffer')
    if not selection or not any(s['targets'] for e in selection for s in (e.get('sequence') or [e])):
        return None, 'no_separate_selection'
    try:
        return core._compare_arms(*arms, selection, learn=False), None
    except (ValueError, KeyError, IndexError, TypeError, OverflowError):
        return None, 'incomparable_selection'


def before_choice(core, axis, obs, limits, values, goals, sampled, row, result=None):
    active = getattr(core, '_write_trials', None)
    support = sampling_support(axis, values)
    contract = _choice_contract(axis, result, goals)
    if not active or not sampled or contract is None or len(support) < 2:
        return row
    for key, arms in active.items():
        if any(arm.step_index != core.step_index or arm.prediction_channels != core.prediction_channels or
               arm.action_channels != core.action_channels for arm in arms):
            continue
        try:
            choices = [arm._choice_snapshot()._choice_free_action(obs, limits, values, goals)[axis]
                       for arm in arms]
        except (ValueError, KeyError, IndexError, TypeError, OverflowError):
            continue
        if not all(a in support for a in choices):
            continue
        if row is None:
            result_channel = contract[1]
            goals_record = dict(contract[2])
            row = {'step': core.step_index, 'axis': axis, 'support': list(support),
                   'result_channel': result_channel,
                   'goal': [result_channel, goals_record[result_channel]],
                   'goals': goals_record, 'propensity_denominator': len(support),
                   'propensity': 1 / len(support),
                   'sequence': [(dict(obs),)], 'pairs': []}
        row['pairs'].append([list(key), *choices])
        row.setdefault('from_birth_write_trials', []).append(list(key))
    return row
