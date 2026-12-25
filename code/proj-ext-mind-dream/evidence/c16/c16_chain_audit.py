"""Inspect C16 history; no training, exam execution, or snapshot writes."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import ijson
import numpy as np


def probe(x, y, groups, limit, ridge):
    # Use the existing project's centered raw-state ridge; leave all four cells out together.
    signed = np.zeros(len(y))
    per_group = {}
    bounds = []
    for g in sorted(set(groups)):
        test = groups == g
        center, bias = x[~test].mean(0), y[~test].mean()
        z = x[~test] - center
        w = np.linalg.solve(z.T @ z + ridge * np.eye(x.shape[1]), z.T @ (y[~test] - bias))
        signed[test] = y[test] * ((x[test] - center) @ w + bias)
        per_group[g] = int(np.sum(signed[test] > 0))
        assert test.sum() == 4 and y[test].sum() == 0
        # For any native weights, min_j y_j*(a+w*x_j) <= mean_j thereof <= L*||mean(y*x)||_1.
        bounds.append(float(limit * np.linalg.norm(y[test] @ x[test] / 4, ord=1)))
    return {'out_of_block_correct': sum(per_group.values()), 'per_block_correct': per_group,
            'out_of_block_ties': int(sum(signed == 0)), 'universal_upper_bound_on_worst_margin': min(bounds)}


def scores(report, ridge):
    rows = report['cases']
    x = np.array([r['state'] for r in rows]); groups = np.array([r['block'] for r in rows])
    c = np.array([r['cue'] for r in rows]); i = np.array([r['instruction'] for r in rows])
    diff = np.array([r['logit_diff'] for r in rows]); levels = np.unique(diff)
    # At ties the native full-grid choice is the earlier (-1) actuator value.
    thresholds = np.r_[-np.inf, levels]
    report['best_correct_only_adjusting_constant'] = max(
        int(np.sum(np.where(diff > t, 1, -1) == c*i)) for t in thresholds)
    report['native_mean_interaction'] = float(np.mean(diff * c * i))
    report['native_common_to_interaction'] = float(diff.mean() / report['native_mean_interaction'])
    report['offline_probe_ridge'] = ridge
    report['offline_probe'] = {name: probe(x, y, groups, report['config']['weight_limit'], ridge)
                               for name, y in [('cue', c), ('instruction', i), ('required_action', c*i)]}
    return report


def run(root):
    sys.path.insert(0, str(root))
    from seed.core import SeedCore
    from seed.persist import load_state
    from seed.world import C16WorldOrgan, balanced_trials

    evidence = root / 'evidence/c16'
    pilot = json.loads((evidence / 'lifetime_pilot.json').read_text(encoding='utf8'))
    previous = json.loads((evidence / 'cue_trace.json').read_text(encoding='utf8'))
    anchor = {(r['block'], r['instruction'], c): r[k] for r in previous['rows']
              for c, k in [(-1, 'margin_minus'), (1, 'margin_plus')]}
    endpoint = root / 'work/c16'
    frozen = endpoint / 'frozen_130640.json'
    def first_core_field(key):
        with frozen.open('rb') as f:
            return next(ijson.items(f, 'core.' + key, use_float=True))
    ch, act = 'world.result', 'world.act'
    frozen_a = first_core_field('action_effects')[ch][act]
    frozen_w = first_core_field('conditional_effects')[ch][act]
    snapshot = load_state(endpoint / 'subject_130640.json')
    core = SeedCore.from_state_dict(snapshot['core'])
    del snapshot
    a = core.action_effects[ch][act]
    w = np.array(core.conditional_effects[ch][act])
    trials = balanced_trials(8, seed=91018, split='diagnostic_after_course', noise_alphabet=range(128,192))
    records = []
    for t in trials:
        f = core._clone_for_eval()
        f.growth_state = core.growth_state
        f._choice_memory_available = pilot['endpoints']['start']['resource_memory_available']
        body = C16WorldOrgan(trials=[t])
        spec = body.describe()
        acts = dict.fromkeys(spec.action_limits, -1.)
        while body.phase != 'result':
            query = body.phase == 'query'
            f.tick(body.observe(), forced_actions=acts, action_limits=spec.action_limits,
                   action_values=spec.action_values, adapt=False, traces=False)
            if query:
                state = np.array([n.state for n in f.nodes])
                predict = f._prediction_evaluator(goal_channels=(ch,))
                p0, z0 = predict(acts)
                p1, z1 = predict(acts | {act: 1.})
                block = t.instance_id.rsplit(':', 2)[0]
                dp = p1[ch] - p0[ch]
                records.append({'block': block, 'cue': t.cue, 'instruction': t.instruction,
                                'state': state.tolist(), 'state_term': float(state @ w),
                                'logit_diff': z1[ch] - z0[ch], 'pred_diff': dp,
                                'anchor_delta': dp - anchor[block, t.instruction, t.cue]})
            f.learn(body.execute(acts), update=False)

    x = np.array([r['state'] for r in records]); c = np.array([r['cue'] for r in records]); i = np.array([r['instruction'] for r in records]); groups = np.array([r['block'] for r in records])
    diff = np.array([r['logit_diff'] for r in records])
    common = float(diff.mean())
    by_block = {}
    for g in sorted(set(groups)):
        sel = groups == g
        by_block[g] = {name: float(np.mean(arr[sel] * diff[sel])) for name, arr in
                       [('mean', np.ones(len(x))), ('cue', c), ('instruction', i), ('cue_instruction', c*i)]}
    anchor_error = max(abs(r['anchor_delta']) for r in records)
    equation_error = float(np.max(abs(diff - 2 * (a + x @ w))))
    if max(anchor_error, equation_error) > 1e-10:
        raise ValueError(f'unmatched historical trace or action-dependent prediction rule: {anchor_error}, {equation_error}')
    train = Counter()
    for row in pilot['training_outcomes']:
        _, cue, instruction = row['instance_id'].rsplit(':', 2)
        train[f'{cue},{instruction},{row["action"]}'] += 1
    return {'scope':'history only; fixed-action diagnostic not an exam or autonomous skill',
            'reference_step': core.step_index, 'config': {'learning_rate': core.config.learning_rate, 'weight_limit': core.config.weight_limit},
            'prediction_rule': core.rules.get('prediction'), 'learning_program': core.learning_program,
            'frozen': {'global_action_weight': frozen_a, 'conditional_norm_l2': float(np.linalg.norm(frozen_w))},
            'learned': {'global_action_weight': a, 'conditional_norm_l2': float(np.linalg.norm(w)),
                        'state_contribution_range': [float((x @ w).min()), float((x @ w).max())]},
            'train_counts_cue_instruction_action': dict(sorted(train.items())),
            'anchor_max_abs_error': anchor_error, 'equation_max_abs_error': equation_error,
            'logit_diff_mean': common, 'four_cell_signed_components': by_block,
            'cases': records}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--from-cases', type=Path, help='rescore archived frozen states; no simulator call')
    args = p.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from scripts.lifetime_measures import RIDGE
    report = json.loads(args.from_cases.read_text(encoding='utf8')) if args.from_cases else run(args.root.resolve())
    report.pop('offline_bounded_linear_planes', None)  # retired preliminary solver
    report = scores(report, RIDGE)
    with args.out.open('x', encoding='utf8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','learning_program')}, ensure_ascii=True))
