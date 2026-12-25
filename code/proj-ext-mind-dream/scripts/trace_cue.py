"""Paired frozen cue intervention on an isolated checkpoint; no organ feedback is invented."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seed.core import SeedCore, _available_memory_bytes
from seed.persist import load_state
from seed.world import C16WorldOrgan, balanced_trials
from scripts.world_progress import file_identity


def trace(path):
    snapshot = load_state(path)
    core = SeedCore.from_state_dict(snapshot['core'])
    del snapshot
    groups = defaultdict(dict)
    trials = balanced_trials(8, seed=91018, split='diagnostic_after_course', noise_alphabet=range(128, 192))
    resource = _available_memory_bytes()
    for trial in trials:
        fork = core._clone_for_eval()
        fork.growth_state = core.growth_state
        fork._choice_memory_available = resource
        body = C16WorldOrgan(trials=[trial])
        spec = body.describe()
        acts = dict.fromkeys(spec.action_limits, -1.)
        states = []
        while body.phase != 'result':
            query = body.phase == 'query'
            obs = body.observe()
            fork.tick(obs, forced_actions=acts, action_limits=spec.action_limits,
                      action_values=spec.action_values, adapt=False, traces=False)
            states.append(np.array([node.state for node in fork.nodes]))
            if query:
                predict = fork._prediction_evaluator(goal_channels=('world.result',))
                # Report the *prediction* for the second action, not its world outcome.
                margin = predict(acts | {'world.act': 1.})[0]['world.result'] - predict(acts)[0]['world.result']
            fork.learn(body.execute(acts), update=False)
        block = trial.instance_id.rsplit(':', 2)[0]
        groups[block, trial.instruction][trial.cue] = np.stack(states), margin
    distances, rows = [], []
    for (block, instruction), pair in groups.items():
        left, right = pair[-1], pair[1]
        distance = np.abs(right[0] - left[0]).max(axis=1)
        distances.append(distance)
        rows.append({'block': block, 'instruction': instruction, 'state_linf_by_phase': distance.tolist(),
                     'margin_minus':left[1], 'margin_plus':right[1]})
    return {'scope':'frozen diagnostic; same nuisance, time, text and fixed actions; only early cue changes; predicted margins not counterfactual outcomes',
            'step':core.step_index, 'checkpoint':file_identity(path), 'pairs':len(rows),
            'phases':['cue','noise1','noise2','query'],
            'median_state_linf': np.median(distances,axis=0).tolist(),
            'query_sign_flips':sum(np.sign(r['margin_minus']) != np.sign(r['margin_plus']) for r in rows).item(),
            'margins_range':[min(r[k] for r in rows for k in ('margin_minus','margin_plus')),
                             max(r[k] for r in rows for k in ('margin_minus','margin_plus'))], 'rows':rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    report = trace(a.checkpoint)
    with a.output.open('x', encoding='utf8') as out:
        json.dump(report, out, indent=2)
    print({k:v for k,v in report.items() if k not in ('rows','checkpoint')})
