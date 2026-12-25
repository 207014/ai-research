"""Compare the native head and an offline linear probe on identical frozen states.

This is a representation diagnostic, not training or an independent capability test.
The source file is opened read-only and the fitted head is never installed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seed.core import SeedCore
from seed.persist import load_state
from scripts.world_eval import byte_obs, predicted_byte


def main(snapshot, pool, fit_items=120, eval_items=80):
    checkpoint = load_state(snapshot)
    step = checkpoint['step']
    state = checkpoint['core']
    del checkpoint
    core = SeedCore.from_state_dict(state)
    del state
    actions = dict.fromkeys(core.action_channels, -1.)
    raw = pool.read_bytes()
    items = sorted({line.strip() for line in raw.splitlines() if len(line.strip()) >= 25})
    picks = random.Random(20261118).sample(items, fit_items + eval_items)
    def rows(item):
        c = core._clone_for_eval()
        X, Y, actual = [], [], []
        for pos, (now, nxt) in enumerate(zip(item[:63], item[1:64])):
            p, _ = c.tick(byte_obs(now), forced_actions=actions, traces=False, adapt=False)
            c.learn(byte_obs(nxt), update=False)
            if pos >= 23:
                X.append([1., *[n.state for n in c.nodes],
                          *[1. if now & (1 << j) else -1. for j in range(8)]])
                Y.append([1. if nxt & (1 << j) else -1. for j in range(8)])
                actual.append(predicted_byte(p) == nxt)
        return np.asarray(X), np.asarray(Y), actual
    fit = [rows(x) for x in picks[:fit_items]]
    X = np.concatenate([x[0] for x in fit]); Y = np.concatenate([x[1] for x in fit])
    reg = .1 * np.eye(X.shape[1]); reg[0, 0] = 0.
    w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    counts = []
    for item in picks[fit_items:]:
        x, y, actual = rows(item)
        probe = np.all((x @ w > 0) == (y > 0), axis=1)
        counts.append((int(sum(actual)), int(probe.sum()), len(actual)))
    native, other, n = map(int, np.sum(counts, axis=0))
    return {'kind':'matched_readout_diagnostic_not_blind', 'subject_step':step,
            'pool':pool.name, 'pool_sha256':hashlib.sha256(raw).hexdigest(),
            'fit_items':fit_items,'fit_rows':len(X),'eval_items':eval_items,'eval_rows':n,
            'features':len(w),'native_correct':native,'ridge_correct':other,
            'native_exact':native/n,'ridge_exact':other/n,
            'native_minus_probe_by_item_counts':counts,
            'scope':'neutral actions, current bytes + states, old selection-exposed pool; no probe installed'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('pool', type=Path)
    a = p.parse_args()
    print(json.dumps(main(a.snapshot, a.pool)))
