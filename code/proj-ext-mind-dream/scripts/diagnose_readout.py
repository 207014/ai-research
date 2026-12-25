"""Readout-capacity discriminator (diagnostic only, clones).

On the SAME recorded state trajectory, compare ridge decoders for next-byte:
  L0: states only                      (what the seed's readout can see now)
  L1: states + current byte bits       (seed also has observation_effects)
  L2: L1 + previous byte bits          (diagnostic: explicit one-step memory)
  Q2: L2 + pairwise products           (diagnostic: conjunction capacity)
Whole-byte exact on a held split. Separates "missing memory" from "missing
conjunction" from "readout insufficient".
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed.core import SeedCore
from seed.organ import CharacterOrgan
from scripts.world_eval import byte_obs

SPEC = CharacterOrgan().describe()


def load(state):
    core = SeedCore.from_state_dict(state)
    core.bind_channels(SPEC.observation_channels, tuple(SPEC.action_limits))
    return core


def bits(byte):
    return [1.0 if byte & (1 << i) else -1.0 for i in range(8)]


def collect(core, data):
    X = []
    for i in range(len(data) - 1):
        core.tick(byte_obs(data[i]), forced_actions={k: -1.0 for k in core.action_channels},
                  traces=False, adapt=False)
        core.learn(byte_obs(data[i]), update=False)
        X.append([n.state for n in core.nodes])
    return np.array(X)


def quad(X):
    n = X.shape[1]
    cols = [X]
    for i in range(n):
        for j in range(i, n):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


def fit_eval(F, Y, cut, ridge=1e-1):
    A = F[:cut].T @ F[:cut] + ridge * np.eye(F.shape[1])
    W = np.linalg.solve(A, F[:cut].T @ Y[:cut])
    pred = F[cut:] @ W
    want = Y[cut:]
    bit_acc = float((np.sign(pred) == np.sign(want)).mean())
    got = (pred > 0).astype(int)
    tgt = (want > 0).astype(int)
    byte_ok = int(np.all(got == tgt, axis=1).sum())
    return round(bit_acc, 4), round(byte_ok / len(want), 4)


def main():
    state = json.loads((ROOT / "work/world/subject.json").read_text(encoding="utf-8"))["core"]
    core = load(state)
    train = (ROOT / "work/world/train.txt").read_bytes()[90000:90000 + 12000]
    test = (ROOT / "work/world_v2/test_lang.txt").read_text(encoding="utf-8").encode()[:4096]
    Xtr = collect(core, train)
    Xte = collect(core, test)
    Ytr = np.array([bits(b) for b in train[1:]])
    Yte = np.array([bits(b) for b in test[1:]])
    cur_tr = np.array([bits(b) for b in train[:-1]])
    cur_te = np.array([bits(b) for b in test[:-1]])
    prev_tr = np.array([bits(train[max(0, i - 1)]) for i in range(len(train) - 1)])
    prev_te = np.array([bits(test[max(0, i - 1)]) for i in range(len(test) - 1)])
    Feats = {
        "L0_states": (Xtr, Xte),
        "L1_states+cur": (np.hstack([Xtr, cur_tr]), np.hstack([Xte, cur_te])),
        "L2_+prev": (np.hstack([Xtr, cur_tr, prev_tr]), np.hstack([Xte, cur_te, prev_te])),
    }
    base_tr, base_te = Feats["L2_+prev"]
    Feats["Q2_+pairwise"] = (quad(base_tr), quad(base_te))
    out = {"train_rows": len(Ytr), "test_rows": len(Yte),
           "params": {"states": Xtr.shape[1], "quad": None}}
    for name, (ftr, fte) in Feats.items():
        F = np.vstack([ftr, fte])
        Y = np.vstack([Ytr, Yte])
        bit_acc, exact = fit_eval(F, Y, len(Ytr))
        out[name] = {"bit_acc": bit_acc, "byte_exact": exact,
                     "features": int(F.shape[1])}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
