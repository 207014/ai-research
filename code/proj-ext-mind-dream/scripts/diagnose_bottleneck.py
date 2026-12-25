"""Read-only bottleneck diagnosis: structure, dynamics, memory capacity, task ceiling.

Computes, on a clone of a saved subject and on the corpus:
 1. graph structure (n, m, degree stats, self-loops, SCC, density)
 2. dynamics (saturation, effective dimension, Jacobian spectral radius, r_eff>1 carriers)
 3. linear memory capacity MC = sum_k R^2(input bit at t-k)  (reservoir measure)
 4. task ceiling: byte/char n-gram exact at orders 1..16 on zero-contamination test pool
 5. parameter count vs bytes seen; model vs ngram log-loss (bits/byte)
No subject mutation; clones only.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed.core import SeedCore
from seed.organ import CharacterOrgan
from scripts.world_eval import byte_obs, ngram_eval

SPEC = CharacterOrgan().describe()


def _load(state):
    core = SeedCore.from_state_dict(state)
    core.bind_channels(SPEC.observation_channels, tuple(SPEC.action_limits))
    return core

WORLD = ROOT / "work/world_v2"
OLD = ROOT / "work/world/subject.json"


def graph_stats(core):
    n = core.node_count
    m = len(core.edges)
    indeg = [0] * n
    outdeg = [0] * n
    adj = [[] for _ in range(n)]
    radj = [[] for _ in range(n)]
    self_loops = 0
    for e in core.edges:
        indeg[e.target] += 1
        outdeg[e.source] += 1
        adj[e.source].append(e.target)
        radj[e.target].append(e.source)
        if e.source == e.target:
            self_loops += 1
    # SCC via Kosaraju
    seen, order = [False] * n, []

    def dfs(v):
        stack = [(v, 0)]
        seen[v] = True
        while stack:
            u, i = stack.pop()
            if i < len(adj[u]):
                stack.append((u, i + 1))
                w = adj[u][i]
                if not seen[w]:
                    seen[w] = True
                    stack.append((w, 0))
            else:
                order.append(u)

    for v in range(n):
        if not seen[v]:
            dfs(v)
    comp = [-1] * n
    cid = 0
    for v in reversed(order):
        if comp[v] == -1:
            stack = [v]
            comp[v] = cid
            while stack:
                u = stack.pop()
                for w in radj[u]:
                    if comp[w] == -1:
                        comp[w] = cid
                        stack.append(w)
            cid += 1
    sizes = sorted(([comp.count(i) for i in range(cid)]), reverse=True)
    return {"n": n, "m": m, "density": round(m / (n * n - n) if n > 1 else 0, 4),
            "in_deg_mean": round(m / n, 3), "in_deg_max": max(indeg) if n else 0,
            "out_deg_mean": round(m / n, 3), "out_deg_max": max(outdeg) if n else 0,
            "self_loops": self_loops, "scc_count": cid, "scc_sizes_top": sizes[:5]}


def dynamics(core, stream):
    rng = np.random.default_rng(7)
    states = []
    sat = 0
    total = 0
    for b in stream:
        core.tick(byte_obs(b), forced_actions={k: -1.0 for k in core.action_channels},
                  traces=False, adapt=False)
        core.learn(byte_obs(b), update=False)
        x = np.array([node.state for node in core.nodes])
        states.append(x)
        sat += int((np.abs(x) > 0.95).sum())
        total += len(x)
    X = np.array(states)
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    pr = (s.sum() ** 2) / (s ** 2).sum() if (s ** 2).sum() > 0 else 0.0
    # Jacobian spectral radius at zero state (linearized, gate=0)
    n = core.node_count
    W = np.zeros((n, n))
    for e in core.edges:
        W[e.target, e.source] += e.weight
    J = core.config.state_decay * np.eye(n) + W
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    r_eff = [core._node_r_eff(i) for i in range(n)]
    return {"saturation_frac": round(sat / max(1, total), 4),
            "state_mean_abs": round(float(np.abs(X).mean()), 4),
            "participation_ratio": round(float(pr), 2),
            "spectral_radius_zero_state": round(rho, 4),
            "reff_gt1_count": sum(1 for r in r_eff if r > 1.0),
            "reff_max": round(max(r_eff), 3)}


def memory_capacity(states, inputs, max_k=30, ridge=1e-2):
    X = np.array(states)
    Xc = X - X.mean(axis=0)
    U = np.array(inputs, dtype=float)
    split = int(len(U) * 0.7)
    mc, curve = 0.0, {}
    for k in range(1, max_k + 1):
        y = U[:len(U) - k]
        Xk = Xc[k:]
        cut = max(1, int(len(y) * 0.7))
        Xtr, Xte = Xk[:cut], Xk[cut:]
        ytr, yte = y[:cut], y[cut:]
        A = Xtr.T @ Xtr + ridge * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ ytr)
        pred = Xte @ w
        ss_res = float(((yte - pred) ** 2).sum())
        ss_tot = float(((yte - yte.mean()) ** 2).sum()) or 1.0
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        curve[k] = round(r2, 4)
        mc += r2
    return {"memory_capacity": round(mc, 3), "r2_by_delay": curve}


def ngram_orders(train, held, orders=(1, 2, 4, 8, 16)):
    out = {}
    for o in orders:
        out[f"byte_order{o}"] = ngram_eval(train, held, o, min(2048, len(held) - 1))
    # char level
    t = train.decode("utf-8", "ignore")
    h = held.decode("utf-8", "ignore")
    for o in (1, 2, 4, 8):
        counts = {}
        for i in range(len(t) - o):
            counts.setdefault(t[i:i + o], {})
            counts[t[i:i + o]][t[i + o]] = counts[t[i:i + o]].get(t[i + o], 0) + 1
        common = max(set(t), key=t.count) if t else " "
        ok = tot = 0
        for i in range(min(2000, len(h) - o)):
            table = counts.get(h[i:i + o])
            got = max(table, key=table.get) if table else common
            ok += int(got == h[i + o])
            tot += 1
        out[f"char_order{o}_exact"] = round(ok / max(1, tot), 4)
    return out


def model_vs_ngram(state, train, held, n=2048):
    core = _load(state)
    bits_model = 0.0
    bits_ngram = 0.0
    m = min(n, len(held) - 1)
    for i in range(m):
        core.tick(byte_obs(held[i]), forced_actions={k: -1.0 for k in core.action_channels},
                  traces=False, adapt=False)
        pred = core.last_predictions or {}
        core.learn(byte_obs(held[i + 1]), update=False)
        for b in range(8):
            want = 1.0 if held[i + 1] & (1 << b) else -1.0
            p = (pred.get(f"read.bit.{b}", 0.0) + 1.0) / 2.0
            p = min(max(p, 1e-6), 1 - 1e-6)
            bits_model += -math.log2(p if want > 0 else 1 - p)
    counts = {}
    for i in range(len(train) - 2):
        ctx = train[i:i + 2]
        counts.setdefault(ctx, {})
        nxt = train[i + 2]
        counts[ctx][nxt] = counts[ctx].get(nxt, 0) + 1
    for i in range(m):
        ctx = held[max(0, i - 1):i + 1]
        table = counts.get(bytes(ctx), {})
        total = sum(table.values()) + 256
        for b in range(8):
            want_one = (held[i + 1] >> b) & 1
            p1 = sum(cnt + 1 for byte, cnt in table.items() if (byte >> b) & 1) / total
            p = p1 if want_one else 1.0 - p1
            bits_ngram += -math.log2(min(max(p, 1e-9), 1 - 1e-9))
    return {"model_bits_per_bit": round(bits_model / (8 * m), 4),
            "ngram2_bits_per_bit": round(bits_ngram / (8 * m), 4), "n": m}


def main():
    state = json.loads(OLD.read_text(encoding="utf-8"))["core"]
    core = _load(state)
    train = (WORLD / "train.txt").read_bytes() if (WORLD / "train.txt").exists() else \
        (ROOT / "work/world/train.txt").read_bytes()
    test_items = [ln.encode() for ln in (WORLD / "test_lang.txt").read_text(encoding="utf-8").split("\n") if ln.strip()]
    held = (b"\n".join(test_items[:200]) + b"\n")[:4096]
    probe_stream = train[90000:90000 + 400]
    clone = _load(state)
    d = dynamics(clone, probe_stream)
    # memory capacity: random byte stream, reconstruct one input bit
    rng = np.random.default_rng(3)
    stream = rng.integers(0, 256, size=600).astype(int).tolist()
    mc_core = _load(state)
    states, inputs = [], []
    for b in stream:
        mc_core.tick(byte_obs(int(b)), forced_actions={k: -1.0 for k in mc_core.action_channels},
                     traces=False, adapt=False)
        mc_core.learn(byte_obs(int(b)), update=False)
        states.append([node.state for node in mc_core.nodes])
        inputs.append(1.0 if int(b) & 1 else -1.0)
    # fresh random seed for reference
    from seed.core import CoreConfig
    from seed.organ import CharacterOrgan
    spec = CharacterOrgan().describe()
    fresh = SeedCore(CoreConfig(seed=42), prediction_channels=spec.observation_channels,
                     action_channels=tuple(spec.action_limits))
    f_states, f_inputs = [], []
    for b in stream:
        fresh.tick(byte_obs(int(b)), forced_actions={k: -1.0 for k in fresh.action_channels},
                   traces=False, adapt=False)
        fresh.learn(byte_obs(int(b)), update=False)
        f_states.append([node.state for node in fresh.nodes])
        f_inputs.append(1.0 if int(b) & 1 else -1.0)
    out = {
        "subject_step": state["step_index"],
        "graph": graph_stats(core),
        "dynamics": d,
        "memory_capacity_subject": memory_capacity(states, inputs),
        "memory_capacity_fresh16": memory_capacity(f_states, f_inputs),
        "task_ceiling": ngram_orders(train[:90000], held),
        "log_loss": model_vs_ngram(state, train[:90000], held),
        "params": {"nodes": core.node_count, "edges": len(core.edges),
                   "approx_weights": len(core._parameter_descriptors())},
        "seen_bytes": 90000,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
