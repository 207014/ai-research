"""Lean continuous training: core neural compute + RTRL learning + growth,
with the per-step freeze/hash/byte-gate/heavy-checkpoint scaffolding stripped.
Judge training by output (prediction error / generation), not by machinery.
Complete seed: learning + growth active (no crippled mode).
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mind_seed import CharacterOrgan, GoalSpec, SeedCore, SeedRuntime


def byte_obs(b):
    obs = {f"read.bit.{i}": (1.0 if (b >> i) & 1 else -1.0) for i in range(8)}
    obs["read.present"] = 1.0
    return obs


def main():
    corpus = Path(sys.argv[1]).read_bytes()
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    root = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("work/lean_subject")
    root.mkdir(exist_ok=True)
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root, budget=1000000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    core = runtime.core
    print(json.dumps({"kind": "setup", "input_channels": sorted(core.input_weights),
                      "pred": list(core.prediction_channels), "act": list(core.action_channels),
                      "nodes": core.node_count}), flush=True)
    t0 = time.time()
    steps = 0
    errs = []
    grow_every = 100
    grows = 0
    for epoch in range(epochs):
        for i in range(len(corpus)):
            b = corpus[i]
            nb = corpus[(i + 1) % len(corpus)]
            preds, props = core.tick(byte_obs(b))
            ctx = core.capture_context()
            err = core.learn_action(byte_obs(nb), ctx, update=True)
            errs.append(err)
            steps += 1
            if steps % grow_every == 0:
                prop = core.next_rewrite(None)
                if prop is not None:
                    try:
                        cand = core.rewrite_candidate(prop)
                        core = cand
                        grows += 1
                    except Exception:
                        pass
            if steps % 500 == 0:
                dt = time.time() - t0
                recent = sum(errs[-500:]) / len(errs[-500:])
                print(json.dumps({"steps": steps, "sec": round(dt, 2),
                                  "steps_per_sec": round(steps / dt, 1),
                                  "recent_err": round(recent, 4),
                                  "nodes": core.node_count, "edges": core.edge_count,
                                  "grows": grows}), flush=True)
    dt = time.time() - t0
    print(json.dumps({"kind": "done", "steps": steps, "sec": round(dt, 2),
                      "steps_per_sec": round(steps / dt, 1),
                      "nodes": core.node_count, "edges": core.edge_count,
                      "grows": grows, "final_err": round(sum(errs[-200:]) / 200, 4)}), flush=True)


if __name__ == "__main__":
    main()