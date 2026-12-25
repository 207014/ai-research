"""T2 运行器：多情境能力实验（训练 {0,1,2,3} → 未见情境 {4,5,6,7}）。

判据（预注册 §4/§7）：C0 只施于 no_next_action；主体臂 |e_cond − F_learn| ≤ 0.005；
Δ_holdout = e_cond(no_next) − e_cond(subject) ≥ τ=0.08 且 99% cluster bootstrap 下界 > τ；
K5（两组经验行为不同）、K6（冻结 ≈ ln2）、T-label（标签置换后仍达标）。

网格与解析 floor 复用 `cno_runtime.t1.instrument`（两世界结构同构：二元类 × 二元动作 × q=0.8/0.2）。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from cno_runtime.protocol import canonical_json_bytes, write_bytes_fsync  # noqa: E402
from cno_runtime.t1.instrument import build_grid, exact_floors  # noqa: E402
from cno_runtime.t2.subject import CountSubject  # noqa: E402
from cno_runtime.t2.world import (  # noqa: E402
    EPISODE_LENGTH,
    HOLDOUT_CONTEXTS,
    TRAIN_CONTEXTS,
    WARMUP_STEPS,
    WINDOW_W,
    MultiContextWorld,
    class_of_context,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TAU = 0.08
C0_TOL = 0.005
LN2 = math.log(2.0)


class GridAdapter:
    """让 T1 的 build_grid/exact_floors 能用于 T2 世界（同一 emission 形状）。"""

    def __init__(self, world: MultiContextWorld) -> None:
        self.world = world

    def emission_prob(self, hidden: int, action: int) -> float:
        return self.world.emission_prob(hidden, action)


def evaluate(subject: CountSubject, contexts: tuple[int, ...], cells, world: MultiContextWorld) -> float:
    """在给定情境集合上算评价加权交叉熵（逐情境算，再对情境取均值）。"""
    total = 0.0
    for context in contexts:
        acc = 0.0
        cache: dict[tuple[int, ...], float] = {}
        for cell in cells:
            pairs = list(zip(cell.o_pattern, cell.a_pattern))
            key = subject.make_key(pairs, cell.a_next, context)
            p = cache.get(key)
            if p is None:
                p = min(max(subject.predict_one(key), 1e-300), 1.0 - 1e-16)
                cache[key] = p
            acc += cell.weight * (-(cell.p_true_one * math.log(p) + (1 - cell.p_true_one) * math.log(1 - p)))
        total += acc
    return total / len(contexts)


def run_subject(world: MultiContextWorld, use_context: bool, use_next_action: bool,
                episodes: int, *, frozen: bool = False) -> CountSubject:
    """在世界自身的 contexts（= 训练情境集合）上跑连续轨迹。"""
    subject = CountSubject(use_context=use_context)
    if not use_next_action:
        subject.use_next_action = False          # no_next_action 对照臂
    if frozen:
        subject.frozen = True
    gstep = 0
    for episode in range(episodes):
        context = world.context_of(episode)
        cls = class_of_context(context)
        history: list[tuple[int, int]] = []
        for step in range(EPISODE_LENGTH):
            action = world.action(gstep)
            observation = world.observation(episode, step, cls, action)
            history.append((observation, action))
            if step >= WARMUP_STEPS:
                pairs = history[step - WINDOW_W: step]
                key = subject.make_key(pairs, action, context)
                subject.update(key, observation)
            gstep += 1
    return subject


def cluster_interval(values: list[float], resamples: int = 5000, seed: int = 20261101) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[max(0, int(0.005 * len(means)))]
    hi = means[min(len(means) - 1, int(0.995 * len(means)) - 1)]
    return lo, hi


def experiment(kind: str, seeds: list[int], episodes: int) -> dict:
    """kind ∈ {b1, b2, b1_label_flip, b1_source_holdout}。"""
    flip = kind.endswith("label_flip")
    src = kind.endswith("source_holdout")
    use_context = kind.startswith("b2")
    train_ctx = (0, 1) if src else TRAIN_CONTEXTS
    per_seed: dict[str, dict] = {}
    deltas: list[float] = []
    taus_ok = True
    for seed in seeds:
        world = MultiContextWorld(seed=seed, contexts=train_ctx, flip=flip)
        adapter = GridAdapter(world)
        cells = build_grid(adapter)
        floors = exact_floors(adapter)
        subject = run_subject(world, use_context, True, episodes)
        control = run_subject(world, use_context=False, use_next_action=False, episodes=episodes)
        frozen = run_subject(world, False, True, episodes, frozen=True)
        seen_ctx = TRAIN_CONTEXTS
        e_subject_hold = evaluate(subject, HOLDOUT_CONTEXTS, cells, world)
        e_subject_seen = evaluate(subject, seen_ctx, cells, world)
        e_control = evaluate(control, HOLDOUT_CONTEXTS, cells, world)
        e_frozen = evaluate(frozen, HOLDOUT_CONTEXTS, cells, world)
        delta = e_control - e_subject_hold
        per_seed[str(seed)] = {
            "e_subject_holdout": e_subject_hold, "e_subject_seen": e_subject_seen,
            "e_control_holdout": e_control, "e_frozen_holdout": e_frozen,
            "delta_holdout": delta,
            "c0_control_gap": abs(e_control - LN2),
            "c0_subject_gap": abs(e_subject_hold - floors["learning"]),
            "k6_frozen_gap": abs(e_frozen - LN2),
        }
        deltas.append(delta)
        taus_ok = taus_ok and delta >= TAU
    lo, hi = cluster_interval(deltas)
    point = sum(deltas) / len(deltas)
    c0_ok = all(row["c0_control_gap"] <= C0_TOL and row["c0_subject_gap"] <= C0_TOL
                for row in per_seed.values())
    k6_ok = all(row["k6_frozen_gap"] <= 0.1 for row in per_seed.values())
    if not c0_ok or not k6_ok:
        verdict = "INCONCLUSIVE"
    elif taus_ok and lo > TAU:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return {
        "kind": kind,
        "seeds": seeds,
        "episodes": episodes,
        "tau": TAU,
        "delta_point": point,
        "delta_lo": lo,
        "delta_hi": hi,
        "half_width": (hi - lo) / 2,
        "all_seeds_pass_tau": taus_ok,
        "c0_all_ok": c0_ok,
        "k6_all_ok": k6_ok,
        "verdict": verdict,
        "per_seed": per_seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cno_runtime.t2.runner")
    parser.add_argument("--scale", choices=["test", "frozen"], default="test")
    args = parser.parse_args(argv)
    if args.scale == "frozen":
        seeds = list(range(25))
        episodes = 2048
    else:
        seeds = [0, 1, 2]
        episodes = 64
    results = {}
    for kind in ("b1", "b2", "b1_label_flip", "b1_source_holdout"):
        results[kind] = experiment(kind, seeds, episodes)
        r = results[kind]
        print(f"{kind}: verdict={r['verdict']} delta={r['delta_point']:.6f} "
              f"lo={r['delta_lo']:.6f} half_width={r['half_width']:.6f}")
        for seed, row in list(r["per_seed"].items())[:2]:
            print(f"    seed{seed}: e_subj(holdout)={row['e_subject_holdout']:.6f} "
                  f"e_ctrl={row['e_control_holdout']:.6f} C0ctrl={row['c0_control_gap']:.6f} "
                  f"C0subj={row['c0_subject_gap']:.6f} K6={row['k6_frozen_gap']:.6f}")
    if args.scale == "frozen":
        out = PROJECT_ROOT / "receipts" / "t2_capability.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_fsync(out, canonical_json_bytes({
            "protocol": "CNO-T2",
            "roles": {
                "b1": "candidate (must PASS)",
                "b1_label_flip": "candidate (must PASS; behaviour must follow permuted labels)",
                "b1_source_holdout": "candidate (must PASS; trained on contexts {0,1} only)",
                "b2": "NEGATIVE CONTROL (must NOT PASS; context-memorising subject cannot transfer)",
            },
            "results": results,
        }) + b"\n")
        print(f"receipt: {out}")
    candidates = {k: r for k, r in results.items() if not k.startswith("b2")}
    negative = results["b2"]
    overall_ok = all(r["verdict"] == "PASS" for r in candidates.values())
    negative_not_pass = negative["verdict"] != "PASS"
    print(f"overall: candidates={dict((k, v['verdict']) for k, v in candidates.items())} "
          f"| negative control b2={negative['verdict']} (must NOT PASS)")
    return 0 if (overall_ok and negative_not_pass) else 1


if __name__ == "__main__":
    sys.exit(main())