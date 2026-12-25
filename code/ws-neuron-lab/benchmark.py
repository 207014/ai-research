"""Benchmark the vector-state neuron computer on non-stationary tasks.

Read-only lab benchmark; does not touch Brain3 runtime or checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vector_field import VectorFieldConfig, VectorPredictiveField, evaluate


def train(field: VectorPredictiveField, mapping: dict[int, int], steps: int,
          rng: np.random.Generator, context: np.ndarray | None = None) -> None:
    keys = np.fromiter(mapping.keys(), dtype=np.int64)
    for _ in range(steps):
        k = int(rng.choice(keys))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32)
        x[k] = 1.0
        field.forward(x, context)
        field.learn(mapping[k])


def main() -> int:
    report = {"schema": "neuron-lab-benchmark/1", "tasks": {}}
    seeds = [11, 12, 13]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cfg = VectorFieldConfig(seed=seed)
        keys = list(range(cfg.input_dim))
        task = {}

        static = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
        field = VectorPredictiveField(cfg)
        train(field, static, 1000, rng)
        task["static"] = evaluate(field, static, 300, rng)

        # Four contexts, same keys, conflicting mappings.
        cfg4 = VectorFieldConfig(seed=seed, context_dim=4, n_cells_init=64)
        contexts = [np.eye(4, dtype=np.float32)[i] for i in range(4)]
        maps = [{k: int(rng.integers(0, cfg4.output_dim)) for k in keys}
                for _ in range(4)]
        field4 = VectorPredictiveField(cfg4)
        for _ in range(6000):
            c = int(rng.integers(0, 4))
            k = int(rng.integers(0, cfg4.input_dim))
            x = np.zeros(cfg4.input_dim, dtype=np.float32); x[k] = 1.0
            field4.forward(x, contexts[c])
            field4.learn(maps[c][k])
        task["four_context"] = [
            round(evaluate(field4, maps[c], 300,
                           np.random.default_rng(seed * 100 + c),
                           contexts[c]), 4)
            for c in range(4)
        ]
        task["four_context_active_cells"] = int(field4.active.sum())
        task["four_context_growths"] = int(field4.growth_count)

        # Disjoint retention with replay.
        cfg2 = VectorFieldConfig(seed=seed)
        field2 = VectorPredictiveField(cfg2)
        half = cfg2.input_dim // 2
        left = {k: int(rng.integers(0, cfg2.output_dim)) for k in keys[:half]}
        right = {k: int(rng.integers(0, cfg2.output_dim)) for k in keys[half:]}
        train(field2, left, 400, rng)
        before = evaluate(field2, left, 300, rng)
        train(field2, right, 400, rng)
        task["retention"] = {
            "left_before": round(before, 4),
            "left_after": round(evaluate(field2, left, 300, rng), 4),
            "right_after": round(evaluate(field2, right, 300, rng), 4),
        }
        report["tasks"][str(seed)] = task
    report["summary"] = {
        "static_mean": round(float(np.mean([report["tasks"][str(s)]["static"]
                                            for s in seeds])), 4),
        "four_context_min": round(min(
            min(report["tasks"][str(s)]["four_context"]) for s in seeds), 4),
        "retention_left_after_min": round(min(
            report["tasks"][str(s)]["retention"]["left_after"] for s in seeds), 4),
    }
    out = Path(__file__).with_name("benchmark.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    for seed in seeds:
        print(seed, json.dumps(report["tasks"][str(seed)], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
