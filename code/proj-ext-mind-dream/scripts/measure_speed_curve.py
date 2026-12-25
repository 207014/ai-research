"""Reproducible multi-scale latency benchmark for the clean seed shell.

Measures full autonomous LiveShell.step_once() latency (tick + organ + full-RTRL
learn + core experience memory + autonomous develop) across n=16/32/64 nodes
and checks early-vs-late window slope. Does not touch any living subject file.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed.core import CoreConfig
from seed.organ import CharacterOrgan
from seed.shell import LiveShell


def measure_scale(nodes: int, edges: int, steps: int = 200) -> dict:
    organ = CharacterOrgan()
    organ.feed((b"hello world 1+1=2 3*4=12\n" * 60))
    shell = LiveShell(
        organ,
        save_path=None,
        save_every=0,
        config=CoreConfig(seed=42, initial_nodes=nodes, initial_edges=edges, learning_rate=0.04),
    )
    shell.load_or_birth()
    shell.step_once()
    shell.step_once()

    half = steps // 2
    t0 = time.perf_counter()
    for _ in range(half):
        shell.step_once()
    t_mid = time.perf_counter()
    for _ in range(steps - half):
        shell.step_once()
    t_end = time.perf_counter()

    early_ms = 1000.0 * (t_mid - t0) / half
    late_ms = 1000.0 * (t_end - t_mid) / (steps - half)
    avg_ms = 1000.0 * (t_end - t0) / steps
    return {
        "initial_nodes": nodes,
        "final_nodes": shell.core.node_count,
        "edges": shell.core.edge_count,
        "steps": steps,
        "avg_ms_per_step": round(avg_ms, 3),
        "early_ms_per_step": round(early_ms, 3),
        "late_ms_per_step": round(late_ms, 3),
        "late_early_ratio": round(late_ms / max(early_ms, 1e-9), 3),
    }


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    scales = [(int(sys.argv[2]), int(sys.argv[3]))] if len(sys.argv) > 3 else [(16, 32), (32, 64), (64, 128)]
    rows = [measure_scale(n, e, steps) for n, e in scales]
    for row in rows:
        print(json.dumps(row, sort_keys=True), flush=True)
    return rows


if __name__ == "__main__":
    main()
