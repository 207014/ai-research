"""M1 正式 GPU 实验编排：复用 CPU Observer，只替换动力学引擎。"""
from __future__ import annotations

import os
import time
from typing import Iterable

from ..config import Config
from ..experiment import ABLATIONS, _dump, _summarize
from ..observe import Observer
from .engine_gpu import EngineGPU
from .observe_gpu import GPUObservationView


def run_once_gpu(cfg: Config, steps: int | None = None) -> dict:
    steps = int(cfg.steps if steps is None else steps)
    cfg.steps = steps
    gpu = EngineGPU(cfg)
    view = GPUObservationView(gpu)
    obs = Observer(view)
    obs.sample()  # t=0
    t0 = time.perf_counter()
    for _ in range(steps):
        gpu.step()
        if gpu.t % cfg.sample_every == 0 or gpu.t == steps:
            view.sync()
            obs.sample()
    elapsed = time.perf_counter() - t0
    if view.t != gpu.t:
        view.sync()
    summary = obs.finalize()
    summary["steps_per_second"] = float(steps / max(elapsed, 1e-9))
    summary["wall_seconds"] = float(elapsed)
    summary["config"] = cfg.to_dict()
    summary["series"] = obs.samples
    summary["engine"] = "gpu-vulkan-v2"
    return summary


def experiment_gpu(base_overrides: dict, seeds: Iterable[int], out_dir: str, steps: int = 8000) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for seed in seeds:
        cfg = Config(**base_overrides)
        cfg.seed = int(seed)
        s = run_once_gpu(cfg, steps=steps)
        _dump(s, os.path.join(out_dir, f"seed{seed}.json"))
        rows.append(s)
        print(
            f"[GPU seed {seed}] pop={s['final_pop']} peak={s['peak_pop']} "
            f"max_cluster={s['max_cluster']} boundary_med={s['median_boundary_ratio']:.2f} "
            f"in_big={s['mean_in_big_frac']:.3f} div_dense={s['div_dense_fraction']:.2f} "
            f"assort={s['mean_assortment']:.2f}(null {s['null_assortment']:.2f}) "
            f"cand_unique={s['n_candidates_unique']} w_self={s['final_traits'].get('w_self_mean', 0):.3f} "
            f"{s['steps_per_second']:.1f} steps/s"
        )
    summary = _summarize(rows)
    summary["per_seed"] = rows
    summary["config"] = base_overrides
    summary["steps"] = int(steps)
    summary["engine"] = "gpu-vulkan-v2"
    _dump(summary, os.path.join(out_dir, "summary.json"))
    return summary


def ablation_gpu(base_overrides: dict, seeds: Iterable[int], out_dir: str, steps: int = 8000) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for name, over in ABLATIONS.items():
        merged = dict(base_overrides)
        merged.update(over)
        print(f"=== GPU ablation {name} ===")
        sub = experiment_gpu(merged, seeds, os.path.join(out_dir, name), steps=steps)
        result[name] = {
            "overrides": over,
            "summary": {k: v for k, v in sub.items() if k not in ("per_seed", "config")},
            "per_seed": sub["per_seed"],
        }
    _dump(result, os.path.join(out_dir, "summary.json"))
    return result
