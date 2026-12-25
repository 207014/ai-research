"""GPU-5：死亡置位的最小验证（需在 .venv-gpu 运行）。"""

import numpy as np
import pytest

ti = pytest.importorskip("taichi")


def test_apply_death_marks_starved_and_hurt():
    from alife.config import Config
    from alife.particles import Particles
    from alife.gpu.particles import GPUParticles

    cfg = Config(grid=32, n_init=8, n_max=64, seed=0)
    cpu = Particles(cfg, np.random.default_rng(0))
    gpu = GPUParticles(cfg)
    gpu.load_from_cpu(cpu)
    gpu.starved.fill(0)
    gpu.hurt.fill(0)
    gpu.starved[3] = 1
    gpu.hurt[5] = 1
    gpu.apply_death()

    alive = gpu.alive.to_numpy()
    assert alive[3] == 0
    assert alive[5] == 0
    keep = np.ones(cfg.n_max, dtype=bool)
    keep[[3, 5]] = False
    assert np.array_equal(alive[keep], cpu.alive.astype(np.int32)[keep])
