"""GPU-2：粒子读取局部场的 CPU/GPU 一致性（需在 .venv-gpu 运行）。"""

import numpy as np
import pytest

ti = pytest.importorskip("taichi")


def test_particles_read_fields_parity():
    from alife.config import Config
    from alife.engine import Engine
    from alife.gpu.fields import GPUFields
    from alife.gpu.particles import GPUParticles

    cfg = Config(grid=64, seed=0, n_max=6000, n_init=1200)
    eng = Engine(cfg)
    for _ in range(30):
        eng.step()

    gpu_fields = GPUFields(cfg)
    gpu_fields.load_from_cpu_fields(eng.fields)
    gpu_parts = GPUParticles(cfg)
    gpu_parts.load_from_cpu(eng.parts)
    gpu_parts.read_fields(gpu_fields)
    loc = gpu_parts.local_numpy()

    alive = eng.parts.alive.astype(bool)
    idx = np.flatnonzero(alive)
    ix32 = np.clip(eng.parts.x.astype(np.float32).astype(np.int64), 0, cfg.grid - 1)
    iy32 = np.clip(eng.parts.y.astype(np.float32).astype(np.int64), 0, cfg.grid - 1)
    assert int((loc["alive"][idx] != 1).sum()) == 0
    assert int((loc["ix"][idx] != ix32[idx]).sum()) == 0
    assert int((loc["iy"][idx] != iy32[idx]).sum()) == 0

    cpu_res = eng.fields.resource[iy32[idx], ix32[idx]]
    cpu_dmg = eng.fields.damage[iy32[idx], ix32[idx]]
    cpu_mk = eng.fields.marker[:, iy32[idx], ix32[idx]].T
    assert np.abs(loc["resource"][idx] - cpu_res).max() < 1e-6
    assert np.abs(loc["damage"][idx] - cpu_dmg).max() < 1e-6
    assert np.abs(loc["marker"][idx] - cpu_mk).max() < 1e-6


def test_read_does_not_modify_fields():
    from alife.config import Config
    from alife.engine import Engine
    from alife.gpu.fields import GPUFields
    from alife.gpu.particles import GPUParticles

    cfg = Config(grid=64, seed=1, n_max=6000, n_init=1200)
    eng = Engine(cfg)
    for _ in range(20):
        eng.step()
    gpu_fields = GPUFields(cfg)
    gpu_fields.load_from_cpu_fields(eng.fields)
    before = (
        gpu_fields.resource_numpy().sum(),
        gpu_fields.marker_numpy().sum(),
        gpu_fields.damage.to_numpy().sum(),
    )
    gpu_parts = GPUParticles(cfg)
    gpu_parts.load_from_cpu(eng.parts)
    gpu_parts.read_fields(gpu_fields)
    after = (
        gpu_fields.resource_numpy().sum(),
        gpu_fields.marker_numpy().sum(),
        gpu_fields.damage.to_numpy().sum(),
    )
    assert before == after
