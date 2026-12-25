"""GPU-1 化学场 CPU/GPU parity（需要在装有 taichi 的 .venv-gpu 里运行）。"""

import numpy as np
import pytest

ti = pytest.importorskip("taichi")


def test_fields_parity_small():
    from alife.config import Config
    from alife.world import Fields
    from alife.gpu import fields as gpu_fields_mod

    cfg = Config(grid=64, seed=0)
    cpu = Fields(cfg, np.random.default_rng(7))
    rng = np.random.default_rng(8)
    cpu.marker[:] = rng.random((cfg.markers, cfg.grid, cfg.grid))

    gpu = gpu_fields_mod.GPUFields(cfg)
    gpu.load_from_cpu_fields(cpu)
    for _ in range(30):
        delta = cfg.resource_regen * (cpu.target - cpu.resource)
        cpu.resource += delta
        cpu.diffuse_markers(cfg.marker_diffusion, cfg.marker_decay)
        gpu.step()

    for name, (a, b) in {
        "resource": (cpu.resource, gpu.resource_numpy()),
        "marker": (cpu.marker, gpu.marker_numpy()),
    }.items():
        a64 = a.astype(np.float64)
        b64 = b.astype(np.float64)
        rel = np.linalg.norm(a64 - b64) / max(1e-12, np.linalg.norm(a64))
        assert rel < 1e-4, f"{name} parity failed: rel={rel}"
