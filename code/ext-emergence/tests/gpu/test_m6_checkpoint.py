"""M6 exact checkpoint continuation gate."""
from __future__ import annotations

import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m6_checkpoint import load_latest, save_checkpoint, state_digest
from alife.gpu.m6_config import M6Config
from alife.gpu.m6_engine import M6Engine


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def test_checkpoint_restore_and_continuation_are_byte_exact(tmp_path):
    cfg = M6Config(
        seed=9671, grid=10, n_init=4, n_max=16, max_contacts=128, max_junctions=64,
        genome_max_instructions=48, signal_channels=2, material_scale=1000,
        total_material_mass=16.0, init_body_mass=1.0, noise=0.0,
        standing_variation_copy_rounds=1,
    )
    continuous = M6Engine(cfg, standing_variation=True)
    for _ in range(3): continuous.step()
    save_checkpoint(continuous, tmp_path, keep=2)
    at_checkpoint = state_digest(continuous)
    for _ in range(2): continuous.step()
    final_continuous = state_digest(continuous)

    restored = load_latest(tmp_path)
    assert state_digest(restored) == at_checkpoint
    for _ in range(2): restored.step()
    assert state_digest(restored) == final_continuous
    assert restored.material_total_micro_host() == cfg.total_material_micro()
