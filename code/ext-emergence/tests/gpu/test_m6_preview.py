"""Observer packing must be exact and must never write back into M6 world state."""
from __future__ import annotations

import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_checkpoint import state_digest
from alife.gpu.m6_config import M6Config
from alife.gpu.m6_engine import M6Engine
from alife.gpu.m6_preview import write_m6_motion_snapshot


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def test_motion_snapshot_is_exact_observer_only_gpu_pack(tmp_path):
    cfg = M6Config(
        seed=9871, grid=12, n_init=3, n_max=8,
        max_contacts=64, max_junctions=16, genome_max_instructions=16,
        signal_channels=2, material_scale=1000, total_material_mass=8.0,
        standing_variation_copy_rounds=0,
    )
    e = M6Engine(cfg, standing_variation=False)
    u, j = e.units, e.junctions

    # Make one visible persistent edge so endpoint PID mapping is tested too.
    alive = j.alive.to_numpy(); a = j.a.to_numpy(); b = j.b.to_numpy()
    strength = j.strength.to_numpy(); flow = j.last_energy_flow.to_numpy()
    alive[0] = 1; a[0] = 0; b[0] = 1; strength[0] = 0.75; flow[0] = -0.125
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b)
    j.strength.from_numpy(strength); j.last_energy_flow.from_numpy(flow)

    before = state_digest(e)
    meta = write_m6_motion_snapshot(e, tmp_path)
    with np.load(tmp_path / meta["state_file"], allow_pickle=False) as data:
        phase = u.phase.to_numpy()
        idx = np.flatnonzero(phase != 0)
        assert np.array_equal(data["pid"], u.pid.to_numpy()[idx])
        assert np.array_equal(data["phase"], phase[idx].astype(np.int8))
        assert np.allclose(data["x"], u.pos_x.to_numpy()[idx])
        assert np.allclose(data["y"], u.pos_y.to_numpy()[idx])
        assert np.allclose(data["body_mass"], u.body_mass_host()[idx].astype(np.float32))
        assert np.allclose(data["body_radius"], u.body_radius_host()[idx].astype(np.float32))
        pids = u.pid.to_numpy()
        assert np.array_equal(data["bond_a_pid"], np.asarray([pids[0]], dtype=np.int64))
        assert np.array_equal(data["bond_b_pid"], np.asarray([pids[1]], dtype=np.int64))
        assert float(data["bond_strength"][0]) == pytest.approx(0.75)
        assert float(data["bond_last_flow"][0]) == pytest.approx(-0.125)

    assert state_digest(e) == before
