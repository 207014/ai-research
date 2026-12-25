"""高频轻量运动帧：只传画面必需粒子数据，不替代完整详情快照。"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("taichi")


def _engine():
    from alife.config import Config
    from alife.gpu.engine_gpu import EngineGPU

    return EngineGPU(
        Config(
            grid=24,
            n_init=4,
            n_max=16,
            seed=773,
            damage_base=0.0,
            noise=0.0,
        )
    )


def test_motion_snapshot_roundtrip_contains_only_lightweight_particle_state(tmp_path):
    from alife.gpu.preview import load_motion, write_motion_snapshot

    eng = _engine()
    eng.step()
    meta = write_motion_snapshot(eng, tmp_path)
    step, arrays = load_motion(tmp_path)

    assert step == eng.t == meta["step"]
    assert set(arrays) == {"x", "y", "vx", "vy", "marker", "pid", "genome_len"}
    assert len(arrays["x"]) == eng.alive_count()
    assert arrays["x"].dtype == np.float32
    assert arrays["pid"].dtype == np.int32
    assert "resource" not in arrays
    assert "genome_words" not in arrays
    assert "program_state" not in arrays


def test_motion_snapshot_advances_without_full_preview(tmp_path):
    from alife.gpu.preview import load_motion, write_motion_snapshot

    eng = _engine()
    write_motion_snapshot(eng, tmp_path)
    first_step, first = load_motion(tmp_path)

    for _ in range(4):
        eng.step()
    write_motion_snapshot(eng, tmp_path)
    second_step, second = load_motion(tmp_path)

    assert second_step == first_step + 4
    assert second_step == eng.t
    assert len(second["pid"]) == eng.alive_count()
    # 运动帧确实是新状态，不是旧文件未覆盖。
    assert not np.array_equal(first["x"], second["x"]) or not np.array_equal(first["y"], second["y"])
