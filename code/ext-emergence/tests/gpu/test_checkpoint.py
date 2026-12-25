"""M2 checkpoint：连续运行与保存/恢复后必须逐字节相同。"""
import numpy as np
import pytest

pytest.importorskip("taichi")


def test_checkpoint_resume_bitwise(tmp_path):
    from alife.config import Config
    from alife.gpu.checkpoint import load_latest, save_checkpoint, state_digest
    from alife.gpu.engine_gpu import EngineGPU

    cfg = Config(grid=32, n_init=80, n_max=256, seed=17)

    continuous = EngineGPU(cfg)
    for _ in range(80):
        continuous.step()

    split = EngineGPU(cfg)
    for _ in range(31):
        split.step()
    save_checkpoint(split, tmp_path / "ckpt")
    resumed = load_latest(tmp_path / "ckpt")
    assert resumed.t == 31
    for _ in range(49):
        resumed.step()

    assert resumed.t == continuous.t == 80
    assert state_digest(resumed) == state_digest(continuous)
    assert np.array_equal(resumed.parts.alive.to_numpy(), continuous.parts.alive.to_numpy())
    assert np.array_equal(resumed.parts.energy.to_numpy(), continuous.parts.energy.to_numpy())


def test_checkpoint_rejects_corruption(tmp_path):
    from alife.config import Config
    from alife.gpu.checkpoint import load_latest, save_checkpoint
    from alife.gpu.engine_gpu import EngineGPU

    eng = EngineGPU(Config(grid=24, n_init=30, n_max=96, seed=2))
    for _ in range(5):
        eng.step()
    latest = save_checkpoint(eng, tmp_path / "ckpt")
    state = tmp_path / "ckpt" / latest["state_file"]
    with open(state, "ab") as fh:
        fh.write(b"corrupt")
    with pytest.raises(IOError):
        load_latest(tmp_path / "ckpt")

