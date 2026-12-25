"""M3B：可变长 genome 的最低层局部反应语义。"""
from __future__ import annotations

import math
import numpy as np
import pytest

pytest.importorskip("taichi")


def _cfg(**overrides):
    from alife.config import Config

    base = dict(
        grid=24,
        n_init=1,
        n_max=16,
        seed=1234,
        init_energy=1.0,
        init_theta=5.0,
        init_u=0.004,
        damage_base=0.0,
        maintenance=0.0,
        move_cost=0.0,
        emit_cost=0.0,
        force_scale=0.0,
        noise=0.0,
        marker_diffusion=0.0,
        marker_decay=1.0,
        open_genome_enabled=True,
        genome_program_enabled=True,
        genome_max_words=16,
        genome_init_words=0,
        genome_point_rate=0.0,
        genome_insert_rate=0.0,
        genome_delete_rate=0.0,
        genome_duplicate_rate=0.0,
        genome_copy_cost_per_word=0.0,
        genome_exec_cost_per_word=0.0,
    )
    base.update(overrides)
    return Config(**base)


def _engine(words=(), **overrides):
    from alife.gpu.engine_gpu import EngineGPU

    eng = EngineGPU(_cfg(**overrides))
    arr = eng.parts.genome_words.to_numpy()
    arr[0, :] = 0
    if words:
        arr[0, : len(words)] = np.asarray(words, dtype=np.uint32)
    eng.parts.genome_words.from_numpy(arr)
    lengths = eng.parts.genome_len.to_numpy()
    lengths[0] = len(words)
    eng.parts.genome_len.from_numpy(lengths.astype(np.int32))
    return eng


def test_program_requires_open_genome():
    from alife.config import Config
    from alife.gpu.engine_gpu import EngineGPU

    with pytest.raises(ValueError):
        EngineGPU(Config(grid=24, n_init=1, n_max=16, open_genome_enabled=False, genome_program_enabled=True))


def test_word_codec_roundtrip():
    from alife.gpu.genome_program import encode_word, decode_word

    w = encode_word(1, 24, gain=-2.25, bias=1.125)
    d = decode_word(w)
    assert d == {"src": 1, "dst": 24, "gain": -2.25, "bias": 1.125}


def test_zero_length_program_is_behaviorally_neutral_for_outputs():
    eng = _engine(())
    x0 = float(eng.parts.pos_x.to_numpy()[0])
    y0 = float(eng.parts.pos_y.to_numpy()[0])
    eng.step()
    assert float(eng.parts.program_move_x.to_numpy()[0]) == 0.0
    assert float(eng.parts.program_move_y.to_numpy()[0]) == 0.0
    assert float(eng.parts.program_u_log.to_numpy()[0]) == 0.0
    assert float(eng.parts.program_emit_log.to_numpy()[0]) == 0.0
    assert float(eng.parts.pos_x.to_numpy()[0]) == x0
    assert float(eng.parts.pos_y.to_numpy()[0]) == y0


def test_constant_to_move_x_changes_actual_motion():
    from alife.gpu.genome_program import SRC_CONST, OUT_MOVE_X, encode_word

    w = encode_word(SRC_CONST, OUT_MOVE_X, gain=1.0, bias=0.0)
    eng = _engine((w,))
    x0 = float(eng.parts.pos_x.to_numpy()[0])
    eng.step()
    out = float(eng.parts.program_move_x.to_numpy()[0])
    vx = float(eng.parts.vx.to_numpy()[0])
    x1 = float(eng.parts.pos_x.to_numpy()[0])
    expected = math.tanh(1.0)
    assert out == pytest.approx(expected, abs=2e-6)
    assert vx == pytest.approx(expected, abs=2e-6)
    dx = (x1 - x0) % eng.cfg.grid
    assert dx == pytest.approx(expected, abs=5e-6)


def test_scratch_enables_ordered_composition_and_order_matters():
    from alife.gpu.genome_program import SRC_CONST, SCRATCH_BASE, OUT_MOVE_Y, encode_word

    write = encode_word(SRC_CONST, SCRATCH_BASE, gain=1.0)
    read = encode_word(SCRATCH_BASE, OUT_MOVE_Y, gain=1.0)
    forward = _engine((write, read))
    reverse = _engine((read, write))
    forward.step()
    reverse.step()
    yf = float(forward.parts.program_move_y.to_numpy()[0])
    yr = float(reverse.parts.program_move_y.to_numpy()[0])
    assert yf > 0.4
    assert yr == pytest.approx(0.0, abs=1e-8)


def test_scratch_is_cleared_each_step_not_memory():
    from alife.gpu.genome_program import SRC_CONST, SCRATCH_BASE, OUT_MOVE_Y, encode_word

    write = encode_word(SRC_CONST, SCRATCH_BASE, gain=1.0)
    read = encode_word(SCRATCH_BASE, OUT_MOVE_Y, gain=1.0)
    eng = _engine((write, read))
    eng.step()
    assert float(eng.parts.program_move_y.to_numpy()[0]) > 0.4

    # 下一步把 genome 改成只读 scratch；如果 scratch 是跨时间记忆，这里仍会非零。
    arr = eng.parts.genome_words.to_numpy()
    arr[0, :] = 0
    arr[0, 0] = np.uint32(read)
    eng.parts.genome_words.from_numpy(arr)
    lengths = eng.parts.genome_len.to_numpy()
    lengths[0] = 1
    eng.parts.genome_len.from_numpy(lengths.astype(np.int32))
    eng.step()
    assert float(eng.parts.program_move_y.to_numpy()[0]) == pytest.approx(0.0, abs=1e-8)
    assert float(eng.parts.program_scratch.to_numpy()[0, 0]) == pytest.approx(0.0, abs=1e-8)


def test_program_can_modulate_uptake_but_absorb_cap_still_applies():
    from alife.gpu.genome_program import SRC_CONST, OUT_UPTAKE_LOG_SCALE, encode_word

    boost = encode_word(SRC_CONST, OUT_UPTAKE_LOG_SCALE, gain=1.0)
    neutral = _engine(())
    active = _engine((boost,))
    neutral.step()
    active.step()
    dn = float(neutral.parts.demand.to_numpy()[0])
    da = float(active.parts.demand.to_numpy()[0])
    assert da > dn
    assert da <= active.cfg.absorb_cap + 1e-7


def test_program_can_modulate_emission_and_pays_scaled_emission_cost():
    from alife.gpu.genome_program import SRC_CONST, OUT_EMIT_LOG_SCALE, encode_word

    boost = encode_word(SRC_CONST, OUT_EMIT_LOG_SCALE, gain=1.0)
    common = dict(init_u=0.0, emit_cost=0.001, emit_rate=0.02)
    neutral = _engine((), **common)
    active = _engine((boost,), **common)
    neutral.step()
    active.step()
    mn = float(neutral.fields.marker_numpy().sum(dtype=np.float64))
    ma = float(active.fields.marker_numpy().sum(dtype=np.float64))
    en = float(neutral.parts.energy.to_numpy()[0])
    ea = float(active.parts.energy.to_numpy()[0])
    assert ma > mn
    assert ea < en
    expected_scale = math.exp(math.tanh(1.0))
    assert ma / mn == pytest.approx(expected_scale, rel=2e-5)
    assert (1.0 - ea) / (1.0 - en) == pytest.approx(expected_scale, rel=5e-4)


def test_exec_cost_is_proportional_to_effective_genome_length():
    from alife.gpu.genome_program import SRC_CONST, encode_word

    # dst=0 是只读/无效目的通道，因此这些 word 不产生动作，但仍占用执行长度。
    noop = encode_word(SRC_CONST, 0, gain=1.0)
    common = dict(init_u=0.0, emit_rate=0.0, genome_exec_cost_per_word=0.002)
    one = _engine((noop,), **common)
    four = _engine((noop, noop, noop, noop), **common)
    one.step()
    four.step()
    e1 = float(one.parts.energy.to_numpy()[0])
    e4 = float(four.parts.energy.to_numpy()[0])
    assert e1 - e4 == pytest.approx(3 * 0.002, abs=2e-6)


def test_program_same_seed_is_bitwise_deterministic():
    from alife.gpu.genome_program import SRC_RESOURCE, SCRATCH_BASE, OUT_MOVE_X, encode_word

    words = (
        encode_word(SRC_RESOURCE, SCRATCH_BASE, gain=0.75, bias=-0.25),
        encode_word(SCRATCH_BASE, OUT_MOVE_X, gain=1.25),
    )
    a = _engine(words, n_init=8, n_max=64, seed=99, init_theta=0.4, noise=0.01)
    b = _engine(words, n_init=8, n_max=64, seed=99, init_theta=0.4, noise=0.01)
    # 为所有初始粒子写同一程序。
    for eng in (a, b):
        arr = eng.parts.genome_words.to_numpy()
        lens = eng.parts.genome_len.to_numpy()
        for i in range(8):
            arr[i, :2] = np.asarray(words, dtype=np.uint32)
            lens[i] = 2
        eng.parts.genome_words.from_numpy(arr)
        eng.parts.genome_len.from_numpy(lens.astype(np.int32))
    for _ in range(30):
        a.step()
        b.step()
    for field in ("alive", "energy", "pos_x", "pos_y", "genome_len", "genome_words", "pid"):
        assert np.array_equal(getattr(a.parts, field).to_numpy(), getattr(b.parts, field).to_numpy()), field
    assert np.array_equal(a.fields.resource.to_numpy(), b.fields.resource.to_numpy())


def test_program_checkpoint_resume_is_bitwise_exact(tmp_path):
    from alife.gpu.checkpoint import load_latest, save_checkpoint, state_digest
    from alife.gpu.engine_gpu import EngineGPU
    from alife.gpu.genome_program import SRC_RESOURCE, SCRATCH_BASE, OUT_MOVE_X, encode_word

    words = (
        encode_word(SRC_RESOURCE, SCRATCH_BASE, gain=0.875, bias=-0.125),
        encode_word(SCRATCH_BASE, OUT_MOVE_X, gain=1.125),
    )
    cfg = _cfg(n_init=6, n_max=64, seed=202, init_theta=0.45, noise=0.01)

    def seed_program(eng):
        arr = eng.parts.genome_words.to_numpy()
        lens = eng.parts.genome_len.to_numpy()
        for i in range(cfg.n_init):
            arr[i, :2] = np.asarray(words, dtype=np.uint32)
            lens[i] = 2
        eng.parts.genome_words.from_numpy(arr)
        eng.parts.genome_len.from_numpy(lens.astype(np.int32))

    continuous = EngineGPU(cfg)
    seed_program(continuous)
    for _ in range(45):
        continuous.step()

    split = EngineGPU(cfg)
    seed_program(split)
    for _ in range(17):
        split.step()
    save_checkpoint(split, tmp_path / "ckpt")
    resumed = load_latest(tmp_path / "ckpt")
    for _ in range(28):
        resumed.step()

    assert state_digest(resumed) == state_digest(continuous)
