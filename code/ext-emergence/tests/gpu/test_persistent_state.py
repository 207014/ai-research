"""M4A：可随 genome 长度增长的跨时间内部物理状态。"""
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
        seed=4401,
        init_energy=1.0,
        init_theta=5.0,
        init_u=0.0,
        damage_base=0.0,
        maintenance=0.0,
        move_cost=0.0,
        emit_rate=0.0,
        emit_cost=0.0,
        force_scale=0.0,
        noise=0.0,
        marker_diffusion=0.0,
        marker_decay=1.0,
        open_genome_enabled=True,
        genome_program_enabled=True,
        persistent_state_enabled=True,
        genome_max_words=16,
        genome_init_words=0,
        genome_point_rate=0.0,
        genome_insert_rate=0.0,
        genome_delete_rate=0.0,
        genome_duplicate_rate=0.0,
        genome_copy_cost_per_word=0.0,
        genome_exec_cost_per_word=0.0,
        persistent_state_write_cost_per_unit=0.0,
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
    eng.parts.program_state.fill(0.0)
    return eng


def test_persistent_state_requires_genome_program():
    from alife.config import Config
    from alife.gpu.engine_gpu import EngineGPU

    with pytest.raises(ValueError):
        EngineGPU(
            Config(
                grid=24,
                n_init=1,
                n_max=16,
                open_genome_enabled=True,
                genome_program_enabled=False,
                persistent_state_enabled=True,
            )
        )


def test_state_offset_codec_uses_previously_unused_high_bits():
    from alife.gpu.genome_program import decode_state_offset, decode_word, encode_word

    w = encode_word(9, 28, gain=-1.25, bias=0.5, state_offset=-17)
    assert decode_word(w) == {"src": 9, "dst": 28, "gain": -1.25, "bias": 0.5}
    assert decode_state_offset(w) == -17
    assert decode_state_offset(encode_word(0, 0, state_offset=31)) == 31
    assert decode_state_offset(encode_word(0, 0, state_offset=-32)) == -32
    with pytest.raises(ValueError):
        encode_word(0, 0, state_offset=32)


def test_write_is_visible_only_on_next_step_and_can_change_action():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_STATE,
        SRC_CONST,
        SRC_PERSISTENT_STATE,
        encode_word,
    )

    # word0 把常数写到 state[1]；word1 从 state[1] 读到 move_x。
    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0, state_offset=+1)
    reader = encode_word(SRC_PERSISTENT_STATE, OUT_MOVE_X, gain=1.0, state_offset=0)
    eng = _engine((writer, reader))

    eng.step()
    state1 = float(eng.parts.program_state.to_numpy()[0, 1])
    first_out = float(eng.parts.program_move_x.to_numpy()[0])
    assert state1 == pytest.approx(math.tanh(1.0), abs=2e-6)
    # 同一步 reader 只能看到 state(t)=0，不能偷看刚写出的 state(t+1)。
    assert first_out == pytest.approx(0.0, abs=1e-8)

    eng.step()
    second_out = float(eng.parts.program_move_x.to_numpy()[0])
    assert second_out == pytest.approx(math.tanh(state1), abs=2e-6)
    assert second_out > 0.5


def test_state_persists_when_no_longer_written():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_STATE,
        SRC_CONST,
        SRC_PERSISTENT_STATE,
        encode_word,
    )

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0, state_offset=+1)
    reader = encode_word(SRC_PERSISTENT_STATE, OUT_MOVE_X, gain=1.0, state_offset=0)
    eng = _engine((writer, reader))
    eng.step()
    before = float(eng.parts.program_state.to_numpy()[0, 1])

    words = eng.parts.genome_words.to_numpy()
    words[0, 0] = np.uint32(0)  # 停掉 writer，但保留长度与 reader。
    eng.parts.genome_words.from_numpy(words)
    eng.step()

    after = float(eng.parts.program_state.to_numpy()[0, 1])
    out = float(eng.parts.program_move_x.to_numpy()[0])
    assert after == before
    assert out == pytest.approx(math.tanh(before), abs=2e-6)


def test_relative_offset_can_link_different_genome_positions():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_STATE,
        SRC_CONST,
        SRC_PERSISTENT_STATE,
        encode_word,
    )

    # word0 +2 -> state2；word1 +1 -> 同一个 state2。
    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=0.5, state_offset=+2)
    reader = encode_word(SRC_PERSISTENT_STATE, OUT_MOVE_X, gain=1.0, state_offset=+1)
    eng = _engine((writer, reader, 0))
    eng.step()
    s = eng.parts.program_state.to_numpy()[0]
    assert float(s[0]) == 0.0
    assert float(s[1]) == 0.0
    assert float(s[2]) == pytest.approx(0.5 * math.tanh(1.0), abs=2e-6)
    assert float(eng.parts.program_move_x.to_numpy()[0]) == pytest.approx(0.0, abs=1e-8)
    eng.step()
    assert float(eng.parts.program_move_x.to_numpy()[0]) > 0.3


def test_out_of_bounds_state_address_is_safe_noop():
    from alife.gpu.genome_program import OUT_PERSISTENT_STATE, SRC_CONST, encode_word

    low = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0, state_offset=-1)
    high = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0, state_offset=+31)
    for word in (low, high):
        eng = _engine((word,))
        eng.step()
        assert np.array_equal(eng.parts.program_state.to_numpy(), np.zeros((16, 16), dtype=np.float32))


def test_state_write_cost_charges_actual_change():
    from alife.gpu.genome_program import OUT_PERSISTENT_STATE, SRC_CONST, encode_word

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0)
    free = _engine((writer,), persistent_state_write_cost_per_unit=0.0)
    paid = _engine((writer,), persistent_state_write_cost_per_unit=0.2)
    free.step()
    paid.step()
    amount = float(paid.parts.program_state_write_amount.to_numpy()[0])
    ef = float(free.parts.energy.to_numpy()[0])
    ep = float(paid.parts.energy.to_numpy()[0])
    assert amount == pytest.approx(math.tanh(1.0), abs=2e-6)
    assert ef - ep == pytest.approx(0.2 * amount, abs=3e-6)


def test_newborn_state_is_zero_not_parent_lifecycle_state():
    from alife.gpu.genome_program import OUT_PERSISTENT_STATE, SRC_CONST, encode_word

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0)
    eng = _engine(
        (writer,),
        init_energy=2.0,
        init_theta=0.5,
        division_cost=0.0,
        n_max=4,
    )
    eng.step()
    alive = eng.parts.alive.to_numpy().astype(bool)
    pids = eng.parts.pid.to_numpy()
    states = eng.parts.program_state.to_numpy()
    parent_i = int(np.flatnonzero((pids == 0) & alive)[0])
    child_i = int(np.flatnonzero((pids != 0) & alive)[0])
    assert float(states[parent_i, 0]) > 0.5
    assert np.array_equal(states[child_i], np.zeros(states.shape[1], dtype=np.float32))


def test_persistent_state_same_seed_is_bitwise_deterministic():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_STATE,
        SRC_CONST,
        SRC_PERSISTENT_STATE,
        encode_word,
    )

    words = (
        encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=0.5, state_offset=+1),
        encode_word(SRC_PERSISTENT_STATE, OUT_MOVE_X, gain=0.75),
    )
    a = _engine(words, n_init=8, n_max=64, seed=99, init_theta=0.4, noise=0.01)
    b = _engine(words, n_init=8, n_max=64, seed=99, init_theta=0.4, noise=0.01)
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
    for field in (
        "alive", "energy", "pos_x", "pos_y", "genome_len", "genome_words", "program_state", "pid"
    ):
        assert np.array_equal(getattr(a.parts, field).to_numpy(), getattr(b.parts, field).to_numpy()), field
    assert np.array_equal(a.fields.resource.to_numpy(), b.fields.resource.to_numpy())


def test_persistent_state_checkpoint_resume_is_bitwise_exact(tmp_path):
    from alife.gpu.checkpoint import load_latest, save_checkpoint, state_digest
    from alife.gpu.engine_gpu import EngineGPU
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_STATE,
        SRC_CONST,
        SRC_PERSISTENT_STATE,
        encode_word,
    )

    words = (
        encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=0.375, state_offset=+1),
        encode_word(SRC_PERSISTENT_STATE, OUT_MOVE_X, gain=0.625),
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
    assert np.array_equal(resumed.parts.program_state.to_numpy(), split.parts.program_state.to_numpy())
    for _ in range(28):
        resumed.step()

    assert state_digest(resumed) == state_digest(continuous)


def test_persistent_state_reaches_live_preview_and_chinese_details(tmp_path):
    from alife.gpu.genome_program import OUT_PERSISTENT_STATE, SRC_CONST, encode_word
    from alife.gpu.live_view import format_particle_details
    from alife.gpu.preview import load_preview, write_preview_snapshot

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_STATE, gain=1.0)
    eng = _engine((writer,))
    eng.step()
    out = tmp_path / "world"
    write_preview_snapshot(eng, out, world_id="m4a-test", display_name="M4A测试世界")
    meta, arrays = load_preview(out)

    assert "program_state" in arrays
    assert arrays["program_state"].shape[0] == 1
    expected = math.tanh(1.0)
    assert float(arrays["program_state"][0, 0]) == pytest.approx(expected, abs=2e-6)
    text = format_particle_details(meta, arrays, 0)
    assert "内部持续状态（跨时间保留）" in text
    assert f"状态 00：{expected:+.6f}" in text
