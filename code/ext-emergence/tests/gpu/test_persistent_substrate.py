"""M4B：世界中的持久局部 substrate。只测试底层物理语义，不宣称外部记忆。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("taichi")


def _cfg(**overrides):
    from alife.config import Config

    base = dict(
        grid=24,
        n_init=1,
        n_max=16,
        seed=4501,
        init_energy=2.0,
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
        persistent_substrate_enabled=True,
        genome_max_words=16,
        genome_init_words=0,
        genome_point_rate=0.0,
        genome_insert_rate=0.0,
        genome_delete_rate=0.0,
        genome_duplicate_rate=0.0,
        genome_copy_cost_per_word=0.0,
        genome_exec_cost_per_word=0.0,
        persistent_substrate_write_scale=1.0,
        persistent_substrate_write_cost_per_unit=0.0,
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


def _set_position(eng, i: int, x: float, y: float) -> None:
    xs = eng.parts.pos_x.to_numpy()
    ys = eng.parts.pos_y.to_numpy()
    xs[i] = x
    ys[i] = y
    eng.parts.pos_x.from_numpy(xs.astype(np.float32))
    eng.parts.pos_y.from_numpy(ys.astype(np.float32))


def test_persistent_substrate_requires_genome_program():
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
                persistent_substrate_enabled=True,
            )
        )


def test_substrate_channels_roundtrip_in_word_codec():
    from alife.gpu.genome_program import (
        OUT_PERSISTENT_SUBSTRATE,
        SRC_PERSISTENT_SUBSTRATE,
        decode_word,
        encode_word,
    )

    word = encode_word(SRC_PERSISTENT_SUBSTRATE, OUT_PERSISTENT_SUBSTRATE, gain=-1.5, bias=0.25)
    assert decode_word(word) == {
        "src": SRC_PERSISTENT_SUBSTRATE,
        "dst": OUT_PERSISTENT_SUBSTRATE,
        "gain": -1.5,
        "bias": 0.25,
    }


def test_write_is_visible_to_reader_only_on_next_step():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_SUBSTRATE,
        SRC_CONST,
        SRC_PERSISTENT_SUBSTRATE,
        encode_word,
    )

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=1.0)
    reader = encode_word(SRC_PERSISTENT_SUBSTRATE, OUT_MOVE_X, gain=1.0)
    eng = _engine((writer, reader))
    _set_position(eng, 0, 5.25, 7.25)

    eng.step()
    field1 = eng.fields.persistent_substrate.to_numpy()
    first_out = float(eng.parts.program_move_x.to_numpy()[0])
    written = float(field1[7, 5])
    assert written == pytest.approx(math.tanh(1.0), abs=2e-6)
    assert first_out == pytest.approx(0.0, abs=1e-8)

    eng.step()
    second_out = float(eng.parts.program_move_x.to_numpy()[0])
    assert second_out == pytest.approx(math.tanh(written), abs=2e-6)
    assert second_out > 0.5


def test_substrate_persists_without_diffusion_or_decay():
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=0.5)
    eng = _engine((writer,))
    _set_position(eng, 0, 8.2, 9.8)
    eng.step()
    initial = eng.fields.persistent_substrate.to_numpy().copy()

    words = eng.parts.genome_words.to_numpy()
    words[0, 0] = np.uint32(0)
    eng.parts.genome_words.from_numpy(words)
    for _ in range(8):
        eng.step()
    later = eng.fields.persistent_substrate.to_numpy()

    assert np.array_equal(later, initial)
    nz = np.argwhere(later != 0.0)
    assert nz.tolist() == [[9, 8]]


def test_write_is_strictly_local_to_current_grid_cell():
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=1.0)
    eng = _engine((writer,))
    _set_position(eng, 0, 3.9, 12.1)
    eng.step()
    field = eng.fields.persistent_substrate.to_numpy()

    nz = np.argwhere(field != 0.0)
    assert nz.tolist() == [[12, 3]]
    assert float(field[12, 3]) == pytest.approx(math.tanh(1.0), abs=2e-6)


def test_write_cost_charges_requested_absolute_action():
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=1.0)
    free = _engine((writer,), persistent_substrate_write_scale=0.5, persistent_substrate_write_cost_per_unit=0.0)
    paid = _engine((writer,), persistent_substrate_write_scale=0.5, persistent_substrate_write_cost_per_unit=0.2)
    _set_position(free, 0, 4.2, 4.2)
    _set_position(paid, 0, 4.2, 4.2)

    free.step()
    paid.step()
    request = 0.5 * math.tanh(1.0)
    amount = float(paid.parts.program_substrate_write_amount.to_numpy()[0])
    ef = float(free.parts.energy.to_numpy()[0])
    ep = float(paid.parts.energy.to_numpy()[0])
    assert amount == pytest.approx(request, abs=2e-6)
    assert ef - ep == pytest.approx(0.2 * request, abs=3e-6)


def test_simultaneous_writes_are_summed_before_single_clamp_and_each_pays():
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word

    plus = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=1.0)
    minus = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=-1.0)
    eng = _engine((), n_init=2, n_max=8, persistent_substrate_write_cost_per_unit=0.1)
    _set_position(eng, 0, 6.2, 6.2)
    _set_position(eng, 1, 6.8, 6.7)
    words = eng.parts.genome_words.to_numpy()
    lens = eng.parts.genome_len.to_numpy()
    words[0, 0] = np.uint32(plus)
    words[1, 0] = np.uint32(minus)
    lens[:2] = 1
    eng.parts.genome_words.from_numpy(words)
    eng.parts.genome_len.from_numpy(lens.astype(np.int32))
    e0 = eng.parts.energy.to_numpy().copy()

    eng.step()
    field = eng.fields.persistent_substrate.to_numpy()
    amounts = eng.parts.program_substrate_write_amount.to_numpy()
    e1 = eng.parts.energy.to_numpy()
    request = math.tanh(1.0)

    assert float(field[6, 6]) == pytest.approx(0.0, abs=2e-6)
    assert float(amounts[0]) == pytest.approx(request, abs=2e-6)
    assert float(amounts[1]) == pytest.approx(request, abs=2e-6)
    assert float(e0[0] - e1[0]) == pytest.approx(0.1 * request, abs=3e-6)
    assert float(e0[1] - e1[1]) == pytest.approx(0.1 * request, abs=3e-6)

    # 两个同向请求先求和再统一 clamp；不是逐个写入造成的顺序依赖。
    words[1, 0] = np.uint32(plus)
    eng2 = _engine((), n_init=2, n_max=8)
    _set_position(eng2, 0, 6.2, 6.2)
    _set_position(eng2, 1, 6.8, 6.7)
    lens2 = eng2.parts.genome_len.to_numpy()
    words2 = eng2.parts.genome_words.to_numpy()
    words2[0, 0] = np.uint32(plus)
    words2[1, 0] = np.uint32(plus)
    lens2[:2] = 1
    eng2.parts.genome_words.from_numpy(words2)
    eng2.parts.genome_len.from_numpy(lens2.astype(np.int32))
    eng2.step()
    assert float(eng2.fields.persistent_substrate.to_numpy()[6, 6]) == pytest.approx(1.0, abs=1e-7)


def _seed_program(eng, words: tuple[int, ...], count: int) -> None:
    arr = eng.parts.genome_words.to_numpy()
    lens = eng.parts.genome_len.to_numpy()
    for i in range(count):
        arr[i, : len(words)] = np.asarray(words, dtype=np.uint32)
        lens[i] = len(words)
    eng.parts.genome_words.from_numpy(arr)
    eng.parts.genome_len.from_numpy(lens.astype(np.int32))


def test_same_seed_with_substrate_is_bitwise_deterministic():
    from alife.gpu.genome_program import (
        OUT_MOVE_X,
        OUT_PERSISTENT_SUBSTRATE,
        SRC_CONST,
        SRC_PERSISTENT_SUBSTRATE,
        encode_word,
    )

    words = (
        encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=0.375),
        encode_word(SRC_PERSISTENT_SUBSTRATE, OUT_MOVE_X, gain=0.5),
    )
    cfg = _cfg(n_init=8, n_max=64, seed=4512, init_theta=0.45, noise=0.01)
    from alife.gpu.engine_gpu import EngineGPU

    a = EngineGPU(cfg)
    b = EngineGPU(cfg)
    _seed_program(a, words, 8)
    _seed_program(b, words, 8)
    for _ in range(30):
        a.step()
        b.step()

    for field in ("alive", "energy", "pos_x", "pos_y", "genome_len", "genome_words", "pid"):
        assert np.array_equal(getattr(a.parts, field).to_numpy(), getattr(b.parts, field).to_numpy()), field
    assert np.array_equal(a.fields.resource.to_numpy(), b.fields.resource.to_numpy())
    assert np.array_equal(a.fields.persistent_substrate.to_numpy(), b.fields.persistent_substrate.to_numpy())


def test_checkpoint_resume_keeps_substrate_bitwise_exact(tmp_path):
    from alife.gpu.checkpoint import load_latest, save_checkpoint, state_digest
    from alife.gpu.engine_gpu import EngineGPU
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word

    words = (encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=0.25),)
    cfg = _cfg(n_init=6, n_max=64, seed=4513, init_theta=0.45, noise=0.01)

    continuous = EngineGPU(cfg)
    _seed_program(continuous, words, 6)
    for _ in range(45):
        continuous.step()

    split = EngineGPU(cfg)
    _seed_program(split, words, 6)
    for _ in range(17):
        split.step()
    save_checkpoint(split, tmp_path / "ckpt")
    resumed = load_latest(tmp_path / "ckpt")
    assert np.array_equal(
        resumed.fields.persistent_substrate.to_numpy(), split.fields.persistent_substrate.to_numpy()
    )
    for _ in range(28):
        resumed.step()

    assert state_digest(resumed) == state_digest(continuous)


def test_legacy_v3_checkpoint_without_substrate_restores_zero(tmp_path):
    """模拟 M4A v3 文件：删除 M4B 场并把元数据版本降到 3。"""
    from alife.gpu.checkpoint import _sha256, load_checkpoint, save_checkpoint

    eng = _engine(())
    root = tmp_path / "legacy"
    latest = save_checkpoint(eng, root)
    meta_path = next(root.glob("checkpoint_*.json"))
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    state_path = root / meta["state_file"]
    with np.load(state_path, allow_pickle=False) as data:
        arrays = {k: np.ascontiguousarray(data[k]) for k in data.files if k != "field__persistent_substrate"}
    with open(state_path, "wb") as fh:
        np.savez(fh, **arrays)
    meta["format_version"] = 3
    meta["config"].pop("persistent_substrate_enabled", None)
    meta["config"].pop("persistent_substrate_write_scale", None)
    meta["config"].pop("persistent_substrate_write_cost_per_unit", None)
    meta["state_sha256"] = _sha256(state_path)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, sort_keys=True)

    restored = load_checkpoint(meta_path)
    assert np.array_equal(
        restored.fields.persistent_substrate.to_numpy(),
        np.zeros((restored.cfg.grid, restored.cfg.grid), dtype=np.float32),
    )


def test_substrate_reaches_preview_and_chinese_viewer(tmp_path):
    from alife.gpu.genome_program import OUT_PERSISTENT_SUBSTRATE, SRC_CONST, encode_word
    from alife.gpu.live_view import format_particle_details, render_viewport
    from alife.gpu.preview import load_preview, write_preview_snapshot

    writer = encode_word(SRC_CONST, OUT_PERSISTENT_SUBSTRATE, gain=1.0)
    eng = _engine((writer,))
    _set_position(eng, 0, 5.25, 7.25)
    eng.step()

    out = tmp_path / "world"
    write_preview_snapshot(eng, out, world_id="m4b-test", display_name="M4B测试世界")
    meta, arrays = load_preview(out)

    assert "persistent_substrate" in arrays
    assert "program_substrate_write" in arrays
    assert float(arrays["persistent_substrate"][7, 5]) == pytest.approx(math.tanh(1.0), abs=2e-6)
    assert float(arrays["program_substrate_write"][0]) == pytest.approx(math.tanh(1.0), abs=2e-6)

    text = format_particle_details(meta, arrays, 0)
    assert "持久痕迹写入请求" in text
    assert "持久痕迹：" in text

    rgb = render_viewport(
        meta,
        arrays,
        layer="substrate",
        width=160,
        height=120,
        center_x=meta["world_grid"] * 0.5,
        center_y=meta["world_grid"] * 0.5,
        zoom=1.0,
    )
    assert rgb.shape == (120, 160, 3)
    assert rgb.dtype == np.uint8
    assert np.count_nonzero(rgb) > 0
