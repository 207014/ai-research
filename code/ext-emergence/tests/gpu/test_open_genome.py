"""M3A：开放、可变长遗传载体。需要在 .venv-gpu 中运行。"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("taichi")


def _cfg(**overrides):
    from alife.config import Config

    base = dict(
        grid=24,
        n_init=1,
        n_max=16,
        seed=123,
        init_energy=1.0,
        init_theta=0.1,
        damage_base=0.0,
        maintenance=0.0,
        move_cost=0.0,
        emit_cost=0.0,
        noise=0.0,
        open_genome_enabled=True,
        genome_max_words=16,
        genome_init_words=4,
        genome_point_rate=0.0,
        genome_insert_rate=0.0,
        genome_delete_rate=0.0,
        genome_duplicate_rate=0.0,
        genome_copy_cost_per_word=0.0,
    )
    base.update(overrides)
    return Config(**base)


def _engine_with_parent(pattern=(11, 22, 33, 44), **overrides):
    from alife.gpu.engine_gpu import EngineGPU

    eng = EngineGPU(_cfg(**overrides))
    words = eng.parts.genome_words.to_numpy()
    words[0, :] = 0
    words[0, : len(pattern)] = np.asarray(pattern, dtype=np.uint32)
    eng.parts.genome_words.from_numpy(words)
    lengths = eng.parts.genome_len.to_numpy()
    lengths[0] = len(pattern)
    eng.parts.genome_len.from_numpy(lengths.astype(np.int32))
    return eng


def _first_child_slot(eng):
    alive = eng.parts.alive.to_numpy()
    children = np.flatnonzero(alive)[1:]
    assert children.size >= 1, "预期至少发生一次分裂"
    return int(children[0])


def test_open_genome_disabled_by_default():
    from alife.config import Config
    from alife.gpu.engine_gpu import EngineGPU

    cfg = Config(grid=24, n_init=8, n_max=32, seed=4)
    assert cfg.open_genome_enabled is False
    eng = EngineGPU(cfg)
    assert np.count_nonzero(eng.parts.genome_len.to_numpy()) == 0


def test_open_genome_exact_copy_without_structural_mutation():
    eng = _engine_with_parent()
    eng.step()
    c = _first_child_slot(eng)
    lengths = eng.parts.genome_len.to_numpy()
    words = eng.parts.genome_words.to_numpy()
    assert lengths[c] == 4
    assert np.array_equal(words[c, :4], np.array([11, 22, 33, 44], dtype=np.uint32))


def test_open_genome_point_mutation_changes_exactly_one_bit():
    eng = _engine_with_parent(genome_point_rate=1.0)
    eng.step()
    c = _first_child_slot(eng)
    lengths = eng.parts.genome_len.to_numpy()
    words = eng.parts.genome_words.to_numpy()
    parent = words[0, :4].astype(np.uint32)
    child = words[c, :4].astype(np.uint32)
    assert lengths[c] == 4
    xor = np.bitwise_xor(parent, child)
    changed = xor[xor != 0]
    assert changed.size == 1
    v = int(changed[0])
    assert v > 0 and (v & (v - 1)) == 0, "必须恰好翻转一个 bit"


def test_open_genome_insertion_increases_length():
    eng = _engine_with_parent(genome_insert_rate=1.0)
    eng.step()
    c = _first_child_slot(eng)
    lengths = eng.parts.genome_len.to_numpy()
    assert lengths[c] == 5
    assert lengths[c] <= eng.cfg.genome_max_words


def test_open_genome_insertion_uses_full_u32_entropy():
    """插入随机 word 不能经 f32 生成，否则低约 8 bit 会被精度系统性抹成 0。"""
    from alife.gpu.engine_gpu import EngineGPU

    cfg = _cfg(
        seed=8123,
        n_init=16,
        n_max=64,
        genome_insert_rate=1.0,
        genome_point_rate=0.0,
        genome_delete_rate=0.0,
        genome_duplicate_rate=0.0,
    )
    eng = EngineGPU(cfg)
    eng.step()

    alive = eng.parts.alive.to_numpy().astype(bool)
    pid = eng.parts.pid.to_numpy()
    lengths = eng.parts.genome_len.to_numpy()
    words = eng.parts.genome_words.to_numpy()
    children = np.flatnonzero(alive & (pid >= cfg.n_init))
    assert children.size >= 8, "需要足够多的独立插入样本来检查低位熵"

    inserted = []
    for c in children:
        assert lengths[c] == cfg.genome_init_words + 1
        valid = words[c, : int(lengths[c])]
        nz = valid[valid != 0]
        # 初始 genome 全 0，且本测试只允许 insertion；唯一非零 word 就是插入值。
        assert nz.size == 1
        inserted.append(int(nz[0]))

    # 旧 bug：f32[0,1) * (2^32-1) 再 cast u32 会让低约 8 bit 全部为 0。
    low_bytes = [w & 0xFF for w in inserted]
    assert any(v != 0 for v in low_bytes), low_bytes
    # 同时要求 source/destination 编码实际探索到不止“低位被抹掉”时的退化集合。
    src_ids = {w & 31 for w in inserted}
    dst_ids = {(w >> 5) & 31 for w in inserted}
    assert len(src_ids) >= 3 and len(dst_ids) >= 3


def test_open_genome_deletion_decreases_length():
    eng = _engine_with_parent(genome_delete_rate=1.0)
    eng.step()
    c = _first_child_slot(eng)
    lengths = eng.parts.genome_len.to_numpy()
    assert lengths[c] == 3


def test_open_genome_segment_duplication_increases_length_and_duplicates_content():
    parent = np.array([101, 202, 303, 404], dtype=np.uint32)
    eng = _engine_with_parent(tuple(int(x) for x in parent), genome_duplicate_rate=1.0)
    eng.step()
    c = _first_child_slot(eng)
    lengths = eng.parts.genome_len.to_numpy()
    words = eng.parts.genome_words.to_numpy()
    L = int(lengths[c])
    child = words[c, :L]
    assert 5 <= L <= eng.cfg.genome_max_words
    # 重复操作不创造新 word；子代的每个有效 word 都必须来自父代。
    assert set(int(x) for x in child).issubset(set(int(x) for x in parent))
    # 原序列仍应作为子序列保留。
    j = 0
    for x in child:
        if j < len(parent) and x == parent[j]:
            j += 1
    assert j == len(parent)


def test_genome_copy_cost_can_block_division_without_negative_energy():
    free = _engine_with_parent(genome_copy_cost_per_word=0.0)
    costly = _engine_with_parent(genome_copy_cost_per_word=1.0)
    free.step()
    costly.step()
    assert free.alive_count() >= 2
    assert costly.alive_count() == 1
    e = costly.parts.energy.to_numpy()[costly.parts.alive.to_numpy().astype(bool)]
    assert np.all(e >= 0.0)


def test_open_genome_same_seed_is_bitwise_deterministic():
    cfg = _cfg(
        seed=77,
        n_init=12,
        n_max=128,
        genome_point_rate=0.4,
        genome_insert_rate=0.3,
        genome_delete_rate=0.2,
        genome_duplicate_rate=0.25,
        genome_copy_cost_per_word=0.001,
    )
    from alife.gpu.engine_gpu import EngineGPU

    a = EngineGPU(cfg)
    b = EngineGPU(cfg)
    for _ in range(40):
        a.step()
        b.step()
    for field in ("alive", "energy", "genome_len", "genome_words", "pid"):
        aa = getattr(a.parts, field).to_numpy()
        bb = getattr(b.parts, field).to_numpy()
        assert np.array_equal(aa, bb), field


def test_open_genome_lengths_diverge_under_structural_mutation():
    cfg = _cfg(
        seed=91,
        n_init=24,
        n_max=256,
        genome_insert_rate=0.65,
        genome_delete_rate=0.65,
        genome_duplicate_rate=0.55,
        genome_point_rate=0.25,
        genome_copy_cost_per_word=0.0,
    )
    from alife.gpu.engine_gpu import EngineGPU

    eng = EngineGPU(cfg)
    seen = set()
    for _ in range(80):
        eng.step()
        alive = eng.parts.alive.to_numpy().astype(bool)
        lengths = eng.parts.genome_len.to_numpy()[alive]
        seen.update(int(x) for x in lengths)
        if len(seen) >= 3 and min(seen) < cfg.genome_init_words and max(seen) > cfg.genome_init_words:
            break
    assert min(seen) < cfg.genome_init_words, seen
    assert max(seen) > cfg.genome_init_words, seen
    assert min(seen) >= 0 and max(seen) <= cfg.genome_max_words


def test_open_genome_checkpoint_resume_bitwise(tmp_path):
    from alife.gpu.checkpoint import load_latest, save_checkpoint, state_digest
    from alife.gpu.engine_gpu import EngineGPU

    cfg = _cfg(
        seed=333,
        n_init=12,
        n_max=128,
        genome_point_rate=0.35,
        genome_insert_rate=0.25,
        genome_delete_rate=0.2,
        genome_duplicate_rate=0.2,
    )
    continuous = EngineGPU(cfg)
    for _ in range(50):
        continuous.step()

    split = EngineGPU(cfg)
    for _ in range(19):
        split.step()
    save_checkpoint(split, tmp_path / "ckpt")
    resumed = load_latest(tmp_path / "ckpt")
    for _ in range(31):
        resumed.step()

    assert state_digest(resumed) == state_digest(continuous)
    assert np.array_equal(resumed.parts.genome_len.to_numpy(), continuous.parts.genome_len.to_numpy())
    assert np.array_equal(resumed.parts.genome_words.to_numpy(), continuous.parts.genome_words.to_numpy())
