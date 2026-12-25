"""Shared GPU helpers for the frozen M6 heredity mutation law."""
import taichi as ti

from . import m6_rng as rng

_CONNECTED_SOURCES = 26
_CONNECTED_DESTS = 22


@ti.func
def _target_to_base_index(t: ti.i32, base_len: ti.i32, kind: ti.i32, pos: ti.i32, dup_src: ti.i32, dup_len: ti.i32) -> ti.i32:
    src = t
    if kind == 1:  # deletion
        if t >= pos:
            src = t + 1
    elif kind == 2:  # insertion; t==pos is handled by caller
        if t > pos:
            src = t - 1
    elif kind == 3:  # duplicate source segment at pos
        insert_pos = pos
        if t >= insert_pos and t < insert_pos + dup_len:
            src = dup_src + (t - insert_pos)
        elif t >= insert_pos + dup_len:
            src = t - dup_len
    src = ti.max(0, ti.min(ti.max(base_len - 1, 0), src))
    return src


@ti.func
def _valid_random_reaction_word(seed: ti.i32, step: ti.i64, pid: ti.i64, channel: ti.i32):
    src = ti.cast(rng._hash_u32_full(seed, step, pid, channel) % ti.u32(_CONNECTED_SOURCES), ti.i32)
    dst = ti.cast(rng._hash_u32_full(seed, step, pid, channel + 1) % ti.u32(_CONNECTED_DESTS), ti.i32)
    mag = 1 + ti.cast(rng._hash_u32_full(seed, step, pid, channel + 2) % ti.u32(256), ti.i32)
    neg = rng._hash_u32_full(seed, step, pid, channel + 3) & ti.u32(1)
    gain_code = mag
    if neg != 0:
        gain_code = -mag
    gain_raw = ti.u32(gain_code & 1023)
    # Symmetric integer bias code in [-511, 511].
    bias_code = ti.cast(rng._hash_u32_full(seed, step, pid, channel + 4) % ti.u32(1023), ti.i32) - 511
    bias_raw = ti.u32(bias_code & 1023)
    lo = ti.u32(src) | (ti.u32(dst) << 6) | (gain_raw << 12) | (bias_raw << 22)
    src_addr = rng._hash_u32_full(seed, step, pid, channel + 5) & ti.u32(255)
    dst_addr = rng._hash_u32_full(seed, step, pid, channel + 6) & ti.u32(255)
    selector = rng._hash_u32_full(seed, step, pid, channel + 7) & ti.u32(255)
    reserved = rng._hash_u32_full(seed, step, pid, channel + 8) & ti.u32(255)
    hi = src_addr | (dst_addr << 8) | (selector << 16) | (reserved << 24)
    return lo, hi


@ti.func
def _mutate_copied_word(
    lo: ti.u32,
    hi: ti.u32,
    seed: ti.i32,
    step: ti.i64,
    pid: ti.i64,
    word_index: ti.i32,
    base_channel: ti.i32,
    point_error_rate: ti.f32,
    channel_remap_rate: ti.f32,
):
    if rng._hash01(seed, step, pid, base_channel + 11 * word_index) < point_error_rate:
        bit = ti.cast(
            rng._hash_u32_full(seed, step, pid, base_channel + 11 * word_index + 1) % ti.u32(64), ti.i32
        )
        if bit < 32:
            lo ^= ti.u32(1) << bit
        else:
            hi ^= ti.u32(1) << (bit - 32)

    if rng._hash01(seed, step, pid, base_channel + 11 * word_index + 2) < channel_remap_rate:
        choose = rng._hash_u32_full(seed, step, pid, base_channel + 11 * word_index + 3) & ti.u32(1)
        if choose == 0:
            old = ti.cast(lo & ti.u32(63), ti.i32)
            connected = 1 if old >= 0 and old < _CONNECTED_SOURCES else 0
            count = _CONNECTED_SOURCES - connected
            target = ti.cast(
                rng._hash_u32_full(seed, step, pid, base_channel + 11 * word_index + 4) % ti.u32(count), ti.i32
            )
            if connected != 0 and target >= old:
                target += 1
            lo = (lo & ~ti.u32(63)) | ti.u32(target)
        else:
            old = ti.cast((lo >> 6) & ti.u32(63), ti.i32)
            connected = 1 if old >= 0 and old < _CONNECTED_DESTS else 0
            count = _CONNECTED_DESTS - connected
            target = ti.cast(
                rng._hash_u32_full(seed, step, pid, base_channel + 11 * word_index + 5) % ti.u32(count), ti.i32
            )
            if connected != 0 and target >= old:
                target += 1
            lo = (lo & ~(ti.u32(63) << 6)) | (ti.u32(target) << 6)
    return lo, hi
