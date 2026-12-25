"""Counter RNG for CNO non-negative 64-bit step/PID coordinates."""
import taichi as ti

from . import kernels as legacy_rng


@ti.func
def _fold_counter64(x: ti.i64) -> ti.i32:
    base = ti.i64(1) << 32
    hi64 = x // base
    lo64 = x - hi64 * base
    lo = ti.cast(lo64, ti.u32)
    hi = ti.cast(hi64, ti.u32)
    mixed = lo + hi * ti.u32(2654435769)
    return ti.cast(mixed, ti.i32)


@ti.func
def hash_u32(seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32):
    return legacy_rng._hash_u32_full(seed, _fold_counter64(step), _fold_counter64(pid), ch)


@ti.func
def hash01(seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32) -> ti.f32:
    return legacy_rng._hash01(seed, _fold_counter64(step), _fold_counter64(pid), ch)
