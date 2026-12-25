"""M6 counter RNG adapter for 64-bit synchronous coordinates.

M6 can run long enough for 32-bit step/PID counters to wrap. The legacy GPU hash remains
the frozen 32-bit mixing primitive, but M6 folds both halves of each non-negative 64-bit
counter into that primitive. For counters below 2**32 the stream is exactly the legacy
stream; once a high word becomes non-zero it contributes to the hash input.
"""
import taichi as ti

from . import kernels as legacy_rng


@ti.func
def _fold_counter64(x: ti.i64) -> ti.i32:
    base = ti.i64(1) << 32
    hi64 = x // base
    lo64 = x - hi64 * base
    lo = ti.cast(lo64, ti.u32)
    hi = ti.cast(hi64, ti.u32)
    # Form the low word by exact i64 quotient/remainder arithmetic before the cast. Direct
    # i64->u32 truncation above 2**32 is not reliable on every Taichi/Vulkan combination.
    mixed = lo + hi * ti.u32(2654435769)
    return ti.cast(mixed, ti.i32)


@ti.func
def _hash_u32_full(seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32):
    return legacy_rng._hash_u32_full(
        seed, _fold_counter64(step), _fold_counter64(pid), ch
    )


@ti.func
def _hash01(seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32) -> ti.f32:
    return legacy_rng._hash01(seed, _fold_counter64(step), _fold_counter64(pid), ch)


@ti.func
def _normal(seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32) -> ti.f32:
    return legacy_rng._normal(seed, _fold_counter64(step), _fold_counter64(pid), ch)
