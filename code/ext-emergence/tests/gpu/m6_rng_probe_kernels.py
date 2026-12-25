"""Taichi probe kernels for M6 64-bit counter RNG regression tests."""
import taichi as ti

from alife.gpu import kernels as legacy_rng
from alife.gpu import m6_rng


@ti.kernel
def legacy_hash_probe(seed: ti.i32, step: ti.i32, pid: ti.i32, channel: ti.i32) -> ti.u32:
    return legacy_rng._hash_u32_full(seed, step, pid, channel)


@ti.kernel
def m6_hash_probe(seed: ti.i32, step: ti.i64, pid: ti.i64, channel: ti.i32) -> ti.u32:
    return m6_rng._hash_u32_full(seed, step, pid, channel)
