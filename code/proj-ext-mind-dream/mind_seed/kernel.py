"""Compiled binary64 kernels for the default full-RTRL trace recursion.

Each kernel performs exactly the operation sequence of the reference Python path
in SeedCore._advance_edge_eligibility (propagate_plain): per row and node k,
m = (kappa+gate_k)*row[k], then m += w*row[j] over incoming sources j ascending,
then phi'_k*(direct + m). Compiled with fastmath=False, so LLVM may neither
reassociate nor contract a multiply-add (protocol §4:31, §11:80); rows are
independent, so they may run in parallel without changing any rounding.
"""

import math

import numpy as np
from numba import njit, prange

from . import wide


@njit(fastmath=False, cache=True)
def _propagate_serial(old, coef, ptr, src, weights, phi, direct_index, direct_value, out):
    rows, n = old.shape
    for r in range(rows):
        di = direct_index[r]
        dv = direct_value[r]
        for k in range(n):
            m = coef[k] * old[r, k]
            for p in range(ptr[k], ptr[k + 1]):
                m += weights[p] * old[r, src[p]]
            d = dv if k == di else 0.0
            out[r, k] = phi[k] * (d + m)


@njit(fastmath=False, cache=True, parallel=True)
def _propagate_parallel(old, coef, ptr, src, weights, phi, direct_index, direct_value, out):
    rows, n = old.shape
    for r in prange(rows):
        di = direct_index[r]
        dv = direct_value[r]
        for k in range(n):
            m = coef[k] * old[r, k]
            for p in range(ptr[k], ptr[k + 1]):
                m += weights[p] * old[r, src[p]]
            d = dv if k == di else 0.0
            out[r, k] = phi[k] * (d + m)


@njit(fastmath=False, cache=True)
def _rows_in_band(old, direct_value, low, high, ok):
    """ok[r] iff every nonzero cell and the direct term of row r are finite with a
    frexp exponent in [low, high] (the per-row half of wide.fast_path_ok)."""
    rows, n = old.shape
    for r in range(rows):
        good = True
        dv = direct_value[r]
        if not math.isfinite(dv):
            good = False
        elif dv != 0.0:
            e = math.frexp(dv)[1]
            if e < low or e > high:
                good = False
        k = 0
        while good and k < n:
            v = old[r, k]
            if not math.isfinite(v):
                good = False
            elif v != 0.0:
                e = math.frexp(v)[1]
                if e < low or e > high:
                    good = False
            k += 1
        ok[r] = good


# R (resource/tuning): selects a schedule, never a result. Measured on the
# reference 13600K (tmp/probe_parallel.py): serial ~1.0 ns per multiply-add,
# parallel ~13 us launch then ~8x faster, so 1.0*w = 13us + w/8 gives w ~ 1.5e4.
# Re-probe on another machine (protocol §11:82 autotune) instead of trusting it.
PARALLEL_MIN_WORK = 1 << 14


def propagate(old, coef, ptr, src, weights, phi, direct_index, direct_value):
    """New trace rows for an all-plain family plus the per-row fast-path mask."""
    out = np.empty(old.shape)
    work = old.shape[0] * (old.shape[1] + len(src))
    kernel = _propagate_parallel if work >= PARALLEL_MIN_WORK else _propagate_serial
    kernel(old, coef, ptr, src, weights, phi, direct_index, direct_value, out)
    ok = np.empty(old.shape[0], dtype=np.bool_)
    _rows_in_band(old, direct_value, wide.E_EXP_MIN, wide.E_EXP_MAX, ok)
    return out, ok
