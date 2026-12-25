"""Compiled binary64 kernels for the default full-RTRL trace recursion (§1).

Each kernel performs exactly the operation sequence of the reference Python path
in SeedCore._advance_edge_eligibility (propagate_plain): per row and node k,
m = (kappa+gate_k)*row[k], then m += w*row[j] over incoming sources j ascending,
then phi'_k*(direct + m). Compiled with fastmath=False, so LLVM may neither
reassociate nor contract a multiply-add (protocol §4:31, §11:80); rows are
independent, so they may run in parallel without changing any rounding.

This is the seed's own learning kernel (the full-RTRL trace advance). It imports
only stdlib + numpy/numba + the seed's wide module; it holds no scaffolding.

RTRL trace matrices are numpy float64 rows; ``propagate`` is only valid where the
whole family is proven to lie in the wide fast-path band (``wide.fast_path_ok``);
every other row is advanced by the reference Python path in seed/core.py.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit, prange, get_thread_id

from numba.extending import register_jitable

from seed import wide


def _equations():
    # Only packaged, versioned source is compiled here. Observations, evolved
    # programs and checkpoints are values and never enter this source path.
    source = Path(__file__).with_name("cell.eq")
    ops = {"__builtins__": {}, "tanh": math.tanh, "abs": abs, "min": min, "max": max,
           "int": int, "total": np.sum, "tanh_array": np.tanh, "argmin": np.argmin}
    equations = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        signature, expression = line.split(" = ", 1)
        name, arguments = signature[:-1].split("(")
        fn = eval(compile(f"lambda {arguments}: {expression}", str(source), "eval"), ops)
        fn.__name__ = name
        equations[name] = fn
    return SimpleNamespace(**equations)


law = _equations()
_due, _excitation, _fires, _next_phase, _membrane, _voltage = (
    register_jitable(fn) for fn in (law.due, law.excitation, law.fires, law.next_phase, law.membrane, law.voltage))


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


@njit(fastmath=False, cache=True)
def _dot_rows(rows, credit, out):
    """Exact sequential dot product sum_k credit[k] * rows[r, k] (k=0..n-1),
    preserving IEEE-754 binary64 left-to-right rounding bit-for-bit."""
    m, n = rows.shape
    for r in range(m):
        acc = 0.0
        for k in range(n):
            acc += credit[k] * rows[r, k]
        out[r] = acc


def dot_rows(rows, credit):
    """Bit-identical compiled equivalent of [sum(credit[k]*row[k] for k in range(n))]."""
    out = np.empty(rows.shape[0], dtype=np.float64)
    if rows.shape[0]:
        _dot_rows(rows, credit, out)
    return out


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

@njit(fastmath=False, parallel=True)  # inline the installed equation source at process start
def membranes(local, decay):
    """Independent cells consume a fixed delivery, with one beat of wire transit."""
    out = np.empty((len(local), 5), dtype=np.float64)
    for i in prange(len(local)):
        phase, bias, x, incoming, drive, gate, pulse = local[i]
        due = _due(phase, drive)
        push = _excitation(pulse)
        fires = _fires(due, push)
        activation = _membrane(bias, decay, x, incoming, drive, gate)
        out[i, 0] = _next_phase(due, push, fires)
        out[i, 1] = fires
        out[i, 2] = activation
        out[i, 3] = _voltage(fires, activation, x)
        out[i, 4] = get_thread_id()
    return out
