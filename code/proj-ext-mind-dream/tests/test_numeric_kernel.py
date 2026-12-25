"""Numeric kernel gate (protocol §4:31, §11:80): compiled rows equal the reference
binary64 recursion bit for bit, contain no fused multiply-add, and hand every
out-of-band row back to the wide path."""

import random
import struct

import numpy as np
import pytest

from mind_seed import core as core_module
from mind_seed import kernel, wide
from mind_seed.core import CoreConfig, SeedCore


def _reference_rows(old, coef, incoming, phi, direct_index, direct_value):
    # The plain recursion as specified (core.propagate_plain), on Python floats.
    out = []
    for row, di, dv in zip(old, direct_index, direct_value):
        new = []
        for k in range(len(row)):
            m = coef[k] * row[k]
            for j, w in incoming[k]:
                m += w * row[j]
            d = dv if k == di else 0.0
            new.append(phi[k] * (d + m))
        out.append(new)
    return out


def _csr(incoming):
    ptr = [0]
    for edges in incoming:
        ptr.append(ptr[-1] + len(edges))
    return (np.array(ptr, dtype=np.int64),
            np.array([j for edges in incoming for j, _ in edges], dtype=np.int64),
            np.array([w for edges in incoming for _, w in edges], dtype=np.float64))


def _bits(values):
    return [struct.pack("<d", v) for v in values]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rows", [3, 700])
def test_compiled_rows_equal_the_reference_recursion_bitwise(seed, rows):
    rng = random.Random(seed)
    n = 24
    old = [[rng.choice([0.0, -0.0, rng.uniform(-1, 1) * 2.0 ** rng.randint(-200, 200)])
            for _ in range(n)] for _ in range(rows)]
    coef = [rng.uniform(-1.5, 1.5) for _ in range(n)]
    phi = [rng.choice([0.0, rng.uniform(0, 1)]) for _ in range(n)]
    incoming = [[(j, rng.uniform(-2, 2)) for j in sorted(rng.sample(range(n), rng.randint(0, 6)))]
                for _ in range(n)]
    direct_index = [rng.randrange(n) for _ in range(rows)]
    direct_value = [rng.uniform(-1, 1) for _ in range(rows)]
    ptr, src, weights = _csr(incoming)
    out, ok = kernel.propagate(np.array(old), np.array(coef), ptr, src, weights, np.array(phi),
                               np.array(direct_index, dtype=np.int64), np.array(direct_value))
    expected = _reference_rows(old, coef, incoming, phi, direct_index, direct_value)
    assert ok.all()
    for got, want in zip(out.tolist(), expected):
        assert _bits(got) == _bits(want)


def test_compiled_kernels_contain_no_fused_multiply_add():
    # Cached dispatchers cannot be inspected, so compile the same source with the
    # same options uncached and read its machine code.
    from numba import njit
    one = np.ones((2, 2))
    args = (one, np.ones(2), np.array([0, 1, 2], dtype=np.int64), np.array([1, 0], dtype=np.int64),
            np.ones(2), np.ones(2), np.zeros(2, dtype=np.int64), np.ones(2), np.empty((2, 2)))
    for source, parallel in ((kernel._propagate_serial, False), (kernel._propagate_parallel, True)):
        compiled = njit(fastmath=False, parallel=parallel)(source.py_func)
        compiled(*args)
        listings = list(compiled.inspect_asm().values())
        assert listings and all("vmulsd" in asm or "mulsd" in asm for asm in listings)
        for asm in listings:
            assert "fma" not in asm.lower()


def test_out_of_band_row_is_flagged_for_the_wide_path():
    n = 3
    old = np.array([[0.5, 0.25, 0.0], [2.0 ** -700, 0.5, 0.5], [0.5, 0.5, 2.0 ** 700]])
    ptr, src, weights = _csr([[], [(0, 1.0)], []])
    _, ok = kernel.propagate(old, np.ones(n), ptr, src, weights, np.ones(n),
                             np.zeros(3, dtype=np.int64), np.array([1.0, 1.0, 1.0]))
    assert ok.tolist() == [True, False, False]
    _, ok = kernel.propagate(old[:1], np.ones(n), ptr, src, weights, np.ones(n),
                             np.zeros(1, dtype=np.int64), np.array([5e-324]))
    assert ok.tolist() == [False]
    assert wide.E_EXP_MIN > -700 and wide.E_EXP_MAX < 700


def _python_propagate(old, coef, ptr, src, weights, phi, direct_index, direct_value):
    incoming = [[(int(src[p]), float(weights[p])) for p in range(ptr[k], ptr[k + 1])]
                for k in range(len(coef))]
    out = _reference_rows(old.tolist(), coef.tolist(), incoming, phi.tolist(),
                          direct_index.tolist(), direct_value.tolist())
    ok = np.empty(old.shape[0], dtype=np.bool_)
    kernel._rows_in_band.py_func(old, direct_value, wide.E_EXP_MIN, wide.E_EXP_MAX, ok)
    return np.array(out).reshape(old.shape), ok


def test_core_trace_trajectory_equals_the_reference_path(monkeypatch):
    def run():
        core = SeedCore(CoreConfig(initial_nodes=6, initial_edges=9, seed=3, gated_transition=True))
        cids = []
        for step in range(12):
            core.tick({"obs.signal": (-1.0) ** step * 0.7},
                      forced_actions={"act.motor": 1.0 if step % 3 else -1.0})
            core.learn({"obs.signal": 0.25 * (step % 5) - 0.5})
            cids.append(core.credit_ref.cid)
        return cids

    compiled = run()
    monkeypatch.setattr(core_module.kernel, "propagate", _python_propagate)
    assert run() == compiled
