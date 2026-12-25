"""Numeric-kernel gates: wide (mantissa, exponent) credit arithmetic and codecs.

These are the falsifiable cheap gates for the numeric soil (protocol §4/§5):
every wide operation is correctly rounded to 53 bits exactly like binary64 but
without overflow or underflow, the fast plain-float path is used only where it
is provably bit-identical, and a chunk re-encodes losslessly between codecs.
The exact-rational oracle here is a test oracle, not a second implementation.
"""

import math
from fractions import Fraction

import pytest

from mind_seed import wide


def _exact(value):
    """Exact rational of a wide value."""
    m, e = value
    return Fraction(m) * (Fraction(2) ** e)


def _round53(value):
    """Correctly rounded (RNE) wide pair of an exact nonzero Fraction.

    Independent oracle built on integer bit arithmetic only, so it never goes
    through binary64 (which would overflow exactly where the wide kernel must
    not).
    """
    if value == 0:
        return wide.ZERO
    sign = -1 if value < 0 else 1
    value = abs(value)
    num, den = value.numerator, value.denominator
    e = num.bit_length() - den.bit_length()
    if Fraction(2) ** e > value:
        e -= 1
    elif Fraction(2) ** (e + 1) <= value:
        e += 1
    scaled = value / (Fraction(2) ** e)          # exactly in [1, 2)
    q, r = divmod(scaled * (1 << 52), 1)
    q = int(q)
    two_r = 2 * r
    if two_r > 1 or (two_r == 1 and q % 2 == 1):
        q += 1
    # value = (q / 2**53) * 2**(e+1); q == 2**53 is the exact rounded-up 2.
    if q == 1 << 53:
        return wide.norm(sign * 1.0, e + 1)
    m = Fraction(q, 1 << 53)                      # exactly in [0.5, 1)
    return wide.norm(sign * float(m), e + 1)


def test_add_and_mul_are_correctly_rounded_against_exact_oracle():
    cases = [
        ((0.5, 0), (0.5, 0)), ((0.5, 0), (0.5, -2000)),
        ((0.75, 1024), (0.5, 1023)), ((0.5, -1000), (0.5, -2048)),
        ((0.9999999999999999, 0), (0.5, -53)), ((0.5, 0), (0.5, -54)),
        ((0.6, 500), (0.7, 501)), ((0.5, -639), (0.5, 640)),
    ]
    for a, b in cases:
        assert wide.add(a, b) == _round53(_exact(a) + _exact(b)), (a, b)
        assert wide.add(b, a) == wide.add(a, b)
    products = [((0.5, 0), 3.0), ((0.75, 1024), 2.0), ((0.5, -639), 0.5),
                ((0.6, 900), -1.5), ((0.5, 0), 0.0)]
    for a, s in products:
        assert wide.mul(a, s) == _round53(_exact(a) * Fraction(s)), (a, s)
        assert wide.mul(a, s) == wide.mul(wide.norm(-a[0], a[1]), -s)


def test_zero_is_canonical_and_add_is_exact_on_wide_cancellation():
    assert wide.add((0.5, 1000), (0.5, 1000)) == (0.5, 1001)
    assert wide.add((0.5, 1000), wide.norm(-0.5, 1000)) == wide.ZERO
    assert wide.mul(wide.ZERO, 1e300) == wide.ZERO
    assert wide.mul((0.5, 0), 0.0) == wide.ZERO


def test_eligibility_recursion_stays_finite_where_plain_float_overflows():
    """E_{t+1} = 1 + 2*E_t has exact solution 2**(t+1) - 1.

    At t=1023 the exact value is 2**1024 - 1, which is larger than the largest
    finite binary64; the plain recursion has already overflowed to inf, the wide
    recursion is still finite and correctly rounded. This is the concrete case
    that forbids a fixed f64 credit kernel.
    """
    steps = 1024
    plain = 1.0
    value = wide.norm(1.0)
    for _ in range(steps):
        value = wide.add(wide.mul(value, 2.0), wide.norm(1.0))
        plain = 1.0 + 2.0 * plain
    exact = Fraction(2) ** (steps + 1) - 1
    assert _exact(value) == _exact(_round53(exact))
    # 2**1025 - 1 needs 1025 significand bits: rounding to 53 carries all the
    # way into (0.5, 1026). The value is finite and exact to the kernel's
    # declared precision -- still beyond binary64.
    assert value == (0.5, 1026)
    assert math.isinf(plain)
    with pytest.raises(OverflowError):
        wide.to_float(value)
    # Exponent capacity is far above this: the same recursion in wide survives
    # to step 4096 with an exponent of 4097 and stays exactly representable.
    for _ in range(4096 - steps):
        value = wide.add(wide.mul(value, 2.0), wide.norm(1.0))
    # 2**4097 - 1 rounds up to exactly 2**4097 = (0.5, 4098).
    assert value == (0.5, 4098)


def test_plain_float_is_bit_identical_inside_the_derived_band():
    """Inside the fast-path band plain binary64 equals the wide kernel bit for bit."""
    coefficients = [0.0, 0.5, -1.25, 3.0, 2.0 ** -200, -(2.0 ** 200)]
    cells = [(0.5, -600), (0.75, 100), (0.5, 0), (0.9999999999999999, 500),
             (0.6, -300), (0.5, 639)]
    for cell in cells:
        for coefficient in coefficients:
            assert wide.mul(cell, coefficient)[0:2] == wide.norm(
                wide.to_float(cell) * coefficient)
            # frexp-exponent and mantissa of the plain product match the wide one
            assert wide.to_float(wide.mul(cell, coefficient)) == wide.to_float(cell) * coefficient
    # Outside the band the plain product is a different number, so no fixed
    # f64 band can be assumed: 2**-1080 * 2**-100 underflows to subnormal/zero
    # in plain binary64 while the wide product keeps all 53 bits.
    exact = Fraction(2) ** -1080 * Fraction(2) ** -560
    assert wide.mul((0.5, -1079), 2.0 ** -560) == _round53(exact)
    assert wide.to_float(wide.mul((0.5, -1079), 2.0 ** -560)) == 0.0
    assert _exact(wide.mul((0.5, -1079), 2.0 ** -560)) == _exact(_round53(exact))


def test_fast_path_criterion_is_derived_and_each_clause_is_necessary():
    """The fast path is admitted by per-term bands, and each clause has a counterexample."""
    ok = wide.fast_path_ok
    assert ok((-639, 640), (-255, 256), -63, 512)
    assert ok(None, None, -63, 4)
    # Row exponent one over the bound.
    assert not ok((-639, 641), (-255, 256), -63, 512)
    assert not ok((-640, 640), (-255, 256), -63, 512)
    # Coefficient exponent one over either bound.
    assert not ok((-639, 640), (-255, 257), -63, 512)
    assert not ok((-639, 640), (-256, 256), -63, 512)
    # phi' floor.
    assert not ok((-639, 640), (-255, 256), -64, 512)
    # The per-term bands imply the combined range: 640+256+63 = 959 stays under
    # 1024 and -639-255-63 = -957 stays above the normal minimum -1021.
    assert 640 + 256 + wide.TERMS_EXP_MAX < wide.F64_NORMAL_MAX
    assert -639 - 255 + wide.PHI_EXP_MIN > wide.F64_NORMAL_MIN


def test_wide_cell_rejects_non_finite_pairs():
    for bad in ((float("inf"), 3), (float("nan"), 0), (0.5, 1.0), (0.5, True)):
        with pytest.raises(ValueError):
            wide.cell(bad)
    assert wide.cell((0.0, 7)) == wide.ZERO


def _trace_cids(steps=4, seed=11):
    from mind_seed.core import CoreConfig, SeedCore
    core = SeedCore(CoreConfig(seed=seed, initial_nodes=5, initial_edges=7, exploration=0.0),
                    prediction_channels=("obs.a", "obs.b"), action_channels=("act.m",))
    cids = []
    for step in range(steps):
        observations = {"obs.a": 0.4 - 0.1 * step, "obs.b": -0.3 + 0.2 * step}
        core.tick(observations, forced_actions={"act.m": 0.6})
        core.learn({"obs.a": 0.2, "obs.b": -0.1}, update=True)
        cids.append(core.credit_ref.cid)
    return cids


def test_plain_rows_equal_forced_wide_rows_bit_for_bit(monkeypatch):
    """Two independent kernels, one life: the in-band plain recursion and the wide
    kernel must publish byte-identical trace anchors (same CID) at every step."""
    real = wide.fast_path_ok
    admitted = []

    def counting(*args):
        result = real(*args)
        admitted.append(result)
        return result

    monkeypatch.setattr(wide, "fast_path_ok", counting)
    plain = _trace_cids()
    assert admitted and all(admitted)          # this life really ran the plain kernel
    monkeypatch.setattr(wide, "fast_path_ok", lambda *args: False)
    assert _trace_cids() == plain


def test_subnormal_direct_term_routes_the_row_to_wide():
    """o = 2**-1074 enters the input trace as phi'*o; plain binary64 would round the
    product onto the subnormal grid, the kernel keeps 53 bits."""
    from mind_seed.core import CoreConfig, SeedCore
    core = SeedCore(CoreConfig(seed=5, initial_nodes=3, initial_edges=0, exploration=0.0),
                    prediction_channels=("obs.signal",), action_channels=("act.m",))
    tiny = 2.0 ** -1074
    core.tick({"obs.signal": tiny}, forced_actions={"act.m": 0.0})
    rows = core.credit_ref.rows("input", "obs.signal")
    for i, node in enumerate(core.nodes):
        phi = 1.0 - node.state ** 2
        assert phi != 1.0
        expected = _round53(Fraction(phi) * Fraction(2) ** -1074)
        assert wide.cell(rows[i][i]) == expected, i
        # The plain product is a different (coarser) number.
        assert _exact(wide.from_float(phi * tiny)) != _exact(expected)


def test_wide_row_accumulates_in_the_declared_order():
    """Three incoming edges spanning 200 binades; the sum order is fixed:
    (kappa+gate)*E[k], then incoming sources in ascending index, then direct.

    Terms 2**-700 + 2**-753 + 2**-753 + 2**-900 sum to 2**-700 in that order (two
    exact ties to even), but to 2**-700 * (1 + 2**-52) if the small terms were
    added first, so the literal below pins the order."""
    from mind_seed.core import CoreConfig, Edge, SeedCore
    core = SeedCore(CoreConfig(seed=1, initial_nodes=4, initial_edges=0, state_decay=0.5,
                               exploration=0.0),
                    prediction_channels=("obs.signal",), action_channels=("act.m",))
    core.edges = [Edge(source, 0, 1.0, uid=core._alloc_uid()) for source in (1, 2, 3)]
    for node in core.nodes:
        node.state = 0.0                       # phi' = 1 exactly
    core.default_nodes = [True] * 4
    core.previous_state = [0.0] * 4
    zero = [[0.0] * 4 for _ in range(4)]
    designed = [2.0 ** -699, 2.0 ** -753, 2.0 ** -753, 2.0 ** -900]
    core.credit_ref = core._publish_credit({
        "edge": [[0.0] * 4 for _ in core.edges],
        "bias": [[0.0] * 4, [0.0] * 4, [0.0] * 4, designed],
        "input": {"obs.signal": zero}, "gate": {"obs.signal": zero}})
    core._advance_edge_eligibility({"obs.signal": 0.0})
    row = [wide.cell(v) for v in core.credit_ref.rows("bias")[3]]
    assert row[0] == (0.5, -699)
    small_first = _round53(Fraction(2) ** -700 + _exact(_round53(Fraction(2) ** -752)))
    assert small_first == (0.5 + 2.0 ** -53, -699) != row[0]
    # Column 3 carries the bias direct term 1: 2**-901 + 1 rounds to 1.
    assert row[3] == (0.5, 1)


def test_out_of_band_coefficient_actually_diverges_from_plain_float():
    """Concrete counterexample: 2^641 * 2^600 overflows binary64 but not the kernel."""
    row = [2.0 ** 641, 0.0]
    weight = 2.0 ** 600
    plain = (0.85 + 0.0) * row[0] + weight * row[0]
    assert math.isinf(plain)
    wide_value = wide.add(wide.mul(wide.from_float(row[0]), 0.85),
                          wide.mul(wide.from_float(row[0]), weight))
    assert wide_value[1] == 1242
    # Underflow side: 2^-639 * 2^-400 = 2^-1039 is subnormal in binary64 but
    # keeps all 53 significand bits in wide.
    row = [0.6 * 2.0 ** -639, 0.0]
    plain = 2.0 ** -400 * row[0]
    assert 0.0 < plain < 2.0 ** -1022
    kept = wide.mul(wide.from_float(row[0]), 2.0 ** -400)
    assert kept == (0.6, -1039)
    # phi' floor: 2^-70 applied to a 2^-1000 sum is subnormal in binary64.
    assert (2.0 ** -70) * (2.0 ** -1000) < 2.0 ** -1022
    # frexp(2**-70) = (0.5, -69), frexp(2**-1000) = (0.5, -999): the product is
    # 0.25 * 2**-1068 = (0.5, -1069), with all 53 significand bits intact.
    assert wide.mulw(wide.from_float(2.0 ** -70),
                     wide.from_float(2.0 ** -1000)) == (0.5, -1069)
    assert wide.float_in_band(0.0, -639, 640)
    assert wide.float_in_band(2.0 ** 640, -639, 640) is False
    assert wide.float_in_band(2.0 ** 639, -639, 640)
    assert wide.float_in_band(float("inf"), -639, 640) is False
    assert wide.exponent_band([0.0, 0.0]) is None
    assert wide.exponent_band([2.0 ** -300, 2.0 ** 100]) == (-299, 101)


def _families(value, n=2, edge_count=1):
    return {"edge": [[value, value]],
            "bias": [[0.0] * n for _ in range(n)],
            "input": {"c": [[0.0] * n for _ in range(n)]},
            "gate": {}}


def test_out_of_band_row_forces_w64_codec_and_round_trips_exactly():
    from mind_seed.credit import CODEC_W64, NUMERIC_KERNEL, CreditStore
    store = CreditStore()
    # 2**-2000 is representable in wide but not in binary64: the chunk must
    # choose the W64 codec and the decoded cell must equal the source exactly.
    families = _families((0.5, -2000))
    ref = store.publish(families, n=2, edge_count=1, input_channels=("c",),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    assert ref["kernel"] == NUMERIC_KERNEL
    assert ref["segments"]["codecs"] == [CODEC_W64]
    assert ref["segments"]["bands"] == [[-2000, -2000]]
    row = ref.rows("edge")[0]
    assert (row[0][0], row[0][1]) == (0.5, -2000)
    # 1 edge row + 2 bias rows + 2 input rows = 5 rows of width 2 = 10 cells.
    assert ref["segments"]["bytes"] == 1 + 5 * 2 * 16


def test_in_range_wide_row_uses_f64_codec_and_keeps_bit_exact_value():
    from mind_seed.credit import CODEC_F64, CreditStore
    store = CreditStore()
    families = _families((0.75, -100))
    ref = store.publish(families, n=2, edge_count=1, input_channels=("c",),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    assert ref["segments"]["codecs"] == [CODEC_F64]
    row = ref.rows("edge")[0]
    assert list(row)[0] == math.ldexp(0.75, -100)
    assert math.ldexp(0.75, -100) == 0.75 * 2.0 ** -100


def test_durable_round_trip_preserves_w64_payload_and_descriptor(tmp_path):
    from mind_seed.checkpoint import CheckpointStore
    from mind_seed.credit import CreditLimits, CreditStore
    store = CreditStore()
    store.limits = CreditLimits()
    checkpoints = CheckpointStore(tmp_path)
    store.register_durable(checkpoints)
    ref = store.publish(_families((0.5, 5000)), n=2, edge_count=1,
                        input_channels=("c",), gate_channels=(), terminal_clock=7,
                        edge_uids=[0], node_uids=[0, 1])
    store.persist(ref)
    other = CreditStore()
    other.register_durable(CheckpointStore(tmp_path))
    restored = other.resolve(dict(ref))
    assert restored.cid == ref.cid
    row = restored.rows("edge")[0]
    assert (row[0][0], row[0][1]) == (0.5, 5000)
    assert restored["segments"]["codecs"] == ref["segments"]["codecs"]
    assert restored["segments"]["bands"] == ref["segments"]["bands"]


def test_legacy_f64_anchor_still_resolves():
    from mind_seed.credit import LEGACY_KERNEL, CreditStore
    store = CreditStore()
    ref = store.publish(_families(0.5), n=2, edge_count=1,
                        input_channels=("c",), gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    descriptor = dict(ref)
    descriptor["kernel"] = LEGACY_KERNEL
    legacy = store.resolve(descriptor)
    assert legacy.cid == ref.cid
    assert list(legacy.rows("edge")[0]) == [0.5, 0.5]


def test_descriptor_validation_rejects_missing_codecs_or_unknown_kernel():
    from mind_seed.credit import KNOWN_KERNELS, LEGACY_KERNEL, NUMERIC_KERNEL, CreditStore
    store = CreditStore()
    ref = store.publish(_families(0.25), n=2, edge_count=1,
                        input_channels=("c",), gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    broken = dict(ref)
    broken["segments"] = {k: v for k, v in ref["segments"].items() if k != "codecs"}
    with pytest.raises(ValueError, match="codecs"):
        store.resolve(broken)
    unknown = dict(ref)
    unknown["kernel"] = "rtrl-f32-le-v1"
    with pytest.raises(ValueError, match="kernel"):
        store.resolve(unknown)
    assert set(KNOWN_KERNELS) == {NUMERIC_KERNEL, LEGACY_KERNEL}


def test_layout_bytes_is_worst_case_for_every_codec_choice(tmp_path):
    """A worst-case payload must be at least every actual encoding's byte length."""
    from mind_seed.credit import CreditStore, layout_bytes, stage_bytes
    n, edge_count = 3, 2
    bound = layout_bytes(n=n, edge_count=edge_count, input_channels=("a", "b"),
                         gate_channels=("g",))
    store = CreditStore()
    for cells in (0.5, (0.5, 3000)):
        families = {
            "edge": [[cells, 0.0, 0.0] for _ in range(edge_count)],
            "bias": [[cells, 0.0, 0.0] for _ in range(n)],
            "input": {c: [[cells, 0.0, 0.0] for _ in range(n)] for c in ("a", "b")},
            "gate": {"g": [[cells, 0.0, 0.0] for _ in range(n)]},
        }
        ref = store.publish(families, n=n, edge_count=edge_count,
                            input_channels=("a", "b"), gate_channels=("g",),
                            terminal_clock=1, edge_uids=list(range(edge_count)),
                            node_uids=list(range(n)))
        assert ref["segments"]["bytes"] <= bound
    assert stage_bytes(bound) >= bound // 16