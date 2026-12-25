"""Wide-number arithmetic for the seed learning law.

A wide value is a pair (m, e) meaning m * 2**e, with 0.5 <= |m| < 1, or the
canonical zero (0.0, 0). Every operation is correctly rounded to 53 bits
(round half to even), exactly like IEEE-754 binary64 but without overflow or
underflow. A plain-float fast kernel is valid only where it is bit-identical
to these operations (see fast_path_ok).

This is the numeric range of the RTRL eligibility traces, not a persistence
or proof layer. Plain binary64 overflows to inf when a trace reaches about
2**1024; the wide form keeps the same 53-bit precision with a wider exponent.
"""

from __future__ import annotations

import math

# Exponent capacity is a stop boundary, not a capability ceiling.
# Exhausting it pauses the subject; a trace is never truncated.
EXP_LIMIT = 2 ** 62
ZERO = (0.0, 0)

# Fast-path bands are frexp exponents of stored cells/coefficients.
# With |E| < 2**640 (E >= 2**-640 when nonzero), 2**-256 <= |coefficient| < 2**256
# and |phi'| >= 2**-64, every product is in [2**-896, 2**896), so every term and
# every rounded partial sum is a multiple of 2**-948 (hence zero or normal) below
# 2**959, and the final multiply by phi' gives zero or a value in [2**-1012, 2**959)
# -- all inside binary64's normal range. The direct sensitivity is one more term
# (coefficient 1, frexp exponent 1, inside the coefficient band) and obeys the same
# E band. One binary64 rounding per operation therefore equals the wide kernel's
# rounding bit for bit. fast_path_ok() checks exactly these bands at runtime.
E_EXP_MIN, E_EXP_MAX = -639, 640
C_EXP_MIN, C_EXP_MAX = -255, 256
PHI_EXP_MIN = -63
TERMS_EXP_MAX = 63
F64_NORMAL_MIN, F64_NORMAL_MAX = -1021, 1024


class CreditExponentExhausted(ArithmeticError):
    """A trace exponent left +-2**62; the subject must pause instead of clipping."""


def norm(x: float, e: int = 0) -> tuple[float, int]:
    if x == 0.0:
        return ZERO
    m, k = math.frexp(x)
    e2 = e + k
    if not -EXP_LIMIT <= e2 <= EXP_LIMIT:
        raise CreditExponentExhausted(e2)
    return (m, e2)


def from_float(x: float) -> tuple[float, int]:
    if not math.isfinite(x):
        raise ValueError("wide values must be finite")
    return norm(x)


def mul(a: tuple[float, int], s: float) -> tuple[float, int]:
    """a * s for a wide a and a finite float s."""
    m, e = a
    if m == 0.0 or s == 0.0:
        return ZERO
    ms, es = math.frexp(s)
    # |m * ms| lies in [0.25, 1): one correct rounding, never subnormal.
    return norm(m * ms, e + es)


def mulw(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    """a * b for two wide values (one correctly rounded product)."""
    ma, ea = a
    mb, eb = b
    if ma == 0.0 or mb == 0.0:
        return ZERO
    return norm(ma * mb, ea + eb)


def add(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    ma, ea = a
    mb, eb = b
    if ma == 0.0:
        return b
    if mb == 0.0:
        return a
    if ea < eb:
        ma, ea, mb, eb = mb, eb, ma, ea
    d = eb - ea
    if d < -1021:
        # |b| < 2**-1021 * |a| is far below half an ulp of a in every binade.
        return (ma, ea)
    # ldexp is exact here, so this single addition is the correctly rounded sum.
    return norm(ma + math.ldexp(mb, d), ea)


def square(a: tuple[float, int]) -> tuple[float, int]:
    m, e = a
    if m == 0.0:
        return ZERO
    return norm(m * m, 2 * e)


def sqrt(a: tuple[float, int]) -> tuple[float, int]:
    m, e = a
    if m < 0.0:
        raise ValueError("square root of a negative wide value")
    if m == 0.0:
        return ZERO
    if e % 2:
        m, e = m * 2.0, e - 1
    return norm(math.sqrt(m), e // 2)


def div(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    ma, ea = a
    mb, eb = b
    if mb == 0.0:
        raise ZeroDivisionError("wide division by zero")
    if ma == 0.0:
        return ZERO
    return norm(ma / mb, ea - eb)


def le_nonnegative(a: tuple[float, int], b: tuple[float, int]) -> bool:
    """a <= b for two nonnegative wide values."""
    ma, ea = a
    mb, eb = b
    if ma == 0.0:
        return True
    if mb == 0.0:
        return False
    return (ea, ma) <= (eb, mb)


def to_float(a: tuple[float, int]) -> float:
    """Round to binary64 with gradual underflow; beyond binary64 range is a caller error."""
    m, e = a
    if m == 0.0:
        return 0.0
    if e > 1024:
        raise OverflowError("wide value exceeds binary64")
    return math.ldexp(m, e)


def exponent_band(values) -> tuple[int, int] | None:
    """(min, max) frexp exponent over the nonzero floats, or None if all are zero."""
    nonzero = [abs(v) for v in values if v]
    if not nonzero:
        return None
    return math.frexp(min(nonzero))[1], math.frexp(max(nonzero))[1]


def band_of(pairs) -> tuple[int, int] | None:
    """(min, max) exponent over the nonzero wide values of an iterable."""
    exps = [e for m, e in pairs if m != 0.0]
    if not exps:
        return None
    return min(exps), max(exps)


def cell(value) -> tuple[float, int]:
    """Wide form of one stored cell: a finite float or an explicit (mantissa, exponent).

    A pair must carry a finite mantissa and an integer exponent (no NaN/Inf).
    """
    if isinstance(value, tuple):
        m, e = value
        if not math.isfinite(m) or type(e) is not int:
            raise ValueError("wide cell must be a finite mantissa and an integer exponent")
        if m == 0.0:
            return ZERO
        return norm(m, e)
    return from_float(value)


def fast_path_ok(row_band, coefficient_band, phi_min_exponent, node_count) -> bool:
    """True when the plain binary64 kernel is provably bit-identical for this row.

    row_band must cover every stored cell AND the direct sensitivity term of the
    row. The bands are the derived bounds stated at the top of this module; inside
    them every product, partial sum and final phi' multiply is zero or a normal
    binary64 value, so each binary64 rounding equals the wide rounding. The per-term
    bands already imply the combined range (640+256+63 <= 1023 and
    -639-255-63 >= -1021), so no separate combined test is needed.
    """
    if node_count >= 1 << TERMS_EXP_MAX:
        return False
    if row_band is not None and (row_band[0] < E_EXP_MIN or row_band[1] > E_EXP_MAX):
        return False
    if coefficient_band is not None and (
            coefficient_band[0] < C_EXP_MIN or coefficient_band[1] > C_EXP_MAX):
        return False
    return phi_min_exponent >= PHI_EXP_MIN


def float_in_band(x: float, low: int, high: int) -> bool:
    if x == 0.0:
        return True
    if not math.isfinite(x):
        return False
    return low <= math.frexp(x)[1] <= high
