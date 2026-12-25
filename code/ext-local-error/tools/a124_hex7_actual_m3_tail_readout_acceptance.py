"""Formula-level acceptance for THEORY §40.41 endpoint/tail readout.

This is not the final Schur sign certificate.  It checks that the structured
prefix proof state is converted to the physical (X,Y,Z,B) comparison blocks
without re-boxing the mechanical L2 certificates, and that the certified
§40.39 resolvent is applied in the registered accumulator order.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.validated_actual_m3 import (
    ActualM3PrefixProofState,
    DI,
    Q,
    actual_m3_prefix_infinite_response,
    actual_m3_prefix_step,
    actual_m3_prefix_tail_blocks,
    build_hex7_feedback_fixture,
    initial_actual_m3_prefix_proof_state,
)

REPORT = Path("reports/a124_hex7_actual_m3_tail_readout_acceptance.json")


def qstr(x: F) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def qpair(pair) -> list[str]:
    return [qstr(pair[0]), qstr(pair[1])]


def qvec(values) -> list[str]:
    return [qstr(x) for x in values]


def direct_beta_centre(proof: ActualM3PrefixProofState, group: int) -> F:
    x = [c.lo_q() for c in proof.mechanical_centres[0]]
    eta = [c.lo_q() for c in proof.mechanical_centres[group]]
    numerator = F(0)
    denominator = F(0)
    for i in range(7):
        xx, xy = x[2 * i], x[2 * i + 1]
        ex, ey = eta[2 * i], eta[2 * i + 1]
        numerator += ex * (-xy) + ey * xx
        denominator += xx * xx + xy * xy
    return numerator / denominator


def main() -> None:
    fx = build_hex7_feedback_fixture()
    proof0 = initial_actual_m3_prefix_proof_state(
        fx,
        u=DI.point(F(1, 2)),
        cos2theta=DI.point(1),
        sin2theta=DI.point(0),
    )
    block0 = actual_m3_prefix_tail_blocks(fx, proof0)
    resp0 = actual_m3_prefix_infinite_response(fx, proof0)

    beta_centre = (direct_beta_centre(proof0, 1), direct_beta_centre(proof0, 2))
    beta_contains_centre = all(
        lo <= c <= hi
        for c, (lo, hi) in zip(beta_centre, block0["beta_intervals"], strict=True)
    )
    prefix_zero = all(lo == 0 and hi == 0 for lo, hi in resp0["prefix_bounds"])

    # Synthetic structured-radius monotonicity: enlarge only the authoritative
    # three L2 radii while keeping the same state enclosure/centres.  Any tail
    # block that depends on mechanical uncertainty may widen but may not shrink.
    proof_wide = ActualM3PrefixProofState(
        state=proof0.state,
        mechanical_centres=proof0.mechanical_centres,
        mechanical_l2_radii=tuple(F(2) * r for r in proof0.mechanical_l2_radii),
    )
    block_wide = actual_m3_prefix_tail_blocks(fx, proof_wide)
    resp_wide = actual_m3_prefix_infinite_response(fx, proof_wide)
    block_monotone = all(
        block_wide[name][i] >= block0[name][i]
        for name in ("sum", "diff")
        for i in range(4)
    )
    tail_monotone = all(
        b >= a
        for a, b in zip(resp0["tail_radii"], resp_wide["tail_radii"], strict=True)
    )

    # One actual strict step verifies that the endpoint readout accepts the
    # persistent §40.37 proof-state interface, not only the initialization.
    proof1, step_info = actual_m3_prefix_step(fx, proof0, h=F(1, 128))
    block1 = actual_m3_prefix_tail_blocks(fx, proof1)
    resp1 = actual_m3_prefix_infinite_response(fx, proof1)
    one_step_inertia_positive = block1["inertia_interval"][0] > 0
    one_step_tails_nonnegative = all(x >= 0 for x in resp1["tail_radii"])

    # Independently reconstruct the four §40.39 tail rows from the public block
    # values, so accumulator ordering mistakes are caught here.
    ksum_R = (
        F(4220262000, 7191439),
        F(459410625, 7191439),
        F(2433199500, 7191439),
        F(67992772500, 7191439),
    )
    kdiff_R = (
        F(203272613433, 14382878),
        F(26339970327, 28765756),
        F(84812907249, 7191439),
        F(3909901016625, 28765756),
    )
    wcoeff = (
        F(41029360485, 28765756),
        F(39303415125, 28765756),
        F(3849054104531, 115063024),
        F(3836397171891, 115063024),
    )

    def dot(a, b):
        return sum((x * y for x, y in zip(a, b, strict=True)), F(0))

    zsum = block1["sum"]
    zdiff = block1["diff"]
    w = block1["w_upper"]
    independent_tails = (
        dot(ksum_R, zsum) + wcoeff[0] * w,
        dot(ksum_R, zdiff) + wcoeff[1] * w,
        dot(kdiff_R, zsum) + wcoeff[2] * w,
        dot(kdiff_R, zdiff) + wcoeff[3] * w,
    )
    tail_order_identity = independent_tails == resp1["tail_radii"]

    passed = all((
        block0["inertia_interval"][0] > 0,
        beta_contains_centre,
        prefix_zero,
        block_monotone,
        tail_monotone,
        one_step_inertia_positive,
        one_step_tails_nonnegative,
        tail_order_identity,
    ))

    payload = {
        "gate": "A124_actual_m3_tail_readout_formula_identity",
        "proof_status": "PASSED" if passed else "FAILED",
        "scope": (
            "THEORY §40.41 structured endpoint -> physical (X,Y,Z,B) -> §40.39 "
            "tail identity only; not descriptor integration and not final Schur sign"
        ),
        "initial": {
            "inertia_interval": qpair(block0["inertia_interval"]),
            "sum_block": qvec(block0["sum"]),
            "diff_block": qvec(block0["diff"]),
            "beta_intervals": [qpair(x) for x in block0["beta_intervals"]],
            "direct_beta_centres": qvec(beta_centre),
            "beta_intervals_contain_direct_centres": beta_contains_centre,
            "prefix_accumulators_exact_zero": prefix_zero,
        },
        "structured_radius_monotonicity": {
            "block_bounds_do_not_shrink": block_monotone,
            "tail_radii_do_not_shrink": tail_monotone,
        },
        "one_strict_step": {
            "h": "1/128",
            "tube_iterations": step_info["tube_iterations"],
            "mechanical_endpoint_radii": qvec(step_info["mechanical_endpoint_radii"]),
            "inertia_interval": qpair(block1["inertia_interval"]),
            "inertia_strictly_positive": one_step_inertia_positive,
            "sum_block": qvec(block1["sum"]),
            "diff_block": qvec(block1["diff"]),
            "tail_radii_A00_A01_A10_A11": qvec(resp1["tail_radii"]),
            "tail_radii_nonnegative": one_step_tails_nonnegative,
            "independent_tail_order_identity": tail_order_identity,
        },
        "uses_authoritative_mechanical_l2_certificate": True,
        "uses_101d_max_radius_for_tail": False,
        "passed": passed,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    print(json.dumps({"report": str(REPORT), "sha256": digest, **payload}, indent=2, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
