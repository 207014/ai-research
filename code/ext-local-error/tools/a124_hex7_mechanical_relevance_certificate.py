"""Exact THEORY §34 HEX7 mechanical-relevance certificate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT = ROOT / "reports" / "a124_hex7_mechanical_relevance_certificate.json"
I = sp.I
SQRT3 = sp.sqrt(3)
Q = sp.Rational


def hex7_rigidity():
    p = [(Q(0), Q(0)), (Q(1), Q(0)), (Q(1, 2), SQRT3 / 2),
         (-Q(1, 2), SQRT3 / 2), (-Q(1), Q(0)),
         (-Q(1, 2), -SQRT3 / 2), (Q(1, 2), -SQRT3 / 2)]
    edges = [(0, k) for k in range(1, 7)] + [(k, 1 + (k % 6)) for k in range(1, 7)]
    R = sp.zeros(12, 14)
    for row, (a, b) in enumerate(edges):
        d = sp.Matrix([p[b][0] - p[a][0], p[b][1] - p[a][1]])
        if sp.simplify(d.dot(d)) != 1:
            raise AssertionError("HEX7 edge is not unit length")
        R[row, 2*a] = -d[0]; R[row, 2*a+1] = -d[1]
        R[row, 2*b] =  d[0]; R[row, 2*b+1] =  d[1]
    return R


def boundary_map(z):
    a = sp.simplify((1 + z) / 4)
    b = sp.simplify(SQRT3 * (z - 1) / 2)
    return sp.Matrix([[1, 0, 0], [a, 3*a, b]])


def m2_full_map(z):
    a = sp.simplify((1 + z) / 4)
    b = sp.simplify(SQRT3 * (z - 1) / 2)
    return sp.Matrix([[1, 0, 0, 1], [a, 3*a, b, 0]])


def zero_matrix(x):
    return all(sp.simplify(v) == 0 for v in x)


def main() -> int:
    z1 = Q(1, 2) + I*SQRT3/2
    z2 = -Q(1, 2) + I*SQRT3/2
    z3 = -sp.Integer(1)
    B1, B2b, B2, B3 = boundary_map(z1), boundary_map(z2), m2_full_map(z2), boundary_map(z3)
    k1 = sp.Matrix([0, -Q(2, 3)*I, 1])
    k2a = sp.Matrix([0, -2*I, 1, 0])
    k2b = sp.Matrix([1, -Q(1, 3), 0, -1])
    k3 = sp.Matrix([0, 1, 0])

    R = hex7_rigidity()
    self_basis = R.T.nullspace()
    self_stress = sp.Matrix([sp.simplify(x) for x in self_basis[0]])
    expected_self = sp.Matrix([-1]*6 + [1]*6)
    self_ratio = sp.simplify(self_stress[0] / expected_self[0])
    sums = {"m1": sp.simplify(sum(z1**k for k in range(6))),
            "m2": sp.simplify(sum(z2**k for k in range(6))),
            "m3": sp.simplify(sum(z3**k for k in range(6)))}

    checks = {
        "rigidity_rank_11": bool(R.rank() == 11),
        "only_one_self_stress": bool(len(self_basis) == 1),
        "self_stress_is_uniform_m0": bool(zero_matrix(self_stress-self_ratio*expected_self)),
        "m1_rank_2": bool(B1.rank() == 2),
        "m1_kernel_dimension_1": bool(3-B1.rank() == 1),
        "m1_kernel_generator_exact": bool(zero_matrix(B1*k1)),
        "m2_boundary_rank_2": bool(B2b.rank() == 2),
        "m2_full_rank_2": bool(B2.rank() == 2),
        "m2_full_kernel_dimension_2": bool(4-B2.rank() == 2),
        "m2_shear_kernel_exact": bool(zero_matrix(B2*k2a)),
        "m2_center_boundary_cancel_kernel_exact": bool(zero_matrix(B2*k2b)),
        "m3_rank_2": bool(B3.rank() == 2),
        "m3_kernel_dimension_1": bool(3-B3.rank() == 1),
        "m3_tangential_kernel_exact": bool(zero_matrix(B3*k3)),
        "all_m_gt_0_fourier_orbit_sums_zero": bool(all(v == 0 for v in sums.values())),
    }
    report = {
        "gate": "A124_HEX7_D6_full_signed_mechanical_relevance",
        "scope": "exact static D6/rigidity algebra only; no feedback/morphology/division/training/scan",
        "sector_dimensions": {"m1_structure_complex": 3, "m2_structure_complex_with_center": 4,
                              "m3_structure_real": 3, "mechanical_image_rank_each": 2},
        "maps": {"m1": [[str(sp.simplify(x)) for x in B1.row(r)] for r in range(2)],
                 "m2": [[str(sp.simplify(x)) for x in B2.row(r)] for r in range(2)],
                 "m3": [[str(sp.simplify(x)) for x in B3.row(r)] for r in range(2)]},
        "mechanically_invisible_kernels": {"m1": [str(x) for x in k1],
                                            "m2": [[str(x) for x in k2a], [str(x) for x in k2b]],
                                            "m3": [str(x) for x in k3]},
        "rigidity": {"rank": R.rank(), "self_stress_dimension": len(self_basis),
                     "self_stress_spokes_then_rims": [str(x) for x in self_stress],
                     "fourier_orbit_sums": {k: str(v) for k, v in sums.items()},
                     "consequence": "m>0 nonzero edge tension cannot be the unique m0 self-stress; it produces non-rigid force/strain"},
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
