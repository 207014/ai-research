"""Exact static certificate for THEORY §35.

Proves that the finite-resource D6-invariant HEX7 branch cannot lose its
non-rigid gap through the frozen-resource/frozen-structure position block.
No time integration, morphology run, division, learning, training, or scan.
"""
from __future__ import annotations

import json
from fractions import Fraction as Q
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "a124_hex7_no_pure_mechanical_buckling_certificate.json"


def wheel_laplacian():
    L = sp.zeros(7, 7)
    edges = [(0, k) for k in range(1, 7)] + [(k, 1 + (k % 6)) for k in range(1, 7)]
    for i, j in edges:
        L[i, i] += 1; L[j, j] += 1
        L[i, j] -= 1; L[j, i] -= 1
    return L


def main() -> int:
    available0 = Q(21, 2)
    kappa = Q(4)
    trace_cap = available0 / kappa
    active_radial_cap = trace_cap / 2
    amin = Q(1) - active_radial_cap / Q(192)

    cutoff_sq = Q(25, 16)
    material_nonedge_min_sq = Q(3) * amin * amin
    env_nonedge_min_sq = amin * amin + Q(3, 4)
    env_adjacent_sq_at_1 = Q(1, 4)

    # w=(1-16r^2/25)^2; |w'|=64r/25*(1-16r^2/25) on this interval.
    w_amin = (Q(1) - Q(16, 25) * amin * amin) ** 2
    wp_amin = Q(64, 25) * amin * (Q(1) - Q(16, 25) * amin * amin)
    derivative_turning_sq = Q(25, 48)  # |w'| decreases for r^2 > 25/48.

    L = wheel_laplacian()
    eig = L.eigenvals()
    lambda_graph_max = max(eig.keys())

    transverse_softening = Q(96) * (Q(1) - amin) / amin
    cohesive_shift_exact = Q(int(lambda_graph_max)) * transverse_softening
    cohesive_shift_coarse = Q(14, 3)

    active_local_coeff = Q(1) + Q(3) * Q(7, 50) / amin
    active_shift = Q(7) * trace_cap * active_local_coeff
    total_shift_coarse = cohesive_shift_coarse + active_shift

    alpha_square_margin = 87**2 - (24**2) * 13  # alpha_HEX7>81.
    contraction_lower = Q(81) - total_shift_coarse

    checks = {
        "initial_available_resource_is_21_over_2": available0 == Q(21, 2),
        "structure_trace_cap_is_21_over_8": trace_cap == Q(21, 8),
        "active_radial_cap_is_21_over_16": active_radial_cap == Q(21, 16),
        "radius_barrier_is_1017_over_1024": amin == Q(1017, 1024),
        "material_noncontacts_stay_outside_cutoff": material_nonedge_min_sq > cutoff_sq,
        "environment_noncontacts_stay_outside_cutoff": env_nonedge_min_sq > cutoff_sq,
        "environment_adjacent_contacts_stay_inside_cutoff": env_adjacent_sq_at_1 < cutoff_sq,
        "kernel_w_below_7_over_50": w_amin < Q(7, 50),
        "kernel_derivative_monotone_on_radius_interval": amin * amin > derivative_turning_sq,
        "kernel_abs_derivative_below_1": wp_amin < 1,
        "wheel_graph_laplacian_max_eigenvalue_is_7": lambda_graph_max == 7,
        "compression_transverse_softening_below_2_over_3": transverse_softening < Q(2, 3),
        "global_cohesive_shift_below_14_over_3": cohesive_shift_exact < cohesive_shift_coarse,
        "total_mechanical_jacobian_shift_below_31": total_shift_coarse < 31,
        "hex7_passive_gap_gt_81_exact": alpha_square_margin > 0,
        "uniform_nonrigid_contraction_margin_gt_50": contraction_lower > 50,
    }

    report = {
        "gate": "A124_HEX7_no_pure_mechanical_buckling_on_finite_resource_D6_branch",
        "scope": "static analytic bound on frozen-resource/frozen-structure position block only; no credit-feedback conclusion, morphology run, division, learning, training, or scan",
        "resource_bound": {
            "initial_available_exact": str(available0),
            "structure_trace_cap_exact": str(trace_cap),
            "active_radial_cap_exact": str(active_radial_cap),
        },
        "radius_and_support": {
            "a_min_exact": str(amin),
            "a_min_decimal": float(amin),
            "material_nonedge_min_squared": str(material_nonedge_min_sq),
            "env_nonedge_min_squared": str(env_nonedge_min_sq),
            "cutoff_squared": str(cutoff_sq),
        },
        "kernel_bounds": {
            "w_at_a_min_exact": str(w_amin),
            "w_at_a_min_decimal": float(w_amin),
            "abs_wprime_at_a_min_exact": str(wp_amin),
            "abs_wprime_at_a_min_decimal": float(wp_amin),
        },
        "mechanical_bounds": {
            "wheel_laplacian_eigenvalues": {str(k): int(v) for k, v in eig.items()},
            "compression_softening_per_edge_exact": str(transverse_softening),
            "global_cohesive_shift_exact": str(cohesive_shift_exact),
            "active_local_coefficient_bound_exact": str(active_local_coeff),
            "global_active_shift_bound_exact": str(active_shift),
            "total_shift_coarse_exact": str(total_shift_coarse),
            "total_shift_decimal": float(total_shift_coarse),
            "passive_gap_lower_used": "81",
            "uniform_contraction_lower_exact": str(contraction_lower),
            "uniform_contraction_lower_decimal": float(contraction_lower),
        },
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": all(bool(v) for v in checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
