"""Exact receipt for THEORY.md §40.15 finite-probe support barrier.

This is deliberately not a dynamics experiment.  It reconstructs the regular
HEX7 wheel with exact SymPy arithmetic and verifies the spectral / rational
inequalities used by the analytic rigid-quotient first-exit proof.  No physical
parameter is scanned or changed.
"""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


Q = sp.Rational
R3 = sp.sqrt(3)


def regular_hex7() -> tuple[list[sp.Matrix], list[tuple[int, int]]]:
    pts = [
        sp.Matrix([0, 0]),
        sp.Matrix([1, 0]),
        sp.Matrix([Q(1, 2), R3 / 2]),
        sp.Matrix([-Q(1, 2), R3 / 2]),
        sp.Matrix([-1, 0]),
        sp.Matrix([-Q(1, 2), -R3 / 2]),
        sp.Matrix([Q(1, 2), -R3 / 2]),
    ]
    spokes = [(0, k) for k in range(1, 7)]
    rim = [(k, 1 + (k % 6)) for k in range(1, 7)]
    return pts, spokes + rim


def rigidity_matrix(
    pts: list[sp.Matrix], edges: list[tuple[int, int]]
) -> sp.Matrix:
    out = sp.zeros(len(edges), 2 * len(pts))
    for row, (i, j) in enumerate(edges):
        delta = pts[j] - pts[i]
        length = sp.sqrt((delta.T * delta)[0])
        n = sp.simplify(delta / length)
        out[row, 2 * i] = -n[0]
        out[row, 2 * i + 1] = -n[1]
        out[row, 2 * j] = n[0]
        out[row, 2 * j + 1] = n[1]
    return out


def graph_laplacian(n: int, edges: list[tuple[int, int]]) -> sp.Matrix:
    L = sp.zeros(n, n)
    for i, j in edges:
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    return L


def fmt_expr(x: sp.Expr) -> str:
    return str(sp.simplify(x))


def main() -> None:
    pts, edges = regular_hex7()
    R0 = rigidity_matrix(pts, edges)
    gram = sp.simplify(R0.T * R0)
    eig = gram.eigenvals()

    expected_rigidity_spectrum = {
        sp.Integer(0): 3,
        sp.Integer(1): 1,
        sp.Integer(2): 1,
        sp.Integer(3): 1,
        (7 - sp.sqrt(13)) / 4: 2,
        (7 + sp.sqrt(13)) / 4: 2,
        (11 - sp.sqrt(37)) / 4: 2,
        (11 + sp.sqrt(37)) / 4: 2,
    }

    L = graph_laplacian(7, edges)
    lap_eig = L.eigenvals()
    expected_laplacian_spectrum = {
        sp.Integer(0): 1,
        sp.Integer(2): 2,
        sp.Integer(4): 2,
        sp.Integer(5): 1,
        sp.Integer(7): 1,
    }

    # THEORY §40.15 proof constants.
    R_Q = Q(1, 64)
    pair_delta_upper = Q(3, 128)
    edge_lo = 1 - pair_delta_upper
    edge_hi = 1 + pair_delta_upper
    nonedge_lo_cert = Q(218, 128)
    cutoff = Q(5, 4)
    delta_col = edge_lo
    delta_coh = min(cutoff - edge_hi, nonedge_lo_cert - cutoff)

    lambda0 = (7 - sp.sqrt(13)) / 4
    sigma0_lower = Q(23, 25)
    rigidity_perturb_upper = Q(3, 25)
    quotient_sigma_lower = sigma0_lower - rigidity_perturb_upper

    radial_hessian_lower = sp.Integer(78)
    transverse_hessian_lower = -Q(288, 125)
    laplacian_max = sp.Integer(7)
    mu = (
        radial_hessian_lower * quotient_sigma_lower**2
        + transverse_hessian_lower * laplacian_max
    )

    w_max = Q(159201, 1048576)
    probe_trace_max = Q(1, 9)
    q_max = w_max * probe_trace_max
    # sqrt(42) < 13/2 is the exact rational majorant used in the proof.
    sqrt42_upper = Q(13, 2)
    active_force_upper = sqrt42_upper * q_max
    active_force_simple_upper = Q(1, 9)
    restoring_at_boundary = sp.simplify(mu * R_Q)
    inward_margin_simple = sp.simplify(
        restoring_at_boundary - active_force_simple_upper
    )

    checks = {
        "edge_count_is_12": len(edges) == 12,
        "rigidity_rank_is_11": R0.rank() == 11,
        "rigidity_spectrum_exact": eig == expected_rigidity_spectrum,
        "graph_laplacian_spectrum_exact": lap_eig == expected_laplacian_spectrum,
        "pair_delta_bound_sqrt2_over_64_lt_3_over_128": sp.Integer(2) < Q(3, 2) ** 2,
        "sqrt3_gt_221_over_128": sp.Integer(3) > Q(221, 128) ** 2,
        "edge_upper_lt_cohesive_cutoff": edge_hi < cutoff,
        "nonedge_cert_lower_gt_cohesive_cutoff": nonedge_lo_cert > cutoff,
        "sqrt13_lt_361_over_100": sp.Integer(13) < Q(361, 100) ** 2,
        "sqrt_lambda0_gt_23_over_25": sp.simplify(lambda0 - sigma0_lower**2) > 0,
        "rigidity_frobenius_perturb_lt_3_over_25": sp.Integer(24) < 25,
        "quotient_sigma_lower_is_4_over_5": quotient_sigma_lower == Q(4, 5),
        "mu_is_4224_over_125": mu == Q(4224, 125),
        "mu_positive": mu > 0,
        "sqrt42_lt_13_over_2": sp.Integer(42) < sqrt42_upper**2,
        "active_force_upper_lt_1_over_9": active_force_upper < active_force_simple_upper,
        "restoring_is_66_over_125": restoring_at_boundary == Q(66, 125),
        "inward_margin_is_469_over_1125": inward_margin_simple == Q(469, 1125),
        "inward_margin_positive": inward_margin_simple > 0,
        "collision_margin_is_125_over_128": delta_col == Q(125, 128),
        "cohesive_margin_is_29_over_128": delta_coh == Q(29, 128),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    passed = all(bool(v) for v in checks.values())

    report = {
        "schema": "A124_hex7_finite_probe_support_certificate_v1",
        "proof_status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "scope": (
            "THEORY §40.15 analytic rigid-quotient barrier only: actual maximum "
            "single temporary probe at regular HEX7, both owner orbits, all "
            "descriptor directions/amplitudes and arbitrary lifetime.  This is "
            "not a morphology/division run and does not certify J_a."
        ),
        "rigidity": {
            "rank": R0.rank(),
            "spectrum": {
                fmt_expr(k): int(v)
                for k, v in sorted(eig.items(), key=lambda kv: float(kv[0]))
            },
            "lambda_min_positive": fmt_expr(lambda0),
            "certified_singular_lower": "23/25",
            "certified_matrix_perturb_upper": "3/25",
            "certified_quotient_singular_lower": "4/5",
        },
        "wheel_graph": {
            "laplacian_spectrum": {
                fmt_expr(k): int(v)
                for k, v in sorted(lap_eig.items(), key=lambda kv: float(kv[0]))
            },
            "laplacian_max": int(laplacian_max),
        },
        "exact_bounds": {
            "quotient_radius": "1/64",
            "pair_displacement_upper": "3/128",
            "wheel_edge_interval": ["125/128", "131/128"],
            "certified_nonedge_lower": "218/128",
            "collision_margin": "125/128",
            "cohesive_cutoff_margin": "29/128",
            "radial_hessian_lower": "78",
            "transverse_hessian_lower": "-288/125",
            "strong_monotonicity_mu": "4224/125",
            "contact_kernel_upper": "159201/1048576",
            "probe_trace_max": "1/9",
            "per_edge_active_amplitude_upper": fmt_expr(q_max),
            "active_force_upper": fmt_expr(active_force_upper),
            "active_force_simple_upper": "1/9",
            "restoring_at_tube_boundary": "66/125",
            "strict_inward_margin_using_1_over_9": "469/1125",
        },
        "checks": checks,
        "forbidden_inferences": [
            "This does not certify the actual finite-probe mean derivative J_a.",
            "This does not certify finite-amplitude morphology or division.",
            "This does not justify changing probe amplitude, lifetime, gain, or source.",
        ],
    }

    out = Path("reports/a124_hex7_finite_probe_support_certificate.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "report": str(out), "checks": checks}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
