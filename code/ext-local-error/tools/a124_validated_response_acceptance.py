"""Formula-level acceptance for the A124 validated nonstationary response proof engine.

This script does not run morphology, division, learning, or training.  It only
checks that the exact-rational analytic blocks used by the proof engine are the
same first-order equations as the already-canonical microscopic implementation,
and that the enclosure primitives contain identities known independently.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.linear_response import LinearResponseInspector  # noqa: E402
from brain3.material_world import MaterialWorld, MaterialWorldConfig  # noqa: E402
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig  # noqa: E402
from brain3.spatial_resource import SpatialResourceConfig, SpatialResourceField  # noqa: E402
from brain3.validated_response import (  # noqa: E402
    Q,
    CertificateControls,
    _baseline_step,
    _mixed_operator_upper,
    _round_coefficients_with_budget,
    _step_error_budget,
    _weight_midpoint,
    assemble_coefficients,
    build_d4_validated_fixture,
    build_global_bounds,
    exp_neg_interval,
    exp_series_tail_upper,
    linear_taylor_action,
    sqrt_bounds,
    to_sparse_rows,
)

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_validated_response_acceptance.json"
TOL_BLOCK = 2e-13


def qmatrix_float(a: list[list[Fraction]]) -> torch.Tensor:
    return torch.tensor([[float(x) for x in row] for row in a], dtype=DTYPE)


def qvector_float(v: list[Fraction]) -> torch.Tensor:
    return torch.tensor([float(x) for x in v], dtype=DTYPE)


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def runtime_fixture() -> tuple[MaterialWorld, SpatialResourceField]:
    positions = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
        dtype=DTYPE,
    )
    world = MaterialWorld(
        positions,
        torch.ones(5, dtype=DTYPE),
        cohesive=CohesiveBond(CohesiveBondConfig()),
        cfg=MaterialWorldConfig(),
    )
    env_positions = torch.tensor(
        [[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]],
        dtype=DTYPE,
    )
    volumes = torch.full((4,), 0.25, dtype=DTYPE)
    resource = torch.tensor([9 / 32, 9 / 32, 7 / 32, 7 / 32], dtype=DTYPE)
    conductance = torch.zeros((4, 4), dtype=DTYPE)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        conductance[a, b] = 0.25
        conductance[b, a] = 0.25
    field = SpatialResourceField(
        env_positions,
        volumes,
        resource,
        conductance,
        source_inventory=2.0,
        source_weights=torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=DTYPE),
        loss_weights=torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=1.0,
            environment_diffusion_cutoff=1.25,
            environment_exchange_conductance=0.75,
            environment_exchange_cutoff=1.25,
            material_exchange_conductance=0.5,
            source_rate=0.125,
            loss_rate=0.125,
        ),
    )
    return world, field


def main() -> int:
    fx = build_d4_validated_fixture()
    gb = build_global_bounds(fx)
    world, field = runtime_fixture()
    inspector = LinearResponseInspector(world, field)
    jac = inspector.jacobians()

    # At t=0, w=rho=1.  Abar top-left is A, bottom-left is C;
    # bbar top is B and bottom is D.
    Abar, bcols, qcols, Astate_q, C_q = assemble_coefficients(fx, list(fx.y0), fx.rho)
    n_state = fx.n_x + fx.n_y
    A_q = qmatrix_float(Astate_q)
    C_qf = qmatrix_float(C_q)
    B_q = torch.stack(
        [qvector_float(col[:n_state]) for col in bcols], dim=1
    )
    D_q = torch.stack(
        [qvector_float(col[n_state:]) for col in bcols], dim=1
    )
    Q_q = torch.stack(
        [qvector_float(col[:n_state]) for col in qcols], dim=1
    )

    A_error = max_abs(A_q - jac.A)
    B_error = max_abs(B_q - jac.B)
    C_error = max_abs(C_qf - jac.C)
    D_error = max_abs(D_q - jac.D)
    Q_error = max_abs(Q_q - jac.Q)

    mechanical_force_norm = float(torch.linalg.vector_norm(world.cohesive_forces()).item())
    runtime_rate = inspector.fast_rate(inspector.base_state, torch.zeros(inspector.n_probe, dtype=DTYPE))
    runtime_mechanical_rate_norm = float(torch.linalg.vector_norm(runtime_rate[: fx.n_x]).item())

    # Exact frozen fixture invariants.
    column_sums = [sum(fx.M[i][j] for i in range(fx.n_y)) for j in range(fx.n_y)]
    max_column_sum = max(column_sums)
    min_offdiag = min(
        fx.M[i][j]
        for i in range(fx.n_y)
        for j in range(fx.n_y)
        if i != j
    )

    # The two pre-registered kernel values are exact rationals.
    env_kernel = Fraction(289, 625)
    mat_kernel = Fraction(81, 625)
    # Read them back from the runtime equations only as an identity diagnostic.
    env_exchange = field.environment_material_exchange(world.positions, world.resources)
    mat_exchange = field.material_diffusion(world.positions, world.resources, world.cohesive.cutoff)
    runtime_env_kernel_error = abs(float(env_exchange["kernel"][0, 0].item()) - float(env_kernel))
    runtime_mat_kernel_error = abs(float(mat_exchange["kernel"][0, 1].item()) - float(mat_kernel))

    # Enclosure primitive identities.  Floating math is used only as an
    # independent diagnostic that must lie in the rational proof interval.
    exp_checks = {}
    exp_contains = True
    for x in (Q(0), Q(1, 8), Q(1), Q(5), Q(20)):
        lo, hi = exp_neg_interval(x, bits=120)
        ref = math.exp(-float(x))
        contains = float(lo) <= ref <= float(hi)
        exp_contains = exp_contains and contains
        exp_checks[str(x)] = {
            "lo": float(lo),
            "reference": ref,
            "hi": float(hi),
            "contains": contains,
        }

    sqrt_checks = {}
    sqrt_contains = True
    for x in (Q(0), Q(1, 2), Q(2), Q(17, 13)):
        lo, hi = sqrt_bounds(x, bits=120)
        ref = math.sqrt(float(x))
        contains = float(lo) <= ref <= float(hi)
        sqrt_contains = sqrt_contains and contains
        sqrt_checks[str(x)] = {
            "lo": float(lo),
            "reference": ref,
            "hi": float(hi),
            "contains": contains,
        }

    # Nilpotent matrix N^2=0 has exp(hN)v = (I+hN)v exactly.  The rational
    # Taylor centre at degree 1 must therefore be exact; the generic tail bound
    # may be positive but must certainly contain zero true error.
    N = [[Q(0), Q(1)], [Q(0), Q(0)]]
    v = [Q(0), Q(1)]
    h = Q(3, 7)
    nil_center = linear_taylor_action(to_sparse_rows(N), v, h, 1)
    nil_exact = [h, Q(1)]
    nil_center_error = max(abs(a - b) for a, b in zip(nil_center, nil_exact, strict=True))
    nil_tail_bound = exp_series_tail_upper(h, 1)
    nil_enclosed = nil_center_error <= nil_tail_bound

    # Actual runtime basis is not assumed exactly normalized.  Gram correction
    # must be explicit and positive.
    s = fx.basis_offdiag
    g_off = Q(2) * s * s
    gram_positive = g_off > 0
    gram_float_delta_from_one = abs(float(g_off) - 1.0)

    # §28.10 proof-centre identity: dyadic centres may move, but the exact
    # coefficient must remain inside centre +/- declared radius, and all
    # proof-only numerical budgets are O(h^2).
    controls = CertificateControls(horizon=Q(1), step=Q(1, 100))
    step_budget = _step_error_budget(controls.step, controls)
    y_step, y_step_radius = _baseline_step(
        fx, gb, list(fx.y0), Q(0), controls.step, controls
    )
    baseline_budget_ok = y_step_radius <= step_budget / 2

    tm = controls.step / 2
    w_center, w_radius = _weight_midpoint(fx.rho, tm, controls)
    w_lo, w_hi = exp_neg_interval(fx.rho * tm, bits=controls.proof_bits)
    w_lo *= fx.rho
    w_hi *= fx.rho
    weight_enclosed = (w_center - w_radius <= w_lo) and (w_hi <= w_center + w_radius)

    y_mid, _ = _baseline_step(
        fx, gb, list(fx.y0), Q(0), controls.step / 2, controls
    )
    A_exact, b_exact, _, _, _ = assemble_coefficients(fx, y_mid, w_center)
    A_round, b_round, A_radius, b_radii = _round_coefficients_with_budget(
        fx, A_exact, b_exact, controls.step, controls
    )
    A_diff = [
        [abs(x - y) for x, y in zip(erow, rrow, strict=True)]
        for erow, rrow in zip(A_exact, A_round, strict=True)
    ]
    A_actual_error = _mixed_operator_upper(A_diff, fx, bits=controls.sqrt_bits)
    A_enclosed = A_actual_error <= A_radius <= step_budget / 8

    b_enclosed = True
    b_max_ratio = 0.0
    for exact, rounded, radius in zip(b_exact, b_round, b_radii, strict=True):
        diff = [abs(x - y) for x, y in zip(exact, rounded, strict=True)]
        # Same mixed vector norm used by the proof engine.
        nx = fx.n_x
        ny = fx.n_y
        dx2 = sum(x * x for x in diff[:nx])
        dy1 = sum(diff[nx : nx + ny], Q(0))
        dh2 = sum(x * x for x in diff[nx + ny :])
        dx_hi = sqrt_bounds(dx2, bits=controls.sqrt_bits)[1]
        dh_hi = sqrt_bounds(dh2, bits=controls.sqrt_bits)[1]
        actual = dx_hi + dy1 + dh_hi
        b_enclosed = b_enclosed and actual <= radius <= step_budget / 8
        if radius > 0:
            b_max_ratio = max(b_max_ratio, float(actual / radius))

    dyadic_budget_ok = baseline_budget_ok and weight_enclosed and A_enclosed and b_enclosed

    passed = all(
        [
            A_error < TOL_BLOCK,
            B_error < TOL_BLOCK,
            C_error < TOL_BLOCK,
            D_error < TOL_BLOCK,
            Q_error < TOL_BLOCK,
            mechanical_force_norm == 0.0,
            runtime_mechanical_rate_norm == 0.0,
            max_column_sum <= 0,
            min_offdiag >= 0,
            runtime_env_kernel_error < TOL_BLOCK,
            runtime_mat_kernel_error < TOL_BLOCK,
            exp_contains,
            sqrt_contains,
            nil_enclosed,
            gram_positive,
            dyadic_budget_ok,
        ]
    )

    result = {
        "gate": "A124_validated_response_formula_acceptance",
        "scope": "proof-engine formula/enclosure identities only; no morphology, division, learning, training, or tau scan",
        "frozen_fixture": "THEORY.md §28.9 D4 cross, default probe_mean_lifetime=1",
        "analytic_vs_runtime_autograd_diagnostic": {
            "A_max_abs_error": A_error,
            "B_max_abs_error": B_error,
            "C_max_abs_error": C_error,
            "D_max_abs_error": D_error,
            "Q_max_abs_error": Q_error,
        },
        "strict_mechanical_base": {
            "cohesive_force_norm": mechanical_force_norm,
            "mechanical_fast_rate_norm": runtime_mechanical_rate_norm,
        },
        "resource_generator": {
            "max_column_sum_exact": str(max_column_sum),
            "min_offdiagonal_exact": str(min_offdiag),
            "E0_exact": str(gb.E0),
            "M_l1_norm_exact": str(gb.m1),
        },
        "kernel_identity": {
            "environment_expected": str(env_kernel),
            "environment_runtime_error": runtime_env_kernel_error,
            "material_expected": str(mat_kernel),
            "material_runtime_error": runtime_mat_kernel_error,
        },
        "rational_enclosures": {
            "exp_neg": exp_checks,
            "sqrt": sqrt_checks,
            "nilpotent_center_error_exact": str(nil_center_error),
            "nilpotent_generic_tail_bound_exact": str(nil_tail_bound),
            "nilpotent_enclosed": nil_enclosed,
        },
        "actual_sym_basis_gram": {
            "g_off_exact": str(g_off),
            "float_delta_from_one": gram_float_delta_from_one,
            "positive": gram_positive,
        },
        "section_28_10_dyadic_proof_centres": {
            "step": str(controls.step),
            "step_error_budget_exact": str(step_budget),
            "baseline_radius_exact": str(y_step_radius),
            "baseline_budget_ok": baseline_budget_ok,
            "weight_interval_enclosed": weight_enclosed,
            "A_actual_round_error_exact": str(A_actual_error),
            "A_declared_radius_exact": str(A_radius),
            "A_enclosed_and_budgeted": A_enclosed,
            "all_b_enclosed_and_budgeted": b_enclosed,
            "max_b_actual_to_declared_ratio": b_max_ratio,
        },
        "passed": passed,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
