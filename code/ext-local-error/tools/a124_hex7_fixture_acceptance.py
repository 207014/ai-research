from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_hex7_fixture_acceptance.json"


def exact_geometry():
    q = sp.Rational
    root3 = sp.sqrt(3)
    material = [
        (q(0), q(0)),
        (q(1), q(0)),
        (q(1, 2), root3 / 2),
        (-q(1, 2), root3 / 2),
        (-q(1), q(0)),
        (-q(1, 2), -root3 / 2),
        (q(1, 2), -root3 / 2),
    ]
    ring = material[1:]
    env = [
        ((ring[k][0] + ring[(k + 1) % 6][0]) / 2,
         (ring[k][1] + ring[(k + 1) % 6][1]) / 2)
        for k in range(6)
    ]
    cutoff_sq = q(25, 16)

    def d2(a, b):
        return sp.expand((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    mat_edges = {
        (i, j)
        for i in range(7)
        for j in range(i + 1, 7)
        if bool(d2(material[i], material[j]) < cutoff_sq)
    }
    env_mat = {
        (a, i)
        for a in range(6)
        for i in range(7)
        if bool(d2(env[a], material[i]) < cutoff_sq)
    }
    env_edges = {
        (a, b)
        for a in range(6)
        for b in range(a + 1, 6)
        if bool(d2(env[a], env[b]) < cutoff_sq)
    }
    return material, env, mat_edges, env_mat, env_edges, d2


def exact_rigidity(material, edges):
    R = sp.zeros(len(edges), 14)
    for row, (i, j) in enumerate(sorted(edges)):
        dx = sp.simplify(material[j][0] - material[i][0])
        dy = sp.simplify(material[j][1] - material[i][1])
        length_sq = sp.simplify(dx * dx + dy * dy)
        if length_sq != 1:
            raise AssertionError("HEX7 rigidity edge is not unit length")
        R[row, 2 * i] = -dx
        R[row, 2 * i + 1] = -dy
        R[row, 2 * j] = dx
        R[row, 2 * j + 1] = dy
    rank = int(R.rank())
    K = sp.simplify(R.T * R)
    eigen = K.eigenvals()
    positive = []
    zero_mult = 0
    for value, mult in eigen.items():
        if sp.simplify(value) == 0:
            zero_mult += int(mult)
        else:
            positive.extend([sp.simplify(value)] * int(mult))
    positive.sort(key=lambda z: float(sp.N(z, 30)))
    lambda_min = sp.simplify(positive[0])
    expected_min = sp.simplify((7 - sp.sqrt(13)) / 4)
    if sp.simplify(lambda_min - expected_min) != 0:
        raise AssertionError("unexpected HEX7 minimum non-rigid stiffness eigenvalue")
    alpha = sp.simplify(96 * lambda_min)
    # alpha > 81 iff 87 > 24*sqrt(13); both sides positive, and
    # 87^2 - (24^2)*13 = 81 > 0.
    integer_gap_margin = 87**2 - (24**2) * 13
    return R, rank, zero_mult, eigen, lambda_min, alpha, integer_gap_margin


def upper_pairs_from_mask(mask: torch.Tensor) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    n = int(mask.shape[0])
    for i in range(n):
        for j in range(i + 1, n):
            if bool(mask[i, j]):
                out.add((i, j))
    return out


def main() -> int:
    material_exact, env_exact, mat_edges_exact, env_mat_exact, env_edges_exact, d2 = exact_geometry()
    R, rank, zero_mult, eigs, lambda_min, alpha, gap_integer_margin = exact_rigidity(
        material_exact, mat_edges_exact
    )

    world, field = build_hex7_fixture(dtype=DTYPE)
    runtime_mat_edges = set(world.interaction_edges())

    exchange = field.environment_material_exchange(world.positions, world.resources)
    runtime_env_mat = {
        (a, i)
        for a in range(field.n_env)
        for i in range(world.n_material)
        if bool(exchange["kernel"][a, i] > 0.0)
    }
    runtime_env_edges = upper_pairs_from_mask(field.G > 0.0)

    # Exact support identities implied by the pre-registered geometry.
    exact_material_edge_d2 = sorted({str(sp.simplify(d2(material_exact[i], material_exact[j]))) for i, j in mat_edges_exact})
    exact_env_mat_d2 = sorted({str(sp.simplify(d2(env_exact[a], material_exact[i]))) for a, i in env_mat_exact})
    exact_env_edge_d2 = sorted({str(sp.simplify(d2(env_exact[a], env_exact[b]))) for a, b in env_edges_exact})

    mechanics = world.mechanical_rates()
    transport = world.spatial_resource_rates(field)
    surplus = world.operating_metabolic_surplus(field)["surplus"]

    # Runtime representation error is bounded from the actual edge-length error,
    # rather than by an arbitrary morphology tolerance.
    i, j, _disp, distance = world.pair_geometry()
    edge_mask = distance < world.cohesive.cutoff
    edge_distance = distance[edge_mask]
    max_edge_distance_error = float(torch.max(torch.abs(edge_distance - 1.0)).item())
    # Near r0 both one-sided force slopes equal k_b=96.  On the tensile side
    # dU/dr=96*dr*(1-4*dr), hence the following is an outward bound for the
    # tiny binary-coordinate representation error present here.
    k_b = float(world.cohesive.compression_stiffness)
    pair_gradient_bound = k_b * max_edge_distance_error * (1.0 + 4.0 * max_edge_distance_error)
    # Each edge contributes its magnitude to two endpoints; Frobenius norm is
    # no larger than the l1 norm of all endpoint contributions.
    cohesive_force_repr_bound = 2.0 * len(mat_edges_exact) * pair_gradient_bound
    cohesive_force_norm = float(torch.linalg.vector_norm(mechanics["cohesive_force"]).item())

    net_internal_force = mechanics["force"].sum(dim=0)
    net_internal_force_norm = float(torch.linalg.vector_norm(net_internal_force).item())
    active_force_norm = float(torch.linalg.vector_norm(mechanics["active_force"]).item())
    velocity_norm = float(torch.linalg.vector_norm(mechanics["velocity"]).item())
    mechanical_residual = float(abs(mechanics["mechanical_power_residual"].item()))

    conservation_residual = float(abs(transport["conservation_residual"].item()))
    env_exchange_flux_norm = float(torch.linalg.vector_norm(transport["environment_material_flux"]).item())
    material_diffusion_flux_norm = float(torch.linalg.vector_norm(transport["material_diffusion_flux"]).item())
    env_diffusion_flux_norm = float(torch.linalg.vector_norm(transport["environment_diffusion_flux"]).item())
    operating_surplus_norm = float(torch.linalg.vector_norm(surplus).item())

    # Structural/machine bounds for zero identities.  These scale only with
    # floating roundoff in the fixed ledger algebra, not with a fitted physical threshold.
    eps = torch.finfo(DTYPE).eps
    resource_roundoff_bound = 256.0 * eps * (
        1.0
        + abs(float(transport["source_rate"].item()))
        + abs(float(transport["outflow_rate"].item()))
        + float(torch.sum(torch.abs(transport["environment_rate"])).item())
        + float(torch.sum(torch.abs(transport["material_rate"])).item())
    )
    mechanical_roundoff_bound = 256.0 * eps * (
        1.0
        + abs(float(mechanics["cohesive_energy_rate"].item()))
        + abs(float(mechanics["active_power"].item()))
        + abs(float(mechanics["drag_dissipation"].item()))
        + abs(float(mechanics["maintenance_dissipation"].item()))
    )

    expected_env_mat_count = 18  # exact theorem: centre + two edge endpoints per env node
    checks = {
        "exact_material_support_has_12_edges": len(mat_edges_exact) == 12,
        "runtime_material_support_matches_exact_geometry": runtime_mat_edges == mat_edges_exact,
        "exact_env_material_support_has_18_pairs": len(env_mat_exact) == expected_env_mat_count,
        "runtime_env_material_support_matches_exact_geometry": runtime_env_mat == env_mat_exact,
        "exact_env_diffusion_support_has_6_edges": len(env_edges_exact) == 6,
        "runtime_env_diffusion_support_matches_exact_geometry": runtime_env_edges == env_edges_exact,
        "rigidity_rank_is_11": rank == 11,
        "rigidity_nullity_is_only_3_rigid_modes": zero_mult == 3 and 14 - rank == 3,
        "one_dimensional_self_stress": len(mat_edges_exact) - rank == 1,
        "exact_min_positive_stiffness_eigenvalue": sp.simplify(lambda_min - (7 - sp.sqrt(13)) / 4) == 0,
        "exact_mechanical_gap_gt_81": gap_integer_margin > 0,
        "zero_persistent_structure": bool(torch.count_nonzero(world.structure.S) == 0),
        "zero_probe_structure": bool(torch.count_nonzero(world.structure.P) == 0),
        "active_force_exactly_zero": active_force_norm == 0.0,
        "runtime_cohesive_force_within_coordinate_representation_bound": cohesive_force_norm <= cohesive_force_repr_bound,
        "net_internal_force_roundoff_only": net_internal_force_norm <= cohesive_force_repr_bound,
        "mechanical_ledger_roundoff_only": mechanical_residual <= mechanical_roundoff_bound,
        "initial_env_material_flux_zero_at_equal_concentration": env_exchange_flux_norm == 0.0,
        "initial_material_diffusion_flux_zero_at_equal_concentration": material_diffusion_flux_norm == 0.0,
        "initial_env_diffusion_flux_zero_at_equal_concentration": env_diffusion_flux_norm == 0.0,
        "initial_operating_surplus_zero_without_structure": operating_surplus_norm <= resource_roundoff_bound,
        "resource_ledger_roundoff_only": conservation_residual <= resource_roundoff_bound,
        "single_connected_material_component": world.connected_components() == (tuple(range(7)),),
    }

    eig_report = sorted(
        [(str(sp.simplify(value)), int(mult)) for value, mult in eigs.items()],
        key=lambda item: float(sp.N(sp.sympify(item[0]), 20)),
    )
    report = {
        "gate": "A124_HEX7_rigid_fixture_identity",
        "scope": "fixture identity / exact rigidity / existing mechanical-resource ledgers only; no credit result, morphology run, division, learning, training, or parameter scan",
        "frozen_fixture": {
            "n_material": 7,
            "n_environment": 6,
            "cohesive_cutoff": world.cohesive.cutoff,
            "environment_cutoff": field.cfg.environment_exchange_cutoff,
            "material_resource_initial": 1.0,
            "environment_volume": 0.25,
            "environment_resource_initial": 0.25,
            "source_inventory": 2.0,
            "source_rate": field.cfg.source_rate,
            "loss_rate": field.cfg.loss_rate,
            "probe_mean_lifetime": world.structure.cfg.probe_mean_lifetime,
        },
        "exact_geometry": {
            "material_edges": [list(x) for x in sorted(mat_edges_exact)],
            "material_edge_squared_distances": exact_material_edge_d2,
            "environment_material_pair_count": len(env_mat_exact),
            "environment_material_squared_distances": exact_env_mat_d2,
            "environment_edges": [list(x) for x in sorted(env_edges_exact)],
            "environment_edge_squared_distances": exact_env_edge_d2,
        },
        "exact_rigidity": {
            "rank": rank,
            "nullity": 14 - rank,
            "self_stress_dimension": len(mat_edges_exact) - rank,
            "eigenvalues_with_multiplicity": eig_report,
            "lambda_min_positive_exact": str(lambda_min),
            "alpha_hex7_exact": str(alpha),
            "alpha_hex7_decimal": float(sp.N(alpha, 20)),
            "alpha_gt_81_integer_square_margin": gap_integer_margin,
        },
        "runtime_mechanics": {
            "max_edge_distance_error": max_edge_distance_error,
            "derived_cohesive_force_representation_bound": cohesive_force_repr_bound,
            "cohesive_force_norm": cohesive_force_norm,
            "active_force_norm": active_force_norm,
            "velocity_norm": velocity_norm,
            "net_internal_force_norm": net_internal_force_norm,
            "mechanical_power_residual_abs": mechanical_residual,
            "derived_roundoff_bound": mechanical_roundoff_bound,
        },
        "runtime_resource": {
            "environment_exchange_flux_norm": env_exchange_flux_norm,
            "material_diffusion_flux_norm": material_diffusion_flux_norm,
            "environment_diffusion_flux_norm": env_diffusion_flux_norm,
            "operating_surplus_norm": operating_surplus_norm,
            "conservation_residual_abs": conservation_residual,
            "derived_roundoff_bound": resource_roundoff_bound,
            "source_rate": float(transport["source_rate"].item()),
            "outflow_rate": float(transport["outflow_rate"].item()),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
