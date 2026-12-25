"""Formula-level acceptance for A124 material-local active structure.

This is deliberately NOT a morphology, division, or training experiment.
It checks identities already fixed by THEORY.md §23:

* strict zero structure => strict zero active mechanics;
* current-contact active pair forces are antisymmetric;
* the active mechanics/resource/drag/maintenance ledger closes;
* tensor mechanics and structure flow rotate covariantly;
* temporary probes are atomic resource-backed inventory transactions and keep
  their causal descriptor after physical retraction until credit consumes it;
* the analytic unit-probe covariance inverse is implemented exactly;
* PSD-cone structure flow births from zero only along positive credit and
  preserves the resource/structure transaction identity at the resource edge.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.local_structure import (  # noqa: E402
    LocalStructureConfig,
    LocalStructureField,
)
from brain3.material_world import MaterialWorld, MaterialWorldConfig  # noqa: E402
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig  # noqa: E402


DTYPE = torch.float64
TOL = 2e-12
REPORT = ROOT / "reports" / "a124_local_structure_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def rotate_tensor_batch(x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ab,nbc,dc->nad", R, x, R)


def analytic_c0(x: torch.Tensor) -> torch.Tensor:
    """Exact C_0 operator from THEORY.md §23.4."""
    d = x.shape[-1]
    trace = torch.diagonal(x, dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    iso = (trace / d)[:, None, None] * eye
    traceless = x - iso
    return (2.0 / (3.0 * d * (d + 2.0))) * traceless + iso / (12.0 * d)


def main() -> int:
    cohesive = CohesiveBond(
        CohesiveBondConfig(r0=1.0, delta=0.30, bond_energy=0.8, drag=1.0)
    )
    world_cfg = MaterialWorldConfig(mass_per_unit=0.5, drag=1.7)
    structure_cfg = LocalStructureConfig(
        kappa_s=3.0,
        e_half=0.7,
        active_force_scale=0.9,
        maintenance_rate=0.08,
        probe_max=0.16,
        probe_attempt_rate=0.7,
        probe_mean_lifetime=2.5,
        credit_gain=0.17,
        growth_mobility=0.04,
        removal_mobility=0.06,
    )

    positions = torch.tensor(
        [[0.0, 0.0], [1.05, 0.08], [0.52, 0.91]], dtype=DTYPE
    )
    resources = torch.tensor([1.2, 0.8, 0.45], dtype=DTYPE)

    # 1. Strict-zero identity.
    zero_world = MaterialWorld(
        positions.clone(),
        resources.clone(),
        cohesive=cohesive,
        cfg=world_cfg,
        structure_cfg=structure_cfg,
    )
    zero_active_force = zero_world.active_pair_terms()["force"]
    zero_maintenance = zero_world.structure.maintenance(zero_world.resources)
    zero_rates = zero_world.mechanical_rates()
    zero_identity_error = max(max_abs(zero_active_force), max_abs(zero_maintenance))
    zero_world_ledger_residual = abs(float(zero_rates["mechanical_power_residual"]))

    # 2. Non-zero local structure: antisymmetry + exact instantaneous ledger.
    S = torch.tensor(
        [
            [[0.70, 0.18], [0.18, 0.32]],
            [[0.22, -0.06], [-0.06, 0.48]],
            [[0.40, 0.09], [0.09, 0.36]],
        ],
        dtype=DTYPE,
    )
    world = MaterialWorld(
        positions.clone(),
        resources.clone(),
        cohesive=cohesive,
        cfg=world_cfg,
        structure_cfg=structure_cfg,
        structure=S,
    )
    active_terms = world.active_pair_terms()
    active_net_force = float(torch.linalg.vector_norm(active_terms["force"].sum(0)).item())
    rates = world.mechanical_rates()
    active_resource_power_residual = abs(
        float(rates["active_power"] + rates["resource_work_rate"].sum())
    )
    full_mechanical_ledger_residual = abs(float(rates["mechanical_power_residual"]))

    # 3. Rigid-rotation covariance of current-contact mechanics.
    theta = 0.713
    R = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=DTYPE,
    )
    positions_rot = positions @ R.T
    S_rot = rotate_tensor_batch(S, R)
    world_rot = MaterialWorld(
        positions_rot,
        resources.clone(),
        cohesive=cohesive,
        cfg=world_cfg,
        structure_cfg=structure_cfg,
        structure=S_rot,
    )
    force_expected = active_terms["force"] @ R.T
    force_rot = world_rot.active_pair_terms()["force"]
    active_rotation_error = max_abs(force_rot - force_expected)

    # 4. Material-local asynchronous probe transaction + lifetime hazards.
    probe_world = MaterialWorld(
        positions.clone(),
        torch.tensor([1.0, 0.35, 0.0], dtype=DTYPE),
        cohesive=cohesive,
        cfg=world_cfg,
        structure_cfg=structure_cfg,
    )
    resource_before = probe_world.resources.clone()
    generator = torch.Generator().manual_seed(20261031)

    birth_before = probe_world.structure.probe_birth_hazard(probe_world.resources)
    expected_birth = float(structure_cfg.probe_attempt_rate) * (
        probe_world.resources / (probe_world.resources + float(structure_cfg.e_half))
    )
    birth_hazard_formula_error = max_abs(birth_before - expected_birth)
    zero_resource_birth_hazard = abs(float(birth_before[2].item()))

    de0 = probe_world.begin_structure_probe(0, generator=generator)
    probe_total_during = probe_world.resources + probe_world.structure.probe_inventory()
    probe0_transaction_error = max_abs(probe_total_during - resource_before)
    probe0_nonlocal_debit_error = max_abs(de0[1:])
    probe_min_resource = float(probe_world.resources.min().item())
    mask_after_0 = probe_world.structure.probe_active_mask
    death_after_0 = probe_world.structure.probe_death_hazard()
    expected_death_0 = torch.tensor(
        [1.0 / float(structure_cfg.probe_mean_lifetime), 0.0, 0.0],
        dtype=DTYPE,
    )
    death_hazard_formula_error = max_abs(death_after_0 - expected_death_0)
    active_birth_hazard_error = abs(
        float(probe_world.structure.probe_birth_hazard(probe_world.resources)[0].item())
    )

    # A second material unit can probe at the same time: no global transaction slot.
    p0_before_second = probe_world.structure.P[0].clone()
    e0_before_second = probe_world.resources[0].clone()
    de1 = probe_world.begin_structure_probe(1, generator=generator)
    mask_after_1 = probe_world.structure.probe_active_mask
    independent_second_probe = bool(mask_after_1[0] and mask_after_1[1] and not mask_after_1[2])
    second_probe_noninterference = max(
        max_abs(probe_world.structure.P[0] - p0_before_second),
        abs(float((probe_world.resources[0] - e0_before_second).item())),
        max_abs(de1[[0, 2]]),
    )
    inactive_probe_tensor_error = max_abs(probe_world.structure.P[2])

    zero_resource_guard = False
    try:
        probe_world.begin_structure_probe(2, generator=generator)
    except RuntimeError:
        zero_resource_guard = True

    # Accumulation is local to active units.  Unit 0 ends while unit 1 remains active.
    g_before = probe_world.structure.G_hat.clone()
    probe_world.structure.accumulate_probe_surplus(
        torch.tensor([0.6, -0.25, 7.0], dtype=DTYPE), dt=0.4
    )
    finish0 = probe_world.finish_structure_probe(0)
    mask_after_finish0 = probe_world.structure.probe_active_mask
    unit1_survives_finish0 = bool(
        (not mask_after_finish0[0]) and mask_after_finish0[1] and (not mask_after_finish0[2])
    )
    refund0_locality_error = max_abs(finish0["resource_refund"][1:])
    resource0_refund_error = abs(float((probe_world.resources[0] - resource_before[0]).item()))
    probe0_zero_after_finish = max_abs(probe_world.structure.P[0])
    probe1_still_nonzero = max_abs(probe_world.structure.P[1]) > 0.0
    beta = float(structure_cfg.credit_gain)
    expected_g0 = (1.0 - beta) * g_before[0] + beta * finish0["credit_sample"]
    credit0_update_error = max_abs(probe_world.structure.G_hat[0] - expected_g0)
    untouched_g1_before_finish = max_abs(probe_world.structure.G_hat[1] - g_before[1])
    untouched_g2 = max_abs(probe_world.structure.G_hat[2] - g_before[2])

    # Unit 1 receives its own later local consequence and then ends independently.
    probe_world.structure.accumulate_probe_surplus(
        torch.tensor([9.0, -0.25, 11.0], dtype=DTYPE), dt=0.6
    )
    finish1 = probe_world.finish_structure_probe(1)
    final_probe_mask_error = int(torch.count_nonzero(probe_world.structure.probe_active_mask).item())
    all_probe_zero_error = max_abs(probe_world.structure.P)
    full_refund_error = max_abs(probe_world.resources - resource_before)
    zero_resource_credit_error = max_abs(probe_world.structure.G_hat[2])
    independent_credit_nonzero = (
        max_abs(finish0["credit_sample"]) > 0.0
        and max_abs(finish1["credit_sample"]) > 0.0
    )

    # Locality of birth hazard: changing e_1 cannot change hazards of 0 or 2.
    e_a = torch.tensor([0.8, 0.2, 0.5], dtype=DTYPE)
    e_b = torch.tensor([0.8, 3.0, 0.5], dtype=DTYPE)
    hazard_a = probe_world.structure.probe_birth_hazard(e_a)
    hazard_b = probe_world.structure.probe_birth_hazard(e_b)
    hazard_locality_error = max_abs((hazard_a - hazard_b)[[0, 2]])

    # Fixed event gain contracts estimator error by exactly (1-beta), independent
    # of elapsed physical time or probe-event spacing.
    gstar = torch.tensor([[0.8, -0.15], [-0.15, 0.35]], dtype=DTYPE)
    gold = torch.tensor([[0.2, 0.07], [0.07, -0.1]], dtype=DTYPE)
    gnew = (1.0 - beta) * gold + beta * gstar
    credit_fixed_point_contraction_error = max_abs(
        (gnew - gstar) - (1.0 - beta) * (gold - gstar)
    )

    # 5. Exact C0 inverse identity; no Monte Carlo is needed.
    covariance_field = LocalStructureField(
        2, 3, dtype=DTYPE, cfg=structure_cfg
    )
    H = torch.stack(
        [
            1.7 * torch.eye(3, dtype=DTYPE),
            torch.tensor(
                [[1.0, 0.3, -0.2], [0.3, -0.4, 0.1], [-0.2, 0.1, -0.6]],
                dtype=DTYPE,
            ),
        ]
    )
    covariance_recovered = covariance_field._inverse_unit_probe_covariance(analytic_c0(H))
    covariance_inverse_error = max_abs(covariance_recovered - H)

    # 6. PSD-cone flow identities.
    psd_field = LocalStructureField(3, 2, dtype=DTYPE, cfg=structure_cfg)
    psd_resource = torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE)
    psd_field.S[2] = torch.diag(torch.tensor([1.0, 0.0], dtype=DTYPE))
    psd_field.G_hat[0] = torch.tensor([[1.0, 0.2], [0.2, 0.5]], dtype=DTYPE)
    psd_field.G_hat[1] = torch.tensor([[-1.2, 0.0], [0.0, -0.7]], dtype=DTYPE)
    psd_field.G_hat[2] = torch.tensor([[-2.0, 0.0], [0.0, -1.0]], dtype=DTYPE)
    psd_rates = psd_field.structure_rates(psd_resource)
    S_dot = psd_rates["structure_dot"]
    e_dot = psd_rates["resource_dot"]
    zero_birth_min_eigen = float(torch.linalg.eigvalsh(S_dot[0]).min().item())
    zero_birth_norm = float(torch.linalg.matrix_norm(S_dot[0]).item())
    negative_credit_zero_birth_error = max_abs(S_dot[1])
    resource_edge_trace = float(torch.trace(S_dot[2]).item())
    resource_edge_edot = float(e_dot[2].item())
    structure_transaction_residual = max_abs(
        e_dot
        + float(structure_cfg.kappa_s)
        * torch.diagonal(S_dot, dim1=-2, dim2=-1).sum(-1)
    )

    # 7. Rotation covariance of the persistent-structure rate away from rank ambiguity.
    flow_S = torch.tensor(
        [[[0.8, 0.12], [0.12, 0.55]], [[0.65, -0.08], [-0.08, 0.9]]],
        dtype=DTYPE,
    )
    flow_G = torch.tensor(
        [[[0.7, -0.3], [-0.3, -0.2]], [[-0.4, 0.15], [0.15, 0.6]]],
        dtype=DTYPE,
    )
    flow_e = torch.tensor([0.9, 1.3], dtype=DTYPE)
    flow_a = LocalStructureField(2, 2, dtype=DTYPE, cfg=structure_cfg, persistent=flow_S)
    flow_a.G_hat = flow_G.clone()
    flow_rate_a = flow_a.structure_rates(flow_e)["structure_dot"]
    flow_b = LocalStructureField(
        2, 2, dtype=DTYPE, cfg=structure_cfg, persistent=rotate_tensor_batch(flow_S, R)
    )
    flow_b.G_hat = rotate_tensor_batch(flow_G, R)
    flow_rate_b = flow_b.structure_rates(flow_e)["structure_dot"]
    structure_rotation_error = max_abs(
        flow_rate_b - rotate_tensor_batch(flow_rate_a, R)
    )

    passed = all(
        [
            zero_identity_error < TOL,
            zero_world_ledger_residual < TOL,
            active_net_force < TOL,
            active_resource_power_residual < TOL,
            full_mechanical_ledger_residual < TOL,
            active_rotation_error < TOL,
            birth_hazard_formula_error < TOL,
            zero_resource_birth_hazard < TOL,
            probe0_transaction_error < TOL,
            probe0_nonlocal_debit_error < TOL,
            probe_min_resource >= 0.0,
            bool(mask_after_0[0]) and not bool(mask_after_0[1]) and not bool(mask_after_0[2]),
            death_hazard_formula_error < TOL,
            active_birth_hazard_error < TOL,
            independent_second_probe,
            second_probe_noninterference < TOL,
            inactive_probe_tensor_error < TOL,
            zero_resource_guard,
            unit1_survives_finish0,
            refund0_locality_error < TOL,
            resource0_refund_error < TOL,
            probe0_zero_after_finish < TOL,
            probe1_still_nonzero,
            credit0_update_error < TOL,
            untouched_g1_before_finish < TOL,
            untouched_g2 < TOL,
            final_probe_mask_error == 0,
            all_probe_zero_error < TOL,
            full_refund_error < TOL,
            independent_credit_nonzero,
            zero_resource_credit_error < TOL,
            hazard_locality_error < TOL,
            credit_fixed_point_contraction_error < TOL,
            covariance_inverse_error < TOL,
            zero_birth_min_eigen >= -TOL,
            zero_birth_norm > 0.0,
            negative_credit_zero_birth_error < TOL,
            resource_edge_trace <= TOL,
            resource_edge_edot >= -TOL,
            structure_transaction_residual < TOL,
            structure_rotation_error < TOL,
        ]
    )

    result = {
        "gate": "A124_local_structure_formula_acceptance",
        "scope": "formula identities only; no morphology, division, or training",
        "dtype": str(DTYPE),
        "tolerance": TOL,
        "zero_state": {
            "active_and_maintenance_error": zero_identity_error,
            "mechanical_ledger_residual": zero_world_ledger_residual,
        },
        "active_mechanics": {
            "net_internal_active_force": active_net_force,
            "active_power_plus_resource_work": active_resource_power_residual,
            "full_ledger_residual": full_mechanical_ledger_residual,
            "rotation_error": active_rotation_error,
        },
        "probe_transaction": {
            "birth_hazard_formula_error": birth_hazard_formula_error,
            "zero_resource_birth_hazard": zero_resource_birth_hazard,
            "death_hazard_formula_error": death_hazard_formula_error,
            "active_unit_birth_hazard_error": active_birth_hazard_error,
            "unit0_inventory_error_during_probe": probe0_transaction_error,
            "unit0_nonlocal_debit_error": probe0_nonlocal_debit_error,
            "min_resource": probe_min_resource,
            "independent_second_probe": independent_second_probe,
            "second_probe_noninterference": second_probe_noninterference,
            "inactive_probe_tensor_error": inactive_probe_tensor_error,
            "zero_resource_guard": zero_resource_guard,
            "unit1_survives_unit0_finish": unit1_survives_finish0,
            "unit0_refund_locality_error": refund0_locality_error,
            "unit0_resource_refund_error": resource0_refund_error,
            "unit0_probe_zero_after_finish": probe0_zero_after_finish,
            "unit1_still_active_tensor_nonzero": probe1_still_nonzero,
            "unit0_credit_update_error": credit0_update_error,
            "unit1_untouched_before_own_finish": untouched_g1_before_finish,
            "unit2_untouched_credit_error": untouched_g2,
            "final_active_count": final_probe_mask_error,
            "all_probe_zero_after_finish": all_probe_zero_error,
            "full_resource_refund_error": full_refund_error,
            "independent_credit_samples_nonzero": independent_credit_nonzero,
            "zero_resource_credit_error": zero_resource_credit_error,
            "birth_hazard_locality_error": hazard_locality_error,
            "credit_gain": beta,
            "fixed_event_gain_contraction_error": credit_fixed_point_contraction_error,
        },
        "estimator": {
            "analytic_C0_inverse_error": covariance_inverse_error,
        },
        "psd_flow": {
            "zero_birth_min_eigen": zero_birth_min_eigen,
            "zero_birth_norm": zero_birth_norm,
            "negative_credit_at_zero_error": negative_credit_zero_birth_error,
            "resource_edge_trace_Sdot": resource_edge_trace,
            "resource_edge_edot": resource_edge_edot,
            "structure_transaction_residual": structure_transaction_residual,
            "rotation_error": structure_rotation_error,
        },
        "passed": passed,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
