"""Formula-level acceptance for A124 spatial resource transport.

No morphology, division, learning, or time integration is run here.  The
script checks only identities already fixed by THEORY.md §24:

* environment/material diffusion is local and antisymmetric;
* environment<->material exchange is a conservative local transaction;
* source/outflow close the finite resource ledger;
* non-negative boundaries point inward without clipping;
* a non-local environment edge is rejected by construction;
* the one-node capture formula J=I K/(lambda+K) is implemented exactly;
* when lambda=0, steady capture is exactly I and independent of K;
* internal redistribution remains visible to local causal credit but its
  global sum is zero, so transport can be learned without creating resource.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.local_structure import LocalStructureConfig  # noqa: E402
from brain3.material_world import MaterialWorld, MaterialWorldConfig  # noqa: E402
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig  # noqa: E402
from brain3.spatial_resource import (  # noqa: E402
    SpatialResourceConfig,
    SpatialResourceField,
)


DTYPE = torch.float64
TOL = 2e-12
REPORT = ROOT / "reports" / "a124_spatial_resource_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def make_generic_field() -> SpatialResourceField:
    positions = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=DTYPE
    )
    conductance = torch.tensor(
        [[0.0, 0.7, 0.0], [0.7, 0.0, 0.4], [0.0, 0.4, 0.0]],
        dtype=DTYPE,
    )
    return SpatialResourceField(
        positions,
        volumes=torch.tensor([1.0, 1.5, 0.8], dtype=DTYPE),
        resource=torch.tensor([1.2, 0.35, 0.9], dtype=DTYPE),
        conductance=conductance,
        source_inventory=torch.tensor(4.0, dtype=DTYPE),
        source_weights=torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE),
        loss_weights=torch.tensor([0.0, 0.3, 1.0], dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=0.9,
            environment_diffusion_cutoff=1.1,
            environment_exchange_conductance=0.8,
            environment_exchange_cutoff=1.25,
            material_exchange_conductance=0.45,
            source_rate=0.12,
            loss_rate=0.18,
        ),
    )


def one_node_case(
    *,
    n_material: int,
    loss_rate: float,
    source_inventory: float = 3.0,
    source_rate: float = 0.4,
    exchange_conductance: float = 0.75,
) -> tuple[SpatialResourceField, torch.Tensor, torch.Tensor, float, float, float]:
    env_pos = torch.tensor([[0.0, 0.0]], dtype=DTYPE)
    # Put material at the environment-node position so W_x=1 exactly.  This is
    # an algebraic sink test, not a material-mechanics configuration.
    material_pos = torch.zeros((n_material, 2), dtype=DTYPE)
    material_e = torch.zeros(n_material, dtype=DTYPE)
    volume = 1.25
    material_volume = 1.0
    loss_weight = 1.0
    I = source_rate * source_inventory
    K = exchange_conductance * n_material
    lam = loss_rate * loss_weight
    if K + lam <= 0.0:
        raise ValueError("one-node analytic case requires positive total sink")
    C_star = I / (K + lam)
    field = SpatialResourceField(
        env_pos,
        volumes=torch.tensor([volume], dtype=DTYPE),
        resource=torch.tensor([C_star], dtype=DTYPE),
        conductance=torch.zeros((1, 1), dtype=DTYPE),
        source_inventory=torch.tensor(source_inventory, dtype=DTYPE),
        source_weights=torch.ones(1, dtype=DTYPE),
        loss_weights=torch.tensor([loss_weight], dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=material_volume,
            environment_diffusion_cutoff=1.0,
            environment_exchange_conductance=exchange_conductance,
            environment_exchange_cutoff=1.0,
            material_exchange_conductance=0.0,
            source_rate=source_rate,
            loss_rate=loss_rate,
        ),
    )
    return field, material_pos, material_e, I, K, lam


def main() -> int:
    field = make_generic_field()
    material_positions = torch.tensor(
        [[0.25, 0.10], [1.15, -0.05], [5.0, 0.0]], dtype=DTYPE
    )
    material_resource = torch.tensor([0.2, 1.1, 0.4], dtype=DTYPE)

    # 1. Generic local flux identities and complete transport conservation.
    env_diff = field.environment_diffusion()
    exchange = field.environment_material_exchange(
        material_positions, material_resource
    )
    mat_diff = field.material_diffusion(
        material_positions, material_resource, material_cutoff=1.3
    )
    rates = field.rates(
        material_positions, material_resource, material_cutoff=1.3
    )

    env_antisymmetry_error = max_abs(
        env_diff["flux"] + env_diff["flux"].T
    )
    env_diffusion_sum_error = abs(float(env_diff["rate"].sum().item()))
    exchange_conservation_error = abs(
        float((exchange["environment_rate"].sum() + exchange["material_rate"].sum()).item())
    )
    material_antisymmetry_error = max_abs(
        mat_diff["flux"] + mat_diff["flux"].T
    )
    material_diffusion_sum_error = abs(float(mat_diff["rate"].sum().item()))
    full_transport_residual = abs(float(rates["conservation_residual"].item()))

    # Far material must have exactly zero environment exchange support.
    far_kernel_error = max_abs(exchange["kernel"][:, 2])
    far_flux_error = max_abs(exchange["flux"][:, 2])

    # 2. Locality is enforced by construction, not merely by this test setup.
    nonlocal_edge_rejected = False
    try:
        SpatialResourceField(
            torch.tensor([[0.0, 0.0], [3.0, 0.0]], dtype=DTYPE),
            volumes=torch.ones(2, dtype=DTYPE),
            resource=torch.ones(2, dtype=DTYPE),
            conductance=torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=DTYPE),
            source_inventory=1.0,
            source_weights=torch.tensor([1.0, 0.0], dtype=DTYPE),
            loss_weights=torch.zeros(2, dtype=DTYPE),
            cfg=SpatialResourceConfig(environment_diffusion_cutoff=1.0),
        )
    except ValueError:
        nonlocal_edge_rejected = True

    # 3. Non-negativity boundary directions are checked directly, not by stepping.
    boundary_field = SpatialResourceField(
        torch.tensor([[0.0, 0.0], [0.9, 0.0]], dtype=DTYPE),
        volumes=torch.ones(2, dtype=DTYPE),
        resource=torch.tensor([0.0, 1.0], dtype=DTYPE),
        conductance=torch.tensor([[0.0, 0.6], [0.6, 0.0]], dtype=DTYPE),
        source_inventory=0.0,
        source_weights=torch.tensor([1.0, 0.0], dtype=DTYPE),
        loss_weights=torch.ones(2, dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=1.0,
            environment_diffusion_cutoff=1.0,
            environment_exchange_conductance=0.5,
            environment_exchange_cutoff=1.1,
            material_exchange_conductance=0.4,
            source_rate=0.3,
            loss_rate=0.2,
        ),
    )
    boundary_material_pos = torch.tensor(
        [[0.1, 0.0], [0.8, 0.0]], dtype=DTYPE
    )
    boundary_material_e = torch.tensor([0.7, 0.0], dtype=DTYPE)
    boundary_rates = boundary_field.rates(
        boundary_material_pos, boundary_material_e, material_cutoff=1.0
    )
    source_zero_rate = abs(float(boundary_rates["source_rate"].item()))
    env_zero_boundary_rate = float(boundary_rates["environment_rate"][0].item())
    material_zero_boundary_rate = float(boundary_rates["material_rate"][1].item())

    # 4. Exact one-node theorem with real loss.
    one_field, one_pos, one_e, I, K, lam = one_node_case(
        n_material=3, loss_rate=0.25
    )
    one_rates = one_field.rates(one_pos, one_e, material_cutoff=1.0)
    expected_capture = I * K / (lam + K)
    expected_loss = I * lam / (lam + K)
    measured_capture = float(one_rates["material_environment_rate"].sum().item())
    measured_loss = float(one_rates["outflow_rate"].item())
    one_node_env_stationarity_error = abs(
        float(one_rates["environment_rate"][0].item())
    )
    one_node_capture_error = abs(measured_capture - expected_capture)
    one_node_loss_error = abs(measured_loss - expected_loss)

    # 5. lambda=0 theorem: at each corresponding steady C*, capture == I,
    # independent of total contact conductance K.
    no_loss_captures: list[float] = []
    no_loss_errors: list[float] = []
    for count in (1, 4):
        f0, p0, e0, I0, _K0, _lam0 = one_node_case(
            n_material=count, loss_rate=0.0
        )
        r0 = f0.rates(p0, e0, material_cutoff=1.0)
        capture0 = float(r0["material_environment_rate"].sum().item())
        no_loss_captures.append(capture0)
        no_loss_errors.append(abs(capture0 - I0))
    no_loss_independence_error = abs(no_loss_captures[0] - no_loss_captures[1])

    # 5b. Environment-grid refinement cannot duplicate exchange capacity.
    # One control volume V at concentration c and two coincident V/2 control
    # volumes at the same c represent the same local spatial integral.
    refine_material_pos = torch.tensor([[0.2, 0.0]], dtype=DTYPE)
    refine_material_e = torch.tensor([0.1], dtype=DTYPE)
    refine_cfg = SpatialResourceConfig(
        material_volume=1.0,
        environment_diffusion_cutoff=1.0,
        environment_exchange_conductance=0.9,
        environment_exchange_cutoff=1.0,
        material_exchange_conductance=0.0,
        source_rate=0.0,
        loss_rate=0.0,
    )
    coarse = SpatialResourceField(
        torch.tensor([[0.0, 0.0]], dtype=DTYPE),
        volumes=torch.tensor([2.0], dtype=DTYPE),
        resource=torch.tensor([3.0], dtype=DTYPE),
        conductance=torch.zeros((1, 1), dtype=DTYPE),
        source_inventory=0.0,
        source_weights=torch.ones(1, dtype=DTYPE),
        loss_weights=torch.zeros(1, dtype=DTYPE),
        cfg=refine_cfg,
    )
    refined = SpatialResourceField(
        torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=DTYPE),
        volumes=torch.tensor([1.0, 1.0], dtype=DTYPE),
        resource=torch.tensor([1.5, 1.5], dtype=DTYPE),
        conductance=torch.zeros((2, 2), dtype=DTYPE),
        source_inventory=0.0,
        source_weights=torch.ones(2, dtype=DTYPE),
        loss_weights=torch.zeros(2, dtype=DTYPE),
        cfg=refine_cfg,
    )
    coarse_exchange = float(
        coarse.environment_material_exchange(refine_material_pos, refine_material_e)[
            "material_rate"
        ][0].item()
    )
    refined_exchange = float(
        refined.environment_material_exchange(refine_material_pos, refine_material_e)[
            "material_rate"
        ][0].item()
    )
    grid_refinement_exchange_error = abs(coarse_exchange - refined_exchange)

    # 6. Internal redistribution is locally real but globally zero.
    cohesive = CohesiveBond(
        CohesiveBondConfig(r0=1.0, delta=0.25, bond_energy=0.8)
    )
    structure_cfg = LocalStructureConfig(maintenance_rate=0.0)
    redistribution_world = MaterialWorld(
        torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DTYPE),
        torch.tensor([1.0, 0.0], dtype=DTYPE),
        cohesive=cohesive,
        cfg=MaterialWorldConfig(drag=1.0),
        structure_cfg=structure_cfg,
    )
    isolated_env = SpatialResourceField(
        torch.tensor([[10.0, 0.0]], dtype=DTYPE),
        volumes=torch.ones(1, dtype=DTYPE),
        resource=torch.zeros(1, dtype=DTYPE),
        conductance=torch.zeros((1, 1), dtype=DTYPE),
        source_inventory=0.0,
        source_weights=torch.ones(1, dtype=DTYPE),
        loss_weights=torch.zeros(1, dtype=DTYPE),
        cfg=SpatialResourceConfig(
            environment_diffusion_cutoff=1.0,
            environment_exchange_conductance=0.0,
            environment_exchange_cutoff=1.0,
            material_exchange_conductance=0.7,
            source_rate=0.0,
            loss_rate=0.0,
        ),
    )
    surplus = redistribution_world.operating_metabolic_surplus(isolated_env)
    internal_redistribution_norm = float(
        torch.linalg.vector_norm(surplus["internal_redistribution"]).item()
    )
    local_surplus_matches_transport_error = max_abs(
        surplus["surplus"] - surplus["internal_redistribution"]
    )
    internal_redistribution_global_sum_error = abs(
        float(surplus["internal_redistribution"].sum().item())
    )

    passed = all(
        [
            env_antisymmetry_error < TOL,
            env_diffusion_sum_error < TOL,
            exchange_conservation_error < TOL,
            material_antisymmetry_error < TOL,
            material_diffusion_sum_error < TOL,
            full_transport_residual < TOL,
            far_kernel_error == 0.0,
            far_flux_error == 0.0,
            nonlocal_edge_rejected,
            source_zero_rate < TOL,
            env_zero_boundary_rate >= -TOL,
            material_zero_boundary_rate >= -TOL,
            one_node_env_stationarity_error < TOL,
            one_node_capture_error < TOL,
            one_node_loss_error < TOL,
            max(no_loss_errors) < TOL,
            no_loss_independence_error < TOL,
            grid_refinement_exchange_error < TOL,
            internal_redistribution_norm > 0.0,
            local_surplus_matches_transport_error < TOL,
            internal_redistribution_global_sum_error < TOL,
        ]
    )

    result = {
        "gate": "A124_spatial_resource_formula_acceptance",
        "scope": "formula identities only; no morphology, division, learning, or time integration",
        "dtype": str(DTYPE),
        "tolerance": TOL,
        "local_transport": {
            "environment_flux_antisymmetry_error": env_antisymmetry_error,
            "environment_diffusion_sum_error": env_diffusion_sum_error,
            "environment_material_exchange_conservation_error": exchange_conservation_error,
            "material_flux_antisymmetry_error": material_antisymmetry_error,
            "material_diffusion_sum_error": material_diffusion_sum_error,
            "full_transport_conservation_residual": full_transport_residual,
            "far_environment_kernel": far_kernel_error,
            "far_environment_flux": far_flux_error,
            "nonlocal_environment_edge_rejected": nonlocal_edge_rejected,
        },
        "nonnegative_boundaries": {
            "zero_source_inventory_rate": source_zero_rate,
            "environment_node_at_zero_rate": env_zero_boundary_rate,
            "material_unit_at_zero_rate": material_zero_boundary_rate,
        },
        "one_node_loss_theorem": {
            "I": I,
            "K": K,
            "lambda": lam,
            "expected_capture": expected_capture,
            "measured_capture": measured_capture,
            "capture_error": one_node_capture_error,
            "expected_loss": expected_loss,
            "measured_loss": measured_loss,
            "loss_error": one_node_loss_error,
            "environment_stationarity_error": one_node_env_stationarity_error,
        },
        "zero_loss_theorem": {
            "captures_for_different_K": no_loss_captures,
            "errors_vs_input": no_loss_errors,
            "independence_error": no_loss_independence_error,
        },
        "grid_refinement": {
            "coarse_exchange": coarse_exchange,
            "refined_exchange": refined_exchange,
            "exchange_error": grid_refinement_exchange_error,
        },
        "credit_identity": {
            "internal_redistribution_norm": internal_redistribution_norm,
            "local_surplus_matches_internal_transport_error": local_surplus_matches_transport_error,
            "internal_redistribution_global_sum_error": internal_redistribution_global_sum_error,
        },
        "passed": passed,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
