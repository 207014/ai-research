"""Formula identity acceptance for THEORY.md §36 HEX7 D6 reduction.

One conservation-constructed algebraic witness is evaluated through both the
8-scalar reduced formulas and the full existing runtime.  This is not a
trajectory, parameter scan, morphology run, credit result, or training run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.hex7_reduced import d6_tensor_field, reduced_rate
from brain3.material_world import MaterialWorld
from brain3.spatial_resource import SpatialResourceField

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_hex7_reduced_base_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def main() -> int:
    base_world, base_field = build_hex7_fixture(dtype=DTYPE)

    # Midpoint of the proved §35 radius interval [1017/1024,1].
    a = torch.tensor(2041.0 / 2048.0, dtype=DTYPE)
    s_c = torch.tensor(1.0 / 32.0, dtype=DTYPE)
    s_r = torch.tensor(1.0 / 64.0, dtype=DTYPE)
    s_t = torch.tensor(1.0 / 128.0, dtype=DTYPE)

    # Exact local principal transactions from the initial e=1 state.
    e_c = torch.tensor(1.0 - 8.0 / 32.0, dtype=DTYPE)        # 3/4
    e_b = torch.tensor(1.0 - 4.0 * (1.0 / 64.0 + 1.0 / 128.0), dtype=DTYPE)  # 29/32
    C = torch.tensor(1.0 / 4.0, dtype=DTYPE)

    # 12 compression bonds store 12*(1/2)*96*(1-a)^2 above their minima.
    compression_storage = 12.0 * 0.5 * base_world.cohesive.compression_stiffness * (1.0 - a) ** 2
    source = torch.tensor(2.0, dtype=DTYPE) - compression_storage

    state = torch.stack([a, C, e_c, e_b, source, s_c, s_r, s_t])

    # Algebraic branch witness only: exercises positive and negative spectral
    # structure-rate branches; it is not a claimed physical G_tau value.
    credit = torch.tensor([1.5, -0.5, 1.25], dtype=DTYPE)
    reduced = reduced_rate(
        state,
        credit,
        structure_cfg=base_world.structure.cfg,
        resource_cfg=base_field.cfg,
        cohesive_cfg=base_world.cohesive.cfg,
    )

    positions = base_world.positions.detach().clone()
    positions[1:] = a * positions[1:]
    resources = torch.cat([e_c.reshape(1), e_b.repeat(6)])
    structure = d6_tensor_field(s_c, s_r, s_t)
    world = MaterialWorld(
        positions,
        resources,
        cohesive=base_world.cohesive,
        cfg=base_world.cfg,
        structure_cfg=base_world.structure.cfg,
        structure=structure,
    )
    world.structure.G_hat = d6_tensor_field(credit[0], credit[1], credit[2])

    field = SpatialResourceField(
        base_field.positions,
        base_field.volumes,
        C.repeat(6),
        base_field.G,
        source_inventory=source,
        source_weights=base_field.source_weights,
        loss_weights=base_field.loss_weights,
        cfg=base_field.cfg,
    )

    mech = world.mechanical_rates()
    transport = world.spatial_resource_rates(field)
    structure_rates = world.structure.structure_rates(world.resources)

    ring_unit = base_world.positions[1:]
    radial_velocity = torch.einsum("ij,ij->i", mech["velocity"][1:], ring_unit)
    tangential = torch.stack([-ring_unit[:, 1], ring_unit[:, 0]], dim=1)
    tangential_velocity = torch.einsum("ij,ij->i", mech["velocity"][1:], tangential)

    full_material_rate = (
        transport["material_rate"]
        + mech["resource_rate"]
        + structure_rates["resource_dot"]
    )
    Sdot = structure_rates["structure_dot"]
    s_c_dot_full = torch.trace(Sdot[0]) / 2.0
    s_r_dot_full = torch.einsum("bi,bij,bj->b", ring_unit, Sdot[1:], ring_unit)
    s_t_dot_full = torch.einsum("bi,bij,bj->b", tangential, Sdot[1:], tangential)

    full_state_rate = torch.stack(
        [
            radial_velocity.mean(),
            transport["environment_rate"].mean(),
            full_material_rate[0],
            full_material_rate[1:].mean(),
            transport["source_rate"],
            s_c_dot_full,
            s_r_dot_full.mean(),
            s_t_dot_full.mean(),
        ]
    )

    state_rate_error = max_abs(full_state_rate - reduced["state_rate"])
    component_errors = {
        "a_dot": abs(float(radial_velocity.mean().item() - reduced["state_rate"][0].item())),
        "environment_rate": abs(float(transport["environment_rate"].mean().item() - reduced["state_rate"][1].item())),
        "center_transport": abs(float(transport["material_rate"][0].item() - reduced["transport_center"].item())),
        "boundary_transport": abs(float(transport["material_rate"][1:].mean().item() - reduced["transport_boundary"].item())),
        "center_active_work": abs(float(mech["resource_work_rate"][0].item() - reduced["active_work_center"].item())),
        "boundary_active_work": abs(float(mech["resource_work_rate"][1:].mean().item() - reduced["active_work_boundary"].item())),
        "center_maintenance": abs(float((-mech["resource_maintenance_rate"][0]).item() - reduced["maintenance_center"].item())),
        "boundary_maintenance": abs(float((-mech["resource_maintenance_rate"][1:].mean()).item() - reduced["maintenance_boundary"].item())),
        "center_principal": abs(float(structure_rates["resource_dot"][0].item() - reduced["principal_center"].item())),
        "boundary_principal": abs(float(structure_rates["resource_dot"][1:].mean().item() - reduced["principal_boundary"].item())),
        "source_rate": abs(float(transport["source_rate"].item() - reduced["state_rate"][4].item())),
        "outflow_rate": abs(float(transport["outflow_rate"].item() - reduced["outflow_rate"].item())),
    }
    max_component_error = max(component_errors.values())

    d6_spread = max(
        max_abs(radial_velocity - radial_velocity.mean()),
        max_abs(tangential_velocity),
        max_abs(mech["velocity"][0]),
        max_abs(transport["environment_rate"] - transport["environment_rate"].mean()),
        max_abs(full_material_rate[1:] - full_material_rate[1:].mean()),
        max_abs(s_r_dot_full - s_r_dot_full.mean()),
        max_abs(s_t_dot_full - s_t_dot_full.mean()),
    )

    # Witness construction identities: local material principal is exact, and
    # the source debit accounts for the stored compression energy.
    material_plus_structure = (
        e_c + 6.0 * e_b + 4.0 * (2.0 * s_c + 6.0 * (s_r + s_t))
    )
    initial_mechanical_resource_total = 2.0 + 1.5 + 7.0 - 12.0
    witness_mechanical_resource_total = (
        source + 6.0 * C + e_c + 6.0 * e_b
        + 4.0 * (2.0 * s_c + 6.0 * (s_r + s_t))
        + (-12.0 + compression_storage)
    )

    scale = max(
        1.0,
        max_abs(full_state_rate),
        max_abs(reduced["state_rate"]),
        max(abs(v) for v in component_errors.values()),
    )
    eps = torch.finfo(DTYPE).eps
    roundoff_bound = 16384.0 * eps * scale

    checks = {
        "witness_material_resource_plus_structure_principal_equals_initial_7": bool(abs(float(material_plus_structure.item() - 7.0)) <= roundoff_bound),
        "witness_resource_plus_cohesive_storage_matches_initial_total": bool(abs(float(witness_mechanical_resource_total.item() - initial_mechanical_resource_total)) <= roundoff_bound),
        "full_runtime_remains_D6_invariant_to_roundoff": bool(d6_spread <= roundoff_bound),
        "reduced_state_rate_matches_full_runtime": bool(state_rate_error <= roundoff_bound),
        "all_named_subterms_match_full_runtime": bool(max_component_error <= roundoff_bound),
        "full_mechanical_ledger_roundoff_only": bool(abs(float(mech["mechanical_power_residual"].item())) <= roundoff_bound),
        "full_spatial_resource_ledger_roundoff_only": bool(abs(float(transport["conservation_residual"].item())) <= roundoff_bound),
    }

    report = {
        "gate": "A124_HEX7_D6_reduced_base_formula_identity",
        "scope": "single conservation-constructed algebraic identity witness only; no trajectory, lifetime-credit result, morphology run, division, learning, training, or parameter scan",
        "state_order": ["a", "C", "e_C", "e_B", "source", "s_C", "s_R", "s_T"],
        "witness": {
            "a": "2041/2048 (midpoint of proved §35 invariant interval)",
            "C": "1/4",
            "e_C": "3/4",
            "e_B": "29/32",
            "s_C": "1/32",
            "s_R": "1/64",
            "s_T": "1/128",
            "source": float(source.item()),
            "credit_branch_witness_only": [1.5, -0.5, 1.25],
        },
        "errors": {
            "state_rate_max_abs": state_rate_error,
            "named_component_errors": component_errors,
            "named_component_max_abs": max_component_error,
            "D6_symmetry_spread_max_abs": d6_spread,
            "derived_roundoff_bound": roundoff_bound,
        },
        "rates": {
            "reduced": [float(x) for x in reduced["state_rate"].tolist()],
            "full_runtime": [float(x) for x in full_state_rate.tolist()],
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
