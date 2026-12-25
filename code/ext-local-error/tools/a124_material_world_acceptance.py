"""Formula/representation acceptance for the A124 fixed-N material world.

This is not a growth or division experiment.  It checks only identities of
the representation that theory already fixed:

* pair forces equal minus the gradient of the implicit cohesive energy;
* internal forces sum to zero;
* overdamped potential-energy loss equals mechanical dissipation;
* read-only connectivity follows finite interaction support;
* component mass/resource partitions exactly preserve global totals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.material_world import MaterialWorld, MaterialWorldConfig  # noqa: E402
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig  # noqa: E402


REPORT = ROOT / "reports" / "a124_material_world_acceptance.json"
DTYPE = torch.float64
TOL = 1e-12


def main() -> int:
    cohesive = CohesiveBond(
        CohesiveBondConfig(r0=1.0, delta=0.25, bond_energy=1.0, drag=1.0)
    )
    cfg = MaterialWorldConfig(mass_per_unit=0.4, drag=1.7)

    positions = torch.tensor(
        [[0.0, 0.0], [1.08, 0.03], [2.16, -0.02], [4.0, 0.4]],
        dtype=DTYPE,
        requires_grad=True,
    )
    resources = torch.tensor([0.2, 0.4, 0.7, 1.1], dtype=DTYPE)
    world = MaterialWorld(positions, resources, cohesive=cohesive, cfg=cfg)

    energy = world.cohesive_energy()
    grad = torch.autograd.grad(energy, positions, create_graph=False)[0]
    force = world.cohesive_forces()
    force_gradient_error = float(torch.max(torch.abs(force + grad)).item())
    net_internal_force = float(torch.linalg.vector_norm(force.sum(dim=0)).item())

    rates = world.mechanical_rates()
    velocity = rates["velocity"]
    actual_energy_rate = (grad.detach() * velocity).sum()
    power_residual = float(
        torch.abs(actual_energy_rate + rates["dissipation_power"]).item()
    )

    components = world.connected_components()
    masses = world.component_masses(components)
    resource_parts = world.component_resources(components)
    mass_partition_error = abs(sum(masses) - world.total_material_mass)
    resource_partition_error = abs(sum(resource_parts) - float(resources.sum().item()))

    # Pure representation check: the physical finite-support graph changes
    # component count when one geometric gap crosses the same universal r_c.
    connected_positions = torch.tensor(
        [[0.0, 0.0], [1.1, 0.0], [2.2, 0.0], [3.3, 0.0]], dtype=DTYPE
    )
    separated_positions = torch.tensor(
        [[0.0, 0.0], [1.1, 0.0], [2.5, 0.0], [3.6, 0.0]], dtype=DTYPE
    )
    connected_world = MaterialWorld(connected_positions, cohesive=cohesive, cfg=cfg)
    separated_world = MaterialWorld(separated_positions, cohesive=cohesive, cfg=cfg)
    connected_components = connected_world.connected_components()
    separated_components = separated_world.connected_components()

    topology_ok = (
        len(connected_components) == 1
        and len(separated_components) == 2
        and sorted(len(c) for c in separated_components) == [2, 2]
    )

    passed = (
        force_gradient_error < TOL
        and net_internal_force < TOL
        and power_residual < TOL
        and mass_partition_error < TOL
        and resource_partition_error < TOL
        and topology_ok
        and world.n_material == connected_world.n_material == separated_world.n_material == 4
    )

    result = {
        "gate": "A124_material_world_representation_acceptance",
        "scope": "fixed-N local material identities only; no growth/division dynamics",
        "dtype": str(DTYPE),
        "tolerance": TOL,
        "force_gradient_error": force_gradient_error,
        "net_internal_force": net_internal_force,
        "mechanical_power_residual": power_residual,
        "components": [list(c) for c in components],
        "component_masses": masses,
        "mass_partition_error": mass_partition_error,
        "component_resources": resource_parts,
        "resource_partition_error": resource_partition_error,
        "topology_diagnostic": {
            "connected": [list(c) for c in connected_components],
            "separated": [list(c) for c in separated_components],
            "same_fixed_n_material": True,
            "passed": topology_ok,
        },
        "passed": passed,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

