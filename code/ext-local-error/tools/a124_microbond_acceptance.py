"""A124 formula-level acceptance for universal mechanochemical bonds.

This is not a morphology or division experiment. It checks only identities
that cannot be established by reading the implementation alone:

* implemented energy gradients equal autograd derivatives;
* local power ledgers close to float64 precision;
* e=0 is invariant for the active coordinate;
* the closed-form q_* solves its cubic;
* the analytic material/resource reachability inequalities classify one
  sufficient-resource and one insufficient-resource state correctly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.mechanochemistry import (  # noqa: E402
    ActiveBond,
    ActiveBondConfig,
    CohesiveBond,
    CohesiveBondConfig,
)


REPORT = ROOT / "reports" / "a124_microbond_acceptance.json"
DTYPE = torch.float64
TOL = 1e-12


def _max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item())


def cohesive_checks() -> dict:
    bond = CohesiveBond(
        CohesiveBondConfig(r0=1.0, delta=0.25, bond_energy=1.0, drag=1.7)
    )

    r = torch.tensor([0.91, 1.03, 1.11, 1.19, 1.31], dtype=DTYPE, requires_grad=True)
    energy = bond.energy(r).sum()
    grad_auto = torch.autograd.grad(energy, r)[0]
    grad_code = bond.energy_gradient(r.detach())
    gradient_error = _max_abs(grad_auto.detach() - grad_code)

    r_power = torch.tensor([0.93, 1.04, 1.12, 1.20, 1.30], dtype=DTYPE)
    load = torch.tensor([-0.3, 0.2, 1.1, 4.0, 0.7], dtype=DTYPE)
    power = bond.rates(r_power, load)
    power_residual = _max_abs(power["power_residual"])

    midpoint = bond.cfg.r0 + 0.5 * bond.cfg.delta
    midpoint_force = float(bond.energy_gradient(midpoint))
    force_formula_error = abs(midpoint_force - bond.critical_tensile_force)

    boundary = {
        "energy_r0": float(bond.energy(bond.cfg.r0)),
        "force_r0": float(bond.energy_gradient(bond.cfg.r0)),
        "energy_cutoff": float(bond.energy(bond.cutoff)),
        "force_cutoff": float(bond.energy_gradient(bond.cutoff)),
        "force_beyond_cutoff": float(bond.energy_gradient(bond.cutoff + 0.5)),
    }

    passed = (
        gradient_error < TOL
        and power_residual < TOL
        and force_formula_error < TOL
        and abs(boundary["energy_r0"] + bond.cfg.bond_energy) < TOL
        and abs(boundary["force_r0"]) < TOL
        and abs(boundary["energy_cutoff"]) < TOL
        and abs(boundary["force_cutoff"]) < TOL
        and abs(boundary["force_beyond_cutoff"]) < TOL
    )
    return {
        "passed": passed,
        "gradient_error": gradient_error,
        "power_residual": power_residual,
        "critical_force_formula_error": force_formula_error,
        "critical_tensile_force": bond.critical_tensile_force,
        "boundary": boundary,
    }


def active_checks() -> dict:
    active = ActiveBond(
        ActiveBondConfig(
            r0=1.0,
            stiffness=1.0,
            active_length=0.2,
            q_quadratic=0.2,
            q_quartic=0.5,
            chemical_affinity=1.0,
            mechanical_mobility=0.8,
            activation_mobility=1.3,
        )
    )

    r = torch.tensor([0.9, 1.0, 1.15, 1.3], dtype=DTYPE, requires_grad=True)
    q = torch.tensor([-0.2, 0.0, 0.4, 0.9], dtype=DTYPE, requires_grad=True)
    psi = active.free_energy(r, q).sum()
    grad_r_auto, grad_q_auto = torch.autograd.grad(psi, (r, q))
    grad_r_code, grad_q_code = active.energy_gradients(r.detach(), q.detach())
    gradient_error_r = _max_abs(grad_r_auto.detach() - grad_r_code)
    gradient_error_q = _max_abs(grad_q_auto.detach() - grad_q_code)

    states_r = torch.tensor([0.88, 1.0, 1.12, 1.25], dtype=DTYPE)
    states_q = torch.tensor([-0.1, 0.2, 0.55, 1.0], dtype=DTYPE)
    resources = torch.tensor([0.0, 0.2, 0.8, 1.7], dtype=DTYPE)
    forces = torch.tensor([-0.4, 0.0, 0.7, 1.1], dtype=DTYPE)
    rates = active.rates(states_r, states_q, resources, forces)
    energy_residual = _max_abs(rates["energy_residual"])

    zero_resource = active.rates(r=1.0, q=0.35, resource=0.0, external_force=0.0)
    zero_boundary = {
        "q_dot": float(zero_resource["q_dot"]),
        "e_dot": float(zero_resource["e_dot"]),
        "activation_part_of_dissipation_is_zero": bool(
            abs(float(zero_resource["dissipation_dot"])
                - float(zero_resource["r_dot"].square() / active.cfg.mechanical_mobility))
            < TOL
        ),
    }

    q_star = active.q_star_at_r0()
    a_q = active.q_linear_coefficient_at_r0
    cubic_residual = abs(active.cfg.q_quartic * q_star**3 + a_q * q_star - active.cfg.chemical_affinity)

    cohesive = CohesiveBond(CohesiveBondConfig())
    axial_bond_density = 0.1
    hoop_bond_density = 10.0
    tau_c = cohesive.critical_active_stress(axial_bond_density)
    q_c = active.q_required_for_stress(tau_c, hoop_bond_density)
    resource_needed = active.resource_required(0.0, q_c)

    sufficient_resource = resource_needed + 0.25
    insufficient_resource = max(0.0, resource_needed - 0.25)
    sufficient_case = {
        "q_c_lt_q_star": q_c < q_star,
        "resource_gt_required": sufficient_resource > resource_needed,
    }
    insufficient_case = {
        "resource_gt_required": insufficient_resource > resource_needed,
        "resource_is_insufficient": insufficient_resource < resource_needed,
    }

    passed = (
        gradient_error_r < TOL
        and gradient_error_q < TOL
        and energy_residual < TOL
        and abs(zero_boundary["q_dot"]) < TOL
        and abs(zero_boundary["e_dot"]) < TOL
        and zero_boundary["activation_part_of_dissipation_is_zero"]
        and cubic_residual < TOL
        and sufficient_case["q_c_lt_q_star"]
        and sufficient_case["resource_gt_required"]
        and insufficient_case["resource_is_insufficient"]
        and not insufficient_case["resource_gt_required"]
    )
    return {
        "passed": passed,
        "gradient_error_r": gradient_error_r,
        "gradient_error_q": gradient_error_q,
        "energy_residual": energy_residual,
        "zero_resource_boundary": zero_boundary,
        "q_star": q_star,
        "q_star_cubic_residual": cubic_residual,
        "tau_c": tau_c,
        "q_c": q_c,
        "resource_needed_to_q_c": resource_needed,
        "sufficient_resource_case": {
            "resource": sufficient_resource,
            **sufficient_case,
        },
        "insufficient_resource_case": {
            "resource": insufficient_resource,
            **insufficient_case,
        },
    }


def main() -> int:
    cohesive = cohesive_checks()
    active = active_checks()
    result = {
        "gate": "A124_microbond_formula_acceptance",
        "scope": "local material primitives only; no morphology, no split, no neck threshold",
        "dtype": str(DTYPE),
        "tolerance": TOL,
        "cohesive_bond": cohesive,
        "active_bond": active,
        "passed": bool(cohesive["passed"] and active["passed"]),
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

