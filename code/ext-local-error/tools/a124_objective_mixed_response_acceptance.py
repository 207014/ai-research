"""Mixed-order objective-transport identity acceptance for THEORY.md §39.4/§39.7.

Read-only derivative identities only.  No lifetime-credit sign, morphology,
division, learning, training, scan, or parameter tuning is performed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.material_world import MaterialWorld
from brain3.mixed_response import MixedResponseInspector
from brain3.spatial_resource import SpatialResourceField

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_objective_mixed_response_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def h3_radial_tensor() -> torch.Tensor:
    out = torch.zeros((7, 2, 2), dtype=DTYPE)
    for k in range(6):
        th = k * math.pi / 3.0
        n = torch.tensor([math.cos(th), math.sin(th)], dtype=DTYPE)
        out[1 + k] = ((-1.0) ** k) * torch.outer(n, n)
    return out


def local_radial_probe() -> torch.Tensor:
    out = torch.zeros((7, 2, 2), dtype=DTYPE)
    out[1, 0, 0] = 1.0
    return out


def main() -> int:
    base_world, base_field = build_hex7_fixture(dtype=DTYPE)

    # Stay strictly on the smooth compression chart while preserving D6 symmetry.
    a = torch.tensor(2041.0 / 2048.0, dtype=DTYPE)
    positions = base_world.positions.detach().clone()
    positions[1:] = a * positions[1:]
    world = MaterialWorld(
        positions,
        torch.ones(7, dtype=DTYPE),
        cohesive=base_world.cohesive,
        cfg=base_world.cfg,
        structure_cfg=base_world.structure.cfg,
        structure=torch.zeros_like(base_world.structure.S),
    )
    field = SpatialResourceField(
        base_field.positions,
        base_field.volumes,
        base_field.C.detach().clone(),
        base_field.G,
        source_inventory=base_field.source.detach().clone(),
        source_weights=base_field.source_weights,
        loss_weights=base_field.loss_weights,
        cfg=base_field.cfg,
    )
    ins = MixedResponseInspector(world, field)
    z = ins.base_state.detach().clone()
    s0 = torch.zeros(ins.n_probe, dtype=DTYPE)
    p0 = torch.zeros(ins.n_probe, dtype=DTYPE)
    H_tensor = h3_radial_tensor()
    P_tensor = local_radial_probe()
    H = ins.probe_coordinates(H_tensor)
    P = ins.probe_coordinates(P_tensor)

    jac = ins.first_jacobians(z, s0, create_graph=False)
    vel_H = (jac.F_S @ H)[: ins.n_material * ins.d].reshape(ins.n_material, ins.d)
    vel_P = (jac.F_P @ P)[: ins.n_material * ins.d].reshape(ins.n_material, ins.d)

    base_obj_world, _ = ins._objects_mixed(z, s0, p0)
    spin_Y = base_obj_world.local_rigid_spin(vel_H)
    spin_X = base_obj_world.local_rigid_spin(vel_P)
    expected_US_dot = ins.probe_coordinates(
        base_obj_world.structure.corotation_rate(H_tensor, spin_X)
    )
    expected_UP_dot = ins.probe_coordinates(
        base_obj_world.structure.corotation_rate(P_tensor, spin_Y)
    )

    def dP_sdot(ss: torch.Tensor) -> torch.Tensor:
        def sdot_of_p(pp: torch.Tensor) -> torch.Tensor:
            return ins.objective_causal_rates(z, ss, pp)[1]
        return torch.autograd.functional.jvp(
            sdot_of_p, p0, P, create_graph=True, strict=False
        )[1]

    def dP_pdot(ss: torch.Tensor) -> torch.Tensor:
        def pdot_of_p(pp: torch.Tensor) -> torch.Tensor:
            return ins.objective_causal_rates(z, ss, pp)[2]
        return torch.autograd.functional.jvp(
            pdot_of_p, p0, P, create_graph=True, strict=False
        )[1]

    mixed_US = torch.autograd.functional.jvp(
        dP_sdot, s0, H, create_graph=False, strict=False
    )[1]
    mixed_UP = torch.autograd.functional.jvp(
        dP_pdot, s0, H, create_graph=False, strict=False
    )[1]

    err_US = max_abs(mixed_US - expected_US_dot)
    err_UP = max_abs(mixed_UP - expected_UP_dot)
    err_H3_spin_zero = max_abs(spin_Y)
    err_UP_zero = max_abs(expected_UP_dot)

    # Pure objective transport is trace-free, so neither mixed orientation state
    # can carry structure/probe principal inventory.
    US_tensor = ins.structure_tensor(mixed_US)
    UP_tensor = ins.structure_tensor(mixed_UP)
    err_US_trace = max_abs(torch.diagonal(US_tensor, dim1=-2, dim2=-1).sum(-1))
    err_UP_trace = max_abs(torch.diagonal(UP_tensor, dim1=-2, dim2=-1).sum(-1))

    # U_S must be genuinely present for the local radial probe, otherwise the
    # acceptance would pass vacuously while omitting the root-fix channel.
    US_norm = float(torch.linalg.vector_norm(mixed_US).item())

    eps = torch.finfo(DTYPE).eps
    scale = max(1.0, max_abs(jac.F_S), max_abs(jac.F_P), max_abs(vel_P), US_norm)
    roundoff_bound = 65536.0 * eps * scale

    errors = {
        "mixed_S_transport_vs_OmegaX_H": err_US,
        "mixed_P_transport_vs_OmegaY_P": err_UP,
        "H3R_first_spin_zero": err_H3_spin_zero,
        "H3R_UP_channel_zero": err_UP_zero,
        "US_trace_zero": err_US_trace,
        "UP_trace_zero": err_UP_trace,
        "US_norm_nonzero": US_norm,
        "derived_roundoff_bound": roundoff_bound,
    }
    checks = {
        "DHD_P_Sdot_equals_commutator_OmegaX_H": err_US <= roundoff_bound,
        "DHD_P_Pdot_equals_commutator_OmegaY_P": err_UP <= roundoff_bound,
        "H3R_first_spin_is_exactly_zero_up_to_roundoff": err_H3_spin_zero <= roundoff_bound,
        "pre_registered_H3R_has_no_UP_channel": err_UP_zero <= roundoff_bound,
        "objective_mixed_transport_has_zero_trace": max(err_US_trace, err_UP_trace) <= roundoff_bound,
        "probe_induced_US_channel_is_nonzero": US_norm > roundoff_bound,
    }
    report = {
        "gate": "A124_objective_mixed_corotation_identity",
        "scope": "THEORY §39.4/§39.7 derivative identity only; no kappa_3 sign or morphology result",
        "compression_witness_radius": float(a.item()),
        "errors": errors,
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
