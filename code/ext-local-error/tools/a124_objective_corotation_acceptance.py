"""Acceptance for THEORY.md §39 objective local rigid-spin transport.

Identity-only gate.  No lifetime-credit result, morphology run, division,
learning, training, parameter scan, or numerical tuning is performed.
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
from brain3.local_structure import LocalStructureField
from brain3.material_world import MaterialWorld, MaterialWorldConfig

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_objective_corotation_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def omega_matrix(omega: float) -> torch.Tensor:
    return torch.tensor([[0.0, -omega], [omega, 0.0]], dtype=DTYPE)


def rigid_velocity(x: torch.Tensor, omega: float, translation=(0.0, 0.0)) -> torch.Tensor:
    J = omega_matrix(omega)
    t = torch.tensor(translation, dtype=DTYPE)
    return torch.einsum("ab,nb->na", J, x) + t


def main() -> int:
    eps = torch.finfo(DTYPE).eps

    # 1) One finite-range bond must recover the complete rigid angular velocity.
    one_x = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DTYPE)
    one_world = MaterialWorld(one_x, torch.ones(2, dtype=DTYPE), cfg=MaterialWorldConfig())
    omega_one = 7.0 / 5.0
    spin_one = one_world.local_rigid_spin(rigid_velocity(one_x, omega_one))
    expected_one = omega_matrix(omega_one).expand_as(spin_one)
    err_one_bond = max_abs(spin_one - expected_one)

    # 2) Multi-bond rigid rotation on HEX7 must give the same omega at every site.
    hex_world, _ = build_hex7_fixture(dtype=DTYPE)
    omega_hex = -11.0 / 8.0
    spin_hex = hex_world.local_rigid_spin(rigid_velocity(hex_world.positions, omega_hex))
    expected_hex = omega_matrix(omega_hex).expand_as(spin_hex)
    err_hex_rigid = max_abs(spin_hex - expected_hex)

    # 3) Pure translation has zero relative velocity and therefore zero spin.
    translation = torch.tensor([13.0 / 7.0, -5.0 / 9.0], dtype=DTYPE)
    v_translation = translation.repeat(hex_world.n_material, 1)
    spin_translation = hex_world.local_rigid_spin(v_translation)
    err_translation = max_abs(spin_translation)

    # 4) Proper global coordinate rotation covariance for a generic velocity field.
    theta = 0.371
    c, s = math.cos(theta), math.sin(theta)
    Q = torch.tensor([[c, -s], [s, c]], dtype=DTYPE)
    v_generic = torch.tensor(
        [
            [0.11, -0.31], [0.73, 0.08], [-0.27, 0.44], [0.19, -0.62],
            [0.51, 0.37], [-0.46, -0.21], [0.07, 0.58],
        ],
        dtype=DTYPE,
    )
    spin_generic = hex_world.local_rigid_spin(v_generic)
    rotated_world = MaterialWorld(
        torch.einsum("ab,nb->na", Q, hex_world.positions),
        hex_world.resources.detach().clone(),
        cohesive=hex_world.cohesive,
        cfg=hex_world.cfg,
        structure_cfg=hex_world.structure.cfg,
    )
    v_rot = torch.einsum("ab,nb->na", Q, v_generic)
    spin_rot = rotated_world.local_rigid_spin(v_rot)
    cov_target = torch.einsum("ab,nbc,dc->nad", Q, spin_generic, Q)
    err_rotation_covariance = max_abs(spin_rot - cov_target)

    # The same coordinate rotation must carry the tensor-transport law itself.
    tensor_hex = torch.zeros((hex_world.n_material, 2, 2), dtype=DTYPE)
    for i in range(hex_world.n_material):
        a = float(i + 1) / 19.0
        tensor_hex[i] = torch.tensor(
            [[1.0 + a, 0.17 * a], [0.17 * a, 0.6 + 0.23 * a]],
            dtype=DTYPE,
        )
    transport_hex = hex_world.structure.corotation_rate(tensor_hex, spin_generic)
    tensor_hex_rot = torch.einsum("ab,nbc,dc->nad", Q, tensor_hex, Q)
    transport_hex_rot = rotated_world.structure.corotation_rate(tensor_hex_rot, spin_rot)
    transport_cov_target = torch.einsum("ab,nbc,dc->nad", Q, transport_hex, Q)
    err_tensor_rotation_covariance = max_abs(transport_hex_rot - transport_cov_target)

    # 5) Tensor transport equals d/dt [R(t) T R(t)^T] at t=0 analytically.
    field = LocalStructureField(1, 2, dtype=DTYPE)
    omega_t = 9.0 / 7.0
    spin = omega_matrix(omega_t).reshape(1, 2, 2)
    T = torch.tensor([[[2.0, 0.0], [0.0, 5.0]]], dtype=DTYPE)
    transport = field.corotation_rate(T, spin)
    expected_transport = spin @ T - T @ spin
    err_tensor_derivative = max_abs(transport - expected_transport)
    err_tensor_symmetry = max_abs(transport - transport.transpose(-1, -2))
    err_trace = max_abs(torch.diagonal(transport, dim1=-2, dim2=-1).sum(-1))
    err_norm_derivative = max_abs((T * transport).sum(dim=(-2, -1)))
    # For diagonal T the eigenvectors are coordinate axes; first eigenvalue rates
    # are simply the diagonal entries of the perturbation and must be zero.
    err_eigenvalue_derivative = max_abs(torch.diagonal(transport, dim1=-2, dim2=-1))

    # 6) S/P/Ghat/descriptor all use the same material-frame transport.
    field.S[0] = torch.tensor([[2.0, 0.5], [0.5, 3.0]], dtype=DTYPE)
    field.P[0] = torch.tensor([[0.4, -0.2], [-0.2, 0.7]], dtype=DTYPE)
    field.G_hat[0] = torch.tensor([[1.1, 0.3], [0.3, -0.2]], dtype=DTYPE)
    field._probe_zeta_tilde[0] = torch.tensor([[0.2, 0.1], [0.1, -0.1]], dtype=DTYPE)
    all_transport = field.objective_transport_rates(spin)
    err_shared_transport = max(
        max_abs(all_transport["persistent"] - field.corotation_rate(field.S, spin)),
        max_abs(all_transport["probe"] - field.corotation_rate(field.P, spin)),
        max_abs(all_transport["credit"] - field.corotation_rate(field.G_hat, spin)),
        max_abs(all_transport["probe_descriptor"] - field.corotation_rate(field._probe_zeta_tilde, spin)),
    )

    # 7) Pure corotation carries no structure principal.  Set Ghat=0 so the
    # material growth/removal rate vanishes and only the transport remains.
    field.G_hat.zero_()
    rates = field.structure_rates(torch.ones(1, dtype=DTYPE), spin=spin)
    err_principal_zero = max_abs(rates["resource_dot"])
    err_structure_sum = max_abs(
        rates["structure_dot"] - rates["material_structure_dot"] - rates["corotation_dot"]
    )
    err_material_rate_zero = max_abs(rates["material_structure_dot"])
    err_corotation_trace = max_abs(
        torch.diagonal(rates["corotation_dot"], dim1=-2, dim2=-1).sum(-1)
    )

    # 8) A completely isolated unit has no observable local material frame.
    isolated = MaterialWorld(
        torch.tensor([[0.2, -0.4]], dtype=DTYPE),
        torch.ones(1, dtype=DTYPE),
    )
    err_isolated_zero_spin = max_abs(
        isolated.local_rigid_spin(torch.tensor([[0.7, -0.3]], dtype=DTYPE))
    )

    scale = max(
        1.0,
        abs(omega_one), abs(omega_hex), abs(omega_t),
        max_abs(v_generic), max_abs(field.S), max_abs(field.P),
    )
    # Every tested scalar is a short sum/product over at most 7 neighbours / 2D
    # tensor coordinates.  This operation-count envelope is deliberately much
    # larger than the observed roundoff and contains no physical tolerance.
    roundoff_bound = 4096.0 * eps * scale

    errors = {
        "single_bond_full_omega": err_one_bond,
        "hex7_rigid_rotation_full_omega": err_hex_rigid,
        "pure_translation_zero_spin": err_translation,
        "proper_rotation_covariance": err_rotation_covariance,
        "tensor_transport_rotation_covariance": err_tensor_rotation_covariance,
        "tensor_corotation_analytic_derivative": err_tensor_derivative,
        "tensor_transport_symmetric": err_tensor_symmetry,
        "tensor_trace_derivative_zero": err_trace,
        "tensor_frobenius_norm_derivative_zero": err_norm_derivative,
        "tensor_eigenvalue_first_derivative_zero": err_eigenvalue_derivative,
        "all_directional_states_share_transport": err_shared_transport,
        "pure_corotation_structure_principal_zero": err_principal_zero,
        "structure_rate_splits_material_plus_corotation": err_structure_sum,
        "zero_credit_material_structure_rate_zero": err_material_rate_zero,
        "corotation_trace_zero": err_corotation_trace,
        "isolated_unit_zero_spin": err_isolated_zero_spin,
        "derived_roundoff_bound": roundoff_bound,
    }
    checks = {
        "single_bond_recovers_complete_omega": err_one_bond <= roundoff_bound,
        "multi_bond_rigid_rotation_recovers_complete_omega": err_hex_rigid <= roundoff_bound,
        "pure_translation_gives_zero_spin": err_translation <= roundoff_bound,
        "global_proper_rotation_covariant": err_rotation_covariance <= roundoff_bound,
        "tensor_transport_global_rotation_covariant": err_tensor_rotation_covariance <= roundoff_bound,
        "tensor_transport_matches_objective_derivative": err_tensor_derivative <= roundoff_bound,
        "tensor_transport_preserves_symmetry_trace_norm_eigenvalues_to_first_order": max(
            err_tensor_symmetry, err_trace, err_norm_derivative, err_eigenvalue_derivative
        ) <= roundoff_bound,
        "S_P_Ghat_descriptor_share_same_spin": err_shared_transport <= roundoff_bound,
        "pure_corotation_has_zero_structure_principal": err_principal_zero <= roundoff_bound,
        "structure_rate_decomposition_identity": max(err_structure_sum, err_material_rate_zero, err_corotation_trace) <= roundoff_bound,
        "isolated_unit_has_zero_spin": err_isolated_zero_spin <= roundoff_bound,
    }
    report = {
        "gate": "A124_objective_local_rigid_spin_corotation_identity",
        "scope": "identity only; no lifetime-credit result, morphology, division, learning, training, or parameter scan",
        "canonical_weight": "existing LocalStructureField.contact_kernel with existing cohesive cutoff",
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
