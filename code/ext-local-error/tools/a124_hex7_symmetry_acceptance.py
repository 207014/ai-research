"""Runtime identity acceptance for THEORY.md §37 HEX7 D6 sector decomposition.

This is a read-only Jacobian/group-action identity test at one conservation-
constructed D6 interior witness.  It is not a credit-feedback result,
trajectory, morphology run, division, learning, training, or parameter scan.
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
from brain3.hex7_reduced import d6_tensor_field
from brain3.hex7_symmetry import build_hex7_symmetry_operators, fourier_projector
from brain3.material_world import MaterialWorld
from brain3.mixed_response import MixedResponseInspector
from brain3.spatial_resource import SpatialResourceField

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_hex7_symmetry_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def matrix_power(a: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.eye(a.shape[0], dtype=a.dtype, device=a.device)
    for _ in range(n):
        out = out @ a
    return out


def main() -> int:
    base_world, base_field = build_hex7_fixture(dtype=DTYPE)

    # Same conservation-constructed nondegenerate interior witness as the
    # §36 reduced-base identity acceptance.
    a = torch.tensor(2041.0 / 2048.0, dtype=DTYPE)
    s_c = torch.tensor(1.0 / 32.0, dtype=DTYPE)
    s_r = torch.tensor(1.0 / 64.0, dtype=DTYPE)
    s_t = torch.tensor(1.0 / 128.0, dtype=DTYPE)
    e_c = torch.tensor(3.0 / 4.0, dtype=DTYPE)
    e_b = torch.tensor(29.0 / 32.0, dtype=DTYPE)
    C = torch.tensor(1.0 / 4.0, dtype=DTYPE)
    compression_storage = 12.0 * 0.5 * base_world.cohesive.compression_stiffness * (1.0 - a) ** 2
    source = torch.tensor(2.0, dtype=DTYPE) - compression_storage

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
    ins = MixedResponseInspector(world, field)
    ops = build_hex7_symmetry_operators(ins)
    z = ins.base_state
    s = ins.base_structure_coordinates
    jac = ins.first_jacobians(z, s)

    I_z = torch.eye(ins.n_state, dtype=DTYPE)
    I_s = torch.eye(ins.n_probe, dtype=DTYPE)
    I_h = torch.eye(7, dtype=DTYPE)

    # Group identities.
    group_errors = {
        "Tz_orthogonal": max_abs(ops.T_z.T @ ops.T_z - I_z),
        "Ts_orthogonal": max_abs(ops.T_S.T @ ops.T_S - I_s),
        "Th_orthogonal": max_abs(ops.T_h.T @ ops.T_h - I_h),
        "Tz_order_6": max_abs(matrix_power(ops.T_z, 6) - I_z),
        "Ts_order_6": max_abs(matrix_power(ops.T_S, 6) - I_s),
        "Th_order_6": max_abs(matrix_power(ops.T_h, 6) - I_h),
        "Kz_square": max_abs(ops.K_z @ ops.K_z - I_z),
        "Ks_square": max_abs(ops.K_S @ ops.K_S - I_s),
        "Kh_square": max_abs(ops.K_h @ ops.K_h - I_h),
        "Kz_Tz_Kz_equals_Tz_inverse": max_abs(ops.K_z @ ops.T_z @ ops.K_z - matrix_power(ops.T_z, 5)),
        "Ks_Ts_Ks_equals_Ts_inverse": max_abs(ops.K_S @ ops.T_S @ ops.K_S - matrix_power(ops.T_S, 5)),
        "Kh_Th_Kh_equals_Th_inverse": max_abs(ops.K_h @ ops.T_h @ ops.K_h - matrix_power(ops.T_h, 5)),
    }

    base_errors = {
        "rotation_state_invariance": max_abs(ops.T_z @ z - z),
        "rotation_structure_invariance": max_abs(ops.T_S @ s - s),
        "reflection_state_invariance": max_abs(ops.K_z @ z - z),
        "reflection_structure_invariance": max_abs(ops.K_S @ s - s),
    }

    rotation_jacobian_errors = {
        "Fz": max_abs(ops.T_z @ jac.F_z - jac.F_z @ ops.T_z),
        "FS": max_abs(ops.T_z @ jac.F_S - jac.F_S @ ops.T_S),
        "FP": max_abs(ops.T_z @ jac.F_P - jac.F_P @ ops.T_S),
        "hz": max_abs(ops.T_h @ jac.h_z - jac.h_z @ ops.T_z),
        "hS": max_abs(ops.T_h @ jac.h_S - jac.h_S @ ops.T_S),
        "hP": max_abs(ops.T_h @ jac.h_P - jac.h_P @ ops.T_S),
        "principal_Q": max_abs(ops.T_z @ jac.Q - jac.Q @ ops.T_S),
    }
    reflection_jacobian_errors = {
        "Fz": max_abs(ops.K_z @ jac.F_z - jac.F_z @ ops.K_z),
        "FS": max_abs(ops.K_z @ jac.F_S - jac.F_S @ ops.K_S),
        "FP": max_abs(ops.K_z @ jac.F_P - jac.F_P @ ops.K_S),
        "hz": max_abs(ops.K_h @ jac.h_z - jac.h_z @ ops.K_z),
        "hS": max_abs(ops.K_h @ jac.h_S - jac.h_S @ ops.K_S),
        "hP": max_abs(ops.K_h @ jac.h_P - jac.h_P @ ops.K_S),
        "principal_Q": max_abs(ops.K_z @ jac.Q - jac.Q @ ops.K_S),
    }

    expected_z = [6, 5, 4, 4, 4, 5]
    expected_s = [4, 3, 4, 3, 4, 3]
    projector_rows = []
    projector_error = 0.0
    partition_z = torch.zeros((ins.n_state, ins.n_state), dtype=torch.complex128)
    partition_s = torch.zeros((ins.n_probe, ins.n_probe), dtype=torch.complex128)
    Pz_all, Ps_all = [], []
    for m in range(6):
        Pz = fourier_projector(ops.T_z, m)
        Ps = fourier_projector(ops.T_S, m)
        Pz_all.append(Pz); Ps_all.append(Ps)
        partition_z += Pz; partition_s += Ps
        ez = max_abs(Pz @ Pz - Pz)
        es = max_abs(Ps @ Ps - Ps)
        hz = max_abs(Pz.conj().T - Pz)
        hs = max_abs(Ps.conj().T - Ps)
        projector_error = max(projector_error, ez, es, hz, hs)
        tz = torch.trace(Pz)
        ts = torch.trace(Ps)
        projector_rows.append(
            {
                "m": m,
                "trace_fast_real": float(tz.real.item()),
                "trace_fast_imag": float(tz.imag.item()),
                "expected_fast_rank": expected_z[m],
                "trace_structure_real": float(ts.real.item()),
                "trace_structure_imag": float(ts.imag.item()),
                "expected_structure_rank": expected_s[m],
                "fast_idempotence_error": ez,
                "structure_idempotence_error": es,
            }
        )
    projector_error = max(
        projector_error,
        max_abs(partition_z - torch.eye(ins.n_state, dtype=torch.complex128)),
        max_abs(partition_s - torch.eye(ins.n_probe, dtype=torch.complex128)),
    )
    orthogonality_error = 0.0
    reflection_projector_error = 0.0
    for m in range(6):
        for n in range(6):
            if m != n:
                orthogonality_error = max(
                    orthogonality_error,
                    max_abs(Pz_all[m] @ Pz_all[n]),
                    max_abs(Ps_all[m] @ Ps_all[n]),
                )
        target = (-m) % 6
        reflection_projector_error = max(
            reflection_projector_error,
            max_abs(ops.K_z.to(torch.complex128) @ Pz_all[m] @ ops.K_z.to(torch.complex128) - Pz_all[target]),
            max_abs(ops.K_S.to(torch.complex128) @ Ps_all[m] @ ops.K_S.to(torch.complex128) - Ps_all[target]),
        )

    trace_rank_error = 0.0
    for row in projector_rows:
        trace_rank_error = max(
            trace_rank_error,
            abs(row["trace_fast_real"] - row["expected_fast_rank"]),
            abs(row["trace_fast_imag"]),
            abs(row["trace_structure_real"] - row["expected_structure_rank"]),
            abs(row["trace_structure_imag"]),
        )

    all_scales = [
        1.0,
        max_abs(jac.F_z), max_abs(jac.F_S), max_abs(jac.F_P),
        max_abs(jac.h_z), max_abs(jac.h_S), max_abs(jac.h_P), max_abs(jac.Q),
    ]
    scale = max(all_scales)
    eps = torch.finfo(DTYPE).eps
    # Conservative operation-count roundoff envelope: each tested product/sum
    # has dimension <=49 and at most a few dozen elementary float operations
    # per entry; 2^16*eps*scale is far above observed representation error but
    # contains no physical/model tolerance.
    roundoff_bound = 65536.0 * eps * scale

    maxima = {
        "group": max(group_errors.values()),
        "base": max(base_errors.values()),
        "rotation_jacobian": max(rotation_jacobian_errors.values()),
        "reflection_jacobian": max(reflection_jacobian_errors.values()),
        "projector": projector_error,
        "projector_orthogonality": orthogonality_error,
        "reflection_projector": reflection_projector_error,
        "trace_rank": trace_rank_error,
    }
    checks = {
        "group_rotation_reflection_identities_roundoff_only": bool(maxima["group"] <= roundoff_bound),
        "D6_witness_invariant_under_rotation_and_reflection": bool(maxima["base"] <= roundoff_bound),
        "full_runtime_rotation_jacobians_intertwine": bool(maxima["rotation_jacobian"] <= roundoff_bound),
        "full_runtime_reflection_jacobians_intertwine": bool(maxima["reflection_jacobian"] <= roundoff_bound),
        "principal_transaction_intertwines": bool(
            rotation_jacobian_errors["principal_Q"] <= roundoff_bound
            and reflection_jacobian_errors["principal_Q"] <= roundoff_bound
        ),
        "fourier_projectors_idempotent_hermitian_partition": bool(maxima["projector"] <= roundoff_bound),
        "fourier_projectors_mutually_orthogonal": bool(maxima["projector_orthogonality"] <= roundoff_bound),
        "reflection_maps_m_to_6_minus_m": bool(maxima["reflection_projector"] <= roundoff_bound),
        "projector_traces_match_preregistered_sector_ranks": bool(maxima["trace_rank"] <= roundoff_bound),
        "closed_real_dimension_check_49": bool(10 + 2 * 8 + 2 * 8 + 7 == 49 == ins.n_state + ins.n_probe),
    }

    report = {
        "gate": "A124_HEX7_D6_runtime_symmetry_projector_identity",
        "scope": "single algebraic D6 interior witness; read-only Jacobian/group identity only; no lifetime-credit feedback result, trajectory, morphology, division, learning, training, or scan",
        "dimensions": {"fast_state": ins.n_state, "structure": ins.n_probe, "closed_real": ins.n_state + ins.n_probe},
        "expected_sector_ranks": {"fast": expected_z, "structure": expected_s, "closed_m0_m1_m2_m3": [10, 8, 8, 7]},
        "errors": {
            "group": group_errors,
            "base_invariance": base_errors,
            "rotation_jacobians": rotation_jacobian_errors,
            "reflection_jacobians": reflection_jacobian_errors,
            "projector_max": projector_error,
            "projector_orthogonality_max": orthogonality_error,
            "reflection_projector_max": reflection_projector_error,
            "trace_rank_max": trace_rank_error,
            "derived_roundoff_bound": roundoff_bound,
            "scale_used": scale,
        },
        "projector_rows": projector_rows,
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
