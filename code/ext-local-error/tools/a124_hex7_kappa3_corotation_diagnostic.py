"""Read-only corrected kappa_3 diagnostic for THEORY.md §38-§39.

NOT A CERTIFICATE.  Computes only the pre-registered scalar
    kappa_3 = D_H D_P V
for alternating radial persistent H_3R and owner-local radial P_R, with S/P
material-frame corotation included in the causal future.  No m1/m2 scan,
morphology run, division, learning/training, or physical parameter scan.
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
from brain3.mechanochemistry import CohesiveBond
from brain3.mixed_response import MixedResponseInspector

DTYPE = torch.float64
RHO = 1.0
HORIZON = 6.0
STEP = 0.025
OWNER = 1  # boundary k=0
REPORT = ROOT / "reports" / "a124_hex7_kappa3_corotation_diagnostic.json"


class CompressionChartBond(CohesiveBond):
    """Smooth one-sided extension carrying the r<r0 derivative through r=r0."""

    def energy_gradient(self, r):
        r_t = torch.as_tensor(r, dtype=DTYPE)
        comp = self.compression_stiffness * (r_t - float(self.cfg.r0))
        return torch.where(r_t < self.cutoff, comp, torch.zeros_like(r_t))


def directions(ins: MixedResponseInspector):
    positions = ins.unpack_state(ins.base_state)[0]
    H = torch.zeros((ins.n_material, 2, 2), dtype=DTYPE)
    for k in range(6):
        i = 1 + k
        n = positions[i] / torch.linalg.vector_norm(positions[i])
        H[i] = (1.0 if k % 2 == 0 else -1.0) * torch.outer(n, n)
    P = torch.zeros_like(H)
    n0 = positions[OWNER] / torch.linalg.vector_norm(positions[OWNER])
    P[OWNER] = torch.outer(n0, n0)
    return ins.probe_coordinates(H), ins.probe_coordinates(P)


def radial_fourier_probe(ins: MixedResponseInspector, m: int) -> torch.Tensor:
    """Exact real radial cosine probe P_m on the six boundary sites."""
    positions = ins.unpack_state(ins.base_state)[0]
    tensor = torch.zeros((ins.n_material, 2, 2), dtype=DTYPE)
    for k in range(6):
        i = 1 + k
        n = positions[i] / torch.linalg.vector_norm(positions[i])
        tensor[i] = math.cos(m * k * math.pi / 3.0) * torch.outer(n, n)
    return ins.probe_coordinates(tensor)


def mixed_lifetime_scalar(
    ins: MixedResponseInspector,
    H: torch.Tensor,
    P: torch.Tensor,
    A_x: torch.Tensor,
    x_reference: torch.Tensor,
) -> float:
    eps = torch.zeros((), dtype=DTYPE, requires_grad=True)
    delta = torch.zeros((), dtype=DTYPE, requires_grad=True)
    V = lifetime_value(ins, eps, delta, H, P, A_x, x_reference)
    g_probe = torch.autograd.grad(V, delta, create_graph=True)[0]
    mixed = torch.autograd.grad(g_probe, eps, create_graph=False)[0]
    return float(mixed.detach().item())


def lifetime_value(
    ins: MixedResponseInspector,
    epsilon: torch.Tensor,
    delta: torch.Tensor,
    H: torch.Tensor,
    P: torch.Tensor,
    A_x: torch.Tensor,
    x_reference: torch.Tensor,
) -> torch.Tensor:
    nz = ins.n_state
    x_size = ins._x_size
    Q = ins.initial_debit_matrix()
    z = ins.base_state + delta * (Q @ P)
    s = epsilon * H
    p = delta * P
    value = torch.zeros((), dtype=DTYPE)
    eye_x = torch.eye(x_size, dtype=DTYPE)
    implicit = eye_x - STEP * A_x

    n_steps = int(round(HORIZON / STEP))
    for k in range(n_steps):
        t = k * STEP
        z_rate, s_rate, p_rate = ins.objective_causal_rates(z, s, p)
        # During a surviving probe, operating surplus equals the material free-
        # resource fast rate; no structure growth principal is present here.
        h_owner = z_rate[ins._e_start + OWNER]
        weight = math.exp(-RHO * t) - math.exp(-RHO * (t + STEP))
        value = value + weight * h_owner

        # IMEX only for the already-identified stiff compression mechanical
        # block.  Remaining canonical fast terms and objective tensor transport
        # use their actual rates.  This is diagnostic arithmetic, not a model
        # change and not a strict certificate.
        dx = z[:x_size] - x_reference
        remainder_x = z_rate[:x_size] - A_x @ dx
        dx_next = torch.linalg.solve(implicit, dx + STEP * remainder_x)
        z = torch.cat([
            x_reference + dx_next,
            z[x_size:] + STEP * z_rate[x_size:],
        ])
        s = s + STEP * s_rate
        p = p + STEP * p_rate
    return value


def main() -> int:
    world, field = build_hex7_fixture(dtype=DTYPE)
    world.cohesive = CompressionChartBond(world.cohesive.cfg)
    ins = MixedResponseInspector(world, field)
    H, P = directions(ins)

    zero_s = torch.zeros(ins.n_probe, dtype=DTYPE)
    first = ins.first_jacobians(
        state=ins.base_state,
        structure_coordinates=zero_s,
        create_graph=False,
    )
    A_x = first.F_z[: ins._x_size, : ins._x_size].detach()
    x_reference = ins.base_state[: ins._x_size].detach()

    eps = torch.zeros((), dtype=DTYPE, requires_grad=True)
    delta = torch.zeros((), dtype=DTYPE, requires_grad=True)
    V = lifetime_value(ins, eps, delta, H, P, A_x, x_reference)
    g_probe = torch.autograd.grad(V, delta, create_graph=True)[0]
    kappa = torch.autograd.grad(g_probe, eps, create_graph=False)[0]

    # THEORY §39.9 exact owner-local Fourier identity:
    # P_R=P_0/6+P_1/3+P_2/3+P_3/6.  These remain float diagnostics only, but
    # recording all four full-precision values closes the audit trail and lets
    # the diagnostic sum be compared against the owner-local scalar without
    # relying on rounded console output.
    sector_weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    sector_values = []
    for m, weight in enumerate(sector_weights):
        Pm = radial_fourier_probe(ins, m) * weight
        sector_values.append(mixed_lifetime_scalar(ins, H, Pm, A_x, x_reference))
    sector_sum = sum(sector_values)
    owner_value = float(kappa.detach().item())

    report = {
        "gate": "A124_HEX7_kappa3_COROTATION_DIAGNOSTIC_ONLY",
        "proof_status": "NOT_A_CERTIFICATE",
        "scope": "only pre-registered H_3R x owner-local P_R mixed lifetime scalar with objective S/P corotation; no m1/m2 scan, morphology, division, learning/training, or physical parameter scan",
        "controls": {
            "tau_p": 1.0,
            "rho": RHO,
            "horizon": HORIZON,
            "diagnostic_step": STEP,
        },
        "owner": OWNER,
        "H3R_frobenius_norm_sq": float(torch.dot(H, H).item()),
        "probe_trace": float(torch.trace(ins.probe_tensor(P)[OWNER]).item()),
        "G_tau_dot_P_diagnostic": float(g_probe.detach().item()),
        "kappa_3_corrected_diagnostic": owner_value,
        "kappa_3_weighted_sector_diagnostic": {
            "m0": sector_values[0],
            "m1": sector_values[1],
            "m2": sector_values[2],
            "m3": sector_values[3],
            "sum": sector_sum,
            "owner_local": owner_value,
            "sum_minus_owner_local": sector_sum - owner_value,
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
