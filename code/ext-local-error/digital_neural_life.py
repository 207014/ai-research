"""Canonical fixed-material digital neural life.

This module is the executable counterpart of THEORY.md §40.45--§40.58.
It deliberately has no Cell object, no grow/split callback, no parent/child
copy, no global neural readout, and no external population fitness selector.

A fixed set of material units carries every slow state.  Ordinary finite-range
material contact is simultaneously the mechanical body graph and the only
cross-material neural graph.  Growth is capture of previously free material;
scission is loss of ordinary pair support.

The model exposes continuous-time physical/material rates plus exact local
probe transactions and the discrete causal neural prediction/observation
map.  It does not hide a generic explicit-Euler material integrator: cone and
resource invariance are properties of the continuous model and must be kept by
the numerical solver used for a training run.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch

from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceField


Tensor = torch.Tensor


@dataclass(frozen=True)
class DigitalNeuralLifeConfig:
    """Frozen constitutive constants of the canonical digital material."""

    hidden_dim: int = 8
    observation_dim: int = 4
    genome_dim: int = 8
    hidden_tau: float = 1.0

    drag: float = 1.0
    kappa_s: float = 4.0
    e_half: float = 1.0
    active_force_scale: float = 1.0
    maintenance_rate: float = 0.10
    probe_max: float = 0.20
    probe_attempt_rate: float = 1.0
    probe_mean_lifetime: float = 1.0
    credit_gain: float = 0.05
    growth_mobility: float = 0.01
    removal_mobility: float = 0.01

    seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.observation_dim <= 0 or self.observation_dim > self.hidden_dim:
            raise ValueError("observation_dim must lie in [1, hidden_dim]")
        if self.genome_dim != self.hidden_dim:
            raise ValueError(
                "canonical genome_dim equals hidden_dim so the constitutive "
                "genome bias is a fixed identity embedding"
            )
        for name in (
            "hidden_tau",
            "drag",
            "kappa_s",
            "e_half",
            "active_force_scale",
            "probe_max",
            "probe_attempt_rate",
            "probe_mean_lifetime",
            "growth_mobility",
            "removal_mobility",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.maintenance_rate < 0.0:
            raise ValueError("maintenance_rate must be non-negative")
        if not (0.0 < self.credit_gain <= 1.0):
            raise ValueError("credit_gain must lie in (0,1]")

    @property
    def lambda_org(self) -> float:
        return self.maintenance_rate / self.kappa_s


# ---------------------------------------------------------------------------
# Convex organized-state primitives
# ---------------------------------------------------------------------------


def _sym(x: Tensor) -> Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


def _spectral_parts(x: Tensor) -> tuple[Tensor, Tensor]:
    x = _sym(x)
    evals, evecs = torch.linalg.eigh(x)
    pos = torch.clamp_min(evals, 0.0)
    neg = torch.clamp_min(-evals, 0.0)
    xp = (evecs * pos.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    xn = (evecs * neg.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return _sym(xp), _sym(xn)


def _lorentz_project(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Euclidean projection onto {(a,b): a>=||b||}."""
    r = torch.linalg.vector_norm(b, dim=-1)
    safe_r = torch.where(r > 0.0, r, torch.ones_like(r))
    inside = a >= r
    opposite = a <= -r
    scale = 0.5 * (a + r)
    mid_a = scale
    mid_b = (scale / safe_r).unsqueeze(-1) * b
    zero_a = torch.zeros_like(a)
    zero_b = torch.zeros_like(b)
    out_a = torch.where(inside, a, torch.where(opposite, zero_a, mid_a))
    out_b = torch.where(
        inside.unsqueeze(-1),
        b,
        torch.where(opposite.unsqueeze(-1), zero_b, mid_b),
    )
    return out_a, out_b


def _lorentz_tangent_project(
    m: Tensor,
    p: Tensor,
    bm: Tensor,
    bp: Tensor,
) -> tuple[Tensor, Tensor]:
    """Project a vector onto the tangent cone of the Lorentz cone at (m,p)."""
    r = torch.linalg.vector_norm(p, dim=-1)
    eps = torch.finfo(p.dtype).eps
    scale = torch.maximum(torch.ones_like(m), torch.maximum(m.abs(), r))
    tol = 16.0 * eps * scale
    apex = (m.abs() <= tol) & (r <= tol)
    boundary = (~apex) & ((m - r).abs() <= tol)

    out_m = bm.clone()
    out_p = bp.clone()

    if bool(torch.any(apex)):
        am, ap = _lorentz_project(bm[apex], bp[apex])
        out_m[apex] = am
        out_p[apex] = ap

    if bool(torch.any(boundary)):
        n = p[boundary] / r[boundary].unsqueeze(-1)
        q = bm[boundary] - torch.einsum("ni,ni->n", n, bp[boundary])
        violate = q < 0.0
        if bool(torch.any(violate)):
            corr = 0.5 * q[violate]
            idx = torch.nonzero(boundary, as_tuple=False).flatten()[violate]
            out_m[idx] = bm[idx] - corr
            out_p[idx] = bp[idx] + corr.unsqueeze(-1) * n[violate]
    return out_m, out_p


def _psd_tangent_project_one(S: Tensor, B: Tensor) -> Tensor:
    S = _sym(S)
    B = _sym(B)
    evals, U = torch.linalg.eigh(S)
    eps = torch.finfo(S.dtype).eps
    tol = eps * S.shape[-1] * torch.linalg.matrix_norm(S, ord=2).clamp_min(1.0)
    support = evals > tol
    if bool(torch.all(support)):
        return B
    B_local = U.transpose(-1, -2) @ B @ U
    null = ~support
    if bool(torch.all(null)):
        Bp, _ = _spectral_parts(B_local.unsqueeze(0))
        return _sym(U @ Bp[0] @ U.transpose(-1, -2))
    idx = torch.nonzero(null, as_tuple=False).flatten()
    B_nn = B_local.index_select(0, idx).index_select(1, idx)
    B_nn_pos, _ = _spectral_parts(B_nn.unsqueeze(0))
    out = B_local.clone()
    out[idx[:, None], idx[None, :]] = B_nn_pos[0]
    return _sym(U @ out @ U.transpose(-1, -2))


def _l1_tangent_project(
    s: Tensor,
    a: Tensor,
    bs: Tensor,
    ba: Tensor,
) -> tuple[Tensor, Tensor]:
    """Tangent projection for the 2-D Lorentz cone s>=|a|."""
    eps = torch.finfo(s.dtype).eps
    scale = torch.maximum(torch.ones_like(s), torch.maximum(s.abs(), a.abs()))
    tol = 16.0 * eps * scale
    apex = (s.abs() <= tol) & (a.abs() <= tol)
    pos_boundary = (~apex) & ((s - a).abs() <= tol)
    neg_boundary = (~apex) & ((s + a).abs() <= tol)

    out_s = bs.clone()
    out_a = ba.clone()

    mag = ba.abs()
    inside = bs >= mag
    opposite = bs <= -mag
    mid = 0.5 * (bs + mag)
    apex_s = torch.where(inside, bs, torch.where(opposite, torch.zeros_like(bs), mid))
    apex_a = torch.where(
        inside,
        ba,
        torch.where(opposite, torch.zeros_like(ba), mid * torch.sign(ba)),
    )
    out_s = torch.where(apex, apex_s, out_s)
    out_a = torch.where(apex, apex_a, out_a)

    q_pos = bs - ba
    bad_pos = pos_boundary & (q_pos < 0.0)
    corr_pos = 0.5 * q_pos
    out_s = torch.where(bad_pos, bs - corr_pos, out_s)
    out_a = torch.where(bad_pos, ba + corr_pos, out_a)

    q_neg = bs + ba
    bad_neg = neg_boundary & (q_neg < 0.0)
    corr_neg = 0.5 * q_neg
    out_s = torch.where(bad_neg, bs - corr_neg, out_s)
    out_a = torch.where(bad_neg, ba - corr_neg, out_a)
    return out_s, out_a


class DigitalNeuralLife:
    """One fixed-material body/brain/life field.

    All arrays have a fixed material index.  Connected components are a
    read-only diagnostic of ordinary pair support and are never consulted by
    the dynamics.
    """

    SCHEMA = "digital-neural-life-v1"

    def __init__(
        self,
        positions: Tensor,
        resources: Tensor | None = None,
        *,
        cfg: DigitalNeuralLifeConfig | None = None,
        cohesive: CohesiveBond | None = None,
    ) -> None:
        if positions.ndim != 2 or positions.shape[0] < 1:
            raise ValueError("positions must have shape [n_material, spatial_dim]")
        if not torch.is_floating_point(positions):
            raise TypeError("positions must be floating point")
        self.cfg = cfg or DigitalNeuralLifeConfig()
        self.positions = positions.clone()
        self.n = int(positions.shape[0])
        self.spatial_dim = int(positions.shape[1])
        if self.spatial_dim < 1:
            raise ValueError("spatial_dim must be positive")
        self.dtype = positions.dtype
        self.device = positions.device
        self.cohesive = cohesive or CohesiveBond(CohesiveBondConfig())

        if resources is None:
            self.resources = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        else:
            if resources.shape != (self.n,):
                raise ValueError("resources must have shape [n_material]")
            if bool(torch.any(resources < 0.0)):
                raise ValueError("resources must be non-negative")
            self.resources = resources.to(dtype=self.dtype, device=self.device).clone()
        self.dissipation = torch.zeros_like(self.resources)

        # Persistent active material.
        self.S = torch.zeros(
            (self.n, self.spatial_dim, self.spatial_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.G_S = torch.zeros_like(self.S)
        self.polar_m = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        self.polar_p = torch.zeros(
            (self.n, self.spatial_dim), dtype=self.dtype, device=self.device
        )
        self.G_polar_m = torch.zeros_like(self.polar_m)
        self.G_polar_p = torch.zeros_like(self.polar_p)

        # Unbiased nematic probe.
        self.nematic_probe_active = torch.zeros(
            self.n, dtype=torch.bool, device=self.device
        )
        self.nematic_probe = torch.zeros_like(self.S)
        self.nematic_probe_capacity = torch.zeros_like(self.resources)
        self.nematic_probe_u = torch.zeros_like(self.resources)
        self.nematic_probe_descriptor = torch.zeros_like(self.S)
        self.nematic_probe_surplus = torch.zeros_like(self.resources)

        # Unbiased polar probe.
        self.polar_probe_active = torch.zeros(
            self.n, dtype=torch.bool, device=self.device
        )
        self.polar_probe_m = torch.zeros_like(self.resources)
        self.polar_probe_p = torch.zeros_like(self.polar_p)
        self.polar_probe_capacity = torch.zeros_like(self.resources)
        self.polar_probe_u = torch.zeros_like(self.resources)
        self.polar_probe_v = torch.zeros_like(self.polar_p)
        self.polar_probe_surplus = torch.zeros_like(self.resources)

        # Heritable program.  z is composition; h is its organized amount.
        self.genome_h = torch.zeros_like(self.resources)
        self.genome_z = torch.zeros(
            (self.n, self.cfg.genome_dim), dtype=self.dtype, device=self.device
        )
        self.G_genome = torch.zeros_like(self.genome_z)

        # Temporary genome mutation probe.
        self.genome_probe_active = torch.zeros(
            self.n, dtype=torch.bool, device=self.device
        )
        self.genome_probe_index = torch.full(
            (self.n,), -1, dtype=torch.long, device=self.device
        )
        self.genome_probe_sign = torch.zeros_like(self.resources)
        self.genome_probe_capacity = torch.zeros_like(self.resources)
        self.genome_probe_u = torch.zeros_like(self.resources)
        self.genome_probe_amount = torch.zeros_like(self.resources)
        self.genome_probe_surplus = torch.zeros_like(self.resources)

        # Local continuous neural field.
        h = self.cfg.hidden_dim
        o = self.cfg.observation_dim
        q = self.spatial_dim
        self.H = torch.zeros((self.n, h), dtype=self.dtype, device=self.device)

        self.A0_s = torch.zeros((self.n, h, h), dtype=self.dtype, device=self.device)
        self.A0 = torch.zeros_like(self.A0_s)
        self.AN_s = torch.zeros(
            (self.n, self.n, h, h), dtype=self.dtype, device=self.device
        )
        self.AN = torch.zeros_like(self.AN_s)
        self.AC_s = torch.zeros(
            (self.n, h, h, q), dtype=self.dtype, device=self.device
        )
        self.AC = torch.zeros_like(self.AC_s)
        self.P_s = torch.zeros((self.n, o, h), dtype=self.dtype, device=self.device)
        self.P = torch.zeros_like(self.P_s)
        self.M_s = torch.zeros((self.n, q, h), dtype=self.dtype, device=self.device)
        self.M = torch.zeros_like(self.M_s)
        self.G_M_s = torch.zeros_like(self.M_s)
        self.G_M_a = torch.zeros_like(self.M)

        # One causal motor-coefficient probe per material at a time.
        self.motor_probe_active = torch.zeros(
            self.n, dtype=torch.bool, device=self.device
        )
        self.motor_probe_out = torch.full(
            (self.n,), -1, dtype=torch.long, device=self.device
        )
        self.motor_probe_hidden = torch.full(
            (self.n,), -1, dtype=torch.long, device=self.device
        )
        self.motor_probe_sign = torch.zeros_like(self.resources)
        self.motor_probe_capacity = torch.zeros_like(self.resources)
        self.motor_probe_u = torch.zeros_like(self.resources)
        self.motor_probe_amount = torch.zeros_like(self.resources)
        self.motor_probe_surplus = torch.zeros_like(self.resources)

        # Command is a temporary transaction, not a second actuator.
        self.command_active = False
        self.command_descriptor = torch.zeros(
            (self.n, q), dtype=self.dtype, device=self.device
        )
        self.command_m = torch.zeros_like(self.resources)
        self.command_p = torch.zeros_like(self.polar_p)
        self.command_principal = torch.zeros_like(self.resources)

        # Exploration is a local metastable descriptor refreshed with tau_p.
        self.motor_exploration = torch.zeros_like(self.polar_p)

        # Last causal neural phase, retained only until the matching observation.
        self._prediction_open = False
        self._H_before = torch.zeros_like(self.H)
        self._H_pred = torch.zeros_like(self.H)
        self._u_pred = torch.zeros_like(self.H)
        self._last_prediction = torch.zeros(
            (self.n, o), dtype=self.dtype, device=self.device
        )

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(self.cfg.seed))
        self._validate_no_coincident_material()

    # ------------------------------------------------------------------
    # Universal local constitutive maps
    # ------------------------------------------------------------------

    @property
    def lambda_org(self) -> float:
        return self.cfg.lambda_org

    def phi(self, e: Tensor | None = None) -> Tensor:
        x = self.resources if e is None else torch.as_tensor(
            e, dtype=self.dtype, device=self.device
        )
        return x / (x + float(self.cfg.e_half))

    def pair_geometry(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.n < 2:
            empty_l = torch.empty(0, dtype=torch.long, device=self.device)
            empty_v = torch.empty((0, self.spatial_dim), dtype=self.dtype, device=self.device)
            empty = torch.empty(0, dtype=self.dtype, device=self.device)
            return empty_l, empty_l.clone(), empty_v, empty, empty_v
        ij = torch.triu_indices(self.n, self.n, offset=1, device=self.device)
        i, j = ij[0], ij[1]
        disp = self.positions[j] - self.positions[i]
        distance = torch.linalg.vector_norm(disp, dim=-1)
        direction = disp / distance.unsqueeze(-1)
        return i, j, disp, distance, direction

    def contact_matrix(self) -> Tensor:
        delta = self.positions[:, None, :] - self.positions[None, :, :]
        r2 = delta.square().sum(dim=-1)
        rc2 = float(self.cohesive.cutoff) ** 2
        q2 = r2 / rc2
        k = torch.where(r2 < rc2, (1.0 - q2).square(), torch.zeros_like(r2))
        eye = torch.eye(self.n, dtype=self.dtype, device=self.device)
        return k * (1.0 - eye)

    def _validate_no_coincident_material(self) -> None:
        if self.n < 2:
            return
        _, _, _, r, _ = self.pair_geometry()
        if bool(torch.any(r == 0.0)):
            raise ValueError("coincident material units have undefined pair direction")

    def _safe_probe_capacity(self, e: Tensor) -> Tensor:
        pmax = float(self.cfg.probe_max)
        kappa = float(self.cfg.kappa_s)
        return pmax * e / (e + kappa * pmax)

    def genome_effective(self) -> Tensor:
        z = self.genome_z.clone()
        active = torch.nonzero(self.genome_probe_active, as_tuple=False).flatten()
        if active.numel() > 0:
            k = self.genome_probe_index[active]
            delta = self.genome_probe_sign[active] * self.genome_probe_amount[active]
            z[active, k] += delta
        return z

    def genome_bias(self) -> Tensor:
        # Fixed identity embedding.  It is constitutive, not learned and not a
        # task mask.  Blank h=z=0 therefore gives exactly zero bias.
        return self.genome_effective()

    def effective_motor(self) -> Tensor:
        M = self.M.clone()
        active = torch.nonzero(self.motor_probe_active, as_tuple=False).flatten()
        if active.numel() > 0:
            out = self.motor_probe_out[active]
            hid = self.motor_probe_hidden[active]
            delta = self.motor_probe_sign[active] * self.motor_probe_amount[active]
            M[active, out, hid] += delta
        return M

    # ------------------------------------------------------------------
    # Read-only topology diagnostics
    # ------------------------------------------------------------------

    def interaction_edges(self) -> list[tuple[int, int]]:
        if self.n < 2:
            return []
        i, j, _, r, _ = self.pair_geometry()
        mask = r < float(self.cohesive.cutoff)
        return [
            (int(a), int(b))
            for a, b in zip(i[mask].tolist(), j[mask].tolist(), strict=True)
        ]

    def connected_components(self) -> tuple[tuple[int, ...], ...]:
        parent = list(range(self.n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for a, b in self.interaction_edges():
            union(a, b)
        groups: dict[int, list[int]] = {}
        for i in range(self.n):
            groups.setdefault(find(i), []).append(i)
        return tuple(tuple(v) for v in groups.values())

    # ------------------------------------------------------------------
    # Probe transactions.  Principal is debited/refunded atomically.
    # ------------------------------------------------------------------

    def begin_nematic_probe(self, index: int) -> Tensor:
        i = int(index)
        if bool(self.nematic_probe_active[i]):
            raise RuntimeError("nematic probe already active")
        cap = self._safe_probe_capacity(self.resources[i])
        if not bool(cap > 0.0):
            raise RuntimeError("nematic probe has zero resource-safe capacity")
        v = torch.randn(
            self.spatial_dim, dtype=self.dtype, device=self.device, generator=self._rng
        )
        v = v / torch.linalg.vector_norm(v)
        u = torch.rand((), dtype=self.dtype, device=self.device, generator=self._rng)
        q = cap * u
        principal = float(self.cfg.kappa_s) * q
        self.resources[i] -= principal
        vv = v[:, None] * v[None, :]
        eye = torch.eye(self.spatial_dim, dtype=self.dtype, device=self.device)
        self.nematic_probe_active[i] = True
        self.nematic_probe[i] = q * vv
        self.nematic_probe_capacity[i] = cap
        self.nematic_probe_u[i] = u
        self.nematic_probe_descriptor[i] = u * vv - eye / (2.0 * self.spatial_dim)
        self.nematic_probe_surplus[i] = 0.0
        return -principal

    def finish_nematic_probe(self, index: int) -> dict[str, Tensor]:
        i = int(index)
        if not bool(self.nematic_probe_active[i]):
            raise RuntimeError("no active nematic probe")
        principal = float(self.cfg.kappa_s) * torch.trace(self.nematic_probe[i])
        self.resources[i] += principal
        outcome = self.nematic_probe_surplus[i] / float(self.cfg.probe_mean_lifetime)
        cap = self.nematic_probe_capacity[i]
        raw = self.nematic_probe_descriptor[i] * (outcome / cap)
        d = self.spatial_dim
        tr = torch.trace(raw)
        iso = (tr / d) * torch.eye(d, dtype=self.dtype, device=self.device)
        traceless = raw - iso
        sample = (3.0 * d * (d + 2.0) / 2.0) * traceless + (12.0 * d) * iso
        beta = float(self.cfg.credit_gain)
        self.G_S[i] = _sym((1.0 - beta) * self.G_S[i] + beta * sample)
        self.nematic_probe_active[i] = False
        self.nematic_probe[i].zero_()
        self.nematic_probe_capacity[i] = 0.0
        self.nematic_probe_u[i] = 0.0
        self.nematic_probe_descriptor[i].zero_()
        self.nematic_probe_surplus[i] = 0.0
        return {"refund": principal, "credit_sample": sample.clone()}

    def begin_polar_probe(self, index: int) -> Tensor:
        i = int(index)
        if bool(self.polar_probe_active[i]):
            raise RuntimeError("polar probe already active")
        cap = self._safe_probe_capacity(self.resources[i])
        if not bool(cap > 0.0):
            raise RuntimeError("polar probe has zero resource-safe capacity")
        v = torch.randn(
            self.spatial_dim, dtype=self.dtype, device=self.device, generator=self._rng
        )
        v = v / torch.linalg.vector_norm(v)
        u = torch.rand((), dtype=self.dtype, device=self.device, generator=self._rng)
        q = cap * u
        principal = float(self.cfg.kappa_s) * q
        self.resources[i] -= principal
        self.polar_probe_active[i] = True
        self.polar_probe_m[i] = q
        self.polar_probe_p[i] = q * v
        self.polar_probe_capacity[i] = cap
        self.polar_probe_u[i] = u
        self.polar_probe_v[i] = v
        self.polar_probe_surplus[i] = 0.0
        return -principal

    def finish_polar_probe(self, index: int) -> dict[str, Tensor]:
        i = int(index)
        if not bool(self.polar_probe_active[i]):
            raise RuntimeError("no active polar probe")
        principal = float(self.cfg.kappa_s) * self.polar_probe_m[i]
        self.resources[i] += principal
        outcome = self.polar_probe_surplus[i] / float(self.cfg.probe_mean_lifetime)
        cap = self.polar_probe_capacity[i]
        u = self.polar_probe_u[i]
        v = self.polar_probe_v[i]
        sample_m = (12.0 / cap) * (u - 0.5) * outcome
        sample_p = (3.0 * self.spatial_dim / cap) * u * v * outcome
        beta = float(self.cfg.credit_gain)
        self.G_polar_m[i] = (1.0 - beta) * self.G_polar_m[i] + beta * sample_m
        self.G_polar_p[i] = (1.0 - beta) * self.G_polar_p[i] + beta * sample_p
        self.polar_probe_active[i] = False
        self.polar_probe_m[i] = 0.0
        self.polar_probe_p[i].zero_()
        self.polar_probe_capacity[i] = 0.0
        self.polar_probe_u[i] = 0.0
        self.polar_probe_v[i].zero_()
        self.polar_probe_surplus[i] = 0.0
        return {
            "refund": principal,
            "credit_sample_m": sample_m.clone(),
            "credit_sample_p": sample_p.clone(),
        }

    def begin_genome_probe(self, index: int) -> Tensor:
        i = int(index)
        if bool(self.genome_probe_active[i]):
            raise RuntimeError("genome probe already active")
        k = int(
            torch.randint(
                self.cfg.genome_dim,
                (),
                device=self.device,
                generator=self._rng,
            ).item()
        )
        plus = self.genome_h[i] - self.genome_z[i, k]
        minus = self.genome_h[i] + self.genome_z[i, k]
        feasible: list[float] = []
        if bool(plus > 0.0):
            feasible.append(1.0)
        if bool(minus > 0.0):
            feasible.append(-1.0)
        if not feasible:
            raise RuntimeError("genome probe has no nonzero feasible direction")
        if len(feasible) == 2:
            pick = int(
                torch.randint(2, (), device=self.device, generator=self._rng).item()
            )
            sign = feasible[pick]
        else:
            sign = feasible[0]
        margin = plus if sign > 0.0 else minus
        pmax = float(self.cfg.probe_max)
        kappa = float(self.cfg.kappa_s)
        e = self.resources[i]
        cap = pmax * margin * e / (e + kappa * pmax * margin)
        if not bool(cap > 0.0):
            raise RuntimeError("genome probe has zero resource-safe capacity")
        u = torch.rand((), dtype=self.dtype, device=self.device, generator=self._rng)
        amount = cap * u
        principal = kappa * amount
        self.resources[i] -= principal
        self.genome_probe_active[i] = True
        self.genome_probe_index[i] = k
        self.genome_probe_sign[i] = sign
        self.genome_probe_capacity[i] = cap
        self.genome_probe_u[i] = u
        self.genome_probe_amount[i] = amount
        self.genome_probe_surplus[i] = 0.0
        return -principal

    def finish_genome_probe(self, index: int) -> dict[str, Tensor]:
        i = int(index)
        if not bool(self.genome_probe_active[i]):
            raise RuntimeError("no active genome probe")
        k = int(self.genome_probe_index[i].item())
        sign = self.genome_probe_sign[i]
        cap = self.genome_probe_capacity[i]
        u = self.genome_probe_u[i]
        amount = self.genome_probe_amount[i]
        principal = float(self.cfg.kappa_s) * amount
        self.resources[i] += principal
        outcome = self.genome_probe_surplus[i] / float(self.cfg.probe_mean_lifetime)
        sample = (
            float(self.cfg.genome_dim)
            * sign
            * (12.0 / cap)
            * (u - 0.5)
            * outcome
        )
        beta = float(self.cfg.credit_gain)
        self.G_genome[i, k] = (1.0 - beta) * self.G_genome[i, k] + beta * sample
        self.genome_probe_active[i] = False
        self.genome_probe_index[i] = -1
        self.genome_probe_sign[i] = 0.0
        self.genome_probe_capacity[i] = 0.0
        self.genome_probe_u[i] = 0.0
        self.genome_probe_amount[i] = 0.0
        self.genome_probe_surplus[i] = 0.0
        return {"refund": principal, "credit_sample": sample.clone()}

    def begin_motor_coefficient_probe(self, index: int) -> Tensor:
        i = int(index)
        if bool(self.motor_probe_active[i]):
            raise RuntimeError("motor coefficient probe already active")
        out = int(
            torch.randint(
                self.spatial_dim, (), device=self.device, generator=self._rng
            ).item()
        )
        hid = int(
            torch.randint(
                self.cfg.hidden_dim, (), device=self.device, generator=self._rng
            ).item()
        )
        sign = 1.0 if bool(
            torch.rand((), dtype=self.dtype, device=self.device, generator=self._rng) < 0.5
        ) else -1.0
        cap = self._safe_probe_capacity(self.resources[i])
        if not bool(cap > 0.0):
            raise RuntimeError("motor probe has zero resource-safe capacity")
        u = torch.rand((), dtype=self.dtype, device=self.device, generator=self._rng)
        amount = cap * u
        principal = float(self.cfg.kappa_s) * amount
        self.resources[i] -= principal
        self.motor_probe_active[i] = True
        self.motor_probe_out[i] = out
        self.motor_probe_hidden[i] = hid
        self.motor_probe_sign[i] = sign
        self.motor_probe_capacity[i] = cap
        self.motor_probe_u[i] = u
        self.motor_probe_amount[i] = amount
        self.motor_probe_surplus[i] = 0.0
        return -principal

    def finish_motor_coefficient_probe(self, index: int) -> dict[str, Tensor]:
        i = int(index)
        if not bool(self.motor_probe_active[i]):
            raise RuntimeError("no active motor coefficient probe")
        out = int(self.motor_probe_out[i].item())
        hid = int(self.motor_probe_hidden[i].item())
        sign = self.motor_probe_sign[i]
        cap = self.motor_probe_capacity[i]
        u = self.motor_probe_u[i]
        amount = self.motor_probe_amount[i]
        principal = float(self.cfg.kappa_s) * amount
        self.resources[i] += principal
        outcome = self.motor_probe_surplus[i] / float(self.cfg.probe_mean_lifetime)
        ys = (12.0 / cap) * (u - 0.5) * outcome
        ya = (3.0 / cap) * u * sign * outcome
        beta = float(self.cfg.credit_gain)
        self.G_M_s[i, out, hid] = (
            (1.0 - beta) * self.G_M_s[i, out, hid] + beta * ys
        )
        self.G_M_a[i, out, hid] = (
            (1.0 - beta) * self.G_M_a[i, out, hid] + beta * ya
        )
        self.motor_probe_active[i] = False
        self.motor_probe_out[i] = -1
        self.motor_probe_hidden[i] = -1
        self.motor_probe_sign[i] = 0.0
        self.motor_probe_capacity[i] = 0.0
        self.motor_probe_u[i] = 0.0
        self.motor_probe_amount[i] = 0.0
        self.motor_probe_surplus[i] = 0.0
        return {"refund": principal, "credit_sample_s": ys, "credit_sample_a": ya}

    # ------------------------------------------------------------------
    # Motor command: one constitutive polar channel, no policy actuator.
    # ------------------------------------------------------------------

    def refresh_motor_exploration(self, mask: Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            if mask.shape != (self.n,):
                raise ValueError("exploration mask must have shape [n_material]")
        count = int(mask.sum().item())
        if count == 0:
            return
        self.motor_exploration[mask] = torch.randn(
            (count, self.spatial_dim),
            dtype=self.dtype,
            device=self.device,
            generator=self._rng,
        )

    def begin_command(self) -> Tensor:
        if self.command_active:
            raise RuntimeError("command transaction already active")
        M = self.effective_motor()
        y = torch.einsum("nqh,nh->nq", M, self.H) + self.motor_exploration
        norm = torch.linalg.vector_norm(y, dim=-1)
        c = y / (1.0 + norm).unsqueeze(-1)
        cap = self._safe_probe_capacity(self.resources)
        m = cap * torch.linalg.vector_norm(c, dim=-1)
        p = cap.unsqueeze(-1) * c
        principal = float(self.cfg.kappa_s) * m
        self.resources = self.resources - principal
        if bool(torch.any(self.resources < 0.0)):
            raise RuntimeError("resource-safe command construction violated positivity")
        self.command_active = True
        self.command_descriptor = c
        self.command_m = m
        self.command_p = p
        self.command_principal = principal
        return c.clone()

    def finish_command(self) -> Tensor:
        if not self.command_active:
            raise RuntimeError("no command transaction is active")
        refund = self.command_principal.clone()
        self.resources = self.resources + refund
        self.command_active = False
        self.command_descriptor.zero_()
        self.command_m.zero_()
        self.command_p.zero_()
        self.command_principal.zero_()
        return refund

    # ------------------------------------------------------------------
    # Mechanics/resource/material continuous rates
    # ------------------------------------------------------------------

    def _cohesive_forces(self) -> tuple[Tensor, Tensor]:
        forces = torch.zeros_like(self.positions)
        if self.n < 2:
            return forces, torch.zeros((), dtype=self.dtype, device=self.device)
        i, j, _, r, n = self.pair_geometry()
        grad = self.cohesive.energy_gradient(r)
        fij = grad.unsqueeze(-1) * n
        forces.index_add_(0, i, fij)
        forces.index_add_(0, j, -fij)
        return forces, self.cohesive.energy(r).sum()

    def _nematic_pair_terms(self, phi: Tensor) -> dict[str, Tensor]:
        forces = torch.zeros_like(self.positions)
        resource_work = torch.zeros_like(self.resources)
        if self.n < 2:
            return {
                "force": forces,
                "resource_work": resource_work,
                "active_power": torch.zeros((), dtype=self.dtype, device=self.device),
            }
        i, j, _, r, n = self.pair_geometry()
        q = r / float(self.cohesive.cutoff)
        kernel = torch.where(
            r < float(self.cohesive.cutoff),
            (1.0 - q.square()).square(),
            torch.zeros_like(r),
        )
        T = self.S + self.nematic_probe
        proj_i = torch.einsum("pi,pij,pj->p", n, T[i], n)
        proj_j = torch.einsum("pi,pij,pj->p", n, T[j], n)
        fi = float(self.cfg.active_force_scale) * phi[i] * kernel * proj_i
        fj = float(self.cfg.active_force_scale) * phi[j] * kernel * proj_j
        pair = (fi + fj).unsqueeze(-1) * n
        forces.index_add_(0, i, pair)
        forces.index_add_(0, j, -pair)
        return {
            "force": forces,
            "pair_i": i,
            "pair_j": j,
            "direction": n,
            "fi": fi,
            "fj": fj,
            "resource_work": resource_work,
        }

    def _local_spin(self, velocity: Tensor, contact: Tensor) -> Tensor:
        if self.spatial_dim != 2:
            return torch.zeros(
                (self.n, self.spatial_dim, self.spatial_dim),
                dtype=self.dtype,
                device=self.device,
            )
        spin = torch.zeros((self.n, 2, 2), dtype=self.dtype, device=self.device)
        if self.n < 2:
            return spin
        i, j, disp, r, _ = self.pair_geometry()
        w = contact[i, j]
        dv = velocity[j] - velocity[i]
        perp = torch.stack((-disp[:, 1], disp[:, 0]), dim=-1)
        num_pair = w * torch.einsum("pi,pi->p", perp, dv)
        den_pair = w * r.square()
        num = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        den = torch.zeros_like(num)
        num.index_add_(0, i, num_pair)
        num.index_add_(0, j, num_pair)
        den.index_add_(0, i, den_pair)
        den.index_add_(0, j, den_pair)
        omega = torch.where(den > 0.0, num / torch.where(den > 0.0, den, torch.ones_like(den)), torch.zeros_like(den))
        spin[:, 0, 1] = -omega
        spin[:, 1, 0] = omega
        return spin

    def _neural_organized_amount(self) -> Tensor:
        return (
            self.A0_s.sum(dim=(1, 2))
            + self.AN_s.sum(dim=(1, 2, 3))
            + self.AC_s.sum(dim=(1, 2, 3))
            + self.P_s.sum(dim=(1, 2))
            + self.M_s.sum(dim=(1, 2))
        )

    def _genome_rates(self, contact: Tensor, phi: Tensor) -> dict[str, Tensor]:
        Th = self.genome_h + contact @ self.genome_h
        Tz = self.genome_z + torch.einsum("ij,jg->ig", contact, self.genome_z)
        c = phi * (1.0 - self.genome_h)
        copy_h = c * Th
        copy_z = c.unsqueeze(-1) * Tz
        lam = float(self.lambda_org)

        # Persistent heritable variation is a tangent field in the box cone.
        g = self.G_genome
        mut = g.clone()
        eps = 32.0 * torch.finfo(self.dtype).eps
        upper = self.genome_z >= self.genome_h.unsqueeze(-1) - eps
        lower = self.genome_z <= -self.genome_h.unsqueeze(-1) + eps
        mut = torch.where(upper & (mut > 0.0), torch.zeros_like(mut), mut)
        mut = torch.where(lower & (mut < 0.0), torch.zeros_like(mut), mut)
        mut = float(self.cfg.growth_mobility) * phi.unsqueeze(-1) * mut
        mut = torch.where(
            (self.genome_h > 0.0).unsqueeze(-1), mut, torch.zeros_like(mut)
        )
        return {
            "h_dot": copy_h - lam * self.genome_h,
            "z_dot": copy_z - lam * self.genome_z + mut,
            "copy_h": copy_h,
            "copy_z": copy_z,
            "mutation_dot": mut,
            "resource_copy": -float(self.cfg.kappa_s) * copy_h,
            "dissipation_turnover": float(self.cfg.kappa_s) * lam * self.genome_h,
        }

    def _persistent_structure_rates(
        self,
        phi: Tensor,
        spin: Tensor,
    ) -> dict[str, Tensor]:
        # Nematic credit flow.
        gp, gn = _spectral_parts(self.G_S)
        B = (
            float(self.cfg.growth_mobility) * phi[:, None, None] * gp
            - float(self.cfg.removal_mobility) * gn
        )
        nem_material = torch.stack(
            [_psd_tangent_project_one(self.S[i], B[i]) for i in range(self.n)]
        )
        corot_S = _sym(spin @ self.S - self.S @ spin)
        lam = float(self.lambda_org)
        turn_S = -lam * (1.0 - phi)[:, None, None] * self.S

        # Polar credit flow.
        plus_m, plus_p = _lorentz_project(self.G_polar_m, self.G_polar_p)
        minus_m, minus_p = _lorentz_project(-self.G_polar_m, -self.G_polar_p)
        bm = (
            float(self.cfg.growth_mobility) * phi * plus_m
            - float(self.cfg.removal_mobility) * minus_m
        )
        bp = (
            float(self.cfg.growth_mobility) * phi.unsqueeze(-1) * plus_p
            - float(self.cfg.removal_mobility) * minus_p
        )
        pm, pp = _lorentz_tangent_project(
            self.polar_m, self.polar_p, bm, bp
        )
        corot_p = torch.einsum("nij,nj->ni", spin, self.polar_p)
        turn_m = -lam * (1.0 - phi) * self.polar_m
        turn_p = -lam * (1.0 - phi).unsqueeze(-1) * self.polar_p

        principal = -float(self.cfg.kappa_s) * (
            torch.diagonal(nem_material, dim1=-2, dim2=-1).sum(-1) + pm
        )
        persistent_amount = (
            torch.diagonal(self.S, dim1=-2, dim2=-1).sum(-1) + self.polar_m
        )
        repair = -float(self.cfg.maintenance_rate) * phi * persistent_amount
        turnover_diss = float(self.cfg.maintenance_rate) * persistent_amount
        return {
            "S_dot": nem_material + corot_S + turn_S,
            "S_credit_dot": nem_material,
            "S_corotation_dot": corot_S,
            "polar_m_dot": pm + turn_m,
            "polar_p_dot": pp + corot_p + turn_p,
            "polar_credit_m_dot": pm,
            "polar_credit_p_dot": pp,
            "polar_corotation_dot": corot_p,
            "resource_principal": principal,
            "resource_repair": repair,
            "dissipation_turnover": turnover_diss,
        }

    def _somatic_turnover_rates(self, phi: Tensor) -> dict[str, Tensor]:
        lam = float(self.lambda_org)
        fac = -lam * (1.0 - phi)
        out: dict[str, Tensor] = {}
        for name, s, a in (
            ("A0", self.A0_s, self.A0),
            ("AN", self.AN_s, self.AN),
            ("AC", self.AC_s, self.AC),
            ("P", self.P_s, self.P),
            ("M", self.M_s, self.M),
        ):
            shape = (self.n,) + (1,) * (s.ndim - 1)
            f = fac.reshape(shape)
            out[f"{name}_s_dot"] = f * s
            out[f"{name}_a_dot"] = f * a
        amount = self._neural_organized_amount()
        out["resource_repair"] = -float(self.cfg.maintenance_rate) * phi * amount
        out["dissipation_turnover"] = float(self.cfg.maintenance_rate) * amount
        return out

    def _motor_credit_rates(self, phi: Tensor) -> dict[str, Tensor]:
        bs = self.G_M_s
        ba = self.G_M_a
        vs, va = _l1_tangent_project(self.M_s, self.M, bs, ba)
        f = float(self.cfg.growth_mobility) * phi[:, None, None]
        rs = f * vs
        ra = f * va
        resource_store = -float(self.cfg.kappa_s) * rs.sum(dim=(1, 2))
        resource_plast = -float(self.cfg.kappa_s) * ra.abs().sum(dim=(1, 2))
        diss_plast = -resource_plast
        return {
            "M_s_dot": rs,
            "M_a_dot": ra,
            "resource_store": resource_store,
            "resource_plastic": resource_plast,
            "dissipation_plastic": diss_plast,
        }

    def continuous_rates(
        self,
        environment: SpatialResourceField | None = None,
    ) -> dict[str, Any]:
        """Return the complete instantaneous canonical material ledger.

        The returned rates are the model.  No component id enters this method.
        Probe/command principal transactions are already reflected in
        ``self.resources`` and are therefore not counted as operating surplus.
        """
        phi = self.phi()
        contact = self.contact_matrix()
        cohesive_force, cohesive_energy = self._cohesive_forces()
        nem = self._nematic_pair_terms(phi)

        p_eff = self.polar_p + self.polar_probe_p
        m_eff = self.polar_m + self.polar_probe_m
        if self.command_active:
            p_eff = p_eff + self.command_p
            m_eff = m_eff + self.command_m
        traction = float(self.cfg.active_force_scale) * phi.unsqueeze(-1) * p_eff
        total_force = cohesive_force + nem["force"] + traction
        velocity = total_force / float(self.cfg.drag)
        drag_diss = float(self.cfg.drag) * velocity.square().sum(dim=-1)

        # Finish the nematic pair work now that velocity is known.
        nem_work = torch.zeros_like(self.resources)
        if self.n >= 2:
            i, j, _, _, n = self.pair_geometry()
            T = self.S + self.nematic_probe
            _, _, _, r, _ = self.pair_geometry()
            q = r / float(self.cohesive.cutoff)
            kernel = torch.where(
                r < float(self.cohesive.cutoff),
                (1.0 - q.square()).square(),
                torch.zeros_like(r),
            )
            fi = float(self.cfg.active_force_scale) * phi[i] * kernel * torch.einsum(
                "pi,pij,pj->p", n, T[i], n
            )
            fj = float(self.cfg.active_force_scale) * phi[j] * kernel * torch.einsum(
                "pi,pij,pj->p", n, T[j], n
            )
            rdot = torch.einsum("pi,pi->p", n, velocity[j] - velocity[i])
            nem_work.index_add_(0, i, fi * rdot)
            nem_work.index_add_(0, j, fj * rdot)
        polar_work = -torch.einsum("ni,ni->n", traction, velocity)

        spin = self._local_spin(velocity, contact)
        struct = self._persistent_structure_rates(phi, spin)
        genome = self._genome_rates(contact, phi)
        som_turn = self._somatic_turnover_rates(phi)
        motor_learn = self._motor_credit_rates(phi)

        temp_amount = (
            torch.diagonal(self.nematic_probe, dim1=-2, dim2=-1).sum(-1)
            + self.polar_probe_m
            + (self.command_m if self.command_active else 0.0)
        )
        temp_maint = -float(self.cfg.maintenance_rate) * phi * temp_amount
        temp_maint_diss = -temp_maint

        think = -float(self.cfg.maintenance_rate) * phi * self.H.square().mean(dim=-1)
        think_diss = -think

        if environment is None:
            env_material = torch.zeros_like(self.resources)
            internal_material = torch.zeros_like(self.resources)
            env_rates = None
        else:
            env_rates = environment.rates(
                self.positions,
                self.resources,
                material_cutoff=float(self.cohesive.cutoff),
            )
            env_material = env_rates["material_environment_rate"]
            internal_material = env_rates["material_internal_rate"]

        resource_rate = (
            env_material
            + internal_material
            + nem_work
            + polar_work
            + struct["resource_principal"]
            + struct["resource_repair"]
            + genome["resource_copy"]
            + som_turn["resource_repair"]
            + motor_learn["resource_store"]
            + motor_learn["resource_plastic"]
            + temp_maint
            + think
        )
        dissipation_rate = (
            drag_diss
            + struct["dissipation_turnover"]
            + genome["dissipation_turnover"]
            + som_turn["dissipation_turnover"]
            + motor_learn["dissipation_plastic"]
            + temp_maint_diss
            + think_diss
        )

        # Operating surplus excludes reversible principal/store transactions.
        operating_surplus = (
            env_material
            + internal_material
            + nem_work
            + polar_work
            + struct["resource_repair"]
            + som_turn["resource_repair"]
            + temp_maint
            + think
        )

        cohesive_energy_rate = -(cohesive_force * velocity).sum()
        mechanical_residual = (
            cohesive_energy_rate
            + nem_work.sum()
            + polar_work.sum()
            + drag_diss.sum()
        )

        return {
            "position_dot": velocity,
            "resource_dot": resource_rate,
            "dissipation_dot": dissipation_rate,
            "operating_surplus": operating_surplus,
            "cohesive_energy": cohesive_energy,
            "cohesive_energy_dot": cohesive_energy_rate,
            "mechanical_power_residual": mechanical_residual,
            "cohesive_force": cohesive_force,
            "nematic_force": nem["force"],
            "polar_traction": traction,
            "velocity": velocity,
            "contact": contact,
            "spin": spin,
            "nematic_resource_work": nem_work,
            "polar_resource_work": polar_work,
            "structure": struct,
            "genome": genome,
            "somatic_turnover": som_turn,
            "motor_learning": motor_learn,
            "environment": env_rates,
        }

    def accumulate_probe_surplus(self, operating_surplus: Tensor, dt: float) -> None:
        r = torch.as_tensor(operating_surplus, dtype=self.dtype, device=self.device)
        if r.shape != (self.n,):
            raise ValueError("operating_surplus must have shape [n_material]")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        d = float(dt) * r
        self.nematic_probe_surplus += self.nematic_probe_active.to(self.dtype) * d
        self.polar_probe_surplus += self.polar_probe_active.to(self.dtype) * d
        self.genome_probe_surplus += self.genome_probe_active.to(self.dtype) * d
        self.motor_probe_surplus += self.motor_probe_active.to(self.dtype) * d

    # ------------------------------------------------------------------
    # Neural causal phase and exact local one-step credits
    # ------------------------------------------------------------------

    def neural_predict(self, dt: float) -> Tensor:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if self._prediction_open:
            raise RuntimeError("previous neural prediction has not been observed")
        if not self.command_active:
            raise RuntimeError("begin_command() must precede neural_predict()")
        beta = math.exp(-float(dt) / float(self.cfg.hidden_tau))
        phi = self.phi()
        K = self.contact_matrix()
        H0 = self.H
        recurrent = torch.einsum("nrs,ns->nr", self.A0, H0)
        contact_drive = torch.einsum("ij,ijrs,js->ir", K, self.AN, H0)
        corollary = torch.einsum(
            "nrsq,ns,nq->nr", self.AC, H0, self.command_descriptor
        )
        u = recurrent + contact_drive + corollary + self.genome_bias()
        Hpred = beta * H0 + (1.0 - beta) * phi[:, None] * torch.tanh(u)
        pred = torch.tanh(torch.einsum("noh,nh->no", self.P, Hpred))

        self._H_before = H0.clone()
        self._H_pred = Hpred
        self._u_pred = u
        self._last_prediction = pred
        self._prediction_open = True
        return pred.clone()

    def _signed_credit_rates(
        self,
        s: Tensor,
        a: Tensor,
        g: Tensor,
        phi: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        zero = torch.zeros_like(g)
        vs, va = _l1_tangent_project(s, a, zero, g)
        shape = (self.n,) + (1,) * (g.ndim - 1)
        f = float(self.cfg.growth_mobility) * phi.reshape(shape)
        rs = f * vs
        ra = f * va
        reduce_dims = tuple(range(1, g.ndim))
        store = -float(self.cfg.kappa_s) * rs.sum(dim=reduce_dims)
        plast = -float(self.cfg.kappa_s) * ra.abs().sum(dim=reduce_dims)
        return rs, ra, store, -plast

    def neural_observe(self, observation: Tensor, dt: float) -> dict[str, Tensor]:
        """Close one prediction with the next local observation.

        This performs no global reduction.  Every credit is an exact local
        one-step derivative from THEORY §40.54 and is returned as a continuous
        organized-state rate; callers may integrate it with the same cone-aware
        solver used for other slow material states.
        """
        if not self._prediction_open:
            raise RuntimeError("neural_predict() must precede neural_observe()")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        obs = torch.as_tensor(observation, dtype=self.dtype, device=self.device)
        if obs.shape != (self.n, self.cfg.observation_dim):
            raise ValueError("observation must have shape [n_material, observation_dim]")
        if bool(torch.any(obs < -1.0)) or bool(torch.any(obs > 1.0)):
            raise ValueError("canonical local observation must lie in [-1,1]")

        beta = math.exp(-float(dt) / float(self.cfg.hidden_tau))
        phi = self.phi()
        residual = (self._last_prediction - obs) * (1.0 - self._last_prediction.square())
        delta = (
            torch.einsum("noh,no->nh", self.P, residual)
            * (1.0 - beta)
            * phi[:, None]
            * (1.0 - torch.tanh(self._u_pred).square())
        )
        K = self.contact_matrix()
        gP = -torch.einsum("no,nh->noh", residual, self._H_pred)
        gA0 = -torch.einsum("nr,ns->nrs", delta, self._H_before)
        gAN = -torch.einsum("ir,ij,js->ijrs", delta, K, self._H_before)
        gAC = -torch.einsum(
            "nr,ns,nq->nrsq", delta, self._H_before, self.command_descriptor
        )

        P_s_dot, P_dot, P_store, P_plast_d = self._signed_credit_rates(
            self.P_s, self.P, gP, phi
        )
        A0_s_dot, A0_dot, A0_store, A0_plast_d = self._signed_credit_rates(
            self.A0_s, self.A0, gA0, phi
        )
        AN_s_dot, AN_dot, AN_store, AN_plast_d = self._signed_credit_rates(
            self.AN_s, self.AN, gAN, phi
        )
        AC_s_dot, AC_dot, AC_store, AC_plast_d = self._signed_credit_rates(
            self.AC_s, self.AC, gAC, phi
        )

        # Posterior correction: same local recurrent/corollary drive, with the
        # constitutive full-column-rank receptor B0=[I;0] added only now.
        receptor = torch.zeros_like(self.H)
        receptor[:, : self.cfg.observation_dim] = obs
        Hnext = (
            beta * self._H_pred
            + (1.0 - beta)
            * phi[:, None]
            * torch.tanh(self._u_pred + receptor)
        )
        self.H = Hnext
        self._prediction_open = False

        return {
            "prediction": self._last_prediction.clone(),
            "local_loss": 0.5 * (self._last_prediction - obs).square().sum(dim=-1),
            "H_next": Hnext.clone(),
            "g_P": gP,
            "g_A0": gA0,
            "g_AN": gAN,
            "g_AC": gAC,
            "P_s_dot": P_s_dot,
            "P_dot": P_dot,
            "A0_s_dot": A0_s_dot,
            "A0_dot": A0_dot,
            "AN_s_dot": AN_s_dot,
            "AN_dot": AN_dot,
            "AC_s_dot": AC_s_dot,
            "AC_dot": AC_dot,
            "resource_store_dot": P_store + A0_store + AN_store + AC_store,
            "dissipation_plastic_dot": P_plast_d + A0_plast_d + AN_plast_d + AC_plast_d,
        }

    # ------------------------------------------------------------------
    # Structural state application helpers for a cone-aware solver.
    # These are not hidden model dynamics; they apply already-computed rates.
    # ------------------------------------------------------------------

    def apply_neural_plastic_rates(self, rates: dict[str, Tensor], dt: float) -> None:
        """Apply one local-credit interval with the exact L1 projected flow.

        The algebraic update is the closed-form solution of the piecewise
        projected ODE for a frozen signed credit.  It is not a post-hoc clip.
        """
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        for stem, s, a in (
            ("P", self.P_s, self.P),
            ("A0", self.A0_s, self.A0),
            ("AN", self.AN_s, self.AN),
            ("AC", self.AC_s, self.AC),
        ):
            ds = rates[f"{stem}_s_dot"] * float(dt)
            da = rates[f"{stem}_dot"] * float(dt)
            # For the frozen projected direction, the straight step is inside
            # the cone for a sufficiently resolved interval.  Reject rather
            # than silently clipping if a caller violates that solver contract.
            ns = s + ds
            na = a + da
            if bool(torch.any(ns < na.abs())):
                raise RuntimeError(
                    f"{stem} solver interval crossed the L1 cone; reduce the numerical interval"
                )
            s.copy_(ns)
            a.copy_(na)
        self.resources += float(dt) * rates["resource_store_dot"]
        self.dissipation += float(dt) * rates["dissipation_plastic_dot"]
        if bool(torch.any(self.resources < 0.0)):
            raise RuntimeError("neural plasticity interval exhausted local resource")

    # ------------------------------------------------------------------
    # State accounting/checkpoint support
    # ------------------------------------------------------------------

    def organized_inventory(self) -> Tensor:
        nem = torch.diagonal(self.S, dim1=-2, dim2=-1).sum(-1)
        return float(self.cfg.kappa_s) * (
            nem
            + self.polar_m
            + self.genome_h
            + self._neural_organized_amount()
        )

    def total_local_free_inventory(self) -> Tensor:
        return self.resources + self.organized_inventory() + self.dissipation

    def state_dict(self) -> dict[str, Any]:
        tensor_names = [
            name
            for name, value in self.__dict__.items()
            if isinstance(value, torch.Tensor)
        ]
        return {
            "schema": self.SCHEMA,
            "cfg": self.cfg.__dict__.copy(),
            "cohesive_cfg": self.cohesive.cfg.__dict__.copy(),
            "tensor_names": tensor_names,
            "tensors": {name: getattr(self, name).clone() for name in tensor_names},
            "command_active": bool(self.command_active),
            "prediction_open": bool(self._prediction_open),
        }

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "DigitalNeuralLife":
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        if data.get("schema") != cls.SCHEMA:
            raise ValueError("unsupported DigitalNeuralLife checkpoint schema")
        cfg = DigitalNeuralLifeConfig(**data["cfg"])
        ccfg = CohesiveBondConfig(**data["cohesive_cfg"])
        tensors = data["tensors"]
        obj = cls(
            tensors["positions"],
            tensors["resources"],
            cfg=cfg,
            cohesive=CohesiveBond(ccfg),
        )
        for name in data["tensor_names"]:
            if hasattr(obj, name):
                setattr(obj, name, tensors[name].clone())
        obj.command_active = bool(data.get("command_active", False))
        obj._prediction_open = bool(data.get("prediction_open", False))
        return obj
