"""Material-local active structure for A124.

Canonical identity:

* persistent structure belongs to one material unit, never to a pair;
* ``S_i`` is a symmetric positive-semidefinite tensor;
* ``P_i`` is a temporary, resource-backed rank-1 probe;
* ``G_hat_i`` is a finite-lifetime causal marginal-resource tensor;
* no cell id, neck detector, split event, or persistent pair state exists.

This module exposes continuous-time rates / atomic inventory transactions only.
It deliberately does not provide an Euler integrator: the PSD-constrained
continuous flow is the model, while a numerical integrator is a separate gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class LocalStructureConfig:
    """Universal constants of the local structural material."""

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

    def __post_init__(self) -> None:
        if self.kappa_s <= 0.0:
            raise ValueError("kappa_s must be positive")
        if self.e_half <= 0.0:
            raise ValueError("e_half must be positive")
        if self.active_force_scale <= 0.0:
            raise ValueError("active_force_scale must be positive")
        if self.maintenance_rate < 0.0:
            raise ValueError("maintenance_rate must be non-negative")
        if self.probe_max <= 0.0:
            raise ValueError("probe_max must be positive")
        if self.probe_attempt_rate <= 0.0:
            raise ValueError("probe_attempt_rate must be positive")
        if self.probe_mean_lifetime <= 0.0:
            raise ValueError("probe_mean_lifetime must be positive")
        if not (0.0 < self.credit_gain <= 1.0):
            raise ValueError("credit_gain must lie in (0, 1]")
        if self.growth_mobility <= 0.0:
            raise ValueError("growth_mobility must be positive")
        if self.removal_mobility <= 0.0:
            raise ValueError("removal_mobility must be positive")


def _sym(x: Tensor) -> Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


def spectral_parts(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return coordinate-free positive/negative spectral parts of symmetric x."""
    x = _sym(x)
    evals, evecs = torch.linalg.eigh(x)
    pos = torch.clamp_min(evals, 0.0)
    neg = torch.clamp_min(-evals, 0.0)
    x_pos = (evecs * pos.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    x_neg = (evecs * neg.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return _sym(x_pos), _sym(x_neg)


class LocalStructureField:
    """Fixed-dimensional local structure carried by material units."""

    def __init__(
        self,
        n_material: int,
        spatial_dim: int,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        cfg: LocalStructureConfig | None = None,
        persistent: Tensor | None = None,
    ) -> None:
        self.n = int(n_material)
        self.d = int(spatial_dim)
        if self.n <= 0:
            raise ValueError("n_material must be positive")
        if self.d <= 0:
            raise ValueError("spatial_dim must be positive")
        self.cfg = cfg or LocalStructureConfig()

        shape = (self.n, self.d, self.d)
        if persistent is None:
            self.S = torch.zeros(shape, dtype=dtype, device=device)
        else:
            if persistent.shape != shape:
                raise ValueError("persistent structure has wrong shape")
            self.S = _sym(persistent.to(dtype=dtype, device=device)).clone()
            self._validate_psd(self.S, "persistent")

        self.P = torch.zeros_like(self.S)
        self.G_hat = torch.zeros_like(self.S)
        # Probe state is strictly material-local.  There is deliberately no
        # field-wide transaction slot or synchronized begin/retract flag.
        self._probe_active = torch.zeros(self.n, dtype=torch.bool, device=self.S.device)
        self._probe_amplitude = torch.zeros(self.n, dtype=self.S.dtype, device=self.S.device)
        self._probe_zeta_tilde = torch.zeros_like(self.S)
        self._probe_accumulated_surplus = torch.zeros(
            self.n, dtype=self.S.dtype, device=self.S.device
        )

    @staticmethod
    def _machine_psd_tolerance(x: Tensor) -> Tensor:
        eps = torch.finfo(x.dtype).eps
        scale = torch.linalg.matrix_norm(x, ord=2, dim=(-2, -1)).clamp_min(1.0)
        return eps * x.shape[-1] * scale

    def _validate_psd(self, x: Tensor, name: str) -> None:
        evals = torch.linalg.eigvalsh(_sym(x))
        tol = self._machine_psd_tolerance(x)
        if bool(torch.any(evals[..., 0] < -tol)):
            raise ValueError(f"{name} structure must be positive semidefinite")

    def resource_fraction(self, resource: Tensor) -> Tensor:
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        if bool(torch.any(e < 0.0)):
            raise ValueError("resource must be non-negative")
        return e / (e + float(self.cfg.e_half))

    @property
    def organization_turnover_rate(self) -> float:
        """Passive organized-state turnover fixed by the existing ledger.

        §40.49 identifies ``lambda_org = maintenance_rate / kappa_s``.  This
        is not a new timescale: the old maintenance power is exactly the work
        required to repair this passive turnover when ``phi(e)=1``.
        """
        return float(self.cfg.maintenance_rate) / float(self.cfg.kappa_s)

    def effective(self) -> Tensor:
        return self.S + self.P

    def persistent_inventory(self) -> Tensor:
        return float(self.cfg.kappa_s) * torch.diagonal(
            self.S, dim1=-2, dim2=-1
        ).sum(-1)

    def probe_inventory(self) -> Tensor:
        return float(self.cfg.kappa_s) * torch.diagonal(
            self.P, dim1=-2, dim2=-1
        ).sum(-1)

    def contact_kernel(self, distance: Tensor, cutoff: float) -> Tensor:
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        r = torch.as_tensor(distance, dtype=self.S.dtype, device=self.S.device)
        q = r / float(cutoff)
        inside = (1.0 - q.square()).square()
        return torch.where(r < float(cutoff), inside, torch.zeros_like(r))

    def corotation_rate(self, tensor: Tensor, spin: Tensor) -> Tensor:
        """Objective transport rate ``Omega T - T Omega`` for local tensors."""
        t = torch.as_tensor(tensor, dtype=self.S.dtype, device=self.S.device)
        omega = torch.as_tensor(spin, dtype=self.S.dtype, device=self.S.device)
        expected = (self.n, self.d, self.d)
        if t.shape != expected or omega.shape != expected:
            raise ValueError("tensor and spin must have shape [n_material,d,d]")
        return _sym(omega @ t - t @ omega)

    def objective_transport_rates(self, spin: Tensor) -> dict[str, Tensor]:
        """Apply one material-frame spin to every directional local state."""
        return {
            "persistent": self.corotation_rate(self.S, spin),
            "probe": self.corotation_rate(self.P, spin),
            "credit": self.corotation_rate(self.G_hat, spin),
            "probe_descriptor": self.corotation_rate(self._probe_zeta_tilde, spin),
        }

    def endpoint_force_amplitudes(
        self,
        i: Tensor,
        j: Tensor,
        direction_ij: Tensor,
        distance: Tensor,
        resource: Tensor,
        cutoff: float,
    ) -> tuple[Tensor, Tensor]:
        if direction_ij.shape[-1] != self.d:
            raise ValueError("pair direction dimension mismatch")
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        phi = self.resource_fraction(e)
        kernel = self.contact_kernel(distance, cutoff)
        T = self.effective()
        n = direction_ij
        proj_i = torch.einsum("pi,pij,pj->p", n, T[i], n)
        proj_j = torch.einsum("pi,pij,pj->p", n, T[j], n)
        return (
            float(self.cfg.active_force_scale) * phi[i] * kernel * proj_i,
            float(self.cfg.active_force_scale) * phi[j] * kernel * proj_j,
        )

    def persistent_repair(self, resource: Tensor) -> Tensor:
        """Resource power used to repair passive turnover of persistent S."""
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        phi = self.resource_fraction(e)
        amount = torch.diagonal(self.S, dim1=-2, dim2=-1).sum(-1)
        return float(self.cfg.maintenance_rate) * phi * amount

    def temporary_maintenance(self, resource: Tensor) -> Tensor:
        """Maintenance power of temporary probe structure only.

        Persistent structure is accounted by ``persistent_repair`` plus its
        explicit passive-turnover dissipation.  Keeping the two transactions
        distinct prevents persistent organization from being charged twice in
        the canonical fixed-material ledger.
        """
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        phi = self.resource_fraction(e)
        amount = torch.diagonal(self.P, dim1=-2, dim2=-1).sum(-1)
        return float(self.cfg.maintenance_rate) * phi * amount

    def maintenance(self, resource: Tensor) -> Tensor:
        """Total instantaneous organized-state repair/temporary maintenance.

        Kept as a compatibility readout.  Canonical ledgers should use
        ``persistent_repair`` and ``temporary_maintenance`` separately so the
        former is paired with passive-turnover dissipation exactly once.
        """
        return self.persistent_repair(resource) + self.temporary_maintenance(resource)

    def probe_birth_hazard(self, resource: Tensor) -> Tensor:
        """Local inactive->probe hazard; zero at e=0 and while already active."""
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        if e.shape != (self.n,):
            raise ValueError("resource must have shape [n_material]")
        phi = self.resource_fraction(e)
        inactive = (~self._probe_active).to(dtype=self.S.dtype)
        return float(self.cfg.probe_attempt_rate) * phi * inactive

    def probe_death_hazard(self) -> Tensor:
        """Local active->inactive hazard of the metastable probe material."""
        return self._probe_active.to(dtype=self.S.dtype) / float(
            self.cfg.probe_mean_lifetime
        )

    def begin_probe(
        self,
        index: int,
        resource: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Begin one material unit's local probe and return its inventory debit."""
        i = int(index)
        if i < 0 or i >= self.n:
            raise IndexError("probe material index out of range")
        if bool(self._probe_active[i]):
            raise RuntimeError("probe already active on this material unit")
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        if e.shape != (self.n,):
            raise ValueError("resource must have shape [n_material]")
        if bool(torch.any(e < 0.0)):
            raise ValueError("resource must be non-negative")
        if float(self.probe_birth_hazard(e)[i].item()) <= 0.0:
            raise RuntimeError("local probe birth hazard is zero")

        a_p = float(self.cfg.probe_max)
        kappa = float(self.cfg.kappa_s)
        amplitude = a_p * e[i] / (e[i] + kappa * a_p)
        direction = torch.randn(
            self.d,
            dtype=self.S.dtype,
            device=self.S.device,
            generator=generator,
        )
        norm = torch.linalg.vector_norm(direction)
        if float(norm.item()) == 0.0:
            raise RuntimeError("zero random direction has undefined orientation")
        direction = direction / norm
        u = torch.rand(
            (),
            dtype=self.S.dtype,
            device=self.S.device,
            generator=generator,
        )
        p = amplitude * u
        vv = direction[:, None] * direction[None, :]
        self.P[i] = p * vv

        eye = torch.eye(self.d, dtype=self.S.dtype, device=self.S.device)
        self._probe_active[i] = True
        self._probe_amplitude[i] = amplitude
        self._probe_zeta_tilde[i] = u * vv - eye / (2.0 * self.d)
        self._probe_accumulated_surplus[i] = 0.0

        debit = torch.zeros_like(e)
        debit[i] = -kappa * p
        return debit

    def accumulate_probe_surplus(self, operating_surplus: Tensor, dt: float) -> None:
        """Accumulate each active probe's own realized local operating surplus."""
        r = torch.as_tensor(
            operating_surplus, dtype=self.S.dtype, device=self.S.device
        )
        if r.shape != (self.n,):
            raise ValueError("operating_surplus must have shape [n_material]")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        dt_t = torch.as_tensor(float(dt), dtype=self.S.dtype, device=self.S.device)
        self._probe_accumulated_surplus = self._probe_accumulated_surplus + (
            self._probe_active.to(dtype=self.S.dtype) * r * dt_t
        )

    def finish_probe(self, index: int) -> dict[str, Tensor]:
        """End one local probe, refund its inventory, and consume its credit sample."""
        i = int(index)
        if i < 0 or i >= self.n:
            raise IndexError("probe material index out of range")
        if not bool(self._probe_active[i]):
            raise RuntimeError("no active probe on this material unit")

        refund = torch.zeros(self.n, dtype=self.S.dtype, device=self.S.device)
        refund[i] = self.probe_inventory()[i]

        tau_p = float(self.cfg.probe_mean_lifetime)
        normalized_outcome = self._probe_accumulated_surplus[i] / tau_p
        amp = self._probe_amplitude[i]
        sample = torch.zeros((self.d, self.d), dtype=self.S.dtype, device=self.S.device)
        if float(amp.item()) > 0.0:
            raw = self._probe_zeta_tilde[i] * (normalized_outcome / amp)
            sample = self._inverse_unit_probe_covariance(raw.unsqueeze(0))[0]

        beta = float(self.cfg.credit_gain)
        self.G_hat[i] = _sym((1.0 - beta) * self.G_hat[i] + beta * sample)

        self.P[i].zero_()
        self._probe_active[i] = False
        self._probe_amplitude[i] = 0.0
        self._probe_zeta_tilde[i].zero_()
        self._probe_accumulated_surplus[i] = 0.0
        return {
            "resource_refund": refund,
            "credit_sample": sample.clone(),
            "g_hat": self.G_hat[i].clone(),
        }

    @property
    def probe_active(self) -> bool:
        return bool(torch.any(self._probe_active))

    @property
    def probe_active_mask(self) -> Tensor:
        return self._probe_active.clone()

    @property
    def credit_pending(self) -> bool:
        # Credit is consumed atomically when each local probe dies; there is no
        # field-wide pending transaction slot in the canonical representation.
        return False

    def _inverse_unit_probe_covariance(self, x: Tensor) -> Tensor:
        x = _sym(x)
        trace = torch.diagonal(x, dim1=-2, dim2=-1).sum(-1)
        eye = torch.eye(self.d, dtype=x.dtype, device=x.device)
        iso = (trace / self.d)[:, None, None] * eye
        traceless = x - iso
        return (
            (3.0 * self.d * (self.d + 2.0) / 2.0) * traceless
            + (12.0 * self.d) * iso
        )

    def _tangent_projection_one(self, S: Tensor, B: Tensor) -> Tensor:
        S = _sym(S)
        B = _sym(B)
        evals, U = torch.linalg.eigh(S)
        tol = self._machine_psd_tolerance(S.unsqueeze(0))[0]
        support = evals > tol
        if bool(torch.all(support)):
            return B
        B_local = U.transpose(-1, -2) @ B @ U
        null = ~support
        if bool(torch.all(null)):
            B_pos, _ = spectral_parts(B_local)
            return _sym(U @ B_pos @ U.transpose(-1, -2))

        idx_null = torch.nonzero(null, as_tuple=False).squeeze(-1)
        B_nn = B_local.index_select(0, idx_null).index_select(1, idx_null)
        B_nn_pos, _ = spectral_parts(B_nn)
        projected = B_local.clone()
        projected[idx_null[:, None], idx_null[None, :]] = B_nn_pos
        return _sym(U @ projected @ U.transpose(-1, -2))

    def structure_rates(self, resource: Tensor, spin: Tensor | None = None) -> dict[str, Tensor]:
        e = torch.as_tensor(resource, dtype=self.S.dtype, device=self.S.device)
        if e.shape != (self.n,):
            raise ValueError("resource must have shape [n_material]")
        phi = self.resource_fraction(e)
        G_pos, G_neg = spectral_parts(self.G_hat)
        B = (
            float(self.cfg.growth_mobility) * phi[:, None, None] * G_pos
            - float(self.cfg.removal_mobility) * G_neg
        )
        material_rate = torch.stack(
            [self._tangent_projection_one(self.S[k], B[k]) for k in range(self.n)]
        )
        lambda_org = self.organization_turnover_rate
        turnover_rate = -(
            lambda_org
            * (1.0 - phi)[:, None, None]
            * self.S
        )
        passive_breakdown_rate = -lambda_org * self.S
        active_repair_rate = lambda_org * phi[:, None, None] * self.S
        persistent_repair = self.persistent_repair(e)
        turnover_dissipation = float(self.cfg.kappa_s) * lambda_org * torch.diagonal(
            self.S, dim1=-2, dim2=-1
        ).sum(-1)
        if spin is None:
            zero = torch.zeros_like(self.S)
            transport = {
                "persistent": zero,
                "probe": zero.clone(),
                "credit": zero.clone(),
                "probe_descriptor": zero.clone(),
            }
        else:
            transport = self.objective_transport_rates(spin)
        S_dot = material_rate + turnover_rate + transport["persistent"]
        principal_resource_dot = -float(self.cfg.kappa_s) * torch.diagonal(
            material_rate, dim1=-2, dim2=-1
        ).sum(-1)
        resource_dot = principal_resource_dot - persistent_repair
        return {
            "structure_dot": S_dot,
            "material_structure_dot": material_rate,
            "turnover_dot": turnover_rate,
            "passive_breakdown_dot": passive_breakdown_rate,
            "active_repair_dot": active_repair_rate,
            "corotation_dot": transport["persistent"],
            "probe_corotation_dot": transport["probe"],
            "credit_corotation_dot": transport["credit"],
            "probe_descriptor_corotation_dot": transport["probe_descriptor"],
            "resource_dot": resource_dot,
            "principal_resource_dot": principal_resource_dot,
            "persistent_repair_resource_dot": -persistent_repair,
            "turnover_dissipation": turnover_dissipation,
            "requested_rate": B,
            "credit_positive": G_pos,
            "credit_negative": G_neg,
        }

