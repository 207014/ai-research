"""Local spatial resource transport for A124.

The environment is a fixed graph of resource control volumes.  Material units
exchange resource only with nearby environment nodes and nearby material
units.  Every flux is an antisymmetric transaction; source injection is paid
from a finite source inventory and uncaptured resource can leave only through
an explicit outflow account.

No cell/component identity is accepted by this module.  Continuous-time rates
are exposed without a generic explicit integrator so positivity is a property
of the ODE rather than a post-step clamp.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class SpatialResourceConfig:
    material_volume: float = 1.0
    environment_diffusion_cutoff: float = 1.5
    environment_exchange_conductance: float = 1.0
    environment_exchange_cutoff: float = 1.5
    material_exchange_conductance: float = 0.5
    source_rate: float = 0.10
    loss_rate: float = 0.10

    def __post_init__(self) -> None:
        if self.material_volume <= 0.0:
            raise ValueError("material_volume must be positive")
        if self.environment_diffusion_cutoff <= 0.0:
            raise ValueError("environment_diffusion_cutoff must be positive")
        if self.environment_exchange_conductance < 0.0:
            raise ValueError("environment_exchange_conductance must be non-negative")
        if self.environment_exchange_cutoff <= 0.0:
            raise ValueError("environment_exchange_cutoff must be positive")
        if self.material_exchange_conductance < 0.0:
            raise ValueError("material_exchange_conductance must be non-negative")
        if self.source_rate < 0.0:
            raise ValueError("source_rate must be non-negative")
        if self.loss_rate < 0.0:
            raise ValueError("loss_rate must be non-negative")


class SpatialResourceField:
    """Fixed-dimensional spatial environment with conservative local transport."""

    def __init__(
        self,
        positions: Tensor,
        volumes: Tensor,
        resource: Tensor,
        conductance: Tensor,
        *,
        source_inventory: float | Tensor,
        source_weights: Tensor,
        loss_weights: Tensor,
        outflow_inventory: float | Tensor = 0.0,
        cfg: SpatialResourceConfig | None = None,
    ) -> None:
        if positions.ndim != 2 or positions.shape[0] < 1:
            raise ValueError("positions must have shape [n_env, spatial_dim]")
        if not torch.is_floating_point(positions):
            raise TypeError("positions must be floating point")
        n_env = int(positions.shape[0])
        dtype = positions.dtype
        device = positions.device

        self.positions = positions
        self.volumes = torch.as_tensor(volumes, dtype=dtype, device=device).clone()
        self.C = torch.as_tensor(resource, dtype=dtype, device=device).clone()
        self.G = torch.as_tensor(conductance, dtype=dtype, device=device).clone()
        self.cfg = cfg or SpatialResourceConfig()

        if self.volumes.shape != (n_env,):
            raise ValueError("volumes must have shape [n_env]")
        if self.C.shape != (n_env,):
            raise ValueError("resource must have shape [n_env]")
        if self.G.shape != (n_env, n_env):
            raise ValueError("conductance must have shape [n_env,n_env]")
        if bool(torch.any(self.volumes <= 0.0)):
            raise ValueError("all environment volumes must be positive")
        if bool(torch.any(self.C < 0.0)):
            raise ValueError("environment resource must be non-negative")
        if bool(torch.any(self.G < 0.0)):
            raise ValueError("conductance must be non-negative")
        if not bool(torch.allclose(self.G, self.G.T, rtol=0.0, atol=0.0)):
            raise ValueError("conductance must be exactly symmetric")
        if bool(torch.any(torch.diagonal(self.G) != 0.0)):
            raise ValueError("conductance diagonal must be zero")
        env_delta = self.positions[:, None, :] - self.positions[None, :, :]
        env_distance_sq = env_delta.square().sum(dim=-1)
        cutoff_sq = float(self.cfg.environment_diffusion_cutoff) ** 2
        nonlocal_edge = (env_distance_sq >= cutoff_sq) & (
            self.G != 0.0
        )
        if bool(torch.any(nonlocal_edge)):
            raise ValueError(
                "environment conductance contains an edge outside the local diffusion cutoff"
            )

        raw_source_weights = torch.as_tensor(
            source_weights, dtype=dtype, device=device
        ).clone()
        self.loss_weights = torch.as_tensor(
            loss_weights, dtype=dtype, device=device
        ).clone()
        if raw_source_weights.shape != (n_env,):
            raise ValueError("source_weights must have shape [n_env]")
        if self.loss_weights.shape != (n_env,):
            raise ValueError("loss_weights must have shape [n_env]")
        if bool(torch.any(raw_source_weights < 0.0)):
            raise ValueError("source_weights must be non-negative")
        if bool(torch.any(self.loss_weights < 0.0)):
            raise ValueError("loss_weights must be non-negative")
        source_weight_sum = raw_source_weights.sum()
        if not bool(source_weight_sum > 0.0):
            raise ValueError("at least one source weight must be positive")
        self.source_weights = raw_source_weights / source_weight_sum

        self.source = torch.as_tensor(
            source_inventory, dtype=dtype, device=device
        ).clone()
        self.outflow = torch.as_tensor(
            outflow_inventory, dtype=dtype, device=device
        ).clone()
        if self.source.ndim != 0 or self.outflow.ndim != 0:
            raise ValueError("source/outflow inventory must be scalar")
        if bool(self.source < 0.0) or bool(self.outflow < 0.0):
            raise ValueError("source/outflow inventory must be non-negative")

    @property
    def n_env(self) -> int:
        return int(self.positions.shape[0])

    @property
    def spatial_dim(self) -> int:
        return int(self.positions.shape[1])

    def concentration(self) -> Tensor:
        return self.C / self.volumes

    @staticmethod
    def compact_kernel(distance: Tensor, cutoff: float) -> Tensor:
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        q = distance / float(cutoff)
        inside = (1.0 - q.square()).square()
        return torch.where(distance < float(cutoff), inside, torch.zeros_like(distance))

    @staticmethod
    def compact_kernel_squared_distance(distance_sq: Tensor, cutoff: float) -> Tensor:
        """Evaluate the same compact kernel directly from squared distance."""
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        cutoff_sq = float(cutoff) ** 2
        q2 = distance_sq / cutoff_sq
        inside = (1.0 - q2).square()
        return torch.where(
            distance_sq < cutoff_sq,
            inside,
            torch.zeros_like(distance_sq),
        )

    def environment_diffusion(self) -> dict[str, Tensor]:
        """Return antisymmetric edge flux and node rates from environment diffusion."""
        c = self.concentration()
        flux = self.G * (c[:, None] - c[None, :])  # positive a -> b
        rate = -flux.sum(dim=1)
        return {"flux": flux, "rate": rate}

    def environment_material_exchange(
        self,
        material_positions: Tensor,
        material_resource: Tensor,
    ) -> dict[str, Tensor]:
        if material_positions.ndim != 2 or material_positions.shape[1] != self.spatial_dim:
            raise ValueError("material_positions dimension mismatch")
        e = torch.as_tensor(
            material_resource, dtype=self.C.dtype, device=self.C.device
        )
        x = material_positions.to(dtype=self.C.dtype, device=self.C.device)
        if e.shape != (x.shape[0],):
            raise ValueError("material_resource must have shape [n_material]")
        if bool(torch.any(e < 0.0)):
            raise ValueError("material_resource must be non-negative")

        displacement = self.positions[:, None, :] - x[None, :, :]
        distance_sq = displacement.square().sum(dim=-1)
        kernel = self.compact_kernel_squared_distance(
            distance_sq, self.cfg.environment_exchange_cutoff
        )
        c = self.concentration()
        u = e / float(self.cfg.material_volume)
        flux = (
            float(self.cfg.environment_exchange_conductance)
            * self.volumes[:, None]
            * kernel
            * (c[:, None] - u[None, :])
        )  # positive env a -> material i
        return {
            "distance_squared": distance_sq,
            "kernel": kernel,
            "flux": flux,
            "environment_rate": -flux.sum(dim=1),
            "material_rate": flux.sum(dim=0),
        }

    def material_diffusion(
        self,
        material_positions: Tensor,
        material_resource: Tensor,
        material_cutoff: float,
    ) -> dict[str, Tensor]:
        if material_cutoff <= 0.0:
            raise ValueError("material_cutoff must be positive")
        if material_positions.ndim != 2 or material_positions.shape[1] != self.spatial_dim:
            raise ValueError("material_positions dimension mismatch")
        e = torch.as_tensor(
            material_resource, dtype=self.C.dtype, device=self.C.device
        )
        x = material_positions.to(dtype=self.C.dtype, device=self.C.device)
        if e.shape != (x.shape[0],):
            raise ValueError("material_resource must have shape [n_material]")
        if bool(torch.any(e < 0.0)):
            raise ValueError("material_resource must be non-negative")

        displacement = x[:, None, :] - x[None, :, :]
        distance_sq = displacement.square().sum(dim=-1)
        kernel = self.compact_kernel_squared_distance(distance_sq, material_cutoff)
        identity = torch.eye(
            x.shape[0], dtype=kernel.dtype, device=kernel.device
        )
        kernel = kernel * (1.0 - identity)
        u = e / float(self.cfg.material_volume)
        flux = (
            float(self.cfg.material_exchange_conductance)
            * kernel
            * (u[:, None] - u[None, :])
        )  # positive i -> j
        rate = -flux.sum(dim=1)
        return {
            "distance_squared": distance_sq,
            "kernel": kernel,
            "flux": flux,
            "rate": rate,
        }

    def source_and_outflow(self) -> dict[str, Tensor]:
        injection = (
            float(self.cfg.source_rate) * self.source * self.source_weights
        )
        loss = float(self.cfg.loss_rate) * self.loss_weights * self.C
        return {
            "injection": injection,
            "loss": loss,
            "source_rate": -injection.sum(),
            "outflow_rate": loss.sum(),
        }

    def rates(
        self,
        material_positions: Tensor,
        material_resource: Tensor,
        material_cutoff: float,
    ) -> dict[str, Tensor]:
        """Return the complete continuous-time transport ledger."""
        env_diff = self.environment_diffusion()
        exchange = self.environment_material_exchange(
            material_positions, material_resource
        )
        mat_diff = self.material_diffusion(
            material_positions, material_resource, material_cutoff
        )
        boundary = self.source_and_outflow()

        environment_rate = (
            env_diff["rate"]
            + exchange["environment_rate"]
            + boundary["injection"]
            - boundary["loss"]
        )
        material_environment_rate = exchange["material_rate"]
        material_internal_rate = mat_diff["rate"]
        material_rate = material_environment_rate + material_internal_rate
        conservation_residual = (
            boundary["source_rate"]
            + environment_rate.sum()
            + material_rate.sum()
            + boundary["outflow_rate"]
        )
        return {
            "environment_rate": environment_rate,
            "material_rate": material_rate,
            "material_environment_rate": material_environment_rate,
            "material_internal_rate": material_internal_rate,
            "source_rate": boundary["source_rate"],
            "outflow_rate": boundary["outflow_rate"],
            "source_injection": boundary["injection"],
            "environment_loss": boundary["loss"],
            "environment_diffusion_flux": env_diff["flux"],
            "environment_material_flux": exchange["flux"],
            "material_diffusion_flux": mat_diff["flux"],
            "environment_material_kernel": exchange["kernel"],
            "material_diffusion_kernel": mat_diff["kernel"],
            "conservation_residual": conservation_residual,
        }

    def total_inventory(self, material_resource: Tensor) -> Tensor:
        e = torch.as_tensor(
            material_resource, dtype=self.C.dtype, device=self.C.device
        )
        return self.source + self.C.sum() + e.sum() + self.outflow

