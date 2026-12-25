"""Metabolic ledger: resource conservation guaranteed by construction.

This is step 1 only: the bookkeeping layer. No learning, no growth, no
division, no recurrent credit. The point of this module is that every exchange
is written as one atomic pair (debit and credit in the same place), so the
conserved quantity is an algebraic identity rather than a numerical accident.

Conserved quantity:  S + E + sum(e_i) + D = constant
  S : source reservoir
  E : environment available resource
  e : per-cell stored resource
  D : dissipation pool (only grows)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class LedgerConfig:
    c0: float = 0.10          # basal survival cost per unit time
    alpha: float = 0.50       # activity cost per unit activity
    rho: float = 1.0          # resource gain scale
    source_max: float = 2.0   # max injection rate from the source
    source_tau: float = 10.0  # source release time constant
    E0: float = 20.0          # initial environment resource
    S0: float = 100.0         # initial source reservoir
    e0: float = 1.0           # initial per-cell resource


@dataclass
class VolumeConfig:
    k_u: float = 0.05         # resource <-> biomass transfer rate
    e_m: float = 1.0          # maintenance level of free resource
    e_scale: float = 1.0      # smoothing of the transfer
    kappa_m: float = 4.0      # resource units per unit biomass


class VolumeLedger:
    """3A: biomass is stored resource, never free.

    The conserved quantity becomes ``S + E + D + sum(e + kappa*m)``. A cell
    turns surplus free resource into biomass and dissolves biomass back into
    free resource when short; both directions are paid from the same account.
    """

    def __init__(self, n_cells: int, ledger_cfg: LedgerConfig | None = None,
                 cfg: VolumeConfig | None = None) -> None:
        self.ledger = MetabolicLedger(n_cells, ledger_cfg)
        self.cfg = cfg or VolumeConfig()
        self.kappa = float(self.cfg.kappa_m)
        self.m = torch.zeros(int(n_cells))

    def total(self) -> float:
        return self.ledger.total() + self.kappa * float(self.m.sum())

    def step(self, x: torch.Tensor, dt: float = 0.1) -> dict:
        cfg = self.cfg
        # Transfer between free resource and biomass before the ledger settles,
        # so the ledger never sees an inconsistency.
        e = self.ledger.e
        want = float(cfg.k_u) * torch.tanh((e - float(cfg.e_m)) / float(cfg.e_scale))
        # cannot dissolve more biomass than exists
        floor = -self.m * self.kappa / float(dt)
        want = torch.maximum(want, floor)
        transfer = want * float(dt)
        # Never transfer more than half the free resource: an overdraft would
        # make e negative and the later death settlement would erase resource.
        transfer = torch.minimum(transfer, e.clamp_min(0.0) * 0.5)
        self.ledger.e = e - transfer
        self.m = self.m + transfer / self.kappa
        out = self.ledger.step(x, dt)
        # A dead cell's biomass decays into the dissipation pool; leaving it in
        # m would let a dead cell dissolve itself back into free resource.
        dead = ~self.ledger.alive
        if bool(dead.any()):
            self.ledger.D += self.kappa * float(self.m[dead].sum())
            self.m = torch.where(dead, torch.zeros_like(self.m), self.m)
        out["transfer"] = transfer.detach().clone()
        out["m"] = self.m.detach().clone()
        out["total_bound"] = self.total()
        return out


@dataclass
class StructureConfig:
    probe_amp: float = 0.20   # temporary probe amplitude when fully fed
    ds_ema: float = 0.05      # conditional probe-mean tracking rate
    k_s: float = 0.001        # solidification rate (must be slower than the
                              # credit estimator's convergence, by construction)
    kappa_s: float = 4.0      # resource units per unit structure
    gamma_e: float = 0.10     # probe energy cost coefficient
    tau_A: float = 2000.0     # lifetime of the local causal trace. Must be
                              # finite: an all-history average makes the cell
                              # slower with age (tau_A ~ t) instead of adapting.


class StructureLedger:
    """3B: temporary probes, permanent structure.

    Exploration is not the body. A probe is extended, the environment runs with
    it, the causal credit is estimated, then the probe retracts. Only what the
    metabolic outcome confirms becomes persistent, and that transfer is material:
    growth spends stored resource, removal recovers it. There is no birth
    threshold and no maintenance decay -- a causally neutral structure has
    ``A_hat ~ 0`` and therefore does not accumulate.
    """

    def __init__(self, n_synapses: int, cfg: StructureConfig | None = None) -> None:
        self.cfg = cfg or StructureConfig()
        self.n = int(n_synapses)
        if self.n <= 0:
            raise ValueError("n_synapses must be positive")
        self.s = torch.zeros(self.n, dtype=torch.float64)    # persistent structure
        self.p = torch.zeros(self.n, dtype=torch.float64)    # temporary probe
        self.n_bins = 8
        self.num = torch.zeros(self.n, self.n_bins, dtype=torch.float64)
        self.den = torch.zeros(self.n, self.n_bins, dtype=torch.float64)
        self.p_mean = torch.zeros(self.n, self.n_bins)
        self.last_bin = torch.zeros(self.n, dtype=torch.long)
        self.p_amp_last = 0.0

    def _bin(self) -> torch.Tensor:
        """Condition on the current persistent structure, not on a signed
        coordinate: the expected probe size depends on how much structure
        already exists."""
        idx = (self.s * self.n_bins).long()
        return idx.clamp(0, self.n_bins - 1)

    def effective(self) -> torch.Tensor:
        # Only the physical constraint (structure is non-negative) remains.
        # A constant ceiling would stop growth for a reason that has nothing to
        # do with metabolism, and would blind the probe once reached.
        return (self.s + self.p).clamp_min(0.0)

    def probe(self, e_ratio: float,
              generator: torch.Generator | None = None) -> torch.Tensor:
        """Extend one temporary positive probe and return the effective structure.

        The probe is positive-only, as a real growth cone cannot extend a negative
        dendrite; conditional centering keeps the estimator unbiased anyway.
        """
        amp = float(self.cfg.probe_amp) * max(0.0, min(1.0, float(e_ratio)))
        if amp > 0.0:
            self.p = torch.rand(self.n, generator=generator,
                                dtype=torch.float64) * amp
        else:
            self.p = torch.zeros(self.n, dtype=torch.float64)
        self.p_amp_last = amp
        self.last_bin = self._bin()
        return self.effective().detach().clone()

    def retract(self) -> None:
        """The probe is temporary: it never becomes body by itself."""
        self.p = torch.zeros(self.n, dtype=torch.float64)

    def credit(self, r_future: float, dt: float = 0.1) -> torch.Tensor:
        """Pair the probe with the resource flow it caused (settled after probe).

        Centering is analytic, not estimated: the probe is ``rand*amp``, so its
        conditional mean is exactly ``amp/2`` regardless of the structural state.
        Tracking that mean with an EMA would inject a transient bias which, once
        solidified, freezes into the body.
        """
        cfg = self.cfg
        b = self.last_bin
        idx = torch.arange(self.n)
        zeta = self.p - 0.5 * float(self.p_amp_last)
        # Finite-lifetime local trace: old evidence decays with tau_A, so the
        # estimator tracks the CURRENT local causal slope instead of averaging
        # the whole life history (which would make it slower with age).
        decay = math.exp(-float(dt) / float(cfg.tau_A))
        self.num[idx, b] = decay * self.num[idx, b] + zeta * float(r_future)
        self.den[idx, b] = decay * self.den[idx, b] + zeta * zeta
        return (self.num[idx, b]
                / self.den[idx, b].clamp_min(1e-12)).detach().clone()

    def solidify(self, a_hat: torch.Tensor, e: torch.Tensor,
                 dt: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert causal credit into body by moving resource.

        Returns ``(ds, de)`` with ``kappa_s*ds + de == 0`` by construction, so
        the caller only has to add ``de`` to the resource account.
        """
        cfg = self.cfg
        cap = float(cfg.kappa_s)
        want = float(cfg.k_s) * torch.as_tensor(a_hat) * float(dt)
        # Only the physically executable transfer is accounted; the truncation
        # is part of the trade, not an error to be patched into the dissipation
        # pool afterwards.
        ds_req = want.clamp(min=-self.s, max=e / cap)
        s_new = (self.s + ds_req).clamp_min(0.0)
        ds_act = s_new - self.s               # what actually happened
        de = -cap * ds_act
        self.s = s_new
        return ds_act.detach().clone(), de.detach().clone()

    def exploration_cost(self) -> float:
        return float(self.cfg.gamma_e) * float(self.p_amp_last ** 2)



@dataclass
class PlasticityConfig:
    eta: float = 0.01          # plasticity rate
    rbar_beta: float = 0.01    # baseline tracking rate
    gamma: float = 0.10        # plasticity energy cost coefficient


class PlasticityLedger:
    """Metabolism-driven local learning: credit shapes the synapses that acted.

    Causal order is one-directional within a step: settle the net resource flux
    of the segment, derive the credit from it, then apply plasticity using the
    eligibility trace already available. The cost of that plasticity is paid by
    the next segment, so no implicit algebraic loop appears inside a step.
    """

    def __init__(self, n_synapses: int, ledger_cfg: LedgerConfig | None = None,
                 cfg: PlasticityConfig | None = None) -> None:
        self.ledger_cfg = ledger_cfg or LedgerConfig()
        self.cfg = cfg or PlasticityConfig()
        self.n = int(n_synapses)
        if self.n <= 0:
            raise ValueError("n_synapses must be positive")
        self.w = torch.zeros(self.n)
        self.rbar = 0.0
        self.pending_plastic_cost = 0.0

    def step(self, x: torch.Tensor, q: torch.Tensor,
             dt: float = 0.1) -> dict:
        lc, pc = self.ledger_cfg, self.cfg
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        q = torch.as_tensor(q, dtype=torch.float32).reshape(-1)
        if q.numel() != self.n:
            raise ValueError("eligibility size mismatch")

        # 1. settle this segment: gained resource minus cost, where the cost
        #    already includes the plasticity energy spent in the previous step.
        gain = float(lc.rho) * float(x.square().mean())
        cost = (float(lc.c0) + float(lc.alpha) * float(x.abs().mean())
                + float(pc.gamma) * float(self.pending_plastic_cost))
        r = gain - cost

        # 2. credit: deviation of the net flux from this cell's own slow baseline
        mu = r - self.rbar
        self.rbar += float(pc.rbar_beta) * (r - self.rbar)

        # 3. plasticity: direction from the eligibility trace, magnitude from mu
        dw = float(pc.eta) * q * mu
        self.w = self.w + dw

        # 4. the energy of that plasticity is paid by the next segment
        self.pending_plastic_cost = float(dw.abs().sum()) * float(dt)
        return {"r": r, "mu": mu, "dw": dw.detach().clone(),
                "w": self.w.detach().clone()}

    c0: float = 0.10          # basal survival cost per unit time
    alpha: float = 0.50       # activity cost per unit activity
    rho: float = 1.0          # resource gain scale
    source_max: float = 2.0   # max injection rate from the source
    source_tau: float = 10.0  # source release time constant
    E0: float = 20.0          # initial environment resource
    S0: float = 100.0         # initial source reservoir
    e0: float = 1.0           # initial per-cell resource


class MetabolicLedger:
    """Closed resource bookkeeping with three atomic transactions per step."""

    def __init__(self, n_cells: int, cfg: LedgerConfig | None = None) -> None:
        self.cfg = cfg or LedgerConfig()
        self.n = int(n_cells)
        if self.n <= 0:
            raise ValueError("n_cells must be positive")
        self.e = torch.full((self.n,), float(self.cfg.e0))
        self.alive = torch.ones(self.n, dtype=torch.bool)
        self.E = float(self.cfg.E0)
        self.S = float(self.cfg.S0)
        self.D = 0.0

    def total(self) -> float:
        """The conserved quantity. Its value must not drift."""
        return float(self.S) + float(self.E) + float(self.e.sum()) + float(self.D)

    def step(self, x: torch.Tensor, dt: float = 0.1) -> dict:
        """Advance one bookkeeping step.

        ``x`` is the current activity magnitude per cell. It is supplied
        externally in this step; no dynamics are defined here.
        """
        cfg = self.cfg
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        if x.numel() != self.n:
            raise ValueError("activity size mismatch")
        x = x.clamp_min(0.0)
        x = torch.where(self.alive, x, torch.zeros_like(x))

        # Transaction 1: resource uptake. Gain is quadratic in activity, so it
        # vanishes at zero; the environment is debited by exactly what the cells
        # are credited, and never below zero.
        gain = float(cfg.rho) * x * x
        want = gain * float(dt)
        room = max(float(self.E), 0.0)
        total_want = float(want.sum())
        if total_want > room and total_want > 0.0:
            want = want * (room / total_want)
        self.E -= float(want.sum())
        self.e = self.e + want

        # Transaction 2: cost payment. A cell can only pay what it still holds;
        # the dissipation pool records exactly what was actually paid. Charging
        # the full cost and then also booking the negative balance as debt would
        # count the same resource twice and break conservation.
        cost = (float(cfg.c0) + float(cfg.alpha) * x) * float(dt)
        payable = torch.minimum(cost, self.e.clamp_min(0.0))
        self.e = self.e - payable
        self.D += float(payable.sum())

        # Transaction 3: source injection. Finite reservoir, finite rate.
        release = min(float(cfg.source_max) * float(dt),
                      float(self.S) / float(cfg.source_tau) * float(dt))
        release = max(release, 0.0)
        self.S -= release
        self.E += release

        # Death: a cell that can no longer pay its basal cost. Its remaining
        # balance is dissipated rather than erased, so the total is preserved.
        dead = self.e <= 1e-12
        if bool(dead.any()):
            self.D += float(self.e[dead & self.alive].sum())
            self.e = torch.where(dead, torch.zeros_like(self.e), self.e)
            self.alive = self.alive & ~dead

        return {
            "gain": gain.detach().clone(),
            "cost": cost.detach().clone(),
            "net": (gain - cost).detach().clone(),
            "total": self.total(),
        }
