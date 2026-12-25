"""Continuous local-error field v2.

This is a controlled alternative to LocalErrorField, not a replacement until
it passes the same benchmark. It removes discrete growth/prune/replay triggers:

  * every cell exists all the time; its participation is a continuous value
    a_i = sigmoid(logit_i), driven by normalized usage;
  * weights shrink continuously by a smooth L1 term, never by a threshold;
  * every observe step mixes one continuous-weighted replay sample;
  * context participation is a continuous sigmoid gate, not a 0/1 assignment.

No global task loss, no autograd through the population, strict checkpoint.
"""
from __future__ import annotations

import os
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

SCHEMA = "local-error-division-v1"


@dataclass(frozen=True)
class DivisionLocalErrorConfig:
    n_cells: int = 128
    n_cells_init: int = 32
    state_dim: int = 8
    input_dim: int = 16
    action_dim: int = 0
    corollary_dim: int = 0
    action_readout: bool = False
    online_adapt: bool = False
    input_plasticity: bool = False
    input_lr: float = 0.01
    input_wd: float = 1e-4
    flip_drive_from_R: bool = False
    ring_mode: bool = False
    ring_kappa: float = 0.3
    ring_j_shift: float = 1.2
    ring_j_diff: float = 0.8
    ring_j_global: float = 0.3
    synaptogenesis: bool = False
    syn_mu: float = 0.05
    syn_eta_g: float = 0.02
    syn_eta_p: float = 0.01
    syn_gain: float = 2.0
    syn_dir_gain: float = 2000.0
    syn_init_anti: float = 1.2
    ei_balance: bool = False
    inh_lr: float = 0.001
    inh_target: float = 0.1
    inh_beta: float = 0.01
    align_action_polarity: bool = False
    readout_only_credit: bool = False
    readout_interactions: bool = False
    world_specific_basis: bool = False
    dual_register: bool = False
    latched_toggle: bool = False
    toggle_gain: float = 1.0
    toggle_ticks: int = 40
    action_readout_max: float = 2.0
    t_action: int = 40
    gain_eta: float = 0.2
    gain_min: float = 0.1
    gain_max: float = 10.0
    gain_target_margin: float = 0.6666666667
    output_dim: int = 8
    output_rank: int = 0
    output_loss: str = "mse"
    output_gain_init: float = 1.0
    output_gain_lr: float = 0.0
    output_gain_target: float = 1.0
    per_cell_gain: bool = False
    direct_sum_readout: bool = False
    ensemble_loss: bool = False
    fixed_readout: bool = False
    sparse_readout: bool = False
    sparse_history: int = 1
    sparse_trace: bool = False
    sparse_context_gradient: bool = False
    sparse_context_feature: bool = False
    sparse_context_dedicated: bool = False
    sparse_readout_bias: bool = False
    sparse_wd: float = 0.0
    sparse_frame_codes: bool = False
    sparse_frame_dim: int = 64
    sparse_frame_k: int = 8
    sparse_history_dense: bool = False
    sparse_history_dense_dim: int = 256
    sparse_code_norm: bool = False
    synaptic_eligibility: bool = False
    eligibility_lambda: float = 0.9
    eligibility_readout: bool = False
    eligibility_trace_dim: int = 64
    hidden_eligibility_drive: bool = False
    hidden_eligibility_lambda: float = 0.9
    input_trace_drive: bool = False
    input_trace_lambda: float = 0.9
    binding_trace_drive: bool = False
    binding_trace_lambda: float = 0.9
    dense_current_readout: bool = False
    continuous_time: bool = False
    continuous_dt: float = 0.1
    continuous_tau_input: float = 1.0
    continuous_tau_hidden: float = 1.0
    hetero_state: bool = False
    hetero_R_log_mean: float = 0.7884573603642703
    hetero_R_log_sigma: float = 0.6
    hetero_tau_log_mean: float = -1.8971199848858813
    hetero_tau_log_sigma: float = 0.7
    continuous_tau_binding: float = 1.0
    continuous_input_trace: bool = True
    conductance_synapse: bool = False
    per_dim_conductance: bool = False
    conductance_tau: float = 0.5
    sparse_W_max_norm: float = 0.0
    sparse_E_center: bool = False
    trace_rates: tuple[float, ...] = (0.5, 0.9, 0.99)
    sparse_dim: int = 512
    sparse_k: int = 32
    sparse_lr: float = 0.1
    ensemble_loss_scale: float = 0.0
    gain_target_prob: float = 0.5
    gain_lr: float = 0.01
    context_dim: int = 2
    init_scale: float = 0.05
    recurrent_init: float = 0.8
    lr_state: float = 0.01
    lr_input: float | None = None
    lr_recurrent: float | None = None
    lr_pred: float = 0.01
    l1: float = 1e-5
    max_delta: float = 1.0
    max_weight: float = 0.5
    replay_capacity: int = 1024
    replay_weight: float = 0.05
    activation_eta: float = 0.02
    context_gate_lr: float = 0.01
    context_gate_bias: float = -8.0
    context_gate_init: float = 2.0
    context_gate_specificity: float = 8.0
    context_readout: bool = True
    mass_threshold: float = 1.2
    mass_lr: float = 0.005
    mass_decay: float = 0.01
    mass_max: float = 2.0
    split_rate: float = 0.0002
    mass_budget_factor: float = 4.0
    capacity_pressure: float = 0.5
    slot_capacity_fraction: float = 0.8
    signal_ema: float = 0.95
    split_temperature_base: float = 2.0
    split_temperature_min: float = 0.2
    division_noise: float = 0.02
    seed: int = 0


class DivisionLocalErrorField:
    def __init__(self, config: DivisionLocalErrorConfig | None = None) -> None:
        self.cfg = config or DivisionLocalErrorConfig()
        cfg = self.cfg
        rng = torch.Generator().manual_seed(int(cfg.seed))
        n, d, m, v = cfg.n_cells, cfg.state_dim, cfg.input_dim, cfg.output_dim
        m_in = m + int(cfg.action_dim)
        self.output_rank = int(cfg.output_rank)
        if self.output_rank < 0 or self.output_rank > v:
            raise ValueError("output_rank must be in [0, output_dim]")
        if int(cfg.action_dim) < 0:
            raise ValueError("action_dim must be >= 0")
        if int(cfg.corollary_dim) < 0:
            raise ValueError("corollary_dim must be >= 0")
        if int(cfg.corollary_dim) > 0:
            if int(cfg.action_dim) != 0:
                raise ValueError("corollary pathway requires action_dim == 0")
            if cfg.action_readout or cfg.readout_interactions:
                raise ValueError(
                    "corollary pathway forbids direct action readout shortcuts")
            if cfg.latched_toggle or cfg.flip_drive_from_R:
                raise ValueError(
                    "corollary pathway forbids hand-written toggle dynamics")
        if cfg.action_readout and int(cfg.action_dim) <= 0:
            raise ValueError("action_readout requires action_dim > 0")
        if cfg.readout_interactions and int(cfg.action_dim) <= 0:
            raise ValueError("readout_interactions requires action_dim > 0")
        if cfg.align_action_polarity and not cfg.per_dim_conductance:
            raise ValueError("align_action_polarity requires per_dim_conductance")
        if cfg.per_dim_conductance and not cfg.conductance_synapse:
            raise ValueError("per_dim_conductance requires conductance_synapse")
        if cfg.hetero_state:
            if cfg.hetero_R_log_sigma < 0 or cfg.hetero_tau_log_sigma < 0:
                raise ValueError("hetero log sigma must be non-negative")
        if cfg.output_loss not in ("mse", "ce"):
            raise ValueError("output_loss must be 'mse' or 'ce'")
        if cfg.ensemble_loss and not cfg.per_cell_gain:
            raise ValueError("ensemble_loss requires per_cell_gain")
        if cfg.ensemble_loss and cfg.output_loss != "ce":
            raise ValueError("ensemble_loss requires output_loss='ce'")
        if cfg.fixed_readout and cfg.output_loss != "ce":
            raise ValueError("fixed_readout requires output_loss='ce'")
        if cfg.fixed_readout and cfg.per_cell_gain:
            raise ValueError("fixed_readout cannot use per_cell_gain")
        if cfg.direct_sum_readout and (
                cfg.per_cell_gain or cfg.ensemble_loss or cfg.fixed_readout):
            raise ValueError(
                "direct_sum_readout is exclusive with per_cell/ensemble/fixed")
        if int(cfg.sparse_history) < 1:
            raise ValueError("sparse_history must be >= 1")
        if any(not 0.0 <= float(rate) < 1.0 for rate in cfg.trace_rates):
            raise ValueError("trace_rates must be in [0, 1)")
        if cfg.synaptic_eligibility:
            # elig_W / elig_R are dense per-cell traces and do not depend on the
            # sparse readout, so the sparse-only requirements are not applicable.
            if not 0.0 <= float(cfg.eligibility_lambda) < 1.0:
                raise ValueError("eligibility_lambda must be in [0, 1)")
            if cfg.eligibility_readout and int(cfg.eligibility_trace_dim) < 1:
                raise ValueError("eligibility_trace_dim must be >= 1")
        if cfg.eligibility_readout and not cfg.synaptic_eligibility:
            raise ValueError("eligibility_readout requires synaptic_eligibility")
        self.lr_input = float(cfg.lr_state if cfg.lr_input is None else cfg.lr_input)
        self.lr_recurrent = float(
            cfg.lr_state if cfg.lr_recurrent is None else cfg.lr_recurrent)
        self.z_dim = self.output_rank if self.output_rank > 0 else v
        self.W = cfg.init_scale * torch.randn(n, d, m_in, generator=rng)
        self.R = cfg.recurrent_init * torch.randn(n, d, d, generator=rng)
        # Corollary-discharge pathway. It modulates the recurrent transition
        # through H x c, rather than entering the sensory input tensor. Starting
        # at zero is deliberate: the one-step prediction-error rule has nonzero
        # gradient at zero, so this pathway does not need co-activity growth to
        # bootstrap itself.
        self.R_cor = (torch.zeros(n, d, d, int(cfg.corollary_dim))
                      if int(cfg.corollary_dim) > 0 else torch.zeros(0))
        if cfg.hetero_state:
            u = (torch.arange(d, dtype=torch.float32) + 0.5) / float(d)
            zq = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
            r_dims = torch.exp(cfg.hetero_R_log_mean + cfg.hetero_R_log_sigma * zq)
            tau_dims = torch.exp(cfg.hetero_tau_log_mean + cfg.hetero_tau_log_sigma * zq)
            self.R.zero_()
            for i in range(d):
                self.R[:, i, i] = r_dims[i]
            self.tau_hidden_dims = tau_dims
            self.beta_hidden = torch.exp(-float(cfg.continuous_dt) / tau_dims)
        else:
            self.tau_hidden_dims = torch.full((d,), float(cfg.continuous_tau_hidden))
            self.beta_hidden = torch.full(
                (d,), math.exp(-float(cfg.continuous_dt)
                              / float(cfg.continuous_tau_hidden)))
        if cfg.conductance_synapse:
            if not cfg.continuous_time:
                raise ValueError("conductance_synapse requires continuous_time")
            if float(cfg.conductance_tau) <= 0.0:
                raise ValueError("conductance_tau must be positive")
            if cfg.per_dim_conductance:
                self.w_syn = 0.5 + torch.rand(n, d, m_in, generator=rng)
                self.u_syn = (torch.log(self.w_syn.clamp_min(1e-6))
                              if int(cfg.action_dim) > 0
                              else torch.zeros(0))
                self.E_syn = (
                    torch.randint(0, 2, (n, d, m_in), generator=rng).float()
                    * 2.0 - 1.0)
                self.g_syn = torch.zeros(n, d, m_in)
                self.V_cond = torch.zeros(n, d)
            else:
                self.w_syn = 0.5 + torch.rand(n, m_in, generator=rng)
                self.u_syn = (torch.log(self.w_syn.clamp_min(1e-6))
                              if int(cfg.action_dim) > 0 else torch.zeros(0))
                self.E_syn = (torch.randint(0, 2, (n, m_in), generator=rng).float()
                              * 2.0 - 1.0)
                self.g_syn = torch.zeros(n, m_in)
                self.V_cond = torch.zeros(n)
            self.W_c = (torch.rand(n, d, generator=rng) * 2.0 - 1.0) * (
                1.0 / math.sqrt(max(d, 1)))
            if cfg.ring_mode:
                # Ring attractor structure replaces the diagonal self-feedback:
                # translation-invariant connectivity R[i][j] = R[i+1][j+1], an
                # observation projection that activates the two positions
                # consistent with b, and a position-dependent action profile.
                # All three are ring-symmetric functions, not per-dimension roles.
                idx = torch.arange(d, dtype=torch.float32)
                delta = (idx[:, None] - idx[None, :]) % d
                ring = (float(cfg.ring_j_shift)
                        * torch.cos(2.0 * math.pi * delta / d)
                        + float(cfg.ring_j_diff)
                        * torch.exp(-(delta.clamp(max=d // 2) ** 2) / 2.0)
                        - float(cfg.ring_j_global))
                ring.fill_diagonal_(0.0)
                self.R = ring.unsqueeze(0).repeat(n, 1, 1)
                self.w_syn[:, :, :] = 0.0
                for pos in range(d):
                    for obs in range(min(4, m_in)):
                        if pos // 2 == obs:
                            self.w_syn[:, pos, obs] = 1.0
                if m_in > 4:
                    prof = torch.sin(
                        2.0 * math.pi * (torch.arange(d, dtype=torch.float32)
                                         - d / 4.0) / d)
                    self.w_syn[:, :, 4] = prof[None, :]
                # The conductance target must follow the same ring projection,
                # otherwise random synaptic polarities scramble the bump.
                self.E_syn.zero_()
                for pos in range(d):
                    for obs in range(min(4, m_in)):
                        if pos // 2 == obs:
                            self.E_syn[:, pos, obs] = 1.0
                self.W_c.fill_(1.0)
        else:
            self.w_syn = torch.zeros(0)
            self.E_syn = torch.zeros(0)
            self.g_syn = torch.zeros(0)
            self.V_cond = torch.zeros(0)
            self.W_c = torch.zeros(0)
        self.G = cfg.init_scale * torch.randn(n, d, m, generator=rng)
        self.A = (torch.zeros(m, int(cfg.action_dim))
                  if cfg.action_readout else torch.zeros(0))
        self.synapse_mask = (torch.ones(n, d, m_in)
                             if cfg.per_dim_conductance else torch.zeros(0))
        self.state_gain = (torch.ones(d) if cfg.online_adapt
                           else torch.zeros(0))
        # Learnable per-cell input routing gate. It is the gene that decides how
        # much of each input channel reaches each cell, so "which input goes
        # where" is not written by hand. Initialised to zero logits, i.e. all
        # channels equally open; the value is learned by local credit.
        self.input_gate_logit = (torch.zeros(n, d, m_in)
                                 if cfg.input_plasticity else torch.zeros(0))
        # Learnable vote weight for the discrete-state sign. Dimensions that
        # cannot flip reliably lose weight, so which dims carry the discrete
        # register is decided by learning, not by a written partition.
        self.z_gate_logit = (torch.zeros(d)
                             if cfg.latched_toggle else torch.zeros(0))
        # Per-dimension flip drive derived from the saddle-node bifurcation of
        # h = tanh(u + R h): u_flip(R) = arccosh(sqrt(R)) - sqrt(R(R-1)).
        # Deep wells need proportionally larger drive; this is physics, not tuning.
        self.toggle_drive = (torch.zeros(n, d)
                             if cfg.flip_drive_from_R else torch.zeros(0))
        # Activity-dependent synaptogenesis: each potential synapse carries a
        # growth variable s in [0,1] and a correlation trace c. Growth needs
        # correlated co-activity, pruning needs its absence. No budget, no slots.
        self.syn_corr = (torch.zeros(n, d, d)
                         if cfg.synaptogenesis else torch.zeros(1, 1, 1))
        self.syn_grow = (torch.zeros(n, d, d)
                         if cfg.synaptogenesis else torch.zeros(1, 1, 1))
        # Input synapses grow by the same rule as recurrent ones. The strength of
        # the action channel is decided by action-state co-occurrence, not by a
        # fixed tick count or pulse amplitude.
        self.syn_c_in = (torch.zeros(n, d, m_in)
                         if cfg.synaptogenesis else torch.zeros(1, 1, 1))
        self.syn_s_in = (torch.zeros(n, d, m_in)
                         if cfg.synaptogenesis else torch.zeros(1, 1, 1))
        if cfg.synaptogenesis:
            # Symmetry breaking for growth: a small random antisymmetric seed
            # makes the state rotate from the start, so the timing trace carries
            # direction. This is a random initial condition, not a designed
            # circuit; growth/selection decides what survives.
            seed_noise = torch.randn(n, d, d, generator=rng)
            self.R = self.R + (seed_noise - seed_noise.transpose(1, 2)) * float(
                cfg.syn_init_anti)
        # E/I balance: inhibitory feedback is a separate population, not a
        # negative weight. It drives the network gain R - g back to ~1 so the
        # state follows input instead of saturating on its own feedback.
        self.inh_strength = (torch.zeros(n, d)
                             if cfg.ei_balance else torch.zeros(0, 0))
        self.inh_rho = (torch.zeros(n, d)
                        if cfg.ei_balance else torch.zeros(0, 0))
        # Each cell's homeostatic set point is its own activity history, frozen
        # after development. A single shared constant would pull every cell to
        # the same operating point and erase the encoding/register distinction.
        self.homeo_target = (torch.zeros(n, d)
                             if cfg.ei_balance else torch.zeros(0, 0))
        self.toggle_sign = (torch.zeros(n, d) if cfg.latched_toggle
                            else torch.zeros(0))
        self.toggle_left = 0
        self.O_int = (torch.zeros(m, int(cfg.input_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.Q_int = (torch.zeros(m, d, int(cfg.action_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.P_int = (torch.zeros(m, int(cfg.input_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.Z_int = (torch.zeros(m, int(cfg.input_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.W_int = (torch.zeros(m, int(cfg.input_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.readout_slow = (torch.ones(d) if cfg.readout_interactions
                             else torch.zeros(0))
        self.slow_mask = (self.R.diagonal(dim1=1, dim2=2)[0] > 2.0
                          if cfg.per_dim_conductance else torch.zeros(0))
        self.M_int = (torch.zeros(m, d, int(cfg.action_dim))
                      if cfg.readout_interactions else torch.zeros(0))
        self.obs_register = (torch.zeros(int(cfg.input_dim))
                             if cfg.dual_register else torch.zeros(0))
        if cfg.align_action_polarity:
            slow_dims = self.R.diagonal(dim1=1, dim2=2)[0] > 2.0
            self.W_c[:, slow_dims] = self.W_c[:, slow_dims].abs()
            self.E_syn[:, slow_dims, m] = 1.0
        self.obs_var = torch.zeros(()) if int(cfg.action_dim) > 0 else torch.zeros(0)
        self.grad_var = torch.zeros(()) if int(cfg.action_dim) > 0 else torch.zeros(0)
        self.xbar = torch.zeros(m_in) if int(cfg.action_dim) > 0 else torch.zeros(0)
        self.hbar = torch.zeros(n, d) if int(cfg.action_dim) > 0 else torch.zeros(0)
        self.w_elig = torch.zeros(n, m_in) if int(cfg.action_dim) > 0 else torch.zeros(0)
        self.Q = cfg.init_scale * torch.randn(n, d, self.z_dim, generator=rng)
        self.D = (torch.randn(v, self.z_dim, generator=rng)
                  / math.sqrt(float(self.z_dim))) if self.output_rank > 0 else None
        flat_dim = n * d
        self.history = torch.zeros(
            max(int(cfg.sparse_history) - 1, 0), flat_dim)
        trace_count = len(cfg.trace_rates) if cfg.sparse_trace else 0
        self.trace = torch.zeros(trace_count, flat_dim)
        feature_dim = (flat_dim * (int(cfg.sparse_history) + trace_count)
                       + (int(cfg.context_dim) if cfg.sparse_context_feature else 0))
        self.sparse_E = (torch.randn(feature_dim, int(cfg.sparse_dim), generator=rng)
                         / math.sqrt(float(feature_dim)))
        if cfg.synaptic_eligibility or cfg.sparse_E_center:
            self.sparse_E = self.sparse_E - self.sparse_E.mean(dim=0, keepdim=True)
        history_frames = max(int(cfg.sparse_history) - 1, 0)
        frame_dim = (history_frames * int(cfg.sparse_frame_dim)
                     if cfg.sparse_frame_codes else 0)
        dense_full = bool(cfg.sparse_history_dense
                          and int(cfg.sparse_history_dense_dim) <= 0)
        dense_dim = ((history_frames * flat_dim) if dense_full
                     else (int(cfg.sparse_history_dense_dim)
                           if cfg.sparse_history_dense else 0))
        self.sparse_W = torch.zeros(
            int(cfg.sparse_dim) + frame_dim + dense_dim
            + (int(cfg.context_dim) if cfg.sparse_context_dedicated else 0)
            + (int(cfg.eligibility_trace_dim) if cfg.eligibility_readout else 0)
            + (flat_dim if cfg.dense_current_readout else 0),
            v)
        self.sparse_bias = torch.zeros(v)
        self.elig_W = (torch.zeros(n, d, m_in)
                       if cfg.synaptic_eligibility else torch.zeros(1, 1, 1))
        self.elig_R = (torch.zeros(n, d, d)
                       if cfg.synaptic_eligibility else torch.zeros(1, 1, 1))
        trace_flat = n * d * (m + d)
        self.elig_P = (torch.randn(int(cfg.eligibility_trace_dim), trace_flat,
                                   generator=rng) / (trace_flat ** 0.5)
                       if cfg.eligibility_readout else torch.zeros(1, 1))
        if cfg.hidden_eligibility_drive and not (
                0.0 <= float(cfg.hidden_eligibility_lambda) < 1.0):
            raise ValueError("hidden_eligibility_lambda must be in [0, 1)")
        self.hidden_trace = (torch.zeros(n, d)
                             if cfg.hidden_eligibility_drive else torch.zeros(0, 0))
        self.hidden_trace_gain = (
            torch.randn(n, d, generator=rng) / (d ** 0.5)
            if cfg.hidden_eligibility_drive else torch.zeros(1, 1))
        if cfg.input_trace_drive and not (
                0.0 <= float(cfg.input_trace_lambda) < 1.0):
            raise ValueError("input_trace_lambda must be in [0, 1)")
        if cfg.continuous_time:
            if float(cfg.continuous_dt) <= 0.0:
                raise ValueError("continuous_dt must be positive")
            if float(cfg.continuous_tau_input) <= 0.0:
                raise ValueError("continuous_tau_input must be positive")
            if float(cfg.continuous_tau_hidden) <= 0.0:
                raise ValueError("continuous_tau_hidden must be positive")
            if float(cfg.continuous_tau_binding) <= 0.0:
                raise ValueError("continuous_tau_binding must be positive")
        self.input_trace = (torch.zeros(m_in)
                            if (cfg.input_trace_drive
                                or (cfg.continuous_time
                                    and cfg.continuous_input_trace))
                            else torch.zeros(0))
        self.input_trace_proj = torch.zeros(flat_dim, m_in)
        for index in range(min(flat_dim, m_in)):
            self.input_trace_proj[index, index] = 1.0
        if cfg.binding_trace_drive and not (
                0.0 <= float(cfg.binding_trace_lambda) < 1.0):
            raise ValueError("binding_trace_lambda must be in [0, 1)")
        binding_dim = m_in * int(cfg.context_dim)
        self.binding_trace = (torch.zeros(binding_dim)
                              if cfg.binding_trace_drive else torch.zeros(0))
        self.binding_trace_proj = torch.zeros(flat_dim, binding_dim)
        for index in range(min(flat_dim, binding_dim)):
            self.binding_trace_proj[index, index] = 1.0
        self.sparse_history_E = torch.randn(flat_dim, int(cfg.sparse_frame_dim)) / (
            flat_dim ** 0.5) if cfg.sparse_frame_codes else torch.zeros(1, 1)
        self.sparse_history_dense_E = (
            torch.randn(history_frames * flat_dim, dense_dim) /
            ((history_frames * flat_dim) ** 0.5)
            if cfg.sparse_history_dense and not dense_full else torch.zeros(1, 1))
        self.bias = torch.zeros(n, d)
        self.H_prev = torch.zeros(n, d)
        self.logit_a = torch.zeros(n)
        self.a = torch.sigmoid(self.logit_a)
        init_cells = int(cfg.n_cells_init)
        if not 0 < init_cells <= n:
            raise ValueError("n_cells_init must be in [1, n_cells]")
        self.init_cells = init_cells
        self.mass = torch.zeros(n)
        self.mass[:init_cells] = 1.0
        self.mass_budget = float(init_cells) * float(cfg.mass_budget_factor)
        self.parent_of = torch.full((n,), -1, dtype=torch.long)
        self.division_count = 0
        self.split_accumulator = 0.0
        self.S = (cfg.context_gate_bias
                  + cfg.context_gate_init * torch.randn(
                      cfg.context_dim, n, generator=rng))
        group = max(1, int(cfg.n_cells_init) // max(1, cfg.context_dim))
        for c in range(cfg.context_dim):
            lo = c * group
            hi = min(n, lo + group)
            self.S[c, lo:hi] += cfg.context_gate_specificity
        self.Q_context = torch.zeros(cfg.context_dim, d, self.z_dim)
        self.input_scale = torch.tensor(1.0)
        self.target_scale = torch.tensor(1.0)
        self.output_gain = torch.tensor(float(cfg.output_gain_init))
        self.gain = torch.ones(n)
        self.base_logit_ema: float | None = None
        self.last_context = torch.zeros(cfg.context_dim)
        self.last_error = 0.0
        self.thought_ticks = 0
        self.buffer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.buffer_ptr = 0
        self.usage_ema: torch.Tensor | None = None
        self.error_ema: torch.Tensor | None = None
        self.last_delta_scale = 0.0
        self.last_delta_norm = 0.0
        self.last_ey_norm = 0.0
        self.last_ey_z_norm = 0.0
        self.last_readout_norm = 0.0
        self.last_signal_std = 0.0
        self.last_h_abs_std = 0.0
        self.last_drive_std = 0.0
        self.last_load = 0.0
        # Current motor->sensory interval. These are transient ThinkState, not
        # replay: at most the single pending corollary transition is retained so
        # the exact one-step local gradient can be applied when o_{t+1} arrives.
        self.corollary_pre_h = (torch.zeros(n, d)
                                if int(cfg.corollary_dim) > 0 else torch.zeros(0))
        self.corollary_last = (torch.zeros(int(cfg.corollary_dim))
                               if int(cfg.corollary_dim) > 0 else torch.zeros(0))
        self.corollary_drive = (torch.zeros(n, d)
                                if int(cfg.corollary_dim) > 0 else torch.zeros(0))
        self.corollary_gate = (torch.zeros(n)
                               if int(cfg.corollary_dim) > 0 else torch.zeros(0))
        self.corollary_pending = False

    def _gate(self, context: torch.Tensor | None) -> torch.Tensor:
        mass_gate = self.mass.clamp(0.0, 1.0)
        if context is None or float(context.abs().sum()) == 0.0:
            return self.a * mass_gate
        return self.a * mass_gate * torch.sigmoid(context @ self.S)

    def _project(self, z: torch.Tensor) -> torch.Tensor:
        if self.D is None:
            return z
        return z @ self.D.T

    def _output_error(self, ey: torch.Tensor) -> torch.Tensor:
        if self.D is None:
            return ey
        return ey @ self.D

    def _ensemble_weights(self, per_logits: torch.Tensor) -> torch.Tensor:
        confidence = torch.softmax(per_logits, dim=-1).max(dim=-1).values
        weights = self.gain * confidence
        return weights / weights.sum().clamp_min(1e-6)

    def _sparse_features(self, h: torch.Tensor) -> torch.Tensor:
        current = h.reshape(-1)
        parts = [current]
        if self.history.numel() > 0:
            parts.append(self.history.reshape(-1))
        if self.cfg.sparse_trace:
            for index, rate in enumerate(self.cfg.trace_rates):
                parts.append((1.0 - float(rate)) * current
                             + float(rate) * self.trace[index])
        if self.cfg.sparse_context_feature:
            parts.append(self.last_context)
        return torch.cat(parts)

    def _sparse_code_and_mask(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = self._sparse_features(h)
        pre = torch.relu(torch.einsum("sm,s->m", self.sparse_E, flat))
        values, indices = torch.topk(pre, int(self.cfg.sparse_k))
        code = torch.zeros_like(pre)
        code[indices] = values
        mask = torch.zeros_like(pre)
        mask[indices] = 1.0
        return code, mask

    def _sparse_code(self, h: torch.Tensor) -> torch.Tensor:
        code, _ = self._sparse_code_and_mask(h)
        return code

    def _eligibility_factor(self, h: torch.Tensor,
                            gate: torch.Tensor) -> torch.Tensor:
        if not self.cfg.synaptic_eligibility:
            return torch.zeros_like(h)
        safe_gate = gate[:, None].clamp_min(1e-6)
        u = h / safe_gate
        q = gate[:, None] * (1.0 - u * u)
        return torch.where(gate[:, None] > 0.0, q, torch.zeros_like(q))

    def _update_eligibility(self, xn: torch.Tensor, h: torch.Tensor,
                            prev_h: torch.Tensor, gate: torch.Tensor) -> None:
        if not self.cfg.synaptic_eligibility:
            return
        q = self._eligibility_factor(h, gate)
        decay = float(self.cfg.eligibility_lambda)
        self.elig_W = (decay * self.elig_W
                       + torch.einsum("nd,m->ndm", h * q, xn))
        self.elig_R = (decay * self.elig_R
                       + torch.einsum("nd,nk->ndk", h * q, prev_h))

    def _eligibility_modulation(self, sparse_error: torch.Tensor,
                                code_mask: torch.Tensor) -> torch.Tensor:
        sparse_W = self.sparse_W[:int(self.cfg.sparse_dim)]
        grad_code = torch.einsum("mv,v->m", sparse_W, sparse_error)
        flat_dim = self.cfg.n_cells * self.cfg.state_dim
        grad_flat = torch.einsum(
            "sm,m->s", self.sparse_E, grad_code * code_mask)
        return grad_flat[:flat_dim].reshape(
            self.cfg.n_cells, self.cfg.state_dim)

    def _apply_eligibility(self, modulation: torch.Tensor,
                           weight: float) -> None:
        if not self.cfg.synaptic_eligibility:
            return
        w = float(weight)
        self.W += (w * self.lr_input
                   * torch.einsum("nd,ndm->ndm", modulation, self.elig_W))
        self.R += (w * self.lr_recurrent
                   * torch.einsum("nd,ndk->ndk", modulation, self.elig_R))

    def _clip_sparse_W(self) -> None:
        limit = float(self.cfg.sparse_W_max_norm)
        if limit <= 0.0:
            return
        norm = float(self.sparse_W.norm())
        if norm > limit:
            self.sparse_W *= limit / norm
            norm = limit
        self.last_readout_norm = norm

    def _eligibility_readout(self) -> torch.Tensor:
        if not self.cfg.eligibility_readout:
            return torch.zeros(0)
        trace = torch.cat([self.elig_W.reshape(-1), self.elig_R.reshape(-1)])
        return torch.einsum("sm,m->s", self.elig_P, trace)

    def _hidden_trace_drive(self) -> torch.Tensor:
        if not self.cfg.hidden_eligibility_drive:
            return torch.zeros(self.cfg.n_cells, self.cfg.state_dim)
        return self.hidden_trace_gain * self.hidden_trace

    def _update_hidden_trace(self, h: torch.Tensor) -> None:
        if not self.cfg.hidden_eligibility_drive:
            return
        decay = float(self.cfg.hidden_eligibility_lambda)
        self.hidden_trace = decay * self.hidden_trace + h.detach()

    def _input_trace_drive(self) -> torch.Tensor:
        if not (self.cfg.input_trace_drive
                or (self.cfg.continuous_time
                    and self.cfg.continuous_input_trace)):
            return torch.zeros(self.cfg.n_cells, self.cfg.state_dim)
        flat = torch.einsum(
            "sm,m->s", self.input_trace_proj, self.input_trace)
        return flat.reshape(self.cfg.n_cells, self.cfg.state_dim)

    def _update_input_trace(self, x: torch.Tensor) -> None:
        if self.cfg.continuous_time:
            if not self.cfg.continuous_input_trace:
                return
            alpha = math.exp(
                -float(self.cfg.continuous_dt)
                / float(self.cfg.continuous_tau_input))
            self.input_trace = (alpha * self.input_trace
                                + (1.0 - alpha) * x.detach())
            return
        if not self.cfg.input_trace_drive:
            return
        decay = float(self.cfg.input_trace_lambda)
        self.input_trace = decay * self.input_trace + x.detach()

    def _binding_trace_drive(self) -> torch.Tensor:
        if not self.cfg.binding_trace_drive:
            return torch.zeros(self.cfg.n_cells, self.cfg.state_dim)
        flat = torch.einsum(
            "sm,m->s", self.binding_trace_proj, self.binding_trace)
        return flat.reshape(self.cfg.n_cells, self.cfg.state_dim)

    def _update_binding_trace(self, x: torch.Tensor,
                              context: torch.Tensor | None) -> None:
        if not self.cfg.binding_trace_drive:
            return
        if self.cfg.continuous_time:
            gamma = math.exp(
                -float(self.cfg.continuous_dt)
                / float(self.cfg.continuous_tau_binding))
            self.binding_trace = gamma * self.binding_trace
            if context is None:
                return
            context = context.reshape(-1)
            if float(context.abs().sum()) <= 0.0:
                return
            joint = torch.outer(context, x.reshape(-1)).reshape(-1)
            self.binding_trace = (self.binding_trace
                                  + (1.0 - gamma) * joint.detach())
            return
        decay = float(self.cfg.binding_trace_lambda)
        self.binding_trace = decay * self.binding_trace
        if context is None:
            return
        context = context.reshape(-1)
        if float(context.abs().sum()) <= 0.0:
            return
        joint = torch.outer(context, x.reshape(-1)).reshape(-1)
        self.binding_trace = self.binding_trace + joint.detach()

    def _readout_code(self, h: torch.Tensor) -> torch.Tensor:
        code = self._sparse_code(h)
        if self.cfg.sparse_frame_codes:
            frames = []
            for row in self.history:
                pre = torch.relu(torch.einsum(
                    "sm,s->m", self.sparse_history_E, row))
                values, indices = torch.topk(pre, int(self.cfg.sparse_frame_k))
                frame = torch.zeros_like(pre)
                frame[indices] = values
                frames.append(frame)
            code = torch.cat([code] + frames)
        if self.cfg.sparse_history_dense:
            if int(self.cfg.sparse_history_dense_dim) <= 0:
                dense = self.history.reshape(-1)
            else:
                dense = torch.einsum(
                    "sm,s->m", self.sparse_history_dense_E,
                    self.history.reshape(-1))
            code = torch.cat([code, dense])
        if self.cfg.sparse_context_dedicated:
            code = torch.cat([code, self.last_context])
        if self.cfg.sparse_code_norm:
            code = code / code.norm().clamp_min(1e-6)
        if self.cfg.eligibility_readout:
            code = torch.cat([code, self._eligibility_readout()])
        if self.cfg.dense_current_readout:
            code = torch.cat([code, h.reshape(-1)])
        return code

    def _push_history(self, h: torch.Tensor) -> None:
        flat = h.detach().reshape(-1)
        if self.history.numel() > 0:
            row = flat.reshape(1, -1)
            if self.history.shape[0] == 1:
                self.history = row
            else:
                self.history = torch.cat([row, self.history[:-1]], dim=0)
        if self.cfg.sparse_trace:
            for index, rate in enumerate(self.cfg.trace_rates):
                self.trace[index] = (float(rate) * self.trace[index]
                                     + (1.0 - float(rate)) * flat)

    def _input_weights(self) -> torch.Tensor:
        """Effective input weights after the learnable routing gate."""
        if self.input_gate_logit.numel() == 0:
            return self.w_syn
        return self.w_syn * torch.sigmoid(self.input_gate_logit)

    def _conductance_step(self, x: torch.Tensor) -> torch.Tensor:
        rho = math.exp(
            -float(self.cfg.continuous_dt)
            / float(self.cfg.conductance_tau))
        w_eff = self._input_weights()
        if self.cfg.per_dim_conductance:
            self.g_syn = (rho * self.g_syn
                          + (1.0 - rho) * w_eff * x[None, None, :])
            total = self.g_syn.sum(dim=-1)
            target = ((self.g_syn * self.E_syn).sum(dim=-1)
                      / (1.0 + total))
            decay = torch.exp(-(1.0 + total) * float(self.cfg.continuous_dt))
            self.V_cond = target + (self.V_cond - target) * decay
            return self.V_cond
        self.g_syn = (rho * self.g_syn
                      + (1.0 - rho) * w_eff * x[None, :])
        total = self.g_syn.sum(dim=1)
        target = (self.g_syn * self.E_syn).sum(dim=1) / (1.0 + total)
        decay = torch.exp(-(1.0 + total) * float(self.cfg.continuous_dt))
        self.V_cond = target + (self.V_cond - target) * decay
        return self.V_cond

    def _continuous_step(self, x: torch.Tensor,
                         context: torch.Tensor | None,
                         prev_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gate = self._gate(context)
        xn = x / self.input_scale.clamp_min(1e-6)
        if self.cfg.conductance_synapse:
            self._conductance_step(x)
            gain_vec = (self.state_gain if self.state_gain.numel() else 1.0)
            vdrive = (self.W_c * self.V_cond * gain_vec
                      if self.cfg.per_dim_conductance
                      else self.W_c * self.V_cond[:, None] * gain_vec)
            if self.toggle_left > 0:
                if self.toggle_drive.numel() > 0:
                    vdrive = vdrive + self.toggle_drive * self.toggle_sign
                else:
                    vdrive = vdrive + float(self.cfg.toggle_gain) * self.toggle_sign
            drive = (vdrive
                     + torch.einsum("ndk,nk->nd", self.R, prev_h)
                     + self.bias)
            if self.inh_strength.numel() > 0:
                drive = drive - self.inh_strength * self.inh_rho
            equilibrium = torch.tanh(drive) * gate[:, None]
            beta = self.beta_hidden
            h = beta * prev_h + (1.0 - beta) * equilibrium
            if self.toggle_left > 0:
                self.toggle_left -= 1
            return h, xn, gate, drive
        drive = (torch.einsum("ndm,m->nd", self.W, xn)
                 + torch.einsum("ndk,nk->nd", self.R, prev_h)
                 + self.bias)
        if self.cfg.hidden_eligibility_drive:
            drive = drive + self._hidden_trace_drive()
        if self.cfg.input_trace_drive or self.cfg.continuous_time:
            drive = drive + self._input_trace_drive()
        if self.cfg.binding_trace_drive:
            drive = drive + self._binding_trace_drive()
        equilibrium = torch.tanh(drive) * gate[:, None]
        beta = self.beta_hidden
        h = beta * prev_h + (1.0 - beta) * equilibrium
        if self.toggle_left > 0:
            self.toggle_left -= 1
        return h, xn, gate, drive

    def _predict(self, h: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        if self.cfg.sparse_readout:
            code = self._readout_code(h)
            logits = torch.einsum("vm,v->m", self.sparse_W, code)
            if self.cfg.sparse_readout_bias:
                logits = logits + self.sparse_bias
            return logits * self.output_gain * self.target_scale
        z_hat = torch.einsum("ndz,nd->nz", self.Q, h)
        if context is not None and self.cfg.context_readout:
            z_hat = z_hat + torch.einsum("c,cdz,nd->nz", context, self.Q_context, h)
        if self.cfg.fixed_readout:
            base_logits = self._project(z_hat)
            return (base_logits.mean(dim=0) * self.output_gain
                    * self.target_scale)
        if self.cfg.direct_sum_readout:
            base_logits = self._project(z_hat)
            return base_logits.mean(dim=0) * self.output_gain * self.target_scale
        if self.cfg.per_cell_gain:
            base_logits = self._project(z_hat)
            logits = base_logits * self.gain[:, None] * self.output_gain
            weights = self._ensemble_weights(logits)
            ensemble = (weights[:, None] * logits).sum(dim=0)
            return ensemble * self.target_scale
        return (self._project(z_hat.mean(dim=0))
                * self.output_gain * self.target_scale)

    @torch.no_grad()
    def _obs_action_input(self, observation: torch.Tensor,
                          action: torch.Tensor) -> torch.Tensor:
        observation = torch.as_tensor(observation, dtype=torch.float32).reshape(-1)
        action = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
        m = int(self.cfg.input_dim)
        if observation.numel() != m:
            raise ValueError("observation dimension mismatch")
        if int(self.cfg.action_dim) <= 0:
            raise ValueError("observation prediction requires action_dim > 0")
        if action.numel() != int(self.cfg.action_dim):
            raise ValueError("action dimension mismatch")
        return torch.cat([observation, action], dim=0)

    @torch.no_grad()
    def advance_observation(self, observation: torch.Tensor,
                            action: torch.Tensor,
                            context: torch.Tensor | None = None) -> torch.Tensor:
        x = self._obs_action_input(observation, action)
        return self._advance_sensory_vector(x, context)

    @torch.no_grad()
    def advance_sensory(self, observation: torch.Tensor,
                        context: torch.Tensor | None = None) -> torch.Tensor:
        """Fuse one external observation into the persistent posterior state.

        Canonical A123 sensory input has no action slot. Motor command and its
        corollary copy are causally separate and therefore cannot enter here.
        """
        x = torch.as_tensor(observation, dtype=torch.float32).reshape(-1)
        if x.numel() != int(self.cfg.input_dim):
            raise ValueError("observation dimension mismatch")
        if int(self.cfg.action_dim) != 0:
            raise ValueError("advance_sensory requires action_dim == 0")
        return self._advance_sensory_vector(x, context)

    @torch.no_grad()
    def _advance_sensory_vector(self, x: torch.Tensor,
                                context: torch.Tensor | None) -> torch.Tensor:
        """Shared sensory-state update after the input vector is constructed."""
        before = self.H_prev
        h, _, gate, _ = self._continuous_step(x, context, before)
        if self.inh_strength.numel() > 0:
            # Intrinsic plasticity: each dimension adjusts its own excitability
            # so the effective gain R - g approaches the critical value 1. The
            # target is criticality, not an arbitrary activity set point; this is
            # what keeps the network responsive instead of saturating.
            b_rho = float(self.cfg.inh_beta)
            self.inh_rho = ((1.0 - b_rho) * self.inh_rho
                            + b_rho * h.abs().detach())
            r_diag = self.R.diagonal(dim1=1, dim2=2)
            if float(self.homeo_target.abs().sum()) > 0.0:
                # Mature phase: each cell holds its own developing activity rate.
                g_target = self.inh_strength + (self.inh_rho - self.homeo_target)
            else:
                # Developing phase: converge to critical gain first.
                g_target = r_diag - 1.0
            self.inh_strength = (self.inh_strength
                                 + float(self.cfg.inh_lr)
                                 * (g_target - self.inh_strength)
                                 ).clamp(0.0, 20.0)
        if self.syn_c_in.numel() > 0:
            # Input synapse growth: the same co-activity rule decides how strong
            # each input channel becomes. The action channel either earns its
            # strength through co-occurrence or gets pruned to zero.
            mu_in = float(self.cfg.syn_mu)
            x_in = x.detach()
            c_in = ((1.0 - mu_in) * self.syn_c_in
                    + mu_in * torch.einsum("nd,m->ndm", h.detach(), x_in))
            s_in = (self.syn_s_in
                    + float(self.cfg.syn_eta_g) * c_in.abs() * (1.0 - self.syn_s_in)
                    - float(self.cfg.syn_eta_p) * self.syn_s_in * (1.0 - c_in.abs()))
            s_in = s_in.clamp(0.0, 1.0)
            self.syn_c_in = c_in.detach()
            self.syn_s_in = s_in
            self.w_syn = (s_in
                          * torch.tanh(c_in.abs() * float(self.cfg.syn_dir_gain))
                          * float(self.cfg.syn_gain)).detach()
        if self.cfg.synaptogenesis:
            # Spinogenesis / pruning: the trace of co-activity decides which
            # synapses persist. Diagonal self-coupling stays as the inherited
            # intrinsic membrane property; only cross-position wiring grows.
            mu = float(self.cfg.syn_mu)
            c = ((1.0 - mu) * self.syn_corr
                 + mu * torch.einsum("ni,nj->nij", h, before))
            s = (self.syn_grow
                 + float(self.cfg.syn_eta_g) * c.abs() * (1.0 - self.syn_grow)
                 - float(self.cfg.syn_eta_p) * self.syn_grow * (1.0 - c.abs()))
            s = s.clamp(0.0, 1.0).detach()
            self.syn_corr = c.detach()
            self.syn_grow = s
            # The diagonal is the inherited intrinsic membrane coupling (the
            # developmental seed every neuron has); cross-position wiring is
            # what grows and prunes. Without it the state has no amplitude at
            # all and the correlation trace stays at zero.
            eye = torch.eye(int(self.cfg.state_dim), dtype=torch.bool)
            c_anti = c - c.transpose(1, 2)
            grown = (s * torch.tanh(c_anti * float(self.cfg.syn_dir_gain))
                     * float(self.cfg.syn_gain))
            self.R = torch.where(eye[None, :, :], self.R, grown.to(self.R.dtype))
        if self.cfg.synaptic_eligibility:
            # Timing trace lives at the state transition, where both the previous
            # and the new state exist. The error modulation that consumes it is
            # applied separately at learning time (three-factor rule).
            xn = x / self.input_scale.clamp_min(1e-6)
            self._update_eligibility(xn, h, before, gate)
        self.H_prev = h.detach()
        self.thought_ticks += 1
        self._push_history(h.detach())
        return h

    def _corollary_vector(self, corollary: torch.Tensor) -> torch.Tensor:
        c = torch.as_tensor(corollary, dtype=torch.float32).reshape(-1)
        if int(self.cfg.corollary_dim) <= 0:
            raise ValueError("corollary pathway is disabled")
        if c.numel() != int(self.cfg.corollary_dim):
            raise ValueError("corollary dimension mismatch")
        return c

    def _corollary_transition(self, corollary: torch.Tensor,
                              context: torch.Tensor | None = None,
                              state: torch.Tensor | None = None
                              ) -> tuple[torch.Tensor, torch.Tensor,
                                         torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure A123 predictive transition S_t --c_t--> S^-_{t+1}.

        No new sensory sample is consumed.  The motor copy changes the recurrent
        operator through the bilinear H x c term, exactly as derived in THEORY.
        """
        c = self._corollary_vector(corollary)
        h0 = self.H_prev if state is None else torch.as_tensor(
            state, dtype=torch.float32)
        if tuple(h0.shape) != tuple(self.H_prev.shape):
            raise ValueError("state shape mismatch")
        gate = self._gate(context)
        drive = (torch.einsum("ndk,nk->nd", self.R, h0)
                 + torch.einsum("ndkq,nk,q->nd", self.R_cor, h0, c)
                 + self.bias)
        if self.inh_strength.numel() > 0:
            drive = drive - self.inh_strength * self.inh_rho
        equilibrium = torch.tanh(drive) * gate[:, None]
        h = (self.beta_hidden * h0
             + (1.0 - self.beta_hidden) * equilibrium)
        return h, h0, c, gate, drive

    def _corollary_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Generic observation predictor used by canonical A123 only."""
        return torch.einsum("ndm,nd->m", self.G, h) / float(self.cfg.n_cells)

    @torch.no_grad()
    def predict_corollary(self, corollary: torch.Tensor,
                          context: torch.Tensor | None = None) -> torch.Tensor:
        """Counterfactual prediction without mutating the live ThinkState."""
        h, _, _, _, _ = self._corollary_transition(corollary, context)
        return torch.softmax(self._corollary_logits(h), dim=-1)

    @torch.no_grad()
    def advance_corollary(self, corollary: torch.Tensor,
                          context: torch.Tensor | None = None) -> torch.Tensor:
        """Commit one internally predicted state and retain its one-step credit."""
        if self.corollary_pending:
            raise RuntimeError("previous corollary transition has not been learned")
        h, h0, c, gate, drive = self._corollary_transition(corollary, context)
        self.corollary_pre_h = h0.detach().clone()
        self.corollary_last = c.detach().clone()
        self.corollary_gate = gate.detach().clone()
        self.corollary_drive = drive.detach().clone()
        self.corollary_pending = True
        self.H_prev = h.detach()
        self.thought_ticks += 1
        self._push_history(h.detach())
        return h

    @torch.no_grad()
    def learn_corollary(self, next_observation: torch.Tensor,
                        weight: float = 1.0) -> float:
        """Exact one-step local CE credit for the pending corollary transition."""
        if not self.corollary_pending:
            raise RuntimeError("no pending corollary transition")
        y = torch.as_tensor(next_observation, dtype=torch.float32).reshape(-1)
        if y.numel() != int(self.cfg.input_dim):
            raise ValueError("next observation dimension mismatch")
        h = self.H_prev
        logits = self._corollary_logits(h)
        p = torch.softmax(logits, dim=-1)
        target = int(torch.argmax(y))
        loss = -torch.log(p[target].clamp_min(1e-12))

        # eps already contains the 1/N factor from the population mean in logits.
        eps = (p - y) / float(self.cfg.n_cells)
        grad_h = torch.einsum("ndm,m->nd", self.G, eps)
        local_delta = (grad_h
                       * (1.0 - self.beta_hidden)[None, :]
                       * self.corollary_gate[:, None]
                       * (1.0 - torch.tanh(self.corollary_drive) ** 2))
        grad_r_cor = torch.einsum(
            "nd,nk,q->ndkq", local_delta,
            self.corollary_pre_h, self.corollary_last)
        grad_g = torch.einsum("m,nd->ndm", eps, h)

        w = float(weight)
        self.R_cor -= w * self.lr_recurrent * grad_r_cor
        self.G -= w * float(self.cfg.lr_pred) * grad_g
        self.R_cor.clamp_(-float(self.cfg.max_weight),
                          float(self.cfg.max_weight))
        self.G.clamp_(-float(self.cfg.max_weight), float(self.cfg.max_weight))
        self.corollary_pending = False
        return float(loss)

    @torch.no_grad()
    def set_observation_register(self, observation: torch.Tensor) -> None:
        if self.obs_register.numel() == 0:
            raise ValueError("dual_register is disabled")
        o = torch.as_tensor(observation, dtype=torch.float32).reshape(-1)
        if o.numel() != self.obs_register.numel():
            raise ValueError("observation dimension mismatch")
        self.obs_register = o.detach().clone()

    @torch.no_grad()
    def freeze_homeostatic_target(self) -> None:
        """Freeze each cell's own developing activity rate as its identity."""
        if self.homeo_target.numel() == 0:
            return
        self.homeo_target = self.inh_rho.detach().clone()

    @torch.no_grad()
    def begin_toggle(self, action: torch.Tensor | float) -> None:
        """Latch a toggle pulse direction from the current slow-state sign."""
        if self.toggle_sign.numel() == 0:
            raise ValueError("latched_toggle is disabled")
        a = float(torch.as_tensor(action).reshape(-1)[0])
        if a == 0.0:
            self.toggle_left = 0
            return
        sign_h = torch.sign(self.H_prev)
        sign_h = torch.where(sign_h == 0.0, torch.ones_like(sign_h), sign_h)
        slow = self.R.diagonal(dim1=1, dim2=2)[0] > 2.0
        if self.obs_register.numel() > 0:
            zsign = torch.sign((self.H_prev[:, slow]).sum())
            if float(zsign) == 0.0:
                zsign = torch.ones_like(zsign)
            z_bin = 0 if float(zsign) > 0 else 1
            b_idx = int(torch.argmax(self.obs_register))
            delta = int(math.floor((z_bin + a) / 2.0))
            b_idx = (b_idx + delta) % self.obs_register.numel()
            self.obs_register = torch.zeros_like(self.obs_register)
            self.obs_register[b_idx] = 1.0
        self.toggle_sign = torch.where(
            slow, -sign_h, torch.zeros_like(sign_h))
        if self.toggle_drive.numel() > 0:
            r = self.R.diagonal(dim1=1, dim2=2).clamp_min(1.0 + 1e-6)
            u_flip = (torch.acosh(torch.sqrt(r))
                      - torch.sqrt(r * (r - 1.0)))
            # u_flip is negative for the upper well; the required drive magnitude
            # is |u_flip|. Direction comes from toggle_sign, not from the sign here.
            drive = u_flip.abs().clamp_min(float(self.cfg.toggle_gain)) * 1.1
            self.toggle_drive = torch.where(
                slow[None, :], drive, torch.zeros_like(drive))
        self.toggle_left = int(self.cfg.toggle_ticks)

    @torch.no_grad()
    def adapt_state_gain(self, margin: torch.Tensor) -> None:
        """Bounded online gain adaptation from local success/time margin."""
        if self.state_gain.numel() == 0:
            raise ValueError("online_adapt is disabled")
        margin = torch.as_tensor(margin, dtype=torch.float32).reshape(-1)
        if margin.numel() != self.state_gain.numel():
            raise ValueError("margin dimension mismatch")
        step = torch.exp(self.cfg.gain_eta
                         * (self.cfg.gain_target_margin - margin))
        self.state_gain = torch.clamp(
            self.state_gain * step,
            float(self.cfg.gain_min), float(self.cfg.gain_max))

    @torch.no_grad()
    def set_synapse_mask(self, mask: torch.Tensor) -> None:
        """Freeze selected conductance channels; mask survives later updates."""
        mask = torch.as_tensor(mask, dtype=torch.float32)
        if mask.shape != self.w_syn.shape:
            raise ValueError("synapse mask shape mismatch")
        self.synapse_mask = mask.detach().clone()
        self.w_syn = self.w_syn * self.synapse_mask

    def _observation_z(self, h: torch.Tensor,
                       action: torch.Tensor | None = None,
                       observation: torch.Tensor | None = None) -> torch.Tensor:
        z = torch.einsum("ndm,nd->nm", self.G, h).mean(dim=0)
        if self.A.numel() > 0:
            if action is None:
                raise ValueError("action_readout requires action at prediction")
            a = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
            if a.numel() != int(self.cfg.action_dim):
                raise ValueError("action dimension mismatch")
            z = z + torch.einsum("mq,q->m", self.A, a)
        if self.O_int.numel() > 0:
            if observation is None:
                raise ValueError("readout_interactions require observation")
            o = torch.as_tensor(observation, dtype=torch.float32).reshape(-1)
            if o.numel() != int(self.cfg.input_dim):
                raise ValueError("observation dimension mismatch")
            z = z + torch.einsum("mi,i->m", self.O_int, o)
            slow = self.readout_slow.to(h.dtype)[None, :]
            z = z + torch.einsum("mdq,nd,q->m", self.Q_int, h * slow, a)
            slow_mask = self.slow_mask.to(h.dtype)[None, :]
            z_vote = (torch.sigmoid(self.z_gate_logit) if self.z_gate_logit.numel()
                      else torch.ones_like(h[0]))
            z_pre = (h * slow_mask * z_vote).sum()
            # Straight-through estimator: forward stays the discrete sign (+-1),
            # backward passes gradient through. sign() has zero derivative almost
            # everywhere, so without STE the z pathway can never be learned.
            zsign = z_pre.sign().detach() + (z_pre - z_pre.detach())
            if float(zsign) == 0.0:
                zsign = torch.ones_like(zsign)
            z = z + torch.einsum("mdq,nd,q->m", self.M_int,
                                 h * zsign, a)
            if self.cfg.world_specific_basis:
                z = z + torch.einsum("mi,i->m", self.P_int, o * a[0])
                slow_h = h * self.readout_slow.to(h.dtype)[None, :]
                zsign = torch.sign(slow_h.sum())
                if float(zsign) == 0.0:
                    zsign = torch.ones_like(zsign)
                z = z + torch.einsum("mi,i->m", self.Z_int, o * zsign)
                z = z + torch.einsum("mi,i->m", self.W_int, o * zsign * a[0])
        return z - z.mean()

    @torch.no_grad()
    def predict_observation(self, action: torch.Tensor | None = None,
                            context: torch.Tensor | None = None,
                            observation: torch.Tensor | None = None) -> torch.Tensor:
        if self.obs_register.numel() > 0:
            return self.obs_register.clamp_min(1e-12) / self.obs_register.sum()
        z = self._observation_z(self.H_prev, action, observation)
        # Fixed unit temperature: an adaptive temperature derived from the
        # current logit variance pins the softmax input at unit variance and
        # makes sharp conditional predictions impossible by construction.
        return torch.softmax(z, dim=-1)

    @torch.no_grad()
    def observe_observation(self, observation: torch.Tensor,
                            next_observation: torch.Tensor,
                            action: torch.Tensor,
                            context: torch.Tensor | None = None,
                            weight: float = 1.0) -> float:
        x = self._obs_action_input(observation, action)
        next_observation = torch.as_tensor(
            next_observation, dtype=torch.float32).reshape(-1)
        if next_observation.numel() != int(self.cfg.input_dim):
            raise ValueError("next observation dimension mismatch")
        v_prev = self.V_cond.clone()
        h, _, gate, drive = self._continuous_step(x, context, self.H_prev)
        z = self._observation_z(h, action, observation)
        p = torch.softmax(z, dim=-1)
        target = int(torch.argmax(next_observation))
        loss = -torch.log(p[target].clamp_min(1e-12))
        eps = (p - next_observation) / float(self.cfg.n_cells)
        delta = torch.einsum("ndm,m->nd", self.G, eps)
        eq = torch.tanh(drive)
        beta = self.beta_hidden
        dt = float(self.cfg.continuous_dt)
        rho = math.exp(-dt / float(self.cfg.conductance_tau))
        if self.cfg.per_dim_conductance:
            delta_v = ((1.0 - beta)[None, :] * gate[:, None]
                       * (1.0 - eq * eq) * self.W_c * delta)
            gsum = self.g_syn.sum(dim=-1)
            denom = 1.0 + gsum
            ddec = torch.exp(-denom * dt)
            target = (self.g_syn * self.E_syn).sum(dim=-1) / denom
            dv_dg = ((1.0 - ddec)[..., None]
                     * (self.E_syn - target[..., None]) / denom[..., None]
                     - (v_prev - target)[..., None] * dt * ddec[..., None])
            w = self.w_syn
            if not self.cfg.readout_only_credit:
                self.u_syn -= (float(weight) * self.cfg.lr_state
                               * delta_v[..., None] * dv_dg
                               * (1.0 - rho) * x[None, None, :] * w)
                self.w_syn = (torch.exp(self.u_syn).clamp_min(1e-3)
                              * (self.synapse_mask if self.synapse_mask.numel() else 1.0))
        else:
            beta_s = float(beta.mean())
            delta_v = ((1.0 - beta_s) * gate
                       * ((1.0 - eq * eq) * self.W_c * delta).sum(dim=1))
            gsum = self.g_syn.sum(dim=1)
            denom = 1.0 + gsum
            ddec = torch.exp(-denom * dt)
            target = (self.g_syn * self.E_syn).sum(dim=1) / denom
            dv_dg = ((1.0 - ddec)[:, None]
                     * (self.E_syn - target[:, None]) / denom[:, None]
                     - (v_prev - target)[:, None] * dt * ddec[:, None])
            w = self.w_syn
            if not self.cfg.readout_only_credit:
                self.u_syn -= (float(weight) * self.cfg.lr_state
                               * delta_v[:, None] * dv_dg
                               * (1.0 - rho) * x[None, :] * w)
                self.w_syn = (torch.exp(self.u_syn).clamp_min(1e-3)
                              * (self.synapse_mask if self.synapse_mask.numel() else 1.0))
        if not self.cfg.readout_only_credit:
            self.R -= float(weight) * self.lr_recurrent * torch.einsum("nd,nk->ndk", delta, self.hbar)
        self.G -= float(weight) * self.cfg.lr_pred * torch.einsum("m,nd->ndm", eps, h)
        if self.A.numel() > 0:
            self.A -= float(weight) * self.cfg.lr_pred * torch.einsum(
                "m,q->mq", eps, action)
            self.A = torch.clamp(self.A, -float(self.cfg.action_readout_max),
                                 float(self.cfg.action_readout_max))
        self.hbar = 0.9 * self.hbar + self.H_prev
        self.H_prev = h.detach()
        self.thought_ticks += 1
        self._push_history(h.detach())
        return float(loss)

    @torch.no_grad()
    def learn_observation(self, next_observation: torch.Tensor,
                          action: torch.Tensor,
                          weight: float = 1.0,
                          observation: torch.Tensor | None = None) -> float:
        """Readout-only CE update on the current state; no state transition."""
        next_observation = torch.as_tensor(
            next_observation, dtype=torch.float32).reshape(-1)
        if next_observation.numel() != int(self.cfg.input_dim):
            raise ValueError("next observation dimension mismatch")
        h = self.H_prev
        z = self._observation_z(h, action, observation)
        p = torch.softmax(z, dim=-1)
        target = int(torch.argmax(next_observation))
        loss = -torch.log(p[target].clamp_min(1e-12))
        eps = (p - next_observation) / float(self.cfg.n_cells)
        self.G -= float(weight) * self.cfg.lr_pred * torch.einsum(
            "m,nd->ndm", eps, h)
        a = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
        if self.O_int.numel() > 0:
            o = torch.as_tensor(observation, dtype=torch.float32).reshape(-1)
            self.O_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                "m,i->mi", eps, o)
            slow = self.readout_slow.to(h.dtype)[None, :]
            self.Q_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                "m,nd,q->mdq", eps, h * slow, a)
            slow_mask = self.slow_mask.to(h.dtype)[None, :]
            z_vote = (torch.sigmoid(self.z_gate_logit) if self.z_gate_logit.numel()
                      else torch.ones_like(h[0]))
            z_pre = (h * slow_mask * z_vote).sum()
            # Straight-through estimator: forward stays the discrete sign (+-1),
            # backward passes gradient through. sign() has zero derivative almost
            # everywhere, so without STE the z pathway can never be learned.
            zsign = z_pre.sign().detach() + (z_pre - z_pre.detach())
            if float(zsign) == 0.0:
                zsign = torch.ones_like(zsign)
            self.M_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                "m,nd,q->mdq", eps, h * zsign, a)
            if self.cfg.world_specific_basis:
                self.P_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                    "m,i->mi", eps, o * a[0])
                slow_h = h * self.readout_slow.to(h.dtype)[None, :]
                zsign = torch.sign(slow_h.sum())
                if float(zsign) == 0.0:
                    zsign = torch.ones_like(zsign)
                self.Z_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                    "m,i->mi", eps, o * zsign)
                self.W_int -= float(weight) * self.cfg.lr_pred * torch.einsum(
                    "m,i->mi", eps, o * zsign * a[0])
        if self.A.numel() > 0:
            self.A -= float(weight) * self.cfg.lr_pred * torch.einsum(
                "m,q->mq", eps, a)
            self.A = torch.clamp(self.A, -float(self.cfg.action_readout_max),
                                 float(self.cfg.action_readout_max))
        if self.cfg.input_plasticity and self.w_syn.numel() > 0:
            if observation is None:
                raise ValueError("input plasticity requires observation")
            x = self._obs_action_input(observation, action)
            # Three-factor input plasticity: eligibility is the co-activity of
            # the current state with the incoming input, gated by the readout
            # error. Synaptic scaling keeps total drive constant, the biological
            # counterpart of homeostatic weight normalisation.
            delta = torch.einsum("ndm,m->nd", self.G, eps)
            self.w_syn = self.w_syn - (float(weight) * float(self.cfg.input_lr)
                                       * delta[:, :, None] * x[None, None, :])
            # LTP/LTD balance through multiplicative decay keeps the total input
            # drive bounded without any hand-written per-dimension routing.
            self.w_syn = self.w_syn * (1.0 - float(self.cfg.input_wd))
            self.w_syn = self.w_syn.clamp(0.0, float(self.cfg.max_weight))
        if self.cfg.synaptic_eligibility:
            # Timing trace lives at the state transition, where both the previous
            # and the new state exist. The error modulation that consumes it is
            # applied separately at learning time (three-factor rule).
            modulation = torch.einsum("ndm,m->nd", self.G, eps)
            self._apply_eligibility(-modulation, weight)
        if float(self.cfg.mass_lr) > 0.0 or float(self.cfg.split_rate) > 0.0:
            usage = h.detach().abs().mean(dim=1)
            delta_cell = torch.einsum("ndm,m->nd", self.G, eps.detach())
            cell_error = delta_cell.abs().mean(dim=1)
            self._update_mass_and_split(usage, cell_error, None)
        return float(loss)

    @torch.enable_grad()
    def learn_observation_grad(self, next_observation: torch.Tensor,
                               action: torch.Tensor,
                               observation: torch.Tensor | None = None,
                               weight: float = 1.0) -> float:
        """One-step local-credit update of the input routing gate.

        Credit is bounded to the current state: ``H_prev`` is a constant input,
        no history is stored, no replay is used. Only the routing gate moves
        here; readout weights keep their local rule.
        """
        if self.input_gate_logit.numel() == 0:
            raise ValueError("input_plasticity is disabled")
        if observation is None:
            raise ValueError("routing update requires observation")
        next_observation = torch.as_tensor(
            next_observation, dtype=torch.float32).reshape(-1)
        x = self._obs_action_input(observation, action)
        h0 = self.H_prev.detach()
        rho = math.exp(-float(self.cfg.continuous_dt)
                       / float(self.cfg.conductance_tau))
        gate_logit = self.input_gate_logit.detach().clone().requires_grad_(True)
        gate_in = torch.sigmoid(gate_logit)
        w_eff = self.w_syn * gate_in
        g = rho * self.g_syn.detach() + (1.0 - rho) * w_eff * x[None, None, :]
        total = g.sum(dim=-1)
        target = (g * self.E_syn).sum(dim=-1) / (1.0 + total)
        decay = torch.exp(-(1.0 + total) * float(self.cfg.continuous_dt))
        V = target + (self.V_cond.detach() - target) * decay
        gain_vec = (self.state_gain if self.state_gain.numel() else 1.0)
        drive = (self.W_c * V * gain_vec
                 + torch.einsum("ndk,nk->nd", self.R, h0)
                 + self.bias)
        gate = self._gate(None)
        h = (self.beta_hidden * h0
             + (1.0 - self.beta_hidden) * torch.tanh(drive) * gate[:, None])
        z_leaf = None
        if self.z_gate_logit.numel():
            z_leaf = self.z_gate_logit.detach().clone().requires_grad_(True)
            self.z_gate_logit = z_leaf
        z = self._observation_z(h, action, observation)
        p = torch.softmax(z, dim=-1)
        idx = int(torch.argmax(next_observation))
        loss = -torch.log(p[idx].clamp_min(1e-12))
        leaves = [gate_logit] + ([z_leaf] if z_leaf is not None else [])
        grads = torch.autograd.grad(loss, leaves)
        # Single-step chain passes through saturating tanh, so raw gradients are
        # ~1e-8. RMS scaling is the adaptive step of homeostatic plasticity.
        with torch.no_grad():
            g_gate = grads[0]
            self.input_gate_logit.sub_(
                float(weight) * float(self.cfg.input_lr)
                * g_gate / g_gate.abs().mean().clamp_min(1e-12))
            # Bounded gate: without a range limit a fixed 0.01 step saturates
            # sigmoid within a few thousand steps and no routing is learned.
            self.input_gate_logit.clamp_(-2.0, 2.0)
            if z_leaf is not None:
                g_z = grads[1]
                self.z_gate_logit.sub_(
                    float(weight) * float(self.cfg.input_lr)
                    * g_z / g_z.abs().mean().clamp_min(1e-12))
                self.z_gate_logit.clamp_(-2.0, 2.0)
        return float(loss)

    @torch.no_grad()
    def think(self, ticks: int = 1, context: torch.Tensor | None = None) -> torch.Tensor:
        ticks = int(ticks)
        if ticks < 0:
            raise ValueError("ticks must be >= 0")
        if context is not None:
            context = torch.as_tensor(context, dtype=torch.float32).reshape(-1)
            self.last_context = context.detach().clone()
        if self.cfg.continuous_time:
            zero = torch.zeros(self.cfg.input_dim)
            for _ in range(ticks):
                prev_h = self.H_prev
                h, _, gate, _ = self._continuous_step(zero, context, prev_h)
                if self.cfg.synaptic_eligibility:
                    self._update_eligibility(zero, h, prev_h, gate)
                self._update_hidden_trace(h)
                self._update_input_trace(zero)
                self._update_binding_trace(zero, None)
                self.H_prev = h
                self.thought_ticks += 1
                self._push_history(h)
            return self._predict(self.H_prev, context)
        gate = self._gate(context)
        context_drive = torch.zeros(self.cfg.n_cells)
        if context is not None:
            context_drive = torch.sigmoid(context @ self.S)
        for tick in range(ticks):
            drive = (torch.einsum("ndk,nk->nd", self.R, self.H_prev)
                     + self.bias + context_drive[:, None])
            if self.cfg.hidden_eligibility_drive:
                drive = drive + self._hidden_trace_drive()
            if self.cfg.input_trace_drive:
                drive = drive + self._input_trace_drive()
            if self.cfg.binding_trace_drive:
                drive = drive + self._binding_trace_drive()
            prev_h = self.H_prev
            self.H_prev = torch.tanh(drive) * gate[:, None]
            if self.cfg.synaptic_eligibility:
                self._update_eligibility(
                    torch.zeros(self.cfg.input_dim), self.H_prev, prev_h, gate)
            self._update_hidden_trace(self.H_prev)
            self._update_input_trace(torch.zeros(self.cfg.input_dim))
            self._update_binding_trace(torch.zeros(self.cfg.input_dim), None)
            self.thought_ticks += 1
            if tick + 1 < ticks:
                self._push_history(self.H_prev)
        output = self._predict(self.H_prev, context)
        self._push_history(self.H_prev)
        return output

    @torch.no_grad()
    def advance(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """Advance the persistent state without any learning.

        This is the inference-time sequence step: it updates H_prev from the
        input and context, but leaves W/R/G/Q, mass, replay and splits alone.
        """
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        if x.numel() != self.cfg.input_dim:
            raise ValueError("input dimension mismatch")
        if context is not None:
            context = torch.as_tensor(context, dtype=torch.float32).reshape(-1)
            if context.numel() != self.cfg.context_dim:
                raise ValueError("context dimension mismatch")
            self.last_context = context.detach().clone()
        if self.cfg.continuous_time:
            prev_h = self.H_prev
            h, xn, gate, _ = self._continuous_step(x, context, prev_h)
            if self.cfg.synaptic_eligibility:
                self._update_eligibility(xn, h, prev_h, gate)
            self._update_hidden_trace(h)
            self._update_input_trace(x)
            self._update_binding_trace(x, context)
            self.H_prev = h
            self.thought_ticks += 1
            output = self._predict(h, context)
            self._push_history(h)
            return output
        gate = self._gate(context)
        xn = x / self.input_scale.clamp_min(1e-6)
        drive = (torch.einsum("ndm,m->nd", self.W, xn)
                 + torch.einsum("ndk,nk->nd", self.R, self.H_prev)
                 + self.bias)
        if self.cfg.hidden_eligibility_drive:
            drive = drive + self._hidden_trace_drive()
        if self.cfg.input_trace_drive:
            drive = drive + self._input_trace_drive()
        if self.cfg.binding_trace_drive:
            drive = drive + self._binding_trace_drive()
        h = torch.tanh(drive) * gate[:, None]
        if self.cfg.synaptic_eligibility:
            self._update_eligibility(xn, h, self.H_prev, gate)
        self._update_hidden_trace(h)
        self._update_input_trace(x)
        self._update_binding_trace(x, context)
        self.H_prev = h
        self.thought_ticks += 1
        output = self._predict(h, context)
        self._push_history(h)
        return output

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        if x.numel() != self.cfg.input_dim:
            raise ValueError("input dimension mismatch")
        if context is not None:
            context = torch.as_tensor(context, dtype=torch.float32).reshape(-1)
            if context.numel() != self.cfg.context_dim:
                raise ValueError("context dimension mismatch")
            self.last_context = context.detach().clone()
        if self.cfg.continuous_time:
            h, _, _, _ = self._continuous_step(x, context, self.H_prev)
            return self._predict(h, context)
        gate = self._gate(context)
        xn = x / self.input_scale.clamp_min(1e-6)
        drive = (torch.einsum("ndm,m->nd", self.W, xn)
                 + torch.einsum("ndk,nk->nd", self.R, self.H_prev)
                 + self.bias)
        if self.cfg.hidden_eligibility_drive:
            drive = drive + self._hidden_trace_drive()
        if self.cfg.input_trace_drive:
            drive = drive + self._input_trace_drive()
        if self.cfg.binding_trace_drive:
            drive = drive + self._binding_trace_drive()
        h = torch.tanh(drive) * gate[:, None]
        return self._predict(h, context)

    @torch.no_grad()
    def _local_update(self, x: torch.Tensor, y: torch.Tensor,
                      context: torch.Tensor | None, weight: float,
                      update_state: bool, update_scales: bool) -> float:
        cfg = self.cfg
        yn = y / self.target_scale.clamp_min(1e-6)
        if cfg.continuous_time:
            h, xn, gate, drive = self._continuous_step(x, context, self.H_prev)
            if cfg.synaptic_eligibility and update_state:
                self._update_eligibility(xn, h, self.H_prev, gate)
            if cfg.hidden_eligibility_drive and update_state:
                self._update_hidden_trace(h)
            if update_state:
                self._update_input_trace(x)
                self._update_binding_trace(x, context)
        else:
            gate = self._gate(context)
            xn = x / self.input_scale.clamp_min(1e-6)
            drive = (torch.einsum("ndm,m->nd", self.W, xn)
                     + torch.einsum("ndk,nk->nd", self.R, self.H_prev)
                     + self.bias)
            if cfg.hidden_eligibility_drive:
                drive = drive + self._hidden_trace_drive()
            if cfg.input_trace_drive:
                drive = drive + self._input_trace_drive()
            if cfg.binding_trace_drive:
                drive = drive + self._binding_trace_drive()
            h = torch.tanh(drive) * gate[:, None]
            if cfg.synaptic_eligibility and update_state:
                self._update_eligibility(xn, h, self.H_prev, gate)
            if cfg.hidden_eligibility_drive and update_state:
                self._update_hidden_trace(h)
            if cfg.input_trace_drive and update_state:
                self._update_input_trace(x)
            if cfg.binding_trace_drive and update_state:
                self._update_binding_trace(x, context)
        x_hat = torch.einsum("ndm,nd->nm", self.G, h)
        if cfg.sparse_readout:
            code, code_mask = self._sparse_code_and_mask(h)
            readout_code = self._readout_code(h)
            sparse_logits = torch.einsum("vm,v->m", self.sparse_W, readout_code)
            if cfg.sparse_readout_bias:
                sparse_logits = sparse_logits + self.sparse_bias
            sparse_prob = torch.softmax(sparse_logits, dim=-1)
            sparse_error = yn - sparse_prob
            if cfg.synaptic_eligibility and update_state:
                modulation = self._eligibility_modulation(
                    sparse_error, code_mask)
                self._apply_eligibility(modulation, weight)
            self.sparse_W += (float(weight) * float(cfg.sparse_lr)
                              * torch.outer(readout_code, sparse_error))
            if cfg.sparse_readout_bias:
                self.sparse_bias += (float(weight) * float(cfg.sparse_lr)
                                     * sparse_error)
            if float(cfg.sparse_wd) > 0.0:
                self.sparse_W *= (1.0 - float(cfg.sparse_wd))
                self.sparse_bias *= (1.0 - float(cfg.sparse_wd))
            self._clip_sparse_W()
            if (cfg.sparse_context_gradient and context is not None
                    and float(context.abs().sum()) > 0.0):
                sparse_W = self.sparse_W[:int(cfg.sparse_dim)]
                grad_code = torch.einsum("mv,v->m", sparse_W, sparse_error)
                grad_flat = torch.einsum(
                    "sm,m->s", self.sparse_E, grad_code * code_mask)
                flat_dim = self.cfg.n_cells * self.cfg.state_dim
                grad_h = grad_flat[:flat_dim].reshape(
                    self.cfg.n_cells, self.cfg.state_dim)
                tanh_drive = h / gate[:, None].clamp_min(1e-6)
                cell_pressure = (grad_h * tanh_drive).sum(dim=1)
                sig = torch.sigmoid(context @ self.S)
                grad_s = (context[:, None] * cell_pressure[None, :]
                          * gate[None, :] * (1.0 - sig)[None, :])
                self.S -= (float(weight) * float(cfg.context_gate_lr)
                           * grad_s)
                self.S.clamp_(-8.0, 8.0)
        z_hat = torch.einsum("ndz,nd->nz", self.Q, h)
        if context is not None and cfg.context_readout:
            z_hat = z_hat + torch.einsum("c,cdz,nd->nz", context, self.Q_context, h)
        base_logits = self._project(z_hat)
        if cfg.direct_sum_readout:
            y_hat = base_logits * self.output_gain
            ensemble_logits = y_hat.mean(dim=0)
            ensemble_probability = torch.softmax(ensemble_logits, dim=-1)
            ey = (yn[None, :] - ensemble_probability).expand_as(y_hat)
        elif cfg.per_cell_gain:
            y_hat = base_logits * self.gain[:, None] * self.output_gain
        else:
            y_hat = base_logits * self.output_gain
        ex = xn[None, :] - x_hat
        probability = None
        ensemble_probability = None
        if cfg.direct_sum_readout:
            pass
        elif cfg.fixed_readout:
            ensemble_logits = y_hat.mean(dim=0)
            ensemble_probability = torch.softmax(ensemble_logits, dim=-1)
            ey = yn[None, :] - ensemble_probability
        elif cfg.ensemble_loss:
            weights = self._ensemble_weights(y_hat)
            ensemble_logits = (weights[:, None] * y_hat).sum(dim=0)
            ensemble_probability = torch.softmax(ensemble_logits, dim=-1)
            error_scale = float(cfg.ensemble_loss_scale)
            if error_scale <= 0.0:
                error_scale = float(self.gain.numel())
            ey = (error_scale * weights[:, None]
                  * (yn[None, :] - ensemble_probability))
        elif cfg.output_loss == "ce":
            probability = torch.softmax(y_hat, dim=-1)
            ey = yn[None, :] - probability
        else:
            ey = yn[None, :] - y_hat
        ey_z = self._output_error(ey)
        self.last_ey_norm = float(ey.norm())
        self.last_ey_z_norm = float(ey_z.norm())
        delta = (torch.einsum("ndm,nm->nd", self.G, ex)
                 + torch.einsum("ndz,nz->nd", self.Q, ey_z))
        delta = delta * (1.0 - h * h)
        scale = delta.square().mean().sqrt().clamp_min(1e-6)
        delta = delta / torch.clamp(scale / cfg.max_delta, min=1.0)
        self.last_delta_scale = float(scale)
        self.last_delta_norm = float(delta.square().mean().sqrt())

        w = float(weight)
        if not cfg.synaptic_eligibility:
            self.W += w * self.lr_input * torch.einsum("nd,m->ndm", delta, xn)
            self.R += w * self.lr_recurrent * torch.einsum(
                "nd,nk->ndk", delta, self.H_prev)
        self.G += w * self.lr_input * torch.einsum("nm,nd->ndm", ex, h)
        self.Q += w * cfg.lr_pred * torch.einsum("nz,nd->ndz", ey_z, h)
        if context is not None and cfg.context_readout:
            index = int(torch.argmax(context))
            self.Q_context[index] += w * cfg.lr_pred * torch.einsum(
                "nz,nd->dz", ey_z, h)
        if (context is not None and cfg.context_gate_lr
                and not cfg.sparse_context_gradient):
            cell_pressure = (delta * h).mean(dim=1)
            self.S += w * cfg.context_gate_lr * context[:, None] * cell_pressure[None, :]
            self.S.clamp_(-8.0, 8.0)
        # Smooth L1 contraction: direction is continuous at zero.
        for buf in (self.W, self.R, self.G, self.Q):
            buf -= cfg.l1 * (buf / (buf.abs() + 1e-8))
            buf.clamp_(-cfg.max_weight, cfg.max_weight)
        if update_state:
            self.H_prev = h.detach()
            self._push_history(h)
            if float(cfg.output_gain_lr) > 0.0:
                base_std = float(base_logits.detach().mean(dim=0).std())
                rate = float(cfg.output_gain_lr)
                if self.base_logit_ema is None:
                    self.base_logit_ema = base_std
                else:
                    self.base_logit_ema = ((1.0 - rate) * self.base_logit_ema
                                           + rate * base_std)
                self.output_gain = torch.clamp(
                    torch.tensor(cfg.output_gain_target
                                 / max(self.base_logit_ema, 1e-6)),
                    0.01, 100.0)
            if cfg.per_cell_gain and ensemble_probability is not None:
                grad = (error_scale * weights
                        * ((ensemble_probability - yn[None, :])
                           * base_logits * self.output_gain).sum(dim=1)).detach()
                log_step = -float(cfg.gain_lr) * self.gain * grad
                self.gain = torch.clamp(
                    self.gain * torch.exp(log_step.clamp(-0.5, 0.5)),
                    0.01, 10.0)
            elif cfg.per_cell_gain and probability is not None:
                # True NLL gradient wrt log(gain):
                # dL/dlog(g_i) = g_i * sum_v (p_i - y)_v * base_logits_i[v]
                grad = ((probability - yn[None, :])
                        * base_logits * self.output_gain).sum(dim=1).detach()
                log_step = -float(cfg.gain_lr) * self.gain * grad
                self.gain = torch.clamp(
                    self.gain * torch.exp(log_step.clamp(-0.5, 0.5)),
                    0.01, 10.0)
            usage = h.detach().abs().mean(dim=1)
            centered = usage - usage.mean()
            norm = centered / (usage.std() + 1e-6)
            self.logit_a = torch.clamp(
                self.logit_a + cfg.activation_eta * norm, -8.0, 8.0)
            # Median centering keeps the population's midpoint at a=0.5 even
            # when a few cells are strongly positive; mean centering lets the
            # median drift negative until most cells sleep.
            self.logit_a = self.logit_a - self.logit_a.median()
            self.logit_a = self.logit_a.clamp(-6.0, 6.0)
            self.a = torch.sigmoid(self.logit_a)
            if cfg.fixed_readout and ensemble_probability is not None:
                nll = -(yn * torch.log(ensemble_probability + 1e-8)).sum()
                cell_error = (nll + (ex * ex).mean(dim=1)).detach()
            elif ensemble_probability is not None:
                nll = -(yn * torch.log(ensemble_probability + 1e-8)).sum()
                cell_error = (weights * nll
                              + (ex * ex).mean(dim=1)).detach()
            elif probability is not None:
                nll = -(yn[None, :] * torch.log(probability + 1e-8)).sum(dim=1)
                cell_error = (nll + (ex * ex).mean(dim=1)).detach()
            else:
                cell_error = ((ey * ey).mean(dim=1) + (ex * ex).mean(dim=1)).detach()
            self._update_mass_and_split(usage, cell_error, context)
            self.thought_ticks += 1
        if update_scales:
            self.input_scale.mul_(0.99).add_(0.01 * xn.square().mean().sqrt().clamp_min(1e-6))
            self.target_scale.mul_(0.99).add_(0.01 * yn.square().mean().sqrt().clamp_min(1e-6))
        return float((ey * ey).mean() + (ex * ex).mean())

    def _update_mass_and_split(self, usage: torch.Tensor,
                               cell_error: torch.Tensor,
                               context: torch.Tensor | None = None) -> None:
        """Clone selection: local contribution sets mass, mass sets division.

        Shared by every learning path so structure growth is not tied to one API.
        """
        cfg = self.cfg
        usage_mean = usage.mean()
        error_mean = cell_error.mean()
        if self.usage_ema is None:
            self.usage_ema = usage_mean.detach()
            self.error_ema = error_mean.detach()
        signal = ((usage / (self.usage_ema + 1e-6))
                  * (cell_error / (self.error_ema + 1e-6)))
        decay = float(cfg.signal_ema)
        self.usage_ema = decay * self.usage_ema + (1.0 - decay) * usage_mean
        self.error_ema = decay * self.error_ema + (1.0 - decay) * error_mean
        self.last_signal_std = float(signal.std())
        self.last_h_abs_std = float(usage.std())
        context_activity = self.mass.new_ones(self.cfg.n_cells)
        if context is not None:
            context_activity = torch.sigmoid(context @ self.S)
        total_mass = float(self.mass.sum())
        load = total_mass / max(self.mass_budget, 1e-6)
        self.last_load = load
        pressure = max(0.0, 1.0 - load) ** float(cfg.capacity_pressure)
        self.mass = self.mass + cfg.mass_lr * self.mass * (
            signal - 1.0 - cfg.mass_decay) * pressure * context_activity
        self.mass = self.mass.clamp(0.0, cfg.mass_max)
        total_mass = float(self.mass.sum())
        if total_mass > self.mass_budget:
            self.mass *= self.mass_budget / total_mass
        demand = float((self.mass * context_activity).sum())
        used_fraction = float((self.mass > 0.0).float().mean())
        slot_load = used_fraction / max(float(cfg.slot_capacity_fraction), 1e-6)
        slot_pressure = max(0.0, 1.0 - slot_load) ** float(cfg.capacity_pressure)
        self.split_accumulator += (
            float(cfg.split_rate) * demand * slot_pressure)
        while self.split_accumulator >= 1.0:
            if not self._divide_once():
                self.split_accumulator = 0.0
                break
            self.split_accumulator -= 1.0

    def _divide_once(self) -> bool:
        cfg = self.cfg
        context = self.last_context
        if float(context.abs().sum()) == 0.0:
            activity = self.mass.new_ones(self.cfg.n_cells)
        else:
            activity = torch.sigmoid(context @ self.S)
        free = torch.nonzero(self.mass <= 0.0, as_tuple=False).flatten()
        if free.numel() == 0:
            return False
        load = float(self.mass.sum()) / max(self.mass_budget, 1e-6)
        temperature = (cfg.split_temperature_min
                       + (cfg.split_temperature_base - cfg.split_temperature_min)
                       * max(0.0, 1.0 - load))
        temperature = max(temperature, 1e-3)
        log_score = (torch.log(self.mass + 1e-8)
                     + torch.log(activity + 1e-8))
        probability = torch.softmax(log_score / temperature, dim=0)
        sample_gen = torch.Generator().manual_seed(
            int(cfg.seed) + 7001 + int(self.division_count))
        parent = int(torch.multinomial(probability, 1, generator=sample_gen))
        child = int(free[0])
        half = float(self.mass[parent]) * 0.5
        gen = torch.Generator().manual_seed(
            int(cfg.seed) + 9001 + int(self.division_count))
        self.W[child] = self.W[parent] + cfg.division_noise * torch.randn(
            self.W[parent].shape, generator=gen)
        self.R[child] = self.R[parent] + cfg.division_noise * torch.randn(
            self.R[parent].shape, generator=gen)
        if self.R_cor.numel() > 0:
            self.R_cor[child] = self.R_cor[parent] + cfg.division_noise * torch.randn(
                self.R_cor[parent].shape, generator=gen)
        self.G[child] = self.G[parent] + cfg.division_noise * torch.randn(
            self.G[parent].shape, generator=gen)
        self.Q[child] = self.Q[parent] + cfg.division_noise * torch.randn(
            self.Q[parent].shape, generator=gen)
        # A / O_int / Q_int / M_int / P_int / Z_int / W_int are global readout
        # tensors indexed by output class, not by cell. They are not inherited
        # per division; only per-cell state and weights are copied.
        if cfg.per_dim_conductance:
            self.synapse_mask[child] = self.synapse_mask[parent]
        self.bias[child] = self.bias[parent]
        self.logit_a[child] = self.logit_a[parent]
        self.S[:, child] = self.S[:, parent]
        if cfg.conductance_synapse:
            self.w_syn[child] = self.w_syn[parent]
            self.E_syn[child] = self.E_syn[parent]
            self.g_syn[child] = self.g_syn[parent]
            self.V_cond[child] = self.V_cond[parent]
            self.W_c[child] = self.W_c[parent]
        self.H_prev[child] = 0.0
        self.parent_of[child] = parent
        self.mass[parent] = half
        self.mass[child] = half
        self.division_count += 1
        self.a = torch.sigmoid(self.logit_a)
        return True

    def observe(self, x: torch.Tensor, outcome: torch.Tensor,
                context: torch.Tensor | None = None) -> float:
        cfg = self.cfg
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        y = torch.as_tensor(outcome, dtype=torch.float32).reshape(-1)
        if x.numel() != cfg.input_dim or y.numel() != cfg.output_dim:
            raise ValueError("input/outcome dimension mismatch")
        if context is not None:
            context = torch.as_tensor(context, dtype=torch.float32).reshape(-1)
            if context.numel() != cfg.context_dim:
                raise ValueError("context dimension mismatch")
            self.last_context = context.detach().clone()
        # Continuous background replay: always one weighted old sample when
        # the buffer is nonempty. It uses the same local rule, does not move
        # the live state, and does not touch the running scales.
        if self.buffer:
            idx = int(torch.randint(0, len(self.buffer), (1,)))
            xr, yr, cr = self.buffer[idx]
            self._local_update(xr, yr, cr, cfg.replay_weight,
                               update_state=False, update_scales=False)
        error = self._local_update(x, y, context, 1.0,
                                   update_state=True, update_scales=True)
        self.last_error = error
        item = (x.detach().clone(), y.detach().clone(),
                torch.zeros(cfg.context_dim) if context is None else context.detach().clone())
        if len(self.buffer) < cfg.replay_capacity:
            self.buffer.append(item)
        else:
            self.buffer[self.buffer_ptr] = item
            self.buffer_ptr = (self.buffer_ptr + 1) % cfg.replay_capacity
        return error

    def reset_thought(self) -> None:
        """Reset the thought timeline without resetting learned activation."""
        self.H_prev.zero_()
        self.history.zero_()
        self.trace.zero_()
        self.elig_W.zero_()
        self.elig_R.zero_()
        self.hidden_trace.zero_()
        self.input_trace.zero_()
        self.binding_trace.zero_()
        self.g_syn.zero_()
        self.V_cond.zero_()
        if self.w_elig.numel() > 0:
            self.w_elig.zero_()
        if self.toggle_sign.numel() > 0:
            self.toggle_sign.zero_()
        self.toggle_left = 0
        self.last_context.zero_()
        self.thought_ticks = 0

    def freeze_thought(self) -> None:
        """Turn-boundary freeze: continuous state is retained, tick pauses."""
        return None

    def resume_thought(self) -> None:
        """Resume from the frozen continuous state."""
        return None

    def snapshot_thought(self) -> dict[str, torch.Tensor]:
        """Read-only clone of the continuous ThinkState."""
        return {
            "H_prev": self.H_prev.clone(),
            "input_trace": self.input_trace.clone(),
            "binding_trace": self.binding_trace.clone(),
            "hidden_trace": self.hidden_trace.clone(),
        }

    def reset_state(self) -> None:
        self.H_prev.zero_()
        self.history.zero_()
        self.trace.zero_()
        self.elig_W.zero_()
        self.elig_R.zero_()
        self.hidden_trace.zero_()
        self.input_trace.zero_()
        self.binding_trace.zero_()
        self.g_syn.zero_()
        self.V_cond.zero_()
        if self.w_elig.numel() > 0:
            self.w_elig.zero_()
        if self.toggle_sign.numel() > 0:
            self.toggle_sign.zero_()
        self.toggle_left = 0
        self.last_context.zero_()
        self.thought_ticks = 0
        self.logit_a.zero_()
        self.a = torch.sigmoid(self.logit_a)

    # strict checkpoint
    def save(self, path: str | Path) -> None:
        path = Path(path)
        payload = {
            "schema": SCHEMA,
            "config": asdict(self.cfg),
            "tensors": {
                "W": self.W, "R": self.R, "G": self.G, "Q": self.Q,
                "bias": self.bias, "H_prev": self.H_prev,
                "logit_a": self.logit_a, "S": self.S, "Q_context": self.Q_context,
                "mass": self.mass, "parent_of": self.parent_of,
                "input_scale": self.input_scale, "target_scale": self.target_scale,
                "output_gain": self.output_gain,
                "gain": self.gain,
                "sparse_E": self.sparse_E,
                "sparse_W": self.sparse_W,
                "history": self.history,
                "trace": self.trace,
                "last_context": self.last_context,
            },
            "thought_ticks": int(self.thought_ticks),
            "division_count": int(self.division_count),
            "split_accumulator": float(self.split_accumulator),
            "base_logit_ema": None if self.base_logit_ema is None else float(self.base_logit_ema),
            "usage_ema": None if self.usage_ema is None else float(self.usage_ema),
            "error_ema": None if self.error_ema is None else float(self.error_ema),
            "last_error": float(self.last_error),
        }
        if self.cfg.per_dim_conductance:
            payload["tensors"]["synapse_mask"] = self.synapse_mask
        if self.cfg.online_adapt:
            payload["tensors"]["state_gain"] = self.state_gain
        if self.input_gate_logit.numel() > 0:
            payload["tensors"]["input_gate_logit"] = self.input_gate_logit
        if self.cfg.dual_register:
            payload["tensors"]["obs_register"] = self.obs_register
        if self.cfg.readout_interactions:
            payload["tensors"]["O_int"] = self.O_int
            payload["tensors"]["Q_int"] = self.Q_int
            payload["tensors"]["M_int"] = self.M_int
            if self.cfg.world_specific_basis:
                payload["tensors"]["P_int"] = self.P_int
                payload["tensors"]["Z_int"] = self.Z_int
                payload["tensors"]["W_int"] = self.W_int
        if self.cfg.latched_toggle:
            payload["tensors"]["toggle_sign"] = self.toggle_sign
        if self.cfg.action_readout:
            payload["tensors"]["A"] = self.A
        if self.cfg.hetero_state:
            payload["tensors"]["beta_hidden"] = self.beta_hidden
            payload["tensors"]["tau_hidden_dims"] = self.tau_hidden_dims
        if int(self.cfg.action_dim) > 0:
            payload["tensors"]["obs_var"] = self.obs_var
            payload["tensors"]["grad_var"] = self.grad_var
            payload["tensors"]["xbar"] = self.xbar
            payload["tensors"]["hbar"] = self.hbar
            payload["tensors"]["w_elig"] = self.w_elig
            payload["tensors"]["u_syn"] = self.u_syn
        if self.D is not None:
            payload["tensors"]["D"] = self.D
        if self.cfg.sparse_readout_bias:
            payload["tensors"]["sparse_bias"] = self.sparse_bias
        if self.cfg.sparse_frame_codes:
            payload["tensors"]["sparse_history_E"] = self.sparse_history_E
        if self.cfg.sparse_history_dense:
            payload["tensors"]["sparse_history_dense_E"] = self.sparse_history_dense_E
        if self.cfg.synaptic_eligibility:
            payload["tensors"]["elig_W"] = self.elig_W
            payload["tensors"]["elig_R"] = self.elig_R
        if self.cfg.eligibility_readout:
            payload["tensors"]["elig_P"] = self.elig_P
        if self.cfg.hidden_eligibility_drive:
            payload["tensors"]["hidden_trace"] = self.hidden_trace
            payload["tensors"]["hidden_trace_gain"] = self.hidden_trace_gain
        if (self.cfg.input_trace_drive
                or (self.cfg.continuous_time
                    and self.cfg.continuous_input_trace)):
            payload["tensors"]["input_trace"] = self.input_trace
            payload["tensors"]["input_trace_proj"] = self.input_trace_proj
        if self.cfg.binding_trace_drive:
            payload["tensors"]["binding_trace"] = self.binding_trace
            payload["tensors"]["binding_trace_proj"] = self.binding_trace_proj
        if self.cfg.conductance_synapse:
            payload["tensors"]["w_syn"] = self.w_syn
            payload["tensors"]["E_syn"] = self.E_syn
            payload["tensors"]["g_syn"] = self.g_syn
            payload["tensors"]["V_cond"] = self.V_cond
            payload["tensors"]["W_c"] = self.W_c
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> "DivisionLocalErrorField":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("schema") != SCHEMA:
            raise RuntimeError("checkpoint schema mismatch")
        cfg = DivisionLocalErrorConfig(**payload["config"])
        field = cls(cfg)
        expected = {
            "W", "R", "G", "Q", "bias", "H_prev", "logit_a", "S",
            "Q_context", "mass", "parent_of", "input_scale", "target_scale",
            "output_gain", "gain", "sparse_E", "sparse_W",
            "history", "trace", "last_context",
        }
        if field.cfg.per_dim_conductance:
            expected.add("synapse_mask")
        if field.cfg.online_adapt:
            expected.add("state_gain")
        if field.cfg.dual_register:
            expected.add("obs_register")
        if field.cfg.readout_interactions:
            expected.add("O_int")
            expected.add("Q_int")
            expected.add("M_int")
            if field.cfg.world_specific_basis:
                expected.add("P_int")
                expected.add("Z_int")
                expected.add("W_int")
        if field.cfg.latched_toggle:
            expected.add("toggle_sign")
        if field.cfg.action_readout:
            expected.add("A")
        if field.cfg.hetero_state:
            expected.add("beta_hidden")
            expected.add("tau_hidden_dims")
        if int(field.cfg.action_dim) > 0:
            expected.add("obs_var")
            expected.add("grad_var")
            expected.add("xbar")
            expected.add("hbar")
            expected.add("w_elig")
            expected.add("u_syn")
        if field.D is not None:
            expected.add("D")
        if field.cfg.sparse_readout_bias:
            expected.add("sparse_bias")
        if field.cfg.sparse_frame_codes:
            expected.add("sparse_history_E")
        if field.cfg.sparse_history_dense:
            expected.add("sparse_history_dense_E")
        if field.cfg.synaptic_eligibility:
            expected.add("elig_W")
            expected.add("elig_R")
        if field.cfg.eligibility_readout:
            expected.add("elig_P")
        if field.cfg.hidden_eligibility_drive:
            expected.add("hidden_trace")
            expected.add("hidden_trace_gain")
        if (field.cfg.input_trace_drive
                or (field.cfg.continuous_time
                    and field.cfg.continuous_input_trace)):
            expected.add("input_trace")
            expected.add("input_trace_proj")
        if field.cfg.binding_trace_drive:
            expected.add("binding_trace")
            expected.add("binding_trace_proj")
        if field.cfg.conductance_synapse:
            expected.add("w_syn")
            expected.add("E_syn")
            expected.add("g_syn")
            expected.add("V_cond")
            expected.add("W_c")
        if set(payload["tensors"]) != expected:
            raise RuntimeError("checkpoint tensor keys do not match strict schema")
        for name in expected:
            got = payload["tensors"][name]
            current = getattr(field, name)
            if tuple(got.shape) != tuple(current.shape):
                raise RuntimeError(f"checkpoint tensor {name} shape mismatch")
            setattr(field, name, got.detach().clone().float())
        field.last_error = float(payload.get("last_error", 0.0))
        field.thought_ticks = int(payload.get("thought_ticks", 0))
        field.division_count = int(payload.get("division_count", 0))
        field.split_accumulator = float(payload.get("split_accumulator", 0.0))
        base_ema = payload.get("base_logit_ema")
        field.base_logit_ema = None if base_ema is None else float(base_ema)
        usage_ema = payload.get("usage_ema")
        error_ema = payload.get("error_ema")
        field.usage_ema = None if usage_ema is None else torch.tensor(float(usage_ema))
        field.error_ema = None if error_ema is None else torch.tensor(float(error_ema))
        field.parent_of = field.parent_of.long()
        field.a = torch.sigmoid(field.logit_a)
        field._clip_sparse_W()
        return field


def main() -> int:
    cfg = DivisionLocalErrorConfig(input_dim=8, output_dim=4, n_cells=96,
                                     state_dim=4, context_dim=4)
    field = DivisionLocalErrorField(cfg)
    gen = torch.Generator().manual_seed(7)
    maps = [{k: int(torch.randint(0, 4, (1,), generator=gen)) for k in range(8)}
            for _ in range(4)]
    for _ in range(2000):
        c = int(torch.randint(0, 4, (1,), generator=gen))
        k = int(torch.randint(0, 8, (1,), generator=gen))
        x = torch.zeros(8); x[k] = 1.0
        y = torch.zeros(4); y[maps[c][k]] = 1.0
        ctx = torch.zeros(4); ctx[c] = 1.0
        field.observe(x, y, ctx)
    print([float(field.a.min()), float(field.a.max()), float(field.a.mean())])
    for c in range(4):
        ctx = torch.zeros(4); ctx[c] = 1.0
        correct = sum(int(int(torch.argmax(field.forward(
            torch.eye(8)[k], ctx))) == maps[c][k]) for k in range(8))
        print(c, correct / 8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

