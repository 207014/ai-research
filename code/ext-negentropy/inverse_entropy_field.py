"""A single fixed-step continuous dynamical field for online sequence learning.

The field has one state and one set of conductances. Inputs, delayed outcomes,
self-prediction residuals, and conductance plasticity all enter the same Euler
integrator. Eligibility fields are local-diagonal approximations to recurrent
sensitivities; they are not exact RTRL gradients.
"""

from __future__ import annotations

import copy
import hashlib
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args: object, **kwargs: object):
        def decorate(function: object):
            return function
        return decorate


Array = np.ndarray


@dataclass(frozen=True)
class FieldConfig:
    vocab_size: int = 16
    input_dim: int = 32
    state_dim: int = 48
    time_scales: tuple[float, ...] = (1.0, 8.0, 64.0)
    dt: float = 0.05
    tau_input: float = 0.50
    # A second, slower input relaxation keeps recent stream context in the
    # same continuous field.  It is state, not an addressable memory or a
    # separate encoder; frozen replay still evolves it causally.
    tau_context: float = 4.00
    # Long streams need a slower readout field. With the one-unit plasticity
    # time constant, Q decays on a few-hundred-step horizon and forgets useful
    # structure before a corpus stream can consolidate it.
    tau_readout: float = 16.00
    tau_feedback: float = 0.50
    tau_state: float = 1.00
    tau_plasticity: float = 1.00
    tau_covariance: float = 24.0
    tau_action_field: float = 12.0
    delay_steps: int = 4
    lambda_k: float = 0.08
    lambda_w: float = 0.12
    lambda_p: float = 0.10
    lambda_q: float = 0.10
    lambda_action: float = 0.12
    lambda_structure: float = 0.10
    lambda_self_model: float = 0.14
    eta_k: float = 0.90
    eta_w: float = 0.55
    eta_p: float = 0.75
    eta_q: float = 0.70
    eta_action: float = 0.35
    eta_structure: float = 0.30
    eta_self_model: float = 0.45
    alpha_k: float = 0.08
    alpha_w: float = 0.08
    homeostasis_gain: float = 0.16
    structural_gain: float = 0.45
    target_state_energy: float = 0.80
    target_effective_dimension: float = 12.0
    open_forcing_gain: float = 0.22
    open_drive_gain: float = 0.12
    input_drive_gain: float = 0.70
    feedback_drive_gain: float = 0.35
    softmax_temperature: float = 1.0
    epsilon: float = 1.0e-8
    # A continuously plastic global output field lets the same readout carry
    # the stream's baseline byte distribution while the state field learns
    # context-dependent deviations. It is part of the one field, not a
    # second model or a separate classifier.
    lambda_output_bias: float = 0.01
    eta_output_bias: float = 0.35
    # Direct input-to-output conductance inside the same field. This keeps
    # short causal dependencies available to the readout while the recurrent
    # state learns slower structure; it is not a second model or a router.
    lambda_input_output: float = 0.001
    eta_input_output: float = 3.0

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.input_dim < 1 or self.state_dim < 1:
            raise ValueError("field dimensions must be positive and vocab_size must be at least two")
        if not self.time_scales or any(not np.isfinite(value) or value <= 0.0 for value in self.time_scales):
            raise ValueError("time_scales must contain finite positive values")
        positive_times = (
            self.dt,
            self.tau_input,
            self.tau_context,
            self.tau_readout,
            self.tau_feedback,
            self.tau_state,
            self.tau_plasticity,
            self.tau_covariance,
            self.tau_action_field,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive_times):
            raise ValueError("integration step and time constants must be finite and positive")
        if any(self.dt > value for value in positive_times[1:]):
            raise ValueError("dt must not exceed any continuous-field time constant")
        if any(self.dt > value for value in self.time_scales):
            raise ValueError("dt must not exceed any conductance time scale")
        if self.delay_steps < 1:
            raise ValueError("delay_steps must be at least one integration step")
        if not np.isfinite(self.softmax_temperature) or self.softmax_temperature <= 0.0:
            raise ValueError("softmax_temperature must be finite and positive")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive")


def _normalised_columns(rng: np.random.Generator, rows: int, cols: int) -> Array:
    values = rng.normal(0.0, 1.0, size=(rows, cols))
    norms = np.sqrt(np.sum(values * values, axis=0, keepdims=True) + 1.0e-12)
    return values / norms


def _kernel_parameters(config: FieldConfig) -> Array:
    return np.asarray(
        (
            config.dt, config.tau_input, config.tau_feedback, config.tau_state,
            config.tau_plasticity, config.tau_covariance, config.tau_action_field,
            config.lambda_k, config.lambda_w, config.lambda_p, config.lambda_q,
            config.lambda_action, config.lambda_structure, config.lambda_self_model,
            config.eta_k, config.eta_w, config.eta_p, config.eta_q,
            config.eta_action, config.eta_structure, config.eta_self_model,
            config.alpha_k, config.alpha_w, config.homeostasis_gain,
            config.structural_gain, config.target_state_energy,
            config.target_effective_dimension, config.open_forcing_gain,
            config.open_drive_gain, config.input_drive_gain,
            config.feedback_drive_gain, config.softmax_temperature, config.epsilon,
            config.tau_context,
            config.lambda_output_bias, config.eta_output_bias,
            config.tau_readout,
            config.lambda_input_output, config.eta_input_output,
        ),
        dtype=np.float64,
    )


@njit(cache=True)
def _step_kernel(
    input_feature: Array,
    feedback_distribution: Array,
    sample_value: float,
    parameters: Array,
    time_scales: Array,
    input_lift: Array,
    feedback_lift: Array,
    open_projection: Array,
    s: Array,
    u: Array,
    input_context: Array,
    input_history: Array,
    y: Array,
    K: Array,
    W: Array,
    P: Array,
    Q: Array,
    output_bias: Array,
    B: Array,
    A: Array,
    G: Array,
    R: Array,
    covariance: Array,
    state_history: Array,
    action_history: Array,
    q_history: Array,
    eligibility_k: Array,
    eligibility_w: Array,
    eligibility_g: Array,
    eligibility_a: Array,
    eligibility_k_history: Array,
    eligibility_w_history: Array,
    eligibility_g_history: Array,
    eligibility_a_history: Array,
    state_mean: Array,
    last_action: Array,
    last_homeostasis: Array,
    history_cursor: int,
    learning_scale: float,
) -> tuple[int, Array]:
    dt = parameters[0]
    input_factor = dt / parameters[1]
    context_factor = dt / parameters[33]
    feedback_factor = dt / parameters[2]
    state_factor = dt / parameters[3]
    plasticity_factor = dt / parameters[4] * learning_scale
    readout_factor = dt / parameters[36] * learning_scale
    covariance_factor = dt / parameters[5]
    action_factor = dt / parameters[6] * learning_scale
    epsilon = parameters[32]
    lambda_output_bias = parameters[34]
    eta_output_bias = parameters[35]
    lambda_input_output = parameters[37]
    eta_input_output = parameters[38]

    previous_feedback = y.copy()
    # The current feature enters both a fast input field and a slower context
    # field.  They are both state in this same integrator: the fast component
    # preserves current-step alignment while the slower component carries
    # recent input history without a lookup table or a second model.
    input_context += context_factor * (input_feature - input_context)
    u += input_factor * (input_feature - u)
    y += feedback_factor * (feedback_distribution - y)
    # Preserve the original input scale when both time scales have settled on
    # the same feature; disagreement between them carries the temporal
    # context signal without doubling the drive magnitude.
    effective_input = 0.5 * (u + input_context)

    delayed_state = state_history[history_cursor]
    delayed_input = input_history[history_cursor]
    delayed_action = action_history[history_cursor]
    delayed_q = q_history[history_cursor]
    delayed_eligibility_k = eligibility_k_history[history_cursor]
    delayed_eligibility_w = eligibility_w_history[history_cursor]
    delayed_eligibility_g = eligibility_g_history[history_cursor]
    delayed_eligibility_a = eligibility_a_history[history_cursor]

    state_old = s.copy()
    eligibility_k_previous = eligibility_k.copy()
    eligibility_w_previous = eligibility_w.copy()
    eligibility_g_previous = eligibility_g.copy()

    centered_state = state_old - state_mean
    target_energy_per_dimension = parameters[25] / s.shape[0]
    covariance_drive = (
        target_energy_per_dimension * centered_state - covariance @ centered_state
    )
    energy_drive = (parameters[25] - centered_state @ centered_state) * centered_state
    covariance_trace = np.trace(covariance)
    covariance_square_trace = np.sum(covariance * covariance)
    effective_dimension = covariance_trace * covariance_trace / (
        covariance_square_trace + epsilon
    )
    diversity_gap = (parameters[26] - effective_dimension) / (parameters[26] + epsilon)
    input_open_signal = open_projection @ effective_input
    homeostasis = (
        covariance_drive
        + energy_drive
        + parameters[27] * diversity_gap * input_open_signal
    )
    last_homeostasis[:] = homeostasis

    soft_topology = np.tanh(G)
    structural_scale = parameters[24] / np.sqrt(float(s.shape[0]))
    recurrent_weights = W + structural_scale * soft_topology
    recurrent_conductance = recurrent_weights @ state_old
    input_conductance = np.zeros(s.shape[0], dtype=np.float64)
    for scale_index in range(K.shape[0]):
        input_conductance += K[scale_index] @ effective_input
    sensory_conductance = (
        parameters[29] * (input_lift @ effective_input)
        + parameters[30] * (feedback_lift @ previous_feedback)
    )
    centered_energy = centered_state @ centered_state
    orthogonal_open_drive = input_open_signal - centered_state * (
        centered_state @ input_open_signal / (centered_energy + epsilon)
    )
    open_drive = parameters[28] * diversity_gap * orthogonal_open_drive
    nonlinear_drive = np.tanh(
        input_conductance + sensory_conductance + recurrent_conductance + A @ last_action
    )
    s += state_factor * (
        -state_old + nonlinear_drive + open_drive + parameters[23] * homeostasis
    )
    state_mean += covariance_factor * (s - state_mean)
    centered_state = s - state_mean
    covariance += covariance_factor * (
        np.outer(centered_state, centered_state) - covariance
    )

    current_q = Q.copy()
    # The direct conductance sees the current external flow. The recurrent
    # state still carries slower context, while B preserves a causal local
    # byte transition in the same field without an addressable lookup.
    logits = current_q @ s + B @ input_feature + output_bias
    centered_logits = logits - np.max(logits)
    action = np.exp(centered_logits / parameters[31])
    action /= np.sum(action) + epsilon
    sampled_token = min(
        int(np.searchsorted(np.cumsum(action), sample_value)), action.shape[0] - 1
    )

    # P predicts the current input flow from the immediately preceding field state.
    prediction_error = u - P @ state_old
    # Feedback is paired with the action and state saved delay_steps earlier.
    feedback_mass = np.sum(feedback_distribution)
    action_error = feedback_distribution - feedback_mass * delayed_action
    # R models the one-step state change and feeds its residual back into plasticity.
    state_change = s - state_old
    self_model_error = state_change - R @ state_old
    prediction_state_error = P.T @ prediction_error
    delayed_state_error = delayed_q.T @ action_error
    prediction_energy = prediction_error @ prediction_error
    action_energy = action_error @ action_error
    self_model_energy = self_model_error @ self_model_error
    output_entropy = -np.sum(action * np.log(action + epsilon))

    activation_derivative = 1.0 - nonlinear_drive * nonlinear_drive
    trace_decay = (1.0 - state_factor) + state_factor * activation_derivative * np.diag(
        recurrent_weights
    )
    eligibility_k *= trace_decay[None, :, None]
    eligibility_k += (
        state_factor * activation_derivative[None, :, None] * effective_input[None, None, :]
    )
    eligibility_w *= trace_decay[:, None]
    eligibility_w += (
        state_factor
        * activation_derivative[:, None]
        * state_old[None, :]
    )
    eligibility_g *= trace_decay[:, None]
    eligibility_g += (
        state_factor * activation_derivative[:, None] * structural_scale
        * (1.0 - soft_topology * soft_topology) * state_old[None, :]
    )
    eligibility_a *= trace_decay[:, None]
    eligibility_a += state_factor * activation_derivative[:, None] * last_action[None, :]

    input_energy = effective_input @ effective_input
    state_energy = state_old @ state_old
    for scale_index in range(K.shape[0]):
        conductance_factor = dt / time_scales[scale_index] * learning_scale
        K[scale_index] += (
            conductance_factor * (
                -parameters[7] * K[scale_index]
                + parameters[14] * (
                    delayed_state_error[:, None] * delayed_eligibility_k[scale_index]
                    + prediction_state_error[:, None] * eligibility_k_previous[scale_index]
                    + self_model_error[:, None] * eligibility_k[scale_index]
                    - parameters[21] * K[scale_index] * input_energy
                )
            )
        )
    W += plasticity_factor * (
        -parameters[8] * W
        + parameters[15] * (
            delayed_state_error[:, None] * delayed_eligibility_w
            + prediction_state_error[:, None] * eligibility_w_previous
            + self_model_error[:, None] * eligibility_w
            - parameters[22] * W * state_energy
        )
    )
    P += plasticity_factor * (
        -parameters[9] * P + parameters[16] * np.outer(prediction_error, state_old)
    )
    Q += readout_factor * (
        -parameters[10] * Q + parameters[17] * np.outer(action_error, delayed_state)
    )
    output_bias += readout_factor * (
        -lambda_output_bias * output_bias + eta_output_bias * action_error
    )
    B += readout_factor * (
        -lambda_input_output * B
        + eta_input_output * np.outer(action_error, delayed_input)
    )
    A += action_factor * (
        -parameters[11] * A
        + parameters[18] * delayed_state_error[:, None] * delayed_eligibility_a
    )
    R += plasticity_factor * (
        -parameters[13] * R + parameters[20] * np.outer(self_model_error, state_old)
    )
    G += plasticity_factor * (
        -parameters[12] * G
        + parameters[19] * (
            delayed_state_error[:, None] * delayed_eligibility_g
            + prediction_state_error[:, None] * eligibility_g_previous
            + self_model_error[:, None] * eligibility_g
            + homeostasis[:, None] * eligibility_g
        )
    )

    state_history[history_cursor] = s
    input_history[history_cursor] = input_feature
    action_history[history_cursor] = action
    q_history[history_cursor] = current_q
    eligibility_k_history[history_cursor] = eligibility_k
    eligibility_w_history[history_cursor] = eligibility_w
    eligibility_g_history[history_cursor] = eligibility_g
    eligibility_a_history[history_cursor] = eligibility_a
    last_action[:] = action

    final_covariance_trace = np.trace(covariance)
    final_covariance_square_trace = np.sum(covariance * covariance)
    final_effective_dimension = final_covariance_trace * final_covariance_trace / (
        final_covariance_square_trace + epsilon
    )
    metrics = np.asarray(
        (
            prediction_energy,
            action_energy,
            output_entropy,
            self_model_energy,
            open_drive @ open_drive,
            final_effective_dimension,
            centered_state @ centered_state,
            state_old @ state_old,
            homeostasis @ homeostasis,
            np.sqrt(np.sum(eligibility_k * eligibility_k)),
            np.sqrt(np.sum(eligibility_w * eligibility_w)),
        ),
        dtype=np.float64,
    )
    return sampled_token, metrics


class InverseEntropyField:
    """One continuously evolving fixed-step field."""

    def __init__(self, config: FieldConfig | None = None, seed: int = 0) -> None:
        self.config = config or FieldConfig()
        self.rng = np.random.default_rng(seed)
        c = self.config
        self.kernel_parameters = _kernel_parameters(c)
        self.vocab_size = c.vocab_size
        self.input_dim = c.input_dim
        self.state_dim = c.state_dim
        self.time_scales = np.asarray(c.time_scales, dtype=np.float64)
        self.input_codes = _normalised_columns(self.rng, c.input_dim, c.vocab_size)
        self.task_codes = _normalised_columns(self.rng, c.input_dim, 3)
        self.input_lift = _normalised_columns(self.rng, c.state_dim, c.input_dim)
        self.feedback_lift = _normalised_columns(self.rng, c.state_dim, c.vocab_size)
        self.open_projection = _normalised_columns(self.rng, c.state_dim, c.input_dim)
        self.s = np.zeros(c.state_dim, dtype=np.float64)
        self.u = np.zeros(c.input_dim, dtype=np.float64)
        self.input_context = np.zeros(c.input_dim, dtype=np.float64)
        self.y = np.zeros(c.vocab_size, dtype=np.float64)
        self.K = self.rng.normal(0.0, 0.01, size=(len(c.time_scales), c.state_dim, c.input_dim))
        self.W = self.rng.normal(0.0, 0.008, size=(c.state_dim, c.state_dim))
        self.P = self.rng.normal(0.0, 0.008, size=(c.input_dim, c.state_dim))
        self.Q = self.rng.normal(0.0, 0.008, size=(c.vocab_size, c.state_dim))
        self.output_bias = np.zeros(c.vocab_size, dtype=np.float64)
        self.B = self.rng.normal(0.0, 0.004, size=(c.vocab_size, c.input_dim))
        self.A = self.rng.normal(0.0, 0.004, size=(c.state_dim, c.vocab_size))
        self.G = self.rng.normal(0.0, 0.003, size=(c.state_dim, c.state_dim))
        self.R = self.rng.normal(0.0, 0.003, size=(c.state_dim, c.state_dim))
        self.covariance = np.zeros((c.state_dim, c.state_dim), dtype=np.float64)
        self.state_mean = np.zeros(c.state_dim, dtype=np.float64)
        history_length = max(int(c.delay_steps), 1)
        self.state_history = np.zeros((history_length, c.state_dim), dtype=np.float64)
        self.input_history = np.zeros((history_length, c.input_dim), dtype=np.float64)
        self.action_history = np.full(
            (history_length, c.vocab_size), 1.0 / c.vocab_size, dtype=np.float64
        )
        self.q_history = np.repeat(self.Q[None, :, :], history_length, axis=0)
        self.eligibility_k = np.zeros_like(self.K)
        self.eligibility_w = np.zeros_like(self.W)
        self.eligibility_g = np.zeros_like(self.G)
        self.eligibility_a = np.zeros_like(self.A)
        self.eligibility_k_history = np.zeros((history_length,) + self.K.shape, dtype=np.float64)
        self.eligibility_w_history = np.zeros((history_length,) + self.W.shape, dtype=np.float64)
        self.eligibility_g_history = np.zeros((history_length,) + self.G.shape, dtype=np.float64)
        self.eligibility_a_history = np.zeros((history_length,) + self.A.shape, dtype=np.float64)
        self.last_homeostasis = np.zeros(c.state_dim, dtype=np.float64)
        self.history_cursor = 0
        self.last_action = np.full(c.vocab_size, 1.0 / c.vocab_size, dtype=np.float64)
        self.last_token = 0
        self.last_metrics: dict[str, float] = {}

    @property
    def state_energy_target(self) -> float:
        return self.config.target_state_energy

    def encode_input(self, content_index: int, task_weights: Array) -> Array:
        content = self.input_codes[:, int(content_index) % self.vocab_size]
        task = self.task_codes @ np.asarray(task_weights, dtype=np.float64)
        feature = content + task
        return feature / np.sqrt(float(feature @ feature) + 1.0e-12)

    def _step_with_learning_scale(
        self,
        input_feature: Array,
        feedback_distribution: Array,
        learning_scale: float,
    ) -> dict[str, float]:
        """Advance one step of the same field with a scalar plasticity exposure.

        ``learning_scale`` is an observation control used by frozen replay.  It
        does not create a second model or a second update rule: the same kernel
        integrates the state, delayed buffers, eligibility traces and readout;
        only the conductance plasticity exposure is set to zero for a replay
        clone.  The live path always passes ``1.0``.
        """
        input_feature = np.asarray(input_feature, dtype=np.float64)
        feedback_distribution = np.asarray(feedback_distribution, dtype=np.float64)
        self.last_token, metric_values = _step_kernel(
            input_feature,
            feedback_distribution,
            float(self.rng.random()),
            self.kernel_parameters,
            self.time_scales,
            self.input_lift,
            self.feedback_lift,
            self.open_projection,
            self.s,
            self.u,
            self.input_context,
            self.input_history,
            self.y,
            self.K,
            self.W,
            self.P,
            self.Q,
            self.output_bias,
            self.B,
            self.A,
            self.G,
            self.R,
            self.covariance,
            self.state_history,
            self.action_history,
            self.q_history,
            self.eligibility_k,
            self.eligibility_w,
            self.eligibility_g,
            self.eligibility_a,
            self.eligibility_k_history,
            self.eligibility_w_history,
            self.eligibility_g_history,
            self.eligibility_a_history,
            self.state_mean,
            self.last_action,
            self.last_homeostasis,
            self.history_cursor,
            float(learning_scale),
        )
        self.history_cursor = (self.history_cursor + 1) % self.state_history.shape[0]
        keys = (
            "prediction_energy", "action_energy", "output_entropy", "self_model_energy",
            "open_drive_energy", "effective_dimension", "centered_state_energy",
            "state_energy", "homeostasis_energy", "eligibility_k_norm", "eligibility_w_norm",
        )
        self.last_metrics = {key: float(value) for key, value in zip(keys, metric_values)}
        return dict(self.last_metrics)

    def step(self, input_feature: Array, feedback_distribution: Array) -> dict[str, float]:
        """Advance exactly one fixed Euler step; learning remains continuous."""
        return self._step_with_learning_scale(input_feature, feedback_distribution, 1.0)

    def step_frozen(self, input_feature: Array, feedback_distribution: Array) -> dict[str, float]:
        """Advance the same field for a frozen behavioral replay.

        The caller should use this only on a checkpoint clone.  The state and
        output continue to evolve causally, while K/W/P/Q/output-bias/B/A/G/R remain fixed so
        a held-out replay cannot silently teach the field.  This is a
        measurement condition, not a training/inference branch in the model.
        """
        return self._step_with_learning_scale(input_feature, feedback_distribution, 0.0)

    def _effective_dimension(self) -> float:
        trace = float(np.trace(self.covariance))
        square_trace = float(np.sum(self.covariance * self.covariance))
        return trace * trace / (square_trace + self.config.epsilon)

    def metrics(self) -> dict[str, float]:
        values = dict(self.last_metrics)
        values.update(
            {
                "state_energy": float(self.s @ self.s),
                "input_context_energy": float(self.input_context @ self.input_context),
                "centered_state_energy": float((self.s - self.state_mean) @ (self.s - self.state_mean)),
                "effective_dimension": self._effective_dimension(),
                "homeostasis_energy": float(self.last_homeostasis @ self.last_homeostasis),
                "k_norm": float(np.linalg.norm(self.K)),
                "w_norm": float(np.linalg.norm(self.W)),
                "p_norm": float(np.linalg.norm(self.P)),
                "q_norm": float(np.linalg.norm(self.Q)),
                "b_norm": float(np.linalg.norm(self.B)),
                "output_bias_norm": float(np.linalg.norm(self.output_bias)),
                "a_norm": float(np.linalg.norm(self.A)),
                "g_norm": float(np.linalg.norm(self.G)),
                "r_norm": float(np.linalg.norm(self.R)),
                "soft_topology_mean": float(np.mean(np.abs(np.tanh(self.G)))),
            }
        )
        return values

    def state_dict(self) -> dict[str, Any]:
        names = (
            "input_codes", "task_codes", "input_lift", "feedback_lift", "open_projection",
            "s", "u", "input_context", "y", "K", "W", "P", "Q", "output_bias", "B", "A", "G", "R",
            "covariance", "state_mean", "state_history", "input_history", "action_history",
            "q_history", "eligibility_k", "eligibility_w",
            "eligibility_g", "eligibility_a", "eligibility_k_history", "eligibility_w_history",
            "eligibility_g_history", "eligibility_a_history", "last_homeostasis",
            "history_cursor", "last_action", "last_token",
        )
        state = {name: np.asarray(getattr(self, name)).copy() for name in names}
        state["rng_state"] = copy.deepcopy(self.rng.bit_generator.state)
        return state

    def parameter_digest(self) -> str:
        """Return a stable digest of the mutable conductance fields only."""
        digest = hashlib.sha256()
        for name in ("K", "W", "P", "Q", "output_bias", "B", "A", "G", "R"):
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            digest.update(name.encode("utf-8"))
            digest.update(value.tobytes(order="C"))
        return digest.hexdigest()

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically persist the one field state, config and RNG lineage."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "inverse-entropy-field-checkpoint/v3",
            "config": self.config_dict(),
            "state": self.state_dict(),
            "parameter_digest": self.parameter_digest(),
        }
        temporary = target.with_name(target.name + f".{uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "InverseEntropyField":
        """Reload the same field implementation and verify its parameter digest."""
        target = Path(path)
        with target.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("schema") != "inverse-entropy-field-checkpoint/v3":
            raise ValueError("unsupported inverse-entropy checkpoint schema")
        state = payload.get("state")
        if not isinstance(state, dict) or "input_context" not in state or "input_history" not in state or "B" not in state:
            raise ValueError("inverse-entropy checkpoint is missing the current input-context/output-field state")
        field = cls(FieldConfig(**payload["config"]), seed=0)
        field.load_state_dict(state)
        expected = str(payload.get("parameter_digest", ""))
        if expected != field.parameter_digest():
            raise ValueError("inverse-entropy checkpoint parameter digest mismatch")
        return field

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if name == "rng_state":
                continue
            setattr(self, name, np.asarray(value).copy())
        self.history_cursor = int(np.asarray(self.history_cursor).item())
        self.last_token = int(np.asarray(self.last_token).item())
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

