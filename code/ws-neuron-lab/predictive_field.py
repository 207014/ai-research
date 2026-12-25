"""Predictive neuron field: each cell owns its prediction error.

No global loss, no shared readout, no backprop through the population. Each
cell predicts the observed input and the observed outcome from its own state
and updates only its own local weights from its own prediction errors.

This is a research prototype; it does not touch Brain3 runtime or checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PredictiveFieldConfig:
    n_cells: int = 96
    input_dim: int = 8
    context_dim: int = 2
    output_dim: int = 4
    init_scale: float = 0.05
    lr_state: float = 0.02
    lr_pred: float = 0.01
    weight_decay: float = 1e-4
    gate_scale: float = 0.2
    seed: int = 0


class PredictiveField:
    def __init__(self, config: PredictiveFieldConfig | None = None) -> None:
        self.cfg = config or PredictiveFieldConfig()
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        n, m, v = cfg.n_cells, cfg.input_dim, cfg.output_dim
        self.W = cfg.init_scale * rng.standard_normal((n, m)).astype(np.float32)
        self.R = 0.01 * rng.standard_normal((n, n)).astype(np.float32)
        self.G = cfg.init_scale * rng.standard_normal((n, m)).astype(np.float32)
        self.Q = cfg.init_scale * rng.standard_normal((n, v)).astype(np.float32)
        self.b = np.zeros(n, dtype=np.float32)

        # Fixed context routing: context selects a cell group, but never
        # carries the answer.
        self.context_select = np.zeros((cfg.context_dim, n), dtype=np.float32)
        group = max(1, n // cfg.context_dim)
        for c in range(cfg.context_dim):
            self.context_select[c, c * group:(c + 1) * group] = 1.0

        self.h = np.zeros(n, dtype=np.float32)
        self.h_prev = np.zeros(n, dtype=np.float32)
        self.x_hat = np.zeros((n, m), dtype=np.float32)
        self.y_hat = np.zeros((n, v), dtype=np.float32)
        self.prediction = np.zeros(v, dtype=np.float32)
        self.last_x = np.zeros(m, dtype=np.float32)
        self.last_context = np.zeros(cfg.context_dim, dtype=np.float32)
        self.last_error = 0.0

    def _gate(self, context: np.ndarray | None) -> np.ndarray:
        if context is None or float(np.abs(context).sum()) == 0.0:
            return np.ones(self.cfg.n_cells, dtype=np.float32)
        return np.clip(context @ self.context_select, 0.0, 1.0).astype(np.float32)

    def forward(self, x: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.shape[0] != cfg.input_dim:
            raise ValueError("input dimension mismatch")
        context_vec = (np.zeros(cfg.context_dim, dtype=np.float32)
                       if context is None else np.asarray(context, dtype=np.float32).reshape(-1))
        gate = self._gate(context_vec)
        self.last_x = x.copy()
        self.last_context = context_vec.copy()

        drive = self.W @ x + self.R @ self.h_prev + self.b
        self.h = np.tanh(drive).astype(np.float32) * gate
        self.x_hat = self.G * self.h[:, None]
        self.y_hat = self.Q * self.h[:, None]
        active = gate.sum()
        self.prediction = (self.y_hat.sum(axis=0) / max(1.0, float(active))).astype(np.float32)
        return self.prediction

    def predict(self) -> int:
        return int(np.argmax(self.prediction))

    def learn(self, outcome: int) -> float:
        """Local predictive update; each cell uses only its own errors."""
        cfg = self.cfg
        y = np.zeros(cfg.output_dim, dtype=np.float32)
        y[int(outcome)] = 1.0
        ex = self.last_x[None, :] - self.x_hat       # [N,M]
        ey = y[None, :] - self.y_hat                 # [N,V]
        # Local error at each cell's soma.
        delta = ((self.G * ex).sum(axis=1) + (self.Q * ey).sum(axis=1))
        delta = delta * (1.0 - self.h * self.h)
        self.W += cfg.lr_state * np.outer(delta, self.last_x)
        self.R += cfg.lr_state * np.outer(delta, self.h_prev)
        self.G += cfg.lr_pred * np.einsum("nm,n->nm", ex, self.h)
        self.Q += cfg.lr_pred * np.einsum("nv,n->nv", ey, self.h)
        self.W -= cfg.weight_decay * self.W
        self.R -= cfg.weight_decay * self.R
        self.G -= cfg.weight_decay * self.G
        self.Q -= cfg.weight_decay * self.Q
        self.h_prev = self.h.copy()
        self.last_error = float(np.mean(ey * ey) + np.mean(ex * ex))
        return self.last_error

    def reset_state(self) -> None:
        self.h.fill(0.0)
        self.h_prev.fill(0.0)


def run_task(field: PredictiveField, mapping: dict[int, int], steps: int,
             rng: np.random.Generator, context: np.ndarray | None = None) -> float:
    correct = 0
    for _ in range(steps):
        key = int(rng.integers(0, field.cfg.input_dim))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32)
        x[key] = 1.0
        field.forward(x, context)
        if field.predict() == mapping[key]:
            correct += 1
        field.learn(mapping[key])
    return correct / max(1, steps)


def evaluate(field: PredictiveField, mapping: dict[int, int], steps: int,
             rng: np.random.Generator, context: np.ndarray | None = None) -> float:
    keys = np.fromiter(mapping.keys(), dtype=np.int64)
    correct = 0
    for _ in range(steps):
        key = int(rng.choice(keys))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32)
        x[key] = 1.0
        field.forward(x, context)
        correct += int(field.predict() == mapping[key])
    field.reset_state()
    return correct / steps


def main() -> int:
    rng = np.random.default_rng(11)
    cfg = PredictiveFieldConfig()
    keys = list(range(cfg.input_dim))

    field = PredictiveField(cfg)
    static = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    for _ in range(600):
        k = int(rng.integers(0, cfg.input_dim))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field.forward(x)
        field.learn(static[k])
    print("static", round(evaluate(field, static, 300, rng), 3))

    c0 = np.array([1.0, 0.0], dtype=np.float32)
    c1 = np.array([0.0, 1.0], dtype=np.float32)
    m0 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    m1 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    field2 = PredictiveField(cfg)
    for _ in range(1500):
        ctx = c0 if rng.random() < 0.5 else c1
        mp = m0 if ctx is c0 else m1
        k = int(rng.integers(0, cfg.input_dim))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field2.forward(x, ctx)
        field2.learn(mp[k])
    print("context", round(evaluate(field2, m0, 300, rng, c0), 3),
          round(evaluate(field2, m1, 300, rng, c1), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
