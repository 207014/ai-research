"""Vector-state predictive cells.

Each "neuron" is a small recurrent computer with its own D-dimensional state,
dendritic input weights, recurrent weights, input predictor and outcome
predictor. It learns only from its own prediction errors. No global loss and
no shared task-error broadcast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VectorFieldConfig:
    n_cells: int = 192
    n_cells_init: int = 64
    state_dim: int = 4
    input_dim: int = 8
    context_dim: int = 2
    output_dim: int = 4
    init_scale: float = 0.05
    lr_state: float = 0.03
    lr_pred: float = 0.03
    weight_decay: float = 1e-4
    ltd: float = 2e-4
    prune_threshold: float = 1e-4
    replay_capacity: int = 4096
    replay_per_step: int = 2
    growth_step: int = 16
    growth_patience: int = 40
    growth_error: float = 0.20
    seed: int = 0


class VectorPredictiveField:
    def __init__(self, config: VectorFieldConfig | None = None) -> None:
        self.cfg = config or VectorFieldConfig()
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        n, d, m, v = cfg.n_cells, cfg.state_dim, cfg.input_dim, cfg.output_dim
        self.W = cfg.init_scale * rng.standard_normal((n, d, m)).astype(np.float32)
        self.R = 0.01 * rng.standard_normal((n, d, d)).astype(np.float32)
        self.G = cfg.init_scale * rng.standard_normal((n, d, m)).astype(np.float32)
        self.Q = cfg.init_scale * rng.standard_normal((n, d, v)).astype(np.float32)
        self.b = np.zeros((n, d), dtype=np.float32)

        self.context_select = np.zeros((cfg.context_dim, n), dtype=np.float32)
        group = max(1, cfg.n_cells_init // cfg.context_dim)
        for c in range(cfg.context_dim):
            self.context_select[c, c * group:(c + 1) * group] = 1.0
        self.active = np.zeros(n, dtype=np.float32)
        self.active[:cfg.n_cells_init] = 1.0
        self.growth_count = 0
        self.error_ema = 1.0
        self.growth_streak = 0

        self.H = np.zeros((n, d), dtype=np.float32)
        self.H_prev = np.zeros((n, d), dtype=np.float32)
        self.x_hat = np.zeros((n, m), dtype=np.float32)
        self.y_hat = np.zeros((n, v), dtype=np.float32)
        self.prediction = np.zeros(v, dtype=np.float32)
        self.last_x = np.zeros(m, dtype=np.float32)
        self.last_context = np.zeros(cfg.context_dim, dtype=np.float32)
        self.last_error = 0.0
        self.replay: list[tuple[np.ndarray, np.ndarray, int]] = []

    def _gate(self, context: np.ndarray | None) -> np.ndarray:
        if context is None or float(np.abs(context).sum()) == 0.0:
            return self.active.copy()
        return (np.clip(context @ self.context_select, 0.0, 1.0)
                * self.active).astype(np.float32)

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

        drive = (np.einsum("ndm,m->nd", self.W, x)
                 + np.einsum("ndk,nk->nd", self.R, self.H_prev)
                 + self.b)
        self.H = (np.tanh(drive) * gate[:, None]).astype(np.float32)
        self.x_hat = np.einsum("ndm,nd->nm", self.G, self.H).astype(np.float32)
        self.y_hat = np.einsum("ndv,nd->nv", self.Q, self.H).astype(np.float32)
        active = float(gate.sum())
        self.prediction = (self.y_hat.sum(axis=0) / max(1.0, active)).astype(np.float32)
        return self.prediction

    def predict(self) -> int:
        return int(np.argmax(self.prediction))

    def _apply_update(self, outcome: int) -> float:
        cfg = self.cfg
        y = np.zeros(cfg.output_dim, dtype=np.float32)
        y[int(outcome)] = 1.0
        ex = self.last_x[None, :] - self.x_hat
        ey = y[None, :] - self.y_hat
        delta = (np.einsum("ndm,nm->nd", self.G, ex)
                 + np.einsum("ndv,nv->nd", self.Q, ey))
        delta *= (1.0 - self.H * self.H)
        self.W += cfg.lr_state * np.einsum("nd,m->ndm", delta, self.last_x)
        self.R += cfg.lr_state * np.einsum("nd,nk->ndk", delta, self.H_prev)
        self.G += cfg.lr_pred * np.einsum("nm,nd->ndm", ex, self.H)
        self.Q += cfg.lr_pred * np.einsum("nv,nd->ndv", ey, self.H)
        for arr in (self.W, self.R, self.G, self.Q):
            arr -= cfg.ltd * arr
            arr[np.abs(arr) < cfg.prune_threshold] = 0.0
        self.H_prev = self.H.copy()
        self.last_error = float(np.mean(ey * ey) + np.mean(ex * ex))
        return self.last_error

    def _maybe_grow(self) -> None:
        cfg = self.cfg
        self.error_ema = 0.95 * self.error_ema + 0.05 * self.last_error
        if self.error_ema <= cfg.growth_error:
            self.growth_streak = 0
            return
        self.growth_streak += 1
        if self.growth_streak < cfg.growth_patience:
            return
        used = int(self.active.sum())
        room = cfg.n_cells - used
        if room <= 0:
            return
        count = min(cfg.growth_step, room)
        start = used
        idx = np.arange(start, start + count)
        rng = np.random.default_rng(cfg.seed + 7001 + self.growth_count)
        self.W[idx] = cfg.init_scale * rng.standard_normal(
            (count, cfg.state_dim, cfg.input_dim)).astype(np.float32)
        self.R[idx] = 0.0
        self.G[idx] = 0.0
        self.Q[idx] = 0.0
        self.b[idx] = 0.0
        self.active[idx] = 1.0
        ctx = self.last_context
        if float(np.abs(ctx).sum()) == 0.0:
            self.context_select[:, idx] = 1.0
        else:
            self.context_select[:, idx] = 0.0
            self.context_select[int(np.argmax(ctx)), idx] = 1.0
        self.growth_count += 1
        self.error_ema = 1.0
        self.growth_streak = 0

    def _snapshot(self):
        return (self.H.copy(), self.H_prev.copy(), self.x_hat.copy(),
                self.y_hat.copy(), self.prediction.copy(), self.last_x.copy(),
                self.last_context.copy(), float(self.last_error))

    def _restore(self, state) -> None:
        (self.H, self.H_prev, self.x_hat, self.y_hat, self.prediction,
         self.last_x, self.last_context, self.last_error) = state

    def learn(self, outcome: int, *, context: np.ndarray | None = None,
              replay: bool = True) -> float:
        cfg = self.cfg
        if context is not None:
            self.forward(self.last_x, context)
        x, ctx = self.last_x.copy(), self.last_context.copy()
        error = self._apply_update(outcome)
        self._maybe_grow()
        self.replay.append((x, ctx, int(outcome)))
        if len(self.replay) > cfg.replay_capacity:
            self.replay.pop(0)
        if replay and cfg.replay_per_step > 0 and len(self.replay) > 1:
            rng = np.random.default_rng(len(self.replay) * 131 + int(outcome))
            live = self._snapshot()
            for _ in range(cfg.replay_per_step):
                old_x, old_ctx, old_outcome = self.replay[
                    int(rng.integers(0, len(self.replay)))]
                self.forward(old_x, old_ctx)
                self._apply_update(old_outcome)
            self._restore(live)
        return error

    def reset_state(self) -> None:
        self.H.fill(0.0)
        self.H_prev.fill(0.0)


def run(field: VectorPredictiveField, mapping: dict[int, int], steps: int,
        rng: np.random.Generator, context: np.ndarray | None = None) -> float:
    correct = 0
    for _ in range(steps):
        key = int(rng.integers(0, field.cfg.input_dim))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32); x[key] = 1.0
        field.forward(x, context)
        if field.predict() == mapping[key]:
            correct += 1
        field.learn(mapping[key])
    return correct / max(1, steps)


def evaluate(field: VectorPredictiveField, mapping: dict[int, int], steps: int,
             rng: np.random.Generator, context: np.ndarray | None = None) -> float:
    keys = np.fromiter(mapping.keys(), dtype=np.int64)
    correct = 0
    for _ in range(steps):
        key = int(rng.choice(keys))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32); x[key] = 1.0
        field.forward(x, context)
        correct += int(field.predict() == mapping[key])
    field.reset_state()
    return correct / steps


def main() -> int:
    cfg = VectorFieldConfig()
    rng = np.random.default_rng(11)
    keys = list(range(cfg.input_dim))
    field = VectorPredictiveField(cfg)
    mapping = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    for _ in range(1000):
        run(field, mapping, 1, rng)
    print("static", round(evaluate(field, mapping, 300, rng), 3))

    c0 = np.array([1.0, 0.0], dtype=np.float32)
    c1 = np.array([0.0, 1.0], dtype=np.float32)
    m0 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    m1 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    field2 = VectorPredictiveField(cfg)
    for _ in range(2000):
        ctx = c0 if rng.random() < 0.5 else c1
        mp = m0 if ctx is c0 else m1
        run(field2, mp, 1, rng, ctx)
    print("context", round(evaluate(field2, m0, 300, rng, c0), 3),
          round(evaluate(field2, m1, 300, rng, c1), 3))

    # Disjoint-key retention with replay.
    field3 = VectorPredictiveField(cfg)
    half = cfg.input_dim // 2
    left = {k: int(rng.integers(0, cfg.output_dim)) for k in keys[:half]}
    right = {k: int(rng.integers(0, cfg.output_dim)) for k in keys[half:]}
    for _ in range(400):
        k = int(rng.integers(0, half))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field3.forward(x)
        field3.learn(left[k])
    before = evaluate(field3, left, 300, rng)
    for _ in range(400):
        k = int(rng.integers(half, cfg.input_dim))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field3.forward(x)
        field3.learn(right[k])
    print("retention", round(before, 3), round(evaluate(field3, left, 300, rng), 3),
          round(evaluate(field3, right, 300, rng), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
