"""Neuron-level field v2: local pathways with LTD, pruning, context
separation, and fast/slow weights.

This remains a research prototype. It does not touch Brain3's runtime,
optimizer, memory or checkpoint. Its purpose is to test whether independent
neuron cells can form, retain and revise local pathways without global
backpropagation.

Each cell still computes its own dendritic branches and somatic state. The
learning rules are local:
  * LTP: co-active pre/post trace strengthens a connection;
  * LTD: unused/incorrect pathways decay;
  * pruning: tiny connections are removed;
  * replay: earlier experiences re-run the same local rule into slow weights;
  * context: a context signal biases which cells participate, so conflicting
    mappings need not overwrite exactly the same pathway.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NeuronFieldConfig:
    n_cells: int = 240
    n_cells_init: int = 96
    n_branches: int = 3
    input_dim: int = 8
    context_dim: int = 2
    output_dim: int = 4
    init_scale: float = 0.08
    recurrent_scale: float = 0.06

    lr_out: float = 0.08
    lr_hidden: float = 0.02
    slow_lr: float = 0.01
    slow_scale: float = 1.0
    weight_decay: float = 1e-4
    ltd: float = 2e-4
    prune_threshold: float = 2e-4
    trace_decay: float = 0.92

    replay_capacity: int = 4096
    replay_per_step: int = 2
    context_scale: float = 0.25
    seed: int = 0

    # Dynamic structural plasticity: grow cells when persistent error is high;
    # new cells are born silent and assigned to the currently active context.
    growth_step: int = 16
    growth_patience: int = 24
    growth_error: float = 0.35
    pred_lr: float = 0.005
    pred_gain: float = 0.15


class NeuronField:
    def __init__(self, config: NeuronFieldConfig | None = None) -> None:
        self.cfg = config or NeuronFieldConfig()
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        b, n, m, v = cfg.n_branches, cfg.n_cells, cfg.input_dim, cfg.output_dim

        # Fast pathway: learns the current experience.
        self.W = cfg.init_scale * rng.standard_normal((b, n, m)).astype(np.float32)
        self.R = cfg.recurrent_scale * rng.standard_normal((b, n, n)).astype(np.float32)
        self.branch_bias = 0.01 * rng.standard_normal((b, n)).astype(np.float32)
        self.soma_bias = 0.01 * rng.standard_normal(n).astype(np.float32)
        self.branch_gain = np.ones((b, n), dtype=np.float32) / b
        self.O = cfg.init_scale * rng.standard_normal((v, n)).astype(np.float32)
        self.O_context = 0.01 * rng.standard_normal(
            (cfg.context_dim, v, n)).astype(np.float32)
        # Each cell owns a local output vote, instead of every cell sharing one
        # global readout matrix. This is the "neuron as a computer" part.
        self.o_cell = cfg.init_scale * rng.standard_normal((n, v)).astype(np.float32)
        self.o_slow = np.zeros_like(self.o_cell)
        self.E_o = np.zeros_like(self.o_cell)

        # Slow pathway: only replay writes here, so earlier experience can
        # survive later online updates.
        self.W_slow = np.zeros_like(self.W)
        self.R_slow = np.zeros_like(self.R)
        self.O_slow = np.zeros_like(self.O)

        # Fixed local feedback and fixed context routing. Context does not
        # tell the field the answer; it only selects a disjoint cell group so
        # conflicting mappings do not have to overwrite one pathway.
        self.feedback = rng.standard_normal((n, v)).astype(np.float32)
        self.feedback /= np.linalg.norm(self.feedback, axis=1, keepdims=True) + 1e-6
        self.context = cfg.context_scale * rng.standard_normal(
            (cfg.context_dim, n)).astype(np.float32)
        self.context_select = np.zeros((cfg.context_dim, n), dtype=np.float32)
        group = max(1, cfg.n_cells_init // cfg.context_dim)
        for i in range(cfg.context_dim):
            start = i * group
            self.context_select[i, start:start + group] = 1.0

        self.active = np.zeros(n, dtype=np.float32)
        self.active[:cfg.n_cells_init] = 1.0
        self.growth_count = 0
        self.error_ema = 1.0
        self.growth_streak = 0

        # Each cell also tries to predict its own next somatic state from its
        # previous state. This is a local predictor, not a global model.
        self.V = 0.02 * rng.standard_normal((n, n)).astype(np.float32)
        self.pred_bias = np.zeros(n, dtype=np.float32)
        self.pred_error = np.zeros(n, dtype=np.float32)

        # Per-synapse short-term traces (LTP) and usage (LTD/pruning).
        self.E_W = np.zeros_like(self.W)
        self.E_R = np.zeros_like(self.R)
        self.E_O = np.zeros_like(self.O)
        self.usage_W = np.zeros_like(self.W)
        self.usage_R = np.zeros_like(self.R)

        self.h_prev = np.zeros(n, dtype=np.float32)
        self.h = np.zeros(n, dtype=np.float32)
        self.z = np.zeros((b, n), dtype=np.float32)
        self.logits = np.zeros(v, dtype=np.float32)
        self.probs = np.ones(v, dtype=np.float32) / v
        self.last_x = np.zeros(m, dtype=np.float32)
        self.last_context = np.zeros(cfg.context_dim, dtype=np.float32)
        self.last_error = 0.0
        self.replay: list[tuple[np.ndarray, np.ndarray, int]] = []

    @property
    def W_eff(self) -> np.ndarray:
        return self.W + self.cfg.slow_scale * self.W_slow

    @property
    def R_eff(self) -> np.ndarray:
        return self.R + self.cfg.slow_scale * self.R_slow

    @property
    def O_eff(self) -> np.ndarray:
        return self.O + self.cfg.slow_scale * self.O_slow

    def forward(self, x: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.shape[0] != cfg.input_dim:
            raise ValueError(f"input must have {cfg.input_dim} dims")
        if context is None:
            context = np.zeros(cfg.context_dim, dtype=np.float32)
            gate = np.ones(cfg.n_cells, dtype=np.float32)
        else:
            context = np.asarray(context, dtype=np.float32).reshape(-1)
            if context.shape[0] != cfg.context_dim:
                raise ValueError(f"context must have {cfg.context_dim} dims")
            if float(np.abs(context).sum()) == 0.0:
                gate = np.ones(cfg.n_cells, dtype=np.float32)
            else:
                gate = np.clip(context @ self.context_select, 0.0, 1.0)
        gate = gate * self.active
        self.last_x = x.copy()
        self.last_context = context.copy()

        ctx_drive = self.context.T @ context
        drive = (
            np.einsum("bnm,m->bn", self.W_eff, x)
            + np.einsum("bnk,k->bn", self.R_eff, self.h_prev)
            + self.branch_bias
            + ctx_drive[None, :]
        )
        self.z = (np.tanh(drive) * gate[None, :]).astype(np.float32)
        soma = np.sum(self.branch_gain * self.z, axis=0) + self.soma_bias
        self.h = np.tanh(soma).astype(np.float32)
        self.logits = (self.h @ (self.o_cell + self.cfg.slow_scale * self.o_slow)
                       ).astype(np.float32)
        shifted = self.logits - self.logits.max()
        exp = np.exp(shifted)
        self.probs = (exp / exp.sum()).astype(np.float32)
        return self.probs

    def predict(self) -> int:
        return int(np.argmax(self.logits))

    # ------------------------------------------------------------------
    # Local learning
    # ------------------------------------------------------------------
    def _local_error(self, target: int) -> tuple[np.ndarray, np.ndarray, float]:
        cfg = self.cfg
        onehot = np.zeros(cfg.output_dim, dtype=np.float32)
        onehot[target] = 1.0
        dy = (self.probs - onehot).astype(np.float32)
        loss = float(-np.log(max(float(self.probs[target]), 1e-9)))

        # Each cell predicts its own next somatic state from its previous one.
        self.pred_error = (self.h - np.tanh(self.V @ self.h_prev + self.pred_bias)
                           ).astype(np.float32)
        self.V -= cfg.pred_lr * np.outer(
            self.pred_error * (1.0 - self.h * self.h), self.h_prev)
        self.pred_bias -= cfg.pred_lr * self.pred_error * (1.0 - self.h * self.h)

        cell_error = (self.feedback @ dy) * (1.0 - self.h * self.h)
        cell_error = cell_error + cfg.pred_gain * self.pred_error
        branch_error = cell_error[None, :] * self.branch_gain * (1.0 - self.z * self.z)
        return dy, branch_error, loss

    def _apply_fast(self, target: int) -> float:
        cfg = self.cfg
        target = int(target)
        if not 0 <= target < cfg.output_dim:
            raise ValueError("target out of range")
        dy, branch_error, loss = self._local_error(target)
        self.last_error = loss

        # LTP with eligibility traces on the fast pathway.
        self.E_O = cfg.trace_decay * self.E_O + np.outer(dy, self.h)
        self.E_W = cfg.trace_decay * self.E_W + np.einsum(
            "bn,m->bnm", branch_error, self.last_x)
        self.E_R = cfg.trace_decay * self.E_R + np.einsum(
            "bn,k->bnk", branch_error, self.h_prev)
        self.O -= cfg.lr_out * self.E_O + cfg.ltd * self.O
        self.E_o = cfg.trace_decay * self.E_o + np.outer(self.h, dy)
        self.o_cell -= cfg.lr_out * self.E_o + cfg.ltd * self.o_cell
        self.W -= cfg.lr_hidden * self.E_W + cfg.ltd * self.W
        self.R -= cfg.lr_hidden * self.E_R + cfg.ltd * self.R

        # LTD/usage: active synapses survive, inactive ones decay and are
        # pruned. This is a continuous mask, not a learned gate.
        self.usage_W = 0.995 * self.usage_W + np.abs(self.E_W)
        self.usage_R = 0.995 * self.usage_R + np.abs(self.E_R)
        dead = self.usage_W < cfg.prune_threshold
        self.W = np.where(dead, 0.0, self.W).astype(np.float32)
        dead_r = self.usage_R < cfg.prune_threshold
        self.R = np.where(dead_r, 0.0, self.R).astype(np.float32)

        self.h_prev = self.h.copy()
        return self.last_error

    def _apply_slow(self, target: int) -> None:
        """Replay-only consolidation into the slow pathway."""
        cfg = self.cfg
        target = int(target)
        dy, branch_error, _ = self._local_error(target)
        self.o_slow -= cfg.slow_lr * np.outer(self.h, dy)
        self.W_slow -= cfg.slow_lr * np.einsum(
            "bn,m->bnm", branch_error, self.last_x)
        self.R_slow -= cfg.slow_lr * np.einsum(
            "bn,k->bnk", branch_error, self.h_prev)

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
        indices = np.arange(start, start + count)
        rng = np.random.default_rng(cfg.seed + 9001 + self.growth_count)
        self.W[:, indices, :] = cfg.init_scale * rng.standard_normal(
            (cfg.n_branches, count, cfg.input_dim)).astype(np.float32)
        self.R[:, indices, :] = cfg.recurrent_scale * rng.standard_normal(
            (cfg.n_branches, count, cfg.n_cells)).astype(np.float32)
        self.O[:, indices] = 0.0
        self.W_slow[:, indices, :] = 0.0
        self.R_slow[:, indices, :] = 0.0
        self.O_slow[:, indices] = 0.0
        self.active[indices] = 1.0

        context = self.last_context
        if float(np.abs(context).sum()) == 0.0:
            self.context_select[:, indices] = 1.0
        else:
            self.context_select[:, indices] = 0.0
            self.context_select[int(np.argmax(context)), indices] = 1.0
        self.growth_count += 1
        self.error_ema = 1.0
        self.growth_streak = 0

    def _snapshot(self):
        return (self.h.copy(), self.h_prev.copy(), self.z.copy(),
                self.last_x.copy(), self.last_context.copy(),
                self.E_W.copy(), self.E_R.copy(), self.E_O.copy(),
                self.probs.copy(), self.logits.copy(), float(self.last_error))

    def _restore(self, state) -> None:
        (self.h, self.h_prev, self.z, self.last_x, self.last_context,
         self.E_W, self.E_R, self.E_O, self.probs, self.logits,
         self.last_error) = state

    def learn(self, target: int, *, context: np.ndarray | None = None,
              replay: bool = True) -> float:
        cfg = self.cfg
        if context is not None:
            self.forward(self.last_x, context)
        x, ctx = self.last_x.copy(), self.last_context.copy()
        error = self._apply_fast(target)
        self._maybe_grow()
        self.replay.append((x, ctx, int(target)))
        if len(self.replay) > cfg.replay_capacity:
            self.replay.pop(0)

        if replay and cfg.replay_per_step > 0 and len(self.replay) > 1:
            rng = np.random.default_rng(len(self.replay) * 131 + int(target))
            live = self._snapshot()
            for _ in range(cfg.replay_per_step):
                old_x, old_ctx, old_target = self.replay[
                    int(rng.integers(0, len(self.replay)))]
                self.forward(old_x, old_ctx)
                self._apply_slow(old_target)
            self._restore(live)
        return error

    def reset_state(self) -> None:
        self.h_prev.fill(0.0)
        self.h.fill(0.0)
        self.z.fill(0.0)
        self.last_x.fill(0.0)
        self.last_context.fill(0.0)


def run_mapping(field: NeuronField, mapping: dict[int, int], steps: int,
                rng: np.random.Generator, context: np.ndarray | None = None) -> float:
    correct = 0
    for _ in range(steps):
        key = int(rng.integers(0, field.cfg.input_dim))
        x = np.zeros(field.cfg.input_dim, dtype=np.float32)
        x[key] = 1.0
        field.forward(x, context)
        if field.predict() == mapping[key]:
            correct += 1
        field.learn(mapping[key], context=context)
    return correct / max(1, steps)


def evaluate(field: NeuronField, mapping: dict[int, int], rng: np.random.Generator,
             steps: int = 200, context: np.ndarray | None = None) -> float:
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
    cfg = NeuronFieldConfig()
    field = NeuronField(cfg)
    keys = list(range(cfg.input_dim))

    # Contextual separation: same keys, different mappings per context.
    ctx0 = np.array([1.0, 0.0], dtype=np.float32)
    ctx1 = np.array([0.0, 1.0], dtype=np.float32)
    map0 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    map1 = {k: int(rng.integers(0, cfg.output_dim)) for k in keys}
    for _ in range(3000):
        ctx = ctx0 if rng.random() < 0.5 else ctx1
        mapping = map0 if ctx is ctx0 else map1
        k = int(rng.integers(0, cfg.input_dim))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field.forward(x, ctx)
        field.learn(mapping[k], context=ctx)
    acc0 = evaluate(field, map0, rng, context=ctx0)
    acc1 = evaluate(field, map1, rng, context=ctx1)
    print("contextual", round(acc0, 3), round(acc1, 3))

    # Disjoint-key retention with replay.
    field2 = NeuronField(cfg)
    half = cfg.input_dim // 2
    left = {k: int(rng.integers(0, cfg.output_dim)) for k in keys[:half]}
    right = {k: int(rng.integers(0, cfg.output_dim)) for k in keys[half:]}
    for _ in range(300):
        k = int(rng.integers(0, half))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field2.forward(x)
        field2.learn(left[k])
    before = evaluate(field2, left, rng)
    for _ in range(300):
        k = int(rng.integers(half, cfg.input_dim))
        x = np.zeros(cfg.input_dim, dtype=np.float32); x[k] = 1.0
        field2.forward(x)
        field2.learn(right[k])
    after = evaluate(field2, left, rng)
    new = evaluate(field2, right, rng)
    print("retention left before/after/new", round(before, 3), round(after, 3), round(new, 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
