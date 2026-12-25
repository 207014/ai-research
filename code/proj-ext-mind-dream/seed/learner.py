"""Learner adapter: drives the clean seed core through the oracle protocol.

This is a thin adapter, NOT part of the seed — it maps the oracle's
reset/train_example/predict onto the seed's real learning flow:
  tick(inputs, forced neutral action) -> capture_context -> learn(inputs,
  update=False) -> learn_result(context, target).
The control arm is a TRUE frozen-parameter seed (learning_rate=0) running the
identical flow, not a different architecture. No scaffolding imports.
"""
from __future__ import annotations

from seed.core import CoreConfig, SeedCore


class SeedLearner:
    def __init__(self, input_channels, output_channels, **config_overrides):
        self.input_channels = tuple(sorted(input_channels))
        self.output_channels = tuple(sorted(output_channels))
        self.config_overrides = config_overrides
        self.core = None

    def reset(self, seed: int, *, learn: bool) -> None:
        self._learn_enabled = learn
        cfg = CoreConfig(seed=seed, learning_rate=(0.04 if learn else 0.0),
                         **self.config_overrides)
        self.core = SeedCore(cfg, prediction_channels=self.input_channels,
                             action_channels=("act",))
        for channel in self.output_channels:
            self.core.add_result_channel(channel)

    def _forward(self, inputs: dict, *, traces: bool = True, adapt: bool = True):
        predictions, _ = self.core.tick(inputs, forced_actions={"act": 0.0},
                                        traces=traces, adapt=adapt)
        context = self.core.capture_context() if traces else None
        self.core.learn(inputs, update=False)  # settle pending, no sensory update
        return predictions, context

    def train_example(self, inputs: dict, target: dict) -> dict:
        adapt = getattr(self, "_learn_enabled", True)
        predictions, context = self._forward(inputs, traces=True, adapt=adapt)
        self.core.learn_result(context, target)  # lr=0 control freezes here
        return {k: predictions[k] for k in self.output_channels}

    def predict(self, inputs: dict) -> dict:
        predictions, _ = self._forward(inputs, traces=False, adapt=False)
        return {k: predictions[k] for k in self.output_channels}