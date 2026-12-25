"""Ablation: disable the learning_program leg (null it after each develop) and
measure held-out bit-acc. If learning recovers toward no_growth (~0.79), the
self-modified learning program (set.{slot} overwriting biases) is the collapse culprit."""
import sys
sys.path.insert(0, ".")
from seed.learner import SeedLearner


class GrowthNoLP(SeedLearner):
    def train_example(self, inputs, target):
        predictions, context = self._forward(inputs)
        self.core.learn_result(context, target)
        self.core.develop()
        self.core.learning_program = None  # ablate the learning_program leg
        return {k: predictions[k] for k in self.output_channels}


def byte_channels(prefix, byte):
    ch = {f"{prefix}.bit.{i}": 1.0 if byte & (1 << i) else -1.0 for i in range(8)}
    ch[f"{prefix}.present"] = 1.0
    return ch


def held_bit(learner, held):
    hits = tot = 0
    for i in range(1, len(held)):
        preds = learner.predict(byte_channels("in", held[i - 1]))
        actual = byte_channels("out", held[i])
        for k, want in actual.items():
            hits += int((preds[k] > 0) == (want > 0))
            tot += 1
    return hits / tot


raw = bytes(b for b in open("seed/experience.py", "rb").read() if b < 128)
train = raw[:1601]
held = raw[1601:1601 + 384]
in_ch = tuple([f"in.bit.{i}" for i in range(8)] + ["in.present"])
out_ch = tuple([f"out.bit.{i}" for i in range(8)] + ["out.present"])
for seed in (0, 1, 2):
    learner = GrowthNoLP(in_ch, out_ch)
    learner.reset(seed, learn=True)
    for step in range(1, 1601):
        i = (step - 1) % (len(train) - 1)
        learner.train_example(byte_channels("in", train[i]), byte_channels("out", train[i + 1]))
    print(f"seed {seed}: growth-no-learning_program held bit={held_bit(learner, held):.4f} "
          f"nodes={learner.core.node_count}", flush=True)