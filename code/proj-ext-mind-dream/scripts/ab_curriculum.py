"""Strong-curriculum growth A/B — PRE-REGISTERED (decided before running).

Why this exists (measured 2026-11-16): both old testbeds hit their measurement
floors (parity is memorization-saturated: train 1.00 / held 0.50; sequence is
1/11 bytes, unstable). Neither can discriminate growth benefit or harm.

Curriculum: single continuous pass (each byte seen ONCE) over a long ASCII
English stream from a local source file. Memorization is impossible by
construction; only learned structure (words, syntax, code patterns) transfers
to unseen bytes. Split: train = first N_TRAIN bytes, held = the next
HELD_BYTES bytes (never trained, contiguous).

Arms (same seed + same stream + same steps):
  no_growth  : SeedLearner (lr>0), no develop()
  growth     : GrowthLearner (lr>0), seed's own develop() after each example
  frozen     : SeedLearner with lr=0 (true control)

PRIMARY metric: held-out next-byte mean bit-channel accuracy (9 channels,
sign match) -> resolution 1/9 per byte, averaged over HELD_BYTES.
SECONDARY: held-out byte full-correct rate.

PRE-REGISTERED gates (do NOT change after running):
  V (viability)  : no_growth final bit-acc >= frozen final + 0.03
                   If FAIL -> curriculum not discriminating for this subject;
                   STOP, iterate the curriculum, do NOT blame or praise growth.
  G (growth)     : growth final bit-acc >= no_growth final - 0.02  (non-harm)
  G+ (benefit)   : growth final bit-acc >  no_growth final + 0.02  (claim only if held)
Budget: default STEPS = corpus length capped; curve at 9 points.

Usage: python ab_curriculum.py [seeds_csv] [steps] [held_bytes] [src_file]
ASCII-only output on purpose (Windows GBK console).
"""
import sys
import time
sys.path.insert(0, '.')

from seed.learner import SeedLearner

DEFAULT_SRC = "seed/experience.py"
N_EVAL_POINTS = 9


class GrowthLearner(SeedLearner):
    def train_example(self, inputs, target):
        predictions, context = self._forward(inputs)
        self.core.learn_result(context, target)
        self.core.develop()
        return {k: predictions[k] for k in self.output_channels}


def byte_channels(prefix, byte):
    channels = {f"{prefix}.bit.{i}": 1.0 if byte & (1 << i) else -1.0 for i in range(8)}
    channels[f"{prefix}.present"] = 1.0
    return channels


def held_metrics(learner, held):
    bit_hits = 0
    bit_total = 0
    byte_hits = 0
    for i in range(1, len(held)):
        preds = learner.predict(byte_channels("in", held[i - 1]))
        actual = byte_channels("out", held[i])
        all_ok = True
        for key, want in actual.items():
            got = preds[key]
            ok = (got > 0) == (want > 0)
            bit_hits += int(ok)
            bit_total += 1
            all_ok = all_ok and ok
        byte_hits += int(all_ok)
    return bit_hits / bit_total, byte_hits / max(1, len(held) - 1)


def run_arm(name, factory, seed, train, held, steps):
    learner = factory()
    learner.reset(seed, learn=True)
    curve = []
    marks = {max(1, round(steps * k / N_EVAL_POINTS)) for k in range(1, N_EVAL_POINTS + 1)}
    t0 = time.time()
    for step in range(1, steps + 1):
        i = (step - 1) % (len(train) - 1)
        inputs = byte_channels("in", train[i])
        target = byte_channels("out", train[i + 1])
        learner.train_example(inputs, target)
        if step in marks:
            bit_acc, byte_acc = held_metrics(learner, held)
            nodes = learner.core.node_count if learner.core else 0
            curve.append((step, round(bit_acc, 4), round(byte_acc, 4), nodes))
            print(f"  [{name.strip()}] step={step} bit={bit_acc:.4f} byte={byte_acc:.4f} "
                  f"nodes={nodes} {time.time()-t0:.0f}s", flush=True)
    return curve


class FrozenLearner(SeedLearner):
    def reset(self, seed, *, learn):
        super().reset(seed, learn=False)


def main():
    seeds = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"])]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    held_bytes = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    src = sys.argv[4] if len(sys.argv) > 4 else DEFAULT_SRC

    raw = open(src, "rb").read()
    raw = bytes(b for b in raw if b < 128)  # ASCII-only stream
    need = steps + 1 + held_bytes
    if len(raw) < need:
        print(f"WARN: corpus {len(raw)}B < needed {need}B; repeating is NOT allowed in a single-pass design")
        steps = max(1000, len(raw) - 1 - held_bytes)
        print(f"      reducing steps to {steps}")
    train = raw[:steps + 1]
    held = raw[steps + 1:steps + 1 + held_bytes]
    print(f"corpus={src} usable={len(raw)}B train={len(train)}B held={len(held)}B steps={steps}")
    print(f"PRE-REGISTERED: V: ng >= frozen+0.03 | G: growth >= ng-0.02 | G+: growth > ng+0.02")

    in_ch = tuple([f"in.bit.{i}" for i in range(8)] + ["in.present"])
    out_ch = tuple([f"out.bit.{i}" for i in range(8)] + ["out.present"])

    for seed in seeds:
        t0 = time.time()
        arms = {}
        for name, factory in [
            ("frozen   ", lambda: FrozenLearner(in_ch, out_ch)),
            ("no_growth", lambda: SeedLearner(in_ch, out_ch)),
            ("growth   ", lambda: GrowthLearner(in_ch, out_ch)),
        ]:
            print(f"--- seed {seed} arm {name.strip()} ---", flush=True)
            arms[name] = run_arm(name, factory, seed, train, held, steps)
        dt = time.time() - t0

        fz, ng, gr = arms["frozen   "], arms["no_growth"], arms["growth   "]
        ng_end = ng[-1][1]
        fz_end = fz[-1][1]
        gr_end = gr[-1][1]

        print(f"\n=== seed {seed} [{dt:.0f}s] ===")
        for name in ("frozen   ", "no_growth", "growth   "):
            curve = arms[name]
            bit_curve = [c[1] for c in curve]
            byte_curve = [c[2] for c in curve]
            nodes_end = curve[-1][3]
            print(f"  {name} bit_acc={bit_curve}")
            print(f"  {name} byte_full={byte_curve} nodes={nodes_end}")

        verdict_v = "PASS" if ng_end >= fz_end + 0.03 else "FAIL"
        verdict_g = "PASS" if gr_end >= ng_end - 0.02 else "FAIL"
        verdict_gplus = "YES" if gr_end > ng_end + 0.02 else "no"
        print(f"  V viability : ng {ng_end:.4f} vs frozen {fz_end:.4f} -> {verdict_v}")
        print(f"  G non-harm  : growth {gr_end:.4f} vs ng {ng_end:.4f} -> {verdict_g}")
        print(f"  G+ benefit  : {verdict_gplus}")


if __name__ == "__main__":
    main()
