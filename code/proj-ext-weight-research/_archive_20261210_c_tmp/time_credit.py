"""Operation-level micro-measurement of the credit copy chain (NOT a full Runtime claim).

Same fixture as the design evidence: N64, C19, M128. Measures clone, capture_context
and _state_view medians so the old whole-E freeze/deepcopy wall can be compared with
the CreditStore representation. Run with PYTHONPATH at either source tree.
"""
import json
import statistics
import time

from mind_seed.core import CoreConfig, SeedCore


def build():
    core = SeedCore(CoreConfig(seed=1, initial_nodes=64, initial_edges=128, exploration=0.0),
                    prediction_channels=tuple("obs.%d" % i for i in range(19)),
                    action_channels=("act.m",))
    obs = {"obs.%d" % i: ((i % 7) - 3) / 4.0 for i in range(19)}
    core._activate(obs)
    return core, obs


def median(fn, repeats=5):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def main():
    core, obs = build()
    result = {
        "activate_ms": median(lambda: core._activate(obs)),
        "clone_ms": median(lambda: core.clone()),
        "capture_context_ms": median(lambda: core.capture_context()),
        "state_view_ms": median(lambda: core._state_view()),
        "state_view_bytes": core._state_view().byte_length,
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()