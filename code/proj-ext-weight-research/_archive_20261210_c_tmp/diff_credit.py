"""One-shot differential gate: same input stream, old vs new credit storage.

Dumps the four E families and the non-E state_dict key fields in a normalized
form so the f3efea3 implementation and the CreditStore implementation can be
compared bit-for-bit. Run with PYTHONPATH pointing at either source tree.
"""
import json
import sys

from mind_seed.core import CoreConfig, SeedCore


def families(core):
    if hasattr(core, "credit_ref"):
        ref = core.credit_ref
        if ref is None:
            n = core.node_count
            return {"edge": [], "bias": [], "input": {}, "gate": {}}
        return {
            "edge": [list(r) for r in ref.rows("edge")],
            "bias": [list(r) for r in ref.rows("bias")],
            "input": {c: [list(r) for r in ref.rows("input", c)] for c in ref["input_channels"]},
            "gate": {c: [list(r) for r in ref.rows("gate", c)] for c in ref["gate_channels"]},
        }
    return {"edge": core.edge_eligibility, "bias": core.bias_eligibility,
            "input": core.input_eligibility, "gate": core.gate_eligibility}


def main():
    core = SeedCore(CoreConfig(seed=11, initial_nodes=5, initial_edges=6,
                               learning_rate=0.4, exploration=0.0),
                    prediction_channels=("obs.a", "obs.b"), action_channels=("act.m",))
    core.add_result_channel("ev.y")
    stream = [(0.4, -0.3, 0.6, 0.8), (-0.7, 0.2, -0.4, -0.2), (0.0, 0.9, 0.1, 0.5),
              (0.5, 0.5, -0.9, 0.3), (-0.2, -0.8, 0.3, -0.6), (0.9, -0.1, 0.7, 0.1)]
    trace = []
    for a, b, act, target in stream:
        core.tick({"obs.a": a, "obs.b": b}, forced_actions={"act.m": act})
        ctx = core.capture_context()
        core.learn({"obs.a": a, "obs.b": b}, update=False)
        core.learn_result(ctx, {"ev.y": target})
        trace.append(families(core))
    state = core.state_dict()
    for key in ("edge_eligibility", "input_eligibility", "gate_eligibility",
                "bias_eligibility", "edge_eligibility_version", "input_eligibility_version",
                "gate_eligibility_version", "bias_eligibility_version", "credit_ref"):
        state.pop(key, None)
    print(json.dumps({"trace": trace, "state": state,
                      "digest": core.state_digest()}, sort_keys=True))


if __name__ == "__main__":
    main()