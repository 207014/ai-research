"""Package A storage foundation: immutable chunked credit, shared refs, no full-E copy chain.

These are the falsifiable cheap gates for the first storage increment. They prove
logical semantic equivalence (E values bit-identical to the documented full-RTRL
recurrence), that clone/capture/state_view no longer copy or serialize the whole
E, that bad-shape legacy traces are rejected rather than zero-filled, and that a
zero error still advances E. Restricted measurement, not a subject run.
"""

import copy
import math

import pytest

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.credit import (CreditRef, CreditStore, OwnedCreditStage,
                             DEFAULT_CREDIT_STORE, NUMERIC_KERNEL)
from mind_seed.schema import canonical_bytes, freeze_json, thaw_json


def _small_core(**config):
    options = {"seed": 5, "initial_nodes": 6, "initial_edges": 7, "exploration": 0.0}
    options.update(config)
    return SeedCore(CoreConfig(**options),
                    prediction_channels=("obs.a", "obs.b"), action_channels=("act.m",))


def _reference_advance(core, ref_e, observations):
    """Independent plain-Python oracle for the documented error-free RTRL recursion.

    This mirrors the published law (ULTIMATE_MERGED_PROTOCOL §4/§5 and the
    _advance_edge_eligibility contract) with the exact same operation order; it is
    a test oracle, not a second production implementation.
    """
    n = core.node_count
    kappa = core.config.state_decay
    previous = core.previous_state
    gate = ([sum(values[k] * observations.get(ch, 0.0)
                 for ch, values in core.gate_weights.items())
             for k in range(n)] if core.config.gated_transition else [0.0] * n)
    states = [node.state for node in core.nodes]
    phi = [(1.0 - states[k] ** 2) if core.default_nodes[k] else 0.0 for k in range(n)]
    wmat = [[0.0] * n for _ in range(n)]
    for edge in core.edges:
        wmat[edge.target][edge.source] = edge.weight
    incoming = [[(j, w) for j, w in enumerate(wk) if w != 0.0] for wk in wmat]

    def propagate(row, direct_index, direct_value):
        new_row = [0.0] * n
        for k in range(n):
            m = (kappa + gate[k]) * row[k]
            for j, w in incoming[k]:
                m += w * row[j]
            direct = direct_value if k == direct_index else 0.0
            new_row[k] = phi[k] * (direct + m)
        return new_row

    old = ref_e
    new = {
        "edge": [propagate(row, edge.target, previous[edge.source])
                 for edge, row in zip(core.edges, old["edge"])],
        "bias": [propagate(row, i, 1.0) for i, row in enumerate(old["bias"])],
        "input": {ch: [propagate(row, i, observations.get(ch, 0.0))
                       for i, row in enumerate(rows)]
                  for ch, rows in old["input"].items()},
        "gate": {ch: [propagate(row, i, observations.get(ch, 0.0) * previous[i])
                      for i, row in enumerate(rows)]
                 for ch, rows in old["gate"].items()},
    }
    return new


def _zero_families(core):
    n = core.node_count
    return {"edge": [[0.0] * n for _ in core.edges],
            "bias": [[0.0] * n for _ in range(n)],
            "input": {ch: [[0.0] * n for _ in range(n)] for ch in core.input_weights},
            "gate": {ch: [[0.0] * n for _ in range(n)] for ch in core.gate_weights}}


def _decoded(ref):
    return {"edge": [list(r) for r in ref.rows("edge")],
            "bias": [list(r) for r in ref.rows("bias")],
            "input": {ch: [list(r) for r in ref.rows("input", ch)]
                      for ch in ref["input_channels"]},
            "gate": {ch: [list(r) for r in ref.rows("gate", ch)]
                     for ch in ref["gate_channels"]}}


def _assert_families_equal(a, b):
    assert set(a) == set(b) == {"edge", "bias", "input", "gate"}
    for family in ("edge", "bias"):
        assert len(a[family]) == len(b[family])
        for ra, rb in zip(a[family], b[family]):
            assert list(ra) == list(rb), (family, ra, rb)
    for family in ("input", "gate"):
        assert set(a[family]) == set(b[family])
        for ch in a[family]:
            for ra, rb in zip(a[family][ch], b[family][ch]):
                assert list(ra) == list(rb), (family, ch, ra, rb)


def test_credit_values_match_reference_recursion_bit_for_bit():
    core = _small_core()
    reference = _zero_families(core)
    stream = [({"obs.a": 0.4, "obs.b": -0.3}, {"act.m": 0.6}),
              ({"obs.a": -0.7, "obs.b": 0.2}, {"act.m": -0.4}),
              ({"obs.a": 0.0, "obs.b": 0.9}, {"act.m": 0.1}),
              ({"obs.a": 0.5, "obs.b": 0.5}, {"act.m": -0.9}),
              ({"obs.a": -0.2, "obs.b": -0.8}, {"act.m": 0.3})]
    for observations, actions in stream:
        core.tick(observations, forced_actions=actions)
        reference = _reference_advance(core, reference, observations)
        assert core.credit_ref is not None
        _assert_families_equal(_decoded(core.credit_ref), reference)
        # Learning with a real target must not perturb the stored E values.
        core.learn(observations, update=False)
        _assert_families_equal(_decoded(core.credit_ref), reference)


def test_state_dict_round_trip_preserves_credit_and_digest():
    core = _small_core()
    for observations in ({"obs.a": 0.3, "obs.b": 0.1}, {"obs.a": -0.5, "obs.b": 0.7}):
        core.tick(observations, forced_actions={"act.m": 0.2})
        core.learn(observations, update=False)
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.state_digest() == core.state_digest()
    _assert_families_equal(_decoded(restored.credit_ref), _decoded(core.credit_ref))
    assert restored.capture_context() == core.capture_context()


def test_clone_shares_immutable_credit_ref():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    core.learn({"obs.a": 0.4, "obs.b": 0.2}, update=False)
    clone = core.clone()
    assert clone.credit_ref is core.credit_ref
    assert copy.deepcopy(core.credit_ref) is core.credit_ref
    # Advancing the clone must not mutate the shared anchor the parent holds.
    parent_cid = core.credit_ref["cid"]
    clone.tick({"obs.a": -0.4, "obs.b": 0.9}, forced_actions={"act.m": -0.5})
    assert core.credit_ref["cid"] == parent_cid
    assert clone.credit_ref is not core.credit_ref


def test_capture_context_binds_ref_without_copying_e():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    context = core.capture_context()
    assert context["credit_ref"] is core.credit_ref
    for legacy in ("edge_eligibility", "input_eligibility",
                   "gate_eligibility", "bias_eligibility"):
        assert legacy not in context
    # The context survives a deepcopy sharing the same immutable anchor.
    assert copy.deepcopy(context)["credit_ref"] is core.credit_ref


def test_state_view_serializes_ref_not_whole_e():
    core = _small_core(initial_nodes=16, initial_edges=32)
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    view = core._state_view()
    for legacy in ("edge_eligibility", "input_eligibility",
                   "gate_eligibility", "bias_eligibility"):
        assert legacy not in view
    assert "credit_ref" in view
    # The whole frozen view is smaller than the raw binary E alone: E is not in it.
    assert view.byte_length < core.credit_ref.anchor.byte_length
    # The serialized ref is a small descriptor (layout + UID row order + codec/band
    # metadata), not the trace values. It is O(rows) integers, so it stays a small
    # fraction of the O(rows*n) E payload; a whole-E dump would be ~byte_length.
    assert len(canonical_bytes(view["credit_ref"])) < core.credit_ref.anchor.byte_length // 4


def test_zero_error_feedback_still_advances_e():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    context = core.capture_context()
    core.learn({"obs.a": 0.4, "obs.b": 0.2}, update=False)
    predictions = core._predict({"act.m": 0.5}, context)
    before_e = core.credit_ref["cid"]
    weights_before = [e.weight for e in core.edges]
    # delta == 0 on every channel: no weight may move.
    core.learn_result(context, {"obs.a": predictions["obs.a"], "obs.b": predictions["obs.b"]})
    assert [e.weight for e in core.edges] == weights_before
    # The next state step still advances E error-free.
    core.tick({"obs.a": -0.1, "obs.b": 0.3}, forced_actions={"act.m": 0.0})
    assert core.credit_ref["cid"] != before_e


def test_bad_shape_legacy_trace_is_rejected_not_zero_filled():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    data = core.state_dict()
    # Convert to the legacy raw-array representation, then corrupt the shape.
    families = _decoded(core.credit_ref)
    data.pop("credit_ref")
    data["edge_eligibility"] = families["edge"]
    data["bias_eligibility"] = families["bias"]
    data["input_eligibility"] = families["input"]
    data["gate_eligibility"] = families["gate"]
    data["edge_eligibility_version"] = 1
    data["input_eligibility_version"] = 1
    data["gate_eligibility_version"] = 1
    data["bias_eligibility_version"] = 1
    # Valid legacy round-trip still works.
    SeedCore.from_state_dict(data)
    # A populated but wrong shape must be rejected a priori, never zero-filled.
    bad = copy.deepcopy(data)
    bad["edge_eligibility"] = bad["edge_eligibility"][:-1]
    with pytest.raises(ValueError):
        SeedCore.from_state_dict(bad)
    bad_bias = copy.deepcopy(data)
    bad_bias["bias_eligibility"][0] = bad_bias["bias_eligibility"][0][:-1]
    with pytest.raises(ValueError):
        SeedCore.from_state_dict(bad_bias)


def test_owned_stage_publishes_immutable_ref():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    families = _decoded(core.credit_ref)
    stage = OwnedCreditStage(families)
    assert stage.dirty == {"edge", "bias", "input", "gate"}
    uids = {"edge_uids": [edge.uid for edge in core.edges],
            "node_uids": [node.uid for node in core.nodes]}
    ref = stage.commit(terminal_clock=99, **uids)
    assert isinstance(ref, CreditRef)
    assert ref["terminal_clock"] == 99
    assert ref["kernel"] == NUMERIC_KERNEL
    _assert_families_equal(_decoded(ref), families)
    # The published anchor is immutable and content-addressed.
    again = OwnedCreditStage(_decoded(ref)).commit(terminal_clock=99, **uids)
    assert again["cid"] == ref["cid"]


def test_durable_anchor_published_before_commit_and_reloads_cold(tmp_path):
    from mind_seed.checkpoint import CheckpointStore
    from mind_seed.gate import BirthSpec
    from mind_seed.organ import ToySignalOrgan
    from mind_seed.runtime import SeedRuntime
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=1000), checkpoint_dir=tmp_path, budget=1000)
    runtime.set_goals({"obs.signal": 0.0})
    runtime.tick()
    runtime.tick()
    cid = runtime.core.credit_ref["cid"]
    # The referenced anchor is durable in the checkpoint root after the commit.
    artifacts = list((tmp_path / "artifacts").glob("credit_*.bin"))
    assert any(cid in path.name for path in artifacts)
    # A cold store holding only the durable root resolves the very same anchor.
    cold = CreditStore()
    cold.register_durable(CheckpointStore(tmp_path))
    ref = cold.resolve(thaw_json(runtime.core.credit_ref))
    assert ref["cid"] == cid
    _assert_families_equal(_decoded(ref), _decoded(runtime.core.credit_ref))


def test_store_resolve_rejects_unknown_kernel_and_missing_anchor():
    core = _small_core()
    core.tick({"obs.a": 0.4, "obs.b": 0.2}, forced_actions={"act.m": 0.5})
    descriptor = thaw_json(core.credit_ref)
    resolved = DEFAULT_CREDIT_STORE.resolve(descriptor)
    assert resolved["cid"] == core.credit_ref["cid"]
    bad_kernel = {**descriptor, "kernel": "not-a-kernel"}
    with pytest.raises(ValueError):
        DEFAULT_CREDIT_STORE.resolve(bad_kernel)
    # A fresh store with no durable root cannot resolve an anchor it never held.
    empty = CreditStore()
    with pytest.raises(ValueError):
        empty.resolve(descriptor)
    missing = {**descriptor, "cid": "0" * 64}
    with pytest.raises(ValueError):
        DEFAULT_CREDIT_STORE.resolve(missing)