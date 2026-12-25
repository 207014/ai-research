"""BUILD_H H3-b / SPEC §26.1: the runtime hot/cold settled ledger end-to-end.

A small event_capacity forces the settled tail to flush into cold segments with
a HAMT index, so these gates exercise the real wiring (hand-off, flush, cold
LifeMap lookup, exactly-once dedup after flush, and restore) rather than the
isolated ledger primitives.
"""

import copy
import json

import pytest

import mind_seed.core as core_module
import mind_seed.runtime as runtime_module
from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.checkpoint import CheckpointStore
from mind_seed.history import DEFAULT_HISTORY_STORE, HistoryStore, HistoryValidationError, segment_name
from mind_seed.ledger import Hamt, full_evaluations, full_records
from mind_seed.schema import canonical_bytes, sha256_bytes


def born(path, capacity=2, *, goal=True):
    config = CoreConfig(initial_nodes=2, initial_edges=1, exploration=0,
                        event_capacity=capacity)
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(SeedCore(config), organ, budget=1000, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), config, budget=1000))
    if goal:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def live(runtime, rounds, start=0):
    ids = []
    for index in range(start, start + rounds):
        record = runtime.tick()
        runtime.feedback(f"e{index}", command_id=record["command_id"], value=0.5,
                         authority="owner")
        ids.append(record["command_id"])
    return ids


def test_settled_records_flush_to_cold_and_stay_readable(tmp_path):
    runtime = born(tmp_path)
    ids = live(runtime, 6)
    # The tail is bounded by event_capacity=2, so most settled items are cold.
    assert runtime._settled["head"] is not None
    assert len(runtime._settled["tail"]) <= 2
    assert runtime._records == {} and runtime._evaluations == {}
    for index, cid in enumerate(ids):
        assert runtime.records[cid]["evaluation"] == f"e{index}"
        assert runtime.evaluations[f"e{index}"]["value"] == 0.5
    assert set(runtime.records) == set(ids)
    assert set(runtime.evaluations) == {f"e{i}" for i in range(6)}
    view = runtime._state_view()
    assert len(full_records(view)) == 6 and len(full_evaluations(view)) == 6
    assert runtime.feedback("e0", command_id=ids[0], value=0.5,
                            authority="owner")["status"] == "ALREADY_SETTLED"


def test_already_settled_evaluation_is_identical_before_and_after_flush(tmp_path):
    runtime = born(tmp_path)
    first = runtime.tick()["command_id"]
    runtime.feedback("e0", command_id=first, value=0.5, authority="owner")
    # e0 is still in the hot tail here.
    assert runtime._settled["head"] is None
    before = runtime.feedback("e0", command_id=first, value=0.5, authority="owner")
    assert before["status"] == "ALREADY_SETTLED"
    evaluation_before = dict(runtime.evaluations["e0"])
    live(runtime, 5, start=1)  # force e0 out of the tail into a cold segment
    assert runtime._settled["head"] is not None
    after = runtime.feedback("e0", command_id=first, value=0.5, authority="owner")
    assert after["status"] == "ALREADY_SETTLED"
    # The settled evaluation content is storage-invariant; the receipt's rewrite
    # field reflects the current rewrite disposition, which advances as life runs.
    assert dict(runtime.evaluations["e0"]) == evaluation_before


def test_cold_settled_ledger_survives_restore_and_dedup(tmp_path):
    runtime = born(tmp_path / "live")
    ids = live(runtime, 6)
    runtime.save_checkpoint()
    before = runtime.state_digest()
    restored = born(tmp_path / "live", goal=False)
    assert restored.restore_latest()
    assert restored.state_digest() == before
    for index, cid in enumerate(ids):
        assert restored.records[cid]["evaluation"] == f"e{index}"
    assert restored.feedback("e0", command_id=ids[0], value=0.5,
                             authority="owner")["status"] == "ALREADY_SETTLED"
    # A conflicting evaluation identity is still rejected from cold storage.
    import pytest
    from mind_seed.gate import GateError
    with pytest.raises(GateError, match="conflict"):
        restored.feedback("e0", command_id=ids[0], value=-0.5, authority="owner")


def test_audit_history_validates_the_cold_ledger(tmp_path):
    runtime = born(tmp_path)
    live(runtime, 6)
    report = runtime.audit_history()
    assert report["settled_segments"] >= 1
    assert report["settled_keys"] >= 6
    assert report["tail_items"] <= 2


def test_safe_pause_persists_without_future_authorization(tmp_path, monkeypatch):
    # §26.2: a cold-read failure must safely pause AND persist the pause even
    # when no future is authorized (no causal pending to ride along).
    runtime = born(tmp_path)
    ids = live(runtime, 2)
    runtime.save_checkpoint()
    assert runtime.future is None

    def fail():
        raise HistoryValidationError("history segment failed validation")
    monkeypatch.setattr(runtime, "_resume_rewrite", fail)
    with pytest.raises(HistoryValidationError):
        runtime.feedback("e0", command_id=ids[0], value=0.5, authority="owner")
    paused = "history segment failed validation; restore from a trusted checkpoint"
    assert runtime.halted == paused
    restored = born(tmp_path, goal=False)
    assert restored.restore_latest()
    assert restored.halted == paused


def test_tampered_cold_segment_restores_then_pauses_on_first_use(tmp_path, monkeypatch):
    # H3-3b (§26.2): a sha-consistent but semantically illegal NON-head cold
    # segment restores successfully (head + counters valid), and is rejected on
    # first use with a persisted safe pause; the Core is untouched and no
    # evaluation is created. No future is authorized.
    runtime = born(tmp_path)
    ids = live(runtime, 6)
    runtime.save_checkpoint()
    core_digest = runtime.core.state_digest()
    store = runtime_module.DEFAULT_HISTORY_STORE
    head = runtime._settled["head"]
    segment = store.resolve(head)
    while segment["prev"] is not None:
        segment = store.resolve(segment["prev"])
    orig_cid = segment.digest()
    assert orig_cid != head  # a non-head segment
    # Break the record↔evaluation mutual reference; the chain header (prev/seq/
    # count_before/bytes_before) is unchanged, so check_link still passes.
    bad = json.loads(canonical_bytes(segment))
    item0 = bad["items"][0]
    first_cmd = next(iter(item0["records"]))
    item0["records"][first_cmd]["evaluation"] = "forged"
    bad_bytes = canonical_bytes(bad)
    bad_cid = sha256_bytes(bad_bytes)
    runtime.checkpoints.write_artifact(segment_name(bad_cid), bad_bytes)
    pairs = [("c:" + first_cmd, (bad_cid, 0)), ("e:" + item0["evaluation_id"], (bad_cid, 0))]
    lesson = item0["evaluation"].get("lesson_id")
    if lesson is not None:
        pairs.append(("l:" + lesson, (bad_cid, 0)))
    new_index = Hamt(store).put_many(runtime._settled["index"], pairs)
    state, _ = runtime.checkpoints.latest()
    state = copy.deepcopy(state)
    state["settled"]["index"] = new_index
    # No pending replay episodes, so restore does not read the tampered segment.
    state["rewrite_episodes"] = []
    state["rewrite_due"] = None
    runtime.checkpoints.save(state, state["sequence"])
    # Fresh process: only the durable root is resident.
    fresh = HistoryStore()
    fresh.register_durable(runtime.checkpoints)
    monkeypatch.setattr(core_module, "DEFAULT_HISTORY_STORE", fresh)
    monkeypatch.setattr(runtime_module, "DEFAULT_HISTORY_STORE", fresh)
    restored = born(tmp_path, goal=False)
    assert restored.future is None
    assert restored.restore_latest()  # head valid → restore succeeds
    assert restored.core.state_digest() == core_digest
    # H3-3c: the explicit full audit finds the illegal segment.
    with pytest.raises(HistoryValidationError):
        restored.audit_history()
    with pytest.raises(HistoryValidationError):
        restored.feedback("e0", command_id=ids[0], value=0.5, authority="owner")
    assert restored.halted == "history segment failed validation; restore from a trusted checkpoint"
    assert restored.core.state_digest() == core_digest  # Core unchanged
    assert restored._evaluations == {}  # no new evaluation created


def test_save_checkpoint_reclaims_orphan_history_segments(tmp_path, monkeypatch):
    from mind_seed.history import EMPTY_SEGMENTS
    from mind_seed.schema import Event
    # Isolate from other subjects' durable roots: a tampered chain registered by
    # another test would make collect fail-closed and skip this sweep.
    fresh = HistoryStore()
    monkeypatch.setattr(core_module, "DEFAULT_HISTORY_STORE", fresh)
    monkeypatch.setattr(runtime_module, "DEFAULT_HISTORY_STORE", fresh)
    runtime = born(tmp_path)
    live(runtime, 4)
    runtime.save_checkpoint()
    live_head = runtime._settled["head"]
    # Plant an orphan event segment unreachable from any live or retained root.
    orphan = fresh.append(
        [Event(999, "t", "obs", {}, "t").state_dict()], EMPTY_SEGMENTS)
    fresh.persist_chain(orphan["head"], runtime.checkpoints)
    orphan_name = segment_name(orphan["head"])
    assert runtime.checkpoints.has_artifact(orphan_name)
    runtime.save_checkpoint()
    assert not runtime.checkpoints.has_artifact(orphan_name)  # orphan swept
    assert runtime.checkpoints.has_artifact(segment_name(live_head))  # live kept
    assert runtime.last_history_gc.get("gc_error") is None


def test_event_space_quota_refuses_pack_without_deleting_experience(tmp_path):
    from mind_seed.credit import CreditLimits
    from mind_seed.gate import GateError
    from mind_seed.schema import Event
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, event_capacity=2))
    core.integrate_event(Event(0, "t", "obs", {}, "t"))
    core.integrate_event(Event(1, "t", "obs", {}, "t"))
    root = CheckpointStore(tmp_path)
    old = DEFAULT_HISTORY_STORE  # noqa: F841 (limits live on the credit store)
    from mind_seed.credit import DEFAULT_CREDIT_STORE
    previous = DEFAULT_CREDIT_STORE.limits
    DEFAULT_CREDIT_STORE.limits = CreditLimits(max_object_bytes=1)
    try:
        with pytest.raises(GateError, match="history storage authorization exhausted"):
            SeedRuntime._event_space(core, 1, root, 100)
    finally:
        DEFAULT_CREDIT_STORE.limits = previous
    assert len(core.events) == 2  # experience neither deleted nor packed
    assert core.event_segments["head"] is None


def test_tampered_event_segment_restores_then_pauses_on_recall(tmp_path, monkeypatch):
    # H3-3b event segments (§26.2): a sha-consistent but illegally-ordered NON-head
    # event segment restores successfully (head valid, evidence window bounded);
    # the first recall that reads it pauses safely; the Core is untouched.
    runtime = born(tmp_path, capacity=4, goal=False)
    runtime.set_goal(GoalSpec("targets", {"obs.signal": 0.0}), authority="owner")
    for _ in range(10):
        runtime.tick()
    code = [["const", 0, 11], ["recall", 1, 0], ["emit", "state", 1], ["halt"]]
    proposal = runtime.core.propose_rewrite([{"op": "program", "node": 0, "code": code}])
    runtime.core = runtime.core.rewrite_candidate(proposal)
    runtime.save_checkpoint()
    store = runtime_module.DEFAULT_HISTORY_STORE
    head = runtime.core.event_segments["head"]
    assert head is not None
    chain, cursor = [], head
    while cursor is not None:
        segment = store.resolve(cursor)
        chain.append(segment)
        cursor = segment["prev"]
    chain.reverse()  # oldest first
    assert len(chain) >= 2
    bad = json.loads(canonical_bytes(chain[0]))
    bad["items"] = list(reversed(bad["items"]))  # illegal order, bytes/header unchanged
    prev_cid, new_head = None, None
    for index, segment in enumerate(chain):
        body = bad if index == 0 else json.loads(canonical_bytes(segment))
        body["prev"] = prev_cid
        raw = canonical_bytes(body)
        prev_cid = sha256_bytes(raw)
        runtime.checkpoints.write_artifact(segment_name(prev_cid), raw)
        new_head = prev_cid
    state, _ = runtime.checkpoints.latest()
    state = copy.deepcopy(state)
    state["core"]["event_segments"]["head"] = new_head
    state["rewrite_episodes"] = []
    state["rewrite_due"] = None
    runtime.checkpoints.save(state, state["sequence"])
    fresh = HistoryStore()
    fresh.register_durable(runtime.checkpoints)
    monkeypatch.setattr(core_module, "DEFAULT_HISTORY_STORE", fresh)
    monkeypatch.setattr(runtime_module, "DEFAULT_HISTORY_STORE", fresh)
    restored = born(tmp_path, goal=False)
    assert restored.restore_latest()  # head valid → restore succeeds
    # Restore integrity: the Core is restored unchanged (tampered segment not read).
    assert restored.core.state_digest() == SeedCore.from_state_dict(state["core"]).state_digest()
    with pytest.raises(HistoryValidationError):
        restored.tick()  # recall reads the tampered oldest segment
    assert restored.halted == "history segment failed validation; restore from a trusted checkpoint"
    # The pause is persisted (§26.2): a fresh restore sees the halted state.
    again = born(tmp_path, goal=False)
    assert again.restore_latest()
    assert again.halted == "history segment failed validation; restore from a trusted checkpoint"