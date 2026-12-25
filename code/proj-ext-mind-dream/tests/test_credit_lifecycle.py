"""Package A increment 2: complete object roots, credit-namespace disk GC,
pre-action reservation and separate total-bytes / rebuild-H quotas (protocol §4).

These are the falsifiable cheap gates for the resource-lifecycle increment.
They prove that mark&sweep keeps every rooted anchor (live, baseline, OPEN
context, pending transaction, retained snapshot/journal) in RAM and on disk
while reclaiming true orphans, that disk GC never touches audit artifacts or
the journal chain, that an insufficient reservation stops action admission
before allocation without erasing debt, and that the bytes and rebuild-H
limits are independent controls. Restricted measurement of the storage shell,
not a subject run.
"""

import pytest

from mind_seed.checkpoint import CheckpointStore
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.credit import (CreditLimits, CreditStore, DEFAULT_CREDIT_STORE,
                             collect_credit_cids, layout_bytes, stage_bytes)
from mind_seed.gate import BirthSpec, GateError, GoalSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import thaw_json


@pytest.fixture(autouse=True)
def _reset_global_store():
    """The process-wide store is shared; quotas must not leak between tests."""
    yield
    DEFAULT_CREDIT_STORE.limits = CreditLimits()
    for transaction_id in list(DEFAULT_CREDIT_STORE.reservations.entries()):
        DEFAULT_CREDIT_STORE.release(transaction_id)


def _anchor(store, value, clock):
    """One distinct immutable anchor: a 2-node, 1-edge, 1-input layout."""
    families = {"edge": [[value, 0.0]],
                "bias": [[0.0] * 2 for _ in range(2)],
                "input": {"c": [[0.0] * 2 for _ in range(2)]},
                "gate": {}}
    return store.publish(families, n=2, edge_count=1, input_channels=("c",),
                         gate_channels=(), terminal_clock=clock,
                         edge_uids=[0], node_uids=[0, 1])


def _runtime(tmp_path, limits=None, **options):
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=1000), checkpoint_dir=tmp_path,
        budget=1000, credit_limits=limits, **options)
    return runtime


def _credit_files(tmp_path):
    return {path.name[len("credit_"):-len(".bin")]
            for path in (tmp_path / "artifacts").glob("credit_*.bin")}


def test_complete_roots_survive_mark_and_sweep(tmp_path):
    store = CreditStore()
    checkpoints = CheckpointStore(tmp_path)
    store.register_durable(checkpoints)
    live = _anchor(store, 0.1, 1)
    baseline = _anchor(store, 0.2, 1)
    open_context = _anchor(store, 0.3, 1)
    pending = _anchor(store, 0.4, 2)
    durable_only = _anchor(store, 0.5, 1)
    orphan = _anchor(store, 0.6, 1)
    for ref in (live, baseline, open_context, pending, durable_only, orphan):
        store.persist(ref)
    # The durable-only root lives in a retained journal record, not in the
    # live state; the orphan is referenced nowhere.
    checkpoints.commit({"sequence": 1, "credit_ref": thaw_json(durable_only)},
                       {"sequence": 0}, 1, interval=100)
    durable_descriptor = thaw_json(durable_only)
    orphan_descriptor = thaw_json(orphan)
    orphan_cid = orphan.cid
    # Drop every live reference (including the persist loop variable): only
    # then is the orphan truly unreachable and the durable-only ref RAM-free.
    del durable_only, orphan, ref
    state = {
        "core": {"credit_ref": live},
        "growth_trial": {"baseline": {"credit_ref": baseline}, "contexts": {}},
        "records": {"cmd1": {"context": {"credit_ref": open_context},
                             "evaluation": None}},
        "pending_effect": {"staged": {"credit_ref": pending},
                           "context": {"credit_ref": pending}},
    }
    roots = collect_credit_cids(state)
    assert roots == {live.cid, baseline.cid, open_context.cid, pending.cid}
    receipt = store.mark_and_sweep(roots)
    # Every rooted anchor survives in RAM (live refs) or reloads from disk.
    for ref in (live, baseline, open_context, pending):
        assert ref.cid in store._anchors
        assert (tmp_path / "artifacts" / ("credit_%s.bin" % ref.cid)).exists()
    # The journal-rooted anchor stays reachable: its file is kept and it
    # resolves cold even though the live state never names it.
    assert durable_descriptor["cid"] in store.durable_root_cids()
    assert (tmp_path / "artifacts" / ("credit_%s.bin" % durable_descriptor["cid"])).exists()
    assert store.resolve(durable_descriptor)["cid"] == durable_descriptor["cid"]
    # The true orphan is reclaimed from RAM and disk.
    assert receipt["deleted_artifacts"] == ["credit_%s.bin" % orphan_cid]
    assert orphan_cid not in store._anchors
    assert not (tmp_path / "artifacts" / ("credit_%s.bin" % orphan_cid)).exists()
    with pytest.raises(ValueError):
        store.resolve(orphan_descriptor)
    # The journal chain itself is untouched.
    assert list((tmp_path / "journal").glob("transaction_*.json"))


def test_disk_gc_only_removes_credit_namespace_orphans(tmp_path):
    store = CreditStore()
    checkpoints = CheckpointStore(tmp_path)
    store.register_durable(checkpoints)
    rooted = _anchor(store, 0.7, 1)
    orphan = _anchor(store, 0.8, 1)
    store.persist(rooted)
    store.persist(orphan)
    orphan_cid = orphan.cid
    del orphan
    checkpoints.commit({"sequence": 1, "credit_ref": thaw_json(rooted)},
                       {"sequence": 0}, 1, interval=100)
    audit = checkpoints.write_artifact("audit_handoff.json", b'{"proof":1}')
    # A stray file in the credit glob but outside the strict cid namespace.
    stray = tmp_path / "artifacts" / "credit_notacid.bin"
    stray.write_bytes(b"junk")
    receipt = store.mark_and_sweep({rooted.cid})
    assert receipt["deleted_artifacts"] == ["credit_%s.bin" % orphan_cid]
    assert (tmp_path / "artifacts" / audit["name"]).exists()
    assert stray.exists()
    assert (tmp_path / "artifacts" / ("credit_%s.bin" % rooted.cid)).exists()
    assert list((tmp_path / "journal").glob("transaction_*.json"))
    assert checkpoints.latest() is not None
    # The safe delete entry refuses every name outside the credit namespace.
    for name in (audit["name"], "credit_notacid.bin", "credit_" + "g" * 64 + ".bin",
                 "../journal/transaction_0000000000000001.json",
                 "checkpoint_000000000001.json",
                 "credit_%s.bin.extra" % rooted.cid):
        with pytest.raises(ValueError):
            checkpoints.delete_credit_artifact(name)
    assert checkpoints.list_credit_artifacts() == ["credit_%s.bin" % rooted.cid]


def test_snapshot_left_by_failed_prune_stays_marked(tmp_path):
    store = CreditStore()
    checkpoints = CheckpointStore(tmp_path)
    store.register_durable(checkpoints)
    old = _anchor(store, 0.9, 1)
    new = _anchor(store, 1.1, 2)
    store.persist(old)
    store.persist(new)
    state_old = {"sequence": 1, "credit_ref": thaw_json(old)}
    state_new = {"sequence": 2, "credit_ref": thaw_json(new)}
    checkpoints.save(state_old, 1)
    checkpoints.save(state_new, 2)
    old_descriptor = thaw_json(old)
    del old
    # Simulate a snapshot whose prune deletion failed: the old file is still
    # on disk after the newer head was written (§4 requires it stays marked).
    checkpoints._write_snapshot(state_old, 1, 0)
    receipt = store.mark_and_sweep(collect_credit_cids(state_new))
    assert receipt["deleted_artifacts"] == []
    assert (tmp_path / "artifacts" / ("credit_%s.bin" % old_descriptor["cid"])).exists()
    assert store.resolve(old_descriptor)["cid"] == old_descriptor["cid"]
    assert old_descriptor["cid"] in store.durable_root_cids()


def test_pre_action_reservation_stops_admission_without_erasing_debt(tmp_path):
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    e_bytes = layout_bytes(n=core.node_count, edge_count=len(core.edges),
                           input_channels=tuple(core.input_weights),
                           gate_channels=tuple(core.gate_weights))
    # One state step projects dual + external + work_buffer from an empty store;
    # that same projection is added to whatever the store already holds. The limit
    # is derived from the accounting functions, not a literal multiple of e_bytes,
    # so a codec or stage-cost change cannot silently make this gate vacuous.
    one_tick_projection = 2 * e_bytes + stage_bytes(e_bytes)
    runtime = _runtime(tmp_path, limits=CreditLimits())
    runtime.set_goals({"obs.signal": 0.0})
    record = runtime.tick()
    assert runtime.pending_effect is None
    assert DEFAULT_CREDIT_STORE.reservations.entries() == {}
    # The quota is scoped to this subject's own roots, so the held footprint must
    # be read through the same accounting the reservation uses; other subjects'
    # anchors in the process-wide store are not charged here.
    held = runtime._credit_object_bytes()
    budget, sequence = runtime.remaining_budget, runtime.sequence
    DEFAULT_CREDIT_STORE.limits = CreditLimits(
        max_object_bytes=held + one_tick_projection - 1)
    with pytest.raises(GateError, match="bytes"):
        runtime.tick()
    # Admission stopped before any organ call or allocation; debt is intact.
    # (The organ retires settled receipts, so its execute counter is step_index.)
    assert runtime.organ.step_index == 1
    assert runtime.pending_effect is None
    assert runtime.remaining_budget == budget
    assert runtime.sequence == sequence
    assert list(runtime.records) == [record["command_id"]]
    assert runtime.records[record["command_id"]]["evaluation"] is None
    # Raising the quota resumes admission: the stop was the reserve, not damage.
    DEFAULT_CREDIT_STORE.limits = CreditLimits()
    runtime.tick()
    assert runtime.organ.step_index == 2


def test_rebuild_h_limit_is_independent_of_total_bytes(tmp_path):
    runtime = _runtime(tmp_path, limits=CreditLimits(max_rebuild_h=2))
    runtime.set_goals({"obs.signal": 0.0})
    for _ in range(3):
        runtime.tick()
    open_records = [r for r in runtime.records.values() if r["evaluation"] is None]
    assert len(open_records) == 3
    budget, sequence = runtime.remaining_budget, runtime.sequence
    # The oldest OPEN context is now 3 clocks back: H=3 > 2 stops admission
    # even though the bytes quota is unbounded.
    with pytest.raises(GateError, match="rebuild"):
        runtime.tick()
    assert len(runtime.records) == 3
    assert all(r["evaluation"] is None for r in runtime.records.values())
    assert runtime.remaining_budget == budget
    assert runtime.sequence == sequence
    assert runtime.organ.step_index == 3
    DEFAULT_CREDIT_STORE.limits = CreditLimits()
    runtime.tick()
    assert runtime.organ.step_index == 4


def test_gc_and_cold_restore_across_compaction(tmp_path):
    runtime = _runtime(tmp_path, checkpoint_every=2)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    published = set()
    for index in range(6):
        record = runtime.tick()
        published.add(runtime.core.credit_ref["cid"])
        runtime.feedback("t.%d" % index, record["command_id"], 1.0,
                         authority="owner", search=False)
    assert len(published) == 6
    on_disk = _credit_files(tmp_path)
    roots = collect_credit_cids(runtime._state_view()) | DEFAULT_CREDIT_STORE.durable_root_cids()
    # Settled contexts were compacted and compaction retired old journals, so
    # true orphans were reclaimed; every remaining file is rooted.
    assert on_disk < published
    assert on_disk <= roots
    # A cold runtime restores the same subject through the retained chain.
    core2 = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ2 = ToySignalOrgan()
    restored = SeedRuntime(core2, organ2, birth=BirthSpec.local(
        organ2.describe(), core2.config, budget=1000), checkpoint_dir=tmp_path, budget=1000)
    assert restored.restore_latest() is True
    assert restored.core.credit_ref["cid"] == runtime.core.credit_ref["cid"]
    assert restored.core.state_digest() == runtime.core.state_digest()
    assert len(restored.records) == 6
    # Every anchor the restored state references is durable in the credit namespace.
    for cid in collect_credit_cids(restored._state_view()):
        assert cid in _credit_files(tmp_path)
    for record in restored.records.values():
        assert record["evaluation"] is not None


def test_growth_trial_reservation_lifecycle(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    def offer(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, 1]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")

    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    assert "growth_trial" in DEFAULT_CREDIT_STORE.reservations.entries()
    record = runtime.tick()
    # The per-action reservation is released; the owned trial one persists.
    assert not any(key.startswith("action:")
                   for key in DEFAULT_CREDIT_STORE.reservations.entries())
    receipt = runtime.feedback("trial.score", record["command_id"], -1,
                               authority="owner", search=False)
    assert receipt["rewrite"]["status"] in ("TRIAL_RETAINED", "TRIAL_REVERTED")
    assert runtime.growth_trial is None
    assert "growth_trial" not in DEFAULT_CREDIT_STORE.reservations.entries()


def test_idle_action_reservation_includes_persistent_baseline(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    def offer(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, 1]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    runtime.develop(trial_feedbacks=1)
    record = runtime.tick()
    runtime.feedback("finish", record["command_id"], -1, authority="owner", search=False)
    assert runtime.growth_trial is None and runtime.cohort_baseline is not None
    e_bytes = runtime._credit_anchor_bytes()
    assert runtime._view_anchor_bytes(runtime.cohort_baseline) == e_bytes
    current = runtime._credit_object_bytes()
    live_only = 2 * e_bytes + stage_bytes(e_bytes)
    dual = 4 * e_bytes + stage_bytes(2 * e_bytes)
    assert live_only < dual
    DEFAULT_CREDIT_STORE.limits = CreditLimits(
        max_object_bytes=current + live_only + (dual - live_only) // 2)
    sequence, step = runtime.sequence, runtime.organ.step_index
    with pytest.raises(GateError, match="bytes"):
        runtime.tick()
    assert (runtime.sequence, runtime.organ.step_index, runtime.pending_effect) == (
        sequence, step, None)
    DEFAULT_CREDIT_STORE.limits = CreditLimits()
    runtime.tick()
    assert runtime.organ.step_index == step + 1