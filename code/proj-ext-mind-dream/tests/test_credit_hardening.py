"""Credit-store hardening gates (副 delegated, protocol §4 / build A3/A4.0).

Falsifiable cheap gates for: the RAM lifecycle of unpersisted orphan anchors
(no unbounded growth with tick count), the decode trust boundary (no NaN/Inf,
canonical wide cells), and the canonical decoded-RAM accounting of one W64 chunk.
Each gate states its input and the exact expected number.
"""

import struct
from array import array

import pytest

from mind_seed import wide
from mind_seed.credit import (CODEC_F64, CODEC_W64, NUMERIC_KERNEL,
                             RAM_FIXED_PER_CHUNK, CreditAnchor, CreditStore,
                             DEFAULT_CREDIT_STORE, collect_credit_cids)


@pytest.fixture(autouse=True)
def _isolated_registry():
    """Each gate starts from an empty process-wide RAM registry so a resident
    anchor count is attributable to this gate alone (disk roots are per-test)."""
    DEFAULT_CREDIT_STORE._anchors.clear()
    DEFAULT_CREDIT_STORE._persisted.clear()
    DEFAULT_CREDIT_STORE._live_refs.clear()
    yield


# --- Item 1: unpersisted orphan anchors must not stay resident in RAM. ---

def test_unpersisted_unrooted_anchors_are_retired_without_durable_root():
    """Input: 50 published, never-persisted anchors; only the last CreditRef is
    kept live; roots = {last.cid}. Expected: exactly 1 resident anchor (the live
    one). Before the fix retire_unrooted bailed without a durable root and only
    retired persisted cids, so all 50 stayed resident."""
    store = CreditStore()
    refs = []
    for i in range(50):
        fam = {"edge": [[float(i), 0.0]], "bias": [[0.0, 0.0], [0.0, 0.0]],
               "input": {}, "gate": {}}
        refs.append(store.publish(fam, n=2, edge_count=1, input_channels=(),
                                  gate_channels=(), terminal_clock=i,
                                  edge_uids=[0], node_uids=[0, 1]))
    last = refs[-1]
    del refs, fam                      # drop every live ref except `last`
    assert len(store._anchors) == 50
    receipt = store.mark_and_sweep({last.cid})
    assert receipt["retired_ram"] == 49
    assert len(store._anchors) == 1
    assert last.cid in store._anchors


def test_live_credit_ref_keeps_its_unpersisted_anchor_resident():
    """Input: one published, never-persisted anchor whose CreditRef stays live;
    roots = empty set. Expected: the anchor survives (live weak-ref mark), because
    an in-memory CreditRef still references it."""
    store = CreditStore()
    fam = {"edge": [[0.5, 0.0]], "bias": [[0.0, 0.0], [0.0, 0.0]],
           "input": {}, "gate": {}}
    ref = store.publish(fam, n=2, edge_count=1, input_channels=(),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    store.mark_and_sweep(set())        # no state roots at all
    assert ref.cid in store._anchors   # protected by the live ref, not deleted
    assert ref.anchor.rows("edge")[0][0] == 0.5


def test_runtime_resident_anchors_are_all_rooted_over_many_ticks(tmp_path):
    """Input: 20 real ticks, each settled by feedback, with a checkpoint store.
    Expected: every resident RAM anchor is rooted (state ∪ live refs ∪ durable
    journals) — no orphan accumulates, so the resident count is bounded by the
    root set, not by the tick count."""
    from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=100000), checkpoint_dir=tmp_path, budget=100000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    for i in range(20):
        record = runtime.tick()
        runtime.feedback("t.%d" % i, record["command_id"], 1.0,
                         authority="owner", search=False)
    roots = (collect_credit_cids(runtime._state_view())
             | DEFAULT_CREDIT_STORE.live_ref_cids()
             | DEFAULT_CREDIT_STORE.durable_root_cids())
    resident = set(DEFAULT_CREDIT_STORE._anchors)
    assert resident <= roots           # zero unrooted residents after 20 ticks


# --- Item 3: decode trust boundary (§4 no NaN/Inf, canonical wide cells). ---

def _one_cell_w64_anchor():
    store = CreditStore()
    fam = {"edge": [], "bias": [[(0.5, 2000)]], "input": {}, "gate": {}}
    ref = store.publish(fam, n=1, edge_count=0, input_channels=(),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[], node_uids=[0])
    return ref.anchor


def _set_w64_cell(anchor, m, e):
    body = bytes([CODEC_W64]) + struct.pack("<d", m) + struct.pack("<q", e)
    anchor.chunks = (body,)
    anchor._decoded.clear()
    anchor._rows.clear()


@pytest.mark.parametrize("m,e", [
    (float("nan"), 0), (float("inf"), 0), (float("-inf"), 0),
    (0.25, 0), (1.0, 0), (-0.25, 0),     # mantissa outside [0.5, 1)
    (0.0, 5),                            # non-canonical zero (m=0 needs e=0)
    (0.5, wide.EXP_LIMIT + 1), (0.5, -wide.EXP_LIMIT - 1),
])
def test_w64_decode_rejects_non_canonical_cells(m, e):
    anchor = _one_cell_w64_anchor()
    _set_w64_cell(anchor, m, e)
    with pytest.raises(ValueError):
        anchor.row(0)


def test_w64_decode_accepts_canonical_cells():
    anchor = _one_cell_w64_anchor()
    _set_w64_cell(anchor, 0.5, 2000)
    assert anchor.row(0)[0] == (0.5, 2000)
    _set_w64_cell(anchor, 0.0, 0)        # canonical zero is valid
    assert anchor.row(0)[0] == (0.0, 0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_f64_decode_rejects_non_finite_cells(value):
    store = CreditStore()
    fam = {"edge": [], "bias": [[0.5]], "input": {}, "gate": {}}
    ref = store.publish(fam, n=1, edge_count=0, input_channels=(),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[], node_uids=[0])
    anchor = ref.anchor
    assert anchor.descriptor["segments"]["codecs"] == [CODEC_F64]
    anchor.chunks = (bytes([CODEC_F64]) + struct.pack("<d", value),)
    anchor._decoded.clear()
    anchor._rows.clear()
    with pytest.raises(ValueError):
        anchor.row(0)


# --- Item 5 (A3): canonical decoded RAM of one 3x2 W64 chunk is exactly 352. ---

def test_a3_w64_single_chunk_decode_ram_is_352():
    """Input: 3 rows x 2 cells, one W64 chunk, decoded once.
    Expected: ram_bytes - byte_length == 6*16 + 256 == 352 (literal)."""
    store = CreditStore()
    cell = (0.5, 2000)                   # out of binary64 band -> forces W64
    fam = {"edge": [[cell, cell]],
           "bias": [[cell, cell], [cell, cell]],
           "input": {}, "gate": {}}
    ref = store.publish(fam, n=2, edge_count=1, input_channels=(),
                        gate_channels=(), terminal_clock=1,
                        edge_uids=[0], node_uids=[0, 1])
    assert ref["segments"]["codecs"] == [CODEC_W64]
    assert ref["segments"]["rows"] == 3
    before = ref.anchor.ram_bytes
    assert before == ref.anchor.byte_length      # nothing decoded yet
    ref.rows("edge")                             # decode the single chunk once
    assert ref.anchor.ram_bytes - ref.anchor.byte_length == 352
    assert ref.anchor.ram_bytes - before == 6 * 16 + RAM_FIXED_PER_CHUNK


# --- Item 2: publish and resolve share one UID-order rule (§3 migration). ---

_UID_FAM = {"edge": [[0.5, 0.0]], "bias": [[0.0, 0.0], [0.0, 0.0]],
            "input": {}, "gate": {}}


def _publish_uids(store, edge_uids, node_uids):
    return store.publish(_UID_FAM, n=2, edge_count=1, input_channels=(),
                         gate_channels=(), terminal_clock=1,
                         edge_uids=edge_uids, node_uids=node_uids)


@pytest.mark.parametrize("edge_uids,node_uids,match", [
    (None, [0, 1], "edge_uids is required"),
    ([0], None, "node_uids is required"),
    ([0, 1], [0, 1], "edge_uids is not a valid UID order"),   # len 2 != edge_count 1
    ([0], [1, 1], "node_uids is not a valid UID order"),      # duplicate
    ([-1], [0, 1], "edge_uids is not a valid UID order"),     # negative
    ([True], [0, 1], "edge_uids is not a valid UID order"),   # bool is not a UID
])
def test_publish_rejects_invalid_numeric_kernel_uids(edge_uids, node_uids, match):
    """Input: a NUMERIC_KERNEL publish with missing/invalid UIDs. Expected: the
    shared rule rejects it before any anchor is allocated (0 anchors)."""
    store = CreditStore()
    with pytest.raises(ValueError, match=match):
        _publish_uids(store, edge_uids, node_uids)
    assert len(store._anchors) == 0


def test_resolve_rejects_numeric_kernel_descriptor_missing_uids():
    """Input: a valid published descriptor with edge_uids then node_uids stripped.
    Expected: resolve rejects each with the same rule as publish; the intact
    descriptor resolves to the same cid (legacy f64 kernel stays tolerant,
    covered by test_wide_kernel.test_legacy_f64_anchor_still_resolves)."""
    store = CreditStore()
    ref = _publish_uids(store, [0], [0, 1])
    no_edge = dict(ref)
    no_edge["segments"] = {**ref["segments"], "edge_uids": None}
    with pytest.raises(ValueError, match="edge_uids is required"):
        store.resolve(no_edge)
    no_node = dict(ref)
    no_node["segments"] = {**ref["segments"], "node_uids": None}
    with pytest.raises(ValueError, match="node_uids is required"):
        store.resolve(no_node)
    bad_order = dict(ref)
    bad_order["segments"] = {**ref["segments"], "node_uids": [1, 1]}
    with pytest.raises(ValueError, match="node_uids is not a valid UID order"):
        store.resolve(bad_order)
    assert store.resolve(dict(ref)).cid == ref.cid


def test_no_checkpoint_runtime_bounds_resident_anchors():
    """Input: 30 real ticks with NO checkpoint store (a measured life), each
    settled by feedback. Expected: every resident RAM anchor is rooted and the
    resident count stays at a literal bound independent of the 30 ticks. Before
    the fix mark_and_sweep only ran under `if self.checkpoints`, so a store-less
    life accumulated one orphan anchor per tick without bound."""
    from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=100000), budget=100000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    assert runtime.checkpoints is None
    for i in range(30):
        record = runtime.tick()
        runtime.feedback("t.%d" % i, record["command_id"], 1.0,
                         authority="owner", search=False)
    roots = (collect_credit_cids(runtime._state_view())
             | DEFAULT_CREDIT_STORE.live_ref_cids()
             | DEFAULT_CREDIT_STORE.durable_root_cids())
    resident = set(DEFAULT_CREDIT_STORE._anchors)
    assert resident <= roots           # no unrooted orphan stays resident
    # live trace + the few still-rooted contexts, never one anchor per tick.
    assert len(resident) <= 8


def test_storeless_export_fails_closed_after_its_anchor_is_swept():
    """Input: a store-less life (5 settled ticks) exports core.state_dict(); its
    source runtime/core are dropped; a second store-less life commits once (its
    sweep sees no ref to the exported cid). Expected: restoring the export raises
    "credit anchor is unavailable" — never a silent zero trace. Positive control:
    the same export restores to the same cid while the source is still alive."""
    import gc
    from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan

    def life(seed):
        core = SeedCore(CoreConfig(seed=seed, initial_nodes=4, initial_edges=4))
        organ = ToySignalOrgan()
        runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
            organ.describe(), core.config, budget=100000), budget=100000)
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
        assert runtime.checkpoints is None
        return runtime

    source = life(3)
    for i in range(5):
        record = source.tick()
        source.feedback("t.%d" % i, record["command_id"], 1.0,
                        authority="owner", search=False)
    exported = source.core.state_dict()
    cids = collect_credit_cids(exported)
    assert len(cids) >= 1
    restored = SeedCore.from_state_dict(exported)
    assert collect_credit_cids(restored.state_dict()) == cids
    del restored, source, record
    gc.collect()

    other = life(11)
    other.tick()                       # _commit runs mark_and_sweep without a store
    assert not cids & set(DEFAULT_CREDIT_STORE._anchors)
    with pytest.raises(ValueError, match="credit anchor is unavailable"):
        SeedCore.from_state_dict(exported)


# --- P2-5: persist_cid fails closed when an absent anchor is not on this root. ---

def _published_anchor(store):
    return store.publish(_UID_FAM, n=2, edge_count=1, input_channels=(),
                         gate_channels=(), terminal_clock=1,
                         edge_uids=[0], node_uids=[0, 1])


def test_persist_cid_writes_resident_anchor(tmp_path):
    """Input: a RAM-resident anchor, an empty root. Expected: the root now holds
    exactly credit_<cid>.bin and the cid is marked persisted."""
    from mind_seed.checkpoint import CheckpointStore
    store, root = CreditStore(), CheckpointStore(tmp_path / "a")
    ref = _published_anchor(store)
    store.persist_cid(ref.cid, root)
    assert root.list_credit_artifacts() == ["credit_%s.bin" % ref.cid]
    assert ref.cid in store._persisted


def test_persist_cid_accepts_absent_anchor_already_on_this_root(tmp_path):
    """Input: anchor persisted to root A, then retired from RAM. Expected: a later
    persist_cid to A is a no-op (no error, still exactly one artifact)."""
    from mind_seed.checkpoint import CheckpointStore
    store, root = CreditStore(), CheckpointStore(tmp_path / "a")
    cid = _published_anchor(store).cid
    store.persist_cid(cid, root)
    del store._anchors[cid]
    store.persist_cid(cid, root)
    assert root.list_credit_artifacts() == ["credit_%s.bin" % cid]


def test_persist_cid_rejects_absent_anchor_missing_from_this_root(tmp_path):
    """Input: anchor durable on root A only, retired from RAM; persist_cid to an
    empty root B. Also: an anchor never persisted anywhere, retired from RAM.
    Expected: both raise CheckpointError naming the cid and the root (a committed
    record must never name a missing anchor); root B stays empty. The _persisted
    set alone must not authorize B, since the cid is in it because of A."""
    from mind_seed.checkpoint import CheckpointError, CheckpointStore
    store = CreditStore()
    root_a, root_b = CheckpointStore(tmp_path / "a"), CheckpointStore(tmp_path / "b")
    cid = _published_anchor(store).cid
    store.persist_cid(cid, root_a)
    del store._anchors[cid]
    assert cid in store._persisted
    with pytest.raises(CheckpointError, match=cid) as info:
        store.persist_cid(cid, root_b)
    assert str(root_b.root) in str(info.value)
    assert root_b.list_credit_artifacts() == []

    lost = CreditStore()
    lost_fam = {"edge": [[0.25, 0.0]], "bias": [[0.0, 0.0], [0.0, 0.0]],
                "input": {}, "gate": {}}
    lost_cid = lost.publish(lost_fam, n=2, edge_count=1, input_channels=(),
                            gate_channels=(), terminal_clock=1,
                            edge_uids=[0], node_uids=[0, 1]).cid
    assert lost_cid != cid and not root_a.has_credit_artifact(lost_cid)
    del lost._anchors[lost_cid]
    with pytest.raises(CheckpointError, match=lost_cid):
        lost.persist_cid(lost_cid, root_a)