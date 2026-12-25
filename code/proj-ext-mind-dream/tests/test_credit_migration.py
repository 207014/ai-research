"""A5.2 (BUILD_A): graph edits must migrate credit traces by stable UID, never
zero the whole history and never rebind rows by dense index.

Each gate is "input -> expected value": a surviving node/edge keeps its old
columns verbatim, new columns/rows are zero, a deleted identity is dropped, and
a dense-index migration is caught by a delete-node counterexample. The descriptor
must also record the UID row order so the migration is checkable.
"""

import pytest

from mind_seed.core import CoreConfig, SeedCore


def _trained(seed=11, nodes=5, edges=7, channels=("obs.a", "obs.b"), steps=3):
    core = SeedCore(CoreConfig(seed=seed, initial_nodes=nodes, initial_edges=edges,
                               exploration=0.0),
                    prediction_channels=channels, action_channels=("act.m",))
    observations = {c: 0.4 for c in channels}
    for _ in range(steps):
        core.tick(observations, forced_actions={"act.m": 0.6})
        core.learn({c: 0.2 for c in channels}, update=False)
    return core


def _rows_by_uid(core, family):
    ref = core.credit_ref
    items = core.edges if family == "edge" else core.nodes
    return {item.uid: list(row) for item, row in zip(items, ref.rows(family))}


def _rewrite(core, operations):
    return core.rewrite_candidate(core.propose_rewrite(operations, source="fixed_grammar"))


def test_add_node_carries_survivor_rows_and_zeroes_new_columns():
    core = _trained()
    before = _rows_by_uid(core, "bias")
    old_n = core.node_count
    candidate = _rewrite(core, [{"op": "add_node"}])
    after = _rows_by_uid(candidate, "bias")
    new_n = candidate.node_count
    for uid, row in before.items():
        assert after[uid][:old_n] == row, uid          # survivors carried verbatim
        assert after[uid][old_n:] == [0.0] * (new_n - old_n), uid
    new_uids = [n.uid for n in candidate.nodes if n.uid not in before]
    for uid in new_uids:
        assert after[uid] == [0.0] * new_n, uid        # new identity starts at zero


def test_delete_node_migrates_by_uid_not_dense_index():
    core = _trained(seed=3, nodes=4, edges=4, channels=("obs.signal",), steps=2)
    before = _rows_by_uid(core, "bias")
    old_uids = [n.uid for n in core.nodes]
    deleted = _rewrite(core, [{"op": "delete_node", "node": 0}])
    after = _rows_by_uid(deleted, "bias")
    # Deleting dense node 0 drops row uid0 AND column 0 from every surviving row;
    # a prefix truncation (row[:3]) would keep column 0 and lose the last one.
    for uid in old_uids[1:]:
        assert after[uid] == before[uid][1:], uid
    assert old_uids[0] not in after                    # deleted identity is dropped


def _encoded_core():
    """4 nodes (uids 0..3), edges uids 4..7: 0->1, 1->2, 2->3, 3->0.

    Every trace cell encodes its own identity: family_base + 100*row_uid +
    col_uid + 0.5, so a migration that moves any value to another row or column
    produces a different literal below.
    """
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4),
                    prediction_channels=("obs.signal",), action_channels=("act.m",))
    cols = [n.uid for n in core.nodes]

    def rows(base, row_uids):
        return [[base + 100 * r + c + 0.5 for c in cols] for r in row_uids]

    core.credit_ref = core._publish_credit({
        "edge": rows(1000, [e.uid for e in core.edges]),
        "bias": rows(0, cols),
        "input": {"obs.signal": rows(2000, cols)},
        "gate": {"obs.signal": rows(3000, cols)},
    })
    return core


def _family_by_uid(core, family, channel=None):
    ref = core.credit_ref
    items = core.edges if family == "edge" else core.nodes
    found = ref.rows(family) if channel is None else ref.rows(family, channel)
    return {item.uid: list(row) for item, row in zip(items, found)}


def test_delete_middle_node_remaps_columns_by_uid():
    core = _encoded_core()
    assert [(e.source, e.target, e.uid) for e in core.edges] == [
        (0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)]
    deleted = _rewrite(core, [{"op": "delete_node", "node": 1}])
    assert [n.uid for n in deleted.nodes] == [0, 2, 3]
    # Column k is dx for node k: after deleting uid 1 the columns are uids 0, 2, 3.
    assert _family_by_uid(deleted, "bias") == {
        0: [0.5, 2.5, 3.5], 2: [200.5, 202.5, 203.5], 3: [300.5, 302.5, 303.5]}
    assert _family_by_uid(deleted, "edge") == {
        6: [1600.5, 1602.5, 1603.5], 7: [1700.5, 1702.5, 1703.5]}
    assert _family_by_uid(deleted, "input", "obs.signal") == {
        0: [2000.5, 2002.5, 2003.5], 2: [2200.5, 2202.5, 2203.5],
        3: [2300.5, 2302.5, 2303.5]}
    assert _family_by_uid(deleted, "gate", "obs.signal") == {
        0: [3000.5, 3002.5, 3003.5], 2: [3200.5, 3202.5, 3203.5],
        3: [3300.5, 3302.5, 3303.5]}


def test_add_node_appends_a_zero_column_for_the_new_uid():
    core = _encoded_core()
    grown = _rewrite(core, [{"op": "add_node"}])
    child = grown.nodes[-1].uid
    assert child == 8 and [n.uid for n in grown.nodes] == [0, 1, 2, 3, 8]
    bias = _family_by_uid(grown, "bias")
    assert bias[0] == [0.5, 1.5, 2.5, 3.5, 0.0]
    assert bias[3] == [300.5, 301.5, 302.5, 303.5, 0.0]
    assert bias[child] == [0.0] * 5
    edge = _family_by_uid(grown, "edge")
    assert edge[4] == [1400.5, 1401.5, 1402.5, 1403.5, 0.0]
    assert all(edge[uid] == [0.0] * 5 for uid in edge if uid > 8)


def test_disconnect_keeps_remaining_edge_rows():
    core = _trained(seed=5, nodes=3, edges=3, channels=("obs.signal",), steps=2)
    before = _rows_by_uid(core, "edge")
    edge = core.edges[0]
    candidate = _rewrite(core, [{"op": "disconnect", "source": edge.source,
                                 "target": edge.target}])
    after = _rows_by_uid(candidate, "edge")
    for uid, row in before.items():
        if uid in after:
            assert after[uid] == row, uid


def test_connect_zeroes_new_edge_and_keeps_old_rows():
    core = _trained(seed=7, nodes=3, edges=1, channels=("obs.signal",), steps=2)
    before = _rows_by_uid(core, "edge")
    candidate = _rewrite(core, [{"op": "connect", "source": 0, "target": 2,
                                 "weight": 0.1}])
    after = _rows_by_uid(candidate, "edge")
    for uid, row in before.items():
        assert after[uid] == row, uid                  # old edges unchanged
    new_uids = [e.uid for e in candidate.edges if e.uid not in before]
    for uid in new_uids:
        assert after[uid] == [0.0] * candidate.node_count, uid


def test_descriptor_records_uid_row_order():
    core = _trained()
    segments = core.credit_ref["segments"]
    assert segments["edge_uids"] == [e.uid for e in core.edges]
    assert segments["node_uids"] == [n.uid for n in core.nodes]