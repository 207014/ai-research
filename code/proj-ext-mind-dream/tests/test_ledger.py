"""BUILD_H H3 foundation / SPEC §26.1-§26.2: settled segments, the persistent
HAMT index, the read-only LifeMap, and history mark&sweep — exercised in
isolation, without the Runtime, so the ledger is proven before it is wired in."""

import pytest

from mind_seed.checkpoint import CheckpointStore
from mind_seed.history import (EMPTY_SETTLED, HistoryStore, blob_name, index_name,
                              segment_name)
from mind_seed.ledger import Hamt, LifeMap
from mind_seed.schema import canonical_bytes, sha256_bytes, sha256_json


def record(evaluation_id, *, lesson=None, goal="b" * 64):
    out = {"evaluation": evaluation_id, "obligation": "SETTLED", "context": None,
           "context_digest": "a" * 64, "goal_digest": goal}
    if lesson is not None:
        out["lesson_id"] = lesson
    return out


def item(command_id, evaluation_id, *, lesson=None, value=0.5, goal="b" * 64):
    evaluation = {"command_ids": [command_id], "value": value, "authority": "owner",
                  "goal_digest": goal, "command_ids_digest": sha256_json([command_id]),
                  "command_id": command_id}
    if lesson is not None:
        evaluation["lesson_id"] = lesson
    return {"evaluation_id": evaluation_id, "evaluation": evaluation,
            "records": {command_id: record(evaluation_id, lesson=lesson, goal=goal)}}


def lesson_item(command_ids, evaluation_id, lesson):
    evaluation = {"command_ids": list(command_ids), "value": 0.5, "authority": "owner",
                  "goal_digest": "b" * 64, "command_ids_digest": sha256_json(list(command_ids)),
                  "lesson_id": lesson}
    return {"evaluation_id": evaluation_id, "evaluation": evaluation,
            "records": {c: record(evaluation_id, lesson=lesson) for c in command_ids}}


def flush(store, items, segments, index_root):
    segments = store.append_settled(items, segments)
    head = segments["head"]
    pairs = []
    for position, settled in enumerate(store.resolve(head)["items"]):
        location = (head, position)
        for command_id in settled["records"]:
            pairs.append(("c:" + command_id, location))
        pairs.append(("e:" + settled["evaluation_id"], location))
        lesson = settled["evaluation"].get("lesson_id")
        if lesson is not None:
            pairs.append(("l:" + lesson, location))
    return segments, Hamt(store).put_many(index_root, pairs)


def faces(store, hot_records, hot_evaluations, tail, index_root, head):
    records = LifeMap(store, hot_records, tail, index_root, head,
                      prefix="c:", field="record")
    evaluations = LifeMap(store, hot_evaluations, tail, index_root, head,
                          prefix="e:", field="evaluation")
    return records, evaluations


def test_settled_segment_round_trips_and_binds_its_head():
    store = HistoryStore()
    items = [item("c0", "e0"), item("c1", "e1"), lesson_item(["c2", "c3"], "e2", "L")]
    segments, index_root = flush(store, items, EMPTY_SETTLED, None)
    assert segments["count"] == 3 and segments["segments"] == 1
    store.check_settled_head(segments)
    assert [i["evaluation_id"] for i in store.settled_items(segments["head"])] == ["e0", "e1", "e2"]
    assert store.settled_item(segments["head"], 2)["records"]["c3"]["lesson_id"] == "L"
    # A second flush chains after the first; the head counters stay consistent.
    segments, index_root = flush(store, [item("c4", "e4")], segments, index_root)
    assert segments["count"] == 4 and segments["segments"] == 2
    store.check_settled_head(segments)
    assert len(store.settled_items(segments["head"])) == 4


@pytest.mark.parametrize("mutate,match", [
    (lambda i: i["records"]["c0"].update(evaluation="other"), "references another evaluation"),
    (lambda i: i["evaluation"].update(command_ids=["c0", "ghost"]), "differ from evaluation command"),
    (lambda i: i["evaluation"].update(command_ids_digest="0" * 64), "command digest mismatch"),
    (lambda i: i["records"]["c0"].update(context_digest="short"), "invalid compact settled record"),
    (lambda i: i["records"]["c0"].update(goal_digest="c" * 64), "goal binding mismatch"),
    (lambda i: i.update(extra=1), "invalid settled item fields"),
])
def test_settled_validation_rejects_sha_consistent_illegal_items(mutate, match):
    store = HistoryStore()
    bad = item("c0", "e0")
    mutate(bad)
    with pytest.raises(ValueError, match=match):
        store.append_settled([bad], EMPTY_SETTLED)


def test_lesson_item_requires_every_command_to_carry_the_lesson():
    store = HistoryStore()
    bad = lesson_item(["c0", "c1"], "e0", "L")
    del bad["records"]["c1"]["lesson_id"]
    with pytest.raises(ValueError, match="lesson binding mismatch"):
        store.append_settled([bad], EMPTY_SETTLED)


def test_hamt_lookup_update_and_persistence(tmp_path):
    store = HistoryStore()
    root = None
    expected = {}
    for batch in range(4):
        pairs = []
        for i in range(60):
            key = "c:cmd%d" % (batch * 60 + i)
            location = ("f" * 64, batch * 60 + i)
            pairs.append((key, location))
            expected[key] = location
        root = Hamt(store).put_many(root, pairs)
    hamt = Hamt(store)
    for key, location in expected.items():
        assert hamt.get(root, key) == location
    assert hamt.get(root, "c:absent") is None
    assert set(hamt.keys(root)) == set(expected)
    # Updating a key yields a new root; the old root still resolves the old value.
    old_root = root
    target = "c:cmd0"
    root = hamt.put_many(root, [(target, ("e" * 64, 999))])
    assert root != old_root
    assert hamt.get(root, target) == ("e" * 64, 999)
    assert hamt.get(old_root, target) == expected[target]
    # Persist the trie and read it back from a fresh process (disk only).
    root_store = CheckpointStore(tmp_path)
    store.register_durable(root_store)
    written = store.persist_index(root, root_store)
    assert written > 0
    fresh = HistoryStore()
    fresh.register_durable(root_store)
    assert Hamt(fresh).get(root, target) == ("e" * 64, 999)
    assert Hamt(fresh).get(root, "c:cmd239") == expected["c:cmd239"]


def test_lifemap_reads_hot_tail_and_cold_and_cross_checks_keys():
    store = HistoryStore()
    cold = [item("c0", "e0"), lesson_item(["c1", "c2"], "e1", "L")]
    segments, index_root = flush(store, cold, EMPTY_SETTLED, None)
    tail = [item("c3", "e3")]
    hot_records = {"c4": record("e4")}
    hot_evaluations = {"e4": {"command_ids": ["c4"], "value": 0.5}}
    records, evaluations = faces(store, hot_records, hot_evaluations, tail,
                                 index_root, segments["head"])
    assert records["c0"]["evaluation"] == "e0"
    assert records["c2"]["lesson_id"] == "L"
    assert records["c3"]["evaluation"] == "e3"
    assert records["c4"]["evaluation"] == "e4"
    assert evaluations["e1"]["lesson_id"] == "L"
    assert evaluations["e3"]["value"] == 0.5
    assert "c0" in records and "e1" in evaluations and "ghost" not in records
    assert set(records) == {"c0", "c1", "c2", "c3", "c4"}
    assert set(evaluations) == {"e0", "e1", "e3", "e4"}
    assert len(records) == 5 and len(evaluations) == 4
    assert dict(records.items())["c1"]["evaluation"] == "e1"
    assert records == {**{c: r for c, r in records.items()}}
    with pytest.raises(KeyError):
        records["ghost"]


def test_lifemap_rejects_a_deleted_cross_key():
    store = HistoryStore()
    segments, index_root = flush(store, [item("c0", "e0")], EMPTY_SETTLED, None)
    # Rebuild the index without the e: key — sha-consistent but inconsistent.
    head = segments["head"]
    hamt = Hamt(store)
    broken = hamt.put_many(None, [("c:c0", (head, 0))])
    records, evaluations = faces(store, {}, {}, [], broken, head)
    with pytest.raises(ValueError, match="disagree on their item"):
        records["c0"]
    with pytest.raises(KeyError):
        evaluations["e0"]


def test_mark_and_sweep_reclaims_only_orphans(tmp_path):
    root = CheckpointStore(tmp_path)
    store = HistoryStore()
    store.register_durable(root)
    segments, index_root = flush(store, [item("c0", "e0")], EMPTY_SETTLED, None)
    head = segments["head"]
    pinned = b"pinned-memory"
    pinned_cid = sha256_bytes(pinned)
    store.put_blob(pinned_cid, pinned)
    store.persist_chain(head, root)
    store.persist_index(index_root, root)
    store.persist_blob(pinned_cid, root)
    # Orphans: a discarded candidate's segment, index node and blob.
    orphan_seg, orphan_index = flush(store, [item("orphan", "eo")], EMPTY_SETTLED, None)
    discarded = b"discarded-memory"
    discarded_cid = sha256_bytes(discarded)
    store.put_blob(discarded_cid, discarded)
    store.persist_chain(orphan_seg["head"], root)
    store.persist_index(orphan_index, root)
    store.persist_blob(discarded_cid, root)
    assert root.has_artifact(segment_name(orphan_seg["head"]))
    result = store.mark_and_sweep(segment_heads=[head], index_roots=[index_root],
                                  blobs=[pinned_cid])
    assert result["gc_error"] is None
    assert root.has_artifact(segment_name(head))
    assert root.has_artifact(index_name(index_root))
    assert root.has_artifact(blob_name(pinned_cid))
    assert not root.has_artifact(segment_name(orphan_seg["head"]))
    assert not root.has_artifact(blob_name(discarded_cid))
    assert not root.has_artifact(index_name(orphan_index))
    assert orphan_seg["head"] in [name.split("_", 1)[1][:-5]
                                  for name in result["deleted_artifacts"]]


def test_mark_and_sweep_is_fail_closed_on_an_unresolvable_root(tmp_path):
    root = CheckpointStore(tmp_path)
    store = HistoryStore()
    store.register_durable(root)
    orphan, _ = flush(store, [item("orphan", "eo")], EMPTY_SETTLED, None)
    store.persist_chain(orphan["head"], root)
    result = store.mark_and_sweep(segment_heads=["f" * 64])
    assert result["gc_error"] is not None
    assert result["deleted_artifacts"] == []
    assert root.has_artifact(segment_name(orphan["head"]))


def test_history_namespace_is_separate_from_credit_and_audit(tmp_path):
    root = CheckpointStore(tmp_path)
    payload = canonical_bytes({"x": 1})
    cid = sha256_bytes(payload)
    root.write_artifact(segment_name(cid), payload)
    root.write_artifact("credit_%s.bin" % cid, payload)
    root.write_artifact("rewrite_000000000001.json", payload)
    assert root.list_history_artifacts() == [segment_name(cid)]
    assert root.history_artifact_bytes() == len(payload)
    with pytest.raises(ValueError, match="history cold-store"):
        root.delete_history_artifact("credit_%s.bin" % cid)
    assert root.delete_history_artifact(segment_name(cid)) is True
    assert root.history_artifact_bytes() == 0
    assert root.has_artifact("credit_%s.bin" % cid)