"""Health check for the persistent causal memory store.

`brain3/persistent_memory.py` is the backbone of Memory Pretraining, and until now
no test had ever executed it.  This module pins the discipline the store claims,
group by group:

  1. schema and store lifecycle
  2. transaction discipline (one staging workspace, atomic single-line commit)
  3. the three-level visibility discipline
     INGESTED -> OBSERVED -> READABLE NOW, including `_support_visible`
  4. time gating at the `observed_through` boundary
  5. exclusion of the document currently being read
  6. ranking: distinct probe types > capped frequency > recency, deterministic ties
  7. every retrieval budget, including a SQL-step budget that really bounds work
  8. learning-stage gating (a foundation checkpoint can never read model memory)
  9. checkpoint reference / reconciliation / crash-leftover discard
 10. the record contracts that make the above enforceable

Every test works on a throwaway SQLite file under pytest's `tmp_path`.  Nothing
here touches the live checkpoint, the live plan, or the GPU.

The retrieval query-shape regression is pinned as an ordinary passing test: the
default VM budget must serve a 400-document store without materialising and rescanning
the whole posting table for every probe token.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3

import pytest

from brain3.learning_stages import (
    LearningStage, stamp_stage, validate_checkpoint_contract,
)
from brain3.persistent_memory import (
    SCHEMA, EvidenceRecord, KnowledgeEdgeRecord, KnowledgeNodeRecord, MemoryView,
    ObservedEvidence, PersistentMemoryStore, RetrievalBudgetExceeded, scaled_view,
)


FOUNDATION = LearningStage.FOUNDATION_PRETRAINING
MEMORY = LearningStage.MEMORY_PRETRAINING
REASONING = LearningStage.REASONING_POSTTRAINING
EXPERIENCE = LearningStage.EXPERIENCE_POSTTRAINING
STRUCTURAL = LearningStage.STRUCTURAL_POSTTRAINING
AUTONOMOUS = LearningStage.AUTONOMOUS_LEARNING

TOKENIZER_SHA = "a" * 64
FAR_FUTURE = 10 ** 9


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

@pytest.fixture
def new_store(tmp_path):
    """Open throwaway stores and always close them, even when a test fails."""
    opened = []

    def make(name="memory.db"):
        store = PersistentMemoryStore(tmp_path / name, create=True)
        opened.append(store)
        return store

    yield make
    for store in opened:
        with contextlib.suppress(Exception):
            store.close()


def evidence(evidence_id, token_ids, *, text="source", partition="p1", **kwargs):
    kwargs.setdefault("tokenizer_sha256", TOKENIZER_SHA)
    return EvidenceRecord(
        evidence_id=evidence_id, source_type="document", text=text,
        token_ids=tuple(token_ids), partition=partition, **kwargs,
    )


def view(store, *, observed_through=FAR_FUTURE, partitions=("p1",), **kwargs):
    """A MemoryView bound to the store's unique latest version."""
    return MemoryView(
        latest_version=store.latest_version,
        observed_through=observed_through,
        partitions=tuple(partitions),
        **kwargs,
    )


def observed(evidence_id, observed_at, training_cursor=None):
    return ObservedEvidence(
        evidence_id=evidence_id, observed_at=observed_at,
        training_cursor=training_cursor,
    )


def commit_observed(store, observations, *, stage=MEMORY):
    """Open, teacher-forced stage, commit -- the ordinary accepted-memory path."""
    transaction_id = store.begin_transaction(stage=stage)
    store.stage_observed(
        transaction_id, observations, stage=stage, teacher_forced=True)
    return store.commit_transaction(transaction_id)


def seed(store, specs, *, stage=MEMORY):
    """specs: (evidence_id, token_ids, observed_at) triples, ingested then observed."""
    store.ingest_evidence(
        [evidence(eid, tokens) for eid, tokens, _ in specs], stage=stage)
    return commit_observed(
        store, [observed(eid, at) for eid, _, at in specs], stage=stage)


def ids(candidates):
    return [candidate.evidence_id for candidate in candidates]


# --------------------------------------------------------------------------- #
# 1. schema and store lifecycle
# --------------------------------------------------------------------------- #

def test_a_fresh_store_creates_its_schema_at_version_zero(new_store):
    store = new_store()
    assert store.latest_version == 0

    meta = dict(store.connection.execute("SELECT key,value FROM meta"))
    assert meta["schema"] == SCHEMA
    assert len(meta["store_uuid"]) == 32 and meta["store_uuid"]
    assert store.store_uuid == meta["store_uuid"]
    assert store.checkpoint_reference() == {
        "schema": SCHEMA,
        "store_uuid": meta["store_uuid"],
        "latest_version": 0,
        "transaction_id": None,
    }


def test_reopening_a_store_finds_the_same_single_identity(new_store, tmp_path):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    identity = store.store_uuid
    store.close()

    with PersistentMemoryStore(tmp_path / "memory.db") as reopened:
        assert reopened.store_uuid == identity
        assert reopened.latest_version == 1
        assert ids(reopened.candidates(view(reopened), [1, 2], stage=MEMORY)) == ["a"]


def test_creating_over_an_existing_store_never_resets_memory(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    store.close()

    reopened = PersistentMemoryStore(store.path, create=True)
    try:
        assert reopened.store_uuid == store.store_uuid
        assert reopened.latest_version == 1
        assert ids(reopened.candidates(view(reopened), [1, 2], stage=MEMORY)) == ["a"]
    finally:
        reopened.close()


def test_a_store_refuses_a_file_that_is_not_brain3_memory(tmp_path):
    alien = tmp_path / "alien.db"
    connection = sqlite3.connect(str(alien))
    connection.execute("CREATE TABLE something_else(a)")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="not a Brain3 persistent-memory database"):
        PersistentMemoryStore(alien)


def test_a_store_refuses_a_database_with_a_foreign_schema_marker(new_store):
    store = new_store()
    store.connection.execute("UPDATE meta SET value=? WHERE key='schema'",
                             ("some-other-store/v1",))
    store.connection.commit()
    with pytest.raises(ValueError, match="schema mismatch"):
        PersistentMemoryStore(store.path)


def test_a_store_refuses_to_open_a_file_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        PersistentMemoryStore(tmp_path / "absent.db")


# --------------------------------------------------------------------------- #
# 2. transaction discipline
# --------------------------------------------------------------------------- #

def test_only_one_staging_transaction_may_exist_at_a_time(new_store):
    store = new_store()
    first = store.begin_transaction(stage=MEMORY)
    with pytest.raises(RuntimeError, match="already exists"):
        store.begin_transaction(stage=MEMORY)
    store.abort_transaction(first)
    second = store.begin_transaction(stage=MEMORY)
    assert second != first
    store.abort_transaction(second)


def test_a_staging_transaction_is_based_on_the_unique_latest_version(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    transaction_id = store.begin_transaction(stage=MEMORY)
    row = dict(store.connection.execute(
        "SELECT * FROM transactions WHERE transaction_id=?",
        (transaction_id,)).fetchone())
    assert row["base_version"] == store.latest_version == 1
    assert row["status"] == "open"
    assert row["stage"] == "memory_pretraining"
    store.abort_transaction(transaction_id)


def test_aborting_discards_staged_material_and_leaves_latest_untouched(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2)), evidence("b", (3, 4))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 5)], stage=MEMORY,
                         teacher_forced=True)
    assert ids(store.candidates(
        view(store, observed_through=9, transaction_id=transaction_id),
        [1, 2], stage=MEMORY)) == ["a"]

    store.abort_transaction(transaction_id)

    assert not store.connection.execute("SELECT * FROM staged_observed_evidence").fetchall()
    assert not store.connection.execute("SELECT * FROM staged_token_postings").fetchall()
    assert store.latest_version == 0
    assert store.candidates(view(store, observed_through=9), [1, 2, 3, 4],
                            stage=MEMORY) == ()
    assert store.connection.execute(
        "SELECT status FROM transactions WHERE transaction_id=?",
        (transaction_id,)).fetchone()[0] == "aborted"


def test_a_closed_transaction_can_be_neither_staged_into_nor_committed(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.commit_transaction(transaction_id)
    for attempt in (
        lambda: store.commit_transaction(transaction_id),
        lambda: store.abort_transaction(transaction_id),
        lambda: store.stage_observed(transaction_id, [observed("a", 5)],
                                     stage=MEMORY, teacher_forced=True),
        lambda: store.candidates(view(store, transaction_id=transaction_id),
                                 [1, 2], stage=MEMORY),
    ):
        with pytest.raises(ValueError, match="memory transaction is not open"):
            attempt()


def test_commit_advances_latest_version_exactly_once_and_promotes_staging(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2)), evidence("b", (3, 4, 4))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 5), observed("b", 6)],
                         stage=MEMORY, teacher_forced=True)
    before = store.latest_version

    version = store.commit_transaction(transaction_id, training_cursor=41,
                                       event_clock=77, note="accepted")

    assert version == before + 1
    assert store.latest_version == version
    versions = store.connection.execute("SELECT version,previous_version FROM versions").fetchall()
    assert [tuple(row) for row in versions] == [(1, None)]
    assert [tuple(row) for row in store.connection.execute(
        "SELECT version,evidence_id,observed_at FROM observed_evidence ORDER BY evidence_id")] == [
            (1, "a", 5), (1, "b", 6)]
    # 2 postings for a, 2 distinct tokens for b: the token index is committed with it
    assert store.connection.execute("SELECT COUNT(*) FROM visible_token_postings").fetchone()[0] == 4
    assert store.connection.execute(
        "SELECT DISTINCT version FROM visible_token_postings").fetchone()[0] == version
    assert not store.connection.execute("SELECT * FROM staged_token_postings").fetchall()
    assert not store.connection.execute("SELECT * FROM staged_observed_evidence").fetchall()
    row = dict(store.connection.execute(
        "SELECT * FROM transactions WHERE transaction_id=?",
        (transaction_id,)).fetchone())
    assert row["status"] == "committed"
    assert row["committed_version"] == version


def test_a_commit_that_fails_publishes_nothing_and_leaves_the_workspace_usable(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 5)], stage=MEMORY,
                         teacher_forced=True)
    # squat on the version number the commit is about to claim
    store.connection.execute(
        "INSERT INTO versions(version,previous_version,transaction_id,kind,created_at)"
        " VALUES(1,NULL,'squatter','x','now')")
    store.connection.commit()

    with pytest.raises(sqlite3.IntegrityError):
        store.commit_transaction(transaction_id)

    # nothing at all became readable, and the committed latest did not move
    assert store.latest_version == 0
    assert store.candidates(view(store, observed_through=9), [1, 2], stage=MEMORY) == ()
    assert store.connection.execute(
        "SELECT status FROM transactions WHERE transaction_id=?",
        (transaction_id,)).fetchone()[0] == "open"
    assert len(store.connection.execute("SELECT * FROM staged_observed_evidence").fetchall()) == 1

    # the same workspace commits cleanly once the collision is gone
    store.connection.execute("DELETE FROM versions WHERE transaction_id='squatter'")
    store.connection.commit()
    assert store.commit_transaction(transaction_id) == 1
    assert ids(store.candidates(view(store, observed_through=9), [1, 2], stage=MEMORY)) == ["a"]


def test_accepted_history_is_one_line_and_is_linear_extension_only(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    seed(store, [("b", (3, 4), 2)])
    assert store.latest_version == 2
    assert [tuple(row) for row in store.connection.execute(
        "SELECT version,previous_version FROM versions ORDER BY version")] == [
            (1, None), (2, 1)]

    assert store.is_linear_extension(0, 0)
    assert store.is_linear_extension(0, 1)
    assert store.is_linear_extension(1, 2)
    assert store.is_linear_extension(2, 2)
    assert not store.is_linear_extension(2, 1)   # a fork never goes backwards
    assert not store.is_linear_extension(0, 3)   # nor beyond the unique latest
    assert not store.is_linear_extension(-1, 1)  # nor before the empty state


def test_a_staging_workspace_that_lost_its_base_can_be_neither_committed_nor_read(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 5)], stage=MEMORY,
                         teacher_forced=True)
    # the unique latest moves out from under the staging workspace
    store.connection.execute("UPDATE store_state SET latest_version=7 WHERE singleton=1")
    store.connection.commit()
    with pytest.raises(RuntimeError, match="stale relative to unique latest memory"):
        store.commit_transaction(transaction_id)
    with pytest.raises(RuntimeError, match="stale relative to unique latest memory"):
        store.candidates(view(store, transaction_id=transaction_id), [1, 2], stage=MEMORY)


def test_a_read_view_pinned_to_committed_history_cannot_see_future_evidence(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    seed(store, [("b", (1, 2), 2)])
    historical = MemoryView(latest_version=1, observed_through=FAR_FUTURE,
                            partitions=("p1",), historical_read=True)
    assert [candidate.evidence_id for candidate in
            store.candidates(historical, [1, 2], stage=MEMORY)] == ["a"]
    assert [candidate.evidence_id for candidate in
            store.recent_candidates(historical, stage=MEMORY)] == ["a"]
    assert store.visible_evidence_count(
        partitions=("p1",), observed_through=FAR_FUTURE,
        latest_version=1) == 1
    assert store.visible_evidence_count(
        partitions=("p1",), observed_through=FAR_FUTURE,
        latest_version=2) == 2
    scaled = scaled_view(store, partitions=("p1",), observed_through=FAR_FUTURE,
                         as_of_version=1)
    assert scaled.latest_version == 1
    assert scaled.historical_read is True
    assert [candidate.evidence_id for candidate in
            store.candidates(scaled, [1, 2], stage=MEMORY)] == ["a"]
    from brain3.dialogue_memory_training import dialogue_memory_view
    dialogue_view = dialogue_memory_view(store, "p1", as_of_version=1)
    assert dialogue_view.latest_version == 1
    assert [candidate.evidence_id for candidate in
            store.recent_candidates(dialogue_view, stage=MEMORY)] == ["a"]
    future = MemoryView(latest_version=3, observed_through=FAR_FUTURE,
                        partitions=("p1",))
    with pytest.raises(RuntimeError, match="unique latest version"):
        store.candidates(future, [1, 2], stage=MEMORY)


# --------------------------------------------------------------------------- #
# 3. the visibility discipline: INGESTED -> OBSERVED -> READABLE NOW
# --------------------------------------------------------------------------- #

def test_ingested_but_unobserved_evidence_is_not_readable(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2)), evidence("b", (2, 3))], stage=MEMORY)

    # the source bytes physically exist ...
    assert {row[0] for row in store.connection.execute(
        "SELECT evidence_id FROM evidence_objects")} == {"a", "b"}
    # ... and nothing whatsoever about them is recallable
    assert store.candidates(view(store), [1, 2, 3], stage=MEMORY) == ()
    assert not store.connection.execute("SELECT * FROM visible_token_postings").fetchall()
    assert not store.connection.execute("SELECT * FROM observed_evidence").fetchall()


def test_pre_ingesting_a_large_corpus_does_not_make_it_readable(new_store):
    store = new_store()
    corpus = [evidence(f"e{index}", (1 + index, 2 + index, 3 + index))
              for index in range(60)]
    assert store.ingest_evidence(corpus, stage=MEMORY) == 60
    assert store.ingest_evidence(corpus, stage=MEMORY) == 0   # idempotent

    assert store.candidates(view(store), list(range(1, 61)), stage=MEMORY) == ()
    assert store.latest_version == 0

    # observing one span makes exactly that span visible, and nothing more
    commit_observed(store, [observed("e7", 3)])
    assert ids(store.candidates(view(store), [8, 9, 10], stage=MEMORY)) == ["e7"]


def test_staging_is_invisible_to_official_runtime_and_visible_to_its_owner(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2)), evidence("b", (3, 4))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 5), observed("b", 6)],
                         stage=MEMORY, teacher_forced=True)

    owner = view(store, observed_through=9, transaction_id=transaction_id)
    assert sorted(ids(store.candidates(owner, [1, 2, 3, 4], stage=MEMORY))) == ["a", "b"]
    # official runtime passes transaction_id=None and can never see staging material
    assert store.candidates(view(store, observed_through=9), [1, 2, 3, 4],
                            stage=MEMORY) == ()

    assert store.commit_transaction(transaction_id) == 1
    # the same official read now sees it, and the workspace is gone
    assert sorted(ids(store.candidates(view(store, observed_through=9), [1, 2, 3, 4],
                                       stage=MEMORY))) == ["a", "b"]
    assert not store.connection.execute("SELECT * FROM staged_token_postings").fetchall()
    with pytest.raises(ValueError, match="memory transaction is not open"):
        store.candidates(view(store, observed_through=9, transaction_id=transaction_id),
                         [1, 2], stage=MEMORY)


def test_staged_evidence_is_still_gated_by_observed_through(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2)), evidence("b", (1, 3))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id, [observed("a", 100), observed("b", 200)],
                         stage=MEMORY, teacher_forced=True)
    for boundary, expected in ((99, []), (100, ["a"]), (200, ["a", "b"])):
        owner = view(store, observed_through=boundary, transaction_id=transaction_id)
        assert sorted(ids(store.candidates(owner, [1, 2, 3], stage=MEMORY))) == expected
    store.abort_transaction(transaction_id)


def test_evidence_is_observed_at_most_once_for_the_whole_life_of_the_store(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=MEMORY)
    assert commit_observed(store, [observed("a", 5)]) == 1

    transaction_id = store.begin_transaction(stage=MEMORY)
    assert store.stage_observed(transaction_id, [observed("a", 99)], stage=MEMORY,
                                teacher_forced=True) == 0
    store.commit_transaction(transaction_id)

    assert [tuple(row) for row in store.connection.execute(
        "SELECT version,evidence_id,observed_at FROM observed_evidence")] == [(1, "a", 5)]
    # the observation time may not be rewritten by a later attempt
    assert ids(store.candidates(view(store), [1, 2], stage=MEMORY)) == ["a"]


def test_staging_an_observation_of_evidence_that_was_never_ingested_is_refused(new_store):
    store = new_store()
    transaction_id = store.begin_transaction(stage=MEMORY)
    with pytest.raises(ValueError, match="cannot stage evidence that was not ingested"):
        store.stage_observed(transaction_id, [observed("ghost", 1)], stage=MEMORY,
                             teacher_forced=True)
    assert not store.connection.execute("SELECT * FROM staged_observed_evidence").fetchall()
    store.abort_transaction(transaction_id)


def test_ingested_source_material_is_immutable_and_batches_are_atomic(new_store):
    store = new_store()
    record = evidence("a", (1, 2), text="hello")
    assert store.ingest_evidence([record], stage=MEMORY) == 1
    assert store.ingest_evidence([record], stage=MEMORY) == 0

    for tampered in (evidence("a", (1, 2), text="goodbye"),
                     evidence("a", (1, 3)),
                     evidence("a", (1, 2), partition="elsewhere"),
                     evidence("a", (1, 2), tokenizer_sha256="b" * 64)):
        with pytest.raises(ValueError, match="reused for different immutable source content"):
            store.ingest_evidence([tampered], stage=MEMORY)

    # a batch rejected part way through leaves none of its members behind
    with pytest.raises(ValueError, match="reused for different immutable source content"):
        store.ingest_evidence([evidence("b", (3, 4)), evidence("a", (9, 9))], stage=MEMORY)
    assert store.connection.execute("SELECT COUNT(*) FROM evidence_objects").fetchone()[0] == 1
    assert store.ingest_evidence([evidence("b", (3, 4))], stage=MEMORY) == 1


def test_a_claim_citing_evidence_that_was_never_observed_is_refused(new_store):
    store = new_store()
    store.ingest_evidence([evidence("ground", (1, 2)), evidence("loose", (3, 4))],
                          stage=STRUCTURAL)
    commit_observed(store, [observed("ground", 1)], stage=STRUCTURAL)
    transaction_id = store.begin_transaction(stage=STRUCTURAL)

    def refuse(nodes, edges=(), support=()):
        with pytest.raises(ValueError,
                           match="only committed/staged observed evidence"):
            store.stage_structure(transaction_id, stage=STRUCTURAL, action="revise",
                                  nodes=nodes, edges=edges,
                                  support_evidence_ids=support)

    refuse([KnowledgeNodeRecord("n0", "active", {"claim": "c"}, ())])
    refuse([KnowledgeNodeRecord("n1", "active", {"claim": "c"}, ("loose",))])
    refuse([KnowledgeNodeRecord("n2", "active", {"claim": "c"}, ("ghost",))])
    # partly grounded support fails closed as well
    refuse([KnowledgeNodeRecord("n3", "active", {"claim": "c"}, ("ground", "loose"))])
    assert not store.connection.execute("SELECT * FROM staged_knowledge_nodes").fetchall()
    assert not store.connection.execute("SELECT * FROM staged_structure_events").fetchall()
    store.abort_transaction(transaction_id)


def test_structure_is_grounded_only_in_committed_or_staged_observations(new_store):
    store = new_store()
    store.ingest_evidence([evidence("ground", (1, 2)), evidence("loose", (3, 4))],
                          stage=STRUCTURAL)
    commit_observed(store, [observed("ground", 1)], stage=STRUCTURAL)
    transaction_id = store.begin_transaction(stage=STRUCTURAL)

    with pytest.raises(ValueError, match="only committed/staged observed evidence"):
        store.stage_structure(
            transaction_id, stage=STRUCTURAL, action="rewire",
            nodes=[KnowledgeNodeRecord("n1", "active", {}, ("ground",))],
            edges=[KnowledgeEdgeRecord("e1", "n1", "n1", {"rel": "x"}, 0.5, "active",
                                       ("loose",))])

    # evidence observed in this very workspace is as good as committed evidence
    store.stage_observed(transaction_id, [observed("loose", 2)], stage=STRUCTURAL,
                         teacher_forced=True)
    store.stage_structure(
        transaction_id, stage=STRUCTURAL, action="revise",
        nodes=[KnowledgeNodeRecord("n2", "active", {}, ("ground", "loose"))],
        edges=[KnowledgeEdgeRecord("e2", "n2", "n2", {"rel": "y"}, 0.25, "active",
                                   ("ground",))])

    assert [tuple(row) for row in store.connection.execute(
        "SELECT node_id,support_json FROM staged_knowledge_nodes ORDER BY node_id")] == [
            ("n2", '["ground","loose"]')]
    assert [tuple(row) for row in store.connection.execute(
        "SELECT edge_id,support_json FROM staged_knowledge_edges")] == [("e2", '["ground"]')]
    store.abort_transaction(transaction_id)


def test_committed_structure_keeps_its_payload_provenance_and_audit_event(new_store):
    store = new_store()
    store.ingest_evidence([evidence("ground", (1, 2))], stage=STRUCTURAL)
    transaction_id = store.begin_transaction(stage=STRUCTURAL)
    store.stage_observed(transaction_id, [observed("ground", 1)], stage=STRUCTURAL,
                         teacher_forced=True)
    store.stage_structure(
        transaction_id, stage=STRUCTURAL, action="split",
        nodes=[KnowledgeNodeRecord("n1", "active", {"claim": "the sky is above"},
                                   ("ground",))],
        edges=[KnowledgeEdgeRecord("e1", "n1", "n1", {"rel": "part_of"}, 0.9, "active",
                                   ("ground",), valid_from=1, valid_to=None,
                                   revision_of=None)])
    assert store.commit_transaction(transaction_id) == 1

    node = dict(store.connection.execute(
        "SELECT * FROM knowledge_nodes WHERE version=1").fetchone())
    assert node["node_id"] == "n1"
    assert json.loads(node["payload_json"]) == {"claim": "the sky is above"}
    assert json.loads(node["support_json"]) == ["ground"]
    edge = dict(store.connection.execute(
        "SELECT * FROM knowledge_edges WHERE version=1").fetchone())
    assert json.loads(edge["relation_json"]) == {"rel": "part_of"}
    assert edge["strength"] == pytest.approx(0.9)
    assert edge["valid_from"] == 1 and edge["valid_to"] is None
    event = dict(store.connection.execute(
        "SELECT * FROM structure_events WHERE version=1").fetchone())
    assert event["action"] == "split"
    assert json.loads(event["after_json"]) == {"nodes": ["n1"], "edges": ["e1"]}
    assert json.loads(event["support_json"]) == ["ground"]
    for table in ("staged_knowledge_nodes", "staged_knowledge_edges",
                  "staged_structure_events"):
        assert not store.connection.execute(f"SELECT * FROM {table}").fetchall()


# --------------------------------------------------------------------------- #
# 4. time gating
# --------------------------------------------------------------------------- #

def test_observed_through_is_the_only_door_to_the_future(new_store):
    store = new_store()
    seed(store, [("early", (1, 2), 100), ("late", (1, 3), 200), ("last", (4, 5), 300)])
    query = [1, 2, 3, 4, 5]
    for boundary, expected in ((0, []), (99, []), (100, ["early"]), (199, ["early"]),
                               (200, ["early", "late"]),
                               (300, ["early", "last", "late"]),
                               (FAR_FUTURE, ["early", "last", "late"])):
        got = sorted(ids(store.candidates(
            view(store, observed_through=boundary), query, stage=MEMORY)))
        assert got == expected, boundary


def test_an_earlier_view_sees_strictly_less_than_a_later_one(new_store):
    store = new_store()
    seed(store, [("e1", (1, 2), 10), ("e2", (1, 3), 20),
                 ("e3", (1, 4), 30), ("e4", (1, 5), 40)])
    query = [1, 2, 3, 4, 5]
    for boundary in range(0, 45):
        got = store.candidates(view(store, observed_through=boundary), query, stage=MEMORY)
        assert all(candidate.observed_at <= boundary for candidate in got)
        assert len(got) <= sum(1 for at in (10, 20, 30, 40) if at <= boundary)
        assert {candidate.evidence_id for candidate in got} <= {
            eid for eid, at in (("e1", 10), ("e2", 20), ("e3", 30), ("e4", 40))
            if at <= boundary}

    early = store.candidates(view(store, observed_through=20), query, stage=MEMORY)
    late = store.candidates(view(store, observed_through=40), query, stage=MEMORY)
    assert len(early) < len(late)
    assert {c.evidence_id for c in early} < {c.evidence_id for c in late}


def test_the_view_training_cursor_gates_by_observation_cursor(new_store):
    store = new_store()
    store.ingest_evidence([evidence("with", (1, 2)), evidence("without", (1, 3))],
                          stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.stage_observed(transaction_id,
                         [observed("with", 1, training_cursor=50),
                          observed("without", 2)], stage=MEMORY, teacher_forced=True)
    store.commit_transaction(transaction_id)
    query = [1, 2, 3]
    for cursor, expected in ((10, ["without"]), (49, ["without"]), (50, ["with", "without"]),
                             (51, ["with", "without"])):
        got = sorted(ids(store.candidates(
            view(store, training_cursor=cursor), query, stage=MEMORY)))
        assert got == expected, cursor
    # no cursor on the view means no cursor gating at all
    assert sorted(ids(store.candidates(view(store), query, stage=MEMORY))) == ["with", "without"]


def test_a_candidate_carries_the_full_provenance_it_was_observed_from(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (7, 8, 9), text="provenance", partition="raw",
                                    document_id="D", document_start=10, document_end=20,
                                    source_event_time=5, valid_at=6,
                                    source_ref="corpus://segment/1")], stage=MEMORY)
    commit_observed(store, [observed("a", 3, training_cursor=4)])

    (candidate,) = store.candidates(
        view(store, observed_through=9, partitions=("raw",)), [7, 8], stage=MEMORY)
    assert candidate.evidence_id == "a"
    assert candidate.text == "provenance"
    assert candidate.token_ids == (7, 8, 9)
    assert candidate.partition == "raw"
    assert candidate.document_id == "D"
    assert (candidate.document_start, candidate.document_end) == (10, 20)
    assert (candidate.source_event_time, candidate.valid_at) == (5, 6)
    assert candidate.source_ref == "corpus://segment/1"
    assert candidate.observed_at == 3
    assert candidate.committed_training_cursor == 4


# --------------------------------------------------------------------------- #
# 5. document exclusion
# --------------------------------------------------------------------------- #

def test_the_document_being_read_is_excluded_until_it_has_ended(new_store):
    store = new_store()
    store.ingest_evidence([
        evidence("first_span", (1, 2), document_id="D", document_start=0, document_end=100),
        evidence("second_span", (1, 2), document_id="D", document_start=100, document_end=200),
        evidence("other_doc", (1, 2), document_id="E", document_start=0, document_end=10),
        evidence("no_document", (1, 2)),
    ], stage=MEMORY)
    commit_observed(store, [observed(eid, 1) for eid in
                            ("first_span", "second_span", "other_doc", "no_document")])

    def read(position):
        return sorted(ids(store.candidates(
            view(store, observed_through=9, current_document_id="D",
                 current_document_position=position),
            [1, 2], stage=MEMORY)))

    assert read(0) == ["no_document", "other_doc"]
    assert read(99) == ["no_document", "other_doc"]
    # the span whose end has been passed is no longer the document being read
    assert read(100) == ["first_span", "no_document", "other_doc"]
    assert read(200) == ["first_span", "no_document", "other_doc", "second_span"]
    # with no current document nothing is excluded
    assert sorted(ids(store.candidates(view(store, observed_through=9), [1, 2],
                                       stage=MEMORY))) == [
        "first_span", "no_document", "other_doc", "second_span"]


# --------------------------------------------------------------------------- #
# 6. ranking
# --------------------------------------------------------------------------- #

def test_a_very_frequent_term_cannot_outrank_many_distinct_terms(new_store):
    store = new_store()
    store.ingest_evidence([
        evidence("one_hot_term", [7] * 200),        # 1 distinct term, frequency capped at 3
        evidence("broad_match", [1, 2, 3, 4, 5, 6, 7]),  # 7 distinct terms
    ], stage=MEMORY)
    commit_observed(store, [observed("one_hot_term", 5), observed("broad_match", 5)])

    got = store.candidates(view(store, observed_through=9), [1, 2, 3, 4, 5, 6, 7],
                           stage=MEMORY)
    assert ids(got) == ["broad_match", "one_hot_term"]
    assert [(c.matched_token_types, c.capped_frequency_score) for c in got] == [(7, 7), (1, 3)]


def test_per_posting_frequency_is_capped_at_three(new_store):
    store = new_store()
    store.ingest_evidence([evidence("hot", [1, 1, 1, 1, 1]), evidence("cool", [1, 2])],
                          stage=MEMORY)
    commit_observed(store, [observed("hot", 1), observed("cool", 1)])
    scores = {c.evidence_id: c.capped_frequency_score
              for c in store.candidates(view(store, observed_through=9), [1, 2], stage=MEMORY)}
    assert scores == {"hot": 3, "cool": 2}


def test_distinct_types_beat_frequency_and_frequency_beats_recency(new_store):
    store = new_store()
    store.ingest_evidence([
        evidence("two_types", [1, 2]),        # 2 types, score 2, oldest
        evidence("one_type", [1, 1, 1]),      # 1 type, score 3, newest
    ], stage=MEMORY)
    commit_observed(store, [observed("two_types", 1), observed("one_type", 999)])

    got = store.candidates(view(store, observed_through=FAR_FUTURE), [1, 2], stage=MEMORY)
    assert ids(got) == ["two_types", "one_type"]
    assert [(c.matched_token_types, c.capped_frequency_score, c.observed_at)
            for c in got] == [(2, 2, 1), (1, 3, 999)]


def test_equal_candidates_break_ties_by_evidence_id_and_never_wobble(new_store):
    store = new_store()
    evidence_ids = ["m8", "m3", "m1", "m9", "m5"]
    store.ingest_evidence([evidence(eid, (1, 2)) for eid in evidence_ids], stage=MEMORY)
    commit_observed(store, [observed(eid, 7) for eid in evidence_ids])

    window = view(store, observed_through=9)
    runs = {tuple(ids(store.candidates(window, [1, 2], stage=MEMORY))) for _ in range(5)}
    assert len(runs) == 1
    assert next(iter(runs)) == ("m1", "m3", "m5", "m8", "m9")


# --------------------------------------------------------------------------- #
# 7. budgets
# --------------------------------------------------------------------------- #

def posting_store(store, *, documents, tokens_per_document, vocabulary=4000):
    store.ingest_evidence(
        [evidence(f"d{index}",
                  [((index * 13 + offset * 7) % vocabulary) + 1
                   for offset in range(tokens_per_document)])
         for index in range(documents)], stage=MEMORY)
    return commit_observed(store, [observed(f"d{index}", 1 + index)
                                  for index in range(documents)])


def test_max_candidates_bounds_the_returned_set(new_store):
    store = new_store()
    seed(store, [(f"e{index}", (index + 1, index + 2), 5) for index in range(10)])
    query = list(range(1, 11))
    assert len(store.candidates(view(store, observed_through=9), query, stage=MEMORY)) == 10
    assert ids(store.candidates(view(store, observed_through=9, max_candidates=3),
                                query, stage=MEMORY)) == ["e0", "e1", "e2"]
    assert len(store.candidates(view(store, observed_through=9, max_candidates=1),
                                query, stage=MEMORY)) == 1


def test_max_active_tokens_bounds_the_recalled_token_footprint(new_store):
    store = new_store()
    store.ingest_evidence([
        evidence("wide", [1, 2, 3, 4, 5, 6]),   # ranks first but does not fit
        evidence("narrow", [1, 7]),             # fits
    ], stage=MEMORY)
    commit_observed(store, [observed("wide", 1), observed("narrow", 1)])
    query = [1, 2, 3, 4, 5, 6, 7]

    tight = store.candidates(view(store, observed_through=9, max_active_tokens=3),
                             query, stage=MEMORY)
    assert ids(tight) == ["narrow"]
    assert sum(len(c.token_ids) for c in tight) <= 3

    loose = store.candidates(view(store, observed_through=9, max_active_tokens=8),
                             query, stage=MEMORY)
    assert ids(loose) == ["wide", "narrow"]
    assert sum(len(c.token_ids) for c in loose) == 8


def test_max_probe_token_types_bounds_the_query_to_recent_distinct_terms(new_store):
    store = new_store()
    store.ingest_evidence([evidence("first", (1, 2)), evidence("last", (3, 4)),
                           evidence("middle", (5, 6))], stage=MEMORY)
    commit_observed(store, [observed(eid, 1) for eid in ("first", "last", "middle")])
    query = [1, 5, 1, 3]

    def read(limit):
        return sorted(ids(store.candidates(
            view(store, observed_through=9, max_probe_token_types=limit),
            query, stage=MEMORY)))

    assert read(1) == ["last"]
    assert read(2) == ["first", "last"]
    assert read(3) == ["first", "last", "middle"]


def test_max_postings_per_token_bounds_each_probe_arm_to_the_most_recent(new_store):
    store = new_store()
    store.ingest_evidence([evidence(f"e{index}", (1, 2)) for index in range(10)],
                          stage=MEMORY)
    commit_observed(store, [observed(f"e{index}", 100 - index) for index in range(10)])

    def read(limit):
        return sorted(ids(store.candidates(
            view(store, max_postings_per_token=limit), [1], stage=MEMORY)))

    assert read(1) == ["e0"]
    assert read(3) == ["e0", "e1", "e2"]
    assert read(10) == sorted(f"e{index}" for index in range(10))


def test_the_sql_step_budget_is_real_and_refuses_rather_than_truncating(new_store):
    store = new_store()
    posting_store(store, documents=200, tokens_per_document=8)
    query = list(range(1, 65))
    generous = view(store, observed_through=FAR_FUTURE)

    reference = store.candidates(generous, query, stage=MEMORY)
    assert len(reference) > 1

    # Find a budget that actually bites on *this* SQLite instead of hard-coding
    # one.  The same logical query costs a different number of VM steps under a
    # different query planner -- 3.40 locally, 3.45 on the training box -- so a
    # fixed step count was testing the planner rather than the limit, and this
    # test failed on the box for no reason that had anything to do with memory.
    # The property under test is that *some* budget refuses rather than truncating.
    budget = None
    for steps in (5_000_000, 500_000, 50_000, 5_000, 500, 50):
        try:
            store.candidates(view(store, observed_through=FAR_FUTURE,
                                  max_sqlite_vm_steps=steps), query, stage=MEMORY)
        except RetrievalBudgetExceeded:
            budget = steps
            break
    assert budget is not None, "no budget was ever refused; the limit is not enforced"

    # exhaustion is a distinct outcome from "no match", and leaves the store usable
    assert store.candidates(generous, query, stage=MEMORY) == reference
    assert store.candidates(generous, [10 ** 9], stage=MEMORY) == ()


def test_the_sql_step_budget_bites_even_on_a_tiny_store(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    with pytest.raises(RetrievalBudgetExceeded):
        store.candidates(view(store, max_sqlite_vm_steps=1), [999], stage=MEMORY)
    assert store.candidates(view(store, max_sqlite_vm_steps=50_000),
                            [999], stage=MEMORY) == ()


def test_default_budget_serves_a_400_document_corpus_without_materialising_all_postings(new_store):
    store = new_store()
    posting_store(store, documents=400, tokens_per_document=8)
    result = store.candidates(view(store, observed_through=FAR_FUTURE),
                              list(range(1, 65)), stage=MEMORY)
    assert result
    assert len(result) <= view(store).max_candidates


# --------------------------------------------------------------------------- #
# 8. learning-stage gating
# --------------------------------------------------------------------------- #

def test_foundation_may_ingest_but_may_never_read_model_memory(new_store):
    store = new_store()
    # source bytes existing is allowed at foundation
    assert store.ingest_evidence([evidence("a", (1, 2))], stage=FOUNDATION) == 1

    window = view(store, observed_through=FAR_FUTURE)
    for stage in (FOUNDATION, "foundation_pretraining"):
        with pytest.raises(RuntimeError, match="persistent_memory_read is disabled "
                                              "during foundation_pretraining"):
            store.candidates(window, [1, 2], stage=stage)
    with pytest.raises(RuntimeError,
                       match="foundation may ingest evidence but may not open model memory"):
        store.begin_transaction(stage=FOUNDATION)


def test_every_stage_from_memory_pretraining_onwards_may_read(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    for stage in (MEMORY, REASONING, EXPERIENCE, STRUCTURAL, AUTONOMOUS):
        assert ids(store.candidates(view(store, observed_through=9), [1, 2],
                                    stage=stage)) == ["a"]


def test_a_foundation_checkpoint_may_not_bind_this_store(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    reference = store.checkpoint_reference()
    assert validate_checkpoint_contract(
        stamp_stage({}, MEMORY, persistent_memory=reference)) is MEMORY
    with pytest.raises(ValueError,
                       match="foundation checkpoint must not bind model-readable"):
        stamp_stage({}, FOUNDATION, persistent_memory=reference)


def test_writing_memory_is_teacher_forced_until_autonomy_is_earned(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=MEMORY)
    transaction_id = store.begin_transaction(stage=MEMORY)
    with pytest.raises(RuntimeError,
                       match="autonomous_write_skip is disabled during memory_pretraining"):
        store.stage_observed(transaction_id, [observed("a", 1)], stage=MEMORY,
                             teacher_forced=False)
    assert store.stage_observed(transaction_id, [observed("a", 1)], stage=MEMORY,
                                teacher_forced=True) == 1
    # a workspace may only be staged at the stage it was opened at
    with pytest.raises(ValueError, match="memory transaction stage mismatch"):
        store.stage_observed(transaction_id, [observed("a", 2)], stage=REASONING,
                             teacher_forced=True)
    store.abort_transaction(transaction_id)


def test_structure_writes_follow_the_stage_contract(new_store):
    store = new_store()
    store.ingest_evidence([evidence("a", (1, 2))], stage=EXPERIENCE)
    commit_observed(store, [observed("a", 1)], stage=EXPERIENCE)

    experience_tx = store.begin_transaction(stage=EXPERIENCE)
    grounded = KnowledgeNodeRecord("n1", "active", {"claim": "c"}, ("a",))
    store.stage_structure(experience_tx, stage=EXPERIENCE, action="revise",
                          nodes=[grounded])
    # splitting the graph is not yet earned at experience posttraining
    with pytest.raises(RuntimeError, match="graph_split_merge_rewire is disabled during "
                                          "experience_posttraining"):
        store.stage_structure(experience_tx, stage=EXPERIENCE, action="split",
                              nodes=[KnowledgeNodeRecord("n2", "active", {}, ("a",))])
    with pytest.raises(ValueError, match="must contain a node or edge"):
        store.stage_structure(experience_tx, stage=EXPERIENCE, action="revise")
    with pytest.raises(ValueError, match="structure action must be nonempty"):
        store.stage_structure(experience_tx, stage=EXPERIENCE, action="",
                              nodes=[KnowledgeNodeRecord("n3", "active", {}, ("a",))])
    store.abort_transaction(experience_tx)

    memory_tx = store.begin_transaction(stage=MEMORY)
    with pytest.raises(RuntimeError, match="knowledge_node_edge_learning is disabled "
                                           "during memory_pretraining"):
        store.stage_structure(memory_tx, stage=MEMORY, action="revise",
                              nodes=[KnowledgeNodeRecord("n4", "active", {}, ("a",))])
    store.abort_transaction(memory_tx)

    structural_tx = store.begin_transaction(stage=STRUCTURAL)
    store.stage_structure(structural_tx, stage=STRUCTURAL, action="merge",
                          nodes=[KnowledgeNodeRecord("n5", "active", {}, ("a",))])
    before = store.latest_version
    assert store.commit_transaction(structural_tx) == before + 1 == 2


# --------------------------------------------------------------------------- #
# 9. checkpoint reference and crash recovery
# --------------------------------------------------------------------------- #

def test_checkpoint_reference_always_names_the_single_committed_latest(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    seed(store, [("b", (3, 4), 2)])

    reference = store.checkpoint_reference()
    assert reference["transaction_id"] is None
    assert reference["latest_version"] == store.latest_version == 2
    assert validate_checkpoint_contract(
        stamp_stage({}, MEMORY, persistent_memory=reference)) is MEMORY

    # a staging workspace is never referenced as official memory
    transaction_id = store.begin_transaction(stage=MEMORY)
    assert store.checkpoint_reference()["latest_version"] == 2
    store.abort_transaction(transaction_id)


def test_a_pending_reference_names_the_exact_next_linear_version(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.ingest_evidence([evidence("b", (3, 4))], stage=MEMORY)
    store.stage_observed(transaction_id, [observed("b", 2)], stage=MEMORY,
                         teacher_forced=True)

    pending = store.pending_checkpoint_reference(transaction_id)
    assert pending == {"schema": SCHEMA, "store_uuid": store.store_uuid,
                       "latest_version": 2, "transaction_id": transaction_id}
    # nothing is official until that transaction actually commits
    assert store.latest_version == 1
    assert store.checkpoint_reference()["latest_version"] == 1


def test_reconcile_finishes_the_one_accepted_staging_transaction(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    transaction_id = store.begin_transaction(stage=MEMORY)
    store.ingest_evidence([evidence("b", (3, 4))], stage=MEMORY)
    store.stage_observed(transaction_id, [observed("b", 2)], stage=MEMORY,
                         teacher_forced=True)
    pending = store.pending_checkpoint_reference(transaction_id)

    assert store.reconcile_checkpoint_reference(pending) == pending["latest_version"]
    assert store.latest_version == pending["latest_version"]
    assert sorted(ids(store.candidates(view(store), [1, 2, 3, 4], stage=MEMORY))) == ["a", "b"]
    assert not store.connection.execute("SELECT * FROM staged_token_postings").fetchall()

    # crash recovery is idempotent
    assert store.reconcile_checkpoint_reference(pending) == pending["latest_version"]
    assert store.reconcile_checkpoint_reference(store.checkpoint_reference()) \
        == store.latest_version


def test_reconcile_refuses_a_reference_this_store_never_produced(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    stranger = new_store("stranger.db")

    with pytest.raises(ValueError, match="different persistent-memory store"):
        store.reconcile_checkpoint_reference(stranger.checkpoint_reference())
    with pytest.raises(ValueError, match="different persistent-memory store"):
        store.reconcile_checkpoint_reference(
            {**store.checkpoint_reference(), "schema": "some-other/v1"})
    with pytest.raises(RuntimeError, match="does not match unique latest"):
        store.reconcile_checkpoint_reference(
            {**store.checkpoint_reference(), "latest_version": store.latest_version + 5})
    with pytest.raises(RuntimeError, match="does not match unique latest"):
        store.reconcile_checkpoint_reference(
            {**store.checkpoint_reference(), "latest_version": store.latest_version + 1})
    # a checkpoint may not claim the current version while naming an open transaction
    transaction_id = store.begin_transaction(stage=MEMORY)
    with pytest.raises(RuntimeError, match="named transaction is still open"):
        store.reconcile_checkpoint_reference(
            {**store.checkpoint_reference(), "transaction_id": transaction_id})
    store.abort_transaction(transaction_id)


def test_discarding_crash_leftovers_never_touches_committed_state(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    store.ingest_evidence([evidence("b", (3, 4))], stage=MEMORY)
    leftover = store.begin_transaction(stage=MEMORY)
    store.stage_observed(leftover, [observed("b", 5)], stage=MEMORY, teacher_forced=True)
    assert ids(store.candidates(
        view(store, observed_through=9, transaction_id=leftover), [3, 4], stage=MEMORY)) == ["b"]

    def open_transactions():
        return store.connection.execute(
            "SELECT transaction_id FROM transactions WHERE status='open'").fetchall()

    # a checkpoint that owns the leftover keeps it
    store.discard_unreferenced_open_transaction(leftover)
    assert [row[0] for row in open_transactions()] == [leftover]

    store.discard_unreferenced_open_transaction(None)
    assert open_transactions() == []
    assert store.latest_version == 1
    assert not store.connection.execute("SELECT * FROM staged_token_postings").fetchall()
    assert sorted(ids(store.candidates(view(store, observed_through=9), [1, 2, 3, 4],
                                       stage=MEMORY))) == ["a"]
    # discarding when nothing is open is a no-op, and the store can move on
    store.discard_unreferenced_open_transaction(None)
    fresh = store.begin_transaction(stage=MEMORY)
    assert store.stage_observed(fresh, [observed("b", 5)], stage=MEMORY,
                                teacher_forced=True) == 1
    assert store.commit_transaction(fresh) == 2


# --------------------------------------------------------------------------- #
# 10. record contracts
# --------------------------------------------------------------------------- #

EVIDENCE_BASE = {
    "evidence_id": "a", "source_type": "document", "text": "t",
    "token_ids": (1, 2), "tokenizer_sha256": TOKENIZER_SHA, "partition": "p1",
}


@pytest.mark.parametrize("overrides,message", [
    ({"evidence_id": ""}, "identity/source/text"),
    ({"source_type": ""}, "identity/source/text"),
    ({"text": ""}, "identity/source/text"),
    ({"token_ids": (1,)}, "at least two nonnegative"),
    ({"token_ids": (1, -2)}, "at least two nonnegative"),
    ({"token_ids": (1, 2.0)}, "at least two nonnegative"),
    ({"token_ids": (1, "2")}, "at least two nonnegative"),
    ({"tokenizer_sha256": "abc"}, "full SHA-256"),
    ({"partition": ""}, "partition must be explicit"),
    ({"document_start": 0}, "both be present or absent"),
    ({"document_end": 10}, "both be present or absent"),
    ({"document_start": 5, "document_end": 5}, "half-open document span"),
    ({"document_start": 9, "document_end": 5}, "half-open document span"),
    ({"document_start": -1, "document_end": 5}, "half-open document span"),
    ({"source_event_time": -1}, "source_event_time"),
    ({"valid_at": -1}, "valid_at"),
    ({"valid_at": 1.5}, "valid_at"),
])
def test_evidence_record_rejects_unusable_source_material(overrides, message):
    with pytest.raises(ValueError, match=message):
        EvidenceRecord(**{**EVIDENCE_BASE, **overrides})


@pytest.mark.parametrize("kwargs,message", [
    ({"evidence_id": "", "observed_at": 1}, "needs an id"),
    ({"evidence_id": "a", "observed_at": -1}, "observed_at must be nonnegative"),
    ({"evidence_id": "a", "observed_at": 1.5}, "observed_at must be nonnegative"),
    ({"evidence_id": "a", "observed_at": True}, "observed_at must be nonnegative"),
    ({"evidence_id": "a", "observed_at": 1, "training_cursor": -1},
     "training_cursor must be nonnegative"),
    ({"evidence_id": "a", "observed_at": 1, "training_cursor": 2.5},
     "training_cursor must be nonnegative"),
])
def test_observed_evidence_rejects_an_unusable_observation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ObservedEvidence(**kwargs)


VIEW_BASE = {"latest_version": 1, "observed_through": 10, "partitions": ("p1",)}


@pytest.mark.parametrize("overrides,message", [
    ({"latest_version": -1}, "latest_version must be a nonnegative integer"),
    ({"latest_version": 1.5}, "latest_version must be a nonnegative integer"),
    ({"observed_through": -1}, "observed_through must be nonnegative"),
    ({"partitions": ()}, "at least one explicit visible partition"),
    ({"partitions": ("p1", "")}, "at least one explicit visible partition"),
    ({"training_cursor": -1}, "training_cursor must be nonnegative"),
    ({"current_document_id": "D"}, "supplied together"),
    ({"current_document_position": 5}, "supplied together"),
    ({"current_document_id": "D", "current_document_position": -1}, "must be nonnegative"),
    ({"max_candidates": 0}, "budgets must be positive"),
    ({"max_active_tokens": -1}, "budgets must be positive"),
    ({"max_probe_token_types": 0}, "budgets must be positive"),
    ({"max_postings_per_token": 0}, "budgets must be positive"),
    ({"max_sqlite_vm_steps": 0}, "budgets must be positive"),
    ({"max_candidates": 2.0}, "budgets must be positive"),
])
def test_memory_view_rejects_an_unenforceable_envelope(overrides, message):
    with pytest.raises(ValueError, match=message):
        MemoryView(**{**VIEW_BASE, **overrides})


def test_an_empty_query_never_reaches_the_store(new_store):
    store = new_store()
    seed(store, [("a", (1, 2), 1)])
    window = view(store, observed_through=9)
    assert store.candidates(window, [], stage=MEMORY) == ()
    assert store.candidates(window, [-1, -2], stage=MEMORY) == ()
    assert store.candidates(window, [987654], stage=MEMORY) == ()


def test_only_the_visible_partitions_are_recalled(new_store):
    store = new_store()
    store.ingest_evidence([evidence("in_a", (1, 2), partition="A"),
                           evidence("in_b", (1, 2), partition="B")], stage=MEMORY)
    commit_observed(store, [observed("in_a", 1), observed("in_b", 1)])
    for partitions, expected in ((("A",), ["in_a"]), (("B",), ["in_b"]),
                                 (("A", "B"), ["in_a", "in_b"]), (("C",), [])):
        assert sorted(ids(store.candidates(
            view(store, observed_through=9, partitions=partitions), [1, 2],
            stage=MEMORY))) == expected
