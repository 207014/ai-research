"""ActiveMemoryView is a dormant working set over one monotonic memory.

The view is explicitly NOT a second memory store: it holds a small, bounded set of
the SOURCE candidates that `PersistentMemoryStore.candidates()` already returned,
and its latent K/V are rebuilt from those sources by the current F on demand.
These tests pin the budgets, the unique-latest-version binding, the invalidation
rules (version decrease, representation change, task-scope change), the
source-backed nature of the working set, and the stage gate.
"""
import pytest
import torch

from brain3.active_memory import ActiveMemoryView, RepresentationIdentity
from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.learning_stages import LearningStage
from brain3.memory_interface import contextual_candidate_bank
from brain3.persistent_memory import (EvidenceRecord, MemoryCandidate, MemoryView,
                                      ObservedEvidence, PersistentMemoryStore)

MEMORY = LearningStage.MEMORY_PRETRAINING
FOUNDATION = LearningStage.FOUNDATION_PRETRAINING
TOKENIZER_SHA = "a" * 64
FINGERPRINT = "fp-step-1"
REPRESENTATION = RepresentationIdentity(FINGERPRINT, TOKENIZER_SHA, 8)


def tiny() -> Brain3BlockLM:
    torch.manual_seed(123)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                       dilations=(1, 2), ticks=2, n_anchors=4))


def candidate(evidence_id: str, token_ids) -> MemoryCandidate:
    return MemoryCandidate(
        evidence_id=evidence_id, observed_at=1, committed_training_cursor=1,
        source_type="note", text="", token_ids=tuple(int(t) for t in token_ids),
        partition="synthetic", document_id=None, document_start=None, document_end=None,
        source_event_time=None, valid_at=None, source_ref=None,
        matched_token_types=1, capped_frequency_score=1)


ZH_TEXT = ("北京是中国的首都。", "上海是最大的城市。", "长江是中国第一长河。",
           "黄河是中华文明的摇篮。", "今天北京多云转晴。", "上海外滩的夜景很美。",
           "长江大桥已经通车。", "北京大学的图书馆很大。")


def _records(count):
    """`count` distinct source records whose token ids repeat common tokens."""
    pool = ((5, 9, 4, 4, 7, 12), (8, 4, 4, 1, 30), (13, 4, 21, 4, 3),
            (17, 4, 9, 4, 25), (2, 9, 33, 9, 5), (8, 4, 21, 6),
            (13, 21, 4, 4, 3), (2, 9, 4, 17, 5))
    return tuple(
        EvidenceRecord(
            evidence_id=f"zh-{index}", source_type="note", text=ZH_TEXT[index],
            token_ids=pool[index % len(pool)], tokenizer_sha256=TOKENIZER_SHA,
            partition="synthetic", document_id=f"d{index}", document_start=0,
            document_end=len(ZH_TEXT[index]), source_event_time=100 + index,
            valid_at=100 + index)
        for index in range(count)
    )


def _seed(path, *, commits: int):
    store = PersistentMemoryStore(path, create=True)
    store.ingest_evidence(_records(commits + 1), stage=FOUNDATION)
    for cursor in range(commits):
        tx = store.begin_transaction(stage=MEMORY)
        store.stage_observed(
            tx, [ObservedEvidence(f"zh-{cursor}", 100 + cursor, cursor)],
            stage=MEMORY, teacher_forced=True)
        store.commit_transaction(tx, training_cursor=cursor)
    return store


@pytest.fixture
def store(tmp_path):
    handle = _seed(tmp_path / "memory.sqlite", commits=3)
    yield handle
    handle.close()


@pytest.fixture
def store_view(store):
    return MemoryView(latest_version=store.latest_version, observed_through=10_000,
                      partitions=("synthetic",))


def _bound(store, *, representation=REPRESENTATION, task_scope="math"):
    view = ActiveMemoryView(max_records=8, max_tokens=256)
    view.synchronize(store, memory_version=store.latest_version,
                     representation=representation, task_scope=task_scope)
    return view


# --------------------------------------------------------------------------
# representation identity
# --------------------------------------------------------------------------

def test_representation_identity_must_be_complete():
    with pytest.raises(ValueError, match="representation identity"):
        RepresentationIdentity("", TOKENIZER_SHA, 8)
    with pytest.raises(ValueError, match="representation identity"):
        RepresentationIdentity(FINGERPRINT, "a" * 63, 8)
    with pytest.raises(ValueError, match="representation identity"):
        RepresentationIdentity(FINGERPRINT, TOKENIZER_SHA, 0)
    identity = RepresentationIdentity(FINGERPRINT, TOKENIZER_SHA, 8)
    assert identity.dim == 8 and identity.model_fingerprint == FINGERPRINT


# --------------------------------------------------------------------------
# budgets
# --------------------------------------------------------------------------

def test_budgets_must_be_positive():
    with pytest.raises(ValueError, match="budgets must be positive"):
        ActiveMemoryView(max_records=0, max_tokens=8)
    with pytest.raises(ValueError, match="budgets must be positive"):
        ActiveMemoryView(max_records=8, max_tokens=0)
    with pytest.raises(ValueError, match="budgets must be positive"):
        ActiveMemoryView(max_records=-1, max_tokens=-1)
    view = ActiveMemoryView(max_records=2, max_tokens=6)
    assert (view.max_records, view.max_tokens) == (2, 6)


def test_the_retained_working_set_respects_the_record_budget():
    view = ActiveMemoryView(max_records=2, max_tokens=4096)
    view.remember([candidate(f"e{i}", (5, 9, 11)) for i in range(5)], stage=MEMORY)
    assert len(view.evidence_ids) == 2
    assert view.evidence_ids == ("e0", "e1")


def test_the_retained_working_set_respects_the_token_budget():
    view = ActiveMemoryView(max_records=16, max_tokens=6)
    view.remember([candidate("a", (5, 9, 11)), candidate("b", (13, 17, 4)),
                   candidate("c", (7, 8))], stage=MEMORY)
    assert view.evidence_ids == ("a", "b")
    assert view.token_count == 6


def test_a_candidate_larger_than_the_whole_token_budget_is_dropped():
    view = ActiveMemoryView(max_records=16, max_tokens=4)
    view.remember([candidate("huge", (5, 9, 11, 13, 17)), candidate("small", (3, 4))],
                  stage=MEMORY)
    assert view.evidence_ids == ("small",)
    assert view.token_count == 2


# --------------------------------------------------------------------------
# binding to the unique latest version
# --------------------------------------------------------------------------

def test_synchronize_binds_only_the_unique_latest_version(store):
    view = ActiveMemoryView()
    with pytest.raises(RuntimeError, match="unique latest memory version"):
        view.synchronize(store, memory_version=store.latest_version - 1,
                         representation=REPRESENTATION)
    with pytest.raises(RuntimeError, match="unique latest memory version"):
        view.synchronize(store, memory_version=store.latest_version + 1,
                         representation=REPRESENTATION)
    # The rejected binds left nothing behind.
    assert view.memory_version is None and view.evidence_ids == ()
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION)
    assert view.memory_version == store.latest_version


def test_a_monotonic_increase_retains_the_current_recalled_sources(store, store_view):
    view = _bound(store)
    candidates = store.candidates(store_view, (4, 3, 9), stage=MEMORY)
    view.remember(candidates, stage=MEMORY)
    retained = view.evidence_ids
    assert retained

    tx = store.begin_transaction(stage=MEMORY)
    store.stage_observed(tx, [ObservedEvidence("zh-3", 999, 9)], stage=MEMORY,
                         teacher_forced=True)
    version = store.commit_transaction(tx, training_cursor=9)
    assert version == store.latest_version > view.memory_version
    view.synchronize(store, memory_version=version, representation=REPRESENTATION,
                     task_scope="math")
    assert view.memory_version == version
    assert view.evidence_ids == retained


def test_re_synchronizing_the_same_version_keeps_the_working_set(store, store_view):
    view = _bound(store)
    view.remember(store.candidates(store_view, (4, 3, 9), stage=MEMORY), stage=MEMORY)
    retained = view.evidence_ids
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION, task_scope="math")
    assert view.evidence_ids == retained


def test_a_version_decrease_is_not_a_normal_event_and_invalidates(tmp_path):
    """A monotonic store never decreases; binding backwards is the abnormal case.

    `synchronize` accepts only the store's unique latest version, so the decrease
    branch is reached when a view outlives the memory it was bound to (a store
    that regressed, or a different/older store). `store.is_linear_extension` is the
    mechanism that expresses this, and it must reject a lower version.
    """
    newer = _seed(tmp_path / "newer.sqlite", commits=2)
    older = _seed(tmp_path / "older.sqlite", commits=1)
    view = ActiveMemoryView(max_records=8, max_tokens=256)
    view.synchronize(newer, memory_version=newer.latest_version,
                     representation=REPRESENTATION, task_scope="math")
    view.remember([candidate("a", (5, 9, 11)), candidate("b", (13, 17))], stage=MEMORY)
    assert view.evidence_ids == ("a", "b")

    # The mechanism itself: monotonic order is the whole accepted-history test.
    assert newer.is_linear_extension(1, 2) is True
    assert newer.is_linear_extension(2, 2) is True
    assert newer.is_linear_extension(2, 1) is False

    view.synchronize(older, memory_version=older.latest_version,
                     representation=REPRESENTATION, task_scope="math")
    assert view.evidence_ids == ()
    assert view.memory_version == older.latest_version
    newer.close()
    older.close()


# --------------------------------------------------------------------------
# invalidation by representation and task scope
# --------------------------------------------------------------------------

@pytest.mark.parametrize("replacement", [
    RepresentationIdentity("fp-step-2", TOKENIZER_SHA, 8),          # new weights
    RepresentationIdentity(FINGERPRINT, "b" * 64, 8),              # new tokenizer
    RepresentationIdentity(FINGERPRINT, TOKENIZER_SHA, 16),         # new width
])
def test_a_representation_change_invalidates_the_working_set(store, store_view,
                                                             replacement):
    view = _bound(store)
    view.remember(store.candidates(store_view, (4, 3, 9), stage=MEMORY), stage=MEMORY)
    assert view.evidence_ids
    view.synchronize(store, memory_version=store.latest_version,
                     representation=replacement, task_scope="math")
    assert view.evidence_ids == ()
    assert view.representation == replacement


def test_a_task_scope_change_invalidates_the_working_set(store, store_view):
    view = _bound(store, task_scope="math")
    view.remember(store.candidates(store_view, (4, 3, 9), stage=MEMORY), stage=MEMORY)
    assert view.evidence_ids
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION, task_scope="history")
    assert view.evidence_ids == ()
    assert view.task_scope == "history"


def test_an_unscoped_task_keeps_a_scoped_working_set(store, store_view):
    """`task_scope=None` means "no task constraint", not "a different task".

    The compatibility rule is `self.task_scope is None or task_scope is None or
    equal`, so a generic runtime that never declares a scope keeps whatever the
    task-scoped owner recalled. Reported rather than changed: reading this the
    other way would silently discard recalled sources on every unscoped call.
    """
    view = _bound(store, task_scope="math")
    view.remember(store.candidates(store_view, (4, 3, 9), stage=MEMORY), stage=MEMORY)
    retained = view.evidence_ids
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION, task_scope=None)
    assert view.evidence_ids == retained
    assert view.task_scope is None


def test_the_first_bind_declares_version_representation_and_task(store):
    view = ActiveMemoryView()
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION, task_scope="math")
    assert view.memory_version == store.latest_version
    assert view.representation == REPRESENTATION
    assert view.task_scope == "math"


# --------------------------------------------------------------------------
# the working set is source backed, not a parallel copy of durable truth
# --------------------------------------------------------------------------

def test_the_view_holds_no_latent_state_of_its_own(store, store_view):
    core = tiny()
    view = _bound(store)
    view.remember(store.candidates(store_view, (4, 3, 9), stage=MEMORY), stage=MEMORY)
    # Everything the view stores is durable source material, never a cached K/V.
    assert not any(torch.is_tensor(value) for value in vars(view).values())
    candidates = store.candidates(store_view, (4, 3, 9), stage=MEMORY)
    assert view.evidence_ids == tuple(c.evidence_id for c in candidates)
    assert view.token_count == sum(len(c.token_ids) for c in candidates)


def test_latent_kv_are_rebuilt_from_the_sources_with_the_current_f(store, store_view):
    core = tiny()
    candidates = store.candidates(store_view, (4, 3, 9), stage=MEMORY)
    view = _bound(store)
    view.remember(candidates, stage=MEMORY)

    built = view.build_bank(core, stage=MEMORY)
    direct = contextual_candidate_bank(core, candidates, stage=MEMORY)
    assert torch.equal(built.keys, direct.keys)
    assert torch.equal(built.values, direct.values)

    # A cache would survive F; a rebuild follows the current F. The encoder is
    # positively homogeneous (zero-initialised biases) and `_address` normalises,
    # so the perturbation has to change a direction, not just a scale.
    with torch.no_grad():
        core.encoder.embedding.weight.add_(0.05)
    rebuilt = view.build_bank(core, stage=MEMORY)
    assert not torch.allclose(rebuilt.keys, built.keys, atol=1e-6)
    assert not torch.allclose(rebuilt.values, built.values, atol=1e-6)
    # Rebuilding changed nothing about the durable sources the view points at.
    assert view.evidence_ids == tuple(c.evidence_id for c in candidates)


def test_build_bank_is_bounded_by_the_working_set(store, store_view):
    core = tiny()
    candidates = store.candidates(store_view, (4, 3, 9), stage=MEMORY)
    bounded = ActiveMemoryView(max_records=1, max_tokens=4096)
    bounded.synchronize(store, memory_version=store.latest_version,
                        representation=REPRESENTATION)
    bounded.remember(candidates, stage=MEMORY)
    retained = candidates[0]
    assert bounded.evidence_ids == (retained.evidence_id,)
    bank = bounded.build_bank(core, stage=MEMORY)
    assert bank.candidate_evidence_ids == (retained.evidence_id,)
    assert bank.transition_evidence_ids == (retained.evidence_id,) * (
        len(retained.token_ids) - 1)
    assert bank.keys.shape[1] == len(retained.token_ids) - 1


def test_an_empty_working_set_builds_no_bank(store):
    core = tiny()
    view = _bound(store)
    assert view.evidence_ids == ()
    assert view.build_bank(core, stage=MEMORY) is None


# --------------------------------------------------------------------------
# the working set surface
# --------------------------------------------------------------------------

def test_remember_prefers_the_fresh_copy_of_a_re_known_source(store, store_view):
    view = _bound(store)
    view.remember([candidate("a", (5, 9, 11))], stage=MEMORY)
    fresh = candidate("a", (13, 17, 4, 9))
    view.remember([fresh], stage=MEMORY)
    assert view.evidence_ids == ("a",)
    assert view.token_count == 4


def test_remember_keeps_previously_recalled_sources_that_still_fit(store, store_view):
    view = _bound(store)
    view.remember([candidate("a", (5, 9, 11))], stage=MEMORY)
    view.remember([candidate("b", (13, 17))], stage=MEMORY)
    assert view.evidence_ids == ("b", "a")


def test_evidence_ids_token_count_and_clear_reflect_the_retained_set(store):
    view = _bound(store)
    view.remember([candidate("a", (5, 9, 11)), candidate("b", (13, 17))], stage=MEMORY)
    assert view.evidence_ids == ("a", "b")
    assert view.token_count == 5

    view.clear()
    assert view.evidence_ids == ()
    assert view.token_count == 0
    # Clearing drops the recalled sources, not the bindings, so the owner can
    # repopulate without re-declaring which memory/model/task it is working on.
    assert view.memory_version is not None
    view.remember([candidate("c", (3, 4))], stage=MEMORY)
    assert view.evidence_ids == ("c",)


def test_snapshot_reports_the_bound_version_representation_and_working_set(store):
    view = ActiveMemoryView(max_records=4, max_tokens=32)
    view.synchronize(store, memory_version=store.latest_version,
                     representation=REPRESENTATION, task_scope="math")
    view.remember([candidate("a", (5, 9))], stage=MEMORY)
    assert view.snapshot() == {
        "memory_version": store.latest_version,
        "representation": {"model_fingerprint": FINGERPRINT,
                           "tokenizer_sha256": TOKENIZER_SHA, "dim": 8},
        "task_scope": "math",
        "evidence_ids": ["a"],
        "max_records": 4,
        "max_tokens": 32,
    }
    assert ActiveMemoryView().snapshot()["representation"] is None


# --------------------------------------------------------------------------
# the stage gate
# --------------------------------------------------------------------------

def test_a_foundation_runtime_may_not_populate_or_read_the_working_set(store,
                                                                       store_view):
    core = tiny()
    view = _bound(store)
    candidates = store.candidates(store_view, (4, 3, 9), stage=MEMORY)
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        view.remember(candidates, stage=FOUNDATION)
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        view.build_bank(core, stage=FOUNDATION)
    assert view.evidence_ids == ()

    view.remember(candidates, stage=MEMORY)
    assert view.build_bank(core, stage=MEMORY) is not None


def test_a_stage_string_is_accepted_wherever_a_stage_enum_is(store, store_view):
    view = _bound(store)
    candidates = store.candidates(store_view, (4, 3, 9), stage="memory_pretraining")
    view.remember(candidates, stage="memory_pretraining")
    assert view.build_bank(tiny(), stage="memory_pretraining") is not None
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        view.remember(candidates, stage="foundation_pretraining")
