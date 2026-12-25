"""The same-F memory interface is the first memory-pretraining representation.

`brain3/memory_interface.py` re-encodes mechanically recalled evidence with the
CURRENT Brain3 F and addresses it with CONTEXTUAL keys, so the identical-token
address collision of the foundation token-identity bank cannot happen here. These
tests pin that mechanism, the shape/provenance contract of the bank, the fact
that the goal query is a delegation and not a fork, and the stage gate that keeps
a foundation checkpoint away from persistent memory.
"""
import inspect

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.learning_stages import LearningStage
from brain3.memory_interface import (ActiveMemoryBank, activate_recall,
                                     compose_local_and_recalled,
                                     contextual_candidate_bank, goal_conditioned_query,
                                     recall)
from brain3.persistent_memory import (EvidenceRecord, MemoryCandidate, MemoryView,
                                      ObservedEvidence, PersistentMemoryStore)

MEMORY = LearningStage.MEMORY_PRETRAINING
FOUNDATION = LearningStage.FOUNDATION_PRETRAINING
STAGES_FROM_MEMORY = (LearningStage.MEMORY_PRETRAINING,
                      LearningStage.REASONING_POSTTRAINING,
                      LearningStage.EXPERIENCE_POSTTRAINING,
                      LearningStage.STRUCTURAL_POSTTRAINING,
                      LearningStage.AUTONOMOUS_LEARNING)
TOKENIZER_SHA = "a" * 64


def tiny() -> Brain3BlockLM:
    torch.manual_seed(123)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                       dilations=(1, 2), ticks=2, n_anchors=4))


def candidate(evidence_id: str, token_ids, *, observed_at: int = 1) -> MemoryCandidate:
    return MemoryCandidate(
        evidence_id=evidence_id, observed_at=observed_at, committed_training_cursor=1,
        source_type="note", text="", token_ids=tuple(int(t) for t in token_ids),
        partition="synthetic", document_id=None, document_start=None, document_end=None,
        source_event_time=None, valid_at=None, source_ref=None,
        matched_token_types=1, capped_frequency_score=1)


def _records():
    return (
        EvidenceRecord(evidence_id="zh-1", source_type="note", text="北京是中国的首都。",
                       token_ids=(5, 9, 4, 4, 7, 12), tokenizer_sha256=TOKENIZER_SHA,
                       partition="synthetic", document_id="d0", document_start=0,
                       document_end=6, source_event_time=100, valid_at=100),
        EvidenceRecord(evidence_id="zh-2", source_type="note", text="上海是最大的城市。",
                       token_ids=(8, 4, 4, 1, 30), tokenizer_sha256=TOKENIZER_SHA,
                       partition="synthetic", document_id="d1", document_start=0,
                       document_end=5, source_event_time=200, valid_at=200),
    )


def _seed(store: PersistentMemoryStore) -> PersistentMemoryStore:
    records = _records()
    # Ingest is a foundation capability; reading the memory back is not.
    store.ingest_evidence(records, stage=FOUNDATION)
    tx = store.begin_transaction(stage=MEMORY)
    store.stage_observed(
        tx, [ObservedEvidence(r.evidence_id, r.source_event_time, 0) for r in records],
        stage=MEMORY, teacher_forced=True)
    store.commit_transaction(tx, training_cursor=0)
    return store


@pytest.fixture
def store(tmp_path):
    handle = _seed(PersistentMemoryStore(tmp_path / "memory.sqlite", create=True))
    yield handle
    handle.close()


@pytest.fixture
def view(store):
    return MemoryView(latest_version=store.latest_version, observed_through=10_000,
                      partitions=("synthetic",))


# --------------------------------------------------------------------------
# ActiveMemoryBank: shape and provenance contract
# --------------------------------------------------------------------------

def test_bank_requires_matching_batch_memory_dim_tensors():
    with pytest.raises(ValueError, match=r"matching \[batch,memory,dim\]"):
        ActiveMemoryBank(keys=torch.zeros(3, 8), values=torch.zeros(3, 8),
                         transition_evidence_ids=("a",), candidate_evidence_ids=("a",))
    with pytest.raises(ValueError, match=r"matching \[batch,memory,dim\]"):
        ActiveMemoryBank(keys=torch.zeros(1, 3, 8), values=torch.zeros(1, 4, 8),
                         transition_evidence_ids=("a", "b", "c"),
                         candidate_evidence_ids=("a",))


def test_bank_supports_one_continuous_subject_only():
    with pytest.raises(ValueError, match="one continuous subject"):
        ActiveMemoryBank(keys=torch.zeros(2, 3, 8), values=torch.zeros(2, 3, 8),
                         transition_evidence_ids=("a", "b", "c"),
                         candidate_evidence_ids=("a",))
    ok = ActiveMemoryBank(keys=torch.zeros(1, 3, 8), values=torch.zeros(1, 3, 8),
                          transition_evidence_ids=("a", "b", "c"),
                          candidate_evidence_ids=("a",))
    assert ok.keys.shape[0] == 1


def test_every_active_transition_needs_evidence_provenance():
    keys = torch.zeros(1, 3, 8)
    with pytest.raises(ValueError, match="needs evidence provenance"):
        ActiveMemoryBank(keys=keys, values=keys, transition_evidence_ids=("a",),
                         candidate_evidence_ids=("a",))
    # Exactly one id per memory slot is accepted.
    ActiveMemoryBank(keys=keys, values=keys,
                     transition_evidence_ids=("a", "b", "c"),
                     candidate_evidence_ids=("a", "b"))


# --------------------------------------------------------------------------
# goal_conditioned_query: a delegation, never a fork
# --------------------------------------------------------------------------

def test_goal_conditioned_query_is_exactly_the_models_own_query():
    core = tiny()
    for tokens in ([3, 7, 9, 11], [5, 5, 5, 5, 5, 5], [2, 3]):
        thought = core.begin_thought(torch.tensor([tokens], dtype=torch.long))
        assert torch.equal(goal_conditioned_query(core, thought),
                           core.memory_goal_query(thought))


def test_goal_conditioned_query_is_context_conditioned_and_read_only():
    core = tiny()
    first = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    second = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    second.state = second.state + 0.5
    before = (first.state.clone(), first.content.clone(), first.query.clone())
    query = goal_conditioned_query(core, first)
    assert query.shape == first.state.shape == (1, core.config.dim)
    assert torch.allclose(query.norm(dim=-1), torch.ones(1), atol=1e-5)
    assert not torch.allclose(query, goal_conditioned_query(core, second), atol=1e-6)
    assert torch.equal(first.state, before[0])
    assert torch.equal(first.content, before[1])
    assert torch.equal(first.query, before[2])


def test_goal_query_takes_no_stage_because_it_reads_no_persistent_memory():
    """`goal_conditioned_query` is deliberately ungated.

    It reads only the live ThoughtState through `Brain3BlockLM.memory_goal_query`
    and can never surface stored evidence, while every entry point that does
    touch the store (`contextual_candidate_bank`, `recall`, `activate_recall`) is
    stage gated. Adding a stage argument would be a public-API change, so the
    ungated shape is pinned here instead of redesigned.
    """
    assert "stage" not in inspect.signature(goal_conditioned_query).parameters


def test_goal_query_rejects_a_thought_that_is_not_a_live_two_dimensional_state():
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    thought.state = thought.state.unsqueeze(0)
    with pytest.raises(ValueError, match=r"\[batch,dim\] live thought"):
        goal_conditioned_query(core, thought)
    broken = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    broken.content = broken.content[:, :4]
    with pytest.raises(ValueError, match=r"\[batch,dim\] live thought"):
        goal_conditioned_query(core, broken)


# --------------------------------------------------------------------------
# contextual_candidate_bank: the whole point of the module
# --------------------------------------------------------------------------

def test_same_token_in_two_contexts_gets_two_different_contextual_keys():
    core = tiny()
    # Token 11 sits at position 2 of both sequences, under different prefixes.
    left = candidate("left", (5, 9, 11, 13, 17, 4))
    right = candidate("right", (21, 22, 11, 13, 17, 4))
    assert left.token_ids[2] == right.token_ids[2] == 11

    bank = contextual_candidate_bank(core, (left, right), stage=MEMORY)
    span = len(left.token_ids) - 1
    assert bank.keys.shape == (1, 2 * span, core.config.dim)
    contextual_left, contextual_right = bank.keys[0, 2], bank.keys[0, span + 2]
    assert not torch.allclose(contextual_left, contextual_right, atol=1e-5)

    # The foundation token-identity bank collapses both occurrences onto one
    # address; that is exactly the collision this module exists to remove.
    identity = core._address(core._apply_growth_gate(core.encoder.embedding(
        torch.tensor([left.token_ids, right.token_ids], dtype=torch.long))))[:, :-1]
    assert torch.equal(identity[0, 2], identity[1, 2])
    assert not torch.allclose(contextual_left, identity[0, 2], atol=1e-5)


def test_the_same_evidence_re_encoded_in_a_new_context_gets_a_new_address():
    core = tiny()
    body = (11, 13, 17)
    first = candidate("e", (5, 9) + body)
    second = candidate("e", (21, 22) + body)
    assert first.token_ids[2:] == second.token_ids[2:] == body

    bank = contextual_candidate_bank(core, (first, second), stage=MEMORY)
    span = len(first.token_ids) - 1
    assert bank.keys.shape == (1, 2 * span, core.config.dim)
    assert not torch.allclose(bank.keys[0, 2], bank.keys[0, span + 2], atol=1e-5)
    # Re-addressing the same source under a new prefix changes the address, it
    # does not produce two identical rows for the same token.
    assert not torch.allclose(bank.keys[0, 3], bank.keys[0, span + 3], atol=1e-5)


def test_repeated_token_inside_one_candidate_also_separates():
    core = tiny()
    repeated = candidate("rep", (7, 11, 3, 11, 5, 11, 13))
    bank = contextual_candidate_bank(core, (repeated,), stage=MEMORY)
    # Token 11 occurs at positions 1, 3 and 5; each occurrence owns one key.
    assert [int(t) for t in repeated.token_ids[1:6:2]] == [11, 11, 11]
    first = bank.keys[0, 1]
    assert not torch.allclose(first, bank.keys[0, 3], atol=1e-5)
    assert not torch.allclose(first, bank.keys[0, 5], atol=1e-5)
    assert not torch.allclose(bank.keys[0, 3], bank.keys[0, 5], atol=1e-5)


def test_values_keep_the_inherited_next_token_identity_semantics():
    core = tiny()
    item = candidate("e", (5, 9, 11, 13))
    bank = contextual_candidate_bank(core, (item,), stage=MEMORY)
    tokens = torch.tensor([item.token_ids], dtype=torch.long)
    expected = core.context_memory.value(
        core._apply_growth_gate(core.encoder.embedding(tokens[:, 1:])))
    # Byte-identical to the foundation local bank's values: K changed, V did not.
    assert torch.equal(bank.values, expected)
    assert torch.equal(core.begin_thought(tokens).values, expected)


def test_contextual_keys_use_the_same_normalized_address_space_as_the_local_bank():
    core = tiny()
    item = candidate("e", (5, 9, 11, 13, 17))
    bank = contextual_candidate_bank(core, (item,), stage=MEMORY)
    tokens = torch.tensor([item.token_ids], dtype=torch.long)
    with torch.no_grad():
        contextual = core.encode_causal_sequence(tokens)[:, :-1]
        expected = core._address(contextual)
    # The unified K keeps the normalised contextual address and adds bounded,
    # unit-norm metadata (observed order/source). It must stay in the same unit
    # address space and differ from the plain address by at most the 0.1 bound.
    assert not torch.equal(bank.keys, expected)
    assert (bank.keys - expected).norm(dim=-1).max() <= 0.2
    assert torch.allclose(
        bank.keys.norm(dim=-1), torch.ones_like(bank.keys.norm(dim=-1)), atol=1e-5)


def test_contextual_keys_change_when_observed_order_changes():
    from dataclasses import replace

    core = tiny()
    item = candidate("e", (5, 9, 11, 13, 17))
    older = contextual_candidate_bank(core, (replace(item, observed_at=100),), stage=MEMORY)
    newer = contextual_candidate_bank(core, (replace(item, observed_at=900),), stage=MEMORY)
    assert not torch.equal(older.keys, newer.keys)


def test_contextual_keys_never_read_the_future():
    core = tiny()
    base = candidate("e", (3, 7, 9, 11, 13))
    edited = candidate("e", (3, 7, 9, 11, 14))
    unchanged = contextual_candidate_bank(core, (base,), stage=MEMORY)
    changed = contextual_candidate_bank(core, (edited,), stage=MEMORY)
    # Keys address positions 0..T-2, and the causal encoder sees only tokens <=
    # that position, so editing the final token cannot move any key.
    assert torch.equal(unchanged.keys, changed.keys)
    # Values are next-token identity, so only the last one moves.
    assert torch.equal(unchanged.values[:, :-1], changed.values[:, :-1])
    assert not torch.equal(unchanged.values[:, -1:], changed.values[:, -1:])


def test_bank_transitions_and_candidates_carry_source_provenance():
    core = tiny()
    items = (candidate("a", (5, 9, 11)), candidate("b", (13, 17)))
    bank = contextual_candidate_bank(core, items, stage=MEMORY)
    assert bank.candidate_evidence_ids == ("a", "b")
    assert bank.transition_evidence_ids == ("a", "a", "b")
    assert bank.keys.shape[1] == len(bank.transition_evidence_ids) == 3
    assert bank.values.shape == bank.keys.shape
    assert torch.isfinite(bank.keys).all() and torch.isfinite(bank.values).all()


def test_bank_is_empty_for_no_recall_and_rejects_a_single_token_candidate():
    core = tiny()
    assert contextual_candidate_bank(core, (), stage=MEMORY) is None
    with pytest.raises(ValueError, match="at least one observed transition"):
        contextual_candidate_bank(core, (candidate("solo", [4]),), stage=MEMORY)


# --------------------------------------------------------------------------
# the stage gate
# --------------------------------------------------------------------------

def test_foundation_may_not_read_persistent_memory(store, view):
    core = tiny()
    candidates = store.candidates(view, (4, 3, 9), stage=MEMORY)
    assert candidates  # the same call is legal one stage later
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))

    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        store.candidates(view, (4, 3, 9), stage=FOUNDATION)
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        contextual_candidate_bank(core, candidates, stage=FOUNDATION)
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        recall(core, thought, store, view, (4, 3, 9), stage=FOUNDATION)
    recalled = recall(core, thought, store, view, (4, 3, 9), stage=MEMORY)
    with pytest.raises(RuntimeError, match="disabled during foundation_pretraining"):
        activate_recall(core, thought, recalled, stage=FOUNDATION, memory_version=1,
                        representation="fp")


@pytest.mark.parametrize("stage", STAGES_FROM_MEMORY)
def test_memory_and_every_later_stage_can_read(stage, store, view):
    core = tiny()
    candidates = store.candidates(view, (4, 3, 9), stage=stage)
    assert candidates
    bank = contextual_candidate_bank(core, candidates, stage=stage)
    assert bank is not None and bank.keys.shape[0] == 1
    assert bank.keys.shape[2] == core.config.dim


def test_no_recall_yields_an_empty_recall_rather_than_an_error(store, view):
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    unseen = MemoryView(latest_version=store.latest_version, observed_through=0,
                        partitions=("synthetic",))
    recalled = recall(core, thought, store, unseen, (41, 42), stage=MEMORY)
    assert recalled.candidates == ()
    assert recalled.bank is None
    assert recalled.goal_query.shape == (1, core.config.dim)


# --------------------------------------------------------------------------
# recall -> activate -> one cognitive step
# --------------------------------------------------------------------------

def test_recall_returns_bounded_candidates_and_their_contextual_bank(store, view):
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    recalled = recall(core, thought, store, view, (4, 3, 9), stage=MEMORY)
    expected = contextual_candidate_bank(core, recalled.candidates, stage=MEMORY)
    assert recalled.bank.keys.shape == expected.keys.shape
    assert recalled.bank.transition_evidence_ids == expected.transition_evidence_ids
    assert recalled.goal_query.shape == (1, core.config.dim)


def test_activate_recall_attaches_the_bank_and_installs_the_goal_query(store, view):
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    recalled = recall(core, thought, store, view, (4, 3, 9), stage=MEMORY)
    assert thought.recalled_keys is None

    activate_recall(core, thought, recalled, stage=MEMORY,
                    memory_version=store.latest_version, representation="fp")
    assert thought.recalled_keys is not None
    assert torch.equal(thought.recalled_keys, recalled.bank.keys)
    assert thought.recalled_values.shape == recalled.bank.values.shape
    assert thought.recalled_evidence_ids == recalled.bank.transition_evidence_ids
    assert thought.memory_version == store.latest_version
    assert thought.memory_representation == "fp"
    assert torch.equal(thought.query, recalled.goal_query)
    # The local observation bank is untouched: recall is additive, not a swap.
    assert thought.keys.shape[1] == 3


def test_a_recalled_bank_is_read_by_the_same_cognitive_step(store, view):
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    recalled = recall(core, thought, store, view, (4, 3, 9), stage=MEMORY)
    activate_recall(core, thought, recalled, stage=MEMORY,
                    memory_version=store.latest_version, representation="fp")
    out = core.cognitive_step(thought, include_recalled_memory=True,
                             learning_stage=MEMORY, return_trace=True)
    trace = out["trace"]
    assert trace["used_recalled_memory"] is True
    assert trace["local_memory_items"] == thought.keys.shape[1]
    assert trace["recalled_memory_items"] == recalled.bank.keys.shape[1]
    assert torch.isfinite(thought.state).all() and torch.isfinite(out["confidence"]).all()


def test_no_match_clears_stale_recalled_working_memory(store, view):
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    recalled = recall(core, thought, store, view, (4, 3, 9), stage=MEMORY)
    activate_recall(core, thought, recalled, stage=MEMORY,
                    memory_version=store.latest_version, representation="fp")
    assert thought.recalled_keys is not None

    unseen = MemoryView(latest_version=store.latest_version, observed_through=0,
                        partitions=("synthetic",))
    empty = recall(core, thought, store, unseen, (41, 42), stage=MEMORY)
    activate_recall(core, thought, empty, stage=MEMORY, memory_version=None,
                    representation="fp")
    assert thought.recalled_keys is None
    assert thought.recalled_values is None
    assert thought.recalled_evidence_ids == ()
    assert thought.memory_version is None
    assert thought.memory_representation is None


# --------------------------------------------------------------------------
# compose_local_and_recalled
# --------------------------------------------------------------------------

def test_compose_keeps_local_slots_unprovenanced_and_recalled_slots_attributed():
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    bank = contextual_candidate_bank(
        core, (candidate("a", (5, 9, 11)), candidate("b", (13, 17))), stage=MEMORY)
    local_keys, local_values = thought.keys.clone(), thought.values.clone()
    local_n = thought.keys.shape[1]

    keys, values, provenance = compose_local_and_recalled(thought, bank)
    assert keys.shape == (1, local_n + bank.keys.shape[1], core.config.dim)
    assert values.shape == keys.shape
    assert len(provenance) == keys.shape[1]
    assert provenance[:local_n] == (None,) * local_n
    assert provenance[local_n:] == bank.transition_evidence_ids
    assert torch.equal(keys[:, :local_n], local_keys)
    assert torch.equal(keys[:, local_n:], bank.keys)
    assert torch.equal(values[:, :local_n], local_values)
    assert torch.equal(values[:, local_n:], bank.values)
    # Pure helper: the ThoughtState it read is not modified.
    assert torch.equal(thought.keys, local_keys)
    assert torch.equal(thought.values, local_values)


def test_compose_without_recall_is_the_identity_on_the_local_bank():
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    keys, values, provenance = compose_local_and_recalled(thought, None)
    assert keys is thought.keys and values is thought.values
    assert provenance == (None,) * thought.keys.shape[1]


def test_compose_refuses_a_bank_that_does_not_match_the_live_thought():
    core = tiny()
    thought = core.begin_thought(torch.tensor([[3, 7, 9, 11]], dtype=torch.long))
    narrow = ActiveMemoryBank(keys=torch.zeros(1, 2, 4), values=torch.zeros(1, 2, 4),
                              transition_evidence_ids=("a", "b"),
                              candidate_evidence_ids=("a",))
    with pytest.raises(ValueError, match="does not match live ThoughtState"):
        compose_local_and_recalled(thought, narrow)
