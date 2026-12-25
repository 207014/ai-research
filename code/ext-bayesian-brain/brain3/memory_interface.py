"""Dormant same-F memory interface for the post-foundation memory curriculum.

Nothing in the current foundation trainer imports this module.  It defines the
first memory-pretraining representation without adding a second cognitive model:
mechanical bounded candidates are causally re-encoded by the CURRENT Brain3 F,
addressed with contextual keys, and retain next-token identity values compatible
with the shared language-head semantics.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Sequence

import torch

from .block_lm import Brain3BlockLM, ThoughtState
from .learning_stages import LearningStage, require
from .persistent_memory import MemoryCandidate, MemoryView, PersistentMemoryStore


# A18 boundary: this build performs one candidate-bank selection per turn and
# lets the internal ticks re-read that SAME bank.  It does NOT issue a new query
# that can bring in evidence outside the initial candidate set.  No code or
# report may describe this as active recall.
ACTIVE_RECALL_SUPPORTED = False


@dataclass(frozen=True)
class ActiveMemoryBank:
    keys: torch.Tensor
    values: torch.Tensor
    transition_evidence_ids: tuple[str, ...]
    candidate_evidence_ids: tuple[str, ...]
    # Contextual addresses plus observed-time/source metadata. Recurrent recall
    # and copy read the same K; copy_keys is kept as the same tensor so every
    # path sees identical evidence addresses.
    copy_keys: torch.Tensor | None = None
    # The next-token ids the bank values were built from. They let the readout
    # copy an evidence word verbatim instead of only "understanding" it and
    # regenerating a plausible (sometimes wrong) replacement.
    transition_token_ids: tuple[int, ...] = ()
    # Evidence-local token positions of each copied source token. Vocabulary
    # identity alone cannot identify which repeated occurrence was selected.
    transition_source_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.keys.ndim != 3 or self.values.shape != self.keys.shape:
            raise ValueError("active memory bank must be matching [batch,memory,dim] tensors")
        if self.keys.shape[0] != 1:
            raise ValueError("first memory curriculum supports one continuous subject")
        if self.keys.shape[1] != len(self.transition_evidence_ids):
            raise ValueError("each active transition needs evidence provenance")
        if self.copy_keys is not None and self.copy_keys.shape != self.keys.shape:
            raise ValueError("copy keys must match the recall bank shape")
        if self.transition_token_ids and len(self.transition_token_ids) != self.keys.shape[1]:
            raise ValueError("copy token ids must align with bank transitions")
        if self.transition_source_positions and (
                len(self.transition_source_positions) != self.keys.shape[1]
                or any(type(position) is not int or position < 1
                       for position in self.transition_source_positions)):
            raise ValueError("copy source positions must align with evidence transitions")


@dataclass(frozen=True)
class MemoryRecall:
    candidates: tuple[MemoryCandidate, ...]
    bank: ActiveMemoryBank | None
    goal_query: torch.Tensor


def goal_conditioned_query(core: Brain3BlockLM, thought: ThoughtState) -> torch.Tensor:
    """One canonical goal query: delegate to Brain3BlockLM, never fork semantics."""
    if thought.state.ndim != 2 or thought.content.shape != thought.state.shape:
        raise ValueError("goal-conditioned memory read expects [batch,dim] live thought")
    return core.memory_goal_query(thought)




def _candidate_metadata_vector(candidate, dim: int, device: torch.device,
                               dtype: torch.dtype) -> torch.Tensor:
    """Bounded, normalised features for one evidence record.

    Time/order/source are input features of the SAME F: they are not learned
    weights, but the model must learn what to do with them. The vector is unit
    norm so a 0.1 amplitude is a genuine bounded perturbation of the unit K
    address, not a hidden 4.5x replacement of its direction.
    """
    features: list[float] = []
    known = float(max(0, int(candidate.observed_at)))
    for frequency in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        angle = math.log1p(known) * frequency
        features.extend([math.sin(angle), math.cos(angle)])
    valid = candidate.valid_at
    if valid is None:
        features.extend([0.0] * 8 + [0.0])
    else:
        value = float(max(0, int(valid)))
        for frequency in (1.0, 2.0, 4.0, 8.0):
            angle = math.log1p(value) * frequency
            features.extend([math.sin(angle), math.cos(angle)])
        features.append(1.0)
    # The store uses dialogue_fact/dialogue_clause for user assertions while the
    # metadata vector enumerates user/assistant/tool/other. Categorise instead
    # of exact-matching, or every normal dialogue source becomes all-zero.
    raw_source = str(candidate.source_type or "").lower()
    if "assistant" in raw_source or "agent" in raw_source:
        source = "assistant"
    elif "tool" in raw_source:
        source = "tool"
    elif "user" in raw_source or raw_source.startswith("dialogue"):
        source = "user"
    else:
        source = "other"
    for name in ("user", "assistant", "tool", "other"):
        features.append(1.0 if source == name else 0.0)
    features.append(1.0 if candidate.source_ref else 0.0)
    digest = hashlib.sha256(str(candidate.evidence_id).encode("utf-8")).digest()
    features.extend((byte / 255.0) for byte in digest[:8])
    vector = torch.tensor(features, device=device, dtype=torch.float32)
    if vector.numel() < dim:
        vector = torch.nn.functional.pad(vector, (0, dim - vector.numel()))
    else:
        vector = vector[:dim]
    if candidate.source_event_id is not None:
        identity = (candidate.source_event_id, candidate.source_text_sha256,
                    candidate.source_start, candidate.source_end,
                    candidate.focus_start, candidate.focus_end)
        digest = hashlib.sha256(repr(identity).encode("utf-8")).digest()
        source_vector = torch.tensor(
            [digest[index % len(digest)] / 127.5 - 1.0 for index in range(dim)],
            device=device, dtype=torch.float32)
        vector = torch.nn.functional.normalize(vector, dim=-1, eps=1e-6)
        vector = vector + 0.25 * torch.nn.functional.normalize(source_vector, dim=-1, eps=1e-6)
    return torch.nn.functional.normalize(vector, dim=-1, eps=1e-6).to(dtype)


def contextual_candidate_bank(
    core: Brain3BlockLM,
    candidates: Sequence[MemoryCandidate],
    *,
    stage: LearningStage | str,
) -> ActiveMemoryBank | None:
    """Causally encode bounded historical evidence into contextual addresses.

    K uses the evidence's causal contextual state, solving the identical-token
    address collision that exists in the foundation token-identity bank.
    V intentionally keeps the existing next-token-identity semantics at the
    first memory stage; changing both K and V simultaneously would make the
    source of any gain ambiguous and would discard a useful inherited mapping.
    """
    require(stage, "persistent_memory_read")
    if not candidates:
        return None
    device = core.encoder.embedding.weight.device
    all_keys: list[torch.Tensor] = []
    all_values: list[torch.Tensor] = []
    transition_ids: list[str] = []
    candidate_ids: list[str] = []
    transition_token_ids: list[int] = []
    transition_source_positions: list[int] = []
    transition_counts: list[int] = []

    for candidate in candidates:
        tokens = torch.tensor([candidate.token_ids], dtype=torch.long, device=device)
        if tokens.shape[1] < 2:
            raise ValueError("memory candidate must contain at least one observed transition")
        # Only explicit upstream declarations become semantic context. The
        # SAME causal encoder reads them; no graph rule resolves a winner and
        # annotation tokens are never eligible copy-source tokens.
        prefix = tuple(candidate.annotation_token_ids)
        if prefix:
            annotated = torch.tensor(
                [prefix + candidate.token_ids], dtype=torch.long, device=device)
            contextual = core.encode_causal_sequence(annotated)[:, len(prefix):]
        else:
            contextual = core.encode_causal_sequence(tokens)
        keys = core._address(contextual[:, :-1])
        next_token_addresses = core._apply_growth_gate(core.encoder.embedding(tokens[:, 1:]))
        values = core.context_memory.value(next_token_addresses)
        all_keys.append(keys)
        all_values.append(values)
        transition_ids.extend([candidate.evidence_id] * (tokens.shape[1] - 1))
        transition_token_ids.extend(int(token_id) for token_id in candidate.token_ids[1:])
        transition_source_positions.extend(range(1, tokens.shape[1]))
        transition_counts.append(tokens.shape[1] - 1)
        candidate_ids.append(candidate.evidence_id)

    keys = torch.cat(all_keys, dim=1)
    # Content lives in the contextual address; observed order, validity and
    # source are bounded, normalised metadata in the SAME K used for recall and
    # copy. Candidate-set changes do not change an event's absolute time or id.
    if candidates and keys.shape[1] > 0:
        dim = keys.shape[-1]
        meta_rows: list[torch.Tensor] = []
        for candidate, count in zip(candidates, transition_counts):
            meta_rows.extend([_candidate_metadata_vector(candidate, dim, keys.device, keys.dtype)] * int(count))
        metadata = torch.stack(meta_rows, dim=0).unsqueeze(0)
        keys = torch.nn.functional.normalize(keys + 0.1 * metadata, dim=-1, eps=1e-6)
    copy_keys = keys
    return ActiveMemoryBank(
        keys=keys,
        values=torch.cat(all_values, dim=1),
        copy_keys=copy_keys,
        transition_evidence_ids=tuple(transition_ids),
        candidate_evidence_ids=tuple(candidate_ids),
        transition_token_ids=tuple(transition_token_ids),
        transition_source_positions=tuple(transition_source_positions),
    )


def recall(
    core: Brain3BlockLM,
    thought: ThoughtState,
    store: PersistentMemoryStore,
    view: MemoryView,
    query_token_ids: Sequence[int],
    *,
    stage: LearningStage | str,
    recent_on_miss: bool = False,
    recent_limit: int = 0,
    recent_exclude_source_event_ids: Sequence[str] = (),
) -> MemoryRecall:
    """Bounded mechanical recall followed by same-F causal contextualization."""
    require(stage, "persistent_memory_read")
    if type(recent_limit) is not int or recent_limit < 0:
        raise ValueError("recent_limit must be a nonnegative integer")
    read_view = view
    if recent_limit or recent_on_miss:
        if view.max_sqlite_vm_steps < 2:
            raise ValueError("combined recall requires a work budget for both reads")
        read_view = replace(view, max_sqlite_vm_steps=view.max_sqlite_vm_steps // 2)
    candidates = store.candidates(read_view, query_token_ids, stage=stage)
    # A lexical miss is different from an empty query: memory is still part of
    # the same bounded read operation, and vague references such as "那个预算"
    # may share no token with the remembered clause.  In that case expose the
    # most recently observed evidence as the candidate bank.  F still performs
    # the contextual encoding, readout, and answer generation; this is not an
    # answer rule or a second model.
    if query_token_ids and (recent_limit or (not candidates and recent_on_miss)):
        recent_view = replace(
            view, max_sqlite_vm_steps=view.max_sqlite_vm_steps - read_view.max_sqlite_vm_steps)
        recent = store.recent_candidates(
            recent_view, stage=stage, limit=recent_limit or view.max_candidates,
            exclude_source_event_ids=recent_exclude_source_event_ids)
        # Keep the best lexical match, then expose recent observations as
        # alternatives before filling the remaining lexical slots. This is a
        # source-independent retrieval budget, not a rule deciding a fact.
        queue = (*candidates[:1], *recent, *candidates[1:])
        selected: list[MemoryCandidate] = []
        seen: set[str] = set()
        used_tokens = 0
        for candidate in queue:
            cost = len(candidate.token_ids) + len(candidate.annotation_token_ids)
            if candidate.evidence_id in seen or used_tokens + cost > view.max_active_tokens:
                continue
            selected.append(candidate)
            seen.add(candidate.evidence_id)
            used_tokens += cost
            if len(selected) >= view.max_candidates:
                break
        candidates = tuple(selected)
    bank = contextual_candidate_bank(core, candidates, stage=stage)
    return MemoryRecall(
        candidates=candidates,
        bank=bank,
        goal_query=goal_conditioned_query(core, thought),
    )


def activate_recall(
    core: Brain3BlockLM,
    thought: ThoughtState,
    recalled: MemoryRecall,
    *,
    stage: LearningStage | str,
    memory_version: int | None,
    representation: str,
) -> ThoughtState:
    """Make one bounded recall active in the SAME ThoughtState/F.

    No second recurrent network, answer head or adapter produces an answer here.
    Mechanical retrieval selected source evidence; the current F re-encoded it,
    and this function only attaches that bank and installs the contextual query
    for the next cognitive step.  A no-match clears stale recalled working memory.
    """
    require(stage, "persistent_memory_read")
    if recalled.bank is None:
        core.clear_recalled_memory(thought)
        return thought
    core.attach_recalled_memory(
        thought,
        recalled.bank.keys,
        recalled.bank.values,
        recalled.bank.transition_evidence_ids,
        stage=stage,
        copy_keys=recalled.bank.copy_keys,
        token_ids=recalled.bank.transition_token_ids,
        memory_version=memory_version,
        representation=representation,
    )
    thought.pre_recall_query = thought.query
    thought.query = recalled.goal_query
    return thought


def compose_local_and_recalled(
    thought: ThoughtState,
    recalled: ActiveMemoryBank | None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str | None, ...]]:
    """Pure composition helper; does not mutate ThoughtState or run F.

    During memory pretraining the trainer can compare normal/off/shuffled memory
    at identical prediction locations while the current foundation path remains
    untouched until the architecture is explicitly promoted.
    """
    local_n = int(thought.keys.shape[1])
    if recalled is None:
        return thought.keys, thought.values, (None,) * local_n
    if recalled.keys.shape[0] != thought.keys.shape[0] or recalled.keys.shape[2] != thought.keys.shape[2]:
        raise ValueError("recalled bank does not match live ThoughtState")
    return (
        torch.cat((thought.keys, recalled.keys), dim=1),
        torch.cat((thought.values, recalled.values), dim=1),
        (None,) * local_n + recalled.transition_evidence_ids,
    )


__all__ = [
    "ActiveMemoryBank", "MemoryRecall", "goal_conditioned_query",
    "contextual_candidate_bank", "recall", "activate_recall",
    "compose_local_and_recalled",
]
