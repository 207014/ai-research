"""Same-position Memory Pretraining evaluation for the single shared F.

The evaluator reports normal / memory-off / shuffled-memory at identical next
token positions.  It intentionally does not invent a graduation threshold.
Before formal stage promotion it may run a *shadow* stage in memory only; that
never writes the checkpoint and its report is marked non-graduation evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from .learning_stages import LearningStage, promote_checkpoint_stage, validate_checkpoint_contract
from .memory_corpus import iter_evidence
from .memory_interface import ActiveMemoryBank, activate_recall, recall
from .persistent_memory import MemoryView, ObservedEvidence, PersistentMemoryStore


RESULT_SCHEMA = "brain3-memory-pretraining-evaluation/v1"


@dataclass(frozen=True)
class MemoryProbe:
    evidence_id: str
    prompt_token_ids: tuple[int, ...]
    target_token_id: int


def probes_from_evidence(
    records: Iterable[Any], *, prompt_tokens: int = 32, limit: int = 64,
) -> tuple[MemoryProbe, ...]:
    if prompt_tokens < 2 or limit <= 0:
        raise ValueError("memory probe bounds must be positive and prompt_tokens>=2")
    probes = []
    for record in records:
        if len(record.token_ids) <= prompt_tokens:
            continue
        probes.append(MemoryProbe(
            evidence_id=record.evidence_id,
            prompt_token_ids=tuple(record.token_ids[:prompt_tokens]),
            target_token_id=int(record.token_ids[prompt_tokens]),
        ))
        if len(probes) >= limit:
            break
    if not probes:
        raise RuntimeError("memory evaluation corpus has no evidence long enough for a probe")
    return tuple(probes)


def _condition_logits(
    core, tokens: torch.Tensor, recalled, *, condition: str,
    stage: LearningStage, memory_version: int,
):
    thought = core.begin_thought(tokens)
    if condition == "off":
        core.cognitive_step(thought, include_recalled_memory=False)
    else:
        bank = recalled.bank
        if bank is None:
            core.cognitive_step(thought, include_recalled_memory=False)
        else:
            if condition == "shuffled" and bank.values.shape[1] > 1:
                order = torch.arange(bank.values.shape[1] - 1, -1, -1, device=bank.values.device)
                bank = ActiveMemoryBank(
                    keys=bank.keys,
                    values=bank.values[:, order],
                    # Keep key provenance fixed: shuffled-memory destroys the
                    # key->value association, not the identity of the query key.
                    transition_evidence_ids=bank.transition_evidence_ids,
                    candidate_evidence_ids=bank.candidate_evidence_ids,
                )
            synthetic = type(recalled)(
                candidates=recalled.candidates, bank=bank, goal_query=recalled.goal_query)
            activate_recall(
                core, thought, synthetic, stage=stage,
                memory_version=memory_version, representation="causal_contextual_v1")
            core.cognitive_step(
                thought, include_recalled_memory=True, learning_stage=stage)
    return core.lm_head(thought.state)


def _context_identity_cosine(core, candidates) -> tuple[float | None, int]:
    values = []
    device = core.encoder.embedding.weight.device
    with torch.no_grad():
        for candidate in candidates:
            ids = torch.tensor([candidate.token_ids], dtype=torch.long, device=device)
            if ids.shape[1] < 2:
                continue
            contextual = core._address_key(core.encode_causal_sequence(ids)[:, :-1])
            identity = core._address_key(core.encoder.embedding(ids[:, :-1]))
            values.append(F.cosine_similarity(contextual, identity, dim=-1).reshape(-1).cpu())
    if not values:
        return None, 0
    joined = torch.cat(values)
    return float(joined.mean()), int(joined.numel())


def evaluate_memory_conditions(
    core,
    store: PersistentMemoryStore,
    probes: Iterable[MemoryProbe],
    *,
    stage: LearningStage = LearningStage.MEMORY_PRETRAINING,
) -> dict[str, Any]:
    core.eval()
    device = core.encoder.embedding.weight.device
    losses = {name: [] for name in ("off", "normal", "shuffled")}
    future_leaks = 0
    contextual_cosines = []
    contextual_transitions = 0
    retrieved = 0
    per_probe = []
    with torch.no_grad():
        for probe in probes:
            tokens = torch.tensor([probe.prompt_token_ids], dtype=torch.long, device=device)
            thought = core.begin_thought(tokens)
            observed_row = store.connection.execute(
                "SELECT observed_at FROM observed_evidence "
                "WHERE evidence_id=? ORDER BY version DESC LIMIT 1",
                (probe.evidence_id,),
            ).fetchone()
            if observed_row is None:
                raise RuntimeError(f"memory probe evidence is not observed: {probe.evidence_id}")
            causal_boundary = int(observed_row[0])
            view = MemoryView(
                latest_version=store.latest_version,
                # Evidence observed after the probe's own observation is
                # deliberately future.  This turns leakage into a real test
                # instead of using an effectively infinite cutoff.
                observed_through=causal_boundary,
                partitions=("development", "confirmation", "train"),
            )
            recalled = recall(
                core, thought, store, view, probe.prompt_token_ids, stage=stage)
            future_leaks += sum(int(item.observed_at > view.observed_through) for item in recalled.candidates)
            retrieved += len(recalled.candidates)
            cosine, transitions = _context_identity_cosine(core, recalled.candidates)
            if cosine is not None:
                contextual_cosines.append((cosine, transitions))
                contextual_transitions += transitions
            row = {
                "evidence_id": probe.evidence_id,
                "causal_boundary": causal_boundary,
                "retrieved_candidates": len(recalled.candidates),
            }
            target = torch.tensor([probe.target_token_id], device=device)
            for condition in ("off", "normal", "shuffled"):
                logits = _condition_logits(
                    core, tokens, recalled, condition=condition, stage=stage,
                    memory_version=store.latest_version,
                )
                ce = float(F.cross_entropy(logits.float(), target).cpu())
                losses[condition].append(ce)
                row[f"{condition}_ce"] = ce
            per_probe.append(row)

    means = {name: sum(values) / len(values) for name, values in losses.items()}
    normal_beats_both = sum(
        int(row["normal_ce"] < row["off_ce"] and row["normal_ce"] < row["shuffled_ce"])
        for row in per_probe)
    weighted_cosine = None
    if contextual_transitions:
        weighted_cosine = sum(value * count for value, count in contextual_cosines) / contextual_transitions
    return {
        "schema": RESULT_SCHEMA,
        "probes": len(per_probe),
        "ce": means,
        "normal_gain_vs_off_ce": means["off"] - means["normal"],
        "normal_gain_vs_shuffled_ce": means["shuffled"] - means["normal"],
        "normal_beats_both": normal_beats_both,
        "normal_beats_both_rate": normal_beats_both / len(per_probe),
        "retrieved_candidates": retrieved,
        "future_leaks": future_leaks,
        "context_identity_cosine": weighted_cosine,
        "context_identity_transitions": contextual_transitions,
        "verdict": "measurement_only_no_scientific_threshold_was_invented",
        "per_probe": per_probe,
    }


def prepare_ephemeral_eval_store(corpus_dir: str | Path, split: str, path: str | Path) -> PersistentMemoryStore:
    if split not in ("development", "confirmation"):
        raise ValueError("ephemeral memory evaluation uses held-out development/confirmation only")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"ephemeral memory evaluation store must be fresh: {path}")
    store = PersistentMemoryStore(path, create=True)
    records = tuple(iter_evidence(corpus_dir, split))
    store.ingest_evidence(records, stage=LearningStage.MEMORY_PRETRAINING)
    tx = store.begin_transaction(stage=LearningStage.MEMORY_PRETRAINING, note="ephemeral held-out evaluation")
    store.stage_observed(
        tx,
        [ObservedEvidence(item.evidence_id, observed_at=index) for index, item in enumerate(records)],
        stage=LearningStage.MEMORY_PRETRAINING,
        teacher_forced=True,
    )
    store.commit_transaction(tx, note="ephemeral held-out evaluation only")
    return store


def shadow_stage_for_prestage_probe(extra: dict[str, Any], memory_reference: dict[str, Any]) -> dict[str, Any]:
    """Create an in-memory stage view; never persist it to the checkpoint."""
    current = validate_checkpoint_contract(extra)
    if current is LearningStage.MEMORY_PRETRAINING:
        return dict(extra)
    if current is not LearningStage.FOUNDATION_PRETRAINING:
        raise RuntimeError("pre-stage Memory probe supports Foundation or Memory checkpoint only")
    return promote_checkpoint_stage(
        dict(extra), LearningStage.MEMORY_PRETRAINING,
        evidence={"shadow_prestage_probe": True}, persistent_memory=memory_reference)


__all__ = [
    "RESULT_SCHEMA", "MemoryProbe", "probes_from_evidence",
    "evaluate_memory_conditions", "prepare_ephemeral_eval_store",
    "shadow_stage_for_prestage_probe",
]
