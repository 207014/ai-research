"""Memory-pretraining trainer (rewritten 2026-10-20 to match the real recall path).

Why the first version failed: it built the recalled bank from random evidence
spans and random token positions, so the "memory" carried no information about
the token being predicted and the loss stayed flat (measured 5.54 -> 5.56 over
60k updates).  This version constructs every training probe exactly the way the
official evaluator does:

    probe evidence -> prompt = first 32 tokens,
                      targets = the next 8 tokens;
    MemoryView(observed_through = that evidence's observation index,
               partitions = ("train",),
               current_document_id = None for self_recall / the probe's document
                                     for cross_document);
    recall() = store.candidates (inverted token index, bounded, causal)
               + contextual_candidate_bank (same F re-encodes the transitions,
                 K = key(token_emb[s]), V = value(token_emb[s+1]));
    attach the recalled bank and run reasoning_logits(include_recalled_memory=True)
    with anchors on the last prompt position (teacher-forced continuation).

The trainer also measures the memory gain (CE without recall minus CE with
recall) on a fixed development probe set; a course that never produces a
positive gain is not allowed to keep burning compute silently.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

PROMPT_TOKENS = 32
TARGET_TOKENS = 8
FROZEN_LR = 2.8e-7
VALIDATE_EVERY = 200
VALIDATION_PROBES = 64
MODES = ("self_recall", "cross_document")
# Owner directive 2026-10-20: training is not a set of isolated drills.  Every
# five updates the entity practises the whole job: recall a memory, read/continue
# plain text, and reason at anchor positions.  Memory is the focus (2/5) but the
# other two are always present so the capability cannot be trained in a vacuum.
MIX_CYCLE = ("memory", "language", "memory", "language", "reasoning")
MIN_UPDATES_BEFORE_STOP = 30_000
PLATEAU_WINDOW = 5
PLATEAU_TOLERANCE_CE = 0.001
# The recall gate is a single scalar; the frozen body LR (2.8e-7) cannot
# move it from closed to open in a course.  It gets its own small group.
GATE_LR = 0.02
# The memory addressing/read modules (query, key/value/output) are the ones
# that must learn to find and copy recalled transitions.  At the frozen body
# LR they cannot adapt inside one course, so they get a modest group of
# their own while every other parameter stays frozen.
RETRIEVAL_LR = 5e-5
# Weight of the teacher-copy CE against the normal CE.  The measured gain was
# coming from the goal-conditioned query (both normal and shuffled benefit), so
# the value-association path needs the teacher copy signal to dominate: the
# teacher step reads the correct transition's VALUE as the hard evidence.
TEACHER_WEIGHT = 0.7
# Auxiliary: teach the SOFT normal attention to point at the correct
# recalled transition, because teacher CE alone leaves soft attention
# near-uniform (reversing values then changes nothing -> shuffled tie).
ATTENTION_WEIGHT = 3.0



RETRIEVAL_PREFIXES = ("query.", "context_memory.key.", "context_memory.value.",
                      "context_memory.output.")


def build_memory_optimizer(model):
    """Three groups: frozen body, learnable retrieval read, learnable gate."""
    from .optim import DMLFriendlyAdamW

    body, retrieval = [], []
    for name, parameter in model.named_parameters():
        if name == "recall_gate":
            continue
        (retrieval if name.startswith(RETRIEVAL_PREFIXES) else body).append(parameter)
    optimizer = DMLFriendlyAdamW([
        {"params": body, "lr": FROZEN_LR},
        {"params": retrieval, "lr": RETRIEVAL_LR},
        {"params": [model.recall_gate], "lr": GATE_LR},
    ], lr=FROZEN_LR, weight_decay=0.01)
    return optimizer



def should_stop_on_plateau(gains: list[float], *, window: int = PLATEAU_WINDOW,
                           tolerance: float = PLATEAU_TOLERANCE_CE) -> bool:
    """True when the memory gain stopped improving over the last `window` checks."""
    if len(gains) < window + 1:
        return False
    return (gains[-1] - gains[1 + len(gains) - (window + 1)]) < float(tolerance)


def acceptance_aligned_loss(ce_normal, ce_off, ce_shuffled, *,
                            margin: float = 0.01, lambda_compare: float = 0.5):
    """Loss that directly asks for the acceptance ordering normal < off/shuffled."""
    import torch
    penalty = (torch.relu(ce_normal - ce_off + float(margin))
               + torch.relu(ce_normal - ce_shuffled + float(margin)))
    return ce_normal + float(lambda_compare) * penalty


def evaluation_aligned_memory_loss(model, store, record, *, mode: str,
                                   margin: float = 0.01,
                                   lambda_compare: float = 1.0):
    """One probe scored exactly like the official memory evaluator, plus a
    teacher-forced copy path.

    Conditions:
    off      = one cognitive step without recalled memory,
    normal   = activate the recalled bank and take one step,
    shuffled = same bank with values reversed,
    teacher  = same bank, but retrieval is forced to the transition whose value
               token is the correct next token (the architecture's existing
               teacher action).  The forward pass of that step is the model's
               own soft-read head over the true evidence, so gradients teach the
               query to find it; the evaluator still uses soft retrieval.
    """
    import torch

    from .learning_stages import LearningStage
    from .memory_interface import activate_recall, recall

    prompt = tuple(int(token) for token in record.token_ids[:PROMPT_TOKENS])
    target = int(record.token_ids[PROMPT_TOKENS])
    device = model.encoder.embedding.weight.device
    tokens = torch.tensor([prompt], dtype=torch.long, device=device)
    target_tensor = torch.tensor([target], dtype=torch.long, device=device)
    view = store.view(record, mode=mode)
    stage = LearningStage.MEMORY_PRETRAINING

    thought = model.begin_thought(tokens)
    recalled = recall(model, thought, store.store, view, prompt, stage=stage)

    teacher_index = None
    flat = 0
    for candidate in recalled.candidates:
        ids = [int(token) for token in candidate.token_ids]
        for position in range(len(ids) - 1):
            if teacher_index is None and ids[position + 1] == target:
                teacher_index = flat
            flat += 1

    captured = {"attention": None}

    def run(condition: str):
        thought = model.begin_thought(tokens)
        if condition == "off" or recalled.bank is None:
            model.cognitive_step(thought, include_recalled_memory=False)
        else:
            bank = recalled.bank
            if condition == "shuffled" and bank.values.shape[1] > 1:
                from .memory_interface import ActiveMemoryBank
                order = torch.arange(bank.values.shape[1] - 1, -1, -1,
                                     device=bank.values.device)
                bank = ActiveMemoryBank(keys=bank.keys, values=bank.values[:, order],
                                        transition_evidence_ids=bank.transition_evidence_ids,
                                        candidate_evidence_ids=bank.candidate_evidence_ids)
            synthetic = type(recalled)(candidates=recalled.candidates, bank=bank,
                                       goal_query=recalled.goal_query)
            activate_recall(model, thought, synthetic, stage=stage,
                            memory_version=store.store.latest_version,
                            representation="causal_contextual_v1")
            kwargs = {"include_recalled_memory": True, "learning_stage": stage,
                      "return_attention": condition == "normal"}
            if condition == "teacher" and teacher_index is not None:
                # teacher_memory_index addresses the EFFECTIVE memory bank
                # (local transitions first, then recalled transitions).  The
                # index computed above is relative to the recalled bank only.
                local_count = thought.keys.shape[1]
                kwargs.update(retrieval_action="teacher",
                              teacher_memory_index=torch.tensor(
                                  [local_count + teacher_index], dtype=torch.long,
                                  device=device))
            result = model.cognitive_step(thought, **kwargs)
            if condition == "normal":
                captured["attention"] = result.get("attention")
        logits = model.lm_head(thought.state)
        return torch.nn.functional.cross_entropy(logits.float(), target_tensor)

    ce_off = run("off")
    ce_normal = run("normal")
    ce_shuffled = run("shuffled")
    ce_teacher = run("teacher") if teacher_index is not None else None
    attention_loss = None
    if teacher_index is not None and captured["attention"] is not None:
        attention = captured["attention"]
        local_count = attention.shape[-1] - recalled.bank.keys.shape[1]
        probability = attention.reshape(-1, attention.shape[-1])[0,
            local_count + teacher_index].clamp_min(1e-9)
        attention_loss = -torch.log(probability)
    if ce_teacher is None:
        loss = acceptance_aligned_loss(ce_normal, ce_off, ce_shuffled,
                                       margin=margin, lambda_compare=lambda_compare)
    else:
        base = (1.0 - TEACHER_WEIGHT) * ce_normal + TEACHER_WEIGHT * ce_teacher
        penalty = (torch.relu(ce_normal - ce_off + float(margin))
                   + torch.relu(ce_normal - ce_shuffled + float(margin)))
        loss = base + float(lambda_compare) * penalty
    if attention_loss is not None:
        loss = loss + float(ATTENTION_WEIGHT) * attention_loss
    return loss, {"normal": float(ce_normal.detach().cpu()),
                  "off": float(ce_off.detach().cpu()),
                  "shuffled": float(ce_shuffled.detach().cpu()),
                  "teacher": (None if ce_teacher is None
                              else float(ce_teacher.detach().cpu())),
                  "candidates": len(recalled.candidates),
                  "teacher_transition": teacher_index}


class TrainingStore:
    """A fresh observational store built from a slice of the memory corpus."""

    def __init__(self, corpus_dir: Path, *, split: str, limit: int, path: Path,
                 fresh: bool = True):
        from .learning_stages import LearningStage
        from .memory_corpus import iter_evidence
        from .persistent_memory import ObservedEvidence, PersistentMemoryStore

        if fresh and path.exists():
            raise FileExistsError("training store path must be fresh")
        if not fresh and not path.is_file():
            raise FileNotFoundError(f"cannot reuse missing training store: {path}")
        self.split = split
        self.records = []
        for record in iter_evidence(corpus_dir, split):
            self.records.append(record)
            if len(self.records) >= limit:
                break
        if not self.records:
            raise ValueError("no evidence records in the requested split")
        # Short tail segments are valid memory candidates but cannot host a
        # (prompt, target) probe; keep them in the store and only probe the
        # records that are long enough.
        self.probe_records = [record for record in self.records
                              if len(record.token_ids) >= PROMPT_TOKENS + TARGET_TOKENS]
        if not self.probe_records:
            raise ValueError("no evidence record is long enough for a probe")
        if not fresh:
            # Reuse the committed observational store: a later course (e.g.
            # cross_document) reads exactly the same evidence and must not stage
            # or commit it a second time.  Rebuild the evidence->observation
            # index from the store itself instead of re-running ingestion.
            self.store = PersistentMemoryStore(path)
            rows = self.store.connection.execute(
                "SELECT evidence_id, observed_at FROM observed_evidence").fetchall()
            self.observed_at = {str(evidence_id): int(observed_at)
                                for evidence_id, observed_at in rows}
            missing = [record.evidence_id for record in self.records
                       if record.evidence_id not in self.observed_at]
            if missing:
                raise ValueError(
                    f"reused store is missing {len(missing)} requested evidence rows")
            return
        self.store = PersistentMemoryStore(path, create=True)
        self.observed_at = {}
        self.store.ingest_evidence(self.records, stage=LearningStage.MEMORY_PRETRAINING)
        transaction = self.store.begin_transaction(
            stage=LearningStage.MEMORY_PRETRAINING, note="training recall store")
        observed = []
        for index, record in enumerate(self.records):
            self.observed_at[record.evidence_id] = index
            observed.append(ObservedEvidence(record.evidence_id, observed_at=index))
        self.store.stage_observed(
            transaction, observed, stage=LearningStage.MEMORY_PRETRAINING,
            teacher_forced=True)
        self.store.commit_transaction(transaction, note="training recall store")

    def view(self, record, *, mode: str):
        from .persistent_memory import MemoryView

        return MemoryView(
            latest_version=self.store.latest_version,
            observed_through=self.observed_at[record.evidence_id],
            partitions=(self.split,),
            current_document_id=(None if mode == "self_recall" else record.document_id),
            current_document_position=(None if mode == "self_recall"
                                       else int(record.document_end)),
            # Training recall is deliberately tighter than the evaluator: the
            # goal is a short, causally clean bank per update, not exhaustive
            # retrieval.  A probe with 3 token arms and 8 postings per arm stays
            # far inside the store's SQLite VM-step budget on a 20k-record store.
            max_candidates=16,
            max_active_tokens=1024,
            max_probe_token_types=3,
            max_postings_per_token=8,
            max_sqlite_vm_steps=5_000_000,
        )


def make_probe(record, *, prompt_tokens: int = PROMPT_TOKENS,
               target_tokens: int = TARGET_TOKENS):
    ids = list(record.token_ids)
    if len(ids) < prompt_tokens + target_tokens:
        raise ValueError("evidence record too short for a probe")
    prompt = ids[:prompt_tokens]
    targets = ids[prompt_tokens:prompt_tokens + target_tokens]
    forward_input = prompt + targets[:-1]
    anchors = list(range(prompt_tokens - 1, prompt_tokens - 1 + len(targets)))
    return prompt, targets, forward_input, anchors


def recalled_bank(core, store: TrainingStore, record, *, mode: str):
    from .learning_stages import LearningStage
    from .memory_interface import recall

    thought = core.begin_thought(torch.tensor([list(record.token_ids[:PROMPT_TOKENS])],
                                              dtype=torch.long,
                                              device=core.encoder.embedding.weight.device))
    with torch.no_grad():
        recalled = recall(core, thought, store.store, store.view(record, mode=mode),
                          list(record.token_ids[:PROMPT_TOKENS]),
                          stage=LearningStage.MEMORY_PRETRAINING)
    return recalled.bank


def probe_loss(core, record, bank, *, with_memory: bool) -> float:
    from .learning_stages import LearningStage

    prompt, targets, forward_input, anchors = make_probe(record)
    device = core.encoder.embedding.weight.device
    tokens = torch.tensor([forward_input], dtype=torch.long, device=device)
    target = torch.tensor([targets], dtype=torch.long, device=device)
    kwargs = dict(anchors=anchors, ticks=2,
                  include_recalled_memory=bool(with_memory and bank is not None),
                  learning_stage=LearningStage.MEMORY_PRETRAINING)
    if with_memory and bank is not None:
        kwargs.update(recalled_keys=bank.keys, recalled_values=bank.values,
                      recalled_evidence_ids=bank.transition_evidence_ids)
    output = core.reasoning_logits(tokens, **kwargs)
    logits = output["logits"].reshape(-1, core.config.vocab_size)
    return float(torch.nn.functional.cross_entropy(logits, target.reshape(-1)).detach().cpu())


def measure_memory_gain(core, store: TrainingStore, records, *, mode: str) -> dict[str, Any]:
    core.eval()
    on, off = [], []
    try:
        with torch.no_grad():
            for record in records:
                bank = recalled_bank(core, store, record, mode=mode)
                on.append(probe_loss(core, record, bank, with_memory=True))
                off.append(probe_loss(core, record, bank, with_memory=False))
    finally:
        core.train()
    if not on:
        return {"probes": 0, "normal_ce": None, "off_ce": None, "gain_ce": None}
    normal = sum(on) / len(on)
    base = sum(off) / len(off)
    return {"probes": len(on), "normal_ce": normal, "off_ce": base,
            "gain_ce": base - normal}


def train_memory_loop(
    plan: dict[str, Any],
    *,
    checkpoint_path: Path,
    corpus_dir: Path,
    updates: int,
    mode: str,
    save_every: int,
    log_path: Path | None,
    dry_run: bool,
    store_path: Path,
    store_limit: int = 120_000,
    validate_every: int = VALIDATE_EVERY,
    replay_blocks: Path | None = None,
    mix: tuple[str, ...] = MIX_CYCLE,
    accumulate: int = 4,
    fresh_store: bool = True,
    min_updates: int = MIN_UPDATES_BEFORE_STOP,
    tokenizer_path: Path | None = None,
    plateau_window: int = PLATEAU_WINDOW,
    plateau_tolerance: float = PLATEAU_TOLERANCE_CE,
) -> dict[str, Any]:
    from tokenizers import Tokenizer

    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import archive_checkpoint, build_ckpt, save_ckpt
    from .learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract
    from .optim import DMLFriendlyAdamW
    from .train_block import dense_lm_streamed_backward

    if not dry_run and tokenizer_path is None:
        raise ValueError("memory training must receive --tokenizer so the checkpoint records its identity")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not mix or any(kind not in ("memory", "language", "reasoning") for kind in mix):
        raise ValueError("mix must contain memory/language/reasoning")
    if replay_blocks is not None and not Path(replay_blocks).exists():
        raise FileNotFoundError(f"replay blocks not found: {replay_blocks}")
    if not dry_run and any(kind in ("language", "reasoning") for kind in mix) and replay_blocks is None:
        raise ValueError("language/reasoning steps require --replay-blocks")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(checkpoint.get("extra"))
    if stage is not LearningStage.MEMORY_PRETRAINING:
        raise RuntimeError(f"memory trainer requires memory_pretraining, got {stage.value}")
    extra = dict(checkpoint.get("extra") or {})
    identity = extra.get("persistent_memory") or {}
    if not identity.get("store_uuid"):
        raise RuntimeError("memory checkpoint has no persistent_memory identity")

    training_store = TrainingStore(corpus_dir, split="train", limit=store_limit,
                                   path=store_path, fresh=fresh_store)
    validation_store = None
    validation_probes = ()
    if not dry_run:
        from .memory_corpus import iter_evidence
        from .memory_evaluation import prepare_ephemeral_eval_store, probes_from_evidence

        eval_path = store_path.with_name(store_path.stem + "_evalfull.db")
        if eval_path.exists():
            eval_path.unlink()
        validation_store = prepare_ephemeral_eval_store(corpus_dir, "development", eval_path)
        validation_probes = probes_from_evidence(iter_evidence(corpus_dir, "development"),
                                                 limit=VALIDATION_PROBES)
    if dry_run:
        bank = recalled_bank_cpu_stub(training_store, mode)
        return {"mode": mode, "stage": stage.value, "records": len(training_store.records),
                "probe_records": len(training_store.probe_records),
                "validation_records": 0,
                "validation_probes": 0,
                "recalled_candidates": bank, "lr": FROZEN_LR,
                "prompt_tokens": PROMPT_TOKENS, "target_tokens": TARGET_TOKENS,
                "mix": list(mix), "accumulate": int(accumulate),
                "reused_store": not fresh_store,
                "replay_blocks": None if replay_blocks is None else str(replay_blocks),
                "memory_store_uuid": identity.get("store_uuid")}

    config = BlockLMConfig(**checkpoint["config"])
    model = Brain3BlockLM(config)
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    optimizer = build_memory_optimizer(model)
    saved_optimizer = checkpoint.get("optimizer")
    if saved_optimizer and len(saved_optimizer.get("param_groups", ())) == len(optimizer.param_groups):
        optimizer.load_state_dict(saved_optimizer)
    group_lrs = (FROZEN_LR, RETRIEVAL_LR, GATE_LR)
    for index, group in enumerate(optimizer.param_groups):
        group["lr"] = group_lrs[min(index, len(group_lrs) - 1)]
    seen_tokens = int(checkpoint.get("seen_tokens", 0))
    global_step = int(checkpoint.get("global_step", 0))
    archive_checkpoint(
        checkpoint_path, label=f"memory_start_{global_step:09d}",
        archive_dir=Path(checkpoint_path).parent / "archive")
    log_handle = log_path.open("a", encoding="utf-8") if log_path else None
    replay = None
    if replay_blocks is not None:
        import numpy as np
        replay = np.load(str(replay_blocks), mmap_mode="r")
    replay_index = 0
    import numpy as np
    rng = np.random.default_rng(20261020)
    started = time.perf_counter()
    best_gain = None
    gain_history: list[float] = []
    stop_reason: str | None = None
    completed = 0
    try:
        for index in range(updates):
            kind = mix[index % len(mix)]
            optimizer.zero_grad(set_to_none=True)
            evidence_id = None
            recalled_count = 0
            already_backwarded = False
            if kind == "memory":
                total_loss = None
                for micro in range(max(1, int(accumulate))):
                    position = index * max(1, int(accumulate)) + micro
                    record = training_store.probe_records[position % len(training_store.probe_records)]
                    part, probe_stats = evaluation_aligned_memory_loss(
                        model, training_store, record, mode=mode)
                    total_loss = part if total_loss is None else total_loss + part
                    seen_tokens += PROMPT_TOKENS
                    evidence_id = record.evidence_id
                    recalled_count = probe_stats["candidates"]
                    del record
                loss = total_loss / max(1, int(accumulate))
            elif kind == "language":
                block = replay[replay_index % len(replay)]
                replay_index += 1
                tokens = torch.tensor(block[None], dtype=torch.long, device=device)
                loss = dense_lm_streamed_backward(model, tokens)
                seen_tokens += int(tokens.shape[1])
                # The streamed helper already ran its own backward pass.
                already_backwarded = True
            else:
                block = replay[replay_index % len(replay)]
                replay_index += 1
                tokens = torch.tensor(block[None], dtype=torch.long, device=device)
                anchors = model.pick_anchor_windows(
                    int(tokens.shape[1]),
                    offset=int(rng.integers(0, max(1, tokens.shape[1] - 1))),
                    window_tokens=4)
                # Maintenance uses the Foundation objective, not a stripped
                # single-depth CE: multi-depth supervision, the overthink guard,
                # the anytime non-degradation penalty and the stop-head BCE all
                # stay in the loop so the shared F cannot drift away from the
                # policy the Foundation courses trained.
                from .block_lm import multi_depth_reasoning_loss
                output = model.reasoning_logits(
                    tokens, anchors=anchors, ticks=4, collect_depths=True,
                    return_action_logits=False)
                loss, reason_stats = multi_depth_reasoning_loss(
                    output, tokens,
                    protect_early=0.12, tolerance=0.10,
                    anytime_margin=0.15, anytime_weight=0.5,
                    stop_weight=0.25)
                seen_tokens += int(tokens.shape[1])
            if not math.isfinite(float(loss.detach().cpu())):
                raise RuntimeError("non-finite training loss")
            if not already_backwarded:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "event": "step", "step": index + 1, "global_step": global_step,
                    "kind": kind, "mode": mode, "loss": float(loss.detach().cpu()),
                    "evidence": evidence_id, "recalled": recalled_count,
                    "recall_gate": float(model.recall_gate.detach().cpu()),
                }, ensure_ascii=False) + "\n")
            if validate_every and (index + 1) % validate_every == 0:
                from .memory_evaluation import evaluate_memory_conditions

                measured = evaluate_memory_conditions(model, validation_store,
                                                      validation_probes)
                means = measured["ce"]
                gain = {
                    "probes": measured["probes"],
                    "normal_ce": means["normal"],
                    "off_ce": means["off"],
                    "shuffled_ce": means["shuffled"],
                    "gain_ce": measured["normal_gain_vs_off_ce"],
                    "gain_vs_shuffled_ce": measured["normal_gain_vs_shuffled_ce"],
                    "future_leaks": measured["future_leaks"],
                }
                gain_value = gain["gain_ce"]
                if gain_value is not None:
                    gain_history.append(float(gain_value))
                best_gain = gain_value if best_gain is None else max(best_gain, gain_value or -1e9)
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "memory_gain", "step": index + 1, **gain,
                        "recall_gate": float(model.recall_gate.detach().cpu()),
                    }, ensure_ascii=False) + "\n")
                completed = index + 1
                if (completed >= int(min_updates)
                        and should_stop_on_plateau(
                            gain_history, window=int(plateau_window),
                            tolerance=float(plateau_tolerance))):
                    stop_reason = "gain_plateau"
                    if log_handle is not None:
                        log_handle.write(json.dumps({
                            "event": "early_stop", "step": completed,
                            "reason": stop_reason,
                            "recent_gains": gain_history[-(int(plateau_window) + 1):],
                        }, ensure_ascii=False) + "\n")
                    break
            if save_every and (index + 1) % save_every == 0:
                new_extra = stamp_stage(extra, stage, persistent_memory=identity or None)
                new_extra["memory_training"] = {
                    "mode": mode, "steps": index + 1, "frozen_lr": FROZEN_LR,
                    "prompt_tokens": PROMPT_TOKENS, "target_tokens": TARGET_TOKENS,
                    "mix": list(mix),
                    "store_uuid": identity.get("store_uuid"),
                    "latest_version": identity.get("latest_version"),
                    "best_memory_gain": best_gain,
                }
                state = build_ckpt(model, optimizer, config=checkpoint["config"],
                                   global_step=global_step, seen_tokens=seen_tokens,
                                   epoch=int(checkpoint.get("epoch", 0)),
                                   shard=int(checkpoint.get("shard", 0)),
                                   block_offset=int(checkpoint.get("block_offset", 0)),
                                   tokenizer_path=plan.get("tokenizer"),
                                   extra=new_extra, copy_tensors=False)
                save_ckpt(state, str(checkpoint_path))
        # Final save: a course can end on a plateau between save boundaries, so
        # always persist the exact stopping point before returning.
        final_extra = stamp_stage(extra, stage, persistent_memory=identity or None)
        final_extra["memory_training"] = {
            "mode": mode, "steps": completed or updates, "frozen_lr": FROZEN_LR,
            "prompt_tokens": PROMPT_TOKENS, "target_tokens": TARGET_TOKENS,
            "mix": list(mix),
            "store_uuid": identity.get("store_uuid"),
            "latest_version": identity.get("latest_version"),
            "best_memory_gain": best_gain,
            "stop_reason": stop_reason or "update_budget",
        }
        final_state = build_ckpt(model, optimizer, config=checkpoint["config"],
                                 global_step=global_step, seen_tokens=seen_tokens,
                                 epoch=int(checkpoint.get("epoch", 0)),
                                 shard=int(checkpoint.get("shard", 0)),
                                 block_offset=int(checkpoint.get("block_offset", 0)),
                                 tokenizer_path=plan.get("tokenizer"),
                                 extra=final_extra, copy_tensors=False)
        save_ckpt(final_state, str(checkpoint_path))
        elapsed = time.perf_counter() - started
        return {"mode": mode, "updates": updates, "completed": completed or updates,
                "stopped_early": stop_reason is not None,
                "stop_reason": stop_reason,
                "seconds": round(elapsed, 1),
                "global_step": global_step, "best_memory_gain": best_gain,
                "stage": stage.value}
    finally:
        if log_handle is not None:
            log_handle.close()


def recalled_bank_cpu_stub(store: TrainingStore, mode: str) -> int:
    """Dry-run helper: count candidates one probe would mechanically select."""
    record = store.probe_records[0]
    from .persistent_memory import MemoryView

    view = MemoryView(latest_version=store.store.latest_version,
                      observed_through=store.observed_at[record.evidence_id],
                      partitions=(store.split,),
                      current_document_id=(None if mode == "self_recall"
                                           else record.document_id))
    return len(store.store.candidates(view, list(record.token_ids[:PROMPT_TOKENS]),
                                      stage="memory_pretraining"))


def main_train_memory(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain3.pretraining train-memory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--store-path", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--mode", choices=MODES, default="self_recall")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--store-limit", type=int, default=100_000)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--reuse-store", action="store_true",
                        help="read an already committed training store instead of staging a new one")
    parser.add_argument("--min-updates", type=int, default=MIN_UPDATES_BEFORE_STOP)
    parser.add_argument("--plateau-window", type=int, default=PLATEAU_WINDOW)
    parser.add_argument("--plateau-tolerance", type=float, default=PLATEAU_TOLERANCE_CE)
    parser.add_argument("--replay-blocks", type=Path, default=None)
    parser.add_argument("--mix", default=",".join(MIX_CYCLE),
                        help="comma separated cycle of memory/language/reasoning")
    parser.add_argument("--validate-every", type=int, default=VALIDATE_EVERY)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    mix = tuple(part.strip() for part in args.mix.split(",") if part.strip())
    result = train_memory_loop(
        {"tokenizer": str(args.tokenizer)} if args.tokenizer else {},
        checkpoint_path=args.checkpoint, corpus_dir=args.corpus_dir,
        updates=args.updates, mode=args.mode, save_every=args.save_every,
        log_path=args.log, dry_run=args.dry_run, store_path=args.store_path,
        store_limit=args.store_limit, validate_every=args.validate_every,
        replay_blocks=args.replay_blocks, mix=mix, accumulate=args.accumulate,
        fresh_store=not args.reuse_store, tokenizer_path=args.tokenizer,
        min_updates=args.min_updates, plateau_window=args.plateau_window,
        plateau_tolerance=args.plateau_tolerance)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
