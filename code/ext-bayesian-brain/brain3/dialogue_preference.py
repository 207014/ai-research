"""Preference (DPO) training for the dialogue stage.

The SFT course teaches the behaviour; this course then pushes the policy toward
the chosen replies and away from the rejected ones in
`dialogue/extra/preference_pairs.jsonl` (800 pairs, each carry a rejection-code
reason).  Design choices that matter for THIS model:

* every pair may carry the SFT `row` (sessions/events); the prompt is then built
  by `encode_dialogue_prompt`, the same function the SFT course and the evaluation
  use.  The legacy plain `prompt` string stays only for hand-written pairs;
* only reply tokens are scored; the prompt is context, not supervision;
* the reference log-probabilities are computed once from the frozen starting
  weights and cached, so a second 1.5B model/optimizer never has to fit in the
  same GPU; the frozen cache is also what stops the reference from drifting;
* beta is a plan value (0.1); the learning rate stays frozen like the other
  dialogue work; a course ends on a preference-accuracy plateau.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

BETA = 0.1
FROZEN_LR = 2.8e-7
EOS_ID = 4
IGNORE = -100
MIN_UPDATES_BEFORE_STOP = 1_000
PLATEAU_WINDOW = 5
PLATEAU_TOLERANCE = 0.002


def prompt_prefix_ids(tokenizer, pair: dict[str, Any]) -> list[int]:
    """Prompt ids for one pair.

    When the pair carries a `row`, the prefix is built by
    `encode_dialogue_prompt` -- the single serialisation the SFT course and the
    evaluation use -- so DPO cannot teach a prompt format the model never sees
    at inference.  A plain `prompt` string is the legacy path for hand-written
    pairs only.
    """
    row = pair.get("row")
    if row:
        from .dialogue_training import encode_dialogue_prompt

        return list(encode_dialogue_prompt(tokenizer, row))
    return list(tokenizer.encode(f"用户：{pair.get('prompt', '')}\n小梦：").ids)


def pair_sequences(tokenizer, prompt_or_pair, reply: str | None = None, *,
                   reply_key: str = "chosen") -> tuple[list[int], list[int]]:
    """(ids, labels) with only the reply tokens (and its eos) supervised."""
    if isinstance(prompt_or_pair, dict):
        pair = prompt_or_pair
        prefix_ids = prompt_prefix_ids(tokenizer, pair)
        reply = pair.get(reply_key) or ""
    else:
        prefix_ids = list(tokenizer.encode(f"用户：{prompt_or_pair}\n小梦：").ids)
        reply = reply or ""
    reply_ids = list(tokenizer.encode(reply).ids) + [EOS_ID]
    ids = prefix_ids + reply_ids
    labels = [IGNORE] * len(ids)
    for position in range(len(prefix_ids) - 1, len(ids) - 1):
        labels[position] = ids[position + 1]
    return ids, labels


def sequence_logprob(model, ids: list[int], labels: list[int], device: str,
                    *, normalize: bool = True) -> torch.Tensor:
    """Mean per-token NLL of the reply (length-normalised).

    A plain sum gives longer replies a larger magnitude, so DPO on raw sums learns
    "shorter is better" and can drive the model to emit EOS after a few tokens
    (observed 2026-10-22: the policy collapsed to a 7-character reply).  The mean
    makes the preference depend on the content, not the length.
    """
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    labels_t = torch.tensor([labels], dtype=torch.long, device=device)
    logits = model.language_logits(tokens)
    log_probs = logits[0].log_softmax(-1)
    mask = labels_t[0] != IGNORE
    positions = mask.nonzero(as_tuple=True)[0]
    targets = labels_t[0][positions]
    picked = log_probs[positions, targets]
    total = -picked.sum()
    if normalize:
        return total / max(1, int(positions.numel()))
    return total


def dpo_loss(policy_chosen: float | torch.Tensor, policy_rejected: float | torch.Tensor,
             reference_chosen: float | torch.Tensor, reference_rejected: float | torch.Tensor,
             *, beta: float = BETA) -> tuple[torch.Tensor, bool]:
    """DPO loss for one pair plus whether the policy prefers the chosen reply.

    The four values are 0-dim tensors while training (the gradient has to reach
    the policy) and plain floats when reporting or in tests.  Convert instead of
    assuming, so the margin is always a tensor and both callers run the same
    arithmetic.
    """
    chosen = torch.as_tensor(policy_chosen)
    rejected = torch.as_tensor(policy_rejected)
    reference_chosen = torch.as_tensor(reference_chosen)
    reference_rejected = torch.as_tensor(reference_rejected)
    margin = (chosen - rejected) - (reference_chosen - reference_rejected)
    loss = -torch.nn.functional.logsigmoid(float(beta) * margin)
    return loss, bool(float(margin.detach()) > 0)


def load_pairs(path: Path) -> list[dict[str, Any]]:
    pairs = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    if not pairs:
        raise ValueError("no preference pairs")
    return pairs


def load_dialogue_checkpoint(path: Path):
    from .learning_stages import LearningStage, validate_checkpoint_contract

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(checkpoint.get("extra"))
    if stage is not LearningStage.DIALOGUE_POSTTRAINING:
        raise RuntimeError(f"preference trainer requires dialogue_posttraining, got {stage.value}")
    return checkpoint, stage


def train_preference_loop(
    plan: dict[str, Any],
    *,
    checkpoint_path: Path,
    pairs_path: Path,
    tokenizer_path: Path,
    updates: int,
    save_every: int,
    log_path: Path | None,
    dry_run: bool,
    beta: float = BETA,
    min_updates: int = MIN_UPDATES_BEFORE_STOP,
    plateau_window: int = PLATEAU_WINDOW,
    plateau_tolerance: float = PLATEAU_TOLERANCE,
    lr: float = FROZEN_LR,
    behavior_probe_file: Path | None = None,
    behavior_probe_every: int = 0,
    behavior_probe_count: int = 8,
) -> dict[str, Any]:
    from tokenizers import Tokenizer

    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import archive_checkpoint, build_ckpt, save_ckpt
    from .learning_stages import stamp_stage
    from .optim import DMLFriendlyAdamW

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint, stage = load_dialogue_checkpoint(checkpoint_path)
    pairs = load_pairs(pairs_path)
    if dry_run:
        ids, labels = pair_sequences(tokenizer, pairs[0], reply_key="chosen")
        return {"stage": stage.value, "pairs": len(pairs), "beta": beta,
                "first_pair_tokens": len(ids), "first_pair_supervised": sum(
                    1 for label in labels if label != IGNORE),
                "lr": FROZEN_LR}

    config = BlockLMConfig(**checkpoint["config"])
    model = Brain3BlockLM(config)
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    reference: dict[int, tuple[float, float]] = {}
    with torch.no_grad():
        for index, pair in enumerate(pairs):
            chosen_ids, chosen_labels = pair_sequences(tokenizer, pair, reply_key="chosen")
            rejected_ids, rejected_labels = pair_sequences(tokenizer, pair, reply_key="rejected")
            reference[index] = (
                sequence_logprob(model, chosen_ids, chosen_labels, device),
                sequence_logprob(model, rejected_ids, rejected_labels, device),
            )
    archive_checkpoint(checkpoint_path, label="dialogue_preference_start",
                       archive_dir=Path(checkpoint_path).parent / "archive")
    model.train()
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    saved_optimizer = checkpoint.get("optimizer")
    if saved_optimizer and len(saved_optimizer.get("param_groups", ())) == len(optimizer.param_groups):
        optimizer.load_state_dict(saved_optimizer)
    for group in optimizer.param_groups:
        group["lr"] = float(lr)
    extra = dict(checkpoint.get("extra") or {})
    identity = extra.get("persistent_memory") or {}
    global_step = int(checkpoint.get("global_step", 0))
    seen_tokens = int(checkpoint.get("seen_tokens", 0))
    rng = random.Random(20261020)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    log_handle = log_path.open("a", encoding="utf-8") if log_path else None
    accuracy_means: list[float] = []
    recent_preferred: list[bool] = []
    stop_reason: str | None = None
    completed = 0
    try:
        for step in range(updates):
            index = order[step % len(order)]
            pair = pairs[index]
            chosen_ids, chosen_labels = pair_sequences(tokenizer, pair, reply_key="chosen")
            rejected_ids, rejected_labels = pair_sequences(tokenizer, pair, reply_key="rejected")
            policy_chosen = sequence_logprob(model, chosen_ids, chosen_labels, device)
            policy_rejected = sequence_logprob(model, rejected_ids, rejected_labels, device)
            ref_chosen, ref_rejected = reference[index]
            loss, preferred = dpo_loss(policy_chosen, policy_rejected,
                                       ref_chosen, ref_rejected, beta=beta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            seen_tokens += len(chosen_ids) + len(rejected_ids)
            completed = step + 1
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "event": "step", "step": completed, "global_step": global_step,
                    "pair": index, "loss": float(loss.detach().cpu()),
                    "preferred": preferred, "beta": beta,
                }, ensure_ascii=False) + "\n")
            recent_preferred.append(bool(preferred))
            if len(recent_preferred) > 100:
                recent_preferred.pop(0)
            if completed % 100 == 0:
                mean = sum(recent_preferred) / len(recent_preferred)
                accuracy_means.append(mean)
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "accuracy", "step": completed,
                        "recent_mean": mean,
                    }, ensure_ascii=False) + "\n")
                if (completed >= min_updates
                        and len(accuracy_means) > plateau_window
                        and (accuracy_means[-1]
                             - accuracy_means[-plateau_window]) < plateau_tolerance):
                    stop_reason = "accuracy_plateau"
                    break
            if (behavior_probe_every and completed % int(behavior_probe_every) == 0):
                from .dialogue_training import _load_probe_rows, run_behavior_probe

                probe_rows = _load_probe_rows(behavior_probe_file, behavior_probe_count)
                greedy = run_behavior_probe(model, tokenizer, probe_rows, device=device)
                sampled = run_behavior_probe(model, tokenizer, probe_rows, device=device,
                                             temperature=0.8, top_p=0.9)
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "behavior_probe", "step": completed,
                        "greedy": greedy, "sampled": sampled,
                    }, ensure_ascii=False) + "\n")
                model.train()
                if (sampled["question_rate"] < 0.05
                        and sampled["repeated_8gram_share"] > 0.35):
                    raise RuntimeError(
                        "preference course collapsed behaviour under sampling "
                        f"(question rate {sampled['question_rate']:.0%}, repeated "
                        f"8-gram share {sampled['repeated_8gram_share']:.0%}); "
                        "stop the course")
            if save_every and completed % save_every == 0:
                _save(model, optimizer, checkpoint, identity, stage, plan,
                      global_step, seen_tokens, checkpoint_path,
                      completed, recent_preferred, stop_reason, beta, lr)
        _save(model, optimizer, checkpoint, identity, stage, plan,
              global_step, seen_tokens, checkpoint_path,
              completed, recent_preferred, stop_reason, beta, lr)
        return {"stage": stage.value, "completed": completed, "pairs": len(pairs),
                "stopped_early": stop_reason is not None, "stop_reason": stop_reason,
                "recent_preference_rate": (sum(recent_preferred) / max(1, len(recent_preferred))),
                "global_step": global_step, "beta": beta}
    finally:
        if log_handle is not None:
            log_handle.close()


def _save(model, optimizer, checkpoint, identity, stage, plan, global_step,
          seen_tokens, checkpoint_path, completed, recent_preferred, stop_reason,
          beta, lr: float = FROZEN_LR) -> None:
    from .checkpoint import build_ckpt, save_ckpt
    from .learning_stages import stamp_stage

    extra = dict(checkpoint.get("extra") or {})
    new_extra = stamp_stage(extra, stage, persistent_memory=identity or None)
    new_extra["preference_training"] = {
        "steps": completed, "beta": beta, "frozen_lr": float(lr),
        "recent_preference_rate": (sum(recent_preferred) / max(1, len(recent_preferred))),
        "stop_reason": stop_reason or "update_budget",
    }
    state = build_ckpt(model, optimizer, config=checkpoint["config"],
                       global_step=global_step, seen_tokens=seen_tokens,
                       epoch=int(checkpoint.get("epoch", 0)),
                       shard=int(checkpoint.get("shard", 0)),
                       block_offset=int(checkpoint.get("block_offset", 0)),
                       tokenizer_path=plan.get("tokenizer"),
                       extra=new_extra, copy_tensors=False)
    save_ckpt(state, str(checkpoint_path))


def main_train_preference(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain3.pretraining train-preference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--behavior-probe-file", type=Path, default=None,
                        help="jsonl rows used by the collapse sentinel")
    parser.add_argument("--behavior-probe-every", type=int, default=0)
    parser.add_argument("--behavior-probe-count", type=int, default=8)
    parser.add_argument("--lr", type=float, default=FROZEN_LR,
                        help="preference-course learning rate; the SFT dialogue "
                             "course uses its own (1e-6), DPO can start at 5e-7")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = train_preference_loop(
        {"tokenizer": str(args.tokenizer)},
        checkpoint_path=args.checkpoint, pairs_path=args.pairs,
        tokenizer_path=args.tokenizer, updates=args.updates,
        save_every=args.save_every, log_path=args.log, dry_run=args.dry_run,
        lr=args.lr,
        behavior_probe_file=args.behavior_probe_file,
        behavior_probe_every=args.behavior_probe_every,
        behavior_probe_count=args.behavior_probe_count,
        beta=args.beta)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
