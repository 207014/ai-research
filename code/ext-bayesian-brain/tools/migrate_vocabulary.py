"""Prepare/calibrate one vocabulary staging transaction; no implicit promotion."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from brain3.checkpoint import save_ckpt, build_ckpt
from brain3.pretraining import load_runtime, corpus_assets
from brain3.vocabulary import prepare_checkpoint_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "calibrate"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--memory-limit-gib", type=float, default=15.0)
    args = parser.parse_args()
    if args.staging.resolve() == args.checkpoint.resolve():
        raise ValueError("migration must use a staging path before atomic promotion")
    receipt = json.loads(args.expansion.read_text(encoding="utf-8"))
    if args.action == "prepare":
        if args.staging.exists():
            raise FileExistsError(args.staging)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        state = prepare_checkpoint_state(raw, receipt,
            json.loads(args.tokenizer.read_text(encoding="utf-8")),
            hashlib.sha256(args.tokenizer.read_bytes()).hexdigest())
        save_ckpt(state, str(args.staging), stream_tensors=True)
        print("VOCABULARY_STAGED", args.staging, flush=True)
        return
    if args.plan is None:
        raise ValueError("calibration requires the new course plan")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if Path(plan["tokenizer"]).resolve() != args.tokenizer.resolve():
        raise ValueError("calibration plan tokenizer differs")
    corpus, arrays = corpus_assets(plan)
    model, optimizer, rng, device, checkpoint = load_runtime(args.staging, plan)
    record = dict(checkpoint["extra"]["vocabulary_migration"])
    if record["status"] != "requires_bias_calibration" or record["expansion_identity"] != receipt["identity"]:
        raise ValueError("staging transaction is not ready for calibration")
    old_size = receipt["old_size"]
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    differences, labels = [], []
    start = 0
    observed_tokens = 0
    # Only training blocks determine initialization. No heldout gradient or
    # heldout target is used to fit the new-token group probability mass.
    with torch.no_grad():
        for domain in corpus["val_blocks_interleaved_across"]:
            count = corpus["quota_train_blocks"][domain]
            for offset in (0, min(97, count - 1)):
                x = torch.from_numpy(np.array(arrays["train"][start + offset:start + offset + 1], dtype=np.int64)).to(device)
                states = model.encode_causal_sequence(x)
                positions = torch.arange(31, x.shape[1] - 1, 64, device=device)
                logits = model.lm_head(states[:, positions]).reshape(-1, model.config.vocab_size)
                difference = torch.logsumexp(logits[:, old_size:], -1) - torch.logsumexp(logits[:, :old_size], -1)
                differences.append(difference.double().cpu())
                labels.append((x[:, positions + 1].reshape(-1) >= old_size).double().cpu())
                observed_tokens += x.numel()
            start += count
        difference = torch.cat(differences)
        target = torch.cat(labels).mean().clamp(1e-5, 1 - 1e-5)
        low, high = -40., 40.
        before = float(torch.sigmoid(difference).mean())
        for _ in range(64):
            midpoint = (low + high) / 2
            if torch.sigmoid(difference + midpoint).mean() < target:
                low = midpoint
            else:
                high = midpoint
        shift = (low + high) / 2
        model.lm_head.bias[old_size:].add_(shift)
        after = float(torch.sigmoid(difference + shift).mean())
    record.update(status="bias_calibrated_requires_training_adaptation",
                  calibration_role="training_only_scalar_initialization",
                  calibration_prediction_positions=int(difference.numel()),
                  calibration_observed_tokens=observed_tokens,
                  training_new_token_fraction=float(target), new_token_mass_before=before,
                  new_token_mass_after=after, new_bias_shift=shift,
                  calibration_peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3)
    from brain3.train_block import dense_lm_streamed_backward
    from brain3.train_telemetry import gradient_measurement
    from brain3.block_lm import multi_depth_reasoning_loss, causal_rejection_reasoning_loss
    from brain3.pretraining_policy import REASONING_PROTECT_EARLY

    model.train()
    initialization_lr = float(plan["course_start_lr"])
    for group in optimizer.param_groups:
        group['lr'] = initialization_lr
    updates = []
    for mode, index in [('language', 1), ('reasoning', corpus['quota_train_blocks']['chinese'] + 1)]:
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        x = torch.from_numpy(np.array(arrays['train'][index:index + 1], dtype=np.int64)).to(device)
        if mode == 'language':
            loss = dense_lm_streamed_backward(model, x)
        else:
            anchors = model.pick_anchor_windows(x.shape[1], 0, window_tokens=plan['reasoning_rejection_window_tokens'])
            output = model.reasoning_logits(x, ticks=8, anchors=anchors, collect_depths=True)
            base_loss, _ = multi_depth_reasoning_loss(output, x, protect_early=REASONING_PROTECT_EARLY, record_stats=False)
            replay_loss, _ = causal_rejection_reasoning_loss(output, x,
                candidate_depths=tuple(plan['reasoning_adaptive_ticks']),
                window_tokens=plan['reasoning_rejection_window_tokens'],
                min_gain_ce=plan['reasoning_rejection_min_gain_ce'], record_stats=False)
            loss = base_loss + plan['reasoning_rejection_weight'] * replay_loss
            loss.backward()
            del output, base_loss, replay_loss
        gradient = gradient_measurement(model, clip_rms=plan['max_grad_rms'],
            emergency_clip_norm=plan['emergency_grad_norm'], measured_loss=loss)
        optimizer.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**3
        updates.append({'mode': mode, 'ticks': 8 if mode == 'reasoning' else 0,
                        'loss': float(gradient['measured_loss']), 'seconds': time.monotonic() - started,
                        'peak_gpu_gib': peak})
        if peak > args.memory_limit_gib:
            raise RuntimeError('migration offload profile exceeds the local-memory acceptance budget')
        print('MIGRATION_UPDATE', json.dumps(updates[-1]), flush=True)
    optimizer.zero_grad(set_to_none=True)
    record.update(status='initialized_and_bounded_updates_passed', initialization_lr=initialization_lr,
                  post_initialization_training_updates=len(updates), updates=updates,
                  offloaded_optimizer_states=sum(optimizer.offloads(p) for p in optimizer.state),
                  gpu_memory_acceptance_gib=args.memory_limit_gib,
                  memory_evidence='CUDA allocated peak, not a DirectML 16GB hardware measurement')
    checkpoint["extra"]["vocabulary_migration"] = record
    state = build_ckpt(model, optimizer, config=model.config,
        global_step=checkpoint["global_step"] + len(updates), seen_tokens=checkpoint["seen_tokens"] + observed_tokens + len(updates) * corpus['block'],
        epoch=checkpoint["epoch"], shard=checkpoint["shard"], block_offset=checkpoint["block_offset"],
        tokenizer_path=str(args.tokenizer), data_rng=rng, extra=checkpoint["extra"], copy_tensors=False)
    del checkpoint
    gc.collect()
    save_ckpt(state, str(args.staging), stream_tensors=True)
    args.staging.with_suffix(args.staging.suffix + ".receipt.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("VOCABULARY_BIAS_CALIBRATED", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
