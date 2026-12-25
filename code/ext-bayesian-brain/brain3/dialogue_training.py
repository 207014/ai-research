"""Dialogue post-training (SFT) trainer for the single Brain3 checkpoint.

Historical stage implementation; do not use it as a standalone current
training entry.  The current execution and admission contract is
`docs/UNIFIED_TRAINING_PLAN.md`; this module remains available where the
unified trainer explicitly delegates dialogue-stage work.

* input text uses plain role prefixes — the 128k tokenizer has no role special
  tokens, and the vocabulary must never change;
* the loss is a masked CE: only assistant content and the closing <eos> (id 4)
  are supervised, every role prefix / user turn / system turn is -100;
* windows are 4096 tokens with a 384-token context overlap for training; the
  overlap is context only and a supervised token is never counted twice;
* packing puts at most two samples into one window (two different users);
* every 16 dialogue updates one replay step runs on the clean four-domain
  corpus, using 4 language : 1 reasoning inside the replay stream;
* the learning rate stays frozen for the first dialogue course.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch

WINDOW_TOKENS = 4096
OVERLAP_TOKENS = 384
PACK_CAP = 2
REPLAY_EVERY = 16
FROZEN_LR = 2.8e-7
# The dialogue stage must actually change behaviour: at the frozen body LR
# (2.8e-7) 20k steps moved dev CE by only 0.16 and the model still replied
# with pretraining essay text.  The dialogue course gets its own rate.
DIALOGUE_LR = 2.0e-6
EOS_ID = 4
IGNORE = -100
# One serialisation, two readers: the SFT course supervises the assistant body,
# the evaluation harness asks the model with the same bytes.  Both literals live
# here so a prompt can never drift from the course that produced the weights.
ASSISTANT_PREFIX = "小梦："
HEADER_TEMPLATE = "当前时间={started_at}；用户={user_id}\n"
# 记忆证据块：训练与评测共用同一段文本（"序列化同源"也适用于记忆）。
MEMORY_HEADER = "记忆证据："
ROLE_PREFIXES = {"user": "用户", "system": "系统", "tool": "工具"}


def _training_autocast(amp: str, device: str):
    """bf16 autocast for the forward/backward calls (fp32 master weights).

    2026-10-22：训练循环里一处 autocast 都没有，5090 的 bf16 tensor core 完全
    没用上；默认 off 保持旧行为，显式 --amp bf16 才启用。
    """
    import contextlib

    if str(amp).lower() in ("bf16", "bfloat16"):
        return torch.autocast(device_type=("cuda" if device == "cuda" else "cpu"),
                              dtype=torch.bfloat16)
    return contextlib.nullcontext()


def repeated_token_positions(tokens: list[int], *, n: int = 3) -> list[int]:
    """Positions that complete an n-gram already seen earlier in the sequence.

    Captures the observed pathology ("那这次是…" / "按钮" loops) whether the repeat
    is immediate or separated by a few junk tokens. A token at `position` is
    flagged when tokens[position-n+1:position+1] appeared anywhere earlier.
    """
    positions: list[int] = []
    seen: set[tuple[int, ...]] = set()
    for position in range(n - 1, len(tokens)):
        gram = tuple(tokens[position - n + 1:position + 1])
        if gram in seen:
            positions.append(position)
        else:
            seen.add(gram)
    return positions


def unlikelihood_penalty(model, prompt: list[int], generated: list[int], *,
                         device: str, amp: str = "off", n: int = 3,
                         temperature: float = 0.0, seed: int = 0,
                         max_positions: int = 6):
    """Penalise tokens the model itself puts into a repetition loop.

    Human speakers hear themselves repeat and stop; a teacher-forced model never
    visits its own bad prefixes. This step first lets the model free-run a short
    greedy continuation, then pushes down the probability of every token that
    repeats the previous n-gram (the standard unlikelihood objective).
    """
    tokens = list(prompt)
    with torch.no_grad():
        for _ in range(int(len(generated))):
            batch = torch.tensor([tokens], dtype=torch.long, device=device)
            with _training_autocast(amp, device):
                logits = model.language_logits(batch)
            step_logits = logits[0, -1].float()
            if temperature > 0:
                generator = torch.Generator(device="cpu").manual_seed(
                    int(seed) * 1000 + len(tokens))
                probabilities = torch.softmax(step_logits / temperature, dim=-1).cpu()
                tokens.append(int(torch.multinomial(probabilities, 1, generator=generator)))
            else:
                tokens.append(int(step_logits.argmax()))
    positions = repeated_token_positions(tokens, n=n)[:int(max_positions)]
    if not positions:
        return None
    penalty = None
    for position in positions:
        prefix = torch.tensor([tokens[:position]], dtype=torch.long, device=device)
        with _training_autocast(amp, device):
            logits = model.language_logits(prefix)
        probability = torch.softmax(logits[0, -1].float(), dim=-1)[tokens[position]]
        term = -torch.log(torch.clamp(1.0 - probability, min=1e-6))
        penalty = term if penalty is None else penalty + term
    return penalty / len(positions)


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def memory_evidence_texts(row: dict[str, Any]) -> list[str]:
    """Evidence lines a row recalls, in a stable order (never supervised)."""
    evidence = row.get("recalled_memory") or []
    texts: list[str] = []
    for item in evidence:
        text = item if isinstance(item, str) else str(item.get("text") or "")
        text = " ".join(text.split())
        if text:
            texts.append(text)
    return texts


def encode_memory_block(tokenizer, texts: list[str]) -> list[int]:
    """Serialised evidence block; the single place training and eval agree."""
    if not texts:
        return []
    body = MEMORY_HEADER + "\n" + "".join(f"- {text}\n" for text in texts)
    return _encode(tokenizer, body)


def stream_tokens_and_labels(tokenizer, row: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Deterministic dialogue serialisation + supervision mask (plan §B.1.1/2)."""
    ids: list[int] = []
    labels: list[int] = []
    memory_ids = encode_memory_block(tokenizer, memory_evidence_texts(row))
    sessions = row.get("sessions") or []
    if not sessions:
        raise ValueError("sample has no sessions")
    header = HEADER_TEMPLATE.format(started_at=sessions[0].get("started_at", ""),
                                    user_id=row.get("user_id", ""))
    header_ids = _encode(tokenizer, header)
    ids.extend(header_ids)
    labels.extend([IGNORE] * len(header_ids))
    session_index: dict[str, int] = {}
    for index, session in enumerate(sessions):
        session_index[str(session.get("session_id"))] = index
    seen: set[str] = set()
    last_session_id = (str((sessions[-1] or {}).get("session_id"))
                       if sessions else None)
    memory_emitted = False
    for event in row.get("events") or []:
        session_id = str(event.get("session_id"))
        if session_id not in seen:
            seen.add(session_id)
            # 召回证据要紧挨着"被问的那一段"：放在最后一个会话的开头
            # （评测行只有一个会话=最近一轮，训练行是第二段会话）。
            if memory_ids and session_id == last_session_id:
                ids.extend(memory_ids)
                labels.extend([IGNORE] * len(memory_ids))
                memory_emitted = True
            if session_index.get(session_id, 0) > 0:
                marker = f"[新会话]{event.get('observed_time', '')}\n"
                marker_ids = _encode(tokenizer, marker)
                ids.extend(marker_ids)
                labels.extend([IGNORE] * len(marker_ids))
        role = event.get("role")
        content = str(event.get("content") or "")
        if role == "assistant":
            prefix = _encode(tokenizer, ASSISTANT_PREFIX)
            body = _encode(tokenizer, content)
            ids.extend(prefix)
            labels.extend([IGNORE] * len(prefix))
            ids.extend(body)
            if event.get("train_target") is True:
                labels.extend(body)
            else:
                labels.extend([IGNORE] * len(body))
            ids.append(EOS_ID)
            if event.get("train_target") is True:
                labels.append(EOS_ID)
            else:
                labels.append(IGNORE)
        elif role in ROLE_PREFIXES:
            text = f"{ROLE_PREFIXES[role]}：{content}\n"
        else:
            raise ValueError(f"unknown role {role!r}")
        piece = _encode(tokenizer, text) if role != "assistant" else []
        if role != "assistant":
            ids.extend(piece)
            labels.extend([IGNORE] * len(piece))
    if memory_ids and not memory_emitted:
        # 没有事件落入最后会话时，退化为放在末尾（仍紧挨助手前缀）。
        ids.extend(memory_ids)
        labels.extend([IGNORE] * len(memory_ids))
    return ids, labels


def encode_dialogue_prompt(tokenizer, row: dict[str, Any]) -> list[int]:
    """Token ids of the exact SFT prompt for one conversation.

    The trainer serialises a sample as ``[history][小梦：][reply][<eos>]`` and
    supervises only the reply.  Asking the trained model therefore means
    feeding back ``[history][小梦：]`` — the same bytes, in the same order, from
    the same function.  The evaluation harness must not rebuild that string by
    hand: an earlier hand-written prompt disagreed with the course in three
    places (role header, session markers, assistant boundaries) and reported
    0% for every checkpoint that had actually learned the format.

    ``row`` must end with a non-assistant event (the probe user turn); the
    history events that precede it are serialised exactly as training did.
    """
    events = row.get("events") or []
    if events and str(events[-1].get("role")) == "assistant":
        raise ValueError("prompt row must end with a non-assistant probe event")
    history, _labels = stream_tokens_and_labels(tokenizer, row)
    return history + _encode(tokenizer, ASSISTANT_PREFIX)


def build_windows(ids: list[int], labels: list[int], *,
                  window: int = WINDOW_TOKENS,
                  overlap: int = OVERLAP_TOKENS) -> list[dict[str, Any]]:
    """Cut one stream into windows without ever supervising a token twice.

    Position t supervises token t+1, so a window of `window` tokens can only
    supervise positions 0..window-2.  The next window starts `overlap` tokens
    earlier and resumes supervision at its last overlap position, which is
    exactly the one position the previous window could not compute.
    """
    windows = []
    start = 0
    supervise_from = 0
    total = len(ids)
    while start < total:
        end = min(start + window, total)
        continues = end < total
        window_ids = ids[start:end]
        window_labels = [IGNORE] * len(window_ids)
        for offset in range(len(window_ids)):
            absolute = start + offset
            if absolute < supervise_from:
                continue
            if absolute + 1 >= total:
                continue
            # The last position of a non-final window can only be supervised by
            # the next window (which starts there); supervising it here too
            # would double-count it.
            if continues and absolute == end - 1:
                continue
            if labels[absolute] != IGNORE:
                window_labels[offset] = labels[absolute]
        windows.append({"start": start, "end": end,
                        "ids": window_ids, "labels": window_labels})
        if not continues:
            break
        next_start = end - overlap
        supervise_from = next_start + overlap - 1
        start = next_start
    return windows


def pack_windows(windows: Iterable[dict[str, Any]], *, pack_cap: int = PACK_CAP,
                 window: int = WINDOW_TOKENS) -> list[dict[str, Any]]:
    """Deterministic packing: <= pack_cap samples, different users, <= window."""
    ordered = sorted(windows, key=lambda item: hashlib.sha256(
        f"pack|{item.get('sample_id')}|{item.get('user_id')}|{item.get('start')}".encode()).hexdigest())
    packed = []
    batch: list[dict[str, Any]] = []
    for item in ordered:
        if len(item["ids"]) > window:
            raise ValueError("single window exceeds the 4096-token limit")
        users = {entry.get("user_id") for entry in batch}
        total = sum(len(entry["ids"]) for entry in batch)
        if batch and (len(batch) >= pack_cap
                      or item.get("user_id") in users
                      or total + len(item["ids"]) > window):
            packed.append(_merge(batch, window))
            batch = []
        batch.append(item)
    if batch:
        packed.append(_merge(batch, window))
    return packed


def _merge(batch: list[dict[str, Any]], window: int) -> dict[str, Any]:
    ids: list[int] = []
    labels: list[int] = []
    users = []
    for item in batch:
        ids.extend(item["ids"])
        labels.extend(item["labels"])
        users.append(item.get("user_id"))
    if len(ids) > window:
        raise ValueError("packed window exceeds the 4096-token limit")
    padding = window - len(ids)
    ids.extend([0] * padding)
    labels.extend([IGNORE] * padding)
    return {"ids": ids, "labels": labels, "users": users}


def _iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line:
                yield json.loads(line)


# Weighted source mix, bounded by how much unique material each pool actually
# has.  The target shares are the data spec's 40/15/20/25, but a pool that can
# only fill a smaller share without repeating the same window more than
# REPEAT_CAP times per epoch is capped there and the deficit is redistributed
# over the pools that still have room.  Sampling the same 656 hand-written
# windows 11x per epoch would memorise them instead of learning the behaviour.
SOURCE_TARGETS = {"handwritten": 0.40, "cleaned": 0.15,
                  "mined": 0.20, "distilled": 0.25}
DISTILLED_SHARE_CAP = 0.25
REPEAT_CAP_PER_EPOCH = 3
LONG_REPLY_MIN = 151
LONG_REPLY_MAX = 800
LONG_SLOT_EVERY = 4


def planned_source_counts(dataset: dict[str, Any], *,
                          targets: dict[str, float] | None = None,
                          repeat_cap: int = REPEAT_CAP_PER_EPOCH,
                          distilled_cap: float = DISTILLED_SHARE_CAP,
                          cycle_length: int = 100) -> dict[str, int]:
    """Per-cycle draw counts that respect both the target shares and supply."""
    targets = dict(SOURCE_TARGETS if targets is None else targets)
    groups = dataset["groups"]
    present = [name for name in groups if groups[name]]
    if not present:
        raise ValueError("empty dialogue dataset")
    total_windows = sum(len(groups[name]) for name in present)
    caps: dict[str, int] = {}
    for name in present:
        replay_cap = repeat_cap * len(groups[name]) / total_windows
        cap = replay_cap
        if name == "distilled":
            cap = min(cap, distilled_cap)
        caps[name] = max(1, int(cap * cycle_length))
    counts = {}
    for name in present:
        share = targets.get(name, 0.0)
        counts[name] = max(0, int(round(share * cycle_length)))
    deficit = cycle_length - sum(counts.values())
    order = sorted(present, key=lambda name: counts[name], reverse=True)
    for index in range(abs(deficit)):
        name = order[index % len(order)]
        counts[name] += 1 if deficit > 0 else -1
    # Move excess over a supply cap to pools that still have room, proportional
    # to how much unique material they own.
    for _ in range(8):
        excess = {name: max(0, counts[name] - caps[name]) for name in present}
        total_excess = sum(excess.values())
        if total_excess == 0:
            break
        for name, value in excess.items():
            counts[name] -= value
        eligible = [name for name in present if counts[name] < caps[name]]
        if not eligible:
            break
        weights = {name: len(groups[name]) for name in eligible}
        weight_sum = sum(weights.values()) or 1
        distributed = 0
        for name in eligible:
            add = int(round(total_excess * weights[name] / weight_sum))
            add = min(add, caps[name] - counts[name])
            counts[name] += add
            distributed += add
        remaining = total_excess - distributed
        cursor = 0
        while remaining > 0 and cursor < 1000:
            name = eligible[cursor % len(eligible)]
            if counts[name] < caps[name]:
                counts[name] += 1
                remaining -= 1
            cursor += 1
    return counts


def build_source_schedule(counts: dict[str, int]) -> tuple[str, ...]:
    """Evenly interleaved, deterministic ordering of the per-cycle draws."""
    slots = []
    for name, count in counts.items():
        for index in range(count):
            slots.append((((index + 0.5) / max(1, count)), name))
    slots.sort(key=lambda item: (item[0], item[1]))
    return tuple(name for _fraction, name in slots)


def source_group(row: dict[str, Any]) -> str:
    source = str(row.get("source_batch") or "")
    if source.startswith("batch_"):
        return "handwritten"
    if source == "distilled_pool_v2":
        return "distilled"
    if source in ("pool", "distilled_pool"):
        return "mined"
    return "cleaned"


def _longest_assistant(row: dict[str, Any]) -> int:
    lengths = [len(str(event.get("content") or ""))
               for event in row.get("events") or []
               if event.get("role") == "assistant"]
    return max(lengths) if lengths else 0


def _load_probe_rows(path: Path, count: int) -> list[dict]:
    """Read probe rows from a jsonl file, keeping only the first `count`."""
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= int(count):
                break
    return rows


def build_dataset(tokenizer, data_path: Path, *, limit: int | None = None,
                  window_tokens: int = WINDOW_TOKENS, overlap: int = OVERLAP_TOKENS,
                  pack_cap: int = PACK_CAP) -> dict[str, Any]:
    """Group windows by source and by long-reply pool for weighted sampling.

    `window` is the training sequence length.  Dialogue samples are short (a
    supervised reply averages ~160 tokens, a whole sample ~700), so a 4096
    window ends up 90% padding and the old course paid for that: 354 supervised
    tokens per step.  A 2048 window with two samples per window doubles the
    supervised density (700/step) without changing the local context each reply
    sees, because the encoder is strictly causal and the padded tail is never
    supervised.
    """
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in
                                               ("handwritten", "cleaned", "mined", "distilled")}
    long_groups: dict[str, list[dict[str, Any]]] = {name: [] for name in groups}
    for index, row in enumerate(_iter_rows(data_path)):
        if limit is not None and index >= limit:
            break
        group = source_group(row)
        ids, labels = stream_tokens_and_labels(tokenizer, row)
        windows = build_windows(ids, labels, window=int(window_tokens), overlap=int(overlap))
        longest = _longest_assistant(row)
        for window in windows:
            window["sample_id"] = row.get("sample_id")
            window["user_id"] = row.get("user_id")
            window["training_purpose"] = row.get("training_purpose")
            window["source_group"] = group
            groups[group].append(window)
            if LONG_REPLY_MIN <= longest <= LONG_REPLY_MAX:
                long_groups[group].append(window)
    packed = {name: pack_windows(items, pack_cap=int(pack_cap), window=int(window_tokens))
              for name, items in groups.items() if items}
    packed_long = {name: pack_windows(items, pack_cap=int(pack_cap),
                                      window=int(window_tokens))
                   for name, items in long_groups.items() if items}
    return {"groups": packed, "long": packed_long}


def _load_checkpoint(path: Path):
    from .learning_stages import LearningStage, validate_checkpoint_contract
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(checkpoint.get("extra"))
    if stage is not LearningStage.DIALOGUE_POSTTRAINING:
        raise RuntimeError(
            f"dialogue trainer requires a dialogue_posttraining checkpoint, got {stage.value}; "
            "finish the memory stage and promote first")
    return checkpoint, stage


def train_dialogue_loop(
    plan: dict[str, Any],
    *,
    checkpoint_path: Path,
    data_path: Path,
    tokenizer_path: Path,
    updates: int,
    save_every: int,
    log_path: Path | None,
    dry_run: bool,
    replay_blocks: Path | Sequence[Path] | None = None,
    dev_data_path: Path | None = None,
    validate_every: int = 0,
    lr: float = DIALOGUE_LR,
    plastic_grow_threshold: float = 0.0,
    plastic_grow_count: int = 8,
    replay_pool: int = 0,
    replay_every: int = REPLAY_EVERY,
    language_per_dialogue: int = 0,
    language_val_blocks: Path | None = None,
    validate_language_every: int = 0,
    replay_shuffle: bool = False,
    language_lr: float | None = None,
    distilled_share: float = DISTILLED_SHARE_CAP,
    window_tokens: int = WINDOW_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    pack_cap: int = PACK_CAP,
    batch_size: int = 1,
    behavior_probe_rows: list[dict] | None = None,
    behavior_probe_every: int = 0,
    behavior_probe_file: Path | None = None,
    behavior_probe_count: int = 8,
    amp: str = "off",
    unlikelihood_every: int = 0,
    unlikelihood_weight: float = 0.2,
) -> dict[str, Any]:
    from tokenizers import Tokenizer

    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import archive_checkpoint, build_ckpt, save_ckpt
    from .learning_stages import stamp_stage
    from .optim import DMLFriendlyAdamW
    from .train_block import dense_lm_streamed_backward, dense_lm_streamed_eval_nll

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint, stage = _load_checkpoint(checkpoint_path)
    if dry_run:
        dataset = build_dataset(tokenizer, data_path, limit=200,
                                window_tokens=int(window_tokens),
                                overlap=int(overlap_tokens), pack_cap=int(pack_cap))
        supervised = sum(sum(1 for label in item["labels"] if label != IGNORE)
                         for items in dataset["groups"].values() for item in items)
        counts = planned_source_counts(dataset, distilled_cap=float(distilled_share))
        dev_windows = 0
        if dev_data_path is not None:
            dev_dataset = build_dataset(tokenizer, dev_data_path, limit=200)
            dev_windows = sum(len(items) for items in dev_dataset["groups"].values())
        return {"stage": stage.value,
                "windows": sum(len(items) for items in dataset["groups"].values()),
                "source_windows": {name: len(items) for name, items in dataset["groups"].items()},
                "long_windows": {name: len(items) for name, items in dataset["long"].items()},
                "planned_source_counts": counts, "dev_windows": dev_windows,
                "validate_every": validate_every,
                "supervised_tokens": supervised,
                "lr": float(lr), "window_tokens": int(window_tokens),
                "overlap_tokens": int(overlap_tokens), "pack_cap": int(pack_cap),
                "replay_every": int(replay_every),
                "language_per_dialogue": int(language_per_dialogue),
                "language_val_blocks": (str(language_val_blocks)
                                        if language_val_blocks is not None else None),
                "validate_language_every": int(validate_language_every),
                "replay_shuffle": bool(replay_shuffle),
                "batch_size": int(batch_size),
                "behavior_probe_every": int(behavior_probe_every),
                "language_lr": float(language_lr if language_lr is not None else lr),
                "distilled_share": float(distilled_share)}
    config = BlockLMConfig(**checkpoint["config"])
    model = Brain3BlockLM(config)
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    saved_optimizer = checkpoint.get("optimizer")
    if saved_optimizer and len(saved_optimizer.get("param_groups", ())) == len(optimizer.param_groups):
        optimizer.load_state_dict(saved_optimizer)
    for group in optimizer.param_groups:
        group["lr"] = float(lr)
    dataset = build_dataset(tokenizer, data_path, window_tokens=int(window_tokens),
                            overlap=int(overlap_tokens), pack_cap=int(pack_cap))
    probe_rows: list[dict] = list(behavior_probe_rows or [])
    if behavior_probe_every and behavior_probe_file is not None:
        probe_rows = _load_probe_rows(behavior_probe_file, behavior_probe_count)
    dev_windows: list[dict] = []
    if dev_data_path is not None:
        dev_dataset = build_dataset(tokenizer, dev_data_path,
                                    window_tokens=int(window_tokens),
                                    overlap=int(overlap_tokens), pack_cap=1)
        dev_windows = [window for items in dev_dataset["groups"].values()
                       for window in items][:64]
    replay_paths = ([replay_blocks] if isinstance(replay_blocks, (str, Path))
                    else list(replay_blocks or ()))
    replay_sets = [np.load(path, mmap_mode="r") for path in replay_paths
                   if Path(path).exists()]
    replay_weights = (np.asarray([len(blocks) for blocks in replay_sets], dtype=np.float64)
                      / max(1, sum(len(blocks) for blocks in replay_sets)))
    replay_index = 0
    language_rng = np.random.default_rng(20261022)
    language_val_rows: list[list[int]] = []
    if language_val_blocks is not None and language_val_blocks.exists():
        language_val = np.load(language_val_blocks, mmap_mode="r")
        language_val_rows = [np.array(language_val[index], dtype=np.int64).tolist()
                             for index in range(min(8, len(language_val)))]
    dialogue_pool: list[dict] = []
    extra = dict(checkpoint.get("extra") or {})
    identity = extra.get("persistent_memory") or {}
    global_step = int(checkpoint.get("global_step", 0))
    seen_tokens = int(checkpoint.get("seen_tokens", 0))
    archive_checkpoint(
        checkpoint_path, label=f"dialogue_start_{global_step:09d}",
        archive_dir=Path(checkpoint_path).parent / "archive")
    log_handle = log_path.open("a", encoding="utf-8") if log_path else None
    schedule = build_source_schedule(
        planned_source_counts(dataset, distilled_cap=float(distilled_share)))
    group_counters = {name: 0 for name in dataset["groups"]}
    last_dev_ce = None
    last_lang_ce = None

    def set_learning_rate(value: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = float(value)

    def run_language_step(update_index: int, event: str) -> float | None:
        """One dense-CE clean-language update on the next replay block.

        Language rehearsal is what keeps the foundation competence from being
        overwritten by the dialogue objective.  It is also the step the
        `--language-per-dialogue` ratio counts, so language-heavy repair courses
        need no separate trainer.

        Block order matters more than the LR: a language-only probe over the
        first 1,000 blocks (the corpus starts with one Chinese source) moved
        held-out four-domain CE **up** 0.12, while the same steps sampled
        uniformly moved it **down** 0.72.  `--replay-shuffle` is therefore the
        default-safe way to run a repair course.

        A repair course also needs `--language-lr`: 250 dialogue updates at
        LR 1e-6 undo the 1,000 language updates they are interleaved with, so
        the two objectives get separate rates (`lr` for dialogue, `language_lr`
        for language).
        """
        nonlocal replay_index
        if replay_shuffle:
            file_index = int(language_rng.choice(len(replay_sets), p=replay_weights))
            position = int(language_rng.integers(0, len(replay_sets[file_index])))
        else:
            total = int(sum(len(blocks) for blocks in replay_sets))
            cursor = replay_index % total
            replay_index += 1
            file_index = 0
            while cursor >= len(replay_sets[file_index]):
                cursor -= len(replay_sets[file_index])
                file_index += 1
            position = cursor
        block = replay_sets[file_index][position]
        if language_lr is not None:
            set_learning_rate(float(language_lr))
        replay_tokens = torch.tensor(block[None], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        with _training_autocast(amp, device):
            loss = dense_lm_streamed_backward(model, replay_tokens)
        if torch.isfinite(loss):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        value = float(loss.detach().cpu())
        if log_handle is not None:
            log_handle.write(json.dumps({
                "event": event, "step": update_index, "loss": value,
                "block": int(position), "file": int(file_index),
            }, ensure_ascii=False) + "\n")
        return value
    try:
        for index in range(updates):
            # One optimizer step consumes `batch_size` windows.  At 1024 tokens a
            # single window leaves the GPU mostly idle (batch-1 kernel launches),
            # so the batching here is what turns the 3.4x window-density win into
            # wall-clock speed.
            batch_items = []
            for offset in range(int(batch_size)):
                item_index = index * int(batch_size) + offset
                group = schedule[item_index % len(schedule)]
                long_pool = (dataset["long"].get(group)
                             if item_index % LONG_SLOT_EVERY == 0 else None)
                pool = long_pool or dataset["groups"][group]
                item = pool[group_counters[group] % len(pool)]
                group_counters[group] += 1
                batch_items.append(item)
            item = batch_items[0]
            tokens = torch.tensor([entry["ids"] for entry in batch_items],
                                  dtype=torch.long, device=device)
            labels = torch.tensor([entry["labels"] for entry in batch_items],
                                  dtype=torch.long, device=device)
            set_learning_rate(float(lr))
            optimizer.zero_grad(set_to_none=True)
            with _training_autocast(amp, device):
                loss = dense_lm_streamed_backward(model, tokens, labels=labels)
            if not math.isfinite(float(loss)):
                raise RuntimeError("non-finite dialogue loss")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            supervised = int((labels[:, 1:] != IGNORE).sum())
            if (plastic_grow_threshold > 0 and float(loss.detach()) > plastic_grow_threshold
                    and hasattr(model, "grow_plastic")):
                grown = model.grow_plastic(int(plastic_grow_count))
                if grown and log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "plastic_grow", "step": index + 1, "grown": grown,
                        "loss": float(loss.detach().cpu()),
                    }, ensure_ascii=False) + "\n")
            if replay_pool > 0:
                dialogue_pool.extend(batch_items)
                if len(dialogue_pool) > int(replay_pool):
                    dialogue_pool.pop(0)
                if (index + 1) % 4 == 0:
                    old = dialogue_pool[int(torch.randint(0, len(dialogue_pool), (1,)).item())]
                    old_tokens = torch.tensor([old["ids"]], dtype=torch.long, device=device)
                    old_labels = torch.tensor([old["labels"]], dtype=torch.long, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    with _training_autocast(amp, device):
                        replay_loss = dense_lm_streamed_backward(model, old_tokens,
                                                                 labels=old_labels)
                    if torch.isfinite(replay_loss):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
            seen_tokens += int(tokens.shape[1] * tokens.shape[0])
            global_step += 1
            # Replay one clean four-domain language block every REPLAY_EVERY
            # dialogue updates so the dialogue course cannot erode the
            # foundation four-domain competence (plan §B.3), plus the explicit
            # `language_per_dialogue` burst a repair course asks for.
            language_steps = 0
            if replay_sets:
                if int(replay_every) > 0 and (index + 1) % int(replay_every) == 0:
                    run_language_step(index + 1, "replay")
                    language_steps += 1
                for _ in range(int(language_per_dialogue)):
                    run_language_step(index + 1, "language")
                    language_steps += 1
                seen_tokens += language_steps * WINDOW_TOKENS
            if unlikelihood_every and (index + 1) % int(unlikelihood_every) == 0:
                item_ul = batch_items[int(torch.randint(0, len(batch_items), (1,)).item())]
                labels_ul = item_ul["labels"]
                supervised_ul = [i for i, label in enumerate(labels_ul) if label != IGNORE]
                if supervised_ul:
                    prompt_ul = item_ul["ids"][:supervised_ul[0]]
                    # 复读环是**贪心**模式的现象；采样会把环打散，反而抓不到。
                    penalty = unlikelihood_penalty(model, prompt_ul, [0] * 32,
                                                   device=device, amp=amp,
                                                   temperature=0.0)
                    if penalty is not None:
                        optimizer.zero_grad(set_to_none=True)
                        (float(unlikelihood_weight) * penalty).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        if log_handle is not None:
                            log_handle.write(json.dumps({
                                "event": "unlikelihood", "step": index + 1,
                                "penalty": float(penalty.detach().cpu()),
                            }, ensure_ascii=False) + "\n")
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "event": "step", "step": index + 1, "global_step": global_step,
                    "loss": float(loss.detach().cpu()), "supervised_tokens": supervised,
                    "source_group": group, "long_slot": bool(long_pool),
                    "batch": int(batch_size),
                    "users": item.get("users"),
                }, ensure_ascii=False) + "\n")
            if validate_every and dev_windows and (index + 1) % validate_every == 0:
                model.eval()
                dev_nll = 0.0
                dev_count = 0
                with torch.no_grad():
                    for item in dev_windows:
                        dev_tokens = torch.tensor([item["ids"]], dtype=torch.long,
                                                  device=device)
                        dev_labels = torch.tensor([item["labels"]], dtype=torch.long,
                                                  device=device)
                        nll, count = dense_lm_streamed_eval_nll(
                            model, dev_tokens, labels=dev_labels)
                        dev_nll += nll
                        dev_count += count
                model.train()
                dev_ce = dev_nll / max(1, dev_count)
                last_dev_ce = dev_ce
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "dev", "step": index + 1, "dev_ce": dev_ce,
                        "windows": len(dev_windows),
                    }, ensure_ascii=False) + "\n")
            if (validate_language_every and language_val_rows
                    and (index + 1) % int(validate_language_every) == 0):
                # Four-domain held-out CE is the guard the clean-novel ruler was
                # too insensitive to be: it is measured by the same dense CE the
                # foundation courses used, on the same corpus split.
                model.eval()
                lang_nll = 0.0
                lang_count = 0
                with torch.no_grad():
                    for row in language_val_rows:
                        lang_tokens = torch.tensor([row], dtype=torch.long, device=device)
                        nll, count = dense_lm_streamed_eval_nll(model, lang_tokens)
                        lang_nll += nll
                        lang_count += count
                model.train()
                last_lang_ce = lang_nll / max(1, lang_count)
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "lang_dev", "step": index + 1,
                        "lang_ce": last_lang_ce, "blocks": len(language_val_rows),
                    }, ensure_ascii=False) + "\n")
            if (probe_rows and behavior_probe_every
                    and (index + 1) % int(behavior_probe_every) == 0):
                # 贪心解码常常掉进同一个吸引子（2026-10-22：基座贪心就已是"那这次是…"），
                # 因此同时测贪心与采样；只有当**采样**也塌缩时才停机，避免误杀。
                greedy = run_behavior_probe(model, tokenizer, probe_rows, device=device)
                sampled = run_behavior_probe(model, tokenizer, probe_rows, device=device,
                                             temperature=0.8, top_p=0.9)
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "behavior_probe", "step": index + 1,
                        "greedy": greedy, "sampled": sampled,
                    }, ensure_ascii=False) + "\n")
                if (sampled["question_rate"] < 0.05
                        and sampled["repeated_8gram_share"] > 0.35):
                    raise RuntimeError(
                        "dialogue behaviour collapsed under sampling (question rate "
                        f"{sampled['question_rate']:.0%}, repeated 8-gram share "
                        f"{sampled['repeated_8gram_share']:.0%}); stop the course")
            if save_every and (index + 1) % save_every == 0:
                new_extra = stamp_stage(extra, stage, persistent_memory=identity or None)
                new_extra["dialogue_training"] = {
                    "steps": index + 1, "frozen_lr": FROZEN_LR,
                    "lr": float(lr),
                    "window_tokens": int(window_tokens),
                    "overlap_tokens": int(overlap_tokens),
                    "pack_cap": int(pack_cap), "replay_every": int(replay_every),
                    "language_per_dialogue": int(language_per_dialogue),
                    "last_dev_ce": last_dev_ce, "last_lang_ce": last_lang_ce,
                }
                state = build_ckpt(model, optimizer, config=checkpoint["config"],
                                   global_step=global_step, seen_tokens=seen_tokens,
                                   epoch=int(checkpoint.get("epoch", 0)),
                                   shard=int(checkpoint.get("shard", 0)),
                                   block_offset=int(checkpoint.get("block_offset", 0)),
                                   tokenizer_path=plan.get("tokenizer"),
                                   extra=new_extra, copy_tensors=False)
                save_ckpt(state, str(checkpoint_path))
        return {"stage": stage.value, "updates": updates,
                "windows_per_epoch": sum(len(items) for items in dataset["groups"].values()),
                "global_step": global_step, "seen_tokens": seen_tokens,
                "last_dev_ce": last_dev_ce, "last_lang_ce": last_lang_ce}
    finally:
        if log_handle is not None:
            log_handle.close()



def run_behavior_probe(model, tokenizer, probe_rows: list[dict], *, device: str,
                       max_new_tokens: int = 24, temperature: float = 0.0,
                       top_p: float = 0.9, seed: int = 20261022) -> dict:
    """Greedy-decode a few probes and report collapse metrics.

    A dialogue course can keep lowering dev masked CE while the generator
    collapses into one recycled phrase (observed 2026-10-22: dev 6.024 but 196
    of 200 sampled replies were "那先别急着说。").  Dev CE cannot see that, so the
    loop measures the behaviour directly: question rate, opener diversity and
    the share of repeated 8-grams.  This is a sentinel, not an evaluation.
    """
    import torch

    replies: list[str] = []
    model.eval()
    with torch.no_grad():
        for row in probe_rows:
            ids = encode_dialogue_prompt(tokenizer, row)
            for _ in range(int(max_new_tokens)):
                tokens = torch.tensor([ids], dtype=torch.long, device=device)
                output = model.reasoning_logits(tokens, anchors=[len(ids) - 1],
                                                ticks=1, collect_depths=True)
                depth0 = output["depth_logits"][0]
                logits = depth0.reshape(-1, depth0.shape[-1])
                if float(temperature) <= 0:
                    next_id = int(logits[-1].argmax())
                else:
                    import torch as _torch
                    generator = _torch.Generator(device="cpu").manual_seed(
                        int(seed) + len(replies) * 1000 + len(ids))
                    probs = _torch.softmax(logits[-1].float() / float(temperature),
                                           dim=-1).cpu()
                    sorted_probs, sorted_ids = _torch.sort(probs, descending=True)
                    cumulative = _torch.cumsum(sorted_probs, dim=-1)
                    keep = cumulative <= float(top_p)
                    keep[0] = True
                    candidates = sorted_ids[keep]
                    weights = sorted_probs[keep] / sorted_probs[keep].sum()
                    index = int(_torch.multinomial(weights, 1, generator=generator))
                    next_id = int(candidates[index])
                if next_id == EOS_ID:
                    break
                ids.append(next_id)
            replies.append(tokenizer.decode(ids[len(encode_dialogue_prompt(tokenizer, row)):]))
    model.train()
    question = sum(1 for reply in replies if "？" in reply or "?" in reply)
    openers = {}
    for reply in replies:
        key = reply[:4]
        openers[key] = openers.get(key, 0) + 1
    grams: dict[str, int] = {}
    for reply in replies:
        for index in range(max(0, len(reply) - 7)):
            gram = reply[index:index + 8]
            grams[gram] = grams.get(gram, 0) + 1
    repeated = sum(count for count in grams.values() if count > 1)
    total = max(1, sum(grams.values()))
    top_opener = sorted(openers.items(), key=lambda item: -item[1])[:3]
    return {
        "count": len(replies),
        "question_rate": round(question / max(1, len(replies)), 4),
        "opener_diversity": round(len(openers) / max(1, len(replies)), 4),
        "repeated_8gram_share": round(repeated / total, 4),
        "mean_reply_chars": round(sum(len(reply) for reply in replies) / max(1, len(replies)), 1),
        "top_opener": top_opener,
    }


def main_train_dialogue(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain3.pretraining train-dialogue")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--replay-blocks", type=Path, nargs="+", default=None,
                        help="one or more train_blocks.npy files for language replay; "
                             "sampling is proportional to their block counts")
    parser.add_argument("--dev-data", type=Path, default=None,
                        help="development dialogue jsonl for masked-CE tracking")
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--plastic-grow-threshold", type=float, default=0.0)
    parser.add_argument("--plastic-grow-count", type=int, default=8)
    parser.add_argument("--replay-pool", type=int, default=0)
    parser.add_argument("--replay-every", type=int, default=REPLAY_EVERY,
                        help="one clean-language replay per N dialogue steps")
    parser.add_argument("--language-per-dialogue", type=int, default=0,
                        help="extra clean-language updates after every dialogue update "
                             "(4 gives an 80%% language / 20%% dialogue course)")
    parser.add_argument("--language-val-blocks", type=Path, default=None,
                        help="held-out clean-language blocks used to log language CE")
    parser.add_argument("--validate-language-every", type=int, default=0,
                        help="measure the language CE every N dialogue updates")
    parser.add_argument("--replay-shuffle", action="store_true",
                        help="sample replay blocks uniformly instead of walking them in "
                             "corpus order (required for a repair course)")
    parser.add_argument("--distilled-share", type=float, default=DISTILLED_SHARE_CAP,
                        help="max share of updates drawn from the distilled dialogue "
                             "pool (0-1); the default keeps the historical 25%%")
    parser.add_argument("--language-lr", type=float, default=None,
                        help="separate learning rate for the language updates; the "
                             "dialogue updates keep --lr (a repair course needs this, "
                             "because the dialogue updates otherwise undo the language "
                             "rehearsal they are interleaved with)")
    parser.add_argument("--window-tokens", type=int, default=WINDOW_TOKENS,
                        help="dialogue training sequence length; samples average a few "
                             "hundred tokens, so 2048 raises the supervised density 2x")
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    parser.add_argument("--pack-cap", type=int, default=PACK_CAP,
                        help="max samples concatenated into one training window")
    parser.add_argument("--behavior-probe-file", type=Path, default=None,
                        help="jsonl rows (single-session schema) used to generate probe "
                             "replies; logs question rate / opener diversity / repeated "
                             "8-gram share and aborts on visible collapse")
    parser.add_argument("--behavior-probe-every", type=int, default=0)
    parser.add_argument("--behavior-probe-count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="windows per optimizer step; batch 1 leaves the GPU "
                             "launch-bound on 1024-token windows")
    parser.add_argument("--lr", type=float, default=DIALOGUE_LR,
                        help="dialogue-stage learning rate")
    parser.add_argument("--amp", choices=("off", "bf16"), default="off",
                        help="bf16 autocast for forward/backward (fp32 master weights)")
    parser.add_argument("--unlikelihood-every", type=int, default=0,
                        help="every N dialogue steps, penalise the model's own repetition loops")
    parser.add_argument("--unlikelihood-weight", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = train_dialogue_loop(
        {"tokenizer": str(args.tokenizer)},
        checkpoint_path=args.checkpoint, data_path=args.data,
        tokenizer_path=args.tokenizer, updates=args.updates,
        save_every=args.save_every, log_path=args.log, dry_run=args.dry_run,
        replay_blocks=args.replay_blocks, dev_data_path=args.dev_data,
        validate_every=args.validate_every, lr=args.lr,
        plastic_grow_threshold=args.plastic_grow_threshold,
        plastic_grow_count=args.plastic_grow_count,
        replay_pool=args.replay_pool, replay_every=args.replay_every,
        language_per_dialogue=args.language_per_dialogue,
        language_val_blocks=args.language_val_blocks,
        validate_language_every=args.validate_language_every,
        replay_shuffle=args.replay_shuffle,
        language_lr=args.language_lr,
        distilled_share=args.distilled_share,
        window_tokens=args.window_tokens, overlap_tokens=args.overlap_tokens,
        pack_cap=args.pack_cap, batch_size=args.batch_size,
        behavior_probe_every=args.behavior_probe_every,
        behavior_probe_file=args.behavior_probe_file,
        behavior_probe_count=args.behavior_probe_count,
        amp=args.amp,
        unlikelihood_every=args.unlikelihood_every,
        unlikelihood_weight=args.unlikelihood_weight)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
