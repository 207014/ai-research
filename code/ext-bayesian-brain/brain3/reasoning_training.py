"""Reasoning-stage trainer: multi-depth supervision on program-generated tasks.

This is the stage where the model is trained as the continuous-thinking entity it
is (LONG_TERM_TASK_V3 §0): the same F is unrolled for several ticks, every tick is
supervised through `multi_depth_reasoning_loss`, the stop head learns when thinking
further stops paying, and an over-think guard/anytime penalty keeps deeper ticks
from hurting. Dialogue used a 0-tick dense readout as a stage choice; reasoning
must not do that.

Task rows: {"task_id", "family", "prompt", "answer", "depth_hint", "meta"}.
The prompt is serialised with the single dialogue serialiser (so the model reads
exactly the bytes it will see at inference), the answer tokens are the only
supervised tokens, and `depth_hint` sets the minimum unroll before the extra
ticks are allowed to matter.
"""
from __future__ import annotations

import json
import math
import hashlib
import random
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from .dialogue_training import (
    EOS_ID, IGNORE, _training_autocast, stream_tokens_and_labels,
)

MAX_TICKS = 6
DEFAULT_LR = 5e-7
# 推理题的答案提示：对话 SFT 的助手前缀是"小梦："，推理题再给一个"答案："，
# 否则模型在自由生成时第一步就选 EOS（2026-10-23 实测：dev-100 仅 1%，禁首 EOS 后 12%）。
ANSWER_CUE = "答案："
SAVE_EVERY = 500
VALIDATE_EVERY = 500


def load_tasks(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    tasks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tasks.append(json.loads(line))
        if limit is not None and len(tasks) >= int(limit):
            break
    if not tasks:
        raise ValueError("no reasoning tasks")
    return tasks


def reasoning_example(tokenizer, task: dict[str, Any]
                      ) -> tuple[list[int], list[int]]:
    """(ids, anchors) — ids is the full prompt+answer sequence, anchors index the
    positions whose NEXT token is a supervised answer token."""
    row = {
        "user_id": "reasoning",
        "sessions": [{"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
        "events": [
            {"event_id": "e1", "session_id": "s1",
             "observed_time": "2027-03-01T19:40:00+08:00", "role": "user",
             "content": f"{task['prompt']}\n{ANSWER_CUE}", "train_target": False},
            {"event_id": "e2", "session_id": "s1",
             "observed_time": "2027-03-01T19:40:05+08:00", "role": "assistant",
             "content": str(task["answer"]), "train_target": True},
        ],
    }
    ids, labels = stream_tokens_and_labels(tokenizer, row)
    supervised = [index for index, label in enumerate(labels) if label != IGNORE]
    if not supervised or min(supervised) < 1:
        raise ValueError("reasoning row has no supervised answer tokens")
    # The EOS label sits at the final position; its anchor is the position before
    # it, so every anchor stays inside the forward input (ids[:-1]).
    anchors = [position - 1 for position in supervised]
    return ids, anchors


def choose_ticks(task: dict[str, Any], rng: random.Random,
                 *, max_ticks: int = MAX_TICKS) -> int:
    """Randomised depth with the hint as floor (depth elasticity during training)."""
    cap = int(max_ticks)
    if cap < 2:
        raise ValueError("max_ticks must be at least 2")
    hint = int(task.get("depth_hint") or 2)
    floor = max(2, min(cap, hint))
    upper = cap
    # Bias toward the floor so easy tasks do not always pay for the deepest run.
    if rng.random() < 0.5:
        return floor
    return rng.randint(floor, upper)


def reasoning_step(model, tokenizer, task: dict[str, Any], rng: random.Random,
                   *, device: str, amp: str = "off", critic_weight: float = 0.0,
                   max_ticks: int = MAX_TICKS
                   ) -> tuple[torch.Tensor, dict[str, Any]]:
    ids, anchors = reasoning_example(tokenizer, task)
    ticks = choose_ticks(task, rng, max_ticks=max_ticks)
    # "Say the key fact first": early depths get extra weight on the answer's
    # key tokens (numbers, or the first content characters when there is no
    # number). This is the sentence-level plan pressure, inside the same F.
    key_mask = torch.zeros(len(anchors), dtype=torch.float32, device=device)
    target_ids = [ids[position] for position in range(len(ids)) if False]
    for index, anchor in enumerate(anchors):
        try:
            piece = tokenizer.id_to_token(int(ids[anchor + 1])) or ""
        except Exception:
            piece = ""
        if any(char.isdigit() for char in piece):
            key_mask[index] = 1.0
    if float(key_mask.sum()) == 0 and len(key_mask):
        key_mask[:min(2, len(key_mask))] = 1.0
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    with _training_autocast(amp, device):
        output = model.reasoning_logits(
            tokens, anchors=anchors, ticks=int(ticks), collect_depths=True,
            return_action_logits=True)
        from .block_lm import multi_depth_reasoning_loss

        # A1: channel zero means the next token is EOS at every depth. Using
        # relative CE here would teach the same head contradictory semantics in
        # reasoning and in the continuous event course. Depth utility belongs
        # to the anytime objective, not the utterance completion label.
        target_tokens = tokens[:, 1:][:, anchors]
        with torch.no_grad():
            stop_labels = (target_tokens.reshape(-1) == EOS_ID).float().unsqueeze(0)
            stop_labels = stop_labels.expand(len(output["depth_logits"]), -1)
        loss, stats = multi_depth_reasoning_loss(
            output, tokens, protect_early=0.12, tolerance=0.10,
            anytime_margin=0.15, anytime_weight=0.5, stop_weight=0.25,
            critic_weight=float(critic_weight),
            plan_weight=0.15, plan_depths=2, key_mask=key_mask,
            collect_probes=True,
            stop_labels=stop_labels, collect_depth_ce=True)
    stats = dict(stats)
    stats["ticks"] = int(ticks)
    stats["anchors"] = len(anchors)
    stats["tokens"] = len(ids)
    return loss, stats


# "system" events are observations too (headers/instructions); they advance the
# timeline but are never supervised and are never written as user facts.
MEMORY_ROLES = ("user", "assistant", "tool", "system")


@dataclass(frozen=True)
class MemoryEvent:
    """One raw event of a memory row, exactly as it arrived."""

    event_id: str
    role: str
    content: str
    session_id: str
    observed_time: str
    train_target: bool
    valid_at: int | None = None
    fact_annotations: list[dict[str, Any]] | None = None
    copy_sources: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        # ``continuous.Observation`` owns the same contract.  Validate at the
        # row boundary as well so malformed JSONL cannot enter a live F and
        # fail only after some earlier events have already advanced it.
        if (self.valid_at is not None
                and (type(self.valid_at) is not int or self.valid_at < 0)):
            raise ValueError("valid_at must be a nonnegative integer or None")


def memory_event_stream(row: dict[str, Any]) -> list[MemoryEvent]:
    """The row's events in their original order.

    The memory course consumes what actually happened: a second user turn, a
    tool result, an unsupervised assistant line and a supervised response keep
    their order, session and target flag.  Nothing is paired up here, so a later
    fact can never be moved in front of the question it answers.
    """
    events: list[MemoryEvent] = []
    seen: set[str] = set()
    sample_id = str(row.get("sample_id") or "")
    for index, event in enumerate(row.get("events") or []):
        role = str(event.get("role"))
        if role not in MEMORY_ROLES:
            raise ValueError(
                f"sample {sample_id!r} event {index} has unknown role {role!r}")
        content = str(event.get("content") or "")
        if not content.strip():
            raise ValueError(
                f"sample {sample_id!r} event {index} has empty content")
        event_id = str(event.get("event_id") or "")
        if not event_id:
            raise ValueError(
                f"sample {sample_id!r} event {index} has no event_id")
        if event_id in seen:
            raise ValueError(f"sample {sample_id!r} repeats event_id {event_id!r}")
        seen.add(event_id)
        valid_at = event.get("valid_at")
        if (valid_at is not None
                and (type(valid_at) is not int or valid_at < 0)):
            raise ValueError(
                f"sample {sample_id!r} event {index} has invalid valid_at")
        annotations = event.get("fact_annotations")
        if annotations is not None:
            if role != "user" or not isinstance(annotations, list) or not all(
                    isinstance(item, dict) for item in annotations):
                raise ValueError("fact_annotations must be objects on a user event")
            from .dialogue_memory import _declared_facts
            _declared_facts(content, annotations)
        copy_sources = event.get("copy_sources")
        if copy_sources is not None:
            if role != "assistant" or event.get("train_target") is not True or not isinstance(
                    copy_sources, list) or not all(isinstance(item, dict) for item in copy_sources):
                raise ValueError("copy_sources must be explicit labels on a supervised assistant event")
        events.append(MemoryEvent(
            event_id=event_id,
            role=role,
            content=content,
            session_id=str(event.get("session_id") or ""),
            observed_time=str(event.get("observed_time") or ""),
            train_target=bool(event.get("train_target") is True),
            valid_at=valid_at,
            fact_annotations=annotations,
            copy_sources=copy_sources,
        ))
    if not events:
        raise ValueError(f"sample {sample_id!r} has no events")
    return events


@dataclass(frozen=True)
class CreditSpan:
    """A declared dependency interval: [start_event_id, target_event_id]."""

    start_event_id: str
    target_event_id: str
    start_index: int
    end_index: int


def memory_credit_spans(
    events: Sequence[MemoryEvent], row: dict[str, Any],
) -> tuple[list[CreditSpan], str]:
    """Credit intervals for one row, or the whole row as one default span.

    Without an explicit dependency declaration the trainer must not invent one:
    the whole row becomes a single span and the caller reports
    ``credit_span_source="row_default"``.  Declared spans are validated against
    the real event ids and merged when they overlap, so no event is credited
    twice and no step can sit inside a declared dependency.
    """
    declared = row.get("credit_spans")
    if not declared:
        return ([CreditSpan(events[0].event_id, events[-1].event_id,
                            0, len(events) - 1)], "row_default")
    position = {event.event_id: index for index, event in enumerate(events)}
    spans: list[CreditSpan] = []
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError("credit span must be an object")
        start_id = str(item.get("start_event_id") or "")
        target_id = str(item.get("target_event_id") or "")
        if start_id not in position or target_id not in position:
            raise ValueError(
                "credit span refers to an event outside this row: "
                f"{start_id!r}..{target_id!r}")
        start, target = position[start_id], position[target_id]
        if start > target:
            raise ValueError(
                f"credit span starts after its target: {start_id!r}..{target_id!r}")
        spans.append(CreditSpan(start_id, target_id, start, target))
    spans.sort(key=lambda span: (span.start_index, span.end_index))
    merged: list[CreditSpan] = []
    for span in spans:
        if merged and span.start_index <= merged[-1].end_index:
            last = merged[-1]
            merged[-1] = CreditSpan(
                last.start_event_id,
                (span.target_event_id if span.end_index >= last.end_index
                 else last.target_event_id),
                last.start_index, max(last.end_index, span.end_index))
        else:
            merged.append(span)
    return merged, "declared"


@contextmanager
def _count_runtime_f_tokens(runtime):
    """Count IDs that actually enter the live runtime F.

    All continuous text transitions pass through ``Brain3Runtime._advance_tokens``.
    Wrapping that one entrance keeps the accounting aligned with the runtime's
    own serialization: header, session markers, role prefixes and body tokens
    are included, while an assistant EOS target (which never enters F) is not.
    The wrapper is scoped to one operation and is restored even when the
    operation raises, so it cannot become a second runtime path.
    """
    original = runtime._advance_tokens
    count = {"tokens": 0}

    def counted(ids, *args, **kwargs):
        result = original(ids, *args, **kwargs)
        count["tokens"] += len(ids)
        return result

    had_instance_override = "_advance_tokens" in getattr(runtime, "__dict__", {})
    runtime._advance_tokens = counted
    try:
        yield count
    finally:
        if had_instance_override:
            runtime._advance_tokens = original
        else:
            del runtime._advance_tokens


def consume_memory_events(
    runtime, events: Sequence[MemoryEvent], spans: Sequence[CreditSpan],
) -> dict[str, Any]:
    """Consume events in their original order with fixed-parameter spans.

    Between a span start and its target the parameters do not change and the
    graph stays connected, so a loss at the target reaches the state that the
    span start built.  Events outside a span only advance the timeline as
    constants; every span boundary detaches, which is what makes the next span
    start from a value instead of from a graph that a later step invalidated.
    """
    span_start = {span.start_index: span for span in spans}
    span_end = {span.end_index: span for span in spans}
    inside = [False] * len(events)
    for span in spans:
        for index in range(span.start_index, span.end_index + 1):
            inside[index] = True
    losses: list[torch.Tensor] = []
    term_sums: dict[str, torch.Tensor] = {}
    term_counts: dict[str, int] = {}
    supervised = 0
    tokens = 0
    remembered = 0
    try:
        with _count_runtime_f_tokens(runtime) as token_counter:
            for index, event in enumerate(events):
                if index in span_start:
                    # The boundary state enters the span as a constant.
                    runtime.detach_timeline()
                if not inside[index]:
                    with torch.no_grad():
                        _consume_event(runtime, event)
                else:
                    if event.role == "user":
                        remembered += 1
                    if event.role == "assistant" and event.train_target:
                        result = runtime.learn_response(
                            event.content, session_id=event.session_id,
                            observed_time=event.observed_time,
                            valid_at=event.valid_at,
                            event_id=event.event_id, copy_sources=event.copy_sources)
                        if result.loss is not None:
                            losses.append(result.loss)
                            supervised += 1
                            # A13: keep each target's differentiable SUM and COUNT
                            # so the trainer, not the runtime, decides weights and
                            # normalisation (and one update can merge several
                            # targets).
                            for name, entry in (result.terms or {}).items():
                                count = int(entry.get("count") or 0)
                                if count <= 0:
                                    continue
                                value = entry["sum"]
                                if not torch.is_tensor(value):
                                    raise TypeError(
                                        "a runtime loss term must be a tensor")
                                term_sums[name] = (value if name not in term_sums
                                                   else term_sums[name] + value)
                                term_counts[name] = term_counts.get(name, 0) + count
                    else:
                        _consume_event(runtime, event)
                if index in span_end:
                    runtime.detach_timeline()
            tokens = int(token_counter["tokens"])
    except torch.cuda.OutOfMemoryError as exc:
        # A span that does not fit is reported with its real length and the
        # caller stops.  It is never silently shortened: shrinking the window
        # would silently redefine which dependencies the update trains.
        lengths = [span.end_index - span.start_index + 1 for span in spans]
        raise RuntimeError(
            "declared credit span does not fit on this device: "
            f"span lengths {lengths}, longest {max(lengths)} events; "
            "the span is NOT shortened (report the length to the Lead)") from exc
    loss = torch.stack(losses).sum() if losses else None
    terms = {
        name: {"sum": total, "count": int(term_counts[name]),
               "mean": float(total.detach().cpu()) / int(term_counts[name])}
        for name, total in term_sums.items()
    }
    return {
        "loss": loss,
        "loss_value": (None if loss is None else float(loss.detach().cpu())),
        "dialogue_count": supervised,
        "events": len(events),
        "tokens": int(tokens),
        "remembered_events": int(remembered),
        "spans": [(span.start_event_id, span.target_event_id,
                   span.end_index - span.start_index + 1) for span in spans],
        "span_lengths": [span.end_index - span.start_index + 1 for span in spans],
        "credit_span_source": None,
        # Per-target differentiable sums/counts actually emitted by runtime.
        "terms": terms,
    }


def _consume_event(runtime, event: MemoryEvent) -> None:
    """Advance the timeline with one observation (never a training target)."""
    if event.role == "assistant":
        runtime.observe_assistant(event.content, session_id=event.session_id,
                                  observed_time=event.observed_time,
                                  valid_at=event.valid_at,
                                  event_id=event.event_id)
        return
    runtime.observe_event(event.role, event.content,
                          session_id=event.session_id,
                          observed_time=event.observed_time,
                          valid_at=event.valid_at,
                          event_id=event.event_id,
                          fact_annotations=event.fact_annotations,
                          remember_fact=(event.role == "user"))


def consume_memory_row(runtime, row: dict[str, Any]) -> dict[str, Any]:
    """One memory row: empty store bound by the caller, original order kept."""
    events = memory_event_stream(row)
    spans, source = memory_credit_spans(events, row)
    stats = consume_memory_events(runtime, events, spans)
    stats["credit_span_source"] = source
    return stats



def _optimizer_step(optimizer) -> bool:
    """The only ``optimizer.step()`` call in the reasoning trainer.

    It is a named function so the accounting is testable: a simulated AMP skip
    returns False, and then neither the real update counter nor the checkpoint
    may move even though the attempt happened.
    """
    optimizer.step()
    return True


def _clip_and_step(model, optimizer, *, clip_norm: float = 1.0) -> dict[str, Any]:
    """Clip exactly once and step exactly once, reporting whether it happened."""
    gradients = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
    if not gradients:
        return {"applied": False, "reason": "no_grad", "grad_norm": 0.0}
    norm = float(torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(clip_norm)))
    if not math.isfinite(norm):
        raise RuntimeError("non-finite gradient norm; update stopped")
    applied = bool(_optimizer_step(optimizer))
    return {"applied": applied, "grad_norm": norm,
            "reason": ("stepped" if applied else "skipped"),
            "learning_rate": float(optimizer.param_groups[0]["lr"])}



LANGUAGE_PROTECTION_WEIGHT = 0.2


def _real_update_with_language(
        model, optimizer, memory_loss, replay_block, *, device: str, amp: str,
        clip_norm: float = 1.0,
        language_weight: float = LANGUAGE_PROTECTION_WEIGHT) -> tuple[dict, Any, int]:
    """One real update that mixes the memory objective with language replay.

    A13 requires the same update to contain both the memory task and language
    protection; the trainer owns the only backward/clip/step.  The replay part
    accumulates gradients into the SAME parameters before the single step.
    """
    memory_value = None
    if memory_loss is not None:
        if not torch.is_tensor(memory_loss) or not memory_loss.requires_grad:
            raise TypeError("memory loss must be a differentiable tensor")
        memory_value = float(memory_loss.detach())
        if not math.isfinite(memory_value):
            raise RuntimeError("non-finite memory loss")
        memory_loss.backward()
    language_loss = None
    replay_tokens = 0
    if replay_block is not None:
        from .train_block import dense_lm_streamed_backward
        tokens = torch.tensor(replay_block[None], dtype=torch.long, device=device)
        with _training_autocast(amp, device):
            language_loss = dense_lm_streamed_backward(
                model, tokens, weight=float(language_weight))
        replay_tokens = int(tokens.numel())
    update = _clip_and_step(model, optimizer, clip_norm=clip_norm)
    update["memory_loss"] = memory_value
    update["language_loss"] = (None if language_loss is None
                               else float(language_loss.detach()))
    return update, language_loss, replay_tokens


def _real_update(model, optimizer, loss, *, clip_norm: float = 1.0) -> dict[str, Any]:
    """One real update: backward ONE merged objective, clip once, step once.

    The trainer owns the optimizer.  No runtime steps, clips or zeroes
    gradients; it only forms loss tensors for this function.
    """
    if loss is None:
        return {"applied": False, "reason": "no_loss", "loss": None,
                "grad_norm": 0.0}
    if not torch.is_tensor(loss):
        raise TypeError("update loss must be a torch.Tensor")
    value = float(loss.detach())
    if not math.isfinite(value):
        raise RuntimeError("non-finite update loss")
    if not loss.requires_grad:
        return {"applied": False, "reason": "no_graph", "loss": value,
                "grad_norm": 0.0}
    loss.backward()
    result = _clip_and_step(model, optimizer, clip_norm=clip_norm)
    result["loss"] = value
    return result


def _file_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_replay_blocks(path: Path | None):
    """Keep the corpus mapped; only the sampled block becomes an int64 tensor."""
    if path is None:
        return ()
    import numpy as np
    blocks = np.load(path, mmap_mode="r", allow_pickle=False)
    if (blocks.ndim != 2 or blocks.shape[1] < 2
            or not np.issubdtype(blocks.dtype, np.integer)):
        raise ValueError("language replay must be a two-dimensional integer token array")
    return blocks


TRAINING_CONTRACT_SCHEMA = "brain3-unified-training/1"
COURSE_RESUME_BOUNDARY = {
    "kind": "completed_update",
    "memory_scope": "per_row_ephemeral",
    "next_memory_row": "empty_store_and_fresh_timeline",
}


def _contract_signature(contract: dict[str, Any]) -> str:
    content = {key: value for key, value in contract.items() if key != "signature"}
    raw = json.dumps(content, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _training_code_identity() -> dict[str, str]:
    """Bind exact resume to the actual computational sources, across machines."""
    from tools.unified_training_readiness import training_code_identity

    return training_code_identity()


def _admit_training_contract(saved_training: dict[str, Any],
                             current: dict[str, Any],
                             recovery_mode: str | None) -> str:
    """Legacy weights require explicit adoption; a current course only resumes."""
    from .checkpoint import RECOVERY_MODES

    mode = "exact_resume" if recovery_mode is None else str(recovery_mode)
    if mode not in RECOVERY_MODES:
        raise ValueError(f"recovery_mode must be one of {RECOVERY_MODES}")
    saved = saved_training.get("row_order") or {}
    is_current = saved.get("schema") == TRAINING_CONTRACT_SCHEMA
    if not is_current:
        if mode != "fresh_optimizer":
            raise ValueError(
                "checkpoint has no current unified training contract; legacy "
                "weights require explicit recovery_mode='fresh_optimizer'")
        return mode
    if saved.get("signature") != _contract_signature(saved):
        raise ValueError("checkpoint training contract signature is invalid")
    if mode != "exact_resume":
        raise ValueError(
            "fresh_optimizer only adopts a legacy contract once; a current "
            "unified course must restore its saved Adam with exact_resume")
    if saved != current:
        changed = sorted(key for key in set(saved) | set(current)
                         if saved.get(key) != current.get(key) and key != "signature")
        raise ValueError("exact_resume training contract changed: " + ", ".join(changed))
    return mode


def _validate_exact_adam(checkpoint: dict[str, Any], model,
                         saved_training: dict[str, Any]) -> None:
    """An exact continuation cannot silently add parameters or lose moments."""
    names = [name for name, _ in model.named_parameters()]
    if checkpoint.get("param_names") != names:
        raise ValueError("exact_resume Adam parameter identities differ")
    payload = checkpoint.get("optimizer")
    if not isinstance(payload, dict) or len(payload.get("param_groups") or []) != 1:
        raise ValueError("exact_resume requires one saved Adam parameter group")
    group = payload["param_groups"][0]
    if group.get("params") != list(range(len(names))):
        raise ValueError("exact_resume Adam parameter positions differ")
    for key, expected in (("betas", (0.9, 0.999)), ("eps", 1e-8),
                          ("weight_decay", 0.01)):
        value = tuple(group.get(key, ())) if key == "betas" else group.get(key)
        if value != expected:
            raise ValueError(f"exact_resume Adam {key} differs from the contract")
    states = payload.get("state") or {}
    present_names = [names[index] for index in sorted(states)
                     if isinstance(index, int) and 0 <= index < len(names)]
    if saved_training.get("optimizer_state_parameter_names") != present_names:
        raise ValueError("exact_resume Adam state parameter inventory differs")
    age = int(saved_training["global_update"]) - int(saved_training["optimizer_start_update"])
    if age > 0 and not states:
        raise ValueError("exact_resume checkpoint lost Adam moments")
    parameters = list(model.parameters())
    for index, state in states.items():
        if not isinstance(index, int) or index < 0 or index >= len(parameters):
            raise ValueError("exact_resume Adam state has an unknown parameter")
        if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
            raise ValueError("exact_resume Adam moments are incomplete")
        if not 0 <= int(state["step"]) <= age:
            raise ValueError("exact_resume Adam age exceeds real optimizer updates")
        for name in ("exp_avg", "exp_avg_sq"):
            if not torch.is_tensor(state[name]) or state[name].shape != parameters[index].shape:
                raise ValueError("exact_resume Adam moment shape differs")


def _warmup_learning_rate(peak_lr: float, warmup_updates: int,
                          global_update: int, optimizer_start_update: int) -> float:
    age = int(global_update) - int(optimizer_start_update)
    if age < 0:
        raise ValueError("optimizer start is after the current update")
    fraction = 1.0 if warmup_updates == 0 else min(1.0, (age + 1) / warmup_updates)
    return float(peak_lr) * fraction


def _update_log(update: dict[str, Any], base_step: int,
                applied: int) -> dict[str, Any]:
    """The per-update record: only applied steps carry a new real count."""
    return {"applied": bool(update.get("applied")),
            "reason": update.get("reason"),
            "global_update": int(base_step) + int(applied),
            "grad_norm": update.get("grad_norm"),
            "learning_rate": update.get("learning_rate"),
            "loss": update.get("loss")}


# Explicit course weights for the one merged objective (A13).  These are the
# weights the runtime used to hard-code; after A13 they live in the trainer,
# which is the only optimizer owner.  They are configuration, not a claim of
# optimality: the training plan records them with the run.
OBJECTIVE_WEIGHTS = {
    "dialogue": 1.0,
    "evidence": 1.0,
    "copy": 0.5,
    "copy_gate": 0.25,
    "stop": 0.25,
    "language": 1.0,
}


def _merge_objective_terms(terms: dict[str, dict[str, Any]] | None
                           ) -> torch.Tensor | None:
    """Merge per-target sums into ONE normalized objective.

    Each target is divided by its own valid-target count and then weighted by
    the explicit course weight, so a long row, many confirmation sentences or a
    large candidate count cannot silently change the objective's balance.  The
    caller then performs the single backward/clip/step.
    """
    if terms is None:
        return None
    merged = None
    for name, entry in terms.items():
        if name not in OBJECTIVE_WEIGHTS:
            raise ValueError(f"unknown objective target {name!r}")
        count = int(entry.get("count") or 0)
        if count <= 0:
            continue
        value = entry.get("sum")
        if not torch.is_tensor(value):
            raise TypeError("an objective term sum must be a differentiable tensor")
        piece = value * (float(OBJECTIVE_WEIGHTS[name]) / count)
        merged = piece if merged is None else merged + piece
    if merged is None:
        raise RuntimeError("this update has no supervised objective target")
    return merged


def _term_log(terms: dict[str, dict[str, Any]] | None) -> dict[str, Any] | None:
    """JSON-safe sum/count/mean per target (the trainer's real bookkeeping)."""
    if not terms:
        return None
    result: dict[str, Any] = {}
    for name, entry in terms.items():
        count = int(entry.get("count") or 0)
        value = entry.get("sum")
        total = None if value is None else float(value.detach().cpu())
        result[name] = {
            "sum": total,
            "count": count,
            "mean": (None if total is None or count <= 0 else total / count),
        }
    return result



def train_reasoning_loop(
    plan: dict[str, Any],
    *,
    checkpoint_path: Path,
    tasks_path: Path,
    tokenizer_path: Path,
    updates: int,
    critic_weight: float = 0.2,
    reward_every: int = 0,
    reward_candidates: int = 2,
    reward_max_new: int = 16,
    reward_unlikelihood_weight: float = 0.3,
    reward_critic_weight: float = 0.2,
    memory_rows_path: Path | None = None,
    memory_every: int = 0,
    memory_ticks: int = 1,
    memory_window: int = 3,
    save_every: int = SAVE_EVERY,
    validate_every: int = VALIDATE_EVERY,
    replay_blocks: Path | None = None,
    replay_every: int = 3,
    lr: float = DEFAULT_LR,
    amp: str = "off",
    max_ticks: int = MAX_TICKS,
    seed: int = 20261023,
    log_path: Path | None = None,
    dry_run: bool = False,
    task_limit: int | None = None,
    recovery_mode: str | None = None,
    clip_norm: float = 1.0,
    warmup_updates: int = 100,
    max_attempts: int | None = None,
    formal: bool = False,
    holdout_path: Path | None = None,
    holdout_manifest_path: Path | None = None,
    hardware_probe_receipt: Path | None = None,
) -> dict[str, Any]:
    from tokenizers import Tokenizer

    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import (
        build_ckpt, build_training_state,
        model_weights_digest, restore_optimizer_state, restore_training_state,
        save_ckpt, tokenizer_hash_matches,
    )
    from .dialogue_preference import load_dialogue_checkpoint
    from .learning_stages import LearningStage
    from .optim import DMLFriendlyAdamW
    from .train_block import dense_lm_streamed_backward

    max_ticks = int(max_ticks)
    for name, value in (("updates", updates), ("save_every", save_every),
                        ("validate_every", validate_every),
                        ("memory_every", memory_every), ("reward_every", reward_every),
                        ("replay_every", replay_every), ("warmup_updates", warmup_updates)):
        if int(value) < 0:
            raise ValueError(f"{name} must be non-negative")
    if not math.isfinite(float(lr)) or float(lr) <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(float(clip_norm)) or float(clip_norm) <= 0:
        raise ValueError("clip_norm must be finite and positive")
    if memory_every and memory_rows_path is None:
        raise ValueError("--memory-every requires --memory-rows")
    if formal and memory_every and replay_blocks is None:
        raise ValueError("formal memory training requires language replay blocks")
    if int(max_ticks) < 2 or int(memory_ticks) < 0:
        raise ValueError("max_ticks must be at least 2 and memory_ticks non-negative")
    if memory_every and memory_ticks != 1:
        raise ValueError("the continuous event path executes one F per token; memory_ticks must be 1")
    if formal and not dry_run and (
            hardware_probe_receipt is None or not Path(hardware_probe_receipt).is_file()):
        raise ValueError("formal training requires --hardware-probe-receipt from a real GPU probe")
    active_checkpoint = (Path(__file__).resolve().parents[1] / "checkpoints/brain3.pt").resolve()
    if formal and Path(checkpoint_path).resolve() != active_checkpoint:
        raise ValueError("formal training must use the single active checkpoints/brain3.pt")
    hardware_device = None
    if formal and not dry_run:
        from tools.unified_training_readiness import current_hardware_identity
        hardware_device = current_hardware_identity()
    if not formal and not dry_run and Path(checkpoint_path).resolve() == active_checkpoint:
        raise ValueError("development/probe runs require a disposable checkpoint, not the active model")
    requested_updates = int(updates)
    attempt_limit = int(max_attempts) if max_attempts is not None else 2 * requested_updates
    if attempt_limit < requested_updates:
        raise ValueError("max_attempts cannot be less than the requested real updates")
    tasks = load_tasks(tasks_path, limit=task_limit)
    if dry_run:
        return {"updates": 0, "tasks": len(tasks), "dry_run": True,
                "max_ticks": max_ticks, "admission_checked": False}

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_sha = str(_file_sha256(tokenizer_path))
    checkpoint, _stage = load_dialogue_checkpoint(checkpoint_path)
    if not checkpoint.get("tokenizer_hash") or not tokenizer_hash_matches(
            checkpoint["tokenizer_hash"], tokenizer_sha):
        raise ValueError("checkpoint tokenizer identity differs from the supplied tokenizer")
    if tokenizer.get_vocab_size() > int(checkpoint["config"]["vocab_size"]):
        raise ValueError("tokenizer vocabulary exceeds the checkpoint readout")
    saved_training = dict(checkpoint.get("training_state") or {})

    memory_rows: list[dict[str, Any]] = []
    copy_labeled_targets = 0
    if memory_every:
        memory_rows = [json.loads(line) for line in
                       Path(memory_rows_path).read_text(encoding="utf-8").splitlines()
                       if line.strip()]
        if not memory_rows:
            raise ValueError("memory course has no rows")
        for row in memory_rows:
            events = memory_event_stream(row)
            copy_labeled_targets += sum(len({item.get("target_index") for item in
                                           (event.copy_sources or [])}) for event in events)
            spans, _source = memory_credit_spans(events, row)
            targets = [index for index, event in enumerate(events)
                       if event.role == "assistant" and event.train_target]
            if not targets or any(not any(span.start_index <= target <= span.end_index
                                          for span in spans) for target in targets):
                raise ValueError("memory row has an uncovered supervised target")
            if row.get("unpaired_targets"):
                raise ValueError("memory row declares unpaired targets")

    replay = _load_replay_blocks(replay_blocks)
    if not len(replay):
        # No replay corpus was supplied (e.g. a unit test): train reasoning only.
        replay_every = 0

    input_hashes = {"tasks": _file_sha256(tasks_path),
                    "memory_rows": _file_sha256(memory_rows_path) if memory_rows else None,
                    "replay_blocks": _file_sha256(replay_blocks)}
    frozen_holdout = None
    if formal and memory_every:
        from tools.unified_training_readiness import (
            inspect_memory_rows, validate_holdout_freeze,
        )

        if not len(replay):
            raise ValueError("formal memory training requires non-empty language replay")
        if holdout_path is None or holdout_manifest_path is None:
            raise ValueError("formal memory training requires an independently frozen holdout")
        frozen_holdout = validate_holdout_freeze(
            holdout_path, holdout_manifest_path, tokenizer_sha256=tokenizer_sha,
            training_data_sha256=input_hashes)
        declared = inspect_memory_rows(memory_rows_path)
        if (declared["explicit_dependency_rows"] + declared["conservative_full_history_rows"]
                < declared["rows"]):
            raise ValueError("formal memory training truncates credit without a dependency contract")

    run_identity = {
        "schema": TRAINING_CONTRACT_SCHEMA,
        "resume_boundary": dict(COURSE_RESUME_BOUNDARY),
        "formal": bool(formal),
        "frozen_holdout": frozen_holdout,
        "code": _training_code_identity(),
        "model_config": checkpoint["config"],
        "seed": int(seed),
        "task_count": len(tasks),
        "task_limit": task_limit,
        "tasks_sha256": input_hashes["tasks"],
        "memory_rows": len(memory_rows),
        "memory_rows_sha256": input_hashes["memory_rows"],
        "replay_sha256": input_hashes["replay_blocks"],
        "tokenizer_sha256": tokenizer_sha,
        "schedule": {"memory_every": int(memory_every),
                     "reward_every": int(reward_every),
                     "replay_every": int(replay_every),
                     "priority": ["reward", "memory", "replay", "reasoning"],
                     "phase": "global_data_cursor_one_based_divisible",
                     "validate_every": int(validate_every)},
        "forward": {"max_ticks": max_ticks, "memory_ticks": int(memory_ticks),
                    "memory_window": int(memory_window), "amp": str(amp)},
        "objective": {"weights": dict(OBJECTIVE_WEIGHTS),
                      "language_protection_weight": LANGUAGE_PROTECTION_WEIGHT,
                      "critic_weight": float(critic_weight),
                      "reward_candidates": int(reward_candidates),
                      "reward_max_new": int(reward_max_new),
                      "reward_unlikelihood_weight": float(reward_unlikelihood_weight),
                      "reward_critic_weight": float(reward_critic_weight),
                      "copy_source_annotation_mode": "explicit_only",
                      "copy_labeled_targets": copy_labeled_targets},
        "optimizer": {"kind": "DMLFriendlyAdamW", "peak_lr": float(lr),
                      "warmup_updates": int(warmup_updates),
                      "clip_norm": float(clip_norm), "betas": [0.9, 0.999],
                      "eps": 1e-8, "weight_decay": 0.01},
    }
    # Canonical JSON types make identities portable (e.g. config tuples/lists).
    run_identity = json.loads(json.dumps(run_identity, allow_nan=False))
    if formal:
        from tools.unified_training_readiness import (
            hardware_contract, validate_hardware_probe,
        )
        if reward_every or critic_weight or task_limit is not None:
            raise ValueError("the hardware probe covers the unified memory/reasoning course only")
        validate_hardware_probe(
            hardware_probe_receipt,
            expected_contract=hardware_contract(
                model_config=checkpoint["config"], tokenizer_sha256=tokenizer_sha,
                training_data_sha256={"tasks": run_identity["tasks_sha256"],
                                      "memory_rows": run_identity["memory_rows_sha256"],
                                      "replay_blocks": run_identity["replay_sha256"]},
                amp=amp, memory_ticks=memory_ticks, max_ticks=max_ticks),
            expected_device=hardware_device)
    run_identity["signature"] = _contract_signature(run_identity)
    recovery_mode = _admit_training_contract(saved_training, run_identity,
                                             recovery_mode)
    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    rng = random.Random(int(seed))
    if recovery_mode == "exact_resume":
        if saved_training.get("resume_boundary") != COURSE_RESUME_BOUNDARY:
            raise ValueError("exact_resume requires the completed-row boundary contract")
        if saved_training.get("live_state") is not None:
            raise ValueError("row-boundary checkpoint cannot contain an ephemeral live state")
        _validate_exact_adam(checkpoint, model, saved_training)
        restore_training_state(checkpoint, model=model, trainer_rng=rng)
        restore_optimizer_state(optimizer, model, checkpoint)
    else:
        # A new computational contract inherits weight/counter lineage, never
        # the previous course's cursor, live state, momentum, or RNG schedule.
        import numpy as np

        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        saved_training = {}
    base_step = int(checkpoint.get("global_step", 0))
    base_tokens = int(checkpoint.get("seen_tokens", 0))
    base_memory_cursor = int(saved_training.get("memory_cursor", 0))
    base_data_cursor = int(saved_training.get("data_cursor", 0))
    inherited_digest = str(saved_training.get("inherited_weight_digest")
                           or model_weights_digest(model))
    optimizer_start_update = int(saved_training.get("optimizer_start_update", base_step))
    applied_updates = 0
    seen_delta = 0
    memory_cursor = 0
    last_credit_boundary = saved_training.get("credit_spans")
    last_memory = saved_training.get("memory") or {}
    from .continuous import Brain3Runtime

    runtime = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=int(memory_ticks),
        max_new_tokens=48, tokenizer_sha256=tokenizer_sha)

    log_handle = log_path.open("a", encoding="utf-8", buffering=1) if log_path else None
    index = 0
    last_saved_index = 0
    update: dict[str, Any] = {"applied": False, "reason": "none"}

    def save_position() -> None:
        """Save weights + the complete A15 position; failure aborts the run."""
        nonlocal last_saved_index
        # Each memory row starts its own empty causal store. The previous row's
        # temporary database has ended; its UUID/version is audit evidence,
        # never a claim that a live memory can be resumed from a deleted path.
        if runtime.store is not None:
            raise RuntimeError("cannot checkpoint before the memory row is closed")
        training_state = build_training_state(
            model=model,
            global_update=base_step + applied_updates,
            tokenizer_tokens=base_tokens + seen_delta,
            memory_cursor=base_memory_cursor + memory_cursor,
            data_cursor=base_data_cursor + index,
            row_order=run_identity,
            trainer_rng=rng,
            credit_spans=last_credit_boundary,
            live_state=None,
            memory_identity=last_memory.get("identity"),
            memory_version=last_memory.get("version"),
            recovery_mode="exact_resume",
            inherited_weight_digest=inherited_digest,
            optimizer_start_update=optimizer_start_update)
        training_state["resume_boundary"] = dict(COURSE_RESUME_BOUNDARY)
        training_state["memory"]["scope"] = "completed_row_evidence_only"
        training_state["optimizer_state_parameter_names"] = [
            name for name, parameter in model.named_parameters()
            if optimizer.state.get(parameter)]
        extra = dict(checkpoint.get("extra") or {})
        extra["reasoning_training"] = {
            "steps": index, "max_ticks": max_ticks, "lr": float(lr),
            "tasks": len(tasks),
            "global_update": training_state["global_update"],
            "optimizer_steps": int(applied_updates),
            "invocation_recovery_mode": recovery_mode,
            "training_contract_signature": run_identity["signature"],
            "copy_source_annotation_mode": "explicit_only",
            "copy_labeled_targets": copy_labeled_targets}
        state = build_ckpt(model, optimizer, config=checkpoint["config"],
                           global_step=training_state["global_update"],
                           seen_tokens=training_state["tokenizer_tokens"],
                           epoch=int(checkpoint.get("epoch", 0)),
                           shard=int(checkpoint.get("shard", 0)),
                           block_offset=int(checkpoint.get("block_offset", 0)),
                           tokenizer_path=str(tokenizer_path),
                           extra=extra, copy_tensors=False,
                           training_state=training_state)
        save_ckpt(state, str(checkpoint_path), require_training_state=True)
        last_saved_index = index
        if log_handle is not None:
            log_handle.write(json.dumps({
                "event": "save", "step": index,
                "global_update": training_state["global_update"],
                "seen_tokens": training_state["tokenizer_tokens"],
                "memory_cursor": training_state["memory_cursor"],
                "data_cursor": training_state["data_cursor"]},
                ensure_ascii=False) + "\n")

    try:
        while applied_updates < requested_updates:
            if index >= attempt_limit:
                if index > last_saved_index:
                    save_position()
                raise RuntimeError(
                    "attempt budget exhausted without enough usable updates: "
                    f"{applied_updates}/{requested_updates} real updates after "
                    f"{index} attempts; checkpoint saved at the consumed-data boundary")
            current_lr = _warmup_learning_rate(
                float(lr), int(warmup_updates), base_step + applied_updates,
                optimizer_start_update)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            # ``index`` is local to this invocation.  The branch schedule is a
            # property of the continuous course position, so a resumed run
            # must use the restored global data cursor or the first resumed
            # step can silently switch from memory to reasoning (and vice
            # versa), changing both data identity and optimizer history.
            course_position = base_data_cursor + index + 1
            use_reward = (reward_every and course_position % int(reward_every) == 0)
            use_memory = (memory_every and course_position % int(memory_every) == 0)
            if use_reward:
                from .verifiable_reward import reward_step

                task = tasks[rng.randrange(len(tasks))]
                optimizer.zero_grad(set_to_none=True)
                # Reward candidates, their prompts and the teacher-forced
                # positive/negative responses all use the same live runtime.
                # Count the exact IDs that entered F across that whole helper;
                # this excludes generated/teacher EOS targets that are never
                # observed, and includes every fresh header/session/prefix.
                with _count_runtime_f_tokens(runtime) as token_counter:
                    loss, reward_stats = reward_step(
                        runtime, task, rng, device=device, amp=amp,
                        stage=LearningStage.DIALOGUE_POSTTRAINING,
                        candidates=int(reward_candidates),
                        max_new=int(reward_max_new),
                        unlikelihood_weight=float(reward_unlikelihood_weight),
                        critic_weight=float(reward_critic_weight))
                if not math.isfinite(float(loss.detach())):
                    raise RuntimeError("non-finite reward loss")
                # reward_step (a non-runtime objective helper) has already run
                # its own backward; the trainer still owns clip/step/counting.
                update = _clip_and_step(model, optimizer, clip_norm=clip_norm)
                update["loss"] = float(loss.detach().cpu())
                if update["applied"]:
                    applied_updates += 1
                reward_tokens = int(token_counter["tokens"])
                reward_stats["tokens"] = reward_tokens
                seen_delta += reward_tokens
                index += 1
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "step", "step": index, "kind": "reward",
                        "loss": update["loss"],
                        "rewards": reward_stats.get("rewards"),
                        "update": _update_log(update, base_step, applied_updates),
                        # One runtime-F count for every candidate and
                        # teacher-forced response in this reward step.
                        "tokens": int(reward_stats.get("tokens") or 0),
                    }, ensure_ascii=False) + "\n")
            elif use_memory:
                # Advance a cursor only on memory steps. Using the outer index
                # (which also counts replay/reward steps) skipped half of the
                # rows whenever memory_every > 1.
                # Sampling uses the RESTORED global position, while the saved
                # counter keeps accumulating from the same base. The old code
                # sampled from local cursor 0 after a resume, replaying the head
                # of the corpus while the checkpoint claimed a later position.
                row = memory_rows[(base_memory_cursor + memory_cursor)
                                  % len(memory_rows)]
                memory_cursor += 1
                events = memory_event_stream(row)
                if not any(event.role == "assistant" and event.train_target
                           for event in events):
                    raise RuntimeError("memory row has no supervised assistant turn")
                optimizer.zero_grad(set_to_none=True)
                with tempfile.TemporaryDirectory(prefix="memory_row_") as directory:
                    from .persistent_memory import PersistentMemoryStore

                    # The row's store starts EMPTY.  Every fact becomes readable
                    # only when its own event is observed inside the loop below;
                    # pre-filling the row would make later facts visible before
                    # the questions that must not see them.
                    store = PersistentMemoryStore(Path(directory) / "row.db",
                                                  create=True)
                    try:
                        runtime.ticks = int(memory_ticks)
                        runtime.reset_thought()
                        runtime.bind_memory(store, partition="memory_stream")
                        replay_block = (replay[rng.randrange(len(replay))]
                                        if len(replay) else None)
                        with _training_autocast(amp, device):
                            row_stats = consume_memory_row(runtime, row)
                            # A13: merge the runtime's per-target sums here,
                            # normalized by each target's own count, then take
                            # exactly one backward/clip/step for this update.
                            merged_loss = _merge_objective_terms(
                                row_stats.get("terms"))
                            update, language_loss, replay_tokens = (
                                _real_update_with_language(
                                    model, optimizer, merged_loss,
                                    replay_block, device=device, amp=amp,
                                    clip_norm=clip_norm))
                        # The memory position is evidence for the checkpoint,
                        # captured while the store this row wrote is still open.
                        last_memory = {
                            "identity": str(store.store_uuid),
                            "version": int(store.latest_version),
                            "partition": "memory_stream",
                        }
                        last_credit_boundary = {
                            "sample_id": row.get("sample_id"),
                            "source": row_stats.get("credit_span_source"),
                            "spans": row_stats.get("spans"),
                            "events": row_stats.get("events"),
                        }
                        row_stats["state_norm"] = float(
                            runtime.thought.state.detach().norm())
                        row_stats["ticks_done"] = int(runtime.thought.ticks_done)
                    finally:
                        runtime.unbind_memory()
                        runtime.reset_thought()
                        store.close()
                if update["applied"]:
                    applied_updates += 1
                loss_value = row_stats["loss_value"]
                if str(device) == "cuda":
                    torch.cuda.empty_cache()
                # Real tokenizer tokens, not string length.
                seen_delta += int(row_stats["tokens"]) + int(replay_tokens)
                index += 1
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "step", "step": index, "kind": "memory",
                        "sample_id": row.get("sample_id"),
                        "loss": loss_value,
                        "language_loss": update.get("language_loss"),
                        "replay_tokens": int(replay_tokens),
                        "turns": int(row_stats["dialogue_count"]),
                        "events": int(row_stats["events"]),
                        "spans": row_stats["spans"],
                        "credit_span_source": row_stats["credit_span_source"],
                        "tokens": int(row_stats["tokens"]),
                        "terms": _term_log(row_stats.get("terms")),
                        "merged_loss": update.get("loss"),
                        "update": _update_log(update, base_step, applied_updates),
                        "state_norm": round(row_stats["state_norm"], 2),
                        "ticks": row_stats["ticks_done"]},
                        ensure_ascii=False) + "\n")
            elif len(replay) and int(replay_every) > 0 and course_position % int(replay_every) == 0:
                block = replay[rng.randrange(len(replay))]
                tokens = torch.tensor(block[None], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                # The real forward AND backward must run inside autocast; the
                # old code only put a counter there, so bf16 never reached the
                # replay graph at all.
                with _training_autocast(amp, device):
                    loss = dense_lm_streamed_backward(model, tokens)
                update = _clip_and_step(model, optimizer, clip_norm=clip_norm)
                update["loss"] = (None if loss is None
                                  else float(loss.detach().cpu()))
                if update["applied"]:
                    applied_updates += 1
                seen_delta += int(tokens.numel())
                index += 1
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "replay", "step": index,
                        "loss": update["loss"],
                        "update": _update_log(update, base_step, applied_updates),
                    }, ensure_ascii=False) + "\n")
            else:
                task = tasks[rng.randrange(len(tasks))]
                optimizer.zero_grad(set_to_none=True)
                loss, stats = reasoning_step(model, tokenizer, task, rng,
                                             device=device, amp=amp,
                                             critic_weight=critic_weight,
                                             max_ticks=max_ticks)
                update = _real_update(model, optimizer, loss,
                                      clip_norm=clip_norm)
                if update["applied"]:
                    applied_updates += 1
                seen_delta += int(stats.get("tokens", 0))
                index += 1
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "step", "step": index, "kind": "reasoning",
                        "task_id": task.get("task_id"),
                        "loss": float(loss.detach().cpu()),
                        "ticks": stats.get("ticks"),
                        "anchors": stats.get("anchors"),
                        "family": task.get("family"),
                        "head_stop_mean": stats.get("head_stop_mean"),
                        "head_check_mean": stats.get("head_check_mean"),
                        "head_copy_mean": stats.get("head_copy_mean"),
                        "plan_loss": stats.get("plan_loss"),
                        "update": _update_log(update, base_step, applied_updates),
                        "mean_depth_ce": float(
                            stats["depth_ce"].mean().detach().cpu())
                        if "depth_ce" in stats else None,
                    }, ensure_ascii=False) + "\n")
            # Save BEFORE any evaluation: a failed save must abort the run, and
            # nothing may be scored as if it came from the file that was not
            # actually written.
            if (update.get("applied") and save_every
                    and (base_step + applied_updates - optimizer_start_update)
                    % int(save_every) == 0):
                save_position()
            # Diagnostics and checkpoints happen after BOTH kinds of update:
            # replay steps count toward the real update number, so a boundary
            # can land on a replay step (e.g. 3000 % replay_every == 0).
            if (update.get("applied") and validate_every
                    and (base_step + applied_updates - optimizer_start_update)
                    % int(validate_every) == 0):
                model.eval()
                # Diagnostics must not consume the course RNG after a saved
                # boundary, otherwise a resumed course draws a different row.
                probe_rng = random.Random(int(seed) + base_step + applied_updates)
                with torch.random.fork_rng(), torch.no_grad():
                    probe = tasks[probe_rng.randrange(len(tasks))]
                    probe_loss, probe_stats = reasoning_step(
                        model, tokenizer, probe, probe_rng, device=device, amp=amp,
                        max_ticks=max_ticks)
                model.train()
                if log_handle is not None:
                    log_handle.write(json.dumps({
                        "event": "validate", "step": index,
                        "global_update": base_step + applied_updates,
                        "probe_loss": float(probe_loss.detach().cpu()),
                        "ticks": probe_stats.get("ticks"),
                    }, ensure_ascii=False) + "\n")
        if index > last_saved_index:
            save_position()
    finally:
        if log_handle is not None:
            log_handle.close()

    return {"updates": applied_updates, "attempted_updates": index,
            "requested_updates": requested_updates, "remaining_updates": 0,
            "global_update": base_step + applied_updates,
            "optimizer_steps": int(applied_updates),
            "tasks": len(tasks), "max_ticks": max_ticks,
            "memory_rows_seen": memory_cursor,
            "recovery_mode": recovery_mode,
            "checkpoint": str(checkpoint_path)}


def main_train_reasoning(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="train-reasoning")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--validate-every", type=int, default=VALIDATE_EVERY)
    parser.add_argument("--replay-blocks", type=Path, default=None)
    parser.add_argument("--replay-every", type=int, default=3)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--amp", choices=("off", "bf16"), default="off")
    parser.add_argument("--max-ticks", type=int, default=MAX_TICKS)
    parser.add_argument("--critic-weight", type=float, default=0.0)
    parser.add_argument("--reward-every", type=int, default=0)
    parser.add_argument("--reward-candidates", type=int, default=2)
    parser.add_argument("--reward-max-new", type=int, default=16)
    parser.add_argument("--reward-unlikelihood-weight", type=float, default=0.3)
    parser.add_argument("--reward-critic-weight", type=float, default=0.2)
    parser.add_argument("--task-limit", type=int, default=None)
    parser.add_argument("--memory-rows", type=Path, default=None)
    parser.add_argument("--memory-every", type=int, default=0)
    parser.add_argument("--memory-ticks", type=int, default=1,
                        help="continuous token transitions are fixed at 1; other values are rejected")
    parser.add_argument("--memory-window", type=int, default=3,
                        help="legacy metadata only; credit_spans determines the actual graph boundary")

    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recovery-mode",
                        choices=("exact_resume", "fresh_optimizer"),
                        default=None,
                        help="restore Adam exactly, or continue counters with a "
                             "fresh optimizer (recorded in the checkpoint)")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--warmup-updates", type=int, default=100,
                        help="warm up once from the optimizer's saved real-update origin")
    parser.add_argument("--max-attempts", type=int, default=None,
                        help="finite attempt budget; default is twice the requested real updates")
    parser.add_argument("--development", action="store_true",
                        help="explicitly non-formal development run; never a readiness certificate")
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument("--hardware-probe-receipt", type=Path)
    args = parser.parse_args(argv)
    if not args.development and not args.dry_run:
        from .architecture_guard import check_sources
        check_sources()
    result = train_reasoning_loop(
        {"tokenizer": str(args.tokenizer)}, checkpoint_path=args.checkpoint,
        tasks_path=args.tasks, tokenizer_path=args.tokenizer,
        updates=args.updates, save_every=args.save_every,
        validate_every=args.validate_every, replay_blocks=args.replay_blocks,
        replay_every=args.replay_every, lr=args.lr, amp=args.amp,
        max_ticks=args.max_ticks, seed=args.seed, log_path=args.log,
        critic_weight=args.critic_weight,
        reward_every=args.reward_every,
        reward_candidates=args.reward_candidates,
        reward_max_new=args.reward_max_new,
        reward_unlikelihood_weight=args.reward_unlikelihood_weight,
        reward_critic_weight=args.reward_critic_weight,
        dry_run=args.dry_run, task_limit=args.task_limit,
        memory_rows_path=args.memory_rows, memory_every=args.memory_every,
        memory_ticks=args.memory_ticks, memory_window=args.memory_window,
        recovery_mode=args.recovery_mode, clip_norm=args.clip_norm,
        warmup_updates=args.warmup_updates,
        max_attempts=args.max_attempts, formal=not args.development,
        holdout_path=args.holdout, holdout_manifest_path=args.holdout_manifest,
        hardware_probe_receipt=args.hardware_probe_receipt,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
