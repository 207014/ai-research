"""Single runtime for the one Brain3 cognitive body.

Text, RGB and PCM observations all enter the same Brain3BlockLM and the same
ThoughtState.  This runtime contains no second memory implementation and no
separate answer expert.  Persistent long-term memory is stage-gated elsewhere
and remains dormant during foundation_pretraining.
"""
from __future__ import annotations

import hashlib
import math
import os
from copy import deepcopy
from contextlib import contextmanager
from functools import wraps
from uuid import uuid4
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.utils.checkpoint
from torch import nn
from tokenizers import Tokenizer

from .block_lm import BlockLMConfig, Brain3BlockLM, ThoughtState
from .dialogue_training import (
    ASSISTANT_PREFIX,
    EOS_ID,
    HEADER_TEMPLATE,
    ROLE_PREFIXES,
)
from .learning_stages import LearningStage, validate_checkpoint_contract
from .metacognition import CognitiveAssessment, ReadOnlyAssessmentLog, assess_state_change
from .sensory import Brain3SensoryEncoder

SOURCE_TYPES = frozenset(("user_assertion", "sensed", "tool_result", "endogenous", "question", "system_instruction"))
# Snapshots carry aligned copy-token provenance and the open speech segment.
# A pre-attribution trace is retained with explicit unknown fields on restore;
# no source is inferred from the old token text.
RUNTIME_SCHEMA = "brain3/runtime/4"
COPY_AGGREGATION = "grouped_token_sum/v1"
SPEECH_TRACE_FIELDS = frozenset((
    "token", "stop", "vocab_probability", "copy_probability",
    "mixed_probability", "copy_gate", "copy_sources",
    "copy_aggregation",
))


from .hashing import sha256_file as _sha256


@dataclass(frozen=True)
class Observation:
    event_id: str
    text: str
    source: str = "user_assertion"
    valid_at: int | None = None

    def __post_init__(self) -> None:
        if not self.event_id or (not self.text and self.source != "endogenous"):
            raise ValueError("observation must have nonempty event_id and text")
        if self.source not in SOURCE_TYPES:
            raise ValueError("unknown observation provenance")
        if self.valid_at is not None and (type(self.valid_at) is not int or self.valid_at < 0):
            raise ValueError("valid_at must be a nonnegative integer or None")


SESSION_MARKER = "[新会话]{observed_time}\n"


@dataclass
class TurnResult:
    """One turn of the one timeline: what was said and the state it left."""

    reply: str
    loss: torch.Tensor | None
    recalled: tuple[str, ...]
    state_norm: float
    ticks_done: int
    # Per-target loss SUMS and COUNTS (A13).  The runtime forms differentiable
    # terms; only the trainer applies objective weights, normalises by each
    # target's own count, clips once and steps once.  ``None`` when this turn
    # carried no supervised target.
    terms: dict[str, dict[str, Any]] | None = None


@dataclass(frozen=True)
class SpeechStep:
    """One committed token, or a stop signal which itself does not advance F.

    ``text`` is the cumulative decode of this event, not a string delta: a BPE
    token need not contain a whole character. Events separated by an external
    observation have different identities, while the thought stays continuous.
    A newly started event consumes its assistant cue before making this readout.
    """

    event_id: str
    token_id: int | None
    text: str
    stopped: bool
    stop_probability: float
    recalled: tuple[str, ...]


def copy_attention_nll(alpha: torch.Tensor, match: torch.Tensor) -> torch.Tensor:
    """Negative log mass on matching evidence positions.

    ``alpha`` is the already-softmaxed copy attention over evidence positions;
    ``match`` marks explicitly declared, validated source positions. Equal
    tokens elsewhere are not automatically valid sources. Applying softmax
    again would cap the best achievable probability at e/(e+N-1) and shrink the
    gradient by ~1/N, so the objective acts on the probability level directly.
    """
    # Several positions contribute only when the source declaration explicitly
    # admits all of them. Maximise their union, not the average per position.
    mass = (alpha * match.float()).sum(dim=-1).clamp_min(1e-9)
    return -torch.log(mass)


def _recompute_forward(function, *tensors):
    """Activation checkpoint for one pure tensor forward.

    ``function`` must be a pure function of ``tensors``: the event tokens, the
    boundary state and the recalled bank were all fixed before the call, so a
    recompute never writes SQLite, never advances the event clock and returns
    the same readout.  Without a checkpoint every event activation of a credit
    span stays alive until the span backward; with it only the boundary state
    is kept and the forward is replayed during backward.
    """
    if not torch.is_grad_enabled() or not any(
            tensor is not None and tensor.requires_grad for tensor in tensors):
        return function(*tensors)
    return torch.utils.checkpoint.checkpoint(function, *tensors, use_reentrant=False)


def _atomic_timeline_event(function):
    """Reject an incomplete event without changing its causal timeline."""
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with self._timeline_transaction():
            return function(self, *args, **kwargs)
    return wrapped


class Brain3Runtime(nn.Module):
    """The only live runtime around Brain3BlockLM.

    Training, evaluation and the entity all run THIS loop:

        observe the new event -> recall (unconditional) -> commit one real F
        transition per spoken/teacher token through the same F -> write facts
        back -> continue the same timeline.

    There is no second generation path, no second memory path and no
    detach-between-turns "continuous" training here.  A spoken token is never
    re-read from the turn-start state: the state each token commits is the one
    the next token reads.
    """

    def __init__(
        self,
        core: Brain3BlockLM,
        tokenizer: Tokenizer,
        sensory: Brain3SensoryEncoder | None = None,
        *,
        learning_stage: LearningStage,
        sensory_trained: bool,
        ticks: int = 2,
        max_new_tokens: int = 48,
        partition: str = "live",
        user_id: str = "live",
        started_at: str = "",
        tokenizer_sha256: str | None = None,
    ) -> None:
        super().__init__()
        self.core = core
        self.tokenizer = tokenizer
        if sensory is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(421312)
                sensory = Brain3SensoryEncoder(int(core.config.dim))
        self.sensory = sensory
        self.learning_stage = LearningStage(learning_stage)
        self.sensory_trained = bool(sensory_trained)
        self.checkpoint_sha256: str | None = None
        self.tokenizer_sha256 = str(tokenizer_sha256 or hashlib.sha256(
            tokenizer.to_str().encode("utf-8")).hexdigest())
        self.thought: ThoughtState | None = None
        self.event_tick = 0
        # Event observation and evidence commit are different clocks.  A
        # direct/manual memory write must not create a phantom observation, and
        # observing a user turn must not advance the event clock twice merely
        # because the same turn is also written to long-term memory.
        self.memory_tick = 0
        self.cognitive_tick = 0
        self.latest_observation: Observation | None = None
        # Read-only trace of the last spoken utterance: one entry per generated
        # token with the exact shared readout attribution. It explains whether
        # the chosen token came from the vocabulary path or recalled evidence
        # without changing the speech policy.
        self.last_speech_trace: list[dict[str, Any]] = []
        # Only a cursor into the existing event log; no second thought or
        # generation cache. A new observation closes this contiguous segment.
        self._speech_event_id: str | None = None
        self._seen_event_ids: set[str] = set()
        self._observation_log: list[dict[str, Any]] = []
        # The event the entity has just observed and not yet answered.  A
        # response is teacher-forced against THIS event, so it must be the
        # last observed one and it must be a user/tool event; a later event
        # becomes observable only after it is actually observed.
        self._last_observed: tuple[list[int], str, str, str] | None = None
        # Full token history of this one continuous timeline. Every observed
        # event advances F token by token; this list is the context each
        # per-token transition receives.
        self._timeline_ids: list[int] = []
        self._last_token_readout: dict[str, Any] = {}
        # A persisted stream namespace prevents new lives on the same store
        # from silently reusing event_1/manual_1 evidence identities.
        self._stream_id = uuid4().hex
        self._cognitive_observer: ReadOnlyAssessmentLog | None = None
        self.last_cognitive_assessment: CognitiveAssessment | None = None
        self.cognitive_observation_error: str | None = None
        # One external fact store (read and written by the SAME loop).
        self.store = None
        self.view = None
        self.partition = str(partition)
        # One dialogue timeline: only the new turn is serialised; the state is
        # what carries the past.
        # Recurrent depth of the parallel readout path (reasoning/replay).  The
        # entity path does not use it: it commits exactly one F transition per
        # spoken or teacher-forced token.
        self.ticks = int(ticks)
        self.max_new_tokens = int(max_new_tokens)
        self.user_id = str(user_id)
        self.started_at = str(started_at)
        self._header_sent = False
        self._last_session: str | None = None

    @classmethod
    def from_current(cls, root: Path, *, record_awareness: bool = True) -> "Brain3Runtime":
        root = Path(root).resolve()
        checkpoint = root / "checkpoints" / "brain3.pt"
        # The restored 128k tokenizer is the single local runtime asset.  Do
        # not fall back to the retired corpus_out path: loading a different
        # tokenizer would change token identity while leaving the checkpoint
        # tensor shapes apparently compatible.
        tokenizer_file = root / "tools" / "tokenizer_128k.json"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        cp = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        stage = validate_checkpoint_contract(cp.get("extra"))
        config = BlockLMConfig(**cp["config"])
        core = Brain3BlockLM(config)
        core.load_state_dict(cp["model"], strict=True)

        if cp.get("tokenizer_hash") is not None:
            from .checkpoint import tokenizer_hash, tokenizer_hash_matches
            if not tokenizer_hash_matches(cp["tokenizer_hash"], tokenizer_hash(str(tokenizer_file))):
                raise ValueError("tokenizer does not match current checkpoint")

        extra = cp.get("extra") or {}
        sensory_dim = int(extra.get("sensory_dim", config.dim))
        if sensory_dim < 2 or sensory_dim % 2 or sensory_dim > config.dim:
            raise ValueError("invalid sensory width")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(421312)
            sensory = Brain3SensoryEncoder(sensory_dim)
        sensory_state = extra.get("sensory_state")
        sensory_trained = bool(extra.get("sensory_trained", False))
        if sensory_state is not None:
            sensory.load_state_dict(sensory_state, strict=True)
        elif sensory_trained:
            raise ValueError("checkpoint claims trained sensory frontend without sensory state")

        runtime = cls(
            core,
            Tokenizer.from_file(str(tokenizer_file)),
            sensory,
            learning_stage=stage,
            sensory_trained=sensory_trained,
            tokenizer_sha256=_sha256(tokenizer_file),
        )
        runtime.checkpoint_sha256 = _sha256(checkpoint)
        if record_awareness:
            from uuid import uuid4
            runtime.enable_cognitive_observation(
                root / "observations" / "awareness" / ("brain3_" + uuid4().hex + ".jsonl")
            )
        return runtime.eval()

    def enable_cognitive_observation(self, path: Path) -> None:
        if self._cognitive_observer is not None:
            raise RuntimeError("cognitive observation already enabled")
        self._cognitive_observer = ReadOnlyAssessmentLog(Path(path))
        self.last_cognitive_assessment = None
        self.cognitive_observation_error = None

    @property
    def cognitive_observation_path(self) -> Path | None:
        return None if self._cognitive_observer is None else self._cognitive_observer.path

    def _encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text).ids
        device = self.core.encoder.embedding.weight.device
        return torch.tensor([ids], dtype=torch.long, device=device)

    @torch.no_grad()
    @_atomic_timeline_event
    def observe(
        self,
        event: Observation | str,
        text: str | None = None,
        *,
        source: str = "sensed",
        valid_at: int | None = None,
        preserve_state: bool = True,
    ) -> ThoughtState:
        if isinstance(event, str):
            if not isinstance(text, str):
                raise TypeError("observe(event_id, text) requires text")
            event = Observation(event_id=event, text=text, source=source, valid_at=valid_at)
        elif text is not None or not isinstance(event, Observation):
            raise TypeError("observe accepts Observation or event_id + text")
        if event.event_id in self._seen_event_ids and preserve_state:
            raise ValueError("duplicate observation identity")
        tokens = self._encode(event.text)
        if tokens.shape[1] < 1:
            raise ValueError("BPE observation must contain at least one token")
        if not preserve_state:
            self.reset_thought()
        self._observe_ids(tokens[0].tolist())

        self.event_tick += 1
        self.latest_observation = event
        self._seen_event_ids.add(event.event_id)
        self._observation_log.append({
            "known_at": self.event_tick,
            "event_id": event.event_id,
            "text": event.text,
            "source": event.source,
            "valid_at": event.valid_at,
        })
        self._last_observed = None
        self.finish_speech()
        return self.thought


    # ==================== D. one continuous dialogue timeline ====================
    def clone_thought(self) -> ThoughtState:
        """Detached, independent copy of the live timeline (evaluation only)."""
        return self._detached_thought()

    @contextmanager
    def _timeline_transaction(self, *, sampling: bool = False,
                              generator: torch.Generator | None = None):
        # Transitions replace tensor references, so a shallow ThoughtState copy
        # preserves both the old values and the differentiable graph. Event
        # containers are copied once per event, never once per token. Memory
        # writes happen after the observation transaction, not inside it.
        names = ("thought", "event_tick", "cognitive_tick", "latest_observation",
                 "_stream_id", "_header_sent", "_last_session", "_last_observed",
                 "_timeline_ids", "_last_token_readout", "_seen_event_ids",
                 "_observation_log", "last_speech_trace", "_speech_event_id")
        previous = {name: getattr(self, name) for name in names}
        if self.thought is not None:
            self.thought = replace(self.thought)
        self._timeline_ids = list(self._timeline_ids)
        self._seen_event_ids = set(self._seen_event_ids)
        self._observation_log = list(self._observation_log)
        self.last_speech_trace = list(self.last_speech_trace)
        rng = (None if not sampling else
               torch.get_rng_state() if generator is None else generator.get_state())
        try:
            yield
        except BaseException:
            for name, value in previous.items():
                setattr(self, name, value)
            if rng is not None:
                if generator is None:
                    torch.set_rng_state(rng)
                else:
                    generator.set_state(rng)
            raise

    def reset_thought(self) -> None:
        """Start a fresh timeline. Evaluation rows are separate lives."""
        self.thought = None
        self.last_speech_trace = []
        self._speech_event_id = None
        self._header_sent = False
        self._last_session = None
        self.event_tick = 0
        self.cognitive_tick = 0
        self._stream_id = uuid4().hex
        self._seen_event_ids = set()
        self._observation_log = []
        self.latest_observation = None
        self._last_observed = None
        self._timeline_ids = []
        self._last_token_readout = {}

    def bind_memory(self, store, *, partition: str | None = None) -> None:
        """Bind the ONE external fact store this loop reads and writes."""
        from .dialogue_memory_training import dialogue_memory_view

        mismatch = store.connection.execute(
            "SELECT 1 FROM evidence_objects WHERE partition_name=? "
            "AND tokenizer_sha256<>? LIMIT 1",
            (str(partition or self.partition), self.tokenizer_sha256)).fetchone()
        if mismatch is not None:
            raise ValueError("bound fact store tokenizer identity mismatch")
        if self.thought is not None:
            self.core.clear_recalled_memory(self.thought)
        self.store = store
        self.partition = str(partition or self.partition)
        self.view = dialogue_memory_view(store, self.partition)

    def unbind_memory(self) -> None:
        """Evaluation control: the same loop with no readable store."""
        self.store = None
        self.view = None
        if self.thought is not None:
            self.core.clear_recalled_memory(self.thought)

    def _dialogue_header_ids(self) -> list[int]:
        # The header is part of the replayed lexical stream.  An implicit wall
        # clock here would make the first event differ after restore or on
        # another machine, so require the caller/runtime to persist it.
        started = self.started_at
        if not started:
            started = "时间未提供"
        header = HEADER_TEMPLATE.format(started_at=started, user_id=self.user_id)
        return list(self.tokenizer.encode(header).ids)

    def _dialogue_event_ids(self, role: str, content: str, *,
                            session_id: str | None = None,
                            observed_time: str = "") -> list[int]:
        ids: list[int] = []
        if not self._header_sent:
            ids.extend(self._dialogue_header_ids())
            self._header_sent = True
        if session_id is not None and session_id != self._last_session:
            if self._last_session is not None:
                marker_time = observed_time or self.started_at or "时间未提供"
                ids.extend(self.tokenizer.encode(
                    SESSION_MARKER.format(observed_time=marker_time)).ids)
            self._last_session = session_id
        if role == "assistant":
            ids.extend(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
            ids.extend(self.tokenizer.encode(str(content)).ids)
            ids.append(EOS_ID)
        else:
            ids.extend(self.tokenizer.encode(
                f"{ROLE_PREFIXES[role]}：{content}\n").ids)
        return ids

    def _advance_tokens(self, ids: list[int], *, copy_ids=None,
                        readouts: bool = False) -> list[dict[str, Any]]:
        """One causal text entrance, shared by observation and every response."""
        if not ids:
            raise ValueError("empty observation")
        device = self.core.encoder.embedding.weight.device
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        previous = torch.tensor([self._timeline_ids], dtype=torch.long, device=device)
        rows = []

        def transition(memory, token, context, content):
            self._entity_token_step(
                memory.state, memory.history_mean, memory.query,
                int(token[0, 0]), context, memory, copy_ids, content=content,
                project_logits=readouts, commit=False)
            result = self._last_token_readout
            if readouts:
                rows.append(result)
            return result

        old_readout = self._last_token_readout
        candidate = None if self.thought is None else replace(self.thought)
        try:
            candidate = self.core.observe_tokens(
                tokens, thought=candidate, context_ids=previous,
                learning_stage=self.learning_stage, transition=transition)
        except BaseException:
            self._last_token_readout = old_readout
            raise
        self.thought = candidate
        self._timeline_ids.extend(int(item) for item in ids)
        return rows

    def _observe_ids(self, ids: list[int]) -> ThoughtState:
        self._advance_tokens(ids)
        return self.thought

    def observe_message(self, text: str, *, session_id: str = "live",
                        observed_time: str = "", valid_at: int | None = None,
                        role: str = "user") -> ThoughtState:
        """Observe ONE new turn on the same timeline (never the whole history)."""
        if role not in ("user", "tool", "system"):
            raise ValueError("observe_message handles user/tool/system events")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("observed event content is empty")
        self._consume_dialogue_event(role, text, session_id=session_id,
                                     observed_time=observed_time, valid_at=valid_at)
        return self.thought

    def observe_event(self, role: str, content: str, *, session_id: str,
                      observed_time: str = "",
                      valid_at: int | None = None,
                      event_id: str | None = None,
                      fact_annotations: list[dict[str, Any]] | None = None,
                      remember_fact: bool = False) -> None:
        """Observe one non-assistant event and advance the SAME state.

        This is the original-order event entry point: an event is only visible
        to the model after this call, and the fact it carries is only readable
        from the store after it has been observed.  Nothing here pre-fills a
        later event or reorders the conversation.
        """
        if role not in ("user", "tool", "system"):
            raise ValueError("observe_event handles user/tool/system events")
        if not str(content).strip():
            raise ValueError("observed event content is empty")
        if event_id is not None and event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        if fact_annotations is not None and role != "user":
            raise ValueError("fact_annotations require a user source event")
        event_id = self._consume_dialogue_event(
            role, content, session_id=session_id, observed_time=observed_time,
            valid_at=valid_at,
            event_id=event_id)
        # A user assertion becomes readable evidence only after it was actually
        # observed; a tool result is evidence the entity consumed, not a fact it
        # asserts, so it never writes the fact store.
        if role == "user" and remember_fact:
            self._remember_observed_fact(
                content, session_id=session_id, observed_time=observed_time,
                valid_at=valid_at, event_id=event_id,
                fact_annotations=fact_annotations)

    @_atomic_timeline_event
    def learn_response(self, assistant_text: str, *, session_id: str,
                       observed_time: str = "", valid_at: int | None = None,
                       event_id: str | None = None,
                       copy_sources: list[dict[str, Any]] | None = None) -> TurnResult:
        """Teacher-forced response to the last observed user/tool event.

        The user event is NOT observed again: it already advanced the state, and
        re-observing it would leak the response into its own observation.  This
        returns token CE plus separately counted stop and explicitly labeled
        copy terms; only the trainer chooses their weights and updates F.
        """
        if self._last_observed is None:
            raise RuntimeError("learn_response requires an observed user/tool event")
        if event_id is not None and event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        ids, role, content, observed_session = self._last_observed
        if role not in ("user", "tool"):
            raise RuntimeError("learn_response requires the last observed event to be user/tool")
        if observed_session != session_id:
            # The event stream preserves real session boundaries.  If the
            # supervised response belongs to a different session, the response
            # is still a real event: emit the explicit session marker instead
            # of dropping/reordering it or pretending the sessions are equal.
            marker_time = observed_time or self.started_at or "时间未提供"
            marker = self.tokenizer.encode(
                SESSION_MARKER.format(observed_time=marker_time)).ids
            self._observe_ids(marker)
            self._last_session = session_id
        ids = list(self._timeline_ids)
        recalled = self.recall_for(content)
        data = self._response_forward(
            ids, assistant_text, recalled, event_id=event_id,
            valid_at=valid_at, copy_sources=copy_sources)
        target = data["target"].reshape(-1)
        target_count = int(target.numel())
        dialogue_sum = torch.nn.functional.cross_entropy(
            data["logits"], target, reduction="sum")
        terms = {"dialogue": {"sum": dialogue_sum, "count": target_count}}
        terms.update(data["source_terms"])
        # A1/A13: the event course must consume the SAME stop supervision as the
        # unified objective. It lives here, not only in the unused learn_turn
        # entry: every output position gets 0 except the next-token-is-EOS one.
        self_series = data.get("self_series")
        if self_series is not None:
            stop_logits = self_series[-1][..., 0].reshape(-1)
            labels = (target == EOS_ID).to(stop_logits.dtype)
            stop_sum = torch.nn.functional.binary_cross_entropy_with_logits(
                stop_logits, labels, reduction="sum")
            terms["stop"] = {"sum": stop_sum, "count": int(labels.numel())}
        return TurnResult(reply=str(assistant_text),
                          loss=dialogue_sum / max(1, target_count),
                          recalled=data["recalled"],
                          state_norm=float(self.thought.state.detach().float().norm()),
                          ticks_done=int(self.thought.ticks_done),
                          terms=terms)

    @_atomic_timeline_event
    def observe_assistant(self, content: str, *, session_id: str,
                          observed_time: str = "", valid_at: int | None = None,
                          event_id: str | None = None) -> None:
        """Advance state with an already-spoken / other assistant event.

        No loss: a later task may depend on the state this event builds, so the
        transition is real, but a response that is not a training target is not
        supervised.
        """
        if event_id is not None and event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        previous = self._last_observed
        ids = self._dialogue_event_ids("assistant", content,
                                       session_id=session_id,
                                       observed_time=observed_time)
        # The serialized dataset carries EOS as a label/separator. It is never
        # a spoken observation in the live recurrent body.
        if ids and ids[-1] == EOS_ID:
            ids = ids[:-1]
        body_ids = list(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
        body_ids.extend(self.tokenizer.encode(str(content)).ids)
        preamble = ids[:-len(body_ids)] if body_ids else ids
        if preamble:
            self._observe_ids(preamble)
        if previous is not None and previous[1] in ("user", "tool"):
            self.recall_for(previous[2])
        ids = body_ids
        self._observe_event_ids("assistant", content, ids, session_id,
                                valid_at=valid_at, event_id=event_id)
        self._last_observed = (list(ids), "assistant", str(content), session_id)

    def detach_timeline(self) -> None:
        """Cut the credit graph at an event boundary (values are kept)."""
        self._truncate_timeline()

    def recall_for(self, text: str):
        """Unconditional cue-driven recall; a miss is a legitimate empty state."""
        if self.store is None or self.view is None:
            return None
        from .memory_interface import activate_recall, recall as recall_interface

        if self.thought is None:
            raise RuntimeError("observe_message() must run before recall_for()")
        query_ids = list(self.tokenizer.encode(str(text)).ids)
        if not query_ids:
            return None
        recalled = recall_interface(self.core, self.thought, self.store,
                                    self.view, query_ids,
                                    stage=self.learning_stage,
                                    recent_limit=1,
                                    recent_exclude_source_event_ids=(
                                        () if self.latest_observation is None else
                                        (self.latest_observation.event_id,)))
        activate_recall(self.core, self.thought, recalled,
                        stage=self.learning_stage,
                        memory_version=self.view.latest_version,
                        representation="dialogue_clause")
        return recalled

    def remember_turn(self, text: str, *, session_id: str = "live",
                      observed_time: str = "", valid_at: int | None = None) -> None:
        """Manually write an already-known fact into the bound store.

        This method is an explicit memory-ingest operation used by evaluation
        and setup code. A normal user turn goes through ``observe_event`` with
        remember_fact=True so its observation identity is preserved. Manual writes use their own
        deterministic identity and advance only the memory clock.
        """
        if self.store is None:
            return
        self._write_user_fact(
            text, session_id=session_id, observed_time=observed_time,
            valid_at=valid_at,
            event_id=f"{self._stream_id}:manual_memory_{self.memory_tick + 1}")

    def _write_user_fact(self, text: str, *, session_id: str,
                         observed_time: str, valid_at: int | None,
                         event_id: str,
                         fact_annotations: list[dict[str, Any]] | None = None) -> None:
        """Commit one observed user fact with a stable source identity."""
        if self.store is None:
            return
        from .dialogue_memory import write_dialogue_facts
        write_dialogue_facts(
            self.store,
            [{"sample_id": str(event_id), "events": [
                {"event_id": str(event_id),
                 "session_id": session_id,
                 # Missing wall-clock time remains missing.
                 # Source/effective time stays unknown; only observed_at uses
                 # the persistent logical order. Never substitute host time.
                 "observed_time": observed_time,
                 "valid_at": valid_at,
                 "role": "user", "content": str(text), "train_target": False,
                 "fact_annotations": fact_annotations}]}],
            self.tokenizer, tokenizer_sha256=self.tokenizer_sha256,
            partition=self.partition,
            stage=self.learning_stage,
            # The memory clock is monotone over writes.  It is intentionally
            # independent from event_tick, which counts observations in the
            # continuous subject timeline.
            observed_start=self.store.latest_observed_at + 1)
        self._refresh_memory_after_observation()

    def _refresh_memory_after_observation(self) -> None:
        """Expose one committed fact after its event has entered the timeline."""
        if self.store is None:
            return
        from .dialogue_memory_training import dialogue_memory_view

        self.memory_tick += 1
        self.view = dialogue_memory_view(self.store, self.partition)
        if self.thought is not None:
            self.core.clear_recalled_memory(self.thought)

    def _remember_observed_fact(self, text: str, *, session_id: str,
                                observed_time: str, valid_at: int | None,
                                event_id: str,
                                fact_annotations: list[dict[str, Any]] | None = None) -> None:
        """Write the fact for an event that has just entered the same F."""
        self._write_user_fact(
            text, session_id=session_id, observed_time=observed_time,
            valid_at=valid_at,
            event_id=event_id, fact_annotations=fact_annotations)

    def _prepare_user_turn(self, user_text: str, *, session_id: str,
                           observed_time: str = "") -> tuple[list[int], Any]:
        """Observe, commit, refresh and recall one user turn in one order.

        Teacher forcing uses the same observe_event entrance as free speech:
        the event is visible to the body first, then becomes readable evidence,
        and only then is the recall query formed.
        """
        if not str(user_text).strip():
            raise ValueError("user turn is empty")
        self.observe_event("user", user_text, session_id=session_id,
                           observed_time=observed_time, remember_fact=True)
        ids = list(self._last_observed[0])
        return ids, self.recall_for(user_text)

    def _truncate_timeline(self) -> None:
        """TBPTT boundary: keep the values, cut the graph (explicit truncation)."""
        if self.thought is None:
            self._last_token_readout = {}
            return
        for name in ("state", "content", "query", "history_mean", "keys",
                     "values", "last_progress", "recalled_keys",
                     "recalled_copy_keys", "recalled_values", "pre_recall_query"):
            value = getattr(self.thought, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self.thought, name, value.detach())
        self.thought.progress_log = tuple(
            item.detach() if isinstance(item, torch.Tensor) else item
            for item in self.thought.progress_log)
        # The readout cache is an execution detail, not part of the live
        # ThoughtState.  A retained-credit speech span can otherwise keep the
        # last token's autograd graph alive after the boundary is cut.
        self._last_token_readout = {}

    @staticmethod
    def _recalled_args(recalled):
        if recalled is None or recalled.bank is None:
            return None, None, None, (), None
        return (recalled.bank.keys, recalled.bank.values,
                recalled.bank.copy_keys,
                recalled.bank.transition_evidence_ids,
                recalled.bank.transition_token_ids)

    def _detached_thought(self) -> ThoughtState:
        thought = self.thought
        if thought is None:
            raise RuntimeError("no live thought")
        def detached(value):
            return value.detach().clone() if isinstance(value, torch.Tensor) else value
        return ThoughtState(
            state=detached(thought.state),
            content=detached(thought.content),
            query=detached(thought.query),
            history_mean=detached(thought.history_mean),
            keys=detached(thought.keys),
            values=detached(thought.values),
            ticks_done=int(thought.ticks_done),
            last_progress=detached(thought.last_progress),
            progress_log=tuple(detached(item) for item in thought.progress_log),
            progress_dropped=int(thought.progress_dropped),
            recalled_keys=detached(thought.recalled_keys),
            recalled_copy_keys=detached(thought.recalled_copy_keys),
            recalled_values=detached(thought.recalled_values),
            pre_recall_query=detached(thought.pre_recall_query),
            recalled_evidence_ids=tuple(thought.recalled_evidence_ids),
            recalled_token_ids=tuple(thought.recalled_token_ids),
            memory_version=thought.memory_version,
            memory_representation=thought.memory_representation)

    def _observe_event_ids(self, role: str, content: str, ids: list[int],
                           session_id: str, *, valid_at: int | None = None,
                           event_id: str | None = None) -> str:
        """Bookkeeping for one observed event; the fact write is the caller's."""
        event_id = event_id or f"{self._stream_id}:event_{self.event_tick + 1}"
        if event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        self._observe_ids(ids)
        return self._record_dialogue_event(role, content, ids, session_id,
                                           valid_at=valid_at, event_id=event_id)

    @_atomic_timeline_event
    def _consume_dialogue_event(self, role: str, content: str, *,
                                session_id: str, observed_time: str = "",
                                valid_at: int | None = None,
                                event_id: str | None = None) -> str:
        ids = self._dialogue_event_ids(role, content, session_id=session_id,
                                       observed_time=observed_time)
        return self._observe_event_ids(role, content, ids, session_id,
                                       valid_at=valid_at, event_id=event_id)

    def _record_dialogue_event(self, role: str, content: str, ids: list[int],
                               session_id: str, *, valid_at: int | None = None,
                               event_id: str | None = None) -> str:
        """Record an event whose tokens have already entered F."""
        event_id = event_id or f"{self._stream_id}:event_{self.event_tick + 1}"
        if event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        self.event_tick += 1
        source = {
            "user": "user_assertion",
            "tool": "tool_result",
            "system": "system_instruction",
            "assistant": "endogenous",
        }[role]
        event = Observation(
            event_id=event_id, text=str(content),
            source=source, valid_at=valid_at)
        self.latest_observation = event
        self._seen_event_ids.add(event.event_id)
        self._observation_log.append({
            "known_at": self.event_tick, "event_id": event.event_id,
            "text": event.text, "source": event.source, "valid_at": event.valid_at,
        })
        self._last_observed = (list(ids), role, str(content), session_id)
        self.finish_speech()
        return event.event_id

    def _entity_token_step(self, state, history_mean, query, token_id: int,
                           context, memory, copy_ids, content=None, *,
                           project_logits: bool = True, commit: bool = True):
        """Pure checkpointed F, then a single explicit commit outside replay."""
        if context is None:
            raise ValueError("the entity path requires observed context_ids")
        if memory is None:
            raise ValueError("the entity path requires the live memory state")
        device = self.core.encoder.embedding.weight.device
        token = torch.tensor([[int(token_id)]], dtype=torch.long, device=device)
        context_tensor = (context if isinstance(context, torch.Tensor) else
                          torch.tensor([list(context)], dtype=torch.long, device=device))
        # Immutable references to THIS transition; later live commits rebind
        # tensors and must not alter what backward recomputes.
        memory = replace(memory)

        def forward(state, history_mean, query):
            return self.core.token_step(
                state, history_mean, query, token,
                context_ids=context_tensor, memory=memory,
                copy_token_ids=copy_ids, content=content,
                learning_stage=self.learning_stage, return_readout=True,
                project_logits=project_logits)

        result = _recompute_forward(forward, state, history_mean, query)
        self._last_token_readout = result
        if commit:
            if self.thought is None:
                raise RuntimeError("cannot commit without a live ThoughtState")
            self.core.commit_token_readout(self.thought, result)
        return result["state"], result["history_mean"], result["query"], result["logits"]

    @_atomic_timeline_event
    def _response_forward(self, ids: list[int], assistant_text: str, recalled,
                          assistant_ids: list[int] | None = None, *,
                          valid_at: int | None = None,
                          event_id: str | None = None,
                          copy_sources: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Per-token teacher forcing after the user turn was already observed.

        Every supervised position is predicted from the state the previous token
        just committed; the assistant cue token is the first committed
        observation.  EOS is only a target: it ends the utterance and leaves
        state/query/history exactly where the last spoken token left them.
        ``assistant_ids`` lets a just-spoken turn feed back the exact tokens that
        were generated.
        """
        _keys, _values, _copy_keys, evidence_ids, copy_ids = self._recalled_args(recalled)
        prefix = list(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
        if not prefix:
            raise ValueError("assistant prefix tokenises to nothing")
        body = (list(assistant_ids) if assistant_ids is not None else
                list(self.tokenizer.encode(str(assistant_text)).ids))
        if EOS_ID in body:
            raise ValueError("EOS is a stop target, not an assistant body token")
        if self.thought is None:
            raise RuntimeError("_response_forward requires an observed timeline")
        if event_id is not None and event_id in self._seen_event_ids:
            raise ValueError("duplicate observation identity")
        source_indices: dict[int, list[int]] = {}
        if copy_sources is not None:
            if not isinstance(copy_sources, list) or not all(
                    isinstance(item, dict) for item in copy_sources):
                raise ValueError("copy_sources must be a list of explicit source labels")
            bank = None if recalled is None else recalled.bank
            if copy_sources and (bank is None or not bank.transition_source_positions):
                raise ValueError("copy source labels require recalled source provenance")
            positions = ({} if bank is None else {
                (eid, pos): index for index, (eid, pos) in enumerate(zip(
                    bank.transition_evidence_ids, bank.transition_source_positions))})
            for label in copy_sources:
                target_index = label.get("target_index")
                source_position = label.get("source_position")
                evidence_id = label.get("evidence_id")
                if (type(target_index) is not int or not 0 <= target_index < len(body)
                        or type(source_position) is not int or source_position < 1
                        or not isinstance(evidence_id, str)):
                    raise ValueError("invalid copy source target/evidence/position")
                bank_index = positions.get((evidence_id, source_position))
                if bank_index is None:
                    raise ValueError("declared copy source is absent from the causal recalled bank")
                if bank.transition_token_ids[bank_index] != body[target_index]:
                    raise ValueError("declared source token differs from the target token")
                indices = source_indices.setdefault(target_index, [])
                if bank_index in indices:
                    raise ValueError("duplicate copy source label")
                indices.append(bank_index)
        targets = body + [EOS_ID]
        # All cue tokens and all body tokens enter F once. No EOS is observed.
        rows = self._advance_tokens(prefix + body, copy_ids=copy_ids, readouts=True)
        rows = rows[len(prefix) - 1:]
        self._record_dialogue_event(
            "assistant", assistant_text, prefix + body,
            self._last_session or "live", valid_at=valid_at, event_id=event_id)
        logits_rows = [row["logits"][:, 0] for row in rows]
        self_rows = [row["self_logits"] for row in rows if row["self_logits"] is not None]
        gate_rows = [row["copy_gate_logits"][:, 0].reshape(-1) for row in rows
                     if row["copy_attention"] is not None]
        attention_rows = [row["copy_attention"][:, 0] for row in rows
                          if row["copy_attention"] is not None]
        source_terms: dict[str, dict[str, Any]] = {}
        if source_indices:
            copy_losses = []
            gate_losses = []
            for target_index, indices in source_indices.items():
                row = rows[target_index]
                if row["copy_attention"] is None or row["copy_gate_logits"] is None:
                    raise RuntimeError("source-supervised position has no copy readout")
                # Supervise only the declared source occurrences, never all
                # evidence positions that happen to contain an equal token.
                mass = row["copy_attention"][..., indices].sum(dim=-1).clamp_min(1e-9)
                copy_losses.append(-mass.log().sum())
                gate = row["copy_gate_logits"]
                gate_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
                    gate, torch.ones_like(gate), reduction="sum"))
            source_terms = {
                "copy": {"sum": torch.stack(copy_losses).sum(), "count": len(copy_losses)},
                "copy_gate": {"sum": torch.stack(gate_losses).sum(), "count": len(gate_losses)}}
        device = self.core.encoder.embedding.weight.device
        logits = torch.stack(logits_rows, dim=1)                    # [B,n,V]
        if logits.shape[0] != 1:
            raise RuntimeError("the one runtime predicts a single body at a time")
        logits = logits.reshape(-1, logits.shape[-1]).float()
        target = torch.tensor([targets], dtype=torch.long,
                              device=device).reshape(-1)
        self_series = None
        if self_rows:
            self_series = torch.stack(self_rows, dim=1).unsqueeze(0)  # [1,B,n,4]
        return {
            "logits": logits,
            "target": target,
            "self_series": self_series,
            "copy_gate_logits": (torch.stack(gate_rows, dim=1)
                                 if gate_rows else None),
            "copy_attention": (torch.stack(attention_rows, dim=1)
                               if attention_rows else None),
            "copy_evidence_ids": (None if copy_ids is None
                                  else torch.as_tensor(list(copy_ids),
                                                       dtype=torch.long,
                                                       device=device)),
            "recalled": tuple(evidence_ids),
            "source_terms": source_terms,
        }

    def teacher_forced(self, user_text: str, assistant_text: str, *,
                       session_id: str = "live",
                       observed_time: str = "") -> dict[str, Any]:
        """Observe one turn, recall, then one per-token teacher-forced readout."""
        ids, recalled = self._prepare_user_turn(
            user_text, session_id=session_id, observed_time=observed_time)
        return self._response_forward(ids, assistant_text, recalled)

    def learn_turn(self, user_text: str, assistant_text: str, *,
                   session_id: str = "live",
                   observed_time: str = "") -> TurnResult:
        """Observe one user event, then use the canonical response objective.

        ``loss`` is mean dialogue CE in both entry points. Auxiliary terms carry
        their own sums/counts; only the trainer assigns objective weights.
        """
        self.observe_event("user", user_text, session_id=session_id,
                           observed_time=observed_time, remember_fact=True)
        return self.learn_response(assistant_text, session_id=session_id,
                                   observed_time=observed_time)

    def say_turn(self, user_text: str, *, session_id: str = "live",
                 observed_time: str = "", temperature: float = 0.0,
                 generator: torch.Generator | None = None,
                 max_new_tokens: int | None = None,
                 retain_credit: bool = False,
                 remember_fact: bool = True) -> TurnResult:
        """Speak token by token from the state each token just committed.

        Speaking is not a second thinking loop and not a readout of the
        turn-start state: every spoken token is a real F transition, and the
        next prediction reads the state that transition produced.  The assistant
        cue token is the first committed observation; EOS ends the utterance
        without touching state/history/query.  ``retain_credit`` keeps this
        same transition graph connected until an immediately following
        teacher correction can send one loss back through the turn.  It is a
        short-lived caller-owned credit span; the caller must cut it at the
        next event boundary. ``remember_fact`` controls whether this user event
        is published to the bound persistent-memory store; a teaching caller
        can keep ordinary conversation in the live state and publish the
        explicit correction as the durable fact for that lesson.
        """
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        self._validate_sampling(temperature, generator)
        grad_context = torch.enable_grad() if retain_credit else torch.no_grad()
        with grad_context:
            self.observe_event("user", user_text, session_id=session_id,
                               observed_time=observed_time,
                               remember_fact=bool(remember_fact))
            # This wrapper returns only after the whole utterance. If it fails,
            # none of these output tokens reached its caller; preserve the old
            # response transaction while retaining the completed observation.
            with self._timeline_transaction(sampling=float(temperature) > 0.0,
                                            generator=generator):
                for _ in range(limit):
                    step = self.say_next(session_id=session_id, temperature=temperature,
                                         generator=generator,
                                         retain_credit=retain_credit)
                    if step.stopped:
                        break
                self.finish_speech()
        return TurnResult(reply=step.text.strip(), loss=None, recalled=step.recalled,
                          state_norm=float(self.thought.state.detach().float().norm()),
                          ticks_done=int(self.thought.ticks_done))

    @staticmethod
    def _validate_sampling(temperature: float, generator: torch.Generator | None) -> None:
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError("temperature must be finite and nonnegative")
        if generator is not None and (
                not isinstance(generator, torch.Generator) or generator.device.type != "cpu"):
            raise ValueError("speech sampling requires a CPU torch.Generator")

    def finish_speech(self) -> None:
        """Close the current output segment; keep every committed token/state.

        This is an explicit caller interruption, not a model decision. It does
        not add EOS, advance F, erase speech, or stop subsequent thinking.
        """
        self._speech_event_id = None

    def say_next(self, *, session_id: str | None = None, observed_time: str = "",
                 temperature: float = 0.0,
                 generator: torch.Generator | None = None,
                 retain_credit: bool = False) -> SpeechStep:
        """Speak at most one token from the CURRENT continuous state.

        Callers may think, observe, save, or stop between calls. Thinking keeps
        this speech segment open; a new observation starts a later segment.
        There is no timer, rule-based policy, or private cached readout here.
        Stochastic resume requires the caller to retain its generator state.
        ``retain_credit`` uses the same token transition with gradients enabled
        so one explicit later teacher correction can credit this live span.
        """
        if self.thought is None:
            raise RuntimeError("observe() must be called before say_next()")
        self._validate_sampling(temperature, generator)
        session = self._last_session if session_id is None else session_id
        session = "live" if session is None else session
        if not isinstance(session, str) or not session:
            raise ValueError("speech session_id must be a nonempty string")
        grad_context = torch.enable_grad() if retain_credit else torch.no_grad()
        with grad_context:
            with self._timeline_transaction(sampling=float(temperature) > 0.0,
                                            generator=generator):
                if self._speech_event_id is None or session != self._last_session:
                    if (self.latest_observation is not None
                            and self.latest_observation.source != "endogenous"):
                        self.recall_for(self.latest_observation.text)
                    prefix = list(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
                    if not prefix:
                        raise ValueError("assistant prefix tokenises to nothing")
                    # The ordinary event serializer owns header/session markers.
                    ids = self._dialogue_event_ids(
                        "assistant", "", session_id=session, observed_time=observed_time)[:-1]
                    self._advance_tokens(ids)
                    self._speech_event_id = self._record_dialogue_event(
                        "assistant", "", prefix, session)
                    self.last_speech_trace = []
                # Re-project after ANY intervening F/recall operation. No F is
                # executed just to read, and copy IDs travel with the live bank.
                readout = self.core.thought_readout(self.thought)
                logits = readout["logits"][:, 0].float()
                self_logits = readout["self_logits"]
                if (not bool(torch.isfinite(logits).all())
                        or (self_logits is not None and not bool(torch.isfinite(self_logits).all()))):
                    raise ValueError("speech readout contains nonfinite logits")
                stop = (0.0 if self_logits is None else
                        float(torch.sigmoid(self_logits.reshape(-1, 4)[0, 0])))
                evidence_ids = tuple(self.thought.recalled_evidence_ids)
                next_id = None
                if stop < 0.5:
                    if float(temperature) > 0.0:
                        probabilities = torch.softmax(logits / float(temperature), dim=-1).cpu()
                        next_id = int(torch.multinomial(probabilities, 1, generator=generator))
                    else:
                        next_id = int(logits.argmax())
                    vocab_probs = readout.get("vocab_probs")
                    mixed_probs = readout.get("mixed_probs")

                    def selected_probability(name: str) -> float | None:
                        values = readout.get(name)
                        if name == "vocab_probs":
                            values = vocab_probs
                        elif name == "mixed_probs":
                            values = mixed_probs
                        if values is None:
                            if name in ("vocab_probs", "mixed_probs"):
                                row = logits.detach().float().reshape(-1, logits.shape[-1])[0]
                                return float(torch.exp(
                                    row[next_id] - torch.logsumexp(row, dim=0)))
                            return None
                        value = values.detach().float().reshape(-1)
                        if value.numel() != int(logits.shape[-1]):
                            raise ValueError(f"speech readout {name} shape is invalid")
                        probability = float(value[next_id])
                        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                            raise ValueError(f"speech readout {name} is nonfinite")
                        return probability

                    def scalar_readout(name: str) -> float | None:
                        values = readout.get(name)
                        if values is None:
                            return None
                        value = values.detach().float().reshape(-1)
                        if value.numel() != 1:
                            raise ValueError(f"speech readout {name} shape is invalid")
                        result = float(value[0])
                        if not math.isfinite(result) or not 0.0 <= result <= 1.0:
                            raise ValueError(f"speech readout {name} is nonfinite")
                        return result

                    copy_sources = []
                    attention = readout.get("copy_attention")
                    copy_ids = readout.get("copy_evidence_ids")
                    if attention is not None and copy_ids is not None:
                        attention_row = attention.detach().float().reshape(-1)
                        token_row = copy_ids.detach().long().reshape(-1)
                        if (attention_row.numel() != token_row.numel()
                                or attention_row.numel() != len(evidence_ids)):
                            raise ValueError("speech copy attribution shape is invalid")
                        matching = token_row == next_id
                        for index in torch.nonzero(matching, as_tuple=False).reshape(-1).tolist():
                            weight = float(attention_row[index])
                            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                                raise ValueError("speech copy attention is nonfinite")
                            copy_sources.append({
                                "index": int(index),
                                "evidence_id": evidence_ids[index],
                                "token": int(token_row[index]),
                                "attention": weight,
                            })
                    copy_probability = selected_probability("copy_probs")
                    if copy_probability is None:
                        copy_probability = 0.0
                    self.last_speech_trace.append({
                        "token": next_id,
                        "stop": stop,
                        "vocab_probability": selected_probability("vocab_probs"),
                        "copy_probability": copy_probability,
                        "mixed_probability": selected_probability("mixed_probs"),
                        "copy_gate": scalar_readout("copy_gate"),
                        "copy_sources": copy_sources,
                        "copy_aggregation": COPY_AGGREGATION,
                    })
                stopped = next_id is None or next_id == EOS_ID
                event_id = self._speech_event_id
                if not stopped:
                    # Commit before returning. A later failed step can never
                    # retract a token that the caller has already received.
                    self._advance_tokens([next_id])
                    ids = self._last_observed[0] + [next_id]
                    prefix_size = len(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
                    text = self.tokenizer.decode(ids[prefix_size:])
                    self.latest_observation = replace(self.latest_observation, text=text)
                    self._observation_log[-1] = {**self._observation_log[-1], "text": text}
                    self._last_observed = (ids, "assistant", text, session)
                text = self._last_observed[2]
                if stopped:
                    self.finish_speech()
                return SpeechStep(event_id=event_id, token_id=None if stopped else next_id,
                                  text=text, stopped=stopped, stop_probability=stop,
                                  recalled=evidence_ids)

    def step_turn(self, user_text: str, assistant_text: str | None = None, *,
                  session_id: str = "live",
                  observed_time: str = "") -> TurnResult:
        """The single entry point: target -> teacher-forced; no target -> speak."""
        if assistant_text is None:
            return self.say_turn(user_text, session_id=session_id,
                                 observed_time=observed_time)
        return self.learn_turn(user_text, assistant_text,
                               session_id=session_id,
                               observed_time=observed_time)

    @torch.no_grad()
    @_atomic_timeline_event
    def observe_sensory(self, event: Observation, signal: torch.Tensor, *, modality: str) -> ThoughtState:
        if modality not in ("image", "audio"):
            raise ValueError("modality must be image or audio")
        if not isinstance(signal, torch.Tensor):
            raise TypeError("sensory input must be a torch.Tensor")
        core_device = self.core.encoder.embedding.weight.device
        sensory_device = next(self.sensory.parameters()).device
        if core_device != sensory_device:
            raise RuntimeError("core and sensory frontend must use the same device")
        signal = signal.to(device=core_device, dtype=torch.float32)
        self.sensory.encode(signal, modality)
        self.observe(event)
        assert self.thought is not None
        self.sensory.observe(self.core, self.thought, signal, modality, stage=self.learning_stage)
        self._observation_log[-1]["modality"] = modality
        self._observation_log[-1]["sensory_sha256"] = hashlib.sha256(
            signal.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()
        return self.thought

    def observe_image(
        self,
        event_id: str,
        image: torch.Tensor,
        *,
        question: str = "请观察图像。答案：",
        source: str = "sensed",
        valid_at: int | None = None,
    ) -> int:
        self.observe_sensory(
            Observation(event_id=event_id, text=question, source=source, valid_at=valid_at),
            image,
            modality="image",
        )
        return self.event_tick

    def observe_audio(
        self,
        event_id: str,
        audio: torch.Tensor,
        *,
        question: str = "请听音频。答案：",
        source: str = "sensed",
        valid_at: int | None = None,
    ) -> int:
        self.observe_sensory(
            Observation(event_id=event_id, text=question, source=source, valid_at=valid_at),
            audio,
            modality="audio",
        )
        return self.event_tick

    def visual_logits(self, signal: torch.Tensor, question_tokens: torch.Tensor, *, ticks: int = 1, collect_depths: bool = False):
        return self.sensory.forward_logits(
            self.core, signal, question_tokens, modality="image", ticks=ticks, collect_depths=collect_depths, stage=self.learning_stage
        )

    def audio_logits(self, signal: torch.Tensor, question_tokens: torch.Tensor, *, ticks: int = 1, collect_depths: bool = False):
        return self.sensory.forward_logits(
            self.core, signal, question_tokens, modality="audio", ticks=ticks, collect_depths=collect_depths, stage=self.learning_stage
        )

    @torch.no_grad()
    def think_one(self) -> dict[str, Any]:
        if self.thought is None:
            raise RuntimeError("observe() must be called before think_one()")
        before = self.thought.state.detach().clone() if self._cognitive_observer is not None else None
        self.core.cognitive_step(
            self.thought, include_recalled_memory=self.thought.recalled_keys is not None,
            learning_stage=self.learning_stage)
        self.cognitive_tick += 1
        result = {
            "event_tick": self.event_tick,
            "memory_tick": self.memory_tick,
            "cognitive_tick": self.cognitive_tick,
            "ticks_total": self.thought.ticks_done,
            "progress": None if self.thought.last_progress is None else float(self.thought.last_progress.detach().mean()),
        }
        if before is not None:
            self._record_cognitive_assessment(before)
        return result

    def _record_cognitive_assessment(self, before: torch.Tensor) -> None:
        try:
            if self.latest_observation is None or self._cognitive_observer is None or self.thought is None:
                raise RuntimeError("cognitive assessment missing observation identity")
            row = self._observation_log[-1]
            assessment = assess_state_change(
                before,
                self.thought.state,
                observation_event_id=self.latest_observation.event_id,
                observation_source=self.latest_observation.source,
                modality=row.get("modality", "text"),
                event_tick=self.event_tick,
                cognitive_tick=self.cognitive_tick,
            )
            self._cognitive_observer.append(assessment)
            self.last_cognitive_assessment = assessment
        except (OSError, ValueError, RuntimeError) as exc:
            self.cognitive_observation_error = f"{type(exc).__name__}: {exc}"
            self.last_cognitive_assessment = None
            self._cognitive_observer = None

    @torch.no_grad()
    def think(self, ticks: int = 1) -> list[dict[str, Any]]:
        if not 1 <= int(ticks) <= 128:
            raise ValueError("ticks must be 1..128")
        return [self.think_one() for _ in range(int(ticks))]

    @torch.no_grad()
    def think_adaptive(
        self,
        *,
        min_ticks: int = 1,
        max_ticks: int = 8,
        certainty: float = 0.92,
        logit_margin: float = 3.0,
        stable_steps: int = 2,
    ) -> dict[str, Any]:
        from .depth_control import DepthController
        if self.thought is None:
            raise RuntimeError("observe() must be called before think_adaptive()")
        controller = DepthController(
            min_ticks=min_ticks,
            max_ticks=max_ticks,
            certainty=certainty,
            logit_margin=logit_margin,
            stable_steps=stable_steps,
        )
        decisions = []
        actions = []
        for local_tick in range(1, max_ticks + 1):
            actions.append(self.think_one())
            verdict = controller.observe(self.logits(), local_tick)
            decisions.append(verdict)
            if verdict.stop:
                break
        return {
            "logits": self.logits(),
            "ticks_this_burst": len(actions),
            "ticks_total": self.thought.ticks_done,
            "stop_reason": decisions[-1].reason,
            "confidence_proxy": decisions[-1].probability,
            "per_tick_evidence": [item.__dict__ for item in decisions],
            "actions": actions,
            "learned_stop_policy": False,
            "correctness_guaranteed": False,
        }

    @torch.no_grad()
    def logits(self) -> torch.Tensor:
        if self.thought is None:
            raise RuntimeError("observe() must be called before logits()")
        return self.core.thought_logits(self.thought)

    def _validate_radii(self, thought: ThoughtState | None = None) -> None:
        """Validate a candidate without mutating the continuous live state."""
        from .block_lm import PROGRESS_LOG_LIMIT
        thought = self.thought if thought is None else thought
        if thought is None:
            raise RuntimeError("no live ThoughtState to validate")
        dim = int(self.core.config.dim)
        def finite(name, value, shape=None):
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise ValueError(f"runtime {name} must be a floating tensor")
            if shape is not None and tuple(value.shape) != tuple(shape):
                raise ValueError(f"runtime {name} shape does not match this F")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"runtime {name} contains nonfinite values")
        for name in ("state", "content", "query", "history_mean"):
            finite(name, getattr(thought, name), (1, dim))
        for name in ("keys", "values"):
            value = getattr(thought, name)
            finite(name, value)
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != dim:
                raise ValueError(f"runtime {name} must have shape [1,memory,dim]")
        if thought.keys.shape != thought.values.shape:
            raise ValueError("runtime local K/V shapes differ")
        for name, radius in (("state", self.core.config.state_radius),
                             ("history_mean", self.core.config.state_radius),
                             ("content", self.core.config.content_radius)):
            norm = float(getattr(thought, name).detach().float().norm(dim=-1).max())
            if norm > float(radius) * (1.0 + 1e-4):
                raise ValueError(f"runtime {name} norm exceeds its declared radius")
        for name in ("ticks_done", "progress_dropped"):
            value = getattr(thought, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"runtime {name} must be a nonnegative integer")
        if thought.last_progress is not None:
            finite("last_progress", thought.last_progress, (1,))
        if not isinstance(thought.progress_log, tuple) or len(thought.progress_log) > PROGRESS_LOG_LIMIT:
            raise ValueError("runtime progress log exceeds its bounded contract")
        for item in thought.progress_log:
            finite("progress_log", item, ())
        if len(thought.progress_log) + thought.progress_dropped > thought.ticks_done:
            raise ValueError("runtime progress history exceeds committed ticks")
        recalled = thought.recalled_keys is not None
        copy_ids = thought.recalled_token_ids
        if not isinstance(copy_ids, tuple) or any(
                type(item) is not int or not 0 <= item < self.core.config.vocab_size
                for item in copy_ids):
            raise ValueError("runtime recalled token identities are invalid")
        if recalled:
            finite("recalled_keys", thought.recalled_keys)
            if (thought.recalled_keys.ndim != 3 or thought.recalled_keys.shape[0] != 1
                    or thought.recalled_keys.shape[2] != dim):
                raise ValueError("runtime recalled bank shape does not match this F")
            finite("recalled_values", thought.recalled_values, thought.recalled_keys.shape)
            if thought.recalled_copy_keys is not None:
                finite("recalled_copy_keys", thought.recalled_copy_keys, thought.recalled_keys.shape)
            if (len(thought.recalled_evidence_ids) != thought.recalled_keys.shape[1]
                    or any(not isinstance(item, str) or not item for item in thought.recalled_evidence_ids)):
                raise ValueError("runtime recalled provenance does not match bank")
            if copy_ids and len(copy_ids) != thought.recalled_keys.shape[1]:
                raise ValueError("runtime recalled token identities do not match bank")
            if type(thought.memory_version) is not int or thought.memory_version < 0:
                raise ValueError("runtime recalled bank needs an explicit memory version")
            if not isinstance(thought.memory_representation, str) or not thought.memory_representation:
                raise ValueError("runtime recalled bank needs an explicit representation")
        elif (thought.recalled_values is not None or thought.recalled_copy_keys is not None
              or thought.recalled_evidence_ids or copy_ids or thought.memory_version is not None
              or thought.memory_representation is not None or thought.pre_recall_query is not None):
            raise ValueError("runtime has recalled metadata without a recalled bank")
        if thought.pre_recall_query is not None:
            finite("pre_recall_query", thought.pre_recall_query, (1, dim))

    def snapshot(self, *, _identity_only: bool = False) -> dict[str, Any]:
        from copy import deepcopy
        from dataclasses import asdict
        import json
        config = asdict(self.core.config)
        config_json = json.dumps({"core": config, "learning_stage": self.learning_stage.value,
                                  "sensory_trained": self.sensory_trained},
                                 ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        config_digest = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
        digest = hashlib.sha256(config_json.encode("utf-8"))
        # eval() does not make weights immutable. Always hash the actual live
        # model on explicit snapshot/restore, including nonpersistent gate
        # buffers, without re-reading a multi-gigabyte checkpoint or caching an
        # identity that could survive a parameter update.
        tensors = [("parameter:" + name, value) for name, value in self.named_parameters()]
        tensors.extend(("buffer:" + name, value) for name, value in self.named_buffers())
        for name, value in sorted(tensors, key=lambda item: item[0]):
            digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("utf-8"))
            flat = value.detach().reshape(-1)
            for offset in range(0, flat.numel(), 1_048_576):
                raw = flat[offset:offset + 1_048_576].cpu().contiguous().view(torch.uint8)
                digest.update(raw.numpy().tobytes())
        identity = {"kind": "parameters", "sha256": digest.hexdigest(),
                    "config_sha256": config_digest}
        if _identity_only:
            return identity
        if self.thought is None:
            raise RuntimeError("no live ThoughtState to snapshot")
        self._validate_radii()
        for name in ("event_tick", "memory_tick", "cognitive_tick"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"runtime {name} must be a nonnegative integer")
        if (not isinstance(self._stream_id, str) or len(self._stream_id) != 32
                or any(char not in "0123456789abcdef" for char in self._stream_id)):
            raise ValueError("runtime stream identity is invalid")
        if self.store is None:
            if self.thought.recalled_keys is not None:
                raise ValueError("runtime recalled bank requires its persistent-memory store")
        else:
            if (self.thought.recalled_keys is not None
                    and self.thought.memory_version != self.store.latest_version):
                raise ValueError("runtime recalled bank is stale relative to its memory store")
            mismatch = self.store.connection.execute(
                "SELECT 1 FROM evidence_objects WHERE partition_name=? "
                "AND tokenizer_sha256<>? LIMIT 1", (self.partition, self.tokenizer_sha256)).fetchone()
            if mismatch is not None:
                raise ValueError("runtime store tokenizer identity mismatch")
        def cpu(value: torch.Tensor | None) -> torch.Tensor | None:
            return None if value is None else value.detach().cpu().clone()
        return {
            "schema": RUNTIME_SCHEMA,
            # This marker binds the speech trace's source attention to the
            # current duplicate-token aggregation contract. Snapshots from
            # before the DirectML fix omit it and retain their measured
            # source mass and copy probability independently.
            "copy_aggregation": COPY_AGGREGATION,
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_identity": identity,
            "learning_stage": self.learning_stage.value,
            # The amplitude contract is part of the saved semantics: restoring
            # a thought under a different radius would silently change F.
            "radii": {
                "state_radius": float(self.core.config.state_radius),
                "drive_radius": float(self.core.config.drive_radius),
                "content_radius": float(self.core.config.content_radius),
                "history_decay": float(self.core.config.history_decay),
            },
            "event_tick": self.event_tick,
            "memory_tick": self.memory_tick,
            "cognitive_tick": self.cognitive_tick,
            "latest_observation": None if self.latest_observation is None else dict(self.latest_observation.__dict__),
            "seen_event_ids": sorted(self._seen_event_ids),
            "observation_log": deepcopy(self._observation_log),
            "thought": {
                "state": cpu(self.thought.state),
                "content": cpu(self.thought.content),
                "query": cpu(self.thought.query),
                "history_mean": cpu(self.thought.history_mean),
                "keys": cpu(self.thought.keys),
                "values": cpu(self.thought.values),
                "ticks_done": int(self.thought.ticks_done),
                "last_progress": cpu(self.thought.last_progress),
                # The evidence chain belongs to the thought, not to this
                # process: a restored runtime has to keep judging the same
                # continuous stream instead of starting its history over.
                "progress_log": tuple(cpu(item) for item in self.thought.progress_log),
                "progress_dropped": int(self.thought.progress_dropped),
                "timeline_ids": list(self._timeline_ids),
                # Recalled working memory is part of the state, not of the
                # process: without it a restored thought cannot continue the
                # same recall context it was thinking with.
                "recalled_keys": cpu(self.thought.recalled_keys),
                "recalled_copy_keys": cpu(self.thought.recalled_copy_keys),
                "recalled_values": cpu(self.thought.recalled_values),
                "pre_recall_query": cpu(self.thought.pre_recall_query),
                "recalled_evidence_ids": tuple(self.thought.recalled_evidence_ids),
                "recalled_token_ids": tuple(self.thought.recalled_token_ids),
                "memory_version": self.thought.memory_version,
                "memory_representation": self.thought.memory_representation,
            },
            "dialogue": {
                "stream_id": self._stream_id,
                "header_sent": bool(self._header_sent),
                "last_session": self._last_session,
                "speech_event_id": self._speech_event_id,
                "last_speech_trace": deepcopy(self.last_speech_trace),
                # The open turn is part of the live timeline: restoring without
                # it would let a response attach to a different observation.
                "last_observed": (None if self._last_observed is None else {
                    "ids": list(self._last_observed[0]),
                    "role": self._last_observed[1],
                    "content": self._last_observed[2],
                    "session_id": self._last_observed[3],
                }),
                "user_id": self.user_id,
                "started_at": self.started_at,
            },
            "memory": {
                "store_path": (None if self.store is None
                               else str(getattr(self.store, "path", ""))),
                # A path can be replaced in place; bind the snapshot to the
                # identity and committed revision of its evidence store.
                "store_uuid": (None if self.store is None
                               else str(getattr(self.store, "store_uuid", ""))),
                "latest_version": (None if self.store is None
                                   else int(self.store.latest_version)),
                "partition": self.partition,
                "tokenizer_sha256": self.tokenizer_sha256,
            },
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        torch.save(self.snapshot(), temp)
        os.replace(temp, path)
        return path

    def restore(self, path: Path, *,
                allow_memory_advance: bool = False) -> "Brain3Runtime":
        import math
        from .dialogue_memory_training import dialogue_memory_view
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        # Everything below is prepared and validated in locals. A rejected
        # snapshot must leave the live body, clocks and evidence binding intact.
        try:
            copy_aggregation = data.get("copy_aggregation")
            if copy_aggregation is not None and copy_aggregation != COPY_AGGREGATION:
                raise ValueError("runtime snapshot copy aggregation contract is unknown")
            if not isinstance(data, dict) or data["schema"] != RUNTIME_SCHEMA:
                raise ValueError("runtime snapshot schema mismatch")
            if data["learning_stage"] != self.learning_stage.value:
                raise ValueError("runtime snapshot learning stage mismatch")
            current_radii = {name: float(getattr(self.core.config, name)) for name in (
                "state_radius", "drive_radius", "content_radius", "history_decay")}
            radii = data["radii"]
            if not isinstance(radii, dict) or set(radii) != set(current_radii):
                raise ValueError("runtime snapshot radii contract is incomplete")
            for name, expected in current_radii.items():
                actual = radii[name]
                if (type(actual) not in (int, float) or not math.isfinite(actual)
                        or abs(actual - expected) > 1e-9):
                    raise ValueError(f"runtime snapshot {name} does not match this F")
            if data["model_identity"] != self.snapshot(_identity_only=True):
                raise ValueError("runtime snapshot model identity mismatch")
            if data["checkpoint_sha256"] != self.checkpoint_sha256:
                raise ValueError("runtime snapshot checkpoint identity mismatch")
            def integer(value, name):
                if type(value) is not int or value < 0:
                    raise ValueError(f"runtime snapshot {name} must be a nonnegative integer")
                return value
            event_tick = integer(data["event_tick"], "event_tick")
            memory_tick = integer(data["memory_tick"], "memory_tick")
            cognitive_tick = integer(data["cognitive_tick"], "cognitive_tick")
            payload, dialogue, memory = data["thought"], data["dialogue"], data["memory"]
            if not all(isinstance(item, dict) for item in (payload, dialogue, memory)):
                raise ValueError("runtime snapshot sections must be objects")
            if memory["tokenizer_sha256"] != self.tokenizer_sha256:
                raise ValueError("runtime snapshot tokenizer identity mismatch")
            if not isinstance(memory["partition"], str) or memory["partition"] != self.partition:
                raise ValueError("runtime snapshot memory partition mismatch")
            view = None
            if self.store is None:
                if any(memory[name] is not None for name in ("store_path", "store_uuid", "latest_version")):
                    raise ValueError("runtime snapshot requires its bound persistent-memory store")
            else:
                if memory["store_uuid"] != self.store.store_uuid:
                    raise ValueError("runtime snapshot persistent-memory UUID mismatch")
                version = integer(memory["latest_version"], "latest_version")
                if (version != self.store.latest_version
                        and not (allow_memory_advance
                                 and version + 1 == self.store.latest_version)):
                    raise ValueError("runtime snapshot persistent-memory version mismatch")
                if allow_memory_advance and version != self.store.latest_version:
                    # The old snapshot carries a recalled bank addressed under
                    # the previous committed memory.  Its values are no longer
                    # a valid working context after the one recovered Memory
                    # commit, so clear that bank and continue with the same F
                    # state and lexical timeline.
                    payload = dict(payload)
                    for name in ("recalled_keys", "recalled_copy_keys",
                                 "recalled_values", "pre_recall_query"):
                        payload[name] = None
                    payload["recalled_evidence_ids"] = ()
                    payload["recalled_token_ids"] = ()
                    payload["memory_version"] = None
                    payload["memory_representation"] = None
                    memory = dict(memory)
                    memory["latest_version"] = int(self.store.latest_version)
                if not isinstance(memory["store_path"], str) or not memory["store_path"]:
                    raise ValueError("runtime snapshot store path metadata is invalid")
                mismatch = self.store.connection.execute(
                    "SELECT 1 FROM evidence_objects WHERE partition_name=? "
                    "AND tokenizer_sha256<>? LIMIT 1", (self.partition, self.tokenizer_sha256)).fetchone()
                if mismatch is not None:
                    raise ValueError("runtime store tokenizer identity mismatch")
                view = dialogue_memory_view(self.store, self.partition)
            device = self.core.encoder.embedding.weight.device
            def tensor(name):
                value = payload[name]
                if value is None:
                    return None
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"runtime snapshot {name} must be a tensor")
                return value.to(device=device)
            dial = data.get("dialogue") or {}
            legacy_thought_only = (
                int(data.get("event_tick", -1)) == 0
                and data.get("latest_observation") is None
                and dial.get("last_observed") is None
                and not data.get("seen_event_ids"))
            if "progress_log" not in payload:
                if not legacy_thought_only:
                    raise ValueError("runtime snapshot is missing progress_log")
                progress_log = ()
            else:
                progress_log = payload["progress_log"]
            if not isinstance(progress_log, (list, tuple)) or any(not isinstance(item, torch.Tensor) for item in progress_log):
                raise ValueError("runtime snapshot progress_log must contain tensors")
            evidence_ids = payload["recalled_evidence_ids"]
            if not isinstance(evidence_ids, (list, tuple)):
                raise ValueError("runtime snapshot recalled provenance must be a sequence")
            thought = ThoughtState(
                state=tensor("state"), content=tensor("content"), query=tensor("query"),
                history_mean=tensor("history_mean"), keys=tensor("keys"), values=tensor("values"),
                ticks_done=integer(payload["ticks_done"], "ticks_done"), last_progress=tensor("last_progress"),
                progress_log=tuple(item.to(device=device) for item in progress_log),
                progress_dropped=integer(
                    payload["progress_dropped"] if "progress_dropped" in payload else 0,
                    "progress_dropped"),
                recalled_keys=tensor("recalled_keys"), recalled_copy_keys=tensor("recalled_copy_keys"),
                recalled_values=tensor("recalled_values"), pre_recall_query=tensor("pre_recall_query"),
                recalled_evidence_ids=tuple(evidence_ids), memory_version=payload["memory_version"],
                recalled_token_ids=tuple(payload["recalled_token_ids"]),
                memory_representation=payload["memory_representation"])
            self._validate_radii(thought)
            if thought.recalled_keys is not None:
                if self.store is None or thought.memory_version != memory["latest_version"]:
                    raise ValueError("runtime recalled bank belongs to a different memory version")
            vocab = int(self.core.config.vocab_size)
            def token_ids(value, name):
                if not isinstance(value, (list, tuple)) or any(
                        type(item) is not int or not 0 <= item < vocab for item in value):
                    raise ValueError(f"runtime snapshot {name} contains invalid token identities")
                return list(value)
            # Only a true thought-only legacy snapshot may omit the lexical
            # timeline; any snapshot with events must carry it.
            if "timeline_ids" not in payload:
                if not legacy_thought_only:
                    raise ValueError("runtime snapshot is missing timeline_ids")
                timeline = []
            else:
                timeline = token_ids(payload["timeline_ids"], "timeline_ids")
            if not timeline and not legacy_thought_only:
                raise ValueError("runtime snapshot has events but no lexical timeline")
            stream_id = dialogue["stream_id"]
            if (not isinstance(stream_id, str) or len(stream_id) != 32
                    or any(char not in "0123456789abcdef" for char in stream_id)):
                raise ValueError("runtime snapshot stream identity is invalid")
            if type(dialogue["header_sent"]) is not bool:
                raise ValueError("runtime snapshot header_sent must be boolean")
            last_session = dialogue["last_session"]
            if last_session is not None and not isinstance(last_session, str):
                raise ValueError("runtime snapshot session identity is invalid")
            user_id, started_at = dialogue["user_id"], dialogue["started_at"]
            if not isinstance(user_id, str) or not user_id or not isinstance(started_at, str):
                raise ValueError("runtime snapshot user/time metadata is invalid")
            observed = dialogue["last_observed"]
            last_observed = None
            if observed is not None:
                if (not isinstance(observed, dict) or observed["role"] not in (*ROLE_PREFIXES, "assistant")
                        or not isinstance(observed["content"], str)
                        or (not observed["content"] and observed["role"] != "assistant")
                        or not isinstance(observed["session_id"], str)):
                    raise ValueError("runtime snapshot open event metadata is invalid")
                last_observed = (token_ids(observed["ids"], "last_observed.ids"),
                                 observed["role"], observed["content"], observed["session_id"])
            seen = data["seen_event_ids"]
            if (not isinstance(seen, (list, tuple)) or len(set(seen)) != len(seen)
                    or any(not isinstance(item, str) or not item for item in seen)):
                raise ValueError("runtime snapshot event identities are invalid")
            log = data["observation_log"]
            if not isinstance(log, list) or len(log) != event_tick or len(seen) != event_tick:
                raise ValueError("runtime snapshot event clock/log mismatch")
            latest_payload = data["latest_observation"]
            if latest_payload is not None and (
                    not isinstance(latest_payload, dict)
                    or any(not isinstance(latest_payload[name], str) or not latest_payload[name]
                           for name in ("event_id", "source"))
                    or not isinstance(latest_payload["text"], str)):
                raise ValueError("runtime snapshot latest observation metadata is invalid")
            latest = None if latest_payload is None else Observation(**latest_payload)
            log_ids = []
            for index, entry in enumerate(log, start=1):
                if (not isinstance(entry, dict) or type(entry["known_at"]) is not int
                        or entry["known_at"] != index
                        or any(not isinstance(entry[name], str) or not entry[name]
                               for name in ("event_id", "source"))
                        or not isinstance(entry["text"], str)):
                    raise ValueError("runtime snapshot observation order is invalid")
                if "modality" in entry:
                    digest = entry["sensory_sha256"]
                    if (entry["modality"] not in ("image", "audio")
                            or not isinstance(digest, str) or len(digest) != 64
                            or any(char not in "0123456789abcdef" for char in digest)):
                        raise ValueError("runtime snapshot sensory provenance is invalid")
                logged = Observation(**{name: entry[name] for name in ("event_id", "text", "source", "valid_at")})
                log_ids.append(logged.event_id)
            if set(log_ids) != set(seen) or len(log_ids) != len(set(log_ids)):
                raise ValueError("runtime snapshot observation identity/log mismatch")
            if bool(latest) != bool(log) or (latest is not None and latest.event_id != log_ids[-1]):
                raise ValueError("runtime snapshot latest observation is inconsistent")
            if latest is not None and any(getattr(latest, name) != log[-1][name]
                                          for name in ("text", "source", "valid_at")):
                raise ValueError("runtime snapshot latest observation content is inconsistent")
            if last_observed is not None:
                if not timeline:
                    raise ValueError(
                        "runtime snapshot has an open event but no observed lexical timeline")
                ids, role, content, session = last_observed
                source = {"user": "user_assertion", "tool": "tool_result",
                          "system": "system_instruction", "assistant": "endogenous"}[role]
                if (latest is None or latest.text != content or latest.source != source
                        or session != last_session or not ids
                        or timeline[-len(ids):] != ids):
                    raise ValueError("runtime snapshot open event does not match the observed timeline")
                if role == "assistant":
                    prefix = list(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
                    body = ids[len(prefix):]
                    encoded = list(self.tokenizer.encode(content).ids)
                    if (ids[:len(prefix)] != prefix or (body != encoded and
                            self.tokenizer.decode(body).strip() != content.strip())):
                        raise ValueError("runtime snapshot assistant text differs from its observed tokens")
                else:
                    body = list(self.tokenizer.encode(f"{ROLE_PREFIXES[role]}：{content}\n").ids)
                    if not body or ids[-len(body):] != body:
                        raise ValueError("runtime snapshot event text differs from its observed tokens")
            speech_id = dialogue["speech_event_id"]
            if speech_id is not None and (
                    not isinstance(speech_id, str) or latest is None
                    or speech_id != latest.event_id or last_observed is None
                    or last_observed[1] != "assistant" or latest.source != "endogenous"):
                raise ValueError("runtime snapshot speech cursor does not match the latest assistant event")
            speech_trace = dialogue["last_speech_trace"]
            if not isinstance(speech_trace, list):
                raise ValueError("runtime snapshot speech trace is invalid")
            normalised_trace = []
            legacy_trace_fields = SPEECH_TRACE_FIELDS - {"copy_aggregation"}
            for item in speech_trace:
                if (not isinstance(item, dict)
                        or set(item) not in (
                            {"token", "stop"}, legacy_trace_fields,
                            SPEECH_TRACE_FIELDS)
                        or type(item["token"]) is not int
                        or not 0 <= item["token"] < vocab
                        or type(item["stop"]) not in (int, float)
                        or not math.isfinite(item["stop"])
                        or not 0.0 <= item["stop"] < 0.5):
                    raise ValueError("runtime snapshot speech trace is invalid")
                if set(item) == {"token", "stop"}:
                    # Existing live snapshots predate attribution. Preserve
                    # that history explicitly as unknown; never infer a source
                    # from equal token text or current memory.
                    item = {
                        **item,
                        "vocab_probability": None,
                        "copy_probability": None,
                        "mixed_probability": None,
                        "copy_gate": None,
                        "copy_sources": None,
                        "copy_aggregation": None,
                    }
                elif set(item) == legacy_trace_fields:
                    # Full attribution traces written before the explicit
                    # aggregation marker retain their measured source mass
                    # and copy probability independently.
                    item = {**item, "copy_aggregation": None}
                elif item["copy_aggregation"] not in (None, COPY_AGGREGATION):
                    raise ValueError("runtime snapshot speech trace aggregation is invalid")
                for name in ("vocab_probability", "copy_probability", "mixed_probability", "copy_gate"):
                    value = item[name]
                    if value is not None and (type(value) not in (int, float)
                                              or not math.isfinite(value)
                                              or not 0.0 <= value <= 1.0):
                        raise ValueError(f"runtime snapshot speech trace {name} is invalid")
                if all(item[name] is not None for name in (
                        "vocab_probability", "copy_probability", "mixed_probability")):
                    gate = 0.0 if item["copy_gate"] is None else float(item["copy_gate"])
                    expected = ((1.0 - gate) * float(item["vocab_probability"])
                                + gate * float(item["copy_probability"]))
                    if abs(expected - float(item["mixed_probability"])) > 1e-5:
                        raise ValueError("runtime snapshot speech trace mixture is inconsistent")
                sources = item["copy_sources"]
                if sources is not None:
                    if not isinstance(sources, list):
                        raise ValueError("runtime snapshot speech trace sources are invalid")
                    seen_indices = set()
                    source_mass = 0.0
                    for source in sources:
                        if (not isinstance(source, dict)
                                or set(source) != {"index", "evidence_id", "token", "attention"}
                                or type(source["index"]) is not int or source["index"] < 0
                                or source["index"] in seen_indices
                                or not isinstance(source["evidence_id"], str)
                                or not source["evidence_id"]
                                or type(source["token"]) is not int
                                or source["token"] != item["token"]
                                or type(source["attention"]) not in (int, float)
                                or not math.isfinite(source["attention"])
                                or not 0.0 <= source["attention"] <= 1.0):
                            raise ValueError("runtime snapshot speech trace source is invalid")
                        seen_indices.add(source["index"])
                        source_mass += float(source["attention"])
                    # Keep the two measured quantities independent for a
                    # pre-fix snapshot (which has no aggregation marker). A
                    # current snapshot must satisfy the shared aggregation
                    # contract: every source position for the emitted token
                    # contributes to its copy probability.
                    if (item["copy_aggregation"] == COPY_AGGREGATION
                            and item["copy_probability"] is not None
                            and abs(source_mass - float(item["copy_probability"])) > 1e-5):
                        raise ValueError("runtime snapshot speech trace source mass is inconsistent")
                normalised_trace.append(item)
            speech_trace = normalised_trace
            if speech_id is not None:
                prefix_size = len(self.tokenizer.encode(ASSISTANT_PREFIX).ids)
                trace_ids = [item["token"] for item in speech_trace]
                if EOS_ID in trace_ids or trace_ids != last_observed[0][prefix_size:]:
                    raise ValueError("runtime snapshot speech trace does not match committed tokens")
                if self.tokenizer.decode(trace_ids) != last_observed[2]:
                    raise ValueError("runtime snapshot speech text differs from its exact token decode")
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("runtime snapshot metadata is malformed") from exc
        # No validation, device move or database access remains after this point.
        self.thought, self.view = thought, view
        self._timeline_ids, self._stream_id = timeline, stream_id
        self._header_sent, self._last_session = dialogue["header_sent"], last_session
        self._last_observed = last_observed
        self.user_id, self.started_at = user_id, started_at
        self.event_tick, self.memory_tick, self.cognitive_tick = event_tick, memory_tick, cognitive_tick
        self.latest_observation = latest
        self._seen_event_ids, self._observation_log = set(seen), list(log)
        self._last_token_readout = {}
        self._speech_event_id, self.last_speech_trace = speech_id, deepcopy(speech_trace)
        self._cognitive_observer = None
        self.last_cognitive_assessment = None
        self.cognitive_observation_error = None
        return self


__all__ = [
    "Observation", "Brain3Runtime", "RUNTIME_SCHEMA", "SPEECH_TRACE_FIELDS",
    "TurnResult", "SpeechStep",
]
