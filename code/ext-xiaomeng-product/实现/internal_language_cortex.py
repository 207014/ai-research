"""主体拥有的语言皮层适配器。

本模块只维护连续文本的可恢复候选状态，并把表达能力限制为显式注入的
callable/模型。它不是对话大脑：感知不会检索或生成，缺少表达实现时严格
abstain。所有持久化数据均为 JSON-safe 的普通值。
"""
from __future__ import annotations

import copy
import inspect
import json
from typing import Any, Callable, Mapping, Optional


_ABSTAIN = {"source": "abstain", "content": None}
_ALLOWED_EVENT_SOURCES = frozenset({"book", "user", "self"})
_ALLOWED_EVENT_ROLES = frozenset({"perception", "expression_feedback", "correction"})
_GENESIS_HASH = "0" * 64


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(_plain(value), ensure_ascii=False,
                                     sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TypeError("language cortex state must be JSON-safe") from exc


def _text_from_content(content: Any) -> Optional[str]:
    """只接受连续文本内容；不解释其语义，也不做关键词路由。"""
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, Mapping):
        text = content.get("text")
        return text if isinstance(text, str) and text else None
    return None


def _has_output_integrity(
        text: Any,
        special_tokens: Any = ("<PAD>", "<UNK>", "<BOS>", "<EOS>")) -> bool:
    """Validate generated text structurally, without interpreting its meaning."""
    if not isinstance(text, str) or not text.strip():
        return False
    tokens = tuple(token for token in special_tokens
                   if isinstance(token, str) and token)
    if any(token in text for token in tokens):
        return False
    if any(not char.isprintable() for char in text):
        return False

    visible = [char for char in text if not char.isspace()]
    if not visible:
        return False
    counts: dict[str, int] = {}
    for char in visible:
        counts[char] = counts.get(char, 0) + 1
    if len(visible) >= 2 and len(counts) == 1:
        return False
    if len(visible) >= 3:
        dominant_ratio = max(counts.values()) / len(visible)
        repeated_ratio = 1.0 - len(counts) / len(visible)
        all_non_alphanumeric = all(not char.isalnum() for char in visible)
        if dominant_ratio >= 0.8:
            return False
        if len(counts) <= 2 and (repeated_ratio >= 0.6
                                 or all_non_alphanumeric):
            return False
    compact = "".join(visible)
    if len(compact) >= 12:
        for width in range(2, min(7, len(compact) // 2 + 1)):
            grams = [compact[index:index + width]
                     for index in range(len(compact) - width + 1)]
            gram_counts: dict[str, int] = {}
            for gram in grams:
                gram_counts[gram] = gram_counts.get(gram, 0) + 1
            max_repeats = max(gram_counts.values())
            unique_ratio = len(gram_counts) / len(grams)
            repeated_coverage = max_repeats * width / len(compact)
            if max_repeats >= 4 and repeated_coverage >= 0.45:
                return False
            if len(grams) >= 12 and unique_ratio < 0.35:
                return False
    return True


def _valid_budget(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1 or None")
    return value


def _model_block_size(model: Any) -> Optional[int]:
    """Read an explicitly exposed model context size without importing a model."""
    for owner in (model, getattr(model, "config", None), getattr(model, "cfg", None)):
        if isinstance(owner, Mapping):
            value = owner.get("block_size")
        else:
            value = getattr(owner, "block_size", None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return value
    return None


def _event_digest(previous: str, event: Mapping[str, Any]) -> str:
    import hashlib
    payload = json.dumps(_plain(event), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((previous + payload).encode("utf-8")).hexdigest()


def render_timeline_context(value: Any, char_budget: Optional[int] = None) -> str:
    """Render ordered event text with one ``<EOS>`` between non-empty events.

    This is deliberately non-semantic: it reads only the timeline's text fields,
    never interprets sources, and never concatenates the unordered ``streams`` map.
    """
    char_budget = _valid_budget(char_budget, "char_budget")
    timeline = value.get("timeline", []) if isinstance(value, Mapping) else value
    if not isinstance(timeline, (list, tuple)):
        return ""
    texts = [item.get("text") for item in timeline
             if isinstance(item, Mapping) and isinstance(item.get("text"), str)
             and item.get("text")]
    if not texts:
        return ""
    if char_budget is None:
        return "<EOS>".join(texts)
    selected: list[str] = []
    used = 0
    for text in reversed(texts):
        extra = len(text) if not selected else len(text) + len("<EOS>")
        if used + extra <= char_budget:
            selected.append(text)
            used += extra
            continue
        if not selected:
            selected.append(text[-char_budget:])
        break
    return "<EOS>".join(reversed(selected))


class InternalLanguageCortex:
    """Subject-owned language organ adapter.

    ``model`` and ``expression`` are optional, explicit injections. The adapter
    never discovers or constructs either dependency during import or init.
    """

    def __init__(self, model: Any = None,
                 expression: Optional[Callable[..., Any]] = None,
                 timeline_char_budget: Optional[int] = None,
                 stream_char_budget: Optional[int] = None,
                 block_size: Optional[int] = None,
                 char_budget: Optional[int] = None) -> None:
        self._model = model
        self._expression = expression
        model_budget = block_size if block_size is not None else _model_block_size(model)
        if timeline_char_budget is None and char_budget is not None:
            timeline_char_budget = char_budget
        self._timeline_char_budget = _valid_budget(
            timeline_char_budget if timeline_char_budget is not None else model_budget,
            "timeline_char_budget")
        self._stream_char_budget = _valid_budget(
            stream_char_budget if stream_char_budget is not None else model_budget,
            "stream_char_budget")
        self._state: dict[str, Any] = self._initial_state()
        self._last_output_trace: dict[str, Any] = {
            "raw_model_output": None, "structural_integrity": False,
            "output_source": "abstain", "output_status": "ABSTAINED",
            "reason": "no expression attempted", "copied_context_ratio": None,
        }

    @property
    def last_output_trace(self) -> dict[str, Any]:
        """Return latest raw output diagnostics without granting output authority."""
        return _json_copy(self._last_output_trace)

    def _initial_state(self) -> dict[str, Any]:
        return {
            "schema": "internal_language_cortex.v1",
            "event_count": 0,
            "text_updates": 0,
            "candidate_text": None,
            "candidates": [],
            "streams": {},
            "timeline": [],
            "timeline_char_budget": self._timeline_char_budget,
            "stream_char_budget": self._stream_char_budget,
            "total_chars": 0,
            "rolling_hash": _GENESIS_HASH,
            "timeline_anchor_hash": _GENESIS_HASH,
            "first_sequence": None,
            "last_sequence": None,
            "timeline_context": "",
            "text": "",
            "last_event": None,
            "expression_records": [],
        }

    def perceive(self, event: Any, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Record one event in global order and in its continuous stream."""
        self._adopt_context_state(state)
        raw = dict(event) if isinstance(event, Mapping) else {
            name: getattr(event, name, None)
            for name in ("source", "role", "revision", "event_id", "stream_id",
                         "sequence", "content", "text")
        }
        source = raw.get("source")
        role = raw.get("role", "perception")
        if source not in _ALLOWED_EVENT_SOURCES:
            raise ValueError("invalid event source")
        if role not in _ALLOWED_EVENT_ROLES:
            raise ValueError("invalid event role")
        if source == "self" and role != "expression_feedback":
            raise ValueError("self events must be expression_feedback")
        if role == "correction" and source != "user":
            raise ValueError("correction events must come from user")
        revision = raw.get("revision", 0)
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
            raise ValueError("invalid event revision")
        stream_id = raw.get("stream_id")
        if stream_id is not None and (not isinstance(stream_id, str) or not stream_id):
            raise ValueError("invalid event stream_id")
        sequence = raw.get("sequence")
        if sequence is not None and (not isinstance(sequence, int)
                                     or isinstance(sequence, bool) or sequence < 0):
            raise ValueError("invalid event sequence")
        text = _text_from_content(raw.get("content", raw.get("text")))

        new_state = copy.deepcopy(self._state)
        global_sequence = int(new_state["event_count"]) + 1
        active_text = (text[-self._timeline_char_budget:]
                       if text is not None and self._timeline_char_budget is not None
                       and len(text) > self._timeline_char_budget else text)
        timeline_event = {
            "source": source, "role": role, "stream_id": stream_id,
            "sequence": sequence, "text": active_text, "revision": revision,
            "event_id": raw.get("event_id"),
        }
        new_state["event_count"] = global_sequence
        if new_state["first_sequence"] is None:
            new_state["first_sequence"] = global_sequence
        new_state["last_sequence"] = global_sequence
        new_state["timeline"].append(timeline_event)
        new_state["rolling_hash"] = _event_digest(new_state["rolling_hash"], timeline_event)
        if stream_id is not None:
            streams = new_state.setdefault("streams", {})
            stream = streams.setdefault(stream_id, {"last_sequence": 0, "text": ""})
            if sequence is not None:
                expected = int(stream.get("last_sequence", 0)) + 1
                if sequence != expected:
                    raise ValueError("language stream sequence must be contiguous")
                stream["last_sequence"] = sequence
            if text is not None:
                stream["text"] = str(stream.get("text", "")) + text
                if self._stream_char_budget is not None:
                    stream["text"] = stream["text"][-self._stream_char_budget:]
        if text is not None:
            new_state["text_updates"] += 1
            new_state["total_chars"] += len(text)
            new_state["candidate_text"] = text
            new_state["candidates"].append(text)

        # Keep an active, bounded suffix; removed events are represented by the
        # anchor hash, not by an unbounded deque or hidden full-text history.
        timeline = new_state["timeline"]
        if self._timeline_char_budget is not None:
            while (timeline and len(render_timeline_context(timeline))
                   > self._timeline_char_budget):
                removed = timeline.pop(0)
                new_state["timeline_anchor_hash"] = _event_digest(
                    new_state["timeline_anchor_hash"], removed)
        new_state["candidates"] = [item["text"] for item in timeline
                                    if isinstance(item.get("text"), str)]
        new_state["timeline_context"] = render_timeline_context(
            timeline, self._timeline_char_budget)
        new_state["text"] = new_state["timeline_context"]
        new_state["last_event"] = {
            "source": source, "role": role, "revision": revision,
            "event_id": raw.get("event_id"), "stream_id": stream_id,
            "sequence": sequence, "has_text": text is not None,
        }
        self._state = _json_copy(new_state)
        return self.get_state()

    def express(self, intent: Any, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Produce only an explicitly authorized internal expression, else abstain."""
        self._adopt_context_state(state)
        source = "internal_expression"
        expression_state = self.get_state()
        result: Any = None
        if self._expression is not None:
            result = self._call_expression(intent, expression_state)
        elif self._model is not None:
            method = getattr(self._model, "express", None)
            if callable(method):
                result = method(intent, expression_state)
        raw_model_output = (result.get("content", result.get("text"))
                            if isinstance(result, Mapping) else result)
        if raw_model_output is None and self._model is not None:
            # Some model adapters return None after their own structural gate;
            # retain their explicit raw trace without making it authoritative.
            raw_model_output = getattr(self._model, "last_raw_output", None)
        self._last_output_trace = {
            "raw_model_output": raw_model_output,
            "structural_integrity": False, "output_source": "abstain",
            "output_status": "ABSTAINED", "reason": "empty or unavailable expression",
            "copied_context_ratio": None,
        }
        if result is None or result == "":
            return dict(_ABSTAIN)
        if isinstance(result, Mapping):
            record_source = result.get("source", source)
            if record_source not in {source, "abstain"}:
                self._last_output_trace.update({"reason": "expression output source is not permitted"})
                raise ValueError("expression output source is not permitted")
            if record_source == "abstain" or result.get("content") in (None, ""):
                self._last_output_trace.update({"reason": "expression abstained"})
                return dict(_ABSTAIN)
            content = result["content"]
        else:
            content = result
            record_source = source
        structural_integrity = not isinstance(content, str) or _has_output_integrity(content)
        if not structural_integrity:
            self._last_output_trace.update({"reason": "output failed structural integrity gate"})
            return dict(_ABSTAIN)
        try:
            content = _json_copy(content)
        except TypeError:
            self._last_output_trace.update({"reason": "output is not JSON-safe"})
            return dict(_ABSTAIN)
        intent_content = (intent.get("content") if isinstance(intent, Mapping)
                          else getattr(intent, "content", None))
        content_source = "intent.content" if intent_content not in (None, "") else "stream_context"
        intent_record = (intent.to_dict() if callable(getattr(intent, "to_dict", None))
                         else intent)
        context = expression_state.get("timeline_context", "")
        visible = [char for char in content if isinstance(content, str) and not char.isspace()] \
            if isinstance(content, str) else []
        copied_ratio = (sum(char in context for char in visible) / len(visible)
                        if visible and isinstance(context, str) else None)
        self._last_output_trace = {
            "raw_model_output": content, "structural_integrity": True,
            "output_source": record_source, "output_status": "EXPRESSED",
            "reason": "", "copied_context_ratio": copied_ratio,
        }
        record = {
            "source": record_source,
            "revision": self._next_revision(),
            "intent": _json_copy(intent_record),
            "content": content,
            "content_source": content_source,
            "timeline_context": expression_state["timeline_context"],
            "stream_context": _json_copy(expression_state.get("streams", {})),
        }
        self._state["expression_records"].append(record)
        self._publish_context_state(state)
        return {"source": source, "content": content,
                "revision": record["revision"]}

    def render_context(self, char_budget: Optional[int] = None) -> str:
        """Return the ordered, non-semantic alternating context for expression."""
        return render_timeline_context(self._state, char_budget)

    def render_timeline_context(self, char_budget: Optional[int] = None) -> str:
        return self.render_context(char_budget)

    def _publish_context_state(self, state: Optional[Mapping[str, Any]]) -> None:
        """Publish expression records into a mutable transaction working state."""
        if not isinstance(state, dict):
            return
        snapshot = self.get_state()
        organs = state.get("organs")
        if isinstance(organs, dict) and isinstance(organs.get("language_cortex"), dict):
            organ = organs["language_cortex"]
            if isinstance(organ.get("cortex"), dict):
                organ["cortex"] = snapshot
            else:
                organs["language_cortex"] = snapshot
        elif isinstance(state.get("cortex"), dict):
            state["cortex"] = snapshot
        elif state.get("schema") == "internal_language_cortex.v1":
            state.clear()
            state.update(snapshot)

    def _call_expression(self, intent: Any, state: Mapping[str, Any]) -> Any:
        try:
            signature = inspect.signature(self._expression)
        except (TypeError, ValueError):
            return self._expression(intent, state)
        try:
            signature.bind(intent, state)
        except TypeError:
            signature.bind(intent)
            return self._expression(intent)
        return self._expression(intent, state)

    def _adopt_context_state(self, state: Optional[Mapping[str, Any]]) -> None:
        if state is None:
            return
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        organ_state = state.get("organs", {}).get("language_cortex") if isinstance(state.get("organs"), Mapping) else None
        if isinstance(organ_state, Mapping):
            self.set_state(organ_state)
        elif state.get("schema") == "internal_language_cortex.v1":
            self.set_state(state)

    def _next_revision(self) -> int:
        last = self._state.get("last_event") or {}
        event_revision = last.get("revision", 0)
        records = self._state.get("expression_records", [])
        record_revision = records[-1].get("revision", 0) if records else 0
        return max(event_revision, record_revision) + 1

    def snapshot(self) -> dict[str, Any]:
        return self.get_state()

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        return self.set_state(snapshot)

    def get_state(self) -> dict[str, Any]:
        return _json_copy(self._state)

    def set_state(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        candidate = _json_copy(state)
        required = {"schema", "event_count", "text_updates", "candidate_text",
                    "candidates", "streams", "timeline", "timeline_char_budget",
                    "stream_char_budget", "total_chars", "rolling_hash",
                    "timeline_anchor_hash", "first_sequence", "last_sequence",
                    "timeline_context", "text", "last_event", "expression_records"}
        if not required.issubset(candidate):
            raise ValueError("incomplete language cortex state")
        if candidate["schema"] != "internal_language_cortex.v1":
            raise ValueError("unsupported language cortex state schema")
        if candidate["timeline_char_budget"] != self._timeline_char_budget \
                or candidate["stream_char_budget"] != self._stream_char_budget:
            raise ValueError("language cortex budget mismatch")
        for key in ("event_count", "text_updates", "total_chars"):
            if (not isinstance(candidate[key], int) or isinstance(candidate[key], bool)
                    or candidate[key] < 0):
                raise ValueError("invalid language cortex counters")
        if not isinstance(candidate["timeline"], list):
            raise ValueError("invalid language cortex timeline")
        if candidate["event_count"] < len(candidate["timeline"]):
            raise ValueError("timeline exceeds event count")
        if candidate["event_count"] == 0:
            if candidate["first_sequence"] is not None or candidate["last_sequence"] is not None:
                raise ValueError("invalid empty timeline sequence")
        elif (candidate["first_sequence"] != 1
              or candidate["last_sequence"] != candidate["event_count"]):
            raise ValueError("invalid timeline sequence range")
        for key in ("rolling_hash", "timeline_anchor_hash"):
            if not isinstance(candidate[key], str) or len(candidate[key]) != 64 \
                    or any(char not in "0123456789abcdef" for char in candidate[key]):
                raise ValueError("invalid language cortex hash")
        if not isinstance(candidate["streams"], Mapping):
            raise ValueError("invalid language cortex streams")
        active_chars = 0
        previous = candidate["timeline_anchor_hash"]
        for item in candidate["timeline"]:
            if not isinstance(item, Mapping):
                raise ValueError("invalid timeline event")
            keys = {"source", "role", "stream_id", "sequence", "text", "revision", "event_id"}
            if set(item) != keys:
                raise ValueError("invalid timeline event fields")
            if item["source"] not in _ALLOWED_EVENT_SOURCES \
                    or item["role"] not in _ALLOWED_EVENT_ROLES:
                raise ValueError("invalid timeline provenance")
            if item["source"] == "self" and item["role"] != "expression_feedback":
                raise ValueError("invalid self timeline role")
            if item["role"] == "correction" and item["source"] != "user":
                raise ValueError("invalid correction timeline source")
            if item["stream_id"] is not None and (not isinstance(item["stream_id"], str)
                                                     or not item["stream_id"]):
                raise ValueError("invalid timeline stream_id")
            if item["sequence"] is not None and (not isinstance(item["sequence"], int)
                                                   or isinstance(item["sequence"], bool)
                                                   or item["sequence"] < 0):
                raise ValueError("invalid timeline sequence")
            if not isinstance(item["revision"], int) or isinstance(item["revision"], bool) \
                    or item["revision"] < 0:
                raise ValueError("invalid timeline revision")
            if item["text"] is not None and not isinstance(item["text"], str):
                raise ValueError("invalid timeline text")
            if isinstance(item["text"], str):
                active_chars += len(item["text"])
            previous = _event_digest(previous, item)
        if candidate["rolling_hash"] != previous:
            raise ValueError("language cortex rolling hash mismatch")
        if candidate["timeline_char_budget"] is not None and active_chars > candidate["timeline_char_budget"]:
            raise ValueError("language cortex timeline budget exceeded")
        if candidate["total_chars"] < active_chars:
            raise ValueError("invalid language cortex total_chars")
        expected_context = render_timeline_context(candidate["timeline"], candidate["timeline_char_budget"])
        if candidate["timeline_context"] != expected_context or candidate["text"] != expected_context:
            raise ValueError("language cortex rendered context mismatch")
        for stream_id, stream in candidate["streams"].items():
            if not isinstance(stream_id, str) or not isinstance(stream, Mapping):
                raise ValueError("invalid language cortex stream")
            if (not isinstance(stream.get("last_sequence"), int)
                    or isinstance(stream.get("last_sequence"), bool)
                    or stream["last_sequence"] < 0
                    or not isinstance(stream.get("text", ""), str)):
                raise ValueError("invalid language cortex stream state")
            if self._stream_char_budget is not None and len(stream["text"]) > self._stream_char_budget:
                raise ValueError("language cortex stream budget exceeded")
        self._state = candidate
        return self.get_state()

    def train_candidate(self, texts: Any) -> dict[str, Any]:
        """Thin, opt-in wrapper around an injected model's real training API."""
        if self._model is None:
            raise RuntimeError("no internal model injected")
        trainer = getattr(self._model, "train_on_corpus", None)
        if not callable(trainer):
            raise TypeError("injected model has no train_on_corpus")
        return trainer(texts)


InternalLanguageCortexAdapter = InternalLanguageCortex

__all__ = ["InternalLanguageCortex", "InternalLanguageCortexAdapter",
           "render_timeline_context"]
