"""Subject-owned language growth from the same multimodal event stream.

This is a compact internal representation, not a language model adapter.  It
does not load a model, tokenize through an external vocabulary, or maintain a
second memory store.  Symbols are formed from observed text and are bound to
the event's modality/context.  The state is serializable into the subject
checkpoint and can therefore grow through the normal lifecycle.
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s]", re.UNICODE)


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(text.strip()))


@dataclass(frozen=True)
class LanguageObservation:
    """Detached evidence accepted by the internal language core."""

    event_id: str
    modality: str
    text: str
    context_refs: tuple[str, ...] = ()


class InternalLanguageCore:
    """Deterministic symbol growth and expression owned by the subject."""

    SCHEMA = "internal-language-core.v1"

    def __init__(self, *, max_symbols: int = 100_000, max_transitions: int = 300_000) -> None:
        if type(max_symbols) is not int or max_symbols < 1:
            raise ValueError("max_symbols must be a positive integer")
        if type(max_transitions) is not int or max_transitions < 1:
            raise ValueError("max_transitions must be a positive integer")
        self.max_symbols = max_symbols
        self.max_transitions = max_transitions
        self.revision = 0
        self.event_count = 0
        self._symbols: Counter[str] = Counter()
        self._transitions: Counter[tuple[str, str]] = Counter()
        self._grounding: dict[str, Counter[str]] = defaultdict(Counter)
        self._last_tokens: tuple[str, ...] = ()
        self._last_event_id: str | None = None

    @property
    def symbol_count(self) -> int:
        return len(self._symbols)

    @property
    def transition_count(self) -> int:
        return len(self._transitions)

    def observe(self, event: Any, *, context_refs: tuple[str, ...] = ()) -> LanguageObservation | None:
        """Consume one real text event and bind it to optional context refs."""
        raw = event.to_dict() if callable(getattr(event, "to_dict", None)) else event
        if not isinstance(raw, Mapping):
            raise TypeError("language event must be a mapping or canonical event")
        payload = raw.get("payload", raw)
        if not isinstance(payload, Mapping):
            return None
        text = payload.get("text", payload.get("content"))
        if not isinstance(text, str) or not text.strip():
            # TextObservationAdapter carries a character field for streaming
            # observations; accepting it preserves true event provenance.
            character = payload.get("character")
            text = character if isinstance(character, str) else None
        if not text:
            return None
        units = _tokens(text)
        if not units:
            return None
        event_id = str(raw.get("event_id", f"text-{self.event_count + 1}"))
        modality = str(raw.get("modality", "TEXT"))
        refs = tuple(str(item) for item in context_refs if str(item))
        if event_id == self._last_event_id:
            return LanguageObservation(event_id, modality, text, refs)
        # Keep one bounded state.  Eviction is explicit and deterministic; it
        # never fabricates a symbol or silently creates a separate memory.
        for unit in units:
            if unit not in self._symbols and len(self._symbols) >= self.max_symbols:
                continue
            self._symbols[unit] += 1
            for ref in refs:
                self._grounding[unit][ref] += 1
        for left, right in zip(units, units[1:]):
            if len(self._transitions) >= self.max_transitions and (left, right) not in self._transitions:
                continue
            self._transitions[(left, right)] += 1
        self._last_tokens = units[-32:]
        self._last_event_id = event_id
        self.event_count += 1
        self.revision += 1
        return LanguageObservation(event_id, modality, text, refs)

    def express(self, cue: str | None = None, *, limit: int = 24) -> str | None:
        """Generate a learned continuation from internal transitions only."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        start = (_tokens(cue or "") or self._last_tokens)
        if not start:
            return None
        current = start[-1]
        output = list(start)
        for _ in range(limit - len(output)):
            candidates = [(right, count) for (left, right), count in self._transitions.items() if left == current]
            if not candidates:
                break
            current = max(candidates, key=lambda item: (item[1], item[0]))[0]
            output.append(current)
        return "".join(output) if any("\u4e00" <= char <= "\u9fff" for char in "".join(output)) else " ".join(output)

    def grounding_for(self, symbol: str) -> dict[str, int]:
        return dict(self._grounding.get(str(symbol), {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "max_symbols": self.max_symbols,
            "max_transitions": self.max_transitions,
            "revision": self.revision,
            "event_count": self.event_count,
            "symbols": dict(sorted(self._symbols.items())),
            "transitions": {f"{left}\u0000{right}": count for (left, right), count in sorted(self._transitions.items())},
            "grounding": {unit: dict(sorted(refs.items())) for unit, refs in sorted(self._grounding.items())},
            "last_tokens": list(self._last_tokens),
            "last_event_id": self._last_event_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "InternalLanguageCore":
        if not isinstance(value, Mapping) or value.get("schema") != cls.SCHEMA:
            raise ValueError("internal language state schema mismatch")
        core = cls(max_symbols=int(value["max_symbols"]), max_transitions=int(value["max_transitions"]))
        core.revision = int(value.get("revision", 0)); core.event_count = int(value.get("event_count", 0))
        symbols = value.get("symbols", {}); transitions = value.get("transitions", {}); grounding = value.get("grounding", {})
        if not isinstance(symbols, Mapping) or not isinstance(transitions, Mapping) or not isinstance(grounding, Mapping):
            raise ValueError("internal language state collections are invalid")
        for unit, count in symbols.items():
            if isinstance(unit, str) and type(count) is int and count > 0:
                core._symbols[unit] = count
        for key, count in transitions.items():
            if isinstance(key, str) and "\u0000" in key and type(count) is int and count > 0:
                left, right = key.split("\u0000", 1); core._transitions[(left, right)] = count
        for unit, refs in grounding.items():
            if isinstance(unit, str) and isinstance(refs, Mapping):
                for ref, count in refs.items():
                    if isinstance(ref, str) and type(count) is int and count > 0: core._grounding[unit][ref] = count
        core._last_tokens = tuple(str(item) for item in value.get("last_tokens", ()))[-32:]
        core._last_event_id = value.get("last_event_id") if isinstance(value.get("last_event_id"), str) else None
        return core


__all__ = ["LanguageObservation", "InternalLanguageCore"]
