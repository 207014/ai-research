"""Content-addressed event tokens and their append-only journal (T1 layer).

An ``EventToken`` freezes one sealed event's observational substance
(window bounds, per-dimension mean/variance summary, precision-weighted
surprise integral, episode reverse-links).  Its identity digest covers
exactly that substance, so the same observation window always yields the
same id while mutable bookkeeping (status, version) stays outside.  The
``TokenJournal`` mirrors the canonical event-store discipline: append-only
JSONL, GENESIS-anchored SHA256 chain, fsync on append, idempotent writes.

Deviation 9 registers why tokens live in their own journal instead of the
episode-bound GovernedMemoryStore records.  Pure deterministic arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

SCHEMA = "event-tokens-v1"
STATUS_CLOSED = "CLOSED"
STATUS_SUSPECT = "SUSPECT"


def canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class EventToken:
    """Frozen narrative-layer token for one sealed event."""

    def __init__(self, *, event_id: str, start_tick: int, end_tick: int,
                 summary_mean: Mapping[str, float],
                 summary_var: Mapping[str, float], surprise_integral: float,
                 status: str, version: int,
                 episode_refs: tuple[str, ...] = ()) -> None:
        self.event_id = str(event_id)
        self.start_tick = int(start_tick)
        self.end_tick = int(end_tick)
        self.summary_mean = {str(k): float(v)
                             for k, v in sorted(summary_mean.items())}
        self.summary_var = {str(k): float(v)
                            for k, v in sorted(summary_var.items())}
        self.surprise_integral = float(surprise_integral)
        self.status = str(status)
        self.version = int(version)
        self.episode_refs = tuple(str(r) for r in episode_refs)
        if self.end_tick < self.start_tick or self.version < 1:
            raise ValueError("event token fields are inconsistent")

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, "start_tick": self.start_tick,
                "end_tick": self.end_tick, "summary_mean": self.summary_mean,
                "summary_var": self.summary_var,
                "surprise_integral": self.surprise_integral,
                "status": self.status, "version": self.version,
                "episode_refs": list(self.episode_refs)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EventToken":
        return cls(event_id=str(value["event_id"]),
                   start_tick=int(value["start_tick"]),
                   end_tick=int(value["end_tick"]),
                   summary_mean=dict(value["summary_mean"]),
                   summary_var=dict(value["summary_var"]),
                   surprise_integral=float(value["surprise_integral"]),
                   status=str(value["status"]), version=int(value["version"]),
                   episode_refs=tuple(value.get("episode_refs") or ()))


class TokenJournal:
    """Append-only token log with a GENESIS-anchored hash chain."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._records: list[EventToken] = []
        self._tail = "GENESIS"
        if self.path.exists():
            self._load()

    def append(self, token: EventToken) -> str:
        with self._lock:
            for existing in self._records:
                if (existing.event_id == token.event_id
                        and existing.version == token.version):
                    if existing.to_dict() != token.to_dict():
                        raise ValueError("token version collision")
                    return self._tail  # idempotent: already durable
            content_hash = canonical_digest(token.to_dict())
            record = {"prev_hash": self._tail, "token": token.to_dict(),
                      "content_hash": content_hash}
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")) + "\n"
            with self.path.open("ab") as handle:
                handle.write(encoded.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            self._records.append(token)
            self._tail = content_hash
            return content_hash

    def latest_tokens(self, *, suspect_last: bool = True
                      ) -> tuple[EventToken, ...]:
        """Resolve the newest version per event; SUSPECT tokens demoted."""
        newest: dict[str, EventToken] = {}
        for token in self._records:
            current = newest.get(token.event_id)
            if current is None or token.version > current.version:
                newest[token.event_id] = token
        tokens = tuple(newest.values())
        if suspect_last:
            tokens = tuple(sorted(tokens, key=lambda t: (
                t.status == STATUS_SUSPECT, t.start_tick)))
        return tokens

    @property
    def records(self) -> tuple[EventToken, ...]:
        return tuple(self._records)

    @property
    def max_ordinal(self) -> int:
        """Highest event ordinal durable in this journal (0 when empty)."""
        best = 0
        for token in self._records:
            parts = token.event_id.split(":")
            if len(parts) >= 2:
                try:
                    best = max(best, int(parts[1]))
                except ValueError:
                    continue
        return best

    def _load(self) -> None:
        previous = "GENESIS"
        for line_no, line in enumerate(
                self.path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
                if record.get("prev_hash") != previous:
                    raise ValueError("token hash chain mismatch")
                token = EventToken.from_dict(record["token"])
                if record.get("content_hash") != canonical_digest(
                        token.to_dict()):
                    raise ValueError("token content hash mismatch")
                self._records.append(token)
                previous = record["content_hash"]
            except Exception as exc:
                raise RuntimeError(
                    f"token journal corruption at line {line_no}: {exc}"
                ) from exc
        self._tail = previous
