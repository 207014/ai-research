"""Event segment state machine: OPEN -> CANDIDATE_CLOSE -> CLOSED (T1 layer).

A confirmed changepoint hands the firing frame to the NEW event and moves
the old one to CANDIDATE_CLOSE; after ``n_lookback`` frames the old event
is sealed CLOSED and its token is appended to the journal.  ``t_seal``
bounds the OPEN lifetime, ``j_min`` merges jitter boundaries into one,
and false positives are never deleted: revising bumps the token version
to SUSPECT while the journal keeps every older version retrievable.
Pure deterministic arithmetic over fed frames -- no wall clock, no random
source; the whole segmenter state roundtrips bit-exact.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple

from xiaomeng.neural.event_slicer import EventSlicer
from xiaomeng.neural.event_tokens import (
    STATUS_CLOSED,
    STATUS_SUSPECT,
    EventToken,
    TokenJournal,
    canonical_digest,
)

SCHEMA = "event-segments-v1"
# Frozen by the step-4 real-desktop pilot (data/m3-slicer-pilot/
# pilot-report.json), locked together with the slicer vector.
DEFAULT_N_LOOKBACK = 2
DEFAULT_T_SEAL = 60
DEFAULT_J_MIN = 3


class _Window:
    """Accumulating per-dimension Welford statistics for one event."""

    def __init__(self, start_tick: int) -> None:
        self.start_tick = start_tick
        self.stats: dict[str, list[float]] = {}  # dim -> [n, mean, M2]
        self.surprise = 0.0
        self.episode_refs: list[str] = []

    def add(self, values: Mapping[str, float], surprise: float) -> None:
        self.surprise += surprise
        for dim, value in sorted(values.items()):
            n, mean, m2 = self.stats.get(dim, (0, 0.0, 0.0))
            n += 1
            delta = value - mean
            mean += delta / n
            self.stats[dim] = [n, mean, m2 + delta * (value - mean)]

    def summary(self) -> tuple[dict[str, float], dict[str, float]]:
        means, variances = {}, {}
        for dim, (n, mean, m2) in self.stats.items():
            means[dim] = mean
            variances[dim] = (m2 / (n - 1) if n >= 2 else 0.0)
        return means, variances

    def to_dict(self) -> dict[str, Any]:
        return {"start_tick": self.start_tick,
                "stats": {d: list(s) for d, s in self.stats.items()},
                "surprise": self.surprise,
                "episode_refs": list(self.episode_refs)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "_Window":
        window = cls(int(value["start_tick"]))
        window.stats = {str(d): [float(x) for x in s]
                        for d, s in value["stats"].items()}
        window.surprise = float(value["surprise"])
        window.episode_refs = [str(r) for r in value.get("episode_refs") or ()]
        return window


class SegmenterFrameResult(NamedTuple):
    tick: int
    signal: float | None
    cp_posterior: float | None
    changepoint: bool
    merged: bool
    sealed_tokens: tuple[EventToken, ...]
    skipped: str | None
    status: str


class EventSegmenter:
    """Sealing state machine over the BOCPD slicer core."""

    def __init__(self, slicer: EventSlicer, *,
                 n_lookback: int = DEFAULT_N_LOOKBACK,
                 t_seal: int = DEFAULT_T_SEAL,
                 j_min: int = DEFAULT_J_MIN,
                 journal: TokenJournal | None = None) -> None:
        if int(n_lookback) < 1 or int(t_seal) < 2 or int(j_min) < 1:
            raise ValueError("n_lookback/j_min >= 1 and t_seal >= 2 required")
        self._slicer = slicer
        self._n_lookback = int(n_lookback)
        self._t_seal = int(t_seal)
        self._j_min = int(j_min)
        self._journal = journal
        self._open: _Window | None = None
        self._pending: list[tuple[int, _Window]] = []  # (cp_tick, window)
        self._ordinal = 0
        self._last_cp_tick: int | None = None
        self._disabled = False

    @property
    def status(self) -> str:
        return "DISABLED" if self._disabled else self._slicer.status

    def attach_episode(self, episode_id: str, tick: int) -> None:
        """Reverse-link an episode into the event covering its tick."""
        if self._open is not None and self._open.start_tick <= tick:
            self._open.episode_refs.append(str(episode_id))
            return
        for _, window in reversed(self._pending):
            if window.start_tick <= tick:
                window.episode_refs.append(str(episode_id))
                return

    def observe(self, tick: int,
                values: Mapping[str, float]) -> SegmenterFrameResult:
        tick = int(tick)
        if self._disabled or self._slicer.status == "DISABLED":
            self._disabled, self._open, self._pending = True, None, []
            return SegmenterFrameResult(tick, None, None, False, False, (),
                                        "disabled", "DISABLED")
        result = self._slicer.observe(tick, values)
        frame = {str(k): float(v) for k, v in values.items()}
        if not all(math.isfinite(v) for v in frame.values()):
            frame = {}  # a corrupted frame never enters the summaries
        merged = False
        sealed: list[EventToken] = []
        jitter = (result.changepoint and self._last_cp_tick is not None
                  and tick - self._last_cp_tick < self._j_min)
        if result.changepoint and not jitter:
            if self._open is not None:
                self._pending.append((tick, self._open))
            self._open = _Window(tick)
            self._last_cp_tick = tick
        elif jitter:
            merged = True  # one boundary: the open window absorbs the frame
        if frame and self._open is None:
            self._open = _Window(tick)
        if frame and self._open is not None:
            self._open.add(frame, result.signal or 0.0)
        for cp_tick, window in list(self._pending):
            if tick - cp_tick >= self._n_lookback:
                self._pending.remove((cp_tick, window))
                sealed.append(self._seal(window, cp_tick - 1))
        if self._open is not None and \
                tick - self._open.start_tick + 1 >= self._t_seal:
            sealed.append(self._seal(self._open, tick))
            self._open = None
        return SegmenterFrameResult(
            tick, result.signal, result.cp_posterior, result.changepoint,
            merged, tuple(sealed), result.skipped, self.status)

    def _seal(self, window: _Window, end_tick: int) -> EventToken:
        means, variances = window.summary()
        self._ordinal += 1
        payload = {"start_tick": window.start_tick, "end_tick": end_tick,
                   "summary_mean": means, "summary_var": variances,
                   "surprise_integral": window.surprise,
                   "episode_refs": list(window.episode_refs)}
        token = EventToken(
            event_id=(f"event:{self._ordinal}:"
                      f"{canonical_digest(payload)[:16]}"),
            start_tick=window.start_tick, end_tick=end_tick,
            summary_mean=means, summary_var=variances,
            surprise_integral=window.surprise, status=STATUS_CLOSED,
            version=1, episode_refs=tuple(window.episode_refs))
        if self._journal is not None:
            self._journal.append(token)
        return token

    def revise(self, event_id: str, *, suspect: bool) -> EventToken:
        """Bump a token's version; history stays retrievable (never delete)."""
        if self._journal is None:
            raise ValueError("revision requires a token journal")
        latest = next((t for t in self._journal.latest_tokens()
                       if t.event_id == event_id), None)
        if latest is None:
            raise ValueError(f"unknown event token: {event_id}")
        revised = EventToken(
            event_id=latest.event_id, start_tick=latest.start_tick,
            end_tick=latest.end_tick, summary_mean=latest.summary_mean,
            summary_var=latest.summary_var,
            surprise_integral=latest.surprise_integral,
            status=(STATUS_SUSPECT if suspect else STATUS_CLOSED),
            version=latest.version + 1, episode_refs=latest.episode_refs)
        self._journal.append(revised)
        return revised

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "slicer": self._slicer.to_dict(),
                "n_lookback": self._n_lookback, "t_seal": self._t_seal,
                "j_min": self._j_min, "ordinal": self._ordinal,
                "open": (self._open.to_dict()
                         if self._open is not None else None),
                "pending": [[cp, w.to_dict()] for cp, w in self._pending],
                "last_cp_tick": self._last_cp_tick,
                "disabled": self._disabled}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], precision: Any, *,
                  journal: TokenJournal | None = None) -> "EventSegmenter":
        if value.get("schema") != SCHEMA:
            raise ValueError("event segmenter payload has an unknown schema")
        segmenter = cls(
            EventSlicer.from_dict(value["slicer"], precision),
            n_lookback=int(value["n_lookback"]), t_seal=int(value["t_seal"]),
            j_min=int(value["j_min"]), journal=journal)
        segmenter._ordinal = int(value["ordinal"])
        if journal is not None:
            # The journal is the durable authority: a cycle that failed
            # after a seal keeps its token in the journal, so the restored
            # ordinal never rewinds below the durable record.
            segmenter._ordinal = max(
                segmenter._ordinal, journal.max_ordinal)
        if value.get("open") is not None:
            segmenter._open = _Window.from_dict(value["open"])
        segmenter._pending = [
            (int(cp), _Window.from_dict(w)) for cp, w in value["pending"]]
        segmenter._last_cp_tick = (int(value["last_cp_tick"])
                                   if value.get("last_cp_tick") is not None
                                   else None)
        segmenter._disabled = bool(value.get("disabled", False))
        return segmenter
