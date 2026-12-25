"""Immutable episode assembly and persistence for verified learning evidence."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from xiaomeng.events.models import CanonicalEvent, OrganStatus


@dataclass(frozen=True)
class LearningEpisode:
    episode_id: str
    session_id: str
    environment_id: str
    before_event_id: str
    action_event_id: str
    action_key: str
    after_event_id: str
    verification_event_id: str
    prediction_id: str | None
    authorization_ref: str
    execution_ref: str
    verification_status: str
    error_attribution: str | None
    source_event_ids: tuple[str, ...]
    generation: str
    content_hash: str

    @property
    def eligible_for_learning(self) -> bool:
        return self.verification_status == "VERIFIED"


class EpisodeAssembler:
    """Builds episodes only when causal order and evidence are complete."""

    def assemble(
        self,
        *,
        before: CanonicalEvent,
        action: CanonicalEvent,
        after: CanonicalEvent,
        verification: CanonicalEvent,
        prediction_id: str | None,
        authorization_ref: str,
        execution_ref: str,
        generation: str,
        error_attribution: str | None = None,
        action_key: str | None = None,
    ) -> LearningEpisode:
        events = (before, action, after, verification)
        if len({event.session_id for event in events}) != 1:
            raise ValueError("episode events must share a session")
        if len({event.environment_id for event in events}) != 1:
            raise ValueError("episode events must share an environment")
        if [event.monotonic_ns for event in events] != sorted(event.monotonic_ns for event in events):
            raise ValueError("episode events must be causally ordered")
        if before.health is not OrganStatus.AVAILABLE or after.health is not OrganStatus.AVAILABLE:
            raise ValueError("sensor failure cannot become a learning episode")
        status = str(verification.payload.get("status", "INCONCLUSIVE"))
        if status not in {"VERIFIED", "FAILED", "INCONCLUSIVE"}:
            raise ValueError("verification event has invalid status")
        refs = tuple(event.event_id for event in events)
        action_payload = dict(action.payload)
        action_type = str(action_payload.get("action_type", action.source))
        parameters = action_payload.get("parameters", {})
        action_key = action_key or hashlib.sha256(json.dumps({"type": action_type, "parameters": parameters}, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()[:24]
        identity = {
            "events": refs, "prediction_id": prediction_id, "authorization_ref": authorization_ref,
            "execution_ref": execution_ref, "verification_status": status, "generation": generation,
            "action_key": action_key,
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return LearningEpisode(
            episode_id=f"episode-{digest[:24]}", session_id=before.session_id,
            environment_id=before.environment_id, before_event_id=before.event_id,
            action_event_id=action.event_id, action_key=action_key, after_event_id=after.event_id,
            verification_event_id=verification.event_id, prediction_id=prediction_id,
            authorization_ref=authorization_ref, execution_ref=execution_ref,
            verification_status=status, error_attribution=error_attribution,
            source_event_ids=refs, generation=generation, content_hash=digest,
        )


class EpisodeChronologyError(ValueError):
    """Strict chronology refused to order episodes from incomplete or ambiguous evidence.

    ``reason`` is a stable code so the caller can record *why* the evidence was
    refused instead of silently re-ordering it (recovery, growth and assessment
    all need the real observation order, and a wrong order is a wrong claim):

    ``missing_event``             an episode references an event that is absent;
    ``duplicate_event_id``        one event id maps to two different events;
    ``event_index_mismatch``      a supplied mapping key differs from its event id;
    ``event_identity_mismatch``   a referenced event's session/environment differs
                                  from the episode's;
    ``duplicate_event_reference`` the same event id plays two roles inside one
                                  episode chain (an event is one occurrence);
    ``episode_integrity``         rebuilding the episode from its own referenced
                                  events does not reproduce the persisted record;
    ``duplicate_episode``         the same episode id appears twice in the input;
    ``ambiguous_time_order``      two episodes of one session start at the same
                                  monotonic_ns, so neither order is evidenced;
    ``session_order_missing``     several sessions are present but no explicit
                                  session order was supplied;
    ``session_order_coverage``    the explicit order does not name every present
                                  session exactly once.
    """

    def __init__(
        self,
        reason: str,
        detail: str,
        *,
        episode_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.episode_id = episode_id
        self.session_id = session_id


@dataclass(frozen=True)
class EpisodeChronology:
    """Episodes in strict observed order, plus how that order was established.

    ``session_order_source`` is only ``"single_session"`` or ``"explicit"``:
    the API never infers a cross-session order from timestamps.  Monotonic
    clocks reset across boots and wall clocks can be set back, so whenever more
    than one session is present the caller must supply the order from a real
    persisted manifest.  This class validates coverage and uniqueness of that
    order; it does not verify the manifest's authenticity, only records that
    the order was explicit.

    ``monotonic_reset_sessions`` lists the sessions whose monotonic clock did
    not continue the preceding session (it restarted or overlapped).  It is
    recorded for audit only and is never used to order anything.
    """

    episodes: tuple[LearningEpisode, ...]
    session_order: tuple[str, ...]
    session_order_source: str
    monotonic_reset_sessions: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[LearningEpisode]:
        return iter(self.episodes)

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: Any) -> Any:
        return self.episodes[index]


# One stateless assembler instance is shared so episode identity is recomputed
# by the *same* code that created it (the hash algorithm is never duplicated).
_ASSEMBLER = EpisodeAssembler()
_CAUSAL_CHAIN_FIELDS = (
    "before_event_id", "action_event_id", "after_event_id", "verification_event_id",
)


def _event_index(
    events: Iterable[CanonicalEvent] | Mapping[str, CanonicalEvent],
) -> dict[str, CanonicalEvent]:
    """Index real canonical events, refusing an id that carries two contents."""
    items = events.items() if isinstance(events, Mapping) else (
        (event.event_id, event) for event in events)
    index: dict[str, CanonicalEvent] = {}
    for key, event in items:
        if not isinstance(event, CanonicalEvent):
            raise TypeError(
                f"events must be CanonicalEvent instances, got {type(event).__name__}")
        if key != event.event_id:
            raise EpisodeChronologyError(
                "event_index_mismatch",
                f"supplied key {key!r} does not match event id {event.event_id!r}")
        existing = index.get(event.event_id)
        if existing is None:
            index[event.event_id] = event
        elif existing.content_hash != event.content_hash:
            raise EpisodeChronologyError(
                "duplicate_event_id",
                f"event id {event.event_id!r} maps to two different canonical events")
    return index


def _episode_chain(
    episode: LearningEpisode, events: Mapping[str, CanonicalEvent],
) -> tuple[CanonicalEvent, CanonicalEvent, CanonicalEvent, CanonicalEvent]:
    """Resolve and verify one episode's causal chain against the real events.

    The persisted record is not trusted on its own: the chain is rebuilt with
    the existing :class:`EpisodeAssembler` and every field is compared, so a
    record that its own events do not reproduce fails closed instead of being
    ordered.
    """
    references = tuple(getattr(episode, name, None) for name in _CAUSAL_CHAIN_FIELDS)
    if any(not isinstance(reference, str) or not reference for reference in references):
        raise EpisodeChronologyError(
            "missing_event", "episode has an empty causal-chain reference",
            episode_id=episode.episode_id, session_id=episode.session_id)
    if len(set(references)) != len(references):
        raise EpisodeChronologyError(
            "duplicate_event_reference",
            "the same event id plays more than one role inside this episode chain",
            episode_id=episode.episode_id, session_id=episode.session_id)
    chain: list[CanonicalEvent] = []
    for reference in references:
        event = events.get(reference)
        if event is None:
            raise EpisodeChronologyError(
                "missing_event",
                f"referenced event {reference!r} is not in the supplied event set",
                episode_id=episode.episode_id, session_id=episode.session_id)
        if (event.session_id != episode.session_id
                or event.environment_id != episode.environment_id):
            raise EpisodeChronologyError(
                "event_identity_mismatch",
                f"event {reference!r} belongs to session {event.session_id!r} / "
                f"environment {event.environment_id!r}, not {episode.session_id!r} / "
                f"{episode.environment_id!r}",
                episode_id=episode.episode_id, session_id=episode.session_id)
        chain.append(event)
    before, action, after, verification = chain
    try:
        rebuilt = _ASSEMBLER.assemble(
            before=before, action=action, after=after, verification=verification,
            prediction_id=episode.prediction_id,
            authorization_ref=episode.authorization_ref,
            execution_ref=episode.execution_ref,
            generation=episode.generation,
            error_attribution=episode.error_attribution,
            action_key=episode.action_key,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed, never order an unverifiable record
        raise EpisodeChronologyError(
            "episode_integrity",
            "the referenced events cannot rebuild this episode: "
            f"{type(exc).__name__}: {exc}",
            episode_id=episode.episode_id, session_id=episode.session_id) from exc
    if rebuilt != episode:
        raise EpisodeChronologyError(
            "episode_integrity",
            "the persisted episode differs from the record its referenced events rebuild",
            episode_id=episode.episode_id, session_id=episode.session_id)
    return (before, action, after, verification)


def order_episodes(
    episodes: Iterable[LearningEpisode],
    events: Iterable[CanonicalEvent] | Mapping[str, CanonicalEvent],
    *,
    session_order: Sequence[str] | None = None,
) -> EpisodeChronology:
    """Return ``episodes`` in the only order their own evidence supports.

    Ordering rules (all evidence comes from real :class:`CanonicalEvent`
    records; file names, content hashes and file mtimes are never used):

    * every episode's four causal-chain events must exist, match the episode's
      session and environment, and reproduce the persisted record exactly;
    * inside one session episodes are ordered by their before event's
      ``monotonic_ns``; two episodes starting at the same ``monotonic_ns`` are
      ambiguous and fail closed;
    * across sessions the order is never inferred.  With several sessions the
      caller must pass ``session_order`` (from a real persisted manifest);
      this function only checks that it names every present session exactly
      once.  A wall clock that ran backwards does not override it, and a
      restarted monotonic clock is reported, never used.

    ``load_all`` keeps returning the raw storage order for existing callers;
    this function is additive and rewrites nothing.
    """
    event_index = _event_index(events)
    grouped: dict[str, list[tuple[LearningEpisode, tuple[CanonicalEvent, ...]]]] = {}
    seen: set[str] = set()
    for episode in episodes:
        if not isinstance(episode, LearningEpisode):
            raise TypeError(
                f"episodes must be LearningEpisode instances, got {type(episode).__name__}")
        if episode.episode_id in seen:
            raise EpisodeChronologyError(
                "duplicate_episode",
                f"episode id {episode.episode_id!r} appears more than once in the input",
                episode_id=episode.episode_id, session_id=episode.session_id)
        seen.add(episode.episode_id)
        grouped.setdefault(episode.session_id, []).append(
            (episode, _episode_chain(episode, event_index)))
    sessions = tuple(grouped)
    if session_order is None:
        if len(sessions) > 1:
            raise EpisodeChronologyError(
                "session_order_missing",
                f"{len(sessions)} sessions are present {tuple(sorted(sessions))!r}; "
                "ordering across sessions requires an explicit session_order from a "
                "persisted caller manifest (monotonic clocks reset across boots and "
                "wall clocks can be set back, so neither alone is evidence)")
        ordered_sessions = sessions
        source = "single_session"
    elif isinstance(session_order, str):
        raise TypeError("session_order must be a sequence of session ids, not a string")
    else:
        requested = tuple(session_order)
        if len(requested) != len(set(requested)) or set(requested) != set(sessions):
            raise EpisodeChronologyError(
                "session_order_coverage",
                f"explicit session order {requested!r} must name every present session "
                f"exactly once; present sessions are {tuple(sorted(sessions))!r}")
        ordered_sessions = requested
        source = "explicit"
    ordered: list[LearningEpisode] = []
    resets: list[str] = []
    previous: int | None = None
    for session in ordered_sessions:
        entries = grouped[session]
        entries.sort(key=lambda item: item[1][0].monotonic_ns)
        for position, (episode, chain) in enumerate(entries):
            if position and chain[0].monotonic_ns == entries[position - 1][1][0].monotonic_ns:
                raise EpisodeChronologyError(
                    "ambiguous_time_order",
                    f"episodes {entries[position - 1][0].episode_id!r} and "
                    f"{episode.episode_id!r} both start at monotonic_ns="
                    f"{chain[0].monotonic_ns} in session {session!r}; their order "
                    "is not evidenced",
                    episode_id=episode.episode_id, session_id=session)
            ordered.append(episode)
        if previous is not None and entries[0][1][0].monotonic_ns < previous:
            resets.append(session)
        previous = max(chain[-1].monotonic_ns for _, chain in entries)
    return EpisodeChronology(
        tuple(ordered), tuple(ordered_sessions), source, tuple(resets))


class EpisodeRepository:
    """Append-only JSON manifests. Existing episode identities cannot be overwritten."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def persist(self, episode: LearningEpisode) -> Path:
        path = self._root / f"{episode.episode_id}.json"
        encoded = json.dumps(asdict(episode), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != encoded:
                raise RuntimeError("episode identity collision")
            return path
        temporary = path.with_suffix(".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, path)
        return path

    def load_all(self) -> tuple[LearningEpisode, ...]:
        episodes = []
        for path in sorted(self._root.glob("episode-*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["source_event_ids"] = tuple(payload["source_event_ids"])
            payload.setdefault("action_key", payload["action_event_id"])
            episodes.append(LearningEpisode(**payload))
        return tuple(episodes)

    def load_ordered(
        self,
        events: Iterable[CanonicalEvent] | Mapping[str, CanonicalEvent],
        *,
        session_order: Sequence[str] | None = None,
    ) -> EpisodeChronology:
        """Load every persisted episode in strict evidenced order.

        Convenience wrapper around :func:`order_episodes`; it performs no
        writes and rewrites no episode file.  ``load_all`` remains the raw,
        storage-ordered read used by existing callers.
        """
        return order_episodes(self.load_all(), events, session_order=session_order)
