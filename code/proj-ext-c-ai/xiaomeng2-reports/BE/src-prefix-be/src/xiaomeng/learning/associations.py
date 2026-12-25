"""Durable descriptive associations between audio/text events and episodes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from xiaomeng.events.models import CanonicalEvent
from xiaomeng.episodes.repository import LearningEpisode


@dataclass(frozen=True)
class EpisodeAssociation:
    learning_episode_id: str
    session_id: str
    environment_id: str
    audio_event_ids: tuple[str, ...]
    text_event_ids: tuple[str, ...]
    visual_event_ids: tuple[str, ...]
    action_event_id: str
    verification_event_id: str
    alignment_window: tuple[int, int]
    alignment_quality: float
    source_hashes: tuple[str, ...]
    missing_modalities: tuple[str, ...] = ()
    status: str = "DESCRIPTIVE"

    @property
    def content_hash(self) -> str:
        data = dict(self.__dict__)
        data["audio_event_ids"] = list(self.audio_event_ids)
        data["text_event_ids"] = list(self.text_event_ids)
        data["visual_event_ids"] = list(self.visual_event_ids)
        data["source_hashes"] = list(self.source_hashes)
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class AssociationStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def align(self, episode: LearningEpisode, *, audio: tuple[CanonicalEvent, ...] = (), text: tuple[CanonicalEvent, ...] = (), visual: tuple[CanonicalEvent, ...] = ()) -> EpisodeAssociation:
        events = audio + text + visual
        for event in events:
            if event.session_id != episode.session_id or event.environment_id != episode.environment_id:
                raise ValueError("associated events must match episode scope")
        start = min((event.monotonic_ns for event in events), default=0)
        end = max((event.monotonic_ns for event in events), default=0)
        present = {"audio" if audio else None, "text" if text else None, "visual" if visual else None} - {None}
        missing = tuple(sorted({"audio", "text", "visual"} - present))
        window = max(1, end - start)
        deltas = [abs(event.monotonic_ns - start) for event in events]
        max_delta = max(deltas, default=0)
        quality = max(0.0, min(1.0, (len(present) / 3.0) * (1.0 - min(1.0, max_delta / window))))
        association = EpisodeAssociation(episode.episode_id, episode.session_id, episode.environment_id,
            tuple(event.event_id for event in audio), tuple(event.event_id for event in text), tuple(event.event_id for event in visual),
            episode.action_event_id, episode.verification_event_id, (start, end), quality,
            tuple(sorted(self._event_hash(event) for event in events)), missing)
        path = self.root / f"{episode.episode_id}.json"
        payload = dict(association.__dict__)
        payload.update({"audio_event_ids": list(association.audio_event_ids), "text_event_ids": list(association.text_event_ids), "visual_event_ids": list(association.visual_event_ids), "source_hashes": list(association.source_hashes), "missing_modalities": list(association.missing_modalities), "content_hash": association.content_hash})
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("association is immutable")
        if not path.exists(): path.write_text(encoded, encoding="utf-8")
        return association

    @staticmethod
    def _event_hash(event: CanonicalEvent) -> str:
        return event.content_hash
