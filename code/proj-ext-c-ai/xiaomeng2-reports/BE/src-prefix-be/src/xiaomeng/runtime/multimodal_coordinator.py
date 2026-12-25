"""Optional multimodal event coordination for lifecycle integration."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from xiaomeng.episodes.repository import LearningEpisode
from xiaomeng.events.models import CanonicalEvent, OrganStatus
from xiaomeng.learning.associations import AssociationStore
from xiaomeng.learning.grounding import GroundingCandidateStore
from xiaomeng.modalities.audio.provider import AudioProvider
from xiaomeng.modalities.text.sensing import TextObservationAdapter


@dataclass
class MultiModalSample:
    """Collected multimodal events for one episode window."""
    audio_events: list[CanonicalEvent]
    text_events: list[CanonicalEvent]
    vision_event: CanonicalEvent | None
    action_event: CanonicalEvent


class MultiModalCoordinator:
    """Coordinates audio/text/vision sensing with desktop lifecycle and language grounding."""
    
    def __init__(
        self,
        *,
        session_id: str,
        environment_id: str,
        generation: str,
        association_root: Path,
        grounding_root: Path,
        audio_provider: AudioProvider | None = None,
        text_adapter: TextObservationAdapter | None = None,
    ) -> None:
        self._session_id = session_id
        self._environment_id = environment_id
        self._generation = generation
        self._audio = audio_provider
        self._text = text_adapter
        self._associations = AssociationStore(association_root)
        self._grounding = GroundingCandidateStore(grounding_root)
    
    def collect_before_action(
        self,
        vision_event: CanonicalEvent,
        *,
        audio_events: tuple[CanonicalEvent, ...] = (),
        text_events: tuple[CanonicalEvent, ...] = (),
        window_ms: int = 500,
    ) -> MultiModalSample:
        """Accept explicitly captured events; never decode or invent missing organs."""
        window_ns = max(0, window_ms) * 1_000_000
        for event in audio_events + text_events:
            if event.session_id != self._session_id or event.environment_id != self._environment_id:
                raise ValueError("multimodal event scope mismatch")
            if abs(event.monotonic_ns - vision_event.monotonic_ns) > window_ns:
                raise ValueError("multimodal event is outside the requested alignment window")
        return MultiModalSample(
            audio_events=list(audio_events), text_events=list(text_events),
            vision_event=vision_event, action_event=vision_event,
        )
    
    def record_episode_association(self, episode: LearningEpisode, sample: MultiModalSample) -> None:
        """Record multimodal association for this episode."""
        if sample.audio_events or sample.text_events or sample.vision_event:
            vision_tuple = (sample.vision_event,) if sample.vision_event else ()
            self._associations.align(
                episode,
                audio=tuple(sample.audio_events),
                text=tuple(sample.text_events),
                visual=vision_tuple,
            )
    
    def update_grounding_on_verification(
        self,
        episode: LearningEpisode,
        *,
        symbol_ref: str,
        acoustic_unit_ref: str,
        observed_visual_state: str,
        action_ref: str,
        outcome_ref: str,
        principal_id: str,
        context_ref: str,
        alignment_quality: float,
    ) -> None:
        """Admit only explicit acoustic/symbol evidence after independent verification."""
        if episode.verification_status != "VERIFIED":
            return
        from xiaomeng.learning.grounding import GroundingObservation
        observation = GroundingObservation(
            symbol_ref=symbol_ref, acoustic_unit_ref=acoustic_unit_ref,
            visual_state_ref=observed_visual_state, action_ref=action_ref,
            outcome_ref=outcome_ref, episode_id=episode.episode_id,
            session_id=episode.session_id, environment_id=episode.environment_id,
            principal_id=principal_id, context_ref=context_ref,
            alignment_quality=alignment_quality, outcome_status="VERIFIED",
        )
        self._grounding.admit_verified(observation)

    def get_grounding_status(self, *, symbol_ref: str, principal_id: str, context_ref: str) -> str:
        """Query scoped grounding status; no global word meaning is returned."""
        return self._grounding.get_candidate_status(
            symbol_ref, environment_id=self._environment_id,
            principal_id=principal_id, context_ref=context_ref,
        )
