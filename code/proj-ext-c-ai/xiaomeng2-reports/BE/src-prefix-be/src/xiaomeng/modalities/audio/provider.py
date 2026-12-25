"""Health-gated acoustic evidence provider; no transcription or semantic labels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from xiaomeng.environments.screen_contracts import AudioPacket
from xiaomeng.events.models import ArtifactRef, CanonicalEvent, Modality, OrganStatus
from .store import AcousticEpisode, AcousticEpisodeStore
from .units import AcousticLearningResult, AcousticUnitLearner


@dataclass(frozen=True)
class AudioResult:
    episode: AcousticEpisode
    event: CanonicalEvent
    learning: AcousticLearningResult


class AudioProvider:
    """Stores raw audio and discovers opaque acoustic units only."""

    def __init__(self, root: str | Path, *, session_id: str, environment_id: str, generation: str = "bootstrap", enabled: bool = True) -> None:
        self.root = Path(root)
        self.store = AcousticEpisodeStore(self.root)
        self.learner = AcousticUnitLearner(self.store)
        self.session_id = session_id
        self.environment_id = environment_id
        self.generation = generation
        self.status = OrganStatus.DEGRADED if enabled else OrganStatus.DISABLED

    def record(self, packet: AudioPacket) -> AudioResult:
        if self.status is OrganStatus.DISABLED:
            raise RuntimeError("audio organ is disabled")
        try:
            episode = self.store.store(packet)
            self.store.verify(episode)
            learning = self.learner.learn_episode(episode)
        except Exception:
            self.status = OrganStatus.DEGRADED
            raise
        self.status = OrganStatus.AVAILABLE
        manifest = Path(episode.manifest_ref)
        artifact = ArtifactRef.from_file(manifest, "application/vnd.xiaomeng.acoustic-manifest+json")
        event = CanonicalEvent(
            event_id=f"audio-event-{episode.manifest_sha256[:24]}", session_id=self.session_id,
            environment_id=self.environment_id, modality=Modality.AUDIO, source="audio_capture",
            monotonic_ns=episode.start_mono_ns, wall_time_ns=0, health=OrganStatus.AVAILABLE,
            artifact=artifact, generation=self.generation, permission_scope="local",
            payload={"episode_id": episode.episode_id, "start_mono_ns": episode.start_mono_ns,
                     "end_mono_ns": episode.end_mono_ns, "sample_rate": episode.sample_rate,
                     "feature_version": episode.feature_version, "frame_count": episode.frame_count,
                     "pcm_ref": episode.pcm_ref, "feature_ref": episode.feature_ref,
                     "pcm_sha256": episode.pcm_sha256, "feature_sha256": episode.feature_sha256},
        )
        return AudioResult(episode, event, learning)
