"""
Extended multimodal learning runtime with integrated audio capture.

Adds audio capture to the existing multimodal learning runtime, creating a
unified temporal timeline where audio segments, visual frames, and actions
share the same monotonic clock domain.

Key integration points:
- Starts AudioCaptureIntegration when runtime begins
- Routes audio segments to MultimodalEventStream via record_audio
- All timestamps use the same time.monotonic_ns() clock
- Audio segments align with visual frames within configurable windows
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from acoustic_episode_store import AcousticEpisode, AcousticEpisodeStore
from acoustic_unit_learner import AcousticLearningResult, AcousticUnitLearner
from audio_capture_integration import AudioCaptureIntegration
from multimodal_event_stream import (
    MultimodalEventStream,
    VoiceEvent,
    create_visual_event_from_frame_objects,
)
from mouse_pointer_tracker import MouseEvent
from screen_teaching_contracts import AudioPacket, FramePacket
from temporal_association_learner import TemporalAssociationLearner
from virtual_keyboard import VirtualKeyEvent
from virtual_mouse import MouseDeltaEvent
from visual_learner_v2 import VisualLearnerV2


@dataclass(frozen=True)
class PendingActionEvidence:
    action_id: str
    start_mono_ns: int
    event_refs: tuple[str, ...]


class MultimodalLearningRuntimeWithAudio:
    """
    Multimodal learning runtime with integrated audio capture.
    
    Extends the original runtime by adding live audio capture from microphone,
    creating a unified timeline where audio, visual, and action events share
    the same monotonic clock.
    """

    def __init__(self, 
                 episode_store: AcousticEpisodeStore,
                 audio_segment_ms: float = 200.0,
                 audio_device_id: Optional[int] = None,
                 clock_ns=time.monotonic_ns):
        """
        Args:
            episode_store: Storage for acoustic episodes
            audio_segment_ms: Audio segment duration (ms)
            audio_device_id: Audio input device ID (None = default)
            clock_ns: Monotonic clock (for testing)
        """
        self._clock_ns = clock_ns
        self._audio_device_id = audio_device_id
        
        # Core components
        self.episodes = episode_store
        self.acoustic_units = AcousticUnitLearner(episode_store)
        self.last_acoustic_result: Optional[AcousticLearningResult] = None
        self.stream = MultimodalEventStream(monotonic_clock=self._clock_s)
        self.visual = VisualLearnerV2(analysis_max_side=160, analysis_mode="preview")
        self.associations = TemporalAssociationLearner()
        
        # Audio capture integration
        self.audio_capture = AudioCaptureIntegration(
            segment_duration_ms=audio_segment_ms,
            clock_ns=clock_ns
        )
        
        # Action tracking
        self._pending: dict[str, PendingActionEvidence] = {}
        
        # Monotonic tracking
        self._last_frame_ns = -1
        self._frame_ids: set[str] = set()
        
        # Statistics
        self._running = False
        self.total_audio_segments = 0
        self.total_visual_frames = 0
        self.total_actions = 0

    def start(self):
        """Start the runtime, including audio capture."""
        if self._running:
            return
        
        self._running = True
        
        # Start audio capture with callback
        self.audio_capture.start(
            on_segment=self._on_audio_segment,
            device_id=self._audio_device_id
        )
    
    def stop(self):
        """Stop the runtime and audio capture."""
        if not self._running:
            return
        
        self._running = False
        self.audio_capture.stop()
    
    def reset(self) -> None:
        """Reset the runtime state (but keep audio capture running)."""
        self.stream.clear()
        self.visual = VisualLearnerV2(analysis_max_side=160, analysis_mode="preview")
        self.associations = TemporalAssociationLearner()
        self.last_acoustic_result = None
        self._pending.clear()
        self._last_frame_ns = -1
        self._frame_ids.clear()
        self.total_audio_segments = 0
        self.total_visual_frames = 0
        self.total_actions = 0

    def _on_audio_segment(self, packet: AudioPacket):
        """
        Callback invoked by AudioCaptureIntegration when a segment is ready.
        
        Records the audio segment into the multimodal event stream with
        monotonic timestamps aligned to visual frames.
        """
        if not self._running:
            return
        
        try:
            # Record audio packet (existing method)
            episode, voice_event = self.record_audio(packet)
            self.total_audio_segments += 1
        except Exception as e:
            # Log but don't crash audio thread
            print(f"[WARN] Failed to record audio segment: {e}")
            import traceback
            traceback.print_exc()

    def record_frame(self, packet: FramePacket):
        """Record a visual frame with monotonic timestamp validation."""
        if packet.mono_ns <= self._last_frame_ns:
            raise ValueError("frame monotonic time must increase")
        if packet.frame_id in self._frame_ids:
            raise ValueError("frame_id must be unique in one runtime session")
        
        self._last_frame_ns = packet.mono_ns
        self._frame_ids.add(packet.frame_id)
        self.total_visual_frames += 1
        
        result = self.visual.feed_frame(
            packet.pixels,
            ts=packet.mono_ns / 1_000_000_000.0,
            color_patch=packet.pixels,
            color_order="BGRA",
        )
        frame_data = result["frame"] if result is not None else {
            "signature_64": [0.0] * 64,
            "objects": [],
            "change_magnitude": 0.0,
            "has_motion": False,
            "roi_count": 0,
        }
        visual_event = create_visual_event_from_frame_objects(
            frame_data, packet.mono_ns / 1_000_000_000.0, frame_ref=packet.evidence_ref
        )
        self.stream.push_visual(visual_event)
        return visual_event

    def record_audio(self, packet: AudioPacket) -> tuple[AcousticEpisode, VoiceEvent]:
        """Record an audio segment (called by _on_audio_segment or external)."""
        episode = self.episodes.store(packet)
        self.last_acoustic_result = self.acoustic_units.learn_episode(episode)
        features = self.episodes.load_features(episode)
        mel, f0, energy_db = features["mel"], features["f0"], features["energy"]
        linear_rms = float(np.sqrt(np.mean(packet.pcm ** 2)))
        voice_event = VoiceEvent(
            audio_features=np.concatenate((mel.mean(axis=0), mel.std(axis=0))).astype(np.float32),
            timestamp=packet.end_mono_ns / 1_000_000_000.0,
            duration_ms=(packet.end_mono_ns - packet.start_mono_ns) / 1_000_000.0,
            energy=linear_rms,
            pitch=float(np.mean(f0[f0 > 0])) if np.any(f0 > 0) else 0.0,
            is_speech=bool(linear_rms > 1e-4),
            raw_audio=packet.pcm,
        )
        self.stream.push_voice(voice_event)
        return episode, voice_event

    def record_user_pointer(self, event: MouseEvent) -> None:
        """Record user physical pointer observation."""
        self.stream.push_user_pointer(event)

    def record_virtual_mouse(self, event: MouseDeltaEvent) -> None:
        """Record agent virtual mouse action."""
        self.stream.push_agent_mouse(event)

    def record_virtual_keyboard(self, event: VirtualKeyEvent) -> None:
        """Record agent virtual keyboard action."""
        self.stream.push_keyboard(event)

    def begin_action(self, action_id: str, event_refs: tuple[str, ...], mono_ns: int) -> PendingActionEvidence:
        """Begin tracking an action for later verification."""
        if not isinstance(action_id, str) or not action_id:
            raise ValueError("action_id cannot be empty")
        if action_id in self._pending:
            raise ValueError("action_id already has pending evidence")
        if not isinstance(mono_ns, int) or isinstance(mono_ns, bool) or mono_ns < 0:
            raise ValueError("action mono_ns must be non-negative")
        if not event_refs or any(not isinstance(ref, str) or not ref for ref in event_refs):
            raise ValueError("event_refs must be non-empty strings")
        
        pending = PendingActionEvidence(action_id, mono_ns, tuple(dict.fromkeys(event_refs)))
        self._pending[action_id] = pending
        self.total_actions += 1
        return pending

    def settle_action(self, action_id: str, after_mono_ns: int):
        """Settle an action with after-frame evidence."""
        pending = self._pending.pop(action_id, None)
        if pending is None:
            return None
        if not isinstance(after_mono_ns, int) or after_mono_ns <= pending.start_mono_ns:
            return None
        
        before_s = pending.start_mono_ns / 1_000_000_000.0
        after_s = after_mono_ns / 1_000_000_000.0
        visual_events = [
            event for event in self.stream._visual_buffer
            if before_s < event.timestamp <= after_s
        ]
        if not visual_events:
            return None
        
        visual = visual_events[-1]
        snapshot = self.stream.align(center_time=visual.timestamp, force=True)
        if snapshot is None or snapshot.visual is not visual:
            return None
        
        # This remains a low-level co-occurrence cue. It is not a causal verdict.
        return self.associations.learn_from_snapshot(snapshot)

    def cancel_action(self, action_id: str) -> None:
        """Cancel pending action tracking."""
        self._pending.pop(action_id, None)

    def _clock_s(self) -> float:
        """Get monotonic clock in seconds."""
        value = self._clock_ns()
        if not isinstance(value, int) or value < 0:
            raise RuntimeError("monotonic ns clock returned an invalid value")
        return value / 1_000_000_000.0
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    def get_stats(self) -> dict:
        """Get runtime statistics."""
        audio_stats = self.audio_capture.get_stats()
        stream_stats = self.stream.get_stats()
        assoc_stats = self.associations.get_stats()
        
        return {
            "running": self._running,
            "total_audio_segments": self.total_audio_segments,
            "total_visual_frames": self.total_visual_frames,
            "total_actions": self.total_actions,
            "audio_capture": audio_stats,
            "multimodal_stream": stream_stats,
            "associations": assoc_stats,
            "pending_actions": len(self._pending),
        }


__all__ = ["MultimodalLearningRuntimeWithAudio", "PendingActionEvidence"]
