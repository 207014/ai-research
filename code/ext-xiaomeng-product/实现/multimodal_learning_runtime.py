"""Monotonic multimodal evidence recorder for screen teaching.

This module records raw modalities and action windows.  It does not decode
speech or turn co-occurrence into a verified causal claim; that belongs to the
teaching-session and causal-evidence layers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from acoustic_episode_store import AcousticEpisode, AcousticEpisodeStore
from acoustic_unit_learner import AcousticLearningResult, AcousticUnitLearner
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


class MultimodalLearningRuntime:
    """One explicit monotonic clock domain for raw multimodal training evidence."""

    def __init__(self, episode_store: AcousticEpisodeStore, *, clock_ns=time.monotonic_ns):
        self._clock_ns = clock_ns
        self.episodes = episode_store
        self.acoustic_units = AcousticUnitLearner(episode_store)
        self.last_acoustic_result: Optional[AcousticLearningResult] = None
        self.stream = MultimodalEventStream(monotonic_clock=self._clock_s)
        self.visual = VisualLearnerV2(analysis_max_side=160, analysis_mode="preview")
        self.associations = TemporalAssociationLearner()
        self._pending: dict[str, PendingActionEvidence] = {}
        self._last_frame_ns = -1
        self._frame_ids: set[str] = set()

    def reset(self) -> None:
        self.stream.clear()
        self.visual = VisualLearnerV2(analysis_max_side=160, analysis_mode="preview")
        self.associations = TemporalAssociationLearner()
        self.last_acoustic_result = None
        self._pending.clear()
        self._last_frame_ns = -1
        self._frame_ids.clear()

    def record_frame(self, packet: FramePacket):
        if packet.mono_ns <= self._last_frame_ns:
            raise ValueError("frame monotonic time must increase")
        if packet.frame_id in self._frame_ids:
            raise ValueError("frame_id must be unique in one runtime session")
        self._last_frame_ns = packet.mono_ns
        self._frame_ids.add(packet.frame_id)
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

    def record_visual_result(self, packet: FramePacket, frame_data: dict):
        """Consume an already-computed V2 result without running V2 again."""
        if not isinstance(packet, FramePacket):
            raise TypeError("packet must be a FramePacket")
        if not isinstance(frame_data, dict):
            raise TypeError("frame_data must be a dict")
        if packet.mono_ns <= self._last_frame_ns:
            raise ValueError("frame monotonic time must increase")
        if packet.frame_id in self._frame_ids:
            raise ValueError("frame_id must be unique in one runtime session")
        required = ("signature_64", "objects", "change_magnitude", "has_motion", "roi_count")
        if any(key not in frame_data for key in required):
            raise ValueError("precomputed visual result is missing required fields")
        self._last_frame_ns = packet.mono_ns
        self._frame_ids.add(packet.frame_id)
        visual_event = create_visual_event_from_frame_objects(
            frame_data, packet.mono_ns / 1_000_000_000.0, frame_ref=packet.evidence_ref
        )
        self.stream.push_visual(visual_event)
        return visual_event

    def consume_visual_event(self, event: dict):
        """Replay a validated production visual event into the subject stream."""
        if not isinstance(event, dict) or event.get("modality") != "visual":
            raise ValueError("event must be a visual Event v1 dict")
        source_ref = event.get("source_ref")
        features = event.get("features")
        visual = features.get("visual") if isinstance(features, dict) else None
        if not isinstance(source_ref, dict) or not isinstance(visual, dict):
            raise ValueError("visual event is missing source_ref or visual features")
        frame_id = source_ref.get("frame_id")
        frame_ref = source_ref.get("frame_ref")
        mono_ns = source_ref.get("mono_ns")
        if (not isinstance(frame_id, str) or not frame_id or
                not isinstance(frame_ref, str) or not frame_ref or
                isinstance(mono_ns, bool) or not isinstance(mono_ns, int) or mono_ns < 0):
            raise ValueError("visual event source continuity fields are invalid")
        event_ts = event.get("ts_mono", event.get("ts"))
        if isinstance(event_ts, bool) or not isinstance(event_ts, (int, float)):
            raise ValueError("visual event timestamp is invalid")
        visual_event = create_visual_event_from_frame_objects(
            visual, float(event_ts) / 1_000_000_000.0
            if "ts_mono" in event else float(event_ts),
            frame_ref=frame_ref,
        )
        self._last_frame_ns = mono_ns
        self._frame_ids.add(frame_id)
        self.stream.push_visual(visual_event)
        return visual_event
    def record_audio(self, packet: AudioPacket) -> tuple[AcousticEpisode, VoiceEvent]:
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
        self.stream.push_user_pointer(event)

    def record_virtual_mouse(self, event: MouseDeltaEvent) -> None:
        self.stream.push_agent_mouse(event)

    def record_virtual_keyboard(self, event: VirtualKeyEvent) -> None:
        self.stream.push_keyboard(event)

    def begin_action(self, action_id: str, event_refs: tuple[str, ...], mono_ns: int) -> PendingActionEvidence:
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
        return pending

    def settle_action(self, action_id: str, after_mono_ns: int):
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
        self._pending.pop(action_id, None)

    def _clock_s(self) -> float:
        value = self._clock_ns()
        if not isinstance(value, int) or value < 0:
            raise RuntimeError("monotonic ns clock returned an invalid value")
        return value / 1_000_000_000.0
