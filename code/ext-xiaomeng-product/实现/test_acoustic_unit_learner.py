import hashlib

import numpy as np
import pytest

from acoustic_episode_store import AcousticEpisodeStore
from acoustic_unit_learner import AcousticUnitLearner
from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle
from screen_teaching_contracts import AudioPacket


def _packet(episode_id: str, values: list[tuple[float, float]], *, start=1_000_000_000):
    chunks = []
    for frequency, seconds in values:
        count = int(16_000 * seconds)
        t = np.arange(count, dtype=np.float32) / 16_000.0
        chunks.append((0.25 * np.sin(2 * np.pi * frequency * t)).astype(np.float32))
    pcm = np.concatenate(chunks)
    duration = round(len(pcm) * 1_000_000_000 / 16_000)
    return AudioPacket(episode_id, start, start + duration, pcm, sample_rate=16_000)


def test_repeated_distinct_episodes_progress_unit_lifecycle(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    learner = AcousticUnitLearner(store, lifecycle, min_segment_frames=2)

    results = [learner.learn_episode(store.store(_packet(f"episode-{i}", [(220.0, 0.5)]))) for i in range(3)]
    prototype_id = results[0].spans[0].prototype_id

    assert results[1].spans[0].prototype_id == prototype_id
    assert results[2].spans[0].prototype_id == prototype_id
    assert learner.get_prototype(prototype_id).status is LifecycleStatus.VERIFIED
    assert len(learner.get_prototype(prototype_id).evidence) == 3


def test_repeating_same_episode_does_not_promote(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    lifecycle = EvidenceLifecycle(shadow_evidence=2, verified_evidence=3)
    learner = AcousticUnitLearner(store, lifecycle, min_segment_frames=2)
    episode = store.store(_packet("one-episode", [(220.0, 0.5)]))

    first = learner.learn_episode(episode)
    for _ in range(5):
        learner.learn_episode(episode)
    candidate = learner.get_prototype(first.spans[0].prototype_id)

    assert candidate.status is LifecycleStatus.CANDIDATE
    assert len(candidate.evidence) == 1


def test_different_synthetic_signals_separate_into_units(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    learner = AcousticUnitLearner(store, min_segment_frames=2, boundary_z=2.0)
    episode = store.store(_packet("two-tones", [(180.0, 0.45), (650.0, 0.45)]))

    result = learner.learn_episode(episode)

    assert len(result.spans) >= 2
    assert result.spans[0].end_frame <= result.spans[1].start_frame
    assert result.spans[0].prototype_id != result.spans[1].prototype_id


def test_spans_cover_input_in_order_and_paths_preserve_spans(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    learner = AcousticUnitLearner(store, min_segment_frames=2)
    episode = store.store(_packet("coverage", [(220.0, 0.3), (440.0, 0.3), (220.0, 0.3)]))
    result = learner.learn_episode(episode)

    assert result.spans[0].start_frame == 0
    assert result.spans[-1].end_frame == episode.frame_count
    assert all(left.end_frame == right.start_frame for left, right in zip(result.spans, result.spans[1:]))
    assert all(span.start_time_s < span.end_time_s for span in result.spans)
    assert result.paths
    assert all(path.spans[i].start_frame == result.spans[i].start_frame for path in result.paths for i in range(len(result.spans)))
    assert all(path.spans[i].end_frame == result.spans[i].end_frame for path in result.paths for i in range(len(result.spans)))


def test_feature_tampering_fails_closed_through_store(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    learner = AcousticUnitLearner(store)
    episode = store.store(_packet("tampered", [(220.0, 0.5)]))
    with np.load(episode.feature_ref, allow_pickle=False) as data:
        mel = np.array(data["mel"], copy=True)
        f0 = np.array(data["f0"], copy=True)
        energy = np.array(data["energy"], copy=True)
    mel[0, 0] += 1.0
    np.savez_compressed(episode.feature_ref, mel=mel, f0=f0, energy=energy)

    with pytest.raises(RuntimeError, match="feature hash mismatch"):
        learner.learn_episode(episode)


def test_unit_identity_has_no_text_or_phoneme_fields(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    learner = AcousticUnitLearner(store)
    episode = store.store(_packet("acoustic-only", [(300.0, 0.4)]))
    result = learner.learn_episode(episode)

    forbidden = {"text", "phoneme", "phonemes", "pinyin", "speech_embed", "voice_memory"}
    assert not forbidden.intersection(result.spans[0].__dataclass_fields__)
    assert not forbidden.intersection(result.prototypes[0].__dataclass_fields__)
    assert not hasattr(result.spans[0], "text")
    assert not hasattr(result.spans[0], "phoneme")
