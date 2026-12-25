import numpy as np
import pytest

from acoustic_episode_store import AcousticEpisodeStore
from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceLifecycle, EvidenceRecord
from screen_teaching_contracts import AudioPacket
from teaching_episode_store import TeachingEpisodeRecord, TeachingEpisodeStore


def record(episode_id, mono_ns=10, *, verdict="GRANTED", verification="VERIFIED"):
    return TeachingEpisodeRecord(
        episode_id=episode_id,
        action_id="action-right",
        action_code=0,
        authorization_verdict=verdict,
        before_frame_ref=f"frame:before:{episode_id}",
        after_frame_ref=f"frame:after:{episode_id}",
        verification_ref=f"pixel-diff:{episode_id}",
        verification_status=verification,
        evidence_refs=(f"pixel-diff:{episode_id}",),
        lifecycle_status="CANDIDATE",
        created_mono_ns=mono_ns,
        metadata={"candidate_id": "candidate-right", "session_id": "session-a"},
    )


def test_episode_store_restores_lifecycle_across_restart(tmp_path):
    path = tmp_path / "episodes.sqlite"
    store = TeachingEpisodeStore(path)
    assert store.append(record("episode-1"), candidate_id="candidate-right").lifecycle_status == "CANDIDATE"
    assert store.append(record("episode-2", 20), candidate_id="candidate-right").lifecycle_status == "SHADOW"
    store.close()
    restored = TeachingEpisodeStore(path)
    assert restored.lifecycle.get("candidate-right").status is LifecycleStatus.SHADOW
    assert restored.append(record("episode-3", 30), candidate_id="candidate-right").lifecycle_status == "VERIFIED"
    assert len(restored.list()) == 3
    restored.close()


def test_failed_or_unconfirmed_episode_does_not_promote_lifecycle(tmp_path):
    store = TeachingEpisodeStore(tmp_path / "episodes.sqlite")
    value = store.append(record("failed", verdict="DENIED", verification="INCONCLUSIVE"), candidate_id="candidate-right")
    assert value.lifecycle_status == "CANDIDATE"
    assert store.lifecycle.get("candidate-right").evidence == ()
    store.close()


def test_episode_store_rejects_same_id_different_evidence(tmp_path):
    store = TeachingEpisodeStore(tmp_path / "episodes.sqlite")
    store.append(record("duplicate"), candidate_id="candidate-right")
    changed = record("duplicate", mono_ns=20)
    with pytest.raises(ValueError, match="different evidence"):
        store.append(changed, candidate_id="candidate-right")
    store.close()


def test_acoustic_store_blocks_path_traversal_and_detects_tampering(tmp_path):
    artifacts = AcousticEpisodeStore(tmp_path / "artifacts")
    pcm = np.ones(160, dtype=np.float32) * 0.1
    with pytest.raises(ValueError, match="episode_id"):
        artifacts.store(AudioPacket("../escape", 0, 10_000_000, pcm))
    episode = artifacts.store(AudioPacket("safe-audio", 0, 10_000_000, pcm))
    loaded = AcousticEpisodeStore.load_pcm(episode)
    assert np.allclose(loaded, pcm)
    np.save(episode.pcm_ref, np.zeros(160, dtype=np.float32))
    with pytest.raises(RuntimeError, match="hash mismatch"):
        AcousticEpisodeStore.load_pcm(episode)


def test_lifecycle_rejects_unbound_string_and_is_immutable():
    lifecycle = EvidenceLifecycle()
    with pytest.raises(TypeError, match="EvidenceRecord"):
        lifecycle.record("candidate", "forged")
    candidate = lifecycle.record("candidate", EvidenceRecord("ref-1", "episode-1", "action-1", "screen", 1))
    with pytest.raises(Exception):
        candidate.status = LifecycleStatus.VERIFIED
