import numpy as np
import pytest

from acoustic_episode_store import AcousticEpisodeStore
from screen_teaching_contracts import AudioPacket


def test_acoustic_packets_require_16khz_frontend_contract():
    with pytest.raises(ValueError, match="16000 Hz"):
        AudioPacket("eight-k", 0, 20_000_000, np.zeros(160, dtype=np.float32), sample_rate=8000)


def test_episode_id_cannot_rebind_to_different_audio(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    pcm = np.ones(160, dtype=np.float32) * 0.1
    store.store(AudioPacket("same", 0, 10_000_000, pcm))
    with pytest.raises(ValueError, match="different immutable recording"):
        store.store(AudioPacket("same", 10_000_000, 20_000_000, pcm))


def test_manifest_tampering_fails_closed(tmp_path):
    store = AcousticEpisodeStore(tmp_path)
    pcm = np.ones(160, dtype=np.float32) * 0.1
    episode = store.store(AudioPacket("manifest", 0, 10_000_000, pcm))
    with open(episode.manifest_ref, "wb") as handle:
        handle.write(b'{}')
    with pytest.raises(RuntimeError, match="manifest"):
        store.verify(episode)
