import time

import numpy as np

from acoustic_episode_store import AcousticEpisodeStore
from mouse_pointer_tracker import MouseEvent
from multimodal_learning_runtime import MultimodalLearningRuntime
from screen_teaching_contracts import AudioPacket
from screen_teaching_sandbox import ScreenTeachingSandbox
from virtual_keyboard import KeyCode, VirtualKeyboard
from virtual_mouse import VirtualMouse


def test_runtime_persists_raw_episode_and_records_all_modalities(tmp_path):
    runtime = MultimodalLearningRuntime(AcousticEpisodeStore(tmp_path))
    sandbox = ScreenTeachingSandbox()
    before = sandbox.capture()
    runtime.record_frame(before)

    start = before.mono_ns + 1
    pcm = (0.05 * np.sin(2 * np.pi * 220 * np.arange(1600) / 16000)).astype(np.float32)
    packet = AudioPacket("voice-001", start, start + 100_000_000, pcm)
    episode, voice = runtime.record_audio(packet)
    assert episode.frame_count > 0
    assert np.allclose(AcousticEpisodeStore.load_pcm(episode), pcm)
    assert voice.raw_audio is not None
    assert runtime.last_acoustic_result is not None
    assert runtime.last_acoustic_result.spans
    assert runtime.acoustic_units.prototypes

    pointer = MouseEvent(20.0, 20.0, 1, packet.end_mono_ns / 1e9, event_type="down")
    runtime.record_user_pointer(pointer)

    keyboard = VirtualKeyboard()
    key_event = keyboard.press_key(KeyCode.RIGHT.value, timestamp=packet.end_mono_ns / 1e9 + 0.01)
    runtime.record_virtual_keyboard(key_event)

    mouse = VirtualMouse()
    mouse_event = mouse.move(4.0, 0.0, timestamp=packet.end_mono_ns / 1e9 + 0.02)
    runtime.record_virtual_mouse(mouse_event)

    after = sandbox.capture()
    runtime.record_frame(after)
    snapshot = runtime.stream.align(center_time=packet.end_mono_ns / 1e9 + 0.02, force=True)
    assert snapshot is not None
    assert snapshot.voice is not None
    assert snapshot.keyboard is key_event
    assert snapshot.agent_mouse is mouse_event
    assert snapshot.user_pointer is pointer
    assert snapshot.visual is not None


def test_runtime_rejects_non_monotonic_frames(tmp_path):
    runtime = MultimodalLearningRuntime(AcousticEpisodeStore(tmp_path))
    sandbox = ScreenTeachingSandbox()
    frame = sandbox.capture()
    runtime.record_frame(frame)
    with np.testing.assert_raises(ValueError):
        runtime.record_frame(frame)
