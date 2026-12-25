import numpy as np
import pytest

from cognitive_contracts import Action, EvidenceStatus, Outcome, VerificationStatus
from screen_teaching_contracts import AudioPacket, FramePacket
from screen_teaching_runtime import build_runtime
from virtual_action_bridge import ACTION_KEY_TAP, ACTION_MOUSE_CLICK, ACTION_MOUSE_MOVE
from virtual_keyboard import KeyCode


def action(action_id, code, parameters, **overrides):
    payload = {
        "action_id": action_id,
        "action_code": code,
        "parameters": parameters,
        "environment_id": "screen-teaching",
        "reversible": True,
        "permission_level": "sandbox",
        "action_space_ref": "screen-teaching-v1",
    }
    payload.update(overrides)
    return Action(**payload)


def test_packets_defensively_copy_and_freeze_arrays():
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    packet = FramePacket("frame-a", 0, pixels)
    evidence_ref = packet.evidence_ref
    pixels[:, :, :] = 255
    assert packet.evidence_ref == evidence_ref
    assert packet.pixels.flags.writeable is False
    with pytest.raises(ValueError):
        packet.pixels[0, 0, 0] = 1

    pcm = np.ones(160, dtype=np.float32) * 0.1
    audio = AudioPacket("audio-a", 0, 10_000_000, pcm, metadata={"source": "test"})
    pcm[:] = 0.5
    assert not np.allclose(audio.pcm, pcm)
    with pytest.raises(TypeError):
        audio.metadata["source"] = "mutated"


def test_audio_packet_rejects_timing_that_does_not_match_pcm():
    with pytest.raises(ValueError, match="PCM duration"):
        AudioPacket("invalid-duration", 0, 1, np.zeros(160, dtype=np.float32))


def test_click_has_observable_pixel_consequence(tmp_path):
    _, adapter, _ = build_runtime(tmp_path)
    adapter.reset()
    provisional = adapter.execute(action("click", ACTION_MOUSE_CLICK, {"button": "left"}))
    outcome = adapter.verify(action("click", ACTION_MOUSE_CLICK, {"button": "left"}), provisional)
    assert outcome.verification_status is VerificationStatus.VERIFIED


def test_adapter_rejects_duplicate_pending_and_forged_outcome(tmp_path):
    _, adapter, _ = build_runtime(tmp_path)
    adapter.reset()
    first = action("first", ACTION_KEY_TAP, {"key_code": KeyCode.RIGHT.value})
    provisional = adapter.execute(first)
    second = adapter.execute(action("second", ACTION_KEY_TAP, {"key_code": KeyCode.LEFT.value}))
    assert second.verification_status is VerificationStatus.FAILED
    forged = Outcome(
        outcome_id="forged", environment_id="screen-teaching", action_id="first",
        observation_after=None, verification_status=VerificationStatus.UNVERIFIED,
        evidence_status=EvidenceStatus.OBSERVED, terminal=False, reason="forged", evidence_refs=(),
    )
    result = adapter.verify(first, forged)
    assert result.verification_status is VerificationStatus.INCONCLUSIVE
    assert adapter.verify(first, provisional).verification_status is VerificationStatus.VERIFIED


@pytest.mark.parametrize(
    "bad_action",
    (
        action("wrong-ref", ACTION_MOUSE_MOVE, {"delta_x": 1, "delta_y": 0}, action_space_ref="other"),
        action("wrong-permission", ACTION_MOUSE_MOVE, {"delta_x": 1, "delta_y": 0}, permission_level="P2"),
        action("irreversible", ACTION_MOUSE_MOVE, {"delta_x": 1, "delta_y": 0}, reversible=False),
    ),
)
def test_adapter_rejects_cross_contract_actions(tmp_path, bad_action):
    _, adapter, _ = build_runtime(tmp_path)
    adapter.reset()
    assert adapter.execute(bad_action).verification_status is VerificationStatus.FAILED


def test_invalid_nonfinite_virtual_input_is_rejected_before_adapter_dispatch(tmp_path):
    _, adapter, _ = build_runtime(tmp_path)
    adapter.reset()
    with pytest.raises(ValueError, match="must be finite"):
        action("nan", ACTION_MOUSE_MOVE, {"delta_x": float("nan"), "delta_y": 0.0})
    assert adapter.execute(action("good", ACTION_MOUSE_MOVE, {"delta_x": 1, "delta_y": 0})).verification_status is VerificationStatus.UNVERIFIED


def test_reset_and_interrupt_cancel_pending_actions(tmp_path):
    _, adapter, _ = build_runtime(tmp_path)
    adapter.reset()
    pending = adapter.execute(action("pending", ACTION_KEY_TAP, {"key_code": KeyCode.RIGHT.value}))
    adapter.interrupt()
    assert adapter.verify(action("pending", ACTION_KEY_TAP, {"key_code": KeyCode.RIGHT.value}), pending).verification_status is VerificationStatus.INCONCLUSIVE
    adapter.resume()
    adapter.reset()
    fresh = adapter.execute(action("fresh", ACTION_KEY_TAP, {"key_code": KeyCode.LEFT.value}))
    assert adapter.verify(action("fresh", ACTION_KEY_TAP, {"key_code": KeyCode.LEFT.value}), fresh).verification_status is VerificationStatus.VERIFIED
