import pytest

from cognitive_contracts import Action, EvidenceStatus, VerificationStatus
from environment_adapter import validate_adapter
from pixel_verifier import PixelVerifier
from screen_teaching_adapter import ScreenTeachingAdapter
from screen_teaching_sandbox import ScreenTeachingSandbox
from virtual_action_bridge import ACTION_KEY_TAP, ACTION_MOUSE_MOVE, VirtualActionBridge
from virtual_keyboard import KeyCode, VirtualKeyboard
from virtual_mouse import VirtualMouse


def make_runtime():
    sandbox = ScreenTeachingSandbox()
    bridge = VirtualActionBridge(VirtualKeyboard(), VirtualMouse(), sandbox)
    adapter = ScreenTeachingAdapter(sandbox, bridge, PixelVerifier(min_changed_fraction=0.0001))
    return sandbox, adapter


def make_action(action_id, code, parameters):
    return Action(
        action_id=action_id,
        action_code=code,
        parameters=parameters,
        environment_id="screen-teaching",
        reversible=True,
        permission_level="sandbox",
        action_space_ref="screen-teaching-v1",
    )


def test_screen_adapter_conforms_without_exposing_sandbox_state():
    _, adapter = make_runtime()
    validate_adapter(adapter)
    observation = adapter.reset()
    forbidden = {"board", "reward", "info", "agent_x", "agent_y", "target_x", "target_y"}
    assert forbidden.isdisjoint(observation.metadata)
    assert observation.source_ref.startswith("frame:sandbox-")
    assert observation.metadata["color_order"] == "BGRA"
    assert observation.values


def test_virtual_key_action_requires_fresh_pixel_evidence():
    _, adapter = make_runtime()
    adapter.reset()
    action = make_action("right", ACTION_KEY_TAP, {"key_code": KeyCode.RIGHT.value})
    provisional = adapter.execute(action)
    assert provisional.verification_status is VerificationStatus.UNVERIFIED
    verified = adapter.verify(action, provisional)
    assert verified.verification_status is VerificationStatus.VERIFIED
    assert verified.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert len(verified.evidence_refs) >= 3


def test_virtual_mouse_moves_only_rendered_pointer():
    _, adapter = make_runtime()
    adapter.reset()
    action = make_action("look-right", ACTION_MOUSE_MOVE, {"delta_x": 12.0, "delta_y": 0.0})
    provisional = adapter.execute(action)
    verified = adapter.verify(action, provisional)
    assert verified.verification_status is VerificationStatus.VERIFIED


def test_no_change_is_inconclusive_not_success():
    _, adapter = make_runtime()
    adapter.reset()
    action = make_action("zero-motion", ACTION_MOUSE_MOVE, {"delta_x": 0.0, "delta_y": 0.0})
    provisional = adapter.execute(action)
    verified = adapter.verify(action, provisional)
    assert verified.verification_status is VerificationStatus.INCONCLUSIVE
    assert verified.evidence_status is EvidenceStatus.INCONCLUSIVE


def test_adapter_blocks_invalid_virtual_key_before_sink_dispatch():
    _, adapter = make_runtime()
    adapter.reset()
    action = make_action("bad-key", ACTION_KEY_TAP, {"key_code": 999999})
    outcome = adapter.execute(action)
    assert outcome.verification_status is VerificationStatus.FAILED
    assert "supported virtual key" in outcome.reason


def test_interrupted_adapter_refuses_execution():
    _, adapter = make_runtime()
    adapter.reset()
    adapter.interrupt()
    outcome = adapter.execute(make_action("blocked", ACTION_KEY_TAP, {"key_code": KeyCode.LEFT.value}))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "interrupted"
    adapter.resume()


def test_verifier_rejects_stale_or_mismatched_frames():
    sandbox = ScreenTeachingSandbox()
    before = sandbox.capture()
    stale = before
    result = PixelVerifier().verify(before, stale)
    assert result.verified is False
    assert result.reason == "after frame is not newer"


@pytest.mark.parametrize("key", (KeyCode.LEFT, KeyCode.RIGHT, KeyCode.UP, KeyCode.DOWN))
def test_directional_virtual_keys_are_supported(key):
    _, adapter = make_runtime()
    adapter.reset()
    provisional = adapter.execute(make_action(f"key-{key.name}", ACTION_KEY_TAP, {"key_code": key.value}))
    assert provisional.verification_status is VerificationStatus.UNVERIFIED
