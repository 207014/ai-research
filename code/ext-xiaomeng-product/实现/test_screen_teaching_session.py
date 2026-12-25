from action_gate import ActionGate, UserConstraints
from cognitive_contracts import Action, VerificationStatus
from screen_teaching_runtime import build_runtime
from screen_teaching_session import ScreenTeachingSession
from teaching_episode_store import TeachingEpisodeStore
from virtual_action_bridge import ACTION_KEY_TAP
from virtual_keyboard import KeyCode


def sandbox_action(action_id="move-right"):
    return Action(
        action_id=action_id,
        action_code=ACTION_KEY_TAP,
        parameters={"key_code": KeyCode.RIGHT.value, "hold_ms": 25.0},
        environment_id="screen-teaching",
        reversible=True,
        permission_level="sandbox",
        action_space_ref="screen-teaching-v1",
    )


def test_session_binds_granted_action_to_pixel_evidence_and_store(tmp_path):
    _, adapter, runtime = build_runtime(tmp_path / "audio")
    store = TeachingEpisodeStore(tmp_path / "episodes.sqlite")
    session = ScreenTeachingSession(adapter, runtime, store, session_id="session-test")
    observation = session.start()
    receipt = session.execute(sandbox_action())
    assert observation.environment_id == "screen-teaching"
    assert receipt.authorization_verdict == "GRANTED"
    assert receipt.outcome.verification_status is VerificationStatus.VERIFIED
    assert receipt.lifecycle_status == "CANDIDATE"
    sealed = session.seal()
    assert len(sealed) == 1
    assert sealed[0].before_frame_ref != sealed[0].after_frame_ref
    assert sealed[0].verification_ref.startswith("pixel-diff:")
    store.close()


def test_session_denied_action_has_zero_dispatch_and_no_episode(tmp_path):
    _, adapter, runtime = build_runtime(tmp_path / "audio")
    store = TeachingEpisodeStore(tmp_path / "episodes.sqlite")
    gate = ActionGate(user_constraints=UserConstraints(agentic_enabled=False))
    session = ScreenTeachingSession(adapter, runtime, store, gate, session_id="session-denied")
    session.start()
    receipt = session.execute(sandbox_action())
    assert receipt.authorization_verdict == "BLOCKED"
    assert receipt.dispatch_outcome is None
    assert session.seal() == ()
    store.close()


def test_session_rejects_duplicate_action_id_before_dispatch(tmp_path):
    _, adapter, runtime = build_runtime(tmp_path / "audio")
    store = TeachingEpisodeStore(tmp_path / "episodes.sqlite")
    session = ScreenTeachingSession(adapter, runtime, store)
    session.start()
    session.execute(sandbox_action("same"))
    try:
        session.execute(sandbox_action("same"))
    except ValueError as error:
        assert "already used" in str(error)
    else:
        raise AssertionError("duplicate action_id must be rejected")
    store.close()
