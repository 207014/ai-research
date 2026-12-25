"""Default-safe entry point for screen-only multimodal teaching.

This runtime is intentionally separate from main.py.  It starts no external ASR,
TTS, pretrained model, real desktop injector, or legacy conversation service.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from acoustic_episode_store import AcousticEpisodeStore
from cognitive_contracts import Action
from multimodal_learning_runtime import MultimodalLearningRuntime
from pixel_verifier import PixelVerifier
from screen_teaching_adapter import ScreenTeachingAdapter
from screen_teaching_sandbox import ScreenTeachingSandbox
from screen_teaching_session import ScreenTeachingSession
from teaching_episode_store import TeachingEpisodeStore
from virtual_action_bridge import ACTION_KEY_TAP, VirtualActionBridge
from virtual_keyboard import KeyCode, VirtualKeyboard
from virtual_mouse import VirtualMouse


class _MultimodalSink:
    """Forward isolated virtual events to both the sandbox and event recorder."""

    def __init__(self, sandbox: ScreenTeachingSandbox, runtime: MultimodalLearningRuntime):
        self.sandbox = sandbox
        self.runtime = runtime

    def consume_keyboard(self, event):
        self.sandbox.consume_keyboard(event)
        self.runtime.record_virtual_keyboard(event)

    def consume_mouse(self, event):
        self.sandbox.consume_mouse(event)
        self.runtime.record_virtual_mouse(event)


def build_runtime(storage_root: str | Path | None = None):
    """Build the isolated teaching stack using rendered pixels and virtual input."""
    root = Path(storage_root) if storage_root is not None else Path(tempfile.gettempdir()) / "dn-growth-screen-teaching"
    root.mkdir(parents=True, exist_ok=True)
    sandbox = ScreenTeachingSandbox()
    multimodal = MultimodalLearningRuntime(AcousticEpisodeStore(root / "audio"))
    bridge = VirtualActionBridge(
        VirtualKeyboard(), VirtualMouse(), _MultimodalSink(sandbox, multimodal)
    )
    adapter = ScreenTeachingAdapter(
        sandbox,
        bridge,
        verifier=PixelVerifier(min_changed_fraction=0.0001),
    )
    return sandbox, adapter, multimodal


def run_smoke(steps: int, storage_root: str | Path | None = None) -> dict:
    """Run bounded governed virtual actions and return persisted evidence facts."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    root = Path(storage_root) if storage_root is not None else Path(tempfile.gettempdir()) / "dn-growth-screen-teaching"
    _, adapter, multimodal = build_runtime(root)
    store = TeachingEpisodeStore(root / "teaching_episodes.sqlite")
    session = ScreenTeachingSession(adapter, multimodal, store, session_id="screen-smoke", max_steps=steps)
    observation = session.start()
    verified = 0
    inconclusive = 0
    for index in range(steps):
        action = Action(
            action_id=f"sandbox-right-{index}",
            action_code=ACTION_KEY_TAP,
            parameters={"key_code": KeyCode.RIGHT.value, "hold_ms": 25.0},
            environment_id=adapter.environment_id,
            reversible=True,
            permission_level="sandbox",
            action_space_ref=adapter.action_space_ref,
        )
        receipt = session.execute(action)
        if receipt.outcome is not None and receipt.outcome.verification_status.value == "VERIFIED":
            verified += 1
            observation = receipt.outcome.observation_after or observation
        else:
            inconclusive += 1
    persisted = session.seal()
    result = {
        "steps": steps,
        "verified": verified,
        "inconclusive": inconclusive,
        "persisted_episodes": len(persisted),
        "last_observation": observation.observation_id,
        "event_stats": multimodal.stream.get_stats(),
    }
    store.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the isolated screen teaching runtime")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--storage-root", default=None)
    args = parser.parse_args()
    print(run_smoke(args.steps, args.storage_root))


if __name__ == "__main__":
    main()
