"""Governed, bounded teaching sessions for the isolated screen sandbox."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from action_gate import ActionGate, ActionSpec, PermissionLevel, RiskLevel
from cognitive_contracts import Action, Observation, Outcome
from multimodal_learning_runtime import MultimodalLearningRuntime
from screen_teaching_adapter import ScreenTeachingAdapter
from teaching_episode_store import TeachingEpisodeRecord, TeachingEpisodeStore


@dataclass(frozen=True)
class TeachingStepReceipt:
    episode_id: str
    action_id: str
    authorization_verdict: str
    dispatch_outcome: Optional[Outcome]
    outcome: Optional[Outcome]
    lifecycle_status: Optional[str]


class ScreenTeachingSession:
    """Serial session binding authorization, pixel evidence, and durable records."""

    def __init__(self, adapter: ScreenTeachingAdapter, runtime: MultimodalLearningRuntime,
                 store: TeachingEpisodeStore, gate: Optional[ActionGate] = None,
                 *, session_id: Optional[str] = None, max_steps: int = 256,
                 clock_ns=time.monotonic_ns):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.adapter = adapter
        self.runtime = runtime
        self.store = store
        self.gate = gate or ActionGate()
        self.session_id = session_id or f"teach-{uuid.uuid4().hex}"
        self.max_steps = max_steps
        self._clock_ns = clock_ns
        self._started = False
        self._sealed = False
        self._steps = 0
        self._used_action_ids: set[str] = set()
        self._last_observation: Optional[Observation] = None

    def start(self) -> Observation:
        if self._sealed:
            raise RuntimeError("session is sealed")
        if self._started:
            assert self._last_observation is not None
            return self._last_observation
        self.runtime.reset()
        observation = self.adapter.reset()
        frame = self.adapter.last_frame
        assert frame is not None
        self.runtime.record_frame(frame)
        self._started = True
        self._last_observation = observation
        return observation

    def execute(self, action: Action) -> TeachingStepReceipt:
        if not self._started:
            raise RuntimeError("session must be started before execution")
        if self._sealed:
            raise RuntimeError("session is sealed")
        if self._steps >= self.max_steps:
            raise RuntimeError("session step limit reached")
        if action.action_id in self._used_action_ids:
            raise ValueError("action_id already used in this teaching session")
        self._used_action_ids.add(action.action_id)
        invalid = self._validate_action(action)
        if invalid is not None:
            return TeachingStepReceipt(self._episode_id(action), action.action_id, "LOCAL_REJECTED", None, None, None)

        authorization = self.gate.authorize_action(self._to_action_spec(action))
        if not authorization.is_executable():
            return TeachingStepReceipt(self._episode_id(action), action.action_id, authorization.verdict.value, None, None, None)

        before = self.adapter.last_frame
        assert before is not None
        provisional = self.adapter.execute(action)
        if provisional.verification_status.value != "UNVERIFIED":
            return TeachingStepReceipt(self._episode_id(action), action.action_id, authorization.verdict.value, provisional, provisional, None)

        dispatch_refs = provisional.evidence_refs
        start_ns = before.mono_ns
        self.runtime.begin_action(action.action_id, dispatch_refs, start_ns)
        outcome = self.adapter.verify(action, provisional)
        after = self.adapter.last_frame
        assert after is not None
        self.runtime.record_frame(after)
        self.runtime.settle_action(action.action_id, after.mono_ns)
        self._last_observation = outcome.observation_after or self._last_observation
        self._steps += 1

        episode_id = self._episode_id(action)
        candidate_id = self._candidate_id(action)
        verification_ref = next((ref for ref in outcome.evidence_refs if ref.startswith("pixel-diff:")), "verification:inconclusive")
        record = TeachingEpisodeRecord(
            episode_id=episode_id,
            action_id=action.action_id,
            action_code=action.action_code,
            authorization_verdict=authorization.verdict.value,
            before_frame_ref=before.evidence_ref,
            after_frame_ref=after.evidence_ref,
            verification_ref=verification_ref,
            verification_status=outcome.verification_status.value,
            evidence_refs=outcome.evidence_refs or (before.evidence_ref, after.evidence_ref),
            lifecycle_status="CANDIDATE",
            created_mono_ns=after.mono_ns,
            metadata={"session_id": self.session_id, "candidate_id": candidate_id},
        )
        persisted = self.store.append(record, candidate_id=candidate_id)
        return TeachingStepReceipt(episode_id, action.action_id, authorization.verdict.value, provisional, outcome, persisted.lifecycle_status)

    def interrupt(self) -> None:
        self.adapter.interrupt()
        self.runtime.reset()

    def resume(self) -> None:
        self.adapter.resume()

    def seal(self) -> tuple[TeachingEpisodeRecord, ...]:
        if not self._started:
            raise RuntimeError("cannot seal an unstarted session")
        self._sealed = True
        return tuple(record for record in self.store.list() if record.metadata.get("session_id") == self.session_id)

    def _validate_action(self, action: Action) -> Optional[str]:
        if action.environment_id != self.adapter.environment_id:
            return "wrong environment"
        if action.action_space_ref != self.adapter.action_space_ref:
            return "wrong action space"
        if action.permission_level != "sandbox" or not action.reversible:
            return "sandbox action contract violated"
        return None

    @staticmethod
    def _to_action_spec(action: Action) -> ActionSpec:
        kind = {0: "virtual_key_tap", 1: "virtual_mouse_move", 2: "virtual_mouse_click"}.get(action.action_code, "unknown")
        return ActionSpec(
            action_id=action.action_id,
            action_type=kind,
            parameters=action.to_dict()["parameters"],
            expected_effect={"pixel_verification": "required"},
            device_id="sandbox",
            reversible=True,
            risk_level=RiskLevel.LOW,
            permission_level=PermissionLevel.P1,
            context_signature="screen-teaching-v1",
        )

    def _episode_id(self, action: Action) -> str:
        return f"{self.session_id}:{action.action_id}"

    @staticmethod
    def _candidate_id(action: Action) -> str:
        payload = json.dumps({"code": action.action_code, "parameters": action.to_dict()["parameters"]}, sort_keys=True, separators=(",", ":"))
        return f"screen-causal-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"
