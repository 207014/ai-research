"""A small, environment-neutral observe/act/verify cognitive loop.

The core owns scheduling, contract validation, bounded workspace updates, and
fail-closed reporting. Concrete behavior is supplied by an adapter and two
callables; this module does not know how an adapter performs its operations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Goal,
    Observation,
    Outcome,
    VerificationStatus,
)
from cognitive_workspace import CognitiveWorkspace, WorkspaceItem
from environment_adapter import EnvironmentAdapter, validate_adapter


@runtime_checkable
class ActionSelector(Protocol):
    """Select one contract action or abstain.

    Implementations receive an observation, the optional goal, and the exact
    action-code tuple exposed by the adapter. They must return an ``Action`` or
    ``None`` and must not perform an adapter operation.
    """

    def __call__(
        self,
        observation: Observation,
        goal: Optional[Goal],
        action_space: tuple[int, ...],
    ) -> Optional[Action]:
        ...


@runtime_checkable
class ActionAuthorizer(Protocol):
    """Authorize one already-selected action without executing it."""

    def __call__(
        self,
        action: Action,
        observation: Observation,
        goal: Optional[Goal],
    ) -> bool:
        ...


@dataclass(frozen=True)
class Decision:
    """The action decision made for one observation."""

    decision_id: str
    observation_id: str
    action: Optional[Action]
    confidence: float
    reason: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "observation_id": self.observation_id,
            "action": self.action.to_dict() if self.action is not None else None,
            "confidence": self.confidence,
            "reason": self.reason,
            "status": self.status,
        }


@dataclass(frozen=True)
class CycleReport:
    """The result of one scheduled cycle."""

    cycle_id: str
    observation_id: str
    decision: Decision
    outcome: Optional[Outcome]
    learned: bool
    audit: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "observation_id": self.observation_id,
            "decision": self.decision.to_dict(),
            "outcome": self.outcome.to_dict() if self.outcome is not None else None,
            "learned": self.learned,
            "audit": [dict(record) for record in self.audit],
        }


def _stable_id(prefix: str, value: Any) -> str:
    """Create a deterministic identifier from JSON-compatible metadata."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(encoded).hexdigest()[:20]}"


_AUDIT_METADATA_FIELDS = frozenset((
    "action_code",
    "action_id",
    "environment_id",
    "environment_version",
    "error_type",
    "evidence_status",
    "goal_id",
    "item_kind",
    "observation_id",
    "observe_error_type",
    "outcome_id",
    "reason_code",
    "reset_error_type",
    "reset_used",
))


class AgentCore:
    """Environment-neutral minimum cognitive cycle.

    ``action_selector`` has the signature ``(observation, goal, action_space) ->
    Action | None``. ``authorizer`` has the signature ``(action, observation,
    goal) -> bool``. An executable cycle requires both callables to be
    explicitly injected. Missing decision authority always abstains or blocks
    before ``adapter.execute``.
    """

    _INJECTED_CONFIDENCE = 0.50

    def __init__(
        self,
        adapter: EnvironmentAdapter,
        workspace: CognitiveWorkspace,
        *,
        action_selector: Optional[ActionSelector] = None,
        authorizer: Optional[ActionAuthorizer] = None,
        max_cycles: int = 1,
    ) -> None:
        # Construction only performs structural validation. Operational
        # adapter methods are never called by validate_adapter.
        validate_adapter(adapter)
        if not isinstance(workspace, CognitiveWorkspace):
            raise TypeError("workspace must be a CognitiveWorkspace")
        if isinstance(max_cycles, bool) or not isinstance(max_cycles, int):
            raise TypeError("max_cycles must be an int")
        if max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        if action_selector is not None and not callable(action_selector):
            raise TypeError("action_selector must be callable or None")
        if authorizer is not None and not callable(authorizer):
            raise TypeError("authorizer must be callable or None")

        self._adapter = adapter
        self._workspace = workspace
        self._action_selector = action_selector
        self._authorizer = authorizer
        self._max_cycles = max_cycles
        self._cycle_count = 0
        self._interrupted = False
        self._current_observation: Optional[Observation] = None
        self._logical_clock = 0

    @property
    def adapter(self) -> EnvironmentAdapter:
        return self._adapter

    @property
    def workspace(self) -> CognitiveWorkspace:
        return self._workspace

    @property
    def max_cycles(self) -> int:
        return self._max_cycles

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    @staticmethod
    def _error_type(error: BaseException) -> str:
        return type(error).__name__

    def _next_stamp(self) -> int:
        self._logical_clock += 1
        return self._logical_clock

    def _fallback_observation(self, operation: str, error_type: str) -> Observation:
        return Observation(
            observation_id=_stable_id(
                "observation",
                {
                    "operation": operation,
                    "error_type": error_type,
                    "cycle_count": self._cycle_count,
                },
            ),
            environment_id=self._adapter.environment_id,
            environment_version=self._adapter.environment_version,
            values=(),
            metadata={"status": "INCONCLUSIVE", "error_type": error_type},
            evidence_status=EvidenceStatus.INCONCLUSIVE,
        )

    def _validate_observation(self, value: object) -> Observation:
        if not isinstance(value, Observation):
            raise TypeError("adapter observation must be an Observation")
        if value.environment_id != self._adapter.environment_id:
            raise ValueError("observation environment_id mismatch")
        if value.environment_version != self._adapter.environment_version:
            raise ValueError("observation environment_version mismatch")
        return value

    def _put_item(
        self,
        item_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        confidence: float,
    ) -> bool:
        stamp = self._next_stamp()
        item = WorkspaceItem(
            item_id=item_id,
            kind=kind,
            payload=payload,
            activation=1.0,
            confidence=confidence,
            source_ref="agent-core",
            created_mono_ns=stamp,
            last_activated_mono_ns=stamp,
        )
        retained = self._workspace.put(item)
        if retained:
            self._workspace.activate(item_id, amount=0.25, now_mono_ns=self._next_stamp())
        return retained

    def _record_observation(self, observation: Observation) -> tuple[bool, Optional[str]]:
        try:
            return (
                self._put_item(
                    observation.observation_id,
                    "observation",
                    observation.to_dict(),
                    confidence=0.75,
                ),
                None,
            )
        except Exception as error:
            return False, self._error_type(error)

    def _record_contract(
        self,
        item_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        confidence: float = 0.50,
    ) -> tuple[bool, Optional[str]]:
        try:
            return self._put_item(item_id, kind, payload, confidence=confidence), None
        except Exception as error:
            return False, self._error_type(error)

    def _record_audit(self, cycle_id: str, audit: tuple[dict[str, Any], ...]) -> None:
        self._record_contract(
            _stable_id("audit", {"cycle_id": cycle_id}),
            "audit",
            {"cycle_id": cycle_id, "records": [dict(entry) for entry in audit]},
            confidence=0.25,
        )

    def _observe_for_cycle(
        self,
    ) -> tuple[Observation, Optional[str], bool, bool, Optional[str]]:
        try:
            observation = self._validate_observation(self._adapter.observe())
            self._current_observation = observation
            return observation, None, False, True, None
        except Exception as observe_error:
            observe_type = self._error_type(observe_error)
            # Reset is attempted only when observation acquisition failed.
            try:
                observation = self._validate_observation(self._adapter.reset())
                self._current_observation = observation
                return observation, observe_type, True, True, None
            except Exception as reset_error:
                reset_type = self._error_type(reset_error)
                observation = self._fallback_observation("observe", reset_type)
                self._current_observation = observation
                return observation, observe_type, True, False, reset_type

    def _make_decision(
        self,
        observation_id: str,
        action: Optional[Action],
        confidence: float,
        reason: str,
        status: str,
    ) -> Decision:
        decision_id = _stable_id(
            "decision",
            {
                "observation_id": observation_id,
                "action": action.to_dict() if action is not None else None,
                "confidence": confidence,
                "reason": reason,
                "status": status,
            },
        )
        return Decision(
            decision_id=decision_id,
            observation_id=observation_id,
            action=action,
            confidence=confidence,
            reason=reason,
            status=status,
        )

    def _cycle_id(self, observation_id: str, decision_id: str) -> str:
        return _stable_id(
            "cycle",
            {
                "cycle_number": self._cycle_count,
                "observation_id": observation_id,
                "decision_id": decision_id,
            },
        )

    @staticmethod
    def _audit(stage: str, status: str, **metadata: Any) -> dict[str, Any]:
        """Record only whitelisted scalar metadata, never contract payloads."""
        record: dict[str, Any] = {"stage": stage, "status": status}
        for key, value in metadata.items():
            if (
                key in _AUDIT_METADATA_FIELDS
                and (isinstance(value, (str, int, float, bool)) or value is None)
            ):
                record[key] = value
        return record

    def _inconclusive_outcome(self, action: Action, reason: str) -> Outcome:
        return Outcome(
            outcome_id=_stable_id(
                "outcome",
                {"action_id": action.action_id, "reason": reason},
            ),
            environment_id=self._adapter.environment_id,
            action_id=action.action_id,
            observation_after=None,
            verification_status=VerificationStatus.INCONCLUSIVE,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=False,
            reason=reason,
            evidence_refs=(),
        )

    def _valid_final_outcome(self, action: Action, outcome: Outcome) -> bool:
        """Validate outcome identity and the contract evidence for VERIFIED."""
        if not isinstance(outcome, Outcome):
            return False
        if outcome.environment_id != self._adapter.environment_id:
            return False
        if outcome.action_id != action.action_id:
            return False
        after = outcome.observation_after
        if after is not None:
            if not isinstance(after, Observation):
                return False
            if after.environment_id != self._adapter.environment_id:
                return False
            if after.environment_version != self._adapter.environment_version:
                return False
        if not isinstance(outcome.verification_status, VerificationStatus):
            return False
        if not isinstance(outcome.evidence_status, EvidenceStatus):
            return False
        if not isinstance(outcome.evidence_refs, tuple) or any(
            not isinstance(reference, str) or not reference.strip()
            for reference in outcome.evidence_refs
        ):
            return False
        if outcome.verification_status is VerificationStatus.VERIFIED:
            return (
                after is not None
                and outcome.evidence_status
                in (EvidenceStatus.ACTION_VERIFIED, EvidenceStatus.TOOL_VERIFIED)
                and bool(outcome.evidence_refs)
            )
        return True

    def _blocked_report(self, reason: str) -> CycleReport:
        observation = self._current_observation
        if observation is None:
            observation = self._fallback_observation("schedule", "NotReady")
            self._current_observation = observation
        decision = self._make_decision(
            observation.observation_id,
            None,
            0.0,
            reason,
            "ABSTAINED",
        )
        cycle_id = self._cycle_id(observation.observation_id, decision.decision_id)
        audit = (
            self._audit("observe", "SKIPPED", reason_code=reason),
            self._audit("activate", "SKIPPED", reason_code=reason),
            self._audit("predict", "SKIPPED", reason_code=reason),
            self._audit("selector", "ABSTAINED", reason_code=reason),
            self._audit("authorization", "SKIPPED", reason_code=reason),
            self._audit("execute", "SKIPPED", reason_code=reason),
            self._audit("verify", "SKIPPED", reason_code=reason),
            self._audit("settle", "SKIPPED", reason_code=reason),
            self._audit("learn", "SUPPRESSED", reason_code=reason),
        )
        self._record_audit(cycle_id, audit)
        return CycleReport(cycle_id, observation.observation_id, decision, None, False, audit)

    def _complete_report(
        self,
        observation: Observation,
        decision: Decision,
        outcome: Optional[Outcome],
        learned: bool,
        audit_records: list[dict[str, Any]],
    ) -> CycleReport:
        cycle_id = self._cycle_id(observation.observation_id, decision.decision_id)
        audit = tuple(audit_records)
        self._record_audit(cycle_id, audit)
        return CycleReport(
            cycle_id=cycle_id,
            observation_id=observation.observation_id,
            decision=decision,
            outcome=outcome,
            learned=learned,
            audit=audit,
        )

    def _interrupted_before_execute_report(
        self,
        observation: Observation,
        action: Action,
        confidence: float,
        audit_records: list[dict[str, Any]],
    ) -> CycleReport:
        """Stop at the local boundary before the adapter execute call."""
        audit_records.extend(
            (
                self._audit("execute", "SKIPPED", reason_code="interrupted"),
                self._audit("verify", "SKIPPED", reason_code="interrupted"),
                self._audit("settle", "SKIPPED", reason_code="interrupted"),
                self._audit("learn", "SUPPRESSED", reason_code="interrupted"),
            )
        )
        decision = self._make_decision(
            observation.observation_id,
            action,
            confidence,
            "interrupted",
            "ABSTAINED",
        )
        return self._complete_report(observation, decision, None, False, audit_records)

    def reset(self) -> Observation:
        """Reset the adapter and scheduler, returning a validated observation."""
        self._cycle_count = 0
        self._interrupted = False
        try:
            observation = self._validate_observation(self._adapter.reset())
        except Exception as error:
            observation = self._fallback_observation("reset", self._error_type(error))
        self._current_observation = observation
        self._record_observation(observation)
        return observation

    def cycle(self, goal: Optional[Goal] = None) -> CycleReport:
        """Run exactly one observe/select/authorize/execute/verify cycle."""
        if self._interrupted:
            return self._blocked_report("interrupted")
        if self._cycle_count >= self._max_cycles:
            return self._blocked_report("max_cycles_reached")
        if goal is not None and not isinstance(goal, Goal):
            return self._blocked_report("invalid_goal")

        self._cycle_count += 1
        observation, observe_error, reset_used, observation_ready, reset_error = (
            self._observe_for_cycle()
        )
        audit_records: list[dict[str, Any]] = []
        observation_retained, workspace_error = self._record_observation(observation)
        audit_records.append(
            self._audit(
                "observe",
                (
                    "OK"
                    if observe_error is None
                    else "RECOVERED" if observation_ready else "ERROR"
                ),
                observation_id=observation.observation_id,
                environment_id=observation.environment_id,
                environment_version=observation.environment_version,
                goal_id=goal.goal_id if goal is not None else None,
                reset_used=reset_used,
                observe_error_type=observe_error,
                reset_error_type=reset_error,
            )
        )
        audit_records.append(
            self._audit(
                "activate",
                "RETAINED" if observation_retained else "NOT_RETAINED",
                item_kind="observation",
                error_type=workspace_error,
            )
        )

        if not observation_ready:
            decision = self._make_decision(
                observation.observation_id,
                None,
                0.0,
                "observation_unavailable",
                "ABSTAINED",
            )
            audit_records.extend(
                (
                    self._audit(
                        "predict",
                        "SKIPPED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "selector",
                        "ABSTAINED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "authorization",
                        "SKIPPED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "execute",
                        "SKIPPED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "verify",
                        "SKIPPED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "settle",
                        "SKIPPED",
                        reason_code="observation_unavailable",
                    ),
                    self._audit(
                        "learn",
                        "SUPPRESSED",
                        reason_code="observation_unavailable",
                    ),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        if self._action_selector is None:
            decision = self._make_decision(
                observation.observation_id,
                None,
                0.0,
                "missing_selector",
                "ABSTAINED",
            )
            audit_records.extend(
                (
                    self._audit("predict", "SKIPPED", reason_code="missing_selector"),
                    self._audit(
                        "selector",
                        "ABSTAINED",
                        reason_code="missing_selector",
                    ),
                    self._audit(
                        "authorization",
                        "SKIPPED",
                        reason_code="missing_selector",
                    ),
                    self._audit(
                        "execute",
                        "SKIPPED",
                        reason_code="missing_selector",
                    ),
                    self._audit(
                        "verify",
                        "SKIPPED",
                        reason_code="missing_selector",
                    ),
                    self._audit(
                        "settle",
                        "SKIPPED",
                        reason_code="missing_selector",
                    ),
                    self._audit(
                        "learn",
                        "SUPPRESSED",
                        reason_code="missing_selector",
                    ),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        audit_records.append(self._audit("predict", "READY"))
        try:
            action = self._action_selector(
                observation,
                goal,
                self._adapter.action_space,
            )
            if action is not None and not isinstance(action, Action):
                raise TypeError("selector must return Action or None")
        except Exception as error:
            decision = self._make_decision(
                observation.observation_id,
                None,
                0.0,
                "selector_error",
                "ABSTAINED",
            )
            audit_records.append(
                self._audit("selector", "ERROR", error_type=self._error_type(error))
            )
            audit_records.extend(
                (
                    self._audit("authorization", "SKIPPED", reason_code="selector_error"),
                    self._audit("execute", "SKIPPED", reason_code="selector_error"),
                    self._audit("verify", "SKIPPED", reason_code="selector_error"),
                    self._audit("settle", "SKIPPED", reason_code="selector_error"),
                    self._audit("learn", "SUPPRESSED", reason_code="selector_error"),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        if action is None:
            decision = self._make_decision(
                observation.observation_id,
                None,
                0.0,
                "selector_abstained",
                "ABSTAINED",
            )
            audit_records.extend(
                (
                    self._audit("selector", "ABSTAINED"),
                    self._audit("authorization", "SKIPPED", reason_code="no_action"),
                    self._audit("execute", "SKIPPED", reason_code="no_action"),
                    self._audit("verify", "SKIPPED", reason_code="no_action"),
                    self._audit("settle", "SKIPPED", reason_code="no_action"),
                    self._audit("learn", "SUPPRESSED", reason_code="no_action"),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        confidence = self._INJECTED_CONFIDENCE
        action_recorded, action_workspace_error = self._record_contract(
            action.action_id,
            "action",
            action.to_dict(),
            confidence=confidence,
        )
        audit_records.append(
            self._audit(
                "selector",
                "SELECTED",
                action_id=action.action_id,
                action_code=action.action_code,
            )
        )
        audit_records.append(
            self._audit(
                "activate",
                "RETAINED" if action_recorded else "NOT_RETAINED",
                item_kind="action",
                error_type=action_workspace_error,
            )
        )

        action_is_valid = (
            action.environment_id == self._adapter.environment_id
            and action.action_code in self._adapter.action_space
        )
        if not action_is_valid:
            decision = self._make_decision(
                observation.observation_id,
                action,
                confidence,
                "action_outside_adapter_contract",
                "BLOCKED",
            )
            audit_records.extend(
                (
                    self._audit(
                        "authorization",
                        "SKIPPED",
                        reason_code="invalid_action",
                    ),
                    self._audit("execute", "SKIPPED", reason_code="invalid_action"),
                    self._audit("verify", "SKIPPED", reason_code="invalid_action"),
                    self._audit("settle", "SKIPPED", reason_code="invalid_action"),
                    self._audit("learn", "SUPPRESSED", reason_code="invalid_action"),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        if self._authorizer is None:
            decision = self._make_decision(
                observation.observation_id,
                action,
                confidence,
                "missing_authorizer",
                "BLOCKED",
            )
            audit_records.extend(
                (
                    self._audit(
                        "authorization",
                        "SKIPPED",
                        reason_code="missing_authorizer",
                    ),
                    self._audit(
                        "execute",
                        "SKIPPED",
                        reason_code="missing_authorizer",
                    ),
                    self._audit(
                        "verify",
                        "SKIPPED",
                        reason_code="missing_authorizer",
                    ),
                    self._audit(
                        "settle",
                        "SKIPPED",
                        reason_code="missing_authorizer",
                    ),
                    self._audit(
                        "learn",
                        "SUPPRESSED",
                        reason_code="missing_authorizer",
                    ),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        try:
            authorized = self._authorizer(action, observation, goal)
            if not isinstance(authorized, bool):
                raise TypeError("authorizer must return bool")
        except Exception as error:
            decision = self._make_decision(
                observation.observation_id,
                action,
                confidence,
                "authorization_error",
                "BLOCKED",
            )
            audit_records.extend(
                (
                    self._audit(
                        "authorization",
                        "ERROR",
                        error_type=self._error_type(error),
                    ),
                    self._audit("execute", "SKIPPED", reason_code="authorization_error"),
                    self._audit("verify", "SKIPPED", reason_code="authorization_error"),
                    self._audit("settle", "SKIPPED", reason_code="authorization_error"),
                    self._audit("learn", "SUPPRESSED", reason_code="authorization_error"),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        if not authorized:
            decision = self._make_decision(
                observation.observation_id,
                action,
                confidence,
                "authorization_rejected",
                "BLOCKED",
            )
            audit_records.extend(
                (
                    self._audit("authorization", "REJECTED"),
                    self._audit(
                        "execute",
                        "SKIPPED",
                        reason_code="authorization_rejected",
                    ),
                    self._audit(
                        "verify",
                        "SKIPPED",
                        reason_code="authorization_rejected",
                    ),
                    self._audit("settle", "SKIPPED", reason_code="authorization_rejected"),
                    self._audit("learn", "SUPPRESSED", reason_code="authorization_rejected"),
                )
            )
            return self._complete_report(observation, decision, None, False, audit_records)

        decision = self._make_decision(
            observation.observation_id,
            action,
            confidence,
            "action_authorized",
            "SELECTED",
        )
        audit_records.append(self._audit("authorization", "AUTHORIZED"))

        # Interrupts can arrive during selection or authorization. Check again
        # immediately before the adapter boundary; this cannot make adapter
        # internals atomic, but prevents a locally observed interruption here.
        if self._interrupted:
            return self._interrupted_before_execute_report(
                observation,
                action,
                confidence,
                audit_records,
            )

        try:
            if self._interrupted:
                return self._interrupted_before_execute_report(
                    observation,
                    action,
                    confidence,
                    audit_records,
                )
            executed = self._adapter.execute(action)
            if not isinstance(executed, Outcome):
                raise TypeError("adapter execute must return an Outcome")
            if not self._valid_final_outcome(action, executed):
                raise ValueError("adapter execute outcome violates contract")
        except Exception as error:
            outcome = self._inconclusive_outcome(action, "execute_error")
            audit_records.extend(
                (
                    self._audit("execute", "ERROR", error_type=self._error_type(error)),
                    self._audit("verify", "SKIPPED", reason_code="execute_error"),
                )
            )
            retained, workspace_error = self._record_contract(
                outcome.outcome_id,
                "outcome",
                outcome.to_dict(),
                confidence=0.0,
            )
            audit_records.extend(
                (
                    self._audit(
                        "settle",
                        "RECORDED" if retained else "NOT_RETAINED",
                        item_kind="outcome",
                        error_type=workspace_error,
                    ),
                    self._audit("learn", "SUPPRESSED", reason_code="execute_error"),
                )
            )
            return self._complete_report(observation, decision, outcome, False, audit_records)

        audit_records.append(self._audit("execute", "EXECUTED", outcome_id=executed.outcome_id))
        execution_contract_valid = self._valid_final_outcome(action, executed)
        try:
            verified = self._adapter.verify(action, executed)
            if not isinstance(verified, Outcome):
                raise TypeError("adapter verify must return an Outcome")
            if not execution_contract_valid or not self._valid_final_outcome(action, verified):
                final_outcome = self._inconclusive_outcome(
                    action,
                    "verification_contract_mismatch",
                )
                verify_status = "INCONCLUSIVE"
            elif verified.verification_status is VerificationStatus.UNVERIFIED:
                final_outcome = self._inconclusive_outcome(
                    action,
                    "verification_unverified",
                )
                verify_status = "INCONCLUSIVE"
            else:
                final_outcome = verified
                verify_status = verified.verification_status.value
        except Exception as error:
            final_outcome = self._inconclusive_outcome(action, "verification_error")
            verify_status = "INCONCLUSIVE"
            audit_records.append(
                self._audit("verify", "ERROR", error_type=self._error_type(error))
            )
        else:
            audit_records.append(
                self._audit(
                    "verify",
                    verify_status,
                    outcome_id=final_outcome.outcome_id,
                    evidence_status=final_outcome.evidence_status.value,
                )
            )

        learned = (
            final_outcome.verification_status is VerificationStatus.VERIFIED
            and final_outcome.evidence_status
            in (EvidenceStatus.ACTION_VERIFIED, EvidenceStatus.TOOL_VERIFIED)
            and final_outcome.terminal is True
            and self._valid_final_outcome(action, final_outcome)
        )
        retained, workspace_error = self._record_contract(
            final_outcome.outcome_id,
            "outcome",
            final_outcome.to_dict(),
            confidence=1.0 if learned else 0.25,
        )
        audit_records.append(
            self._audit(
                "settle",
                "RECORDED" if retained else "NOT_RETAINED",
                item_kind="outcome",
                error_type=workspace_error,
            )
        )
        audit_records.append(
            self._audit(
                "learn",
                "LEARNED" if learned else "SUPPRESSED",
                reason_code=(
                    "verified_action"
                    if learned
                    else (
                        "nonterminal_verified"
                        if (
                            final_outcome.verification_status
                            is VerificationStatus.VERIFIED
                            and final_outcome.terminal is not True
                        )
                        else "fail_closed"
                    )
                ),
            )
        )
        return self._complete_report(
            observation,
            decision,
            final_outcome,
            learned,
            audit_records,
        )

    def run(
        self,
        cycles: int,
        goal: Optional[Goal] = None,
    ) -> tuple[CycleReport, ...]:
        """Run a finite number of cycles, rejecting invalid counts safely."""
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 0:
            return ()
        if goal is not None and not isinstance(goal, Goal):
            return ()
        remaining = self._max_cycles - self._cycle_count
        if cycles > remaining or self._interrupted:
            return ()
        return tuple(self.cycle(goal) for _ in range(cycles))

    def interrupt(self) -> None:
        """Stop scheduling and ensure subsequent cycles cannot execute."""
        self._interrupted = True
        try:
            self._adapter.interrupt()
        except Exception:
            pass

    def resume(self) -> bool:
        """Resume scheduling only after the adapter confirms its resume call."""
        try:
            self._adapter.resume()
        except Exception:
            return False
        self._interrupted = False
        return True


__all__ = [
    "ActionSelector",
    "ActionAuthorizer",
    "Decision",
    "CycleReport",
    "AgentCore",
]
