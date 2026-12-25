"""Task-driven agent that learns from experience.

This module wires task_understanding, AgentCore, file_environment_adapter, and
governance_orchestrator into a complete cognitive loop: parse task → run cycles
→ learn skills → build capability evidence.

Key principle: The agent does not specialize for file tasks. Task understanding
converts natural language into Goal contracts, and the unified AgentCore +
governance layer drives execution, verification, and learning across any adapter.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

from action_gate import (ActionGate, ActionSpec, AuthorizationResult,
                         PermissionLevel, RiskLevel)
from agent_core import ActionSelector, AgentCore, CycleReport
from body_outcome import BodyOutcome, ExecutionReceipt, ExecutionStatus, TerminalReason, VerificationResult
from capability_evidence import CapabilityEvidenceStore
from cognitive_contracts import Action, Goal, Observation
from cognitive_workspace import CognitiveWorkspace
from file_environment_adapter import FileEnvironmentAdapter
from goal_runtime import GoalRuntime
from governance_orchestrator import GoalActionBinding, GovernanceOrchestrator
from recovery_policy import RecoveryPolicy
from skill_lifecycle import SkillLifecycleRegistry
from task_understanding import StepAction, Task, TaskParser, TaskStep
from p1_ledger_core import OutcomeFact, PredictionLifecycleLedger
from dn_memory_consumer import LedgerBoundMemoryConsumer, MemoryDecisionRequest


def _stable_id(prefix: str, data: dict[str, Any]) -> str:
    """Deterministic ID from prefix and data."""
    serialized = json.dumps(data, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:16]}"


def _file_hash(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class TaskExecutionReport:
    """Complete report for one task execution."""

    task_id: str
    task_type: str
    success: bool
    goal_id: str
    cycles_run: int
    skills_learned: int
    capabilities_gained: int
    audit: tuple[dict[str, Any], ...]
    reason: str
    prediction_id: Optional[str] = None
    ledger_sequence: Optional[int] = None
    body_outcome: Optional[dict[str, Any]] = None
    memory_decision: Optional[dict[str, Any]] = None
    request_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "success": self.success,
            "goal_id": self.goal_id,
            "cycles_run": self.cycles_run,
            "skills_learned": self.skills_learned,
            "capabilities_gained": self.capabilities_gained,
            "audit": list(self.audit),
            "reason": self.reason,
            "prediction_id": self.prediction_id,
            "ledger_sequence": self.ledger_sequence,
            "body_outcome": self.body_outcome,
            "memory_decision": self.memory_decision,
            "request_id": self.request_id,
        }


class SimpleTaskActionSelector:
    """Deterministic action selector that maps TaskStep to file actions.

    This is intentionally minimal: it translates one step into one Action
    contract without strategic planning. Goal decomposition and skill matching
    belong in the governance layer.
    """

    def __init__(self, step: TaskStep, adapter: FileEnvironmentAdapter) -> None:
        self._step = step
        self._adapter = adapter

    def __call__(
        self,
        observation: Observation,
        goal: Optional[Goal],
        action_space: tuple[int, ...],
    ) -> Optional[Action]:
        """Select action based on current step."""
        # Map step action to file adapter action code
        action_map = {
            StepAction.STEP_READ: FileEnvironmentAdapter.READ,
            StepAction.STEP_WRITE: FileEnvironmentAdapter.WRITE,
            StepAction.STEP_DELETE: FileEnvironmentAdapter.DELETE,
            StepAction.STEP_LIST: FileEnvironmentAdapter.LIST,
        }

        code = action_map.get(self._step.action)
        if code is None or code not in action_space:
            return None

        # Build action from step parameters
        action_id = _stable_id("action", {"step_id": self._step.step_id})
        return Action(
            action_id=action_id,
            action_code=code,
            parameters=dict(self._step.params),
            environment_id=self._adapter.environment_id,
            reversible=(self._step.action != StepAction.STEP_DELETE),
            permission_level="task",
            action_space_ref=self._adapter.action_space_ref,
        )


def _action_spec(action: Action, prediction_id: Optional[str] = None,
                 context_signature: Optional[str] = None) -> ActionSpec:
    return ActionSpec(
        action_id=action.action_id,
        action_type=f"file_action:{action.action_code}",
        parameters=dict(action.parameters),
        expected_effect={"environment_id": action.environment_id},
        prediction_id=prediction_id,
        target_entity=action.environment_id,
        reversible=action.reversible,
        risk_level=RiskLevel.LOW if action.reversible else RiskLevel.HIGH,
        permission_level=PermissionLevel.P1 if action.reversible else PermissionLevel.P2,
        context_signature=context_signature,
    )


class ActionGateAuthorizer:
    """Bind AgentCore actions to the real ActionGate authorization contract."""

    def __init__(self, gate: ActionGate, *, prediction_id: Optional[str] = None,
                 confirmation_ref: Optional[str] = None):
        self.gate = gate
        self.prediction_id = prediction_id
        self.confirmation_ref = confirmation_ref
        self.last_result: Optional[AuthorizationResult] = None
        self.last_action: Optional[Action] = None

    def __call__(self, action: Action, observation: Observation,
                 goal: Optional[Goal]) -> bool:
        self.last_action = action
        spec = _action_spec(action, self.prediction_id, observation.observation_id)
        self.last_result = self.gate.authorize_action(
            spec, confirmation_ref=self.confirmation_ref,
            context_signature=observation.observation_id,
        )
        return self.last_result.is_executable()


# Compatibility name retained for callers, but authorization is no longer unconditional.
SimpleAuthorizer = ActionGateAuthorizer


class TaskAgent:
    """A learning agent that executes parsed tasks and builds skills.

    This is the "活着的数字生命" entry point: it receives a natural-language
    task, breaks it into goals, runs AgentCore cycles, and uses the governance
    orchestrator to learn from outcomes.
    """

    def __init__(
        self,
        adapter: FileEnvironmentAdapter,
        *,
        workdir: Optional[str] = None,
        ledger_dir: Optional[str] = None,
        ledger_id: Optional[str] = None,
    ) -> None:
        """Initialize agent with file environment adapter."""
        if workdir is not None:
            raise NotImplementedError("workdir override not yet supported")

        self._adapter = adapter
        self._parser = TaskParser()
        self._ledger_dir = Path(ledger_dir) if ledger_dir is not None else None
        self._ledger_checkpoint = None if self._ledger_dir is None else self._ledger_dir / "p1_ledger.json"
        self._ledger_wal = None if self._ledger_dir is None else self._ledger_dir / "p1_ledger.wal"
        self._ledger_anchor = None if self._ledger_dir is None else self._ledger_dir / "p1_ledger.anchor"
        if self._ledger_dir is None:
            self._ledger = PredictionLifecycleLedger(
                state_dim=4, n_actions=max(adapter.action_space) + 1,
                generation_id="task-agent-runtime", environment_id=adapter.environment_id,
                runtime_verifier=adapter.validate_runtime_evidence,
            )
        elif self._ledger_checkpoint is not None and self._ledger_checkpoint.is_file():
            self._ledger = PredictionLifecycleLedger.load_checkpoint(
                self._ledger_checkpoint, durable_wal_path=self._ledger_wal,
                durable_trust_anchor_path=self._ledger_anchor,
                runtime_verifier=adapter.validate_runtime_evidence,
            )
        else:
            self._ledger_dir.mkdir(parents=True, exist_ok=True)
            self._ledger = PredictionLifecycleLedger(
                state_dim=4, n_actions=max(adapter.action_space) + 1,
                generation_id="task-agent-runtime", environment_id=adapter.environment_id,
                ledger_id=ledger_id or _stable_id("ledger", {"environment": adapter.environment_id}),
                durable_wal_path=self._ledger_wal,
                durable_trust_anchor_path=self._ledger_anchor,
                runtime_verifier=adapter.validate_runtime_evidence,
            )

        self._action_gate = ActionGate()
        self._last_authorizer: Optional[ActionGateAuthorizer] = None
        self._last_prediction = None
        self._last_selected_action = None
        self._memory_snapshot = None if self._ledger_dir is None else self._ledger_dir / "memory.json"
        self._memory_manifest = None if self._ledger_dir is None else self._ledger_dir / "runtime_manifest.json"
        self._inflight_path = None if self._ledger_dir is None else self._ledger_dir / "inflight.json"
        self._last_memory_decision = None
        try:
            manifest = None
            if self._ledger_dir is not None and self._memory_snapshot is not None \
                    and self._memory_snapshot.is_file() \
                    and (self._ledger_checkpoint is None or not self._ledger_checkpoint.is_file()):
                raise RuntimeError("durable runtime state is incomplete")
            if self._ledger_checkpoint is not None and self._ledger_checkpoint.is_file():
                if self._memory_snapshot is None or not self._memory_snapshot.is_file() \
                        or self._memory_manifest is None or not self._memory_manifest.is_file():
                    raise RuntimeError("durable runtime state is incomplete")
                manifest = json.loads(self._memory_manifest.read_text(encoding="utf-8"))
                if (not isinstance(manifest, dict)
                        or manifest.get("schema") != "task-agent-runtime-manifest-v1"
                        or manifest.get("ledger_id") != self._ledger.ledger_id
                        or manifest.get("environment_id") != self._adapter.environment_id
                        or manifest.get("environment_version") != self._adapter.environment_version
                        or manifest.get("ledger_checkpoint_sha256") != _file_hash(self._ledger_checkpoint)
                        or manifest.get("memory_snapshot_sha256") != _file_hash(self._memory_snapshot)):
                    raise RuntimeError("durable runtime manifest mismatch")
            if self._memory_snapshot is not None and self._memory_snapshot.is_file():
                raw_memory = json.loads(self._memory_snapshot.read_text(encoding="utf-8"))
                self._memory = LedgerBoundMemoryConsumer.from_dict(raw_memory)
                if self._memory.ledger_id != self._ledger.ledger_id:
                    raise RuntimeError("memory and ledger identity mismatch")
                self._memory.synchronize_durable(self._ledger)
                if (manifest.get("ledger_sequence") != self._ledger.ledger_state.ledger_sequence
                        or manifest.get("memory_ledger_head") != self._memory.ledger_head
                        or manifest.get("memory_revision") != self._memory.revision):
                    raise RuntimeError("durable runtime state heads do not match manifest")
            else:
                self._memory = LedgerBoundMemoryConsumer(ledger_id=self._ledger.ledger_id)
            completed = {} if manifest is None else manifest.get("completed_requests", {})
            if not isinstance(completed, dict) or any(
                    not isinstance(key, str) or not isinstance(value, dict)
                    for key, value in completed.items()):
                raise RuntimeError("durable completed request state is invalid")
            self._completed_requests = completed
            if self._inflight_path is not None and self._inflight_path.is_file():
                inflight = json.loads(self._inflight_path.read_text(encoding="utf-8"))
                if not isinstance(inflight, dict) or set(inflight) != {
                        "schema", "request_id", "task_id", "action_id",
                        "prediction_id", "ledger_sequence"}:
                    raise RuntimeError("durable inflight record is invalid")
                completed_record = self._completed_requests.get(inflight["request_id"])
                if (completed_record is not None
                        and completed_record.get("task_id") == inflight["task_id"]
                        and completed_record.get("prediction_id") == inflight["prediction_id"]
                        and completed_record.get("action_id") == inflight["action_id"]):
                    self._inflight_path.unlink()
                else:
                    raise RuntimeError("durable inflight action requires operator reconciliation")
        except BaseException:
            self._ledger.close()
            raise

        # Cognitive infrastructure
        self._workspace = CognitiveWorkspace(capacity=7)
        self._goal_runtime = GoalRuntime(authority_ref="task_agent_v1")
        self._skill_registry = SkillLifecycleRegistry()
        self._recovery = RecoveryPolicy()
        self._capability_store = CapabilityEvidenceStore()

        # Create a reusable AgentCore (selector/authorizer will be injected per task)
        self._agent_core = AgentCore(
            adapter=self._adapter,
            workspace=self._workspace,
            action_selector=None,
            authorizer=None,
            max_cycles=1,
        )

        # Governance orchestrator ties everything together
        self._orchestrator = GovernanceOrchestrator(
            agent_core=self._agent_core,
            goal_runtime=self._goal_runtime,
            skill_registry=self._skill_registry,
            recovery_policy=self._recovery,
            capability_store=self._capability_store,
        )

        # Task execution state
        self._task_count = 0
        self._execution_history: list[TaskExecutionReport] = []

    @property
    def adapter(self) -> FileEnvironmentAdapter:
        return self._adapter

    @property
    def orchestrator(self) -> GovernanceOrchestrator:
        return self._orchestrator

    @property
    def execution_history(self) -> tuple[TaskExecutionReport, ...]:
        return tuple(self._execution_history)

    @property
    def ledger(self) -> PredictionLifecycleLedger:
        return self._ledger

    @property
    def memory(self) -> LedgerBoundMemoryConsumer:
        return self._memory

    def _synchronize_memory(self) -> tuple[Any, ...]:
        if self._ledger_dir is not None:
            return self._memory.synchronize_durable(self._ledger)
        return self._memory.synchronize(self._ledger)

    def _save_runtime_state(self) -> None:
        if self._ledger_dir is None or self._memory_snapshot is None or self._memory_manifest is None:
            return
        self._memory.synchronize_durable(self._ledger)
        self._ledger.save_checkpoint(self._ledger_checkpoint)
        _atomic_json(self._memory_snapshot, self._memory.to_dict())
        manifest = {
            "schema": "task-agent-runtime-manifest-v1",
            "ledger_id": self._ledger.ledger_id,
            "environment_id": self._adapter.environment_id,
            "environment_version": self._adapter.environment_version,
            "ledger_sequence": self._ledger.ledger_state.ledger_sequence,
            "memory_ledger_head": self._memory.ledger_head,
            "memory_revision": self._memory.revision,
            "ledger_checkpoint_sha256": _file_hash(self._ledger_checkpoint),
            "memory_snapshot_sha256": _file_hash(self._memory_snapshot),
            "completed_requests": self._completed_requests,
        }
        _atomic_json(self._memory_manifest, manifest)

    def close(self) -> None:
        """Persist ledger and memory, then release durable locks."""
        try:
            self._save_runtime_state()
        finally:
            self._ledger.close()

    shutdown = close

    def execute_candidates(self, tasks: list[str], *, request_id: str,
                           memory_target: tuple[float, ...]) -> TaskExecutionReport:
        """Choose and execute exactly one real task from memory-scored actions."""
        if not isinstance(tasks, list) or len(tasks) < 2 or len(set(tasks)) != len(tasks):
            raise ValueError("candidate tasks must be a distinct list with at least two items")
        parsed = []
        action_to_task: dict[int, str] = {}
        for text in tasks:
            task = self._parser.parse(text)
            if task.task_type.value == "unknown":
                raise ValueError("candidate task could not be parsed")
            from task_understanding import TaskDecomposer
            steps = TaskDecomposer().decompose(task)
            if len(steps) != 1:
                raise ValueError("candidate task must contain one executable step")
            action = self._step_action_code(steps[0])
            if action in action_to_task:
                raise ValueError("candidate tasks must have distinct action codes")
            action_to_task[action] = text
            parsed.append((task, steps[0], action))
        observation = self._adapter.observe()
        values = tuple(observation.values[:4]) + (0.0,) * max(0, 4 - len(observation.values[:4]))
        request = MemoryDecisionRequest(
            request_id=_stable_id("memory-choice", {"request_id": request_id}),
            environment_id=self._adapter.environment_id,
            values=values, target_values=memory_target,
            allowed_actions=tuple(sorted(action_to_task)),
        )
        decision = self._memory.decide(request)
        if decision.status.value != "DECIDED" or decision.chosen_action not in action_to_task:
            first = parsed[0][0]
            return self._failed_report(
                first, "memory_abstained:" + decision.reason,
                memory_decision=decision.to_dict())
        combined = decision.to_dict()
        combined["ledger_head"] = self._memory.ledger_head
        combined["consumer_revision"] = self._memory.revision
        return self.execute_task(
            action_to_task[decision.chosen_action], request_id=request_id,
            require_memory=True, memory_target=memory_target,
            memory_decision_override=combined)

    def execute_task(self, raw_intent: str, *, request_id: Optional[str] = None,
                     require_memory: bool = False,
                     memory_target: Optional[tuple[float, ...]] = None,
                     memory_decision_override: Optional[dict[str, Any]] = None) -> TaskExecutionReport:
        """Parse and execute one task, optionally requiring a memory-backed action.

        This is the main entry point: natural language -> structured task ->
        goal -> AgentCore cycles -> governance -> skill learning.
        """
        self._task_count += 1

        # Step 1: Parse natural language into structured task
        task = self._parser.parse(raw_intent)
        if request_id is None:
            request_id = _stable_id("request", {
                "task_id": task.task_id,
                "ledger_sequence": self._ledger.ledger_state.ledger_sequence,
            })
        elif not isinstance(request_id, str) or not request_id:
            return self._failed_report(task, reason="invalid_request_id")
        previous_request = self._completed_requests.get(request_id)
        if previous_request is not None:
            reason = ("request_already_completed" if previous_request.get("task_id") == task.task_id
                      else "request_id_reuse_conflict")
            return self._failed_report(task, reason=reason, request_id=request_id)
        if task.task_type.value == "unknown":
            return self._failed_report(
                task, reason=f"parse_failed: {task.parse_reason}"
            )

        # Step 2: Decompose task into atomic steps
        from task_understanding import TaskDecomposer

        decomposer = TaskDecomposer()
        steps = decomposer.decompose(task)
        if not steps:
            return self._failed_report(task, reason="decomposition_produced_no_steps")

        # Step 3: Convert first step into Goal (for now, single-step execution)
        # TODO: Multi-step goal sequences with dependencies
        step = steps[0]
        observation = self._adapter.observe()
        observation_values = tuple(observation.values[:4])
        if len(observation_values) < 4:
            observation_values = observation_values + (0.0,) * (4 - len(observation_values))
        memory_decision = (dict(memory_decision_override)
                           if memory_decision_override is not None else
                           self._memory_decision(
                               task, step, observation_values, memory_target, request_id))
        self._last_memory_decision = memory_decision
        if (memory_decision_override is not None
                and memory_decision.get("chosen_action") != self._step_action_code(step)):
            return self._failed_report(
                task, reason="memory_action_binding_mismatch",
                memory_decision=memory_decision)
        if require_memory and memory_decision["status"] != "DECIDED":
            return self._failed_report(
                task, reason="memory_abstained:" + memory_decision["reason"],
                memory_decision=memory_decision,
            )
        goal = self._step_to_goal(step, task)

        # Step 4: Submit goal to orchestrator
        success_refs = self._build_success_refs(step)
        binding = GoalActionBinding(
            action_id=_stable_id("action", {"step_id": step.step_id}),
            environment_id=self._adapter.environment_id,
            environment_version=self._adapter.environment_version,
            success_refs=tuple(success_refs),
            authority_ref="task_agent_v1",
            action_code=self._step_action_code(step),
            parameters=dict(step.params),
            action_space_ref=self._adapter.action_space_ref,
        )

        goal_record = self._orchestrator.submit_goal(
            goal,
            action_binding=binding,
            authority_ref="task_agent_v1",
        )

        # Step 5: Issue the prediction before execution, bound to this task action.
        observation = self._adapter.observe()
        observation_values = tuple(observation.values[:4])
        if len(observation_values) < 4:
            observation_values = observation_values + (0.0,) * (4 - len(observation_values))
        command_id = _stable_id("issue", {"request_id": request_id, "step_id": step.step_id})
        selector = SimpleTaskActionSelector(step, self._adapter)
        bound_action = selector(observation, goal, self._adapter.action_space)
        if bound_action is None or bound_action.action_id != binding.action_id:
            raise RuntimeError("task action binding could not be constructed")
        action_id = bound_action.action_id
        action_parameters_hash = _action_spec(
            bound_action, prediction_id=None,
            context_signature=observation.observation_id,
        ).compute_parameter_hash()
        prediction = self._ledger.issue_prediction(
            observation_values, self._step_action_code(step), source_scope="runtime",
            action_id=action_id, action_parameters_hash=action_parameters_hash,
            environment_version=binding.environment_version,
            provenance={"request_id": request_id,
                        "memory_decision_id": memory_decision.get("decision_id"),
                        "memory_status": memory_decision.get("status"),
                        "memory_reason": memory_decision.get("reason"),
                        "memory_ledger_head": memory_decision.get("ledger_head"),
                        "memory_consumer_revision": memory_decision.get("consumer_revision"),
                        "memory_uses": memory_decision.get("uses", [])},
            command_id=command_id, operation_id=command_id,
        )
        self._last_prediction = prediction
        self._last_selected_action = bound_action
        if self._inflight_path is not None:
            _atomic_json(self._inflight_path, {
                "schema": "task-agent-inflight-v1", "request_id": request_id,
                "task_id": task.task_id, "action_id": action_id,
                "prediction_id": prediction.prediction_id,
                "ledger_sequence": self._ledger.ledger_state.ledger_sequence,
            })

        # Step 6: Inject step-specific selector and real ActionGate authorizer.
        authorizer = ActionGateAuthorizer(self._action_gate, prediction_id=prediction.prediction_id)
        self._last_authorizer = authorizer
        self._agent_core._action_selector = selector
        self._agent_core._authorizer = authorizer
        # Reset cycle count for this new task
        self._agent_core._cycle_count = 0

        # Step 6: Run one cycle through governance
        cycle_report = self._orchestrator.run_cycle(goal_id=goal.goal_id)

        # Step 6.5: If outcome is VERIFIED, submit attestation to complete the goal
        if (
            cycle_report.cycle.outcome is not None
            and cycle_report.cycle.outcome.verification_status.value == "VERIFIED"
            and cycle_report.cycle.outcome.terminal
        ):
            from governance_orchestrator import OutcomeAttestation
            
            attestation = OutcomeAttestation(
                goal_id=goal.goal_id,
                action_id=binding.action_id,
                environment_id=self._adapter.environment_id,
                environment_version=self._adapter.environment_version,
                success_refs=binding.success_refs,
                verifier_ref=self._adapter.verifier_identity[0],
                authority_ref="task_agent_v1",
                artifact_ref=cycle_report.cycle.outcome.outcome_id,
                execution_ref=cycle_report.cycle.cycle_id,
                unseen_case=True,  # First execution is always unseen
                evidence_fingerprint=None,  # Let orchestrator compute it
            )
            cycle_report = self._orchestrator.ingest_attestation(attestation, cycle_report)

        # Step 7: Bind the independently verified result to the P1 prediction.
        body_outcome, settlement = self._settle_prediction(
            prediction, cycle_report.cycle.outcome, task.task_id,
        )
        self._synchronize_memory()
        success = (
            cycle_report.cycle.learned
            and cycle_report.cycle.outcome is not None
            and cycle_report.cycle.outcome.verification_status.value == "VERIFIED"
            and getattr(cycle_report.goal_record.status, "value", "") == "COMPLETED"
        )

        audit_events = list(self._orchestrator.audit_history())
        report = TaskExecutionReport(
            task_id=task.task_id,
            task_type=task.task_type.value,
            success=success,
            goal_id=goal.goal_id,
            cycles_run=1,
            skills_learned=0,  # TODO: Query skill registry for new skills
            capabilities_gained=0,  # TODO: Query capability store
            audit=tuple(audit_events[-10:]),  # Last 10 events
            reason="completed" if success else "execution_incomplete",
            prediction_id=prediction.prediction_id,
            ledger_sequence=settlement.ledger_sequence,
            body_outcome=body_outcome.to_dict(),
            memory_decision=memory_decision,
            request_id=request_id,
        )
        self._completed_requests[request_id] = {
            "task_id": task.task_id, "prediction_id": prediction.prediction_id,
            "ledger_sequence": settlement.ledger_sequence,
            "action_id": body_outcome.action_id, "success": success,
        }
        if self._ledger_dir is not None and self._ledger_checkpoint is not None:
            self._save_runtime_state()
            if self._inflight_path is not None and self._inflight_path.exists():
                self._inflight_path.unlink()

        self._execution_history.append(report)
        return report

    def _memory_decision(self, task: Task, step: TaskStep,
                         observation_values: tuple[float, ...],
                         target: Optional[tuple[float, ...]],
                         request_id: str) -> dict[str, Any]:
        target_values = target or observation_values
        requested_action = self._step_action_code(step)
        request = MemoryDecisionRequest(
            request_id=_stable_id("memory-request", {"request_id": request_id}),
            environment_id=self._adapter.environment_id,
            values=observation_values,
            target_values=target_values,
            allowed_actions=(requested_action,),
        )
        decision = self._memory.decide(request)
        result = decision.to_dict()
        result["ledger_head"] = self._memory.ledger_head
        result["consumer_revision"] = self._memory.revision
        if decision.status.value == "DECIDED" and decision.chosen_action != requested_action:
            result["status"] = "ABSTAIN"
            result["reason"] = "memory_action_conflicts_with_task"
            result["chosen_action"] = None
        return result

    def _settle_prediction(self, prediction: Any, outcome: Any, task_id: str):
        """Persist one real-cycle result with independently bound evidence."""
        import time

        cycle_outcome = outcome
        raw_status = getattr(getattr(cycle_outcome, "verification_status", None), "value", "INCONCLUSIVE")
        values = None
        evidence_refs = tuple(getattr(cycle_outcome, "evidence_refs", ()) or ())
        if cycle_outcome is not None and cycle_outcome.observation_after is not None:
            values = tuple(cycle_outcome.observation_after.values[:4])
            values = values + (0.0,) * (4 - len(values))
        action_id = getattr(cycle_outcome, "action_id", None) or prediction.entry.refs.get("action_id")
        actual_action = (self._last_authorizer.last_action
                         if self._last_authorizer is not None else self._last_selected_action)
        receipt = self._adapter.execution_receipt_for(actual_action.action_id) if actual_action is not None else None
        if receipt is None:
            receipt = ExecutionReceipt(
                backend_type="real", sent_at_mono_ns=time.monotonic_ns(),
                executed_at_mono_ns=None, executor_version="not-executed",
                executor_status="rejected", executor_message="no execution receipt",
            )
        if actual_action is None or actual_action.action_id != prediction.entry.refs.get("action_id"):
            raise RuntimeError("settlement action binding is missing")
        if action_id != actual_action.action_id:
            raise RuntimeError("cycle outcome action binding mismatch")
        if receipt.executor_status != "executed":
            raw_status = "INCONCLUSIVE"
            evidence_refs = ()
        parameter_hash = _action_spec(
            actual_action, prediction_id=prediction.prediction_id).compute_parameter_hash()
        if parameter_hash != prediction.entry.refs.get("action_parameters_hash"):
            raise RuntimeError("settlement action parameter binding mismatch")
        execution_status = (ExecutionStatus.EXECUTED
                            if receipt.executor_status == "executed"
                            else ExecutionStatus.SENT)
        body = BodyOutcome(
            action_id=action_id or actual_action.action_id,
            prediction_id=prediction.prediction_id,
            execution_status=execution_status,
            execution_receipt=receipt,
            parameter_hash=parameter_hash,
        )
        if raw_status == "VERIFIED":
            terminal_status, reason, verification_status = "VERIFIED", TerminalReason.VERIFIED_BY_STATE, "VERIFIED"
        elif raw_status == "FAILED":
            terminal_status, reason, verification_status = "FAILED", TerminalReason.FAILED_VERIFICATION_MISMATCH, "FAILED"
        else:
            terminal_status, reason, verification_status = "INCONCLUSIVE", TerminalReason.INCONCLUSIVE_NO_EVIDENCE, "INCONCLUSIVE"
        verifier_id, verifier_version = self._adapter.verifier_identity
        evidence_summary = {
            "task_id": task_id,
            "outcome_id": getattr(cycle_outcome, "outcome_id", None),
            "reason": getattr(cycle_outcome, "reason", "no_cycle_outcome"),
        }
        verification = VerificationResult(
            status=verification_status, verifier_id=verifier_id,
            verifier_version=verifier_version, verified_at_mono_ns=time.monotonic_ns(),
            confidence=1.0 if raw_status in {"VERIFIED", "FAILED"} else 0.0,
            evidence_type="state_probe", evidence_refs=list(evidence_refs),
            evidence_summary=evidence_summary, reason=reason,
        )
        body = body.advance_to_terminal(
            terminal_status, reason, details=evidence_summary["reason"],
            verification_result=verification,
            state_after_ref=getattr(cycle_outcome, "outcome_id", None),
            resource_delta={"observation_values": None if values is None else list(values)},
        )
        body_payload = body.to_dict()
        body_bytes = json.dumps(body_payload, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8")
        evidence = {
            "task_id": task_id, "outcome_id": evidence_summary["outcome_id"],
            "reason": evidence_summary["reason"], "action_id": action_id,
            "environment_id": self._adapter.environment_id,
            "environment_version": self._adapter.environment_version,
            "parameter_hash": parameter_hash,
            "prediction": None if prediction.entry.prediction is None else list(prediction.entry.prediction),
            "action_code": actual_action.action_code,
            "action_space_ref": actual_action.action_space_ref,
            "action_parameters": dict(actual_action.parameters),
            "verifier_id": verifier_id, "verifier_version": verifier_version,
            "evidence_refs": list(evidence_refs), "verified_status": verification_status,
            "body_outcome": body_payload,
            "body_outcome_sha256": hashlib.sha256(body_bytes).hexdigest(),
        }
        evidence_bytes = json.dumps({key: value for key, value in evidence.items()
                                     if key != "evidence_sha256"}, sort_keys=True,
                                    ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        evidence["evidence_sha256"] = hashlib.sha256(evidence_bytes).hexdigest()
        settlement = self._ledger.submit_outcome(
            OutcomeFact(raw_status=raw_status, values=values,
                        prediction_id=prediction.prediction_id,
                        trace_id=prediction.trace_id, source_scope="runtime",
                        evidence=evidence),
            command_id=_stable_id("settle", {"prediction_id": prediction.prediction_id}),
            operation_id=_stable_id("settle-op", {"prediction_id": prediction.prediction_id}),
        )
        return body, settlement

    def _step_to_goal(self, step: TaskStep, task: Task) -> Goal:
        """Convert TaskStep to Goal contract."""
        goal_id = _stable_id("goal", {"task_id": task.task_id, "step_id": step.step_id})
        action_id = _stable_id("action", {"step_id": step.step_id})
        
        # Build desired state from step parameters, including action/environment references
        desired_state = dict(step.params)
        desired_state["action"] = step.action.value
        desired_state["action_id"] = action_id
        desired_state["environment_id"] = self._adapter.environment_id
        desired_state["environment_version"] = self._adapter.environment_version
        desired_state["outcome"] = step.expected_outcome
        desired_state["step_id"] = step.step_id
        
        # Success criteria must include all references used in binding
        success_criteria = (
            step.verification_hint or step.expected_outcome,
            action_id,
            self._adapter.environment_id,
            self._adapter.environment_version,
            f"step:{step.step_id}",
            f"outcome:{step.expected_outcome}",
        )
        
        return Goal(
            goal_id=goal_id,
            description=f"{task.task_type.value}: {step.expected_outcome}",
            desired_state=desired_state,
            avoid_state={},
            success_criteria=success_criteria,
            constraints={"source": "task_agent", "task_type": task.task_type.value},
            budget={},
            user_control_ref="task_agent_v1",
        )

    def _step_action_code(self, step: TaskStep) -> int:
        """Map StepAction to file adapter action code."""
        action_map = {
            StepAction.STEP_READ: FileEnvironmentAdapter.READ,
            StepAction.STEP_WRITE: FileEnvironmentAdapter.WRITE,
            StepAction.STEP_DELETE: FileEnvironmentAdapter.DELETE,
            StepAction.STEP_LIST: FileEnvironmentAdapter.LIST,
        }
        return action_map[step.action]

    def _build_success_refs(self, step: TaskStep) -> list[str]:
        """Build success reference strings for goal binding."""
        refs = [f"step:{step.step_id}"]
        if step.expected_outcome:
            refs.append(f"outcome:{step.expected_outcome[:50]}")
        return refs

    def _failed_report(self, task: Task, reason: str,
                       memory_decision: Optional[dict[str, Any]] = None,
                       request_id: Optional[str] = None) -> TaskExecutionReport:
        """Build a failed execution report."""
        return TaskExecutionReport(
            task_id=task.task_id,
            task_type=task.task_type.value,
            success=False,
            goal_id="",
            cycles_run=0,
            skills_learned=0,
            capabilities_gained=0,
            audit=(),
            reason=reason,
            memory_decision=memory_decision,
            request_id=request_id,
        )


def main(argv: Optional[list[str]] = None) -> int:
    """Run the durable real-file task chain through the main.py mode gate."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="main.py --mode production-task")
    parser.add_argument("--mode")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--environment-id", default="production-file-environment")
    parser.add_argument("--ledger-id", default=None)
    parser.add_argument("--require-memory", action="store_true")
    parser.add_argument("--memory-target", default=None)
    args = parser.parse_args(argv)
    target = None
    if args.memory_target is not None:
        try:
            decoded = json.loads(args.memory_target)
            if not isinstance(decoded, list):
                raise ValueError
            target = tuple(float(value) for value in decoded)
        except (TypeError, ValueError, json.JSONDecodeError):
            parser.error("--memory-target must be a JSON numeric array")
    adapter = FileEnvironmentAdapter(
        environment_id=args.environment_id, workdir=args.workdir, allow_delete=False)
    from single_instance_guard import SingleInstanceGuard
    guard = SingleInstanceGuard(lock_dir=args.state_dir)
    acquired, message = guard.acquire_lock()
    if not acquired:
        print(json.dumps({"kind": "runtime_start_rejected", "reason": message},
                         ensure_ascii=False, sort_keys=True), flush=True)
        return 2
    agent = None
    try:
        agent = TaskAgent(adapter, ledger_dir=args.state_dir, ledger_id=args.ledger_id)
        print(json.dumps({
            "kind": "runtime_started", "mode": "production-task",
            "environment_id": adapter.environment_id,
            "environment_version": adapter.environment_version,
            "ledger_id": agent.ledger.ledger_id,
            "ledger_sequence": agent.ledger.ledger_state.ledger_sequence,
            "memory_ledger_head": agent.memory.ledger_head,
            "memory_revision": agent.memory.revision,
        }, ensure_ascii=False, sort_keys=True), flush=True)
        for line in sys.stdin:
            task = line.rstrip("\r\n")
            if not task:
                continue
            request_id = None
            candidates = None
            if task.startswith("{"):
                envelope = json.loads(task)
                if not isinstance(envelope, dict) or "request_id" not in envelope \
                        or set(envelope) not in ({"request_id", "task"},
                                                 {"request_id", "candidates"}):
                    raise ValueError("task envelope must contain request_id and task or candidates")
                request_id = envelope["request_id"]
                if "candidates" in envelope:
                    candidates = envelope["candidates"]
                else:
                    task = envelope["task"]
            if candidates is not None:
                if target is None:
                    raise ValueError("candidate selection requires --memory-target")
                report = agent.execute_candidates(
                    candidates, request_id=request_id, memory_target=target)
            else:
                report = agent.execute_task(
                    task, request_id=request_id,
                    require_memory=args.require_memory, memory_target=target)
            print(json.dumps({"kind": "task_result", **report.to_dict()},
                             ensure_ascii=False, sort_keys=True), flush=True)
    finally:
        if agent is not None:
            agent.close()
        guard.release_lock()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
