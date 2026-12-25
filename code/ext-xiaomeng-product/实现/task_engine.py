"""任务执行引擎 - DN-Growth Phase 1 Task Engine

把任务解析、授权、执行、验证和P1账本串成完整闭环。

设计原则：
- 隔离边界：任务引擎不直接操作文件，只调用 FileExecutor 和 RealFileVerifier
- fail-closed：任何不确定性都失败，不抛异常到调用者
- 独立验证：执行回执 != 成功，必须验证器确认
- P1账本集成：每个步骤都有预测、结算和审计
- 确定性：相同指令产生相同的 step_id 和审计结构
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Optional

from action_gate import ActionGate, ActionSpec, PermissionLevel, RiskLevel
from body_outcome import BodyOutcome, ExecutionStatus, TerminalReason, create_initial_outcome
from file_executor import FileExecutor
from p1_ledger_core import OutcomeFact, PredictionLifecycleLedger
from real_verifiers import RealFileVerifier
from task_understanding import StepAction, Task, TaskDecomposer, TaskParser, TaskType


@dataclass(frozen=True)
class StepReport:
    """单步执行报告"""
    step_id: str
    action: str
    success: bool
    reason: str
    execution_status: str
    verification_status: Optional[str]
    prediction_id: Optional[str]
    audit: dict


@dataclass(frozen=True)
class TaskReport:
    """任务执行总报告"""
    task_id: str
    raw_intent: str
    success: bool
    reason: str
    steps: tuple[StepReport, ...]
    audit_trail: tuple[dict, ...]


class TaskEngine:
    """任务执行引擎：解析 -> 门禁 -> 执行 -> 验证 -> P1账本"""

    def __init__(
        self,
        ledger: PredictionLifecycleLedger,
        gate: ActionGate,
        executor: FileExecutor,
        verifier: RealFileVerifier,
        workdir: str,
        allow_delete: bool = False,
    ):
        self.ledger = ledger
        self.gate = gate
        self.executor = executor
        self.verifier = verifier
        self.workdir = workdir
        self.allow_delete = allow_delete
        self.parser = TaskParser()
        self.decomposer = TaskDecomposer()

    def run(self, raw_intent: str) -> TaskReport:
        """执行任务，返回报告。任何异常都转为失败报告。"""
        audit_trail = []
        
        try:
            # 1. 解析任务
            task = self.parser.parse(raw_intent)
            audit_trail.append({
                "stage": "parse",
                "task_type": task.task_type.value,
                "task_id": task.task_id,
                "parse_reason": task.parse_reason,
            })

            if task.task_type == TaskType.UNKNOWN:
                return TaskReport(
                    task_id=task.task_id,
                    raw_intent=raw_intent,
                    success=False,
                    reason=f"unrecognized_intent: {task.parse_reason}",
                    steps=(),
                    audit_trail=tuple(audit_trail),
                )

            # 2. 分解步骤
            steps = self.decomposer.decompose(task)
            if not steps:
                return TaskReport(
                    task_id=task.task_id,
                    raw_intent=raw_intent,
                    success=False,
                    reason="no_executable_steps",
                    steps=(),
                    audit_trail=tuple(audit_trail),
                )

            audit_trail.append({
                "stage": "decompose",
                "step_count": len(steps),
                "step_ids": [s.step_id for s in steps],
            })

            # 3. 逐步执行
            step_reports = []
            for step in steps:
                step_report = self._execute_step(task, step, audit_trail)
                step_reports.append(step_report)
                
                if not step_report.success:
                    # 失败后停止后续步骤
                    return TaskReport(
                        task_id=task.task_id,
                        raw_intent=raw_intent,
                        success=False,
                        reason=f"step_failed: {step_report.reason}",
                        steps=tuple(step_reports),
                        audit_trail=tuple(audit_trail),
                    )

            # 所有步骤成功
            return TaskReport(
                task_id=task.task_id,
                raw_intent=raw_intent,
                success=True,
                reason="all_steps_verified",
                steps=tuple(step_reports),
                audit_trail=tuple(audit_trail),
            )

        except Exception as exc:
            # 任何未捕获异常都转成失败报告
            audit_trail.append({
                "stage": "exception",
                "error": str(exc),
                "type": type(exc).__name__,
            })
            return TaskReport(
                task_id=getattr(task, "task_id", "unknown") if "task" in locals() else "unknown",
                raw_intent=raw_intent,
                success=False,
                reason=f"engine_exception: {type(exc).__name__}",
                steps=tuple(step_reports) if "step_reports" in locals() else (),
                audit_trail=tuple(audit_trail),
            )

    def _execute_step(self, task: Task, step, audit_trail: list) -> StepReport:
        """执行单个步骤：门禁 -> 预测 -> 执行 -> 验证 -> 结算"""
        step_audit = {
            "step_id": step.step_id,
            "action": step.action.value,
            "params": step.params,
        }

        try:
            # 映射 StepAction 到具体操作
            if step.action == StepAction.STEP_WRITE:
                action_type = "write"
                perm_level = PermissionLevel.P1
                risk_level = RiskLevel.LOW
                reversible = True
            elif step.action == StepAction.STEP_READ:
                action_type = "read"
                perm_level = PermissionLevel.P1
                risk_level = RiskLevel.LOW
                reversible = True
            elif step.action == StepAction.STEP_DELETE:
                action_type = "delete"
                perm_level = PermissionLevel.P2
                risk_level = RiskLevel.HIGH
                reversible = False
            elif step.action == StepAction.STEP_LIST:
                action_type = "list"
                perm_level = PermissionLevel.P1
                risk_level = RiskLevel.LOW
                reversible = True
            else:
                step_audit["stage"] = "unknown_action"
                audit_trail.append(step_audit)
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason="unknown_step_action",
                    execution_status="N/A",
                    verification_status=None,
                    prediction_id=None,
                    audit=step_audit,
                )

            # 构造确定性 action_id
            action_id = hashlib.sha256(
                f"{task.task_id}|{step.step_id}|{action_type}".encode("utf-8")
            ).hexdigest()[:16]

            # 构造 ActionSpec
            action_spec = ActionSpec(
                action_id=action_id,
                action_type=action_type,
                parameters=step.params,
                expected_effect={"task_id": task.task_id, "step_id": step.step_id},
                reversible=reversible,
                risk_level=risk_level,
                permission_level=perm_level,
            )

            # 不在引擎内伪造用户确认；P2动作必须由调用方提供真实确认。
            auth_result = self.gate.authorize_action(action_spec)
            step_audit["authorization"] = {
                "verdict": auth_result.verdict.value,
                "risk_level": auth_result.risk_level.value,
                "permission_level": auth_result.permission_level.value,
            }

            if not auth_result.is_executable():
                step_audit["stage"] = "authorization_denied"
                audit_trail.append(step_audit)
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason=f"authorization_denied: {auth_result.block_reason.value if auth_result.block_reason else 'needs_confirmation'}",
                    execution_status="N/A",
                    verification_status=None,
                    prediction_id=None,
                    audit=step_audit,
                )

            # 创建 P1 预测
            # action 编码：0=read, 1=write, 2=delete, 3=list
            action_code_map = {"read": 0, "write": 1, "delete": 2, "list": 3}
            action_code = action_code_map.get(action_type, 0)
            
            prediction_view = self.ledger.issue_prediction(
                observation=(0.0,),
                action=action_code,
            )
            prediction_id = prediction_view.prediction_id
            step_audit["prediction_id"] = prediction_id
            step_audit["ledger_sequence_after_prediction"] = prediction_view.state.ledger_sequence

            # 执行操作
            execution_receipt = None
            if step.action == StepAction.STEP_WRITE:
                execution_receipt = self.executor.execute_write(
                    step.params["path"],
                    step.params.get("content", "")
                )
            elif step.action == StepAction.STEP_READ:
                execution_receipt = self.executor.execute_read(step.params["path"])
            elif step.action == StepAction.STEP_DELETE:
                # 删除必须明确允许
                if not self.allow_delete:
                    step_audit["stage"] = "delete_not_allowed"
                    step_audit["execution_status"] = "rejected"
                    audit_trail.append(step_audit)
                    
                    # 提交 FAILED 结算
                    outcome_fact = OutcomeFact(
                        raw_status="FAILED",
                        prediction_id=prediction_id,
                        source_scope="runtime",
                        sim_only=False,
                    evidence={"reason": "delete_not_allowed_by_engine"},
                )
                try:
                    self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                except Exception as settle_exc:
                    step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                    
                    return StepReport(
                        step_id=step.step_id,
                        action=step.action.value,
                        success=False,
                        reason="delete_not_allowed",
                        execution_status="rejected",
                        verification_status="N/A",
                        prediction_id=prediction_id,
                        audit=step_audit,
                    )
                execution_receipt = self.executor.execute_delete(
                    step.params["path"],
                    allow_delete=self.allow_delete
                )
            elif step.action == StepAction.STEP_LIST:
                execution_receipt = self.executor.execute_list(step.params.get("path", ""))

            step_audit["execution"] = {
                "status": execution_receipt.executor_status,
                "message": execution_receipt.executor_message,
            }

            # 边界1: executor返回"sent"时必须失败，不能进入验证
            if execution_receipt.executor_status == "sent":
                step_audit["stage"] = "execution_incomplete"
                step_audit["boundary_violation"] = "executor_returned_sent_not_executed"
                audit_trail.append(step_audit)
                
                # 提交 FAILED 结算
                outcome_fact = OutcomeFact(
                    raw_status="FAILED",
                    prediction_id=prediction_id,
                    source_scope="runtime",
                    sim_only=False,
                    evidence={"reason": "executor_returned_sent", "receipt": execution_receipt.to_dict()},
                )
                try:
                    self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                except Exception as settle_exc:
                    step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason="execution_incomplete_sent_status",
                    execution_status="sent",
                    verification_status="N/A",
                    prediction_id=prediction_id,
                    audit=step_audit,
                )
            
            # 检查执行状态
            if execution_receipt.executor_status in ("rejected", "error"):
                step_audit["stage"] = "execution_failed"
                audit_trail.append(step_audit)
                
                # 提交 FAILED 结算
                outcome_fact = OutcomeFact(
                    raw_status="FAILED",
                    prediction_id=prediction_id,
                    source_scope="runtime",
                    sim_only=False,
                    evidence=execution_receipt.to_dict(),
                )
                try:
                    self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                except Exception as settle_exc:
                    step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason=f"execution_{execution_receipt.executor_status}: {execution_receipt.executor_message}",
                    execution_status=execution_receipt.executor_status,
                    verification_status="N/A",
                    prediction_id=prediction_id,
                    audit=step_audit,
                )

            # 边界3: 缺少absolute_path时fail-closed，不回退到用户路径
            verified_path = execution_receipt.executor_data.get("absolute_path")
            if verified_path is None:
                step_audit["stage"] = "missing_absolute_path"
                step_audit["boundary_violation"] = "executor_did_not_provide_absolute_path"
                audit_trail.append(step_audit)
                
                outcome_fact = OutcomeFact(
                    raw_status="FAILED",
                    prediction_id=prediction_id,
                    source_scope="runtime",
                    sim_only=False,
                    evidence={"reason": "missing_absolute_path", "receipt": execution_receipt.to_dict()},
                )
                try:
                    self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                except Exception as settle_exc:
                    step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason="missing_absolute_path_fail_closed",
                    execution_status=execution_receipt.executor_status,
                    verification_status="N/A",
                    prediction_id=prediction_id,
                    audit=step_audit,
                )
            
            # 独立验证（使用执行器返回的绝对路径）
            verification_result = None
            verifier_exception = None
            
            try:
                if step.action == StepAction.STEP_WRITE:
                    verification_result = self.verifier.verify_write(
                        verified_path,
                        step.params.get("content")
                    )
                elif step.action == StepAction.STEP_READ:
                    verification_result = self.verifier.verify_read(verified_path)
                elif step.action == StepAction.STEP_DELETE:
                    verification_result = self.verifier.verify_delete(verified_path)
                elif step.action == StepAction.STEP_LIST:
                    verification_result = self.verifier.verify_list(verified_path)
            except Exception as exc:
                verifier_exception = exc

            # 边界2: 验证器返回None或抛异常时报告INCONCLUSIVE/FAILED
            if verification_result is None or verifier_exception is not None:
                step_audit["stage"] = "verifier_unavailable"
                if verifier_exception:
                    step_audit["verifier_exception"] = {"type": type(verifier_exception).__name__, "message": str(verifier_exception)}
                audit_trail.append(step_audit)
                
                outcome_fact = OutcomeFact(
                    raw_status="INCONCLUSIVE",
                    prediction_id=prediction_id,
                    source_scope="runtime",
                    sim_only=False,
                    evidence={"reason": "verifier_unavailable_or_exception", "exception": str(verifier_exception) if verifier_exception else None},
                )
                try:
                    self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                except Exception as settle_exc:
                    step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason="verifier_unavailable_or_exception",
                    execution_status=execution_receipt.executor_status,
                    verification_status="INCONCLUSIVE",
                    prediction_id=prediction_id,
                    audit=step_audit,
                )

            step_audit["verification"] = {
                "status": verification_result.status,
                "confidence": verification_result.confidence,
                "reason": verification_result.reason.value if verification_result.reason else None,
            }

            # 构造 BodyOutcome
            body_outcome = create_initial_outcome(
                action_id=action_id,
                prediction_id=prediction_id,
                parameter_hash=action_spec.compute_parameter_hash(),
            )
            
            # 推进到 EXECUTED
            body_outcome = body_outcome.advance_to_executed(execution_receipt)
            
            # 推进到终态
            if verification_result.status == "VERIFIED":
                terminal_status = "VERIFIED"
                terminal_reason = verification_result.reason or TerminalReason.VERIFIED_BY_STATE
            elif verification_result.status == "FAILED":
                terminal_status = "FAILED"
                terminal_reason = verification_result.reason or TerminalReason.FAILED_VERIFICATION_MISMATCH
            else:  # INCONCLUSIVE
                terminal_status = "INCONCLUSIVE"
                terminal_reason = verification_result.reason or TerminalReason.INCONCLUSIVE_NO_EVIDENCE
            
            body_outcome = body_outcome.advance_to_terminal(
                status=terminal_status,
                reason=terminal_reason,
                details=verification_result.details,
                verification_result=verification_result,
                completed_at_mono_ns=time.monotonic_ns(),
            )

            step_audit["body_outcome"] = {
                "execution_status": body_outcome.execution_status.value,
                "terminal_reason": body_outcome.terminal_reason.value if body_outcome.terminal_reason else None,
            }

            # 边界4: 提交 P1 结算，捕获异常
            outcome_fact = OutcomeFact(
                raw_status=verification_result.status,
                prediction_id=prediction_id,
                source_scope="runtime",
                sim_only=False,
                evidence=body_outcome.to_dict(),
            )
            try:
                settlement_view = self.ledger.submit_outcome(outcome_fact, prediction_id=prediction_id)
                step_audit["ledger_sequence_after_settlement"] = settlement_view.ledger_sequence
                step_audit["stage"] = "complete"
            except Exception as settle_exc:
                # 边界4: 账本结算异常必须记录并返回失败
                step_audit["stage"] = "settlement_failed"
                step_audit["settlement_error"] = {"type": type(settle_exc).__name__, "message": str(settle_exc)}
                audit_trail.append(step_audit)
                
                return StepReport(
                    step_id=step.step_id,
                    action=step.action.value,
                    success=False,
                    reason=f"settlement_failed: {type(settle_exc).__name__}",
                    execution_status=execution_receipt.executor_status,
                    verification_status=verification_result.status,
                    prediction_id=prediction_id,
                    audit=step_audit,
                )
            
            audit_trail.append(step_audit)

            # 只有 VERIFIED 才算成功
            success = verification_result.status == "VERIFIED"
            return StepReport(
                step_id=step.step_id,
                action=step.action.value,
                success=success,
                reason=verification_result.details if not success else "verified",
                execution_status=execution_receipt.executor_status,
                verification_status=verification_result.status,
                prediction_id=prediction_id,
                audit=step_audit,
            )

        except Exception as exc:
            # 步骤级异常转为失败
            step_audit["stage"] = "step_exception"
            step_audit["error"] = str(exc)
            step_audit["type"] = type(exc).__name__
            audit_trail.append(step_audit)
            
            # 尝试提交账本失败记录（如果有 prediction_id）
            if "prediction_id" in step_audit:
                try:
                    outcome_fact = OutcomeFact(
                        raw_status="FAILED",
                        prediction_id=step_audit["prediction_id"],
                        source_scope="runtime",
                        sim_only=False,
                        evidence={"exception": str(exc), "type": type(exc).__name__},
                    )
                    self.ledger.submit_outcome(outcome_fact, prediction_id=step_audit["prediction_id"])
                except Exception:
                    pass  # 账本提交失败也不抛出
            
            return StepReport(
                step_id=step.step_id,
                action=step.action.value,
                success=False,
                reason=f"step_exception: {type(exc).__name__}",
                execution_status="exception",
                verification_status=None,
                prediction_id=step_audit.get("prediction_id"),
                audit=step_audit,
            )
