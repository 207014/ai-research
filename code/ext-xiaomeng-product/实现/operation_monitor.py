# -*- coding: utf-8 -*-
"""
operation_monitor.py — 看见自己的操作：操作记录 + OutcomeJudge 成败判定 + 反思（阶段 3-3.3，任务 t29）

设计依据：T7 设计 §5（看见自己操作：操作记录 → OperationEvent → OutcomeJudge → ReflectionEvent
  → observational_learner/realtime_causal 真实三元组原料）；施工方案 v0.2 阶段 3.3 + 决策点 D4
  （ScreenOps real 默认关，验收场景显式开启——本模块**不注入真实键鼠**，操作由外部传入或
  模拟观察数据传入但**显式标注来源**）；仲裁1（Event v1 单一 schema）。

职责：
  - OperationMonitor.record(...)：记录一次操作（动作类型/参数/exec_status/verify_diff/预期/来源）→
    OperationEvent（Event v1：modality=action, event_type=operation, source=self, sub_source=screen_ops）
  - OutcomeJudge.judge(...)：成败/意外判定（基于 exec_status + verify_diff + 预期结果 + 超时标志）
  - OperationMonitor.reflect(...)：由 OperationEvent → ReflectionEvent（verdict/error_hypotheses/
    lesson），供学习链路与自我观察闭环使用。
  - 安全：本模块绝不调用 ScreenOps real 注入；操作数据一律来自外部传入（source 标注
    simulated/external/observation），遵守 D4 默认关。

红线：本文件为新增文件；不 import / 不修改任何现有模块、不接 main.py、不 import torch。
"""

import json
import os
import threading
import time
import uuid
from collections import deque
from typing import Optional

# t42 护航：操作/反思内存历史上限（磁盘 json 清理归 t41；此处只收内存 list）
OP_HISTORY_MAX = 2000

try:
    from event_stream import new_event, validate_event
    _HAS_ES = True
except ImportError:
    _HAS_ES = False

    def new_event(**kw):
        base = {"event_id": str(uuid.uuid4())[:8], "ts": time.time()}
        base.update(kw)
        return base

    def validate_event(evt):
        return (isinstance(evt, dict) and evt.get("event_id") and evt.get("ts"),
                ([] if evt else ["missing"]))


# 帧差阈值（对齐 screen_ops.verify_by_frame_diff 默认 threshold=15.0，screen_ops.py:214）
FRAME_DIFF_THRESHOLD = 15.0
# 失败状态（ScreenOps ExecStatus，screen_ops.py:71-77）
FAILED_STATUSES = {"failed", "verify_failed", "focus_blocked"}

# 护航·文件数保留窗口（t41 修复 2026-08-23）：operation_events 每操作独立 json，
# 长期运行审计 2.0 B4 坐实文件数爆炸（~260 万/天估计）。按 mtime 保留最近 N 天，过期删除。
# 【2026-08-23 再加固】改为"按日单文件追加"（operations_YYYYMMDD.jsonl，每行一条事件）：
#   文件数恒定 ≈ 保留天数（30 天 → 恒定 30 个文件），彻底消除"每操作一文件"的基数问题。
OP_EVENT_RETENTION_DAYS = 30         # 按日文件保留窗口（天）：文件数上限 = 窗口天数
OP_CLEANUP_EVERY = 256               # 每写入 N 条事件触发一次清理（后台节流，不进热路径）
OP_FILE_PREFIX = "operations_"       # 按日文件前缀


class OutcomeJudge:
    """成败/意外判定器（纯函数式，独立可测）。"""

    def judge(self, exec_status: str, verify_diff: Optional[float] = None,
              expected_outcome: Optional[str] = None,
              timeout_ms: Optional[float] = None) -> dict:
        """
        判定一次操作的结果。

        Args:
            exec_status: success | failed | verify_failed | focus_blocked | simulated
            verify_diff: 动作前后帧差（无 = 无画面证据）
            expected_outcome: 预期结果描述（任一无变化说明）
            timeout_ms: 超时标志（>0 表示操作超时）

        Returns:
            {verdict, confidence, evidence}
              verdict ∈ success | partial | failure | unexpected
        """
        if timeout_ms is not None and timeout_ms > 0:
            return {"verdict": "unexpected",
                    "confidence": 0.8,
                    "evidence": [f"操作超时({timeout_ms:.0f}ms)无响应"]}

        if exec_status in FAILED_STATUSES:
            return {"verdict": "failure",
                    "confidence": 0.9,
                    "evidence": [f"exec_status={exec_status}"]}

        if exec_status == "success":
            if verify_diff is None:
                return {"verdict": "success", "confidence": 0.6,
                        "evidence": ["执行成功，无画面证据(verify_diff=None)"]}
            if verify_diff >= FRAME_DIFF_THRESHOLD:
                return {"verdict": "success", "confidence": 0.9,
                        "evidence": [f"执行成功且画面有响应(帧差={verify_diff:.1f}≥{FRAME_DIFF_THRESHOLD})"]}
            return {"verdict": "partial", "confidence": 0.7,
                    "evidence": [f"执行成功但画面无显著反馈(帧差={verify_diff:.1f}<{FRAME_DIFF_THRESHOLD})"]}

        return {"verdict": "unexpected", "confidence": 0.5,
                "evidence": [f"未知执行状态: {exec_status}"]}


class OperationMonitor:
    """操作监控：记录操作 → OutcomeJudge 判定 → ReflectionEvent（Event v1）。"""

    def __init__(self, on_operation: Optional[callable] = None,
                 on_reflection: Optional[callable] = None,
                 judge: Optional[OutcomeJudge] = None,
                 out_dir: str = ""):
        self.on_operation = on_operation
        self.on_reflection = on_reflection
        self.judge = judge or OutcomeJudge()
        self._out_dir = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "09_临时", "operation_events")
        self._op_evt_dir = self._out_dir
        self._persist_count = 0       # t41：持久化计数（每 N 次触发一次过期清理）
        self._ops: deque = deque(maxlen=OP_HISTORY_MAX)            # t42: 最近操作事件（内存，审计）
        self._reflections: deque = deque(maxlen=OP_HISTORY_MAX)    # t42: 最近反思事件（内存，审计）
        self._ref_by_op: dict = {}      # op_event_id -> reflection_event_id（关联索引）
        self._lock = threading.Lock()
        self._total_ops = 0
        self._total_reflections = 0
        # t41 启动清理：过期事件文件一次清（幂等，失败不崩）
        try:
            self.cleanup_old(retention_days=OP_EVENT_RETENTION_DAYS)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 操作记录
    # ------------------------------------------------------------------

    def record(self, action_type: str, params: Optional[dict] = None,
               exec_status: str = "success", verify_diff: Optional[float] = None,
               expected_outcome: Optional[str] = None,
               timeout_ms: Optional[float] = None,
               source: str = "simulated", context: Optional[dict] = None) -> dict:
        """
        记录一次操作并生成 OperationEvent（Event v1）。不注入真实键鼠。

        Args:
            source: 操作数据来源标注（D4：real 默认关；本模块只接受 simulated/external/
                    observation，绝不调用 real 注入）。缺省 simulated（显式标注，非真实注入）。
        """
        self._total_ops += 1
        if source not in ("simulated", "external", "observation"):
            source = "simulated"  # 安全兜底：不允许声称 real
        ctx = context or {}
        verdict = self.judge.judge(exec_status, verify_diff,
                                   expected_outcome, timeout_ms)

        evt = new_event(
            event_id=f"op_{uuid.uuid4().hex[:10]}",
            modality="action",                 # Event v1 模态枚举
            event_type="operation",            # Event v1 类型枚举
            source="self",                      # 自我操作来源
            sub_source="screen_ops",            # Event v1 子来源枚举
            ts=time.time(),
            source_ref={"seq": self._total_ops, "data_source": source},
            features={
                "action_type": action_type,
                "params": params or {},
                "exec_status": exec_status,
                "verify_diff": verify_diff,
                "frame_diff_threshold": FRAME_DIFF_THRESHOLD,
                "timeout_ms": timeout_ms,
            },
            content={
                "outcome": verdict["verdict"],
                "judge_evidence": verdict["evidence"],
                "expected_outcome": expected_outcome,
                "elapsed_ms": timeout_ms,
            },
            context={"scene": ctx.get("scene", "operation"),
                     "window": ctx.get("window", ""),
                     "related_event_ids": list(ctx.get("related_event_ids", []))},
            self_reference={"is_self": True, "actor": "self"},
            meta={"confidence": verdict["confidence"],
                  "alignment_status": "aligned", "learned": False},
        )

        ok, errors = validate_event(evt)
        if not ok:
            raise ValueError(f"OperationEvent 未通过 Event v1 校验: {errors}")

        with self._lock:
            self._ops.append(evt)
        self._persist(evt)

        # 反思触发：failure / partial / unexpected 判为新一次反思素材（success 的也记录但低优先）
        # 注意：事件已含 hash，==禁止==在生成后修改 evt（会致 hash 过期）。
        # 关联改由 monitor 级 _ref_by_op 索引维护（不污染已校验的事件内容）。
        if verdict["verdict"] in ("failure", "partial", "unexpected"):
            reflection = self.reflect(evt)
            self._ref_by_op[evt["event_id"]] = reflection["event_id"]
        if self.on_operation is not None:
            try:
                self.on_operation(evt)
            except Exception:
                pass
        return evt

    # ------------------------------------------------------------------
    # 反思
    # ------------------------------------------------------------------

    def reflect(self, op_event: dict) -> dict:
        """由 OperationEvent 生成 ReflectionEvent（Event v1）。"""
        self._total_reflections += 1
        op_features = op_event.get("features", {})
        content = op_event.get("content", {})
        verdict = content.get("outcome", "unknown")
        action_type = op_features.get("action_type", "?")

        # 候选原因（依判定证据启发）
        hypotheses = []
        evidence = content.get("judge_evidence", [])
        if verdict == "failure":
            hypotheses = ["执行失败/焦点被拦截", "动作参数或目标不可达", "底层执行异常"]
        elif verdict == "partial":
            hypotheses = ["动作已发但目标无响应/帧差不足",
                          "目标区域已变化但低于帧差阈值",
                          "界面延迟未在窗口内反馈"]
        elif verdict == "unexpected":
            hypotheses = ["操作超时或无预期反馈", "预期结果与实际画面不符"]
        else:
            hypotheses = ["操作成功，无需反思"]

        lesson = {
            "pattern": f"action:{action_type} -> outcome:{verdict}",
            "action": action_type,
            "outcome": verdict,
            "evidence": evidence,
            "recommendation": (
                "下次先检查焦点与目标可达性，再执行同类动作" if verdict in ("failure", "unexpected")
                else ("等待更长反馈窗口或以帧差阈值调整后再试" if verdict == "partial"
                      else "保持当前策略"),
            ),
        }

        evt = new_event(
            event_id=f"ref_{uuid.uuid4().hex[:10]}",
            modality="self",
            event_type="reflection",           # Event v1 类型枚举
            source="self",
            sub_source="screen_ops",
            ts=time.time(),
            source_ref={"operation_event_id": op_event.get("event_id", "")},
            features={"action_type": action_type, "verdict": verdict},
            content={
                "verdict": verdict,
                "error_hypotheses": hypotheses,
                "lesson": lesson,
            },
            context={"scene": "operation_reflection",
                     "related_event_ids": [op_event.get("event_id", "")]},
            self_reference={"is_self": True, "actor": "self"},
            meta={"confidence": op_event.get("meta", {}).get("confidence", 0.7),
                  "alignment_status": "aligned", "learned": False},
        )
        ok, errors = validate_event(evt)
        if not ok:
            raise ValueError(f"ReflectionEvent 未通过 Event v1 校验: {errors}")
        with self._lock:
            self._reflections.append(evt)
        self._persist(evt)
        if self.on_reflection is not None:
            try:
                self.on_reflection(evt)
            except Exception:
                pass
        return evt

    def _persist(self, evt: dict) -> None:
        """按日单文件追加（operations_YYYYMMDD.jsonl，每行一条事件）。

        2026-08-23 改：此前的"每操作独立 json"导致文件数爆炸（260 万/天）；
        改为按日一个 jsonl 文件 → 文件数恒定 ≈ 保留天数（30 个）。
        追加语义：open(fpath, "a") 每行一条；JSONL 容忍崩溃时尾部半行（下次跳过）。
        失败静默不崩；写入短促（每条 <1KB，毫秒级），与 cleanup 的 delete 由 per-file
        try/except 兜底（Windows 下撞占用则本次跳过、下次再清）。
        """
        try:
            os.makedirs(self._out_dir, exist_ok=True)
            day = time.strftime("%Y%m%d", time.localtime())
            fpath = os.path.join(self._out_dir, f"{OP_FILE_PREFIX}{day}.jsonl")
            with open(fpath, "a", encoding="utf-8") as f:
                f.write(json.dumps(evt, ensure_ascii=False) + "\n")
            # 后台节流清理（不进热路径）
            self._persist_count += 1
            if self._persist_count % OP_CLEANUP_EVERY == 0:
                self.cleanup_old(retention_days=OP_EVENT_RETENTION_DAYS)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # t41 护航·文件数上限：过期清理（幂等 / 失败不崩 / 不进热路径）
    # ------------------------------------------------------------------

    def cleanup_old(self, retention_days: int = OP_EVENT_RETENTION_DAYS) -> int:
        """清理 out_dir 下超过保留窗口的按日文件（operations_YYYYMMDD.jsonl）。

        2026-08-23 改为按文件名日期判龄（而非 mtime）：每日一个文件，窗口=N 天 →
        文件数恒定 ≤ N。同时兼容删除历史遗留的旧单文件 op_*/ref_*.json（mtime 判龄）。

        幂等：重复执行结果一致；单文件失败不中断；无文件/目录不存在 → 0。
        Returns: 删除文件数。
        """
        if retention_days <= 0:
            return 0
        cutoff_ts = time.time() - retention_days * 86400
        removed = 0
        try:
            if not os.path.isdir(self._out_dir):
                return 0
            for fname in os.listdir(self._out_dir):
                fpath = os.path.join(self._out_dir, fname)
                try:
                    if not os.path.isfile(fpath):
                        continue
                    # 按日文件：文件名日期 < 窗口边界 → 删除
                    if fname.startswith(OP_FILE_PREFIX) and fname.endswith(".jsonl"):
                        day_str = fname[len(OP_FILE_PREFIX):len(OP_FILE_PREFIX) + 8]
                        try:
                            day_ts = time.mktime(time.strptime(day_str, "%Y%m%d"))
                        except Exception:
                            day_ts = os.path.getmtime(fpath)   # 日期解析失败降级 mtime
                        if day_ts < cutoff_ts:
                            os.remove(fpath)
                            removed += 1
                        continue
                    # 历史遗留单文件（op_*/ref_*.json）：按 mtime 判龄兼容清理
                    if fname.endswith(".json") and os.path.getmtime(fpath) < cutoff_ts:
                        os.remove(fpath)
                        removed += 1
                except Exception:
                    continue   # 单个坏文件不中断清理（失败不崩）
        except Exception:
            pass
        return removed

    def history(self, limit: int = 50) -> list:
        with self._lock:
            return list(self._ops)[-limit:]

    def reflections(self, limit: int = 50) -> list:
        with self._lock:
            return list(self._reflections)[-limit:]

    def get_stats(self) -> dict:
        return {"total_ops": self._total_ops,
                "total_reflections": self._total_reflections,
                "out_dir": self._out_dir}


# =====================================================================
# 自测（python operation_monitor.py）
# =====================================================================

def _test():
    print("[TEST] operation_monitor.py — 操作监控与反思 自测")
    m = OperationMonitor()

    # 成功点开（有画面响应）
    ok_evt = m.record("click", {"x": 100, "y": 200}, exec_status="success",
                      verify_diff=28.5, expected_outcome="窗口打开",
                      source="observation", context={"window": "计算器"})
    assert ok_evt["content"]["outcome"] == "success", ok_evt["content"]
    print(f"  [OK] 成功点开 → {ok_evt['content']['outcome']}")

    # 失败点击（exec_status=failed）
    fail_evt = m.record("click", {"x": 1, "y": 1}, exec_status="failed",
                        verify_diff=None, source="observation", context={"window": "焦点拦截"})
    assert fail_evt["content"]["outcome"] == "failure", fail_evt["content"]
    print(f"  [OK] 失败点击 → {fail_evt['content']['outcome']}")

    # 超时（成功但无反馈 + 超时标）
    tout_evt = m.record("click", {"x": 50, "y": 50}, exec_status="success",
                        verify_diff=2.0, timeout_ms=8000.0, source="observation")
    assert tout_evt["content"]["outcome"] == "unexpected", tout_evt["content"]
    print(f"  [OK] 超时 → {tout_evt['content']['outcome']}")

    # 反思生成（failure/partial/unexpected 自动触发 reflect）
    assert m.get_stats()["total_reflections"] >= 2, "反思未生成"

    # 全部过 Event v1 校验
    for op in m.history():
        ok, _ = validate_event(op)
        assert ok, f"OperationEvent 过校验: {op['event_id']}"
    print(f"  [PASS] Operation/Reflection 事件全部通过 Event v1 校验；"
          f"反思 {m.get_stats()['total_reflections']} 条")
    print(f"  [PASS] operation_monitor 自测通过 (stats={m.get_stats()})")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()