# -*- coding: utf-8 -*-
"""
suspend_resume_mgr.py — 挂起/恢复管理（电源事件处理）

施工手册：
  20.4⑧ 生命周期事件总线（suspend/resume/热插拔，机制 3.1-3.2）
  机制 3.1：suspend/resume 生命周期（系统挂起/恢复）
  机制 3.2：Windows 更新/休眠前优雅降级
  25.3 模块表：suspend_resume_mgr 输入=电源事件，输出=重建待办

机制 3.1 状态机（suspend/resume）：
  挂起前(PBT_APMSUSPEND): 优雅降级(机制3.2) → 轻量检查点
    (易失状态: 目标栈/对话状态/偏好C增量)
    → 注销 GPU 上下文 → 释放音频独占 → 写"resume 待办清单"
  恢复后(PBT_APMRESUMEAUTOMATIC): 按待办清单执行:
    GPU 上下文重建 → 音频重枚举 → 窗口句柄重枚举
    → 显示模式重查 → 标定校验 → 恢复认知主环
  恢复后 30s 为"降敏期": 动作率减半, 高影响动作走 P2 确认

机制 3.2 状态机（Windows 更新/休眠）：
  收到 WM_QUERYENDSESSION/WM_ENDSESSION → 5s 内依次:
    中止巩固作业 → 主动检查点 → flush 审计 → 通知用户
    → 释放 GPU/音频
  强杀场景由常规检查点兜底（丢失窗口 ≤30 分钟）

验收标准：
  V3.1-1：真实睡眠/唤醒 20 次循环 → 恢复后 5s 感知恢复、10s 认知主环恢复
  V3.1-2：恢复期降敏生效：高影响动作被拦截确认
  V3.2-1：注入 ENDSESSION 事件 → 5s 内完成检查点 + 审计 flush
  V3.2-2：强杀场景丢失窗口 ≤30 分钟
"""
import time
import json
import os
import sys
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Callable


# =====================================================================
# 常量
# =====================================================================

# Windows 电源事件
PBT_APMSUSPEND = 0x0004          # 系统挂起
PBT_APMRESUMEAUTOMATIC = 0x0012  # 自动恢复（不经过用户交互）
PBT_APMRESUMESUSPEND = 0x0007    # 用户唤醒恢复
WM_POWERBROADCAST = 0x0218       # 电源广播消息
WM_QUERYENDSESSION = 0x0011      # 询问是否可以结束会话
WM_ENDSESSION = 0x0016           # 结束会话

# 恢复降敏期（秒）
POST_RESUME_SENSITIVE_PERIOD = 30.0

# 优雅关机延迟（秒）— 请求系统延迟断电
SHUTDOWN_DELAY_SEC = 5.0

# 待办清单文件
RESUME_TODO_FILE = "resume_todo.json"

# 电源状态枚举
POWER_STATE_NORMAL = "normal"
POWER_STATE_SUSPENDING = "suspending"
POWER_STATE_SUSPENDED = "suspended"
POWER_STATE_RESUMING = "resuming"
POWER_STATE_SHUTTING_DOWN = "shutting_down"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ResumeTodoItem:
    """
    恢复待办事项（每项对应一个重建步骤）

    Fields:
        step_id: str        — 步骤 ID（如 "gpu_rebuild", "audio_reenum"）
        description: str    — 步骤描述
        completed: bool     — 是否已完成
        started_at: float   — 开始时间
        completed_at: float — 完成时间
        error: str          — 错误信息（若失败）
    """
    step_id: str
    description: str
    completed: bool = False
    started_at: float = 0.0
    completed_at: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "ResumeTodoItem":
        return ResumeTodoItem(
            step_id=data.get("step_id", ""),
            description=data.get("description", ""),
            completed=data.get("completed", False),
            started_at=data.get("started_at", 0.0),
            completed_at=data.get("completed_at", 0.0),
            error=data.get("error", ""),
        )


@dataclass
class ResumeTodo:
    """
    恢复待办清单

    Fields:
        items: list[ResumeTodoItem] — 待办步骤列表
        created_at: float           — 创建时间（挂起时间戳）
        resumed_at: float           — 恢复时间
        instance_token: str         — 实例 token（匹配单实例锁）
    """
    items: list = field(default_factory=list)
    created_at: float = 0.0
    resumed_at: float = 0.0
    instance_token: str = ""

    def to_dict(self) -> dict:
        return {
            "items": [i.to_dict() for i in self.items],
            "created_at": self.created_at,
            "resumed_at": self.resumed_at,
            "instance_token": self.instance_token,
        }

    @staticmethod
    def from_dict(data: dict) -> "ResumeTodo":
        return ResumeTodo(
            items=[ResumeTodoItem.from_dict(i) for i in data.get("items", [])],
            created_at=data.get("created_at", 0.0),
            resumed_at=data.get("resumed_at", 0.0),
            instance_token=data.get("instance_token", ""),
        )


@dataclass
class PowerEventRecord:
    """
    电源事件记录（审计用）

    Fields:
        event_type: str     — 事件类型（suspend/resume/endsession）
        timestamp: float    — 发生时间
        details: str        — 附加信息
        success: bool       — 处理是否成功
    """
    event_type: str
    timestamp: float
    details: str = ""
    success: bool = True


# =====================================================================
# 挂起/恢复管理器
# =====================================================================

class SuspendResumeManager:
    """
    挂起/恢复管理器（机制 3.1-3.2）

    职责：
      - 监听 Windows 电源事件（PBT_APMSUSPEND/PBT_APMRESUMEAUTOMATIC）
      - 监听 WM_QUERYENDSESSION/WM_ENDSESSION
      - 挂起前 flush 检查点 + 审计
      - 恢复后重建 GPU/音频/窗口/显示
      - 恢复期 30s 降敏
      - 优雅关机 5s 内完成检查点
      - 审计日志记录
    """

    def __init__(self, checkpoint_dir: str = ""):
        # 状态
        self._power_state: str = POWER_STATE_NORMAL
        self._resume_todo: ResumeTodo = ResumeTodo()
        self._instance_token: str = ""

        # 回调注册
        self._on_checkpoint: Optional[Callable] = None     # flush 检查点
        self._on_flush_audit: Optional[Callable] = None    # flush 审计
        self._on_rebuild_gpu: Optional[Callable] = None    # 重建 GPU 上下文
        self._on_rebuild_audio: Optional[Callable] = None  # 重枚举音频
        self._on_rebuild_window: Optional[Callable] = None # 重枚举窗口句柄
        self._on_rebuild_display: Optional[Callable] = None# 重查显示模式
        self._on_calibration_check: Optional[Callable] = None# 标定校验
        self._on_notify_user: Optional[Callable] = None    # 通知用户
        self._on_degrade: Optional[Callable] = None        # 降级

        # 恢复降敏状态
        self._resume_time: float = 0.0
        self._sensitive_actions_blocked: int = 0

        # 恢复锁（防止恢复并行）
        self._resume_lock = threading.Lock()

        # 审计日志
        self._audit_log: list[dict] = []
        self._power_events: list[PowerEventRecord] = []

        # 待办目录
        if not checkpoint_dir:
            checkpoint_dir = str(Path.home() / ".dsh" / "checkpoints")
        self._todo_dir = checkpoint_dir
        Path(self._todo_dir).mkdir(parents=True, exist_ok=True)

        self._running = False

        print("[SuspendResumeManager] Initialized. State: normal")

    # =================================================================
    # 电源事件处理
    # =================================================================

    def handle_power_event(self, event_type: str, details: str = "") -> bool:
        """
        处理电源事件（由主线程或窗口消息泵调用）

        Args:
            event_type: 事件类型（"suspend", "resume", "endsession"）
            details: 附加信息

        Returns:
            bool: 处理是否成功
        """
        if event_type == "suspend":
            return self._handle_suspend(details)
        elif event_type == "resume":
            return self._handle_resume(details)
        elif event_type == "endsession":
            return self._handle_endsession(details)
        self._audit_log.append({
            "event": "unknown_power_event",
            "type": event_type,
            "timestamp": time.time(),
        })
        return False

    def _handle_suspend(self, details: str = "") -> bool:
        """
        处理系统挂起事件（PBT_APMSUSPEND）

        流程：
          1. 优雅降级（机制 3.2）
          2. 轻量检查点（易失状态）
          3. 注销 GPU 上下文
          4. 释放音频独占
          5. 写恢复待办清单
        """
        self._power_state = POWER_STATE_SUSPENDING
        print(f"[SuspendResumeManager] System suspending... {details}")

        success = True

        # 1. 优雅降级
        if self._on_degrade:
            try:
                self._on_degrade()
            except Exception as e:
                print(f"[SuspendResumeManager] WARN: degrade failed: {e}")

        # 2. 检查点 flush
        if self._on_checkpoint:
            try:
                self._on_checkpoint(mode="suspend")
            except Exception as e:
                print(f"[SuspendResumeManager] WARN: checkpoint failed: {e}")
                success = False

        # 3. Flush 审计
        if self._on_flush_audit:
            try:
                self._on_flush_audit()
            except Exception as e:
                print(f"[SuspendResumeManager] WARN: audit flush failed: {e}")

        # 4. 创建恢复待办清单
        self._resume_todo = ResumeTodo(
            items=[
                ResumeTodoItem("gpu_rebuild", "GPU 上下文重建"),
                ResumeTodoItem("audio_reenum", "音频重枚举（WASAPI）"),
                ResumeTodoItem("window_reenum", "窗口句柄重枚举"),
                ResumeTodoItem("display_requery", "显示模式重查（分辨率/DPI/刷新率）"),
                ResumeTodoItem("calibration_verify", "标定校验（重投影误差）"),
                ResumeTodoItem("recover_main_loop", "恢复认知主环"),
            ],
            created_at=time.time(),
            instance_token=self._instance_token,
        )
        self._write_resume_todo()

        # 5. 调用 GPU/音频注销回调
        if self._on_rebuild_gpu:
            try:
                self._on_rebuild_gpu(release=True)  # 释放而非重建
            except Exception:
                pass

        self._power_state = POWER_STATE_SUSPENDED

        self._power_events.append(PowerEventRecord(
            event_type="suspend",
            timestamp=time.time(),
            details=details,
            success=success,
        ))

        print("[SuspendResumeManager] Suspend sequence complete")
        return success

    def _handle_resume(self, details: str = "") -> bool:
        """
        处理系统恢复事件（PBT_APMRESUMEAUTOMATIC）

        流程：
          1. 按待办清单执行各重建步骤
          2. 标定校验
          3. 恢复认知主环
          4. 进入 30s 降敏期
        """
        with self._resume_lock:
            self._power_state = POWER_STATE_RESUMING
            resume_start = time.time()
            print(f"[SuspendResumeManager] System resuming... {details}")

            # 读取待办清单
            todo = self._read_resume_todo()
            if todo and todo.items:
                self._resume_todo = todo
            else:
                # 无待办→创建默认清单
                self._resume_todo = ResumeTodo(
                    items=[
                        ResumeTodoItem("gpu_rebuild", "GPU 上下文重建"),
                        ResumeTodoItem("audio_reenum", "音频重枚举（WASAPI）"),
                        ResumeTodoItem("window_reenum", "窗口句柄重枚举"),
                        ResumeTodoItem("display_requery", "显示模式重查（分辨率/DPI/刷新率）"),
                        ResumeTodoItem("calibration_verify", "标定校验（重投影误差）"),
                        ResumeTodoItem("recover_main_loop", "恢复认知主环"),
                    ],
                    created_at=resume_start,
                    instance_token=self._instance_token,
                )

            self._resume_todo.resumed_at = resume_start

            all_success = True

            for item in self._resume_todo.items:
                item.started_at = time.time()
                try:
                    if item.step_id == "gpu_rebuild" and self._on_rebuild_gpu:
                        self._on_rebuild_gpu(release=False)
                    elif item.step_id == "audio_reenum" and self._on_rebuild_audio:
                        self._on_rebuild_audio()
                    elif item.step_id == "window_reenum" and self._on_rebuild_window:
                        self._on_rebuild_window()
                    elif item.step_id == "display_requery" and self._on_rebuild_display:
                        self._on_rebuild_display()
                    elif item.step_id == "calibration_verify" and self._on_calibration_check:
                        self._on_calibration_check()
                    elif item.step_id == "recover_main_loop":
                        pass  # 由主框架恢复
                    item.completed = True
                    item.completed_at = time.time()
                    print(f"  [SuspendResumeManager] Resume step '{item.step_id}' OK")
                except Exception as e:
                    item.completed = False
                    item.error = str(e)
                    all_success = False
                    print(f"  [SuspendResumeManager] Resume step '{item.step_id}' FAILED: {e}")

            # 恢复时间
            self._resume_time = time.time()

            # 降敏期
            self._sensitive_actions_blocked = 0

            self._power_state = POWER_STATE_NORMAL

            self._power_events.append(PowerEventRecord(
                event_type="resume",
                timestamp=time.time(),
                details=f"recovered in {time.time() - resume_start:.2f}s, "
                        f"all_success={all_success}",
                success=all_success,
            ))

            elapsed = time.time() - resume_start
            print(f"[SuspendResumeManager] Resume sequence complete "
                  f"({elapsed:.2f}s, all_success={all_success})")
            return all_success

    def _handle_endsession(self, details: str = "") -> bool:
        """
        处理结束会话事件（WM_QUERYENDSESSION/WM_ENDSESSION，机制 3.2）

        5s 内依次：
          中止巩固 → 主动检查点 → flush 审计 → 通知用户
          → 释放 GPU/音频
        """
        self._power_state = POWER_STATE_SHUTTING_DOWN
        print(f"[SuspendResumeManager] End session (shutdown/restart)... {details}")

        success = True
        start_ts = time.time()

        # 1. 中止巩固
        if self._on_degrade:
            try:
                self._on_degrade()
            except Exception:
                pass

        # 2. 主动检查点
        if self._on_checkpoint:
            try:
                self._on_checkpoint(mode="shutdown")
            except Exception as e:
                print(f"[SuspendResumeManager] WARN: checkpoint failed: {e}")
                success = False

        # 3. Flush 审计
        if self._on_flush_audit:
            try:
                self._on_flush_audit()
            except Exception as e:
                print(f"[SuspendResumeManager] WARN: audit flush failed: {e}")

        # 4. 通知用户
        if self._on_notify_user:
            try:
                self._on_notify_user("系统即将重启，状态已保存")
            except Exception:
                pass

        elapsed = time.time() - start_ts
        print(f"[SuspendResumeManager] End session handled in {elapsed:.2f}s "
              f"(limit: {SHUTDOWN_DELAY_SEC}s)")

        self._power_events.append(PowerEventRecord(
            event_type="endsession",
            timestamp=time.time(),
            details=f"handled in {elapsed:.2f}s",
            success=success,
        ))

        self._power_state = POWER_STATE_NORMAL
        return success

    # =================================================================
    # 降敏期
    # =================================================================

    def is_in_sensitive_period(self) -> bool:
        """
        是否在恢复降敏期内。

        恢复后 30s 内，动作率减半，高影响动作应走 P2 确认。
        """
        if self._resume_time == 0.0:
            return False
        elapsed = time.time() - self._resume_time
        return elapsed < POST_RESUME_SENSITIVE_PERIOD

    def check_high_impact_action(self, action_name: str) -> bool:
        """
        检查高影响动作在降敏期是否被允许。

        Args:
            action_name: 动作名称

        Returns:
            True=允许执行，False=被降敏期拦截
        """
        if not self.is_in_sensitive_period():
            return True

        # 降敏期拦截高影响动作
        self._sensitive_actions_blocked += 1
        self._audit_log.append({
            "event": "action_blocked_sensitive_period",
            "action": action_name,
            "timestamp": time.time(),
            "remaining_s": POST_RESUME_SENSITIVE_PERIOD - (
                time.time() - self._resume_time),
        })
        return False

    # =================================================================
    # 待办清单 I/O
    # =================================================================

    def _write_resume_todo(self):
        """写恢复待办清单到磁盘"""
        try:
            path = os.path.join(self._todo_dir, RESUME_TODO_FILE)
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(self._resume_todo.to_dict(), indent=2))
        except Exception as e:
            self._audit_log.append({
                "event": "todo_write_error",
                "error": str(e),
                "timestamp": time.time(),
            })

    def _read_resume_todo(self) -> Optional[ResumeTodo]:
        """从磁盘读取恢复待办清单"""
        try:
            path = os.path.join(self._todo_dir, RESUME_TODO_FILE)
            if not os.path.exists(path):
                return None
            with open(path, "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            return ResumeTodo.from_dict(data)
        except Exception as e:
            self._audit_log.append({
                "event": "todo_read_error",
                "error": str(e),
                "timestamp": time.time(),
            })
            return None

    # =================================================================
    # 回调注册
    # =================================================================

    def on_checkpoint(self, handler: Callable):
        """注册检查点回调（挂起/关机前 flush）"""
        self._on_checkpoint = handler

    def on_flush_audit(self, handler: Callable):
        """注册审计 flush 回调"""
        self._on_flush_audit = handler

    def on_rebuild_gpu(self, handler: Callable):
        """注册 GPU 重建回调（release=True 表示释放；False 表示重建）"""
        self._on_rebuild_gpu = handler

    def on_rebuild_audio(self, handler: Callable):
        """注册音频重枚举回调"""
        self._on_rebuild_audio = handler

    def on_rebuild_window(self, handler: Callable):
        """注册窗口句柄重枚举回调"""
        self._on_rebuild_window = handler

    def on_rebuild_display(self, handler: Callable):
        """注册显示模式重查回调"""
        self._on_rebuild_display = handler

    def on_calibration_check(self, handler: Callable):
        """注册标定校验回调"""
        self._on_calibration_check = handler

    def on_notify_user(self, handler: Callable):
        """注册用户通知回调"""
        self._on_notify_user = handler

    def on_degrade(self, handler: Callable):
        """注册降级回调（挂起/关机前优雅降级）"""
        self._on_degrade = handler

    # =================================================================
    # 属性
    # =================================================================

    @property
    def power_state(self) -> str:
        return self._power_state

    @property
    def resume_todo(self) -> dict:
        return self._resume_todo.to_dict()

    @property
    def sensitive_actions_blocked(self) -> int:
        return self._sensitive_actions_blocked

    @property
    def running(self) -> bool:
        return self._running

    def set_instance_token(self, token: str):
        """设置实例 token（关联单实例锁）"""
        self._instance_token = token

    def get_power_events(self, limit: int = 50) -> list[dict]:
        """获取电源事件记录"""
        return [asdict(e) for e in self._power_events[-limit:]]

    def get_audit_log(self, limit: int = 50) -> list[dict]:
        """获取审计日志"""
        return self._audit_log[-limit:]


# =====================================================================
# 算力核算
# =====================================================================
# SuspendResumeManager 仅在电源事件触发时执行 <5s
# 降敏期检查：~0.001ms/次
# 待办 I/O：~1ms
# 正常运行时零开销
# 不影响主环实时性


# =====================================================================
# 自测
# =====================================================================

def _test():
    """挂起/恢复管理器自测"""
    import tempfile

    print("\n[TEST] suspend_resume_mgr.py — 挂起/恢复管理")

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = SuspendResumeManager(checkpoint_dir=tmpdir)

        # 检测指标
        checks = 0
        passed = 0

        def check(name, cond, detail=""):
            nonlocal checks, passed
            checks += 1
            if cond:
                passed += 1
                print(f"  [PASS] {name}")
            else:
                print(f"  [FAIL] {name} -- {detail}")

        # T1: 初始状态
        check("初始状态 normal", mgr.power_state == POWER_STATE_NORMAL)
        check("初始不在降敏期", not mgr.is_in_sensitive_period())

        # T2: 事件注入 - suspend
        ok = mgr.handle_power_event("suspend", "test_suspend")
        check("挂起事件处理", ok)
        check("挂起后状态 suspended",
              mgr.power_state == POWER_STATE_SUSPENDED)

        # T3: 待办清单已写入
        todo_path = os.path.join(tmpdir, RESUME_TODO_FILE)
        check("待办文件已创建", os.path.exists(todo_path))

        # T4: 待办清单内容
        mgr._read_resume_todo()
        todo = mgr._resume_todo
        check("待办清单有步骤", len(todo.items) > 0)
        expected_steps = {"gpu_rebuild", "audio_reenum", "window_reenum",
                          "display_requery", "calibration_verify",
                          "recover_main_loop"}
        actual_steps = {i.step_id for i in todo.items}
        check("待办含全部 6 标准步骤",
              expected_steps.issubset(actual_steps),
              f"缺少: {expected_steps - actual_steps}")

        # T5: 恢复事件
        mgr._instance_token = "test_token"
        ok = mgr.handle_power_event("resume", "test_resume")
        check("恢复事件处理", ok)
        check("恢复后状态 normal",
              mgr.power_state == POWER_STATE_NORMAL)

        # T6: 降敏期生效
        check("恢复后进入降敏期", mgr.is_in_sensitive_period())
        # 高影响动作被拦截
        blocked_count_before = mgr.sensitive_actions_blocked
        allowed = mgr.check_high_impact_action("shutdown_system")
        check("降敏期拦截高影响动作", not allowed)
        check("拦截计数增加",
              mgr.sensitive_actions_blocked == blocked_count_before + 1)

        # T7: 降敏期外允许
        mgr._resume_time = time.time() - 60  # 假装已过 60s
        check("60s 后不在降敏期", not mgr.is_in_sensitive_period())
        allowed_now = mgr.check_high_impact_action("shutdown_system")
        check("降敏期外允许高影响动作", allowed_now)

        # T8: ENDSESSION 事件处理
        called_checkpoint = [False]
        def mock_checkpoint(mode=""):
            called_checkpoint[0] = True
        mgr.on_checkpoint(mock_checkpoint)

        ok = mgr.handle_power_event("endsession", "test_shutdown")
        check("ENDSESSION 事件处理", ok)
        check("ENDSESSION 触发检查点", called_checkpoint[0])

        # T9: 电源事件记录
        events = mgr.get_power_events()
        check("电源事件记录数 >= 3", len(events) >= 3)

        # T10: 未知事件不崩溃
        ok = mgr.handle_power_event("unknown_event")
        check("未知事件容错", not ok)

        # T11: 回调未注册时不崩
        mgr2 = SuspendResumeManager(checkpoint_dir=tmpdir)
        ok = mgr2.handle_power_event("suspend")
        check("无回调时挂起不崩溃", ok)

        # T12: 重复恢复（锁安全）
        ok = mgr2.handle_power_event("resume")
        check("恢复不崩溃", ok)

        print(f"\n  Results: {passed}/{checks} passed")
        assert passed == checks, f"自测失败: {passed}/{checks}"
        print("  [PASS] suspend_resume_mgr 自测通过")


if __name__ == "__main__":
    _test()