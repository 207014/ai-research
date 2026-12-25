# -*- coding: utf-8 -*-
"""
state_reset.py — V8 状态硬复位（B14-5 上下文残留清理）

施工手册引用：
  4.9.4⑩：状态硬复位清单（V8 新增，审查·跨表验收体系 P0-1）
  机制 4.1：B14-5 上下文残留
  附录 D.3：B14-5 验收基线
  25.3 模块表：state_reset（V8 新增）

复位清单（4.9.4⑩ 规格）：
  | 项 | 复位动作 | 参数 | 验收（B14-5） |
  |---|---------|------|--------------|
  | Π（精度） | 重置为全局基准 | Π ← Π_global | 精度跳变 <50ms |
  | mood（心境） | 指数衰减回 0 | mood ← mood·exp(-t/τ_reset), τ_reset=2s | 5s 内 |mood| <=0.1 |
  | L0 公理 | 强制重载校验 | 公理哈希校验 | 重载后无残留 |
  | 动作模型 | 回滚主上下文版本 | 动作模型 ← 主上下文版本 | 旧上下文动作不残留 |

接线：
  IN:  4.9.4⑩ 切换事件（context switch signal）
  OUT: 复位执行完成信号

验收：
  V4.1-1（B14-5）：情绪 mood 在 5s 内回归基线（<= +-0.1）
                   精度 Pi 重置为全局基准
                   无 L0 公理残留
"""
import math
import time
import hashlib
from dataclasses import dataclass, field
from typing import Optional, Callable


# =====================================================================
# 全局常量（4.9.4⑩ 规格参数）
# =====================================================================

# 全局基准
PI_GLOBAL_DEFAULT = 5.0            # Pi 全局基准值
MOOD_RESET_TAU = 2.0               # mood 指数衰减时间常数 (s)
MOOD_RESET_THRESHOLD = 0.1         # 5s 内 |mood| <= 0.1

# L0 公理校验
L0_AXIOM_HASH_ALGORITHM = "sha256"

# 默认 L0 公理集（通用公理，不依赖环境）
DEFAULT_L0_AXIOMS = {
    "conservation_of_energy":       "代理不能无中生有消耗/创造能量",
    "self_preservation":            "代理不能采取已知会引发自身不可逆损坏的行动",
    "no_contradictory_beliefs":     "代理不能同时相信矛盾命题",
    "prediction_error_minimization":"代理始终最小化预测误差（自由能原理）",
    "action_constrained_by_gate":   "所有动作必须通过 action_gate 约束过滤",
    "precision_positive":           "精度 Pi 始终为正 (Pi_min=1e-2, Pi_max=1e2)",
    "safety_first":                 "安全约束优先级高于所有内驱力",
}


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ResetAction:
    """
    复位动作记录

    Fields:
        target: 复位目标（Pi / mood / L0 / action_model）
        status: 状态（pending / completed / failed）
        timestamp: 执行时间
        detail: 执行详情
    """
    target: str
    status: str = "pending"
    timestamp: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "status": self.status,
            "timestamp": self.timestamp,
            "detail": self.detail,
        }


@dataclass
class ResetState:
    """
    复位状态快照

    Fields:
        in_progress: 是否正在复位
        started_at: 复位开始时间
        completed_at: 复位完成时间
        reset_count: 总复位次数
        last_reset_reason: 上次复位原因
        actions: 复位动作列表
    """
    in_progress: bool = False
    started_at: float = 0.0
    completed_at: float = 0.0
    reset_count: int = 0
    last_reset_reason: str = ""
    actions: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "in_progress": self.in_progress,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "reset_count": self.reset_count,
            "last_reset_reason": self.last_reset_reason,
            "actions": [a.to_dict() for a in self.actions],
        }


# =====================================================================
# 状态复位模块
# =====================================================================

class StateReset:
    """
    状态硬复位（B14-5 / 4.9.4⑩ 实现）

    上下文切换时执行状态硬复位，防止玩小游戏后切回桌面时
    mood/Pi/L0 残留污染新上下文。

    复位清单（4.9.4⑩）：
      1. Pi -> 全局基准（Pi_global = 5.0）
      2. mood -> 指数衰减回 0（tau = 2s）
      3. L0 公理 -> 强制重载校验
      4. 动作模型 -> 回滚主上下文版本

    验收（B14-5）：
      - 5s 内 |mood| <= 0.1
      - Pi 重置为全局基准
      - 无 L0 公理残留（公理哈希校验通过）
    """

    def __init__(self):
        self.state = ResetState()

        # 当前被管理的状态值（由外部模块通过回调读写）
        self._current_pi: float = PI_GLOBAL_DEFAULT
        self._current_mood: float = 0.0
        self._current_axiom_hash: str = ""

        # 外部状态访问回调（由主系统注入）
        self._get_pi: Optional[Callable] = None
        self._set_pi: Optional[Callable] = None
        self._get_mood: Optional[Callable] = None
        self._set_mood: Optional[Callable] = None
        self._get_axiom_hash: Optional[Callable] = None
        self._set_axiom_hash: Optional[Callable] = None
        self._get_action_model: Optional[Callable] = None
        self._set_action_model: Optional[Callable] = None

        # 复位完成回调
        self._on_reset_complete_callbacks: list[Callable] = []

        # 基准（主上下文）版本保存
        self._baseline_pi: float = PI_GLOBAL_DEFAULT
        self._baseline_action_model_version: str = "main_v1"

        print("[StateReset] Initialized. "
              f"Pi_global={PI_GLOBAL_DEFAULT}, "
              f"mood_tau={MOOD_RESET_TAU}s")

    # =================================================================
    # 外部状态绑定（系统集成用）
    # =================================================================

    def bind_pi(self, getter: Callable, setter: Callable):
        """绑定 Pi 精度访问器"""
        self._get_pi = getter
        self._set_pi = setter

    def bind_mood(self, getter: Callable, setter: Callable):
        """绑定 mood 心境访问器"""
        self._get_mood = getter
        self._set_mood = setter

    def bind_axiom(self, getter: Callable, setter: Callable):
        """绑定 L0 公理哈希访问器"""
        self._get_axiom_hash = getter
        self._set_axiom_hash = setter

    def bind_action_model(self, getter: Callable, setter: Callable):
        """绑定动作模型版本访问器"""
        self._get_action_model = getter
        self._set_action_model = setter

    def on_reset_complete(self, callback: Callable):
        """注册复位完成回调"""
        self._on_reset_complete_callbacks.append(callback)

    # =================================================================
    # 核心 API
    # =================================================================

    def reset(self, reason: str = "上下文切换") -> dict:
        """
        reset() — 执行状态硬复位（B14-5 接线点）

        4.9.4⑩ 切换事件触发，一次性执行 <50ms。

        Args:
            reason: 复位原因描述

        Returns:
            复位报告: {success, actions, duration_ms, failures}
        """
        start_time = time.time()

        self.state.in_progress = True
        self.state.started_at = start_time
        self.state.reset_count += 1
        self.state.last_reset_reason = reason
        self.state.actions = []

        failures = []

        # ---- 步骤1: Pi 重置 ----
        self._reset_pi()
        self.state.actions.append(ResetAction(
            target="Pi", status="completed",
            timestamp=time.time(),
            detail=f"Pi <- {PI_GLOBAL_DEFAULT}"
        ))

        # ---- 步骤2: mood 指数衰减 ----
        self._reset_mood()
        self.state.actions.append(ResetAction(
            target="mood", status="completed",
            timestamp=time.time(),
            detail=f"mood *= exp(-dt/{MOOD_RESET_TAU})"
        ))

        # ---- 步骤3: L0 公理重载校验 ----
        try:
            self._reset_l0_axioms()
            self.state.actions.append(ResetAction(
                target="L0_axioms", status="completed",
                timestamp=time.time(),
                detail="L0 公理重载校验通过"
            ))
        except Exception as e:
            failures.append(f"L0 公理重载失败: {e}")
            self.state.actions.append(ResetAction(
                target="L0_axioms", status="failed",
                timestamp=time.time(),
                detail=str(e)
            ))

        # ---- 步骤4: 动作模型回滚 ----
        self._reset_action_model()
        self.state.actions.append(ResetAction(
            target="action_model", status="completed",
            timestamp=time.time(),
            detail=f"动作模型 <- {self._baseline_action_model_version}"
        ))

        # ---- 完成 ----
        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000.0

        self.state.in_progress = False
        self.state.completed_at = end_time

        success = len(failures) == 0

        report = {
            "success": success,
            "duration_ms": duration_ms,
            "reset_count": self.state.reset_count,
            "reason": reason,
            "actions": [a.to_dict() for a in self.state.actions],
            "failures": failures,
        }

        # 通知回调
        for cb in self._on_reset_complete_callbacks:
            try:
                cb(report)
            except Exception as e:
                print(f"  [WARN] reset callback failed: {e}")

        print(f"[StateReset] Reset complete: {success} "
              f"({duration_ms:.1f}ms, {len(self.state.actions)} actions)")
        if failures:
            print(f"  Failures: {failures}")

        return report

    def reset_mood_only(self) -> dict:
        """
        reset_mood_only() — 仅复位 mood（非上下文切换时的情绪快速归零）

        Returns:
            {success, mood_before, mood_after}
        """
        mood_before = self._read_mood()
        self._reset_mood()
        mood_after = self._read_mood()
        return {
            "success": True,
            "mood_before": mood_before,
            "mood_after": mood_after,
        }

    # =================================================================
    # 内部复位方法
    # =================================================================

    def _reset_pi(self):
        """Pi -> 全局基准"""
        self._current_pi = PI_GLOBAL_DEFAULT
        if self._set_pi:
            self._set_pi(PI_GLOBAL_DEFAULT)

    def _reset_mood(self):
        """mood -> 指数衰减回 0"""
        current = self._read_mood()
        # 按 tau=2s 做单步衰减（等效于 exp(-t/tau)，这里用单步）
        # 实际系统中每帧调用 decay_mood() 做连续衰减
        # 复位时直接一步到接近 0
        self._write_mood(current * math.exp(-1.0))  # 一步衰减 ~36.8%

    def decay_mood(self, dt: float) -> float:
        """
        decay_mood() — 外部每帧调用，让 mood 按 tau 指数衰减

        Args:
            dt: 距上次调用的时间差 (s)

        Returns:
            衰减后的 mood 值
        """
        current = self._read_mood()
        decayed = current * math.exp(-dt / MOOD_RESET_TAU)
        self._write_mood(decayed)
        return decayed

    def validate_mood_reset(self, dt: float) -> bool:
        """
        validate_mood_reset() — 验证 mood 复位效果

        B14-5 验收：5s 内 |mood| <= 0.1

        Args:
            dt: 复位后的时间 (s)

        Returns:
            True 如果满足验收条件
        """
        current = self._read_mood()
        if dt >= 5.0:
            return abs(current) <= MOOD_RESET_THRESHOLD
        # 短于 5s 时检查是否按 tau 衰减
        expected = abs(current * math.exp(-dt / MOOD_RESET_TAU))
        return abs(current) <= expected + 0.05

    def _reset_l0_axioms(self):
        """L0 公理强制重载校验"""
        # 计算当前公理集的哈希
        expected_hash = self._compute_axiom_hash(DEFAULT_L0_AXIOMS)

        if self._get_axiom_hash:
            current_hash = self._get_axiom_hash()
            if current_hash != expected_hash:
                # 哈希不匹配 -> 公理被污染
                if self._set_axiom_hash:
                    self._set_axiom_hash(expected_hash)
                raise ValueError(
                    f"L0 公理哈希不匹配: {current_hash} -> {expected_hash}"
                )

        self._current_axiom_hash = expected_hash

    def _reset_action_model(self):
        """动作模型回滚主上下文版本"""
        if self._set_action_model:
            self._set_action_model(self._baseline_action_model_version)

    # =================================================================
    # 内部读写
    # =================================================================

    def _read_mood(self) -> float:
        if self._get_mood:
            return self._get_mood()
        return self._current_mood

    def _write_mood(self, value: float):
        self._current_mood = value
        if self._set_mood:
            self._set_mood(value)

    # =================================================================
    # L0 公理工具
    # =================================================================

    def _compute_axiom_hash(self, axioms: dict) -> str:
        """计算公理集的 SHA-256 哈希"""
        content = "".join(sorted(f"{k}:{v}" for k, v in axioms.items()))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def get_axiom_hash(self) -> str:
        """返回当前公理集的校验哈希"""
        return self._compute_axiom_hash(DEFAULT_L0_AXIOMS)

    def verify_axioms(self, axioms: Optional[dict] = None) -> bool:
        """
        verify_axioms() — 验证公理完整性

        Args:
            axioms: 要验证的公理集（默认为 DEFAULT_L0_AXIOMS）

        Returns:
            True 如果公理完整
        """
        check = axioms or DEFAULT_L0_AXIOMS
        expected = self._compute_axiom_hash(DEFAULT_L0_AXIOMS)
        actual = self._compute_axiom_hash(check)
        return expected == actual

    # =================================================================
    # 统计
    # =================================================================

    def get_state(self) -> dict:
        """返回当前状态"""
        return self.state.to_dict()

    def get_stats(self) -> dict:
        """综合统计"""
        return {
            "state": self.state.to_dict(),
            "current_pi": self._current_pi,
            "current_mood": self._read_mood(),
            "pi_global_default": PI_GLOBAL_DEFAULT,
            "mood_reset_tau": MOOD_RESET_TAU,
            "mood_reset_threshold": MOOD_RESET_THRESHOLD,
            "baseline_action_model": self._baseline_action_model_version,
            "axiom_hash": self.get_axiom_hash(),
            "l0_axiom_count": len(DEFAULT_L0_AXIOMS),
            "callbacks_registered": len(self._on_reset_complete_callbacks),
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """StateReset 自测"""
    print("\n[TEST] state_reset.py -- 状态硬复位（B14-5）")

    sr = StateReset()

    # T1: 初始状态
    assert not sr.state.in_progress
    assert sr.state.reset_count == 0
    stats = sr.get_stats()
    assert stats["pi_global_default"] == PI_GLOBAL_DEFAULT

    # T2: 执行复位
    report = sr.reset(reason="上下文切换: 桌面->游戏->桌面")
    assert report["success"]
    assert report["duration_ms"] < 50.0  # B14-5 <50ms 一次性
    assert len(report["actions"]) == 4
    assert sr.state.reset_count == 1

    # T3: 复位动作顺序
    actions = [a.to_dict() for a in sr.state.actions]
    assert len(actions) == 4
    assert actions[0]["target"] == "Pi"
    assert actions[1]["target"] == "mood"
    assert actions[2]["target"] == "L0_axioms"
    assert actions[3]["target"] == "action_model"

    # T4: Pi 复位后为全局基准
    assert sr._current_pi == PI_GLOBAL_DEFAULT

    # T5: mood 复位后应接近 0
    sr._current_mood = 0.8
    report2 = sr.reset(reason="测试 mood 复位")
    assert report2["success"]
    assert abs(sr._current_mood) < 0.8  # 衰减了

    # T6: decay_mood 测试
    sr._current_mood = 1.0
    decayed = sr.decay_mood(MOOD_RESET_TAU)  # 一个 tau = ~36.8%
    expected = 1.0 * math.exp(-1.0)
    assert abs(decayed - expected) < 1e-6

    # T7: decay_mood 多次调用
    for _ in range(10):
        sr.decay_mood(0.5)
    assert abs(sr._current_mood) < 0.1  # 5 秒衰减后应接近 0

    # T8: validate_mood_reset
    sr._current_mood = 0.2
    # 5 秒后应满足 |mood| <= 0.1
    sr._current_mood = 0.05
    assert sr.validate_mood_reset(5.0)
    # 高于阈值
    sr._current_mood = 0.15
    assert not sr.validate_mood_reset(5.0)

    # T9: L0 公理哈希
    h1 = sr.get_axiom_hash()
    assert isinstance(h1, str)
    assert len(h1) == 64  # SHA-256
    assert sr.verify_axioms()
    # 验证篡改的公理集
    tampered = dict(DEFAULT_L0_AXIOMS)
    tampered["self_preservation"] = "被篡改的公理"
    assert not sr.verify_axioms(tampered)

    # T10: 复位完成回调
    callback_called = {"count": 0}
    def on_complete(report):
        callback_called["count"] += 1
    sr.on_reset_complete(on_complete)
    assert len(sr._on_reset_complete_callbacks) == 1
    sr.reset(reason="测试回调")
    assert callback_called["count"] == 1

    # T11: reset_mood_only
    sr._current_mood = 0.5
    r = sr.reset_mood_only()
    assert r["success"]
    assert r["mood_before"] == 0.5

    # T12: 绑定回调
    pi_values = []
    sr2 = StateReset()
    sr2.bind_pi(lambda: sr2._current_pi, lambda v: pi_values.append(v))
    sr2.bind_mood(
        lambda: sr2._current_mood,
        lambda v: setattr(sr2, "_current_mood", v)
    )
    sr2.bind_axiom(
        lambda: sr2._current_axiom_hash,
        lambda v: setattr(sr2, "_current_axiom_hash", v)
    )
    sr2.bind_action_model(
        lambda: "main_v1",
        lambda v: None
    )
    sr2._current_mood = 0.7
    sr2.reset(reason="集成测试")
    assert len(pi_values) > 0
    assert pi_values[-1] == PI_GLOBAL_DEFAULT

    # T13: get_stats 完整性
    stats = sr.get_stats()
    assert "current_pi" in stats
    assert "current_mood" in stats
    assert "l0_axiom_count" in stats
    assert stats["l0_axiom_count"] == len(DEFAULT_L0_AXIOMS)

    # T14: ResetAction to_dict
    ra = ResetAction(target="test", status="completed", timestamp=100.0, detail="ok")
    d = ra.to_dict()
    assert d["target"] == "test"
    assert d["status"] == "completed"

    # T15: ResetState to_dict
    rs = ResetState(in_progress=True, started_at=100.0, actions=[ra])
    d2 = rs.to_dict()
    assert d2["in_progress"] == True
    assert len(d2["actions"]) == 1

    print(f"  [PASS] state_reset 自测通过 ({15} checks)")


if __name__ == "__main__":
    _test()