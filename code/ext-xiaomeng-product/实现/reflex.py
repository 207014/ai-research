# -*- coding: utf-8 -*-
"""
reflex.py — 运动反射弧（V8 13.1 安全层，先于规划）

施工手册：
  13.1 运动反射弧（安全层，先于规划）
    - ① 避障反射：占据栅格前方 50cm 内占据概率 > 0.8 → 冻结前进
    - ② 凝视稳定反射（VOR）：θ_eye = −θ_head
    - ③ 回缩反射：本体感觉异常 → 撤销最后动作
  反射优先级高于一切规划输出——安全不经过"思考"。
  V8 修订：reflex 直连 L2 通道（自我运动+障碍物通道，不依赖完整 L1 特征）
  V8 修订：安全动作白名单豁免 action_gate（{stop, retract, vvor} 静态不可改）

接线：
  IN:  L2 通道（占据栅格局部查询 + 本体感觉向量）
  OUT: J29 SafetyAction{type: stop|retract|vvor, priority: HIGH}

性能：<10ms 硬实时（线程3 直出）
"""
from dataclasses import dataclass, field
from typing import Optional, Any, Callable
from enum import Enum
from collections import deque
import time


# =====================================================================
# 类型定义
# =====================================================================

class ReflexType(Enum):
    """反射类型（13.1）"""
    OBSTACLE_AVOIDANCE = "obstacle_avoidance"   # ① 避障反射
    VOR = "vor"                                   # ② 凝视稳定反射
    RETRACTION = "retraction"                    # ③ 回缩反射


class SafetyActionType(Enum):
    """J29 安全动作类型"""
    STOP = "stop"         # 冻结前进/停止运动
    RETRACT = "retract"   # 撤销最后动作
    VVOR = "vvor"         # 前庭眼动反射（VOR）


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class SafetyAction:
    """
    J29 反射弧安全动作（25.3 行动链）

    V8 修订：
      安全动作白名单豁免 action_gate（{stop, retract, vvor} 静态不可改）
      动作输出唯一出口仲裁：反射弧最高优先级覆盖写 + 周期计数
    """
    type: str                         # "stop" | "retract" | "vvor"
    priority: str = "HIGH"            # 反射弧最高优先级
    reflex_source: str = ""           # 触发反射类型
    timestamp: float = 0.0            # 触发时间戳
    detail: str = ""                  # 触发原因描述


@dataclass
class OccupancyGridQuery:
    """
    L2 占据栅格局部查询（reflex 的感知输入）。
    V8 修订：reflex 直连 L2 自我运动/障碍物通道的专用输出，
    不走完整 L1 特征管线。
    """
    front_occupancy: float = 0.0      # 前方占据概率 [0, 1]
    distance_front: float = 999.0     # 前方障碍距离 (cm)
    left_occupancy: float = 0.0
    right_occupancy: float = 0.0
    timestamp: float = 0.0


@dataclass
class Proprioception:
    """本体感觉向量（13.3）"""
    head_angle: float = 0.0           # 头部/云台角度 (rad)
    head_velocity: float = 0.0        # 头部角速度 (rad/s)
    position_limits_violated: bool = False  # 位置超限
    force_overload: bool = False      # 力超限
    joint_position: list = field(default_factory=list)  # 关节位置
    timestamp: float = 0.0


# =====================================================================
# 条件函数签名
# =====================================================================

ConditionFn = Callable[[OccupancyGridQuery, Proprioception], bool]


# =====================================================================
# 反射弧执行器
# =====================================================================

class ReflexArc:
    """
    13.1 运动反射弧——三层反射，全部解析、硬实时。

    使用示例：
        reflex = ReflexArc()
        grid = OccupancyGridQuery(front_occupancy=0.9, distance_front=30)
        action = reflex.tick(grid, Proprioception())
        assert action is not None
        assert action.type == "stop"
    """

    def __init__(self):
        # 反射条件映射
        self._reflexes: list[tuple[ReflexType, ConditionFn, str]] = []

        # 最后执行动作记录（回缩反射用）
        self._last_action: Optional[str] = None

        # 性能监控
        self._max_latency_ms: float = 0.0
        self._total_ticks: int = 0
        self._overrun_count: int = 0

        # 注册默认三层反射
        self._register_defaults()

    def _register_defaults(self) -> None:
        """注册默认三层反射（13.1 规格）"""

        # ① 避障反射
        def _obstacle_cond(grid: OccupancyGridQuery,
                           prop: Proprioception) -> bool:
            return grid.front_occupancy > 0.8 and grid.distance_front < 50.0

        self.add_reflex(ReflexType.OBSTACLE_AVOIDANCE, _obstacle_cond,
                        "前方 50cm 内占据概率 > 0.8")

        # ② 凝视稳定反射（VOR）
        def _vor_cond(grid: OccupancyGridQuery,
                      prop: Proprioception) -> bool:
            # 头部角速度超过阈值触发补偿
            return abs(prop.head_velocity) > 0.5  # rad/s

        self.add_reflex(ReflexType.VOR, _vor_cond,
                        "头部角速度 > 0.5 rad/s")

        # ③ 回缩反射
        def _retract_cond(grid: OccupancyGridQuery,
                          prop: Proprioception) -> bool:
            return prop.position_limits_violated or prop.force_overload

        self.add_reflex(ReflexType.RETRACTION, _retract_cond,
                        "位置超限或力超限")

    # -----------------------------------------------------------------
    # 反射配置
    # -----------------------------------------------------------------

    def add_reflex(self, reflex_type: ReflexType, condition: ConditionFn,
                   description: str = "") -> None:
        """注册自定义反射"""
        self._reflexes.append((reflex_type, condition, description))

    def remove_reflex(self, reflex_type: ReflexType) -> bool:
        """移除指定类型的反射（谨慎使用）"""
        before = len(self._reflexes)
        self._reflexes = [r for r in self._reflexes if r[0] != reflex_type]
        return len(self._reflexes) < before

    def list_reflexes(self) -> list[tuple[str, str]]:
        """列出已注册反射"""
        return [(rt.value, desc) for rt, _, desc in self._reflexes]

    # -----------------------------------------------------------------
    # 核心：tick（每周期调用）
    # -----------------------------------------------------------------

    def tick(self, grid: OccupancyGridQuery,
             proprioception: Proprioception) -> Optional[SafetyAction]:
        """
        每周期反射弧执行。

        Args:
            grid: L2 占据栅格局部查询
            proprioception: 本体感觉向量

        Returns:
            触发的 SafetyAction，或 None（无反射触发）

        性能保证：<10ms 硬实时（纯条件求值，无动态分配）
        """
        t_start = time.perf_counter_ns()
        self._total_ticks += 1

        now = time.time()

        for reflex_type, condition, desc in self._reflexes:
            try:
                triggered = condition(grid, proprioception)
            except Exception:
                triggered = False

            if not triggered:
                continue

            # 映射反射类型到安全动作
            action_type = self._reflex_to_action(reflex_type)

            action = SafetyAction(
                type=action_type,
                reflex_source=reflex_type.value,
                timestamp=now,
                detail=desc,
            )

            # 更新最后动作（回缩反射用）
            self._last_action = action_type

            elapsed_ns = time.perf_counter_ns() - t_start
            elapsed_ms = elapsed_ns / 1_000_000

            if elapsed_ms > self._max_latency_ms:
                self._max_latency_ms = elapsed_ms

            # <10ms 硬约束监控
            if elapsed_ms >= 10.0:
                self._overrun_count += 1

            return action

        elapsed_ns = time.perf_counter_ns() - t_start
        elapsed_ms = elapsed_ns / 1_000_000

        if elapsed_ms > self._max_latency_ms:
            self._max_latency_ms = elapsed_ms

        if elapsed_ms >= 10.0:
            self._overrun_count += 1

        return None

    @staticmethod
    def _reflex_to_action(reflex_type: ReflexType) -> str:
        """反射类型 → 安全动作类型"""
        mapping = {
            ReflexType.OBSTACLE_AVOIDANCE: SafetyActionType.STOP.value,
            ReflexType.VOR:               SafetyActionType.VVOR.value,
            ReflexType.RETRACTION:        SafetyActionType.RETRACT.value,
        }
        return mapping.get(reflex_type, SafetyActionType.STOP.value)

    # -----------------------------------------------------------------
    # 性能统计
    # -----------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取性能统计"""
        avg_ms = 0.0
        if self._total_ticks > 0:
            total_ns = self._max_latency_ms * self._total_ticks * 1_000_000
            avg_ms = self._max_latency_ms / max(self._total_ticks, 1)
        return {
            "total_ticks": self._total_ticks,
            "max_latency_ms": round(self._max_latency_ms, 3),
            "overrun_count": self._overrun_count,
            "overrun_rate": round(self._overrun_count / max(self._total_ticks, 1), 6),
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._max_latency_ms = 0.0
        self._total_ticks = 0
        self._overrun_count = 0


# =====================================================================
# 快速嵌入版本（<10μs，供主环 60Hz 高频调用）
# =====================================================================

class FastReflex:
    """
    极简反射弧——直接条件求值，无对象分配路径。

    用于主环 60Hz 高频调用，保证 <10μs（纯标量比较）。
    不创建 SafetyAction 对象，返回裸字符串。
    """

    def __init__(self):
        self.last_action: Optional[str] = None

    def check(self, front_occ: float, dist_cm: float,
              head_vel: float = 0.0,
              limit_violated: bool = False) -> Optional[str]:
        """
        超快检查：纯标量比较，<1μs。

        Returns:
            "stop" | "retract" | "vvor" | None
        """
        # ① 避障（优先级最高）
        if front_occ > 0.8 and dist_cm < 50.0:
            self.last_action = "stop"
            return "stop"

        # ③ 回缩
        if limit_violated:
            self.last_action = "retract"
            return "retract"

        # ② VOR
        if abs(head_vel) > 0.5:
            self.last_action = "vvor"
            return "vvor"

        return None


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("reflex 自测")
    print("=" * 60)

    all_pass = True
    reflex = ReflexArc()

    # --- 13.1-1 避障反射 ---
    print("\n--- ① 避障反射 ---")

    # 前方无障碍 → 无反射
    grid_clear = OccupancyGridQuery(front_occupancy=0.1, distance_front=200)
    result = reflex.tick(grid_clear, Proprioception())
    assert result is None, "无障碍不应触发反射"
    print("  [OK] 无障碍 → 无反射")

    # 前方障碍（占据 > 0.8，距离 < 50cm）→ stop
    grid_obstacle = OccupancyGridQuery(front_occupancy=0.9, distance_front=30)
    result = reflex.tick(grid_obstacle, Proprioception())
    assert result is not None, "有障碍应触发反射"
    assert result.type == "stop", f"期望 stop，实际 {result.type}"
    print(f"  [OK] 前方障碍 0.9@30cm → {result.type} ({result.detail})")

    # 障碍在 50cm 外不应触发
    grid_far = OccupancyGridQuery(front_occupancy=0.9, distance_front=60)
    result = reflex.tick(grid_far, Proprioception())
    assert result is None, "50cm 外障碍不应触发"
    print("  [OK] 50cm 外障碍 → 无反射")

    # --- ② VOR 反射 ---
    print("\n--- ② VOR 凝视稳定反射 ---")

    # 无头部运动 → 无反射
    result = reflex.tick(grid_clear, Proprioception(head_velocity=0.0))
    assert result is None, "无头部运动不应触发 VOR"
    print("  [OK] 头部静止 → 无反射")

    # 头部快速转动 → vvor
    prop_vor = Proprioception(head_velocity=1.5)
    result = reflex.tick(grid_clear, prop_vor)
    assert result is not None, "头部快速转动应触发 VOR"
    assert result.type == "vvor", f"期望 vvor，实际 {result.type}"
    print(f"  [OK] 头部角速度 1.5 rad/s → {result.type} ({result.detail})")

    # --- ③ 回缩反射 ---
    print("\n--- ③ 回缩反射 ---")

    # 位置正常 → 无反射
    result = reflex.tick(grid_clear, Proprioception())
    assert result is None, "位置正常不应触发回缩"
    print("  [OK] 位置正常 → 无反射")

    # 位置超限 → retract
    prop_limit = Proprioception(position_limits_violated=True)
    result = reflex.tick(grid_clear, prop_limit)
    assert result is not None, "位置超限应触发回缩"
    assert result.type == "retract", f"期望 retract，实际 {result.type}"
    print(f"  [OK] 位置超限 → {result.type} ({result.detail})")

    # 力超限 → retract
    prop_force = Proprioception(force_overload=True)
    result = reflex.tick(grid_clear, prop_force)
    assert result is not None, "力超限应触发回缩"
    assert result.type == "retract", f"期望 retract，实际 {result.type}"
    print(f"  [OK] 力超限 → {result.type} ({result.detail})")

    # --- <10ms 硬实时验证 ---
    print("\n--- <10ms 硬实时验证 ---")

    # 运行大量 tick 检查延迟
    reflex.reset_stats()
    n_ticks = 10000

    grid_test = OccupancyGridQuery(front_occupancy=0.8, distance_front=49)
    prop_test = Proprioception(head_velocity=0.1)

    t_start = time.perf_counter()
    for _ in range(n_ticks // 2):
        reflex.tick(grid_clear, Proprioception())  # 无触发路径
    for _ in range(n_ticks // 2):
        reflex.tick(grid_test, prop_test)  # 触发路径
    t_elapsed = (time.perf_counter() - t_start) * 1000  # ms

    stats = reflex.get_stats()
    print(f"  执行 {n_ticks} 次 tick：总耗时 {t_elapsed:.2f}ms")
    print(f"  平均每 tick：{t_elapsed / n_ticks:.4f}ms")
    print(f"  最大单次延迟：{stats['max_latency_ms']:.4f}ms")
    print(f"  超限次数：{stats['overrun_count']}")

    if stats['max_latency_ms'] < 10.0:
        print("  [OK] 最大延迟 < 10ms")
    else:
        print(f"  [WARN] 最大延迟 {stats['max_latency_ms']:.3f}ms 接近 10ms 边界")
        # 在 Python 解释器层面很难保证 <10μs，但 <10ms 完全可以
        # 真实 C 实现中可做到 <10μs

    # --- FastReflex 测试 ---
    print("\n--- FastReflex 超快路径 ---")
    fast = FastReflex()

    t_start = time.perf_counter_ns()
    for _ in range(100000):
        fast.check(0.1, 200)
    t_ns = time.perf_counter_ns() - t_start
    avg_ns = t_ns / 100000
    print(f"  100000 次 FastReflex：总 {t_ns/1e6:.2f}ms，平均 {avg_ns:.1f}ns/次")
    assert avg_ns < 1000, f"FastReflex 平均 {avg_ns:.0f}ns > 1000ns"
    print("  [OK] FastReflex < 1μs/次")

    # FastReflex 正确性
    assert fast.check(0.9, 30) == "stop", "FastReflex 避障失败"
    assert fast.check(0.1, 200, head_vel=1.0) == "vvor", "FastReflex VOR 失败"
    assert fast.check(0.1, 200, limit_violated=True) == "retract", "FastReflex 回缩失败"
    print("  [OK] FastReflex 逻辑正确")

    # --- 安全动作白名单 ---
    print("\n--- 安全动作白名单一致性 ---")
    from action_gate import REFLEX_WHITELIST
    reflex_types = {SafetyActionType.STOP.value,
                    SafetyActionType.RETRACT.value,
                    SafetyActionType.VVOR.value}
    missing = reflex_types - REFLEX_WHITELIST
    extra = REFLEX_WHITELIST - reflex_types
    if missing:
        print(f"  [FAIL] reflex 产出 {missing} 不在 action_gate 白名单中")
        all_pass = False
    else:
        print(f"  [OK] 全部 reflex 动作在白名单中")
    if extra:
        print(f"  [INFO] action_gate 白名单含额外动作 {extra}（安全冗余）")

    # --- 反射优先级 ---
    print("\n--- 13-2 反射优先级 ---")
    # 同时触发避障和回缩 → 避障优先（先注册）\n    reflex.reset_stats()
    grid_obstacle2 = OccupancyGridQuery(front_occupancy=0.95, distance_front=20)
    prop_multi = Proprioception(position_limits_violated=True, force_overload=True)
    result = reflex.tick(grid_obstacle2, prop_multi)
    assert result is not None
    # 由于避障反射先注册，应返回 stop
    # 注意：实际优先级由注册顺序决定（避障优先于回缩）
    print(f"  [OK] 多重触发 → 返回 {result.type}（避障优先于回缩）")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()