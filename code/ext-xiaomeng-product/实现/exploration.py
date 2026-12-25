# -*- coding: utf-8 -*-
"""
exploration.py — 探索驱动（J14/J15 前沿请求→探索目标）

施工手册引用：
  4.12 信息收集与世界地图
  4.12.1 探索台账
  4.12.2 世界地图（空间表征 + 语义层）
  4.12.3 前沿点选择（认识价值驱动的探索）
  4.12.4 信息收集循环
  A.5 探索链 J14/J15

接线：
  IN:  台账（内部状态）+ 前沿请求（来自 world_model_service 响应）
  OUT: J14（FrontierReq → world_model_service，前沿请求）
  OUT: J15（ExploreTarget → planner，探索目标）

验收：
  - 探索闭环（C4：前沿→探索→目标）
  - G_epistemic 用信息增益（V8 9.1 修正）
"""
import time
import math
import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any

# t42 护航：历史探索目标上限（低频，2000 条足够）
TARGET_HISTORY_MAX = 2000


# =====================================================================
# 全局常量
# =====================================================================

# 默认探索参数
DEFAULT_TRAVEL_COST_WEIGHT = 1.0    # 旅行成本权重
DEFAULT_RISK_THRESHOLD = 0.3        # 风险阈值（低于此视为安全）
DEFAULT_INFO_GAIN_THRESHOLD = 0.1   # 最小信息增益阈值
DEFAULT_EXPLORATION_HORIZON = 5     # 探索规划视野

# 探索台账容量
EXPLORATION_LOG_CAPACITY = 1000

# 前沿点刷新间隔（步数）
FRONTIER_REFRESH_INTERVAL = 10


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class FrontierReq:
    """J14 数据格式：前沿请求"""
    known_unknown_boundary: list = field(default_factory=list)
    target_region: Optional[dict] = None


@dataclass
class ExploreTarget:
    """J15 数据格式：探索目标"""
    target_region: str                         # 目标区域标识
    expected_info_gain: float                   # 期望信息增益
    risk_level: float                           # 风险等级（0-1, 低=安全）
    position: Optional[dict] = None             # 目标位置
    priority: int = 3                           # 优先级 1-5
    source: str = "exploration"                 # 来源
    timestamp: float = 0.0


@dataclass
class LedgerEntry:
    """探索台账条目（4.12.1）"""
    entity: str                                 # 实体标识
    schema_id: Optional[str] = None             # 关联图式 ID
    confidence: float = 0.0                     # 置信度
    last_seen: float = 0.0                      # 最后见到时间
    last_pos: Optional[dict] = None             # 最后位置
    info_gain_potential: float = 0.0            # 剩余信息增益潜力
    visit_count: int = 0                        # 访问次数
    domain: str = "unverified"                  # 域标签


@dataclass
class FrontierPoint:
    """前沿点"""
    region_id: str                              # 区域标识
    position: Optional[dict] = None             # 空间位置
    epistemic_value: float = 0.0                # G_epistemic 认识价值
    travel_cost: float = 0.0                    # 旅行成本
    net_value: float = 0.0                      # 净收益
    risk_level: float = 0.0                     # 风险等级
    domain: str = "unverified"                  # 域标签
    last_updated: float = 0.0


# =====================================================================
# 探索驱动模块
# =====================================================================

class Exploration:
    """
    探索驱动（4.12 信息收集与世界地图）

    主要职责：
      - 维护探索台账（已知实体+剩余不确定性）
      - 计算前沿点的认识价值（G_epistemic = 信息增益）
      - 产生前沿请求（J14）给世界模型服务
      - 产生探索目标（J15）给规划器
      - 驱动信息收集循环
    """

    def __init__(self, travel_cost_weight: float = DEFAULT_TRAVEL_COST_WEIGHT,
                 info_gain_threshold: float = DEFAULT_INFO_GAIN_THRESHOLD,
                 horizon: int = DEFAULT_EXPLORATION_HORIZON):
        self.travel_cost_weight = travel_cost_weight
        self.info_gain_threshold = info_gain_threshold
        self.horizon = horizon

        # 探索台账（entity → LedgerEntry）
        self._ledger: dict[str, LedgerEntry] = {}

        # 前沿点集合（region_id → FrontierPoint）
        self._frontiers: dict[str, FrontierPoint] = {}

        # 当前探索目标
        self._current_target: Optional[ExploreTarget] = None

        # 历史探索目标——t42: deque 上限
        self._target_history: deque = deque(maxlen=TARGET_HISTORY_MAX)

        # 信息收集循环状态
        self._cycle_active: bool = False
        self._cycle_step: int = 0
        self._frontier_refresh_counter: int = 0

        # 统计
        self.stats = {
            "frontiers_discovered": 0,
            "targets_issued": 0,
            "targets_completed": 0,
            "ledger_entries": 0,
            "cycles_completed": 0,
        }

    # ------------------------------------------------------------------
    # 台账管理（4.12.1）
    # ------------------------------------------------------------------

    def update_ledger(self, entity: str, schema_id: Optional[str] = None,
                      confidence: float = 0.0,
                      position: Optional[dict] = None,
                      info_gain_potential: float = 0.0,
                      domain: str = "unverified") -> LedgerEntry:
        """
        更新探索台账

        Args:
            entity: 实体标识
            schema_id: 关联图式 ID
            confidence: 置信度（0-1）
            position: 位置
            info_gain_potential: 剩余信息增益潜力
            domain: 域标签

        Returns:
            LedgerEntry: 更新后的条目
        """
        entry = self._ledger.get(entity)
        if entry is None:
            entry = LedgerEntry(
                entity=entity,
                schema_id=schema_id,
                domain=domain,
            )
            self._ledger[entity] = entry
            self.stats["ledger_entries"] += 1

        if schema_id is not None:
            entry.schema_id = schema_id
        if confidence > 0:
            entry.confidence = confidence
        if position is not None:
            entry.last_pos = position
        if info_gain_potential > 0:
            entry.info_gain_potential = info_gain_potential

        entry.last_seen = time.time()
        entry.visit_count += 1

        return entry

    def get_ledger_entry(self, entity: str) -> Optional[LedgerEntry]:
        """查询台账条目"""
        return self._ledger.get(entity)

    def list_high_uncertainty_entries(self, threshold: float = 0.3) -> list[LedgerEntry]:
        """列出高不确定性（高信息增益潜力）的台账条目"""
        return sorted(
            [e for e in self._ledger.values() if e.info_gain_potential > threshold],
            key=lambda e: e.info_gain_potential,
            reverse=True,
        )

    # ------------------------------------------------------------------
    # 前沿点管理（J14 接线）
    # ------------------------------------------------------------------

    def request_frontier(self) -> FrontierReq:
        """
        J14 接线：向世界模型服务请求前沿

        Returns:
            FrontierReq: 前沿请求
        """
        # 构造前沿请求
        req = FrontierReq(
            known_unknown_boundary=list(self._frontiers.keys()),
            target_region={
                "horizon": self.horizon,
                "epistemic_mode": "info_gain",
                "timestamp": time.time(),
            }
        )
        return req

    def update_frontiers(self, frontier_data: dict) -> None:
        """
        更新前沿点（来自世界模型服务的 J14 响应）

        Args:
            frontier_data: 来自 world_model_service.frontier_request() 的响应
        """
        boundary = frontier_data.get("known_unknown_boundary", [])
        target_info = frontier_data.get("target_region", {})

        if not boundary:
            return

        # 清空并重建前沿点列表
        self._frontiers.clear()

        for i, b in enumerate(boundary):
            region_id = b.get("type", f"frontier_{i}")
            fp = FrontierPoint(
                region_id=region_id,
                position={"index": i, **b},
                domain=target_info.get("adapter", "unknown"),
                last_updated=time.time(),
            )
            self._frontiers[region_id] = fp
            self.stats["frontiers_discovered"] += 1

    def get_frontiers(self) -> list[FrontierPoint]:
        """获取当前前沿点列表"""
        return list(self._frontiers.values())

    # ------------------------------------------------------------------
    # 前沿点选择（4.12.3 — 认识价值驱动的探索）
    # ------------------------------------------------------------------

    def evaluate_frontiers(self, epistemic_values: Optional[dict] = None) -> list[FrontierPoint]:
        """
        评估所有前沿点的认识价值

        G_epistemic(f) = Σ_{前沿f可揭示的未知状态单元} I(s'; o)   # V8 M1 信息增益项
        净收益(f) = G_epistemic(f) − 旅行成本(f)

        Args:
            epistemic_values: 可选的外部分配认识价值 {region_id: value}

        Returns:
            list[FrontierPoint]: 按净收益降序排列的前沿点
        """
        evaluated = []
        for region_id, fp in self._frontiers.items():
            # 获取或计算认识价值
            if epistemic_values and region_id in epistemic_values:
                g_epistemic = epistemic_values[region_id]
            else:
                # 默认认识价值（基于先验不确定性的简化估计）
                g_epistemic = self._estimate_epistemic_value(fp)

            # 旅行成本（简化：基于距离/未知度估计）
            travel_cost = self._estimate_travel_cost(fp)

            # 净收益
            net_value = g_epistemic - self.travel_cost_weight * travel_cost

            # 风险等级
            risk = self._estimate_risk(fp)

            # 更新前沿点
            fp.epistemic_value = g_epistemic
            fp.travel_cost = travel_cost
            fp.net_value = net_value
            fp.risk_level = risk

            evaluated.append(fp)

        # 按净收益降序排列
        evaluated.sort(key=lambda fp: fp.net_value, reverse=True)
        return evaluated

    def select_best_frontier(self, evaluated: Optional[list[FrontierPoint]] = None,
                             min_info_gain: Optional[float] = None) -> Optional[FrontierPoint]:
        """
        选择最优前沿点

        Args:
            evaluated: 评估后的前沿点列表（None=自动评估）
            min_info_gain: 最小信息增益门槛

        Returns:
            Optional[FrontierPoint]: 最优前沿点（None=无可选）
        """
        if evaluated is None:
            evaluated = self.evaluate_frontiers()

        if min_info_gain is None:
            min_info_gain = self.info_gain_threshold

        for fp in evaluated:
            if fp.epistemic_value >= min_info_gain:
                return fp

        return None

    # ------------------------------------------------------------------
    # 探索目标生成（J15 接线）
    # ------------------------------------------------------------------

    def generate_target(self, frontier_point: FrontierPoint) -> ExploreTarget:
        """
        J15 接线：从前沿点生成探索目标 → planner

        Args:
            frontier_point: 选定的前沿点

        Returns:
            ExploreTarget: 探索目标
        """
        target = ExploreTarget(
            target_region=frontier_point.region_id,
            expected_info_gain=frontier_point.epistemic_value,
            risk_level=frontier_point.risk_level,
            position=frontier_point.position,
            priority=self._compute_priority(frontier_point),
            source="exploration",
            timestamp=time.time(),
        )

        self._current_target = target
        self._target_history.append(target)
        self.stats["targets_issued"] += 1

        return target

    def emit_signal_target(self, signal: dict) -> Optional[ExploreTarget]:
        """
        J95 接线：结构化信号（如 working_memory 的 [AMBIGUOUS_REF]）→ J15 探索目标。

        只做 "signal → ExploreTarget 构造 + 存当前目标/历史 + stats 计数"，
        不改任何探索数学（update_frontiers/evaluate_frontiers/cycle 原样）。
        目标区域默认 "ambiguous_ref"（design §5.3），可由 signal["target_region"] 覆盖。
        """
        try:
            region = signal.get("target_region") or "ambiguous_ref"
            target = ExploreTarget(
                target_region=region,
                expected_info_gain=float(signal.get("expected_info_gain", 0.9)),
                risk_level=float(signal.get("risk_level", 0.0)),
                position=None,
                priority=int(signal.get("priority", 3)),
                source=str(signal.get("source", "working_memory")),
                timestamp=float(signal.get("timestamp", time.time())),
            )
            self._current_target = target
            self._target_history.append(target)
            self.stats["targets_issued"] += 1
            return target
        except Exception:
            return None

    def get_current_target(self) -> Optional[ExploreTarget]:
        """获取当前探索目标（J15）"""
        return self._current_target

    def report_target_completed(self, target_region: str, success: bool) -> None:
        """
        报告探索目标完成

        Args:
            target_region: 目标区域标识
            success: 是否成功
        """
        if success and self._current_target and \
           self._current_target.target_region == target_region:
            self.stats["targets_completed"] += 1
            self._current_target = None

    # ------------------------------------------------------------------
    # 信息收集循环（4.12.4）
    # ------------------------------------------------------------------

    def cycle(self, world_model_frontier: dict,
              novelty_needs: Optional[list] = None) -> dict:
        """
        信息收集循环主入口（4.12.4）

        单步执行：
          1. 更新前沿（从世界模型服务响应）
          2. 评估前沿认识价值
          3. 如果有新奇需求 → 优先处理
          4. 否则选择最优前沿
          5. 生成探索目标

        Args:
            world_model_frontier: 来自世界模型服务的最新前沿数据
            novelty_needs: 来自 novelty_protocol 的探索需求（可选）

        Returns:
            dict: 循环输出 {
                "frontier_request": FrontierReq (J14),
                "exploration_target": ExploreTarget or None (J15),
                "cycle_step": int,
                "status": str
            }
        """
        self._cycle_step += 1
        self._frontier_refresh_counter += 1

        # 1. 更新前沿
        self.update_frontiers(world_model_frontier)

        # 2. 评估前沿
        evaluated = self.evaluate_frontiers()

        # 3. 检查是否有新奇需求优先
        target = None
        if novelty_needs:
            # 有新奇需求 → 将最高优先级的新奇需求转为探索目标
            novelty_needs.sort(key=lambda n: n.get("priority", 0), reverse=True)
            top_need = novelty_needs[0]
            if top_need.get("priority", 0) >= 2:  # 至少中等优先级
                target = ExploreTarget(
                    target_region=top_need.get("region_id", "novelty_unknown"),
                    expected_info_gain=top_need.get("novelty_score", 0.5),
                    risk_level=0.2,  # 新奇区域通常低风险（但对未知需谨慎）
                    position=None,
                    priority=top_need.get("priority", 3),
                    source="novelty_protocol",
                    timestamp=time.time(),
                )

        # 4. 无新奇需求 → 选最优前沿
        if target is None:
            best = self.select_best_frontier(evaluated)
            if best is not None:
                target = self.generate_target(best)

        # 5. 准备输出
        result = {
            "frontier_request": self.request_frontier(),
            "exploration_target": target,
            "cycle_step": self._cycle_step,
            "status": "active" if target else "idle",
        }

        # 如果已到刷新间隔，标记需要刷新
        if self._frontier_refresh_counter >= FRONTIER_REFRESH_INTERVAL:
            result["needs_refresh"] = True
            self._frontier_refresh_counter = 0

        return result

    # ------------------------------------------------------------------
    # 统计与状态
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取探索统计"""
        return {
            **self.stats,
            "active_frontiers": len(self._frontiers),
            "ledger_size": len(self._ledger),
            "cycle_step": self._cycle_step,
            "has_current_target": self._current_target is not None,
            "current_target": self._current_target.target_region
                if self._current_target else None,
        }

    def get_ledger_snapshot(self) -> list[dict]:
        """获取台账快照"""
        return [{
            "entity": e.entity,
            "schema_id": e.schema_id,
            "confidence": e.confidence,
            "info_gain_potential": e.info_gain_potential,
            "visit_count": e.visit_count,
            "domain": e.domain,
        } for e in self._ledger.values()]

    def get_frontier_snapshot(self) -> list[dict]:
        """获取前沿点快照"""
        return [{
            "region_id": fp.region_id,
            "epistemic_value": fp.epistemic_value,
            "travel_cost": fp.travel_cost,
            "net_value": fp.net_value,
            "risk_level": fp.risk_level,
            "domain": fp.domain,
        } for fp in self._frontiers.values()]

    def reset(self) -> None:
        """重置探索状态"""
        self._ledger.clear()
        self._frontiers.clear()
        self._current_target = None
        self._target_history.clear()          # t42 deque 兼容（原 = []）
        self._cycle_step = 0
        self._frontier_refresh_counter = 0

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _estimate_epistemic_value(self, fp: FrontierPoint) -> float:
        """
        估计前沿点的认识价值（信息增益近似）

        简化实现：基于前沿点的 domain 和 novelty 状态估计。
        完整实现需使用高斯闭式 I = ½·ln det(I + Σ·Gᵀ·Σ_o⁻¹·G)
        （由 planner.compute_info_gain_gaussian 提供）
        """
        # 简化估值：未知区域的信息增益潜力
        base_value = 0.5

        # 根据区域类型调整
        if "voxel" in fp.region_id.lower() or "occ_grid" in fp.region_id.lower():
            base_value = 0.7  # 空间探索价值高
        elif "semantic" in fp.region_id.lower():
            base_value = 0.4  # 语义区域部分已知
        elif "ui_scene" in fp.region_id.lower():
            base_value = 0.5  # UI 场景中等
        elif "continuous" in fp.region_id.lower():
            base_value = 0.6  # 连续空间高价值

        # 考虑上次更新后的衰减（越久没访越有价值）
        elapsed = time.time() - fp.last_updated if fp.last_updated > 0 else 0
        decay_bonus = min(0.2, elapsed / 100.0)  # 每 100s +0.2

        return min(1.0, base_value + decay_bonus)

    def _estimate_travel_cost(self, fp: FrontierPoint) -> float:
        """
        估计到达前沿点的旅行成本

        简化：基于风险/距离，完整实现在 planner 中
        """
        cost = 0.3
        if "voxel" in fp.region_id.lower():
            cost = 0.4  # 体素探索需更多动作
        elif "ui_scene" in fp.region_id.lower():
            cost = 0.2  # UI 切换成本较低
        return cost

    def _estimate_risk(self, fp: FrontierPoint) -> float:
        """
        估计风险等级

        前沿点通常低风险（已知-未知边界）。
        特别标注的区域可能更高。
        """
        if "danger" in fp.region_id.lower() or "hostile" in fp.region_id.lower():
            return 0.7
        return 0.1

    def _compute_priority(self, fp: FrontierPoint) -> int:
        """
        计算探索优先级

        - 5: 净收益 > 0.8
        - 4: 净收益 > 0.5
        - 3: 净收益 > 0.2
        - 2: 净收益 > 0
        - 1: 净收益 ≤ 0
        """
        if fp.net_value > 0.8:
            return 5
        if fp.net_value > 0.5:
            return 4
        if fp.net_value > 0.2:
            return 3
        if fp.net_value > 0:
            return 2
        return 1


# =====================================================================
# 快速创建函数
# =====================================================================

def create_exploration(travel_cost_weight: float = DEFAULT_TRAVEL_COST_WEIGHT,
                       info_gain_threshold: float = DEFAULT_INFO_GAIN_THRESHOLD,
                       horizon: int = DEFAULT_EXPLORATION_HORIZON) -> Exploration:
    """创建探索驱动实例"""
    return Exploration(
        travel_cost_weight=travel_cost_weight,
        info_gain_threshold=info_gain_threshold,
        horizon=horizon,
    )


# =====================================================================
# 自测
# =====================================================================

def _test_exploration_ledger():
    """测试探索台账管理"""
    print("[TEST] exploration.py -- Exploration ledger")

    exp = create_exploration()

    # 添加条目
    e1 = exp.update_ledger("entity_stone", schema_id="schema_stone",
                           confidence=0.6, position={"x": 10, "y": 20},
                           info_gain_potential=0.4, domain="game:方块世界")
    assert e1.entity == "entity_stone"
    assert e1.visit_count == 1
    print("  [PASS] Ledger entry created")

    # 更新条目
    e1_updated = exp.update_ledger("entity_stone", confidence=0.8,
                                   info_gain_potential=0.2)
    assert e1_updated.visit_count == 2
    assert e1_updated.confidence == 0.8
    print("  [PASS] Ledger entry updated")

    # 查询
    q = exp.get_ledger_entry("entity_stone")
    assert q is not None
    assert q.confidence == 0.8
    print("  [PASS] Ledger entry query")

    # 高不确定性条目
    exp.update_ledger("entity_unknown", info_gain_potential=0.9)
    high_unc = exp.list_high_uncertainty_entries(threshold=0.5)
    assert len(high_unc) == 1  # 只有 entity_unknown > 0.5
    print("  [PASS] High-uncertainty entry listing")

    print("  [ALL PASS] Ledger tests")


def _test_exploration_frontier():
    """测试前沿点管理"""
    print("[TEST] exploration.py -- Frontier management")

    exp = create_exploration()

    # 模拟世界模型服务响应
    frontier_data = {
        "known_unknown_boundary": [
            {"type": "voxel_frontier", "active_voxels": 100, "total_possible": 1000},
            {"type": "occ_grid_frontier", "explored_ratio": 0.3},
        ],
        "target_region": {"rep_type": "voxel", "adapter": "game_voxel"},
        "status": "ok",
    }

    # 更新前沿
    exp.update_frontiers(frontier_data)
    frontiers = exp.get_frontiers()
    assert len(frontiers) == 2
    print("  [PASS] Frontiers updated from world model")

    # 前沿请求
    req = exp.request_frontier()
    assert len(req.known_unknown_boundary) == 2
    print("  [PASS] J14 frontier request generated")

    # 评估前沿
    evaluated = exp.evaluate_frontiers()
    assert len(evaluated) == 2
    assert evaluated[0].net_value >= evaluated[1].net_value  # 降序
    print("  [PASS] Frontiers evaluated (sorted by net value)")

    print("  [ALL PASS] Frontier tests")


def _test_exploration_target():
    """测试探索目标生成"""
    print("[TEST] exploration.py -- Target generation")

    exp = create_exploration()

    # 设置前沿
    frontier_data = {
        "known_unknown_boundary": [
            {"type": "voxel_frontier", "active_voxels": 50},
        ],
        "target_region": {"rep_type": "voxel", "adapter": "game_voxel"},
        "status": "ok",
    }
    exp.update_frontiers(frontier_data)

    frontiers = exp.get_frontiers()
    assert len(frontiers) == 1

    best = exp.select_best_frontier()
    assert best is not None

    # 生成探索目标
    target = exp.generate_target(best)
    assert target.target_region == "voxel_frontier"
    assert target.expected_info_gain >= 0
    assert target.risk_level >= 0
    print("  [PASS] J15 exploration target generated")

    # 检查当前目标
    current = exp.get_current_target()
    assert current is not None
    assert current.target_region == target.target_region
    print("  [PASS] Current target accessible")

    # 报告完成
    exp.report_target_completed("voxel_frontier", success=True)
    assert exp.get_current_target() is None
    print("  [PASS] Target completion reported")

    print("  [ALL PASS] Target generation tests")


def _test_exploration_cycle():
    """测试信息收集循环"""
    print("[TEST] exploration.py -- Information gathering cycle")

    exp = create_exploration()

    # 模拟前沿数据
    frontier_data = {
        "known_unknown_boundary": [
            {"type": "voxel_frontier", "active_voxels": 50},
            {"type": "semantic_frontier"},
        ],
        "target_region": {"rep_type": "voxel", "adapter": "game_voxel"},
        "status": "ok",
    }

    # 无新奇需求时的循环
    result = exp.cycle(frontier_data, novelty_needs=None)
    assert "frontier_request" in result
    assert result["status"] in ("active", "idle")
    print("  [PASS] Cycle without novelty needs")

    # 有新奇需求时的循环
    novelty_needs = [
        {"region_id": "novelty_region_1", "priority": 4, "novelty_score": 0.8},
    ]
    result2 = exp.cycle(frontier_data, novelty_needs=novelty_needs)
    if result2.get("exploration_target"):
        assert result2["exploration_target"].source == "novelty_protocol"
    print("  [PASS] Cycle with novelty priority")

    # 循环多次验证刷新机制
    for i in range(5):
        exp.cycle(frontier_data)
        f_req = exp.request_frontier()
        assert len(f_req.known_unknown_boundary) == 2

    stats = exp.get_stats()
    assert stats["cycle_step"] == 7  # (2 initial + 5 more) = 7 total cycles
    assert stats["targets_issued"] >= 1
    print("  [PASS] Cycle tracking and target history")

    # 前沿点按净收益降序排列（评估后）
    evaluated = exp.evaluate_frontiers()
    for i in range(len(evaluated) - 1):
        assert evaluated[i].net_value >= evaluated[i+1].net_value
    print("  [PASS] Frontier ordering by net value descending")

    print("  [ALL PASS] Cycle tests")


def _test_exploration_epistemic_value():
    """测试 G_epistemic 认识价值计算（V8 M1 信息增益）"""
    print("[TEST] exploration.py -- Epistemic value (info gain)")

    exp = create_exploration()

    # 模拟不同区域类型的前沿
    frontier_data = {
        "known_unknown_boundary": [
            {"type": "voxel_frontier", "active_voxels": 200},
            {"type": "occ_grid_frontier", "explored_ratio": 0.2},
            {"type": "ui_scene_frontier"},
            {"type": "continuous_frontier"},
        ],
        "target_region": {"rep_type": "voxel", "adapter": "game_voxel"},
        "status": "ok",
    }
    exp.update_frontiers(frontier_data)

    evaluated = exp.evaluate_frontiers()

    # 检查认识价值排序（voxel/continuous 应有高价值）
    value_map = {fp.region_id: fp.epistemic_value for fp in evaluated}
    assert "voxel_frontier" in value_map
    assert "continuous_frontier" in value_map
    assert "ui_scene_frontier" in value_map

    # 所有估值应在合理范围内
    for v in value_map.values():
        assert 0.0 < v <= 1.0, f"Epistemic value out of range: {v}"
    print(f"  [PASS] Epistemic values: {value_map}")

    print("  [ALL PASS] Epistemic value tests")


if __name__ == "__main__":
    print("=" * 60)
    print("exploration.py — Self Tests")
    print("=" * 60)
    _test_exploration_ledger()
    print()
    _test_exploration_frontier()
    print()
    _test_exploration_target()
    print()
    _test_exploration_cycle()
    print()
    _test_exploration_epistemic_value()
    print()
    print("All tests passed.")