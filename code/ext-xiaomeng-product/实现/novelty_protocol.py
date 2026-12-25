# -*- coding: utf-8 -*-
"""
novelty_protocol.py — 未见事物协议（J12/J13 新奇候选→图式匹配→探索需求）

施工手册引用：
  4.11 未见事物协议（理解没见过的东西）
  4.11.1 理解程度三级判定（入口）
  4.11.2 Step 1：新奇检测打分
  4.11.3 Step 2：主动多视角采样（信息收集的第一阶段）
  4.11.4 Step 3：类比假设
  4.11.5 Step 4：干预验证（做实验）
  4.11.6 Step 5：图式化（学会它）
  A.5 探索链 J12/J13

接线：
  IN:  J12（NoveltyCandidate，来自感知层 cortex 误差触发）
  IN:  J13（Schema 匹配，来自 schema_lib）
  OUT: 探索需求（+新奇处理结果，未编号内部流→exploration）

验收：
  - 新奇候选协议跑通（θ_novel=0.3）
  - 三级判定正确率 > 70%（C3）
"""

import time
import math
import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum

# t42 护航：无界 history 容量上限（触发级检测历史，2000 条足够审计）
DETECTION_HISTORY_MAX = 2000


# =====================================================================
# 全局常量
# =====================================================================

# θ_novel = 1 - Level1阈值(0.7) = 0.3（V8修订：与Level1自洽）
THETA_NOVEL = 0.3

# 理解程度三级判定阈值
LEVEL1_KNOWN_THRESHOLD = 0.7     # Level 1 已认识
LEVEL2_CLASSIFY_THRESHOLD = 0.4  # Level 2 可归类（弱类比）

# 持续高误差判定窗口
PERSISTENT_ERROR_WINDOW_SEC = 0.5    # ≥0.5s 持续高误差
PERSISTENT_ERROR_WINDOW_FRAMES = 8   # 或 ≥8 帧

# 采样预算（每对象）
SAMPLING_BUDGET_DEFAULT = 6      # 保底 N=6 次视角变化

# 全周期新奇动作总配额（由性能调节器定，此为默认值）
GLOBAL_NOVELTY_BUDGET = 10       # 每周期全局新奇动作配额

# 类比匹配阈值（与 schema_lib 常数对齐）
STRONG_MATCH_THRESHOLD = 0.7
WEAK_MATCH_THRESHOLD = 0.4


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class NoveltyCandidate:
    """J12 数据格式：新奇候选"""
    region_id: str                           # 区域标识
    F_norm: float                            # 归一化预测误差（4.10.5 光照不变）
    novelty_score: float = 0.0               # 新奇得分（计算后填充）
    domain: str = "unverified"               # 域标签
    ts: float = 0.0                          # 时间戳
    persistent: bool = False                 # 是否持续高误差
    source: str = "cortex"                   # 来源


@dataclass
class SchemaMatch:
    """J13 图式匹配结果"""
    schema_id: str
    alignment_score: float
    domain: str
    confidence: float


@dataclass
class NoveltyResult:
    """
    新奇处理结果（未编号内部流→探索/图式化）
    """
    candidate_id: str                        # 对应新奇候选 ID
    region_id: str
    level: int                               # 1=已认识, 2=可归类, 3=未知
    novelty_score: float                     # 最终新奇得分
    max_alignment: float                     # 最高对齐得分
    matched_schema_ids: list                 # 匹配上的图式 ID 列表
    needs_exploration: bool                  # 是否需要触发探索
    exploration_priority: int                # 探索优先级（1-5, 5最高）
    sampling_budget: int                     # 采样预算剩余
    status: str = "detected"                 # detected|sampling|analogizing|verifying|schematizing|completed
    result_schema_id: Optional[str] = None   # 完成图式化后的 schema_id
    ts: float = 0.0
    metadata: dict = field(default_factory=dict)


class UnderstandingLevel(Enum):
    """理解程度三级判定"""
    KNOWN = 1       # Level 1: 已认识
    CLASSIFY = 2    # Level 2: 可归类（弱类比）
    UNKNOWN = 3     # Level 3: 未知（全新）


# =====================================================================
# 新奇协议模块
# =====================================================================

class NoveltyProtocol:
    """
    未见事物协议（4.11）

    五步流水线：
      Step 1: 新奇检测打分
      Step 2: 主动多视角采样
      Step 3: 类比假设
      Step 4: 干预验证（做实验）
      Step 5: 图式化（学会它）
    """

    def __init__(self, theta_novel: float = THETA_NOVEL,
                 global_budget: int = GLOBAL_NOVELTY_BUDGET):
        self.theta_novel = theta_novel
        self.global_budget = global_budget
        self.budget_remaining = global_budget

        # 活跃新奇条目（region_id → NoveltyResult）
        self._active_candidates: dict[str, NoveltyResult] = {}

        # 已完成的图式化条目
        self._completed: list[NoveltyResult] = []

        # 新奇检测历史（用于审计/统计）——t42: deque 上限
        self._detection_history: deque = deque(maxlen=DETECTION_HISTORY_MAX)

        # 周期计数器
        self._cycle_count = 0

        # 统计
        self.stats = {
            "total_candidates": 0,
            "level_known": 0,
            "level_classify": 0,
            "level_unknown": 0,
            "schematized": 0,
            "budget_exhausted_events": 0,
        }

    # ------------------------------------------------------------------
    # 入口：J12 新奇候选 + J13 图式匹配 → 三级判定
    # ------------------------------------------------------------------

    def assess(self, candidate: NoveltyCandidate,
               schema_matches: list[SchemaMatch] = None) -> NoveltyResult:
        """
        新奇判定入口（J12 + J13 接线点）

        Args:
            candidate: J12 新奇候选（来自 cortex 感知层）
            schema_matches: J13 图式匹配列表（来自 schema_lib）

        Returns:
            NoveltyResult: 新奇处理结果
        """
        self._cycle_count += 1
        self.stats["total_candidates"] += 1

        if schema_matches is None:
            schema_matches = []

        # 计算最高对齐得分
        max_alignment = max((m.alignment_score for m in schema_matches), default=0.0)

        # 新奇得分 = max(1 - max_alignment, F_norm)
        novelty = max(1.0 - max_alignment, candidate.F_norm)
        candidate.novelty_score = novelty

        # 三级判定
        if max_alignment > LEVEL1_KNOWN_THRESHOLD:
            # Level 1: 已认识 → 不触发协议
            level = UnderstandingLevel.KNOWN
            self.stats["level_known"] += 1
            return self._make_result(candidate, schema_matches, level, novelty,
                                     max_alignment, needs_exploration=False)

        # 检查是否持续高误差
        is_persistent = self._check_persistence(candidate)

        if novelty <= self.theta_novel and not is_persistent:
            # 新奇度不足且无持续高误差 → 不触发
            # 这种情况应归类为 Level 2 如果 alignment 在区间内
            if max_alignment >= LEVEL2_CLASSIFY_THRESHOLD:
                level = UnderstandingLevel.CLASSIFY
                self.stats["level_classify"] += 1
                return self._make_result(candidate, schema_matches, level, novelty,
                                         max_alignment, needs_exploration=False)
            else:
                # 低于阈值但不触发协议，简单记录
                level = UnderstandingLevel.UNKNOWN
                self.stats["level_unknown"] += 1
                return self._make_result(candidate, schema_matches, level, novelty,
                                         max_alignment, needs_exploration=False,
                                         exploration_priority=0)

        # 检查新奇预算
        if self.budget_remaining <= 0:
            self.stats["budget_exhausted_events"] += 1
            # 预算耗尽：降优先级但不完全阻止
            level = UnderstandingLevel.UNKNOWN if max_alignment < LEVEL2_CLASSIFY_THRESHOLD else UnderstandingLevel.CLASSIFY
            if max_alignment < LEVEL2_CLASSIFY_THRESHOLD:
                self.stats["level_unknown"] += 1
            else:
                self.stats["level_classify"] += 1
            return self._make_result(candidate, schema_matches, level, novelty,
                                     max_alignment, needs_exploration=True,
                                     exploration_priority=1)  # 低优先级

        # 触发协议：novelty > θ_novel 或持续高误差
        # 确定等级
        if max_alignment >= LEVEL2_CLASSIFY_THRESHOLD:
            level = UnderstandingLevel.CLASSIFY
            self.stats["level_classify"] += 1
        else:
            level = UnderstandingLevel.UNKNOWN
            self.stats["level_unknown"] += 1

        # 计算探索优先级
        priority = self._compute_priority(novelty, max_alignment, is_persistent)

        # 消耗预算
        self.budget_remaining -= 1

        # 创建活跃条目
        result = self._make_result(candidate, schema_matches, level, novelty,
                                   max_alignment, needs_exploration=True,
                                   exploration_priority=priority,
                                   sampling_budget=SAMPLING_BUDGET_DEFAULT,
                                   status="detected")

        self._active_candidates[candidate.region_id] = result

        # 记录检测历史
        self._detection_history.append({
            "step": self._cycle_count,
            "region_id": candidate.region_id,
            "novelty": novelty,
            "max_alignment": max_alignment,
            "level": level.value,
            "priority": priority,
            "budget_remaining": self.budget_remaining,
        })

        return result

    # ------------------------------------------------------------------
    # Step 2：主动多视角采样（信息收集第一阶段）
    # ------------------------------------------------------------------

    def request_sampling(self, result: NoveltyResult) -> dict:
        """
        Step 2: 主动多视角采样请求

        返回采样指令（供 exploration/planner 执行）

        Args:
            result: 新奇处理结果

        Returns:
            dict: 采样指令 {region_id, n_views_remaining, actions}
        """
        if result.status != "detected" and result.status != "sampling":
            return {}

        result.status = "sampling"
        remaining = result.sampling_budget

        # 生成采样动作建议（根据域/通道）
        sampling_actions = self._suggest_sampling_actions(result)

        return {
            "region_id": result.region_id,
            "n_views_remaining": remaining,
            "actions": sampling_actions,
            "priority": result.exploration_priority,
            "domain": self._get_domain_from_result(result),
        }

    def report_sampling_result(self, region_id: str, error_dropped: bool) -> bool:
        """
        报告采样结果（预测误差是否下降）

        Args:
            region_id: 区域标识
            error_dropped: 是否显著下降

        Returns:
            bool: True=信息已充分, False=继续采样
        """
        result = self._active_candidates.get(region_id)
        if result is None:
            return True

        if error_dropped:
            # 信息已充分 → 进入 Step 3
            result.status = "analogizing"
            return True

        result.sampling_budget -= 1
        if result.sampling_budget <= 0:
            # 采样预算耗尽 → 进入 Step 3
            result.status = "analogizing"
            return True

        return False

    # ------------------------------------------------------------------
    # Step 3：类比假设
    # ------------------------------------------------------------------

    def analogize(self, result: NoveltyResult,
                  schema_matches: list[SchemaMatch]) -> dict:
        """
        Step 3: 类比假设

        Args:
            result: 新奇处理结果
            schema_matches: 最新图式匹配结果

        Returns:
            dict: 假设分析 {hypotheses: [...], verdict: str}
        """
        result.status = "analogizing"

        hypotheses = []
        for m in schema_matches:
            hypotheses.append({
                "schema_id": m.schema_id,
                "alignment": m.alignment_score,
                "strength": "strong" if m.alignment_score > STRONG_MATCH_THRESHOLD else
                            ("weak" if m.alignment_score >= WEAK_MATCH_THRESHOLD else "none"),
                "domain": m.domain,
            })

        # 判定是否需要干预验证
        # 需验证场景：有弱假设需区分 / 全部无匹配需建新图式 / 非全部强假设
        has_strong = any(h["strength"] == "strong" for h in hypotheses)
        has_weak = any(h["strength"] == "weak" for h in hypotheses)
        all_none = len(hypotheses) > 0 and all(h["strength"] == "none" for h in hypotheses)
        needs_verification = has_weak or all_none or (len(hypotheses) > 0 and not has_strong)

        # 记录匹配上的图式
        result.matched_schema_ids = [h["schema_id"] for h in hypotheses
                                      if h["strength"] != "none"]

        result.status = "verifying" if needs_verification else "schematizing"

        return {
            "region_id": result.region_id,
            "hypotheses": hypotheses,
            "needs_verification": needs_verification,
            "dominant_hypothesis": hypotheses[0] if hypotheses else None,
        }

    # ------------------------------------------------------------------
    # Step 4：干预验证（做实验）
    # ------------------------------------------------------------------

    def request_verification(self, result: NoveltyResult,
                             hypotheses: list) -> dict:
        """
        Step 4: 请求干预验证实验

        Args:
            result: 新奇处理结果
            hypotheses: 待验证的假设列表

        Returns:
            dict: 实验请求 {experiment_actions, expected_outcomes}
        """
        result.status = "verifying"

        # 生成区分性实验（选期望信息增益最高的动作）
        experiments = []
        for h in hypotheses:
            if h.get("strength") == "weak":
                experiments.append({
                    "target_schema": h["schema_id"],
                    "suggested_actions": ["push", "hit", "examine"],
                    "expected_outcome": f"verify_{h['schema_id']}",
                    "info_gain_potential": 1.0 - h["alignment"],
                })

        # 无弱假设 → 通用验证
        if not experiments:
            experiments.append({
                "target_schema": "unknown",
                "suggested_actions": ["examine"],
                "expected_outcome": "gather_info",
                "info_gain_potential": 1.0,
            })

        return {
            "region_id": result.region_id,
            "experiments": experiments,
            "recommended_action": max(experiments,
                                      key=lambda e: e["info_gain_potential"]),
        }

    def report_verification_result(self, region_id: str,
                                   confirmed_schema_id: Optional[str] = None,
                                   all_refuted: bool = False) -> None:
        """
        报告验证结果

        Args:
            region_id: 区域标识
            confirmed_schema_id: 确认的图式 ID
            all_refuted: 全部假设被证伪
        """
        result = self._active_candidates.get(region_id)
        if result is None:
            return

        if confirmed_schema_id:
            # 假设被证实 → 进入 Step 5 图式化（并入已有图式）
            result.status = "schematizing"
            result.result_schema_id = confirmed_schema_id
            result.matched_schema_ids.append(confirmed_schema_id)
        elif all_refuted:
            # 全部证伪 → 进入 Step 5 建立全新图式
            result.status = "schematizing"

    # ------------------------------------------------------------------
    # Step 5：图式化
    # ------------------------------------------------------------------

    def schematize(self, result: NoveltyResult,
                   new_schema_id: Optional[str] = None) -> NoveltyResult:
        """
        Step 5: 图式化（学会它）

        Args:
            result: 新奇处理结果
            new_schema_id: 新图式 ID（None=并入已有图式）

        Returns:
            NoveltyResult: 完成后的结果
        """
        result.status = "schematizing"

        if new_schema_id:
            result.result_schema_id = new_schema_id
            if new_schema_id not in result.matched_schema_ids:
                result.matched_schema_ids.append(new_schema_id)

        result.status = "completed"
        self.stats["schematized"] += 1

        # 从活跃列表移入完成列表
        if result.region_id in self._active_candidates:
            del self._active_candidates[result.region_id]
        self._completed.append(result)

        return result

    # ------------------------------------------------------------------
    # 探索需求生成（输出接口）
    # ------------------------------------------------------------------

    def get_exploration_needs(self) -> list[dict]:
        """
        获取当前待处理的探索需求（未编号内部流→exploration）

        Returns:
            list[dict]: 探索需求列表
        """
        needs = []
        for rid, result in self._active_candidates.items():
            if result.needs_exploration and result.status != "completed":
                needs.append({
                    "region_id": rid,
                    "novelty_score": result.novelty_score,
                    "level": result.level,
                    "priority": result.exploration_priority,
                    "status": result.status,
                    "sampling_remaining": result.sampling_budget,
                    "matched_schemas": result.matched_schema_ids,
                })

        return needs

    def get_novelty_result(self, region_id: str) -> Optional[NoveltyResult]:
        """获取指定区域的活跃新奇结果"""
        return self._active_candidates.get(region_id)

    # ------------------------------------------------------------------
    # 预算管理
    # ------------------------------------------------------------------

    def reset_budget(self) -> None:
        """每周期重置新奇预算"""
        self.budget_remaining = self.global_budget

    def set_budget(self, budget: int) -> None:
        """动态调整新奇预算（由性能调节器调用）"""
        self.global_budget = max(1, budget)
        self.budget_remaining = min(self.budget_remaining, self.global_budget)

    def get_budget_status(self) -> dict:
        """获取预算状态"""
        return {
            "total_budget": self.global_budget,
            "remaining": self.budget_remaining,
            "used": self.global_budget - self.budget_remaining,
        }

    # ------------------------------------------------------------------
    # 统计与状态
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取新奇协议统计"""
        return {
            **self.stats,
            "active_candidates": len(self._active_candidates),
            "completed": len(self._completed),
            "budget_remaining": self.budget_remaining,
            "theta_novel": self.theta_novel,
        }

    def get_active_candidates(self) -> dict:
        """获取活跃候选列表"""
        return {rid: {
            "region_id": rid,
            "level": r.level,
            "novelty_score": r.novelty_score,
            "status": r.status,
            "priority": r.exploration_priority,
        } for rid, r in self._active_candidates.items()}

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _make_result(self, candidate: NoveltyCandidate,
                     matches: list[SchemaMatch],
                     level: UnderstandingLevel,
                     novelty: float, max_alignment: float,
                     needs_exploration: bool = False,
                     exploration_priority: int = 0,
                     sampling_budget: int = 0,
                     status: str = "detected") -> NoveltyResult:
        """构造新奇处理结果"""
        return NoveltyResult(
            candidate_id=candidate.region_id,
            region_id=candidate.region_id,
            level=level.value,
            novelty_score=novelty,
            max_alignment=max_alignment,
            matched_schema_ids=[m.schema_id for m in matches],
            needs_exploration=needs_exploration,
            exploration_priority=exploration_priority,
            sampling_budget=sampling_budget,
            status=status,
            ts=time.time(),
            metadata={
                "domain": candidate.domain,
                "F_norm": candidate.F_norm,
                "persistent": candidate.persistent,
            },
        )

    def _check_persistence(self, candidate: NoveltyCandidate) -> bool:
        """
        检查是否持续高误差（V8修订：显式窗口定义）

        当前为简化实现：由上层（cortex）在 NoveltyCandidate 中标注。
        实际实现需在窗口内追踪候选区域的 F_norm 历史。
        """
        return candidate.persistent

    def _compute_priority(self, novelty: float, alignment: float,
                          persistent: bool) -> int:
        """
        计算探索优先级（1-5）

        - 5: 高新奇 + 持续高误差
        - 4: 高新奇 + 全新
        - 3: 中等新奇
        - 2: 低新奇但有持续高误差
        - 1: 低优先级
        """
        if novelty > 0.8 and persistent:
            return 5
        if novelty > 0.8:
            return 4
        if novelty > self.theta_novel:
            return 3
        if persistent:
            return 2
        return 1

    def _suggest_sampling_actions(self, result: NoveltyResult) -> list:
        """
        根据域/通道建议采样动作

        屏幕通道用截图+UI图式匹配替代turn()采样（V8修订）
        """
        domain = result.metadata.get("domain", "unverified")
        if domain == "desktop" or domain == "ui":
            # 屏幕通道：截图+UI图式匹配
            return ["capture_ui_state", "observe_multiframe"]
        elif domain == "game:方块世界" or domain == "game:其他游戏":
            return ["turn_left", "turn_right", "move_closer"]
        else:
            # 通用：多视角观察
            return ["change_viewpoint", "examine"]

    def _get_domain_from_result(self, result: NoveltyResult) -> str:
        return result.metadata.get("domain", "unverified")


# =====================================================================
# 快速创建与便捷函数
# =====================================================================

def create_novelty_protocol(theta_novel: float = THETA_NOVEL,
                            budget: int = GLOBAL_NOVELTY_BUDGET) -> NoveltyProtocol:
    """创建新奇协议实例"""
    return NoveltyProtocol(theta_novel=theta_novel, global_budget=budget)


def make_novelty_candidate(region_id: str, F_norm: float,
                           domain: str = "unverified",
                           persistent: bool = False,
                           ts: Optional[float] = None) -> NoveltyCandidate:
    """便捷创建 J12 新奇候选"""
    return NoveltyCandidate(
        region_id=region_id,
        F_norm=F_norm,
        domain=domain,
        ts=ts or time.time(),
        persistent=persistent,
    )


def make_schema_match(schema_id: str, alignment_score: float,
                      domain: str = "unverified",
                      confidence: float = 1.0) -> SchemaMatch:
    """便捷创建 J13 图式匹配"""
    return SchemaMatch(
        schema_id=schema_id,
        alignment_score=alignment_score,
        domain=domain,
        confidence=confidence,
    )


# =====================================================================
# 自测
# =====================================================================

def _test_novelty_detection():
    """测试新奇检测与三级判定"""
    print("[TEST] novelty_protocol.py -- Novelty detection & 3-level assessment")

    proto = create_novelty_protocol()

    # 测试1：已认识（Level 1）
    cand1 = make_novelty_candidate("region_known", F_norm=0.1)
    matches1 = [make_schema_match("schema_known", 0.85)]
    r1 = proto.assess(cand1, matches1)
    assert r1.level == 1, f"Expected Level 1 (known), got {r1.level}"
    assert r1.needs_exploration == False
    print("  [PASS] Level 1: Known (max_alignment > 0.7)")

    # 测试2：可归类（Level 2）
    cand2 = make_novelty_candidate("region_classify", F_norm=0.2)
    matches2 = [make_schema_match("schema_similar", 0.55)]
    r2 = proto.assess(cand2, matches2)
    assert r2.level == 2, f"Expected Level 2 (classify), got {r2.level}"
    print("  [PASS] Level 2: Classifiable (0.4 <= alignment <= 0.7)")

    # 测试3：未知（Level 3）- novelty > θ_novel
    cand3 = make_novelty_candidate("region_unknown", F_norm=0.5)
    matches3 = [make_schema_match("schema_far", 0.25)]
    r3 = proto.assess(cand3, matches3)
    assert r3.level == 3, f"Expected Level 3 (unknown), got {r3.level}"
    assert r3.needs_exploration == True
    print("  [PASS] Level 3: Unknown (novelty > 0.3, triggers protocol)")

    # 测试4：θ_novel 边界
    cand4 = make_novelty_candidate("region_boundary", F_norm=0.29)
    matches4 = [make_schema_match("schema_marginal", 0.71)]
    r4 = proto.assess(cand4, matches4)
    # 1 - 0.71 = 0.29, F_norm = 0.29 → novelty = 0.29 < 0.3, 且 alignment > 0.7
    assert r4.level == 1, f"Expected Level 1 (boundary), got {r4.level}"
    print("  [PASS] Boundary: θ_novel=0.3 correct (novelty=0.29 < 0.3)")

    # 测试5：持续高误差触发
    cand5 = make_novelty_candidate("region_persistent", F_norm=0.6,
                                   persistent=True)
    matches5 = [make_schema_match("schema_partial", 0.65)]
    r5 = proto.assess(cand5, matches5)
    assert r5.needs_exploration == True, "Persistent error should trigger protocol"
    print("  [PASS] Persistent error triggers protocol regardless of alignment")

    print("  [ALL PASS] Novelty detection tests")


def _test_novelty_protocol_steps():
    """测试新奇协议五步流程"""
    print("[TEST] novelty_protocol.py -- 5-step protocol")

    proto = create_novelty_protocol()

    # 新奇候选 + 无匹配 → 未知
    cand = make_novelty_candidate("region_new", F_norm=0.7,
                                  domain="game:方块世界")
    result = proto.assess(cand, [])
    assert result.level == 3
    assert result.needs_exploration

    # Step 2: 采样请求
    sampling = proto.request_sampling(result)
    assert "actions" in sampling
    print("  [PASS] Step 2: Sampling request with actions")

    # 报告采样完成（误差下降）
    done = proto.report_sampling_result("region_new", error_dropped=True)
    assert done == True
    assert result.status == "analogizing"
    print("  [PASS] Step 2→3: Sampling complete, moving to analogizing")

    # Step 3: 类比假设
    matches = [
        make_schema_match("schema_A", 0.35),
        make_schema_match("schema_B", 0.30),
    ]
    analogy = proto.analogize(result, matches)
    assert analogy["needs_verification"] == True
    print("  [PASS] Step 3: Analogizing - needs verification")

    # Step 4: 验证请求
    verification = proto.request_verification(result, analogy["hypotheses"])
    assert "experiments" in verification
    print("  [PASS] Step 4: Verification experiments generated")

    # 报告验证结果（全部证伪 → 建新图式）
    proto.report_verification_result("region_new", all_refuted=True)
    assert result.status == "schematizing"
    print("  [PASS] Step 4→5: All refuted, moving to schematizing")

    # Step 5: 图式化
    completed = proto.schematize(result, new_schema_id="schema_new")
    assert completed.status == "completed"
    assert completed.result_schema_id == "schema_new"
    print("  [PASS] Step 5: Schematized as new schema")

    # 验证探索需求输出
    needs = proto.get_exploration_needs()
    assert len(needs) == 0  # 已完成，无活跃需求
    print("  [PASS] Exploration needs: empty after completion")

    print("  [ALL PASS] 5-step protocol tests")


def _test_novelty_budget():
    """测试新奇预算管理"""
    print("[TEST] novelty_protocol.py -- Global novelty budget")

    proto = create_novelty_protocol(budget=3)

    # 消耗预算
    for i in range(3):
        cand = make_novelty_candidate(f"region_{i}", F_norm=0.5)
        r = proto.assess(cand, [])
        assert r.needs_exploration == True, f"Item {i} should get budget"

    # 第4个 → 预算耗尽
    cand4 = make_novelty_candidate("region_exhausted", F_norm=0.5)
    r4 = proto.assess(cand4, [])
    assert r4.exploration_priority == 1, "Exhausted budget should yield low priority"
    print("  [PASS] Budget exhaustion correctly reduces priority")

    # 重置预算
    proto.reset_budget()
    assert proto.budget_remaining == 3
    print("  [PASS] Budget reset")

    print("  [ALL PASS] Budget management tests")


def _test_novelty_alignment_driven():
    """测试对齐得分驱动的三级判定边界"""
    print("[TEST] novelty_protocol.py -- Alignment-driven level boundaries")

    proto = create_novelty_protocol()

    # 边界场景：F_norm 很小但 alignment 很低 → novelty 由 1-alignment 主导
    cand = make_novelty_candidate("region_familiar_new", F_norm=0.05)
    matches = [make_schema_match("schema_distant", 0.35)]
    r = proto.assess(cand, matches)
    # novelty = max(1-0.35, 0.05) = max(0.65, 0.05) = 0.65
    assert r.novelty_score == 0.65
    assert r.needs_exploration == True
    print(f"  [PASS] Alignment-driven novelty: {r.novelty_score:.2f}")

    # 边界场景：F_norm 很大但 alignment 很高
    cand2 = make_novelty_candidate("region_high_err_known", F_norm=0.8)
    matches2 = [make_schema_match("schema_strong", 0.9)]
    r2 = proto.assess(cand2, matches2)
    # novelty = max(1-0.9, 0.8) = max(0.1, 0.8) = 0.8 → > 0.3 但 alignment > 0.7 → Level 1
    # 但是 F_norm=0.8 > 0.3 → novelty > θ_novel
    # Level 1: alignment > 0.7 → 直接 Level 1
    assert r2.level == 1, "High alignment should give Level 1 despite high F_norm"
    print(f"  [PASS] High alignment dominates: Level 1 (novelty={r2.novelty_score:.2f})")

    print("  [ALL PASS] Alignment-driven tests")


if __name__ == "__main__":
    print("=" * 60)
    print("novelty_protocol.py — Self Tests")
    print("=" * 60)
    _test_novelty_detection()
    print()
    _test_novelty_protocol_steps()
    print()
    _test_novelty_budget()
    print()
    _test_novelty_alignment_driven()
    print()
    print("All tests passed.")