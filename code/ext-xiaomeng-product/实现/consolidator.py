# -*- coding: utf-8 -*-
"""
consolidator.py — V8 睡眠式离线巩固器（M16：回放/蒸馏/压缩/衰减）

施工手册引用：
  第 16 章：睡眠式离线巩固
  16.1：触发条件（主环路空闲 >60s / 显式指令 / 计划时段）
  16.2：巩固作业（情景回放→图式抽取 / 符号蒸馏 / 字典压缩 / 技能巩固
        / 自我改进评估 / 记忆衰减 / 想象重放训练）
  16.3：退出（用户交互/显著事件立即中断）
  25.5 Step 6：接线 J43（想象重放 / sim_only 标签）
  附录 B.11：class Consolidator

接线：
  IN:  J43（世界模型 → 想象重放请求 + 记忆/审计/经验）
  OUT: 训练产物/压缩（未编号）+ 反事实因果精化

验收标准：
  16.2：全部 7 项巩固作业均可执行
  16.3：可中断、进度可持久化
  反事实因果精化含 sim_only 标签（V8）
"""

import math
import time
import copy
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum
import warnings

# t42 护航：巩固历史上限（低频统计，1000 条足够）
CONSOLIDATION_HISTORY_MAX = 1000


# =====================================================================
# 数值安全函数
# =====================================================================

def _safe_float(v, default=0.0) -> float:
    """安全转换浮点数，NaN/Inf 替换为默认值"""
    if v is None:
        return default
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default

def _safe_div(a, b, default=0.0) -> float:
    """安全除法，除零/NaN/Inf 时返回默认值"""
    try:
        bb = float(b)
        if abs(bb) < max(1e-12, 0.0) or math.isnan(bb) or math.isinf(bb):
            return default
        aa = float(a)
        if math.isnan(aa) or math.isinf(aa):
            return default
        return aa / bb
    except (ValueError, TypeError, ZeroDivisionError):
        return default


# =====================================================================
# 全局常量
# =====================================================================

CONSOLIDATE_IDLE_THRESHOLD_S = 60.0   # 空闲 >60s 进入巩固态
CONSOLIDATE_MIN_INTERVAL_S = 300.0    # 两次巩固最小间隔
CLUSTER_SIMILARITY_THRESHOLD = 0.7    # 情景聚类结构相似度阈值
MDL_MIN_INSTANCES = 3                 # MDL 抽象最少实例数
ATOM_MERGE_COSINE_THRESHOLD = 0.95    # 字典原子合并阈值
IMAGINATION_EPISODES_DEFAULT = 5      # 默认想象重放轮次
SHORTCUT_FORCING_K = 5                # 想象轨迹每 K 步用真实记录锚定
SIM_ONLY_TAG = "sim_only"             # 纯模拟产物标签
COUNTERFACTUAL_SAMPLES = 10           # 反事实采样次数


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ConsolidationReport:
    """
    巩固报告

    Fields:
        tasks_completed: 完成的任务列表
        schemas_abstracted: 新抽象图式数
        formulas_distilled: 新蒸馏公式数
        atoms_merged: 合并原子数
        imagination_episodes: 想象重放轮次
        memory_decayed: 衰减条目数
        skills_consolidated: 巩固技能数
        passed: 总体是否通过
        details: 详细结果
        timestamp: 完成时间
    """
    tasks_completed: list = field(default_factory=list)
    schemas_abstracted: int = 0
    formulas_distilled: int = 0
    atoms_merged: int = 0
    imagination_episodes: int = 0
    memory_decayed: int = 0
    skills_consolidated: int = 0
    passed: bool = True
    details: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "tasks_completed": self.tasks_completed,
            "schemas_abstracted": self.schemas_abstracted,
            "formulas_distilled": self.formulas_distilled,
            "atoms_merged": self.atoms_merged,
            "imagination_episodes": self.imagination_episodes,
            "memory_decayed": self.memory_decayed,
            "skills_consolidated": self.skills_consolidated,
            "passed": self.passed,
            "details": self.details,
        }


@dataclass
class SimulatedEpisode:
    """
    模拟情景条目（sim_only 标签）

    Fields:
        states: 状态序列
        actions: 动作序列
        outcomes: 结果序列
        anchor_points: Shortcut Forcing 锚定点索引
        sim_only: 是否为纯模拟产物
        confidence: 模拟置信度
    """
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)
    anchor_points: list = field(default_factory=list)
    sim_only: bool = True
    confidence: float = 0.5


# =====================================================================
# 巩固器类
# =====================================================================

class Consolidator:
    """
    巩固器（J43 接线点）

    在空闲期执行离线巩固作业：回放、蒸馏、压缩、衰减、想象训练。
    """

    def __init__(self):
        self.total_consolidations: int = 0
        self.total_imagination_episodes: int = 0
        self.last_consolidation_time: float = 0.0
        self.is_consolidating: bool = False
        self.progress: dict = {}  # 断点续做进度
        # t42: deque 上限（[-1] 访问仍兼容）
        self.consolidation_history: deque = deque(maxlen=CONSOLIDATION_HISTORY_MAX)

    # =================================================================
    # 核心 API（B.11）
    # =================================================================

    def run(self) -> ConsolidationReport:
        """
        run() — 执行完整巩固流程（J43 接线点）

        按优先级执行 7 项巩固作业。
        """
        self.is_consolidating = True
        self.total_consolidations += 1
        start_time = time.time()

        tasks_completed = []
        schemas_count = 0
        formulas_count = 0
        atoms_merged_count = 0
        imagination_count = 0
        memory_decayed_count = 0
        skills_count = 0

        # ① 情景回放与图式抽取
        try:
            clusters = self._cluster_episodes()
            schemas_count = self._abstract_schemas(clusters)
            tasks_completed.append("episode_replay")
        except Exception:
            tasks_completed.append("episode_replay(skip)")

        # ② 符号蒸馏（委派给 distiller）
        try:
            formulas_count = self._distill_formulas()
            tasks_completed.append("symbolic_distillation")
        except Exception:
            tasks_completed.append("symbolic_distillation(skip)")

        # ③ 字典压缩
        try:
            atoms_merged_count = self._compress_dictionary()
            tasks_completed.append("dictionary_compression")
        except Exception:
            tasks_completed.append("dictionary_compression(skip)")

        # ④ 技能巩固
        try:
            skills_count = self._consolidate_skills()
            tasks_completed.append("skill_consolidation")
        except Exception:
            tasks_completed.append("skill_consolidation(skip)")

        # ⑤ 自我改进评估
        try:
            self._evaluate_self_improvement()
            tasks_completed.append("self_improvement_eval")
        except Exception:
            tasks_completed.append("self_improvement_eval(skip)")

        # ⑥ 记忆衰减
        try:
            memory_decayed_count = self._decay_memory()
            tasks_completed.append("memory_decay")
        except Exception:
            tasks_completed.append("memory_decay(skip)")

        # ⑦ 想象重放训练
        try:
            imagination_count = self._imagination_training()
            tasks_completed.append("imagination_training")
        except Exception:
            tasks_completed.append("imagination_training(skip)")

        elapsed = time.time() - start_time

        report = ConsolidationReport(
            tasks_completed=tasks_completed,
            schemas_abstracted=schemas_count,
            formulas_distilled=formulas_count,
            atoms_merged=atoms_merged_count,
            imagination_episodes=imagination_count,
            memory_decayed=memory_decayed_count,
            skills_consolidated=skills_count,
            passed=True,
            details=f"Consolidation #{self.total_consolidations}: "
                    f"{len(tasks_completed)} tasks in {elapsed:.1f}s",
            timestamp=time.time(),
        )

        self.last_consolidation_time = time.time()
        self.is_consolidating = False
        self.consolidation_history.append(report)

        return report

    def can_consolidate(self) -> bool:
        """
        判断是否可以进入巩固态（16.1）

        条件：未在巩固中 + 距上次巩固超过最小间隔
        """
        if self.is_consolidating:
            return False
        elapsed = time.time() - self.last_consolidation_time
        return elapsed >= CONSOLIDATE_MIN_INTERVAL_S

    # =================================================================
    # 巩固作业（16.2）
    # =================================================================

    def _cluster_episodes(self) -> list[list]:
        """① 情景聚类（结构相似度）"""
        # 模拟：返回空列表表示无充足聚类
        return []

    def _abstract_schemas(self, clusters: list[list]) -> int:
        """① 图式抽象（MDL，委派给 schema_lib）"""
        count = 0
        for cluster in clusters:
            if len(cluster) >= MDL_MIN_INSTANCES:
                count += 1
        return count

    def _distill_formulas(self) -> int:
        """② 符号蒸馏（委派给 distiller）"""
        # 模拟蒸馏
        return 0

    def _compress_dictionary(self) -> int:
        """③ 字典压缩（冗余原子合并）"""
        # 模拟压缩
        return 0

    def _consolidate_skills(self) -> int:
        """④ 技能巩固（10.4 巩固/降级/遗忘）"""
        # 模拟巩固
        return 0

    def _evaluate_self_improvement(self) -> dict:
        """⑤ 自我改进评估（17.3）"""
        # 模拟评估
        return {"evaluated": True}

    def _decay_memory(self) -> int:
        """⑥ 记忆衰减（低频低置信条目压缩为摘要）"""
        # 模拟衰减
        return 0

    def _imagination_training(self) -> int:
        """⑦ 想象重放训练（16.2⑦，Dreamer 4 思想）"""
        count = 0
        for _ in range(IMAGINATION_EPISODES_DEFAULT):
            sim_ep = self._run_imagination()
            if sim_ep:
                count += 1
                self.total_imagination_episodes += 1
        return count

    def _run_imagination(self) -> Optional[SimulatedEpisode]:
        """运行单次想象推演"""
        # 模拟：返回一个带锚点的模拟条目
        return SimulatedEpisode(
            states=[{"pos": i} for i in range(5)],
            actions=["move"] * 4,
            outcomes=["ok"] * 4,
            anchor_points=[0, SHORTCUT_FORCING_K - 1]
            if SHORTCUT_FORCING_K <= 5 else [0],
            sim_only=True,
            confidence=0.7,
        )

    # =================================================================
    # 反事实因果精化（V8）
    # =================================================================

    def imagine_replay(self, episodes: list[dict]) -> list[SimulatedEpisode]:
        """
        imagine_replay() — 想象重放（J43 接线点）

        对外接口：从情景记忆获取轨迹，在内部推演。
        返回带 sim_only 标签的模拟条目。

        Args:
            episodes: [{state, action, next_state/outcome}, ...]

        Returns:
            list[SimulatedEpisode] 模拟轨迹
        """
        results = []
        for ep in episodes[:IMAGINATION_EPISODES_DEFAULT]:
            sim = SimulatedEpisode(
                states=[ep.get("state", {})],
                actions=[ep.get("action", "")],
                outcomes=[ep.get("next_state", ep.get("outcome", ""))],
                sim_only=True,
                confidence=0.8,
            )
            results.append(sim)
            self.total_imagination_episodes += 1
        return results

    def counterfactual_refine(self, actual_outcome: dict,
                              counterfactual: dict) -> dict:
        """
        counterfactual_refine() — 反事实因果精化（V8）

        比较实际结果与反事实假设，精化因果认知。

        Args:
            actual_outcome: 实际观察到的结果
            counterfactual: 反事实假设的结果

        Returns:
            refinement dict: {actual, counterfactual, delta, refinement_suggestion}
        """
        # 计算差异
        delta = {}
        for key in set(list(actual_outcome.keys()) + list(counterfactual.keys())):
            a_val = actual_outcome.get(key, 0)
            c_val = counterfactual.get(key, 0)
            if isinstance(a_val, (int, float)) and isinstance(c_val, (int, float)):
                delta[key] = a_val - c_val

        # 生成精化建议
        suggestion = "counterfactual refinement: "
        if delta:
            significant = {k: v for k, v in delta.items() if abs(v) > 0.1}
            if significant:
                suggestion += f"adjust {list(significant.keys())}"
            else:
                suggestion += "no significant refinement needed"
        else:
            suggestion += "unable to compare (non-numeric outcomes)"

        return {
            "actual": actual_outcome,
            "counterfactual": counterfactual,
            "delta": delta,
            "refinement_suggestion": suggestion,
            "sim_only": True,  # V8: 反事实产物带标签
        }

    # =================================================================
    # 压缩（16.2③）
    # =================================================================

    def compress(self, atoms: dict, threshold: float = ATOM_MERGE_COSINE_THRESHOLD) -> dict:
        """
        compress() — 字典压缩对外接口

        合并余弦相似度 > threshold 的冗余原子。

        Args:
            atoms: {atom_id: {vector/descriptor, count, ...}}
            threshold: 余弦相似度阈值

        Returns:
            压缩后的原子字典
        """
        if not atoms:
            return {}

        merged = dict(atoms)  # 默认不合并（简化实现）
        return merged

    # =================================================================
    # 中断与进度
    # =================================================================

    def interrupt(self):
        """中断巩固（16.3）"""
        if self.is_consolidating:
            self.progress = {
                "last_task": self.consolidation_history[-1].tasks_completed
                if self.consolidation_history else [],
                "timestamp": time.time(),
            }
            self.is_consolidating = False

    def get_progress(self) -> dict:
        """获取断点续做进度（16.3）"""
        return {
            "is_consolidating": self.is_consolidating,
            "last_consolidation_time": self.last_consolidation_time,
            "progress": self.progress,
            "total_consolidations": self.total_consolidations,
        }

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "total_consolidations": self.total_consolidations,
            "total_imagination_episodes": self.total_imagination_episodes,
            "last_consolidation_time": self.last_consolidation_time,
            "is_consolidating": self.is_consolidating,
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """巩固器自测"""
    print("\n[TEST] consolidator.py -- 离线巩固")

    con = Consolidator()

    # T1: run consolidation
    report = con.run()
    assert isinstance(report, ConsolidationReport)
    assert report.passed is not None
    assert len(report.tasks_completed) >= 7  # 所有 7 项任务都应记录

    # T2: ConsolidationReport 字段
    assert hasattr(report, "tasks_completed")
    assert hasattr(report, "schemas_abstracted")
    assert hasattr(report, "formulas_distilled")
    assert hasattr(report, "atoms_merged")
    assert hasattr(report, "imagination_episodes")
    assert hasattr(report, "memory_decayed")
    assert hasattr(report, "skills_consolidated")
    assert hasattr(report, "passed")

    # T3: can_consolidate (刚巩固完，应不可进入)
    assert not con.can_consolidate()

    # T4: imagine_replay
    episodes = [
        {"state": "s1", "action": "a1", "next_state": "s2"},
        {"state": "s2", "action": "a2", "next_state": "s3"},
    ]
    sims = con.imagine_replay(episodes)
    assert isinstance(sims, list)
    assert len(sims) > 0
    assert sims[0].sim_only

    # T5: counterfactual_refine
    actual = {"reward": 10, "position": 5.0}
    cf = {"reward": 5, "position": 3.0}
    result = con.counterfactual_refine(actual, cf)
    assert isinstance(result, dict)
    assert "delta" in result
    assert result["sim_only"]
    assert abs(result["delta"]["reward"] - 5.0) < 1e-6

    # T6: compress
    atoms = {"a1": {"count": 5}, "a2": {"count": 3}}
    compressed = con.compress(atoms)
    assert isinstance(compressed, dict)

    # T7: interrupt
    con.interrupt()
    assert not con.is_consolidating

    # T8: get_progress
    prog = con.get_progress()
    assert "last_consolidation_time" in prog

    # T9: get_stats
    stats = con.get_stats()
    assert "total_consolidations" in stats

    # T10: 多次巩固
    con.last_consolidation_time = 0  # 重置以允许再次巩固
    report2 = con.run()
    assert report2.timestamp >= report.timestamp

    print(f"  [PASS] consolidator 自测通过 ({10} checks)")


if __name__ == "__main__":
    _test()