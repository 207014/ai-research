"""
DN-Growth 通用智能 — SelfModel (自我模型)

系统对自己的动态认知：
- 我会什么？（能力评估）
- 我学到了什么？（知识地图）
- 我成长了多少？（成长轨迹）
- 我现在在做什么？（当前状态）
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time
import json


@dataclass
class CapabilityAssessment:
    """能力评估"""
    domain: str  # 能力领域（如 "file_operations", "number_puzzles"）
    level: float  # 能力水平 [0, 1]
    confidence: float  # 评估置信度 [0, 1]
    evidence_count: int  # 证据数量
    last_updated: float  # 最后更新时间（unix timestamp）
    success_rate: float  # 成功率
    recent_trend: str  # "improving" | "stable" | "declining"


@dataclass
class ExperienceStats:
    """经验统计"""
    total_episodes: int = 0
    total_actions: int = 0
    environments_explored: int = 0
    rules_learned: int = 0
    goals_achieved: int = 0
    goals_failed: int = 0
    prediction_attempts: int = 0
    prediction_successes: int = 0
    exploration_steps: int = 0
    exploitation_steps: int = 0


@dataclass
class GrowthDataPoint:
    """成长数据点"""
    timestamp: float
    rules_count: int
    capability_avg: float
    prediction_accuracy: float
    exploration_rate: float


class GrowthTrajectory:
    """成长轨迹"""
    def __init__(self, max_history: int = 1000):
        self._history: List[GrowthDataPoint] = []
        self._max_history = max_history
    
    def add_datapoint(
        self,
        rules_count: int,
        capability_avg: float,
        prediction_accuracy: float,
        exploration_rate: float,
    ):
        """添加成长数据点"""
        point = GrowthDataPoint(
            timestamp=time.time(),
            rules_count=rules_count,
            capability_avg=capability_avg,
            prediction_accuracy=prediction_accuracy,
            exploration_rate=exploration_rate,
        )
        self._history.append(point)
        
        # 保持历史在限制内
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
    
    def recent_growth_rate(self, window: int = 10) -> float:
        """计算最近 N 个数据点的成长率"""
        if len(self._history) < 2:
            return 0.0
        
        recent = self._history[-min(window, len(self._history)):]
        if len(recent) < 2:
            return 0.0
        
        # 计算综合成长率（规律数量 + 能力 + 预测准确率）
        start = recent[0]
        end = recent[-1]
        
        time_delta = end.timestamp - start.timestamp
        if time_delta == 0:
            return 0.0
        
        # 归一化的成长率
        rules_growth = (end.rules_count - start.rules_count) / max(1, start.rules_count)
        capability_growth = end.capability_avg - start.capability_avg
        accuracy_growth = end.prediction_accuracy - start.prediction_accuracy
        
        # 综合成长率
        growth = (rules_growth + capability_growth + accuracy_growth) / 3
        return growth / time_delta  # 每秒的成长率
    
    def stagnation_detected(self, threshold: float = 0.001, window: int = 20) -> bool:
        """检测成长停滞"""
        growth_rate = self.recent_growth_rate(window)
        return growth_rate < threshold
    
    def export_trajectory(self) -> List[Dict]:
        """导出轨迹（用于可视化）"""
        return [
            {
                "timestamp": p.timestamp,
                "rules_count": p.rules_count,
                "capability_avg": p.capability_avg,
                "prediction_accuracy": p.prediction_accuracy,
                "exploration_rate": p.exploration_rate,
            }
            for p in self._history
        ]


class KnowledgeMap:
    """知识地图：我知道什么、不知道什么"""
    def __init__(self):
        self._known_domains: Dict[str, float] = {}  # domain → confidence
        self._knowledge_gaps: List[str] = []
    
    def mark_known(self, domain: str, confidence: float):
        """标记已知领域"""
        self._known_domains[domain] = confidence
        if domain in self._knowledge_gaps:
            self._knowledge_gaps.remove(domain)
    
    def mark_gap(self, domain: str):
        """标记知识盲区"""
        if domain not in self._knowledge_gaps:
            self._knowledge_gaps.append(domain)
    
    def get_known_domains(self) -> List[str]:
        """获取已知领域"""
        return list(self._known_domains.keys())
    
    def get_knowledge_gaps(self) -> List[str]:
        """获取知识盲区"""
        return self._knowledge_gaps.copy()
    
    def confidence_in(self, domain: str) -> float:
        """查询某领域的置信度"""
        return self._known_domains.get(domain, 0.0)


class SelfModel:
    """
    自我模型：系统对自己的认知
    
    这是 Meta-Self 的核心数据结构
    """
    
    def __init__(
        self,
        identity: str = "learning_agent",
        max_growth_history: int = 1000,
    ):
        # 身份
        self.identity = identity
        
        # 能力清单
        self.capabilities: Dict[str, CapabilityAssessment] = {}
        
        # 知识地图
        self.knowledge_map = KnowledgeMap()
        
        # 经验统计
        self.experience_stats = ExperienceStats()
        
        # 成长轨迹
        self.growth_trajectory = GrowthTrajectory(max_history=max_growth_history)
        
        # 当前状态
        self.current_state: str = "idle"  # "idle" | "exploring" | "learning" | "executing" | "reflecting"
        self.current_focus: Optional[str] = None
        
        # 偏好（通过经验学习得出）
        self.preferences: Dict[str, float] = {
            "exploration": 0.5,
            "exploitation": 0.5,
        }
    
    def assess_capability(self, domain: str) -> float:
        """评估某领域的能力水平 [0, 1]"""
        if domain not in self.capabilities:
            return 0.0
        return self.capabilities[domain].level
    
    def update_capability(
        self,
        domain: str,
        success: bool,
        evidence_ref: Optional[str] = None,
    ):
        """更新能力评估（基于成功/失败）"""
        if domain not in self.capabilities:
            self.capabilities[domain] = CapabilityAssessment(
                domain=domain,
                level=0.5,
                confidence=0.3,
                evidence_count=0,
                last_updated=time.time(),
                success_rate=0.5,
                recent_trend="stable",
            )
        
        cap = self.capabilities[domain]
        
        # 更新证据计数
        cap.evidence_count += 1
        
        # 更新成功率（指数移动平均）
        alpha = 0.1  # 学习率
        if success:
            cap.success_rate = cap.success_rate * (1 - alpha) + 1.0 * alpha
        else:
            cap.success_rate = cap.success_rate * (1 - alpha) + 0.0 * alpha
        
        # 更新能力水平（基于成功率）
        cap.level = cap.success_rate
        
        # 更新置信度（证据越多越自信）
        cap.confidence = min(0.95, 0.5 + 0.05 * cap.evidence_count)
        
        # 更新趋势（简化版：比较最近表现）
        if cap.success_rate > cap.level + 0.1:
            cap.recent_trend = "improving"
        elif cap.success_rate < cap.level - 0.1:
            cap.recent_trend = "declining"
        else:
            cap.recent_trend = "stable"
        
        cap.last_updated = time.time()
    
    def identify_knowledge_gaps(self) -> List[str]:
        """识别知识盲区"""
        gaps = self.knowledge_map.get_knowledge_gaps()
        
        # 额外识别：能力低的领域
        for domain, cap in self.capabilities.items():
            if cap.level < 0.3 and domain not in gaps:
                gaps.append(domain)
        
        return gaps
    
    def update_from_episode(self, episode_data: Dict):
        """从一次经历中更新自我模型"""
        # 更新经验统计
        self.experience_stats.total_episodes += 1
        
        if "actions_count" in episode_data:
            self.experience_stats.total_actions += episode_data["actions_count"]
        
        if "environment_id" in episode_data:
            # 简化：假设不同 environment_id 是不同环境
            # 实际可以更复杂
            pass
        
        if "learned" in episode_data and episode_data["learned"]:
            self.experience_stats.rules_learned += 1
        
        if "goal_achieved" in episode_data:
            if episode_data["goal_achieved"]:
                self.experience_stats.goals_achieved += 1
            else:
                self.experience_stats.goals_failed += 1
        
        if "was_exploration" in episode_data:
            if episode_data["was_exploration"]:
                self.experience_stats.exploration_steps += 1
            else:
                self.experience_stats.exploitation_steps += 1
        
        # 更新成长轨迹
        self._update_growth_trajectory()
    
    def _update_growth_trajectory(self):
        """更新成长轨迹"""
        # 计算当前指标
        rules_count = self.experience_stats.rules_learned
        
        # 平均能力
        if self.capabilities:
            capability_avg = sum(c.level for c in self.capabilities.values()) / len(self.capabilities)
        else:
            capability_avg = 0.0
        
        # 预测准确率
        if self.experience_stats.prediction_attempts > 0:
            prediction_accuracy = (
                self.experience_stats.prediction_successes /
                self.experience_stats.prediction_attempts
            )
        else:
            prediction_accuracy = 0.0
        
        # 探索率
        total_steps = (
            self.experience_stats.exploration_steps +
            self.experience_stats.exploitation_steps
        )
        if total_steps > 0:
            exploration_rate = self.experience_stats.exploration_steps / total_steps
        else:
            exploration_rate = 0.5
        
        self.growth_trajectory.add_datapoint(
            rules_count=rules_count,
            capability_avg=capability_avg,
            prediction_accuracy=prediction_accuracy,
            exploration_rate=exploration_rate,
        )
    
    def get_identity_summary(self) -> str:
        """返回自我描述"""
        cap_summary = ", ".join(
            f"{domain}:{cap.level:.2f}"
            for domain, cap in list(self.capabilities.items())[:3]
        )
        
        return f"""
I am a {self.identity}.
I have {self.experience_stats.total_episodes} episodes of experience.
I have learned {self.experience_stats.rules_learned} rules.
I have achieved {self.experience_stats.goals_achieved} goals (failed {self.experience_stats.goals_failed}).
My capabilities: {cap_summary}
I am currently {self.current_state}.
        """.strip()
    
    def save_checkpoint(self, filepath: str):
        """保存检查点"""
        data = {
            "identity": self.identity,
            "capabilities": {
                domain: {
                    "domain": cap.domain,
                    "level": cap.level,
                    "confidence": cap.confidence,
                    "evidence_count": cap.evidence_count,
                    "last_updated": cap.last_updated,
                    "success_rate": cap.success_rate,
                    "recent_trend": cap.recent_trend,
                }
                for domain, cap in self.capabilities.items()
            },
            "experience_stats": {
                "total_episodes": self.experience_stats.total_episodes,
                "total_actions": self.experience_stats.total_actions,
                "environments_explored": self.experience_stats.environments_explored,
                "rules_learned": self.experience_stats.rules_learned,
                "goals_achieved": self.experience_stats.goals_achieved,
                "goals_failed": self.experience_stats.goals_failed,
                "prediction_attempts": self.experience_stats.prediction_attempts,
                "prediction_successes": self.experience_stats.prediction_successes,
                "exploration_steps": self.experience_stats.exploration_steps,
                "exploitation_steps": self.experience_stats.exploitation_steps,
            },
            "growth_trajectory": self.growth_trajectory.export_trajectory(),
            "current_state": self.current_state,
            "current_focus": self.current_focus,
            "preferences": self.preferences,
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load_checkpoint(cls, filepath: str) -> "SelfModel":
        """加载检查点"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        model = cls(identity=data["identity"])
        
        # 恢复能力
        for domain, cap_data in data["capabilities"].items():
            model.capabilities[domain] = CapabilityAssessment(**cap_data)
        
        # 恢复经验统计
        for key, value in data["experience_stats"].items():
            setattr(model.experience_stats, key, value)
        
        # 恢复成长轨迹
        for point_data in data["growth_trajectory"]:
            model.growth_trajectory.add_datapoint(
                rules_count=point_data["rules_count"],
                capability_avg=point_data["capability_avg"],
                prediction_accuracy=point_data["prediction_accuracy"],
                exploration_rate=point_data["exploration_rate"],
            )
        
        model.current_state = data["current_state"]
        model.current_focus = data.get("current_focus")
        model.preferences = data["preferences"]
        
        return model
