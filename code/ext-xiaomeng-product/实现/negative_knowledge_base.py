"""
DN-Growth 通用智能 — Negative Knowledge Base (负面知识库)

Phase E8 阶段2: 从失败中学习

核心洞察：
    Phase E7的失败是宝贵的经验，不是错误！
    
    失败案例：
    - Memory→CartPole: -18%（离散→连续+精确控制）
    - 2048→CartPole: -2.5%（规划→平衡）
    
让系统记住这些失败，并推广到类似情况。

职责：
1. 记录失败的迁移案例
2. 查询类似的失败案例
3. 提取反模式（anti-patterns）
4. 预测迁移的失败风险
5. 推广失败经验到通用规则
6. 持久化存储

关键突破：
- 不再重复同样的错误
- 从具体失败中学习通用规则
- 为TransferDecisionMaker提供决策依据
"""

import time
import uuid
import json
from typing import Dict, List, Tuple, Optional, Any
from copy import deepcopy


class NegativeKnowledgeBase:
    """
    负面知识库
    
    存储并学习失败的迁移案例，提取反模式，预测风险
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        初始化负面知识库
        
        参数：
        - storage_path: 持久化存储路径（可选）
        """
        self._failure_cases: List[Dict] = []  # 失败案例列表
        self._anti_patterns: List[Dict] = []  # 反模式列表
        self._storage_path = storage_path
        
        # 相似度阈值
        self._similarity_threshold = 0.7
    
    def record_failure(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict,
        performance_drop: float,
        reason: str,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        记录失败的迁移
        
        参数：
        - concept: 失败的概念
        - source_env: 源环境
        - target_env: 目标环境
        - source_env_features: 源环境特征
        - target_env_features: 目标环境特征
        - performance_drop: 性能下降幅度（正数表示下降，如0.18表示-18%）
        - reason: 失败原因
        - metadata: 额外元数据
        
        返回：
        - failure_id: 失败案例ID
        """
        failure_id = str(uuid.uuid4())
        
        # 分类失败类型
        failure_type = self._classify_failure_type(
            source_env_features, target_env_features, concept
        )
        
        failure_case = {
            "id": failure_id,
            "timestamp": time.time(),
            "concept": {
                "id": concept.get("concept_id", concept.get("id", "unknown")),
                "name": concept.get("name", "unknown"),
                "type": concept.get("type", "unknown"),
                "abstraction_level": self._extract_abstraction_level(concept),
                "generality_score": concept.get("generality_score", 0.5)
            },
            "source_env": source_env,
            "target_env": target_env,
            "source_env_features": deepcopy(source_env_features),
            "target_env_features": deepcopy(target_env_features),
            "performance_drop": performance_drop,
            "reason": reason,
            "failure_type": failure_type,
            "metadata": metadata or {}
        }
        
        self._failure_cases.append(failure_case)
        
        return failure_id
    
    def query_similar_failures(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict,
        similarity_threshold: float = 0.7
    ) -> List[Dict]:
        """
        查询类似的失败案例
        
        返回：相似的失败案例列表（按相似度降序）
        """
        similar_failures = []
        
        for failure in self._failure_cases:
            # 计算相似度
            similarity = self._compute_transfer_similarity(
                concept, source_env, target_env,
                source_env_features, target_env_features,
                failure
            )
            
            if similarity >= similarity_threshold:
                similar_failures.append({
                    **failure,
                    "similarity": similarity
                })
        
        # 按相似度降序排序
        similar_failures.sort(key=lambda x: x["similarity"], reverse=True)
        
        return similar_failures
    
    def extract_anti_patterns(
        self,
        min_occurrences: int = 2,
        min_avg_drop: float = 0.10
    ) -> List[Dict]:
        """
        从失败案例中提取反模式
        
        参数：
        - min_occurrences: 最少出现次数
        - min_avg_drop: 最小平均性能下降
        
        返回：反模式列表
        """
        self._anti_patterns.clear()
        
        # 反模式1：离散→连续+精确控制
        self._extract_discrete_to_continuous_pattern(min_occurrences, min_avg_drop)
        
        # 反模式2：规划概念→反应式环境
        self._extract_planning_to_reactive_pattern(min_occurrences, min_avg_drop)
        
        # 反模式3：低抽象+环境不匹配
        self._extract_low_abstraction_mismatch_pattern(min_occurrences, min_avg_drop)
        
        # 反模式4：通用的环境不兼容模式
        self._extract_general_incompatibility_patterns(min_occurrences, min_avg_drop)
        
        return self._anti_patterns
    
    def predict_failure_risk(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> Tuple[float, List[str]]:
        """
        预测迁移的失败风险
        
        返回：
        - risk_score: 0-1，风险评分
        - matched_patterns: 匹配的反模式名称列表
        """
        risk = 0.0
        matched = []
        
        for pattern in self._anti_patterns:
            if self._matches_pattern(
                concept, source_env_features, target_env_features, pattern
            ):
                # 累加风险（加权）
                pattern_risk = pattern["severity"] * pattern["confidence"]
                risk += pattern_risk
                matched.append(pattern["name"])
        
        # 限制在[0, 1]范围
        risk = min(1.0, risk)
        
        return risk, matched
    
    def generalize_failure(self, failure_case: Dict) -> Dict:
        """
        将具体失败案例推广为通用规则
        
        示例：
        - Memory→CartPole失败
        - 推广：离散→连续+精确控制都可能失败
        """
        source_pattern = self._extract_source_pattern(failure_case)
        target_pattern = self._extract_target_pattern(failure_case)
        concept_pattern = self._extract_concept_pattern(failure_case)
        
        generalized = {
            "source_pattern": source_pattern,
            "target_pattern": target_pattern,
            "concept_pattern": concept_pattern,
            "confidence": self._compute_generalization_confidence(failure_case),
            "example_id": failure_case["id"]
        }
        
        return generalized
    
    def initialize_with_phase_e7_data(self):
        """用Phase E7的失败案例初始化知识库"""
        # 案例1：Memory→CartPole (-18%)
        self.record_failure(
            concept={
                "concept_id": "mem_concept_l1_001",
                "name": "increase_value",
                "type": "action",
                "abstraction_level": 1,  # L1
                "generality_score": 0.3
            },
            source_env="memory",
            target_env="cartpole",
            source_env_features={
                "state_space_type": "discrete",
                "action_space_type": "discrete",
                "requires_precise_control": False,
                "is_deterministic": True,
                "requires_planning": False,
                "temporal_dynamics": "static"
            },
            target_env_features={
                "state_space_type": "continuous",
                "action_space_type": "discrete",
                "requires_precise_control": True,
                "is_deterministic": False,
                "requires_planning": False,
                "temporal_dynamics": "dynamic"
            },
            performance_drop=0.18,
            reason="离散概念不适合连续精确控制环境",
            metadata={"phase": "E7", "transfer_rate": 0.50}
        )
        
        # 案例2：2048→CartPole (-2.5%)
        self.record_failure(
            concept={
                "concept_id": "2048_concept_l2_001",
                "name": "corner_strategy",
                "type": "strategy",
                "abstraction_level": 2,  # L2
                "generality_score": 0.4
            },
            source_env="2048",
            target_env="cartpole",
            source_env_features={
                "state_space_type": "discrete",
                "action_space_type": "discrete",
                "requires_planning": True,
                "requires_precise_control": False,
                "is_deterministic": True,
                "temporal_dynamics": "static"
            },
            target_env_features={
                "state_space_type": "continuous",
                "action_space_type": "discrete",
                "requires_precise_control": True,
                "requires_planning": False,
                "is_deterministic": False,
                "temporal_dynamics": "dynamic"
            },
            performance_drop=0.025,
            reason="规划策略不适合快速反应环境",
            metadata={"phase": "E7", "transfer_rate": 0.67}
        )
        
        # 提取反模式
        self.extract_anti_patterns(min_occurrences=1, min_avg_drop=0.02)
    
    def save(self, path: Optional[str] = None):
        """保存负面知识库到文件"""
        save_path = path or self._storage_path
        if not save_path:
            raise ValueError("No storage path specified")
        
        data = {
            "failure_cases": self._failure_cases,
            "anti_patterns": self._anti_patterns,
            "metadata": {
                "total_failures": len(self._failure_cases),
                "total_patterns": len(self._anti_patterns),
                "last_updated": time.time()
            }
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load(self, path: Optional[str] = None):
        """从文件加载负面知识库"""
        load_path = path or self._storage_path
        if not load_path:
            raise ValueError("No storage path specified")
        
        with open(load_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self._failure_cases = data.get("failure_cases", [])
        self._anti_patterns = data.get("anti_patterns", [])
    
    # ==================== 内部方法 ====================
    
    def _classify_failure_type(
        self,
        source_features: Dict,
        target_features: Dict,
        concept: Dict
    ) -> str:
        """分类失败类型"""
        # 检查状态空间不匹配
        source_state = source_features.get("state_space_type", "unknown")
        target_state = target_features.get("state_space_type", "unknown")
        
        if source_state == "discrete" and target_state == "continuous":
            if target_features.get("requires_precise_control", False):
                return "discrete_to_continuous_precise"
        
        # 检查规划vs反应式
        if source_features.get("requires_planning", False):
            if target_features.get("temporal_dynamics") == "dynamic":
                return "planning_to_reactive"
        
        # 检查抽象层次
        abs_level = self._extract_abstraction_level(concept)
        if abs_level == 1:
            env_sim = self._compute_env_similarity_simple(source_features, target_features)
            if env_sim < 0.5:
                return "low_abstraction_env_mismatch"
        
        return "general_incompatibility"
    
    def _extract_abstraction_level(self, concept: Dict) -> int:
        """提取抽象层次为整数"""
        level = concept.get("abstraction_level", 1)
        
        if isinstance(level, int):
            return level
        elif isinstance(level, str):
            level_map = {"raw": 0, "feature": 1, "pattern": 2, "strategy": 3, "meta": 4}
            return level_map.get(level, 1)
        elif hasattr(level, "value"):
            level_map = {"raw": 0, "feature": 1, "pattern": 2, "strategy": 3, "meta": 4}
            return level_map.get(level.value, 1)
        else:
            return 1
    
    def _compute_transfer_similarity(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_features: Dict,
        target_features: Dict,
        failure_case: Dict
    ) -> float:
        """计算迁移场景的相似度"""
        similarity = 0.0
        
        # 1. 概念相似度（40%）
        concept_sim = self._compute_concept_similarity(concept, failure_case["concept"])
        similarity += concept_sim * 0.4
        
        # 2. 源环境相似度（25%）
        source_sim = self._compute_env_similarity(source_features, failure_case["source_env_features"])
        similarity += source_sim * 0.25
        
        # 3. 目标环境相似度（25%）
        target_sim = self._compute_env_similarity(target_features, failure_case["target_env_features"])
        similarity += target_sim * 0.25
        
        # 4. 环境对相同性（10%）
        if source_env == failure_case["source_env"] and target_env == failure_case["target_env"]:
            similarity += 0.1
        
        return similarity
    
    def _compute_concept_similarity(self, concept1: Dict, concept2: Dict) -> float:
        """
        计算两个概念的相似度
        
        考虑：
        - 概念类型（action/strategy/rule）
        - 抽象层次（L1-L4）
        - 通用性得分
        """
        similarity = 0.0
        
        # 类型匹配（30%）
        if concept1.get("type") == concept2.get("type"):
            similarity += 0.3
        
        # 抽象层次接近（30%）
        level1 = self._extract_abstraction_level(concept1)
        level2 = self._extract_abstraction_level(concept2)
        level_diff = abs(level1 - level2)
        similarity += 0.3 * (1.0 - level_diff / 4.0)  # 最大差距为4
        
        # 通用性接近（20%）
        gen1 = concept1.get("generality_score", 0.5)
        gen2 = concept2.get("generality_score", 0.5)
        gen_diff = abs(gen1 - gen2)
        similarity += 0.2 * (1.0 - gen_diff)
        
        # 名称相似（20%）- 简化处理
        name1 = concept1.get("name", "").lower()
        name2 = concept2.get("name", "").lower()
        if name1 and name2:
            if name1 == name2:
                similarity += 0.2
            elif name1 in name2 or name2 in name1:
                similarity += 0.1
        
        return max(0.0, min(1.0, similarity))
    
    def _compute_env_similarity(self, env1_features: Dict, env2_features: Dict) -> float:
        """
        计算两个环境的相似度
        
        考虑：
        - 状态空间类型
        - 动作空间类型
        - 确定性
        - 时间动态性
        - 特殊需求
        """
        similarity = 0.0
        
        # 状态空间类型（35%）
        if env1_features.get("state_space_type") == env2_features.get("state_space_type"):
            similarity += 0.35
        
        # 动作空间类型（35%）
        if env1_features.get("action_space_type") == env2_features.get("action_space_type"):
            similarity += 0.35
        
        # 确定性（10%）
        if env1_features.get("is_deterministic") == env2_features.get("is_deterministic"):
            similarity += 0.1
        
        # 时间动态性（10%）
        if env1_features.get("temporal_dynamics") == env2_features.get("temporal_dynamics"):
            similarity += 0.1
        
        # 精确控制需求（5%）
        if env1_features.get("requires_precise_control") == env2_features.get("requires_precise_control"):
            similarity += 0.05
        
        # 规划需求（5%）
        if env1_features.get("requires_planning") == env2_features.get("requires_planning"):
            similarity += 0.05
        
        return similarity
    
    def _compute_env_similarity_simple(self, env1: Dict, env2: Dict) -> float:
        """简化的环境相似度计算"""
        score = 0.0
        checks = 0
        
        for key in ["state_space_type", "action_space_type"]:
            if env1.get(key) == env2.get(key):
                score += 1.0
            checks += 1
        
        return score / checks if checks > 0 else 0.5
    
    # ========== 反模式提取 ==========
    
    def _extract_discrete_to_continuous_pattern(
        self,
        min_occurrences: int,
        min_avg_drop: float
    ):
        """反模式1：离散→连续+精确控制"""
        matching_failures = []
        
        for failure in self._failure_cases:
            source_features = failure["source_env_features"]
            target_features = failure["target_env_features"]
            
            # 检查条件
            if (source_features.get("state_space_type") == "discrete" and
                target_features.get("state_space_type") == "continuous" and
                target_features.get("requires_precise_control", False) and
                failure["concept"]["abstraction_level"] in [1, 2]):
                
                matching_failures.append(failure)
        
        # 如果满足条件，创建反模式
        if len(matching_failures) >= min_occurrences:
            avg_drop = sum(f["performance_drop"] for f in matching_failures) / len(matching_failures)
            
            if avg_drop >= min_avg_drop:
                self._anti_patterns.append({
                    "id": str(uuid.uuid4()),
                    "name": "discrete_to_continuous_precise_control",
                    "description": "离散概念迁移到需要精确控制的连续环境",
                    "pattern_type": "env_transition",
                    "conditions": {
                        "source_state_space": "discrete",
                        "target_state_space": "continuous",
                        "target_requires_precise_control": True,
                        "concept_abstraction_level": [1, 2]
                    },
                    "severity": min(0.95, 0.5 + avg_drop),  # 基于实际下降
                    "confidence": min(1.0, len(matching_failures) / 3.0),  # 样本越多越自信
                    "occurrences": len(matching_failures),
                    "avg_performance_drop": avg_drop,
                    "examples": [f["id"] for f in matching_failures],
                    "recommendation": "拒绝迁移，或提升抽象层次到L3+"
                })
    
    def _extract_planning_to_reactive_pattern(
        self,
        min_occurrences: int,
        min_avg_drop: float
    ):
        """反模式2：规划概念→反应式环境"""
        matching_failures = []
        
        for failure in self._failure_cases:
            source_features = failure["source_env_features"]
            target_features = failure["target_env_features"]
            
            # 检查条件
            if (source_features.get("requires_planning", False) and
                target_features.get("temporal_dynamics") in ["dynamic", "highly_dynamic"]):
                
                matching_failures.append(failure)
        
        if len(matching_failures) >= min_occurrences:
            avg_drop = sum(f["performance_drop"] for f in matching_failures) / len(matching_failures)
            
            if avg_drop >= min_avg_drop:
                self._anti_patterns.append({
                    "id": str(uuid.uuid4()),
                    "name": "planning_to_reactive",
                    "description": "规划类概念迁移到需要快速反应的环境",
                    "pattern_type": "env_transition",
                    "conditions": {
                        "source_requires_planning": True,
                        "target_temporal_dynamics": ["dynamic", "highly_dynamic"]
                    },
                    "severity": min(0.80, 0.4 + avg_drop),
                    "confidence": min(1.0, len(matching_failures) / 3.0),
                    "occurrences": len(matching_failures),
                    "avg_performance_drop": avg_drop,
                    "examples": [f["id"] for f in matching_failures],
                    "recommendation": "适配为快速反应策略，或拒绝迁移"
                })
    
    def _extract_low_abstraction_mismatch_pattern(
        self,
        min_occurrences: int,
        min_avg_drop: float
    ):
        """反模式3：低抽象+环境不匹配"""
        matching_failures = []
        
        for failure in self._failure_cases:
            # 检查低抽象层次
            if failure["concept"]["abstraction_level"] == 1:
                # 检查环境不匹配
                env_sim = self._compute_env_similarity(
                    failure["source_env_features"],
                    failure["target_env_features"]
                )
                
                if env_sim < 0.5:
                    matching_failures.append(failure)
        
        if len(matching_failures) >= min_occurrences:
            avg_drop = sum(f["performance_drop"] for f in matching_failures) / len(matching_failures)
            
            if avg_drop >= min_avg_drop:
                self._anti_patterns.append({
                    "id": str(uuid.uuid4()),
                    "name": "low_abstraction_env_mismatch",
                    "description": "低抽象层次概念迁移到不匹配的环境",
                    "pattern_type": "abstraction_level",
                    "conditions": {
                        "concept_abstraction_level": [1],
                        "env_similarity": {"<": 0.5}
                    },
                    "severity": min(0.85, 0.5 + avg_drop),
                    "confidence": min(1.0, len(matching_failures) / 3.0),
                    "occurrences": len(matching_failures),
                    "avg_performance_drop": avg_drop,
                    "examples": [f["id"] for f in matching_failures],
                    "recommendation": "提升抽象层次或选择相似环境"
                })
    
    def _extract_general_incompatibility_patterns(
        self,
        min_occurrences: int,
        min_avg_drop: float
    ):
        """提取通用的环境不兼容模式"""
        # 按失败类型分组
        by_type = {}
        for failure in self._failure_cases:
            ftype = failure["failure_type"]
            if ftype not in by_type:
                by_type[ftype] = []
            by_type[ftype].append(failure)
        
        # 对每种类型检查是否满足阈值
        for ftype, failures in by_type.items():
            if ftype in ["discrete_to_continuous_precise", "planning_to_reactive", "low_abstraction_env_mismatch"]:
                continue  # 已经由专门方法处理
            
            if len(failures) >= min_occurrences:
                avg_drop = sum(f["performance_drop"] for f in failures) / len(failures)
                
                if avg_drop >= min_avg_drop:
                    self._anti_patterns.append({
                        "id": str(uuid.uuid4()),
                        "name": f"general_{ftype}",
                        "description": f"通用失败模式: {ftype}",
                        "pattern_type": "general",
                        "conditions": {"failure_type": ftype},
                        "severity": min(0.70, 0.3 + avg_drop),
                        "confidence": min(1.0, len(failures) / 3.0),
                        "occurrences": len(failures),
                        "avg_performance_drop": avg_drop,
                        "examples": [f["id"] for f in failures],
                        "recommendation": "谨慎评估，考虑替代方案"
                    })
    
    def _matches_pattern(
        self,
        concept: Dict,
        source_features: Dict,
        target_features: Dict,
        pattern: Dict
    ) -> bool:
        """检查是否匹配反模式"""
        conditions = pattern["conditions"]
        
        # 离散→连续+精确控制模式
        if pattern["name"] == "discrete_to_continuous_precise_control":
            return (
                source_features.get("state_space_type") == "discrete" and
                target_features.get("state_space_type") == "continuous" and
                target_features.get("requires_precise_control", False) and
                self._extract_abstraction_level(concept) in [1, 2]
            )
        
        # 规划→反应式模式
        if pattern["name"] == "planning_to_reactive":
            return (
                source_features.get("requires_planning", False) and
                target_features.get("temporal_dynamics") in ["dynamic", "highly_dynamic"]
            )
        
        # 低抽象+环境不匹配模式
        if pattern["name"] == "low_abstraction_env_mismatch":
            env_sim = self._compute_env_similarity(source_features, target_features)
            return (
                self._extract_abstraction_level(concept) == 1 and
                env_sim < 0.5
            )
        
        # 通用模式（基于失败类型）
        if pattern["pattern_type"] == "general":
            failure_type = self._classify_failure_type(source_features, target_features, concept)
            return failure_type == conditions.get("failure_type")
        
        return False
    
    # ========== 失败推广 ==========
    
    def _extract_source_pattern(self, failure_case: Dict) -> Dict:
        """提取源环境模式"""
        features = failure_case["source_env_features"]
        return {
            "state_space_type": features.get("state_space_type"),
            "action_space_type": features.get("action_space_type"),
            "requires_planning": features.get("requires_planning", False),
            "requires_precise_control": features.get("requires_precise_control", False),
            "temporal_dynamics": features.get("temporal_dynamics", "static")
        }
    
    def _extract_target_pattern(self, failure_case: Dict) -> Dict:
        """提取目标环境模式"""
        features = failure_case["target_env_features"]
        return {
            "state_space_type": features.get("state_space_type"),
            "action_space_type": features.get("action_space_type"),
            "requires_planning": features.get("requires_planning", False),
            "requires_precise_control": features.get("requires_precise_control", False),
            "temporal_dynamics": features.get("temporal_dynamics", "static")
        }
    
    def _extract_concept_pattern(self, failure_case: Dict) -> Dict:
        """提取概念模式"""
        concept = failure_case["concept"]
        return {
            "type": concept["type"],
            "abstraction_level": concept["abstraction_level"],
            "generality_score": concept["generality_score"]
        }
    
    def _compute_generalization_confidence(self, failure_case: Dict) -> float:
        """计算推广置信度"""
        # 基于性能下降幅度和失败严重性
        performance_drop = failure_case["performance_drop"]
        
        # 下降越严重，推广置信度越高
        confidence = min(1.0, performance_drop / 0.2)  # 20%下降为满分
        
        # 低抽象层次降低置信度
        abs_level = failure_case["concept"]["abstraction_level"]
        if abs_level == 1:
            confidence *= 0.8
        elif abs_level == 2:
            confidence *= 0.9
        
        return confidence
    
    # ========== 兼容性方法 ==========
    
    def query_similar_transfers(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        similarity_threshold: float = 0.7
    ) -> List[Dict]:
        """
        查询类似迁移（兼容TransferDecisionMaker接口）
        
        这个方法简化了参数，不需要环境特征
        返回格式兼容SimpleNegativeKnowledgeBase
        """
        # 如果没有失败案例，返回空列表
        if not self._failure_cases:
            return []
        
        # 简化匹配：只基于概念和环境名称
        similar = []
        
        for failure in self._failure_cases:
            # 环境匹配
            if failure["source_env"] != source_env or failure["target_env"] != target_env:
                continue
            
            # 概念相似度
            concept_sim = self._compute_concept_similarity(concept, failure["concept"])
            
            if concept_sim >= similarity_threshold:
                # 转换为TransferDecisionMaker期望的格式
                similar.append({
                    "concept_id": failure["concept"]["id"],
                    "concept_name": failure["concept"]["name"],
                    "source_env": failure["source_env"],
                    "target_env": failure["target_env"],
                    "success": False,  # 这是失败案例
                    "performance_change": -failure["performance_drop"],  # 负值表示下降
                    "abstraction_level": failure["concept"]["abstraction_level"],
                    "generality_score": failure["concept"]["generality_score"]
                })
        
        return similar
    
    # ========== 统计方法 ==========
    
    def get_failure_count(self) -> int:
        """获取失败案例总数"""
        return len(self._failure_cases)
    
    def get_anti_pattern_count(self) -> int:
        """获取反模式总数"""
        return len(self._anti_patterns)
    
    def get_failure_statistics(self) -> Dict[str, Any]:
        """获取失败统计"""
        if not self._failure_cases:
            return {
                "total_failures": 0,
                "avg_performance_drop": 0.0,
                "by_failure_type": {},
                "by_abstraction_level": {}
            }
        
        # 按失败类型统计
        by_type = {}
        for failure in self._failure_cases:
            ftype = failure["failure_type"]
            if ftype not in by_type:
                by_type[ftype] = {"count": 0, "avg_drop": 0.0, "total_drop": 0.0}
            by_type[ftype]["count"] += 1
            by_type[ftype]["total_drop"] += failure["performance_drop"]
        
        for ftype in by_type:
            by_type[ftype]["avg_drop"] = by_type[ftype]["total_drop"] / by_type[ftype]["count"]
            del by_type[ftype]["total_drop"]
        
        # 按抽象层次统计
        by_level = {}
        for failure in self._failure_cases:
            level = failure["concept"]["abstraction_level"]
            if level not in by_level:
                by_level[level] = {"count": 0, "avg_drop": 0.0, "total_drop": 0.0}
            by_level[level]["count"] += 1
            by_level[level]["total_drop"] += failure["performance_drop"]
        
        for level in by_level:
            by_level[level]["avg_drop"] = by_level[level]["total_drop"] / by_level[level]["count"]
            del by_level[level]["total_drop"]
        
        # 总体平均
        avg_drop = sum(f["performance_drop"] for f in self._failure_cases) / len(self._failure_cases)
        
        return {
            "total_failures": len(self._failure_cases),
            "avg_performance_drop": avg_drop,
            "by_failure_type": by_type,
            "by_abstraction_level": by_level
        }


__all__ = ["NegativeKnowledgeBase"]
