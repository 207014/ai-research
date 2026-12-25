# -*- coding: utf-8 -*-
"""
value_learning.py — 价值学习模块（V8 手册 §21.3，Step 14b 新建）

能力：
  - 用户纠正事件 → 纠正模式提取 + 计数 + 置信度桥
  - 连续 ≥3 次一致纠正 → 偏好约束候选
  - 用户确认 → preference_C + constraint_lib.add_constraint()
  - 写情景记忆（单次纠正事件）
"""

import time
import json
from typing import Optional


class ValueLearning:
    """
    价值学习（§21.3 — 用户纠正→偏好 C / 约束库）

    纠正模式提取与计数 → 置信度桥 → 约束候选 → 用户确认 → 入库
    """

    def __init__(self):
        # 纠正模式统计 {pattern_key: {count, contexts, last_time, confidence}}
        self.correction_patterns: dict[str, dict] = {}
        # 待确认的约束候选
        self.pending_constraints: list[dict] = []
        # 已确认的约束
        self.confirmed_constraints: list[dict] = []
        self.total_corrections: int = 0
        self.min_pattern_count_for_candidate = 3  # 连续 ≥3 次一致→候选

        # 外部引用（惰性注入）
        self._episodic_store = None
        self._preference_C = None
        self._constraint_lib = None

    def set_stores(self, episodic_store=None, preference_C=None, constraint_lib=None):
        """注入外部存储引用"""
        self._episodic_store = episodic_store
        self._preference_C = preference_C
        self._constraint_lib = constraint_lib

    def on_correction(self, event: dict) -> dict:
        """
        用户纠正事件处理

        Args:
            event: {
                "context": str,       # 纠正发生时的上下文
                "user_utterance": str, # 用户说的纠正内容
                "system_action": str,  # 系统当时的行动
                "correction": str,     # 纠正内容
                "mood_at_time": float, # 当时情绪值
            }

        Returns:
            dict: {"status": "recorded"|"candidate_ready"|"confirmed",
                    "pattern_key": str, "count": int}
        """
        self.total_corrections += 1

        # 提取纠正模式
        pattern_key = self._extract_pattern(event)

        # 写情景记忆
        if self._episodic_store is not None:
            self._episodic_store.add({
                "type": "preference",
                "structured_obs": {
                    "event_type": "user_correction",
                    "pattern": pattern_key,
                    "context": event.get("context", ""),
                    "correction": event.get("correction", ""),
                },
                "actions": [],
                "outcome": event,
                "surprise": 1.5,
                "c_0": 0.3,
            })

        # 模式计数
        info = self.correction_patterns.get(pattern_key, {
            "count": 0,
            "contexts": [],
            "first_time": time.time(),
            "last_time": time.time(),
            "confidence": 0.0,
        })
        info["count"] += 1
        info["last_time"] = time.time()
        if event.get("context", "") not in info["contexts"]:
            info["contexts"].append(event.get("context", ""))
        # 置信度 = sigmoid(count / 2 - 1.5)
        info["confidence"] = 1.0 / (1.0 + 2.718 ** (-(info["count"] / 2.0 - 1.5)))
        self.correction_patterns[pattern_key] = info

        # 检查是否达到候选阈值
        if info["count"] >= self.min_pattern_count_for_candidate:
            # 生成约束候选
            candidate = self._create_constraint_candidate(pattern_key, info, event)
            if candidate and candidate not in self.pending_constraints:
                self.pending_constraints.append(candidate)
                return {
                    "status": "candidate_ready",
                    "pattern_key": pattern_key,
                    "count": info["count"],
                    "candidate": candidate,
                }

        return {"status": "recorded", "pattern_key": pattern_key, "count": info["count"]}

    def _extract_pattern(self, event: dict) -> str:
        """提取纠正模式（简化版：基于 correction + context 的 hash）"""
        correction = event.get("correction", "")
        context = event.get("context", "")
        # 关键词提取
        words = correction.lower().split()[:5] + context.lower().split()[:3]
        return ":".join(sorted(set(words)))

    def _create_constraint_candidate(self, pattern_key: str, info: dict,
                                      event: dict) -> Optional[dict]:
        """生成约束候选"""
        return {
            "candidate_id": f"candidate_{int(time.time())}",
            "pattern_key": pattern_key,
            "trigger_context": event.get("context", ""),
            "forbidden_action": event.get("system_action", ""),
            "correction_text": event.get("correction", ""),
            "count": info["count"],
            "confidence": info["confidence"],
            "created_at": time.time(),
            "scope": "global",
        }

    def confirm_constraint(self, candidate_id: str, user_approved: bool) -> bool:
        """
        用户确认/否认约束候选

        Args:
            candidate_id: 候选 ID
            user_approved: 用户确认（True）或否认（False）

        Returns:
            bool: 是否已处理
        """
        for i, candidate in enumerate(self.pending_constraints):
            if candidate["candidate_id"] == candidate_id:
                if user_approved:
                    # 写入 preference_C + constraint_lib
                    if self._preference_C is not None:
                        # 更新偏好分布
                        if hasattr(self._preference_C, "update"):
                            self._preference_C.update(candidate)

                    if self._constraint_lib is not None:
                        if hasattr(self._constraint_lib, "add_constraint"):
                            self._constraint_lib.add_constraint({
                                "condition_schema": {"context": candidate["trigger_context"]},
                                "forbidden_action": candidate["forbidden_action"],
                                "source": "user_correction",
                                "timestamp": time.time(),
                                "confirmation_required": False,
                                "scope": candidate["scope"],
                            })

                    self.confirmed_constraints.append(candidate)
                    self.pending_constraints.pop(i)
                    return True
                else:
                    # 用户否认，保留审计
                    self.pending_constraints.pop(i)
                    return False
        return False

    def get_pending_candidates(self) -> list[dict]:
        """获取待确认的约束候选列表"""
        return list(self.pending_constraints)

    def get_patterns(self) -> dict:
        """获取所有纠正模式统计"""
        return dict(self.correction_patterns)

    def get_stats(self) -> dict:
        return {
            "total_corrections": self.total_corrections,
            "patterns": len(self.correction_patterns),
            "pending_candidates": len(self.pending_constraints),
            "confirmed_constraints": len(self.confirmed_constraints),
        }