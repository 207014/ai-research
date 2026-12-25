# -*- coding: utf-8 -*-
"""
memory.py — V8 记忆系统（四类记忆 + 惊讶门控 + log-odds 置信度）

施工手册引用：
  第 10 章：记忆系统（M11）
  10.1：四类记忆总表（工作记忆/情景记忆/语义记忆/程序记忆）
  10.2：惊讶门控（连续置信度 c ∈ [0,1]，非二元）
  10.3：情景检索（按结构而非按像素，结构对齐得分）
  10.4：程序记忆（技能生命周期：候选→验收门→入库→巩固/降级→遗忘）
  25.5 Step 5：接线 J25（惊讶信号→存储）/ J30（检索→L5）
  附录 B: class Memory

接线：
  IN:  J25（surprise_t, episode_package）
  OUT: J30（list[Episode] / list[Skill] / SchemaInstance）

验收标准：
  10.2：惊讶门控写入/拒绝（测试 high/low surprise）
  10.3：情景检索返回结构相似度 top-k
  10.4：技能生命周期全流程（候选→验收→入库→降级）
  B4：不干扰其他模块回归

Step 14b 修改：
  - LRU_CAPACITY=10000 → EPISODIC_MEMORY_BUDGET_BYTES=2GB（字节硬上限）
  - store() 加入字节记账 + 重要性比率淘汰
  - from_dict() 反序列化恢复
  - 自定义四操作消解（ADD/UPDATE/DELETE/NOOP）
  - update_confidence() 线性→log-odds
  - numpy 位掩码矩阵增量维护（masks_packed, type_sigs）
"""

import math
import time
import json
from collections import deque
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

SURPRISE_THRESHOLD = 2.0        # θ_surprise（初始值，自适应调整）
C_CONFIDENCE_INIT_K = 2.0       # 置信度初始映射斜率 k
CONFIDENCE_ETA = 0.1            # 置信度更新步长 η（线性模式保留用于旧兼容）
CONFIRM_DELTA = 0.3             # log-odds 印证增量 δ_confirm
FALSIFY_DELTA = 0.3             # log-odds 证伪增量 δ_falsify
C_CONFIRM_THRESHOLD = 0.9       # 固化阈值（转入语义记忆）
C_DECAY_THRESHOLD = 0.1         # 衰减阈值（删除）
STRUCTURAL_MATCH_K = 3          # 检索 top-k

# Step 14b: 条数上限 → 字节硬上限（2GB）
LRU_CAPACITY = 10000            # 保留旧常量兼容
EPISODIC_MEMORY_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # 2GB

SKILL_SUCCESS_THRESHOLD = 0.8   # 技能验收门成功率阈值
SKILL_USE_COUNT_FOR_CONFIRM = 5 # 技能巩固所需使用次数
SKILL_DEGRADE_THRESHOLD = 0.3   # 技能降级阈值
SKILL_FORGET_DAYS = 90          # 技能遗忘天数

# 四操作消解
MAX_DEDUP_VERSIONS = 20          # 同 dedup_key 最大版本数


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class Episode:
    """
    情景记忆条目（10.2 连续置信度经验场）

    Fields:
        structured_obs: 当前情境的结构描述（dict）
        actions: 执行的动作序列
        outcome: 结果观察
        surprise: 写入时的惊讶值
        confidence: 连续置信度 c ∈ [0,1]
        timestamp: 存储时间
        hits: 检索命中次数（重要性加权）
        importance: 合成重要性
        dedup_key: 去重键（context_hash:action_type）
        status: active|retired|decayed
        version_seq: 同 dedup_key 版本号
    """
    structured_obs: dict
    actions: list
    outcome: Any
    surprise: float
    confidence: float = 0.5
    timestamp: float = 0.0
    hits: int = 0
    importance: float = 0.0
    dedup_key: str = ""
    status: str = "active"
    version_seq: int = 1

    def to_dict(self) -> dict:
        return {
            "structured_obs": self.structured_obs,
            "actions": self.actions,
            "outcome": self.outcome,
            "surprise": self.surprise,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "hits": self.hits,
            "importance": self.importance,
            "dedup_key": self.dedup_key,
            "status": self.status,
            "version_seq": self.version_seq,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        """从 dict 反序列化恢复（Step 14b 新增）"""
        return cls(
            structured_obs=d.get("structured_obs", {}),
            actions=d.get("actions", []),
            outcome=d.get("outcome"),
            surprise=d.get("surprise", 0.0),
            confidence=d.get("confidence", 0.5),
            timestamp=d.get("timestamp", 0.0),
            hits=d.get("hits", 0),
            importance=d.get("importance", 0.0),
            dedup_key=d.get("dedup_key", ""),
            status=d.get("status", "active"),
            version_seq=d.get("version_seq", 1),
        )


@dataclass
class Skill:
    """
    程序记忆条目（10.4 技能表征）

    Fields:
        tier: "atom"（原子）或 "combo"（组合）
        trigger: 触发情境图式描述
        body: 动作原语序列（含槽位）
        postcondition: 期望结果图式
        stats: {uses, successes, failures, avg_F_reduction}
    """
    tier: str                          # "atom" | "combo"
    trigger: dict                      # 触发情境图式
    body: list                         # 动作原语序列
    postcondition: dict                # 期望结果图式
    stats: dict = field(default_factory=lambda: {
        "uses": 0, "successes": 0, "failures": 0,
        "avg_F_reduction": 0.0, "last_used": 0.0
    })
    skill_id: str = ""
    timestamp: float = 0.0
    learner_version: str = ""
    confidence: float = 0.5

    def success_rate(self) -> float:
        total = self.stats["successes"] + self.stats["failures"]
        if total == 0:
            return 0.0
        return self.stats["successes"] / total

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "trigger": self.trigger,
            "body": self.body,
            "postcondition": self.postcondition,
            "stats": dict(self.stats),
            "skill_id": self.skill_id,
            "timestamp": self.timestamp,
            "learner_version": self.learner_version,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Skill":
        """从 dict 反序列化恢复（Step 14b 新增）"""
        return cls(
            tier=d.get("tier", "atom"),
            trigger=d.get("trigger", {}),
            body=d.get("body", []),
            postcondition=d.get("postcondition", {}),
            stats=dict(d.get("stats", {})),
            skill_id=d.get("skill_id", ""),
            timestamp=d.get("timestamp", 0.0),
            learner_version=d.get("learner_version", ""),
            confidence=d.get("confidence", 0.5),
        )


@dataclass
class SemanticNode:
    """
    语义记忆节点（概念图式网络节点）

    Fields:
        schema_id: 对应图式 ID
        labels: 多语言标签 {zh: "...", en: "..."}
        evidence_count: 支撑实例数
        first_seen: 首次出现时间
        last_seen: 最近出现时间
        domain: 适用域标签
    """
    schema_id: str
    labels: dict = field(default_factory=dict)
    evidence_count: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    domain: str = "unverified"

    def to_dict(self) -> dict:
        return {
            "schema_id": self.schema_id,
            "labels": dict(self.labels),
            "evidence_count": self.evidence_count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "domain": self.domain,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SemanticNode":
        """从 dict 反序列化恢复（Step 14b 新增）"""
        return cls(
            schema_id=d.get("schema_id", ""),
            labels=d.get("labels", {}),
            evidence_count=d.get("evidence_count", 0),
            first_seen=d.get("first_seen", 0.0),
            last_seen=d.get("last_seen", 0.0),
            domain=d.get("domain", "unverified"),
        )


# =====================================================================
# 惊讶门控
# =====================================================================

def compute_surprise(dF: float, sigma_F: float = 1.0,
                     info_gain: float = 0.0, tau_mi: float = 1.0) -> float:
    """
    惊讶值计算（10.2 式）

    surprise_t = max( |ΔF_t|/σ_F,  I(goal; outcome_t)/τ_mi )
    """
    term1 = abs(dF) / max(sigma_F, 1e-12)
    term2 = info_gain / max(tau_mi, 1e-12)
    return max(term1, term2, 0.0)


def surprise_gate(surprise: float, threshold: float = SURPRISE_THRESHOLD) -> bool:
    """惊讶门控：surprise > θ 允许写入"""
    return surprise > threshold


# =====================================================================
# log-odds 置信度（V8 手册 §10.2，Step 14b PRE-2 改造）
# =====================================================================

def initial_confidence(surprise: float, threshold: float = SURPRISE_THRESHOLD,
                       k: float = C_CONFIDENCE_INIT_K) -> float:
    """
    写入先验置信度（10.2）

    c_0 = sigmoid(k·(surprise − θ))
    """
    x = k * (surprise - threshold)
    if x > 100:
        return 1.0
    if x < -100:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    """logit 函数（概率→对数几率）"""
    p = max(1e-12, min(1 - 1e-12, p))
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """sigmoid 函数（对数几率→概率）"""
    if x > 100:
        return 1.0
    if x < -100:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def update_confidence(c: float, confirmed: bool, eta: float = None) -> float:
    """
    置信度更新 — log-odds 空间（Step 14b PRE-2 改造）

    印证:  logit(c) += δ_confirm
    证伪:  logit(c) −= δ_falsify

    保留线性公式作为 eta 参数兼容——当 eta 传入时使用线性公式。
    默认使用 log-odds（手册 §10.2 line 2303-2316）。
    """
    if eta is not None:
        # 线性公式（旧兼容）
        if confirmed:
            c_new = c + eta * (1.0 - c)
        else:
            c_new = c * (1.0 - eta)
        return max(0.0, min(1.0, c_new))

    # log-odds 更新（新默认）
    l = logit(c)
    if confirmed:
        l += CONFIRM_DELTA
    else:
        l -= FALSIFY_DELTA
    return sigmoid(l)


# =====================================================================
# 键→位掩码工具（Step 14b 新增）
# =====================================================================

def _obs_to_bits(structured_obs: dict) -> np.ndarray:
    """从结构化观察生成 256 位打包掩码 (32,) uint8"""
    packed = np.zeros(32, dtype=np.uint8)
    for key in structured_obs.keys():
        bit_idx = hash(key) % 256
        byte_idx, bit_off = divmod(bit_idx, 8)
        packed[byte_idx] |= (1 << bit_off)
    return packed


def _obs_to_type_sig(structured_obs: dict) -> np.ndarray:
    """从结构化观察生成类型签名向量 (7,) uint8"""
    sig = np.zeros(7, dtype=np.uint8)
    for k, v in structured_obs.items():
        tidx = _type_to_bucket(type(v))
        if tidx >= 0:
            sig[tidx] += 1
    return sig


def _type_to_bucket(py_type) -> int:
    """Python 类型 → 类型桶索引（0-6）"""
    tmap = {str: 0, int: 1, float: 2, bool: 3, list: 4, dict: 5}
    for t, idx in tmap.items():
        if py_type is t:
            return idx
    return 6  # other


def _estimate_episode_bytes(episode: Episode) -> int:
    """估算单条情景条目字节数（Step 14b 字节记账用）"""
    obs_size = len(json.dumps(episode.structured_obs)) if episode.structured_obs else 100
    act_size = len(json.dumps(episode.actions)) if episode.actions else 50
    out_size = len(json.dumps(episode.outcome)) if episode.outcome else 50
    return obs_size + act_size + out_size + 64  # 元数据开销


def _resolve_dedup(episodes: list, dedup_key: str, new_confidence: float) -> str:
    """
    四操作消解判定（Step 14b 新增）

    Returns:
        str: "ADD" | "UPDATE" | "DELETE" | "NOOP"
    """
    if not dedup_key:
        return "ADD"

    # 统计同 dedup_key 的活跃条目和历史版本
    active_entries = [e for e in episodes if e.dedup_key == dedup_key and e.status == "active"]
    all_entries = [e for e in episodes if e.dedup_key == dedup_key]

    if len(all_entries) >= MAX_DEDUP_VERSIONS:
        return "NOOP"

    if not active_entries:
        return "ADD"

    max_conf = max(e.confidence for e in active_entries)
    if new_confidence > max_conf:
        return "UPDATE"

    return "NOOP"


# =====================================================================
# 记忆系统（主线类）
# =====================================================================

class Memory:
    """
    记忆系统（V8 M11，第 10 章）

    四类记忆：
      - 工作记忆：当前任务的上下文（精度门控，直接寻址）
      - 情景记忆：高惊讶事件快照（惊讶门控写入，结构相似度检索）
      - 语义记忆：概念图式网络（≥3 次相似情景触发抽象）
      - 程序记忆：技能 = 可执行程序（验收门入库）

    接线：J25 / J30

    Step 14b 新增：
      - from_dict() 反序列化
      - numpy 位掩码矩阵增量维护（masks_packed, type_sigs）
      - 字节记账 2GB 上限
      - 四操作消解
    """

    def __init__(self, capacity: int = LRU_CAPACITY):
        # ---- 工作记忆 ----
        self.working_memory: dict = {}
        self.wm_slots: int = 7

        # ---- 情景记忆 ----
        self.episodes: list[Episode] = []
        self.capacity = capacity
        self.surprise_threshold = SURPRISE_THRESHOLD

        # ---- 语义记忆 ----
        self.semantic_network: dict[str, SemanticNode] = {}

        # ---- 程序记忆 ----
        self.skills: dict[str, Skill] = {}
        self.skill_candidates: list[Skill] = []

        # ---- 统计 ----
        self.total_stored = 0
        self.total_rejected = 0
        self.history_surprise = deque(maxlen=100)

        # ---- Step 14b 字节记账 ----
        self._total_bytes_estimate: int = 0

        # ---- Step 14b numpy 位掩码矩阵（增量维护）----
        self.masks_packed: Optional[np.ndarray] = None     # (N, 32) uint8
        self.type_sigs: Optional[np.ndarray] = None        # (N, 7) uint8
        self._free_slots: list[int] = []                   # 可复用的行索引

    # =================================================================
    # 工作记忆（10.1 精度门控）
    # =================================================================

    def wm_set(self, key: str, value: Any) -> bool:
        if key in self.working_memory:
            self.working_memory[key] = value
            return True
        if len(self.working_memory) < self.wm_slots:
            self.working_memory[key] = value
            return True
        return False

    def wm_get(self, key: str) -> Optional[Any]:
        return self.working_memory.get(key)

    def wm_clear(self):
        self.working_memory.clear()

    # =================================================================
    # 情景记忆（10.2 惊讶门控 + 10.3 结构检索）
    # =================================================================

    def _maintain_masks(self, episode_idx: int, structured_obs: dict):
        """增量维护 numpy 位掩码矩阵"""
        packed = _obs_to_bits(structured_obs)
        sig = _obs_to_type_sig(structured_obs)

        if self.masks_packed is None:
            # 首次初始化
            self.masks_packed = packed.reshape(1, 32)
            self.type_sigs = sig.reshape(1, 7)
            return

        # 检查是否可复用 free slot
        if self._free_slots:
            idx = self._free_slots.pop(0)
            self.masks_packed[idx] = packed
            self.type_sigs[idx] = sig
        else:
            # 追加
            self.masks_packed = np.append(self.masks_packed, packed.reshape(1, 32), axis=0)
            self.type_sigs = np.append(self.type_sigs, sig.reshape(1, 7), axis=0)

    def _evict_episodes_by_bytes(self):
        """字节上限淘汰（重要性/字节比率）"""
        while self._total_bytes_estimate > EPISODIC_MEMORY_BUDGET_BYTES and len(self.episodes) > 0:
            # 按 (hits * confidence) / bytes 比率升序排序
            self.episodes.sort(
                key=lambda e: (e.hits * e.confidence) / max(_estimate_episode_bytes(e), 1)
            )
            removed = self.episodes.pop(0)
            self._total_bytes_estimate -= _estimate_episode_bytes(removed)
            # 记录被淘汰条目的信息供审计
            if hasattr(self, '_eviction_log'):
                self._eviction_log.append({
                    "removed_dedup": removed.dedup_key,
                    "hits": removed.hits,
                    "confidence": removed.confidence,
                    "surprise": removed.surprise,
                    "estimated_bytes": _estimate_episode_bytes(removed),
                    "timestamp": time.time(),
                })

    def store(self, structured_obs: dict, actions: list, outcome: Any,
              surprise: float, dedup_key: str = "") -> dict:
        """
        惊讶门控存储（J25 接线点）— Step 14b 增强版

        含字节记账 + 四操作消解 + numpy 掩码增量维护

        Returns:
            dict: {"status": "written"|"rejected"|"skipped",
                    "operation": str, "dedup_key": str, "bytes": int}
        """
        self.history_surprise.append(surprise)

        # 惊讶门控
        if not surprise_gate(surprise, self.surprise_threshold):
            self.total_rejected += 1
            return {"status": "rejected", "operation": "gate", "dedup_key": dedup_key, "bytes": 0}

        # 生成 dedup_key
        if not dedup_key:
            action_type = str(hash(str(actions)) % (2**32))
            context_hash = str(hash(str(structured_obs)) % (2**32))
            dedup_key = f"{context_hash}:{action_type}"

        # 初始置信度
        c0 = initial_confidence(surprise, self.surprise_threshold)

        # 四操作消解
        operation = _resolve_dedup(self.episodes, dedup_key, c0)

        if operation == "NOOP":
            return {"status": "skipped", "operation": "NOOP", "dedup_key": dedup_key, "bytes": 0}

        # 计算重要性
        importance = 0.6 * min(1.0, surprise / 5.0) + 0.3 * min(1.0, 0) + 0.1 * 0.0

        # 创建条目
        episode = Episode(
            structured_obs=structured_obs,
            actions=list(actions),
            outcome=outcome,
            surprise=surprise,
            confidence=c0,
            timestamp=time.time(),
            hits=0,
            importance=importance,
            dedup_key=dedup_key,
            status="active",
            version_seq=1,
        )

        est_bytes = _estimate_episode_bytes(episode)

        if operation == "UPDATE":
            # 标记旧活跃条目为 retired
            for e in self.episodes:
                if e.dedup_key == dedup_key and e.status == "active":
                    e.status = "retired"
            # 计算版本号
            max_ver = max((e.version_seq for e in self.episodes if e.dedup_key == dedup_key), default=0)
            episode.version_seq = max_ver + 1

        # LRU 字节上限管理
        self._total_bytes_estimate += est_bytes
        self._evict_episodes_by_bytes()

        self.episodes.append(episode)
        self.total_stored += 1

        # 增量维护 numpy 位掩码
        idx = len(self.episodes) - 1
        self._maintain_masks(idx, structured_obs)

        # 自适应阈值（90 分位），deque(maxlen=100) 自动限长
        if len(self.history_surprise) >= 100:
            self.surprise_threshold = float(np.percentile(list(self.history_surprise), 90))

        return {
            "status": "written",
            "operation": operation,
            "dedup_key": dedup_key,
            "bytes": est_bytes,
            "episode_index": len(self.episodes) - 1,
        }

    def retrieve(self, query_schema: dict, k: int = STRUCTURAL_MATCH_K) -> list[Episode]:
        """
        情景检索（10.3 按结构相似度）

        保留作回归/A-B 基线（P2-9 过渡期兼容）。
        Step 14b 后认知层改用 memory_persist.recall()。
        """
        if not self.episodes:
            return []

        scored = []
        for ep in self.episodes:
            sim = structural_similarity(query_schema, ep.structured_obs)
            scored.append((sim, ep))

        scored.sort(key=lambda x: -x[0])

        results = []
        for sim, ep in scored[:k]:
            ep.hits += 1
            results.append(ep)

        return results

    def retrieve_by_id(self, index: int) -> Optional[Episode]:
        if 0 <= index < len(self.episodes):
            return self.episodes[index]
        return None

    def confirm_episode(self, index: int, confirmed: bool) -> bool:
        """
        印证/证伪情景条目，更新置信度（log-odds）
        """
        if index < 0 or index >= len(self.episodes):
            return False

        ep = self.episodes[index]
        ep.confidence = update_confidence(ep.confidence, confirmed)

        if ep.confidence > C_CONFIRM_THRESHOLD:
            schema_id = f"schema_{self.total_stored}_{int(time.time())}"
            node = SemanticNode(
                schema_id=schema_id,
                evidence_count=1,
                first_seen=ep.timestamp,
                last_seen=time.time(),
                domain="unverified"
            )
            self.semantic_network[schema_id] = node
            return True

        if ep.confidence < C_DECAY_THRESHOLD:
            self.episodes.pop(index)
            return False

        return False

    # =================================================================
    # 语义记忆（10.1 概念图式网络）
    # =================================================================

    def semantic_add_node(self, schema_id: str, labels: dict = None,
                          domain: str = "unverified") -> SemanticNode:
        node = SemanticNode(
            schema_id=schema_id,
            labels=labels or {},
            evidence_count=1,
            first_seen=time.time(),
            last_seen=time.time(),
            domain=domain
        )
        self.semantic_network[schema_id] = node
        return node

    def semantic_get_node(self, schema_id: str) -> Optional[SemanticNode]:
        return self.semantic_network.get(schema_id)

    def semantic_list_nodes(self) -> list[SemanticNode]:
        return list(self.semantic_network.values())

    def semantic_find_by_label(self, label: str, lang: str = "zh") -> list[SemanticNode]:
        results = []
        for node in self.semantic_network.values():
            lbl = node.labels.get(lang, "")
            if label.lower() in lbl.lower():
                results.append(node)
        return results

    # =================================================================
    # 程序记忆（10.4 技能生命周期）
    # =================================================================

    def skill_add_candidate(self, skill: Skill):
        skill.skill_id = f"skill_cand_{len(self.skill_candidates)}_{int(time.time())}"
        self.skill_candidates.append(skill)

    def skill_verify(self, skill_id: str, world_model_check: bool = True,
                     mdl_check: bool = True, 实测_success: Optional[bool] = None) -> bool:
        skill = None
        for s in self.skill_candidates:
            if s.skill_id == skill_id:
                skill = s
                break
        if skill is None:
            return False

        if not world_model_check:
            return False
        if not mdl_check:
            return False
        if 实测_success is not None and not 实测_success:
            return False

        skill.timestamp = time.time()
        new_id = f"skill_{len(self.skills)}_{int(time.time())}"
        skill.skill_id = new_id
        self.skills[new_id] = skill
        self.skill_candidates = [s for s in self.skill_candidates if s.skill_id != skill_id]
        return True

    def skill_record_use(self, skill_id: str, success: bool,
                         F_reduction: float = 0.0):
        skill = self.skills.get(skill_id)
        if skill is None:
            return

        skill.stats["uses"] += 1
        skill.stats["last_used"] = time.time()
        if success:
            skill.stats["successes"] += 1
        else:
            skill.stats["failures"] += 1

        n = skill.stats["uses"]
        old_avg = skill.stats["avg_F_reduction"]
        skill.stats["avg_F_reduction"] = old_avg + (F_reduction - old_avg) / n

        sr = skill.success_rate()
        if sr >= SKILL_SUCCESS_THRESHOLD and skill.stats["uses"] >= SKILL_USE_COUNT_FOR_CONFIRM:
            skill.stats["confirmed"] = True

        if skill.stats["uses"] >= 5 and sr < SKILL_DEGRADE_THRESHOLD:
            self.skills.pop(skill_id, None)
            ep = Episode(
                structured_obs=skill.trigger,
                actions=skill.body,
                outcome={"degraded_skill": skill_id},
                surprise=0.5,
                confidence=0.3,
                timestamp=time.time()
            )
            self.episodes.append(ep)

    def match_skill(self, intent: dict, threshold: float = 0.7) -> list[Skill]:
        scored = []
        for skill in self.skills.values():
            match = structural_similarity(intent, skill.trigger)
            if match >= threshold:
                scored.append((match, skill))
        scored.sort(key=lambda x: -x[0])
        return [s for _, s in scored]

    def skills_list(self) -> list[Skill]:
        return list(self.skills.values())

    # =================================================================
    # 系统级操作
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "working_memory_slots": len(self.working_memory),
            "episodic_count": len(self.episodes),
            "episodic_bytes_estimate": self._total_bytes_estimate,
            "semantic_count": len(self.semantic_network),
            "skills_count": len(self.skills),
            "skill_candidates": len(self.skill_candidates),
            "total_stored": self.total_stored,
            "total_rejected": self.total_rejected,
            "surprise_threshold": self.surprise_threshold,
        }

    def to_dict(self) -> dict:
        """序列化整个记忆系统（用于检查点）"""
        return {
            "working_memory": dict(self.working_memory),
            "episodes": [e.to_dict() for e in self.episodes],
            "semantic_network": {k: v.to_dict() for k, v in self.semantic_network.items()},
            "skills": {k: v.to_dict() for k, v in self.skills.items()},
            "stats": self.get_stats(),
            "_total_bytes_estimate": self._total_bytes_estimate,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Memory":
        """从 dict 反序列化恢复（Step 14b 新增）"""
        mem = cls(capacity=LRU_CAPACITY)
        mem.working_memory = dict(d.get("working_memory", {}))
        mem.episodes = [Episode.from_dict(e) for e in d.get("episodes", [])]
        mem.semantic_network = {
            k: SemanticNode.from_dict(v) for k, v in d.get("semantic_network", {}).items()
        }
        mem.skills = {
            k: Skill.from_dict(v) for k, v in d.get("skills", {}).items()
        }
        mem._total_bytes_estimate = d.get("_total_bytes_estimate", 0)
        stats = d.get("stats", {})
        mem.total_stored = stats.get("total_stored", len(mem.episodes))
        mem.total_rejected = stats.get("total_rejected", 0)
        mem.surprise_threshold = stats.get("surprise_threshold", SURPRISE_THRESHOLD)
        return mem


# =====================================================================
# 结构相似度（保留供旧 retrieve/match_skill 使用）
# =====================================================================

def structural_similarity(obs_a: dict, obs_b: dict) -> float:
    """
    计算两个结构化观察的结构相似度（简化版）

    保留作回归/A-B 基线（P2-9 过渡期兼容）。
    Step 14b 后情景检索改用 numpy 向量化。
    """
    keys_a = set(obs_a.keys())
    keys_b = set(obs_b.keys())

    if not keys_a or not keys_b:
        return 0.0

    intersection = keys_a & keys_b
    union = keys_a | keys_b
    jaccard = len(intersection) / max(len(union), 1)

    type_match = 0.0
    if intersection:
        matches = 0
        for k in intersection:
            if type(obs_a[k]) == type(obs_b[k]):
                matches += 1
        type_match = matches / len(intersection)

    return 0.6 * jaccard + 0.4 * type_match


# =====================================================================
# 快捷函数
# =====================================================================

def create_memory() -> Memory:
    """创建一个标准配置的记忆系统实例"""
    return Memory(capacity=LRU_CAPACITY)