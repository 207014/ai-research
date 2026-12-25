# -*- coding: utf-8 -*-
"""
recall.py — J58 统一实时记忆检索层

认知层唯一记忆入口（G2/G4）。内部五路并行：
  - 情景（numpy 向量化 unpackbits → Jaccard + 条件化 type_sim）
  - 语义（sqlite-vec 384d + 图谱遍历 + RRF）
  - 程序（意图匹配）
  - 偏好（C 分布匹配）
  - 知识（FTS5 + sqlite-vec + RRF）

融合算法：
  RRF + tanh 置信度调制（γ=0.25, 零可学习参数）+ 场景权重表

设计依据：
  2026 SOTA 横向对比（Mem0 / Zep / Letta / MAGMA / AgeMem / CoALA）
  RRF = Elasticsearch/MongoDB/OpenSearch 工业标准
  tanh 调制 = 自推导纯解析公式，零可学习参数

验收：
  V-RT-1: P95 <= 10ms
  V-RT-2: store() 后立即 recall 可查
  V-RT-3: 并行加速验证
  V-RT-4: 缓存失效正确
  V-FUSION-1: 纯数学驱动（无 nn.Module）
     V-FUSION-2: 场景感知生效
  V-FUSION-3: 置信度调制生效
"""

import math
import time
import threading
import hashlib
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Optional, Any


# =====================================================================
# 全局常量
# =====================================================================

# RRF k 常数（每类型）
RRF_K = {
    "episodic": 60,
    "semantic": 60,
    "procedural": 50,
    "preference": 80,
    "knowledge": 60,
    "infini": 60,          # J74 六维想起：L2 Infini 压缩记忆通道（图纸 §3.4/§③.3）
}

# 基础权重（零可学习参数）
W_TYPE_BASE = {
    "episodic": 0.20,      # J74: 让出 0.10 给 infini（图纸 §3.4 ①：episodic 0.30→0.20）
    "semantic": 0.25,
    "procedural": 0.20,
    "preference": 0.10,
    "knowledge": 0.15,
    "infini": 0.10,        # J74: L2 会话长程通道（图纸 §3.4 ①：W_TYPE_BASE 加 infini 0.10）
}

# 场景权重表（固定默认值，初始值可运行时微调 ±0.05）
SCENE_WEIGHTS = {
    "decision":  {"episodic": 0.20, "semantic": 0.25, "procedural": 0.20, "preference": 0.10, "knowledge": 0.15, "infini": 0.10},
    "dialogue":  {"episodic": 0.15, "semantic": 0.30, "procedural": 0.05, "preference": 0.20, "knowledge": 0.15, "infini": 0.15},
    "planning":  {"episodic": 0.20, "semantic": 0.35, "procedural": 0.15, "preference": 0.05, "knowledge": 0.15, "infini": 0.10},
    "action":    {"episodic": 0.15, "semantic": 0.10, "procedural": 0.45, "preference": 0.05, "knowledge": 0.15, "infini": 0.10},
}

TANH_GAMMA = 0.25               # tanh 调制强度（固定，零可学习）
EPISODIC_TIMEOUT_S = 5e-3       # 每路超时 5ms
SEMANTIC_TIMEOUT_S = 5e-3
KNOWLEDGE_TIMEOUT_S = 5e-3
RECALL_CACHE_TTL_MS = 100       # 缓存 TTL
MAX_WORKERS = 3                 # 仅 3 路释放 GIL 的线程
SCENE_CHOICES = ("decision", "dialogue", "planning", "action")


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class RecallQuery:
    """统一检索查询"""
    structured_obs: dict = field(default_factory=dict)    # 当前认知状态结构描述
    intent: Optional[str] = None                          # 意图描述（技能匹配 cue）
    embedding: Optional[list[float]] = None               # 384 维语境嵌入（语义/知识用）


@dataclass
class RecallContext:
    """检索上下文"""
    context_hash: str = ""                                # 情境哈希
    domain: Optional[str] = None                          # 域（game/desktop/dialogue）
    recent_frames: list = field(default_factory=list)     # 最近 1-3 帧特征
    timestamp: int = 0                                    # 单调时间戳


@dataclass
class UnifiedRecall:
    """统一检索结果（G2/G4 — 认知层唯一结果类型）"""
    episodes: list = field(default_factory=list)          # [EpisodeWithScore] 情景
    facts: list = field(default_factory=list)             # [FactWithScore] 语义事实
    skills: list = field(default_factory=list)            # [SkillWithScore] 技能
    preferences: list = field(default_factory=list)       # [PrefWithScore] 偏好
    knowledge: list = field(default_factory=list)         # [KnowledgeWithScore] 通用知识
    compressed: list = field(default_factory=list)        # [CompressedWithScore] L2 Infini 压缩记忆（J74 六维想起）
    fused: list = field(default_factory=list)             # 跨类型统一融合排序结果
    meta: dict = field(default_factory=lambda: {
        "latency_ms": 0.0,
        "sources_hit": 0,
        "degraded_channels": [],
        "ts_cached": 0.0,
    })


# =====================================================================
# 池饱和度检测（Semaphore 包装 P2-8）
# =====================================================================

_semaphore = threading.Semaphore(MAX_WORKERS)
_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)


def submit_with_backpressure(fn, *args) -> Optional[Future]:
    """非阻塞提交，池满返回 None（降级标记）"""
    if not _semaphore.acquire(timeout=0):
        return None
    try:
        future = _executor.submit(fn, *args)
        future.add_done_callback(lambda f: _semaphore.release())
        return future
    except Exception:
        _semaphore.release()
        raise


# =====================================================================
# 缓存管理（按通道失效 + 容量上限 + TTL 惰性删除）
# =====================================================================

# 无界缓存修复（t32，2026-08-23）：主循环每步 context_hash 唯一，
# 缓存无上限 → 内存线性增长。现：LRU 容量上限 + TTL 过期惰性删除。
RECALL_CACHE_MAX = 4096              # 容量上限（与 TRACE_STORE 4096 同量级）

_recall_cache: OrderedDict[str, UnifiedRecall] = OrderedDict()   # LRU 有序（新→旧）*
_cache_by_channel: dict[str, set[str]] = {
    "episodic": set(), "semantic": set(), "procedural": set(),
    "preference": set(), "knowledge": set(), "infini": set(),   # J74: L2 Infini 通道
}


def _cache_key(query: RecallQuery, context: RecallContext, scene: str) -> str:
    raw = f"{query.structured_obs}|{context.context_hash}|{scene}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_get(ck: str) -> Optional[UnifiedRecall]:
    """命中检查 + TTL 惰性删除（t32：过期条目查询时 pop，不放回）。"""
    cached = _recall_cache.get(ck)
    if cached is None:
        return None
    age_ms = (time.monotonic() - cached.meta.get("ts_cached", 0)) * 1000
    if age_ms >= RECALL_CACHE_TTL_MS:
        _recall_cache.pop(ck, None)                  # 惰性删除过期项
        return None
    _recall_cache.move_to_end(ck)                    # LRU：命中提升为最新
    return cached


def _cache_put(ck: str, unified: UnifiedRecall):
    """写入缓存 + LRU 容量淘汰（t32：超上限淘汰最旧，同步清通道登记）。"""
    _recall_cache[ck] = unified
    _recall_cache.move_to_end(ck)
    while len(_recall_cache) > RECALL_CACHE_MAX:
        _old_key, _old_val = _recall_cache.popitem(last=False)   # 最旧淘汰
        for _ch_set in _cache_by_channel.values():
            _ch_set.discard(_old_key)


def _invalidate_affected_channels(written_item: dict):
    """按通道失效缓存（P1-3 V9 修正：非全清）"""
    item_type = written_item.get("type", "")
    if item_type in ("episodic", "frame"):
        affected = ["episodic", "knowledge"]
    elif item_type == "semantic":
        affected = ["semantic", "knowledge"]
    elif item_type == "procedural":
        affected = ["procedural"]
    elif item_type == "preference":
        affected = ["preference"]
    elif item_type in ("abstract", "infini", "compressed", "trend", "summary"):
        affected = ["infini", "knowledge"]            # J62/J63: L2 状态更新 → infini 通道失效
    else:
        affected = list(_cache_by_channel.keys())

    for ch in affected:
        for key in list(_cache_by_channel[ch]):
            _recall_cache.pop(key, None)              # TTL 语义：失效即删（不论年龄）
        _cache_by_channel[ch].clear()


# =====================================================================
# 五路检索函数
# =====================================================================

def _numpy_episodic_retrieve(query: RecallQuery, masks_packed, type_sigs,
                              episodes_list, top_k: int = 10) -> list:
    """
    numpy 向量化情景检索（unpackbits → Jaccard + 条件化 type_sim）
    
    设计依据 §X.4.1（V9 终审修正版）
    P2-2: uint8→int64 防溢出
    P2-3: np.divide 加 out= 防垃圾值
    """
    import numpy as np
    N = masks_packed.shape[0]
    if N == 0:
        return []

    # 当前查询的键集位掩码
    obs_keys = set(query.structured_obs.keys())
    # 位映射: hash(key) % 256
    q_packed = np.zeros(32, dtype=np.uint8)
    for key in obs_keys:
        bit_idx = hash(key) % 256
        byte_idx, bit_off = divmod(bit_idx, 8)
        q_packed[byte_idx] |= (1 << bit_off)

    # 类型计数向量
    q_sig = np.zeros(7, dtype=np.uint8)
    for k, v in query.structured_obs.items():
        tidx = _type_to_bucket(type(v))
        if tidx >= 0:
            q_sig[tidx] += 1

    # --- numpy 向量化位展开 ---
    query_bits = np.unpackbits(q_packed)                      # (256,) uint8
    masks_bits = np.unpackbits(masks_packed.astype(np.uint8), axis=1)  # (N, 256) uint8

    # P2-2: 用 int64 防溢出
    intersection = np.dot(masks_bits.astype(np.int64), query_bits.astype(np.int64))  # (N,)
    q_pop = np.sum(query_bits)
    m_pop = np.sum(masks_bits, axis=1)                        # (N,)

    # P2-3: np.divide 加 out= 防垃圾值
    denom = q_pop + m_pop - intersection
    jaccard = np.divide(intersection, denom,
                        where=(denom > 0),
                        out=np.zeros(N, dtype=np.float64))

    # 类型签名余弦（条件化 — 零键重叠时=0）
    denom_sig = np.linalg.norm(type_sigs, axis=1) * np.linalg.norm(q_sig)
    denom_sig[denom_sig == 0] = 1.0
    type_sim_raw = np.dot(type_sigs.astype(np.float64), q_sig.astype(np.float64)) / denom_sig
    type_sim = np.where(intersection > 0, type_sim_raw, 0.0)

    # 加权合并 0.6 Jaccard + 0.4 type_sim
    similarity = 0.6 * jaccard + 0.4 * type_sim

    # top-k 选取（argpartition）
    kth = top_k - 1
    if kth >= N:
        kth = N - 1
    top_idx = np.argpartition(-similarity, kth)[:top_k]

    # 三因子重排（recency + importance）
    now = time.time()
    scored = []
    for idx in top_idx:
        ep = episodes_list[idx] if idx < len(episodes_list) else None
        if ep is None:
            continue

        sim_score = float(similarity[idx])
        # recency: 30 天内线性衰减
        age_days = (now - ep.get("timestamp", now)) / 86400.0
        recency = max(0.0, 1.0 - age_days / 30.0)
        # importance
        surprise = ep.get("surprise", 0.0)
        hits = ep.get("hits", 0)
        importance = 0.6 * min(1.0, surprise / 5.0) + 0.3 * min(1.0, hits / 20.0) + 0.1 * 0.0
        # 三因子加权
        final_score = 0.5 * sim_score + 0.2 * recency + 0.3 * importance

        scored.append({
            "episode": ep,
            "score": final_score,
            "channel": "episodic",
            "raw_sim": sim_score,
            "recency": recency,
            "importance": importance,
        })

    scored.sort(key=lambda x: -x["score"])
    return scored


def _type_to_bucket(py_type) -> int:
    """Python 类型 → 类型桶索引（0-6）"""
    tmap = {str: 0, int: 1, float: 2, bool: 3, list: 4, dict: 5}
    for t, idx in tmap.items():
        if py_type is t:
            return idx
    return 6  # other


def _semantic_retrieve(query: RecallQuery, semantic_store_obj=None,
                       schema_lib_obj=None, top_k: int = 10) -> list:
    """
    语义检索（向量+图谱双轨 RRF）
    实际实现需要 semantic_store 和 schema_lib 实例。
    """
    results = []
    if semantic_store_obj is None or schema_lib_obj is None:
        return results
    try:
        # 向量通道
        vec_results = []
        if hasattr(semantic_store_obj, "vec_search") and query.embedding:
            vec_results = semantic_store_obj.vec_search(query.embedding, top_k=top_k * 2)
        # 图谱通道
        graph_results = []
        if hasattr(semantic_store_obj, "graph_search"):
            graph_results = semantic_store_obj.graph_search(
                query.structured_obs, query.intent, top_k=top_k * 2
            )
        # RRF 融合
        results = _rrf_merge(vec_results, graph_results, "semantic",
                             W_TYPE_BASE["semantic"], top_k)
    except Exception:
        pass
    return results


def _knowledge_retrieve(query: RecallQuery, knowledge_retriever_obj=None,
                         top_k: int = 10) -> list:
    """
    知识检索（BM25 FTS5 + sqlite-vec + RRF）
    """
    results = []
    if knowledge_retriever_obj is None:
        return results
    try:
        if hasattr(knowledge_retriever_obj, "retrieve"):
            # G4 修复(2026-08-22): KnowledgeRetriever.retrieve(query) 只接受字符串 query,
            # 旧代码传 query=structured_obs(dict)+embedding+top_k 三个参数 → TypeError 被吞 → 通道永远空。
            # 现把 structured_obs 的文本值拼成检索串,单参调用(embedding 检索由 retriever 内部 vec 通道处理)。
            obs = query.structured_obs or {}
            text_parts = []
            for v in obs.values():
                if isinstance(v, str) and v.strip():
                    text_parts.append(v.strip())
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    text_parts.append(str(v))
            search_text = " ".join(text_parts).strip()
            if not search_text:
                search_text = query.intent or ""
            entries = knowledge_retriever_obj.retrieve(search_text) if search_text else None
            results = [{
                "entry": e,
                "score": getattr(e, "score", 0.5) if not isinstance(e, dict) else e.get("score", 0.5),
                "channel": "knowledge",
            } for e in (entries or [])]
    except Exception:
        pass
    return results


def _infini_retrieve(query: RecallQuery, infini_memory_obj=None,
                     top_k: int = 10) -> list:
    """
    L2 Infini 压缩记忆检索（J74 六维想起第 6 路）
    - 用查询 embedding 检索 InfiniMemory（A_mem = σ(Q)·M / (σ(Q)·z)）
    - 结果标记 channel="infini"，经 RRF k=60 与其余五路融合
    """
    results = []
    if infini_memory_obj is None:
        return results
    try:
        q = query.embedding
        if q is None:
            # embedding 缺失：用 structured_obs 文本拼凑（弱信号，仅 fallback）
            obs = query.structured_obs or {}
            parts = [str(v) for v in obs.values() if isinstance(v, (str, int, float))]
            if not parts:
                return results
            import hashlib as _hl
            h = _hl.md5(" ".join(parts).encode()).digest()
            import struct as _st
            q = [float(_st.unpack(">d", h[i:i + 8])[0]) for i in range(0, 32, 8)]
            q = q * 8                                    # [32] → 扩到 dk 附近并归一化
        # 归一化查询向量（与记忆键同量纲）
        import numpy as _np
        qa = _np.asarray(q, dtype=_np.float64).reshape(-1)
        n = _np.linalg.norm(qa)
        if n > 0:
            qa = qa / n
        # 取 A_mem 作为压缩记忆响应（若记忆为空则返回零向量 → 无贡献）
        try:
            a_mem = infini_memory_obj.retrieve(qa)
        except ValueError:
            # 维度不匹配（qa 长度 ≠ dk）：截断/填充到 dk
            dk = getattr(infini_memory_obj, "dk", len(qa))
            if qa.shape[0] != dk:
                qp = _np.zeros(dk, dtype=_np.float64)
                qp[:min(dk, qa.shape[0])] = qa[:min(dk, qa.shape[0])]
                a_mem = infini_memory_obj.retrieve(qp)
        if a_mem is None:
            return results
        a = _np.asarray(a_mem, dtype=_np.float64).reshape(-1)
        if _np.all(a == 0.0):
            return results                            # 空记忆（分割键无信号）
        # 该通道仅 1 条响应（压缩记忆的全局读出），作为 context 条目
        results.append({
            "entry": {"channel": "infini", "compressed": True,
                      "mem_norm": float(_np.linalg.norm(a)),
                      "summary": "L2 压缩记忆读出（趋势/抽象）"},
            "score": float(min(1.0, _np.linalg.norm(a))),
            "channel": "infini",
        })
    except Exception:
        pass
    return results


def _procedural_match(intent: Optional[str], skills_dict=None) -> list:
    """程序匹配（意图→技能）"""
    results = []
    if intent is None or skills_dict is None:
        return results
    try:
        for skill_id, skill in skills_dict.items():
            trigger = skill.get("trigger", {}) if isinstance(skill, dict) else getattr(skill, "trigger", {})
            if isinstance(trigger, str):
                match = 1.0 if intent.lower() in trigger.lower() else 0.0
            elif isinstance(trigger, dict):
                # simple keyword overlap
                keys = set(trigger.keys())
                intent_keys = set(intent.lower().split())
                overlap = len(keys & intent_keys)
                match = overlap / max(len(keys), 1) if keys else 0.0
            else:
                match = 0.0
            if match >= 0.3:
                results.append({
                    "skill": skill,
                    "score": match,
                    "channel": "procedural",
                })
    except Exception:
        pass
    results.sort(key=lambda x: -x["score"])
    return results[:10]


def _preference_match(structured_obs: dict, pref_C=None) -> list:
    """偏好匹配（C 分布）"""
    results = []
    if pref_C is None:
        return results
    try:
        if hasattr(pref_C, "match"):
            entries = pref_C.match(structured_obs, k=5)
            results = [{
                "pref": e,
                "score": getattr(e, "score", 0.5) if not isinstance(e, dict) else e.get("score", 0.5),
                "channel": "preference",
            } for e in (entries or [])]
    except Exception:
        pass
    return results


def _rrf_merge(list_a: list, list_b: list, channel: str,
               w_type: float, top_k: int) -> list:
    """RRF 融合两个通道子结果"""
    # building combined map
    seen = {}
    for lst, rank_offset in [(list_a, 0), (list_b, 0)]:
        for i, item in enumerate(lst):
            item_id = id(item)
            if item_id not in seen:
                seen[item_id] = {"item": item, "ranks": {}, "score": 0.0}
            seen[item_id]["ranks"][channel] = i + 1

    # RRF scoring
    k = RRF_K.get(channel, 60)
    for item_id, data in seen.items():
        rrf_sum = 0.0
        for ch, rank in data["ranks"].items():
            rrf_sum += 1.0 / (k + rank)
        data["score"] = w_type * rrf_sum
        data["item"]["score"] = data["score"]
        data["item"]["channel"] = channel

    scored = [data["item"] for data in seen.values()]
    scored.sort(key=lambda x: -x.get("score", 0.0))
    return scored[:top_k]


# =====================================================================
# RRF + tanh 置信度调制融合（核心算法）
# =====================================================================

def _rrf_score(item: dict, channel_ranks: dict[str, list[int]],
               scene_weights: dict[str, float], confidences: dict[str, float]) -> float:
    """
    RRF 融合 + tanh 置信度调制
    
    公式（§X.3.1/§X.3.4）:
      w_eff = w_base * (1 + γ * tanh(2 * (c̄ − 0.5)))
      RRF_score = Σ w_eff(ch) * 1/(k(ch) + rank)
    """
    total = 0.0
    for ch, ranks in channel_ranks.items():
        if not ranks:
            continue
        w_base = scene_weights.get(ch, W_TYPE_BASE.get(ch, 0.1))
        c_mean = confidences.get(ch, 0.5)
        # tanh 调制（γ=0.25, 零可学习参数）
        modulation = 1.0 + TANH_GAMMA * math.tanh(2.0 * (c_mean - 0.5))
        w_eff = w_base * modulation
        k = RRF_K.get(ch, 60)
        # 取该通道最小 rank（最好排名）
        best_rank = min(ranks)
        total += w_eff * (1.0 / (k + best_rank))
    return total


def _compute_fused(all_results: dict, scene: str, top_k: int) -> list:
    """
    跨类型统一融合排序
    
    Args:
        all_results: {"episodic": [...], "semantic": [...], ...}
        scene: 场景标识
        top_k: 返回 top-k

    Returns:
        list: 融合排序结果
    """
    scene_weights = SCENE_WEIGHTS.get(scene, SCENE_WEIGHTS["decision"])

    # 收集所有条目，建立通道→排名映射
    channel_ranks: dict[str, list[int]] = {ch: [] for ch in scene_weights}
    all_items: list[dict] = []

    for ch, items in all_results.items():
        ranks = channel_ranks[ch]
        for i, item in enumerate(items):
            item = dict(item)  # copy
            item["_channel"] = ch
            item["_rank_in_channel"] = i + 1
            ranks.append(i + 1)
            all_items.append(item)

    # 计算各通道平均置信度
    confidences: dict[str, float] = {}
    for ch, items in all_results.items():
        if items:
            confs = [it.get("confidence", 0.5) if isinstance(it, dict) else 0.5 for it in items]
            confidences[ch] = sum(confs) / len(confs)
        else:
            confidences[ch] = 0.5

    # 每 item 计算 RRF + tanh 融合得分
    for item in all_items:
        ch = item["_channel"]
        # 仅包含该 item 自身的排名
        item_ranks = {ch: [item["_rank_in_channel"]]}
        item["fusion_score"] = _rrf_score(item, item_ranks, scene_weights, confidences)

    # 按融合得分降序排序
    all_items.sort(key=lambda x: -x["fusion_score"])
    return all_items[:top_k]


# =====================================================================
# RecallCoordinator（主调度类）
# =====================================================================

class RecallCoordinator:
    """
    统一检索协调器（J58）
    
    持有各路存储引用，管理并发调度与缓存。
    单例，由 memory_persist 包初始化。
    """

    def __init__(self):
        # 外部注入的存储实例
        self.memory = None                      # Memory 实例
        self.semantic_store = None              # SemanticStore 实例
        self.procedural_store = None            # ProceduralStore 实例
        self.schema_lib = None                  # SchemaLib 实例
        self.knowledge_retriever = None         # KnowledgeRetriever 实例
        self.infini_memory = None               # InfiniMemory 实例（J74 L2 通道）
        self.pref_C = None                      # 偏好 C 实例

        # numpy 位掩码矩阵（情景检索用）
        self.masks_packed = None                # np.ndarray (N, 32) uint8
        self.type_sigs = None                   # np.ndarray (N, 7) uint8
        self._episodic_list = []                # list[dict] episode dicts

    def _get_skills_dict(self) -> dict:
        """获取技能字典"""
        if self.memory and hasattr(self.memory, "skills"):
            return self.memory.skills
        return {}

    async def recall(self, query: RecallQuery, context: RecallContext,
                      top_k: int = 10, scene: str = "decision") -> UnifiedRecall:
        """
        统一检索入口（认知层唯一调用点）
        
        内部五路并行：
          - 3 路 ThreadPoolExecutor（释放 GIL: numpy/sqlite-vec/FTS5）
          - 2 路内联（程序/偏好，开销 <0.3ms）
        """
        t_start = time.perf_counter()

        # 缓存查询（LRU 命中提升 + TTL 惰性删除）
        ck = _cache_key(query, context, scene)
        cached = _cache_get(ck)
        if cached is not None:
            return cached

        # 并发检索
        # 实时性修复（审计 RED）：此前 5 路全部内联在调用方 event loop 线程同步执行——
        # 语义全表扫描（semantic_vec SELECT + numpy 余弦）与知识 FTS5 MATCH 会长时间占住
        # 该线程，且注释声称"通过 executor 释放 GIL"与实际实现不符。
        # 现按模块自身设计（'3 路 ThreadPoolExecutor（释放 GIL: numpy/sqlite-vec/FTS5）'）
        # 将 episodic/semantic/knowledge 提交到既有线程池（submit_with_backpressure，
        # 池满时该通道降级为空）；procedural/preference 保持内联（开销 <0.3ms）。
        tasks = {}

        def _submit_bg(ch_name: str, fn) -> Optional[asyncio.Future]:
            """提交到全局线程池；池满返回 None（降级标记，不阻塞调用方）"""
            fut = submit_with_backpressure(fn)
            if fut is None:
                return None
            return asyncio.wrap_future(fut)

        # --- 3 路释放 GIL 的检索 → 线程池（numpy / sqlite-vec / FTS5） ---
        tasks["episodic"] = _submit_bg("episodic", lambda: (
            _numpy_episodic_retrieve(
                query, self.masks_packed, self.type_sigs,
                self._episodic_list, top_k)
            if self.masks_packed is not None and len(self._episodic_list) > 0
            else []))
        tasks["semantic"] = _submit_bg("semantic", lambda: _semantic_retrieve(
            query, self.semantic_store, self.schema_lib, top_k))
        tasks["knowledge"] = _submit_bg("knowledge", lambda: _knowledge_retrieve(
            query, self.knowledge_retriever, top_k))
        tasks["infini"] = _submit_bg("infini", lambda: _infini_retrieve(
            query, self.infini_memory, top_k))

        # --- 2 路内联（开销极小）——包装为协程以便 gather 统一处理 ---
        async def _inline_procedural():
            return _procedural_match(query.intent, self._get_skills_dict())

        async def _inline_preference():
            return _preference_match(query.structured_obs, self.pref_C)

        tasks["procedural"] = _inline_procedural()
        tasks["preference"] = _inline_preference()

        # gather（return_exceptions=True 单路异常不影响其他；None = 池满降级）
        channel_order = ["episodic", "semantic", "knowledge", "infini", "procedural", "preference"]
        valid_channels = [ch for ch in channel_order if tasks.get(ch) is not None]
        coros = [tasks[ch] for ch in valid_channels]
        gathered = await asyncio.gather(*coros, return_exceptions=True)

        channel_names = valid_channels
        all_results: dict[str, list] = {}
        degraded = []
        sources_hit = 0

        for ch, result in zip(channel_names, gathered):
            if isinstance(result, (asyncio.TimeoutError, Exception)):
                degraded.append(ch)
                all_results[ch] = []
            else:
                if result is None:
                    result = []
                all_results[ch] = result
                if len(result) > 0:
                    sources_hit += 1

        # 池满/降级通道 → 空结果（不阻塞调用方）
        for ch in channel_order:
            if tasks.get(ch) is None:
                degraded.append(ch)
                all_results[ch] = []

        # 融合
        fused = _compute_fused(all_results, scene, top_k)

        # 组织 UnifiedRecall
        unified = UnifiedRecall(
            episodes=all_results.get("episodic", []),
            facts=all_results.get("semantic", []),
            skills=all_results.get("procedural", []),
            preferences=all_results.get("preference", []),
            knowledge=all_results.get("knowledge", []),
            compressed=all_results.get("infini", []),   # J74: L2 Infini 压缩记忆通道
            fused=fused,
            meta={
                "latency_ms": (time.perf_counter() - t_start) * 1000,
                "sources_hit": sources_hit,
                "degraded_channels": degraded,
                "ts_cached": time.monotonic(),
            },
        )

        # 更新缓存（通道注册；t32: 用 _cache_put 走 LRU 容量上限淘汰）
        _cache_put(ck, unified)
        # 通道登记保持原逻辑（P1-3 按通道失效非全清）：仅登记有结果通道；
        # 全空结果缓存键不登记任何通道（旧缺口），由容量上限 + TTL 兜底淘汰
        # （t32 修复重点——这正是需要容量上限的原因，不扩大登记范围破坏非全清）。
        for ch, items in all_results.items():
            if len(items) > 0:
                _cache_by_channel[ch].add(ck)

        return unified

    def invalidate_cache(self, written_item: dict):
        """写入后按通道失效缓存"""
        _invalidate_affected_channels(written_item)

    def sync_masks_from_memory(self):
        """从 Memory 实例同步 numpy 位掩码矩阵"""
        if self.memory is None:
            return
        import numpy as np
        episodes = self.memory.episodes
        if not episodes:
            self.masks_packed = np.empty((0, 32), dtype=np.uint8)
            self.type_sigs = np.empty((0, 7), dtype=np.uint8)
            self._episodic_list = []
            return

        N = len(episodes)
        masks = np.zeros((N, 32), dtype=np.uint8)
        sigs = np.zeros((N, 7), dtype=np.uint8)
        ep_list = []

        for i, ep in enumerate(episodes):
            ep_dict = ep.to_dict() if hasattr(ep, "to_dict") else ep
            ep_list.append(ep_dict)

            obs = ep_dict.get("structured_obs", {})
            # 位映射
            for key in obs.keys():
                bit_idx = hash(key) % 256
                byte_idx, bit_off = divmod(bit_idx, 8)
                masks[i, byte_idx] |= (1 << bit_off)

            # 类型计数
            for k, v in obs.items():
                tidx = _type_to_bucket(type(v))
                if tidx >= 0:
                    sigs[i, tidx] += 1

        self.masks_packed = masks
        self.type_sigs = sigs
        self._episodic_list = ep_list


# =====================================================================
# 全局单例
# =====================================================================

_coordinator: Optional[RecallCoordinator] = None


def get_coordinator() -> RecallCoordinator:
    """获取全局协调器单例"""
    global _coordinator
    if _coordinator is None:
        _coordinator = RecallCoordinator()
    return _coordinator


async def recall(query: RecallQuery, context: RecallContext,
                  top_k: int = 10, scene: str = "decision") -> UnifiedRecall:
    """
    统一记忆检索入口（J58 顶层函数）
    
    认知层（planner/language_engine/conversation_handler/EMotion/action_gate/habit）
    只调此函数，不直接调任何 store 类（G2/G4）。
    """
    coord = get_coordinator()
    return await coord.recall(query, context, top_k, scene)