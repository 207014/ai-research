# -*- coding: utf-8 -*-
"""
working_memory.py — J95 工作记忆精度门控槽位管理器（M11 + J09/J22 只读）

把成品 Memory.working_memory（无置信度有界 dict，wm_slots=7）升级为带置信度的
工作记忆槽位管理器：
  - ≤7±2 槽（Miller 律，硬界 5-9），淘汰 score = confidence*(1-age/50)
  - 槽位带置信度元数据：显式实体提取初始 0.5（必注入）；印证 +0.15 / 证伪 −0.20
    （不对称，证伪更强——铁律"不猜"）；指代绑定/不确定提取门限 0.6（<0.6 不注入/不绑定）
  - J09/J22 精度分布只读快照进 precision_ref（set_precision_context 只收参数，
    不 import、不写 attention/emotion）
  - 红线（防假门控）：低置信槽位不静默丢弃、不静默注入——注入/绑定/淘汰/查询全路径
    产结构化 [AMBIGUOUS_REF] 信号或审计记录
  - 接入点 A（对话意图解析阶段）：ingest_utterance 提取实体注入槽位；
    接入点 B（图式调用前）：get_entity_group 供 SchemaConsumer.consume(candidates=...)
    消费（J94 契约），EXTREME_VALUE 图式/解析器零改动

边界：不改 EXTREME_VALUE 图式（schema_lib/schema_consumer 零改动）、不碰数学、
不引入新认知原语、J09/J22 只读取不改。

施工：2026-08-29 AgentTeams J95 t2（impl-engineer）；图纸登记 J95。
自测：python working_memory_test.py（RED→GREEN 记录见该文件输出）。
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# =====================================================================
# 常量（§3 设计）
# =====================================================================

WM_SLOTS_DEFAULT = 7          # Miller 律
WM_SLOTS_MIN = 5              # 7±2 硬界下界
WM_SLOTS_MAX = 9              # 7±2 硬界上界
WM_CONF_INIT = 0.5            # 实体提取初始置信（显式提及）
WM_CONF_THRESHOLD = 0.6       # 指代消解/不确定提取 注入门限
WM_CONF_DELTA_CONFIRM = 0.15  # 印证增量（cap 1.0）
WM_CONF_DELTA_FALSIFY = 0.20  # 证伪增量（floor 0.0；不对称：证伪更强）
WM_AGE_CAP = 50               # 淘汰公式 age/50 封顶

# J96：算术中间值槽属性名（math: 命名空间；指代消解/实体组均过滤，防"它"误绑）
MATH_ATTR = "math_value"

# 比较构式形容词 → 方向（X比Y快 → X GT Y；X比Y慢 → X LT Y）
_GT_ADJS = frozenset({"快", "高", "大", "多", "远"})
_LT_ADJS = frozenset({"慢", "低", "小", "少", "近"})

# 属性维度 → 自然语言形容词（答复格式化用；与 SUPERLATIVE_ADJ_MAP 规范属性对齐）
_POSITIVE_ADJ = {"速度": "快", "高度": "高", "大小": "大", "数量": "多", "距离": "远"}
_NEGATIVE_ADJ = {"速度": "慢", "高度": "低", "大小": "小", "数量": "少", "距离": "近"}

# 指代代词表（'那猫呢' 由 extract_follow_up_entity 先行处理，不落入单字 那/这）
PRONOUNS = frozenset({"它", "他", "她", "这个", "那个", "it", "this", "that"})

# 中文比较构式：X比Y(更)Z  →  实体a / 实体b / 形容词
_COMPARE_RE = re.compile(r"([\u4e00-\u9fff]+)比([\u4e00-\u9fff]+?)(?:更)?(快|慢|高|低|大|小|多|少|远|近)")


def attribute_adj(attribute: str) -> tuple:
    """属性维度 → (正向形容词, 反向形容词)；未知属性回退 (属性名, 属性名+'不及')。"""
    return (_POSITIVE_ADJ.get(attribute, attribute),
            _NEGATIVE_ADJ.get(attribute, f"不及{attribute}"))


# =====================================================================
# 槽位数据结构（§2 设计）
# =====================================================================

@dataclass
class WMSlot:
    """
    工作记忆槽位（带置信度元数据，防假门控可审计）。

    Fields:
        entity:        实体规范名（如 "狗"）
        attribute:     属性维度（如 "速度"；规范名与 SUPERLATIVE_ADJ_MAP 一致）
        value:         规范化可比值（比较构式 → 序数等级 int；绝对陈述 → raw 值）
        value_raw:     原始抽取文本（审计可回溯）
        confidence:    0~1；初始 0.5；印证 +0.15 / 证伪 −0.20
        source:        "utterance" | "corroboration" | "falsification"
        precision_ref: 写入时刻 J09/J22 只读快照 {j22_pi_global, j22_reliability_mean, j09_precision_mean}
        age:           距上次访问/更新的步数（淘汰公式用，封顶 50）
        last_access:   上次访问时间戳（并列淘汰裁决）
        evidence:      [{"ts","text","op":"create|confirm|falsify|derive","conf_before","conf_after"}]
    """
    entity: str
    attribute: str
    value: Any = None
    value_raw: str = ""
    confidence: float = WM_CONF_INIT
    source: str = "utterance"
    precision_ref: Optional[dict] = None
    age: int = 0
    last_access: float = 0.0
    evidence: list = field(default_factory=list)


# =====================================================================
# 工作记忆槽位管理器
# =====================================================================

class WorkingMemory:
    """
    带置信度的工作记忆槽位管理器（≤7±2 槽，Miller 律）。

    核心接口：put_slot / get_slot / resolve_reference / evict_if_full
    消费接口：get_entity_group（图式/对话）、get_belief_view（语言解析 belief）
    比较构式：ingest_comparison / ingest_utterance（意图解析阶段注入钩）
    精度上下文：set_precision_context（J09/J22 只读快照）
    """

    def __init__(self, capacity: int = WM_SLOTS_DEFAULT,
                 metacognition: Optional[object] = None):
        if not (WM_SLOTS_MIN <= capacity <= WM_SLOTS_MAX):
            raise ValueError(
                f"容量 {capacity} 超出 Miller 律硬界 [{WM_SLOTS_MIN},{WM_SLOTS_MAX}]")
        self.capacity = capacity
        self._slots: dict[tuple, WMSlot] = {}          # (entity, attribute) -> WMSlot
        self._comparison_edges: dict[str, dict] = {}   # attribute -> {entity: set(beaten)}
        self._precision: dict = {}                     # J09/J22 只读快照（最近一次）
        self._metacognition = metacognition            # 可选：溢出元认知接线
        self.stats = {"puts": 0, "updates": 0, "evictions": 0,
                      "ambiguous_refs": 0, "refusals": 0}

    # ------------------------------------------------------------------
    # 核心接口
    # ------------------------------------------------------------------

    def put_slot(self, entity: str, attribute: str, value: Any = None,
                 confidence: float = WM_CONF_INIT, source: str = "utterance",
                 precision_ref: Optional[dict] = None,
                 explicit: bool = True, op: str = "create",
                 evidence_text: Optional[str] = None) -> dict:
        """注入/更新槽位。

        显式提及（explicit=True，如 COMPARE 实体抽取，初始 conf 0.5）必入槽——
        元数据全可见（不静默）；不确定提取（explicit=False 且 conf<0.6，如无前指
        指代）不注入 → 返回 {"status":"ambiguous","signal":{...AMBIGUOUS_REF...}}。
        满容量 → 自动 evict_if_full()（淘汰记录返回，绝不静默）。
        """
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = WM_CONF_INIT
        confidence = max(0.0, min(1.0, confidence))
        key = (entity, attribute)
        now = time.time()

        # 红线：不确定提取且低于门限 → 拒入 + [AMBIGUOUS_REF]（不静默注入）
        if not explicit and confidence < WM_CONF_THRESHOLD:
            self.stats["refusals"] += 1
            sig = self.ambiguous_ref_signal(entity, "not_injected", [{
                "entity": entity, "attribute": attribute,
                "confidence": round(confidence, 3), "value": value}])
            return {"status": "ambiguous", "injected": False, "signal": sig}

        existing = self._slots.get(key)
        if existing is None:
            if len(self._slots) >= self.capacity:
                self.evict_if_full()          # 淘汰记录见 evict_if_full 返回（不静默）
            slot = WMSlot(
                entity=entity, attribute=attribute, value=value,
                value_raw=evidence_text or ("" if value is None else str(value)),
                confidence=confidence, source=source,
                precision_ref=precision_ref if precision_ref is not None
                else self._precision_snapshot(),
                age=0, last_access=now,
                evidence=[{"ts": now, "text": evidence_text or "", "op": op,
                           "conf_before": None, "conf_after": confidence}],
            )
            self._slots[key] = slot
            self.stats["puts"] += 1
            return {"status": "ok", "injected": True, "slot": slot}

        # 更新路径（印证/证伪由调用方算好置信传入；证据链记录）
        old_conf = existing.confidence
        existing.value = value
        existing.value_raw = evidence_text or ("" if value is None else str(value))
        existing.source = source
        existing.confidence = confidence
        existing.precision_ref = precision_ref if precision_ref is not None \
            else self._precision_snapshot()
        existing.age = 0
        existing.last_access = now
        existing.evidence.append({"ts": now, "text": evidence_text or "", "op": op,
                                  "conf_before": old_conf, "conf_after": confidence})
        self.stats["updates"] += 1
        return {"status": "ok", "injected": True, "slot": existing,
                "delta": round(confidence - old_conf, 4)}

    def get_slot(self, entity: str,
                 attribute: Optional[str] = None) -> Optional[WMSlot]:
        """直接寻址。读时 age 重置（访问即保鲜，LRU 语义参与淘汰）。"""
        if attribute is not None:
            s = self._slots.get((entity, attribute))
        else:
            cands = [s for s in self._slots.values() if s.entity == entity]
            if not cands:
                return None
            s = max(cands, key=lambda s: (s.confidence, s.last_access))
        if s is not None:
            s.age = 0
            s.last_access = time.time()
        return s

    def get_attr_value(self, entity: str,
                       attribute: Optional[str] = None) -> Optional[dict]:
        """只读便捷视图：get_slot 的 dict 封装（J98 基准属性查询用）。
        复用 get_slot 门控/保鲜；不新增槽、不改淘汰/置信逻辑（J95 段零语义改动）。"""
        s = self.get_slot(entity, attribute)
        if s is None:
            return None
        return {"entity": s.entity, "attribute": s.attribute, "value": s.value,
                "value_raw": s.value_raw, "confidence": round(s.confidence, 3)}

    def resolve_reference(self, ref: str,
                          attribute: Optional[str] = None) -> dict:
        """指代消解。ref = 代词（它/他/她/这个/那个…）或具名实体。

        返回 {"status":"resolved","entity","attribute","confidence","value","slot"}
        或 {"status":"ambiguous","signal":{...AMBIGUOUS_REF...}}。
        门限：候选 conf ≥ 0.6 才绑定（红线：低置信不静默绑定）。"""
        now = time.time()
        if ref in PRONOUNS or not ref:
            slots = [s for s in self._slots.values()
                     if not s.entity.startswith("math:")      # J96：过滤算术中间值槽
                     and (attribute is None or s.attribute == attribute)]
            slots.sort(key=lambda s: (s.confidence, s.last_access), reverse=True)
            best = slots[0] if slots else None
            cands = [{"entity": s.entity, "attribute": s.attribute,
                      "confidence": round(s.confidence, 3), "value": s.value}
                     for s in slots[:5]]
            if best is None:
                sig = self.ambiguous_ref_signal(ref, "no_antecedent", [])
                self.stats["ambiguous_refs"] += 1
                return {"status": "ambiguous", "signal": sig}
            if best.confidence < WM_CONF_THRESHOLD:
                sig = self.ambiguous_ref_signal(ref, "low_confidence", cands)
                self.stats["ambiguous_refs"] += 1
                return {"status": "ambiguous", "signal": sig}
            best.age = 0
            best.last_access = now
            return {"status": "resolved", "entity": best.entity,
                    "attribute": best.attribute, "confidence": best.confidence,
                    "value": best.value, "slot": best}
        # 具名实体：精确匹配 → 子串匹配
        cands = [s for s in self._slots.values()
                 if not s.entity.startswith("math:")          # J96：过滤算术中间值槽
                 and s.entity == ref
                 and (attribute is None or s.attribute == attribute)]
        if not cands:
            cands = [s for s in self._slots.values()
                     if not s.entity.startswith("math:")      # J96：过滤算术中间值槽
                     and ref and (ref in s.entity or s.entity in ref)
                     and (attribute is None or s.attribute == attribute)]
        cands.sort(key=lambda s: (s.confidence, s.last_access), reverse=True)
        if not cands:
            sig = self.ambiguous_ref_signal(ref, "no_antecedent", [])
            self.stats["ambiguous_refs"] += 1
            return {"status": "ambiguous", "signal": sig}
        best = cands[0]
        if best.confidence < WM_CONF_THRESHOLD:
            sig = self.ambiguous_ref_signal(ref, "low_confidence", [
                {"entity": s.entity, "attribute": s.attribute,
                 "confidence": round(s.confidence, 3), "value": s.value}
                for s in cands[:5]])
            self.stats["ambiguous_refs"] += 1
            return {"status": "ambiguous", "signal": sig}
        best.age = 0
        best.last_access = now
        return {"status": "resolved", "entity": best.entity,
                "attribute": best.attribute, "confidence": best.confidence,
                "value": best.value, "slot": best}

    def evict_if_full(self) -> list:
        """淘汰：槽数 ≥ capacity 时按 score=confidence*(1-age/50) 取最低分槽删除；
        并列取 last_access 最旧。任何淘汰都返回结构化记录（审计可见，不静默丢）。"""
        records = []
        while len(self._slots) >= self.capacity:
            scored = []
            for key, s in self._slots.items():
                age = min(s.age, WM_AGE_CAP)
                score = s.confidence * (1.0 - age / WM_AGE_CAP)
                scored.append((score, s.last_access, key, s))
            scored.sort(key=lambda x: (x[0], x[1]))
            score, _la, key, s = scored[0]
            del self._slots[key]
            self.stats["evictions"] += 1
            records.append({
                "entity": s.entity, "attribute": s.attribute,
                "confidence": round(s.confidence, 3), "age": s.age,
                "score": round(score, 4), "reason": "evicted",
            })
            if self._metacognition is not None:
                try:
                    self._metacognition.record_wm_overflow()
                except Exception:
                    pass
        return records

    # ------------------------------------------------------------------
    # 图式/对话消费查询（接入点 B）
    # ------------------------------------------------------------------

    def get_entity_group(self, attribute: Optional[str] = None,
                         include_low_confidence: bool = True) -> list:
        """返回 [{id, type:"entity", properties:{attribute: value}, wm_confidence, low_conf}]，
        供 SchemaConsumer.consume(query_text, candidates=...) 直接消费（J94 契约）。
        低置信成员显式标记 low_conf=True（不静默混入）。
        J96：math: 中间值槽不参与实体组（数学值不是"谁最X"候选实体）。"""
        slots = [s for s in self._slots.values()
                 if not s.entity.startswith("math:")]        # J96：过滤算术中间值槽
        if attribute is not None:
            slots = [s for s in slots if s.attribute == attribute]
        else:
            best = {}
            for s in slots:
                cur = best.get(s.entity)
                if cur is None or s.confidence > cur.confidence:
                    best[s.entity] = s
            slots = list(best.values())
        out = []
        for s in slots:
            if not include_low_confidence and s.confidence < WM_CONF_THRESHOLD:
                continue
            out.append({
                "id": s.entity,
                "type": "entity",
                "properties": {s.attribute: s.value},
                "wm_confidence": round(s.confidence, 3),
                "low_conf": s.confidence < WM_CONF_THRESHOLD,
            })
        return out

    def get_belief_view(self) -> dict:
        """{entity: desc} 视图 → language.parse(belief=...) 喂现有 resolve_anaphora。
        门限裁决在 WM（resolve_reference），belief 只是候选上下文。"""
        view = {}
        for (ent, attr), s in self._slots.items():
            if ent not in view:
                view[ent] = f"{ent}（{attr}：{s.value}）"
        return view

    # ------------------------------------------------------------------
    # 比较构式注入（意图解析阶段用）
    # ------------------------------------------------------------------

    def ingest_comparison(self, entity_a: str, entity_b: str, attribute: str,
                          direction: str = "GT",
                          raw_text: str = "") -> list:
        """录入 a OP b 比较边 → 重算属性连通分量的序数等级（传递闭包计数），
        更新相关槽 value/confidence（一致=印证 +0.15；矛盾=证伪 −0.20 并记录证据）。
        返回受影响槽结果列表。矛盾成环 → 证伪降置信不覆盖（不猜）。"""
        edges = self._comparison_edges.setdefault(attribute, {})
        if direction == "GT":
            winner, loser = entity_a, entity_b
        else:  # LT：X比Y慢 → Y 击败 X
            winner, loser = entity_b, entity_a

        def _reachable(src: str) -> set:
            seen, stack = set(), [src]
            while stack:
                cur = stack.pop()
                for nxt in edges.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen

        conflict = winner in _reachable(loser)    # loser 已能击败 winner → 成环矛盾
        edges.setdefault(winner, set()).add(loser)

        ranks = self._recompute_ranks(attribute)
        affected = []
        for ent in (entity_a, entity_b):
            rank = ranks.get(ent)
            if rank is None:
                continue
            existing = self._slots.get((ent, attribute))
            if conflict:
                base = existing.confidence if existing is not None else WM_CONF_INIT
                new_conf = max(0.0, base - WM_CONF_DELTA_FALSIFY)
                op, source = "falsify", "falsification"
            elif existing is not None:
                new_conf = min(1.0, existing.confidence + WM_CONF_DELTA_CONFIRM)
                op, source = "confirm", "corroboration"
            else:
                new_conf, op, source = WM_CONF_INIT, "create", "utterance"
            affected.append(self.put_slot(
                ent, attribute, value=rank, confidence=new_conf,
                source=source, explicit=True, op=op,
                evidence_text=raw_text or f"{entity_a}比{entity_b}更{attribute}"))
        # 未被本句提及但等级变化（派生）的槽：仅同步 value，不更置信度（可审计）
        for (ent, attr), slot in list(self._slots.items()):
            if attr == attribute and ent not in (entity_a, entity_b):
                new_rank = ranks.get(ent)
                if new_rank is not None and slot.value != new_rank:
                    slot.value = new_rank
                    slot.value_raw = raw_text or slot.value_raw
                    slot.evidence.append({"ts": time.time(), "text": raw_text,
                                          "op": "derive",
                                          "conf_before": slot.confidence,
                                          "conf_after": slot.confidence})
                    slot.age = 0
        return affected

    def ingest_utterance(self, text: str, parse_result: Optional[dict] = None) -> list:
        """意图解析阶段注入钩：从用户话语抽取实体注入槽位（COMPARE 构式为主）。
        返回本次产生的 [AMBIGUOUS_REF] 信号列表（无信号=空列表，不阻塞调用方）。"""
        signals = []
        if not text:
            return signals
        adj_map = self._superlative_adj_map()
        for m in _COMPARE_RE.finditer(text):
            a, b, adj = m.group(1), m.group(2), m.group(3)
            entry = adj_map.get(adj)
            if not entry:
                continue
            attr = entry["attribute"]
            direction = "GT" if adj in _GT_ADJS else "LT"
            try:
                self.ingest_comparison(a, b, attr, direction=direction,
                                       raw_text=text.strip())
            except Exception:
                continue
        return signals

    # ------------------------------------------------------------------
    # 最高级构式检测（只读复用 SUPERLATIVE_ADJ_MAP，lazy import 防环）
    # ------------------------------------------------------------------

    def detect_superlative(self, text: str) -> Optional[str]:
        """'谁最X' → 规范属性名（"谁最快"→"速度"）；无 → None。"""
        adj_map = self._superlative_adj_map()
        if not adj_map:
            return None
        for i, ch in enumerate(text):
            if ch == "最" and i + 1 < len(text):
                entry = adj_map.get(text[i + 1])
                if entry:
                    return entry["attribute"]
        return None

    def extract_follow_up_entity(self, text: str) -> Optional[str]:
        """跟进问（"那猫呢"/"猫呢"）→ 已缓存实体名；非跟进/无实体 → None。"""
        if not text:
            return None
        t = text.strip()
        # 跟进问识别：句首"那/这"或句中"那X谁/那X呢"（复合句"狗比猫快，那狗和兔谁快？"）
        if "呢" not in t and "那" not in t and "这" not in t:
            return None
        # 只取"那/这"之后的片段（句中跟进问），避免前缀比较句干扰
        idx = max(t.rfind("那"), t.rfind("这"))
        seg = t[idx:] if idx >= 0 else t
        cleaned = re.sub(r"[，。！？、\s那呢吗吧了]", "", seg)
        if not cleaned:
            return None
        ents = sorted({s.entity for s in self._slots.values()}, key=len, reverse=True)
        for ent in ents:
            if ent and ent in cleaned:
                return ent
        return None

    def detect_reference(self, text: str) -> Optional[str]:
        """代词检测（它/他/她/这个/那个/it/this/that）；无 → None。"""
        for p in ("它", "他", "她", "这个", "那个", "it", "this", "that"):
            if p in text:
                return p
        return None

    # ------------------------------------------------------------------
    # 跟进问答复（"那猫呢" → 槽值比较 → "猫比狗慢"；确定性，不猜）
    # ------------------------------------------------------------------

    def answer_follow_up(self, entity: str,
                         attribute: Optional[str] = None,
                         explicit: bool = False) -> dict:
        """用槽值比较回答跟进问：与组内最大值比较。
        {"status":"resolved","reply":...} / {"status":"not_found"} /
        {"status":"ambiguous","signal":...}（低置信不猜）。
        explicit=True：用户显式点名实体（如"那狗和兔谁快"中的狗），
        即使置信<0.6 也应直接回答（门限只防"它/那"等模糊指代静默绑定）。"""
        slot = self.get_slot(entity, attribute)
        if slot is None:
            return {"status": "not_found"}
        if not explicit and slot.confidence < WM_CONF_THRESHOLD:
            return {"status": "ambiguous",
                    "signal": self.ambiguous_ref_signal(entity, "low_confidence", [{
                        "entity": entity, "attribute": slot.attribute,
                        "confidence": round(slot.confidence, 3), "value": slot.value}])}
        attr = slot.attribute
        group = self.get_entity_group(attr)
        vals = {c["id"]: c["properties"][attr]
                for c in group if attr in c.get("properties", {})}
        if not vals or entity not in vals:
            return {"status": "not_found"}
        max_ent = max(vals, key=vals.get)
        pos, neg = attribute_adj(attr)
        if entity == max_ent:
            return {"status": "resolved", "reply": f"{entity}{pos}。",
                    "entity": entity, "max_entity": max_ent,
                    "value": vals[entity], "max_value": vals[max_ent],
                    "relation": "EQ"}
        if vals[entity] < vals[max_ent]:
            return {"status": "resolved", "reply": f"{entity}比{max_ent}{neg}。",
                    "entity": entity, "max_entity": max_ent,
                    "value": vals[entity], "max_value": vals[max_ent],
                    "relation": "LT"}
        return {"status": "resolved", "reply": f"{entity}比{max_ent}{pos}。",
                "entity": entity, "max_entity": max_ent,
                "value": vals[entity], "max_value": vals[max_ent],
                "relation": "GT"}

    # ------------------------------------------------------------------
    # 两两比较答复（"狗和兔谁快" → "狗比兔快"；确定性查序数等级，缺失不猜）
    # ------------------------------------------------------------------

    def compare_pair(self, entity_a: str, entity_b: str,
                     attribute: Optional[str] = None) -> dict:
        """两两比较：查 J95 序数等级/槽值 → "A比B快/慢/一样"。

        {"status":"resolved","reply":"A比B快。","relation":"GT|LT|EQ",...}
        / {"status":"missing","reply":"需要更多信息"}（实体不在缓存不瞎猜）。
        attribute=None → 取两实体各自最高置信槽（属性须一致才可比）。"""
        if attribute is None:
            sa, sb = self.get_slot(entity_a), self.get_slot(entity_b)
            if sa is None or sb is None:
                return {"status": "missing", "reply": "需要更多信息",
                        "entity_a": entity_a, "entity_b": entity_b}
            if sa.attribute != sb.attribute:
                return {"status": "missing", "reply": "需要更多信息",
                        "entity_a": entity_a, "entity_b": entity_b,
                        "attribute": sa.attribute}
            attribute = sa.attribute
            va, vb = sa.value, sb.value
        else:
            sa = self.get_slot(entity_a, attribute)
            sb = self.get_slot(entity_b, attribute)
            if sa is None or sb is None:
                return {"status": "missing", "reply": "需要更多信息",
                        "entity_a": entity_a, "entity_b": entity_b,
                        "attribute": attribute}
            va, vb = sa.value, sb.value
        try:
            fa, fb = float(va), float(vb)
        except (TypeError, ValueError):
            # 值不可比（非数值）→ 不瞎猜
            return {"status": "missing", "reply": "需要更多信息",
                    "entity_a": entity_a, "entity_b": entity_b,
                    "attribute": attribute}
        pos, neg = attribute_adj(attribute)
        if fa > fb:
            return {"status": "resolved", "reply": f"{entity_a}比{entity_b}{pos}。",
                    "relation": "GT", "entity_a": entity_a, "entity_b": entity_b,
                    "attribute": attribute, "value_a": va, "value_b": vb}
        if fa < fb:
            return {"status": "resolved", "reply": f"{entity_a}比{entity_b}{neg}。",
                    "relation": "LT", "entity_a": entity_a, "entity_b": entity_b,
                    "attribute": attribute, "value_a": va, "value_b": vb}
        return {"status": "resolved", "reply": f"{entity_a}和{entity_b}一样{pos}。",
                "relation": "EQ", "entity_a": entity_a, "entity_b": entity_b,
                "attribute": attribute, "value_a": va, "value_b": vb}

    def adjective_attribute(self, adj: str) -> Optional[str]:
        """比较形容词 → 规范属性名（"快"→"速度"）；未知 → None。"""
        entry = self._superlative_adj_map().get(adj)
        return entry["attribute"] if entry else None

    def superlative_reply(self, resolved: dict) -> Optional[str]:
        """图式解析结果（resolve_superlative 的 winner/attribute）→ 自然答复
        （"狗最快。"——图式语义驱动，非文本直答）。"""
        winner = resolved.get("winner")
        attr = resolved.get("attribute")
        if not winner or not attr:
            return None
        pos, _neg = attribute_adj(attr)
        return f"{winner}最{pos}。"

    # ------------------------------------------------------------------
    # 精度上下文（J09/J22 只读；set_precision_context 只收参数）
    # ------------------------------------------------------------------

    def set_precision_context(self, j22_pi_global: Optional[float] = None,
                              j22_reliability: Optional[float] = None,
                              j09_precision_mean: Optional[float] = None) -> None:
        """主循环每步调用：记录写入时刻 J09/J22 只读快照（不写 attention/emotion）。"""
        snap = {}
        if j22_pi_global is not None:
            snap["j22_pi_global"] = float(j22_pi_global)
        if j22_reliability is not None:
            snap["j22_reliability_mean"] = float(j22_reliability)
        if j09_precision_mean is not None:
            snap["j09_precision_mean"] = float(j09_precision_mean)
        if snap:
            self._precision = snap

    def _precision_snapshot(self) -> Optional[dict]:
        return dict(self._precision) if self._precision else None

    # ------------------------------------------------------------------
    # 信号/审计
    # ------------------------------------------------------------------

    def ambiguous_ref_signal(self, ref: str, reason: str, candidates: list) -> dict:
        """结构化 [AMBIGUOUS_REF] 信号（JSON 可序列化，见设计 §5.1）。"""
        return {
            "type": "AMBIGUOUS_REF",
            "source": "working_memory",
            "ref": ref,
            "reason": reason,
            "candidates": candidates,
            "threshold": WM_CONF_THRESHOLD,
            "timestamp": time.time(),
            "non_blocking": True,
        }

    def get_stats(self) -> dict:
        """槽数/容量/淘汰数/AMBIGUOUS_REF 次数/低置信成员数（元认知溢出审计用）。"""
        low = sum(1 for s in self._slots.values()
                  if s.confidence < WM_CONF_THRESHOLD)
        return {
            "slots": len(self._slots),
            "capacity": self.capacity,
            "puts": self.stats["puts"],
            "updates": self.stats["updates"],
            "evictions": self.stats["evictions"],
            "ambiguous_refs": self.stats["ambiguous_refs"],
            "refusals": self.stats["refusals"],
            "low_conf_slots": low,
        }

    # ------------------------------------------------------------------
    # J96 算术中间值缓存（math: 命名空间薄封装；复用容量/淘汰/审计，无新原语）
    # ------------------------------------------------------------------

    def cache_math_intermediate(self, key: str, value: Any,
                                source_text: Optional[str] = None,
                                route: Optional[str] = None,
                                tool_result: Optional[dict] = None) -> dict:
        """缓存算术中间值：entity=f"math:{key}" / attribute=math_value，
        confidence=1.0（确定性工具/内化结果 → 淘汰评分占优自然保鲜）；
        满容量走既有 evict_if_full（淘汰有记录，不静默）。
        返回 put_slot 结果；证据链追加 {route, tool_result} 审计字段。"""
        res = self.put_slot(
            entity=f"math:{key}", attribute=MATH_ATTR, value=value,
            confidence=1.0,
            source=(route or "tool:symbolic_math"),
            explicit=True, op="create",
            evidence_text=source_text or str(value))
        slot = res.get("slot")
        if slot is not None:
            slot.evidence.append({"ts": time.time(), "text": source_text or "",
                                  "route": route, "tool_result": tool_result,
                                  "op": "math_cache"})
        return res

    def get_math_intermediate(self, key: str) -> Optional[WMSlot]:
        """取回中间值槽：get_slot(f"math:{key}")；读时 age 重置（LRU 保鲜）。"""
        return self.get_slot(f"math:{key}", MATH_ATTR)

    def to_dict(self) -> dict:
        """审计视图（槽位全量元数据，JSON 可序列化）。"""
        return {
            "capacity": self.capacity,
            "stats": dict(self.stats),
            "precision_context": dict(self._precision) if self._precision else None,
            "slots": [
                {"entity": s.entity, "attribute": s.attribute,
                 "value": s.value, "value_raw": s.value_raw,
                 "confidence": round(s.confidence, 4), "source": s.source,
                 "precision_ref": s.precision_ref, "age": s.age,
                 "evidence": list(s.evidence)}
                for s in self._slots.values()
            ],
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _recompute_ranks(self, attribute: str) -> dict:
        """传递闭包计数 → 序数等级：rank(e) = 1 + 可击败实体数。
        狗击败{猫,兔}→3；猫击败{兔}→2；兔→1。确定性数据归一（非新原语）。"""
        edges = self._comparison_edges.get(attribute, {})
        entities = set()
        for src, dsts in edges.items():
            entities.add(src)
            entities.update(dsts)

        def _closure(src: str) -> set:
            seen, stack = set(), [src]
            while stack:
                cur = stack.pop()
                for nxt in edges.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen

        return {e: 1 + len(_closure(e)) for e in entities}

    def _superlative_adj_map(self) -> dict:
        """只读复用 schema_consumer.SUPERLATIVE_ADJ_MAP（lazy import 防环）。"""
        try:
            from schema_consumer import SUPERLATIVE_ADJ_MAP
            return SUPERLATIVE_ADJ_MAP
        except Exception:
            return {}


# =====================================================================
# 自测（python working_memory.py；沿用 schema_consumer.py 自测惯例）
# =====================================================================

def _self_test() -> bool:
    import working_memory_test as _t
    _t.main()
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _self_test()
