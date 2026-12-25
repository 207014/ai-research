# -*- coding: utf-8 -*-
"""observational_learner.py — 观察学习器（J56）

Step 14 实时学习通道：
  - 输入：多感官对齐事件（J51）
  - 输出：学习产物（图式/策略 J56）→ schema_lib / memory / planner
  - 从环境行为/视频/重放提取普适因果图式和策略
  - source 字段区分 observation/video/replay 来源

接线：
  IN:  J51（MultiSensoryEvent）
  OUT: J56（LearningProduct → schema_lib / memory / planner）
"""
import time, math, uuid, numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict
from enum import Enum

MIN_PATTERN_FREQUENCY = 3
CONFIDENCE_BASE = 0.3
CONFIDENCE_PER_OBSERVATION = 0.15
MAX_CONFIDENCE = 0.99
PATTERN_DECAY_S = 3600.0
SOURCE_OBSERVATION = "observation"
SOURCE_VIDEO = "video"
SOURCE_REPLAY = "replay"
VALID_SOURCES = {SOURCE_OBSERVATION, SOURCE_VIDEO, SOURCE_REPLAY}
MAX_PATTERNS = 500
STRATEGY_MIN_STEPS = 2

class LearningProductType(Enum):
    SCHEMA = "schema"
    STRATEGY = "strategy"

class SourceType(Enum):
    OBSERVATION = SOURCE_OBSERVATION
    VIDEO = SOURCE_VIDEO
    REPLAY = SOURCE_REPLAY

@dataclass
class LearningProduct:
    """J56 学习产物，可序列化为 schema_lib.Schema 兼容格式"""
    product_id: str
    product_type: str
    source: str
    label: str
    description: str = ""
    slots: dict = field(default_factory=dict)
    relations: list = field(default_factory=list)
    invariants: list = field(default_factory=list)
    dynamics: list = field(default_factory=list)
    confidence: float = CONFIDENCE_BASE
    frequency: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    evidence_sources: list = field(default_factory=list)
    domain: str = "learned"
    labels: dict = field(default_factory=lambda: {"zh": "", "en": ""})
    c_schema: float = 0.0
    status: str = "active"
    learner_version: str = "step14_observational"

    def to_dict(self) -> dict:
        return {
            "product_id": self.product_id, "product_type": self.product_type,
            "source": self.source, "label": self.label,
            "description": self.description, "slots": dict(self.slots),
            "relations": list(self.relations), "invariants": list(self.invariants),
            "dynamics": list(self.dynamics), "confidence": self.confidence,
            "frequency": self.frequency, "first_seen": self.first_seen,
            "last_seen": self.last_seen, "evidence_sources": list(self.evidence_sources),
            "domain": self.domain, "labels": dict(self.labels),
            "c_schema": self.c_schema, "status": self.status,
            "learner_version": self.learner_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LearningProduct":
        return cls(
            product_id=d.get("product_id", ""),
            product_type=d.get("product_type", "schema"),
            source=d.get("source", SOURCE_OBSERVATION),
            label=d.get("label", ""),
            description=d.get("description", ""),
            slots=d.get("slots", {}), relations=d.get("relations", []),
            invariants=d.get("invariants", []), dynamics=d.get("dynamics", []),
            confidence=d.get("confidence", CONFIDENCE_BASE),
            frequency=d.get("frequency", 0), first_seen=d.get("first_seen", 0.0),
            last_seen=d.get("last_seen", 0.0),
            evidence_sources=d.get("evidence_sources", []),
            domain=d.get("domain", "learned"),
            labels=d.get("labels", {"zh": "", "en": ""}),
            c_schema=d.get("c_schema", 0.0), status=d.get("status", "active"),
            learner_version=d.get("learner_version", "step14_observational"),
        )

@dataclass
class ObservedPattern:
    """内部模式：stimulus→action→outcome"""
    pattern_id: str
    stimulus_desc: str
    action_desc: str
    outcome_desc: str
    source: str
    frequency: int = 1
    consistency: float = 1.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    confidence: float = CONFIDENCE_BASE
    exemplars: list = field(default_factory=list)

class ObservationalLearner:
    """观察学习器（J56 接线点）"""

    def __init__(self, min_frequency: int = MIN_PATTERN_FREQUENCY,
                 max_patterns: int = MAX_PATTERNS, decay_s: float = PATTERN_DECAY_S):
        self.min_frequency = min_frequency
        self.max_patterns = max_patterns
        self.decay_s = decay_s
        self.patterns: dict[str, ObservedPattern] = {}
        self.products: dict[str, LearningProduct] = {}
        self.total_events_processed = 0
        self.total_patterns_found = 0
        self.total_schemas_generated = 0
        self.total_strategies_generated = 0
        self._last_decay_check = time.time()

    def _extract_triple(self, event) -> Optional[tuple]:
        """从多感官事件提取 (stimulus, action, outcome) 三元组"""
        sound = getattr(event, "sound_event", None) if not isinstance(event, dict) else event.get("sound_event")
        visual = getattr(event, "visual_change", None) if not isinstance(event, dict) else event.get("visual_change")
        action = getattr(event, "action_record", None) if not isinstance(event, dict) else event.get("action_record")

        def _get(d, key, default=""):
            if isinstance(d, dict): return d.get(key, default)
            return getattr(d, key, default)

        if action is None:
            parts = []
            s_cls = _get(sound, "classification", "")
            if s_cls: parts.append(f"sound:{s_cls}")
            v_mag = _get(visual, "change_magnitude", 0)
            if v_mag and v_mag > 0.1: parts.append(f"visual_change:{v_mag:.2f}")
            if not parts: return None
            stim = "+".join(parts)
            return (stim, "none", stim)

        parts = []
        s_cls = _get(sound, "classification", "")
        if s_cls: parts.append(f"sound:{s_cls}")
        v_mag = _get(visual, "change_magnitude", 0)
        if v_mag and v_mag > 0.1: parts.append(f"visual_change:{v_mag:.2f}")
        stimulus = "+".join(parts) if parts else "none"

        a_type = _get(action, "action_type", "")
        a_target = _get(action, "target_desc", "")
        action_desc = f"{a_type}:{a_target}" if a_target else a_type

        outcome_parts = []
        s_cls2 = _get(sound, "classification", "")
        if s_cls2: outcome_parts.append(f"sound:{s_cls2}")
        v_mag2 = _get(visual, "change_magnitude", 0)
        if v_mag2: outcome_parts.append(f"visual:{v_mag2:.2f}")
        outcome = "+".join(outcome_parts) if outcome_parts else "none"

        return (stimulus, action_desc, outcome)

    def _pattern_key(self, triple: tuple) -> str:
        return f"{triple[0]} | {triple[1]} | {triple[2]}"

    def observe(self, event, source: str = SOURCE_OBSERVATION) -> Optional[list[LearningProduct]]:
        """观察一个多感官事件并更新学习状态"""
        if source not in VALID_SOURCES: source = SOURCE_OBSERVATION
        self.total_events_processed += 1
        now = time.time()
        if now - self._last_decay_check > 60.0:
            self._apply_decay(now)
            self._last_decay_check = now

        triple = self._extract_triple(event)
        if triple is None: return []

        key = self._pattern_key(triple)
        new_products = []

        if key in self.patterns:
            pattern = self.patterns[key]
            pattern.frequency += 1
            pattern.last_seen = now
            pattern.confidence = min(pattern.confidence + CONFIDENCE_PER_OBSERVATION, MAX_CONFIDENCE)
            if len(pattern.exemplars) < 10: pattern.exemplars.append(now)
        else:
            if len(self.patterns) >= self.max_patterns:
                oldest_key = min(self.patterns.keys(), key=lambda k: self.patterns[k].last_seen)
                del self.patterns[oldest_key]
            pattern = ObservedPattern(
                pattern_id=f"pat_{uuid.uuid4().hex[:8]}",
                stimulus_desc=triple[0], action_desc=triple[1], outcome_desc=triple[2],
                source=source, frequency=1, consistency=1.0,
                first_seen=now, last_seen=now,
                confidence=CONFIDENCE_BASE, exemplars=[now],
            )
            self.patterns[key] = pattern
            self.total_patterns_found += 1

        if pattern.frequency >= self.min_frequency and key not in self.products:
            product = self._pattern_to_schema(pattern, source)
            self.products[key] = product
            new_products.append(product)
            self.total_schemas_generated += 1

        if pattern.frequency >= STRATEGY_MIN_STEPS:
            strategy = self._extract_strategy(triple, source)
            if strategy is not None:
                skey = f"strategy_{strategy.label}"
                if skey not in self.products:
                    self.products[skey] = strategy
                    new_products.append(strategy)
                    self.total_strategies_generated += 1

        return new_products

    def _pattern_to_schema(self, pattern: ObservedPattern, source: str) -> LearningProduct:
        slots = self._parse_slots(pattern)
        relations = [("causes", "stimulus", "action"), ("produces", "action", "outcome")]
        invariants = [
            f"stimulus={pattern.stimulus_desc}", f"action={pattern.action_desc}",
            f"outcome={pattern.outcome_desc}", f"consistency>={pattern.consistency:.2f}",
        ]
        label = f"{pattern.stimulus_desc}->{pattern.action_desc}->{pattern.outcome_desc}"
        if len(label) > 60: label = label[:57] + "..."
        return LearningProduct(
            product_id=f"schema_{uuid.uuid4().hex[:12]}", product_type="schema",
            source=source, label=label,
            description=f"观察学习: {pattern.stimulus_desc} -> {pattern.action_desc} -> {pattern.outcome_desc}",
            slots=slots, relations=relations, invariants=invariants,
            dynamics=[f"if({pattern.stimulus_desc}) then {pattern.action_desc} -> {pattern.outcome_desc}"],
            confidence=pattern.confidence, frequency=pattern.frequency,
            first_seen=pattern.first_seen, last_seen=pattern.last_seen,
            evidence_sources=[pattern.source],
            labels={"zh": label, "en": label}, c_schema=pattern.confidence,
            learner_version="step14_observational",
        )

    def _parse_slots(self, pattern: ObservedPattern) -> dict:
        slots = {}
        if "sound:" in pattern.stimulus_desc:
            slots["sound_context"] = {"type": "string", "description": "环境声音上下文"}
        if "visual_change:" in pattern.stimulus_desc or "visual:" in pattern.stimulus_desc:
            slots["visual_context"] = {"type": "string", "description": "视觉变化上下文"}
        slots["action"] = {"type": "string", "description": pattern.action_desc}
        slots["outcome"] = {"type": "string", "description": pattern.outcome_desc}
        return slots

    def _extract_strategy(self, triple: tuple, source: str) -> Optional[LearningProduct]:
        stimulus, action_desc, outcome = triple
        if action_desc == "none": return None
        label = f"策略:{action_desc}->{outcome}"
        if len(label) > 60: label = label[:57] + "..."
        return LearningProduct(
            product_id=f"strategy_{uuid.uuid4().hex[:12]}", product_type="strategy",
            source=source, label=label,
            description=f"观察策略: {action_desc} 在 [{stimulus}] 中导致 {outcome}",
            slots={"trigger": {"type": "string", "description": stimulus},
                   "action": {"type": "string", "description": action_desc},
                   "expected_outcome": {"type": "string", "description": outcome}},
            relations=[("enables", "trigger", "action"), ("achieves", "action", "expected_outcome")],
            dynamics=[f"{stimulus} -> {action_desc} -> {outcome}"],
            confidence=0.5, frequency=1, first_seen=time.time(), last_seen=time.time(),
            evidence_sources=[source],
            labels={"zh": label, "en": label}, learner_version="step14_observational",
        )

    def _apply_decay(self, now: float):
        to_delete = []
        for key, pat in self.patterns.items():
            elapsed = now - pat.last_seen
            if elapsed > self.decay_s * 2: to_delete.append(key)
            elif elapsed > self.decay_s: pat.confidence *= math.exp(-elapsed / self.decay_s)
        for key in to_delete: del self.patterns[key]

    def get_patterns(self) -> dict:
        info = {}
        for key, pat in self.patterns.items():
            info[key] = {"stimulus": pat.stimulus_desc, "action": pat.action_desc,
                         "outcome": pat.outcome_desc, "frequency": pat.frequency,
                         "confidence": round(pat.confidence, 3), "source": pat.source}
        return info

    def get_products(self) -> list[LearningProduct]:
        return list(self.products.values())

    def get_stats(self) -> dict:
        return {"total_events_processed": self.total_events_processed,
                "total_patterns_found": self.total_patterns_found,
                "total_schemas_generated": self.total_schemas_generated,
                "total_strategies_generated": self.total_strategies_generated,
                "active_patterns": len(self.patterns), "active_products": len(self.products)}

def _make_test_event(sound_cls: str, action_type: str, visual_mag: float = 0.0) -> dict:
    return {"event_id": "test_ev", "timestamp": time.time(),
            "alignment_status": "aligned", "missing_modalities": [],
            "sound_event": {"classification": sound_cls},
            "visual_change": {"change_magnitude": visual_mag},
            "action_record": {"action_type": action_type, "target_desc": "测试目标", "effect_delay_ms": 0.0}}

def _test():
    print("\n[TEST] observational_learner.py — 观察学习器（J56）")
    learner = ObservationalLearner(min_frequency=3)

    # T1: 数据结构
    print("  T1: 数据结构")
    lp = LearningProduct(product_id="test_001", product_type="schema",
                         source="observation", label="测试图式")
    assert lp.product_id == "test_001"
    d = lp.to_dict()
    assert d["product_id"] == "test_001"
    lp2 = LearningProduct.from_dict(d)
    assert lp2.product_id == "test_001"
    print("  [PASS] LearningProduct 序列化正确")

    # T2: 三元组提取
    print("  T2: 三元组提取（有操作）")
    ev = _make_test_event(sound_cls="alarm", action_type="click", visual_mag=0.5)
    triple = learner._extract_triple(ev)
    assert triple is not None
    assert "sound:alarm" in triple[0]
    print(f"  [PASS] 三元组: {triple}")

    # T3: 无操作事件
    print("  T3: 无操作事件")
    ev_noact = dict(ev)
    ev_noact["action_record"] = None
    triple3 = learner._extract_triple(ev_noact)
    assert triple3 is not None
    assert triple3[1] == "none"
    print(f"  [PASS] 无操作三元组: {triple3}")

    # T4: 重复模式检测
    print("  T4: 重复模式检测")
    learner4 = ObservationalLearner(min_frequency=3)
    products = []
    for i in range(5):
        new = learner4.observe(_make_test_event("alarm", "click", 0.5))
        if new: products.extend(new)
    patterns = learner4.get_patterns()
    assert len(patterns) >= 1
    pk = list(patterns.keys())[0]
    assert patterns[pk]["frequency"] >= 3
    print(f"  [PASS] 模式次数: {patterns[pk]['frequency']}")

    # T5: 图式生成
    print("  T5: 图式生成")
    schemas = [p for p in products if p.product_type == "schema"]
    assert len(schemas) >= 1, "应生成至少一个图式"
    schema = schemas[0]
    assert schema.confidence > CONFIDENCE_BASE
    assert len(schema.slots) > 0
    print(f"  [PASS] 图式: {schema.label[:50]}, 置信度: {schema.confidence:.3f}")

    # T6: 策略生成
    print("  T6: 策略生成")
    learner6 = ObservationalLearner(min_frequency=1)
    strategies = []
    for i in range(3):
        new = learner6.observe(_make_test_event("bird", "scroll", 0.3))
        if new:
            for p in new:
                if p.product_type == "strategy": strategies.append(p)
    assert len(strategies) >= 1
    assert strategies[0].product_type == "strategy"
    print(f"  [PASS] 策略: {strategies[0].label}")

    # T7: source 字段
    print("  T7: source 字段")
    learner7 = ObservationalLearner(min_frequency=1)
    new = learner7.observe(_make_test_event("music", "click"), source="video")
    pats7 = learner7.get_patterns()
    for v in pats7.values(): assert v["source"] == "video"
    print("  [PASS] source 字段正确标记")

    # T8: 衰减机制
    print("  T8: 衰减机制")
    learner8 = ObservationalLearner(min_frequency=1, decay_s=0.001)
    learner8.observe(_make_test_event("door", "click"))
    learner8._apply_decay(time.time() + 10.0)
    assert len(learner8.get_patterns()) == 0
    print("  [PASS] 衰减机制正确")

    # T9: 统计接口
    print("  T9: 统计接口")
    stats = learner.get_stats()
    assert "total_events_processed" in stats
    print(f"  [PASS] 统计正常")

    # T10: 产物列表
    print("  T10: 产物列表")
    all_products = learner.get_products()
    assert isinstance(all_products, list)
    print(f"  [PASS] 产物数: {len(all_products)}")

    print("\n  [PASS] observational_learner 自测通过 (10 checks)")

if __name__ == "__main__":
    _test()