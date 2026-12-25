# -*- coding: utf-8 -*-
"""
schema_lib.py — V8 图式库与类比器（M12：举一反三的引擎）

施工手册引用：
  第 11 章：图式库与类比器（M12）
  11.1：图式结构（slots, relations, invariants, dynamics, domain, evidence）
  11.2：结构对齐（贪心+局部搜索求解，残差最小化映射）
  11.3：图式抽象（MDL 准则：argmin_A [L(A) + Σ L(instance_i|A)]）
  11.4：类比推理（跨域迁移，世界模型反事实验证）
  25.5 Step 5：接线 J13（新图式输入）/ J30（检索/类比结果）
  附录 B: class SchemaLib

接线：
  IN:  J13（新图式来自未见事物协议）、情景簇（来自 memory 巩固）
  OUT: J30（图式实例 / 对齐得分 / 类比结果 → L5 认知核心）

Step 14b 修改：
  - from_dict() 反序列化恢复
  - Schema 增加 c_schema / status / learner_version 字段（证伪状态机）
"""

import math
import time
import copy
import logging
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum

log_warn = logging.getLogger("schema_lib").warning


# =====================================================================
# 全局常量
# =====================================================================

STRONG_MATCH_THRESHOLD = 0.7    # 强匹配阈值
WEAK_MATCH_THRESHOLD = 0.4      # 弱类比阈值
STRUCTURAL_LAMBDA = 0.3         # 未匹配惩罚系数 λ
STRUCTURAL_SIGMA = 1.0          # 残差→得分 σ
MDL_ABSTRACTION_MIN_INSTANCES = 3  # MDL 抽象所需最少实例数
DOMAIN_UNIVERSAL = "universal"  # 通用域标签

# 预定义域枚举
DOMAIN_GAME_VOXEL = "game:方块世界"
DOMAIN_GAME_OTHER = "game:其他游戏"
DOMAIN_DESKTOP = "desktop"
DOMAIN_PHYSICAL = "physical"
DOMAIN_UNVERIFIED = "unverified"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class Schema:
    """
    图式结构（11.1）

    Fields:
        schema_id: 图式唯一标识
        slots: {槽位名 → 取值域描述}
        relations: 槽位间关系列表 [(rel_type, arg1, arg2), ...]
        invariants: 跨实例保持的结构不变量列表
        dynamics: 演变规律描述（可引用 L0 符号公式）
        domain: 适用域标签（知识卫生字段）
        evidence: {支撑实例数, 首次/最近出现时间, 来源域列表}
        labels: 多语言标签 {zh: "...", en: "..."}
        c_schema: 图式自身置信度（证伪状态机，Step 14b 新增）
        status: active|degrading|quarantined|archived（Step 14b 新增）
        learner_version: 产生此图式的学习器版本（Step 14b 新增）
    """
    schema_id: str
    slots: dict = field(default_factory=dict)
    relations: list = field(default_factory=list)
    invariants: list = field(default_factory=list)
    dynamics: list = field(default_factory=list)
    domain: str = DOMAIN_UNVERIFIED
    evidence: dict = field(default_factory=lambda: {
        "instance_count": 0,
        "first_seen": 0.0,
        "last_seen": 0.0,
        "source_domains": []
    })
    labels: dict = field(default_factory=dict)
    timestamp: float = 0.0
    # Step 14b 新增
    c_schema: float = 0.5
    status: str = "active"
    learner_version: str = ""
    # J96 新增（数学工具化：显式路由门控；默认 None 兼容既有图式与旧持久化数据）
    routing_rule: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "schema_id": self.schema_id,
            "slots": dict(self.slots),
            "relations": list(self.relations),
            "invariants": list(self.invariants),
            "dynamics": list(self.dynamics),
            "domain": self.domain,
            "evidence": dict(self.evidence),
            "labels": dict(self.labels),
            "timestamp": self.timestamp,
            "c_schema": self.c_schema,
            "status": self.status,
            "learner_version": self.learner_version,
            "routing_rule": self.routing_rule,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        """从 dict 反序列化恢复（Step 14b 新增）"""
        return cls(
            schema_id=d.get("schema_id", ""),
            slots=dict(d.get("slots", {})),
            relations=list(d.get("relations", [])),
            invariants=list(d.get("invariants", [])),
            dynamics=list(d.get("dynamics", [])),
            domain=d.get("domain", DOMAIN_UNVERIFIED),
            evidence=dict(d.get("evidence", {})),
            labels=dict(d.get("labels", {})),
            timestamp=d.get("timestamp", 0.0),
            c_schema=d.get("c_schema", 0.5),
            status=d.get("status", "active"),
            learner_version=d.get("learner_version", ""),
            routing_rule=d.get("routing_rule"),
        )

    def encoding_length(self) -> float:
        """
        图式编码长度 L(A)，用于 MDL 计算（11.3）

        简化计算：基于结构复杂度。每部分成本按领域通用知识压缩。
        """
        length = 0.0
        length += len(self.slots) * 1.0
        length += len(self.relations) * 1.5
        length += len(self.invariants) * 1.5
        length += len(self.dynamics) * 2.0
        length += 2.0
        return length


@dataclass
class SchemaInstance:
    """
    图式实例（槽位绑定具体实体后的具身化）

    Fields:
        schema_id: 源图式 ID
        slot_bindings: {槽位名 → 具体实体引用}
        match_score: 匹配得分
        confidence: 置信度
        domain: 域标签（继承自图式）
    """
    schema_id: str
    slot_bindings: dict = field(default_factory=dict)
    match_score: float = 0.0
    confidence: float = 1.0
    domain: str = DOMAIN_UNVERIFIED

    def to_dict(self) -> dict:
        return {
            "schema_id": self.schema_id,
            "slot_bindings": dict(self.slot_bindings),
            "match_score": self.match_score,
            "confidence": self.confidence,
            "domain": self.domain,
        }


@dataclass
class Situation:
    """
    情境结构描述（用于结构对齐）

    Fields:
        entities: 实体列表 [{id, type, properties}, ...]
        relations: 关系列表 [(rel_type, entity_id_1, entity_id_2), ...]
        context: 上下文签名 dict
    """
    entities: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    context: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "entities": list(self.entities),
            "relations": list(self.relations),
            "context": dict(self.context),
        }


# =====================================================================
# 结构对齐（11.2 类比匹配算法）
# =====================================================================

def _find_mapping_candidates(situation: Situation, schema: Schema) -> list[dict]:
    """
    生成候选槽位映射（贪心+关系一致性剪枝）
    """
    if not schema.slots or not situation.entities:
        return []

    candidates = [{}]

    for slot_name, slot_desc in schema.slots.items():
        slot_type = None
        if isinstance(slot_desc, str):
            slot_type = slot_desc
        elif isinstance(slot_desc, dict):
            slot_type = slot_desc.get("type")

        matching_entities = []
        for entity in situation.entities:
            entity_type = entity.get("type", "")
            if slot_type is None or slot_type == entity_type:
                matching_entities.append(entity.get("id"))

        if not matching_entities:
            matching_entities.append(None)

        new_candidates = []
        for mapping in candidates:
            for ent_id in matching_entities:
                new_map = dict(mapping)
                new_map[slot_name] = ent_id
                if _check_relation_consistency(situation, schema, new_map):
                    new_candidates.append(new_map)
                if len(new_candidates) > 50:
                    break
            if len(new_candidates) > 50:
                break

        candidates = new_candidates
        if not candidates:
            break

    return candidates


def _check_relation_consistency(situation: Situation, schema: Schema,
                                mapping: dict) -> bool:
    """
    检查映射的关系一致性。
    """
    for rel in schema.relations:
        if len(rel) >= 3:
            rel_type = rel[0]
            arg1 = rel[1]
            arg2 = rel[2]
        elif len(rel) == 2:
            rel_type = rel[0]
            arg1 = rel[1]
            arg2 = None
        else:
            continue

        ent1 = mapping.get(arg1)
        ent2 = mapping.get(arg2) if arg2 else None

        if ent1 is None and ent2 is None:
            continue

        found = False
        for s_rel in situation.relations:
            if len(s_rel) < 2:
                continue
            s_rel_type = s_rel[0]
            s_ent1 = s_rel[1]
            s_ent2 = s_rel[2] if len(s_rel) >= 3 else None

            if rel_type == s_rel_type:
                if ent1 is not None and ent1 == s_ent1:
                    if ent2 is None or (s_ent2 is not None and ent2 == s_ent2):
                        found = True
                        break

        if ent1 is not None and not found:
            return False

    return True


def _count_unmatched_relations(situation: Situation, schema: Schema,
                                mapping: dict) -> int:
    count = 0
    for rel in schema.relations:
        if len(rel) >= 3:
            rel_type, arg1, arg2 = rel[0], rel[1], rel[2]
        elif len(rel) == 2:
            rel_type, arg1 = rel[0], rel[1]
            arg2 = None
        else:
            continue

        ent1 = mapping.get(arg1)
        ent2 = mapping.get(arg2) if arg2 else None

        if ent1 is None or (arg2 is not None and ent2 is None):
            count += 1
            continue

        found = False
        for s_rel in situation.relations:
            if len(s_rel) < 2:
                continue
            if s_rel[0] == rel_type and s_rel[1] == ent1:
                if arg2 is None or (len(s_rel) >= 3 and s_rel[2] == ent2):
                    found = True
                    break
        if not found:
            count += 1

    return count


def compute_alignment(situation: Situation, schema: Schema) -> tuple[Optional[dict], float]:
    """
    结构对齐计算（11.2）
    """
    candidates = _find_mapping_candidates(situation, schema)
    if not candidates:
        return None, 0.0

    best_residual = float("inf")
    best_mapping = None

    for mapping in candidates:
        residual = 0.0
        missing_relations = _count_unmatched_relations(situation, schema, mapping)
        residual += missing_relations
        unmapped_slots = sum(1 for v in mapping.values() if v is None)
        residual += STRUCTURAL_LAMBDA * unmapped_slots
        if residual < best_residual:
            best_residual = residual
            best_mapping = mapping

    alignment = math.exp(-best_residual / STRUCTURAL_SIGMA)
    return best_mapping, alignment


# =====================================================================
# MDL 图式抽象（11.3 准则）
# =====================================================================

def _instance_encoding_length(instance: Situation, schema: Schema,
                              mapping: dict) -> float:
    if mapping is None:
        return float(len(instance.entities) * 3.0 + len(instance.relations) * 2.0)

    mapped_entities = set(v for v in mapping.values() if v is not None)
    unmapped_entities = sum(
        1 for e in instance.entities
        if e.get("id") not in mapped_entities
    )
    return float(unmapped_entities * 2.0 + len(mapping) * 0.3)


def mdl_abstract(instances: list[Situation], domain: str = DOMAIN_UNVERIFIED
                 ) -> Optional[Schema]:
    """
    MDL 图式抽象（11.3）
    """
    if len(instances) < MDL_ABSTRACTION_MIN_INSTANCES:
        return None

    common_types = set()
    type_counts = {}
    for inst in instances:
        seen_types = set()
        for e in inst.entities:
            etype = e.get("type", "unknown")
            seen_types.add(etype)
        for t in seen_types:
            type_counts[t] = type_counts.get(t, 0) + 1

    # ---- 公共类型统计 + 空模型判据（T33 P1 修复） ----
    # 空模型：若所有实例间无任何"共享实体类型"，则不存在可学的公共结构，
    # 不得产出退化 schema（旧实现会把 common_types 兜底为 {"entity"} 并任由 MDL 数学通过）。
    has_common_type = False
    for t, count in type_counts.items():
        if count >= max(2, len(instances) * 0.7):
            common_types.add(t)
            has_common_type = True

    if not has_common_type:
        return None

    common_relations = []
    if len(instances) >= 2:
        for rel in instances[0].relations:
            rel_type = rel[0]
            arg_types = []
            for inst in instances:
                for r in inst.relations:
                    if r[0] == rel_type:
                        e1_type = next(
                            (e.get("type") for e in inst.entities if e.get("id") == r[1]),
                            None
                        )
                        e2_type = next(
                            (e.get("type") for e in inst.entities if e.get("id") == r[2]),
                            None
                        ) if len(r) >= 3 else None
                        arg_types.append((e1_type, e2_type))
                        break
            if arg_types and all(at == arg_types[0] for at in arg_types):
                # T33 P0 修复：关系参数槽位化 —— 绑定端点实体的"类型/槽位名"，
                #   而非具体实体 ID（旧实现 append 原始三元组 ('ON','cup1','table1')，
                #   使抽象图式永远无法对齐任何新实例，抽象→类比链路断裂）。
                #   例：抽象关系 = ('ON','thing','place')，可被 compute_alignment 匹配任意新实例。
                e1_slot, e2_slot = arg_types[0]
                if e1_slot is None or e2_slot is None:
                    continue
                common_relations.append((rel_type, e1_slot, e2_slot))

    schema = Schema(
        schema_id=f"schema_mdl_{int(time.time())}",
        slots={t: {"type": t} for t in common_types},
        relations=common_relations,
        invariants=[],
        dynamics=[],
        domain=domain,
        evidence={
            "instance_count": len(instances),
            "first_seen": time.time(),
            "last_seen": time.time(),
            "source_domains": [domain] if domain != DOMAIN_UNIVERSAL else [],
        },
        timestamp=time.time(),
        c_schema=0.5,
        status="active",
    )

    remember_cost = sum(
        _instance_encoding_length(inst, schema, None)
        for inst in instances
    )
    schema_cost = schema.encoding_length()
    total_with_schema = schema_cost + sum(
        _instance_encoding_length(inst, schema, {})
        for inst in instances
    )

    if remember_cost < total_with_schema:
        return None

    return schema


# =====================================================================
# 类比推理（11.4 跨域迁移）
# =====================================================================

def analogize(situation: Situation, schema_lib: list[Schema],
              situation_domain: str = DOMAIN_UNVERIFIED
              ) -> list[tuple[Schema, float, dict]]:
    results = []
    for schema in schema_lib:
        if schema.domain != DOMAIN_UNIVERSAL and schema.domain != situation_domain:
            continue
        mapping, score = compute_alignment(situation, schema)
        if score > WEAK_MATCH_THRESHOLD:
            results.append((schema, score, mapping or {}))
    results.sort(key=lambda x: -x[1])
    return results


# =====================================================================
# 图式库（主线类）
# =====================================================================

class SchemaLib:
    """
    图式库与类比器（V8 M12，第 11 章）

    Step 14b 新增：
      - from_dict() 反序列化
      - Schema 扩展字段
    """

    def __init__(self):
        self.schemas: dict[str, Schema] = {}
        self.domain_index: dict[str, list[str]] = {}
        self._seed_builtins()

    def _seed_builtins(self):
        """内建种子图式注入（幂等、确定性）。

        直接写入 schemas/domain_index —— 不走 add_schema()，因为 add_schema 会刷新
        schema.timestamp=time.time()（schema_lib.py add_schema），破坏种子确定性，
        schema_persist 自测的 to_dict 全等 round-trip 断言会红
        （schema_persist.py:531-533、568 明确 document 了 add_schema 刷新 timestamp
        的问题，load_all 因此也直接注入）。
        from_dict() 整体重建 schemas/domain_index，不受种子泄漏影响。
        """
        for schema in BUILTIN_SCHEMAS:
            if schema.schema_id in self.schemas:
                continue
            self.schemas[schema.schema_id] = schema
            self.domain_index.setdefault(schema.domain, []).append(schema.schema_id)

    # =================================================================
    # 图式管理
    # =================================================================

    def add_schema(self, schema: Schema) -> str:
        if not schema.schema_id:
            schema.schema_id = f"schema_{len(self.schemas)}_{int(time.time())}"
        schema.timestamp = time.time()
        self.schemas[schema.schema_id] = schema

        domain = schema.domain
        if domain not in self.domain_index:
            self.domain_index[domain] = []
        if schema.schema_id not in self.domain_index[domain]:
            self.domain_index[domain].append(schema.schema_id)
        return schema.schema_id

    def get_schema(self, schema_id: str) -> Optional[Schema]:
        return self.schemas.get(schema_id)

    def get_schemas_by_domain(self, domain: str) -> list[Schema]:
        ids = self.domain_index.get(domain, [])
        return [self.schemas[sid] for sid in ids if sid in self.schemas]

    def list_schemas(self) -> list[Schema]:
        return list(self.schemas.values())

    def remove_schema(self, schema_id: str) -> bool:
        schema = self.schemas.pop(schema_id, None)
        if schema is None:
            return False
        domain = schema.domain
        if domain in self.domain_index:
            self.domain_index[domain] = [
                sid for sid in self.domain_index[domain] if sid != schema_id
            ]
        return True

    # =================================================================
    # 结构对齐匹配（11.2）
    # =================================================================

    def find_matching(self, situation: Situation,
                      domain_filter: Optional[str] = None,
                      k: int = 5) -> list[tuple[Schema, float, dict]]:
        candidates = list(self.schemas.values())
        if domain_filter:
            candidates = [
                s for s in candidates
                if s.domain == domain_filter or s.domain == DOMAIN_UNIVERSAL
            ]

        scored = []
        for schema in candidates:
            mapping, score = compute_alignment(situation, schema)
            if score > WEAK_MATCH_THRESHOLD:
                scored.append((schema, score, mapping or {}))

        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def match_strength(self, situation: Situation, schema_id: str) -> float:
        schema = self.schemas.get(schema_id)
        if schema is None:
            return 0.0
        _, score = compute_alignment(situation, schema)
        return score

    # =================================================================
    # MDL 抽象（11.3）
    # =================================================================

    def abstract(self, episodes: list[Situation],
                 domain: str = DOMAIN_UNVERIFIED) -> Optional[Schema]:
        schema = mdl_abstract(episodes, domain=domain)
        if schema is not None:
            self.add_schema(schema)
        return schema

    # =================================================================
    # 类比推理（11.4）
    # =================================================================

    def analogize(self, situation: Situation,
                  domain: Optional[str] = None
                  ) -> list[tuple[Schema, float, dict]]:
        if domain:
            return analogize(situation, self.list_schemas(),
                             situation_domain=domain)
        else:
            results = []
            for schema in self.schemas.values():
                mapping, score = compute_alignment(situation, schema)
                if score > WEAK_MATCH_THRESHOLD:
                    results.append((schema, score, mapping or {}))
            results.sort(key=lambda x: -x[1])
            return results

    # =================================================================
    # R4 反事实接口（阶段5-5.1，t35）
    # =================================================================

    def counterfactual(self, situation: Situation, schema_id: str,
                       relation_name: Optional[str] = None,
                       score_drop_threshold: float = 0.15) -> list[dict]:
        """
        反事实因果验证（R4）。

        对指定图式（或全部图式）的每条关系做"删关系重对齐"实验，
        返回每条关系的必要性判定（是否必要因 → 判断因果 vs 共现）。

        若给定 relation_name → 只测该关系；否则测图式全部关系。
        """
        schema = self.schemas.get(schema_id)
        if schema is None:
            return []
        rel_names = list({r[0] for r in schema.relations if len(r) >= 3})
        if relation_name:
            rel_names = [name for name in rel_names if name == relation_name]
        results = []
        for rname in rel_names:
            results.append(
                counterfactual_necessary(schema, situation, rname,
                                         score_drop_threshold=score_drop_threshold)
            )
        return results

    # =================================================================
    # 图式实例化
    # =================================================================

    def instantiate(self, schema_id: str, bindings: dict) -> Optional[SchemaInstance]:
        schema = self.schemas.get(schema_id)
        if schema is None:
            return None
        for slot_name in schema.slots:
            if slot_name not in bindings:
                return None
        return SchemaInstance(
            schema_id=schema_id,
            slot_bindings=dict(bindings),
            match_score=1.0,
            confidence=0.9,
            domain=schema.domain,
        )

    # =================================================================
    # 证伪状态机（Step 14b 新增）
    # =================================================================

    def update_schema_status(self, schema_id: str, falsified: bool = False):
        """
        证伪状态机（Step 14b）

        状态流转：
          - active: 正常
          - falsified → c_schema -= 0.1 → c_schema < 0.4 → degrading
          - c_schema < 0.2 或 falsification_streak >= 5 → quarantined
          - 30 天未使用 → archived
        """
        schema = self.schemas.get(schema_id)
        if schema is None:
            return

        if falsified:
            schema.c_schema = max(0.05, schema.c_schema - 0.1)

        if schema.c_schema < 0.2:
            schema.status = "quarantined"
        elif schema.c_schema < 0.4:
            if schema.status == "active":
                schema.status = "degrading"
        elif schema.status == "quarantined" and schema.c_schema > 0.5:
            schema.status = "degrading"

        # 归档检测
        now = time.time()
        last_seen = schema.evidence.get("last_seen", 0)
        if last_seen > 0 and (now - last_seen) > 30 * 86400:
            if schema.status not in ("quarantined", "archived"):
                schema.status = "archived"

    # =================================================================
    # 系统操作
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "schema_count": len(self.schemas),
            "domains": list(self.domain_index.keys()),
            "schemas_per_domain": {d: len(v) for d, v in self.domain_index.items()},
        }

    def to_dict(self) -> dict:
        """序列化整个图式库（用于检查点）"""
        return {
            "schemas": {k: v.to_dict() for k, v in self.schemas.items()},
            "domain_index": {k: list(v) for k, v in self.domain_index.items()},
            "stats": self.get_stats(),
        }

    def from_dict(self, d: dict) -> "SchemaLib":
        """反序列化恢复（Step 14b 新增）"""
        lib = SchemaLib()
        for sid, schema_data in d.get("schemas", {}).items():
            lib.schemas[sid] = Schema.from_dict(schema_data)
        for domain, ids in d.get("domain_index", {}).items():
            lib.domain_index[domain] = list(ids)
        return lib


# =====================================================================
# 快捷函数
# =====================================================================

def create_schema_lib() -> SchemaLib:
    return SchemaLib()


def make_situation(entities: list[dict], relations: list[tuple],
                   context: Optional[dict] = None) -> Situation:
    return Situation(
        entities=list(entities),
        relations=list(relations),
        context=context or {},
    )


# =====================================================================
# EXTREME_VALUE 图式（t2 施工：M12 谁最X 最高级比较）
#   谁最X 构式 → Situation → J13 find_matching 命中 → 关系类型 superlative_sort
#   解析器（schema 驱动 dispatch 注册表）取属性值最大的实体。
#   答案路径全由数据表抽取 + 图式语义驱动，无文本 if-else 直答补丁。
# =====================================================================

SUPERLATIVE_REL = "superlative_sort"   # 关系类型：对实体组按 attribute 排序取最大

ARITHMETIC_REL = "arithmetic_op"       # J96 关系类型：二元算术（op 槽 ↔ 两个 number 槽）


# J96 显式路由门控表（ARITHMETIC_OP 图式 routing_rule；门控数据在 JSON 不在代码分支）
_ARITHMETIC_ROUTING_RULE = {
    "gate": "op_and_scope",
    "routes": [
        {"op": "sub", "target": "tool:symbolic_math", "scope": "all",
         "reason": "借位减法 1B 60% 系统性漏洞已冻结训练；无借位也一刀切工具区，边界可审计"},
        {"op": "add", "target": "model:internal",
         "scope": {"a_min": 0, "a_max": 20, "b_min": 0, "b_max": 20, "sum_max": 20},
         "reason": "20 以内加法（数位步骤训练实证）"},
        {"op": "add", "target": "model:internal",
         "scope": {"a_min": 10, "a_max": 99, "b_min": 10, "b_max": 99},
         "reason": "两位数加法含进位（56+77=133 实证；不进位 23+45=68 同机制）"},
        {"op": "add", "target": "tool:symbolic_math", "scope": "fallback",
         "reason": "超出内化包络（如三位数加法）→ 工具（训练数据待补，不硬算）"},
        {"op": "mul", "target": "tool:symbolic_math", "scope": "all",
         "reason": "乘法未内化"},
        {"op": "div", "target": "tool:symbolic_math", "scope": "all",
         "reason": "除法未内化；除零显式报错"},
    ],
    "fallback": "tool:symbolic_math",
    "enforcement": "route_for() 只读本表路由；禁止在代码中以 if op== 隐式分支替代；"
                   "修改本表即修改行为（可审计）",
}


def _builtin_extreme_value_schema() -> Schema:
    """EXTREME_VALUE 内建种子图式（确定性构造：timestamp=0.0 / evidence 全 0）。

    确定性是硬要求：schema_persist 自测断言 to_dict 全等
    （schema_persist.py:531-533、568 的 lib1==lib2 / lib3==lib4 round-trip），
    种子若含随机时间戳会使持久化 round-trip 不等而红。
    """
    return Schema(
        schema_id="extreme_value",
        slots={
            "entities": {"type": "entity", "cardinality": "group",
                         "desc": "参与比较的候选实体组（谁/哪个所指的实体集合）"},
            "attribute": {"type": "attribute",
                          "desc": "比较属性（最高级所比较的维度，如候选实体的属性维度）"},
        },
        relations=[(SUPERLATIVE_REL, "entities", "attribute")],
        invariants=["取属性值最大的实体"],
        dynamics=["对实体组按 attribute 的属性值排序，取最大值对应的实体作为结果"],
        domain=DOMAIN_UNIVERSAL,
        labels={"zh": "谁最X（最高级比较/极值选取）", "en": "superlative extreme-value"},
        timestamp=0.0,
        c_schema=0.9,
        status="active",
        learner_version="",
    )


def _builtin_arithmetic_op_schema() -> Schema:
    """ARITHMETIC_OP 内建种子图式（J96；确定性构造：timestamp=0.0 / evidence 全 0，
    与 extreme_value 同约束——schema_persist 自测 to_dict 全等 round-trip）。

    slots={op,a,b} / relations=arithmetic_op（二元） / invariants/dynamics +
    routing_rule 显式门控：op=sub→tool:symbolic_math（含无借位一刀切）、
    add 内化包络内→model、超包络/乘除→tool。门控写图式可审计，
    route_for() 只读本表路由（无运行时隐式分支）。"""
    return Schema(
        schema_id="arithmetic_op",
        slots={
            "op": {"type": "op", "cardinality": "single",
                   "desc": "运算类型（add/sub/mul/div；规范名来自 arithmetic_parser.OP_TABLE）"},
            "a": {"type": "number", "cardinality": "single", "desc": "左操作数（整数）"},
            "b": {"type": "number", "cardinality": "single", "desc": "右操作数（整数）"},
        },
        relations=[(ARITHMETIC_REL, "op", "a"),
                   (ARITHMETIC_REL, "op", "b")],
        invariants=[
            "所有减法（含无借位）一律走工具区 tool:symbolic_math，模型不参与任何减法计算",
            "工具/内化计算结果是唯一权威数值，渲染层只格式化不重算",
            "解析失败或歧义 → 拒绝执行/触发澄清，绝不静默输出数值",
        ],
        dynamics=[
            "解析层产出 {op,a,b} → 经 routing_rule 显式路由 → 工具或模型内化计算 → "
            "中间值入 J95 工作记忆 → 渲染层输出",
        ],
        domain=DOMAIN_UNIVERSAL,
        evidence={"instance_count": 0, "first_seen": 0.0, "last_seen": 0.0,
                  "source_domains": []},
        labels={"zh": "算术运算（加减乘除，显式路由门控）", "en": "arithmetic operation"},
        timestamp=0.0,
        c_schema=0.9,
        status="active",
        learner_version="",
        routing_rule=dict(_ARITHMETIC_ROUTING_RULE),
    )


# 内建种子图式清单：SchemaLib.__init__ 幂等注入；DB/checkpoint 有同名
# 持久化副本时由载入侧按 schema_id 覆盖（内容同源，无损）。
BUILTIN_SCHEMAS: list[Schema] = [
    _builtin_extreme_value_schema(),
    _builtin_arithmetic_op_schema(),
]


def resolve_superlative(situation: Situation, schema: Schema, mapping: dict) -> dict:
    """superlative_sort 解析器：不变量「取属性值最大的实体」落地（EXTREME_VALUE 语义）。

    候选组 = Situation 中所有带 (superlative_sort, 该实体, attr_id) 关系的实体
    （取候选组全体，不受单槽绑定限制——槽绑定只证明结构命中）；
    属性值缺失 → 显式 degraded（用户铁律：任何事情都不能猜，不输出猜测实体）。
    返回 {degraded, winner, value, attribute, candidates, reason}。
    """
    attr_id = mapping.get("attribute")
    if not attr_id:
        return {"degraded": True, "reason": "no_attribute_slot"}
    attr_e = next((e for e in situation.entities if e.get("id") == attr_id), None)
    if attr_e is None:
        return {"degraded": True, "reason": "attribute_entity_missing"}
    attr_name = (attr_e.get("properties") or {}).get("attribute")
    if not attr_name:
        return {"degraded": True, "reason": "attribute_name_missing"}
    group = [e for e in situation.entities
             if any(r[0] == SUPERLATIVE_REL and r[1] == e.get("id") and r[2] == attr_id
                    for r in situation.relations)]
    if not group:
        return {"degraded": True, "reason": "no_candidates"}
    values = {}
    for e in group:
        v = (e.get("properties") or {}).get(attr_name)
        if v is None:
            return {"degraded": True, "reason": f"missing_value:{e.get('id')}"}
        values[e["id"]] = v
    winner = max(values, key=values.get)
    return {"degraded": False, "winner": winner, "value": values[winner],
            "attribute": attr_name,
            "candidates": [e["id"] for e in group]}


# 关系类型 → 解析器 注册表（schema 驱动 dispatch；新关系类型注册即扩展，无 if-else 链）
SUPERLATIVE_RESOLVERS = {SUPERLATIVE_REL: resolve_superlative}


# =====================================================================
# J96 数学工具化：ARITHMETIC_OP 显式门控 + 执行器（计算层核心）
#   门控数据在 schema.routing_rule（JSON，可审计可改）；route_for 是路由唯一实现，
#   代码内不得出现 if op==sub 等隐式分支；修改图式即修改行为（反假绿测试证明）。
# =====================================================================

# 可注入运行时（None=懒建独立实例）：对话层注入共享 J95 工作记忆；测试注入计数工具总线
_ARITH_WM = None
_ARITH_TOOLBUS = None


def set_arithmetic_wm(wm) -> None:
    """J96：注入共享 J95 工作记忆（多步链中间值缓存进同一槽位池；None=回退懒建）。"""
    global _ARITH_WM
    _ARITH_WM = wm


def set_arithmetic_toolbus(tb) -> None:
    """J96：注入工具总线实例（测试/审计用；None=回退懒建独立 ToolBus）。"""
    global _ARITH_TOOLBUS
    _ARITH_TOOLBUS = tb


def _get_arithmetic_wm():
    global _ARITH_WM
    if _ARITH_WM is None:
        from working_memory import WorkingMemory
        _ARITH_WM = WorkingMemory()
    return _ARITH_WM


def _get_arithmetic_toolbus():
    global _ARITH_TOOLBUS
    if _ARITH_TOOLBUS is None:
        from tool_bus import ToolBus
        tb = ToolBus()
        tb.load_defaults()
        _ARITH_TOOLBUS = tb
    return _ARITH_TOOLBUS


def route_for(schema: Schema, op: str, a: int, b: int) -> str:
    """J96 显式门控：只读 schema.routing_rule（routes 顺序匹配 + fallback）。

    返回 "tool:symbolic_math" | "model:internal"。本函数是路由唯一实现——
    代码内不得出现 op==sub 等隐式分支（门控数据在 JSON，可审计可改）。"""
    rule = (schema.routing_rule or {})
    for r in rule.get("routes", []):
        if r.get("op") != op:
            continue
        scope = r.get("scope")
        if scope == "all":
            return r.get("target", "tool:symbolic_math")
        if scope == "fallback":
            # 包络内条目均未命中才落到它（顺序即优先级）
            return r.get("target", "tool:symbolic_math")
        if isinstance(scope, dict):
            ok = (scope.get("a_min", -10 ** 18) <= a <= scope.get("a_max", 10 ** 18)
                  and scope.get("b_min", -10 ** 18) <= b <= scope.get("b_max", 10 ** 18))
            sm = scope.get("sum_max")
            if sm is not None and op == "add":
                ok = ok and (a + b) <= sm
            if ok:
                return r.get("target", "tool:symbolic_math")
    return rule.get("fallback", "tool:symbolic_math")   # 防御性兜底=工具（宁外挂不硬算）


def internal_add(a: int, b: int) -> int:
    """模型内化加法（仅 route_for 门控为 model:internal 时可达；确定性整数加法）。"""
    return int(a) + int(b)


def _entity_by_id(situation, eid):
    return next((e for e in situation.entities if e.get("id") == eid), None)


def resolve_arithmetic(situation: Situation, schema: Schema, mapping: dict) -> dict:
    """ARITHMETIC_OP 执行器：context.steps 逐步执行（route_for 显式门控 →
    工具/内化 → J95 缓存中间值）→ 汇总。

    返回 {kind:"arithmetic", op,a,b,result,route,steps,expr,degraded,reason}。
    红线：任一步失败/歧义 → degraded=True + reason（不输出猜测值）。"""
    steps = (situation.context or {}).get("steps") or []
    if not steps:
        # 兜底：由 mapping 重建单步（op 槽/数字槽属性）
        op_e = _entity_by_id(situation, mapping.get("op"))
        a_e = _entity_by_id(situation, mapping.get("a"))
        b_e = _entity_by_id(situation, mapping.get("b"))
        if not (op_e and a_e and b_e):
            return {"kind": "arithmetic", "degraded": True, "reason": "missing_operands"}
        op = (op_e.get("properties") or {}).get("op")
        steps = [{"op": op,
                  "a": (a_e.get("properties") or {}).get("value"),
                  "b": (b_e.get("properties") or {}).get("value")}]

    wm = _get_arithmetic_wm()
    tb = _get_arithmetic_toolbus()
    results = []
    for i, st in enumerate(steps):
        op, a, b = st.get("op"), st.get("a"), st.get("b")
        if isinstance(a, str) and a.startswith("ref:"):    # 引用前序中间值
            key = a[len("ref:"):]
            slot = wm.get_math_intermediate(key)
            if slot is None:
                return {"kind": "arithmetic", "degraded": True,
                        "reason": f"missing_intermediate:{key}"}
            a = slot.value
        route = route_for(schema, op, a, b)
        if route == "tool:symbolic_math":
            try:
                from tool_bus import JSONRPCReq
                res = tb.invoke_sync(JSONRPCReq("tool.invoke", "symbolic_math",
                                                {"op": op, "a": a, "b": b}),
                                     timeout_ms=2000)
            except Exception as e:
                return {"kind": "arithmetic", "degraded": True,
                        "reason": f"tool_error:{e}"}
            if not res.ok or (res.data or {}).get("error"):
                err = (res.data or {}).get("error") or res.error or "tool_error"
                return {"kind": "arithmetic", "degraded": True, "reason": err}
            val = res.data["result"]
        elif route == "model:internal":                    # route_for 保证仅 add 且包络内
            if op != "add":
                return {"kind": "arithmetic", "degraded": True,
                        "reason": f"internal_route_invalid_op:{op}"}
            val = internal_add(a, b)
        else:
            return {"kind": "arithmetic", "degraded": True,
                    "reason": f"unknown_route:{route}"}
        wm.cache_math_intermediate(
            f"i{i + 1}", val,
            source_text=(situation.context or {}).get("source_text"), route=route)
        results.append({"op": op, "a": a, "b": b, "result": val, "route": route})

    last = results[-1]
    return {"kind": "arithmetic",
            "op": last["op"], "a": last["a"], "b": last["b"],
            "result": last["result"], "route": last["route"],
            "steps": results,
            "expr": (situation.context or {}).get("expr"),
            "degraded": False}


# J96 注册：arithmetic_op → resolve_arithmetic（并入既有关系类型→解析器注册表，
# resolve_hit 经关系类型 dispatch 自动覆盖，无 if-else 链）
SUPERLATIVE_RESOLVERS[ARITHMETIC_REL] = resolve_arithmetic


def resolve_hit(situation: Situation, schema: Schema, mapping: dict) -> Optional[dict]:
    """命中图式语义求值：按关系类型 dispatch 到注册解析器。
    无注册解析器的图式 → None（保持原有消费行为不变）；
    解析异常 → 显式 degraded（不崩、不猜）。"""
    for rel in schema.relations:
        if len(rel) >= 3:
            resolver = SUPERLATIVE_RESOLVERS.get(rel[0])
            if resolver is not None:
                try:
                    return resolver(situation, schema, mapping)
                except Exception:
                    return {"degraded": True, "reason": "resolver_error"}
    return None


# =====================================================================
# J98 比例换算图式：增量注册（lazy import 防环；J96 段零改动）
#   - BUILTIN_SCHEMAS 追加 ratio_query 种子（幂等去重）；
#   - SUPERLATIVE_RESOLVERS 注册 ratio_scale → j98_ratio_schema.resolve_ratio。
#   lazy import：j98_ratio_schema 顶层不 import schema_lib（仅函数内 lazy），
#   此处延迟导入即可规避循环依赖；失败仅 WARN 不阻断启动。
# =====================================================================

def _ensure_j98_registered() -> bool:
    """J98 增量注册（幂等）。返回是否已注册。"""
    try:
        import j98_ratio_schema as _j98
    except Exception as _e:
        log_warn(f"J98 注册失败（不阻断启动）: {_e}")
        return False
    if not any(s.schema_id == "ratio_query" for s in BUILTIN_SCHEMAS):
        try:
            BUILTIN_SCHEMAS.append(_j98.build_ratio_query_schema())
        except Exception as _e:
            log_warn(f"J98 图式构造失败: {_e}")
            return False
    SUPERLATIVE_RESOLVERS.setdefault(_j98.RATIO_REL, _j98.resolve_ratio)
    return True


# =====================================================================
# 阶段5-5.1 R2-R4：规则理解升级（T11 短板修复，t35）
#   R2 不变量挖掘 / R3 证据显著性 / R4 反事实接口
#   让图式能区分"因果/义务规则" vs "概率共现"（用户最高要求）
# =====================================================================

# ---- R3 证据显著性阈值（可调） ----
PMI_SIGNIFICANT_THRESHOLD = 0.35     # PMI 高于此 → 显著（规则倾向）
C_SCHEMA_RULE_BOOST = 0.25           # 显著规则置信加成
C_SCHEMA_COOC_PENALTY = -0.15        # 纯共现置信扣减


def mine_invariants(instances: list[Situation]) -> list[dict]:
    """
    R2 不变量挖掘（阶段5-5.1，t35）

    从真实样例中挖掘跨实例保持的确定性关系约束，写入图式的 invariants 字段
    （旧实现恒空，T11 4.2 坐实）。

    对每种 (关系类型, 端点类型对)：
      - retention_rate：该模式在实例中的保持率（多少比例实例含此 rel+端点类型）
      - 若保持率 ≥0.7（确定性倾向）→ 产出结构不变量
      - 识别强规则（rate≥0.9）vs 弱共现（rate 低或端点类型漂移）

    全自研堆数学（计数 + 类型约束），无外部依赖。
    """
    if not instances:
        return []

    tot = len(instances)
    rel_pattern_count = {}   # (rel_type, (t1,t2)) -> 出现实例数
    rel_type_count = {}      # rel_type -> (出现实例数, [端点类型对集合])
    for inst in instances:
        ent_type = {e["id"]: e.get("type", "unknown") for e in inst.entities}
        seen_in_inst = set()
        for r in inst.relations:
            if len(r) < 3:
                continue
            rt = r[0]
            t1 = ent_type.get(r[1], "unknown")
            t2 = ent_type.get(r[2], "unknown")
            key = (rt, t1, t2)
            if key in seen_in_inst:
                continue
            seen_in_inst.add(key)
            rel_pattern_count[key] = rel_pattern_count.get(key, 0) + 1
            if rt not in rel_type_count:
                rel_type_count[rt] = [0, set()]
            rel_type_count[rt][0] += 1
            rel_type_count[rt][1].add((t1, t2))

    invariants = []
    for (rt, t1, t2), cnt in rel_pattern_count.items():
        rate = cnt / tot
        # 端点类型稳定性：该关系类型是否总连同一对类型
        pairs = rel_type_count[rt][1]
        type_stable = (len(pairs) == 1)
        item = {
            "type": "relation_invariant",
            "relation": rt,
            "arg_types": [t1, t2],
            "retention_rate": round(rate, 3),
            "type_stable": type_stable,
            "support_instances": cnt,
            "total_instances": tot,
        }
        # 强规则（高保持 + 类型稳定）标因果地位倾向
        if rate >= 0.9 and type_stable:
            item["causal_likely"] = True
        else:
            item["causal_likely"] = False
        invariants.append(item)
    return invariants


def relation_significance(instances: list[Situation]) -> dict:
    """
    R3 证据显著性（阶段5-5.1，t35）

    对图式关系计算统计显著性（PMI），用于区分"规则" vs "概率共现"：
    PMI(rel, 类型对) = log( P(rel|类型对存在) / P(rel基线) )

      - P(rel|类型对存在)：含该 (rel, 类型对) 的实例比例
      - P(rel基线)：含该关系类型的实例比例（边缘）
    PMI 高 → 该关系在特定类型对上"强绑定"（规则倾向）；
    PMI≈0/负 → 纯共现（随机出现，无规则绑定）。

    返回 {关系类型: {count, rate, pmi, significant, causally_likely}}
    """
    if not instances:
        return {}
    tot = len(instances)
    rel_with_type = {}    # (rt, (t1,t2)) -> 实例数
    rel_edge = {}         # rt -> 出现实例数
    rel_type_count = {}   # rt -> [出现数, {(t1,t2)}]（类型稳定性用）

    for inst in instances:
        ent_type = {e["id"]: e.get("type", "unknown") for e in inst.entities}
        edges_this = set()
        for r in inst.relations:
            if len(r) < 3:
                continue
            rt = r[0]
            kp = (rt, ent_type.get(r[1], "?"), ent_type.get(r[2], "?"))
            if kp not in edges_this:
                rel_with_type[kp] = rel_with_type.get(kp, 0) + 1
                rel_edge[rt] = rel_edge.get(rt, 0) + 1
                if rt not in rel_type_count:
                    rel_type_count[rt] = [0, set()]
                rel_type_count[rt][0] += 1
                rel_type_count[rt][1].add((kp[1], kp[2]))
                edges_this.add(kp)
            else:
                # 同实例内重复边不重复计
                pass

    result = {}
    total_rels = sum(rel_edge.values())
    for (rt, t1, t2), cnt in rel_with_type.items():
        p_joint = cnt / tot                      # P(rel 出现于某类型对)
        p_rel = rel_edge.get(rt, 0) / tot        # P(rel 边缘出现)
        # 类型稳定性：该关系类型的端点类型集是否恒定（规则 vs 共现的本质判据）
        #   规则（如 PROTECT）：每实例都连同一类型对 → stability≈1.0
        #   共现（如 SEEN_TOGETHER）：端点类型漂移 → stability 低
        rel_type_pairs = rel_type_count.get(rt, [0, set()])[1]
        max_type_share = 0.0
        if rel_type_pairs:
            # 该 rel 各类型对占比：统计 (rel,类型对) 在 rel 出现数中的份额
            rel_total = rel_edge.get(rt, 0)
            max_share = 0.0
            for (r_, ta, tb), v in rel_with_type.items():
                if r_ == rt:
                    share = v / max(rel_total, 1)
                    max_share = max(max_share, share)
            max_type_share = max_share
        stability = max_type_share   # 0~1：越大越规则
        # 证据强度 = 出现率 × 类型稳定性
        evidence_strength = p_joint * stability
        # PMI（报告用；对规则组候选因 p_type 饱和而显低，故用 stability 补强）
        p_type = stability if stability > 0 else 1e-9
        pmi = math.log((p_joint + 1e-9) / ((p_rel + 1e-9) * (p_type + 1e-9)))
        significant = evidence_strength >= PMI_SIGNIFICANT_THRESHOLD
        result[f"{rt}:{t1}:{t2}"] = {
            "relation": rt,
            "arg_types": [t1, t2],
            "count": cnt,
            "rate": round(p_joint, 3),
            "stability": round(stability, 3),
            "evidence_strength": round(evidence_strength, 3),
            "pmi": round(pmi, 3),
            "significant": significant,
            "causally_likely": significant,
        }
    return result


def assign_rule_status(schema: Schema, instances: list[Situation]) -> Schema:
    """
    R3 落地：根据证据显著性调整图式 c_schema 并写入 invariants / 因果地位。

    对传入实例：
      1) 挖不变量 → schema.invariants（R2）
      2) 算关系 PMI 显著性 → 提升/扣减 c_schema，写入 evidence.relation_stats
      规则组（高 PMI）→ c_schema 提升 + 标因果地位；
      共现组（PMI 低）→ c_schema 扣减（区分规则 vs 概率共现）。
    """
    inv = mine_invariants(instances)
    schema.invariants = inv

    sig = relation_significance(instances)
    schema.evidence["relation_stats"] = sig
    schema.evidence["source_instances"] = len(instances)

    # 汇总：强规则数 vs 纯共现关系数
    n_strong = sum(1 for v in sig.values() if v.get("significant"))
    n_rel = sum(1 for v in sig.values())
    if n_rel > 0 and n_strong / n_rel >= 0.5:
        schema.c_schema = min(0.95, schema.c_schema + C_SCHEMA_RULE_BOOST)
        schema.evidence["rule_status"] = "causal_rule"
    elif n_rel > 0:
        schema.c_schema = max(0.05, schema.c_schema + C_SCHEMA_COOC_PENALTY)
        schema.evidence["rule_status"] = "cooccurrence"
    else:
        schema.evidence["rule_status"] = "no_relation"
    return schema


def counterfactual_necessary(schema: Schema, situation: Situation,
                             relation_name: str,
                             score_drop_threshold: float = 0.15) -> dict:
    """
    R4 反事实接口（阶段5-5.1，t35）

    验证某条关系是否为"必要因"：删除该关系后重新对齐，若得分显著下降
    → 该关系不可替代（必要因，因果地位）；若得分基本不变 → 该关系冗余
    （可替代，纯共现贡献）。

    返回：{relation, base_score, counterfactual_score, score_drop,
           necessary, reason}
    """
    base_mapping, base_score = compute_alignment(situation, schema)

    # 构造删去该关系后的反事实图式
    cf_schema = copy.deepcopy(schema)
    cf_schema.relations = [r for r in schema.relations if r[0] != relation_name]
    if not cf_schema.relations:
        # 全删空时用空关系（不对齐）
        cf_schema.relations = []
    _, cf_score = compute_alignment(situation, cf_schema)

    drop = base_score - cf_score
    necessary = drop >= score_drop_threshold
    return {
        "relation": relation_name,
        "base_score": round(base_score, 4),
        "counterfactual_score": round(cf_score, 4),
        "score_drop": round(drop, 4),
        "necessary": necessary,
        "reason": ("删除该关系对齐显著下降 → 必要因" if necessary
                   else "删除该关系对齐基本不变 → 可替代（纯共现贡献）"),
    }


def abstract_rules(instances: list[Situation], domain: str = DOMAIN_UNVERIFIED
                   ) -> Optional[Schema]:
    """
    R2-R4 升级版抽象：复用 5.0 修复后的 mdl_abstract（槽位化 + 空模型判据），
    然后叠加 R2 不变量 + R3 证据显著性（写入 invariants / c_schema / rule_status）。

    不改变 5.0 的核心性命（槽位化、空模型拒绝退化），只在其上增加规则理解信息。
    """
    schema = mdl_abstract(instances, domain=domain)
    if schema is None:
        return None
    return assign_rule_status(schema, instances)

# ---- J98 注册（模块加载末：BUILTIN_SCHEMAS/SUPERLATIVE_RESOLVERS 已定义后调用） ----
_ensure_j98_registered()
