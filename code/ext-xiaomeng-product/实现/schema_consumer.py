# -*- coding: utf-8 -*-
"""
schema_consumer.py — 图式消费适配层（阶段 5-5.2，任务 t36：学习成果反哺，断点3 补齐）

背景：T1 E10 证实 main.py 从不调用 find_matching/analogize——图式引擎零消费；
  v0.2 阶段 5.2：find_matching/analogize 接入对话/决策（断点3 补齐），
  验收=对话中真实图式被调用（日志可证）、答复/建议引用图式条目。

职责（**外部轻量层，不重写内核心**）：
  1. consume(query_text | situation) → schema_lib.find_matching（可先经 experience_index
     预筛相关图式，效率）→ 命中 → 生成**图式驱动的答复/决策建议**（可读、可追溯引用
     schema_id 与匹配得分）；无命中 → 返回 matched=False + fallback（可回退通用）。
  2. 留接口供 main.py 收口接线（验收报告注明一行调用：consumer.consume(user_text, ...)）。
  3. 与 experience_index 联动：图式条目注册为 Event v1（event_type=schema）进索引，
     consume 先 search 预筛候选 schema_id → 再 find_matching（少匹配全库）。

铁律：全自研；复用 schema_lib 接口（find_matching/analogize/assign_rule_status）与
  experience_index 检索；红线：conversation_handler 内部不改（本模块只产出答复/建议文本，
  由外部决定是否进对话）；不 import torch（可 numpy）；main.py 不接（本阶段只做模块+接口）。

事件/图式均为真实结构：查询文本 → 轻量规则抽取 Situation（动词映射表=真实语言规则，
  非随机模拟）；图式库来自 schema_persist 持久化的真实图式或 SchemaLib 构造。
"""

import json
import logging
import os
import re
import time
import uuid
from typing import Optional

log = logging.getLogger("schema_consumer")

try:
    import schema_lib as SL
    _HAS_SL = True
except ImportError:
    SL = None
    _HAS_SL = False

# 轻量"动词→关系"抽取表（真实语言规则；供查询文本→Situation 转换）
REL_VERB_MAP = [
    # (动词/关键词, 关系名, 实体1默认类型, 实体2默认类型)
    ("放置", "ON", "thing", "place"), ("放", "ON", "thing", "place"),
    ("打开", "OPEN", "agent", "container"),
    ("跟踪", "FOLLOW", "agent", "thing"),
    ("保护", "PROTECT", "agent", "agent"),
    ("点击", "CLICK", "agent", "ui_element"),
    ("保存", "SAVE", "agent", "data"),
]
# 名词表（实体角色：名词 → 类型）
_NOUN_TYPES = {
    "杯子": "thing", "书": "thing", "手机": "thing", "遥控器": "thing", "玩具": "thing",
    "桌子": "place", "书架": "place", "柜子": "place", "窗台": "place", "沙发": "place",
    "计算器": "container", "记事本": "container", "浏览器": "container",
    "敌人": "thing",  # 跟踪目标（FOLLOW 的 Y 槽=thing 语义；施动者由注入的"我"承担）
    "窗口": "ui_element", "按钮": "ui_element", "应用": "container",
}
_FALLBACK_NOUN = "thing"
_SELF_AGENT_ID = "我"  # 祈使句默认施动者（真实中文语言规则）

# ---- 最高级构式数据表（谁最X：'最'+形容词 → 规范属性名；与 REL_VERB_MAP 同构的
#      真实语言规则，表驱动抽取，非文本 if-else 直答）----
SUPERLATIVE_ADJ_MAP = {
    "高": {"attribute": "高度", "aliases": ["高度", "身高", "海拔"]},
    "低": {"attribute": "高度", "aliases": ["高度", "海拔"]},
    "快": {"attribute": "速度", "aliases": ["速度"]},
    "慢": {"attribute": "速度", "aliases": ["速度"]},
    "大": {"attribute": "大小", "aliases": ["大小", "尺寸", "面积"]},
    "小": {"attribute": "大小", "aliases": ["大小", "尺寸"]},
    "多": {"attribute": "数量", "aliases": ["数量", "个数"]},
    "少": {"attribute": "数量", "aliases": ["数量"]},
    "远": {"attribute": "距离", "aliases": ["距离"]},
    "近": {"attribute": "距离", "aliases": ["距离"]},
}
_SUPERLATIVE_REL = getattr(SL, "SUPERLATIVE_REL", "superlative_sort")

# J96 算术渲染表（渲染层只格式化不重算：数值唯一权威在 resolved，见 ARITHMETIC_OP 不变量）
_ARITH_SYM = {"add": "+", "sub": "−", "mul": "×", "div": "÷"}


def _arithmetic_reply(resolved: dict) -> str:
    """ARITHMETIC_OP 渲染：resolved（kind=arithmetic）→ 自然语言结果文本。

    单步："52 − 37 = 15"；多步："23 + 45 − 12 = 56（步骤：23+45=68，68−12=56）"；
    降级（除零/中间值丢失等）→ 显式错误文本，无数值输出（不猜）。"""
    if resolved.get("degraded"):
        reason = resolved.get("reason", "unknown")
        if reason == "division_by_zero":
            return "除数不能为零哦。"
        if reason.startswith("missing_intermediate:"):
            return "中间步骤丢失，无法继续计算。"
        return f"这个算式我暂时无法计算（{reason}），不输出猜测结果。"
    steps = resolved.get("steps") or []
    if not steps:
        return "（算术未完成）"
    final = resolved["result"]
    if len(steps) == 1:
        s = steps[0]
        return f"{s['a']} {_ARITH_SYM.get(s['op'], s['op'])} {s['b']} = {final}"
    parts = "，".join(f"{s['a']}{_ARITH_SYM.get(s['op'], s['op'])}{s['b']}={s['result']}"
                      for s in steps)
    return f"{resolved.get('expr')} = {final}（步骤：{parts}）"


def _extract_superlative_attr(query: str) -> Optional[str]:
    """数据表抽取：扫描'最'，其后紧跟表内形容词 → 返回规范属性名；否则 None。

    '最不污染'：'最'后是'不'（不在表内）→ 不抽取 → 不构造 superlative 情境 →
    对齐自然失败降级 —— 即'谁最快不被最不污染'的图式侧机理（取最大语义由
    schema 解析器实现，与文本顺序无关）。"""
    for i, ch in enumerate(query):
        if ch == "最" and i + 1 < len(query):
            entry = SUPERLATIVE_ADJ_MAP.get(query[i + 1])
            if entry:
                return entry["attribute"]
    return None


def _superlative_situation(query: str, attr_name: str,
                           candidates: Optional[list]) -> "SL.Situation":
    """最高级构式：候选实体组（entities 槽）+ attribute 实体 + 每候选一条
    superlative_sort 关系（与既有 ON/OPEN 三元关系同构，保证对齐=1.0 命中；
    attribute 槽若不绑定，_count_unmatched_relations 会对 arg2 计 1 条未匹配 → 0.27<0.4 丢弃）。

    候选为空 → 只放属性实体、零关系 → 对齐 < 0.4 → find_matching 不命中 →
    consume fallback=True（自然降级信号，零 if-else 分支）。"""
    attr_id = f"attr:{attr_name}"
    entities = []
    relations = []
    for c in candidates or []:
        cid = c.get("id", "") if isinstance(c, dict) else ""
        if not cid:
            continue
        props = dict(c.get("properties") or {}) if isinstance(c, dict) else {}
        # 候选组角色 = 被比较实体 → type 归一位 entity（图式 entities 槽的类型约束）
        entities.append({"id": cid, "type": "entity", "properties": props})
        relations.append((_SUPERLATIVE_REL, cid, attr_id))
    entities.append({"id": attr_id, "type": "attribute",
                     "properties": {"attribute": attr_name}})
    return SL.make_situation(entities, relations,
                             context={"query": query, "superlative": True})


def text_to_situation(query: str, candidates: Optional[list] = None) -> "SL.Situation":
    """轻量规则抽取：查询文本 → Situation（实体 + 关系）。

    最高级构式（谁最X）：表查'最'+形容词（SUPERLATIVE_ADJ_MAP）→ 构造 attribute
    实体 + 每候选一条 superlative_sort 关系（candidates 由调用方提供当前实体组）；
    其余查询走动词/名词表原逻辑（非最高级查询行为与旧版完全一致）。"""
    if SL is None:
        raise RuntimeError("schema_lib 不可用")
    attr_name = _extract_superlative_attr(query)
    if attr_name is not None:
        return _superlative_situation(query, attr_name, candidates)
    rel = None
    for verb, rel_name, t1, t2 in REL_VERB_MAP:
        if verb in query:
            rel = (rel_name, t1, t2)
            break
    # 实体抽取：查找名词表命中的名词（保持出现顺序）
    entities = []
    seen = set()
    for noun, ntype in _NOUN_TYPES.items():
        if noun in query and noun not in seen:
            seen.add(noun)
            entities.append({"id": noun, "type": ntype})
    if not entities and rel is None:
        # 回退：整体作单实体情境（结构不匹配会被 find_matching 拒绝）
        return SL.make_situation([{"id": "q", "type": _FALLBACK_NOUN}], [])
    relations = []
    if rel:
        # 祈使句默认施动者：若动作语义要求的施动者类型实体缺失，注入"我"
        if not any(e["type"] == rel[1] for e in entities):
            entities.insert(0, {"id": _SELF_AGENT_ID, "type": rel[1]})
        e1 = next((e for e in entities if e["type"] == rel[1]), entities[0])
        e2 = next((e for e in entities if e is not e1), e1)
        relations.append((rel[0], e1["id"], e2["id"]))
    return SL.make_situation(entities, relations)


class SchemaConsumer:
    """
    图式消费适配层：查询 → find_matching/analogize → 图式驱动的答复/决策建议。

    使用示例（main.py 收口接线，一行调用，见验收报告）：
        consumer = SchemaConsumer(schema_lib=lib, experience_index=idx)
        result = consumer.consume(user_text)          # 对话：返回可读答复
        result = consumer.consume(situation=sit)      # 决策：返回建议
    """

    def __init__(self, schema_lib: Optional[object] = None,
                 experience_index: Optional[object] = None,
                 persist: Optional[object] = None,
                 top_k: int = 5, min_score: float = 0.4,
                 use_index_prefilter: bool = True):
        if SL is None:
            raise RuntimeError("schema_lib 不可用")
        self.lib = schema_lib or SL.SchemaLib()
        self.index = experience_index
        self.persist = persist
        self.top_k = top_k
        self.min_score = min_score            # 对齐 WEAK_MATCH_THRESHOLD 弱阈值（0.4）
        self.use_index_prefilter = use_index_prefilter
        self._consume_count = 0
        self._hit_count = 0
        self._trace_log: list = []            # 调用轨迹（日志可证：find_matching 命中）

    # ------------------------------------------------------------------
    # 图式库加载 / 索引注册
    # ------------------------------------------------------------------

    def load_from_persist(self, persist=None) -> int:
        """从 schema_persist（products 表）加载真实图式。返回加载数。"""
        p = persist or self.persist
        if p is None:
            return 0
        loaded = p.load_all()
        n = len(loaded.list_schemas())
        self.lib = loaded
        return n

    def register_schemas_to_index(self, index=None, event_stream=None) -> int:
        """把图式条目注册为 Event v1（event_type=schema）进 experience_index，
        供 consume 预筛（先检索相关图式再找匹配，效率）。返回注册数。"""
        idx = index or self.index
        if idx is None:
            return 0
        n = 0
        for schema in self.lib.list_schemas():
            try:
                evt = {
                    "event_id": f"sidx_{schema.schema_id}",
                    "ts": time.time(),
                    "modality": "self",
                    "event_type": "schema",
                    "source": "system",
                    "sub_source": "screen_ops",
                    "features": {
                        "schema_id": schema.schema_id,
                        "relations": [list(r) for r in schema.relations],
                        "labels": schema.labels,
                    },
                    "content": {"schema_desc": f"图式 {schema.schema_id}",
                                "relations": [list(r) for r in schema.relations]},
                    "context": {"scene": "schema_index", "session": "t36"},
                    "meta": {"confidence": schema.c_schema, "learned": True},
                }
                if event_stream is not None:
                    from event_stream import validate_event
                    ok, errs = validate_event(evt)
                    if not ok:
                        continue
                idx.index_event(evt)
                n += 1
            except Exception as e:
                log.warning("注册图式到索引失败 %s: %s", schema.schema_id, e)
        return n

    # ------------------------------------------------------------------
    # 消费主入口
    # ------------------------------------------------------------------

    def consume(self, query_text: Optional[str] = None,
                situation: Optional[object] = None,
                domain: Optional[str] = None,
                top_k: Optional[int] = None,
                candidates: Optional[list] = None) -> dict:
        """
        图式消费：给定查询 → find_matching → 图式驱动答复/建议；无命中 → fallback。

        Args:
            query_text: 查询文本（对话场景）
            situation:  结构化情境（决策场景，优先；缺省由 query_text 抽取）
            domain:     域过滤（可选）
            top_k:      候选数（缺省构造值）
            candidates: 当前实体组（谁最X 最高级构式的候选实体列表；形如
                        [{"id":..., "type":"entity", "properties":{...}}, ...]），
                        仅 query_text 路径使用；缺省 None（非最高级查询不受影响）

        Returns:
            {
              "matched": bool,
              "query": str,
              "hits": [ {schema_id, score, mapping, relations, reply_fragment,
                         "resolved"?}, ... ],   # resolved: 含注册关系类型（如
                                                # superlative_sort）的命中经解析器求值
              "reply": str|None,          # 图式驱动的可读答复（引用 schema_id）
              "decision": dict|None,      # 决策建议（含引用 schema_id 与映射）
              "fallback": bool,           # 无命中回退标记
              "trace": {index_prefilter, index_hits, find_matching_calls, matched_schema_ids},
            }
        """
        self._consume_count += 1
        top_k = top_k or self.top_k
        if situation is None:
            situation = text_to_situation(query_text or "", candidates=candidates)
        trace = {"index_prefilter": False, "index_hits": [],
                 "find_matching_calls": 0, "matched_schema_ids": []}

        # ①（可选）experience_index 预筛：先检索相关图式，缩小候选集（效率）
        candidates = None
        if self.use_index_prefilter and self.index is not None and query_text:
            try:
                idx_res = self.index.search(query_text=query_text, top_k=top_k * 3)
                trace["index_prefilter"] = True
                # search 返回 {"events":[event_id,...], "scores":{...}, ...}
                ev_ids = idx_res.get("events", []) if isinstance(idx_res, dict) \
                    else (list(idx_res) if isinstance(idx_res, (list, tuple)) else [])
                trace["index_hits"] = list(ev_ids)[:top_k]
                sid_cands = []
                for eid in ev_ids:
                    if isinstance(eid, str) and eid.startswith("sidx_"):
                        sid_cands.append(eid[len("sidx_"):])
                if sid_cands:
                    candidates = [self.lib.get_schema(s) for s in sid_cands
                                  if self.lib.get_schema(s) is not None]
            except Exception as e:
                log.warning("experience_index 预筛失败（回退全库）: %s", e)

        # ② find_matching（可作用于候选子集或全库）
        if candidates is not None and candidates:
            hits_raw = []
            for s in candidates:
                mapping, score = SL.compute_alignment(situation, s)
                if score > self.min_score:
                    hits_raw.append((s, score, mapping or {}))
                trace["find_matching_calls"] += 1
            hits_raw.sort(key=lambda x: -x[1])
            hits_raw = hits_raw[:top_k]
        else:
            trace["find_matching_calls"] = 1
            hits_raw = self.lib.find_matching(situation, domain_filter=domain, k=top_k)

        hits = []
        for schema, score, mapping in hits_raw:
            hit = {
                "schema_id": schema.schema_id,
                "score": round(float(score), 4),
                "mapping": mapping,
                "relations": [list(r) for r in schema.relations],
                "labels": dict(schema.labels or {}),
                "domain": schema.domain,
                "c_schema": schema.c_schema,
                "status": schema.status,
                "reply_fragment": self._fragment(schema, mapping),
            }
            # 命中图式语义求值：含注册关系类型（如 superlative_sort）→ 解析器求值
            # （schema 驱动 dispatch，答案由图式不变量算出，非文本直答）
            if hasattr(SL, "resolve_hit"):
                resolved = SL.resolve_hit(situation, schema, mapping)
                if resolved is not None:
                    hit["resolved"] = resolved
            hits.append(hit)
            trace["matched_schema_ids"].append(schema.schema_id)

        matched = len(hits) > 0
        if matched:
            self._hit_count += 1
        self._trace_log.append({"ts": time.time(), "query": query_text or "",
                                "matched": matched,
                                "matched_schema_ids": trace["matched_schema_ids"]})

        result = {
            "matched": matched,
            "query": query_text or "",
            "hits": hits,
            "reply": self._reply(hits) if matched else None,
            "decision": self._decision(hits, situation) if matched else None,
            "fallback": not matched,
            "trace": trace,
        }
        log.info("consume query=%r matched=%s schemas=%s",
                 query_text, matched, trace["matched_schema_ids"])
        return result

    # ------------------------------------------------------------------
    # 图式驱动答复/建议生成（可读、可追溯 schema_id）
    # ------------------------------------------------------------------

    def _fragment(self, schema, mapping: dict) -> str:
        """单图式答复片段：关系 + 角色映射。"""
        parts = []
        for r in schema.relations:
            rel = r[0] if isinstance(r, (list, tuple)) else r
            e1 = mapping.get(r[1], r[1]) if len(r) > 1 else "?"
            e2 = mapping.get(r[2], r[2]) if len(r) > 2 else "?"
            parts.append(f"{e1} {rel} {e2}")
        return "；".join(parts) if parts else "(无关系)"

    def _reply(self, hits: list) -> str:
        """生成可读答复（引用 schema_id，供对话/决策使用）。
        带 resolved 的命中（EXTREME_VALUE 等解析型图式）→ 语义答复 / 显式降级；
        其余命中维持原可追溯风格；无命中返回占位。"""
        if not hits:
            return "（未找到相关图式）"
        top = hits[0]
        resolved = top.get("resolved")
        if resolved is not None:
            if resolved.get("kind") == "arithmetic":
                # J96 算术渲染（纯格式化；route 在 resolved.steps 可审计，不进回复文本）
                return _arithmetic_reply(resolved)
            if resolved.get("degraded"):
                return (f"根据图式 [{top['schema_id']}]（匹配度 {top['score']:.2f}）："
                        f"图式已命中但无法计算（{resolved.get('reason', 'unknown')}），"
                        f"不输出猜测结果。")
            cands = "、".join(resolved.get("candidates") or [])
            return (f"根据图式 [{top['schema_id']}]（匹配度 {top['score']:.2f}）："
                    f"在{cands}中，{resolved.get('winner')}的"
                    f"{resolved.get('attribute')}最大（{resolved.get('value')}）。")
        return (f"根据图式 [{top['schema_id']}]（匹配度 {top['score']:.2f}）："
                f"我理解的情境是「{top['reply_fragment']}」"
                f"{('，规则置信度 ' + str(round(top['c_schema'], 2))) if top.get('c_schema') else ''}。")

    def _decision(self, hits: list, situation) -> dict:
        """生成决策建议（结构化：引用 schema_id + 映射 + 可选 R4 反事实核验）。"""
        if not hits:
            return None
        top = hits[0]
        suggestion = {
            "schema_id": top["schema_id"],
            "score": top["score"],
            "mapping": top["mapping"],
            "recommendation": f"按图式 {top['schema_id']} 的规则执行：{top['reply_fragment']}",
            "confidence": top.get("c_schema", 0.5),
        }
        # R4 反事实接口（t35 升级，可选核验）：关键关系必要性
        if hasattr(SL, "counterfactual_necessary"):
            try:
                nec = SL.counterfactual_necessary(
                    self.lib.get_schema(top["schema_id"]), situation)
                suggestion["counterfactual"] = nec
            except Exception:
                pass
        return suggestion

    # ------------------------------------------------------------------
    # 统计/日志
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        return {
            "consume_calls": self._consume_count,
            "hit_calls": self._hit_count,
            "hit_rate": round(self._hit_count / max(self._consume_count, 1), 3),
            "schemas_in_lib": len(self.lib.list_schemas()),
            "index_prefilter": self.use_index_prefilter and self.index is not None,
            "trace_log_size": len(self._trace_log),
        }

    def last_traces(self, limit: int = 20) -> list:
        return list(self._trace_log)[-limit:]


# =====================================================================
# 自测（python schema_consumer.py）
# =====================================================================

def _demo_lib() -> "SL.SchemaLib":
    """真实图式库（阶段 5.0/5.1 修复升级后的图式形态）。"""
    lib = SL.SchemaLib()
    lib.add_schema(SL.Schema(
        schema_id="s_place",
        slots={"X": {"type": "thing"}, "Y": {"type": "place"}},
        relations=[("ON", "X", "Y")],
        domain=SL.DOMAIN_UNIVERSAL, labels={"zh": "放置", "en": "place-on"},
        c_schema=0.9, status="active"))
    lib.add_schema(SL.Schema(
        schema_id="s_open",
        slots={"X": {"type": "agent"}, "Y": {"type": "container"}},
        relations=[("OPEN", "X", "Y")],
        domain=SL.DOMAIN_UNIVERSAL, labels={"zh": "打开", "en": "open"},
        c_schema=0.85, status="active"))
    lib.add_schema(SL.Schema(
        schema_id="s_track",
        slots={"X": {"type": "agent"}, "Y": {"type": "thing"}},
        relations=[("FOLLOW", "X", "Y")],
        domain="game", labels={"zh": "跟踪", "en": "follow"},
        c_schema=0.8, status="active"))
    return lib


def _test():
    print("[TEST] schema_consumer.py — 图式消费 自测")
    c = SchemaConsumer(schema_lib=_demo_lib())
    qs = [
        ("把杯子放到桌子上", True),
        ("请打开计算器", True),
        ("帮我跟踪这个敌人", True),
        ("今天天气怎么样", False),
        ("给我讲个笑话", False),
    ]
    for q, expect in qs:
        r = c.consume(q)
        assert r["matched"] == expect, f"匹配错误: {q} -> {r['matched']}"
        if expect:
            assert r["reply"] and r["hits"][0]["schema_id"], f"答复缺引用: {q}"
            print(f"  [OK] 命中 {q} → {r['hits'][0]['schema_id']} score={r['hits'][0]['score']} | {r['reply'][:40]}…")
        else:
            assert r["fallback"] is True and r["reply"] is None
            print(f"  [OK] 无命中 {q} → fallback（正确回退）")
    print(f"  [PASS] schema_consumer 自测通过 (stats={c.get_stats()})")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()