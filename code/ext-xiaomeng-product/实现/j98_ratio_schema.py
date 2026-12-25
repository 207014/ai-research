# -*- coding: utf-8 -*-
"""
j98_ratio_schema.py — J98 比例换算图式（独立认知原语，不污染 J96）

按 t1 设计（比例换算图式_设计_t1.md，arch-engineer）施工：
  ① 触发层：比例构式模式表（"X是Y的N倍 / X比Y快N倍 / 如果X是Y的N倍那… / N倍于X"）
     → 结构化意图 {type:ratio_query, base_entity, target_entity, ratio(Fraction), attribute}；
  ② 图式层：ratio_query 内建种子图式（slots/relations/invariants/dynamics，确定性
     timestamp=0.0）+ resolve_ratio 解析器（schema_lib 增量注册，J96 段零改动）；
     基准属性来源（确定性）：同句基准事实 → J95 槽位（get_attr_value）→ L3（v1 缺省
     不启用）→ need_info（不猜）；
  ③ 物理量纲算式：公式表（速度=距离÷时间、时间=距离÷速度、质量=密度×体积、…）
     + 单位系统表（SI 基准，同维可换算）+ 逐步单位代数校验 → {expr, unit}；
  ④ 计算层复用 J96：整数精确步经 route_for 门控 → tool:symbolic_math / model:internal；
     仅当 J96 显式报 non_integer_division（如 100÷15）→ Fraction 精确有理结算
     （route="schema:rational"），全程无 float 近似；
  ⑤ 渲染层 render_ratio：整数 → "5秒"；非整数 → "约6.67秒"；need_info / unit_mismatch
     → 明示缺什么/哪里不可换算，**不输出任何数值**（不猜）。

红线：不 import arithmetic_parser；不修改 J96 任何一行；本模块自闭环。
接入：schema_lib._seed_builtins（lazy import 防环）注册；conversation_handler._j98_ratio_hook
  触发（J35 后、parse 前）；working_memory.get_attr_value 只读便捷（已并入 working_memory.py）。

施工：2026-08-29 AgentTeams J98 t2（impl-engineer）；备份 .bak_比例_20260829。
自测：python j98_ratio_schema.py（RED→GREEN 冒烟：6.67/5/need_info/密度20/unit_mismatch）。
"""

import logging
import re
from fractions import Fraction
from typing import Optional

log = logging.getLogger("j98_ratio")

# =====================================================================
# 数据表（表驱动、可审计；改表即改行为，反假绿）
# =====================================================================

RATIO_REL = "ratio_scale"                    # J98 关系类型：被缩放实体→基准实体 / 属性↔倍数

# 触发构式（语义标签注释；实际匹配由 _detect 正则完成，不在此表写 if-else 直答）
RATIO_PATTERNS = {
    "P1": "X(的)(属性)是Y(的)N倍",            # target = N × base（唯一无歧义）
    "P2": "X比Y(更)(快|慢|高|低|大|小|多|少|远|近)N倍",   # 口语口径 N×；增量标记才 N+1（见下）
    "P3": "如果X是Y的N倍(,|，)?那…",          # 条件式：后续句决定问什么/给什么
    "P4": "N倍于X",                          # 句主语=target
}

# 属性词表（显式属性抽取；"体重"归一为质量域）
ATTRIBUTE_WORDS = ["速度", "密度", "质量", "距离", "时间", "高度", "大小", "数量",
                   "体积", "重量"]

# 形容词 → 属性
_ADJ_ATTR = {
    "快": "速度", "慢": "速度",
    "高": "高度", "低": "高度",
    "大": "大小", "小": "大小",
    "多": "数量", "少": "数量",
    "远": "距离", "近": "距离",
}

# 增量标记：命中的构式按"提高/增加/快了N倍"= N+1（K12 语义）；空 = 口语 N×（默认）
INCREMENT_MARKERS = ("提高", "增加", "提升", "增长", "快了", "多了")

# 物理公式表：目标量 → (运算, 输入a, 输入b)。目标值 = ratio × 基准值 为顶层同维缩放。
FORMULAS = {
    "速度": ("div", "距离", "时间"),          # 速度 = 距离 ÷ 时间
    "时间": ("div", "距离", "速度"),          # 时间 = 距离 ÷ 速度
    "距离": ("mul", "速度", "时间"),          # 距离 = 速度 × 时间
    "质量": ("mul", "密度", "体积"),          # 质量 = 密度 × 体积
    "密度": ("div", "质量", "体积"),          # 密度 = 质量 ÷ 体积
    "体积": ("div", "质量", "密度"),          # 体积 = 质量 ÷ 密度
}

# 属性 → 物理维度
ATTR_DIM = {
    "距离": "length", "时间": "time", "速度": "speed",
    "质量": "mass", "体积": "volume", "密度": "density",
}

# 单位系统表：维度 → {单位词: 相对 SI 基准的系数（Fraction 精确）}
# 未知单位/表外单位 → unit_mismatch（不猜换算因子；"码"故意未收录，对照设计 N2 负控）
UNITS = {
    "length": {
        "米": Fraction(1), "m": Fraction(1),
        "千米": Fraction(1000), "公里": Fraction(1000),
        "厘米": Fraction(1, 100), "毫米": Fraction(1, 1000),
        "英里": Fraction(1609344, 1000),
        "英尺": Fraction(3048, 10000),
        "里": Fraction(500),
    },
    "time": {
        "秒": Fraction(1), "s": Fraction(1),
        "毫秒": Fraction(1, 1000),
        "分钟": Fraction(60), "分": Fraction(60),
        "小时": Fraction(3600), "时": Fraction(3600),
        "天": Fraction(86400),
    },
    "speed": {
        "米/秒": Fraction(1), "m/s": Fraction(1),
        "千米/小时": Fraction(5, 18), "km/h": Fraction(5, 18),
        "米/分": Fraction(1, 60),
    },
    "mass": {
        "千克": Fraction(1), "公斤": Fraction(1), "kg": Fraction(1),
        "克": Fraction(1, 1000), "g": Fraction(1, 1000),
        "吨": Fraction(1000),
        "斤": Fraction(1, 2), "两": Fraction(1, 20),
    },
    "volume": {
        "立方米": Fraction(1), "m3": Fraction(1),
        "升": Fraction(1, 1000), "L": Fraction(1, 1000), "l": Fraction(1, 1000),
        "毫升": Fraction(1, 1000000), "ml": Fraction(1, 1000000),
        "立方厘米": Fraction(1, 1000000),
    },
    "density": {
        "千克/立方米": Fraction(1),
        "千克/升": Fraction(1000), "kg/L": Fraction(1000),
        "克/立方厘米": Fraction(1000), "g/cm3": Fraction(1000),
    },
}

# 渲染单位 → 中文；未知原样透出
UNIT_ZH = {
    "秒": "秒", "分钟": "分钟", "小时": "小时",
    "米": "米", "千米": "千米", "厘米": "厘米",
    "米/秒": "米/秒", "千米/小时": "千米/小时",
    "千克": "千克", "克": "克", "吨": "吨",
    "升": "升", "毫升": "毫升", "立方米": "立方米",
    "千克/升": "千克/升",
}

# 目标属性 → 期望输出单位（渲染语基；规范起点）
ATTR_DEFAULT_UNIT = {
    "时间": "秒", "距离": "米", "速度": "米/秒",
    "质量": "千克", "体积": "升", "密度": "千克/升",
}

# 中文数字（比例因子解析；本模块独立实现，不 import J96）
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


# =====================================================================
# 进程内单位注册表（(entity, attribute) → 单位词；不入 J95 槽，防污染槽位语义）
# =====================================================================
_unit_registry: dict = {}


def register_unit(entity: str, attribute: str, unit: str) -> None:
    """登记实体属性单位（J98 进程内；J95 槽位本身不带单位，单位语义在此）。"""
    _unit_registry[(entity, attribute)] = unit


def get_unit(entity: str, attribute: str) -> Optional[str]:
    return _unit_registry.get((entity, attribute))


# =====================================================================
# 触发层：比例构式 → 结构化意图
# =====================================================================

# P1：X(的)(属性)是Y(的)N倍 —— "狗速度是猫1.5倍" / "狗的速度是猫的1.5倍" / "狗是猫的1.5倍"
_RE_P1 = re.compile(
    r"(?P<target>[\u4e00-\u9fff]+?)(?:的)?(?P<attr>速度|密度|质量|距离|时间|体积|重量"
    r"|高度|大小|数量)?是(?P<base>[\u4e00-\u9fff]+?)(?:的)?"
    r"(?P<ratio>\d+(?:\.\d+)?|[一二两三四五六七八九十半]+)倍"
)

# P2：X比Y(更)?(快|慢|…)N倍 —— "狗比猫快2倍"
_RE_P2 = re.compile(
    r"(?P<target>[\u4e00-\u9fff]+?)比(?P<base>[\u4e00-\u9fff]+?)(?:更)?"
    r"(?P<adj>快|慢|高|低|大|小|多|少|远|近)"
    r"(?P<ratio>\d+(?:\.\d+)?|[一二两三四五六七八九十半]+)倍"
)

# P4：N倍于X —— "狗的速度1.5倍于猫"
_RE_P4 = re.compile(
    r"(?P<target>[\u4e00-\u9fff]+?)(?:的)?(?P<attr>速度|密度|质量|距离|时间|体积|重量"
    r"|高度|大小|数量)?"
    r"(?P<ratio>\d+(?:\.\d+)?|[一二两三四五六七八九十半]+)倍于(?P<base>[\u4e00-\u9fff]+)"
)

# 同句基准事实：X跑{距离}{单位}用{时间}{单位}（"猫跑100米用10秒"；
# 单位用宽泛词捕获——未知单位（"猫跑100码用10秒"）→ unit_mismatch 不猜换算因子）
_RE_RUN_FACT = re.compile(
    r"(?P<ent>[\u4e00-\u9fff]+?)(?:跑|走)(?P<d>\d+(?:\.\d+)?)"
    r"(?P<du>[^\s\d用要花，,。？?]{1,4})(?:用|要|花)(?P<t>\d+(?:\.\d+)?)"
    r"(?P<tu>[^\s\d，,。？?]{1,3})"
)
# 同句基准事实紧凑形：X{距离}{单位}{时间}{单位}（"猫100米10秒"）
_RE_COMPACT_FACT = re.compile(
    r"(?P<ent>[\u4e00-\u9fff]+?)(?P<d>\d+(?:\.\d+)?)(?P<du>[^\s\d，,。？?]{1,4})"
    r"(?P<t>\d+(?:\.\d+)?)(?P<tu>[^\s\d，,。？?]{1,3})"
)
# 单位词表（直接属性/问句事实共用；长词在前防前缀误吞）
_UNIT_ALT = (r"千克/升|kg/L|米/秒|m/s|千米/小时|km/h|立方米|立方厘米|"
             r"千克|公斤|克|吨|斤|两|毫升|升|L|l|千米|公里|厘米|毫米|米|"
             r"小时|分钟|分|秒")

# 同句基准事实直接形：X的?{属性}是{数值}{单位}（"猫密度是1kg/L"）
_RE_ATTR_FACT = re.compile(
    r"(?P<ent>[\u4e00-\u9fff]+?)的?(?:"
    r"速度|密度|质量|距离|时间|体积|重量|高度|大小|数量)是"
    r"(?P<v>\d+(?:\.\d+)?)(?P<unit>" + _UNIT_ALT + r")"
)
# 目标实体/基准实体属性事实紧凑形：X{属性}{数值}{单位}（"狗体积10L"）
_RE_ATTR_FACT2 = re.compile(
    r"(?P<ent>[\u4e00-\u9fff]+?)的?(?:"
    r"体积|距离|时间|速度|密度|质量)(?P<v>\d+(?:\.\d+)?)(?P<unit>" + _UNIT_ALT + r")"
)
# 目标问句：X{距离}{单位}要(多久|多长时间|几秒|多少秒)（"狗跑100米要多久"）
_RE_ASK_RUN = re.compile(
    r"(?:那)?(?P<ent>[\u4e00-\u9fff]+?)(?:跑|走)(?P<d>\d+(?:\.\d+)?)"
    r"(?P<du>千米|公里|米|厘米)(?:要|用|花)(?P<ask>多久|多长时间|几秒|多少秒)"
)
# 目标问句：X的?{属性}是(多少|几)（"狗的质量是多少"）
_RE_ASK_ATTR = re.compile(
    r"(?:那)?(?P<ent>[\u4e00-\u9fff]+?)的?(?:"
    r"速度|密度|质量|距离|时间|体积|重量|高度|大小|数量)是?(?P<ask>多少|几)"
)
# 目标追问：X?呢（"那狗呢"；attribute 继承意图属性域）
_RE_ASK_FOLLOWUP = re.compile(r"(?:那)?(?P<ent>[\u4e00-\u9fff]+?)呢")


def _cn_run_to_int(run: str) -> Optional[int]:
    """中文小整数（一…九/十/十一…九十九/一百…）；比例因子语境够用。
    标准位权算法（与 arithmetic_parser._cn_run_to_int 思路同构，独立实现）。"""
    if not run:
        return None
    total = 0
    section = 0                    # 当前小节累计（"二十三"→23）
    for ch in run:
        d = _CN_DIGITS.get(ch)
        if d is None:
            return None
        if d == 10:                # 十：前无导数=10（"十"），有则乘（"二十"）
            total += section * 10 if section else 10
            section = 0
        elif d == 100:             # 百
            total += (section or 1) * 100
            section = 0
        else:
            section = section * 10 + d
            if section >= 100:
                total += section
                section = 0
    return total + section


def _cn_dec_to_fraction(run: str) -> Fraction:
    """中文小数位串 → Fraction（"五"→5/10；"五五"→55/100）。"""
    total = Fraction(0)
    place = Fraction(1, 10)
    for ch in run:
        d = _CN_DIGITS.get(ch)
        if d is None or d >= 10:
            break
        total += Fraction(d) * place
        place /= 10
    return total


def _parse_ratio(token: str) -> Optional[Fraction]:
    """比例因子解析：小数（"1.5"→3/2）、整数（"2"→2）、中文（"二/两/半/一点五"）。
    非法（0、负数、"几倍"、"很多倍"）→ None（need_info，不猜）。"""
    if not token:
        return None
    token = token.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        try:
            r = Fraction(token)
        except Exception:
            return None
        return r if r > 0 else None
    if "点" in token:                      # "一点五" → 1.5
        left, _, right = token.partition("点")
        li = _cn_run_to_int(left)
        if li is None or not right:
            return None
        total = Fraction(li) + _cn_dec_to_fraction(right)
        return total if total > 0 else None
    if token == "半":
        return Fraction(1, 2)
    r = _cn_run_to_int(token)
    if r is None or r <= 0:
        return None
    return Fraction(r)


def detect_ratio(text: str) -> Optional[dict]:
    """比例句 → 结构化意图 {type, base_entity, target_entity, ratio, attribute, ...}。
    非比例句（无 倍/无数值/无数式）→ None（放行原管线，不抢 J95/J96）。"""
    if not text or not text.strip():
        return None
    body = text
    if body.startswith("如果"):            # P3：剥离"如果"，主句走 P1/P2，后续"那…"为问句
        body = body[len("如果"):].lstrip("，, ")
    m = _RE_P1.search(body)
    matched = "P1"
    if m is None:
        m = _RE_P2.search(body)
        matched = "P2"
    if m is None:
        m = _RE_P4.search(body)
        matched = "P4"
    if m is None:
        return None

    ratio = _parse_ratio(m.group("ratio") or "")
    if ratio is None:
        return None                        # 倍数缺失/非法 → 留给原管线/J95（J98 不抢）

    attribute = None
    if matched == "P2":
        attribute = _ADJ_ATTR.get(m.group("adj"))
    else:
        attribute = m.group("attr") or None

    intent = {
        "type": "ratio_query",
        "base_entity": m.group("base"),
        "target_entity": m.group("target"),
        "ratio": ratio,
        "attribute": attribute,
        "source_text": text,
    }
    # 增量标记（P2 语境）：提高/增加/快了N倍 → N+1（K12 语义，表驱动可审计）
    if matched == "P2" and any(kw in text for kw in INCREMENT_MARKERS):
        intent["ratio"] = ratio + 1
    # 同句基准事实 / 目标问句抽取（解析器经 consume 从 context 消费）
    intent["base_fact"] = _extract_base_fact(text, intent["base_entity"])
    intent["target_ask"] = _extract_target_ask(text, intent)
    return intent


def _unit_to_attr(unit: str) -> str:
    """单位 → 属性域（"kg/L"→密度；"米/秒"→速度；"千克"→质量；"升"→体积…）。"""
    for attr, dim in ATTR_DIM.items():
        if unit in UNITS.get(dim, {}):
            return attr
    if "/" in unit:
        if any(k in unit for k in ("千克", "kg", "克", "g")):
            return "密度"
        return "速度"
    return None


def _extract_base_fact(text: str, base_entity: str) -> Optional[dict]:
    """同句基准事实 → {"entity","pairs":[{quantity,value,unit}...]} 或
    {"entity","attribute","value","unit"}（直接属性基准）；无 → None。"""
    for r in _RE_RUN_FACT.finditer(text):
        if r.group("ent") == base_entity:
            return {"entity": base_entity,
                    "pairs": [
                        {"quantity": "距离", "value": Fraction(r.group("d")),
                         "unit": r.group("du")},
                        {"quantity": "时间", "value": Fraction(r.group("t")),
                         "unit": r.group("tu")},
                    ]}
    for r in _RE_COMPACT_FACT.finditer(text):
        if r.group("ent") == base_entity:
            return {"entity": base_entity,
                    "pairs": [
                        {"quantity": "距离", "value": Fraction(r.group("d")),
                         "unit": r.group("du")},
                        {"quantity": "时间", "value": Fraction(r.group("t")),
                         "unit": r.group("tu")},
                    ]}
    for r in _RE_ATTR_FACT.finditer(text):
        if r.group("ent") == base_entity:
            attr = _unit_to_attr(r.group("unit"))
            return {"entity": base_entity, "attribute": attr,
                    "value": Fraction(r.group("v")), "unit": r.group("unit")}
    for r in _RE_ATTR_FACT2.finditer(text):
        if r.group("ent") == base_entity:
            attr = _unit_to_attr(r.group("unit"))
            return {"entity": base_entity, "attribute": attr,
                    "value": Fraction(r.group("v")), "unit": r.group("unit")}
    return None


def _extract_target_ask(text: str, intent: dict) -> Optional[dict]:
    """目标问句 → {"attribute", "pairs":[{"quantity","value","unit"}...]}；无 → None
    （缺省=求 target 的 attribute 值 = N × base）。
    目标实体属性事实（"狗体积10L"）并入 pairs——密度复用问"质量"时体积正是公式输入。"""
    tgt = intent["target_entity"]

    def _tgt_facts():
        out = []
        for fr in _RE_ATTR_FACT2.finditer(text):
            if fr.group("ent") == tgt:
                q = _unit_to_attr(fr.group("unit"))
                if q:
                    out.append({"quantity": q, "value": Fraction(fr.group("v")),
                                "unit": fr.group("unit")})
        return out

    for r in _RE_ASK_RUN.finditer(text):
        if r.group("ent") == tgt:
            attr = "时间" if r.group("ask") in ("多久", "多长时间", "几秒", "多少秒") \
                else intent.get("attribute")
            pairs = [{"quantity": "距离", "value": Fraction(r.group("d")),
                      "unit": r.group("du")}]
            pairs += [f for f in _tgt_facts() if f["quantity"] != "距离"]
            return {"attribute": attr, "pairs": pairs}
    for r in _RE_ASK_ATTR.finditer(text):
        if r.group("ent") == tgt:
            attr = _ask_attr_from_text(r.group(0))
            return {"attribute": attr, "pairs": _tgt_facts()}
    for r in _RE_ASK_FOLLOWUP.finditer(text):
        if r.group("ent") == tgt:
            return {"attribute": intent.get("attribute"), "pairs": _tgt_facts()}
    facts = _tgt_facts()
    if facts:
        return {"attribute": None, "pairs": facts}
    return None


def _ask_attr_from_text(snippet: str) -> Optional[str]:
    for w in ATTRIBUTE_WORDS:
        if w in snippet:
            return "质量" if w == "重量" else w
    return None


# =====================================================================
# J95 工作记忆句柄（lazy 注入防环；基准槽读取 + 派生写回）
# =====================================================================
_RATIO_WM = None


def set_ratio_wm(wm) -> None:
    """J98：注入共享 J95 工作记忆（None=禁用）。"""
    global _RATIO_WM
    _RATIO_WM = wm


def get_ratio_wm():
    return _RATIO_WM


# =====================================================================
# 图式层：ratio_query 内建种子图式（确定性构造，schema_persist round-trip 全等）
# =====================================================================

def build_ratio_query_schema():
    """确定性构造（timestamp=0.0 / evidence 全 0；同 J94/J96 种子约束）。"""
    from schema_lib import Schema, DOMAIN_UNIVERSAL
    return Schema(
        schema_id="ratio_query",
        slots={
            "target_entity": {"type": "entity", "cardinality": "single",
                              "desc": "被缩放实体（X是Y的N倍 中的 X）"},
            "base_entity": {"type": "entity", "cardinality": "single",
                            "desc": "基准实体（X是Y的N倍 中的 Y）"},
            "ratio": {"type": "number", "cardinality": "single",
                      "desc": "比例因子 N（精确有理数；小数/中文数字已归一）"},
            "attribute": {"type": "attribute", "cardinality": "single",
                          "desc": "被缩放属性维度（速度/密度/质量/…；跨域通用）"},
        },
        relations=[(RATIO_REL, "target_entity", "base_entity"),
                   (RATIO_REL, "attribute", "ratio")],
        invariants=[
            "比例因子缺失或基准属性缺失 → need_info，绝不猜默认值",
            "目标值 = 比例因子 × 基准值（确定性代数）；结果唯一权威在 resolved",
            "单位维不一致/未知单位 → unit_mismatch，绝不静默换算",
            "整数精确步复用 J96 结算（route_for→symbolic_math/model:internal）；"
            "J96 整数域外的非整数步用 Fraction 精确有理结算（route=schema:rational）",
            "渲染层只格式化不重算（对齐 J96 同款不变量）",
        ],
        dynamics=[
            "触发模式表→{type:ratio_query,...}→读基准属性（同句/J95/L3）→应用比例因子"
            "→物理量纲算式构建（速度=距离/时间、质量=密度×体积）→单位一致性校验"
            "→输出 {expr, unit}→计算层（J96 整数步 + Fraction 有理步）→渲染层输出",
        ],
        domain=DOMAIN_UNIVERSAL,
        labels={"zh": "比例换算（X是Y的N倍 → 目标值=N×基准值）",
                "en": "ratio scaling"},
        timestamp=0.0,
        c_schema=0.9,
        status="active",
        learner_version="",
    )


# =====================================================================
# 计算层：J96 复用（整数步 route_for 门控；非整除步 Fraction 有理兜底）
# =====================================================================

def _arith_schema():
    """ARITHMETIC_OP 图式引用（route_for 门控数据源；lazy import 防环）。"""
    from schema_lib import BUILTIN_SCHEMAS
    for s in BUILTIN_SCHEMAS:
        if s.schema_id == "arithmetic_op":
            return s
    return None


def _resolve_int_step(op: str, a: int, b: int) -> tuple:
    """单步结算：route_for 门控 → tool:symbolic_math / model:internal；
    J96 显式 non_integer_division → Fraction 精确有理结算。
    返回 (value, route)；异常/除零 → (None, error)。"""
    from schema_lib import route_for, internal_add
    schema = _arith_schema()
    if schema is None:
        return None, "missing_arithmetic_schema"
    route = route_for(schema, op, a, b)
    if route == "model:internal":
        if op != "add":
            return None, "internal_route_invalid_op"
        return internal_add(a, b), route
    try:
        from tool_bus import _symbolic_math
        res = _symbolic_math({"op": op, "a": int(a), "b": int(b)})
    except Exception as e:
        return None, f"tool_error:{e}"
    if res.get("error") == "non_integer_division":
        return Fraction(a, b), "schema:rational"     # J96 整数域外 → J98 有理兜底
    if res.get("error"):
        return None, res["error"]
    return res.get("result"), "tool:symbolic_math"


# =====================================================================
# 解析器：七步流水（trigger→base→ask→expr→units→compute→render 的语义层）
# =====================================================================

def resolve_ratio(situation, schema, mapping) -> dict:
    """ratio_scale 解析器（SUPERLATIVE_RESOLVERS 注册；schema 驱动 dispatch）。
    完整语义数据（intent/base_fact/target_ask）在 situation.context（同 J96 steps 模式）。"""
    ctx = situation.context or {}
    intent = ctx.get("intent") or {}
    text = ctx.get("source_text") or intent.get("source_text") or ""
    wm = get_ratio_wm()

    ratio = intent.get("ratio")
    if ratio is None:
        return {"kind": "ratio", "degraded": True,
                "need_info": "我还需要知道是多少倍才能算，不猜测。"}
    attribute = intent.get("attribute")
    ask_attr = (intent.get("target_ask") or {}).get("attribute")
    if attribute is None and ask_attr is None:
        return {"kind": "ratio", "degraded": True,
                "need_info": "需要知道是哪方面的比例（速度？密度？质量？），不猜测。"}

    # ── 步2：基准属性（同句 → J95 → L3(v1 缺省不启用) → need_info） ──
    base = _resolve_base(intent, text, wm)
    if base is None:
        attr_txt = attribute or ask_attr or "相应属性"
        return {"kind": "ratio", "degraded": True,
                "need_info": f"我还需要知道{intent.get('base_entity', '基准')}的"
                             f"{attr_txt}或相关数据才能算，不猜测。"}
    if base.get("unit_mismatch"):
        return {"kind": "ratio", "degraded": True, "unit_mismatch": base["unit_mismatch"]}

    # ── 步3：目标问句（缺省 → target 的 attribute 值 = N×base） ──
    ask = intent.get("target_ask") or {}
    target_attr = ask.get("attribute") or attribute
    if target_attr != attribute and target_attr not in FORMULAS:
        return {"kind": "ratio", "degraded": True,
                "need_info": f"需要{target_attr}自己的基准，从{attribute}推不出"
                             f"{target_attr}，不猜测。"}

    # ── 步4+5：量纲算式构建 + 单位一致性校验（FORMULAS/UNITS 表驱动） ──
    built = _build_expr(intent, base, ask, target_attr, attribute)
    if built is None:
        return {"kind": "ratio", "degraded": True,
                "need_info": f"缺少计算{target_attr}所需的输入"
                             f"（距离/速度/密度/体积），不猜测。"}
    un = _check_units(built)
    if un is not None:
        return {"kind": "ratio", "degraded": True, "unit_mismatch": un}

    # ── 步6：计算（J96 整数步 + Fraction 有理步；全程无 float 误差） ──
    computed = _compute(built, ratio)
    if computed is None:
        return {"kind": "ratio", "degraded": True,
                "need_info": "这个换算我暂时算不了（计算失败），不输出猜测结果。"}

    # 派生事实写回 J95（source="derive" 走既有审计链；供 J94/J97/后续轮复用）
    try:
        if wm is not None:
            tgt = intent.get("target_entity")
            if tgt and attribute:
                unit = base.get("unit") or ATTR_DEFAULT_UNIT.get(attribute)
                wm.put_slot(tgt, attribute, computed["scaled_value"],
                            source="derive",
                            evidence_text=f"{tgt}的{attribute}是{intent.get('base_entity')}"
                                          f"的{ratio}倍（派生 {computed['scaled_value']} "
                                          f"{unit or ''}）")
                if unit:
                    register_unit(tgt, attribute, unit)
    except Exception as e:
        log.warning(f"J98 派生写回 J95: {e}")

    return {"kind": "ratio", "degraded": False,
            "base_entity": intent.get("base_entity"),
            "target_entity": intent.get("target_entity"),
            "ratio": str(ratio),
            "attribute": attribute,
            "base_value": base.get("value"),
            "base_unit": base.get("unit"),
            "expr": computed["expr"],
            "unit": computed["unit"],
            "result": computed["result"],
            "steps": computed["steps"]}


def _resolve_base(intent: dict, text: str, wm) -> Optional[dict]:
    """基准属性解析（确定性优先级：同句 → J95 槽位 → None=need_info）。
    同句距离+时间 → 派生速度（公式 速度=距离÷时间，整数步入 J96）；同句直接属性
    → 直接用；J95 槽（get_attr_value）→ 数值+单位（单位取 J98 注册表/原文兜底）。
    未知单位（表外）→ {"unit_mismatch": 文本}（不猜换算因子）。"""
    base_entity = intent.get("base_entity")
    attribute = intent.get("attribute")
    bf = intent.get("base_fact") or _extract_base_fact(text, base_entity)
    if bf is not None:
        if bf.get("attribute") is not None:
            unit = bf.get("unit")
            if unit not in (UNITS.get(ATTR_DIM.get(bf.get("attribute"))) or {}):
                return {"unit_mismatch": f"单位无法换算（{unit}→{bf.get('attribute')}），"
                                         f"不猜测。"}
            return {"value": bf["value"], "unit": bf.get("unit"),
                    "attr": bf.get("attribute"),
                    "steps": [],
                    "source": "same_sentence"}
        pairs = {p["quantity"]: p for p in (bf.get("pairs") or [])}
        if "距离" in pairs and "时间" in pairs:      # 派生速度 = 距离÷时间
            d, t = pairs["距离"], pairs["时间"]
            if d["unit"] not in UNITS["length"]:
                return {"unit_mismatch": f"单位无法换算（{d['unit']}→距离），不猜测。"}
            if t["unit"] not in UNITS["time"]:
                return {"unit_mismatch": f"单位无法换算（{t['unit']}→时间），不猜测。"}
            if d["unit"] != "米" or t["unit"] != "秒":
                # 同维可换算：统一到 SI（米/秒）再派生（Fraction 精确）
                d_si = d["value"] * UNITS["length"][d["unit"]]
                t_si = t["value"] * UNITS["time"][t["unit"]]
                if d_si.denominator != 1 or t_si.denominator != 1:
                    speed = d_si / t_si
                    return {"value": speed, "unit": "米/秒", "attr": "速度",
                            "steps": [], "source": "derived_si"}
                d_int, t_int = int(d_si), int(t_si)
                val, route = _resolve_int_step("div", d_int, t_int)
                if val is None:
                    return None
                if attribute != "速度":
                    return None
                return {"value": int(val), "unit": "米/秒", "attr": "速度",
                        "steps": [{"op": "div", "a": d_int, "b": t_int,
                                   "result": int(val), "route": route}],
                        "source": "derived"}
            val, route = _resolve_int_step("div", int(d["value"]), int(t["value"]))
            if val is None:
                return None
            if attribute != "速度":
                return None
            return {"value": int(val), "unit": "米/秒", "attr": "速度",
                    "steps": [{"op": "div", "a": int(d["value"]), "b": int(t["value"]),
                               "result": int(val), "route": route}],
                    "source": "derived"}
        return None
    if wm is not None and hasattr(wm, "get_attr_value"):
        info = wm.get_attr_value(base_entity, attribute)
        if info is not None and info.get("value") is not None:
            unit = get_unit(base_entity, attribute)
            if unit is None and info.get("value_raw"):
                for dim, table in UNITS.items():
                    for word in table:
                        if str(word) in str(info["value_raw"]):
                            unit = word
                            break
                    if unit:
                        break
            if unit is None:
                return None              # 槽值不带单位 → 无法量纲校验 → need_info（不猜）
            return {"value": info["value"], "unit": unit, "attr": attribute,
                    "steps": [], "source": "j95_slot"}
    return None


def _build_expr(intent: dict, base: dict, ask: dict,
                target_attr: str, base_attr: str) -> Optional[dict]:
    """量纲算式构建：目标属性 → FORMULAS 表选公式 → 输入由 base/ask/同句事实供给。
    返回 {"inputs":[(quantity, value, unit)...], "op", "target_attr", "ratio",
    "scaled_value", "unit", "result_expr"}；缺输入 → None（need_info）。"""
    ratio = intent["ratio"]
    scaled = ratio * base["value"]                       # 同维缩放（精确有理）
    pool = {base_attr: (scaled, base.get("unit"))}
    for p in (ask.get("pairs") or []):
        pool[p["quantity"]] = (p["value"], p["unit"])
    if target_attr == base_attr:                          # 直接问 target 的属性值
        return {"op": "scale",
                "inputs": [(base_attr, base["value"], base.get("unit"))],
                "target_attr": target_attr, "ratio": ratio,
                "scaled_value": scaled,
                "result_expr": f"{ratio} × {base['value']}",
                "unit": ATTR_DEFAULT_UNIT.get(target_attr, base.get("unit"))}
    formula = FORMULAS.get(target_attr)
    if formula is None:
        return None
    op, in_a, in_b = formula
    inputs = []
    for q in (in_a, in_b):
        if q in pool:
            inputs.append((q, pool[q][0], pool[q][1]))
        else:
            return None
    expr = f"{inputs[0][1]} {_op_sym(op)} ({ratio} × {base['value']}{base.get('unit') or ''})"
    return {"op": op, "inputs": inputs, "target_attr": target_attr, "ratio": ratio,
            "scaled_value": scaled, "unit": ATTR_DEFAULT_UNIT.get(target_attr),
            "result_expr": expr}


def _op_sym(op: str) -> str:
    return {"mul": "×", "div": "÷"}.get(op, op)


def _check_units(built: dict) -> Optional[str]:
    """逐步单位代数：输入单位归一 SI 系数；公式维性复合 == 目标维；未知单位/跨维 → 文本。"""
    if built.get("op") == "scale":
        return None                                        # 同维缩放不改变维度
    op = built["op"]
    qa, qb = built["inputs"][0][0], built["inputs"][1][0]
    da, db = ATTR_DIM.get(qa), ATTR_DIM.get(qb)
    target_dim = ATTR_DIM.get(built["target_attr"])
    for q, _v, unit in built["inputs"]:
        table = UNITS.get(ATTR_DIM.get(q)) or {}
        if q not in ATTR_DIM or unit not in table:
            return f"单位无法换算（{unit}→{q}），不猜测。"
    if da is None or db is None or target_dim is None:
        return "单位维性不符，不猜测。"
    if op == "mul" and {da, db} == {"density", "volume"} and target_dim == "mass":
        return None
    if op == "mul" and {da, db} == {"speed", "time"} and target_dim == "length":
        return None
    if op == "div" and da == "length" and db == "time" and target_dim == "speed":
        return None
    if op == "div" and da == "length" and db == "speed" and target_dim == "time":
        return None
    if op == "div" and da == "mass" and db == "volume" and target_dim == "density":
        return None
    if op == "div" and da == "mass" and db == "density" and target_dim == "volume":
        return None
    return f"单位维性不符（{qa}×{qb} ≠ {built['target_attr']}），不猜测。"


def _to_si(quantity: str, value, unit: str):
    """数值对 → SI 基准值（Fraction 精确；表外单位已在 _check_units 拒绝）。"""
    table = UNITS.get(ATTR_DIM.get(quantity)) or {}
    factor = table.get(unit)
    if factor is None:
        return None
    return value * factor


def _compute(built: dict, ratio) -> Optional[dict]:
    """按 built 执行：scale（N×base）或公式（a op b）。整步尽量走 J96；非整除步 Fraction。"""
    wm = get_ratio_wm()
    steps = []
    out_attr_dim = ATTR_DIM.get(built["target_attr"])
    out_table = UNITS.get(out_attr_dim) or {}
    out_factor = out_table.get(built["unit"], Fraction(1))

    if built.get("op") == "scale":
        base_val = built["inputs"][0][1]
        if not isinstance(base_val, int):
            if isinstance(base_val, Fraction) and base_val.denominator == 1:
                base_val = int(base_val)
            else:
                return None
        p, q = ratio.numerator, ratio.denominator
        v = base_val
        if p != 1:
            v2, r2 = _resolve_int_step("mul", v, p)
            if v2 is None:
                return None
            steps.append({"op": "mul", "a": v, "b": p, "result": v2, "route": r2})
            v = v2
        if q != 1:
            v3, r3 = _resolve_int_step("div", int(v), q)
            if v3 is None:
                return None
            steps.append({"op": "div", "a": int(v), "b": q, "result": v3, "route": r3})
            v = v3
        result = Fraction(v) if isinstance(v, int) else Fraction(v)
        return {"expr": built["result_expr"], "unit": built["unit"],
                "result": result, "steps": steps, "scaled_value": result}

    op = built["op"]
    (qa, va, ua), (qb, vb, ub) = built["inputs"]
    sa, sb = _to_si(qa, va, ua), _to_si(qb, vb, ub)
    if sa is None or sb is None:
        return None
    if sa.denominator == 1 and sb.denominator == 1:
        val, route = _resolve_int_step(op, int(sa), int(sb))   # J96 结算（整数域）
        if val is None:
            return None                                          # 除零等显式错误
    else:
        val = Fraction(sa * sb) if op == "mul" else Fraction(sa) / Fraction(sb)
        route = "schema:rational"
    out_value = val / out_factor if isinstance(val, Fraction) else \
        Fraction(val) / out_factor
    steps.append({"op": op, "a": int(sa) if sa.denominator == 1 else sa,
                  "b": int(sb) if sb.denominator == 1 else sb,
                  "result": out_value, "route": route})
    if wm is not None:
        try:
            wm.cache_math_intermediate(
                "r1", int(out_value) if out_value.denominator == 1 else float(out_value),
                source_text=built.get("result_expr"), route=route)
        except Exception:
            pass
    return {"expr": built.get("result_expr"), "unit": built["unit"],
            "result": out_value, "steps": steps,
            "scaled_value": built.get("scaled_value")}


# =====================================================================
# 渲染层（语言基座）：数值 + 单位 → 自然语言；need_info/unit_mismatch → 明示不猜
# =====================================================================

def render_ratio(resolved: dict) -> str:
    """渲染只格式化不重算：result 唯一权威来自计算层（Fraction），渲染层不得重算。"""
    if resolved.get("need_info"):
        return resolved["need_info"]
    if resolved.get("unit_mismatch"):
        return resolved["unit_mismatch"]
    if resolved.get("degraded"):
        return f"这个换算我暂时算不了（{resolved.get('reason', 'unknown')}），不输出猜测结果。"
    unit_zh = UNIT_ZH.get(resolved.get("unit"), resolved.get("unit"))
    r = resolved.get("result")
    if r is None:
        return "这个换算我暂时算不了，不输出猜测结果。"
    if r.denominator == 1:
        return f"{r.numerator}{unit_zh}"                    # "5秒" / "20千克"
    value = round(float(r), 2)
    return f"约{value:.2f}{unit_zh}"                        # "约6.67秒"


def build_ratio_situation(text: str, intent: dict):
    """触发命中后构造 Situation（对齐 ratio_query 图式=1.0；同 J94/J96 情境同构）。"""
    from schema_lib import make_situation
    ratio_str = str(intent["ratio"]) if not isinstance(intent["ratio"], str) \
        else intent["ratio"]
    entities = [
        {"id": f"ent:{intent['target_entity']}", "type": "entity",
         "properties": {"entity": intent["target_entity"]}},
        {"id": f"ent:{intent['base_entity']}", "type": "entity",
         "properties": {"entity": intent["base_entity"]}},
        {"id": f"ratio:{ratio_str}", "type": "number",
         "properties": {"ratio": ratio_str}},
    ]
    relations = [(RATIO_REL, f"ent:{intent['target_entity']}",
                  f"ent:{intent['base_entity']}")]
    if intent.get("attribute"):
        entities.append({"id": f"attr:{intent['attribute']}", "type": "attribute",
                         "properties": {"attribute": intent["attribute"]}})
        relations.append((RATIO_REL, f"attr:{intent['attribute']}",
                          f"ratio:{ratio_str}"))
    return make_situation(entities, relations,
                          context={"intent": intent, "source_text": text})


# =====================================================================
# 自检（RED→GREEN 冒烟：6.67/5/need_info/密度20/unit_mismatch）
# =====================================================================

def _self_test() -> bool:
    _P, _F = [0], [0]

    def check(name, cond):
        if cond:
            _P[0] += 1
            print(f"  [OK] {name}")
        else:
            _F[0] += 1
            print(f"  [FAIL] {name}")

    print("=" * 60)
    print("J98 比例换算图式 — 自检（RED→GREEN）")

    # 触发层
    it = detect_ratio("狗速度是猫1.5倍，猫100米10秒，狗跑100米要多久？")
    check("P1 触发 → ratio=3/2", it is not None and it["ratio"] == Fraction(3, 2)
          and it["base_entity"] == "猫" and it["target_entity"] == "狗")
    check("P1 属性=速度", it is not None and it["attribute"] == "速度")
    it2 = detect_ratio("狗比猫快2倍，猫跑100米用10秒，狗跑100米要多长时间？")
    check("P2 触发 ratio=2", it2 is not None and it2["ratio"] == 2
          and it2["attribute"] == "速度")
    it3 = detect_ratio("如果狗速度是猫的1.5倍，那狗跑100米要多久？")
    check("P3 触发", it3 is not None and it3["ratio"] == Fraction(3, 2))
    it4 = detect_ratio("狗的速度1.5倍于猫")
    check("P4 触发", it4 is not None and it4["ratio"] == Fraction(3, 2)
          and it4["target_entity"] == "狗" and it4["base_entity"] == "猫")
    check("非比例句放行（狗比猫快）", detect_ratio("狗比猫快，猫比兔快") is None)
    check("非比例句放行（谁最快）", detect_ratio("谁最快") is None)
    check("非比例句放行（23加45）", detect_ratio("23加45") is None)
    check("倍数非法 0倍 → None", detect_ratio("狗是猫的0倍") is None)

    # 端到端（真实 SchemaConsumer 消费路径）
    import working_memory as wm_mod
    wm = wm_mod.WorkingMemory()
    set_ratio_wm(wm)

    def run(text):
        from schema_consumer import SchemaConsumer
        import schema_lib as SL
        cons = SchemaConsumer(schema_lib=SL.SchemaLib(), experience_index=None)
        intent = detect_ratio(text)
        if intent is None:
            return None
        sit = build_ratio_situation(text, intent)
        res = cons.consume(situation=sit)
        hits = res.get("hits") or []
        for h in hits:
            if h.get("schema_id") == "ratio_query" and h.get("resolved") is not None:
                return render_ratio(h["resolved"])
        return None

    r1 = run("狗速度是猫1.5倍，猫100米10秒，狗跑100米要多久？")
    check("验收① 约6.67秒", r1 == "约6.67秒")
    r2 = run("狗比猫快2倍，猫跑100米用10秒，狗跑100米要多长时间？")
    check("验收② 5秒", r2 == "5秒")
    r3 = run("狗速度是猫的1.5倍")
    check("验收③ need_info（无数字）", r3 is not None and "需要" in r3
          and not any(ch.isdigit() for ch in r3))
    r4 = run("狗的密度是猫的2倍，猫密度是1kg/L，狗体积10L，狗的质量是多少？")
    check("验收④ 密度复用 → 20千克", r4 == "20千克")
    r5 = run("狗速度是猫的1.5倍，猫跑100码用10秒，狗跑100米要多久？")
    check("负控N2 单位无法换算（码）→ unit_mismatch", r5 is not None
          and "不猜测" in r5 and "单位" in r5)
    set_ratio_wm(None)
    print("-" * 60)
    print(f"结果: {_P[0]} 通过 / {_F[0]} 失败")
    return _F[0] == 0


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = _self_test()
    sys.exit(0 if ok else 1)