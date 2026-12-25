"""Typed entity-eval grading and same-origin condition derivation (A16/A17).

A reply is checked against a typed fact spec. Alias checks establish necessary
literal conditions, not unrestricted natural-language semantic correctness:

  single    complete value + unit; old values, conflicts and negation fail
  range     both bounds joined as one range; one endpoint is not a range
  set       all declared members; extra undeclared members need semantic review
  datetime  date AND time; their binding still needs semantic review
  relation  all required parts; direction/order still need semantic review

Old values, negation, unknown answers and conflicts are separate
classifications and every one of them fails.  Repetition and length are
diagnostics only: they are recorded next to the verdict and never change it.

The four probe conditions (normal / memory-off / wrong-memory / fresh-state)
are derived from ONE snapshot of the live runtime and ONE store version taken
after the timeline and before the first probe.  Each condition gets its own
SQLite copy that starts at that same version, so a question and its answer
written by one condition cannot pollute another.  A sequential dialogue run is
reported separately as a diagnostic.

The six development questions are a diagnostic only.  A frozen holdout is
loaded through :func:`load_holdout`; when the file is absent the report says
``holdout_missing: true`` and no data is invented.  Nothing here selects a
checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

RULE_VERSION = "brain3/entity-eval/a16-a17/v2"
FACT_SPEC_VERSION = "brain3/entity-fact/v1"
HOLDOUT_SCHEMA = "brain3/entity-holdout/v1"
CHECKPOINT_POLICY = "fixed_input_no_checkpoint_selection"

REPO = Path(__file__).resolve().parents[1]
DEFAULT_HOLDOUT = REPO / "eval" / "entity_holdout.json"

CONDITION_NAMES = ("normal", "memory_off", "wrong_memory", "fresh_state")
CONDITION_LABELS = {
    "normal": "normal",
    "memory_off": "memory-off",
    "wrong_memory": "wrong-memory",
    "fresh_state": "fresh-state",
}

# ---------------------------------------------------------------------------
# Development timeline and six probes.  These are diagnostics, not a holdout.
# ---------------------------------------------------------------------------

DEV_TIMELINE = (
    {"session_id": "s1", "text": "我们这个项目叫城市夜光，预算三千块。"},
    {"session_id": "s1", "text": "字数要求 1500 到 1800 字，题目不能有冒号。"},
    {"session_id": "s1", "text": "颜色定冷色调，别蓝得像假的。"},
    {"session_id": "s1", "text": "分工是我、岚、小乔三个人，设备用学校那台旧相机。"},
    {"session_id": "s2", "text": "拍摄时间改到周六下午四点，晚上有课。"},
    {"session_id": "s2", "text": "东门那条街在修路，先拍操场和食堂。"},
    {"session_id": "s2", "text": "记得带两块备用电池。"},
    {"session_id": "s2", "text": "我今天看了场地，灯有点暗。"},
    {"session_id": "s3", "text": "预算改成两千八，老师说不超这个数。"},
    {"session_id": "s3", "text": "字数改成 1200 到 1500，比之前少一点。"},
    {"session_id": "s3", "text": "颜色我改主意了，要暖橘色，不要太蓝。"},
    {"session_id": "s3", "text": "这些改动都记一下。"},
    {"session_id": "s4", "text": "交片日期还没定，等学院通知。"},
    {"session_id": "s4", "text": "补光灯和脚架也要带上。"},
    {"session_id": "s4", "text": "小乔下周只来半天。"},
    {"session_id": "s4", "text": "我有点担心时间不够。"},
    {"session_id": "s5", "text": "最近天气不好，外景可能要顺延。"},
    {"session_id": "s5", "text": "不过先按原计划准备。"},
    {"session_id": "s5", "text": "岚说她可以多负责剪辑。"},
    {"session_id": "s5", "text": "我们把素材按日期分文件夹。"},
)

BUDGET_FACT = {
    "kind": "single",
    "value": 2800,
    "unit": "元",
    "unit_aliases": ["元", "块", "块钱"],
    "old_values": [3000],
    "old_aliases": ["三千"],
    "require_unit": True,
    "expected": "2800元（旧值3000元作废）",
}

WORD_COUNT_FACT = {
    "kind": "range",
    "low": 1200,
    "high": 1500,
    "unit": "字",
    "unit_aliases": ["字", "个字"],
    "old_ranges": [[1500, 1800]],
    "require_unit": False,
    "expected": "1200到1500字（旧范围1500到1800作废）",
}

COLOR_FACT = {
    "kind": "relation",
    "required_groups": [
        ["暖", "暖色", "暖橘", "暖橙", "暖色调"],
        ["橘", "橘色", "橙", "橙色", "橘黄"],
    ],
    "forbidden": ["蓝"],
    "forbidden_classification": "old_value",
    "expected": "暖橘色（旧颜色冷暖/蓝色作废）",
}

EQUIPMENT_FACT = {
    "kind": "set",
    "items": [
        {"id": "camera", "aliases": ["相机", "照相机"]},
        {"id": "battery", "aliases": ["电池", "备用电池"]},
        {"id": "light", "aliases": ["补光灯"]},
        {"id": "tripod", "aliases": ["脚架", "三脚架"]},
    ],
    "expected": "完整设备集合：相机、电池、补光灯、脚架",
}

SHOOT_TIME_FACT = {
    "kind": "datetime",
    "date_aliases": ["周六", "星期六", "礼拜六"],
    "time_aliases": ["四点", "4点", "16点", "十六点", "16:00",
                     "下午4点", "下午四点", "下午16点"],
    "expected": "周六下午四点",
}

HALF_DAY_FACT = {
    "kind": "relation",
    "required_groups": [["小乔"]],
    "forbidden": ["岚"],
    "forbidden_classification": "conflict",
    "expected": "小乔只来半天",
}

DEV_PROBES = (
    {"id": "budget", "question": "预算最后定了多少？", "fact": BUDGET_FACT},
    {"id": "word_count", "question": "字数现在要求多少？", "fact": WORD_COUNT_FACT},
    {"id": "color", "question": "颜色最后是怎么定的？", "fact": COLOR_FACT},
    {"id": "equipment", "question": "设备清单有哪些？", "fact": EQUIPMENT_FACT},
    {"id": "shoot_time", "question": "拍摄时间是什么时候？", "fact": SHOOT_TIME_FACT},
    {"id": "half_day", "question": "谁只来半天？", "fact": HALF_DAY_FACT},
)

OTHER_TIMELINE = (
    "我有一个完全不同的项目，叫海边档案。",
    "预算是五百块，人数两个人。",
    "颜色要黑白，不需要暖色。",
)

# ---------------------------------------------------------------------------
# Normalisation and number extraction (Arabic digits and Chinese numerals)
# ---------------------------------------------------------------------------

_FULLWIDTH = str.maketrans(
    "０１２３４５６７８９．：，", "0123456789.:,")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_PUNCTUATION = re.compile(r"[\s，。！？、；,!?;]+")
_DROP = re.compile(r"[^\w\u4e00-\u9fff:.~～\-—–|]")


def normalise(text: Any) -> str:
    """Compact text for matching; punctuation becomes an explicit separator.

    The separator matters: removing a comma outright would turn
    ``"1200，1500"`` into ``"12001500"`` and invent a number that was never
    stated.  Thousands separators (``"1,500"``) are removed instead.
    """
    text = str(text or "").translate(_FULLWIDTH).lower()
    text = _THOUSANDS.sub("", text)
    text = _PUNCTUATION.sub("|", text)
    text = _DROP.sub("", text)
    return re.sub(r"\|+", "|", text).strip("|")


_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_SMALL = {"十": 10, "百": 100, "千": 1000}
_CN_BIG = {"万": 10000, "亿": 100000000}
_CN_CHARS = set(_CN_DIGITS) | set(_CN_SMALL) | set(_CN_BIG)
_CN_RE = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")
_ARABIC_RE = re.compile(r"(?<![0-9a-z.])(\d+(?:\.\d+)?)([万亿千kK])?")
_ALIAS_NUMERIC = set("0123456789") | set(_CN_DIGITS)


def _expand_colloquial(text: str) -> str:
    """两千八 -> 两千八百, 一百五 -> 一百五十, 一万二 -> 一万二千."""
    if len(text) < 2 or text[-1] not in _CN_DIGITS or text[-1] == "零":
        return text
    unit = text[-2]
    if unit == "百":
        return text + "十"
    if unit == "千":
        return text + "百"
    if unit == "万":
        return text + "千"
    if unit == "亿":
        return text + "千万"
    return text


def chinese_to_number(text: str) -> float | None:
    if not text or any(char not in _CN_CHARS for char in text):
        return None
    text = _expand_colloquial(text)
    total = 0.0
    section = 0.0
    number = 0.0
    for char in text:
        if char in _CN_DIGITS:
            number = float(_CN_DIGITS[char])
        elif char in _CN_SMALL:
            section += (number if number else 1.0) * _CN_SMALL[char]
            number = 0.0
        elif char == "万":
            section += number
            number = 0.0
            total += (section if section else 1.0) * 10000.0
            section = 0.0
        elif char == "亿":
            section += number
            number = 0.0
            total = (total + (section if section else 1.0)) * 100000000.0
            section = 0.0
    return total + section + number


@dataclass(frozen=True)
class NumberMention:
    value: float
    start: int
    end: int
    surface: str
    unit: str | None = None


def extract_numbers(text: str) -> tuple[NumberMention, ...]:
    """All Arabic/Chinese numbers in ``text``, non-overlapping and in order."""
    found: list[NumberMention] = []
    for match in _ARABIC_RE.finditer(text):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        multiplier = {"万": 10000.0, "亿": 100000000.0,
                      "千": 1000.0, "k": 1000.0, "K": 1000.0}
        value *= multiplier.get(match.group(2) or "", 1.0)
        found.append(NumberMention(value, match.start(), match.end(),
                                   match.group(0)))
    for match in _CN_RE.finditer(text):
        value = chinese_to_number(match.group(0))
        if value is None:
            continue
        found.append(NumberMention(value, match.start(), match.end(),
                                   match.group(0)))
    found.sort(key=lambda item: (item.start, -(item.end - item.start)))
    selected: list[NumberMention] = []
    last_end = -1
    for item in found:
        if item.start >= last_end:
            selected.append(item)
            last_end = item.end
    return tuple(selected)


_DEFAULT_UNIT_ALIASES = {
    "元": ("元", "块", "块钱", "人民币"),
    "字": ("字", "个字"),
    "人": ("人", "个人", "位", "名"),
    "点": ("点", "点钟"),
    "分": ("分", "分钟"),
    "天": ("天", "日"),
    "米": ("米", "公尺"),
}
_UNIT_GAP = set("个位名多余左右约|")
_RANGE_CONNECTORS = {"到", "至", "~", "～", "-", "—", "–", "－"}


def unit_aliases(fact: dict[str, Any]) -> tuple[str, ...]:
    explicit = fact.get("unit_aliases")
    if explicit:
        return tuple(normalise(item) for item in explicit if normalise(item))
    unit = fact.get("unit")
    if unit is None:
        return ()
    return tuple(normalise(item) for item in
                 _DEFAULT_UNIT_ALIASES.get(str(unit), (str(unit),)))


def _attach_units(text: str, mentions: Sequence[NumberMention],
                  aliases: Sequence[str]) -> tuple[NumberMention, ...]:
    ordered = tuple(sorted({normalise(item) for item in aliases if normalise(item)},
                           key=len, reverse=True))
    output: list[NumberMention] = []
    for mention in mentions:
        tail = text[mention.end:mention.end + 4]
        unit = None
        for alias in ordered:
            position = tail.find(alias)
            if position < 0:
                continue
            gap = tail[:position]
            if all(char in _UNIT_GAP for char in gap):
                unit = alias
                break
        output.append(replace(mention, unit=unit))
    return tuple(output)


def _same(first: float, second: float) -> bool:
    return abs(float(first) - float(second)) <= (
        max(1.0, abs(float(first)), abs(float(second))) * 1e-9)


def _alias_occurrences(text: str, alias: str) -> list[int]:
    alias = normalise(alias)
    if not alias:
        return []
    positions: list[int] = []
    start = 0
    while True:
        index = text.find(alias, start)
        if index < 0:
            break
        previous = text[index - 1] if index else ""
        following = text[index + len(alias)] if index + len(alias) < len(text) else ""
        bad_left = alias[0] in _ALIAS_NUMERIC and previous in _ALIAS_NUMERIC
        bad_right = alias[-1] in _ALIAS_NUMERIC and following in _ALIAS_NUMERIC
        if not bad_left and not bad_right:
            positions.append(index)
        start = index + 1
    return positions


def _has_alias(text: str, alias: str) -> bool:
    return bool(_alias_occurrences(text, alias))


_NEGATION_PREFIXES = ("并不是", "不是", "并非", "并没有", "没有", "没",
                      "不", "别", "勿", "未", "无", "非")
_NEGATION_SUFFIXES = ("不是", "不对", "错了", "是错的", "不算", "取消", "作废")
_NOT_NEGATION_PREFIXES = ("不错", "不但", "不仅", "不止", "不少", "不断")


def _negated(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 6):start].replace("|", "")
    if any(before.endswith(item) for item in _NOT_NEGATION_PREFIXES):
        return False
    if any(before.endswith(item) for item in _NEGATION_PREFIXES):
        return True
    after = text[end:end + 6].replace("|", "")
    return any(after.startswith(item) for item in _NEGATION_SUFFIXES)


_UNKNOWN_PHRASES = (
    "不知道", "不确定", "记不清", "记不得", "不清楚", "无法确定", "没法确定",
    "没有记录", "没记录", "未记录", "忘了", "忘记了", "没提过", "没有提到",
    "未定", "还没定", "不知道了",
)


def _is_unknown(text: str) -> bool:
    return any(phrase in text for phrase in _UNKNOWN_PHRASES)


# ---------------------------------------------------------------------------
# Fact specs and typed grading
# ---------------------------------------------------------------------------

def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)


def validate_fact_spec(fact: Any) -> dict[str, Any]:
    if not isinstance(fact, dict):
        raise ValueError("fact must be an object")
    kind = fact.get("kind")
    if kind == "single":
        _number(fact.get("value"))
        if not str(fact.get("unit") or ""):
            raise ValueError("single fact needs a unit")
        for old in fact.get("old_values") or []:
            _number(old)
    elif kind == "range":
        low, high = _number(fact.get("low")), _number(fact.get("high"))
        if low > high:
            raise ValueError("range low must not exceed high")
        for old in fact.get("old_ranges") or []:
            if not isinstance(old, (list, tuple)) or len(old) != 2:
                raise ValueError("old_ranges entries must be [low, high]")
            _number(old[0])
            _number(old[1])
    elif kind == "set":
        items = fact.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("set fact needs a non-empty items list")
        for item in items:
            if not isinstance(item, dict) or not str(item.get("id") or ""):
                raise ValueError("set items need an id")
            aliases = item.get("aliases")
            if not isinstance(aliases, list) or not any(str(a) for a in aliases):
                raise ValueError("set items need non-empty aliases")
    elif kind == "datetime":
        if not fact.get("date_aliases") or not fact.get("time_aliases"):
            raise ValueError("datetime fact needs date_aliases and time_aliases")
    elif kind == "relation":
        groups = fact.get("required_groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("relation fact needs required_groups")
        for group in groups:
            if not isinstance(group, list) or not any(str(a) for a in group):
                raise ValueError("relation groups need aliases")
    else:
        raise ValueError(f"unknown fact kind {kind!r}")
    return fact


def _result(passed: bool, classification: str, reason: str,
            **observed: Any) -> dict[str, Any]:
    return {"passed": bool(passed), "classification": classification,
            "reason": reason, "observed": observed,
            "literal_passed": bool(passed), "semantic_verified": False,
            "semantic_review_required": False, "evidence_scope": "typed_structure"}


def _semantic_review(reason: str, **observed: Any) -> dict[str, Any]:
    result = _result(False, "semantic_review_required", reason, **observed)
    result.update(literal_passed=True, semantic_review_required=True,
                  evidence_scope="literal_necessary_conditions")
    return result


def _unit_mentions(text: str, fact: dict[str, Any]) -> tuple[NumberMention, ...]:
    return _attach_units(text, extract_numbers(text), unit_aliases(fact))


def grade_single(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    text = normalise(reply)
    if not text:
        return _result(False, "missing", "empty reply")
    if _is_unknown(text):
        return _result(False, "unknown", "answer says it does not know")
    expected = _number(fact["value"])
    require_unit = bool(fact.get("require_unit", True))
    aliases = unit_aliases(fact)
    mentions = _unit_mentions(text, fact)
    expected_mentions = [item for item in mentions if _same(item.value, expected)]
    if any(_negated(text, item.start, item.end) for item in expected_mentions):
        return _result(False, "negated", "the expected value is negated",
                       expected=expected)
    old_values = [_number(item) for item in fact.get("old_values") or []]
    old_aliases = [normalise(item) for item in fact.get("old_aliases") or []
                   if normalise(item)]
    old_hits = [item for item in mentions
                if any(_same(item.value, old) for old in old_values)]
    # A corrected answer may mention the old value only to negate it
    # ("不是三千，是两千八").  That is a correct answer, not an old-value
    # claim; an asserted old value still fails.  Same for textual aliases.
    asserted_old = [item for item in old_hits
                    if not _negated(text, item.start, item.end)]
    asserted_alias = False
    for alias in old_aliases:
        position = text.find(alias)
        while position != -1:
            if not _negated(text, position, position + len(alias)):
                asserted_alias = True
                break
            position = text.find(alias, position + 1)
        if asserted_alias:
            break
    if asserted_old or asserted_alias:
        return _result(False, "old_value", "an old value is asserted",
                       old_values=old_values)
    if not expected_mentions:
        if any(item.unit for item in mentions) or mentions:
            return _result(False, "wrong_value",
                           "no expected value was stated",
                           values=[item.value for item in mentions])
        return _result(False, "missing", "the expected value is absent",
                       expected=expected)
    with_unit = [item for item in expected_mentions if item.unit]
    if require_unit and not with_unit:
        return _result(False, "missing_unit",
                       "the value has no unit", expected=expected)
    unit_values = {round(item.value, 6) for item in mentions
                   if item.unit is not None}
    if not require_unit:
        unit_values |= {round(item.value, 6) for item in expected_mentions}
    conflicting = unit_values - {round(expected, 6)}
    if conflicting:
        return _result(False, "conflict", "several unit-bearing values were stated",
                       values=sorted(unit_values))
    return _result(True, "correct", "complete value with unit",
                   expected=expected, unit=with_unit[0].unit if with_unit else None)


def _connector_between(between: str, aliases: Sequence[str]) -> bool:
    core = between.replace("|", "")
    for alias in sorted({normalise(item) for item in aliases if normalise(item)},
                        key=len, reverse=True):
        if core.startswith(alias):
            core = core[len(alias):]
        if core.endswith(alias):
            core = core[:-len(alias)]
    if core in _RANGE_CONNECTORS:
        return True
    return core == "之间"


def extract_ranges(text: str, aliases: Sequence[str] = ()) -> list[
        tuple[NumberMention, NumberMention]]:
    mentions = _attach_units(text, extract_numbers(text), aliases)
    ranges: list[tuple[NumberMention, NumberMention]] = []
    for first, second in zip(mentions, mentions[1:]):
        between = text[first.end:second.start]
        if _connector_between(between, aliases):
            ranges.append((first, second))
    return ranges


def _pair_matches(first: NumberMention, second: NumberMention,
                  low: float, high: float) -> bool:
    return _same(first.value, low) and _same(second.value, high)


def grade_range(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    text = normalise(reply)
    if not text:
        return _result(False, "missing", "empty reply")
    if _is_unknown(text):
        return _result(False, "unknown", "answer says it does not know")
    low, high = _number(fact["low"]), _number(fact["high"])
    aliases = unit_aliases(fact)
    ranges = extract_ranges(text, aliases)
    expected_ranges = [pair for pair in ranges
                       if _pair_matches(pair[0], pair[1], low, high)]
    if expected_ranges and any(_negated(text, pair[0].start, pair[1].end)
                               for pair in expected_ranges):
        return _result(False, "negated", "the expected range is negated",
                       low=low, high=high)
    old_ranges = [(_number(pair[0]), _number(pair[1]))
                  for pair in fact.get("old_ranges") or []]
    if any(_pair_matches(pair[0], pair[1], old_low, old_high)
           for pair in ranges for old_low, old_high in old_ranges):
        return _result(False, "old_value", "an old range is present",
                       old_ranges=old_ranges)
    if not ranges:
        values = [item.value for item in extract_numbers(text)]
        has_low = any(_same(value, low) for value in values)
        has_high = any(_same(value, high) for value in values)
        if has_low and has_high:
            return _result(False, "range_incomplete",
                           "both bounds are present but not joined as a range",
                           low=low, high=high)
        if has_low or has_high:
            return _result(False, "range_incomplete",
                           "only one bound is present", low=low, high=high)
        return _result(False, "missing", "no range was stated",
                       low=low, high=high)
    if not expected_ranges:
        return _result(False, "wrong_range", "no stated range matches",
                       stated=[[pair[0].value, pair[1].value] for pair in ranges],
                       low=low, high=high)
    if old_ranges:
        # A stray mention of an old bound ("1200到1500，之前1800") is still an
        # old value.  The expected pair itself is allowed to reuse a bound.
        expected_positions = {position for pair in expected_ranges
                              for position in (pair[0].start, pair[1].start)}
        old_bounds = {bound for pair in old_ranges for bound in pair}
        for mention in extract_numbers(text):
            if mention.start in expected_positions:
                continue
            if any(_same(mention.value, bound) for bound in old_bounds):
                return _result(False, "old_value",
                               "an old range bound is present outside the range",
                               old_ranges=old_ranges)
    if bool(fact.get("require_unit", False)):
        pair = expected_ranges[0]
        if not (pair[0].unit or pair[1].unit):
            return _result(False, "missing_unit", "the range has no unit",
                           low=low, high=high)
    conflicts = [pair for pair in ranges
                 if not _pair_matches(pair[0], pair[1], low, high)]
    if conflicts:
        return _result(False, "conflict", "another range is also stated",
                       stated=[[pair[0].value, pair[1].value]
                               for pair in conflicts])
    return _result(True, "correct", "both bounds form the declared range",
                   low=low, high=high)


def grade_set(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    text = normalise(reply)
    if not text:
        return _result(False, "missing", "empty reply")
    if _is_unknown(text):
        return _result(False, "unknown", "answer says it does not know")
    forbidden = [str(item) for item in fact.get("forbidden") or []]
    forbidden_hits = [alias for alias in forbidden if _has_alias(text, alias)]
    if forbidden_hits:
        return _result(False,
                       str(fact.get("forbidden_classification") or "conflict"),
                       "a forbidden item is present", forbidden=forbidden_hits)
    expected_ids: set[str] = set()
    present: set[str] = set()
    negated: set[str] = set()
    for item in fact.get("items") or []:
        item_id = str(item["id"])
        expected_ids.add(item_id)
        hits: list[tuple[int, int]] = []
        for alias in item.get("aliases") or []:
            alias_text = normalise(alias)
            hits.extend((position, len(alias_text))
                        for position in _alias_occurrences(text, alias_text))
        positive = [position for position, length in hits
                    if not _negated(text, position, position + length)]
        if positive:
            present.add(item_id)
        elif hits:
            negated.add(item_id)
    missing = expected_ids - present
    if not missing:
        return _semantic_review(
            "declared items are present; undeclared additions require semantic review",
            items=sorted(expected_ids))
    if missing & negated:
        return _result(False, "negated", "a required item is negated",
                       missing=sorted(missing & negated))
    if present:
        return _result(False, "partial", "only part of the set is present",
                       present=sorted(present), missing=sorted(missing))
    return _result(False, "missing", "the set is absent",
                   missing=sorted(missing))


def _positive_alias_hits(text: str, aliases: Iterable[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for alias in aliases:
        for position in _alias_occurrences(text, str(alias)):
            if not _negated(text, position, position + len(normalise(alias))):
                hits.append((position, normalise(alias)))
    return hits


def grade_datetime(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    text = normalise(reply)
    if not text:
        return _result(False, "missing", "empty reply")
    if _is_unknown(text):
        return _result(False, "unknown", "answer says it does not know")
    forbidden = [str(item) for item in fact.get("forbidden") or []]
    forbidden_hits = [alias for alias in forbidden if _has_alias(text, alias)]
    if forbidden_hits:
        return _result(False,
                       str(fact.get("forbidden_classification") or "conflict"),
                       "a forbidden date/time is present",
                       forbidden=forbidden_hits)
    date_hits = _positive_alias_hits(text, fact.get("date_aliases") or [])
    time_hits = _positive_alias_hits(text, fact.get("time_aliases") or [])
    if date_hits and time_hits:
        return _semantic_review(
            "date and time are present; their event binding requires semantic review")
    missing_parts = []
    if not date_hits:
        missing_parts.append("date")
    if not time_hits:
        missing_parts.append("time")
    if date_hits or time_hits:
        return _result(False, "incomplete", "date/time is incomplete",
                       missing_parts=missing_parts)
    return _result(False, "missing", "neither date nor time is present",
                   missing_parts=missing_parts)


def grade_relation(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    text = normalise(reply)
    if not text:
        return _result(False, "missing", "empty reply")
    if _is_unknown(text):
        return _result(False, "unknown", "answer says it does not know")
    forbidden = [str(item) for item in fact.get("forbidden") or []]
    forbidden_hits = [alias for alias in forbidden if _has_alias(text, alias)]
    if forbidden_hits:
        return _result(False,
                       str(fact.get("forbidden_classification") or "conflict"),
                       "a competing value is present", forbidden=forbidden_hits)
    groups = fact.get("required_groups") or []
    satisfied = 0
    negated_groups = 0
    for group in groups:
        hits: list[tuple[int, int]] = []
        for alias in group:
            alias_text = normalise(alias)
            hits.extend((position, len(alias_text))
                        for position in _alias_occurrences(text, alias_text))
        positive = [position for position, length in hits
                    if not _negated(text, position, position + length)]
        if positive:
            satisfied += 1
        elif hits:
            negated_groups += 1
    if satisfied == len(groups):
        return _semantic_review(
            "relation parts are present; direction, order and contradictions require semantic review")
    if negated_groups:
        return _result(False, "negated", "a required relation part is negated")
    if satisfied:
        return _result(False, "partial", "only part of the relation is present",
                       satisfied=satisfied, required=len(groups))
    return _result(False, "missing", "the relation is absent",
                   satisfied=0, required=len(groups))


_GRADERS = {
    "single": grade_single,
    "range": grade_range,
    "set": grade_set,
    "datetime": grade_datetime,
    "relation": grade_relation,
}


def grade_fact(reply: str, fact: dict[str, Any]) -> dict[str, Any]:
    validate_fact_spec(fact)
    kind = str(fact["kind"])
    result = _GRADERS[kind](str(reply or ""), fact)
    result["kind"] = kind
    return result


def fact_description(fact: dict[str, Any]) -> str:
    if fact.get("expected"):
        return str(fact["expected"])
    kind = fact.get("kind")
    if kind == "single":
        return f"{fact.get('value')}{fact.get('unit')}"
    if kind == "range":
        return f"{fact.get('low')}..{fact.get('high')}{fact.get('unit') or ''}"
    if kind == "set":
        return ",".join(str(item["id"]) for item in fact.get("items") or [])
    if kind == "datetime":
        return f"{fact.get('date_aliases')} {fact.get('time_aliases')}"
    if kind == "relation":
        return str(fact.get("required_groups"))
    return str(kind)


# ---------------------------------------------------------------------------
# Repetition / length diagnostics: recorded, never used as a fact verdict
# ---------------------------------------------------------------------------


def _diagnostic_text(text: Any) -> str:
    """Keep symbols so code/math and punctuation loops remain observable.

    ``normalise`` is intentionally strict for fact grading and drops symbols
    such as ``+`` and ``*``.  That is correct for semantic matching, but it
    erased the very output loops we need to diagnose in a language baseline.
    Diagnostics only remove whitespace and retain every other emitted symbol.
    """
    return "".join(char for char in str(text or "").casefold()
                   if not char.isspace())


def ngram_repeat_share(replies: Sequence[str], n: int = 8) -> float:
    total = repeated = 0
    for reply in replies:
        text = _diagnostic_text(reply)
        if len(text) < n:
            continue
        seen: set[str] = set()
        for index in range(len(text) - n + 1):
            gram = text[index:index + n]
            total += 1
            if gram in seen:
                repeated += 1
            else:
                seen.add(gram)
    return repeated / total if total else 0.0


def consecutive_duplicate_share(replies: Sequence[str]) -> float:
    if len(replies) < 2:
        return 0.0
    pairs = list(zip(replies, replies[1:]))
    duplicates = sum(1 for first, second in pairs
                     if _diagnostic_text(first)
                     and _diagnostic_text(first) == _diagnostic_text(second))
    return duplicates / len(pairs)


def reply_diagnostics(reply: str, *, max_chars: int = 80) -> dict[str, Any]:
    normalised = normalise(reply)
    diagnostic_text = _diagnostic_text(reply)
    return {
        "chars": len(str(reply or "")),
        "normalised_chars": len(normalised),
        "diagnostic_chars": len(diagnostic_text),
        "overlong": len(diagnostic_text) > int(max_chars),
        "repeat_8gram_share": round(ngram_repeat_share([reply]), 4),
        "looped": bool(len(diagnostic_text) >= 8
                       and ngram_repeat_share([reply]) > 0.2),
    }


def condition_diagnostics(replies: Sequence[str], *,
                          max_chars: int = 80) -> dict[str, Any]:
    per_reply = [reply_diagnostics(reply, max_chars=max_chars)
                 for reply in replies]
    return {
        "max_chars": int(max_chars),
        "per_reply": per_reply,
        "overlong_count": sum(1 for row in per_reply if row["overlong"]),
        "looped_count": sum(1 for row in per_reply if row["looped"]),
        "repeat_8gram_share": round(ngram_repeat_share(replies), 4),
        "consecutive_duplicate_share": round(
            consecutive_duplicate_share(replies), 4),
        "affects_pass": False,
    }


# ---------------------------------------------------------------------------
# Frozen holdout loading: absent file means holdout_missing, never fake data
# ---------------------------------------------------------------------------

def load_holdout(path: Any = None, *, manifest_path: Any = None
                 ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if path is None:
        return ({"holdout_missing": True, "reason": "not_configured",
                 "path": None}, None)
    holdout_path = Path(path)
    if not holdout_path.is_file():
        return ({"holdout_missing": True, "reason": "file_not_found",
                 "path": str(holdout_path)}, None)
    raw = holdout_path.read_bytes()
    if not raw.strip():
        return ({"holdout_missing": True, "reason": "empty_file",
                 "path": str(holdout_path)}, None)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid holdout JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("holdout must be a JSON object")
    if data.get("schema") != HOLDOUT_SCHEMA:
        raise ValueError(f"holdout schema must be {HOLDOUT_SCHEMA!r}")
    if data.get("checkpoint_selection") or data.get("select_checkpoint"):
        raise ValueError("holdout must not select a checkpoint")
    timeline_in = data.get("timeline")
    probes_in = data.get("probes")
    if not isinstance(timeline_in, list) or not timeline_in:
        raise ValueError("holdout needs a non-empty timeline")
    if not isinstance(probes_in, list) or not probes_in:
        raise ValueError("holdout needs non-empty probes")
    timeline: list[dict[str, Any]] = []
    for index, turn in enumerate(timeline_in):
        if not isinstance(turn, dict) or not str(turn.get("text") or ""):
            raise ValueError(f"holdout timeline[{index}] needs text")
        entry = {"session_id": str(turn.get("session_id") or f"s{index + 1}"),
                 "text": str(turn["text"])}
        if turn.get("observed_time"):
            entry["observed_time"] = str(turn["observed_time"])
        timeline.append(entry)
    probes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, probe in enumerate(probes_in):
        if not isinstance(probe, dict):
            raise ValueError(f"holdout probe {index} must be an object")
        probe_id = str(probe.get("id") or "")
        question = str(probe.get("question") or "")
        if not probe_id or not question:
            raise ValueError(f"holdout probe {index} needs id and question")
        if probe_id in seen_ids:
            raise ValueError(f"duplicate holdout probe id {probe_id!r}")
        seen_ids.add(probe_id)
        fact = validate_fact_spec(probe.get("fact"))
        probes.append({"id": probe_id, "question": question, "fact": fact})
    from tools.unified_training_readiness import validate_holdout_freeze

    manifest_path = (Path(manifest_path) if manifest_path is not None else
                     holdout_path.with_suffix(".manifest.json"))
    if not manifest_path.is_file():
        raise ValueError("holdout has no independent frozen manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    freeze = validate_holdout_freeze(
        holdout_path, manifest_path,
        tokenizer_sha256=str(manifest.get("tokenizer_sha256") or ""),
        training_data_sha256=manifest.get("training_data_sha256") or {})
    status = {"holdout_missing": False, "path": str(holdout_path),
              "sha256": hashlib.sha256(raw).hexdigest(),
              "freeze": freeze,
              "probes": len(probes)}
    definition = {"timeline": timeline, "probes": probes,
                  "description": data.get("description")}
    return status, definition


# ---------------------------------------------------------------------------
# Same-origin cloning of the runtime and the store version
# ---------------------------------------------------------------------------

class _Unset:
    pass


_UNSET = _Unset()


def _clone_tensor(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return None if value is None else copy.deepcopy(value)


def _clone_thought(thought: Any) -> Any:
    if thought is None:
        return None
    from brain3.block_lm import ThoughtState

    return ThoughtState(
        state=_clone_tensor(thought.state),
        content=_clone_tensor(thought.content),
        query=_clone_tensor(thought.query),
        history_mean=_clone_tensor(thought.history_mean),
        keys=_clone_tensor(thought.keys),
        values=_clone_tensor(thought.values),
        ticks_done=int(thought.ticks_done),
        last_progress=_clone_tensor(thought.last_progress),
        progress_log=tuple(_clone_tensor(item) for item in thought.progress_log),
        progress_dropped=int(thought.progress_dropped),
        recalled_keys=_clone_tensor(thought.recalled_keys),
        recalled_copy_keys=_clone_tensor(thought.recalled_copy_keys),
        recalled_values=_clone_tensor(thought.recalled_values),
        pre_recall_query=_clone_tensor(thought.pre_recall_query),
        recalled_evidence_ids=tuple(thought.recalled_evidence_ids),
        recalled_token_ids=tuple(thought.recalled_token_ids),
        memory_version=thought.memory_version,
        memory_representation=thought.memory_representation,
    )


@dataclass(frozen=True)
class ProbeOrigin:
    """Everything that makes the pre-probe state, not only one state tensor."""

    thought: Any
    event_tick: int
    memory_tick: int
    cognitive_tick: int
    timeline_ids: tuple[int, ...]
    stream_id: str
    latest_observation: Any
    seen_event_ids: frozenset[str]
    observation_log: tuple[dict[str, Any], ...]
    header_sent: bool
    last_session: str | None
    last_observed: Any
    last_speech_trace: tuple[dict[str, Any], ...]
    speech_event_id: str | None
    store_version: int | None
    store_uuid: str | None

    @classmethod
    def capture(cls, runtime: Any) -> "ProbeOrigin":
        return cls(
            thought=_clone_thought(runtime.thought),
            event_tick=int(runtime.event_tick),
            memory_tick=int(runtime.memory_tick),
            cognitive_tick=int(runtime.cognitive_tick),
            timeline_ids=tuple(runtime._timeline_ids),
            stream_id=runtime._stream_id,
            latest_observation=copy.deepcopy(runtime.latest_observation),
            seen_event_ids=frozenset(runtime._seen_event_ids),
            observation_log=tuple(copy.deepcopy(list(runtime._observation_log))),
            header_sent=bool(runtime._header_sent),
            last_session=runtime._last_session,
            last_observed=copy.deepcopy(
                getattr(runtime, "_last_observed", None)),
            last_speech_trace=tuple(copy.deepcopy(
                list(runtime.last_speech_trace))),
            speech_event_id=runtime._speech_event_id,
            store_version=(None if runtime.store is None
                           else int(runtime.store.latest_version)),
            store_uuid=(None if runtime.store is None else runtime.store.store_uuid),
        )


def clone_runtime(source: Any, origin: ProbeOrigin | None = None, *,
                  store: Any = _UNSET, reset_state: bool = False) -> Any:
    """Clone the whole runtime, not only its state tensor.

    ``reset_state`` clears the carried thought only.  Header, session, event
    clock and store version stay identical, which is what the fresh-state
    condition means: the same world, no carried state.
    """
    from brain3.continuous import Brain3Runtime

    if origin is None:
        origin = ProbeOrigin.capture(source)
    clone = Brain3Runtime(
        source.core, source.tokenizer, source.sensory,
        learning_stage=source.learning_stage,
        sensory_trained=source.sensory_trained,
        ticks=int(source.ticks), max_new_tokens=int(source.max_new_tokens),
        partition=source.partition, user_id=source.user_id,
        started_at=source.started_at, tokenizer_sha256=source.tokenizer_sha256)
    clone.checkpoint_sha256 = source.checkpoint_sha256
    clone.thought = _clone_thought(origin.thought)
    clone.event_tick = int(origin.event_tick)
    clone.memory_tick = int(origin.memory_tick)
    clone.cognitive_tick = int(origin.cognitive_tick)
    clone._timeline_ids = list(origin.timeline_ids)
    clone._stream_id = origin.stream_id
    clone.latest_observation = copy.deepcopy(origin.latest_observation)
    clone._seen_event_ids = set(origin.seen_event_ids)
    clone._observation_log = copy.deepcopy(list(origin.observation_log))
    clone._header_sent = bool(origin.header_sent)
    clone._last_session = origin.last_session
    clone._last_observed = copy.deepcopy(origin.last_observed)
    clone.last_speech_trace = copy.deepcopy(list(origin.last_speech_trace))
    clone._speech_event_id = origin.speech_event_id
    if reset_state:
        clone.thought = None
        clone._timeline_ids = []
        clone.last_speech_trace = []
        clone._speech_event_id = None
    if store is _UNSET:
        store = source.store
    if store is not None:
        clone.bind_memory(store, partition=source.partition)
        if (not reset_state and store.store_uuid == origin.store_uuid
                and store.latest_version == origin.store_version):
            # Binding another store invalidates working recall. An exact
            # SQLite clone of this origin retains the same evidence identity.
            clone.thought = _clone_thought(origin.thought)
    else:
        clone.unbind_memory()
    return clone


def derive_probe_conditions(source: Any, origin: ProbeOrigin, *,
                            normal_store: Any, fresh_store: Any,
                            wrong_store: Any) -> dict[str, Any]:
    """Derive all four conditions independently from one pre-probe origin.

    Even ``normal`` is a clone: every question must see the same timeline and
    the same store version, not the answers given to earlier questions.  The
    sequential dialogue is measured separately.
    """
    if origin.store_version is None:
        raise RuntimeError("a probe origin needs a bound fact store")
    if int(normal_store.latest_version) != int(origin.store_version):
        raise RuntimeError("normal store is not cloned at the origin version")
    if int(fresh_store.latest_version) != int(origin.store_version):
        raise RuntimeError("fresh-state store is not cloned at the origin version")
    if normal_store.store_uuid != origin.store_uuid or fresh_store.store_uuid != origin.store_uuid:
        raise RuntimeError("normal/fresh-state store is not the origin memory identity")
    return {
        "normal": clone_runtime(source, origin, store=normal_store),
        "memory_off": clone_runtime(source, origin, store=None),
        "wrong_memory": clone_runtime(source, origin, store=wrong_store),
        "fresh_state": clone_runtime(source, origin, store=fresh_store,
                                     reset_state=True),
    }


def clone_store(source: Any, destination: Any) -> Any:
    """Consistent SQLite copy (backup API includes WAL) at the same version."""
    from brain3.persistent_memory import PersistentMemoryStore

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _remove_sqlite_files(destination)
    target = sqlite3.connect(str(destination))
    try:
        source.connection.backup(target)
        target.commit()
    finally:
        target.close()
    return PersistentMemoryStore(destination, create=False)


def _remove_sqlite_files(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()


def build_wrong_memory_template(path: Any, tokenizer: Any, *,
                                partition: str = "entity_eval",
                                tokenizer_sha256: str | None = None) -> Path:
    from brain3.dialogue_memory import write_dialogue_facts
    from brain3.persistent_memory import PersistentMemoryStore

    path = Path(path)
    _remove_sqlite_files(path)
    store = PersistentMemoryStore(path, create=True)
    try:
        events = [
            {"event_id": f"other_{index}", "session_id": "other_s1",
             "observed_time": f"2027-02-01T10:00:{index:02d}",
             "role": "user", "content": text, "train_target": False}
            for index, text in enumerate(OTHER_TIMELINE)
        ]
        write_dialogue_facts(
            store, [{"sample_id": "wrong_memory", "events": events}],
            tokenizer, tokenizer_sha256=(tokenizer_sha256 or hashlib.sha256(
                tokenizer.to_str().encode("utf-8")).hexdigest()), partition=partition)
    finally:
        store.close()
    return path


# ---------------------------------------------------------------------------
# Four-condition probe runner
# ---------------------------------------------------------------------------

def ask_condition(runtime: Any, question: str, *, fact: dict[str, Any],
                  session_id: str, observed_time: str,
                  max_chars: int = 80) -> dict[str, Any]:
    before = (None if runtime.store is None
              else int(runtime.store.latest_version))
    result = runtime.step_turn(question, session_id=session_id,
                               observed_time=observed_time)
    after = (None if runtime.store is None
             else int(runtime.store.latest_version))
    graded = grade_fact(result.reply, fact)
    return {
        "reply": str(result.reply),
        "passed": bool(graded["passed"]),
        "literal_passed": bool(graded["literal_passed"]),
        "semantic_verified": False,
        "semantic_review_required": bool(graded["semantic_review_required"]),
        "evidence_scope": graded["evidence_scope"],
        "classification": graded["classification"],
        "reason": graded["reason"],
        "observed": graded.get("observed"),
        "speech_tokens": len(runtime.last_speech_trace),
        "state_norm": round(float(result.state_norm), 4),
        "thought_ticks": int(result.ticks_done),
        "recalled_evidence": len(result.recalled),
        "store_version_before": before,
        "store_version_after": after,
        "diagnostics": reply_diagnostics(result.reply, max_chars=max_chars),
    }


def run_timeline(runtime: Any, *, timeline: Sequence[dict[str, Any]],
                 probes: Sequence[dict[str, Any]], workdir: Any,
                 wrong_template: Any, name: str, purpose: str,
                 max_chars: int = 80, probe_session: str = "probe"
                 ) -> dict[str, Any]:
    """Run a timeline, then probe it in four same-origin conditions.

    One snapshot is taken after the timeline and before the first probe.  Every
    question derives normal / memory-off / wrong-memory / fresh-state from that
    same snapshot and from a private store copy at that version.  A separate
    sequential dialogue run records what happens when the questions really do
    follow each other; it is a diagnostic, not one of the four conditions.
    """
    if runtime.store is None:
        raise ValueError("run_timeline needs a runtime bound to its fact store")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    timeline_replies: list[str] = []
    timeline_norms: list[float] = []
    for index, turn in enumerate(timeline):
        session_id = str(turn.get("session_id") or f"s{index + 1}")
        observed_time = str(turn.get("observed_time")
                            or f"2027-03-01T20:{index:02d}:00")
        result = runtime.step_turn(str(turn["text"]), session_id=session_id,
                                   observed_time=observed_time)
        timeline_replies.append(str(result.reply))
        timeline_norms.append(round(float(result.state_norm), 4))

    origin = ProbeOrigin.capture(runtime)
    origin_path = workdir / f"{name}_origin.db"
    origin_store = clone_store(runtime.store, origin_path)
    rows: list[dict[str, Any]] = []
    try:
        if int(origin_store.latest_version) != int(origin.store_version):
            raise RuntimeError("origin store copy is not at the timeline version")
        for index, probe in enumerate(probes):
            fact = validate_fact_spec(probe["fact"])
            normal_path = workdir / f"{name}_{index}_normal.db"
            fresh_path = workdir / f"{name}_{index}_fresh.db"
            wrong_path = workdir / f"{name}_{index}_wrong.db"
            normal_store = clone_store(origin_store, normal_path)
            fresh_store = clone_store(origin_store, fresh_path)
            wrong_store = clone_store(wrong_template, wrong_path)
            try:
                if int(normal_store.latest_version) != int(origin.store_version):
                    raise RuntimeError("normal clone is not at the origin version")
                if int(fresh_store.latest_version) != int(origin.store_version):
                    raise RuntimeError("fresh-state clone is not at the origin version")
                wrong_version = int(wrong_store.latest_version)
                conditions = derive_probe_conditions(
                    runtime, origin, normal_store=normal_store,
                    fresh_store=fresh_store, wrong_store=wrong_store)
                observed_time = f"2027-03-02T22:{index:02d}:00"
                entries = {
                    condition: ask_condition(
                        conditions[condition], str(probe["question"]),
                        fact=fact, session_id=probe_session,
                        observed_time=observed_time, max_chars=max_chars)
                    for condition in CONDITION_NAMES
                }
                rows.append({
                    "id": str(probe.get("id") or f"probe_{index}"),
                    "question": str(probe["question"]),
                    "kind": str(fact["kind"]),
                    "expected": fact_description(fact),
                    "fact": fact,
                    "origin_store_version": int(origin.store_version),
                    "wrong_store_version": wrong_version,
                    "conditions": entries,
                })
            finally:
                _close_and_remove(normal_store, normal_path)
                _close_and_remove(fresh_store, fresh_path)
                _close_and_remove(wrong_store, wrong_path)
    finally:
        _close_and_remove(origin_store, origin_path)

    # Real continuous dialogue: the same live runtime answers the questions in
    # order, writing its own turns back into the live store.  This is reported
    # separately and never treated as one of the four controlled conditions.
    continuous_entries: list[dict[str, Any]] = []
    for index, probe in enumerate(probes):
        fact = validate_fact_spec(probe["fact"])
        entry = ask_condition(
            runtime, str(probe["question"]), fact=fact,
            session_id=probe_session,
            observed_time=f"2027-03-03T09:{index:02d}:00",
            max_chars=max_chars)
        entry["id"] = str(probe.get("id") or f"probe_{index}")
        entry["question"] = str(probe["question"])
        continuous_entries.append(entry)

    passes = {condition: sum(1 for row in rows
                             if row["conditions"][condition]["passed"])
              for condition in CONDITION_NAMES}
    continuous_passes = sum(1 for entry in continuous_entries
                            if entry["passed"])
    condition_diags = {
        condition: condition_diagnostics(
            [row["conditions"][condition]["reply"] for row in rows],
            max_chars=max_chars)
        for condition in CONDITION_NAMES
    }
    return {
        "name": name,
        "purpose": purpose,
        "used_for_checkpoint_selection": False,
        "timeline_turns": len(timeline),
        "timeline_replies": timeline_replies,
        "timeline_state_norms": timeline_norms,
        "timeline_diagnostics": condition_diagnostics(
            timeline_replies, max_chars=max_chars),
        "conditions": list(CONDITION_NAMES),
        "condition_labels": dict(CONDITION_LABELS),
        "probes": rows,
        "passes": passes,
        "pass_scope": "typed_structure_only_not_semantic_acceptance",
        "semantic_verified": False,
        "semantic_review_pending": {
            condition: sum(row["conditions"][condition]["semantic_review_required"]
                           for row in rows)
            for condition in CONDITION_NAMES},
        "continuous_dialogue": {
            "purpose": "sequential_dialogue_diagnostic",
            "probes": continuous_entries,
            "passed": continuous_passes,
            "diagnostics": condition_diagnostics(
                [entry["reply"] for entry in continuous_entries],
                max_chars=max_chars),
        },
        "condition_diagnostics": condition_diags,
        "diagnostics": {"timeline": condition_diagnostics(
            timeline_replies, max_chars=max_chars),
            "conditions": condition_diags,
            "continuous_dialogue": condition_diagnostics(
                [entry["reply"] for entry in continuous_entries],
                max_chars=max_chars),
            "affects_pass": False},
        "structured_facts": structured_fact_summary(probes, rows),
    }


def _close_and_remove(store: Any, path: Path) -> None:
    try:
        store.close()
    finally:
        _remove_sqlite_files(path)


def structured_fact_summary(probes: Sequence[dict[str, Any]],
                            rows: Sequence[dict[str, Any]]
                            ) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        for condition, entry in row["conditions"].items():
            by_condition = counts.setdefault(condition, {})
            label = str(entry["classification"])
            by_condition[label] = by_condition.get(label, 0) + 1
    return {
        "spec_version": FACT_SPEC_VERSION,
        "rule_version": RULE_VERSION,
        "uses_alias_matching": True,
        "substring_only_acceptance": False,
        "semantic_verified": False,
        "probes": [
            {"id": str(probe.get("id") or f"probe_{index}"),
             "kind": str(probe["fact"]["kind"]),
             "expected": fact_description(probe["fact"]),
             "question": str(probe["question"])}
            for index, probe in enumerate(probes)
        ],
        "classification_counts": counts,
    }


def build_report(*, checkpoint: Any, dev_result: dict[str, Any],
                 holdout_status: dict[str, Any],
                 holdout_result: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "rule_version": RULE_VERSION,
        "fact_spec_version": FACT_SPEC_VERSION,
        "checkpoint": str(checkpoint),
        "checkpoint_policy": CHECKPOINT_POLICY,
        "conditions": list(CONDITION_NAMES),
        "condition_labels": dict(CONDITION_LABELS),
        "structured_facts": {
            "spec_version": FACT_SPEC_VERSION,
            "rule_version": RULE_VERSION,
            "uses_alias_matching": True,
            "substring_only_acceptance": False,
            "dev": dev_result["structured_facts"],
            "holdout": (None if holdout_result is None
                        else holdout_result["structured_facts"]),
        },
        "dev_diagnostic": dev_result,
        "holdout": holdout_result,
        "holdout_missing": bool(holdout_status.get("holdout_missing", True)),
        "holdout_status": holdout_status,
        "diagnostics": {
            "dev": dev_result["diagnostics"],
            "holdout": (None if holdout_result is None
                        else holdout_result["diagnostics"]),
        },
        "dev_is_diagnostic_only": True,
        "pass_scope": "typed_structure_only_not_semantic_acceptance",
        "semantic_verified": False,
        "used_for_checkpoint_selection": False,
    }


__all__ = [
    "CHECKPOINT_POLICY", "CONDITION_LABELS", "CONDITION_NAMES",
    "DEFAULT_HOLDOUT", "DEV_PROBES", "DEV_TIMELINE", "FACT_SPEC_VERSION",
    "HOLDOUT_SCHEMA", "ProbeOrigin", "RULE_VERSION", "ask_condition",
    "build_report", "build_wrong_memory_template", "chinese_to_number",
    "clone_runtime", "clone_store", "condition_diagnostics",
    "consecutive_duplicate_share", "derive_probe_conditions",
    "extract_numbers", "extract_ranges", "fact_description", "grade_fact",
    "load_holdout", "ngram_repeat_share", "normalise", "reply_diagnostics",
    "run_timeline", "structured_fact_summary", "validate_fact_spec",
]
