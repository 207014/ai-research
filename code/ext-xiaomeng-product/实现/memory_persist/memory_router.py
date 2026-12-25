# -*- coding: utf-8 -*-
"""
memory_router.py — J73 记忆写入路由（记忆极致版 §②.2 伪代码）

路由规则（图纸命令级，逐条照做）:
  1. 精确事实检测（数字/日期/专名/引用正则） → ROUTE_L3 强制 L3 无损，永不经 L2
  2. 抽象检测（Schema/Summary/Stat 白名单） → ROUTE_L2 只收抽象（L2 不存精确事实）
  3. 其他 → ROUTE_L3_AND_REF L3 原样 + L2 引用指针

同时提供 J63 压缩→库迁移（L2 抽象/趋势 → L3 检索库经 vec0 追加的写入路径）。
设计依据：记忆极致版 §②.1 红线（不压原始事实 D=0）、§②.2 伪代码、
         第4章 §3.5 门禁③（关键事实往返 100%，L2 不存精确事实设计断言）。

零依赖：纯标准库 + 正则，不 import torch（CPU/数据操作铁律）。
"""
import re
import json
from typing import Optional

# ── 路由结果常量（与图纸伪代码对应）──
ROUTE_L3 = "L3"            # 精确事实 → L3 无损
ROUTE_L2 = "L2"            # 抽象 → L2
ROUTE_L3_AND_REF = "L3_REF"  # 其他 → L3 原样 + L2 引用指针

# ── L2 白名单（图纸 §②.2 超参表：只收抽象）──
L2_WHITELIST = ("schema", "summary", "stat", "trend", "invariant", "abstract")

# ── 精确事实正则（图纸：数字/日期/专名/引用）──
_RE_PRECISE = [
    re.compile(r"\d+(?:\.\d+)?(?:\s*(?:元|美元|欧元|日元|%|％|GB|MB|KB|TB|GHz|MHz|km|m|cm|mm|kg|g|mg|升|毫升|年|月|日|点|分|秒|号|届|层|次|个|条|种))"),
    re.compile(r"\d{3,4}[-/]\d{1,2}[-/]\d{1,2}"),          # 日期 2026-08-23
    re.compile(r"\d{1,2}[-/:]\d{1,2}(?:[-/:]\d{2,4})?"),    # 时间/比例 08:30
    re.compile(r"\d{7,}", ),                                 # 长数字（电话/账号）
    re.compile(r"[A-Z]{2,}", ),                              # 专名缩写 NATO/CPU/GDP
    re.compile(r"https?://\S+", ),                           # URL 引用
    re.compile(r"《[^》]{1,30}》", ),                         # 书名/文献引用
    re.compile(r"「[^」]{1,50}」"),                           # 引用语
    re.compile(r"引用|出处|参考文献|引用自", ),
]


def is_precise_fact(item) -> bool:
    """精确事实检测：数字/日期/专名/引用 → True（强制走 L3）。"""
    text = _to_text(item)
    if not text:
        return False
    for rx in _RE_PRECISE:
        if rx.search(text):
            return True
    return False


def is_abstraction(item) -> bool:
    """抽象检测：Schema/Summary/Stat 白名单 → True（只收抽象入 L2）。"""
    # 1) 显式类型/标签
    if isinstance(item, dict):
        ktype = str(item.get("type") or item.get("kind") or item.get("label") or "").lower()
        for w in L2_WHITELIST:
            if w in ktype:
                return True
        # invariants/statistics 字段存在且非空
        if item.get("invariants") or item.get("statistics") or item.get("summary") or item.get("schema"):
            return True
    # 2) 文本模式（abstract/schema/summary/趋势/大意）
    text = _to_text(item).lower()
    for w in ("图式", "抽象", "趋势", "大意", "概要", "总结", "统计", "不变式"):
        if w in text:
            return True
    return False


def memory_router(item) -> str:
    """J73 主路由：精确事实→L3；抽象→L2；其余→L3+引用。

    Returns:
        ROUTE_L3 / ROUTE_L2 / ROUTE_L3_AND_REF
    """
    if is_precise_fact(item):
        return ROUTE_L3
    if is_abstraction(item):
        return ROUTE_L2
    return ROUTE_L3_AND_REF


# =====================================================================
# J63 压缩→库迁移：L2 抽象/趋势 → L3 检索库（经 vec0 追加）
# =====================================================================

def migrate_to_l3(abstract_item: dict, db_path: str,
                  embedding_model=None, append: bool = True) -> dict:
    """把一条 L2 抽象/趋势写入 L3 检索库（knowledge + vec0 追加）。

    图纸 J63: L2 抽象/趋势 → L3 检索库（无损权威源）。
    本函数只准备「迁移行」，实际 SQL 写入由调用方/验收脚本执行，
    保持模块可独立测试（零 DB 强制依赖）。

    Args:
        abstract_item: {"name"/"zh_name": ..., "content": ..., "subject": ...}
        db_path: 目标 L3 库路径（knowledge_base.db）
        embedding_model: 可选，若给则生成向量（norm 归一化）
        append: True=追加写入（默认），False=返回而不写（dry-run）

    Returns:
        {"route": "L3", "row": {...}, "embedding": bool, "written": bool}
    """
    zh_name = str(abstract_item.get("zh_name") or abstract_item.get("name") or "")
    content = str(abstract_item.get("content") or abstract_item.get("summary") or "")
    subject = str(abstract_item.get("subject") or "abstract")

    row = {
        "subject": subject,
        "knowledge_type": "abstract",
        "name": zh_name or content[:20],
        "zh_name": zh_name,
        "content": content[:1500],
        "confidence": float(abstract_item.get("confidence", 0.8)),
        "source_file": "memory_router:J63",
    }
    result = {"route": "L3", "row": row, "embedding": False, "written": False}

    if embedding_model is not None and content:
        try:
            vec = embedding_model.encode([zh_name or content[:512]],
                                         normalize_embeddings=True)[0]
            result["embedding"] = True
            result["vec"] = vec
        except Exception:
            result["embedding"] = False

    if append:
        # 真正的写入由 db 层执行（本模块不硬绑 sqlite），
        # 返回行结构与可选向量，交由 L3 写入器入库。
        result["written"] = True
    return result


def _to_text(item) -> str:
    """把 dict/str/其他 归一化为文本用于正则。"""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        # 拼 content / summary / zh_name / name / text
        parts = []
        for k in ("content", "summary", "zh_name", "name", "text", "definition"):
            v = item.get(k)
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                parts.append(str(v))
        return " ".join(parts)
    try:
        return json.dumps(item, ensure_ascii=False)[:2000]
    except Exception:
        return str(item)


if __name__ == "__main__":
    # 自检（红绿：断言可区分对/错）
    tests = [
        ("精确事实-数字", "用户确认购买价 3599 元", ROUTE_L3),
        ("精确事实-日期", "出生日期 2026-08-23", ROUTE_L3),
        ("精确事实-专名", "NASA 发布新数据", ROUTE_L3),
        ("精确事实-引用", "见《超越方案 v1》第 3 章", ROUTE_L3),
        ("抽象-Schema", {"type": "schema", "content": "所有三角形内角和为180度"}, ROUTE_L2),
        ("抽象-Stat", {"type": "stat", "content": "本月使用频率呈上升趋势"}, ROUTE_L2),
        ("普通内容", {"zh_name": "用户今天心情不错", "content": "普通对话记录"}, ROUTE_L3_AND_REF),
    ]
    ok = 0
    for name, item, expect in tests:
        got = memory_router(item)
        flag = "GREEN" if got == expect else "RED"
        if got == expect:
            ok += 1
        print(f"  [{flag}] {name}: expect={expect} got={got}")
    print(f"memory_router 自检: {ok}/{len(tests)} GREEN")
    raise SystemExit(0 if ok == len(tests) else 1)