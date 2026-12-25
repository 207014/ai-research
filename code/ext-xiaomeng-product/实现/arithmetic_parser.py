# -*- coding: utf-8 -*-
"""
arithmetic_parser.py — J96 语义解析层（自然语言 → 结构化 {op,a,b}/steps）

三层边界（数学工具化_设计_t1.md §3.2）：
  解析层：文本→{op,a,b}/steps（含歧义判定）。**不许算数值、不许输出结果文本**；
  计算层：JSON→数值（schema_lib.resolve_arithmetic + tool_bus，图式路由）；
  渲染层：数值+步骤→用户可见输出（schema_consumer._reply 模板）。

数据表驱动（OP_TABLE / QUERY_MARKERS / _NUM），非 if-else 直答；
解析失败/歧义 → 结构化 [ARITH_PARSE_ERR] 信号 → 调用方必须拒绝执行 + 澄清
（红线：不静默算错——旧 conversation_handler._try_math 对 "23−45+12" 静默算
add(45,12)=57、"3+4×2" 静默得 7，正是本层要消灭的静默错答面）。

v2 边界（J96 遗留修复 2026-08-29：中文数字归一）：
  - 中文数字 → 归一为阿拉伯数字再解析（"一百减37"→"100减37"→100−37=63；
    "五加三"→5+3=8；"二十三加四十五"→23+45）。支持 零〇一二两壹贰…拾佰仟万亿。
  - 无法转换的汉字（几/半/点/俩 等）→ 仍按 v1 拒绝（宁拒绝不猜）。
  - 中文负号（"负三加五"/"5减负3"）→ 同前导负号边界 unsupported/leading_negative_unsupported
    （v2 不转换负数；防 "-3+5" 被静默算成 "3+5"）。repair round 2 收窄：仅"负"
    后紧跟数字才判负数；"减负政策是什么"等无数值句保持 no_math 走正常对话。

v1 边界（拒绝而非猜测）：
  - 缺操作数（"7加"）→ ambiguous missing_operand:b
  - 混合优先级（"3加4乘2"：跨 {add,sub}×{mul,div}）→ unsupported mixed_precedence_unsupported
  - 尾部/连续运算符（"3+5+"、"3++5"）→ ambiguous malformed_chain
  - 前导负号（"-3加5"）→ unsupported leading_negative_unsupported（v2）
  - 超长数字（>12 位）→ unsupported number_too_long

施工：2026-08-29 AgentTeams J96 t2（impl-engineer）；t1 遗留修复（中文数字归一）。
自测：python arithmetic_parser_test.py（L1 单测）。
"""

import re
import time
from typing import Optional

# =====================================================================
# 数据表（与 schema_consumer REL_VERB_MAP/SUPERLATIVE_ADJ_MAP 同构：表驱动）
# =====================================================================

# 中文/符号运算符 → 规范 op
OP_TABLE = {
    "加上": "add", "加": "add", "+": "add",
    "减去": "sub", "减": "sub", "−": "sub", "-": "sub",
    "乘以": "mul", "乘": "mul", "×": "mul", "x": "mul", "*": "mul",
    "除以": "div", "除": "div", "÷": "div", "/": "div",
}
# 问句标记（可缺省："23加45" 也算）；"等于" 收编（"3加5等于8" 断言句：标记后数字忽略）
QUERY_MARKERS = ["等于多少", "等于几", "是多少", "=?", "＝", "=", "等于"]
_NUM = re.compile(r"\d{1,12}")          # 阿拉伯数字（≤12 位；中文数字归一后同限）
_NUM_LONG = re.compile(r"\d{13,}")      # 超长数字预检
_CN_NUMERALS = frozenset("零〇一二三四五六七八九十百千万亿两壹贰叁肆伍陆柒捌玖拾佰仟")

# 中文数字归一表（v2；J96 遗留修复）
_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6, "柒": 7,
    "捌": 8, "玖": 9,
}
_CN_UNIT_SMALL = {"十": 10, "百": 100, "千": 1000,
                  "拾": 10, "佰": 100, "仟": 1000}
_CN_UNIT_BIG = {"万": 10000, "亿": 100000000}
_CN_RUN_CHARS = frozenset(_CN_DIGITS) | frozenset(_CN_UNIT_SMALL) \
    | frozenset(_CN_UNIT_BIG)
# 中文负号判定（repair round 2 收窄）：仅"负"后紧跟数字（归一化后，允许空白）
# 才算负数（"负三加五"→"负3加5"）；"减负政策/什么是负数"等无数值句不触发
_CN_NEG_RE = re.compile(r"负\s*\d")

# 规范输出符号（渲染/expr 用）
CANON_SYM = {"add": "+", "sub": "−", "mul": "×", "div": "÷"}
# 运算类别（混合优先级判定：跨 {add,sub}×{mul,div} 才拒；同类（3×4÷2）左结合）
_CAT = {"add": "a", "sub": "a", "mul": "m", "div": "m"}


# =====================================================================
# 中文数字归一（v2；J96 遗留修复）
# =====================================================================

def _cn_run_to_int(run: str) -> Optional[int]:
    """中文数字串 → 整数（标准十进制位权算法）。

    "一百二十三"→123；"二十"→20；"十三"→13（十无前导数时=10）；
    "十万"→100000；"一万零五"→10005；"零"→0。
    含表外字符（几/半/点 等）→ None（调用方原样保留，由 v1 拒绝兜底）。
    """
    total = 0
    section = 0
    number = 0
    for ch in run:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNIT_SMALL:
            unit = _CN_UNIT_SMALL[ch]
            if number == 0:
                number = 1               # "十三"→十=10；"十"→10
            section += number * unit
            number = 0
        elif ch in _CN_UNIT_BIG:
            unit = _CN_UNIT_BIG[ch]
            section = (section + number) * unit
            total += section
            section = 0
            number = 0
        else:
            return None
    return total + section + number


def _normalize_cn_numerals(s: str) -> str:
    """整串扫描：最长中文数字 run → 阿拉伯数字（可穿插运算符/阿拉伯数字/汉字）。

    "一百减37"→"100减37"；"五加三"→"5加3"；"二十三加四十五"→"23加45"。
    与相邻阿拉伯数字间插入空格分隔（"一百5"→"100 5"）→ 后续交替性校验拒绝
    （宁拒绝不合并错算）；无法转换的残留汉字原样保留（v1 拒绝兜底）。
    """
    out = []
    i, n = 0, len(s)
    while i < n:
        if s[i] in _CN_RUN_CHARS:
            j = i
            while j < n and s[j] in _CN_RUN_CHARS:
                j += 1
            v = _cn_run_to_int(s[i:j])
            if v is None:
                out.append(s[i:j])
            else:
                if out and out[-1][-1:].isdigit():
                    out.append(" ")
                out.append(str(v))
                if j < n and s[j].isdigit():
                    out.append(" ")
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


# =====================================================================
# 信号构造
# =====================================================================

def _err_signal(reason: str, text: str, extra: dict = None) -> dict:
    """结构化 [ARITH_PARSE_ERR] 信号（JSON 可序列化；调用方必须拒绝执行+澄清）。"""
    sig = {
        "type": "ARITH_PARSE_ERR",
        "source": "arithmetic_parser",
        "reason": reason,
        "text": text,
        "non_blocking": True,
        "timestamp": time.time(),
    }
    if extra:
        sig.update(extra)
    return sig


# =====================================================================
# 分词（单遍扫描：标记/运算符最长优先，数字正则；token=(kind,value,pos,end)）
# =====================================================================

def _tokenize(s: str) -> list:
    toks = []
    i, n = 0, len(s)
    markers = sorted(QUERY_MARKERS, key=len, reverse=True)
    ops = sorted(OP_TABLE, key=len, reverse=True)
    while i < n:
        hit = next((mk for mk in markers if s.startswith(mk, i)), None)
        if hit:
            toks.append(("marker", hit, i, i + len(hit)))
            i += len(hit)
            continue
        hit = next((ok for ok in ops if s.startswith(ok, i)), None)
        if hit:
            toks.append(("op", OP_TABLE[hit], i, i + len(hit)))
            i += len(hit)
            continue
        mt = _NUM.match(s, i)
        if mt:
            toks.append(("num", int(mt.group(0)), i, mt.end()))
            i = mt.end()
            continue
        i += 1
    return toks


def _extract_chain(toks: list, text: str):
    """提取最大合法链：首个数字起，数字/运算符交替，token 间仅空白间隙；
    标记 token 终止链（其后全部忽略——断言句尾数"等于8"不算链外残余）。
    返回 (chain, rest)；rest=链外数字/运算符 token（歧义证据）。"""
    start = next((i for i, t in enumerate(toks) if t[0] == "num"), None)
    if start is None:
        return None, []
    # 链前 token：只允许标记（"等于52减37"）；出现运算符 → 歧义（"减52加37"）
    if any(t[0] == "op" for t in toks[:start]):
        return None, []
    chain = [toks[start]]
    rest = []
    i = start + 1
    while i < len(toks):
        t = toks[i]
        if t[0] == "marker":
            break                       # 标记终止链；其后忽略
        prev_end = chain[-1][3]
        if not text[prev_end:t[2]].strip():
            chain.append(t)             # 空白间隙 → 续链
            i += 1
            continue
        rest = [x for x in toks[i:] if x[0] != "marker"]   # 非空白间隙 → 链断
        break
    return chain, rest


def _render_chain(chain: list) -> str:
    """链 → 规范表达式文本（"23 − 45 + 12"；渲染层头部用）。"""
    return " ".join(str(t[1]) if t[0] == "num" else CANON_SYM[t[1]] for t in chain)


def _render_partial(chain: list, text: str) -> str:
    """不完整链 → 部分表达式（保留原文表面运算符："7加" → "7 加"；澄清用）。"""
    parts = []
    for t in chain:
        if t[0] == "num":
            parts.append(str(t[1]))
        else:
            parts.append(text[t[2]:t[3]])     # 原文切片：加/减/乘/除（非规范符号）
    return " ".join(parts)


# =====================================================================
# 主入口
# =====================================================================

def parse(text: str) -> dict:
    """自然语言 → 结构化算术请求（先中文数字归一，再走 v1 链解析）。

    返回:
      {"status": "ok", "op": ..., "a": int, "b": int, "steps": [...],
       "expr": str, "signal": None}
      {"status": "no_math", "signal": None}                 # 非算术，走原路径
      {"status": "ambiguous"|"unsupported", "signal": {...ARITH_PARSE_ERR...}}  # 红线
    """
    if not text or not text.strip():
        return {"status": "no_math", "signal": None}
    # J96 遗留修复（v2）：中文数字归一 → 阿拉伯数字（"一百减37"→"100减37"；
    # 残留无法转换的汉字由下方 has_cn 拒绝兜底，宁拒绝不猜）
    s = _normalize_cn_numerals(text.strip())

    # 超长数字预检（>12 位 → 拒绝，不截断；归一后的中文大数同样受限）
    if _NUM_LONG.search(s):
        return {"status": "unsupported",
                "signal": _err_signal("number_too_long", text)}

    # 前导负号（"-3加5"/"−3加5"）→ v2 不支持
    head = s.lstrip()
    if head[:1] in ("-", "−") and len(head) > 1 and head[1].isdigit():
        return {"status": "unsupported",
                "signal": _err_signal("leading_negative_unsupported", text)}

    toks = _tokenize(s)
    nums = [t for t in toks if t[0] == "num"]
    ops = [t for t in toks if t[0] == "op"]

    if not ops:
        return {"status": "no_math", "signal": None}        # 无数词不算算式
    # 中文负号（"负三加五"/"5减负3"）→ 同前导负号边界（v2 不转换负数）；
    # repair round 2 收窄：仅"负"后紧跟数字才判负数（"减负政策是什么"等
    # 无数值句不触发 → 落 no_math 走正常对话/知识检索）；
    # 必须放 ops 之后：纯汉字句"负责…"无数词仍走 no_math
    if _CN_NEG_RE.search(s):
        return {"status": "unsupported",
                "signal": _err_signal("leading_negative_unsupported", text)}
    if not nums:
        # 有运算符无阿拉伯数字：残留中文数字 → 拒绝（"俩加三" 无法归一）；否则非数学（"价格减了"）
        if any(ch in _CN_NUMERALS for ch in s):
            return {"status": "unsupported",
                    "signal": _err_signal("chinese_numeral_unsupported", text)}
        return {"status": "no_math", "signal": None}

    chain, rest = _extract_chain(toks, s)
    has_cn = any(ch in _CN_NUMERALS for ch in s)

    def reject(reason, extra=None):
        """失败统一出口：文本含中文数字 → 一律 chinese_numeral_unsupported
        （v1 不转换混合数字；"一百减37" 有阿拉伯数字仍拒绝，宁拒绝不猜）。"""
        if has_cn:
            reason, extra = "chinese_numeral_unsupported", None
        status = ("unsupported" if reason in ("chinese_numeral_unsupported",
                                              "mixed_precedence_unsupported")
                  else "ambiguous")
        return {"status": status, "signal": _err_signal(reason, text, extra)}

    if chain is None:
        return reject("malformed_chain")

    # 交替性校验：严格 num,op,num,op,...,num（"3 4加5" 连续数字 → 歧义）
    kinds = [t[0] for t in chain]
    expect = "num"
    for k in kinds:
        if k != expect:
            return reject("malformed_chain")
        expect = "op" if expect == "num" else "num"

    if kinds[0] != "num":
        return reject("malformed_chain")
    if kinds[-1] != "num":
        # 链尾是运算符：仅 "num op"（"7加"）→ missing_operand:b（带澄清素材）；
        # 更长尾运算符（"3+5+"）→ malformed_chain
        if len(chain) == 2 and kinds == ["num", "op"]:
            return reject("missing_operand:b", {
                "partial_expr": _render_partial(chain, s), "missing": "b"})
        return reject("malformed_chain")

    if rest:
        return reject("malformed_chain")

    chain_ops = [t[1] for t in chain if t[0] == "op"]
    if len({_CAT[o] for o in chain_ops}) > 1:
        return reject("mixed_precedence_unsupported")

    # 构造步骤链（同优先级左结合；第 i+1 步左操作数 = ref:iN 引用前序中间值）
    numbers = [t[1] for t in chain if t[0] == "num"]
    steps = [{"op": chain_ops[0], "a": numbers[0], "b": numbers[1]}]
    for i in range(1, len(chain_ops)):
        steps.append({"op": chain_ops[i], "a": f"ref:i{i}", "b": numbers[i + 1]})

    return {"status": "ok", "op": steps[0]["op"],
            "a": steps[0]["a"], "b": steps[0]["b"],
            "steps": steps, "expr": _render_chain(chain), "signal": None}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import arithmetic_parser_test
    arithmetic_parser_test.main()
