# -*- coding: utf-8 -*-
"""
math_tool.py — J96 数学工具化 公共入口（门面；实现分置）

按 t1 设计（数学工具化_设计_t1.md）：
  - 语义解析层（NL→{op,a,b}）：实现在 arithmetic_parser.py，本模块 re-export
    （parse / OP_TABLE / QUERY_MARKERS / CANON_SYM / ARITH_PARSE_ERR 信号构造）；
  - 计算层：tool_bus.symbolic_math（结构化 {op,a,b} 纯函数无 eval）+ 
    schema_lib.resolve_arithmetic（ARITHMETIC_OP 图式 routing_rule 显式门控）；
  - 渲染层：schema_consumer._reply arithmetic 分支。
本模块只做收口，不含任何重复实现（成品纯净：单一实现源=arithmetic_parser.py）。
"""
from arithmetic_parser import (  # noqa: F401
    parse,
    OP_TABLE,
    QUERY_MARKERS,
    CANON_SYM,
)
from tool_bus import (  # noqa: F401
    _symbolic_math,
    _safe_eval_arith,
    OP_SET,
    MAX_ABS,
)
from schema_lib import (  # noqa: F401
    route_for,
    resolve_arithmetic,
    ARITHMETIC_REL,
    set_arithmetic_wm,
    set_arithmetic_toolbus,
)

__all__ = [
    "parse", "OP_TABLE", "QUERY_MARKERS", "CANON_SYM",
    "_symbolic_math", "_safe_eval_arith", "OP_SET", "MAX_ABS",
    "route_for", "resolve_arithmetic", "ARITHMETIC_REL",
    "set_arithmetic_wm", "set_arithmetic_toolbus",
]
