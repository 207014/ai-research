# -*- coding: utf-8 -*-
"""文字通道的**声明式观察编码**：原始码位流 → 数值向量。

**它是什么**

一条文字观察就是**原始符号流的一段**：连续 ``window_codepoints`` 个 Unicode
码位，按流内顺序排列。编码器把它们映射成一个固定维度的数值向量（维度名由位置
决定）：

.. code-block:: text

    dimension_name[k] = "cp_%03d" % k

本模块声明了**三个互不混用的编码合同**，一个根只属于其中一个（前两个逐位不变）：

1. ``text-unicode-code-point-v1``（旧合同，逐位不变）：

   .. code-block:: text

       value[k] = code_point[k] / code_point_scale        (scale = 0x110000)

   ``code_point_scale`` 默认 0x110000（Unicode 标量值域的宽度），因此每个值都落在
   ``[0, 1)`` 内。它的实测后果（真实语料，2026-09-17）：ASCII 被压到 1e-4~1e-5，
   窗口观察 ``mean|obs| ≈ 0.0207`` 而 DN 创世输出 ``mean|pred| ≈ 0.258``，比值
   ≈ 12.5 —— 落在 Drive 声明的可比带 ``[0.2, 5]`` 之外，信号被判不可比。

2. ``text-code-point-squashed-v1``（新合同）：把码位先按**声明的中介尺度** ``K``
   线性缩放，再做**有界 squash**（与 `neural/dual_prediction.py` 对 DN 输入使用的
   ``squash(v) = v/(1+|v|)`` 同一原则）：

   .. code-block:: text

       value[k] = squash(code_point[k] / K) = code_point[k] / (K + code_point[k])

   ``K = 0x10000`` 是**声明的常量参数**（码位等于 K 时值恰为 0.5），写进描述符、
   boot 事件与复算规则；它**不**按任何数据统计量自适应，也**不是**任何字符/字符集
   的取值表。K = 0x10000 使真实语料的窗口观察自然范围（≈ 0.23）与 DN 输出
   （≈ 0.26）落在同一量级：实测比值 ≈ 1.1，回到声明的可比带内。

3. ``text-code-point-squashed-self-observation-v1``（自观察合同）：与第 2 条同样
   的窗口映射，另加**声明的自观察通道**（载荷第 ``window`` / ``window+1`` /
   ``window+2`` 行）：

   .. code-block:: text

       self_produced_symbol          = squash(cp / K)    最近一次耐久产出
       self_judged_symbol            = squash(cp / K)    最近一次**已被判定**的产出
       self_verdict_none/verified/
       failed/inconclusive           = 恰好一维为 1.0    那条产出的判定

   三条通道只携带**耐久、可外部核对**的事实：产出符号按字节偏移从 append-only
   汇聚处重读；判定与它判定的那条产出**成对**取自环境验证器的既有结论（判定在
   因果上必然晚于产出，因此"最近产出"与"最近已判定产出"可以是两条不同的记录，
   成对写出才能复算"这条判定属于哪次产出"）。没有产出或没有判定时写出**声明空值
   码** ``0xFFFFFFFF``（落在 Unicode 标量值域之外，不可能与任何真实码位相撞），
   数值侧写出声明的空值 ``-1.0``（真实值全部落在 ``[0, 1)``）。
   声明里的 ``world_rows = window`` 显式划出"载荷前多少行是所观察的世界"：既有
   "世界变化了多少"的判据因此**不**把主体自己的产出当成世界的变化。

4. ``text-code-point-squashed-symbol-identity-v1``（符号身份合同）：在第 3 条之上
   再加两条**声明通道**，因为实测（2026-09-18）表明第 2/3 条的 squash 公式把
   **本环境要产出的那 11 个符号**压进了学习机制自身分辨率之下：

   .. code-block:: text

       '0'=0.0007318858 ... '9'=0.0008689952   数字 0-9 整条带宽 1.371e-04
       相邻数字间隔 1.523e-05；Drive 声明的可比带 DISAGREEMENT_SCALE_BAND=(0.2,5.0)
       ⇒ 关键符号的差异比"可比"下限还低约 4 个数量级：书上印的是 5 还是 2，
         在主体自己声明的分辨率下是同一个值。

   因此本合同的每一维都不改变 squash 公式（窗口行的值逐位不变），而是**另加**：

   .. code-block:: text

       sym_000 .. sym_{W-1}          = 该行码位的**声明符号身份**值
       self_produced_symbol_identity = 最近一次耐久产出的声明符号身份值
       self_judged_symbol_identity   = 最近一次已判定产出的声明符号身份值
       situation_statement_pending   = 1.0 / 0.0  本帧捕获时"有一道完整语句当前成立"

   符号身份值是一条**声明的、可复算**的映射：码位属于**声明的产出符号域**
   （本环境声明它能产出的那 11 个符号，见 `TEXT_DECLARED_SYMBOLS`）时，
   ``identity = (域内序号 + 1) / (域宽 + 1)``（域宽 11 ⇒ 1/12 … 11/12，相邻符号
   相隔 1/12 ≈ 8.3e-2，比 squash 的 1.5e-5 大 5500 倍）；不属于该域的码位取值
   ``0.0``（声明为"不在声明的符号域内"）。它仍然**不是词表**：没有任何"因为认识
   某个字"的语义映射，只有"这个码位在不在一个**声明的**小域里、在的话是第几个"
   ——这正是判定维 ``self_verdict_*`` 已经在用的同一种声明式指示编码。

   ``situation_statement_pending`` 是**环境自己的事实**（本帧捕获时环境侧是否
   有一道完整语句当前成立），不是对主体的任何推断：它与题目账目（哪道题在哪个
   汇聚处下标区间内当前成立，见 `production_facts` 的 ``problem_history``）逐条
   对得上；它让"什么时候该答"成为**可学**的，而不是靠运气撞上。

   四个合同都**没有任何"因为认识某个字"而写死的映射**：任何一个码位（无论它是
   ASCII 数字、汉字还是未分配码位）都只按它的数值参与编码，值只由码位本身决定；
   合同的差异只是一条**声明的、可复算**的数值映射。自观察通道同样没有词表：它只
   按"声明空值码 / 码位数值 / 声明判定码"编码。

**载荷布局**（逐字声明，可复算）

一帧观察的原始载荷是 ``uint8[N, 4]`` 小端 UTF-32 码元字节：第 k 个码位就是该
码位的 4 个小端字节。它无损、定长、与词表无关；从字节可以逐位复算回码位。
自观察合同的载荷是 ``uint8[window+3, 4]``：前 ``window`` 行是同一份窗口码位，
后三行是上面声明的自观察通道（各自的 4 字节小端整数）。符号身份合同的载荷是
``uint8[window+4, 4]``：同一份窗口码位 + 同样三行自观察通道 + 第四行声明情境码
（``1`` = 有一道完整语句当前成立，``0`` = 没有；任何其它值一律失败闭合）。

**为什么这样设计**（铁律 2）

- 观察必须是**原始符号流**，不允许先切词、先分词、先查表再喂：本模块没有任何
  词表/分词/模板，维度 k 就是流内第 k 个码位。
- 编码必须**声明 + 可复算**：声明（`runtime/observation_encoding.py` 的
  `ObservationEncodingDeclaration`）携带窗口长度、归一化尺度、载荷布局与复算
  规则；任何人拿原始载荷都能独立重算出同一个向量。
- 缺一维即拒绝：不足一窗的尾部**不构成观察**（绝不填充符号冒充观察）。
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from xiaomeng.core.declared_identity import (
    DECLARED_IDENTITY_FORMULA_EXPRESSION,
    declared_identity_value,
)
from xiaomeng.environments.text.math_verifier import (
    MathIndependentVerifier as _MathIndependentVerifier,
)
from xiaomeng.runtime.observation_encoding import (
    ObservationEncodingDeclaration,
    ObservationEncodingError,
    ObservationPayloadView,
)

__all__ = [
    "CODE_POINT_SCALE",
    "MAX_CODE_POINT",
    "SURROGATE_HIGH",
    "SURROGATE_LOW",
    "TEXT_CODE_POINT_MID_SCALE",
    "TEXT_DECLARED_SYMBOLS",
    "TEXT_DECLARED_SYMBOL_CODE_POINTS",
    "TEXT_DIMENSION_PREFIX",
    "TEXT_ENCODING_IDS",
    "TEXT_ENCODING_SCHEMA",
    "TEXT_PAYLOAD_KIND",
    "TEXT_PAYLOAD_LABEL",
    "TEXT_SELF_OBSERVATION_ABSENT_CODE",
    "TEXT_SELF_OBSERVATION_ABSENT_VALUE",
    "TEXT_SELF_OBSERVATION_ENCODING_ID",
    "TEXT_SELF_OBSERVATION_ENCODING_SCHEMA",
    "TEXT_SELF_OBSERVATION_JUDGED_SYMBOL_DIMENSION",
    "TEXT_SELF_OBSERVATION_PAYLOAD_KIND",
    "TEXT_SELF_OBSERVATION_PAYLOAD_LABEL",
    "TEXT_SELF_OBSERVATION_SELF_ROWS",
    "TEXT_SELF_OBSERVATION_SYMBOL_DIMENSION",
    "TEXT_SELF_OBSERVATION_VERDICT_CODES",
    "TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX",
    "TEXT_STATEMENT_FRAME_ENCODING_ID",
    "TEXT_STATEMENT_FRAME_ENCODING_SCHEMA",
    "TEXT_STATEMENT_FRAME_PAYLOAD_KIND",
    "TEXT_STATEMENT_FRAME_SLOT_COUNT",
    "TEXT_STATEMENT_FRAME_START_DIMENSION",
    "TEXT_STATEMENT_FRAME_SYMBOL_PREFIX",
    "TEXT_STATEMENT_FRAME_TOTAL_ROWS",
    "TEXT_TIMELINE_FRAME_ENCODING_ID",
    "TEXT_TIMELINE_FRAME_ENCODING_SCHEMA",
    "TEXT_TIMELINE_FRAME_EXTRA_ROWS",
    "TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION",
    "TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION",
    "TEXT_TIMELINE_FRAME_PAYLOAD_KIND",
    "TEXT_TIMELINE_FRAME_TOTAL_ROWS",
    "TEXT_OBJECT_EXTENT_DIMENSION",
    "TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID",
    "TEXT_OBJECT_EXTENT_FRAME_ENCODING_SCHEMA",
    "TEXT_OBJECT_EXTENT_FRAME_EXTRA_ROWS",
    "TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND",
    "TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS",
    "object_extent_frame_declaration_parameters",
    "object_extent_frame_dimension_names",
    "object_extent_frame_observation_values_from_payload",
    "object_extent_frame_payload_rows",
    "object_extent_frame_text_observation_encoder",
    "pack_object_extent_frame_payload",
    "statement_frame_content_block",
    "pack_statement_frame_payload",
    "pack_timeline_frame_payload",
    "statement_frame_declaration_parameters",
    "statement_frame_dimension_names",
    "statement_frame_observation_values_from_payload",
    "statement_frame_payload_rows",
    "statement_frame_text_observation_encoder",
    "timeline_frame_declaration_parameters",
    "timeline_frame_dimension_names",
    "timeline_frame_observation_values_from_payload",
    "timeline_frame_payload_rows",
    "timeline_frame_text_observation_encoder",
    "timeline_position_value",
    "TEXT_SELF_OBSERVATION_VERDICT_DIMENSIONS",
    "TEXT_SQUASHED_ENCODING_ID",
    "TEXT_SQUASHED_ENCODING_SCHEMA",
    "TEXT_SQUASHED_NORMALIZATION",
    "TEXT_SITUATION_NO_STATEMENT",
    "TEXT_SITUATION_STATEMENT_PENDING",
    "TEXT_SYMBOL_IDENTITY_ABSENT_VALUE",
    "TEXT_SYMBOL_IDENTITY_DIMENSION_PREFIX",
    "TEXT_SYMBOL_IDENTITY_ENCODING_ID",
    "TEXT_SYMBOL_IDENTITY_ENCODING_SCHEMA",
    "TEXT_SYMBOL_IDENTITY_JUDGED_DIMENSION",
    "TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND",
    "TEXT_SYMBOL_IDENTITY_PRODUCED_DIMENSION",
    "TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION",
    "TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET",
    "TEXT_SYMBOL_IDENTITY_TOTAL_ROWS",
    "build_declaration",
    "code_point_dimension_names",
    "observation_values_from_code_points",
    "pack_code_points",
    "pack_self_observed_payload",
    "pack_symbol_identity_payload",
    "self_observation_dimension_names",
    "self_observed_payload_rows",
    "self_observed_text_observation_encoder",
    "self_verdict_code",
    "self_verdict_indicators",
    "squashed_code_point_value",
    "symbol_identity_declaration_parameters",
    "symbol_identity_dimension_names",
    "symbol_identity_dimension_names_all",
    "symbol_identity_observation_values_from_payload",
    "symbol_identity_text_observation_encoder",
    "symbol_identity_value",
    "squashed_observation_values_from_code_points",
    "squashed_text_observation_encoder",
    "text_observation_encoder",
    "unpack_code_points",
]

# 声明身份（写进描述符、boot 事件与帧载荷；变化即新合同，旧根不得混用）。
# 旧合同（逐位不变）：
TEXT_ENCODING_ID = "text-unicode-code-point-v1"
TEXT_ENCODING_SCHEMA = "text-codepoint-observation-v1"
# 新合同（有界 squash；见模块 docstring 第 2 条）：
TEXT_SQUASHED_ENCODING_ID = "text-code-point-squashed-v1"
TEXT_SQUASHED_ENCODING_SCHEMA = "text-codepoint-squashed-observation-v1"
# 第三个合同（有界 squash + **声明的自观察通道**）：窗口之外还带"我最近一次耐久
# 产出的符号"与"这次产出的判定"两条声明通道。它有自己的 id/schema/载荷种类，
# 一个根只属于其中一个合同；旧根继续用旧合同（见 `build_declaration`）。
TEXT_SELF_OBSERVATION_ENCODING_ID = "text-code-point-squashed-self-observation-v1"
TEXT_SELF_OBSERVATION_ENCODING_SCHEMA = (
    "text-codepoint-squashed-self-observation-v1")
# 第四个合同（第 3 条 + **声明的符号身份通道** + 声明情境维）：窗口行的 squash
# 公式一字未改，另加"这一行的码位在声明的产出符号域里排第几"与"本帧有没有一道
# 完整语句当前成立"。id/schema 在这里先声明（`TEXT_ENCODING_IDS` 与
# `build_declaration` 都要读它），其余常量与实现见文件下方的同名小节。
TEXT_SYMBOL_IDENTITY_ENCODING_ID = "text-code-point-squashed-symbol-identity-v1"
TEXT_SYMBOL_IDENTITY_ENCODING_SCHEMA = (
    "text-codepoint-squashed-symbol-identity-observation-v1")
# 第五个合同（第 4 条 + **声明的语句框架通道**）：窗口行与符号身份行的公式一字未改，
# 另加"当前语句的符号在**规范相对偏移**上的码位与身份值"。它只给**位置与码位**，
# 不给含义、不给答案、不给任何算式规则；为什么需要它：真机实测（§G1）语句恒在
# 窗口尾部（偏移 214–252 / 256）而左右操作数的**绝对坐标逐帧变化**（12–23 个不同
# 值，最常见坐标对只覆盖 19%–29% 的帧）⇒ 任何固定坐标读数都绑不到"这一帧的两个
# 数"；相对偏移把"语句的第一个符号"钉成槽位 0，于是同一件事有了稳定坐标。
TEXT_STATEMENT_FRAME_ENCODING_ID = "text-code-point-squashed-statement-frame-v1"
TEXT_STATEMENT_FRAME_ENCODING_SCHEMA = (
    "text-codepoint-squashed-statement-frame-observation-v1")
# 第六条合同（§AD = §Z §5.2 的修法）：语句框架合同的**超集**，另带两条**位置事实**
# 的原始行 —— ``self_judged_record_index``（这条判定判的是哪条产出）与
# ``self_observation_clock``（这一帧被服务时的单调时钟序号）。它是一条**新合同 id**
# ⇒ **新数据根**：前五条合同的维序/载荷/公式/声明一字未改（未声明时逐位不变）。
TEXT_TIMELINE_FRAME_ENCODING_ID = (
    "text-code-point-squashed-statement-frame-timeline-v1")
TEXT_TIMELINE_FRAME_ENCODING_SCHEMA = (
    "text-codepoint-squashed-statement-frame-timeline-observation-v1")
# 第七条合同（§AE = §Z §4.1/§4.2 的修法）：时间线帧合同的**严格超集**，只多**一行
# **位置事实** —— ``declared_object_extent``（这一帧里**属于这个对象**的槽位有几个）。
# 为什么必须声明它（§Z §4.3 实测）：语句框架合同只声明**起点**（statement_start_offset）
# 不声明**终点** ⇒ 槽位里落在语句之后的是**后文**（等号、下一个算式、散文里的数字会
# 顶进槽位）⇒ 同一道题在不同窗口位置给出**不同**的槽位取值（q-supervised-dim-1 上
# **20/20 道题**在 41 维内容块上都有 >1 个取值）。⇒ 新合同 id ⇒ **新数据根**：
# 前六条合同的维序/载荷/公式/声明一字未改（未声明时逐位不变）。
TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID = (
    "text-code-point-squashed-statement-frame-timeline-object-extent-v1")
TEXT_OBJECT_EXTENT_FRAME_ENCODING_SCHEMA = (
    "text-codepoint-squashed-statement-frame-timeline-object-extent-observation-v1")
# 七个**已声明**的合同（一个根只属于其中一个；未知 id 一律失败闭合）。
# 前六项的位置逐位不变：旧根记录的合同身份继续在同一序上解析。
TEXT_ENCODING_IDS = (TEXT_ENCODING_ID, TEXT_SQUASHED_ENCODING_ID,
                     TEXT_SELF_OBSERVATION_ENCODING_ID,
                     TEXT_SYMBOL_IDENTITY_ENCODING_ID,
                     TEXT_STATEMENT_FRAME_ENCODING_ID,
                     TEXT_TIMELINE_FRAME_ENCODING_ID,
                     TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
# 原始载荷种类与它自己的载荷标签（逐字进帧；绝不冒充 "BGRA"）。
TEXT_PAYLOAD_KIND = "unicode-code-points-utf32le"
TEXT_PAYLOAD_LABEL = "UTF-32LE"
# 自观察合同的载荷种类：窗口码位行 + 三条自观察行。载荷标签仍逐字描述每行的
# 字节布局（4 字节小端），不冒充任何画面色彩序。
TEXT_SELF_OBSERVATION_PAYLOAD_KIND = (
    "unicode-code-points-and-self-observation-utf32le")
TEXT_SELF_OBSERVATION_PAYLOAD_LABEL = "UTF-32LE"

# 自观察载荷的**声明布局**（逐字可复算）：
#   row[0 .. window-1]  = 窗口内的原始码位（与旧合同同一含义、同一公式）
#   row[window]         = 最近一次**耐久存在**的产出的码位，或声明空值
#   row[window+1]       = 最近一次**已被判定**的那条产出的码位，或声明空值
#   row[window+2]       = 那条产出的判定码（环境验证器的三值），或声明空值
#
# 为什么判定要连**它判定的那条产出**一起带：判定是在产出之后才发生的（因果上
# 必然如此），因此"最近一次产出"与"最近一次已判定产出"可以是**两条不同的记录**。
# 只带一个判定数会让"这条判定属于哪次产出"无法复算；把被判定的码位与判定码成对
# 写出，任何人都能在 append-only 汇聚处里逐条核对这对事实（见
# `TEXT_SELF_OBSERVATION_VERDICT_DIMENSIONS` 的说明）。
TEXT_SELF_OBSERVATION_SELF_ROWS = 3
# **声明空值**：0xFFFFFFFF 落在 Unicode 标量值域之外，因此**不可能**与任何真实
# 产出的码位（或任何真实码位）相撞——"无产出/未判定"由此可被逐位复算，绝不靠 0
# 或任何可能合法的码位冒充。
TEXT_SELF_OBSERVATION_ABSENT_CODE = 0xFFFFFFFF
# 空值在数值向量里的声明表示：真实值全部落在 [0, 1)，因此 -1.0 只可能表示"无"。
TEXT_SELF_OBSERVATION_ABSENT_VALUE = -1.0
# 自观察维度名（规范顺序；DN 的输入/输出逐维命名读它）。
TEXT_SELF_OBSERVATION_SYMBOL_DIMENSION = "self_produced_symbol"
TEXT_SELF_OBSERVATION_JUDGED_SYMBOL_DIMENSION = "self_judged_symbol"
TEXT_SELF_OBSERVATION_VERDICT_DIMENSIONS = (
    "self_verdict_none", "self_verdict_verified", "self_verdict_failed",
    "self_verdict_inconclusive")
# 判定码 → 环境验证器的三值（纯声明映射；未知判定一律失败闭合）。
TEXT_SELF_OBSERVATION_VERDICT_CODES = {
    "VERIFIED": 1, "FAILED": 2, "INCONCLUSIVE": 3}

# ---------------------------------------------------------------------------
# 符号身份合同（``text-code-point-squashed-symbol-identity-v1``）的声明常量
# ---------------------------------------------------------------------------
# 它自己的载荷种类：多一行声明情境码，**不**复用第 3 条的载荷种类（一份载荷只
# 属于一个合同；拿错载荷一律失败闭合，绝不"少读一行也能跑"）。
TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND = (
    "unicode-code-points-self-observation-and-situation-utf32le")
# **声明的产出符号域**：本环境声明它能产出的那 11 个符号（十进制数字与负号）。
# 这是动作参数取值域的声明（`production_body` 的 `DECLARED_EMIT_CODE_POINTS`
# 读的就是这一份，单一实现），不是词表：身份值只说"这个码位在这个小域里排第几"。
TEXT_DECLARED_SYMBOLS = "0123456789-"
TEXT_DECLARED_SYMBOL_CODE_POINTS: tuple[int, ...] = tuple(
    ord(symbol) for symbol in TEXT_DECLARED_SYMBOLS)
# 身份值的声明空值：真实身份值全部落在 (0, 1]，因此 -1.0 只可能表示"没有这条
# 符号事实"（与第 3 条自观察通道的空值同一个值、同一个含义）。
TEXT_SYMBOL_IDENTITY_ABSENT_VALUE = -1.0
# 不属于声明符号域的码位取值 0.0（声明为"在域外"）。它**不等于**空值：0.0 说的是
# "这里确有一个码位，它不是本环境声明的产出符号"，-1.0 说的是"这里什么都没有"。
TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE = 0.0
# 载荷里声明情境码所在的行偏移（相对窗口末行）与它的两个取值。
TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET = 3
TEXT_SYMBOL_IDENTITY_TOTAL_ROWS = 4
TEXT_SITUATION_NO_STATEMENT = 0
TEXT_SITUATION_STATEMENT_PENDING = 1
# 维度名（规范顺序的一部分；DN 的输入逐维命名读它）。
TEXT_SYMBOL_IDENTITY_DIMENSION_PREFIX = "sym"
TEXT_SYMBOL_IDENTITY_PRODUCED_DIMENSION = "self_produced_symbol_identity"
TEXT_SYMBOL_IDENTITY_JUDGED_DIMENSION = "self_judged_symbol_identity"
TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION = "situation_statement_pending"

# Unicode 标量值域：0..0x10FFFF，代理区 0xD800..0xDFFF 不是标量值。
MAX_CODE_POINT = 0x10FFFF
SURROGATE_LOW = 0xD800
SURROGATE_HIGH = 0xDFFF
# 归一化尺度：值域宽度（0x10FFFF / 0x110000 < 1）。
CODE_POINT_SCALE = 0x110000
# 新合同的**声明中介尺度** K（纯声明常量，不按数据自适应）：码位等于 K 时
# 值为 0.5（BMP 的宽度是一个二进制整数常量，与任何语料统计量无关）。
TEXT_CODE_POINT_MID_SCALE = 0x10000
TEXT_SQUASHED_NORMALIZATION = (
    "squash(code_point/intermediate_scale) where squash(v)=v/(1+|v|)")

TEXT_DIMENSION_PREFIX = "cp"


def _checked_mid_scale(value: Any) -> int:
    """声明的中介尺度 K：必须是正整数（不变量，非法即失败闭合）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ObservationEncodingError(
            "intermediate_scale must be a positive integer (a declared constant, "
            "never a data statistic)")
    return int(value)


def squashed_code_point_value(
    code_point: int, *, mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> float:
    """新合同的**唯一**单码位公式：``squash(cp/K) = cp/(K+cp)``。

    有界（``[0, 1)``）、严格单调、确定、可复算；K 是声明的常量参数。
    """
    value = _checked_code_point(code_point)
    scale = _checked_mid_scale(mid_scale)
    scaled = value / float(scale)
    return scaled / (1.0 + abs(scaled))


def squashed_observation_values_from_code_points(
    code_points: Sequence[int], *,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """按新合同的声明规则算出观察向量（编码器与复算共用它）。"""
    scale = _checked_mid_scale(mid_scale)
    names = code_point_dimension_names(len(code_points))
    return {
        name: squashed_code_point_value(value, mid_scale=scale)
        for name, value in zip(names, code_points)
    }


def code_point_dimension_names(window_codepoints: int) -> tuple[str, ...]:
    """窗口内第 k 个码位的维度名（声明的一部分，确定且可复算）。"""
    if isinstance(window_codepoints, bool) or not isinstance(window_codepoints, int) \
            or window_codepoints < 1:
        raise ObservationEncodingError("window_codepoints must be a positive integer")
    return tuple(f"{TEXT_DIMENSION_PREFIX}_{index:03d}"
                 for index in range(window_codepoints))


def _checked_code_point(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationEncodingError("a code point must be an integer")
    if value < 0 or value > MAX_CODE_POINT:
        raise ObservationEncodingError(
            f"code point {value!r} is outside the Unicode scalar range")
    if SURROGATE_LOW <= value <= SURROGATE_HIGH:
        raise ObservationEncodingError(
            f"code point {value:#x} is a surrogate and not a scalar value")
    return int(value)


def pack_code_points(code_points: Iterable[int]) -> np.ndarray:
    """把码位序列打成一帧原始载荷（``uint8[N, 4]`` 小端 UTF-32 码元字节）。

    这是无损、确定、无词表的表示：第 k 个码位占第 k 行 4 个字节。
    """
    values = tuple(_checked_code_point(item) for item in code_points)
    if not values:
        raise ObservationEncodingError("a frame payload cannot be empty")
    payload = np.zeros((len(values), 4), dtype=np.uint8)
    for index, value in enumerate(values):
        payload[index, 0] = value & 0xFF
        payload[index, 1] = (value >> 8) & 0xFF
        payload[index, 2] = (value >> 16) & 0xFF
        payload[index, 3] = (value >> 24) & 0xFF
    return payload


def unpack_code_points(payload: Any) -> tuple[int, ...]:
    """从原始载荷复算回码位序列；形状/类型不符即失败闭合。

    这是"编码可复算"的另一半：任何一方拿到同一帧载荷，都能逐位重算出同一串码位。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8:
        raise ObservationEncodingError(
            "text payload must be uint8 code-unit bytes")
    if array.ndim != 2 or array.shape[1] != 4 or array.shape[0] < 1:
        raise ObservationEncodingError(
            "text payload must be a non-empty uint8[N, 4] code-unit array")
    values: list[int] = []
    for row in array:
        value = (int(row[0]) | (int(row[1]) << 8)
                 | (int(row[2]) << 16) | (int(row[3]) << 24))
        values.append(_checked_code_point(value))
    return tuple(values)


def observation_values_from_code_points(
    code_points: Sequence[int], *, scale: int = CODE_POINT_SCALE,
) -> dict[str, float]:
    """按声明规则算出观察向量（**唯一**的编码公式，编码器与复算共用它）。"""
    if isinstance(scale, bool) or not isinstance(scale, int) or scale < MAX_CODE_POINT + 1:
        raise ObservationEncodingError(
            "code_point_scale must be an integer at least 0x110000 so every "
            "code point maps inside [0, 1)")
    names = code_point_dimension_names(len(code_points))
    return {
        name: _checked_code_point(value) / float(scale)
        for name, value in zip(names, code_points)
    }


# ---------------------------------------------------------------------------
# 自观察合同（``text-code-point-squashed-self-observation-v1``）的**唯一**实现
# ---------------------------------------------------------------------------
def self_observation_dimension_names() -> tuple[str, ...]:
    """自观察通道的维度名（规范顺序；声明、编码器与复算共用这一份）。"""
    return (TEXT_SELF_OBSERVATION_SYMBOL_DIMENSION,
            TEXT_SELF_OBSERVATION_JUDGED_SYMBOL_DIMENSION,
            *TEXT_SELF_OBSERVATION_VERDICT_DIMENSIONS)


def self_observed_payload_rows(window_codepoints: int) -> int:
    """自观察载荷的行数：窗口行 + ``TEXT_SELF_OBSERVATION_SELF_ROWS`` 条自观察行。"""
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return len(names) + TEXT_SELF_OBSERVATION_SELF_ROWS


def self_verdict_code(status: str | None) -> int:
    """判定状态 → 声明判定码；``None``（还没有判定）→ 声明空值码。

    未知状态**失败闭合**：绝不把一条没声明过的判定翻译成一个数字。
    """
    if status is None:
        return TEXT_SELF_OBSERVATION_ABSENT_CODE
    if not isinstance(status, str) or status not in TEXT_SELF_OBSERVATION_VERDICT_CODES:
        raise ObservationEncodingError(
            f"unknown production verdict {status!r}; the declared verdicts are "
            f"{sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES)} or an absent verdict")
    return TEXT_SELF_OBSERVATION_VERDICT_CODES[status]


def self_verdict_indicators(code: int) -> dict[str, float]:
    """声明判定码 → 四个**指示维**（恰好一个为 1.0；未知码失败闭合）。

    用指示维而不是一个"三值排序数"：判定是分类事实，声明不假装它有大小顺序。
    """
    if isinstance(code, bool) or not isinstance(code, int):
        raise ObservationEncodingError("a verdict code must be an integer")
    if code == TEXT_SELF_OBSERVATION_ABSENT_CODE:
        active = "self_verdict_none"
    else:
        matched = [status for status, value
                   in TEXT_SELF_OBSERVATION_VERDICT_CODES.items() if value == code]
        if not matched:
            raise ObservationEncodingError(
                f"verdict code {code!r} is not a declared production verdict")
        active = f"self_verdict_{matched[0].lower()}"
    return {name: (1.0 if name == active else 0.0)
            for name in TEXT_SELF_OBSERVATION_VERDICT_DIMENSIONS}


def _payload_word(row: Any) -> int:
    """一行 4 个 uint8 小端字节 → 一个 32 位整数（逐位可复算）。"""
    return (int(row[0]) | (int(row[1]) << 8)
            | (int(row[2]) << 16) | (int(row[3]) << 24))


def _checked_self_symbol(code: int) -> int:
    """自观察的"产出符号"码位：必须是合法标量值或声明空值码。"""
    if code == TEXT_SELF_OBSERVATION_ABSENT_CODE:
        return code
    return _checked_code_point(code)


def pack_self_observed_payload(
    code_points: Sequence[int], *,
    produced_symbol: int | None = None,
    judged_symbol: int | None = None,
    verdict: str | None = None,
) -> np.ndarray:
    """构造自观察合同的原始载荷（``uint8[window+3, 4]`` 小端 UTF-32 行）。

    - 窗口行逐位沿用 `pack_code_points` 的同一布局（**同一实现**，不复制）；
    - ``produced_symbol`` / ``judged_symbol`` 为 ``None`` 时写出**声明空值码**
      （``0xFFFFFFFF``），它与任何真实码位都不相撞；
    - 判定码由 ``verdict``（三值之一或 ``None``）按声明映射给出；
    - 非法码位 / 未知判定一律失败闭合（由上面的检查函数保证）。
    """
    window = pack_code_points(code_points)
    symbol_code = (TEXT_SELF_OBSERVATION_ABSENT_CODE if produced_symbol is None
                   else _checked_self_symbol(int(produced_symbol)))
    judged_code = (TEXT_SELF_OBSERVATION_ABSENT_CODE if judged_symbol is None
                   else _checked_self_symbol(int(judged_symbol)))
    verdict_code = self_verdict_code(verdict)
    payload = np.zeros((window.shape[0] + TEXT_SELF_OBSERVATION_SELF_ROWS, 4),
                       dtype=np.uint8)
    payload[:window.shape[0]] = window
    for row, value in ((window.shape[0], symbol_code),
                       (window.shape[0] + 1, judged_code),
                       (window.shape[0] + 2, verdict_code)):
        payload[row, 0] = value & 0xFF
        payload[row, 1] = (value >> 8) & 0xFF
        payload[row, 2] = (value >> 16) & 0xFF
        payload[row, 3] = (value >> 24) & 0xFF
    return payload


def _self_rows_values(array: np.ndarray, *, window: int, mid_scale: int,
                      values: dict[str, float]) -> dict[str, float]:
    """把载荷里那三行**自观察事实**写进向量（两个带自观察的合同共用的唯一实现）。

    第 3 条合同与第 4 条合同的自观察行**同一含义、同一公式、同一实现**：这里只
    写一份，避免"同一件事有两份公式"这种将来必然分叉的写法。
    """
    for row, dimension in (
            (window, TEXT_SELF_OBSERVATION_SYMBOL_DIMENSION),
            (window + 1, TEXT_SELF_OBSERVATION_JUDGED_SYMBOL_DIMENSION)):
        code = _checked_self_symbol(_payload_word(array[row]))
        values[dimension] = (
            TEXT_SELF_OBSERVATION_ABSENT_VALUE if code
            == TEXT_SELF_OBSERVATION_ABSENT_CODE
            else squashed_code_point_value(code, mid_scale=mid_scale))
    values.update(self_verdict_indicators(_payload_word(array[window + 2])))
    return values


def self_observed_observation_values_from_payload(
    payload: Any, *, window_codepoints: int | None = None,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """自观察载荷 → 声明向量（编码器与复算共用的**唯一**公式实现）。

    ``window_codepoints`` 缺省时由载荷行数减去声明的自观察行数推导；显式传入时必须与
    实际行数一致，否则失败闭合（不许把一个窗口的载荷读成另一个窗口的）。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != 4 \
            or array.shape[0] < 1:
        raise ObservationEncodingError(
            "a self-observation payload must be a non-empty uint8[N, 4] "
            "code-unit array")
    rows = int(array.shape[0])
    window = (rows - TEXT_SELF_OBSERVATION_SELF_ROWS
              if window_codepoints is None else int(window_codepoints))
    if window < 1 or rows != window + TEXT_SELF_OBSERVATION_SELF_ROWS:
        raise ObservationEncodingError(
            f"self-observation payload has {rows} rows but the declared window "
            f"is {window} code points (+{TEXT_SELF_OBSERVATION_SELF_ROWS} "
            "self-observation rows); a payload with another shape is not this "
            "contract's payload")
    values = squashed_observation_values_from_code_points(
        unpack_code_points(array[:window]), mid_scale=mid_scale)
    return _self_rows_values(array, window=window, mid_scale=mid_scale,
                             values=values)


def self_observed_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """自观察合同（``text-code-point-squashed-self-observation-v1``）的编码器。

    载荷种类/标签逐字核对（不许拿旧合同的载荷喂这条合同，反之亦然）；形状由
    `self_observed_observation_values_from_payload` 失败闭合。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_SELF_OBSERVATION_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"self-observation encoder received payload kind {view.payload_kind!r}; "
            f"the declared kind is {TEXT_SELF_OBSERVATION_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_SELF_OBSERVATION_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"self-observation payload label must be "
            f"{TEXT_SELF_OBSERVATION_PAYLOAD_LABEL!r} (its own declared byte "
            f"order), got {view.payload_label!r}")
    return self_observed_observation_values_from_payload(view.payload)


# ---------------------------------------------------------------------------
# 符号身份合同（``text-code-point-squashed-symbol-identity-v1``）的**唯一**实现
# ---------------------------------------------------------------------------
def symbol_identity_dimension_names(window_codepoints: int) -> tuple[str, ...]:
    """窗口内第 k 行码位的**声明符号身份**维名（规范顺序；确定且可复算）。"""
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return tuple(f"{TEXT_SYMBOL_IDENTITY_DIMENSION_PREFIX}_{index:03d}"
                 for index in range(len(names)))


def symbol_identity_dimension_names_all(
    window_codepoints: int) -> tuple[str, ...]:
    """符号身份合同自有的那两条符号身份维名（窗口行与两条自观察行）。"""
    return (TEXT_SYMBOL_IDENTITY_PRODUCED_DIMENSION,
            TEXT_SYMBOL_IDENTITY_JUDGED_DIMENSION)


def symbol_identity_value(code_point: int) -> float:
    """一个码位的**声明符号身份**值（编码器与复算共用）。

    - 属于声明的产出符号域 ⇒ ``(域内序号 + 1) / (域宽 + 1)``：域宽 11 时取值
      1/12 … 11/12，相邻符号相隔 1/12 ≈ 8.3e-2（与 squash 的 1.5e-5 是同一件事
      的两种分辨率，身份值这一条才是学习机制能用的那一档）；
    - 不属于该域 ⇒ 声明的"域外"值 ``0.0``（它**不等于**"无"：无是 -1.0）。

    这里没有任何"因为认识某个字"的语义：只有"在不在一个**声明的**小域里、
    在的话排第几"。未知码位一律失败闭合。

    **公式只有一处实现**（`core/declared_identity.py` 的
    ``declared_identity_value``）：本函数只把本合同的声明域与声明域外取值交给它。
    动作参数编码要声明同一条坐标时调用的是同一个实现——两侧不会分叉。
    """
    value = _checked_code_point(code_point)
    return declared_identity_value(
        value, domain=TEXT_DECLARED_SYMBOL_CODE_POINTS,
        outside_value=TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE)


def symbol_identity_declaration_parameters() -> dict[str, object]:
    """符号身份通道的声明参数（写进描述符与复算规则；纯数据、可复算）。"""
    return {
        "declared_symbols": TEXT_DECLARED_SYMBOLS,
        "declared_symbol_code_points": list(TEXT_DECLARED_SYMBOL_CODE_POINTS),
        # 公式的**文字表达**取自共用实现自己的声明常量（同一份字符串，不是
        # 第二份实现）：动作侧声明的也是这一条。
        "identity_formula": DECLARED_IDENTITY_FORMULA_EXPRESSION,
        "outside_value": float(TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE),
        "absent_value": float(TEXT_SYMBOL_IDENTITY_ABSENT_VALUE),
        "identity_resolution": (
            1.0 / float(len(TEXT_DECLARED_SYMBOL_CODE_POINTS) + 1)),
        "situation_row_offset": int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET),
        # 声明参数只允许标量/标量序列（见 `_freeze_parameters`），因此情境码与
        # 判定码一样写成 "名字=码" 的字符串元组。
        "situation_codes": (
            f"no_complete_statement={int(TEXT_SITUATION_NO_STATEMENT)}",
            f"complete_statement_current={int(TEXT_SITUATION_STATEMENT_PENDING)}"),
        "situation_rule": (
            "the row is the environment's own fact at capture time: "
            "complete_statement_current iff a complete statement of the raw "
            "source was current for this frame (checkable against the problem "
            "ledger, which records each statement's acquisition and closure with "
            "sink indices); it is never an inference about the subject, and any "
            "other value is refused"),
    }


def _checked_situation_code(code: int) -> int:
    if isinstance(code, bool) or not isinstance(code, int) \
            or code not in (TEXT_SITUATION_NO_STATEMENT,
                            TEXT_SITUATION_STATEMENT_PENDING):
        raise ObservationEncodingError(
            f"declared situation code {code!r} is not one of "
            f"({TEXT_SITUATION_NO_STATEMENT}, {TEXT_SITUATION_STATEMENT_PENDING})")
    return int(code)


def pack_symbol_identity_payload(
    code_points: Sequence[int], *,
    produced_symbol: int | None = None,
    judged_symbol: int | None = None,
    verdict: str | None = None,
    statement_pending: bool = False,
) -> np.ndarray:
    """构造符号身份合同的原始载荷（``uint8[window+4, 4]`` 小端 UTF-32 行）。

    前三段与第 3 条合同**逐位相同**（同一份 `pack_code_points` + 同一组声明空值
    码与判定码）；第四行是本合同新增的声明情境码。``statement_pending`` 只接受
    布尔——非布尔一律失败闭合，绝不把"真值"从别的类型猜出来。
    """
    if not isinstance(statement_pending, bool):
        raise ObservationEncodingError(
            "statement_pending must be a bool (the environment's own fact is "
            "never guessed from another type)")
    self_observed = pack_self_observed_payload(
        code_points, produced_symbol=produced_symbol,
        judged_symbol=judged_symbol, verdict=verdict)
    situation_code = (TEXT_SITUATION_STATEMENT_PENDING if statement_pending
                      else TEXT_SITUATION_NO_STATEMENT)
    # 自观察载荷的末行下标恰是 window + SELF_ROWS - 1；它的**下一个**行号就是
    # 声明的 window + SITUATION_ROW_OFFSET（两个常量不一致时下面显式失败闭合）。
    row = int(self_observed.shape[0])
    if row != TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET + (
            self_observed.shape[0] - TEXT_SELF_OBSERVATION_SELF_ROWS):  # pragma: no cover
        raise ObservationEncodingError(
            "the declared situation row offset does not follow the declared "
            "self-observation rows")
    payload = np.zeros((row + 1, 4), dtype=np.uint8)
    payload[:row] = self_observed
    for byte in range(4):
        payload[row, byte] = (situation_code >> (8 * byte)) & 0xFF
    return payload


def symbol_identity_observation_values_from_payload(
    payload: Any, *, window_codepoints: int | None = None,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """符号身份载荷 → 声明向量（编码器与复算共用的**唯一**公式实现）。

    窗口行的 squash 值与第 3 条合同**逐位相同**；在此之上另写：每一行的声明符号
    身份值、两条自观察符号的身份值、以及声明情境维。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != 4 \
            or array.shape[0] < 1:
        raise ObservationEncodingError(
            "a symbol-identity payload must be a non-empty uint8[N, 4] "
            "code-unit array")
    rows = int(array.shape[0])
    window = (rows - TEXT_SYMBOL_IDENTITY_TOTAL_ROWS
              if window_codepoints is None else int(window_codepoints))
    if window < 1 or rows != window + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS:
        raise ObservationEncodingError(
            f"symbol-identity payload has {rows} rows but the declared window is "
            f"{window} code points (+{TEXT_SYMBOL_IDENTITY_TOTAL_ROWS} self/"
            "situation rows); a payload with another shape is not this contract's "
            "payload")
    window_codes = unpack_code_points(array[:window])
    values = squashed_observation_values_from_code_points(
        window_codes, mid_scale=mid_scale)
    for name, code in zip(symbol_identity_dimension_names(window), window_codes):
        values[name] = symbol_identity_value(code)
    values = _self_rows_values(array, window=window, mid_scale=mid_scale,
                               values=values)
    for row, dimension in (
            (window, TEXT_SYMBOL_IDENTITY_PRODUCED_DIMENSION),
            (window + 1, TEXT_SYMBOL_IDENTITY_JUDGED_DIMENSION)):
        code = _checked_self_symbol(_payload_word(array[row]))
        values[dimension] = (
            TEXT_SYMBOL_IDENTITY_ABSENT_VALUE if code
            == TEXT_SELF_OBSERVATION_ABSENT_CODE
            else symbol_identity_value(code))
    situation = _checked_situation_code(_payload_word(
        array[window + TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET]))
    values[TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION] = (
        1.0 if situation == TEXT_SITUATION_STATEMENT_PENDING else 0.0)
    return values


def symbol_identity_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """符号身份合同（``text-code-point-squashed-symbol-identity-v1``）的编码器。

    载荷种类/标签逐字核对（不许拿别的合同的载荷喂这条合同，反之亦然）。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"symbol-identity encoder received payload kind {view.payload_kind!r}; "
            f"the declared kind is {TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_SELF_OBSERVATION_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"symbol-identity payload label must be "
            f"{TEXT_SELF_OBSERVATION_PAYLOAD_LABEL!r} (its own declared byte "
            f"order), got {view.payload_label!r}")
    return symbol_identity_observation_values_from_payload(view.payload)


# ---------------------------------------------------------------------------
# 语句框架合同（``text-code-point-squashed-statement-frame-v1``）的声明常量
# ---------------------------------------------------------------------------
# 它自己的载荷种类（第 4 条的行 + 声明语句起始偏移行 + 声明槽位行）：一份载荷只
# 属于一个合同，拿错载荷一律失败闭合。
TEXT_STATEMENT_FRAME_PAYLOAD_KIND = (
    "unicode-code-points-self-observation-and-statement-frame-utf32le")
# 槽位数 = 环境验证器**自己声明**的最大语句段长度（`token_carry_limit`
# = 2 × operand_digit_limit + 2）。这里不重写那条公式：直接读验证器的声明，
# 因此"能承载一道本验证器认识的完整语句"这件事不会因为两处常量分叉而失效。
TEXT_STATEMENT_FRAME_SLOT_COUNT = int(_MathIndependentVerifier().token_carry_limit)
# 声明维名（规范顺序的一部分）。
TEXT_STATEMENT_FRAME_START_DIMENSION = "statement_start_offset"
TEXT_STATEMENT_FRAME_SYMBOL_PREFIX = "stmt_sym"
TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX = "stmt_cp"
# 第 5 条合同独有的载荷行：1 行声明语句起始偏移 + `TEXT_STATEMENT_FRAME_SLOT_COUNT`
# 行槽位。第 4 条的行（窗口 + 3 条自观察 + 1 条情境）原样在前。
TEXT_STATEMENT_FRAME_EXTRA_ROWS = 1 + TEXT_STATEMENT_FRAME_SLOT_COUNT
TEXT_STATEMENT_FRAME_TOTAL_ROWS = (
    TEXT_SYMBOL_IDENTITY_TOTAL_ROWS + TEXT_STATEMENT_FRAME_EXTRA_ROWS)


def statement_frame_payload_rows(window_codepoints: int) -> int:
    """语句框架载荷的行数：窗口行 + 第 4 条的行 + 起始偏移行 + 槽位行。"""
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return len(names) + TEXT_STATEMENT_FRAME_TOTAL_ROWS


def statement_frame_dimension_names(window_codepoints: int) -> tuple[str, ...]:
    """语句框架合同**独有**的维度名（规范顺序；声明、编码器与复算共用这一份）。

    槽位 r 的两维说的是**同一个码位**：``stmt_cp_%03d`` 是它按声明公式 squash 后的
    值，``stmt_sym_%02d`` 是它在声明符号域里的身份值。两条都给的理由与前四个合同
    同一条：squash 把本环境要产出的那 11 个符号压到学习分辨率之下，而符号身份值
    又对声明域之外的码位（例如 ``+``）恒为 0.0 —— 只给一条都会让"这一格是什么"
    在其中一半情形里不可读。**这里仍然只有位置与码位**：没有含义、没有答案、
    没有任何算式规则。
    """
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return (
        TEXT_STATEMENT_FRAME_START_DIMENSION,
        *(f"{TEXT_STATEMENT_FRAME_SYMBOL_PREFIX}_{index:02d}"
          for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
        *(f"{TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX}_{index:03d}"
          for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
    )


def statement_frame_declaration_parameters() -> dict[str, Any]:
    """语句框架合同的声明参数（写进描述符与复算规则；纯数据、可复算）。"""
    return {
        "statement_frame_slot_count": int(TEXT_STATEMENT_FRAME_SLOT_COUNT),
        "statement_frame_start_dimension": TEXT_STATEMENT_FRAME_START_DIMENSION,
        "statement_frame_symbol_dimensions": tuple(
            f"{TEXT_STATEMENT_FRAME_SYMBOL_PREFIX}_{index:02d}"
            for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
        "statement_frame_code_point_dimensions": tuple(
            f"{TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX}_{index:03d}"
            for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
        "statement_frame_rule": (
            "the statement-frame rows are the window rows **shifted so that the "
            "current statement's first code point is slot 0**: slot r = the window "
            "code point at offset (statement_start + r), 0 when that offset is "
            "outside the window, and the declared absent code in every slot when "
            "the current statement is not inside this frame; slot r is declared "
            "twice: stmt_cp_r = squash(code_point / intermediate_scale) and "
            "stmt_sym_r = the declared symbol identity of that same code point; "
            "statement_start_offset = statement_start / window_codepoints, or the "
            "declared absent value when the frame carries no statement. The "
            "statement itself is recognised by this environment's own verifier "
            "(one implementation) and this contract adds **position and code point "
            "only**: no meaning, no answer, no arithmetic rule"),
    }


def statement_frame_content_block(window_codepoints: int) -> dict[str, Any]:
    """本条通道**声明的内容块**：这一帧的"任务内容"那一族维（名 + 槽位下标）。

    它是 §AE 的 `block_source` 闭集里唯一那个来源（``declared-frame-content-block``）
    的**唯一实现**：声明入口给**维名与槽位下标**，主体侧只按位置与数值取用——
    `growth.py` 里没有一处认识"语句"、码位或任何语义。块 = 两个槽位族
    （``stmt_sym_r`` 与 ``stmt_cp_r`` 说的是同一个码位：前者是声明身份公式的值，
    后者是声明 squash 的值），按**声明顺序**列出，与
    `statement_frame_dimension_names` 的维序一致。

    ``extent``（对象长度）**不在**这里声明：它是**帧合同声明的位置事实**（见
    `object_extent_frame_declaration_parameters` 与 `pack_object_extent_frame_payload`），
    由环境自己的验证器给出。本函数只回答"哪些维属于这一帧的任务内容"。
    """
    code_point_dimension_names(window_codepoints)  # 复用参数校验
    return {
        "block_source": "declared-frame-content-block",
        "dimension_names": (
            *(f"{TEXT_STATEMENT_FRAME_SYMBOL_PREFIX}_{index:02d}"
              for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
            *(f"{TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX}_{index:03d}"
              for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
        ),
        "slot_indices": (
            *(index for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
            *(index for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)),
        ),
        "extent_source": "declared-object-extent",
        "extent_dimension": "declared_object_extent",
        "rule": (
            "the content block is this frame contract's own statement-frame slot "
            "dimensions, in declared order: the symbol-identity family then the "
            "code-point family, each slot r carrying the same code point of the "
            "current statement; the declared object extent L selects the slots "
            "that belong to the object (block = {d : slot(d) < L}), so the block "
            "holds the object's own content and never the following text that "
            "happens to sit in the remaining slots. Position and value only: no "
            "meaning, no answer, no arithmetic rule, and no vocabulary"),
    }


def _checked_statement_start(word: int, window: int) -> int | None:
    """载荷里的语句起始偏移行 → ``int``（窗口内偏移）或 ``None``（声明空值）。

    窗口外的偏移一律失败闭合：一行的取值只能落在声明的两个可能里（窗口内偏移，
    或声明空值码），没有第三种解释。
    """
    if word == TEXT_SELF_OBSERVATION_ABSENT_CODE:
        return None
    if word >= window:
        raise ObservationEncodingError(
            f"declared statement start offset {word!r} is outside the window "
            f"(0..{window - 1}) and is not the declared absent code")
    return int(word)


def pack_statement_frame_payload(
    code_points: Sequence[int], *,
    statement_start: int | None = None,
    produced_symbol: int | None = None,
    judged_symbol: int | None = None,
    verdict: str | None = None,
    statement_pending: bool = False,
) -> np.ndarray:
    """构造语句框架合同的原始载荷（``uint8[window+5+slots, 4]`` 小端 UTF-32 行）。

    - 前 ``window`` 行、3 条自观察行与情境行**逐位沿用**
      `pack_symbol_identity_payload` 的同一实现（不复制公式）；
    - 起始偏移行：``statement_start``（窗口内偏移）或**声明空值码**（这一帧里
      没有一个当前语句）；
    - 槽位行 r：窗口内 ``statement_start + r`` 处的码位；该偏移落在窗口之外时写
      ``0``（那里没有码位）；``statement_start is None`` 时所有槽位写声明空值码；
    - ``statement_pending`` 与 ``statement_start`` 是**两条各自声明的**事实：
      前者是"环境侧有一道完整语句当前成立"，后者是"它的第一个符号就在这一帧的
      这个偏移上"。语句当前成立但落在这一帧之外（例如读游标已经走过了它）时，
      前者的真与后者的空值同时出现——那是如实的事实组合，不是矛盾。
    """
    base = pack_symbol_identity_payload(
        code_points, produced_symbol=produced_symbol, judged_symbol=judged_symbol,
        verdict=verdict, statement_pending=statement_pending)
    window = int(base.shape[0]) - TEXT_SYMBOL_IDENTITY_TOTAL_ROWS
    if statement_start is not None:
        if isinstance(statement_start, bool) or not isinstance(statement_start, int):
            raise ObservationEncodingError(
                "statement_start must be an integer offset or None")
        if not 0 <= int(statement_start) < window:
            raise ObservationEncodingError(
                f"statement_start {statement_start!r} is outside the window "
                f"(0..{window - 1}); a frame can only carry a statement whose "
                "first code point is inside it")
    payload = np.zeros(
        (window + TEXT_STATEMENT_FRAME_TOTAL_ROWS, 4), dtype=np.uint8)
    payload[:base.shape[0]] = base
    start_row = window + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS
    start_word = (TEXT_SELF_OBSERVATION_ABSENT_CODE if statement_start is None
                  else int(statement_start))
    for byte in range(4):
        payload[start_row, byte] = (start_word >> (8 * byte)) & 0xFF
    if statement_start is not None:
        # 槽位行**只从已经打包好的窗口行**派生（不重读输入、不重算码位）：
        # 于是"槽位 r 就是窗口第 start+r 行"这件事在打包侧也是同一条实现。
        for slot in range(TEXT_STATEMENT_FRAME_SLOT_COUNT):
            offset = int(statement_start) + slot
            if offset >= window:
                break  # 其余槽位保持 0（那里没有码位）
            code = _payload_word(base[offset])
            row = start_row + 1 + slot
            for byte in range(4):
                payload[row, byte] = (code >> (8 * byte)) & 0xFF
    else:
        for slot in range(TEXT_STATEMENT_FRAME_SLOT_COUNT):
            row = start_row + 1 + slot
            for byte in range(4):
                payload[row, byte] = (
                    TEXT_SELF_OBSERVATION_ABSENT_CODE >> (8 * byte)) & 0xFF
    return payload


def statement_frame_observation_values_from_payload(
    payload: Any, *, window_codepoints: int | None = None,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """语句框架载荷 → 声明向量（编码器与复算共用的**唯一**公式实现）。

    前 521 维逐位沿用第 4 条合同的同一实现（`symbol_identity_observation_values
    _from_payload` 作用在同一份前段行上）；新增维按上面 ``statement_frame_rule``
    的声明公式给出。**一致性检查**：槽位 r 必须逐位等于窗口行
    ``statement_start + r`` 处的那一行（越界槽位必须为 0）——载荷是声明的确定性
    函数，对不上就是拿错了载荷，失败闭合而不是"尽量解释"。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != 4 \
            or array.shape[0] < 1:
        raise ObservationEncodingError(
            "a statement-frame payload must be a non-empty uint8[N, 4] code-unit "
            "array")
    rows = int(array.shape[0])
    window = (rows - TEXT_STATEMENT_FRAME_TOTAL_ROWS
              if window_codepoints is None else int(window_codepoints))
    if window < 1 or rows != window + TEXT_STATEMENT_FRAME_TOTAL_ROWS:
        raise ObservationEncodingError(
            f"statement-frame payload has {rows} rows but the declared window is "
            f"{window} code points (+{TEXT_SYMBOL_IDENTITY_TOTAL_ROWS} self/"
            "situation rows + statement-frame rows); a payload with another shape "
            "is not this contract's payload")
    values = symbol_identity_observation_values_from_payload(
        array[:window + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS],
        window_codepoints=window, mid_scale=mid_scale)
    start_row = window + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS
    start = _checked_statement_start(_payload_word(array[start_row]), window)
    symbol_names = [f"{TEXT_STATEMENT_FRAME_SYMBOL_PREFIX}_{index:02d}"
                    for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)]
    code_point_names = [f"{TEXT_STATEMENT_FRAME_CODE_POINT_PREFIX}_{index:03d}"
                        for index in range(TEXT_STATEMENT_FRAME_SLOT_COUNT)]
    if start is None:
        values[TEXT_STATEMENT_FRAME_START_DIMENSION] = (
            TEXT_SELF_OBSERVATION_ABSENT_VALUE)
        for name in (*symbol_names, *code_point_names):
            values[name] = TEXT_SELF_OBSERVATION_ABSENT_VALUE
        return values
    values[TEXT_STATEMENT_FRAME_START_DIMENSION] = start / float(window)
    for slot in range(TEXT_STATEMENT_FRAME_SLOT_COUNT):
        word = _payload_word(array[start_row + 1 + slot])
        if word == TEXT_SELF_OBSERVATION_ABSENT_CODE:
            raise ObservationEncodingError(
                "a statement-frame slot carries the declared absent code while the "
                "frame declares a statement start offset; the whole frame is "
                "absent or present, never half")
        code = _checked_code_point(word)
        offset = start + slot
        if offset < window:
            expected = _payload_word(array[offset])
            if code != expected:
                raise ObservationEncodingError(
                    f"statement-frame slot {slot} does not equal the window row at "
                    f"offset {offset}; the payload is not the declared deterministic "
                    "shift of this window")
        elif code != 0:
            raise ObservationEncodingError(
                f"statement-frame slot {slot} is past the window edge and must be 0")
        values[code_point_names[slot]] = squashed_code_point_value(
            code, mid_scale=mid_scale)
        values[symbol_names[slot]] = symbol_identity_value(code)
    return values


def statement_frame_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """语句框架合同（``text-code-point-squashed-statement-frame-v1``）的编码器。

    载荷种类/标签逐字核对（不许拿别的合同的载荷喂这条合同，反之亦然）。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_STATEMENT_FRAME_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"statement-frame encoder received payload kind {view.payload_kind!r}; "
            f"the declared kind is {TEXT_STATEMENT_FRAME_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_SELF_OBSERVATION_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"statement-frame payload label must be "
            f"{TEXT_SELF_OBSERVATION_PAYLOAD_LABEL!r} (its own declared byte "
            f"order), got {view.payload_label!r}")
    return statement_frame_observation_values_from_payload(view.payload)


# ---------------------------------------------------------------------------
# 时间线帧合同（``text-code-point-squashed-statement-frame-timeline-v1``）
# —— §AD（= §Z §5.2 的修法）：帧自报"它带的是哪一刻的事实"
# ---------------------------------------------------------------------------
# 为什么需要它（已实测，`reports/T/numbers.txt` 第 5 段）：帧里的四个判定指示维是
# **上一条转移的判定**（VERIFIED 的 30 行里 28 行 failed=1，只有 2 行 verified=1），
# 因为自观察行取的是"最近一条**已判定**产出 + 它的判定"，而判定在因果上晚于产出。
# ⇒ 帧带的判定**不是错的数，是晚了一格的数**；要修的不是"再读一次那个维"，而是
# **让帧自报它带的是哪一刻的判定**，并把判定从时间线按位置读出来（§5.2 第 2 条）。
#
# 本条合同 = 语句框架合同的**超集**，只多两行**位置事实**（与 `statement_start_offset`
# 同类：只给"是哪一个"，不给任何含义、答案或算式规则）：
#   row[window + STATEMENT_FRAME_TOTAL_ROWS + 0] = 这条判定判的是**哪条产出**的
#     耐久汇聚处记录下标，或声明空值码（还没有任何判定 / 取不到）；
#   row[window + STATEMENT_FRAME_TOTAL_ROWS + 1] = 这一帧被服务时的**单调时钟序号**
#     （身体自己数服务过的帧），或声明空值码（没有这一帧的序号）。
# 两条的数值映射是**声明的单调 squash** `v/(1+v)`（与码位同一条规范化形式），
# 逆映射 `v/(1-v)` 逐位可复算；原始整数另在帧自己的耐久事实块里逐字给出。
TEXT_TIMELINE_FRAME_PAYLOAD_KIND = (
    "unicode-code-points-self-observation-statement-frame-and-timeline-utf32le")
# 声明维名（规范顺序的一部分；**只**属于本条合同 —— 加进
# `self_observation_dimension_names()` 会同时改掉前四条合同的维序，那是违约）。
TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION = "self_judged_record_index"
TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION = "self_observation_clock"
# 本条合同独有的载荷行：两条位置事实行。语句框架的行原样在前。
TEXT_TIMELINE_FRAME_EXTRA_ROWS = 2
TEXT_TIMELINE_FRAME_TOTAL_ROWS = (
    TEXT_STATEMENT_FRAME_TOTAL_ROWS + TEXT_TIMELINE_FRAME_EXTRA_ROWS)


def timeline_position_value(position: int) -> float:
    """一条**非负位置事实**的声明数值映射：``v/(1+v)``（有界 ``[0, 1)``、严格单调）。

    与码位的 squash 是**同一个**规范化形式（``squash(v) = v/(1+|v|)``），因此本条合同
    不新增任何公式；逆映射是 ``v/(1-v)``。它是"第几个"的声明表示，不是任何语义。
    """
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ObservationEncodingError(
            "a timeline position fact must be a non-negative integer")
    scaled = float(position)
    return scaled / (1.0 + abs(scaled))


def timeline_frame_payload_rows(window_codepoints: int) -> int:
    """时间线帧载荷的行数：窗口行 + 语句框架的行 + 两条位置事实行。"""
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return len(names) + TEXT_TIMELINE_FRAME_TOTAL_ROWS


def timeline_frame_dimension_names(window_codepoints: int) -> tuple[str, ...]:
    """时间线帧合同**独有**的维度名（规范顺序；声明、编码器与复算共用这一份）。"""
    code_point_dimension_names(window_codepoints)  # 复用参数校验
    return (TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION,
            TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION)


def timeline_frame_declaration_parameters() -> dict[str, Any]:
    """时间线帧合同的声明参数（写进描述符与复算规则；纯数据、可复算）。"""
    return {
        "timeline_frame_extra_rows": int(TEXT_TIMELINE_FRAME_EXTRA_ROWS),
        "timeline_frame_total_rows": int(TEXT_TIMELINE_FRAME_TOTAL_ROWS),
        "timeline_frame_position_dimensions": list(
            timeline_frame_dimension_names(1)),
        "timeline_frame_position_rule": (
            "the timeline-frame contract adds exactly two declared POSITION rows "
            "to the statement-frame contract's rows, unchanged and in the same "
            "order: row[window+statement_frame_total_rows] = the durable sink "
            "record index that the recorded verdict actually judged (the row the "
            "verdict is ABOUT), or the declared absent code when there is no "
            "verdict or the record cannot be read; row[window+"
            "statement_frame_total_rows+1] = the monotonic ordinal of THIS frame "
            "(how many frames this body had served when this frame was served), "
            "or the declared absent code when there is no such ordinal; each row "
            "is mapped by the declared monotone squash v/(1+v) (inverse v/(1-v)), "
            "and the raw integers are written verbatim in the frame's own durable "
            "fact block. This contract adds POSITION ONLY: no meaning, no answer, "
            "no arithmetic rule, and it never rewrites another contract's rows"),
    }


def pack_timeline_frame_payload(
    code_points: Sequence[int], *,
    statement_start: int | None = None,
    produced_symbol: int | None = None,
    judged_symbol: int | None = None,
    verdict: str | None = None,
    statement_pending: bool = False,
    judged_record_index: int | None = None,
    observation_clock: int | None = None,
) -> np.ndarray:
    """构造时间线帧合同的原始载荷（语句框架载荷 + 两条位置事实行）。

    前段逐位沿用 `pack_statement_frame_payload` 的**同一实现**（不复制公式）；
    两条位置事实行各自是"一个非负整数或声明空值码"，绝不填 0 顶替。
    """
    base = pack_statement_frame_payload(
        code_points, statement_start=statement_start,
        produced_symbol=produced_symbol, judged_symbol=judged_symbol,
        verdict=verdict, statement_pending=statement_pending)
    window = int(base.shape[0]) - TEXT_STATEMENT_FRAME_TOTAL_ROWS
    payload = np.zeros(
        (window + TEXT_TIMELINE_FRAME_TOTAL_ROWS, 4), dtype=np.uint8)
    payload[:base.shape[0]] = base
    row = window + TEXT_STATEMENT_FRAME_TOTAL_ROWS
    for offset, raw in ((0, judged_record_index), (1, observation_clock)):
        if raw is None:
            word = TEXT_SELF_OBSERVATION_ABSENT_CODE
        else:
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
                raise ObservationEncodingError(
                    "a timeline position fact must be a non-negative integer or "
                    "None (the declared absent code)")
            word = int(raw)
            if word == TEXT_SELF_OBSERVATION_ABSENT_CODE:
                raise ObservationEncodingError(
                    f"the raw position {word!r} collides with the declared absent "
                    "code; a real position is never written as 'absent'")
        for byte in range(4):
            payload[row + offset, byte] = (word >> (8 * byte)) & 0xFF
    return payload


def timeline_frame_observation_values_from_payload(
    payload: Any, *, window_codepoints: int | None = None,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """时间线帧载荷 → 声明向量（编码器与复算共用的**唯一**公式实现）。

    前段逐位沿用语句框架合同的同一实现；两条位置事实行按声明映射给出，声明空值码
    ⇒ 声明空值 ``-1.0``。形状不符一律失败闭合（拿错载荷不解释）。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != 4 \
            or array.shape[0] < 1:
        raise ObservationEncodingError(
            "a timeline-frame payload must be a non-empty uint8[N, 4] code-unit "
            "array")
    rows = int(array.shape[0])
    window = (rows - TEXT_TIMELINE_FRAME_TOTAL_ROWS
              if window_codepoints is None else int(window_codepoints))
    if window < 1 or rows != window + TEXT_TIMELINE_FRAME_TOTAL_ROWS:
        raise ObservationEncodingError(
            f"timeline-frame payload has {rows} rows but the declared window is "
            f"{window} code points (+{TEXT_STATEMENT_FRAME_TOTAL_ROWS} "
            "statement-frame rows +"
            f"{TEXT_TIMELINE_FRAME_EXTRA_ROWS} position rows); a payload with "
            "another shape is not this contract's payload")
    values = statement_frame_observation_values_from_payload(
        array[:window + TEXT_STATEMENT_FRAME_TOTAL_ROWS],
        window_codepoints=window, mid_scale=mid_scale)
    row = window + TEXT_STATEMENT_FRAME_TOTAL_ROWS
    for offset, name in enumerate(timeline_frame_dimension_names(window)):
        word = _payload_word(array[row + offset])
        values[name] = (TEXT_SELF_OBSERVATION_ABSENT_VALUE
                        if word == TEXT_SELF_OBSERVATION_ABSENT_CODE
                        else timeline_position_value(word))
    return values


def timeline_frame_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """时间线帧合同（``…-statement-frame-timeline-v1``）的编码器。

    载荷种类/标签逐字核对（不许拿别的合同的载荷喂这条合同，反之亦然）。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_TIMELINE_FRAME_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"timeline-frame encoder received payload kind {view.payload_kind!r}; "
            f"the declared kind is {TEXT_TIMELINE_FRAME_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_SELF_OBSERVATION_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"timeline-frame payload label must be "
            f"{TEXT_SELF_OBSERVATION_PAYLOAD_LABEL!r} (its own declared byte "
            f"order), got {view.payload_label!r}")
    return timeline_frame_observation_values_from_payload(view.payload)


# ---------------------------------------------------------------------------
# 对象范围帧合同（``…-statement-frame-timeline-object-extent-v1``）
# —— §AE（= §Z §4.1/§4.2）：把**对象的范围**声明出来
# ---------------------------------------------------------------------------
# 本条合同 = 时间线帧合同的**严格超集**（它的行逐位在前、按同一实现打包；timeline
# 事实照旧可用），只多一行**位置事实**：
#   row[window + TIMELINE_FRAME_TOTAL_ROWS] = 当前语句的**码位数** L（= 环境自己的
#     验证器识别出的那道语句的长度，也就是"这一帧里属于这个对象的槽位有几个"），
#     或声明空值码（这一帧里没有当前语句 / 语句不在这一帧里）。
# L 的**唯一来源**是环境自己的验证器（`MathIndependentVerifier` 识别出的语句），
# **不是**主体侧的规则、不是统计量、不是任何可调参数；数值映射沿用时间线那一条
# **声明的单调 squash** `v/(1+v)`（逆映射 `v/(1-v)`），因此本条合同不新增任何公式。
# 它只给**位置**：没有含义、没有答案、没有算式规则、没有词表。
TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND = (
    "unicode-code-points-self-observation-statement-frame-timeline-and-object-"
    "extent-utf32le")
# 声明维名（规范顺序的一部分；**只**属于本条合同 —— 加进前六条任何一条的维序都是违约）。
TEXT_OBJECT_EXTENT_DIMENSION = "declared_object_extent"
# 本条合同独有的载荷行：一行对象长度。时间线帧的行原样在前。
TEXT_OBJECT_EXTENT_FRAME_EXTRA_ROWS = 1
TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS = (
    TEXT_TIMELINE_FRAME_TOTAL_ROWS + TEXT_OBJECT_EXTENT_FRAME_EXTRA_ROWS)


def object_extent_frame_payload_rows(window_codepoints: int) -> int:
    """对象范围帧载荷的行数：窗口行 + 时间线帧的行 + 一行对象长度。"""
    names = code_point_dimension_names(window_codepoints)  # 复用参数校验
    return len(names) + TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS


def object_extent_frame_dimension_names(window_codepoints: int) -> tuple[str, ...]:
    """对象范围帧合同**独有**的维度名（声明、编码器与复算共用这一份）。"""
    code_point_dimension_names(window_codepoints)  # 复用参数校验
    return (TEXT_OBJECT_EXTENT_DIMENSION,)


def object_extent_frame_declaration_parameters() -> dict[str, Any]:
    """对象范围帧合同的声明参数（写进描述符与复算规则；纯数据、可复算）。"""
    return {
        "object_extent_extra_rows": int(TEXT_OBJECT_EXTENT_FRAME_EXTRA_ROWS),
        "object_extent_total_rows": int(TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS),
        "object_extent_dimension": TEXT_OBJECT_EXTENT_DIMENSION,
        "object_extent_source": "declared-object-extent",
        "object_extent_rule": (
            "the object-extent contract adds exactly one declared POSITION row to "
            "the timeline-frame contract's rows, unchanged and in the same order: "
            "row[window+timeline_frame_total_rows] = the number of code points of "
            "the statement this environment's OWN verifier recognised in this frame "
            "(i.e. how many statement-frame slots belong to that object), or the "
            "declared absent code when this frame carries no statement / the "
            "statement is not inside this frame; the row is mapped by the declared "
            "monotone squash v/(1+v) (inverse v/(1-v)), the same declared mapping "
            "the timeline rows use, and the raw integer is written verbatim in the "
            "frame's own durable fact block. The length is a POSITION fact produced "
            "by the verifier, never a rule on the subject side and never a "
            "statistic; this contract adds POSITION ONLY: no meaning, no answer, no "
            "arithmetic rule, and it never rewrites another contract's rows"),
    }


def pack_object_extent_frame_payload(
    code_points: Sequence[int], *,
    statement_start: int | None = None,
    produced_symbol: int | None = None,
    judged_symbol: int | None = None,
    verdict: str | None = None,
    statement_pending: bool = False,
    judged_record_index: int | None = None,
    observation_clock: int | None = None,
    object_extent: int | None = None,
) -> np.ndarray:
    """构造对象范围帧合同的原始载荷（时间线帧载荷 + 一行对象长度）。

    前段逐位沿用 `pack_timeline_frame_payload` 的**同一实现**（不复制公式）；
    对象长度行是"一个正整数或声明空值码"，绝不填 0 顶替（0 长度的对象不存在）。
    """
    base = pack_timeline_frame_payload(
        code_points, statement_start=statement_start,
        produced_symbol=produced_symbol, judged_symbol=judged_symbol,
        verdict=verdict, statement_pending=statement_pending,
        judged_record_index=judged_record_index,
        observation_clock=observation_clock)
    window = int(base.shape[0]) - TEXT_TIMELINE_FRAME_TOTAL_ROWS
    payload = np.zeros(
        (window + TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS, 4), dtype=np.uint8)
    payload[:base.shape[0]] = base
    row = window + TEXT_TIMELINE_FRAME_TOTAL_ROWS
    if object_extent is None:
        word = TEXT_SELF_OBSERVATION_ABSENT_CODE
    else:
        if isinstance(object_extent, bool) or not isinstance(object_extent, int) \
                or object_extent < 1:
            raise ObservationEncodingError(
                "a declared object extent must be a positive integer or None (the "
                "declared absent code); zero is not a length of any object")
        word = int(object_extent)
        if word == TEXT_SELF_OBSERVATION_ABSENT_CODE:
            raise ObservationEncodingError(
                f"the raw object extent {word!r} collides with the declared absent "
                "code; a real length is never written as 'absent'")
    for byte in range(4):
        payload[row, byte] = (word >> (8 * byte)) & 0xFF
    return payload


def object_extent_frame_observation_values_from_payload(
    payload: Any, *, window_codepoints: int | None = None,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> dict[str, float]:
    """对象范围帧载荷 → 声明向量（编码器与复算共用的**唯一**公式实现）。

    前段逐位沿用时间线帧合同的同一实现；对象长度行按声明映射给出，声明空值码
    ⇒ 声明空值 ``-1.0``。形状不符一律失败闭合（拿错载荷不解释）。
    """
    array = np.asarray(payload)
    if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != 4 \
            or array.shape[0] < 1:
        raise ObservationEncodingError(
            "an object-extent-frame payload must be a non-empty uint8[N, 4] "
            "code-unit array")
    rows = int(array.shape[0])
    window = (rows - TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS
              if window_codepoints is None else int(window_codepoints))
    if window < 1 or rows != window + TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS:
        raise ObservationEncodingError(
            f"object-extent-frame payload has {rows} rows but the declared window "
            f"is {window} code points (+{TEXT_TIMELINE_FRAME_TOTAL_ROWS} "
            "timeline-frame rows +"
            f"{TEXT_OBJECT_EXTENT_FRAME_EXTRA_ROWS} object-extent rows); a payload "
            "with another shape is not this contract's payload")
    values = timeline_frame_observation_values_from_payload(
        array[:window + TEXT_TIMELINE_FRAME_TOTAL_ROWS],
        window_codepoints=window, mid_scale=mid_scale)
    row = window + TEXT_TIMELINE_FRAME_TOTAL_ROWS
    for offset, name in enumerate(object_extent_frame_dimension_names(window)):
        word = _payload_word(array[row + offset])
        values[name] = (TEXT_SELF_OBSERVATION_ABSENT_VALUE
                        if word == TEXT_SELF_OBSERVATION_ABSENT_CODE
                        else timeline_position_value(word))
    return values


def object_extent_frame_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """对象范围帧合同（``…-statement-frame-timeline-object-extent-v1``）的编码器。

    载荷种类/标签逐字核对（不许拿别的合同的载荷喂这条合同，反之亦然）。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"object-extent-frame encoder received payload kind "
            f"{view.payload_kind!r}; the declared kind is "
            f"{TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_SELF_OBSERVATION_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"object-extent-frame payload label must be "
            f"{TEXT_SELF_OBSERVATION_PAYLOAD_LABEL!r} (its own declared byte "
            f"order), got {view.payload_label!r}")
    return object_extent_frame_observation_values_from_payload(view.payload)


def build_declaration(
    *, window_codepoints: int, contract: str = TEXT_ENCODING_ID,
    scale: int = CODE_POINT_SCALE,
    mid_scale: int = TEXT_CODE_POINT_MID_SCALE,
) -> ObservationEncodingDeclaration:
    """构造文字通道的观察编码声明（纯数据；参数即复算规则）。

    两个合同各自的声明（缺省仍是**旧合同**，因此既有调用逐位不变）：

    - ``contract=TEXT_ENCODING_ID``（旧）：``value = code_point / scale``。尺度必须
      至少覆盖整个标量值域，否则声明里的 ``value_range=(0, 1)`` 就会与真实编码值
      不符（一个"声明的范围比实际窄"的声明是错的，必须拒绝）；
    - ``contract=TEXT_SQUASHED_ENCODING_ID``（新）：
      ``value = squash(code_point / K)``，K 是**声明常量** ``mid_scale``。新合同不
      接受旧合同的尺度参数（不许静默忽略一个不在用的声明参数）。

    未知合同 id 一律失败闭合：一张按旧合同长出来的根不能被新合同前向，反之亦然。
    """
    names = code_point_dimension_names(window_codepoints)
    if contract == TEXT_ENCODING_ID:
        if isinstance(scale, bool) or not isinstance(scale, int) \
                or scale < MAX_CODE_POINT + 1:
            raise ObservationEncodingError(
                "code_point_scale must be an integer at least 0x110000 so that the "
                "declared value range [0, 1] covers every code point")
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_ENCODING_ID,
            schema=TEXT_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=names,
            value_range=(0.0, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_ENCODING_ID,
                "code_point_scale": int(scale),
                "normalization": "code_point/scale",
                "payload_layout": "uint8[N,4] utf-32-le",
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
            },
            payload_kind=TEXT_PAYLOAD_KIND,
            recompute=("value[k] = code_point[k] / code_point_scale where "
                       "code_point[k] is the k-th raw Unicode code point of the "
                       "window, decoded from the payload's little-endian UTF-32 "
                       "code units"),
        )
    if contract == TEXT_SQUASHED_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the squashed contract does not use code_point_scale; a declared "
                "parameter that is not part of the contract is refused, never "
                "silently ignored")
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_SQUASHED_ENCODING_ID,
            schema=TEXT_SQUASHED_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=names,
            value_range=(0.0, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_SQUASHED_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "value_bound": ("code_point/(intermediate_scale+code_point); the "
                                "supremum 1.0 is not attained for any Unicode "
                                "scalar value"),
                "payload_layout": "uint8[N,4] utf-32-le",
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
            },
            payload_kind=TEXT_PAYLOAD_KIND,
            recompute=("value[k] = squash(code_point[k] / intermediate_scale) = "
                       "code_point[k] / (intermediate_scale + code_point[k]) where "
                       "code_point[k] is the k-th raw Unicode code point of the "
                       "window, decoded from the payload's little-endian UTF-32 "
                       "code units, and intermediate_scale is the declared "
                       "constant parameter"),
        )
    if contract == TEXT_SELF_OBSERVATION_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the self-observation contract does not use code_point_scale; a "
                "declared parameter that is not part of the contract is refused, "
                "never silently ignored")
        self_names = self_observation_dimension_names()
        rows = len(names) + TEXT_SELF_OBSERVATION_SELF_ROWS
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_SELF_OBSERVATION_ENCODING_ID,
            schema=TEXT_SELF_OBSERVATION_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=(*names, *self_names),
            # 真实码位/指示值都落在 [0, 1]；下界留给**声明空值** -1.0（"无产出/
            # 未判定"），它与任何真实值都不相同。
            value_range=(TEXT_SELF_OBSERVATION_ABSENT_VALUE, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_SELF_OBSERVATION_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "payload_layout": (
                    f"uint8[{rows},4] utf-32-le rows: rows[0:window] = the raw "
                    f"window code points; row[window] = the code point of the "
                    f"most recent durable production or {TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} "
                    f"(declared absent); row[window+1] = the code point of the most "
                    f"recent **judged** production or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent); "
                    f"row[window+2] = that production's verdict code "
                    f"({', '.join(f'{name}={code}' for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items()))}) "
                    f"or {TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent)"),
                # **声明的**"载荷前多少行是世界"：自观察行不计入世界变化判据。
                "world_rows": int(window_codepoints),
                "self_rows": int(TEXT_SELF_OBSERVATION_SELF_ROWS),
                "absent_code": int(TEXT_SELF_OBSERVATION_ABSENT_CODE),
                "absent_value": float(TEXT_SELF_OBSERVATION_ABSENT_VALUE),
                "verdict_codes": tuple(
                    f"{name}={code}"
                    for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items())),
                "self_dimensions": self_names,
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
                "self_observation_rule": (
                    "the self rows carry only durable, externally checkable facts: "
                    "the produced symbol is re-read from the append-only sink at "
                    "its byte offset; the judged symbol and its verdict are the "
                    "environment's own recorded judgement of that exact durable "
                    "record (a verdict is causally later than its production, so "
                    "the judged row may name an older record than the produced "
                    "row); a missing production or verdict is written as the "
                    "declared absent code, never as a fabricated zero"),
            },
            payload_kind=TEXT_SELF_OBSERVATION_PAYLOAD_KIND,
            recompute=(
                "value[cp_k] = squash(code_point[k] / intermediate_scale) = "
                "code_point[k] / (intermediate_scale + code_point[k]) for the "
                "window rows; value[self_produced_symbol] and "
                "value[self_judged_symbol] = the declared absent value when their "
                "row equals the declared absent code, else "
                "squash(row / intermediate_scale); exactly one of "
                "(self_verdict_none, self_verdict_verified, self_verdict_failed, "
                "self_verdict_inconclusive) is 1.0 according to the verdict code "
                "in row[window+2] (the declared absent code selects "
                "self_verdict_none), and every other verdict indicator is 0.0; "
                "each row is four little-endian bytes"),
            world_rows=int(window_codepoints),
        )
    if contract == TEXT_SYMBOL_IDENTITY_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the symbol-identity contract does not use code_point_scale; a "
                "declared parameter that is not part of the contract is refused, "
                "never silently ignored")
        self_names = self_observation_dimension_names()
        identity_names = symbol_identity_dimension_names_all(window_codepoints)
        rows = len(names) + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_SYMBOL_IDENTITY_ENCODING_ID,
            schema=TEXT_SYMBOL_IDENTITY_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=(*names, *symbol_identity_dimension_names(
                window_codepoints), *self_names, *identity_names,
                TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION),
            value_range=(TEXT_SYMBOL_IDENTITY_ABSENT_VALUE, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_SYMBOL_IDENTITY_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "payload_layout": (
                    f"uint8[{rows},4] utf-32-le rows: rows[0:window] = the raw "
                    f"window code points; row[window] = the code point of the "
                    f"most recent durable production or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent); "
                    f"row[window+1] = the code point of the most recent **judged** "
                    f"production or {TEXT_SELF_OBSERVATION_ABSENT_CODE:#x}; "
                    f"row[window+2] = that production's verdict code "
                    f"({', '.join(f'{name}={code}' for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items()))}) "
                    f"or {TEXT_SELF_OBSERVATION_ABSENT_CODE:#x}; "
                    f"row[window+{int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET)}] "
                    f"= the declared situation code "
                    f"({TEXT_SITUATION_NO_STATEMENT} = no complete statement is "
                    f"current, {TEXT_SITUATION_STATEMENT_PENDING} = a complete "
                    "statement is current)"),
                "world_rows": int(window_codepoints),
                "self_rows": int(TEXT_SELF_OBSERVATION_SELF_ROWS),
                "absent_code": int(TEXT_SELF_OBSERVATION_ABSENT_CODE),
                "absent_value": float(TEXT_SELF_OBSERVATION_ABSENT_VALUE),
                "verdict_codes": tuple(
                    f"{name}={code}"
                    for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items())),
                "self_dimensions": (*self_names, *identity_names,
                                    TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION),
                **symbol_identity_declaration_parameters(),
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
                "self_observation_rule": (
                    "the self rows carry only durable, externally checkable facts: "
                    "the produced symbol is re-read from the append-only sink at "
                    "its byte offset; the judged symbol and its verdict are the "
                    "environment's own recorded judgement of that exact durable "
                    "record (a verdict is causally later than its production, so "
                    "the judged row may name an older record than the produced "
                    "row); a missing production or verdict is written as the "
                    "declared absent code, never as a fabricated zero"),
                "symbol_identity_rule": (
                    "every window row, and both self symbol rows, additionally "
                    "carry the declared symbol identity of that exact code point: "
                    "(index_in_declared_symbol_domain + 1)/(domain_width + 1) when "
                    "the code point is one of the declared production symbols, "
                    "0.0 when it is not (declared 'outside'), and the declared "
                    "absent value when there is no such symbol fact at all; this "
                    "is a declared numeric mapping of one code point, never a "
                    "vocabulary or a semantic table"),
            },
            payload_kind=TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND,
            recompute=(
                "value[cp_k] = squash(code_point[k] / intermediate_scale) for the "
                "window rows; value[sym_k] = the declared symbol identity of "
                "code_point[k]; value[self_produced_symbol] and "
                "value[self_judged_symbol] = the declared absent value when their "
                "row equals the declared absent code, else "
                "squash(row / intermediate_scale); "
                "value[self_produced_symbol_identity] and "
                "value[self_judged_symbol_identity] = the declared absent value "
                "when their row equals the declared absent code, else the declared "
                "symbol identity of that code point; exactly one of "
                "(self_verdict_none, self_verdict_verified, self_verdict_failed, "
                "self_verdict_inconclusive) is 1.0 according to the verdict code "
                f"in row[window+2], and value[{TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION}] "
                f"is 1.0 exactly when the declared situation code in "
                f"row[window+{int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET)}] is "
                f"{TEXT_SITUATION_STATEMENT_PENDING}; each row is four "
                "little-endian bytes"),
            world_rows=int(window_codepoints),
        )
    if contract == TEXT_STATEMENT_FRAME_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the statement-frame contract does not use code_point_scale; a "
                "declared parameter that is not part of the contract is refused, "
                "never silently ignored")
        self_names = self_observation_dimension_names()
        identity_names = symbol_identity_dimension_names_all(window_codepoints)
        frame_names = statement_frame_dimension_names(window_codepoints)
        rows = len(names) + TEXT_STATEMENT_FRAME_TOTAL_ROWS
        frame = statement_frame_declaration_parameters()
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_STATEMENT_FRAME_ENCODING_ID,
            schema=TEXT_STATEMENT_FRAME_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=(*names, *symbol_identity_dimension_names(
                window_codepoints), *self_names, *identity_names,
                TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION, *frame_names),
            value_range=(TEXT_SYMBOL_IDENTITY_ABSENT_VALUE, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_STATEMENT_FRAME_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "payload_layout": (
                    f"uint8[{rows},4] utf-32-le rows: the symbol-identity "
                    "contract's rows unchanged (window code points; the three self "
                    "observation rows; the declared situation code), then "
                    f"row[window+{TEXT_SYMBOL_IDENTITY_TOTAL_ROWS}] = the declared "
                    "statement start offset inside the window or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent), then "
                    f"{TEXT_STATEMENT_FRAME_SLOT_COUNT} slot rows: slot r = the "
                    "window code point at (statement_start + r), 0 when that offset "
                    "is outside the window, or the declared absent code in every "
                    "slot when the start offset is absent"),
                "world_rows": int(window_codepoints),
                "self_rows": int(TEXT_SELF_OBSERVATION_SELF_ROWS),
                "absent_code": int(TEXT_SELF_OBSERVATION_ABSENT_CODE),
                "absent_value": float(TEXT_SELF_OBSERVATION_ABSENT_VALUE),
                "verdict_codes": tuple(
                    f"{name}={code}"
                    for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items())),
                "self_dimensions": (*self_names, *identity_names,
                                    TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION,
                                    *frame_names),
                **symbol_identity_declaration_parameters(),
                **frame,
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
                "self_observation_rule": (
                    "the self rows carry only durable, externally checkable facts: "
                    "the produced symbol is re-read from the append-only sink at "
                    "its byte offset; the judged symbol and its verdict are the "
                    "environment's own recorded judgement of that exact durable "
                    "record (a verdict is causally later than its production, so "
                    "the judged row may name an older record than the produced "
                    "row); a missing production or verdict is written as the "
                    "declared absent code, never as a fabricated zero"),
                "symbol_identity_rule": (
                    "every window row, and both self symbol rows, additionally "
                    "carry the declared symbol identity of that exact code point: "
                    "(index_in_declared_symbol_domain + 1)/(domain_width + 1) when "
                    "the code point is one of the declared production symbols, "
                    "0.0 when it is not (declared 'outside'), and the declared "
                    "absent value when there is no such symbol fact at all; this "
                    "is a declared numeric mapping of one code point, never a "
                    "vocabulary or a semantic table"),
            },
            payload_kind=TEXT_STATEMENT_FRAME_PAYLOAD_KIND,
            recompute=(
                "value[cp_k] = squash(code_point[k] / intermediate_scale) for the "
                "window rows; value[sym_k] = the declared symbol identity of "
                "code_point[k]; value[self_produced_symbol] and "
                "value[self_judged_symbol] = the declared absent value when their "
                "row equals the declared absent code, else "
                "squash(row / intermediate_scale); "
                "value[self_produced_symbol_identity] and "
                "value[self_judged_symbol_identity] = the declared absent value "
                "when their row equals the declared absent code, else the declared "
                "symbol identity of that code point; exactly one of "
                "(self_verdict_none, self_verdict_verified, self_verdict_failed, "
                "self_verdict_inconclusive) is 1.0 according to the verdict code "
                f"in row[window+2], and value[{TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION}] "
                f"is 1.0 exactly when the declared situation code in "
                f"row[window+{int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET)}] is "
                f"{TEXT_SITUATION_STATEMENT_PENDING}; "
                f"value[{TEXT_STATEMENT_FRAME_START_DIMENSION}] = "
                "statement_start / window_codepoints when the start row holds an "
                "offset inside the window, else the declared absent value and every "
                "statement-frame slot dimension is the declared absent value; "
                "otherwise value[stmt_cp_r] = squash(code_point_at(statement_start + "
                "r) / intermediate_scale) and value[stmt_sym_r] = the declared "
                "symbol identity of that same code point (0.0 for the code point 0 "
                "in slots past the window edge; a slot past the edge must be 0); "
                "every slot row must equal the window row it is declared to be the "
                "shift of; each row is four little-endian bytes"),
            world_rows=int(window_codepoints),
        )
    if contract == TEXT_TIMELINE_FRAME_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the timeline-frame contract does not use code_point_scale; a "
                "declared parameter that is not part of the contract is refused, "
                "never silently ignored")
        self_names = self_observation_dimension_names()
        identity_names = symbol_identity_dimension_names_all(window_codepoints)
        frame_names = statement_frame_dimension_names(window_codepoints)
        position_names = timeline_frame_dimension_names(window_codepoints)
        rows = len(names) + TEXT_TIMELINE_FRAME_TOTAL_ROWS
        frame = statement_frame_declaration_parameters()
        position = timeline_frame_declaration_parameters()
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_TIMELINE_FRAME_ENCODING_ID,
            schema=TEXT_TIMELINE_FRAME_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=(*names, *symbol_identity_dimension_names(
                window_codepoints), *self_names, *identity_names,
                TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION, *frame_names,
                *position_names),
            value_range=(TEXT_SYMBOL_IDENTITY_ABSENT_VALUE, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_TIMELINE_FRAME_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "payload_layout": (
                    f"uint8[{rows},4] utf-32-le rows: the statement-frame "
                    "contract's rows unchanged and in the same order, then "
                    f"row[window+{TEXT_STATEMENT_FRAME_TOTAL_ROWS}] = the durable "
                    "sink record index the recorded verdict actually judged or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent), then "
                    f"row[window+{TEXT_STATEMENT_FRAME_TOTAL_ROWS + 1}] = the "
                    "monotonic ordinal of this served frame or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent)"),
                "world_rows": int(window_codepoints),
                "self_rows": int(TEXT_SELF_OBSERVATION_SELF_ROWS),
                "absent_code": int(TEXT_SELF_OBSERVATION_ABSENT_CODE),
                "absent_value": float(TEXT_SELF_OBSERVATION_ABSENT_VALUE),
                "verdict_codes": tuple(
                    f"{name}={code}"
                    for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items())),
                "self_dimensions": (*self_names, *identity_names,
                                    TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION,
                                    *frame_names, *position_names),
                **symbol_identity_declaration_parameters(),
                **frame,
                **position,
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
                "self_observation_rule": (
                    "the self rows carry only durable, externally checkable facts: "
                    "the produced symbol is re-read from the append-only sink at "
                    "its byte offset; the judged symbol and its verdict are the "
                    "environment's own recorded judgement of that exact durable "
                    "record (a verdict is causally later than its production, so "
                    "the judged row may name an older record than the produced "
                    "row); a missing production or verdict is written as the "
                    "declared absent code, never as a fabricated zero; the two "
                    "timeline position rows make 'which moment does this frame "
                    "carry' itself a declared, recomputable fact"),
                "symbol_identity_rule": (
                    "every window row, and both self symbol rows, additionally "
                    "carry the declared symbol identity of that exact code point: "
                    "(index_in_declared_symbol_domain + 1)/(domain_width + 1) when "
                    "the code point is one of the declared production symbols, "
                    "0.0 when it is not (declared 'outside'), and the declared "
                    "absent value when there is no such symbol fact at all; this "
                    "is a declared numeric mapping of one code point, never a "
                    "vocabulary or a semantic table"),
            },
            payload_kind=TEXT_TIMELINE_FRAME_PAYLOAD_KIND,
            recompute=(
                "value[cp_k] = squash(code_point[k] / intermediate_scale) for the "
                "window rows; value[sym_k] = the declared symbol identity of "
                "code_point[k]; value[self_produced_symbol] and "
                "value[self_judged_symbol] = the declared absent value when their "
                "row equals the declared absent code, else "
                "squash(row / intermediate_scale); "
                "value[self_produced_symbol_identity] and "
                "value[self_judged_symbol_identity] = the declared absent value "
                "when their row equals the declared absent code, else the declared "
                "symbol identity of that code point; exactly one of "
                "(self_verdict_none, self_verdict_verified, self_verdict_failed, "
                "self_verdict_inconclusive) is 1.0 according to the verdict code "
                f"in row[window+2], and value[{TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION}] "
                f"is 1.0 exactly when the declared situation code in "
                f"row[window+{int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET)}] is "
                f"{TEXT_SITUATION_STATEMENT_PENDING}; "
                f"value[{TEXT_STATEMENT_FRAME_START_DIMENSION}] = "
                "statement_start / window_codepoints when the start row holds an "
                "offset inside the window, else the declared absent value and every "
                "statement-frame slot dimension is the declared absent value; "
                "otherwise value[stmt_cp_r] = squash(code_point_at(statement_start + "
                "r) / intermediate_scale) and value[stmt_sym_r] = the declared "
                "symbol identity of that same code point (0.0 for the code point 0 "
                "in slots past the window edge; a slot past the edge must be 0); "
                "every slot row must equal the window row it is declared to be the "
                f"shift of; value[{TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION}] and "
                f"value[{TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION}] = the "
                "declared absent value when their row equals the declared absent "
                "code, else v/(1+v) of that row's non-negative integer (inverse "
                "v/(1-v)); each row is four little-endian bytes"),
            world_rows=int(window_codepoints),
        )
    if contract == TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID:
        resolved_mid = _checked_mid_scale(mid_scale)
        if scale != CODE_POINT_SCALE:
            raise ObservationEncodingError(
                "the object-extent-frame contract does not use code_point_scale; a "
                "declared parameter that is not part of the contract is refused, "
                "never silently ignored")
        self_names = self_observation_dimension_names()
        identity_names = symbol_identity_dimension_names_all(window_codepoints)
        frame_names = statement_frame_dimension_names(window_codepoints)
        position_names = timeline_frame_dimension_names(window_codepoints)
        extent_names = object_extent_frame_dimension_names(window_codepoints)
        rows = len(names) + TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS
        frame = statement_frame_declaration_parameters()
        position = timeline_frame_declaration_parameters()
        extent = object_extent_frame_declaration_parameters()
        content_block = statement_frame_content_block(window_codepoints)
        return ObservationEncodingDeclaration(
            encoding_id=TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID,
            schema=TEXT_OBJECT_EXTENT_FRAME_ENCODING_SCHEMA,
            unit="unicode_code_point",
            dimension_names=(*names, *symbol_identity_dimension_names(
                window_codepoints), *self_names, *identity_names,
                TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION, *frame_names,
                *position_names, *extent_names),
            value_range=(TEXT_SYMBOL_IDENTITY_ABSENT_VALUE, 1.0),
            parameters={
                "window_codepoints": int(window_codepoints),
                "contract": TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID,
                "intermediate_scale": int(resolved_mid),
                "normalization": TEXT_SQUASHED_NORMALIZATION,
                "payload_layout": (
                    f"uint8[{rows},4] utf-32-le rows: the timeline-frame contract's "
                    "rows unchanged and in the same order, then "
                    f"row[window+{TEXT_TIMELINE_FRAME_TOTAL_ROWS}] = the number of "
                    "code points of the statement this environment's own verifier "
                    "recognised in this frame (how many statement-frame slots "
                    f"belong to that object) or "
                    f"{TEXT_SELF_OBSERVATION_ABSENT_CODE:#x} (declared absent)"),
                "world_rows": int(window_codepoints),
                "self_rows": int(TEXT_SELF_OBSERVATION_SELF_ROWS),
                "absent_code": int(TEXT_SELF_OBSERVATION_ABSENT_CODE),
                "absent_value": float(TEXT_SELF_OBSERVATION_ABSENT_VALUE),
                "verdict_codes": tuple(
                    f"{name}={code}"
                    for name, code in sorted(TEXT_SELF_OBSERVATION_VERDICT_CODES.items())),
                "self_dimensions": (*self_names, *identity_names,
                                    TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION,
                                    *frame_names, *position_names, *extent_names),
                **symbol_identity_declaration_parameters(),
                **frame,
                **position,
                **extent,
                # 声明的内容块（§AE）：**只给维名与槽位下标**（主体侧按位置取值，
                # 不认识任何模态/语义）。它只出现在本条合同里（前六条合同的声明
                # 逐字不变）。
                "content_block_source": content_block["block_source"],
                "content_block_dimensions": tuple(content_block["dimension_names"]),
                "content_block_slot_indices": tuple(
                    int(slot) for slot in content_block["slot_indices"]),
                "content_block_extent_source": content_block["extent_source"],
                "content_block_extent_dimension": content_block["extent_dimension"],
                "content_block_rule": content_block["rule"],
                "window_rule": ("a frame is the next complete window of the source "
                                "stream; a short tail is not an observation and is "
                                "never padded"),
                "self_observation_rule": (
                    "the self rows carry only durable, externally checkable facts: "
                    "the produced symbol is re-read from the append-only sink at "
                    "its byte offset; the judged symbol and its verdict are the "
                    "environment's own recorded judgement of that exact durable "
                    "record (a verdict is causally later than its production, so "
                    "the judged row may name an older record than the produced "
                    "row); a missing production or verdict is written as the "
                    "declared absent code, never as a fabricated zero; the two "
                    "timeline position rows make 'which moment does this frame "
                    "carry' itself a declared, recomputable fact, and the object "
                    "extent row makes 'how far does the object reach inside this "
                    "frame' the same kind of declared fact"),
                "symbol_identity_rule": (
                    "every window row, and both self symbol rows, additionally "
                    "carry the declared symbol identity of that exact code point: "
                    "(index_in_declared_symbol_domain + 1)/(domain_width + 1) when "
                    "the code point is one of the declared production symbols, "
                    "0.0 when it is not (declared 'outside'), and the declared "
                    "absent value when there is no such symbol fact at all; this "
                    "is a declared numeric mapping of one code point, never a "
                    "vocabulary or a semantic table"),
            },
            payload_kind=TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND,
            recompute=(
                "value[cp_k] = squash(code_point[k] / intermediate_scale) for the "
                "window rows; value[sym_k] = the declared symbol identity of "
                "code_point[k]; value[self_produced_symbol] and "
                "value[self_judged_symbol] = the declared absent value when their "
                "row equals the declared absent code, else "
                "squash(row / intermediate_scale); "
                "value[self_produced_symbol_identity] and "
                "value[self_judged_symbol_identity] = the declared absent value "
                "when their row equals the declared absent code, else the declared "
                "symbol identity of that code point; exactly one of "
                "(self_verdict_none, self_verdict_verified, self_verdict_failed, "
                "self_verdict_inconclusive) is 1.0 according to the verdict code "
                f"in row[window+2], and value[{TEXT_SYMBOL_IDENTITY_SITUATION_DIMENSION}] "
                f"is 1.0 exactly when the declared situation code in "
                f"row[window+{int(TEXT_SYMBOL_IDENTITY_SITUATION_ROW_OFFSET)}] is "
                f"{TEXT_SITUATION_STATEMENT_PENDING}; "
                f"value[{TEXT_STATEMENT_FRAME_START_DIMENSION}] = "
                "statement_start / window_codepoints when the start row holds an "
                "offset inside the window, else the declared absent value and every "
                "statement-frame slot dimension is the declared absent value; "
                "otherwise value[stmt_cp_r] = squash(code_point_at(statement_start + "
                "r) / intermediate_scale) and value[stmt_sym_r] = the declared "
                "symbol identity of that same code point (0.0 for the code point 0 "
                "in slots past the window edge; a slot past the edge must be 0); "
                "every slot row must equal the window row it is declared to be the "
                f"shift of; value[{TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION}] and "
                f"value[{TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION}] = the "
                "declared absent value when their row equals the declared absent "
                "code, else v/(1+v) of that row's non-negative integer (inverse "
                f"v/(1-v)); value[{TEXT_OBJECT_EXTENT_DIMENSION}] = the declared "
                "absent value when its row equals the declared absent code, else "
                "v/(1+v) of that row's positive integer (inverse v/(1-v)); the "
                "declared content block of this contract is "
                "`statement_frame_content_block(window_codepoints)` and the declared "
                "object extent selects the block's slots (slot(d) < L); each row is "
                "four little-endian bytes"),
            world_rows=int(window_codepoints),
        )
    raise ObservationEncodingError(
        f"unknown text encoding contract {contract!r}; declared contracts are "
        f"{list(TEXT_ENCODING_IDS)} (a different contract must never reuse the "
        "declaration of another one)")

def _text_payload_code_points(view: ObservationPayloadView) -> tuple[int, ...]:
    """只读视图里的**原始载荷** → 码位序列（两个合同共用的载荷检查）。

    载荷种类必须逐字等于本通道声明的种类，载荷标签必须是本通道自己的字节序标签；
    任何不符都抛错（由主体层的 `validate_encoded_observation` 再次逐维校验）。
    """
    if not isinstance(view, ObservationPayloadView):
        raise ObservationEncodingError(
            "text encoder requires an ObservationPayloadView")
    if view.payload_kind != TEXT_PAYLOAD_KIND:
        raise ObservationEncodingError(
            f"text encoder received payload kind {view.payload_kind!r}; the "
            f"declared text payload kind is {TEXT_PAYLOAD_KIND!r}")
    if view.payload_label != TEXT_PAYLOAD_LABEL:
        raise ObservationEncodingError(
            f"text payload label must be {TEXT_PAYLOAD_LABEL!r} "
            f"(its own declared byte order), got {view.payload_label!r}")
    return unpack_code_points(view.payload)


def text_observation_encoder(view: ObservationPayloadView) -> Mapping[str, float]:
    """旧合同（``text-unicode-code-point-v1``）的编码器实现（逐位不变）。"""
    return observation_values_from_code_points(_text_payload_code_points(view))


def squashed_text_observation_encoder(
    view: ObservationPayloadView,
) -> Mapping[str, float]:
    """新合同（``text-code-point-squashed-v1``）的编码器实现。

    与旧编码器是**两个登记项**：各自的 id 取各自的实现，任何一方都绝不冒充另一方。
    """
    return squashed_observation_values_from_code_points(
        _text_payload_code_points(view))


def payload_content_digest(payload: Any) -> str:
    """一帧原始载荷的内容摘要（帧身份可复算：同一串码位 → 同一摘要）。"""
    array = np.ascontiguousarray(np.asarray(payload))
    return hashlib.sha256(array.tobytes()).hexdigest()
