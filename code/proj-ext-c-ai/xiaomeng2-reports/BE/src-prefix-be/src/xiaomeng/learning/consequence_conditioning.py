# -*- coding: utf-8 -*-
"""情境条件化的**后果**结构：``(情境身份, 动作身份) -> 判定分布``。

**它是什么（以及为什么需要它）**

文字通道的既有学习目标是"预测下一段观察"，而那条通道的产出写进 append-only 汇聚处、
教材只读，因此同一动作身份下的观察帧不携带任何动作后果（置换检验：组内距离
0.1671 ≈ 零分布 0.1692）。真正稠密、真实、可外部核对的动作后果是**环境验证器自己的
三值判定**（``VERIFIED`` / ``FAILED`` / ``INCONCLUSIVE``），它此前只被
`neural/drive.py` 的后果门按**精确动作身份**统计（``verified/entries`` 比例），
**不按情境条件化**——于是主体学不到"这段文字下我吐这个符号会得到什么判定"。

本模块声明这条结构本身，并给出它的**唯一一份**实现：

.. code-block:: text

    情境身份   = 观察帧自己声明的目标身份（core.target_identity 的
                 body-declared-target-v1；文字通道的实现是声明分册的
                 source-segment:<index>:<sha256(标题)[:16]>）
    动作身份   = 精确的参数级动作身份（core.action_identity 的规范摘要）
    后果       = 那条产出被环境验证器判定的既有结论（三值之一）

    结构：situation_evidence[situation][action_id] = 三个判定各自的条数

**只用真实判定更新，缺就声明缺（失败闭合）**

- 每条记录的信任规则与既有后果门**同一条**：必须带显式的核心动作身份 schema、
  必须是字符串 ``action_id``、且 ``action_id`` 完全相等；
- 判定 token 必须是**已声明的三值之一**；任何其它取值（含缺失、``UNVERIFIED``）
  记入 ``undeclared_verdicts`` 并且**对这条结构零贡献**——没有判定就没有学分；
- 情境身份必须是**已声明的**目标身份（``is_declared_target_identity``）：运行级
  常量、空串、``target:undeclared`` 都不是情境，因此**不构成一次条件化更新**，
  该候选的偏好如实为 0.0（声明缺失，而不是拿 0 冒充一个"中性判定"）；
- 情境里没有该身份的判定记录时同样没有任何偏好（0.0）：这是"在这个情境下还没有
  任何真实后果"，不是"中性"。

**偏好如何参与选择（不是放宽任何门）**

结构本身只被读取。选择侧读出的偏好是

.. code-block:: text

    preference = (VERIFIED - FAILED) / (VERIFIED + FAILED + INCONCLUSIVE)  in [-1, 1]

它作为一条**新增的、有界的声明偏好项**参与 Drive 的打分（与既有的"记录事实
偏好"同一类东西：都是从耐久证据池读出的偏好，不是新状态、不是黑名单）：

- 既有后果门（``DriveSelector._consequence_basis`` 的 factor 与
  ``_consequence_fatigue_floor`` 的上限）**一行不改**：它的输入、公式、取值都还是
  按精确动作身份的原始统计；
- 正偏好只可能出现在"该情境里**真的**有过一条 VERIFIED"时（``verified > 0``）；
  而那正是既有后果门解除上限的同一条件（身份级 ``verified > 0``）——因此新增项
  永远不会把一个"试过且从未被验证"的身份抬过它的上限；
- 负偏好有界：它最多吃掉该候选**自己可达正质量**的
  ``SITUATION_PENALTY_MAX_FRACTION``，所以它绝不会把整池候选压成非正、也不会
  制造"永久沉默"（真机 ``data/text-pilot-*`` 上"固定绝对地板"正是这样把 11 个
  身份全压到负分并永久闭嘴的）。

**为什么这不是关键词/模板特判**

本模块没有任何字符、词表、任务名或环境名：情境身份来自身体**声明**的分区身份
（位置 → 身份的映射由 `environments/text/segments.py` 做，且对真实源逐字节校验），
动作身份来自规范参数摘要，后果来自环境验证器的既有结论。同一条结构对任何
（情境, 动作）都按同一公式统计与读取。

**v2：把"什么时候该答"变成可学的一维（新增声明机制，v1 逐位不变）**

v1 的情境键是**声明分区身份**（``source-segment:...``），它在同一段内**不变**；
而"这一段里此刻有没有一道完整语句当前成立"是同一段内**会变**的事实。文字身体的
动作域原先只有"产出符号"，主体因此**无法表达"现在不答"**（真机
``data/real-identity-1``：299 条 episode 里 176 条 = 58.9% 的失败理由是"派发时没有
一道完整语句当前成立"，而它在散文区也照样必须发一个符号）。

``situation-conditioned-consequence-v2`` 在 v1 之上**只加两件已声明的事**：

1. **情境键多一维**：池条目**有**身体自己声明的情境事实
   （``situation_facts.statement_pending``）时，键是
   ``"<target_id>|pending=<0|1>"``；**没有**时逐字等于 ``target_id``——因此旧根
   （没有该声明的池）上 v2 与 v1 完全等价；
2. **弃答项**：池条目里身体自己声明的弃答事实（``abstention: "correct"|"missed"``）
   被计数成两个**新增的声明类别**，并折算成**另一个**有界偏好项
   ``(correct - missed) / (correct + missed + 1)``（绝对值恒 ``< 1``），带**单独
   声明的**权重 ``ABSTENTION_PREFERENCE_WEIGHT`` 与负侧上限
   ``ABSTENTION_PENALTY_MAX_FRACTION``。

红线：``VERIFIED``/``FAILED``/``INCONCLUSIVE`` 的语义、它们的计数口径、以及 v1 的
每一项权重**一个字都没有改**。弃答**不是**成功：它不产生 VERIFIED、不产生学分
（弃答转移的 ``verification_status`` 恒为 ``INCONCLUSIVE``、``task_credit=False``），
v2 只是在打分里多读一条真实、可核对的事实。没有任何弃答记录时该项严格为 0.0
（"没有记录" ≠ "中性判定"）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from xiaomeng.core.action_identity import EVIDENCE_ACTION_SCHEMA
from xiaomeng.core.target_identity import is_declared_target_identity

__all__ = [
    "ABSTENTION_PENALTY_MAX_FRACTION",
    "ABSTENTION_PREFERENCE_WEIGHT",
    "AbstentionCounts",
    "ActionEvidenceCounts",
    "BASIS_NO_SITUATION_VERDICT",
    "BASIS_SITUATION_UNDECLARED",
    "BASIS_SITUATION_VERDICTS",
    "DECLARED_ABSTENTION_TOKENS",
    "DECLARED_CONDITIONING_MECHANISMS",
    "DECLARED_TIE_BREAK_ORDER",
    "DECLARED_VERDICT_TOKENS",
    "INTO_VOID_FACT_KEY",
    "INTO_VOID_PENALTY_MAX_FRACTION",
    "INTO_VOID_PREFERENCE_WEIGHT",
    "IntoVoidCounts",
    "MechanismDeclaration",
    "SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM",
    "SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2",
    "SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA",
    "SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA_V2",
    "SITUATION_FACTS_KEY",
    "SITUATION_IDENTITY_AXIS",
    "SITUATION_KEY_PENDING_PREFIX",
    "SITUATION_KEY_PENDING_SEPARATOR",
    "SITUATION_KEY_PROBLEM_PREFIX",
    "SITUATION_AGGREGATION_BY_TARGET_PENDING",
    "SITUATION_AGGREGATION_PENDING_ONLY",
    "SITUATION_AGGREGATION_PROBLEM_CONTENT",
    "SITUATION_AGGREGATION_SCHEMA",
    "SITUATION_FACT_SOURCE_DISPATCH_DECLARATION",
    "SITUATION_FACT_SOURCE_SCHEMA",
    "SITUATION_FACT_SOURCE_SETTLED_ENTRY",
    "SITUATION_SOURCE_DECLARATION_UNAVAILABLE",
    "SITUATION_SOURCE_DECLARED_PROBLEM",
    "SITUATION_SOURCE_DISPATCH_DECLARATION",
    "SITUATION_SOURCE_SETTLED_ENTRY",
    "compose_problem_content_situation_key",
    "declared_problem_identity",
    "DECLARED_SITUATION_AGGREGATIONS",
    "DECLARED_SITUATION_FACT_SOURCES",
    "SITUATION_PENALTY_MAX_FRACTION",
    "SITUATION_PREFERENCE_WEIGHT",
    "SituationConsequenceFact",
    "TIE_BREAK_FALLBACK",
    "TIE_BREAK_RULES",
    "TIE_BREAK_SCHEMA",
    "action_evidence_counts",
    "bounded_abstention_term",
    "bounded_into_void_term",
    "bounded_preference_term",
    "build_tie_break_record",
    "current_situation",
    "declared_abstention_of",
    "declared_into_void_of",
    "declared_situation_of",
    "declared_statement_pending",
    "declared_tie_order",
    "evidence_identity_matches",
    "has_evidence_identity",
    "is_declared_situation_key",
    "mechanism_declaration",
    "mechanism_schema",
    "read_tie_break",
    "compose_declared_situation_key",
    "require_declared_aggregation",
    "require_declared_fact_source",
    "situation_aggregation_declaration",
    "situation_fact_source_declaration",
    "situation_key_form",
    "situation_consequence_fact",
    "situation_key_of",
    "situation_records_of",
]

# 结构身份（写进选择轨迹与运行事件的 schema 键；变化即新结构，旧根不得混用）。
SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA = (
    "situation-conditioned-consequence-v1")
# v2 结构身份：在 v1 的情境键之上**另加**身体声明的"有没有题当前成立"维，
# 并把身体声明的弃答事实（correct / missed）作为**新增的、有界的**偏好项。
SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA_V2 = (
    "situation-conditioned-consequence-v2")
# 被声明的情境轴：它**就是**既有的目标身份合同（不是第二条身份口径）。
SITUATION_IDENTITY_AXIS = "body-declared-target-v1"
# 声明的机制 id（运行侧只认闭集里的 id；未知 id 一律失败闭合）。
SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM = (
    "situation-conditioned-consequence-v1")
SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2 = (
    "situation-conditioned-consequence-v2")
# 声明值闭集：``none``（不声明，旧路径逐位不变）或两条已声明机制之一。
# 一条运行只允许声明**一个**：声明解析是单值解析（`mechanism_declaration`），
# 没有任何"两个一起开"的形态。
DECLARED_CONDITIONING_MECHANISMS = (
    "none", SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2)
# 机制 → 它自己的结构 schema（唯一映射；机制与 schema 必须成对，否则失败闭合）。
_MECHANISM_SCHEMAS = {
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM:
        SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA_V2,
}
# 偏好项权重（**新增**的声明权重，落在既有三个锁定权重之外：既有
# W_ERROR/W_DISAGREEMENT/W_GAP 与它们的归一化一字未动）。一个信号单位。
SITUATION_PREFERENCE_WEIGHT = 1.0 / 3.0
# 负偏好上限：最多吃掉候选自己可达正质量的一半（与既有"记录事实上限"同一个
# 有界原则：偏好绝不是永久排除）。
SITUATION_PENALTY_MAX_FRACTION = 0.5
# v2 的弃答偏好项：**单独声明**的权重与负侧上限（同一条有界形状，v1 的权重与
# 上限一字未动）。弃答项本身有界：``|(correct - missed)| / (correct + missed + 1)``
# 严格小于 1。
ABSTENTION_PREFERENCE_WEIGHT = 1.0 / 3.0
ABSTENTION_PENALTY_MAX_FRACTION = 0.5
# v2 的**产出侧对称项**（"对着空气发符号"）：同样是单独声明的权重与负侧上限。
# 偏好本身有界且**永不为正**：``-(into_void) / (into_void + with_statement + 1)``
# 落在 ``(-1, 0]``；没有记录时严格 0.0（"没有记录" ≠ "中性判定"）。
# 它是对称的一半：只给"该等就等"加分而不给"发给了空气"记账时，真机
# ``data/abstain-1`` 上 hold 与最佳 emit 在"无题当前"的情境里精确打平 23 次、
# 全部由内容哈希 tie-break 判给 emit。
INTO_VOID_PREFERENCE_WEIGHT = 1.0 / 3.0
INTO_VOID_PENALTY_MAX_FRACTION = 0.5
# 已声明的判定 token（环境验证器的三值；其它取值对这条结构零贡献）。
DECLARED_VERDICT_TOKENS = ("VERIFIED", "FAILED", "INCONCLUSIVE")
_VERIFIED = DECLARED_VERDICT_TOKENS[0]
_FAILED = DECLARED_VERDICT_TOKENS[1]
_INCONCLUSIVE = DECLARED_VERDICT_TOKENS[2]
# v2 新增的两个**弃答**声明类别（不是判定：它们不改变 VERIFIED/FAILED 的任何
# 语义，只作为"该等就等 / 有题却什么都没写"的可核对事实被计数）。
DECLARED_ABSTENTION_TOKENS = ("correct", "missed")
_ABSTENTION_CORRECT = DECLARED_ABSTENTION_TOKENS[0]
_ABSTENTION_MISSED = DECLARED_ABSTENTION_TOKENS[1]
# 池条目里**身体自己声明**的情境事实块（v2 读它；没有这个键就没有该事实，
# 绝不推断、绝不默认 False）。
SITUATION_FACTS_KEY = "situation_facts"
_STATEMENT_PENDING_KEY = "statement_pending"
# 池条目里**身体自己声明**的弃答事实（v2 读它；读不到就是 0）。
ABSTENTION_FACT_KEY = "abstention"
# 池条目里**身体自己声明**的产出侧事实（v2 读它；读不到就是 0，绝不推断）。
INTO_VOID_FACT_KEY = "produced_into_void"
# v2 情境键的分隔符：``<target_id>|pending=<0|1>``。没有声明情境事实的条目
# 原样使用 ``target_id``（因此旧根上 v2 与 v1 完全等价）。
SITUATION_KEY_PENDING_SEPARATOR = "|pending="
# 只带声明事实的情境键（聚合方式 ``"pending-only"`` 用）：``pending=<0|1>``。
SITUATION_KEY_PENDING_PREFIX = "pending="

# ---------------------------------------------------------------------------
# v2 的**声明式情境键聚合**（缺省 = 今天的行为，逐位不变）
# ---------------------------------------------------------------------------
# 为什么需要它（实测，不是猜的）：v2 的情境键是 ``<段身份>|pending=<0|1>``，而"段"
# 每 20000 码位就换一条，于是**每个情境键只攒到一条记录**（真机
# ``data/text-practice-split-1`` 的独立报告：``distinct_situations: 37``、
# ``records_per_situation_median: 1``）。记忆永远攒不起来，任何按情境读取的偏好
# （判定分布、弃答项、发空项、打平裁决）都无从生效——上一轮真机 21 次打平里 17 次
# 是"打平档里每个候选的四条声明量全为 0"。
#
# 聚合只是**声明情境键怎么拼**：它不改变任何判定、权重、门或学分，也不把"该不该
# 答"写成规则——选谁仍由记录（判定分布 + 已声明的两个事实项 + 打平裁决）决定。
SITUATION_AGGREGATION_SCHEMA = "declared-situation-aggregation-v1"
# ``pending-with-target``（**缺省**）：``<target_id>|pending=<0|1>``（今天的行为）。
SITUATION_AGGREGATION_BY_TARGET_PENDING = "pending-with-target"
# ``pending-only``：键**不带段身份**，只用身体声明的那个事实：``pending=<0|1>``。
# 同一次运行里所有"无题"的选择落进同一个情境键，"有题"的落进另一个。
SITUATION_AGGREGATION_PENDING_ONLY = "pending-only"
# ``problem-content-identity``（§K/K2）：键 = **题内容身份**（``problem=<16 hex>``），
# 用 §F 已经统一的唯一实现（`problem_identity_for_statement` 产出的那个摘要），于是
# "**在这一道题里**发 X 有回报"第一次可以被表达（坑 8：旧键只有"哪一页 + 哪个符号"，
# 页每 20000 码位就换一条 ⇒ 每个键只攒到一条记录，任何"这道题上发什么"都无处可记）。
#
# **双格式 + 迁移声明**：题身份是**新加的一层**，不是把旧事实改写成另一种含义。
# - 条目**自己声明**了题内容身份 ⇒ 键是 ``problem=<摘要>``；
# - 条目**没有**题身份（旧条目 / 身体没绑住题的那一次）⇒ 挂回**旧键形**（缺省
#   ``<target_id>``，v2 下再加上它自己声明的 ``|pending=<0|1>``），**旧键继续可读**；
# - 两种键形在 `is_declared_situation_key` 里都成立（读取端不因"这条是老的"而失明），
#   但**绝不**混算：键字符串不同 ⇒ 落进不同的格子，永远不合并。
SITUATION_AGGREGATION_PROBLEM_CONTENT = "problem-content-identity"
DECLARED_SITUATION_AGGREGATIONS: tuple[str, ...] = (
    SITUATION_AGGREGATION_BY_TARGET_PENDING,
    SITUATION_AGGREGATION_PENDING_ONLY,
    SITUATION_AGGREGATION_PROBLEM_CONTENT,
)
# 题内容身份键的前缀（唯一一处拼这个键的地方）。
SITUATION_KEY_PROBLEM_PREFIX = "problem="


def require_declared_aggregation(aggregation: Any) -> str:
    """联合法取值闭集（失败闭合：未知取值绝不回退到缺省）。"""
    if not isinstance(aggregation, str) \
            or aggregation not in DECLARED_SITUATION_AGGREGATIONS:
        raise ValueError(
            f"unknown situation aggregation {aggregation!r}; the declared "
            f"aggregations are {list(DECLARED_SITUATION_AGGREGATIONS)}")
    return aggregation


def situation_key_form(aggregation: str) -> str:
    """聚合方式 → 它自己的键形（声明事实，写进轨迹与事件）。"""
    declared = require_declared_aggregation(aggregation)
    if declared == SITUATION_AGGREGATION_PENDING_ONLY:
        return "<pending=0|1>"
    if declared == SITUATION_AGGREGATION_PROBLEM_CONTENT:
        return (f"<{SITUATION_KEY_PROBLEM_PREFIX}<problem content identity>> "
                f"(条目没有题身份时挂回旧键形 "
                f"<target_id>{SITUATION_KEY_PENDING_SEPARATOR}<0|1>)")
    return f"<target_id>{SITUATION_KEY_PENDING_SEPARATOR}<0|1>"


def situation_aggregation_declaration(aggregation: str) -> dict[str, Any]:
    """聚合方式的**声明记录**（写进描述符 metadata、facts、轨迹与事件）。

    题内容身份那一层（``problem-content-identity``）**多带三个键**把这层是"新加的、
    双格式可读的"这件事写死在声明里：``legacy_key_form``（旧键形原样保留）、
    ``reads_legacy_key_form``（旧条目在读取端仍然成立）、``migration``（这次迁移
    的一句话规则）。其它两条聚合的声明记录**逐键逐值不变**（旧根逐位不变）。
    """
    declared = require_declared_aggregation(aggregation)
    record: dict[str, Any] = {
        "schema": SITUATION_AGGREGATION_SCHEMA,
        "aggregation": declared,
        "key_form": situation_key_form(declared),
        "situation_axis": SITUATION_IDENTITY_AXIS,
        "changes_any_weight": False,
        "records_aggregate_across_targets": bool(
            declared == SITUATION_AGGREGATION_PENDING_ONLY),
    }
    if declared == SITUATION_AGGREGATION_PROBLEM_CONTENT:
        record["problem_identity_fact"] = _problem_identity_fact_key()
        record["problem_identity_implementation"] = _PROBLEM_IDENTITY_IMPLEMENTATION
        record["legacy_key_form"] = (
            f"<target_id>{SITUATION_KEY_PENDING_SEPARATOR}<0|1>")
        record["reads_legacy_key_form"] = True
        record["falls_back_when_problem_undeclared"] = True
        record["migration"] = (
            "这是一层**新加**的键：条目自己声明了题内容身份就用 "
            f"{SITUATION_KEY_PROBLEM_PREFIX}<摘要>，没有声明就逐字挂回它自己的旧键形；"
            "两种键形读取端都成立、且永不互相合并（键串不同即不同格子）")
    return record


# ---------------------------------------------------------------------------
# v2 的**声明式情境事实来源**（缺省 = 今天的行为，逐位不变）
# ---------------------------------------------------------------------------
# 为什么需要它（实测，不是猜的）：选择侧原先读的是 ``pool[-1]`` 的情境键——**上一条
# 已结算证据条目**当时写下的声明事实；而派发那一刻身体声明的事实可能已经变了。真机
# ``data/sitagg-1`` 里 15 次弃答有 **6 次 ``missed``**（"上一条说无题、派发那一刻已有
# 题"），而且**记录落进的格子与做决定时用的格子不是同一个**：学习信号进了错误的格。
#
# ``dispatch-time-declaration`` 让选择侧直接读**身体此刻自己声明**的那份事实（与池
# 条目的 ``situation_facts`` 同源：``self_observation.situation.statement_pending``），
# 并把**同一份捕获**写进这一周期的池条目，于是"选择用的键 == 记录落进的键"。
# 取不到时**不推断**：回落到今天的行为（``pool[-1]`` 的键）并在轨迹里如实标注来源。
SITUATION_FACT_SOURCE_SCHEMA = "declared-situation-fact-source-v1"
# ``settled-entry``（**缺省**）：键来自上一条已结算证据条目声明的处境（今天的行为）。
SITUATION_FACT_SOURCE_SETTLED_ENTRY = "settled-entry"
# ``dispatch-time-declaration``：键由**身体此刻自己声明**的处境事实拼出。
SITUATION_FACT_SOURCE_DISPATCH_DECLARATION = "dispatch-time-declaration"
DECLARED_SITUATION_FACT_SOURCES: tuple[str, ...] = (
    SITUATION_FACT_SOURCE_SETTLED_ENTRY,
    SITUATION_FACT_SOURCE_DISPATCH_DECLARATION,
)
# 来源在轨迹 / 事件里的稳定标注码（"这一次用的是哪一来源"）。
SITUATION_SOURCE_SETTLED_ENTRY = "last-settled-evidence-entry"
SITUATION_SOURCE_DISPATCH_DECLARATION = "body-dispatch-time-declaration"
SITUATION_SOURCE_DECLARATION_UNAVAILABLE = "body-declaration-unavailable"
# §K/K2：题内容身份那一层在**选择侧**的来源标注——键由身体自己声明的"这一次产出
# 将被判定的那道题"（§F 统一的唯一实现）拼出，因此"选择用的键 == 记录落进的键"
# 由构造保证（写侧记的就是那张判定账目里的同一个摘要）。
SITUATION_SOURCE_DECLARED_PROBLEM = "body-declared-judged-problem"


def require_declared_fact_source(source: Any) -> str:
    """联合法取值闭集（失败闭合：未知取值绝不回退到缺省）。"""
    if not isinstance(source, str) \
            or source not in DECLARED_SITUATION_FACT_SOURCES:
        raise ValueError(
            f"unknown situation fact source {source!r}; the declared sources "
            f"are {list(DECLARED_SITUATION_FACT_SOURCES)}")
    return source


def situation_fact_source_declaration(
    source: str, *, aggregation: str = SITUATION_AGGREGATION_BY_TARGET_PENDING,
) -> dict[str, Any]:
    """情境事实来源的**声明记录**（写进描述符 metadata、facts、轨迹与事件）。

    **失败闭合**：``dispatch-time-declaration`` 只能与 ``pending-only`` 聚合一起声明
    ——身体此刻声明的那份事实里**只有**"有没有一道完整语句当前成立"，没有分区身份，
    因此它拼不出带段身份的键；用其它聚合声明它一律拒绝（绝不偷偷换一个键形）。
    """
    declared = require_declared_fact_source(source)
    require_declared_aggregation(aggregation)
    if declared == SITUATION_FACT_SOURCE_DISPATCH_DECLARATION \
            and aggregation != SITUATION_AGGREGATION_PENDING_ONLY:
        raise ValueError(
            "the dispatch-time situation fact carries no partition identity, so "
            f"it can only be keyed under {SITUATION_AGGREGATION_PENDING_ONLY!r} "
            f"(got aggregation {aggregation!r}); a mixed declaration is refused")
    return {
        "schema": SITUATION_FACT_SOURCE_SCHEMA,
        "fact_source": declared,
        "aggregation": aggregation,
        "key_form": situation_key_form(aggregation),
        "situation_axis": SITUATION_IDENTITY_AXIS,
        "read_from": ("self_observation.situation.statement_pending"
                      if declared == SITUATION_FACT_SOURCE_DISPATCH_DECLARATION
                      else "the last settled evidence entry's situation_facts"),
        "changes_any_weight": False,
        "falls_back_when_undeclared": bool(
            declared == SITUATION_FACT_SOURCE_DISPATCH_DECLARATION),
    }


def compose_declared_situation_key(
    pending: bool, *, aggregation: str = SITUATION_AGGREGATION_PENDING_ONLY,
) -> str:
    """由**已经声明的事实**直接拼出情境键（唯一实现；失败闭合）。

    - ``pending-only``：``"pending=<0|1>"``——身体此刻声明的事实里没有分区身份，
      这正是这条聚合的意义；
    - 其它聚合一律拒绝：一份**没有分区身份**的事实拼不出带段身份的键，凭空补一个
      目标就是**推断**（本模块从不这么干）。
    """
    if not isinstance(pending, bool):
        raise ValueError(
            "a declared situation fact must be a real boolean; a missing or "
            "non-boolean fact is never read as a situation")
    require_declared_aggregation(aggregation)
    if aggregation != SITUATION_AGGREGATION_PENDING_ONLY:
        raise ValueError(
            "a situation fact declared at dispatch time carries no partition "
            f"identity; only {SITUATION_AGGREGATION_PENDING_ONLY!r} can key it "
            f"(got {aggregation!r})")
    return f"{SITUATION_KEY_PENDING_PREFIX}{1 if pending else 0}"


# ---------------------------------------------------------------------------
# §K/K2：题内容身份那一层的**唯一实现**（本模块不重写一份摘要规则）
# ---------------------------------------------------------------------------
# 题身份 = "这一行是什么"的内容摘要，由 §F 已经统一的 `problem_identity_for_statement`
# 算，声明在哪一条语句上由环境自己的绑定记录回答。这里**只照抄**那份事实：
# 本模块自己再算一遍摘要，正是 §F 修掉的"两侧各写一份"的错配根因。
_PROBLEM_IDENTITY_IMPLEMENTATION = (
    "xiaomeng.learning.verified_binding.problem_identity_for_statement")


def _problem_identity_machinery():
    """惰性取回题身份的唯一实现与它所在的键（避免模块级循环导入）。

    ``verified_binding`` 依赖本模块的 ``SITUATION_FACTS_KEY`` / 计数实现，因此两边
    不能在模块级互相 import；这里只在**真的要读题身份**时取一次，函数对象与键都由
    那个模块声明——本模块不复制任何摘要规则。
    """
    from xiaomeng.learning.verified_binding import (
        PROBLEM_IDENTITY_FACT_KEY,
        problem_identity_for_statement,
    )
    return problem_identity_for_statement, PROBLEM_IDENTITY_FACT_KEY


def _problem_identity_fact_key() -> str:
    """题身份所在的池条目键（唯一来源 = §F 的绑定模块）。"""
    return _problem_identity_machinery()[1]


def declared_problem_identity(entry: Any) -> str | None:
    """一条证据记录**声明**的题内容身份，或 ``None``（未声明就是未声明）。

    唯一实现来自 §F 的绑定模块（``problem_identity_from_facts``：只接受非空字符串，
    缺键 / 形状不对 / 空串一律如实返回 ``None``——绝不推断，也绝不把"没有声明"
    读成"某一道题"）。
    """
    from xiaomeng.learning.verified_binding import problem_identity_from_facts

    if not isinstance(entry, Mapping):
        return None
    return problem_identity_from_facts(entry.get(SITUATION_FACTS_KEY))


def compose_problem_content_situation_key(problem: Any) -> str:
    """由**已经声明的题内容身份**拼出情境键（唯一实现；失败闭合）。

    取不到题身份时**抛错**而不是回落到别的键：调用方（选择侧）若没有这道题的
    声明，就该按"身体声明不可得"如实回落并标注来源，绝不在这里偷偷换一个键。
    """
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(
            "a problem-content situation key needs a declared non-empty problem "
            "identity; a missing identity is never keyed as 'some problem'")
    return f"{SITUATION_KEY_PROBLEM_PREFIX}{problem}"


def _legacy_situation_key_of(entry: Any, *, mechanism: str, aggregation: str):
    """条目在**旧键形**下的情境键（题身份那一层缺席时的挂回目标）。

    与 ``pending-with-target`` 的公式逐字相同：v2 且条目声明了 pending 事实时是
    ``<target_id>|pending=<0|1>``，否则就是 ``target_id``（v1 逐位不变）。
    """
    target = declared_situation_of(entry)
    if target is None:
        return None
    if mechanism != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        return target
    pending = declared_statement_pending(entry)
    if pending is None:
        return target
    return (f"{target}{SITUATION_KEY_PENDING_SEPARATOR}"
            f"{1 if pending else 0}")


# ``basis`` 的稳定取值码：这条偏好凭什么（或凭什么没有）。
BASIS_SITUATION_VERDICTS = "situation-verdicts"
BASIS_SITUATION_UNDECLARED = "situation-undeclared"
BASIS_NO_SITUATION_VERDICT = "no-recorded-situation-verdict"

# ---------------------------------------------------------------------------
# v2 的**声明打平次序**（只在总分**精确相等**时生效；v1 / 未声明一行都不走）
# ---------------------------------------------------------------------------
# 为什么需要它（实测，不是猜的）：未验证后果的地板把每个"试过但从未 VERIFIED"的
# 候选精确钉在同一个上限上，于是真机 ``data/into-void-2`` 里 149 次选择有 75 次
# 出现**精确打平**；打平的胜负当时交给内容哈希（`_tie_key`），那是**任意**的
# ——同一个分数档里谁赢只取决于候选的哈希大小。这里把它换成"用身体在这个情境里
# 自己记下的事实"来裁决：这是保真度提升，**不动任何打分算术**（分数一分未改）。
#
# 次序（逐条比较，第一条不等即定胜负；四条全相等才回落到今天的内容哈希）：
TIE_BREAK_SCHEMA = "declared-situation-tie-break-v1"
TIE_BREAK_RULES: tuple[str, ...] = (
    "abstention_term",     # 1. 弃答项（bounded_abstention_term，越大越优先）
    "into_void_term",      # 2. 发空项（bounded_into_void_term，越大越优先；它 ≤ 0）
    "preference",          # 3. 判定偏好 (V−F)/判定总数（越大越优先）
    "situation_records",   # 4. 该情境下的声明记录条数（越多越优先 = 更有依据）
)
# 全部相等时的回落：**今天**的内容哈希次序（小者胜）——因此"没有任何记录时
# 行为与今天完全一样"，也绝不存在任何"总是偏向某个动作"的规则。
TIE_BREAK_FALLBACK = "content_hash"
DECLARED_TIE_BREAK_ORDER: tuple[str, ...] = (*TIE_BREAK_RULES, TIE_BREAK_FALLBACK)


def situation_records_of(record: Any) -> int:
    """该候选在这条情境键下的**声明记录条数**（判定 + 弃答 + 产出侧）。

    只数**已经声明**的类别：判定三值、弃答事实、产出侧事实。读不到就记 0（绝不
    推断）；形状不对（不是映射）同样失败闭合为 0。它只用于打平裁决的第 4 条，
    不参与任何打分。
    """
    if not isinstance(record, Mapping):
        return 0
    verdicts = record.get("verdict_entries")
    total = int(verdicts) if isinstance(verdicts, int) and not isinstance(verdicts, bool) else 0
    for key in ("abstentions", "into_void"):
        block = record.get(key)
        entries = block.get("entries") if isinstance(block, Mapping) else None
        if isinstance(entries, int) and not isinstance(entries, bool):
            total += int(entries)
    return total


def declared_tie_order(record: Any) -> tuple[float, float, float, int]:
    """一条候选记录在声明的打平次序下的四元键（每一项都**越大越优先**）。

    四个量都必须已经出现在选择轨迹里（``abstention_term`` / ``into_void_term`` /
    ``preference`` / 声明记录条数），因此"为什么是它赢"可以从轨迹逐条复算。

    **失败闭合**：不是映射、缺任何一个键、或取值不是实数 / 非负整数条数，一律
    抛 ``ValueError``——绝不静默回落成 0（静默回落会把"记录读不到"伪装成"这个
    候选在每一条规则上都不占优"）。
    """
    if not isinstance(record, Mapping):
        raise ValueError(
            "a declared tie-order requires the candidate's recorded situation "
            "facts (a mapping); a missing record is not read as all-equal")
    numbers: list[float] = []
    for key in TIE_BREAK_RULES[:3]:
        if key not in record:
            raise ValueError(
                f"the candidate's recorded situation facts are missing {key!r}; "
                "the declared tie-break never falls back to an implied zero")
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key!r} must be a real number (got {value!r})")
        numbers.append(float(value))
    records = situation_records_of(record)
    if records < 0:
        raise ValueError("the declared situation record count cannot be negative")
    return (numbers[0], numbers[1], numbers[2], records)


def build_tie_break_record(
    *, tied: bool, decided_by: str | None,
    tied_action_ids: Iterable[str] = (),
    tied_score: float | None = None,
    rules: tuple[str, ...] = DECLARED_TIE_BREAK_ORDER,
) -> dict[str, Any]:
    """本轮打平的**声明记录**（写进选择轨迹与结算事件）。

    - ``tied`` 只表示"最高分是否被两个或更多候选**精确**共享"；
    - ``decided_by`` 是定胜负的那一条规则；**失败闭合**：非布尔 ``tied``、未知规则名、
      或"打平却没有裁决规则 / 没打平却有裁决规则"一律 ``ValueError``，绝不静默写一个
      看起来合法的记录。
    """
    if not isinstance(tied, bool):
        raise ValueError("a declared tie break requires a boolean 'tied'")
    if decided_by is not None and decided_by not in DECLARED_TIE_BREAK_ORDER:
        raise ValueError(
            f"unknown tie-break rule {decided_by!r}; the declared rules are "
            f"{list(DECLARED_TIE_BREAK_ORDER)}")
    if tied and decided_by is None:
        raise ValueError(
            "an exact tie must name the declared rule that decided it; 'no rule' "
            "is refused instead of being recorded as an unbroken tie")
    if not tied and decided_by is not None:
        raise ValueError(
            "a cycle without an exact tie cannot claim a tie-break rule")
    ids = [str(item) for item in tied_action_ids]
    if tied and len(ids) < 2:
        raise ValueError(
            "an exact tie needs at least two candidates sharing the top score; "
            f"got {ids!r}")
    if not tied and ids:
        raise ValueError("a cycle without an exact tie cannot list tied candidates")
    return {
        "schema": TIE_BREAK_SCHEMA,
        "rules": list(rules),
        "fallback": TIE_BREAK_FALLBACK,
        "tied": bool(tied),
        "decided_by": decided_by,
        "tied_score": (None if tied_score is None else float(tied_score)),
        "tied_action_ids": ids,
    }


def read_tie_break(record: Any) -> dict[str, Any]:
    """读一个轨迹 / 事件里的打平声明块（**失败闭合**的唯一读取入口）。

    schema、规则序列、``tied`` 与 ``decided_by`` 的相容性逐项校验：形状不对、字段
    缺失、未知规则名、或"打平却没有裁决规则"一律 ``ValueError``——消费者绝不
    静默回落到内容哈希，也绝不把坏记录当成"没打平"。
    """
    if not isinstance(record, Mapping):
        raise ValueError(
            "a declared tie break must be a mapping of declared facts; a missing "
            "record is refused instead of being read as 'no tie happened'")
    if record.get("schema") != TIE_BREAK_SCHEMA:
        raise ValueError(
            f"unknown tie-break schema {record.get('schema')!r}; "
            f"the declared schema is {TIE_BREAK_SCHEMA!r}")
    if tuple(record.get("rules") or ()) != DECLARED_TIE_BREAK_ORDER:
        raise ValueError(
            f"declared tie-break rules {record.get('rules')!r} are not the "
            f"declared order {list(DECLARED_TIE_BREAK_ORDER)!r}")
    if record.get("fallback") != TIE_BREAK_FALLBACK:
        raise ValueError(
            f"declared tie-break fallback {record.get('fallback')!r} is not "
            f"{TIE_BREAK_FALLBACK!r}")
    return build_tie_break_record(
        tied=record.get("tied"), decided_by=record.get("decided_by"),
        tied_action_ids=record.get("tied_action_ids") or (),
        tied_score=record.get("tied_score"),
        rules=TIE_BREAK_RULES + (TIE_BREAK_FALLBACK,))


def mechanism_schema(mechanism: str) -> str:
    """机制 → 它的结构 schema（失败闭合：未知机制没有 schema）。"""
    schema = _MECHANISM_SCHEMAS.get(mechanism)
    if schema is None:
        raise ValueError(
            f"unknown conditioning mechanism {mechanism!r}; the declared "
            f"mechanisms are {list(DECLARED_CONDITIONING_MECHANISMS)}")
    return schema


def _require_declared_mechanism(mechanism: Any) -> str:
    if not isinstance(mechanism, str) or mechanism not in _MECHANISM_SCHEMAS:
        raise ValueError(
            f"unknown conditioning mechanism {mechanism!r}; the declared "
            f"mechanisms are {list(DECLARED_CONDITIONING_MECHANISMS)}")
    return mechanism


@dataclass(frozen=True)
class ActionEvidenceCounts:
    """一个动作身份在证据池里的计数（**唯一**的实现，两个消费者共用）。"""

    entries: int
    verified: int
    failed: int
    inconclusive: int
    undeclared_verdicts: int

    def to_dict(self) -> dict[str, int]:
        return {
            "entries": self.entries,
            "verified": self.verified,
            "failed": self.failed,
            "inconclusive": self.inconclusive,
            "undeclared_verdicts": self.undeclared_verdicts,
        }


def has_evidence_identity(entry: Any) -> bool:
    """一条证据记录是否带着**显式的核心动作身份**（是不是可按身份读的条目）。

    与 :func:`evidence_identity_matches` 是同一条信任规则的"有没有身份"半边：
    只有带 ``core-type-ordinal-v1`` schema 且 ``action_id`` 是字符串的条目才参与
    任何按身份的统计；旧式的哈希桶条目既不是身份、也不会被反向重解释。
    """
    if not isinstance(entry, Mapping):
        return False
    if entry.get("action_schema") != EVIDENCE_ACTION_SCHEMA:
        return False
    return isinstance(entry.get("action_id"), str)


def evidence_identity_matches(entry: Any, action_id: str) -> bool:
    """一条证据记录是否属于这个精确动作身份（**唯一的**信任规则）。

    与既有后果门/证据缺口逐条相同：显式的核心动作身份 schema + 字符串
    ``action_id`` + 完全相等。一个旧式的哈希桶/整数序号永远不会被读成身份。
    """
    if not has_evidence_identity(entry):
        return False
    return entry["action_id"] == action_id


def _count(entries: Iterable[Any]) -> ActionEvidenceCounts:
    entries_total = 0
    verified = failed = inconclusive = undeclared = 0
    for entry in entries:
        entries_total += 1
        token = entry.get("verification") if isinstance(entry, Mapping) else None
        if token == _VERIFIED:
            verified += 1
        elif token == _FAILED:
            failed += 1
        elif token == _INCONCLUSIVE:
            inconclusive += 1
        else:
            # 没有已声明的判定：如实计数，绝不当成任何一值。
            undeclared += 1
    return ActionEvidenceCounts(
        entries=entries_total, verified=verified, failed=failed,
        inconclusive=inconclusive, undeclared_verdicts=undeclared)


def action_evidence_counts(
    pool: Iterable[Any], action_id: str,
) -> ActionEvidenceCounts:
    """按精确动作身份统计真实证据池（既有后果门的输入就是这里的两个数）。"""
    if not isinstance(action_id, str) or not action_id:
        raise ValueError("action_id must be a non-empty string")
    return _count(entry for entry in pool
                  if evidence_identity_matches(entry, action_id))


def declared_situation_of(entry: Any) -> str | None:
    """一条证据记录**声明**的情境身份，或 ``None``（未声明就是未声明）。"""
    if not isinstance(entry, Mapping):
        return None
    identity = entry.get("target_id")
    if not is_declared_target_identity(identity):
        return None
    return str(identity)


def declared_statement_pending(entry: Any) -> bool | None:
    """一条证据记录里**身体自己声明**的"有一道完整语句当前成立"，或 ``None``。

    只读池条目里的 ``situation_facts.statement_pending``，并且只接受真正的布尔
    值：没有这个键、形状不对、或值是别的东西（字符串 / 0 / 1）一律如实返回
    ``None``——绝不推断，也绝不把缺失读成 ``False``（"没有声明" ≠ "无题"）。
    """
    if not isinstance(entry, Mapping):
        return None
    facts = entry.get(SITUATION_FACTS_KEY)
    if not isinstance(facts, Mapping):
        return None
    pending = facts.get(_STATEMENT_PENDING_KEY)
    return pending if isinstance(pending, bool) else None


def declared_abstention_of(entry: Any) -> str | None:
    """一条证据记录里**身体自己声明**的弃答事实，或 ``None``（读不到就是 0）。"""
    if not isinstance(entry, Mapping):
        return None
    token = entry.get(ABSTENTION_FACT_KEY)
    if not isinstance(token, str) or token not in DECLARED_ABSTENTION_TOKENS:
        return None
    return token


def declared_into_void_of(entry: Any) -> bool | None:
    """一条证据记录里**身体自己声明**的"产出是否发给了空气"，或 ``None``。

    只接受真正的布尔值：没有这个键、形状不对（字符串 / 0 / 1）一律如实返回
    ``None``——读不到就是读不到，绝不推断，也绝不把缺失读成 ``False``。
    """
    if not isinstance(entry, Mapping):
        return None
    declared = entry.get(INTO_VOID_FACT_KEY)
    return declared if isinstance(declared, bool) else None


def situation_key_of(
    entry: Any, *, mechanism: str,
    aggregation: str = SITUATION_AGGREGATION_BY_TARGET_PENDING,
) -> str | None:
    """一条证据记录在**这条机制 + 这个聚合方式**下的情境键，或 ``None``。

    - v1：原样就是声明的目标身份（``declared_situation_of``，逐位不变）；
    - v2 + ``pending-with-target``（**缺省**，逐位不变）：条目**有**身体声明的
      情境事实时是 ``"<target_id>|pending=<0|1>"``；**没有**时逐字等于
      ``target_id``；
    - v2 + ``pending-only``（**声明式聚合**）：条目有该事实时键**不带段身份**，
      只有 ``"pending=<0|1>"``——同一个"有题/无题"事实跨段落进同一个键，记录才
      攒得起来；没有该事实时仍逐字等于 ``target_id``（"取不到就不聚合"，不推断）；
    - v2 + ``problem-content-identity``（**§K/K2 的题这一层**）：条目**自己声明**了
      题内容身份时键是 ``"problem=<摘要>"``（摘要 = §F 的唯一实现，写侧算一次、
      这里只照抄那份事实）；没有声明时逐字挂回**旧键形**（见
      `_legacy_situation_key_of`）——"旧键格式仍能读"由这一条保证，且两种键形
      **永不互相合并**（键串不同即不同格子）。

    未知机制 / 未知聚合取值一律失败闭合（抛错），绝不静默回退到另一条键形。
    """
    _require_declared_mechanism(mechanism)
    require_declared_aggregation(aggregation)
    if aggregation != SITUATION_AGGREGATION_BY_TARGET_PENDING \
            and mechanism != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        raise ValueError(
            f"the declared situation aggregation {aggregation!r} only exists "
            "for situation-conditioned-consequence-v2; refusing to apply it to "
            f"mechanism {mechanism!r}")
    if aggregation == SITUATION_AGGREGATION_PROBLEM_CONTENT:
        problem = declared_problem_identity(entry)
        if problem is not None:
            return compose_problem_content_situation_key(problem)
        # 题身份没声明（旧条目 / 那一次没绑住题）：如实挂回它自己的旧键形。
        return _legacy_situation_key_of(
            entry, mechanism=mechanism, aggregation=aggregation)
    target = declared_situation_of(entry)
    if target is None:
        return None
    if mechanism != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        return target
    pending = declared_statement_pending(entry)
    if pending is None:
        return target
    suffix = f"{1 if pending else 0}"
    if aggregation == SITUATION_AGGREGATION_PENDING_ONLY:
        return f"{SITUATION_KEY_PENDING_PREFIX}{suffix}"
    return f"{target}{SITUATION_KEY_PENDING_SEPARATOR}{suffix}"


def is_declared_situation_key(
    key: Any, *, mechanism: str,
    aggregation: str = SITUATION_AGGREGATION_BY_TARGET_PENDING,
) -> bool:
    """这个情境键在**这条机制 + 这个聚合方式**下是不是一条已声明的情境键。

    v1：判据与历史**逐字相同**（``is_declared_target_identity``：任何非空、非
    旧传输标签、非未声明标记的字符串）；
    v2：要么是一条已声明的目标身份（同 v1 的判据——这正是"旧根上 v2 与 v1 完全
    等价"所要求的），要么是按该聚合方式产出的键：
    ``"<已声明目标身份>|pending=<0|1>"``（缺省）或 ``"pending=<0|1>"``
    （``pending-only``）；形状不符（后缀不是 ``0``/``1``、组合键的目标部分不成立）
    一律不是情境。

    ``problem-content-identity``（§K/K2）：**双格式**——``"problem=<非空摘要>"``
    与旧键形（已声明的目标身份，或 ``<目标身份>|pending=<0|1>`` 或
    ``pending=<0|1>``）都成立。旧条目照旧可读，绝不因为"它不是新键形"而失明；
    反过来，一个**空的** ``"problem="`` 既不是新键也不是旧键（形状不成立 ⇒ False，
    绝不把空摘要读成一道题）。
    """
    _require_declared_mechanism(mechanism)
    require_declared_aggregation(aggregation)
    if not isinstance(key, str) or not key:
        return False
    if aggregation != SITUATION_AGGREGATION_BY_TARGET_PENDING \
            and mechanism != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        raise ValueError(
            f"the declared situation aggregation {aggregation!r} only exists "
            "for situation-conditioned-consequence-v2")
    if aggregation == SITUATION_AGGREGATION_PROBLEM_CONTENT:
        if key.startswith(SITUATION_KEY_PROBLEM_PREFIX):
            return bool(key[len(SITUATION_KEY_PROBLEM_PREFIX):].strip())
        # 旧键形（双格式）：与 v2 判据逐条相同。
        if key.startswith(SITUATION_KEY_PENDING_PREFIX):
            return key in (f"{SITUATION_KEY_PENDING_PREFIX}0",
                           f"{SITUATION_KEY_PENDING_PREFIX}1")
        target, separator, suffix = key.rpartition(SITUATION_KEY_PENDING_SEPARATOR)
        if separator:
            return (suffix in ("0", "1")
                    and is_declared_target_identity(target))
        return is_declared_target_identity(key)
    if mechanism == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        if aggregation == SITUATION_AGGREGATION_PENDING_ONLY \
                and key.startswith(SITUATION_KEY_PENDING_PREFIX):
            # ``pending-only`` 把 ``pending=`` 这个前缀**保留**给自己：凡带该前缀
            # 的键必须恰好是已声明的两个事实码，其它一律不是情境（失败闭合）。
            return key in (f"{SITUATION_KEY_PENDING_PREFIX}0",
                           f"{SITUATION_KEY_PENDING_PREFIX}1")
        target, separator, suffix = key.rpartition(SITUATION_KEY_PENDING_SEPARATOR)
        if separator:
            return (suffix in ("0", "1")
                    and is_declared_target_identity(target))
    return is_declared_target_identity(key)


def current_situation(
    pool: Iterable[Any],
    *,
    mechanism: str = SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM,
    aggregation: str = SITUATION_AGGREGATION_BY_TARGET_PENDING,
) -> str | None:
    """当前情境键 = **最近一条已结算观察**自己声明的情境键（按声明机制与聚合）。

    它就是 Drive 已经用来给"动作-目标对"记账的同一个事实（``pool[-1]`` 的
    ``target_id``，v2 下再逐字带上该条目自己声明的 ``statement_pending``，并按
    声明的聚合方式拼键），因此不是第二条口径。最后一条没有声明情境身份时如实返回
    ``None``（由调用方按"未声明"处理），绝不回退到更旧的一条去凑一个情境——那会把
    一个过时情境当成"现在"。机制 id / 聚合取值未知时失败闭合（抛错）。
    """
    _require_declared_mechanism(mechanism)
    require_declared_aggregation(aggregation)
    last: Any = None
    for entry in pool:
        last = entry
    return situation_key_of(last, mechanism=mechanism, aggregation=aggregation)


@dataclass(frozen=True)
class AbstentionCounts:
    """一个 (情境, 动作身份) 里的弃答事实计数（**唯一**的实现）。

    ``correct`` / ``missed`` 只来自池条目里身体自己声明的 ``abstention`` 事实；
    读不到就是 0（绝不推断、绝不把"没有记录"读成"中性判定"）。
    """

    correct: int = 0
    missed: int = 0

    @property
    def entries(self) -> int:
        return self.correct + self.missed

    def to_dict(self) -> dict[str, int]:
        return {
            _ABSTENTION_CORRECT: self.correct,
            _ABSTENTION_MISSED: self.missed,
            "entries": self.entries,
        }


@dataclass(frozen=True)
class IntoVoidCounts:
    """一个 (情境, 动作身份) 里产出侧对称事实的计数（**唯一**的实现）。

    ``into_void`` / ``with_statement`` 只来自池条目里身体自己声明的
    ``produced_into_void`` 事实；读不到就是 0（绝不推断、绝不把"没有记录"读成
    "发得没问题"）。
    """

    into_void: int = 0
    with_statement: int = 0

    @property
    def entries(self) -> int:
        return self.into_void + self.with_statement

    def to_dict(self) -> dict[str, int]:
        return {
            "into_void": self.into_void,
            "with_statement": self.with_statement,
            "entries": self.entries,
        }


@dataclass(frozen=True)
class SituationConsequenceFact:
    """一条 ``(情境, 动作身份) -> 判定分布`` 的只读事实（可逐字进选择轨迹）。

    ``abstentions`` / ``into_void`` 只在 v2 下带上（v1 恒为 ``None``，因此 v1 的
    ``to_dict()`` 逐位不变）：它们是这条 ``(情境键, 动作身份)`` 上**身体自己声明**
    的弃答事实与产出侧对称事实的计数。
    """

    situation: str | None
    action_id: str
    basis: str
    counts: ActionEvidenceCounts
    identity_counts: ActionEvidenceCounts
    mechanism: str = SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM
    abstentions: AbstentionCounts | None = None
    into_void: IntoVoidCounts | None = None

    @property
    def verdict_entries(self) -> int:
        return self.counts.verified + self.counts.failed + self.counts.inconclusive

    @property
    def preference(self) -> float:
        """``(VERIFIED - FAILED) / 判定总条数``；没有任何判定时严格为 0.0。"""
        total = self.verdict_entries
        if total <= 0:
            return 0.0
        return (self.counts.verified - self.counts.failed) / float(total)

    @property
    def abstention_preference(self) -> float:
        """v2 的弃答偏好项 ``(correct - missed) / (correct + missed + 1)``。

        - 没有任何弃答记录（``abstentions`` 为 ``None`` 或两个计数都是 0）时
          **严格为 0.0**："没有记录" ≠ "中性判定"；
        - 有记录时严格有界：``|correct - missed| <= correct + missed``，分母多一个
          ``+1``，因此绝对值恒 ``< 1``。
        """
        counts = self.abstentions
        if counts is None or counts.entries <= 0:
            return 0.0
        return ((counts.correct - counts.missed)
                / float(counts.entries + 1))

    @property
    def into_void_preference(self) -> float:
        """v2 的产出侧对称项 ``-(into_void) / (into_void + with_statement + 1)``。

        - 没有任何记录（``into_void`` 为 ``None`` 或两个计数都是 0）时**严格为
          0.0**："没有记录" ≠ "发得没问题"；
        - 有记录时**永不大于 0**（既没有 into_void 记录就没有惩罚）；绝对值恒
          ``< 1``（分子 ≤ 分母 - 1）。
        """
        counts = self.into_void
        if counts is None or counts.entries <= 0:
            return 0.0
        return -counts.into_void / float(counts.entries + 1)

    def to_dict(self) -> dict[str, Any]:
        record = {
            "schema": mechanism_schema(self.mechanism),
            "mechanism": self.mechanism,
            "situation_axis": SITUATION_IDENTITY_AXIS,
            "situation": self.situation,
            "action_id": self.action_id,
            "basis": self.basis,
            "verdicts": {
                _VERIFIED: self.counts.verified,
                _FAILED: self.counts.failed,
                _INCONCLUSIVE: self.counts.inconclusive,
            },
            "verdict_entries": self.verdict_entries,
            "undeclared_verdicts": self.counts.undeclared_verdicts,
            "identity_entries": self.identity_counts.entries,
            "identity_verified": self.identity_counts.verified,
            "preference": float(self.preference),
        }
        if self.abstentions is not None:
            # v2 的声明类别：只在 v2 事实里出现（v1 的记录逐键不变）。
            record["abstentions"] = self.abstentions.to_dict()
            record["abstention_preference"] = float(self.abstention_preference)
        if self.into_void is not None:
            # 对称的一半：产出侧事实也只在 v2 事实里出现。
            record["into_void"] = self.into_void.to_dict()
            record["into_void_preference"] = float(self.into_void_preference)
        if self.abstentions is not None or self.into_void is not None:
            # 打平裁决的第 4 条：该情境下的声明记录条数（判别与裁决都从这一份
            # 记录复算，绝不需要第二处统计）。
            record["situation_records"] = situation_records_of(record)
        return record


def situation_consequence_fact(
    pool: Iterable[Any], *, action_id: str, situation: str | None,
    mechanism: str = SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM,
    aggregation: str = SITUATION_AGGREGATION_BY_TARGET_PENDING,
) -> SituationConsequenceFact:
    """读出 ``(情境, 动作身份)`` 的判定分布事实（**唯一**实现）。

    - ``situation`` 在这条机制下不是已声明的**情境键**（``None``/常量/未声明标记/
      形状不对）时，``basis="situation-undeclared"``、判定条数全 0、偏好 0.0：
      **没有更新、没有学分**，绝不拿动作级统计冒充情境级事实；
    - ``situation`` 已声明但该情境里没有这条身份的判定记录时，
      ``basis="no-recorded-situation-verdict"``、偏好 0.0（"这个情境下还没有
      后果"，不是"中性"）；
    - 有记录时 ``basis="situation-verdicts"``，计数只取该情境的判定记录。

    v2（``mechanism="situation-conditioned-consequence-v2"``）另带这条情境键上
    **身体自己声明**的弃答计数（``abstentions``）与产出侧计数（``into_void``）；
    判定计数本身的口径、token 与 v1 逐位相同——v2 只是在 v1 之上**另加**独立、
    有界的两个项。``aggregation`` 只决定键怎么拼（见 :func:`situation_key_of`），
    它不改任何判定、权重或门。

    ``identity_counts`` 一并带上（身份级原始统计，只读、供审计对账——既有后果门
    读的就是它，本结构不修改它）。
    """
    _require_declared_mechanism(mechanism)
    require_declared_aggregation(aggregation)
    if not isinstance(action_id, str) or not action_id:
        raise ValueError("action_id must be a non-empty string")
    entries = [entry for entry in pool
               if evidence_identity_matches(entry, action_id)]
    identity_counts = _count(entries)
    declared = (str(situation)
                if is_declared_situation_key(situation, mechanism=mechanism,
                                             aggregation=aggregation)
                else None)
    if declared is None:
        return SituationConsequenceFact(
            situation=None, action_id=action_id,
            basis=BASIS_SITUATION_UNDECLARED,
            counts=ActionEvidenceCounts(0, 0, 0, 0, 0),
            identity_counts=identity_counts, mechanism=mechanism,
            abstentions=(None if mechanism
                         != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2
                         else AbstentionCounts(0, 0)),
            into_void=(None if mechanism
                       != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2
                       else IntoVoidCounts(0, 0)))
    same_situation = [entry for entry in entries
                      if situation_key_of(entry, mechanism=mechanism,
                                          aggregation=aggregation) == declared]
    counts = _count(same_situation)
    basis = (BASIS_SITUATION_VERDICTS if counts.entries > 0
             else BASIS_NO_SITUATION_VERDICT)
    abstentions: AbstentionCounts | None = None
    into_void: IntoVoidCounts | None = None
    if mechanism == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        correct = missed = 0
        void_count = with_statement = 0
        for entry in same_situation:
            token = declared_abstention_of(entry)
            if token == _ABSTENTION_CORRECT:
                correct += 1
            elif token == _ABSTENTION_MISSED:
                missed += 1
            declared_void = declared_into_void_of(entry)
            if declared_void is True:
                void_count += 1
            elif declared_void is False:
                with_statement += 1
        abstentions = AbstentionCounts(correct, missed)
        into_void = IntoVoidCounts(void_count, with_statement)
    return SituationConsequenceFact(
        situation=declared, action_id=action_id, basis=basis, counts=counts,
        identity_counts=identity_counts, mechanism=mechanism,
        abstentions=abstentions, into_void=into_void)


def _bounded_term(
    preference: float, positive_mass: float, *, weight: float,
    penalty_max_fraction: float,
) -> float:
    if isinstance(preference, bool) \
            or not isinstance(preference, (int, float)):
        raise TypeError("preference must be a real number")
    term = float(weight) * float(preference)
    if term < 0.0:
        bound = penalty_max_fraction * max(0.0, float(positive_mass))
        term = max(term, -bound)
    return term


def bounded_preference_term(
    preference: float, positive_mass: float,
) -> float:
    """把偏好折算成**有界**的打分项（负侧有界，正侧就是权重 × 偏好）。

    - 正侧：``SITUATION_PREFERENCE_WEIGHT * preference``（只有该情境里真的有过
      VERIFIED 才可能为正）；
    - 负侧：最多吃掉候选自己可达正质量的 ``SITUATION_PENALTY_MAX_FRACTION``，
      因此永远不会把整池压成非正（"永久沉默"是真机 ``text-pilot-*`` 上实测过的
      失败形状，这里明确不让它发生）。
    """
    return _bounded_term(
        preference, positive_mass, weight=SITUATION_PREFERENCE_WEIGHT,
        penalty_max_fraction=SITUATION_PENALTY_MAX_FRACTION)


def bounded_abstention_term(
    preference: float, positive_mass: float,
) -> float:
    """把**弃答**偏好折算成有界打分项（v2 专有；v1 一行都不用它）。

    与 :func:`bounded_preference_term` 同一条有界形状，但用**弃答项自己声明的**
    权重与负侧上限（``ABSTENTION_PREFERENCE_WEIGHT`` /
    ``ABSTENTION_PENALTY_MAX_FRACTION``）：正侧最多 ``weight × 1``，负侧最多吃掉
    候选自己可达正质量的 ``ABSTENTION_PENALTY_MAX_FRACTION``。它绝不修改任何
    ``VERIFIED``/``FAILED`` 语义——弃答事实是另一条独立的事实，只在打分里占这一
    项，不产生任何学分。
    """
    return _bounded_term(
        preference, positive_mass, weight=ABSTENTION_PREFERENCE_WEIGHT,
        penalty_max_fraction=ABSTENTION_PENALTY_MAX_FRACTION)


def bounded_into_void_term(
    preference: float, positive_mass: float,
) -> float:
    """把**产出侧对称项**折算成有界打分项（v2 专有；v1 一行都不用它）。

    用这一项**自己声明的**权重与负侧上限（``INTO_VOID_PREFERENCE_WEIGHT`` /
    ``INTO_VOID_PENALTY_MAX_FRACTION``）。偏好本身恒 ``<= 0``（"发给了空气"从来
    不是好事），因此这一项**永远不会给任何候选加分**：它只按候选自己可达的正质量
    有界地扣分，绝不把整池压成非正、也绝不改变任何 ``VERIFIED``/``FAILED`` 语义。
    """
    return _bounded_term(
        preference, positive_mass, weight=INTO_VOID_PREFERENCE_WEIGHT,
        penalty_max_fraction=INTO_VOID_PENALTY_MAX_FRACTION)


@dataclass(frozen=True)
class MechanismDeclaration:
    """本次运行**声明**的情境条件化机制（纯数据；写进描述符与运行事实）。

    ``schema`` 由机制决定（``mechanism_schema``）；给了一个与机制不配的 schema
    一律拒绝。v1 的 ``to_dict()`` 逐键逐值不变：v2 的弃答权重/上限只在 v2 的声明
    里出现。
    """

    mechanism: str
    schema: str | None = None
    situation_axis: str = SITUATION_IDENTITY_AXIS
    verdicts: tuple[str, ...] = DECLARED_VERDICT_TOKENS
    preference_weight: float = SITUATION_PREFERENCE_WEIGHT
    penalty_max_fraction: float = SITUATION_PENALTY_MAX_FRACTION
    abstention_tokens: tuple[str, ...] = ()
    abstention_preference_weight: float | None = None
    abstention_penalty_max_fraction: float | None = None
    into_void_preference_weight: float | None = None
    into_void_penalty_max_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.mechanism not in DECLARED_CONDITIONING_MECHANISMS \
                or self.mechanism == "none":
            raise ValueError(
                f"unknown conditioning mechanism {self.mechanism!r}; the "
                f"declared mechanisms are {list(DECLARED_CONDITIONING_MECHANISMS)}")
        declared_schema = mechanism_schema(self.mechanism)
        if self.schema is None:
            object.__setattr__(self, "schema", declared_schema)
        elif self.schema != declared_schema:
            raise ValueError(
                f"declared schema {self.schema!r} is not the schema of mechanism "
                f"{self.mechanism!r} ({declared_schema!r})")
        if self.mechanism == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
            if not self.abstention_tokens:
                object.__setattr__(self, "abstention_tokens",
                                   DECLARED_ABSTENTION_TOKENS)
            if self.abstention_preference_weight is None:
                object.__setattr__(self, "abstention_preference_weight",
                                   ABSTENTION_PREFERENCE_WEIGHT)
            if self.abstention_penalty_max_fraction is None:
                object.__setattr__(self, "abstention_penalty_max_fraction",
                                   ABSTENTION_PENALTY_MAX_FRACTION)
            if self.into_void_preference_weight is None:
                object.__setattr__(self, "into_void_preference_weight",
                                   INTO_VOID_PREFERENCE_WEIGHT)
            if self.into_void_penalty_max_fraction is None:
                object.__setattr__(self, "into_void_penalty_max_fraction",
                                   INTO_VOID_PENALTY_MAX_FRACTION)
        elif self.abstention_tokens \
                or self.abstention_preference_weight is not None \
                or self.abstention_penalty_max_fraction is not None \
                or self.into_void_preference_weight is not None \
                or self.into_void_penalty_max_fraction is not None:
            raise ValueError(
                f"mechanism {self.mechanism!r} declares no abstention or "
                "produced-into-void classes; a mixed declaration is refused "
                "instead of being reinterpreted")

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema": self.schema,
            "mechanism": self.mechanism,
            "situation_axis": self.situation_axis,
            "verdicts": list(self.verdicts),
            "preference_weight": float(self.preference_weight),
            "penalty_max_fraction": float(self.penalty_max_fraction),
        }
        if self.abstention_preference_weight is not None:
            record["abstention_tokens"] = list(self.abstention_tokens)
            record["abstention_preference_weight"] = float(
                self.abstention_preference_weight)
            record["abstention_penalty_max_fraction"] = float(
                self.abstention_penalty_max_fraction)
        if self.into_void_preference_weight is not None:
            record["into_void_fact"] = INTO_VOID_FACT_KEY
            record["into_void_preference_weight"] = float(
                self.into_void_preference_weight)
            record["into_void_penalty_max_fraction"] = float(
                self.into_void_penalty_max_fraction)
        return record


def mechanism_declaration(mechanism: str | None) -> MechanismDeclaration | None:
    """声明解析（失败闭合）：``None``/``"none"`` → 不声明；未知 id → 抛错。"""
    if mechanism is None:
        return None
    if not isinstance(mechanism, str):
        raise ValueError("a declared conditioning mechanism must be a string")
    if mechanism == "none":
        return None
    return MechanismDeclaration(mechanism=mechanism)
