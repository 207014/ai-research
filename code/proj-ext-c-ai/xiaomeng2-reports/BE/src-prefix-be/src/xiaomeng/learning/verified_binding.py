# -*- coding: utf-8 -*-
"""**已验证的一次暴露即绑定**：``(题身份, 动作身份) -> 已验证``。

**它回答的问题**（用户第①条，"人看一次就有印象"）

现有那条统计结构（``consequence_conditioning``）读的是
``(情境, 动作身份) -> 三值判定分布``，偏好是
``(VERIFIED − FAILED) / (VERIFIED + FAILED + INCONCLUSIVE)``。它在**原理上**已经
允许"1 条 VERIFIED"给出偏好 1.0，但它卡在别的地方：

* **情境这一层不是"题"**：情境键是声明的目标身份（文字通道 = 源分区身份，
  ``source-segment:<index>:<sha256(标题)[:16]>``）。语料里**同一个源分区只出现
  一次**（真机 ``data/text-practice-split-1``：``distinct_situations: 37``、
  ``records_per_situation_median: 1``）⇒ 每个键只攒到一条记录；
* 而**"题"这一层根本没有**（项目知识总账 §3 坑 8：证据池键没有"题"这一层，
  "这一道题里发 X 有回报"无法表达）。

**本模块声明的这条路径**（新增，不替代、不改任何门）：

.. code-block:: text

    题身份   = 身体**自己声明**的当前语句内容摘要
               （``situation_facts.current_problem_content_digest``；由环境的语句
               识别器对**它自己识别出的那道语句**算摘要——只给"这一行是什么"的
               身份，不含答案、不含算式规则）
    动作身份 = 精确的参数级动作身份（``core.action_identity`` 的规范摘要）
    结果     = 那条产出被环境验证器判定的既有三值之一

    绑定状态（**闭式**，没有统计门、没有阈值、没有 n）：
        BOUND      当且仅当  verified >= 1  且  failed == 0
        WITHDRAWN  当且仅当  failed >= 1
        UNBOUND    其余（还没有任何已声明判定的记录）

    偏好： BOUND → +1.0，WITHDRAWN / UNBOUND → 0.0
          （由 Drive 按**本条路径自己声明的**权重折算成有界打分项）

    **撤回 = 回到中性，不是变成一条新的负偏好**：一条 FAILED 只把这条绑定**取消**，
    绝不把"从没被验证过、只失败过一次"的候选压下去——那会是一条**新的负门**
    （一条失败即永久压制），与"不改任何门"和既有"有界偏好、绝不制造永久沉默"的
    纪律都相冲突。

**为什么"一次暴露"就够**：绑定问的不是"这个动作一般好不好"（那需要很多次才能
估计），而是"**这一道题**上，我发这个符号，环境判过什么"。一次 VERIFIED 就是这条
具体事实的**全部**证据——它不需要重复。这与统计生长分工不同：统计门仍在既有的
学习路径上按自己的证据条数判定，本模块**一行都没有改它**。

**可审计 / 可回滚**（都是闭式）

* 可审计：``VerifiedBindingFact`` 逐条给出计数与**建立/撤回它的那些耐久证据引用**
  （``bound_entry_refs`` / ``withdrawal_entry_refs``）——任何一条都能回到证据池
  里那一条原始记录；
* 可回滚：撤回规则是一条**声明式闭式规则**（同一 ``(题身份, 动作身份)`` 上出现
  一条 FAILED ⇒ 绑定撤回），因此"怎么让它失效"在写下绑定之前就已确定；回滚计划
  由 :func:`rollback_plan` 只读给出（不改任何状态）。

**它不是什么**：不是把答案写进主体（题身份只含"这一行是什么"的摘要；值来自她
自己发出的符号 + 环境的真实判定），不是关键词/模板特判（没有字符表、没有任务名、
没有环境名），也不是新的门（``task_learning_verified`` 恒 ``False``）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from xiaomeng.learning.consequence_conditioning import (
    SITUATION_FACTS_KEY,
    ActionEvidenceCounts,
    evidence_identity_matches,
    has_evidence_identity,
)

__all__ = [
    "BINDING_PENALTY_MAX_FRACTION",
    "BINDING_PREFERENCE_WEIGHT",
    "BINDING_STATE_BOUND",
    "BINDING_STATE_UNBOUND",
    "BINDING_STATE_WITHDRAWN",
    "OBJECT_PRODUCTION_BINDING_SCHEMA",
    "OBJECT_PRODUCTION_BINDING_VERSION",
    "ObjectProductionBindingFact",
    "ObjectProductionCounts",
    "ObjectProductionDeclaration",
    "PROBLEM_IDENTITY_FACT_KEY",
    "VERIFIED_BINDING_SCHEMA",
    "VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION",
    "VerifiedBindingFact",
    "bounded_binding_term",
    "declared_production_value",
    "object_production_matches",
    "object_token_for_problem_digest",
    "object_token_of_entry",
    "problem_identity_for_statement",
    "problem_identity_from_facts",
    "problem_identity_of",
    "rollback_plan",
    "verified_binding",
    "verified_object_production",
]

# 机制的身份（写进声明记录、轨迹与事件）。
VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION = "verified-single-exposure-binding-v1"
VERIFIED_BINDING_SCHEMA = "verified-single-exposure-binding-fact-v1"
# **逐周期**绑定事实（§F/F1）：这一周期的题身份、非零项、"绑定项最高的候选"是否
# 被提出/被选中、没被选中时被哪一项盖过。有界（候选数 ≤ 声明的动作域、分量表固定），
# 只在声明了这条路径时出现。
VERIFIED_BINDING_CYCLE_SCHEMA = "verified-binding-cycle-facts-v1"

# 身体自己声明的**题身份**所在的键（池条目 ``situation_facts`` 里）。
# 它是**内容摘要**（环境侧语句识别器对自己识别出的那道语句算的摘要），不是位置
# 编号：位置编号每次呈现都不同（真机 `math-problem:<index>:<digest>` 的 index
# 就是流内编号），按位置绑定等于"每道题只看一次就忘"。
PROBLEM_IDENTITY_FACT_KEY = "current_problem_content_digest"

# 本条路径**自己声明**的权重与负侧上限（既有三条锁定的权重一字未动；也与
# `consequence_conditioning` 的权重无关——它是另一条声明）。
# 正侧 1.0：一次 VERIFIED 是这条具体事实的全部证据，不打折；
# 负侧最多吃掉候选自己可达正质量的 1/2（与既有"有界偏好"同一原则：偏好绝不是
# 永久排除，绝不把整池压成非正）。
BINDING_PREFERENCE_WEIGHT = 1.0
BINDING_PENALTY_MAX_FRACTION = 0.5

BINDING_STATE_BOUND = "bound"
BINDING_STATE_WITHDRAWN = "withdrawn"
BINDING_STATE_UNBOUND = "unbound"
DECLARED_BINDING_STATES: tuple[str, ...] = (
    BINDING_STATE_BOUND, BINDING_STATE_WITHDRAWN, BINDING_STATE_UNBOUND)


def problem_identity_for_statement(statement: str) -> str:
    """一道语句的**内容身份**：对它自己的原文算摘要（唯一实现，写读两侧共用）。

    它是"这一行是什么"的身份，不含答案、不含算式规则；写侧（池条目）与读侧
    （选择）必须用**同一个函数**，否则绑定写到一条题上、读的时候找另一条题
    （坑 6 的同一根因：位置编号每次呈现都不同 ⇒ 按位置绑定等于每道题看一次就忘）。
    """
    if not isinstance(statement, str) or not statement:
        raise ValueError("a statement identity needs a non-empty statement string")
    return hashlib.sha256(statement.encode("utf-8")).hexdigest()[:16]


def problem_identity_from_facts(facts: Any) -> str | None:
    """从**身体声明的情境事实**里读出题身份，或 ``None``（未声明就是未声明）。

    只接受非空字符串：缺键、形状不对、空串一律如实返回 ``None``——绝不推断，
    也绝不把"没有声明"读成"某一道题"。
    """
    if not isinstance(facts, Mapping):
        return None
    value = facts.get(PROBLEM_IDENTITY_FACT_KEY)
    if isinstance(value, str) and value.strip():
        return value
    return None


def problem_identity_of(entry: Any) -> str | None:
    """一条耐久证据条目**声明**的题身份，或 ``None``。"""
    if not isinstance(entry, Mapping):
        return None
    return problem_identity_from_facts(entry.get(SITUATION_FACTS_KEY))


@dataclass(frozen=True)
class VerifiedBindingFact:
    """一条 ``(题身份, 动作身份) -> 已验证`` 的只读事实（可逐字进选择轨迹）。"""

    problem: str | None
    action_id: str
    counts: ActionEvidenceCounts
    state: str
    preference: float
    bound_entry_refs: tuple[str, ...]
    withdrawal_entry_refs: tuple[str, ...]
    basis: str

    @property
    def bound(self) -> bool:
        return self.state == BINDING_STATE_BOUND

    @property
    def verified_on_this_problem(self) -> int:
        return self.counts.verified

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VERIFIED_BINDING_SCHEMA,
            "mechanism": VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION,
            "problem": self.problem,
            "problem_declared": self.problem is not None,
            "action_id": self.action_id,
            "state": self.state,
            "preference": float(self.preference),
            "binding_rule": _BINDING_RULE,
            "withdrawal_rule": _WITHDRAWAL_RULE,
            "counts": self.counts.to_dict(),
            "bound_entry_refs": list(self.bound_entry_refs),
            "withdrawal_entry_refs": list(self.withdrawal_entry_refs),
            "basis": self.basis,
        }


_BINDING_RULE = "verified >= 1 and failed == 0"
_WITHDRAWAL_RULE = "failed >= 1 on the same (problem identity, action identity)"
# basis 的稳定取值码：这条事实凭什么（或凭什么没有）。
BASIS_BOUND_ON_ONE_EXPOSURE = "bound-on-one-verified-exposure"
BASIS_WITHDRAWN_BY_FAILURE = "withdrawn-by-a-recorded-failure"
BASIS_NO_PROBLEM_DECLARED = "no-problem-identity-declared"
BASIS_NO_RECORDED_VERDICT = "no-recorded-verdict-on-this-problem"


def _entry_ref(entry: Any) -> str:
    """那条耐久证据条目的可回到原件的引用（取不到就如实空着，绝不编一个）。"""
    if not isinstance(entry, Mapping):
        return ""
    for key in ("evidence_ref", "episode_ref", "episode_id", "transition_ref"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    identifier = entry.get("id")
    return identifier if isinstance(identifier, str) else ""


def verified_binding(
    pool: Iterable[Any], *, action_id: str, problem: str | None,
) -> VerifiedBindingFact:
    """在耐久证据池上读一条 ``(题身份, 动作身份) -> 已验证`` 的闭式绑定。

    信任规则与既有结构**逐条相同**（``has_evidence_identity`` /
    ``evidence_identity_matches``：显式核心动作身份 schema + 字符串 ``action_id``
    + 完全相等；旧式哈希桶条目永不被读成身份），判定 token 也只认已声明的三值
    （``ActionEvidenceCounts`` 是**同一份实现**，本模块不复制那份计数逻辑）。

    ``problem is None``（身体没有声明题身份）时**不绑定**：偏好严格 0.0，
    basis 写明"没有声明题身份"——绝不退化成"按动作身份全局绑定"（那会变成一条
    与题无关的偏好，正是坑 8 的形态）。
    """
    if not isinstance(action_id, str) or not action_id:
        raise ValueError("action_id must be a non-empty string")
    if problem is None:
        return VerifiedBindingFact(
            problem=None, action_id=action_id, counts=ActionEvidenceCounts(0, 0, 0, 0, 0),
            state=BINDING_STATE_UNBOUND, preference=0.0, bound_entry_refs=(),
            withdrawal_entry_refs=(), basis=BASIS_NO_PROBLEM_DECLARED)
    entries = [entry for entry in pool
               if evidence_identity_matches(entry, action_id)
               and problem_identity_of(entry) == problem]
    verified = failed = inconclusive = undeclared = 0
    bound_refs: list[str] = []
    withdrawal_refs: list[str] = []
    for entry in entries:
        token = entry.get("verification") if isinstance(entry, Mapping) else None
        if token == "VERIFIED":
            verified += 1
            ref = _entry_ref(entry)
            if ref:
                bound_refs.append(ref)
        elif token == "FAILED":
            failed += 1
            ref = _entry_ref(entry)
            if ref:
                withdrawal_refs.append(ref)
        elif token == "INCONCLUSIVE":
            inconclusive += 1
        else:
            undeclared += 1
    counts = ActionEvidenceCounts(
        entries=len(entries), verified=verified, failed=failed,
        inconclusive=inconclusive, undeclared_verdicts=undeclared)
    if failed >= 1:
        # 撤回 ⇒ 偏好回到 0.0（中性）：绑定被取消，但**不新增一条负偏好**。
        state, preference = BINDING_STATE_WITHDRAWN, 0.0
        basis = BASIS_WITHDRAWN_BY_FAILURE
    elif verified >= 1:
        state, preference = BINDING_STATE_BOUND, 1.0
        basis = BASIS_BOUND_ON_ONE_EXPOSURE
    else:
        state, preference = BINDING_STATE_UNBOUND, 0.0
        basis = BASIS_NO_RECORDED_VERDICT
    return VerifiedBindingFact(
        problem=problem, action_id=action_id, counts=counts, state=state,
        preference=preference, bound_entry_refs=tuple(bound_refs),
        withdrawal_entry_refs=tuple(withdrawal_refs), basis=basis)


def _bounded_term(preference: float, positive_mass: float) -> float:
    if preference >= 0.0:
        return BINDING_PREFERENCE_WEIGHT * float(preference)
    cap = BINDING_PENALTY_MAX_FRACTION * max(0.0, float(positive_mass))
    return -min(abs(float(preference)) * BINDING_PREFERENCE_WEIGHT, cap)


def bounded_binding_term(preference: float, positive_mass: float) -> float:
    """把绑定偏好折算成**有界**打分项（正侧 = 权重，负侧 ≤ 可达正质量的一半）。

    与既有有界偏好同一条形状，但用**本条路径自己声明的**权重与上限：它绝不会把
    整池压成非正（"永久沉默"是实测过的失败形状），也绝不给"从未被验证"的候选
    任何加分。
    """
    return _bounded_term(preference, positive_mass)


def rollback_plan(fact: Any) -> dict[str, Any]:
    """这条绑定的**回滚计划**（只读、闭式）：什么会让它失效、现在有没有失效。

    §AK：同一个入口同时回答**两条**绑定（题×动作级 / 对象×产出级）——回滚规则在
    写下绑定之前就已确定，因此"怎么让它失效"永远不需要事后补一条规则。
    """
    if isinstance(fact, ObjectProductionBindingFact):
        return {
            "schema": OBJECT_PRODUCTION_BINDING_SCHEMA,
            "mechanism": OBJECT_PRODUCTION_BINDING_VERSION,
            "key": "object-identity",
            "object_token": fact.object_token,
            "produced_dimension": fact.produced_dimension,
            "produced_value": (None if fact.produced_value is None
                               else float(fact.produced_value)),
            "state": fact.state,
            "withdrawal_rule": (
                "gate open FAILED on the same (object, produced value)"),
            "freshness_rule": (
                "a binding row further than the declared freshness horizon behind "
                "the newest settled row neither binds nor withdraws"),
            "freshness_steps": (None if fact.freshness_steps is None
                                else int(fact.freshness_steps)),
            "already_withdrawn": fact.state == BINDING_STATE_WITHDRAWN,
            "withdrawal_entry_refs": list(fact.withdrawal_entry_refs),
            "binding_entry_refs": list(fact.bound_entry_refs),
            "declares_no_state_change": True,
            "note": ("回滚是**读侧**的闭式规则：同一 (对象身份, 产出身份值) 上出现一条 "
                     "门开的 FAILED，这条绑定就不再被读作已验证；本函数不改任何状态。"),
        }
    return {
        "schema": VERIFIED_BINDING_SCHEMA,
        "mechanism": VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION,
        "problem": fact.problem,
        "action_id": fact.action_id,
        "state": fact.state,
        "withdrawal_rule": _WITHDRAWAL_RULE,
        "already_withdrawn": fact.state == BINDING_STATE_WITHDRAWN,
        "withdrawal_entry_refs": list(fact.withdrawal_entry_refs),
        "binding_entry_refs": list(fact.bound_entry_refs),
        "declares_no_state_change": True,
        "note": ("回滚是**读侧**的闭式规则：同一 (题身份, 动作身份) 上出现一条 "
                 "FAILED，这条绑定就不再被读作已验证；本函数不改任何状态。"),
    }


def binding_eligible_entry(entry: Any) -> bool:
    """这条池条目能不能参与题级绑定（有显式动作身份 + 有声明的题身份）。"""
    return has_evidence_identity(entry) and problem_identity_of(entry) is not None


# ---------------------------------------------------------------------------
# §AK：把"一次暴露即绑定"从**动作身份级**提到**对象身份级**，绑的是**产出**
# ---------------------------------------------------------------------------
# 为什么（总账 §51.2，代码级行号）：
#   * 结构侧写的东西到决策只有 `error_signal`（每个动作身份一个 EMA 标量）与
#     `disagreement`（逐维）两条通路，**都表达不了"在这个情境里该产出哪个符号"**；
#   * 选择侧的情境键按 (情境, 动作) 计数，而 `factor = verified/entries` 是身份级
#     终身平均 ⇒ **两侧都做不了"一次暴露、按情境"的学习**（20 题 × 11 动作 ≈ 220 格
#     vs 约 319 条判定 ≈ 1.4 条/格）；
#   * 既有的这条绑定（本模块上面那一半）键 = (题身份, **动作身份**) ⇒ 它绑的是
#     "这个**动作身份**被判过 VERIFIED"，**不是"在这个对象上我产出的那个符号"**。
#
# 本段**在同一份实现里**把这条通路提到对象级（**不新建通路、不新增打分项**）：
#
#     键   = **对象身份**（§AE/E1b 的 `timeline_facts["object_token"]`，逐字取用，
#            不另造令牌、不另造实现）
#     值   = **她那次被验证的产出**：她自己的自观察里那条"产出符号"的**声明身份值**
#            （`declared_identity_value` 的输出；不注入任何外部答案）
#     门   = E2 的 `gate`（`TeachingModulatorPolicy.gate_for` 的**已声明映射**，
#            逐字传进来；不在映射表里的判定一律 withhold ⇒ **那一条不参与**）
#     新鲜度 = 绑定行距离**最新一条已结算行**超过已声明的上界（调用方给的
#            `freshness_steps`，本工作项用既有的 `MAX_EVIDENCE_WINDOW`，**不新增数字**）
#
# **建立/撤回规则**（闭式，与上面那一半**同一族形状**）
#   * 建立：**门开 ∧ VERIFIED** 的行 ⇒ 该 (对象, 产出) 建立绑定（**一次暴露即够**）。
#     选 VERIFIED-only 的**可证伪性**理由：这条绑定要表达的事实是"在这个对象上，
#     我产出的这个符号是对的"；一行 FAILED 建立不了这条事实（它说的是相反的事），
#     把它当绑定会**主动把她推向错符号**。门的作用是"这一次经历要不要被写"：
#     withhold 的行（未决/无判定）**一律不写**。
#   * 撤回：同一 **(对象, 产出)** 上出现一条门开的 **FAILED** ⇒ 绑定撤回（偏好回
#     0.0，**不新增负偏好**——与上面那一半同一条规则、同一个理由）。别的失败**不构成**
#     反驳（对象上另一个符号失败，与"这个符号对"无关）⇒ 本规则**比既有规则更保守**
#     （更少撤回），如实报数。
#   * 多个不同的已验证产出落在同一个对象上 ⇒ **最新的一条胜**（声明规则，可复算）。
#
# 它**不是**：不是把答案写进主体（键是环境自己给出的对象身份；值是她自己发出的
# 符号的身份值）；不是新的门（`task_learning_verified` 恒 False）；不是新的数值旋钮
# （权重/上限/新鲜度上界全部取自既有声明）。
OBJECT_PRODUCTION_BINDING_VERSION = "verified-object-production-binding-v1"
OBJECT_PRODUCTION_BINDING_SCHEMA = "verified-object-production-binding-fact-v1"
# 稳定 basis 取值码（闭集；"凭什么/凭什么没有"逐字进轨迹与耐久账）。
BASIS_OBJECT_BOUND_ON_ONE_VERIFIED_EXPOSURE = (
    "bound-on-one-verified-exposure-on-this-object")
BASIS_OBJECT_WITHDRAWN_BY_FAILURE = (
    "withdrawn-by-a-recorded-failure-on-this-object")
BASIS_OBJECT_NO_TOKEN = "no-object-identity-declared"
BASIS_OBJECT_NO_GATE = "no-declared-teaching-gate"
BASIS_OBJECT_NO_OPEN_ROW = "no-gate-open-row-on-this-object"
BASIS_OBJECT_NO_PRODUCTION = "no-declared-produced-symbol-on-this-object"
BASIS_OBJECT_STALE = "stale-beyond-the-declared-freshness-horizon"


@dataclass(frozen=True)
class ObjectProductionDeclaration:
    """这条对象级绑定路径的**声明**（默认不存在 = 关闭，逐位不变；无任何阈值）。

    * ``produced_dimension``：**已声明的观察维名**——她自己的自观察里那条"产出符号"
      的声明身份值所在的维。维名不在本通道声明的观察维序里由**调用方**失败闭合
      （主体层不认识任何模态/语义）。
    * ``absent_value``：该维的**声明空值**（观察编码合同自己声明的那个值）；``None``
      = 只按"非正数 ⇒ 没有这条符号事实"判（同样写在声明里，绝不猜一个数）。
    * ``gate_open_verdicts``：E2 的**已声明映射**里映射到 ``open`` 的判定 token
      （逐字来自 E2 的声明；**空元组 = 没有门 ⇒ 这条路径失败闭合**）。
    * ``freshness_steps``：绑定行的新鲜度上界（**已结算行数**）；``None`` = 不设过期
      （调用方不声明就如实按"不过期"处理，并写进记录）。
    """

    produced_dimension: str
    absent_value: float | None = None
    gate_open_verdicts: tuple[str, ...] = ()
    freshness_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.produced_dimension, str) or not self.produced_dimension.strip():
            raise ValueError(
                "the object-production binding needs a non-empty declared "
                "observation dimension name for the produced symbol")
        object.__setattr__(self, "produced_dimension", self.produced_dimension.strip())
        if self.absent_value is not None and not isinstance(self.absent_value, (int, float)):
            raise TypeError("absent_value must be a real number or None")
        verdicts = tuple(str(item) for item in self.gate_open_verdicts)
        object.__setattr__(self, "gate_open_verdicts", verdicts)
        if self.freshness_steps is not None:
            if isinstance(self.freshness_steps, bool) or not isinstance(
                    self.freshness_steps, int) or self.freshness_steps < 0:
                raise ValueError("freshness_steps must be a non-negative integer or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": OBJECT_PRODUCTION_BINDING_SCHEMA,
            "mechanism": OBJECT_PRODUCTION_BINDING_VERSION,
            "produced_dimension": self.produced_dimension,
            "absent_value": (None if self.absent_value is None
                             else float(self.absent_value)),
            "gate_mapping": "the declared open set of E2's gate (verbatim)",
            "gate_open_verdicts": list(self.gate_open_verdicts),
            "freshness_steps": (None if self.freshness_steps is None
                                else int(self.freshness_steps)),
            "key": "the declared object identity (timeline_facts.object_token)",
            "value": ("the declared identity value of the symbol she produced, read "
                      "from her own self-observation"),
            "establish_rule": (
                "gate open and the recorded verdict is VERIFIED (one exposure is "
                "enough); the most recent such row on the object wins"),
            "withdrawal_rule": (
                "gate open and a recorded FAILED on the same (object, produced "
                "value) withdraws it back to a neutral 0.0 (never a new negative "
                "preference)"),
            "changes_any_gate": False,
            "changes_any_criterion": False,
            "changes_any_weight": False,
            "changes_any_budget": False,
            "has_numeric_knobs": False,
        }


@dataclass(frozen=True)
class ObjectProductionCounts:
    """这一条对象级读的**逐类行数**（分子分母都给，绝不并进不相干的分母）。"""

    rows_on_object: int = 0
    gate_open: int = 0
    gate_withheld: int = 0
    stale: int = 0
    verified: int = 0
    failed: int = 0
    without_production: int = 0
    distinct_verified_values: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "rows_on_object": int(self.rows_on_object),
            "gate_open": int(self.gate_open),
            "gate_withheld": int(self.gate_withheld),
            "stale": int(self.stale),
            "verified": int(self.verified),
            "failed": int(self.failed),
            "without_production": int(self.without_production),
            "distinct_verified_values": int(self.distinct_verified_values),
        }


@dataclass(frozen=True)
class ObjectProductionBindingFact:
    """一条 ``对象身份 -> 她那次被验证的产出`` 的只读事实（可逐字进选择轨迹）。"""

    object_token: str | None
    produced_dimension: str
    produced_value: float | None
    produced_declared: bool
    counts: ObjectProductionCounts
    state: str
    preference: float
    freshness_steps: int | None
    freshness_used: bool
    bound_entry_refs: tuple[str, ...]
    withdrawal_entry_refs: tuple[str, ...]
    basis: str
    declaration: ObjectProductionDeclaration | None = None

    @property
    def bound(self) -> bool:
        return self.state == BINDING_STATE_BOUND

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": OBJECT_PRODUCTION_BINDING_SCHEMA,
            "mechanism": OBJECT_PRODUCTION_BINDING_VERSION,
            "key": "object-identity",
            "object_token": self.object_token,
            "object_token_declared": self.object_token is not None,
            "produced_dimension": self.produced_dimension,
            "produced_value": (None if self.produced_value is None
                               else float(self.produced_value)),
            "produced_declared": bool(self.produced_declared),
            "state": self.state,
            "preference": float(self.preference),
            "binding_rule": (
                "gate open and VERIFIED on this object, latest such row wins"),
            "withdrawal_rule": (
                "gate open FAILED on the same (object, produced value)"),
            "counts": self.counts.to_dict(),
            "freshness_steps": (None if self.freshness_steps is None
                                else int(self.freshness_steps)),
            "freshness_used": bool(self.freshness_used),
            "bound_entry_refs": list(self.bound_entry_refs),
            "withdrawal_entry_refs": list(self.withdrawal_entry_refs),
            "basis": self.basis,
            "declaration": (None if self.declaration is None
                            else self.declaration.to_dict()),
        }


def object_token_of_entry(entry: Any) -> str | None:
    """一条池条目**声明**的对象身份令牌，或 ``None``（未声明就是未声明）。

    唯一来源 = §AE/E1b 写进 ``timeline_facts`` 的那个字符串（**不另算一个令牌**）。
    缺键、形状不对、空串一律 ``None``——绝不推断，也绝不把"没有声明"读成某个对象。
    """
    if not isinstance(entry, Mapping):
        return None
    facts = entry.get("timeline_facts")
    if not isinstance(facts, Mapping):
        return None
    token = facts.get("object_token")
    if isinstance(token, str) and token.strip():
        return token
    return None


def object_token_for_problem_digest(pool: Iterable[Any], digest: Any) -> dict[str, Any]:
    """池**自己记录**的 ``题内容摘要 -> 对象身份令牌`` 对应，或失败闭合。

    选择侧拿到的是一条**题内容摘要**（身体在选择那一刻声明的"这一次将被判定的那道
    题"），而这条绑定的键是**对象身份**。两者的对应关系**不另造**：它就写在池条目
    自己的两个字段里（``situation_facts.current_problem_content_digest`` 与
    ``timeline_facts.object_token``，都由运行时逐字写进同一条条目）。

    **失败闭合**（返回 ``object_token=None`` + 稳定原因码，绝不猜一个令牌）：
    摘要缺失/形状不对；池里没有带该摘要的条目；带该摘要的条目没有令牌；
    **同一个摘要记录到多个令牌**（``conflicting_tokens``）；**同一个令牌记录到多个
    摘要**（``token_collisions``——那时令牌不是这个摘要的忠实键）。
    """
    record: dict[str, Any] = {
        "digest": digest if isinstance(digest, str) else None,
        "object_token": None,
        "rows_with_digest": 0,
        "rows_with_token": 0,
        "conflicting_tokens": 0,
        "token_collisions": 0,
        "refusal": None,
    }
    if not isinstance(digest, str) or not digest.strip():
        record["refusal"] = "no-problem-identity-declared"
        return record
    tokens: list[str] = []
    entries = list(pool)
    for entry in entries:
        if problem_identity_of(entry) != digest:
            continue
        record["rows_with_digest"] += 1
        token = object_token_of_entry(entry)
        if token is None:
            continue
        record["rows_with_token"] += 1
        tokens.append(token)
    if not tokens:
        record["refusal"] = ("no-object-token-recorded-for-this-problem"
                             if record["rows_with_digest"] else
                             "problem-identity-not-in-the-pool")
        return record
    distinct = sorted(set(tokens))
    record["conflicting_tokens"] = len(distinct) - 1
    if len(distinct) > 1:
        record["refusal"] = "conflicting-object-tokens-for-this-problem"
        return record
    token = distinct[0]
    other_digests = {problem_identity_of(entry) for entry in entries
                     if object_token_of_entry(entry) == token}
    other_digests.discard(digest)
    other_digests.discard(None)
    record["token_collisions"] = len(other_digests)
    if other_digests:
        record["refusal"] = "object-token-recorded-for-another-problem"
        return record
    record["object_token"] = token
    return record


def declared_production_value(
    entry: Any, declaration: ObjectProductionDeclaration,
) -> float | None:
    """她**自己那条产出**的声明身份值（从她自己的自观察读），或 ``None``。

    唯一来源 = 池条目**自己的** ``after_values``（那一条转移的**后观察帧**，即她发出
    那个符号之后的那一帧）里、**已声明的**那条产出维的值。**不注入任何外部答案**：
    这里没有答案、没有算式规则、没有判定 token。

    **失败闭合**：没有 ``after_values`` / 没有那一维 / 值不是有限实数 / 等于声明的
    空值 / 非正数（声明里真实身份值全部落在 ``(0, 1]``，因此"非正"只可能是"没有这条
    符号事实"）⇒ ``None``，**绝不补一个值、绝不用邻近的行顶替**。
    """
    if not isinstance(entry, Mapping):
        return None
    values = entry.get("after_values")
    if not isinstance(values, Mapping):
        return None
    raw = values.get(declaration.produced_dimension)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    number = float(raw)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if declaration.absent_value is not None and number == float(declaration.absent_value):
        return None
    if number <= 0.0:
        return None
    return number


def verified_object_production(
    pool: Iterable[Any], *, object_token: str | None,
    declaration: ObjectProductionDeclaration,
) -> ObjectProductionBindingFact:
    """在耐久池上读一条 ``对象身份 -> 她那次被验证的产出`` 的**闭式**事实。

    它是**上面那条 (题身份, 动作身份) 绑定的对象级版本**：同一份实现、同一条状态机
    （bound/withdrawn/unbound）、同一个有界项、同一族撤回语义；只换键与值。
    """
    counts = ObjectProductionCounts()
    if object_token is None:
        return ObjectProductionBindingFact(
            object_token=None, produced_dimension=declaration.produced_dimension,
            produced_value=None, produced_declared=False, counts=counts,
            state=BINDING_STATE_UNBOUND, preference=0.0,
            freshness_steps=declaration.freshness_steps,
            freshness_used=declaration.freshness_steps is not None,
            bound_entry_refs=(), withdrawal_entry_refs=(),
            basis=BASIS_OBJECT_NO_TOKEN, declaration=declaration)
    if not declaration.gate_open_verdicts:
        # 没有门 = 这条路径失败闭合（"写入门开"这条规则的一半没有声明 ⇒ 整条不执行）。
        return ObjectProductionBindingFact(
            object_token=object_token,
            produced_dimension=declaration.produced_dimension,
            produced_value=None, produced_declared=False, counts=counts,
            state=BINDING_STATE_UNBOUND, preference=0.0,
            freshness_steps=declaration.freshness_steps,
            freshness_used=declaration.freshness_steps is not None,
            bound_entry_refs=(), withdrawal_entry_refs=(),
            basis=BASIS_OBJECT_NO_GATE, declaration=declaration)
    entries = list(pool)
    newest = len(entries) - 1
    horizon = declaration.freshness_steps
    open_rows = 0
    verified: list[tuple[int, float, str]] = []
    failed_values: list[tuple[int, float, str]] = []
    for index, entry in enumerate(entries):
        if object_token_of_entry(entry) != object_token:
            continue
        counts = ObjectProductionCounts(
            rows_on_object=counts.rows_on_object + 1,
            gate_open=counts.gate_open, gate_withheld=counts.gate_withheld,
            stale=counts.stale, verified=counts.verified, failed=counts.failed,
            without_production=counts.without_production,
            distinct_verified_values=counts.distinct_verified_values)
        verdict = entry.get("verification") if isinstance(entry, Mapping) else None
        token = None if verdict is None else str(verdict).strip()
        if token not in declaration.gate_open_verdicts:
            counts = _counts_with(counts, gate_withheld=counts.gate_withheld + 1)
            continue
        counts = _counts_with(counts, gate_open=counts.gate_open + 1)
        if horizon is not None and (newest - index) > int(horizon):
            counts = _counts_with(counts, stale=counts.stale + 1)
            continue
        open_rows += 1
        value = declared_production_value(entry, declaration)
        if value is None:
            counts = _counts_with(
                counts, without_production=counts.without_production + 1)
            continue
        reference = _entry_ref(entry)
        if token == "VERIFIED":
            counts = _counts_with(counts, verified=counts.verified + 1)
            verified.append((index, value, reference))
        elif token == "FAILED":
            counts = _counts_with(counts, failed=counts.failed + 1)
            failed_values.append((index, value, reference))
    counts = _counts_with(
        counts, distinct_verified_values=len({value for _, value, _ in verified}))
    if not open_rows:
        basis = (BASIS_OBJECT_STALE if counts.stale
                 else BASIS_OBJECT_NO_OPEN_ROW)
        return ObjectProductionBindingFact(
            object_token=object_token,
            produced_dimension=declaration.produced_dimension,
            produced_value=None, produced_declared=False, counts=counts,
            state=BINDING_STATE_UNBOUND, preference=0.0,
            freshness_steps=horizon, freshness_used=horizon is not None,
            bound_entry_refs=(), withdrawal_entry_refs=(),
            basis=basis, declaration=declaration)
    if not verified:
        return ObjectProductionBindingFact(
            object_token=object_token,
            produced_dimension=declaration.produced_dimension,
            produced_value=None, produced_declared=False, counts=counts,
            state=BINDING_STATE_UNBOUND, preference=0.0,
            freshness_steps=horizon, freshness_used=horizon is not None,
            bound_entry_refs=(), withdrawal_entry_refs=(),
            basis=BASIS_OBJECT_NO_PRODUCTION, declaration=declaration)
    # **最新的一条**已验证产出胜（声明规则；可复算：按池序取最后一条）。
    latest_index, value, reference = verified[-1]
    bound_refs = tuple(ref for _, _, ref in verified if ref)
    withdrawing = tuple(ref for _, failed_value, ref in failed_values
                        if failed_value == value and ref)
    if any(failed_value == value for _, failed_value, _ in failed_values):
        return ObjectProductionBindingFact(
            object_token=object_token,
            produced_dimension=declaration.produced_dimension,
            produced_value=value, produced_declared=True, counts=counts,
            state=BINDING_STATE_WITHDRAWN, preference=0.0,
            freshness_steps=horizon, freshness_used=horizon is not None,
            bound_entry_refs=bound_refs, withdrawal_entry_refs=withdrawing,
            basis=BASIS_OBJECT_WITHDRAWN_BY_FAILURE, declaration=declaration)
    return ObjectProductionBindingFact(
        object_token=object_token,
        produced_dimension=declaration.produced_dimension,
        produced_value=value, produced_declared=True, counts=counts,
        state=BINDING_STATE_BOUND, preference=1.0,
        freshness_steps=horizon, freshness_used=horizon is not None,
        bound_entry_refs=bound_refs, withdrawal_entry_refs=(),
        basis=BASIS_OBJECT_BOUND_ON_ONE_VERIFIED_EXPOSURE,
        declaration=declaration)


def _counts_with(counts: ObjectProductionCounts, **changes: int
                 ) -> ObjectProductionCounts:
    payload = counts.to_dict()
    payload.update(changes)
    return ObjectProductionCounts(**payload)


def object_production_matches(
    fact: ObjectProductionBindingFact, candidate_values: Iterable[float],
) -> bool:
    """这条候选**会不会产出**那条被验证过的符号（**零容差**，逐位相等）。

    ``candidate_values`` = 这条候选**自己声明的**身份坐标值（`declared_identity_value`
    的输出，与观察侧**同一份实现、同一个域**）。两边都是 ``(序号+1)/(域宽+1)``，
    因此相等就是**逐位相等**：不设容差、不取最近、不猜一个符号。
    """
    if fact.state != BINDING_STATE_BOUND or fact.produced_value is None:
        return False
    target = float(fact.produced_value)
    for value in candidate_values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if float(value) == target:
            return True
    return False
