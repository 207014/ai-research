"""W1 autonomous drive: intrinsic three-signal action selection.

The subject chooses her own actions from internal state only -- precision-
weighted prediction error (how little she understands an action), hypothesis
disagreement (how contested its outcome is), and evidence-pool gaps (which
real evidence group a completed cycle would fill) -- minus logical-tick
fatigue that prevents action-target death loops.  No conditional rule
tables, no task knowledge, no wall clock, no random source; ties resolve
by content-addressed hash.  Abstention (``None``) is a real choice: a pure
observation cycle still advances the adaptive core.

The error term is an exploration reward, and it is **gated by the recorded
consequence fact**: an exact action identity whose recorded transitions never
produced a ``VERIFIED`` consequence keeps no error-based reward (the factor is
the fraction of its recorded transitions that a real verification marked
VERIFIED).  An identity with no recorded evidence keeps the full reward and
stays explorable, and the gate recovers by itself the moment one real
consequence is recorded -- it is a read of the durable evidence pool, never a
new state, a blacklist, or a weight change.  "Predicted change, nothing
changed" therefore lowers later preference instead of attracting the subject
forever.

Two semantic corrections make the three signals actually differentiate the
candidates on real data (the pilot run scored all 176 candidates identically and
let hash order decide every selection):

* the support sub-signal of the evidence gap has three explicit tiers, so
  "never tried" (0 recorded transitions) can never be read as "tried with too
  little evidence" (1-2).  The missing-evidence meaning of the sub-signal is
  unchanged -- only the tiering expression differs -- and the other two
  sub-signals keep their exact meaning ("does another action have evidence",
  "was it tried on more than one declared target");
* an identity whose recorded attempts never produced a ``VERIFIED``
  consequence carries a **persistent bounded negative preference** derived from
  that same recorded fact: its score is capped strictly below the structural
  score floor every never-tried candidate carries (its full support sub-signal).
  This is not "cancel a reward that may already have decayed to zero"; it is an
  explicit, bounded, reversible term that keeps a recorded-but-unverified
  identity strictly behind every never-tried candidate no matter what its other
  signals are -- while leaving the identity's own score strictly positive
  whenever it still has any positive signal mass, so it can always be selected
  again and its gate can recover.  The cap is re-read from the pool on every
  call (no new state, no blacklist, nothing persisted) and disappears the
  instant one recorded transition of that exact identity is ``VERIFIED``.
  The bound is expressed in the score unit of the existing fatigue term: the
  floor on that term is ``positive_mass - cap``, which is exactly the fixed
  absolute floor of the first repair for a candidate whose mass is large, and
  vanishes (never exceeds the candidate's own reachable mass) for a candidate
  whose mass is small -- that is what keeps a pool of recorded-but-unverified
  identities selectable instead of a permanent ``no_positive_score`` silence.

Both facts -- the recorded basis and the resulting floor and penalty -- are
written into the opt-in selection trace, so any single selection stays
independently recomputable from its own trace.

Action identity is layered explicitly (see ``xiaomeng.core.action_identity``):

* parameter-level Drive memory (visits, error EMA, fatigue debt) is keyed by
  the exact content-addressed identity of the full intent -- action type plus
  every canonical parameter.  There is no modulus and no fixed 16/256 slot
  cap, so two parameter values of one type can never share a statistic;
* the core hypothesis model, the P1 ledger and the governed-memory integer
  domain are addressed only through an explicitly declared action-type ordinal
  projection.  A type that the host does not declare is a *reported boundary*,
  never a silent zero;
* all drive state is persisted as a versioned, content-verified payload on the
  same DN ``drive`` node revision chain (COPY + RETIRE), so the subject's
  curiosity survives kill-restart.  A legacy 800-value hash-bucket revision is
  refused before any write instead of being lossily reinterpreted.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

from xiaomeng.core.declared_identity import (
    DECLARED_IDENTITY_FORMULA_ID,
    declared_identity_value,
)
from xiaomeng.core.action_identity import (
    CoreActionDomain,
    canonical_action_digest,
    canonical_action_document,
    canonical_action_parameters_json,
    canonical_parameters,
    core_action_domain_of,
)
from xiaomeng.core.target_identity import is_declared_target_identity
from xiaomeng.learning.consequence_conditioning import (
    ABSTENTION_PENALTY_MAX_FRACTION,
    ABSTENTION_PREFERENCE_WEIGHT,
    DECLARED_CONDITIONING_MECHANISMS,
    DECLARED_TIE_BREAK_ORDER,
    DECLARED_VERDICT_TOKENS,
    INTO_VOID_PENALTY_MAX_FRACTION,
    INTO_VOID_PREFERENCE_WEIGHT,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2,
    SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA,
    SITUATION_IDENTITY_AXIS,
    SITUATION_AGGREGATION_BY_TARGET_PENDING,
    SITUATION_AGGREGATION_PENDING_ONLY,
    SITUATION_AGGREGATION_PROBLEM_CONTENT,
    SITUATION_FACT_SOURCE_DISPATCH_DECLARATION,
    SITUATION_FACT_SOURCE_SETTLED_ENTRY,
    SITUATION_PENALTY_MAX_FRACTION,
    SITUATION_PREFERENCE_WEIGHT,
    SITUATION_SOURCE_DECLARATION_UNAVAILABLE,
    SITUATION_SOURCE_DECLARED_PROBLEM,
    SITUATION_SOURCE_DISPATCH_DECLARATION,
    SITUATION_SOURCE_SETTLED_ENTRY,
    TIE_BREAK_FALLBACK,
    TIE_BREAK_RULES,
    action_evidence_counts,
    bounded_abstention_term,
    bounded_into_void_term,
    bounded_preference_term,
    build_tie_break_record,
    current_situation,
    compose_declared_situation_key,
    compose_problem_content_situation_key,
    declared_tie_order,
    has_evidence_identity,
    mechanism_schema,
    require_declared_aggregation,
    require_declared_fact_source,
    situation_aggregation_declaration,
    situation_fact_source_declaration,
    situation_consequence_fact,
)
from xiaomeng.learning.verified_binding import (
    BINDING_PENALTY_MAX_FRACTION,
    BINDING_PREFERENCE_WEIGHT,
    OBJECT_PRODUCTION_BINDING_SCHEMA,
    OBJECT_PRODUCTION_BINDING_VERSION,
    VERIFIED_BINDING_CYCLE_SCHEMA,
    VERIFIED_BINDING_SCHEMA,
    VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION,
    ObjectProductionBindingFact,
    ObjectProductionDeclaration,
    bounded_binding_term,
    object_production_matches,
    object_token_for_problem_digest,
    rollback_plan,
    verified_binding,
    verified_object_production,
)
from xiaomeng.learning.internal_value import (
    DECLARED_INTERNAL_VALUE_MODES,
    INTERNAL_VALUE_TERM_SCHEMA,
    INTERNAL_VALUE_VERSION,
    BodyAnchoredFacts,
    bounded_internal_value_term,
    internal_value_fact,
)
from xiaomeng.learning.goal_matching import (
    DECLARED_GOAL_MATCHING_MECHANISMS,
    DECLARED_GOAL_SEGMENT_LOCATORS,
    GOAL_DIRECTED_MATCHING_SCHEMA,
    GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE,
    GOAL_MATCH_NO_MEMBER_PREDICTION,
    GOAL_MATCH_PREFERENCE_WEIGHT,
    GOAL_MATCH_UNDECLARED,
    bounded_goal_match_term,
    goal_match_term,
    goal_segment_instance,
    require_goal_matching_mechanism,
)
from xiaomeng.learning.exploration_tiers import (
    EXPLORATION_TIER_ORDER,
    TIER_NEVER_TRIED,
    TIER_POSITIVE_INFORMATION,
    TIER_TRIED_NO_INFORMATION,
    exploration_declaration,
    exploration_rotation_index,
    exploration_rotation_record,
    is_exploration_turn,
    recorded_tier,
)
from xiaomeng.neural.graph import DigitalNeuronGraph, ValidationError
from xiaomeng.neural.precision import PrecisionTracker

DRIVE_MARKER = "drive:state"
DRIVE_ACTION_MARKER = "drive:action"
DRIVE_PAIR_MARKER = "drive:pair"
NODE_KIND = "drive"
DRIVE_ACTION_NODE_KIND = "drive-action"
DRIVE_PAIR_NODE_KIND = "drive-pair"
DRIVE_SCOPE = "drive"
DRIVE_LAYER = 0  # present-moment behaviour layer (T0)
DRIVE_TIMESCALE = 1.0

# Versioned parameter-identity state.  Every exact parameter-level action owns
# one node whose *latent* holds its real statistics ([visits, error_ema, 0]);
# every exact (action identity, target) pair owns one node whose latent holds
# [visits, debt, last].  A small version root node carries only the schema
# marker.  Node identity and evidence refs carry canonical action evidence and
# the schema version -- never the learnable numbers, which live in the
# same-width latent on the same neural topology and grow per node.
DRIVE_STATE_SCHEMA = "xiaomeng.drive-param-identity.v2"
DRIVE_SCHEMA_REF = f"drive-schema:{DRIVE_STATE_SCHEMA}"
DRIVE_ACTION_ID_REF_PREFIX = "drive-action-id:"
DRIVE_ACTION_TYPE_REF_PREFIX = "drive-action-type:"
DRIVE_ACTION_PARAMS_REF_PREFIX = "drive-action-params:"
DRIVE_PAIR_KEY_REF_PREFIX = "drive-pair-key:"
DRIVE_PAIR_ACTION_REF_PREFIX = "drive-pair-action:"
DRIVE_PAIR_TARGET_REF_PREFIX = "drive-pair-target:"

_LATENT_WIDTH = 3

# The pre-unification format was a single 800-value vector of hash buckets:
# 16 visits + 16 error EMAs + 256*3 fatigue/pair values.  Its statistics were
# already merged across distinct parameter values, so it cannot be upgraded
# losslessly.  Only its width is used, to detect and refuse it; it is never
# reinterpreted as parameter identity ("不要保留 800 宽重解释").
LEGACY_STATE_WIDTH = 16 + 16 + 256 * 3

_SCHEMA_MARKER = 2.0

# -- Locked calibration (spec section 8; grid-locked before acceptance) --
MOVE_GRID = ((120, 120), (360, 240), (600, 360), (840, 180))
RELATIVE_MOVES = ((-240, 0), (240, 0), (0, -180), (0, 180))
CLICK_BUTTONS = ("left",)
KEY_ALPHABET = ("left", "right", "up", "down")
GENERIC_KEY_ALPHABET = KEY_ALPHABET + tuple(
    list("abcdefghijklmnopqrstuvwxyz0123456789") +
    ["space", "enter", "escape", "tab", "backspace", "shift", "ctrl", "alt",
     "home", "end", "pageup", "pagedown", "insert", "delete"]
)
WRITE_TEXTS = ("note",)
W_ERROR = 1.0
W_DISAGREEMENT = 1.0
W_GAP = 1.0
ERROR_EMA_DECAY = 0.9
FATIGUE_EXPONENT_CAP = 20

# -- Evidence support tiers (semantic correction; not a calibration) ----------
# The support sub-signal answers "how much of this identity's *own* evidence is
# still missing".  It has three explicit tiers so that "never tried" can never
# be read as "tried with too little evidence":
#   * 0 recorded transitions   -> the evidence is entirely missing;
#   * 1..SUPPORT_GAP_SAMPLES-1 -> partially missing: strictly less missing than
#     none and strictly more than enough;
#   * >= SUPPORT_GAP_SAMPLES   -> the support gap is closed (0.0).
# The tier values are sub-signal values in [0, 1] that enter with the existing,
# unchanged weight; the sample threshold (3) is the one the signal always used.
SUPPORT_GAP_SAMPLES = 3
SUPPORT_GAP_PARTIAL = 0.5

# -- Persistent bounded preference for a recorded-but-unverified identity ------
# An identity with recorded transitions that never produced a VERIFIED
# consequence has been *tried* and the world confirmed no effect.  That fact
# must lower the preference persistently instead of only cancelling an error
# reward that may itself have decayed to zero.  The preference is a **cap on
# the identity's score** (the score unit of the existing fatigue term), never a
# fixed subtraction from it:
#
#   * every never-tried candidate carries its full support sub-signal
#     (0 recorded transitions -> ``support_gap == 1.0``), which enters the
#     normalized score with weight ``w_gap / 3`` no matter what every other
#     signal does; that is a *structural* positive lower bound, not an
#     accident of one pool;
#   * a recorded-but-unverified identity's score is capped at
#     :data:`UNVERIFIED_CONSEQUENCE_SCORE_CAP_FRACTION` of that structural
#     lower bound, so "never tried" outranks "tried without a consequence" for
#     every pool and every other signal;
#   * the cap stays strictly positive whenever the identity still has any
#     positive signal mass, so the identity keeps its place in the selection
#     when it really is the best available option -- this is a preference,
#     never a gate, a blacklist, or a permanent exclusion.  (A fixed absolute
#     floor of the same order as the whole positive mass made the entire pool
#     score negative on the real text channel -- 11 recorded identities all at
#     -0.333333 with ``no_positive_score`` and permanent silence -- and the
#     deadlock was not escapable: recovering the reward requires a VERIFIED
#     consequence, and a VERIFIED consequence requires a production.)
# It is derived from the evidence pool on every call and vanishes as soon as one
# recorded transition of that exact identity is VERIFIED.  The trace reports it
# as a fatigue value (the score unit): ``consequence_floor`` is the floor on the
# fatigue term the recorded fact implies (``positive_mass - cap``, clamped to
# the candidate's own reachable mass) and ``consequence_penalty`` the amount it
# actually added.
UNVERIFIED_CONSEQUENCE_SCORE_CAP_FRACTION = 0.5

# The recorded-verification token that means "this transition produced an
# independently verified consequence".  It is the episode contract's status
# vocabulary (VERIFIED / FAILED / INCONCLUSIVE); only the exact token counts,
# any other value (including a missing field) is read as "no verified
# consequence" and never coerced.  The token itself comes from the one declared
# verdict vocabulary (``learning.consequence_conditioning``), never a second
# literal.
EVIDENCE_VERIFIED_STATUS = DECLARED_VERDICT_TOKENS[0]

# -- Situation-conditioned consequence (declared mechanism; off by default) ----
# The gate above reads *one* fact: "this exact identity was tried and never
# produced a VERIFIED consequence".  It is deliberately situation-blind, so it
# cannot answer the question this channel's dense, real consequence signal can
# answer: "in the reading situation I am in right now, what verdict does
# emitting this symbol get?"  That structure -- (declared situation identity,
# exact action identity) -> recorded verdict distribution -- lives in
# ``xiaomeng.learning.consequence_conditioning`` (one implementation, used here
# and independently recomputable from the durable evidence pool).
#
# It is engaged **only when the host's body declares the mechanism** (the
# declaration rides the body descriptor; see
# ``consequence_conditioning_declaration``).  Not declared -> nothing in this
# class changes: no situation is read, no term is computed, the traced
# candidate dicts keep their exact former key set, and the score expression is
# the same float expression it always was.
#
# When it is declared, the recorded preference enters as one *added, bounded*
# term outside the locked weight normalization (``W_ERROR`` /
# ``W_DISAGREEMENT`` / ``W_GAP`` and their normalization are untouched):
#
#   * positive only when that exact situation really recorded a VERIFIED
#     production -- the same condition under which the identity-level floor
#     above is already 0.0, so it can never lift a "tried and never verified"
#     identity past its cap;
#   * bounded on the negative side by a fraction of the candidate's own
#     reachable positive mass (``bounded_preference_term``), so it can never
#     drive the whole pool non-positive (the permanent-silence shape the real
#     text roots hit when a fixed absolute floor was subtracted).
SITUATION_CONDITIONING_MECHANISM = SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM
SITUATION_CONDITIONING_SCHEMA = SITUATION_CONDITIONED_CONSEQUENCE_SCHEMA
SITUATION_CONDITIONING_AXIS = SITUATION_IDENTITY_AXIS


def _goal_comparison_pairs(
    goal_segment: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    """目标段条目 → ``((目标维度, 预测维度), ...)`` 的声明式配对（唯一实现）。

    规则（写在声明里、可复算）：

    - 声明了**一个**预测维度时，目标段的每一维都与它比（例如目标段是一段符号、
      预测侧只有一个"我最近一次产出的符号身份"维度）；
    - 声明了**多个**预测维度时，两者数量必须相同，逐项按位置配对；
    - 数量不符一律 ``ValueError``：绝不猜一个配对。
    """
    goal_dimensions = tuple(str(item) for item in goal_segment["goal_dimensions"])
    predicted_dimensions = tuple(
        str(item) for item in goal_segment["predicted_dimensions"])
    if not predicted_dimensions:
        raise ValueError(
            "a declared goal segment must name the prediction dimension(s) it "
            "is compared with")
    if len(predicted_dimensions) == 1:
        return tuple((dimension, predicted_dimensions[0])
                     for dimension in goal_dimensions)
    if len(predicted_dimensions) != len(goal_dimensions):
        raise ValueError(
            "the declared goal segment has "
            f"{len(goal_dimensions)} goal dimension(s) but "
            f"{len(predicted_dimensions)} prediction dimension(s); a pairing "
            "cannot be guessed")
    return tuple(zip(goal_dimensions, predicted_dimensions))


def _candidate_precedes(candidate: tuple, incumbent: tuple) -> bool:
    """候选是否**严格优于**当前最优？（声明打平次序，失败闭合在调用方）

    比较次序：

    1. 总分（越大越优先）——**只在分数精确相等时才进入下面的声明次序**；
    2. 声明打平次序的四元键（弃答项 → 发空项 → 判定偏好 → 情境记录条数，每一项
       越大越优先；只有 v2 声明下才存在，v1 / 未声明时恒为 ``None``）；
    3. 回落：内容哈希（小者优先）——**与改动前逐位相同**的那一条。

    分数不等时第 1 条即定胜负，因此打分算术一分未改：声明次序只裁决精确打平。
    """
    candidate_score = candidate[0]
    incumbent_score = incumbent[0]
    if candidate_score != incumbent_score:
        return candidate_score > incumbent_score
    candidate_order, incumbent_order = candidate[1], incumbent[1]
    if candidate_order is not None and incumbent_order is not None:
        for index in range(len(TIE_BREAK_RULES)):
            if candidate_order[index] != incumbent_order[index]:
                return candidate_order[index] > incumbent_order[index]
    return candidate[2] < incumbent[2]

# -- Cross-member comparability band (comparison semantics, not a calibration) --
# ``_disagreement`` compares members dimension by dimension, so the comparison
# is only meaningful between members whose predictions live in the same unit
# space as the observation they are predicting.  On the real live-pilot data
# root one registered member's forward output was ~257x smaller than the
# observation (and every other member), so its per-dimension variance dominated
# the summed total and saturated the signal at ~1.0 for every one of the 176
# candidates: the "how contested is this action" signal carried no information
# at all and hash order decided every selection.
#
# The rule below is a declared, reproducible magnitude band, applied uniformly
# to every member from the same prediction round: a member participates only
# when the mean absolute value of its prediction is within the band relative to
# the mean absolute observation over the same dimensions.  It is a
# comparability rule, never a member whitelist and never a special case for one
# member type: any member that really predicts in the observation's unit space
# passes, and every excluded member is reported with its measured ratio so the
# choice stays independently recomputable.  The band is deliberately wide (a
# factor of 5 either way): it rejects order-of-magnitude unit mismatches
# (the real pilot member is off by ~257x) while a member whose prediction is
# merely scaled by a moderate factor of the observation still counts as the
# same unit space.
DISAGREEMENT_SCALE_BAND = (0.2, 5.0)
DISAGREEMENT_SCALE_SCHEMA = "drive-disagreement-scale-v1"

# §AO：**逐候选遥测**（声明式、默认关闭）——把"每个候选在**选择那一刻**"的两个信号
# 与"每个候选自己的 DN 预测在声明维上的取值"落进**耐久事件**。为什么需要它（§AL 的
# 教训，逐字）：`data/ai-credit-1` 全根 **0 命中** `error_signal` / `disagreement`
# ⇒ 逐周期的分解只能**反解复算**（§AL 的"自检"因此只是**代数恒等式**，不是独立来源）；
# §AM 另有一条量不到的缺口：**"DN 是在复制参数还是在预测未来"**——逐候选的 DN 预测
# 没有落盘 ⇒ 量不到。这一条声明把这三样一起落账。
CANDIDATE_TELEMETRY_SCHEMA = "drive-candidate-telemetry-cycle-v1"
CANDIDATE_TELEMETRY_DECLARATION_SCHEMA = "drive-candidate-telemetry-declaration-v1"
# **声明的**要落账的 DN 预测维（闭集；每个名字必须在本通道**自己声明的观察维序**里，
# 由运行时核对——核对不过 ⇒ 拒绝启动，绝不发一条注定写空值的声明）。取这两维的理由：
#   * `self_produced_symbol_identity`（518）= 她自己产出的符号身份 ⇒ 回答"她是不是在
#     产出自己预测的那个符号"（§AM 的 52/52）以及"她是在复制参数还是在预测未来"；
#   * `self_verdict_verified`（515）= 判定指示维 ⇒ 回答"她的前向到底会不会判对错"。
CANDIDATE_TELEMETRY_DIMENSIONS: tuple[str, ...] = (
    "self_produced_symbol_identity", "self_verdict_verified")
# 每个候选的**固定字段数**（上界 = 候选数 × 这个固定数，与运行时长、池大小**无关**）：
#   * 9 个标量/身份字段；
#   * 3 个**嵌套**块（都是**既有实现已经算出**的记录，逐字落账、不另写一份）：
#     ① `disagreement_detail` —— 可比带是一道**真门**：成员被整体排除时分歧项会变 0，
#        不落这个块，落下来的 `disagreement` 就**有歧义**（"没分歧"与"没测到"分不开）；
#     ② `consequence_basis` —— `consequence_factor` 与 `evidence_entries`/`verified_entries`：
#        本根 **74.2% 的候选行 `error_signal` 严格为 0**（§AL 的分解），**只有这两个字段**
#        能把"**被后果门乘成 0**"与"**还没测到误差**"分开；
#     ③ `dn_predicted` / `dn_predicted_members` —— 逐候选的 DN 预测在**声明的两维**上的取值
#        （补 §AM 明确留下的缺口："DN 是在复制参数还是在预测未来"量不到）。
CANDIDATE_TELEMETRY_SCALAR_FIELDS: tuple[str, ...] = (
    "action_id", "action_type", "error_signal", "error_signal_raw",
    "disagreement", "score", "consequence_factor",
    "consequence_evidence_entries", "consequence_verified_entries")
CANDIDATE_TELEMETRY_NESTED_FIELDS: tuple[str, ...] = (
    "disagreement_detail", "consequence_basis", "dn_predicted",
    "dn_predicted_members")
CANDIDATE_TELEMETRY_FIELD_COUNT = (
    len(CANDIDATE_TELEMETRY_SCALAR_FIELDS)
    + len(CANDIDATE_TELEMETRY_NESTED_FIELDS))
# "这一条候选的 DN 预测为什么没有落账"的稳定原因码（闭集；只记账，绝不编一个值）。
CANDIDATE_TELEMETRY_REASONS: tuple[str, ...] = (
    "no-hypotheses-for-this-action-ordinal",   # 假设集里没有这条动作（同分歧信号口径）
    "no-member-prediction-for-this-candidate",  # 没有成员给出这条候选的预测
    "member-predicted-none-of-the-declared-dimensions",  # 成员预测里没有这两个维
)
# Backward-compatible alias: the exact parameter identity digest.
action_digest_of = canonical_action_digest


class DriveError(RuntimeError):
    """Drive-layer failure; the learning loop continues without the drive."""


class DriveLegacyStateError(DriveError):
    """A legacy hash-bucket drive revision cannot be upgraded losslessly.

    Raised *before any write*.  The original revision bytes are left untouched;
    the caller must not silently reinterpret 800 merged buckets as parameter
    identities or zero them out.
    """


class DriveStateError(DriveError):
    """The persisted drive state is present but not restorable (fail closed)."""


def _span(observer: Callable[[str, float], Any] | None, name: str,
          started: float) -> None:
    """§R 阶段 1 只读 span：把一段选择的 `perf_counter` 差值交给宿主计时器。

    **只读**：这个函数只读时钟并调用宿主给的回调；它不返回任何值、不参与任何
    打分/排序/选择，回调抛异常也被吞掉（观测绝不允许改变选择）。
    `observer is None`（缺省：单元测试桩、回放探针、恢复重建）时**连时钟都不读**。
    """
    if observer is None:
        return
    try:
        observer(str(name), time.perf_counter() - started)
    except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
        pass


class DriveSelector:
    """Intrinsic three-signal selector wired as ``action_selector``."""

    def __init__(self, coordinator: Any, graph: DigitalNeuronGraph,
                 precision: PrecisionTracker, *,
                 fatigue_growth: float = 2.0,
                 fatigue_cap_ticks: int = 64,
                 w_error: float = W_ERROR,
                 w_disagreement: float = W_DISAGREEMENT,
                 w_gap: float = W_GAP,
                 save_topology: Callable[[], None] | None = None,
                 trace_selections: bool = False,
                 consequence_conditioning: bool = False,
                 consequence_conditioning_mechanism: str | None = None,
                 situation_aggregation: str | None = None,
                 situation_fact_source: str | None = None,
                 goal_matching: bool = False,
                 goal_matching_mechanism: str | None = None,
                 goal_matching_locator: str | None = None,
                 goal_matching_segment_offset: int = 0,
                 goal_matching_segment_length: int = 1,
                 goal_matching_distance_scale: float = 1.0,
                 goal_matching_weight: float = GOAL_MATCH_PREFERENCE_WEIGHT,
                 exploration_mechanism: str | None = None,
                 exploration_interval: int | None = None,
                 verified_binding: bool = False,
                 object_production_binding: "ObjectProductionDeclaration | None" = None,
                 internal_value_mode: str | None = None,
                 candidate_telemetry: bool = False,
                 phase_observer: Callable[[str, float], Any] | None = None,
                 ) -> None:
        if not isinstance(graph, DigitalNeuronGraph):
            raise TypeError("graph must be a DigitalNeuronGraph")
        if not isinstance(precision, PrecisionTracker):
            raise TypeError("precision must be a PrecisionTracker")
        if fatigue_growth <= 1.0 or fatigue_cap_ticks < 1:
            raise ValueError("fatigue growth must exceed 1 and cap be positive")
        if not isinstance(trace_selections, bool):
            raise TypeError("trace_selections must be a bool")
        if not isinstance(consequence_conditioning, bool):
            raise TypeError("consequence_conditioning must be a bool")
        if consequence_conditioning_mechanism is not None:
            # 声明了具体机制就必须同时声明这条机制开着；未知 id 失败闭合（绝不
            # 静默回退到 v1）。
            if not consequence_conditioning:
                raise ValueError(
                    "consequence_conditioning_mechanism requires "
                    "consequence_conditioning=True; a mechanism without the "
                    "mechanism switch is refused instead of being ignored")
            if consequence_conditioning_mechanism \
                    not in DECLARED_CONDITIONING_MECHANISMS \
                    or consequence_conditioning_mechanism == "none":
                raise ValueError(
                    "unknown consequence conditioning mechanism "
                    f"{consequence_conditioning_mechanism!r}; the declared "
                    f"mechanisms are {list(DECLARED_CONDITIONING_MECHANISMS)}")
        if situation_aggregation is not None:
            # 声明的聚合方式：未知取值失败闭合；没声明机制时不许声明聚合（它是那条
            # 机制的情境键的一部分，静默忽略一份声明是不允许的）。
            require_declared_aggregation(situation_aggregation)
            if not consequence_conditioning:
                raise ValueError(
                    "situation_aggregation requires the declared consequence "
                    "conditioning mechanism; an aggregation without it is "
                    "refused instead of being ignored")
            if consequence_conditioning_mechanism is not None \
                    and consequence_conditioning_mechanism != (
                        SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2):
                raise ValueError(
                    "situation_aggregation belongs to "
                    f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; it is "
                    f"refused for mechanism "
                    f"{consequence_conditioning_mechanism!r}")
        if situation_fact_source is not None:
            # 声明的**情境事实来源**：未知取值失败闭合；没声明机制时不许声明它；
            # ``dispatch-time-declaration`` 还需要 ``pending-only`` 聚合（那份事实
            # 里没有分区身份）。
            require_declared_fact_source(situation_fact_source)
            if not consequence_conditioning:
                raise ValueError(
                    "situation_fact_source requires the declared consequence "
                    "conditioning mechanism; it is refused instead of being "
                    "ignored")
            if consequence_conditioning_mechanism is not None \
                    and consequence_conditioning_mechanism != (
                        SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2):
                raise ValueError(
                    "situation_fact_source belongs to "
                    f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; it is "
                    f"refused for mechanism "
                    f"{consequence_conditioning_mechanism!r}")
            if situation_fact_source == (
                    SITUATION_FACT_SOURCE_DISPATCH_DECLARATION) \
                    and (situation_aggregation or (
                        SITUATION_AGGREGATION_BY_TARGET_PENDING)) != (
                        SITUATION_AGGREGATION_PENDING_ONLY):
                raise ValueError(
                    "situation_fact_source 'dispatch-time-declaration' carries "
                    "no partition identity, so it requires situation_aggregation "
                    f"{SITUATION_AGGREGATION_PENDING_ONLY!r}")
        # 声明的**目标匹配**通道（缺省关闭）：对每个候选动作取已登记成员的下一
        # 观察预测，与**身体声明的目标段**比一个有界距离，距离越小分越高。关闭时
        # 下面的分支一条都不走，本类的行为与这条通道出现之前逐位相同。
        if not isinstance(goal_matching, bool):
            raise TypeError("goal_matching must be a bool")
        if goal_matching and consequence_conditioning:
            # 一次只声明一个已声明机制（入口/环境侧已拒绝过；这里再失败闭合一次，
            # 直接构造 Drive 时同样不会出现"两条通道一起开"）。
            raise ValueError(
                "the goal-matching channel and the consequence-conditioning "
                "mechanism are two declared mechanisms; exactly one may be "
                "declared per run")
        if goal_matching_mechanism is not None:
            if not goal_matching:
                raise ValueError(
                    "goal_matching_mechanism requires goal_matching=True; a "
                    "mechanism without the channel switch is refused instead of "
                    "being ignored")
            require_goal_matching_mechanism(goal_matching_mechanism)
        if goal_matching_locator is not None:
            if not goal_matching:
                raise ValueError(
                    "goal_matching_locator requires goal_matching=True; a locator "
                    "without the channel switch is refused instead of being "
                    "ignored")
            if goal_matching_locator not in DECLARED_GOAL_SEGMENT_LOCATORS:
                raise ValueError(
                    f"unknown goal-segment locator {goal_matching_locator!r}; the "
                    f"declared locators are "
                    f"{list(DECLARED_GOAL_SEGMENT_LOCATORS)}")
        if goal_matching:
            if goal_matching_mechanism is None:
                raise ValueError(
                    "a declared goal-matching channel must name its mechanism; "
                    "the mechanism is never defaulted")
            if isinstance(goal_matching_segment_offset, bool) \
                    or not isinstance(goal_matching_segment_offset, int) \
                    or goal_matching_segment_offset < 0:
                raise ValueError(
                    "goal_matching_segment_offset must be a non-negative integer")
            if isinstance(goal_matching_segment_length, bool) \
                    or not isinstance(goal_matching_segment_length, int) \
                    or goal_matching_segment_length < 1:
                raise ValueError(
                    "goal_matching_segment_length must be a positive integer")
            if isinstance(goal_matching_distance_scale, bool) \
                    or not isinstance(goal_matching_distance_scale, (int, float)) \
                    or not math.isfinite(float(goal_matching_distance_scale)) \
                    or float(goal_matching_distance_scale) <= 0.0:
                raise ValueError(
                    "goal_matching_distance_scale must be a finite positive "
                    "number")
            if isinstance(goal_matching_weight, bool) \
                    or not isinstance(goal_matching_weight, (int, float)) \
                    or not math.isfinite(float(goal_matching_weight)) \
                    or not 0.0 <= float(goal_matching_weight) <= 1.0:
                raise ValueError(
                    "the declared goal-matching weight must be finite and inside "
                    f"[0, 1] (got {goal_matching_weight!r}); an out-of-range "
                    "weight is refused instead of being clamped")
        weight_sum = w_error + w_disagreement + w_gap
        if weight_sum <= 0.0:
            raise ValueError("drive weights must sum to a positive value")
        # 声明的**探索分层与轮转**（缺省关闭 = 旧路径逐位不变，见
        # ``learning/exploration_tiers.py`` 的模块文档：真机诊断显示"试过零 VERIFIED"
        # 的持续负偏好把整个盘面压成精确同分，随后由内容哈希恒定裁决，探索一次性
        # 结束）。半份声明、未知机制 id、非法周期一律在这里失败闭合。
        if not isinstance(exploration_mechanism, (str, type(None))):
            raise TypeError(
                "exploration_mechanism must be a declared mechanism id or None")
        if isinstance(exploration_interval, bool) or not isinstance(
                exploration_interval, (int, type(None))):
            raise TypeError(
                "exploration_interval must be an integer or None")
        self._exploration = exploration_declaration(
            exploration_mechanism, exploration_interval)
        self._exploration_enabled = self._exploration is not None
        self._coordinator = coordinator
        self._graph = graph
        self._precision = precision
        # §R 阶段 1：只读分相计时回调（缺省 None ⇒ 选择循环里一行观测代码都不执行）。
        # 它只被 `select()` 里的 `_span(...)` 读，返回 None，绝不参与打分/排序/选择。
        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("phase_observer must be callable or None")
        self._phase_observer = phase_observer
        self._growth = float(fatigue_growth)
        self._cap = int(fatigue_cap_ticks)
        self._w_error = float(w_error) / weight_sum
        self._w_dis = float(w_disagreement) / weight_sum
        self._w_gap = float(w_gap) / weight_sum
        self._save_topology = save_topology
        # Read-only selection observability.  When false this adds no structure
        # and no work to the selection loop; when true it stores only the signal
        # values the loop already computed for this one call, so the scoring
        # formula and the returned choice are unchanged.
        self._trace_selections = trace_selections
        # Declared mechanism (default off): read the (declared situation
        # identity, exact action identity) -> recorded verdict structure and let
        # its bounded preference enter the score.  Off -> every branch below is
        # skipped, so this class behaves exactly as it did before the mechanism
        # existed.  ``consequence_conditioning_mechanism`` names *which* declared
        # mechanism this run declared (default: v1, i.e. the pre-existing one);
        # it only selects the declared situation-key form and, for v2, the added
        # abstention term -- it never changes a verdict's meaning or a weight.
        self._consequence_conditioning = consequence_conditioning
        self._situation_mechanism = (
            consequence_conditioning_mechanism
            if consequence_conditioning_mechanism is not None
            else SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM)
        # 声明式情境键聚合（缺省 = 今天的行为：``<target_id>|pending=<0|1>``）。
        # 它只决定情境键怎么拼，绝不改任何打分、判定或门。
        self._situation_aggregation = (
            situation_aggregation if situation_aggregation is not None
            else SITUATION_AGGREGATION_BY_TARGET_PENDING)
        # 声明的**情境事实来源**（缺省 = 今天的行为：上一条已结算证据条目）。
        self._situation_fact_source = (
            situation_fact_source if situation_fact_source is not None
            else SITUATION_FACT_SOURCE_SETTLED_ENTRY)
        # 声明的**目标匹配**通道（缺省关闭 = 旧路径逐位不变）。它只读：身体自己
        # 声明的目标段实例（哪些观察维度算目标、它们的值、跟哪一维比）与已登记
        # 成员的下一观察预测；不新建模型、不改任何门、不写任何状态。
        self._goal_matching = goal_matching
        self._goal_mechanism = (
            goal_matching_mechanism if goal_matching_mechanism is not None
            else GOAL_MATCH_UNDECLARED)
        self._goal_locator = goal_matching_locator
        self._goal_segment_offset = int(goal_matching_segment_offset)
        self._goal_segment_length = int(goal_matching_segment_length)
        self._goal_distance_scale = float(goal_matching_distance_scale)
        self._goal_weight = float(goal_matching_weight)
        # 这一次选择读到的目标段（只读事实，写进轨迹；未声明通道时恒为 None）。
        self._last_goal_segment: dict[str, Any] | None = None
        self._last_goal_absent_reason: str | None = None
        # 这一次选择用的来源标注（只读事实，写进轨迹）。
        self._last_situation_source: str | None = None
        # **已验证的一次暴露即绑定**（§D/D2，缺省关闭 = 旧路径逐位不变）。
        # 打开后，``(题身份, 动作身份) -> 已验证`` 的**闭式**事实作为一条新增的、
        # 有界的打分项参与选择：题身份由**身体自己声明**
        # （``situation_facts.current_problem_content_digest``），一次 VERIFIED 即绑定
        # （n = 1，没有统计门），同一 (题身份, 动作身份) 上出现 FAILED 即撤回。
        # 它不替代既有统计生长、不改任何门、不给任何"从未被验证"的候选加分。
        self._verified_binding = verified_binding
        if not isinstance(verified_binding, bool):
            raise TypeError("verified_binding must be a bool")
        # 内部价值通道（声明式，默认 ``None`` = 未声明 = 该打分槽不存在，逐位不变）。
        # 它**不是门、不是目标**：只在打分里加一条**有界**项，形状照果蝇"读出侧的调制"。
        self._internal_value_mode: str | None = internal_value_mode
        if internal_value_mode is not None:
            if internal_value_mode not in DECLARED_INTERNAL_VALUE_MODES:
                raise ValueError(
                    f"unknown internal_value_mode {internal_value_mode!r}; the "
                    f"declared modes are {DECLARED_INTERNAL_VALUE_MODES} (an unknown "
                    "mode is refused instead of being silently read as the default)")
        # §AK：这条绑定路径的**对象级**声明（缺省 None = 关闭 ⇒ 该打分槽逐位等于
        # 今天）。声明它时它**自己就是使能者**：既有的 `binding["term"]` 槽照旧只有
        # 一个（**不新增打分项**），但槽里放的是 ``对象身份 -> 她那次被验证的产出``
        # 的闭式事实（键与值都换掉，见 `learning/verified_binding.py` §AK 段）。
        self._object_production_binding: ObjectProductionDeclaration | None = (
            object_production_binding)
        if object_production_binding is not None:
            if not isinstance(object_production_binding, ObjectProductionDeclaration):
                raise TypeError(
                    "object_production_binding must be an "
                    "ObjectProductionDeclaration or None")
            if not verified_binding:
                # 一条声明"放进了槽里"却没人读它 = 空转声明：拒绝，绝不静默。
                raise ValueError(
                    "object_production_binding requires verified_binding=True: the "
                    "declaration replaces the key and the value of the one existing "
                    "binding term, so the slot itself must exist")
        # 这一次选择读到的题身份与那条绑定事实（只读；未声明时恒为 None）。
        self._last_binding_problem: str | None = None
        # §AK：这一次选择解析出的**对象身份**与它上面那条产出级事实（只读；
        # 未声明对象级路径时恒为 None）。解析过程逐字进轨迹（摘要→令牌的对应、
        # 冲突/撞车计数、拒绝原因码），因此"这一次的键凭什么"可复算。
        self._last_object_binding_key: dict[str, Any] | None = None
        self._last_object_binding_fact: ObjectProductionBindingFact | None = None
        # 这一次选择用的动作参数声明（**每周期只读一次**；未声明对象级路径时恒 None）。
        self._last_object_binding_schema: Mapping[str, Any] | None = None
        # 读侧交回的身份**记录**（规则 / 理由码 / pinned / 题面 / 摘要）——逐字进
        # 选择轨迹，于是"这一次的键凭什么、跟写侧是不是同一个"可复算（§F/F2）。
        self._last_binding_identity: dict[str, Any] | None = None
        self._last_binding_fact: dict[str, Any] | None = None
        # 这一次选择每一条候选读到的绑定事实（只读；写进选择轨迹）。
        self._last_binding_records: list[dict[str, Any]] = []
        # §AO：**逐候选遥测**（声明式、默认关闭）。打开后，这一次选择里**每一个候选**
        # 已经算出的信号（误差/分歧/分数/后果门事实/分歧可比带记录）与**该候选自己的
        # DN 预测在声明两维上的取值**逐条落账（写进选择轨迹 ⇒ 由运行时写进耐久事件与
        # 证据池）。它**只记录已经算出的量**：不改任何打分、不改任何门、不新增任何数值。
        self._candidate_telemetry = bool(candidate_telemetry)
        self._last_candidate_telemetry: dict[str, Any] | None = None
        # The situation identity the last selection really used (declared
        # mechanism only; None in every other mode).
        self._last_situation: str | None = None
        self._last_selection_trace: dict[str, Any] | None = None
        # Parameter-level memory, keyed by the exact action identity.  No fixed
        # slot count: the working set is the set of identities actually seen.
        self._actions: dict[str, dict[str, Any]] = {}
        # Fatigue/pair memory keyed by the exact (action identity, target) pair.
        self._pairs: dict[str, dict[str, Any]] = {}
        # Live DN node ids for the version root and each identity's statistic
        # node, plus the values already committed so an unchanged identity is
        # never rewritten (which would be a no-op COPY collision).
        self._root_node_id: str | None = None
        self._action_nodes: dict[str, str] = {}
        self._pair_nodes: dict[str, str] = {}
        self._persisted_action_latent: dict[str, tuple[float, ...]] = {}
        self._persisted_pair_latent: dict[str, tuple[float, ...]] = {}
        self._dirty_actions: set[str] = set()
        self._dirty_pairs: set[str] = set()
        # Explicit boundary records: consumers that cannot express a projection
        # are reported here instead of silently contributing a zero signal.
        self._boundaries: list[dict[str, Any]] = []
        self._boundary_records_dropped = 0
        self._domain_cache: CoreActionDomain | None = None
        self._restore()

    # -- selection ------------------------------------------------------------
    def select(self, logical_tick: int, core: Any) -> Mapping[str, Any] | None:
        """Pick the next action from intrinsic signals; None = observe."""
        if not isinstance(logical_tick, int) or logical_tick < 0:
            raise ValueError("logical_tick must be a non-negative integer")
        if self._trace_selections:
            self._last_selection_trace = None
        self._last_situation = None
        if self._candidate_telemetry_declared():
            # §AO：逐候选遥测**每周期从头开始**（早退路径没有读到任何候选 ⇒ 记录里
            # 就必须如实是"没有"，绝不把上一周期的候选留给这一周期）。
            self._last_candidate_telemetry = {
                "schema": CANDIDATE_TELEMETRY_SCHEMA,
                "declaration": {
                    "schema": CANDIDATE_TELEMETRY_DECLARATION_SCHEMA,
                    "declared_by": "drive-candidate-telemetry",
                    "predicted_dimensions": list(CANDIDATE_TELEMETRY_DIMENSIONS),
                    "scalar_fields": list(CANDIDATE_TELEMETRY_SCALAR_FIELDS),
                    "nested_fields": list(CANDIDATE_TELEMETRY_NESTED_FIELDS),
                    "field_count_per_candidate": int(
                        CANDIDATE_TELEMETRY_FIELD_COUNT),
                    "reason_codes": list(CANDIDATE_TELEMETRY_REASONS),
                    "reads": ("only signals this selection has already computed "
                              "(the same values that enter the score) plus the "
                              "candidate's own member predictions through the "
                              "declared take-data entry point"),
                    "changes_any_score": False,
                    "changes_any_gate": False,
                    "changes_any_weight": False,
                    "changes_any_budget": False,
                    "has_numeric_knobs": False,
                },
                "selection": None,
                "candidates": [],
                "candidates_scored": 0,
                "bound": {
                    "per_cycle_upper_bound": ("candidates_scored x "
                                              f"{CANDIDATE_TELEMETRY_FIELD_COUNT}"),
                    "independent_of": ["run length", "pool size"],
                },
            }
        if self._verified_binding:
            # 声明的绑定路径：每周期**从头开始**（早退路径没有读到任何绑定事实，
            # 轨迹里就必须如实是"没有"，绝不把上一周期的键/事实留给这一周期）。
            self._last_binding_problem = None
            self._last_binding_identity = None
            self._last_binding_fact = None
            self._last_binding_records = []
            # §AK：对象级路径的每周期状态同样从头开始（同一条理由）。
            self._last_object_binding_key = None
            self._last_object_binding_fact = None
            self._last_object_binding_schema = None
        # §R 阶段 1 只读 span 的起点：只在宿主给了计时器时才读这一把钟。
        _span_started = time.perf_counter() if self._phase_observer else 0.0
        candidates = self._candidates()
        if not candidates:
            self._trace_selection(logical_tick, "unknown", None, "no_candidates",
                                  (), None, None)
            return None
        _span(self._phase_observer, "selector.candidates", _span_started)
        _reads_started = time.perf_counter() if self._phase_observer else 0.0
        state = core.read_state()
        if state is None:
            if self._trace_selections:
                self._trace_selection(
                    logical_tick, "unknown", self._declared_core_domain(),
                    "no_observation_state",
                    [self._trace_candidate_stub(item) for item in candidates],
                    None, None)
            return None  # nothing observed yet; a pure observation comes first
        hypotheses = core.read_hypotheses()
        _span(self._phase_observer, "selector.core_reads", _reads_started)
        _pool_started = time.perf_counter() if self._phase_observer else 0.0
        pool = self._pool()
        _span(self._phase_observer, "selector.pool", _pool_started)
        target = str(pool[-1]["target_id"]) if pool else "unknown"
        # The situation this selection is made in: the most recent settled
        # observation's *declared* situation key under the declared mechanism
        # (v1: its declared situation identity, the same fact the pair memory
        # above is already keyed by; v2: that identity plus the body-declared
        # "a complete statement is current" bit, verbatim).  Read only when the
        # mechanism was declared; None means "no declared situation", which is
        # scored as no recorded consequence at all, never as a neutral verdict.
        situation, situation_source = self._selection_situation(pool)
        self._last_situation = situation
        self._last_situation_source = situation_source
        # 声明的目标段：身体**为这次观察**声明的那一段（只读；未声明该通道时
        # 一行都不读）。目标缺失是一个合法状态（`declared=False` + 稳定原因码），
        # 它对每一条候选都记严格 0.0——"没有目标" ≠ "目标为空"。
        #
        # §F/F2：这一次读**必须排在上面那条题身份读取之前**。题身份与目标段来自
        # 身体的同一份事实（"判定的那道题"= 这一次读到的目标段所属的题 /
        # 这一次读到的帧上的题），而目标段实例就是那一次读的捕获；先读题身份就等于
        # 用上一次的捕获——两个键错开一整轮（"约 1/6 绑到别的题上"的同一类错配）。
        goal_segment = self._declared_goal_segment()
        self._last_goal_segment = goal_segment
        # 题身份（声明的绑定路径只在声明时读一次；未声明时一行都不读）。它读的是
        # **身体自己的唯一实现**（`declared_judged_problem_identity`）：同一份事实、
        # 同一个摘要函数 ⇒ "选择用的键 == 记录落进的键"由构造保证。
        binding_identity = self._binding_problem_identity()
        self._last_binding_problem = (
            None if binding_identity is None
            else binding_identity.get("digest"))
        self._last_binding_identity = binding_identity
        self._last_binding_fact = None
        # §AK：对象级绑定**每一周期读一次**（不是每候选一次）：键 = 上面那条**身体
        # 自己声明**的题身份摘要经**池自己记录的**（摘要↔令牌）对应换算出的对象身份，
        # 值 = 那条对象上她**被验证过的产出**。未声明对象级路径时下面一行都不执行。
        # 失败闭合由 `object_token_for_problem_digest` 逐条给原因码（摘要不在池里 /
        # 池里那条没有令牌 / 一个摘要多个令牌 / 一个令牌多个摘要 ⇒ **不绑定**）。
        object_declaration = self._object_binding_declaration()
        if object_declaration is not None:
            pool_for_key = self._pool()
            self._last_object_binding_key = object_token_for_problem_digest(
                pool_for_key, self._last_binding_problem)
            self._last_object_binding_fact = verified_object_production(
                pool_for_key,
                object_token=self._last_object_binding_key.get("object_token"),
                declaration=object_declaration)
            self._last_object_binding_schema = self._action_parameter_schema()
        domain = self._declared_core_domain()
        if domain is None:
            self._note_boundary(
                "core-domain-undeclared", "",
                "the host declares no core_action_domain, so type-level signals "
                "(hypotheses disagreement, evidence gaps, governed memory) are "
                "unavailable and are not derived from a hash bucket")
        # Project each candidate's action *type* to the core ordinal (layer T).
        ordinals: dict[str, int | None] = {}
        allowed: set[int] = set()
        for action_type, parameters in candidates:
            ordinal = None if domain is None else domain.ordinal(action_type)
            ordinals[canonical_action_digest(action_type, parameters)] = ordinal
            if ordinal is None:
                if domain is not None:
                    self._note_boundary(
                        "action-type-outside-core-domain", action_type,
                        "the declared core action domain does not contain this "
                        "action type; no ordinal is fabricated")
            else:
                allowed.add(ordinal)
        # The governed-memory integer domain IS the core/ledger ordinal domain.
        # Never pass a parameter identity or hash bucket here.
        memory_decision = None
        _memory_started = time.perf_counter() if self._phase_observer else 0.0
        if allowed:
            try:
                memory_decision = self._coordinator.governed_memory_decision(
                    allowed_actions=tuple(sorted(allowed)),
                    values=(float(state.values.get("luma_mean", 0.0)),),
                    target_values=(float(state.values.get("luma_mean", 0.0)),),
                    logical_tick=logical_tick,
                )
            except Exception:
                memory_decision = None
        _span(self._phase_observer, "selector.memory", _memory_started)
        self._note_unversioned_pool(pool)
        traced_candidates: list[dict[str, Any]] = []
        # 打平裁决只在**声明了 v2** 时启用（v1 / 未声明时 order 恒为 None，比较
        # 逻辑与今天逐位相同）。候选的四元键与分数一样是选择循环已经算出的量。
        declared_tie_break = (self._consequence_conditioning
                              and self._situation_mechanism
                              == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2)
        best: tuple[float, "tuple[float, float, float, int] | None", str,
                    str, dict[str, Any]] | None = None
        top_score: float | None = None
        top_ids: list[str] = []
        # 声明的探索机制用的候选表：只在声明时收集（未声明时这个列表根本不存在，
        # 选择循环一行都不多）。
        exploration_pool: list[dict[str, Any]] = []
        scored: list[tuple[str, "tuple[float, float, float, int] | None",
                           str]] = []
        # 声明的"一次暴露即绑定"路径用的候选事实表（只在声明时收集；未声明时这个
        # 列表根本不存在，选择循环一行都不多）。挂在实例上是因为轨迹记录在
        # `_trace_selection` 里构造（同一轮，只读）。
        self._last_binding_records = []
        _scored_started = time.perf_counter() if self._phase_observer else 0.0
        for action_type, parameters in candidates:
            action_id = canonical_action_digest(action_type, parameters)
            ordinal = ordinals[action_id]
            if ordinal is None:
                disagreement = 0.0
                disagreement_detail: dict[str, Any] = {
                    "schema": DISAGREEMENT_SCALE_SCHEMA,
                    "band": [float(DISAGREEMENT_SCALE_BAND[0]),
                             float(DISAGREEMENT_SCALE_BAND[1])],
                    "members": {}, "participating": (),
                    "excluded": {},
                    "reason": "action-type-not-in-ordinal-domain",
                    "value": 0.0,
                }
            else:
                disagreement, disagreement_detail = self._disagreement_detail(
                    hypotheses, state.values, ordinal, core,
                    action_type=action_type, parameters=dict(parameters))
            # The evidence gap is a parameter-level Drive signal: it groups real
            # completed transitions by the exact action identity, so it stays
            # available even for an action type the core ordinal domain cannot
            # express.
            gap = self._evidence_gap(pool, action_id)
            # The error term is the subject's curiosity reward.  It is gated by
            # the recorded consequence fact of this exact identity: an action
            # whose real recorded transitions never produced a VERIFIED
            # consequence must not keep attracting her through her own
            # prediction error ("predicted change, nothing actually changed").
            # No evidence at all keeps the full reward (the identity is still
            # unexplored), and one recorded VERIFIED consequence restores it;
            # the factor is the verified/recorded ratio of that exact
            # identity's own evidence, never a new state or a blacklist.
            error_signal_raw = self._error_signal(action_id)
            consequence = self._consequence_basis(pool, action_id)
            error_signal = error_signal_raw * float(consequence["factor"])
            fatigue_raw = self._fatigue(action_id, target, logical_tick)
            # The recorded fact is also a *persistent bounded* negative
            # preference: an identity whose recorded transitions never produced
            # a VERIFIED consequence was really tried and confirmed to change
            # nothing, so it must stay behind every never-tried candidate
            # instead of being merely deprived of a reward that may already have
            # decayed to zero.  Applies only to facts the pool really holds
            # (0 entries = still unexplored, any VERIFIED entry = the preference
            # is gone).  The preference is a cap derived from the identity's own
            # reachable positive mass, so it can never drive the whole pool to
            # non-positive scores (see `_consequence_fatigue_floor`).
            positive_mass = (
                self._w_error * error_signal
                + self._w_dis * disagreement
                + self._w_gap * gap
            )
            # Situation-conditioned consequence (declared mechanism only): the
            # recorded verdict distribution of (this situation, this exact
            # identity) becomes one added, bounded preference term.  `None`
            # means the mechanism was not declared -- then nothing below
            # changes, not even an added 0.0.
            conditioned = self._situation_consequence(
                pool, action_id, situation, positive_mass)
            if conditioned is not None:
                positive_mass += float(conditioned["term"])
            # **已验证的一次暴露即绑定**（声明的路径；未声明时 `None`，下面一行
            # 都不执行——连一个加上去的 0.0 都没有）。它读的是 ``(题身份, 动作身份)``
            # 上的**闭式**事实（一次 VERIFIED 即绑定、一条 FAILED 即撤回），因此
            # "这一道题上我发这个符号被判过什么"在**第一次**暴露之后就能影响选择，
            # 不必等统计门攒够 n 次。它不替代既有统计生长、不改任何门。
            binding = self._verified_binding_term(
                pool, action_id, positive_mass,
                action_type=action_type, parameters=parameters)
            if binding is not None:
                positive_mass += float(binding["term"])
                self._last_binding_records.append(dict(binding["record"]))
            # 声明的**目标匹配**通道（只在声明时计算）：这条候选的预测与身体声明
            # 的目标段之间的距离越小，它拿到的那一项越大。它是一条**新增的、有界
            # 的**正项（见 `learning/goal_matching.py`）。它**不进** `positive_mass`
            # ——也就是说它不参与上面那条"记录事实"上限（`_consequence_fatigue_floor`
            # 的输入、公式与取值一行未动）：那条上限约束的是候选自己的**探索质量**，
            # 而这一项是环境声明的一条**偏好**。合成夹具上的端到端核对显示，把这一项
            # 放进探索质量里时，"试过且从未 VERIFIED"的身份被上限压到 0.0556，目标段
            # 说了什么几乎改变不了选择（跟着声明走的比例 17%，接近乱猜 9%）。`None` =
            # 通道未声明：下面一行都不加。
            goal_match = self._goal_match(
                core, hypotheses, state.values, action_type, parameters,
                action_id, ordinal, goal_segment)
            fatigue, consequence_floor = self._consequence_fatigue_floor(
                consequence, fatigue_raw, positive_mass)
            # Normalized mixed score in [0, 1]: the saturated fatigue
            # penalty (also [0, 1]) can therefore always outgrow it, so no
            # action-target pair can loop forever (locked calibration).
            score = (
                self._w_error * error_signal
                + self._w_dis * disagreement
                + self._w_gap * gap
                - fatigue
            )
            if conditioned is not None:
                score += float(conditioned["term"])
            if binding is not None:
                score += float(binding["term"])
            if goal_match is not None:
                score += float(goal_match["term"])
            internal_value = self._internal_value_term(positive_mass)
            if internal_value is not None:
                score += float(internal_value["term"])
            # The memory decision is an *ordinal* verdict about the action type;
            # apply its bonus only to candidates whose type projects to it.
            memory_bonus = 0.0
            # 边界必须显式（2026-09-13）：`memory_bonus=0` 有多种来源，其中"没有
            # 治理准入"是一种**正常的边界**，不是被伪造出来的奖励。把它如实标注，
            # 绝不强开 external memory、也绝不给假奖励。
            if memory_decision is None:
                memory_bonus_reason = "no-governed-memory-decision"
            elif ordinal is None:
                memory_bonus_reason = "action-type-not-in-ordinal-domain"
            elif memory_decision.chosen_action == ordinal:
                memory_bonus = 1.0
                score += memory_bonus
                memory_bonus_reason = "granted"
            else:
                memory_bonus_reason = "not-chosen"
            _tie_key_started = time.perf_counter() if self._phase_observer else 0.0
            tie_key = self._tie_key(action_type, parameters)
            _span(self._phase_observer, "selector.tie_key", _tie_key_started)
            # 声明的打平四元键（只在 v2 且这条候选真的读过情境记录时才存在；
            # 它不参与任何打分，只在分数**精确相等**时裁决，见 `_candidate_precedes`）。
            tie_order = None
            if declared_tie_break and conditioned is not None:
                tie_order = declared_tie_order(conditioned["record"])
            if self._trace_selections:
                traced_candidates.append({
                    "action_type": action_type,
                    "parameters": dict(parameters),
                    "action_id": action_id,
                    "ordinal": ordinal,
                    "error_signal": float(error_signal),
                    "error_signal_raw": float(error_signal_raw),
                    "consequence_basis": dict(consequence),
                    "disagreement": float(disagreement),
                    "disagreement_detail": disagreement_detail,
                    "gap": float(gap),
                    "fatigue": float(fatigue),
                    "fatigue_raw": float(fatigue_raw),
                    "consequence_floor": float(consequence_floor),
                    "consequence_penalty": float(fatigue - fatigue_raw),
                    "memory_bonus": float(memory_bonus),
                    "memory_bonus_reason": memory_bonus_reason,
                    "score": float(score),
                    "tie_key": tie_key,
                    **({} if conditioned is None
                       else {"situation_consequence": dict(conditioned["record"])}),
                    # 绑定项**进入分数**的那一项（只在声明这条路径时存在；未声明时
                    # 这个键根本不出现，轨迹逐位不变）。写在这里与 `situation_`
                    # `consequence` / `goal_match` 同一条形状：分数可从轨迹逐项复算。
                    **({} if binding is None
                       else {"binding_term": float(binding["term"])}),
                    **({} if goal_match is None
                       else {"goal_match": dict(goal_match)}),
                })
            if self._candidate_telemetry_declared()                     and self._last_candidate_telemetry is not None:
                # §AO：这一条候选在选择那一刻已经算出的量（**逐字照抄**，不重算、
                # 不改分），加上**这一条候选自己**的 DN 预测在声明两维上的取值。
                self._last_candidate_telemetry["candidates"].append(
                    self._candidate_telemetry_record(
                        core, hypotheses, state.values, action_type,
                        dict(parameters), action_id, ordinal, error_signal,
                        error_signal_raw, disagreement, disagreement_detail,
                        consequence, score))
                self._last_candidate_telemetry["candidates_scored"] = int(
                    self._last_candidate_telemetry["candidates_scored"]) + 1
            if score <= 0.0:
                continue
            if self._exploration_enabled:
                # 这条候选**可以行动**（分 > 0，与既有"没有正分就不动"同一道门），
                # 于是它可以进入声明层。层只由记录事实决定：证据池里这条精确身份
                # 的条数与其中 VERIFIED 的条数（同一次调用已经算出的量）。
                exploration_pool.append({
                    "action_type": action_type,
                    "parameters": dict(parameters),
                    "action_id": action_id,
                    "score": float(score),
                    "tier": recorded_tier(int(consequence["evidence_entries"]),
                                          int(consequence["verified_entries"])),
                })
            scored.append((action_id, tie_order, tie_key))
            candidate = (float(score), tie_order, tie_key, action_type,
                         dict(parameters))
            if top_score is None or score > top_score:
                top_score, top_ids = float(score), [action_id]
            elif score == top_score:
                top_ids.append(action_id)
            if best is None or _candidate_precedes(candidate, best):
                best = candidate
        _span(self._phase_observer, "selector.scored_loop", _scored_started)
        if best is None:
            tie_break = (build_tie_break_record(tied=False, decided_by=None)
                         if declared_tie_break else None)
            self._trace_selection(logical_tick, target, domain, "no_positive_score",
                                  traced_candidates, None, memory_decision, state,
                                  tie_break=tie_break)
            return None
        _score, _order, _tie, action_type, parameters = best
        # 声明的**探索分层与轮转**（缺省关闭：下面一整段都不存在，返回值与轨迹
        # 逐位不变）。它只可能把一个**已经算出、分 > 0** 的候选换成本次探索回合
        # 轮转到的候选；打分算术、疲劳、门与判定语义一行未改。
        exploration: dict[str, Any] | None = None
        if self._exploration_enabled:
            decision = self._exploration_decision(exploration_pool)
            ordinary_id = canonical_action_digest(action_type, parameters)
            entry = decision["chosen"]
            replaced = bool(entry is not None
                            and entry["action_id"] != ordinary_id)
            chosen_id = ordinary_id if entry is None else entry["action_id"]
            exploration = exploration_rotation_record(
                declaration=self._exploration.to_dict(),
                selection_ordinal=decision["selection_ordinal"],
                is_turn=decision["is_turn"],
                layer=decision["layer"],
                members=decision["members"],
                index=decision["index"],
                chosen_action_id=chosen_id,
                top_action_id=ordinary_id,
                top_score=top_score,
                top_score_tied=len(top_ids) > 1,
                top_score_tied_action_ids=tuple(top_ids),
                replaced_top_score=replaced,
                reason=decision["reason"],
                tiers=decision["tiers"])
            if entry is not None:
                action_type = entry["action_type"]
                parameters = dict(entry["parameters"])
        tie_break = None
        if declared_tie_break and not (exploration is not None
                                       and exploration["replaced_top_score"]):
            tied = len(top_ids) > 1
            decided_by = None
            if tied:
                decided_by = self._decided_by_rule(
                    canonical_action_digest(action_type, parameters), _order,
                    top_ids, scored)
            tie_break = build_tie_break_record(
                tied=tied, decided_by=decided_by,
                tied_action_ids=(top_ids if tied else ()),
                tied_score=top_score)
        # 探索回合替换了普通打分的赢家时，打平裁决**这一帧不参与**：不写
        # ``tie_break``（写了就等于声称"是哪条规则定的胜负"，而这一帧不是它定的）。
        # 最高分那一档的平局事实由探索记录自己的 ``top_score_tied`` 逐字写下。
        self._record_selection(action_type, parameters, target, logical_tick)
        chosen = {"action_type": action_type, "parameters": parameters}
        self._trace_selection(logical_tick, target, domain, "selected",
                              traced_candidates, chosen, memory_decision, state,
                              tie_break=tie_break, exploration=exploration)
        return {"action_type": action_type, "parameters": parameters}

    def _exploration_decision(
        self, pool_entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """这一次选择要不要走探索回合、走哪一层、层内轮转到谁（可复算）。

        选择序数 = 本驱动器已记录的选择次数 + 1（``visits`` 之和，随驱动状态一起
        持久化，因此重启后仍然可复算）。回合判定 ``(s - 1) % interval == 0``；层内
        下标 = ``t % len(members)``，其中 ``t`` 是回合序号。层按声明次序取第一个
        非空层（未试过 → 试过零 VERIFIED → 有正信息）；成员保持**身体声明的候选
        次序**。任何一层都没有可行动的候选时如实返回"没有候选"，由调用方回落到
        普通打分——绝不为凑一个探索动作而放宽"分 > 0"那道门。
        """
        declaration = self._exploration
        assert declaration is not None  # 只有声明时才会被调用
        interval = int(declaration.interval)
        ordinal = 1 + sum(int(item["visits"]) for item in self._actions.values())
        tiers = tuple((item["action_id"], item["tier"]) for item in pool_entries)
        decision: dict[str, Any] = {
            "selection_ordinal": ordinal,
            "is_turn": is_exploration_turn(ordinal, interval),
            "layer": None, "members": (), "index": None, "chosen": None,
            "reason": None, "tiers": tiers,
        }
        if not decision["is_turn"]:
            decision["reason"] = "not-an-exploration-turn"
            return decision
        for tier in EXPLORATION_TIER_ORDER:
            members = [item for item in pool_entries if item["tier"] == tier]
            if not members:
                continue
            index = exploration_rotation_index(ordinal, interval, len(members))
            decision["layer"] = tier
            decision["members"] = tuple(item["action_id"] for item in members)
            decision["index"] = index
            decision["chosen"] = members[index]
            return decision
        decision["reason"] = "no-actable-candidate-in-any-declared-layer"
        return decision

    def _decided_by_rule(
        self, winner_key: str,
        winner_order: "tuple[float, float, float, int] | None",
        top_ids: list[str],
        scored: list[tuple[str, "tuple[float, float, float, int] | None", str]],
    ) -> str:
        """定胜负的那一条声明规则（**可复算**：与赢家比较的是同一分数档里的次优者）。

        规则依次比较（越大越优先）：弃答项 → 发空项 → 判定偏好 → 情境记录条数；四条
        全相等才回落到内容哈希。返回**第一条**让赢家严格领先的规则名，因此"为什么
        是它"可以从轨迹上的四个量逐条复算。
        """
        if winner_order is None:
            return TIE_BREAK_FALLBACK
        others = [order for (action_id, order, _key) in scored
                  if action_id in top_ids and action_id != winner_key
                  and order is not None]
        if not others:  # pragma: no cover - 打平时至少有一个同分候选
            return TIE_BREAK_FALLBACK
        runner_up = max(others)
        for index, rule in enumerate(TIE_BREAK_RULES):
            if winner_order[index] != runner_up[index]:
                return rule
        return TIE_BREAK_FALLBACK

    # -- selection observability (read-only; opt-in) ---------------------------

    def _trace_candidate_stub(self, item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        """A candidate recorded without any signal (no observation state yet).

        No signal was computed, so every signal is zero; the consequence basis
        is still read from the real pool because it is a recorded fact about
        the candidate's identity, not a signal derived from observation.  The
        recorded-fact preference is a cap *relative to this candidate's own
        reachable positive mass*, and no mass was scored in this cycle, so the
        floor this stub can honestly report is 0.0: this cycle scored nothing,
        so the preference was neither applied nor needed.
        """
        action_type, parameters = item
        action_id = canonical_action_digest(action_type, parameters)
        consequence = self._consequence_basis(self._pool(), action_id)
        _fatigue, floor = self._consequence_fatigue_floor(consequence, 0.0)
        return {
            "action_type": action_type,
            "parameters": dict(parameters),
            "action_id": action_id,
            "ordinal": None,
            "error_signal": 0.0,
            "error_signal_raw": 0.0,
            "consequence_basis": consequence,
            "disagreement": 0.0,
            "disagreement_detail": None,
            "gap": 0.0,
            "fatigue": 0.0,
            "fatigue_raw": 0.0,
            "consequence_floor": float(floor),
            "consequence_penalty": 0.0,
            "memory_bonus": 0.0,
            "memory_bonus_reason": "no-observation-state",
            "score": 0.0,
            "tie_key": self._tie_key(action_type, parameters),
        }

    def _trace_selection(self, logical_tick: int, target_id: str,
                         domain: CoreActionDomain | None, reason: str,
                         candidates: list[dict[str, Any]],
                         chosen: dict[str, Any] | None,
                         memory_decision: Any,
                         observation: Any = None,
                         tie_break: dict[str, Any] | None = None,
                         exploration: dict[str, Any] | None = None) -> None:
        """Store the last selection's already-computed signals (opt-in only).

        ``tie_break`` 是**已声明**的打平记录（只在声明了 v2 时非 ``None``）：它写明
        这一轮的**最高分是否被两个或更多候选精确共享**，以及是哪一条声明规则定的
        胜负。未声明的路径传 ``None``，轨迹的键集合与改动前逐位相同。

        ``exploration`` 是**已声明**的探索分层与轮转记录（只在声明了那条机制时非
        ``None``）：它写明这一帧是不是探索回合、取到哪一层、层内轮转下标与赢家身份。
        未声明时这个键根本不出现，轨迹逐位不变。
        """
        if not self._trace_selections:
            return
        trace = {
            "schema": "drive-selection-trace-v1",
            "logical_tick": int(logical_tick),
            "target_id": str(target_id),
            "domain_names": None if domain is None else list(domain.names),
            "reason": reason,
            "observation_id": None if observation is None else observation.state_id,
            "observation_values": (None if observation is None
                                   else dict(observation.values)),
            "candidates": [dict(item) for item in candidates],
            "chosen": None if chosen is None else dict(chosen),
            "memory_decision": _memory_decision_record(memory_decision),
        }
        if self._exploration_enabled:
            # 声明了这条机制时，每一帧都如实写"这一帧是不是探索回合、为什么"；
            # 没有走到打分循环的那几条路径（没有候选 / 还没观察 / 没有正分）同样
            # 写下真实的选择序数与回合判定，绝不用别的东西顶替一次没有读到的选择。
            record_exploration = exploration
            if record_exploration is None:
                decision = self._exploration_decision([])
                # 这一帧**根本没有走到打分循环**（没有候选 / 还没观察 / 没有正分），
                # 因此不存在最高分，更不存在"最高分被并列"：两个平局事实如实写
                # ``False`` / 空元组，绝不用别的东西顶替一次没有读到的打分。
                # （修：这一处调用点漏了 `exploration_rotation_record` 新增的两个
                # 必填关键字参数，真机上每一帧都抛 TypeError、整轮零转移。）
                record_exploration = exploration_rotation_record(
                    declaration=self._exploration.to_dict(),
                    selection_ordinal=decision["selection_ordinal"],
                    is_turn=decision["is_turn"], layer=decision["layer"],
                    members=decision["members"], index=decision["index"],
                    chosen_action_id=None, top_action_id=None, top_score=None,
                    top_score_tied=False, top_score_tied_action_ids=(),
                    replaced_top_score=False, reason=decision["reason"],
                    tiers=decision["tiers"])
            trace["exploration"] = dict(record_exploration)
        if self._consequence_conditioning:
            # The declaration of the mechanism *this* selection ran under, so
            # the trace alone answers "conditioned on what, with which weight".
            # Only present when the mechanism was declared: the not-declared
            # trace keeps its exact former record shape, and v1 keeps its exact
            # former declaration shape (the abstention weights are declared only
            # by the mechanism that really has them).
            declaration = {
                "schema": mechanism_schema(self._situation_mechanism),
                "mechanism": self._situation_mechanism,
                "situation_axis": SITUATION_CONDITIONING_AXIS,
                "situation": self._last_situation,
                "situation_declared": self._last_situation is not None,
                "preference_weight": float(SITUATION_PREFERENCE_WEIGHT),
                "penalty_max_fraction": float(SITUATION_PENALTY_MAX_FRACTION),
            }
            if self._situation_mechanism \
                    == SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
                declaration["abstention_preference_weight"] = float(
                    ABSTENTION_PREFERENCE_WEIGHT)
                declaration["abstention_penalty_max_fraction"] = float(
                    ABSTENTION_PENALTY_MAX_FRACTION)
                declaration["into_void_preference_weight"] = float(
                    INTO_VOID_PREFERENCE_WEIGHT)
                declaration["into_void_penalty_max_fraction"] = float(
                    INTO_VOID_PENALTY_MAX_FRACTION)
                # 这一次选择的情境键**来自哪一来源**（"派发时刻的身体声明" /
                # "上一条已结算条目" / "身体声明不可得，已回落"）——与键本身一起，
                # 使"为什么落进这个格子"可逐字复算。
                declaration["situation_source"] = self._last_situation_source
                declaration["situation_fact_source"] = (
                    situation_fact_source_declaration(
                        self._situation_fact_source,
                        aggregation=self._situation_aggregation))
                # 声明的聚合方式（键怎么拼）——只读事实；写进轨迹后"为什么是这个
                # 情境键"可以逐字复算。
                declaration["situation_aggregation"] = (
                    situation_aggregation_declaration(
                        self._situation_aggregation))
                # 这一轮的打平裁决（tied=false 时也写，写明"没有打平"）。
                declaration["tie_break"] = (
                    build_tie_break_record(tied=False, decided_by=None)
                    if tie_break is None else dict(tie_break))
            trace["consequence_conditioning"] = declaration
        if self._verified_binding:
            # **已验证的一次暴露即绑定**这条路径的声明 + 这一次选择每一条候选读到
            # 的事实 + **逐周期事实**（§F/F1：非零项、被绑的题、"绑定项最高的候选"
            # 是否被提出/被选中、没被选中时被哪一项盖过）。只在声明时出现；未声明时
            # 轨迹的键集合与改动前逐位相同。
            object_level = self._object_binding_declaration()
            trace["verified_binding"] = {
                "schema": (VERIFIED_BINDING_SCHEMA if object_level is None
                           else OBJECT_PRODUCTION_BINDING_SCHEMA),
                "mechanism": (VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION
                              if object_level is None
                              else OBJECT_PRODUCTION_BINDING_VERSION),
                "problem": self._last_binding_problem,
                "problem_declared": self._last_binding_problem is not None,
                # 读侧身份记录（规则 / 理由码 / pinned / 题面 / 摘要）——写侧用的是
                # 同一份事实的同一个摘要，因此"两个键是不是同一个"可逐字复算。
                "problem_identity": (None if self._last_binding_identity is None
                                     else _json_deep_copy(
                                         self._last_binding_identity)),
                "binding_rule": ("verified >= 1 and failed == 0" if object_level is None
                                 else object_level.to_dict()["establish_rule"]),
                "withdrawal_rule": (
                    "failed >= 1 on the same (problem identity, action identity)"
                    if object_level is None
                    else object_level.to_dict()["withdrawal_rule"]),
                "preference_weight": float(BINDING_PREFERENCE_WEIGHT),
                "penalty_max_fraction": float(BINDING_PENALTY_MAX_FRACTION),
                "changed_by_this_path": (
                    "one added bounded preference term; no gate, weight, verdict "
                    "or credit of any existing path is touched"),
                "candidates": [dict(item) for item in self._last_binding_records],
                "cycle_facts": self._binding_cycle_facts(candidates, chosen),
            }
            if object_level is not None:
                # §AK：对象级路径的**声明** + 这一次选择的**键解析**（摘要→对象身份的
                # 对应、冲突/撞车计数、拒绝原因码）+ 那条闭式事实（键、产出、门、新鲜度、
                # 状态、偏好、影响力上界、回滚计划）。未声明对象级路径时这个键不出现
                # ⇒ 轨迹的键集合与改动前逐位相同。
                trace["verified_binding"]["object_production_binding"] = {
                    "declaration": object_level.to_dict(),
                    "key_resolution": (None if self._last_object_binding_key is None
                                       else _json_deep_copy(
                                           self._last_object_binding_key)),
                    "fact": (None if self._last_object_binding_fact is None
                             else _json_deep_copy(
                                 self._last_object_binding_fact.to_dict())),
                    "rollback": (None if self._last_object_binding_fact is None
                                 else rollback_plan(
                                     self._last_object_binding_fact)),
                    "influence_bound": {
                        "positive": float(BINDING_PREFERENCE_WEIGHT),
                        "negative_max_fraction": float(BINDING_PENALTY_MAX_FRACTION),
                        "note": ("the bound is the module's own declared weight and "
                                 "fraction; no new term, no changed weight"),
                    },
                }
        if self._candidate_telemetry_declared():
            # §AO：**逐候选遥测**（只在声明时出现；未声明时轨迹的键集合与改动前逐位
            # 相同）。它写的是这一次选择**已经算出**的量：每一条候选的误差/分歧/分数/
            # 后果门事实/分歧可比带记录 + 该候选自己的 DN 预测在声明两维上的取值。
            # 记录大小**有界**：候选数 × 固定字段数（与运行时长、池大小无关）。
            telemetry = self._last_candidate_telemetry
            trace["candidate_telemetry"] = (
                None if telemetry is None else _json_deep_copy(telemetry))
            if isinstance(trace["candidate_telemetry"], dict):
                trace["candidate_telemetry"]["selection"] = {
                    "reason": reason,
                    "chosen": (None if chosen is None else dict(chosen)),
                }
        if self._goal_matching:
            # 声明的**目标匹配**通道的声明（只在声明时出现；未声明时轨迹的键集合
            # 与改动前逐位相同）。它写明：机制、定位器与它的参数、比较维度、声明
            # 距离尺度与权重，以及**这一次选择的身体声明**（目标段实例或缺失原因）
            # ——于是"这一次的目标是什么、凭什么"可以从轨迹逐字复算。
            goal_segment = self._last_goal_segment
            trace["goal_matching"] = {
                "schema": GOAL_DIRECTED_MATCHING_SCHEMA,
                "mechanism": self._goal_mechanism,
                "segment_locator": self._goal_locator,
                "segment_offset": int(self._goal_segment_offset),
                "segment_length": int(self._goal_segment_length),
                "predicted_dimensions": (
                    [] if goal_segment is None
                    else list(goal_segment.get("predicted_dimensions"))),
                "distance_scale": float(self._goal_distance_scale),
                "preference_weight": float(self._goal_weight),
                "penalty_max_fraction": 0.0,
                "goal_declared": bool(goal_segment is not None
                                      and goal_segment.get("declared")),
                "goal_segment": (None if goal_segment is None
                                 else dict(goal_segment)),
                "absent_reason": self._last_goal_absent_reason,
            }
        self._last_selection_trace = trace

    def exploration_declaration_record(self) -> dict[str, Any] | None:
        """这次运行声明的探索分层与轮转（没有声明时为 ``None``）。

        只读：返回声明本身（机制 / 周期 / 层的判定规则 / 轮转规则），不读任何状态、
        不改任何东西。没有声明时返回 ``None``，调用方连这个键都不写。
        """
        if self._exploration is None:
            return None
        return self._exploration.to_dict()

    def last_selection_trace(self) -> dict[str, Any] | None:
        """Read-only deep copy of the last selection's signals (or None).

        Only populated when the drive was constructed with
        ``trace_selections=True``.  Every value is one the selection loop already
        computed; this never re-runs a forward, scores a candidate, or changes
        the choice.  ``observation_values`` is the exact observation the signals
        were computed on, so an independent consumer can recompute the
        disagreement from ``member_predictions`` without guessing the state.
        ``error_signal`` is the value that entered the score (after the
        real-consequence gate) and ``error_signal_raw`` its pre-gate value, so
        ``score`` stays recomputable from the traced signals alone and the gate's
        input (``consequence_basis``) and result are both visible.  The
        recorded-fact preference is visible the same way: ``fatigue`` is the
        value that entered the score, ``fatigue_raw`` the time-decayed pair
        fatigue before it, ``consequence_floor`` the floor on the fatigue term
        the recorded fact implies (``positive_mass - cap``, 0.0 when nothing was
        recorded, when a consequence was verified, or when this cycle scored no
        positive mass), and ``consequence_penalty`` the amount it actually
        added.  ``consequence_penalty > 0`` therefore means the recorded fact
        really cost this identity score; the score is capped at
        ``UNVERIFIED_CONSEQUENCE_SCORE_CAP_FRACTION * w_gap / 3`` in that case,
        strictly below every never-tried candidate's structural floor.
        ``disagreement_detail`` carries the full per-member comparability report
        (participating members, excluded members with their measured ratio and
        reason, the declared band, and the final value), so the disagreement of
        this exact selection can be recomputed from the trace alone.

        When the situation-conditioned consequence mechanism was declared, the
        trace also carries its own declaration (``consequence_conditioning``:
        schema / mechanism / situation axis / the situation this selection was
        made in / the declared weight) and, per candidate, the recorded verdict
        distribution of ``(situation, exact action identity)`` with the bounded
        term that entered the score (``situation_consequence``).  The score
        stays recomputable: it equals the former sum **plus** exactly that term.
        Under v2 the declaration additionally carries ``tie_break``: whether the
        top score was shared exactly by two or more candidates (``tied``), and
        which declared rule decided the winner (``decided_by``, one of
        ``abstention_term`` / ``into_void_term`` / ``preference`` /
        ``situation_records`` / the ``content_hash`` fallback).  Together with
        the four per-candidate quantities the tie-break is recomputable from the
        trace alone; with no recorded facts all four are equal and the winner is
        the content hash exactly as before.
        """
        trace = self._last_selection_trace
        if trace is None:
            return None
        record = {
            "schema": trace["schema"],
            "logical_tick": trace["logical_tick"],
            "target_id": trace["target_id"],
            "domain_names": (None if trace["domain_names"] is None
                             else list(trace["domain_names"])),
            "reason": trace["reason"],
            "observation_id": trace["observation_id"],
            "observation_values": (None if trace["observation_values"] is None
                                   else dict(trace["observation_values"])),
            "candidates": [
                {**item,
                 "consequence_basis": dict(item["consequence_basis"]),
                 "disagreement_detail": _json_deep_copy(
                     item.get("disagreement_detail"))}
                for item in trace["candidates"]
            ],
            "chosen": (None if trace["chosen"] is None else dict(trace["chosen"])),
            "memory_decision": (None if trace["memory_decision"] is None
                                else dict(trace["memory_decision"])),
        }
        if "consequence_conditioning" in trace:
            # Present only when the mechanism was declared; the not-declared
            # trace keeps its exact former key set.
            declared = dict(trace["consequence_conditioning"])
            if isinstance(declared.get("tie_break"), Mapping):
                declared["tie_break"] = dict(declared["tie_break"])
            record["consequence_conditioning"] = declared
        if "goal_matching" in trace:
            # 同上：只在声明了目标匹配通道时出现；未声明时轨迹的键集合逐位不变。
            record["goal_matching"] = _json_deep_copy(trace["goal_matching"])
        if "verified_binding" in trace:
            # 同上：只在声明了"一次暴露即绑定"这条路径时出现；未声明时轨迹的键集合
            # 逐位不变。它带上这一次选择读到的题身份与**每一条候选**的绑定事实
            # （计数、证据引用、回滚计划），因此"凭什么选它"可逐字复算。
            record["verified_binding"] = _json_deep_copy(trace["verified_binding"])
        if "exploration" in trace:
            # 同上：只在声明了探索分层与轮转时出现；未声明时轨迹的键集合逐位不变。
            record["exploration"] = _json_deep_copy(trace["exploration"])
        if "candidate_telemetry" in trace:
            # §AO：同上——只在声明了逐候选遥测时出现；未声明时轨迹的键集合逐位不变。
            # 它把这一次选择**每一条候选**已经算出的量（误差/分歧/分数/后果门事实/
            # 分歧可比带记录）与该候选自己的 DN 预测在声明两维上的取值逐条带出去，
            # 使运行时可把它们写进**耐久**结算事件与证据池条目（§AL/§AM 的两个缺口）。
            record["candidate_telemetry"] = _json_deep_copy(
                trace["candidate_telemetry"])
        return record

    # -- outcome feed (lifecycle success path) ---------------------------------
    def record_outcome(self, action_type: str, parameters: Mapping[str, Any],
                       error_field: Any) -> str:
        """Fold one completed cycle's precision-weighted error, then persist.

        ``action_type`` plus the full ``parameters`` identify the exact
        parameter-level action whose error this is.  An integer/bucket is
        rejected: only content-addressed identities may key the error table.
        """
        if not isinstance(action_type, str) or not action_type.strip():
            raise TypeError("record_outcome requires an action_type string")
        if isinstance(parameters, (int, str, bytes)) or not isinstance(parameters, Mapping):
            raise TypeError(
                "record_outcome requires the full parameter mapping, not an index")
        action_id = canonical_action_digest(action_type, parameters)
        weighted = self._precision.weighted_residual(error_field)
        entry = self._action_state(action_type, parameters)
        entry["error_ema"] = (
            ERROR_EMA_DECAY * float(entry["error_ema"])
            + (1.0 - ERROR_EMA_DECAY) * weighted)
        self._dirty_actions.add(action_id)
        self.persist()
        return action_id

    # -- identity helpers ------------------------------------------------------
    def _declared_core_domain(self) -> CoreActionDomain | None:
        """The host's declared action-type -> ordinal projection, if any.

        The host is re-read every call.  If the declared domain (names *or*
        order) differs from the one already used, the old domain is rejected
        rather than silently reinterpreting ordinals.
        """
        declared = core_action_domain_of(
            getattr(self._coordinator, "core_action_domain", None))
        if declared is None:
            bridge = getattr(self._coordinator, "_core_bridge", None)
            declared = core_action_domain_of(
                getattr(bridge, "action_domain", None))
        if self._domain_cache is not None:
            current = None if declared is None else declared.names
            if current != self._domain_cache.names:
                raise DriveStateError(
                    "the host's declared core action domain changed; ordinals "
                    "must not be silently reinterpreted")
            return self._domain_cache
        if declared is not None:
            self._domain_cache = declared
        return declared

    def _action_state(self, action_type: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        action_id = canonical_action_digest(action_type, parameters)
        canonical = canonical_parameters(parameters)
        entry = self._actions.get(action_id)
        if entry is None:
            entry = {
                "action_type": action_type,
                "parameters": canonical,
                "visits": 0.0,
                "error_ema": 0.0,
            }
            self._actions[action_id] = entry
            return entry
        # Same digest: the complete canonical content must also agree, otherwise
        # this is a detected identity conflict and must be refused, not merged.
        if (entry["action_type"] != action_type
                or canonical_action_parameters_json(entry["parameters"])
                != canonical_action_parameters_json(canonical)):
            raise DriveStateError(
                "two different parameter sets share one action identity digest; "
                "refusing to merge them")
        return entry

    @staticmethod
    def _pair_key(action_id: str, target_id: str) -> str:
        return hashlib.sha256(
            f"{action_id}\x1f{target_id}".encode("utf-8")).hexdigest()

    def _note_boundary(self, kind: str, action_type: str, detail: str) -> None:
        record = {"kind": kind, "action_type": str(action_type), "detail": detail}
        if record in self._boundaries[-16:]:
            return
        self._boundaries.append(record)
        if len(self._boundaries) > 256:
            # 有界边界记录在丢弃时**如实计数**（以前是无声截断）：跨层边界是诊断
            # 事实，被丢掉多少必须能读出来，否则"没有边界"与"边界被丢了"无法分开。
            self._boundary_records_dropped += len(self._boundaries[:128])
            del self._boundaries[:128]

    def boundary_summary(self) -> dict[str, int]:
        """边界记录账目：当前保留多少条、被有界窗口丢掉了多少条。"""
        return {
            "records": len(self._boundaries),
            "records_dropped": int(self._boundary_records_dropped),
        }

    def layer_boundaries(self) -> tuple[Mapping[str, Any], ...]:
        """Explicit cross-layer boundary records (missing projections, etc.)."""
        return tuple(dict(item) for item in self._boundaries)

    def action_memory(self) -> dict[str, dict[str, Any]]:
        """Read-only snapshot of the exact parameter-level memory."""
        return {
            action_id: {
                "action_type": entry["action_type"],
                "parameters": dict(entry["parameters"]),
                "visits": float(entry["visits"]),
                "error_ema": float(entry["error_ema"]),
            }
            for action_id, entry in self._actions.items()
        }

    def memory_summary(self) -> dict[str, float | int]:
        """Aggregate view of the exact memory (for measurement, not identity)."""
        errors = [float(entry["error_ema"]) for entry in self._actions.values()]
        return {
            "action_identities": len(self._actions),
            "pair_identities": len(self._pairs),
            "visits": sum(float(entry["visits"]) for entry in self._actions.values()),
            "max_error_ema": max(errors) if errors else 0.0,
        }

    # -- signals -----------------------------------------------------------------
    def _error_signal(self, action_id: str) -> float:
        entry = self._actions.get(action_id)
        ema = 0.0 if entry is None else float(entry["error_ema"])
        return ema / (ema + 1.0)

    def _disagreement(self, hypotheses: Any, values: Mapping[str, float],
                      action_ordinal: int, core: Any = None,
                      action_type: str | None = None,
                      parameters: Mapping[str, Any] | None = None) -> float:
        """Sum of cross-member per-dimension prediction variance, saturated.

        Only members whose prediction magnitude is inside the declared
        comparability band relative to the observation
        (:data:`DISAGREEMENT_SCALE_BAND`) take part; an out-of-scale member is
        excluded and reported in :meth:`_disagreement_detail` instead of
        dominating the sum.  When fewer than two comparable members remain the
        signal is exactly 0.0 -- the honest statement "no comparable
        disagreement was measured", never a fabricated one.

        ``action_ordinal`` is the core action-type ordinal (layer T), never a
        parameter identity.  When the live ``core`` is supplied, each member is
        asked through its **registered** predictor
        (:meth:`AdaptiveCore.member_predictions`): a member bound to an external
        forward (DN) contributes its real forward, and a member that abstains is
        excluded with a diagnostic instead of contributing a static substitute.

        When ``action_type`` and the full ``parameters`` are also supplied, the
        registered member forwards are asked with the **complete parameter-level
        intent** (layer P).  A DN member bound under the explicit parameter
        encoding then contributes a real parameter-conditioned forward instead
        of abstaining on a bare ordinal; a type-only additive member is honestly
        diagnosed as such by the core and never claimed to be parameter-
        sensitive.  Without a core (a bare hypothesis set, as in isolated unit
        fixtures) the set's own ``predictions`` view is used.
        """
        value, _detail = self._disagreement_detail(
            hypotheses, values, action_ordinal, core,
            action_type=action_type, parameters=parameters)
        return value

    def _disagreement_detail(
            self, hypotheses: Any, values: Mapping[str, float],
            action_ordinal: int, core: Any = None,
            action_type: str | None = None,
            parameters: Mapping[str, Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """The disagreement value **and** the per-member comparability report.

        The report is the read-only evidence that makes one selection
        independently recomputable: which members were asked, each member's
        measured magnitude and ratio against the observation, which members
        participated, which were excluded and why, and the final saturated
        value.  No clock, no random source, no hidden state: the same
        observation and the same member set always produce the same report.
        """
        if isinstance(action_ordinal, bool) or not isinstance(action_ordinal, int):
            raise TypeError("disagreement is addressed by a core action ordinal")
        low, high = DISAGREEMENT_SCALE_BAND
        report: dict[str, Any] = {
            "schema": DISAGREEMENT_SCALE_SCHEMA,
            "band": [float(low), float(high)],
            "members": {},
            "participating": (),
            "excluded": {},
            "reason": "",
            "value": 0.0,
        }
        # 动作引用必须与**核心/假设集**用的是同一个：声明参数身份键的运行里，
        # 假设集的动作域是 `p:<64hex>`；拿序号去比会直接判"没有假设"，DN 成员于是
        # 在候选评分里消失。给了完整意图就按同一个摘要函数算身份键。
        action_ref: Any = action_ordinal
        if action_type and parameters:
            try:
                declared = tuple(
                    key for key in hypotheses.actions
                    if isinstance(key, str) and key.startswith("p:"))
            except Exception:  # noqa: BLE001 - 读不到就按旧路径
                declared = ()
            if declared:
                action_ref = "p:" + action_digest_of(
                    str(action_type), dict(parameters))
        if hypotheses is None or action_ref not in hypotheses.actions:
            report["reason"] = "no-hypotheses-for-action-ordinal"
            return 0.0, report
        try:
            if core is not None:
                predictions, diagnostics = core.member_predictions(
                    values, action_ref,
                    action_type=action_type, parameters=parameters)
            else:
                predictions = hypotheses.predictions(values, action_ref)
                diagnostics = {}
        except Exception as exc:  # noqa: BLE001 - abstention is reported, never faked
            report["reason"] = f"member-predictions-abstained: {type(exc).__name__}"
            return 0.0, report
        notes = {str(member_id): str(note)
                 for member_id, note in dict(diagnostics).items()}
        # A diagnostic on a member that did *not* produce a prediction is a real
        # exclusion (the member abstained); a note on a member that did predict
        # (for example the honest "type-only-additive" note) is recorded with
        # that member, never misreported as an exclusion.
        for member_id, note in notes.items():
            if member_id not in predictions:
                report["excluded"][member_id] = f"member-abstained: {note}"
        participating: list[tuple[str, Mapping[str, float]]] = []
        for member_id, prediction in predictions.items():
            dims = [dim for dim in prediction if dim in values]
            if not dims:
                report["excluded"][str(member_id)] = (
                    "no-shared-dimensions: member predicts no observed dimension")
                continue
            try:
                member_magnitude = (sum(abs(float(prediction[dim])) for dim in dims)
                                    / len(dims))
                observation_magnitude = (sum(abs(float(values[dim])) for dim in dims)
                                         / len(dims))
            except (TypeError, ValueError):
                # A member whose output is not numeric cannot be compared;
                # exclude it with the reason instead of failing the selection.
                report["excluded"][str(member_id)] = "non-numeric-prediction"
                continue
            entry = {
                "dimensions": len(dims),
                "mean_abs": float(member_magnitude),
                "observation_mean_abs": float(observation_magnitude),
            }
            if member_id in notes:
                entry["note"] = notes[member_id]
            if (not math.isfinite(member_magnitude)
                    or not math.isfinite(observation_magnitude)):
                entry["ratio"] = None
                entry["status"] = "excluded:non-finite-magnitude"
                report["members"][str(member_id)] = entry
                report["excluded"][str(member_id)] = "non-finite-magnitude"
                continue
            if observation_magnitude <= 0.0:
                # Without a non-zero observation magnitude there is no unit
                # reference to compare against; the member is excluded with the
                # reason stated instead of inventing a reference.
                entry["ratio"] = None
                entry["status"] = "excluded:observation-magnitude-zero"
                report["members"][str(member_id)] = entry
                report["excluded"][str(member_id)] = (
                    "observation-magnitude-zero: no unit reference on the "
                    "shared dimensions")
                continue
            ratio = member_magnitude / observation_magnitude
            entry["ratio"] = float(ratio)
            if low <= ratio <= high:
                entry["status"] = "included"
                participating.append((str(member_id), prediction))
            else:
                entry["status"] = "excluded:out-of-scale"
                report["members"][str(member_id)] = entry
                report["excluded"][str(member_id)] = (
                    f"out-of-scale: mean|prediction|/mean|observation|={ratio:.6g} "
                    f"outside the declared band [{low}, {high}]")
                continue
            report["members"][str(member_id)] = entry
        report["participating"] = tuple(member_id for member_id, _ in participating)
        if len(participating) < 2:
            report["reason"] = "insufficient-comparable-members"
            return 0.0, report
        members = [prediction for _member_id, prediction in participating]
        total = 0.0
        for dim in members[0]:
            mean = sum(float(m.get(dim, 0.0)) for m in members) / len(members)
            total += sum((float(m.get(dim, 0.0)) - mean) ** 2 for m in members) / len(members)
        value = total / (total + 1.0)
        report["value"] = float(value)
        return value, report

    def _evidence_gap(self, pool: tuple[Mapping[str, Any], ...], action_id: str) -> float:
        """Evidence-pool gap for one exact parameter-level action identity.

        Entries are trusted only when they carry the explicit core-ordinal schema
        and the exact ``action_id``.  A legacy entry recorded a 16-way hash
        bucket and cannot be reversed; it is skipped rather than compared.

        "Different target" counts only **declared** target identities (see
        ``xiaomeng.core.target_identity``): an entry whose ``target_id`` is a
        legacy transport constant, empty, or the explicit undeclared marker has
        no target identity, so it can never raise the target count and can never
        fake cross-target evidence.  The signal, its weights and its meaning are
        unchanged -- only the identity it is keyed by is now the real one.

        The support sub-signal has three tiers (:data:`SUPPORT_GAP_SAMPLES`,
        :data:`SUPPORT_GAP_PARTIAL`): an identity with **no** recorded
        transition has all of its support still missing, one with 1-2 recorded
        transitions has part of it missing, and only three recorded transitions
        close it.  Reading "never tried" and "tried once or twice" as the same
        gap made the drive indifferent between them on the real pilot data.
        """
        versioned = [
            entry for entry in pool if has_evidence_identity(entry)
        ]
        same = [e for e in versioned if e["action_id"] == action_id]
        others = [e for e in versioned if e["action_id"] != action_id]
        undeclared = [e for e in same
                      if not is_declared_target_identity(e.get("target_id"))]
        if undeclared:
            self._note_boundary(
                "evidence-entries-target-undeclared", "",
                "evidence entries carrying no declared target identity (a legacy "
                "transport label is not a target) are excluded from the "
                "environment gap; they cannot stand in for a second target")
        declared_targets = {
            str(e.get("target_id")) for e in same
            if is_declared_target_identity(e.get("target_id"))
        }
        env_gap = 1.0 if len(declared_targets) < 2 else 0.0
        neg_gap = 1.0 if not others else 0.0
        if len(same) == 0:
            support_gap = 1.0
        elif len(same) < SUPPORT_GAP_SAMPLES:
            support_gap = SUPPORT_GAP_PARTIAL
        else:
            support_gap = 0.0
        return (env_gap + neg_gap + support_gap) / 3.0

    def _consequence_basis(self, pool: tuple[Mapping[str, Any], ...],
                           action_id: str) -> dict[str, Any]:
        """The recorded-consequence basis of one exact action identity.

        Read-only over the durable evidence pool: counts this identity's own
        recorded transitions (same trust rule as :meth:`_evidence_gap` -- the
        explicit core-action schema plus the exact ``action_id``; a legacy hash
        bucket is never reinterpreted as an identity) and how many of them a
        real independent verification marked ``VERIFIED``.

        The returned ``factor`` multiplies the error-based exploration reward:
        1.0 when this identity has no recorded evidence at all (still fully
        explorable), 0.0 when every recorded attempt lacked a verified
        consequence, and otherwise the verified/recorded ratio.  It is derived
        from the recorded facts on every call, so a single real consequence
        restores the reward and no blacklist exists.

        The counting itself is the one implementation shared with the
        situation-conditioned structure
        (``consequence_conditioning.action_evidence_counts``): the trust rule
        and the verdict vocabulary exist in exactly one place.
        """
        counts = action_evidence_counts(pool, action_id)
        entries, verified = counts.entries, counts.verified
        factor = 1.0 if entries == 0 else verified / entries
        return {
            "evidence_entries": entries,
            "verified_entries": verified,
            "gate_applied": factor < 1.0,
            "factor": factor,
        }

    def _selection_situation(
        self, pool: tuple[Mapping[str, Any], ...],
    ) -> tuple[str | None, str | None]:
        """这次选择用的情境键，以及**它来自哪一来源**（如实标注、可逐字复算）。

        - 缺省（``settled-entry``）：键 = **上一条已结算证据条目**自己声明的处境
          （今天的行为，逐位不变）；
        - ``dispatch-time-declaration``：键由**身体此刻自己声明**的那份事实拼出
          （经 coordinator 的 ``declared_situation_fact()``，与池条目的
          ``situation_facts`` 同源）；**取不到就不推断**——如实回落到上一条已结算
          条目，并把来源标注成"身体声明不可得"；
        - ``problem-content-identity``（§K/K2 的题这一层）：键 = **题内容身份**
          （``problem=<摘要>``）。它经 coordinator 的
          ``declared_judged_problem_identity()`` 读身体**自己的唯一实现**——与写侧
          （判定账目里的 ``judged_problem_binding.statement_digest``）是同一份事实、
          同一个摘要函数 ⇒ "选择用的键 == 记录落进的键"由构造保证；**取不到就不推断**
          （如实回落旧键并标注 ``body-declaration-unavailable``），绝不拿"上一条的题"
          冒充"这一次的题"。
        """
        if not self._consequence_conditioning:
            return None, None
        if self._situation_aggregation == (
                SITUATION_AGGREGATION_PROBLEM_CONTENT):
            problem = self._declared_problem_identity_digest()
            if problem is not None:
                return (
                    compose_problem_content_situation_key(problem),
                    SITUATION_SOURCE_DECLARED_PROBLEM)
            return (
                current_situation(pool, mechanism=self._situation_mechanism,
                                  aggregation=self._situation_aggregation),
                SITUATION_SOURCE_DECLARATION_UNAVAILABLE)
        if self._situation_fact_source == (
                SITUATION_FACT_SOURCE_DISPATCH_DECLARATION):
            reader = getattr(self._coordinator, "declared_situation_fact", None)
            declared: Any = None
            if callable(reader):
                try:
                    declared = reader()
                except Exception:  # noqa: BLE001 - 读不到声明就回落，绝不推断
                    declared = None
            pending = (declared.get("statement_pending")
                       if isinstance(declared, Mapping) else None)
            if isinstance(pending, bool):
                return (
                    compose_declared_situation_key(
                        pending, aggregation=self._situation_aggregation),
                    SITUATION_SOURCE_DISPATCH_DECLARATION)
            return (
                current_situation(pool, mechanism=self._situation_mechanism,
                                  aggregation=self._situation_aggregation),
                SITUATION_SOURCE_DECLARATION_UNAVAILABLE)
        return (
            current_situation(pool, mechanism=self._situation_mechanism,
                              aggregation=self._situation_aggregation),
            SITUATION_SOURCE_SETTLED_ENTRY)

    # -- 声明的目标匹配通道（只在声明时读；只读、不改任何门） --------------------
    def _declared_goal_segment(self) -> dict[str, Any] | None:
        """身体为**这一次选择**声明的目标段实例，或 ``None``（未声明该通道）。

        只经 coordinator 的 ``declared_goal_segment()`` 读身体自己的声明；读回来
        的实例逐字段校验（`goal_segment_instance`，失败闭合：结构非法抛错，绝不
        把坏声明读成"没有目标"）。身体没有给出实例时如实返回
        ``declared=False`` + 稳定原因码 `no-declared-goal-segment-instance`——
        这一次的目标就是**没有目标**，那一项严格 0.0。
        """
        if not self._goal_matching:
            return None
        reader = getattr(self._coordinator, "declared_goal_segment", None)
        instance = reader() if callable(reader) else None
        if instance is None:
            self._last_goal_absent_reason = GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE
            return {
                "schema": GOAL_DIRECTED_MATCHING_SCHEMA,
                "mechanism": self._goal_mechanism,
                "segment_locator": self._goal_locator,
                "segment_offset": int(self._goal_segment_offset),
                "segment_length": int(self._goal_segment_length),
                "declared": False,
                "absent_reason": GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE,
                "goal_dimensions": (),
                "goal_values": (),
                "predicted_dimensions": (),
                "source": None,
            }
        declared = goal_segment_instance(instance)
        self._last_goal_absent_reason = declared["absent_reason"]
        return declared

    def _goal_match(
        self, core: Any, hypotheses: Any, values: Mapping[str, float],
        action_type: str, parameters: Mapping[str, Any], action_id: str,
        ordinal: int | None, goal_segment: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """这条候选在目标匹配通道上的**有界项**（未声明该通道时返回 ``None``）。

        ``None`` = 通道未声明：调用方一行都不加（连加一个 0.0 都不许，那已经是
        表达式的改动）。

        否则：取**已登记成员**（含 DN）对这条候选动作的下一观察预测里，身体声明的
        那几个"产出身份"维度；与身体声明的目标段逐项算有界归一距离，取平均后再折
        成 ``[0, weight]`` 的正项。没有目标（``declared=False``）或没有任何成员
        预测出被比较的那一维时**严格 0.0**，并如实写下稳定原因——绝不用"相似度 0"
        或任何中立值顶替。记录里逐项写出：目标段来源标注、每个成员的预测值、平均
        预测、每对距离、平均距离、相似度与这一项的取值，因此这一项可从轨迹独立
        复算。
        """
        if not self._goal_matching:
            return None
        record: dict[str, Any] = {
            "schema": GOAL_DIRECTED_MATCHING_SCHEMA,
            "mechanism": self._goal_mechanism,
            "segment_locator": (None if goal_segment is None
                                else goal_segment.get("segment_locator")),
            "declared": bool(goal_segment is not None
                             and goal_segment.get("declared")),
            "absent_reason": (None if goal_segment is None
                              else goal_segment.get("absent_reason")),
            "goal_segment_source": (None if goal_segment is None
                                    else goal_segment.get("source")),
            "goal_dimensions": ([] if goal_segment is None
                                else list(goal_segment.get("goal_dimensions"))),
            "goal_values": ([] if goal_segment is None
                            else list(goal_segment.get("goal_values"))),
            "predicted_dimensions": (
                [] if goal_segment is None
                else list(goal_segment.get("predicted_dimensions"))),
            "members": {},
            "excluded_members": {},
            "predicted": {},
            "pair_distances": [],
            "distance": None,
            "similarity": None,
            "term": 0.0,
            "reason": None,
        }
        if not record["declared"]:
            record["reason"] = str(record["absent_reason"])
            return record
        pairs = _goal_comparison_pairs(goal_segment)
        predicted_dimensions = tuple(
            dimension for _goal_dimension, dimension in pairs)
        members: dict[str, dict[str, float]] = {}
        excluded: dict[str, str] = {}
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        predictions, diagnostics = self._candidate_predictions(
            core, hypotheses, values, action_type, parameters, action_id,
            ordinal)
        for member_id, prediction in predictions.items():
            sensitivity = self._member_parameter_sensitivity(core, member_id)
            if sensitivity is not True:
                # 只比较**真的按候选参数给出预测**的成员：一个"预测与候选无关"的
                # 成员只会给每一条候选加同一个常数，它不能回答"做了它，下一帧会
                # 不会更像目标"。排除原因如实写进轨迹（绝不静默丢弃）。
                excluded[str(member_id)] = sensitivity
                continue
            row: dict[str, float] = {}
            for dimension in predicted_dimensions:
                raw = prediction.get(dimension)
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    continue
                number = float(raw)
                if not math.isfinite(number):
                    continue
                row[dimension] = number
                totals[dimension] = totals.get(dimension, 0.0) + number
                counts[dimension] = counts.get(dimension, 0) + 1
            if row:
                members[str(member_id)] = row
            else:
                excluded[str(member_id)] = (
                    "member-predicted-none-of-the-declared-dimensions")
        record["members"] = members
        record["excluded_members"] = excluded
        if not members:
            record["reason"] = GOAL_MATCH_NO_MEMBER_PREDICTION
            return record
        means = {dimension: totals[dimension] / counts[dimension]
                 for dimension in totals}
        record["predicted"] = dict(means)
        goal_values = tuple(float(item) for item in goal_segment["goal_values"])
        comparison: list[tuple[float, float]] = []
        for index, (_goal_dimension, predicted_dimension) in enumerate(pairs):
            if predicted_dimension not in means:
                record["reason"] = GOAL_MATCH_NO_MEMBER_PREDICTION
                return record
            comparison.append((means[predicted_dimension], goal_values[index]))
        distance, similarity, distances = goal_match_term(
            comparison, distance_scale=self._goal_distance_scale)
        record["pairs"] = [
            {
                "goal_dimension": goal_dimension,
                "predicted_dimension": predicted_dimension,
                "goal_value": float(goal_values[index]),
                "predicted_value": float(comparison[index][0]),
                "distance": float(distances[index]),
            }
            for index, (goal_dimension, predicted_dimension) in enumerate(pairs)]
        record["pair_distances"] = [float(item) for item in distances]
        record["distance"] = float(distance)
        record["similarity"] = float(similarity)
        record["term"] = float(bounded_goal_match_term(
            distance, weight=self._goal_weight))
        return record

    def _member_parameter_sensitivity(
        self, core: Any, member_id: str,
    ) -> bool | str:
        """这条成员的预测是否**真的按候选参数**变（只读能力事实）。

        - 绑定的前向提供参数化入口（``predict_parameters``）且没有声明
          ``parameter_sensitive is False`` ⇒ ``True``；
        - 没有绑定（纯加性成员）⇒ ``"member-has-no-action-parameter-binding"``；
        - 绑定不接受参数 ⇒ ``"member-forward-has-no-parameter-entry-point"``；
        - 声明了内容哈希合同（参数进不了动作码）⇒
          ``"member-action-encoding-does-not-consume-parameters"``。

        读不到（core 为 None，或读绑定失败）时如实返回
        ``"member-binding-unavailable"``——绝不默认成"敏感"。
        """
        if core is None:
            return "member-binding-unavailable"
        reader = getattr(core, "member_binding", None)
        if not callable(reader):
            return "member-binding-unavailable"
        try:
            binding = reader(member_id)
        except Exception:  # noqa: BLE001 - 读不到就如实说读不到
            return "member-binding-unavailable"
        if binding is None:
            return "member-has-no-action-parameter-binding"
        if not callable(getattr(binding, "predict_parameters", None)):
            return "member-forward-has-no-parameter-entry-point"
        if getattr(binding, "parameter_sensitive", True) is False:
            return "member-action-encoding-does-not-consume-parameters"
        return True

    def _candidate_predictions(
        self, core: Any, hypotheses: Any, values: Mapping[str, float],
        action_type: str, parameters: Mapping[str, Any], action_id: str,
        ordinal: int | None,
    ) -> tuple[dict[str, Mapping[str, float]], dict[str, str]]:
        """这条候选动作上**已登记成员**的下一观察预测（唯一取数入口）。

        与既有分歧信号走**同一条**成员提问路径（``member_predictions``）：DN 成员
        贡献它真正的前向，弃权的成员如实排除。假设集里没有这条动作的条目时如实
        返回空（调用方据此记"没有成员预测出被比较的那一维"），绝不用别的东西顶替。
        """
        if hypotheses is None:
            return {}, {}
        # 动作引用必须与**假设集**用的是同一个：声明参数身份键的运行里，假设集的
        # 动作域是 `p:<64hex>`；否则就是声明的动作类型序号（旧路径）。与既有分歧
        # 信号同一条规则，绝不各自实现一份。
        action_ref: Any = None if ordinal is None else int(ordinal)
        try:
            declared = tuple(
                key for key in hypotheses.actions
                if isinstance(key, str) and key.startswith("p:"))
        except Exception:  # noqa: BLE001 - 读不到就按序号提问
            declared = ()
        if declared and action_type and parameters:
            action_ref = "p:" + action_id
        if action_ref is None or action_ref not in hypotheses.actions:
            return {}, {}
        try:
            if core is not None:
                return core.member_predictions(
                    values, action_ref, action_type=action_type,
                    parameters=parameters)
            return hypotheses.predictions(values, action_ref), {}
        except Exception:  # noqa: BLE001 - 弃权如实成为"没有预测"
            return {}, {}

    def _situation_consequence(
        self, pool: tuple[Mapping[str, Any], ...], action_id: str,
        situation: str | None, positive_mass: float,
    ) -> dict[str, Any] | None:
        """The situation-conditioned consequence term (declared mechanism only).

        ``None`` when the mechanism was not declared -- the caller then adds
        nothing to the score at all (an added ``0.0`` would already be a change
        to the expression, however small).

        Otherwise the recorded structure ``(declared situation key, exact action
        identity) -> verdict distribution`` is read from the durable pool (one
        implementation: ``xiaomeng.learning.consequence_conditioning``) and its
        bounded preference enters the score.  No recorded verdict in this
        situation (or no declared situation at all) yields exactly 0.0: no
        verdict, no credit.

        For ``situation-conditioned-consequence-v2`` exactly two more declared,
        bounded terms are added, read from the body's own declarations in this
        same (situation key, action identity):

        * the abstention preference ``(correct - missed) / (correct + missed + 1)``
          (positive side bounded by its own weight, negative side by its own
          fraction of the candidate's reachable positive mass);
        * the produced-into-void preference
          ``-(into_void) / (into_void + with_statement + 1)`` -- never positive,
          bounded by its own declared weight and negative-side fraction.  It is
          the symmetric half of the same accounting: without it, "producing into
          the void" costs nothing while abstaining is rewarded, and on the real
          root ``data/abstain-1`` the two candidates tied exactly 23 times and
          the hash tie-break always picked the production.

        With no record of either fact both terms are exactly 0.0 and the record
        carries an all-zero count -- never a neutral verdict, and never a change
        to any VERIFIED/FAILED meaning.  v1 takes no such branch at all.
        """
        if not self._consequence_conditioning:
            return None
        fact = situation_consequence_fact(
            pool, action_id=action_id, situation=situation,
            mechanism=self._situation_mechanism,
            aggregation=self._situation_aggregation)
        term = bounded_preference_term(fact.preference, positive_mass)
        record = fact.to_dict()
        record["positive_mass_before_term"] = float(positive_mass)
        if fact.abstentions is not None:
            abstention_term = bounded_abstention_term(
                fact.abstention_preference, positive_mass)
            term += abstention_term
            record["abstention_term"] = float(abstention_term)
        if fact.into_void is not None:
            into_void_term = bounded_into_void_term(
                fact.into_void_preference, positive_mass)
            term += into_void_term
            record["into_void_term"] = float(into_void_term)
        # 记录里的 `term` 就是**进入打分的**那一项（含弃答项与产出侧项）；分数因此
        # 仍可从轨迹上的信号独立复算（与 v1 的同一条不变量）。
        record["term"] = float(term)
        return {"term": float(term), "record": record}

    def _declared_problem_identity_digest(self, *, require_pinned: bool = False
                                          ) -> str | None:
        """身体自己声明的"这一次产出将被判定的那道题"的**内容摘要**，或 ``None``。

        §K/K2：题内容身份那一层（情境聚合 ``problem-content-identity``）的选择侧取用
        路径。与 §F 的绑定路径**读同一份事实、同一个函数**
        （``declared_judged_problem_identity`` → 身体侧唯一实现
        ``problem_identity_for_statement``）：写侧记进池条目的是**判定账目里同一个
        摘要**，因此"选择用的键 == 记录落进的键"由构造保证。

        缺省 ``require_pinned=False``（§K/K2 的题这一层专用）：绑定规则回落到
        "派发那一刻的当前题"时（帧过期 / 没有帧），**同一条规则实现**给出的那道题
        就是判定将要落进的那道题，摘要照给（``pinned`` 仍如实为 ``False``、``reason``
        逐字保留）——按题内容身份拼情境键要的正是这个摘要。真实读不到（没有声明
        规则 / 没有可用帧 / 帧上没题）时仍返回 ``None``：调用方如实回落并标注来源，
        **绝不猜一道题**、也绝不回退成"按动作身份"的键。

        ``require_pinned=True``（§F 绑定路径）保持**一字未改**的旧语义。
        """
        identity = self._read_declared_problem_identity(
            require_pinned=require_pinned)
        if identity is None:
            return None
        digest = identity.get("digest")
        if not isinstance(digest, str) or not digest.strip():
            return None
        return digest

    def _read_declared_problem_identity(
        self, *, require_pinned: bool = True,
    ) -> dict[str, Any] | None:
        """经协调器读一次身体的绑定身份记录（唯一的读取点）。

        ``require_pinned=True``：未钉住 ⇒ ``None``（§F 绑定路径的旧语义，一字未改）。
        ``require_pinned=False``：把身体如实回落的那一支（``reason`` 标注原因、
        ``pinned=False``）也交出来，供 §K/K2 的题内容身份键使用。
        """
        reader = getattr(
            self._coordinator, "declared_judged_problem_identity", None)
        if not callable(reader):
            return None
        try:
            identity = reader(require_pinned=require_pinned)
        except TypeError:
            if require_pinned:
                identity = None
                try:
                    identity = reader()
                except Exception:  # noqa: BLE001
                    return None
            else:
                # 协调器没有这个关键字（另一条通道 / 旧实现）：按旧语义读一次。
                try:
                    identity = reader()
                except Exception:  # noqa: BLE001
                    return None
        except Exception:  # noqa: BLE001 - 读不到声明就不读键，绝不伪造
            return None
        if not isinstance(identity, Mapping):
            return None
        if require_pinned and identity.get("pinned") is not True:
            return None
        return dict(identity)

    def _binding_problem_identity(self) -> dict[str, Any] | None:
        """身体**此刻自己声明**的"这一次将被判定的题"的身份记录，或 ``None``。

        §F/F2：唯一取用路径是协调器的 ``declared_judged_problem_identity()``，它读
        身体自己的**唯一实现**（与派发绑题共用同一份事实、同一个摘要函数
        `problem_identity_for_statement`）。Drive 侧**不再自己解析目标段语句**——
        两侧各写一份"差不多"的推导正是"约 1/6 的绑定写到别的题上"的根因（选择侧
        看目标段、写侧看判定记录，游标一前进就错开）。

        取不到就不推断：读不到 ⇒ ``None`` ⇒ 本条路径偏好严格 0.0，绝不退化成
        "按动作身份全局绑定"，也绝不猜一道题。记录里的 ``rule`` / ``reason`` /
        ``pinned`` 逐字进选择轨迹，于是"这一次的键凭什么"可复算。
        """
        if not self._verified_binding:
            return None
        # 读取点与 §K/K2 的题内容身份共享同一条实现（`_read_declared_problem_identity`）：
        # 同一份事实、同一个摘要函数、同一条"没钉住就不算一个键"的规则。
        identity = self._read_declared_problem_identity()
        if identity is None:
            return None
        digest = identity.get("digest")
        if not isinstance(digest, str) or not digest.strip():
            return None
        return dict(identity)

    # 进入分数的各分量（**逐字**等于打分表达式里的那些项；名字进耐久记录）。
    _BINDING_SCORE_COMPONENTS: tuple[str, ...] = (
        "error_term", "disagreement_term", "gap_term", "fatigue_term",
        "situation_term", "binding_term", "goal_match_term", "memory_bonus")

    @staticmethod
    def _binding_component_values(
        item: Mapping[str, Any], weights: "tuple[float, float, float]",
    ) -> dict[str, float]:
        """一条已记录候选**进入分数**的各分量（打分表达式逐项照抄，只读）。"""
        w_error, w_dis, w_gap = weights
        conditioned = item.get("situation_consequence")
        goal = item.get("goal_match")
        return {
            "error_term": w_error * float(item.get("error_signal") or 0.0),
            "disagreement_term": w_dis * float(item.get("disagreement") or 0.0),
            "gap_term": w_gap * float(item.get("gap") or 0.0),
            # 疲劳是**减项**：这里就写成它进入分数时的符号（−疲劳）。
            "fatigue_term": -float(item.get("fatigue") or 0.0),
            "situation_term": float(
                (conditioned or {}).get("term") or 0.0)
            if isinstance(conditioned, Mapping) else 0.0,
            "binding_term": float(item.get("binding_term") or 0.0),
            "goal_match_term": float((goal or {}).get("term") or 0.0)
            if isinstance(goal, Mapping) else 0.0,
            "memory_bonus": float(item.get("memory_bonus") or 0.0),
        }

    def _binding_cycle_facts(
        self, candidates: list[dict[str, Any]], chosen: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """**这一周期**这条路径的事实（有界、可复算；只在声明时出现）。

        §F/F1：轨迹本身每帧都被下一次选择覆盖（只留最后一次），因此"这一项到底
        有没有生效、被谁盖过"必须**逐周期落进耐久证据**。这条记录只写下**这一次
        选择已经算出的**量：题身份、绑定项非零的候选与其取值、"绑定项最高的候选"
        是否被提出 / 是否被选中、没被选中时被哪一项盖过（逐分量对照），以及这一次
        是不是被探索轮转替换掉的。

        上界：候选条目 ≤ 本周期提出的候选数（声明的动作域），分量表固定
        ``len(_BINDING_SCORE_COMPONENTS)`` 项——记录大小与运行时长、池的大小无关。
        """
        records = [dict(item) for item in self._last_binding_records
                   if isinstance(item, Mapping)]
        weights = (float(self._w_error), float(self._w_dis), float(self._w_gap))
        traced: dict[str, Mapping[str, Any]] = {}
        for item in candidates:
            if isinstance(item, Mapping) and isinstance(item.get("action_id"), str):
                traced[str(item["action_id"])] = item
        chosen_id: str | None = None
        if isinstance(chosen, Mapping) and chosen.get("action_type") is not None:
            chosen_id = canonical_action_digest(
                str(chosen["action_type"]), dict(chosen.get("parameters") or {}))
        nonzero = [item for item in records
                   if float(item.get("term") or 0.0) != 0.0]
        # "绑定项最高的候选"：绑定项最大者；并列时取分数更高者，再并列取动作身份
        # （声明规则，可复算；见记录里的 `selection_rule`）。
        top: dict[str, Any] | None = None
        for item in nonzero:
            if top is None:
                top = item
                continue
            item_key = (float(item.get("term")), float(
                (traced.get(str(item.get("action_id"))) or {}).get("score") or 0.0),
                str(item.get("action_id")))
            top_key = (float(top.get("term")), float(
                (traced.get(str(top.get("action_id"))) or {}).get("score") or 0.0),
                str(top.get("action_id")))
            if item_key > top_key:
                top = item
        top_id = None if top is None else str(top.get("action_id"))
        chosen_record = None if chosen_id is None else next(
            (item for item in records if str(item.get("action_id")) == chosen_id),
            None)
        # §AK：机制名取自**这一周期候选们自己的记录**（同一份事实，没有第二处推导）。
        # 未声明对象级路径时每一条记录写的都是同一个旧机制名 ⇒ 下面这一行的结果与
        # 改动前逐字相同（键集合与取值都不变）。
        mechanism = VERIFIED_SINGLE_EXPOSURE_BINDING_VERSION
        for item in records:
            value = item.get("mechanism")
            if isinstance(value, str) and value:
                mechanism = value
                break
        facts: dict[str, Any] = {
            "schema": VERIFIED_BINDING_CYCLE_SCHEMA,
            "mechanism": mechanism,
            "problem": self._last_binding_problem,
            "problem_declared": self._last_binding_problem is not None,
            "problem_identity": (None if self._last_binding_identity is None
                                 else _json_deep_copy(self._last_binding_identity)),
            "selection_rule": (
                "the candidate with the highest binding term; ties are broken "
                "by the higher score, then by the action identity"),
            "candidates_scored": len(records),
            "binding_nonzero": len(nonzero),
            "binding_nonzero_actions": [
                {
                    "action_id": item.get("action_id"),
                    "term": float(item.get("term") or 0.0),
                    "state": item.get("state"),
                    "basis": item.get("basis"),
                    # 这条绑定项加到**哪一份质量**上（加了它之前的可达正质量），
                    # 以及它所在的候选这一周期算出的量：绑定项与疲劳上限、与目标
                    # 匹配项的分项耦合因此可以逐帧复算（§F/F3，只读）。
                    "positive_mass_before_term": float(
                        item.get("positive_mass_before_term") or 0.0),
                    "score": float((traced.get(str(item.get("action_id")))
                                    or {}).get("score") or 0.0),
                    "consequence_floor": float(
                        (traced.get(str(item.get("action_id")))
                         or {}).get("consequence_floor") or 0.0),
                    "fatigue": float((traced.get(str(item.get("action_id")))
                                      or {}).get("fatigue") or 0.0),
                    "fatigue_raw": float(
                        (traced.get(str(item.get("action_id")))
                         or {}).get("fatigue_raw") or 0.0),
                    "consequence_evidence_entries": int(
                        ((traced.get(str(item.get("action_id"))) or {}).get(
                            "consequence_basis") or {}).get("evidence_entries")
                        or 0),
                    "consequence_verified_entries": int(
                        ((traced.get(str(item.get("action_id"))) or {}).get(
                            "consequence_basis") or {}).get("verified_entries")
                        or 0),
                    "goal_match_term": float(
                        (((traced.get(str(item.get("action_id"))) or {}).get(
                            "goal_match") or {}).get("term")) or 0.0),
                }
                for item in nonzero],
            "top_binding_action_id": top_id,
            "top_binding_term": (None if top is None
                                 else float(top.get("term") or 0.0)),
            "top_binding_proposed": bool(nonzero),
            "top_binding_chosen": bool(top_id is not None and top_id == chosen_id),
            "chosen_action_id": chosen_id,
            "chosen_binding_term": (None if chosen_record is None
                                    else float(chosen_record.get("term") or 0.0)),
            "outranked_by": None,
        }
        if self._object_binding_declaration() is not None:
            # §AK：对象级路径的逐周期事实（键解析 + 闭式事实 + 命中数）。它写的是
            # 这一次选择**已经算出**的量；未声明对象级路径时这个键不出现。
            object_fact = self._last_object_binding_fact
            facts["object_production_binding"] = {
                "declaration": self._object_binding_declaration().to_dict(),
                "key_resolution": (None if self._last_object_binding_key is None
                                   else _json_deep_copy(
                                       self._last_object_binding_key)),
                "fact": (None if object_fact is None
                         else _json_deep_copy(object_fact.to_dict())),
                "candidates_matching_bound_production": [
                    str(item.get("action_id")) for item in records
                    if item.get("candidate_matches_bound_production") is True],
                "candidates_scored_with_the_bound_symbol": sum(
                    1 for item in records
                    if item.get("candidate_matches_bound_production") is True),
            }
        if not nonzero:
            # 没有非零项时如实写**为什么**（候选们读到的共同 basis），绝不把
            # "没记录"写成"中性判定"。
            bases = sorted({str(item.get("basis")) for item in records})
            facts["binding_absent_basis"] = (bases[0] if len(bases) == 1
                                             else (list(bases) or None))
        if top_id is not None and top_id != chosen_id:
            facts["outranked_by"] = self._binding_outrank_record(
                top, chosen_record, traced, weights, chosen_id)
        return facts

    def _binding_outrank_record(
        self, top: Mapping[str, Any], chosen_record: Mapping[str, Any] | None,
        traced: Mapping[str, Mapping[str, Any]],
        weights: "tuple[float, float, float]", chosen_id: str | None,
    ) -> dict[str, Any]:
        """绑定项最高的候选**没被选中**：被哪一项盖过（逐分量对照，只读）。

        逐分量列出"赢家 − 绑定项最高的候选"的差（正 = 偏向赢家）；``dominant``
        是差值最大的那一项。候选在这一次选择里没有被记录（例如赢家来自探索轮转
        之外、或轨迹里根本没有它的打分）时，如实写 ``components: None`` 与原因，
        绝不用另一条选择的数字顶替。
        """
        top_id = str(top.get("action_id"))
        top_item = traced.get(top_id)
        chosen_item = None if chosen_id is None else traced.get(chosen_id)
        record: dict[str, Any] = {
            "chosen_action_id": chosen_id,
            "top_binding_action_id": top_id,
            "score_gap": None, "dominant_component": None,
            "components": None, "reason": None,
        }
        if top_item is None or chosen_item is None:
            record["reason"] = (
                "one of the two compared candidates has no scored record in this "
                "selection's trace; the comparison is not reconstructed from "
                "another selection")
            return record
        chosen_values = self._binding_component_values(chosen_item, weights)
        top_values = self._binding_component_values(top_item, weights)
        components = []
        for name in self._BINDING_SCORE_COMPONENTS:
            components.append({
                "component": name,
                "chosen": float(chosen_values[name]),
                "top_binding": float(top_values[name]),
                "delta": float(chosen_values[name] - top_values[name]),
            })
        record["score_gap"] = float(
            float(chosen_item.get("score") or 0.0)
            - float(top_item.get("score") or 0.0))
        record["components"] = components
        dominant = max(components, key=lambda item: item["delta"])
        record["dominant_component"] = (dominant["component"]
                                        if dominant["delta"] > 0.0 else None)
        return record

    def _candidate_telemetry_record(
        self, core: Any, hypotheses: Any, values: Mapping[str, float],
        action_type: str, parameters: Mapping[str, Any], action_id: str,
        ordinal: int | None, error_signal: float, error_signal_raw: float,
        disagreement: float, disagreement_detail: Mapping[str, Any],
        consequence: Mapping[str, Any], score: float,
    ) -> dict[str, Any]:
        """§AO：**这一条候选在选择那一刻**的遥测记录（只读；未声明时不被调用）。

        口径（逐条写死）：
        * 标量字段**逐字照抄**打分循环已经算出的量（同一个值既进分数又进记录）；
        * `consequence_basis` 是**既有** `_consequence_basis` 的返回记录（`factor` /
          `evidence_entries` / `verified_entries`）——它把"被后果门乘成 0"与"还没测到
          误差"分开；
        * `disagreement_detail` 是**既有** `_disagreement_detail` 的返回记录（可比带、
          逐成员 `mean_abs`/`ratio`、参与/排除与原因）——直接落盘，**不另写一份**；
        * `dn_predicted` / `dn_predicted_members` = 经**唯一的取数入口**
          `_candidate_predictions` 拿到的逐成员预测里那两维的值（多成员取平均；
          没有任何成员给出该维 ⇒ 两维都是 ``None`` + 稳定原因码，**绝不填 0 顶替**）。
        """
        record: dict[str, Any] = {
            "action_id": str(action_id),
            "action_type": str(action_type),
            "error_signal": float(error_signal),
            "error_signal_raw": float(error_signal_raw),
            "disagreement": float(disagreement),
            "score": float(score),
            "consequence_factor": float(consequence.get("factor") or 0.0),
            "consequence_evidence_entries": int(
                consequence.get("evidence_entries") or 0),
            "consequence_verified_entries": int(
                consequence.get("verified_entries") or 0),
            "disagreement_detail": _json_deep_copy(dict(disagreement_detail)),
            "consequence_basis": _json_deep_copy(dict(consequence)),
        }
        predictions, _diagnostics = self._candidate_predictions(
            core, hypotheses, values, action_type, parameters, action_id, ordinal)
        members: dict[str, dict[str, float]] = {}
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for member_id, prediction in predictions.items():
            if not isinstance(prediction, Mapping):
                continue
            row: dict[str, float] = {}
            for dimension in CANDIDATE_TELEMETRY_DIMENSIONS:
                raw = prediction.get(dimension)
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    continue
                number = float(raw)
                if not math.isfinite(number):
                    continue
                row[dimension] = number
                totals[dimension] = totals.get(dimension, 0.0) + number
                counts[dimension] = counts.get(dimension, 0) + 1
            if row:
                members[str(member_id)] = row
        record["dn_predicted_members"] = members
        record["dn_predicted"] = {
            dimension: (totals[dimension] / counts[dimension]
                        if counts.get(dimension) else None)
            for dimension in CANDIDATE_TELEMETRY_DIMENSIONS}
        if not predictions:
            record["prediction_reason"] = CANDIDATE_TELEMETRY_REASONS[0]
        elif not members:
            record["prediction_reason"] = CANDIDATE_TELEMETRY_REASONS[1]
        elif not counts:
            record["prediction_reason"] = CANDIDATE_TELEMETRY_REASONS[2]
        else:
            record["prediction_reason"] = None
        return record

    def _candidate_telemetry_declared(self) -> bool:
        """§AO 这条遥测**是否被声明**（受控 self 上缺属性 = 未声明）。

        单元测试的鸭子类型宿主（`object.__new__(DriveSelector)`）上没有这个属性 ⇒
        与"这条运行没声明逐候选遥测"同义，如实按未声明处理（与
        `_timeline_declared` / `_object_binding_declaration` 的取法同一条惯例）。
        """
        return bool(getattr(self, "_candidate_telemetry", False))

    def candidate_telemetry_record(self) -> dict[str, Any] | None:
        """§AO：这一次选择的**逐候选遥测**记录（未声明时为 ``None``；只读）。"""
        if not self._candidate_telemetry_declared():
            return None
        return (None if self._last_candidate_telemetry is None
                else _json_deep_copy(self._last_candidate_telemetry))

    def _internal_value_term(self, positive_mass: float) -> dict[str, Any] | None:
        """内部价值通道的**有界打分项**，或 ``None``（未声明 ⇒ 逐位不变）。

        输入**只取身体锚定、她无法伪造的事实**（`self._internal_value_facts`，
        由运行时按周期注入）：捕获是否连续、动作是否被真实派发并在效应窗内被观察到、
        身体契约是否被违反、是否撞限速、世界是否真的变了。
        **绝不**把"她自己的价值估计"喂回输入（否则内部判据自指）。
        **失败闭合**：没有可用锚点 ⇒ 返回 ``None``（不加任何分），不补值、不顶替。
        """
        mode = getattr(self, "_internal_value_mode", None)
        if mode is None:
            return None
        facts = getattr(self, "_internal_value_facts", None)
        if not isinstance(facts, BodyAnchoredFacts):
            # 声明了但本周期没有直接注入 ⇒ 读协调器（运行时）本周期折好的锚点。
            facts = getattr(getattr(self, "_coordinator", None),
                            "body_anchored_facts", None)
        if not isinstance(facts, BodyAnchoredFacts):
            return None
        fact = internal_value_fact(
            facts, predicted_deviation=getattr(
                self, "_internal_value_predicted_deviation", None))
        if fact.get("value") is None:
            return None
        term = bounded_internal_value_term(float(fact["value"]), float(positive_mass))
        return {
            "schema": INTERNAL_VALUE_TERM_SCHEMA,
            "mechanism": INTERNAL_VALUE_VERSION,
            "mode": mode,
            "term": float(term),
            "value": float(fact["value"]),
            "deviation": fact["deviation"],
            "value_prediction_error": fact["value_prediction_error"],
            "anchors": dict(fact["anchors"]),
            "basis": fact["basis"],
        }

    def _object_binding_declaration(self) -> ObjectProductionDeclaration | None:
        """§AK 这条对象级声明的**只读取用点**（受控 self 上缺属性 = 未声明）。

        单元测试的鸭子类型宿主（`object.__new__(DriveSelector)`）上没有这个属性 ⇒
        与"这条运行没声明对象级路径"同义，如实按未声明处理（与
        `_timeline_declared` / `_observation_dimensions` 的取法同一条惯例）。
        """
        declared = getattr(self, "_object_production_binding", None)
        return declared if isinstance(declared, ObjectProductionDeclaration) else None

    def _action_parameter_schema(self) -> Mapping[str, Any] | None:
        """身体**自己声明**的动作参数表（§AK 读"这条候选会产出什么"用），或 ``None``。

        唯一来源是动作器官自己的声明（`organ.parameter_schema`，与 `_candidates()`
        读的是**同一份**）；取不到就如实返回 ``None``（那一条候选不产出任何身份值，
        也就拿不到任何绑定加分——**失败闭合**，绝不猜一个符号）。
        """
        try:
            organ = self._action_organ()
            schema = getattr(organ, "parameter_schema", None)
        except Exception:  # noqa: BLE001 - 读不到声明就不读键，绝不伪造
            return None
        return schema if isinstance(schema, Mapping) else None

    def _declared_production_values(
        self, action_type: str, parameters: Mapping[str, Any],
    ) -> tuple[float, ...]:
        """这条候选**自己声明的**身份坐标值（她"会不会产出"那条符号），零容差。

        唯一来源 = 身体声明的参数表里那条**声明了身份坐标**且公式 id 与观察侧
        **同一份**（``declared-symbol-identity-v1``）的参数；取值用**同一个**唯一实现
        （``core.declared_identity.declared_identity_value``），因此候选值与自观察里
        那个产出身份值是**同一公式、同一个域**的输出，相等即逐位相等。
        未声明对象级路径、没有声明表、这条动作没有这样的参数、参数缺失/域外 ⇒ 空元组
        （拿不到加分，**绝不猜一个符号**）。
        """
        if self._object_binding_declaration() is None:
            return ()
        schema = self._last_object_binding_schema
        if not isinstance(schema, Mapping):
            return ()
        specs = schema.get(action_type)
        if not isinstance(specs, Mapping):
            return ()
        values: list[float] = []
        for name, spec in specs.items():
            if not isinstance(spec, Mapping):
                continue
            identity = spec.get("identity")
            if not isinstance(identity, Mapping):
                continue
            if identity.get("formula") != DECLARED_IDENTITY_FORMULA_ID:
                # 公式 id 不是观察侧那一条 ⇒ 这条参数说的不是同一种身份坐标，
                # 拿它去比就是拿两套语义比（本项目反复吃亏的那种形态）。
                continue
            # 身份域**就是**这个参数自己声明的取值域（声明形式 = `values`；记录形式
            # 另外带一份解析好的 `domain`）。两处都给时它们必须逐值相等——那是
            # `action_parameters` 的解析器已经拦下的不变量，这里只按同一份取值域取值。
            domain = spec.get("values", identity.get("domain"))
            if isinstance(domain, (str, bytes)) or not isinstance(domain, Sequence):
                continue
            raw = parameters.get(name)
            try:
                values.append(declared_identity_value(
                    raw, domain=tuple(int(item) for item in domain),
                    outside_value=float(identity.get("outside_value", 0.0))))
            except Exception:  # noqa: BLE001 - 读不出就这一条不给值，绝不猜
                continue
        return tuple(values)

    def _verified_binding_term(
        self, pool: tuple[Mapping[str, Any], ...], action_id: str,
        positive_mass: float,
        action_type: str | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """``(题身份, 动作身份) -> 已验证`` 的**有界**打分项（只在该路径声明时）。

        ``None`` = 该路径未声明：调用方一行都不加（连一个 ``+0.0`` 都没有）。

        否则读那条**闭式**事实（``learning.verified_binding``，唯一实现）：
        ``verified >= 1 且 failed == 0`` ⇒ 绑定（偏好 +1，权重见模块声明）；
        ``failed >= 1`` ⇒ 已被一条真实失败撤回（偏好 −1，负侧按候选自己可达正质量
        有一半上限）。没有题身份声明、或这道题上还没有任何已声明判定 ⇒ 严格 0.0
        （"没有记录" ≠ "中性判定"）。

        记录里带上**建立/撤回这条绑定的耐久证据引用**与回滚计划，因此"凭什么这么
        打分、怎么让它失效"都能从轨迹逐字复算（回滚是读侧闭式规则，不改任何状态）。
        """
        if not self._verified_binding:
            return None
        if self._object_binding_declaration() is not None:
            return self._object_production_binding_term(
                action_id=action_id, positive_mass=positive_mass,
                action_type=action_type, parameters=parameters)
        fact = verified_binding(
            pool, action_id=action_id, problem=self._last_binding_problem)
        term = bounded_binding_term(fact.preference, positive_mass)
        record = fact.to_dict()
        record["positive_mass_before_term"] = float(positive_mass)
        record["preference_weight"] = float(BINDING_PREFERENCE_WEIGHT)
        record["penalty_max_fraction"] = float(BINDING_PENALTY_MAX_FRACTION)
        record["term"] = float(term)
        record["rollback"] = rollback_plan(fact)
        self._last_binding_fact = record
        return {"term": float(term), "record": record}

    def _object_production_binding_term(
        self, *, action_id: str, positive_mass: float,
        action_type: str | None, parameters: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """§AK：``对象身份 -> 她那次被验证的产出`` 的**有界**打分项（**同一个槽**）。

        它**替换**（不是并列）上面那条 (题身份, 动作身份) 事实放进**同一个**
        ``binding["term"]``：分数表达式新增项数 = **0**，权重/上限一个数未改
        （正侧 = ``BINDING_PREFERENCE_WEIGHT × 1.0`` = **+1.0**；负侧 ≤ 可达正质量
        的一半 —— 两条都是模块**已经声明**的常量）。

        匹配是**零容差**的：只有"这条候选会产出的那个符号"与"她在该对象上被验证过的
        那个符号"的身份值**逐位相等**时才有这一项；别的候选拿严格 0.0（**没有**任何
        加分，也没有任何惩罚）。每一条候选的**逐分量**记录（含它加在哪一份质量上、
        加之前的值、回滚计划）都进 `self._last_binding_records` ⇒ 逐周期可复算。
        """
        fact = self._last_object_binding_fact
        if fact is None:  # pragma: no cover - 声明了对象级路径就一定有这条事实
            return None
        declared = self._declared_production_values(
            "" if action_type is None else str(action_type),
            {} if not isinstance(parameters, Mapping) else parameters)
        matched = object_production_matches(fact, declared)
        term = (bounded_binding_term(fact.preference, positive_mass)
                if matched else 0.0)
        record = fact.to_dict()
        record["action_id"] = action_id
        record["object_binding_key"] = (None if self._last_object_binding_key is None
                                        else dict(self._last_object_binding_key))
        record["candidate_produced_values"] = [float(value) for value in declared]
        record["candidate_matches_bound_production"] = bool(matched)
        record["positive_mass_before_term"] = float(positive_mass)
        record["preference_weight"] = float(BINDING_PREFERENCE_WEIGHT)
        record["penalty_max_fraction"] = float(BINDING_PENALTY_MAX_FRACTION)
        record["term"] = float(term)
        record["rollback"] = rollback_plan(fact)
        self._last_binding_fact = record
        return {"term": float(term), "record": record}

    def _consequence_fatigue_floor(
            self, consequence: Mapping[str, Any], fatigue_raw: float,
            positive_mass: float = 0.0) -> tuple[float, float]:
        """The persistent bounded negative preference implied by recorded evidence.

        Returns ``(effective_fatigue, floor)``, both in the score unit of the
        existing fatigue term.  While this exact identity has recorded
        transitions and none of them was independently verified, the score the
        candidate can still reach is capped strictly below the *structural*
        score floor of every never-tried candidate (its full support
        sub-signal, weight ``w_gap / 3`` -- a never-tried identity necessarily
        has ``support_gap == 1.0``).  Expressed in the fatigue unit the floor is
        ``positive_mass - cap`` clamped into ``[0, positive_mass]``:

        * ``positive_mass`` is the candidate's own reachable positive mass
          (already-gated error reward + disagreement + evidence gap).  The
          recorded fact may lower preference by at most that mass minus the
          cap, so the score is ``min(positive_mass - fatigue_raw, cap)``: never
          above the cap (both properties: strictly behind every never-tried
          candidate, and strictly positive whenever the candidate still has
          positive mass, so it stays selectable and its gate can recover);
        * an identity with no recorded transitions is *unexplored*, not
          ineffective, and one recorded VERIFIED consequence erases the
          preference immediately (floor 0.0).

        The floor is never written into the pair memory (nothing is persisted
        and no revision is churned): it is recomputed from the pool on every
        call, so it follows the evidence, not a stored opinion.
        """
        entries = int(consequence.get("evidence_entries", 0))
        verified = int(consequence.get("verified_entries", 0))
        if entries > 0 and verified == 0:
            cap = (UNVERIFIED_CONSEQUENCE_SCORE_CAP_FRACTION
                   * self._w_gap / 3.0)
            floor = max(0.0, min(float(positive_mass),
                                 float(positive_mass) - cap))
        else:
            floor = 0.0
        effective = min(1.0, max(float(fatigue_raw), floor))
        return effective, floor

    def _note_unversioned_pool(self, pool: tuple[Mapping[str, Any], ...]) -> None:
        unversioned = [
            entry for entry in pool
            if isinstance(entry, Mapping)
            and entry.get("action") is not None
            and not has_evidence_identity(entry)
        ]
        if unversioned:
            self._note_boundary(
                "evidence-pool-entries-unversioned", "",
                "evidence entries without the exact action identity schema are "
                "not reinterpreted as parameter identities; they contribute no gap")

    def _fatigue(self, action_id: str, target_id: str, tick: int) -> float:
        entry = self._pairs.get(self._pair_key(action_id, target_id))
        if entry is None:
            return 0.0
        last = float(entry["last"])
        if last < 0:
            return 0.0
        effective = max(0.0, float(entry["debt"]) - (tick - last))
        return min(1.0, effective / self._cap)

    def _record_selection(self, action_type: str, parameters: Mapping[str, Any],
                          target_id: str, tick: int) -> None:
        action_id = canonical_action_digest(action_type, parameters)
        key = self._pair_key(action_id, target_id)
        entry = self._pairs.get(key)
        if entry is None:
            entry = {
                "action_id": action_id, "target_id": str(target_id),
                "visits": 0.0, "debt": 0.0, "last": -1.0,
            }
        elif (entry["action_id"] != action_id
              or entry["target_id"] != str(target_id)):
            # Same pair key but different full (action, target) content.
            raise DriveStateError(
                "two different action/target pairs share one pair key; "
                "refusing to merge them")
        last = float(entry["last"])
        effective = max(0.0, float(entry["debt"]) - (tick - last)) if last >= 0 else 0.0
        visits = int(entry["visits"])
        entry["debt"] = min(
            float(self._cap),
            effective + self._growth ** min(visits, FATIGUE_EXPONENT_CAP))
        entry["visits"] = float(visits + 1)
        entry["last"] = float(tick)
        self._pairs[key] = entry
        action_entry = self._action_state(action_type, parameters)
        action_entry["visits"] = float(action_entry["visits"]) + 1.0
        self._dirty_pairs.add(key)
        self._dirty_actions.add(action_id)

    def _action_organ(self) -> Any:
        """The body's action organ, found by declaration - never by a fixed id.

        The drive must not know the name of one device.  Hardcoding
        "desktop_input" silently starved every other body of candidates (an
        organ that is not registered under that exact name yields no actions at
        all, so the drive abstains forever).  The declared modality is the
        contract: an ACTION organ is what the subject can act through.
        """
        try:
            registry = self._coordinator.organ_registry
            for descriptor in registry.snapshot():
                modality = getattr(descriptor, "modality", None)
                name = str(getattr(modality, "value", modality)).upper()
                if name == "ACTION":
                    return descriptor
        except Exception:
            return None
        return None

    # -- action space (from the body's declared capabilities) --------------------
    def attach_phase_observer(
            self, observer: Callable[[str, float], Any] | None) -> None:
        """§R 阶段 1：接上/摘掉只读分相计时回调（缺省 None ⇒ 一行观测都不执行）。

        存在的理由：整体回滚会把 Drive 在恢复后的图上**重建**（`subject_cognition.
        restore_drive_snapshot`），重建出来的实例缺省没有回调 ⇒ 那之后的六个
        `selector.*` span 会静默消失。宿主可以重新接上同一个回调；这里只写一个
        字段，不改变任何选择语义。
        """
        if observer is not None and not callable(observer):
            raise TypeError("phase_observer must be callable or None")
        self._phase_observer = observer

    def _candidates(self) -> tuple[tuple[str, dict[str, Any]], ...]:
        try:
            organ = self._action_organ()
            if organ is None:
                return ()
            capabilities = organ.capabilities
            schema = getattr(organ, "parameter_schema", {})
            scope = getattr(organ, "target_scope", {})
        except Exception:
            return ()
        out: list[tuple[str, dict[str, Any]]] = []
        region = scope.get("region") if isinstance(scope, Mapping) else None
        move_points = MOVE_GRID
        if isinstance(region, (tuple, list)) and len(region) == 4:
            rx, ry, rw, rh = region
            move_points = ((rx + rw // 4, ry + rh // 4), (rx + rw // 2, ry + rh // 2), (rx + 3 * rw // 4, ry + 3 * rh // 4))
        if "move" in capabilities and "move" in schema:
            out.extend(("move", {"x": x, "y": y}) for x, y in move_points)
        if "move_relative" in capabilities and "move_relative" in schema:
            out.extend(("move_relative", {"dx": dx, "dy": dy}) for dx, dy in RELATIVE_MOVES)
        if "click" in capabilities and "click" in schema:
            out.extend(("click", {"button": button}) for button in CLICK_BUTTONS)
        if "button_down" in capabilities and "button_down" in schema:
            out.extend(("button_down", {"button": button}) for button in CLICK_BUTTONS)
        if "button_up" in capabilities and "button_up" in schema:
            out.extend(("button_up", {"button": button}) for button in CLICK_BUTTONS)
        key_schema = schema.get("key", {}) if isinstance(schema, Mapping) else {}
        key_values = tuple(key_schema.get("values", GENERIC_KEY_ALPHABET)) if schema else KEY_ALPHABET
        if "key" in capabilities and (not schema or "key" in schema):
            out.extend(("key", {"key": key}) for key in key_values)
        if "key_down" in capabilities and "key_down" in schema:
            out.extend(("key_down", {"key": key}) for key in key_values)
        if "key_up" in capabilities and "key_up" in schema:
            out.extend(("key_up", {"key": key}) for key in key_values)
        if "scroll" in capabilities and "scroll" in schema:
            out.extend(("scroll", {"amount": amount}) for amount in (-3, 3))
        if "write" in capabilities:
            out.extend(("write", {"text": text}) for text in WRITE_TEXTS)
        out.extend(self._declared_parameter_candidates(capabilities, schema))
        return tuple(out)

    # Capabilities whose parameter space is enumerated above.  A capability the
    # drive has no built-in enumeration for is *not* silently dropped: it is
    # proposed from the body's own declared parameter values (below).
    _BUILT_IN_CAPABILITIES = frozenset({
        "move", "move_relative", "click", "button_down", "button_up",
        "key", "key_down", "key_up", "scroll", "write"})

    # A declared parameter domain is a *declaration*: the drive enumerates it
    # deterministically and never invents a value.  The bound only protects the
    # selection loop from an absurdly large declared cross-product; hitting it
    # is reported as a boundary instead of silently truncating the domain.
    DECLARED_PARAMETER_CANDIDATE_LIMIT = 256

    def _declared_parameter_candidates(
        self, capabilities: Any, schema: Any,
    ) -> tuple[tuple[str, dict[str, Any]], ...]:
        """Candidates read from the body's own parameter declaration.

        The organ declares each capability and, inside its parameter schema,
        the lawful values of each parameter (``values``; ``choices`` is read
        the same way, matching the enum form real bodies already use).  A
        capability whose parameters all declare a non-empty value domain is
        proposed as the declared cross-product; a capability with an
        undeclared/unbounded parameter contributes **no** candidate -- the
        drive never fabricates a value for a parameter the body did not
        declare, and it never reads a parameter *name* it was not given.

        A capability the body declares with an **explicitly empty** parameter
        mapping is a declared *zero-parameter* action: it is proposed exactly
        once, with no parameters at all.  That is the body's own declaration
        ("this action takes no parameters"), not a fabricated value; a
        capability with no schema entry at all still contributes nothing.
        """
        if not isinstance(schema, Mapping):
            return ()
        out: list[tuple[str, dict[str, Any]]] = []
        for capability in capabilities:
            if not isinstance(capability, str) or not capability.strip():
                continue
            if capability in self._BUILT_IN_CAPABILITIES:
                continue
            if capability not in schema:
                continue
            parameters = schema.get(capability)
            if not isinstance(parameters, Mapping):
                continue
            if not parameters:
                out.append((capability, {}))
                continue
            domains: list[tuple[str, tuple[Any, ...]]] = []
            enumerable = True
            for name, spec in parameters.items():
                values = self._declared_parameter_values(spec)
                if not name or values is None or not values:
                    enumerable = False
                    break
                domains.append((str(name), values))
            if not enumerable:
                continue
            combinations: list[dict[str, Any]] = [{}]
            for name, values in domains:
                combinations = [{**combination, name: value}
                                for combination in combinations
                                for value in values]
                if len(combinations) > self.DECLARED_PARAMETER_CANDIDATE_LIMIT:
                    self._note_boundary(
                        "declared-parameter-domain-too-large", capability,
                        "the body declared a parameter cross-product larger "
                        f"than {self.DECLARED_PARAMETER_CANDIDATE_LIMIT} "
                        "candidates; no candidate is fabricated or truncated, "
                        "the capability contributes none")
                    combinations = []
                    break
            out.extend((capability, dict(combination))
                       for combination in combinations)
        return tuple(out)

    @staticmethod
    def _declared_parameter_values(spec: Any) -> tuple[Any, ...] | None:
        """The parameter values the body declared, or ``None`` if it declared none.

        Only explicit, scalar value lists are read: a ``kind``-only declaration
        (an unbounded int/float/string parameter) states no domain, so nothing
        is enumerated for it.
        """
        if not isinstance(spec, Mapping):
            return None
        for key in ("values", "choices"):
            declared = spec.get(key)
            if declared is None:
                continue
            if isinstance(declared, (str, bytes)) or not isinstance(
                    declared, (list, tuple)):
                return None
            values = tuple(declared)
            if any(isinstance(value, (list, tuple, dict, set)) for value in values):
                return None
            return values
        return None

    def _pool(self) -> tuple[Mapping[str, Any], ...]:
        pool = getattr(self._coordinator, "evidence_pool", None)
        return tuple(pool) if pool is not None else ()

    @staticmethod
    def _tie_key(action_type: str, parameters: Mapping[str, Any]) -> str:
        # Strict canonical content; no default=str coercion can merge ties.
        return hashlib.sha256(
            canonical_action_document(action_type, parameters).encode("utf-8")
        ).hexdigest()

    # -- DN drive-node revision chain ---------------------------------------------
    def _live_nodes_with(self, marker: str) -> list[Any]:
        return [n for n in self._graph.nodes
                if marker in n.evidence_refs and n.lifecycle != "RETIRED"]

    def _live_root_node(self) -> Any | None:
        live = self._live_nodes_with(DRIVE_MARKER)
        return max(live, key=lambda n: n.created_revision) if live else None

    @staticmethod
    def _ref_value(refs: tuple[str, ...], prefix: str) -> str | None:
        for ref in refs:
            text = str(ref)
            if text.startswith(prefix):
                return text[len(prefix):]
        return None

    def _root_latent(self) -> list[float]:
        """The version root carries no learnable state, only a schema marker."""
        return [_SCHEMA_MARKER, 0.0, 0.0]

    @staticmethod
    def _action_latent(entry: Mapping[str, Any]) -> list[float]:
        """The real statistics live in the node's latent: [visits, error_ema, 0]."""
        return [float(entry["visits"]), float(entry["error_ema"]), 0.0]

    @staticmethod
    def _pair_latent(entry: Mapping[str, Any]) -> list[float]:
        """[visits, debt, last] for the exact (action identity, target) pair."""
        return [float(entry["visits"]), float(entry["debt"]), float(entry["last"])]

    def _commit_node(self, *, kind: str, marker: str, latent: list[float],
                     refs: tuple[str, ...], previous: str | None) -> str:
        support = (f"drive-schema:{DRIVE_STATE_SCHEMA}",)
        counterexamples = (f"prior:{previous if previous is not None else 'genesis'}",)
        holdouts = (f"fatigue-cap:{self._cap}",)
        node_spec = {
            "node_kind": kind, "latent_state": latent, "scope": DRIVE_SCOPE,
            "layer": DRIVE_LAYER, "timescale": DRIVE_TIMESCALE,
            "evidence_refs": list(refs),
        }
        try:
            if previous is None:
                mutation = self._graph.propose_mutation(
                    "CREATE", payload={"node": dict(node_spec)},
                    evidence_refs=refs, support=support,
                    counterexamples=counterexamples, holdout_markers=holdouts)
            else:
                mutation = self._graph.propose_mutation(
                    "COPY", payload={"source_node": previous,
                                     "node": dict(node_spec)},
                    evidence_refs=refs, support=support,
                    counterexamples=counterexamples, holdout_markers=holdouts)
            self._graph.commit_mutation(mutation)
            if previous is not None:
                retire = self._graph.propose_mutation(
                    "TRANSITION", payload={"node_id": previous,
                                           "lifecycle": "RETIRED"},
                    evidence_refs=refs, support=support,
                    counterexamples=counterexamples, holdout_markers=holdouts)
                self._graph.commit_mutation(retire)
        except (ValidationError, ValueError) as exc:
            raise DriveError(f"drive state revision rejected: {exc}") from exc
        live = max(self._live_nodes_with(marker), key=lambda n: n.created_revision)
        return live.node_id

    def _ensure_root(self) -> str:
        if self._root_node_id is not None:
            return self._root_node_id
        node = self._live_root_node()
        if node is not None:
            self._root_node_id = node.node_id
            return node.node_id
        self._root_node_id = self._commit_node(
            kind=NODE_KIND, marker=DRIVE_MARKER, latent=self._root_latent(),
            refs=(DRIVE_MARKER, DRIVE_SCHEMA_REF), previous=None)
        return self._root_node_id

    def _upsert_action_node(self, action_id: str) -> None:
        entry = self._actions[action_id]
        latent = tuple(self._action_latent(entry))
        if self._persisted_action_latent.get(action_id) == latent:
            return
        refs = (
            DRIVE_ACTION_MARKER, DRIVE_SCHEMA_REF,
            f"{DRIVE_ACTION_ID_REF_PREFIX}{action_id}",
            f"{DRIVE_ACTION_TYPE_REF_PREFIX}{entry['action_type']}",
            f"{DRIVE_ACTION_PARAMS_REF_PREFIX}{canonical_action_parameters_json(entry['parameters'])}",
        )
        previous = self._action_nodes.get(action_id)
        node_id = self._commit_node(
            kind=DRIVE_ACTION_NODE_KIND, marker=DRIVE_ACTION_MARKER,
            latent=list(latent), refs=refs, previous=previous)
        self._action_nodes[action_id] = node_id
        self._persisted_action_latent[action_id] = latent

    def _upsert_pair_node(self, key: str) -> None:
        entry = self._pairs[key]
        latent = tuple(self._pair_latent(entry))
        if self._persisted_pair_latent.get(key) == latent:
            return
        refs = (
            DRIVE_PAIR_MARKER, DRIVE_SCHEMA_REF,
            f"{DRIVE_PAIR_KEY_REF_PREFIX}{key}",
            f"{DRIVE_PAIR_ACTION_REF_PREFIX}{entry['action_id']}",
            f"{DRIVE_PAIR_TARGET_REF_PREFIX}{entry['target_id']}",
        )
        previous = self._pair_nodes.get(key)
        node_id = self._commit_node(
            kind=DRIVE_PAIR_NODE_KIND, marker=DRIVE_PAIR_MARKER,
            latent=list(latent), refs=refs, previous=previous)
        self._pair_nodes[key] = node_id
        self._persisted_pair_latent[key] = latent

    @staticmethod
    def _require_single_schema_ref(node: Any) -> None:
        count = sum(1 for ref in node.evidence_refs if ref == DRIVE_SCHEMA_REF)
        if count != 1:
            raise DriveStateError(
                "every drive state node must carry exactly one schema version")

    @staticmethod
    def _require_nonneg_int(value: Any, name: str) -> int:
        number = float(value)
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            raise DriveStateError(f"{name} must be a non-negative integer")
        return int(number)

    @staticmethod
    def _require_range(value: Any, name: str, low: float, high: float) -> float:
        number = float(value)
        if not math.isfinite(number) or number < low or number > high:
            raise DriveStateError(f"{name} must be within [{low}, {high}]")
        return number

    def _restore(self) -> None:
        roots = self._live_nodes_with(DRIVE_MARKER)
        if len(roots) > 1:
            raise DriveStateError("multiple live drive state roots exist")
        root = max(roots, key=lambda n: n.created_revision) if roots else None
        if root is None:
            # No version root.  Any identity node without it is an unreadable
            # revision; fail closed rather than guess.
            if self._live_nodes_with(DRIVE_ACTION_MARKER) or \
                    self._live_nodes_with(DRIVE_PAIR_MARKER):
                raise DriveStateError(
                    "drive identity nodes exist without their version root")
            return
        if DRIVE_SCHEMA_REF not in root.evidence_refs:
            if len(root.latent_state) == LEGACY_STATE_WIDTH:
                raise DriveLegacyStateError(
                    "legacy 800-value hash-bucket drive state cannot be upgraded "
                    "losslessly to parameter identities; refusing to reinterpret "
                    "or rewrite the original revision")
            raise DriveStateError(
                "drive state root carries no parameter-identity schema version")
        self._require_single_schema_ref(root)
        if len(root.latent_state) != _LATENT_WIDTH:
            raise DriveStateError(
                "drive state root latent width does not match the v2 schema")
        if (float(root.latent_state[0]) != _SCHEMA_MARKER
                or float(root.latent_state[1]) != 0.0
                or float(root.latent_state[2]) != 0.0):
            raise DriveStateError("drive state root marker/reserved values are invalid")
        self._root_node_id = root.node_id

        actions: dict[str, dict[str, Any]] = {}
        for node in self._live_nodes_with(DRIVE_ACTION_MARKER):
            self._require_single_schema_ref(node)
            if len(node.latent_state) != _LATENT_WIDTH:
                raise DriveStateError("drive action node latent width is invalid")
            action_id = self._ref_value(node.evidence_refs, DRIVE_ACTION_ID_REF_PREFIX)
            action_type = self._ref_value(node.evidence_refs, DRIVE_ACTION_TYPE_REF_PREFIX)
            params_json = self._ref_value(node.evidence_refs, DRIVE_ACTION_PARAMS_REF_PREFIX)
            if not action_id or action_type is None or params_json is None:
                raise DriveStateError("drive action node lacks its canonical identity")
            try:
                stored_parameters = json.loads(params_json)
            except json.JSONDecodeError as exc:
                raise DriveStateError(
                    "drive action node parameters are not valid JSON") from exc
            if not isinstance(stored_parameters, Mapping):
                raise DriveStateError("drive action node parameters are not a mapping")
            canonical = canonical_parameters(stored_parameters)
            # Full canonical content re-verification: the exact canonical
            # parameters must recompute the declared identity.  This is content
            # equality, not a claim about hash injectivity.
            if canonical_action_parameters_json(canonical) != params_json:
                raise DriveStateError(
                    "drive action node parameters are not in canonical form")
            if canonical_action_digest(action_type, canonical) != action_id:
                raise DriveStateError(
                    "drive action node identity does not match its parameters")
            if action_id in actions:
                raise DriveStateError("duplicate live drive action identity")
            visits = self._require_nonneg_int(
                node.latent_state[0], "drive action visits")
            error_ema = self._require_range(
                node.latent_state[1], "drive action error_ema", 0.0, float("inf"))
            if float(node.latent_state[2]) != 0.0:
                raise DriveStateError("drive action node reserved value must be zero")
            actions[action_id] = {
                "action_type": action_type,
                "parameters": canonical,
                "visits": float(visits),
                "error_ema": float(error_ema),
            }
            self._action_nodes[action_id] = node.node_id
            self._persisted_action_latent[action_id] = tuple(node.latent_state)

        pairs: dict[str, dict[str, Any]] = {}
        for node in self._live_nodes_with(DRIVE_PAIR_MARKER):
            self._require_single_schema_ref(node)
            if len(node.latent_state) != _LATENT_WIDTH:
                raise DriveStateError("drive pair node latent width is invalid")
            key = self._ref_value(node.evidence_refs, DRIVE_PAIR_KEY_REF_PREFIX)
            action_id = self._ref_value(node.evidence_refs, DRIVE_PAIR_ACTION_REF_PREFIX)
            target_id = self._ref_value(node.evidence_refs, DRIVE_PAIR_TARGET_REF_PREFIX)
            if not key or not action_id or target_id is None:
                raise DriveStateError("drive pair node lacks its canonical identity")
            if action_id not in actions:
                raise DriveStateError(
                    "drive pair node references an unknown action identity")
            if self._pair_key(action_id, target_id) != key:
                raise DriveStateError("drive pair key does not match its content")
            if key in pairs:
                raise DriveStateError("duplicate live drive pair identity")
            visits = self._require_nonneg_int(
                node.latent_state[0], "drive pair visits")
            debt = self._require_range(
                node.latent_state[1], "drive pair debt", 0.0, float(self._cap))
            last = float(node.latent_state[2])
            if not math.isfinite(last) or last < -1.0 or not last.is_integer():
                raise DriveStateError(
                    "drive pair last must be an integer >= -1")
            pairs[key] = {
                "action_id": action_id, "target_id": target_id,
                "visits": float(visits), "debt": float(debt), "last": last,
            }
            self._pair_nodes[key] = node.node_id
            self._persisted_pair_latent[key] = tuple(node.latent_state)

        self._actions = actions
        self._pairs = pairs

    def persist(self) -> str:
        """Append this selection/outcome's changed statistics to the topology.

        Only identities whose latent actually changed are rewritten (COPY +
        RETIRE); unchanged identities are left alone.  The version root is
        created on first use and never rewritten.
        """
        self._ensure_root()
        for action_id in sorted(self._dirty_actions):
            self._upsert_action_node(action_id)
        for key in sorted(self._dirty_pairs):
            self._upsert_pair_node(key)
        self._dirty_actions.clear()
        self._dirty_pairs.clear()
        if self._save_topology is not None:
            self._save_topology()
        assert self._root_node_id is not None
        return self._root_node_id

    def persist_selection(self) -> str | None:
        """Durably publish selection statistics **without** an outcome.

        A selected action that was refused before dispatch, whose dispatch was
        rejected, or that produced no observed transition has **no measured
        consequence**.  Only the statistics the drive already recorded at
        selection time (exact-identity visits and fatigue debt) are published;
        no error EMA, episode, reward, or learning credit is created here.  A
        never-outcome identity therefore keeps ``error_ema == 0.0`` ("no error
        measured yet"), never a fabricated success.

        Returns ``None`` when nothing is dirty (e.g. the outcome path already
        persisted), otherwise the live version-root node id.
        """
        if not self._dirty_actions and not self._dirty_pairs:
            return None
        return self.persist()


def _json_deep_copy(value: Any) -> Any:
    """Independent JSON-safe copy (tuples become lists); None stays None.

    Used by the read-only trace accessor so a consumer can never mutate the
    trace's own nested report, and every traced value is a plain JSON value.
    """
    if value is None:
        return None
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def _memory_decision_record(decision: Any) -> dict[str, Any] | None:
    """JSON-safe read-only view of a governed-memory decision (or None)."""
    if decision is None:
        return None
    record: dict[str, Any] = {}
    for name in ("chosen_action", "status", "reason", "confidence", "score"):
        value = getattr(decision, name, None)
        if isinstance(value, (bool, int, float, str)) or value is None:
            record[name] = value
        elif value is not None:
            enum_value = getattr(value, "value", None)
            record[name] = enum_value if isinstance(enum_value, str) else str(value)
    if not record:
        record["representation"] = type(decision).__name__
    return record


__all__ = [
    "CLICK_BUTTONS",
    "DISAGREEMENT_SCALE_BAND",
    "DISAGREEMENT_SCALE_SCHEMA",
    "DRIVE_ACTION_MARKER",
    "DRIVE_MARKER",
    "DRIVE_PAIR_MARKER",
    "DRIVE_SCHEMA_REF",
    "DRIVE_STATE_SCHEMA",
    "DriveError",
    "DriveLegacyStateError",
    "DriveSelector",
    "DriveStateError",
    "GENERIC_KEY_ALPHABET",
    "KEY_ALPHABET",
    "LEGACY_STATE_WIDTH",
    "MOVE_GRID",
    "RELATIVE_MOVES",
    "SUPPORT_GAP_PARTIAL",
    "SUPPORT_GAP_SAMPLES",
    "UNVERIFIED_CONSEQUENCE_SCORE_CAP_FRACTION",
    "WRITE_TEXTS",
    "action_digest_of",
    "canonical_action_digest",
]
