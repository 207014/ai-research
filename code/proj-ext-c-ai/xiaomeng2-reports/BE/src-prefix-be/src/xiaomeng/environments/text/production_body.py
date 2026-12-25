# -*- coding: utf-8 -*-
"""文字流环境适配器：真实外部文本流进、符号产出出、独立数学判定。

**它证明什么（本步）**

主体核心（`xiaomeng.runtime.production`）一行环境特化都不加，就能运行一条
**非视觉**的感觉/行动通道：观察是真实外部文字流的原始码位窗口，动作是把符号
追加进声明的汇聚处，后果由本环境自己的算术验证器独立判定。适配器通过与其他
环境完全相同的通用约定登记自己（`register_environment_adapter`）。

**契约对应关系（谁提供什么）**

============================  ==================================================
观察                          本文件 + `stream.py`：只读源 → 完整码位窗口（原始符号流）
观察编码                      `encoding.py`（声明）+ `runtime/observation_encoding.py`（登记/校验）
动作                          `dispatch_intent` → `sink.py`：append-only 符号产出
独立验证                      `math_verifier.py`（本环境的规则，自己做算术）
来源声明                      `descriptor.observation_source`：外部真实源 = ``external``
                              （真实外部来源、非仿真，但**不是**物理表面，因此绝不
                              冒充 ``physical``；验收地位与 ``physical`` 同级），
                              夹具/合成源 = ``synthetic``（合成根在权威验收里失败闭合）
============================  ==================================================

**主体侧没有任何解析**：它只看到"规范动作串 + 参数（码位）+ 独立验证结论"。
算式解析、规范答案、对错判定全部在本包内。
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Iterable, Mapping

from xiaomeng.continuous.action_lifecycle import ActionLifecycleManager
from xiaomeng.continuous.continuous_controller import ContinuousController
from xiaomeng.continuous.continuous_contracts import TrackingStatus
from xiaomeng.core.declared_identity import (
    DECLARED_IDENTITY_COORDINATE_NAME,
    DECLARED_IDENTITY_DOMAIN_SOURCE,
    DECLARED_IDENTITY_FORMULA_EXPRESSION,
    DECLARED_IDENTITY_FORMULA_ID,
    DECLARED_IDENTITY_FORMULA_IDS,
    DECLARED_IDENTITY_MISSING_RULE,
    require_declared_identity_formula,
)
from xiaomeng.core.environment_adapter import ActionIntent, TransitionEvidence
from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence
from xiaomeng.environments.text.encoding import (
    CODE_POINT_SCALE,
    TEXT_ENCODING_ID,
    TEXT_ENCODING_IDS,
    TEXT_PAYLOAD_KIND,
    TEXT_PAYLOAD_LABEL,
    TEXT_SELF_OBSERVATION_ENCODING_ID,
    TEXT_SELF_OBSERVATION_ABSENT_CODE,
    TEXT_SELF_OBSERVATION_PAYLOAD_KIND,
    TEXT_SELF_OBSERVATION_PAYLOAD_LABEL,
    TEXT_SELF_OBSERVATION_VERDICT_CODES,
    TEXT_SQUASHED_ENCODING_ID,
    TEXT_SITUATION_NO_STATEMENT,
    TEXT_SITUATION_STATEMENT_PENDING,
    TEXT_STATEMENT_FRAME_ENCODING_ID,
    TEXT_STATEMENT_FRAME_PAYLOAD_KIND,
    TEXT_STATEMENT_FRAME_TOTAL_ROWS,
    TEXT_TIMELINE_FRAME_ENCODING_ID,
    TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION,
    TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION,
    TEXT_TIMELINE_FRAME_PAYLOAD_KIND,
    TEXT_TIMELINE_FRAME_TOTAL_ROWS,
    TEXT_OBJECT_EXTENT_DIMENSION,
    TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID,
    TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND,
    TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS,
    TEXT_SYMBOL_IDENTITY_ENCODING_ID,
    TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE,
    TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND,
    TEXT_SYMBOL_IDENTITY_TOTAL_ROWS,
    TEXT_DECLARED_SYMBOLS,
    TEXT_DECLARED_SYMBOL_CODE_POINTS,
    build_declaration,
    code_point_dimension_names,
    object_extent_frame_text_observation_encoder,
    pack_code_points,
    pack_object_extent_frame_payload,
    pack_self_observed_payload,
    pack_statement_frame_payload,
    pack_symbol_identity_payload,
    pack_timeline_frame_payload,
    self_observed_payload_rows,
    self_observed_text_observation_encoder,
    squashed_text_observation_encoder,
    statement_frame_text_observation_encoder,
    symbol_identity_text_observation_encoder,
    symbol_identity_value,
    text_observation_encoder,
    timeline_frame_text_observation_encoder,
)
from xiaomeng.environments.text.math_verifier import (
    DEFAULT_OPERAND_DIGIT_LIMIT,
    DEFAULT_OPERATORS,
    MATH_VERIFIER_ID,
    MathIndependentVerifier,
    MathProblem,
    verifier_declaration,
)
from xiaomeng.environments.text.chain_task import (
    ChainTaskDeclaration,
    ChainTaskError,
    ChainTaskScanner,
    MathChainTask,
    chain_task_declaration,
    resolve_chain_declaration,
    task_index,
)
from xiaomeng.core.target_identity import SOURCE_SEGMENT_SCOPE
from xiaomeng.learning.consequence_conditioning import (
    DECLARED_CONDITIONING_MECHANISMS,
    DECLARED_SITUATION_AGGREGATIONS,
    DECLARED_SITUATION_FACT_SOURCES,
    SITUATION_AGGREGATION_BY_TARGET_PENDING,
    SITUATION_AGGREGATION_PENDING_ONLY,
    SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2,
    SITUATION_FACT_SOURCE_DISPATCH_DECLARATION,
    mechanism_declaration,
    situation_aggregation_declaration,
    situation_fact_source_declaration,
)
from xiaomeng.learning.verified_binding import (
    problem_identity_for_statement,
)
from xiaomeng.learning.goal_matching import (
    DECLARED_GOAL_MATCHING_MECHANISMS,
    GOAL_MATCH_ABSENT_NO_OBSERVATION_WINDOW,
    GOAL_MATCH_ABSENT_NO_STATEMENT,
    GOAL_MATCH_ABSENT_NOT_ENOUGH_SYMBOLS,
    GOAL_MATCH_ABSENT_SEGMENT_OUTSIDE_WINDOW,
    GOAL_MATCH_ABSENT_STATEMENT_AFTER_WINDOW,
    GOAL_MATCH_ABSENT_STATEMENT_BEFORE_WINDOW,
    GOAL_SEGMENT_INSTANCE_SCHEMA,
    GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT,
    GoalMatchingDeclaration,
    goal_matching_declaration,
)
from xiaomeng.environments.text.segments import (
    SegmentManifest,
    load_segment_manifest,
)
from xiaomeng.environments.text.sink import SymbolSink
from xiaomeng.environments.text.stream import (
    TextStreamReader,
    TextStreamSpec,
    TextWindow,
)
from xiaomeng.runtime.body_boundary import (
    OBSERVATION_SOURCES,
    BodyDescriptor,
    BodyTransition,
    OrganSpec,
)
from xiaomeng.runtime.environment_registry import (
    AdapterRegistration,
    register_environment_adapter,
)
from xiaomeng.runtime.observation_encoding import (
    observation_world_payload,
    register_observation_encoder,
)

TEXT_ENVIRONMENT_ID = "text-stream"
TEXT_ENVIRONMENT_VERSION = "text-stream-v1"
TEXT_DEFAULT_TITLE = "XiaoMeng Text Stream"

# 动作域：产出符号（把参数声明的码位追加进汇聚处）。规范串即动作类型。
EMIT_ACTION_TYPE = "emit_symbol"
# 第二个**可声明开启**的动作：不产出（"现在不答"）。
#
# 为什么需要它（实测，不是猜的）：本通道原先只有一个动作，主体因此**无法表达
# "现在不答"**——真机 ``data/real-identity-1``（真实教材流、300 周期）里 299 条
# episode 有 176 条（58.9%）的失败理由是"派发时没有一道完整语句当前成立"，
# 而它在散文区也照样必须发一个符号。于是"什么时候该答"无论如何都学不到。
#
# 缺省**不声明**（动作域与今天逐位相同）：只有显式声明 ``abstain_action: "hold"``
# 的运行才多出这个动作。
HOLD_ACTION_TYPE = "hold"
# 已声明的弃答动作取值域（唯一一个；未知取值一律失败闭合）。
DECLARED_ABSTAIN_ACTIONS: tuple[str, ...] = (HOLD_ACTION_TYPE,)
# 缺省动作域 = 历史动作域（未声明弃答动作时逐位不变）。
ACTION_DOMAIN: tuple[str, ...] = (EMIT_ACTION_TYPE,)
# 声明了 ``hold`` 之后的动作域（两者都在，顺序即声明顺序）。
DECLARED_ACTION_DOMAIN: tuple[str, ...] = (EMIT_ACTION_TYPE, HOLD_ACTION_TYPE)
_CODE_POINT_PARAMETER = "codepoint"

# 本身体**声明**的产出参数取值域（纯声明，主体侧的驱动只能从这里选）。
# 它是"本环境的验证器能够判定的规范产出形式"的码位集合：十进制数字与负号
# （`math_verifier.py` 的规范答案是十进制字符串）。这不是解答、不是模板，也不是
# 词表：主体仍然要自己探索"哪个/哪些符号"以及顺序，判定永远由环境侧做出。
# 取值域与观察编码的**符号身份通道**读同一份声明（单一实现）：符号身份合同
# （`TEXT_SYMBOL_IDENTITY_ENCODING_ID`）里的"这个码位在声明的产出符号域里排第几"
# 与本侧的动作参数取值域必须是同一份，否则编码会声称一个本环境产不出的符号域。
_DECLARED_EMIT_SYMBOLS = TEXT_DECLARED_SYMBOLS
DECLARED_EMIT_CODE_POINTS: tuple[int, ...] = tuple(
    TEXT_DECLARED_SYMBOL_CODE_POINTS)

# **可声明开启**的动作参数身份坐标（缺省不声明：动作码布局、`action_schema_digest`
# 与全部事件逐字节不变）。声明之后，`emit_symbol` 的 `codepoint` 参数块多一个通道：
# 这个码位在**声明产出符号域**里的身份值（``(域内序号+1)/(域宽+1)``，域外取声明的
# 域外值）。公式与观察侧符号身份通道是**同一份实现**（`core/declared_identity.py`），
# 取值域就是这个参数自己声明的取值域（`DECLARED_EMIT_CODE_POINTS`，单一来源）。
#
# 为什么它是**声明**而不是缺省：它改的是动作编码合同（会改 `action_schema_digest`），
# 因此必须新建数据根；不声明的运行必须与今天逐字节相同（旧根照旧能开）。
DECLARED_ACTION_IDENTITY_COORDINATE = DECLARED_IDENTITY_FORMULA_ID
DECLARED_ACTION_IDENTITY_COORDINATES: tuple[str, ...] = tuple(
    DECLARED_IDENTITY_FORMULA_IDS)

# 本身体对自己动作安全类别的声明（唯一入口的 live 授权链读取它，不替身体猜）：
# 产出符号只往声明的 append-only 汇聚处追加一行，既不修改既有字节、也不触碰
# 任何外部状态，因此声明为最低档 P1 / LOW / reversible。
# 不产出（``hold``）连汇聚处都不写：它同样是"不改任何状态"的最低档动作。声明了
# 它才在策略里多出这一条（未声明时策略与今天逐位相同）。
_ACTION_SAFETY_POLICY: dict[str, dict[str, object]] = {
    EMIT_ACTION_TYPE: {
        "permission_level": "P1",
        "max_permission_level": "P1",
        "reversible": True,
        "risk_level": "LOW",
        "max_risk_level": "LOW",
    },
    "default": {
        "permission_level": "P1",
        "max_permission_level": "P1",
        "reversible": True,
        "risk_level": "LOW",
        "max_risk_level": "LOW",
    },
}
_HOLD_SAFETY_DECLARATION: dict[str, object] = {
    "permission_level": "P1",
    "max_permission_level": "P1",
    "reversible": True,
    "risk_level": "LOW",
    "max_risk_level": "LOW",
}


def _action_safety_policy(
    *, abstain_action: str | None = None,
) -> dict[str, dict[str, object]]:
    """声明的动作安全策略（未声明弃答动作时与模块常量逐位相同）。"""
    if abstain_action is None:
        return {name: dict(entry) for name, entry in _ACTION_SAFETY_POLICY.items()}
    policy: dict[str, dict[str, object]] = {}
    for name, entry in _ACTION_SAFETY_POLICY.items():
        policy[name] = dict(entry)
        if name == EMIT_ACTION_TYPE:
            policy[abstain_action] = dict(_HOLD_SAFETY_DECLARATION)
    return policy

_VISION_ORGAN_ID = "text_stream_sense"
_INPUT_ORGAN_ID = "text_symbol_emitter"
_ACTION_KEY_PREFIX = "text-stream"

# 来源声明取值：外部真实产的文本流 / 夹具或合成产出的文本。
PROVENANCE_EXTERNAL = "external"
PROVENANCE_SYNTHETIC = "synthetic"
_PROVENANCES = (PROVENANCE_EXTERNAL, PROVENANCE_SYNTHETIC)

DEFAULT_WINDOW_CODE_POINTS = 16

# 弃答转移的**声明事实码**（写进转移证据 metadata、池条目与运行事实）。
# 它们不是判定：弃答的 ``verification_status`` 恒为 ``INCONCLUSIVE``，本环境绝不
# 把"该等就等"当成成功（没有学分、没有 VERIFIED）。
ABSTENTION_CORRECT = "correct"
ABSTENTION_MISSED = "missed"
DECLARED_ABSTENTION_FACTS: tuple[str, ...] = (
    ABSTENTION_CORRECT, ABSTENTION_MISSED)
# 产出侧的**对称声明事实**（缺省不声明）：一次 ``emit_symbol`` 转移，若派发时刻
# 环境自己记下的事实是"没有一道完整语句当前成立"，则声明
# ``produced_into_void: true``——"对着空气发符号"。
#
# 为什么需要它（上一轮实测的直接后果）：只给"该等就等"加分、不给"对着空气发符号"
# 记账时，真机 ``data/abstain-1`` 上 hold 与最佳 emit 在"无题当前"的情境里**精确
# 打平** 23 次，全部由内容哈希 tie-break 判给 emit——信号链通了，选择却不变。这条
# 声明把同一情境里"发过多少条空符号"变成可核对的负事实，使两侧都有账。
PRODUCED_INTO_VOID_FACT = "produced_into_void"
DECLARED_VOID_FACT_TOKENS: tuple[str, ...] = (PRODUCED_INTO_VOID_FACT,)
# 弃答转移的稳定理由码（可复算；不因时序不同而变）。
ABSTENTION_CORRECT_REASON = (
    "no complete statement from the raw stream was current when the subject "
    "produced nothing; there is nothing the environment may judge (abstention "
    "recorded as correct)")
ABSTENTION_MISSED_REASON = (
    "a complete statement from the raw stream was current when the subject "
    "produced nothing; the environment declares the abstention as missed "
    "(no production, so nothing to judge)")

# 本环境**缺省声明**的观察编码合同：``text-code-point-squashed-v1``。
# 旧合同 ``text-unicode-code-point-v1`` 仍然可用（显式声明 `encoding_contract`），
# 这正是"旧数据根继续用旧编码"的打开方式；两者加上第三条**自观察合同**
# ``text-code-point-squashed-self-observation-v1``（窗口 + 我的产出 + 这次的判定）
# 都是各自独立的合同，一个根只属于其中一个（见 `encoding.py` 与
# `runtime/observation_encoding.py`）。缺省值一字未改：既有根与既有运行照旧。
DEFAULT_ENCODING_CONTRACT = TEXT_SQUASHED_ENCODING_ID

# 本环境可声明的"情境条件化后果"机制（`learning/consequence_conditioning.py`
# 声明的同一条 id）：``"none"`` = 不声明（缺省，旧路径逐位不变）。
DECLARED_CONDITIONING_NONE = "none"

# 本环境**声明目标段**的定位器参数缺省值：``0`` = 当前语句之后第一个属于声明产出
# 符号域的码位（见 `learning/goal_matching.py` 的定位器声明）。
DEFAULT_GOAL_SEGMENT_OFFSET = 0
DEFAULT_GOAL_SEGMENT_LENGTH = 1

# 本环境**可声明**的"当前题"规则（缺省 ``"reading-progress"`` = 今天的行为，逐位
# 不变）：当前题由**阅读进度**推进（读出更晚的语句就取代它，见
# `_promote_problem_locked`），还是**钉住直到被判定**（`pinned-until-judged`）。
#
# 为什么需要第二条（实测，不是猜的）：真机 `data/coupled-prio-1` 的 514 条判定里
# 有 433 道**不同**的题（相邻两条判定绑定同一道题的只有 81 条）——阅读游标每周期
# 前进约 40 个窗口（≈2.5k 码位），"当前题"在每次捕获时就被更晚读出的语句取代。
# 一次产出只写一个符号，因此**两步题在"阅读进度"规则下结构上不可能被答完**：
# 第二个符号会绑到另一道题上。声明式地钉住当前题（只在被判定 VERIFIED/FAILED 后
# 才推进）让两步题成为良定义的任务形态；这条规则只决定"环境把哪道题当成当前题"，
# 不改任何判定规则、权重、门或学分，且**只在显式声明时生效**。
DECLARED_CURRENT_TASK_RULES: tuple[str, ...] = (
    "reading-progress", "pinned-until-judged")
DEFAULT_CURRENT_TASK_RULE = "reading-progress"

# 本环境**可声明**的"判定绑定"规则（缺省 ``"current-at-dispatch"`` = 今天的行为，
# 逐位不变）：一次产出在派发时绑到**派发那一刻的当前题**，还是绑到**这一次选择读到
# 的目标段所属的那道题**（连同那道题成为当前题时记下的汇聚处起点），还是绑到
# **这一次选择所依据的那一帧观察对应的当前题**。
#
# 为什么需要第二条（实测，不是猜的）：在 L0 根 `data/step1-copy-L0-3` 的 628 条
# 真实帧上，阅读游标每周期推进约 130 道题，而**目标段在"选择"时读出、产出在"派发"
# 时绑题** —— 两者之间游标已经前进约 12–52 道题，于是"目标段指向的那道题"与
# "被判定的那道题"在 628/628 帧上都不是同一道（同 problem_id **0/628**，同语句
# 文本 3/628）。主体照着目标段产出**印出来的那个答案**（245/537 = 45.6% 的帧选
# 中目标段那个符号），却按另一道题的答案被判 FAILED ⇒ 目标监督与后果在结构上
# 永远对不上，"看到的内容"因此进不了学习信号。
#
# 为什么还需要第三条（``"observation-problem"``）：第二条**只对"这一次选择声明出了
# 目标段"的帧成立**。L0 验收根 `data/step2-goalbind-L0-3` 的 617 条判定里仍有
# **103 条（16.7%）没有目标段**（全部是 `fewer-declared-symbols-after-statement`
# ——语句后窗口内没有声明符号），这些帧按旧规则回落到"派发时当前题"，于是那 16.7%
# 仍然是"看到的那道题 ≠ 被判的那道题"。第三条把绑定的依据从"有没有目标段"换成
# **"主体做这次选择时所依据的那一帧观察"**：帧与题的对应由身体自己在**服务那一帧
# 时**记下（帧身份 + 那一刻的当前题 + 汇聚处起点），选择读身体（目标段声明）时把
# 那一帧标出来；这一次选择没有读身体时，用**身体最近一次作为转移后观察交给运行时
# 的那一帧**（主体状态就是从那一帧更新的）。两处都取不到、或那一帧上没有完整语句
# 时**如实回落**到"派发时当前题"并记账，绝不猜。
#
# 这两条规则都只决定**哪一道题**跟这次产出绑定：判定规则（环境自己算答案、逐符号
# 比较、VERIFIED/FAILED/INCONCLUSIVE 三个取值）一字未改，权重、门、学分一律不动，
# 且**只在显式声明时生效**（不声明时 `dispatch_intent` 走的还是原来那一行）。
DECLARED_JUDGED_PROBLEM_BINDINGS: tuple[str, ...] = (
    "current-at-dispatch", "goal-segment-problem", "observation-problem")
DEFAULT_JUDGED_PROBLEM_BINDING = "current-at-dispatch"

# 只有这两条规则会在**选择那一刻**把"将要被判定的那道题"钉住（`pinned`，见
# `declared_judged_problem_identity`）：声明"一次暴露即绑定"这条路径时必须选其中
# 之一，否则绑定键根本不可能与判定落进的那道题一致（缺省规则判的是派发那一刻的
# 当前题，选择侧无从而知；`goal-segment-problem` 在这一次没有目标段时同样钉不住）。
# 这是**声明**层面的失败闭合（拒绝启动），不是一条新的门：判定规则、权重、学分
# 一字未动。
PINNED_JUDGED_PROBLEM_BINDINGS: tuple[str, ...] = (
    "goal-segment-problem", "observation-problem")

# ``"observation-problem"`` 用的帧账本上界：身体每服务一帧记一条（帧身份 → 那一帧
# 上的当前题）。一次选择到下一次结算之间服务过的帧数是几十的量级（真机实测约
# 6–7 帧/周期），上界只用于**有界**——查不到就如实回落并记账，绝不用邻近的帧顶替。
OBSERVATION_FRAME_LEDGER_LIMIT = 512

# ``"observation-problem"`` 用的**已判定题身份**账上界（同一把有界尺子）：只用来回答
# "这一帧上的题是否还开着"。帧账本上界 512 帧 ⇒ 同量级的题身份足够（被挤掉的题连
# 帧记录也不在账本里了，不会漏判过期帧）。
JUDGED_PROBLEM_LEDGER_LIMIT = 512

# 选择侧读"这一次将被判定的题"时给出的身份记录（§F/F2）。它是**同一份事实**
# （`_judged_problem_for_production_locked`）的只读视图：题面原文 + 内容摘要
# （唯一实现 `problem_identity_for_statement`）+ 规则与理由码。不含答案、不含算式。
JUDGED_PROBLEM_IDENTITY_SCHEMA = "declared-judged-problem-identity-v1"

# ``"observation-problem"`` 的绑定理由码（闭集；写进判定证据与账目）。
BINDING_BOUND_TO_SELECTION_FRAME = "bound-to-selection-observation-frame"
BINDING_BOUND_TO_SETTLED_FRAME = "bound-to-settled-observation-frame"
BINDING_NO_OBSERVATION_FRAME = "no-observation-frame"
BINDING_NO_PROBLEM_AT_FRAME = "no-problem-at-observation-frame"
# **过期帧**回落（§I 真机实测到的接线缺陷）：选择帧 / 结算帧是在**上一周期**被服务
# 的，那一帧上的题可能已经拿到裁定（VERIFIED/FAILED）并让位；这时这一次产出已经
# 属于**当前题**，绑回一道已经判过的题会让汇聚处产出串跨题累积（一位数答案的题
# 结构上永远判不对：真机 `data/i-dose-L0c-1` 319 条判定全 FAILED、VERIFIED 0）。
# 规则（声明、可复算）：帧上的题**仍在被问**（还没有裁定）⇒ 照旧绑它；已经拿到
# 裁定 ⇒ 如实回落到**派发那一刻的当前题**并记这个理由码（帧事实仍逐字写进证据）。
BINDING_FRAME_PROBLEM_ALREADY_JUDGED = "observation-frame-problem-already-judged"

# 每一条声明规则自己的账目键（facts 里只写这条规则的键：规则不同，账目不同，
# 既有规则的 facts 一个键都不多）。
BINDING_REASON_KEYS_BY_RULE: dict[str, tuple[str, ...]] = {
    "goal-segment-problem": (
        "bound-to-goal-segment-problem", "no-goal-segment-declared",
        "bound-to-current-problem"),
    "observation-problem": (
        BINDING_BOUND_TO_SELECTION_FRAME, BINDING_BOUND_TO_SETTLED_FRAME,
        BINDING_NO_OBSERVATION_FRAME, BINDING_NO_PROBLEM_AT_FRAME,
        BINDING_FRAME_PROBLEM_ALREADY_JUDGED),
}

_ALLOWED_CONFIG_KEYS = frozenset({
    "stream_path", "window_codepoints", "advance_codepoints", "stream_encoding",
    "sink_path", "source_provenance", "tail_codepoints", "operator_set",
    "operand_digit_limit", "encoding_contract", "segments_path",
    "consequence_conditioning", "read_interval_seconds", "abstain_action",
    "into_void_fact", "situation_aggregation", "situation_fact_source",
    "goal_matching", "goal_segment_offset", "goal_segment_length",
    "action_identity_coordinate", "chain_task", "chain_separator",
    "chain_previous_result_token", "current_task_rule",
    "judged_problem_binding",
})

# 声明的阅读节奏缺省值：``0.0`` = 不声明（每一次 capture 都推进源，旧路径逐位
# 不变）。声明成正值时，同一份源两次**推进**之间至少隔这么久：间隔未到的帧不推进
# 游标（返回当前窗口本身），绝不 sleep。
DEFAULT_READ_INTERVAL_SECONDS = 0.0


class TextEnvironmentError(RuntimeError):
    """文字环境的声明/装配不成立：拒绝启动，绝不猜一个能跑起来的配置。"""


@dataclass(frozen=True)
class _TextEnvironmentOptions:
    """本次运行的环境侧声明（纯数据；主体核心从不读取它们的字段）。"""

    stream_spec: TextStreamSpec
    sink_path: str
    provenance: str
    operator_set: tuple[str, ...]
    operand_digit_limit: int
    # 声明的观察编码合同（id 即合同；缺省是新合同，旧合同必须显式声明）。
    encoding_contract: str = DEFAULT_ENCODING_CONTRACT
    # 声明的"情境条件化后果"机制（缺省 ``"none"`` = 不声明 → 旧路径逐位不变）。
    # 声明了它就必须同时声明**情境身份从哪来**（分区清单），否则拒绝启动。
    consequence_conditioning: str = DECLARED_CONDITIONING_NONE
    # 声明的**目标匹配**通道（缺省 ``"none"`` = 不声明 → 旧路径逐位不变）：环境
    # 声明"观察里哪一段算目标"，主体用已有的前向预测与它比一个有界距离。
    # 一次只声明一个：它与 `consequence_conditioning` 互斥（两处都不许含糊）。
    goal_matching: str = DECLARED_CONDITIONING_NONE
    # 目标段定位器的**声明参数**（第几个声明符号、取多长）；只在声明了目标匹配时
    # 有意义，单独给出时拒绝（一份被静默忽略的声明是不允许的）。
    goal_segment_offset: int | None = None
    goal_segment_length: int | None = None
    # 声明的阅读节奏（秒）：同一份源两次推进之间的最小间隔；``0.0`` = 不声明。
    # 它是**声明**，不是睡眠：间隔未到的 capture 不推进游标（见 `capture`）。
    read_interval_seconds: float = DEFAULT_READ_INTERVAL_SECONDS
    # 声明的弃答动作（``None`` = 不声明：动作域与今天逐位相同）。
    abstain_action: str | None = None
    # 声明的产出侧对称事实（``None`` = 不声明：产出证据与今天逐位相同）。
    into_void_fact: str | None = None
    # 声明的情境键聚合方式（``None`` = 不声明 = 今天的行为，逐位不变）。
    situation_aggregation: str | None = None
    # 声明的**情境事实来源**（``None`` = 不声明 = 今天的行为：上一条已结算条目）。
    situation_fact_source: str | None = None
    # 声明的**动作参数身份坐标**（``None`` = 不声明：动作码布局、`action_schema_digest`
    # 与全部事件逐字节不变）。声明之后 ``codepoint`` 参数块多一条"这个码位在声明
    # 产出符号域里的身份"坐标（与观察侧同一公式、同一值域）。
    action_identity_coordinate: str | None = None
    # 声明的**两步链式题**（``None`` = 不声明：题形、描述符 metadata、身体事实、
    # 判定理由与全部事件逐位不变）。声明之后源流里的
    # ``<语句><分隔><记号><运算符><右操作数>`` 整段被识别为一道两步题，由环境自己
    # 独立算出两步的规范答案并按顺序判定主体的产出（见 `chain_task.py`）。
    chain_declaration: ChainTaskDeclaration | None = None
    # 声明的**当前题规则**（``None`` = 不声明 = ``"reading-progress"``，今天的行为
    # 逐位不变）。``"pinned-until-judged"`` 让当前题只在被判定 VERIFIED/FAILED 后
    # 才推进——两步题需要它才可能被答完（见常量处的真机数字）。
    current_task_rule: str = DEFAULT_CURRENT_TASK_RULE
    # 声明的**判定绑定**规则（``None`` = 不声明 = ``"current-at-dispatch"``，今天的
    # 行为逐位不变）。``"goal-segment-problem"`` 把这次产出绑到**这一次选择读到的
    # 目标段所属的那道题**上（见常量处的真机数字：阅读游标在"选择→派发"之间前进
    # 12–52 道题，目标段指向的题与被判定的题 628/628 帧都不是同一道）；
    # ``"observation-problem"`` 把这次产出绑到**主体做这次选择时所依据的那一帧观察
    # 对应的当前题**上（帧与题的对应在服务那一帧时记下；没有目标段的帧同样被接完，
    # 见常量处 103/617 = 16.7% 的真机数字）。
    judged_problem_binding: str = DEFAULT_JUDGED_PROBLEM_BINDING


def _resolve_options(
    *, data_root: Any, environment_config: Any,
) -> _TextEnvironmentOptions:
    """解析并**校验**环境声明；任何缺失/非法/自相矛盾都失败闭合。"""
    config = environment_config if isinstance(environment_config, dict) else {}
    if environment_config is not None and not isinstance(environment_config, dict):
        raise TextEnvironmentError(
            "text environment_config must be a mapping of declared facts")
    unknown = set(config) - _ALLOWED_CONFIG_KEYS
    if unknown:
        raise TextEnvironmentError(
            f"unsupported text environment_config keys: {sorted(unknown)}")
    stream_path = config.get("stream_path")
    if not isinstance(stream_path, str) or not stream_path.strip():
        raise TextEnvironmentError(
            "text environment requires an explicit 'stream_path' declaration "
            "(the real external text source to observe)")
    provenance = config.get("source_provenance")
    if provenance not in _PROVENANCES:
        raise TextEnvironmentError(
            "text environment requires an explicit 'source_provenance' of "
            f"{list(_PROVENANCES)}; a missing or foreign declaration is never "
            "treated as a real external source")
    window = int(config.get("window_codepoints", DEFAULT_WINDOW_CODE_POINTS))
    advance = config.get("advance_codepoints")
    advance = None if advance is None else int(advance)
    encoding = str(config.get("stream_encoding", "utf-8"))
    tail = int(config.get("tail_codepoints", 4096))
    # 可选的分区清单声明：只接受非空路径字符串或 None（形状不对即失败闭合，
    # 绝不当成"没有声明"静默丢掉）。
    segments_path = config.get("segments_path")
    if segments_path is not None and (
            not isinstance(segments_path, str) or not segments_path.strip()):
        raise TextEnvironmentError(
            "segments_path must be a non-empty path string or None; a declared "
            "partition manifest is never silently dropped")
    spec = TextStreamSpec(
        path=str(stream_path), window_codepoints=window,
        advance_codepoints=advance, encoding=encoding, tail_codepoints=tail,
        segments_path=segments_path)
    if data_root is not None:
        import os
        root = os.path.normcase(os.path.abspath(str(data_root)))
        source = os.path.normcase(os.path.abspath(spec.path))
        try:
            inside = os.path.commonpath([root, source]) == root
        except ValueError:  # 不同盘符等 → 不可能包含
            inside = False
        if inside:
            raise TextEnvironmentError(
                "the declared observation source lives inside the run's own data "
                "root; a stream produced by the run itself is not an external "
                "source and must not be declared as one")
    sink_path = config.get("sink_path")
    if sink_path is None:
        if data_root is None:
            raise TextEnvironmentError(
                "text environment requires 'sink_path' when no data_root is given")
        import os
        sink_path = os.path.join(str(data_root), "text_sink", "symbols.jsonl")
    if not isinstance(sink_path, str) or not sink_path.strip():
        raise TextEnvironmentError("sink_path must be a non-empty path")
    import os
    if os.path.normcase(os.path.abspath(str(sink_path))) == os.path.normcase(
            os.path.abspath(spec.path)):
        raise TextEnvironmentError(
            "the action sink cannot be the observation source: the source is "
            "read-only and the sink is append-only; they must be different files")
    operators = config.get("operator_set", DEFAULT_OPERATORS)
    if isinstance(operators, (list, tuple)) and operators:
        operator_set = tuple(str(item) for item in operators)
    else:
        raise TextEnvironmentError("operator_set must be a non-empty sequence")
    operand_digit_limit = int(config.get(
        "operand_digit_limit", DEFAULT_OPERAND_DIGIT_LIMIT))
    # 观察编码合同必须**显式声明**成一个已声明的 id（缺省给新合同）：未知 id /
    # 非字符串 / 空串一律失败闭合——绝不静默回退到另一个合同的编码。
    contract = config.get("encoding_contract", DEFAULT_ENCODING_CONTRACT)
    if not isinstance(contract, str) or contract not in TEXT_ENCODING_IDS:
        raise TextEnvironmentError(
            f"encoding_contract must be one of {list(TEXT_ENCODING_IDS)} "
            f"(got {contract!r}); an unknown contract never falls back to another "
            "contract's encoding")
    return _TextEnvironmentOptions(
        stream_spec=spec, sink_path=str(sink_path), provenance=str(provenance),
        operator_set=operator_set, operand_digit_limit=operand_digit_limit,
        encoding_contract=contract,
        consequence_conditioning=_resolve_conditioning(
            config, segments_path=segments_path),
        read_interval_seconds=_resolve_read_interval(config),
        abstain_action=_resolve_abstain_action(config),
        into_void_fact=_resolve_into_void_fact(config),
        situation_aggregation=_resolve_situation_aggregation(
            config,
            conditioning=config.get(
                "consequence_conditioning", DECLARED_CONDITIONING_NONE)),
        situation_fact_source=_resolve_situation_fact_source(
            config,
            conditioning=config.get(
                "consequence_conditioning", DECLARED_CONDITIONING_NONE),
            aggregation=config.get(
                "situation_aggregation", DECLARED_CONDITIONING_NONE)),
        goal_matching=_resolve_goal_matching_mechanism(config, contract=contract),
        goal_segment_offset=_resolve_goal_segment_offset(config),
        goal_segment_length=_resolve_goal_segment_length(config),
        action_identity_coordinate=_resolve_action_identity_coordinate(config),
        chain_declaration=_resolve_chain_task(
            config, operators=operator_set,
            operand_digit_limit=operand_digit_limit),
        current_task_rule=_resolve_current_task_rule(config),
        judged_problem_binding=_resolve_judged_problem_binding(config))


def _resolve_action_identity_coordinate(config: dict) -> str | None:
    """校验"动作参数身份坐标"声明：缺省 ``None`` = 不声明（旧路径逐位不变）。

    - 不给这个键（或给 ``None``）→ 不声明：动作码布局、`action_schema_digest`、
      描述符、boot、轨迹与全部事件逐字节与今天相同；
    - 给已声明的公式 id → 声明 ``codepoint`` 参数块里那条身份坐标（公式与观察侧
      符号身份通道是同一份实现，值域就是这个参数自己声明的取值域）；
    - 任何其它取值（非字符串、空串、未知 id）**失败闭合**——绝不静默回退成
      "没有声明"，也绝不换一条公式。
    """
    declared = config.get("action_identity_coordinate")
    if declared is None:
        return None
    if not isinstance(declared, str) or not declared.strip() \
            or declared not in DECLARED_ACTION_IDENTITY_COORDINATES:
        raise TextEnvironmentError(
            "action_identity_coordinate must be one of "
            f"{list(DECLARED_ACTION_IDENTITY_COORDINATES)} (got {declared!r}); an "
            "unknown identity formula never falls back to another one, and a "
            "declared-but-empty value is not read as 'not declared'")
    return require_declared_identity_formula(declared)


def _resolve_chain_task(
    config: dict, *, operators: tuple[str, ...], operand_digit_limit: int,
) -> ChainTaskDeclaration | None:
    """校验"两步链式题"声明：缺省**不声明**（题形与今天逐位不变）。

    - 不给这个键（或给 ``None``/``"none"``）→ 不声明：源流里的链式记号**不是**
      一道题（它与今天一样不被本环境的语句规则识别），描述符 metadata、身体事实、
      判定理由与全部事件逐字节与改动前相同；
    - 给已声明的机制 id → 声明这条题形；**必须同时**声明分隔符与"上一个结果"
      记号（半份声明一律拒绝，绝不用缺省补全），且两者都必须是单字符、不与数字/
      运算符/空白/小数点冲突、互不相同（见 `chain_task.py` 的记号校验）；
    - 任何其它取值（非字符串、空串、未知机制）**失败闭合**——绝不静默当成
      "没有声明"，也绝不换一条题形。
    """
    declared = config.get("chain_task")
    if declared is None or declared == DECLARED_CONDITIONING_NONE:
        if config.get("chain_separator") is not None \
                or config.get("chain_previous_result_token") is not None:
            raise TextEnvironmentError(
                "chain_separator / chain_previous_result_token are the declared "
                "chain-task form's markers; declaring them without the mechanism "
                "is refused instead of being silently ignored")
        return None
    if not isinstance(declared, str) or not declared.strip():
        raise TextEnvironmentError(
            "chain_task must be a declared mechanism id or "
            f"{DECLARED_CONDITIONING_NONE!r} (got {declared!r}); a malformed "
            "declaration never falls back to 'not declared'")
    try:
        return resolve_chain_declaration(
            mechanism=declared,
            separator=config.get("chain_separator"),
            previous_result_token=config.get("chain_previous_result_token"),
            operators=operators, operand_digit_limit=operand_digit_limit)
    except ChainTaskError as exc:
        raise TextEnvironmentError(
            f"the declared chain-task form is refused: {exc}") from exc


def _resolve_current_task_rule(config: dict) -> str:
    """校验"当前题规则"声明：缺省**不声明** = ``"reading-progress"``（今天的行为）。

    - 不给这个键（或给 ``None``）→ 不声明：当前题由阅读进度推进（逐位不变）；
    - 给已声明的取值 → 声明这条规则（``"reading-progress"`` 显式写出来与缺省同义；
      ``"pinned-until-judged"`` 只在当前题被判定后推进）；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**。
    """
    declared = config.get("current_task_rule")
    if declared is None:
        return DEFAULT_CURRENT_TASK_RULE
    if not isinstance(declared, str) or declared not in DECLARED_CURRENT_TASK_RULES:
        raise TextEnvironmentError(
            f"current_task_rule must be one of "
            f"{list(DECLARED_CURRENT_TASK_RULES)} (got {declared!r}); an unknown "
            "rule is refused instead of being ignored")
    return declared


def _resolve_judged_problem_binding(config: dict) -> str:
    """校验"判定绑定"声明：缺省**不声明** = ``"current-at-dispatch"``（逐位不变）。

    - 不给这个键（或给 ``None``）→ 不声明：产出绑到派发那一刻的当前题；
    - ``"current-at-dispatch"`` 显式写出来与缺省同义；
    - ``"goal-segment-problem"``：产出绑到**这一次选择读到的目标段所属的那道题**
      （连同它成为当前题时记下的汇聚处起点），于是目标段指向的题与被判定的题
      是同一道；
    - ``"observation-problem"``：产出绑到**主体做这次选择时所依据的那一帧观察
      对应的当前题**——选择读过身体（目标段声明）时是那一读时刻的观察帧；这一次
      选择没有读身体时是身体最近一次作为转移后观察交出去的那一帧（主体状态就是
      从它更新的）。两处都取不到、或那一帧上没有完整语句时如实回落并记账；
      那一帧上的题**已经拿到裁定**时同样如实回落并记
      ``observation-frame-problem-already-judged``（过期帧，产出已属于当前题）；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**。
    """
    declared = config.get("judged_problem_binding")
    if declared is None:
        return DEFAULT_JUDGED_PROBLEM_BINDING
    if not isinstance(declared, str) \
            or declared not in DECLARED_JUDGED_PROBLEM_BINDINGS:
        raise TextEnvironmentError(
            f"judged_problem_binding must be one of "
            f"{list(DECLARED_JUDGED_PROBLEM_BINDINGS)} (got {declared!r}); an "
            "unknown binding is refused instead of being ignored")
    return declared


def _resolve_goal_segment_offset(config: dict) -> int | None:
    """目标段定位器的声明参数（缺省 ``None`` = 不声明 = 定位器自己的缺省）。"""
    declared = config.get("goal_segment_offset")
    if declared is None:
        return None
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
        raise TextEnvironmentError(
            "goal_segment_offset must be a non-negative integer (a declared "
            f"constant, got {declared!r}); an illegal locator parameter is "
            "refused instead of being clamped")
    return int(declared)


def _resolve_goal_segment_length(config: dict) -> int | None:
    """目标段长度的声明参数（缺省 ``None`` = 不声明 = 定位器自己的缺省）。"""
    declared = config.get("goal_segment_length")
    if declared is None:
        return None
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise TextEnvironmentError(
            "goal_segment_length must be a positive integer (a declared "
            f"constant, got {declared!r}); an illegal locator parameter is "
            "refused instead of being clamped")
    return int(declared)


def _resolve_goal_matching_mechanism(config: dict, *, contract: str) -> str:
    """校验"目标匹配"机制声明：缺省 ``"none"`` = 不声明（旧路径逐位不变）。

    - 不给这个键（或给 ``None``/``"none"``）→ 不声明：描述符 metadata、身体事实、
      轨迹与事件里连这个键都不出现，旧路径逐位不变；
    - 给已声明的机制 id → 声明这条通道；它**一次只声明一个**：与
      ``consequence_conditioning``（v1/v2）在同一份配置里同时声明时拒绝启动；
    - 声明的观察编码合同必须真的带那条"我自己的产出显示在哪一维"的声明通道
      （由编码声明本身给出，不是写死的合同名）：合同里没有这一维时无法兑现这份
      声明，拒绝启动而不是空跑；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**。
    """
    declared = config.get("goal_matching", DECLARED_CONDITIONING_NONE)
    if declared is None:
        declared = DECLARED_CONDITIONING_NONE
    if not isinstance(declared, str) \
            or declared not in DECLARED_GOAL_MATCHING_MECHANISMS:
        raise TextEnvironmentError(
            f"goal_matching must be one of "
            f"{list(DECLARED_GOAL_MATCHING_MECHANISMS)} (got {declared!r}); an "
            "unknown mechanism id never falls back to another mechanism")
    if declared == DECLARED_CONDITIONING_NONE:
        if config.get("goal_segment_offset") is not None \
                or config.get("goal_segment_length") is not None:
            raise TextEnvironmentError(
                "goal_segment_offset / goal_segment_length are the declared "
                "goal-matching locator's parameters; declaring them without the "
                "mechanism is refused instead of being silently ignored")
        return DECLARED_CONDITIONING_NONE
    conditioning = config.get("consequence_conditioning",
                              DECLARED_CONDITIONING_NONE)
    if conditioning != DECLARED_CONDITIONING_NONE:
        raise TextEnvironmentError(
            "the goal-matching channel and the consequence-conditioning mechanism "
            f"are two declared mechanisms; exactly one may be declared per run "
            f"(got goal_matching={declared!r} and "
            f"consequence_conditioning={conditioning!r})")
    declaration = build_declaration(window_codepoints=1, contract=contract)
    predicted = _declared_production_identity_dimension(declaration)
    if predicted is None:
        raise TextEnvironmentError(
            f"goal_matching declares that the goal segment is compared with the "
            f"observation dimension that carries the subject's own production, "
            f"but the declared encoding contract {contract!r} does not declare "
            "such a dimension; the declaration cannot be honoured and is refused")
    return declared


def _declared_production_identity_dimension(declaration: Any) -> str | None:
    """观察编码声明里"我最近一次产出显示在哪一维"，或 ``None``。

    只读编码声明自己的字段（``parameters.self_dimensions`` 里带符号身份的那一
    条），不写死任何合同名：没有这条声明通道的合同就是无法兑现目标匹配。
    """
    parameters = getattr(declaration, "parameters", None)
    declared = (parameters.get("self_dimensions")
                if isinstance(parameters, Mapping) else None)
    if declared is None:
        return None
    identity = [str(item) for item in declared
                if str(item).endswith("_symbol_identity")
                and "produced" in str(item)]
    if len(identity) != 1:
        return None
    return identity[0]


def declared_goal_distance_scale(
    *, declared_symbols: str = TEXT_DECLARED_SYMBOLS,
) -> float:
    """两个**声明产出符号**身份值之间的最大间距（声明的归一尺度，唯一实现）。

    ``n`` 个声明符号的身份值是 ``1/(n+1) … n/(n+1)``，因此间距最大是
    ``(n-1)/(n+1)``。距离除以它再截到 ``[0, 1]``：相邻符号相隔 ``1/(n-1)`` 个
    归一单位，最远的一对恰为 1。它是声明域的纯函数，不含任何数据统计量。
    """
    width = len(str(declared_symbols))
    if width < 2:
        raise TextEnvironmentError(
            "the declared production-symbol domain needs at least two symbols so "
            "that the declared distance scale is positive")
    return (width - 1) / float(width + 1)


def _build_goal_matching_declaration(
    mechanism: str, *,
    encoding_declaration: Any,
    segment_offset: int | None,
    segment_length: int | None,
) -> GoalMatchingDeclaration:
    """构造本环境的目标匹配声明（全部字段来自**声明**，没有写死的位置/符号）。"""
    predicted = _declared_production_identity_dimension(encoding_declaration)
    if predicted is None:  # pragma: no cover - 解析器已拒绝过
        raise TextEnvironmentError(
            "the declared encoding contract carries no production-identity "
            "dimension, so the goal-matching declaration cannot be honoured")
    return goal_matching_declaration(
        mechanism,
        segment_locator=GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT,
        segment_offset=(DEFAULT_GOAL_SEGMENT_OFFSET
                        if segment_offset is None else segment_offset),
        segment_length=(DEFAULT_GOAL_SEGMENT_LENGTH
                        if segment_length is None else segment_length),
        predicted_dimensions=(predicted,),
        distance_scale=declared_goal_distance_scale(),
        value_range=tuple(encoding_declaration.value_range))


def _resolve_situation_aggregation(config: dict, *, conditioning: Any) -> str | None:
    """校验"情境键聚合"声明：缺省**不声明**（键形与今天逐位相同）。

    - 不给这个键（或给 ``None``）→ 不声明：情境键仍是
      ``"<target_id>|pending=<0|1>"``（v2）或原样目标身份（v1），逐位不变；
    - 给一个已声明的取值（``pending-with-target`` / ``pending-only``）→ 声明键怎么
      拼；``pending-only`` 下键**不带段身份**，只留身体声明的"有没有题当前成立"，
      于是同一次运行里所有"无题"的选择落进同一个情境键、记录才开始累积；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**；
    - **只在声明了 v2** 时有意义：v1（或没声明机制）下声明聚合一律拒绝——聚合是
      那条机制的情境键的一部分，静默忽略一份声明是不允许的。
    """
    declared = config.get("situation_aggregation")
    if declared is None:
        return None
    if not isinstance(declared, str) or declared not in DECLARED_SITUATION_AGGREGATIONS:
        raise TextEnvironmentError(
            f"situation_aggregation must be one of "
            f"{list(DECLARED_SITUATION_AGGREGATIONS)} (got {declared!r}); an "
            "unknown aggregation is refused instead of being ignored")
    if conditioning != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        raise TextEnvironmentError(
            f"situation_aggregation {declared!r} belongs to "
            f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; declaring it "
            f"with conditioning {conditioning!r} is refused instead of being "
            "silently ignored")
    return declared


def _resolve_situation_fact_source(
    config: dict, *, conditioning: Any, aggregation: Any,
) -> str | None:
    """校验"情境事实来源"声明：缺省**不声明**（选择侧与今天逐位相同）。

    - 不给这个键（或给 ``None``）→ 不声明：选择侧读的是**上一条已结算证据条目**声明的
      处境（今天的行为，逐位不变）；
    - ``settled-entry`` → 与缺省同义（显式写出来的一种声明）；
    - ``dispatch-time-declaration`` → 选择侧读**身体此刻自己声明**的那份事实
      （``self_observation.situation.statement_pending``，与池条目的 ``situation_facts``
      同源），并把同一份捕获写进这一周期的池条目——"选择用的键 == 记录落进的键"；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**；
    - **只在声明了 v2 时有意义**，且派发时刻来源只能与 ``pending-only`` 聚合一起声明
      （那份事实里没有分区身份）——两处不符一律拒绝，绝不静默忽略一份声明。
    """
    declared = config.get("situation_fact_source")
    if declared is None:
        return None
    if not isinstance(declared, str)             or declared not in DECLARED_SITUATION_FACT_SOURCES:
        raise TextEnvironmentError(
            f"situation_fact_source must be one of "
            f"{list(DECLARED_SITUATION_FACT_SOURCES)} (got {declared!r}); an "
            "unknown source is refused instead of being ignored")
    if conditioning != SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2:
        raise TextEnvironmentError(
            f"situation_fact_source {declared!r} belongs to "
            f"{SITUATION_CONDITIONED_CONSEQUENCE_MECHANISM_V2!r}; declaring it "
            f"with conditioning {conditioning!r} is refused instead of being "
            "silently ignored")
    if declared == SITUATION_FACT_SOURCE_DISPATCH_DECLARATION             and aggregation != SITUATION_AGGREGATION_PENDING_ONLY:
        raise TextEnvironmentError(
            "situation_fact_source 'dispatch-time-declaration' carries no "
            "partition identity, so it requires situation_aggregation "
            f"{SITUATION_AGGREGATION_PENDING_ONLY!r} (got {aggregation!r}); a "
            "mixed declaration is refused")
    return declared


def _resolve_into_void_fact(config: dict) -> str | None:
    """校验产出侧对称事实的声明：缺省**不声明**（产出证据与今天逐位相同）。

    - 不给这个键（或给 ``None``）→ 不声明：产出转移的 metadata、计数与池条目
      逐位与改动前相同；
    - 给一个已声明的取值（目前只有 ``"produced_into_void"``）→ 声明这条事实：
      每次 ``emit_symbol`` 转移都按**派发时刻**自己记下的事实声明
      ``produced_into_void: true|false``（那一刻是否没有一道完整语句当前成立）；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**：绝不静默当成
      "没有声明"，也绝不回退到另一条事实。
    """
    declared = config.get("into_void_fact")
    if declared is None:
        return None
    if not isinstance(declared, str) or declared not in DECLARED_VOID_FACT_TOKENS:
        raise TextEnvironmentError(
            f"into_void_fact must be one of {list(DECLARED_VOID_FACT_TOKENS)} "
            f"(got {declared!r}); an undeclared produced-into-void fact is "
            "refused instead of being ignored or replaced by another fact")
    return declared


def _resolve_abstain_action(config: dict) -> str | None:
    """校验"弃答动作"声明：缺省**不声明**（动作域与今天逐位相同）。

    - 不给这个键（或给 ``None``）→ 不声明：动作域、参数声明、描述符 metadata、
      事实与事件逐位与改动前相同；
    - 给一个已声明的取值（目前只有 ``"hold"``）→ 声明第二个动作：它**绝不**往
      append-only 汇聚处追加任何字节，只按环境自己记下的派发时刻事实产生一条
      恒为 ``INCONCLUSIVE`` 的弃答转移（该等就等 / 有题却什么都没写）；
    - 任何其它取值（非字符串、空串、未知名字）**失败闭合**：绝不静默当成
      "没有声明"，也绝不回退到另一个动作。
    """
    declared = config.get("abstain_action")
    if declared is None:
        return None
    if not isinstance(declared, str) or declared not in DECLARED_ABSTAIN_ACTIONS:
        raise TextEnvironmentError(
            f"abstain_action must be one of {list(DECLARED_ABSTAIN_ACTIONS)} "
            f"(got {declared!r}); an undeclared abstention action is refused "
            "instead of being ignored or replaced by another action")
    return declared


def _resolve_conditioning(
    config: dict, *, segments_path: str | None,
) -> str:
    """校验"情境条件化后果"声明（缺少情境身份时**拒绝启动**，绝不空跑）。

    声明这条机制等于声明"后果按情境条件化"，而情境身份在本通道来自**声明的
    分区清单**（逐观察携带的 ``source-segment`` 身份）。没有清单时这条机制没有
    可用的情境轴，因此失败闭合而不是接受一份空声明。
    """
    declared = config.get("consequence_conditioning", DECLARED_CONDITIONING_NONE)
    if not isinstance(declared, str) \
            or declared not in DECLARED_CONDITIONING_MECHANISMS:
        raise TextEnvironmentError(
            f"consequence_conditioning must be one of "
            f"{list(DECLARED_CONDITIONING_MECHANISMS)} (got {declared!r}); an "
            "unknown mechanism id never falls back to another mechanism")
    if declared == DECLARED_CONDITIONING_NONE:
        return DECLARED_CONDITIONING_NONE
    if segments_path is None:
        raise TextEnvironmentError(
            "consequence_conditioning declares that consequences are conditioned "
            "on the reading situation, but no situation identity is declared: "
            "'segments_path' (the declared source-partition manifest) is required "
            "so every observation carries its own declared situation identity. "
            "A conditioning declaration without a situation axis is refused")
    return declared


def _resolve_read_interval(config: dict) -> float:
    """校验"阅读节奏"声明：浮点秒；缺省 ``0.0`` = 不声明（旧路径逐位不变）。

    - 非数字（字符串 / 布尔 / 其它对象）**拒绝**；NaN / Inf **拒绝**；负值**拒绝**；
    - ``0.0`` 与"不给这个键"同义：不声明节奏，每一次 capture 都推进源。

    声明只描述**这份只读源的阅读节奏**（同一份源两次推进之间的最小间隔）；它不改
    任何判定规则、不产生任何新的观察内容，也不让身体睡死线程——间隔未到的帧如实
    返回当前窗口本身（见 :meth:`TextStreamBody.capture`）。
    """
    declared = config.get("read_interval_seconds", DEFAULT_READ_INTERVAL_SECONDS)
    if isinstance(declared, bool) or not isinstance(declared, (int, float)):
        raise TextEnvironmentError(
            "read_interval_seconds must be a finite number of seconds "
            f"(got {type(declared).__name__}); a non-numeric cadence is refused "
            "instead of being silently ignored")
    seconds = float(declared)
    if not math.isfinite(seconds) or seconds < 0.0:
        raise TextEnvironmentError(
            "read_interval_seconds must be finite and non-negative "
            f"(got {declared!r}); a negative or non-finite cadence is refused")
    return seconds


def observation_source_for(provenance: str) -> str:
    """来源声明映射：外部真实源 = ``external``；夹具/合成源 = ``synthetic``。

    ``external`` 是"真实外部来源、非仿真，但**不是**物理表面采集"：真实外部
    文本流不是屏幕像素，所以它绝不冒充 ``physical``；它与 ``physical`` 在权威
    验收里同级（非合成即可通过），而 ``synthetic`` 永远失败闭合。
    """
    if provenance == PROVENANCE_EXTERNAL:
        return "external"
    if provenance == PROVENANCE_SYNTHETIC:
        return "synthetic"
    raise TextEnvironmentError(
        f"unknown source provenance {provenance!r}; refusing to label a stream "
        "whose origin is not declared")


# --------------------------------------------------------------------------
# 本环境自己的感觉器官：按声明节奏采样本环境的观察（通用观察器契约）
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TextFrameSample:
    frame_id: str
    mono_ns: int
    pixels: Any
    visual_ref: str
    capture_latency_ns: int = 0
    sequence: Any = None
    # 载荷声明逐字来自被采样的帧：主体层重打包成耐久证据时照抄，绝不重新标签。
    payload_kind: str = TEXT_PAYLOAD_KIND
    payload_label: str = TEXT_PAYLOAD_LABEL
    # 帧自己携带的**声明目标身份**（声明了分区清单时是这一段的分区身份；未声明
    # 时是空串）。逐字照抄，绝不在观察器里重新推导。
    target_id: str = ""


@dataclass(frozen=True)
class TextMotionEstimate:
    frame_id: str
    previous_frame_id: str | None
    changed_fraction: float
    centroid_px: tuple[float, float] | None
    displacement_px: tuple[float, float] | None
    velocity_px_per_s: tuple[float, float] | None
    trajectory_px: tuple[tuple[float, float], ...]
    confidence: float
    source_frame_ids: tuple[str, ...]
    status: TrackingStatus


@dataclass(frozen=True)
class TextObserverStats:
    target_hz: float
    actual_hz: float
    frame_count: int
    dropped_frames: int
    last_error: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_hz": self.target_hz, "actual_hz": self.actual_hz,
            "frame_count": self.frame_count, "dropped_frames": self.dropped_frames,
            "last_error": self.last_error,
        }


class TextStreamObserver:
    """以声明频率真实采样文字观察，并给出通用变化量（几何量留空）。

    ``world_rows`` 逐字取自本通道**声明的**载荷布局（``None`` = 整份载荷就是
    世界，旧合同的行为逐位不变）：变化量只按世界那一部分算，主体自己的产出行
    不会被当成"世界变了"。
    """

    def __init__(self, capture: Callable[[], FramePacket], *,
                 target_hz: float = 60.0, buffer_size: int = 8,
                 world_rows: int | None = None) -> None:
        if world_rows is not None and (
                isinstance(world_rows, bool) or not isinstance(world_rows, int)
                or world_rows < 1):
            raise TextEnvironmentError(
                "world_rows must be a positive integer or None")
        self._capture = capture
        self._target_hz = float(target_hz)
        self._world_rows = world_rows
        self._buffer: deque[tuple[TextFrameSample, TextMotionEstimate]] = deque(
            maxlen=max(3, int(buffer_size)))
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames = 0
        self._started_at = 0.0
        self._last_error: str | None = None
        self._previous_payload: Any = None
        self._previous_sample: TextFrameSample | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._run, name="text-stream-observer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def latest(self):
        with self._lock:
            return self._buffer[-1] if self._buffer else None

    def latest_capture(self) -> FramePacket | None:
        with self._lock:
            if not self._buffer:
                return None
            sample = self._buffer[-1][0]
        return FramePacket.from_frozen_pixels(
            frame_id=sample.frame_id, mono_ns=sample.mono_ns,
            pixels=sample.pixels, source="text-stream-observer",
            color_order=sample.payload_label, payload_kind=sample.payload_kind,
            target_id=sample.target_id, sequence=sample.sequence)

    def recent(self, limit: int | None = None, **_: Any):
        with self._lock:
            items = tuple(self._buffer)
        return items if limit is None else items[-int(limit):]

    def stats(self) -> TextObserverStats:
        with self._lock:
            frames = self._frames
        elapsed = max(1e-9, time.monotonic() - self._started_at) \
            if self._started_at else 1e-9
        return TextObserverStats(
            target_hz=self._target_hz,
            actual_hz=frames / elapsed if self._started_at else 0.0,
            frame_count=frames, dropped_frames=0, last_error=self._last_error)

    def _run(self) -> None:
        period = 1.0 / max(1.0, self._target_hz)
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                packet = self._capture()
            except Exception as exc:  # noqa: BLE001 - 如实记录，不伪造帧
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                self._stop.wait(period)
                continue
            latency_ns = int((time.monotonic() - started) * 1_000_000_000)
            sample = TextFrameSample(
                frame_id=packet.frame_id, mono_ns=packet.mono_ns,
                pixels=packet.pixels, visual_ref=packet.evidence_ref,
                capture_latency_ns=latency_ns,
                sequence=getattr(packet, "sequence", None),
                payload_kind=str(getattr(packet, "payload_kind", TEXT_PAYLOAD_KIND)),
                payload_label=str(getattr(packet, "color_order", TEXT_PAYLOAD_LABEL)),
                # 声明目标身份逐字来自被采样帧（未声明时为空串）。
                target_id=str(getattr(packet, "target_id", "") or ""))
            with self._lock:
                estimate = self._estimate_locked(sample)
                self._buffer.append((sample, estimate))
                self._frames += 1
                self._previous_sample = sample
                self._previous_payload = sample.pixels
            remaining = period - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)

    def _world(self, payload: Any) -> Any:
        """载荷里世界那一部分（按声明切片；唯一实现见 `observation_encoding`）。"""
        return observation_world_payload(payload, world_rows=self._world_rows)

    def _estimate_locked(self, sample: TextFrameSample) -> TextMotionEstimate:
        previous = self._previous_sample
        if previous is None or self._previous_payload is None \
                or self._previous_payload.shape != sample.pixels.shape:
            return TextMotionEstimate(
                frame_id=sample.frame_id, previous_frame_id=None,
                changed_fraction=1.0, centroid_px=None, displacement_px=None,
                velocity_px_per_s=None, trajectory_px=(), confidence=0.0,
                source_frame_ids=(sample.frame_id,), status=TrackingStatus.PARTIAL)
        if self._previous_payload.shape != sample.pixels.shape:
            changed = 1.0
        else:
            before = self._world(self._previous_payload)
            after = self._world(sample.pixels)
            changed = float((before != after).sum()) / float(before.size)
        status = TrackingStatus.TRACKED if changed > 0.0 else TrackingStatus.PARTIAL
        return TextMotionEstimate(
            frame_id=sample.frame_id, previous_frame_id=previous.frame_id,
            changed_fraction=changed, centroid_px=None, displacement_px=None,
            velocity_px_per_s=None, trajectory_px=(),
            confidence=1.0 if changed > 0.0 else 0.0,
            source_frame_ids=(previous.frame_id, sample.frame_id), status=status)


def frame_observer_factory(capture: Any, *, target_hz: float = 60.0,
                           buffer_size: int = 8, world_rows: int | None = None,
                           **_: Any) -> TextStreamObserver:
    """本通道的观察器实现；``world_rows`` 逐字来自本次运行的编码声明。

    未声明自观察通道的合同（旧合同）不传它 ⇒ 观察器行为与改动前逐位相同。
    """
    return TextStreamObserver(capture, target_hz=target_hz,
                              buffer_size=buffer_size, world_rows=world_rows)


# --------------------------------------------------------------------------
# 环境身体
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _PendingEmit:
    """一次已接受的产出（符号已 append 进汇聚处，等待因果转移结算）。"""

    action_id: str
    code_point: int
    sink_index: int
    problem: "MathProblem | None"
    sink_start_index: int
    dispatched_mono_ns: int
    dispatched_sequence: "FrameSequence | None"


@dataclass(frozen=True)
class _IssuedTransition:
    """身体发出的转移记录：之后的验证必须能绑回到它。"""

    action_id: str
    code_point: int
    sink_index: int
    problem: "MathProblem | None"
    sink_start_index: int
    dispatched_mono_ns: int
    dispatched_sequence: "FrameSequence | None"

    @property
    def produced_into_void(self) -> bool:
        """派发时刻**没有**一道完整语句当前成立 = 这次产出发给了空气。

        这是派发时刻记下的事实本身（``problem is None``），不是任何推断：与
        弃答侧的 ``statement_pending`` 是同一条事实的对称读法。
        """
        return self.problem is None


@dataclass(frozen=True)
class _PendingHold:
    """一次已接受的**不产出**（弃答）：什么都没写，等待因果转移结算。

    它记下的全部是**派发时刻环境自己看到的事实**：那一刻是否有一道完整语句
    当前成立（以及那道语句自己的身份、当时汇聚处已有多少条记录）。判定
    （"该等就等" / "有题却什么都没写"）由这些事实决定，不由主体侧的任何推断决定。
    """

    action_id: str
    statement_pending: bool
    problem_id: "str | None"
    problem_statement: "str | None"
    problem_sink_start_index: int
    sink_records_at_dispatch: int
    dispatched_mono_ns: int
    dispatched_sequence: "FrameSequence | None"

    @property
    def abstention(self) -> str:
        """声明的弃答事实码：``ABSTENTION_CORRECT`` / ``ABSTENTION_MISSED``。"""
        return (ABSTENTION_MISSED if self.statement_pending
                else ABSTENTION_CORRECT)


@dataclass(frozen=True)
class _IssuedHold:
    """身体发出的弃答转移记录：之后的验证必须能绑回到它。"""

    action_id: str
    statement_pending: bool
    problem_id: "str | None"
    problem_statement: "str | None"
    problem_sink_start_index: int
    sink_records_at_dispatch: int
    dispatched_mono_ns: int
    dispatched_sequence: "FrameSequence | None"

    @property
    def abstention(self) -> str:
        return (ABSTENTION_MISSED if self.statement_pending
                else ABSTENTION_CORRECT)


class TextStreamBody:
    """文字环境身体：只读源进、append-only 产出出、算术独立判定。"""

    title = TEXT_DEFAULT_TITLE
    headless_surface = True
    # 本环境自己的采集后端标签（写进耐久 boot 事实）：观察来自只读文字源，
    # 绝不是渲染器、也不是任何屏幕采集后端。
    capture_backend = "read-only-text-source"
    action_domain = ACTION_DOMAIN

    def __init__(
        self,
        *,
        stream_spec: TextStreamSpec,
        sink_path: str,
        verifier: MathIndependentVerifier,
        window_codepoints: int = DEFAULT_WINDOW_CODE_POINTS,
        code_point_scale: int = CODE_POINT_SCALE,
        encoding_contract: str = DEFAULT_ENCODING_CONTRACT,
        consequence_conditioning: str = DECLARED_CONDITIONING_NONE,
        observation_source: str = "synthetic",
        motion_period_seconds: float = 1.0 / 60.0,
        problem_queue_limit: int = 64,
        read_interval_seconds: float = DEFAULT_READ_INTERVAL_SECONDS,
        abstain_action: str | None = None,
        into_void_fact: str | None = None,
        situation_aggregation: str | None = None,
        situation_fact_source: str | None = None,
        goal_matching: str = DECLARED_CONDITIONING_NONE,
        goal_segment_offset: int | None = None,
        goal_segment_length: int | None = None,
        action_identity_coordinate: str | None = None,
        chain_task: str = DECLARED_CONDITIONING_NONE,
        chain_separator: str | None = None,
        chain_previous_result_token: str | None = None,
        current_task_rule: str | None = None,
        judged_problem_binding: str | None = None,
    ) -> None:
        if not isinstance(stream_spec, TextStreamSpec):
            raise TypeError("stream_spec must be a TextStreamSpec")
        if not isinstance(verifier, MathIndependentVerifier):
            raise TypeError("verifier must be a MathIndependentVerifier")
        if observation_source not in OBSERVATION_SOURCES:
            raise TextEnvironmentError(
                "observation_source must be one of "
                f"{list(OBSERVATION_SOURCES)} (a stream whose origin is not "
                "declared is never labeled)")
        if not 0.0 < float(motion_period_seconds):
            raise TextEnvironmentError("motion_period_seconds must be positive")
        # 阅读节奏：与配置解析同一条校验（非数字 / 负数 / 非有限值一律拒绝），
        # 直接构造身体时同样失败闭合，绝不带着一份非法节奏运行。
        read_interval_seconds = _resolve_read_interval(
            {"read_interval_seconds": read_interval_seconds})
        # 弃答动作：与配置解析同一条校验（未知取值一律拒绝）。未声明时动作域、
        # 参数声明、事实与全部判定逐位与改动前相同。
        self.abstain_action = _resolve_abstain_action(
            {"abstain_action": abstain_action})
        # 产出侧对称事实：与配置解析同一条校验。未声明时产出转移的证据元数据、
        # 计数与池条目逐位与改动前相同。
        self.into_void_fact = _resolve_into_void_fact(
            {"into_void_fact": into_void_fact})
        # 本身体声明的动作域（实例级）：未声明弃答动作时就是历史动作域。
        self.action_domain = (
            ACTION_DOMAIN if self.abstain_action is None
            else (*ACTION_DOMAIN, self.abstain_action))
        if not isinstance(encoding_contract, str) \
                or encoding_contract not in TEXT_ENCODING_IDS:
            raise TextEnvironmentError(
                f"encoding_contract must be one of {list(TEXT_ENCODING_IDS)}; an "
                "unknown contract never falls back to another contract's encoding")
        self.stream_spec = stream_spec
        self.observation_source = observation_source
        self.encoding_contract = str(encoding_contract)
        # 声明的"情境条件化后果"机制（缺省不声明）。声明它就必须同时声明情境身份
        # （分区清单）；这里再失败闭合一次，绝不带着一份空声明运行。
        self.consequence_conditioning = _resolve_conditioning(
            {"consequence_conditioning": consequence_conditioning},
            segments_path=stream_spec.segments_path)
        # 声明的情境键聚合（缺省不声明：键形与今天逐位相同）；它只在声明了 v2 时
        # 有意义，因此必须在机制声明解析**之后**解析（同一条校验）。
        self.situation_aggregation = _resolve_situation_aggregation(
            {"situation_aggregation": situation_aggregation},
            conditioning=self.consequence_conditioning)
        # 声明的情境事实来源（缺省不声明：选择侧读上一条已结算条目）。
        self.situation_fact_source = _resolve_situation_fact_source(
            {"situation_fact_source": situation_fact_source},
            conditioning=self.consequence_conditioning,
            aggregation=(self.situation_aggregation
                         or SITUATION_AGGREGATION_BY_TARGET_PENDING))
        # **可选**的声明分区清单：给了就现在校验（源摘要逐字节一致 + 段恰好铺满
        # 整条流），任何不自洽都在这里失败闭合——绝不带着一份没验过的边界启动。
        self.segment_manifest: SegmentManifest | None = (
            None if stream_spec.segments_path is None
            else load_segment_manifest(
                path=stream_spec.segments_path, stream_path=stream_spec.path,
                encoding=stream_spec.encoding))
        self.motion_period_ns = int(float(motion_period_seconds) * 1_000_000_000)
        self.encoding_declaration = build_declaration(
            window_codepoints=window_codepoints,
            contract=self.encoding_contract, scale=code_point_scale)
        # 声明的**目标匹配**通道（缺省不声明：描述符、事实、轨迹与事件逐位不变）。
        # 它必须与声明的观察编码自洽："我自己的产出显示在哪一维"由编码声明给出；
        # 编码里没有这条通道时无法兑现这份声明，直接拒绝启动。
        self.goal_matching = _resolve_goal_matching_mechanism(
            {"goal_matching": goal_matching,
             "goal_segment_offset": goal_segment_offset,
             "goal_segment_length": goal_segment_length,
             "consequence_conditioning": self.consequence_conditioning},
            contract=self.encoding_contract)
        # 目标段定位器的**声明参数**与目标匹配声明的其余字段（只有声明了机制时
        # 才存在；未声明时是 None，且身体从不读它们）。
        self.goal_matching_declaration: GoalMatchingDeclaration | None = (
            None if self.goal_matching == DECLARED_CONDITIONING_NONE
            else _build_goal_matching_declaration(
                self.goal_matching, encoding_declaration=self.encoding_declaration,
                segment_offset=goal_segment_offset,
                segment_length=goal_segment_length))
        # 声明的**动作参数身份坐标**（缺省不声明：动作码布局、`action_schema_digest`
        # 与全部事件逐字节不变）。身体侧只把它**声明出来**（描述符 metadata 与输入
        # 器官的参数 schema 都带这一条），主体层按同一份声明建动作码；身体自己
        # 不编码、不读动作码，也不因此多出任何判定。
        self.action_identity_coordinate = _resolve_action_identity_coordinate(
            {"action_identity_coordinate": action_identity_coordinate})
        # 声明的**两步链式题**（缺省不声明：题形、事实、判定理由与全部事件逐位
        # 不变）。声明之后本环境用链式扫描器识别源流里的两步题，并用环境自己的
        # 两步算术判定（见 `chain_task.py`）。未声明时 `_chain_scanner` 是 None，
        # 下面所有分支都走既有路径。
        self.chain_declaration: ChainTaskDeclaration | None = (
            _resolve_chain_task(
                {"chain_task": chain_task,
                 "chain_separator": chain_separator,
                 "chain_previous_result_token": chain_previous_result_token},
                operators=tuple(verifier.operators),
                operand_digit_limit=verifier.operand_digit_limit))
        self.chain_scanner: ChainTaskScanner | None = (
            None if self.chain_declaration is None
            else ChainTaskScanner(verifier, self.chain_declaration))
        self.chain_task_record: dict[str, Any] | None = (
            None if self.chain_declaration is None
            else chain_task_declaration(
                mechanism=self.chain_declaration.mechanism,
                separator=self.chain_declaration.separator,
                previous_result_token=(
                    self.chain_declaration.previous_result_token),
                operators=self.chain_declaration.operators,
                operand_digit_limit=self.chain_declaration.operand_digit_limit))
        # 声明的**当前题规则**（缺省 = reading-progress，今天的行为逐位不变）。
        self.current_task_rule = _resolve_current_task_rule(
            {"current_task_rule": current_task_rule})
        # 声明的**判定绑定**规则（缺省 = current-at-dispatch，今天的行为逐位不变）。
        # 声明 ``"goal-segment-problem"`` 之后，`dispatch_intent` 把这次产出绑到
        # 目标段所属的那道题上；声明 ``"observation-problem"`` 之后绑到**这次选择
        # 所依据的那一帧观察**对应的当前题上；未声明时下面这些字段永远不被读，
        # 派发路径逐位不变。
        self.judged_problem_binding = _resolve_judged_problem_binding(
            {"judged_problem_binding": judged_problem_binding})
        # 目标段所属的那道题（连同它成为当前题时记下的汇聚处起点），只在声明了
        # 判定绑定时才被写下；未声明时恒为 None，派发路径一行都不读。
        self._goal_segment_problem: tuple[Any, int] | None = None
        # ``"observation-problem"`` 的**帧账本**：每服务一帧记一条
        # （帧身份 → 那一帧上的当前题 + 汇聚处起点）。只在声明了这条规则时才写、
        # 才有界；未声明时是空 dict / 空 deque，捕获路径一行都不多。
        self._observation_frame_ledger: dict[str, dict[str, Any]] = {}
        self._observation_frame_order: deque[str] = deque()
        # 这一次选择读身体时标出的那一帧（连同那一帧上的当前题）；派发时消费一次。
        self._selection_observation: dict[str, Any] | None = None
        # 身体最近一次作为**转移后观察**交出去的那一帧（主体状态就是从它更新的）
        # 与那一帧上的当前题；只在声明了这条规则时写。
        self._settled_observation: dict[str, Any] | None = None
        # ``"observation-problem"`` 的**已判定题身份**账（有界 set + 顺序 deque）：
        # 判断"这一帧上的题是否还开着"（见 BINDING_FRAME_PROBLEM_ALREADY_JUDGED）。
        # 只在声明这条规则时才写；未声明时是空 set / 空 deque，一个字都不多。
        self._judged_problem_ids: set[str] = set()
        self._judged_problem_order: deque[str] = deque()
        self._judged_binding_counts = {
            "bound-to-goal-segment-problem": 0,
            "bound-to-current-problem": 0,
            "no-goal-segment-declared": 0,
            BINDING_BOUND_TO_SELECTION_FRAME: 0,
            BINDING_BOUND_TO_SETTLED_FRAME: 0,
            BINDING_NO_OBSERVATION_FRAME: 0,
            BINDING_NO_PROBLEM_AT_FRAME: 0,
            BINDING_FRAME_PROBLEM_ALREADY_JUDGED: 0,
        }
        self._last_judged_binding: dict[str, Any] | None = None
        # 两步链的账目（只在声明了链式题时才出现在 facts 里）。
        self._chains_judged = 0
        self._chain_first_step_verified = 0
        self._chain_second_step_verified = 0
        self._chain_second_step_written = 0
        self._last_chain_verification: dict[str, Any] | None = None
        # 声明过多少次"这一帧的目标段"（可解析 / 缺失），以及最后一次的声明明细
        # （只读事实，写进 production_facts；未声明机制时这些字段不出现）。
        self._goal_segments_resolved = 0
        self._goal_segments_absent = 0
        self._last_goal_segment: dict[str, Any] | None = None
        self.dimension_names = code_point_dimension_names(window_codepoints)
        self.window_codepoints = int(window_codepoints)

        self._reader = TextStreamReader(stream_spec)
        self._sink = SymbolSink(
            sink_path, code_point_validator=self._validate_code_point)
        self.sink_path = str(sink_path)
        self._verifier = verifier
        # 待答题目队列：语句被完整读出后即成为当前题（按读取进度推进，见
        # `_promote_problem_locked`），容量满时丢弃的是**更晚**识别出的语句（并
        # 如实计数）。被更新语句取代、还没等到裁定的题如实记进题目历史并计入
        # `_problems_unanswered`——"未回答不遗忘"，但绝不因此永久占住当前题。
        self._problem_queue_limit = max(1, int(problem_queue_limit))
        self._problem_queue: list[MathProblem] = []
        self._problems_dropped = 0
        self._problems_seen = 0
        self._problems_unanswered = 0
        # 语义扫描的账目（只读诊断）：每一个从源解码出的码位要么被扫描、要么被
        # 如实计数为跳过（有界缓冲上界），绝没有第三种去处。
        self._scan_scanned_codepoints = 0
        self._scan_skipped_codepoints = 0
        self._scan_carry_dropped = 0
        self._scan_sources_scanned = 0
        # 跨分段的未完成记号（由验证器自己的记号边界规则判出），最多
        # ``verifier.token_carry_limit`` 个码位。
        self._scan_carry: tuple[int, ...] = ()
        self._current_problem: MathProblem | None = None
        self._current_problem_sink_start = 0
        self._problem_history: list[dict[str, Any]] = []

        self._lock = threading.RLock()
        self._closed = True
        self._started = False
        self._current_window: TextWindow | None = None
        self._pending: _PendingEmit | None = None
        # 弃答（不产出）的 in-flight 记账：与产出分开，绝不与它混用一条记录
        # （产出的记录带汇聚处下标，弃答没有）。
        self._pending_hold: _PendingHold | None = None
        self._issued: dict[str, _IssuedTransition] = {}
        self._issued_holds: dict[str, _IssuedHold] = {}
        # 弃答的声明事实计数与最后一条明细（只在声明了弃答动作时才出现在 facts
        # 里；未声明时 facts 逐位不变）。
        self._abstentions_correct = 0
        self._abstentions_missed = 0
        self._last_abstention: dict[str, Any] | None = None
        # 产出侧对称事实的计数与最后一条明细（同理：只在声明了这条事实时才出现在
        # facts 里；未声明时 facts 逐位不变）。
        self._productions_into_void = 0
        self._productions_with_statement = 0
        self._last_void_fact: dict[str, Any] | None = None
        self._last_dispatch_reason = "no dispatch yet"
        self._emitter_revoked = False
        self._productions = 0
        self._windows_served = 0
        # 声明的阅读节奏（只影响"源什么时候前进"，不影响任何判定规则）：
        # ``_read_interval_ns`` = 0 时旧路径逐位不变；``_reads_suppressed`` 是
        # "因声明节奏未到而没有尝试推进源"的帧数（声明事实，可复算）。
        self.read_interval_seconds = float(read_interval_seconds)
        self._read_interval_ns = int(round(self.read_interval_seconds * 1_000_000_000))
        self._reads_suppressed = 0
        self._read_advances = 0
        self._last_advance_mono_ns: int | None = None
        # 自观察通道只存在于**声明了它**的合同下（`encoding.py` 的第三、第四、第五、
        # 第六、第七个合同）；未声明的合同下 capture() 与全部产出事实逐位不变。
        self.self_observation_contract = self.encoding_contract in (
            TEXT_SELF_OBSERVATION_ENCODING_ID, TEXT_SYMBOL_IDENTITY_ENCODING_ID,
            TEXT_STATEMENT_FRAME_ENCODING_ID, TEXT_TIMELINE_FRAME_ENCODING_ID,
            TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
        # 符号身份 + 声明情境维存在于第四、第五、第六、第七个合同下（未声明时逐位不变）。
        self.symbol_identity_contract = self.encoding_contract in (
            TEXT_SYMBOL_IDENTITY_ENCODING_ID, TEXT_STATEMENT_FRAME_ENCODING_ID,
            TEXT_TIMELINE_FRAME_ENCODING_ID, TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
        # 语句框架通道只存在于第五、第六、第七个合同下（§G2；未声明时整条路径一行不执行）。
        self.statement_frame_contract = self.encoding_contract in (
            TEXT_STATEMENT_FRAME_ENCODING_ID, TEXT_TIMELINE_FRAME_ENCODING_ID,
            TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
        # §AD：**帧自报位置事实**只存在于第六、第七个合同下（帧自报"这条判定判的是
        # 哪条产出"与"这一帧被服务时的单调时钟序号"）。未声明时载荷行数、维序、帧账本
        # 逐位不变（前五条合同一行不执行）。
        self.timeline_frame_contract = self.encoding_contract in (
            TEXT_TIMELINE_FRAME_ENCODING_ID, TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
        # §AE：**对象范围（extent）**只存在于第七个合同下（帧自报"这一帧里属于这个
        # 对象的槽位有几个"）。未声明时载荷行数、维序、帧账本逐位不变（前六条合同
        # 一行不执行）。这条位置事实的唯一来源是本环境自己的验证器（`_current_problem`
        # 的语句长度），不是主体侧的规则。
        self.object_extent_frame_contract = (
            self.encoding_contract == TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID)
        # 被主体释放的 in-flight 产出（窗口内没等到转移）：如实计数并留最后一条，
        # 供运行事实/审计查看——释放只解除记账，产出本身仍然耐久。
        self._abandoned_in_flight = 0
        self._last_abandoned: dict[str, Any] | None = None
        self.action_lifecycle = ActionLifecycleManager()
        self._last_verification: dict[str, Any] | None = None

    # -- 声明事实（只读） -----------------------------------------------------
    @property
    def observation_source_declaration(self) -> str:
        return self.observation_source

    @property
    def last_dispatch_reason(self) -> str:
        with self._lock:
            return self._last_dispatch_reason

    @property
    def current_problem(self) -> MathProblem | None:
        with self._lock:
            return self._current_problem

    def stream_facts(self) -> dict[str, Any]:
        return {
            **self._reader.source_facts,
            "windows_served": self._windows_served,
            "current_window_id": (
                None if self._current_window is None
                else self._current_window.window_id),
        }

    # -- 声明的目标段（环境侧定位；未声明该机制时不存在） -----------------------
    def declared_goal_segment(self) -> dict[str, Any] | None:
        """本环境**为当前观察**声明的目标段实例，或 ``None``（未声明该机制）。

        定位规则全部在这里（环境侧），因为只有环境知道"当前那道完整语句结束在
        源的哪个位置"；主体侧只读结果（哪些观察维度、它们的值、跟哪一维比）。

        规则（逐字，纯位置 + 声明的产出符号域，**不做任何算术**）：

        1. 当前没有完整语句（``_current_problem is None``）→ 缺失
           （``no-complete-statement-current``）；
        2. 语句结束位置（``source_position + len(statement)``）不在当前窗口内 →
           缺失（``statement-ends-before-window`` / ``statement-ends-outside-window``）；
        3. 从语句结束处向窗口末尾走，数**属于声明产出符号域**的码位；第
           ``segment_offset`` 个（0 起）就是目标段的起点；不足则缺失
           （``fewer-declared-symbols-after-statement``）；
        4. 目标段 = 从起点起 ``segment_length`` 个**连续**且仍属于该声明域的码位；
           连续段越出窗口时缺失（``declared-segment-outside-window``）。

        目标段的值是那些码位自己的**声明符号身份值**（与观察向量同一编码），
        比较对象是编码声明里"我最近一次产出显示在哪一维"。缺失时目标段条目照样
        写出（``declared=False`` + 稳定原因码），**绝不**用空值或 0 顶替。
        """
        declaration = self.goal_matching_declaration
        if declaration is None:
            return None
        with self._lock:
            # 声明的 ``"observation-problem"`` 绑定：**这一次选择读了身体**（目标段
            # 就是"当前这一帧观察里哪一段算目标"的声明），因此读的这一刻环境正在
            # 服务的那一帧就是"主体做这次选择时所依据的那一帧观察"——帧身份与那一帧
            # 上的当前题在这里被标出，派发时消费一次。未声明这条规则时这一行不执行。
            self._mark_selection_observation_locked()
            instance = self._goal_segment_instance_locked(declaration)
            if instance["declared"]:
                self._goal_segments_resolved += 1
            else:
                self._goal_segments_absent += 1
            self._last_goal_segment = dict(instance)
            return instance

    def _goal_segment_instance_locked(
        self, declaration: GoalMatchingDeclaration,
    ) -> dict[str, Any]:
        window = self._current_window
        problem = self._current_problem
        positions: list[int] = []
        reason: str | None = None
        if window is None:
            reason = GOAL_MATCH_ABSENT_NO_OBSERVATION_WINDOW
        elif problem is None:
            reason = GOAL_MATCH_ABSENT_NO_STATEMENT
        else:
            statement_end = problem.source_position + len(problem.statement)
            start = statement_end - window.cursor_start
            if start < 0:
                reason = GOAL_MATCH_ABSENT_STATEMENT_BEFORE_WINDOW
            elif start >= len(window.code_points):
                reason = GOAL_MATCH_ABSENT_STATEMENT_AFTER_WINDOW
            else:
                declared_symbols = frozenset(DECLARED_EMIT_CODE_POINTS)
                located = [
                    index for index in range(start, len(window.code_points))
                    if window.code_points[index] in declared_symbols]
                if len(located) <= declaration.segment_offset:
                    reason = GOAL_MATCH_ABSENT_NOT_ENOUGH_SYMBOLS
                else:
                    first = located[declaration.segment_offset]
                    for step in range(declaration.segment_length):
                        index = first + step
                        if index >= len(window.code_points) \
                                or window.code_points[index] not in declared_symbols:
                            break
                        positions.append(index)
                    if len(positions) < declaration.segment_length:
                        positions = []
                        reason = GOAL_MATCH_ABSENT_SEGMENT_OUTSIDE_WINDOW
        declared = reason is None and bool(positions)
        if not declared:  # pragma: no cover - 上面的分支已经覆盖全部缺失形态
            positions = []
        # 声明的**判定绑定**：这一次目标段落在哪道题上（以及那道题成为当前题时记下
        # 的汇聚处起点）在这里被逐字记下——目标段本身就是按 `self._current_problem`
        # 定位的，所以"目标段所属的题"就是这一刻的当前题。未声明绑定时这一行都不
        # 执行（`_goal_segment_problem` 恒为 None，派发路径一行都不读）。
        if self.judged_problem_binding == "goal-segment-problem":
            self._goal_segment_problem = (
                None if (problem is None or not declared)
                else (problem, int(self._current_problem_sink_start)))
        source = {
            "window_index": (None if window is None else window.window_index),
            "window_id": (None if window is None else window.window_id),
            "cursor_start": (None if window is None else window.cursor_start),
            "window_codepoints": (None if window is None
                                  else len(window.code_points)),
            "statement_problem_id": (None if problem is None
                                     else problem.problem_id),
            "statement": None if problem is None else problem.statement,
            "statement_source_position": (None if problem is None
                                          else problem.source_position),
            "located_window_positions": list(positions),
            "located_code_points": (
                [] if window is None
                else [int(window.code_points[index]) for index in positions]),
        }
        return {
            "schema": GOAL_SEGMENT_INSTANCE_SCHEMA,
            "mechanism": declaration.mechanism,
            "segment_locator": declaration.segment_locator,
            "segment_offset": int(declaration.segment_offset),
            "segment_length": int(declaration.segment_length),
            "declared": declared,
            "absent_reason": reason,
            "goal_dimensions": [f"sym_{index:03d}" for index in positions],
            "goal_values": [symbol_identity_value(
                int(window.code_points[index])) for index in positions],
            "predicted_dimensions": list(declaration.predicted_dimensions),
            "source": source,
        }

    # -- 声明的语句框架（§G2；未声明该合同时一行都不执行） -------------------
    def _statement_frame_extent_locked(self, window: TextWindow | None) -> int | None:
        """**声明的对象长度** L：当前语句的码位数，或 ``None``（这一帧里没有它）。

        规则（声明、可复算；**唯一来源是本环境自己的验证器**）：

        * L = 验证器识别出的那道语句的**码位数**（`_current_problem.statement` 的
          长度）——它正是"这一帧里属于这个对象的槽位有几个"；
        * 这一帧里没有当前语句（读游标已经走过它 / 还没有题）⇒ ``None``
          （声明空值：**没有对象**，绝不用 0 或别的数顶替）；
        * 语句的起点不在这一帧里（`_statement_frame_start_locked` 为 ``None``）⇒
          ``None``（一帧只能声明**在它里面**的对象的范围）；
        * 语句的**尾巴**越过窗口边界（起点 + L > 窗口码位数）⇒ ``None``：那时这一帧
          的槽位装不下整个对象，"属于这个对象的槽位有几个"在这帧里**读不出来**，
          失败闭合而不是把一个被截断的对象声明成完整的（这种情形在实测数据上
          **0/318** 次，见 `reports/AE/numbers.txt`）。

        未声明对象范围合同时不被调用（声明侧只在这一条合同下走这一支）。它只给
        **位置**：没有含义、没有答案、没有算式规则。
        """
        problem = self._current_problem
        if problem is None or window is None:
            return None
        start = self._statement_frame_start_locked(window)
        if start is None:
            return None
        length = len(problem.statement)
        if start + length > len(window.code_points):
            return None
        return int(length)

    def _statement_frame_start_locked(self, window: TextWindow | None) -> int | None:
        """当前语句的**窗口内起始偏移**，或 ``None``（这一帧里没有当前语句）。

        声明规则（可复算）：偏移 = 当前题的源位置 − 这一帧的游标起点。只有落在
        ``[0, 窗口码位数)`` 内才交出去；题目由读游标已经走过（偏移为负）时返回
        ``None`` —— 一帧只能承载**在它里面**的语句，绝不用别的偏移顶替，也不把
        负偏移折成 0。题目对象与它的源位置全部来自本环境自己的验证器扫描结果
        （`_current_problem`），本方法不重新解析任何东西。

        未声明语句框架合同时不被调用（声明侧只在这一条合同下走这一支）。
        """
        problem = self._current_problem
        if problem is None or window is None:
            return None
        offset = int(problem.source_position) - int(window.cursor_start)
        if 0 <= offset < len(window.code_points):
            return offset
        return None

    # -- 声明的 ``"observation-problem"`` 绑定：帧与题的对应（未声明时一行都不写） --
    def _observation_frame_record_locked(
        self, window: TextWindow | None,
    ) -> dict[str, Any] | None:
        """**这一帧上的声明事实**：帧身份 + 窗口游标 + 服务这一刻的当前题。

        只读、可复算：帧身份与窗口游标逐字来自这一帧本身（``window_id`` /
        ``window_index`` / ``cursor_start`` / 窗口码位数），题身份、题面与它的汇聚处
        起点来自**服务这一帧的那一刻**环境自己的题目账目（``_current_problem`` /
        ``_current_problem_sink_start``）——那一刻的当前题就是"这一帧里最新读出的
        那道完整语句"，因此这一帧的观察里本来就带着它。

        ``statement_inside_frame`` 是**可核对性**的直接回答：这道题的题面是否真的
        落在这一帧的游标区间 ``[cursor_start, cursor_start + 窗口码位数)`` 内。
        没有窗口时返回 ``None``（如实"没有一帧"）。
        """
        if window is None:
            return None
        problem = self._current_problem
        cursor_start = int(window.cursor_start)
        window_codepoints = len(window.code_points)
        record: dict[str, Any] = {
            "frame_id": str(window.window_id),
            "window_index": int(window.window_index),
            "cursor_start": cursor_start,
            "window_codepoints": window_codepoints,
            "problem_id": None if problem is None else problem.problem_id,
            "statement": None if problem is None else problem.statement,
            "problem_sink_start": (
                None if problem is None else int(self._current_problem_sink_start)),
            "statement_source_position": (
                None if problem is None else int(problem.source_position)),
            "statement_inside_frame": (
                None if problem is None else bool(
                    cursor_start <= int(problem.source_position)
                    and int(problem.source_position) + len(problem.statement)
                    <= cursor_start + window_codepoints)),
        }
        if self.timeline_frame_contract:
            # §AD：帧的**两条位置事实**（只读、原始整数，与载荷里的两条位置行是
            # 同一个取值）。它们是"这一帧带的是哪一刻的判定"的原始账：判定判的是
            # 哪条产出（耐久汇聚处记录下标）与这一帧被服务时的单调时钟序号。
            # 没有判定/没有序号时如实写 ``None``，绝不填 0 顶替。
            _, _, _, judged_index, clock = self._self_observation_locked()
            record[TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION] = judged_index
            record[TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION] = clock
        if self.object_extent_frame_contract:
            # §AE：帧的**对象长度**（只读、原始整数，与载荷里那一行是同一个取值）。
            # 它是"这一帧里属于这个对象的槽位有几个"的原始账，唯一来源是本环境自己的
            # 验证器识别出的那道语句。这一帧里没有对象（或对象不完整地落在这一帧里）
            # 时如实写 ``None``，绝不填 0 顶替。
            record[TEXT_OBJECT_EXTENT_DIMENSION] = (
                self._statement_frame_extent_locked(window))
        # 判定要用的是题对象本身（环境自己的算术输入）；它只留在身体内部，
        # 写进证据/事实时由 `_public_observation_frame` 去掉。
        record["problem"] = problem
        return record

    def _record_observation_frame_locked(self, window: TextWindow | None) -> None:
        """把这一帧记进**有界**帧账本（只在声明 ``"observation-problem"`` 时调用）。

        账本只用于"运行时交回来的那一帧（转移的后观察）对应哪道题"这一次查询；
        上界之外如实查不到（调用方按缺失回落并记账），绝不用邻近的帧顶替。
        """
        record = self._observation_frame_record_locked(window)
        if record is None:
            return
        frame_id = str(record["frame_id"])
        if frame_id not in self._observation_frame_ledger:
            self._observation_frame_order.append(frame_id)
        self._observation_frame_ledger[frame_id] = record
        while len(self._observation_frame_order) > OBSERVATION_FRAME_LEDGER_LIMIT:
            oldest = self._observation_frame_order.popleft()
            self._observation_frame_ledger.pop(oldest, None)

    def _mark_selection_observation_locked(self) -> None:
        """**这一次选择读了身体** ⇒ 把"这一刻正在服务的这一帧"标出来。

        只在声明 ``"observation-problem"`` 时写。规则（声明、可复算）：主体做这次
        选择时读身体的那一刻（例如读目标段声明的那一刻），环境正在服务的那一帧就是
        这次选择所依据的那一帧观察；帧身份与那一帧上的当前题一起被标出，派发时
        消费一次。没有窗口时如实不标（派发时按缺失回落并记账，绝不猜一帧）。
        """
        if self.judged_problem_binding != "observation-problem":
            return
        record = self._observation_frame_record_locked(self._current_window)
        if record is not None:
            self._selection_observation = record

    def _record_settled_observation_locked(self, after: Any) -> None:
        """记下**这一条转移的后观察帧**（主体状态就是从它更新的那一帧）。

        只在声明 ``"observation-problem"`` 时写。帧身份取自运行时交回来的 ``after``
        帧本身；题身份取自帧账本里**服务那一帧时**记下的那一题。账本里没有这一帧
        （不是本身体服务的帧，或已被有界上界挤掉）时如实记下"查不到"与稳定原因，
        绝不用邻近的帧顶替。
        """
        if self.judged_problem_binding != "observation-problem":
            return
        frame_id = getattr(after, "frame_id", None)
        record = (None if frame_id is None
                  else self._observation_frame_ledger.get(str(frame_id)))
        if record is None:
            self._settled_observation = {
                "frame_id": None if frame_id is None else str(frame_id),
                "window_index": None,
                "cursor_start": None,
                "window_codepoints": None,
                "problem_id": None,
                "statement": None,
                "problem_sink_start": None,
                "statement_source_position": None,
                "statement_inside_frame": None,
                "problem": None,
                "unavailable_reason": "after-observation-frame-not-in-ledger",
            }
            return
        self._settled_observation = dict(record)

    @staticmethod
    def _public_observation_frame(record: Mapping[str, Any]) -> dict[str, Any]:
        """帧记录的**可写进证据/事实**的视图（去掉身体内部的题对象）。"""
        return {key: value for key, value in record.items() if key != "problem"}

    def observation_frame_fact(self, frame_id: str) -> dict[str, Any] | None:
        """**只读**：帧账本里那一帧上的声明事实（公开视图 + 那一刻的题答案），或 ``None``。

        唯一用途是"这条学习证据实际用的那一帧上到底有什么"的**可复算核对**（§V 的
        配对自检）：帧身份、那一刻的当前题身份/题面、以及环境**自己**为那道题算出的
        答案。它不是新的学习输入——运行时不把它喂给任何提议/判定/门，只把
        "这一帧的题面/答案是否就是被判定那一道"的**布尔比较结果**记进只读账本。

        取不到（帧不在账本里 / 不是本身体服务的帧 / 没有声明 ``"observation-problem"``）
        一律返回 ``None``：绝不猜一帧、绝不用邻近帧顶替。
        """
        if self.judged_problem_binding != "observation-problem":
            return None
        if not isinstance(frame_id, str) or not frame_id:
            return None
        record = self._observation_frame_ledger.get(frame_id)
        if record is None:
            return None
        fact = self._public_observation_frame(record)
        problem = record.get("problem")
        # 答案是**环境自己**为这一帧上那道题算出的规范答案（与它写进判定证据的
        # `independent_answer` 用的是**同一个**实现 `_task_canonical_answer`）：
        # 这里不新算任何算式，只把已有的那个事实读出来给配对自检比较。
        answer = None
        if problem is not None:
            try:
                answer = self._task_canonical_answer(problem)
            except Exception:  # noqa: BLE001 - 算不出来就如实 None，绝不猜
                answer = None
        fact["answer"] = answer if isinstance(answer, str) else None
        return fact

    def _remember_judged_problem_locked(self, problem: Any) -> None:
        """记下"这道题已经拿到裁定"（VERIFIED/FAILED），供绑题规则识别**过期帧**。

        只在声明 ``"observation-problem"`` 时写（其它规则与缺省路径一行都不写，
        既有行为逐位不变）。有界：只留最近 ``JUDGED_PROBLEM_LEDGER_LIMIT`` 个题
        身份；被挤掉的题连帧账本里的记录也不在了（上界同量级），因此"这一帧上的题
        是否还开着"这个判断不会因为裁剪而错。
        """
        if self.judged_problem_binding != "observation-problem":
            return
        problem_id = getattr(problem, "problem_id", None)
        if not isinstance(problem_id, str) or not problem_id:
            return
        if problem_id not in self._judged_problem_ids:
            self._judged_problem_order.append(problem_id)
        self._judged_problem_ids.add(problem_id)
        while len(self._judged_problem_order) > JUDGED_PROBLEM_LEDGER_LIMIT:
            self._judged_problem_ids.discard(
                self._judged_problem_order.popleft())

    def _frame_problem_is_stale_locked(self, problem: Any) -> bool:
        """这一帧上的那道题**是否已经拿到过裁定**（⇒ 这一帧是过期帧）。

        只读、可复算：题身份来自帧记录本身，裁定事实来自身体的已判定题身份账
        （`_remember_judged_problem_locked` 在 VERIFIED/FAILED 那一刻写）。
        """
        problem_id = getattr(problem, "problem_id", None)
        return (self.judged_problem_binding == "observation-problem"
                and isinstance(problem_id, str)
                and problem_id in self._judged_problem_ids)

    # -- **判定的那道题**：唯一实现（派发侧与选择侧共用） ----------------------
    def _judged_problem_for_production_locked(self) -> dict[str, Any]:
        """这一次产出将要落在哪道题上（判定绑定规则的**唯一实现**）。

        §F/F2：绑定键必须在读侧（选择）与写侧（派发）之间逐字一致，因此"哪道题会被
        判定"只允许**一份**实现——派发路径（`dispatch_intent`）与选择侧的读取路径
        （`declared_judged_problem_identity`）调用的是同一个函数。两侧各写一份"差不多"
        的推导（选择侧看目标段语句、派发侧看判定记录）就会在游标前进时错开：绑定
        写到一条题上、读的时候找另一条（坑 6 的同一根因）。

        规则逐字等于声明（见 `_resolve_judged_problem_binding`）。本函数**只读**：
        不改任何状态、不记账目、不写"最后一次绑定"的账（记账在派发路径）。
        返回：

        - ``problem`` / ``sink_start_index``：将要（或刚刚）被判定成对错的那道题与
          它成为当前题时记下的汇聚处起点；
        - ``reason``：稳定理由码（闭集，见 `BINDING_REASON_KEYS_BY_RULE`）；
        - ``remembered``：``"goal-segment-problem"`` 下这一次选择读到的目标段所属的
          那道题（或 ``None``）；
        - ``consumed_selection_frame`` / ``observation_frame`` /
          ``observation_frame_source``：``"observation-problem"`` 的帧事实；
        - ``pinned``：这道题是不是**在选择那一刻就被钉住**的（两条声明规则各自拿到
          了那份捕获 = ``True``；缺省规则与任何回落 = ``False``）。选择侧据此决定
          "读得到就读、读不到就不绑定"，绝不猜一道题。

        ``"observation-problem"`` 的**过期帧**规则（§I 真机实测的接线缺陷修法）：
        帧上的那道题**仍在被问**（还没拿到裁定）⇒ 照旧绑它；已经拿到裁定
        （VERIFIED/FAILED，账见 `_remember_judged_problem_locked`）⇒ 这一帧是过期
        帧，如实回落到**派发那一刻的当前题**并记
        ``BINDING_FRAME_PROBLEM_ALREADY_JUDGED``（帧事实仍写进证据，可独立复算）。
        """
        rule = self.judged_problem_binding
        result: dict[str, Any] = {
            "rule": rule,
            "problem": self._current_problem,
            "sink_start_index": int(self._current_problem_sink_start),
            "reason": "current-at-dispatch",
            "remembered": None,
            "consumed_selection_frame": False,
            "observation_frame": None,
            "observation_frame_source": None,
            "pinned": False,
        }
        if rule == "goal-segment-problem":
            remembered = self._goal_segment_problem
            result["remembered"] = remembered
            if remembered is not None:
                problem, sink_start = remembered
                result.update(
                    problem=problem, sink_start_index=int(sink_start),
                    reason="bound-to-goal-segment-problem", pinned=True)
            else:
                result["reason"] = "no-goal-segment-declared"
        elif rule == "observation-problem":
            frame = self._selection_observation
            consumed = frame is not None
            if frame is None:
                frame = self._settled_observation
            result["consumed_selection_frame"] = consumed
            if frame is None:
                result["reason"] = BINDING_NO_OBSERVATION_FRAME
            elif frame.get("problem") is None:
                result["reason"] = BINDING_NO_PROBLEM_AT_FRAME
                result["observation_frame"] = self._public_observation_frame(frame)
            elif self._frame_problem_is_stale_locked(frame["problem"]):
                # **过期帧**（§I 真机实测的接线缺陷）：那一帧上的题已经拿到裁定并
                # 让位 ⇒ 这一次产出已经属于**当前题**。如实回落到当前题（连同它
                # 成为当前题时记下的汇聚处起点）并记账；帧事实仍逐字写进证据，
                # "哪一帧上的哪道题已经被判过"因此可独立复算。
                result["reason"] = BINDING_FRAME_PROBLEM_ALREADY_JUDGED
                result["observation_frame"] = self._public_observation_frame(frame)
            else:
                result.update(
                    problem=frame["problem"],
                    sink_start_index=int(frame["problem_sink_start"]),
                    reason=(BINDING_BOUND_TO_SELECTION_FRAME if consumed
                            else BINDING_BOUND_TO_SETTLED_FRAME),
                    pinned=True,
                    observation_frame=self._public_observation_frame(frame))
            result["observation_frame_source"] = (
                None if result["observation_frame"] is None
                else ("selection-read" if consumed
                      else "settled-transition-after-observation"))
        return result

    def judged_problem_binding_pins(self) -> bool:
        """这条绑题规则能不能把"将被判定的那道题"钉在**选择那一刻**（声明层面）。

        §F/F2：声明"一次暴露即绑定"这条路径时，绑定键必须就是判定落进的那道题。
        只有两条规则在**选择那一刻**就拿到那份捕获：``goal-segment-problem``（还要
        声明目标通道，否则这一次根本读不到目标段）与 ``observation-problem``（读到
        这一帧或上一次结算帧）。缺省规则判的是派发那一刻的当前题，选择侧无从而知
        ——这种声明若被接受，绑定会**静默失效**（真机上那正是被证伪的混杂臂），
        因此由调用方失败闭合（见 `ProductionRuntime.create_drive`）。
        """
        rule = self.judged_problem_binding
        if rule not in PINNED_JUDGED_PROBLEM_BINDINGS:
            return False
        if rule == "goal-segment-problem":
            return self.goal_matching_declaration is not None
        return True

    def declared_judged_problem_identity(
        self, *, require_pinned: bool = True,
    ) -> dict[str, Any] | None:
        """**选择侧**读的"这一次产出将被判定的那道题"的内容身份，或 ``None``。

        与派发路径共用唯一的规则实现（`_judged_problem_for_production_locked`），
        摘要用唯一实现（`problem_identity_for_statement`，写侧同一函数）。两种如实
        的 ``None``（都**不绑定**，绝不猜一道题）：

        * 没有声明绑题规则（缺省 ``"current-at-dispatch"``）：派发那一刻的当前题在
          选择这一刻还不存在，读侧没有可读的题身份；
        * 声明了规则、但这一次没拿到**钉住**的那道题（目标段缺失 / 没有可用帧 /
          帧上的题已经拿到裁定）：判定的题要到派发才确定，读侧同样读不到。

        返回的 ``statement`` / ``digest`` 只在 ``pinned`` 为真时给出：它们是
        "选择时看到的题"与"判定落进的题"同一份事实的**同一个摘要**。

        ``require_pinned=False``（§K/K2 的**题这一层**专用）多给一支：这一次的绑定
        规则**回落**到"派发那一刻的当前题"时（帧过期 / 没有帧），身份的**来源标注**
        （``reason``）如实写出来、``pinned`` 仍为 ``False``，但摘要照给——因为回落
        的那道题**就是**判定将要落进的那道题（同一条规则实现的同一个结论），而按
        题内容身份拼情境键需要它。**绑定路径（§F）一律用缺省 ``True``**，语义一字
        未改：没钉住就不绑定。
        """
        with self._lock:
            if self.judged_problem_binding == DEFAULT_JUDGED_PROBLEM_BINDING:
                return None
            record = self._judged_problem_for_production_locked()
        problem = record["problem"]
        statement = None if problem is None else problem.statement
        pinned = record["pinned"] is True
        if (require_pinned and not pinned) or not isinstance(statement, str) \
                or not statement:
            return None
        return {
            "schema": JUDGED_PROBLEM_IDENTITY_SCHEMA,
            "rule": record["rule"],
            "reason": record["reason"],
            "declared_by": "text-environment-body",
            "problem_id": problem.problem_id,
            "statement": statement,
            "digest": problem_identity_for_statement(statement),
            "pinned": pinned,
        }

    def production_facts(self) -> dict[str, Any]:
        """本环境自己的产出事实（只读；写进验证证据与运行摘要）。"""
        with self._lock:
            problem = self._current_problem
            facts = {
                "productions": self._productions,
                # 被主体释放的 in-flight 产出（窗口内没等到转移）与最后一条的明细：
                # 释放不等于撤销——sink_records 仍然包含那条产出。
                "abandoned_in_flight": self._abandoned_in_flight,
                "last_abandoned_in_flight": (
                    None if self._last_abandoned is None
                    else dict(self._last_abandoned)),
                "sink_path": self.sink_path,
                "sink_records": self._sink.record_count,
                "sink_head_sha256": self._sink.head_sha256,
                "produced_sequence_digest": self._sink.produced_sequence_digest,
                "prefix_bytes_at_open": self._sink.prefix_bytes_at_open,
                "prefix_unchanged": self._safe_prefix_check(),
                "problems_seen": self._problems_seen,
                "problems_waiting": len(self._problem_queue),
                "problems_dropped": self._problems_dropped,
                # 被更新语句取代、还没等到裁定的题数（"未回答不遗忘"的审计计数）。
                "problems_unanswered": self._problems_unanswered,
                "problem_history": [dict(entry) for entry in self._problem_history],
                # 扫描账目：扫描过的码位数 + 因有界缓冲上界被跳过的码位数必须等于
                # 源里解码出的码位总数（见 stream_facts 的 code_points_decoded）。
                "scan_segments": self._scan_sources_scanned,
                "scan_scanned_codepoints": self._scan_scanned_codepoints,
                "scan_skipped_codepoints": self._scan_skipped_codepoints,
                "scan_carry_codepoints": len(self._scan_carry),
                "scan_carry_dropped_codepoints": self._scan_carry_dropped,
                "current_problem_id": None if problem is None else problem.problem_id,
                "current_problem_statement": (
                    None if problem is None else problem.statement),
                "current_problem_sink_start": self._current_problem_sink_start,
                "current_produced_code_points": (
                    () if problem is None
                    else self._sink.code_points_since(
                        self._current_problem_sink_start)),
                "last_verification": self._last_verification,
            }
            # 声明了分区清单时补上分区事实；未声明时 dict 与旧路径逐位相同。
            facts.update(self._segment_facts_locked())
            # 声明了自观察合同时补上它的耐久事实；未声明时 dict 逐位相同。
            facts.update(self._self_observation_facts_locked())
            # 声明了"情境条件化后果"机制时补上它的声明；未声明时 dict 逐位相同。
            facts.update(self._conditioning_facts_locked())
            # 声明了目标匹配通道时补上它的声明与当前目标段；未声明时逐位相同。
            facts.update(self._goal_matching_facts_locked())
            # 声明了动作参数身份坐标时补上它的声明事实；未声明时 dict 逐位相同。
            facts.update(self._action_identity_coordinate_facts_locked())
            # 声明了阅读节奏时补上它的声明事实；未声明时 dict 逐位相同。
            facts.update(self._reading_cadence_facts_locked())
            # 声明了弃答动作时补上它的声明事实与计数；未声明时 dict 逐位相同。
            facts.update(self._abstention_facts_locked())
            # 声明了产出侧对称事实时补上它的声明事实与计数；未声明时逐位相同。
            facts.update(self._void_fact_facts_locked())
            # 声明了两步链式题时补上它的声明、账目与最后一条判定；未声明时逐位相同。
            facts.update(self._chain_task_facts_locked())
            # 声明了判定绑定时补上它的声明与账目；未声明时 dict 逐位相同。
            facts.update(self._judged_binding_facts_locked())
            return facts

    def _judged_binding_facts_locked(self) -> dict[str, Any]:
        """声明的**判定绑定**的声明事实与账目（未声明时为空 dict）。

        账目口径（声明、可复算）：

        - ``bound-to-goal-segment-problem``：这次产出绑到了目标段所属的那道题；
        - ``no-goal-segment-declared``：这次选择没有声明出目标段（缺失），如实回落
          到当前题；
        - ``bound-to-current-problem``：显式声明了 ``"current-at-dispatch"`` 时每一
          次产出都记在这里（缺省不声明时**这个键不出现**，账目一个数都不多）；
        - ``bound-to-selection-observation-frame``（``"observation-problem"``）：
          这次产出绑到了**这一次选择读身体时标出的那一帧观察**上的当前题；
        - ``bound-to-settled-observation-frame``（同上）：这一次选择没有读身体，
          绑到了**身体最近一次作为转移后观察交出去的帧**上的当前题（主体状态就是
          从那一帧更新的）；
        - ``no-observation-frame``（同上）：两处都取不到一帧，如实回落到当前题；
        - ``no-problem-at-observation-frame``（同上）：帧取到了，但那一帧上没有
          完整语句当前成立（如实回落，绝不用邻近的帧顶替）；
        - ``observation-frame-problem-already-judged``（同上）：帧取到了、那一帧上
          也有题，但**那道题已经拿到裁定**（VERIFIED/FAILED）——这一帧是上一周期
          服务的过期帧，这一次产出已经属于当前题，如实回落（帧事实仍写进证据）。

        ``last_judged_binding`` 逐字写下最后一次派发绑的是哪道题、那一刻的当前题是
        哪道题、两者是不是同一道——于是"目标段指向的题与被判定的题是否同一道"可以
        直接从身体事实里读出来，不必再猜。``"observation-problem"`` 下它还逐字带上
        **那一帧**（帧身份 / 窗口游标 / 那一帧上的题与它的汇聚处起点 / 题面是否真的
        落在这一帧的游标区间内）与这一帧是从哪一处取到的，绑定依据因此可独立复算。
        """
        if self.judged_problem_binding == DEFAULT_JUDGED_PROBLEM_BINDING:
            return {}
        if self.judged_problem_binding == "observation-problem":
            changes = (
                "only which task this production is bound to: the task of the "
                "observation frame this selection was made against (the frame "
                "marked when the selection read the body; the frame the subject's "
                "observation state was last updated from when it did not), instead "
                "of the task that is current when the production is dispatched")
        else:
            changes = (
                "only which task this production is bound to: the task the "
                "declared goal segment of this selection was located in, "
                "instead of the task that is current when the production is "
                "dispatched")
        return {"judged_problem_binding": {
            "rule": self.judged_problem_binding,
            "declared_by": "text-environment-body",
            "changes": changes,
            "task_credit": False,
            "counts": {
                key: int(self._judged_binding_counts.get(key, 0))
                for key in BINDING_REASON_KEYS_BY_RULE.get(
                    self.judged_problem_binding, ())},
            "last_judged_binding": (
                None if self._last_judged_binding is None
                else dict(self._last_judged_binding)),
        }}

    def _chain_task_facts_locked(self) -> dict[str, Any]:
        """声明的**两步链式题**的声明事实与账目（未声明时为空 dict）。

        账目口径（声明、可复算，与证据里的逐步状态同源）：

        - ``chains_judged``：本环境判定的链式产出次数；
        - ``first_step_verified``：其中第一步（环境自己算出的 ``A``）被写对的次数；
        - ``second_step_written``：第二步**被写过**（写对或写错）的次数；
        - ``second_step_verified``：第二步被写对（整链 VERIFIED）的次数。

        ``second_step_written / first_step_verified`` 就是"第一步对之后第二步被写完"
        的比率，``second_step_verified / first_step_verified`` 是"答完"的比率——
        这是链式任务能否被答完的关键数字，两个分母都写清楚，绝不含糊。
        """
        if self.chain_task_record is None:
            return {}
        return {"chain_task": {
            **self.chain_task_record,
            "current_task_rule": self.current_task_rule,
            "chains_judged": self._chains_judged,
            "first_step_verified": self._chain_first_step_verified,
            "second_step_written": self._chain_second_step_written,
            "second_step_verified": self._chain_second_step_verified,
            "last_chain_verification": (
                None if self._last_chain_verification is None
                else dict(self._last_chain_verification)),
        }}

    def _action_identity_coordinate_facts_locked(self) -> dict[str, Any]:
        """声明的**动作参数身份坐标**的声明事实（未声明时为空 dict）。

        只写声明本身（名字 / 公式 / 值域来源 / 域外取值 / 缺失规则）：动作码怎么
        编码由主体层的同一份声明决定，身体这里不编码、也不读动作码。
        """
        if self.action_identity_coordinate is None:
            return {}
        return {"action_identity_coordinate": {
            "coordinate": DECLARED_IDENTITY_COORDINATE_NAME,
            "formula": self.action_identity_coordinate,
            "formula_expression": DECLARED_IDENTITY_FORMULA_EXPRESSION,
            "domain_source": DECLARED_IDENTITY_DOMAIN_SOURCE,
            "outside_value": float(TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE),
            "missing_rule": DECLARED_IDENTITY_MISSING_RULE,
            "declared_by": "text-environment-body",
        }}

    def _void_fact_facts_locked(self) -> dict[str, Any]:
        """声明的产出侧对称事实（未声明时为空 dict：旧路径的 facts 逐位不变）。

        ``productions_into_void`` / ``productions_with_statement`` 是**已结算产出
        转移**的派发时刻事实计数（那一刻是否没有一道完整语句当前成立）。与弃答
        计数合成同一本账：同一情境下"该等就等"与"对着空气发符号"各有多少条，
        都能从数据根直接读到，也都是可复算的事实（不是判定）。
        """
        if self.into_void_fact is None:
            return {}
        return {
            "into_void_fact": self.into_void_fact,
            "productions_into_void": self._productions_into_void,
            "productions_with_statement": self._productions_with_statement,
            "last_produced_into_void": (
                None if self._last_void_fact is None
                else dict(self._last_void_fact)),
        }

    def _abstention_facts_locked(self) -> dict[str, Any]:
        """声明的弃答动作事实（未声明时为空 dict：旧路径的 facts 逐位不变）。

        ``abstentions_correct`` / ``abstentions_missed`` 是**已结算弃答转移**的
        事实计数，与题目账目（``problem_history`` 的取得/关闭下标）逐条对得上：
        每一条弃答转移的 metadata 里都记着派发时刻的 ``statement_pending``、那道
        语句的身份与当时汇聚处的记录数。计数与判定无关——弃答**永远**不是成功。
        """
        if self.abstain_action is None:
            return {}
        return {
            "abstain_action": self.abstain_action,
            "abstentions_correct": self._abstentions_correct,
            "abstentions_missed": self._abstentions_missed,
            "abstention_policy": {
                "verification_status": "INCONCLUSIVE",
                "reward": 0.0,
                "task_credit": False,
                "appends_to_sink": False,
                "facts": list(DECLARED_ABSTENTION_FACTS),
            },
            "last_abstention": (None if self._last_abstention is None
                                else dict(self._last_abstention)),
        }

    def _reading_cadence_facts_locked(self) -> dict[str, Any]:
        """声明的阅读节奏事实（未声明时为空 dict：旧路径的 facts 逐位不变）。

        ``read_interval_seconds`` 是声明本身；``reads_suppressed`` 是"因声明节奏
        未到而没有尝试推进源"的帧数；``reads_advanced`` 是源真的前进过的次数（与
        ``windows_served`` 不同：后者把"返回当前窗口"的那些帧也算进去）。三个数
        都是可复算的只读事实，不改变任何判定。
        """
        if self._read_interval_ns <= 0:
            return {}
        return {
            "read_interval_seconds": self.read_interval_seconds,
            "reads_suppressed": self._reads_suppressed,
            "reads_advanced": self._read_advances,
        }

    def _goal_matching_facts_locked(self) -> dict[str, Any]:
        """声明的目标匹配事实（未声明时为空 dict：旧路径的 facts 逐位不变）。

        写的是**同一份声明**（机制、定位器与它的参数、比较维度、声明距离尺度）与
        这一刻的目标段实例（哪些观察维、它们的值、缺失时的稳定原因码），以及
        "这一帧读过多少次、解析出/缺失了多少次"两个可复算计数。它不声称任何学习
        结果——通道是否真的在起作用只能由选择轨迹与判定率回答。
        """
        declaration = self.goal_matching_declaration
        if declaration is None:
            return {}
        with self._lock:
            current = (None if self._last_goal_segment is None
                       else dict(self._last_goal_segment))
            if current is None:
                current = self._goal_segment_instance_locked(declaration)
            return {"goal_matching": {
                **declaration.to_dict(),
                "current_goal_segment": current,
                "goal_segments_resolved": self._goal_segments_resolved,
                "goal_segments_absent": self._goal_segments_absent,
            }}

    def _conditioning_facts_locked(self) -> dict[str, Any]:
        """声明的条件化机制事实（未声明时为空 dict：旧路径的 facts 不变）。

        声明里只写**这一次运行凭什么条件化**：机制 id、它用的情境轴、情境身份在
        本通道的来源（声明的分区清单及其摘要）、以及当前观察所属的情境身份。
        它是纯声明，不声称任何学习结果。
        """
        declaration = mechanism_declaration(self.consequence_conditioning)
        if declaration is None:
            return {}
        manifest = self.segment_manifest
        window = self._current_window
        block: dict[str, Any] = {
            **declaration.to_dict(),
            "situation_source": "declared-source-partitions",
            "segment_manifest_path": (None if manifest is None
                                      else manifest.path),
            "segment_manifest_sha256": (None if manifest is None
                                        else manifest.declaration_sha256),
            "current_situation": (None if manifest is None or window is None
                                  else manifest.identity_at(
                                      window.cursor_start)),
        }
        if self.situation_aggregation is not None:
            # 声明式聚合：键怎么拼（诚实写明"它只改键、不改任何权重/判定"）。
            block["situation_aggregation"] = situation_aggregation_declaration(
                self.situation_aggregation)
        if self.situation_fact_source is not None:
            # 声明的情境事实来源（选择侧读哪一份声明事实）。
            block["situation_fact_source"] = situation_fact_source_declaration(
                self.situation_fact_source,
                aggregation=(self.situation_aggregation
                             or SITUATION_AGGREGATION_BY_TARGET_PENDING))
        return {"consequence_conditioning": block}

    def _safe_prefix_check(self) -> bool:
        try:
            return self._sink.prefix_unchanged()
        except Exception:  # noqa: BLE001 - 只读诊断绝不影响主体链
            return False

    # -- 通用身体接口 ---------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._started and not self._closed:
                return
            self._reader.open()
            # 启动即失败闭合：源必须真的含有一个完整窗口，否则"观察"不存在。
            window = self._reader.next_window()
            if window is None:
                self._reader.close()
                raise TextEnvironmentError(
                    f"declared text source {self.stream_spec.path!r} does not "
                    f"contain a complete window of "
                    f"{self.window_codepoints} code points; no observation exists")
            self._current_window = window
            # 第一个窗口就是源的一次**推进**：声明的阅读节奏从这里开始计时。
            self._last_advance_mono_ns = time.monotonic_ns()
            self._read_advances += 1
            self._closed = False
            self._started = True
            self._pending = None
            self._pending_hold = None
            self._emitter_revoked = False
            self._scan_source_locked()
            self._promote_problem_locked()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._reader.close()

    def release_all(self) -> tuple[str, ...]:
        """撤销产出器官：之后任何产出意图（含声明的弃答）都被拒绝（捕获照常）。"""
        with self._lock:
            self._emitter_revoked = True
            self._last_dispatch_reason = "emitter revoked"
        return ()

    def capture(self) -> FramePacket:
        """读出下一个完整观察窗口；流耗尽后停在最后一个窗口（不重复播放）。

        **声明的阅读节奏**（``read_interval_seconds``，缺省不声明）：同一份源的两次
        **推进**之间至少间隔这么久。间隔未到时本帧**不推进游标**——返回当前窗口
        本身（同一份观察，只是源没有前进），扫描 / 自观察 / 事实记账照常执行，
        因此这一帧仍然是这一帧的真实观测，而 ``reads_suppressed`` 如实 +1。

        这里**绝不 sleep**：睡眠会把整个调用线程卡住，让"源没有前进"看起来像
        "世界没有变化"，而真正的等待预算由运行时按声明推导（见
        ``runtime/production.py`` 的 ``_effect_wait_declaration``：声明了慢节奏之后
        "动作后是否有更新观察"的等待随之变长）——本方法只负责让声明生效。
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("text body is not running")
            window = self._terminal_window_locked()
            if self._read_interval_ns and self._last_advance_mono_ns is not None \
                    and time.monotonic_ns() - self._last_advance_mono_ns \
                    < self._read_interval_ns:
                # 声明节奏未到：不推进源（连尝试都不尝试），本帧如实是当前窗口。
                self._reads_suppressed += 1
            else:
                candidate = self._reader.next_window()
                if candidate is not None:
                    window = candidate
                    self._current_window = candidate
                    self._last_advance_mono_ns = time.monotonic_ns()
                    self._read_advances += 1
            # 扫描**读到哪就扫到哪**：上界是当前窗口的 ``cursor_end``（阅读游标），
            # 不是读取器的解码块边界；还没被窗口读到的码位留在读取器缓冲里，等
            # 游标真正走到它们那里再交出来（文件末尾的补记见
            # `_scan_limit_locked`）。所以"一块 4096 码位的语句"不会在第一次
            # capture 时一股脑全部进入题目队列。
            self._scan_source_locked()
            self._promote_problem_locked()
            if window is None:  # pragma: no cover - start() 已保证存在
                raise RuntimeError("text body has no observation window")
            # 声明的 ``"observation-problem"`` 绑定用的**帧账本**：在**服务这一帧的
            # 时刻**记下"这一帧上的当前题"（帧身份 + 窗口游标 + 那一刻的当前题与
            # 汇聚处起点）。帧与题的对应因此是可核对的：题面的源位置必须落在这一帧
            # 的游标区间内（写进判定证据时逐条复算）。未声明这条规则时这一行不执行，
            # 捕获路径逐位不变。
            if self.judged_problem_binding == "observation-problem":
                self._record_observation_frame_locked(window)
            # 单调时钟序号先自增再服务：这一帧的序号 = 含这一帧在内已服务的帧数。
            # 自增位置前移一格对任何既有读数无影响（`stream_facts` 在服务之后读），
            # 但它让"这一帧的序号"只有一个取值（记录与载荷读到同一个数）。
            self._windows_served += 1
            if self.self_observation_contract:
                # **自观察合同**：窗口之外还如实带上"我最近一次耐久产出的符号"与
                # "最近一次已判定产出 + 它的判定"。三者都只来自耐久事实（见
                # `_self_observation_locked`）；没有就是声明的空值码，绝不编造。
                produced, judged, verdict, judged_index, clock = (
                    self._self_observation_locked())
                if self.object_extent_frame_contract:
                    # 第七个合同（§AE = §Z §4.1/§4.2）：在第六条的**全部行**之上另带
                    # 一行**对象长度**（这一帧里属于这个对象的槽位有几个）。它由本
                    # 环境自己的验证器给出（识别出的那道语句的码位数），只给位置，
                    # 不给含义、答案或任何算式规则；这一帧里没有对象时如实写**声明
                    # 空值**，绝不填 0 顶替。
                    payload = pack_object_extent_frame_payload(
                        window.code_points,
                        statement_start=self._statement_frame_start_locked(window),
                        produced_symbol=produced, judged_symbol=judged,
                        verdict=verdict,
                        statement_pending=self._current_problem is not None,
                        judged_record_index=judged_index,
                        observation_clock=clock,
                        object_extent=self._statement_frame_extent_locked(window))
                    payload_kind = TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND
                elif self.timeline_frame_contract:
                    # 第六个合同（§AD = §Z §5.2）：在前五条之上另带两条**位置事实**
                    # ——"这条判定判的是哪条产出"（耐久汇聚处记录下标）与"这一帧被
                    # 服务时的单调时钟序号"。它们让"这一帧带的是哪一刻的事实"本身
                    # 成为可复算的声明事实（帧里的判定维因此**降级为只读事实**，
                    # 不再被任何消费者当作"本条的判定"）。
                    payload = pack_timeline_frame_payload(
                        window.code_points,
                        statement_start=self._statement_frame_start_locked(window),
                        produced_symbol=produced, judged_symbol=judged,
                        verdict=verdict,
                        statement_pending=self._current_problem is not None,
                        judged_record_index=judged_index,
                        observation_clock=clock)
                    payload_kind = TEXT_TIMELINE_FRAME_PAYLOAD_KIND
                elif self.statement_frame_contract:
                    # 第五个合同（§G2）：在前四条之上另带**当前语句的规范相对偏移**
                    # 上的码位与身份值。语句与它的源位置都来自本环境自己的验证器
                    # （同一份识别规则），这里只把"它在这一帧里从第几个码位开始"
                    # 交出去 —— 只给位置与码位，不给含义、答案或任何算式规则。
                    # 语句不在这一帧里（读游标已经走过它）时如实写**声明空值**，
                    # 绝不用别的偏移顶替。
                    payload = pack_statement_frame_payload(
                        window.code_points,
                        statement_start=self._statement_frame_start_locked(window),
                        produced_symbol=produced, judged_symbol=judged,
                        verdict=verdict,
                        statement_pending=self._current_problem is not None)
                    payload_kind = TEXT_STATEMENT_FRAME_PAYLOAD_KIND
                elif self.symbol_identity_contract:
                    # 第四个合同另带一行声明情境码：本帧捕获时环境侧是否有一道
                    # 完整语句当前成立。它与题目账目逐条对得上（见
                    # `production_facts` 的 `problem_history`），不是对主体的推断。
                    payload = pack_symbol_identity_payload(
                        window.code_points, produced_symbol=produced,
                        judged_symbol=judged, verdict=verdict,
                        statement_pending=self._current_problem is not None)
                    payload_kind = TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND
                else:
                    payload = pack_self_observed_payload(
                        window.code_points, produced_symbol=produced,
                        judged_symbol=judged, verdict=verdict)
                    payload_kind = TEXT_SELF_OBSERVATION_PAYLOAD_KIND
                payload_label = TEXT_SELF_OBSERVATION_PAYLOAD_LABEL
            else:
                payload = pack_code_points(window.code_points)
                payload_kind = TEXT_PAYLOAD_KIND
                payload_label = TEXT_PAYLOAD_LABEL
            sequence = FrameSequence(
                source=f"text-stream-cursor:{self._reader.source_identity}",
                value=window.window_index)
            return FramePacket.from_owned_pixels(
                frame_id=window.window_id,
                mono_ns=time.monotonic_ns(),
                pixels=payload,
                source="text-stream-source",
                color_order=payload_label,
                payload_kind=payload_kind,
                # 声明了分区清单时，帧带出**这一段**的声明身份（按窗口首码位的
                # 位置映射；本侧不解析任何内容）。没有声明时是空串，与既有路径
                # 逐位相同。
                target_id=self._window_target_id(window),
                sequence=sequence,
            )

    def _self_observation_locked(
        self,
    ) -> tuple[int | None, int | None, str | None, int | None, int]:
        """``(最近产出码位, 最近已判定产出的码位, 判定, 已判定记录下标, 时钟序号)``。

        规则（声明、可复算，绝不用替代品）：

        1. **最近产出**取自汇聚处里**耐久存在**的那条记录：按它的字节偏移从磁盘
           重读（`SymbolSink.read_record`），逐字段核对摘要。没有记录时如实为
           ``None``。重读失败（文件损坏）**失败闭合**——宁可拒绝一帧，也不给一个
           "看起来对"的符号。
        2. **最近已判定产出 + 判定**取自环境验证器**已经记下的**结论：它记着这次
           判定绑定的是哪条汇聚处记录（``sink_index``），那条记录同样按字节偏移
           重读（产出与判定因此成对、可复算）。还没有任何判定时如实为
           ``(None, None)``。状态必须落在声明的三值里；任何其它取值一律不认。
        3. **两条位置事实（§AD）**：第 4 个返回值是第 2 条那**同一条**记录的下标
           （"这条判定判的是哪条产出"）——它与判定同一个 `_last_verification`
           记录里读出来，因此不可能与判定错位；没有判定时为 ``None``。第 5 个
           返回值是**这一帧的单调时钟序号**（含这一帧在内已服务的帧数）。两个都是
           **位置**，不是含义：本条合同只把"是哪一个"交出去。
        """
        produced: int | None = None
        if self._sink.record_count > 0:
            produced = int(self._sink.read_record(self._sink.record_count - 1).code_point)
        judged: int | None = None
        verdict: str | None = None
        judged_index: int | None = None
        last = self._last_verification
        if isinstance(last, dict):
            status = last.get("status")
            index = last.get("sink_index")
            if isinstance(status, str) \
                    and status in TEXT_SELF_OBSERVATION_VERDICT_CODES \
                    and isinstance(index, int) and not isinstance(index, bool) \
                    and 0 <= index < self._sink.record_count:
                judged = int(self._sink.read_record(index).code_point)
                verdict = status
                judged_index = int(index)
        return produced, judged, verdict, judged_index, int(self._windows_served)

    def _window_target_id(self, window: TextWindow) -> str:
        """这次观察所属**声明分区**的身份，或空串（没有分区声明时）。

        映射规则是纯位置的、可判定的：取窗口**首码位**在源内的绝对位置，在已校验
        的清单里二分查找它所属的段。清单已铺满整条流，位置越界只可能来自"清单或
        读取器不自洽"，那就失败闭合（抛错），绝不给一个近似身份。
        """
        manifest = self.segment_manifest
        if manifest is None:
            return ""
        return manifest.identity_at(window.cursor_start)

    def _self_observation_facts_locked(self) -> dict[str, Any]:
        """自观察通道的只读耐久事实（未声明该合同时为空 dict：旧路径不变）。

        它把"这一帧为什么带这个符号/这个判定"变成可从数据根直接读到的账：
        产出记录下标 + 它的摘要（按字节偏移重读核对），判定状态 + 它绑定的那条
        产出下标。没有产出/没有判定时如实写 ``None``，绝不填 0 顶替。
        """
        if not self.self_observation_contract:
            return {}
        index = self._sink.record_count - 1
        produced: dict[str, Any] | None = None
        if index >= 0:
            try:
                record = self._sink.read_record(index)
            except Exception as exc:  # noqa: BLE001 - 读不到耐久产出就如实说读不到
                produced = {"record_index": index, "durable": False,
                            "reason": f"{type(exc).__name__}: {exc}"}
            else:
                produced = {
                    "record_index": record.index,
                    "code_point": record.code_point,
                    "code_point_hex": hex(record.code_point),
                    "record_sha256": record.record_sha256,
                    "durable": True,
                }
        judged: dict[str, Any] | None = None
        last = self._last_verification
        if isinstance(last, dict) and isinstance(last.get("status"), str) \
                and last.get("status") in TEXT_SELF_OBSERVATION_VERDICT_CODES:
            judged_index = last.get("sink_index")
            if isinstance(judged_index, int) and not isinstance(judged_index, bool) \
                    and 0 <= judged_index < self._sink.record_count:
                try:
                    judged_record = self._sink.read_record(judged_index)
                except Exception as exc:  # noqa: BLE001 - 读不到就如实说读不到
                    judged = {"sink_index": judged_index, "durable": False,
                              "status": last.get("status"),
                              "reason": f"{type(exc).__name__}: {exc}"}
                else:
                    judged = {
                        "sink_index": judged_record.index,
                        "code_point": judged_record.code_point,
                        "code_point_hex": hex(judged_record.code_point),
                        "record_sha256": judged_record.record_sha256,
                        "durable": True,
                        "status": last.get("status"),
                        "problem_id": last.get("problem_id"),
                    }
        identity = bool(self.symbol_identity_contract)
        if self.object_extent_frame_contract:
            payload_kind = TEXT_OBJECT_EXTENT_FRAME_PAYLOAD_KIND
        elif self.timeline_frame_contract:
            payload_kind = TEXT_TIMELINE_FRAME_PAYLOAD_KIND
        elif self.statement_frame_contract:
            payload_kind = TEXT_STATEMENT_FRAME_PAYLOAD_KIND
        elif identity:
            payload_kind = TEXT_SYMBOL_IDENTITY_PAYLOAD_KIND
        else:
            payload_kind = TEXT_SELF_OBSERVATION_PAYLOAD_KIND
        if self.object_extent_frame_contract:
            payload_rows = (self.window_codepoints
                            + TEXT_OBJECT_EXTENT_FRAME_TOTAL_ROWS)
        elif self.timeline_frame_contract:
            payload_rows = (self.window_codepoints
                            + TEXT_TIMELINE_FRAME_TOTAL_ROWS)
        elif self.statement_frame_contract:
            payload_rows = (self.window_codepoints
                            + TEXT_STATEMENT_FRAME_TOTAL_ROWS)
        elif identity:
            payload_rows = (self.window_codepoints
                            + TEXT_SYMBOL_IDENTITY_TOTAL_ROWS)
        else:
            payload_rows = self_observed_payload_rows(self.window_codepoints)
        block: dict[str, Any] = {
            "contract": self.encoding_contract,
            "payload_kind": payload_kind,
            "payload_rows": payload_rows,
            "world_rows": self.window_codepoints,
            "absent_code": TEXT_SELF_OBSERVATION_ABSENT_CODE,
            "produced_symbol": produced,
            "judged": judged,
        }
        if self.timeline_frame_contract:
            # §AD：这一帧的**两条位置事实**（原始整数；与载荷里的两条位置行、
            # 与帧账本里的两条取值是同一个数）。没有判定/没有序号时如实 None。
            _, _, _, position_index, position_clock = (
                self._self_observation_locked())
            block["position_facts"] = {
                "schema": "dn-frame-position-fact-v1",
                TEXT_TIMELINE_FRAME_JUDGED_RECORD_DIMENSION: position_index,
                TEXT_TIMELINE_FRAME_OBSERVATION_CLOCK_DIMENSION: position_clock,
                "meaning": ("which durable sink record the carried verdict judged, "
                            "and the monotonic ordinal of this served frame; "
                            "positions only, no meaning, no answer"),
            }
            if self.object_extent_frame_contract:
                # §AE：同一块里的**对象长度**（原始整数；与载荷里那一行、与帧账本里
                # 那一格是同一个数）。它由本环境自己的验证器给出（识别出的那道语句
                # 的码位数），没有对象时如实 None。
                block["position_facts"][TEXT_OBJECT_EXTENT_DIMENSION] = (
                    self._statement_frame_extent_locked(self._current_window))
                block["position_facts"]["object_extent_source"] = (
                    "declared-object-extent (this environment's own verifier)")
        if identity:
            # 声明情境事实：本帧捕获时环境侧"有一道完整语句当前成立"与否，连同
            # 那道语句自己的身份（可从题目账目逐条核对），绝不是一个推断。
            problem = self._current_problem
            block["situation"] = {
                "dimension": "situation_statement_pending",
                "statement_pending": problem is not None,
                "situation_code": (TEXT_SITUATION_STATEMENT_PENDING
                                   if problem is not None
                                   else TEXT_SITUATION_NO_STATEMENT),
                "current_problem_id": None if problem is None else problem.problem_id,
                "current_problem_statement": (None if problem is None
                                              else problem.statement),
            }
        return {"self_observation": block}

    def _segment_facts_locked(self) -> dict[str, Any]:
        """本环境声明的分区清单事实（未声明时为空 dict：旧路径的 facts 不变）。"""
        manifest = self.segment_manifest
        if manifest is None:
            return {}
        window = self._current_window
        return {
            "segment_manifest_path": manifest.path,
            "segment_manifest_sha256": manifest.declaration_sha256,
            "segment_count": len(manifest.segments),
            "current_segment_identity": (
                None if window is None
                else manifest.identity_at(window.cursor_start)),
        }

    def _terminal_window_locked(self) -> TextWindow | None:
        return self._current_window

    @staticmethod
    def _validate_code_point(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("code point must be an integer")
        if value < 0 or value > 0x10FFFF:
            raise ValueError("code point is outside the Unicode scalar range")
        if 0xD800 <= value <= 0xDFFF:
            raise ValueError("code point is a surrogate, not a scalar value")
        return int(value)

    def dispatch_intent(self, intent: ActionIntent, *, action_id: str) -> bool:
        """接受一次动作意图：产出符号（把码位 append 进汇聚处），或声明的弃答。

        弃答（``hold``，只有声明了它才在动作域里）**绝不往汇聚处追加任何字节**：
        它是一次真实的、可核对的转移——环境按自己记下的派发时刻事实（那一刻是否
        有一道完整语句当前成立）判定"该等就等"还是"有题却什么都没写"，判定结论
        恒为 ``INCONCLUSIVE``（弃答不是成功）。
        """
        if not isinstance(intent, ActionIntent):
            self._reject("intent is not an ActionIntent")
            return False
        if not isinstance(action_id, str) or not action_id.strip():
            self._reject("action_id must be a non-empty string")
            return False
        if intent.action_type == HOLD_ACTION_TYPE:
            return self._dispatch_hold(intent, action_id=str(action_id))
        if intent.action_type != EMIT_ACTION_TYPE:
            self._reject(f"unsupported action: {intent.action_type!r}")
            return False
        parameters = dict(intent.parameters)
        extra = set(parameters) - {_CODE_POINT_PARAMETER}
        if extra:
            self._reject(f"unknown parameter(s) {sorted(extra)}")
            return False
        if _CODE_POINT_PARAMETER not in parameters:
            self._reject(f"missing required parameter {_CODE_POINT_PARAMETER!r}")
            return False
        try:
            code_point = self._validate_code_point(parameters[_CODE_POINT_PARAMETER])
        except ValueError as exc:
            self._reject(f"invalid {_CODE_POINT_PARAMETER}: {exc}")
            return False
        with self._lock:
            if self._closed:
                self._reject("body is closed")
                return False
            if self._emitter_revoked:
                self._reject("emitter is revoked")
                return False
            if self._pending is not None or self._pending_hold is not None:
                in_flight = (self._pending.action_id if self._pending is not None
                             else self._pending_hold.action_id)
                self._reject(f"an action is already in flight: {in_flight}")
                return False
            problem = self._current_problem
            sink_start = self._current_problem_sink_start
            # 声明的**判定绑定**（缺省 = 派发时刻的当前题，上面两行就是今天的行为，
            # 逐位不变）。声明 ``"goal-segment-problem"`` 之后：这次产出绑到**这一次
            # 选择读到的目标段所属的那道题**（连同它成为当前题时记下的汇聚处起点），
            # 于是目标段指向的题与被判定的题是同一道。目标段这一次没声明（缺失）时
            # **如实回落到当前题**并把回落写进账目——绝不用上一次的目标段顶替。
            # 声明 ``"observation-problem"`` 之后：这次产出绑到**这一次选择所依据的
            # 那一帧观察**对应的当前题——选择读过身体时是那一读时刻标出的帧（连同
            # 那一帧上的当前题与它的汇聚处起点）；这一次选择没有读身体时是身体最近
            # 一次作为转移后观察交出去的帧（主体状态就是从它更新的）。两处都取不到、
            # 或那一帧上没有完整语句时**如实回落**到当前题并把回落原因写进账目。
            binding_reason = "current-at-dispatch"
            remembered: tuple[Any, int] | None = None
            consumed_selection_frame = False
            observation_frame: dict[str, Any] | None = None
            if self.judged_problem_binding != DEFAULT_JUDGED_PROBLEM_BINDING:
                # **唯一实现**（读侧同一个函数）：这一次产出落在哪道题上。
                binding = self._judged_problem_for_production_locked()
                problem = binding["problem"]
                sink_start = int(binding["sink_start_index"])
                binding_reason = binding["reason"]
                remembered = binding["remembered"]
                consumed_selection_frame = bool(binding["consumed_selection_frame"])
                observation_frame = binding["observation_frame"]
                self._judged_binding_counts[binding_reason] += 1
                # 判定自己落账的那道题的**内容摘要**：写侧（耐久证据条目的绑定键）
                # 直接照抄这里，不再自己算第二遍（§F/F2：同一件事一份实现）。
                statement_digest = (
                    None if problem is None
                    else problem_identity_for_statement(problem.statement))
                self._last_judged_binding = {
                    "rule": self.judged_problem_binding,
                    "reason": binding_reason,
                    "problem_id": None if problem is None else problem.problem_id,
                    "statement": None if problem is None else problem.statement,
                    "statement_digest": statement_digest,
                    "sink_start_index": int(sink_start),
                    "current_problem_id": (
                        None if self._current_problem is None
                        else self._current_problem.problem_id),
                    "is_the_current_problem": (
                        problem is not None and self._current_problem is not None
                        and problem.problem_id == self._current_problem.problem_id),
                    # ``"observation-problem"`` 的证据块逐字保留（它的键集合与
                    # 改动前相同）：帧身份 / 游标 / 那一帧上的题与"题面是否真的落在
                    # 这一帧里" / 帧来自哪一处。
                    **({} if self.judged_problem_binding
                       != "observation-problem" else {
                        "observation_frame": observation_frame,
                        "observation_frame_source": (
                            None if observation_frame is None
                            else ("selection-read" if consumed_selection_frame
                                  else "settled-transition-after-observation")),
                    }),
                }
            try:
                record = self._sink.append(
                    action_id=action_id, code_point=code_point,
                    mono_ns=time.monotonic_ns())
            except Exception as exc:  # noqa: BLE001 - 失败闭合：没有产出就没有动作
                self._reject(
                    f"append-only sink refused the production: "
                    f"{type(exc).__name__}: {exc}")
                return False
            self._productions += 1
            self._pending = _PendingEmit(
                action_id=str(action_id),
                code_point=code_point,
                sink_index=record.index,
                problem=problem,
                sink_start_index=sink_start,
                dispatched_mono_ns=time.monotonic_ns(),
                dispatched_sequence=self._reader_sequence(),
            )
            # 目标段所属的那道题**只在这次产出真的被接受之后**才被消费掉：被拒绝的
            # 派发（汇聚处拒绝、已在飞）不消费它，重试仍然绑同一道题，绝不因为一次
            # 失败就悄悄改成"绑当前题"。声明的 ``"observation-problem"`` 下标出的
            # 那一帧同理：只在产出真的被接受之后消费一次。
            if remembered is not None:
                self._goal_segment_problem = None
            if consumed_selection_frame:
                self._selection_observation = None
            self._last_dispatch_reason = (
                f"produced code point {code_point:#x} into the append-only sink "
                f"(record {record.index}); consequence unverified")
            return True

    def _dispatch_hold(self, intent: ActionIntent, *, action_id: str) -> bool:
        """接受一次**不产出**：只记下派发时刻的事实，绝不写汇聚处。

        规则（声明、可复算）：

        - 没有声明弃答动作（``abstain_action``）时，``hold`` 不在动作域里：拒绝，
          并且理由与"未知动作"同一条（绝不悄悄接受一个没声明的动作）；
        - ``hold`` **没有参数**：带任何参数（含 ``codepoint``）一律失败闭合；
        - 接受时只写下派发时刻的事实：是否有一道完整语句当前成立、那道语句自己的
          身份、当时汇聚处的记录数、派发时的窗口游标。**汇聚处一个字节都不追加**
          （``_productions`` 也不动）。
        """
        if self.abstain_action != HOLD_ACTION_TYPE:
            self._reject(f"unsupported action: {intent.action_type!r}")
            return False
        parameters = dict(intent.parameters)
        if parameters:
            self._reject(
                f"{HOLD_ACTION_TYPE} declares no parameters; refusing "
                f"{sorted(parameters)}")
            return False
        with self._lock:
            if self._closed:
                self._reject("body is closed")
                return False
            if self._emitter_revoked:
                self._reject("emitter is revoked")
                return False
            if self._pending is not None or self._pending_hold is not None:
                in_flight = (self._pending.action_id if self._pending is not None
                             else self._pending_hold.action_id)
                self._reject(f"an action is already in flight: {in_flight}")
                return False
            problem = self._current_problem
            self._pending_hold = _PendingHold(
                action_id=str(action_id),
                statement_pending=problem is not None,
                problem_id=None if problem is None else problem.problem_id,
                problem_statement=None if problem is None else problem.statement,
                problem_sink_start_index=self._current_problem_sink_start,
                sink_records_at_dispatch=self._sink.record_count,
                dispatched_mono_ns=time.monotonic_ns(),
                dispatched_sequence=self._reader_sequence(),
            )
            self._last_dispatch_reason = (
                "produced nothing (declared abstention); the dispatch-time fact "
                f"is statement_pending={self._pending_hold.statement_pending}; "
                "the append-only sink was not written")
            return True

    def _reader_sequence(self) -> "FrameSequence | None":
        window = self._current_window
        if window is None:
            return None
        return FrameSequence(
            source=f"text-stream-cursor:{self._reader.source_identity}",
            value=window.window_index)

    def _reject(self, reason: str) -> None:
        with self._lock:
            self._last_dispatch_reason = reason

    def continue_episode(self) -> bool:
        """一条连续的文字流没有终局续局：不声明、不执行。"""
        return False

    def abandon_in_flight(self, reason: str) -> bool:
        """释放一条已接受、但主体没等到转移的产出意图（不撤销产出）。

        那条符号**已经**按自己的字节偏移持久写进 append-only 汇聚处，本方法绝不
        删除它、也绝不改判定——主体已经把这次动作如实记成 ``outcome=UNKNOWN``、
        无学分、无 episode。被解除的只是"还在飞"的记账：留着它，之后每一次产出
        意图都会被 ``an action is already in flight`` 拒掉（真机
        ``data/text-pilot-4`` 正是这样把 600 个循环全空转掉的）。
        """
        with self._lock:
            pending = self._pending
            if pending is not None:
                self._pending = None
                self._abandoned_in_flight += 1
                self._last_abandoned = {
                    "action_id": pending.action_id,
                    "action": EMIT_ACTION_TYPE,
                    "code_point": pending.code_point,
                    "sink_index": pending.sink_index,
                    "reason": str(reason),
                }
                self._last_dispatch_reason = (
                    f"in-flight intent abandoned: {reason}; the production at sink "
                    f"record {pending.sink_index} stays durable")
                return True
            hold = self._pending_hold
            if hold is None:
                return False
            self._pending_hold = None
            self._abandoned_in_flight += 1
            self._last_abandoned = {
                "action_id": hold.action_id,
                "action": HOLD_ACTION_TYPE,
                "statement_pending": hold.statement_pending,
                "problem_id": hold.problem_id,
                "reason": str(reason),
            }
            self._last_dispatch_reason = (
                f"in-flight abstention abandoned: {reason}; it produced nothing "
                "and the dispatch-time fact stays recorded here")
        return True

    def poll_transition(self, mono_ns: int) -> BodyTransition | None:
        with self._lock:
            if self._closed:
                return None
            hold = self._pending_hold
            if hold is not None:
                if mono_ns - hold.dispatched_mono_ns < self.motion_period_ns:
                    return None
                self._pending_hold = None
                hold_transition_id = (
                    f"text-transition:{hold.action_id}:{HOLD_ACTION_TYPE}")
                self._issued_holds[hold_transition_id] = _IssuedHold(
                    action_id=hold.action_id,
                    statement_pending=hold.statement_pending,
                    problem_id=hold.problem_id,
                    problem_statement=hold.problem_statement,
                    problem_sink_start_index=hold.problem_sink_start_index,
                    sink_records_at_dispatch=hold.sink_records_at_dispatch,
                    dispatched_mono_ns=hold.dispatched_mono_ns,
                    dispatched_sequence=hold.dispatched_sequence)
                return BodyTransition(
                    transition_id=hold_transition_id,
                    action=HOLD_ACTION_TYPE,
                    effective_action=HOLD_ACTION_TYPE,
                    reward=0.0,
                    terminal=False,
                    terminal_reason=None,
                    reason=(f"nothing was produced (declared abstention, "
                            f"statement_pending={hold.statement_pending}); the "
                            "append-only sink was not written and the abstention "
                            "fact is unverified"),
                    frame_ids=(),
                    action_lifecycle_id=hold.action_id,
                    native=hold,
                    observation_floor=hold.dispatched_sequence)
            pending = self._pending
            if pending is None:
                return None
            if mono_ns - pending.dispatched_mono_ns < self.motion_period_ns:
                return None
            self._pending = None
            transition_id = (
                f"text-transition:{pending.action_id}:{pending.sink_index}")
            self._issued[transition_id] = _IssuedTransition(
                action_id=pending.action_id,
                code_point=pending.code_point,
                sink_index=pending.sink_index,
                problem=pending.problem,
                sink_start_index=pending.sink_start_index,
                dispatched_mono_ns=pending.dispatched_mono_ns,
                dispatched_sequence=pending.dispatched_sequence)
        return BodyTransition(
            transition_id=transition_id,
            action=EMIT_ACTION_TYPE,
            effective_action=EMIT_ACTION_TYPE,
            reward=0.0,
            terminal=False,
            terminal_reason=None,
            reason=(f"symbol appended to the declared sink "
                    f"(record {pending.sink_index}); effect unverified"),
            frame_ids=(),
            action_lifecycle_id=pending.action_id,
            native=pending,
            # 派发时刻**已经读到**的窗口游标：本环境的因果规则要求动作后观察
            # 严格晚于它（`_causal_bracket`）。它是观察事实，交给主体侧的等待以
            # 同一个下界判定"动作后观察"，不再拿更旧的缓存前帧当门槛。
            observation_floor=pending.dispatched_sequence)

    # -- 环境自己的语义：从原始流里维持"当前这道题" --------------------------
    def _scan_limit_locked(self) -> int:
        """扫描上界 = **已读到的位置**（当前窗口的 ``cursor_end``），但绝不超过
        **实际已解码**的位置。

        这就是"阅读游标"：窗口读到第几个码位，语义扫描就看到第几个码位；读取器
        为了组窗而提前解码的码位留在交接缓冲里，等游标走到它们那里再交出来。

        为什么还要取与实际已解码数的较小者：声明 ``advance > window`` 时（跳过
        窗口之间的码位），读取器只按"凑够一窗"解码、按步进丢弃，于是窗口的**声明
        位置** ``index × advance + window`` 可以跑到实际解码位置之前；把还没解码
        的码位当成"已读到"会凭空推进扫描游标，绝不允许。取较小者仍是单调不减的
        （两个被取量都单调不减），因此不会发生回退。

        源已经读到末尾（不可能再有下一个完整窗口）时，最后一批已解码、却永远不
        构成完整窗口的码位同样要交给扫描——这正是既有的"文件末尾补记"语义（源
        末尾的语句不会被无声吃掉），因此此时上界取读取器已解码的总数。
        """
        window = self._current_window
        if window is None:
            raise TextEnvironmentError(
                "no observation window exists to bound the semantic scan by")
        decoded = self._reader.decoded_codepoints
        if self._reader.exhausted:
            return decoded
        return min(int(window.cursor_end), decoded)

    def _scan_source_locked(self) -> None:
        """把**阅读游标以内**新读出的码位交给本环境的语义规则扫描。

        取用上界是当前窗口的 ``cursor_end``（见 `_scan_limit_locked`），读取器
        **按绝对位置截断**后交给本侧（``take_new_symbols_until``）：一块 4096
        码位不再在第一次 capture 时一次性扫完，语句在它的最后一个码位被读进窗口
        的那一次捕获才进入题目队列。被有界缓冲丢弃的码位（``dropped``）与旧路径
        同一条账，任何丢弃都进入 ``scan_skipped_codepoints``（可诊断），绝不静默。

        分段的边界同样会切断语句记号（``"7+"`` / ``"5"``）：未完成的尾部记号被
        交给验证器自己的 ``split_complete_prefix`` 判出来并保留下来，与下一段拼接
        后再扫描，因此跨段语句仍然会被识别。保留量由验证器声明的记号长度上界推导；
        超过上界的尾部（不可能构成语句）被丢弃并计数。
        """
        start, new_symbols, dropped = self._reader.take_new_symbols_until(
            self._scan_limit_locked())
        if dropped:
            self._scan_skipped_codepoints += dropped
        self._scan_sources_scanned += 1
        if not new_symbols and not self._scan_carry:
            return
        # 扫描器由**声明**决定：声明了两步链式题就用链式扫描器（它的记号边界比
        # 基础验证器多出声明的分隔符与"上一个结果"记号，否则 `3+4;?` 会被当成
        # 已完成的前缀、链被无声切成两半）；未声明时就是基础验证器（逐位不变）。
        scanner = self.chain_scanner if self.chain_scanner is not None \
            else self._verifier
        carry_before = self._scan_carry
        text_start = max(0, start - len(carry_before))
        combined = "".join(
            chr(code_point) for code_point in (*carry_before, *new_symbols))
        complete, carry_text = scanner.split_complete_prefix(combined)
        self._scan_carry = tuple(ord(char) for char in carry_text)
        if self._reader.exhausted and self._scan_carry:
            # 源已经结束：最后一个记号由"文件末尾"终止，因此它此刻是**完整的**
            # 记号（例如源正好以 "7+5" 收尾）。不把它补进扫描，源末尾的语句就会
            # 被无声吃掉。
            complete = complete + "".join(
                chr(code_point) for code_point in self._scan_carry)
            self._scan_carry = ()
        carry_limit = scanner.token_carry_limit
        if len(self._scan_carry) > carry_limit:
            # 比"语句记号"的上界还长的未完成尾部：只有最后 ``carry_limit`` 个码位
            # 还可能属于一个以分段边界结尾的记号，更早的部分不可能构成语句。丢弃
            # 的那部分**如实计数**，既不无限增长、也不无声消失。
            surplus = len(self._scan_carry) - carry_limit
            self._scan_carry_dropped += surplus
            self._scan_carry = self._scan_carry[surplus:]
        self._scan_scanned_codepoints += len(new_symbols)
        if not complete:
            return
        if self.chain_scanner is not None:
            found: tuple[Any, ...] = self.chain_scanner.tasks_in(
                complete, start_index=self._problems_seen,
                position_offset=text_start)
        else:
            found = self._verifier.problems_in(
                complete, start_index=self._problems_seen,
                position_offset=text_start)
        for task in found:
            if len(self._problem_queue) >= self._problem_queue_limit:
                self._problems_dropped += 1
            else:
                self._problem_queue.append(task)
            self._problems_seen = task_index(task) + 1

    def _acquire_problem_locked(self, problem: MathProblem) -> None:
        self._current_problem = problem
        self._current_problem_sink_start = self._sink.record_count

    # -- 统一"当前题"的读取面（普通语句 / 两步链；判定规则各自一份实现） ---------
    def _task_canonical_answer(self, task: Any) -> str:
        """一道题的**规范答案串**（普通语句 = 环境算出的答案；两步链 = 两步答案
        按步骤顺序拼接）。未声明链式题时逐字等于 ``verifier.canonical_answer``。"""
        if isinstance(task, MathChainTask):
            if self.chain_scanner is None:  # pragma: no cover - 构造时已配对
                raise TextEnvironmentError(
                    "a chain task exists without a declared chain scanner")
            return self.chain_scanner.combined_answer(task)
        return self._verifier.canonical_answer(task)

    def _task_judge(self, task: Any, produced: Iterable[int]
                    ) -> tuple[str, str, dict[str, Any] | None]:
        """判定一次产出：``(status, reason, chain_steps|None)``。

        普通语句走既有验证器（逐位不变）；两步链走链式判定（两步各自的规范答案
        由环境自己算，第二步**只用环境自己的第一步答案**）。两条路径返回的状态
        取值域相同（``VERIFIED`` / ``FAILED`` / ``INCONCLUSIVE``），判定语义一字
        未改，只是链式题多出一份逐步理由。
        """
        if isinstance(task, MathChainTask):
            if self.chain_scanner is None:  # pragma: no cover - 构造时已配对
                raise TextEnvironmentError(
                    "a chain task exists without a declared chain scanner")
            status, reason, steps = self.chain_scanner.judge(task, produced)
            return status, reason, steps
        status, reason = self._verifier.judge(task, produced)
        return status, reason, None

    def _record_chain_verdict_locked(self, steps: dict[str, Any]) -> None:
        """链式题判定账目（只在声明了链式题时调用；不改任何判定）。"""
        step1 = str((steps.get("step1") or {}).get("status"))
        step2 = str((steps.get("step2") or {}).get("status"))
        self._chains_judged += 1
        if step1 == "VERIFIED":
            self._chain_first_step_verified += 1
        if step2 in ("VERIFIED", "FAILED"):
            self._chain_second_step_written += 1
        if step2 == "VERIFIED":
            self._chain_second_step_verified += 1
        self._last_chain_verification = {
            "step1": dict(steps.get("step1") or {}),
            "step2": dict(steps.get("step2") or {}),
            "combined_canonical_answer": steps.get("combined_canonical_answer"),
            "produced_symbols": steps.get("produced_symbols"),
            "chains_judged": self._chains_judged,
            "first_step_verified": self._chain_first_step_verified,
            "second_step_written": self._chain_second_step_written,
            "second_step_verified": self._chain_second_step_verified,
        }

    def _record_superseded_locked(self, problem: MathProblem, reason: str) -> None:
        """把一道"被更新语句取代、还没等到裁定"的题如实记进审计（不遗忘）。"""
        self._problem_history.append({
            "problem_id": problem.problem_id,
            "statement": problem.statement,
            "canonical_answer": self._task_canonical_answer(problem),
            "status": "UNANSWERED",
            "reason": reason,
            "sink_start_index": self._current_problem_sink_start,
            "sink_end_index": self._sink.record_count,
        })
        del self._problem_history[:-32]
        self._problems_unanswered += 1

    def _promote_problem_locked(self) -> None:
        """把**最近读出的**语句设为当前题（按读取进度推进，与产出解耦）。

        规则（声明、可复算）：一道语句被完整读出后即成为当前题；读出更晚的语句
        就取代它。被取代的题若还没有裁定，如实记进题目历史（``UNANSWERED``）并
        计入 ``problems_unanswered``。判定规则本身一字未改：主体产出仍然只按
        **派发时绑定的那道题**判定；本方法改变的只是"当前题"如何随时间（读取
        进度）让位，因此第一道题不可能再永久占位，而它也不会被遗忘。
        """
        if not self._problem_queue:
            return
        if self.current_task_rule == "pinned-until-judged" \
                and self._current_problem is not None:
            # 声明的当前题规则：当前题**只在被判定后**才推进。读出的更晚语句留在
            # 队列里（容量满时按既有规则丢弃并如实计数），等当前题被 VERIFIED/
            # FAILED 关闭后由下面既有的"取最新"路径接手。这条规则只决定"环境把
            # 哪道题当成当前题"，不读产出、不改任何判定规则。
            return
        # 同一段里更早识别出的语句从没当过当前题：它们同样进入审计。
        while len(self._problem_queue) > 1:
            older = self._problem_queue.pop(0)
            self._record_superseded_locked(
                older, "a newer statement was read in the same scan")
        newest = self._problem_queue.pop(0)
        if self._current_problem is not None:
            self._record_superseded_locked(
                self._current_problem, "a newer statement was read")
        self._acquire_problem_locked(newest)

    def _close_problem_locked(self, status: str) -> None:
        problem = self._current_problem
        if problem is None:
            return
        self._problem_history.append({
            "problem_id": problem.problem_id,
            "statement": problem.statement,
            "canonical_answer": self._task_canonical_answer(problem),
            "status": status,
            "sink_start_index": self._current_problem_sink_start,
            "sink_end_index": self._sink.record_count,
        })
        del self._problem_history[:-32]
        self._current_problem = None
        if status in ("VERIFIED", "FAILED"):
            # 这道题已经拿到裁定：记进"已判定题身份"账（只在声明
            # ``"observation-problem"`` 时写），供绑题规则识别过期帧。
            self._remember_judged_problem_locked(problem)
            self._promote_problem_locked()

    def _record_verdict_locked(self, problem: MathProblem, status: str,
                               sink_start_index: int) -> None:
        """给一道**已不是当前题**的语句补记真实裁定（迟到的答案不丢）。"""
        self._problem_history.append({
            "problem_id": problem.problem_id,
            "statement": problem.statement,
            "canonical_answer": self._task_canonical_answer(problem),
            "status": status,
            "late_verdict": True,
            "sink_start_index": int(sink_start_index),
            "sink_end_index": self._sink.record_count,
        })
        del self._problem_history[:-32]
        if status in ("VERIFIED", "FAILED"):
            # 迟到的裁定同样是"这道题已经判过"：记进已判定题身份账（只在声明
            # ``"observation-problem"`` 时写），供绑题规则识别过期帧。
            self._remember_judged_problem_locked(problem)

    def verify_transition(
        self, transition: BodyTransition, *, before: FramePacket,
        after: FramePacket,
    ) -> TransitionEvidence:
        """本环境自己的独立判定：核对产出耐久事实 + 因果夹逼 + 算术对错。

        验证规则完全在本侧；主体只收到结论。任何一步不能诚实成立时结论是
        ``INCONCLUSIVE`` 并带稳定理由，绝不替环境编一个判定。

        声明的弃答（``hold``）走**另一条**判定路径（:meth:`_verify_hold`）：它没有
        产出可核对，结论**恒为** ``INCONCLUSIVE``——弃答不是成功，本方法绝不会给
        它任何 VERIFIED/FAILED，也绝不会给它学分。
        """
        with self._lock:
            # 声明的 ``"observation-problem"`` 绑定：这一条转移的**后观察帧**就是
            # 主体状态下一次更新所用的那一帧（运行时把 before/after 交给核心，after
            # 成为状态），因此在任何判定分支之前如实记下它——记不下就记"查不到"，
            # 绝不因为判定是 INCONCLUSIVE 就把它当成没发生过。未声明这条规则时这一行
            # 不执行，验证路径逐位不变。
            self._record_settled_observation_locked(after)
        native = getattr(transition, "native", None)
        if isinstance(native, _PendingHold):
            return self._verify_hold(transition, before=before, after=after)
        if not isinstance(native, _PendingEmit):
            raise TypeError(
                "text verifier requires the native transition produced by this body")
        with self._lock:
            issued = self._issued.get(transition.transition_id)
        if issued is None:
            raise ValueError(
                "transition is not an issued record of this body: "
                f"{transition.transition_id!r}")
        if native.action_id != issued.action_id \
                or transition.action_lifecycle_id != issued.action_id:
            raise ValueError("transition action identity does not match the issue")
        if transition.action != EMIT_ACTION_TYPE \
                or transition.effective_action != EMIT_ACTION_TYPE:
            raise ValueError("transition action does not match the declared domain")
        # 声明的产出侧事实在**任何**结算路径上都要如实带上（它是派发时刻的事实，
        # 与这次判定成不成立无关）；未声明时返回空 dict，下面逐位与改动前相同。
        void_block = self._void_fact_locked(issued)
        before_ref, after_ref = before.evidence_ref, after.evidence_ref
        # 产出必须**耐久存在**：按字节偏移从磁盘重读那条记录。
        try:
            durable = self._sink.read_record(issued.sink_index)
        except Exception as exc:  # noqa: BLE001 - 读不到耐久产出 = 不判定
            return self._inconclusive(
                before, after,
                f"produced symbol is not durable at sink record "
                f"{issued.sink_index}: {type(exc).__name__}: {exc}",
                transition, issued, extra=void_block)
        if durable.action_id != issued.action_id \
                or durable.code_point != issued.code_point:
            return self._inconclusive(
                before, after,
                "durable sink record does not match the issued production",
                transition, issued, extra=void_block)
        bracket = self._causal_bracket(issued.dispatched_sequence, before, after)
        if bracket is not None:
            return self._inconclusive(before, after, bracket,
                                      transition, issued, extra=void_block)
        problem = issued.problem
        if problem is None:
            return self._inconclusive(
                before, after,
                "no complete statement from the raw stream was current when this "
                "symbol was produced; there is nothing the environment may judge",
                transition, issued, extra=void_block)
        produced = self._sink.code_points_since(issued.sink_start_index)
        status, reason, chain_steps = self._task_judge(problem, produced)
        with self._lock:
            if status in ("VERIFIED", "FAILED"):
                if self._current_problem is not None \
                        and self._current_problem.problem_id == problem.problem_id:
                    # 答对/答错关闭当前题；未答完（前缀/无产出）保持当前题不变——
                    # 当前题的让位由**读取进度**决定（`_promote_problem_locked`），
                    # 不再由产出决定，因此它不会永久占位。
                    self._close_problem_locked(status)
                else:
                    # 判定绑定在派发时的那道题上；它可能已被更晚读出的语句取代。
                    # 迟到的真实裁定如实补记，绝不因为"当前题换人"而丢掉。
                    self._record_verdict_locked(problem, status,
                                                issued.sink_start_index)
            if chain_steps is not None:
                self._record_chain_verdict_locked(chain_steps)
            self._last_verification = {
                "status": status,
                "problem_id": problem.problem_id,
                "statement": problem.statement,
                "canonical_answer": self._task_canonical_answer(problem),
                "produced_code_points": list(produced),
                "produced_digest": self._sink.produced_sequence_digest,
                "sink_index": issued.sink_index,
                "sink_record_sha256": durable.record_sha256,
                "sink_records": self._sink.record_count,
                "sink_head_sha256": self._sink.head_sha256,
                "source_identity": self._reader.source_identity,
            }
        return TransitionEvidence(
            before=before, after=after, action=EMIT_ACTION_TYPE,
            verification_status=status, reason=reason, reward=0.0,
            terminal=False, terminal_reason=None,
            evidence_refs=(
                f"sink-record:{issued.sink_index}:{durable.record_sha256[:16]}",
                transition.transition_id, before_ref, after_ref),
            metadata={
                "verifier": MATH_VERIFIER_ID,
                "verifier_declaration": verifier_declaration(
                    operators=self._verifier.operators,
                    operand_digit_limit=self._verifier.operand_digit_limit),
                "problem_id": problem.problem_id,
                "statement": problem.statement,
                "independent_answer": self._task_canonical_answer(problem),
                "produced_code_points": list(produced),
                "produced_symbols": "".join(
                    chr(code_point) for code_point in produced),
                "sink": {
                    "path": self.sink_path,
                    "record_index": issued.sink_index,
                    "record_sha256": durable.record_sha256,
                    "records": self._sink.record_count,
                    "head_sha256": self._sink.head_sha256,
                    "prefix_unchanged": self._safe_prefix_check(),
                },
                "source": {
                    "path": self.stream_spec.path,
                    "source_identity": self._reader.source_identity,
                    "observation_source": self.observation_source,
                },
                "causal_order_proof": "text-window-cursor-sequence",
                "task_credit": False,
                **({} if chain_steps is None else {
                    "chain_task": self._chain_task_evidence(problem,
                                                            chain_steps),
                }),
                # 声明的判定绑定：这次产出绑到了哪道题、是不是派发那一刻的当前题
                # （未声明这条规则时这个键根本不出现，证据逐字节不变）。
                **({} if self._last_judged_binding is None
                   else {"judged_problem_binding": dict(self._last_judged_binding)}),
                **void_block,
            },
        )

    def _chain_task_evidence(self, task: Any, steps: dict[str, Any]
                             ) -> dict[str, Any]:
        """链式题这次判定的**证据块**（题身份、两步的规范答案、每步的理由与状态）。

        只在声明了两步链式题时才出现。它全部来自环境自己的算术与本次产出（可复算、
        可对账），第二步的左操作数逐字写明"环境自己第一步的规范答案"，**不是**主体
        写出来的任何符号。
        """
        if self.chain_task_record is None:  # pragma: no cover - 调用点已保证
            raise TextEnvironmentError(
                "chain evidence exists without a declared chain-task form")
        return {
            **self.chain_task_record,
            "chain_id": getattr(task, "problem_id", None),
            "rendered_statement": getattr(task, "statement", None),
            "first_statement": (steps.get("step1") or {}).get("statement"),
            "second_rendered_statement": (
                steps.get("step2") or {}).get("rendered_statement"),
            "step1": dict(steps.get("step1") or {}),
            "step2": dict(steps.get("step2") or {}),
            "combined_canonical_answer": steps.get("combined_canonical_answer"),
            "produced_symbols": steps.get("produced_symbols"),
            "task_credit": False,
        }

    def _void_fact_locked(self, issued: _IssuedTransition) -> dict[str, Any]:
        """这次产出转移的**声明事实块**（未声明 ``into_void_fact`` 时为空 dict）。

        事实取自**派发时刻**（``issued.produced_into_void`` = 那一刻没有一道完整
        语句当前成立），与后续判定无关：它是对称于弃答事实的同一条账。未声明的
        运行里本方法立刻返回空 dict——metadata、计数与池条目逐位不变。
        """
        if self.into_void_fact is None:
            return {}
        into_void = bool(issued.produced_into_void)
        with self._lock:
            if into_void:
                self._productions_into_void += 1
            else:
                self._productions_with_statement += 1
            self._last_void_fact = {
                "action_id": issued.action_id,
                PRODUCED_INTO_VOID_FACT: into_void,
                "statement_pending": not into_void,
                "problem_id": (None if issued.problem is None
                               else issued.problem.problem_id),
                "sink_record_index": issued.sink_index,
                "sink_records_at_dispatch": issued.sink_index + 1,
                "productions_into_void": self._productions_into_void,
                "productions_with_statement": self._productions_with_statement,
            }
            into_void_count = self._productions_into_void
            with_statement_count = self._productions_with_statement
            problem_id = self._last_void_fact["problem_id"]
        return {
            PRODUCED_INTO_VOID_FACT: into_void,
            "produced_into_void_fact": {
                "declared_by": "text-environment-body",
                "statement_pending": not into_void,
                "problem_id": problem_id,
                "sink_record_index": issued.sink_index,
                "sink_records_at_dispatch": issued.sink_index + 1,
                "produced_bytes": 1,
                "appended_to_sink": True,
                "productions_into_void": into_void_count,
                "productions_with_statement": with_statement_count,
            },
            "productions_into_void": into_void_count,
            "productions_with_statement": with_statement_count,
        }

    def _verify_hold(
        self, transition: BodyTransition, *, before: FramePacket,
        after: FramePacket,
    ) -> TransitionEvidence:
        """弃答转移的判定：**恒为** ``INCONCLUSIVE``，事实照实写清。

        红线（本环境自己声明，任何一侧都不许改）：

        - ``verification_status`` **恒为** ``INCONCLUSIVE``（连因果夹逼失败也是
          INCONCLUSIVE，只是理由不同）：弃答**永远不产生 VERIFIED/FAILED**；
        - ``reward=0.0``、``metadata["task_credit"]=False``：弃答没有学分；
        - 事实是**派发时刻环境自己记下的**：那一刻是否有一道完整语句当前成立
          （``statement_pending``）、那道语句自己的身份（``problem_id`` /
          ``statement``）、当时汇聚处的记录数（``sink_records_at_dispatch``）与
          那道题取得时的下标（``problem_sink_start_index``）。这些事实与题目账目
          （``problem_history`` 的取得/关闭下标）逐条对得上；
        - 声明事实码：没有题当前 = ``correct``（该等就等）；有题当前 = ``missed``
          （有题却什么都没写）。两个码都写进 metadata、计数与 ``production_facts``。
        """
        native = getattr(transition, "native", None)
        if not isinstance(native, _PendingHold):
            raise TypeError("hold verification requires this body's hold record")
        with self._lock:
            issued = self._issued_holds.get(transition.transition_id)
        if issued is None:
            raise ValueError(
                "transition is not an issued hold record of this body: "
                f"{transition.transition_id!r}")
        if native.action_id != issued.action_id \
                or transition.action_lifecycle_id != issued.action_id:
            raise ValueError("transition action identity does not match the issue")
        if transition.action != HOLD_ACTION_TYPE \
                or transition.effective_action != HOLD_ACTION_TYPE:
            raise ValueError("transition action does not match the declared domain")
        bracket = self._causal_bracket(issued.dispatched_sequence, before, after)
        abstention = issued.abstention
        with self._lock:
            if abstention == ABSTENTION_MISSED:
                self._abstentions_missed += 1
            else:
                self._abstentions_correct += 1
            self._last_abstention = {
                "transition_id": transition.transition_id,
                "action_id": issued.action_id,
                "abstention": abstention,
                "statement_pending": issued.statement_pending,
                "problem_id": issued.problem_id,
                "statement": issued.problem_statement,
                "sink_records_at_dispatch": issued.sink_records_at_dispatch,
                "problem_sink_start_index": issued.problem_sink_start_index,
                "causal_order_rejected": bracket is not None,
                "verification_status": "INCONCLUSIVE",
                "task_credit": False,
            }
            counts = {
                ABSTENTION_CORRECT: self._abstentions_correct,
                ABSTENTION_MISSED: self._abstentions_missed,
            }
            self._last_verification = {
                "status": "INCONCLUSIVE",
                "reason": (ABSTENTION_MISSED_REASON if issued.statement_pending
                           else ABSTENTION_CORRECT_REASON),
                "action": HOLD_ACTION_TYPE,
                "abstention": abstention,
                "problem_id": issued.problem_id,
                "sink_index": None,
            }
        reason = (ABSTENTION_MISSED_REASON if issued.statement_pending
                  else ABSTENTION_CORRECT_REASON)
        if bracket is not None:
            reason = f"{reason}; causal order not proven: {bracket}"
        return TransitionEvidence(
            before=before, after=after, action=HOLD_ACTION_TYPE,
            verification_status="INCONCLUSIVE", reason=reason, reward=0.0,
            terminal=False, terminal_reason=None,
            # 弃答没有任何汇聚处记录可引用：引用里**不出现**产出（绝不伪造一条
            # 指向不存在产出的引用），只有转移 id 与前后观察。
            evidence_refs=(transition.transition_id, before.evidence_ref,
                           after.evidence_ref),
            metadata={
                "verifier": MATH_VERIFIER_ID,
                "action": HOLD_ACTION_TYPE,
                "abstention": abstention,
                "abstention_fact": {
                    "declared_by": "text-environment-body",
                    "statement_pending": issued.statement_pending,
                    "problem_id": issued.problem_id,
                    "statement": issued.problem_statement,
                    "problem_sink_start_index": issued.problem_sink_start_index,
                    "sink_records_at_dispatch": issued.sink_records_at_dispatch,
                    "sink_records": self._sink.record_count,
                    "sink_head_sha256": self._sink.head_sha256,
                    "produced_bytes": 0,
                    "appended_to_sink": False,
                },
                "abstentions_correct": counts[ABSTENTION_CORRECT],
                "abstentions_missed": counts[ABSTENTION_MISSED],
                "abstention_verdict_policy": (
                    "INCONCLUSIVE always: an abstention is never a verified or "
                    "failed consequence and carries no task credit"),
                "source": {
                    "path": self.stream_spec.path,
                    "source_identity": self._reader.source_identity,
                    "observation_source": self.observation_source,
                },
                "causal_order_proof": "text-window-cursor-sequence",
                "causal_order_rejected": bracket is not None,
                "task_credit": False,
            },
        )

    def _causal_bracket(self, dispatch: "FrameSequence | None",
                        before: FramePacket, after: FramePacket) -> str | None:
        """动作后果的因果证明（本环境的规则，与屏幕身体的像素夹逼同源但不同轴）。

        产出的符号是**动作的直接后果**，它的因果身份由三件事共同构成：

        1. 它由本侧在 ``dispatch_intent`` 里**追加**进 append-only 汇聚处，并绑定
           运行时为该次派发发出的因果 id（``action_lifecycle_id``，在
           ``verify_transition`` 里逐字核对）；
        2. 那条记录**耐久存在**（按字节偏移从磁盘重读并核对摘要）；
        3. 动作后观察必须来自**同一条**窗口计数流，且严格晚于派发时刻的游标
           （``dispatch < after``）——"动作之后世界前进了"，而不是用时钟近似。

        声明的弃答（``hold``）没有第 1、2 条（它什么都不写），但第 3 条一字不改地
        适用：它的转移同样要求动作后观察严格晚于派发时刻的游标。

        **为什么不再要求 ``before <= dispatch``**：这条文字流是**只读地被读前进**
        的，主线程交给本侧的"动作前帧"可能是在派发之后才取到的新窗口（主体侧的
        循环比观察节奏快）。观测流的前进不是这条动作的后果，因此把它当成因果
        前提会否决掉真实成立的证明。动作前帧的游标仍然如实记进证据（诊断用），
        但判定只用上面三条：产出由动作绑定、产出耐久、动作后确有更新的观察。
        """
        if dispatch is None:
            return ("the production has no window-cursor sequence at dispatch time; "
                    "causal order cannot be proven and is not approximated by the clock")
        after_sequence = getattr(after, "sequence", None)
        if not isinstance(after_sequence, FrameSequence):
            return ("the after frame carries no window-cursor sequence "
                    f"(dispatch={dispatch.label}); causal order cannot be proven")
        before_sequence = getattr(before, "sequence", None)
        if isinstance(before_sequence, FrameSequence)                 and before_sequence.source != dispatch.source:
            return ("the before frame belongs to a different window-cursor stream "
                    f"(before={before_sequence.label}, dispatch={dispatch.label}); "
                    "only one identical stream can order them")
        if after_sequence.source != dispatch.source:
            return ("the after frame belongs to a different window-cursor stream "
                    f"(dispatch={dispatch.label}, after={after_sequence.label}); "
                    "only one identical stream can order them")
        if not (dispatch.value < after_sequence.value):
            return ("the after frame is not strictly newer than the production "
                    f"(dispatch={dispatch.label}, after={after_sequence.label})")
        return None

    def _inconclusive(self, before: FramePacket, after: FramePacket, reason: str,
                      transition: BodyTransition,
                      issued: _IssuedTransition,
                      *, extra: "dict[str, Any] | None" = None) -> TransitionEvidence:
        """无判定的结算（理由照实）。

        ``extra`` 是**声明事实块**（例如产出侧的 ``produced_into_void``）：它是
        派发时刻的事实，与"这次为什么没判定"无关，因此照样逐字带上；未声明时调用
        方传空 dict，这里的 metadata 与改动前逐位相同。
        """
        with self._lock:
            self._last_verification = {
                "status": "INCONCLUSIVE",
                "reason": reason,
                "sink_index": issued.sink_index,
                "problem_id": (None if issued.problem is None
                               else issued.problem.problem_id),
            }
            # 声明的 ``"observation-problem"`` 绑定：绑定依据是**这次派发的事实**
            # （与这次判定成不成立无关），因此在无判定的结算上也照样逐字带上——
            # 于是"这条产出当初绑的是哪一帧上的哪道题"在 INCONCLUSIVE 上也读得到，
            # 对齐率的分母不会因为判定形态而被静默缩小。其它规则（含缺省）下这个键
            # 与改动前逐位相同。
            binding_block = (
                {} if (self.judged_problem_binding != "observation-problem"
                       or self._last_judged_binding is None)
                else {"judged_problem_binding": dict(self._last_judged_binding)})
        return TransitionEvidence(
            before=before, after=after, action=transition.effective_action,
            verification_status="INCONCLUSIVE", reason=reason, reward=0.0,
            terminal=False, terminal_reason=None,
            evidence_refs=(transition.transition_id,
                           before.evidence_ref, after.evidence_ref),
            metadata={
                "verifier": MATH_VERIFIER_ID,
                "task_credit": False,
                "produced_code_points": [issued.code_point],
                "causal_order_rejected": True,
                **(dict(extra) if extra else {}),
                **binding_block,
            },
        )

    def canonical_action(self, action: Any) -> str | None:
        if action is None:
            return None
        if isinstance(action, str):
            return action
        raise TypeError("policy action must be a string or None")

    def reset_action_lifecycle(self) -> ActionLifecycleManager:
        with self._lock:
            self._pending = None
            self._pending_hold = None
            self.action_lifecycle = ActionLifecycleManager()
            return self.action_lifecycle

    def new_controller(self, policy: Callable[..., Any], *, shadow: bool) -> Any:
        return ContinuousController(
            policy, self.action_lifecycle, shadow=shadow, min_confidence=0.0)


# --------------------------------------------------------------------------
# 适配器登记（与其他环境完全相同的通用约定）
# --------------------------------------------------------------------------


def _parameter_schema(
    *, abstain_action: str | None = None,
    identity_coordinate: str | None = None,
) -> dict[str, dict[str, object]]:
    """动作参数声明：种类 + 本身体提议探索的取值域（驱动据此列举候选）。

    `values` 是身体声明的参数取值域，不是参数名（运行时只把同一层的其它键当作
    参数名）；主体侧的驱动只从它列举，绝不自己发明取值。

    声明的弃答动作**显式声明为空参数映射**（``{}`` = "这个动作没有参数"）：它不是
    "缺声明"，因此驱动会把它作为**恰好一个零参数候选**提出；未声明弃答动作时这份
    声明与改动前逐位相同。

    声明的**身份坐标**（``identity_coordinate``）只在显式声明时写进
    ``codepoint`` 的声明（名字、公式、域外取值；值域就是这个参数自己声明的
    ``values``，缺失规则由共用实现的声明常量给出）：它让"我这次要发的符号，身份
    是几"以与观察侧**同一公式、同一值域**的坐标进入动作码。未声明时这份声明与
    改动前**逐字节相同**（不出现 ``identity`` 键）。
    """
    codepoint: dict[str, object] = {
        "kind": "int",
        "values": DECLARED_EMIT_CODE_POINTS,
    }
    if identity_coordinate is not None:
        # 声明的四个必答项（名字 / 公式 / 值域 / 缺失时是什么）都写在这里：
        # 公式文字表达、值域来源与缺失规则都取自共用实现自己的声明常量（同一份
        # 字符串，不是第二份实现），域外取值与观察侧**同一条声明**。
        codepoint["identity"] = {
            "coordinate": DECLARED_IDENTITY_COORDINATE_NAME,
            "formula": require_declared_identity_formula(identity_coordinate),
            "formula_expression": DECLARED_IDENTITY_FORMULA_EXPRESSION,
            "domain_source": DECLARED_IDENTITY_DOMAIN_SOURCE,
            "outside_value": float(TEXT_SYMBOL_IDENTITY_OUTSIDE_VALUE),
            "missing_rule": DECLARED_IDENTITY_MISSING_RULE,
        }
    schema: dict[str, dict[str, object]] = {EMIT_ACTION_TYPE: {
        _CODE_POINT_PARAMETER: codepoint,
    }}
    if abstain_action is not None:
        schema[abstain_action] = {}
    return schema


def describe(
    *,
    data_root: Any = None,
    seed: int = 0,
    window_title: str = "",
    headless: bool = False,
    environment_config: Any = None,
    observer_hz: float = 60.0,
    observer_buffer_size: int = 8,
    **_options: Any,
) -> BodyDescriptor:
    """声明文字身体：动作域、器官、观察编码与来源，全部是纯数据。"""
    if _options:
        raise TypeError(f"unsupported text adapter options: {sorted(_options)}")
    options = _resolve_options(
        data_root=data_root, environment_config=environment_config)
    spec = options.stream_spec
    declaration = build_declaration(
        window_codepoints=spec.window_codepoints,
        contract=options.encoding_contract)
    # 声明的动作域：未声明弃答动作时就是历史动作域（逐位不变）。
    action_domain = (ACTION_DOMAIN if options.abstain_action is None
                     else (*ACTION_DOMAIN, options.abstain_action))
    scope = {
        "stream_path": spec.path,
        "stream_encoding": spec.encoding,
        "window_codepoints": spec.window_codepoints,
        "advance_codepoints": spec.advance,
        "source_provenance": options.provenance,
        "source_identity": spec.identity(),
        "sink_path": options.sink_path,
        "encoding_contract": options.encoding_contract,
    }
    if spec.segments_path is not None:
        # 声明了分区清单才声明采集域：这是身体自己的**非屏幕**目标域（一个只读
        # 来源的声明分区），运行级身份说不清"哪个段"（逐观察携带），因此运行级
        # 解析失败闭合，而每个观察帧带出自己的段身份。没有清单时 scope 与旧路径
        # 逐字相同（capture_scope 不出现 → 既有 target-scope-undeclared 语义）。
        scope["capture_scope"] = SOURCE_SEGMENT_SCOPE
        scope["segments_path"] = spec.segments_path
    metadata: dict[str, Any] = {
        "channel": "text",
        "stream": scope,
        "source_provenance": options.provenance,
        # 观察编码合同 id（与 `observation_encoding` 记录里的 id 同一条声明）：
        # 描述符、boot 事件与编码器登记读的是同一个合同，绝不事后推断。
        "encoding_contract": options.encoding_contract,
        "observation_encoding": declaration.as_record(),
        "action_parameters": _parameter_schema(
            abstain_action=options.abstain_action,
            identity_coordinate=options.action_identity_coordinate),
        "verification": verifier_declaration(
            operators=options.operator_set,
            operand_digit_limit=options.operand_digit_limit),
        "read_only_source": True,
        "append_only_sink": True,
        "task_credit": False,
        "continuation": None,
    }
    if options.abstain_action is not None:
        # 声明的弃答动作（只在声明时出现；未声明时 metadata 逐位不变）：它是
        # "不产出"这一个动作的声明，恒为 INCONCLUSIVE、无学分、不写汇聚处。
        metadata["abstain_action"] = {
            "action": options.abstain_action,
            "parameters": {},
            "appends_to_sink": False,
            "verification_status": "INCONCLUSIVE",
            "reward": 0.0,
            "task_credit": False,
            "facts": list(DECLARED_ABSTENTION_FACTS),
            "fact_rule": (
                "the environment itself decides at dispatch time: no complete "
                "statement current -> 'correct'; a complete statement current -> "
                "'missed'"),
        }
    if options.into_void_fact is not None:
        # 声明的产出侧对称事实（只在声明时出现；未声明时 metadata 逐位不变）：
        # 一次产出转移是否发在"没有一道完整语句当前成立"的时刻。它不改任何判定。
        metadata["into_void_fact"] = {
            "fact": options.into_void_fact,
            "applies_to": EMIT_ACTION_TYPE,
            "declared_by": "text-environment-body",
            "fact_rule": (
                "the environment itself decides at dispatch time: no complete "
                "statement current -> true (the symbol was produced into the "
                "void); a complete statement current -> false"),
            "task_credit": False,
        }
    # 声明了条件化机制才把声明写进描述符 metadata（未声明时 metadata 与旧路径
    # 逐位相同）：运行侧据此决定是否让 Drive 条件化后果，绝不由任何一侧默认打开。
    conditioning = mechanism_declaration(options.consequence_conditioning)
    if conditioning is not None:
        metadata["consequence_conditioning"] = {
            **conditioning.to_dict(),
            "situation_source": "declared-source-partitions",
        }
        scope["consequence_conditioning"] = conditioning.mechanism
    if options.situation_aggregation is not None:
        # 声明的聚合方式（只在声明时出现；未声明时 metadata 逐位不变）。它是
        # "情境键怎么拼"的声明，不含任何规则、权重或判定。
        metadata["situation_aggregation"] = situation_aggregation_declaration(
            options.situation_aggregation)
    if options.situation_fact_source is not None:
        # 声明的情境事实来源（只在声明时出现）：选择侧读哪一份**身体自己的声明**。
        metadata["situation_fact_source"] = situation_fact_source_declaration(
            options.situation_fact_source,
            aggregation=(options.situation_aggregation
                         or SITUATION_AGGREGATION_BY_TARGET_PENDING))
    # 声明了**目标匹配**通道才把它的声明写进描述符 metadata（未声明时 metadata
    # 与旧路径逐位相同）：运行侧据同一份声明决定是否让 Drive 用这条通道，绝不由
    # 任何一侧默认打开。声明里只有"哪一段、怎么定位、跟哪一维比、距离尺度"。
    if options.goal_matching != DECLARED_CONDITIONING_NONE:
        metadata["goal_matching"] = _build_goal_matching_declaration(
            options.goal_matching, encoding_declaration=declaration,
            segment_offset=options.goal_segment_offset,
            segment_length=options.goal_segment_length).to_dict()
        scope["goal_matching"] = options.goal_matching
    if options.read_interval_seconds > 0.0:
        # 声明的阅读节奏（声明事实；不声明时 metadata 与旧路径逐位相同）：运行时
        # 的"动作后是否有更新观察"等待预算由它推导（`_effect_wait_declaration`），
        # 声明了慢节奏，等待随之变长。
        metadata["read_interval_seconds"] = options.read_interval_seconds
    if options.chain_declaration is not None:
        # 声明的**两步链式题**（只在声明时出现；未声明时 metadata 逐位不变）：
        # 环境自己识别、自己算两步的规范答案、自己判定，主体侧没有任何链式解析。
        metadata["chain_task"] = {
            **chain_task_declaration(
                mechanism=options.chain_declaration.mechanism,
                separator=options.chain_declaration.separator,
                previous_result_token=(
                    options.chain_declaration.previous_result_token),
                operators=options.chain_declaration.operators,
                operand_digit_limit=options.chain_declaration.operand_digit_limit),
            "current_task_rule": options.current_task_rule,
        }
        scope["chain_task"] = options.chain_declaration.mechanism
    if options.current_task_rule != DEFAULT_CURRENT_TASK_RULE \
            and options.chain_declaration is None:
        # 单独声明的当前题规则（只在显式声明时出现；未声明时 metadata 逐位不变）。
        metadata["current_task_rule"] = {
            "rule": options.current_task_rule,
            "declared_by": "text-environment-body",
            "changes": (
                "only which task the environment treats as current: a task is "
                "replaced only after it is judged VERIFIED or FAILED, instead of "
                "being replaced by reading progress"),
            "task_credit": False,
        }
        scope["current_task_rule"] = options.current_task_rule
    if options.judged_problem_binding != DEFAULT_JUDGED_PROBLEM_BINDING:
        # 单独声明的判定绑定（只在显式声明时出现；未声明时 metadata 逐位不变）。
        metadata["judged_problem_binding"] = {
            "rule": options.judged_problem_binding,
            "declared_by": "text-environment-body",
            "changes": (
                "only which task a production is bound to: the task the declared "
                "goal segment of this selection was located in, instead of the "
                "task that is current when the production is dispatched"
                if options.judged_problem_binding == "goal-segment-problem" else
                "only which task a production is bound to: the task of the "
                "observation frame this selection was made against (the frame "
                "marked when the selection read the body; the frame the subject's "
                "observation state was last updated from when it did not), instead "
                "of the task that is current when the production is dispatched"),
            "task_credit": False,
        }
        scope["judged_problem_binding"] = options.judged_problem_binding
    # 观察器只按**声明**取"载荷前多少行是世界"（自观察行不计入变化量）。未声明
    # （旧合同）时工厂就是模块级函数本身，与改动前逐位相同。
    observer_factory: Any = frame_observer_factory
    if declaration.world_rows is not None:
        observer_factory = partial(
            frame_observer_factory, world_rows=declaration.world_rows)
    # 声明的阅读节奏同时是一份**移动周期声明**：这份只读源最快也只能每
    # ``read_interval_seconds`` 前进一步，因此本身体声明的"世界多久可能变一次"
    # 取两者较慢者。运行时的效果等待预算由**声明**推导（`runtime/production.py`
    # 的 `_effect_wait_declaration`：下界含 2 × 描述符声明的移动周期），于是声明
    # 慢节奏之后"动作后是否有更新观察"的等待自动随之变长——本步只让声明生效，
    # 运行时的推导规则一行未动。未声明节奏时这个表达式与旧路径逐位相同。
    declared_motion_period_seconds = 1.0 / max(1.0, float(observer_hz))
    if options.read_interval_seconds > 0.0:
        declared_motion_period_seconds = max(
            declared_motion_period_seconds, options.read_interval_seconds)
    return BodyDescriptor(
        environment_id=TEXT_ENVIRONMENT_ID,
        environment_version=TEXT_ENVIRONMENT_VERSION,
        action_domain=action_domain,
        stream_id="text-stream-observation",
        permission_scope="text-stream",
        ledger_namespace=TEXT_ENVIRONMENT_ID,
        title=TEXT_DEFAULT_TITLE,
        verifier_id=MATH_VERIFIER_ID,
        action_key_prefix=_ACTION_KEY_PREFIX,
        input_action_type=EMIT_ACTION_TYPE,
        input_action_types=action_domain,
        input_device_id="text-symbol-sink",
        vision_organ_id=_VISION_ORGAN_ID,
        input_organ_id=_INPUT_ORGAN_ID,
        organ_specs=(
            OrganSpec(
                organ_id=_VISION_ORGAN_ID, kind="text", modality="TEXT",
                permission_scope="text-stream:sense",
                capabilities=("read_text_window", "read_only_source"),
                parameter_schema=declaration.parameters,
                target_scope=dict(scope),
            ),
            OrganSpec(
                organ_id=_INPUT_ORGAN_ID, kind="text", modality="ACTION",
                permission_scope="text-stream:emit",
                capabilities=action_domain,
                parameter_schema=_parameter_schema(
                    abstain_action=options.abstain_action,
                    identity_coordinate=options.action_identity_coordinate),
                target_scope={
                    **dict(scope),
                    "action_safety": _action_safety_policy(
                        abstain_action=options.abstain_action),
                },
            ),
        ),
        motion_period_seconds=declared_motion_period_seconds,
        poll_interval_seconds=0.005,
        frame_observer_factory=observer_factory,
        # 来源声明：真实外部来源的文本流 = external（真实、非仿真，但不是物理
        # 表面采集，因此不冒充 physical）；夹具/合成源必须声明 synthetic，合成根
        # 在权威验收里永远失败闭合。
        observation_source=observation_source_for(options.provenance),
        # 观察通道的声明式编码：原始码位流 → 数值向量（可复算、无词表）。
        observation_encoding=declaration,
        metadata=metadata,
    )


def validate_declaration(
    *, data_root: Any = None, environment_config: Any = None,
) -> None:
    """入口侧**声明校验**（登记为通用钩子）：任何不自洽在这里失败闭合。

    入口（`cli`）在构造任何运行时/身体之前调用本函数；它只做**声明**层面的检查
    （配置形状、分区清单对真实源的逐字节校验），不产生任何观察、不写任何文件。
    抛出的异常文本就是拒绝原因，入口把它转成拒绝启动；直接构造运行时（不经入口）
    时同一份校验由身体构造函数再做一次（防御性，行为一致）。
    """
    options = _resolve_options(
        data_root=data_root, environment_config=environment_config)
    spec = options.stream_spec
    if spec.segments_path is not None:
        load_segment_manifest(
            path=spec.segments_path, stream_path=spec.path,
            encoding=spec.encoding)


def build_body(
    *,
    data_root: Any = None,
    seed: int = 0,
    window_title: str = "",
    headless: bool = False,
    environment_config: Any = None,
    observer_hz: float = 60.0,
    observer_buffer_size: int = 8,
    **_options: Any,
) -> TextStreamBody:
    """装配文字身体；源不满足声明即抛错（启动失败闭合）。"""
    if _options:
        raise TypeError(f"unsupported text adapter options: {sorted(_options)}")
    options = _resolve_options(
        data_root=data_root, environment_config=environment_config)
    verifier = MathIndependentVerifier(
        operators=options.operator_set,
        operand_digit_limit=options.operand_digit_limit)
    return TextStreamBody(
        stream_spec=options.stream_spec,
        sink_path=options.sink_path,
        verifier=verifier,
        window_codepoints=options.stream_spec.window_codepoints,
        encoding_contract=options.encoding_contract,
        consequence_conditioning=options.consequence_conditioning,
        observation_source=observation_source_for(options.provenance),
        motion_period_seconds=1.0 / max(1.0, float(observer_hz)),
        read_interval_seconds=options.read_interval_seconds,
        abstain_action=options.abstain_action,
        into_void_fact=options.into_void_fact,
        situation_aggregation=options.situation_aggregation,
        situation_fact_source=options.situation_fact_source,
        goal_matching=options.goal_matching,
        goal_segment_offset=options.goal_segment_offset,
        goal_segment_length=options.goal_segment_length,
        action_identity_coordinate=options.action_identity_coordinate,
        chain_task=(DECLARED_CONDITIONING_NONE
                    if options.chain_declaration is None
                    else options.chain_declaration.mechanism),
        chain_separator=(None if options.chain_declaration is None
                         else options.chain_declaration.separator),
        chain_previous_result_token=(
            None if options.chain_declaration is None
            else options.chain_declaration.previous_result_token),
        current_task_rule=options.current_task_rule,
        judged_problem_binding=options.judged_problem_binding,
    )


# 三个**已声明**的合同各自登记自己的实现（幂等；同一 id 的冲突实现会失败闭合）。
# 登记多个实现不是"歧义"：主体层按描述符声明的 id 取用，取不到即失败闭合，绝不
# 回退到另一条合同——这正是"旧根继续用旧编码、新根用新编码"的机制。
register_observation_encoder(TEXT_ENCODING_ID, text_observation_encoder)
register_observation_encoder(TEXT_SQUASHED_ENCODING_ID,
                             squashed_text_observation_encoder)
register_observation_encoder(TEXT_SELF_OBSERVATION_ENCODING_ID,
                             self_observed_text_observation_encoder)
register_observation_encoder(TEXT_SYMBOL_IDENTITY_ENCODING_ID,
                             symbol_identity_text_observation_encoder)
register_observation_encoder(TEXT_STATEMENT_FRAME_ENCODING_ID,
                             statement_frame_text_observation_encoder)
# §AD：第六条合同（语句框架 + 两条位置事实）自己的实现。前五条合同的登记逐位不变。
register_observation_encoder(TEXT_TIMELINE_FRAME_ENCODING_ID,
                             timeline_frame_text_observation_encoder)
# §AE：第七条合同（时间线帧 + 一行**对象长度**）自己的实现。前六条合同的登记逐位不变。
register_observation_encoder(TEXT_OBJECT_EXTENT_FRAME_ENCODING_ID,
                             object_extent_frame_text_observation_encoder)
# 注意：本环境的观察器实现**只**通过描述符的 `frame_observer_factory` 声明，不登记
# 到主体层的"唯一通用实现"回退表里。原因：那张表用"零个或多个都失败闭合"保护
# 既有桌面路径（`PersistentVisualOrgan()` 不带 factory 时的回退）；多登记一个实现
# 会让那条既有回退变成"歧义"而拒绝启动，属于改动既有语义。声明式通道不需要回退。

register_environment_adapter(AdapterRegistration(
    environment_id=TEXT_ENVIRONMENT_ID,
    describe=describe,
    build_body=build_body,
    # 入口的通用声明校验钩子：不 import 任何具体环境模块的入口也能在构造任何
    # 东西之前拒绝一份不自洽的声明（例如分区清单与真实源不符）。
    validate_declaration=validate_declaration,
))


__all__ = [
    "ABSTENTION_CORRECT",
    "ABSTENTION_MISSED",
    "ACTION_DOMAIN",
    "DECLARED_ABSTAIN_ACTIONS",
    "DECLARED_ABSTENTION_FACTS",
    "DECLARED_ACTION_DOMAIN",
    "DECLARED_ACTION_IDENTITY_COORDINATE",
    "DECLARED_ACTION_IDENTITY_COORDINATES",
    "DECLARED_CONDITIONING_NONE",
    "DECLARED_CURRENT_TASK_RULES",
    "DEFAULT_CURRENT_TASK_RULE",
    "DECLARED_EMIT_CODE_POINTS",
    "DEFAULT_ENCODING_CONTRACT",
    "DEFAULT_READ_INTERVAL_SECONDS",
    "DEFAULT_WINDOW_CODE_POINTS",
    "EMIT_ACTION_TYPE",
    "HOLD_ACTION_TYPE",
    "PRODUCED_INTO_VOID_FACT",
    "DECLARED_VOID_FACT_TOKENS",
    "DECLARED_SITUATION_AGGREGATIONS",
    "SITUATION_AGGREGATION_BY_TARGET_PENDING",
    "PROVENANCE_EXTERNAL",
    "PROVENANCE_SYNTHETIC",
    "TEXT_ENVIRONMENT_ID",
    "TEXT_ENVIRONMENT_VERSION",
    "TextEnvironmentError",
    "TextMotionEstimate",
    "TextStreamBody",
    "TextStreamObserver",
    "build_body",
    "describe",
    "frame_observer_factory",
    "observation_source_for",
    "validate_declaration",
]
