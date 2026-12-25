# -*- coding: utf-8 -*-
"""运行时**身体锚定事实**收集器 —— **纯函数**，只读映射，**不接线**。

它回答的问题（用户 2026-09-25 的纠正）：判据不该向环境要，**脑子自带**——好坏来自
**内部**（稳态/内感受，身体锚定）。器官本体已经落地（`learning/internal_value.py`：
`BodyAnchoredFacts → homeostatic_deviation → internal_value_fact →
bounded_internal_value_term`，提交 5560041）；本模块补上"**从运行时已经持有的真实事实里，
把 `BodyAnchoredFacts` 造出来**"这一步。

**纪律**（与器官本体同一条）：
* 每一个输入都必须**她无法伪造**——来自身体或世界的记录，**不是**她自己的估计；
* 取不到就传 ``None``（器官本体已经会失败闭合），**绝不补值、绝不猜**；
* 纯函数：无副作用、不读盘、不写盘、不 import 任何运行时对象；
* **不接线**：本模块不被任何现有模块 import，因此现有行为逐位不变。

事实来源（只读查证，见 `reports/BA/plan.md` §2）：`runtime/production.py` 的
帧落盘/事件（`:2060-2067`、`:2161-2163`）、派发结果与器官回执（`:15894-15899`、
`:11113-11118`）、授权 `executed`（`:15241`）、效应窗观察（`:15947/15964/15978`）、
窗口内未等到 ⇒ `UNKNOWN`（`:16329-16347`）、拒绝类闭集（`:16690-16696`）、
世界变化分数（`:12090/12452`）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from xiaomeng.learning.internal_value import BodyAnchoredFacts

__all__ = [
    "DECLARED_DISPATCH_REJECTION_CLASSES",
    "DISPATCH_REJECTION_CLASS_DRIVER_RATE_LIMIT",
    "DISPATCH_OUTCOME_DISPATCHED",
    "DISPATCH_OUTCOME_REJECTED",
    "KNOWN_DISPATCH_OUTCOMES",
    "KNOWN_TRANSITION_OUTCOMES",
    "RuntimeCycleFacts",
    "TRANSITION_OUTCOME_NOT_OBSERVED",
    "TRANSITION_OUTCOME_OBSERVED",
    "body_anchored_facts_from_cycle",
]

# -- 声明闭集（逐字复用既有词表，不另造） -----------------------------------
# 派发结果：`production.py:15894,15899`。
DISPATCH_OUTCOME_DISPATCHED = "dispatched"
DISPATCH_OUTCOME_REJECTED = "dispatch_rejected"
KNOWN_DISPATCH_OUTCOMES: tuple[str, ...] = (
    DISPATCH_OUTCOME_DISPATCHED,
    DISPATCH_OUTCOME_REJECTED,
)

# 转移等待结果：`production.py:15947,15964`（observed）与 `:15978`
# （not_observed_within_window）。
TRANSITION_OUTCOME_OBSERVED = "observed"
TRANSITION_OUTCOME_NOT_OBSERVED = "not_observed_within_window"
KNOWN_TRANSITION_OUTCOMES: tuple[str, ...] = (
    TRANSITION_OUTCOME_OBSERVED,
    TRANSITION_OUTCOME_NOT_OBSERVED,
)

# 拒绝类：与 `production.py:16690-16696` 的 `DISPATCH_REJECTION_CLASS_*` 逐字一致。
DISPATCH_REJECTION_CLASS_DRIVER_RATE_LIMIT = "driver-rate-limit"
DECLARED_DISPATCH_REJECTION_CLASSES: tuple[str, ...] = (
    "foreground",
    "in-flight",
    "driver-unavailable",
    "driver-error",
    "driver-rate-limit",
    "authority",
    "unclassified",
)

_ARTIFACT_NAME_TEMPLATE = "frame-{digest}.npy"


def _nonempty_str(value: Any) -> str | None:
    """非空字符串，否则 ``None``（空串/非字符串 ⇒ 失败闭合）。"""
    if isinstance(value, str) and value:
        return value
    return None


def _str_or_none(value: Any) -> str | None:
    """字符串原样（**保留空串**，空串对 `body_contract_violation` 是显式的 False）。"""
    if isinstance(value, str):
        return value
    return None


def _bool_or_none(value: Any) -> bool | None:
    """严格布尔，否则 ``None``（``int`` 1/0 **不算** bool ⇒ 失败闭合）。"""
    if isinstance(value, bool):
        return value
    return None


def _fraction_or_none(value: Any) -> float | None:
    """[0,1] 内的有限实数，否则 ``None``（bool/非有限/越界/错类型 ⇒ 失败闭合）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not (0.0 <= number <= 1.0):
        return None
    return number


@dataclass(frozen=True)
class RuntimeCycleFacts:
    """运行时**已经持有**的每周期事实，逐字段显式、带类型；取不到就是 ``None``。

    每一项都是身体或世界的记录，**不是**她自己的估计：
    * ``artifact_path`` / ``artifact_sha256``：帧落盘产物（`:2060-2067`、`:2123-2126`）；
    * ``event_frame_digest``：事件载荷里的帧摘要（`:2163`）；
    * ``dispatch_outcome``：派发结果（`:15894/15899`）；
    * ``action_executed``：授权记录的 ``executed``（`:15241`）；
    * ``organ_receipt_dispatched``：器官回执的 ``dispatched``（`:11113-11118`）；
    * ``transition_outcome``：身体转移等待结果（`:15947/15964/15978`）；
    * ``action_outcome_unknown``：窗口内没等到 ⇒ ``UNKNOWN``（`:16329-16347`）；
    * ``block_reason``：授权被拦的 ``BlockReason.name``（`:11108-11109`）；
    * ``body_contract_violation``：身体契约拒绝的原因串（显式）；
    * ``dispatch_rejection_class``：拒绝类闭集（`:16690-16696`）；
    * ``after_changed_fraction``：世界是否真的变了（`:12090/12452`）。
    """

    artifact_path: str | None = None
    artifact_sha256: str | None = None
    event_frame_digest: str | None = None
    dispatch_outcome: str | None = None
    action_executed: bool | None = None
    organ_receipt_dispatched: bool | None = None
    transition_outcome: str | None = None
    action_outcome_unknown: bool | None = None
    block_reason: str | None = None
    body_contract_violation: str | None = None
    dispatch_rejection_class: str | None = None
    after_changed_fraction: float | None = None

    @classmethod
    def from_record(cls, record: Any) -> "RuntimeCycleFacts":
        """从运行时持有的记录（flat ``Mapping``，键 = 本类字段名）取值。

        **缺键 ⇒ 该字段 ``None``；错类型 ⇒ 该字段 ``None``**（失败闭合，绝不强转、
        绝不猜）。不是 ``Mapping`` ⇒ 全 ``None``。嵌套事实（如
        ``organ_receipt.dispatched``）由接线方按声明路径取出后平铺进来。
        """
        if not isinstance(record, Mapping):
            return cls()
        return cls(
            artifact_path=_nonempty_str(record.get("artifact_path")),
            artifact_sha256=_nonempty_str(record.get("artifact_sha256")),
            event_frame_digest=_nonempty_str(record.get("event_frame_digest")),
            dispatch_outcome=_nonempty_str(record.get("dispatch_outcome")),
            action_executed=_bool_or_none(record.get("action_executed")),
            organ_receipt_dispatched=_bool_or_none(
                record.get("organ_receipt_dispatched")),
            transition_outcome=_nonempty_str(record.get("transition_outcome")),
            action_outcome_unknown=_bool_or_none(
                record.get("action_outcome_unknown")),
            block_reason=_nonempty_str(record.get("block_reason")),
            body_contract_violation=_str_or_none(
                record.get("body_contract_violation")),
            dispatch_rejection_class=_nonempty_str(
                record.get("dispatch_rejection_class")),
            after_changed_fraction=_fraction_or_none(
                record.get("after_changed_fraction")),
        )


def _capture_stream_continuous(cycle: RuntimeCycleFacts) -> bool | None:
    """真实帧与事件的对应是否成立（三输入，任一缺失/错类型 ⇒ ``None``）。

    只看 ``event_frame_digest == artifact_sha256`` 不够：``persist_frame_event``
    写入时二者按构造恒等，单看这一条会永远为 True（假锚点）。因此还要求落盘文件名
    确实是内容摘要命名 ``frame-<sha256>.npy``。
    """
    path = _nonempty_str(cycle.artifact_path)
    digest = _nonempty_str(cycle.artifact_sha256)
    event_digest = _nonempty_str(cycle.event_frame_digest)
    if path is None or digest is None or event_digest is None:
        return None
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return name == _ARTIFACT_NAME_TEMPLATE.format(digest=digest) \
        and event_digest == digest


def _action_dispatched(cycle: RuntimeCycleFacts) -> bool | None:
    """动作是否被真实派发。优先级：器官回执 > 授权 ``executed`` > 派发结果串。"""
    receipt = _bool_or_none(cycle.organ_receipt_dispatched)
    if receipt is not None:
        return receipt
    executed = _bool_or_none(cycle.action_executed)
    if executed is not None:
        return executed
    outcome = _nonempty_str(cycle.dispatch_outcome)
    if outcome in KNOWN_DISPATCH_OUTCOMES:
        return outcome == DISPATCH_OUTCOME_DISPATCHED
    return None


def _action_observed_in_window(cycle: RuntimeCycleFacts) -> bool | None:
    """是否在效应窗内被观察到。**不从"没有 UNKNOWN"反推 True**。"""
    outcome = _nonempty_str(cycle.transition_outcome)
    if outcome == TRANSITION_OUTCOME_OBSERVED:
        return True
    if outcome == TRANSITION_OUTCOME_NOT_OBSERVED:
        return False
    if _bool_or_none(cycle.action_outcome_unknown) is True:
        return False
    return None


def _body_contract_violation(cycle: RuntimeCycleFacts) -> bool | None:
    """本周期意图是否被身体/关卡拦下（契约未满足）。限速**另记**，不并入此项。"""
    explicit = _str_or_none(cycle.body_contract_violation)
    if explicit is not None:
        return bool(explicit)
    if _nonempty_str(cycle.block_reason) is not None:
        return True
    return None


def _rate_limited(cycle: RuntimeCycleFacts) -> bool | None:
    """是否撞了限速。只在**真实拒绝类**上判定；闭集外/缺失 ⇒ ``None``。"""
    label = _nonempty_str(cycle.dispatch_rejection_class)
    if label is None or label not in DECLARED_DISPATCH_REJECTION_CLASSES:
        return None
    return label == DISPATCH_REJECTION_CLASS_DRIVER_RATE_LIMIT


def body_anchored_facts_from_cycle(cycle: Any) -> BodyAnchoredFacts:
    """把运行时已持有的每周期事实映射成 :class:`BodyAnchoredFacts`（**纯函数**）。

    * 无副作用、不读盘、不写盘；
    * 形状不对（不是 :class:`RuntimeCycleFacts`）⇒ 全 ``None``（失败闭合）；
    * 每个字段独立失败闭合：取不到/错类型 ⇒ 对应项 ``None``，绝不补值、绝不猜。
    """
    if not isinstance(cycle, RuntimeCycleFacts):
        return BodyAnchoredFacts()
    return BodyAnchoredFacts(
        capture_stream_continuous=_capture_stream_continuous(cycle),
        action_dispatched=_action_dispatched(cycle),
        action_observed_in_window=_action_observed_in_window(cycle),
        body_contract_violation=_body_contract_violation(cycle),
        rate_limited=_rate_limited(cycle),
        world_changed_fraction=_fraction_or_none(cycle.after_changed_fraction),
    )
